package eosruntime

import (
	"fmt"
	"math"
	"slices"
	"sync"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

// weightedRMSNorm applies weighted RMS normalization.
func weightedRMSNorm(dst, x, weight []float32, eps float32) {
	n := len(x)
	if len(dst) < n {
		n = len(dst)
	}
	if n <= 0 {
		return
	}
	var sum float64
	for i := 0; i < n; i++ {
		value := float64(x[i])
		sum += value * value
	}
	scale := 1 / math.Sqrt(sum/float64(n)+float64(eps))
	if math.IsInf(scale, 0) || math.IsNaN(scale) {
		scale = 0
	}
	factor := float32(scale)
	for i := 0; i < n; i++ {
		w := float32(1)
		if weight != nil && i < len(weight) {
			w = weight[i]
		}
		dst[i] = x[i] * factor * w
	}
}

// unweightedRMSNorm applies plain RMS normalization.
func unweightedRMSNorm(dst, x []float32, eps float32) {
	weightedRMSNorm(dst, x, nil, eps)
}

// tanhSoftcap bounds values with tanh softcap.
func tanhSoftcap(x, cap float32) float32 {
	if cap == 0 {
		return x
	}
	return float32(float64(cap) * math.Tanh(float64(x)/float64(cap)))
}

// softcappedSwiGLU applies softcapped SwiGLU activation.
func softcappedSwiGLU(dst, gateUp []float32, width int, gateCap, upCap float32) {
	if width <= 0 {
		return
	}
	n := width
	if len(dst) < n {
		n = len(dst)
	}
	if len(gateUp) < 2*width && len(gateUp)/2 < n {
		n = len(gateUp) / 2
	}
	for i := 0; i < n; i++ {
		gate := gateUp[i]
		up := gateUp[width+i]
		dst[i] = tanhSoftcap(gate, gateCap) * sigmoid32(gate) * tanhSoftcap(up, upCap)
	}
}

type hostRoutedTQ3 struct {
	cfg        LoopedMoEConfig
	read       PackedExpertReader
	compact    bool
	logNorms   [256]float32
	workspaces sync.Pool
}

type hostRoutedTQ3Workspace struct {
	input   []turboquant.PreparedQuery
	experts []hostRoutedTQ3Expert
}

type hostRoutedTQ3Expert struct {
	gateUp, output []float32
	activated      []turboquant.PreparedQuery
	err            error
}

// NewHostRoutedTQ3 evaluates routed experts on CPU.
func NewHostRoutedTQ3(cfg LoopedMoEConfig, read PackedExpertReader, normBytes int) (backend.ResidentExpertExecutor, error) {
	const group = backend.RoutedTQ3GroupSize
	layers, experts, perToken := cfg.numLayers(), cfg.numExperts(), cfg.expertsPerToken()
	hidden, width := cfg.HiddenSize, cfg.moeIntermediate()
	if read == nil || layers < 1 || perToken < 1 || perToken > experts ||
		hidden < group || width < group || hidden%group != 0 || width%group != 0 {
		return nil, fmt.Errorf("invalid CPU TQ3 expert bank geometry")
	}
	if normBytes != 0 && normBytes != 1 && normBytes != 4 {
		return nil, fmt.Errorf("TQ3 norms must be auto, one byte, or four bytes")
	}
	h := &hostRoutedTQ3{cfg: cfg, read: read, compact: normBytes == 1}
	for i := 1; i < len(h.logNorms); i++ {
		h.logNorms[i] = float32(math.Exp2(float64(i-129) / 8))
	}
	h.workspaces.New = func() any {
		workspace := &hostRoutedTQ3Workspace{
			input:   allocRoutedTQ3Queries(hidden / group),
			experts: make([]hostRoutedTQ3Expert, perToken),
		}
		for i := range workspace.experts {
			workspace.experts[i] = hostRoutedTQ3Expert{
				gateUp:    make([]float32, 2*width),
				output:    make([]float32, hidden),
				activated: allocRoutedTQ3Queries(width / group),
			}
		}
		return workspace
	}
	return h, nil
}

func allocRoutedTQ3Queries(groups int) []turboquant.PreparedQuery {
	queries := make([]turboquant.PreparedQuery, groups)
	for i := range queries {
		queries[i] = routedTQ3Quantizer.AllocPreparedQuery()
	}
	return queries
}

func prepareRoutedTQ3Queries(queries []turboquant.PreparedQuery, input []float32) {
	const group = backend.RoutedTQ3GroupSize
	for i := range queries {
		routedTQ3Quantizer.PrepareQueryToTrusted(&queries[i], input[i*group:(i+1)*group])
	}
}

// ForwardResident evaluates selected experts on CPU.
func (h *hostRoutedTQ3) ForwardResident(layer int, dst, input []float32, routes []backend.ExpertRoute) error {
	cfg := h.cfg
	layers, experts, perToken := cfg.numLayers(), cfg.numExperts(), cfg.expertsPerToken()
	hidden := cfg.HiddenSize
	if layer < 0 || layer >= layers || len(dst) != hidden || len(input) != hidden ||
		len(routes) < 1 || len(routes) > perToken {
		return fmt.Errorf("invalid CPU TQ3 forward geometry")
	}
	for _, route := range routes {
		if route.Expert < 0 || route.Expert >= experts {
			return fmt.Errorf("invalid CPU TQ3 expert %d", route.Expert)
		}
	}
	workspace := h.workspaces.Get().(*hostRoutedTQ3Workspace)
	defer h.workspaces.Put(workspace)
	prepareRoutedTQ3Queries(workspace.input, input)
	var workers sync.WaitGroup
	for i, route := range routes {
		expert := &workspace.experts[i]
		workers.Go(func() { expert.err = h.forwardExpert(expert, layer, route.Expert, workspace.input) })
	}
	workers.Wait()
	for i := range routes {
		if err := workspace.experts[i].err; err != nil {
			return fmt.Errorf("layer %d expert %d: %w", layer, routes[i].Expert, err)
		}
	}
	clear(dst)
	for i, route := range routes {
		for j, value := range workspace.experts[i].output {
			dst[j] += value * route.Weight
		}
	}
	return nil
}

func (h *hostRoutedTQ3) forwardExpert(w *hostRoutedTQ3Expert, layer, id int, input []turboquant.PreparedQuery) error {
	page, err := h.read(layer, id)
	if err != nil {
		return err
	}
	hidden, width := h.cfg.HiddenSize, h.cfg.moeIntermediate()
	if len(page.GateUp) != backend.ExpertTQ3.MatrixBytes(2*width, hidden) ||
		len(page.Down) != backend.ExpertTQ3.MatrixBytes(hidden, width) {
		return fmt.Errorf("invalid CPU TQ3 expert page size")
	}
	h.matVec(w.gateUp, page.GateUp, input)
	softcappedSwiGLU(w.gateUp[:width], w.gateUp, width, h.cfg.gateSoftcap(), h.cfg.upSoftcap())
	prepareRoutedTQ3Queries(w.activated, w.gateUp[:width])
	h.matVec(w.output, page.Down, w.activated)
	return nil
}

var routedTQ3RowScratch = sync.Pool{New: func() any { return make([]byte, 0, 4096) }}

func (h *hostRoutedTQ3) matVec(dst []float32, matrix []byte, input []turboquant.PreparedQuery) {
	const groupBytes = backend.RoutedTQ3GroupSize * 3 / 8
	rowBytes := len(input) * groupBytes
	packed, norms := matrix[:len(dst)*rowBytes], matrix[len(dst)*rowBytes:]
	rowPacked := routedTQ3RowScratch.Get().([]byte)
	if cap(rowPacked) < rowBytes+len(input)*4 {
		rowPacked = make([]byte, 0, rowBytes+len(input)*4)
	}
	rowPacked = rowPacked[:rowBytes+len(input)*4]
	defer routedTQ3RowScratch.Put(rowPacked[:0])
	for row := range dst {
		copy(rowPacked, packed[row*rowBytes:(row+1)*rowBytes])
		copy(rowPacked[rowBytes:], norms[row*len(input)*4:(row+1)*len(input)*4])
		dst[row] = routedTQ3Dot(input, rowPacked, 1, 1, len(input)*backend.RoutedTQ3GroupSize, h.logNorms[:], h.compact)
	}
}

// l2ClipHeadsInPlace clips each head norm.
func l2ClipHeadsInPlace(x []float32, numHeads, headDim int, threshold float32) {
	if threshold <= 0 || numHeads <= 0 || headDim <= 0 {
		return
	}
	for head := 0; head < numHeads; head++ {
		start := head * headDim
		if start >= len(x) {
			break
		}
		end := start + headDim
		if end > len(x) {
			end = len(x)
		}
		var sum float64
		for _, value := range x[start:end] {
			sum += float64(value) * float64(value)
		}
		norm := math.Sqrt(sum)
		scale := float64(threshold) / (norm + 1e-6)
		if scale > 1 {
			scale = 1
		}
		if scale < 0 {
			scale = 0
		}
		factor := float32(scale)
		for i := start; i < end; i++ {
			x[i] *= factor
		}
	}
}

// scaledL2ClipHeads scales, then clips heads.
func scaledL2ClipHeads(x []float32, numHeads, headDim int, threshold, scale float32) {
	limit := len(x)
	if numHeads > 0 && headDim > 0 && numHeads*headDim < limit {
		limit = numHeads * headDim
	}
	for i := 0; i < limit; i++ {
		x[i] *= scale
	}
	l2ClipHeadsInPlace(x, numHeads, headDim, threshold)
}

// positionLogScale returns logarithmic position scale.
func positionLogScale(pos, floor int, alpha float32) float32 {
	if floor <= 0 {
		return 1
	}
	ratio := float64(pos+1) / float64(floor)
	if ratio < 1 {
		ratio = 1
	}
	return float32(1 + float64(alpha)*math.Log(ratio))
}

func shiftConvState(state []float32, channel, hist int, value float32) {
	if hist <= 0 {
		return
	}
	base := channel * hist
	for k := 0; k < hist; k++ {
		dst := base + k
		if dst >= len(state) {
			return
		}
		src := dst + 1
		if src < base+hist && src < len(state) {
			state[dst] = state[src]
		} else {
			state[dst] = 0
		}
	}
	if last := base + hist - 1; last >= 0 && last < len(state) {
		state[last] = value
	}
}

// staticShortConvStep advances static short convolution.
func staticShortConvStep(dst, x []float32, weight []float32, state []float32, channels, kernel int) {
	if kernel <= 0 || channels <= 0 {
		return
	}
	hist := kernel - 1
	scale := float32(1 / math.Sqrt(float64(kernel+1)))
	for channel := 0; channel < channels; channel++ {
		if channel >= len(x) || channel >= len(dst) {
			break
		}
		value := x[channel]
		var conv float32
		base := channel * kernel
		for k := 0; k < hist; k++ {
			weightIndex, stateIndex := base+k, channel*hist+k
			if weightIndex < len(weight) && stateIndex < len(state) {
				conv += weight[weightIndex] * state[stateIndex]
			}
		}
		if weightIndex := base + hist; weightIndex < len(weight) {
			conv += weight[weightIndex] * value
		}
		dst[channel] = (conv + value) * scale
		shiftConvState(state, channel, hist, value)
	}
}

func applyDenseLinear(weight *LinearWeight, input []float32, wantRows int) []float32 {
	if weight == nil {
		return make([]float32, wantRows)
	}
	rows := weight.Rows
	if rows < wantRows {
		rows = wantRows
	}
	if rows <= 0 {
		rows = wantRows
	}
	dst := make([]float32, rows)
	adjusted := input
	if weight.Cols > 0 && len(input) != weight.Cols {
		adjusted = make([]float32, weight.Cols)
		copy(adjusted, input)
	}
	weight.MatVec(dst, adjusted, nil)
	return dst
}

// dynamicShortConvStep advances dynamic short convolution.
func dynamicShortConvStep(dst, x, dynInput []float32, staticW []float32, weightProj *LinearWeight, state []float32, channels, kvHeads, kernel int) {
	if kernel <= 0 || channels <= 0 {
		return
	}
	hist := kernel - 1
	scale := float32(1 / math.Sqrt(float64(2*kernel+1)))
	var dyn []float32
	if weightProj != nil && kvHeads > 0 && dynInput != nil {
		dyn = applyDenseLinear(weightProj, dynInput, kvHeads*kernel)
	}
	headDim := channels
	if kvHeads > 0 {
		headDim = channels / kvHeads
		if headDim <= 0 {
			headDim = 1
		}
	}
	for channel := 0; channel < channels; channel++ {
		if channel >= len(x) || channel >= len(dst) {
			break
		}
		value := x[channel]
		head := 0
		if kvHeads > 0 {
			head = channel / headDim
			if head >= kvHeads {
				head = kvHeads - 1
			}
		}
		var conv float32
		for lag := 0; lag < kernel; lag++ {
			combined := float32(0)
			if index := lag*channels + channel; index < len(staticW) {
				combined += staticW[index]
			}
			if dyn != nil {
				if index := head*kernel + lag; index >= 0 && index < len(dyn) {
					combined += dyn[index]
				}
			}
			var token float32
			if lag == 0 {
				token = value
			} else if index := channel*hist + (kernel - 1 - lag); index >= 0 && index < len(state) {
				token = state[index]
			}
			conv += combined * token
		}
		dst[channel] = (conv + value) * scale
		shiftConvState(state, channel, hist, value)
	}
}

// blockAttentionResidual mixes block states by attention.
func blockAttentionResidual(out [][]float32, queries [][]float32, blockStates [][]float32, partial []float32, hidden int, eps float32) {
	if hidden <= 0 || len(queries) == 0 {
		return
	}
	states := make([][]float32, 0, len(blockStates)+1)
	states = append(states, blockStates...)
	if partial != nil {
		states = append(states, partial)
	}
	if len(states) == 0 {
		return
	}
	normalized := make([][]float32, len(states))
	for i, state := range states {
		buffer := make([]float32, hidden)
		if state != nil {
			unweightedRMSNorm(buffer, state, eps)
		}
		normalized[i] = buffer
	}
	denominator := math.Sqrt(float64(hidden))
	for queryIndex, query := range queries {
		if queryIndex >= len(out) || out[queryIndex] == nil {
			continue
		}
		scores := make([]float64, len(normalized))
		maxScore := math.Inf(-1)
		for i, state := range normalized {
			n := hidden
			if len(query) < n {
				n = len(query)
			}
			if len(state) < n {
				n = len(state)
			}
			var dot float64
			for j := 0; j < n; j++ {
				dot += float64(query[j]) * float64(state[j])
			}
			scores[i] = dot / denominator
			if scores[i] > maxScore {
				maxScore = scores[i]
			}
		}
		weights := make([]float64, len(scores))
		var total float64
		for i, score := range scores {
			weights[i] = math.Exp(score - maxScore)
			total += weights[i]
		}
		if total == 0 || math.IsInf(total, 0) || math.IsNaN(total) {
			continue
		}
		for i := range weights {
			weights[i] /= total
		}
		width := hidden
		if len(out[queryIndex]) < width {
			width = len(out[queryIndex])
		}
		accumulated := make([]float64, width)
		for i, state := range normalized {
			weight := weights[i]
			if weight == 0 {
				continue
			}
			for j := 0; j < width && j < len(state); j++ {
				accumulated[j] += weight * float64(state[j])
			}
		}
		for j := 0; j < width; j++ {
			out[queryIndex][j] = float32(accumulated[j])
		}
	}
}

// recurrentMessageGate mixes loop messages with gates.
func recurrentMessageGate(dst, h, msg []float32, down, forget, gain *LinearWeight, hidden, rank int, eps float32) {
	if hidden <= 0 {
		return
	}
	n := hidden
	if len(dst) < n {
		n = len(dst)
	}
	if len(h) < n {
		n = len(h)
	}
	if len(msg) < n {
		n = len(msg)
	}
	if n <= 0 {
		return
	}
	hiddenH := make([]float32, hidden)
	hiddenMsg := make([]float32, hidden)
	unweightedRMSNorm(hiddenH, h, eps)
	unweightedRMSNorm(hiddenMsg, msg, eps)
	combined := make([]float32, 2*hidden)
	copy(combined, hiddenH)
	copy(combined[hidden:], hiddenMsg)

	gateInput := combined
	if down != nil {
		wantRows := rank
		if wantRows <= 0 {
			wantRows = down.Rows
		}
		gateInput = applyDenseLinear(down, combined, wantRows)
	}
	applyGate := func(projection *LinearWeight) []float32 {
		if projection == nil {
			return make([]float32, hidden)
		}
		if projection.Cols == len(gateInput) {
			return applyDenseLinear(projection, gateInput, hidden)
		}
		if projection.Cols == len(combined) {
			return applyDenseLinear(projection, combined, hidden)
		}
		return applyDenseLinear(projection, gateInput, hidden)
	}
	forgetValues := applyGate(forget)
	gainValues := applyGate(gain)
	for i := 0; i < n; i++ {
		forgetValue := float32(0)
		if i < len(forgetValues) {
			forgetValue = float32(math.Tanh(float64(forgetValues[i])))
		}
		gainValue := float32(0)
		if i < len(gainValues) {
			gainValue = float32(math.Tanh(float64(gainValues[i])))
		}
		dst[i] = (1-forgetValue)*h[i] + gainValue*msg[i]
	}
}

// biasedTopKRoute selects experts by biased sigmoid.
func biasedTopKRoute(logits, bias []float32, topK int, scoringFunc string, routeScale float32) ([]backend.ExpertRoute, error) {
	if len(logits) == 0 {
		return nil, fmt.Errorf("invalid router logits")
	}
	if topK < 1 || topK > len(logits) {
		return nil, fmt.Errorf("invalid router top-k %d", topK)
	}
	if scoringFunc == "" {
		scoringFunc = "sigmoid"
	}
	if scoringFunc != "sigmoid" && scoringFunc != "softmax" {
		return nil, fmt.Errorf("unsupported scoring function %q", scoringFunc)
	}
	maxLogit := math.Inf(-1)
	if scoringFunc == "softmax" {
		for _, logit := range logits {
			if float64(logit) > maxLogit {
				maxLogit = float64(logit)
			}
		}
	}
	var smallScores [256]float64
	scores := smallScores[:]
	if len(logits) > len(scores) {
		scores = make([]float64, len(logits))
	}
	var smallRanks [16]scoredID
	ranks := scoreHeap(smallRanks[:0])
	if topK > cap(ranks) {
		ranks = make(scoreHeap, 0, topK)
	} else {
		ranks = ranks[:0:topK]
	}
	for i, logit := range logits {
		if math.IsNaN(float64(logit)) || math.IsInf(float64(logit), 0) {
			return nil, fmt.Errorf("router produced a non-finite score for expert %d", i)
		}
		if scoringFunc == "softmax" {
			scores[i] = math.Exp(float64(logit) - maxLogit)
		} else {
			scores[i] = float64(sigmoid32(logit))
		}
		key := scores[i]
		if i < len(bias) {
			if math.IsNaN(float64(bias[i])) || math.IsInf(float64(bias[i]), 0) {
				return nil, fmt.Errorf("router produced a non-finite bias for expert %d", i)
			}
			key += float64(bias[i])
		}
		ranks = ranks.add(i, key)
	}
	slices.SortFunc(ranks, rankScore)
	var total float64
	for _, candidate := range ranks {
		total += scores[candidate.id]
	}
	routes := make([]backend.ExpertRoute, topK)
	for i, candidate := range ranks {
		id := int(candidate.id)
		weight := scores[id] / (total + 1e-20) * float64(routeScale)
		routes[i] = backend.ExpertRoute{Expert: id, Weight: float32(weight)}
	}
	return routes, nil
}
