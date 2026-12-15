package eosruntime

import (
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
	"strings"
	"sync"

	"m31labs.dev/eos/runtime/backend"
)

type LoopedMoEOptions struct {
	DenseFormat   WeightQuantFormat
	VocabHead     VocabHeadExecutor
	TensorPrefix  string
	DenseQ4Cache  LoopedDenseQ4Reader
	KVFormat      LoopedKVFormat
	MaxContextLen int
	HostOnly      bool
}

// Reads cached dense q4 matrices.
type LoopedDenseQ4Reader interface {
	HasDenseQ4Cache() bool
	DenseQ4Matrix(name string, rows, cols int) ([]byte, []float32, bool, error)
}

type gateController struct {
	down   *LinearWeight
	forget *LinearWeight
	gain   *LinearWeight
}

type loopedLayerWeights struct {
	heads     int
	kvHeads   int
	headDim   int
	dRel      int
	relExtent int
	sliding   bool

	wq       *LinearWeight
	wk       *LinearWeight
	wv       *LinearWeight
	wr       *LinearWeight
	gateAttn *LinearWeight
	wo       *LinearWeight

	attnNorm   []float32
	qInputNorm []float32
	kInputNorm []float32
	vInputNorm []float32

	kSconv      []float32
	vSconv      []float32
	kStaticW    []float32
	vStaticW    []float32
	kWeightProj *LinearWeight
	vWeightProj *LinearWeight

	qL2Scale   []float32
	relL2Scale []float32
	relProj    []float32
	sinkProj   *LinearWeight
	attnSconv  []float32

	mlpNorm    []float32
	router     *LinearWeight
	routerBias []float32
	mlpSconv   []float32

	attnQueries [][]float32
	mlpQuery    []float32

	ctrlAttn gateController
	ctrlK    gateController
	ctrlV    gateController
	ctrlMLP  gateController
}

type LoopedMoEDecoder struct {
	cfg     LoopedMoEConfig
	read    TensorSliceReader
	experts backend.ResidentExpertExecutor

	embedNorm []float32
	finalNorm []float32
	unembed   *LinearWeight
	vocabHead VocabHeadExecutor

	outputQuery []float32
	msgQueries  [][][]float32
	layers      []loopedLayerWeights

	sconvKernel  int
	convKernel   int
	routeScale   float32
	denseFormat  WeightQuantFormat
	tensorPrefix string
	embedName    string

	kvFormat      LoopedKVFormat
	maxContextLen int
	hostOnly      bool
	denseQ4Cache  LoopedDenseQ4Reader

	embedMu    sync.Mutex
	embedCache map[int][]float32
	embedOrder []int

	deviceExec backend.LoopedMoEDeviceExecutor
	gpuActive  bool

	needleMu          sync.RWMutex
	needle            *MoENeedleV3
	needleHandle      backend.MoELoRAHandle
	needlePaused      bool
	needleSyncNeeded  bool
	attachedLoRA      []attachedLoRAProj
	attachedSpec      MoENeedleV3Spec
	routerBiasByLayer map[int][]float32
}

type cachedKVEntry struct {
	pos int
	k   []float32
	v   []float32
}

type layerSlotState struct {
	kConv        []float32
	vConv        []float32
	postAttnConv []float32
	postMLPConv  []float32
	kv           []cachedKVEntry
}

type LoopedMoEState struct {
	model   *LoopedMoEDecoder
	pos     int
	slots   []layerSlotState
	scratch *LoopedMoEScratch
	kvRings *LoopedKVSlotSet
}

type attachedLoRAProj struct {
	proj  backend.MoELoRAProjection
	a     []float32
	b     []float32
	scale float32
}

// Holds reusable token buffers.
type LoopedMoEScratch struct {
	greedyLogits  []float32
	embedCopy     []float32
	embedH        []float32
	finalH        []float32
	normedH       []float32
	qIn           []float32
	kIn           []float32
	vIn           []float32
	hAttn         []float32
	qRaw          []float32
	kRaw          []float32
	vRaw          []float32
	qTmp          []float32
	kTmp          []float32
	vTmp          []float32
	tmpMsg        []float32
	q             []float32
	kRawProj      []float32
	k             []float32
	vRawProj      []float32
	v             []float32
	rel           []float32
	sinks         []float32
	gate          []float32
	attnOut       []float32
	attnProj      []float32
	postAttn      []float32
	hMLP          []float32
	mlpNormed     []float32
	routerLogits  []float32
	routerBiasBuf []float32
	moeOut        []float32
	postMLP       []float32
	loraMid       []float32
}

func (s *LoopedMoEState) Position() int {
	if s == nil {
		return 0
	}
	return s.pos
}

func (m *LoopedMoEDecoder) newLoopedScratch() *LoopedMoEScratch {
	hidden := 0
	maxQ := 0
	maxKV := 0
	maxRel := 0
	maxHeads := 0
	maxExperts := 0
	if m != nil {
		hidden = m.cfg.HiddenSize
		maxExperts = m.cfg.numExperts()
		for i := range m.layers {
			lw := &m.layers[i]
			if v := lw.heads * lw.headDim; v > maxQ {
				maxQ = v
			}
			if v := lw.kvHeads * lw.headDim; v > maxKV {
				maxKV = v
			}
			if v := lw.heads * lw.dRel; v > maxRel {
				maxRel = v
			}
			if lw.heads > maxHeads {
				maxHeads = lw.heads
			}
			if lw.router != nil && lw.router.Rows > maxExperts {
				maxExperts = lw.router.Rows
			}
			if len(lw.routerBias) > maxExperts {
				maxExperts = len(lw.routerBias)
			}
		}
	}
	makeF := func(n int) []float32 {
		if n < 0 {
			n = 0
		}
		return make([]float32, n)
	}
	return &LoopedMoEScratch{
		embedCopy: makeF(hidden), embedH: makeF(hidden), finalH: makeF(hidden), normedH: makeF(hidden),
		qIn: makeF(hidden), kIn: makeF(hidden), vIn: makeF(hidden), hAttn: makeF(hidden),
		qRaw: makeF(hidden), kRaw: makeF(hidden), vRaw: makeF(hidden), qTmp: makeF(hidden), kTmp: makeF(hidden), vTmp: makeF(hidden), tmpMsg: makeF(hidden),
		q: makeF(maxQ), kRawProj: makeF(maxKV), k: makeF(maxKV), vRawProj: makeF(maxKV), v: makeF(maxKV),
		rel: makeF(maxRel), sinks: makeF(maxHeads), gate: makeF(maxQ), attnOut: makeF(maxQ), attnProj: makeF(hidden), postAttn: makeF(hidden),
		hMLP: makeF(hidden), mlpNormed: makeF(hidden), routerLogits: makeF(maxExperts), routerBiasBuf: makeF(maxExperts), moeOut: makeF(hidden), postMLP: makeF(hidden), loraMid: makeF(hidden),
	}
}

func (m *LoopedMoEDecoder) ensureScratch(state *LoopedMoEState) *LoopedMoEScratch {
	if state == nil {
		return m.newLoopedScratch()
	}
	if state.scratch == nil || (m != nil && len(state.scratch.qIn) != m.cfg.HiddenSize) {
		state.scratch = m.newLoopedScratch()
	}
	return state.scratch
}

func loopedZeroF32(dst []float32) {
	for i := range dst {
		dst[i] = 0
	}
}

func (m *LoopedMoEDecoder) embedRow(token int) ([]float32, error) {
	if m == nil {
		return nil, fmt.Errorf("nil looped MoE decoder")
	}
	m.embedMu.Lock()
	if m.embedCache == nil {
		m.embedCache = make(map[int][]float32)
	}
	if row, ok := m.embedCache[token]; ok {
		m.embedMu.Unlock()
		return row, nil
	}
	m.embedMu.Unlock()
	embedName := m.embedName
	if embedName == "" {
		embedName = m.tensorPrefix + "embed.weight"
	}
	rowIdx := int64(token)
	rawData, err := m.read(embedName, &rowIdx)
	if err != nil {
		return nil, fmt.Errorf("read embedding: %w", err)
	}
	raw, err := decodeFloatValues(rawData)
	if err != nil {
		return nil, err
	}
	if len(raw) != m.cfg.HiddenSize {
		return nil, fmt.Errorf("embedding row has %d values, want %d", len(raw), m.cfg.HiddenSize)
	}
	m.embedMu.Lock()
	defer m.embedMu.Unlock()
	if existing, ok := m.embedCache[token]; ok {
		return existing, nil
	}
	if len(m.embedCache) >= 4096 {
		for len(m.embedOrder) > 0 {
			oldest := m.embedOrder[0]
			m.embedOrder = m.embedOrder[1:]
			if _, present := m.embedCache[oldest]; present {
				delete(m.embedCache, oldest)
				break
			}
		}
		for len(m.embedCache) >= 4096 && len(m.embedOrder) > 0 {
			oldest := m.embedOrder[0]
			m.embedOrder = m.embedOrder[1:]
			delete(m.embedCache, oldest)
		}
	}
	m.embedCache[token] = raw
	m.embedOrder = append(m.embedOrder, token)
	return raw, nil
}

func loopedLinearF32(w *LinearWeight) []float32 {
	if w == nil || w.Rows <= 0 || w.Cols <= 0 {
		return nil
	}
	if w.Format == WeightFormatF32 && len(w.F32) == w.Rows*w.Cols {
		return append([]float32(nil), w.F32...)
	}
	out := make([]float32, w.Rows*w.Cols)
	row := make([]float32, w.Cols)
	for r := 0; r < w.Rows; r++ {
		if err := w.LookupRow(r, row); err != nil {
			return out
		}
		copy(out[r*w.Cols:], row)
	}
	return out
}

func loopedLinearQ4(w *LinearWeight) backend.Q4Projection {
	if w == nil || w.Rows <= 0 || w.Cols <= 0 {
		return backend.Q4Projection{}
	}
	if w.Format == WeightFormatQ4 {
		return backend.Q4Projection{Rows: w.Rows, Cols: w.Cols, Codes: append([]byte(nil), w.Q4...), Scales: append([]float32(nil), w.Scales...)}
	}
	vals := loopedLinearF32(w)
	qw, err := QuantizeLinearWeight(w.Rows, w.Cols, vals, WeightFormatQ4, DefaultQ4GroupSize)
	if err != nil {
		return backend.Q4Projection{Rows: w.Rows, Cols: w.Cols}
	}
	return backend.Q4Projection{Rows: w.Rows, Cols: w.Cols, Codes: qw.Q4, Scales: qw.Scales}
}

func loopedGateControllerDevice(gc gateController, gateRank int) backend.LoopedGateControllerWeights {
	return backend.LoopedGateControllerWeights{Down: loopedLinearQ4(gc.down), Forget: loopedLinearQ4(gc.forget), Gain: loopedLinearQ4(gc.gain), DownF32: loopedLinearF32(gc.down), ForgetF32: loopedLinearF32(gc.forget), GainF32: loopedLinearF32(gc.gain), GateRank: gateRank}
}

func loadLoopedMatrix(read TensorSliceReader, cache LoopedDenseQ4Reader, name string, rows, cols int, format WeightQuantFormat) (*LinearWeight, error) {
	if format == WeightFormatQ4 && cache != nil && cache.HasDenseQ4Cache() {
		codes, scales, ok, err := cache.DenseQ4Matrix(name, rows, cols)
		if err != nil {
			return nil, fmt.Errorf("dense q4 cache %s: %w", name, err)
		}
		if ok {
			gs := DefaultQ4GroupSize
			if gs <= 0 {
				gs = 64
			}
			bytesPerRow := (cols + 1) / 2
			groupsPerRow := (cols + gs - 1) / gs
			if len(codes) != rows*bytesPerRow {
				return nil, fmt.Errorf("dense q4 cache %s codes len %d, want %d", name, len(codes), rows*bytesPerRow)
			}
			if len(scales) != rows*groupsPerRow {
				return nil, fmt.Errorf("dense q4 cache %s scales len %d, want %d", name, len(scales), rows*groupsPerRow)
			}
			return &LinearWeight{Rows: rows, Cols: cols, Format: WeightFormatQ4, GroupSize: gs, Q4: append([]byte(nil), codes...), Scales: append([]float32(nil), scales...)}, nil
		}
	}
	return loadQuantizedMatrix(read, name, rows, cols, format)
}

func vecAdd(a []float32, b []float32) []float32 {
	n := len(a)
	if len(b) > n {
		n = len(b)
	}
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		var av float32
		var bv float32
		if i < len(a) {
			av = a[i]
		}
		if i < len(b) {
			bv = b[i]
		}
		out[i] = av + bv
	}
	return out
}

func loadFloatVector(read TensorSliceReader, name string, count int) ([]float32, error) {
	if count < 0 {
		return nil, fmt.Errorf("invalid tensor size for %s", name)
	}
	data, err := read(name, nil)
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", name, err)
	}
	vals, err := decodeFloatValues(data)
	if err != nil {
		return nil, fmt.Errorf("decode %s: %w", name, err)
	}
	if len(vals) != count {
		return nil, fmt.Errorf("tensor %s has %d values, want %d", name, len(vals), count)
	}
	return vals, nil
}

func loadQuantizedMatrix(read TensorSliceReader, name string, rows int, cols int, format WeightQuantFormat) (*LinearWeight, error) {
	if rows <= 0 || cols <= 0 {
		return nil, fmt.Errorf("invalid matrix shape for %s", name)
	}
	vals, err := readTensorSlice(read, name, nil, int64(rows), int64(cols))
	if err != nil {
		return nil, err
	}
	if format == "" || format == WeightFormatF32 {
		return NewLinearWeightF32(rows, cols, vals)
	}
	return QuantizeLinearWeight(rows, cols, vals, format, DefaultQ4GroupSize)
}

func denseFormatFor(denseFormat WeightQuantFormat, cols int) WeightQuantFormat {
	if denseFormat == WeightFormatQ4 && cols > 0 && cols%DefaultQ4GroupSize == 0 {
		return WeightFormatQ4
	}
	return WeightFormatF32
}

func loadWeightProjection(read TensorSliceReader, name string, rows int, cols int) (*LinearWeight, error) {
	w, err := loadQuantizedMatrix(read, name, rows, cols, WeightFormatF32)
	if err == nil {
		return w, nil
	}
	if !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	return loadQuantizedMatrix(read, name+".weight", rows, cols, WeightFormatF32)
}

// Resolves tensor prefix and embedding name.
func resolveLoopedTensorPrefix(read TensorSliceReader, explicit string) (string, string, error) {
	candidates := []string{explicit}
	if explicit == "" {
		candidates = []string{"model.llm.", "model.language_model.", "language_model.model.", "model.", ""}
	}
	for _, prefix := range candidates {
		for _, suffix := range []string{"embed.weight", "embed_tokens.weight"} {
			name := prefix + suffix
			if probeTensorExists(read, name) {
				return prefix, name, nil
			}
		}
	}
	return "", "", fmt.Errorf("embedding tensor not found: %w", os.ErrNotExist)
}

// Checks whether a tensor is readable.
func probeTensorExists(read TensorSliceReader, name string) bool {
	row := int64(0)
	if _, err := read(name, &row); err == nil {
		return true
	}
	_, err := read(name, nil)
	return err == nil
}

func NewLoopedMoEDecoder(cfg LoopedMoEConfig, read TensorSliceReader, experts backend.ResidentExpertExecutor, opts LoopedMoEOptions) (*LoopedMoEDecoder, error) {
	if read == nil || experts == nil || cfg.HiddenSize <= 0 || cfg.numLayers() <= 0 || cfg.VocabSize <= 0 {
		return nil, fmt.Errorf("invalid looped MoE decoder geometry")
	}
	cfg.resolveAliases()
	if cfg.LoopStart == 0 {
		cfg.LoopStart = cfg.LoopConfig.CoreStart
	}
	if cfg.LoopConfig.CoreStart == 0 {
		cfg.LoopConfig.CoreStart = cfg.LoopStart
	}
	if cfg.LoopEnd == 0 {
		cfg.LoopEnd = cfg.LoopConfig.CoreEnd
	}
	if cfg.LoopConfig.CoreEnd == 0 {
		cfg.LoopConfig.CoreEnd = cfg.LoopEnd
	}
	if cfg.LoopPasses == 0 {
		cfg.LoopPasses = cfg.LoopConfig.NumPasses
	}
	if cfg.LoopConfig.NumPasses == 0 {
		cfg.LoopConfig.NumPasses = cfg.LoopPasses
	}
	if cfg.LoopPasses <= 0 {
		cfg.LoopPasses = 1
	}
	if cfg.LoopConfig.NumPasses <= 0 {
		cfg.LoopConfig.NumPasses = cfg.LoopPasses
	}
	if cfg.GateRank == 0 {
		cfg.GateRank = cfg.LoopConfig.GateRank
	}
	if cfg.LoopConfig.GateRank == 0 {
		cfg.LoopConfig.GateRank = cfg.GateRank
	}
	if cfg.GateRank == 0 {
		cfg.GateRank = cfg.LoopGateRank
	}
	if cfg.LoopConfig.GateRank == 0 {
		cfg.LoopConfig.GateRank = cfg.GateRank
	}
	if cfg.SConvKernel == 0 {
		cfg.SConvKernel = cfg.convKernel()
	}
	if cfg.ConvKernel == 0 {
		cfg.ConvKernel = cfg.SConvKernel
	}
	if cfg.MoEIntermediate == 0 {
		if cfg.IntermediateSize != 0 {
			cfg.MoEIntermediate = cfg.IntermediateSize
		} else {
			cfg.MoEIntermediate = cfg.moeIntermediate()
		}
	}
	if cfg.UnpaddedVocabSize == 0 {
		cfg.UnpaddedVocabSize = cfg.VocabSize
	}
	cfg.normalizeLayerTypes()
	cfg.syncAliases()
	if cfg.ScoringFunc == "" {
		cfg.ScoringFunc = "sigmoid"
	}

	if soft, ok := experts.(backend.ResidentSoftcapExecutor); ok {
		if err := soft.SetSoftcaps(cfg.gateSoftcap(), cfg.upSoftcap()); err != nil {
			return nil, err
		}
	}

	hidden := cfg.HiddenSize
	numLayers := cfg.numLayers()
	denseFormat := opts.DenseFormat
	kvFormat, kvErr := ParseLoopedKVFormat(string(opts.KVFormat))
	if kvErr != nil {
		return nil, kvErr
	}

	routeScale := cfg.RouteScale
	if routeScale == 0 {
		routeScale = cfg.RoutedScalingFactor
	}
	if routeScale == 0 {
		routeScale = 1
	}

	sconvKernel := cfg.SConvKernel
	if sconvKernel <= 0 {
		sconvKernel = cfg.convKernel()
	}
	if sconvKernel <= 0 {
		sconvKernel = 1
	}
	convKernel := cfg.convKernel()
	if convKernel <= 0 {
		convKernel = cfg.ConvKernel
	}
	if convKernel <= 0 {
		convKernel = sconvKernel
	}
	if convKernel <= 0 {
		convKernel = 1
	}

	dRelCfg := cfg.DRel
	if dRelCfg == 0 {
		dRelCfg = cfg.RelDim
	}

	m := &LoopedMoEDecoder{
		cfg:           cfg,
		read:          read,
		experts:       experts,
		layers:        make([]loopedLayerWeights, numLayers),
		sconvKernel:   sconvKernel,
		convKernel:    convKernel,
		routeScale:    routeScale,
		denseFormat:   denseFormat,
		kvFormat:      kvFormat,
		maxContextLen: opts.MaxContextLen,
		hostOnly:      opts.HostOnly,
		denseQ4Cache:  opts.DenseQ4Cache,
		embedCache:    make(map[int][]float32),
	}

	var err error
	m.tensorPrefix, m.embedName, err = resolveLoopedTensorPrefix(read, opts.TensorPrefix)
	if err != nil {
		return nil, err
	}
	m.embedNorm, err = loadFloatVector(read, m.tensorPrefix+"embed_norm.weight", hidden)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			m.embedNorm = make([]float32, hidden)
			for i := range m.embedNorm {
				m.embedNorm[i] = 1
			}
		} else {
			return nil, err
		}
	}
	m.finalNorm, err = loadFloatVector(read, m.tensorPrefix+"norm.weight", hidden)
	if err != nil {
		return nil, err
	}

	unpadded := m.VocabSize()
	if unpadded <= 0 || unpadded > cfg.VocabSize {
		return nil, fmt.Errorf("invalid unpadded vocab size %d", unpadded)
	}
	unembedLoaded := false
	if denseFormat == WeightFormatQ4 && opts.DenseQ4Cache != nil && opts.DenseQ4Cache.HasDenseQ4Cache() {
		for _, candName := range []string{m.tensorPrefix + "unembed.weight", m.tensorPrefix + "lm_head.weight"} {
			codes, scales, ok, cerr := opts.DenseQ4Cache.DenseQ4Matrix(candName, unpadded, hidden)
			if cerr != nil {
				return nil, fmt.Errorf("dense q4 cache %s: %w", candName, cerr)
			}
			if !ok {
				continue
			}
			gs := DefaultQ4GroupSize
			if gs <= 0 {
				gs = 64
			}
			bytesPerRow := (hidden + 1) / 2
			groupsPerRow := (hidden + gs - 1) / gs
			if len(codes) != unpadded*bytesPerRow || len(scales) != unpadded*groupsPerRow {
				return nil, fmt.Errorf("dense q4 cache %s invalid shapes", candName)
			}
			if opts.VocabHead != nil && hidden%gs == 0 {
				if err := opts.VocabHead.LoadQ4VocabHead(unpadded, hidden, append([]byte(nil), codes...), append([]float32(nil), scales...)); err != nil {
					return nil, err
				}
				m.vocabHead = opts.VocabHead
			} else {
				m.unembed = &LinearWeight{Rows: unpadded, Cols: hidden, Format: WeightFormatQ4, GroupSize: gs, Q4: append([]byte(nil), codes...), Scales: append([]float32(nil), scales...)}
			}
			unembedLoaded = true
			break
		}
	}
	if !unembedLoaded {
		unembedVals, err := readTensorSlice(read, m.tensorPrefix+"unembed.weight", nil, int64(cfg.VocabSize), int64(hidden))
		if err != nil {
			if !errors.Is(err, os.ErrNotExist) {
				return nil, err
			}
			unembedVals, err = readTensorSlice(read, m.tensorPrefix+"lm_head.weight", nil, int64(cfg.VocabSize), int64(hidden))
			if err != nil {
				return nil, err
			}
		}
		unembedVals = unembedVals[:unpadded*hidden]
		if opts.VocabHead != nil && denseFormat == WeightFormatQ4 && hidden%DefaultQ4GroupSize == 0 {
			q4w, qerr := QuantizeLinearWeight(unpadded, hidden, unembedVals, WeightFormatQ4, DefaultQ4GroupSize)
			if qerr != nil {
				return nil, qerr
			}
			if err := opts.VocabHead.LoadQ4VocabHead(unpadded, hidden, q4w.Q4, q4w.Scales); err != nil {
				return nil, err
			}
			m.vocabHead = opts.VocabHead
		} else {
			format := WeightFormatF32
			if denseFormat != "" && hidden%DefaultQ4GroupSize == 0 {
				format = denseFormat
			}
			lw, qerr := QuantizeLinearWeight(unpadded, hidden, unembedVals, format, DefaultQ4GroupSize)
			if qerr != nil {
				return nil, qerr
			}
			m.unembed = lw
		}
	}

	for layer := 1; layer < numLayers; layer++ {
		_, _, _, _, sliding := cfg.LayerGeometry(layer)
		name := fmt.Sprintf("%sattn_res.attn_queries.%d", m.tensorPrefix, layer-1)
		if sliding {
			vals, verr := loadFloatVector(read, name, hidden)
			if verr != nil {
				return nil, verr
			}
			m.layers[layer].attnQueries = [][]float32{vals}
		} else {
			vals, verr := loadFloatVector(read, name, 3*hidden)
			if verr != nil {
				return nil, verr
			}
			m.layers[layer].attnQueries = [][]float32{
				append([]float32(nil), vals[0:hidden]...),
				append([]float32(nil), vals[hidden:2*hidden]...),
				append([]float32(nil), vals[2*hidden:3*hidden]...),
			}
		}
	}
	for layer := 0; layer < numLayers; layer++ {
		name := fmt.Sprintf("%sattn_res.mlp_queries.%d", m.tensorPrefix, layer)
		vals, verr := loadFloatVector(read, name, hidden)
		if verr != nil {
			return nil, verr
		}
		m.layers[layer].mlpQuery = vals
	}
	m.outputQuery, err = loadFloatVector(read, m.tensorPrefix+"attn_res.output_query", hidden)
	if err != nil {
		return nil, err
	}

	loopPasses := cfg.loopPasses()
	loopStart := cfg.loopStart()
	loopEnd := cfg.loopEnd()
	if loopPasses > 1 && loopEnd > loopStart {
		numLoop := loopEnd - loopStart
		crossQ, verr := loadFloatVector(read, m.tensorPrefix+"middle_cycle_cross_pass_queries", 2*numLoop*hidden)
		if verr != nil {
			return nil, verr
		}
		crossKV, verr := loadFloatVector(read, m.tensorPrefix+"middle_cycle_cross_pass_kv_queries", 2*numLoop*hidden)
		if verr != nil {
			return nil, verr
		}
		m.msgQueries = make([][][]float32, numLoop)
		for idx := 0; idx < numLoop; idx++ {
			q0 := append([]float32(nil), crossQ[(2*idx)*hidden:(2*idx+1)*hidden]...)
			q1 := append([]float32(nil), crossKV[(2*idx)*hidden:(2*idx+1)*hidden]...)
			q2 := append([]float32(nil), crossKV[(2*idx+1)*hidden:(2*idx+2)*hidden]...)
			q3 := append([]float32(nil), crossQ[(2*idx+1)*hidden:(2*idx+2)*hidden]...)
			m.msgQueries[idx] = [][]float32{q0, q1, q2, q3}
		}
	}

	numExperts := cfg.numExperts()
	gateRank := cfg.effectiveGateRank()

	for l := 0; l < numLayers; l++ {
		heads, kvHeads, headDim, relExtent, sliding := cfg.LayerGeometry(l)
		lw := &m.layers[l]
		lw.heads = heads
		lw.kvHeads = kvHeads
		lw.headDim = headDim
		lw.dRel = dRelCfg
		lw.relExtent = relExtent
		lw.sliding = sliding
		prefix := fmt.Sprintf("%slayers.%d", m.tensorPrefix, l)

		lw.wq, err = loadLoopedMatrix(read, opts.DenseQ4Cache, prefix+".attn.wq_du.weight", heads*headDim, hidden, denseFormatFor(denseFormat, hidden))
		if err != nil {
			return nil, err
		}
		lw.wk, err = loadLoopedMatrix(read, opts.DenseQ4Cache, prefix+".attn.wk_dv.weight", kvHeads*headDim, hidden, denseFormatFor(denseFormat, hidden))
		if err != nil {
			return nil, err
		}
		lw.wv, err = loadLoopedMatrix(read, opts.DenseQ4Cache, prefix+".attn.wv_dv.weight", kvHeads*headDim, hidden, denseFormatFor(denseFormat, hidden))
		if err != nil {
			return nil, err
		}
		lw.wr, err = loadLoopedMatrix(read, opts.DenseQ4Cache, prefix+".attn.wr_du.weight", heads*dRelCfg, hidden, denseFormatFor(denseFormat, hidden))
		if err != nil {
			return nil, err
		}
		lw.gateAttn, err = loadLoopedMatrix(read, opts.DenseQ4Cache, prefix+".attn.gate_attn.weight", heads*headDim, hidden, denseFormatFor(denseFormat, hidden))
		if err != nil {
			return nil, err
		}
		lw.wo, err = loadLoopedMatrix(read, opts.DenseQ4Cache, prefix+".attn.wo_ud.weight", hidden, heads*headDim, denseFormatFor(denseFormat, heads*headDim))
		if err != nil {
			return nil, err
		}

		if sliding {
			lw.attnNorm, err = loadFloatVector(read, prefix+".attn_norm.weight", hidden)
			if err != nil {
				return nil, err
			}
			lw.kSconv, err = loadFloatVector(read, prefix+".attn.k_sconv.weight", kvHeads*headDim*sconvKernel)
			if err != nil {
				return nil, err
			}
			lw.vSconv, err = loadFloatVector(read, prefix+".attn.v_sconv.weight", kvHeads*headDim*sconvKernel)
			if err != nil {
				return nil, err
			}
		} else {
			lw.qInputNorm, err = loadFloatVector(read, prefix+".q_input_norm.weight", hidden)
			if err != nil {
				return nil, err
			}
			lw.kInputNorm, err = loadFloatVector(read, prefix+".k_input_norm.weight", hidden)
			if err != nil {
				return nil, err
			}
			lw.vInputNorm, err = loadFloatVector(read, prefix+".v_input_norm.weight", hidden)
			if err != nil {
				return nil, err
			}
			lw.kStaticW, err = loadFloatVector(read, prefix+".attn.k_sconv.static_w", sconvKernel*kvHeads*headDim)
			if err != nil {
				return nil, err
			}
			lw.vStaticW, err = loadFloatVector(read, prefix+".attn.v_sconv.static_w", sconvKernel*kvHeads*headDim)
			if err != nil {
				return nil, err
			}
			lw.kWeightProj, err = loadWeightProjection(read, prefix+".attn.k_sconv.weight_proj", kvHeads*sconvKernel, hidden)
			if err != nil {
				return nil, err
			}
			lw.vWeightProj, err = loadWeightProjection(read, prefix+".attn.v_sconv.weight_proj", kvHeads*sconvKernel, hidden)
			if err != nil {
				return nil, err
			}
		}

		lw.qL2Scale, err = loadFloatVector(read, prefix+".attn.q_l2_clip.scale", heads*headDim)
		if err != nil {
			return nil, err
		}
		lw.relL2Scale, err = loadFloatVector(read, prefix+".attn.rel_l2_clip.scale", heads*dRelCfg)
		if err != nil {
			return nil, err
		}
		lw.relProj, err = loadFloatVector(read, prefix+".attn.rel_logits_proj.proj", dRelCfg*relExtent)
		if err != nil {
			return nil, err
		}
		lw.sinkProj, err = loadQuantizedMatrix(read, prefix+".attn.attn_sink_proj.weight", heads, hidden, WeightFormatF32)
		if err != nil {
			return nil, err
		}
		lw.attnSconv, err = loadFloatVector(read, prefix+".attn_sconv.weight", hidden*convKernel)
		if err != nil {
			return nil, err
		}
		lw.mlpNorm, err = loadFloatVector(read, prefix+".mlp_norm.weight", hidden)
		if err != nil {
			return nil, err
		}
		lw.router, err = loadQuantizedMatrix(read, prefix+".mlp.gate.weight", numExperts, hidden, WeightFormatF32)
		if err != nil {
			return nil, err
		}
		lw.routerBias, err = loadFloatVector(read, prefix+".mlp.gate.bias", numExperts)
		if err != nil {
			return nil, err
		}
		lw.mlpSconv, err = loadFloatVector(read, prefix+".mlp_sconv.weight", hidden*convKernel)
		if err != nil {
			return nil, err
		}

		if cfg.IsLoopLayer(l) && loopPasses > 1 {
			type ctrlItem struct {
				name string
				dst  *gateController
			}
			items := []ctrlItem{
				{"attn", &lw.ctrlAttn},
				{"k", &lw.ctrlK},
				{"v", &lw.ctrlV},
				{"mlp", &lw.ctrlMLP},
			}
			for _, item := range items {
				base := fmt.Sprintf("%s.controllers.%s", prefix, item.name)
				item.dst.down, err = loadQuantizedMatrix(read, base+".down_weight", gateRank, 2*hidden, WeightFormatF32)
				if err != nil {
					return nil, err
				}
				item.dst.forget, err = loadQuantizedMatrix(read, base+".forget_weight", hidden, gateRank, WeightFormatF32)
				if err != nil {
					return nil, err
				}
				item.dst.gain, err = loadQuantizedMatrix(read, base+".gain_weight", hidden, gateRank, WeightFormatF32)
				if err != nil {
					return nil, err
				}
			}
		}
	}
	if !opts.HostOnly {
		if exec, ok := experts.(backend.LoopedMoEDeviceExecutor); ok && exec != nil {
			if err := exec.InitLoopedDevice(m.deviceModelConfig()); err != nil {
				return nil, err
			}
			for l := 0; l < numLayers; l++ {
				if err := exec.LoadLoopedDenseLayer(m.deviceLayerWeights(l)); err != nil {
					return nil, err
				}
			}
			m.deviceExec = exec
			m.gpuActive = true
		}
	}
	return m, nil
}

func (m *LoopedMoEDecoder) deviceModelConfig() backend.LoopedModelDeviceConfig {
	cfg := m.cfg
	msg := make([][][]float32, len(m.msgQueries))
	for i := range m.msgQueries {
		msg[i] = make([][]float32, len(m.msgQueries[i]))
		for j := range m.msgQueries[i] {
			msg[i][j] = append([]float32(nil), m.msgQueries[i][j]...)
		}
	}
	return backend.LoopedModelDeviceConfig{Hidden: cfg.HiddenSize, NumLayers: cfg.numLayers(), LoopStart: cfg.loopStart(), LoopEnd: cfg.loopEnd(), LoopPasses: cfg.loopPasses(), GateRank: cfg.effectiveGateRank(), AttnResBlockSize: cfg.AttnResBlockSize, NumExperts: cfg.numExperts(), TopK: cfg.expertsPerToken(), VocabRows: m.VocabSize(), RMSNormEps: cfg.RMSNormEpsilon, RouteScale: m.routeScale, FinalSoftcap: cfg.FinalLogitSoftcapping, ScoringFunc: cfg.scoringFunc(), KVFormat: string(loopedKVFormatOrDefault(m.kvFormat)), MaxContextLen: m.maxContextLen, EmbedNorm: append([]float32(nil), m.embedNorm...), FinalNorm: append([]float32(nil), m.finalNorm...), OutputQuery: append([]float32(nil), m.outputQuery...), MsgQueries: msg}
}

func (m *LoopedMoEDecoder) deviceLayerWeights(layer int) backend.LoopedLayerDenseWeightsQ4 {
	lw := &m.layers[layer]
	cfg := m.cfg
	gateRank := cfg.effectiveGateRank()
	slidingWindow := cfg.slidingWindowSize()
	if slidingWindow <= 0 {
		slidingWindow = lw.relExtent
	}
	attnQueries := make([][]float32, len(lw.attnQueries))
	for i := range lw.attnQueries {
		attnQueries[i] = append([]float32(nil), lw.attnQueries[i]...)
	}
	clone := func(v []float32) []float32 { return append([]float32(nil), v...) }
	wrF32 := loopedLinearF32(lw.wr)
	return backend.LoopedLayerDenseWeightsQ4{
		Layer: layer, Heads: lw.heads, KVHeads: lw.kvHeads, HeadDim: lw.headDim, DRel: lw.dRel, RelExtent: lw.relExtent, SConvKernel: m.sconvKernel, ConvKernel: m.convKernel, SlidingWindow: slidingWindow, Sliding: lw.sliding,
		QKClip: cfg.QKL2ClipThreshold, RelClip: cfg.RelL2ClipThreshold, LogFloorAlpha: cfg.LogScalingAlpha, LogFloor: cfg.LogScalingNFloor,
		WQ: loopedLinearQ4(lw.wq), WK: loopedLinearQ4(lw.wk), WV: loopedLinearQ4(lw.wv), WR: loopedLinearQ4(lw.wr), GateAttn: loopedLinearQ4(lw.gateAttn), WO: loopedLinearQ4(lw.wo),
		WRF32: wrF32, RouterF32: loopedLinearF32(lw.router), SinkProjF32: loopedLinearF32(lw.sinkProj), KWeightProjF32: loopedLinearF32(lw.kWeightProj), VWeightProjF32: loopedLinearF32(lw.vWeightProj),
		AttnNorm: clone(lw.attnNorm), QInputNorm: clone(lw.qInputNorm), KInputNorm: clone(lw.kInputNorm), VInputNorm: clone(lw.vInputNorm),
		KSConv: clone(lw.kSconv), VSConv: clone(lw.vSconv), KStaticW: clone(lw.kStaticW), VStaticW: clone(lw.vStaticW), QL2Scale: clone(lw.qL2Scale), RelL2Scale: clone(lw.relL2Scale), RelProj: clone(lw.relProj), AttnSConv: clone(lw.attnSconv),
		MLPNorm: clone(lw.mlpNorm), RouterBias: clone(lw.routerBias), MLPSConv: clone(lw.mlpSconv), MLPQuery: clone(lw.mlpQuery), AttnQueries: attnQueries,
		CtrlAttn: loopedGateControllerDevice(lw.ctrlAttn, gateRank), CtrlK: loopedGateControllerDevice(lw.ctrlK, gateRank), CtrlV: loopedGateControllerDevice(lw.ctrlV, gateRank), CtrlMLP: loopedGateControllerDevice(lw.ctrlMLP, gateRank),
	}
}

func (m *LoopedMoEDecoder) Config() LoopedMoEConfig {
	if m == nil {
		return LoopedMoEConfig{}
	}
	return m.cfg
}

func (m *LoopedMoEDecoder) VocabSize() int {
	if m == nil {
		return 0
	}
	if m.cfg.UnpaddedVocabSize > 0 {
		return m.cfg.UnpaddedVocabSize
	}
	return m.cfg.VocabSize
}

func (m *LoopedMoEDecoder) physicalLayerForSlot(slot int) int {
	cfg := m.cfg
	numLayers := cfg.numLayers()
	loopStart := cfg.loopStart()
	loopEnd := cfg.loopEnd()
	loopPasses := cfg.loopPasses()
	core := loopEnd - loopStart
	phys := slot
	if core > 0 && loopPasses > 1 {
		if slot < loopStart {
			phys = slot
		} else if slot < loopStart+loopPasses*core {
			phys = loopStart + (slot-loopStart)%core
		} else {
			phys = slot - (loopPasses-1)*core
		}
	}
	if phys < 0 {
		phys = 0
	}
	if numLayers > 0 && phys >= numLayers {
		phys = numLayers - 1
	}
	return phys
}

func (m *LoopedMoEDecoder) NewState() *LoopedMoEState {
	state, _ := m.newStateChecked()
	return state
}

// Serving must not begin a fresh request on a previous client's GPU state.
func (m *LoopedMoEDecoder) newStateChecked() (*LoopedMoEState, error) {
	if m == nil {
		return &LoopedMoEState{}, nil
	}
	total := m.cfg.TotalLogicalLayers()
	if total < 0 {
		total = 0
	}
	state := &LoopedMoEState{model: m, slots: make([]layerSlotState, total)}
	initSlot := func(slotIdx int, phys int) {
		if slotIdx < 0 || slotIdx >= len(state.slots) || phys < 0 || phys >= len(m.layers) {
			return
		}
		lw := &m.layers[phys]
		kvDim := lw.kvHeads * lw.headDim
		if kvDim < 0 {
			kvDim = 0
		}
		kHist := 0
		if m.sconvKernel > 1 {
			kHist = m.sconvKernel - 1
		}
		cHist := 0
		if m.convKernel > 1 {
			cHist = m.convKernel - 1
		}
		state.slots[slotIdx].kConv = make([]float32, kvDim*kHist)
		state.slots[slotIdx].vConv = make([]float32, kvDim*kHist)
		state.slots[slotIdx].postAttnConv = make([]float32, m.cfg.HiddenSize*cHist)
		state.slots[slotIdx].postMLPConv = make([]float32, m.cfg.HiddenSize*cHist)
	}
	loopPasses := m.cfg.loopPasses()
	for l := range m.layers {
		passes := 1
		if m.cfg.IsLoopLayer(l) && loopPasses > 1 {
			passes = loopPasses
		}
		for p := 0; p < passes; p++ {
			initSlot(m.cfg.LogicalCacheSlot(l, p), l)
		}
	}
	for idx := range state.slots {
		if state.slots[idx].kConv == nil {
			initSlot(idx, m.physicalLayerForSlot(idx))
		}
		if state.slots[idx].kConv == nil {
			state.slots[idx].kConv = []float32{}
			state.slots[idx].vConv = []float32{}
			state.slots[idx].postAttnConv = []float32{}
			state.slots[idx].postMLPConv = []float32{}
		}
	}
	state.kvRings = m.buildKVSlotSet(len(state.slots))
	state.scratch = m.newLoopedScratch()
	if m.gpuActive && m.deviceExec != nil {
		return state, m.deviceExec.ResetLoopedStateGPU()
	}
	return state, nil
}

func (m *LoopedMoEDecoder) prefillPromptPrefix(state *LoopedMoEState, prefix []int) error {
	if len(prefix) == 0 {
		return nil
	}
	if m.gpuActive && m.deviceExec != nil {
		if bpe, ok := m.deviceExec.(backend.LoopedMoEBatchPrefillExecutor); ok {
			rows := make([][]float32, len(prefix))
			for i, tok := range prefix {
				if tok < 0 || tok >= m.cfg.VocabSize {
					return fmt.Errorf("invalid token %d", tok)
				}
				raw, err := m.embedRow(tok)
				if err != nil {
					return err
				}
				rows[i] = append([]float32(nil), raw...)
			}
			if err := bpe.PrefillLoopedTokensGPU(rows, m.cfg.loopPasses()); err != nil {
				return err
			}
			state.pos += len(prefix)
			return nil
		}
	}
	if !m.gpuActive && state != nil && state.model == m && state.kvRings != nil {
		for _, ring := range state.kvRings.rings {
			ring.ensureStorage(min(ring.capacity, ring.count+len(prefix)+1))
		}
	}
	for _, tok := range prefix {
		if err := m.stepTokenNoLogits(state, tok); err != nil {
			return err
		}
	}
	return nil
}

func (m *LoopedMoEDecoder) Prefill(state *LoopedMoEState, tokens []int, logits []float32) error {
	if m == nil {
		return fmt.Errorf("nil looped MoE decoder")
	}
	if len(tokens) == 0 {
		return fmt.Errorf("empty prompt")
	}
	if state == nil {
		return fmt.Errorf("nil looped MoE state")
	}
	if err := m.prefillPromptPrefix(state, tokens[:len(tokens)-1]); err != nil {
		return err
	}
	if err := m.DecodeStep(state, tokens[len(tokens)-1], logits); err != nil {
		return err
	}
	return nil
}

func (m *LoopedMoEDecoder) DecodeStep(state *LoopedMoEState, token int, logits []float32) error {
	return m.stepToken(state, token, logits)
}

// Holds token activations.
type LoopedTokenTrace struct {
	Token       int
	Pos         int
	MaxPass     int
	Embedding   []float32
	Hidden      []float32
	Normed      []float32
	Final       []float32
	FinalHidden []float32
	Logits      []float32
	Layers      []LoopedLayerTrace
}

// Holds layer activations.
type LoopedLayerTrace struct {
	Layer        int
	Pass         int
	Input        []float32
	Hidden       []float32
	HAttn        []float32
	QIn          []float32
	KIn          []float32
	VIn          []float32
	AttnInput    []float32
	Q            []float32
	K            []float32
	V            []float32
	Rel          []float32
	Sinks        []float32
	Gate         []float32
	AttnOut      []float32
	AttnProj     []float32
	PostAttn     []float32
	HMLP         []float32
	MLPInput     []float32
	Normed       []float32
	MLPNormed    []float32
	RouterInput  []float32
	RouterLogits []float32
	RouterBias   []float32
	MoeOut       []float32
	PostMLP      []float32
	Output       []float32
}

// Attaches needle adapter.
func (m *LoopedMoEDecoder) AttachNeedle(needle *MoENeedleV3) error {
	if m == nil {
		return fmt.Errorf("nil looped MoE decoder")
	}
	if needle == nil {
		return fmt.Errorf("nil v3 needle")
	}
	geom := ComputeLoopedGeometryHash(m.cfg)
	for _, cand := range []string{needle.Spec.GeometryHash, needle.Spec.NeedleSpec.BaseGeometryHash} {
		if cand != "" && !strings.EqualFold(cand, geom) {
			return fmt.Errorf("needle geometry hash mismatch")
		}
	}
	specCopy := needle.Spec
	v3SyncSpec(&specCopy)
	attached := make([]attachedLoRAProj, 0, len(needle.Weights.Projections))
	biasMap := make(map[int][]float32)
	for _, p := range needle.Weights.Projections {
		if p.Target != "" && !backend.ValidMoENeedleTarget(p.Target) {
			return fmt.Errorf("invalid needle target %q", p.Target)
		}
		ap := attachedLoRAProj{proj: p, scale: v3ProjScaleForSpec(p, specCopy)}
		if p.Rank > 0 {
			aF, bF, err := v3ProjF32AB(p)
			if err != nil {
				return err
			}
			ap.a = append([]float32(nil), aF...)
			ap.b = append([]float32(nil), bF...)
			ap.proj.AF32 = append([]float32(nil), aF...)
			ap.proj.BF32 = append([]float32(nil), bF...)
		}
		attached = append(attached, ap)
		if p.Target == backend.MoETargetRouterBias && len(p.BiasDelta) > 0 {
			biasMap[p.Layer] = append([]float32(nil), p.BiasDelta...)
		}
	}
	m.needleMu.Lock()
	defer m.needleMu.Unlock()
	var handle backend.MoELoRAHandle
	if m.gpuActive && m.deviceExec != nil {
		weights := needle.Weights
		if weights.AdapterID == "" {
			weights.AdapterID = specCopy.ID
		}
		if weights.Digest == "" {
			weights.Digest = needle.PayloadSHA256
		}
		if weights.InferenceClass == "" {
			weights.InferenceClass = string(specCopy.InferenceClass)
		}
		h, err := m.deviceExec.LoadLoopedLoRA(weights)
		if err != nil {
			return err
		}
		if err := m.deviceExec.SetActiveLoopedLoRA(h); err != nil {
			_ = h.Release()
			return err
		}
		handle = h
	}
	oldHandle := m.needleHandle
	m.needle = needle
	m.attachedSpec = specCopy
	m.attachedLoRA = attached
	m.routerBiasByLayer = biasMap
	m.needleHandle = handle
	m.needlePaused, m.needleSyncNeeded = false, false
	if oldHandle != nil {
		_ = oldHandle.Release()
	}
	return nil
}

// setNeedleActive switches between the installed adapter and base weights
// without re-uploading either. The serving slot serializes whole requests.
func (m *LoopedMoEDecoder) setNeedleActive(active bool) error {
	m.needleMu.Lock()
	defer m.needleMu.Unlock()
	if m.needle == nil {
		return fmt.Errorf("no looped MoE needle installed")
	}
	if !m.needleSyncNeeded && m.needlePaused == !active {
		return nil
	}
	if m.needleHandle != nil {
		var handle backend.MoELoRAHandle
		if active {
			handle = m.needleHandle
		}
		if err := m.deviceExec.SetActiveLoopedLoRA(handle); err != nil {
			// A device can switch handles before refreshing router biases.
			// Require an explicit refresh before the next generation.
			m.needleSyncNeeded = true
			return fmt.Errorf("switch looped MoE needle: %w", err)
		}
	}
	m.needlePaused, m.needleSyncNeeded = !active, false
	return nil
}

// Detaches needle adapter.
func (m *LoopedMoEDecoder) DetachNeedle() error {
	if m == nil {
		return fmt.Errorf("nil looped MoE decoder")
	}
	m.needleMu.Lock()
	defer m.needleMu.Unlock()
	oldHandle := m.needleHandle
	m.needle = nil
	m.needleHandle = nil
	m.needlePaused, m.needleSyncNeeded = false, false
	m.attachedLoRA = nil
	m.routerBiasByLayer = nil
	m.attachedSpec = MoENeedleV3Spec{}
	if oldHandle == nil {
		return nil
	}
	var retErr error
	if m.gpuActive && m.deviceExec != nil {
		if err := m.deviceExec.SetActiveLoopedLoRA(nil); err != nil {
			retErr = err
		}
	}
	if err := oldHandle.Release(); err != nil && retErr == nil {
		retErr = err
	}
	return retErr
}

func (m *LoopedMoEDecoder) hasRouterBiasDelta(layer int) bool {
	if m == nil || m.needlePaused || len(m.routerBiasByLayer) == 0 {
		return false
	}
	if _, ok := m.routerBiasByLayer[layer]; ok {
		return true
	}
	_, ok := m.routerBiasByLayer[-1]
	return ok
}

func (m *LoopedMoEDecoder) routerBiasForLayer(state *LoopedMoEState, layer int, base []float32) []float32 {
	if m == nil || !m.hasRouterBiasDelta(layer) {
		return base
	}
	delta, ok := m.routerBiasByLayer[layer]
	if !ok {
		delta = m.routerBiasByLayer[-1]
	}
	scr := m.ensureScratch(state)
	buf := scr.routerBiasBuf
	if len(buf) < len(base) {
		buf = make([]float32, len(base))
		scr.routerBiasBuf = buf
	}
	copy(buf, base)
	for i := 0; i < len(base) && i < len(delta); i++ {
		buf[i] += delta[i]
	}
	return buf[:len(base)]
}

func (m *LoopedMoEDecoder) applyLoRA(state *LoopedMoEState, layer int, target backend.MoENeedleTarget, x, dst []float32) {
	if m == nil || m.needlePaused || len(dst) == 0 || len(x) == 0 {
		return
	}
	for idx := range m.attachedLoRA {
		ap := &m.attachedLoRA[idx]
		p := ap.proj
		if p.Target != target || len(ap.a) == 0 || len(ap.b) == 0 {
			continue
		}
		if target != backend.MoETargetVocabHead && p.Layer >= 0 && p.Layer != layer {
			continue
		}
		if len(x) != p.InDim {
			continue
		}
		outDim := p.OutDim
		if target == backend.MoETargetVocabHead {
			if len(dst) < outDim {
				outDim = len(dst)
			}
		} else if len(dst) != outDim {
			continue
		}
		if outDim > len(dst) {
			outDim = len(dst)
		}
		rank := p.Rank
		if rank <= 0 {
			continue
		}
		var mid []float32
		if state != nil && state.scratch != nil && len(state.scratch.loraMid) >= rank {
			mid = state.scratch.loraMid[:rank]
		} else {
			mid = make([]float32, rank)
			if state != nil && state.scratch != nil {
				state.scratch.loraMid = mid
			}
		}
		for k := 0; k < rank; k++ {
			var dot float32
			row := ap.a[k*p.InDim : (k+1)*p.InDim]
			for j := 0; j < p.InDim; j++ {
				dot += row[j] * x[j]
			}
			mid[k] = dot
		}
		scale := ap.scale
		for r := 0; r < outDim; r++ {
			var dot float32
			row := ap.b[r*rank : (r+1)*rank]
			for k := 0; k < rank; k++ {
				dot += row[k] * mid[k]
			}
			dst[r] += scale * dot
		}
	}
}

func loopedArgmax(logits []float32) int {
	best := 0
	for i := 1; i < len(logits); i++ {
		if logits[i] > logits[best] {
			best = i
		}
	}
	return best
}

// PrefillGreedy runs prompt greedily.
func (m *LoopedMoEDecoder) PrefillGreedy(state *LoopedMoEState, tokens []int) (int, error) {
	if m == nil {
		return 0, fmt.Errorf("nil looped MoE decoder")
	}
	if state == nil {
		return 0, fmt.Errorf("nil looped MoE state")
	}
	if len(tokens) == 0 {
		return 0, fmt.Errorf("empty prompt")
	}
	if err := m.prefillPromptPrefix(state, tokens[:len(tokens)-1]); err != nil {
		return 0, err
	}
	return m.DecodeStepGreedy(state, tokens[len(tokens)-1])
}

// DecodeStepGreedy runs token returning argmax.
func (m *LoopedMoEDecoder) DecodeStepGreedy(state *LoopedMoEState, token int) (int, error) {
	if m == nil {
		return 0, fmt.Errorf("nil looped MoE decoder")
	}
	return m.greedyWithPasses(state, token, m.cfg.loopPasses())
}

func (m *LoopedMoEDecoder) greedyWithPasses(state *LoopedMoEState, token, passes int) (int, error) {
	if state == nil || state.model != m {
		return 0, fmt.Errorf("looped MoE requires a state from this decoder")
	}
	if token < 0 || token >= m.cfg.VocabSize {
		return 0, fmt.Errorf("invalid token %d", token)
	}
	if m.gpuActive && m.deviceExec != nil {
		raw, err := m.embedRow(token)
		if err != nil {
			return 0, err
		}
		scr := m.ensureScratch(state)
		if len(scr.embedCopy) < len(raw) {
			scr.embedCopy = make([]float32, len(raw))
		}
		copy(scr.embedCopy, raw)
		var nextTok int
		if fe, ok := m.deviceExec.(backend.LoopedMoEFastExecutor); ok {
			tok, err := fe.DecodeGreedyLoopedTokenGPU(scr.embedCopy[:len(raw)], passes)
			if err != nil {
				return 0, err
			}
			nextTok = int(tok)
		} else {
			tok, err := m.deviceExec.ForwardLoopedTokenGPU(scr.embedCopy[:len(raw)], false, nil, passes)
			if err != nil {
				return 0, err
			}
			nextTok = int(tok)
		}
		state.pos++
		return nextTok, nil
	}
	scr := m.ensureScratch(state)
	if len(scr.greedyLogits) != m.VocabSize() {
		scr.greedyLogits = make([]float32, m.VocabSize())
	}
	logits := scr.greedyLogits
	if len(logits) == 0 {
		return 0, fmt.Errorf("looped MoE decoder has empty vocabulary")
	}
	if err := m.forwardTokenCPU(state, token, logits, passes, nil); err != nil {
		return 0, err
	}
	return loopedArgmax(logits), nil
}

// SupportsTopKGPU reports compact device top-k support.
func (m *LoopedMoEDecoder) SupportsTopKGPU() bool {
	if m == nil || !m.gpuActive || m.deviceExec == nil {
		return false
	}
	_, ok := m.deviceExec.(backend.LoopedMoETopKExecutor)
	return ok
}

// PrefillTopK runs prompt returning compact top-k logits.
func (m *LoopedMoEDecoder) PrefillTopK(state *LoopedMoEState, tokens []int) (backend.LoopedTopKResult, error) {
	if m == nil {
		return backend.LoopedTopKResult{}, fmt.Errorf("nil looped MoE decoder")
	}
	if state == nil {
		return backend.LoopedTopKResult{}, fmt.Errorf("nil looped MoE state")
	}
	if len(tokens) == 0 {
		return backend.LoopedTopKResult{}, fmt.Errorf("empty prompt")
	}
	if err := m.prefillPromptPrefix(state, tokens[:len(tokens)-1]); err != nil {
		return backend.LoopedTopKResult{}, err
	}
	return m.DecodeStepTopK(state, tokens[len(tokens)-1])
}

// DecodeStepTopK runs one token returning compact top-k logits.
func (m *LoopedMoEDecoder) DecodeStepTopK(state *LoopedMoEState, token int) (backend.LoopedTopKResult, error) {
	if m == nil {
		return backend.LoopedTopKResult{}, fmt.Errorf("nil looped MoE decoder")
	}
	if state == nil || state.model != m {
		return backend.LoopedTopKResult{}, fmt.Errorf("looped MoE requires a state from this decoder")
	}
	if token < 0 || token >= m.cfg.VocabSize {
		return backend.LoopedTopKResult{}, fmt.Errorf("invalid token %d", token)
	}
	if m.gpuActive && m.deviceExec != nil {
		if tk, ok := m.deviceExec.(backend.LoopedMoETopKExecutor); ok {
			raw, err := m.embedRow(token)
			if err != nil {
				return backend.LoopedTopKResult{}, err
			}
			scr := m.ensureScratch(state)
			if len(scr.embedCopy) < len(raw) {
				scr.embedCopy = make([]float32, len(raw))
			}
			copy(scr.embedCopy, raw)
			res, err := tk.DecodeTopKLoopedTokenGPU(scr.embedCopy[:len(raw)], m.cfg.loopPasses())
			if err != nil {
				return backend.LoopedTopKResult{}, err
			}
			state.pos++
			return res, nil
		}
	}
	logits := make([]float32, m.VocabSize())
	if len(logits) == 0 {
		return backend.LoopedTopKResult{}, fmt.Errorf("looped MoE decoder has empty vocabulary")
	}
	if err := m.DecodeStep(state, token, logits); err != nil {
		return backend.LoopedTopKResult{}, err
	}
	return extractLoopedTopKFromLogits(logits, 64), nil
}

func extractLoopedTopKFromLogits(logits []float32, k int) backend.LoopedTopKResult {
	if len(logits) == 0 {
		return backend.LoopedTopKResult{}
	}
	if k <= 0 || k > len(logits) {
		k = len(logits)
	}
	items := topLogits(logits, k, 1)
	maxVal := items[0].score
	var sum float64
	for _, v := range logits {
		d := float64(v) - maxVal
		if d > -24.0 {
			sum += math.Exp(d)
		}
	}
	ids := make([]int32, k)
	vals := make([]float32, k)
	for i := 0; i < k; i++ {
		ids[i] = items[i].id
		vals[i] = logits[items[i].id]
	}
	return backend.LoopedTopKResult{
		IDs:      ids,
		Logits:   vals,
		LogZ:     float32(maxVal + math.Log(sum)),
		MaxLogit: float32(maxVal),
	}
}

func (m *LoopedMoEDecoder) GenerateGreedy(state *LoopedMoEState, prompt []int, maxNewTokens int, eosTokens []int) ([]int, error) {
	if m == nil {
		return nil, fmt.Errorf("nil looped MoE decoder")
	}
	if state == nil {
		return nil, fmt.Errorf("nil looped MoE state")
	}
	if len(prompt) == 0 {
		return nil, fmt.Errorf("empty prompt")
	}
	if maxNewTokens <= 0 {
		if err := m.Prefill(state, prompt, nil); err != nil {
			return nil, err
		}
		return make([]int, 0), nil
	}
	tok, err := m.PrefillGreedy(state, prompt)
	if err != nil {
		return nil, err
	}
	out := make([]int, 0)
	for step := 0; step < maxNewTokens; step++ {
		out = append(out, tok)
		if tok == m.cfg.EndToken || slices.Contains(eosTokens, tok) {
			break
		}
		if step == maxNewTokens-1 {
			break
		}
		tok, err = m.DecodeStepGreedy(state, tok)
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

func (m *LoopedMoEDecoder) callForwardLayer(state *LoopedMoEState, layer int, pass int, hIn []float32, blockStates [][]float32, messages [][]float32, trace *LoopedTokenTrace) ([]float32, error) {
	var lt *LoopedLayerTrace
	if trace != nil {
		trace.Layers = append(trace.Layers, LoopedLayerTrace{Layer: layer, Pass: pass})
		lt = &trace.Layers[len(trace.Layers)-1]
	}
	return m.forwardLayer(state, layer, pass, hIn, blockStates, messages, lt)
}

// Runs training forward pass.
func (m *LoopedMoEDecoder) ForwardLoopedTokenTrain(state *LoopedMoEState, token int, maxPass int) ([]float32, *LoopedTokenTrace, error) {
	if m == nil {
		return nil, nil, fmt.Errorf("nil looped MoE decoder")
	}
	if state == nil || state.model != m {
		return nil, nil, fmt.Errorf("looped MoE requires a state from this decoder")
	}
	logits := make([]float32, m.VocabSize())
	trace := &LoopedTokenTrace{Token: token, Pos: state.pos, MaxPass: maxPass}
	if err := m.forwardTokenCPU(state, token, logits, maxPass, trace); err != nil {
		return nil, nil, err
	}
	return logits, trace, nil
}

// Runs training forward pass.
func ForwardLoopedTokenTrain(state *LoopedMoEState, token int, maxPass int) ([]float32, *LoopedTokenTrace, error) {
	if state == nil || state.model == nil {
		return nil, nil, fmt.Errorf("looped MoE requires a state from this decoder")
	}
	return state.model.ForwardLoopedTokenTrain(state, token, maxPass)
}

func (m *LoopedMoEDecoder) stepToken(state *LoopedMoEState, token int, logits []float32) error {
	if m == nil {
		return fmt.Errorf("nil looped MoE decoder")
	}
	if state == nil || state.model != m {
		return fmt.Errorf("looped MoE requires a state from this decoder")
	}
	if token < 0 || token >= m.cfg.VocabSize {
		return fmt.Errorf("invalid token %d", token)
	}
	outLen := m.VocabSize()
	if logits != nil && len(logits) < outLen {
		return fmt.Errorf("invalid logits length %d", len(logits))
	}
	if m.gpuActive && m.deviceExec != nil {
		raw, err := m.embedRow(token)
		if err != nil {
			return err
		}
		scr := m.ensureScratch(state)
		copy(scr.embedCopy, raw)
		var outLogits []float32
		computeLogits := logits != nil
		if computeLogits {
			outLogits = logits[:outLen]
		}
		if _, err := m.deviceExec.ForwardLoopedTokenGPU(scr.embedCopy[:len(raw)], computeLogits, outLogits, m.cfg.loopPasses()); err != nil {
			return err
		}
		state.pos++
		return nil
	}
	return m.forwardTokenCPU(state, token, logits, 0, nil)
}

// Runs token without logits.
func (m *LoopedMoEDecoder) stepTokenNoLogits(state *LoopedMoEState, token int) error {
	if m == nil {
		return fmt.Errorf("nil looped MoE decoder")
	}
	if state == nil || state.model != m {
		return fmt.Errorf("looped MoE requires a state from this decoder")
	}
	if token < 0 || token >= m.cfg.VocabSize {
		return fmt.Errorf("invalid token %d", token)
	}
	if m.gpuActive && m.deviceExec != nil {
		if fe, ok := m.deviceExec.(backend.LoopedMoEFastExecutor); ok {
			raw, err := m.embedRow(token)
			if err != nil {
				return err
			}
			scr := m.ensureScratch(state)
			if len(scr.embedCopy) < len(raw) {
				scr.embedCopy = make([]float32, len(raw))
			}
			copy(scr.embedCopy, raw)
			if err := fe.PrefillLoopedTokenGPU(scr.embedCopy[:len(raw)], m.cfg.loopPasses()); err != nil {
				return err
			}
			state.pos++
			return nil
		}
		if tex, ok := m.deviceExec.(backend.LoopedMoEDeviceTraceExecutor); ok {
			raw, err := m.embedRow(token)
			if err != nil {
				return err
			}
			scr := m.ensureScratch(state)
			copy(scr.embedCopy, raw)
			if _, err := tex.ForwardLoopedTokenTraceGPU(scr.embedCopy[:len(raw)], false, nil, m.cfg.loopPasses(), 1<<30, false); err != nil {
				return err
			}
			state.pos++
			return nil
		}
		return m.stepToken(state, token, nil)
	}
	return m.forwardTokenCPU(state, token, nil, 0, nil)
}

// Runs training forward pass.
func (m *LoopedMoEDecoder) ForwardLoopedTokenTrainRange(state *LoopedMoEState, token int, maxPass int, minTraceLogical int, captureAttnState bool) ([]float32, *LoopedTokenTrace, map[int]moeConvSnap, error) {
	if m == nil {
		return nil, nil, nil, fmt.Errorf("nil looped MoE decoder")
	}
	if state == nil || state.model != m {
		return nil, nil, nil, fmt.Errorf("looped MoE requires a state from this decoder")
	}
	if token < 0 || token >= m.cfg.VocabSize {
		return nil, nil, nil, fmt.Errorf("invalid token %d", token)
	}
	logits := make([]float32, m.VocabSize())
	if m.gpuActive && m.deviceExec != nil {
		if tex, ok := m.deviceExec.(backend.LoopedMoEDeviceTraceExecutor); ok {
			raw, err := m.embedRow(token)
			if err != nil {
				return nil, nil, nil, err
			}
			scr := m.ensureScratch(state)
			copy(scr.embedCopy, raw)
			effPass := maxPass
			if effPass <= 0 {
				effPass = m.cfg.loopPasses()
			}
			td, err := tex.ForwardLoopedTokenTraceGPU(scr.embedCopy[:len(raw)], true, logits, effPass, minTraceLogical, captureAttnState)
			if err != nil {
				return nil, nil, nil, err
			}
			if td == nil {
				td = &backend.LoopedTokenTraceData{}
			}
			m.needleMu.RLock()
			defer m.needleMu.RUnlock()
			trace := &LoopedTokenTrace{Token: token, Pos: td.Pos, MaxPass: effPass, Hidden: td.Hidden, Final: td.Final, FinalHidden: append([]float32(nil), td.Final...), Normed: td.Normed, Logits: append([]float32(nil), logits...), Layers: make([]LoopedLayerTrace, len(td.Layers))}
			preConv := map[int]moeConvSnap{}
			for i, ld := range td.Layers {
				trace.Layers[i] = LoopedLayerTrace{
					Layer:        ld.Layer,
					Pass:         ld.Pass,
					Input:        ld.Input,
					Hidden:       ld.Input,
					HAttn:        ld.HAttn,
					QIn:          ld.QIn,
					KIn:          ld.KIn,
					VIn:          ld.VIn,
					AttnInput:    ld.QIn,
					Q:            ld.Q,
					Rel:          ld.Rel,
					Sinks:        ld.Sinks,
					Gate:         ld.Gate,
					AttnOut:      ld.AttnOut,
					PostAttn:     ld.PostAttn,
					HMLP:         ld.HMLP,
					MLPInput:     ld.MLPNormed,
					Normed:       ld.MLPNormed,
					MLPNormed:    ld.MLPNormed,
					RouterInput:  ld.MLPNormed,
					RouterLogits: ld.RouterLogits,
					Output:       ld.Output,
				}
				if ld.Layer >= 0 && ld.Layer < len(m.layers) {
					trace.Layers[i].RouterBias = append([]float32(nil), m.routerBiasForLayer(state, ld.Layer, m.layers[ld.Layer].routerBias)...)
				}
				slotIdx := m.cfg.LogicalCacheSlot(ld.Layer, ld.Pass)
				if len(ld.PreKConv) > 0 || len(ld.PreVConv) > 0 {
					preConv[slotIdx] = moeConvSnap{kConv: ld.PreKConv, vConv: ld.PreVConv}
				}
				if len(ld.KVPos) > 0 && ld.KVDim > 0 && state.kvRings != nil {
					if ring := state.kvRings.Ring(slotIdx); ring != nil {
						ring.format = LoopedKVFP32
						ring.visitCount = ld.KVVisit
						ring.count = len(ld.KVPos)
						posLen := max(ring.capacity, len(ld.KVPos))
						if len(ring.posCache) != posLen {
							ring.posCache = make([]int, posLen)
						}
						for j := range ring.posCache {
							ring.posCache[j] = -1
						}
						for j, p := range ld.KVPos {
							ring.posCache[j] = int(p)
						}
						kLen := max(ring.capacity*ld.KVDim, len(ld.KCache))
						if len(ring.keysF) != kLen {
							ring.keysF = make([]float32, kLen)
						}
						copy(ring.keysF, ld.KCache)
						vLen := max(ring.capacity*ld.KVDim, len(ld.VCache))
						if len(ring.valsF) != vLen {
							ring.valsF = make([]float32, vLen)
						}
						copy(ring.valsF, ld.VCache)
					}
				}
			}
			state.pos++
			return logits, trace, preConv, nil
		}
	}
	pre := moeSnapshotConv(state)
	trace := &LoopedTokenTrace{Token: token, Pos: state.pos, MaxPass: maxPass}
	if err := m.forwardTokenCPU(state, token, logits, maxPass, trace); err != nil {
		return nil, nil, nil, err
	}
	return logits, trace, pre, nil
}

func (m *LoopedMoEDecoder) forwardTokenCPU(state *LoopedMoEState, token int, logits []float32, maxPass int, trace *LoopedTokenTrace) error {
	if m == nil {
		return fmt.Errorf("nil looped MoE decoder")
	}
	if state == nil || state.model != m {
		return fmt.Errorf("looped MoE requires a state from this decoder")
	}
	cfg := m.cfg
	hidden := cfg.HiddenSize
	if token < 0 || token >= cfg.VocabSize {
		return fmt.Errorf("invalid token %d", token)
	}
	outLen := m.VocabSize()
	if logits != nil && len(logits) < outLen {
		return fmt.Errorf("invalid logits length %d", len(logits))
	}
	m.needleMu.RLock()
	defer m.needleMu.RUnlock()
	scr := m.ensureScratch(state)
	if state.kvRings == nil {
		state.kvRings = m.buildKVSlotSet(len(state.slots))
	}
	if trace != nil {
		trace.Token = token
		trace.Pos = state.pos
	}
	raw, err := m.embedRow(token)
	if err != nil {
		return err
	}
	eps := cfg.RMSNormEpsilon
	h := scr.embedH
	weightedRMSNorm(h, raw, m.embedNorm, eps)
	if trace != nil {
		trace.Embedding = append([]float32(nil), raw...)
		trace.Hidden = append([]float32(nil), h...)
	}

	numLayers := cfg.numLayers()
	loopStart := cfg.loopStart()
	if loopStart < 0 {
		loopStart = 0
	}
	if loopStart > numLayers {
		loopStart = numLayers
	}
	loopEnd := cfg.loopEnd()
	if loopEnd < loopStart {
		loopEnd = loopStart
	}
	if loopEnd > numLayers {
		loopEnd = numLayers
	}
	loopPasses := cfg.loopPasses()
	effLoopPasses := loopPasses
	if maxPass > 0 && maxPass < effLoopPasses {
		effLoopPasses = maxPass
	}
	if trace != nil && trace.MaxPass <= 0 {
		trace.MaxPass = effLoopPasses
	}

	blockStates := [][]float32{}
	for l := 0; l < loopStart; l++ {
		newH, ferr := m.callForwardLayer(state, l, 0, h, blockStates, nil, trace)
		if ferr != nil {
			return ferr
		}
		if cfg.IsBlockBoundary(l) {
			blockStates = append(blockStates, append([]float32(nil), h...))
		}
		h = newH
	}

	preLoopH := append([]float32(nil), h...)
	preLoopBlocksLen := len(blockStates)

	for l := loopStart; l < loopEnd; l++ {
		newH, ferr := m.callForwardLayer(state, l, 0, h, blockStates, nil, trace)
		if ferr != nil {
			return ferr
		}
		if cfg.IsBlockBoundary(l) {
			blockStates = append(blockStates, append([]float32(nil), h...))
		}
		h = newH
	}

	if effLoopPasses > 1 && loopEnd > loopStart {
		for pass := 1; pass < effLoopPasses; pass++ {
			var prevBlocks [][]float32
			if preLoopBlocksLen+1 <= len(blockStates) {
				prevBlocks = append([][]float32(nil), blockStates[preLoopBlocksLen+1:]...)
			}
			prevHidden := h
			h = append([]float32(nil), preLoopH...)
			truncated := make([][]float32, preLoopBlocksLen)
			copy(truncated, blockStates[:preLoopBlocksLen])
			blockStates = truncated
			for idx, l := 0, loopStart; l < loopEnd; idx, l = idx+1, l+1 {
				var messages [][]float32
				if idx < len(m.msgQueries) {
					msgOut := make([][]float32, 4)
					for i := range msgOut {
						msgOut[i] = make([]float32, hidden)
					}
					blockAttentionResidual(msgOut, m.msgQueries[idx], prevBlocks, prevHidden, hidden, eps)
					messages = msgOut
				}
				newH, ferr := m.callForwardLayer(state, l, pass, h, blockStates, messages, trace)
				if ferr != nil {
					return ferr
				}
				if cfg.IsBlockBoundary(l) {
					blockStates = append(blockStates, append([]float32(nil), h...))
				}
				h = newH
			}
		}
	}

	for l := loopEnd; l < numLayers; l++ {
		newH, ferr := m.callForwardLayer(state, l, 0, h, blockStates, nil, trace)
		if ferr != nil {
			return ferr
		}
		if cfg.IsBlockBoundary(l) {
			blockStates = append(blockStates, append([]float32(nil), h...))
		}
		h = newH
	}

	finalH := scr.finalH
	loopedZeroF32(finalH)
	blockAttentionResidual([][]float32{finalH}, [][]float32{m.outputQuery}, blockStates, h, hidden, eps)
	normedH := scr.normedH
	weightedRMSNorm(normedH, finalH, m.finalNorm, eps)
	if trace != nil {
		trace.Final = append([]float32(nil), finalH...)
		trace.FinalHidden = append([]float32(nil), finalH...)
		trace.Normed = append([]float32(nil), normedH...)
	}

	if logits != nil {
		target := logits
		if len(target) > outLen {
			target = target[:outLen]
		}
		if m.vocabHead != nil {
			if err := m.vocabHead.ForwardVocabHead(target, normedH); err != nil {
				return err
			}
		} else if m.unembed != nil {
			m.unembed.MatVec(target, normedH, nil)
		} else {
			return fmt.Errorf("missing vocab head")
		}
		m.applyLoRA(state, -1, backend.MoETargetVocabHead, normedH, target)
		if cfg.FinalLogitSoftcapping > 0 {
			for i := 0; i < outLen; i++ {
				logits[i] = tanhSoftcap(logits[i], cfg.FinalLogitSoftcapping)
			}
		}
	}

	if trace != nil && logits != nil {
		trace.Logits = append([]float32(nil), logits[:outLen]...)
	}
	state.pos++
	return nil
}

func (m *LoopedMoEDecoder) forwardLayer(state *LoopedMoEState, l int, pass int, hIn []float32, blockStates [][]float32, messages [][]float32, lt *LoopedLayerTrace) ([]float32, error) {
	cfg := m.cfg
	hidden := cfg.HiddenSize
	eps := cfg.RMSNormEpsilon
	gateRank := cfg.effectiveGateRank()
	if l < 0 || l >= len(m.layers) {
		return nil, fmt.Errorf("invalid layer %d", l)
	}
	slotIdx := cfg.LogicalCacheSlot(l, pass)
	if slotIdx < 0 || slotIdx >= len(state.slots) {
		return nil, fmt.Errorf("invalid cache slot %d", slotIdx)
	}
	slot := &state.slots[slotIdx]
	pos := state.pos
	lw := &m.layers[l]
	blockResidual := hIn
	scr := m.ensureScratch(state)
	if state.kvRings == nil {
		state.kvRings = m.buildKVSlotSet(len(state.slots))
	}
	if lt != nil {
		lt.Layer = l
		lt.Pass = pass
		lt.Input = append([]float32(nil), hIn...)
		lt.Hidden = append([]float32(nil), hIn...)
	}

	heads := lw.heads
	kvHeads := lw.kvHeads
	headDim := lw.headDim
	dRel := lw.dRel
	relExtent := lw.relExtent
	sliding := lw.sliding
	kvDim := kvHeads * headDim

	qIn := scr.qIn
	kIn := scr.kIn
	vIn := scr.vIn

	if sliding {
		hAttn := scr.hAttn
		loopedZeroF32(hAttn)
		if l > 0 && len(lw.attnQueries) > 0 {
			blockAttentionResidual([][]float32{hAttn}, lw.attnQueries, blockStates, hIn, hidden, eps)
		} else {
			copy(hAttn, hIn)
		}
		if messages == nil {
			weightedRMSNorm(qIn, hAttn, lw.attnNorm, eps)
			copy(kIn, qIn)
			copy(vIn, qIn)
		} else {
			qTmp := scr.qTmp
			kTmp := scr.kTmp
			vTmp := scr.vTmp
			loopedZeroF32(qTmp)
			loopedZeroF32(kTmp)
			loopedZeroF32(vTmp)
			var qMsg []float32
			var kMsg []float32
			var vMsg []float32
			if len(messages) > 0 {
				qMsg = messages[0]
			}
			if len(messages) > 1 {
				kMsg = messages[1]
			}
			if len(messages) > 2 {
				vMsg = messages[2]
			}
			recurrentMessageGate(qTmp, hAttn, qMsg, lw.ctrlAttn.down, lw.ctrlAttn.forget, lw.ctrlAttn.gain, hidden, gateRank, eps)
			m.applyLoRA(state, l, backend.MoETargetCtrlAttn, hAttn, qTmp)
			recurrentMessageGate(kTmp, hAttn, kMsg, lw.ctrlK.down, lw.ctrlK.forget, lw.ctrlK.gain, hidden, gateRank, eps)
			m.applyLoRA(state, l, backend.MoETargetCtrlK, hAttn, kTmp)
			recurrentMessageGate(vTmp, hAttn, vMsg, lw.ctrlV.down, lw.ctrlV.forget, lw.ctrlV.gain, hidden, gateRank, eps)
			m.applyLoRA(state, l, backend.MoETargetCtrlV, hAttn, vTmp)
			weightedRMSNorm(qIn, qTmp, lw.attnNorm, eps)
			weightedRMSNorm(kIn, kTmp, lw.attnNorm, eps)
			weightedRMSNorm(vIn, vTmp, lw.attnNorm, eps)
		}
	} else {
		qRaw := scr.qRaw
		kRaw := scr.kRaw
		vRaw := scr.vRaw
		loopedZeroF32(qRaw)
		loopedZeroF32(kRaw)
		loopedZeroF32(vRaw)
		if l > 0 && len(lw.attnQueries) > 0 {
			outs := [][]float32{qRaw, kRaw, vRaw}
			queries := lw.attnQueries
			if len(queries) > 3 {
				queries = queries[:3]
			}
			blockAttentionResidual(outs, queries, blockStates, hIn, hidden, eps)
		} else {
			copy(qRaw, hIn)
			copy(kRaw, hIn)
			copy(vRaw, hIn)
		}
		if messages != nil {
			qTmp := scr.qTmp
			kTmp := scr.kTmp
			vTmp := scr.vTmp
			loopedZeroF32(qTmp)
			loopedZeroF32(kTmp)
			loopedZeroF32(vTmp)
			var qMsg []float32
			var kMsg []float32
			var vMsg []float32
			if len(messages) > 0 {
				qMsg = messages[0]
			}
			if len(messages) > 1 {
				kMsg = messages[1]
			}
			if len(messages) > 2 {
				vMsg = messages[2]
			}
			recurrentMessageGate(qTmp, qRaw, qMsg, lw.ctrlAttn.down, lw.ctrlAttn.forget, lw.ctrlAttn.gain, hidden, gateRank, eps)
			m.applyLoRA(state, l, backend.MoETargetCtrlAttn, qRaw, qTmp)
			recurrentMessageGate(kTmp, kRaw, kMsg, lw.ctrlK.down, lw.ctrlK.forget, lw.ctrlK.gain, hidden, gateRank, eps)
			m.applyLoRA(state, l, backend.MoETargetCtrlK, kRaw, kTmp)
			recurrentMessageGate(vTmp, vRaw, vMsg, lw.ctrlV.down, lw.ctrlV.forget, lw.ctrlV.gain, hidden, gateRank, eps)
			m.applyLoRA(state, l, backend.MoETargetCtrlV, vRaw, vTmp)
			copy(qRaw, qTmp)
			copy(kRaw, kTmp)
			copy(vRaw, vTmp)
		}
		weightedRMSNorm(qIn, qRaw, lw.qInputNorm, eps)
		weightedRMSNorm(kIn, kRaw, lw.kInputNorm, eps)
		weightedRMSNorm(vIn, vRaw, lw.vInputNorm, eps)
	}

	q := scr.q[:heads*headDim]
	loopedZeroF32(q)
	if lw.wq != nil {
		lw.wq.MatVec(q, qIn, nil)
	}
	m.applyLoRA(state, l, backend.MoETargetAttnQ, qIn, q)
	for i := range q {
		if i < len(lw.qL2Scale) {
			q[i] *= lw.qL2Scale[i]
		}
	}
	l2ClipHeadsInPlace(q, heads, headDim, cfg.QKL2ClipThreshold)
	if !sliding {
		ls := positionLogScale(pos, cfg.LogScalingNFloor, cfg.LogScalingAlpha)
		for i := range q {
			q[i] *= ls
		}
	}

	kRawProj := scr.kRawProj[:kvDim]
	loopedZeroF32(kRawProj)
	if lw.wk != nil {
		lw.wk.MatVec(kRawProj, kIn, nil)
	}
	m.applyLoRA(state, l, backend.MoETargetAttnK, kIn, kRawProj)
	k := scr.k[:kvDim]
	loopedZeroF32(k)
	if sliding {
		staticShortConvStep(k, kRawProj, lw.kSconv, slot.kConv, kvDim, m.sconvKernel)
	} else {
		dynamicShortConvStep(k, kRawProj, kIn, lw.kStaticW, lw.kWeightProj, slot.kConv, kvDim, kvHeads, m.sconvKernel)
	}
	l2ClipHeadsInPlace(k, kvHeads, headDim, cfg.QKL2ClipThreshold)

	vRawProj := scr.vRawProj[:kvDim]
	loopedZeroF32(vRawProj)
	if lw.wv != nil {
		lw.wv.MatVec(vRawProj, vIn, nil)
	}
	m.applyLoRA(state, l, backend.MoETargetAttnV, vIn, vRawProj)
	v := scr.v[:kvDim]
	loopedZeroF32(v)
	if sliding {
		staticShortConvStep(v, vRawProj, lw.vSconv, slot.vConv, kvDim, m.sconvKernel)
	} else {
		dynamicShortConvStep(v, vRawProj, vIn, lw.vStaticW, lw.vWeightProj, slot.vConv, kvDim, kvHeads, m.sconvKernel)
	}
	for kh := 0; kh < kvHeads; kh++ {
		start := kh * headDim
		end := start + headDim
		if start >= len(v) {
			break
		}
		if end > len(v) {
			end = len(v)
		}
		unweightedRMSNorm(v[start:end], v[start:end], eps)
	}

	if ring := state.kvRings.Ring(slotIdx); ring != nil {
		ring.appendKV(pos, k, v)
	}

	rel := scr.rel[:heads*dRel]
	loopedZeroF32(rel)
	if lw.wr != nil {
		lw.wr.MatVec(rel, qIn, nil)
	}
	for i := range rel {
		if i < len(lw.relL2Scale) {
			rel[i] *= lw.relL2Scale[i]
		}
	}
	l2ClipHeadsInPlace(rel, heads, dRel, cfg.RelL2ClipThreshold)
	if !sliding {
		ls := positionLogScale(pos, cfg.LogScalingNFloor, cfg.LogScalingAlpha)
		for i := range rel {
			rel[i] *= ls
		}
	}

	sinks := scr.sinks[:heads]
	loopedZeroF32(sinks)
	if lw.sinkProj != nil {
		lw.sinkProj.MatVec(sinks, qIn, nil)
	}

	slidingWindowEff := 0
	if sliding {
		slidingWindowEff = cfg.slidingWindowSize()
		if slidingWindowEff <= 0 {
			slidingWindowEff = relExtent
		}
	}

	attnOut := scr.attnOut[:heads*headDim]
	if ring := state.kvRings.Ring(slotIdx); ring != nil {
		ring.attendRingKV(q, rel, sinks, pos, slidingWindowEff, lw.relProj, dRel, relExtent, attnOut)
	} else {
		loopedZeroF32(attnOut)
	}

	gate := scr.gate[:heads*headDim]
	loopedZeroF32(gate)
	if lw.gateAttn != nil {
		lw.gateAttn.MatVec(gate, qIn, nil)
	}
	m.applyLoRA(state, l, backend.MoETargetAttnGate, qIn, gate)
	for i := range attnOut {
		if i < len(gate) {
			attnOut[i] *= sigmoid32(gate[i])
		}
	}
	attnProj := scr.attnProj
	loopedZeroF32(attnProj)
	if lw.wo != nil {
		lw.wo.MatVec(attnProj, attnOut, nil)
	}
	m.applyLoRA(state, l, backend.MoETargetAttnOut, attnOut, attnProj)
	postAttn := scr.postAttn
	loopedZeroF32(postAttn)
	staticShortConvStep(postAttn, attnProj, lw.attnSconv, slot.postAttnConv, hidden, m.convKernel)

	var residual []float32
	var mlpBlocks [][]float32
	var mlpPartial []float32
	if cfg.IsBlockBoundary(l) {
		residual = postAttn
		mlpBlocks = append(append([][]float32(nil), blockStates...), blockResidual)
		mlpPartial = postAttn
	} else {
		residual = vecAdd(blockResidual, postAttn)
		mlpBlocks = blockStates
		mlpPartial = residual
	}

	hMLP := scr.hMLP
	loopedZeroF32(hMLP)
	blockAttentionResidual([][]float32{hMLP}, [][]float32{lw.mlpQuery}, mlpBlocks, mlpPartial, hidden, eps)
	if messages != nil && len(messages) > 3 {
		tmp := scr.tmpMsg
		loopedZeroF32(tmp)
		recurrentMessageGate(tmp, hMLP, messages[3], lw.ctrlMLP.down, lw.ctrlMLP.forget, lw.ctrlMLP.gain, hidden, gateRank, eps)
		m.applyLoRA(state, l, backend.MoETargetCtrlMLP, hMLP, tmp)
		copy(hMLP, tmp)
	}

	mlpNormed := scr.mlpNormed
	weightedRMSNorm(mlpNormed, hMLP, lw.mlpNorm, eps)

	routerLogits := scr.routerLogits
	if len(routerLogits) < len(lw.routerBias) {
		routerLogits = make([]float32, len(lw.routerBias))
		scr.routerLogits = routerLogits
	}
	if lw.router != nil && len(routerLogits) < lw.router.Rows {
		routerLogits = make([]float32, lw.router.Rows)
		scr.routerLogits = routerLogits
	}
	routerLen := len(lw.routerBias)
	if lw.router != nil && lw.router.Rows > routerLen {
		routerLen = lw.router.Rows
	}
	if routerLen == 0 {
		routerLen = len(routerLogits)
	}
	routerLogits = routerLogits[:routerLen]
	loopedZeroF32(routerLogits)
	if lw.router != nil {
		lw.router.MatVec(routerLogits, mlpNormed, nil)
	}
	m.applyLoRA(state, l, backend.MoETargetRouter, mlpNormed, routerLogits)
	if !m.hasRouterBiasDelta(l) {
		m.applyLoRA(state, l, backend.MoETargetRouterBias, mlpNormed, routerLogits)
	}
	effectiveBias := m.routerBiasForLayer(state, l, lw.routerBias)
	topK := cfg.expertsPerToken()
	routes, err := biasedTopKRoute(routerLogits, effectiveBias, topK, cfg.scoringFunc(), m.routeScale)
	if err != nil {
		return nil, err
	}
	moeOut := scr.moeOut
	loopedZeroF32(moeOut)
	if err := m.experts.ForwardResident(l, moeOut, mlpNormed, routes); err != nil {
		return nil, err
	}
	m.applyLoRA(state, l, backend.MoETargetMLPParallel, mlpNormed, moeOut)
	postMLP := scr.postMLP
	loopedZeroF32(postMLP)
	staticShortConvStep(postMLP, moeOut, lw.mlpSconv, slot.postMLPConv, hidden, m.convKernel)

	out := vecAdd(residual, postMLP)
	if lt != nil {
		lt.QIn = append([]float32(nil), qIn...)
		lt.KIn = append([]float32(nil), kIn...)
		lt.VIn = append([]float32(nil), vIn...)
		lt.AttnInput = append([]float32(nil), qIn...)
		lt.HAttn = append([]float32(nil), scr.hAttn...)
		lt.Q = append([]float32(nil), q...)
		lt.K = append([]float32(nil), k...)
		lt.V = append([]float32(nil), v...)
		lt.Rel = append([]float32(nil), rel...)
		lt.Sinks = append([]float32(nil), sinks...)
		lt.Gate = append([]float32(nil), gate...)
		lt.AttnOut = append([]float32(nil), attnOut...)
		lt.AttnProj = append([]float32(nil), attnProj...)
		lt.PostAttn = append([]float32(nil), postAttn...)
		lt.HMLP = append([]float32(nil), hMLP...)
		lt.MLPInput = append([]float32(nil), mlpNormed...)
		lt.Normed = append([]float32(nil), mlpNormed...)
		lt.MLPNormed = append([]float32(nil), mlpNormed...)
		lt.RouterInput = append([]float32(nil), mlpNormed...)
		lt.RouterLogits = append([]float32(nil), routerLogits...)
		lt.RouterBias = append([]float32(nil), effectiveBias...)
		lt.MoeOut = append([]float32(nil), moeOut...)
		lt.PostMLP = append([]float32(nil), postMLP...)
		lt.Output = append([]float32(nil), out...)
	}
	return out, nil
}
