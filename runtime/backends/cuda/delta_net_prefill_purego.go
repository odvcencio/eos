//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	_ "embed"
	"errors"
	"fmt"
	"math"
	"os"
	"time"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

//go:generate nvcc -arch=compute_75 --fmad=false -ptx delta_net_prefill.cu -o delta_net_prefill.ptx
//go:generate nvcc -arch=compute_80 --fmad=false -ptx delta_net_prefill.cu -o delta_net_prefill_sm80.ptx
//go:embed delta_net_prefill.ptx.gz
var deltaNetPrefillPTX []byte

//go:embed delta_net_prefill_sm80.ptx.gz
var deltaNetPrefillSM80PTX []byte

const deltaHeadWidth = 128

type deltaNetShape struct {
	hidden, keyHeads, valueHeads int
}

func (s deltaNetShape) qkvRows() int      { return (2*s.keyHeads + s.valueHeads) * deltaHeadWidth }
func (s deltaNetShape) valueColumns() int { return s.valueHeads * deltaHeadWidth }
func (s deltaNetShape) historySize() int  { return 3 * s.qkvRows() }
func (s deltaNetShape) stateSize() int    { return s.valueColumns() * deltaHeadWidth }

type deltaNetLayer struct {
	qkv, z, a, b, output           uint64
	conv, decayLog, timeBias, norm uint64
	epsilon                        float32
	silu                           int32
}

type residentDeltaNet struct {
	residentQ4Projector
	shape                                                                                          deltaNetShape
	tokens                                                                                         int
	layers                                                                                         []deltaNetLayer
	conv, history, queryKey, gates, recurrent, recurrentFP16, outputGate                           uintptr
	convOne, convPair, convTriple, queryKeyGates                                                   uintptr
	convQKGatesOne, convQKGatesPair, convQKGatesPairSplit, convQKGatesTriple                       uintptr
	convQKGatesBatch, recurrentBatch, recurrentBatchFP16                                           uintptr
	convPairSplit, recurrentPairSplit, recurrentPairSplitFP16                                      uintptr
	convShadow, convTree, historyBankPath, recurrentShadow, recurrentShadowFP16                    uintptr
	recurrentTree, recurrentTreeFP16, recurrentBankPath, recurrentBankPathFP16                     uintptr
	projectInputsOne, projectInputsPair, projectInputsTriple, projectInputsBatch, projectInputsTC8 uintptr
	input, qkv, convOut, z, gated, output                                                          uint64
	a, b, dot, decay, beta                                                                         uint64
	convState, recurrentState                                                                      uint64
	wyOps                                                                                          deltaNetWYLauncher
}

type deltaNetWYLauncher interface {
	forward(r *RoutedQ4, shape deltaNetShape, tokens int,
		convOut, dot, decay, beta, recurrentState, gated uint64, fp16State bool) error
}

var initDeltaNetWY func(r *RoutedQ4, shape deltaNetShape, maxTokens int) (deltaNetWYLauncher, error)

func (m *ResidentExperts) newDeltaNetWorkspace(shape deltaNetShape) (*residentDeltaNet, error) {
	r := m.r
	tokens := m.prefill.tokens
	d := &residentDeltaNet{shape: shape, tokens: tokens, layers: make([]deltaNetLayer, len(m.banks))}
	if err := r.loadPrefillKernels(
		prefillKernel{"eos_delta_conv", &d.conv}, prefillKernel{"eos_delta_history", &d.history},
		prefillKernel{"eos_delta_conv_one", &d.convOne}, prefillKernel{"eos_delta_conv_pair", &d.convPair},
		prefillKernel{"eos_delta_conv_pair_split", &d.convPairSplit},
		prefillKernel{"eos_delta_conv_triple", &d.convTriple}, prefillKernel{"eos_delta_query_key", &d.queryKey},
		prefillKernel{"eos_delta_conv_qk_gates_one", &d.convQKGatesOne},
		prefillKernel{"eos_delta_conv_qk_gates_pair", &d.convQKGatesPair},
		prefillKernel{"eos_delta_conv_qk_gates_pair_split", &d.convQKGatesPairSplit},
		prefillKernel{"eos_delta_conv_qk_gates_triple", &d.convQKGatesTriple},
		prefillKernel{"eos_delta_conv_qk_gates_batch", &d.convQKGatesBatch},
		prefillKernel{"eos_delta_q4_project_inputs_one", &d.projectInputsOne},
		prefillKernel{"eos_delta_q4_project_inputs_pair", &d.projectInputsPair},
		prefillKernel{"eos_delta_q4_project_inputs_triple", &d.projectInputsTriple},
		prefillKernel{"eos_delta_q4_project_inputs_batch", &d.projectInputsBatch},
		prefillKernel{"eos_delta_q4_project_inputs_tc8", &d.projectInputsTC8},
		prefillKernel{"eos_delta_query_key_gates", &d.queryKeyGates},
		prefillKernel{"eos_delta_gates", &d.gates},
		prefillKernel{"eos_delta_recurrence", &d.recurrent},
		prefillKernel{"eos_delta_recurrence_fp16", &d.recurrentFP16},
		prefillKernel{"eos_delta_recurrence_pair_split", &d.recurrentPairSplit},
		prefillKernel{"eos_delta_recurrence_pair_split_fp16", &d.recurrentPairSplitFP16},
		prefillKernel{"eos_delta_conv_shadow", &d.convShadow},
		prefillKernel{"eos_delta_conv_tree", &d.convTree},
		prefillKernel{"eos_delta_history_bank_path", &d.historyBankPath},
		prefillKernel{"eos_delta_recurrence_shadow", &d.recurrentShadow},
		prefillKernel{"eos_delta_recurrence_shadow_fp16", &d.recurrentShadowFP16},
		prefillKernel{"eos_delta_recurrence_tree", &d.recurrentTree},
		prefillKernel{"eos_delta_recurrence_tree_fp16", &d.recurrentTreeFP16},
		prefillKernel{"eos_delta_recurrence_bank_path", &d.recurrentBankPath},
		prefillKernel{"eos_delta_recurrence_bank_path_fp16", &d.recurrentBankPathFP16},
		prefillKernel{"eos_delta_recurrence_batch", &d.recurrentBatch},
		prefillKernel{"eos_delta_recurrence_batch_fp16", &d.recurrentBatchFP16},
		prefillKernel{"eos_delta_output_gate", &d.outputGate},
	); err != nil {
		return nil, err
	}
	if err := d.residentQ4Projector.load(r); err != nil {
		return nil, err
	}
	// Matrix inputs start at vector-aligned offsets. Gates and state come last.
	activationElements := max(shape.hidden, shape.valueColumns()) * tokens
	layout := []prefillBuffer{
		{&d.a, shape.valueHeads * tokens}, {&d.b, shape.valueHeads * tokens}, {&d.dot, shape.keyHeads * tokens},
		{&d.decay, shape.valueHeads * tokens}, {&d.beta, shape.valueHeads * tokens},
		{&d.convState, shape.historySize()},
	}
	if m.residual != nil && m.residual.quantized != 0 && m.residual.tokens >= tokens &&
		m.residual.tokens*max(m.residual.hidden*m.residual.streams, m.residual.rank) >= activationElements {
		d.quantized = m.residual.quantized
		d.inputScales = m.residual.inputScales
	} else {
		layout = append(layout, prefillBuffer{&d.quantized, activationElements / 4},
			prefillBuffer{&d.inputScales, activationElements / backend.RoutedQ4GroupSize})
	}
	if m.prefill != nil && m.prefill.input != 0 && m.prefill.tokens >= tokens {
		d.input = m.prefill.input
	} else {
		layout = append(layout, prefillBuffer{&d.input, shape.hidden * tokens})
	}
	if m.prefill != nil && m.prefill.out != 0 && m.prefill.tokens >= tokens {
		d.output = m.prefill.out
	} else {
		layout = append(layout, prefillBuffer{&d.output, shape.hidden * tokens})
	}
	if m.residual != nil && m.residual.input != 0 && m.residual.tokens >= tokens && m.residual.hidden*m.residual.streams >= shape.qkvRows() {
		d.qkv = m.residual.input
	} else {
		layout = append(layout, prefillBuffer{&d.qkv, shape.qkvRows() * tokens})
	}
	scratch := []prefillBuffer{{&d.convOut, shape.qkvRows() * tokens},
		{&d.z, shape.valueColumns() * tokens}, {&d.gated, shape.valueColumns() * tokens}}
	if !m.prefill.reuseScratch(scratch...) {
		layout = append(layout, scratch...)
	}
	if err := r.allocatePrefillBuffers(layout...); err != nil {
		return nil, err
	}
	if initDeltaNetWY != nil && tokens >= 32 {
		if wyOps, err := initDeltaNetWY(r, shape, tokens); err == nil && wyOps != nil {
			d.wyOps = wyOps
		}
	}
	return d, nil
}

// LoadDeltaNetPrefillLayer uploads the Q4 projections once. The device work
// areas are reused across layers and sequences in the resident context.
func (m *ResidentExperts) LoadDeltaNetPrefillLayer(layer int, weights backend.DeltaNetPrefillWeights) error {
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 || m.prefill == nil || layer < 0 || layer >= len(m.banks) {
		return fmt.Errorf("DeltaNet prefill requires an open CUDA block workspace and valid layer")
	}
	shape := deltaNetShape{r.hidden, weights.KeyHeads, weights.ValueHeads}
	if shape.keyHeads < 1 || shape.valueHeads < 1 || shape.valueHeads > 128 || shape.valueHeads%shape.keyHeads != 0 ||
		weights.KeyWidth != deltaHeadWidth || weights.ValueWidth != deltaHeadWidth || weights.ConvolutionWidth != 4 ||
		weights.Epsilon <= 0 || math.IsNaN(float64(weights.Epsilon)) || math.IsInf(float64(weights.Epsilon), 0) ||
		len(weights.Convolution) != shape.qkvRows()*4 || len(weights.DecayLog) != shape.valueHeads ||
		len(weights.TimeBias) != shape.valueHeads || len(weights.Norm) != deltaHeadWidth {
		return fmt.Errorf("unsupported DeltaNet prefill layer geometry")
	}
	var bank deltaNetLayer
	bank.epsilon = weights.Epsilon
	if weights.SiLUOutputGate {
		bank.silu = 1
	}
	type upload struct {
		ptr   *uint64
		data  unsafe.Pointer
		bytes int
	}
	var parts []upload
	for _, p := range []struct {
		ptr        *uint64
		weight     backend.Q4Projection
		rows, cols int
	}{
		{&bank.qkv, weights.QKV, shape.qkvRows(), shape.hidden}, {&bank.z, weights.Z, shape.valueColumns(), shape.hidden},
		{&bank.a, weights.A, shape.valueHeads, shape.hidden}, {&bank.b, weights.B, shape.valueHeads, shape.hidden},
		{&bank.output, weights.Output, shape.hidden, shape.valueColumns()},
	} {
		w := p.weight
		if w.Rows != p.rows || w.Cols != p.cols || len(w.Codes) != p.rows*(p.cols/2) ||
			len(w.Scales) != p.rows*(p.cols/backend.RoutedQ4GroupSize) {
			return fmt.Errorf("invalid DeltaNet group-64 Q4 projection")
		}
		parts = append(parts, upload{p.ptr, unsafe.Pointer(&w.Codes[0]), len(w.Codes)},
			upload{nil, unsafe.Pointer(&w.Scales[0]), 4 * len(w.Scales)})
	}
	for _, v := range []struct {
		ptr  *uint64
		data []float32
	}{
		{&bank.conv, weights.Convolution}, {&bank.decayLog, weights.DecayLog}, {&bank.timeBias, weights.TimeBias}, {&bank.norm, weights.Norm},
	} {
		parts = append(parts, upload{v.ptr, unsafe.Pointer(&v.data[0]), 4 * len(v.data)})
	}
	return r.withContext(func() (err error) {
		if m.delta == nil {
			m.delta, err = m.newDeltaNetWorkspace(shape)
			if err != nil {
				return err
			}
		}
		if m.delta.shape != shape || m.delta.layers[layer].qkv != 0 {
			return fmt.Errorf("DeltaNet prefill layer already loaded or has different geometry")
		}
		var bytes int
		for _, part := range parts {
			bytes += part.bytes
		}
		var allocation uint64
		if err = routedCUDAError("allocate DeltaNet prefill weights", r.d.alloc(&allocation, uintptr(bytes))); err != nil {
			return err
		}
		defer func() {
			if err != nil {
				err = errors.Join(err, routedCUDAError("free incomplete DeltaNet weights", r.d.free(allocation)))
			}
		}()
		address := allocation
		for _, part := range parts {
			if part.ptr != nil {
				*part.ptr = address
			}
			if err = routedCUDAError("upload DeltaNet prefill weights", r.d.upload(address, part.data, uintptr(part.bytes))); err != nil {
				return err
			}
			address += uint64(part.bytes)
		}
		r.allocations = append(r.allocations, allocation)
		r.stats.ResidentDeltaNetBytes += uint64(bytes)
		m.delta.layers[layer] = bank
		return nil
	})
}

// ForwardDeltaNetPrefill executes one causal block. The host supplies and
// receives the boundary state used by CPU decode and prompt checkpoints.
func (m *ResidentExperts) ForwardDeltaNetPrefill(layer int, dst, input, convolution, recurrent []float32) error {
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	d := m.delta
	if r.lib == 0 || d == nil || layer < 0 || layer >= len(d.layers) || d.layers[layer].qkv == 0 {
		return fmt.Errorf("DeltaNet prefill layer is unavailable")
	}
	shape := d.shape
	tokens := len(input) / shape.hidden
	if tokens < 2 || tokens > d.tokens || len(input) != tokens*shape.hidden || len(dst) != len(input) ||
		len(convolution) != shape.historySize() || len(recurrent) != shape.stateSize() {
		return fmt.Errorf("invalid DeltaNet prefill block buffers")
	}
	started := time.Now()
	err := r.withContext(func() error {
		if d.recurrentState == 0 {
			if err := r.allocate(&d.recurrentState, 4*shape.stateSize(), true); err != nil {
				return err
			}
		}
		for _, buffer := range []struct {
			ptr  uint64
			data []float32
		}{{d.input, input}, {d.convState, convolution}, {d.recurrentState, recurrent}} {
			if err := routedCUDAError("upload DeltaNet prefill buffers", r.d.upload(buffer.ptr, unsafe.Pointer(&buffer.data[0]), uintptr(4*len(buffer.data)))); err != nil {
				return err
			}
		}
		if err := d.forward(r, d.layers[layer], tokens, d.input, d.convState, d.recurrentState); err != nil {
			return err
		}
		for _, buffer := range []struct {
			ptr  uint64
			data []float32
		}{{d.output, dst}, {d.convState, convolution}, {d.recurrentState, recurrent}} {
			if err := routedCUDAError("read DeltaNet prefill buffers", r.d.download(unsafe.Pointer(&buffer.data[0]), buffer.ptr, uintptr(4*len(buffer.data)))); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		return err
	}
	r.stats.DeltaNetPrefillBlocks++
	r.stats.DeltaNetPrefillTokens += uint64(tokens)
	r.stats.DeltaNetPrefillTransferBytes += uint64(8 * (len(input) + len(convolution) + len(recurrent)))
	r.stats.DeltaNetPrefillNanos += uint64(time.Since(started))
	return nil
}

func (d *residentQ4Projector) quantizeInput(r *RoutedQ4, input uint64, cols, tokens int) (bool, error) {
	const group = backend.RoutedQ4GroupSize
	if !backend.Q4MatVecQuantizesInput(cols, group) {
		return false, nil
	}
	width := int32(cols)
	return true, r.gpuLaunch(d.quantize, cols/group, tokens, 32,
		unsafe.Pointer(&input), unsafe.Pointer(&d.quantized), unsafe.Pointer(&d.inputScales), unsafe.Pointer(&width))
}

func (d *residentQ4Projector) project(r *RoutedQ4, weight, input, output uint64, rows, cols, tokens int, quantized bool) error {
	if !quantized {
		return r.matVec(weight, input, output, rows, cols, 0, cols, tokens)
	}
	rowCount, colCount, tokenCount := int32(rows), int32(cols), int32(tokens)
	if tokens == 1 {
		return r.gpuLaunch(d.projectOne, (rows+3)/4, 1, 128, unsafe.Pointer(&weight), unsafe.Pointer(&d.quantized),
			unsafe.Pointer(&d.inputScales), unsafe.Pointer(&output), unsafe.Pointer(&rowCount), unsafe.Pointer(&colCount))
	}
	if tokens <= 8 && rows <= 256 && cols >= 4096 && cols <= 16384 {
		dotBytes := 8 * tokens * (cols / backend.RoutedQ4GroupSize)
		return r.gpuLaunchShared(d.projectShortDown, rows, 1, 256, dotBytes,
			unsafe.Pointer(&weight), unsafe.Pointer(&d.quantized), unsafe.Pointer(&d.inputScales),
			unsafe.Pointer(&output), unsafe.Pointer(&rowCount), unsafe.Pointer(&colCount), unsafe.Pointer(&tokenCount))
	}
	if tokens >= 2 && tokens <= residentBatchMaxTokens && d.projectTC8 != 0 && weight&7 == 0 && d.quantized&15 == 0 {
		return r.gpuLaunch(d.projectTC8, (rows+15)/16, (tokens+7)/8, 128, unsafe.Pointer(&weight), unsafe.Pointer(&d.quantized),
			unsafe.Pointer(&d.inputScales), unsafe.Pointer(&output), unsafe.Pointer(&rowCount), unsafe.Pointer(&colCount), unsafe.Pointer(&tokenCount))
	}
	if tokens <= 8 {
		if tokens == 2 {
			return r.gpuLaunch(d.projectPair, (rows+3)/4, 1, 128, unsafe.Pointer(&weight), unsafe.Pointer(&d.quantized),
				unsafe.Pointer(&d.inputScales), unsafe.Pointer(&output), unsafe.Pointer(&rowCount), unsafe.Pointer(&colCount))
		}
		if tokens == 3 {
			return r.gpuLaunch(d.projectTriple, (rows+3)/4, 1, 128, unsafe.Pointer(&weight), unsafe.Pointer(&d.quantized),
				unsafe.Pointer(&d.inputScales), unsafe.Pointer(&output), unsafe.Pointer(&rowCount), unsafe.Pointer(&colCount))
		}
		if d.projectBatch != 0 {
			return r.gpuLaunch(d.projectBatch, (rows+3)/4, 1, 128, unsafe.Pointer(&weight), unsafe.Pointer(&d.quantized),
				unsafe.Pointer(&d.inputScales), unsafe.Pointer(&output), unsafe.Pointer(&rowCount), unsafe.Pointer(&colCount), unsafe.Pointer(&tokenCount))
		}
		return r.gpuLaunch(d.projectShort, (rows+15)/16, 1, 64, unsafe.Pointer(&weight), unsafe.Pointer(&d.quantized),
			unsafe.Pointer(&d.inputScales), unsafe.Pointer(&output), unsafe.Pointer(&rowCount), unsafe.Pointer(&colCount), unsafe.Pointer(&tokenCount))
	}
	if tokens >= 64 {
		kernel, tileRows := d.projectWide, 64
		if d.projectRows128 != 0 && tokens >= 1024 && rows >= 4096 && cols == 2048 {
			kernel, tileRows = d.projectRows128, 128
		}
		return r.gpuLaunch(kernel, (rows+tileRows-1)/tileRows, (tokens+63)/64, 256, unsafe.Pointer(&weight),
			unsafe.Pointer(&d.quantized), unsafe.Pointer(&d.inputScales), unsafe.Pointer(&output),
			unsafe.Pointer(&rowCount), unsafe.Pointer(&colCount), unsafe.Pointer(&tokenCount))
	}
	return r.gpuLaunch(d.projectQ4, (rows+15)/16, (tokens+15)/16, 32, unsafe.Pointer(&weight),
		unsafe.Pointer(&d.quantized), unsafe.Pointer(&d.inputScales), unsafe.Pointer(&output),
		unsafe.Pointer(&rowCount), unsafe.Pointer(&colCount), unsafe.Pointer(&tokenCount))
}

func (d *residentDeltaNet) projectInputs(r *RoutedQ4, bank deltaNetLayer, tokens int, input uint64) error {
	s := d.shape
	quantized, err := d.quantizeInput(r, input, s.hidden, tokens)
	if err != nil {
		return err
	}
	// For wider inputs, the specialized short down kernel still handles small projections.
	if quantized && tokens >= 2 && tokens <= residentBatchMaxTokens && (tokens == 2 || s.hidden < 4096 || s.hidden > 16384) &&
		d.projectInputsTC8 != 0 && (bank.qkv|bank.z|bank.a|bank.b)&7 == 0 && d.quantized&15 == 0 {
		qkvRows, zRows, heads, hidden, tokCount := int32(s.qkvRows()), int32(s.valueColumns()), int32(s.valueHeads), int32(s.hidden), int32(tokens)
		const tcRowsPerBlock = 16
		tcBlocks := (s.qkvRows()+tcRowsPerBlock-1)/tcRowsPerBlock +
			(s.valueColumns()+tcRowsPerBlock-1)/tcRowsPerBlock +
			2*((s.valueHeads+tcRowsPerBlock-1)/tcRowsPerBlock)
		return r.gpuLaunch(d.projectInputsTC8, tcBlocks, (tokens+7)/8, 128, unsafe.Pointer(&d.quantized), unsafe.Pointer(&d.inputScales),
			unsafe.Pointer(&bank.qkv), unsafe.Pointer(&bank.z), unsafe.Pointer(&bank.a), unsafe.Pointer(&bank.b),
			unsafe.Pointer(&d.qkv), unsafe.Pointer(&d.z), unsafe.Pointer(&d.a), unsafe.Pointer(&d.b),
			unsafe.Pointer(&qkvRows), unsafe.Pointer(&zRows), unsafe.Pointer(&heads), unsafe.Pointer(&hidden), unsafe.Pointer(&tokCount))
	}
	if quantized && (tokens <= 2 || (tokens <= 8 && (s.hidden < 4096 || s.hidden > 16384))) {
		const rowsPerBlock = 4
		qkvRows, zRows, heads, hidden := int32(s.qkvRows()), int32(s.valueColumns()), int32(s.valueHeads), int32(s.hidden)
		qkvBlocks := (s.qkvRows() + rowsPerBlock - 1) / rowsPerBlock
		zBlocks := (s.valueColumns() + rowsPerBlock - 1) / rowsPerBlock
		headBlocks := (s.valueHeads + rowsPerBlock - 1) / rowsPerBlock
		blocks := qkvBlocks + zBlocks + 2*headBlocks
		if tokens <= 3 {
			kernels := [...]uintptr{d.projectInputsOne, d.projectInputsPair, d.projectInputsTriple}
			return r.gpuLaunch(kernels[tokens-1], blocks, 1, 128, unsafe.Pointer(&d.quantized), unsafe.Pointer(&d.inputScales),
				unsafe.Pointer(&bank.qkv), unsafe.Pointer(&bank.z), unsafe.Pointer(&bank.a), unsafe.Pointer(&bank.b),
				unsafe.Pointer(&d.qkv), unsafe.Pointer(&d.z), unsafe.Pointer(&d.a), unsafe.Pointer(&d.b),
				unsafe.Pointer(&qkvRows), unsafe.Pointer(&zRows), unsafe.Pointer(&heads), unsafe.Pointer(&hidden))
		}
		tokCount := int32(tokens)
		return r.gpuLaunch(d.projectInputsBatch, blocks, 1, 128, unsafe.Pointer(&d.quantized), unsafe.Pointer(&d.inputScales),
			unsafe.Pointer(&bank.qkv), unsafe.Pointer(&bank.z), unsafe.Pointer(&bank.a), unsafe.Pointer(&bank.b),
			unsafe.Pointer(&d.qkv), unsafe.Pointer(&d.z), unsafe.Pointer(&d.a), unsafe.Pointer(&d.b),
			unsafe.Pointer(&qkvRows), unsafe.Pointer(&zRows), unsafe.Pointer(&heads), unsafe.Pointer(&hidden), unsafe.Pointer(&tokCount))
	}
	for _, p := range []struct {
		weight, output uint64
		rows           int
	}{
		{bank.qkv, d.qkv, s.qkvRows()}, {bank.z, d.z, s.valueColumns()},
		{bank.a, d.a, s.valueHeads}, {bank.b, d.b, s.valueHeads},
	} {
		if err := d.project(r, p.weight, input, p.output, p.rows, s.hidden, tokens, quantized); err != nil {
			return err
		}
	}
	return nil
}

func (d *residentDeltaNet) convolve(r *RoutedQ4, bank deltaNetLayer, tokens int, convState uint64) error {
	const threads = 128
	qkvRows, count := int32(d.shape.qkvRows()), int32(tokens)
	channels := (int(qkvRows) + threads - 1) / threads
	if tokens <= 3 {
		kernels := [...]uintptr{d.convOne, d.convPair, d.convTriple}
		return r.gpuLaunch(kernels[tokens-1], channels, 1, threads, unsafe.Pointer(&d.qkv), unsafe.Pointer(&convState),
			unsafe.Pointer(&bank.conv), unsafe.Pointer(&d.convOut), unsafe.Pointer(&qkvRows))
	}
	if err := r.gpuLaunch(d.conv, channels, tokens, threads, unsafe.Pointer(&d.qkv), unsafe.Pointer(&convState),
		unsafe.Pointer(&bank.conv), unsafe.Pointer(&d.convOut), unsafe.Pointer(&qkvRows)); err != nil {
		return err
	}
	return r.gpuLaunch(d.history, channels, 1, threads, unsafe.Pointer(&d.qkv), unsafe.Pointer(&convState),
		unsafe.Pointer(&qkvRows), unsafe.Pointer(&count))
}

func (d *residentDeltaNet) forward(r *RoutedQ4, bank deltaNetLayer, tokens int, input, convState, recurrentState uint64) error {
	return d.forwardWithPrecision(r, bank, tokens, input, convState, recurrentState, false)
}

func (d *residentDeltaNet) forwardWithPrecision(r *RoutedQ4, bank deltaNetLayer, tokens int, input, convState, recurrentState uint64, fp16State bool) error {
	if err := d.projectInputs(r, bank, tokens, input); err != nil {
		return err
	}
	const threads = 128
	s := d.shape
	qkvRows, keys, heads, count := int32(s.qkvRows()), int32(s.keyHeads), int32(s.valueHeads), int32(tokens)
	if tokens <= 3 {
		kernels := [...]uintptr{d.convQKGatesOne, d.convQKGatesPair, d.convQKGatesTriple}
		if err := r.gpuLaunch(kernels[tokens-1], s.keyHeads+s.valueHeads, 1, deltaHeadWidth,
			unsafe.Pointer(&d.qkv), unsafe.Pointer(&convState), unsafe.Pointer(&bank.conv),
			unsafe.Pointer(&d.convOut), unsafe.Pointer(&d.dot), unsafe.Pointer(&d.a), unsafe.Pointer(&d.b),
			unsafe.Pointer(&bank.decayLog), unsafe.Pointer(&bank.timeBias), unsafe.Pointer(&d.decay), unsafe.Pointer(&d.beta),
			unsafe.Pointer(&keys), unsafe.Pointer(&heads), unsafe.Pointer(&qkvRows)); err != nil {
			return err
		}
	} else {
		if err := d.convolve(r, bank, tokens, convState); err != nil {
			return err
		}
		if tokens <= 8 {
			if err := r.gpuLaunch(d.queryKeyGates, s.keyHeads, tokens, deltaHeadWidth,
				unsafe.Pointer(&d.convOut), unsafe.Pointer(&d.dot), unsafe.Pointer(&d.a), unsafe.Pointer(&d.b),
				unsafe.Pointer(&bank.decayLog), unsafe.Pointer(&bank.timeBias), unsafe.Pointer(&d.decay), unsafe.Pointer(&d.beta),
				unsafe.Pointer(&keys), unsafe.Pointer(&heads), unsafe.Pointer(&qkvRows)); err != nil {
				return err
			}
		} else {
			if err := r.gpuLaunch(d.queryKey, (tokens*s.keyHeads+threads-1)/threads, 1, threads, unsafe.Pointer(&d.convOut),
				unsafe.Pointer(&d.dot), unsafe.Pointer(&keys), unsafe.Pointer(&qkvRows), unsafe.Pointer(&count)); err != nil {
				return err
			}
			if err := r.gpuLaunch(d.gates, (tokens*s.valueHeads+threads-1)/threads, 1, threads, unsafe.Pointer(&d.a), unsafe.Pointer(&d.b),
				unsafe.Pointer(&bank.decayLog), unsafe.Pointer(&bank.timeBias), unsafe.Pointer(&d.decay), unsafe.Pointer(&d.beta),
				unsafe.Pointer(&heads), unsafe.Pointer(&count)); err != nil {
				return err
			}
		}
	}
	if tokens >= 32 && d.wyOps != nil && os.Getenv("EOS_DELTANET_WY_PREFILL") != "0" {
		if err := d.wyOps.forward(r, s, tokens, d.convOut, d.dot, d.decay, d.beta, recurrentState, d.gated, fp16State); err != nil {
			return err
		}
	} else {
		recurKernel := d.recurrent
		if fp16State {
			recurKernel = d.recurrentFP16
		}
		if err := r.gpuLaunch(recurKernel, s.valueHeads*4, 1, 64, unsafe.Pointer(&d.convOut), unsafe.Pointer(&d.dot),
			unsafe.Pointer(&d.decay), unsafe.Pointer(&d.beta), unsafe.Pointer(&recurrentState), unsafe.Pointer(&d.gated),
			unsafe.Pointer(&keys), unsafe.Pointer(&heads), unsafe.Pointer(&qkvRows), unsafe.Pointer(&count)); err != nil {
			return err
		}
	}
	if err := r.gpuLaunch(d.outputGate, s.valueHeads, tokens, deltaHeadWidth, unsafe.Pointer(&d.gated), unsafe.Pointer(&d.z),
		unsafe.Pointer(&bank.norm), unsafe.Pointer(&d.quantized), unsafe.Pointer(&d.inputScales),
		unsafe.Pointer(&bank.epsilon), unsafe.Pointer(&bank.silu), unsafe.Pointer(&heads)); err != nil {
		return err
	}
	return d.project(r, bank.output, d.gated, d.output, s.hidden, s.valueColumns(), tokens, true)
}

// forwardPairSplit executes a 2-token DeltaNet step with dynamic bank selection:
// updates active bank in-place to t=0 (committed=1) and writes t=1 state to alternate bank (committed=2).
func (d *residentDeltaNet) forwardPairSplit(r *RoutedQ4, bank deltaNetLayer, input, conv0, recur0, conv1, recur1, bankFlag uint64) error {
	return d.forwardPairSplitWithPrecision(r, bank, input, conv0, recur0, conv1, recur1, bankFlag, false)
}

func (d *residentDeltaNet) forwardPairSplitWithPrecision(r *RoutedQ4, bank deltaNetLayer, input, conv0, recur0, conv1, recur1, bankFlag uint64, fp16State bool) error {
	if err := d.projectInputs(r, bank, 2, input); err != nil {
		return err
	}
	s := d.shape
	qkvRows, keys, heads := int32(s.qkvRows()), int32(s.keyHeads), int32(s.valueHeads)
	if err := r.gpuLaunch(d.convQKGatesPairSplit, s.keyHeads+s.valueHeads, 1, deltaHeadWidth,
		unsafe.Pointer(&d.qkv), unsafe.Pointer(&conv0), unsafe.Pointer(&conv1), unsafe.Pointer(&bankFlag),
		unsafe.Pointer(&bank.conv), unsafe.Pointer(&d.convOut), unsafe.Pointer(&d.dot),
		unsafe.Pointer(&d.a), unsafe.Pointer(&d.b), unsafe.Pointer(&bank.decayLog), unsafe.Pointer(&bank.timeBias),
		unsafe.Pointer(&d.decay), unsafe.Pointer(&d.beta), unsafe.Pointer(&keys), unsafe.Pointer(&heads),
		unsafe.Pointer(&qkvRows)); err != nil {
		return err
	}
	pairKernel := d.recurrentPairSplit
	if fp16State {
		pairKernel = d.recurrentPairSplitFP16
	}
	if err := r.gpuLaunch(pairKernel, s.valueHeads*4, 1, 64, unsafe.Pointer(&d.convOut), unsafe.Pointer(&d.dot),
		unsafe.Pointer(&d.decay), unsafe.Pointer(&d.beta), unsafe.Pointer(&recur0), unsafe.Pointer(&recur1),
		unsafe.Pointer(&bankFlag), unsafe.Pointer(&d.gated), unsafe.Pointer(&keys), unsafe.Pointer(&heads),
		unsafe.Pointer(&qkvRows)); err != nil {
		return err
	}
	if err := r.gpuLaunch(d.outputGate, s.valueHeads, 2, deltaHeadWidth, unsafe.Pointer(&d.gated), unsafe.Pointer(&d.z),
		unsafe.Pointer(&bank.norm), unsafe.Pointer(&d.quantized), unsafe.Pointer(&d.inputScales),
		unsafe.Pointer(&bank.epsilon), unsafe.Pointer(&bank.silu), unsafe.Pointer(&heads)); err != nil {
		return err
	}
	return d.project(r, bank.output, d.gated, d.output, s.hidden, s.valueColumns(), 2, true)
}

// forwardShadowWithPrecision executes a multi-token (2..8) DeltaNet step from active bank
// (conv0/recur0 vs conv1/recur1 per *bankFlag) into the shadow bank without mutating active state.
func (d *residentDeltaNet) forwardShadowWithPrecision(r *RoutedQ4, bank deltaNetLayer, tokens int, input, conv0, recur0, conv1, recur1, bankFlag uint64, fp16State bool) error {
	if err := d.projectInputs(r, bank, tokens, input); err != nil {
		return err
	}
	s := d.shape
	qkvRows, keys, heads, count := int32(s.qkvRows()), int32(s.keyHeads), int32(s.valueHeads), int32(tokens)
	channels := (int(qkvRows) + 127) / 128
	if err := r.gpuLaunch(d.convShadow, channels, 1, 128,
		unsafe.Pointer(&d.qkv), unsafe.Pointer(&conv0), unsafe.Pointer(&conv1), unsafe.Pointer(&bankFlag),
		unsafe.Pointer(&bank.conv), unsafe.Pointer(&d.convOut), unsafe.Pointer(&qkvRows), unsafe.Pointer(&count)); err != nil {
		return err
	}
	if err := r.gpuLaunch(d.queryKeyGates, s.keyHeads, tokens, deltaHeadWidth,
		unsafe.Pointer(&d.convOut), unsafe.Pointer(&d.dot), unsafe.Pointer(&d.a), unsafe.Pointer(&d.b),
		unsafe.Pointer(&bank.decayLog), unsafe.Pointer(&bank.timeBias), unsafe.Pointer(&d.decay), unsafe.Pointer(&d.beta),
		unsafe.Pointer(&keys), unsafe.Pointer(&heads), unsafe.Pointer(&qkvRows)); err != nil {
		return err
	}
	recurKernel := d.recurrentShadow
	if fp16State {
		recurKernel = d.recurrentShadowFP16
	}
	if err := r.gpuLaunch(recurKernel, s.valueHeads*4, 1, 64, unsafe.Pointer(&d.convOut), unsafe.Pointer(&d.dot),
		unsafe.Pointer(&d.decay), unsafe.Pointer(&d.beta), unsafe.Pointer(&recur0), unsafe.Pointer(&recur1),
		unsafe.Pointer(&bankFlag), unsafe.Pointer(&d.gated), unsafe.Pointer(&keys), unsafe.Pointer(&heads),
		unsafe.Pointer(&qkvRows), unsafe.Pointer(&count)); err != nil {
		return err
	}
	if err := r.gpuLaunch(d.outputGate, s.valueHeads, tokens, deltaHeadWidth, unsafe.Pointer(&d.gated), unsafe.Pointer(&d.z),
		unsafe.Pointer(&bank.norm), unsafe.Pointer(&d.quantized), unsafe.Pointer(&d.inputScales),
		unsafe.Pointer(&bank.epsilon), unsafe.Pointer(&bank.silu), unsafe.Pointer(&heads)); err != nil {
		return err
	}
	return d.project(r, bank.output, d.gated, d.output, s.hidden, s.valueColumns(), tokens, true)
}

// forwardTreeWithPrecision executes a canonical 1-fork / 2-branch speculative tree DeltaNet pass
// reading the active bank untouched and using the inactive shadow bank only for the fork checkpoint.
func (d *residentDeltaNet) forwardTreeWithPrecision(r *RoutedQ4, bank deltaNetLayer, tokens int, input, conv0, recur0, conv1, recur1, bankFlag uint64, forkPos, bStart int, fp16State bool) error {
	if err := d.projectInputs(r, bank, tokens, input); err != nil {
		return err
	}
	s := d.shape
	qkvRows, keys, heads := int32(s.qkvRows()), int32(s.keyHeads), int32(s.valueHeads)
	count, fork32, bStart32 := int32(tokens), int32(forkPos), int32(bStart)
	channels := (int(qkvRows) + 127) / 128
	if err := r.gpuLaunch(d.convTree, channels, 1, 128,
		unsafe.Pointer(&d.qkv), unsafe.Pointer(&conv0), unsafe.Pointer(&conv1), unsafe.Pointer(&bankFlag),
		unsafe.Pointer(&bank.conv), unsafe.Pointer(&d.convOut), unsafe.Pointer(&qkvRows),
		unsafe.Pointer(&count), unsafe.Pointer(&fork32), unsafe.Pointer(&bStart32)); err != nil {
		return err
	}
	if err := r.gpuLaunch(d.queryKeyGates, s.keyHeads, tokens, deltaHeadWidth,
		unsafe.Pointer(&d.convOut), unsafe.Pointer(&d.dot), unsafe.Pointer(&d.a), unsafe.Pointer(&d.b),
		unsafe.Pointer(&bank.decayLog), unsafe.Pointer(&bank.timeBias), unsafe.Pointer(&d.decay), unsafe.Pointer(&d.beta),
		unsafe.Pointer(&keys), unsafe.Pointer(&heads), unsafe.Pointer(&qkvRows)); err != nil {
		return err
	}
	recurKernel := d.recurrentTree
	if fp16State {
		recurKernel = d.recurrentTreeFP16
	}
	if err := r.gpuLaunch(recurKernel, s.valueHeads*4, 1, 64, unsafe.Pointer(&d.convOut), unsafe.Pointer(&d.dot),
		unsafe.Pointer(&d.decay), unsafe.Pointer(&d.beta), unsafe.Pointer(&recur0), unsafe.Pointer(&recur1),
		unsafe.Pointer(&bankFlag), unsafe.Pointer(&d.gated), unsafe.Pointer(&keys), unsafe.Pointer(&heads),
		unsafe.Pointer(&qkvRows), unsafe.Pointer(&count), unsafe.Pointer(&fork32), unsafe.Pointer(&bStart32)); err != nil {
		return err
	}
	if err := r.gpuLaunch(d.outputGate, s.valueHeads, tokens, deltaHeadWidth, unsafe.Pointer(&d.gated), unsafe.Pointer(&d.z),
		unsafe.Pointer(&bank.norm), unsafe.Pointer(&d.quantized), unsafe.Pointer(&d.inputScales),
		unsafe.Pointer(&bank.epsilon), unsafe.Pointer(&bank.silu), unsafe.Pointer(&heads)); err != nil {
		return err
	}
	return d.project(r, bank.output, d.gated, d.output, s.hidden, s.valueColumns(), tokens, true)
}

// forwardBatch executes one single-token step per sequence across `batch` independent sequences in parallel.
func (d *residentDeltaNet) forwardBatch(r *RoutedQ4, bank deltaNetLayer, batch int, input, convPtrs, recurPtrs uint64) error {
	return d.forwardBatchWithPrecision(r, bank, batch, input, convPtrs, recurPtrs, false)
}

func (d *residentDeltaNet) forwardBatchWithPrecision(r *RoutedQ4, bank deltaNetLayer, batch int, input, convPtrs, recurPtrs uint64, fp16State bool) error {
	if err := d.projectInputs(r, bank, batch, input); err != nil {
		return err
	}
	s := d.shape
	qkvRows, keys, heads := int32(s.qkvRows()), int32(s.keyHeads), int32(s.valueHeads)
	if err := r.gpuLaunch(d.convQKGatesBatch, s.keyHeads+s.valueHeads, batch, deltaHeadWidth,
		unsafe.Pointer(&d.qkv), unsafe.Pointer(&convPtrs), unsafe.Pointer(&bank.conv),
		unsafe.Pointer(&d.convOut), unsafe.Pointer(&d.dot), unsafe.Pointer(&d.a), unsafe.Pointer(&d.b),
		unsafe.Pointer(&bank.decayLog), unsafe.Pointer(&bank.timeBias), unsafe.Pointer(&d.decay), unsafe.Pointer(&d.beta),
		unsafe.Pointer(&keys), unsafe.Pointer(&heads), unsafe.Pointer(&qkvRows)); err != nil {
		return err
	}
	batchKernel := d.recurrentBatch
	if fp16State {
		batchKernel = d.recurrentBatchFP16
	}
	if err := r.gpuLaunch(batchKernel, s.valueHeads*4, batch, 64, unsafe.Pointer(&d.convOut), unsafe.Pointer(&d.dot),
		unsafe.Pointer(&d.decay), unsafe.Pointer(&d.beta), unsafe.Pointer(&recurPtrs), unsafe.Pointer(&d.gated),
		unsafe.Pointer(&keys), unsafe.Pointer(&heads), unsafe.Pointer(&qkvRows)); err != nil {
		return err
	}
	if err := r.gpuLaunch(d.outputGate, s.valueHeads, batch, deltaHeadWidth, unsafe.Pointer(&d.gated), unsafe.Pointer(&d.z),
		unsafe.Pointer(&bank.norm), unsafe.Pointer(&d.quantized), unsafe.Pointer(&d.inputScales),
		unsafe.Pointer(&bank.epsilon), unsafe.Pointer(&bank.silu), unsafe.Pointer(&heads)); err != nil {
		return err
	}
	return d.project(r, bank.output, d.gated, d.output, s.hidden, s.valueColumns(), batch, true)
}
