package eosruntime

import (
	"errors"
	"fmt"
	"os"

	"m31labs.dev/eos/runtime/backend"
)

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
