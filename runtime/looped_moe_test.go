package eosruntime

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"os"
	"slices"
	"testing"

	"m31labs.dev/eos/runtime/backend"
)

type synthTensor struct {
	shape []int64
	vals  []float32
}

type synthExpert struct {
	gate *LinearWeight
	up   *LinearWeight
	down *LinearWeight
}

type synthFP32Experts struct {
	cfg     LoopedMoEConfig
	experts [][]synthExpert
	gateCap float32
	upCap   float32
}

func (e *synthFP32Experts) SetSoftcaps(gateSoftcap float32, upSoftcap float32) error {
	e.gateCap = gateSoftcap
	e.upCap = upSoftcap
	return nil
}

func (e *synthFP32Experts) ForwardResident(layer int, dst []float32, input []float32, routes []backend.ExpertRoute) error {
	hidden := e.cfg.HiddenSize
	width := e.cfg.moeIntermediate()
	if layer < 0 || layer >= len(e.experts) || len(dst) != hidden || len(input) != hidden {
		return fmt.Errorf("invalid synthetic expert forward")
	}
	gateCap := e.gateCap
	if gateCap == 0 {
		gateCap = e.cfg.gateSoftcap()
	}
	upCap := e.upCap
	if upCap == 0 {
		upCap = e.cfg.upSoftcap()
	}
	for i := range dst {
		dst[i] = 0
	}
	combined := make([]float32, 2*width)
	activated := make([]float32, width)
	partial := make([]float32, hidden)
	for _, route := range routes {
		if route.Expert < 0 || route.Expert >= len(e.experts[layer]) {
			return fmt.Errorf("invalid synthetic expert %d", route.Expert)
		}
		exp := e.experts[layer][route.Expert]
		exp.gate.MatVec(combined[:width], input, nil)
		exp.up.MatVec(combined[width:], input, nil)
		softcappedSwiGLU(activated, combined, width, gateCap, upCap)
		exp.down.MatVec(partial, activated, nil)
		for i := range dst {
			dst[i] += partial[i] * route.Weight
		}
	}
	return nil
}

type synthFixture struct {
	cfg     LoopedMoEConfig
	tensors map[string]synthTensor
	experts [][]synthExpert
}

func q4SnapValues(t *testing.T, rows int, cols int, vals []float32) []float32 {
	t.Helper()
	w, err := QuantizeLinearWeight(rows, cols, vals, WeightFormatQ4, DefaultQ4GroupSize)
	if err != nil {
		t.Fatalf("Q4 snap: %v", err)
	}
	out := make([]float32, len(vals))
	row := make([]float32, cols)
	for r := 0; r < rows; r++ {
		if err := w.LookupRow(r, row); err != nil {
			t.Fatalf("Q4 snap row: %v", err)
		}
		copy(out[r*cols:], row)
	}
	return out
}

func buildSyntheticFixture(t *testing.T) *synthFixture {
	t.Helper()
	cfg := LoopedMoEConfig{
		ModelType:             "looped_moe_text",
		HiddenSize:            128,
		NumLayers:             6,
		VocabSize:             32,
		UnpaddedVocabSize:     29,
		AttentionHeads:        4,
		KVHeads:               2,
		HeadWidth:             32,
		SlidingWindowSize:     4,
		DRel:                  8,
		RelExtent:             8,
		LogScalingNFloor:      4,
		LogScalingAlpha:       0.25,
		RMSNormEpsilon:        1e-6,
		QKL2ClipThreshold:     4,
		RelL2ClipThreshold:    3,
		LocalLayerIDs:         []int{0, 2, 4},
		LayerTypes:            []string{"sliding_attention", "full_attention", "sliding_attention", "full_attention", "sliding_attention", "full_attention"},
		SConvKernel:           4,
		ConvKernel:            4,
		AttnResBlockSize:      2,
		NumExperts:            4,
		ExpertsPerToken:       2,
		IntermediateSize:      128,
		MoEIntermediate:       128,
		MLPGateSoftcap:        4,
		MLPUpSoftcap:          25,
		FinalLogitSoftcapping: 30,
		RouteScale:            1,
		EndToken:              28,
		LoopConfig:            LoopCoreConfig{CoreStart: 2, CoreEnd: 4, NumPasses: 3, GateRank: 16},
		LoopStart:             2,
		LoopEnd:               4,
		LoopPasses:            3,
		GateRank:              16,
	}
	tensors := make(map[string]synthTensor)
	rng := rand.New(rand.NewSource(12345))
	randVec := func(n int, scale float32) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64()) * scale
		}
		return v
	}
	normWeights := func(n int) []float32 {
		v := randVec(n, 0.1)
		for i := range v {
			v[i] += 1
		}
		return v
	}
	store := func(name string, shape []int64, vals []float32) {
		tensors[name] = synthTensor{shape: append([]int64(nil), shape...), vals: append([]float32(nil), vals...)}
	}
	storeVec := func(name string, vals []float32) {
		store(name, []int64{int64(len(vals))}, vals)
	}
	storeMat := func(name string, rows int, cols int, vals []float32) {
		store(name, []int64{int64(rows), int64(cols)}, vals)
	}

	hidden := cfg.HiddenSize
	vocab := cfg.VocabSize
	numLayers := cfg.numLayers()
	numExperts := cfg.numExperts()
	width := cfg.moeIntermediate()
	sconvKernel := cfg.SConvKernel
	convKernel := cfg.ConvKernel
	gateRank := cfg.effectiveGateRank()
	loopStart := cfg.loopStart()
	loopEnd := cfg.loopEnd()
	numLoop := loopEnd - loopStart

	storeMat("model.llm.embed.weight", vocab, hidden, randVec(vocab*hidden, 0.5))
	storeVec("model.llm.embed_norm.weight", normWeights(hidden))
	storeVec("model.llm.norm.weight", normWeights(hidden))
	storeMat("model.llm.unembed.weight", vocab, hidden, q4SnapValues(t, vocab, hidden, randVec(vocab*hidden, 0.08)))

	for layer := 1; layer < numLayers; layer++ {
		_, _, _, _, sliding := cfg.LayerGeometry(layer)
		name := fmt.Sprintf("model.llm.attn_res.attn_queries.%d", layer-1)
		if sliding {
			storeMat(name, 1, hidden, randVec(hidden, 0.4))
		} else {
			storeMat(name, 3, hidden, randVec(3*hidden, 0.4))
		}
	}
	for layer := 0; layer < numLayers; layer++ {
		storeVec(fmt.Sprintf("model.llm.attn_res.mlp_queries.%d", layer), randVec(hidden, 0.4))
	}
	storeVec("model.llm.attn_res.output_query", randVec(hidden, 0.4))
	storeMat("model.llm.middle_cycle_cross_pass_queries", 2*numLoop, hidden, randVec(2*numLoop*hidden, 0.4))
	storeMat("model.llm.middle_cycle_cross_pass_kv_queries", 2*numLoop, hidden, randVec(2*numLoop*hidden, 0.4))

	experts := make([][]synthExpert, numLayers)
	for l := 0; l < numLayers; l++ {
		heads, kvHeads, headDim, relExtent, sliding := cfg.LayerGeometry(l)
		dRel := cfg.DRel
		prefix := fmt.Sprintf("model.llm.layers.%d", l)

		storeMat(prefix+".attn.wq_du.weight", heads*headDim, hidden, q4SnapValues(t, heads*headDim, hidden, randVec(heads*headDim*hidden, 0.08)))
		storeMat(prefix+".attn.wk_dv.weight", kvHeads*headDim, hidden, q4SnapValues(t, kvHeads*headDim, hidden, randVec(kvHeads*headDim*hidden, 0.08)))
		storeMat(prefix+".attn.wv_dv.weight", kvHeads*headDim, hidden, q4SnapValues(t, kvHeads*headDim, hidden, randVec(kvHeads*headDim*hidden, 0.08)))
		storeMat(prefix+".attn.wr_du.weight", heads*dRel, hidden, q4SnapValues(t, heads*dRel, hidden, randVec(heads*dRel*hidden, 0.08)))
		storeMat(prefix+".attn.gate_attn.weight", heads*headDim, hidden, q4SnapValues(t, heads*headDim, hidden, randVec(heads*headDim*hidden, 0.08)))
		storeMat(prefix+".attn.wo_ud.weight", hidden, heads*headDim, q4SnapValues(t, hidden, heads*headDim, randVec(hidden*heads*headDim, 0.08)))

		if sliding {
			storeVec(prefix+".attn_norm.weight", normWeights(hidden))
			storeVec(prefix+".attn.k_sconv.weight", randVec(kvHeads*headDim*sconvKernel, 0.12))
			storeVec(prefix+".attn.v_sconv.weight", randVec(kvHeads*headDim*sconvKernel, 0.12))
		} else {
			storeVec(prefix+".q_input_norm.weight", normWeights(hidden))
			storeVec(prefix+".k_input_norm.weight", normWeights(hidden))
			storeVec(prefix+".v_input_norm.weight", normWeights(hidden))
			storeVec(prefix+".attn.k_sconv.static_w", randVec(sconvKernel*kvHeads*headDim, 0.12))
			storeVec(prefix+".attn.v_sconv.static_w", randVec(sconvKernel*kvHeads*headDim, 0.12))
			storeMat(prefix+".attn.k_sconv.weight_proj", kvHeads*sconvKernel, hidden, randVec(kvHeads*sconvKernel*hidden, 0.05))
			if l == 3 {
				storeMat(prefix+".attn.v_sconv.weight_proj.weight", kvHeads*sconvKernel, hidden, randVec(kvHeads*sconvKernel*hidden, 0.05))
			} else {
				storeMat(prefix+".attn.v_sconv.weight_proj", kvHeads*sconvKernel, hidden, randVec(kvHeads*sconvKernel*hidden, 0.05))
			}
		}

		storeVec(prefix+".attn.q_l2_clip.scale", normWeights(heads*headDim))
		storeVec(prefix+".attn.rel_l2_clip.scale", normWeights(heads*dRel))
		storeVec(prefix+".attn.rel_logits_proj.proj", randVec(dRel*relExtent, 0.12))
		storeMat(prefix+".attn.attn_sink_proj.weight", heads, hidden, randVec(heads*hidden, 0.06))
		storeVec(prefix+".attn_sconv.weight", randVec(hidden*convKernel, 0.12))
		storeVec(prefix+".mlp_norm.weight", normWeights(hidden))
		storeMat(prefix+".mlp.gate.weight", numExperts, hidden, randVec(numExperts*hidden, 0.06))
		storeVec(prefix+".mlp.gate.bias", randVec(numExperts, 0.3))
		storeVec(prefix+".mlp_sconv.weight", randVec(hidden*convKernel, 0.12))

		experts[l] = make([]synthExpert, numExperts)
		for eIdx := 0; eIdx < numExperts; eIdx++ {
			gateLW, err := NewLinearWeightF32(width, hidden, randVec(width*hidden, 0.03))
			if err != nil {
				t.Fatalf("gate expert weight: %v", err)
			}
			upLW, err := NewLinearWeightF32(width, hidden, randVec(width*hidden, 0.03))
			if err != nil {
				t.Fatalf("up expert weight: %v", err)
			}
			downLW, err := NewLinearWeightF32(hidden, width, randVec(hidden*width, 0.03))
			if err != nil {
				t.Fatalf("down expert weight: %v", err)
			}
			experts[l][eIdx] = synthExpert{gate: gateLW, up: upLW, down: downLW}
		}

		if cfg.IsLoopLayer(l) && cfg.loopPasses() > 1 {
			for _, ctrlName := range []string{"attn", "k", "v", "mlp"} {
				base := fmt.Sprintf("%s.controllers.%s", prefix, ctrlName)
				storeMat(base+".down_weight", gateRank, 2*hidden, randVec(gateRank*2*hidden, 0.06))
				storeMat(base+".forget_weight", hidden, gateRank, randVec(hidden*gateRank, 0.12))
				storeMat(base+".gain_weight", hidden, gateRank, randVec(hidden*gateRank, 0.12))
			}
		}
	}

	return &synthFixture{cfg: cfg, tensors: tensors, experts: experts}
}

func packFloat32Values(vals []float32) []byte {
	buf := make([]byte, 4*len(vals))
	for i, v := range vals {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
	}
	return buf
}

func (s *synthFixture) reader() TensorSliceReader {
	return func(name string, index *int64) (SafeTensorData, error) {
		entry, ok := s.tensors[name]
		if !ok {
			return SafeTensorData{}, fmt.Errorf("missing tensor %s: %w", name, os.ErrNotExist)
		}
		if index != nil {
			if len(entry.shape) != 2 {
				return SafeTensorData{}, fmt.Errorf("indexed tensor %s is not rank two", name)
			}
			row := int(*index)
			rows := int(entry.shape[0])
			cols := int(entry.shape[1])
			if row < 0 || row >= rows {
				return SafeTensorData{}, fmt.Errorf("tensor %s row %d out of range", name, row)
			}
			seg := entry.vals[row*cols : (row+1)*cols]
			return SafeTensorData{Name: name, DType: "F32", Shape: []int64{int64(cols)}, Bytes: packFloat32Values(seg)}, nil
		}
		return SafeTensorData{Name: name, DType: "F32", Shape: append([]int64(nil), entry.shape...), Bytes: packFloat32Values(entry.vals)}, nil
	}
}

func (s *synthFixture) fp32Experts() *synthFP32Experts {
	return &synthFP32Experts{cfg: s.cfg, experts: s.experts, gateCap: s.cfg.gateSoftcap(), upCap: s.cfg.upSoftcap()}
}

func loopedPackTQ3Matrix(vals []float32, rows int, cols int) []byte {
	const group = 128
	groups := cols / group
	codesPerRow := groups * (group * 3 / 8)
	codes := make([]byte, rows*codesPerRow)
	norms := make([]byte, rows*groups*4)
	for r := 0; r < rows; r++ {
		for g := 0; g < groups; g++ {
			start := r*cols + g*group
			seg := vals[start : start+group]
			q := routedTQ3Quantizer.Quantize(seg)
			copy(codes[r*codesPerRow+g*(group*3/8):], q.MSE)
			off := (r*groups + g) * 4
			binary.LittleEndian.PutUint32(norms[off:], math.Float32bits(q.Norm))
		}
	}
	return append(codes, norms...)
}

func (s *synthFixture) packedReader() PackedExpertReader {
	return func(layer int, expert int) (backend.Q4ExpertPage, error) {
		if layer < 0 || layer >= len(s.experts) || expert < 0 || expert >= len(s.experts[layer]) {
			return backend.Q4ExpertPage{}, fmt.Errorf("invalid synthetic packed expert")
		}
		exp := s.experts[layer][expert]
		width := s.cfg.moeIntermediate()
		hidden := s.cfg.HiddenSize
		gateUpVals := append(append([]float32(nil), exp.gate.F32...), exp.up.F32...)
		return backend.Q4ExpertPage{
			GateUp: loopedPackTQ3Matrix(gateUpVals, 2*width, hidden),
			Down:   loopedPackTQ3Matrix(exp.down.F32, hidden, width),
			Layer:  layer,
			Expert: expert,
		}, nil
	}
}

func runLoopedTokens(t *testing.T, m *LoopedMoEDecoder, tokens []int) []float32 {
	t.Helper()
	state := m.NewState()
	logits := make([]float32, m.VocabSize())
	for i, tok := range tokens {
		var lg []float32
		if i == len(tokens)-1 {
			lg = logits
		}
		if err := m.DecodeStep(state, tok, lg); err != nil {
			t.Fatalf("decode step %d token %d: %v", i, tok, err)
		}
	}
	if state.Position() != len(tokens) {
		t.Fatalf("position %d, want %d", state.Position(), len(tokens))
	}
	return append([]float32(nil), logits...)
}

func loopedCosine(a []float32, b []float32) float64 {
	var dot float64
	var na float64
	var nb float64
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	for i := 0; i < n; i++ {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

func loopedMaxAbsDiff(a []float32, b []float32) float64 {
	maxDiff := 0.0
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	for i := 0; i < n; i++ {
		d := math.Abs(float64(a[i] - b[i]))
		if d > maxDiff {
			maxDiff = d
		}
	}
	if len(a) != len(b) {
		return math.Inf(1)
	}
	return maxDiff
}

func loopedCheckFiniteRange(t *testing.T, name string, logits []float32) {
	t.Helper()
	for i, v := range logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || v <= -30 || v >= 30 {
			t.Fatalf("%s logit %d = %v outside finite range", name, i, v)
		}
	}
}

func TestLoopedMoEBlockBoundaryLayers(t *testing.T) {
	cfg := LoopedMoEConfig{NumLayers: 24, AttnResBlockSize: 6}
	for _, layer := range []int{0, 6, 12, 18} {
		if !cfg.IsBlockBoundary(layer) {
			t.Fatalf("layer %d should be a block boundary", layer)
		}
	}
	for _, layer := range []int{1, 5, 7, 23} {
		if cfg.IsBlockBoundary(layer) {
			t.Fatalf("layer %d should not be a block boundary", layer)
		}
	}
}

func TestLoopedMoEPrefillMatchesAutoregressiveDecode(t *testing.T) {
	synth := buildSyntheticFixture(t)
	model, err := NewLoopedMoEDecoder(synth.cfg, synth.reader(), synth.fp32Experts(), LoopedMoEOptions{})
	if err != nil {
		t.Fatalf("new model: %v", err)
	}
	if model.VocabSize() != 29 {
		t.Fatalf("vocab size %d, want 29", model.VocabSize())
	}
	prompt := []int{1, 5, 12, 3, 19, 7, 25}
	extra := []int{8, 14}

	stateA := model.NewState()
	logitsA := make([]float32, model.VocabSize())
	if err := model.Prefill(stateA, prompt, nil); err != nil {
		t.Fatalf("prefill: %v", err)
	}
	if err := model.DecodeStep(stateA, extra[0], nil); err != nil {
		t.Fatalf("decode extra first: %v", err)
	}
	if err := model.DecodeStep(stateA, extra[1], logitsA); err != nil {
		t.Fatalf("decode extra second: %v", err)
	}

	all := append(append([]int(nil), prompt...), extra...)
	logitsB := runLoopedTokens(t, model, all)

	diff := loopedMaxAbsDiff(logitsA, logitsB)
	if diff >= 1e-5 {
		t.Fatalf("prefill versus decode max abs diff %g logitsA=%v logitsB=%v", diff, logitsA, logitsB)
	}
	if stateA.Position() != len(all) {
		t.Fatalf("state A position %d, want %d", stateA.Position(), len(all))
	}
	loopedCheckFiniteRange(t, "prefill", logitsA)

	for l := 0; l < synth.cfg.numLayers(); l++ {
		if !synth.cfg.IsSlidingLayer(l) {
			continue
		}
		passes := 1
		if synth.cfg.IsLoopLayer(l) && synth.cfg.loopPasses() > 1 {
			passes = synth.cfg.loopPasses()
		}
		for p := 0; p < passes; p++ {
			slotIdx := synth.cfg.LogicalCacheSlot(l, p)
			if slotIdx < 0 || slotIdx >= len(stateA.slots) {
				t.Fatalf("slot %d out of range", slotIdx)
			}
			if got := len(stateA.slots[slotIdx].kv); got > synth.cfg.slidingWindowSize() {
				t.Fatalf("sliding layer %d pass %d kv len %d exceeds window %d", l, p, got, synth.cfg.slidingWindowSize())
			}
		}
	}
}

func TestLoopedMoEGenerateGreedySmoke(t *testing.T) {
	synth := buildSyntheticFixture(t)
	model, err := NewLoopedMoEDecoder(synth.cfg, synth.reader(), synth.fp32Experts(), LoopedMoEOptions{})
	if err != nil {
		t.Fatalf("new model: %v", err)
	}
	state := model.NewState()
	out, err := model.GenerateGreedy(state, []int{1, 5, 12}, 3, []int{28})
	if err != nil {
		t.Fatalf("generate greedy: %v", err)
	}
	if len(out) == 0 || len(out) > 3 {
		t.Fatalf("generated %v, want between 1 and 3 tokens", out)
	}
	for _, tok := range out {
		if tok < 0 || tok >= model.VocabSize() {
			t.Fatalf("generated token %d out of range", tok)
		}
	}
	if _, err := model.GenerateGreedy(model.NewState(), nil, 3, nil); err == nil {
		t.Fatalf("empty prompt should error")
	}
}

func TestLoopedMoETQ3PackedParity(t *testing.T) {
	synth := buildSyntheticFixture(t)
	tokens := []int{1, 5, 12, 3, 19, 7, 25, 8, 14}

	modelFP, err := NewLoopedMoEDecoder(synth.cfg, synth.reader(), synth.fp32Experts(), LoopedMoEOptions{DenseFormat: WeightFormatF32})
	if err != nil {
		t.Fatalf("new FP32 model: %v", err)
	}
	logitsFP := runLoopedTokens(t, modelFP, tokens)
	loopedCheckFiniteRange(t, "FP32", logitsFP)

	tq3Exec, err := NewHostRoutedTQ3(synth.cfg, synth.packedReader(), 1)
	if err != nil {
		t.Fatalf("new TQ3 experts: %v", err)
	}
	modelTQ, err := NewLoopedMoEDecoder(synth.cfg, synth.reader(), tq3Exec, LoopedMoEOptions{DenseFormat: WeightFormatF32})
	if err != nil {
		t.Fatalf("new TQ3 model: %v", err)
	}
	logitsTQ := runLoopedTokens(t, modelTQ, tokens)
	loopedCheckFiniteRange(t, "TQ3", logitsTQ)
	cosTQ := loopedCosine(logitsFP, logitsTQ)
	t.Logf("TQ3 cosine %g maxdiff %g", cosTQ, loopedMaxAbsDiff(logitsFP, logitsTQ))
	if cosTQ <= 0.98 {
		t.Fatalf("TQ3 cosine %g, want > 0.98", cosTQ)
	}

	modelQ4, err := NewLoopedMoEDecoder(synth.cfg, synth.reader(), synth.fp32Experts(), LoopedMoEOptions{DenseFormat: WeightFormatQ4})
	if err != nil {
		t.Fatalf("new Q4 model: %v", err)
	}
	logitsQ4 := runLoopedTokens(t, modelQ4, tokens)
	loopedCheckFiniteRange(t, "Q4", logitsQ4)
	cosQ4 := loopedCosine(logitsFP, logitsQ4)
	t.Logf("Q4 cosine %g maxdiff %g", cosQ4, loopedMaxAbsDiff(logitsFP, logitsQ4))
	if cosQ4 <= 0.98 {
		t.Fatalf("Q4 cosine %g, want > 0.98", cosQ4)
	}
}

func TestParseLoopedMoEConfigNestedDefaults(t *testing.T) {
	cfg, err := ParseLoopedMoEConfig([]byte(`{
		"eos_token_id": 199999,
		"pad_token_id": 199998,
		"text_config": {
			"hidden_size": 64,
			"num_hidden_layers": 2,
			"vocab_size": 200000,
			"num_attention_heads": 4,
			"num_key_value_heads": 2,
			"head_dim": 16,
			"n_routed_experts": 4,
			"num_experts_per_tok": 2,
			"intermediate_size": 1152,
			"sconv_kernel_size": 4
		}
	}`))
	if err != nil {
		t.Fatalf("parse nested defaults: %v", err)
	}
	if cfg.ConvKernel != 4 {
		t.Fatalf("ConvKernel %d, want 4", cfg.ConvKernel)
	}
	if cfg.SConvKernel != 4 {
		t.Fatalf("SConvKernel %d, want 4", cfg.SConvKernel)
	}
	if cfg.ConvKernelSize != 4 {
		t.Fatalf("ConvKernelSize %d, want 4", cfg.ConvKernelSize)
	}
	if cfg.MoEIntermediate != 1152 {
		t.Fatalf("MoEIntermediate %d, want 1152", cfg.MoEIntermediate)
	}
	if cfg.EndToken != 199999 {
		t.Fatalf("EndToken %d, want 199999", cfg.EndToken)
	}
	if cfg.PadTokenID != 199998 {
		t.Fatalf("PadTokenID %d, want 199998", cfg.PadTokenID)
	}

	t.Run("loader", func(t *testing.T) {
		synth := buildSyntheticFixture(t)
		loaderCfg, err := ParseLoopedMoEConfig([]byte(`{
			"eos_token_id": 28,
			"pad_token_id": 27,
			"text_config": {
				"hidden_size": 128,
				"num_hidden_layers": 6,
				"vocab_size": 32,
				"unpadded_vocab_size": 29,
				"num_attention_heads": 4,
				"num_key_value_heads": 2,
				"head_dim": 32,
				"sliding_window_size": 4,
				"d_rel": 8,
				"rel_extent": 8,
				"local_layer_ids": [0, 2, 4],
				"layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention", "sliding_attention", "full_attention"],
				"sconv_kernel_size": 4,
				"n_layers_per_attn_res_block": 2,
				"n_routed_experts": 4,
				"num_experts_per_tok": 2,
				"intermediate_size": 128,
				"loop_config": {"core_start": 2, "core_end": 4, "num_passes": 3, "gate_rank": 16},
				"loop_layer_index_start": 2,
				"loop_layer_index_end": 4,
				"loop_num_passes": 3,
				"loop_gate_rank": 16
			}
		}`))
		if err != nil {
			t.Fatalf("parse loader cfg: %v", err)
		}
		if loaderCfg.ConvKernel != 4 || loaderCfg.SConvKernel != 4 || loaderCfg.ConvKernelSize != 4 {
			t.Fatalf("loader kernels conv=%d sconv=%d convSize=%d, want 4", loaderCfg.ConvKernel, loaderCfg.SConvKernel, loaderCfg.ConvKernelSize)
		}
		if loaderCfg.EndToken != 28 {
			t.Fatalf("loader EndToken %d, want 28", loaderCfg.EndToken)
		}
		checkConvLengths := func(m *LoopedMoEDecoder) {
			t.Helper()
			want := 4 * loaderCfg.HiddenSize
			if m.convKernel != 4 {
				t.Fatalf("decoder convKernel %d, want 4", m.convKernel)
			}
			if m.sconvKernel != 4 {
				t.Fatalf("decoder sconvKernel %d, want 4", m.sconvKernel)
			}
			for l := range m.layers {
				if len(m.layers[l].attnSconv) != want {
					t.Fatalf("layer %d attn_sconv len %d, want %d", l, len(m.layers[l].attnSconv), want)
				}
				if len(m.layers[l].mlpSconv) != want {
					t.Fatalf("layer %d mlp_sconv len %d, want %d", l, len(m.layers[l].mlpSconv), want)
				}
			}
		}
		model, err := NewLoopedMoEDecoder(loaderCfg, synth.reader(), synth.fp32Experts(), LoopedMoEOptions{})
		if err != nil {
			t.Fatalf("new parsed loader model: %v", err)
		}
		checkConvLengths(model)

		direct := loaderCfg
		direct.ConvKernel = 0
		direct.ConvKernelSize = 0
		model2, err := NewLoopedMoEDecoder(direct, synth.reader(), synth.fp32Experts(), LoopedMoEOptions{})
		if err != nil {
			t.Fatalf("new direct loader model: %v", err)
		}
		if model2.cfg.ConvKernel != 4 {
			t.Fatalf("direct decoder ConvKernel %d, want 4", model2.cfg.ConvKernel)
		}
		checkConvLengths(model2)
	})
}

func TestLoopedMoEKVRingFormatsAndWraparound(t *testing.T) {
	const (
		heads   = 4
		kvHeads = 2
		headDim = 32
	)
	dim := kvHeads * headDim
	window := 4
	makeKV := func(pos int, salt float64) ([]float32, []float32) {
		k := make([]float32, dim)
		v := make([]float32, dim)
		for c := 0; c < dim; c++ {
			k[c] = float32(math.Sin(float64(pos*dim+c)*0.37+salt)) * 0.9
			v[c] = float32(math.Cos(float64(pos*dim+c)*0.53+salt)) * 0.9
		}
		return k, v
	}
	tolerances := map[LoopedKVFormat]float64{
		LoopedKVFP32: 1e-6,
		LoopedKVQ8:   0.02,
		LoopedKVQ4:   0.12,
	}
	formats := []LoopedKVFormat{LoopedKVFP32, LoopedKVQ8, LoopedKVQ4}
	for _, format := range formats {
		t.Run(string(format), func(t *testing.T) {
			tol := tolerances[format]
			ring := newLoopedKVRing(format, window, heads, kvHeads, headDim)
			origK := make([][]float32, 10)
			origV := make([][]float32, 10)
			for pos := 0; pos < 10; pos++ {
				k, v := makeKV(pos, 0.11)
				origK[pos] = append([]float32(nil), k...)
				origV[pos] = append([]float32(nil), v...)
				ring.appendKV(pos, k, v)
			}
			if ring.visitCount != 10 || ring.count != window {
				t.Fatalf("visit/count = %d/%d, want 10/%d", ring.visitCount, ring.count, window)
			}
			for slot := 0; slot < window; slot++ {
				if ring.posCache[slot] < 10-window {
					t.Fatalf("slot %d still holds stale pos %d after wraparound", slot, ring.posCache[slot])
				}
			}
			var maxErr float64
			for pos := 10 - window; pos < 10; pos++ {
				slot := pos % window
				if ring.posCache[slot] != pos {
					t.Fatalf("pos %d slot %d posCache=%d", pos, slot, ring.posCache[slot])
				}
				for c := 0; c < dim; c++ {
					if err := math.Abs(float64(ring.kValue(slot, c) - origK[pos][c])); err > maxErr {
						maxErr = err
					}
					if err := math.Abs(float64(ring.vValue(slot, c) - origV[pos][c])); err > maxErr {
						maxErr = err
					}
				}
			}
			if maxErr > tol {
				t.Fatalf("%s wraparound reconstruction maxErr %g > tol %g", format, maxErr, tol)
			}
			t.Logf("%s wraparound maxErr %g (tol %g)", format, maxErr, tol)
			winRing := newLoopedKVRing(format, 8, heads, kvHeads, headDim)
			zeroKV := make([]float32, dim)
			for pos := 0; pos < 12; pos++ {
				vConst := make([]float32, dim)
				for c := range vConst {
					vConst[c] = float32(pos + 1)
				}
				winRing.appendKV(pos, zeroKV, vConst)
			}
			q := make([]float32, heads*headDim)
			out := make([]float32, heads*headDim)
			winRing.attendRingKV(q, nil, nil, 11, window, nil, 0, 8, out)
			for i, got := range out {
				if math.Abs(float64(got-10.5)) > 1e-4 {
					t.Fatalf("%s windowed attend out[%d]=%v, want ~10.5 (window avg of pos 8..11)", format, i, got)
				}
			}
			for i := range out {
				out[i] = 0
			}
			winRing.attendRingKV(q, nil, nil, 11, 0, nil, 0, 8, out)
			for i, got := range out {
				if math.Abs(float64(got-8.5)) > 1e-4 {
					t.Fatalf("%s unwindowed attend out[%d]=%v, want ~8.5 (retained avg of pos 4..11)", format, i, got)
				}
			}
			ringA := newLoopedKVRing(format, window, heads, kvHeads, headDim)
			ringB := newLoopedKVRing(format, window, heads, kvHeads, headDim)
			set := newLoopedKVSlotSet(format, []*loopedKVRing{ringA, ringB})
			for pos := 0; pos < 10; pos++ {
				k, v := makeKV(pos, 0.11)
				ringA.appendKV(pos, k, v)
			}
			for pos := 0; pos < 6; pos++ {
				k, v := makeKV(pos, 2.7)
				ringB.appendKV(pos, k, v)
			}
			capture := func(r *loopedKVRing) []float32 {
				flat := make([]float32, 0, 2*r.capacity*r.dim)
				for slot := 0; slot < r.capacity; slot++ {
					for c := 0; c < r.dim; c++ {
						flat = append(flat, r.kValue(slot, c), r.vValue(slot, c))
					}
				}
				return flat
			}
			attend := func(r *loopedKVRing) []float32 {
				qq := make([]float32, heads*headDim)
				for i := range qq {
					qq[i] = float32(math.Sin(float64(i)*0.29)) * 0.5
				}
				oo := make([]float32, heads*headDim)
				r.attendRingKV(qq, nil, nil, 9, window, nil, 0, 8, oo)
				return oo
			}
			beforeA := capture(ringA)
			beforeB := capture(ringB)
			beforeAttend := attend(ringA)
			snap := set.snapshotAll(window)
			for pos := 10; pos < 14; pos++ {
				k, v := makeKV(pos, 9.1)
				ringA.appendKV(pos, k, v)
			}
			ringB.resetKV()
			k42, v42 := makeKV(42, 3.3)
			ringB.appendKV(42, k42, v42)
			set.restoreAll(snap)
			if d := loopedMaxAbsDiff(capture(ringA), beforeA); d != 0 {
				t.Fatalf("%s restoreAll ringA maxdiff %g, want exact restore", format, d)
			}
			if d := loopedMaxAbsDiff(capture(ringB), beforeB); d != 0 {
				t.Fatalf("%s restoreAll ringB maxdiff %g, want exact restore", format, d)
			}
			if d := loopedMaxAbsDiff(attend(ringA), beforeAttend); d != 0 {
				t.Fatalf("%s restoreAll attend maxdiff %g, want exact restore", format, d)
			}
			if ringA.visitCount != 10 || ringA.count != window || ringB.visitCount != 6 {
				t.Fatalf("%s restoreAll counts A visit/count %d/%d B visit %d, want 10/%d and 6", format, ringA.visitCount, ringA.count, ringB.visitCount, window)
			}
			k77, v77 := makeKV(77, 1.9)
			ringA.appendKV(77, k77, v77)
			set.restoreAll(snap)
			if d := loopedMaxAbsDiff(capture(ringA), beforeA); d != 0 {
				t.Fatalf("%s second restoreAll ringA maxdiff %g, want exact restore", format, d)
			}
		})
	}
	synth := buildSyntheticFixture(t)
	if synth.cfg.slidingWindowSize() != window {
		t.Fatalf("fixture sliding window %d, want %d", synth.cfg.slidingWindowSize(), window)
	}
	tokens := []int{1, 5, 12, 3, 19, 7, 25, 8, 14, 2, 9, 17}
	var refLogits []float32
	for _, format := range formats {
		model, err := NewLoopedMoEDecoder(synth.cfg, synth.reader(), synth.fp32Experts(), LoopedMoEOptions{KVFormat: format})
		if err != nil {
			t.Fatalf("new model kv=%s: %v", format, err)
		}
		state := model.NewState()
		logits := make([]float32, model.VocabSize())
		for i, tok := range tokens {
			var lg []float32
			if i == len(tokens)-1 {
				lg = logits
			}
			if err := model.DecodeStep(state, tok, lg); err != nil {
				t.Fatalf("kv=%s decode step %d token %d: %v", format, i, tok, err)
			}
		}
		loopedCheckFiniteRange(t, string(format), logits)
		if state.Position() != len(tokens) {
			t.Fatalf("kv=%s position %d, want %d", format, state.Position(), len(tokens))
		}
		if state.kvRings == nil {
			t.Fatalf("kv=%s nil kvRings", format)
		}
		slidingChecked := 0
		for slot := 0; slot < state.kvRings.Len(); slot++ {
			ring := state.kvRings.Ring(slot)
			if ring == nil {
				t.Fatalf("kv=%s slot %d nil ring", format, slot)
			}
			if ring.format != format {
				t.Fatalf("slot %d ring format %s, want %s", slot, ring.format, format)
			}
			if ring.visitCount != len(tokens) {
				t.Fatalf("kv=%s slot %d visitCount %d, want %d", format, slot, ring.visitCount, len(tokens))
			}
			phys := model.physicalLayerForSlot(slot)
			_, _, _, _, sliding := synth.cfg.LayerGeometry(phys)
			if sliding {
				slidingChecked++
				if ring.capacity != window || ring.count != window {
					t.Fatalf("kv=%s sliding slot %d phys %d cap/count %d/%d, want cap/count %d after %d tokens", format, slot, phys, ring.capacity, ring.count, window, len(tokens))
				}
			}
		}
		if slidingChecked == 0 {
			t.Fatalf("kv=%s no sliding slots checked", format)
		}
		if format == LoopedKVFP32 {
			refLogits = append([]float32(nil), logits...)
			continue
		}
		cos := loopedCosine(refLogits, logits)
		threshold := 0.98
		if format == LoopedKVQ4 {
			threshold = 0.90
		}
		t.Logf("kv=%s cosine vs fp32 %g maxdiff %g thr %g", format, cos, loopedMaxAbsDiff(refLogits, logits), threshold)
		if cos <= threshold {
			t.Fatalf("kv=%s cosine %g, want > %g", format, cos, threshold)
		}
	}
}

type synthDenseQ4Cache struct {
	fixture *synthFixture
	hits    int
}

func (c *synthDenseQ4Cache) HasDenseQ4Cache() bool { return c != nil }

func (c *synthDenseQ4Cache) DenseQ4Matrix(name string, rows int, cols int) ([]byte, []float32, bool, error) {
	if c == nil || c.fixture == nil || rows <= 0 || cols <= 0 {
		return nil, nil, false, nil
	}
	entry, ok := c.fixture.tensors[name]
	if !ok {
		return nil, nil, false, nil
	}
	if len(entry.shape) == 2 && int(entry.shape[1]) != cols {
		return nil, nil, false, nil
	}
	if len(entry.vals) < rows*cols {
		return nil, nil, false, nil
	}
	qw, err := QuantizeLinearWeight(rows, cols, entry.vals[:rows*cols], WeightFormatQ4, DefaultQ4GroupSize)
	if err != nil {
		return nil, nil, false, err
	}
	c.hits++
	return append([]byte(nil), qw.Q4...), append([]float32(nil), qw.Scales...), true, nil
}

func TestLoopedMoEDenseQ4CacheFastLoad(t *testing.T) {
	synth := buildSyntheticFixture(t)
	tokens := []int{1, 5, 12, 3, 19, 7, 25, 8, 14}
	standard, err := NewLoopedMoEDecoder(synth.cfg, synth.reader(), synth.fp32Experts(), LoopedMoEOptions{DenseFormat: WeightFormatQ4})
	if err != nil {
		t.Fatalf("new standard Q4 model: %v", err)
	}
	logitsStd := runLoopedTokens(t, standard, tokens)
	loopedCheckFiniteRange(t, "standard Q4", logitsStd)
	cache := &synthDenseQ4Cache{fixture: synth}
	fast, err := NewLoopedMoEDecoder(synth.cfg, synth.reader(), synth.fp32Experts(), LoopedMoEOptions{DenseFormat: WeightFormatQ4, DenseQ4Cache: cache})
	if err != nil {
		t.Fatalf("new fast Q4 model: %v", err)
	}
	if cache.hits == 0 {
		t.Fatalf("dense Q4 cache never hit; fast load path not exercised")
	}
	t.Logf("dense Q4 cache hits %d", cache.hits)
	if fast.unembed == nil || fast.unembed.Format != WeightFormatQ4 || len(fast.unembed.Q4) == 0 {
		t.Fatalf("fast model unembed not loaded as Q4 from cache")
	}
	logitsFast := runLoopedTokens(t, fast, tokens)
	loopedCheckFiniteRange(t, "fast Q4", logitsFast)
	cos := loopedCosine(logitsStd, logitsFast)
	diff := loopedMaxAbsDiff(logitsStd, logitsFast)
	t.Logf("Q4 cache cosine %g maxdiff %g hits %d", cos, diff, cache.hits)
	if cos <= 0.999999 {
		t.Fatalf("Q4 cache cosine %g, want > 0.999999 (maxdiff %g)", cos, diff)
	}
	if tokStd, tokFast := loopedArgmax(logitsStd), loopedArgmax(logitsFast); tokStd != tokFast {
		t.Fatalf("argmax standard %d fast %d", tokStd, tokFast)
	}
}

func TestLoopedMoEGenerateSpeculativeMatchesGreedy(t *testing.T) {
	synth := buildSyntheticFixture(t)
	model, err := NewLoopedMoEDecoder(synth.cfg, synth.reader(), synth.fp32Experts(), LoopedMoEOptions{})
	if err != nil {
		t.Fatalf("new model: %v", err)
	}
	eos := []int{synth.cfg.EndToken}
	const maxNew = 8
	runCase := func(t *testing.T, name string, prompt []int, cfg LoopedSpeculativeConfig) LoopedSpeculativeStats {
		t.Helper()
		greedy, err := model.GenerateGreedy(model.NewState(), prompt, maxNew, eos)
		if err != nil {
			t.Fatalf("%s greedy: %v", name, err)
		}
		spec, stats, err := model.GenerateSpeculative(model.NewState(), prompt, maxNew, eos, cfg)
		if err != nil {
			t.Fatalf("%s speculative: %v", name, err)
		}
		t.Logf("%s greedy=%v spec=%v stats=%+v", name, greedy, spec, stats)
		if !slices.Equal(spec, greedy) {
			t.Fatalf("%s speculative %v != greedy %v (stats %+v)", name, spec, greedy, stats)
		}
		if stats.Drafted <= 0 {
			t.Fatalf("%s stats.Drafted=%d, want >0 (spec=%v stats=%+v)", name, stats.Drafted, spec, stats)
		}
		return stats
	}
	t.Run("prompt_lookup", func(t *testing.T) {
		// Prompt covering the whole output vocab guarantees the lookup
		// suffix (the greedy next token) occurs in history, so a draft is
		// produced in the first round regardless of the predicted token.
		// It also happens to generate a full-length greedy sequence, so
		// several speculative rounds are exercised.
		prompt := make([]int, model.VocabSize())
		for i := range prompt {
			prompt[i] = i
		}
		runCase(t, "prompt_lookup", prompt, LoopedSpeculativeConfig{
			EnablePromptLookup: true,
			DraftTokens:        4,
		})
	})
	t.Run("loop_early_exit", func(t *testing.T) {
		// Same broad prompt as prompt_lookup: its greedy sequence runs to
		// maxNew tokens (no early EOS), exercising multiple loop-draft /
		// rollback rounds. DraftPasses=1 < loopPasses (3) at fixture.
		prompt := make([]int, model.VocabSize())
		for i := range prompt {
			prompt[i] = i
		}
		stats := runCase(t, "loop_early_exit", prompt, LoopedSpeculativeConfig{
			EnableLoopEarlyExit: true,
			DraftPasses:         1,
			DraftTokens:         3,
		})
		if stats.LoopDraftSteps <= 0 {
			t.Fatalf("loop early exit LoopDraftSteps=%d, want >0 stats=%+v", stats.LoopDraftSteps, stats)
		}
	})
}

func TestLoopedMoEForwardTokenTrainTrace(t *testing.T) {
	synth := buildSyntheticFixture(t)
	model, err := NewLoopedMoEDecoder(synth.cfg, synth.reader(), synth.fp32Experts(), LoopedMoEOptions{})
	if err != nil {
		t.Fatalf("new model: %v", err)
	}
	prefix := []int{1, 5, 12}
	next := 3
	refState := model.NewState()
	for _, tok := range prefix {
		if err := model.DecodeStep(refState, tok, nil); err != nil {
			t.Fatalf("reference prefix token %d: %v", tok, err)
		}
	}
	refLogits := make([]float32, model.VocabSize())
	if err := model.DecodeStep(refState, next, refLogits); err != nil {
		t.Fatalf("reference decode next: %v", err)
	}
	trainState := model.NewState()
	for _, tok := range prefix {
		if err := model.DecodeStep(trainState, tok, nil); err != nil {
			t.Fatalf("train prefix token %d: %v", tok, err)
		}
	}
	if trainState.Position() != len(prefix) {
		t.Fatalf("train state position %d, want %d", trainState.Position(), len(prefix))
	}
	logits, trace, err := model.ForwardLoopedTokenTrain(trainState, next, 0)
	if err != nil {
		t.Fatalf("ForwardLoopedTokenTrain: %v", err)
	}
	if trace == nil {
		t.Fatalf("nil trace")
	}
	loopedCheckFiniteRange(t, "train trace logits", logits)
	if d := loopedMaxAbsDiff(logits, refLogits); d >= 1e-5 {
		t.Fatalf("train vs decode maxdiff %g logits=%v ref=%v", d, logits, refLogits)
	}
	if cos := loopedCosine(logits, refLogits); cos <= 0.999999 {
		t.Fatalf("train vs decode cosine %g, want > 0.999999", cos)
	}
	if trainState.Position() != len(prefix)+1 || refState.Position() != len(prefix)+1 {
		t.Fatalf("positions train/ref = %d/%d, want %d", trainState.Position(), refState.Position(), len(prefix)+1)
	}
	if trace.Token != next || trace.Pos != len(prefix) {
		t.Fatalf("trace token/pos = %d/%d, want %d/%d", trace.Token, trace.Pos, next, len(prefix))
	}
	if trace.MaxPass != synth.cfg.loopPasses() {
		t.Fatalf("trace.MaxPass=%d, want full loop passes %d", trace.MaxPass, synth.cfg.loopPasses())
	}
	hidden := synth.cfg.HiddenSize
	for name, act := range map[string][]float32{"embedding": trace.Embedding, "hidden": trace.Hidden, "final": trace.Final, "normed": trace.Normed} {
		if len(act) != hidden {
			t.Fatalf("trace.%s len %d, want %d", name, len(act), hidden)
		}
	}
	if len(trace.Logits) != model.VocabSize() {
		t.Fatalf("trace.Logits len %d, want %d", len(trace.Logits), model.VocabSize())
	}
	if d := loopedMaxAbsDiff(trace.Logits, logits); d != 0 {
		t.Fatalf("trace.Logits vs returned logits maxdiff %g, want exact copy", d)
	}
	wantLayers := synth.cfg.TotalLogicalLayers()
	if len(trace.Layers) != wantLayers {
		t.Fatalf("trace.Layers len %d, want logical layers %d", len(trace.Layers), wantLayers)
	}
	nonZero := func(v []float32) bool {
		for _, x := range v {
			if x != 0 {
				return true
			}
		}
		return false
	}
	for i := range trace.Layers {
		lt := &trace.Layers[i]
		if len(lt.Input) != hidden || len(lt.Hidden) != hidden || len(lt.Output) != hidden {
			t.Fatalf("layer trace %d input/hidden/output lens %d/%d/%d, want %d", i, len(lt.Input), len(lt.Hidden), len(lt.Output), hidden)
		}
		if len(lt.Q) == 0 || len(lt.K) == 0 || len(lt.V) == 0 || len(lt.MoeOut) != hidden {
			t.Fatalf("layer trace %d q/k/v/moe lens %d/%d/%d/%d, moe want %d", i, len(lt.Q), len(lt.K), len(lt.V), len(lt.MoeOut), hidden)
		}
		if !nonZero(lt.Input) || !nonZero(lt.Output) {
			t.Fatalf("layer trace %d has empty/zero Input or Output activations", i)
		}
		for _, x := range lt.Output {
			if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
				t.Fatalf("layer trace %d non-finite output %v", i, x)
			}
		}
	}
	t.Logf("trace layers %d pos %d", len(trace.Layers), trace.Pos)
}
