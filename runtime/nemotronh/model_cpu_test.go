package nemotronh

import (
	"encoding/json"
	"math"
	"math/rand"
	"os"
	"testing"
)

func randSlice(rng *rand.Rand, n int, scale float32) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(rng.NormFloat64()) * scale
	}
	return out
}

func maxAbsDiff(a, b []float32) float64 {
	if len(a) != len(b) {
		return math.Inf(1)
	}
	var m float64
	for i := range a {
		d := math.Abs(float64(a[i] - b[i]))
		if d > m {
			m = d
		}
	}
	return m
}

func TestMamba2SSDMatchesSequentialStep(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	cfg := NemotronHConfig{
		HiddenSize:            32,
		NumHiddenLayers:       1,
		HybridOverridePattern: "M",
		MambaNumHeads:         8,
		MambaHeadDim:          8,
		SSMStateSize:          16,
		NGroups:               2,
		ConvKernel:            4,
		ChunkSize:             16,
		UseConvBias:           true,
		TimeStepLimit:         [2]float64{0.0, math.Inf(1)},
		LayerNormEpsilon:      1e-5,
	}
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}
	m := NewMamba2Mixer(cfg, 0)
	inProjDim := cfg.MambaInProjDim()
	inter := cfg.MambaIntermediateSize()
	m.InProjWeight = randSlice(rng, inProjDim*cfg.HiddenSize, 0.15)
	m.Conv1dWeight = randSlice(rng, cfg.MambaConvDim()*cfg.ConvKernel, 0.2)
	m.Conv1dBias = randSlice(rng, cfg.MambaConvDim(), 0.05)
	m.DTBias = randSlice(rng, cfg.MambaNumHeads, 0.3)
	m.ALog = make([]float32, cfg.MambaNumHeads)
	for h := range m.ALog {
		m.ALog[h] = float32(math.Log(float64(h+1) * 0.25))
	}
	m.D = randSlice(rng, cfg.MambaNumHeads, 0.5)
	m.NormWeight = randSlice(rng, inter, 0.5)
	m.OutProjWeight = randSlice(rng, cfg.HiddenSize*inter, 0.15)

	// Non-multiple of ChunkSize (37 = 2*16 + 5) to also test chunk padding.
	seqLen := 37
	hidden := randSlice(rng, seqLen*cfg.HiddenSize, 0.5)

	// SSD Prefill
	ssdState := &MambaLayerState{
		ConvState: make([]float32, cfg.MambaConvDim()*cfg.ConvKernel),
		SSMState:  make([]float32, inter*cfg.SSMStateSize),
	}
	ssdOut := m.PrefillSSD(hidden, seqLen, ssdState)

	// Sequential single-step decode
	stepState := &MambaLayerState{
		ConvState: make([]float32, cfg.MambaConvDim()*cfg.ConvKernel),
		SSMState:  make([]float32, inter*cfg.SSMStateSize),
	}
	stepOut := make([]float32, seqLen*cfg.HiddenSize)
	for tok := 0; tok < seqLen; tok++ {
		y := m.Step(hidden[tok*cfg.HiddenSize:(tok+1)*cfg.HiddenSize], stepState)
		copy(stepOut[tok*cfg.HiddenSize:(tok+1)*cfg.HiddenSize], y)
	}

	outDiff := maxAbsDiff(ssdOut, stepOut)
	convDiff := maxAbsDiff(ssdState.ConvState, stepState.ConvState)
	ssmDiff := maxAbsDiff(ssdState.SSMState, stepState.SSMState)
	t.Logf("Mamba-2 SSD vs sequential (seq=%d, chunk=%d): out_max_abs=%.3e conv_max_abs=%.3e ssm_max_abs=%.3e",
		seqLen, cfg.ChunkSize, outDiff, convDiff, ssmDiff)
	if outDiff > 1e-5 || convDiff > 1e-6 || ssmDiff > 1e-5 {
		t.Fatalf("parity exceeded tolerance: out=%.3e conv=%.3e ssm=%.3e", outDiff, convDiff, ssmDiff)
	}

	// Continue 5 more decode tokens from both states and verify they remain identical.
	extra := randSlice(rng, 5*cfg.HiddenSize, 0.5)
	for tok := 0; tok < 5; tok++ {
		tokIn := extra[tok*cfg.HiddenSize : (tok+1)*cfg.HiddenSize]
		y1 := m.Step(tokIn, ssdState)
		y2 := m.Step(tokIn, stepState)
		if d := maxAbsDiff(y1, y2); d > 1e-5 {
			t.Fatalf("post-prefill decode step %d diff=%.3e > 1e-5", tok, d)
		}
	}
}

func TestNemotronHMOESparseBitExact(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	cfg := NemotronHConfig{
		HiddenSize:                      64,
		NumHiddenLayers:                 1,
		HybridOverridePattern:           "E",
		NRoutedExperts:                  8,
		NumExpertsPerTok:                3,
		MoeIntermediateSize:             128,
		MoeSharedExpertIntermediateSize: 128,
		NGroup:                          2,
		TopkGroup:                       1,
		NormTopkProb:                    true,
		RoutedScalingFactor:             2.5,
	}
	router := &NemotronHTopkRouter{
		HiddenSize:          cfg.HiddenSize,
		NRoutedExperts:      cfg.NRoutedExperts,
		TopK:                cfg.NumExpertsPerTok,
		NGroup:              cfg.NGroup,
		TopkGroup:           cfg.TopkGroup,
		NormTopkProb:        cfg.NormTopkProb,
		RoutedScalingFactor: float32(cfg.RoutedScalingFactor),
		Weight:              randSlice(rng, cfg.NRoutedExperts*cfg.HiddenSize, 0.2),
		EScoreCorrBias:      randSlice(rng, cfg.NRoutedExperts, 0.1),
	}
	experts := make([]*NemotronHMLP, cfg.NRoutedExperts)
	for i := range experts {
		experts[i] = &NemotronHMLP{
			HiddenSize: cfg.HiddenSize,
			InterSize:  cfg.MoeIntermediateSize,
			UpWeight:   randSlice(rng, cfg.MoeIntermediateSize*cfg.HiddenSize, 0.2),
			DownWeight: randSlice(rng, cfg.HiddenSize*cfg.MoeIntermediateSize, 0.2),
		}
	}
	shared := &NemotronHMLP{
		HiddenSize: cfg.HiddenSize,
		InterSize:  cfg.MoeSharedExpertIntermediateSize,
		UpWeight:   randSlice(rng, cfg.MoeSharedExpertIntermediateSize*cfg.HiddenSize, 0.2),
		DownWeight: randSlice(rng, cfg.HiddenSize*cfg.MoeSharedExpertIntermediateSize, 0.2),
	}
	moe := &NemotronHMOE{
		HiddenSize: cfg.HiddenSize,
		Router:     router,
		Experts:    experts,
		Shared:     shared,
	}

	seqLen := 6
	x := randSlice(rng, seqLen*cfg.HiddenSize, 1.0)
	denseOut, _, _ := moe.Forward(x, seqLen, false)
	sparseOut, active, total := moe.Forward(x, seqLen, true)
	diff := maxAbsDiff(denseOut, sparseOut)
	sparsity := 1.0 - float64(active)/float64(total)
	t.Logf("ReLU2 MoE sparse vs dense: max_abs=%.3e active=%d/%d sparsity=%.1f%%", diff, active, total, sparsity*100)
	if diff != 0 {
		t.Fatalf("expected bit-exact 0 diff, got %.3e", diff)
	}
}

func TestNemotronHAttentionCacheConsistency(t *testing.T) {
	rng := rand.New(rand.NewSource(99))
	cfg := NemotronHConfig{
		HiddenSize:            64,
		NumHiddenLayers:       1,
		HybridOverridePattern: "*",
		NumAttentionHeads:     8,
		NumKeyValueHeads:      2,
		HeadDim:               32,
	}
	attn := NewNemotronHAttention(cfg, 0)
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	attn.QWeight = randSlice(rng, qDim*cfg.HiddenSize, 0.2)
	attn.KWeight = randSlice(rng, kvDim*cfg.HiddenSize, 0.2)
	attn.VWeight = randSlice(rng, kvDim*cfg.HiddenSize, 0.2)
	attn.OWeight = randSlice(rng, cfg.HiddenSize*qDim, 0.2)

	seqLen := 12
	x := randSlice(rng, seqLen*cfg.HiddenSize, 0.5)
	fullOut, err := attn.Forward(x, seqLen, nil)
	if err != nil {
		t.Fatal(err)
	}

	// FP16 KV cache decode step-by-step
	fp16Cache := &AttnLayerKVCache{LayerIdx: 0, IsQ4: false, NumKV: cfg.NumKeyValueHeads, HeadDim: cfg.HeadDim}
	stepOut := make([]float32, seqLen*cfg.HiddenSize)
	for tok := 0; tok < seqLen; tok++ {
		o, err := attn.Forward(x[tok*cfg.HiddenSize:(tok+1)*cfg.HiddenSize], 1, fp16Cache)
		if err != nil {
			t.Fatal(err)
		}
		copy(stepOut[tok*cfg.HiddenSize:(tok+1)*cfg.HiddenSize], o)
	}
	fp16Diff := maxAbsDiff(fullOut, stepOut)
	t.Logf("NoPE GQA full vs FP16 KV cache: max_abs=%.3e", fp16Diff)
	if fp16Diff > 5e-3 {
		t.Fatalf("FP16 KV cache diff too large: %.3e", fp16Diff)
	}

	// Q4 KV cache decode
	q4Cache := &AttnLayerKVCache{LayerIdx: 0, IsQ4: true, NumKV: cfg.NumKeyValueHeads, HeadDim: cfg.HeadDim}
	q4Out := make([]float32, seqLen*cfg.HiddenSize)
	for tok := 0; tok < seqLen; tok++ {
		o, err := attn.Forward(x[tok*cfg.HiddenSize:(tok+1)*cfg.HiddenSize], 1, q4Cache)
		if err != nil {
			t.Fatal(err)
		}
		copy(q4Out[tok*cfg.HiddenSize:(tok+1)*cfg.HiddenSize], o)
	}
	cos := CosineSimilarity(fullOut, q4Out)
	t.Logf("NoPE GQA full vs Q4 KV cache: cosine=%.6f max_abs=%.3e", cos, maxAbsDiff(fullOut, q4Out))
	if cos < 0.99 {
		t.Fatalf("Q4 KV cosine too low: %.6f", cos)
	}
}

func TestExportParityFixture(t *testing.T) {
	outPath := os.Getenv("EOS_EXPORT_FIXTURE")
	if outPath == "" {
		t.Skip("set EOS_EXPORT_FIXTURE to export parity fixture JSON")
	}
	rng := rand.New(rand.NewSource(314159))

	// 1. RMSNorm
	rnSeq, rnHid, rnEps := 5, 32, float32(1e-5)
	rnX := randSlice(rng, rnSeq*rnHid, 0.8)
	rnW := randSlice(rng, rnHid, 0.5)
	rnOut := make([]float32, len(rnX))
	RMSNormF32(rnX, rnW, rnOut, rnSeq, rnHid, rnEps)

	// 2. MambaRMSNormGated
	gnSeq, gnInter, gnGrp, gnEps := 4, 64, 16, float32(1e-5)
	gnX := randSlice(rng, gnSeq*gnInter, 0.8)
	gnZ := randSlice(rng, gnSeq*gnInter, 0.8)
	gnW := randSlice(rng, gnInter, 0.5)
	gnOut := make([]float32, len(gnX))
	MambaRMSNormGatedF32(gnX, gnZ, gnW, gnOut, gnSeq, gnInter, gnGrp, gnEps)

	// 3. Mamba2Mixer (SSD prefill with non-multiple seq=19, chunk=8 + 1 decode step)
	mCfg := NemotronHConfig{
		HiddenSize:            24,
		NumHiddenLayers:       1,
		HybridOverridePattern: "M",
		MambaNumHeads:         4,
		MambaHeadDim:          8,
		SSMStateSize:          8,
		NGroups:               2,
		ConvKernel:            4,
		ChunkSize:             8,
		UseConvBias:           true,
		TimeStepLimit:         [2]float64{0.0, math.Inf(1)},
		LayerNormEpsilon:      1e-5,
	}
	_ = mCfg.Validate()
	m := NewMamba2Mixer(mCfg, 0)
	mInProj := mCfg.MambaInProjDim()
	mInter := mCfg.MambaIntermediateSize()
	m.InProjWeight = randSlice(rng, mInProj*mCfg.HiddenSize, 0.15)
	m.Conv1dWeight = randSlice(rng, mCfg.MambaConvDim()*mCfg.ConvKernel, 0.2)
	m.Conv1dBias = randSlice(rng, mCfg.MambaConvDim(), 0.05)
	m.DTBias = randSlice(rng, mCfg.MambaNumHeads, 0.3)
	m.ALog = make([]float32, mCfg.MambaNumHeads)
	for h := range m.ALog {
		m.ALog[h] = float32(math.Log(float64(h+1) * 0.2))
	}
	m.D = randSlice(rng, mCfg.MambaNumHeads, 0.5)
	m.NormWeight = randSlice(rng, mInter, 0.5)
	m.OutProjWeight = randSlice(rng, mCfg.HiddenSize*mInter, 0.15)
	mSeq := 19
	mX := randSlice(rng, mSeq*mCfg.HiddenSize, 0.4)
	mState := &MambaLayerState{
		ConvState: make([]float32, mCfg.MambaConvDim()*mCfg.ConvKernel),
		SSMState:  make([]float32, mInter*mCfg.SSMStateSize),
	}
	mPrefillOut := m.PrefillSSD(mX, mSeq, mState)
	savedConv := append([]float32(nil), mState.ConvState...)
	savedSSM := append([]float32(nil), mState.SSMState...)
	stepX := randSlice(rng, mCfg.HiddenSize, 0.4)
	stepOut := m.Step(stepX, mState)

	// 4 & 5. Router + MoE
	eCfg := NemotronHConfig{
		HiddenSize:                      32,
		NumHiddenLayers:                 1,
		HybridOverridePattern:           "E",
		NRoutedExperts:                  8,
		NumExpertsPerTok:                3,
		MoeIntermediateSize:             48,
		MoeSharedExpertIntermediateSize: 64,
		NGroup:                          2,
		TopkGroup:                       1,
		NormTopkProb:                    true,
		RoutedScalingFactor:             2.5,
	}
	router := &NemotronHTopkRouter{
		HiddenSize:          eCfg.HiddenSize,
		NRoutedExperts:      eCfg.NRoutedExperts,
		TopK:                eCfg.NumExpertsPerTok,
		NGroup:              eCfg.NGroup,
		TopkGroup:           eCfg.TopkGroup,
		NormTopkProb:        eCfg.NormTopkProb,
		RoutedScalingFactor: float32(eCfg.RoutedScalingFactor),
		Weight:              randSlice(rng, eCfg.NRoutedExperts*eCfg.HiddenSize, 0.2),
		EScoreCorrBias:      randSlice(rng, eCfg.NRoutedExperts, 0.1),
	}
	experts := make([]*NemotronHMLP, eCfg.NRoutedExperts)
	expUp := make([][]float32, eCfg.NRoutedExperts)
	expDown := make([][]float32, eCfg.NRoutedExperts)
	for i := range experts {
		expUp[i] = randSlice(rng, eCfg.MoeIntermediateSize*eCfg.HiddenSize, 0.2)
		expDown[i] = randSlice(rng, eCfg.HiddenSize*eCfg.MoeIntermediateSize, 0.2)
		experts[i] = &NemotronHMLP{
			HiddenSize: eCfg.HiddenSize,
			InterSize:  eCfg.MoeIntermediateSize,
			UpWeight:   expUp[i],
			DownWeight: expDown[i],
		}
	}
	shUp := randSlice(rng, eCfg.MoeSharedExpertIntermediateSize*eCfg.HiddenSize, 0.2)
	shDown := randSlice(rng, eCfg.HiddenSize*eCfg.MoeSharedExpertIntermediateSize, 0.2)
	moe := &NemotronHMOE{
		HiddenSize: eCfg.HiddenSize,
		Router:     router,
		Experts:    experts,
		Shared: &NemotronHMLP{
			HiddenSize: eCfg.HiddenSize,
			InterSize:  eCfg.MoeSharedExpertIntermediateSize,
			UpWeight:   shUp,
			DownWeight: shDown,
		},
	}
	eSeq := 4
	eX := randSlice(rng, eSeq*eCfg.HiddenSize, 0.7)
	rIdx, rW := router.Route(eX, eSeq)
	moeDense, _, _ := moe.Forward(eX, eSeq, false)
	moeSparse, _, _ := moe.Forward(eX, eSeq, true)

	// 6. Attention (NoPE GQA)
	aCfg := NemotronHConfig{
		HiddenSize:            32,
		NumHiddenLayers:       1,
		HybridOverridePattern: "*",
		NumAttentionHeads:     8,
		NumKeyValueHeads:      2,
		HeadDim:               16,
	}
	attn := NewNemotronHAttention(aCfg, 0)
	qDim := aCfg.NumAttentionHeads * aCfg.HeadDim
	kvDim := aCfg.NumKeyValueHeads * aCfg.HeadDim
	attn.QWeight = randSlice(rng, qDim*aCfg.HiddenSize, 0.2)
	attn.KWeight = randSlice(rng, kvDim*aCfg.HiddenSize, 0.2)
	attn.VWeight = randSlice(rng, kvDim*aCfg.HiddenSize, 0.2)
	attn.OWeight = randSlice(rng, aCfg.HiddenSize*qDim, 0.2)
	aSeq := 7
	aX := randSlice(rng, aSeq*aCfg.HiddenSize, 0.5)
	aOut, err := attn.Forward(aX, aSeq, nil)
	if err != nil {
		t.Fatal(err)
	}

	fixture := map[string]any{
		"rmsnorm": map[string]any{
			"seq": rnSeq, "hidden": rnHid, "eps": rnEps,
			"x": rnX, "w": rnW, "out": rnOut,
		},
		"gated_norm": map[string]any{
			"seq": gnSeq, "inter": gnInter, "group": gnGrp, "eps": gnEps,
			"x": gnX, "z": gnZ, "w": gnW, "out": gnOut,
		},
		"mamba2": map[string]any{
			"seq": mSeq, "hidden": mCfg.HiddenSize,
			"num_heads": mCfg.MambaNumHeads, "head_dim": mCfg.MambaHeadDim,
			"state_size": mCfg.SSMStateSize, "n_groups": mCfg.NGroups,
			"conv_kernel": mCfg.ConvKernel, "chunk_size": mCfg.ChunkSize,
			"eps": mCfg.EffectiveRMSNormEps(),
			"x": mX, "in_proj_w": m.InProjWeight, "conv_w": m.Conv1dWeight, "conv_b": m.Conv1dBias,
			"dt_bias": m.DTBias, "a_log": m.ALog, "d": m.D, "norm_w": m.NormWeight, "out_proj_w": m.OutProjWeight,
			"prefill_out": mPrefillOut, "conv_state": savedConv, "ssm_state": savedSSM,
			"step_x": stepX, "step_out": stepOut, "step_ssm_state": mState.SSMState,
		},
		"moe": map[string]any{
			"seq": eSeq, "hidden": eCfg.HiddenSize, "inter": eCfg.MoeIntermediateSize,
			"shared_inter": eCfg.MoeSharedExpertIntermediateSize,
			"n_experts": eCfg.NRoutedExperts, "top_k": eCfg.NumExpertsPerTok,
			"n_group": eCfg.NGroup, "topk_group": eCfg.TopkGroup,
			"norm_topk_prob": eCfg.NormTopkProb, "scaling": eCfg.RoutedScalingFactor,
			"x": eX, "router_w": router.Weight, "router_b": router.EScoreCorrBias,
			"experts_up": expUp, "experts_down": expDown,
			"shared_up": shUp, "shared_down": shDown,
			"router_idx": rIdx, "router_w_out": rW,
			"dense_out": moeDense, "sparse_out": moeSparse,
		},
		"attention": map[string]any{
			"seq": aSeq, "hidden": aCfg.HiddenSize,
			"num_heads": aCfg.NumAttentionHeads, "num_kv": aCfg.NumKeyValueHeads, "head_dim": aCfg.HeadDim,
			"x": aX, "q_w": attn.QWeight, "k_w": attn.KWeight, "v_w": attn.VWeight, "o_w": attn.OWeight,
			"out": aOut,
		},
	}
	b, err := json.Marshal(fixture)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(outPath, b, 0644); err != nil {
		t.Fatal(err)
	}
}
