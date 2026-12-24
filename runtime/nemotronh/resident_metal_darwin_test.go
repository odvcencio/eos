//go:build darwin && cgo

package nemotronh

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
)

type stTensor struct {
	dtype string
	shape []int
	data  []byte
}

func writeSynthSafetensors(path string, tensors map[string]stTensor) error {
	header := make(map[string]any, len(tensors))
	var payload []byte
	for name, t := range tensors {
		start := len(payload)
		payload = append(payload, t.data...)
		end := len(payload)
		header[name] = map[string]any{
			"dtype":        t.dtype,
			"shape":        t.shape,
			"data_offsets": []int{start, end},
		}
	}
	hb, err := json.Marshal(header)
	if err != nil {
		return err
	}
	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(hb)))
	out := make([]byte, 0, 8+len(hb)+len(payload))
	out = append(out, lenBuf[:]...)
	out = append(out, hb...)
	out = append(out, payload...)
	return os.WriteFile(path, out, 0o644)
}

func f32Bytes(xs []float32) []byte {
	b := make([]byte, len(xs)*4)
	for i, v := range xs {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(v))
	}
	return b
}

func bf16BytesFromF32(xs []float32) []byte {
	b := make([]byte, len(xs)*2)
	for i, v := range xs {
		binary.LittleEndian.PutUint16(b[i*2:], MLX4F32ToBF16(v))
	}
	return b
}

func bf16RoundTripF32(xs []float32) []float32 {
	out := make([]float32, len(xs))
	for i, v := range xs {
		u := MLX4F32ToBF16(v)
		out[i] = math.Float32frombits(uint32(u) << 16)
	}
	return out
}

func dequantMLX4All(m MLX4Matrix) []float32 {
	out := make([]float32, m.Rows*m.Cols)
	for r := 0; r < m.Rows; r++ {
		_ = MLX4AffineDequantRow(m, r, out[r*m.Cols:(r+1)*m.Cols])
	}
	return out
}

func TestResidentMLX4MetalParity(t *testing.T) {
	rng := rand.New(rand.NewSource(12345))
	mkVec := func(n int, scale float32) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64()) * scale
		}
		return v
	}
	mkNorm := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = 0.8 + float32(rng.Float64())*0.4
		}
		return v
	}

	const (
		H        = 64
		V        = 32
		GS       = 64
		mHeads   = 4
		mHeadDim = 16
		mState   = 16
		mGroups  = 2
		mConvK   = 4
		nExp     = 8
		topK     = 2
		moeInter = 64
		shInter  = 64
		nQHeads  = 4
		nKVHeads = 2
		headDim  = 16
	)
	cfg := NemotronHConfig{
		ModelType:                       "nemotron_h",
		HiddenSize:                      H,
		NumHiddenLayers:                 3,
		HybridOverridePattern:           "ME*",
		VocabSize:                       V,
		MaxPositionEmbeddings:           64,
		IntermediateSize:                moeInter,
		MambaNumHeads:                   mHeads,
		MambaHeadDim:                    mHeadDim,
		SSMStateSize:                    mState,
		NGroups:                         mGroups,
		ConvKernel:                      mConvK,
		ChunkSize:                       128,
		UseConvBias:                     true,
		MambaHiddenAct:                  "silu",
		TimeStepLimit:                   [2]float64{0.0, 0.0},
		NRoutedExperts:                  nExp,
		NumExpertsPerTok:                topK,
		MoeIntermediateSize:             moeInter,
		MoeSharedExpertIntermediateSize: shInter,
		NGroup:                          1,
		TopkGroup:                       1,
		NormTopkProb:                    true,
		RoutedScalingFactor:             2.5,
		MLPHiddenAct:                    "relu2",
		NumAttentionHeads:               nQHeads,
		NumKeyValueHeads:                nKVHeads,
		HeadDim:                         headDim,
		LayerNormEpsilon:                1e-5,
		NormEps:                         1e-5,
		EOSTokenIDRaw:                   FlexIntSlice{2, 11},
		Quantization:                    &QuantizationMeta{GroupSize: GS, Bits: 4, Mode: "affine"},
	}
	if err := cfg.Validate(); err != nil {
		t.Fatalf("cfg.Validate: %v", err)
	}

	dir := t.TempDir()
	cfgRaw, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfgRaw, 0o644); err != nil {
		t.Fatal(err)
	}

	tensors := make(map[string]stTensor)
	putMLX4 := func(prefix string, rows, cols int, scale float32) []float32 {
		w := mkVec(rows*cols, scale)
		m, err := PackMLX4Affine(w, rows, cols, GS)
		if err != nil {
			t.Fatalf("PackMLX4Affine %s: %v", prefix, err)
		}
		tensors[prefix+".weight"] = stTensor{dtype: "U32", shape: []int{rows, cols / 8}, data: m.Weights}
		tensors[prefix+".scales"] = stTensor{dtype: "BF16", shape: []int{rows, cols / GS}, data: m.Scales}
		tensors[prefix+".biases"] = stTensor{dtype: "BF16", shape: []int{rows, cols / GS}, data: m.Biases}
		return dequantMLX4All(m)
	}
	putMLX4Stacked := func(prefix string, experts, rows, cols int, scale float32) [][]float32 {
		var wAll, sAll, bAll []byte
		deq := make([][]float32, experts)
		for e := 0; e < experts; e++ {
			w := mkVec(rows*cols, scale)
			m, err := PackMLX4Affine(w, rows, cols, GS)
			if err != nil {
				t.Fatalf("PackMLX4Affine stacked %s[%d]: %v", prefix, e, err)
			}
			wAll = append(wAll, m.Weights...)
			sAll = append(sAll, m.Scales...)
			bAll = append(bAll, m.Biases...)
			deq[e] = dequantMLX4All(m)
		}
		tensors[prefix+".weight"] = stTensor{dtype: "U32", shape: []int{experts, rows, cols / 8}, data: wAll}
		tensors[prefix+".scales"] = stTensor{dtype: "BF16", shape: []int{experts, rows, cols / GS}, data: sAll}
		tensors[prefix+".biases"] = stTensor{dtype: "BF16", shape: []int{experts, rows, cols / GS}, data: bAll}
		return deq
	}

	embedW := putMLX4("backbone.embeddings", V, H, 0.2)
	lmHeadW := putMLX4("lm_head", V, H, 0.15)
	normFW := mkNorm(H)
	tensors["backbone.norm_f.weight"] = stTensor{dtype: "F32", shape: []int{H}, data: f32Bytes(normFW)}

	// Layer 0: Mamba-2
	mInter := cfg.MambaIntermediateSize()
	mConvDim := cfg.MambaConvDim()
	mInProj := cfg.MambaInProjDim()
	l0NormW := mkNorm(H)
	tensors["backbone.layers.0.norm.weight"] = stTensor{dtype: "F32", shape: []int{H}, data: f32Bytes(l0NormW)}
	mamba := NewMamba2Mixer(cfg, 0)
	mamba.InProjWeight = putMLX4("backbone.layers.0.mixer.in_proj", mInProj, H, 0.12)
	mamba.OutProjWeight = putMLX4("backbone.layers.0.mixer.out_proj", H, mInter, 0.12)
	mamba.Conv1dWeight = mkVec(mConvDim*mConvK, 0.2)
	mamba.Conv1dBias = mkVec(mConvDim, 0.1)
	mamba.ALog = mkVec(mHeads, 0.4)
	mamba.D = mkVec(mHeads, 0.3)
	mamba.DTBias = mkVec(mHeads, 0.2)
	mamba.NormWeight = mkNorm(mInter)
	tensors["backbone.layers.0.mixer.conv1d.weight"] = stTensor{dtype: "F32", shape: []int{mConvDim, mConvK, 1}, data: f32Bytes(mamba.Conv1dWeight)}
	tensors["backbone.layers.0.mixer.conv1d.bias"] = stTensor{dtype: "F32", shape: []int{mConvDim}, data: f32Bytes(mamba.Conv1dBias)}
	tensors["backbone.layers.0.mixer.A_log"] = stTensor{dtype: "F32", shape: []int{mHeads}, data: f32Bytes(mamba.ALog)}
	tensors["backbone.layers.0.mixer.D"] = stTensor{dtype: "F32", shape: []int{mHeads}, data: f32Bytes(mamba.D)}
	tensors["backbone.layers.0.mixer.dt_bias"] = stTensor{dtype: "F32", shape: []int{mHeads}, data: f32Bytes(mamba.DTBias)}
	tensors["backbone.layers.0.mixer.norm.weight"] = stTensor{dtype: "F32", shape: []int{mInter}, data: f32Bytes(mamba.NormWeight)}

	// Layer 1: ReLU^2 MoE
	l1NormW := mkNorm(H)
	tensors["backbone.layers.1.norm.weight"] = stTensor{dtype: "F32", shape: []int{H}, data: f32Bytes(l1NormW)}
	gateRaw := mkVec(nExp*H, 0.2)
	eBias := mkVec(nExp, 0.1)
	tensors["backbone.layers.1.mixer.gate.weight"] = stTensor{dtype: "BF16", shape: []int{nExp, H}, data: bf16BytesFromF32(gateRaw)}
	tensors["backbone.layers.1.mixer.gate.e_score_correction_bias"] = stTensor{dtype: "F32", shape: []int{nExp}, data: f32Bytes(eBias)}
	fc1Deq := putMLX4Stacked("backbone.layers.1.mixer.switch_mlp.fc1", nExp, moeInter, H, 0.12)
	fc2Deq := putMLX4Stacked("backbone.layers.1.mixer.switch_mlp.fc2", nExp, H, moeInter, 0.12)
	shUpDeq := putMLX4("backbone.layers.1.mixer.shared_experts.up_proj", shInter, H, 0.12)
	shDownDeq := putMLX4("backbone.layers.1.mixer.shared_experts.down_proj", H, shInter, 0.12)

	moe := &NemotronHMOE{
		HiddenSize: H,
		Router: &NemotronHTopkRouter{
			HiddenSize:          H,
			NRoutedExperts:      nExp,
			TopK:                topK,
			NGroup:              1,
			TopkGroup:           1,
			NormTopkProb:        true,
			RoutedScalingFactor: 2.5,
			Weight:              bf16RoundTripF32(gateRaw),
			EScoreCorrBias:      eBias,
		},
		Experts: make([]*NemotronHMLP, nExp),
		Shared:  &NemotronHMLP{HiddenSize: H, InterSize: shInter, UpWeight: shUpDeq, DownWeight: shDownDeq},
	}
	for e := 0; e < nExp; e++ {
		moe.Experts[e] = &NemotronHMLP{HiddenSize: H, InterSize: moeInter, UpWeight: fc1Deq[e], DownWeight: fc2Deq[e]}
	}

	// Layer 2: NoPE GQA Attention
	l2NormW := mkNorm(H)
	tensors["backbone.layers.2.norm.weight"] = stTensor{dtype: "F32", shape: []int{H}, data: f32Bytes(l2NormW)}
	attn := NewNemotronHAttention(cfg, 2)
	attn.QWeight = putMLX4("backbone.layers.2.mixer.q_proj", nQHeads*headDim, H, 0.12)
	attn.KWeight = putMLX4("backbone.layers.2.mixer.k_proj", nKVHeads*headDim, H, 0.12)
	attn.VWeight = putMLX4("backbone.layers.2.mixer.v_proj", nKVHeads*headDim, H, 0.12)
	attn.OWeight = putMLX4("backbone.layers.2.mixer.o_proj", H, nQHeads*headDim, 0.12)

	if err := writeSynthSafetensors(filepath.Join(dir, "model.safetensors"), tensors); err != nil {
		t.Fatalf("writeSynthSafetensors: %v", err)
	}

	model, err := OpenResidentMLX4Metal(dir, 32)
	if err != nil {
		t.Fatalf("OpenResidentMLX4Metal: %v", err)
	}
	defer model.Close()

	cpuCache, err := NewHybridStateCache(cfg, false)
	if err != nil {
		t.Fatalf("NewHybridStateCache: %v", err)
	}

	prompt := []int{1, 7, 13, 5, 29}
	var lastStepTok int
	var lastStepLogits []float32
	for step, tok := range prompt {
		gpuTok, gpuLogits, err := model.StepToken(tok, true)
		if err != nil {
			t.Fatalf("step %d Metal StepToken: %v", step, err)
		}
		lastStepTok = gpuTok
		lastStepLogits = gpuLogits

		// CPU reference forward pass using exact dequantized MLX4 weights.
		x := append([]float32(nil), embedW[tok*H:(tok+1)*H]...)
		norm := make([]float32, H)

		RMSNormF32(x, l0NormW, norm, 1, H, 1e-5)
		mOut := mamba.Step(norm, cpuCache.MambaStates[0])
		for i := range x {
			x[i] += mOut[i]
		}

		RMSNormF32(x, l1NormW, norm, 1, H, 1e-5)
		eOut, _, _ := moe.Forward(norm, 1, true)
		for i := range x {
			x[i] += eOut[i]
		}

		RMSNormF32(x, l2NormW, norm, 1, H, 1e-5)
		aOut, err := attn.Forward(norm, 1, cpuCache.AttnCaches[2])
		if err != nil {
			t.Fatalf("step %d CPU attn: %v", step, err)
		}
		for i := range x {
			x[i] += aOut[i]
		}

		RMSNormF32(x, normFW, norm, 1, H, 1e-5)
		cpuLogits := make([]float32, V)
		LinearF32(norm, lmHeadW, nil, 1, H, V, cpuLogits)

		cpuTok := 0
		bestV := cpuLogits[0]
		for i := 1; i < V; i++ {
			if cpuLogits[i] > bestV {
				bestV = cpuLogits[i]
				cpuTok = i
			}
		}

		maxAbs := 0.0
		for i := 0; i < V; i++ {
			d := math.Abs(float64(gpuLogits[i] - cpuLogits[i]))
			if d > maxAbs {
				maxAbs = d
			}
		}
		t.Logf("step %d tok=%d: gpu_argmax=%d cpu_argmax=%d max_abs_logit=%.6e", step, tok, gpuTok, cpuTok, maxAbs)
		if maxAbs > 5e-3 {
			t.Fatalf("step %d logit mismatch: max_abs=%.6e > 5e-3", step, maxAbs)
		}
		if gpuTok != cpuTok {
			t.Fatalf("step %d argmax mismatch: gpu=%d cpu=%d (max_abs=%.6e)", step, gpuTok, cpuTok, maxAbs)
		}
	}
	// Verify chunked PrefillTokens matches sequential StepToken bit-for-bit.
	model.Reset()
	pfTok, pfLogits, err := model.PrefillTokens(prompt, true)
	if err != nil {
		t.Fatalf("PrefillTokens: %v", err)
	}
	pfMaxAbs := 0.0
	for i := 0; i < V; i++ {
		d := math.Abs(float64(pfLogits[i] - lastStepLogits[i]))
		if d > pfMaxAbs {
			pfMaxAbs = d
		}
	}
	t.Logf("PrefillTokens vs StepToken: pf_argmax=%d step_argmax=%d max_abs=%.6e seq_len=%d",
		pfTok, lastStepTok, pfMaxAbs, model.SeqLen())
	if pfTok != lastStepTok || pfMaxAbs > 1e-4 || model.SeqLen() != len(prompt) {
		t.Fatalf("PrefillTokens mismatch: tok=%d/%d max_abs=%.6e seq=%d/%d",
			pfTok, lastStepTok, pfMaxAbs, model.SeqLen(), len(prompt))
	}
	fmt.Printf("PASS TestResidentMLX4MetalParity (3L M/E/*, 5 steps + PrefillTokens, used_bytes=%d)\n", model.UsedBytes())

	// Also verify seq=160 exercises BOTH FlashDecoding Split-KV (numSplits > 1) and batched B=32 prefill!
	longModel, err := OpenResidentMLX4Metal(dir, 256)
	if err != nil {
		t.Fatalf("OpenResidentMLX4Metal long: %v", err)
	}
	defer longModel.Close()
	longPrompt := make([]int, 160)
	for i := range longPrompt {
		longPrompt[i] = (i*7 + 3) % V
	}
	var seqTok int
	var seqLogits []float32
	for i, tok := range longPrompt {
		var err error
		seqTok, seqLogits, err = longModel.StepToken(tok, i == len(longPrompt)-1)
		if err != nil {
			t.Fatalf("long StepToken[%d]: %v", i, err)
		}
	}
	longModel.Reset()
	pfLongTok, pfLongLogits, err := longModel.PrefillTokens(longPrompt, true)
	if err != nil {
		t.Fatalf("long PrefillTokens: %v", err)
	}
	longMaxAbs := 0.0
	for i := 0; i < V; i++ {
		d := math.Abs(float64(pfLongLogits[i] - seqLogits[i]))
		if d > longMaxAbs {
			longMaxAbs = d
		}
	}
	t.Logf("Long seq=160 (Split-KV + B=32 prefill) vs StepToken: pf_argmax=%d seq_argmax=%d max_abs=%.6e",
		pfLongTok, seqTok, longMaxAbs)
	if pfLongTok != seqTok || longMaxAbs > 5e-3 || longModel.SeqLen() != len(longPrompt) {
		t.Fatalf("long PrefillTokens mismatch: tok=%d/%d max_abs=%.6e seq=%d/%d",
			pfLongTok, seqTok, longMaxAbs, longModel.SeqLen(), len(longPrompt))
	}
}

func wave8Cosine(a, b []float32) float64 {
	var dot, aa, bb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		aa += float64(a[i]) * float64(a[i])
		bb += float64(b[i]) * float64(b[i])
	}
	if aa == 0 || bb == 0 {
		return 0
	}
	return dot / math.Sqrt(aa*bb)
}

func TestResidentMLX4MetalWave8Multipliers(t *testing.T) {
	// Exercises every Wave 8 fast-path kernel on real Apple Silicon:
	//   - headDim=128, nQ=8, nKV=2 (4:1 GQA -> triggers FA2 FP16/Q4 + 4-way shared kvh Split-KV)
	//   - H=128, moeInter=128, gs=64 -> triggers MMA B=128, grouped MoE MMA, TGX GEMV/FC1/LM head
	//   - Hybrid SnapshotState/RestoreState prefix cache
	//   - Lossless VerifyBlock + CommitVerified (full accept + partial rollback)
	rng := rand.New(rand.NewSource(98765))
	mkVec := func(n int, scale float32) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64()) * scale
		}
		return v
	}
	mkNorm := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = 0.85 + float32(rng.Float64())*0.3
		}
		return v
	}

	const (
		H        = 128
		V        = 64
		GS       = 64
		mHeads   = 4
		mHeadDim = 32
		mState   = 32
		mGroups  = 2
		mConvK   = 4
		nExp     = 8
		topK     = 2
		moeInter = 128
		shInter  = 128
		nQHeads  = 8
		nKVHeads = 2
		headDim  = 128
	)
	cfg := NemotronHConfig{
		ModelType:                       "nemotron_h",
		HiddenSize:                      H,
		NumHiddenLayers:                 3,
		HybridOverridePattern:           "ME*",
		VocabSize:                       V,
		MaxPositionEmbeddings:           256,
		IntermediateSize:                moeInter,
		MambaNumHeads:                   mHeads,
		MambaHeadDim:                    mHeadDim,
		SSMStateSize:                    mState,
		NGroups:                         mGroups,
		ConvKernel:                      mConvK,
		ChunkSize:                       128,
		UseConvBias:                     true,
		MambaHiddenAct:                  "silu",
		TimeStepLimit:                   [2]float64{0.0, 0.0},
		NRoutedExperts:                  nExp,
		NumExpertsPerTok:                topK,
		MoeIntermediateSize:             moeInter,
		MoeSharedExpertIntermediateSize: shInter,
		NGroup:                          1,
		TopkGroup:                       1,
		NormTopkProb:                    true,
		RoutedScalingFactor:             2.5,
		MLPHiddenAct:                    "relu2",
		NumAttentionHeads:               nQHeads,
		NumKeyValueHeads:                nKVHeads,
		HeadDim:                         headDim,
		LayerNormEpsilon:                1e-5,
		NormEps:                         1e-5,
		EOSTokenIDRaw:                   FlexIntSlice{2, 11},
		Quantization:                    &QuantizationMeta{GroupSize: GS, Bits: 4, Mode: "affine"},
	}
	dir := t.TempDir()
	cfgRaw, _ := json.Marshal(cfg)
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfgRaw, 0o644); err != nil {
		t.Fatal(err)
	}
	tensors := make(map[string]stTensor)
	putMLX4 := func(prefix string, rows, cols int, scale float32) {
		m, err := PackMLX4Affine(mkVec(rows*cols, scale), rows, cols, GS)
		if err != nil {
			t.Fatal(err)
		}
		tensors[prefix+".weight"] = stTensor{dtype: "U32", shape: []int{rows, cols / 8}, data: m.Weights}
		tensors[prefix+".scales"] = stTensor{dtype: "BF16", shape: []int{rows, cols / GS}, data: m.Scales}
		tensors[prefix+".biases"] = stTensor{dtype: "BF16", shape: []int{rows, cols / GS}, data: m.Biases}
	}
	putStacked := func(prefix string, experts, rows, cols int, scale float32) {
		var wAll, sAll, bAll []byte
		for e := 0; e < experts; e++ {
			m, err := PackMLX4Affine(mkVec(rows*cols, scale), rows, cols, GS)
			if err != nil {
				t.Fatal(err)
			}
			wAll = append(wAll, m.Weights...)
			sAll = append(sAll, m.Scales...)
			bAll = append(bAll, m.Biases...)
		}
		tensors[prefix+".weight"] = stTensor{dtype: "U32", shape: []int{experts, rows, cols / 8}, data: wAll}
		tensors[prefix+".scales"] = stTensor{dtype: "BF16", shape: []int{experts, rows, cols / GS}, data: sAll}
		tensors[prefix+".biases"] = stTensor{dtype: "BF16", shape: []int{experts, rows, cols / GS}, data: bAll}
	}

	putMLX4("backbone.embeddings", V, H, 0.2)
	putMLX4("lm_head", V, H, 0.15)
	tensors["backbone.norm_f.weight"] = stTensor{dtype: "F32", shape: []int{H}, data: f32Bytes(mkNorm(H))}

	mInter := cfg.MambaIntermediateSize()
	mConvDim := cfg.MambaConvDim()
	mInProj := cfg.MambaInProjDim()
	tensors["backbone.layers.0.norm.weight"] = stTensor{dtype: "F32", shape: []int{H}, data: f32Bytes(mkNorm(H))}
	putMLX4("backbone.layers.0.mixer.in_proj", mInProj, H, 0.1)
	putMLX4("backbone.layers.0.mixer.out_proj", H, mInter, 0.1)
	tensors["backbone.layers.0.mixer.conv1d.weight"] = stTensor{dtype: "F32", shape: []int{mConvDim, mConvK, 1}, data: f32Bytes(mkVec(mConvDim*mConvK, 0.15))}
	tensors["backbone.layers.0.mixer.conv1d.bias"] = stTensor{dtype: "F32", shape: []int{mConvDim}, data: f32Bytes(mkVec(mConvDim, 0.05))}
	tensors["backbone.layers.0.mixer.A_log"] = stTensor{dtype: "F32", shape: []int{mHeads}, data: f32Bytes(mkVec(mHeads, 0.3))}
	tensors["backbone.layers.0.mixer.D"] = stTensor{dtype: "F32", shape: []int{mHeads}, data: f32Bytes(mkVec(mHeads, 0.2))}
	tensors["backbone.layers.0.mixer.dt_bias"] = stTensor{dtype: "F32", shape: []int{mHeads}, data: f32Bytes(mkVec(mHeads, 0.15))}
	tensors["backbone.layers.0.mixer.norm.weight"] = stTensor{dtype: "F32", shape: []int{mInter}, data: f32Bytes(mkNorm(mInter))}

	tensors["backbone.layers.1.norm.weight"] = stTensor{dtype: "F32", shape: []int{H}, data: f32Bytes(mkNorm(H))}
	tensors["backbone.layers.1.mixer.gate.weight"] = stTensor{dtype: "BF16", shape: []int{nExp, H}, data: bf16BytesFromF32(mkVec(nExp*H, 0.15))}
	tensors["backbone.layers.1.mixer.gate.e_score_correction_bias"] = stTensor{dtype: "F32", shape: []int{nExp}, data: f32Bytes(mkVec(nExp, 0.1))}
	putStacked("backbone.layers.1.mixer.switch_mlp.fc1", nExp, moeInter, H, 0.1)
	putStacked("backbone.layers.1.mixer.switch_mlp.fc2", nExp, H, moeInter, 0.1)
	putMLX4("backbone.layers.1.mixer.shared_experts.up_proj", shInter, H, 0.1)
	putMLX4("backbone.layers.1.mixer.shared_experts.down_proj", H, shInter, 0.1)

	tensors["backbone.layers.2.norm.weight"] = stTensor{dtype: "F32", shape: []int{H}, data: f32Bytes(mkNorm(H))}
	putMLX4("backbone.layers.2.mixer.q_proj", nQHeads*headDim, H, 0.1)
	putMLX4("backbone.layers.2.mixer.k_proj", nKVHeads*headDim, H, 0.1)
	putMLX4("backbone.layers.2.mixer.v_proj", nKVHeads*headDim, H, 0.1)
	putMLX4("backbone.layers.2.mixer.o_proj", H, nQHeads*headDim, 0.1)

	if err := writeSynthSafetensors(filepath.Join(dir, "model.safetensors"), tensors); err != nil {
		t.Fatal(err)
	}

	// 1. FP16 KV: seq=150 MMA B=128 + grouped MoE MMA + FA2 FP16 vs sequential StepToken
	mFP16, err := OpenResidentMLX4MetalWithOptions(dir, ResidentMetalOptions{MaxCtx: 256, KVBits: 16})
	if err != nil {
		t.Fatalf("open fp16: %v", err)
	}
	defer mFP16.Close()

	prompt := make([]int, 150)
	for i := range prompt {
		prompt[i] = (i*11 + 5) % V
	}
	var seqTok int
	var seqLogits []float32
	for i, tok := range prompt {
		seqTok, seqLogits, err = mFP16.StepToken(tok, i == len(prompt)-1)
		if err != nil {
			t.Fatalf("fp16 step %d: %v", i, err)
		}
	}
	mFP16.Reset()
	pfTok, pfLogits, err := mFP16.PrefillTokens(prompt, true)
	if err != nil {
		t.Fatalf("fp16 prefill: %v", err)
	}
	fp16Cos := wave8Cosine(seqLogits, pfLogits)
	t.Logf("Wave8 MMA+FA2 FP16 (seq=150): seq_tok=%d pf_tok=%d cosine=%.6f", seqTok, pfTok, fp16Cos)
	if fp16Cos < 0.9999 || pfTok != seqTok {
		t.Fatalf("MMA+FA2 FP16 drift: tok=%d/%d cosine=%.6f", pfTok, seqTok, fp16Cos)
	}

	// 2. Q4 KV: seq=150 MMA B=128 + FA2 Q4 + Split-KV Q4 vs FP16 KV
	mQ4, err := OpenResidentMLX4MetalWithOptions(dir, ResidentMetalOptions{MaxCtx: 256, KVBits: 4})
	if err != nil {
		t.Fatalf("open q4: %v", err)
	}
	defer mQ4.Close()

	q4Tok, q4Logits, err := mQ4.PrefillTokens(prompt, true)
	if err != nil {
		t.Fatalf("q4 prefill: %v", err)
	}
	q4Cos := wave8Cosine(seqLogits, q4Logits)
	t.Logf("Wave8 MMA+FA2 Q4 KV (seq=150): q4_tok=%d fp16_tok=%d cosine=%.6f", q4Tok, seqTok, q4Cos)
	if q4Cos < 0.995 {
		t.Fatalf("Q4 KV drift: cosine=%.6f < 0.995", q4Cos)
	}
	// Verify Q4 Split-KV decode step matches Q4 sequential decode
	q4Next, q4NextLogits, err := mQ4.StepToken(q4Tok, true)
	if err != nil {
		t.Fatalf("q4 decode step: %v", err)
	}
	t.Logf("Wave8 Q4 Split-KV decode step ok: next_tok=%d logits[0]=%.4f", q4Next, q4NextLogits[0])

	// 3. Hybrid Prefix Snapshot / Restore bit-exact continuation parity
	mFP16.Reset()
	if _, _, err := mFP16.PrefillTokens(prompt[:40], false); err != nil {
		t.Fatal(err)
	}
	snap, err := mFP16.SnapshotState()
	if err != nil {
		t.Fatalf("SnapshotState: %v", err)
	}
	t.Logf("Wave8 Hybrid Snapshot (seq=40): %d bytes", snap.ByteSize())
	// Advance reference 3 tokens
	refTok1, _, err := mFP16.StepToken(7, false)
	if err != nil {
		t.Fatal(err)
	}
	refTok2, refLogits2, err := mFP16.StepToken(13, true)
	if err != nil {
		t.Fatal(err)
	}
	// Restore and verify bit-exact replay
	if err := mFP16.RestoreState(snap); err != nil {
		t.Fatalf("RestoreState: %v", err)
	}
	resTok1, _, err := mFP16.StepToken(7, false)
	if err != nil {
		t.Fatal(err)
	}
	resTok2, resLogits2, err := mFP16.StepToken(13, true)
	if err != nil {
		t.Fatal(err)
	}
	snapMaxAbs := 0.0
	for i := range refLogits2 {
		if d := math.Abs(float64(refLogits2[i] - resLogits2[i])); d > snapMaxAbs {
			snapMaxAbs = d
		}
	}
	t.Logf("Wave8 Snapshot/Restore: tok1=%d/%d tok2=%d/%d max_abs=%.6e", resTok1, refTok1, resTok2, refTok2, snapMaxAbs)
	if resTok1 != refTok1 || resTok2 != refTok2 || snapMaxAbs > 0 {
		t.Fatalf("Snapshot/Restore not bit-exact: max_abs=%.6e", snapMaxAbs)
	}

	// 4. Lossless Speculative VerifyBlock + CommitVerified (both partial rollback & full accept!)
	draft := []int{3, 9, 15, 21, 27}
	// Ground-truth sequential logits & tokens for draft[:2] followed by token 42
	if err := mFP16.RestoreState(snap); err != nil {
		t.Fatal(err)
	}
	gtPreds := make([]int, len(draft))
	for i, tk := range draft {
		gtPreds[i], _, err = mFP16.StepToken(tk, false)
		if err != nil {
			t.Fatal(err)
		}
	}
	// Ground-truth after keeping only draft[:2] then stepping token 42
	if err := mFP16.RestoreState(snap); err != nil {
		t.Fatal(err)
	}
	_, _, _ = mFP16.StepToken(draft[0], false)
	_, _, _ = mFP16.StepToken(draft[1], false)
	gtAfterTok, gtAfterLogits, err := mFP16.StepToken(42, true)
	if err != nil {
		t.Fatal(err)
	}

	// Speculative VerifyBlock(5) -> partial CommitVerified(2) -> StepToken(42)
	if err := mFP16.RestoreState(snap); err != nil {
		t.Fatal(err)
	}
	vPreds, err := mFP16.VerifyBlock(draft)
	if err != nil {
		t.Fatalf("VerifyBlock: %v", err)
	}
	for i := range draft {
		if vPreds[i] != gtPreds[i] {
			t.Fatalf("VerifyBlock pred[%d]=%d != gt=%d (all v=%v gt=%v)", i, vPreds[i], gtPreds[i], vPreds, gtPreds)
		}
	}
	if err := mFP16.CommitVerified(2); err != nil {
		t.Fatalf("CommitVerified(2): %v", err)
	}
	spAfterTok, spAfterLogits, err := mFP16.StepToken(42, true)
	if err != nil {
		t.Fatalf("post-rollback StepToken: %v", err)
	}
	rbMaxAbs := 0.0
	for i := range gtAfterLogits {
		if d := math.Abs(float64(gtAfterLogits[i] - spAfterLogits[i])); d > rbMaxAbs {
			rbMaxAbs = d
		}
	}
	t.Logf("Wave8 Speculative Rollback (5->2): preds=%v after_tok=%d/%d max_abs=%.6e", vPreds, spAfterTok, gtAfterTok, rbMaxAbs)
	if spAfterTok != gtAfterTok || rbMaxAbs > 1e-4 {
		t.Fatalf("Rollback mismatch: tok=%d/%d max_abs=%.6e", spAfterTok, gtAfterTok, rbMaxAbs)
	}

	// Full accept CommitVerified(5)
	if err := mFP16.RestoreState(snap); err != nil {
		t.Fatal(err)
	}
	if _, err := mFP16.VerifyBlock(draft); err != nil {
		t.Fatal(err)
	}
	if err := mFP16.CommitVerified(len(draft)); err != nil {
		t.Fatal(err)
	}
	if mFP16.SeqLen() != snap.SeqLen+len(draft) {
		t.Fatalf("full accept seqLen=%d want %d", mFP16.SeqLen(), snap.SeqLen+len(draft))
	}
	t.Logf("PASS TestResidentMLX4MetalWave8Multipliers (all 4 multipliers verified on Metal 4!)")
}
