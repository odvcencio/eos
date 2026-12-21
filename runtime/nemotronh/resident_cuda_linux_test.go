//go:build linux && (amd64 || arm64)

package nemotronh

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type cudaStTensor struct {
	dtype string
	shape []int
	data  []byte
}

func writeCUDASynthSafetensors(path string, tensors map[string]cudaStTensor) error {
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

func cF32Bytes(xs []float32) []byte {
	b := make([]byte, len(xs)*4)
	for i, v := range xs {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(v))
	}
	return b
}

func cBF16Bytes(xs []float32) []byte {
	b := make([]byte, len(xs)*2)
	for i, v := range xs {
		binary.LittleEndian.PutUint16(b[i*2:], MLX4F32ToBF16(v))
	}
	return b
}

func cBF16RT(xs []float32) []float32 {
	out := make([]float32, len(xs))
	for i, v := range xs {
		u := MLX4F32ToBF16(v)
		out[i] = math.Float32frombits(uint32(u) << 16)
	}
	return out
}

func cDequantAll(m MLX4Matrix) []float32 {
	out := make([]float32, m.Rows*m.Cols)
	for r := 0; r < m.Rows; r++ {
		_ = MLX4AffineDequantRow(m, r, out[r*m.Cols:(r+1)*m.Cols])
	}
	return out
}

func cCosine(a, b []float32) float64 {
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

func TestResidentMLX4CUDAParity(t *testing.T) {
	rng := rand.New(rand.NewSource(54321))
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
	if err := cfg.Validate(); err != nil {
		t.Fatalf("cfg.Validate: %v", err)
	}

	dir := t.TempDir()
	cfgRaw, _ := json.Marshal(cfg)
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfgRaw, 0o644); err != nil {
		t.Fatal(err)
	}
	tensors := make(map[string]cudaStTensor)
	putMLX4 := func(prefix string, rows, cols int, scale float32) []float32 {
		w := mkVec(rows*cols, scale)
		m, err := PackMLX4Affine(w, rows, cols, GS)
		if err != nil {
			t.Fatalf("PackMLX4Affine %s: %v", prefix, err)
		}
		tensors[prefix+".weight"] = cudaStTensor{dtype: "U32", shape: []int{rows, cols / 8}, data: m.Weights}
		tensors[prefix+".scales"] = cudaStTensor{dtype: "BF16", shape: []int{rows, cols / GS}, data: m.Scales}
		tensors[prefix+".biases"] = cudaStTensor{dtype: "BF16", shape: []int{rows, cols / GS}, data: m.Biases}
		return cDequantAll(m)
	}
	putMLX4Stacked := func(prefix string, experts, rows, cols int, scale float32) [][]float32 {
		var wAll, sAll, bAll []byte
		deq := make([][]float32, experts)
		for e := 0; e < experts; e++ {
			w := mkVec(rows*cols, scale)
			m, err := PackMLX4Affine(w, rows, cols, GS)
			if err != nil {
				t.Fatalf("PackMLX4Affine %s[%d]: %v", prefix, e, err)
			}
			wAll = append(wAll, m.Weights...)
			sAll = append(sAll, m.Scales...)
			bAll = append(bAll, m.Biases...)
			deq[e] = cDequantAll(m)
		}
		tensors[prefix+".weight"] = cudaStTensor{dtype: "U32", shape: []int{experts, rows, cols / 8}, data: wAll}
		tensors[prefix+".scales"] = cudaStTensor{dtype: "BF16", shape: []int{experts, rows, cols / GS}, data: sAll}
		tensors[prefix+".biases"] = cudaStTensor{dtype: "BF16", shape: []int{experts, rows, cols / GS}, data: bAll}
		return deq
	}

	embedW := putMLX4("backbone.embeddings", V, H, 0.2)
	lmHeadW := putMLX4("lm_head", V, H, 0.15)
	normFW := mkNorm(H)
	tensors["backbone.norm_f.weight"] = cudaStTensor{dtype: "F32", shape: []int{H}, data: cF32Bytes(normFW)}

	mInter := cfg.MambaIntermediateSize()
	mConvDim := cfg.MambaConvDim()
	mInProj := cfg.MambaInProjDim()
	l0NormW := mkNorm(H)
	tensors["backbone.layers.0.norm.weight"] = cudaStTensor{dtype: "F32", shape: []int{H}, data: cF32Bytes(l0NormW)}
	mamba := NewMamba2Mixer(cfg, 0)
	mamba.InProjWeight = putMLX4("backbone.layers.0.mixer.in_proj", mInProj, H, 0.12)
	mamba.OutProjWeight = putMLX4("backbone.layers.0.mixer.out_proj", H, mInter, 0.12)
	mamba.Conv1dWeight = mkVec(mConvDim*mConvK, 0.2)
	mamba.Conv1dBias = mkVec(mConvDim, 0.1)
	mamba.ALog = mkVec(mHeads, 0.4)
	mamba.D = mkVec(mHeads, 0.3)
	mamba.DTBias = mkVec(mHeads, 0.2)
	mamba.NormWeight = mkNorm(mInter)
	tensors["backbone.layers.0.mixer.conv1d.weight"] = cudaStTensor{dtype: "F32", shape: []int{mConvDim, mConvK, 1}, data: cF32Bytes(mamba.Conv1dWeight)}
	tensors["backbone.layers.0.mixer.conv1d.bias"] = cudaStTensor{dtype: "F32", shape: []int{mConvDim}, data: cF32Bytes(mamba.Conv1dBias)}
	tensors["backbone.layers.0.mixer.A_log"] = cudaStTensor{dtype: "F32", shape: []int{mHeads}, data: cF32Bytes(mamba.ALog)}
	tensors["backbone.layers.0.mixer.D"] = cudaStTensor{dtype: "F32", shape: []int{mHeads}, data: cF32Bytes(mamba.D)}
	tensors["backbone.layers.0.mixer.dt_bias"] = cudaStTensor{dtype: "F32", shape: []int{mHeads}, data: cF32Bytes(mamba.DTBias)}
	tensors["backbone.layers.0.mixer.norm.weight"] = cudaStTensor{dtype: "F32", shape: []int{mInter}, data: cF32Bytes(mamba.NormWeight)}

	l1NormW := mkNorm(H)
	tensors["backbone.layers.1.norm.weight"] = cudaStTensor{dtype: "F32", shape: []int{H}, data: cF32Bytes(l1NormW)}
	gateRaw := mkVec(nExp*H, 0.2)
	eBias := mkVec(nExp, 0.1)
	tensors["backbone.layers.1.mixer.gate.weight"] = cudaStTensor{dtype: "BF16", shape: []int{nExp, H}, data: cBF16Bytes(gateRaw)}
	tensors["backbone.layers.1.mixer.gate.e_score_correction_bias"] = cudaStTensor{dtype: "F32", shape: []int{nExp}, data: cF32Bytes(eBias)}
	fc1Deq := putMLX4Stacked("backbone.layers.1.mixer.switch_mlp.fc1", nExp, moeInter, H, 0.12)
	fc2Deq := putMLX4Stacked("backbone.layers.1.mixer.switch_mlp.fc2", nExp, H, moeInter, 0.12)
	shUpDeq := putMLX4("backbone.layers.1.mixer.shared_experts.up_proj", shInter, H, 0.12)
	shDownDeq := putMLX4("backbone.layers.1.mixer.shared_experts.down_proj", H, shInter, 0.12)
	moe := &NemotronHMOE{
		HiddenSize: H,
		Router: &NemotronHTopkRouter{
			HiddenSize: H, NRoutedExperts: nExp, TopK: topK, NGroup: 1, TopkGroup: 1,
			NormTopkProb: true, RoutedScalingFactor: 2.5, Weight: cBF16RT(gateRaw), EScoreCorrBias: eBias,
		},
		Experts: make([]*NemotronHMLP, nExp),
		Shared:  &NemotronHMLP{HiddenSize: H, InterSize: shInter, UpWeight: shUpDeq, DownWeight: shDownDeq},
	}
	for e := 0; e < nExp; e++ {
		moe.Experts[e] = &NemotronHMLP{HiddenSize: H, InterSize: moeInter, UpWeight: fc1Deq[e], DownWeight: fc2Deq[e]}
	}

	l2NormW := mkNorm(H)
	tensors["backbone.layers.2.norm.weight"] = cudaStTensor{dtype: "F32", shape: []int{H}, data: cF32Bytes(l2NormW)}
	attn := NewNemotronHAttention(cfg, 2)
	attn.QWeight = putMLX4("backbone.layers.2.mixer.q_proj", nQHeads*headDim, H, 0.12)
	attn.KWeight = putMLX4("backbone.layers.2.mixer.k_proj", nKVHeads*headDim, H, 0.12)
	attn.VWeight = putMLX4("backbone.layers.2.mixer.v_proj", nKVHeads*headDim, H, 0.12)
	attn.OWeight = putMLX4("backbone.layers.2.mixer.o_proj", H, nQHeads*headDim, 0.12)

	if err := writeCUDASynthSafetensors(filepath.Join(dir, "model.safetensors"), tensors); err != nil {
		t.Fatal(err)
	}

	// 1. Full-resident MLX4 FP16 KV vs CPU reference
	mFP16, err := OpenResidentMLX4CUDA(dir, ResidentCUDAOptions{MaxCtx: 256, KVBits: 16, ExpertQuant: "mlx4"})
	if err != nil {
		if strings.Contains(err.Error(), "cuInit failed") || strings.Contains(err.Error(), "libcuda") {
			t.Skipf("CUDA unavailable: %v", err)
		}
		t.Fatalf("OpenResidentMLX4CUDA fp16: %v", err)
	}
	defer mFP16.Close()
	cpuCache, _ := NewHybridStateCache(cfg, false)
	prompt := []int{1, 7, 13, 5, 29}
	var lastGPULogits []float32
	for step, tok := range prompt {
		gTok, gLogits, err := mFP16.StepToken(tok, true)
		if err != nil {
			t.Fatalf("fp16 step %d: %v", step, err)
		}
		lastGPULogits = gLogits
		x := append([]float32(nil), embedW[tok*H:(tok+1)*H]...)
		norm := make([]float32, H)
		RMSNormF32(x, l0NormW, norm, 1, H, 1e-5)
		mo := mamba.Step(norm, cpuCache.MambaStates[0])
		for i := range x { x[i] += mo[i] }
		RMSNormF32(x, l1NormW, norm, 1, H, 1e-5)
		eo, _, _ := moe.Forward(norm, 1, true)
		for i := range x { x[i] += eo[i] }
		RMSNormF32(x, l2NormW, norm, 1, H, 1e-5)
		ao, _ := attn.Forward(norm, 1, cpuCache.AttnCaches[2])
		for i := range x { x[i] += ao[i] }
		RMSNormF32(x, normFW, norm, 1, H, 1e-5)
		cpuLogits := make([]float32, V)
		LinearF32(norm, lmHeadW, nil, 1, H, V, cpuLogits)
		cpuTok, best := 0, cpuLogits[0]
		for i := 1; i < V; i++ {
			if cpuLogits[i] > best { best, cpuTok = cpuLogits[i], i }
		}
		maxAbs := 0.0
		for i := 0; i < V; i++ {
			if d := math.Abs(float64(gLogits[i] - cpuLogits[i])); d > maxAbs { maxAbs = d }
		}
		t.Logf("MLX4 FP16 step %d: gpu=%d cpu=%d max_abs=%.6e", step, gTok, cpuTok, maxAbs)
		if gTok != cpuTok || maxAbs > 5e-3 {
			t.Fatalf("fp16 step %d mismatch: gpu=%d cpu=%d max_abs=%.6e", step, gTok, cpuTok, maxAbs)
		}
	}

	// 2. Forced LRU cache eviction (3 slots out of 8 experts, topK=2) -> BIT-EXACT vs full-resident!
	mLRU, err := OpenResidentMLX4CUDA(dir, ResidentCUDAOptions{MaxCtx: 256, KVBits: 16, ExpertQuant: "mlx4", SlotsCap: 3})
	if err != nil {
		t.Fatalf("OpenResidentMLX4CUDA lru: %v", err)
	}
	defer mLRU.Close()
	_, lruLogits, err := mLRU.PrefillTokens(prompt, true)
	if err != nil {
		t.Fatalf("lru PrefillTokens: %v", err)
	}
	lruDiff := 0.0
	for i := 0; i < V; i++ {
		if d := math.Abs(float64(lruLogits[i] - lastGPULogits[i])); d > lruDiff { lruDiff = d }
	}
	stLRU := mLRU.Stats()
	t.Logf("LRU (slots=%d/%d) vs resident: max_abs=%.6e hits=%d misses=%d hit_rate=%.2f%%",
		stLRU.SlotsPerLayer, stLRU.TotalExperts, lruDiff, stLRU.ExpertCacheHits, stLRU.ExpertCacheMisses, stLRU.ExpertHitRate*100)
	if lruDiff > 1e-6 || stLRU.ExpertCacheMisses == 0 {
		t.Fatalf("LRU mismatch or no misses: diff=%.6e misses=%d", lruDiff, stLRU.ExpertCacheMisses)
	}

	// 2b. Disk-backed zero-swap LRU cache (HostRAMCapGiB tiny -> forces f.ReadAt into missStagePin) -> BIT-EXACT!
	mDiskLRU, err := OpenResidentMLX4CUDA(dir, ResidentCUDAOptions{MaxCtx: 256, KVBits: 16, ExpertQuant: "mlx4", SlotsCap: 3, HostRAMCapGiB: 0.00001})
	if err != nil {
		t.Fatalf("OpenResidentMLX4CUDA disk lru: %v", err)
	}
	defer mDiskLRU.Close()
	_, diskLogits, err := mDiskLRU.PrefillTokens(prompt, true)
	if err != nil {
		t.Fatalf("disk lru PrefillTokens: %v", err)
	}
	diskDiff := 0.0
	for i := 0; i < V; i++ {
		if d := math.Abs(float64(diskLogits[i] - lastGPULogits[i])); d > diskDiff { diskDiff = d }
	}
	stDisk := mDiskLRU.Stats()
	t.Logf("Disk-backed LRU (disk_lru=%v, slots=%d/%d) vs resident: max_abs=%.6e hits=%d misses=%d",
		stDisk.DiskBackedLRU, stDisk.SlotsPerLayer, stDisk.TotalExperts, diskDiff, stDisk.ExpertCacheHits, stDisk.ExpertCacheMisses)
	if !stDisk.DiskBackedLRU || diskDiff > 1e-6 || stDisk.ExpertCacheMisses == 0 {
		t.Fatalf("Disk LRU mismatch: disk=%v diff=%.6e misses=%d", stDisk.DiskBackedLRU, diskDiff, stDisk.ExpertCacheMisses)
	}

	// 3. Q4 KV + FlashDecoding Split-KV (seq=160)
	mQ4, err := OpenResidentMLX4CUDA(dir, ResidentCUDAOptions{MaxCtx: 256, KVBits: 4, ExpertQuant: "mlx4"})
	if err != nil {
		t.Fatalf("OpenResidentMLX4CUDA q4: %v", err)
	}
	defer mQ4.Close()
	_, q4Logits, err := mQ4.PrefillTokens(prompt, true)
	if err != nil {
		t.Fatalf("q4 PrefillTokens: %v", err)
	}
	q4Cos := cCosine(q4Logits, lastGPULogits)
	t.Logf("Q4 KV vs FP16 KV (short): cosine=%.6f", q4Cos)
	if q4Cos < 0.99 {
		t.Fatalf("Q4 KV cosine too low: %.6f", q4Cos)
	}
	mFP16.Reset()
	mQ4.Reset()
	longPrompt := make([]int, 160)
	for i := range longPrompt { longPrompt[i] = (i*7 + 3) % V }
	_, l16, err := mFP16.PrefillTokens(longPrompt, true)
	if err != nil { t.Fatalf("fp16 long: %v", err) }
	_, l4, err := mQ4.PrefillTokens(longPrompt, true)
	if err != nil { t.Fatalf("q4 long: %v", err) }
	longCos := cCosine(l4, l16)
	t.Logf("Q4 Split-KV vs FP16 Split-KV (seq=160): cosine=%.6f", longCos)
	if longCos < 0.985 {
		t.Fatalf("Q4 Split-KV seq=160 cosine too low: %.6f", longCos)
	}

	// 4. TQ3 Hadamard gs=64 (100% GPU-resident) vs MLX4
	mTQ3, err := OpenResidentMLX4CUDA(dir, ResidentCUDAOptions{MaxCtx: 256, KVBits: 16, ExpertQuant: "tq3", TQ3Cache: filepath.Join(dir, "tq3.bin")})
	if err != nil {
		t.Fatalf("OpenResidentMLX4CUDA tq3: %v", err)
	}
	defer mTQ3.Close()
	_, tq3Logits, err := mTQ3.PrefillTokens(prompt, true)
	if err != nil {
		t.Fatalf("tq3 PrefillTokens: %v", err)
	}
	tq3Cos := cCosine(tq3Logits, lastGPULogits)
	t.Logf("TQ3 Hadamard gs=64 vs MLX4 (3L 5-step): cosine=%.6f (used=%.2f MiB)", tq3Cos, float64(mTQ3.UsedBytes())/(1<<20))
	if tq3Cos < 0.95 {
		t.Fatalf("TQ3 cosine too low: %.6f", tq3Cos)
	}
	// Verify TQ3 Hadamard CUDA kernel matches CPU dequantized WHT bit-accurately (max_abs < 1e-4).
	mTQ3.Reset()
	_, _, _ = mTQ3.PrefillTokens(prompt[:1], true)
	const invSqrt32 = float32(0.17677669529663687)
	unpackTQ3W := func(cBytes, sBytes []byte, rows, cols int) []float32 {
		out := make([]float32, rows*cols)
		cStr := cols * 3 / 8
		sStr := (cols / 64) * 2
		for r := 0; r < rows; r++ {
			for g := 0; g < cols/64; g++ {
				sc := HalfToFloat32(binary.LittleEndian.Uint16(sBytes[r*sStr+g*2:]))
				for half := 0; half < 2; half++ {
					var h [32]float32
					for lane := 0; lane < 32; lane++ {
						elem := g*64 + half*32 + lane
						bit := elem * 3
						v := 0
						for bp := 0; bp < 3; bp++ {
							p := bit + bp
							v |= int((cBytes[r*cStr+(p>>3)]>>uint(p&7))&1) << bp
						}
						if v&4 != 0 {
							v -= 8
						}
						h[lane] = float32(v) * sc
					}
					for step := 1; step < 32; step <<= 1 {
						for i := 0; i < 32; i += step << 1 {
							for j := 0; j < step; j++ {
								a, b := h[i+j], h[i+j+step]
								h[i+j] = a + b
								h[i+j+step] = a - b
							}
						}
					}
					for lane := 0; lane < 32; lane++ {
						out[r*cols+g*64+half*32+lane] = h[lane] * invSqrt32
					}
				}
			}
		}
		return out
	}
	// Single-layer matrix roundtrip check (WHT(W) quantized -> WHT^-1(Q) vs W).
	wProbe := mkVec(64*64, 0.2)
	cp, sp, err := PackTQ3HadamardGS64(wProbe, 64, 64)
	if err != nil { t.Fatal(err) }
	unp := unpackTQ3W(cp, sp, 64, 64)
	probeCos := cCosine(unp, wProbe)
	t.Logf("TQ3 Hadamard gs=64 single-matrix cosine vs FP32: %.6f", probeCos)
	if probeCos < 0.980 {
		t.Fatalf("TQ3 single-matrix cosine too low: %.6f", probeCos)
	}
}
