package eosruntime

import (
	"fmt"
	"math"
	"math/rand"
	"path/filepath"
	"sync"
	"testing"
	"time"

	_ "m31labs.dev/eos/runtime/backends/cuda"
)

func buildSyntheticLoRAAdapter(id string, cfg DecoderConfig, rank int, scale float32, seed int64) DecoderLoRAAdapter {
	rng := rand.New(rand.NewSource(seed))
	hidden := cfg.HiddenSize
	inter := cfg.IntermediateSize
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim

	makeMat := func(inDim, outDim int) *DecoderLoRAMatrix {
		a := make([]float32, rank*inDim)
		b := make([]float32, outDim*rank)
		aScale := float32(0.12 / math.Sqrt(float64(inDim)))
		bScale := float32(0.12 / math.Sqrt(float64(rank)))
		for i := range a {
			a[i] = float32(rng.NormFloat64()) * aScale
		}
		for i := range b {
			b[i] = float32(rng.NormFloat64()) * bScale
		}
		return &DecoderLoRAMatrix{
			Rank:   rank,
			InDim:  inDim,
			OutDim: outDim,
			A:      a,
			B:      b,
		}
	}

	layers := make([]DecoderLoRALayer, cfg.NumHiddenLayers)
	for l := 0; l < cfg.NumHiddenLayers; l++ {
		layers[l] = DecoderLoRALayer{
			QProj:    makeMat(hidden, qDim),
			KProj:    makeMat(hidden, kvDim),
			VProj:    makeMat(hidden, kvDim),
			OProj:    makeMat(qDim, hidden),
			GateProj: makeMat(hidden, inter),
			UpProj:   makeMat(hidden, inter),
			DownProj: makeMat(inter, hidden),
		}
	}
	return DecoderLoRAAdapter{
		ID:     id,
		Scale:  scale,
		Layers: layers,
	}
}

func TestDecoderLoRA_CPUvsCUDA_Q4AndMultiAdapterComposition(t *testing.T) {
	cfg := DecoderConfig{
		ModelType:             "qwen3",
		VocabSize:             512,
		HiddenSize:            256,
		IntermediateSize:      768,
		NumHiddenLayers:       4,
		NumAttentionHeads:     4,
		NumKeyValueHeads:      2,
		HeadDim:               64,
		MaxPositionEmbeddings: 128,
		RMSNormEps:            1e-6,
		RopeTheta:             1000000,
		UseQKVBiases:          true,
		UseQKNorm:             true,
		LoopStart:             1,
		LoopEnd:               3,
		LoopPasses:            3,
		SlidingWindowSize:     4,
		GlobalLayerStride:     3,
		FinalLogitSoftcap:     25.0,
	}

	model := buildSyntheticDecoderModel(t, cfg, 202604, WeightFormatQ4)
	if err := model.EnableCUDA(); err != nil {
		if isCUDAUnavailableErr(err) {
			t.Skipf("CUDA unavailable: %v", err)
		}
		t.Fatalf("EnableCUDA: %v", err)
	}
	defer model.Close()

	prompt := []int32{7, 42, 117, 255, 19, 301, 411, 88, 12, 64}
	decodeToks := []int32{5, 99, 201, 14, 333, 77, 180, 405}

	runCPU := func() ([]float32, [][]float32, []int32) {
		cache, err := model.NewKVCache(KVCacheModeDense, 0, 64)
		if err != nil {
			t.Fatalf("cpu NewKVCache: %v", err)
		}
		defer cache.Close()
		prefillLogits, err := model.prefillCPU(prompt, cache)
		if err != nil {
			t.Fatalf("cpu prefill: %v", err)
		}
		steps := make([][]float32, len(decodeToks))
		for i, tok := range decodeToks {
			steps[i], err = model.forwardToken(tok, cache, true)
			if err != nil {
				t.Fatalf("cpu decode[%d]: %v", i, err)
			}
		}
		hostOnly := false
		gen, err := model.Generate(prompt, GenerateOptions{
			MaxNewTokens: 8,
			Temperature:  0,
			StopTokenIDs: []int32{9999},
			UseCUDA:      &hostOnly,
		})
		if err != nil {
			t.Fatalf("cpu Generate: %v", err)
		}
		return prefillLogits, steps, gen.GeneratedTokens
	}

	runCUDA := func() ([]float32, [][]float32, []int32) {
		cache, err := model.NewKVCache(KVCacheModeDense, 0, 64)
		if err != nil {
			t.Fatalf("cuda NewKVCache: %v", err)
		}
		defer cache.Close()
		prefillLogits, err := model.Prefill(prompt, cache)
		if err != nil {
			t.Fatalf("cuda Prefill: %v", err)
		}
		steps := make([][]float32, len(decodeToks))
		for i, tok := range decodeToks {
			steps[i], err = model.DecodeStep(tok, cache)
			if err != nil {
				t.Fatalf("cuda DecodeStep[%d]: %v", i, err)
			}
		}
		useGPU := true
		gen, err := model.Generate(prompt, GenerateOptions{
			MaxNewTokens: 8,
			Temperature:  0,
			StopTokenIDs: []int32{9999},
			UseCUDA:      &useGPU,
		})
		if err != nil {
			t.Fatalf("cuda Generate: %v", err)
		}
		return prefillLogits, steps, gen.GeneratedTokens
	}

	checkParity := func(label string) ([]float32, []float32) {
		t.Helper()
		cpuPre, cpuSteps, cpuGen := runCPU()
		gpuPre, gpuSteps, gpuGen := runCUDA()

		minCos := cosineSimF32(gpuPre, cpuPre)
		for i := range cpuSteps {
			c := cosineSimF32(gpuSteps[i], cpuSteps[i])
			if c < minCos {
				minCos = c
			}
		}
		if minCos <= 0.9999 {
			t.Fatalf("%s: min_cos = %.6f, want > 0.9999", label, minCos)
		}
		if len(cpuGen) != len(gpuGen) {
			t.Fatalf("%s: generated len cpu=%d gpu=%d", label, len(cpuGen), len(gpuGen))
		}
		for i := range cpuGen {
			if cpuGen[i] != gpuGen[i] {
				t.Fatalf("%s: greedy token mismatch at %d: cpu=%v gpu=%v", label, i, cpuGen, gpuGen)
			}
		}
		t.Logf("%s: min_cos=%.6f greedy_tokens=%v", label, minCos, gpuGen)
		return cpuPre, gpuPre
	}

	// 1. Base (no LoRA)
	baseCPU, baseGPU := checkParity("base")
	if got := model.LoRAVRAMBytes(); got != 0 {
		t.Fatalf("expected LoRAVRAMBytes == 0 with no adapters, got %d", got)
	}

	// 2. Single LoRA
	adapter1 := buildSyntheticLoRAAdapter("skill-go", cfg, 2, 0.6, 101)
	tSwap1 := time.Now()
	if err := model.SetLoRA([]DecoderLoRAAdapter{adapter1}); err != nil {
		t.Fatalf("SetLoRA(adapter1): %v", err)
	}
	swapDur1 := time.Since(tSwap1)
	vram1 := model.LoRAVRAMBytes()
	if vram1 == 0 {
		t.Fatalf("expected LoRAVRAMBytes() > 0 after SetLoRA")
	}
	if swapDur1 >= 5*time.Millisecond {
		t.Fatalf("SetLoRA(adapter1) took %v, want < 5ms", swapDur1)
	}
	t.Logf("SetLoRA(1 adapter, rank=2): swap=%v vram=%d bytes", swapDur1, vram1)

	oneCPU, oneGPU := checkParity("single_lora")
	if diff := maxAbsDiffF32(baseGPU, oneGPU); diff < 1e-3 {
		t.Fatalf("expected LoRA to change logits meaningfully, maxAbsDiff=%g", diff)
	}
	_ = oneCPU

	// 3. Two composed LoRAs (Scale=0.6, Scale=0.4)
	adapter2 := buildSyntheticLoRAAdapter("skill-sql", cfg, 2, 0.4, 202)
	tSwap2 := time.Now()
	if err := model.SetLoRA([]DecoderLoRAAdapter{adapter1, adapter2}); err != nil {
		t.Fatalf("SetLoRA(adapter1, adapter2): %v", err)
	}
	swapDur2 := time.Since(tSwap2)
	vram2 := model.LoRAVRAMBytes()
	if vram2 != 2*vram1 {
		t.Fatalf("expected 2-adapter LoRAVRAMBytes=%d, got %d", 2*vram1, vram2)
	}
	if swapDur2 >= 5*time.Millisecond {
		t.Fatalf("SetLoRA(2 adapters) took %v, want < 5ms", swapDur2)
	}
	t.Logf("SetLoRA(2 adapters, rank=2): swap=%v vram=%d bytes", swapDur2, vram2)

	_, twoGPU := checkParity("composed_2_loras")
	if diff := maxAbsDiffF32(oneGPU, twoGPU); diff < 1e-3 {
		t.Fatalf("expected 2nd LoRA to change logits meaningfully, maxAbsDiff=%g", diff)
	}

	// Verify multi-block rank (>4) kernel path (grid > 1 in eos_dec_lora_gemv_a_f32).
	rank8 := buildSyntheticLoRAAdapter("skill-rank8", cfg, 8, 0.5, 303)
	if err := model.SetLoRA([]DecoderLoRAAdapter{rank8}); err != nil {
		t.Fatalf("SetLoRA(rank8): %v", err)
	}
	checkParity("rank8_multiblock")

	// 4. ClearLoRA restores base logits identically and frees VRAM.
	model.ClearLoRA()
	if got := model.LoRAVRAMBytes(); got != 0 {
		t.Fatalf("expected LoRAVRAMBytes == 0 after ClearLoRA, got %d", got)
	}
	if got := model.ActiveLoRA(); len(got) != 0 {
		t.Fatalf("expected ActiveLoRA empty after ClearLoRA, got %d", len(got))
	}

	clearedCPU, clearedGPU := checkParity("cleared")
	if diff := maxAbsDiffF32(baseCPU, clearedCPU); diff >= 1e-5 {
		t.Fatalf("CPU ClearLoRA maxAbsDiff from base = %g, want < 1e-5", diff)
	}
	if diff := maxAbsDiffF32(baseGPU, clearedGPU); diff >= 1e-5 {
		t.Fatalf("CUDA ClearLoRA maxAbsDiff from base = %g, want < 1e-5", diff)
	}
}

func TestDecoderLoRA_ValidationSnapshotPreEnableAndRace(t *testing.T) {
	cfg := DecoderConfig{
		ModelType:             "qwen3",
		VocabSize:             128,
		HiddenSize:            64,
		IntermediateSize:      192,
		NumHiddenLayers:       2,
		NumAttentionHeads:     4,
		NumKeyValueHeads:      2,
		HeadDim:               16,
		MaxPositionEmbeddings: 64,
		RMSNormEps:            1e-6,
		RopeTheta:             1000000,
	}
	model := buildSyntheticDecoderModel(t, cfg, 777, WeightFormatF32)

	// Validation checks.
	badLayers := buildSyntheticLoRAAdapter("bad-layers", cfg, 4, 1.0, 1)
	badLayers.Layers = badLayers.Layers[:1]
	if err := model.SetLoRA([]DecoderLoRAAdapter{badLayers}); err == nil {
		t.Fatalf("expected error for wrong layer count")
	}

	badRank := buildSyntheticLoRAAdapter("bad-rank", cfg, 4, 1.0, 2)
	badRank.Layers[0].QProj.Rank = 0
	if err := model.SetLoRA([]DecoderLoRAAdapter{badRank}); err == nil {
		t.Fatalf("expected error for zero rank")
	}

	badDim := buildSyntheticLoRAAdapter("bad-dim", cfg, 4, 1.0, 3)
	badDim.Layers[0].DownProj.InDim = 123
	if err := model.SetLoRA([]DecoderLoRAAdapter{badDim}); err == nil {
		t.Fatalf("expected error for mismatched InDim")
	}

	badSlice := buildSyntheticLoRAAdapter("bad-slice", cfg, 4, 1.0, 4)
	badSlice.Layers[0].UpProj.B = badSlice.Layers[0].UpProj.B[:1]
	if err := model.SetLoRA([]DecoderLoRAAdapter{badSlice}); err == nil {
		t.Fatalf("expected error for wrong B slice length")
	}

	// SetLoRA before EnableCUDA + deep copy snapshot isolation.
	ad := buildSyntheticLoRAAdapter("pre-cuda", cfg, 4, 0.75, 55)
	origA0 := ad.Layers[0].QProj.A[0]
	if err := model.SetLoRA([]DecoderLoRAAdapter{ad}); err != nil {
		t.Fatalf("SetLoRA before EnableCUDA: %v", err)
	}
	ad.Layers[0].QProj.A[0] = 9999.0
	snap := model.ActiveLoRA()
	if len(snap) != 1 || snap[0].Layers[0].QProj.A[0] != origA0 {
		t.Fatalf("expected ActiveLoRA snapshot to be isolated from input mutation")
	}
	snap[0].Layers[0].QProj.A[0] = -8888.0
	snap2 := model.ActiveLoRA()
	if snap2[0].Layers[0].QProj.A[0] != origA0 {
		t.Fatalf("expected ActiveLoRA snapshot to be isolated from returned slice mutation")
	}

	// Concurrent CPU forward + SetLoRA + ActiveLoRA under -race.
	var wg sync.WaitGroup
	for g := 0; g < 3; g++ {
		wg.Add(1)
		go func(gid int) {
			defer wg.Done()
			cache, err := model.NewKVCache(KVCacheModeDense, 0, 32)
			if err != nil {
				t.Errorf("goroutine %d NewKVCache: %v", gid, err)
				return
			}
			defer cache.Close()
			for step := 0; step < 6; step++ {
				if _, err := model.Prefill([]int32{1, 2, 3}, cache); err != nil {
					t.Errorf("goroutine %d Prefill: %v", gid, err)
					return
				}
				cache.Reset()
			}
		}(g)
	}
	wg.Add(1)
	go func() {
		defer wg.Done()
		alt := buildSyntheticLoRAAdapter("swap", cfg, 4, 0.5, 66)
		for i := 0; i < 10; i++ {
			if i%2 == 0 {
				if err := model.SetLoRA([]DecoderLoRAAdapter{alt}); err != nil {
					t.Errorf("SetLoRA: %v", err)
				}
			} else {
				_ = model.ActiveLoRA()
			}
		}
	}()
	wg.Wait()

	// EnableCUDA should automatically push activeLoRAs to GPU.
	if err := model.SetLoRA([]DecoderLoRAAdapter{ad}); err != nil {
		t.Fatalf("SetLoRA before EnableCUDA: %v", err)
	}
	if err := model.EnableCUDA(); err != nil {
		if isCUDAUnavailableErr(err) {
			t.Skipf("CUDA unavailable: %v", err)
		}
		t.Fatalf("EnableCUDA: %v", err)
	}
	defer model.Close()
	if model.LoRAVRAMBytes() == 0 {
		t.Fatalf("expected EnableCUDA to upload pre-set activeLoRAs to GPU")
	}
}

func TestDecoderLoRA_NeedleQ4CPUvsCUDAParityAndVRAM(t *testing.T) {
	cfg := DecoderConfig{
		ModelType:             "qwen3",
		VocabSize:             512,
		HiddenSize:            256,
		IntermediateSize:      768,
		NumHiddenLayers:       4,
		NumAttentionHeads:     4,
		NumKeyValueHeads:      2,
		HeadDim:               64,
		MaxPositionEmbeddings: 128,
		RMSNormEps:            1e-6,
		RopeTheta:             1000000,
		UseQKVBiases:          true,
		UseQKNorm:             true,
		LoopStart:             1,
		LoopEnd:               3,
		LoopPasses:            2,
		SlidingWindowSize:     6,
		GlobalLayerStride:     2,
		FinalLogitSoftcap:     25.0,
	}

	rank := 16
	f32Ad := buildSyntheticLoRAAdapter("needle-q4-src", cfg, rank, 1.0, 909)
	weightsMap := make(map[string][]float32)
	for l, lay := range f32Ad.Layers {
		weightsMap[fmt.Sprintf("layer.%d.q_proj.lora_A", l)] = lay.QProj.A
		weightsMap[fmt.Sprintf("layer.%d.q_proj.lora_B", l)] = lay.QProj.B
		weightsMap[fmt.Sprintf("layer.%d.k_proj.lora_A", l)] = lay.KProj.A
		weightsMap[fmt.Sprintf("layer.%d.k_proj.lora_B", l)] = lay.KProj.B
		weightsMap[fmt.Sprintf("layer.%d.v_proj.lora_A", l)] = lay.VProj.A
		weightsMap[fmt.Sprintf("layer.%d.v_proj.lora_B", l)] = lay.VProj.B
		weightsMap[fmt.Sprintf("layer.%d.o_proj.lora_A", l)] = lay.OProj.A
		weightsMap[fmt.Sprintf("layer.%d.o_proj.lora_B", l)] = lay.OProj.B
		weightsMap[fmt.Sprintf("layer.%d.gate_proj.lora_A", l)] = lay.GateProj.A
		weightsMap[fmt.Sprintf("layer.%d.gate_proj.lora_B", l)] = lay.GateProj.B
		weightsMap[fmt.Sprintf("layer.%d.up_proj.lora_A", l)] = lay.UpProj.A
		weightsMap[fmt.Sprintf("layer.%d.up_proj.lora_B", l)] = lay.UpProj.B
		weightsMap[fmt.Sprintf("layer.%d.down_proj.lora_A", l)] = lay.DownProj.A
		weightsMap[fmt.Sprintf("layer.%d.down_proj.lora_B", l)] = lay.DownProj.B
	}

	spec := NeedleSpec{
		ID:               "go-q4-lora-skill",
		Name:             "Go Q4 LoRA Skill",
		BaseGeometryHash: DecoderConfigGeometryHash(cfg),
		Rank:             rank,
		Alpha:            float32(rank) * 2.0,
	}
	pkgQ4, err := QuantizeNeedleFromF32(spec, weightsMap, WeightFormatQ4, 64)
	if err != nil {
		t.Fatalf("QuantizeNeedleFromF32(Q4): %v", err)
	}
	pkgQ8, err := QuantizeNeedleFromF32(spec, weightsMap, WeightFormatQ8, 64)
	if err != nil {
		t.Fatalf("QuantizeNeedleFromF32(Q8): %v", err)
	}
	pkgF32, err := QuantizeNeedleFromF32(spec, weightsMap, WeightFormatF32, 0)
	if err != nil {
		t.Fatalf("QuantizeNeedleFromF32(F32): %v", err)
	}

	dir := t.TempDir()
	q4Path := filepath.Join(dir, "skill.q4.needle")
	q8Path := filepath.Join(dir, "skill.q8.needle")
	f32Path := filepath.Join(dir, "skill.f32.needle")
	if err := SaveNeedleFile(q4Path, pkgQ4); err != nil {
		t.Fatalf("SaveNeedleFile(Q4): %v", err)
	}
	if err := SaveNeedleFile(q8Path, pkgQ8); err != nil {
		t.Fatalf("SaveNeedleFile(Q8): %v", err)
	}
	if err := SaveNeedleFile(f32Path, pkgF32); err != nil {
		t.Fatalf("SaveNeedleFile(F32): %v", err)
	}
	if float64(pkgQ4.FileBytes) > float64(pkgQ8.FileBytes)*0.60 {
		t.Fatalf("expected Q4 .needle (%d B) <= 0.60 * Q8 .needle (%d B)", pkgQ4.FileBytes, pkgQ8.FileBytes)
	}
	t.Logf(".needle FileBytes: F32=%d B | Q8=%d B | Q4=%d B (%.2fx smaller than Q8)",
		pkgF32.FileBytes, pkgQ8.FileBytes, pkgQ4.FileBytes, float64(pkgQ8.FileBytes)/float64(pkgQ4.FileBytes))

	loadedQ4, err := LoadNeedleFile(q4Path)
	if err != nil {
		t.Fatalf("LoadNeedleFile(Q4): %v", err)
	}
	loraQ4, err := loadedQ4.ToDecoderLoRA(cfg, 0.4)
	if err != nil {
		t.Fatalf("loadedQ4.ToDecoderLoRA: %v", err)
	}
	loraF32, err := pkgF32.ToDecoderLoRA(cfg, 0.4)
	if err != nil {
		t.Fatalf("pkgF32.ToDecoderLoRA: %v", err)
	}

	model := buildSyntheticDecoderModel(t, cfg, 202612, WeightFormatQ4)
	// Always verify CPU Q4 LoRA forward works under CGO_ENABLED=0 too.
	if err := model.SetLoRA([]DecoderLoRAAdapter{loraQ4}); err != nil {
		t.Fatalf("CPU SetLoRA(Q4): %v", err)
	}
	prompt := []int32{5, 19, 88, 142, 301, 12, 77, 250}
	decodeToks := []int32{31, 104, 211, 9, 400, 63}

	cpuCache, err := model.NewKVCache(KVCacheModeDense, 0, 64)
	if err != nil {
		t.Fatalf("cpu NewKVCache: %v", err)
	}
	defer cpuCache.Close()
	cpuPre, err := model.prefillCPU(prompt, cpuCache)
	if err != nil {
		t.Fatalf("cpu prefill(Q4 LoRA): %v", err)
	}
	cpuSteps := make([][]float32, len(decodeToks))
	for i, tok := range decodeToks {
		cpuSteps[i], err = model.forwardToken(tok, cpuCache, true)
		if err != nil {
			t.Fatalf("cpu decode[%d]: %v", i, err)
		}
	}

	if err := model.EnableCUDA(); err != nil {
		if isCUDAUnavailableErr(err) {
			t.Skipf("CUDA unavailable (CPU Q4 LoRA verified): %v", err)
		}
		t.Fatalf("EnableCUDA: %v", err)
	}
	defer model.Close()

	q4VRAM := model.LoRAVRAMBytes()
	if q4VRAM == 0 {
		t.Fatalf("expected non-zero LoRAVRAMBytes for Q4 LoRA")
	}

	if err := model.SetLoRA([]DecoderLoRAAdapter{loraF32}); err != nil {
		t.Fatalf("SetLoRA(F32): %v", err)
	}
	f32VRAM := model.LoRAVRAMBytes()
	if float64(q4VRAM) > float64(f32VRAM)*0.32 {
		t.Fatalf("expected Q4 LoRA VRAM (%d B) <= 0.32 * F32 LoRA VRAM (%d B)", q4VRAM, f32VRAM)
	}
	t.Logf("LoRAVRAMBytes: F32=%d B | Q4=%d B (%.2fx smaller)", f32VRAM, q4VRAM, float64(f32VRAM)/float64(q4VRAM))

	// Restore Q4 LoRA and verify CPU-vs-CUDA exact parity on prefill, decode, and greedy generation.
	if err := model.SetLoRA([]DecoderLoRAAdapter{loraQ4}); err != nil {
		t.Fatalf("CUDA SetLoRA(Q4): %v", err)
	}
	gpuCache, err := model.NewKVCache(KVCacheModeDense, 0, 64)
	if err != nil {
		t.Fatalf("gpu NewKVCache: %v", err)
	}
	defer gpuCache.Close()
	gpuPre, err := model.Prefill(prompt, gpuCache)
	if err != nil {
		t.Fatalf("gpu Prefill(Q4 LoRA): %v", err)
	}
	minCos := cosineSimF32(gpuPre, cpuPre)
	for i, tok := range decodeToks {
		gStep, err := model.DecodeStep(tok, gpuCache)
		if err != nil {
			t.Fatalf("gpu DecodeStep[%d]: %v", i, err)
		}
		if c := cosineSimF32(gStep, cpuSteps[i]); c < minCos {
			minCos = c
		}
	}
	if minCos <= 0.9999 {
		t.Fatalf("Q4 LoRA CPU-vs-CUDA min_cos = %.6f, want > 0.9999", minCos)
	}

	// Verify mixed Q4 + F32 multi-adapter composition on CPU vs CUDA.
	f32Aux := buildSyntheticLoRAAdapter("aux-f32", cfg, 4, 0.35, 404)
	if err := model.SetLoRA([]DecoderLoRAAdapter{loraQ4, f32Aux}); err != nil {
		t.Fatalf("SetLoRA(Q4+F32): %v", err)
	}
	hostOnly := false
	useGPU := true
	genCPU, err := model.Generate(prompt, GenerateOptions{
		MaxNewTokens: 8,
		Temperature:  0,
		StopTokenIDs: []int32{9999},
		UseCUDA:      &hostOnly,
	})
	if err != nil {
		t.Fatalf("Generate CPU(Q4+F32): %v", err)
	}
	genGPU, err := model.Generate(prompt, GenerateOptions{
		MaxNewTokens: 8,
		Temperature:  0,
		StopTokenIDs: []int32{9999},
		UseCUDA:      &useGPU,
	})
	if err != nil {
		t.Fatalf("Generate GPU(Q4+F32): %v", err)
	}
	for i := range genCPU.GeneratedTokens {
		if genCPU.GeneratedTokens[i] != genGPU.GeneratedTokens[i] {
			t.Fatalf("Q4+F32 greedy token mismatch at %d: cpu=%v gpu=%v", i, genCPU.GeneratedTokens, genGPU.GeneratedTokens)
		}
	}
	t.Logf("Q4 LoRA parity: min_cos=%.6f mixed_greedy=%v", minCos, genGPU.GeneratedTokens)
}

func TestDecoderTurboQuantCUDA(t *testing.T) {
	cases := []struct {
		name   string
		cfg    DecoderConfig
		tqBits int
		minCos float64
	}{
		{
			name: "standard_gqa_tq4",
			cfg: DecoderConfig{
				ModelType:             "qwen3",
				VocabSize:             512,
				HiddenSize:            256,
				IntermediateSize:      768,
				NumHiddenLayers:       3,
				NumAttentionHeads:     4,
				NumKeyValueHeads:      2,
				HeadDim:               64,
				MaxPositionEmbeddings: 256,
				RMSNormEps:            1e-6,
				RopeTheta:             1000000,
				UseQKVBiases:          true,
				UseQKNorm:             true,
			},
			tqBits: 4,
			minCos: 0.9999,
		},
		{
			name: "looped_swa_softcap_tq4",
			cfg: DecoderConfig{
				ModelType:             "qwen3",
				VocabSize:             512,
				HiddenSize:            256,
				IntermediateSize:      768,
				NumHiddenLayers:       4,
				NumAttentionHeads:     4,
				NumKeyValueHeads:      2,
				HeadDim:               64,
				MaxPositionEmbeddings: 256,
				RMSNormEps:            1e-6,
				RopeTheta:             1000000,
				UseQKNorm:             true,
				LoopStart:             1,
				LoopEnd:               3,
				LoopPasses:            3,
				SlidingWindowSize:     6,
				GlobalLayerStride:     3,
				FinalLogitSoftcap:     30.0,
			},
			tqBits: 4,
			minCos: 0.9999,
		},
		{
			name: "standard_gqa_tq8",
			cfg: DecoderConfig{
				ModelType:             "qwen3",
				VocabSize:             512,
				HiddenSize:            256,
				IntermediateSize:      768,
				NumHiddenLayers:       3,
				NumAttentionHeads:     4,
				NumKeyValueHeads:      2,
				HeadDim:               64,
				MaxPositionEmbeddings: 256,
				RMSNormEps:            1e-6,
				RopeTheta:             1000000,
				UseQKNorm:             true,
			},
			tqBits: 8,
			minCos: 0.9999,
		},
	}

	prompt := []int32{7, 42, 117, 255, 19, 301, 411, 88, 12, 64, 150, 203}
	decodeToks := []int32{5, 99, 201, 14, 333, 77, 180, 405, 61, 290}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			model := buildSyntheticDecoderModel(t, tc.cfg, 202607, WeightFormatQ4)
			if err := model.EnableCUDA(); err != nil {
				if isCUDAUnavailableErr(err) {
					t.Skipf("CUDA unavailable: %v", err)
				}
				t.Fatalf("EnableCUDA: %v", err)
			}
			defer model.Close()

			cpuCache, err := model.NewKVCache(KVCacheModeTurboQuant, tc.tqBits, 128)
			if err != nil {
				t.Fatalf("cpu NewKVCache(TQ%d): %v", tc.tqBits, err)
			}
			defer cpuCache.Close()

			cpuPre, err := model.prefillCPU(prompt, cpuCache)
			if err != nil {
				t.Fatalf("cpu prefill: %v", err)
			}
			cpuSteps := make([][]float32, len(decodeToks))
			for i, tok := range decodeToks {
				cpuSteps[i], err = model.forwardToken(tok, cpuCache, true)
				if err != nil {
					t.Fatalf("cpu decode[%d]: %v", i, err)
				}
			}

			gpuCache, err := model.NewKVCache(KVCacheModeTurboQuant, tc.tqBits, 128)
			if err != nil {
				t.Fatalf("gpu NewKVCache(TQ%d): %v", tc.tqBits, err)
			}
			defer gpuCache.Close()

			gpuPre, err := model.Prefill(prompt, gpuCache)
			if err != nil {
				t.Fatalf("gpu Prefill(TQ%d): %v", tc.tqBits, err)
			}
			if gpuCache.cudaKV == nil {
				t.Fatalf("expected gpuCache.cudaKV != nil (CUDA TurboQuant path must not fall back to CPU)")
			}

			denseGPUCache, err := model.NewKVCache(KVCacheModeDense, 0, 128)
			if err != nil {
				t.Fatalf("dense NewKVCache: %v", err)
			}
			defer denseGPUCache.Close()
			if _, err := model.Prefill(prompt[:2], denseGPUCache); err != nil {
				t.Fatalf("dense Prefill: %v", err)
			}

			minCos := cosineSimF32(gpuPre, cpuPre)
			for i, tok := range decodeToks {
				gStep, err := model.DecodeStep(tok, gpuCache)
				if err != nil {
					t.Fatalf("gpu DecodeStep[%d]: %v", i, err)
				}
				if c := cosineSimF32(gStep, cpuSteps[i]); c < minCos {
					minCos = c
				}
			}
			if minCos < tc.minCos {
				t.Fatalf("CUDA vs CPU TurboQuant(%d-bit) min_cos = %.6f, want >= %.4f", tc.tqBits, minCos, tc.minCos)
			}

			tqStorage := gpuCache.StorageBytes()
			denseStorage := denseGPUCache.StorageBytes()
			if tc.tqBits == 4 {
				storageRatio := float64(denseStorage) / float64(tqStorage)
				if storageRatio < 5.5 {
					t.Fatalf("expected GPU TQ4 storage compression >= 5.5x, got %.2fx (tq=%d B vs dense=%d B)",
						storageRatio, tqStorage, denseStorage)
				}
			}

			hostOnly := false
			useGPU := true
			genCPU, err := model.Generate(prompt, GenerateOptions{
				MaxNewTokens:   10,
				Temperature:    0,
				StopTokenIDs:   []int32{9999},
				KVCacheMode:    KVCacheModeTurboQuant,
				TurboQuantBits: tc.tqBits,
				UseCUDA:        &hostOnly,
			})
			if err != nil {
				t.Fatalf("Generate CPU TQ: %v", err)
			}
			genGPU, err := model.Generate(prompt, GenerateOptions{
				MaxNewTokens:   10,
				Temperature:    0,
				StopTokenIDs:   []int32{9999},
				KVCacheMode:    KVCacheModeTurboQuant,
				TurboQuantBits: tc.tqBits,
				UseCUDA:        &useGPU,
			})
			if err != nil {
				t.Fatalf("Generate GPU TQ: %v", err)
			}
			if tc.tqBits == 4 && genGPU.KVCompression < 5.0 {
				t.Fatalf("Generate GPU TQ4 KVCompression = %.2f, want >= 5.0", genGPU.KVCompression)
			}
			for i := range genCPU.GeneratedTokens {
				if genCPU.GeneratedTokens[i] != genGPU.GeneratedTokens[i] {
					t.Fatalf("TQ%d greedy token mismatch at %d: cpu=%v gpu=%v", tc.tqBits, i, genCPU.GeneratedTokens, genGPU.GeneratedTokens)
				}
			}

			t.Logf("%s: min_cos=%.6f gpu_storage=%dB vs dense=%dB (%.2fx) live_ratio=%.2fx greedy=%v",
				tc.name, minCos, tqStorage, denseStorage, float64(denseStorage)/float64(tqStorage), genGPU.KVCompression, genGPU.GeneratedTokens)
		})
	}
}
