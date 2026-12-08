package eosruntime

import (
	"context"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestEstimateDecoderFootprintAndConsumerPlan(t *testing.T) {
	p538, err := ResolveBackbonePreset("needle-538m")
	if err != nil {
		t.Fatalf("ResolveBackbonePreset: %v", err)
	}
	fpQ4, err := EstimateDecoderFootprint(p538.Config, string(WeightFormatQ4), 64, 4096, KVCacheModeTurboQuant, 4)
	if err != nil {
		t.Fatalf("EstimateDecoderFootprint Q4: %v", err)
	}
	if fpQ4.PhysicalLayers != 20 || fpQ4.LogicalLayers != 44 {
		t.Fatalf("layers = %d/%d want 20/44", fpQ4.PhysicalLayers, fpQ4.LogicalLayers)
	}
	if fpQ4.DepthMultiplier <= 2.1 {
		t.Fatalf("expected looped depth multiplier > 2.1, got %.2f", fpQ4.DepthMultiplier)
	}
	if fpQ4.WeightCompressionX < 6.5 {
		t.Fatalf("expected Q4 weight compression >= 6.5x vs F32, got %.2fx", fpQ4.WeightCompressionX)
	}
	// Combined SWA (1024 on 3/4 of layers) + TQ4 (4-bit KV) must compress KV > 12x vs dense global F32 at 4K context.
	if fpQ4.KVCompressionX < 12.0 {
		t.Fatalf("expected SWA+TQ4 KV compression >= 12x at 4K ctx, got %.2fx (kv=%d dense=%d)",
			fpQ4.KVCompressionX, fpQ4.KVBytes, fpQ4.DenseGlobalF32KVBytes)
	}

	plan, err := PlanConsumerBundle(p538.Name, p538.Config, string(WeightFormatQ4), 64, 0, KVCacheModeTurboQuant, 4, "all", 0)
	if err != nil {
		t.Fatalf("PlanConsumerBundle: %v", err)
	}
	if len(plan.Rows) != 4 {
		t.Fatalf("expected 4 profile rows, got %d", len(plan.Rows))
	}
	byProfile := map[string]BundlePlanRow{}
	for _, r := range plan.Rows {
		byProfile[r.Profile] = r
	}
	if !byProfile["laptop-cpu-2gb"].Fits {
		t.Fatalf("expected needle-538m Q4 + TQ4 KV to fit laptop-cpu-2gb: working=%.1f MiB", byProfile["laptop-cpu-2gb"].WorkingMiB)
	}
	if !byProfile["gpu-8gb"].Fits {
		t.Fatalf("expected needle-538m Q4 + TQ4 KV to fit gpu-8gb: working=%.1f MiB", byProfile["gpu-8gb"].WorkingMiB)
	}
	if !byProfile["gpu-16gb-frontier"].Fits {
		t.Fatalf("expected needle-538m Q4 + TQ4 KV to fit gpu-16gb-frontier")
	}

	// Smaller needle-27m Q4 must fit even the 512 MiB edge-cpu-512mb envelope.
	p27, err := ResolveBackbonePreset("needle-27m")
	if err != nil {
		t.Fatalf("ResolveBackbonePreset needle-27m: %v", err)
	}
	plan27, err := PlanConsumerBundle(p27.Name, p27.Config, string(WeightFormatQ4), 64, 2048, KVCacheModeTurboQuant, 4, "edge-cpu-512mb", 0)
	if err != nil {
		t.Fatalf("PlanConsumerBundle 27m: %v", err)
	}
	if !plan27.Rows[0].Fits {
		t.Fatalf("expected needle-27m Q4 to fit edge-cpu-512mb, working=%.1f MiB", plan27.Rows[0].WorkingMiB)
	}
}

func TestConsumerBundlePackVerifyAndTamperDetection(t *testing.T) {
	tmp := t.TempDir()

	// 1. Export a tiny looped QK-Norm + Softcap Q4 base .mll.
	tokJSON, tok, err := TrainByteBPETokenizer(ByteBPETrainConfig{
		Texts: []string{
			"package main\nfunc add(a, b int) int { return a + b }\n",
			"func sub(a, b int) int { return a - b }\n",
		},
		VocabSize:     320,
		MinFreq:       1,
		SpecialTokens: DefaultCodeSpecialTokens(),
		Workers:       2,
	})
	if err != nil {
		t.Fatalf("TrainByteBPETokenizer: %v", err)
	}
	eosID, _ := tok.EOSTokenID()
	cfg := DecoderConfig{
		ModelType:             "eos_loop",
		VocabSize:             tok.VocabSize(),
		HiddenSize:            64,
		IntermediateSize:      128,
		NumHiddenLayers:       4,
		NumAttentionHeads:     4,
		NumKeyValueHeads:      2,
		HeadDim:               16,
		MaxPositionEmbeddings: 256,
		RMSNormEps:            1e-6,
		RopeTheta:             1e6,
		TieWordEmbeddings:     true,
		UseQKNorm:             true,
		LoopStart:             1,
		LoopEnd:               3,
		LoopPasses:            2,
		SlidingWindowSize:     32,
		GlobalLayerStride:     2,
		FinalLogitSoftcap:     30.0,
		EOSTokenID:            &eosID,
		EOSTokenIDs:           []int32{eosID},
	}

	rng := rand.New(rand.NewSource(77))
	randF32 := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(rng.NormFloat64() * 0.05)
		}
		return out
	}
	ones := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = 1.0
		}
		return out
	}

	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	embed := randF32(cfg.VocabSize * cfg.HiddenSize)
	weights := map[string][]float32{
		"tok_embed":    embed,
		"lm_head":      embed,
		"final_norm_w": ones(cfg.HiddenSize),
	}
	for l := 0; l < cfg.NumHiddenLayers; l++ {
		p := "layer." + string(rune('0'+l)) + "."
		weights[p+"norm1_w"] = ones(cfg.HiddenSize)
		weights[p+"norm2_w"] = ones(cfg.HiddenSize)
		weights[p+"q_norm"] = ones(cfg.HeadDim)
		weights[p+"k_norm"] = ones(cfg.HeadDim)
		weights[p+"wq"] = randF32(qDim * cfg.HiddenSize)
		weights[p+"wk"] = randF32(kvDim * cfg.HiddenSize)
		weights[p+"wv"] = randF32(kvDim * cfg.HiddenSize)
		weights[p+"wo"] = randF32(cfg.HiddenSize * qDim)
		weights[p+"wgate_up"] = randF32(2 * cfg.IntermediateSize * cfg.HiddenSize)
		weights[p+"wdown"] = randF32(cfg.HiddenSize * cfg.IntermediateSize)
	}

	baseMLL := filepath.Join(tmp, "mini-loop-q4.mll")
	if _, err := ExportDecoderModelToMLL(ExportDecoderMLLOptions{
		OutPath:       baseMLL,
		ModelName:     "mini-loop-q4",
		Config:        cfg,
		Weights:       weights,
		TokenizerJSON: tokJSON,
		WeightFormat:  WeightFormatQ4,
		GroupSize:     64,
	}); err != nil {
		t.Fatalf("ExportDecoderModelToMLL: %v", err)
	}

	// 2. Mint a geometry-matched Q4 .needle + .eosi router index.
	geomHash := DecoderConfigGeometryHash(cfg)
	needleWeights := map[string][]float32{
		"layer.0.q_proj.lora_A": randF32(4 * cfg.HiddenSize),
		"layer.0.q_proj.lora_B": randF32(qDim * 4),
	}
	npkg, err := QuantizeNeedleFromF32(NeedleSpec{
		ID:               "go-err-wrap",
		Name:             "Go Error Wrapping",
		Description:      "Wrap returned Go errors with fmt.Errorf %w",
		Languages:        []string{"go"},
		Tags:             []string{"go", "errors"},
		BaseGeometryHash: geomHash,
		Rank:             4,
		Alpha:            8,
	}, needleWeights, WeightFormatQ4, 64)
	if err != nil {
		t.Fatalf("QuantizeNeedleFromF32: %v", err)
	}
	needleDir := filepath.Join(tmp, "src-needles")
	if err := os.MkdirAll(needleDir, 0o755); err != nil {
		t.Fatalf("MkdirAll: %v", err)
	}
	needlePath := filepath.Join(needleDir, "go-err-wrap.needle")
	if err := SaveNeedleFile(needlePath, npkg); err != nil {
		t.Fatalf("SaveNeedleFile: %v", err)
	}
	idx, err := BuildNeedleIndex(context.Background(), []string{needlePath}, nil)
	if err != nil {
		t.Fatalf("BuildNeedleIndex: %v", err)
	}
	idxPath := filepath.Join(needleDir, "needle.idx")
	if err := SaveNeedleIndex(idxPath, idx); err != nil {
		t.Fatalf("SaveNeedleIndex: %v", err)
	}

	// 3. Pack into an edge-cpu-512mb consumer bundle and verify.
	bundleDir := filepath.Join(tmp, "edge-bundle")
	manifest, err := PackConsumerBundle(PackConsumerBundleOptions{
		ProfileName:     "edge-cpu-512mb",
		BaseModelPath:   baseMLL,
		NeedleIndexPath: idxPath,
		OutDir:          bundleDir,
	})
	if err != nil {
		t.Fatalf("PackConsumerBundle: %v", err)
	}
	if !manifest.Budget.Fits {
		t.Fatalf("expected mini-loop-q4 bundle to fit edge-cpu-512mb")
	}
	if manifest.NeedleCount != 1 {
		t.Fatalf("needle_count=%d want 1", manifest.NeedleCount)
	}
	if !manifest.BaseConfig.UseQKNorm || manifest.BaseConfig.FinalLogitSoftcap != 30.0 {
		t.Fatalf("manifest lost QK-Norm or Softcap: %+v", manifest.BaseConfig)
	}

	rep, err := VerifyConsumerBundle(bundleDir)
	if err != nil {
		t.Fatalf("VerifyConsumerBundle: %v", err)
	}
	if rep.Status != "ok" || rep.VerifiedFiles != 3 {
		t.Fatalf("unexpected verify report: %+v", rep)
	}

	// 4. Verify bundled needle index loads and resolves its relative .needle path cleanly.
	lb, err := LoadConsumerBundle(bundleDir)
	if err != nil {
		t.Fatalf("LoadConsumerBundle: %v", err)
	}
	bundledIdx, err := LoadNeedleIndex(lb.NeedleIndexPath)
	if err != nil {
		t.Fatalf("LoadNeedleIndex bundled: %v", err)
	}
	if len(bundledIdx.Entries) != 1 || filepath.IsAbs(bundledIdx.Entries[0].Path) {
		t.Fatalf("expected 1 relative-path bundled needle entry, got %+v", bundledIdx.Entries)
	}

	// 5. Verify fail-closed tamper detection when a bundled file is modified.
	if err := os.WriteFile(filepath.Join(bundleDir, "needles", "go-err-wrap.needle"), []byte("corrupted"), 0o644); err != nil {
		t.Fatalf("corrupt needle: %v", err)
	}
	if _, err := VerifyConsumerBundle(bundleDir); err == nil || !strings.Contains(err.Error(), "mismatch") {
		t.Fatalf("expected tamper verification error, got %v", err)
	}

	// 6. Verify fail-closed geometry mismatch rejection at pack time.
	badNeedle, err := QuantizeNeedleFromF32(NeedleSpec{
		ID:               "wrong-geom",
		BaseGeometryHash: "deadbeef00000000",
		Rank:             4,
		Alpha:            8,
	}, needleWeights, WeightFormatQ4, 64)
	if err != nil {
		t.Fatalf("QuantizeNeedleFromF32 bad: %v", err)
	}
	badDir := filepath.Join(tmp, "bad-needles")
	_ = os.MkdirAll(badDir, 0o755)
	badNeedlePath := filepath.Join(badDir, "wrong-geom.needle")
	_ = SaveNeedleFile(badNeedlePath, badNeedle)
	badIdx, _ := BuildNeedleIndex(context.Background(), []string{badNeedlePath}, nil)
	badIdxPath := filepath.Join(badDir, "needle.idx")
	_ = SaveNeedleIndex(badIdxPath, badIdx)
	if _, err := PackConsumerBundle(PackConsumerBundleOptions{
		ProfileName:     "edge-cpu-512mb",
		BaseModelPath:   baseMLL,
		NeedleIndexPath: badIdxPath,
		OutDir:          filepath.Join(tmp, "bad-bundle"),
	}); err == nil || !strings.Contains(err.Error(), "geometry hash") {
		t.Fatalf("expected geometry mismatch error on pack, got %v", err)
	}
}
