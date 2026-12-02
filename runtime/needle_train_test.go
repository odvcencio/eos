package eosruntime

import (
	"context"
	"encoding/json"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"

	_ "m31labs.dev/eos/runtime/backends/cuda"
)

func buildSmallLoopedSWABaseMLL(t *testing.T, outPath string, format WeightQuantFormat) (DecoderConfig, *HFBPETokenizer) {
	t.Helper()
	tokJSON, tok, err := TrainByteBPETokenizer(ByteBPETrainConfig{
		Texts: []string{
			"package main\nfunc add(a, b int) int {\n\treturn a + b\n}\n",
			"func wrapErr(err error) error {\n\tif err != nil {\n\t\treturn fmt.Errorf(\"wrap: %w\", err)\n\t}\n\treturn nil\n}\n",
			"<|repo_ctx|>// file: lib.rs\n<|fim_prefix|>pub fn sum(xs: &[i32]) -> i32 {\n<|fim_suffix|>}\n<|fim_middle|>\txs.iter().sum()\n",
		},
		VocabSize:     320,
		MinFreq:       1,
		SpecialTokens: DefaultCodeSpecialTokens(),
		Workers:       1,
	})
	if err != nil {
		t.Fatalf("TrainByteBPETokenizer: %v", err)
	}
	eosID, _ := tok.EOSTokenID()
	vocabSize := tok.VocabSize()

	cfg := DecoderConfig{
		ModelType:             "eos_loop",
		VocabSize:             vocabSize,
		HiddenSize:            128,
		IntermediateSize:      256,
		NumHiddenLayers:       4,
		NumAttentionHeads:     4,
		NumKeyValueHeads:      2,
		HeadDim:               32,
		MaxPositionEmbeddings: 128,
		RMSNormEps:            1e-6,
		RopeTheta:             1000000.0,
		TieWordEmbeddings:     true,
		EOSTokenID:            &eosID,
		EOSTokenIDs:           []int32{eosID},
		LoopStart:             1,
		LoopEnd:               3,
		LoopPasses:            3,
		SlidingWindowSize:     8,
		GlobalLayerStride:     2,
	}

	model := buildSyntheticDecoderModel(t, cfg, 4242, WeightFormatF32)
	weights := make(map[string][]float32, 3+cfg.NumHiddenLayers*8)
	weights["tok_embed"] = append([]float32(nil), model.EmbedTokens.F32...)
	weights["final_norm_w"] = append([]float32(nil), model.Norm...)
	for l, lw := range model.Layers {
		p := "layer." + string(rune('0'+l)) + "."
		weights[p+"norm1_w"] = append([]float32(nil), lw.InputLayernorm...)
		weights[p+"norm2_w"] = append([]float32(nil), lw.PostAttentionLayernorm...)
		weights[p+"wq"] = append([]float32(nil), lw.QProj.F32...)
		weights[p+"wk"] = append([]float32(nil), lw.KProj.F32...)
		weights[p+"wv"] = append([]float32(nil), lw.VProj.F32...)
		weights[p+"wo"] = append([]float32(nil), lw.OProj.F32...)
		wGateUp := make([]float32, len(lw.GateProj.F32)+len(lw.UpProj.F32))
		copy(wGateUp, lw.GateProj.F32)
		copy(wGateUp[len(lw.GateProj.F32):], lw.UpProj.F32)
		weights[p+"wgate_up"] = wGateUp
		weights[p+"wdown"] = append([]float32(nil), lw.DownProj.F32...)
	}

	if _, err := ExportDecoderModelToMLL(ExportDecoderMLLOptions{
		OutPath:       outPath,
		ModelName:     "test-looped-swa-base",
		Config:        cfg,
		Weights:       weights,
		TokenizerJSON: tokJSON,
		WeightFormat:  format,
		GroupSize:     32,
	}); err != nil {
		t.Fatalf("ExportDecoderModelToMLL: %v", err)
	}
	return cfg, tok
}

func TestNeedleToDecoderLoRA_ValidationAndGeometryCheck(t *testing.T) {
	cfg := DecoderConfig{
		ModelType:             "eos_loop",
		VocabSize:             128,
		HiddenSize:            64,
		IntermediateSize:      128,
		NumHiddenLayers:       2,
		NumAttentionHeads:     4,
		NumKeyValueHeads:      2,
		HeadDim:               16,
		MaxPositionEmbeddings: 64,
		RMSNormEps:            1e-6,
		RopeTheta:             1e6,
		TieWordEmbeddings:     true,
		LoopStart:             0,
		LoopEnd:               2,
		LoopPasses:            2,
	}
	if err := cfg.NormalizeAndValidate(); err != nil {
		t.Fatalf("NormalizeAndValidate: %v", err)
	}

	rng := rand.New(rand.NewSource(7))
	fill := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(rng.NormFloat64()) * 0.05
		}
		return out
	}

	rank := 4
	weights := map[string][]float32{
		"layer.0.q_proj.lora_A":    fill(rank * cfg.HiddenSize),
		"layer.0.q_proj.lora_B":    fill((cfg.NumAttentionHeads * cfg.HeadDim) * rank),
		"layer.1.down_proj.lora_A": fill(rank * cfg.IntermediateSize),
		"layer.1.down_proj.lora_B": fill(cfg.HiddenSize * rank),
	}
	spec := NeedleSpec{
		ID:               "geom-test",
		Name:             "Geom Test",
		BaseGeometryHash: DecoderConfigGeometryHash(cfg),
		Rank:             rank,
		Alpha:            0, // QuantizeNeedleFromF32 sets to rank; test explicit 0 below as well
	}
	pkg, err := QuantizeNeedleFromF32(spec, weights, WeightFormatQ8, 64)
	if err != nil {
		t.Fatalf("QuantizeNeedleFromF32: %v", err)
	}
	pkg.Spec.Alpha = 0 // verify NeedleToDecoderLoRA defaults alpha=0 -> rank*2

	adapter, err := NeedleToDecoderLoRA(pkg, cfg, 0.5)
	if err != nil {
		t.Fatalf("NeedleToDecoderLoRA: %v", err)
	}
	if adapter.ID != "geom-test" || len(adapter.Layers) != cfg.NumHiddenLayers {
		t.Fatalf("unexpected adapter metadata: id=%q layers=%d", adapter.ID, len(adapter.Layers))
	}
	// alpha defaults to rank*2 = 8 -> Scale = 0.5 * (8 / 4) = 1.0
	if adapter.Scale != 1.0 {
		t.Fatalf("adapter.Scale = %v, want 1.0", adapter.Scale)
	}
	if adapter.Layers[0].QProj == nil || adapter.Layers[1].DownProj == nil {
		t.Fatalf("expected QProj on layer 0 and DownProj on layer 1")
	}

	badCfg := cfg
	badCfg.LoopPasses = 3
	if _, err := NeedleToDecoderLoRA(pkg, badCfg, 1.0); err == nil {
		t.Fatalf("expected geometry hash mismatch error")
	}
}

func TestRunNeedleTraining_CUDAAndHotSwapInference(t *testing.T) {
	dir := t.TempDir()
	baseMLL := filepath.Join(dir, "base_q4.mll")
	cfg, tok := buildSmallLoopedSWABaseMLL(t, baseMLL, WeightFormatQ4)

	needlePath := filepath.Join(dir, "go-wrap-err.needle")
	peftDir := filepath.Join(dir, "peft")

	rep, err := RunNeedleTraining(TrainNeedleConfig{
		BaseModelPath: baseMLL,
		CorpusSamples: []CorpusSample{
			{Text: "package main\nfunc wrapErr(err error) error {\n\tif err != nil {\n\t\treturn fmt.Errorf(\"wrap: %w\", err)\n\t}\n\treturn nil\n}\n"},
			{Text: "<|repo_ctx|>// file: err.go\n<|fim_prefix|>func check(err error) error {\n<|fim_suffix|>}\n<|fim_middle|>\treturn wrapErr(err)\n"},
		},
		OutPath:      needlePath,
		OutPEFTDir:   peftDir,
		PEFTDType:    "bf16",
		WeightFormat: WeightFormatQ8,
		GroupSize:    32,
		Spec: NeedleSpec{
			ID:          "go-wrap-err",
			Name:        "Go Error Wrapping",
			Description: "Wrap returned errors with %w context.",
			Languages:   []string{"go"},
			Tags:        []string{"errors", "fmt"},
		},
		Steps:        8,
		WarmupSteps:  1,
		BatchSize:    2,
		SeqLen:       32,
		LearningRate: 5e-3,
		Rank:         4,
		Alpha:        8,
		Targets:      "slim",
		Seed:         99,
	})
	if err != nil {
		if isCUDAUnavailableErr(err) {
			t.Skipf("CUDA unavailable: %v", err)
		}
		t.Fatalf("RunNeedleTraining: %v", err)
	}
	if rep.Status != "ok" || rep.NeedleID != "go-wrap-err" || rep.Rank != 4 || rep.Alpha != 8 {
		t.Fatalf("unexpected TrainNeedleReport: %+v", rep)
	}
	if rep.LoRAParams <= 0 || rep.FileBytes <= 0 || rep.TokensProcessed == 0 {
		t.Fatalf("expected positive training telemetry, got %+v", rep)
	}
	if rep.BaseGeometry != DecoderConfigGeometryHash(cfg) {
		t.Fatalf("BaseGeometry mismatch: got %s, want %s", rep.BaseGeometry, DecoderConfigGeometryHash(cfg))
	}
	if rep.PEFTReport == nil || rep.PEFTReport.Status != "ok" {
		t.Fatalf("expected valid PEFTReport, got %+v", rep.PEFTReport)
	}
	for _, f := range []string{"adapter_model.safetensors", "adapter_config.json", "needle_spec.json", "LICENSE", "README.md"} {
		if _, err := os.Stat(filepath.Join(peftDir, f)); err != nil {
			t.Fatalf("missing exported PEFT file %s: %v", f, err)
		}
	}

	needlePkg, err := LoadNeedleFile(needlePath)
	if err != nil {
		t.Fatalf("LoadNeedleFile: %v", err)
	}

	basePkg, err := LoadPretrainedLMPackage(baseMLL)
	if err != nil {
		t.Fatalf("LoadPretrainedLMPackage: %v", err)
	}
	defer basePkg.Model.Close()

	if err := basePkg.Model.EnableCUDA(); err != nil {
		if isCUDAUnavailableErr(err) {
			t.Skipf("CUDA decoder unavailable: %v", err)
		}
		t.Fatalf("EnableCUDA: %v", err)
	}

	prompt := tok.Encode("func wrapErr(err error) error {")
	if len(prompt) == 0 {
		prompt = []int32{1, 2, 3, 4}
	}

	baseCache, err := basePkg.Model.NewKVCache(KVCacheModeDense, 0, 64)
	if err != nil {
		t.Fatalf("NewKVCache(base): %v", err)
	}
	baseLogits, err := basePkg.Model.Prefill(prompt, baseCache)
	baseCache.Close()
	if err != nil {
		t.Fatalf("Prefill(base): %v", err)
	}

	adapter, err := NeedleToDecoderLoRA(needlePkg, basePkg.Config, 1.0)
	if err != nil {
		t.Fatalf("NeedleToDecoderLoRA: %v", err)
	}
	if err := basePkg.Model.SetLoRA([]DecoderLoRAAdapter{adapter}); err != nil {
		t.Fatalf("SetLoRA: %v", err)
	}
	if basePkg.Model.LoRAVRAMBytes() == 0 {
		t.Fatalf("expected LoRAVRAMBytes > 0 after SetLoRA")
	}

	cpuCache, err := basePkg.Model.NewKVCache(KVCacheModeDense, 0, 64)
	if err != nil {
		t.Fatalf("NewKVCache(cpu): %v", err)
	}
	cpuLogits, err := basePkg.Model.prefillCPU(prompt, cpuCache)
	cpuCache.Close()
	if err != nil {
		t.Fatalf("prefillCPU(lora): %v", err)
	}

	cudaCache, err := basePkg.Model.NewKVCache(KVCacheModeDense, 0, 64)
	if err != nil {
		t.Fatalf("NewKVCache(cuda): %v", err)
	}
	cudaLogits, err := basePkg.Model.Prefill(prompt, cudaCache)
	cudaCache.Close()
	if err != nil {
		t.Fatalf("Prefill(cuda lora): %v", err)
	}

	maxDiff := maxAbsDiffF32(baseLogits, cudaLogits)
	if maxDiff <= 1e-4 {
		t.Fatalf("expected LoRA logits to differ cleanly from base (> 1e-4), got maxDiff=%g", maxDiff)
	}
	minCos := cosineSimF32(cudaLogits, cpuLogits)
	if minCos <= 0.999 {
		t.Fatalf("expected CUDA Q4 vs CPU LoRA cosine > 0.999, got %.6f", minCos)
	}
	t.Logf("Needle hot-swap verified: loss %.4f->%.4f maxDiffFromBase=%g cudaVsCpuCos=%.6f",
		rep.InitialLoss, rep.FinalLoss, maxDiff, minCos)
}

func TestRunNeedleFoundryMint_LocalBlueprint(t *testing.T) {
	dir := t.TempDir()
	baseMLL := filepath.Join(dir, "base_q8.mll")
	buildSmallLoopedSWABaseMLL(t, baseMLL, WeightFormatQ8)

	ds1 := filepath.Join(dir, "ds_go.jsonl")
	ds2 := filepath.Join(dir, "ds_rust.jsonl")
	if err := os.WriteFile(ds1, []byte(strings.Join([]string{
		`{"text":"package errx\nfunc wrap(err error) error { return fmt.Errorf(\"x: %w\", err) }\n"}`,
		`{"text":"package errx\nfunc isEOF(err error) bool { return errors.Is(err, io.EOF) }\n"}`,
	}, "\n")+"\n"), 0o644); err != nil {
		t.Fatalf("write ds1: %v", err)
	}
	if err := os.WriteFile(ds2, []byte(strings.Join([]string{
		`{"text":"pub trait Summable { fn sum_all(&self) -> i32; }\n"}`,
		`{"text":"impl Summable for Vec<i32> { fn sum_all(&self) -> i32 { self.iter().sum() } }\n"}`,
	}, "\n")+"\n"), 0o644); err != nil {
		t.Fatalf("write ds2: %v", err)
	}

	blueprintPath := filepath.Join(dir, "blueprint.json")
	bp := FoundryBlueprint{
		Name:         "test-foundry-v1",
		TeacherModel: "mock-teacher",
		Jobs: []FoundryNeedleJob{
			{
				Spec: NeedleSpec{
					ID:          "go-errors-wrap",
					Name:        "Go Errors Wrap",
					Description: "Wrap and match sentinel errors in Go.",
					Category:    "errors",
					Languages:   []string{"go"},
					Tags:        []string{"errors", "wrap"},
				},
				DatasetPath: ds1,
				Steps:       4,
			},
			{
				Spec: NeedleSpec{
					ID:          "rust-trait-impl",
					Name:        "Rust Trait Impl",
					Description: "Implement idiomatic Rust traits for collections.",
					Category:    "traits",
					Languages:   []string{"rust"},
					Tags:        []string{"trait", "impl"},
				},
				DatasetPath: ds2,
				Steps:       4,
			},
		},
	}
	bpBytes, err := json.MarshalIndent(bp, "", "  ")
	if err != nil {
		t.Fatalf("marshal blueprint: %v", err)
	}
	if err := os.WriteFile(blueprintPath, bpBytes, 0o644); err != nil {
		t.Fatalf("write blueprint: %v", err)
	}

	outDir := filepath.Join(dir, "foundry_out")
	mintRep, err := RunNeedleFoundryMint(context.Background(), FoundryMintConfig{
		BaseModelPath: baseMLL,
		BlueprintPath: blueprintPath,
		OutDir:        outDir,
		Rank:          4,
		Alpha:         8,
		Targets:       "slim",
		Steps:         4,
		BatchSize:     2,
		SeqLen:        32,
		LearningRate:  3e-3,
		PEFTDType:     "bf16",
	})
	if err != nil {
		if isCUDAUnavailableErr(err) {
			t.Skipf("CUDA unavailable: %v", err)
		}
		t.Fatalf("RunNeedleFoundryMint: %v", err)
	}
	if mintRep.Status != "ok" || mintRep.TotalJobs != 2 || mintRep.Minted != 2 || mintRep.Failed != 0 {
		t.Fatalf("unexpected FoundryMintReport: %+v", mintRep)
	}
	if len(mintRep.Reports) != 2 {
		t.Fatalf("len(Reports) = %d, want 2", len(mintRep.Reports))
	}

	for _, id := range []string{"go-errors-wrap", "rust-trait-impl"} {
		needleFile := filepath.Join(outDir, "needles", id+".needle")
		pkg, err := LoadNeedleFile(needleFile)
		if err != nil {
			t.Fatalf("LoadNeedleFile(%s): %v", needleFile, err)
		}
		if pkg.Spec.ID != id {
			t.Fatalf("loaded needle spec ID = %q, want %q", pkg.Spec.ID, id)
		}
		peftCfg := filepath.Join(outDir, "peft", id, "adapter_config.json")
		if _, err := os.Stat(peftCfg); err != nil {
			t.Fatalf("missing PEFT adapter_config.json for %s: %v", id, err)
		}
		peftWeights := filepath.Join(outDir, "peft", id, "adapter_model.safetensors")
		if _, err := os.Stat(peftWeights); err != nil {
			t.Fatalf("missing PEFT adapter_model.safetensors for %s: %v", id, err)
		}
	}

	idx, err := LoadNeedleIndex(mintRep.IndexPath)
	if err != nil {
		t.Fatalf("LoadNeedleIndex(%s): %v", mintRep.IndexPath, err)
	}
	if len(idx.Entries) != 2 {
		t.Fatalf("indexed needle count = %d, want 2", len(idx.Entries))
	}

	readmeBytes, err := os.ReadFile(mintRep.ReadmePath)
	if err != nil {
		t.Fatalf("read README.md: %v", err)
	}
	readme := string(readmeBytes)
	if !strings.Contains(readme, "go-errors-wrap") || !strings.Contains(readme, "rust-trait-impl") {
		t.Fatalf("foundry README.md missing minted needle IDs:\n%s", readme)
	}
}

func TestNeedleFoundryMint_Q4AndTQMRL(t *testing.T) {
	dir := t.TempDir()
	baseMLL := filepath.Join(dir, "base-q4.mll")
	_, tok := buildSmallLoopedSWABaseMLL(t, baseMLL, WeightFormatQ4)

	ds := filepath.Join(dir, "go-wrap.jsonl")
	if err := os.WriteFile(ds, []byte(strings.Join([]string{
		`{"text":"func wrapA(err error) error { return fmt.Errorf(\"a: %w\", err) }\n"}`,
		`{"text":"func wrapB(err error) error { return fmt.Errorf(\"b: %w\", err) }\n"}`,
	}, "\n")+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	bpPath := filepath.Join(dir, "blueprint.json")
	bp := FoundryBlueprint{
		Name: "q4-tqmrl-pack",
		Jobs: []FoundryNeedleJob{
			{
				Spec: NeedleSpec{
					ID:          "go-wrap-q4",
					Name:        "Go Wrap Q4",
					Description: "Wrap sentinel errors with fmt.Errorf %w.",
					Category:    "errors",
					Languages:   []string{"go"},
					Tags:        []string{"errors", "wrap"},
				},
				DatasetPath: ds,
				Steps:       2,
			},
		},
	}
	bpBytes, _ := json.MarshalIndent(bp, "", "  ")
	if err := os.WriteFile(bpPath, bpBytes, 0o644); err != nil {
		t.Fatal(err)
	}

	_ = tok
	embPath := filepath.Join(dir, "static-emb.mll")
	se, _ := buildTestStaticEmbedderFixture(t, 64, 64, 64, "q8", true, true)
	if err := se.WriteFile(embPath); err != nil {
		t.Fatal(err)
	}

	outDir := filepath.Join(dir, "foundry_q4")
	rep, err := RunNeedleFoundryMint(context.Background(), FoundryMintConfig{
		BaseModelPath: baseMLL,
		BlueprintPath: bpPath,
		OutDir:        outDir,
		EmbedderPath:  embPath,
		WeightFormat:  WeightFormatQ4,
		GroupSize:     32,
		EmbedFormat:   NeedleEmbedFormatTQMRL,
		Rank:          4,
		Alpha:         8,
		Targets:       "slim",
		Steps:         2,
		BatchSize:     2,
		SeqLen:        32,
		LearningRate:  3e-3,
		PEFTDType:     "bf16",
	})
	if err != nil {
		if isCUDAUnavailableErr(err) {
			t.Skipf("CUDA unavailable: %v", err)
		}
		t.Fatalf("RunNeedleFoundryMint Q4+tq_mrl: %v", err)
	}
	if rep.WeightFormat != WeightFormatQ4 || rep.EmbedFormat != NeedleEmbedFormatTQMRL {
		t.Fatalf("unexpected formats: weight=%s embed=%s", rep.WeightFormat, rep.EmbedFormat)
	}
	pkg, err := LoadNeedleFile(filepath.Join(outDir, "needles", "go-wrap-q4.needle"))
	if err != nil {
		t.Fatalf("LoadNeedleFile q4: %v", err)
	}
	if len(pkg.Tensors) == 0 {
		t.Fatalf("loaded needle has no tensors")
	}
	for name, nt := range pkg.Tensors {
		if nt.Format != WeightFormatQ4 {
			t.Fatalf("tensor %s format=%q, want q4", name, nt.Format)
		}
	}
	idx, err := LoadNeedleIndex(rep.IndexPath)
	if err != nil {
		t.Fatalf("LoadNeedleIndex: %v", err)
	}
	if idx.EmbeddingFormat != NeedleEmbedFormatTQMRL {
		t.Fatalf("loaded index EmbeddingFormat=%q, want tq_mrl", idx.EmbeddingFormat)
	}
	emb, err := OpenEmbedder(context.Background(), embPath, WithHostOnly())
	if err != nil {
		t.Fatal(err)
	}
	defer emb.Close()
	matches, err := idx.Route(context.Background(), emb, NeedleRouteQuery{
		Task:     "Wrap sentinel errors in Go",
		Language: "go",
		TopK:     1,
	})
	if err != nil || len(matches) != 1 || matches[0].Entry.Spec.ID != "go-wrap-q4" {
		t.Fatalf("routed matches = %+v, err=%v", matches, err)
	}
}
