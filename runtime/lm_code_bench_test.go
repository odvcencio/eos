package eosruntime

import (
	"context"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
)

func TestRecurrentMoECodeBench(t *testing.T) {
	dec, tok := newFakeRecurrentMoEBatchTestModel(t, &fakeRecurrentMoEBatchBackend{maxBatch: 1})
	model := RecurrentMoEServerModel{Decoder: dec, Tokenizer: tok, Name: "max-test", ActiveBackend: "test_resident"}
	task := CodeBenchTask{ID: "fill", Language: "python", Prefix: "abc", Reference: "d"}
	opts := LoopedCodeBenchOptions{Tasks: []CodeBenchTask{task}, MaxGenTokens: 4}
	got, execRep, err := RunRecurrentMoECodeBench(context.Background(), model, opts)
	if err != nil {
		t.Fatal(err)
	}
	if got.ModelName != model.Name || got.Backend != model.ActiveBackend || len(got.Tasks) != 1 || got.ReferenceTokensEvaluated != 0 || got.ReferenceSkipped == "" || execRep != nil {
		t.Fatalf("unexpected recurrent report: %+v", got)
	}
	ref, err := dec.Generate(context.Background(), tok.Encode(task.Prefix), GenerateOptions{MaxNewTokens: 4, Tokenizer: tok}, nil)
	if err != nil || got.Tasks[0].BaselineGenerated != ref.GeneratedText || got.TokensPerSec <= 0 {
		t.Fatalf("generation difference: got %+v reference %+v error %v", got, ref, err)
	}
	opts.MaxSeqLen = 4
	if _, _, err := RunRecurrentMoECodeBench(context.Background(), model, opts); err == nil {
		t.Fatal("accepted empty prompt budget")
	}
	opts.MaxSeqLen = 32
	model.MaxContext = 4
	if _, _, err := RunRecurrentMoECodeBench(context.Background(), model, opts); err == nil {
		t.Fatal("ignored decoder context limit")
	}
	model.MaxContext = 32
	opts.UseSpeculative = true
	if _, _, err := RunRecurrentMoECodeBench(context.Background(), model, opts); err == nil {
		t.Fatal("accepted looped speculation on recurrent model")
	}
}

func TestMoECodeBenchPromptIsolation(t *testing.T) {
	var prompt string
	generate := func(_ context.Context, ids []int32, _ int) (loopedBenchGenResult, error) {
		prompt = string(ids)
		return loopedBenchGenResult{Text: "1"}, nil
	}
	task := CodeBenchTask{ID: "fill", Language: "python", Prefix: "x = ", Reference: "hidden", Suffix: "\n"}
	opts := LoopedCodeBenchOptions{Tasks: []CodeBenchTask{task}, MaxGenTokens: 1}
	if _, _, err := runMoECodeBench(context.Background(), nil, opts, "max", "cpu", generate, nil); err != nil {
		t.Fatal(err)
	}
	if prompt != task.Prefix {
		t.Fatalf("prompt %q includes content outside prefix", prompt)
	}
}

func buildSyntheticLoopedCodeModelWeights(t *testing.T, seed int64) ([]byte, *HFBPETokenizer, DecoderConfig, map[string][]float32) {
	t.Helper()
	tasks := DefaultCodeBenchTasks()
	trainTexts := make([]string, 0, len(tasks))
	for _, task := range tasks {
		trainTexts = append(trainTexts,
			fmt.Sprintf("<|repo_ctx|>%s\n<|fim_prefix|>%s<|fim_suffix|>%s<|fim_middle|>%s",
				task.RepoCtx, task.Prefix, task.Suffix, task.Reference))
	}

	tokJSON, tok, err := TrainByteBPETokenizer(ByteBPETrainConfig{
		Texts:         trainTexts,
		VocabSize:     384,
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
		ModelType:             "eos_tlm",
		VocabSize:             vocabSize,
		HiddenSize:            32,
		IntermediateSize:      64,
		NumHiddenLayers:       2,
		NumAttentionHeads:     4,
		NumKeyValueHeads:      2,
		HeadDim:               8,
		MaxPositionEmbeddings: 256,
		RMSNormEps:            1e-6,
		RopeTheta:             1000000,
		TieWordEmbeddings:     true,
		EOSTokenID:            &eosID,
		LoopStart:             0,
		LoopEnd:               2,
		LoopPasses:            2,
		SlidingWindowSize:     32,
	}

	rng := rand.New(rand.NewSource(seed))
	randF32 := func(n int, scale float64) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(rng.NormFloat64() * scale)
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
	weights := map[string][]float32{
		"tok_embed":    randF32(cfg.VocabSize*cfg.HiddenSize, 0.25),
		"final_norm_w": ones(cfg.HiddenSize),
	}
	for l := 0; l < cfg.NumHiddenLayers; l++ {
		p := fmt.Sprintf("layer.%d.", l)
		weights[p+"norm1_w"] = ones(cfg.HiddenSize)
		weights[p+"norm2_w"] = ones(cfg.HiddenSize)
		weights[p+"wq"] = randF32(qDim*cfg.HiddenSize, 0.12)
		weights[p+"wk"] = randF32(kvDim*cfg.HiddenSize, 0.12)
		weights[p+"wv"] = randF32(kvDim*cfg.HiddenSize, 0.12)
		weights[p+"wo"] = randF32(cfg.HiddenSize*qDim, 0.12)
		weights[p+"wgate_up"] = randF32(2*cfg.IntermediateSize*cfg.HiddenSize, 0.12)
		weights[p+"wdown"] = randF32(cfg.HiddenSize*cfg.IntermediateSize, 0.12)
	}
	return tokJSON, tok, cfg, weights
}

func TestCodeBench_DefaultTasksASTAndPatterns(t *testing.T) {
	tasks := DefaultCodeBenchTasks()
	if len(tasks) < 12 {
		t.Fatalf("expected >= 12 default tasks, got %d", len(tasks))
	}

	seenIDs := make(map[string]bool, len(tasks))
	langCounts := make(map[string]int)
	for _, task := range tasks {
		if task.ID == "" {
			t.Fatalf("task missing ID: %+v", task)
		}
		if seenIDs[task.ID] {
			t.Fatalf("duplicate task ID %q", task.ID)
		}
		seenIDs[task.ID] = true
		langCounts[task.Language]++

		if resolveTreeSitterLanguage(task.Language, "") == nil {
			t.Fatalf("task %s language %q not supported by gotreesitter", task.ID, task.Language)
		}
		astOK, err := verifyCodeBenchAST(task.Language, task.Prefix, task.Reference, task.Suffix)
		if err != nil {
			t.Fatalf("task %s verifyCodeBenchAST error: %v", task.ID, err)
		}
		if !astOK {
			t.Fatalf("task %s (%s) reference completion failed gotreesitter AST validation:\n%s%s%s",
				task.ID, task.Language, task.Prefix, task.Reference, task.Suffix)
		}
		if !matchesCodeBenchPatterns(task.Reference, task.RequiredSubstrings, task.ForbiddenSubstrings) {
			t.Fatalf("task %s reference completion failed its own required/forbidden pattern checks", task.ID)
		}
	}

	for _, lang := range []string{"go", "python", "typescript", "rust"} {
		if langCounts[lang] < 3 {
			t.Fatalf("expected >= 3 tasks for %s, got %d", lang, langCounts[lang])
		}
	}
}

func TestCodeBench_RunEndToEndSyntheticQ4AndBundle(t *testing.T) {
	tokJSON, _, cfg, weights := buildSyntheticLoopedCodeModelWeights(t, 123)
	tmpDir := t.TempDir()
	q4Path := filepath.Join(tmpDir, "looped_q4.mll")

	if _, err := ExportDecoderModelToMLL(ExportDecoderMLLOptions{
		OutPath:       q4Path,
		ModelName:     "bench-looped-q4",
		Config:        cfg,
		Weights:       weights,
		TokenizerJSON: tokJSON,
		WeightFormat:  WeightFormatQ4,
		GroupSize:     16,
	}); err != nil {
		t.Fatalf("ExportDecoderModelToMLL(Q4): %v", err)
	}

	// Select 2 tasks from each language via explicit slice to cover all 4 grammars quickly.
	allTasks := DefaultCodeBenchTasks()
	var subset []CodeBenchTask
	perLang := map[string]int{}
	for _, task := range allTasks {
		if perLang[task.Language] < 2 {
			subset = append(subset, task)
			perLang[task.Language]++
		}
	}

	rep, err := RunCodeBench(CodeBenchOptions{
		ModelPath:     q4Path,
		Tasks:         subset,
		MaxGenTokens:  8,
		ASTLookaheadK: 4,
		KVMode:        KVCacheModeTurboQuant,
		KVBits:        4,
		HostOnly:      true,
	})
	if err != nil {
		t.Fatalf("RunCodeBench(Q4): %v", err)
	}
	if rep.Status != "ok" {
		t.Fatalf("expected status ok, got %q", rep.Status)
	}
	if rep.TasksEvaluated != len(subset) {
		t.Fatalf("expected TasksEvaluated=%d, got %d", len(subset), rep.TasksEvaluated)
	}
	if rep.ReferenceTokensEvaluated <= 0 {
		t.Fatalf("expected ReferenceTokensEvaluated > 0, got %d", rep.ReferenceTokensEvaluated)
	}
	if math.IsNaN(rep.ReferenceMeanNLL) || rep.ReferenceMeanNLL <= 0 || math.IsNaN(rep.ReferencePerplexity) || rep.ReferencePerplexity <= 1.0 {
		t.Fatalf("invalid reference NLL/PPL: nll=%v ppl=%v", rep.ReferenceMeanNLL, rep.ReferencePerplexity)
	}
	if rep.TokensPerSec <= 0 {
		t.Fatalf("expected TokensPerSec > 0, got %v", rep.TokensPerSec)
	}
	if rep.KVCompressionRatio <= 1.0 {
		t.Fatalf("expected KVCompressionRatio > 1.0 for turboquant, got %v", rep.KVCompressionRatio)
	}
	if rep.ASTLookaheadK != 4 {
		t.Fatalf("expected ASTLookaheadK=4, got %d", rep.ASTLookaheadK)
	}
	for _, lang := range []string{"go", "python", "typescript", "rust"} {
		ls, ok := rep.ByLanguage[lang]
		if !ok || ls.TasksEvaluated != 2 {
			t.Fatalf("expected 2 evaluated tasks for %s in ByLanguage, got %+v", lang, rep.ByLanguage)
		}
	}

	// Verify consumer bundle loading path (--bundle <dir>) works end-to-end.
	bundleDir := filepath.Join(tmpDir, "bundle_q4")
	if _, err := PackConsumerBundle(PackConsumerBundleOptions{
		Name:          "bench-q4-bundle",
		ProfileName:   "laptop-cpu-2gb",
		BaseModelPath: q4Path,
		OutDir:        bundleDir,
		ContextLen:    256,
		KVMode:        KVCacheModeTurboQuant,
		KVBits:        4,
	}); err != nil {
		t.Fatalf("PackConsumerBundle: %v", err)
	}

	bundleRep, err := RunCodeBench(CodeBenchOptions{
		BundleDir:    bundleDir,
		Languages:    []string{"go", "rust"},
		MaxTasks:     2,
		MaxGenTokens: 6,
		HostOnly:     true,
	})
	if err != nil {
		t.Fatalf("RunCodeBench(BundleDir): %v", err)
	}
	if bundleRep.BundleName != "bench-q4-bundle" {
		t.Fatalf("expected BundleName=bench-q4-bundle, got %q", bundleRep.BundleName)
	}
	if bundleRep.KVMode != KVCacheModeTurboQuant || bundleRep.KVBits != 4 {
		t.Fatalf("expected inherited turboquant 4-bit KV from bundle, got mode=%s bits=%d", bundleRep.KVMode, bundleRep.KVBits)
	}
	if bundleRep.TasksEvaluated != 2 {
		t.Fatalf("expected TasksEvaluated=2, got %d", bundleRep.TasksEvaluated)
	}
}

func TestComparePrecisionDelta_F32VsQ8VsQ4AndFailClosedGate(t *testing.T) {
	tokJSON, _, cfg, weights := buildSyntheticLoopedCodeModelWeights(t, 321)
	tmpDir := t.TempDir()

	f32Path := filepath.Join(tmpDir, "ref_f32.mll")
	q8Path := filepath.Join(tmpDir, "cand_q8.mll")
	q4Path := filepath.Join(tmpDir, "cand_q4.mll")
	badQ4Path := filepath.Join(tmpDir, "bad_ptq_q4.mll")

	exportOne := func(path, name string, wf WeightQuantFormat, w map[string][]float32) {
		if _, err := ExportDecoderModelToMLL(ExportDecoderMLLOptions{
			OutPath:       path,
			ModelName:     name,
			Config:        cfg,
			Weights:       w,
			TokenizerJSON: tokJSON,
			WeightFormat:  wf,
			GroupSize:     16,
		}); err != nil {
			t.Fatalf("ExportDecoderModelToMLL(%s): %v", name, err)
		}
	}

	exportOne(f32Path, "ref-f32", WeightFormatF32, weights)
	exportOne(q8Path, "cand-q8", WeightFormatQ8, weights)
	exportOne(q4Path, "cand-q4", WeightFormatQ4, weights)

	// Build a severely corrupted PTQ candidate by injecting large quantization noise.
	noisy := make(map[string][]float32, len(weights))
	rng := rand.New(rand.NewSource(777))
	for k, v := range weights {
		cp := make([]float32, len(v))
		copy(cp, v)
		if k != "final_norm_w" {
			for i := range cp {
				cp[i] += float32(rng.NormFloat64() * 0.45)
			}
		}
		noisy[k] = cp
	}
	exportOne(badQ4Path, "bad-ptq-q4", WeightFormatQ4, noisy)

	// 1) F32 vs Q8 should achieve near-lossless fidelity and pass strict gate.
	q8Rep, err := ComparePrecisionDelta(f32Path, q8Path, PrecisionDeltaOptions{
		MaxTasks:           4,
		HostOnly:           true,
		MaxPPLRatio:        1.05,
		MinTop1Agreement:   0.85,
		MinMeanLogitCosine: 0.98,
	})
	if err != nil {
		t.Fatalf("ComparePrecisionDelta(F32 vs Q8): %v", err)
	}
	if !q8Rep.Passed || q8Rep.Status != "pass" {
		t.Fatalf("expected F32 vs Q8 to PASS precision delta gate, got %+v", q8Rep)
	}
	if q8Rep.MeanLogitCosine < 0.99 {
		t.Fatalf("expected F32 vs Q8 MeanLogitCosine >= 0.99, got %.4f", q8Rep.MeanLogitCosine)
	}
	if q8Rep.PositionsEvaluated == 0 {
		t.Fatalf("expected PositionsEvaluated > 0")
	}

	// 2) F32 vs Q4 should produce finite metrics with lower cosine than Q8 (quantization noise).
	q4Rep, err := ComparePrecisionDelta(f32Path, q4Path, PrecisionDeltaOptions{
		MaxTasks:           4,
		HostOnly:           true,
		MaxPPLRatio:        1.25,
		MinTop1Agreement:   0.30,
		MinMeanLogitCosine: 0.85,
	})
	if err != nil {
		t.Fatalf("ComparePrecisionDelta(F32 vs Q4): %v", err)
	}
	if math.IsNaN(q4Rep.MeanDeltaNLL) || math.IsNaN(q4Rep.PPLRatio) || math.IsNaN(q4Rep.MeanLogitCosine) {
		t.Fatalf("non-finite metrics in F32 vs Q4 report: %+v", q4Rep)
	}
	if q4Rep.MeanLogitCosine > q8Rep.MeanLogitCosine+1e-4 {
		t.Fatalf("expected Q8 logit cosine (%.5f) >= Q4 logit cosine (%.5f)", q8Rep.MeanLogitCosine, q4Rep.MeanLogitCosine)
	}

	// 3) F32 vs degraded PTQ Q4 must FAIL CLOSED against strict QAT gate.
	badRep, err := ComparePrecisionDelta(f32Path, badQ4Path, PrecisionDeltaOptions{
		MaxTasks:           4,
		HostOnly:           true,
		MaxPPLRatio:        1.03,
		MinTop1Agreement:   0.85,
		MinMeanLogitCosine: 0.95,
	})
	if err != nil {
		t.Fatalf("ComparePrecisionDelta(F32 vs bad Q4): %v", err)
	}
	if badRep.Passed || badRep.Status != "fail" || len(badRep.FailureReasons) == 0 {
		t.Fatalf("expected degraded PTQ Q4 to FAIL precision delta gate, got %+v", badRep)
	}
}

func TestLoopedBasePassAt1(t *testing.T) {
	cases := []struct {
		name string
		json string
	}{
		{name: "flat", json: `{"pass@1": 0.25}`},
		{name: "wrapped", json: `{"exec_report": {"pass@1": 0.25}}`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "base.json")
			if err := os.WriteFile(path, []byte(tc.json), 0o644); err != nil {
				t.Fatalf("write base report: %v", err)
			}
			got, ok, err := loopedBasePassAt1(LoopedCodeBenchOptions{BaseReportPath: path})
			if err != nil {
				t.Fatalf("loopedBasePassAt1: %v", err)
			}
			if !ok {
				t.Fatalf("expected ok=true")
			}
			if got != 0.25 {
				t.Fatalf("expected pass@1 0.25, got %v", got)
			}
		})
	}
}
