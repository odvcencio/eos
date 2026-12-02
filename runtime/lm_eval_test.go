package eosruntime

import (
	"fmt"
	"math"
	"math/rand"
	"path/filepath"
	"testing"

	_ "m31labs.dev/eos/runtime/backends/cuda"
)

func TestEvalLM_PerplexityTurboQuantAndASTValidRate(t *testing.T) {
	tokJSON, tok, err := TrainByteBPETokenizer(ByteBPETrainConfig{
		Texts: []string{
			"package main\nfunc add(a, b int) int {\n\treturn a + b\n}\n",
			"<|repo_ctx|>// file: calc.go\n<|fim_prefix|>func add(a, b int) int {\n<|fim_suffix|>}\n<|fim_middle|>\treturn a + b\n",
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
		ModelType:             "eos_tlm",
		VocabSize:             vocabSize,
		HiddenSize:            32,
		IntermediateSize:      64,
		NumHiddenLayers:       2,
		NumAttentionHeads:     4,
		NumKeyValueHeads:      2,
		HeadDim:               8,
		MaxPositionEmbeddings: 128,
		RMSNormEps:            1e-6,
		RopeTheta:             1000000,
		TieWordEmbeddings:     true,
		EOSTokenID:            &eosID,
		LoopStart:             0,
		LoopEnd:               2,
		LoopPasses:            2,
		SlidingWindowSize:     16,
	}

	rng := rand.New(rand.NewSource(99))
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
		"tok_embed":    randF32(cfg.VocabSize*cfg.HiddenSize, 0.2),
		"final_norm_w": ones(cfg.HiddenSize),
	}
	for l := 0; l < cfg.NumHiddenLayers; l++ {
		p := fmt.Sprintf("layer.%d.", l)
		weights[p+"norm1_w"] = ones(cfg.HiddenSize)
		weights[p+"norm2_w"] = ones(cfg.HiddenSize)
		weights[p+"wq"] = randF32(qDim*cfg.HiddenSize, 0.1)
		weights[p+"wk"] = randF32(kvDim*cfg.HiddenSize, 0.1)
		weights[p+"wv"] = randF32(kvDim*cfg.HiddenSize, 0.1)
		weights[p+"wo"] = randF32(cfg.HiddenSize*qDim, 0.1)
		weights[p+"wgate_up"] = randF32(2*cfg.IntermediateSize*cfg.HiddenSize, 0.1)
		weights[p+"wdown"] = randF32(cfg.HiddenSize*cfg.IntermediateSize, 0.1)
	}

	mllPath := filepath.Join(t.TempDir(), "eval_model.mll")
	if _, err := ExportDecoderModelToMLL(ExportDecoderMLLOptions{
		OutPath:       mllPath,
		ModelName:     "eval-looped-test",
		Config:        cfg,
		Weights:       weights,
		TokenizerJSON: tokJSON,
		WeightFormat:  WeightFormatF32,
		GroupSize:     16,
	}); err != nil {
		t.Fatalf("ExportDecoderModelToMLL: %v", err)
	}

	samples := []EvalLMSample{
		{
			Language:  "go",
			RepoCtx:   "// file: calc.go",
			FIMPrefix: "package main\nfunc add(a, b int) int {\n",
			FIMSuffix: "\n}\n",
			FIMMiddle: "\treturn a + b",
		},
		{
			Text: "package main\nfunc sub(a, b int) int {\n\treturn a - b\n}\n",
		},
	}

	rep, err := EvalLM(EvalLMOptions{
		ModelPath:      mllPath,
		Samples:        samples,
		MaxSamples:     8,
		MaxGenTokens:   8,
		Language:       "go",
		ASTLookaheadK:  4,
		TurboQuantBits: 4,
		HostOnly:       true,
	})
	if err != nil {
		t.Fatalf("EvalLM: %v", err)
	}
	if rep.SamplesEvaluated != 2 || rep.TokensEvaluated == 0 {
		t.Fatalf("unexpected sample/token counts: %+v", rep)
	}
	if math.IsNaN(rep.Perplexity) || math.IsInf(rep.Perplexity, 0) || rep.Perplexity <= 0 {
		t.Fatalf("invalid Perplexity: %v", rep.Perplexity)
	}
	if rep.DenseVsTQCosine <= 0.90 {
		t.Fatalf("expected DenseVsTQCosine > 0.90, got %.4f", rep.DenseVsTQCosine)
	}
	if rep.CPUTokensPerSec <= 0 {
		t.Fatalf("expected CPUTokensPerSec > 0, got %.2f", rep.CPUTokensPerSec)
	}
	if rep.FIMEvaluated != 1 {
		t.Fatalf("expected FIMEvaluated=1, got %d", rep.FIMEvaluated)
	}
	if rep.ASTLookaheadK != 4 {
		t.Fatalf("expected ASTLookaheadK=4, got %d", rep.ASTLookaheadK)
	}

	// Verify auto-CUDA path when CUDA provider is active.
	repCUDA, err := EvalLM(EvalLMOptions{
		ModelPath:      mllPath,
		Samples:        samples,
		MaxSamples:     8,
		MaxGenTokens:   8,
		Language:       "go",
		ASTLookaheadK:  4,
		TurboQuantBits: 4,
		HostOnly:       false,
	})
	if err != nil {
		t.Fatalf("EvalLM auto-CUDA: %v", err)
	}
	if repCUDA.Backend == "cuda" && repCUDA.CUDATokensPerSec <= 0 {
		t.Fatalf("expected CUDATokensPerSec > 0 when Backend==cuda, got %+v", repCUDA)
	}
}
