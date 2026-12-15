package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	eosruntime "m31labs.dev/eos/runtime"
)

type csvStringFlag []string

func (f *csvStringFlag) String() string {
	return strings.Join(*f, ",")
}

func (f *csvStringFlag) Set(val string) error {
	for _, part := range strings.Split(val, ",") {
		p := strings.TrimSpace(part)
		if p != "" {
			*f = append(*f, p)
		}
	}
	return nil
}

func parseIntCSV(raw string) ([]int, error) {
	if strings.TrimSpace(raw) == "" {
		return nil, nil
	}
	parts := strings.Split(raw, ",")
	out := make([]int, 0, len(parts))
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		v, err := strconv.Atoi(p)
		if err != nil {
			return nil, fmt.Errorf("invalid integer %q in %q: %w", p, raw, err)
		}
		out = append(out, v)
	}
	return out, nil
}

func runTrainByteBPE(args []string) error {
	fs := flag.NewFlagSet("train-byte-bpe", flag.ContinueOnError)
	fs.SetOutput(flag.CommandLine.Output())
	var corpusPaths csvStringFlag
	fs.Var(&corpusPaths, "corpus", "corpus file or JSONL path (repeatable or comma-separated)")
	out := fs.String("out", "", "output Hugging Face tokenizer.json path")
	vocabSize := fs.Int("vocab-size", 8192, "target BPE vocabulary size")
	minFreq := fs.Int("min-freq", 2, "minimum pair frequency for BPE merges")
	workers := fs.Int("workers", 0, "parallel worker count (0 = GOMAXPROCS)")
	jsonOut := fs.Bool("json", false, "write JSON summary")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if len(corpusPaths) == 0 || *out == "" {
		return fmt.Errorf("usage: eos train-byte-bpe --corpus <path> --out <tokenizer.json> [--vocab-size 8192] [--min-freq 2] [--workers N] [--json]")
	}

	tokJSON, tok, err := eosruntime.TrainByteBPETokenizer(eosruntime.ByteBPETrainConfig{
		CorpusPaths:   corpusPaths,
		VocabSize:     *vocabSize,
		MinFreq:       *minFreq,
		SpecialTokens: eosruntime.DefaultCodeSpecialTokens(),
		Workers:       *workers,
	})
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(*out), 0o755); err != nil {
		return err
	}
	if err := os.WriteFile(*out, tokJSON, 0o644); err != nil {
		return err
	}

	if *jsonOut {
		return writeJSON(os.Stdout, map[string]any{
			"status":         "ok",
			"output_path":    *out,
			"vocab_size":     tok.VocabSize(),
			"bytes":          len(tokJSON),
			"special_tokens": eosruntime.DefaultCodeSpecialTokens(),
		})
	}
	fmt.Printf("trained byte-BPE tokenizer -> %s (vocab_size=%d bytes=%d)\n", *out, tok.VocabSize(), len(tokJSON))
	return nil
}

func runTrainLM(args []string) error {
	fs := flag.NewFlagSet("train-lm", flag.ContinueOnError)
	device := fs.String("device", "cuda", "training backend: cuda, metal or vulkan")
	fs.SetOutput(flag.CommandLine.Output())
	var corpusPaths csvStringFlag
	fs.Var(&corpusPaths, "corpus", "training corpus JSONL or text path (repeatable or comma-separated)")
	tokenizerPath := fs.String("tokenizer", "", "optional pre-trained Hugging Face tokenizer.json path")
	initHF := fs.String("init-hf", "", "optional Hugging Face safetensors directory for warm-start initialization")
	out := fs.String("out", "", "output sealed .mll package path")
	quant := fs.String("quant", "q8", "2D weight quantization format for --out: f32, q8, or q4")
	groupSize := fs.Int("group-size", 64, "quantization group size")
	outQ4 := fs.String("out-q4", "", "optional extra q4 .mll output path")
	outHF := fs.String("out-hf", "", "optional Hugging Face directory output (config.json, model.safetensors, tokenizer.json, README.md)")
	presetName := fs.String("preset", "", "optional named Needle backbone preset: needle-27m, needle-88m, needle-214m, needle-396m, needle-538m")
	modelName := fs.String("model-name", "", "optional model name for package metadata")
	vocabSize := fs.Int("vocab-size", 8192, "vocabulary size if training byte-BPE tokenizer from corpus")
	steps := fs.Int("steps", 100, "optimizer steps")
	warmupSteps := fs.Int("warmup-steps", 0, "linear warmup steps (0 = 10% of steps)")
	batchSize := fs.Int("batch-size", 4, "micro-batch size")
	gradAccum := fs.Int("grad-accum", 1, "gradient accumulation micro-steps")
	seqLen := fs.Int("seq-len", 256, "packed sequence length")
	dim := fs.Int("dim", 256, "model hidden dimension")
	ffn := fs.Int("ffn", 0, "FFN intermediate dimension (0 = 4*dim)")
	layers := fs.Int("layers", 4, "physical transformer layers")
	qHeads := fs.Int("q-heads", 4, "number of query attention heads")
	kvHeads := fs.Int("kv-heads", 4, "number of key/value attention heads")
	loopStart := fs.Int("loop-start", 0, "Looped transformer core start layer index")
	loopEnd := fs.Int("loop-end", 0, "Looped transformer core end layer index (exclusive)")
	loopPasses := fs.Int("loop-passes", 1, "Looped transformer core passes (<= 1 disables looping)")
	swa := fs.Int("swa", 0, "sliding window attention size (0 = global attention)")
	globalStride := fs.Int("global-stride", 0, "every N-th logical layer uses full global attention when --swa > 0")
	softcap := fs.Float64("softcap", 0, "optional final logit softcap (> 0)")
	qkNorm := fs.Bool("qk-norm", false, "enable per-head QK-RMSNorm before RoPE (stabilizes deep/looped high-LR training)")
	qatQ4 := fs.Bool("qat-q4", false, "enable native group-wise Q4 STE weight fake-quantization during training")
	ropeScale := fs.Float64("rope-scale", 1.0, "RoPE position scaling factor for long-context extension (pos / rope_scale; 1.0 = standard)")
	qatGroupSize := fs.Int("qat-group-size", 64, "quantization group size for --qat-q4")
	docMask := fs.Bool("doc-mask", false, "isolate attention across EOS document boundaries inside packed sequences")
	lrSchedule := fs.String("lr-schedule", "cosine", "learning rate schedule: cosine or wsd (warmup-stable-decay)")
	wsdDecayFrac := fs.Float64("wsd-decay-frac", 0.15, "fraction of --total-steps spent decaying at end of WSD schedule (0 = plateau only)")
	var valCorpusPaths csvStringFlag
	fs.Var(&valCorpusPaths, "val-corpus", "optional held-out validation corpus JSONL or .etok shard path(s)")
	evalEvery := fs.Int("eval-every", 0, "optional periodic validation eval interval in steps")
	evalBatches := fs.Int("eval-batches", 8, "number of validation micro-batches per eval")
	lr := fs.Float64("lr", 3e-4, "peak learning rate")
	minLR := fs.Float64("min-lr", 0, "minimum decay learning rate (0 = 0.1*lr)")
	weightDecay := fs.Float64("weight-decay", 0.01, "AdamW weight decay")
	maxGradNorm := fs.Float64("max-grad-norm", 1.0, "gradient clip norm")
	bf16 := fs.Bool("bf16", false, "enable BF16 Tensor Core training")
	actCkpt := fs.Bool("act-ckpt", false, "enable per-layer activation checkpointing")
	cudaGraph := fs.Bool("cuda-graph", false, "enable CUDA Graph capture/replay (full step or micro-step accumulation)")
	tieEmbed := fs.Bool("tie-embeddings", true, "tie tok_embed and lm_head weights")
	maskPrompt := fs.Bool("mask-prompt", true, "mask FIM/edit prompt prefix tokens with target=-100")
	ckptOut := fs.String("ckpt-out", "", "optional resumable checkpoint output path")
	resume := fs.String("resume", "", "optional checkpoint path to resume from")
	resumeSchedule := fs.Bool("resume-schedule", false, "restore global step, dataset cursor, and cosine LR schedule from <resume>.state.json")
	totalSteps := fs.Int("total-steps", 0, "optional total LR schedule steps when resuming across sessions (0 = --steps)")
	ckptEvery := fs.Int("ckpt-every", 0, "optional periodic checkpoint save interval in steps")
	seed := fs.Int64("seed", 42, "RNG seed")
	jsonOut := fs.Bool("json", false, "write JSON training report")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if len(corpusPaths) == 0 || *out == "" {
		return fmt.Errorf("usage: eos train-lm --corpus <path> --out <model.mll> [--preset needle-27m|needle-88m|needle-214m|needle-396m|needle-538m] [--tokenizer path] [--init-hf hf-dir] [--quant q8|q4|f32] [--out-q4 path] [--out-hf hf-dir] [--steps 100] [--batch-size 4] [--grad-accum 1] [--seq-len 256] [--dim 256] [--layers 4] [--q-heads 4] [--kv-heads 4] [--loop-start 0 --loop-end 0 --loop-passes 1] [--swa 0 --global-stride 0] [--lr 3e-4] [--bf16] [--cuda-graph] [--ckpt-out path] [--resume path] [--json]")
	}

	if strings.TrimSpace(*presetName) != "" {
		preset, err := eosruntime.ResolveBackbonePreset(*presetName)
		if err != nil {
			return err
		}
		setFlags := make(map[string]bool)
		fs.Visit(func(f *flag.Flag) {
			setFlags[f.Name] = true
		})
		if !setFlags["vocab-size"] {
			*vocabSize = preset.VocabSize
		}
		if !setFlags["dim"] {
			*dim = preset.Config.HiddenSize
		}
		if !setFlags["ffn"] {
			*ffn = preset.Config.IntermediateSize
		}
		if !setFlags["layers"] {
			*layers = preset.Config.NumHiddenLayers
		}
		if !setFlags["q-heads"] {
			*qHeads = preset.Config.NumAttentionHeads
		}
		if !setFlags["kv-heads"] {
			*kvHeads = preset.Config.NumKeyValueHeads
		}
		if !setFlags["loop-start"] {
			*loopStart = preset.Config.LoopStart
		}
		if !setFlags["loop-end"] {
			*loopEnd = preset.Config.LoopEnd
		}
		if !setFlags["loop-passes"] {
			*loopPasses = preset.Config.LoopPasses
		}
		if !setFlags["swa"] {
			*swa = preset.Config.SlidingWindowSize
		}
		if !setFlags["global-stride"] {
			*globalStride = preset.Config.GlobalLayerStride
		}
		if !setFlags["softcap"] {
			*softcap = preset.Config.FinalLogitSoftcap
		}
		if !setFlags["tie-embeddings"] {
			*tieEmbed = preset.Config.TieWordEmbeddings
		}
		if !setFlags["model-name"] && *modelName == "" {
			*modelName = preset.Name
		}
	}

	weightFmt, err := eosruntime.ParseWeightQuantFormat(*quant)
	if err != nil {
		return err
	}

	qatBits := 0
	if *qatQ4 {
		qatBits = 4
	}
	rep, err := eosruntime.RunNativeLMTraining(eosruntime.NativeLMTrainConfig{
		Device:                  *device,
		CorpusPaths:             corpusPaths,
		TokenizerPath:           *tokenizerPath,
		InitHFDir:               *initHF,
		OutPath:                 *out,
		OutQ4Path:               *outQ4,
		OutHFDir:                *outHF,
		ModelName:               *modelName,
		WeightFormat:            weightFmt,
		GroupSize:               *groupSize,
		VocabSize:               *vocabSize,
		Steps:                   *steps,
		WarmupSteps:             *warmupSteps,
		BatchSize:               *batchSize,
		GradAccumSteps:          *gradAccum,
		SeqLen:                  *seqLen,
		ModelDim:                *dim,
		FFNDim:                  *ffn,
		NumLayers:               *layers,
		NumQHeads:               *qHeads,
		NumKVHeads:              *kvHeads,
		LoopStart:               *loopStart,
		LoopEnd:                 *loopEnd,
		LoopPasses:              *loopPasses,
		SlidingWindowSize:       *swa,
		GlobalLayerStride:       *globalStride,
		FinalLogitSoftcap:       *softcap,
		UseQKNorm:               *qkNorm,
		QATBits:                 qatBits,
		QATGroupSize:            *qatGroupSize,
		UseDocMask:              *docMask,
		RoPEScale:               *ropeScale,
		LRSchedule:              *lrSchedule,
		WSDDecayFrac:            *wsdDecayFrac,
		ValCorpusPaths:          valCorpusPaths,
		EvalEvery:               *evalEvery,
		EvalBatches:             *evalBatches,
		LearningRate:            float32(*lr),
		MinLearningRate:         float32(*minLR),
		WeightDecay:             float32(*weightDecay),
		MaxGradNorm:             float32(*maxGradNorm),
		UseBF16:                 *bf16,
		ActivationCheckpointing: *actCkpt,
		UseCUDAGraph:            *cudaGraph,
		TieEmbeddings:           *tieEmbed,
		MaskPrompt:              *maskPrompt,
		CheckpointOut:           *ckptOut,
		ResumePath:              *resume,
		ResumeSchedule:          *resumeSchedule,
		TotalSteps:              *totalSteps,
		CheckpointEvery:         *ckptEvery,
		Seed:                    *seed,
	})
	if err != nil {
		return err
	}
	if *jsonOut {
		return writeJSON(os.Stdout, rep)
	}
	fmt.Printf("trained TLM -> %s (steps=%d logical_layers=%d loss=%.4f->%.4f tokens=%d elapsed=%.2fs)\n",
		rep.OutputPath, rep.Steps, rep.LogicalLayers, rep.InitialLoss, rep.FinalLoss, rep.TokensProcessed, rep.ElapsedSeconds)
	return nil
}

func runTrainMLM(args []string) error {
	fs := flag.NewFlagSet("train-mlm", flag.ContinueOnError)
	fs.SetOutput(flag.CommandLine.Output())
	var corpusPaths csvStringFlag
	fs.Var(&corpusPaths, "corpus", "training corpus JSONL (including ast-mlm MaskSpans) or text path")
	tokenizerPath := fs.String("tokenizer", "", "optional pre-trained Hugging Face tokenizer.json path")
	outCkpt := fs.String("out-ckpt", "", "output checkpoint path (also writes .weights.json)")
	outWeights := fs.String("out-weights", "", "optional weights JSON bundle output path")
	outHFDir := fs.String("out-hf-dir", "", "optional HF config.json + tokenizer.json + model.safetensors output directory")
	vocabSize := fs.Int("vocab-size", 8192, "vocabulary size if training byte-BPE tokenizer from corpus")
	steps := fs.Int("steps", 100, "optimizer steps")
	warmupSteps := fs.Int("warmup-steps", 0, "linear warmup steps")
	maskProb := fs.Float64("mask-prob", 0.15, "fraction of tokens to mask per sequence")
	batchSize := fs.Int("batch-size", 4, "micro-batch size")
	gradAccum := fs.Int("grad-accum", 1, "gradient accumulation micro-steps")
	seqLen := fs.Int("seq-len", 256, "sequence length")
	dim := fs.Int("dim", 256, "model hidden dimension")
	ffn := fs.Int("ffn", 0, "FFN intermediate dimension (0 = 4*dim)")
	layers := fs.Int("layers", 4, "physical transformer layers")
	qHeads := fs.Int("q-heads", 4, "number of query attention heads")
	kvHeads := fs.Int("kv-heads", 4, "number of key/value attention heads")
	loopStart := fs.Int("loop-start", 0, "Looped core start layer index")
	loopEnd := fs.Int("loop-end", 0, "Looped core end layer index")
	loopPasses := fs.Int("loop-passes", 1, "Looped core passes")
	swa := fs.Int("swa", 0, "sliding window attention size")
	globalStride := fs.Int("global-stride", 0, "global attention stride")
	rmsNorm := fs.Bool("rms-norm", false, "use RMSNorm instead of LayerNorm")
	swiglu := fs.Bool("swiglu", false, "use SwiGLU instead of GELU FFN")
	lr := fs.Float64("lr", 3e-4, "peak learning rate")
	minLR := fs.Float64("min-lr", 0, "minimum cosine decay learning rate")
	weightDecay := fs.Float64("weight-decay", 0.01, "AdamW weight decay")
	maxGradNorm := fs.Float64("max-grad-norm", 1.0, "gradient clip norm")
	bf16 := fs.Bool("bf16", false, "enable BF16 Tensor Core training")
	actCkpt := fs.Bool("act-ckpt", false, "enable activation checkpointing")
	cudaGraph := fs.Bool("cuda-graph", false, "enable CUDA Graph capture/replay when --grad-accum=1")
	resume := fs.String("resume", "", "optional checkpoint path to resume from")
	seed := fs.Int64("seed", 42, "RNG seed")
	jsonOut := fs.Bool("json", false, "write JSON training report")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if len(corpusPaths) == 0 || (*outCkpt == "" && *outWeights == "" && *outHFDir == "") {
		return fmt.Errorf("usage: eos train-mlm --corpus <path> --out-ckpt <mlm.ckpt> [--tokenizer path] [--steps 100] [--mask-prob 0.15] [--dim 256] [--layers 4] [--q-heads 4] [--kv-heads 4] [--json]")
	}

	rep, err := eosruntime.RunNativeMLMTraining(eosruntime.NativeMLMTrainConfig{
		CorpusPaths:             corpusPaths,
		TokenizerPath:           *tokenizerPath,
		OutCheckpoint:           *outCkpt,
		OutWeightsPath:          *outWeights,
		OutHFDir:                *outHFDir,
		VocabSize:               *vocabSize,
		Steps:                   *steps,
		WarmupSteps:             *warmupSteps,
		BatchSize:               *batchSize,
		GradAccumSteps:          *gradAccum,
		SeqLen:                  *seqLen,
		ModelDim:                *dim,
		FFNDim:                  *ffn,
		NumLayers:               *layers,
		NumQHeads:               *qHeads,
		NumKVHeads:              *kvHeads,
		LoopStart:               *loopStart,
		LoopEnd:                 *loopEnd,
		LoopPasses:              *loopPasses,
		SlidingWindowSize:       *swa,
		GlobalLayerStride:       *globalStride,
		UseRMSNorm:              *rmsNorm,
		UseSwiGLU:               *swiglu,
		UseBF16:                 *bf16,
		ActivationCheckpointing: *actCkpt,
		UseCUDAGraph:            *cudaGraph,
		MaskProb:                *maskProb,
		LearningRate:            float32(*lr),
		MinLearningRate:         float32(*minLR),
		WeightDecay:             float32(*weightDecay),
		MaxGradNorm:             float32(*maxGradNorm),
		ResumePath:              *resume,
		Seed:                    *seed,
	})
	if err != nil {
		return err
	}
	if *jsonOut {
		return writeJSON(os.Stdout, rep)
	}
	fmt.Printf("trained MLM -> ckpt=%s weights=%s (steps=%d ast_samples=%d masked=%d loss=%.4f->%.4f elapsed=%.2fs)\n",
		rep.CheckpointPath, rep.WeightsPath, rep.Steps, rep.ASTSpanSamples, rep.MaskedTokens, rep.InitialLoss, rep.FinalLoss, rep.ElapsedSeconds)
	return nil
}

func runTrainEmbedFast(args []string) error {
	fs := flag.NewFlagSet("train-embed-fast", flag.ContinueOnError)
	fs.SetOutput(flag.CommandLine.Output())
	var pairPaths csvStringFlag
	fs.Var(&pairPaths, "pairs", "embed-pairs JSONL path (repeatable or comma-separated)")
	tokenizerPath := fs.String("tokenizer", "", "optional Hugging Face tokenizer.json path")
	initMLM := fs.String("init-mlm", "", "optional MLM checkpoint or weights JSON path for warm-start transfer")
	vocabSize := fs.Int("vocab-size", 8192, "vocabulary size if training byte-BPE tokenizer from pairs")
	steps := fs.Int("steps", 100, "contrastive training steps")
	batchSize := fs.Int("batch-size", 8, "pair batch size")
	seqLen := fs.Int("seq-len", 128, "max sequence length")
	dim := fs.Int("dim", 256, "model hidden dimension")
	ffn := fs.Int("ffn", 0, "FFN intermediate dimension (0 = 4*dim)")
	layers := fs.Int("layers", 4, "number of encoder layers")
	qHeads := fs.Int("q-heads", 4, "number of attention heads")
	kvHeads := fs.Int("kv-heads", 4, "number of key/value heads")
	rmsNorm := fs.Bool("rms-norm", false, "use RMSNorm instead of LayerNorm")
	swiglu := fs.Bool("swiglu", false, "use SwiGLU instead of GELU FFN")
	bf16 := fs.Bool("bf16", false, "enable BF16 Tensor Core training")
	actCkpt := fs.Bool("act-ckpt", false, "enable activation checkpointing")
	pooling := fs.String("pooling", "masked_mean", "pooling mode: masked_mean or cls")
	temp := fs.Float64("temp", 0.05, "InfoNCE temperature")
	matryoshkaRaw := fs.String("matryoshka", "", "comma-separated Matryoshka prefix dims (e.g. 64,128,256)")
	tqBits := fs.Int("tq-bits", 0, "optional TurboQuant STE noise bits (0 disabled, or 2..8)")
	lr := fs.Float64("lr", 5e-4, "learning rate")
	weightDecay := fs.Float64("weight-decay", 0.01, "AdamW weight decay")
	gradClip := fs.Float64("grad-clip", 1.0, "gradient clip norm")
	seed := fs.Int64("seed", 42, "RNG seed")
	out := fs.String("out", "", "output trained embedder weights bundle path")
	jsonOut := fs.Bool("json", false, "write JSON training report")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if len(pairPaths) == 0 {
		return fmt.Errorf("usage: eos train-embed-fast --pairs <pairs.jsonl> [--tokenizer path] [--init-mlm mlm.ckpt] [--steps 100] [--batch-size 8] [--seq-len 128] [--dim 256] [--layers 4] [--matryoshka 64,128,256] [--tq-bits 4] [--out embed.weights.json] [--json]")
	}
	matDims, err := parseIntCSV(*matryoshkaRaw)
	if err != nil {
		return err
	}

	rep, err := eosruntime.RunNativeEmbedFastTraining(eosruntime.NativeEmbedFastTrainConfig{
		PairPaths:               pairPaths,
		TokenizerPath:           *tokenizerPath,
		InitMLMPath:             *initMLM,
		OutPath:                 *out,
		VocabSize:               *vocabSize,
		Steps:                   *steps,
		BatchSize:               *batchSize,
		SeqLen:                  *seqLen,
		ModelDim:                *dim,
		FFNDim:                  *ffn,
		NumLayers:               *layers,
		NumHeads:                *qHeads,
		NumKVHeads:              *kvHeads,
		UseRMSNorm:              *rmsNorm,
		UseSwiGLU:               *swiglu,
		UseBF16:                 *bf16,
		ActivationCheckpointing: *actCkpt,
		Pooling:                 *pooling,
		Temperature:             float32(*temp),
		MatryoshkaDims:          matDims,
		TurboQuantNoiseBits:     *tqBits,
		LearningRate:            float32(*lr),
		WeightDecay:             float32(*weightDecay),
		GradClip:                float32(*gradClip),
		Seed:                    *seed,
	})
	if err != nil {
		return err
	}
	if *jsonOut {
		return writeJSON(os.Stdout, rep)
	}
	fmt.Printf("trained fast embedder (steps=%d transferred=%d loss=%.4f->%.4f pos_cos=%.4f neg_cos=%.4f sep=%.4f elapsed=%.2fs)\n",
		rep.Steps, rep.TransferredTensors, rep.InitialLoss, rep.FinalLoss, rep.MeanPosCosine, rep.MeanNegCosine, rep.CosineSeparation, rep.ElapsedSeconds)
	return nil
}

func runEvalLM(args []string) error {
	fs := flag.NewFlagSet("eval-lm", flag.ContinueOnError)
	fs.SetOutput(flag.CommandLine.Output())
	modelPath := fs.String("model", "", "sealed .mll causal LM package path")
	corpusPath := fs.String("corpus", "", "evaluation corpus JSONL or text path")
	maxSamples := fs.Int("max-samples", 32, "maximum samples to evaluate")
	maxSeqLen := fs.Int("max-seq-len", 0, "optional sequence length cap")
	maxTokens := fs.Int("max-tokens", 24, "max generated tokens for throughput and AST-FIM eval")
	lang := fs.String("lang", "go", "default tree-sitter language for AST-FIM evaluation")
	astLookahead := fs.Int("ast-lookahead", 0, "speculative gotreesitter AST lookahead top-k (<= 1 disabled)")
	tqBits := fs.Int("tq-bits", 4, "TurboQuant KV bits (4 or 8)")
	hostOnly := fs.Bool("host-only", false, "force CPU-only evaluation")
	jsonOut := fs.Bool("json", false, "write JSON evaluation report")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *modelPath == "" || *corpusPath == "" {
		return fmt.Errorf("usage: eos eval-lm --model <model.mll> --corpus <eval.jsonl> [--max-samples 32] [--lang go] [--ast-lookahead 0] [--host-only] [--json]")
	}

	rep, err := eosruntime.EvalLM(eosruntime.EvalLMOptions{
		ModelPath:      *modelPath,
		CorpusPath:     *corpusPath,
		MaxSamples:     *maxSamples,
		MaxSeqLen:      *maxSeqLen,
		MaxGenTokens:   *maxTokens,
		Language:       *lang,
		ASTLookaheadK:  *astLookahead,
		TurboQuantBits: *tqBits,
		HostOnly:       *hostOnly,
	})
	if err != nil {
		return err
	}
	if *jsonOut {
		data, err := json.MarshalIndent(rep, "", "  ")
		if err != nil {
			return err
		}
		data = append(data, '\n')
		_, err = os.Stdout.Write(data)
		return err
	}
	fmt.Printf("eval-lm model=%s backend=%s samples=%d tokens=%d ppl=%.3f tq%d_cos=%.4f tq_agree=%.3f cpu_tps=%.1f",
		rep.ModelName, rep.Backend, rep.SamplesEvaluated, rep.TokensEvaluated, rep.Perplexity,
		rep.TurboQuantBits, rep.DenseVsTQCosine, rep.DenseVsTQAgreement, rep.CPUTokensPerSec)
	if rep.CUDATokensPerSec > 0 {
		fmt.Printf(" cuda_tps=%.1f", rep.CUDATokensPerSec)
	}
	if rep.FIMEvaluated > 0 {
		fmt.Printf(" fim=%d ast_valid=%.3f", rep.FIMEvaluated, rep.ASTValidRateBaseline)
		if rep.ASTLookaheadK > 1 {
			fmt.Printf(" ast_lookahead_valid=%.3f", rep.ASTValidRateLookahead)
		}
	}
	fmt.Println()
	return nil
}

func runExportHF(args []string) error {
	fs := flag.NewFlagSet("export-hf", flag.ContinueOnError)
	fs.SetOutput(flag.CommandLine.Output())
	modelPath := fs.String("model", "", "input sealed XPLM .mll package path")
	outDir := fs.String("out", "", "output Hugging Face model directory")
	dtype := fs.String("dtype", "bf16", "export tensor dtype: bf16 or f32")
	repoName := fs.String("repo-name", "", "optional Hugging Face repo id (org/model) for README card")
	teacher := fs.String("teacher", "", "optional teacher/base model attribution for README card")
	license := fs.String("license", "apache-2.0", "model card license identifier")
	evalJSON := fs.String("eval-json", "", "optional eval-lm JSON report path to include in README.md")
	jsonOut := fs.Bool("json", false, "write JSON export report")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *modelPath == "" || *outDir == "" {
		return fmt.Errorf("usage: eos export-hf --model <in.mll> --out <hf-dir> [--dtype bf16|f32] [--repo-name org/model] [--teacher model] [--license apache-2.0] [--eval-json eval.json] [--json]")
	}

	rep, err := eosruntime.ExportMLLToHuggingFace(eosruntime.ExportHFOptions{
		ModelPath:      *modelPath,
		OutDir:         *outDir,
		DType:          *dtype,
		RepoName:       *repoName,
		TeacherModel:   *teacher,
		License:        *license,
		EvalReportPath: *evalJSON,
	})
	if err != nil {
		return err
	}
	if *jsonOut {
		return writeJSON(os.Stdout, rep)
	}
	fmt.Printf("exported HF snapshot -> %s (arch=%s model_type=%s dtype=%s tensors=%d custom=%t)\n",
		rep.OutDir, rep.Architecture, rep.ModelType, rep.DType, rep.TensorCount, rep.CustomModeling)
	return nil
}
