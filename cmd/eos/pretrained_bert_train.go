package main

import (
	"flag"
	"fmt"
	"os"
	"strings"

	"m31labs.dev/eos/runtime"
)

func runTrainPretrainedBERT(args []string) error {
	fs := flag.NewFlagSet("train-pretrained-bert", flag.ContinueOnError)
	sourceDir := fs.String("source", "", "HF BERT directory (config.json, model.safetensors, vocab.txt)")
	modelName := fs.String("model-name", "", "Model name / repo identifier (e.g. M31-Labs/eos-embed-omni-v2-base-6l)")
	teacherCache := fs.String("teacher-cache", "", "Teacher cache directory or JSONL shard path")
	outputDir := fs.String("output-dir", "", "Output directory for checkpoints, HF export, and sealed .mll packages")
	weightDTypes := fs.String("weight-dtypes", "q8", "Comma-separated .mll export weight dtypes (f32, q8, q4)")
	numLayers := fs.Int("num-layers", 0, "Optional layer truncation depth (0 = keep full config.json depth)")
	pooling := fs.String("pooling", "", "Pooling mode: cls or masked_mean (empty = auto from config)")
	maxLength := fs.Int("max-length", 512, "Maximum tokenized sequence length")
	maxRows := fs.Int("max-rows", 0, "Optional maximum teacher cache rows to load (0 = all)")
	epochs := fs.Int("epochs", 1, "Training epochs")
	steps := fs.Int("steps", 0, "Fixed total optimizer steps (0 = derive from epochs and batch size)")
	batchSize := fs.Int("batch-size", 16, "Query group batch size")
	loraRank := fs.Int("lora-r", 0, "LoRA rank on attention + output projections (0 = full fine-tuning)")
	loraAlpha := fs.Float64("lora-alpha", 16.0, "LoRA alpha scaling factor")
	anchorWeight := fs.Float64("anchor-weight", 0.0, "Teacher anchor preservation weight")
	dflashKernel := fs.Int("dflash-conv-kernel-size", 0, "DFlash2 grouped dynamic convolution kernel size (0 = disabled)")
	dflashGroupSize := fs.Int("dflash-conv-group-size", 32, "DFlash2 convolution group size")
	dflashCausal := fs.Bool("dflash-conv-causal", false, "Use causal DFlash2 convolution instead of bidirectional")
	dflashTapLayers := fs.String("dflash-tap-layers", "", "Comma-separated 0-based transformer layer indices for DFlash2 tap fusion")
	queryPrefix := fs.String("query-prefix", "", "Optional query prefix override")
	documentPrefix := fs.String("document-prefix", "", "Optional document/passage prefix override")
	lr := fs.Float64("lr", 5e-5, "Peak learning rate")
	weightDecay := fs.Float64("weight-decay", 0.01, "AdamW weight decay")
	warmupRatio := fs.Float64("warmup-ratio", 0.08, "Linear warmup step fraction")
	gradClip := fs.Float64("grad-clip", 1.0, "Global gradient L2 norm clip threshold")
	temperature := fs.Float64("temperature", 0.05, "InfoNCE temperature")
	marginWeight := fs.Float64("margin-weight", 0.35, "MarginMSE loss weight")
	klWeight := fs.Float64("kl-weight", 0.35, "KL divergence loss weight")
	isotropyWeight := fs.Float64("isotropy-weight", 0.05, "Batch isotropy regularization weight")
	tqBits := fs.Int("tq-bits", 4, "Default TurboQuant QAT bits per coordinate (0 = disable TQ-QAT)")
	tqBlockDims := fs.String("tq-block-dims", "", "Comma-separated Matryoshka/TurboQuant block dimensions")
	tqBandBits := fs.String("tq-band-bits", "", "Comma-separated TurboQuant QAT bit widths per block")
	tqFwhtRounds := fs.Int("tq-fwht-rounds", 2, "Block-FWHT randomized Walsh-Hadamard rounds")
	tqSeed := fs.Int64("tq-seed", 20260401, "TurboQuant rotation deterministic seed")
	qatStartFrac := fs.Float64("qat-start-fraction", 0.15, "Training fraction at which TurboQuant QAT activates")
	seed := fs.Int64("seed", 42, "Deterministic training PRNG seed")
	resume := fs.Bool("resume", false, "Resume from checkpoint in output-dir if present")
	saveEvery := fs.Int("save-every-steps", 500, "Checkpoint save interval in optimizer steps")
	hostOnly := fs.Bool("host-only", false, "Force pure Go CPU execution (bypass CUDA accelerator)")
	jsonOut := fs.Bool("json", false, "Emit machine-readable JSON report to stdout")
	reportJSON := fs.String("report-json", "", "Optional path to write JSON training report while streaming progress logs")

	if err := fs.Parse(args); err != nil {
		return err
	}

	var tapIDs []int
	if strings.TrimSpace(*dflashTapLayers) != "" {
		var err error
		tapIDs, err = eosruntime.ParseCSVInts(*dflashTapLayers)
		if err != nil {
			return fmt.Errorf("invalid --dflash-tap-layers: %w", err)
		}
	}
	var blockDims []int
	if strings.TrimSpace(*tqBlockDims) != "" {
		var err error
		blockDims, err = eosruntime.ParseCSVInts(*tqBlockDims)
		if err != nil {
			return fmt.Errorf("invalid --tq-block-dims: %w", err)
		}
	}
	var bandBits []int
	if strings.TrimSpace(*tqBandBits) != "" {
		var err error
		bandBits, err = eosruntime.ParseCSVInts(*tqBandBits)
		if err != nil {
			return fmt.Errorf("invalid --tq-band-bits: %w", err)
		}
	}
	var dtypes []string
	for _, part := range strings.Split(*weightDTypes, ",") {
		trimmed := strings.TrimSpace(part)
		if trimmed != "" {
			dtypes = append(dtypes, trimmed)
		}
	}

	cfg := eosruntime.PretrainedBERTTrainConfig{
		SourceDir:            *sourceDir,
		ModelName:            *modelName,
		TeacherCachePath:     *teacherCache,
		OutputDir:            *outputDir,
		WeightDTypes:         dtypes,
		NumLayers:            *numLayers,
		Pooling:              *pooling,
		MaxLength:            *maxLength,
		MaxRows:              *maxRows,
		Epochs:               *epochs,
		Steps:                *steps,
		BatchSize:            *batchSize,
		LoRARank:             *loraRank,
		LoRAAlpha:            *loraAlpha,
		AnchorWeight:         *anchorWeight,
		DFlashConvKernelSize: *dflashKernel,
		DFlashConvGroupSize:  *dflashGroupSize,
		DFlashConvCausal:     *dflashCausal,
		DFlashTapLayerIDs:    tapIDs,
		QueryPrefix:          *queryPrefix,
		DocumentPrefix:       *documentPrefix,
		LR:                   *lr,
		WeightDecay:          *weightDecay,
		WarmupRatio:          *warmupRatio,
		GradClip:             *gradClip,
		Temperature:          *temperature,
		MarginWeight:         *marginWeight,
		KLWeight:             *klWeight,
		IsotropyWeight:       *isotropyWeight,
		TQBits:               *tqBits,
		TQBlockDims:          blockDims,
		TQBandBits:           bandBits,
		TQFwhtRounds:         *tqFwhtRounds,
		TQSeed:               *tqSeed,
		QATStartFraction:     *qatStartFrac,
		Seed:                 *seed,
		Resume:               *resume,
		SaveEverySteps:       *saveEvery,
		HostOnly:             *hostOnly,
	}

	report, err := eosruntime.RunPretrainedBERTTraining(cfg)
	if err != nil {
		return err
	}
	if strings.TrimSpace(*reportJSON) != "" {
		if err := writeJSONFile(strings.TrimSpace(*reportJSON), report); err != nil {
			return err
		}
	}
	if *jsonOut {
		return writeJSON(os.Stdout, report)
	}
	fmt.Printf("Pretrained BERT training complete: model=%s backend=%s steps=%d initial_loss=%.4f final_loss=%.4f elapsed=%.2fs\n",
		report.ModelName, report.Backend, report.StepsCompleted, report.InitialLoss, report.FinalLoss, report.ElapsedSeconds)
	for dt, pkg := range report.SealedPackages {
		fmt.Printf("  sealed[%s]: %s\n", dt, pkg)
	}
	return nil
}
