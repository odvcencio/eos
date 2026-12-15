package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"strings"

	eosruntime "m31labs.dev/eos/runtime"
)

func runTrainDecoderEmbedder(args []string) error {
	fs := flag.NewFlagSet("train-decoder-embedder", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	base := fs.String("base", "", "sealed Q4 decoder embedder .mll path (e.g. qwen3-embedding-8b-q4.mll)")
	trainPath := fs.String("train", "", "contrastive training pairs JSONL path")
	evalPath := fs.String("eval", "", "optional held-out contrastive evaluation JSONL path")
	outPath := fs.String("out", "", "output sealed .needle LoRA adapter path")
	outPEFTDir := fs.String("out-peft", "", "optional HF PEFT adapter export directory")
	needleID := fs.String("id", "", "optional needle adapter ID")
	initLoRA := fs.String("init-lora", "", "optional existing .needle LoRA adapter to initialize weights from")
	evalOnly := fs.Bool("eval-only", false, "evaluate base or --init-lora on --eval without training")
	instruction := fs.String("instruction", "", "optional retrieval instruction prefix (defaults to Qwen3 web search query instruction)")
	rank := fs.Int("rank", 16, "LoRA rank")
	alpha := fs.Float64("alpha", 32, "LoRA alpha scaling factor")
	targets := fs.String("targets", "all", "LoRA targets preset or CSV: slim, attn, all")
	loraFormatRaw := fs.String("lora-format", "f32", "output needle tensor format: f32 or q4")
	steps := fs.Int("steps", 60, "optimizer steps")
	evalEvery := fs.Int("eval-every", 0, "optional periodic held-out eval cadence (keeps best checkpoint by MRR@10)")
	logEvery := fs.Int("log-every", 5, "step logging interval")
	batchPairs := fs.Int("batch-pairs", 16, "effective contrastive pairs per step (GradCache)")
	microBatch := fs.Int("micro-batch", 4, "sequences per GPU forward/backward microbatch")
	maxHardNegs := fs.Int("max-hard-negs", 2, "maximum hard negatives included per query in batch pool")
	seqLen := fs.Int("seq-len", 128, "maximum token sequence length")
	temp := fs.Float64("temp", 0.05, "InfoNCE temperature")
	matryoshkaRaw := fs.String("matryoshka", "", "comma-separated Matryoshka dims (empty = auto multi-resolution up to hidden_size)")
	lr := fs.Float64("lr", 2e-4, "peak AdamW learning rate")
	warmup := fs.Int("warmup", 0, "linear warmup steps (0 = auto steps/10)")
	weightDecay := fs.Float64("weight-decay", 0.01, "AdamW weight decay")
	gradClip := fs.Float64("grad-clip", 1.0, "gradient clip norm")
	seed := fs.Int64("seed", 42, "deterministic PRNG seed")
	mineOut := fs.String("mine-hard-negs-out", "", "optional JSONL output path to mine neural hard negatives after training")
	mineK := fs.Int("mine-hard-negs-k", 4, "number of mined hard negatives per query")
	mineMargin := fs.Float64("mine-hard-negs-margin", 0.03, "minimum positive-minus-negative cosine margin for false-negative filtering")
	jsonOut := fs.Bool("json", false, "emit JSON report")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if strings.TrimSpace(*base) == "" || (*evalOnly && strings.TrimSpace(*evalPath) == "") || (!*evalOnly && (strings.TrimSpace(*trainPath) == "" || strings.TrimSpace(*outPath) == "")) {
		return fmt.Errorf("usage: eos train-decoder-embedder --base <model.mll> --train <pairs.jsonl> --out <adapter.needle> [--init-lora <prev.needle>] [--eval <eval.jsonl>] [--eval-every N] [--eval-only] [--mine-hard-negs-out <out.jsonl>] [--rank 16] [--alpha 32] [--targets all] [--steps 60] [--batch-pairs 16] [--micro-batch 4] [--seq-len 128] [--matryoshka 256,512,1024,2048,4096] [--lr 2e-4] [--lora-format f32|q4] [--json]")
	}
	setFlags := make(map[string]bool)
	fs.Visit(func(f *flag.Flag) { setFlags[f.Name] = true })
	effRank := *rank
	effAlpha := float32(*alpha)
	effTargets := *targets
	if strings.TrimSpace(*initLoRA) != "" {
		if !setFlags["rank"] {
			effRank = 0
		}
		if !setFlags["alpha"] {
			effAlpha = 0
		}
		if !setFlags["targets"] {
			effTargets = ""
		}
	}
	loraFmt, err := eosruntime.ParseWeightQuantFormat(*loraFormatRaw)
	if err != nil {
		return err
	}
	matDims, err := parseIntCSV(*matryoshkaRaw)
	if err != nil {
		return err
	}

	rep, err := eosruntime.RunDecoderEmbedderQLoRATraining(context.Background(), eosruntime.DecoderEmbedderQLoRAConfig{
		BaseModelPath:       *base,
		TrainPairsPath:      *trainPath,
		EvalPairsPath:       *evalPath,
		OutNeedlePath:       *outPath,
		OutPEFTDir:          *outPEFTDir,
		NeedleID:            *needleID,
		InitLoRAPath:        *initLoRA,
		EvalOnly:            *evalOnly,
		QueryInstruction:    *instruction,
		Rank:                effRank,
		Alpha:               effAlpha,
		Targets:             effTargets,
		LoRAFormat:          loraFmt,
		Steps:               *steps,
		EvalEvery:           *evalEvery,
		LogEvery:            *logEvery,
		BatchPairs:          *batchPairs,
		MicroBatchSeqs:      *microBatch,
		MaxHardNegs:         *maxHardNegs,
		SeqLen:              *seqLen,
		Temperature:         float32(*temp),
		MatryoshkaDims:      matDims,
		LearningRate:        float32(*lr),
		WarmupSteps:         *warmup,
		WeightDecay:         float32(*weightDecay),
		MaxGradNorm:         float32(*gradClip),
		Seed:                *seed,
		MineHardNegsOutPath: *mineOut,
		MineHardNegsK:       *mineK,
		MineHardNegsMargin:  *mineMargin,
	})
	if err != nil {
		return err
	}
	if *jsonOut {
		return writeJSON(os.Stdout, rep)
	}
	if rep.EvalOnly {
		snap := ""
		examples := 0
		if rep.AfterEval != nil {
			examples = rep.AfterEval.Examples
			if len(rep.AfterEval.ByDim) > 0 {
				last := rep.AfterEval.ByDim[len(rep.AfterEval.ByDim)-1]
				snap = fmt.Sprintf(" dim=%d R@1=%.4f MRR@10=%.4f margin=%.4f", last.Dim, last.RecallAt1, last.MRRAt10, last.CosineMargin)
			}
		}
		fmt.Printf("QLoRA eval-only: init=%q examples=%d elapsed=%.2fs%s\n", rep.InitLoRAPath, examples, rep.ElapsedSeconds, snap)
		return nil
	}
	fmt.Printf("QLoRA decoder embedder trained: out=%s (%d bytes) rank=%d targets=%s params=%d loss=%.4f->%.4f elapsed=%.2fs\n",
		rep.OutNeedlePath, rep.NeedleBytes, rep.Rank, rep.Targets, rep.LoRAParams, rep.InitialLoss, rep.FinalLoss, rep.ElapsedSeconds)
	return nil
}
