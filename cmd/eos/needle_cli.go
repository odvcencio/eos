package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"m31labs.dev/eos/internal/moecheckpoint"
	eosruntime "m31labs.dev/eos/runtime"
)

func openOptionalCLIEmbedder(ctx context.Context, embedderRef, modelsDir string, hostOnly bool) (eosruntime.Embedder, error) {
	ref := strings.TrimSpace(embedderRef)
	if ref == "" {
		return nil, nil
	}
	resolved, err := eosruntime.ResolveModelPath(ref, modelsDir)
	if err != nil {
		return nil, err
	}
	opts := []eosruntime.OpenEmbedderOption{eosruntime.WithBatchSize(64)}
	if hostOnly {
		opts = append(opts, eosruntime.WithHostOnly())
	}
	return eosruntime.OpenEmbedder(ctx, resolved, opts...)
}

func resolveOptionalModelRef(ref, modelsDir string) (string, error) {
	trimmed := strings.TrimSpace(ref)
	if trimmed == "" {
		return "", nil
	}
	return eosruntime.ResolveModelPath(trimmed, modelsDir)
}

func runTrainNeedle(args []string) error {
	fs := flag.NewFlagSet("train-needle", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	var corpusPaths csvStringFlag
	var langList csvStringFlag
	var tagList csvStringFlag
	fs.Var(&corpusPaths, "corpus", "training corpus JSONL or text path (repeatable or comma-separated)")
	fs.Var(&langList, "lang", "target language(s) for needle spec (repeatable or comma-separated)")
	fs.Var(&tagList, "tags", "routing tag(s) for needle spec (repeatable or comma-separated)")

	baseModel := fs.String("base", "", "base sealed .mll causal LM path or alias")
	initHF := fs.String("init-hf", "", "optional Hugging Face base model directory")
	tokenizerPath := fs.String("tokenizer", "", "optional Hugging Face tokenizer.json override")
	modelsDir := fs.String("models-dir", "", "local models directory override")
	needleID := fs.String("id", "", "needle identifier (defaults to output filename stem)")
	needleName := fs.String("name", "", "human-readable needle name")
	desc := fs.String("desc", "", "needle task description")
	category := fs.String("category", "", "optional needle category")
	out := fs.String("out", "", "output .needle file path")
	outPEFT := fs.String("out-peft", "", "optional Hugging Face PEFT adapter output directory")
	peftDType := fs.String("peft-dtype", "bf16", "PEFT export dtype: bf16 or f32")
	quant := fs.String("quant", "q8", "needle tensor quantization format: q4, q8, or f32")
	groupSize := fs.Int("group-size", 64, "quantization group size for q8")
	rank := fs.Int("rank", 8, "LoRA rank")
	alpha := fs.Float64("alpha", 16, "LoRA alpha scaling factor")
	targets := fs.String("targets", "slim", "LoRA target preset: slim, attn, or all")
	steps := fs.Int("steps", 50, "optimizer steps")
	warmupSteps := fs.Int("warmup-steps", 0, "linear warmup steps (0 = 10% of steps)")
	batchSize := fs.Int("batch-size", 4, "micro-batch size")
	gradAccum := fs.Int("grad-accum", 1, "gradient accumulation micro-steps")
	seqLen := fs.Int("seq-len", 256, "packed sequence length")
	lr := fs.Float64("lr", 3e-4, "peak learning rate")
	minLR := fs.Float64("min-lr", 0, "minimum cosine decay learning rate")
	weightDecay := fs.Float64("weight-decay", 0.01, "AdamW weight decay")
	maxGradNorm := fs.Float64("max-grad-norm", 1.0, "gradient clip norm")
	bf16 := fs.Bool("bf16", false, "enable BF16 Tensor Core training")
	actCkpt := fs.Bool("act-ckpt", false, "enable per-layer activation checkpointing")
	cudaGraph := fs.Bool("cuda-graph", false, "enable CUDA Graph capture/replay when --grad-accum=1")
	maskPrompt := fs.Bool("mask-prompt", true, "mask prompt prefix tokens with target=-100")
	verifyAST := fs.Bool("verify-ast", true, "enable AST verification in needle verifier metadata")
	verifyCmd := fs.String("verify-cmd", "", "optional shell verification command for needle metadata")
	seed := fs.Int64("seed", 42, "RNG seed")
	jsonOut := fs.Bool("json", false, "write JSON training report")
	if err := fs.Parse(args); err != nil {
		return err
	}

	if len(corpusPaths) == 0 || strings.TrimSpace(*out) == "" || (strings.TrimSpace(*baseModel) == "" && strings.TrimSpace(*initHF) == "") {
		return fmt.Errorf("usage: eos train-needle --base <model.mll> --corpus <path> --out <needle.needle> [--id name] [--lang go] [--desc text] [--tags a,b] [--rank 8] [--alpha 16] [--targets slim|attn|all] [--steps 50] [--out-peft dir] [--verify-ast] [--json]")
	}

	resolvedBase, err := resolveOptionalModelRef(*baseModel, *modelsDir)
	if err != nil {
		return err
	}
	weightFmt, err := eosruntime.ParseWeightQuantFormat(*quant)
	if err != nil {
		return err
	}

	id := strings.TrimSpace(*needleID)
	if id == "" {
		id = strings.TrimSuffix(filepath.Base(*out), filepath.Ext(*out))
	}
	name := strings.TrimSpace(*needleName)
	if name == "" {
		name = id
	}

	rep, err := eosruntime.RunNeedleTraining(eosruntime.TrainNeedleConfig{
		BaseModelPath: resolvedBase,
		InitHFDir:     strings.TrimSpace(*initHF),
		CorpusPaths:   corpusPaths,
		TokenizerPath: strings.TrimSpace(*tokenizerPath),
		OutPath:       *out,
		OutPEFTDir:    strings.TrimSpace(*outPEFT),
		PEFTDType:     strings.TrimSpace(*peftDType),
		Spec: eosruntime.NeedleSpec{
			ID:          id,
			Name:        name,
			Description: strings.TrimSpace(*desc),
			Category:    strings.TrimSpace(*category),
			Languages:   langList,
			Tags:        tagList,
			Verifier: eosruntime.NeedleVerifierSpec{
				VerifyAST: *verifyAST,
				Command:   strings.TrimSpace(*verifyCmd),
			},
		},
		WeightFormat:            weightFmt,
		GroupSize:               *groupSize,
		Steps:                   *steps,
		WarmupSteps:             *warmupSteps,
		BatchSize:               *batchSize,
		GradAccumSteps:          *gradAccum,
		SeqLen:                  *seqLen,
		LearningRate:            float32(*lr),
		MinLearningRate:         float32(*minLR),
		WeightDecay:             float32(*weightDecay),
		MaxGradNorm:             float32(*maxGradNorm),
		Rank:                    *rank,
		Alpha:                   float32(*alpha),
		Targets:                 strings.TrimSpace(*targets),
		UseBF16:                 *bf16,
		ActivationCheckpointing: *actCkpt,
		UseCUDAGraph:            *cudaGraph,
		MaskPrompt:              *maskPrompt,
		Seed:                    *seed,
	})
	if err != nil {
		return err
	}

	if *jsonOut {
		return writeJSON(os.Stdout, rep)
	}
	fmt.Printf("trained needle %q -> %s (%d bytes, rank=%d, alpha=%g, params=%d, steps=%d, loss=%.4f->%.4f, elapsed=%.2fs)\n",
		rep.NeedleID, rep.OutPath, rep.FileBytes, rep.Rank, rep.Alpha, rep.LoRAParams, rep.Steps, rep.InitialLoss, rep.FinalLoss, rep.ElapsedSeconds)
	return nil
}

func runNeedleIndex(args []string) error {
	fs := flag.NewFlagSet("needle-index", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	var inputPaths csvStringFlag
	fs.Var(&inputPaths, "needle", "needle file or directory path (repeatable or comma-separated)")
	fs.Var(&inputPaths, "dir", "directory or needle file path (repeatable or comma-separated)")
	out := fs.String("out", "", "output .eosi needle index path")
	embedderRef := fs.String("embedder", "", "optional embedder alias or .mll path for dense routing vectors")
	embedFormat := fs.String("embed-format", "f32", "vector storage format: f32, q8, tq4, tq3, or tq_mrl")
	modelsDir := fs.String("models-dir", "", "local models directory override")
	hostOnly := fs.Bool("host-only", false, "force CPU host execution for embedder")
	jsonOut := fs.Bool("json", false, "write JSON summary")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() > 0 {
		inputPaths = append(inputPaths, fs.Args()...)
	}
	if len(inputPaths) == 0 || strings.TrimSpace(*out) == "" {
		return fmt.Errorf("usage: eos needle-index --dir <needles-dir> --out <index.eosi> [--embedder alias|path.mll] [--embed-format f32|q8|tq4|tq3|tq_mrl] [--host-only] [--json]")
	}

	parsedFmt, err := eosruntime.ParseNeedleEmbedFormat(*embedFormat)
	if err != nil {
		return err
	}

	ctx := context.Background()
	emb, err := openOptionalCLIEmbedder(ctx, *embedderRef, *modelsDir, *hostOnly)
	if err != nil {
		return err
	}
	if emb != nil {
		defer emb.Close()
	}

	effectiveFmt := parsedFmt
	if emb == nil {
		effectiveFmt = eosruntime.NeedleEmbedFormatF32
	}
	idx, err := eosruntime.BuildNeedleIndexWithFormat(ctx, inputPaths, emb, effectiveFmt)
	if err != nil {
		return err
	}
	if err := eosruntime.SaveNeedleIndexWithFormat(*out, idx, effectiveFmt); err != nil {
		return err
	}

	if *jsonOut {
		return writeJSON(os.Stdout, map[string]any{
			"status":              "ok",
			"index_path":          *out,
			"count":               len(idx.Entries),
			"embed_dim":           idx.EmbedDim,
			"embedding_format":    idx.EmbeddingFormat,
			"vector_memory_bytes": idx.VectorMemoryBytes(),
			"embedder_space_id":   idx.EmbedderSpaceID,
		})
	}
	fmt.Printf("indexed %d needles -> %s (embed_dim=%d format=%s vec_bytes=%d space=%s)\n",
		len(idx.Entries), *out, idx.EmbedDim, idx.EmbeddingFormat, idx.VectorMemoryBytes(), idx.EmbedderSpaceID)
	return nil
}

func runRouteNeedle(args []string) error {
	fs := flag.NewFlagSet("route-needle", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	indexPath := fs.String("index", "", "path to .eosi needle index")
	embedderRef := fs.String("embedder", "", "optional embedder alias or .mll path for dense query embedding")
	modelsDir := fs.String("models-dir", "", "local models directory override")
	task := fs.String("task", "", "task description to route")
	lang := fs.String("lang", "", "target language filter/boost")
	var astKinds csvStringFlag
	fs.Var(&astKinds, "ast-kinds", "optional AST node kinds (repeatable or comma-separated)")
	repoCtx := fs.String("repo-ctx", "", "optional compact repository context")
	topK := fs.Int("top-k", 5, "number of top needles to return")
	minScore := fs.Float64("min-score", 0, "minimum hybrid route score")
	temp := fs.Float64("temp", 0.1, "softmax composition temperature")
	hostOnly := fs.Bool("host-only", false, "force CPU host execution for embedder")
	jsonOut := fs.Bool("json", false, "write JSON routing results")
	if err := fs.Parse(args); err != nil {
		return err
	}
	taskText := strings.TrimSpace(*task)
	if taskText == "" && fs.NArg() > 0 {
		taskText = strings.TrimSpace(strings.Join(fs.Args(), " "))
	}
	if strings.TrimSpace(*indexPath) == "" || taskText == "" {
		return fmt.Errorf("usage: eos route-needle --index <index.eosi> --task <text> [--embedder alias|path.mll] [--lang go] [--top-k 5] [--min-score 0] [--json]")
	}

	idx, err := eosruntime.LoadNeedleIndex(*indexPath)
	if err != nil {
		return err
	}

	ctx := context.Background()
	emb, err := openOptionalCLIEmbedder(ctx, *embedderRef, *modelsDir, *hostOnly)
	if err != nil {
		return err
	}
	if emb != nil {
		defer emb.Close()
	}

	matches, err := idx.Route(ctx, emb, eosruntime.NeedleRouteQuery{
		Task:        taskText,
		Language:    strings.TrimSpace(*lang),
		ASTKinds:    astKinds,
		RepoCtx:     *repoCtx,
		TopK:        *topK,
		MinScore:    *minScore,
		Temperature: *temp,
	})
	if err != nil {
		return err
	}

	if *jsonOut {
		return writeJSON(os.Stdout, map[string]any{
			"count":   len(matches),
			"matches": matches,
		})
	}
	for i, m := range matches {
		fmt.Printf("[%d] id=%s score=%.4f weight=%.4f (dense=%.4f lex=%.4f lang=%.2f) path=%s\n",
			i+1, m.Entry.Spec.ID, m.Score, m.Weight, m.DenseScore, m.LexicalScore, m.LangBoost, m.Entry.Path)
	}
	return nil
}

func runDelegate(args []string) error {
	fs := flag.NewFlagSet("delegate", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	modelRef := fs.String("model", "", "sealed .mll causal LM path or alias")
	bundlePath := fs.String("bundle", "", "optional attested consumer bundle directory (resolves --model, --index, --embedder, and hardware defaults)")
	modelsDir := fs.String("models-dir", "", "local models directory override")
	indexPath := fs.String("index", "", "optional .eosi needle index path")
	embedderRef := fs.String("embedder", "", "optional embedder alias or .mll path for dense needle routing")
	task := fs.String("task", "", "surgical task description")
	lang := fs.String("lang", "", "target programming language")
	filePath := fs.String("file", "", "target file path for context and {file} substitution")
	repoRoot := fs.String("repo-root", "", "optional repository root for automatic <|repo_ctx|>")
	prefix := fs.String("prefix", "", "FIM prefix text")
	prefixFile := fs.String("prefix-file", "", "optional file path to read prefix from")
	target := fs.String("target", "", "optional target code snippet")
	targetFile := fs.String("target-file", "", "optional file path to read target from")
	suffix := fs.String("suffix", "", "FIM suffix text")
	suffixFile := fs.String("suffix-file", "", "optional file path to read suffix from")
	var needleIDs csvStringFlag
	fs.Var(&needleIDs, "needle", "explicit needle ID or .needle path (repeatable or comma-separated)")
	maxNeedles := fs.Int("max-needles", 2, "maximum routed needles to compose")
	minScore := fs.Float64("min-score", 0, "minimum route score")
	candidates := fs.Int("candidates", 4, "maximum candidates to decode and verify")
	maxTokens := fs.Int("max-tokens", 128, "maximum new tokens per candidate")
	astLookahead := fs.Int("ast-lookahead", 4, "speculative gotreesitter AST lookahead top-k")
	verifyCmd := fs.String("verify-cmd", "", "optional shell verification command (supports {file})")
	verifyWorkDir := fs.String("verify-workdir", "", "optional working directory for --verify-cmd")
	verifyTimeout := fs.Int("verify-timeout", 15, "shell verifier timeout in seconds")
	requireVerify := fs.Bool("require-verify", true, "escalate when verification checks fail")
	maxCacheNeedles := fs.Int("max-cache-needles", 64, "LRU cache capacity for loaded needles")
	hostOnly := fs.Bool("host-only", false, "force CPU host execution")
	jsonOut := fs.Bool("json", false, "write JSON DelegateResponse")
	if err := fs.Parse(args); err != nil {
		return err
	}

	if strings.TrimSpace(*bundlePath) != "" {
		lb, err := eosruntime.LoadConsumerBundle(*bundlePath)
		if err != nil {
			return fmt.Errorf("load --bundle: %w", err)
		}
		if strings.TrimSpace(*modelRef) == "" {
			*modelRef = lb.BaseModelPath
		}
		if strings.TrimSpace(*indexPath) == "" && lb.NeedleIndexPath != "" {
			*indexPath = lb.NeedleIndexPath
		}
		if strings.TrimSpace(*embedderRef) == "" && lb.EmbedderPath != "" {
			*embedderRef = lb.EmbedderPath
		}
		if !*hostOnly && lb.Manifest.Runtime.HostOnly {
			*hostOnly = true
		}
		if lb.Manifest.Runtime.MaxCachedNeedles > 0 && *maxCacheNeedles == 64 {
			*maxCacheNeedles = lb.Manifest.Runtime.MaxCachedNeedles
		}
	}
	if strings.TrimSpace(*modelRef) == "" {
		return fmt.Errorf("usage: eos delegate (--model <model.mll> | --bundle <dir>) [--index index.eosi] [--embedder alias|path.mll] --task <desc> [--lang go] [--prefix text | --prefix-file path] [--suffix text | --suffix-file path] [--candidates 4] [--ast-lookahead 4] [--verify-cmd cmd] [--json]")
	}

	prefixText := *prefix
	if *prefixFile != "" {
		raw, err := os.ReadFile(*prefixFile)
		if err != nil {
			return fmt.Errorf("read --prefix-file: %w", err)
		}
		prefixText = string(raw)
	}
	targetText := *target
	if *targetFile != "" {
		raw, err := os.ReadFile(*targetFile)
		if err != nil {
			return fmt.Errorf("read --target-file: %w", err)
		}
		targetText = string(raw)
	}
	suffixText := *suffix
	if *suffixFile != "" {
		raw, err := os.ReadFile(*suffixFile)
		if err != nil {
			return fmt.Errorf("read --suffix-file: %w", err)
		}
		suffixText = string(raw)
	}

	taskText := strings.TrimSpace(*task)
	if taskText == "" && fs.NArg() > 0 {
		taskText = strings.TrimSpace(strings.Join(fs.Args(), " "))
	}

	resolvedLM, err := eosruntime.ResolveModelPath(*modelRef, *modelsDir)
	if err != nil {
		return err
	}
	lmPkg, err := eosruntime.LoadPretrainedLMPackage(resolvedLM)
	if err != nil {
		return err
	}
	defer lmPkg.Model.Close()

	var idx *eosruntime.NeedleIndex
	if strings.TrimSpace(*indexPath) != "" {
		idx, err = eosruntime.LoadNeedleIndex(*indexPath)
		if err != nil {
			return err
		}
	}

	ctx := context.Background()
	emb, err := openOptionalCLIEmbedder(ctx, *embedderRef, *modelsDir, *hostOnly)
	if err != nil {
		return err
	}
	if emb != nil {
		defer emb.Close()
	}

	eng, err := eosruntime.NewDelegateEngine(eosruntime.DelegateEngineConfig{
		Model:           lmPkg.Model,
		Tokenizer:       lmPkg.Tokenizer,
		Registry:        idx,
		Embedder:        emb,
		BaseModelPath:   resolvedLM,
		MaxCacheNeedles: *maxCacheNeedles,
		UseCUDA:         !*hostOnly,
	})
	if err != nil {
		return err
	}
	defer eng.Close()

	reqVerify := *requireVerify
	resp, err := eng.Delegate(ctx, eosruntime.DelegateRequest{
		Task:             taskText,
		Language:         strings.TrimSpace(*lang),
		FilePath:         strings.TrimSpace(*filePath),
		RepoRoot:         strings.TrimSpace(*repoRoot),
		Prefix:           prefixText,
		Target:           targetText,
		Suffix:           suffixText,
		NeedleIDs:        needleIDs,
		MaxNeedles:       *maxNeedles,
		MinRouteScore:    *minScore,
		Candidates:       *candidates,
		MaxNewTokens:     *maxTokens,
		ASTLookaheadK:    *astLookahead,
		VerifyCommand:    strings.TrimSpace(*verifyCmd),
		VerifyWorkDir:    strings.TrimSpace(*verifyWorkDir),
		VerifyTimeoutSec: *verifyTimeout,
		RequireVerify:    &reqVerify,
	})
	if err != nil {
		return err
	}

	if *jsonOut {
		return writeJSON(os.Stdout, resp)
	}
	fmt.Printf("delegate status=%s candidate=%d/%d ast_valid=%t verifier_passed=%t latency=%.2fms",
		resp.Status, resp.CandidateIndex, resp.CandidatesTried, resp.ASTValid, resp.VerifierPassed, resp.LatencyMs)
	if resp.Reason != "" {
		fmt.Printf(" reason=%q", resp.Reason)
	}
	fmt.Println()
	if resp.Patch != "" {
		fmt.Print(resp.Patch)
		if !strings.HasSuffix(resp.Patch, "\n") {
			fmt.Println()
		}
	}
	return nil
}

func runFoundryMint(args []string) error {
	fs := flag.NewFlagSet("foundry-mint", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	baseModel := fs.String("base", "", "base sealed .mll causal LM path or alias")
	initHF := fs.String("init-hf", "", "optional Hugging Face base model directory")
	modelsDir := fs.String("models-dir", "", "local models directory override")
	blueprint := fs.String("blueprint", "", "path to FoundryBlueprint JSON file")
	outDir := fs.String("out", "", "output foundry directory")
	teacherEndpoint := fs.String("teacher-endpoint", "", "optional teacher OpenAI-compatible endpoint for distillation")
	teacherAPIKey := fs.String("teacher-api-key", "", "optional teacher API key")
	teacherModel := fs.String("teacher-model", "", "optional teacher model identifier")
	embedderRef := fs.String("embedder", "", "optional embedder alias or .mll path for indexing")
	quant := fs.String("quant", "q4", "needle tensor quantization format: q4, q8, or f32")
	groupSize := fs.Int("group-size", 64, "quantization group size for q4/q8")
	embedFormat := fs.String("embed-format", "tq_mrl", "needle index vector format: f32, q8, tq4, tq3, or tq_mrl")
	rank := fs.Int("rank", 8, "LoRA rank")
	alpha := fs.Float64("alpha", 16, "LoRA alpha")
	targets := fs.String("targets", "slim", "LoRA target preset: slim, attn, or all")
	steps := fs.Int("steps", 50, "training steps per needle")
	batchSize := fs.Int("batch-size", 4, "micro-batch size")
	seqLen := fs.Int("seq-len", 256, "sequence length")
	lr := fs.Float64("lr", 3e-4, "learning rate")
	bf16 := fs.Bool("bf16", false, "enable BF16 Tensor Core training")
	peftDType := fs.String("peft-dtype", "bf16", "PEFT export dtype: bf16 or f32")
	workers := fs.Int("workers", 4, "teacher distillation concurrency")
	jsonOut := fs.Bool("json", false, "write JSON FoundryMintReport")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if strings.TrimSpace(*blueprint) == "" || strings.TrimSpace(*outDir) == "" || (strings.TrimSpace(*baseModel) == "" && strings.TrimSpace(*initHF) == "") {
		return fmt.Errorf("usage: eos foundry-mint --base <model.mll> --blueprint <blueprint.json> --out <foundry-dir> [--teacher-endpoint url] [--teacher-model name] [--embedder alias|path.mll] [--quant q4|q8|f32] [--embed-format f32|q8|tq4|tq3|tq_mrl] [--rank 8] [--steps 50] [--json]")
	}

	weightFmt, err := eosruntime.ParseWeightQuantFormat(*quant)
	if err != nil {
		return err
	}
	embedFmt, err := eosruntime.ParseNeedleEmbedFormat(*embedFormat)
	if err != nil {
		return err
	}
	resolvedBase, err := resolveOptionalModelRef(*baseModel, *modelsDir)
	if err != nil {
		return err
	}
	resolvedEmbedder, err := resolveOptionalModelRef(*embedderRef, *modelsDir)
	if err != nil {
		return err
	}

	rep, err := eosruntime.RunNeedleFoundryMint(context.Background(), eosruntime.FoundryMintConfig{
		BaseModelPath:   resolvedBase,
		InitHFDir:       strings.TrimSpace(*initHF),
		BlueprintPath:   *blueprint,
		OutDir:          *outDir,
		TeacherEndpoint: strings.TrimSpace(*teacherEndpoint),
		TeacherAPIKey:   strings.TrimSpace(*teacherAPIKey),
		TeacherModel:    strings.TrimSpace(*teacherModel),
		EmbedderPath:    resolvedEmbedder,
		WeightFormat:    weightFmt,
		GroupSize:       *groupSize,
		EmbedFormat:     embedFmt,
		Rank:            *rank,
		Alpha:           float32(*alpha),
		Targets:         strings.TrimSpace(*targets),
		Steps:           *steps,
		BatchSize:       *batchSize,
		SeqLen:          *seqLen,
		LearningRate:    float32(*lr),
		UseBF16:         *bf16,
		PEFTDType:       strings.TrimSpace(*peftDType),
		Workers:         *workers,
	})
	if err != nil {
		return err
	}
	if *jsonOut {
		return writeJSON(os.Stdout, rep)
	}
	fmt.Printf("foundry-mint status=%s minted=%d/%d failed=%d index=%s readme=%s elapsed=%.2fs\n",
		rep.Status, rep.Minted, rep.TotalJobs, rep.Failed, rep.IndexPath, rep.ReadmePath, rep.ElapsedSeconds)
	return nil
}

func runExportNeedleHF(args []string) error {
	fs := flag.NewFlagSet("export-needle-hf", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	needlePath := fs.String("needle", "", "input .needle file path")
	outDir := fs.String("out", "", "output Hugging Face PEFT adapter directory")
	dtype := fs.String("dtype", "bf16", "export tensor dtype: bf16 or f32")
	jsonOut := fs.Bool("json", false, "write JSON PEFTExportReport")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if strings.TrimSpace(*needlePath) == "" || strings.TrimSpace(*outDir) == "" {
		return fmt.Errorf("usage: eos export-needle-hf --needle <in.needle> --out <peft-dir> [--dtype bf16|f32] [--json]")
	}

	pkg, err := eosruntime.LoadNeedleFile(*needlePath)
	if err != nil {
		return err
	}
	rep, err := eosruntime.ExportNeedleToPEFT(pkg, *outDir, *dtype)
	if err != nil {
		return err
	}
	if *jsonOut {
		return writeJSON(os.Stdout, rep)
	}
	fmt.Printf("exported needle %q -> %s (dtype=%s tensors=%d bytes=%d)\n",
		rep.NeedleID, rep.OutDir, rep.DType, rep.TensorCount, rep.AdapterBytes)
	return nil
}

func runMCP(args []string) error {
	fs := flag.NewFlagSet("mcp", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	modelRef := fs.String("model", "", "base sealed .mll causal LM path or alias")
	modelsDir := fs.String("models-dir", "", "local models directory override")
	indexPath := fs.String("index", "", "optional .eosi needle index path")
	embedderRef := fs.String("embedder", "", "optional embedder alias or .mll path for needle routing")
	needleOutDir := fs.String("needle-out-dir", ".eos-needles", "output directory for needles minted via eos_mint_needle")
	maxCacheNeedles := fs.Int("max-cache-needles", 64, "LRU cache capacity for loaded needles")
	hostOnly := fs.Bool("host-only", false, "force CPU host execution")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if strings.TrimSpace(*modelRef) == "" {
		return fmt.Errorf("usage: eos mcp --model <model.mll> [--index index.eosi] [--embedder alias|path.mll] [--needle-out-dir .eos-needles] [--host-only]")
	}

	resolvedLM, err := eosruntime.ResolveModelPath(*modelRef, *modelsDir)
	if err != nil {
		return err
	}
	lmPkg, err := eosruntime.LoadPretrainedLMPackage(resolvedLM)
	if err != nil {
		return err
	}
	defer lmPkg.Model.Close()

	var idx *eosruntime.NeedleIndex
	idxPath := strings.TrimSpace(*indexPath)
	if idxPath != "" {
		if _, statErr := os.Stat(idxPath); statErr == nil {
			idx, err = eosruntime.LoadNeedleIndex(idxPath)
			if err != nil {
				return err
			}
		} else if !os.IsNotExist(statErr) {
			return statErr
		} else {
			idx = &eosruntime.NeedleIndex{Version: 1}
			idx.RebuildLookup()
		}
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	emb, err := openOptionalCLIEmbedder(ctx, *embedderRef, *modelsDir, *hostOnly)
	if err != nil {
		return err
	}
	if emb != nil {
		defer emb.Close()
	}

	eng, err := eosruntime.NewDelegateEngine(eosruntime.DelegateEngineConfig{
		Model:           lmPkg.Model,
		Tokenizer:       lmPkg.Tokenizer,
		Registry:        idx,
		Embedder:        emb,
		BaseModelPath:   resolvedLM,
		MaxCacheNeedles: *maxCacheNeedles,
		UseCUDA:         !*hostOnly,
	})
	if err != nil {
		return err
	}
	defer eng.Close()

	srv := eosruntime.NewMCPServer(eosruntime.MCPServerConfig{
		Delegate:      eng,
		BaseModelPath: resolvedLM,
		NeedleOutDir:  *needleOutDir,
		IndexPath:     idxPath,
	})
	return srv.ServeStdio(ctx)
}

func runFoundryWatch(args []string) error {
	fs := flag.NewFlagSet("foundry-watch", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	foundryDir := fs.String("foundry-dir", ".eos-foundry", "foundry directory containing blueprints/ subdirectory")
	blueprintDir := fs.String("blueprints", "", "optional override directory for *.blueprint.json")
	outDir := fs.String("out", "", "output foundry directory (defaults to --foundry-dir)")
	indexOut := fs.String("index-out", "", "output needle.idx path (defaults to <out>/needle.idx)")
	baseModel := fs.String("base", "", "base sealed .mll causal LM path or alias")
	initHF := fs.String("init-hf", "", "optional Hugging Face base model directory")
	modelsDir := fs.String("models-dir", "", "local models directory override")
	embedderRef := fs.String("embedder", "", "optional embedder alias or .mll path for needle.idx")
	quant := fs.String("quant", "q4", "needle tensor quantization format: q4, q8, or f32")
	groupSize := fs.Int("group-size", 64, "quantization group size for q4/q8")
	embedFormat := fs.String("embed-format", "tq_mrl", "needle index vector format: f32, q8, tq4, tq3, or tq_mrl")
	rank := fs.Int("rank", 8, "LoRA rank")
	alpha := fs.Float64("alpha", 16, "LoRA alpha")
	targets := fs.String("targets", "slim", "LoRA target preset: slim, attn, or all")
	steps := fs.Int("steps", 50, "training steps per needle")
	batchSize := fs.Int("batch-size", 4, "micro-batch size")
	seqLen := fs.Int("seq-len", 256, "sequence length")
	lr := fs.Float64("lr", 3e-4, "learning rate")
	bf16 := fs.Bool("bf16", false, "enable BF16 Tensor Core training")
	peftDType := fs.String("peft-dtype", "bf16", "PEFT export dtype: bf16 or f32")
	canary := fs.Bool("canary", true, "prefix newly minted needle IDs with canary- for Arbiter rollout")
	interval := fs.Duration("poll-interval", 2*time.Second, "poll interval between blueprint scans")
	once := fs.Bool("once", false, "process pending blueprints once and exit")
	jsonOut := fs.Bool("json", false, "write JSON summary when --once is set")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if strings.TrimSpace(*baseModel) == "" && strings.TrimSpace(*initHF) == "" {
		return fmt.Errorf("usage: eos foundry-watch --base <model.mll> [--foundry-dir .eos-foundry] [--embedder alias|path.mll] [--quant q4] [--embed-format tq_mrl] [--canary] [--once]")
	}

	weightFmt, err := eosruntime.ParseWeightQuantFormat(*quant)
	if err != nil {
		return err
	}
	embedFmt, err := eosruntime.ParseNeedleEmbedFormat(*embedFormat)
	if err != nil {
		return err
	}
	resolvedBase, err := resolveOptionalModelRef(*baseModel, *modelsDir)
	if err != nil {
		return err
	}
	resolvedEmbedder, err := resolveOptionalModelRef(*embedderRef, *modelsDir)
	if err != nil {
		return err
	}

	watcher, err := eosruntime.NewFoundryWatcher(eosruntime.FoundryWatcherConfig{
		FoundryDir:    strings.TrimSpace(*foundryDir),
		BlueprintDir:  strings.TrimSpace(*blueprintDir),
		OutDir:        strings.TrimSpace(*outDir),
		IndexOutPath:  strings.TrimSpace(*indexOut),
		BaseModelPath: resolvedBase,
		InitHFDir:     strings.TrimSpace(*initHF),
		EmbedderPath:  resolvedEmbedder,
		WeightFormat:  weightFmt,
		GroupSize:     *groupSize,
		EmbedFormat:   embedFmt,
		Rank:          *rank,
		Alpha:         float32(*alpha),
		Targets:       strings.TrimSpace(*targets),
		Steps:         *steps,
		BatchSize:     *batchSize,
		SeqLen:        *seqLen,
		LearningRate:  float32(*lr),
		UseBF16:       *bf16,
		PEFTDType:     strings.TrimSpace(*peftDType),
		CanaryRollout: *canary,
		PollInterval:  *interval,
	})
	if err != nil {
		return err
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	if *once {
		reports, err := watcher.PollOnce(ctx)
		if err != nil {
			return err
		}
		if *jsonOut {
			return writeJSON(os.Stdout, map[string]any{
				"status":  "ok",
				"batches": len(reports),
				"reports": reports,
			})
		}
		fmt.Printf("foundry-watch processed %d blueprint batch(es)\n", len(reports))
		return nil
	}
	return watcher.Run(ctx)
}

func runPackRecurrentMoENeedle(args []string) error {
	fs := flag.NewFlagSet("pack-recurrent-moe-needle", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	var langList csvStringFlag
	var tagList csvStringFlag
	fs.Var(&langList, "lang", "target language(s) for needle routing (repeatable or comma-separated)")
	fs.Var(&tagList, "tags", "routing tag(s) for needle metadata (repeatable or comma-separated)")

	adapterDir := fs.String("adapter", "", "Hugging Face PEFT LoRA adapter directory (adapter_config.json + adapter_model.safetensors)")
	outPath := fs.String("out", "", "output .eosn v2 needle file path")
	recurrentMoECache := fs.String("recurrent-moe-cache", "", "optional prepared RecurrentMoE checkpoint cache to derive live geometry config")
	fs.Func("qwen4-cache", "prepared stock Qwen4 cache root", func(root string) error {
		cp, _ := legacyQwenCheckpoint("stock")
		*recurrentMoECache = legacyQwenDir(root, cp.Revision)
		return nil
	})
	recurrentMoEModel := fs.String("recurrent-moe-model", "", "optional checkpoint model owner/repo[@rev] for RecurrentMoE")
	recurrentMoERevision := fs.String("recurrent-moe-revision", "", "optional checkpoint revision for RecurrentMoE")
	needleID := fs.String("id", "", "needle identifier (defaults to output filename stem or adapter dir name)")
	needleName := fs.String("name", "", "human-readable needle name")
	desc := fs.String("desc", "", "needle task description")
	category := fs.String("category", "", "optional needle category")
	baseModel := fs.String("base-model", "", "optional base model identifier override")
	activationPolicy := fs.String("activation-policy", "alora", "Activated LoRA policy: alora or full")
	activationSuffix := fs.String("activation-suffix", "", "optional invocation suffix tokens fed after base prefix clone")
	verifyAST := fs.Bool("verify-ast", false, "enable AST verification in needle verifier metadata")
	verifyCmd := fs.String("verify-cmd", "", "optional shell verification command for needle metadata")
	jsonOut := fs.Bool("json", false, "write JSON packing report")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if strings.TrimSpace(*adapterDir) == "" || strings.TrimSpace(*outPath) == "" {
		return fmt.Errorf("usage: eos pack-recurrent-moe-needle --adapter <peft-dir> --out <name.eosn> [--recurrent-moe-cache dir] [--recurrent-moe-model owner/repo] [--recurrent-moe-revision rev] [--id name] [--lang go] [--tags a,b] [--desc text] [--activation-policy alora|full] [--activation-suffix text] [--verify-ast] [--verify-cmd cmd] [--json]")
	}
	policy := strings.ToLower(strings.TrimSpace(*activationPolicy))
	if policy != "alora" && policy != "full" {
		return fmt.Errorf("--activation-policy must be alora or full")
	}

	cfg := eosruntime.ReferenceRecurrentMoETextConfig()
	if strings.TrimSpace(*recurrentMoECache) != "" {
		src, err := moecheckpoint.OpenRecurrent(context.Background(), moecheckpoint.OpenOptions{Model: *recurrentMoEModel, Revision: *recurrentMoERevision, Dir: *recurrentMoECache})
		if err != nil {
			return fmt.Errorf("open RecurrentMoE cache for geometry: %w", err)
		}
		cfg = src.Config
	}

	id := strings.TrimSpace(*needleID)
	if id == "" {
		id = strings.TrimSuffix(filepath.Base(*outPath), filepath.Ext(*outPath))
	}
	name := strings.TrimSpace(*needleName)
	if name == "" {
		name = id
	}
	override := eosruntime.RecurrentMoENeedleV2Spec{
		NeedleSpec: eosruntime.NeedleSpec{
			ID:          id,
			Name:        name,
			Description: strings.TrimSpace(*desc),
			Category:    strings.TrimSpace(*category),
			BaseModel:   strings.TrimSpace(*baseModel),
			Languages:   langList,
			Tags:        tagList,
			Verifier: eosruntime.NeedleVerifierSpec{
				VerifyAST: *verifyAST,
				Command:   strings.TrimSpace(*verifyCmd),
			},
		},
		ActivationPolicy: policy,
		ActivationSuffix: *activationSuffix,
	}

	pkg, err := eosruntime.ImportRecurrentMoENeedleV2FromPEFT(*adapterDir, cfg, override)
	if err != nil {
		return err
	}
	if err := eosruntime.SaveRecurrentMoENeedleV2(*outPath, pkg); err != nil {
		return err
	}
	st, statErr := os.Stat(*outPath)
	fileBytes := int64(0)
	if statErr == nil {
		fileBytes = st.Size()
	}

	if *jsonOut {
		return writeJSON(os.Stdout, map[string]any{
			"status":            "ok",
			"id":                pkg.Spec.ID,
			"out":               *outPath,
			"file_bytes":        fileBytes,
			"projections":       len(pkg.Tensors),
			"rank":              pkg.Spec.Rank,
			"alpha":             pkg.Spec.Alpha,
			"targets":           pkg.Spec.Targets,
			"geometry_hash":     pkg.Spec.GeometryHash,
			"operator_abi":      pkg.Spec.OperatorABI,
			"activation_policy": pkg.Spec.ActivationPolicy,
			"payload_sha256":    pkg.PayloadSHA256,
		})
	}
	fmt.Printf("packed RecurrentMoE needle %q -> %s (%d bytes, projections=%d, rank=%d, alpha=%g, policy=%s, sha256=%s)\n",
		pkg.Spec.ID, *outPath, fileBytes, len(pkg.Tensors), pkg.Spec.Rank, pkg.Spec.Alpha, pkg.Spec.ActivationPolicy, pkg.PayloadSHA256[:16])
	return nil
}
