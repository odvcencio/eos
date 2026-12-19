package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"runtime"
	"sort"
	"strings"

	"m31labs.dev/eos/internal/moecheckpoint"
	eosruntime "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backend"
)

func runEvalCode(args []string) error {
	fs := flag.NewFlagSet("eval-code", flag.ContinueOnError)
	fs.SetOutput(flag.CommandLine.Output())
	modelPath := fs.String("model", "", "sealed .mll causal LM package path")
	bundleDir := fs.String("bundle", "", "attested consumer bundle directory or eos-bundle.json path")
	endpointURL := fs.String("endpoint", "", "OpenAI-compatible text generation endpoint URL")
	endpointModel := fs.String("endpoint-model", "", "model name for --endpoint")
	endpointAPI := fs.String("endpoint-api", "completions", "endpoint API mode: completions or chat")
	tokenizerPath := fs.String("tokenizer", "", "HF tokenizer.json path (required with --endpoint)")
	langRaw := fs.String("lang", "", "comma-separated languages to evaluate (e.g. go,python,typescript,rust)")
	maxTasks := fs.Int("max-tasks", 0, "maximum benchmark tasks to evaluate (0 = all matching tasks)")
	maxTokens := fs.Int("max-tokens", 32, "maximum new tokens generated per task")
	maxSeqLen := fs.Int("max-seq-len", 0, "optional sequence length cap")
	astLookahead := fs.Int("ast-lookahead", 4, "gotreesitter AST-guided lookahead top-k (1 disables guided pass)")
	kvModeRaw := fs.String("kv-mode", "", "KV cache mode: dense or turboquant (defaults to bundle runtime or dense)")
	kvBits := fs.Int("kv-bits", 4, "TurboQuant KV cache bit width (4 or 8)")
	compareRef := fs.String("compare-ref", "", "optional reference F32/Q8 .mll for QAT-vs-PTQ precision delta gate")
	maxPPLRatio := fs.Float64("max-ppl-ratio", 1.05, "precision delta gate: max allowed CandPPL/RefPPL ratio")
	minTop1Agree := fs.Float64("min-top1-agree", 0.85, "precision delta gate: min required top-1 token agreement")
	minLogitCos := fs.Float64("min-logit-cosine", 0.95, "precision delta gate: min required mean logit cosine similarity")
	hostOnly := fs.Bool("host-only", false, "force CPU-only evaluation")
	moeDir := fs.String("moe-dir", "", "LoopedMoE or prepared RecurrentMoE checkpoint directory")
	recurrentModel := fs.String("recurrent-moe-model", "", "model owner/repo@revision for a prepared recurrent cache without source metadata")
	recurrentBanks := fs.Int("recurrent-moe-expert-uva-banks", 0, "recurrent CUDA expert banks to keep in pinned host RAM (0 uses automatic placement)")
	pleWorkers := fs.Int("recurrent-moe-ple-prefetch-workers", 0, "parallel workers for missing recurrent n-gram rows (0 disables prefetch, maximum 8)")
	moeNeedle := fs.String("needle", "", "optional .eosn v3 needle adapter for --moe-dir")
	moeBackend := fs.String("backend", "auto", "MoE expert backend: auto|cuda|metal|vulkan|cpu")
	moeExpertFormat := fs.String("expert-format", "tq3", "MoE expert packing: tq3|q4")
	moeKVFormat := fs.String("kv-format", "fp32", "MoE KV cache format: fp32|q8|q4, or fp16 on recurrent GPU")
	moeSpeculative := fs.String("speculative", "off", "LoopedMoE speculative decoding: off|prompt|loop|auto")
	execTasksPath := fs.String("exec-tasks", "", "JSONL path of execution-checked coding tasks")
	baseReportPath := fs.String("base-report", "", "optional baseline JSON report for pass@1 delta reporting")
	jsonOut := fs.Bool("json", false, "write JSON evaluation report")
	if err := fs.Parse(args); err != nil {
		return err
	}

	endpoint := strings.TrimSpace(*endpointURL)
	if endpoint != "" {
		checkpointFlag := ""
		fs.Visit(func(f *flag.Flag) {
			switch f.Name {
			case "model", "bundle", "moe-dir":
				checkpointFlag = f.Name
			}
		})
		if checkpointFlag != "" {
			return fmt.Errorf("--endpoint conflicts with --%s", checkpointFlag)
		}
		if strings.TrimSpace(*compareRef) != "" {
			return fmt.Errorf("--compare-ref is not supported with --endpoint")
		}
		if strings.TrimSpace(*recurrentModel) != "" || *recurrentBanks != 0 || *pleWorkers != 0 || strings.TrimSpace(*moeNeedle) != "" {
			return fmt.Errorf("recurrent MoE options and --needle are not supported with --endpoint")
		}
		if strings.ToLower(strings.TrimSpace(*moeSpeculative)) != "off" {
			return fmt.Errorf("--speculative is not supported with --endpoint")
		}
		maxTokensVisited := false
		fs.Visit(func(f *flag.Flag) {
			if f.Name == "max-tokens" {
				maxTokensVisited = true
			}
		})
		effectiveMaxTokens := *maxTokens
		if !maxTokensVisited {
			effectiveMaxTokens = 64
		}
		if effectiveMaxTokens < 1 {
			return fmt.Errorf("invalid --max-tokens %d: want at least 1", effectiveMaxTokens)
		}
		if strings.TrimSpace(*endpointModel) == "" {
			return fmt.Errorf("--endpoint-model is required with --endpoint")
		}
		if strings.TrimSpace(*tokenizerPath) == "" {
			return fmt.Errorf("--tokenizer is required with --endpoint")
		}
		var endpointLanguages []string
		if strings.TrimSpace(*langRaw) != "" {
			for _, part := range strings.Split(*langRaw, ",") {
				if p := strings.TrimSpace(part); p != "" {
					endpointLanguages = append(endpointLanguages, p)
				}
			}
		}
		var endpointExecTasks []eosruntime.CodeExecTask
		if strings.TrimSpace(*execTasksPath) != "" {
			loaded, err := eosruntime.LoadCodeExecTasks(strings.TrimSpace(*execTasksPath))
			if err != nil {
				return fmt.Errorf("load --exec-tasks: %w", err)
			}
			endpointExecTasks = loaded
		}
		opts := eosruntime.LoopedCodeBenchOptions{
			Languages: endpointLanguages, MaxTasks: *maxTasks, MaxGenTokens: effectiveMaxTokens, MaxSeqLen: *maxSeqLen,
			Temperature: 0, ExecTasks: endpointExecTasks,
			BaseReportPath: strings.TrimSpace(*baseReportPath), HostOnly: *hostOnly,
		}
		return evalCodeEndpointRun(endpoint, *endpointModel, *endpointAPI, *tokenizerPath, opts, *jsonOut)
	}
	if strings.TrimSpace(*endpointModel) != "" {
		return fmt.Errorf("--endpoint-model requires --endpoint")
	}
	if strings.TrimSpace(*tokenizerPath) != "" {
		return fmt.Errorf("--tokenizer requires --endpoint")
	}
	endpointAPIVisited := false
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "endpoint-api" {
			endpointAPIVisited = true
		}
	})
	if endpointAPIVisited {
		return fmt.Errorf("--endpoint-api requires --endpoint")
	}

	if strings.TrimSpace(*modelPath) == "" && strings.TrimSpace(*bundleDir) == "" && strings.TrimSpace(*moeDir) == "" {
		return fmt.Errorf("usage: eos eval-code (--model <mll> | --bundle <dir> | --moe-dir <dir>) [--lang go,python,typescript,rust] [--max-tasks 12] [--ast-lookahead 4] [--kv-mode turboquant|dense] [--kv-bits 4] [--compare-ref <ref.mll>] [--host-only] [--json]")
	}

	var kvMode eosruntime.KVCacheMode
	if strings.TrimSpace(*kvModeRaw) != "" {
		parsed, err := eosruntime.ParseKVCacheMode(*kvModeRaw)
		if err != nil {
			return err
		}
		kvMode = parsed
	}

	var languages []string
	if strings.TrimSpace(*langRaw) != "" {
		for _, part := range strings.Split(*langRaw, ",") {
			if p := strings.TrimSpace(part); p != "" {
				languages = append(languages, p)
			}
		}
	}

	if *pleWorkers < 0 || *pleWorkers > 8 {
		return fmt.Errorf("--recurrent-moe-ple-prefetch-workers must be between 0 and 8")
	}
	hasRecurrentFlags := strings.TrimSpace(*recurrentModel) != "" || *recurrentBanks != 0 || *pleWorkers != 0
	if hasRecurrentFlags && strings.TrimSpace(*moeDir) == "" {
		return fmt.Errorf("recurrent MoE options require --moe-dir")
	}
	if strings.TrimSpace(*moeDir) != "" {
		if strings.TrimSpace(*modelPath) != "" || strings.TrimSpace(*bundleDir) != "" {
			return fmt.Errorf("--moe-dir conflicts with --model/--bundle")
		}
		if strings.TrimSpace(*compareRef) != "" {
			return fmt.Errorf("--compare-ref is not supported with --moe-dir")
		}
		packing, perr := parseMoEExpertFormat(*moeExpertFormat)
		if perr != nil {
			return fmt.Errorf("invalid --expert-format: %w", perr)
		}
		specCfg, specEnabled, serr := parseMoESpeculative(*moeSpeculative)
		if serr != nil {
			return fmt.Errorf("invalid --speculative: %w", serr)
		}
		maxTokensVisited := false
		fs.Visit(func(f *flag.Flag) {
			if f.Name == "max-tokens" {
				maxTokensVisited = true
			}
		})
		effectiveMaxTokens := *maxTokens
		if !maxTokensVisited {
			effectiveMaxTokens = 64
		}
		if effectiveMaxTokens < 1 {
			return fmt.Errorf("invalid --max-tokens %d: want at least 1", effectiveMaxTokens)
		}

		ctx := context.Background()
		moeDirValue := strings.TrimSpace(*moeDir)
		class, derr := moecheckpoint.DetectSourceClass(ctx, moecheckpoint.OpenOptions{Dir: moeDirValue, Local: true})
		if derr != nil {
			return fmt.Errorf("detect --moe-dir %q: %w", moeDirValue, derr)
		}
		var execTasks []eosruntime.CodeExecTask
		if strings.TrimSpace(*execTasksPath) != "" {
			loaded, lerr := eosruntime.LoadCodeExecTasks(strings.TrimSpace(*execTasksPath))
			if lerr != nil {
				return fmt.Errorf("load --exec-tasks: %w", lerr)
			}
			execTasks = loaded
		}
		opts := eosruntime.LoopedCodeBenchOptions{
			Languages: languages, MaxTasks: *maxTasks, MaxGenTokens: effectiveMaxTokens, MaxSeqLen: *maxSeqLen,
			ExecTasks: execTasks, BaseReportPath: strings.TrimSpace(*baseReportPath), HostOnly: *hostOnly,
		}
		if class == eosruntime.InferenceClassRecurrentSparseMoE {
			if strings.TrimSpace(*moeNeedle) != "" || specEnabled {
				return fmt.Errorf("--needle and looped --speculative modes require a LoopedMoE checkpoint")
			}
			open := moecheckpoint.OpenOptions{Dir: moeDirValue, Model: strings.TrimSpace(*recurrentModel)}
			return evalRecurrentCode(ctx, open, opts, packing, *moeBackend, *moeKVFormat, *recurrentBanks, *pleWorkers, *jsonOut)
		}
		if hasRecurrentFlags {
			return fmt.Errorf("recurrent MoE options require a RecurrentMoE checkpoint")
		}
		kvFmt, kerr := parseMoEKVFormat(*moeKVFormat)
		if kerr != nil {
			return fmt.Errorf("invalid --kv-format: %w", kerr)
		}
		source, serr2 := moecheckpoint.OpenLocal(ctx, moeDirValue)
		if serr2 != nil {
			return fmt.Errorf("open --moe-dir %q: %w", moeDirValue, serr2)
		}
		tok, terr := loadMoETokenizer(source)
		if terr != nil {
			return fmt.Errorf("load LoopedMoE tokenizer: %w", terr)
		}
		dec, opened, _, oerr := openLoopedMoEDecoderFromSource(ctx, source, *moeBackend, 0, packing, eosruntime.WeightFormatQ4, kvFmt, 1, 0, opts.MaxSeqLen, *hostOnly)
		if oerr != nil {
			return fmt.Errorf("open LoopedMoE checkpoint %q: %w", moeDirValue, oerr)
		}
		if opened.Close != nil {
			defer opened.Close()
		}
		if err := attachMoENeedle(dec, *moeNeedle); err != nil {
			return err
		}
		opts.Speculative, opts.UseSpeculative = specCfg, specEnabled
		opts.HostOnly = *hostOnly || opened.ActiveBackend == "cpu"
		moeRep, execRep, berr := eosruntime.RunLoopedMoECodeBench(ctx, dec, tok, opts)
		if berr != nil {
			return berr
		}
		moeRep.Backend = opened.ActiveBackend
		moeRep.ModelPath = moeDirValue
		if moeRep.ModelName == "" {
			moeRep.ModelName = source.Model
		}
		if *jsonOut {
			payload := struct {
				eosruntime.CodeBenchReport
				ExecReport   *eosruntime.CodeExecReport `json:"exec_report,omitempty"`
				ExpertFormat string                     `json:"expert_format,omitempty"`
				KVFormat     string                     `json:"kv_format,omitempty"`
				MoEDir       string                     `json:"moe_dir,omitempty"`
				Needle       string                     `json:"needle,omitempty"`
				Speculative  string                     `json:"speculative,omitempty"`
				BaseReport   string                     `json:"base_report,omitempty"`
				ExpertBytes  int64                      `json:"expert_bytes,omitempty"`
			}{
				CodeBenchReport: moeRep,
				ExecReport:      execRep,
				ExpertFormat:    string(packing),
				KVFormat:        string(kvFmt),
				MoEDir:          moeDirValue,
				Needle:          strings.TrimSpace(*moeNeedle),
				Speculative:     strings.ToLower(strings.TrimSpace(*moeSpeculative)),
				BaseReport:      strings.TrimSpace(*baseReportPath),
				ExpertBytes:     opened.ExpertBytes,
			}
			return writeJSON(os.Stdout, payload)
		}
		fmt.Printf("eval-code moe model=%s backend=%s kv=%s tasks=%d ref_nll=%.4f ref_ppl=%.3f ast_base=%.3f ast_guided=%.3f(k=%d) pat_base=%.3f pat_guided=%.3f tps=%.1f\n",
			moeRep.ModelName, moeRep.Backend, kvFmt, moeRep.TasksEvaluated,
			moeRep.ReferenceMeanNLL, moeRep.ReferencePerplexity,
			moeRep.ASTValidRateBaseline, moeRep.ASTValidRateGuided, moeRep.ASTLookaheadK,
			moeRep.PatternPassRateBaseline, moeRep.PatternPassRateGuided, moeRep.TokensPerSec)
		if execRep != nil {
			fmt.Printf("  exec tasks=%d compile=%.3f pass@1=%.3f delta=%+.3f tok/s=%.1f ttft_ms=%.1f\n",
				execRep.TasksEvaluated, execRep.CompileRate, execRep.PassAt1, execRep.DeltaPassAt1, execRep.AvgTokS, execRep.AvgTTFTMS)
			if strings.TrimSpace(*baseReportPath) != "" {
				fmt.Printf("  base_report=%s delta_pass@1=%+.3f\n", strings.TrimSpace(*baseReportPath), execRep.DeltaPassAt1)
			}
		}
		if len(moeRep.ByLanguage) > 0 {
			langs := make([]string, 0, len(moeRep.ByLanguage))
			for l := range moeRep.ByLanguage {
				langs = append(langs, l)
			}
			sort.Strings(langs)
			for _, l := range langs {
				s := moeRep.ByLanguage[l]
				fmt.Printf("  %-10s tasks=%d ast_base=%.3f ast_guided=%.3f pat_base=%.3f pat_guided=%.3f ref_nll=%.4f\n",
					l, s.TasksEvaluated, s.ASTValidRateBaseline, s.ASTValidRateGuided,
					s.PatternPassRateBaseline, s.PatternPassRateGuided, s.ReferenceMeanNLL)
			}
		}
		return nil
	}

	benchRep, err := eosruntime.RunCodeBench(eosruntime.CodeBenchOptions{
		ModelPath:     strings.TrimSpace(*modelPath),
		BundleDir:     strings.TrimSpace(*bundleDir),
		Languages:     languages,
		MaxTasks:      *maxTasks,
		MaxGenTokens:  *maxTokens,
		MaxSeqLen:     *maxSeqLen,
		ASTLookaheadK: *astLookahead,
		KVMode:        kvMode,
		KVBits:        *kvBits,
		HostOnly:      *hostOnly,
	})
	if err != nil {
		return err
	}

	var deltaRep *eosruntime.PrecisionDeltaReport
	if strings.TrimSpace(*compareRef) != "" {
		candPath := benchRep.ModelPath
		if candPath == "" {
			candPath = strings.TrimSpace(*modelPath)
		}
		dr, err := eosruntime.ComparePrecisionDelta(strings.TrimSpace(*compareRef), candPath, eosruntime.PrecisionDeltaOptions{
			Languages:          languages,
			MaxTasks:           *maxTasks,
			MaxSeqLen:          *maxSeqLen,
			KVMode:             benchRep.KVMode,
			KVBits:             benchRep.KVBits,
			HostOnly:           *hostOnly,
			MaxPPLRatio:        *maxPPLRatio,
			MinTop1Agreement:   *minTop1Agree,
			MinMeanLogitCosine: *minLogitCos,
		})
		if err != nil {
			return err
		}
		deltaRep = &dr
	}

	if *jsonOut {
		payload := struct {
			eosruntime.CodeBenchReport
			PrecisionDelta *eosruntime.PrecisionDeltaReport `json:"precision_delta,omitempty"`
		}{
			CodeBenchReport: benchRep,
			PrecisionDelta:  deltaRep,
		}
		if err := writeJSON(os.Stdout, payload); err != nil {
			return err
		}
		if deltaRep != nil && !deltaRep.Passed {
			return fmt.Errorf("precision delta gate failed: %s", strings.Join(deltaRep.FailureReasons, "; "))
		}
		return nil
	}

	fmt.Printf("eval-code model=%s backend=%s kv=%s tasks=%d ref_nll=%.4f ref_ppl=%.3f ast_base=%.3f ast_guided=%.3f(k=%d) pat_base=%.3f pat_guided=%.3f tps=%.1f",
		benchRep.ModelName, benchRep.Backend, benchRep.KVMode, benchRep.TasksEvaluated,
		benchRep.ReferenceMeanNLL, benchRep.ReferencePerplexity,
		benchRep.ASTValidRateBaseline, benchRep.ASTValidRateGuided, benchRep.ASTLookaheadK,
		benchRep.PatternPassRateBaseline, benchRep.PatternPassRateGuided, benchRep.TokensPerSec)
	if benchRep.KVCompressionRatio > 0 {
		fmt.Printf(" kv_comp=%.2fx", benchRep.KVCompressionRatio)
	}
	fmt.Println()

	if len(benchRep.ByLanguage) > 0 {
		langs := make([]string, 0, len(benchRep.ByLanguage))
		for l := range benchRep.ByLanguage {
			langs = append(langs, l)
		}
		sort.Strings(langs)
		for _, l := range langs {
			s := benchRep.ByLanguage[l]
			fmt.Printf("  %-10s tasks=%d ast_base=%.3f ast_guided=%.3f pat_base=%.3f pat_guided=%.3f ref_nll=%.4f\n",
				l, s.TasksEvaluated, s.ASTValidRateBaseline, s.ASTValidRateGuided,
				s.PatternPassRateBaseline, s.PatternPassRateGuided, s.ReferenceMeanNLL)
		}
	}

	if deltaRep != nil {
		fmt.Printf("precision-delta status=%s ref=%s(%s) cand=%s(%s) delta_nll=%+.4f ppl_ratio=%.4f logit_cos=%.4f top1_agree=%.4f\n",
			strings.ToUpper(deltaRep.Status), deltaRep.RefModelName, deltaRep.RefWeightFormat,
			deltaRep.CandModelName, deltaRep.CandWeightFormat,
			deltaRep.MeanDeltaNLL, deltaRep.PPLRatio, deltaRep.MeanLogitCosine, deltaRep.Top1Agreement)
		if !deltaRep.Passed {
			return fmt.Errorf("precision delta gate failed: %s", strings.Join(deltaRep.FailureReasons, "; "))
		}
	}
	return nil
}

func evalRecurrentCode(ctx context.Context, source moecheckpoint.OpenOptions, opts eosruntime.LoopedCodeBenchOptions, packing backend.ExpertPacking, requested, kv string, banks, pleWorkers int, jsonOut bool) error {
	kind, err := resolveRecurrentMoEBackend(requested, opts.HostOnly, runtime.GOOS, nil)
	if err != nil {
		return err
	}
	format, err := backend.ParseRecurrentMoEKVFormat(kv)
	if err != nil {
		return fmt.Errorf("invalid --kv-format: %w", err)
	}
	if banks < 0 || (banks != 0 && (kind != "cuda" || packing != backend.ExpertTQ3)) {
		return fmt.Errorf("--recurrent-moe-expert-uva-banks requires CUDA, tq3 and a non-negative count")
	}
	if format != backend.RecurrentMoEKVFP32 && (kind == "cpu" || packing != backend.ExpertTQ3) {
		return fmt.Errorf("recurrent --kv-format %s requires GPU-resident tq3 execution", format)
	}
	storage := "gpu"
	if kind == "cpu" {
		storage = "disk"
	}
	// Match serve's automatic resident preset. The same loader selects the
	// device path and applies memory limits for each backend.
	cfg := recurrentMoEPrefillConfig{
		hostOnly: kind == "cpu", gpuBackend: kind, profile: "auto", block: 1, pleWorkers: pleWorkers,
		delta: "cpu", residual: "cpu", indexed: "cpu", decode: "cpu", shared: "cpu",
		router: "cpu", routerDecode: "cpu", resident: "cpu", expertUVALayers: -1, expertUVABanks: banks,
	}
	model, err := openRecurrentMoEServeModel(ctx, source, "", string(packing), storage, "q4", "cpu", 0, opts.MaxSeqLen, 0, cfg)
	if err != nil {
		return fmt.Errorf("open recurrent --moe-dir %q: %w", source.Dir, err)
	}
	if model.CloseDevice != nil {
		defer model.CloseDevice()
	}
	if model.Decoder.KVFormat() != format {
		if err := model.Decoder.SetKVFormat(format); err != nil {
			return err
		}
	}
	rep, execRep, err := eosruntime.RunRecurrentMoECodeBench(ctx, model, opts)
	if err != nil {
		return err
	}
	rep.ModelPath = source.Dir
	if jsonOut {
		return writeJSON(os.Stdout, struct {
			eosruntime.CodeBenchReport
			ExecReport   *eosruntime.CodeExecReport   `json:"exec_report,omitempty"`
			ExpertFormat backend.ExpertPacking        `json:"expert_format"`
			KVFormat     backend.RecurrentMoEKVFormat `json:"kv_format"`
			MoEDir       string                       `json:"moe_dir"`
		}{rep, execRep, packing, model.Decoder.KVFormat(), source.Dir})
	}
	fmt.Printf("eval-code recurrent model=%s backend=%s kv=%s tasks=%d ref_nll=unavailable ast=%.3f pattern=%.3f tps=%.1f\n",
		rep.ModelName, rep.Backend, model.Decoder.KVFormat(), rep.TasksEvaluated, rep.ASTValidRateBaseline, rep.PatternPassRateBaseline, rep.TokensPerSec)
	if execRep != nil {
		fmt.Printf("  exec tasks=%d compile=%.3f pass@1=%.3f delta=%+.3f tok/s=%.1f ttft_ms=%.1f\n",
			execRep.TasksEvaluated, execRep.CompileRate, execRep.PassAt1, execRep.DeltaPassAt1, execRep.AvgTokS, execRep.AvgTTFTMS)
	}
	return nil
}

func runDedupCorpus(args []string) error {
	fs := flag.NewFlagSet("dedup-corpus", flag.ContinueOnError)
	fs.SetOutput(flag.CommandLine.Output())
	inRaw := fs.String("in", "", "comma-separated input JSONL corpus paths (required)")
	outPath := fs.String("out", "", "output cleaned/deduplicated JSONL path (required)")
	jaccard := fs.Float64("jaccard", 0.80, "MinHash LSH near-duplicate Jaccard similarity threshold")
	minChars := fs.Int("min-chars", 64, "minimum document character count")
	maxChars := fs.Int("max-chars", 500000, "maximum document character count")
	maxLineLen := fs.Int("max-line-len", 500, "maximum single-line byte length before dropping as minified")
	minAlphaFrac := fs.Float64("min-alpha-frac", 0.25, "minimum alphanumeric rune fraction")
	keepGenerated := fs.Bool("keep-generated", false, "keep files with auto-generated headers")
	jsonOut := fs.Bool("json", false, "write JSON report")
	if err := fs.Parse(args); err != nil {
		return err
	}

	if strings.TrimSpace(*inRaw) == "" || strings.TrimSpace(*outPath) == "" {
		return fmt.Errorf("usage: eos dedup-corpus --in <a.jsonl,b.jsonl> --out <clean.jsonl> [--jaccard 0.80] [--min-chars 64] [--max-line-len 500] [--json]")
	}

	var inPaths []string
	for _, part := range strings.Split(*inRaw, ",") {
		if p := strings.TrimSpace(part); p != "" {
			inPaths = append(inPaths, p)
		}
	}

	rep, err := eosruntime.FilterAndDedupCorpus(inPaths, strings.TrimSpace(*outPath), eosruntime.CorpusFilterConfig{
		MinChars:         *minChars,
		MaxChars:         *maxChars,
		MaxLineLen:       *maxLineLen,
		MinAlphaFrac:     *minAlphaFrac,
		KeepGenerated:    *keepGenerated,
		JaccardThreshold: *jaccard,
	})
	if err != nil {
		return err
	}
	if *jsonOut {
		return writeJSON(os.Stdout, rep)
	}
	fmt.Printf("dedup-corpus files=%d total=%d kept=%d drop_short=%d drop_minified=%d drop_low_qual=%d drop_gen=%d drop_exact=%d drop_near=%d bytes_saved=%d (%.2fx) out=%s\n",
		rep.InputFiles, rep.TotalRecords, rep.KeptRecords,
		rep.DroppedShort, rep.DroppedMinified, rep.DroppedLowQuality, rep.DroppedGenerated,
		rep.DroppedExactDup, rep.DroppedNearDup, rep.BytesSaved, rep.CompressionRatio, rep.OutputPath)
	return nil
}
