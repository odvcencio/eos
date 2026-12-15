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
)

func runEvalCode(args []string) error {
	fs := flag.NewFlagSet("eval-code", flag.ContinueOnError)
	fs.SetOutput(flag.CommandLine.Output())
	modelPath := fs.String("model", "", "sealed .mll causal LM package path")
	bundleDir := fs.String("bundle", "", "attested consumer bundle directory or eos-bundle.json path")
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
	moeDir := fs.String("moe-dir", "", "Class 2 LoopedMoE checkpoint directory to evaluate")
	moeNeedle := fs.String("needle", "", "optional .eosn v3 needle adapter for --moe-dir")
	moeBackend := fs.String("backend", "auto", "LoopedMoE expert backend: auto|cuda|metal|vulkan|cpu")
	moeExpertFormat := fs.String("expert-format", "tq3", "LoopedMoE expert packing: tq3|q4")
	moeKVFormat := fs.String("kv-format", "fp32", "LoopedMoE KV cache format: fp32|q8|q4")
	moeSpeculative := fs.String("speculative", "off", "LoopedMoE speculative decoding: off|prompt|loop|auto")
	execTasksPath := fs.String("exec-tasks", "", "JSONL path of execution-checked coding tasks")
	baseReportPath := fs.String("base-report", "", "optional baseline JSON report for pass@1 delta reporting")
	jsonOut := fs.Bool("json", false, "write JSON evaluation report")
	if err := fs.Parse(args); err != nil {
		return err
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
		kvFmt, kerr := parseMoEKVFormat(*moeKVFormat)
		if kerr != nil {
			return fmt.Errorf("invalid --kv-format: %w", kerr)
		}
		specCfg, specEnabled, serr := parseMoESpeculative(*moeSpeculative)
		if serr != nil {
			return fmt.Errorf("invalid --speculative: %w", serr)
		}
		if _, rerr := resolveMoEBackend(*moeBackend, *hostOnly, runtime.GOOS, nil); rerr != nil {
			return rerr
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
		class, derr := moecheckpoint.DetectSourceClass(ctx, moecheckpoint.OpenOptions{Dir: moeDirValue})
		if derr != nil {
			return fmt.Errorf("detect --moe-dir %q: %w", moeDirValue, derr)
		}
		if class == eosruntime.InferenceClassRecurrentSparseMoE {
			return fmt.Errorf("--moe-dir %q is a RecurrentSparseMoE checkpoint; eos eval-code --moe-dir evaluates LoopedMoE checkpoints", moeDirValue)
		}
		source, serr2 := moecheckpoint.OpenLocal(ctx, moeDirValue)
		if serr2 != nil {
			return fmt.Errorf("open --moe-dir %q: %w", moeDirValue, serr2)
		}
		tok, terr := loadMoETokenizer(source)
		if terr != nil {
			return fmt.Errorf("load LoopedMoE tokenizer: %w", terr)
		}
		var execTasks []eosruntime.CodeExecTask
		if strings.TrimSpace(*execTasksPath) != "" {
			loaded, lerr := eosruntime.LoadCodeExecTasks(strings.TrimSpace(*execTasksPath))
			if lerr != nil {
				return fmt.Errorf("load --exec-tasks: %w", lerr)
			}
			execTasks = loaded
		}
		dec, opened, _, oerr := openLoopedMoEDecoderFromSource(ctx, source, *moeBackend, 0, packing, eosruntime.WeightFormatQ4, kvFmt, 1, 0, *hostOnly)
		if oerr != nil {
			return fmt.Errorf("open LoopedMoE checkpoint %q: %w", moeDirValue, oerr)
		}
		if opened.Close != nil {
			defer opened.Close()
		}
		if err := attachMoENeedle(dec, *moeNeedle); err != nil {
			return err
		}
		moeRep, execRep, berr := eosruntime.RunLoopedMoECodeBench(ctx, dec, tok, eosruntime.LoopedCodeBenchOptions{
			Languages:         languages,
			MaxTasks:          *maxTasks,
			MaxGenTokens:      effectiveMaxTokens,
			MaxNewTokens:      effectiveMaxTokens,
			MaxSeqLen:         *maxSeqLen,
			Speculative:       specCfg,
			UseSpeculative:    specEnabled,
			EnableSpeculative: specEnabled,
			ExecTasks:         execTasks,
			ExecTasksPath:     strings.TrimSpace(*execTasksPath),
			BaseReportPath:    strings.TrimSpace(*baseReportPath),
			HostOnly:          *hostOnly || opened.ActiveBackend == "cpu",
		})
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
