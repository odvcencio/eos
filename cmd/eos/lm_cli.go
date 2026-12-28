package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strings"

	eosartifact "m31labs.dev/eos/artifact/eos"
	eosruntime "m31labs.dev/eos/runtime"
)

func runImportLM(args []string) error {
	fs := flag.NewFlagSet("import-lm", flag.ContinueOnError)
	fs.SetOutput(flag.CommandLine.Output())
	source := fs.String("source", "", "Hugging Face causal LM snapshot directory (config.json, *.safetensors, tokenizer.json)")
	out := fs.String("out", "", "output sealed .mll package path")
	quant := fs.String("quant", "q8", "2D weight quantization format: f32, q8, or q4")
	groupSize := fs.Int("group-size", 64, "quantization group size along input dimension")
	calibration := fs.String("calibration", "", "plain text file with one calibration prompt per line for Q4 imports")
	budget := fs.Int64("q8-budget-bytes", 0, "extra packed weight bytes for sensitivity-selected Q8 projections")
	modelName := fs.String("model-name", "", "optional model name to record in package metadata")
	embedderOnly := fs.Bool("embedder-only", false, "allow missing lm_head.weight for decoder embedders (e.g., Qwen3-Embedding)")
	jsonOut := fs.Bool("json", false, "write JSON import report")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *source == "" || *out == "" {
		return fmt.Errorf("usage: eos import-lm --source <hf-snapshot-dir> --out <model.mll> [--quant f32|q8|q4] [--group-size 64] [--calibration prompts.txt --q8-budget-bytes N] [--model-name name] [--embedder-only] [--json]")
	}
	weightFmt, err := eosruntime.ParseWeightQuantFormat(*quant)
	if err != nil {
		return err
	}
	var texts []string
	if *calibration != "" {
		raw, err := os.ReadFile(*calibration)
		if err != nil {
			return err
		}
		for _, s := range strings.Split(string(raw), "\n") {
			if strings.TrimSpace(s) != "" {
				texts = append(texts, strings.TrimSuffix(s, "\r"))
			}
		}
		if len(texts) == 0 {
			return fmt.Errorf("empty calibration file")
		}
	}
	report, err := eosruntime.ImportPretrainedLMFromDir(eosruntime.PretrainedLMImportOptions{
		CalibrationTexts:   texts,
		Q8BudgetBytes:      *budget,
		SourceDir:          *source,
		OutPath:            *out,
		ModelName:          *modelName,
		WeightFormat:       weightFmt,
		GroupSize:          *groupSize,
		AllowMissingLMHead: *embedderOnly,
	})
	if err != nil {
		return err
	}
	if *jsonOut {
		data, err := json.MarshalIndent(report, "", "  ")
		if err != nil {
			return err
		}
		data = append(data, '\n')
		_, err = os.Stdout.Write(data)
		return err
	}
	fmt.Printf("imported LM package: %s -> %s (arch=%s quant=%s tensors=%d bytes=%d identity=%s)\n",
		report.ModelName, report.OutputPath, report.Architecture, report.WeightFormat,
		report.TensorCount, report.PackageBytes, report.IdentitySHA256)
	return nil
}

func runGenerateLM(args []string) error {
	fs := flag.NewFlagSet("generate-lm", flag.ContinueOnError)
	fs.SetOutput(flag.CommandLine.Output())
	modelPath := fs.String("model", "", "sealed .mll causal LM package path")
	bundlePath := fs.String("bundle", "", "optional attested consumer bundle directory (loads base LM and hardware KV defaults)")
	prompt := fs.String("prompt", "", "prompt text (or FIM prefix)")
	promptFile := fs.String("prompt-file", "", "optional file path to read prompt text from")
	suffix := fs.String("suffix", "", "optional FIM suffix for AST-guided completion")
	lang := fs.String("lang", "", "optional tree-sitter language (e.g. go, python) for AST-guided stopping")
	maxTokens := fs.Int("max-tokens", 64, "maximum new tokens to generate")
	temperature := fs.Float64("temperature", 0.0, "sampling temperature (<= 0 for greedy)")
	topK := fs.Int("top-k", 0, "top-k sampling cutoff (<= 0 disabled)")
	topP := fs.Float64("top-p", 1.0, "nucleus top-p sampling cutoff (>= 1.0 disabled)")
	seed := fs.Int64("seed", 42, "RNG seed for sampling")
	kvModeRaw := fs.String("kv-mode", "dense", "KV cache mode: dense or turboquant")
	kvBits := fs.Int("kv-bits", 4, "TurboQuant KV cache bit width (4 or 8)")
	astLookahead := fs.Int("ast-lookahead", 0, "speculative gotreesitter AST candidate top-k reranking (<= 1 disabled)")
	specMode := fs.String("speculative", "off", "lossless speculative decoding mode: off, prompt_lookup, loop_early_exit, or hybrid")
	specDraft := fs.Int("spec-draft-tokens", 4, "maximum draft tokens per speculative verification round")
	hostOnly := fs.Bool("host-only", false, "force CPU execution")
	backendName := fs.String("backend", "", "require a decoder backend: cpu, cuda, metal, or vulkan")
	verbose := fs.Bool("verbose", false, "print backend and generation stats to stderr")
	jsonOut := fs.Bool("json", false, "write JSON generation output")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if strings.TrimSpace(*bundlePath) != "" {
		lb, err := eosruntime.LoadConsumerBundle(*bundlePath)
		if err != nil {
			return fmt.Errorf("load --bundle: %w", err)
		}
		if *modelPath == "" {
			*modelPath = lb.BaseModelPath
		}
		if *kvModeRaw == "dense" && lb.Manifest.Runtime.KVMode != "" {
			*kvModeRaw = string(lb.Manifest.Runtime.KVMode)
		}
		if lb.Manifest.Runtime.KVBits > 0 {
			*kvBits = lb.Manifest.Runtime.KVBits
		}
		if !*hostOnly && *backendName == "" && lb.Manifest.Runtime.HostOnly {
			*hostOnly = true
		}
	}
	if *modelPath == "" {
		return fmt.Errorf("usage: eos generate-lm (--model <model.mll> | --bundle <dir>) [--prompt text | --prompt-file path] [--backend cpu|cuda|metal|vulkan] [--max-tokens 64] [--kv-mode dense|turboquant] [--speculative off|prompt_lookup|loop_early_exit|hybrid] [--json]")
	}

	promptText := *prompt
	if *promptFile != "" {
		raw, err := os.ReadFile(*promptFile)
		if err != nil {
			return fmt.Errorf("read prompt file: %w", err)
		}
		promptText = string(raw)
	} else if promptText == "" && fs.NArg() > 0 {
		promptText = strings.Join(fs.Args(), " ")
	}
	if promptText == "" {
		return fmt.Errorf("prompt text is required via --prompt, --prompt-file, or positional arguments")
	}

	kvMode, err := eosruntime.ParseKVCacheMode(*kvModeRaw)
	if err != nil {
		return err
	}

	pkg, err := eosruntime.LoadPretrainedLMPackage(*modelPath)
	if err != nil {
		return err
	}
	defer pkg.Model.Close()

	if err := selectLMBackend(pkg.Model, *backendName, *hostOnly); err != nil {
		return err
	}
	activeBackend := pkg.Model.BackendName()

	var astHook eosruntime.ASTDecodeHook
	if *lang != "" {
		astDecoder, err := eosruntime.NewASTGuidedDecoder(eosruntime.ASTGuidedDecoderConfig{
			Language: *lang,
			Prefix:   promptText,
			Suffix:   *suffix,
		})
		if err != nil {
			return err
		}
		defer astDecoder.Close()
		astHook = astDecoder
	}

	promptIDs := pkg.Tokenizer.Encode(promptText)
	if len(promptIDs) == 0 {
		return fmt.Errorf("encoded prompt produced zero tokens")
	}

	var useCUDA *bool
	if *hostOnly {
		v := false
		useCUDA = &v
	}

	if mode := strings.ToLower(strings.TrimSpace(*specMode)); mode != "" && mode != "off" {
		stopIDs := append([]int32(nil), pkg.Config.EOSTokenIDs...)
		if pkg.Config.EOSTokenID != nil && len(stopIDs) == 0 {
			stopIDs = append(stopIDs, *pkg.Config.EOSTokenID)
		}
		genIDs, stats, err := pkg.Model.GenerateSpeculative(promptIDs, eosruntime.SpeculativeConfig{
			DraftMode:      mode,
			MaxDraftTokens: *specDraft,
			MaxNewTokens:   *maxTokens,
			Temperature:    float32(*temperature),
			KVMode:         kvMode,
			KVBits:         *kvBits,
			StopTokenIDs:   stopIDs,
		})
		if err != nil {
			return err
		}
		genText := pkg.Tokenizer.Decode(genIDs)
		if *jsonOut {
			payload := map[string]any{
				"backend":          activeBackend,
				"speculative_mode": mode,
				"prompt_tokens":    promptIDs,
				"generated_tokens": genIDs,
				"generated_text":   genText,
				"stats":            stats,
			}
			data, err := json.MarshalIndent(payload, "", "  ")
			if err != nil {
				return err
			}
			data = append(data, '\n')
			_, err = os.Stdout.Write(data)
			return err
		}
		if *verbose {
			fmt.Fprintf(os.Stderr, "backend=%s speculative=%s generated=%d accept=%.1f%% (%d/%d) verify_steps=%d tok/s=%.1f\n",
				activeBackend, mode, stats.GeneratedTokens, stats.AcceptanceRate*100, stats.DraftAccepted, stats.DraftProposed, stats.VerifySteps, stats.TokensPerSec)
		}
		fmt.Print(genText)
		if !strings.HasSuffix(genText, "\n") {
			fmt.Println()
		}
		return nil
	}

	res, err := pkg.Model.Generate(promptIDs, eosruntime.GenerateOptions{
		MaxNewTokens:     *maxTokens,
		Temperature:      *temperature,
		TopK:             *topK,
		TopP:             *topP,
		Seed:             *seed,
		Tokenizer:        pkg.Tokenizer,
		KVCacheMode:      kvMode,
		TurboQuantBits:   *kvBits,
		ASTHook:          astHook,
		ASTLookaheadTopK: *astLookahead,
		UseCUDA:          useCUDA,
	})
	if err != nil {
		return err
	}

	if *jsonOut {
		payload := struct {
			eosruntime.GenerateResult
			Backend string `json:"backend"`
		}{
			GenerateResult: res,
			Backend:        activeBackend,
		}
		data, err := json.MarshalIndent(payload, "", "  ")
		if err != nil {
			return err
		}
		data = append(data, '\n')
		_, err = os.Stdout.Write(data)
		return err
	}
	if *verbose {
		fmt.Fprintf(os.Stderr, "backend=%s prompt_tokens=%d generated_tokens=%d stop_reason=%s kv_bytes=%d kv_compression=%.2fx\n",
			activeBackend, len(res.PromptTokens), len(res.GeneratedTokens), res.StopReason, res.KVCacheBytes, res.KVCompression)
	}
	fmt.Print(res.GeneratedText)
	if !strings.HasSuffix(res.GeneratedText, "\n") {
		fmt.Println()
	}
	return nil
}

func selectLMBackend(model *eosruntime.DecoderModel, requested string, hostOnly bool) error {
	requested = strings.ToLower(strings.TrimSpace(requested))
	if hostOnly {
		if requested != "" && requested != "cpu" {
			return fmt.Errorf("--host-only conflicts with backend %s", requested)
		}
		return nil
	}
	if requested == "" {
		requested = strings.ToLower(strings.TrimSpace(os.Getenv(eosruntime.EnvRequireBackend)))
	}
	switch requested {
	case "cpu":
		return nil
	case "":
		model.TryEnableCUDA()
		return nil
	default:
		return model.EnableBackend(eosartifact.BackendKind(requested))
	}
}
