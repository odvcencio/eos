package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strings"

	eosruntime "m31labs.dev/eos/runtime"
)

func runImportLM(args []string) error {
	fs := flag.NewFlagSet("import-lm", flag.ContinueOnError)
	fs.SetOutput(flag.CommandLine.Output())
	source := fs.String("source", "", "Hugging Face causal LM snapshot directory (config.json, *.safetensors, tokenizer.json)")
	out := fs.String("out", "", "output sealed .mll package path")
	quant := fs.String("quant", "q8", "2D weight quantization format: f32, q8, or q4")
	groupSize := fs.Int("group-size", 64, "quantization group size along input dimension")
	modelName := fs.String("model-name", "", "optional model name to record in package metadata")
	jsonOut := fs.Bool("json", false, "write JSON import report")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *source == "" || *out == "" {
		return fmt.Errorf("usage: eos import-lm --source <hf-snapshot-dir> --out <model.mll> [--quant f32|q8|q4] [--group-size 64] [--model-name name] [--json]")
	}
	weightFmt, err := eosruntime.ParseWeightQuantFormat(*quant)
	if err != nil {
		return err
	}
	report, err := eosruntime.ImportPretrainedLMFromDir(eosruntime.PretrainedLMImportOptions{
		SourceDir:    *source,
		OutPath:      *out,
		ModelName:    *modelName,
		WeightFormat: weightFmt,
		GroupSize:    *groupSize,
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
	hostOnly := fs.Bool("host-only", false, "force CPU host execution instead of CUDA auto-acceleration")
	verbose := fs.Bool("verbose", false, "print backend and generation stats to stderr")
	jsonOut := fs.Bool("json", false, "write JSON generation output")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *modelPath == "" {
		return fmt.Errorf("usage: eos generate-lm --model <model.mll> [--prompt text | --prompt-file path] [--suffix text] [--lang go|python] [--ast-lookahead 0] [--max-tokens 64] [--temperature 0] [--kv-mode dense|turboquant] [--kv-bits 4|8] [--host-only] [--verbose] [--json]")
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

	if !*hostOnly {
		pkg.Model.TryEnableCUDA()
	}
	backendName := pkg.Model.BackendName()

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
			Backend:        backendName,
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
			backendName, len(res.PromptTokens), len(res.GeneratedTokens), res.StopReason, res.KVCacheBytes, res.KVCompression)
	}
	fmt.Print(res.GeneratedText)
	if !strings.HasSuffix(res.GeneratedText, "\n") {
		fmt.Println()
	}
	return nil
}
