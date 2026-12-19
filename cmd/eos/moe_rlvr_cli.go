package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"strings"
	"time"

	eos "m31labs.dev/eos/runtime"
	rlvrEndpoint "m31labs.dev/eos/runtime/endpointrlvr"
)

func runMoERLVR(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("moe rlvr", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	cf := addMoECheckpointFlags(fs)
	if modelFlag := fs.Lookup("model"); modelFlag != nil {
		modelFlag.Usage = "checkpoint model, or OpenAI-compatible model name when using --endpoint"
	}
	needleFlag := fs.String("needle", "", "optional starting .eosn v3 needle path")
	tasksFlag := fs.String("tasks", "", "RLVR tasks JSONL path")
	modeFlag := fs.String("mode", "rest-em", "RLVR mode: rest-em|grpo")
	endpointFlag := fs.String("endpoint", "", "OpenAI-compatible endpoint base URL for RLVR collection")
	apiFlag := fs.String("api", "completions", "endpoint API: completions|chat")
	concurrencyFlag := fs.Int("concurrency", 1, "maximum in-flight endpoint requests")
	samplesFlag := fs.Int("samples", 4, "rollouts per task")
	limitFlag := fs.Int("limit", 0, "optional max number of tasks to process (0=all)")
	maxTokensFlag := fs.Int("max-tokens", 256, "max new tokens per rollout")
	tempFlag := fs.Float64("temperature", 0.6, "sampling temperature")
	topKFlag := fs.Int("top-k", 40, "top-k sampling filter")
	topPFlag := fs.Float64("top-p", 0.95, "top-p nucleus filter")
	seedFlag := fs.Int64("seed", 42, "base random seed")
	execTimeoutFlag := fs.Duration("exec-timeout", 0, "execution verifier timeout per rollout (0=5s)")
	requestTimeoutFlag := fs.Duration("request-timeout", 0, "per-request endpoint timeout (0=2m)")
	greedyAnchorFlag := fs.Bool("greedy-anchor", true, "include one temperature=0 anchor rollout per task")
	minRewardFlag := fs.Float64("min-reward", 0.95, "minimum reward to keep in rest-em mode")
	outCorpusFlag := fs.String("out-corpus", "", "output JSONL path for weighted replay corpus")
	backendFlag := fs.String("backend", "auto", "expert backend: auto|cuda|metal|vulkan|cpu")
	deviceFlag := fs.Int("device", 0, "CUDA device ordinal")
	expertFormatFlag := fs.String("expert-format", "tq3", "routed expert packing: tq3|q4")
	denseFormatFlag := fs.String("dense-format", "q4", "dense matrix format: q4|f32")
	kvFormatFlag := fs.String("kv-format", "fp32", "KV cache format: fp32|q8|q4")
	jsonOut := fs.Bool("json", false, "print the RLVR report as JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("unexpected arguments: %v", fs.Args())
	}
	endpoint := strings.TrimSpace(*endpointFlag)
	if endpoint != "" {
		if strings.ToLower(strings.TrimSpace(*modeFlag)) != "rest-em" {
			if strings.EqualFold(strings.TrimSpace(*modeFlag), "grpo") {
				return fmt.Errorf("--endpoint supports only --mode rest-em; grpo requires an in-process checkpoint")
			}
			return fmt.Errorf("unsupported RLVR mode %q: endpoint collection supports only rest-em", *modeFlag)
		}
		if *concurrencyFlag < 0 {
			return fmt.Errorf("invalid --concurrency %d", *concurrencyFlag)
		}
		tasksPath := strings.TrimSpace(*tasksFlag)
		if tasksPath == "" {
			return fmt.Errorf("--tasks is required")
		}
		tasks, err := eos.LoadMoERLVRTasks(tasksPath)
		if err != nil {
			return err
		}
		if *limitFlag > 0 && *limitFlag < len(tasks) {
			tasks = tasks[:*limitFlag]
		}
		modelName := strings.TrimSpace(*cf.model)
		if modelName == "" {
			return fmt.Errorf("--model is required when --endpoint is set")
		}
		report, records, err := rlvrEndpoint.Collect(ctx, rlvrEndpoint.Config{
			BaseURL:        endpoint,
			API:            strings.TrimSpace(*apiFlag),
			Model:          modelName,
			Samples:        *samplesFlag,
			Temperature:    *tempFlag,
			TopP:           *topPFlag,
			MaxTokens:      *maxTokensFlag,
			GreedyAnchor:   *greedyAnchorFlag,
			MinReward:      *minRewardFlag,
			Seed:           *seedFlag,
			Concurrency:    *concurrencyFlag,
			RequestTimeout: *requestTimeoutFlag,
		}, tasks, rlvrEndpointExecutionVerifier{timeout: *execTimeoutFlag})
		if err != nil {
			return err
		}
		corpusPath := strings.TrimSpace(*outCorpusFlag)
		if corpusPath != "" {
			if err := eos.WriteMoERLVRCorpus(corpusPath, records); err != nil {
				return err
			}
			report.OutCorpusPath = corpusPath
		}
		if *jsonOut {
			return writeMoEJSON(report)
		}
		fmt.Printf("tasks=%d samples=%d passes=%d kept=%d greedy_pass_rate=%.4f pass@k=%.4f completion_tokens=%d wall=%.2fs tokens_per_second=%.2f out=%s\n",
			report.Tasks, report.Samples, report.Passes, report.KeptRecords, report.GreedyPassRate, report.PassAtK, report.CompletionTokens, report.WallSeconds, report.TokensPerSecond, report.OutCorpusPath)
		return nil
	}
	tasksPath := strings.TrimSpace(*tasksFlag)
	if tasksPath == "" {
		return fmt.Errorf("--tasks is required")
	}
	requested := strings.TrimSpace(*backendFlag)
	if err := validateMoEBackendFlag(requested); err != nil {
		return err
	}
	if *deviceFlag < 0 {
		return fmt.Errorf("invalid --device %d", *deviceFlag)
	}
	packing, err := parseMoEExpertFormat(*expertFormatFlag)
	if err != nil {
		return err
	}
	denseFmt, err := eos.ParseWeightQuantFormat(*denseFormatFlag)
	if err != nil {
		return err
	}
	kvFmt, err := parseMoEKVFormat(*kvFormatFlag)
	if err != nil {
		return err
	}
	tasks, err := eos.LoadMoERLVRTasks(tasksPath)
	if err != nil {
		return err
	}
	if *limitFlag > 0 && *limitFlag < len(tasks) {
		tasks = tasks[:*limitFlag]
	}

	class, _, detectErr := detectMoEClass(ctx, cf)
	if err := rejectRecurrentMoE(class, detectErr, "rlvr"); err != nil {
		return err
	}
	source, err := openMoECheckpoint(ctx, cf)
	if err != nil {
		return err
	}
	model, opened, _, err := openMoEDecoderPrepared(ctx, source, requested, *deviceFlag, packing, denseFmt, kvFmt, 1, 0, 0, false)
	if err != nil {
		return err
	}
	if opened.Close != nil {
		defer opened.Close()
	}
	if err := attachMoENeedle(model, *needleFlag); err != nil {
		return err
	}
	tok, err := loadMoETokenizer(source)
	if err != nil {
		return fmt.Errorf("load tokenizer: %w", err)
	}

	rlvrCfg := eos.MoERLVRConfig{
		Mode:                *modeFlag,
		Samples:             *samplesFlag,
		MaxNewTokens:        *maxTokensFlag,
		TopK:                *topKFlag,
		Temperature:         *tempFlag,
		TopP:                *topPFlag,
		Seed:                *seedFlag,
		ExecTimeout:         *execTimeoutFlag,
		IncludeGreedyAnchor: *greedyAnchorFlag,
		MinReward:           *minRewardFlag,
		OutCorpusPath:       strings.TrimSpace(*outCorpusFlag),
		Progress: func(done, total, passed, kept int, taskID string) {
			fmt.Fprintf(os.Stderr, "[rlvr %d/%d] task=%s passed=%d kept=%d\n", done, total, taskID, passed, kept)
		},
	}
	report, _, err := eos.RunMoERLVR(ctx, model, tok, eos.SubprocessExecutionVerifier{}, tasks, rlvrCfg)
	if err != nil {
		return err
	}
	if *jsonOut {
		return writeMoEJSON(report)
	}
	fmt.Printf("tasks=%d rollouts=%d passed=%d kept=%d pass_rate=%.4f mean_reward=%.4f elapsed=%.2fs out=%s\n",
		report.Tasks, report.Rollouts, report.PassedRollouts, report.KeptRecords, report.PassRate, report.MeanReward, report.ElapsedSeconds, report.OutCorpusPath)
	return nil
}

type rlvrEndpointExecutionVerifier struct {
	timeout time.Duration
}

func (v rlvrEndpointExecutionVerifier) Verify(ctx context.Context, task eos.ExecutionTask, candidate string) (eos.ExecutionResult, error) {
	if v.timeout > 0 {
		task.Timeout = v.timeout
	}
	return eos.SubprocessExecutionVerifier{}.Verify(ctx, task, candidate)
}
