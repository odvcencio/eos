package main

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"slices"
	"time"

	"m31labs.dev/eos/internal/qwen4checkpoint"
	eos "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backends/cuda"
)

type qwen4ShareTrial struct {
	Checkpoint       string             `json:"checkpoint"`
	Revision         string             `json:"revision"`
	LoadSeconds      float64            `json:"load_seconds"`
	FirstTextSeconds float64            `json:"first_text_seconds"`
	ElapsedSeconds   float64            `json:"elapsed_seconds"`
	OutputTokS       float64            `json:"output_tok_s"`
	PromptTokens     int                `json:"prompt_tokens"`
	Tokens           []int32            `json:"tokens"`
	Text             string             `json:"text"`
	Experts          cuda.RoutedQ4Stats `json:"experts"`
}

func runQwen4ShareCheck(ctx context.Context, args []string) (runErr error) {
	fs := flag.NewFlagSet("qwen4 share-check", flag.ContinueOnError)
	stockCache := fs.String("stock-cache", "", "cache root for the stock Qwen4 checkpoint")
	altCache := fs.String("obliterated-cache", "", "cache root for the alternate Qwen4 checkpoint")
	promptFile := fs.String("prompt-file", "", "text prompt for the generation check")
	plan := fs.Bool("plan", false, "compare prepared expert banks without a CUDA device")
	device := fs.Int("device", 0, "CUDA device ordinal")
	limit := fs.Int("max-tokens", 128, "number of tokens per generation")
	preBlock := fs.Int("prefill-block", 512, "maximum CUDA prefill tokens per block")
	promptLookup := fs.Bool("prompt-lookup", false, "verify token repeats during greedy generation")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() > 0 || *stockCache == "" || *altCache == "" || (!*plan && (*promptFile == "" || *limit < 1)) {
		return fmt.Errorf("usage: eos qwen4 share-check --stock-cache PATH --obliterated-cache PATH [--plan | --prompt-file PATH]")
	}
	stock, _ := qwen4checkpoint.Resolve("stock")
	alternate, _ := qwen4checkpoint.Resolve("obliterated")
	a, err := qwen4checkpoint.OpenCheckpoint(ctx, *stockCache, stock)
	if err != nil {
		return err
	}
	b, err := qwen4checkpoint.OpenCheckpoint(ctx, *altCache, alternate)
	if err != nil {
		return err
	}
	started := time.Now()
	digests, err := qwen4checkpoint.SharedTQ3Banks(ctx, a, b)
	if err != nil {
		return err
	}
	common := 0
	for _, layer := range digests {
		for _, digest := range layer {
			if digest != [sha256.Size]byte{} {
				common++
			}
		}
	}
	result := map[string]any{"total_banks": 2 * len(digests), "shared_banks": common, "audit_seconds": time.Since(started).Seconds()}
	if *plan {
		result["bank_digests"] = digests
		return json.NewEncoder(os.Stdout).Encode(result)
	}
	if common == 0 {
		return fmt.Errorf("the prepared checkpoints have no identical TQ3 expert banks")
	}
	prompt, err := os.ReadFile(*promptFile)
	if err != nil {
		return err
	}
	pool, err := cuda.NewResidentExpertBankPool(*device, digests)
	if err != nil {
		return err
	}
	defer func() { runErr = errors.Join(runErr, pool.Close()) }()
	prefill := qwen4PrefillConfig{block: *preBlock, delta: "cuda", residual: "cuda", indexed: "cuda", decode: "cuda",
		shared: "cuda", router: "cuda", routerDecode: "cuda", resident: "cuda", decodeGraph: true, deviceReadout: true,
		promptLookup: *promptLookup, bankPool: pool}
	var trials []qwen4ShareTrial
	for i, lane := range []struct {
		checkpoint qwen4checkpoint.Checkpoint
		cache      string
	}{{stock, *stockCache}, {alternate, *altCache}, {stock, *stockCache}} {
		trial, err := runQwen4SharedGeneration(ctx, lane.checkpoint, lane.cache, string(prompt), *device, *limit, prefill)
		if err != nil {
			return err
		}
		want := 0
		if i > 0 {
			want = common
		}
		if trial.Experts.ReusedExpertBanks != want {
			return fmt.Errorf("checkpoint %s reused %d resident banks, want %d", trial.Checkpoint, trial.Experts.ReusedExpertBanks, want)
		}
		fmt.Fprintf(os.Stderr, "%s reused %d banks and generated %d tokens in %.3fs\n",
			trial.Checkpoint, trial.Experts.ReusedExpertBanks, len(trial.Tokens), trial.ElapsedSeconds)
		trials = append(trials, trial)
	}
	if !slices.Equal(trials[0].Tokens, trials[2].Tokens) {
		return fmt.Errorf("stock token sequence changed after switching checkpoints")
	}
	result["trials"] = trials
	result["prompt_sha256"] = fmt.Sprintf("%x", sha256.Sum256(prompt))
	return json.NewEncoder(os.Stdout).Encode(result)
}

func runQwen4SharedGeneration(ctx context.Context, checkpoint qwen4checkpoint.Checkpoint, cache, prompt string, device, limit int,
	prefill qwen4PrefillConfig) (_ qwen4ShareTrial, runErr error) {
	started := time.Now()
	model, err := openQwen4ServeModel(ctx, checkpoint, cache, "tq3", "gpu", "q4", "cuda", device, 0, 1, prefill)
	if err != nil {
		return qwen4ShareTrial{}, err
	}
	defer func() { runErr = errors.Join(runErr, model.CloseDevice()) }()
	load := time.Since(started).Seconds()
	ids := model.Tokenizer.Encode(prompt)
	started = time.Now()
	var first time.Duration
	res, err := model.Decoder.Generate(ctx, ids, eos.GenerateOptions{MaxNewTokens: limit, Tokenizer: model.Tokenizer}, func(string) error {
		if first == 0 {
			first = time.Since(started)
		}
		return nil
	})
	elapsed := time.Since(started).Seconds()
	if err != nil {
		return qwen4ShareTrial{}, err
	}
	stats := model.ExpertStats().(cuda.RoutedQ4Stats)
	readouts := stats.RoutedDecodeReadoutTokens + stats.DraftBlocks + stats.DraftAcceptedTokens
	if stats.ExpertBytesUploaded != 0 || readouts != uint64(len(res.GeneratedTokens)-1) || first == 0 {
		return qwen4ShareTrial{}, fmt.Errorf("generation did not exercise the resident TQ3 decode graph")
	}
	return qwen4ShareTrial{Checkpoint: checkpoint.Model, Revision: checkpoint.Revision, LoadSeconds: load,
		FirstTextSeconds: first.Seconds(), ElapsedSeconds: elapsed, OutputTokS: float64(len(res.GeneratedTokens)) / elapsed,
		PromptTokens: len(ids), Tokens: res.GeneratedTokens, Text: res.GeneratedText, Experts: stats}, nil
}
