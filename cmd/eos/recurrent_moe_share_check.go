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

	"m31labs.dev/eos/internal/moecheckpoint"
	eos "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backends/cuda"
)

type recurrentMoEShareTrial struct {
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

func runRecurrentMoEShareCheck(ctx context.Context, args []string, legacyQwen bool) (runErr error) {
	fs := flag.NewFlagSet("recurrent-moe share-check", flag.ContinueOnError)
	stockCache := fs.String("stock-cache", "", "cache root for the stock RecurrentMoE checkpoint")
	altCache := fs.String("obliterated-cache", "", "cache root for the alternate RecurrentMoE checkpoint")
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
		return fmt.Errorf("usage: eos recurrent-moe share-check --stock-cache PATH --obliterated-cache PATH [--plan | --prompt-file PATH]")
	}
	if legacyQwen {
		stock, _ := legacyQwenCheckpoint("stock")
		alt, _ := legacyQwenCheckpoint("obliterated")
		*stockCache = legacyQwenDir(*stockCache, stock.Revision)
		*altCache = legacyQwenDir(*altCache, alt.Revision)
	}
	a, err := moecheckpoint.OpenRecurrent(ctx, moecheckpoint.OpenOptions{Dir: *stockCache})
	if err != nil {
		return err
	}
	b, err := moecheckpoint.OpenRecurrent(ctx, moecheckpoint.OpenOptions{Dir: *altCache})
	if err != nil {
		return err
	}
	started := time.Now()
	digests, err := moecheckpoint.SharedTQ3Banks(ctx, a, b)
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
	prefill := recurrentMoEPrefillConfig{block: *preBlock, delta: "cuda", residual: "cuda", indexed: "cuda", decode: "cuda",
		shared: "cuda", router: "cuda", routerDecode: "cuda", resident: "cuda", decodeGraph: true, deviceReadout: true,
		promptLookup: *promptLookup, bankPool: pool}
	var trials []recurrentMoEShareTrial
	for i, lane := range []struct {
		openOpts moecheckpoint.OpenOptions
		model    string
		revision string
	}{
		{moecheckpoint.OpenOptions{Dir: *stockCache}, a.Model, a.Revision},
		{moecheckpoint.OpenOptions{Dir: *altCache}, b.Model, b.Revision},
		{moecheckpoint.OpenOptions{Dir: *stockCache}, a.Model, a.Revision},
	} {
		trial, err := runRecurrentMoESharedGeneration(ctx, lane.openOpts, string(prompt), *device, *limit, prefill)
		if err != nil {
			return err
		}
		if lane.model != "" {
			trial.Checkpoint = lane.model
		}
		if lane.revision != "" {
			trial.Revision = lane.revision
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
		return fmt.Errorf("first checkpoint token sequence changed after switching checkpoints")
	}
	result["trials"] = trials
	result["prompt_sha256"] = fmt.Sprintf("%x", sha256.Sum256(prompt))
	return json.NewEncoder(os.Stdout).Encode(result)
}

func runRecurrentMoESharedGeneration(ctx context.Context, openOpts moecheckpoint.OpenOptions, prompt string, device, limit int,
	prefill recurrentMoEPrefillConfig) (_ recurrentMoEShareTrial, runErr error) {
	started := time.Now()
	model, err := openRecurrentMoEServeModel(ctx, openOpts, "", "tq3", "gpu", "q4", "cuda", device, 0, 1, prefill)
	if err != nil {
		return recurrentMoEShareTrial{}, err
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
		return recurrentMoEShareTrial{}, err
	}
	stats := model.ExpertStats().(cuda.RoutedQ4Stats)
	readouts := stats.RoutedDecodeReadoutTokens + stats.DraftBlocks + stats.DraftAcceptedTokens
	if stats.ExpertBytesUploaded != 0 || readouts != uint64(len(res.GeneratedTokens)-1) || first == 0 {
		return recurrentMoEShareTrial{}, fmt.Errorf("generation did not exercise the resident TQ3 decode graph")
	}
	return recurrentMoEShareTrial{Checkpoint: model.Name, Revision: openOpts.Revision, LoadSeconds: load,
		FirstTextSeconds: first.Seconds(), ElapsedSeconds: elapsed, OutputTokS: float64(len(res.GeneratedTokens)) / elapsed,
		PromptTokens: len(ids), Tokens: res.GeneratedTokens, Text: res.GeneratedText, Experts: stats}, nil
}
