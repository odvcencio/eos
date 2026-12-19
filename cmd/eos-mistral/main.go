// Command eos-mistral inspects native checkpoints and runs Small 4 text token IDs.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"m31labs.dev/eos/runtime/mistral"
)

func run(args []string) error {
	flags := flag.NewFlagSet("eos-mistral", flag.ContinueOnError)
	dir := flags.String("model", "", "local checkpoint directory containing params.json")
	context := flags.Uint64("context", 4096, "tokens per sequence")
	batch := flags.Uint64("batch", 1, "concurrent sequences")
	width := flags.Uint64("cache-bytes", 2, "hypothetical bytes per cache element")
	tokens := flags.String("tokens", "", "comma-separated prompt token IDs for Small 4 CPU reference decoding")
	cache := flags.Uint64("expert-cache-mib", 0, "packed Small 4 CPU expert payload budget in MiB (zero streams weights)")
	generate := flags.Int("generate", 1, "greedy tokens to predict with -tokens")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if *dir == "" || flags.NArg() != 0 {
		return fmt.Errorf("provide -model with a local checkpoint directory")
	}
	c, err := mistral.ReadConfigFile(filepath.Join(*dir, "params.json"))
	if err != nil {
		return err
	}
	if *tokens != "" {
		if *batch != 1 {
			return fmt.Errorf("reference decoding requires -batch 1")
		}
		return generateTokens(*dir, c, *tokens, *generate, *context, *cache)
	}
	flags.Visit(func(f *flag.Flag) {
		if f.Name == "generate" || f.Name == "expert-cache-mib" {
			err = fmt.Errorf("-%s requires -tokens", f.Name)
		}
	})
	if err != nil {
		return err
	}
	estimate, err := c.EstimateCache(*context, *batch, *width)
	if err != nil {
		return err
	}
	var weightBytes *uint64
	f, err := os.Open(filepath.Join(*dir, "consolidated.safetensors.index.json"))
	if os.IsNotExist(err) {
		f, err = os.Open(filepath.Join(*dir, "model.safetensors.index.json"))
	}
	if err == nil {
		defer f.Close()
		n, err := mistral.ReadWeightBytes(f)
		if err != nil {
			return err
		}
		weightBytes = &n
	} else if !os.IsNotExist(err) {
		return err
	}
	result := struct {
		Estimate    mistral.Estimate `json:"estimate"`
		Config      mistral.Config   `json:"config"`
		WeightBytes *uint64          `json:"index_tensor_payload_bytes,omitempty"`
		MaxContext  uint64           `json:"model_max_context"`
		Notes       []string         `json:"notes"`
	}{
		Estimate: estimate, Config: c, WeightBytes: weightBytes, MaxContext: c.MaxContext,
		Notes: []string{
			"Cache estimate excludes weights, scales, padding, indexer cache, GDP state, MTP, vision and workspace.",
			"Sparse attention top-k does not bound retained cache length.",
			"Index size is declared tensor payload, not resident memory. No shard or inference validation is performed.",
			"Quantization fields are declarations; tensor formats have not been checked.",
		},
	}
	return json.NewEncoder(os.Stdout).Encode(result)
}

func promptIDs(prompt string, n int, vocab, limit uint64) ([]int, error) {
	fields := strings.Split(prompt, ",")
	if n <= 0 || uint64(n) > limit || uint64(len(fields)) > limit-uint64(n) {
		return nil, fmt.Errorf("prompt and positive generation count must fit context")
	}
	ids := make([]int, len(fields))
	for i, f := range fields {
		id, err := strconv.Atoi(strings.TrimSpace(f))
		if err != nil || id < 0 || uint64(id) >= vocab {
			return nil, fmt.Errorf("invalid token at position %d", i)
		}
		ids[i] = id
	}
	return ids, nil
}

func generateTokens(dir string, c mistral.Config, prompt string, n int, limit, cache uint64) error {
	if c.Pattern != "" {
		return fmt.Errorf("reference decoding supports Small 4 MLA text checkpoints only")
	}
	ids, err := promptIDs(prompt, n, c.VocabSize, min(limit, c.MaxContext))
	if err != nil {
		return err
	}
	weights, err := mistral.OpenWeights(dir)
	if err != nil {
		return err
	}
	defer weights.Close()
	dec, err := mistral.NewDecoder(c, weights, len(ids)+n-1)
	if err != nil {
		return err
	}
	if cache > ^uint64(0)>>20 {
		return fmt.Errorf("expert cache budget overflow")
	}
	if err := dec.EnableExpertCache(cache << 20); err != nil {
		return err
	}
	result := struct {
		Cache        *mistral.ExpertCacheStats `json:"expert_cache,omitempty"`
		Backend      string                    `json:"backend"`
		PromptTokens int                       `json:"prompt_tokens"`
		Generated    []int                     `json:"token_ids"`
		Seconds      float64                   `json:"inference_seconds"`
	}{Backend: "cpu-reference", PromptTokens: len(ids)}
	start := time.Now()
	var logits []float32
	for _, id := range ids {
		logits, err = dec.Step(id)
		if err != nil {
			return err
		}
	}
	for {
		best := 0
		for i, v := range logits {
			if v > logits[best] {
				best = i
			}
		}
		result.Generated = append(result.Generated, best)
		if len(result.Generated) == n {
			break
		}
		logits, err = dec.Step(best)
		if err != nil {
			return err
		}
	}
	result.Cache = dec.ExpertCacheStats()
	result.Seconds = time.Since(start).Seconds()
	return json.NewEncoder(os.Stdout).Encode(result)
}

func main() {
	if err := run(os.Args[1:]); err != nil {
		if err == flag.ErrHelp {
			return
		}
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
