// Command eos-mistral inspects a local native Mistral checkpoint.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"

	"m31labs.dev/eos/runtime/mistral"
)

func run(args []string) error {
	flags := flag.NewFlagSet("eos-mistral", flag.ContinueOnError)
	dir := flags.String("model", "", "local checkpoint directory containing params.json")
	context := flags.Uint64("context", 4096, "tokens per sequence")
	batch := flags.Uint64("batch", 1, "concurrent sequences")
	width := flags.Uint64("cache-bytes", 2, "hypothetical bytes per cache element")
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

func main() {
	if err := run(os.Args[1:]); err != nil {
		if err == flag.ErrHelp {
			return
		}
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
