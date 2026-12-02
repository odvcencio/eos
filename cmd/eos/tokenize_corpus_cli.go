package main

import (
	"flag"
	"fmt"
	"os"

	eosruntime "m31labs.dev/eos/runtime"
)

func runTokenizeCorpus(args []string) error {
	fs := flag.NewFlagSet("tokenize-corpus", flag.ContinueOnError)
	fs.SetOutput(flag.CommandLine.Output())
	var corpusPaths csvStringFlag
	fs.Var(&corpusPaths, "corpus", "input corpus file, .jsonl, .jsonl.gz, or directory (repeatable or comma-separated)")
	tokenizerPath := fs.String("tokenizer", "", "trained Hugging Face tokenizer.json path (required)")
	outDir := fs.String("out-dir", "", "output directory for .etok binary token shards (required)")
	shardTokens := fs.Int64("shard-tokens", 100_000_000, "maximum tokens per .etok shard before rolling")
	maskPrompt := fs.Bool("mask-prompt", false, "write 8B/tok prompt-masked SFT/FIM shards instead of 4B/tok pretrain shards")
	workers := fs.Int("workers", 0, "parallel tokenization worker count (0 = NumCPU)")
	seed := fs.Int64("seed", 42, "seed recorded in shard header")
	jsonOut := fs.Bool("json", false, "write JSON summary")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if len(corpusPaths) == 0 || *tokenizerPath == "" || *outDir == "" {
		return fmt.Errorf("usage: eos tokenize-corpus --corpus <path[,path2]> --tokenizer <tokenizer.json> --out-dir <dir> [--shard-tokens 100000000] [--mask-prompt] [--workers N] [--json]")
	}

	rep, err := eosruntime.TokenizeCorpusToShards(eosruntime.TokenizeCorpusConfig{
		CorpusPaths:       corpusPaths,
		TokenizerPath:     *tokenizerPath,
		OutDir:            *outDir,
		MaxTokensPerShard: *shardTokens,
		MaskPrompt:        *maskPrompt,
		Workers:           *workers,
		Seed:              *seed,
	})
	if err != nil {
		return err
	}
	if *jsonOut {
		return writeJSON(os.Stdout, rep)
	}
	fmt.Printf("tokenized corpus -> %s (shards=%d tokens=%d docs=%d bytes=%d speed=%.0f tok/s elapsed=%.2fs)\n",
		rep.OutDir, rep.ShardsWritten, rep.TotalTokens, rep.TotalDocs, rep.TotalBytes, rep.TokensPerSecond, rep.ElapsedSeconds)
	return nil
}
