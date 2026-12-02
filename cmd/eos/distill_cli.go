package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"strings"
	"time"

	eosruntime "m31labs.dev/eos/runtime"
)

func runDistillCollect(args []string) error {
	fs := flag.NewFlagSet("distill-collect", flag.ContinueOnError)
	fs.SetOutput(flag.CommandLine.Output())
	promptsPath := fs.String("prompts", "", "input prompts JSONL (ASTFIMRecord, edit, or {\"prompt\":...}) or text file")
	outPath := fs.String("out", "", "output JSONL path compatible with eos train-lm")
	endpoint := fs.String("endpoint", "http://127.0.0.1:8000/v1/completions", "OpenAI-compatible endpoint URL or base URL")
	endpointMode := fs.String("endpoint-mode", "auto", "OpenAI endpoint mode: auto, completions, or chat")
	apiKey := fs.String("api-key", "", "optional Bearer API key (falls back to EOS_TEACHER_API_KEY env var)")
	model := fs.String("model", "thinkingmachines/Inkling-2-Mini", "teacher model identifier")
	mode := fs.String("mode", eosruntime.DistillModeFIM, "collection mode: fim, instruct, or edit")
	systemPrompt := fs.String("system-prompt", "", "optional system prompt when using chat completions")
	workers := fs.Int("workers", 4, "concurrent worker goroutines")
	topLogprobs := fs.Int("top-logprobs", 0, "request top-K token logprobs from the teacher endpoint (0 disables)")
	maxTokens := fs.Int("max-tokens", 512, "maximum tokens to generate per prompt")
	temperature := fs.Float64("temperature", 0.0, "sampling temperature")
	var stopSeqs csvStringFlag
	fs.Var(&stopSeqs, "stop", "optional stop sequence (repeatable or comma-separated)")
	verifyAST := fs.Bool("verify-ast", false, "verify Prefix+completion+Suffix syntax with tree-sitter AST when language is known")
	resume := fs.Bool("resume", false, "deduplicate against existing output JSONL via prompt SHA-256 and append")
	maxPrompts := fs.Int("max-prompts", 0, "optional cap on number of prompts processed (0 = all)")
	timeoutSec := fs.Int("timeout-sec", 120, "per-request HTTP timeout in seconds")
	retries := fs.Int("retries", 2, "retries on transient 429/5xx teacher HTTP errors")
	jsonOut := fs.Bool("json", false, "write JSON summary report")

	if err := fs.Parse(args); err != nil {
		return err
	}
	if strings.TrimSpace(*promptsPath) == "" || strings.TrimSpace(*outPath) == "" {
		return fmt.Errorf("usage: eos distill-collect --prompts <prompts.jsonl> --out <distill.jsonl> [--endpoint http://127.0.0.1:8000/v1/completions] [--model thinkingmachines/Inkling-2-Mini] [--mode fim|instruct|edit] [--workers 4] [--top-logprobs 0] [--max-tokens 512] [--temperature 0] [--verify-ast] [--resume] [--json]")
	}

	rep, err := eosruntime.CollectTeacherDistillation(context.Background(), eosruntime.DistillCollectConfig{
		PromptsPath:    *promptsPath,
		OutputPath:     *outPath,
		Endpoint:       *endpoint,
		EndpointMode:   *endpointMode,
		APIKey:         *apiKey,
		Model:          *model,
		Mode:           *mode,
		SystemPrompt:   *systemPrompt,
		Workers:        *workers,
		TopLogprobs:    *topLogprobs,
		MaxTokens:      *maxTokens,
		Temperature:    *temperature,
		Stop:           stopSeqs,
		VerifyAST:      *verifyAST,
		Resume:         *resume,
		MaxPrompts:     *maxPrompts,
		RequestTimeout: time.Duration(*timeoutSec) * time.Second,
		MaxRetries:     *retries,
	})
	if err != nil {
		return err
	}

	if *jsonOut {
		return writeJSON(os.Stdout, rep)
	}
	fmt.Printf("distill-collect -> %s (mode=%s model=%s total=%d collected=%d skipped_resume=%d rejected_ast=%d failed=%d elapsed=%.2fs)\n",
		rep.OutputPath, rep.Mode, rep.Model, rep.TotalPrompts, rep.Collected, rep.SkippedResume, rep.RejectedAST, rep.FailedRequests, rep.ElapsedSeconds)
	return nil
}
