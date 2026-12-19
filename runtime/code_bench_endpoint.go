package eosruntime

import (
	"context"
	"fmt"
	"strings"
	"time"
)

// RunCodeBenchWithTextGenerator evaluates code-bench tasks using a text-in/text-out generator.
// Teacher-forced reference NLL is unavailable without a local decoder.
func RunCodeBenchWithTextGenerator(ctx context.Context, tok *HFBPETokenizer, opts LoopedCodeBenchOptions, modelName string, generate func(ctx context.Context, prompt string, maxNew int) (string, error)) (CodeBenchReport, *CodeExecReport, error) {
	if tok == nil {
		return CodeBenchReport{}, nil, fmt.Errorf("endpoint code benchmark requires a tokenizer")
	}
	if generate == nil {
		return CodeBenchReport{}, nil, fmt.Errorf("endpoint code benchmark requires a text generator")
	}
	if opts.UseSpeculative || opts.EnableSpeculative || loopedSpeculativeEnabled(opts.Speculative) {
		return CodeBenchReport{}, nil, fmt.Errorf("endpoint text generation does not support LoopedMoE speculative decoding")
	}
	if strings.TrimSpace(modelName) == "" {
		modelName = "text-generator"
	}

	adaptedGenerate := func(ctx context.Context, promptIDs []int32, maxNew int) (loopedBenchGenResult, error) {
		if ctx == nil {
			ctx = context.Background()
		}
		if err := ctx.Err(); err != nil {
			return loopedBenchGenResult{}, err
		}
		promptTokens := make([]int, len(promptIDs))
		for i, id := range promptIDs {
			promptTokens[i] = int(id)
		}
		prompt := loopedBenchDecode(tok, promptTokens)
		started := time.Now()
		text, err := generate(ctx, prompt, maxNew)
		elapsed := time.Since(started)
		if err != nil {
			return loopedBenchGenResult{}, err
		}
		encoded := loopedBenchEncode(tok, text)
		tokenIDs := make([]int, len(encoded))
		for i, id := range encoded {
			tokenIDs[i] = int(id)
		}
		return loopedBenchGenResult{
			TokenIDs:     tokenIDs,
			Text:         text,
			PromptTokens: len(promptIDs),
			Elapsed:      elapsed,
			FirstToken:   elapsed,
		}, nil
	}

	report, execReport, err := runMoECodeBench(ctx, tok, opts, modelName, "endpoint", adaptedGenerate, nil)
	if err != nil {
		return report, execReport, err
	}
	report.ReferenceSkipped = "endpoint text generator does not provide teacher-forced logits"
	return report, execReport, nil
}
