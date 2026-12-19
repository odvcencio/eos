package eosruntime

import (
	"context"
	"errors"
	"strings"
	"testing"
)

func codeBenchEndpointTinyTokenizer(t *testing.T) *HFBPETokenizer {
	t.Helper()
	return buildLoopedServeTestTokenizer(t)
}

func codeBenchEndpointTask(id, pkg string) CodeBenchTask {
	return CodeBenchTask{
		ID:                  id,
		Language:            "go",
		Task:                "fim_completion",
		Prefix:              "package " + pkg + "\n\nfunc Value() int {\n",
		Suffix:              "}\n",
		Reference:           "\treturn 1\n",
		RequiredSubstrings:  []string{"return 1"},
		ForbiddenSubstrings: []string{"panic("},
	}
}

func TestCodeBenchEndpointGeneratedTextUsesCodeBenchScorerAndKeepsTaskOrder(t *testing.T) {
	tok := codeBenchEndpointTinyTokenizer(t)
	generated := "\treturn 1\n"
	var prompts []string
	report, execReport, err := RunCodeBenchWithTextGenerator(context.Background(), tok, LoopedCodeBenchOptions{
		Tasks: []CodeBenchTask{
			codeBenchEndpointTask("first", "alpha"),
			codeBenchEndpointTask("second", "beta"),
		},
		MaxGenTokens: 16,
	}, "fake-endpoint", func(_ context.Context, prompt string, maxNew int) (string, error) {
		if prompt == "" {
			t.Error("generator received an empty decoded prompt")
		}
		if maxNew != 16 {
			t.Errorf("generator token limit = %d, want 16", maxNew)
		}
		prompts = append(prompts, prompt)
		return generated, nil
	})
	if err != nil {
		t.Fatalf("RunCodeBenchWithTextGenerator: %v", err)
	}
	if execReport != nil {
		t.Fatalf("unexpected execution report: %+v", execReport)
	}
	if len(prompts) != 2 {
		t.Fatalf("generator calls = %d, want 2", len(prompts))
	}
	if !strings.Contains(prompts[0], "package alpha") || !strings.Contains(prompts[1], "package beta") {
		t.Fatalf("decoded prompts did not preserve task order/content: %q", prompts)
	}
	if len(report.Tasks) != 2 {
		t.Fatalf("scored tasks = %d, want 2", len(report.Tasks))
	}
	for i, wantID := range []string{"first", "second"} {
		got := report.Tasks[i]
		if got.ID != wantID {
			t.Errorf("task %d ID = %q, want %q", i, got.ID, wantID)
		}
		if got.BaselineGenerated != generated {
			t.Errorf("task %q generated = %q, want %q", got.ID, got.BaselineGenerated, generated)
		}
		if !got.BaselineASTValid {
			t.Errorf("task %q generated text did not pass the unchanged AST scorer", got.ID)
		}
		if !got.BaselinePatternPass {
			t.Errorf("task %q generated text did not pass the unchanged pattern scorer", got.ID)
		}
	}
}

func TestCodeBenchEndpointReturnsGeneratorError(t *testing.T) {
	tok := codeBenchEndpointTinyTokenizer(t)
	wantErr := errors.New("fake endpoint unavailable")
	_, _, err := RunCodeBenchWithTextGenerator(context.Background(), tok, LoopedCodeBenchOptions{
		Tasks:        []CodeBenchTask{codeBenchEndpointTask("fails", "endpoint")},
		MaxGenTokens: 8,
	}, "fake-endpoint", func(context.Context, string, int) (string, error) {
		return "", wantErr
	})
	if !errors.Is(err, wantErr) {
		t.Fatalf("error = %v, want wrapped generator error %v", err, wantErr)
	}
}
