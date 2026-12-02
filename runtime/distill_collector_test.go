package eosruntime

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestDistillCollectorConcurrentCompletionsAndLogprobs(t *testing.T) {
	dir := t.TempDir()
	promptsPath := filepath.Join(dir, "prompts.jsonl")
	outPath := filepath.Join(dir, "distill.jsonl")

	var lines []string
	for i := 0; i < 8; i++ {
		rec := map[string]any{
			"repo":       "demo/repo",
			"file":       fmt.Sprintf("f%d.go", i),
			"language":   "go",
			"repo_ctx":   "// package mathutil",
			"fim_prefix": fmt.Sprintf("package mathutil\n\nfunc fn%d(x int) int {\n\t", i),
			"fim_suffix": "\n}\n",
		}
		b, _ := json.Marshal(rec)
		lines = append(lines, string(b))
	}
	if err := os.WriteFile(promptsPath, []byte(strings.Join(lines, "\n")+"\n"), 0o644); err != nil {
		t.Fatalf("write prompts: %v", err)
	}

	var reqCount atomic.Int64
	var authSaw atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/completions" {
			http.Error(w, "unexpected path "+r.URL.Path, http.StatusNotFound)
			return
		}
		if r.Header.Get("Authorization") == "Bearer env-secret-key" {
			authSaw.Add(1)
		}
		var req struct {
			Model       string  `json:"model"`
			Prompt      string  `json:"prompt"`
			MaxTokens   int     `json:"max_tokens"`
			Temperature float64 `json:"temperature"`
			Logprobs    int     `json:"logprobs"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if req.Model != "thinkingmachines/Inkling-2-Mini" {
			http.Error(w, "unexpected model "+req.Model, http.StatusBadRequest)
			return
		}
		if req.Logprobs != 3 {
			http.Error(w, fmt.Sprintf("expected logprobs=3 got %d", req.Logprobs), http.StatusBadRequest)
			return
		}
		reqCount.Add(1)
		resp := map[string]any{
			"choices": []map[string]any{
				{
					"text": "return x + 1",
					"logprobs": map[string]any{
						"tokens":         []string{"return", " x"},
						"token_logprobs": []float64{-0.05, -0.10},
						"top_logprobs": []map[string]float64{
							{"return": -0.05, "if": -3.1, "var": -4.2},
							{" x": -0.10, " 0": -2.4, " 1": -3.5},
						},
					},
				},
			},
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer srv.Close()

	t.Setenv("EOS_TEACHER_API_KEY", "env-secret-key")
	rep, err := CollectTeacherDistillation(context.Background(), DistillCollectConfig{
		PromptsPath: promptsPath,
		OutputPath:  outPath,
		Endpoint:    srv.URL,
		Model:       "thinkingmachines/Inkling-2-Mini",
		Mode:        DistillModeFIM,
		Workers:     4,
		TopLogprobs: 3,
		MaxTokens:   64,
		VerifyAST:   true,
	})
	if err != nil {
		t.Fatalf("CollectTeacherDistillation: %v", err)
	}
	if rep.TotalPrompts != 8 || rep.Collected != 8 || rep.RejectedAST != 0 || rep.FailedRequests != 0 {
		t.Fatalf("unexpected report: %+v", rep)
	}
	if reqCount.Load() != 8 || authSaw.Load() != 8 {
		t.Fatalf("reqCount=%d authSaw=%d want 8/8", reqCount.Load(), authSaw.Load())
	}

	// Verify emitted JSONL fields and top_logprobs sorting.
	records := readDistillRecordsForTest(t, outPath)
	if len(records) != 8 {
		t.Fatalf("got %d records want 8", len(records))
	}
	for _, rec := range records {
		if !rec.ASTValid {
			t.Fatalf("expected ASTValid=true for %+v", rec)
		}
		if rec.TeacherModel != "thinkingmachines/Inkling-2-Mini" {
			t.Fatalf("unexpected teacher_model %q", rec.TeacherModel)
		}
		if rec.FIMMiddle != "return x + 1" || rec.Completion != "return x + 1" {
			t.Fatalf("unexpected completion/fim_middle: %+v", rec)
		}
		if !strings.Contains(rec.Text, "<|fim_middle|>return x + 1") {
			t.Fatalf("unexpected text for train-lm: %q", rec.Text)
		}
		if len(rec.TopLogprobs) != 2 || len(rec.TopLogprobs[0].TopLogprobs) != 3 {
			t.Fatalf("unexpected top_logprobs: %+v", rec.TopLogprobs)
		}
		if rec.TopLogprobs[0].TopLogprobs[0].Token != "return" || rec.TopLogprobs[0].TopLogprobs[0].Logprob != -0.05 {
			t.Fatalf("expected descending sorted top_logprobs, got %+v", rec.TopLogprobs[0].TopLogprobs)
		}
	}

	// Verify full compatibility with eos train-lm corpus loader.
	samples, err := LoadCorpusSamples([]string{outPath})
	if err != nil {
		t.Fatalf("LoadCorpusSamples: %v", err)
	}
	if len(samples) != 8 {
		t.Fatalf("LoadCorpusSamples len=%d want 8", len(samples))
	}
}

func TestDistillCollectorASTVerificationRejectsBrokenSyntax(t *testing.T) {
	dir := t.TempDir()
	promptsPath := filepath.Join(dir, "prompts.jsonl")
	outPath := filepath.Join(dir, "verified.jsonl")

	inputs := []map[string]any{
		{
			"language":   "go",
			"file":       "good.go",
			"fim_prefix": "package p\n\nfunc add(a, b int) int {\n\t",
			"fim_suffix": "\n}\n",
		},
		{
			"language":   "go",
			"file":       "bad.go",
			"fim_prefix": "package p\n\nfunc sub(a, b int) int {\n\t",
			"fim_suffix": "\n}\n",
		},
		{
			"language":   "python",
			"file":       "good.py",
			"fim_prefix": "def mul(a, b):\n    ",
			"fim_suffix": "\n",
		},
		{
			"language":   "unknownlang",
			"file":       "notes.unknownext",
			"fim_prefix": "Title\n\n",
			"fim_suffix": "\n",
		},
	}
	var rawLines []string
	for _, in := range inputs {
		b, _ := json.Marshal(in)
		rawLines = append(rawLines, string(b))
	}
	if err := os.WriteFile(promptsPath, []byte(strings.Join(rawLines, "\n")+"\n"), 0o644); err != nil {
		t.Fatalf("write prompts: %v", err)
	}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Prompt string `json:"prompt"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)

		text := "return a + b"
		switch {
		case strings.Contains(req.Prompt, "func sub("):
			text = "return a - (" // intentionally broken Go syntax
		case strings.Contains(req.Prompt, "def mul("):
			text = "return a * b"
		case strings.Contains(req.Prompt, "Title"):
			text = "Some prose documentation."
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{{"text": text}},
		})
	}))
	defer srv.Close()

	rep, err := CollectTeacherDistillation(context.Background(), DistillCollectConfig{
		PromptsPath: promptsPath,
		OutputPath:  outPath,
		Endpoint:    srv.URL + "/v1/completions",
		Model:       "inkling-2-mini",
		Mode:        DistillModeFIM,
		Workers:     2,
		VerifyAST:   true,
	})
	if err != nil {
		t.Fatalf("CollectTeacherDistillation: %v", err)
	}
	if rep.TotalPrompts != 4 || rep.Collected != 3 || rep.RejectedAST != 1 {
		t.Fatalf("expected 3 collected + 1 AST rejected, got %+v", rep)
	}

	records := readDistillRecordsForTest(t, outPath)
	if len(records) != 3 {
		t.Fatalf("expected 3 records in output, got %d", len(records))
	}
	astByFile := map[string]bool{}
	for _, rec := range records {
		if rec.File == "bad.go" {
			t.Fatalf("broken syntax record bad.go should have been rejected")
		}
		astByFile[rec.File] = rec.ASTValid
	}
	if !astByFile["good.go"] || !astByFile["good.py"] {
		t.Fatalf("expected Go and Python records to have ast_valid=true, got %+v", astByFile)
	}
	if astByFile["notes.unknownext"] {
		t.Fatalf("expected unsupported language to have ast_valid=false")
	}
}

func TestDistillCollectorResumeDedupAndRetries(t *testing.T) {
	dir := t.TempDir()
	promptsPath := filepath.Join(dir, "prompts.jsonl")
	outPath := filepath.Join(dir, "resume.jsonl")

	writePrompts := func(items []string) {
		var lines []string
		for _, p := range items {
			b, _ := json.Marshal(map[string]any{"prompt": p, "language": "go"})
			lines = append(lines, string(b))
		}
		if err := os.WriteFile(promptsPath, []byte(strings.Join(lines, "\n")+"\n"), 0o644); err != nil {
			t.Fatalf("write prompts: %v", err)
		}
	}

	var mu sync.Mutex
	seenPrompts := map[string]int{}
	attempts := map[string]int{}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Messages []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		userPrompt := req.Messages[len(req.Messages)-1].Content

		mu.Lock()
		attempts[userPrompt]++
		n := attempts[userPrompt]
		mu.Unlock()

		// Simulate transient 429 on first attempt of prompt-3.
		if userPrompt == "prompt-3" && n == 1 {
			http.Error(w, "rate limited", http.StatusTooManyRequests)
			return
		}

		mu.Lock()
		seenPrompts[userPrompt]++
		mu.Unlock()

		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{
				{
					"message": map[string]string{
						"content": "```go\npackage main\nfunc f() int { return 1 }\n```",
					},
					"logprobs": map[string]any{
						"content": []map[string]any{
							{
								"token":   "package",
								"logprob": -0.02,
								"top_logprobs": []map[string]any{
									{"token": "package", "logprob": -0.02},
									{"token": "func", "logprob": -4.0},
								},
							},
						},
					},
				},
			},
		})
	}))
	defer srv.Close()

	// Run 1: collect prompt-1 and prompt-2 via chat completions (instruct mode).
	writePrompts([]string{"prompt-1", "prompt-2"})
	rep1, err := CollectTeacherDistillation(context.Background(), DistillCollectConfig{
		PromptsPath:  promptsPath,
		OutputPath:   outPath,
		Endpoint:     srv.URL,
		Model:        "thinkingmachines/Inkling-2-Mini",
		Mode:         DistillModeInstruct,
		SystemPrompt: "Return Go code.",
		Workers:      2,
		TopLogprobs:  2,
		VerifyAST:    true,
		Resume:       false,
		MaxRetries:   2,
	})
	if err != nil {
		t.Fatalf("run1: %v", err)
	}
	if rep1.Collected != 2 || rep1.SkippedResume != 0 {
		t.Fatalf("run1 unexpected report: %+v", rep1)
	}

	// Run 2: resume with prompt-1, prompt-2 (already collected), duplicate prompt-3, and prompt-4.
	writePrompts([]string{"prompt-1", "prompt-2", "prompt-3", "prompt-3", "prompt-4"})
	rep2, err := CollectTeacherDistillation(context.Background(), DistillCollectConfig{
		PromptsPath:  promptsPath,
		OutputPath:   outPath,
		Endpoint:     srv.URL + "/v1/chat/completions",
		Model:        "thinkingmachines/Inkling-2-Mini",
		Mode:         DistillModeInstruct,
		Workers:      2,
		TopLogprobs:  2,
		VerifyAST:    true,
		Resume:       true,
		MaxRetries:   2,
		RequestTimeout: 5 * time.Second,
	})
	if err != nil {
		t.Fatalf("run2: %v", err)
	}
	if rep2.TotalPrompts != 5 || rep2.SkippedResume != 3 || rep2.Collected != 2 || rep2.FailedRequests != 0 {
		t.Fatalf("run2 unexpected report: %+v", rep2)
	}

	for _, p := range []string{"prompt-1", "prompt-2", "prompt-3", "prompt-4"} {
		if seenPrompts[p] != 1 {
			t.Fatalf("expected prompt %q served exactly once across resume, got %d", p, seenPrompts[p])
		}
	}

	records := readDistillRecordsForTest(t, outPath)
	if len(records) != 4 {
		t.Fatalf("expected 4 total records after resume, got %d", len(records))
	}
	for _, rec := range records {
		if !rec.ASTValid {
			t.Fatalf("expected instruct fenced Go block to pass AST verification: %+v", rec)
		}
		if len(rec.TopLogprobs) != 1 || rec.TopLogprobs[0].Token != "package" {
			t.Fatalf("expected chat logprobs captured, got %+v", rec.TopLogprobs)
		}
	}
}

func readDistillRecordsForTest(t *testing.T, path string) []DistillRecord {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatalf("open %q: %v", path, err)
	}
	defer f.Close()

	var out []DistillRecord
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 64*1024), 8*1024*1024)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		var rec DistillRecord
		if err := json.Unmarshal([]byte(line), &rec); err != nil {
			t.Fatalf("unmarshal record %q: %v", line, err)
		}
		out = append(out, rec)
	}
	if err := scanner.Err(); err != nil {
		t.Fatalf("scan %q: %v", path, err)
	}
	return out
}

func TestDistillCollectorChatFIMCleaning(t *testing.T) {
	dir := t.TempDir()
	promptsPath := filepath.Join(dir, "fim_prompts.jsonl")
	outPath := filepath.Join(dir, "fim_distill.jsonl")

	rec := map[string]any{
		"repo":       "demo/app",
		"file":       "load.go",
		"language":   "go",
		"task":       "return wrapped fmt.Errorf on read failure",
		"repo_ctx":   "package cfg",
		"fim_prefix": "package cfg\nimport (\n\t\"fmt\"\n\t\"os\"\n)\nfunc load(p string) ([]byte, error) {\n\tb, err := os.ReadFile(p)\n\tif err != nil {\n",
		"fim_suffix": "\treturn b, nil\n}\n",
	}
	rawPrompt, _ := json.Marshal(rec)
	if err := os.WriteFile(promptsPath, append(rawPrompt, '\n'), 0o644); err != nil {
		t.Fatalf("write fim prompt: %v", err)
	}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			http.Error(w, "unexpected path "+r.URL.Path, http.StatusNotFound)
			return
		}
		var req struct {
			Messages []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if len(req.Messages) != 2 || !strings.Contains(req.Messages[1].Content, "<FILL_HERE>") || !strings.Contains(req.Messages[1].Content, "return wrapped fmt.Errorf") {
			http.Error(w, "missing formatted chat FIM prompt", http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{
				{
					"message": map[string]string{
						"content": "<think>wrap with %w</think>\n```go\n\t\treturn nil, fmt.Errorf(\"read %q: %w\", p, err)\n\t}\n```",
					},
				},
			},
		})
	}))
	defer srv.Close()

	rep, err := CollectTeacherDistillation(context.Background(), DistillCollectConfig{
		PromptsPath: promptsPath,
		OutputPath:  outPath,
		Endpoint:    srv.URL + "/v1/chat/completions",
		Model:       "thinkingmachines/Inkling-2-Mini",
		Mode:        DistillModeFIM,
		VerifyAST:   true,
	})
	if err != nil {
		t.Fatalf("CollectTeacherDistillation chat FIM: %v", err)
	}
	if rep.Collected != 1 || rep.RejectedAST != 0 || rep.FailedRequests != 0 {
		t.Fatalf("unexpected report: %+v", rep)
	}

	records := readDistillRecordsForTest(t, outPath)
	if len(records) != 1 {
		t.Fatalf("got %d records want 1", len(records))
	}
	got := records[0]
	if !got.ASTValid {
		t.Fatalf("expected ASTValid=true after cleaning <think> and markdown fence, got %+v", got)
	}
	if got.Task != "return wrapped fmt.Errorf on read failure" {
		t.Fatalf("expected task preserved in FIM distill record, got %q", got.Task)
	}
	if strings.Contains(got.FIMMiddle, "<think>") || strings.Contains(got.FIMMiddle, "```") {
		t.Fatalf("expected cleaned completion without <think>/fences, got %q", got.FIMMiddle)
	}
}
