package glimmerserve

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	eosruntime "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/museglimmer"
)

func newTestGlimmerTokenizer(t *testing.T, extra map[string]int) *eosruntime.HFBPETokenizer {
	t.Helper()
	vocab := map[string]int{
		"X": 0, "{": 1, "}": 2, `"`: 3, ":": 4, ",": 5,
		"o": 6, "k": 7, "t": 8, "r": 9, "u": 10, "e": 11,
		"a": 12, "s": 13, "i": 14, "n": 15, " ": 16,
	}
	for k, v := range extra {
		vocab[k] = v
	}
	dir := t.TempDir()
	raw, err := json.Marshal(map[string]any{
		"version": "1.0",
		"model":   map[string]any{"type": "BPE", "vocab": vocab, "merges": []any{}},
		"added_tokens": []any{
			map[string]any{"id": 200001, "content": "<|end_of_text|>", "special": true},
			map[string]any{"id": 200007, "content": "<|eom|>", "special": true},
			map[string]any{"id": 200008, "content": "<|eot|>", "special": true},
			map[string]any{"id": 200022, "content": "<|start|>", "special": true},
			map[string]any{"id": 200023, "content": "<|message|>", "special": true},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), raw, 0o600); err != nil {
		t.Fatal(err)
	}
	tok, err := eosruntime.LoadHFBPETokenizerFromDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

func TestPostToolDirectSuppressesReasoningAndAllowsSynthesis(t *testing.T) {
	tools := []openAITool{{
		Type:     "function",
		Function: openAIToolFunction{Name: "read_file"},
	}}
	msgs := []chatMessage{
		{Role: "user", Content: "Read a.go"},
		{
			Role: "assistant",
			ToolCalls: []openAIToolCall{{
				ID:       "call_1",
				Type:     "function",
				Function: openAIToolCallFunction{Name: "read_file", Arguments: `{"path":"a.go"}`},
			}},
		},
		{Role: "tool", ToolCallID: "call_1", Name: "read_file", Content: "package main"},
	}
	tc := toolChoiceSpec{mode: "auto"}
	if !isPostToolDirect(msgs, false, tools, tc) {
		t.Fatal("expected isPostToolDirect=true")
	}
	prompt := formatChatMessagesFull(msgs, "off", tools, tc, nil)
	if !strings.HasSuffix(prompt, "<|start|>assistant") {
		t.Fatalf("expected post-tool direct prompt to end with <|start|>assistant, got tail %q", prompt[len(prompt)-60:])
	}

	// Verify router silently absorbs to=self reasoning and emits clean to=user content.
	decode := func(ids []int32) string {
		m := map[int32]string{
			1: " to=self", 2: " to=user", 10: "internal thought", 11: "final answer",
		}
		var b strings.Builder
		for _, id := range ids {
			b.WriteString(m[id])
		}
		return b.String()
	}
	router := newGlimmerStreamRouter(true, "off", tools, tc, decode, nil)
	router.routed = true
	router.inHeader = true
	router.headerPrefix = "assistant"
	router.channel = channelNone
	router.quietReasoning = true
	for _, id := range []int{1, glimmerMessage, 10, glimmerEOM, glimmerStart, 2, glimmerMessage, 11, glimmerEOT} {
		for _, ev := range router.accept(id) {
			if ev.reasoning != "" {
				t.Fatalf("unexpected leaked reasoning delta: %q", ev.reasoning)
			}
		}
	}
	router.flush()
	if router.reasoningAll.String() != "" {
		t.Fatalf("expected empty reasoningAll, got %q", router.reasoningAll.String())
	}
	if router.contentAll.String() != "final answer" {
		t.Fatalf("content = %q, want %q", router.contentAll.String(), "final answer")
	}
}

type constrainedMockEngine struct {
	tok  *eosruntime.HFBPETokenizer
	want string
}

func (m *constrainedMockEngine) Config() museglimmer.Config     { return museglimmer.DefaultGlimmer15Config() }
func (m *constrainedMockEngine) Stats() museglimmer.GenerateStats { return museglimmer.GenerateStats{} }
func (m *constrainedMockEngine) Reset()                         {}
func (m *constrainedMockEngine) ForwardToken(int) ([]float32, error) {
	return nil, nil
}
func (m *constrainedMockEngine) ForwardTokenGreedy(int) (int, error) { return 0, nil }
func (m *constrainedMockEngine) Close() error                        { return nil }
func (m *constrainedMockEngine) Generate(prompt []int, opts museglimmer.GenerateOptions) ([]int, museglimmer.GenerateStats, error) {
	if opts.Constraint == nil {
		return []int{0, glimmerEOS}, museglimmer.GenerateStats{PromptTokens: len(prompt), GeneratedTokens: 2}, nil
	}
	var gen []int
	for i := 0; i < opts.MaxTokens; i++ {
		logits := make([]float32, 20)
		// Deliberately make forbidden token "X" (id=0) the highest raw logit.
		logits[0] = 100.0
		if i < len(m.want) {
			ids := m.tok.Encode(string(m.want[i]))
			if len(ids) > 0 && int(ids[0]) < len(logits) {
				logits[ids[0]] = 50.0
			}
		}
		tokID, complete, err := opts.Constraint.Pick(logits)
		if err != nil {
			return gen, museglimmer.GenerateStats{}, err
		}
		gen = append(gen, tokID)
		if opts.OnToken != nil {
			opts.OnToken(tokID)
		}
		if complete {
			break
		}
	}
	return gen, museglimmer.GenerateStats{PromptTokens: len(prompt), GeneratedTokens: len(gen)}, nil
}

func TestResponseFormatJSONSchemaConstrainedDecoding(t *testing.T) {
	tok := newTestGlimmerTokenizer(t, nil)
	want := `{"ok":true}`
	eng := &constrainedMockEngine{tok: tok, want: want}
	mux := NewServeMux("muse-glimmer-1.5-30b-nvfp4", eng, tok)

	reqBody := `{
		"model":"muse-glimmer-1.5-30b-nvfp4",
		"messages":[{"role":"user","content":"return ok"}],
		"response_format":{
			"type":"json_schema",
			"json_schema":{
				"name":"ok_schema",
				"schema":{
					"type":"object",
					"properties":{"ok":{"type":"boolean"}},
					"required":["ok"],
					"additionalProperties":false
				}
			}
		}
	}`
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(reqBody)))
	if rec.Code != 200 {
		t.Fatalf("status=%d body=%s", rec.Code, rec.Body.String())
	}
	var resp struct {
		Choices []struct {
			FinishReason string `json:"finish_reason"`
			Message      struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	if len(resp.Choices) != 1 || resp.Choices[0].Message.Content != want || resp.Choices[0].FinishReason != "stop" {
		t.Fatalf("unexpected response: %+v", resp.Choices)
	}

	// Invalid json_schema must return HTTP 400.
	badBody := `{"model":"muse-glimmer-1.5-30b-nvfp4","messages":[{"role":"user","content":"x"}],"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"string"}}}}`
	rec = httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(badBody)))
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("invalid json_schema status=%d, want 400", rec.Code)
	}
}
