package main

import (
	"bytes"
	"context"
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

func TestBudgetJSON(t *testing.T) {
	var out, errBuf bytes.Buffer
	code := run([]string{"budget", "--ctx", "131072", "--kv-bits", "4", "--offload-embeds", "--json"}, &out, &errBuf)
	if code != 0 {
		t.Fatalf("budget exit %d: %s", code, errBuf.String())
	}
	var b museglimmer.MemoryBudget
	if err := json.Unmarshal(out.Bytes(), &b); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if b.ContextLen != 131072 || b.FullKVBits != 4 || !b.OffloadEmbeds || b.IncludeVisionOnGPU {
		t.Fatalf("unexpected budget: %+v", b)
	}
	if b.TotalGPUGiB <= 0 || b.EstSoloTokPerSec5070Ti <= 0 {
		t.Fatalf("expected positive budget metrics: %+v", b)
	}
}

func TestInspectJSON(t *testing.T) {
	dir := t.TempDir()
	cfgBytes, err := json.Marshal(museglimmer.DefaultGlimmer15Config())
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfgBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	idx := `{"metadata":{"total_size":17401429896},"weight_map":{"model.language_model.layers.0.mlp.gate_proj.weight_scale":"model-00001.safetensors","model.vision_tower.layers.0.attn.q_proj.weight":"model-00002.safetensors"}}`
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), []byte(idx), 0o644); err != nil {
		t.Fatal(err)
	}
	var out, errBuf bytes.Buffer
	code := run([]string{"inspect", dir, "--ctx", "65536", "--kv-bits", "4", "--json"}, &out, &errBuf)
	if code != 0 {
		t.Fatalf("inspect exit %d: %s", code, errBuf.String())
	}
	var parsed inspectOutput
	if err := json.Unmarshal(out.Bytes(), &parsed); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if parsed.Summary.ShardCount != 2 || parsed.Summary.VisionTensors != 1 || parsed.Summary.TextNVFP4Tensors != 1 {
		t.Fatalf("unexpected summary: %+v", parsed.Summary)
	}
}

func TestDemoJSONAndInvalidSubcommand(t *testing.T) {
	var out, errBuf bytes.Buffer
	code := run([]string{"demo", "--json"}, &out, &errBuf)
	if code != 0 {
		t.Fatalf("demo exit %d: %s", code, errBuf.String())
	}
	var d demoOutput
	if err := json.Unmarshal(out.Bytes(), &d); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if d.VisualTokens != 4 || d.PromptLen != 7 || !d.SnapshotExact || !d.LosslessMatch || d.Q4VsFP32Cosine < 0.95 {
		t.Fatalf("unexpected demo output: %+v", d)
	}

	out.Reset()
	errBuf.Reset()
	if code := run([]string{"bogus"}, &out, &errBuf); code != 2 {
		t.Fatalf("expected exit 2 for bogus subcommand, got %d", code)
	}
}

func TestPlanJSON(t *testing.T) {
	var out, errBuf bytes.Buffer
	code := run([]string{"plan", "--vram-gb", "13.0", "--ctx", "131072", "--kv-bits", "4", "--json"}, &out, &errBuf)
	if code != 0 {
		t.Fatalf("plan exit %d: %s", code, errBuf.String())
	}
	var parsed planOutput
	if err := json.Unmarshal(out.Bytes(), &parsed); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if parsed.Plan.GPULayers+parsed.Plan.CPULayers != 52 || parsed.Plan.GPUUsedGiB > 13.0 {
		t.Fatalf("unexpected plan: %+v", parsed.Plan)
	}
}

func TestPlanAndNilEngineServeMux(t *testing.T) {
	var out, errBuf bytes.Buffer
	if code := run([]string{"plan", "--vram-gb", "13.0", "--json"}, &out, &errBuf); code != 0 {
		t.Fatalf("plan exit %d: %s", code, errBuf.String())
	}
	var parsed planOutput
	if err := json.Unmarshal(out.Bytes(), &parsed); err != nil {
		t.Fatalf("unmarshal plan: %v", err)
	}
	if parsed.Plan.GPULayers+parsed.Plan.CPULayers != 52 {
		t.Fatalf("unexpected plan: %+v", parsed.Plan)
	}
	mux := newServeMux("test-model", nil, nil)
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("nil-engine mux health check: %d %s", rec.Code, rec.Body.String())
	}
}

func TestChatFormatAndServeEndpoints(t *testing.T) {
	got := formatChatPrompt("hi")
	if !strings.Contains(got, "<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs") {
		t.Fatalf("missing system header: %q", got)
	}
	if !strings.Contains(got, "Reasoning strength: 8.") || !strings.HasSuffix(got, "<|eot|><|start|>user<|message|>hi<|eot|><|start|>assistant to=self<|message|><|eom|><|start|>assistant to=user<|message|>") {
		t.Fatalf("unexpected chat template: %q", got)
	}
	rGot := formatChatMessagesWithReasoning([]chatMessage{{Role: "user", Content: "hi"}}, "high")
	if !strings.Contains(rGot, "Reasoning strength: 256.") || !strings.HasSuffix(rGot, "<|eot|><|start|>assistant") {
		t.Fatalf("unexpected reasoning template: %q", rGot)
	}
	offGot := formatChatMessagesWithReasoning([]chatMessage{{Role: "user", Content: "Say hi."}}, "off")
	if !strings.HasSuffix(offGot, "<|eot|><|start|>user<|message|>Say hi.<|eot|><|start|>assistant to=self<|message|><|eom|><|start|>assistant to=user<|message|>") {
		t.Fatalf("unexpected direct-mode template: %q", offGot)
	}
	mux := newServeMux("test-model", nil, nil)
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"ok":true`) {
		t.Fatalf("/healthz unexpected: %d %s", rec.Code, rec.Body.String())
	}
	rec = httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"test-model"`) || !strings.Contains(rec.Body.String(), `"test-model-think"`) {
		t.Fatalf("/v1/models unexpected: %d %s", rec.Code, rec.Body.String())
	}
}

type captureMockEngine struct {
	lastOpts museglimmer.GenerateOptions
	lastIDs  []int
	genOut   []int
	cached   int
}

func (m *captureMockEngine) Config() museglimmer.Config     { return museglimmer.DefaultGlimmer15Config() }
func (m *captureMockEngine) Stats() museglimmer.GenerateStats { return museglimmer.GenerateStats{} }
func (m *captureMockEngine) Reset()                         {}
func (m *captureMockEngine) ForwardToken(int) ([]float32, error) {
	return nil, nil
}
func (m *captureMockEngine) ForwardTokenGreedy(int) (int, error) { return 0, nil }
func (m *captureMockEngine) Close() error                        { return nil }
func (m *captureMockEngine) Generate(prompt []int, opts museglimmer.GenerateOptions) ([]int, museglimmer.GenerateStats, error) {
	m.lastIDs = append([]int(nil), prompt...)
	m.lastOpts = opts
	out := m.genOut
	if len(out) == 0 {
		out = []int{glimmerEOS}
	}
	for _, id := range out {
		if opts.OnToken != nil {
			opts.OnToken(id)
		}
	}
	return out, museglimmer.GenerateStats{
		PromptTokens:       len(prompt),
		GeneratedTokens:    len(out),
		PrefixCachedTokens: m.cached,
	}, nil
}

func newTestHFTokenizer(t *testing.T) *eosruntime.HFBPETokenizer {
	t.Helper()
	dir := t.TempDir()
	tj := `{
		"version": "1.0",
		"model": {
			"type": "BPE",
			"vocab": {"h": 0, "i": 1, " ": 2, "a": 3, "b": 4, "assistant": 5, "to": 6, "=": 7, "user": 8},
			"merges": []
		},
		"added_tokens": [
			{"id": 200008, "content": "<|eot|>", "special": true},
			{"id": 200022, "content": "<|start|>", "special": true},
			{"id": 200023, "content": "<|message|>", "special": true}
		]
	}`
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), []byte(tj), 0o600); err != nil {
		t.Fatal(err)
	}
	tok, err := eosruntime.LoadHFBPETokenizerFromDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

func TestOpenAICompatBuckleyExtensions(t *testing.T) {
	tok := newTestHFTokenizer(t)
	eng := &captureMockEngine{cached: 17, genOut: []int{0, 1, glimmerEOS}}
	mux := newServeMux("muse-glimmer-1.5-30b-nvfp4", eng, tok)

	// 1) max_completion_tokens fallback + non-streaming cached_tokens.
	body := `{"model":"muse-glimmer-1.5-30b-nvfp4","messages":[{"role":"user","content":"hi"}],"max_completion_tokens":42}`
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)))
	if rec.Code != 200 {
		t.Fatalf("non-stream status=%d body=%s", rec.Code, rec.Body.String())
	}
	if eng.lastOpts.MaxTokens != 42 {
		t.Fatalf("max_completion_tokens fallback got %d, want 42", eng.lastOpts.MaxTokens)
	}
	var resp struct {
		Usage struct {
			PromptTokens        int `json:"prompt_tokens"`
			CompletionTokens    int `json:"completion_tokens"`
			TotalTokens         int `json:"total_tokens"`
			PromptTokensDetails struct {
				CachedTokens int `json:"cached_tokens"`
			} `json:"prompt_tokens_details"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	if resp.Usage.PromptTokensDetails.CachedTokens != 17 || resp.Usage.CompletionTokens != 3 || resp.Usage.TotalTokens != resp.Usage.PromptTokens+3 {
		t.Fatalf("unexpected non-stream usage: %+v", resp.Usage)
	}

	// 2) SSE stream_options.include_usage + cached_tokens.
	sBody := `{"model":"muse-glimmer-1.5-30b-nvfp4","messages":[{"role":"user","content":"hi"}],"max_tokens":16,"stream":true,"stream_options":{"include_usage":true}}`
	rec = httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(sBody)))
	if rec.Code != 200 {
		t.Fatalf("stream status=%d body=%s", rec.Code, rec.Body.String())
	}
	sse := rec.Body.String()
	if !strings.Contains(sse, `"cached_tokens":17`) || !strings.Contains(sse, `"choices":[]`) || !strings.Contains(sse, "data: [DONE]") {
		t.Fatalf("unexpected SSE output: %s", sse)
	}

	// 3) -think alias defaults reasoning_effort to "low" (routed stops exclude directStops).
	tBody := `{"model":"muse-glimmer-1.5-30b-nvfp4-think","messages":[{"role":"user","content":"hi"}],"max_completion_tokens":32}`
	rec = httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(tBody)))
	if rec.Code != 200 {
		t.Fatalf("think alias status=%d body=%s", rec.Code, rec.Body.String())
	}
	if len(eng.lastOpts.StopIDs) != len(glimmerStopIDs) {
		t.Fatalf("-think alias expected routed stops (%v), got %v", glimmerStopIDs, eng.lastOpts.StopIDs)
	}
	if !strings.Contains(rec.Body.String(), `"model":"muse-glimmer-1.5-30b-nvfp4-think"`) {
		t.Fatalf("-think alias response should echo alias model: %s", rec.Body.String())
	}

	// 4) reasoning: {"effort":"high"} works alongside reasoning_effort.
	rBody := `{"model":"muse-glimmer-1.5-30b-nvfp4","messages":[{"role":"user","content":"hi"}],"reasoning":{"effort":"high"}}`
	rec = httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(rBody)))
	if rec.Code != 200 {
		t.Fatalf("reasoning.effort status=%d body=%s", rec.Code, rec.Body.String())
	}
	if len(eng.lastOpts.StopIDs) != len(glimmerStopIDs) {
		t.Fatalf("reasoning.effort expected routed stops, got %v", eng.lastOpts.StopIDs)
	}

	// 5) /v1/models advertises supported_parameters including tools & reasoning_content.
	rec = httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"tools"`) || !strings.Contains(rec.Body.String(), `"reasoning_content"`) {
		t.Fatalf("/v1/models missing supported_parameters: %s", rec.Body.String())
	}

	// 6) Default max_tokens raised to 2048 when omitted.
	dBody := `{"model":"muse-glimmer-1.5-30b-nvfp4","messages":[{"role":"user","content":"hi"}]}`
	rec = httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(dBody)))
	if rec.Code != 200 || eng.lastOpts.MaxTokens != 2048 {
		t.Fatalf("default max_tokens got %d (status=%d), want 2048", eng.lastOpts.MaxTokens, rec.Code)
	}

	// 7) Request cancellation wires non-nil Cancel channel.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(dBody)).WithContext(ctx)
	rec = httptest.NewRecorder()
	mux.ServeHTTP(rec, req)
	if eng.lastOpts.Cancel == nil {
		t.Fatal("expected non-nil Cancel channel on GenerateOptions")
	}
}
