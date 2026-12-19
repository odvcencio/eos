package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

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
	if !strings.Contains(got, "Reasoning strength: 8.") || !strings.Contains(got, "<|eot|><|start|>user<|message|>hi<|eot|><|start|>assistant to=user<|message|>") {
		t.Fatalf("unexpected chat template: %q", got)
	}
	rGot := formatChatMessagesWithReasoning([]chatMessage{{Role: "user", Content: "hi"}}, "high")
	if !strings.Contains(rGot, "Reasoning strength: 256.") || !strings.HasSuffix(rGot, "<|eot|><|start|>assistant") {
		t.Fatalf("unexpected reasoning template: %q", rGot)
	}
	mux := newServeMux("test-model", nil, nil)
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"ok":true`) {
		t.Fatalf("/healthz unexpected: %d %s", rec.Code, rec.Body.String())
	}
	rec = httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"test-model"`) {
		t.Fatalf("/v1/models unexpected: %d %s", rec.Code, rec.Body.String())
	}
}
