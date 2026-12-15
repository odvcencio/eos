package main

import (
	"encoding/json"
	"math"
	"os"
	"strings"
	"testing"

	"m31labs.dev/eos/runtime/omni"
)

const omniTestModelPath = "../../internal/eosfind/refined.omni"

func TestOmniCLIInspectJSON(t *testing.T) {
	output := captureRunOutput(t, []string{"omni", "inspect", "--json", omniTestModelPath})
	var payload struct {
		Schema      string `json:"schema"`
		Path        string `json:"path"`
		Vocab       int    `json:"vocab"`
		VocabSize   int    `json:"vocab_size"`
		Dim         int    `json:"dim"`
		Dimensions  int    `json:"dimensions"`
		Bits        int    `json:"bits"`
		Pooling     string `json:"pooling"`
		Bytes       int64  `json:"bytes"`
		BudgetBytes int    `json:"budget_bytes"`
		SHA256      string `json:"sha256"`
		Editable    bool   `json:"editable"`
	}
	if err := json.Unmarshal([]byte(output), &payload); err != nil {
		t.Fatalf("unmarshal inspect output: %v\n%s", err, output)
	}
	if payload.Schema == "" || !strings.Contains(payload.Schema, "eos.compact.wordpiece") {
		t.Fatalf("unexpected inspect schema: %+v", payload)
	}
	if payload.Path != omniTestModelPath {
		t.Fatalf("unexpected inspect path: %+v", payload)
	}
	if payload.Vocab != 8192 || payload.VocabSize != 8192 {
		t.Fatalf("unexpected inspect vocab: %+v", payload)
	}
	if payload.Dim != 512 || payload.Dimensions != 512 {
		t.Fatalf("unexpected inspect dim: %+v", payload)
	}
	if payload.Bits != 1 {
		t.Fatalf("unexpected inspect bits: %+v", payload)
	}
	if strings.TrimSpace(payload.Pooling) == "" {
		t.Fatalf("inspect pooling is empty: %+v", payload)
	}
	if payload.BudgetBytes != omni.MaxBudgetBytes {
		t.Fatalf("unexpected inspect budget_bytes=%d want %d", payload.BudgetBytes, omni.MaxBudgetBytes)
	}
	info, err := os.Stat(omniTestModelPath)
	if err != nil {
		t.Fatalf("stat omni model: %v", err)
	}
	if payload.Bytes != info.Size() || payload.Bytes <= 0 || payload.Bytes > int64(payload.BudgetBytes) {
		t.Fatalf("unexpected inspect bytes=%d size=%d budget=%d", payload.Bytes, info.Size(), payload.BudgetBytes)
	}
	if len(payload.SHA256) != 64 {
		t.Fatalf("unexpected inspect sha256: %+v", payload)
	}
	// Inspect reports extractability without failing on models that
	// ExtractEditable rejects (e.g. refined.omni's rotation cues).
	archive, err := os.ReadFile(omniTestModelPath)
	if err != nil {
		t.Fatalf("read omni model: %v", err)
	}
	_, extractErr := omni.ExtractEditable(archive)
	if wantEditable := extractErr == nil; payload.Editable != wantEditable {
		t.Fatalf("inspect editable=%t want %t (ExtractEditable err=%v): %+v", payload.Editable, wantEditable, extractErr, payload)
	}

	summary := captureRunOutput(t, []string{"omni", "inspect", omniTestModelPath})
	if !strings.Contains(summary, "omni model:") || !strings.Contains(summary, "sha256=") {
		t.Fatalf("unexpected inspect summary:\n%s", summary)
	}
}

func TestOmniCLIEmbedShortJSON(t *testing.T) {
	output := captureRunOutput(t, []string{"omni", "embed", "--pooling", "short", "--json", omniTestModelPath, "hello", "world", "search"})
	var payload struct {
		Schema     string    `json:"schema"`
		Path       string    `json:"path"`
		Pooling    string    `json:"pooling"`
		Dim        int       `json:"dim"`
		Dimensions int       `json:"dimensions"`
		Tokens     int       `json:"tokens"`
		Text       string    `json:"text"`
		Embedding  []float32 `json:"embedding"`
	}
	if err := json.Unmarshal([]byte(output), &payload); err != nil {
		t.Fatalf("unmarshal embed output: %v\n%s", err, output)
	}
	if payload.Pooling != "short" {
		t.Fatalf("unexpected embed pooling: %+v", payload)
	}
	if payload.Path != omniTestModelPath || payload.Text != "hello world search" || payload.Tokens <= 0 {
		t.Fatalf("unexpected embed metadata: %+v", payload)
	}
	if payload.Dim != 512 || payload.Dimensions != 512 || len(payload.Embedding) != 512 {
		t.Fatalf("unexpected embed dimensions: dim=%d dimensions=%d embedding=%d", payload.Dim, payload.Dimensions, len(payload.Embedding))
	}
	if payload.Schema == "" {
		t.Fatalf("embed schema is empty: %+v", payload)
	}
}

func TestOmniCLIEmbedInteractionsJSON(t *testing.T) {
	output := captureRunOutput(t, []string{"omni", "embed", "--pooling", "interactions", "--alpha-whole", "0.1", "--alpha-pairs", "0.05", "--json", omniTestModelPath, "hello", "world"})
	var payload struct {
		Pooling    string    `json:"pooling"`
		AlphaWhole float64   `json:"alpha_whole"`
		AlphaPairs float64   `json:"alpha_pairs"`
		Dim        int       `json:"dim"`
		Dimensions int       `json:"dimensions"`
		Tokens     int       `json:"tokens"`
		Text       string    `json:"text"`
		Embedding  []float32 `json:"embedding"`
	}
	if err := json.Unmarshal([]byte(output), &payload); err != nil {
		t.Fatalf("unmarshal embed interactions output: %v\n%s", err, output)
	}
	if payload.Pooling != "interactions" {
		t.Fatalf("unexpected embed pooling: %+v", payload)
	}
	if math.Abs(payload.AlphaWhole-0.1) > 1e-12 || math.Abs(payload.AlphaPairs-0.05) > 1e-12 {
		t.Fatalf("unexpected embed alphas: %+v", payload)
	}
	if payload.Dim != 512 || payload.Dimensions != 512 || len(payload.Embedding) != 512 {
		t.Fatalf("unexpected embed dimensions: dim=%d dimensions=%d embedding=%d", payload.Dim, payload.Dimensions, len(payload.Embedding))
	}
	if payload.Tokens <= 0 || payload.Text != "hello world" {
		t.Fatalf("unexpected embed metadata: %+v", payload)
	}
}

func TestOmniCLIEmbedDefaultJSON(t *testing.T) {
	output := captureRunOutput(t, []string{"omni", "embed", "--json", omniTestModelPath, "hello"})
	var payload struct {
		Pooling    string    `json:"pooling"`
		Dimensions int       `json:"dimensions"`
		Embedding  []float32 `json:"embedding"`
	}
	if err := json.Unmarshal([]byte(output), &payload); err != nil {
		t.Fatalf("unmarshal embed default output: %v\n%s", err, output)
	}
	if payload.Pooling != "default" || payload.Dimensions != 512 || len(payload.Embedding) != 512 {
		t.Fatalf("unexpected embed default payload: pooling=%q dimensions=%d embedding=%d", payload.Pooling, payload.Dimensions, len(payload.Embedding))
	}
}

func TestOmniCLIUsageErrors(t *testing.T) {
	cases := []struct {
		name string
		args []string
		want string
	}{
		{name: "no args", args: nil, want: "usage: eos omni"},
		{name: "unknown subcommand", args: []string{"bogus"}, want: "unknown omni subcommand"},
		{name: "inspect missing model", args: []string{"inspect"}, want: "usage: eos omni inspect"},
		{name: "inspect extra arg", args: []string{"inspect", omniTestModelPath, "extra"}, want: "usage: eos omni inspect"},
		{name: "embed missing text", args: []string{"embed", omniTestModelPath}, want: "usage: eos omni embed"},
		{name: "embed invalid pooling", args: []string{"embed", "--pooling", "bogus", omniTestModelPath, "hello"}, want: "invalid --pooling"},
		{name: "embed alphas require interactions", args: []string{"embed", "--pooling", "short", "--alpha-whole", "0.1", omniTestModelPath, "hello"}, want: "require --pooling interactions"},
		{name: "distill missing flags", args: []string{"distill"}, want: "usage: eos omni distill"},
		{name: "distill missing base and out", args: []string{"distill", "--data-dir", "data"}, want: "usage: eos omni distill"},
		{name: "eval missing flags", args: []string{"eval"}, want: "usage: eos omni eval"},
		{name: "eval missing models", args: []string{"eval", "--base", "base.omni", "--out-dir", "out"}, want: "usage: eos omni eval"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := runOmniCLI(tc.args)
			if err == nil {
				t.Fatalf("runOmniCLI(%v) succeeded, want error containing %q", tc.args, tc.want)
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("runOmniCLI(%v) error = %q, want containing %q", tc.args, err, tc.want)
			}
		})
	}
}
