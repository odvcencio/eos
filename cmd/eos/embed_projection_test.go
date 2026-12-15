package main

import (
	"encoding/json"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	eosruntime "m31labs.dev/eos/runtime"
)

func TestEmbedProjectionCLI(t *testing.T) {
	base, err := eosruntime.OpenEmbedder(t.Context(), omniTestModelPath)
	if err != nil {
		t.Fatal(err)
	}
	defer base.Close()
	weights := make([]float32, 3*base.Dim())
	for i := range weights {
		weights[i] = float32(i%19 - 9)
	}
	h, err := eosruntime.NewPretrainedBERTProjectionHead(base.Dim(), 3, weights)
	if err != nil {
		t.Fatal(err)
	}
	h.Provenance = map[string]string{"model_sha256": base.Identity().PackageSHA256}
	file := filepath.Join(t.TempDir(), "head.mll")
	if err := eosruntime.WritePretrainedBERTProjectionHeadFile(file, h); err != nil {
		t.Fatal(err)
	}
	const text = "How do I reuse GPU buffers?"
	v, err := base.Embed(t.Context(), "query", text)
	if err != nil {
		t.Fatal(err)
	}
	want, err := h.Apply(v)
	if err != nil {
		t.Fatal(err)
	}
	out := captureRunOutput(t, []string{"embed", "--model", omniTestModelPath, "--role", "query", "--projection-head", file, "--json", text})
	var got struct {
		Dim       int
		Embedding []float32
		Head      string `json:"projection_sha256"`
		Space     string `json:"embedding_space_id"`
	}
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatal(err)
	}
	if got.Dim != 3 || got.Head != h.IdentityHash() || got.Space == base.Identity().EmbeddingSpaceID || !slices.Equal(got.Embedding, want) {
		t.Fatal(out)
	}
	if err := runSearchCode([]string{"--mode", "bm25", "--projection-head", file, text}); err == nil || !strings.Contains(err.Error(), "dense or hybrid") {
		t.Fatal(err)
	}
	if err := runServe([]string{"--model", "a=" + omniTestModelPath, "--model", "b=" + omniTestModelPath, "--projection-head", file}); err == nil || !strings.Contains(err.Error(), "single explicit") {
		t.Fatal(err)
	}
}
