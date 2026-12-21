package eosruntime

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestParseHFRef(t *testing.T) {
	repo, rev, ok := ParseHFRef("hf://meta/Muse-Glimmer-1.5")
	if !ok || repo != "meta/Muse-Glimmer-1.5" || rev != "main" {
		t.Fatalf("got %q %q %v", repo, rev, ok)
	}
	repo, rev, ok = ParseHFRef("hf://org/model@v2")
	if !ok || repo != "org/model" || rev != "v2" {
		t.Fatalf("got %q %q %v", repo, rev, ok)
	}
	for _, bad := range []string{"", "org/model", "hf://onlyone", "hf://a/../b", "hf://a/b@../x"} {
		if _, _, ok := ParseHFRef(bad); ok {
			t.Errorf("expected invalid ref for %q", bad)
		}
	}
}

func TestPullHFRepoShardedVisionSkipAndCache(t *testing.T) {
	indexJSON, _ := json.Marshal(map[string]any{
		"weight_map": map[string]string{
			"model.language_model.layers.0.mlp.down_proj.weight": "model-00001.safetensors",
			"model.vision_tower.layers.0.attn.q_proj.weight":     "model-00002.safetensors",
			"model.multi_modal_projector.linear.weight":          "model-00002.safetensors",
		},
	})
	files := map[string]string{
		"/org/demo/resolve/main/config.json":                  `{"model_type":"muse_glimmer"}`,
		"/org/demo/resolve/main/tokenizer.json":               `{"version":"1.0"}`,
		"/org/demo/resolve/main/chat_template.jinja":          `{{ messages }}`,
		"/org/demo/resolve/main/model.safetensors.index.json": string(indexJSON),
		"/org/demo/resolve/main/model-00001.safetensors":      "TEXT_SHARD",
		"/org/demo/resolve/main/model-00002.safetensors":      "VISION_SHARD",
	}
	hits := map[string]int{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits[r.URL.Path]++
		body, ok := files[r.URL.Path]
		if !ok {
			http.NotFound(w, r)
			return
		}
		_, _ = w.Write([]byte(body))
	}))
	defer srv.Close()

	modelsDir := t.TempDir()
	res, err := PullHFRepo(context.Background(), "hf://org/demo", HFPullOptions{
		ModelsDir: modelsDir,
		BaseURL:   srv.URL,
	})
	if err != nil {
		t.Fatalf("PullHFRepo failed: %v", err)
	}
	if !slices.Equal(res.SkippedShards, []string{"model-00002.safetensors"}) {
		t.Fatalf("SkippedShards = %v", res.SkippedShards)
	}
	if hits["/org/demo/resolve/main/model-00002.safetensors"] != 0 {
		t.Fatal("vision-only shard should have been skipped")
	}
	if _, err := os.Stat(filepath.Join(res.Dir, "model-00001.safetensors")); err != nil {
		t.Fatalf("missing text shard: %v", err)
	}

	// Re-pull must reuse cached files with zero new shard downloads.
	before := hits["/org/demo/resolve/main/model-00001.safetensors"]
	res2, err := PullHFRepo(context.Background(), "hf://org/demo", HFPullOptions{
		ModelsDir: modelsDir,
		BaseURL:   srv.URL,
	})
	if err != nil {
		t.Fatalf("cached PullHFRepo failed: %v", err)
	}
	if hits["/org/demo/resolve/main/model-00001.safetensors"] != before {
		t.Fatal("expected cached text shard not to be re-downloaded")
	}
	if !slices.Contains(res2.CachedFiles, "model-00001.safetensors") {
		t.Fatalf("expected CachedFiles to include shard, got %v", res2.CachedFiles)
	}

	// Pulling with IncludeVision downloads shard 2.
	res3, err := PullHFRepo(context.Background(), "hf://org/demo", HFPullOptions{
		ModelsDir:     modelsDir,
		BaseURL:       srv.URL,
		IncludeVision: true,
	})
	if err != nil {
		t.Fatalf("IncludeVision PullHFRepo failed: %v", err)
	}
	if len(res3.SkippedShards) != 0 || hits["/org/demo/resolve/main/model-00002.safetensors"] != 1 {
		t.Fatalf("expected vision shard downloaded, skipped=%v hits=%d", res3.SkippedShards, hits["/org/demo/resolve/main/model-00002.safetensors"])
	}
}

func TestDetectCheckpointKinds(t *testing.T) {
	dir := t.TempDir()

	// Glimmer
	gDir := filepath.Join(dir, "glimmer")
	_ = os.MkdirAll(gDir, 0o755)
	_ = os.WriteFile(filepath.Join(gDir, "config.json"), []byte(`{"model_type":"muse_glimmer","architectures":["MuseGlimmerForConditionalGeneration"]}`), 0o644)
	info, err := DetectCheckpoint(gDir)
	if err != nil || info.Kind != CheckpointMuseGlimmer {
		t.Fatalf("glimmer detect: %+v err=%v", info, err)
	}

	// Mistral
	mDir := filepath.Join(dir, "mistral")
	_ = os.MkdirAll(mDir, 0o755)
	_ = os.WriteFile(filepath.Join(mDir, "config.json"), []byte(`{"model_type":"mistral","architectures":["MistralForCausalLM"]}`), 0o644)
	info, err = DetectCheckpoint(mDir)
	if err != nil || info.Kind != CheckpointMistral {
		t.Fatalf("mistral detect: %+v err=%v", info, err)
	}

	// MLL LM
	mllPath := filepath.Join(dir, "tiny.mll")
	_ = os.WriteFile(mllPath, []byte("MLL1....XPLM...."), 0o644)
	info, err = DetectCheckpoint(mllPath)
	if err != nil || info.Kind != CheckpointMLL || !info.IsLM {
		t.Fatalf("mll detect: %+v err=%v", info, err)
	}

	// GGUF v3
	ggufPath := filepath.Join(dir, "model.gguf")
	hdr := make([]byte, 24)
	copy(hdr[0:4], "GGUF")
	binary.LittleEndian.PutUint32(hdr[4:8], 3)
	binary.LittleEndian.PutUint64(hdr[8:16], 123)
	binary.LittleEndian.PutUint64(hdr[16:24], 45)
	_ = os.WriteFile(ggufPath, hdr, 0o644)
	info, err = DetectCheckpoint(ggufPath)
	if err != nil || info.Kind != CheckpointGGUF || info.GGUF == nil || info.GGUF.Version != 3 || info.GGUF.TensorCount != 123 || info.GGUF.KVCount != 45 {
		t.Fatalf("gguf detect: %+v err=%v", info, err)
	}

	// RecurrentMoE
	rDir := filepath.Join(dir, "rec")
	_ = os.MkdirAll(rDir, 0o755)
	_ = os.WriteFile(filepath.Join(rDir, "config.json"), []byte(`{"model_type":"qwen4_moe","num_experts":256,"linear_num_key_heads":16}`), 0o644)
	info, err = DetectCheckpoint(rDir)
	if err != nil || (info.Kind != CheckpointRecurrentMoE && info.Kind != CheckpointUnknown) {
		t.Fatalf("recurrent detect unexpected: %+v err=%v", info, err)
	}
	_ = strings.Contains
}
