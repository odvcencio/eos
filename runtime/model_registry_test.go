package eosruntime

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestEmbedderCatalogAndResolveModelPath(t *testing.T) {
	cat := EmbedderCatalog()
	if len(cat) < 10 {
		t.Fatalf("expected curated catalog entries, got %d", len(cat))
	}
	for _, want := range []string{
		"eos-embed-omni-base-6l-q8", "eos-embed-omni-mini-3l-q8", "eos-embed-omni-static-256-q8",
		"eos-embed-mini-3l-q8", "eos-embed-static-256-q8",
		"potion-8m-q8", "arctic-xs-q8", "bge-small-q8", "arctic-s-q8", "arctic-m-q8",
	} {
		if _, ok := LookupCatalogEntry(want); !ok {
			t.Fatalf("missing expected catalog alias %q", want)
		}
	}

	modelsDir := t.TempDir()
	se, _ := buildTestStaticEmbedderFixture(t, 32, 16, 16, "q8", true, true)
	modelPath := filepath.Join(modelsDir, "potion-8m-q8.mll")
	if err := se.WriteFile(modelPath); err != nil {
		t.Fatal(err)
	}

	resolved, err := ResolveModelPath("potion-8m-q8", modelsDir)
	if err != nil || resolved != modelPath {
		t.Fatalf("ResolveModelPath(alias) = %q, %v; want %q", resolved, err, modelPath)
	}
	resolvedFile, err := ResolveModelPath(modelPath, modelsDir)
	if err != nil || resolvedFile != modelPath {
		t.Fatalf("ResolveModelPath(file) = %q, %v; want %q", resolvedFile, err, modelPath)
	}
	if _, err := ResolveModelPath("arctic-xs-q8", modelsDir); err == nil || !strings.Contains(err.Error(), "eos pull") {
		t.Fatalf("expected helpful pull hint for missing catalog model, got %v", err)
	}

	installed, err := ListInstalledModels(context.Background(), modelsDir)
	if err != nil {
		t.Fatalf("ListInstalledModels: %v", err)
	}
	if len(installed) != 1 || installed[0].Alias != "potion-8m-q8" || installed[0].Dim != 16 {
		t.Fatalf("unexpected installed list: %+v", installed)
	}
}

func TestPullCatalogModelWithMockHFServer(t *testing.T) {
	ctx := context.Background()
	srcDir := writeSyntheticQuantizedBERTFixtureDir(t, 32, 8, 1, 2, 16, 8)
	if err := os.MkdirAll(filepath.Join(srcDir, "1_Pooling"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(srcDir, "1_Pooling", "config.json"), []byte(`{"pooling_mode_cls_token":true,"pooling_mode_mean_tokens":false}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(srcDir, "sentence_bert_config.json"), []byte(`{"max_seq_length":8}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	// Serve srcDir under /Snowflake/snowflake-arctic-embed-xs/resolve/main/* and 404 optional files.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		const prefix = "/Snowflake/snowflake-arctic-embed-xs/resolve/main/"
		if !strings.HasPrefix(r.URL.Path, prefix) {
			http.NotFound(w, r)
			return
		}
		rel := strings.TrimPrefix(r.URL.Path, prefix)
		data, err := os.ReadFile(filepath.Join(srcDir, filepath.FromSlash(rel)))
		if err != nil {
			http.NotFound(w, r)
			return
		}
		_, _ = w.Write(data)
	}))
	defer srv.Close()

	modelsDir := t.TempDir()
	res, err := PullCatalogModel(ctx, "arctic-xs-q8", PullCatalogOptions{
		ModelsDir: modelsDir,
		BaseURL:   srv.URL,
	})
	if err != nil {
		t.Fatalf("PullCatalogModel: %v", err)
	}
	if res.Alias != "arctic-xs-q8" || res.Kind != "bert" || res.WeightDType != "q8" || res.Dim != 8 {
		t.Fatalf("unexpected pull result: %+v", res)
	}

	// Pulling again without --force returns AlreadyExists cleanly.
	res2, err := PullCatalogModel(ctx, "arctic-xs-q8", PullCatalogOptions{
		ModelsDir: modelsDir,
		BaseURL:   "http://127.0.0.1:1", // should not hit network
	})
	if err != nil || !res2.AlreadyExists {
		t.Fatalf("second PullCatalogModel = %+v, err=%v; want AlreadyExists=true", res2, err)
	}

	emb, err := OpenEmbedder(ctx, res.OutputPath, WithHostOnly())
	if err != nil {
		t.Fatalf("OpenEmbedder on pulled .mll: %v", err)
	}
	defer emb.Close()
	vec, err := emb.Embed(ctx, "query", "alpha")
	if err != nil || len(vec) != 8 {
		t.Fatalf("Embed on pulled .mll len=%d err=%v", len(vec), err)
	}
}

func TestModelRegistry_DetectsPretrainedLMAndEmbedders(t *testing.T) {
	modelsDir := t.TempDir()

	// 1. Add a static embedder .mll.
	se, _ := buildTestStaticEmbedderFixture(t, 32, 16, 16, "q8", true, true)
	embPath := filepath.Join(modelsDir, "potion-8m-q8.mll")
	if err := se.WriteFile(embPath); err != nil {
		t.Fatal(err)
	}

	// 2. Add a synthetic XPLM causal LM .mll.
	srcDir, _ := createSyntheticHFModelDir(t, "qwen2", true, false, true)
	lmPath := filepath.Join(modelsDir, "coder-tiny.mll")
	rep, err := ImportPretrainedLMFromDir(PretrainedLMImportOptions{
		SourceDir:    srcDir,
		OutPath:      lmPath,
		ModelName:    "eos/coder-tiny-q8",
		WeightFormat: WeightFormatQ8,
		GroupSize:    16,
	})
	if err != nil {
		t.Fatalf("ImportPretrainedLMFromDir: %v", err)
	}

	// ResolveModelPath by alias, by path, and by ModelName.
	if got, err := ResolveModelPath("coder-tiny", modelsDir); err != nil || got != lmPath {
		t.Fatalf("ResolveModelPath(alias) = %q, %v; want %q", got, err, lmPath)
	}
	if got, err := ResolveModelPath(lmPath, modelsDir); err != nil || got != lmPath {
		t.Fatalf("ResolveModelPath(path) = %q, %v; want %q", got, err, lmPath)
	}
	if got, err := ResolveModelPath("eos/coder-tiny-q8", modelsDir); err != nil || got != lmPath {
		t.Fatalf("ResolveModelPath(model_name) = %q, %v; want %q", got, err, lmPath)
	}

	installed, err := ListInstalledModels(context.Background(), modelsDir)
	if err != nil {
		t.Fatalf("ListInstalledModels: %v", err)
	}
	if len(installed) != 2 {
		t.Fatalf("ListInstalledModels len = %d, want 2: %+v", len(installed), installed)
	}
	// Sorted alphabetically: coder-tiny then potion-8m-q8.
	lm := installed[0]
	if lm.Alias != "coder-tiny" || lm.Kind != ModelKindPretrainedLM {
		t.Fatalf("unexpected LM entry: %+v", lm)
	}
	if lm.Dim != rep.Config.HiddenSize || lm.ModelName != "eos/coder-tiny-q8" || lm.Architecture != "Qwen2ForCausalLM" {
		t.Fatalf("unexpected LM metadata: %+v (rep=%+v)", lm, rep)
	}
	if len(lm.EmbeddingSpaceID) < 12 || lm.PackageSHA256 == "" {
		t.Fatalf("expected non-empty hashes on LM entry: %+v", lm)
	}
	if installed[1].Alias != "potion-8m-q8" || installed[1].Kind != EmbedderKindStatic {
		t.Fatalf("unexpected embedder entry: %+v", installed[1])
	}
}

func TestPullCatalogModel_DirectMLLSuite(t *testing.T) {
	ctx := context.Background()
	se, _ := buildTestStaticEmbedderFixture(t, 32, 16, 16, "q8", true, true)
	mllPath := filepath.Join(t.TempDir(), "eos-embed-static-256-q8.mll")
	if err := se.WriteFile(mllPath); err != nil {
		t.Fatal(err)
	}
	mllBytes, err := os.ReadFile(mllPath)
	if err != nil {
		t.Fatal(err)
	}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/M31-Labs/eos-embed-suite/resolve/main/eos-embed-static-256-q8.mll":
			_, _ = w.Write(mllBytes)
		case "/M31-Labs/eos-embed-omni/resolve/main/eos-embed-omni-static-256-q8.mll":
			_, _ = w.Write(mllBytes)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	modelsDir := t.TempDir()
	for _, alias := range []string{"eos-embed-static-256-q8", "eos-embed-omni-static-256-q8"} {
		res, err := PullCatalogModel(ctx, alias, PullCatalogOptions{
			ModelsDir: modelsDir,
			BaseURL:   srv.URL,
		})
		if err != nil {
			t.Fatalf("PullCatalogModel(%s): %v", alias, err)
		}
		if res.Alias != alias || res.Dim != 16 || res.PackageSHA256 == "" {
			t.Fatalf("unexpected pull result for %s: %+v", alias, res)
		}
		emb, err := OpenEmbedder(ctx, res.OutputPath, WithHostOnly())
		if err != nil {
			t.Fatalf("OpenEmbedder pulled direct .mll (%s): %v", alias, err)
		}
		if vec, err := emb.Embed(ctx, "query", "hello"); err != nil || len(vec) != 16 {
			_ = emb.Close()
			t.Fatalf("Embed pulled direct .mll (%s): len=%d err=%v", alias, len(vec), err)
		}
		_ = emb.Close()
	}
}
