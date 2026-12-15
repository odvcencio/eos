package eosruntime

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/compiler"
	"m31labs.dev/eos/runtime/backend"
)

type closingBERTExecutor struct {
	stubExecutor
	closes int
}

func (e *closingBERTExecutor) Close() error {
	e.closes++
	return nil
}

func TestPretrainedBERTAdapterClose(t *testing.T) {
	exec := &closingBERTExecutor{}
	a := &pretrainedBERTAdapter{bert: &PretrainedBERTTextEmbedder{program: &Program{executor: exec}}}
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Go(func() {
			_ = a.RuntimeInfo()
			if err := a.Close(); err != nil {
				t.Error(err)
			}
		})
	}
	wg.Wait()
	if exec.closes != 1 || a.bert != nil {
		t.Fatalf("closed executor %d times, retained model=%t", exec.closes, a.bert != nil)
	}
	if _, err := a.Embed(context.Background(), "query", "after close"); err == nil {
		t.Fatal("closed BERT embedder accepted a request")
	}
}

func TestOpenEmbedderStaticMLL(t *testing.T) {
	ctx := context.Background()
	se, _ := buildTestStaticEmbedderFixture(t, 64, 32, 32, "q8", true, true)
	path := filepath.Join(t.TempDir(), "static.q8.mll")
	if err := se.WriteFile(path); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	e1, err := OpenEmbedder(ctx, path, WithBatchSize(2))
	if err != nil {
		t.Fatalf("OpenEmbedder: %v", err)
	}
	defer e1.Close()

	e2, err := OpenEmbedder(ctx, path)
	if err != nil {
		t.Fatalf("OpenEmbedder 2: %v", err)
	}
	defer e2.Close()

	id1 := e1.Identity()
	id2 := e2.Identity()
	if id1.Kind != EmbedderKindStatic || e1.Dim() != 32 || id1.Dim != 32 {
		t.Fatalf("unexpected static identity: %+v", id1)
	}
	if id1.EmbeddingSpaceID == "" || id1.EmbeddingSpaceID != id2.EmbeddingSpaceID {
		t.Fatalf("EmbeddingSpaceID unstable: %q vs %q", id1.EmbeddingSpaceID, id2.EmbeddingSpaceID)
	}

	// Matryoshka WithOutputDim changes Dim() and EmbeddingSpaceID.
	e16, err := OpenEmbedder(ctx, path, WithOutputDim(16))
	if err != nil {
		t.Fatalf("OpenEmbedder WithOutputDim(16): %v", err)
	}
	defer e16.Close()
	if e16.Dim() != 16 || e16.Identity().EmbeddingSpaceID == id1.EmbeddingSpaceID {
		t.Fatalf("WithOutputDim(16) did not update dim/space ID: %+v", e16.Identity())
	}

	if _, err := OpenEmbedder(ctx, path, WithOutputDim(999)); err == nil {
		t.Fatal("expected error when WithOutputDim exceeds model dim")
	}

	// Verify Embed & EmbedBatch match StaticEmbedder bit-for-bit across symmetric roles.
	want, err := se.EmbedText("hello quick fox")
	if err != nil {
		t.Fatalf("se.EmbedText: %v", err)
	}
	for _, role := range []string{"", "raw", "query", "document"} {
		got, err := e1.Embed(ctx, role, "hello quick fox")
		if err != nil {
			t.Fatalf("Embed(role=%q): %v", role, err)
		}
		for i := range want {
			if math.Float32bits(want[i]) != math.Float32bits(got[i]) {
				t.Fatalf("role %q dim %d mismatch: %v != %v", role, i, want[i], got[i])
			}
		}
	}

	if _, err := e1.Embed(ctx, "bogus", "hello"); err == nil {
		t.Fatal("expected error for unsupported role")
	}

	batch, err := e1.EmbedBatch(ctx, "query", []string{"hello world", "quick fox", "hello"})
	if err != nil {
		t.Fatalf("EmbedBatch: %v", err)
	}
	if len(batch) != 3 {
		t.Fatalf("batch len = %d, want 3", len(batch))
	}

	// Context cancellation.
	cctx, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := e1.EmbedBatch(cctx, "raw", []string{"hello"}); err == nil {
		t.Fatal("expected error on cancelled context")
	}

	// Concurrent safety under -race.
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 10; i++ {
				vec, err := e1.Embed(ctx, "document", "hello quick fox")
				if err != nil {
					t.Errorf("concurrent Embed: %v", err)
					return
				}
				if len(vec) != 32 {
					t.Errorf("concurrent len = %d, want 32", len(vec))
					return
				}
			}
		}()
	}
	wg.Wait()

	if err := e1.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if _, err := e1.Embed(ctx, "raw", "hello"); err == nil {
		t.Fatal("expected error after Close()")
	}
}

func TestOpenEmbedderPretrainedBERTMLL(t *testing.T) {
	ctx := context.Background()
	sourceDir := writeSyntheticQuantizedBERTFixtureDir(t, 32, 8, 1, 2, 16, 8)
	if err := os.MkdirAll(filepath.Join(sourceDir, "1_Pooling"), 0o755); err != nil {
		t.Fatalf("mkdir pooling: %v", err)
	}
	poolingConfig := `{"pooling_mode_cls_token":true,"pooling_mode_mean_tokens":false}` + "\n"
	if err := os.WriteFile(filepath.Join(sourceDir, "1_Pooling", "config.json"), []byte(poolingConfig), 0o644); err != nil {
		t.Fatalf("write pooling config: %v", err)
	}
	if err := os.WriteFile(filepath.Join(sourceDir, "sentence_bert_config.json"), []byte(`{"max_seq_length":8}`+"\n"), 0o644); err != nil {
		t.Fatalf("write sentence_bert_config: %v", err)
	}

	// Case 1: Package without retrieval role contract.
	planNoRole, err := PlanPretrainedBERTImportFromDir(sourceDir, "synthetic/tiny-bert")
	if err != nil {
		t.Fatalf("plan no-role: %v", err)
	}
	pkgNoRolePath := filepath.Join(t.TempDir(), "bert_norole.mll")
	if _, err := ExportPretrainedBERTPackageFromDir(sourceDir, planNoRole, pkgNoRolePath); err != nil {
		t.Fatalf("export no-role package: %v", err)
	}

	// Case 2: Package with BGE retrieval role contract.
	planBGE, err := PlanPretrainedBERTImportFromDir(sourceDir, "BAAI/bge-small-en-v1.5")
	if err != nil {
		t.Fatalf("plan bge: %v", err)
	}
	pkgBGEPath := filepath.Join(t.TempDir(), "bert_bge.mll")
	if _, err := ExportPretrainedBERTPackageFromDir(sourceDir, planBGE, pkgBGEPath); err != nil {
		t.Fatalf("export bge package: %v", err)
	}

	// Open WITHOUT WithRuntime to exercise default host-fallback runtime.
	eNoRole, err := OpenEmbedder(ctx, pkgNoRolePath, WithMaxLength(8), WithBatchSize(1))
	if err != nil {
		t.Fatalf("OpenEmbedder no-role: %v", err)
	}
	defer eNoRole.Close()
	if eNoRole.Identity().Kind != EmbedderKindPretrainedBERT || eNoRole.Dim() != 8 {
		t.Fatalf("unexpected no-role identity: %+v", eNoRole.Identity())
	}
	if _, err := eNoRole.Embed(ctx, "", "alpha"); err != nil {
		t.Fatalf("no-role raw embed: %v", err)
	}
	if _, err := eNoRole.Embed(ctx, "query", "alpha"); err == nil {
		t.Fatal("expected error for query role on package without retrieval_role_contract")
	}

	eBGE, err := OpenEmbedder(ctx, pkgBGEPath, WithBatchSize(1))
	if err != nil {
		t.Fatalf("OpenEmbedder bge: %v", err)
	}
	defer eBGE.Close()

	idBGE := eBGE.Identity()
	if idBGE.QueryPrefix == "" || idBGE.EmbeddingSpaceID == eNoRole.Identity().EmbeddingSpaceID {
		t.Fatalf("unexpected BGE identity: %+v", idBGE)
	}

	rawVec, err := eBGE.Embed(ctx, "raw", "alpha")
	if err != nil {
		t.Fatalf("BGE raw embed: %v", err)
	}
	queryVec, err := eBGE.Embed(ctx, "query", "alpha")
	if err != nil {
		t.Fatalf("BGE query embed: %v", err)
	}
	docVec, err := eBGE.Embed(ctx, "document", "alpha")
	if err != nil {
		t.Fatalf("BGE document embed: %v", err)
	}
	if len(rawVec) != 8 || len(queryVec) != 8 || len(docVec) != 8 {
		t.Fatalf("unexpected BGE vector dims: %d/%d/%d", len(rawVec), len(queryVec), len(docVec))
	}
	// BGE query prefix changes input tokens vs raw/document ("alpha" -> "represent ... alpha").
	same := true
	for i := range rawVec {
		if math.Float32bits(rawVec[i]) != math.Float32bits(queryVec[i]) {
			same = false
			break
		}
	}
	if same {
		t.Fatalf("expected query prefix to produce different vector from raw, got %v vs %v", queryVec, rawVec)
	}

	// WithOutputDim truncation on PretrainedBERT.
	eBGE1, err := OpenEmbedder(ctx, pkgBGEPath, WithOutputDim(4))
	if err != nil {
		t.Fatalf("OpenEmbedder WithOutputDim(4): %v", err)
	}
	defer eBGE1.Close()
	if eBGE1.Dim() != 4 || eBGE1.Identity().EmbeddingSpaceID == idBGE.EmbeddingSpaceID {
		t.Fatalf("WithOutputDim(4) identity: %+v", eBGE1.Identity())
	}
	v1, err := eBGE1.Embed(ctx, "document", "alpha")
	if err != nil {
		t.Fatalf("BGE dim=4 embed: %v", err)
	}
	if len(v1) != 4 {
		t.Fatalf("dim=4 len = %d", len(v1))
	}

	// Context cancellation.
	cctx, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := eBGE.EmbedBatch(cctx, "query", []string{"alpha", "beta"}); err == nil {
		t.Fatal("expected error on cancelled context")
	}

	// Concurrent safety under -race.
	var wg sync.WaitGroup
	for g := 0; g < 6; g++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			role := "query"
			if idx%2 == 1 {
				role = "document"
			}
			vecs, err := eBGE.EmbedBatch(ctx, role, []string{"alpha", "beta"})
			if err != nil {
				t.Errorf("concurrent BERT EmbedBatch: %v", err)
				return
			}
			if len(vecs) != 2 || len(vecs[0]) != 8 {
				t.Errorf("concurrent BERT shape invalid: %d", len(vecs))
			}
		}(g)
	}
	wg.Wait()
}

func TestOpenEmbedderLegacyEmbeddingMLL(t *testing.T) {
	ctx := context.Background()
	bundle, err := compiler.Build(nil, compiler.Options{ModuleName: "tiny_embed_pooled", Preset: compiler.PresetTinyEmbedPooled})
	if err != nil {
		t.Fatalf("compiler.Build: %v", err)
	}
	dir := t.TempDir()
	artifactPath := filepath.Join(dir, "tiny_embed_pooled.mll")
	if err := eosartifact.WriteFile(artifactPath, bundle.Artifact); err != nil {
		t.Fatalf("write artifact: %v", err)
	}
	if err := tinyEmbeddingManifest().WriteFile(DefaultEmbeddingManifestPath(artifactPath)); err != nil {
		t.Fatalf("write manifest: %v", err)
	}
	weights := NewWeightFile(map[string]*backend.Tensor{
		"token_embedding": backend.NewTensorF16([]int{3, 2}, []float32{
			1, 0,
			0, 1,
			1, 1,
		}),
		"projection": backend.NewTensorF16([]int{2, 2}, []float32{
			1, 0,
			0, 1,
		}),
	})
	if err := weights.WriteFile(DefaultWeightFilePath(artifactPath)); err != nil {
		t.Fatalf("write weights: %v", err)
	}
	if err := tinyEmbeddingTokenizerFile().WriteFile(DefaultTokenizerPath(artifactPath)); err != nil {
		t.Fatalf("write tokenizer: %v", err)
	}
	sealedPath := filepath.Join(dir, "tiny_embed_pooled.sealed.mll")
	if _, err := ExportPackageToMLL(artifactPath, sealedPath); err != nil {
		t.Fatalf("ExportPackageToMLL: %v", err)
	}

	e, err := OpenEmbedder(ctx, sealedPath, WithBatchSize(2))
	if err != nil {
		t.Fatalf("OpenEmbedder legacy sealed: %v", err)
	}
	defer e.Close()

	id := e.Identity()
	if id.Kind != EmbedderKindLegacyEmbedding || e.Dim() != 2 || id.EmbeddingSpaceID == "" {
		t.Fatalf("unexpected legacy identity: %+v", id)
	}
	vec, err := e.Embed(ctx, "raw", "a")
	if err != nil {
		t.Fatalf("legacy Embed: %v", err)
	}
	if len(vec) != 2 {
		t.Fatalf("legacy len = %d, want 2", len(vec))
	}
	vecs, err := e.EmbedBatch(ctx, "", []string{"a", "a", "a"})
	if err != nil {
		t.Fatalf("legacy EmbedBatch: %v", err)
	}
	if len(vecs) != 3 {
		t.Fatalf("legacy batch len = %d, want 3", len(vecs))
	}

	var wg sync.WaitGroup
	for g := 0; g < 6; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := e.Embed(ctx, "raw", "a"); err != nil {
				t.Errorf("concurrent legacy Embed: %v", err)
			}
		}()
	}
	wg.Wait()
}

func TestOpenEmbedderRejectsCorruptAndUnknownFiles(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()

	// 1. Missing file.
	if _, err := OpenEmbedder(ctx, filepath.Join(dir, "does_not_exist.mll")); err == nil {
		t.Fatal("expected error for missing file")
	}

	// 2. Non-MLL file.
	nonMLL := filepath.Join(dir, "not_mll.bin")
	if err := os.WriteFile(nonMLL, []byte("not an mll container"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := OpenEmbedder(ctx, nonMLL); err == nil {
		t.Fatal("expected error for non-MLL file")
	}

	// 3. Corrupt/tampered static MLL file.
	se, _ := buildTestStaticEmbedderFixture(t, 16, 8, 0, "f32", false, false)
	validStatic := filepath.Join(dir, "valid.mll")
	if err := se.WriteFile(validStatic); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(validStatic)
	if err != nil {
		t.Fatal(err)
	}
	raw[len(raw)-10] ^= 0xff
	tampered := filepath.Join(dir, "tampered.mll")
	if err := os.WriteFile(tampered, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := OpenEmbedder(ctx, tampered); err == nil {
		t.Fatal("expected error for tampered MLL file")
	}

	// 4. Plain non-embedder MLL module (no XSTE, XPBT, or embedding_manifest).
	plainMod := eosartifact.NewModule("plain_non_embedder")
	plainPath := filepath.Join(dir, "plain.mll")
	if err := eosartifact.WriteFile(plainPath, plainMod); err != nil {
		t.Fatal(err)
	}
	if _, err := OpenEmbedder(ctx, plainPath); err == nil || !strings.Contains(err.Error(), "not a supported embedder package") {
		t.Fatalf("expected unsupported embedder package error, got %v", err)
	}
}

func TestEvaluateStaticEmbedderRetrieval(t *testing.T) {
	// Use orthogonal basis vectors in the first 16 dims so Matryoshka Dim=16
	// yields exact rank-1 self-match (nDCG@10=1, MRR@10=1, Recall@100=1).
	vocab := []string{"[PAD]", "[UNK]", "hello", "world", "quick", "fox", "other"}
	const dim = 32
	tableVals := make([]float32, len(vocab)*dim)
	for tokIdx := 2; tokIdx < len(vocab); tokIdx++ {
		tableVals[tokIdx*dim+(tokIdx-2)] = 1.0
	}
	se, err := NewStaticEmbedder(StaticEmbedderConfig{
		ModelName: "test/orthogonal-static",
		VocabSize: len(vocab),
		TokenDim:  dim,
		Pooling:   "mean",
		TokenizerConfig: HFWordPieceTokenizerConfig{
			DoLowerCase:        true,
			StripAccents:       true,
			ContinuationPrefix: "##",
			UnknownToken:       "[UNK]",
			PadToken:           "[PAD]",
		},
	}, vocab, backend.NewTensorF32([]int{len(vocab), dim}, tableVals), nil, nil)
	if err != nil {
		t.Fatalf("NewStaticEmbedder: %v", err)
	}

	datasetDir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(datasetDir, "qrels"), 0o755); err != nil {
		t.Fatal(err)
	}
	corpus := strings.Join([]string{
		`{"_id":"d1","title":"","text":"hello world"}`,
		`{"_id":"d2","title":"","text":"quick fox"}`,
		`{"_id":"d3","title":"","text":"other"}`,
	}, "\n") + "\n"
	queries := strings.Join([]string{
		`{"_id":"q1","text":"hello world"}`,
		`{"_id":"q2","text":"quick fox"}`,
	}, "\n") + "\n"
	qrels := "query-id\tcorpus-id\tscore\nq1\td1\t1\nq2\td2\t1\n"

	if err := os.WriteFile(filepath.Join(datasetDir, "corpus.jsonl"), []byte(corpus), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(datasetDir, "queries.jsonl"), []byte(queries), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(datasetDir, "qrels", "test.tsv"), []byte(qrels), 0o644); err != nil {
		t.Fatal(err)
	}

	rep, err := EvaluateStaticEmbedderRetrieval(context.Background(), se, StaticRetrievalEvalConfig{
		DatasetName:    "tiny-static-beir",
		DatasetDir:     datasetDir,
		Split:          "test",
		OutputDim:      16,
		BatchSize:      2,
		TopK:           100,
		TurboQuantBits: 4,
		Hybrid:         true,
		HybridAlpha:    0.5,
	})
	if err != nil {
		t.Fatalf("EvaluateStaticEmbedderRetrieval: %v", err)
	}
	if rep.Documents != 3 || rep.Queries != 2 || rep.OutputDim != 16 {
		t.Fatalf("unexpected report counts/dim: %+v", rep)
	}
	if rep.Dense.NDCGAt10 <= 0.99 || rep.Dense.MRRAt10 <= 0.99 || rep.Dense.RecallAt100 <= 0.99 {
		t.Fatalf("expected near-1.0 self-match metrics on tiny BEIR, got %+v", rep.Dense)
	}
	if rep.IngestDocsPerSecond <= 0 || rep.TurboQuant == nil || rep.Hybrid == nil {
		t.Fatalf("missing throughput/TurboQuant/hybrid results: %+v", rep)
	}
}

func TestOpenEmbedderPretrainedBERTBucketedOrderAndHostOnly(t *testing.T) {
	ctx := context.Background()
	sourceDir := writeSyntheticQuantizedBERTFixtureDir(t, 64, 16, 1, 2, 32, 32)
	if err := os.MkdirAll(filepath.Join(sourceDir, "1_Pooling"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(sourceDir, "1_Pooling", "config.json"), []byte(`{"pooling_mode_cls_token":false,"pooling_mode_mean_tokens":true}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(sourceDir, "sentence_bert_config.json"), []byte(`{"max_seq_length":32}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	plan, err := PlanPretrainedBERTImportFromDir(sourceDir, "Snowflake/snowflake-arctic-embed-xs")
	if err != nil {
		t.Fatal(err)
	}
	pkgPath := filepath.Join(t.TempDir(), "bucketed.mll")
	if _, err := ExportPretrainedBERTPackageFromDir(sourceDir, plan, pkgPath); err != nil {
		t.Fatal(err)
	}

	hostEmb, err := OpenEmbedder(ctx, pkgPath, WithHostOnly(), WithBatchSize(2))
	if err != nil {
		t.Fatalf("OpenEmbedder WithHostOnly: %v", err)
	}
	defer hostEmb.Close()

	if infoProv, ok := hostEmb.(EmbedderRuntimeInfoProvider); !ok || infoProv.RuntimeInfo().FullDeviceExecution {
		t.Fatalf("expected non-device RuntimeInfo on WithHostOnly, got ok=%t info=%+v", ok, infoProv)
	}

	// Mixed lengths (long, short, medium, long, short) to force reordering inside bucketed microbatches.
	texts := []string{
		"alpha beta gamma delta alpha beta gamma delta",
		"alpha",
		"alpha beta gamma",
		"delta gamma beta alpha delta gamma beta alpha",
		"beta",
	}
	gotBatch, err := hostEmb.EmbedBatch(ctx, "raw", texts)
	if err != nil {
		t.Fatalf("EmbedBatch: %v", err)
	}
	if len(gotBatch) != len(texts) {
		t.Fatalf("len=%d, want %d", len(gotBatch), len(texts))
	}
	for i, text := range texts {
		single, err := hostEmb.Embed(ctx, "raw", text)
		if err != nil {
			t.Fatalf("Embed(%d): %v", i, err)
		}
		var dot float64
		for d := range single {
			dot += float64(single[d]) * float64(gotBatch[i][d])
		}
		if dot < 0.99999 {
			t.Fatalf("row %d cosine mismatch after bucketed microbatching: %v", i, dot)
		}
	}
}
