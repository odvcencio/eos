package eosruntime

import (
	"context"
	"math"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
)

func TestOpenEmbedderProjection(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	path, hp := filepath.Join(dir, "base.mll"), filepath.Join(dir, "head.mll")
	se, _ := buildTestStaticEmbedderFixture(t, 64, 32, 32, "q8", true, true)
	if err := se.WriteFile(path); err != nil {
		t.Fatal(err)
	}
	base, err := OpenEmbedder(ctx, path)
	if err != nil {
		t.Fatal(err)
	}
	defer base.Close()
	weights := make([]float32, base.Dim()*7)
	for i := range weights {
		weights[i] = float32(math.Sin(float64(i)))
	}
	head, err := NewPretrainedBERTProjectionHead(base.Dim(), 7, weights)
	if err != nil {
		t.Fatal(err)
	}
	write := func() {
		t.Helper()
		if err := WritePretrainedBERTProjectionHeadFile(hp, head); err != nil {
			t.Fatal(err)
		}
	}
	reject := func(msg string, opts ...OpenEmbedderOption) {
		t.Helper()
		emb, err := OpenEmbedder(ctx, path, append(opts, WithProjectionHead(hp))...)
		if err == nil {
			emb.Close()
		}
		if err == nil || !strings.Contains(err.Error(), msg) {
			t.Fatalf("expected %q, got %v", msg, err)
		}
	}
	write()
	reject("model_sha256")
	head.Provenance = map[string]string{"model_sha256": strings.Repeat("0", 64)}
	write()
	reject("model_sha256")
	head.Provenance["model_sha256"] = base.Identity().PackageSHA256
	write()
	reject("omit --dim", WithOutputDim(7))
	reject("embedding_space_id", WithMaxLength(8))
	head.Provenance["embedding_space_id"] = "wrong"
	write()
	reject("embedding_space_id")
	head.Provenance["embedding_space_id"] = base.Identity().EmbeddingSpaceID
	write()
	open := func() Embedder {
		t.Helper()
		e, err := OpenEmbedder(ctx, path, WithProjectionHead(hp), WithBatchSize(2))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { e.Close() })
		return e
	}
	e := open()
	id := e.Identity()
	if e.Dim() != 7 || id.Dim != 7 || id.PackageSHA256 != base.Identity().PackageSHA256 || id.ProjectionSHA256 != head.IdentityHash() || id.EmbeddingSpaceID == base.Identity().EmbeddingSpaceID || open().Identity() != id {
		t.Fatalf("wrong identity: %+v", id)
	}
	info := e.(EmbedderRuntimeInfoProvider).RuntimeInfo()
	if info.FullDeviceExecution || !strings.Contains(info.ExecutionMode, "projection_cpu") {
		t.Fatal(info)
	}
	texts := []string{"hello world", "hello", "world"}
	raw, err := base.EmbedBatch(ctx, "document", texts)
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for range 4 {
		wg.Go(func() {
			rows, err := e.EmbedBatch(ctx, "document", texts)
			if err != nil {
				t.Error(err)
				return
			}
			for i, v := range raw {
				want := make([]float32, 7)
				for j := range want {
					var sum float64
					for k, x := range v {
						sum += float64(x) * float64(weights[k*7+j])
					}
					want[j] = float32(sum)
				}
				want = normalizeRetrievalVector(want)
				one, err := e.Embed(ctx, "query", texts[i])
				if err != nil || !slices.Equal(rows[i], want) || !slices.Equal(one, want) {
					t.Errorf("row %d: batch=%v single=%v want=%v err=%v", i, rows[i], one, want, err)
				}
			}
		})
	}
	wg.Wait()
	head.Weights[0]++
	write()
	if open().Identity().EmbeddingSpaceID == id.EmbeddingSpaceID {
		t.Fatal("distinct heads share an index space")
	}
	head.InputDim, head.OutputDim = head.OutputDim, head.InputDim
	write()
	reject("dimensions")
	if err := e.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := e.Embed(ctx, "query", "closed"); err == nil {
		t.Fatal("accepted request after close")
	}
}

func TestProjectionHeadOverflow(t *testing.T) {
	if _, err := NewPretrainedBERTProjectionHead(math.MaxInt/2+1, 2, nil); err == nil {
		t.Fatal("accepted overflowing dimensions")
	}
}
