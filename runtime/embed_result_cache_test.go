package eosruntime

import (
	"context"
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
)

type cacheTestEmbedder struct {
	Embedder
	kind      string
	processed atomic.Int64
	fail      bool
}

func (e *cacheTestEmbedder) Identity() EmbedderIdentity {
	return EmbedderIdentity{Kind: e.kind, Dim: 3}
}
func (e *cacheTestEmbedder) Close() error { return nil }
func (e *cacheTestEmbedder) EmbedBatch(ctx context.Context, role string, texts []string) ([][]float32, error) {
	e.processed.Add(int64(len(texts)))
	if e.fail {
		return nil, errors.New("test inference failure")
	}
	rows := make([][]float32, len(texts))
	for i, text := range texts {
		rows[i] = []float32{3, 4, float32(len(role) + len(text))}
	}
	return rows, nil
}

func TestEmbeddingResultCache(t *testing.T) {
	for _, kind := range []string{EmbedderKindStatic, EmbedderKindOmni, EmbedderKindPretrainedBERT, EmbedderKindLegacyEmbedding, EmbedderKindDecoder} {
		t.Run(kind, func(t *testing.T) {
			a, b := &cacheTestEmbedder{kind: kind}, &cacheTestEmbedder{kind: kind}
			ctx := context.Background()
			srv, err := NewEmbedServer(ctx, EmbedServerConfig{Models: map[string]Embedder{"a": a, "b": b}, EmbeddingCacheBytes: embeddingRowBytes(3) * 2})
			if err != nil {
				t.Fatal(err)
			}
			defer srv.Close()
			slot := srv.models["a"]
			query := EmbeddingRoleQuery
			fetch := func(alias, role string, dim int, input ...string) [][]float32 {
				t.Helper()
				vecs, err := srv.models[alias].embedTexts(ctx, role, dim, input)
				if err != nil {
					t.Fatal(err)
				}
				return vecs
			}
			rows := fetch("a", query, 0, "x", "yy", "x")
			rows[0][0] = 99
			if a.processed.Load() != 2 || rows[2][0] != 3 || rows[1][2] != rows[2][2]+1 {
				t.Fatalf("coalescing or row ownership: %v", rows)
			}
			projected := fetch("a", query, 2, "x")[0]
			if !slices.Equal(projected, []float32{.6, .8}) || a.processed.Load() != 2 {
				t.Fatalf("projection: %v", projected)
			}
			if v := fetch("b", query, 0, "x"); b.processed.Load() != 1 || v[0][0] != 3 {
				t.Fatal("aliased models")
			}
			rows = fetch("a", query, 0, "x", "yy", "x")
			if a.processed.Load() != 3 || rows[0][0] != 3 || rows[1][2] != rows[2][2]+1 {
				t.Fatalf("mixed hits and LRU: %v", rows)
			}
			rows[0][0] = 77
			if rows[2][0] != 3 {
				t.Fatal("cached duplicate rows share backing storage")
			}
			if v := fetch("a", EmbeddingRoleDocument, 0, "x"); v[0][2] == rows[0][2] || a.processed.Load() != 4 {
				t.Fatal("role collision")
			}
			if slot.cache.used > slot.cache.budget {
				t.Fatal("cache exceeded shared budget")
			}
			canceled, cancel := context.WithCancel(ctx)
			cancel()
			if _, err := slot.embedTexts(canceled, EmbeddingRoleDocument, 0, []string{"x"}); !errors.Is(err, context.Canceled) {
				t.Fatalf("canceled: %v", err)
			}
		})
	}
}

func TestEmbeddingResultCacheFailureAndBudget(t *testing.T) {
	for _, budget := range []int64{-1, 0, 1, 4096} {
		e := &cacheTestEmbedder{kind: EmbedderKindOmni, fail: true}
		ctx := context.Background()
		srv, err := NewEmbedServer(ctx, EmbedServerConfig{Models: map[string]Embedder{"m": e}, EmbeddingCacheBytes: budget})
		if budget < 0 {
			if err == nil {
				t.Fatal("accepted a negative budget")
			}
			continue
		}
		if err != nil {
			t.Fatal(err)
		}
		slot := srv.models["m"]
		embed := func() error { _, err := slot.embedTexts(ctx, EmbeddingRoleRaw, 0, []string{"repeat"}); return err }
		if embed() == nil {
			t.Fatal("hidden backend failure")
		}
		e.fail = false
		if err := embed(); err != nil {
			t.Fatal(err)
		}
		var wg sync.WaitGroup
		for range 16 {
			wg.Go(func() {
				if err := embed(); err != nil {
					t.Error(err)
				}
			})
		}
		wg.Wait()
		want := int64(18)
		if budget >= embeddingRowBytes(3) {
			want = 2
		}
		if e.processed.Load() != want {
			t.Fatalf("budget %d processed %d, want %d", budget, e.processed.Load(), want)
		}
		srv.Close()
	}
}

// EOS_BENCH_EMBEDDER selects a local model. Both runs use a warmed model
// and the same texts. Timings exclude HTTP encoding and model loading.
func BenchmarkRepeatedEmbeddings(b *testing.B) {
	path := os.Getenv("EOS_BENCH_EMBEDDER")
	if path == "" {
		b.Skip("set EOS_BENCH_EMBEDDER to a local embedding model")
	}
	ctx := context.Background()
	texts := make([]string, 16)
	for i := range texts {
		texts[i] = fmt.Sprintf("Document %d. ", i) + strings.Repeat("Find the best way to cache and reuse embeddings on consumer hardware. ", 4)
	}
	var reference [][]float32
	for _, budget := range []int64{0, 1 << 20} {
		b.Run(fmt.Sprintf("CacheBytes%d", budget), func(b *testing.B) {
			emb, err := OpenEmbedder(ctx, path, WithHostOnly())
			if err != nil {
				b.Fatal(err)
			}
			srv, err := NewEmbedServer(ctx, EmbedServerConfig{Models: map[string]Embedder{"m": emb}, EmbeddingCacheBytes: budget})
			if err != nil {
				b.Fatal(err)
			}
			defer srv.Close()
			run := func() [][]float32 {
				rows, err := srv.models["m"].embedTexts(ctx, EmbeddingRoleDocument, 0, texts)
				if err != nil {
					b.Fatal(err)
				}
				return rows
			}
			rows := run()
			if reference == nil {
				reference = rows
			}
			for _, batch := range [][][]float32{rows, run()} {
				if !slices.EqualFunc(batch, reference, slices.Equal[[]float32]) {
					b.Fatal("embedding vectors changed")
				}
			}
			b.ReportAllocs()
			for b.Loop() {
				run()
			}
		})
	}
}

func TestEmbeddingResultCacheLastHitWins(t *testing.T) {
	ctx := context.Background()
	e := &cacheTestEmbedder{kind: EmbedderKindOmni}
	srv, err := NewEmbedServer(ctx, EmbedServerConfig{Models: map[string]Embedder{"m": e}, EmbeddingCacheBytes: 2 * embeddingRowBytes(3)})
	if err != nil {
		t.Fatal(err)
	}
	defer srv.Close()
	for _, texts := range [][]string{{"x", "y"}, {"x", "y", "x"}, {"z"}, {"x"}} {
		if _, err := srv.models["m"].embedNative(ctx, EmbeddingRoleDocument, texts); err != nil {
			t.Fatal(err)
		}
	}
	if got := e.processed.Load(); got != 3 {
		t.Fatalf("processed %d texts, want 3", got)
	}
}

func BenchmarkEmbeddingResultBatch(b *testing.B) {
	for _, unique := range []int{1, 4, 64} {
		b.Run(fmt.Sprintf("unique%d", unique), func(b *testing.B) {
			ctx := context.Background()
			e := &cacheTestEmbedder{kind: EmbedderKindOmni}
			srv, err := NewEmbedServer(ctx, EmbedServerConfig{Models: map[string]Embedder{"m": e}, EmbeddingCacheBytes: 1 << 20})
			if err != nil {
				b.Fatal(err)
			}
			defer srv.Close()
			texts := make([]string, 64)
			for i := range texts {
				texts[i] = fmt.Sprintf("%d%s", i%unique, strings.Repeat("example ", 512))
			}
			run := func() {
				if _, err := srv.models["m"].embedNative(ctx, EmbeddingRoleDocument, texts); err != nil {
					b.Fatal(err)
				}
			}
			run()
			b.ReportAllocs()
			for b.Loop() {
				run()
			}
		})
	}
}
