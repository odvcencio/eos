package codeindex

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	eosruntime "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backend"
)

func writeTempCodeFile(t *testing.T, root, rel, body string) {
	t.Helper()
	p := filepath.Join(root, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestCodeIndexBuildIncrementalAndSearch(t *testing.T) {
	ctx := context.Background()
	repo := t.TempDir()

	writeTempCodeFile(t, repo, "attention.go", `package kernels

// FlashAttentionForward computes tiled exact attention without materializing NxN matrix.
func FlashAttentionForward(q, k, v []float32) []float32 {
	out := make([]float32, len(q))
	for i := range q {
		out[i] = q[i] + k[i] + v[i]
	}
	return out
}
`)
	writeTempCodeFile(t, repo, "tokenizer.go", `package text

// EncodeWordPiece splits strings into wordpiece token identifiers.
func EncodeWordPiece(text string) []int {
	if text == "" {
		return nil
	}
	return []int{1, len(text)}
}
`)

	// Build a real sealed StaticEmbedder .mll with orthogonal token vectors matching our test code!
	vocab := []string{"[PAD]", "[UNK]", "flash", "attention", "forward", "tiled", "wordpiece", "tokenizer", "token"}
	const dim = 32
	table := make([]float32, len(vocab)*dim)
	for i := 2; i < len(vocab); i++ {
		table[i*dim+(i-2)] = 1.0
	}
	se, err := eosruntime.NewStaticEmbedder(eosruntime.StaticEmbedderConfig{
		ModelName: "test/codeindex-static",
		VocabSize: len(vocab),
		TokenDim:  dim,
		Pooling:   "mean",
		TokenizerConfig: eosruntime.HFWordPieceTokenizerConfig{
			DoLowerCase:        true,
			StripAccents:       true,
			ContinuationPrefix: "##",
			UnknownToken:       "[UNK]",
			PadToken:           "[PAD]",
		},
	}, vocab, backend.NewTensorF32([]int{len(vocab), dim}, table), nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	mllPath := filepath.Join(t.TempDir(), "static.mll")
	if err := se.WriteFile(mllPath); err != nil {
		t.Fatal(err)
	}
	emb, err := eosruntime.OpenEmbedder(ctx, mllPath)
	if err != nil {
		t.Fatal(err)
	}
	defer emb.Close()

	// 1. Initial index build with TurboQuant 5-bit.
	idx1, st1, err := BuildOrLoadIndex(ctx, emb, BuildOptions{Dir: repo, TQBits: 5})
	if err != nil {
		t.Fatalf("BuildOrLoadIndex 1: %v", err)
	}
	if st1.FilesScanned != 2 || st1.FilesReindexed != 2 || st1.ChunksEmbedded != 2 || st1.CacheHit {
		t.Fatalf("unexpected initial stats: %+v", st1)
	}

	// 2. Second build on unchanged repo must hit 100% file cache and embed 0 chunks.
	idx2, st2, err := BuildOrLoadIndex(ctx, emb, BuildOptions{Dir: repo, TQBits: 5})
	if err != nil {
		t.Fatalf("BuildOrLoadIndex 2: %v", err)
	}
	if !st2.CacheHit || st2.FilesReused != 2 || st2.FilesReindexed != 0 || st2.ChunksEmbedded != 0 {
		t.Fatalf("expected 100%% incremental cache hit, got %+v", st2)
	}

	// 3. Modify one file: only 1 file should re-embed.
	writeTempCodeFile(t, repo, "tokenizer.go", `package text

// EncodeWordPiece splits strings into wordpiece token identifiers quickly.
func EncodeWordPiece(text string) []int {
	if len(text) == 0 {
		return nil
	}
	return []int{2, len(text)}
}
`)
	_, st3, err := BuildOrLoadIndex(ctx, emb, BuildOptions{Dir: repo, TQBits: 5})
	if err != nil {
		t.Fatalf("BuildOrLoadIndex 3: %v", err)
	}
	if !st3.CacheHit || st3.FilesReused != 1 || st3.FilesReindexed != 1 || st3.ChunksEmbedded != 1 {
		t.Fatalf("expected partial incremental reindex (1 reused, 1 reindexed), got %+v", st3)
	}

	// 4. Hybrid and dense search should both rank FlashAttentionForward #1 for "flash attention tiled".
	for _, mode := range []string{"hybrid", "dense", "bm25"} {
		res, err := idx1.Search(ctx, emb, "flash attention tiled", SearchOptions{TopK: 2, Mode: mode})
		if err != nil {
			t.Fatalf("Search(%s): %v", mode, err)
		}
		if len(res) == 0 || !strings.Contains(res[0].Symbol, "FlashAttentionForward") || res[0].StartLine <= 0 {
			t.Fatalf("Search(%s) expected FlashAttentionForward #1 with line numbers, got %+v", mode, res)
		}
	}
	_ = idx2
}

func TestExtractGoFileSymbolsHandlesRawCUDAStrings(t *testing.T) {
	src := []byte(`package cuda

import "fmt"

// KernelConfig holds CUDA launch geometry.
type KernelConfig struct {
	BlockDim int
}

// Runner executes GPU kernels.
type Runner interface {
	Launch(cfg KernelConfig) error
}

const cudaSrc = ` + "`" + `
extern "C" __global__ void flash_attn_fwd(float* q, float* k, float* v) {
	int idx = threadIdx.x + blockIdx.x * blockDim.x;
	if (idx < 10) { q[idx] = k[idx] + v[idx]; }
}
` + "`" + `

// LaunchFlashFwd runs flash attention on GPU.
func LaunchFlashFwd(cfg KernelConfig) string {
	return fmt.Sprintf("block=%d len=%d", cfg.BlockDim, len(cudaSrc))
}

func (c KernelConfig) Threads() int { return c.BlockDim }
`)

	fsym, ok := ExtractGoFileSymbols("repo", "sample_linux.go", src)
	if !ok {
		t.Fatalf("ExtractGoFileSymbols returned false")
	}
	if fsym.PackageName != "cuda" || len(fsym.Imports) != 1 || fsym.Imports[0] != "fmt" {
		t.Fatalf("unexpected package/imports: %+v", fsym)
	}
	if len(fsym.Types) != 2 || len(fsym.Functions) != 2 {
		t.Fatalf("expected 2 types and 2 functions, got types=%d funcs=%d", len(fsym.Types), len(fsym.Functions))
	}
	if fsym.Functions[0].Kind != "function" || fsym.Functions[1].Kind != "method" {
		t.Fatalf("unexpected function kinds: %+v", fsym.Functions)
	}

	largePath := filepath.Join("..", "backends", "cuda", "fast_embedder_trainer_linux.go")
	largeSrc, err := os.ReadFile(largePath)
	if err != nil {
		t.Fatalf("read %s: %v", largePath, err)
	}
	start := time.Now()
	largeSym, ok := ExtractGoFileSymbols("eos", "runtime/backends/cuda/fast_embedder_trainer_linux.go", largeSrc)
	elapsed := time.Since(start)
	if !ok || len(largeSym.Functions) == 0 || len(largeSym.Types) == 0 {
		t.Fatalf("expected valid Go symbols from %s, ok=%v types=%d funcs=%d", largePath, ok, len(largeSym.Types), len(largeSym.Functions))
	}
	if elapsed > time.Second {
		t.Fatalf("ExtractGoFileSymbols(%s) took too long: %s", largePath, elapsed)
	}
}

func TestGotreesitterV58ParsesLargeCUDAGoFile(t *testing.T) {
	largePath := filepath.Join("..", "backends", "cuda", "fast_embedder_trainer_linux.go")
	largeSrc, err := os.ReadFile(largePath)
	if err != nil {
		t.Fatalf("read %s: %v", largePath, err)
	}
	entry := DetectLanguage(largePath, largeSrc)
	if entry == nil {
		t.Fatalf("DetectLanguage(%s) returned nil", largePath)
	}
	start := time.Now()
	bt, err := ParseWithEntry(largeSrc, entry)
	elapsed := time.Since(start)
	if err != nil || bt == nil {
		t.Fatalf("ParseWithEntry(%s): err=%v bt=%v", largePath, err, bt)
	}
	defer bt.Release()
	if HasSyntaxError(bt.RootNode()) {
		t.Fatalf("ParseWithEntry(%s) reported syntax error under gotreesitter v0.58.0", largePath)
	}
	if elapsed > 10*time.Second {
		t.Fatalf("ParseWithEntry(%s) took %s (> 10s)", largePath, elapsed)
	}
	t.Logf("gotreesitter v0.58.0 parsed %s (%d bytes) cleanly in %s", largePath, len(largeSrc), elapsed)
}
