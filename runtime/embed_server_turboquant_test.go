package eosruntime

import (
	"context"
	"math"
	"os"
	"slices"
	"testing"
)

func TestEmbedServerTurboQuantReuse(t *testing.T) {
	ctx := context.Background()
	pkg := loadSyntheticTestLMPackage(t, "eos/cache-reuse")
	srv, err := NewEmbedServer(ctx, EmbedServerConfig{LMs: map[string]*PretrainedLMPackage{"lm": pkg, "alias": pkg}})
	if err != nil {
		t.Fatal(err)
	}
	defer srv.Close()
	slot := srv.lms["lm"]
	// Exercise the server's CUDA cache policy on CPU in every CI build.
	slot.cachedBackendName = "cuda"
	alias := srv.lms["alias"]
	alias.cachedBackendName = "cuda"
	if alias == slot || alias.embedServerDecoder != slot.embedServerDecoder {
		t.Fatal("aliases must share decoder state while keeping separate metrics")
	}
	prompt := []int32{2, 5, 1, 6, 9, 8}
	opts := GenerateOptions{MaxNewTokens: 3, KVCacheMode: KVCacheModeTurboQuant}
	check := func(tokens []int32) *DecoderKVCache {
		t.Helper()
		want, err := pkg.Model.Generate(tokens, opts)
		if err != nil {
			t.Fatal(err)
		}
		got, _, err := slot.generate(ctx, tokens, opts)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got.GeneratedTokens, want.GeneratedTokens) || got.KVCacheBytes != want.KVCacheBytes ||
			got.StopReason != want.StopReason || got.GeneratedText != want.GeneratedText {
			t.Fatalf("request changed with cache reuse: got %+v want %+v", got, want)
		}
		c := slot.tqCache
		if c == nil {
			t.Fatal("missing idle cache")
		}
		for l := range c.NumLayers() {
			if c.SeqLen(l) != 0 {
				t.Fatalf("retained tokens in layer %d", l)
			}
		}
		return c
	}
	first := check(prompt)
	if _, _, err := alias.generate(ctx, prompt[1:], opts); err != nil || alias.tqCache != first ||
		slot.requests.Load() != 1 || alias.requests.Load() != 1 {
		t.Fatalf("alias failed to reuse the device cache independently: %v", err)
	}
	opts.TurboQuantBits = 4
	if check(prompt[3:]) != first {
		t.Fatal("shorter request with explicit default bits did not reuse cache")
	}
	opts.MaxNewTokens++
	if check(prompt) == first {
		t.Fatal("reused an undersized cache")
	}
	before := slot.tqCache
	opts.TurboQuantBits = 8
	if check(prompt) == before || slot.tqCache.TurboQuantBits() != 8 {
		t.Fatal("did not replace TQ4 on switch to TQ8")
	}
	opts.TurboQuantBits = 3
	if _, _, err := slot.generate(ctx, prompt, opts); err == nil || slot.tqCache != nil {
		t.Fatal("invalid precision should fail without retaining the old cache")
	}
	opts.TurboQuantBits = 4
	check(prompt)
	if _, _, err := slot.generate(ctx, []int32{math.MaxInt32}, opts); err == nil || slot.tqCache != nil {
		t.Fatal("failed generation retained cache")
	}
	check(prompt)
	if _, _, err := slot.generate(ctx, prompt, GenerateOptions{MaxNewTokens: 1}); err != nil || slot.tqCache != nil {
		t.Fatalf("dense request retained cache: %v", err)
	}
	check(prompt)
	if err := srv.Close(); err != nil || slot.tqCache != nil {
		t.Fatalf("close retained cache: %v", err)
	}
	if _, _, err := slot.generate(ctx, prompt, opts); err == nil || slot.tqCache != nil {
		t.Fatal("queued request allocated a new cache after close")
	}
}

func TestEmbedServerTurboQuantCUDA(t *testing.T) {
	if os.Getenv("EOS_TEST_KUDA_CUDA") != "1" {
		t.Skip("set EOS_TEST_KUDA_CUDA=1 on a CUDA device")
	}
	t.Setenv("EOS_KUDA", "turboquant")
	cfg := DecoderConfig{
		ModelType: "qwen3", VocabSize: 512, HiddenSize: 256, IntermediateSize: 768,
		NumHiddenLayers: 3, NumAttentionHeads: 4, NumKeyValueHeads: 2, HeadDim: 64,
		MaxPositionEmbeddings: 256, RMSNormEps: 1e-6, RopeTheta: 1000000, UseQKNorm: true,
	}
	model := buildSyntheticDecoderModel(t, cfg, 202607, WeightFormatQ4)
	defer model.Close()
	if err := model.EnableCUDA(); err != nil {
		t.Fatal(err)
	}
	// Only the second alias generates. Closing the first alias must release
	// the idle cache before destroying their shared CUDA context.
	srv, err := NewEmbedServer(context.Background(), EmbedServerConfig{LMs: map[string]*PretrainedLMPackage{
		"a": {Model: model, Tokenizer: &HFBPETokenizer{}},
		"b": {Model: model, Tokenizer: &HFBPETokenizer{}},
	}})
	if err != nil {
		t.Fatal(err)
	}
	defer srv.Close()
	slot := srv.lms["b"]
	for _, bits := range []int{4, 8} {
		opts := GenerateOptions{MaxNewTokens: 6, KVCacheMode: KVCacheModeTurboQuant, TurboQuantBits: bits}
		var device *cudaKVCacheState
		for _, prompt := range [][]int32{{13, 8, 5, 3, 2, 1}, {77}, {19, 21, 8}} {
			want, err := model.Generate(prompt, opts)
			if err != nil {
				t.Fatal(err)
			}
			got, _, err := slot.generate(context.Background(), prompt, opts)
			if err != nil {
				t.Fatal(err)
			}
			c := slot.tqCache
			if c == nil || c.cudaKV == nil || c.SeqLen(0) != 0 || (device != nil && c.cudaKV != device) {
				t.Fatalf("TQ%d cache was not reset and reused", bits)
			}
			device = c.cudaKV
			if !slices.Equal(got.GeneratedTokens, want.GeneratedTokens) || got.KVCacheBytes != want.KVCacheBytes {
				t.Fatalf("TQ%d: got %v want %v", bits, got, want)
			}
		}
	}
	if err := srv.Close(); err != nil || slot.tqCache != nil || !srv.lms["a"].closed {
		t.Fatalf("failed to release shared CUDA cache: %v", err)
	}
}
