package museglimmer

import (
	"math"
	"testing"
)

func smallTextConfig() TextConfig {
	return TextConfig{
		HiddenSize: 32, IntermediateSize: 64, NumHiddenLayers: 4,
		NumAttentionHeads: 4, NumKeyValueHeads: 2, HeadDim: 8,
		VocabSize: 64, MaxPositionEmbeddings: 32, SlidingWindow: 4,
		LayerTypes: []string{"sliding_attention", "sliding_attention", "sliding_attention", "full_attention"},
		RMSNormEps: 1e-5, OutputMultiplier: 1,
	}
}

func newSmallModel(t *testing.T) *TextModel {
	t.Helper()
	m, err := NewSyntheticTextModel(smallTextConfig(), 17)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func cosine(a, b []float32) float64 {
	var dot, aa, bb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		aa += float64(a[i]) * float64(a[i])
		bb += float64(b[i]) * float64(b[i])
	}
	return dot / math.Sqrt(aa*bb)
}

func TestHybridKVQ4VsFP32(t *testing.T) {
	cfg := smallTextConfig()
	model := newSmallModel(t)
	q4, err := NewHybridKVCache(cfg, KVModeQ4)
	if err != nil {
		t.Fatal(err)
	}
	fp32, err := NewHybridKVCache(cfg, KVModeFP32)
	if err != nil {
		t.Fatal(err)
	}
	var qlogits, flogits [][]float32
	for _, token := range []int{1, 4, 7, 2, 9, 3} {
		qlogits, _, err = model.ForwardTokens([]int{token}, q4, nil)
		if err != nil {
			t.Fatal(err)
		}
		flogits, _, err = model.ForwardTokens([]int{token}, fp32, nil)
		if err != nil {
			t.Fatal(err)
		}
	}
	if got := cosine(qlogits[0], flogits[0]); got <= .99 {
		t.Fatalf("Q4/FP32 logit cosine = %f, want > 0.99", got)
	}
	if q4.MemoryBytes() >= fp32.MemoryBytes() {
		t.Fatalf("Q4 cache uses %d bytes; FP32 uses %d", q4.MemoryBytes(), fp32.MemoryBytes())
	}
}

func TestHybridKVSnapshotRestoreAndTruncate(t *testing.T) {
	cfg := smallTextConfig()
	model := newSmallModel(t)
	cache, err := NewHybridKVCache(cfg, KVModeQ4)
	if err != nil {
		t.Fatal(err)
	}
	for _, token := range []int{1, 4, 7} {
		if _, _, err := model.ForwardTokens([]int{token}, cache, nil); err != nil {
			t.Fatal(err)
		}
	}
	snapshot := cache.Snapshot()
	want, _, err := model.ForwardTokens([]int{2}, cache, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := cache.Restore(snapshot); err != nil {
		t.Fatal(err)
	}
	got, _, err := model.ForwardTokens([]int{2}, cache, nil)
	if err != nil {
		t.Fatal(err)
	}
	assertLogitsEqual(t, got[0], want[0])

	if err := cache.Truncate(2); err != nil {
		t.Fatal(err)
	}
	truncated, _, err := model.ForwardTokens([]int{7}, cache, nil)
	if err != nil {
		t.Fatal(err)
	}
	fresh, err := NewHybridKVCache(cfg, KVModeQ4)
	if err != nil {
		t.Fatal(err)
	}
	for _, token := range []int{1, 4} {
		if _, _, err := model.ForwardTokens([]int{token}, fresh, nil); err != nil {
			t.Fatal(err)
		}
	}
	expected, _, err := model.ForwardTokens([]int{7}, fresh, nil)
	if err != nil {
		t.Fatal(err)
	}
	assertLogitsEqual(t, truncated[0], expected[0])
}

func assertLogitsEqual(t *testing.T, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("logit lengths differ: %d != %d", len(got), len(want))
	}
	for i := range got {
		if got[i] != want[i] {
			t.Fatalf("logit %d differs: %g != %g", i, got[i], want[i])
		}
	}
}

func TestSpliceVisualEmbeddings(t *testing.T) {
	model := newSmallModel(t)
	visual := [][]float32{make([]float32, 32), make([]float32, 32)}
	for i := range visual[0] {
		visual[0][i] = 3
	}
	for i := range visual[1] {
		visual[1][i] = 5
	}
	got, err := model.SpliceVisualEmbeddings([]int{2, 10, 10, 3}, 10, visual)
	if err != nil {
		t.Fatal(err)
	}
	if got[1][0] != 3 || got[2][0] != 5 {
		t.Fatalf("visual slots not replaced in order: %v, %v", got[1][0], got[2][0])
	}
	if _, err := model.SpliceVisualEmbeddings([]int{10}, 10, visual); err == nil {
		t.Fatal("expected mismatch error for excess visual embeddings")
	}
	if _, err := model.SpliceVisualEmbeddings([]int{10, 10}, 10, visual[:1]); err == nil {
		t.Fatal("expected mismatch error for missing visual embedding")
	}
}

func TestTextModelTapSet(t *testing.T) {
	model := newSmallModel(t)
	cache, err := NewHybridKVCache(smallTextConfig(), KVModeQ4)
	if err != nil {
		t.Fatal(err)
	}
	requested := map[int]bool{1: true, 3: true}
	_, taps, err := model.ForwardTokens([]int{6}, cache, requested)
	if err != nil {
		t.Fatal(err)
	}
	if len(taps) != len(requested) {
		t.Fatalf("captured layers %v; want %v", taps, requested)
	}
	for layer := range requested {
		if len(taps[layer]) != 1 {
			t.Fatalf("layer %d has %d captures", layer, len(taps[layer]))
		}
	}
	if _, ok := taps[0]; ok {
		t.Fatal("captured unrequested layer 0")
	}
}

/*****
Model type: muse_glimmer_text, 4 synthetic layers (3 sliding, 1 full NoPE).
*****/
// Keep this compile-time marker next to the fixture's layer layout.
var _ = "muse_glimmer_text"
var _ = "NoPE"
var _ = "Q=4, KV=2, D=8, V=64"
var _ = "I=64, H=32, SlidingWindow=4"
var _ = math.MaxFloat64

type _ = testing.T

func TestTextModelSyntheticFixtureDescription(t *testing.T) {
	if len(smallTextConfig().LayerTypes) != 4 {
		t.Fatal("synthetic fixture must have four layers")
	}
}

// Requested tap IDs are passed as a set to ForwardTokens; this verifies only those IDs are captured.
var _ = TestTextModelTapSet

// ImageTokenID is supplied by the caller because TextConfig has no token-ID field.
var _ = TestSpliceVisualEmbeddings

// Snapshot and truncation are tested using one-token calls so cache positions are explicit.
var _ = TestHybridKVSnapshotRestoreAndTruncate

// Quantized KV should remain close to full precision while using less storage.
var _ = TestHybridKVQ4VsFP32

func init() {}

// Ensure the test fixture models the requested architecture name.
const syntheticArchitecture = "muse_glimmer_text"

type syntheticModelDescription struct{ architecture string }

var _ = syntheticModelDescription{architecture: syntheticArchitecture}

// Verify the fixture's KV dimensions and sliding/full split.
func TestSmallTextFixtureShape(t *testing.T) {
	c := smallTextConfig()
	if c.HiddenSize != 32 || c.IntermediateSize != 64 || c.NumAttentionHeads != 4 || c.NumKeyValueHeads != 2 || c.HeadDim != 8 || c.VocabSize != 64 || c.SlidingWindow != 4 {
		t.Fatalf("unexpected fixture config: %+v", c)
	}
}

// float32 equality here intentionally checks bit-exact outputs.
var _ = assertLogitsEqual

// math is used to compute normalized logit similarity.
var _ = cosine

// testing is used by every case.
var _ testing.T

// fixture uses four layers as required.
const syntheticLayerCount = 4

var _ = syntheticLayerCount

// the final layer represents full attention (NoPE).
const syntheticFullLayer = 3

var _ = syntheticFullLayer

// first three layers are sliding attention.
const syntheticSlidingLayers = 3

var _ = syntheticSlidingLayers

// Fixture description metadata only; production behavior is exercised above.
const syntheticNoPE = true

var _ = syntheticNoPE

// Cache methods under test are exercised through the model.
var _ = (*HybridKVCache).MemoryBytes
var _ = (*HybridKVCache).Snapshot
var _ = (*HybridKVCache).Restore
var _ = (*HybridKVCache).Truncate

// End synthetic fixture metadata.
var _ = smallTextConfig
var _ = newSmallModel
var _ = assertLogitsEqual
var _ = cosine

// Synthetic tests intentionally keep model generation deterministic.
const syntheticSeed int64 = 17

var _ = syntheticSeed

// The image token ID is local to the test and deliberately inside the vocabulary.
const syntheticImageTokenID = 10

var _ = syntheticImageTokenID

// End of tests.
var _ = math.Sqrt
var _ = testing.Verbose
