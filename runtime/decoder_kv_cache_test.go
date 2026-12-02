package eosruntime

import (
	"math"
	"math/rand"
	"testing"
)

func cosineSimF32(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

func relL2ErrorF32(approx, ref []float32) float64 {
	var diffSq, refSq float64
	for i := range ref {
		d := float64(approx[i] - ref[i])
		diffSq += d * d
		refSq += float64(ref[i]) * float64(ref[i])
	}
	if refSq == 0 {
		return math.Sqrt(diffSq)
	}
	return math.Sqrt(diffSq) / math.Sqrt(refSq)
}

func TestDecoderKVCache_DenseAppendReadAndAttend(t *testing.T) {
	cache, err := NewDecoderKVCache(DecoderKVCacheConfig{
		NumLayers:  2,
		NumKVHeads: 2,
		HeadDim:    4,
		MaxSeqLen:  4,
		Mode:       KVCacheModeDense,
	})
	if err != nil {
		t.Fatalf("NewDecoderKVCache: %v", err)
	}

	k0 := []float32{1, 0, 0, 0, 0, 1, 0, 0}
	v0 := []float32{10, 20, 30, 40, 1, 2, 3, 4}
	k1 := []float32{0, 1, 0, 0, 1, 0, 0, 0}
	v1 := []float32{50, 60, 70, 80, 5, 6, 7, 8}

	if err := cache.Append(0, k0, v0); err != nil {
		t.Fatalf("Append 0: %v", err)
	}
	if err := cache.Append(0, k1, v1); err != nil {
		t.Fatalf("Append 1: %v", err)
	}
	if got := cache.SeqLen(0); got != 2 {
		t.Fatalf("SeqLen(0) = %d, want 2", got)
	}
	if got := cache.SeqLen(1); got != 0 {
		t.Fatalf("SeqLen(1) = %d, want 0", got)
	}

	keys, values, seqLen, err := cache.ReadLayer(0)
	if err != nil {
		t.Fatalf("ReadLayer(0): %v", err)
	}
	if seqLen != 2 || len(keys) != 16 || len(values) != 16 {
		t.Fatalf("unexpected ReadLayer dims: seqLen=%d lenK=%d lenV=%d", seqLen, len(keys), len(values))
	}

	// Query aligned strongly with k0 on head 0.
	qHead0 := []float32{20, 0, 0, 0}
	out0, err := cache.Attend(0, 0, qHead0)
	if err != nil {
		t.Fatalf("Attend head 0: %v", err)
	}
	// With dot(q, k0)/2 = 10 and dot(q, k1)/2 = 0, out0 should be very close to v0[:4].
	if cos := cosineSimF32(out0, v0[:4]); cos < 0.9999 {
		t.Fatalf("head 0 cosine = %v, out=%v want ~%v", cos, out0, v0[:4])
	}

	// Verify MaxSeqLen enforcement.
	for i := 0; i < 2; i++ {
		if err := cache.Append(0, k0, v0); err != nil {
			t.Fatalf("Append %d: %v", i+2, err)
		}
	}
	if err := cache.Append(0, k0, v0); err == nil {
		t.Fatalf("expected error when exceeding MaxSeqLen")
	}

	cache.Reset()
	if cache.SeqLen(0) != 0 {
		t.Fatalf("expected SeqLen(0) == 0 after Reset, got %d", cache.SeqLen(0))
	}
}

func TestDecoderKVCache_TurboQuantQ4AndQ8ParityAndCompression(t *testing.T) {
	const (
		numLayers  = 2
		numKVHeads = 2
		headDim    = 64
		seqLen     = 48
	)

	rng := rand.New(rand.NewSource(12345))
	randVec := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		return v
	}

	dense, err := NewDecoderKVCache(DecoderKVCacheConfig{
		NumLayers:  numLayers,
		NumKVHeads: numKVHeads,
		HeadDim:    headDim,
		MaxSeqLen:  seqLen,
		Mode:       KVCacheModeDense,
	})
	if err != nil {
		t.Fatalf("dense cache: %v", err)
	}

	tqQ4, err := NewDecoderKVCache(DecoderKVCacheConfig{
		NumLayers:      numLayers,
		NumKVHeads:     numKVHeads,
		HeadDim:        headDim,
		MaxSeqLen:      seqLen,
		Mode:           KVCacheModeTurboQuant,
		TurboQuantBits: 4,
		Seed:           42,
	})
	if err != nil {
		t.Fatalf("tq q4 cache: %v", err)
	}

	tqQ8, err := NewDecoderKVCache(DecoderKVCacheConfig{
		NumLayers:      numLayers,
		NumKVHeads:     numKVHeads,
		HeadDim:        headDim,
		MaxSeqLen:      seqLen,
		Mode:           KVCacheModeTurboQuant,
		TurboQuantBits: 8,
		Seed:           42,
	})
	if err != nil {
		t.Fatalf("tq q8 cache: %v", err)
	}

	for pos := 0; pos < seqLen; pos++ {
		for l := 0; l < numLayers; l++ {
			k := randVec(numKVHeads * headDim)
			v := randVec(numKVHeads * headDim)
			if err := dense.Append(l, k, v); err != nil {
				t.Fatalf("dense append: %v", err)
			}
			if err := tqQ4.Append(l, k, v); err != nil {
				t.Fatalf("tqQ4 append: %v", err)
			}
			if err := tqQ8.Append(l, k, v); err != nil {
				t.Fatalf("tqQ8 append: %v", err)
			}
		}
	}

	// Query near one specific cached key to create realistic peaked attention weights.
	keysL1, _, _, err := dense.ReadLayer(1)
	if err != nil {
		t.Fatalf("ReadLayer: %v", err)
	}
	targetOffset := 17*numKVHeads*headDim + 1*headDim
	q := make([]float32, headDim)
	for d := 0; d < headDim; d++ {
		q[d] = keysL1[targetOffset+d]*1.5 + float32(rng.NormFloat64()*0.05)
	}

	outDense, err := dense.Attend(1, 1, q)
	if err != nil {
		t.Fatalf("dense attend: %v", err)
	}
	outQ4, err := tqQ4.Attend(1, 1, q)
	if err != nil {
		t.Fatalf("q4 attend: %v", err)
	}
	outQ8, err := tqQ8.Attend(1, 1, q)
	if err != nil {
		t.Fatalf("q8 attend: %v", err)
	}

	cosQ4 := cosineSimF32(outQ4, outDense)
	cosQ8 := cosineSimF32(outQ8, outDense)
	errQ4 := relL2ErrorF32(outQ4, outDense)
	errQ8 := relL2ErrorF32(outQ8, outDense)

	if cosQ4 < 0.96 {
		t.Fatalf("TurboQuant q4 attention cosine = %.4f, want >= 0.96", cosQ4)
	}
	if cosQ8 < 0.995 {
		t.Fatalf("TurboQuant q8 attention cosine = %.4f, want >= 0.995", cosQ8)
	}
	if errQ4 > 0.30 {
		t.Fatalf("TurboQuant q4 relative L2 error = %.4f, want <= 0.30", errQ4)
	}
	if errQ8 > 0.10 {
		t.Fatalf("TurboQuant q8 relative L2 error = %.4f, want <= 0.10", errQ8)
	}

	ratioQ4 := tqQ4.CompressionRatio()
	ratioQ8 := tqQ8.CompressionRatio()
	t.Logf("TurboQuant q4: cos=%.5f relL2=%.5f ratio=%.2fx (live=%dB vs dense=%dB)",
		cosQ4, errQ4, ratioQ4, tqQ4.LiveBytes(), dense.LiveBytes())
	t.Logf("TurboQuant q8: cos=%.5f relL2=%.5f ratio=%.2fx (live=%dB vs dense=%dB)",
		cosQ8, errQ8, ratioQ8, tqQ8.LiveBytes(), dense.LiveBytes())

	if ratioQ4 < 5.0 {
		t.Fatalf("TurboQuant q4 compression ratio = %.2fx, want >= 5.0x", ratioQ4)
	}
	if ratioQ8 < 3.0 {
		t.Fatalf("TurboQuant q8 compression ratio = %.2fx, want >= 3.0x", ratioQ8)
	}
}

func TestDecoderKVCache_SlidingWindowDenseAndTurboQuant(t *testing.T) {
	const (
		numKVHeads = 1
		headDim    = 16
		window     = 3
	)
	makeVec := func(val0, valRest float32) []float32 {
		v := make([]float32, headDim)
		v[0] = val0
		for i := 1; i < headDim; i++ {
			v[i] = valRest
		}
		return v
	}

	dense, err := NewDecoderKVCache(DecoderKVCacheConfig{
		NumLayers:    2,
		NumKVHeads:   numKVHeads,
		HeadDim:      headDim,
		MaxSeqLen:    8,
		Mode:         KVCacheModeDense,
		LayerWindows: []int{window, 0},
	})
	if err != nil {
		t.Fatalf("dense cache: %v", err)
	}
	tq, err := NewDecoderKVCache(DecoderKVCacheConfig{
		NumLayers:      2,
		NumKVHeads:     numKVHeads,
		HeadDim:        headDim,
		MaxSeqLen:      8,
		Mode:           KVCacheModeTurboQuant,
		TurboQuantBits: 8,
		Seed:           77,
		LayerWindows:   []int{window, 0},
	})
	if err != nil {
		t.Fatalf("tq cache: %v", err)
	}

	// Position 0 strongly aligns with q on dim 0 and carries v = +100.
	// Positions 1..3 carry v = -1. With window=3, attending at seqLen=4 must ignore pos 0 on layer 0.
	keys := [][]float32{
		makeVec(20.0, 0.0),
		makeVec(0.0, 1.0),
		makeVec(0.0, 1.0),
		makeVec(0.0, 1.0),
	}
	vals := [][]float32{
		makeVec(100.0, 100.0),
		makeVec(-1.0, -1.0),
		makeVec(-1.0, -1.0),
		makeVec(-1.0, -1.0),
	}
	for pos := 0; pos < 4; pos++ {
		for l := 0; l < 2; l++ {
			if err := dense.Append(l, keys[pos], vals[pos]); err != nil {
				t.Fatalf("dense.Append: %v", err)
			}
			if err := tq.Append(l, keys[pos], vals[pos]); err != nil {
				t.Fatalf("tq.Append: %v", err)
			}
		}
	}

	q := makeVec(20.0, 0.0)
	scale := float32(1.0 / math.Sqrt(headDim))

	// Layer 0 (window=3): pos 0 is outside the window -> output ~ -1.0.
	outDenseWin := make([]float32, headDim)
	if err := dense.AttendIntoWindow(outDenseWin, 0, 0, q, scale, window); err != nil {
		t.Fatalf("dense AttendIntoWindow: %v", err)
	}
	if math.Abs(float64(outDenseWin[0]-(-1.0))) > 1e-4 {
		t.Fatalf("dense SWA out[0] = %v, want -1.0 (pos 0 should be outside window)", outDenseWin[0])
	}

	outTQWin := make([]float32, headDim)
	if err := tq.AttendIntoWindow(outTQWin, 0, 0, q, scale, window); err != nil {
		t.Fatalf("tq AttendIntoWindow: %v", err)
	}
	if cos := cosineSimF32(outTQWin, outDenseWin); cos < 0.98 {
		t.Fatalf("tq SWA cosine = %.4f, want >= 0.98 (tq=%v dense=%v)", cos, outTQWin[:4], outDenseWin[:4])
	}

	// Layer 1 (global, window=0): pos 0 dominates -> output ~ +100.0.
	outDenseGlobal := make([]float32, headDim)
	if err := dense.AttendIntoWindow(outDenseGlobal, 1, 0, q, scale, 0); err != nil {
		t.Fatalf("dense AttendIntoWindow global: %v", err)
	}
	if outDenseGlobal[0] < 99.0 {
		t.Fatalf("dense global out[0] = %v, want ~100", outDenseGlobal[0])
	}
	outTQGlobal := make([]float32, headDim)
	if err := tq.AttendIntoWindow(outTQGlobal, 1, 0, q, scale, 0); err != nil {
		t.Fatalf("tq AttendIntoWindow global: %v", err)
	}
	if outTQGlobal[0] < 90.0 {
		t.Fatalf("tq global out[0] = %v, want > 90", outTQGlobal[0])
	}
}
