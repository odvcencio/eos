//go:build linux && cgo

package cuda

import (
	"math"
	"math/rand"
	"os"
	"testing"
)

func TestDecoderKudaQ4Eligibility(t *testing.T) {
	d := &FastDecoderCUDA{}
	w := fastDecoderWeightGPU{format: "q4", groupSize: 64, rows: 5, cols: 192, dataPtr: 4, scalesPtr: 8}
	if d.canKudaQ4(w, 16, 0, 4) {
		t.Fatal("missing module")
	}
	d.kudaOps = &fastCustomModule{}
	if !d.canKudaQ4(w, 16, 0, 4) || d.canKudaQ4(w, 16, 8, 4) || d.canKudaQ4(w, 20, 0, 4) || d.canKudaQ4(w, 16, 0, 5) {
		t.Fatal("unexpected bias or alignment decision")
	}
	for _, change := range []func(*fastDecoderWeightGPU){
		func(w *fastDecoderWeightGPU) { w.format = "q8" },
		func(w *fastDecoderWeightGPU) { w.cols = 65 },
		func(w *fastDecoderWeightGPU) { w.groupSize = 32 },
		func(w *fastDecoderWeightGPU) { w.rows = 0 },
		func(w *fastDecoderWeightGPU) { w.dataPtr = 6 },
		func(w *fastDecoderWeightGPU) { w.scalesPtr = 0 },
	} {
		bad := w
		change(&bad)
		if d.canKudaQ4(bad, 16, 0, 4) {
			t.Fatalf("accepted %+v", bad)
		}
	}
}

func TestKudaHeadLayout(t *testing.T) {
	for _, tc := range []struct {
		width, q, kv int
		ok           bool
	}{
		{64, 20, 4, true}, {128, 16, 8, true}, {64, 4, 4, true}, {128, 4, 1, true},
		{96, 16, 8, false}, {128, 0, 1, false}, {64, 4, 0, false}, {64, 3, 2, false},
		{64, math.MaxInt32, 1, false}, {128, 1 << 24, 1 << 24, false},
	} {
		cfg := FastDecoderConfig{HeadDim: tc.width, NumAttentionHeads: tc.q, NumKeyValueHeads: tc.kv}
		if cfg.kudaHeads() != tc.ok {
			t.Errorf("unexpected head eligibility for %+v", tc)
		}
	}
}

func TestKudaPrefillGrid(t *testing.T) {
	c := FastDecoderConfig{HeadDim: 128, NumAttentionHeads: 16, NumKeyValueHeads: 8}
	for _, tc := range []struct {
		start, count, capacity int
		grid                   uint32
	}{
		{0, 1, 4, 0}, {0, 2, 4, 16}, {7, 4, 11, 16}, {7, 5, 12, 32}, {0, 1024, 1024, 4096},
		{-1, 2, 4, 0}, {1, 4, 4, 0}, {0, 2, 0, 0}, {0, 2, 1 << 31, 0},
		{0, math.MaxInt32, math.MaxInt32, 0}, {math.MaxInt32, 2, math.MaxInt32, 0},
	} {
		if got := c.kudaPrefillGrid(tc.start, tc.count, tc.capacity); got != tc.grid {
			t.Errorf("%+v: got %d blocks", tc, got)
		}
	}
	c.NumAttentionHeads = 1 << 23
	if c.kudaPrefillGrid(0, 2, 2) != 0 {
		t.Error("accepted overflowing query stride")
	}
}

func TestKudaTile(t *testing.T) {
	w := fastDecoderWeightGPU{format: "q4", groupSize: 64, rows: 1024, cols: 576, dataPtr: 16, scalesPtr: 32}
	for _, tc := range []struct {
		format              string
		tokens, rows, entry int
		blocks, threads     uint32
	}{
		{"q4", 16, 48, kdTCQ4, 2, 128},
		{"q8", 33, 1024, kdTCQ8, 64, 128},
		{"f32", 127, 4096, kdTCF32, 512, 128},
		{"q4", 128, 3072, kdTCQ4 + kdTCLarge, 96, 256},
		{"q8", 385, 1040, kdTCQ8 + kdTCLarge, 119, 256},
	} {
		m := w
		m.format, m.rows = tc.format, tc.rows
		if m.format == "f32" {
			m.groupSize, m.scalesPtr = 0, 0
		}
		entry, blocks, threads := m.kudaTile(48, 0, 64, tc.tokens)
		if entry != tc.entry || blocks != tc.blocks || threads != tc.threads {
			t.Errorf("%+v: entry %d, grid %d, threads %d", tc, entry, blocks, threads)
		}
	}
	for _, bad := range []struct {
		x, bias, out uint64
		tokens       int
	}{
		{0, 0, 64, 16}, {52, 0, 64, 16}, {48, 4, 64, 16}, {48, 0, 68, 16},
		{48, 0, 0, 16}, {48, 0, 64, 15}, {48, 0, 64, 1 << 31},
	} {
		if _, grid, _ := w.kudaTile(bad.x, bad.bias, bad.out, bad.tokens); grid != 0 {
			t.Errorf("accepted invalid projection %+v", bad)
		}
	}
	for _, change := range []func(*fastDecoderWeightGPU){
		func(w *fastDecoderWeightGPU) { w.groupSize = 32 },
		func(w *fastDecoderWeightGPU) { w.cols = 80 },
		func(w *fastDecoderWeightGPU) { w.rows = 17 },
		func(w *fastDecoderWeightGPU) { w.rows = 1 << 30 },
		func(w *fastDecoderWeightGPU) { w.scalesPtr = 0 },
		func(w *fastDecoderWeightGPU) { w.format = "f16" },
		func(w *fastDecoderWeightGPU) { w.format, w.dataPtr = "q8", 20 },
		func(w *fastDecoderWeightGPU) { w.format, w.dataPtr = "f32", 24 },
	} {
		bad := w
		change(&bad)
		if _, grid, _ := bad.kudaTile(48, 80, 64, math.MaxInt32); grid != 0 {
			t.Fatalf("accepted %+v", bad)
		}
	}
}

func TestDecoderKudaProjections(t *testing.T) {
	if os.Getenv("EOS_TEST_KUDA_CUDA") != "1" {
		t.Skip("set EOS_TEST_KUDA_CUDA=1 on a CUDA device")
	}
	t.Setenv("EOS_KUDA", "all")
	t.Setenv("EOS_DEC_NO_TC_PREFILL", "0")
	small := FastDecoderConfig{
		VocabSize: 1024, HiddenSize: 256, IntermediateSize: 576, NumHiddenLayers: 1,
		NumAttentionHeads: 4, NumKeyValueHeads: 2, HeadDim: 64,
		MaxPositionEmbeddings: 512, RMSNormEps: 1e-6, RopeTheta: 1e6,
	}
	large := small
	large.HiddenSize, large.IntermediateSize = 1024, 1536
	large.NumAttentionHeads, large.NumKeyValueHeads, large.HeadDim = 8, 8, 128
	const dp4a = 1<<kdQuant | 1<<kdNormQuant | 1<<kdDot | 1<<kdQKVDot | 1<<kdGateDot
	for _, tc := range []struct {
		name, format string
		cfg          FastDecoderConfig
		n, entry     int
		q8           uint64
	}{
		{"FP32", "f32", small, 17, kdTCF32, 0},
		{"Q8FP32", "q8", small, 33, kdTCQ8, 1<<kdMV | 1<<kdMV4 | 1<<kdQKV | 1<<kdGateFP},
		{"Q4DP4A", "q4", large, 385, kdTCQ4 + kdTCLarge, 0},
		{"Q8DP4A", "q8", large, 385, kdTCQ8 + kdTCLarge, dp4a},
		{"Q8NoTensorCores", "q8", large, 17, -1, dp4a},
		{"Q8Short", "q8", large, 7, -1, dp4a},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if tc.entry < 0 {
				t.Setenv("EOS_DEC_NO_TC_PREFILL", "1")
			}
			run := func(native bool) []float32 {
				d := makeSyntheticDecoder(t, tc.cfg, tc.format, 64, 42)
				defer d.Close()
				// SM 7.5 supports Q8 graph decode without Tensor Core prefill.
				useTC := tc.entry >= 0 && d.rt.ptr.major >= 8
				if !useTC && tc.format == "f32" {
					t.Skip("FP32 projection comparison requires SM 8.0 or newer")
				}
				if (d.kudaQ8 != nil) != (tc.format == "q8") {
					t.Fatal("unexpected Q8 module selection")
				}
				// Keep attention and cache operations identical. Only vary
				// prefill projections and the Q8 graph kernels.
				if native {
					proj, quant, q4, rows := d.kudaTC, d.kudaQ8, d.kudaQ4, d.kudaRows
					defer func() { d.kudaTC, d.kudaQ8, d.kudaQ4, d.kudaRows = proj, quant, q4, rows }()
					d.kudaTC, d.kudaQ8, d.kudaQ4, d.kudaRows = nil, nil, nil, nil
				}
				cache, err := d.NewKVCache(tc.n + 2)
				if err != nil {
					t.Fatal(err)
				}
				defer cache.Close()
				rng := rand.New(rand.NewSource(23))
				var all []float32
				for _, n := range []int{tc.n, 1, 1} {
					x := make([]float32, n*tc.cfg.HiddenSize)
					for i := range x {
						x[i] = rng.Float32() - 0.5
					}
					y, _, err := d.ForwardEmbeddings(x, cache, true)
					if err != nil {
						t.Fatal(err)
					}
					if len(y) != tc.cfg.VocabSize || n == 1 && cache.decodeGraphExec == nil {
						t.Fatalf("tokens %d, logits %d, graph %v", n, len(y), cache.decodeGraphExec)
					}
					all = append(all, y...)
				}
				if native {
					if (d.b2tc != nil) != useTC {
						t.Fatalf("native Tensor Core projection, expected enabled=%v", useTC)
					}
				} else {
					want := tc.q8<<kdQ8Base | 1<<(kdOpsCount+kdAppend)
					if tc.q8 == dp4a {
						want |= 1 << (kdOpsCount + kdAttentionQ8)
						expanded := d.kudaSubmitted&(1<<(kdRowsBase+kdRowsExpandQ8)) != 0
						if expanded == useTC || (d.dWScratch != 0) != expanded {
							t.Fatalf("TC=%t expanded=%t scratch=%d", useTC, expanded, d.dWScratchElems)
						}
						if d.kudaSubmitted&(1<<(kdOpsCount+kdAttention)) != 0 {
							t.Fatal("used separate attention for a packed Q8 graph")
						}
					}
					if tc.format == "q4" {
						want |= dp4a << kdQ4Base
					}
					if useTC {
						want |= 1 << (kdTCBase + tc.entry)
					} else if d.kudaSubmitted&((1<<kdTCCount-1)<<kdTCBase) != 0 {
						t.Fatal("unexpected Kuda Tensor Core projection")
					}
					if d.b2tc != nil || d.kudaSubmitted&want != want {
						t.Fatalf("Kuda submissions %b, need %b, CUDA projection fallback %v", d.kudaSubmitted, want, d.b2tc != nil)
					}
				}
				return all
			}
			want, got := run(true), run(false)
			var peak float64
			for i, v := range got {
				diff := math.Abs(float64(v - want[i]))
				if !(diff <= 5e-4) || tc.entry < 0 && math.Float32bits(v) != math.Float32bits(want[i]) {
					t.Fatalf("logit %d differs: %g vs %g", i, v, want[i])
				}
				peak = max(peak, diff)
			}
			t.Logf("%d logits, max absolute error %.7g", len(got), peak)
		})
	}
}

func TestDecoderKudaQ4Graph(t *testing.T) {
	if os.Getenv("EOS_TEST_KUDA_CUDA") != "1" {
		t.Skip("set EOS_TEST_KUDA_CUDA=1 on a CUDA device")
	}
	// Below the DP4A threshold, both paths receive the same FP32 inputs.
	cfg := FastDecoderConfig{
		VocabSize: 1024, HiddenSize: 256, IntermediateSize: 576, NumHiddenLayers: 2,
		NumAttentionHeads: 4, NumKeyValueHeads: 2, HeadDim: 64,
		MaxPositionEmbeddings: 128, RMSNormEps: 1e-6, RopeTheta: 1e6,
	}
	t.Run("full64", func(t *testing.T) { checkKudaGraph(t, cfg, true, false) })
	t.Run("optionalNorms", func(t *testing.T) { checkKudaGraph(t, cfg, true, true) })
	t.Run("looped128", func(t *testing.T) {
		c := cfg
		c.HeadDim = 128
		c.LoopEnd, c.LoopPasses = 2, 2
		c.SlidingWindowSize, c.GlobalLayerStride = 2, 2
		checkKudaGraph(t, c, true, false)
	})
	t.Run("fallback32", func(t *testing.T) {
		c := cfg
		c.HeadDim = 32
		checkKudaGraph(t, c, false, false)
	})
}

func checkKudaGraph(t *testing.T, cfg FastDecoderConfig, attention, optionalNorms bool) {
	t.Helper()
	run := func(t *testing.T, mode string, nativePrefill bool, steps []int) ([]float32, uint64) {
		t.Helper()
		t.Setenv("EOS_KUDA", mode)
		layers, finalNorm, head := syntheticDecoderWeights(cfg, "q4", 64, 42)
		if optionalNorms {
			// Compare absent weights with explicit unit scales on CUDA.
			for i := range layers {
				layers[i].QNorm, layers[i].KNorm = nil, nil
				for j := range layers[i].InputLayernorm {
					layers[i].InputLayernorm[j] = 1
					layers[i].PostAttentionLayernorm[j] = 1
				}
				if mode == "all" {
					layers[i].InputLayernorm, layers[i].PostAttentionLayernorm = nil, nil
				}
			}
		}
		d, err := NewFastDecoderCUDA(cfg, FastDecoderLinearWeight{}, layers, finalNorm, head)
		if err != nil {
			t.Fatal(err)
		}
		defer d.Close()
		if nativePrefill && d.rt.ptr.major < 8 {
			t.Skip("Tensor Core prefill requires SM 8.0 or newer")
		}
		if (d.kudaOps != nil) != (mode == "all") {
			t.Fatal("unexpected module selection")
		}
		cache, err := d.NewKVCache(66)
		if err != nil {
			t.Fatal(err)
		}
		defer cache.Close()
		rng := rand.New(rand.NewSource(23))
		var all []float32
		// Cross a tile boundary with a nonzero cache offset and return
		// to single-token graph replay after a second prompt chunk.
		for step, n := range steps {
			if step == 3 {
				if err := d.SetLogitRowRange(13, 37); err != nil {
					t.Fatal(err)
				}
			}
			x := make([]float32, n*cfg.HiddenSize)
			for i := range x {
				x[i] = rng.Float32() - 0.5
			}
			module, tc, rows := d.kudaAttn, d.kudaTC, d.kudaRows
			// Feed identical short-prompt projections into the cache for
			// the Tensor Core comparison. FP32 above and batch tests
			// compare the packed row kernels against CUDA separately.
			if nativePrefill && n >= 16 {
				d.kudaAttn, d.kudaTC, d.kudaRows = nil, nil, nil
			}
			got, _, err := d.ForwardEmbeddings(x, cache, true)
			d.kudaAttn, d.kudaTC, d.kudaRows = module, tc, rows
			if err != nil {
				t.Fatal(err)
			}
			if n >= 16 && d.rt.ptr.major >= 8 && os.Getenv("EOS_DEC_NO_TC_PREFILL") != "1" {
				if mode == "all" && !nativePrefill {
					if d.kudaSubmitted&(1<<(kdTCBase+kdTCQ4)) == 0 {
						t.Fatal("missing Kuda Tensor Core projection")
					}
				} else if d.b2tc == nil {
					t.Fatal("Tensor Core prefill silently fell back to scalar projections")
				}
			}
			want := cfg.VocabSize
			if step >= 3 {
				want = 37
			}
			if len(got) != want || n == 1 && cache.decodeGraphExec == nil {
				t.Fatalf("step %d, logits %d, graph %v", step, len(got), cache.decodeGraphExec)
			}
			all = append(all, got...)
		}
		var mask uint64
		if mode == "all" {
			n := kdOpsCount
			if attention {
				n += kdAttentionQ8 // Only the non-Q8 entries are expected here.
			}
			// The full 1024-row LM head uses the wide FP32 reduction.
			// Smaller outputs, including sliced logits, use the eight-column kernel.
			mask = (1<<n-1)&^(1<<kdMatvec) | 1<<(kdQ4Base+kdMV) | 1<<(kdQ4Base+kdQ4Narrow)
			for _, count := range steps {
				if count > 1 && (count < 16 || d.rt.ptr.major < 8 || os.Getenv("EOS_DEC_NO_TC_PREFILL") == "1") {
					mask |= 1 << (kdRowsBase + kdRowsQ4 + 2)
				}
			}
			if !nativePrefill && d.rt.ptr.major >= 8 && os.Getenv("EOS_DEC_NO_TC_PREFILL") != "1" {
				mask |= 1 << (kdTCBase + kdTCQ4)
			}
		}
		if d.kudaSubmitted != mask {
			t.Fatalf("Kuda submissions %07b, want %07b", d.kudaSubmitted, mask)
		}
		return all, d.WeightVRAMBytes()
	}
	compare := func(t *testing.T, mode string, nativePrefill bool, steps []int) {
		t.Helper()
		want, wb := run(t, mode, nativePrefill, steps)
		got, gb := run(t, "all", false, steps)
		if wb == 0 || wb != gb {
			t.Fatalf("weight bytes %d vs %d", wb, gb)
		}
		var peak float64
		for i, v := range got {
			diff := math.Abs(float64(v - want[i]))
			if !(diff <= 5e-4) {
				t.Fatalf("logit %d differs: %g vs %g", i, v, want[i])
			}
			peak = max(peak, diff)
		}
		t.Logf("%d logits, max absolute error %.7g, %d weight bytes", len(got), peak, gb)
	}
	t.Run("Default", func(t *testing.T) {
		// Start graph replay with 56 cached tokens. As the position
		// advances, each of eight warps gains its eighth visible row,
		// then the first two warps have a one-row tail.
		steps := []int{49, 1, 1, 5}
		for range 10 {
			steps = append(steps, 1)
		}
		compare(t, "0", false, steps)
	})
	mixed := []int{3, 1, 1, 5, 1, 1, 16, 1}
	t.Run("FP32", func(t *testing.T) {
		// Compare the two complete paths at matching activation precision.
		t.Setenv("EOS_DEC_NO_TC_PREFILL", "1")
		compare(t, "0", false, mixed)
	})
	if attention {
		t.Run("TensorCorePrefill", func(t *testing.T) {
			// FP16 projections can amplify small differences left in the
			// cache by earlier single-token kernels. Keep decode identical
			// and vary Tensor Core prefill and attention together at 16 tokens.
			t.Setenv("EOS_DEC_NO_TC_PREFILL", "0")
			compare(t, "all", true, mixed)
		})
	}
}

// Compare all three buffers before projection. A one-ULP attention change
// can cross the rounding boundary of a packed byte and compound in decode.
func TestDecoderKudaQ8Attention(t *testing.T) {
	if os.Getenv("EOS_TEST_KUDA_CUDA") != "1" {
		t.Skip("set EOS_TEST_KUDA_CUDA=1 on a CUDA device")
	}
	t.Setenv("EOS_KUDA", "all")
	cfg := FastDecoderConfig{
		VocabSize: 1024, HiddenSize: 512, IntermediateSize: 1024, NumHiddenLayers: 1,
		NumAttentionHeads: 4, NumKeyValueHeads: 2, HeadDim: 128,
		MaxPositionEmbeddings: 512, RMSNormEps: 1e-6, RopeTheta: 1e6,
	}
	d := makeSyntheticDecoder(t, cfg, "q8", 64, 42)
	defer d.Close()
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	check(d.ensureScratch(1))
	k := d.kernels
	stream := k.Stream()
	const capacity = 129
	rng := rand.New(rand.NewSource(831))
	fill := func(n int) []float32 {
		data := make([]float32, n)
		for i := range data {
			data[i] = 2*rng.Float32() - 1
		}
		return data
	}
	check(k.CopyF32(d.dQ, fill(d.qDim)))
	keys, err := k.UploadF32(fill(capacity * d.kvDim))
	check(err)
	defer k.Free(keys)
	values, err := k.UploadF32(fill(capacity * d.kvDim))
	check(err)
	defer k.Free(values)
	d.dPos, err = k.AllocI32(1)
	check(err)
	scale := float32(1 / math.Sqrt(float64(cfg.HeadDim)))
	buf := []struct {
		name string
		ptr  uint64
		n    int
	}{
		{"attention", d.dAttnOut, d.qDim}, {"bytes", d.dQX8, d.qDim / 4}, {"scales", d.dQXS, d.qDim / 64},
	}
	run := func(native bool, pos, window int) [][]float32 {
		t.Helper()
		check(k.CopyF32(d.dPos, []float32{math.Float32frombits(uint32(pos))}))
		for _, b := range buf {
			check(k.CopyF32(b.ptr, fill(b.n)))
		}
		if native {
			check(d.mod.LaunchTyped1D(stream, int(dikAttnDecodePosQ8F32), uint32(cfg.NumAttentionHeads), 256, []fastTypedArg{
				fastPtrArg(d.dQ), fastPtrArg(keys), fastPtrArg(values), fastPtrArg(d.dAttnOut),
				fastPtrArg(d.dQX8), fastPtrArg(d.dQXS), fastPtrArg(d.dPos),
				fastIntArg(cfg.NumAttentionHeads), fastIntArg(cfg.NumKeyValueHeads), fastFloatArg(scale), fastIntArg(window),
			}))
		} else {
			check(d.kudaAttendQ8(stream, keys, values, capacity, window, scale))
		}
		check(k.Sync())
		out := make([][]float32, len(buf))
		for i, b := range buf {
			out[i] = make([]float32, b.n)
			check(k.DownloadF32(out[i], b.ptr))
		}
		return out
	}
	for _, w := range [][2]int{{1, 0}, {8, 0}, {24, 0}, {25, 0}, {32, 0}, {33, 0}, {65, 0}, {129, 0}, {129, 31}, {129, 1}} {
		want, got := run(true, w[0]-1, w[1]), run(false, w[0]-1, w[1])
		for i, b := range buf {
			for j, v := range want[i] {
				if a, c := math.Float32bits(v), math.Float32bits(got[i][j]); a != c {
					t.Fatalf("tokens=%d window=%d %s[%d] CUDA %08x Kuda %08x", w[0], w[1], b.name, j, a, c)
				}
			}
		}
	}

	// A subnormal scale has an infinite reciprocal. Both CUDA and Kuda divide
	// directly in this case, matching bit-for-bit across both half-warps.
	check(k.CopyF32(d.dQ, make([]float32, d.qDim)))
	check(k.CopyF32(keys, make([]float32, d.kvDim)))
	v := make([]float32, d.kvDim)
	v[0], v[1], v[33] = 0x1p-122, 0x1p-124, -0x1p-124
	check(k.CopyF32(values, v))
	tinyWant, tiny := run(true, 0, 0), run(false, 0, 0)
	for i, b := range buf {
		for j, wv := range tinyWant[i] {
			if a, c := math.Float32bits(wv), math.Float32bits(tiny[i][j]); a != c {
				t.Fatalf("tiny %s[%d] CUDA %08x Kuda %08x", b.name, j, a, c)
			}
		}
	}
	if lo, hi := math.Float32bits(tiny[1][0]), math.Float32bits(tiny[1][8]); lo != 0x0000207f || hi != 0x0000e000 {
		t.Fatalf("packed tiny values %08x %08x, want 0000207f 0000e000", lo, hi)
	}
	if tiny[2][0] != v[0]*float32(1./127) || tiny[2][1] != 0 || math.Float32bits(tiny[1][16]) != 0 {
		t.Fatalf("unexpected tiny or zero scale %v, zero bytes %08x", tiny[2][:2], math.Float32bits(tiny[1][16]))
	}
}

// Keep all switches together here. A projection-only comparison would
// miss a different RMS reduction or rotary rounding feeding the quantizer.
func TestDecoderKudaQ8Replay(t *testing.T) {
	if os.Getenv("EOS_TEST_KUDA_CUDA") != "1" {
		t.Skip("set EOS_TEST_KUDA_CUDA=1 on a CUDA device")
	}
	// Q8 DP4A needs at least 1,024 columns in both Q and KV.
	const steps = 65
	cfg := FastDecoderConfig{
		VocabSize: 1024, HiddenSize: 1024, IntermediateSize: 1536, NumHiddenLayers: 2,
		NumAttentionHeads: 8, NumKeyValueHeads: 8, HeadDim: 128,
		MaxPositionEmbeddings: 128, RMSNormEps: 1e-6, RopeTheta: 1e6,
	}
	run := func(mode string) []float32 {
		t.Helper()
		t.Setenv("EOS_KUDA", mode)
		d := makeSyntheticDecoder(t, cfg, "q8", 64, 42)
		defer d.Close()
		cache, err := d.NewKVCache(steps)
		if err != nil {
			t.Fatal(err)
		}
		defer cache.Close()
		rng := rand.New(rand.NewSource(23))
		x := make([]float32, cfg.HiddenSize)
		var scores []float32
		for range steps {
			for i := range x {
				x[i] = rng.Float32() - 0.5
			}
			y, _, err := d.ForwardEmbeddings(x, cache, true)
			if err != nil {
				t.Fatal(err)
			}
			if len(y) != cfg.VocabSize || cache.decodeGraphExec == nil {
				t.Fatalf("mode %s got %d scores, graph %v", mode, len(y), cache.decodeGraphExec)
			}
			scores = append(scores, y...)
		}
		if (d.kudaSubmitted&(1<<(kdOpsCount+kdAttentionQ8)) != 0) != (mode == "all") {
			t.Fatalf("mode %s unexpected attention dispatch %b", mode, d.kudaSubmitted)
		}
		return scores
	}
	want, got := run("0"), run("all")
	for i, v := range want {
		if math.Float32bits(v) != math.Float32bits(got[i]) || math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("step %d logit %d CUDA %g Kuda %g", i/cfg.VocabSize, i%cfg.VocabSize, v, got[i])
		}
	}
}
