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
			module := d.kudaAttn
			if nativePrefill && n > 1 {
				d.kudaAttn = nil
			}
			got, _, err := d.ForwardEmbeddings(x, cache, true)
			d.kudaAttn = module
			if err != nil {
				t.Fatal(err)
			}
			if n >= 16 && d.rt.ptr.major >= 8 && os.Getenv("EOS_DEC_NO_TC_PREFILL") != "1" && d.b2tc == nil {
				t.Fatal("Tensor Core prefill silently fell back to scalar projections")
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
		var mask uint8
		if mode == "all" {
			n := kdOpsCount
			if attention {
				n += kdAttnCount
			}
			mask = (1 << n) - 1
			if nativePrefill {
				mask &^= 1 << (kdOpsCount + kdPrefill)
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
			// and vary only the attention implementation on prompt chunks.
			t.Setenv("EOS_DEC_NO_TC_PREFILL", "0")
			compare(t, "all", true, mixed)
		})
	}
}
