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
	d.kudaQ4 = &fastCustomModule{}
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
	run := func(mode string) ([]float32, uint64) {
		t.Setenv("EOS_KUDA", mode)
		d := makeSyntheticDecoder(t, cfg, "q4", 64, 42)
		defer d.Close()
		if (d.kudaQ4 != nil) != (mode == "all") {
			t.Fatal("unexpected module selection")
		}
		cache, err := d.NewKVCache(32)
		if err != nil {
			t.Fatal(err)
		}
		defer cache.Close()
		rng := rand.New(rand.NewSource(23))
		var all []float32
		for step, n := range []int{3, 1, 1, 1, 1} {
			if step == 3 {
				if err := d.SetLogitRowRange(13, 37); err != nil {
					t.Fatal(err)
				}
			}
			x := make([]float32, n*cfg.HiddenSize)
			for i := range x {
				x[i] = rng.Float32() - 0.5
			}
			got, _, err := d.ForwardEmbeddings(x, cache, true)
			if err != nil {
				t.Fatal(err)
			}
			want := cfg.VocabSize
			if step >= 3 {
				want = 37
			}
			if len(got) != want || step > 0 && cache.decodeGraphExec == nil {
				t.Fatalf("step %d, logits %d, graph %v", step, len(got), cache.decodeGraphExec)
			}
			all = append(all, got...)
		}
		return all, d.WeightVRAMBytes()
	}
	want, wb := run("0")
	got, gb := run("all")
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
