//go:build linux && cgo

package cuda

import (
	"math"
	"math/rand"
	"os"
	"testing"
)

func TestKudaQ4WideEligibility(t *testing.T) {
	w := fastDecoderWeightGPU{format: "q4", groupSize: 64, rows: 1025, cols: 1088, dataPtr: 16, scalesPtr: 4}
	d := &FastDecoderCUDA{}
	if d.canKudaQ4Wide(w, 16, 0, 4) {
		t.Fatal("missing Q4 module")
	}
	d.kudaQ4 = &fastCustomModule{}
	if !d.canKudaQ4Wide(w, 16, 0, 4) || !d.canKudaQ4Wide(w, 16, 4, 4) ||
		d.canKudaQ4Wide(w, 0, 0, 4) || d.canKudaQ4Wide(w, 20, 0, 4) || d.canKudaQ4Wide(w, 16, 1, 4) || d.canKudaQ4Wide(w, 16, 4, 0) {
		t.Fatal("input, bias or output eligibility")
	}
	for _, change := range []func(*fastDecoderWeightGPU){
		func(w *fastDecoderWeightGPU) { w.rows = 1023 }, func(w *fastDecoderWeightGPU) { w.cols = 1056 },
		func(w *fastDecoderWeightGPU) { w.groupSize = 32 }, func(w *fastDecoderWeightGPU) { w.dataPtr = 4 },
		func(w *fastDecoderWeightGPU) { w.format = "q8" },
	} {
		bad := w
		change(&bad)
		if d.canKudaQ4Wide(bad, 16, 0, 4) {
			t.Fatalf("accepted %+v", bad)
		}
	}
}

func TestDecoderKudaQ4Wide(t *testing.T) {
	if os.Getenv("EOS_TEST_KUDA_CUDA") != "1" {
		t.Skip("set EOS_TEST_KUDA_CUDA=1 on a CUDA device")
	}
	t.Setenv("EOS_KUDA", "all")
	// Three inactive warps in the final block still have to stage X.
	// The final tile contains just two 32-column chunks.
	cfg := FastDecoderConfig{VocabSize: 1025, HiddenSize: 1088, IntermediateSize: 1088, NumHiddenLayers: 1, NumAttentionHeads: 17, NumKeyValueHeads: 1, HeadDim: 64, MaxPositionEmbeddings: 128, RMSNormEps: 1e-6, RopeTheta: 1e6}
	d := makeSyntheticDecoder(t, cfg, "q4", 64, 41)
	defer d.Close()
	rng := rand.New(rand.NewSource(568))
	upload := func(n int) uint64 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		ptr, err := d.kernels.UploadF32(v)
		if err != nil {
			t.Fatal(err)
		}
		return ptr
	}
	x := upload(cfg.HiddenSize)
	defer d.kernels.Free(x)
	bias := upload(cfg.VocabSize)
	defer d.kernels.Free(bias)
	run := func(kuda bool, b uint64) []float32 {
		ops, rows, q4 := d.kudaOps, d.kudaRows, d.kudaQ4
		defer func() { d.kudaOps, d.kudaRows, d.kudaQ4 = ops, rows, q4 }()
		if !kuda {
			d.kudaOps, d.kudaRows, d.kudaQ4 = nil, nil, nil
		}
		out, err := d.kernels.AllocF32(cfg.VocabSize)
		if err != nil {
			t.Fatal(err)
		}
		defer d.kernels.Free(out)
		d.kudaSubmitted = 0
		if err := d.linearProject(d.kernels.Stream(), x, d.lmHead, b, out, 1, cfg.VocabSize, cfg.HiddenSize); err != nil {
			t.Fatal(err)
		}
		if err := d.kernels.Sync(); err != nil {
			t.Fatal(err)
		}
		if kuda && d.kudaSubmitted != 1<<(kdQ4Base+kdMV) {
			t.Fatalf("expected wide kernel, submissions %x", d.kudaSubmitted)
		}
		y := make([]float32, cfg.VocabSize)
		if err := d.kernels.DownloadF32(y, out); err != nil {
			t.Fatal(err)
		}
		return y
	}
	for _, b := range []uint64{0, bias} {
		want, got := run(false, b), run(true, b)
		for i, v := range want {
			if math.Float32bits(v) != math.Float32bits(got[i]) {
				t.Fatalf("row %d got %g want %g", i, got[i], v)
			}
		}
	}
}
