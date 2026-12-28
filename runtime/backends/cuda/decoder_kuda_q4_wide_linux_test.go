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
	// A narrow output still qualifies for the word-at-a-time kernel,
	// but cannot be grouped with wide matrices.
	narrow := w
	narrow.rows = 257
	if !d.canKudaQ4FP32(narrow, 16, 0, 4) || d.canKudaQ4Wide(narrow, 16, 0, 4) {
		t.Fatal("expected only the narrow Q4 kernel")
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
	// A calibrated Q8 first query must not hide a wide Q4 LM head.
	layers, norm, head := syntheticDecoderWeights(cfg, "q4", 64, 41)
	layers[0].QProj = makeSyntheticFastDecoderLinear(rand.New(rand.NewSource(12)), cfg.HiddenSize, cfg.HiddenSize, "q8", 64)
	d, err := NewFastDecoderCUDA(cfg, FastDecoderLinearWeight{}, layers, norm, head)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	if d.kudaQ4 == nil || d.kudaQ8 == nil {
		t.Fatal("mixed model needs both projection modules")
	}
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
	run := func(kuda bool, b uint64, rows, entry int) []float32 {
		ops, rowModule, q4 := d.kudaOps, d.kudaRows, d.kudaQ4
		defer func() { d.kudaOps, d.kudaRows, d.kudaQ4 = ops, rowModule, q4 }()
		if !kuda {
			d.kudaOps, d.kudaRows, d.kudaQ4 = nil, nil, nil
		}
		out, err := d.kernels.AllocF32(cfg.VocabSize)
		if err != nil {
			t.Fatal(err)
		}
		defer d.kernels.Free(out)
		d.kudaSubmitted = 0
		w := d.lmHead
		w.rows = rows
		if err := d.linearProject(d.kernels.Stream(), x, w, b, out, 1, rows, cfg.HiddenSize); err != nil {
			t.Fatal(err)
		}
		if err := d.kernels.Sync(); err != nil {
			t.Fatal(err)
		}
		if kuda && d.kudaSubmitted != 1<<(kdQ4Base+entry) {
			t.Fatalf("expected entry %d, submissions %x", entry, d.kudaSubmitted)
		}
		y := make([]float32, rows)
		if err := d.kernels.DownloadF32(y, out); err != nil {
			t.Fatal(err)
		}
		return y
	}
	for _, tc := range []struct{ rows, entry int }{{257, kdQ4Narrow}, {1023, kdQ4Narrow}, {1024, kdMV}, {1025, kdMV}} {
		for _, b := range []uint64{0, bias} {
			want, got := run(false, b, tc.rows, tc.entry), run(true, b, tc.rows, tc.entry)
			for i, v := range want {
				if math.Float32bits(v) != math.Float32bits(got[i]) {
					t.Fatalf("row %d got %g want %g", i, got[i], v)
				}
			}
		}
	}
}

func TestKudaQ4GroupFallback(t *testing.T) {
	w := fastDecoderWeightGPU{format: "q4", groupSize: 64, rows: 1025, cols: 1088, dataPtr: 16, scalesPtr: 4}
	d := &FastDecoderCUDA{cfg: FastDecoderConfig{HiddenSize: w.cols}, dXNorm: 16, kudaQ4: &fastCustomModule{}}
	a := kudaWideOutput{&w, w.rows, 0, 4}
	check := func(tokens int, b kudaWideOutput) {
		t.Helper()
		if grouped, err := d.projectKudaQ4Group(0, tokens, a, b); grouped || err != nil {
			t.Fatalf("expected fallback before any launch, grouped=%v err=%v", grouped, err)
		}
	}
	check(2, a)
	d.activeLoRAs = []fastDecoderLoRAAdapterGPU{{}}
	check(1, a)
	d.activeLoRAs = nil
	check(1, kudaWideOutput{&w, 1024, 0, 8})
	for _, change := range []func(*fastDecoderWeightGPU){
		func(v *fastDecoderWeightGPU) { v.format = "q8" },
		func(v *fastDecoderWeightGPU) { v.cols += 64 },
		func(v *fastDecoderWeightGPU) { v.rows = math.MaxInt32 },
	} {
		b := w
		change(&b)
		check(1, kudaWideOutput{&b, b.rows, 0, 8})
	}
}

func TestDecoderKudaQ4Group(t *testing.T) {
	if os.Getenv("EOS_TEST_KUDA_CUDA") != "1" {
		t.Skip("set EOS_TEST_KUDA_CUDA=1 on a CUDA device")
	}
	t.Setenv("EOS_KUDA", "all")
	cfg := FastDecoderConfig{VocabSize: 1025, HiddenSize: 1024, IntermediateSize: 1088, NumHiddenLayers: 1, NumAttentionHeads: 16, NumKeyValueHeads: 8, HeadDim: 64, MaxPositionEmbeddings: 128, RMSNormEps: 1e-6, RopeTheta: 1e6}
	d := makeSyntheticDecoder(t, cfg, "q4", 64, 20)
	defer d.Close()
	rng := rand.New(rand.NewSource(6))
	input := make([]float32, cfg.HiddenSize)
	for i := range input {
		input[i] = rng.Float32() - .5
	}
	x, err := d.kernels.UploadF32(input)
	if err != nil {
		t.Fatal(err)
	}
	defer d.kernels.Free(x)
	old := d.dXNorm
	d.dXNorm = x
	defer func() { d.dXNorm = old }()
	// The first projection ends inside a block. Exercise the transition
	// between rows of different matrices and the optional third output.
	var group []kudaWideOutput
	var want [][]float32
	for i, w := range []*fastDecoderWeightGPU{&d.lmHead, &d.layers[0].wGate, &d.layers[0].wUp} {
		out, err := d.kernels.AllocF32(w.rows)
		if err != nil {
			t.Fatal(err)
		}
		defer d.kernels.Free(out)
		var bias uint64
		if i != 1 {
			values := make([]float32, w.rows)
			for j := range values {
				values[j] = rng.Float32()
			}
			bias, err = d.kernels.UploadF32(values)
			if err != nil {
				t.Fatal(err)
			}
			defer d.kernels.Free(bias)
		}
		if err := d.linearProject(d.kernels.Stream(), x, *w, bias, out, 1, w.rows, w.cols); err != nil {
			t.Fatal(err)
		}
		if err := d.kernels.Sync(); err != nil {
			t.Fatal(err)
		}
		ref := make([]float32, w.rows)
		if err := d.kernels.DownloadF32(ref, out); err != nil {
			t.Fatal(err)
		}
		group = append(group, kudaWideOutput{w, w.rows, bias, 0})
		want = append(want, ref)
	}
	for _, n := range []int{2, 3} {
		for i := range group[:n] {
			group[i].out, err = d.kernels.UploadF32(make([]float32, group[i].rows))
			if err != nil {
				t.Fatal(err)
			}
			defer d.kernels.Free(group[i].out)
		}
		d.kudaSubmitted = 0
		grouped, err := d.projectKudaQ4Group(d.kernels.Stream(), 1, group[:n]...)
		if err != nil || !grouped || d.kudaSubmitted != 1<<(kdQ4Base+kdQ4Multi) {
			t.Fatalf("grouped=%v mask=%x err=%v", grouped, d.kudaSubmitted, err)
		}
		if err := d.kernels.Sync(); err != nil {
			t.Fatal(err)
		}
		for i, p := range group[:n] {
			got := make([]float32, p.rows)
			if err := d.kernels.DownloadF32(got, p.out); err != nil {
				t.Fatal(err)
			}
			for j, v := range got {
				if math.Float32bits(v) != math.Float32bits(want[i][j]) {
					t.Fatalf("group of %d projection %d row %d got %g want %g", n, i, j, v, want[i][j])
				}
			}
		}
	}
}
