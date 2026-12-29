//go:build linux && cgo

package cuda

import (
	"errors"
	"fmt"
	"math"
	"math/rand"
	"os"
	"testing"
)

func TestKudaRowTiles(t *testing.T) {
	w := fastDecoderWeightGPU{format: "q4", rows: 17, cols: 72, groupSize: 24, dataPtr: 16, scalesPtr: 32}
	check := func(tokens, want int, blocks uint32) {
		t.Helper()
		entry, grid := w.kudaRowTile(16, 0, 32, tokens)
		if entry != want || grid != blocks {
			t.Fatalf("%+v tokens=%d got %d,%d want %d,%d", w, tokens, entry, grid, want, blocks)
		}
	}
	check(1, kdRowsQ4+1, 5)
	check(3, kdRowsQ4+2, 5)
	check(9, kdRowsQ4+2, 13)
	w.groupSize = 23
	check(3, kdRowsQ4, 13)
	w.cols = 73
	check(4, kdRowsQ4, 17)
	w.format = "q8"
	check(4, kdRowsQ8, 17)
	w.format, w.groupSize, w.scalesPtr = "f32", 0, 0
	check(4, kdRowsF32, 17)
	w.rows = math.MaxInt32
	check(2, 0, 0)
	w.cols = 64
	check(9, 0, 0)
}

func TestDecoderKudaBatch(t *testing.T) {
	if os.Getenv("EOS_TEST_KUDA_CUDA") != "1" {
		t.Skip("set EOS_TEST_KUDA_CUDA=1 on a CUDA device")
	}
	t.Setenv("EOS_DEC_NO_BATCH_GRAPH", "0")
	cfg := FastDecoderConfig{VocabSize: 256, HiddenSize: 256, IntermediateSize: 512, NumHiddenLayers: 1,
		NumAttentionHeads: 4, NumKeyValueHeads: 2, HeadDim: 64,
		MaxPositionEmbeddings: 128, RMSNormEps: 1e-6, RopeTheta: 1e6}
	for _, tc := range []struct {
		format      string
		group, base int
	}{{"q4", 64, kdRowsQ4}, {"q8", 32, kdRowsQ8}, {"f32", 64, kdRowsF32}} {
		t.Run(fmt.Sprint(tc.format, tc.group), func(t *testing.T) {
			run := func(mode string) []float32 {
				t.Setenv("EOS_KUDA", mode)
				d := makeSyntheticDecoder(t, cfg, tc.format, tc.group, 42)
				defer d.Close()
				var slots []*FastDecoderKVCache
				for range 9 {
					c, err := d.NewKVCache(32)
					if err != nil {
						t.Fatal(err)
					}
					defer c.Close()
					slots = append(slots, c)
				}
				rng := rand.New(rand.NewSource(777))
				var all []float32
				for _, b := range []int{2, 2, 3, 3, 5, 5, 9, 9} {
					x := make([]float32, b*cfg.HiddenSize)
					for i := range x {
						x[i] = rng.Float32() - .5
					}
					y, h, err := d.ForwardEmbeddingsBatch(x, slots[:b], true)
					if err != nil {
						t.Fatal(err)
					}
					if len(y) != b*cfg.VocabSize || len(h) != b*cfg.HiddenSize {
						t.Fatalf("batch %d returned %d logits %d hidden", b, len(y), len(h))
					}
					all = append(all, y...)
					all = append(all, h...)
				}
				if mode == "all" {
					mask := uint64(6) << (kdRowsBase + tc.base)
					if d.kudaSubmitted&mask != mask {
						t.Fatalf("missing row kernels %b", d.kudaSubmitted)
					}
				}
				for i, n := range []int{8, 8, 6, 4, 4, 2, 2, 2, 2} {
					if got := slots[i].SeqLen(0); got != n {
						t.Fatalf("slot %d has %d rows, want %d", i, got, n)
					}
				}
				return all
			}
			want, got := run("0"), run("all")
			peak := 0.
			for i, x := range got {
				diff := math.Abs(float64(x - want[i]))
				if !(diff <= 5e-4) {
					t.Fatalf("value %d differs by %g", i, diff)
				}
				peak = max(peak, diff)
			}
			t.Logf("%d results peak error %g", len(got), peak)
		})
	}
}

func TestDecoderProjectionBiasLength(t *testing.T) {
	cfg := FastDecoderConfig{HiddenSize: 384, IntermediateSize: 768, NumHiddenLayers: 1,
		NumAttentionHeads: 8, NumKeyValueHeads: 2, HeadDim: 64}
	for _, tc := range []struct {
		name string
		rows int
	}{
		{"Q", 512}, {"K", 128}, {"V", 128}, {"O", 384},
	} {
		l := FastDecoderLayerWeights{QBias: make([]float32, 512), KBias: make([]float32, 128),
			VBias: make([]float32, 128), OBias: make([]float32, 384)}
		fields := map[string]*[]float32{"Q": &l.QBias, "K": &l.KBias, "V": &l.VBias, "O": &l.OBias}
		*fields[tc.name] = make([]float32, tc.rows-1)
		d, err := NewFastDecoderCUDA(cfg, FastDecoderLinearWeight{}, []FastDecoderLayerWeights{l}, nil, FastDecoderLinearWeight{})
		if d != nil {
			d.Close()
		}
		want := fmt.Sprintf("layer 0: %s bias has %d values, want at least %d", tc.name, tc.rows-1, tc.rows)
		if err == nil || err.Error() != want {
			t.Fatalf("got %v, want %s", err, want)
		}
	}
}

func TestKudaExpandQ8Eligibility(t *testing.T) {
	d := &FastDecoderCUDA{}
	w := fastDecoderWeightGPU{format: "q8", groupSize: 64, rows: 257, cols: 1088, dataPtr: 16, scalesPtr: 4}
	if d.canExpandPrefill(w, 7) {
		t.Fatal("expanded without Q8 DP4A decode")
	}
	d.q8DP4AWeights = true
	if !d.canExpandPrefill(w, 7) || d.canExpandPrefill(w, 1) || d.canExpandPrefill(w, math.MaxInt32) {
		t.Fatal("invalid token or output size decision")
	}
	d.prefillTQEnabled = true
	if d.canExpandPrefill(w, 7) {
		t.Fatal("expanded Q8 scratch when TurboQuant disables dense DP4A decode")
	}
	d.prefillTQEnabled = false
	badCfg := FastDecoderConfig{
		VocabSize: 16, HiddenSize: 4, IntermediateSize: 16, NumHiddenLayers: 1,
		NumAttentionHeads: 8, NumKeyValueHeads: 8,
	}
	if _, err := NewFastDecoderCUDA(badCfg, FastDecoderLinearWeight{}, make([]FastDecoderLayerWeights, 1), nil, FastDecoderLinearWeight{}); err == nil {
		t.Fatal("accepted inferred HeadDim=0")
	}
	ovfCfg := FastDecoderConfig{
		VocabSize: 16, HiddenSize: 16, IntermediateSize: 16, NumHiddenLayers: 1,
		NumAttentionHeads: (math.MaxInt32 / 2) + 1, NumKeyValueHeads: (math.MaxInt32 / 2) + 1, HeadDim: 2,
	}
	if _, err := NewFastDecoderCUDA(ovfCfg, FastDecoderLinearWeight{}, make([]FastDecoderLayerWeights, 1), nil, FastDecoderLinearWeight{}); err == nil {
		t.Fatal("accepted overflowing qDim")
	}
	for _, change := range []func(*fastDecoderWeightGPU){
		func(w *fastDecoderWeightGPU) { w.format = "q4" },
		func(w *fastDecoderWeightGPU) { w.cols-- },
		func(w *fastDecoderWeightGPU) { w.rows = math.MaxInt32 },
		func(w *fastDecoderWeightGPU) { w.groupSize = 32 },
		func(w *fastDecoderWeightGPU) { w.dataPtr++ },
		func(w *fastDecoderWeightGPU) { w.scalesPtr = 0 },
	} {
		bad := w
		change(&bad)
		if d.canExpandPrefill(bad, 7) {
			t.Fatalf("accepted %+v", bad)
		}
	}
}

func TestKudaMixedPrefillEligibility(t *testing.T) {
	d := &FastDecoderCUDA{mixedPrefill: true}
	for _, format := range []string{"q4", "q8"} {
		w := fastDecoderWeightGPU{format: format, groupSize: 64, rows: 257, cols: 1088, dataPtr: 16, scalesPtr: 4}
		if d.canExpandPrefill(w, 63) || !d.canExpandPrefill(w, 64) || d.canExpandPrefill(w, math.MaxInt32) {
			t.Fatalf("unexpected mixed prefill decision for %s", format)
		}
		w.cols--
		if d.canExpandPrefill(w, 256) {
			t.Fatal("accepted ragged group")
		}
	}
}

func TestDecoderKudaExpandMixed(t *testing.T) {
	if os.Getenv("EOS_TEST_KUDA_CUDA") != "1" {
		t.Skip("set EOS_TEST_KUDA_CUDA=1 on a CUDA device")
	}
	t.Setenv("EOS_KUDA", "all")
	t.Setenv("EOS_DEC_NO_TC_PREFILL", "1")
	cfg := FastDecoderConfig{
		VocabSize: 1024, HiddenSize: 1024, IntermediateSize: 1088, NumHiddenLayers: 1,
		NumAttentionHeads: 8, NumKeyValueHeads: 8, HeadDim: 128,
		MaxPositionEmbeddings: 512, RMSNormEps: 1e-6, RopeTheta: 1e6,
	}
	layers, norm, head := syntheticDecoderWeights(cfg, "q4", 64, 41)
	layers[0].QProj = makeSyntheticFastDecoderLinear(rand.New(rand.NewSource(12)), cfg.HiddenSize, cfg.HiddenSize, "q8", 64)
	d, err := NewFastDecoderCUDA(cfg, FastDecoderLinearWeight{}, layers, norm, head)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { d.Close() })
	if !d.mixedPrefill || d.q8DP4AWeights {
		t.Fatal("expected mixed prefill only")
	}
	checkExpandedRows(t, d, d.layers[0].wDown, 65, kdRowsExpandQ4)
	checkExpandedRows(t, d, d.layers[0].wq, 65, kdRowsExpandQ8)
}

func TestDecoderKudaExpandMixedFallback(t *testing.T) {
	if os.Getenv("EOS_TEST_KUDA_CUDA") != "1" {
		t.Skip("set EOS_TEST_KUDA_CUDA=1 on a CUDA device")
	}
	t.Setenv("EOS_KUDA", "all")
	t.Setenv("EOS_DEC_NO_TC_PREFILL", "1")
	cfg := FastDecoderConfig{
		VocabSize: 1024, HiddenSize: 1024, IntermediateSize: 1088, NumHiddenLayers: 1,
		NumAttentionHeads: 8, NumKeyValueHeads: 8, HeadDim: 128,
		MaxPositionEmbeddings: 512, RMSNormEps: 1e-6, RopeTheta: 1e6,
	}
	layers, norm, head := syntheticDecoderWeights(cfg, "q4", 64, 41)
	layers[0].QProj = makeSyntheticFastDecoderLinear(rand.New(rand.NewSource(12)), cfg.HiddenSize, cfg.HiddenSize, "q8", 64)
	d, err := NewFastDecoderCUDA(cfg, FastDecoderLinearWeight{}, layers, norm, head)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { d.Close() })
	if !d.mixedPrefill || d.dWScratch != 0 {
		t.Fatalf("expected fresh mixed prefill decoder, mixedPrefill=%t dWScratch=%d", d.mixedPrefill, d.dWScratch)
	}
	const tokens, rows = 65, 257
	w := d.layers[0].wDown
	w.rows = rows
	x, err := d.kernels.AllocF32(tokens * w.cols)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { d.kernels.Free(x) })
	out, err := d.kernels.AllocF32(tokens * rows)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { d.kernels.Free(out) })

	// Non-OOM errors (such as context selection failure) must propagate
	// and must not disable mixedPrefill.
	ctxErr := errors.New("cuCtxSetCurrent: CUDA_ERROR_INVALID_CONTEXT (invalid device context)")
	d.dwScratchAlloc = func(int) (uint64, error) { return 0, ctxErr }
	if err := d.linearProject(d.kernels.Stream(), x, w, 0, out, tokens, rows, w.cols); !errors.Is(err, ctxErr) {
		t.Fatalf("non-OOM error = %v, want %v", err, ctxErr)
	}
	if !d.mixedPrefill {
		t.Fatal("non-OOM error disabled mixedPrefill")
	}

	// An allocation OOM must fall back to packed rows and keep subsequent
	// projections packed without retrying the allocator.
	oomCalls := 0
	d.dwScratchAlloc = func(int) (uint64, error) {
		oomCalls++
		return 0, errors.New("cuMemAlloc: CUDA_ERROR_OUT_OF_MEMORY (out of memory)")
	}
	d.kudaSubmitted = 0
	if err := d.linearProject(d.kernels.Stream(), x, w, 0, out, tokens, rows, w.cols); err != nil {
		t.Fatalf("OOM fallback failed: %v", err)
	}
	if d.mixedPrefill {
		t.Fatal("expected OOM fallback to disable mixedPrefill")
	}
	if oomCalls != 1 {
		t.Fatalf("allocator called %d times, want 1", oomCalls)
	}
	wantMask := uint64(1) << (kdRowsBase + kdRowsQ4 + 2)
	if d.kudaSubmitted != wantMask {
		t.Fatalf("first fallback submissions %x, want %x", d.kudaSubmitted, wantMask)
	}
	d.kudaSubmitted = 0
	if err := d.linearProject(d.kernels.Stream(), x, w, 0, out, tokens, rows, w.cols); err != nil {
		t.Fatalf("subsequent packed projection failed: %v", err)
	}
	if oomCalls != 1 {
		t.Fatalf("subsequent projection retried allocator: %d calls", oomCalls)
	}
	if d.kudaSubmitted != wantMask {
		t.Fatalf("subsequent submissions %x, want %x", d.kudaSubmitted, wantMask)
	}
	if err := d.kernels.Sync(); err != nil {
		t.Fatal(err)
	}
}

func TestDecoderKudaExpandQ8(t *testing.T) {
	if os.Getenv("EOS_TEST_KUDA_CUDA") != "1" {
		t.Skip("set EOS_TEST_KUDA_CUDA=1 on a CUDA device")
	}
	t.Setenv("EOS_KUDA", "all")
	t.Setenv("EOS_DEC_NO_TC_PREFILL", "1")
	cfg := FastDecoderConfig{
		VocabSize: 1024, HiddenSize: 1024, IntermediateSize: 1088, NumHiddenLayers: 1,
		NumAttentionHeads: 8, NumKeyValueHeads: 8, HeadDim: 128,
		MaxPositionEmbeddings: 512, RMSNormEps: 1e-6, RopeTheta: 1e6,
	}
	d := makeSyntheticDecoder(t, cfg, "q8", 64, 42)
	t.Cleanup(func() { d.Close() })
	checkExpandedRows(t, d, d.layers[0].wDown, 7, kdRowsExpandQ8)
}

func checkExpandedRows(t *testing.T, d *FastDecoderCUDA, w fastDecoderWeightGPU, tokens, entry int) {
	t.Helper()
	// Truncate the projection to exercise partial blocks and the bias guard.
	const rows = 257
	w.rows = rows
	k := d.kernels
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	rng := rand.New(rand.NewSource(94))
	upload := func(n int) uint64 {
		data := make([]float32, n)
		for i := range data {
			data[i] = rng.Float32() - 0.5
		}
		ptr, err := k.UploadF32(data)
		check(err)
		t.Cleanup(func() { k.Free(ptr) })
		return ptr
	}
	x, bias := upload(tokens*w.cols), upload(rows)
	for _, b := range []uint64{0, bias} {
		run := func(native bool) []float32 {
			t.Helper()
			mod := d.kudaRows
			defer func() { d.kudaRows = mod }()
			if native {
				d.kudaRows = nil
			}
			d.kudaSubmitted = 0
			values := make([]float32, rows*tokens+1)
			values[len(values)-1] = 17
			out, err := k.UploadF32(values)
			check(err)
			defer k.Free(out)
			check(d.linearProject(k.Stream(), x, w, b, out, tokens, rows, w.cols))
			check(k.Sync())
			check(k.DownloadF32(values, out))
			if values[len(values)-1] != 17 {
				t.Fatal("overwrote output guard")
			}
			return values
		}
		want, got := run(true), run(false)
		mask := uint64(1) << (kdRowsBase + entry)
		if b != 0 {
			mask |= 1 << (kdRowsBase + kdRowsBias)
		}
		if d.kudaSubmitted != mask {
			t.Fatalf("submissions %x, want %x", d.kudaSubmitted, mask)
		}
		for i, v := range got {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || math.Float32bits(v) != math.Float32bits(want[i]) {
				t.Fatalf("bias=%t output %d: got %g want %g", b != 0, i, v, want[i])
			}
		}
	}
}
