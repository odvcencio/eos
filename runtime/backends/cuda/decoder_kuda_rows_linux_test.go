//go:build linux && cgo

package cuda

import (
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
