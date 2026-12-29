//go:build darwin && cgo

package museglimmer

import (
	"fmt"
	"math"
	"slices"
	"testing"
	"unsafe"
)

func TestKudaGlimmerBatchNorm(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	makeEngine := func(mode string) *MetalEngine {
		t.Setenv("EOS_KUDA", mode)
		e, err := newSyntheticMetalEngine(2, 6656, 256, 4, 2, 128, 256, 87)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { e.Close() })
		if (e.eng.pKudaNormPair != nil) != (mode == "all") {
			t.Fatalf("unexpected paired normalization selection for %s", mode)
		}
		return e
	}
	ref, kd := makeEngine("0"), makeEngine("all")
	for _, tuned := range []bool{false, true} {
		ref.setUseTuned(tuned)
		kd.setUseTuned(tuned)
		sizes := []int{1, 3, 8}
		if tuned {
			sizes = []int{1, 2, 3, 4, 5, 6, 7, 8, 16, 64}
		}
		for _, n := range sizes {
			run := func(e *MetalEngine) []int {
				slots, pos, tok := make([]int, n), make([]int, n), make([]int, n)
				for i := range n {
					pos[i], tok[i] = i, (7*i+13)%e.vocab
				}
				_, _, got, err := e.benchStepSlotsMixedTimed(slots, pos, tok, []int{n - 1})
				if err != nil {
					t.Fatal(err)
				}
				return got
			}
			if a, b := run(ref), run(kd); !slices.Equal(a, b) {
				t.Fatalf("tuned %t n %d top tokens %v vs %v", tuned, n, a, b)
			}
			expected := ref.batchResidual(n)
			maxErr := 0.0
			for i, v := range kd.batchResidual(n) {
				maxErr = math.Max(maxErr, math.Abs(float64(v-expected[i])))
			}
			t.Logf("tuned=%t rows=%d max residual difference=%g", tuned, n, maxErr)
			if !(maxErr <= 1e-5) {
				t.Errorf("residual differs by %g", maxErr)
			}
		}
	}
}

// A single-sequence GEMV rounds once per 16 weights, while the slot
// kernels round twice. Compare each with its own reference path.
func TestKudaGlimmerDecodeLogits(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	run := func(mode string) [][]float32 {
		t.Setenv("EOS_KUDA", mode)
		// An odd vocabulary exercises the final one-row tail.
		e, err := newSyntheticMetalEngine(1, 6656, 256, 4, 2, 128, 257, 92)
		if err != nil {
			t.Fatal(err)
		}
		defer e.Close()
		if (e.eng.kudaDecode != 0) != (mode == "all") {
			t.Fatalf("unexpected Kuda decode selection for %s", mode)
		}
		var steps [][]float32
		for pos, id := range []int{23, 1, 71, 13} {
			_, _, _, logits, err := e.benchDecodeTimed(pos, id, 0)
			if err != nil {
				t.Fatal(err)
			}
			steps = append(steps, logits)
		}
		return steps
	}
	ref, got := run("0"), run("all")
	for i := range ref {
		checkKudaGlimmerOutput(t, ref[i], got[i])
	}
}

func checkKudaGlimmerOutput(t *testing.T, ref, got []float32) {
	t.Helper()
	if len(ref) == 0 || len(ref) != len(got) {
		t.Fatalf("output lengths %d vs %d", len(ref), len(got))
	}
	nonzero := false
	var delta float64
	for i, v := range ref {
		nonzero = nonzero || v != 0
		delta = math.Max(delta, math.Abs(float64(v-got[i])))
	}
	if !nonzero || !(delta <= 1e-5) {
		t.Fatalf("nonzero=%t max error=%g", nonzero, delta)
	}
	t.Logf("%d values, max error %g", len(ref), delta)
}

func TestKudaGlimmerAttention(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	// Exercise a wrapped sliding ring, partial pages, empty partitions
	// and unequal lengths with a nontrivial slot order.
	slots := []int{2, 0, 1}
	for _, bits := range []int{4, 16} {
		for _, paged := range []bool{false, true} {
			t.Run(fmt.Sprintf("kv%d/paged=%t", bits, paged), func(t *testing.T) {
				t.Setenv("EOS_PAGED_KV", map[bool]string{false: "0", true: "1"}[paged])
				run := func(mode string) []float32 {
					t.Setenv("EOS_KUDA", mode)
					e, err := newSyntheticMetalEngineOpts(1, 6656, 256, 32, 2, 128, 256, 128, 3*512, bits, 3, 42)
					if err != nil {
						t.Fatal(err)
					}
					defer e.Close()
					pos := []int{488, 2, 16}
					var delta float32
					if paged {
						if !e.PagedKVEnabled() {
							t.Fatal("missing page table")
						}
						unsafe.Slice(e.eng.layers, 1)[0].isSliding = 0
						_, _, delta, err = e.benchPagedVsContigSplitAttn(slots, pos, 13, 1, 2, 151, true)
					} else {
						if bits == 16 {
							pos[0] = 571
						}
						_, _, delta, err = e.checkAndBenchSlotAttnSplit(slots, pos, 32, 1, 2, 151)
					}
					if err != nil || !(delta <= 1e-5) {
						t.Fatalf("split attention delta %g, err %v", delta, err)
					}
					return slices.Clone(e.batchAttention(len(slots)))
				}
				checkKudaGlimmerOutput(t, run("0"), run("all"))
			})
		}
	}
}

func TestMetalSlotCapExcludesPartialPages(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	// A 4096-token budget divided among three slots has an even
	// stride of 1364. Only 85 complete pages fit per slot.
	for _, paged := range []bool{false, true} {
		e := openMetalPagedTestEngine(t, 16, 3, 1364, paged)
		want := 1364
		if paged {
			want = 1360
		}
		got, stride, total := e.SlotContextCap(), int(e.eng.slotCapFull), int(e.eng.maxFullSlots)
		_ = e.Close()
		if got != want || stride != 1364 || total != 4092 {
			t.Fatalf("paged=%t cap=%d stride=%d total=%d", paged, got, stride, total)
		}
	}
}
