//go:build darwin && cgo

package museglimmer

import (
	"fmt"
	"reflect"
	"slices"
	"testing"
)

func TestKudaGlimmerCacheBytes(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	t.Setenv("EOS_PAGED_KV", "0")
	for _, bits := range []int{4, 16} {
		t.Run(fmt.Sprintf("KV%d", bits), func(t *testing.T) {
			run := func(mode string) *SlotKVSnapshot {
				t.Setenv("EOS_KUDA", mode)
				e, err := newSyntheticMetalEngineOpts(1, 6656, 256, 32, 2, 128, 256, 256, 1024, bits, 2, 123)
				if err != nil {
					t.Fatal(err)
				}
				defer e.Close()
				if (e.eng.kudaDecode != 0) != (mode == "all") {
					t.Fatal("wrong cache implementation")
				}
				// Cross both the RoPE table boundary and a partial append tile.
				e.eng.maxRoPEPos = 120
				_, _, delta, err := e.checkAndBenchSlotAttnSplit([]int{1}, []int{144}, 13, 0, 1, 91)
				if err != nil || !(delta <= 1e-5) {
					t.Fatalf("split delta %g, err %v", delta, err)
				}
				e.SetSlotSeqLen(1, 145)
				cache, err := e.ExportSlotKV(1, 0)
				if err != nil {
					t.Fatal(err)
				}
				l := cache.Layers[0]
				if bits == 4 {
					if !l.IsQ4KV || len(l.KCodes) != 145*2*64 || len(l.VCodes) != len(l.KCodes) ||
						len(l.KScales) != 145*2*16 || len(l.VScales) != len(l.KScales) {
						t.Fatal("incomplete Q4 snapshot")
					}
				} else if len(l.KCache) != 145*2*128*2 || len(l.VCache) != len(l.KCache) {
					t.Fatal("incomplete half snapshot")
				}
				return cache
			}
			if !reflect.DeepEqual(run("0"), run("all")) {
				t.Fatal("KV snapshot differs from native Metal")
			}
		})
	}
}

func TestKudaGlimmerVocab(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	// Odd vocabularies exercise both the tail of fused GEMV and materialized
	// logits for the eight-row MMA path. Aligned sizes also exercise fused MMA.
	for _, vocab := range []int{257, 512} {
		makeEngine := func(mode string) *MetalEngine {
			t.Setenv("EOS_KUDA", mode)
			e, err := newSyntheticMetalEngine(1, 6656, 256, 4, 2, 128, vocab, 87)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { e.Close() })
			e.setB8Mode(0)
			return e
		}
		ref, kd := makeEngine("0"), makeEngine("all")
		for _, tie := range []bool{false, true} {
			if tie {
				ref.eng.lmHead.scale2, kd.eng.lmHead.scale2 = 0, 0
			}
			for _, n := range []int{1, 2, 3, 5, 7, 8} {
				run := func(e *MetalEngine) []int {
					if n == 1 {
						_, _, id, _, err := e.benchDecodeTimed(0, 23, 1)
						if err != nil {
							t.Fatal(err)
						}
						return []int{id}
					}
					_, _, ids, err := e.benchVerifyTimed(0, []int{1, 13, 57, 6, 90, 11, 12, 42}[:n], true)
					if err != nil {
						t.Fatal(err)
					}
					return ids
				}
				a, b := run(ref), run(kd)
				if !slices.Equal(a, b) || (tie && !slices.Equal(b, make([]int, n))) {
					t.Fatalf("vocab=%d B=%d tie=%t native=%v Kuda=%v", vocab, n, tie, a, b)
				}
			}
		}
	}
}

func TestKudaGlimmerQ4LastRow(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	t.Setenv("EOS_KUDA", "all")
	t.Setenv("EOS_GLIMMER_METAL_FA2", "1")
	t.Setenv("EOS_GLIMMER_METAL_Q4_LAST_ROW", "1")
	e, err := newSyntheticMetalEngineKV(1, 6656, 256, 4, 2, 128, 512, 87, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	e.stats.PrefillBatch = metalMaxPrefill
	if e.eng.kudaDecode == 0 || e.eng.useTuned == 0 || e.eng.useFA2 == 0 || e.eng.fullKVBits != 4 {
		t.Fatal("expected tuned Q4 prefill")
	}
	for _, n := range []int{17, 33, 64, 97, 128} {
		slots, positions, ids := make([]int, n), make([]int, n), make([]int, n)
		for i := range ids {
			positions[i], ids[i] = i, (7*i+13)%e.vocab
		}
		// The mixed path gathers the requested residual independently.
		want, err := e.StepMixedBatchSlots(slots, positions, ids, []int{n - 1})
		if err != nil {
			t.Fatal(err)
		}
		got, err := e.PrefillSlot(0, ids, nil)
		if err != nil || got != want[0] || e.slotSeqLens[0] != n {
			t.Fatalf("rows=%d got=%d want=%v length=%d err=%v", n, got, want, e.slotSeqLens[0], err)
		}
	}
}
