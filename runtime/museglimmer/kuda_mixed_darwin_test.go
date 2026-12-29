//go:build darwin && cgo

package museglimmer

import (
	"fmt"
	"runtime"
	"slices"
	"testing"
)

// Interleave two distinct causal histories. Compare each row with its own
// contiguous FA2 run, including the first partial page and a sliding wrap.
func TestKudaGlimmerMixedFlash(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	t.Setenv("EOS_KUDA", "all")
	t.Setenv("EOS_GLIMMER_METAL_FA2", "1")
	t.Setenv("EOS_GLIMMER_METAL_MIXED_FA2", "")
	for _, tc := range []struct {
		bits           int
		paged, sliding bool
	}{
		{4, false, false}, {4, true, false}, {16, false, false}, {16, true, false}, {16, false, true},
	} {
		t.Run(fmt.Sprintf("KV%d/paged=%t/sliding=%t", tc.bits, tc.paged, tc.sliding), func(t *testing.T) {
			t.Setenv("EOS_PAGED_KV", map[bool]string{false: "0", true: "1"}[tc.paged])
			kvHeads := 1
			if tc.paged {
				// Exercise the two KV heads and 32 query heads of Glimmer 30B.
				kvHeads = 2
			}
			width := 16 * kvHeads * 128
			makeEngine := func(slots int) *MetalEngine {
				e, err := newSyntheticMetalSlotEngine(1, 6656, 256, 16*kvHeads, kvHeads, 128, 256, 197, tc.bits, slots, 16, tc.sliding)
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { e.Close() })
				if e.eng.pKudaFlashSlots == nil || e.eng.pKudaFlashQ4Slots == nil {
					t.Fatal("missing mixed pipelines")
				}
				return e
			}
			mixed := makeEngine(2)
			if tc.paged {
				// Force both slots to span nonadjacent physical blocks.
				for _, end := range []int{16, 32, 48} {
					for _, slot := range []int{1, 0} {
						if _, err := mixed.radixKV.EnsureBlocksForWrite(slot, end); err != nil {
							t.Fatal(err)
						}
					}
				}
				if _, ok := mixed.radixKV.IsSlotRangeContiguous(1, 37); ok {
					t.Fatal("expected scattered pages")
				}
			}
			ref := [2]*MetalEngine{makeEngine(1), makeEngine(1)}
			chunks := []int{16, 21}
			if tc.sliding {
				chunks = []int{64, 64, 21}
			}
			start := 0
			for _, n := range chunks {
				var slots, positions, ids []int
				var tokens [2][]int
				for i := 0; i < n; i++ {
					for _, slot := range []int{1, 0} {
						id := (13*(start+i) + slot*61) % 256
						slots = append(slots, slot)
						positions = append(positions, start+i)
						ids = append(ids, id)
						tokens[slot] = append(tokens[slot], id)
					}
				}
				// Request sparse logits in the opposite order from the first rows.
				got, err := mixed.StepMixedBatchSlots(slots, positions, ids, []int{2*n - 1, 2*n - 2})
				if err != nil || len(got) != 2 {
					t.Fatalf("mixed step %v, %v", got, err)
				}
				var want []float32
				for slot, e := range ref {
					if _, _, _, err := e.benchVerifyTimed(start, tokens[slot], false); err != nil {
						t.Fatal(err)
					}
				}
				for i, slot := range slots {
					a := ref[slot].batchAttention(n)
					row := i / 2
					want = append(want, a[row*width:(row+1)*width]...)
				}
				checkKudaGlimmerOutput(t, want, mixed.batchAttention(2*n))
				start += n
				if got := mixed.Stats().KudaMixedFlashRows; got != uint64(2*start) {
					t.Fatalf("mixed row count %d", got)
				}
			}
			// Small batches retain the existing scan / split path.
			before := mixed.Stats().KudaMixedFlashRows
			if _, err := mixed.StepMixedBatchSlots([]int{1, 0}, []int{start, start}, []int{3, 8}, []int{0, 1}); err != nil {
				t.Fatal(err)
			}
			if mixed.Stats().KudaMixedFlashRows != before {
				t.Fatal("decode selected mixed flash")
			}
		})
	}
}

func TestKudaGlimmerCacheOnlyPrefill(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	t.Setenv("EOS_PAGED_KV", "0")
	t.Setenv("EOS_GLIMMER_METAL_Q4_LAST_ROW", "0")
	run := func(mode string) []int {
		t.Setenv("EOS_KUDA", mode)
		e, err := newSyntheticMetalEngineKV(2, 6656, 256, 4, 2, 128, 256, 91, 4)
		if err != nil {
			t.Fatal(err)
		}
		defer e.Close()
		e.stats.PrefillBatch = 64
		ids := make([]int, 139)
		for i := range ids {
			ids[i] = (i*7 + 5) % e.vocab
		}
		first, err := e.PrefillSlot(0, ids, nil)
		if err != nil {
			t.Fatal(err)
		}
		next, err := e.StepBatchSlots([]int{0}, []int{first})
		if err != nil {
			t.Fatal(err)
		}
		return append([]int{first}, next...)
	}
	if a, b := run("0"), run("all"); !slices.Equal(a, b) {
		t.Fatalf("native %v, Kuda %v", a, b)
	}
}

func TestMetalGlimmerConcurrentStats(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	e, err := OpenMetalEngineWithOptions(metalTestCheckpoint(t), SM120Options{FullKVBits: 4, MaxFullSlots: 96})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	stop := make(chan struct{})
	done := make(chan struct{})
	go func() {
		defer close(done)
		for {
			select {
			case <-stop:
				return
			default:
				_ = e.Stats()
				_ = e.GenerateSlidingCap()
				runtime.Gosched()
			}
		}
	}()
	defer func() {
		close(stop)
		<-done
	}()

	callbacks := 0
	opts := GenerateOptions{MaxTokens: 5, OnToken: func(int) {
		// Generate holds the engine lock throughout the callback.
		if st := e.Stats(); st.MaxFullSlots != 96 {
			t.Fatalf("unexpected context capacity %d", st.MaxFullSlots)
		}
		callbacks++
	}}
	gen, _, err := e.Generate([]int{1, 2, 3}, opts)
	if err != nil || callbacks != len(gen) || callbacks == 0 || e.Stats().GeneratedTokens != len(gen) {
		t.Fatalf("generated %v, callbacks %d, error %v", gen, callbacks, err)
	}
}
