//go:build darwin && cgo

package museglimmer

import (
	"slices"
	"testing"
)

func TestKudaGlimmerFlashPrefill(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	t.Setenv("EOS_GLIMMER_METAL_FA2", "1")
	t.Setenv("EOS_PAGED_KV", "0")
	// A 37-token prefill from 510 crosses the 512-position sliding ring.
	for _, bits := range []int{16, 4} {
		makeEngine := func(mode string) *MetalEngine {
			t.Setenv("EOS_KUDA", mode)
			e, err := newSyntheticMetalEngineOpts(1, 6656, 256, 32, 2, 128, 256, 64, 1024, bits, 2, 247)
			if err != nil {
				t.Fatal(err)
			}
			if (e.eng.kudaDecode != 0) != (mode == "all") || e.eng.useFA2 == 0 || e.eng.useTuned == 0 {
				e.Close()
				t.Fatalf("expected tuned prefill for EOS_KUDA=%s", mode)
			}
			t.Cleanup(func() { e.Close() })
			return e
		}
		ref, kd := makeEngine("0"), makeEngine("all")
		for _, tc := range []struct{ pos, n, sliding int }{{0, 8, 0}, {27, 19, 0}, {63, 33, 0}, {510, 37, 1}} {
			if bits == 4 && tc.sliding != 0 {
				continue
			}
			run := func(e *MetalEngine) []float32 {
				errMax, err := e.checkFA2Parity(tc.pos, tc.n, tc.sliding, 1, 347)
				if err != nil || !(errMax < 1e-2) {
					t.Fatalf("FA2 vs scalar %+v: delta %g, err %v", tc, errMax, err)
				}
				return e.batchAttention(tc.n)
			}
			t.Logf("KV=%d FA2 %+v", bits, tc)
			checkKudaGlimmerOutput(t, run(ref), run(kd))
		}
	}
}

// Cover every 8-token panel count, tails in a second threadgroup, the B8
// vocabulary reduction, and both 32- and 64-deep projection modes.
func TestKudaGlimmerPrefillTiles(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	t.Setenv("EOS_GLIMMER_METAL_FA2", "1")
	t.Setenv("EOS_GLIMMER_METAL_B8_MODE", "mma")
	makeEngine := func(mode string) *MetalEngine {
		t.Setenv("EOS_KUDA", mode)
		e, err := newSyntheticMetalEngine(1, 6656, 256, 4, 2, 128, 256, 87)
		if err != nil {
			t.Fatal(err)
		}
		if (e.eng.kudaDecode != 0) != (mode == "all") || e.eng.useFA2 == 0 || e.eng.useTuned == 0 {
			e.Close()
			t.Fatalf("expected tuned prefill for EOS_KUDA=%s", mode)
		}
		t.Cleanup(func() { e.Close() })
		return e
	}
	ref, kd := makeEngine("0"), makeEngine("all")
	for _, mode := range []int{0, 1, 2} {
		ref.setPrefillMode(mode)
		kd.setPrefillMode(mode)
		for _, n := range []int{8, 9, 16, 17, 31, 32, 33, 41, 49, 61, 64, 65, 128} {
			tok := make([]int, n)
			for i := range tok {
				tok[i] = (7*i + 13) % 256
			}
			run := func(e *MetalEngine) []int {
				_, _, ids, err := e.benchVerifyTimed(0, tok, n <= 8)
				if err != nil {
					t.Fatal(err)
				}
				return ids
			}
			if !slices.Equal(run(ref), run(kd)) {
				t.Fatal("argmax mismatch")
			}
			t.Logf("mode=%d rows=%d", mode, n)
			checkKudaGlimmerOutput(t, ref.batchAttention(n), kd.batchAttention(n))
			checkKudaGlimmerOutput(t, ref.batchResidual(n), kd.batchResidual(n))
		}
	}
}
