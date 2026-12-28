//go:build linux && (amd64 || arm64)

package cuda

import (
	"math/rand"
	"os"
	"slices"
	"testing"

	"m31labs.dev/eos/runtime/nedo"
)

func TestKudaNeDOPredictor(t *testing.T) {
	if os.Getenv("EOS_TEST_NEDO_CUDA") != "1" {
		t.Skip("set EOS_TEST_NEDO_CUDA=1")
	}
	const n = 377 // partial vertex block and a second pass through the mean
	for name, cfg := range map[string]nedo.Config{"v1": nedo.DefaultConfig(32), "v3": nedo.DefaultConfigV3(32), "v4": nedo.DefaultConfigV4(32)} {
		t.Run(name, func(t *testing.T) {
			w, err := nedo.NewDeterministicWeights(cfg, 7)
			if err != nil {
				t.Fatal(err)
			}
			state, err := nedo.NewHistoryState(n, cfg)
			if err != nil {
				t.Fatal(err)
			}
			rng := rand.New(rand.NewSource(81))
			grad := make([]float32, n*3)
			for _, v := range [][]float32{grad, state.GradHist, state.DXHist} {
				for i := range v {
					v[i] = rng.Float32() - .5
				}
			}
			if cfg.CurvaturePrecond {
				state.DiagH = make([]float32, n)
				for i := range state.DiagH {
					state.DiagH[i] = 1 + rng.Float32()
				}
			}
			run := func(mode string) []float32 {
				t.Setenv("EOS_KUDA", mode)
				p, err := NewNeDOPredictor(w, make([]uint32, n+1), nil)
				if err != nil {
					t.Fatal(err)
				}
				defer p.Close()
				if (p.r.nedoKudaModule != 0) != (mode == "all") {
					t.Fatal("unexpected NeDO module")
				}
				if cfg.CurvaturePrecond {
					// Both modules export the same symbol. Check the function used
					// by the graph, since parity alone cannot identify the packer.
					module := p.r.module
					if mode == "all" {
						module = p.r.nedoKudaModule
					}
					var want uintptr
					if err := p.r.withContext(func() error {
						return routedCUDAError("resolve v4 packer", p.r.d.function(&want, module, "nedo_v4_pack_precond"))
					}); err != nil {
						t.Fatal(err)
					}
					calls := 0
					p.network(func(fn uintptr, gx, gy, threads int, args ...uint64) {
						if fn == want {
							calls++
						}
					})
					if calls != 1 {
						t.Fatalf("EOS_KUDA=%s: expected one v4 pack from the selected module, got %d", mode, calls)
					}
				}
				dst := make([]float32, 3*n)
				scale, err := p.Predict(dst, grad, state)
				if err != nil {
					t.Fatal(err)
				}
				return append(dst, scale)
			}
			ref, got := run("0"), run("all")
			if !slices.Equal(got, ref) {
				t.Fatal("Kuda changed the displacement or scale")
			}
		})
	}
}
