//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"testing"

	"m31labs.dev/eos/runtime/backend"
)

func TestLoopedCUDARouterDeltas(t *testing.T) {
	m := newLoopedTestGPU(t, "q4", 8, 1)
	ld := m.loopedDevice()
	// A shared and layer-specific delta both contribute to layer 1.
	// With this base, interchanging the two adds changes the result.
	ld.layers[1].routerBiasHost[0] = 1 << 24
	check := func(h backend.MoELoRAHandle, want [2]float32) {
		t.Helper()
		if err := m.SetActiveLoopedLoRA(h); err != nil {
			t.Fatal(err)
		}
		if err := m.r.withContext(func() error {
			for i, v := range want {
				got, err := ld.downloadF32(1, ld.layers[i].routerBiasEff)
				if err != nil {
					return err
				}
				if got[0] != v {
					return fmt.Errorf("layer=%d got %g want %g", i, got[0], v)
				}
			}
			return nil
		}); err != nil {
			t.Fatal(err)
		}
	}
	for _, globalFirst := range []bool{true, false} {
		projs := []backend.MoELoRAProjection{
			{Target: backend.MoETargetRouterBias, Layer: -1, OutDim: 1, DType: "bias", BiasDelta: []float32{-1 << 24}},
			{Target: backend.MoETargetRouterBias, Layer: 1, OutDim: 1, DType: "bias", BiasDelta: []float32{1}},
		}
		want := [2]float32{-1 << 24, 1}
		if !globalFirst {
			projs[0], projs[1] = projs[1], projs[0]
			want[1] = 0
		}
		h, err := m.LoadLoopedLoRA(backend.MoELoRAWeights{Projections: projs})
		if err != nil {
			t.Fatal(err)
		}
		for _, p := range projs {
			clear(p.BiasDelta)
		}
		check(h, want)
		check(nil, [2]float32{0, 1 << 24})
		check(h, want)
		if err = h.Release(); err != nil {
			t.Fatal(err)
		}
	}
}
