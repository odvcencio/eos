//go:build darwin && cgo

package metal

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
	"time"

	"m31labs.dev/eos/runtime/nedo"
)

func buildTestCSR(n int) (rowPtr, colIdx []uint32) {
	rowPtr = make([]uint32, n+1)
	for i := 0; i < n; i++ {
		if i > 0 {
			colIdx = append(colIdx, uint32(i-1))
		}
		if i+1 < n {
			colIdx = append(colIdx, uint32(i+1))
		}
		if i+32 < n {
			colIdx = append(colIdx, uint32(i+32))
		}
		if i >= 32 {
			colIdx = append(colIdx, uint32(i-32))
		}
		rowPtr[i+1] = uint32(len(colIdx))
	}
	return rowPtr, colIdx
}

func TestNeDOMetalV1AndV4ParityAndBench(t *testing.T) {
	for _, tc := range []struct {
		name string
		v4   bool
	}{
		{"nedo_v1", false},
		{"nedo_v4", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var cfg nedo.Config
			if tc.v4 {
				cfg = nedo.DefaultConfigV4(96)
			} else {
				cfg = nedo.DefaultConfig(96)
			}
			w, err := nedo.NewDeterministicWeights(cfg, 42)
			if err != nil {
				t.Fatal(err)
			}
			const n = 512
			rowPtr, colIdx := buildTestCSR(n)
			state, err := nedo.NewHistoryState(n, cfg)
			if err != nil {
				t.Fatal(err)
			}
			rng := rand.New(rand.NewSource(123))
			grad := make([]float32, 3*n)
			for i := range grad {
				grad[i] = float32(rng.NormFloat64() * 0.05)
			}
			for i := range state.GradHist {
				state.GradHist[i] = float32(rng.NormFloat64() * 0.05)
			}
			for i := range state.DXHist {
				state.DXHist[i] = float32(rng.NormFloat64() * 0.002)
			}
			if tc.v4 {
				state.DiagH = make([]float32, n)
				for i := range state.DiagH {
					state.DiagH[i] = float32(0.5 + rng.Float64()*2.5)
				}
			}
			state.Scale = 0.05

			want, err := w.ForwardCPUWithDiagH(grad, state.GradHist, state.DXHist, state.Scale, rowPtr, colIdx, state.DiagH)
			if err != nil {
				t.Fatal(err)
			}

			// First check exact FP32 Metal path.
			t.Setenv("EOS_NEDO_METAL_NO_MMA", "1")
			rFP32, err := NewNeDOMetalRunner(w, rowPtr, colIdx)
			if err != nil {
				t.Fatal(err)
			}
			defer rFP32.Close()
			gotFP32 := make([]float32, 3*n)
			resFP32, err := rFP32.Forward(gotFP32, grad, state)
			if err != nil {
				t.Fatal(err)
			}
			var maxAbsFP32 float64
			for i := range want.DXPred {
				if d := math.Abs(float64(resFP32.DXPred[i] - want.DXPred[i])); d > maxAbsFP32 {
					maxAbsFP32 = d
				}
			}
			scaleDiffFP32 := math.Abs(float64(resFP32.ScaleNew - want.ScaleNew))
			if maxAbsFP32 > 1e-3 || scaleDiffFP32 > 1e-3 {
				t.Errorf("%s FP32 parity failed: max_abs=%g scale_diff=%g", tc.name, maxAbsFP32, scaleDiffFP32)
			}

			// Now check simdgroup_half8x8 MMA Metal path.
			t.Setenv("EOS_NEDO_METAL_NO_MMA", "")
			rMMA, err := NewNeDOMetalRunner(w, rowPtr, colIdx)
			if err != nil {
				t.Fatal(err)
			}
			defer rMMA.Close()
			gotMMA := make([]float32, 3*n)
			resMMA, err := rMMA.Forward(gotMMA, grad, state)
			if err != nil {
				t.Fatal(err)
			}
			var maxAbsMMA float64
			for i := range want.DXPred {
				if d := math.Abs(float64(resMMA.DXPred[i] - want.DXPred[i])); d > maxAbsMMA {
					maxAbsMMA = d
				}
			}
			scaleDiffMMA := math.Abs(float64(resMMA.ScaleNew - want.ScaleNew))
			if maxAbsMMA > 1e-3 || scaleDiffMMA > 1e-3 {
				t.Errorf("%s MMA parity failed: max_abs=%g scale_diff=%g", tc.name, maxAbsMMA, scaleDiffMMA)
			}

			// Benchmark CPU vs FP32 Metal vs MMA Metal on N=512 and N=2048.
			for _, bn := range []int{512, 2048} {
				bRow, bCol := buildTestCSR(bn)
				bState, err := nedo.NewHistoryState(bn, cfg)
				if err != nil {
					t.Fatal(err)
				}
				bGrad := make([]float32, 3*bn)
				for i := range bGrad {
					bGrad[i] = float32(rng.NormFloat64() * 0.05)
				}
				for i := range bState.GradHist {
					bState.GradHist[i] = float32(rng.NormFloat64() * 0.05)
				}
				if tc.v4 {
					bState.DiagH = make([]float32, bn)
					for i := range bState.DiagH {
						bState.DiagH[i] = 1.0 + float32(i%7)*0.25
					}
				}
				bState.Scale = 0.05
				bDst := make([]float32, 3*bn)
				var ws nedo.CPUWorkspace
				t0 := time.Now()
				cpuIters := 10
				for i := 0; i < cpuIters; i++ {
					if err := w.StepCPUInto(bDst, &ws, bState, bGrad, bRow, bCol); err != nil {
						t.Fatal(err)
					}
					bState.Scale = 0.05
				}
				cpuDur := time.Since(t0) / time.Duration(cpuIters)

				t.Setenv("EOS_NEDO_METAL_NO_MMA", "1")
				bfp32, err := NewNeDOMetalRunner(w, bRow, bCol)
				if err != nil {
					t.Fatal(err)
				}
				for i := 0; i < 3; i++ {
					_, _ = bfp32.Forward(bDst, bGrad, bState)
				}
				const gIters = 20
				t1 := time.Now()
				for i := 0; i < gIters; i++ {
					if _, err := bfp32.Forward(bDst, bGrad, bState); err != nil {
						t.Fatal(err)
					}
				}
				fp32Dur := time.Since(t1) / gIters
				bfp32.Close()

				t.Setenv("EOS_NEDO_METAL_NO_MMA", "")
				bmma, err := NewNeDOMetalRunner(w, bRow, bCol)
				if err != nil {
					t.Fatal(err)
				}
				for i := 0; i < 3; i++ {
					_, _ = bmma.Forward(bDst, bGrad, bState)
				}
				t2 := time.Now()
				for i := 0; i < gIters; i++ {
					if _, err := bmma.Forward(bDst, bGrad, bState); err != nil {
						t.Fatal(err)
					}
				}
				mmaDur := time.Since(t2) / gIters
				bmma.Close()

				t.Logf("%s N=%4d | parity(fp32=%.2e/sc=%.2e mma=%.2e/sc=%.2e) | CPU=%v | FP32=%v (%.1fx) | MMA=%v (%.1fx)",
					tc.name, bn,
					maxAbsFP32, scaleDiffFP32, maxAbsMMA, scaleDiffMMA,
					cpuDur,
					fp32Dur, float64(cpuDur)/float64(fp32Dur),
					mmaDur, float64(cpuDur)/float64(mmaDur))
			}
			_ = fmt.Sprintf("ok")
		})
	}
}
