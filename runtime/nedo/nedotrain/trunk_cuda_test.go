//go:build linux && cgo

package nedotrain

import (
	"context"
	"math"
	"testing"

	"m31labs.dev/eos/runtime/backends/cuda"
	"m31labs.dev/eos/runtime/nedo"
)

// newCUDATrunk returns the Eos CUDA trunk engine, or skips the test when the
// host has no usable CUDA device.
func newCUDATrunk(t *testing.T, cfg nedo.Config) TrunkEngine {
	t.Helper()
	eng, err := cuda.NewNeDOTrainEngine(cuda.NeDOTrainConfig{
		LatentDim: cfg.LatentDim, InputDim: cfg.InputDim, LayerNormEps: cfg.LayerNormEps,
	})
	if err != nil {
		t.Skipf("no CUDA device: %v", err)
	}
	t.Cleanup(func() { eng.Close() })
	return eng
}

func maxAbs32(v []float32) float64 {
	var m float64
	for _, x := range v {
		m = math.Max(m, math.Abs(float64(x)))
	}
	return m
}

// TestCUDATrunkMatchesCPU runs one training step of a batch on the CPU
// (runInstance) and on the CUDA trunk (runBatchTrunk) and compares the
// displacement, the step scale, the energy and every parameter gradient.
func TestCUDATrunkMatchesCPU(t *testing.T) {
	for _, h := range []int{32, 96} {
		cfg := nedo.DefaultConfig(h)
		eng := newCUDATrunk(t, cfg)
		rng := NewRNG(11)
		weights, err := NewInitWeights(cfg, rng)
		if err != nil {
			t.Fatal(err)
		}
		// Move every tensor off its init so biases and LayerNorm terms matter.
		for _, ref := range tensorRefs(weights) {
			for i := range *ref.Data {
				(*ref.Data)[i] += float32(0.05 * rng.Normal())
			}
		}
		model, err := NewModel(weights)
		if err != nil {
			t.Fatal(err)
		}
		if err := eng.SetWeights(trunkTensors(weights)); err != nil {
			t.Fatal(err)
		}

		library := make([]*Mesh, 6)
		for i := range library {
			if library[i], err = SampleGarment(rng, 120, 900, nil); err != nil {
				t.Fatal(err)
			}
		}
		const batch = 5
		insts := make([]*SimInstance, batch)
		for b := range insts {
			insts[b], err = SpawnSim(rng, SpawnOptions{
				H: 1.0 / 60, ScaleInit: float64(cfg.ScaleInit), Horizons: []int{1, 2}, Library: library, SelfContact: b%2 == 0, ContactTruncation: b%2 == 1,
			})
			if err != nil {
				t.Fatal(err)
			}
			// Non-zero history, so every feature column is exercised.
			for i := range insts[b].GHist {
				insts[b].GHist[i] = float32(rng.Normal())
				insts[b].DXHist[i] = float32(1e-4 * rng.Normal())
			}
		}

		cpu := make([]stepResult, batch)
		gpu := make([]stepResult, batch)
		var ws Workspace
		for b := range insts {
			cpu[b].grads, gpu[b].grads = NewZeroWeights(cfg), NewZeroWeights(cfg)
			runInstance(model, &ws, insts[b], &cpu[b])
			if cpu[b].err != nil {
				t.Fatal(cpu[b].err)
			}
		}
		tb := newTrunkBatch(cfg, batch)
		// Two passes: the second reuses the engine's buffers.
		for pass := 0; pass < 2; pass++ {
			if err := runBatchTrunk(model, eng, tb, insts, gpu, 3); err != nil {
				t.Fatal(err)
			}
		}

		var worstDX, worstGrad float64
		for b := range insts {
			c, g := &cpu[b], &gpu[b]
			if rel := math.Abs(float64(c.sNew-g.sNew)) / float64(c.sNew); rel > 1e-5 {
				t.Errorf("H=%d instance %d: sNew cpu %g cuda %g", h, b, c.sNew, g.sNew)
			}
			if rel := math.Abs(c.eNext-g.eNext) / math.Max(math.Abs(c.eNext), 1e-12); rel > 1e-5 {
				t.Errorf("H=%d instance %d: energy cpu %g cuda %g", h, b, c.eNext, g.eNext)
			}
			scale := maxAbs32(c.dx)
			for i := range c.dx {
				worstDX = math.Max(worstDX, math.Abs(float64(c.dx[i]-g.dx[i]))/scale)
			}
			var gScale float64
			for _, ref := range tensorRefs(c.grads) {
				gScale = math.Max(gScale, maxAbs32(*ref.Data))
			}
			if gScale == 0 {
				t.Fatalf("H=%d instance %d: CPU gradient is zero", h, b)
			}
			cr, gr := tensorRefs(c.grads), tensorRefs(g.grads)
			for ti := range cr {
				cd, gd := *cr[ti].Data, *gr[ti].Data
				for i := range cd {
					if e := math.Abs(float64(cd[i]-gd[i])) / gScale; e > worstGrad {
						worstGrad = e
					}
				}
			}
			if rel := math.Abs(c.gNorm-g.gNorm) / c.gNorm; rel > 1e-4 {
				t.Errorf("H=%d instance %d: gradient norm cpu %g cuda %g", h, b, c.gNorm, g.gNorm)
			}
		}
		t.Logf("H=%d: max |dx_cuda - dx_cpu| / max|dx| = %.3g, max gradient error / max|grad| = %.3g", h, worstDX, worstGrad)
		if worstDX > 1e-4 {
			t.Errorf("H=%d: displacement error %.3g > 1e-4", h, worstDX)
		}
		if worstGrad > 1e-4 {
			t.Errorf("H=%d: gradient error %.3g > 1e-4", h, worstGrad)
		}
	}
}

// TestTrainCUDAMatchesCPU trains a few steps on both devices from the same
// seed and compares the weights.
func TestTrainCUDAMatchesCPU(t *testing.T) {
	opt := DefaultOptions()
	opt.LatentDim = 32
	opt.Steps = 6
	opt.PoolSize, opt.BatchSize = 6, 4
	opt.MinVerts, opt.MaxVerts = 100, 300
	opt.CheckpointEvery = 0
	opt.Seed = 5
	opt.ContactTruncation = true
	opt.ContactPenalty = 1
	opt.OutputDir = t.TempDir()
	cpuW, cpuStats, err := Train(context.Background(), opt)
	if err != nil {
		t.Fatal(err)
	}
	opt.Trunk = newCUDATrunk(t, nedo.DefaultConfig(opt.LatentDim))
	opt.OutputDir = t.TempDir()
	gpuW, gpuStats, err := Train(context.Background(), opt)
	if err != nil {
		t.Fatal(err)
	}
	if cpuStats.Device != "eos-cpu" || gpuStats.Device != "eos-cuda" {
		t.Fatalf("devices: cpu run %q, cuda run %q", cpuStats.Device, gpuStats.Device)
	}
	var worst float64
	cr, gr := tensorRefs(cpuW), tensorRefs(gpuW)
	for ti := range cr {
		cd, gd := *cr[ti].Data, *gr[ti].Data
		scale := math.Max(maxAbs32(cd), 1e-6)
		for i := range cd {
			worst = math.Max(worst, math.Abs(float64(cd[i]-gd[i]))/scale)
		}
	}
	t.Logf("max weight difference after %d steps, relative to each tensor's largest value: %.3g", opt.Steps, worst)
	if worst > 2e-2 {
		t.Errorf("weights differ by %.3g after %d steps", worst, opt.Steps)
	}
}
