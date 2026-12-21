//go:build linux && (amd64 || arm64)

package nrc

import (
	"math"
	"testing"
	"time"
)

func TestNRCCUDAParityAndBench(t *testing.T) {
	runner, err := NewCUDARunner(0)
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer runner.Close()

	// Test both ReLU+Softplus and GELU+ReLU configurations.
	for _, tc := range []struct {
		name   string
		act    string
		outAct string
	}{
		{"ReLU_Softplus", ActivationReLU, OutputActSoftplus},
		{"GELU_ReLU", ActivationGELU, OutputActReLU},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := DefaultConfig()
			cfg.Activation = tc.act
			cfg.OutputAct = tc.outAct
			wCPU, err := NewDeterministicWeights(cfg, 42)
			if err != nil {
				t.Fatal(err)
			}
			wGPU := wCPU.Clone()

			const nTrain = 256
			inputs := make([][48]float32, nTrain)
			targets := make([][3]float32, nTrain)
			for i := range inputs {
				u := float32(i%16)/8.0 - 1.0
				v := float32(i/16)/8.0 - 1.0
				pos := [3]float32{u * 0.9, v * 0.9, float32(math.Sin(float64(i))) * 0.5}
				nrm := normalize3([3]float32{u * 0.3, 1.0, v * 0.3})
				vd := normalize3([3]float32{-u * 0.2, 0.5, 1.0})
				alb := [3]float32{0.6, 0.4 + 0.2*u, 0.3}
				inputs[i] = EncodeInput(pos, vd, nrm, 0.35, alb)
				targets[i] = cornellRadiance(pos, vd, nrm, 0.35, alb)
			}

			// Query parity
			wantQ := QueryCPU(wCPU, inputs)
			gotQ, err := QueryCUDA(wGPU, inputs)
			if err != nil {
				t.Fatal(err)
			}
			var maxQ float64
			for i := range wantQ {
				for c := 0; c < 3; c++ {
					if d := math.Abs(float64(gotQ[i][c] - wantQ[i][c])); d > maxQ {
						maxQ = d
					}
				}
			}
			if maxQ > 1e-4 {
				t.Fatalf("QueryCUDA max_abs=%g > 1e-4", maxQ)
			}

			// OnlineTrainStep parity (3 consecutive Adam steps!)
			var maxLossDiff, maxWDiff float64
			for step := 0; step < 3; step++ {
				lCPU := OnlineTrainStepCPU(wCPU, inputs, targets, cfg.LearningRate)
				lGPU, err := OnlineTrainStepCUDA(wGPU, inputs, targets, cfg.LearningRate)
				if err != nil {
					t.Fatal(err)
				}
				if d := math.Abs(float64(lGPU - lCPU)); d > maxLossDiff {
					maxLossDiff = d
				}
				fCPU, _, _ := wCPU.PackFlatWeights()
				fGPU, _, _ := wGPU.PackFlatWeights()
				for i := range fCPU {
					if d := math.Abs(float64(fGPU[i] - fCPU[i])); d > maxWDiff {
						maxWDiff = d
					}
				}
			}
			if maxLossDiff > 1e-4 || maxWDiff > 1e-4 {
				t.Fatalf("OnlineTrainStepCUDA parity failed: max_loss_diff=%g max_w_diff=%g (> 1e-4)", maxLossDiff, maxWDiff)
			}
			t.Logf("%s parity: query_max_abs=%.3e train_loss_diff=%.3e train_w_diff=%.3e", tc.name, maxQ, maxLossDiff, maxWDiff)
		})
	}

	// Benchmark N = 16384 and 65536 rays (CPU vs resident CUDA).
	cfg := DefaultConfig()
	w, err := NewDeterministicWeights(cfg, 42)
	if err != nil {
		t.Fatal(err)
	}
	off, err := runner.UploadWeights(w)
	if err != nil {
		t.Fatal(err)
	}
	for _, n := range []int{16384, 65536} {
		inputs := make([][48]float32, n)
		for i := range inputs {
			u := float32(i%256)/128.0 - 1.0
			v := float32((i/256)%256)/128.0 - 1.0
			inputs[i] = EncodeInput([3]float32{u, v, 0.2}, [3]float32{0, 0.3, 1}, [3]float32{0, 1, 0}, 0.4, [3]float32{0.7, 0.5, 0.3})
		}
		outGPU := make([][3]float32, n)
		t0 := time.Now()
		outCPU := QueryCPU(w, inputs)
		cpuDur := time.Since(t0)

		// Warmup + 20 timed iterations.
		for i := 0; i < 3; i++ {
			if err := runner.QueryResident(w, off, inputs, outGPU); err != nil {
				t.Fatal(err)
			}
		}
		const iters = 20
		t1 := time.Now()
		for i := 0; i < iters; i++ {
			if err := runner.QueryResident(w, off, inputs, outGPU); err != nil {
				t.Fatal(err)
			}
		}
		gpuDur := time.Since(t1) / iters

		var maxDiff float64
		for i := 0; i < n; i++ {
			for c := 0; c < 3; c++ {
				if d := math.Abs(float64(outGPU[i][c] - outCPU[i][c])); d > maxDiff {
					maxDiff = d
				}
			}
		}
		if maxDiff > 1e-4 {
			t.Fatalf("N=%d bench parity max_abs=%g > 1e-4", n, maxDiff)
		}
		t.Logf("NRC Query N=%5d | max_abs=%.3e | CPU=%v | CUDA=%v | speedup=%.1fx (%.2f Mrays/s)",
			n, maxDiff, cpuDur, gpuDur, float64(cpuDur)/float64(gpuDur), float64(n)/gpuDur.Seconds()/1e6)
	}
}
