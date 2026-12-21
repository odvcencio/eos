//go:build linux && (amd64 || arm64)

package cuda

import (
	"math"
	"math/rand"
	"testing"
	"time"
	"unsafe"

	eosruntime "m31labs.dev/eos/runtime"
)

func TestDistillJSDCECUDA(t *testing.T) {
	r, err := NewRoutedQ4(0, 256, 128, 8)
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer r.Close()
	if err := r.withContext(func() error {
		_, err := r.ensureDistillJSDCEKernels()
		return err
	}); err != nil {
		t.Fatalf("compile distill jsd/ce kernels: %v", err)
	}

	syncFn := func() int32 { return 0 }
	if addr, e := lookupCUDASym(r.lib, "cuCtxSynchronize"); e == nil {
		registerCUDAFunc(&syncFn, addr)
	}
	rng := rand.New(rand.NewSource(777))
	// 1. Parity test against runtime.TwoPassSoftcapCE / BackwardSoftcapCE / TwoPassJSD / BackwardJSD
	const B, V = 8, 4099 // odd V to test tail handling
	student := make([]float32, B*V)
	teacher := make([]float32, B*V)
	targets := make([]int32, B)
	for i := range student {
		student[i] = float32(rng.NormFloat64() * 8.0)
		teacher[i] = float32(rng.NormFloat64() * 8.0)
	}
	// Include extreme values for overflow-free odd tanh + tiny values for Taylor branch.
	student[0] = 1000.0
	student[1] = -1000.0
	student[2] = 0.001
	student[3] = -0.001
	for b := 0; b < B; b++ {
		if b == 2 || b == 5 {
			targets[b] = -1 // masked rows (zero-sync skip)
		} else {
			targets[b] = int32(rng.Intn(V))
		}
	}

	for _, softcap := range []float32{0.0, 30.0} {
		gpuScalars := make([]float32, B*4)
		gpuGrad := make([]float32, B*V)
		if err := r.withContext(func() error {
			var dS, dT, dSc, dG uint64
			for _, spec := range []struct {
				p *uint64
				n int
			}{{&dS, B * V * 4}, {&dT, B * 4}, {&dSc, B * 4 * 4}, {&dG, B * V * 4}} {
				if err := r.allocate(spec.p, spec.n, false); err != nil {
					return err
				}
			}
			defer func() {
				for _, p := range []uint64{dS, dT, dSc, dG} {
					_ = r.d.free(p)
				}
			}()
			_ = r.d.upload(dS, unsafe.Pointer(&student[0]), uintptr(len(student)*4))
			_ = r.d.upload(dT, unsafe.Pointer(&targets[0]), uintptr(len(targets)*4))
			if err := r.LaunchSoftcapCEForward(dS, dT, dSc, softcap, B, V); err != nil {
				return err
			}
			if err := r.LaunchSoftcapCEBackward(dS, dT, dSc, dG, softcap, B, V); err != nil {
				return err
			}
			_ = syncFn()
			_ = r.d.download(unsafe.Pointer(&gpuScalars[0]), dSc, uintptr(len(gpuScalars)*4))
			_ = r.d.download(unsafe.Pointer(&gpuGrad[0]), dG, uintptr(len(gpuGrad)*4))
			return nil
		}); err != nil {
			t.Fatal(err)
		}
		maxSc, maxGr := 0.0, 0.0
		cpuGrad := make([]float32, V)
		for b := 0; b < B; b++ {
			if targets[b] < 0 {
				for j := 0; j < 4; j++ {
					if gpuScalars[b*4+j] != 0 {
						t.Fatalf("masked row %d scalar[%d]=%g != 0", b, j, gpuScalars[b*4+j])
					}
				}
				for i := 0; i < V; i++ {
					if gpuGrad[b*V+i] != 0 {
						t.Fatalf("masked row %d grad[%d]=%g != 0", b, i, gpuGrad[b*V+i])
					}
				}
				continue
			}
			refSc, err := eosruntime.TwoPassSoftcapCE(student[b*V:(b+1)*V], int(targets[b]), softcap)
			if err != nil {
				t.Fatal(err)
			}
			want := [4]float32{refSc.LSES, refSc.LSET, refSc.KS, refSc.Loss}
			for j := 0; j < 4; j++ {
				if d := math.Abs(float64(gpuScalars[b*4+j] - want[j])); d > maxSc {
					maxSc = d
				}
			}
			if err := eosruntime.BackwardSoftcapCE(student[b*V:(b+1)*V], int(targets[b]), softcap, refSc, cpuGrad); err != nil {
				t.Fatal(err)
			}
			for i := 0; i < V; i++ {
				if d := math.Abs(float64(gpuGrad[b*V+i] - cpuGrad[i])); d > maxGr {
					maxGr = d
				}
			}
		}
		if maxSc > 1e-5 || maxGr > 1e-5 {
			t.Fatalf("softcapCE(%.1f) parity fail: maxSc=%g maxGr=%g", softcap, maxSc, maxGr)
		}
		t.Logf("PASS SoftcapCE(softcap=%.1f): maxScalar=%.3e maxGrad=%.3e", softcap, maxSc, maxGr)
	}

	for _, tc := range []struct{ beta, temp float32 }{{0.5, 1.0}, {0.25, 1.5}} {
		gpuScalars := make([]float32, B*4)
		gpuGrad := make([]float32, B*V)
		if err := r.withContext(func() error {
			var dS, dTea, dT, dSc, dG uint64
			for _, spec := range []struct {
				p *uint64
				n int
			}{{&dS, B * V * 4}, {&dTea, B * V * 4}, {&dT, B * 4}, {&dSc, B * 4 * 4}, {&dG, B * V * 4}} {
				if err := r.allocate(spec.p, spec.n, false); err != nil {
					return err
				}
			}
			defer func() {
				for _, p := range []uint64{dS, dTea, dT, dSc, dG} {
					_ = r.d.free(p)
				}
			}()
			_ = r.d.upload(dS, unsafe.Pointer(&student[0]), uintptr(len(student)*4))
			_ = r.d.upload(dTea, unsafe.Pointer(&teacher[0]), uintptr(len(teacher)*4))
			_ = r.d.upload(dT, unsafe.Pointer(&targets[0]), uintptr(len(targets)*4))
			if err := r.LaunchJSDForward(dS, dTea, dT, dSc, tc.beta, tc.temp, B, V); err != nil {
				return err
			}
			if err := r.LaunchJSDBackward(dS, dTea, dT, dSc, dG, tc.beta, tc.temp, B, V); err != nil {
				return err
			}
			_ = syncFn()
			_ = r.d.download(unsafe.Pointer(&gpuScalars[0]), dSc, uintptr(len(gpuScalars)*4))
			_ = r.d.download(unsafe.Pointer(&gpuGrad[0]), dG, uintptr(len(gpuGrad)*4))
			return nil
		}); err != nil {
			t.Fatal(err)
		}
		maxSc, maxGr := 0.0, 0.0
		cpuGrad := make([]float32, V)
		for b := 0; b < B; b++ {
			if targets[b] < 0 {
				if gpuScalars[b*4+3] != 0 {
					t.Fatalf("masked JSD row %d loss=%g != 0", b, gpuScalars[b*4+3])
				}
				continue
			}
			refSc, err := eosruntime.TwoPassJSD(student[b*V:(b+1)*V], teacher[b*V:(b+1)*V], tc.beta, tc.temp)
			if err != nil {
				t.Fatal(err)
			}
			want := [4]float32{refSc.LSES, refSc.LSET, refSc.KS, refSc.Loss}
			for j := 0; j < 4; j++ {
				if d := math.Abs(float64(gpuScalars[b*4+j] - want[j])); d > maxSc {
					maxSc = d
				}
			}
			if err := eosruntime.BackwardJSD(student[b*V:(b+1)*V], teacher[b*V:(b+1)*V], tc.beta, tc.temp, refSc, cpuGrad); err != nil {
				t.Fatal(err)
			}
			for i := 0; i < V; i++ {
				if d := math.Abs(float64(gpuGrad[b*V+i] - cpuGrad[i])); d > maxGr {
					maxGr = d
				}
			}
		}
		if maxSc > 1e-5 || maxGr > 1e-5 {
			t.Fatalf("JSD(beta=%.2f,temp=%.2f) parity fail: maxSc=%g maxGr=%g", tc.beta, tc.temp, maxSc, maxGr)
		}
		t.Logf("PASS JSD(beta=%.2f,temp=%.2f): maxScalar=%.3e maxGrad=%.3e", tc.beta, tc.temp, maxSc, maxGr)
	}

	// 2. Benchmark RTX 5070 Ti vs CPU Go on B=32, V=65536 and V=202048.
	for _, Vb := range []int{65536, 202048} {
		const Bb = 32
		sBuf := make([]float32, Bb*Vb)
		tBuf := make([]float32, Bb*Vb)
		tgts := make([]int32, Bb)
		for i := range sBuf {
			sBuf[i] = float32(rng.NormFloat64() * 2.0)
			tBuf[i] = float32(rng.NormFloat64() * 2.0)
		}
		for b := 0; b < Bb; b++ {
			tgts[b] = int32(rng.Intn(Vb))
		}
		cGrad := make([]float32, Vb)
		t0 := time.Now()
		for b := 0; b < Bb; b++ {
			sc, _ := eosruntime.TwoPassSoftcapCE(sBuf[b*Vb:(b+1)*Vb], int(tgts[b]), 30.0)
			_ = eosruntime.BackwardSoftcapCE(sBuf[b*Vb:(b+1)*Vb], int(tgts[b]), 30.0, sc, cGrad)
		}
		cpuCE := time.Since(t0)

		t0 = time.Now()
		for b := 0; b < Bb; b++ {
			sc, _ := eosruntime.TwoPassJSD(sBuf[b*Vb:(b+1)*Vb], tBuf[b*Vb:(b+1)*Vb], 0.5, 1.0)
			_ = eosruntime.BackwardJSD(sBuf[b*Vb:(b+1)*Vb], tBuf[b*Vb:(b+1)*Vb], 0.5, 1.0, sc, cGrad)
		}
		cpuJSD := time.Since(t0)

		var gpuCE, gpuJSD time.Duration
		if err := r.withContext(func() error {
			var dS, dTea, dT, dSc, dG uint64
			for _, spec := range []struct {
				p *uint64
				n int
			}{{&dS, Bb * Vb * 4}, {&dTea, Bb * Vb * 4}, {&dT, Bb * 4}, {&dSc, Bb * 4 * 4}, {&dG, Bb * Vb * 4}} {
				if err := r.allocate(spec.p, spec.n, false); err != nil {
					return err
				}
			}
			defer func() {
				for _, p := range []uint64{dS, dTea, dT, dSc, dG} {
					_ = r.d.free(p)
				}
			}()
			_ = r.d.upload(dS, unsafe.Pointer(&sBuf[0]), uintptr(len(sBuf)*4))
			_ = r.d.upload(dTea, unsafe.Pointer(&tBuf[0]), uintptr(len(tBuf)*4))
			_ = r.d.upload(dT, unsafe.Pointer(&tgts[0]), uintptr(len(tgts)*4))
			for i := 0; i < 5; i++ {
				_ = r.LaunchSoftcapCEForward(dS, dT, dSc, 30.0, Bb, Vb)
				_ = r.LaunchSoftcapCEBackward(dS, dT, dSc, dG, 30.0, Bb, Vb)
				_ = r.LaunchJSDForward(dS, dTea, dT, dSc, 0.5, 1.0, Bb, Vb)
				_ = r.LaunchJSDBackward(dS, dTea, dT, dSc, dG, 0.5, 1.0, Bb, Vb)
			}
			_ = syncFn()
			const iters = 30
			st := time.Now()
			for i := 0; i < iters; i++ {
				_ = r.LaunchSoftcapCEForward(dS, dT, dSc, 30.0, Bb, Vb)
				_ = r.LaunchSoftcapCEBackward(dS, dT, dSc, dG, 30.0, Bb, Vb)
			}
			_ = syncFn()
			gpuCE = time.Since(st) / iters

			st = time.Now()
			for i := 0; i < iters; i++ {
				_ = r.LaunchJSDForward(dS, dTea, dT, dSc, 0.5, 1.0, Bb, Vb)
				_ = r.LaunchJSDBackward(dS, dTea, dT, dSc, dG, 0.5, 1.0, Bb, Vb)
			}
			_ = syncFn()
			gpuJSD = time.Since(st) / iters
			return nil
		}); err != nil {
			t.Fatal(err)
		}
		t.Logf("BENCH JSD/CE B=%d V=%d | SoftcapCE fwd+bwd CPU=%v GPU=%v (%.1fx) | JSD fwd+bwd CPU=%v GPU=%v (%.1fx)",
			Bb, Vb, cpuCE, gpuCE, float64(cpuCE)/float64(gpuCE), cpuJSD, gpuJSD, float64(cpuJSD)/float64(gpuJSD))
	}
}
