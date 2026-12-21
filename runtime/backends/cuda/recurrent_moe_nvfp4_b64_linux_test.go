//go:build linux && (amd64 || arm64)

package cuda

import (
	"math"
	"math/rand"
	"testing"
	"time"
	"unsafe"
)

func TestRecurrentMoENVFP4B64ParityAndBench(t *testing.T) {
	r, err := NewRoutedQ4(0, 256, 128, 8)
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer r.Close()
	if !r.hasNVFP4() {
		t.Skipf("device sm_%d%d lacks sm_120 NVFP4", r.smMajor, r.smMinor)
	}
	if err := r.withContext(func() error {
		if err := r.ensureNVFP4Kernels(); err != nil {
			return err
		}
		_, err := r.ensureNVFP4B64Kernels()
		return err
	}); err != nil {
		t.Fatalf("init NVFP4 kernels: %v", err)
	}

	syncFn := func() int32 { return 0 }
	if addr, e := lookupCUDASym(r.lib, "cuCtxSynchronize"); e == nil {
		registerCUDAFunc(&syncFn, addr)
	}
	rng := rand.New(rand.NewSource(4242))
	randNVFP4 := func(rows, cols int) (codes, scales []byte, gs float32) {
		codes = make([]byte, rows*(cols/2))
		_, _ = rng.Read(codes)
		scales = make([]byte, rows*(cols/16))
		for i := range scales {
			scales[i] = byte(0x20 + rng.Intn(0x29))
		}
		return codes, scales, 0.015 + 0.01*rng.Float32()
	}

	allocUpload := func(b []byte) uint64 {
		var p uint64
		if err := r.allocate(&p, len(b), false); err != nil {
			t.Fatal(err)
		}
		if err := routedCUDAError("upload", r.d.upload(p, unsafe.Pointer(&b[0]), uintptr(len(b)))); err != nil {
			t.Fatal(err)
		}
		return p
	}
	allocF32Upload := func(f []float32) uint64 {
		var p uint64
		if err := r.allocate(&p, len(f)*4, false); err != nil {
			t.Fatal(err)
		}
		if err := routedCUDAError("upload f32", r.d.upload(p, unsafe.Pointer(&f[0]), uintptr(len(f)*4))); err != nil {
			t.Fatal(err)
		}
		return p
	}

	// 1. Exact parity vs eos_nvfp4_gemm_b8 across odd shapes B=19, 37, 64, 128 and ragged rows.
	for _, tc := range []struct{ rows, cols, toks int }{
		{48, 128, 19},
		{80, 256, 37},
		{128, 256, 64},
		{256, 512, 128},
		{1024, 1024, 64},
		{1024, 1024, 128},
	} {
		wC, wS, wG := randNVFP4(tc.rows, tc.cols)
		uC, uS, uG := randNVFP4(tc.rows, tc.cols)
		xC, xS, _ := randNVFP4(tc.toks, tc.cols)
		xGs := make([]float32, tc.toks)
		for i := range xGs {
			xGs[i] = 0.01 + 0.02*rng.Float32()
		}

		ref := make([]float32, tc.toks*tc.rows)
		got := make([]float32, tc.toks*tc.rows)
		refGU := make([]float32, tc.toks*tc.rows)
		gotGU := make([]float32, tc.toks*tc.rows)

		if err := r.withContext(func() error {
			dwC, dwS := allocUpload(wC), allocUpload(wS)
			duC, duS := allocUpload(uC), allocUpload(uS)
			dxC, dxS, dxG := allocUpload(xC), allocUpload(xS), allocF32Upload(xGs)
			var dRef, dGot, dRefGU, dGotGU uint64
			for _, p := range []*uint64{&dRef, &dGot, &dRefGU, &dGotGU} {
				if err := r.allocate(p, len(ref)*4, false); err != nil {
					return err
				}
			}
			defer func() {
				for _, p := range []uint64{dwC, dwS, duC, duS, dxC, dxS, dxG, dRef, dGot, dRefGU, dGotGU} {
					_ = r.d.free(p)
				}
			}()

			r32, c32, t32 := int32(tc.rows), int32(tc.cols), int32(tc.toks)
			wg, ug := wG, uG
			if err := r.gpuLaunch(r.nvfp4GEMM, (tc.rows+15)/16, (tc.toks+7)/8, 128,
				unsafe.Pointer(&dwC), unsafe.Pointer(&dwS), unsafe.Pointer(&wg),
				unsafe.Pointer(&dxC), unsafe.Pointer(&dxS), unsafe.Pointer(&dxG),
				unsafe.Pointer(&dRef),
				unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&t32)); err != nil {
				return err
			}
			if err := r.LaunchNVFP4GEMMB64(dwC, dwS, wG, dxC, dxS, dxG, dGot, tc.rows, tc.cols, tc.toks); err != nil {
				return err
			}
			if err := r.gpuLaunch(r.nvfp4GateUpSwiGLU, (tc.rows+15)/16, (tc.toks+7)/8, 128,
				unsafe.Pointer(&dwC), unsafe.Pointer(&dwS), unsafe.Pointer(&wg),
				unsafe.Pointer(&duC), unsafe.Pointer(&duS), unsafe.Pointer(&ug),
				unsafe.Pointer(&dxC), unsafe.Pointer(&dxS), unsafe.Pointer(&dxG),
				unsafe.Pointer(&dRefGU),
				unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&t32)); err != nil {
				return err
			}
			if err := r.LaunchNVFP4GateUpSwiGLUB64(dwC, dwS, wG, duC, duS, uG, dxC, dxS, dxG, dGotGU, tc.rows, tc.cols, tc.toks); err != nil {
				return err
			}
			if err := routedCUDAError("sync", syncFn()); err != nil {
				return err
			}
			_ = r.d.download(unsafe.Pointer(&ref[0]), dRef, uintptr(len(ref)*4))
			_ = r.d.download(unsafe.Pointer(&got[0]), dGot, uintptr(len(got)*4))
			_ = r.d.download(unsafe.Pointer(&refGU[0]), dRefGU, uintptr(len(refGU)*4))
			_ = r.d.download(unsafe.Pointer(&gotGU[0]), dGotGU, uintptr(len(gotGU)*4))
			return nil
		}); err != nil {
			t.Fatalf("shape %+v: %v", tc, err)
		}

		maxGEMM := 0.0
		maxGU := 0.0
		for i := range ref {
			if d := math.Abs(float64(ref[i] - got[i])); d > maxGEMM {
				maxGEMM = d
			}
			if d := math.Abs(float64(refGU[i] - gotGU[i])); d > maxGU {
				maxGU = d
			}
		}
		if maxGEMM > 1e-3 || maxGU > 1e-3 {
			t.Fatalf("shape %+v parity fail: maxGEMM=%g maxGU=%g", tc, maxGEMM, maxGU)
		}
		t.Logf("PASS NVFP4 B64/B128 rows=%d cols=%d toks=%d: maxGEMM=%.3e maxGateUp=%.3e",
			tc.rows, tc.cols, tc.toks, maxGEMM, maxGU)
	}

	// 2. Benchmarks on Qwen4-like shapes (B=64 and B=128).
	for _, tc := range []struct{ rows, cols, toks int }{
		{2048, 2048, 64},
		{2048, 2048, 128},
		{4096, 2048, 64},
		{4096, 2048, 128},
	} {
		wC, wS, wG := randNVFP4(tc.rows, tc.cols)
		uC, uS, uG := randNVFP4(tc.rows, tc.cols)
		xC, xS, _ := randNVFP4(tc.toks, tc.cols)
		xGs := make([]float32, tc.toks)
		for i := range xGs {
			xGs[i] = 0.02
		}

		if err := r.withContext(func() error {
			dwC, dwS := allocUpload(wC), allocUpload(wS)
			duC, duS := allocUpload(uC), allocUpload(uS)
			dxC, dxS, dxG := allocUpload(xC), allocUpload(xS), allocF32Upload(xGs)
			var dOut uint64
			if err := r.allocate(&dOut, tc.toks*tc.rows*4, false); err != nil {
				return err
			}
			defer func() {
				for _, p := range []uint64{dwC, dwS, duC, duS, dxC, dxS, dxG, dOut} {
					_ = r.d.free(p)
				}
			}()

			r32, c32, t32 := int32(tc.rows), int32(tc.cols), int32(tc.toks)
			wg, ug := wG, uG
			var evCreate func(*uintptr, uint32) int32
			var evDestroy func(uintptr) int32
			var evRecord func(uintptr, uintptr) int32
			var evSync func(uintptr) int32
			var evElapsed func(*float32, uintptr, uintptr) int32
			if a, e := lookupCUDASym(r.lib, "cuEventCreate"); e == nil {
				registerCUDAFunc(&evCreate, a)
			}
			if a, e := lookupCUDASym(r.lib, "cuEventDestroy_v2"); e == nil {
				registerCUDAFunc(&evDestroy, a)
			}
			if a, e := lookupCUDASym(r.lib, "cuEventRecord"); e == nil {
				registerCUDAFunc(&evRecord, a)
			}
			if a, e := lookupCUDASym(r.lib, "cuEventSynchronize"); e == nil {
				registerCUDAFunc(&evSync, a)
			}
			if a, e := lookupCUDASym(r.lib, "cuEventElapsedTime"); e == nil {
				registerCUDAFunc(&evElapsed, a)
			}
			bench := func(fn func() error) time.Duration {
				for i := 0; i < 20; i++ {
					if err := fn(); err != nil {
						t.Fatal(err)
					}
				}
				_ = syncFn()
				const iters = 100
				if evCreate != nil && evElapsed != nil {
					var ev0, ev1 uintptr
					_ = evCreate(&ev0, 0)
					_ = evCreate(&ev1, 0)
					_ = evRecord(ev0, 0)
					for i := 0; i < iters; i++ {
						if err := fn(); err != nil {
							t.Fatal(err)
						}
					}
					_ = evRecord(ev1, 0)
					_ = evSync(ev1)
					var ms float32
					_ = evElapsed(&ms, ev0, ev1)
					_ = evDestroy(ev0)
					_ = evDestroy(ev1)
					return time.Duration(float64(ms) * 1e6 / iters)
				}
				t0 := time.Now()
				for i := 0; i < iters; i++ {
					if err := fn(); err != nil {
						t.Fatal(err)
					}
				}
				_ = syncFn()
				return time.Since(t0) / iters
			}

			dB8 := bench(func() error {
				return r.gpuLaunch(r.nvfp4GEMM, (tc.rows+15)/16, (tc.toks+7)/8, 128,
					unsafe.Pointer(&dwC), unsafe.Pointer(&dwS), unsafe.Pointer(&wg),
					unsafe.Pointer(&dxC), unsafe.Pointer(&dxS), unsafe.Pointer(&dxG),
					unsafe.Pointer(&dOut), unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&t32))
			})
			dB64 := bench(func() error {
				return r.LaunchNVFP4GEMMB64Only(dwC, dwS, wG, dxC, dxS, dxG, dOut, tc.rows, tc.cols, tc.toks)
			})
			dB128 := bench(func() error {
				return r.LaunchNVFP4GEMMB128(dwC, dwS, wG, dxC, dxS, dxG, dOut, tc.rows, tc.cols, tc.toks)
			})
			dGUB8 := bench(func() error {
				return r.gpuLaunch(r.nvfp4GateUpSwiGLU, (tc.rows+15)/16, (tc.toks+7)/8, 128,
					unsafe.Pointer(&dwC), unsafe.Pointer(&dwS), unsafe.Pointer(&wg),
					unsafe.Pointer(&duC), unsafe.Pointer(&duS), unsafe.Pointer(&ug),
					unsafe.Pointer(&dxC), unsafe.Pointer(&dxS), unsafe.Pointer(&dxG),
					unsafe.Pointer(&dOut), unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&t32))
			})
			dGUB64 := bench(func() error {
				return r.LaunchNVFP4GateUpSwiGLUB64(dwC, dwS, wG, duC, duS, uG, dxC, dxS, dxG, dOut, tc.rows, tc.cols, tc.toks)
			})
			t.Logf("BENCH NVFP4 %dx%d B=%d | GEMM b8=%v b64=%v (%.2fx) b128=%v (%.2fx) | GateUp b8=%v b64=%v (%.2fx)",
				tc.rows, tc.cols, tc.toks,
				dB8, dB64, float64(dB8)/float64(dB64), dB128, float64(dB8)/float64(dB128),
				dGUB8, dGUB64, float64(dGUB8)/float64(dGUB64))
			return nil
		}); err != nil {
			t.Fatal(err)
		}
	}
}
