//go:build linux && (amd64 || arm64)

package cuda

import (
	"math"
	"math/rand"
	"testing"
	"time"
	"unsafe"
)

func maxAbsDiffF32(a, b []float32) float64 {
	var mx float64
	for i := range a {
		d := math.Abs(float64(a[i] - b[i]))
		if d > mx {
			mx = d
		}
	}
	return mx
}

func TestLoopedMoETrainTCParityAndBench(t *testing.T) {
	r, err := openCUDAWorkspace(0)
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer r.Close()
	if r.smMajor < 8 {
		t.Skipf("TF32 Tensor Cores require sm_80+, got sm_%d%d", r.smMajor, r.smMinor)
	}

	m := &ResidentExperts{r: r}
	defer func() {
		_ = r.withContext(func() error { return m.releaseLoopedTrainLocked() })
	}()

	rng := rand.New(rand.NewSource(20261221))
	randF32 := func(n int, scale float64) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(rng.NormFloat64() * scale)
		}
		return out
	}

	// 1. Verify raw GEMM kernels (NT, TN, NN) + Q4 transposed GEMM parity.
	err = r.withContext(func() error {
		k, ok := loadLoopedTrainTCKernelsLocked(r)
		if !ok {
			t.Fatalf("failed to compile LoopedMoE train TF32 TC kernels on sm_%d%d", r.smMajor, r.smMinor)
		}
		// Test both 32x32 and 64x64 tiles plus unaligned tails.
		for _, tc := range []struct{ M, N, K int }{
			{16, 16, 32},
			{19, 27, 45},
			{64, 64, 128},
			{73, 95, 113},
		} {
			for _, mode := range []string{"nt", "tn", "nn"} {
				var aLen, bLen int
				switch mode {
				case "nt":
					aLen, bLen = tc.M*tc.K, tc.N*tc.K
				case "tn":
					aLen, bLen = tc.K*tc.M, tc.K*tc.N
				case "nn":
					aLen, bLen = tc.M*tc.K, tc.K*tc.N
				}
				invSqrtK := 0.5 / math.Sqrt(float64(tc.K))
				hA := randF32(aLen, invSqrtK)
				hB := randF32(bLen, 0.5)
				initC := randF32(tc.M*tc.N, 0.05)
				alpha := float32(0.75)

				want := make([]float32, tc.M*tc.N)
				copy(want, initC)
				for i := 0; i < tc.M; i++ {
					for j := 0; j < tc.N; j++ {
						var acc float64
						for kk := 0; kk < tc.K; kk++ {
							var av, bv float32
							switch mode {
							case "nt":
								av, bv = hA[i*tc.K+kk], hB[j*tc.K+kk]
							case "tn":
								av, bv = hA[kk*tc.M+i], hB[kk*tc.N+j]
							case "nn":
								av, bv = hA[i*tc.K+kk], hB[kk*tc.N+j]
							}
							acc += float64(av) * float64(bv)
						}
						want[i*tc.N+j] += float32(float64(alpha) * acc)
					}
				}

				var dA, dB, dC uint64
				if e := r.allocate(&dA, aLen*4, true); e != nil {
					return e
				}
				if e := r.allocate(&dB, bLen*4, true); e != nil {
					return e
				}
				if e := r.allocate(&dC, tc.M*tc.N*4, true); e != nil {
					return e
				}
				if e := uploadLoopedTrainF32(r, dA, hA); e != nil {
					return e
				}
				if e := uploadLoopedTrainF32(r, dB, hB); e != nil {
					return e
				}
				if e := uploadLoopedTrainF32(r, dC, initC); e != nil {
					return e
				}
				var fn32, fn64 uintptr
				switch mode {
				case "nt":
					fn32, fn64 = k.nt, k.nt64
				case "tn":
					fn32, fn64 = k.tn, k.tn64
				case "nn":
					fn32, fn64 = k.nn, k.nn64
				}
				if e := launchLoopedTrainTCGemm(r, fn32, fn64, dA, dB, dC, tc.M, tc.N, tc.K, alpha, 1); e != nil {
					return e
				}
				got := make([]float32, tc.M*tc.N)
				if e := downloadLoopedTrainF32(r, got, dC); e != nil {
					return e
				}
				diff := maxAbsDiffF32(got, want)
				if diff > 1e-3 {
					t.Errorf("GEMM %s %dx%dx%d max_abs=%g > 1e-3", mode, tc.M, tc.N, tc.K, diff)
				}
			}
		}

		// Q4 transposed GEMM parity: C[B, N] = A[B, K] @ W_q4[K, N]
		for _, tc := range []struct{ M, N, K int }{
			{16, 64, 128},
			{37, 192, 96},
		} {
			wRaw, wRef := packLoopedQ4(rng, tc.K, tc.N)
			hA := randF32(tc.M*tc.K, 0.25/math.Sqrt(float64(tc.K)))
			want := make([]float32, tc.M*tc.N)
			for i := 0; i < tc.M; i++ {
				for j := 0; j < tc.N; j++ {
					var acc float64
					for kk := 0; kk < tc.K; kk++ {
						acc += float64(hA[i*tc.K+kk]) * wRef[kk*tc.N+j]
					}
					want[i*tc.N+j] = float32(acc)
				}
			}
			var dA, dW, dC uint64
			if e := r.allocate(&dA, len(hA)*4, true); e != nil {
				return e
			}
			if e := r.allocate(&dW, len(wRaw), true); e != nil {
				return e
			}
			if e := r.allocate(&dC, len(want)*4, true); e != nil {
				return e
			}
			if e := uploadLoopedTrainF32(r, dA, hA); e != nil {
				return e
			}
			if e := routedCUDAError("upload Q4", r.d.upload(dW, unsafe.Pointer(&wRaw[0]), uintptr(len(wRaw)))); e != nil {
				return e
			}
			if e := launchLoopedTrainTCQ4TGemm(r, k, dA, dW, dC, tc.M, tc.N, tc.K, 1.0, 0); e != nil {
				return e
			}
			got := make([]float32, len(want))
			if e := downloadLoopedTrainF32(r, got, dC); e != nil {
				return e
			}
			diff := maxAbsDiffF32(got, want)
			if diff > 1e-3 {
				t.Errorf("Q4 TGEMM %dx%dx%d max_abs=%g > 1e-3", tc.M, tc.N, tc.K, diff)
			} else {
				t.Logf("Q4 TGEMM %dx%dx%d max_abs=%.3e", tc.M, tc.N, tc.K, diff)
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}

	// 2. LoRAForwardBatch & LoRABackwardBatch end-to-end parity vs CPU + scalar CUDA.
	const inDim, outDim, rank = 512, 512, 64
	const scale float32 = 0.5
	aW := randF32(rank*inDim, 0.25/math.Sqrt(float64(inDim)))
	bW := randF32(outDim*rank, 0.25/math.Sqrt(float64(rank)))

	for _, batch := range []int{16, 32, 64, 128} {
		x := randF32(batch*inDim, 0.25)
		dy := randF32(batch*outDim, 0.25)
		initDst := randF32(batch*outDim, 0.05)
		initDA := randF32(rank*inDim, 0.01)
		initDB := randF32(outDim*rank, 0.01)
		initDX := randF32(batch*inDim, 0.01)

		// CPU reference
		refDst := append([]float32(nil), initDst...)
		loopedLoRAForwardCPU(x, aW, bW, refDst, batch, inDim, outDim, rank, scale)
		refDA := append([]float32(nil), initDA...)
		refDB := append([]float32(nil), initDB...)
		refDX := append([]float32(nil), initDX...)
		loopedLoRABackwardCPU(x, dy, aW, bW, refDA, refDB, refDX, batch, inDim, outDim, rank, scale)

		// Scalar CUDA fallback
		t.Setenv("EOS_LOOPED_TRAIN_NO_TC", "1")
		scDst := append([]float32(nil), initDst...)
		if err := m.LoRAForwardBatch(x, aW, bW, scDst, batch, inDim, outDim, rank, scale); err != nil {
			t.Fatal(err)
		}
		scDA := append([]float32(nil), initDA...)
		scDB := append([]float32(nil), initDB...)
		scDX := append([]float32(nil), initDX...)
		if err := m.LoRABackwardBatch(x, dy, aW, bW, scDA, scDB, scDX, batch, inDim, outDim, rank, scale); err != nil {
			t.Fatal(err)
		}

		// TF32 Tensor Core CUDA
		t.Setenv("EOS_LOOPED_TRAIN_NO_TC", "")
		tcDst := append([]float32(nil), initDst...)
		if err := m.LoRAForwardBatch(x, aW, bW, tcDst, batch, inDim, outDim, rank, scale); err != nil {
			t.Fatal(err)
		}
		tcDA := append([]float32(nil), initDA...)
		tcDB := append([]float32(nil), initDB...)
		tcDX := append([]float32(nil), initDX...)
		if err := m.LoRABackwardBatch(x, dy, aW, bW, tcDA, tcDB, tcDX, batch, inDim, outDim, rank, scale); err != nil {
			t.Fatal(err)
		}

		dFwd := maxAbsDiffF32(tcDst, refDst)
		dDA := maxAbsDiffF32(tcDA, refDA)
		dDB := maxAbsDiffF32(tcDB, refDB)
		dDX := maxAbsDiffF32(tcDX, refDX)
		dFwdSc := maxAbsDiffF32(tcDst, scDst)
		dDASc := maxAbsDiffF32(tcDA, scDA)
		dDBSc := maxAbsDiffF32(tcDB, scDB)
		dDXSc := maxAbsDiffF32(tcDX, scDX)
		if dFwd > 1e-3 || dDA > 1e-3 || dDB > 1e-3 || dDX > 1e-3 {
			t.Errorf("B=%d parity vs CPU exceeded 1e-3: fwd=%g dA=%g dB=%g dx=%g", batch, dFwd, dDA, dDB, dDX)
		}

		// Benchmark scalar CUDA vs TF32 TC CUDA (warmup + 20 iters).
		const warmup, iters = 3, 20
		runBwd := func(noTC string) time.Duration {
			t.Setenv("EOS_LOOPED_TRAIN_NO_TC", noTC)
			for i := 0; i < warmup; i++ {
				if err := m.LoRABackwardBatch(x, dy, aW, bW, tcDA, tcDB, tcDX, batch, inDim, outDim, rank, scale); err != nil {
					t.Fatal(err)
				}
			}
			t0 := time.Now()
			for i := 0; i < iters; i++ {
				if err := m.LoRABackwardBatch(x, dy, aW, bW, tcDA, tcDB, tcDX, batch, inDim, outDim, rank, scale); err != nil {
					t.Fatal(err)
				}
			}
			return time.Since(t0) / iters
		}
		scalarDur := runBwd("1")
		tcDur := runBwd("")

		runFwd := func(noTC string) time.Duration {
			t.Setenv("EOS_LOOPED_TRAIN_NO_TC", noTC)
			for i := 0; i < warmup; i++ {
				if err := m.LoRAForwardBatch(x, aW, bW, tcDst, batch, inDim, outDim, rank, scale); err != nil {
					t.Fatal(err)
				}
			}
			t0 := time.Now()
			for i := 0; i < iters; i++ {
				if err := m.LoRAForwardBatch(x, aW, bW, tcDst, batch, inDim, outDim, rank, scale); err != nil {
					t.Fatal(err)
				}
			}
			return time.Since(t0) / iters
		}
		fwdScDur := runFwd("1")
		fwdTCDur := runFwd("")

		t.Logf("LoRA B=%3d (%dx%d r=%d) | cpu_err(fwd=%.2e dA=%.2e dB=%.2e dx=%.2e) sc_err(fwd=%.2e dA=%.2e dB=%.2e dx=%.2e) | fwd: scalar=%v tc=%v (%.2fx) | bwd: scalar=%v tc=%v (%.2fx)",
			batch, inDim, outDim, rank,
			dFwd, dDA, dDB, dDX,
			dFwdSc, dDASc, dDBSc, dDXSc,
			fwdScDur, fwdTCDur, float64(fwdScDur)/float64(fwdTCDur),
			scalarDur, tcDur, float64(scalarDur)/float64(tcDur))
	}

	// 3. Verify small-batch fallback (B=4 must skip TC cleanly).
	const smallB = 4
	xs := randF32(smallB*inDim, 0.25)
	dstSmall := make([]float32, smallB*outDim)
	refSmall := make([]float32, smallB*outDim)
	loopedLoRAForwardCPU(xs, aW, bW, refSmall, smallB, inDim, outDim, rank, scale)
	if err := m.LoRAForwardBatch(xs, aW, bW, dstSmall, smallB, inDim, outDim, rank, scale); err != nil {
		t.Fatal(err)
	}
	if d := maxAbsDiffF32(dstSmall, refSmall); d > 1e-5 {
		t.Errorf("small batch B=4 fallback diff=%g > 1e-5", d)
	}
}
