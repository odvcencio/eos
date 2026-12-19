//go:build linux && cgo

package cuda

import (
	"fmt"
	"math"
	"math/rand"
	"path/filepath"
	"reflect"
	"testing"
	"time"
)

func hostF32ToBF16Bits(f float32) uint16 {
	u := math.Float32bits(f)
	if (u & 0x7FFFFFFF) > 0x7F800000 {
		return uint16((u >> 16) | 0x0040)
	}
	bias := uint32(0x00007FFF) + ((u >> 16) & 1)
	return uint16((u + bias) >> 16)
}

func hostBF16BitsToF32(h uint16) float32 {
	return math.Float32frombits(uint32(h) << 16)
}

func hostRoundBF16(xs []float32) []float32 {
	out := make([]float32, len(xs))
	for i, v := range xs {
		out[i] = hostBF16BitsToF32(hostF32ToBF16Bits(v))
	}
	return out
}

func hostRandF32(rng *rand.Rand, n int, scale float32) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = (rng.Float32()*2 - 1) * scale
	}
	return out
}

func assertMaxAbsRel(t *testing.T, name string, got, want []float32, maxAbsTol, maxRelTol float64) (float64, float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s length mismatch: got %d want %d", name, len(got), len(want))
	}
	maxAbs := 0.0
	maxRel := 0.0
	maxIdx := -1
	for i := range got {
		if math.IsNaN(float64(got[i])) || math.IsInf(float64(got[i]), 0) {
			t.Fatalf("%s[%d] is non-finite: %v (want %v)", name, i, got[i], want[i])
		}
		absErr := math.Abs(float64(got[i]) - float64(want[i]))
		denom := math.Max(math.Abs(float64(want[i])), 1e-3)
		relErr := absErr / denom
		if absErr > maxAbs {
			maxAbs = absErr
			maxIdx = i
		}
		if relErr > maxRel {
			maxRel = relErr
		}
	}
	if maxAbs > maxAbsTol && maxRel > maxRelTol {
		t.Fatalf("%s parity exceeded tolerance: maxAbs=%.6g (tol %.6g) maxRel=%.6g (tol %.6g) at idx=%d got=%.6g want=%.6g",
			name, maxAbs, maxAbsTol, maxRel, maxRelTol, maxIdx, got[maxIdx], want[maxIdx])
	}
	return maxAbs, maxRel
}

func uploadAsBF16(t testing.TB, k *FastKernels, data []float32) uint64 {
	t.Helper()
	f32Ptr, err := k.UploadF32(data)
	if err != nil {
		t.Fatalf("UploadF32: %v", err)
	}
	defer k.Free(f32Ptr)
	bf16Ptr, err := k.AllocBF16(len(data))
	if err != nil {
		t.Fatalf("AllocBF16: %v", err)
	}
	if err := k.F32ToBF16(0, f32Ptr, bf16Ptr, len(data)); err != nil {
		t.Fatalf("F32ToBF16: %v", err)
	}
	if err := k.Sync(); err != nil {
		t.Fatalf("Sync: %v", err)
	}
	return bf16Ptr
}

func downloadFromBF16(t *testing.T, k *FastKernels, ptr uint64, n int) []float32 {
	t.Helper()
	f32Ptr, err := k.AllocF32(n)
	if err != nil {
		t.Fatalf("AllocF32: %v", err)
	}
	defer k.Free(f32Ptr)
	if err := k.BF16ToF32(0, ptr, f32Ptr, n); err != nil {
		t.Fatalf("BF16ToF32: %v", err)
	}
	if err := k.Sync(); err != nil {
		t.Fatalf("Sync: %v", err)
	}
	out := make([]float32, n)
	if err := k.DownloadF32(out, f32Ptr); err != nil {
		t.Fatalf("DownloadF32: %v", err)
	}
	return out
}

func hostMatMul(a, b, cInit []float32, m, n, k int, transA, transB bool, alpha, beta float32) []float32 {
	out := make([]float32, m*n)
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			var acc float64
			for p := 0; p < k; p++ {
				var av float32
				if !transA {
					av = a[i*k+p]
				} else {
					av = a[p*m+i]
				}
				var bv float32
				if !transB {
					bv = b[p*n+j]
				} else {
					bv = b[j*k+p]
				}
				acc += float64(av) * float64(bv)
			}
			var cv float64
			if cInit != nil {
				cv = float64(cInit[i*n+j])
			}
			out[i*n+j] = float32(float64(alpha)*acc + float64(beta)*cv)
		}
	}
	return out
}

func TestFastTransformerMatMulParity(t *testing.T) {
	rt, err := newDeviceRuntime()
	if err != nil || rt == nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer rt.close()

	lt, err := NewFastCublasLt(rt)
	if err != nil {
		t.Fatalf("NewFastCublasLt: %v", err)
	}
	defer lt.Close()

	k, err := NewFastKernels(rt)
	if err != nil {
		t.Fatalf("NewFastKernels: %v", err)
	}
	defer k.Close()

	rng := rand.New(rand.NewSource(101))
	shapes := []struct{ m, n, k int }{
		{17, 23, 19},
		{64, 96, 128},
	}
	combos := []struct{ transA, transB bool }{
		{false, false},
		{false, true},
		{true, false},
		{true, true},
	}

	for _, sh := range shapes {
		for _, tc := range combos {
			aF32 := hostRandF32(rng, sh.m*sh.k, 0.5)
			bF32 := hostRandF32(rng, sh.k*sh.n, 0.5)
			cInit := hostRandF32(rng, sh.m*sh.n, 0.25)
			alpha, beta := float32(1.25), float32(0.5)

			wantF32 := hostMatMul(aF32, bF32, cInit, sh.m, sh.n, sh.k, tc.transA, tc.transB, alpha, beta)
			aBF16Host := hostRoundBF16(aF32)
			bBF16Host := hostRoundBF16(bF32)
			cBF16Host := hostRoundBF16(cInit)
			wantBF16 := hostMatMul(aBF16Host, bBF16Host, cBF16Host, sh.m, sh.n, sh.k, tc.transA, tc.transB, alpha, beta)

			dA, err := k.UploadF32(aF32)
			if err != nil {
				t.Fatalf("upload A: %v", err)
			}
			dB, err := k.UploadF32(bF32)
			if err != nil {
				t.Fatalf("upload B: %v", err)
			}
			dC, err := k.UploadF32(cInit)
			if err != nil {
				t.Fatalf("upload C: %v", err)
			}

			// 1. Pedantic FP32
			if err := lt.MatMulF32Pedantic(0, dA, dB, dC, sh.m, sh.n, sh.k, tc.transA, tc.transB, alpha, beta); err != nil {
				t.Fatalf("MatMulF32Pedantic: %v", err)
			}
			if err := k.Sync(); err != nil {
				t.Fatalf("sync: %v", err)
			}
			gotPed := make([]float32, sh.m*sh.n)
			_ = k.DownloadF32(gotPed, dC)
			maxAbsPed, _ := assertMaxAbsRel(t, fmt.Sprintf("F32Pedantic(%dx%dx%d, tA=%v, tB=%v)", sh.m, sh.n, sh.k, tc.transA, tc.transB), gotPed, wantF32, 1e-4, 1e-4)

			// 2. TF32
			_ = k.CopyF32(dC, cInit)
			if err := lt.MatMulTF32(0, dA, dB, dC, sh.m, sh.n, sh.k, tc.transA, tc.transB, alpha, beta); err != nil {
				t.Fatalf("MatMulTF32: %v", err)
			}
			_ = k.Sync()
			gotTF32 := make([]float32, sh.m*sh.n)
			_ = k.DownloadF32(gotTF32, dC)
			maxAbsTF32, _ := assertMaxAbsRel(t, fmt.Sprintf("TF32(%dx%dx%d, tA=%v, tB=%v)", sh.m, sh.n, sh.k, tc.transA, tc.transB), gotTF32, wantF32, 2e-2, 2e-2)

			k.Free(dA)
			k.Free(dB)
			k.Free(dC)

			// 3. BF16 -> BF16
			dABF16 := uploadAsBF16(t, k, aF32)
			dBBF16 := uploadAsBF16(t, k, bF32)
			dCBF16 := uploadAsBF16(t, k, cInit)
			if err := lt.MatMulBF16(0, dABF16, dBBF16, dCBF16, sh.m, sh.n, sh.k, tc.transA, tc.transB, alpha, beta); err != nil {
				t.Fatalf("MatMulBF16: %v", err)
			}
			_ = k.Sync()
			gotBF16 := downloadFromBF16(t, k, dCBF16, sh.m*sh.n)
			maxAbsBF16, _ := assertMaxAbsRel(t, fmt.Sprintf("BF16(%dx%dx%d, tA=%v, tB=%v)", sh.m, sh.n, sh.k, tc.transA, tc.transB), gotBF16, wantBF16, 5e-2, 2e-2)

			// 4. BF16 -> F32
			dCF32, _ := k.UploadF32(cInit)
			if err := lt.MatMulBF16ToF32(0, dABF16, dBBF16, dCF32, sh.m, sh.n, sh.k, tc.transA, tc.transB, alpha, beta); err != nil {
				t.Fatalf("MatMulBF16ToF32: %v", err)
			}
			_ = k.Sync()
			gotBF16F32 := make([]float32, sh.m*sh.n)
			_ = k.DownloadF32(gotBF16F32, dCF32)
			maxAbsBF16F32, _ := assertMaxAbsRel(t, fmt.Sprintf("BF16ToF32(%dx%dx%d, tA=%v, tB=%v)", sh.m, sh.n, sh.k, tc.transA, tc.transB), gotBF16F32, wantBF16, 5e-2, 2e-2)

			k.Free(dABF16)
			k.Free(dBBF16)
			k.Free(dCBF16)
			k.Free(dCF32)

			t.Logf("MatMul (%dx%dx%d tA=%v tB=%v): Pedantic=%.2e TF32=%.2e BF16=%.2e BF16->F32=%.2e",
				sh.m, sh.n, sh.k, tc.transA, tc.transB, maxAbsPed, maxAbsTF32, maxAbsBF16, maxAbsBF16F32)
		}
	}
}

func requireFastKernels(t testing.TB) *FastKernels {
	t.Helper()
	rt, err := newDeviceRuntime()
	if err != nil || rt == nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	rt.close()
	k, err := NewFastKernels(nil)
	if err != nil {
		t.Fatalf("NewFastKernels: %v", err)
	}
	return k
}

func requireFastEngine(t *testing.T, cfg FastTransformerConfig) *FastTransformerEngine {
	t.Helper()
	rt, err := newDeviceRuntime()
	if err != nil || rt == nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	rt.close()
	eng, err := NewFastTransformerEngine(cfg)
	if err != nil {
		t.Fatalf("NewFastTransformerEngine: %v", err)
	}
	return eng
}

func TestFastTransformerEmbedGatherScatterParity(t *testing.T) {
	k := requireFastKernels(t)
	defer k.Close()

	rng := rand.New(rand.NewSource(102))
	vocab, totalTok, dim := 50, 37, 192
	tokens := make([]int32, totalTok)
	for i := range tokens {
		if i%9 == 0 {
			tokens[i] = -1
		} else {
			tokens[i] = int32(rng.Intn(vocab))
		}
	}
	table := hostRandF32(rng, vocab*dim, 1.0)
	gradOut := hostRandF32(rng, totalTok*dim, 0.5)

	wantOut := make([]float32, totalTok*dim)
	wantGrad := make([]float32, vocab*dim)
	for r, tok := range tokens {
		if tok >= 0 && int(tok) < vocab {
			for d := 0; d < dim; d++ {
				wantOut[r*dim+d] = table[int(tok)*dim+d]
				wantGrad[int(tok)*dim+d] += gradOut[r*dim+d]
			}
		}
	}

	dTok, _ := k.UploadI32(tokens)
	dTbl, _ := k.UploadF32(table)
	dOut, _ := k.AllocF32(totalTok * dim)
	dGOut, _ := k.UploadF32(gradOut)
	dGTbl, _ := k.AllocF32(vocab * dim)
	defer k.Free(dTok)
	defer k.Free(dTbl)
	defer k.Free(dOut)
	defer k.Free(dGOut)
	defer k.Free(dGTbl)

	_ = k.ZeroF32(0, dGTbl, vocab*dim)
	if err := k.EmbedGatherFwd(0, dTok, dTbl, dOut, totalTok, dim, vocab, false); err != nil {
		t.Fatalf("EmbedGatherFwd: %v", err)
	}
	if err := k.EmbedScatterBwd(0, dTok, dGOut, dGTbl, totalTok, dim, vocab, false); err != nil {
		t.Fatalf("EmbedScatterBwd: %v", err)
	}
	_ = k.Sync()

	gotOut := make([]float32, totalTok*dim)
	gotGrad := make([]float32, vocab*dim)
	_ = k.DownloadF32(gotOut, dOut)
	_ = k.DownloadF32(gotGrad, dGTbl)

	maxOut, _ := assertMaxAbsRel(t, "EmbedGatherFwd_F32", gotOut, wantOut, 1e-6, 1e-6)
	maxGrad, _ := assertMaxAbsRel(t, "EmbedScatterBwd_F32", gotGrad, wantGrad, 1e-5, 1e-5)
	t.Logf("EmbedGatherFwd maxAbs=%.2e, EmbedScatterBwd maxAbs=%.2e", maxOut, maxGrad)
}

func TestFastTransformerRMSNormAndLayerNormParity(t *testing.T) {
	k := requireFastKernels(t)
	defer k.Close()

	rng := rand.New(rand.NewSource(103))
	rows, dim := 29, 192
	eps := float32(1e-5)
	x := hostRandF32(rng, rows*dim, 1.5)
	w := hostRandF32(rng, dim, 1.0)
	b := hostRandF32(rng, dim, 0.5)
	gOut := hostRandF32(rng, rows*dim, 0.5)

	wantRMSY := make([]float32, rows*dim)
	wantRMSDX := make([]float32, rows*dim)
	wantRMSDW := make([]float32, dim)
	for r := 0; r < rows; r++ {
		var sq float64
		for d := 0; d < dim; d++ {
			v := float64(x[r*dim+d])
			sq += v * v
		}
		inv := 1.0 / math.Sqrt(sq/float64(dim)+float64(eps))
		var dot float64
		for d := 0; d < dim; d++ {
			xhat := float64(x[r*dim+d]) * inv
			wantRMSY[r*dim+d] = float32(xhat * float64(w[d]))
			dot += float64(gOut[r*dim+d]) * float64(w[d]) * xhat
			wantRMSDW[d] += float32(float64(gOut[r*dim+d]) * xhat)
		}
		meanDot := dot / float64(dim)
		for d := 0; d < dim; d++ {
			xhat := float64(x[r*dim+d]) * inv
			wantRMSDX[r*dim+d] = float32(inv * (float64(gOut[r*dim+d])*float64(w[d]) - xhat*meanDot))
		}
	}

	dX, _ := k.UploadF32(x)
	dW, _ := k.UploadF32(w)
	dB, _ := k.UploadF32(b)
	dGOut, _ := k.UploadF32(gOut)
	dY, _ := k.AllocF32(rows * dim)
	dInv, _ := k.AllocF32(rows)
	dMean, _ := k.AllocF32(rows)
	dGX, _ := k.AllocF32(rows * dim)
	dGW, _ := k.AllocF32(dim)
	dGB, _ := k.AllocF32(dim)
	defer k.Free(dX)
	defer k.Free(dW)
	defer k.Free(dB)
	defer k.Free(dGOut)
	defer k.Free(dY)
	defer k.Free(dInv)
	defer k.Free(dMean)
	defer k.Free(dGX)
	defer k.Free(dGW)
	defer k.Free(dGB)

	_ = k.ZeroF32(0, dGW, dim)
	if err := k.RMSNormFwd(0, dX, dW, dY, dInv, rows, dim, eps, false); err != nil {
		t.Fatalf("RMSNormFwd: %v", err)
	}
	if err := k.RMSNormBwd(0, dGOut, dX, dW, dInv, dGX, dGW, rows, dim, false); err != nil {
		t.Fatalf("RMSNormBwd: %v", err)
	}
	_ = k.Sync()

	gotY := make([]float32, rows*dim)
	gotGX := make([]float32, rows*dim)
	gotGW := make([]float32, dim)
	_ = k.DownloadF32(gotY, dY)
	_ = k.DownloadF32(gotGX, dGX)
	_ = k.DownloadF32(gotGW, dGW)
	rmsYErr, _ := assertMaxAbsRel(t, "RMSNormFwd", gotY, wantRMSY, 1e-5, 1e-5)
	rmsXErr, _ := assertMaxAbsRel(t, "RMSNormBwd_dX", gotGX, wantRMSDX, 1e-5, 1e-5)
	rmsWErr, _ := assertMaxAbsRel(t, "RMSNormBwd_dW", gotGW, wantRMSDW, 1e-4, 1e-4)

	wantLNY := make([]float32, rows*dim)
	wantLNDX := make([]float32, rows*dim)
	wantLNDW := make([]float32, dim)
	wantLNDB := make([]float32, dim)
	for r := 0; r < rows; r++ {
		var sum float64
		for d := 0; d < dim; d++ {
			sum += float64(x[r*dim+d])
		}
		mean := sum / float64(dim)
		var vsum float64
		for d := 0; d < dim; d++ {
			df := float64(x[r*dim+d]) - mean
			vsum += df * df
		}
		inv := 1.0 / math.Sqrt(vsum/float64(dim)+float64(eps))
		var s1, s2 float64
		for d := 0; d < dim; d++ {
			xhat := (float64(x[r*dim+d]) - mean) * inv
			wantLNY[r*dim+d] = float32(xhat*float64(w[d]) + float64(b[d]))
			dxhat := float64(gOut[r*dim+d]) * float64(w[d])
			s1 += dxhat
			s2 += dxhat * xhat
			wantLNDW[d] += float32(float64(gOut[r*dim+d]) * xhat)
			wantLNDB[d] += gOut[r*dim+d]
		}
		m1, m2 := s1/float64(dim), s2/float64(dim)
		for d := 0; d < dim; d++ {
			xhat := (float64(x[r*dim+d]) - mean) * inv
			dxhat := float64(gOut[r*dim+d]) * float64(w[d])
			wantLNDX[r*dim+d] = float32(inv * (dxhat - m1 - xhat*m2))
		}
	}

	_ = k.ZeroF32(0, dGW, dim)
	_ = k.ZeroF32(0, dGB, dim)
	if err := k.LayerNormFwd(0, dX, dW, dB, dY, dMean, dInv, rows, dim, eps, false); err != nil {
		t.Fatalf("LayerNormFwd: %v", err)
	}
	if err := k.LayerNormBwd(0, dGOut, dX, dW, dMean, dInv, dGX, dGW, dGB, rows, dim, false); err != nil {
		t.Fatalf("LayerNormBwd: %v", err)
	}
	_ = k.Sync()

	_ = k.DownloadF32(gotY, dY)
	_ = k.DownloadF32(gotGX, dGX)
	_ = k.DownloadF32(gotGW, dGW)
	gotGB := make([]float32, dim)
	_ = k.DownloadF32(gotGB, dGB)

	lnYErr, _ := assertMaxAbsRel(t, "LayerNormFwd", gotY, wantLNY, 1e-5, 1e-5)
	lnXErr, _ := assertMaxAbsRel(t, "LayerNormBwd_dX", gotGX, wantLNDX, 1e-5, 1e-5)
	lnWErr, _ := assertMaxAbsRel(t, "LayerNormBwd_dW", gotGW, wantLNDW, 1e-4, 1e-4)
	lnBErr, _ := assertMaxAbsRel(t, "LayerNormBwd_dB", gotGB, wantLNDB, 1e-4, 1e-4)

	t.Logf("RMSNorm maxAbs: fwd=%.2e dx=%.2e dw=%.2e | LayerNorm maxAbs: fwd=%.2e dx=%.2e dw=%.2e db=%.2e",
		rmsYErr, rmsXErr, rmsWErr, lnYErr, lnXErr, lnWErr, lnBErr)
}

func TestFastTransformerRoPEAndActivationsParity(t *testing.T) {
	k := requireFastKernels(t)
	defer k.Close()

	rng := rand.New(rand.NewSource(104))
	batch, seqLen, heads, headDim, posOffset := 2, 19, 6, 64, 7
	maxSeq := seqLen + posOffset + 4
	halfDim := headDim / 2
	cosTbl := make([]float32, maxSeq*halfDim)
	sinTbl := make([]float32, maxSeq*halfDim)
	for pos := 0; pos < maxSeq; pos++ {
		for i := 0; i < halfDim; i++ {
			th := float64(pos) / math.Pow(10000.0, float64(2*i)/float64(headDim))
			cosTbl[pos*halfDim+i] = float32(math.Cos(th))
			sinTbl[pos*halfDim+i] = float32(math.Sin(th))
		}
	}

	ropeN := batch * seqLen * heads * headDim
	x := hostRandF32(rng, ropeN, 1.0)
	gOut := hostRandF32(rng, ropeN, 0.5)
	wantFwd := make([]float32, ropeN)
	wantBwd := make([]float32, ropeN)
	for b := 0; b < batch; b++ {
		for s := 0; s < seqLen; s++ {
			pos := s + posOffset
			for h := 0; h < heads; h++ {
				base := ((b*seqLen+s)*heads + h) * headDim
				for i := 0; i < halfDim; i++ {
					c := cosTbl[pos*halfDim+i]
					sn := sinTbl[pos*halfDim+i]
					x0, x1 := x[base+i], x[base+i+halfDim]
					wantFwd[base+i] = x0*c - x1*sn
					wantFwd[base+i+halfDim] = x0*sn + x1*c
					g0, g1 := gOut[base+i], gOut[base+i+halfDim]
					wantBwd[base+i] = g0*c + g1*sn
					wantBwd[base+i+halfDim] = -g0*sn + g1*c
				}
			}
		}
	}

	dCos, _ := k.UploadF32(cosTbl)
	dSin, _ := k.UploadF32(sinTbl)
	dX, _ := k.UploadF32(x)
	dOut, _ := k.AllocF32(ropeN)
	dGOut, _ := k.UploadF32(gOut)
	dGIn, _ := k.AllocF32(ropeN)
	defer k.Free(dCos)
	defer k.Free(dSin)
	defer k.Free(dX)
	defer k.Free(dOut)
	defer k.Free(dGOut)
	defer k.Free(dGIn)

	if err := k.RoPEFwd(0, dX, dOut, dCos, dSin, batch, seqLen, heads, headDim, posOffset, false); err != nil {
		t.Fatalf("RoPEFwd: %v", err)
	}
	if err := k.RoPEBwd(0, dGOut, dGIn, dCos, dSin, batch, seqLen, heads, headDim, posOffset, false); err != nil {
		t.Fatalf("RoPEBwd: %v", err)
	}
	_ = k.Sync()

	gotFwd := make([]float32, ropeN)
	gotBwd := make([]float32, ropeN)
	_ = k.DownloadF32(gotFwd, dOut)
	_ = k.DownloadF32(gotBwd, dGIn)
	ropeFwdErr, _ := assertMaxAbsRel(t, "RoPEFwd", gotFwd, wantFwd, 1e-6, 1e-6)
	ropeBwdErr, _ := assertMaxAbsRel(t, "RoPEBwd", gotBwd, wantBwd, 1e-6, 1e-6)

	rows, ffn := 23, 128
	gateUp := hostRandF32(rng, rows*2*ffn, 1.5)
	swGOut := hostRandF32(rng, rows*ffn, 0.5)
	wantSwY := make([]float32, rows*ffn)
	wantSwDG := make([]float32, rows*2*ffn)
	for r := 0; r < rows; r++ {
		for c := 0; c < ffn; c++ {
			g := float64(gateUp[r*2*ffn+c])
			u := float64(gateUp[r*2*ffn+ffn+c])
			goVal := float64(swGOut[r*ffn+c])
			sig := 1.0 / (1.0 + math.Exp(-g))
			silu := g * sig
			wantSwY[r*ffn+c] = float32(silu * u)
			wantSwDG[r*2*ffn+c] = float32(goVal * u * sig * (1.0 + g*(1.0-sig)))
			wantSwDG[r*2*ffn+ffn+c] = float32(goVal * silu)
		}
	}

	dGU, _ := k.UploadF32(gateUp)
	dSwOut, _ := k.AllocF32(rows * ffn)
	dSwGO, _ := k.UploadF32(swGOut)
	dSwDGU, _ := k.AllocF32(rows * 2 * ffn)
	defer k.Free(dGU)
	defer k.Free(dSwOut)
	defer k.Free(dSwGO)
	defer k.Free(dSwDGU)

	if err := k.SwiGLUFwd(0, dGU, dGU+uint64(ffn*4), dSwOut, rows, ffn, 2*ffn, false); err != nil {
		t.Fatalf("SwiGLUFwd: %v", err)
	}
	if err := k.SwiGLUBwd(0, dSwGO, dGU, dGU+uint64(ffn*4), dSwDGU, dSwDGU+uint64(ffn*4), rows, ffn, 2*ffn, false); err != nil {
		t.Fatalf("SwiGLUBwd: %v", err)
	}
	_ = k.Sync()
	gotSwY := make([]float32, rows*ffn)
	gotSwDG := make([]float32, rows*2*ffn)
	_ = k.DownloadF32(gotSwY, dSwOut)
	_ = k.DownloadF32(gotSwDG, dSwDGU)
	swFwdErr, _ := assertMaxAbsRel(t, "SwiGLUFwd", gotSwY, wantSwY, 1e-6, 1e-6)
	swBwdErr, _ := assertMaxAbsRel(t, "SwiGLUBwd", gotSwDG, wantSwDG, 1e-6, 1e-6)

	geluN := rows * ffn
	geluX := hostRandF32(rng, geluN, 2.0)
	geluGO := hostRandF32(rng, geluN, 0.5)
	wantGeluY := make([]float32, geluN)
	wantGeluDX := make([]float32, geluN)
	for i := 0; i < geluN; i++ {
		xv := float64(geluX[i])
		inner := 0.7978845608 * (xv + 0.044715*xv*xv*xv)
		th := math.Tanh(inner)
		wantGeluY[i] = float32(0.5 * xv * (1.0 + th))
		sech2 := 1.0 - th*th
		dInner := 0.7978845608 * (1.0 + 3.0*0.044715*xv*xv)
		wantGeluDX[i] = float32(float64(geluGO[i]) * (0.5*(1.0+th) + 0.5*xv*sech2*dInner))
	}
	dGXIn, _ := k.UploadF32(geluX)
	dGY, _ := k.AllocF32(geluN)
	dGGO, _ := k.UploadF32(geluGO)
	dGGX, _ := k.AllocF32(geluN)
	defer k.Free(dGXIn)
	defer k.Free(dGY)
	defer k.Free(dGGO)
	defer k.Free(dGGX)

	if err := k.GELUFwd(0, dGXIn, dGY, geluN, false); err != nil {
		t.Fatalf("GELUFwd: %v", err)
	}
	if err := k.GELUBwd(0, dGGO, dGXIn, dGGX, geluN, false); err != nil {
		t.Fatalf("GELUBwd: %v", err)
	}
	_ = k.Sync()
	gotGeluY := make([]float32, geluN)
	gotGeluDX := make([]float32, geluN)
	_ = k.DownloadF32(gotGeluY, dGY)
	_ = k.DownloadF32(gotGeluDX, dGGX)
	geluFwdErr, _ := assertMaxAbsRel(t, "GELUFwd", gotGeluY, wantGeluY, 1e-6, 1e-6)
	geluBwdErr, _ := assertMaxAbsRel(t, "GELUBwd", gotGeluDX, wantGeluDX, 1e-6, 1e-6)

	t.Logf("RoPE fwd=%.2e bwd=%.2e | SwiGLU fwd=%.2e bwd=%.2e | GELU fwd=%.2e bwd=%.2e",
		ropeFwdErr, ropeBwdErr, swFwdErr, swBwdErr, geluFwdErr, geluBwdErr)
}

func hostFlashAttnRef(q, kvK, kvV, dOut []float32, bsz, seqLen, numQHeads, numKVHeads, headDim int, scale float32, causal bool) (out, dQ, dK, dV []float32) {
	out = make([]float32, bsz*seqLen*numQHeads*headDim)
	dQ = make([]float32, bsz*seqLen*numQHeads*headDim)
	dK = make([]float32, bsz*seqLen*numKVHeads*headDim)
	dV = make([]float32, bsz*seqLen*numKVHeads*headDim)
	group := numQHeads / numKVHeads

	for b := 0; b < bsz; b++ {
		for h := 0; h < numQHeads; h++ {
			kvh := h / group
			scores := make([]float64, seqLen*seqLen)
			probs := make([]float64, seqLen*seqLen)
			for i := 0; i < seqLen; i++ {
				maxS := -1e30
				qBase := ((b*seqLen+i)*numQHeads + h) * headDim
				kLimit := seqLen
				if causal {
					kLimit = i + 1
				}
				for j := 0; j < kLimit; j++ {
					kBase := ((b*seqLen+j)*numKVHeads + kvh) * headDim
					var dot float64
					for d := 0; d < headDim; d++ {
						dot += float64(q[qBase+d]) * float64(kvK[kBase+d])
					}
					s := dot * float64(scale)
					scores[i*seqLen+j] = s
					if s > maxS {
						maxS = s
					}
				}
				var sumE float64
				for j := 0; j < kLimit; j++ {
					e := math.Exp(scores[i*seqLen+j] - maxS)
					probs[i*seqLen+j] = e
					sumE += e
				}
				for j := 0; j < kLimit; j++ {
					probs[i*seqLen+j] /= sumE
				}
				for d := 0; d < headDim; d++ {
					var acc float64
					for j := 0; j < kLimit; j++ {
						vBase := ((b*seqLen+j)*numKVHeads + kvh) * headDim
						acc += probs[i*seqLen+j] * float64(kvV[vBase+d])
					}
					out[qBase+d] = float32(acc)
				}
			}
			for i := 0; i < seqLen; i++ {
				qBase := ((b*seqLen+i)*numQHeads + h) * headDim
				kLimit := seqLen
				if causal {
					kLimit = i + 1
				}
				var dRow float64
				for d := 0; d < headDim; d++ {
					dRow += float64(dOut[qBase+d]) * float64(out[qBase+d])
				}
				for j := 0; j < kLimit; j++ {
					p := probs[i*seqLen+j]
					kvBase := ((b*seqLen+j)*numKVHeads + kvh) * headDim
					var dp float64
					for d := 0; d < headDim; d++ {
						dp += float64(dOut[qBase+d]) * float64(kvV[kvBase+d])
						dV[kvBase+d] += float32(p * float64(dOut[qBase+d]))
					}
					ds := p * (dp - dRow) * float64(scale)
					for d := 0; d < headDim; d++ {
						dQ[qBase+d] += float32(ds * float64(kvK[kvBase+d]))
						dK[kvBase+d] += float32(ds * float64(q[qBase+d]))
					}
				}
			}
		}
	}
	return out, dQ, dK, dV
}

func TestFastTransformerFlashAttnParity(t *testing.T) {
	k := requireFastKernels(t)
	defer k.Close()

	rng := rand.New(rand.NewSource(105))
	cases := []struct {
		name       string
		b, t       int
		qh, kvh, d int
		causal     bool
		bf16       bool
	}{
		{"Bidir_MHA_F32", 2, 45, 4, 4, 64, false, false},
		{"Causal_GQA_F32", 2, 53, 8, 2, 64, true, false},
		{"Causal_GQA_D128_F32", 1, 37, 4, 2, 128, true, false},
		{"Causal_GQA_BF16", 2, 41, 8, 2, 64, true, true},
	}

	for _, tc := range cases {
		scale := float32(1.0 / math.Sqrt(float64(tc.d)))
		qN := tc.b * tc.t * tc.qh * tc.d
		kvN := tc.b * tc.t * tc.kvh * tc.d
		lseN := tc.b * tc.qh * tc.t

		qHost := hostRandF32(rng, qN, 0.8)
		kHost := hostRandF32(rng, kvN, 0.8)
		vHost := hostRandF32(rng, kvN, 0.8)
		dOutHost := hostRandF32(rng, qN, 0.5)

		qRef, kRef, vRef, dOutRef := qHost, kHost, vHost, dOutHost
		if tc.bf16 {
			qRef = hostRoundBF16(qHost)
			kRef = hostRoundBF16(kHost)
			vRef = hostRoundBF16(vHost)
			dOutRef = hostRoundBF16(dOutHost)
		}
		wantOut, wantDQ, wantDK, wantDV := hostFlashAttnRef(qRef, kRef, vRef, dOutRef, tc.b, tc.t, tc.qh, tc.kvh, tc.d, scale, tc.causal)

		var dQ, dK, dV, dOut, dOutGrad uint64
		if tc.bf16 {
			dQ = uploadAsBF16(t, k, qHost)
			dK = uploadAsBF16(t, k, kHost)
			dV = uploadAsBF16(t, k, vHost)
			dOut, _ = k.AllocBF16(qN)
			dOutGrad = uploadAsBF16(t, k, dOutHost)
		} else {
			dQ, _ = k.UploadF32(qHost)
			dK, _ = k.UploadF32(kHost)
			dV, _ = k.UploadF32(vHost)
			dOut, _ = k.AllocF32(qN)
			dOutGrad, _ = k.UploadF32(dOutHost)
		}
		dLSE, _ := k.AllocF32(lseN)
		dRow, _ := k.AllocF32(lseN)
		dDQ, _ := k.AllocF32(qN)
		dDK, _ := k.AllocF32(kvN)
		dDV, _ := k.AllocF32(kvN)

		if err := k.FlashAttnFwd(0, dQ, dK, dV, dOut, dLSE, 0, tc.b, tc.t, tc.qh, tc.kvh, tc.d, scale, tc.causal, tc.bf16); err != nil {
			t.Fatalf("%s FlashAttnFwd: %v", tc.name, err)
		}
		if err := k.FlashAttnBwd(0, dQ, dK, dV, dOut, dOutGrad, dLSE, dRow, dDQ, dDK, dDV, 0, tc.b, tc.t, tc.qh, tc.kvh, tc.d, scale, tc.causal, tc.bf16); err != nil {
			t.Fatalf("%s FlashAttnBwd: %v", tc.name, err)
		}
		_ = k.Sync()

		var gotOut []float32
		if tc.bf16 {
			gotOut = downloadFromBF16(t, k, dOut, qN)
		} else {
			gotOut = make([]float32, qN)
			_ = k.DownloadF32(gotOut, dOut)
		}
		gotDQ := make([]float32, qN)
		gotDK := make([]float32, kvN)
		gotDV := make([]float32, kvN)
		_ = k.DownloadF32(gotDQ, dDQ)
		_ = k.DownloadF32(gotDK, dDK)
		_ = k.DownloadF32(gotDV, dDV)

		tolAbs, tolRel := 2e-5, 2e-4
		if tc.bf16 {
			tolAbs, tolRel = 1e-2, 2e-2
		}
		eOut, _ := assertMaxAbsRel(t, tc.name+"_Out", gotOut, wantOut, tolAbs, tolRel)
		eDQ, _ := assertMaxAbsRel(t, tc.name+"_dQ", gotDQ, wantDQ, tolAbs, tolRel)
		eDK, _ := assertMaxAbsRel(t, tc.name+"_dK", gotDK, wantDK, tolAbs, tolRel)
		eDV, _ := assertMaxAbsRel(t, tc.name+"_dV", gotDV, wantDV, tolAbs, tolRel)
		t.Logf("%s maxAbs: out=%.2e dQ=%.2e dK=%.2e dV=%.2e", tc.name, eOut, eDQ, eDK, eDV)

		k.Free(dQ)
		k.Free(dK)
		k.Free(dV)
		k.Free(dOut)
		k.Free(dOutGrad)
		k.Free(dLSE)
		k.Free(dRow)
		k.Free(dDQ)
		k.Free(dDK)
		k.Free(dDV)
	}
}

func TestFastTransformerChunkedCrossEntropyParity(t *testing.T) {
	k := requireFastKernels(t)
	defer k.Close()

	rng := rand.New(rand.NewSource(106))
	nRows, vocab, chunkSize := 19, 100, 17
	logits := hostRandF32(rng, nRows*vocab, 3.0)
	targets := make([]int32, nRows)
	validCnt := 0
	for r := 0; r < nRows; r++ {
		if r%6 == 0 {
			targets[r] = -1
		} else {
			targets[r] = int32(rng.Intn(vocab))
			validCnt++
		}
	}

	wantLoss := 0.0
	wantGrad := make([]float32, nRows*vocab)
	invValid := 1.0 / float64(validCnt)
	for r := 0; r < nRows; r++ {
		if targets[r] < 0 {
			continue
		}
		maxZ := -1e30
		for c := 0; c < vocab; c++ {
			if float64(logits[r*vocab+c]) > maxZ {
				maxZ = float64(logits[r*vocab+c])
			}
		}
		sumE := 0.0
		for c := 0; c < vocab; c++ {
			sumE += math.Exp(float64(logits[r*vocab+c]) - maxZ)
		}
		wantLoss += -(float64(logits[r*vocab+int(targets[r])]) - maxZ - math.Log(sumE)) * invValid
		for c := 0; c < vocab; c++ {
			p := math.Exp(float64(logits[r*vocab+c])-maxZ) / sumE
			tgt := 0.0
			if c == int(targets[r]) {
				tgt = 1.0
			}
			wantGrad[r*vocab+c] = float32((p - tgt) * invValid)
		}
	}

	dTgt, _ := k.UploadI32(targets)
	dRowMax, _ := k.AllocF32(nRows)
	dRowSum, _ := k.AllocF32(nRows)
	dTgtLogit, _ := k.AllocF32(nRows)
	dValidCnt, _ := k.AllocI32(1)
	dLoss, _ := k.AllocF32(1)
	dChunk, _ := k.AllocF32(nRows * chunkSize)
	defer k.Free(dTgt)
	defer k.Free(dRowMax)
	defer k.Free(dRowSum)
	defer k.Free(dTgtLogit)
	defer k.Free(dValidCnt)
	defer k.Free(dLoss)
	defer k.Free(dChunk)

	_ = k.ZeroF32(0, dValidCnt, 1)
	_ = k.ZeroF32(0, dLoss, 1)

	extractChunk := func(vStart, vc int) []float32 {
		buf := make([]float32, nRows*vc)
		for r := 0; r < nRows; r++ {
			copy(buf[r*vc:(r+1)*vc], logits[r*vocab+vStart:r*vocab+vStart+vc])
		}
		return buf
	}

	for vStart := 0; vStart < vocab; vStart += chunkSize {
		vc := vocab - vStart
		if vc > chunkSize {
			vc = chunkSize
		}
		_ = k.CopyF32(dChunk, extractChunk(vStart, vc))
		if err := k.CEChunkStats(0, dChunk, dTgt, dRowMax, dRowSum, dTgtLogit, dValidCnt, nRows, vStart, vc, vocab, vStart == 0, false); err != nil {
			t.Fatalf("CEChunkStats: %v", err)
		}
	}

	gotGrad := make([]float32, nRows*vocab)
	for vStart := 0; vStart < vocab; vStart += chunkSize {
		vc := vocab - vStart
		if vc > chunkSize {
			vc = chunkSize
		}
		_ = k.CopyF32(dChunk, extractChunk(vStart, vc))
		if err := k.CEChunkGrad(0, dChunk, dTgt, dRowMax, dRowSum, dTgtLogit, dValidCnt, dLoss, nRows, vStart, vc, vocab, vStart == 0, false); err != nil {
			t.Fatalf("CEChunkGrad: %v", err)
		}
		_ = k.Sync()
		chunkOut := make([]float32, nRows*vc)
		_ = k.DownloadF32(chunkOut, dChunk)
		for r := 0; r < nRows; r++ {
			copy(gotGrad[r*vocab+vStart:r*vocab+vStart+vc], chunkOut[r*vc:(r+1)*vc])
		}
	}

	lossHost := make([]float32, 1)
	_ = k.DownloadF32(lossHost, dLoss)
	lossErr := math.Abs(float64(lossHost[0]) - wantLoss)
	if lossErr > 1e-5 {
		t.Fatalf("ChunkedCE loss mismatch: got=%.6f want=%.6f (err=%.2e)", lossHost[0], wantLoss, lossErr)
	}
	gradErr, _ := assertMaxAbsRel(t, "ChunkedCE_Grad", gotGrad, wantGrad, 1e-5, 1e-5)
	t.Logf("ChunkedCE lossErr=%.2e gradMaxAbs=%.2e", lossErr, gradErr)
}

func TestFastTransformerAdamWSlabParity(t *testing.T) {
	k := requireFastKernels(t)
	defer k.Close()

	rng := rand.New(rand.NewSource(107))
	n, decayCut := 512, 384
	lr, b1, b2, eps, wd := float32(1e-3), float32(0.9), float32(0.999), float32(1e-8), float32(0.01)

	pHost := hostRandF32(rng, n, 0.5)
	mHost := make([]float32, n)
	vHost := make([]float32, n)
	gHost := hostRandF32(rng, n, 0.2)

	dP, _ := k.UploadF32(pHost)
	dM, _ := k.AllocF32(n)
	dV, _ := k.AllocF32(n)
	dG, _ := k.UploadF32(gHost)
	dBF16, _ := k.AllocBF16(n)
	dStep, _ := k.AllocI32(1)
	dInvCorr, _ := k.AllocF32(2)
	defer k.Free(dP)
	defer k.Free(dM)
	defer k.Free(dV)
	defer k.Free(dG)
	defer k.Free(dBF16)
	defer k.Free(dStep)
	defer k.Free(dInvCorr)

	_ = k.ZeroF32(0, dM, n)
	_ = k.ZeroF32(0, dV, n)
	_ = k.ZeroF32(0, dStep, 1)

	for step := 1; step <= 3; step++ {
		if err := k.IncAdamStep(0, dStep, dInvCorr, b1, b2); err != nil {
			t.Fatalf("IncAdamStep: %v", err)
		}
		if err := k.AdamWSlabStep(0, dP, dM, dV, dG, dBF16, n, decayCut, lr, b1, b2, eps, wd, dInvCorr, 1, 1, 1, 0, 0); err != nil {
			t.Fatalf("AdamWSlabStep: %v", err)
		}
		invC1 := 1.0 / (1.0 - math.Pow(float64(b1), float64(step)))
		invC2 := 1.0 / (1.0 - math.Pow(float64(b2), float64(step)))
		for i := 0; i < n; i++ {
			p := float64(pHost[i])
			if i < decayCut {
				p -= float64(lr) * float64(wd) * p
			}
			g := float64(gHost[i])
			m := float64(b1)*float64(mHost[i]) + (1.0-float64(b1))*g
			v := float64(b2)*float64(vHost[i]) + (1.0-float64(b2))*g*g
			mHost[i] = float32(m)
			vHost[i] = float32(v)
			mHat := m * invC1
			vHat := v * invC2
			pHost[i] = float32(p - float64(lr)*(mHat/(math.Sqrt(vHat)+float64(eps))))
		}
	}
	_ = k.Sync()

	gotP := make([]float32, n)
	_ = k.DownloadF32(gotP, dP)
	gotBF16 := downloadFromBF16(t, k, dBF16, n)
	wantBF16 := hostRoundBF16(pHost)

	pErr, _ := assertMaxAbsRel(t, "AdamW_Master", gotP, pHost, 1e-6, 1e-6)
	bfErr, _ := assertMaxAbsRel(t, "AdamW_BF16Sync", gotBF16, wantBF16, 1e-6, 1e-6)
	t.Logf("AdamW 3-step maxAbs: master=%.2e bf16Sync=%.2e", pErr, bfErr)
}

func TestFastTransformerFiniteDifferenceGradCheck(t *testing.T) {
	configs := []struct {
		name string
		cfg  FastTransformerConfig
	}{
		{
			name: "Encoder_LayerNorm_GELU",
			cfg: FastTransformerConfig{
				VocabSize: 32, MaxSeqLen: 8, MaxBatchSize: 2, ModelDim: 16, FFNDim: 32,
				NumLayers: 1, NumQHeads: 2, NumKVHeads: 2,
				Causal: false, UseRMSNorm: false, UseSwiGLU: false, UseBF16: false,
				ActivationCheckpointing: true, VocabChunkSize: 11,
			},
		},
		{
			name: "Decoder_RMSNorm_SwiGLU_GQA",
			cfg: FastTransformerConfig{
				VocabSize: 32, MaxSeqLen: 8, MaxBatchSize: 2, ModelDim: 16, FFNDim: 32,
				NumLayers: 2, NumQHeads: 4, NumKVHeads: 2,
				Causal: true, UseRMSNorm: true, UseSwiGLU: true, UseBF16: false,
				ActivationCheckpointing: true, TieEmbeddings: true, VocabChunkSize: 13,
			},
		},
	}

	for _, tc := range configs {
		t.Run(tc.name, func(t *testing.T) {
			eng := requireFastEngine(t, tc.cfg)
			defer eng.Close()
			eng.pedanticF32 = true

			// Scale up weights slightly so all layer gradients are well above FP32 loss ULP noise.
			initP, err := eng.ReadMasterParams()
			if err != nil {
				t.Fatalf("ReadMasterParams: %v", err)
			}
			for i := range initP {
				initP[i] *= 5.0
			}
			if err := eng.WriteMasterParams(initP); err != nil {
				t.Fatalf("WriteMasterParams: %v", err)
			}

			B, T := 2, 6
			tokens := []int32{1, 5, 12, 3, 9, 2, 7, 15, 4, 8, 11, 6}
			targets := []int32{5, 12, 3, 9, 2, -1, 15, 4, 8, 11, 6, 1}

			_, err = eng.ComputeGradients(tokens, targets, B, T)
			if err != nil {
				t.Fatalf("ComputeGradients: %v", err)
			}
			grads, err := eng.ReadGradSlab()
			if err != nil {
				t.Fatalf("ReadGradSlab: %v", err)
			}
			baseParams, err := eng.ReadMasterParams()
			if err != nil {
				t.Fatalf("ReadMasterParams: %v", err)
			}

			probeNames := []string{"tok_embed", "layer.0.wq", "layer.0.wk", "layer.0.wv", "layer.0.wo", "layer.0.wdown", "layer.0.norm1_w", "layer.0.norm2_w", "final_norm_w"}
			if tc.cfg.UseSwiGLU {
				probeNames = append(probeNames, "layer.0.wgate_up")
			} else {
				probeNames = append(probeNames, "layer.0.w1", "lm_head")
			}

			eps := float32(2e-3)
			maxRel := 0.0
			for _, pname := range probeNames {
				off, sz, ok := eng.ParamOffset(pname)
				if !ok || sz == 0 {
					t.Fatalf("missing param %q", pname)
				}
				idx := off + sz/3
				if pname == "tok_embed" {
					idx = off + int(tokens[1])*tc.cfg.ModelDim + 3
				}
				orig := baseParams[idx]

				baseParams[idx] = orig + eps
				_ = eng.WriteMasterParams(baseParams)
				lPlus, err := eng.ComputeGradients(tokens, targets, B, T)
				if err != nil {
					t.Fatalf("lPlus: %v", err)
				}

				baseParams[idx] = orig - eps
				_ = eng.WriteMasterParams(baseParams)
				lMinus, err := eng.ComputeGradients(tokens, targets, B, T)
				if err != nil {
					t.Fatalf("lMinus: %v", err)
				}

				baseParams[idx] = orig
				fd := float64(lPlus-lMinus) / float64(2*eps)
				analytic := float64(grads[idx])
				absErr := math.Abs(fd - analytic)
				rel := absErr / math.Max(math.Max(math.Abs(fd), math.Abs(analytic)), 1e-4)
				if rel > maxRel {
					maxRel = rel
				}
				if rel > 0.02 && absErr > 5e-4 {
					t.Fatalf("%s[%d] FD mismatch: analytic=%.6f fd=%.6f abs=%.2e rel=%.2e", pname, idx-off, analytic, fd, absErr, rel)
				}
				t.Logf("%s: analytic=%.6f fd=%.6f rel=%.2e", pname, analytic, fd, rel)
			}
			t.Logf("%s max FD relative error=%.2e", tc.name, maxRel)
		})
	}
}

func TestFastTransformerConvergenceAndPrefetch(t *testing.T) {
	configs := []struct {
		name string
		cfg  FastTransformerConfig
	}{
		{
			name: "BidirectionalEncoder_BF16_Graph_Ckpt",
			cfg: FastTransformerConfig{
				VocabSize: 64, MaxSeqLen: 32, MaxBatchSize: 4, ModelDim: 64, FFNDim: 128,
				NumLayers: 2, NumQHeads: 4, NumKVHeads: 4,
				Causal: false, UseRMSNorm: false, UseSwiGLU: false, UseBF16: true,
				ActivationCheckpointing: true, UseCUDAGraph: true, LearningRate: 5e-3,
			},
		},
		{
			name: "CausalGQASwiGLU_BF16_Graph_NoCkpt",
			cfg: FastTransformerConfig{
				VocabSize: 64, MaxSeqLen: 32, MaxBatchSize: 4, ModelDim: 64, FFNDim: 128,
				NumLayers: 2, NumQHeads: 4, NumKVHeads: 2,
				Causal: true, UseRMSNorm: true, UseSwiGLU: true, UseBF16: true,
				ActivationCheckpointing: false, UseCUDAGraph: true, TieEmbeddings: true, LearningRate: 5e-3,
			},
		},
	}

	for _, tc := range configs {
		t.Run(tc.name, func(t *testing.T) {
			eng := requireFastEngine(t, tc.cfg)
			defer eng.Close()

			B, T := 4, 32
			tokens := make([]int32, B*T)
			targets := make([]int32, B*T)
			for b := 0; b < B; b++ {
				for s := 0; s < T; s++ {
					tok := int32((b*7 + s) % 48)
					tokens[b*T+s] = tok
					targets[b*T+s] = (tok + 1) % 48
				}
			}

			var firstLoss, prevLoss, lastLoss float32
			for step := 1; step <= 25; step++ {
				if step%2 == 1 {
					if err := eng.PrefetchBatch(tokens, targets, B, T); err != nil {
						t.Fatalf("PrefetchBatch step %d: %v", step, err)
					}
					res, err := eng.TrainStep(nil, nil, B, T)
					if err != nil {
						t.Fatalf("TrainStep(prefetched) %d: %v", step, err)
					}
					if step == 1 {
						firstLoss = res.Loss
					}
					if step >= 2 && !res.GraphReplay {
						t.Fatalf("expected GraphReplay=true on step %d", step)
					}
					lastLoss = res.Loss
				} else {
					res, err := eng.TrainStep(tokens, targets, B, T)
					if err != nil {
						t.Fatalf("TrainStep %d: %v", step, err)
					}
					if !res.GraphReplay {
						t.Fatalf("expected GraphReplay=true on step %d", step)
					}
					lastLoss = res.Loss
				}
				if step > 1 && lastLoss > prevLoss+0.05 {
					t.Fatalf("loss spiked on step %d: prev=%.4f cur=%.4f", step, prevLoss, lastLoss)
				}
				prevLoss = lastLoss
			}
			if lastLoss >= firstLoss*0.5 {
				t.Fatalf("expected significant convergence: firstLoss=%.4f lastLoss=%.4f", firstLoss, lastLoss)
			}
			t.Logf("%s converged: step1=%.4f -> step25=%.4f", tc.name, firstLoss, lastLoss)
		})
	}
}

func TestFastTransformerEngineRTX5070TiBenchmark(t *testing.T) {
	benchmarks := []struct {
		name string
		cfg  FastTransformerConfig
		b, t int
		warm int
		runs int
	}{
		{
			name: "K4_Comparison_B1_T256_D128_FFN256_L2_H4_BF16_Graph",
			cfg: FastTransformerConfig{
				VocabSize: 30522, MaxSeqLen: 256, MaxBatchSize: 1, ModelDim: 128, FFNDim: 256,
				NumLayers: 2, NumQHeads: 4, NumKVHeads: 4,
				Causal: false, UseRMSNorm: false, UseSwiGLU: false, UseBF16: true,
				ActivationCheckpointing: false, UseCUDAGraph: true, VocabChunkSize: 2048,
			},
			b: 1, t: 256, warm: 5, runs: 30,
		},
		{
			name: "Embedder_B16_T256_D384_FFN1536_L6_H6_BF16_Graph",
			cfg: FastTransformerConfig{
				VocabSize: 30522, MaxSeqLen: 256, MaxBatchSize: 16, ModelDim: 384, FFNDim: 1536,
				NumLayers: 6, NumQHeads: 6, NumKVHeads: 6,
				Causal: false, UseRMSNorm: false, UseSwiGLU: false, UseBF16: true,
				ActivationCheckpointing: false, UseCUDAGraph: true, VocabChunkSize: 2048,
			},
			b: 16, t: 256, warm: 5, runs: 20,
		},
		{
			name: "CodingLM_B4_T512_D512_FFN1536_L6_Q8_KV2_Causal_BF16_Graph",
			cfg: FastTransformerConfig{
				VocabSize: 32000, MaxSeqLen: 512, MaxBatchSize: 4, ModelDim: 512, FFNDim: 1536,
				NumLayers: 6, NumQHeads: 8, NumKVHeads: 2,
				Causal: true, UseRMSNorm: true, UseSwiGLU: true, UseBF16: true,
				ActivationCheckpointing: false, UseCUDAGraph: true, TieEmbeddings: true, VocabChunkSize: 2048,
			},
			b: 4, t: 512, warm: 5, runs: 20,
		},
	}

	for _, bm := range benchmarks {
		t.Run(bm.name, func(t *testing.T) {
			eng := requireFastEngine(t, bm.cfg)
			defer eng.Close()

			wb, gb, cb, sb := eng.SlabBytes()
			n := bm.b * bm.t
			tokens := make([]int32, n)
			targets := make([]int32, n)
			for i := 0; i < n; i++ {
				tokens[i] = int32((i * 13) % bm.cfg.VocabSize)
				targets[i] = int32((i*13 + 1) % bm.cfg.VocabSize)
			}

			for i := 0; i < bm.warm; i++ {
				if _, err := eng.TrainStep(tokens, targets, bm.b, bm.t); err != nil {
					t.Fatalf("warmup step %d: %v", i, err)
				}
			}

			start := time.Now()
			var lastLoss float32
			for i := 0; i < bm.runs; i++ {
				res, err := eng.TrainStep(tokens, targets, bm.b, bm.t)
				if err != nil {
					t.Fatalf("timed step %d: %v", i, err)
				}
				lastLoss = res.Loss
			}
			elapsed := time.Since(start)
			msPerStep := float64(elapsed.Nanoseconds()) / float64(bm.runs) / 1e6
			tokPerSec := float64(n*bm.runs) / elapsed.Seconds()

			t.Logf("%s: %.3f ms/step | %.0f tok/s | params=%d | slabs(W=%.1fMB G=%.1fMB C=%.1fMB S=%.1fMB) | loss=%.4f",
				bm.name, msPerStep, tokPerSec, eng.TotalParams(),
				float64(wb)/(1<<20), float64(gb)/(1<<20), float64(cb)/(1<<20), float64(sb)/(1<<20), lastLoss)
		})
	}
}

func hostFlashAttnWindowRef(q, kvK, kvV, dOut []float32, bsz, seqLen, numQHeads, numKVHeads, headDim int, scale float32, causal bool, windowSize int) (out, dQ, dK, dV []float32) {
	out = make([]float32, bsz*seqLen*numQHeads*headDim)
	dQ = make([]float32, bsz*seqLen*numQHeads*headDim)
	dK = make([]float32, bsz*seqLen*numKVHeads*headDim)
	dV = make([]float32, bsz*seqLen*numKVHeads*headDim)
	group := numQHeads / numKVHeads

	kBounds := func(i int) (int, int) {
		if causal {
			start := 0
			if windowSize > 0 && i-windowSize+1 > 0 {
				start = i - windowSize + 1
			}
			return start, i + 1
		}
		if windowSize > 0 {
			half := windowSize / 2
			start := i - half
			if start < 0 {
				start = 0
			}
			end := i + half + 1
			if end > seqLen {
				end = seqLen
			}
			return start, end
		}
		return 0, seqLen
	}

	for b := 0; b < bsz; b++ {
		for h := 0; h < numQHeads; h++ {
			kvh := h / group
			scores := make([]float64, seqLen*seqLen)
			probs := make([]float64, seqLen*seqLen)
			for i := 0; i < seqLen; i++ {
				maxS := -1e30
				qBase := ((b*seqLen+i)*numQHeads + h) * headDim
				kStart, kEnd := kBounds(i)
				for j := kStart; j < kEnd; j++ {
					kBase := ((b*seqLen+j)*numKVHeads + kvh) * headDim
					var dot float64
					for d := 0; d < headDim; d++ {
						dot += float64(q[qBase+d]) * float64(kvK[kBase+d])
					}
					s := dot * float64(scale)
					scores[i*seqLen+j] = s
					if s > maxS {
						maxS = s
					}
				}
				var sumE float64
				for j := kStart; j < kEnd; j++ {
					e := math.Exp(scores[i*seqLen+j] - maxS)
					probs[i*seqLen+j] = e
					sumE += e
				}
				for j := kStart; j < kEnd; j++ {
					probs[i*seqLen+j] /= sumE
				}
				for d := 0; d < headDim; d++ {
					var acc float64
					for j := kStart; j < kEnd; j++ {
						vBase := ((b*seqLen+j)*numKVHeads + kvh) * headDim
						acc += probs[i*seqLen+j] * float64(kvV[vBase+d])
					}
					out[qBase+d] = float32(acc)
				}
			}
			for i := 0; i < seqLen; i++ {
				qBase := ((b*seqLen+i)*numQHeads + h) * headDim
				kStart, kEnd := kBounds(i)
				var dRow float64
				for d := 0; d < headDim; d++ {
					dRow += float64(dOut[qBase+d]) * float64(out[qBase+d])
				}
				for j := kStart; j < kEnd; j++ {
					p := probs[i*seqLen+j]
					kvBase := ((b*seqLen+j)*numKVHeads + kvh) * headDim
					var dp float64
					for d := 0; d < headDim; d++ {
						dp += float64(dOut[qBase+d]) * float64(kvV[kvBase+d])
						dV[kvBase+d] += float32(p * float64(dOut[qBase+d]))
					}
					ds := p * (dp - dRow) * float64(scale)
					for d := 0; d < headDim; d++ {
						dQ[qBase+d] += float32(ds * float64(kvK[kvBase+d]))
						dK[kvBase+d] += float32(ds * float64(q[qBase+d]))
					}
				}
			}
		}
	}
	return out, dQ, dK, dV
}

func TestFastTransformerFlashAttnWindowParity(t *testing.T) {
	k := requireFastKernels(t)
	defer k.Close()

	rng := rand.New(rand.NewSource(205))
	cases := []struct {
		name       string
		b, t       int
		qh, kvh, d int
		causal     bool
		window     int
		bf16       bool
	}{
		{"Causal_SWA7_GQA_F32", 2, 45, 8, 2, 64, true, 7, false},
		{"Causal_SWA1_GQA_F32", 1, 23, 4, 2, 64, true, 1, false},
		{"Bidir_SWA6_MHA_F32", 2, 41, 4, 4, 64, false, 6, false},
		{"Bidir_SWA7_GQA_F32", 2, 39, 6, 2, 64, false, 7, false},
		{"Causal_SWA9_GQA_BF16", 2, 43, 8, 2, 64, true, 9, true},
		{"Bidir_SWA8_GQA_BF16", 2, 37, 4, 2, 64, false, 8, true},
	}

	for _, tc := range cases {
		scale := float32(1.0 / math.Sqrt(float64(tc.d)))
		qN := tc.b * tc.t * tc.qh * tc.d
		kvN := tc.b * tc.t * tc.kvh * tc.d
		lseN := tc.b * tc.qh * tc.t

		qHost := hostRandF32(rng, qN, 0.8)
		kHost := hostRandF32(rng, kvN, 0.8)
		vHost := hostRandF32(rng, kvN, 0.8)
		dOutHost := hostRandF32(rng, qN, 0.5)

		qRef, kRef, vRef, dOutRef := qHost, kHost, vHost, dOutHost
		if tc.bf16 {
			qRef = hostRoundBF16(qHost)
			kRef = hostRoundBF16(kHost)
			vRef = hostRoundBF16(vHost)
			dOutRef = hostRoundBF16(dOutHost)
		}
		wantOut, wantDQ, wantDK, wantDV := hostFlashAttnWindowRef(qRef, kRef, vRef, dOutRef, tc.b, tc.t, tc.qh, tc.kvh, tc.d, scale, tc.causal, tc.window)

		var dQ, dK, dV, dOut, dOutGrad uint64
		if tc.bf16 {
			dQ = uploadAsBF16(t, k, qHost)
			dK = uploadAsBF16(t, k, kHost)
			dV = uploadAsBF16(t, k, vHost)
			dOut, _ = k.AllocBF16(qN)
			dOutGrad = uploadAsBF16(t, k, dOutHost)
		} else {
			dQ, _ = k.UploadF32(qHost)
			dK, _ = k.UploadF32(kHost)
			dV, _ = k.UploadF32(vHost)
			dOut, _ = k.AllocF32(qN)
			dOutGrad, _ = k.UploadF32(dOutHost)
		}
		dLSE, _ := k.AllocF32(lseN)
		dRow, _ := k.AllocF32(lseN)
		dDQ, _ := k.AllocF32(qN)
		dDK, _ := k.AllocF32(kvN)
		dDV, _ := k.AllocF32(kvN)

		if err := k.FlashAttnFwdWindow(0, dQ, dK, dV, dOut, dLSE, 0, tc.b, tc.t, tc.qh, tc.kvh, tc.d, scale, tc.causal, tc.window, tc.bf16); err != nil {
			t.Fatalf("%s FlashAttnFwdWindow: %v", tc.name, err)
		}
		if err := k.FlashAttnBwdWindow(0, dQ, dK, dV, dOut, dOutGrad, dLSE, dRow, dDQ, dDK, dDV, 0, tc.b, tc.t, tc.qh, tc.kvh, tc.d, scale, tc.causal, tc.window, tc.bf16); err != nil {
			t.Fatalf("%s FlashAttnBwdWindow: %v", tc.name, err)
		}
		_ = k.Sync()

		var gotOut []float32
		if tc.bf16 {
			gotOut = downloadFromBF16(t, k, dOut, qN)
		} else {
			gotOut = make([]float32, qN)
			_ = k.DownloadF32(gotOut, dOut)
		}
		gotDQ := make([]float32, qN)
		gotDK := make([]float32, kvN)
		gotDV := make([]float32, kvN)
		_ = k.DownloadF32(gotDQ, dDQ)
		_ = k.DownloadF32(gotDK, dDK)
		_ = k.DownloadF32(gotDV, dDV)

		tolAbs, tolRel := 2e-5, 2e-4
		if tc.bf16 {
			tolAbs, tolRel = 1e-2, 2e-2
		}
		eOut, _ := assertMaxAbsRel(t, tc.name+"_Out", gotOut, wantOut, tolAbs, tolRel)
		eDQ, _ := assertMaxAbsRel(t, tc.name+"_dQ", gotDQ, wantDQ, tolAbs, tolRel)
		eDK, _ := assertMaxAbsRel(t, tc.name+"_dK", gotDK, wantDK, tolAbs, tolRel)
		eDV, _ := assertMaxAbsRel(t, tc.name+"_dV", gotDV, wantDV, tolAbs, tolRel)
		t.Logf("%s maxAbs: out=%.2e dQ=%.2e dK=%.2e dV=%.2e", tc.name, eOut, eDQ, eDK, eDV)

		k.Free(dQ)
		k.Free(dK)
		k.Free(dV)
		k.Free(dOut)
		k.Free(dOutGrad)
		k.Free(dLSE)
		k.Free(dRow)
		k.Free(dDQ)
		k.Free(dDK)
		k.Free(dDV)
	}
}

func TestFastTransformerLogicalScheduleAndWindow(t *testing.T) {
	linearCfg := FastTransformerConfig{NumLayers: 4, LoopPasses: 1}
	if got := linearCfg.LogicalLayerSchedule(); !reflect.DeepEqual(got, []int{0, 1, 2, 3}) {
		t.Fatalf("linear schedule=%v want [0 1 2 3]", got)
	}
	if linearCfg.LogicalLayers() != 4 {
		t.Fatalf("linear LogicalLayers=%d want 4", linearCfg.LogicalLayers())
	}

	loopCfg := FastTransformerConfig{
		NumLayers: 6, LoopStart: 1, LoopEnd: 4, LoopPasses: 3,
		SlidingWindowSize: 8, GlobalLayerStride: 3,
	}
	wantSched := []int{0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 4, 5}
	if got := loopCfg.LogicalLayerSchedule(); !reflect.DeepEqual(got, wantSched) {
		t.Fatalf("loop schedule=%v want %v", got, wantSched)
	}
	if loopCfg.LogicalLayers() != len(wantSched) {
		t.Fatalf("loop LogicalLayers=%d want %d", loopCfg.LogicalLayers(), len(wantSched))
	}
	wantWin := []int{8, 8, 0, 8, 8, 0, 8, 8, 0, 8, 8, 0}
	for l, want := range wantWin {
		if got := loopCfg.WindowForLayer(l); got != want {
			t.Fatalf("WindowForLayer(%d)=%d want %d", l, got, want)
		}
	}
}

func TestFastTransformerLoopedAndSWAGradCheck(t *testing.T) {
	configs := []struct {
		name       string
		cfg        FastTransformerConfig
		probeNames []string
	}{
		{
			name: "Looped3_Causal_SWA_RMSNorm_SwiGLU_GQA_Ckpt",
			cfg: FastTransformerConfig{
				VocabSize: 32, MaxSeqLen: 8, MaxBatchSize: 2, ModelDim: 16, FFNDim: 32,
				NumLayers: 4, LoopStart: 1, LoopEnd: 3, LoopPasses: 3,
				SlidingWindowSize: 3, GlobalLayerStride: 2,
				NumQHeads: 4, NumKVHeads: 2,
				Causal: true, UseRMSNorm: true, UseSwiGLU: true, UseBF16: false,
				ActivationCheckpointing: true, TieEmbeddings: true, VocabChunkSize: 13,
			},
			probeNames: []string{
				"tok_embed",
				"layer.0.wq", "layer.0.wo",
				"layer.1.wq", "layer.1.wk", "layer.1.wv", "layer.1.wo", "layer.1.wgate_up", "layer.1.wdown", "layer.1.norm1_w", "layer.1.norm2_w",
				"layer.2.wq", "layer.2.wgate_up", "layer.2.norm1_w",
				"layer.3.wo", "layer.3.wdown",
				"final_norm_w",
			},
		},
		{
			name: "Looped3_Bidir_SWA_LayerNorm_GELU_NoCkpt",
			cfg: FastTransformerConfig{
				VocabSize: 32, MaxSeqLen: 8, MaxBatchSize: 2, ModelDim: 16, FFNDim: 32,
				NumLayers: 3, LoopStart: 0, LoopEnd: 2, LoopPasses: 3,
				SlidingWindowSize: 2, GlobalLayerStride: 3,
				NumQHeads: 2, NumKVHeads: 2,
				Causal: false, UseRMSNorm: false, UseSwiGLU: false, UseBF16: false,
				ActivationCheckpointing: false, TieEmbeddings: false, VocabChunkSize: 11,
			},
			probeNames: []string{
				"tok_embed", "lm_head",
				"layer.0.wq", "layer.0.wk", "layer.0.wv", "layer.0.wo", "layer.0.w1", "layer.0.wdown", "layer.0.norm1_w", "layer.0.norm1_b", "layer.0.norm2_w", "layer.0.norm2_b",
				"layer.1.wq", "layer.1.w1", "layer.1.norm2_b",
				"layer.2.wo", "layer.2.wdown",
				"final_norm_w", "final_norm_b",
			},
		},
	}

	for _, tc := range configs {
		t.Run(tc.name, func(t *testing.T) {
			eng := requireFastEngine(t, tc.cfg)
			defer eng.Close()
			eng.pedanticF32 = true

			initP, err := eng.ReadMasterParams()
			if err != nil {
				t.Fatalf("ReadMasterParams: %v", err)
			}
			for i := range initP {
				initP[i] *= 4.0
			}
			if err := eng.WriteMasterParams(initP); err != nil {
				t.Fatalf("WriteMasterParams: %v", err)
			}

			B, T := 2, 6
			tokens := []int32{1, 5, 12, 3, 9, 2, 7, 15, 4, 8, 11, 6}
			targets := []int32{5, 12, 3, 9, 2, -1, 15, 4, 8, 11, 6, 1}

			_, err = eng.ComputeGradients(tokens, targets, B, T)
			if err != nil {
				t.Fatalf("ComputeGradients: %v", err)
			}
			grads, err := eng.ReadGradSlab()
			if err != nil {
				t.Fatalf("ReadGradSlab: %v", err)
			}
			baseParams, err := eng.ReadMasterParams()
			if err != nil {
				t.Fatalf("ReadMasterParams: %v", err)
			}

			eps := float32(2e-3)
			maxRel := 0.0
			for _, pname := range tc.probeNames {
				off, sz, ok := eng.ParamOffset(pname)
				if !ok || sz == 0 {
					t.Fatalf("missing param %q", pname)
				}
				idx := off + sz/3
				if pname == "tok_embed" {
					idx = off + int(tokens[1])*tc.cfg.ModelDim + 3
				}
				orig := baseParams[idx]

				baseParams[idx] = orig + eps
				_ = eng.WriteMasterParams(baseParams)
				lPlus, err := eng.ComputeGradients(tokens, targets, B, T)
				if err != nil {
					t.Fatalf("lPlus: %v", err)
				}

				baseParams[idx] = orig - eps
				_ = eng.WriteMasterParams(baseParams)
				lMinus, err := eng.ComputeGradients(tokens, targets, B, T)
				if err != nil {
					t.Fatalf("lMinus: %v", err)
				}

				baseParams[idx] = orig
				fd := float64(lPlus-lMinus) / float64(2*eps)
				analytic := float64(grads[idx])
				absErr := math.Abs(fd - analytic)
				rel := absErr / math.Max(math.Max(math.Abs(fd), math.Abs(analytic)), 1e-4)
				if rel > maxRel {
					maxRel = rel
				}
				if rel > 0.025 && absErr > 5e-4 {
					t.Fatalf("%s[%d] FD mismatch: analytic=%.6f fd=%.6f abs=%.2e rel=%.2e", pname, idx-off, analytic, fd, absErr, rel)
				}
				t.Logf("%s: analytic=%.6f fd=%.6f rel=%.2e", pname, analytic, fd, rel)
			}
			t.Logf("%s max FD relative error=%.2e", tc.name, maxRel)
		})
	}
}

func TestFastTransformerAccumulateGradientsParity(t *testing.T) {
	cfg := FastTransformerConfig{
		VocabSize: 48, MaxSeqLen: 8, MaxBatchSize: 4, ModelDim: 32, FFNDim: 64,
		NumLayers: 3, LoopStart: 1, LoopEnd: 2, LoopPasses: 2,
		SlidingWindowSize: 4, GlobalLayerStride: 2,
		NumQHeads: 4, NumKVHeads: 2,
		Causal: true, UseRMSNorm: true, UseSwiGLU: true, UseBF16: false,
		ActivationCheckpointing: false, TieEmbeddings: true, VocabChunkSize: 17,
		LearningRate: 2e-3, WeightDecay: 0.01, MaxGradNorm: 1.0,
	}

	engTrain := requireFastEngine(t, cfg)
	defer engTrain.Close()
	engAccum := requireFastEngine(t, cfg)
	defer engAccum.Close()
	engTrain.pedanticF32 = true
	engAccum.pedanticF32 = true

	B, T := 2, 6
	tokens := []int32{1, 5, 12, 3, 9, 2, 7, 15, 4, 8, 11, 6}
	targets := []int32{5, 12, 3, 9, 2, -1, 15, 4, 8, 11, 6, -1}
	// 10 valid targets (5 per row, 2 are -1).

	// Part 1: Single-batch TrainStep == ZeroGrads + AccumulateGradients + StepOptimizer(1.0).
	res, err := engTrain.TrainStep(tokens, targets, B, T)
	if err != nil {
		t.Fatalf("TrainStep: %v", err)
	}
	if err := engAccum.ZeroGrads(); err != nil {
		t.Fatalf("ZeroGrads: %v", err)
	}
	lossAcc, validTok, err := engAccum.AccumulateGradients(tokens, targets, B, T)
	if err != nil {
		t.Fatalf("AccumulateGradients: %v", err)
	}
	if validTok != 10 {
		t.Fatalf("validTokens=%d want 10", validTok)
	}
	if math.Abs(float64(lossAcc-res.Loss)) > 1e-6 {
		t.Fatalf("loss mismatch: accum=%.6f train=%.6f", lossAcc, res.Loss)
	}
	stepAcc, err := engAccum.StepOptimizer(1.0)
	if err != nil {
		t.Fatalf("StepOptimizer: %v", err)
	}
	if stepAcc != res.Step {
		t.Fatalf("step=%d want %d", stepAcc, res.Step)
	}
	pTrain, _ := engTrain.ReadMasterParams()
	pAccum, _ := engAccum.ReadMasterParams()
	assertMaxAbsRel(t, "SingleBatch_AccumVsTrainStep", pAccum, pTrain, 1e-6, 1e-6)

	// Part 2: 2 equal-valid-token microbatches (B=1, T=6 each) == full batch (B=2, T=6).
	if err := engTrain.ZeroGrads(); err != nil {
		t.Fatalf("ZeroGrads full: %v", err)
	}
	fullLoss, err := engTrain.ComputeGradients(tokens, targets, 2, T)
	if err != nil {
		t.Fatalf("ComputeGradients full: %v", err)
	}
	fullGrad, _ := engTrain.ReadGradSlab()

	if err := engAccum.WriteMasterParams(pTrain); err != nil {
		t.Fatalf("sync params: %v", err)
	}
	if err := engAccum.ZeroGrads(); err != nil {
		t.Fatalf("ZeroGrads accum: %v", err)
	}
	l0, v0, err := engAccum.AccumulateGradients(tokens[:T], targets[:T], 1, T)
	if err != nil {
		t.Fatalf("AccumulateGradients mb0: %v", err)
	}
	l1, v1, err := engAccum.AccumulateGradients(tokens[T:], targets[T:], 1, T)
	if err != nil {
		t.Fatalf("AccumulateGradients mb1: %v", err)
	}
	if v0 != 5 || v1 != 5 {
		t.Fatalf("microbatch valid tokens (%d, %d) want (5, 5)", v0, v1)
	}
	meanMicroLoss := 0.5 * (l0 + l1)
	if math.Abs(float64(meanMicroLoss-fullLoss)) > 1e-5 {
		t.Fatalf("2-microbatch mean loss=%.6f vs full=%.6f", meanMicroLoss, fullLoss)
	}
	accumGrad, _ := engAccum.ReadGradSlab()
	for i := range accumGrad {
		accumGrad[i] *= 0.5
	}
	maxGradDiff, _ := assertMaxAbsRel(t, "TwoMicrobatch_GradParity", accumGrad, fullGrad, 1e-5, 1e-4)
	t.Logf("AccumulateGradients parity maxGradDiff=%.2e", maxGradDiff)
}

func TestFastTransformerSetLearningRateCUDAGraph(t *testing.T) {
	cfg := FastTransformerConfig{
		VocabSize: 64, MaxSeqLen: 16, MaxBatchSize: 4, ModelDim: 32, FFNDim: 64,
		NumLayers: 2, LoopStart: 0, LoopEnd: 2, LoopPasses: 2,
		SlidingWindowSize: 6, GlobalLayerStride: 2,
		NumQHeads: 4, NumKVHeads: 2,
		Causal: true, UseRMSNorm: true, UseSwiGLU: true, UseBF16: true,
		ActivationCheckpointing: false, UseCUDAGraph: true, TieEmbeddings: true,
		LearningRate: 1e-2, WeightDecay: 0.0,
	}
	eng := requireFastEngine(t, cfg)
	defer eng.Close()

	B, T := 4, 16
	tokens := make([]int32, B*T)
	targets := make([]int32, B*T)
	for b := 0; b < B; b++ {
		for s := 0; s < T; s++ {
			tok := int32((b*5 + s) % 32)
			tokens[b*T+s] = tok
			targets[b*T+s] = (tok + 1) % 32
		}
	}

	var firstLoss, lastLoss float32
	for step := 1; step <= 20; step++ {
		// Cosine decay from 1e-2 to 2e-3 without re-capturing CUDA graph.
		frac := float64(step-1) / 19.0
		lr := float32(2e-3 + 0.5*(1e-2-2e-3)*(1.0+math.Cos(math.Pi*frac)))
		if err := eng.SetLearningRate(lr); err != nil {
			t.Fatalf("SetLearningRate step %d: %v", step, err)
		}
		res, err := eng.TrainStep(tokens, targets, B, T)
		if err != nil {
			t.Fatalf("TrainStep step %d: %v", step, err)
		}
		if step >= 2 && !res.GraphReplay {
			t.Fatalf("expected GraphReplay=true on step %d", step)
		}
		if step == 1 {
			firstLoss = res.Loss
		}
		lastLoss = res.Loss
	}
	if lastLoss >= firstLoss*0.6 {
		t.Fatalf("expected convergence under SetLearningRate + CUDA graph: first=%.4f last=%.4f", firstLoss, lastLoss)
	}

	// Prove devLR is dynamically read by the replayed CUDA graph: setting lr=0 must leave weights unchanged.
	beforeZero, _ := eng.ReadMasterParams()
	if err := eng.SetLearningRate(0); err != nil {
		t.Fatalf("SetLearningRate(0): %v", err)
	}
	resZero, err := eng.TrainStep(tokens, targets, B, T)
	if err != nil {
		t.Fatalf("TrainStep(lr=0): %v", err)
	}
	if !resZero.GraphReplay {
		t.Fatalf("expected GraphReplay=true when lr=0")
	}
	afterZero, _ := eng.ReadMasterParams()
	maxDelta, _ := assertMaxAbsRel(t, "ZeroLR_GraphReplay_NoWeightChange", afterZero, beforeZero, 0, 0)
	t.Logf("SetLearningRate CUDA Graph converged: step1=%.4f -> step20=%.4f, lr=0 maxDelta=%.2e", firstLoss, lastLoss, maxDelta)
}

func TestFastTransformerWeightsAndCheckpointRoundtrip(t *testing.T) {
	cfg := FastTransformerConfig{
		VocabSize: 48, MaxSeqLen: 12, MaxBatchSize: 2, ModelDim: 32, FFNDim: 64,
		NumLayers: 3, LoopStart: 1, LoopEnd: 3, LoopPasses: 2,
		SlidingWindowSize: 4, GlobalLayerStride: 2,
		NumQHeads: 4, NumKVHeads: 2,
		Causal: true, UseRMSNorm: true, UseSwiGLU: true, UseBF16: true,
		ActivationCheckpointing: false, UseCUDAGraph: false, TieEmbeddings: false,
		LearningRate: 4e-3, WeightDecay: 0.01,
	}
	eng1 := requireFastEngine(t, cfg)
	defer eng1.Close()

	B, T := 2, 12
	tokens := make([]int32, B*T)
	targets := make([]int32, B*T)
	for i := range tokens {
		tokens[i] = int32((i * 7) % 32)
		targets[i] = int32((i*7 + 1) % 32)
	}

	for step := 1; step <= 4; step++ {
		if _, err := eng1.TrainStep(tokens, targets, B, T); err != nil {
			t.Fatalf("eng1 TrainStep %d: %v", step, err)
		}
	}
	if err := eng1.SetLearningRate(1.5e-3); err != nil {
		t.Fatalf("SetLearningRate: %v", err)
	}

	// 1. ExportWeightsF32 -> LoadWeightsF32 parity.
	weights, err := eng1.ExportWeightsF32()
	if err != nil {
		t.Fatalf("ExportWeightsF32: %v", err)
	}
	expectedKeys := []string{
		"tok_embed", "lm_head", "final_norm_w",
		"layer.0.wq", "layer.0.wk", "layer.0.wv", "layer.0.wo", "layer.0.wgate_up", "layer.0.wdown", "layer.0.norm1_w", "layer.0.norm2_w",
		"layer.1.wq", "layer.2.wq",
	}
	for _, k := range expectedKeys {
		if _, ok := weights[k]; !ok {
			t.Fatalf("ExportWeightsF32 missing key %q", k)
		}
	}

	eng2 := requireFastEngine(t, cfg)
	defer eng2.Close()
	if err := eng2.LoadWeightsF32(weights); err != nil {
		t.Fatalf("LoadWeightsF32: %v", err)
	}
	h1, err := eng1.ForwardHidden(tokens, B, T)
	if err != nil {
		t.Fatalf("eng1 ForwardHidden: %v", err)
	}
	h2, err := eng2.ForwardHidden(tokens, B, T)
	if err != nil {
		t.Fatalf("eng2 ForwardHidden: %v", err)
	}
	assertMaxAbsRel(t, "LoadWeightsF32_ForwardHidden", h2, h1, 1e-6, 1e-6)

	// 2. ExportCheckpoint -> LoadCheckpoint (including optimizer moments, stepCount, and LR).
	ckptPath := filepath.Join(t.TempDir(), "nested", "transformer.ckpt")
	if err := eng1.ExportCheckpoint(ckptPath); err != nil {
		t.Fatalf("ExportCheckpoint: %v", err)
	}
	ckptCfg, ckptWeights, err := LoadFastTransformerCheckpointWeights(ckptPath)
	if err != nil {
		t.Fatalf("LoadFastTransformerCheckpointWeights: %v", err)
	}
	if ckptCfg.LoopPasses != cfg.LoopPasses || ckptCfg.SlidingWindowSize != cfg.SlidingWindowSize {
		t.Fatalf("checkpoint config mismatch: %+v", ckptCfg)
	}
	for k, w := range weights {
		assertMaxAbsRel(t, "CkptWeights_"+k, ckptWeights[k], w, 0, 0)
	}

	eng3 := requireFastEngine(t, cfg)
	defer eng3.Close()
	if err := eng3.LoadCheckpoint(ckptPath); err != nil {
		t.Fatalf("LoadCheckpoint: %v", err)
	}
	if gotLR := eng3.Config().LearningRate; gotLR != 1.5e-3 {
		t.Fatalf("restored LearningRate=%v want 1.5e-3", gotLR)
	}

	for step := 1; step <= 3; step++ {
		r1, err := eng1.TrainStep(tokens, targets, B, T)
		if err != nil {
			t.Fatalf("eng1 post-ckpt step %d: %v", step, err)
		}
		r3, err := eng3.TrainStep(tokens, targets, B, T)
		if err != nil {
			t.Fatalf("eng3 post-ckpt step %d: %v", step, err)
		}
		if r1.Step != r3.Step {
			t.Fatalf("step mismatch: got %d want %d", r3.Step, r1.Step)
		}
		if math.Abs(float64(r1.Loss-r3.Loss)) > 1e-6 {
			t.Fatalf("post-ckpt loss mismatch at step %d: got=%.6f want=%.6f", r3.Step, r3.Loss, r1.Loss)
		}
	}
	p1, _ := eng1.ReadMasterParams()
	p3, _ := eng3.ReadMasterParams()
	maxParamDiff, _ := assertMaxAbsRel(t, "LoadCheckpoint_ResumedMasterParams", p3, p1, 1e-6, 1e-6)
	t.Logf("Weights & Checkpoint roundtrip resumed identically (maxParamDiff=%.2e)", maxParamDiff)
}

func TestFastTransformerDistillKLGradCheck(t *testing.T) {
	B, T := 2, 5
	tokens := []int32{1, 5, 12, 3, 9, 7, 15, 4, 8, 11}
	targets := []int32{5, 12, 3, 9, -1, 15, 4, 8, 11, -1} // 8 valid, 2 masked
	topK := 4
	// Teacher IDs span all 3 vocab chunks (chunkSize=11 over vocab=32: [0..10], [11..21], [22..31])
	// and include partial top-K prob sums (< 1.0, e.g. 0.85) to verify S_row gradient normalization.
	teacherIDs := []int32{
		5, 14, 25, 2,
		12, 1, 29, 19,
		3, 22, 10, 30,
		9, 24, 0, 15,
		4, 5, 6, 7, // masked row (target=-1)
		15, 2, 27, 18,
		4, 13, 21, 31,
		8, 23, 11, 0,
		11, 28, 6, 17,
		1, 2, 3, 4, // masked row (target=-1)
	}
	teacherProbs := []float32{
		0.50, 0.20, 0.10, 0.05, // sum 0.85
		0.60, 0.15, 0.10, 0.05, // sum 0.90
		0.40, 0.30, 0.15, 0.15, // sum 1.00
		0.55, 0.20, 0.10, 0.05, // sum 0.90
		0.25, 0.25, 0.25, 0.25,
		0.50, 0.25, 0.10, 0.05,
		0.45, 0.25, 0.15, 0.10,
		0.50, 0.20, 0.15, 0.05,
		0.65, 0.15, 0.10, 0.05,
		0.25, 0.25, 0.25, 0.25,
	}

	// 1. Alpha=0 parity with AccumulateGradients.
	f32Cfg := FastTransformerConfig{
		VocabSize: 32, MaxSeqLen: 8, MaxBatchSize: 2, ModelDim: 16, FFNDim: 32,
		NumLayers: 2, NumQHeads: 4, NumKVHeads: 2,
		Causal: true, UseRMSNorm: true, UseSwiGLU: true, UseBF16: false,
		TieEmbeddings: false, VocabChunkSize: 11,
	}
	eng := requireFastEngine(t, f32Cfg)
	defer eng.Close()
	eng.pedanticF32 = true

	if err := eng.ZeroGrads(); err != nil {
		t.Fatalf("ZeroGrads: %v", err)
	}
	lossRef, validRef, err := eng.AccumulateGradients(tokens, targets, B, T)
	if err != nil {
		t.Fatalf("AccumulateGradients: %v", err)
	}
	gradRef, err := eng.ReadGradSlab()
	if err != nil {
		t.Fatalf("ReadGradSlab ref: %v", err)
	}

	if err := eng.ZeroGrads(); err != nil {
		t.Fatalf("ZeroGrads distill alpha=0: %v", err)
	}
	lossZeroA, validZeroA, err := eng.AccumulateGradientsDistill(tokens, targets, teacherIDs, teacherProbs, topK, 0.0, B, T)
	if err != nil {
		t.Fatalf("AccumulateGradientsDistill alpha=0: %v", err)
	}
	if validZeroA != validRef || math.Abs(float64(lossZeroA-lossRef)) > 1e-6 {
		t.Fatalf("alpha=0 mismatch: loss=(%.6f vs %.6f) valid=(%d vs %d)", lossZeroA, lossRef, validZeroA, validRef)
	}
	gradZeroA, _ := eng.ReadGradSlab()
	assertMaxAbsRel(t, "DistillAlpha0_GradParity", gradZeroA, gradRef, 1e-6, 1e-6)

	// 2. Direct CEChunkStats + CEChunkDistillGrad parity vs host float64 exact math & FD (F32 and BF16).
	for _, bf16 := range []bool{false, true} {
		modeName := "Kernel_F32"
		if bf16 {
			modeName = "Kernel_BF16"
		}
		t.Run(modeName, func(t *testing.T) {
			k := eng.kernels
			rng := rand.New(rand.NewSource(777))
			nRows, vocab, vChunk, kTop := 6, 32, 11, 4
			alpha := float32(0.65)
			logitsHost := hostRandF32(rng, nRows*vocab, 1.5)
			if bf16 {
				logitsHost = hostRoundBF16(logitsHost)
			}
			tgts := []int32{5, 14, -1, 25, 0, 31}
			tIDs := []int32{
				5, 14, 25, 2,
				14, 1, 29, 19,
				0, 1, 2, 3, // masked
				25, 3, 11, 30,
				0, 18, 27, 9,
				31, 10, 21, -1,
			}
			tProbs := []float32{
				0.50, 0.20, 0.10, 0.05, // 0.85
				0.60, 0.15, 0.10, 0.05, // 0.90
				0.25, 0.25, 0.25, 0.25,
				0.40, 0.30, 0.15, 0.15, // 1.00
				0.55, 0.20, 0.10, 0.05, // 0.90
				0.70, 0.15, 0.10, 0.00, // 0.95 (last slot -1)
			}

			// Host exact reference.
			validCnt := 0
			for _, tg := range tgts {
				if tg >= 0 && int(tg) < vocab {
					validCnt++
				}
			}
			invValid := 1.0 / float64(validCnt)
			wantGrad := make([]float32, nRows*vocab)
			var wantLoss float64
			for r := 0; r < nRows; r++ {
				tg := int(tgts[r])
				if tg < 0 || tg >= vocab {
					continue
				}
				maxZ := math.Inf(-1)
				for v := 0; v < vocab; v++ {
					if float64(logitsHost[r*vocab+v]) > maxZ {
						maxZ = float64(logitsHost[r*vocab+v])
					}
				}
				var sumExp float64
				for v := 0; v < vocab; v++ {
					sumExp += math.Exp(float64(logitsHost[r*vocab+v]) - maxZ)
				}
				logZ := maxZ + math.Log(sumExp)
				hardW := 1.0 - float64(alpha)
				wantLoss += hardW * (-(float64(logitsHost[r*vocab+tg]) - logZ)) * invValid
				softSum := 0.0
				for kk := 0; kk < kTop; kk++ {
					tid := int(tIDs[r*kTop+kk])
					if tid >= 0 && tid < vocab {
						q := float64(tProbs[r*kTop+kk])
						softSum += q
						wantLoss += float64(alpha) * q * (-(float64(logitsHost[r*vocab+tid]) - logZ)) * invValid
					}
				}
				sRow := hardW + float64(alpha)*softSum
				for v := 0; v < vocab; v++ {
					p := math.Exp(float64(logitsHost[r*vocab+v]) - logZ)
					tm := 0.0
					if v == tg {
						tm += hardW
					}
					for kk := 0; kk < kTop; kk++ {
						if int(tIDs[r*kTop+kk]) == v {
							tm += float64(alpha) * float64(tProbs[r*kTop+kk])
						}
					}
					wantGrad[r*vocab+v] = float32((sRow*p - tm) * invValid)
				}
			}

			dTargets, _ := k.UploadI32(tgts)
			dTIDs, _ := k.UploadI32(tIDs)
			dTProbs, _ := k.UploadF32(tProbs)
			dRowMax, _ := k.AllocF32(nRows)
			dRowSumExp, _ := k.AllocF32(nRows)
			dTgtLogit, _ := k.AllocF32(nRows)
			dValid, _ := k.AllocI32(1)
			dLoss, _ := k.AllocF32(1)
			var dChunk uint64
			if bf16 {
				dChunk, _ = k.AllocBF16(nRows * vChunk)
			} else {
				dChunk, _ = k.AllocF32(nRows * vChunk)
			}
			defer func() {
				k.Free(dTargets)
				k.Free(dTIDs)
				k.Free(dTProbs)
				k.Free(dRowMax)
				k.Free(dRowSumExp)
				k.Free(dTgtLogit)
				k.Free(dValid)
				k.Free(dLoss)
				k.Free(dChunk)
			}()

			_ = k.ZeroF32(0, dValid, 1)
			_ = k.ZeroF32(0, dLoss, 1)
			for vStart := 0; vStart < vocab; vStart += vChunk {
				vc := vocab - vStart
				if vc > vChunk {
					vc = vChunk
				}
				chunkHost := make([]float32, nRows*vc)
				for r := 0; r < nRows; r++ {
					copy(chunkHost[r*vc:(r+1)*vc], logitsHost[r*vocab+vStart:r*vocab+vStart+vc])
				}
				if bf16 {
					f32Tmp, _ := k.UploadF32(chunkHost)
					_ = k.F32ToBF16(0, f32Tmp, dChunk, len(chunkHost))
					k.Free(f32Tmp)
				} else {
					_ = k.CopyF32(dChunk, chunkHost)
				}
				if err := k.CEChunkStats(0, dChunk, dTargets, dRowMax, dRowSumExp, dTgtLogit, dValid, nRows, vStart, vc, vocab, vStart == 0, bf16); err != nil {
					t.Fatalf("CEChunkStats: %v", err)
				}
			}

			gotGrad := make([]float32, nRows*vocab)
			for vStart := 0; vStart < vocab; vStart += vChunk {
				vc := vocab - vStart
				if vc > vChunk {
					vc = vChunk
				}
				chunkHost := make([]float32, nRows*vc)
				for r := 0; r < nRows; r++ {
					copy(chunkHost[r*vc:(r+1)*vc], logitsHost[r*vocab+vStart:r*vocab+vStart+vc])
				}
				if bf16 {
					f32Tmp, _ := k.UploadF32(chunkHost)
					_ = k.F32ToBF16(0, f32Tmp, dChunk, len(chunkHost))
					k.Free(f32Tmp)
				} else {
					_ = k.CopyF32(dChunk, chunkHost)
				}
				if err := k.CEChunkDistillGrad(0, dChunk, dTargets, dTIDs, dTProbs, dRowMax, dRowSumExp, dTgtLogit, dValid, dLoss, nRows, vStart, vc, vocab, kTop, alpha, vStart == 0, bf16); err != nil {
					t.Fatalf("CEChunkDistillGrad: %v", err)
				}
				var chunkOut []float32
				if bf16 {
					chunkOut = downloadFromBF16(t, k, dChunk, len(chunkHost))
				} else {
					chunkOut = make([]float32, len(chunkHost))
					_ = k.DownloadF32(chunkOut, dChunk)
				}
				for r := 0; r < nRows; r++ {
					copy(gotGrad[r*vocab+vStart:r*vocab+vStart+vc], chunkOut[r*vc:(r+1)*vc])
				}
			}
			_ = k.Sync()
			gotLossSl := make([]float32, 1)
			_ = k.DownloadF32(gotLossSl, dLoss)
			lossRel := math.Abs(float64(gotLossSl[0])-wantLoss) / math.Max(math.Abs(wantLoss), 1e-4)
			tol := 1e-5
			if bf16 {
				tol = 1e-2
			}
			if lossRel > tol {
				t.Fatalf("%s loss mismatch: got=%.6f want=%.6f rel=%.2e", modeName, gotLossSl[0], wantLoss, lossRel)
			}
			maxAbsTol, maxRelTol := 1e-5, 1e-4
			if bf16 {
				maxAbsTol, maxRelTol = 2e-3, 1e-2
			}
			maxAbs, maxRel := assertMaxAbsRel(t, modeName+"_Grad", gotGrad, wantGrad, maxAbsTol, maxRelTol)
			t.Logf("%s CEChunkDistillGrad parity: lossRel=%.2e maxAbs=%.2e maxRel=%.2e", modeName, lossRel, maxAbs, maxRel)
		})
	}

	// 3. Full-engine FP32 finite-difference check across alpha=0.6 and alpha=1.0 (pure soft KL).
	origInitP, _ := eng.ReadMasterParams()
	for i := range origInitP {
		origInitP[i] *= 4.0
	}
	for _, alpha := range []float32{0.6, 1.0} {
		t.Run(fmt.Sprintf("F32_alpha=%.1f", alpha), func(t *testing.T) {
			_ = eng.WriteMasterParams(origInitP)

			if err := eng.ZeroGrads(); err != nil {
				t.Fatalf("ZeroGrads: %v", err)
			}
			loss, valid, err := eng.AccumulateGradientsDistill(tokens, targets, teacherIDs, teacherProbs, topK, alpha, B, T)
			if err != nil {
				t.Fatalf("AccumulateGradientsDistill: %v", err)
			}
			if valid != 8 {
				t.Fatalf("validTokens=%d want 8", valid)
			}
			if math.IsNaN(float64(loss)) || loss <= 0 {
				t.Fatalf("unexpected distill loss=%v", loss)
			}
			grads, _ := eng.ReadGradSlab()
			baseParams, _ := eng.ReadMasterParams()

			probeNames := []string{"tok_embed", "lm_head", "final_norm_w", "layer.0.wq", "layer.1.wgate_up"}
			eps := float32(3e-3)
			maxRel := 0.0
			for _, pname := range probeNames {
				off, sz, ok := eng.ParamOffset(pname)
				if !ok || sz == 0 {
					t.Fatalf("missing param %q", pname)
				}
				idx := off + sz/3
				switch pname {
				case "tok_embed":
					idx = off + int(tokens[1])*f32Cfg.ModelDim + 2
				case "lm_head":
					// Pick a teacher-targeted logit row in chunk 1 (vocab 14).
					idx = off + 14*f32Cfg.ModelDim + 2
				}
				orig := baseParams[idx]

				baseParams[idx] = orig + eps
				_ = eng.WriteMasterParams(baseParams)
				_ = eng.ZeroGrads()
				lPlus, _, err := eng.AccumulateGradientsDistill(tokens, targets, teacherIDs, teacherProbs, topK, alpha, B, T)
				if err != nil {
					t.Fatalf("lPlus: %v", err)
				}

				baseParams[idx] = orig - eps
				_ = eng.WriteMasterParams(baseParams)
				_ = eng.ZeroGrads()
				lMinus, _, err := eng.AccumulateGradientsDistill(tokens, targets, teacherIDs, teacherProbs, topK, alpha, B, T)
				if err != nil {
					t.Fatalf("lMinus: %v", err)
				}

				baseParams[idx] = orig
				_ = eng.WriteMasterParams(baseParams)

				fd := float64(lPlus-lMinus) / float64(2*eps)
				analytic := float64(grads[idx])
				absErr := math.Abs(fd - analytic)
				rel := absErr / math.Max(math.Max(math.Abs(fd), math.Abs(analytic)), 1e-4)
				if math.Abs(analytic) >= 5e-2 && rel > maxRel {
					maxRel = rel
				}
				if absErr > 2e-4 && (math.Abs(analytic) < 5e-2 || rel > 1e-3) {
					t.Fatalf("%s[%d] F32 distill FD mismatch: analytic=%.6f fd=%.6f abs=%.2e rel=%.2e", pname, idx-off, analytic, fd, absErr, rel)
				}
				t.Logf("%s: analytic=%.6f fd=%.6f abs=%.2e rel=%.2e", pname, analytic, fd, absErr, rel)
			}
			t.Logf("F32 alpha=%.1f max FD rel (|g|>=5e-2)=%.2e", alpha, maxRel)
		})
	}

	// 4. BF16 full-engine loss & gradient parity against FP32 (Kernel_BF16 already proved < 5e-3 exact parity).
	t.Run("BF16_Parity", func(t *testing.T) {
		bf16Cfg := f32Cfg
		bf16Cfg.UseBF16 = true
		engBF16 := requireFastEngine(t, bf16Cfg)
		defer engBF16.Close()

		bf16P, _ := engBF16.ReadMasterParams()
		if err := eng.WriteMasterParams(bf16P); err != nil {
			t.Fatalf("WriteMasterParams f32: %v", err)
		}

		alpha := float32(0.7)
		_ = eng.ZeroGrads()
		lF32, _, err := eng.AccumulateGradientsDistill(tokens, targets, teacherIDs, teacherProbs, topK, alpha, B, T)
		if err != nil {
			t.Fatalf("F32 distill: %v", err)
		}
		gF32, _ := eng.ReadGradSlab()

		_ = engBF16.ZeroGrads()
		lBF16, vBF16, err := engBF16.AccumulateGradientsDistill(tokens, targets, teacherIDs, teacherProbs, topK, alpha, B, T)
		if err != nil {
			t.Fatalf("BF16 distill: %v", err)
		}
		if vBF16 != 8 {
			t.Fatalf("BF16 validTokens=%d want 8", vBF16)
		}
		lossRel := math.Abs(float64(lBF16-lF32)) / math.Max(math.Abs(float64(lF32)), 1e-4)
		if lossRel > 5e-2 {
			t.Fatalf("BF16 vs F32 loss mismatch: bf16=%.6f f32=%.6f rel=%.2e", lBF16, lF32, lossRel)
		}

		gBF16, _ := engBF16.ReadGradSlab()
		lmOff, lmSz, ok := engBF16.ParamOffset("lm_head")
		if !ok {
			t.Fatalf("missing lm_head")
		}
		lmMaxAbs, lmMaxRel := assertMaxAbsRel(t, "BF16_vs_F32_lm_head", gBF16[lmOff:lmOff+lmSz], gF32[lmOff:lmOff+lmSz], 5e-3, 5e-2)
		allMaxAbs, allMaxRel := assertMaxAbsRel(t, "BF16_vs_F32_allGrads", gBF16, gF32, 2e-2, 5e-2)
		t.Logf("BF16 vs F32 distill: lossRel=%.2e lmHead=(abs=%.2e rel=%.2e) allGrad=(abs=%.2e rel=%.2e)", lossRel, lmMaxAbs, lmMaxRel, allMaxAbs, allMaxRel)
	})
}

func TestFastTransformerDistillConvergence(t *testing.T) {
	for _, useBF16 := range []bool{false, true} {
		name := "F32"
		if useBF16 {
			name = "BF16_CUDAGraph"
		}
		t.Run(name, func(t *testing.T) {
			cfg := FastTransformerConfig{
				VocabSize: 48, MaxSeqLen: 12, MaxBatchSize: 2, ModelDim: 32, FFNDim: 64,
				NumLayers: 2, NumQHeads: 4, NumKVHeads: 2,
				Causal: true, UseRMSNorm: true, UseSwiGLU: true, UseBF16: useBF16,
				UseCUDAGraph: useBF16, TieEmbeddings: true, VocabChunkSize: 17,
				LearningRate: 8e-3, WeightDecay: 0.0, MaxGradNorm: 1.0,
			}
			eng := requireFastEngine(t, cfg)
			defer eng.Close()

			B, T := 2, 12
			n := B * T
			topK := 4
			tokens := make([]int32, n)
			targets := make([]int32, n)
			teacherIDs := make([]int32, n*topK)
			teacherProbs := make([]float32, n*topK)

			for i := 0; i < n; i++ {
				tok := int32((i * 3) % 32)
				tokens[i] = tok
				tgt := (tok + 1) % 32
				targets[i] = tgt
				teacherIDs[i*topK+0] = tgt
				teacherIDs[i*topK+1] = (tgt + 5) % 48
				teacherIDs[i*topK+2] = (tgt + 13) % 48
				teacherIDs[i*topK+3] = (tgt + 29) % 48
				teacherProbs[i*topK+0] = 0.70
				teacherProbs[i*topK+1] = 0.15
				teacherProbs[i*topK+2] = 0.08
				teacherProbs[i*topK+3] = 0.02 // sum = 0.95
			}

			var firstLoss, lastLoss float32
			for step := 1; step <= 25; step++ {
				if err := eng.ZeroGrads(); err != nil {
					t.Fatalf("ZeroGrads step %d: %v", step, err)
				}
				loss, valid, err := eng.AccumulateGradientsDistill(tokens, targets, teacherIDs, teacherProbs, topK, 0.5, B, T)
				if err != nil {
					t.Fatalf("AccumulateGradientsDistill step %d: %v", step, err)
				}
				if valid != n {
					t.Fatalf("valid=%d want %d", valid, n)
				}
				if _, err := eng.StepOptimizer(1.0); err != nil {
					t.Fatalf("StepOptimizer step %d: %v", step, err)
				}
				if step == 1 {
					firstLoss = loss
				}
				lastLoss = loss
			}
			if lastLoss >= firstLoss*0.55 {
				t.Fatalf("expected distill convergence: firstLoss=%.4f lastLoss=%.4f", firstLoss, lastLoss)
			}
			t.Logf("%s distill converged: step1=%.4f -> step25=%.4f", name, firstLoss, lastLoss)
		})
	}
}


func hostFlashAttnDocRef(q, k, v, dOut []float32, docIDs []int32, B, T, numQHeads, numKVHeads, headDim int, scale float32, causal bool, windowSize int) (out, dQ, dK, dV []float32) {
	out = make([]float32, len(q))
	dQ = make([]float32, len(q))
	dK = make([]float32, len(k))
	dV = make([]float32, len(v))
	groupSize := numQHeads / numKVHeads

	inWin := func(b, qp, kp int) bool {
		ok := true
		if causal {
			ok = kp <= qp && (windowSize <= 0 || kp >= qp-windowSize+1)
		} else if windowSize > 0 {
			halfW := windowSize >> 1
			ok = kp >= qp-halfW && kp <= qp+halfW
		}
		if ok && len(docIDs) > 0 {
			ok = docIDs[b*T+qp] == docIDs[b*T+kp]
		}
		return ok
	}

	for b := 0; b < B; b++ {
		for h := 0; h < numQHeads; h++ {
			kvHead := h / groupSize
			for qp := 0; qp < T; qp++ {
				qBase := ((b*T+qp)*numQHeads + h) * headDim
				scores := make([]float64, T)
				maxS := math.Inf(-1)
				for kp := 0; kp < T; kp++ {
					if !inWin(b, qp, kp) {
						scores[kp] = math.Inf(-1)
						continue
					}
					kvBase := ((b*T+kp)*numKVHeads + kvHead) * headDim
					var dot float64
					for d := 0; d < headDim; d++ {
						dot += float64(q[qBase+d]) * float64(k[kvBase+d])
					}
					s := dot * float64(scale)
					scores[kp] = s
					if s > maxS {
						maxS = s
					}
				}
				if math.IsInf(maxS, -1) {
					continue
				}
				probs := make([]float64, T)
				var sumExp float64
				for kp := 0; kp < T; kp++ {
					if math.IsInf(scores[kp], -1) {
						continue
					}
					p := math.Exp(scores[kp] - maxS)
					probs[kp] = p
					sumExp += p
				}
				for kp := 0; kp < T; kp++ {
					if probs[kp] == 0 {
						continue
					}
					probs[kp] /= sumExp
					kvBase := ((b*T+kp)*numKVHeads + kvHead) * headDim
					for d := 0; d < headDim; d++ {
						out[qBase+d] += float32(probs[kp] * float64(v[kvBase+d]))
					}
				}
				var dRow float64
				for d := 0; d < headDim; d++ {
					dRow += float64(dOut[qBase+d]) * float64(out[qBase+d])
				}
				for kp := 0; kp < T; kp++ {
					if probs[kp] == 0 {
						continue
					}
					kvBase := ((b*T+kp)*numKVHeads + kvHead) * headDim
					var dp float64
					for d := 0; d < headDim; d++ {
						dp += float64(dOut[qBase+d]) * float64(v[kvBase+d])
						dV[kvBase+d] += float32(probs[kp] * float64(dOut[qBase+d]))
					}
					ds := probs[kp] * (dp - dRow) * float64(scale)
					for d := 0; d < headDim; d++ {
						dQ[qBase+d] += float32(ds * float64(k[kvBase+d]))
						dK[kvBase+d] += float32(ds * float64(q[qBase+d]))
					}
				}
			}
		}
	}
	return out, dQ, dK, dV
}

func TestFastTransformerTensorCoreAttnAndDocMaskParity(t *testing.T) {
	k := requireFastKernels(t)
	defer k.Close()

	rng := rand.New(rand.NewSource(707))
	cases := []struct {
		name       string
		b, t       int
		qh, kvh, d int
		causal     bool
		window     int
		useDocMask bool
	}{
		{"Bidir_D32_T32_NoMask", 4, 32, 4, 4, 32, false, 0, false},
		{"Causal_D64_T73_GQA6_DocMask", 2, 73, 12, 2, 64, true, 0, true},
		{"Causal_D64_T97_SWA32_GQA6_DocMask", 2, 97, 24, 4, 64, true, 32, true},
		{"Bidir_D64_T53_SWA16_GQA4_DocMask", 2, 53, 8, 2, 64, false, 16, true},
		{"Causal_D128_T69_GQA4_DocMask", 1, 69, 8, 2, 128, true, 0, true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			scale := float32(1.0 / math.Sqrt(float64(tc.d)))
			qN := tc.b * tc.t * tc.qh * tc.d
			kvN := tc.b * tc.t * tc.kvh * tc.d
			lseN := tc.b * tc.qh * tc.t

			qHost := hostRandF32(rng, qN, 0.6)
			kHost := hostRandF32(rng, kvN, 0.6)
			vHost := hostRandF32(rng, kvN, 0.6)
			dOutHost := hostRandF32(rng, qN, 0.5)

			var docIDs []int32
			var dDocIDs uint64
			if tc.useDocMask {
				docIDs = make([]int32, tc.b*tc.t)
				for b := 0; b < tc.b; b++ {
					doc := int32(0)
					for s := 0; s < tc.t; s++ {
						if s > 0 && (s%17 == 0 || s%29 == 0) {
							doc++
						}
						docIDs[b*tc.t+s] = doc
					}
				}
				var err error
				dDocIDs, err = k.UploadI32(docIDs)
				if err != nil {
					t.Fatalf("UploadI32 docIDs: %v", err)
				}
				defer k.Free(dDocIDs)
			}

			wantOut, wantDQ, wantDK, wantDV := hostFlashAttnDocRef(
				hostRoundBF16(qHost), hostRoundBF16(kHost), hostRoundBF16(vHost), hostRoundBF16(dOutHost),
				docIDs, tc.b, tc.t, tc.qh, tc.kvh, tc.d, scale, tc.causal, tc.window,
			)

			dQ := uploadAsBF16(t, k, qHost)
			dK := uploadAsBF16(t, k, kHost)
			dV := uploadAsBF16(t, k, vHost)
			dOut, _ := k.AllocBF16(qN)
			dOutGrad := uploadAsBF16(t, k, dOutHost)
			dLSE, _ := k.AllocF32(lseN)
			dRow, _ := k.AllocF32(lseN)
			dDQ, _ := k.AllocF32(qN)
			dDK, _ := k.AllocF32(kvN)
			dDV, _ := k.AllocF32(kvN)
			defer func() {
				k.Free(dQ)
				k.Free(dK)
				k.Free(dV)
				k.Free(dOut)
				k.Free(dOutGrad)
				k.Free(dLSE)
				k.Free(dRow)
				k.Free(dDQ)
				k.Free(dDK)
				k.Free(dDV)
			}()

			if !k.useTensorCoreAttn(true, tc.d) {
				t.Skipf("Tensor Core FlashAttention disabled on this GPU (major=%d)", k.rt.ptr.major)
			}
			if err := k.FlashAttnFwdWindowDoc(0, dQ, dK, dV, dOut, dLSE, 0, dDocIDs, tc.b, tc.t, tc.qh, tc.kvh, tc.d, scale, tc.causal, tc.window, true); err != nil {
				t.Fatalf("FlashAttnFwdWindowDoc: %v", err)
			}
			if err := k.FlashAttnBwdWindowDoc(0, dQ, dK, dV, dOut, dOutGrad, dLSE, dRow, dDQ, dDK, dDV, 0, dDocIDs, tc.b, tc.t, tc.qh, tc.kvh, tc.d, scale, tc.causal, tc.window, true); err != nil {
				t.Fatalf("FlashAttnBwdWindowDoc: %v", err)
			}
			if err := k.Sync(); err != nil {
				t.Fatalf("Sync: %v", err)
			}

			gotOut := downloadFromBF16(t, k, dOut, qN)
			gotDQ := make([]float32, qN)
			gotDK := make([]float32, kvN)
			gotDV := make([]float32, kvN)
			_ = k.DownloadF32(gotDQ, dDQ)
			_ = k.DownloadF32(gotDK, dDK)
			_ = k.DownloadF32(gotDV, dDV)

			eOut, _ := assertMaxAbsRel(t, tc.name+"_Out", gotOut, wantOut, 1.5e-2, 2.5e-2)
			eDQ, _ := assertMaxAbsRel(t, tc.name+"_dQ", gotDQ, wantDQ, 2e-2, 3e-2)
			eDK, _ := assertMaxAbsRel(t, tc.name+"_dK", gotDK, wantDK, 2e-2, 3e-2)
			eDV, _ := assertMaxAbsRel(t, tc.name+"_dV", gotDV, wantDV, 2e-2, 3e-2)
			t.Logf("%s TC-BF16 maxAbs vs host F64: out=%.2e dQ=%.2e dK=%.2e dV=%.2e", tc.name, eOut, eDQ, eDK, eDV)
		})
	}
}

func TestFastTransformerSoftcapQKNormDocMaskAndEvalLoss(t *testing.T) {
	cfg := FastTransformerConfig{
		VocabSize: 32, MaxSeqLen: 12, MaxBatchSize: 2, ModelDim: 32, FFNDim: 64,
		NumLayers: 3, LoopStart: 1, LoopEnd: 2, LoopPasses: 2,
		SlidingWindowSize: 5, GlobalLayerStride: 2,
		NumQHeads: 4, NumKVHeads: 2,
		Causal: true, UseRMSNorm: true, UseSwiGLU: true, UseBF16: false,
		UseQKNorm: true, FinalLogitSoftcap: 15.0, UseDocMask: true,
		ActivationCheckpointing: true, TieEmbeddings: true, VocabChunkSize: 13,
	}
	eng := requireFastEngine(t, cfg)
	defer eng.Close()
	eng.pedanticF32 = true

	// Amplify weights slightly so softcap tanh(z/15) is strongly non-linear and QK-norm gradients are active.
	baseP, err := eng.ReadMasterParams()
	if err != nil {
		t.Fatalf("ReadMasterParams: %v", err)
	}
	for i := range baseP {
		if i < eng.decayCutoff {
			baseP[i] *= 4.0
		} else {
			baseP[i] = 0.8 + 0.4*float32(i%5)/4.0
		}
	}
	if err := eng.WriteMasterParams(baseP); err != nil {
		t.Fatalf("WriteMasterParams: %v", err)
	}

	B, T := 2, 12
	tokens := make([]int32, B*T)
	targets := make([]int32, B*T)
	docIDs := make([]int32, B*T)
	for b := 0; b < B; b++ {
		for s := 0; s < T; s++ {
			tokens[b*T+s] = int32((b*5 + s*3) % 30)
			targets[b*T+s] = int32((b*7 + s*5 + 1) % 30)
			docIDs[b*T+s] = int32(s / 6) // 2 packed documents per sequence
		}
	}
	if err := eng.SetDocIDs(docIDs, B, T); err != nil {
		t.Fatalf("SetDocIDs: %v", err)
	}

	loss, err := eng.ComputeGradients(tokens, targets, B, T)
	if err != nil {
		t.Fatalf("ComputeGradients: %v", err)
	}
	grads, err := eng.ReadGradSlab()
	if err != nil {
		t.Fatalf("ReadGradSlab: %v", err)
	}

	// EvalLoss must match ComputeGradients loss to <1e-5 and MUST NOT modify gradSlab.
	evalLoss, evalValid, err := eng.EvalLoss(tokens, targets, B, T)
	if err != nil {
		t.Fatalf("EvalLoss: %v", err)
	}
	if evalValid != B*T {
		t.Fatalf("EvalLoss valid=%d want %d", evalValid, B*T)
	}
	if diff := math.Abs(float64(evalLoss - loss)); diff > 1e-5 {
		t.Fatalf("EvalLoss mismatch: got=%.6f want=%.6f diff=%.2e", evalLoss, loss, diff)
	}
	gradsAfterEval, _ := eng.ReadGradSlab()
	for i := range grads {
		if gradsAfterEval[i] != grads[i] {
			t.Fatalf("EvalLoss mutated gradSlab[%d]: before=%g after=%g", i, grads[i], gradsAfterEval[i])
		}
	}

	// Finite-difference check across QK-norm weights, looped layer weights, and final_norm/tok_embed under softcap=15 + doc_mask.
	probes := []string{
		"tok_embed",
		"layer.0.q_norm", "layer.0.k_norm", "layer.0.wq",
		"layer.1.q_norm", "layer.1.k_norm", "layer.1.wk", "layer.1.wgate_up",
		"layer.2.q_norm", "layer.2.wo",
		"final_norm_w",
	}
	eps := float32(2e-3)
	maxRel := 0.0
	for _, pname := range probes {
		off, sz, ok := eng.ParamOffset(pname)
		if !ok || sz == 0 {
			t.Fatalf("missing param %q", pname)
		}
		idx := off
		bestAbs := -1.0
		for k := 0; k < sz; k++ {
			a := math.Abs(float64(grads[off+k]))
			if a > bestAbs {
				bestAbs = a
				idx = off + k
			}
		}
		orig := baseP[idx]
		baseP[idx] = orig + eps
		_ = eng.WriteMasterParams(baseP)
		lPlus, _, err := eng.EvalLoss(tokens, targets, B, T)
		if err != nil {
			t.Fatalf("lPlus %s: %v", pname, err)
		}
		baseP[idx] = orig - eps
		_ = eng.WriteMasterParams(baseP)
		lMinus, _, err := eng.EvalLoss(tokens, targets, B, T)
		if err != nil {
			t.Fatalf("lMinus %s: %v", pname, err)
		}
		baseP[idx] = orig
		_ = eng.WriteMasterParams(baseP)

		fd := float64(lPlus-lMinus) / float64(2*eps)
		analytic := float64(grads[idx])
		absErr := math.Abs(fd - analytic)
		rel := absErr / math.Max(math.Max(math.Abs(fd), math.Abs(analytic)), 1e-4)
		if math.Abs(analytic) >= 5e-2 && rel > maxRel {
			maxRel = rel
		}
		if absErr > 5e-4 && rel > 3e-3 {
			t.Fatalf("%s[%d] Softcap+QKNorm+DocMask FD mismatch: analytic=%.6f fd=%.6f abs=%.2e rel=%.2e",
				pname, idx-off, analytic, fd, absErr, rel)
		}
		t.Logf("%s[%d]: analytic=%.6f fd=%.6f rel=%.2e", pname, idx-off, analytic, fd, rel)
	}
	t.Logf("Softcap(15)+QKNorm+DocMask+Looped2+SWA FD check passed (maxRel=%.2e, evalLoss=%.6f)", maxRel, evalLoss)
}

func TestFastTransformerQATQ4ShadowAndConvergence(t *testing.T) {
	// Verify QATFakeQuantQ4 kernel matches exact Eos group-64 offset-binary Q4 grid [-7..+7].
	k := requireFastKernels(t)
	defer k.Close()

	rng := rand.New(rand.NewSource(404))
	n := 4 * 64
	src := hostRandF32(rng, n, 1.5)
	want := make([]float32, n)
	for g := 0; g < n; g += 64 {
		var maxAbs float32
		for i := g; i < g+64; i++ {
			a := float32(math.Abs(float64(src[i])))
			if a > maxAbs {
				maxAbs = a
			}
		}
		scale := maxAbs / 7.0
		for i := g; i < g+64; i++ {
			if scale == 0 {
				want[i] = 0
				continue
			}
			q := float32(math.Round(float64(src[i] / scale)))
			if q > 7 {
				q = 7
			} else if q < -7 {
				q = -7
			}
			want[i] = q * scale
		}
	}

	dSrc, _ := k.UploadF32(src)
	dDstF32, _ := k.AllocF32(n)
	dDstBF16, _ := k.AllocBF16(n)
	defer func() {
		k.Free(dSrc)
		k.Free(dDstF32)
		k.Free(dDstBF16)
	}()
	if err := k.QATFakeQuantQ4(0, dSrc, dDstF32, n, 64, false); err != nil {
		t.Fatalf("QATFakeQuantQ4 F32: %v", err)
	}
	if err := k.QATFakeQuantQ4(0, dSrc, dDstBF16, n, 64, true); err != nil {
		t.Fatalf("QATFakeQuantQ4 BF16: %v", err)
	}
	_ = k.Sync()

	gotF32 := make([]float32, n)
	_ = k.DownloadF32(gotF32, dDstF32)
	assertMaxAbsRel(t, "QATQ4_F32", gotF32, want, 1e-6, 1e-6)
	gotBF16 := downloadFromBF16(t, k, dDstBF16, n)
	assertMaxAbsRel(t, "QATQ4_BF16", gotBF16, hostRoundBF16(want), 1e-2, 1e-2)

	// Full-engine BF16 + QAT-Q4 + QK-Norm + Softcap + CUDA Graph convergence check.
	cfg := FastTransformerConfig{
		VocabSize: 64, MaxSeqLen: 16, MaxBatchSize: 2, ModelDim: 64, FFNDim: 128,
		NumLayers: 2, NumQHeads: 4, NumKVHeads: 2,
		Causal: true, UseRMSNorm: true, UseSwiGLU: true, UseBF16: true,
		UseQKNorm: true, FinalLogitSoftcap: 30.0, QATBits: 4, QATGroupSize: 64,
		UseCUDAGraph: true, TieEmbeddings: true, LearningRate: 5e-3,
	}
	eng := requireFastEngine(t, cfg)
	defer eng.Close()

	B, T := 2, 16
	tokens := make([]int32, B*T)
	targets := make([]int32, B*T)
	for i := range tokens {
		tok := int32((i * 5) % 48)
		tokens[i] = tok
		targets[i] = (tok + 1) % 48
	}

	var firstLoss, lastLoss float32
	for step := 1; step <= 25; step++ {
		res, err := eng.TrainStep(tokens, targets, B, T)
		if err != nil {
			t.Fatalf("QAT-Q4 TrainStep %d: %v", step, err)
		}
		if step == 1 {
			firstLoss = res.Loss
		}
		lastLoss = res.Loss
	}
	if lastLoss >= firstLoss*0.55 {
		t.Fatalf("expected QAT-Q4 convergence: first=%.4f last=%.4f", firstLoss, lastLoss)
	}
	t.Logf("QAT-Q4 BF16+QKNorm+Softcap+Graph converged: step1=%.4f -> step25=%.4f", firstLoss, lastLoss)
}

func TestFastTransformerTensorCoreAttnBenchmark(t *testing.T) {
	k := requireFastKernels(t)
	defer k.Close()
	if !k.useTensorCoreAttn(true, 64) {
		t.Skip("Tensor Core FlashAttention disabled on this GPU")
	}

	// Benchmark needle-538m attention geometry: Q=24, KV=4, headDim=64, causal + SWA=1024.
	shapes := []struct {
		name   string
		b, t   int
		window int
	}{
		{"Needle538M_B4_T1024_Global", 4, 1024, 0},
		{"Needle538M_B2_T2048_Global", 2, 2048, 0},
		{"Needle538M_B2_T2048_SWA1024", 2, 2048, 1024},
	}

	rng := rand.New(rand.NewSource(999))
	for _, sh := range shapes {
		qh, kvh, hd := 24, 4, 64
		scale := float32(1.0 / math.Sqrt(float64(hd)))
		qN := sh.b * sh.t * qh * hd
		kvN := sh.b * sh.t * kvh * hd
		lseN := sh.b * qh * sh.t

		dQ := uploadAsBF16(t, k, hostRandF32(rng, qN, 0.5))
		dK := uploadAsBF16(t, k, hostRandF32(rng, kvN, 0.5))
		dV := uploadAsBF16(t, k, hostRandF32(rng, kvN, 0.5))
		dOut, _ := k.AllocBF16(qN)
		dOutGrad := uploadAsBF16(t, k, hostRandF32(rng, qN, 0.5))
		dLSE, _ := k.AllocF32(lseN)
		dRow, _ := k.AllocF32(lseN)
		dDQ, _ := k.AllocF32(qN)
		dDK, _ := k.AllocF32(kvN)
		dDV, _ := k.AllocF32(kvN)

		benchPair := func(forceScalar bool) (fwdMs, bwdMs float64) {
			if forceScalar {
				t.Setenv("EOS_FAST_ATTN_SCALAR", "1")
			} else {
				t.Setenv("EOS_FAST_ATTN_SCALAR", "0")
			}
			// Warmup
			for w := 0; w < 3; w++ {
				_ = k.FlashAttnFwdWindowDoc(0, dQ, dK, dV, dOut, dLSE, 0, 0, sh.b, sh.t, qh, kvh, hd, scale, true, sh.window, true)
				_ = k.FlashAttnBwdWindowDoc(0, dQ, dK, dV, dOut, dOutGrad, dLSE, dRow, dDQ, dDK, dDV, 0, 0, sh.b, sh.t, qh, kvh, hd, scale, true, sh.window, true)
			}
			_ = k.Sync()

			const iters = 10
			t0 := time.Now()
			for i := 0; i < iters; i++ {
				_ = k.FlashAttnFwdWindowDoc(0, dQ, dK, dV, dOut, dLSE, 0, 0, sh.b, sh.t, qh, kvh, hd, scale, true, sh.window, true)
			}
			_ = k.Sync()
			fwdMs = float64(time.Since(t0).Microseconds()) / (1000.0 * iters)

			t1 := time.Now()
			for i := 0; i < iters; i++ {
				_ = k.FlashAttnBwdWindowDoc(0, dQ, dK, dV, dOut, dOutGrad, dLSE, dRow, dDQ, dDK, dDV, 0, 0, sh.b, sh.t, qh, kvh, hd, scale, true, sh.window, true)
			}
			_ = k.Sync()
			bwdMs = float64(time.Since(t1).Microseconds()) / (1000.0 * iters)
			return fwdMs, bwdMs
		}

		tcFwd, tcBwd := benchPair(false)
		scFwd, scBwd := benchPair(true)
		t.Logf("%s: TC=(fwd %.3fms bwd %.3fms tot %.3fms) vs Scalar=(fwd %.3fms bwd %.3fms tot %.3fms) -> speedup fwd=%.2fx bwd=%.2fx total=%.2fx",
			sh.name, tcFwd, tcBwd, tcFwd+tcBwd, scFwd, scBwd, scFwd+scBwd,
			scFwd/tcFwd, scBwd/tcBwd, (scFwd+scBwd)/(tcFwd+tcBwd))

		k.Free(dQ)
		k.Free(dK)
		k.Free(dV)
		k.Free(dOut)
		k.Free(dOutGrad)
		k.Free(dLSE)
		k.Free(dRow)
		k.Free(dDQ)
		k.Free(dDK)
		k.Free(dDV)
	}
}

func TestFastTransformerResidualRMSNormParity(t *testing.T) {
	k := requireFastKernels(t)
	defer k.Close()

	rng := rand.New(rand.NewSource(808))
	shapes := []struct {
		name string
		rows int
		dim  int
	}{
		{"D64", 19, 64},
		{"D192", 29, 192},
		{"D1536_Needle538M", 37, 1536},
		{"D4352_NoSmemFallback", 7, 4352},
	}

	eps := float32(1e-6)
	for _, sh := range shapes {
		for _, bf16 := range []bool{false, true} {
			mode := "F32"
			if bf16 {
				mode = "BF16"
			}
			for _, inplace := range []bool{false, true} {
				alias := "OutOfPlace"
				if inplace {
					alias = "InPlace"
				}
				t.Run(fmt.Sprintf("%s_%s_%s", sh.name, mode, alias), func(t *testing.T) {
					n := sh.rows * sh.dim
					xHost := hostRandF32(rng, n, 1.2)
					resHost := hostRandF32(rng, n, 1.2)
					wHost := hostRandF32(rng, sh.dim, 1.0)

					var dX, dRes, dW, dRefRes, dRefNorm, dFusedRes, dFusedNorm uint64
					if bf16 {
						dX = uploadAsBF16(t, k, xHost)
						dRes = uploadAsBF16(t, k, resHost)
						dW = uploadAsBF16(t, k, wHost)
						dRefRes, _ = k.AllocBF16(n)
						dRefNorm, _ = k.AllocBF16(n)
						dFusedNorm, _ = k.AllocBF16(n)
						if inplace {
							dFusedRes = uploadAsBF16(t, k, xHost)
						} else {
							dFusedRes, _ = k.AllocBF16(n)
						}
					} else {
						dX, _ = k.UploadF32(xHost)
						dRes, _ = k.UploadF32(resHost)
						dW, _ = k.UploadF32(wHost)
						dRefRes, _ = k.AllocF32(n)
						dRefNorm, _ = k.AllocF32(n)
						dFusedNorm, _ = k.AllocF32(n)
						if inplace {
							dFusedRes, _ = k.UploadF32(xHost)
						} else {
							dFusedRes, _ = k.AllocF32(n)
						}
					}
					dRefInv, _ := k.AllocF32(sh.rows)
					dFusedInv, _ := k.AllocF32(sh.rows)
					defer func() {
						k.Free(dX)
						k.Free(dRes)
						k.Free(dW)
						k.Free(dRefRes)
						k.Free(dRefNorm)
						k.Free(dFusedRes)
						k.Free(dFusedNorm)
						k.Free(dRefInv)
						k.Free(dFusedInv)
					}()

					// Separate Add + RMSNormFwd reference
					if err := k.Add(0, dX, dRes, dRefRes, n, bf16); err != nil {
						t.Fatalf("Add: %v", err)
					}
					if err := k.RMSNormFwd(0, dRefRes, dW, dRefNorm, dRefInv, sh.rows, sh.dim, eps, bf16); err != nil {
						t.Fatalf("RMSNormFwd: %v", err)
					}

					// Fused ResidualRMSNormFwd
					xIn := dX
					if inplace {
						xIn = dFusedRes
					}
					if err := k.ResidualRMSNormFwd(0, xIn, dRes, dW, dFusedRes, dFusedNorm, dFusedInv, sh.rows, sh.dim, eps, bf16); err != nil {
						t.Fatalf("ResidualRMSNormFwd: %v", err)
					}
					if err := k.Sync(); err != nil {
						t.Fatalf("Sync: %v", err)
					}

					var gotRes, wantRes, gotNorm, wantNorm []float32
					if bf16 {
						gotRes = downloadFromBF16(t, k, dFusedRes, n)
						wantRes = downloadFromBF16(t, k, dRefRes, n)
						gotNorm = downloadFromBF16(t, k, dFusedNorm, n)
						wantNorm = downloadFromBF16(t, k, dRefNorm, n)
					} else {
						gotRes = make([]float32, n)
						wantRes = make([]float32, n)
						gotNorm = make([]float32, n)
						wantNorm = make([]float32, n)
						_ = k.DownloadF32(gotRes, dFusedRes)
						_ = k.DownloadF32(wantRes, dRefRes)
						_ = k.DownloadF32(gotNorm, dFusedNorm)
						_ = k.DownloadF32(wantNorm, dRefNorm)
					}
					gotInv := make([]float32, sh.rows)
					wantInv := make([]float32, sh.rows)
					_ = k.DownloadF32(gotInv, dFusedInv)
					_ = k.DownloadF32(wantInv, dRefInv)

					tol := 1e-6
					if bf16 {
						tol = 1e-2
					}
					eRes, _ := assertMaxAbsRel(t, "resOut_vs_separate", gotRes, wantRes, tol, tol)
					eNorm, _ := assertMaxAbsRel(t, "normOut_vs_separate", gotNorm, wantNorm, tol, tol)
					eInv, _ := assertMaxAbsRel(t, "invRms_vs_separate", gotInv, wantInv, tol, tol)
					t.Logf("%s_%s_%s vs separate Add+RMSNorm: resOut=%.2e normOut=%.2e invRms=%.2e", sh.name, mode, alias, eRes, eNorm, eInv)
				})
			}
		}
	}

	// Verify buildRoPETables linear scaling math: pos/2.0 at RoPEScale=2.0 matches pos at RoPEScale=1.0 for even positions.
	t.Run("RoPEScaleTableMath", func(t *testing.T) {
		cos1, sin1 := buildRoPETables(16, 64, 1e6, 1.0)
		cosDef, sinDef := buildRoPETables(16, 64, 1e6, 0.0)
		assertMaxAbsRel(t, "RoPEScaleDefaultCos", cosDef, cos1, 0, 0)
		assertMaxAbsRel(t, "RoPEScaleDefaultSin", sinDef, sin1, 0, 0)

		cos2, sin2 := buildRoPETables(32, 64, 1e6, 2.0)
		halfDim := 32
		for p := 0; p < 16; p++ {
			for i := 0; i < halfDim; i++ {
				if diff := math.Abs(float64(cos2[(2*p)*halfDim+i] - cos1[p*halfDim+i])); diff > 1e-6 {
					t.Fatalf("cos2[2*%d,%d] != cos1[%d,%d]: diff=%.2e", p, i, p, i, diff)
				}
				if diff := math.Abs(float64(sin2[(2*p)*halfDim+i] - sin1[p*halfDim+i])); diff > 1e-6 {
					t.Fatalf("sin2[2*%d,%d] != sin1[%d,%d]: diff=%.2e", p, i, p, i, diff)
				}
			}
		}
	})

	// Full-engine FP32 FD gradient check with UseRMSNorm=true & RoPEScale=2.0 (both ActCkpt=false and ActCkpt=true).
	for _, ckpt := range []bool{false, true} {
		name := "EngineFD_RMSNorm_RoPEScale2_NoCkpt"
		if ckpt {
			name = "EngineFD_RMSNorm_RoPEScale2_ActCkpt"
		}
		t.Run(name, func(t *testing.T) {
			cfg := FastTransformerConfig{
				VocabSize: 32, MaxSeqLen: 12, MaxBatchSize: 2, ModelDim: 32, FFNDim: 64,
				NumLayers: 3, LoopStart: 1, LoopEnd: 2, LoopPasses: 2,
				SlidingWindowSize: 5, GlobalLayerStride: 2,
				NumQHeads: 4, NumKVHeads: 2,
				Causal: true, UseRMSNorm: true, UseSwiGLU: true, UseBF16: false,
				UseQKNorm: true, FinalLogitSoftcap: 20.0,
				RoPEBase: 10000.0, RoPEScale: 2.0,
				ActivationCheckpointing: ckpt, TieEmbeddings: true, VocabChunkSize: 13,
			}
			eng := requireFastEngine(t, cfg)
			defer eng.Close()
			eng.pedanticF32 = true

			baseP, err := eng.ReadMasterParams()
			if err != nil {
				t.Fatalf("ReadMasterParams: %v", err)
			}
			for i := range baseP {
				if i < eng.decayCutoff {
					baseP[i] *= 4.0
				} else {
					baseP[i] = 0.8 + 0.4*float32(i%5)/4.0
				}
			}
			if err := eng.WriteMasterParams(baseP); err != nil {
				t.Fatalf("WriteMasterParams: %v", err)
			}

			B, T := 2, 8
			tokens := make([]int32, B*T)
			targets := make([]int32, B*T)
			for i := range tokens {
				tokens[i] = int32((i*3 + 1) % 30)
				targets[i] = int32((i*5 + 2) % 30)
			}

			// Verify RoPEScale=2.0 genuinely changes hidden states vs RoPEScale=1.0 on identical weights.
			if !ckpt {
				cfg1 := cfg
				cfg1.RoPEScale = 1.0
				eng1 := requireFastEngine(t, cfg1)
				defer eng1.Close()
				eng1.pedanticF32 = true
				_ = eng1.WriteMasterParams(baseP)
				h2, err := eng.ForwardHidden(tokens, B, T)
				if err != nil {
					t.Fatalf("ForwardHidden(RoPEScale=2): %v", err)
				}
				h1, err := eng1.ForwardHidden(tokens, B, T)
				if err != nil {
					t.Fatalf("ForwardHidden(RoPEScale=1): %v", err)
				}
				maxDiff := 0.0
				for i := range h2 {
					if d := math.Abs(float64(h2[i] - h1[i])); d > maxDiff {
						maxDiff = d
					}
				}
				if maxDiff < 1e-3 {
					t.Fatalf("expected RoPEScale=2.0 to alter hidden states vs RoPEScale=1.0, maxDiff=%.2e", maxDiff)
				}
			}

			if _, err := eng.ComputeGradients(tokens, targets, B, T); err != nil {
				t.Fatalf("ComputeGradients: %v", err)
			}
			grads, err := eng.ReadGradSlab()
			if err != nil {
				t.Fatalf("ReadGradSlab: %v", err)
			}

			probes := []string{
				"tok_embed",
				"layer.0.norm1_w", "layer.0.norm2_w", "layer.0.wq", "layer.0.wo", "layer.0.wdown",
				"layer.1.norm1_w", "layer.1.norm2_w", "layer.1.wq", "layer.1.wgate_up", "layer.1.wdown",
				"layer.2.norm1_w", "layer.2.norm2_w", "layer.2.wo", "layer.2.wdown",
				"final_norm_w",
			}
			epsFD := float32(2e-3)
			maxRel := 0.0
			for _, pname := range probes {
				off, sz, ok := eng.ParamOffset(pname)
				if !ok || sz == 0 {
					t.Fatalf("missing param %q", pname)
				}
				idx := off
				bestAbs := -1.0
				for j := 0; j < sz; j++ {
					a := math.Abs(float64(grads[off+j]))
					if a > bestAbs {
						bestAbs = a
						idx = off + j
					}
				}
				orig := baseP[idx]
				baseP[idx] = orig + epsFD
				_ = eng.WriteMasterParams(baseP)
				lPlus, _, err := eng.EvalLoss(tokens, targets, B, T)
				if err != nil {
					t.Fatalf("lPlus %s: %v", pname, err)
				}
				baseP[idx] = orig - epsFD
				_ = eng.WriteMasterParams(baseP)
				lMinus, _, err := eng.EvalLoss(tokens, targets, B, T)
				if err != nil {
					t.Fatalf("lMinus %s: %v", pname, err)
				}
				baseP[idx] = orig
				_ = eng.WriteMasterParams(baseP)

				fd := float64(lPlus-lMinus) / float64(2*epsFD)
				analytic := float64(grads[idx])
				absErr := math.Abs(fd - analytic)
				rel := absErr / math.Max(math.Max(math.Abs(fd), math.Abs(analytic)), 1e-4)
				if math.Abs(analytic) >= 5e-2 && rel > maxRel {
					maxRel = rel
				}
				if absErr > 5e-4 && rel > 3e-3 {
					t.Fatalf("%s[%d] FD mismatch (ckpt=%v): analytic=%.6f fd=%.6f abs=%.2e rel=%.2e",
						pname, idx-off, ckpt, analytic, fd, absErr, rel)
				}
			}
			t.Logf("%s passed (maxRel=%.2e)", name, maxRel)
		})
	}
}

func TestFastTransformerNeedle538MTrainStepBenchmark(t *testing.T) {
	cases := []struct {
		name      string
		b, seqLen int
		ropeScale float32
		warm      int
		runs      int
	}{
		{
			name:      "Needle538M_B2_T1024_BF16_ActCkpt_QATQ4_Graph",
			b:         2,
			seqLen:    1024,
			ropeScale: 1.0,
			warm:      3,
			runs:      5,
		},
		{
			name:      "Needle538M_B1_T2048_BF16_ActCkpt_QATQ4_RoPEScale2_Graph",
			b:         1,
			seqLen:    2048,
			ropeScale: 2.0,
			warm:      3,
			runs:      5,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := FastTransformerConfig{
				VocabSize:               32768,
				MaxSeqLen:               tc.seqLen,
				MaxBatchSize:            tc.b,
				ModelDim:                1536,
				FFNDim:                  4096,
				NumLayers:               20,
				LoopStart:               4,
				LoopEnd:                 16,
				LoopPasses:              3,
				NumQHeads:               24,
				NumKVHeads:              4,
				SlidingWindowSize:       1024,
				GlobalLayerStride:       4,
				FinalLogitSoftcap:       30.0,
				Causal:                  true,
				UseRMSNorm:              true,
				UseSwiGLU:               true,
				UseQKNorm:               true,
				UseBF16:                 true,
				ActivationCheckpointing: true,
				UseCUDAGraph:            true,
				TieEmbeddings:           true,
				NormEps:                 1e-6,
				RoPEBase:                1e6,
				RoPEScale:               tc.ropeScale,
				QATBits:                 4,
				QATGroupSize:            64,
				VocabChunkSize:          2048,
				LearningRate:            3e-4,
				WeightDecay:             0.1,
				MaxGradNorm:             1.0,
			}

			eng := requireFastEngine(t, cfg)
			defer eng.Close()

			wb, gb, cb, sb := eng.SlabBytes()
			totMiB := float64(wb+gb+cb+sb) / (1 << 20)
			n := tc.b * tc.seqLen
			tokens := make([]int32, n)
			targets := make([]int32, n)
			for i := 0; i < n; i++ {
				tokens[i] = int32((i*17 + 3) % cfg.VocabSize)
				targets[i] = int32((i*17 + 4) % cfg.VocabSize)
			}

			for i := 0; i < tc.warm; i++ {
				res, err := eng.TrainStep(tokens, targets, tc.b, tc.seqLen)
				if err != nil {
					t.Fatalf("warmup step %d: %v", i+1, err)
				}
				if math.IsNaN(float64(res.Loss)) || math.IsInf(float64(res.Loss), 0) {
					t.Fatalf("non-finite warmup loss: %v", res.Loss)
				}
			}

			start := time.Now()
			var lastRes FastTransformerStepResult
			for i := 0; i < tc.runs; i++ {
				res, err := eng.TrainStep(tokens, targets, tc.b, tc.seqLen)
				if err != nil {
					t.Fatalf("timed step %d: %v", i+1, err)
				}
				lastRes = res
			}
			elapsed := time.Since(start)
			msPerStep := float64(elapsed.Nanoseconds()) / float64(tc.runs) / 1e6
			tokPerSec := float64(n*tc.runs) / elapsed.Seconds()

			t.Logf("%s: %.2f ms/step | %.0f tok/s | params=%d | logicalLayers=%d | graphReplay=%v | slabs(W=%.1f G=%.1f C=%.1f S=%.1f Total=%.1f MiB) | loss=%.4f",
				tc.name, msPerStep, tokPerSec, eng.TotalParams(), cfg.LogicalLayers(), lastRes.GraphReplay,
				float64(wb)/(1<<20), float64(gb)/(1<<20), float64(cb)/(1<<20), float64(sb)/(1<<20), totMiB, lastRes.Loss)
		})
	}
}
