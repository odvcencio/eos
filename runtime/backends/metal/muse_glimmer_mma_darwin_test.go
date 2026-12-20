//go:build darwin && cgo

package metal

import (
	"math"
	"math/rand"
	"testing"
)

func gmTestF32ToF16(f float32) uint16 {
	b := math.Float32bits(f)
	sign := (b >> 16) & 0x8000
	exp := int((b>>23)&0xff) - 127 + 15
	mant := b & 0x7fffff
	if exp <= 0 {
		return uint16(sign)
	}
	if exp >= 31 {
		return uint16(sign | 0x7c00)
	}
	return uint16(sign | uint32(exp<<10) | (mant >> 13))
}

func gmTestF16ToF64(h uint16) float64 {
	sign := (h >> 15) & 1
	exp := int((h >> 10) & 0x1f)
	mant := int(h & 0x3ff)
	var v float64
	if exp == 0 {
		v = math.Ldexp(float64(mant), -24)
	} else if exp == 31 {
		return math.NaN()
	} else {
		v = math.Ldexp(1.0+float64(mant)/1024.0, exp-15)
	}
	if sign == 1 {
		return -v
	}
	return v
}

func gmTestPackNVFP4(rng *rand.Rand, rows, cols int) ([]byte, []byte, []float64) {
	stride := (cols + 1) / 2
	sStride := (cols + 15) / 16
	w := make([]byte, rows*stride)
	s := make([]byte, rows*sStride)
	ref := make([]float64, rows*cols)
	for r := 0; r < rows; r++ {
		for c := 0; c < stride; c++ {
			w[r*stride+c] = byte(rng.Intn(256))
		}
		for g := 0; g < sStride; g++ {
			if g < 8 {
				// Explicitly exercise UE4M3 subnormals 0x01..0x07 (plus 0x00).
				s[r*sStride+g] = byte(g)
			} else {
				s[r*sStride+g] = byte(0x28 + rng.Intn(0x28))
			}
		}
		for c := 0; c < cols; c++ {
			bv := w[r*stride+c/2]
			nib := bv & 15
			if c&1 == 1 {
				nib = bv >> 4
			}
			ref[r*cols+c] = mfMetalE2M1(nib) * mfMetalScale(s[r*sStride+c/16], 3)
		}
	}
	return w, s, ref
}

func TestMuseGlimmerMMAParityAndBench(t *testing.T) {
	runner, err := newGlimmerMMARunner()
	if err != nil {
		t.Skipf("Metal unavailable: %v", err)
	}
	defer runner.Close()
	rng := rand.New(rand.NewSource(42))

	// 1. Parity vs FP64 reference (including UE4M3 subnormals 0x01..0x07) across B=1,8,13,16,32.
	checkParity := func(label string, r *glimmerMMARunner, rows, cols, batch int) {
		gW, gS, gRef := gmTestPackNVFP4(rng, rows, cols)
		uW, uS, uRef := gmTestPackNVFP4(rng, rows, cols)
		xF16 := make([]uint16, batch*cols)
		xRef := make([]float64, batch*cols)
		for i := range xF16 {
			h := gmTestF32ToF16(float32(rng.NormFloat64() * 0.5))
			xF16[i] = h
			xRef[i] = gmTestF16ToF64(h)
		}

		gotGemm, _, err := r.RunGemm(gW, gS, xF16, rows, cols, batch, 1)
		if err != nil {
			t.Fatalf("%s RunGemm parity (%dx%d B=%d): %v", label, rows, cols, batch, err)
		}
		maxAbsG, maxRelG := 0.0, 0.0
		for b := 0; b < batch; b++ {
			for rr := 0; rr < rows; rr++ {
				sum := 0.0
				for k := 0; k < cols; k++ {
					sum += gRef[rr*cols+k] * xRef[b*cols+k]
				}
				diff := math.Abs(float64(gotGemm[b*rows+rr]) - sum)
				if diff > maxAbsG {
					maxAbsG = diff
				}
				if rel := diff / math.Max(1.0, math.Abs(sum)); rel > maxRelG {
					maxRelG = rel
				}
			}
		}
		t.Logf("%s gemm_mma parity (%dx%d B=%2d): maxAbs=%.4e maxRel=%.4e", label, rows, cols, batch, maxAbsG, maxRelG)
		if maxRelG > 5e-2 {
			t.Fatalf("%s gemm_mma parity exceeded 5e-2 (%dx%d B=%d): maxAbs=%.4e maxRel=%.4e", label, rows, cols, batch, maxAbsG, maxRelG)
		}

		gotGU, _, err := r.RunGateUp(gW, gS, uW, uS, xF16, rows, cols, batch, 1)
		if err != nil {
			t.Fatalf("%s RunGateUp parity (%dx%d B=%d): %v", label, rows, cols, batch, err)
		}
		maxAbsU, maxRelU := 0.0, 0.0
		for b := 0; b < batch; b++ {
			for rr := 0; rr < rows; rr++ {
				sg, su := 0.0, 0.0
				for k := 0; k < cols; k++ {
					xk := xRef[b*cols+k]
					sg += gRef[rr*cols+k] * xk
					su += uRef[rr*cols+k] * xk
				}
				want := (sg / (1.0 + math.Exp(-sg))) * su
				diff := math.Abs(float64(gotGU[b*rows+rr]) - want)
				if diff > maxAbsU {
					maxAbsU = diff
				}
				if rel := diff / math.Max(1.0, math.Abs(want)); rel > maxRelU {
					maxRelU = rel
				}
			}
		}
		t.Logf("%s gate_up_swiglu_mma parity (%dx%d B=%2d): maxAbs=%.4e maxRel=%.4e", label, rows, cols, batch, maxAbsU, maxRelU)
		if maxRelU > 5e-2 {
			t.Fatalf("%s gate_up_swiglu_mma parity exceeded 5e-2 (%dx%d B=%d): maxAbs=%.4e maxRel=%.4e", label, rows, cols, batch, maxAbsU, maxRelU)
		}
	}

	for _, b := range []int{1, 8, 13, 16, 32} {
		checkParity("aligned", runner, 128, 256, b)
	}
	checkParity("odd", runner, 131, 200, 13)
	checkParity("tiny", runner, 17, 65, 3)

	// 2. Microbench on real Glimmer 1.5 dimensions (6656x6656 GEMM, 19968x6656 fused Gate+Up).
	for _, b := range []int{8, 32} {
		mr, mc := 6656, 6656
		mw, ms, _ := gmTestPackNVFP4(rng, mr, mc)
		mx := make([]uint16, b*mc)
		for i := range mx {
			mx[i] = gmTestF32ToF16(float32(rng.NormFloat64() * 0.25))
		}
		const iters = 64
		_, dur, err := runner.RunGemm(mw, ms, mx, mr, mc, b, iters)
		if err != nil {
			t.Fatalf("RunGemm bench B=%d: %v", b, err)
		}
		avgMS := dur.Seconds() * 1000.0 / iters
		wtBytes := float64(len(mw) + len(ms))
		wtGBs := wtBytes / (dur.Seconds() / iters) / 1e9
		tokEqGBs := wtGBs * float64(b)
		t.Logf("BENCH gemm_mma       %dx%d B=%2d: %.3f ms | wt %.1f GB/s | tok-eq %.1f GB/s", mr, mc, b, avgMS, wtGBs, tokEqGBs)
	}
	for _, b := range []int{8, 32} {
		mr, mc := 19968, 6656
		gw, gs, _ := gmTestPackNVFP4(rng, mr, mc)
		uw, us, _ := gmTestPackNVFP4(rng, mr, mc)
		mx := make([]uint16, b*mc)
		for i := range mx {
			mx[i] = gmTestF32ToF16(float32(rng.NormFloat64() * 0.25))
		}
		const iters = 32
		_, dur, err := runner.RunGateUp(gw, gs, uw, us, mx, mr, mc, b, iters)
		if err != nil {
			t.Fatalf("RunGateUp bench B=%d: %v", b, err)
		}
		avgMS := dur.Seconds() * 1000.0 / iters
		wtBytes := float64(len(gw) + len(gs) + len(uw) + len(us))
		wtGBs := wtBytes / (dur.Seconds() / iters) / 1e9
		tokEqGBs := wtGBs * float64(b)
		t.Logf("BENCH gate_up_swiglu %dx%d B=%2d: %.3f ms | wt %.1f GB/s | tok-eq %.1f GB/s", mr, mc, b, avgMS, wtGBs, tokEqGBs)
	}
}
