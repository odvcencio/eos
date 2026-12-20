//go:build darwin && cgo

package metal

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"
	"time"
)

func mfMetalE2M1(n byte) float64 {
	lut := [16]float64{0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6}
	return lut[n&15]
}

func mfMetalScale(s byte, format int) float64 {
	if format == 3 {
		e, m := s>>3, s&7
		if e == 0 {
			return float64(m) * 0.001953125
		}
		return (1.0 + float64(m)*0.125) * math.Ldexp(1.0, int(e)-7)
	}
	if s == 0 {
		return math.Ldexp(1.0, -126)
	}
	return math.Ldexp(1.0, int(s)-127)
}

func mfMetalPack(rng *rand.Rand, format, rows, cols int) ([]byte, []float64) {
	ref := make([]float64, rows*cols)
	if format == 0 {
		p := make([]byte, rows*cols*4)
		for i := range ref {
			v := float32(rng.NormFloat64() * 0.5)
			ref[i] = float64(v)
			binary.LittleEndian.PutUint32(p[i*4:], math.Float32bits(v))
		}
		return p, ref
	}
	stride := (cols + 1) / 2
	shift := 4
	if format == 4 {
		shift = 5
	}
	sStride := 1 + ((cols - 1) >> shift)
	p := make([]byte, rows*stride+rows*sStride)
	for r := 0; r < rows; r++ {
		for c := 0; c < stride; c++ {
			p[r*stride+c] = byte(rng.Intn(256))
		}
		for g := 0; g < sStride; g++ {
			if format == 3 {
				if g < 8 {
					p[rows*stride+r*sStride+g] = byte(g)
				} else {
					p[rows*stride+r*sStride+g] = byte(0x28 + rng.Intn(0x28))
				}
			} else {
				p[rows*stride+r*sStride+g] = byte(0x78 + rng.Intn(10))
			}
		}
		for c := 0; c < cols; c++ {
			bv := p[r*stride+c/2]
			nib := bv & 15
			if c&1 == 1 {
				nib = bv >> 4
			}
			ref[r*cols+c] = mfMetalE2M1(nib) * mfMetalScale(p[rows*stride+r*sStride+(c>>shift)], format)
		}
	}
	return p, ref
}

func TestMistralMetalFastParityAndBench(t *testing.T) {
	p, err := NewMistralProjector(0)
	if err != nil {
		t.Skipf("Metal unavailable: %v", err)
	}
	defer p.Close()
	rng := rand.New(rand.NewSource(42))
	for _, format := range []int{3, 4} {
		rows, cols, batch := 128, 256, 8
		mul := float32(1.0)
		if format == 3 {
			mul = 0.75
		}
		w1, w1r := mfMetalPack(rng, format, rows, cols)
		w3, w3r := mfMetalPack(rng, format, rows, cols)
		h1, err := p.Upload(w1)
		if err != nil {
			t.Fatal(err)
		}
		h3, err := p.Upload(w3)
		if err != nil {
			t.Fatal(err)
		}
		x := make([]float32, batch*cols)
		for i := range x {
			x[i] = float32(rng.NormFloat64() * 0.4)
		}
		gu, err := p.GateUpSwiGLU(h1, h3, format, rows, cols, mul, mul, x[:cols])
		if err != nil {
			t.Fatalf("GateUpSwiGLU fmt=%d: %v", format, err)
		}
		for r := 0; r < rows; r++ {
			var a1, a3 float64
			for c := 0; c < cols; c++ {
				a1 += w1r[r*cols+c] * float64(x[c])
				a3 += w3r[r*cols+c] * float64(x[c])
			}
			g, u := a1*float64(mul), a3*float64(mul)
			want := float32((g / (1 + math.Exp(-g))) * u)
			if d := math.Abs(float64(gu[r] - want)); d > 1e-4+1e-5*math.Abs(float64(want)) {
				t.Fatalf("GateUpSwiGLU fmt=%d r=%d got=%g want=%g", format, r, gu[r], want)
			}
		}
		mm, err := p.MatMul(h1, format, rows, cols, batch, mul, x)
		if err != nil {
			t.Fatalf("MatMul fmt=%d: %v", format, err)
		}
		for b := 0; b < batch; b++ {
			for r := 0; r < rows; r++ {
				var acc float64
				for c := 0; c < cols; c++ {
					acc += w1r[r*cols+c] * float64(x[b*cols+c])
				}
				want := float32(acc * float64(mul))
				if d := math.Abs(float64(mm[b*rows+r] - want)); d > 1e-4+1e-5*math.Abs(float64(want)) {
					t.Fatalf("MatMul fmt=%d b=%d r=%d got=%g want=%g", format, b, r, mm[b*rows+r], want)
				}
			}
		}
		for _, mmaB := range []int{8, 16} {
			xm := make([]float32, mmaB*cols)
			for i := range xm {
				xm[i] = float32(rng.NormFloat64() * 0.4)
			}
			mma, merr := p.MatMulMMA(h1, format, rows, cols, mmaB, mul, xm)
			if merr != nil {
				t.Fatalf("MatMulMMA fmt=%d B=%d: %v", format, mmaB, merr)
			}
			var maxRel float64
			for b := 0; b < mmaB; b++ {
				for r := 0; r < rows; r++ {
					var acc float64
					for c := 0; c < cols; c++ {
						acc += w1r[r*cols+c] * float64(xm[b*cols+c])
					}
					want := float32(acc * float64(mul))
					tol := 5e-2 + 1.5e-2*math.Abs(float64(want))
					if d := math.Abs(float64(mma[b*rows+r] - want)); d > tol {
						t.Fatalf("MatMulMMA fmt=%d B=%d b=%d r=%d got=%g want=%g (diff=%g > %g)",
							format, mmaB, b, r, mma[b*rows+r], want, d, tol)
					} else if math.Abs(float64(want)) > 1e-2 {
						if rel := d / math.Abs(float64(want)); rel > maxRel {
							maxRel = rel
						}
					}
				}
			}
			t.Logf("MatMulMMA parity fmt=%d B=%d OK (maxRel=%.4f)", format, mmaB, maxRel)
		}
		_ = p.Free(h1)
		_ = p.Free(h3)
	}

	for _, tc := range []struct {
		name               string
		format, rows, cols int
	}{
		{"NVFP4_Small4_2048x4096", 3, 2048, 4096},
		{"MXFP4_Nano_4096x768", 4, 4096, 768},
	} {
		w1, _ := mfMetalPack(rng, tc.format, tc.rows, tc.cols)
		w3, _ := mfMetalPack(rng, tc.format, tc.rows, tc.cols)
		h1, _ := p.Upload(w1)
		h3, _ := p.Upload(w3)
		x := make([]float32, 32*tc.cols)
		// Warmup
		_, _ = p.MatVec(h1, tc.format, tc.rows, tc.cols, 1, 1, x[:tc.cols])
		_, _ = p.GateUpSwiGLU(h1, h3, tc.format, tc.rows, tc.cols, 1, 1, x[:tc.cols])
		_, _ = p.MatMul(h1, tc.format, tc.rows, tc.cols, 8, 1, x[:8*tc.cols])
		_, _ = p.MatMulMMA(h1, tc.format, tc.rows, tc.cols, 32, 1, x)

		t0 := time.Now()
		for i := 0; i < 20; i++ {
			_, _ = p.MatVec(h1, tc.format, tc.rows, tc.cols, 1, 1, x[:tc.cols])
		}
		mvMS := float64(time.Since(t0).Nanoseconds()) / 20.0 / 1e6
		t1 := time.Now()
		for i := 0; i < 20; i++ {
			_, _ = p.GateUpSwiGLU(h1, h3, tc.format, tc.rows, tc.cols, 1, 1, x[:tc.cols])
		}
		guMS := float64(time.Since(t1).Nanoseconds()) / 20.0 / 1e6
		t2 := time.Now()
		for i := 0; i < 20; i++ {
			_, _ = p.MatMul(h1, tc.format, tc.rows, tc.cols, 8, 1, x[:8*tc.cols])
		}
		mmMS := float64(time.Since(t2).Nanoseconds()) / 20.0 / 1e6

		// True GPU execution bandwidth (batched in 1 MTLCommandBuffer, free of per-call host sync overhead).
		mvGPU, _ := p.benchGPUKindMS(0, h1, h3, tc.format, tc.rows, tc.cols, 1, 1, 40)
		guGPU, _ := p.benchGPUKindMS(1, h1, h3, tc.format, tc.rows, tc.cols, 1, 1, 40)
		mmGPU, _ := p.benchGPUKindMS(2, h1, h3, tc.format, tc.rows, tc.cols, 8, 1, 40)
		mma8GPU, _ := p.benchGPUKindMS(3, h1, h3, tc.format, tc.rows, tc.cols, 8, 1, 40)
		mma32GPU, _ := p.benchGPUKindMS(3, h1, h3, tc.format, tc.rows, tc.cols, 32, 1, 40)

		b1 := float64(len(w1))
		t.Logf("%s [sync]: MatVec=%.3f ms (%.1f GB/s) | GateUpSwiGLU=%.3f ms (%.1f GB/s) | MatMul(B=8)=%.3f ms (%.1f tok-eq GB/s)",
			tc.name, mvMS, b1/(mvMS*1e6), guMS, 2*b1/(guMS*1e6), mmMS, 8*b1/(mmMS*1e6))
		t.Logf("%s [gpu ]: MatVec=%.3f ms (%.1f GB/s) | GateUpSwiGLU=%.3f ms (%.1f GB/s) | MatMul(B=8)=%.3f ms (%.1f tok-eq GB/s) | MMA(B=8)=%.3f ms (%.1f tok-eq GB/s) | MMA(B=32)=%.3f ms (%.1f tok-eq GB/s)",
			tc.name, mvGPU, b1/(mvGPU*1e6), guGPU, 2*b1/(guGPU*1e6), mmGPU, 8*b1/(mmGPU*1e6), mma8GPU, 8*b1/(mma8GPU*1e6), mma32GPU, 32*b1/(mma32GPU*1e6))
		_ = p.Free(h1)
		_ = p.Free(h3)
	}
}
