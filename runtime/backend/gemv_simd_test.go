package backend

import (
	"math"
	"math/rand"
	"sync"
	"testing"
)

func cosineSimilarityF32(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		fa, fb := float64(a[i]), float64(b[i])
		dot += fa * fb
		na += fa * fa
		nb += fb * fb
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

func relL2ErrorF32(got, want []float32) float64 {
	var num, den float64
	for i := range want {
		d := float64(got[i] - want[i])
		num += d * d
		den += float64(want[i]) * float64(want[i])
	}
	if den == 0 {
		return math.Sqrt(num)
	}
	return math.Sqrt(num) / math.Sqrt(den)
}

func TestGemvSIMD_AsymmetricSignsAndEdgeShapes(t *testing.T) {
	t.Logf("SIMD backend: %s", SIMDAccelerationInfo())

	// 1. Explicit asymmetric sign sanity for Q4 (q in [-7..+7], nibble = q+8 in [1..15]).
	for _, rows := range []int{1, 2, 3, 7, 65, 129} {
		cols := 128
		groups := cols / 64
		bytesPerRow := cols / 2
		q4 := make([]byte, rows*bytesPerRow)
		scales := make([]float32, rows*groups)
		bias := make([]float32, rows)
		x := make([]float32, cols)

		for r := 0; r < rows; r++ {
			bias[r] = float32(r)*0.05 - 0.3
			for g := 0; g < groups; g++ {
				if (r+g)%11 == 5 {
					scales[r*groups+g] = 0 // explicit zero-scale group check
				} else {
					scales[r*groups+g] = 0.03 * float32(1+(r+g)%5)
				}
			}
			for k := 0; k < bytesPerRow; k++ {
				// Mix +7 (15), -7 (1), 0 (8), +3 (11), -5 (3) across even/odd nibbles.
				lo := byte(((k*3 + r) % 15) + 1)
				hi := byte(((k*5 + r*2) % 15) + 1)
				if r == 0 {
					lo, hi = 15, 1 // extreme +7 / -7 asymmetric check
				}
				q4[r*bytesPerRow+k] = (lo & 0x0f) | (hi << 4)
			}
		}
		for c := 0; c < cols; c++ {
			if c%2 == 0 {
				x[c] = -1.75 * float32(1+c%7)
			} else {
				x[c] = 1.25 * float32(1+c%5)
			}
		}

		want := make([]float32, rows)
		got := make([]float32, rows)
		matVecQ4Scalar(want, q4, scales, x, bias, rows, cols, 64)
		MatVecQ4(got, q4, scales, x, bias, rows, cols, 64)

		cos := cosineSimilarityF32(got, want)
		rel := relL2ErrorF32(got, want)
		if cos < 0.9995 || rel >= 0.02 {
			t.Fatalf("Q4 rows=%d cols=%d parity failed: cos=%.6f rel=%.6f got[0]=%g want[0]=%g",
				rows, cols, cos, rel, got[0], want[0])
		}
	}

	// 2. Explicit asymmetric sign sanity for Q8 (q in [-127..+127]).
	for _, rows := range []int{1, 2, 3, 7, 65, 129} {
		cols := 192
		groups := cols / 64
		q8 := make([]int8, rows*cols)
		scales := make([]float32, rows*groups)
		bias := make([]float32, rows)
		x := make([]float32, cols)

		for r := 0; r < rows; r++ {
			bias[r] = float32(r)*0.02 - 0.1
			for g := 0; g < groups; g++ {
				if (r+g)%9 == 4 {
					scales[r*groups+g] = 0
				} else {
					scales[r*groups+g] = 0.01 * float32(1+(r+g)%7)
				}
			}
			for c := 0; c < cols; c++ {
				v := ((c*13 + r*7) % 255) - 127
				if r == 0 && c < 64 {
					if c%2 == 0 {
						v = -127
					} else {
						v = 127
					}
				}
				q8[r*cols+c] = int8(v)
			}
		}
		for c := 0; c < cols; c++ {
			x[c] = float32(math.Sin(float64(c)*0.17))*3.5 - 0.8
		}

		want := make([]float32, rows)
		got := make([]float32, rows)
		matVecQ8Scalar(want, q8, scales, x, bias, rows, cols, 64)
		MatVecQ8(got, q8, scales, x, bias, rows, cols, 64)

		cos := cosineSimilarityF32(got, want)
		rel := relL2ErrorF32(got, want)
		if cos < 0.9999 || rel >= 0.015 {
			t.Fatalf("Q8 rows=%d cols=%d parity failed: cos=%.6f rel=%.6f got[0]=%g want[0]=%g",
				rows, cols, cos, rel, got[0], want[0])
		}
	}
}

func TestGemvSIMD_F32Q8Q4ParityAllShapes(t *testing.T) {
	rng := rand.New(rand.NewSource(42))

	// F32 across small, non-multiple-of-8, and parallel sizes.
	for _, shape := range [][2]int{{1, 1}, {3, 7}, {4, 8}, {7, 31}, {17, 65}, {64, 384}, {257, 1280}} {
		rows, cols := shape[0], shape[1]
		w := make([]float32, rows*cols)
		x := make([]float32, cols)
		bias := make([]float32, rows)
		for i := range w {
			w[i] = float32(rng.NormFloat64() * 0.25)
		}
		for i := range x {
			x[i] = float32(rng.NormFloat64() * 0.5)
		}
		for i := range bias {
			bias[i] = float32(rng.NormFloat64() * 0.1)
		}
		want := make([]float32, rows)
		got := make([]float32, rows)
		matVecF32ScalarRange(want, w, x, bias, 0, rows, cols)
		MatVecF32(got, w, x, bias, rows, cols)
		var maxDiff float64
		for i := range want {
			d := math.Abs(float64(got[i] - want[i]))
			if d > maxDiff {
				maxDiff = d
			}
		}
		if maxDiff > 1e-4 {
			t.Fatalf("F32 shape %dx%d maxAbsDiff=%g > 1e-4", rows, cols, maxDiff)
		}
	}

	// Q4 & Q8 large parallel shapes (including Eos hidden/inter sizes and odd tail rows).
	for _, shape := range [][2]int{{65, 64}, {129, 384}, {513, 1280}} {
		rows, cols := shape[0], shape[1]
		gs := 64
		groups := cols / gs
		w := make([]float32, rows*cols)
		x := make([]float32, cols)
		bias := make([]float32, rows)
		for i := range w {
			w[i] = float32(rng.NormFloat64() * 0.2)
		}
		for i := range x {
			x[i] = float32(rng.NormFloat64() * 0.7)
		}
		for i := range bias {
			bias[i] = float32(rng.NormFloat64() * 0.05)
		}

		// Quantize Q8
		q8 := make([]int8, rows*cols)
		s8 := make([]float32, rows*groups)
		// Quantize Q4
		q4 := make([]byte, rows*(cols/2))
		s4 := make([]float32, rows*groups)
		for r := 0; r < rows; r++ {
			for g := 0; g < groups; g++ {
				var mAbs float32
				for c := 0; c < gs; c++ {
					v := w[r*cols+g*gs+c]
					if v < 0 {
						v = -v
					}
					if v > mAbs {
						mAbs = v
					}
				}
				sc8 := mAbs / 127.0
				sc4 := mAbs / 7.0
				s8[r*groups+g] = sc8
				s4[r*groups+g] = sc4
				for c := 0; c < gs; c++ {
					val := w[r*cols+g*gs+c]
					if sc8 > 0 {
						q8[r*cols+g*gs+c] = clampInt8Sym(float64(val / sc8))
					}
					nib := 8
					if sc4 > 0 {
						q := int(math.Round(float64(val / sc4)))
						if q > 7 {
							q = 7
						} else if q < -7 {
							q = -7
						}
						nib = q + 8
					}
					bIdx := r*(cols/2) + (g*gs+c)/2
					if c%2 == 0 {
						q4[bIdx] = (q4[bIdx] & 0xf0) | (byte(nib) & 0x0f)
					} else {
						q4[bIdx] = (q4[bIdx] & 0x0f) | (byte(nib) << 4)
					}
				}
			}
		}

		want8 := make([]float32, rows)
		got8 := make([]float32, rows)
		matVecQ8Scalar(want8, q8, s8, x, bias, rows, cols, gs)
		MatVecQ8(got8, q8, s8, x, bias, rows, cols, gs)
		if cos := cosineSimilarityF32(got8, want8); cos < 0.9999 {
			t.Fatalf("Q8 %dx%d cos=%.6f < 0.9999", rows, cols, cos)
		}

		want4 := make([]float32, rows)
		got4 := make([]float32, rows)
		matVecQ4Scalar(want4, q4, s4, x, bias, rows, cols, gs)
		MatVecQ4(got4, q4, s4, x, bias, rows, cols, gs)
		if cos := cosineSimilarityF32(got4, want4); cos < 0.9995 {
			t.Fatalf("Q4 %dx%d cos=%.6f < 0.9995", rows, cols, cos)
		}
	}
}

func TestGemvSIMD_Q4Q8Subrange(t *testing.T) {
	const rows, cols, gs = 5, 128, 64
	groups := cols / gs
	x := make([]float32, cols)
	for i := range x {
		x[i] = float32(i%17-8) * 0.37
	}
	bias := make([]float32, rows)
	for i := range bias {
		bias[i] = float32(i) * 0.1
	}
	q4 := make([]byte, rows*(cols/2))
	s4 := make([]float32, rows*groups)
	q8 := make([]int8, rows*cols)
	s8 := make([]float32, rows*groups)
	for i := range q4 {
		q4[i] = byte((i*37 + 19) & 0xff)
	}
	for i := range q8 {
		q8[i] = int8(i%255 - 127)
	}
	for i := range s4 {
		s4[i] = float32(i%4+1) * 0.02
		s8[i] = float32(i%5+1) * 0.003
	}
	var q4x q4QuantScratch
	quantizeXForQ4(x, gs, &q4x)
	var q8x q8QuantScratch
	quantizeXForQ8(x, gs, &q8x)
	x4 := make([]float32, cols)
	x8 := make([]float32, cols)
	for g := 0; g < groups; g++ {
		for k := 0; k < gs/2; k++ {
			x4[g*gs+2*k] = float32(q4x.xEven[g*(gs/2)+k]) * q4x.xScales[g]
			x4[g*gs+2*k+1] = float32(q4x.xOdd[g*(gs/2)+k]) * q4x.xScales[g]
		}
		for k := 0; k < gs; k++ {
			x8[g*gs+k] = float32(q8x.xq[g*gs+k]) * q8x.xScales[g]
		}
	}
	want4, got4 := make([]float32, rows), make([]float32, rows)
	want8, got8 := make([]float32, rows), make([]float32, rows)
	matVecQ4Scalar(want4, q4, s4, x4, bias, rows, cols, gs)
	matVecQ8Scalar(want8, q8, s8, x8, bias, rows, cols, gs)
	for i := range got4 {
		got4[i], got8[i] = -999, -999
	}
	matVecQ4SIMDRange(got4, q4, s4, q4x.xEven, q4x.xOdd, q4x.xScales, q4x.xSums, bias, 1, 4, cols, gs)
	matVecQ8SIMDRange(got8, q8, s8, q8x.xq, q8x.xScales, bias, 1, 4, cols, gs)
	for r := 1; r < 4; r++ {
		if math.Abs(float64(got4[r]-want4[r])) > 1e-4 || math.Abs(float64(got8[r]-want8[r])) > 1e-4 {
			t.Fatalf("subrange row %d mismatch Q4 %g/%g Q8 %g/%g", r, got4[r], want4[r], got8[r], want8[r])
		}
	}
	if got4[0] != -999 || got4[4] != -999 || got8[0] != -999 || got8[4] != -999 {
		t.Fatal("subrange kernel modified rows outside requested range")
	}
}

func TestGemvSIMD_ConcurrentRace(t *testing.T) {
	rows, cols, gs := 256, 384, 64
	q4 := make([]byte, rows*(cols/2))
	for i := range q4 {
		q4[i] = byte(0x5A + (i % 0x33))
	}
	scales := make([]float32, rows*(cols/gs))
	for i := range scales {
		scales[i] = 0.02
	}
	x := make([]float32, cols)
	for i := range x {
		x[i] = float32(i%19) - 9.0
	}
	want := make([]float32, rows)
	MatVecQ4(want, q4, scales, x, nil, rows, cols, gs)

	var wg sync.WaitGroup
	for g := 0; g < 6; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			got := make([]float32, rows)
			for iter := 0; iter < 5; iter++ {
				MatVecQ4(got, q4, scales, x, nil, rows, cols, gs)
				if relL2ErrorF32(got, want) > 1e-6 {
					t.Errorf("concurrent Q4 mismatch")
					return
				}
			}
		}()
	}
	wg.Wait()
}

func BenchmarkMatVecF32_1280x3584(b *testing.B) {
	rows, cols := 3584, 1280
	w := make([]float32, rows*cols)
	x := make([]float32, cols)
	dst := make([]float32, rows)
	for i := range w {
		w[i] = float32((i%17)-8) * 0.01
	}
	for i := range x {
		x[i] = float32((i%13)-6) * 0.05
	}
	b.Run("SIMD", func(b *testing.B) {
		prev := SetGEMVScalarOverride(false)
		defer SetGEMVScalarOverride(prev)
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			MatVecF32(dst, w, x, nil, rows, cols)
		}
	})
	b.Run("Scalar", func(b *testing.B) {
		prev := SetGEMVScalarOverride(true)
		defer SetGEMVScalarOverride(prev)
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			MatVecF32(dst, w, x, nil, rows, cols)
		}
	})
}

func BenchmarkMatVecQ8_1280x3584(b *testing.B) {
	rows, cols, gs := 3584, 1280, 64
	q8 := make([]int8, rows*cols)
	scales := make([]float32, rows*(cols/gs))
	x := make([]float32, cols)
	dst := make([]float32, rows)
	for i := range q8 {
		q8[i] = int8((i % 251) - 125)
	}
	for i := range scales {
		scales[i] = 0.01
	}
	for i := range x {
		x[i] = float32((i%13)-6) * 0.05
	}
	b.Run("SIMD", func(b *testing.B) {
		prev := SetGEMVScalarOverride(false)
		defer SetGEMVScalarOverride(prev)
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			MatVecQ8(dst, q8, scales, x, nil, rows, cols, gs)
		}
	})
	b.Run("Scalar", func(b *testing.B) {
		prev := SetGEMVScalarOverride(true)
		defer SetGEMVScalarOverride(prev)
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			MatVecQ8(dst, q8, scales, x, nil, rows, cols, gs)
		}
	})
}

func BenchmarkMatVecQ4_1280x3584(b *testing.B) {
	rows, cols, gs := 3584, 1280, 64
	q4 := make([]byte, rows*(cols/2))
	scales := make([]float32, rows*(cols/gs))
	x := make([]float32, cols)
	dst := make([]float32, rows)
	for i := range q4 {
		q4[i] = byte(0x3C ^ (i & 0x77))
	}
	for i := range scales {
		scales[i] = 0.02
	}
	for i := range x {
		x[i] = float32((i%13)-6) * 0.05
	}
	b.Run("SIMD", func(b *testing.B) {
		prev := SetGEMVScalarOverride(false)
		defer SetGEMVScalarOverride(prev)
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			MatVecQ4(dst, q4, scales, x, nil, rows, cols, gs)
		}
	})
	b.Run("Scalar", func(b *testing.B) {
		prev := SetGEMVScalarOverride(true)
		defer SetGEMVScalarOverride(prev)
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			MatVecQ4(dst, q4, scales, x, nil, rows, cols, gs)
		}
	})
}
