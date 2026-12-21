//go:build linux && (amd64 || arm64)

package cuda

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"
	"time"
	"unsafe"
)

func mfE2M1(n byte) float64 {
	lut := [16]float64{0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6}
	return lut[n&15]
}

func mfScale(s byte, format int) float64 {
	if format == 3 {
		e := s >> 3
		m := s & 7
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

func mfPack(rng *rand.Rand, format, rows, cols int) (payload []byte, ref []float64) {
	ref = make([]float64, rows*cols)
	switch format {
	case 0:
		payload = make([]byte, rows*cols*4)
		for i := range ref {
			v := float32(rng.NormFloat64() * 0.5)
			ref[i] = float64(v)
			binary.LittleEndian.PutUint32(payload[i*4:], math.Float32bits(v))
		}
	case 1:
		payload = make([]byte, rows*cols*2)
		for i := range ref {
			v := float32(rng.NormFloat64() * 0.5)
			u := uint16(math.Float32bits(v) >> 16)
			ref[i] = float64(math.Float32frombits(uint32(u) << 16))
			binary.LittleEndian.PutUint16(payload[i*2:], u)
		}
	case 2:
		payload = make([]byte, rows*cols*2)
		for i := range ref {
			// Exact small half values (-4..4 step 0.5)
			v := float32(rng.Intn(17)-8) * 0.5
			ref[i] = float64(v)
			var h uint16
			if v != 0 {
				bits := math.Float32bits(v)
				sign := (bits >> 16) & 0x8000
				exp := int((bits>>23)&0xff) - 127 + 15
				mant := (bits >> 13) & 0x3ff
				h = uint16(sign | (uint32(exp) << 10) | mant)
			}
			binary.LittleEndian.PutUint16(payload[i*2:], h)
		}
	default:
		stride := (cols + 1) / 2
		shift := 4
		if format == 4 {
			shift = 5
		}
		sStride := 1 + ((cols - 1) >> shift)
		payload = make([]byte, rows*stride+rows*sStride)
		for r := 0; r < rows; r++ {
			for c := 0; c < stride; c++ {
				payload[r*stride+c] = byte(rng.Intn(256))
			}
			for g := 0; g < sStride; g++ {
				if format == 3 {
					if g < 8 {
						payload[rows*stride+r*sStride+g] = byte(g) // subnormals 0..7
					} else {
						payload[rows*stride+r*sStride+g] = byte(0x28 + rng.Intn(0x28))
					}
				} else {
					payload[rows*stride+r*sStride+g] = byte(0x78 + rng.Intn(10))
				}
			}
			for c := 0; c < cols; c++ {
				bv := payload[r*stride+c/2]
				nib := bv & 15
				if c&1 == 1 {
					nib = bv >> 4
				}
				ref[r*cols+c] = mfE2M1(nib) * mfScale(payload[rows*stride+r*sStride+(c>>shift)], format)
			}
		}
	}
	return payload, ref
}

func TestMistralFastParity(t *testing.T) {
	p, err := NewMistralProjector(0)
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer p.Close()

	rng := rand.New(rand.NewSource(123))
	for _, shape := range []struct{ rows, cols int }{{19, 91}, {128, 256}} {
		for _, format := range []int{0, 1, 2, 3, 4} {
			mul := float32(1.0)
			if format == 3 {
				mul = 0.75
			}
			w1Bytes, w1Ref := mfPack(rng, format, shape.rows, shape.cols)
			w3Bytes, w3Ref := mfPack(rng, format, shape.rows, shape.cols)
			h1, err := p.Upload(w1Bytes)
			if err != nil {
				t.Fatal(err)
			}
			h3, err := p.Upload(w3Bytes)
			if err != nil {
				t.Fatal(err)
			}
			batch := 8
			x := make([]float32, batch*shape.cols)
			for i := range x {
				x[i] = float32(rng.NormFloat64() * 0.4)
			}

			// 1. MatVec
			gotMV, err := p.MatVec(h1, format, shape.rows, shape.cols, 1, mul, x[:shape.cols])
			if err != nil {
				t.Fatalf("MatVec fmt=%d shape=%v: %v", format, shape, err)
			}
			for r := 0; r < shape.rows; r++ {
				var acc float64
				for c := 0; c < shape.cols; c++ {
					acc += w1Ref[r*shape.cols+c] * float64(x[c])
				}
				want := float32(acc * float64(mul))
				if d := math.Abs(float64(gotMV[r] - want)); d > 1e-4+1e-6*math.Abs(float64(want)) {
					t.Fatalf("MatVec fmt=%d shape=%v r=%d got=%g want=%g diff=%g", format, shape, r, gotMV[r], want, d)
				}
			}

			// 2. Fused GateUpSwiGLU
			gotGU, err := p.GateUpSwiGLU(h1, h3, format, shape.rows, shape.cols, mul, mul, x[:shape.cols])
			if err != nil {
				t.Fatalf("GateUpSwiGLU fmt=%d shape=%v: %v", format, shape, err)
			}
			for r := 0; r < shape.rows; r++ {
				var a1, a3 float64
				for c := 0; c < shape.cols; c++ {
					a1 += w1Ref[r*shape.cols+c] * float64(x[c])
					a3 += w3Ref[r*shape.cols+c] * float64(x[c])
				}
				g := a1 * float64(mul)
				u := a3 * float64(mul)
				want := float32((g / (1.0 + math.Exp(-g))) * u)
				if d := math.Abs(float64(gotGU[r] - want)); d > 1e-4+1e-5*math.Abs(float64(want)) {
					t.Fatalf("GateUpSwiGLU fmt=%d shape=%v r=%d got=%g want=%g diff=%g", format, shape, r, gotGU[r], want, d)
				}
			}

			// 3. Batched MatMul (batch=8)
			gotMM, err := p.MatMul(h1, format, shape.rows, shape.cols, batch, mul, x)
			if err != nil {
				t.Fatalf("MatMul fmt=%d shape=%v: %v", format, shape, err)
			}
			tolAbs, tolRel := 1e-4, 1e-6
			if format == 4 && shape.rows%16 == 0 && shape.cols%64 == 0 {
				// Tensor Core FP16 activation rounding vs FP64 reference (MXFP4 is TC-eligible at B=8).
				tolAbs, tolRel = 2e-2, 1.5e-2
			}
			for b := 0; b < batch; b++ {
				for r := 0; r < shape.rows; r++ {
					var acc float64
					for c := 0; c < shape.cols; c++ {
						acc += w1Ref[r*shape.cols+c] * float64(x[b*shape.cols+c])
					}
					want := float32(acc * float64(mul))
					if d := math.Abs(float64(gotMM[b*shape.rows+r] - want)); d > tolAbs+tolRel*math.Abs(float64(want)) {
						t.Fatalf("MatMul fmt=%d shape=%v b=%d r=%d got=%g want=%g diff=%g", format, shape, b, r, gotMM[b*shape.rows+r], want, d)
					}
				}
			}
			_ = p.Free(h1)
			_ = p.Free(h3)
		}
	}
}

func TestMistralFastBench(t *testing.T) {
	p, err := NewMistralProjector(0)
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer p.Close()

	rng := rand.New(rand.NewSource(7))
	for _, tc := range []struct {
		name              string
		format, rows, cols int
	}{
		{"NVFP4_Small4_2048x4096", 3, 2048, 4096},
		{"MXFP4_Nano_4096x768", 4, 4096, 768},
	} {
		w1, _ := mfPack(rng, tc.format, tc.rows, tc.cols)
		w3, _ := mfPack(rng, tc.format, tc.rows, tc.cols)
		h1, err := p.Upload(w1)
		if err != nil {
			t.Fatal(err)
		}
		h3, err := p.Upload(w3)
		if err != nil {
			t.Fatal(err)
		}
		x := make([]float32, 8*tc.cols)
		for i := range x {
			x[i] = float32(rng.NormFloat64() * 0.25)
		}
		k, err := p.fastKernelsLocked()
		if err != nil {
			t.Fatal(err)
		}
		b1, b3 := p.handles[h1], p.handles[h3]
		f, rr, cc, gg, bb := int32(tc.format), int32(tc.rows), int32(tc.cols), int32(1), int32(8)
		mul := float32(1.0)
		_ = p.r.withContext(func() error {
			_ = p.r.d.upload(p.x, unsafe.Pointer(&x[0]), uintptr(len(x)*4))
			var syncWord float32
			timeKernel := func(iters int, fn func() error) float64 {
				for i := 0; i < 10; i++ {
					_ = fn()
				}
				_ = p.r.d.download(unsafe.Pointer(&syncWord), p.y, 4)
				t0 := time.Now()
				for i := 0; i < iters; i++ {
					_ = fn()
				}
				_ = p.r.d.download(unsafe.Pointer(&syncWord), p.y, 4)
				return float64(time.Since(t0).Nanoseconds()) / float64(iters) / 1e6
			}
			mvMS := timeKernel(100, func() error {
				return p.r.gpuLaunch(p.kernel, (tc.rows+3)/4, 1, 128,
					unsafe.Pointer(&b1.ptr), unsafe.Pointer(&p.x), unsafe.Pointer(&p.y),
					unsafe.Pointer(&f), unsafe.Pointer(&rr), unsafe.Pointer(&cc), unsafe.Pointer(&gg), unsafe.Pointer(&mul))
			})
			guMS := timeKernel(100, func() error {
				return p.r.gpuLaunch(k.gateUp, (tc.rows+3)/4, 1, 128,
					unsafe.Pointer(&b1.ptr), unsafe.Pointer(&b3.ptr),
					unsafe.Pointer(&p.x), unsafe.Pointer(&p.y),
					unsafe.Pointer(&f), unsafe.Pointer(&rr), unsafe.Pointer(&cc), unsafe.Pointer(&mul), unsafe.Pointer(&mul))
			})
			mmMS := timeKernel(100, func() error {
				return p.r.gpuLaunch(k.gemm, (tc.rows+3)/4, 1, 128,
					unsafe.Pointer(&b1.ptr), unsafe.Pointer(&p.x), unsafe.Pointer(&p.y),
					unsafe.Pointer(&f), unsafe.Pointer(&rr), unsafe.Pointer(&cc), unsafe.Pointer(&bb), unsafe.Pointer(&mul))
			})
			bytes1 := float64(len(w1))
			t.Logf("%s: MatVec=%.4f ms (%.1f GB/s) | GateUpSwiGLU=%.4f ms (%.1f GB/s) | MatMul(B=8)=%.4f ms (%.1f tok-equiv GB/s)",
				tc.name,
				mvMS, bytes1/(mvMS*1e6),
				guMS, (2*bytes1)/(guMS*1e6),
				mmMS, (8*bytes1)/(mmMS*1e6))
			return nil
		})
		_ = p.Free(h1)
		_ = p.Free(h3)
	}
}

func TestMistralTensorCoreParityAndBench(t *testing.T) {
	p, err := NewMistralProjector(0)
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer p.Close()

	rng := rand.New(rand.NewSource(2026))
	if err := p.r.withContext(func() error {
		if _, ok := p.mistralTCKernelsLocked(); !ok {
			t.Fatalf("TC kernels unavailable on sm_%d%d (must compile via NVRTC)", p.r.smMajor, p.r.smMinor)
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	// Verify tightened dense TC eligibility gate: BF16/FP16/NVFP4 require B>=16, MXFP4 allows B>=8.
	t.Setenv("EOS_MISTRAL_NO_TC", "0")
	for _, fmtID := range []int{1, 2, 3} {
		if mistralTCEligible(fmtID, 128, 256, 8) {
			t.Fatalf("fmt=%d must not be TC-eligible at batch=8", fmtID)
		}
		if mistralTCEligible(fmtID, 128, 256, 15) {
			t.Fatalf("fmt=%d must not be TC-eligible at batch=15", fmtID)
		}
		if !mistralTCEligible(fmtID, 128, 256, 16) {
			t.Fatalf("fmt=%d must be TC-eligible at batch=16", fmtID)
		}
	}
	if mistralTCEligible(4, 128, 256, 7) {
		t.Fatal("MXFP4 (fmt=4) must not be TC-eligible at batch=7")
	}
	if !mistralTCEligible(4, 128, 256, 8) {
		t.Fatal("MXFP4 (fmt=4) must be TC-eligible at batch=8")
	}

	// Verify parity across odd aligned shapes and batches 8, 16, 64 for BF16/FP16/NVFP4/MXFP4.
	for _, shape := range []struct{ rows, cols int }{{16, 64}, {48, 128}, {128, 256}} {
		for _, format := range []int{1, 2, 3, 4} {
			mul := float32(1.0)
			if format == 3 {
				mul = 0.75
			}
			wBytes, wRef := mfPack(rng, format, shape.rows, shape.cols)
			hw, err := p.Upload(wBytes)
			if err != nil {
				t.Fatal(err)
			}
			for _, batch := range []int{8, 16, 64} {
				x := make([]float32, batch*shape.cols)
				for i := range x {
					x[i] = float32(rng.NormFloat64() * 0.4)
				}
				t.Setenv("EOS_MISTRAL_NO_TC", "0")
				gotTC, err := p.MatMul(hw, format, shape.rows, shape.cols, batch, mul, x)
				if err != nil {
					t.Fatalf("TC MatMul fmt=%d shape=%v B=%d: %v", format, shape, batch, err)
				}
				t.Setenv("EOS_MISTRAL_NO_TC", "1")
				gotRef, err := p.MatMul(hw, format, shape.rows, shape.cols, batch, mul, x)
				if err != nil {
					t.Fatalf("Ref MatMul fmt=%d shape=%v B=%d: %v", format, shape, batch, err)
				}
				var maxAbs, maxRel float64
				for b := 0; b < batch; b++ {
					for r := 0; r < shape.rows; r++ {
						var acc float64
						for c := 0; c < shape.cols; c++ {
							acc += wRef[r*shape.cols+c] * float64(x[b*shape.cols+c])
						}
						want := float64(float32(acc * float64(mul)))
						d := math.Abs(float64(gotTC[b*shape.rows+r]) - want)
						if d > maxAbs {
							maxAbs = d
						}
						if math.Abs(want) > 1e-2 {
							if rel := d / math.Abs(want); rel > maxRel {
								maxRel = rel
							}
						}
						tol := 2e-2 + 1.5e-2*math.Abs(want)
						if format == 1 {
							tol = 5e-2 + 2e-2*math.Abs(want)
						}
						if d > tol {
							t.Fatalf("TC parity fmt=%d shape=%v B=%d b=%d r=%d got=%g ref=%g want=%g diff=%g",
								format, shape, batch, b, r, gotTC[b*shape.rows+r], gotRef[b*shape.rows+r], want, d)
						}
					}
				}
				t.Logf("TC parity fmt=%d shape=%dx%d B=%d maxAbs=%.5f maxRel=%.5f", format, shape.rows, shape.cols, batch, maxAbs, maxRel)
			}
			_ = p.Free(hw)
		}
	}

	// Verify odd non-TC-eligible shape still uses fallback cleanly.
	t.Setenv("EOS_MISTRAL_NO_TC", "0")
	wOdd, wOddRef := mfPack(rng, 3, 19, 91)
	hOdd, err := p.Upload(wOdd)
	if err != nil {
		t.Fatal(err)
	}
	xOdd := make([]float32, 16*91)
	for i := range xOdd {
		xOdd[i] = float32(rng.NormFloat64() * 0.4)
	}
	gotOdd, err := p.MatMul(hOdd, 3, 19, 91, 16, 0.75, xOdd)
	if err != nil {
		t.Fatalf("odd fallback MatMul: %v", err)
	}
	for b := 0; b < 16; b++ {
		for r := 0; r < 19; r++ {
			var acc float64
			for c := 0; c < 91; c++ {
				acc += wOddRef[r*91+c] * float64(xOdd[b*91+c])
			}
			want := float32(acc * 0.75)
			if d := math.Abs(float64(gotOdd[b*19+r] - want)); d > 1e-4+1e-5*math.Abs(float64(want)) {
				t.Fatalf("odd fallback mismatch b=%d r=%d got=%g want=%g", b, r, gotOdd[b*19+r], want)
			}
		}
	}
	_ = p.Free(hOdd)

	// RTX 5070 Ti before (scalar eos_mistral_gemm) vs after (Tensor Core MMA) benchmarks at B=8,16,64.
	for _, tc := range []struct {
		name               string
		format, rows, cols int
	}{
		{"FP16_2048x4096", 2, 2048, 4096},
		{"BF16_2048x4096", 1, 2048, 4096},
		{"NVFP4_2048x4096", 3, 2048, 4096},
		{"MXFP4_4096x768", 4, 4096, 768},
	} {
		w, _ := mfPack(rng, tc.format, tc.rows, tc.cols)
		hw, err := p.Upload(w)
		if err != nil {
			t.Fatal(err)
		}
		bPtr := p.handles[hw].ptr
		var kFast mistralFastKernels
		var kTC mistralTCKernels
		if err := p.r.withContext(func() error {
			var kerr error
			kFast, kerr = p.fastKernelsLocked()
			if kerr != nil {
				return kerr
			}
			var ok bool
			kTC, ok = p.mistralTCKernelsLocked()
			if !ok {
				t.Fatalf("TC kernels unavailable on sm_%d%d", p.r.smMajor, p.r.smMinor)
			}
			return nil
		}); err != nil {
			t.Fatal(err)
		}
		for _, batch := range []int{8, 16, 64} {
			x := make([]float32, batch*tc.cols)
			for i := range x {
				x[i] = float32(rng.NormFloat64() * 0.25)
			}
			xBytes := len(x) * 4
			yBytes := batch * tc.rows * 4
			xhBytes := batch * tc.cols * 2
			mul := float32(1.0)
			_ = p.r.withContext(func() error {
				xPtr, yPtr, serr := p.ensureFastScratchLocked(xBytes, yBytes)
				if serr != nil {
					t.Fatal(serr)
				}
				xhPtr, xerr := p.mistralTCXHScratchLocked(xhBytes)
				if xerr != nil {
					t.Fatal(xerr)
				}
				_ = p.r.d.upload(xPtr, unsafe.Pointer(&x[0]), uintptr(xBytes))
				var syncWord float32
				timeFn := func(iters int, fn func() error) float64 {
					for i := 0; i < 20; i++ {
						if e := fn(); e != nil {
							t.Fatal(e)
						}
					}
					_ = p.r.d.download(unsafe.Pointer(&syncWord), yPtr, 4)
					t0 := time.Now()
					for i := 0; i < iters; i++ {
						if e := fn(); e != nil {
							t.Fatal(e)
						}
					}
					_ = p.r.d.download(unsafe.Pointer(&syncWord), yPtr, 4)
					return float64(time.Since(t0).Nanoseconds()) / float64(iters) / 1e6
				}
				f, rr, cc, bb := int32(tc.format), int32(tc.rows), int32(tc.cols), int32(batch)
				baseMS := timeFn(100, func() error {
					return p.r.gpuLaunch(kFast.gemm, (tc.rows+3)/4, (batch+7)/8, 128,
						unsafe.Pointer(&bPtr), unsafe.Pointer(&xPtr), unsafe.Pointer(&yPtr),
						unsafe.Pointer(&f), unsafe.Pointer(&rr), unsafe.Pointer(&cc), unsafe.Pointer(&bb), unsafe.Pointer(&mul))
				})
				tcMS := timeFn(100, func() error {
					return p.launchMistralTCLocked(kTC, bPtr, xPtr, yPtr, xhPtr, tc.format, tc.rows, tc.cols, batch, mul)
				})
				flops := 2.0 * float64(batch) * float64(tc.rows) * float64(tc.cols)
				t.Logf("%s B=%2d: base=%.4f ms (%.2f TF/s) | TC=%.4f ms (%.2f TF/s) | speedup=%.2fx",
					tc.name, batch, baseMS, flops/(baseMS*1e9), tcMS, flops/(tcMS*1e9), baseMS/tcMS)
				return nil
			})
		}
		_ = p.Free(hw)
	}
}
