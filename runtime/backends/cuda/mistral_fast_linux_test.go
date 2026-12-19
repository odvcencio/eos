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
			for b := 0; b < batch; b++ {
				for r := 0; r < shape.rows; r++ {
					var acc float64
					for c := 0; c < shape.cols; c++ {
						acc += w1Ref[r*shape.cols+c] * float64(x[b*shape.cols+c])
					}
					want := float32(acc * float64(mul))
					if d := math.Abs(float64(gotMM[b*shape.rows+r] - want)); d > 1e-4+1e-6*math.Abs(float64(want)) {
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
