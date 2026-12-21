//go:build (linux || windows) && cgo

package vulkan

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"
)

var testE2M1LUT = [16]float32{
	0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
	-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
}

func testDecodeUE4M3(raw byte) float32 {
	b := uint32(raw & 0x7f)
	if b == 0x7f {
		return 0
	}
	e := b >> 3
	if e == 0 {
		return float32(b) * (1.0 / 512.0) // exact pow2(-9) subnormal
	}
	return math.Float32frombits(((e + 120) << 23) | ((b & 7) << 20))
}

func testFloat32ToFP16Bits(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := (bits >> 16) & 0x8000
	exp := int((bits>>23)&0xff) - 127 + 15
	mant := bits & 0x007fffff
	if exp <= 0 {
		if exp < -10 {
			return uint16(sign)
		}
		mant = (mant | 0x00800000) >> uint(1-exp)
		return uint16(sign | (mant+0x1000)>>13)
	}
	if exp >= 31 {
		return uint16(sign | 0x7c00)
	}
	return uint16(sign | (uint32(exp) << 10) | ((mant + 0x1000) >> 13))
}

func testFP16BitsToFloat32(h uint16) float32 {
	sign := uint32(h>>15) & 1
	exp := uint32(h>>10) & 0x1f
	mant := uint32(h) & 0x3ff
	if exp == 0 {
		if mant == 0 {
			return math.Float32frombits(sign << 31)
		}
		e := int32(-14)
		for (mant & 0x400) == 0 {
			mant <<= 1
			e--
		}
		mant &= 0x3ff
		return math.Float32frombits((sign << 31) | (uint32(e+127) << 23) | (mant << 13))
	}
	if exp == 31 {
		return math.Float32frombits((sign << 31) | 0x7f800000 | (mant << 13))
	}
	return math.Float32frombits((sign << 31) | ((exp + 112) << 23) | (mant << 13))
}

func makeRandomNVFP4(rng *rand.Rand, rows, cols int) (codes, scales []byte, scale2 float32, x []float32) {
	groups := cols / 16
	codes = make([]byte, rows*(cols/2))
	scales = make([]byte, rows*groups)
	for i := range codes {
		codes[i] = byte(rng.Intn(256))
	}
	for i := range scales {
		// Deliberately include subnormals (0x01..0x07), normals, and NaN sentinel (0x7f)
		switch i % 19 {
		case 0:
			scales[i] = byte(rng.Intn(7) + 1) // subnormal pow2(-9)
		case 1:
			scales[i] = 0x7f // NaN sentinel -> 0.0
		default:
			scales[i] = byte(0x08 + rng.Intn(0x40)) // normal UE4M3 range
		}
	}
	scale2 = 0.03125
	return codes, scales, scale2, nil
}

func refNVFP4Linear(codes, scales []byte, scale2 float32, x []float32, rows, cols, batch int) []float32 {
	groups := cols / 16
	out := make([]float32, batch*rows)
	for t := range batch {
		for r := range rows {
			var acc float64
			for g := range groups {
				sc := float64(testDecodeUE4M3(scales[r*groups+g]))
				var gsum float64
				cBase := r*(cols/2) + g*8
				xBase := t*cols + g*16
				for i := range 16 {
					bv := codes[cBase+i/2]
					nib := bv & 0xf
					if i&1 != 0 {
						nib = bv >> 4
					}
					gsum += float64(testE2M1LUT[nib]) * float64(x[xBase+i])
				}
				acc += gsum * sc
			}
			out[t*rows+r] = float32(acc * float64(scale2))
		}
	}
	return out
}

func packSymmetricQ4KV(rng *rand.Rand, maxSlots, nKV, headDim int) (codes, scales []byte) {
	groups := headDim / 16
	codes = make([]byte, maxSlots*nKV*(headDim/2))
	scales = make([]byte, maxSlots*nKV*groups*2)
	for s := range maxSlots {
		for h := range nKV {
			for g := range groups {
				sc := testFloat32ToFP16Bits((rng.Float32()*0.2 + 0.01))
				sOff := (s*nKV*groups + h*groups + g) * 2
				binary.LittleEndian.PutUint16(scales[sOff:], sc)
				cOff := (s*nKV+h)*(headDim/2) + g*8
				for i := range 8 {
					q0 := byte(rng.Intn(15) + 1) // 1..15 -> q in [-7..+7]
					q1 := byte(rng.Intn(15) + 1)
					codes[cOff+i] = q0 | (q1 << 4)
				}
			}
		}
	}
	return codes, scales
}

func refQ4KVGQADecode(kCodes, kScales, vCodes, vScales []byte, q []float32, nQ, nKV, headDim, maxSlots, ringStart, seqLen int, scale float32) []float32 {
	groups := headDim / 16
	if scale == 0 {
		scale = float32(1.0 / math.Sqrt(float64(headDim)))
	}
	decodeElem := func(codes, scales []byte, slot, kvh, elem int) float64 {
		cIdx := (slot*nKV+kvh)*(headDim/2) + elem/2
		bv := codes[cIdx]
		nib := bv & 0xf
		if elem&1 != 0 {
			nib = bv >> 4
		}
		sIdx := ((slot*nKV+kvh)*groups + elem/16) * 2
		sc := float64(testFP16BitsToFloat32(binary.LittleEndian.Uint16(scales[sIdx:])))
		return float64(int(nib)-8) * sc
	}
	out := make([]float32, nQ*headDim)
	scores := make([]float64, seqLen)
	for qh := range nQ {
		kvh := qh / (nQ / nKV)
		maxS := -math.MaxFloat64
		for p := range seqLen {
			slot := (ringStart + p) % maxSlots
			var dot float64
			for d := range headDim {
				dot += float64(q[qh*headDim+d]) * decodeElem(kCodes, kScales, slot, kvh, d)
			}
			sc := dot * float64(scale)
			scores[p] = sc
			if sc > maxS {
				maxS = sc
			}
		}
		var sum float64
		for p := range seqLen {
			scores[p] = math.Exp(scores[p] - maxS)
			sum += scores[p]
		}
		for d := range headDim {
			var acc float64
			for p := range seqLen {
				slot := (ringStart + p) % maxSlots
				acc += (scores[p] / sum) * decodeElem(vCodes, vScales, slot, kvh, d)
			}
			out[qh*headDim+d] = float32(acc)
		}
	}
	return out
}

func TestGlimmerNVFP4AndQ4KVGQAParityAndBench(t *testing.T) {
	g, err := NewGlimmerNVFP4()
	if err != nil {
		t.Fatalf("NewGlimmerNVFP4: %v", err)
	}
	defer g.Close()
	t.Logf("device: %s | usingSubgroups=%v | subgroupSize=%d", g.DeviceName(), g.UsingSubgroups(), g.SubgroupSize())

	rng := rand.New(rand.NewSource(1234))

	// 1. NVFP4 GEMV (B=1) + Tiled GEMM (B=4, 8, 64) parity vs FP32 reference
	for _, tc := range []struct {
		name             string
		rows, cols, batch int
		tiled            bool
	}{
		{"gemv_B1_128x256", 128, 256, 1, false},
		{"gemm_B4_128x256", 128, 256, 4, true},
		{"gemm_B8_131x272", 131, 272, 8, true},
		{"gemm_B64_256x256", 256, 256, 64, true},
		{"gemv_B1_1024x1024", 1024, 1024, 1, false},
		{"gemm_B8_1024x1024", 1024, 1024, 8, true},
		{"gemm_B64_1024x1024", 1024, 1024, 64, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			codes, scales, scale2, _ := makeRandomNVFP4(rng, tc.rows, tc.cols)
			x := make([]float32, tc.batch*tc.cols)
			for i := range x {
				x[i] = (rng.Float32()*2 - 1) * 0.5
			}
			iters := 1
			if tc.rows >= 1024 {
				iters = 20
			}
			got, dur, err := g.nvfp4Run(codes, scales, scale2, x, tc.rows, tc.cols, tc.batch, tc.tiled, iters)
			if err != nil {
				t.Fatal(err)
			}
			want := refNVFP4Linear(codes, scales, scale2, x, tc.rows, tc.cols, tc.batch)
			var maxAbs float64
			for i := range got {
				d := math.Abs(float64(got[i] - want[i]))
				if d > maxAbs {
					maxAbs = d
				}
			}
			if iters > 1 {
				gops := (2.0 * float64(tc.batch) * float64(tc.rows) * float64(tc.cols)) / dur.Seconds() / 1e9
				t.Logf("%s: %.3f ms (%.1f GFLOPS) | max_abs=%.3e", tc.name, float64(dur.Nanoseconds())/1e6, gops, maxAbs)
			} else {
				t.Logf("%s: max_abs=%.3e", tc.name, maxAbs)
			}
			if !(maxAbs < 1e-4) {
				t.Fatalf("max_abs=%g >= 1e-4", maxAbs)
			}
		})
	}

	// 2. Symmetric EOSKV1 Q4 KV GQA Online-Softmax Flash-Decode parity (including odd seqLen & ring wrap!)
	for _, tc := range []struct {
		name                             string
		nQ, nKV, headDim, maxSlots, ring, seq int
		iters                            int
	}{
		{"gqa_seq1_wrap", 8, 2, 128, 32, 31, 1, 1},
		{"gqa_seq13_odd", 8, 2, 128, 64, 57, 13, 1},
		{"gqa_seq257_dim128", 16, 4, 128, 512, 300, 257, 20},
		{"gqa_seq512_dim128", 32, 4, 128, 512, 0, 512, 20},
	} {
		t.Run(tc.name, func(t *testing.T) {
			kC, kS := packSymmetricQ4KV(rng, tc.maxSlots, tc.nKV, tc.headDim)
			vC, vS := packSymmetricQ4KV(rng, tc.maxSlots, tc.nKV, tc.headDim)
			q := make([]float32, tc.nQ*tc.headDim)
			for i := range q {
				q[i] = (rng.Float32()*2 - 1) * 0.5
			}
			got, dur, err := g.q4KVGQARun(kC, kS, vC, vS, q, tc.nQ, tc.nKV, tc.headDim, tc.maxSlots, tc.ring, tc.seq, 1, 0, tc.iters)
			if err != nil {
				t.Fatal(err)
			}
			want := refQ4KVGQADecode(kC, kS, vC, vS, q, tc.nQ, tc.nKV, tc.headDim, tc.maxSlots, tc.ring, tc.seq, 0)
			var maxAbs float64
			for i := range got {
				d := math.Abs(float64(got[i] - want[i]))
				if d > maxAbs {
					maxAbs = d
				}
			}
			if tc.iters > 1 {
				t.Logf("%s: %.3f ms | max_abs=%.3e", tc.name, float64(dur.Nanoseconds())/1e6, maxAbs)
			} else {
				t.Logf("%s: max_abs=%.3e", tc.name, maxAbs)
			}
			if !(maxAbs < 1e-3) {
				t.Fatalf("max_abs=%g >= 1e-3", maxAbs)
			}
		})
	}
}
