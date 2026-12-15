//go:build linux && (amd64 || arm64)

package cuda

import (
	"context"
	"encoding/binary"
	"math"
	"math/rand"
	"os"
	"testing"
	"time"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

var testUE4M3Table = func() [256]float32 {
	var tbl [256]float32
	for i := range 127 {
		exp := (i >> 3) & 15
		mant := i & 7
		if exp == 0 {
			tbl[i] = float32(mant) * float32(math.Ldexp(1.0/8.0, -6))
		} else {
			tbl[i] = (1.0 + float32(mant)/8.0) * float32(math.Ldexp(1.0, exp-7))
		}
	}
	return tbl
}()

func testEncodeUE4M3(v float32) byte {
	if !(v > 0) {
		return 0
	}
	if v >= 448.0 {
		return 0x7e
	}
	lo, hi := 0, 0x7e
	for lo < hi {
		mid := (lo + hi + 1) >> 1
		if testUE4M3Table[mid] <= v {
			lo = mid
		} else {
			hi = mid - 1
		}
	}
	if lo < 0x7e {
		dLo := v - testUE4M3Table[lo]
		dHi := testUE4M3Table[lo+1] - v
		if dHi < dLo || (dHi == dLo && (lo&1) != 0) {
			return byte(lo + 1)
		}
	}
	return byte(lo)
}

func testEncodeE2M1(x float32) byte {
	var sign byte
	if x < 0 {
		sign = 8
		x = -x
	}
	var idx byte
	switch {
	case x <= 0.25:
		idx = 0
	case x < 0.75:
		idx = 1
	case x <= 1.25:
		idx = 2
	case x < 1.75:
		idx = 3
	case x <= 2.5:
		idx = 4
	case x < 3.5:
		idx = 5
	case x <= 5.0:
		idx = 6
	default:
		idx = 7
	}
	if idx == 0 {
		return 0
	}
	return sign | idx
}

func testCPUQuantizeNVFP4(x []float32) (codes, scales []byte, globalScale float32) {
	cols := len(x)
	groups := cols / 16
	codes = make([]byte, cols/2)
	scales = make([]byte, groups)
	var maxAbs float32
	for _, v := range x {
		if a := float32(math.Abs(float64(v))); a > maxAbs {
			maxAbs = a
		}
	}
	globalScale = 1.0
	if maxAbs > 0 {
		globalScale = maxAbs / (448.0 * 6.0)
	}
	for g := range groups {
		base := g * 16
		var gMax float32
		for i := range 16 {
			if a := float32(math.Abs(float64(x[base+i]))); a > gMax {
				gMax = a
			}
		}
		sb := testEncodeUE4M3(gMax / (6.0 * globalScale))
		scales[g] = sb
		eff := globalScale * testDecodeUE4M3(sb)
		if eff == 0 {
			continue
		}
		inv := 1.0 / eff
		cBase := g * 8
		for i := range 8 {
			codes[cBase+i] = testEncodeE2M1(x[base+2*i]*inv) | (testEncodeE2M1(x[base+2*i+1]*inv) << 4)
		}
	}
	return codes, scales, globalScale
}

var testE2M1Mag = [8]float32{0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}

func testDecodeE2M1(nib byte) float32 {
	v := testE2M1Mag[nib&7]
	if nib&8 != 0 {
		return -v
	}
	return v
}

func testDecodeUE4M3(b byte) float32 {
	i := int(b & 0x7f)
	if i == 0x7f {
		return 0
	}
	exp := (i >> 3) & 15
	mant := i & 7
	if exp == 0 {
		return float32(mant) * float32(math.Ldexp(1.0/8.0, -6))
	}
	return (1.0 + float32(mant)/8.0) * float32(math.Ldexp(1.0, exp-7))
}

func testNVFP4Ref(wCodes, wScales []byte, wGlobal float32, xCodes, xScales []byte, xGlobal float32, rows, cols, tokens int) []float32 {
	out := make([]float32, tokens*rows)
	groups := cols / 16
	bpr := cols / 2
	for t := range tokens {
		xc := xCodes[t*bpr:]
		xs := xScales[t*groups:]
		for r := range rows {
			wc := wCodes[r*bpr:]
			ws := wScales[r*groups:]
			var sum float32
			for g := range groups {
				var gDot float32
				cb := g * 8
				for i := range 8 {
					wb := wc[cb+i]
					xb := xc[cb+i]
					gDot += testDecodeE2M1(wb&0xf) * testDecodeE2M1(xb&0xf)
					gDot += testDecodeE2M1(wb>>4) * testDecodeE2M1(xb>>4)
				}
				sum += gDot * (testDecodeUE4M3(ws[g]) * testDecodeUE4M3(xs[g]))
			}
			out[t*rows+r] = sum * (wGlobal * xGlobal)
		}
	}
	return out
}

func TestRecurrentMoECUDANVFP4MMAExactParity(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	r, err := NewRoutedQ4(0, 256, 128, 8)
	if err != nil {
		t.Fatalf("NewRoutedQ4: %v", err)
	}
	defer r.Close()
	if !r.hasNVFP4() {
		t.Skipf("device sm_%d%d lacks sm_120 NVFP4", r.smMajor, r.smMinor)
	}
	if err := r.withContext(func() error { return r.ensureNVFP4Kernels() }); err != nil {
		t.Fatalf("ensureNVFP4Kernels: %v", err)
	}

	rng := rand.New(rand.NewSource(12345))
	randNVFP4 := func(rows, cols int) (codes, scales []byte, gs float32) {
		codes = make([]byte, rows*(cols/2))
		_, _ = rng.Read(codes)
		scales = make([]byte, rows*(cols/16))
		for i := range scales {
			// Distinct non-power-of-two positive UE4M3 scales [0x20..0x48]
			scales[i] = byte(0x20 + rng.Intn(0x29))
		}
		return codes, scales, 0.0125 + 0.02*rng.Float32()
	}

	// 1. Pre-quantized exact MMA fragment + scale_vec::4X mapping test.
	for _, tc := range []struct{ rows, cols, toks int }{
		{16, 64, 1},
		{16, 64, 8},
		{32, 128, 5},
		{256, 2048, 7},
		{2048, 2048, 8},
	} {
		wC, wS, wG := randNVFP4(tc.rows, tc.cols)
		xC, xS, xG := randNVFP4(tc.toks, tc.cols)
		want := testNVFP4Ref(wC, wS, wG, xC, xS, xG, tc.rows, tc.cols, tc.toks)

		var dwC, dwS, dxC, dxS, dxG, dOut uint64
		if err := r.withContext(func() error {
			for _, alloc := range []struct {
				p *uint64
				n int
			}{
				{&dwC, len(wC)}, {&dwS, len(wS)},
				{&dxC, len(xC)}, {&dxS, len(xS)},
				{&dxG, 4 * tc.toks}, {&dOut, 4 * tc.toks * tc.rows},
			} {
				if err := r.allocate(alloc.p, alloc.n, false); err != nil {
					return err
				}
			}
			xGs := make([]float32, tc.toks)
			for i := range xGs {
				xGs[i] = xG
			}
			for _, up := range []struct {
				dst uint64
				src unsafe.Pointer
				n   int
			}{
				{dwC, unsafe.Pointer(&wC[0]), len(wC)},
				{dwS, unsafe.Pointer(&wS[0]), len(wS)},
				{dxC, unsafe.Pointer(&xC[0]), len(xC)},
				{dxS, unsafe.Pointer(&xS[0]), len(xS)},
				{dxG, unsafe.Pointer(&xGs[0]), 4 * tc.toks},
			} {
				if err := routedCUDAError("upload nvfp4 test", r.d.upload(up.dst, up.src, uintptr(up.n))); err != nil {
					return err
				}
			}
			r32, c32, t32 := int32(tc.rows), int32(tc.cols), int32(tc.toks)
			wg := wG
			if err := r.gpuLaunch(r.nvfp4GEMM, (tc.rows+15)/16, (tc.toks+7)/8, 128,
				unsafe.Pointer(&dwC), unsafe.Pointer(&dwS), unsafe.Pointer(&wg),
				unsafe.Pointer(&dxC), unsafe.Pointer(&dxS), unsafe.Pointer(&dxG),
				unsafe.Pointer(&dOut), unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&t32)); err != nil {
				return err
			}
			got := make([]float32, tc.toks*tc.rows)
			if err := routedCUDAError("download nvfp4 out", r.d.download(unsafe.Pointer(&got[0]), dOut, uintptr(4*len(got)))); err != nil {
				return err
			}
			var maxAbs, maxRel float64
			for i := range want {
				diff := math.Abs(float64(got[i] - want[i]))
				rel := diff / max(1e-6, math.Abs(float64(want[i])))
				maxAbs = max(maxAbs, diff)
				maxRel = max(maxRel, rel)
				if rel > 1e-4 && diff > 1e-4 {
					t.Fatalf("NVFP4 MMA(%dx%d, tok=%d) idx=%d got=%g want=%g diff=%g rel=%g",
						tc.rows, tc.cols, tc.toks, i, got[i], want[i], diff, rel)
				}
			}
			t.Logf("NVFP4 MMA(%dx%d, tok=%d) PASS maxAbs=%.3e maxRel=%.3e", tc.rows, tc.cols, tc.toks, maxAbs, maxRel)
			return nil
		}); err != nil {
			t.Fatalf("test case (%dx%d, tok=%d): %v", tc.rows, tc.cols, tc.toks, err)
		}
	}

	// 2. Verify eos_nvfp4_quantize_input + eos_nvfp4_qkv_b8 + eos_nvfp4_gate_up_swiglu_b8 end-to-end.
	const qRows, kvRows, cols, toks, inter = 2048, 256, 2048, 7, 1024
	xF32 := make([]float32, toks*cols)
	for i := range xF32 {
		xF32[i] = (rng.Float32()*2 - 1) * 3.5
	}
	qC, qS, qG := randNVFP4(qRows, cols)
	kC, kS, kG := randNVFP4(kvRows, cols)
	vC, vS, vG := randNVFP4(kvRows, cols)
	gC, gS, gG := randNVFP4(inter, cols)
	uC, uS, uG := randNVFP4(inter, cols)

	var dIn, dXC, dXS, dXG, dQC, dQS, dKC, dKS, dVC, dVS, dGC, dGS, dUC, dUS uint64
	var dQOut, dKOut, dVOut, dActOut uint64
	if err := r.withContext(func() error {
		for _, a := range []struct {
			p *uint64
			n int
		}{
			{&dIn, 4 * len(xF32)}, {&dXC, toks * (cols / 2)}, {&dXS, toks * (cols / 16)}, {&dXG, 4 * toks},
			{&dQC, len(qC)}, {&dQS, len(qS)}, {&dKC, len(kC)}, {&dKS, len(kS)}, {&dVC, len(vC)}, {&dVS, len(vS)},
			{&dGC, len(gC)}, {&dGS, len(gS)}, {&dUC, len(uC)}, {&dUS, len(uS)},
			{&dQOut, 4 * toks * qRows}, {&dKOut, 4 * toks * kvRows}, {&dVOut, 4 * toks * kvRows}, {&dActOut, 4 * toks * inter},
		} {
			if err := r.allocate(a.p, a.n, false); err != nil {
				return err
			}
		}
		for _, u := range []struct {
			dst uint64
			src unsafe.Pointer
			n   int
		}{
			{dIn, unsafe.Pointer(&xF32[0]), 4 * len(xF32)},
			{dQC, unsafe.Pointer(&qC[0]), len(qC)}, {dQS, unsafe.Pointer(&qS[0]), len(qS)},
			{dKC, unsafe.Pointer(&kC[0]), len(kC)}, {dKS, unsafe.Pointer(&kS[0]), len(kS)},
			{dVC, unsafe.Pointer(&vC[0]), len(vC)}, {dVS, unsafe.Pointer(&vS[0]), len(vS)},
			{dGC, unsafe.Pointer(&gC[0]), len(gC)}, {dGS, unsafe.Pointer(&gS[0]), len(gS)},
			{dUC, unsafe.Pointer(&uC[0]), len(uC)}, {dUS, unsafe.Pointer(&uS[0]), len(uS)},
		} {
			if err := routedCUDAError("upload nvfp4 fused test", r.d.upload(u.dst, u.src, uintptr(u.n))); err != nil {
				return err
			}
		}
		cols32, q32, kv32, t32, i32 := int32(cols), int32(qRows), int32(kvRows), int32(toks), int32(inter)
		if err := r.gpuLaunch(r.nvfp4Quantize, 1, toks, 256,
			unsafe.Pointer(&dIn), unsafe.Pointer(&dXC), unsafe.Pointer(&dXS), unsafe.Pointer(&dXG), unsafe.Pointer(&cols32)); err != nil {
			return err
		}
		qBlocks := (qRows+15)/16 + 2*((kvRows+15)/16)
		qf, kf, vf, gf, uf := qG, kG, vG, gG, uG
		if err := r.gpuLaunch(r.nvfp4QKV, qBlocks, 1, 128,
			unsafe.Pointer(&dQC), unsafe.Pointer(&dQS), unsafe.Pointer(&qf),
			unsafe.Pointer(&dKC), unsafe.Pointer(&dKS), unsafe.Pointer(&kf),
			unsafe.Pointer(&dVC), unsafe.Pointer(&dVS), unsafe.Pointer(&vf),
			unsafe.Pointer(&dXC), unsafe.Pointer(&dXS), unsafe.Pointer(&dXG),
			unsafe.Pointer(&dQOut), unsafe.Pointer(&dKOut), unsafe.Pointer(&dVOut),
			unsafe.Pointer(&q32), unsafe.Pointer(&kv32), unsafe.Pointer(&cols32), unsafe.Pointer(&t32)); err != nil {
			return err
		}
		if err := r.gpuLaunch(r.nvfp4GateUpSwiGLU, (inter+15)/16, 1, 128,
			unsafe.Pointer(&dGC), unsafe.Pointer(&dGS), unsafe.Pointer(&gf),
			unsafe.Pointer(&dUC), unsafe.Pointer(&dUS), unsafe.Pointer(&uf),
			unsafe.Pointer(&dXC), unsafe.Pointer(&dXS), unsafe.Pointer(&dXG),
			unsafe.Pointer(&dActOut), unsafe.Pointer(&i32), unsafe.Pointer(&cols32), unsafe.Pointer(&t32)); err != nil {
			return err
		}
		gotXC := make([]byte, toks*(cols/2))
		gotXS := make([]byte, toks*(cols/16))
		gotXG := make([]float32, toks)
		gotQ := make([]float32, toks*qRows)
		gotK := make([]float32, toks*kvRows)
		gotV := make([]float32, toks*kvRows)
		gotAct := make([]float32, toks*inter)
		for _, dl := range []struct {
			dst unsafe.Pointer
			src uint64
			n   int
		}{
			{unsafe.Pointer(&gotXC[0]), dXC, len(gotXC)},
			{unsafe.Pointer(&gotXS[0]), dXS, len(gotXS)},
			{unsafe.Pointer(&gotXG[0]), dXG, 4 * len(gotXG)},
			{unsafe.Pointer(&gotQ[0]), dQOut, 4 * len(gotQ)},
			{unsafe.Pointer(&gotK[0]), dKOut, 4 * len(gotK)},
			{unsafe.Pointer(&gotV[0]), dVOut, 4 * len(gotV)},
			{unsafe.Pointer(&gotAct[0]), dActOut, 4 * len(gotAct)},
		} {
			if err := routedCUDAError("download nvfp4 fused", r.d.download(dl.dst, dl.src, uintptr(dl.n))); err != nil {
				return err
			}
		}
		// Verify Q, K, V and GateUpSwiGLU against reference using the quantized X tokens.
		for tok := range toks {
			xc := gotXC[tok*(cols/2) : (tok+1)*(cols/2)]
			xs := gotXS[tok*(cols/16) : (tok+1)*(cols/16)]
			xg := gotXG[tok]
			wQ := testNVFP4Ref(qC, qS, qG, xc, xs, xg, qRows, cols, 1)
			wK := testNVFP4Ref(kC, kS, kG, xc, xs, xg, kvRows, cols, 1)
			wV := testNVFP4Ref(vC, vS, vG, xc, xs, xg, kvRows, cols, 1)
			wG := testNVFP4Ref(gC, gS, gG, xc, xs, xg, inter, cols, 1)
			wU := testNVFP4Ref(uC, uS, uG, xc, xs, xg, inter, cols, 1)
			for i, want := range wQ {
				if diff := math.Abs(float64(gotQ[tok*qRows+i] - want)); diff > 1e-3 {
					t.Fatalf("NVFP4 QKV.Q mismatch tok=%d row=%d got=%g want=%g", tok, i, gotQ[tok*qRows+i], want)
				}
			}
			for i, want := range wK {
				if diff := math.Abs(float64(gotK[tok*kvRows+i] - want)); diff > 1e-3 {
					t.Fatalf("NVFP4 QKV.K mismatch tok=%d row=%d got=%g want=%g", tok, i, gotK[tok*kvRows+i], want)
				}
			}
			for i, want := range wV {
				if diff := math.Abs(float64(gotV[tok*kvRows+i] - want)); diff > 1e-3 {
					t.Fatalf("NVFP4 QKV.V mismatch tok=%d row=%d got=%g want=%g", tok, i, gotV[tok*kvRows+i], want)
				}
			}
			for i := range inter {
				g := wG[i]
				wantAct := (g / (1.0 + float32(math.Exp(float64(-g))))) * wU[i]
				if diff := math.Abs(float64(gotAct[tok*inter+i] - wantAct)); diff > 1e-3 && diff > 1e-3*math.Abs(float64(wantAct)) {
					t.Fatalf("NVFP4 GateUpSwiGLU mismatch tok=%d row=%d got=%g want=%g", tok, i, gotAct[tok*inter+i], wantAct)
				}
			}
		}
		return nil
	}); err != nil {
		t.Fatalf("NVFP4 fused QKV/SwiGLU test: %v", err)
	}
}

func testCPUQuantizeQ4Group64(x []float32, cols int) (q []int8, scales []float32) {
	groups := cols / 64
	q = make([]int8, cols)
	scales = make([]float32, groups)
	for g := range groups {
		var amax float32
		base := g * 64
		for i := range 64 {
			if a := float32(math.Abs(float64(x[base+i]))); a > amax {
				amax = a
			}
		}
		if amax == 0 {
			scales[g] = 0
			continue
		}
		scale := amax / 127.0
		inv := 127.0 / amax
		scales[g] = scale
		for i := range 64 {
			v := int(math.Round(float64(x[base+i] * inv)))
			if v > 127 {
				v = 127
			} else if v < -127 {
				v = -127
			}
			q[base+i] = int8(v)
		}
	}
	return q, scales
}

func testCPUQ4MatVec(codes []byte, scales []float32, q []int8, xScales []float32, rows, cols int) []float32 {
	groups := cols / 64
	bpr := cols / 2
	out := make([]float32, rows)
	for r := range rows {
		var sum float32
		wc := codes[r*bpr:]
		ws := scales[r*groups:]
		for g := range groups {
			var dot int32
			cb := g * 32
			xb := g * 64
			for i := range 32 {
				b := wc[cb+i]
				lo := int32(b&0xf) - 8
				hi := int32(b>>4) - 8
				dot += lo*int32(q[xb+2*i]) + hi*int32(q[xb+2*i+1])
			}
			sum += float32(dot) * ws[g] * xScales[g]
		}
		out[r] = sum
	}
	return out
}

func TestRecurrentMoECUDASharedExpertModesParity(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	const (
		hidden = 256
		width  = 256
		topK   = 2
		layers = 3
		experts = 4
	)
	spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 42).Spec()
	packing := backend.ExpertTQ3
	gateBytes := packing.MatrixBytes(2*width, hidden) * experts
	downBytes := packing.MatrixBytes(hidden, width) * experts
	m, err := NewResidentExperts(context.Background(), 0, hidden, width, topK, layers, experts, packing, spec,
		func(_ int, down bool) ([]byte, error) {
			if down {
				return make([]byte, downBytes), nil
			}
			return make([]byte, gateBytes), nil
		}, 1)
	if err != nil {
		t.Fatalf("NewResidentExperts: %v", err)
	}
	defer m.Close()

	rng := rand.New(rand.NewSource(777))
	makeBF16 := func(n int, scale float32) ([]byte, []float32) {
		raw := make([]byte, 2*n)
		f32 := make([]float32, n)
		for i := range n {
			bits := math.Float32bits((rng.Float32()*2 - 1) * scale) & 0xffff0000
			binary.LittleEndian.PutUint16(raw[2*i:], uint16(bits>>16))
			f32[i] = math.Float32frombits(bits)
		}
		return raw, f32
	}
	makeQ4 := func(rows, cols int) backend.Q4Projection {
		codes := make([]byte, rows*(cols/2))
		_, _ = rng.Read(codes)
		scales := make([]float32, rows*(cols/64))
		for i := range scales {
			scales[i] = 0.004 + 0.006*rng.Float32()
		}
		return backend.Q4Projection{Rows: rows, Cols: cols, Codes: codes, Scales: scales}
	}
	makeNVFP4 := func(rows, cols int) backend.NVFP4Projection {
		codes := make([]byte, rows*(cols/2))
		_, _ = rng.Read(codes)
		scales := make([]byte, rows*(cols/16))
		for i := range scales {
			scales[i] = byte(0x20 + rng.Intn(0x24))
		}
		return backend.NVFP4Projection{Rows: rows, Cols: cols, Codes: codes, Scales: scales, GlobalScale: 0.015 + 0.01*rng.Float32()}
	}

	// Layer 0: BF16 (test both bit-exact SIMT and opt-in 2-slice BF16-TC8)
	bGateRaw, bGate := makeBF16(width*hidden, 0.25)
	bUpRaw, bUp := makeBF16(width*hidden, 0.25)
	bDownRaw, bDown := makeBF16(hidden*width, 0.25)
	bScoreRaw, bScore := makeBF16(hidden, 0.25)
	if err := m.LoadSharedExpertBF16(0, backend.SharedExpertBF16Weights{
		Gate: bGateRaw, Up: bUpRaw, Down: bDownRaw, Score: bScoreRaw, Width: width,
	}); err != nil {
		t.Fatalf("LoadSharedExpertBF16: %v", err)
	}
	m.shared.bf16TC8 = true

	// Layer 1: Q4
	qGate := makeQ4(width, hidden)
	qUp := makeQ4(width, hidden)
	qDown := makeQ4(hidden, width)
	qScoreRaw, qScore := makeBF16(hidden, 0.25)
	if err := m.LoadSharedExpertQ4(1, backend.SharedExpertQ4Weights{
		Gate: qGate, Up: qUp, Down: qDown, Score: qScoreRaw, Width: width,
	}); err != nil {
		t.Fatalf("LoadSharedExpertQ4: %v", err)
	}

	// Layer 2: NVFP4 (if Blackwell+)
	hasNV := m.r.hasNVFP4()
	var nGate, nUp, nDown backend.NVFP4Projection
	var nScoreRaw []byte
	var nScore []float32
	if hasNV {
		nGate = makeNVFP4(width, hidden)
		nUp = makeNVFP4(width, hidden)
		nDown = makeNVFP4(hidden, width)
		nScoreRaw, nScore = makeBF16(hidden, 0.25)
		if err := m.LoadSharedExpertNVFP4(2, backend.SharedExpertNVFP4Weights{
			Gate: nGate, Up: nUp, Down: nDown, Score: nScoreRaw, Width: width,
		}); err != nil {
			t.Fatalf("LoadSharedExpertNVFP4: %v", err)
		}
	}

	sigmoid := func(v float32) float32 { return 1.0 / (1.0 + float32(math.Exp(float64(-v)))) }

	runAndCheck := func(layer, tokens int, overwrite int32, tol float64, refFn func(tok int, x []float32) []float32) {
		x := make([]float32, tokens*hidden)
		initOut := make([]float32, tokens*hidden)
		for i := range x {
			x[i] = (rng.Float32()*2 - 1) * 1.5
			initOut[i] = (rng.Float32()*2 - 1) * 0.5
		}
		var dIn, dOut uint64
		got := make([]float32, tokens*hidden)
		if err := m.r.withContext(func() error {
			if err := m.r.allocatePrefillBuffers(prefillBuffer{&dIn, len(x)}, prefillBuffer{&dOut, len(initOut)}); err != nil {
				return err
			}
			defer func() { _ = m.r.freePrefillBuffer(dIn, 4*(len(x)+len(initOut))) }()
			if err := routedCUDAError("upload shared x", m.r.d.upload(dIn, unsafe.Pointer(&x[0]), uintptr(4*len(x)))); err != nil {
				return err
			}
			if err := routedCUDAError("upload shared initOut", m.r.d.upload(dOut, unsafe.Pointer(&initOut[0]), uintptr(4*len(initOut)))); err != nil {
				return err
			}
			if err := m.shared.forwardWeightsMode(m.r, m.shared.layers[layer], tokens, dIn, dOut, overwrite); err != nil {
				return err
			}
			return routedCUDAError("download shared out", m.r.d.download(unsafe.Pointer(&got[0]), dOut, uintptr(4*len(got))))
		}); err != nil {
			t.Fatalf("layer=%d toks=%d: %v", layer, tokens, err)
		}
		var maxDiff float64
		for tok := range tokens {
			want := refFn(tok, x[tok*hidden:(tok+1)*hidden])
			for r := range hidden {
				base := float32(0)
				if overwrite == 0 {
					base = initOut[tok*hidden+r]
				}
				w := base + want[r]
				diff := math.Abs(float64(got[tok*hidden+r] - w))
				if diff > maxDiff {
					maxDiff = diff
				}
				if diff > tol && diff > tol*math.Abs(float64(w)) {
					t.Fatalf("shared mismatch layer=%d toks=%d ow=%d tok=%d row=%d got=%g want=%g diff=%g",
						layer, tokens, overwrite, tok, r, got[tok*hidden+r], w, diff)
				}
			}
		}
		t.Logf("SharedExpert layer=%d toks=%d overwrite=%d PASS maxDiff=%.3e", layer, tokens, overwrite, maxDiff)
	}

	// Test BF16 for n=1, 2, 5, 8
	for _, toks := range []int{1, 2, 5, 8} {
		for _, ow := range []int32{0, 1} {
			runAndCheck(0, toks, ow, 2e-3, func(_ int, x []float32) []float32 {
				var sDot float32
				for c := range hidden {
					sDot += bScore[c] * x[c]
				}
				coef := sigmoid(sDot)
				act := make([]float32, width)
				for r := range width {
					var g, u float32
					for c := range hidden {
						g += bGate[r*hidden+c] * x[c]
						u += bUp[r*hidden+c] * x[c]
					}
					act[r] = (g * sigmoid(g)) * u
				}
				out := make([]float32, hidden)
				for r := range hidden {
					var sum float32
					for c := range width {
						sum += bDown[r*width+c] * act[c]
					}
					out[r] = sum * coef
				}
				return out
			})
		}
	}

	// Test Q4 for n=1, 2, 7, 8
	for _, toks := range []int{1, 2, 7, 8} {
		for _, ow := range []int32{0, 1} {
			runAndCheck(1, toks, ow, 2e-3, func(_ int, x []float32) []float32 {
				var sDot float32
				for c := range hidden {
					sDot += qScore[c] * x[c]
				}
				coef := sigmoid(sDot)
				xq, xs := testCPUQuantizeQ4Group64(x, hidden)
				g := testCPUQ4MatVec(qGate.Codes, qGate.Scales, xq, xs, width, hidden)
				u := testCPUQ4MatVec(qUp.Codes, qUp.Scales, xq, xs, width, hidden)
				act := make([]float32, width)
				for r := range width {
					act[r] = (g[r] * sigmoid(g[r])) * u[r]
				}
				aq, as := testCPUQuantizeQ4Group64(act, width)
				down := testCPUQ4MatVec(qDown.Codes, qDown.Scales, aq, as, hidden, width)
				for r := range hidden {
					down[r] *= coef
				}
				return down
			})
		}
	}

	// Test NVFP4 for n=1, 2, 7, 8 (Blackwell) against exact CPU NVFP4 quant+MMA math
	if hasNV {
		for _, toks := range []int{1, 2, 7, 8} {
			for _, ow := range []int32{0, 1} {
				runAndCheck(2, toks, ow, 2e-3, func(_ int, x []float32) []float32 {
					var sDot float32
					for c := range hidden {
						sDot += nScore[c] * x[c]
					}
					coef := sigmoid(sDot)
					xc, xs, xg := testCPUQuantizeNVFP4(x)
					g := testNVFP4Ref(nGate.Codes, nGate.Scales, nGate.GlobalScale, xc, xs, xg, width, hidden, 1)
					u := testNVFP4Ref(nUp.Codes, nUp.Scales, nUp.GlobalScale, xc, xs, xg, width, hidden, 1)
					act := make([]float32, width)
					for r := range width {
						act[r] = (g[r] * sigmoid(g[r])) * u[r]
					}
					ac, as, ag := testCPUQuantizeNVFP4(act)
					down := testNVFP4Ref(nDown.Codes, nDown.Scales, nDown.GlobalScale, ac, as, ag, hidden, width, 1)
					for r := range hidden {
						down[r] *= coef
					}
					return down
				})
			}
		}
	}
}

func TestRecurrentMoECUDATQ3FusedGateUpBench(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	const (
		hidden      = 2048
		expertWidth = 512
		topK        = 8
		numExperts  = 256
		tokens      = 7
	)
	spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 42).Spec()
	packing := backend.ExpertTQ3
	rng := rand.New(rand.NewSource(314))
	gatePage := packing.MatrixBytes(2*expertWidth, hidden)
	gateCodes := 2 * expertWidth * hidden * 3 / 8
	gateBank := make([]byte, numExperts*gatePage)
	_, _ = rng.Read(gateBank[:gateCodes])
	for i := gateCodes; i < gatePage; i += 4 {
		binary.LittleEndian.PutUint32(gateBank[i:], math.Float32bits(0.02+0.02*rng.Float32()))
	}
	for e := 1; e < numExperts; e++ {
		copy(gateBank[e*gatePage:(e+1)*gatePage], gateBank[:gatePage])
	}
	downPage := packing.MatrixBytes(hidden, expertWidth)
	downBank := make([]byte, numExperts*downPage)

	m, err := NewResidentExperts(context.Background(), 0, hidden, expertWidth, topK, 1, numExperts, packing, spec,
		func(_ int, down bool) ([]byte, error) {
			if down {
				return downBank, nil
			}
			return gateBank, nil
		}, 1)
	if err != nil {
		t.Fatalf("NewResidentExperts: %v", err)
	}
	defer m.Close()
	if err := m.EnableTQ3PrefillWithTile(tokens, 8); err != nil {
		t.Fatalf("EnableTQ3PrefillWithTile: %v", err)
	}

	fusedBatch, fusedVec4, rotateOnly := m.prefill.gateUpSwigluBatch, m.prefill.gateUpSwigluVec4, m.rotateOnlyFn
	if fusedBatch == 0 || fusedVec4 == 0 || rotateOnly == 0 {
		t.Fatalf("missing fused TQ3 kernels gateUp=%v gateUpVec4=%v rotateOnly=%v", fusedBatch, fusedVec4, rotateOnly)
	}

	routes := make([]backend.ExpertRoute, tokens*topK)
	used := make([]int, numExperts)
	for i := range routes {
		var e int
		if i%topK == 0 {
			// Force one count=7 colliding expert group to exercise the count>=4 chunked path.
			e = 0
		} else {
			e = rng.Intn(numExperts)
			for used[e] > 0 {
				e = rng.Intn(numExperts)
			}
		}
		used[e]++
		if (i+1)%topK == 0 {
			clear(used)
		}
		routes[i] = backend.ExpertRoute{Expert: e, Weight: 1.0 / float32(topK)}
	}
	b := m.prefill
	groups, err := b.packRoutes(routes, numExperts, topK)
	if err != nil {
		t.Fatalf("packRoutes: %v", err)
	}
	inHost := make([]float32, tokens*hidden)
	for i := range inHost {
		inHost[i] = (rng.Float32()*2 - 1) * 0.5
	}

	splitOut := make([]float32, tokens*topK*expertWidth)
	fusedBatchOut := make([]float32, tokens*topK*expertWidth)
	fusedVec4Out := make([]float32, tokens*topK*expertWidth)
	var splitNs, fusedBatchNs, fusedVec4Ns int64

	if err := m.r.withContext(func() error {
		if err := routedCUDAError("upload input", m.r.d.upload(b.input, unsafe.Pointer(&inHost[0]), uintptr(4*len(inHost)))); err != nil {
			return err
		}
		if err := routedCUDAError("upload groups", m.r.d.upload(b.groups, unsafe.Pointer(&b.metadata[0]), uintptr(4*len(b.metadata)))); err != nil {
			return err
		}
		// Warmup + parity (note b.inputRot aliases b.act, so rotateInput runs before each trial just like enqueuePrefillExpertsWithBias).
		runSplit := func() error {
			if err := m.rotateInput(b.input, b.inputRot, hidden, tokens); err != nil {
				return err
			}
			if err := m.prefillMatVec(m.banks[0][0], b.inputRot, b.gate, b.tokenIDs, 0, 2*expertWidth, hidden, m.gateBytes, groups, tokens); err != nil {
				return err
			}
			return m.swigluRotate(b.gate, b.act, expertWidth, tokens*topK)
		}
		runFused := func(kernel uintptr) error {
			if err := m.rotateInput(b.input, b.inputRot, hidden, tokens); err != nil {
				return err
			}
			w32, c32, s32, comp := int32(expertWidth), int32(hidden), int32(m.gateBytes), m.tq3-1
			var active uint64
			if err := m.r.gpuLaunch(kernel, (expertWidth+3)/4, groups, 128,
				unsafe.Pointer(&m.banks[0][0]), unsafe.Pointer(&b.inputRot), unsafe.Pointer(&b.gate),
				unsafe.Pointer(&b.groups), unsafe.Pointer(&b.tokenIDs), unsafe.Pointer(&m.centroids),
				unsafe.Pointer(&w32), unsafe.Pointer(&c32), unsafe.Pointer(&s32), unsafe.Pointer(&comp), unsafe.Pointer(&active)); err != nil {
				return err
			}
			rounds := m.rotationRounds
			return m.r.gpuLaunch(rotateOnly, expertWidth/backend.RoutedTQ3GroupSize, tokens*topK, backend.RoutedTQ3GroupSize,
				unsafe.Pointer(&b.gate), unsafe.Pointer(&b.act), unsafe.Pointer(&m.perm), unsafe.Pointer(&m.sign1), unsafe.Pointer(&m.sign2),
				unsafe.Pointer(&w32), unsafe.Pointer(&rounds))
		}

		if err := runSplit(); err != nil {
			return err
		}
		if err := routedCUDAError("download split", m.r.d.download(unsafe.Pointer(&splitOut[0]), b.act, uintptr(4*len(splitOut)))); err != nil {
			return err
		}
		if err := runFused(fusedBatch); err != nil {
			return err
		}
		if err := routedCUDAError("download fused batch", m.r.d.download(unsafe.Pointer(&fusedBatchOut[0]), b.act, uintptr(4*len(fusedBatchOut)))); err != nil {
			return err
		}
		if err := runFused(fusedVec4); err != nil {
			return err
		}
		if err := routedCUDAError("download fused vec4", m.r.d.download(unsafe.Pointer(&fusedVec4Out[0]), b.act, uintptr(4*len(fusedVec4Out)))); err != nil {
			return err
		}

		const iters = 100
		for range 10 {
			_ = runSplit()
			_ = runFused(fusedBatch)
			_ = runFused(fusedVec4)
		}
		var syncWord uint32
		syncGPU := func() error {
			return routedCUDAError("sync gpu", m.r.d.download(unsafe.Pointer(&syncWord), b.act, 4))
		}
		if err := syncGPU(); err != nil {
			return err
		}
		t0 := time.Now()
		for range iters {
			if err := runSplit(); err != nil {
				return err
			}
		}
		if err := syncGPU(); err != nil {
			return err
		}
		splitNs = time.Since(t0).Nanoseconds() / iters

		t1 := time.Now()
		for range iters {
			if err := runFused(fusedBatch); err != nil {
				return err
			}
		}
		if err := syncGPU(); err != nil {
			return err
		}
		fusedBatchNs = time.Since(t1).Nanoseconds() / iters

		t2 := time.Now()
		for range iters {
			if err := runFused(fusedVec4); err != nil {
				return err
			}
		}
		if err := syncGPU(); err != nil {
			return err
		}
		fusedVec4Ns = time.Since(t2).Nanoseconds() / iters
		return nil
	}); err != nil {
		t.Fatalf("TQ3 fused gate+up bench: %v", err)
	}

	var maxDiffBatch, maxDiffVec4 float64
	for i := range splitOut {
		dB := math.Abs(float64(splitOut[i] - fusedBatchOut[i]))
		if dB > maxDiffBatch {
			maxDiffBatch = dB
		}
		if dB > 1e-5 {
			t.Fatalf("TQ3 fused batch vs split mismatch idx=%d split=%g fused=%g diff=%g", i, splitOut[i], fusedBatchOut[i], dB)
		}
		dV := math.Abs(float64(splitOut[i] - fusedVec4Out[i]))
		if dV > maxDiffVec4 {
			maxDiffVec4 = dV
		}
		if dV > 1e-5 {
			t.Fatalf("TQ3 fused vec4 vs split mismatch idx=%d split=%g fused=%g diff=%g", i, splitOut[i], fusedVec4Out[i], dV)
		}
	}
	t.Logf("TQ3 Gate+Up+SwiGLU+Rot (toks=%d, topK=%d, groups=%d): split=%.1fus fusedBatch=%.1fus fusedVec4=%.1fus (%.2fx vs split), maxDiff(batch=%.3e vec4=%.3e)",
		tokens, topK, groups, float64(splitNs)/1e3, float64(fusedBatchNs)/1e3, float64(fusedVec4Ns)/1e3, float64(splitNs)/float64(max(1, fusedVec4Ns)), maxDiffBatch, maxDiffVec4)
}
