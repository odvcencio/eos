//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"fmt"
	"math"
	"math/rand"
	"runtime"
	"testing"
	"unsafe"

	"github.com/ebitengine/purego"
)

func decodeUE4M3Exact(b byte) float32 {
	i := b & 0x7f
	if i == 0x7f {
		return 0
	}
	e := int((i >> 3) & 15)
	m := int(i & 7)
	if e == 0 {
		return float32(m) * (1.0 / 512.0)
	}
	return float32(1.0+float64(m)/8.0) * float32(math.Ldexp(1.0, e-7))
}

func dequantNVFP4Exact(codes, scales []byte, gs float32, rows, cols int) []float32 {
	out := make([]float32, rows*cols)
	for r := 0; r < rows; r++ {
		for g := 0; g < cols/16; g++ {
			s := gs * decodeUE4M3Exact(scales[r*(cols/16)+g])
			cBase := r*(cols/2) + g*8
			oBase := r*cols + g*16
			for j := 0; j < 8; j++ {
				b := codes[cBase+j]
				out[oBase+j*2] = DecodeFP4E2M1(b&0x0f) * s
				out[oBase+j*2+1] = DecodeFP4E2M1(b>>4) * s
			}
		}
	}
	return out
}

func TestGlimmerGEMVAndFusedKernelsParity(t *testing.T) {
	lib, d, dev, info, err := openDriver(0)
	if err != nil || !info.Available || info.SMMajor < 12 {
		t.Skipf("SM120 CUDA unavailable: %v", err)
	}
	defer func() { _ = purego.Dlclose(lib) }()
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	var ctx uintptr
	if err := cudaErr("retain", d.retain(&ctx, dev)); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = d.release(dev) }()
	if err := cudaErr("push", d.push(ctx)); err != nil {
		t.Fatal(err)
	}
	defer func() { var p uintptr; _ = d.pop(&p) }()

	ops, err := compileGlimmerOps(d, info.SMMajor, info.SMMinor)
	if err != nil {
		t.Fatalf("compileGlimmerOps failed: %v", err)
	}
	defer ops.close(d)

	const (
		cols  = 512
		rows  = 128
		qDim  = 64
		kvDim = 32
		inter = 128
	)
	rng := rand.New(rand.NewSource(7))
	makeMat := func(r, c int) (hostNVFP4, []float32) {
		f := make([]float32, r*c)
		for i := range f {
			f[i] = float32(rng.NormFloat64() * 0.25)
		}
		codes, scales, gs, err := QuantizeNVFP4CPU(f, r, c)
		if err != nil {
			t.Fatal(err)
		}
		// Include a few explicit subnormal scale bytes (0x01..0x07) to test exact E4M3FN decode!
		for i := 0; i < len(scales) && i < 8; i++ {
			scales[i] = byte(i)
		}
		return hostNVFP4{codes: codes, scales: scales, scale2: gs, rows: r, cols: c}, dequantNVFP4Exact(codes, scales, gs, r, c)
	}
	x := make([]float32, cols)
	for i := range x {
		x[i] = float32(rng.NormFloat64() * 0.5)
	}

	var allocs []uint64
	defer func() {
		for _, p := range allocs {
			if p != 0 {
				_ = d.free(p)
			}
		}
	}()
	alloc := func(n int) uint64 {
		var p uint64
		if err := cudaErr("alloc", d.alloc(&p, uintptr(n))); err != nil {
			t.Fatal(err)
		}
		allocs = append(allocs, p)
		return p
	}
	upMat := func(m hostNVFP4) (uint64, uint64) {
		dc := alloc(len(m.codes))
		ds := alloc(len(m.scales))
		if err := cudaErr("htoD c", d.htoD(dc, unsafe.Pointer(&m.codes[0]), uintptr(len(m.codes)))); err != nil {
			t.Fatal(err)
		}
		if err := cudaErr("htoD s", d.htoD(ds, unsafe.Pointer(&m.scales[0]), uintptr(len(m.scales)))); err != nil {
			t.Fatal(err)
		}
		return dc, ds
	}
	checkCos := func(name string, got, want []float32) {
		t.Helper()
		var dot, ng, nw, maxAbs float64
		for i := range want {
			diff := math.Abs(float64(got[i] - want[i]))
			if diff > maxAbs {
				maxAbs = diff
			}
			dot += float64(got[i]) * float64(want[i])
			ng += float64(got[i]) * float64(got[i])
			nw += float64(want[i]) * float64(want[i])
		}
		cos := dot / (math.Sqrt(ng) * math.Sqrt(nw))
		t.Logf("%s: cosine=%.8f maxAbs=%.6g", name, cos, maxAbs)
		if cos < 0.9999 || maxAbs > 1e-3 {
			t.Fatalf("%s parity failed: cosine=%.8f maxAbs=%.6g", name, cos, maxAbs)
		}
	}
	matVec := func(w []float32, r, c int) []float32 {
		out := make([]float32, r)
		for i := 0; i < r; i++ {
			acc := 0.0
			for j := 0; j < c; j++ {
				acc += float64(w[i*c+j]) * float64(x[j])
			}
			out[i] = float32(acc)
		}
		return out
	}

	dX := alloc(len(x) * 4)
	if err := cudaErr("htoD x", d.htoD(dX, unsafe.Pointer(&x[0]), uintptr(len(x)*4))); err != nil {
		t.Fatal(err)
	}

	// 1. glimmer_nvfp4_gemv
	mW, refW := makeMat(rows, cols)
	dWC, dWS := upMat(mW)
	dOut := alloc(rows * 4)
	r32, c32 := int32(rows), int32(cols)
	ws := mW.scale2
	params := []unsafe.Pointer{
		unsafe.Pointer(&dWC), unsafe.Pointer(&dWS), unsafe.Pointer(&ws),
		unsafe.Pointer(&dX), unsafe.Pointer(&dOut), unsafe.Pointer(&r32), unsafe.Pointer(&c32),
	}
	if err := cudaErr("launch gemv", d.launch(ops.kGEMV, uint32((rows+3)/4), 1, 1, 128, 1, 1, 0, 0, &params[0], 0)); err != nil {
		t.Fatal(err)
	}
	got := make([]float32, rows)
	if err := cudaErr("dtoH gemv", d.dtoH(unsafe.Pointer(&got[0]), dOut, uintptr(rows*4))); err != nil {
		t.Fatal(err)
	}
	checkCos("glimmer_nvfp4_gemv", got, matVec(refW, rows, cols))
	// Each request must produce the same bits as a standalone projection.
	{
		xx := append([]float32(nil), x...)
		for _, v := range x {
			xx = append(xx, -v)
		}
		in, out := alloc(len(xx)*4), alloc(2*rows*4)
		if err := cudaErr("upload grouped input", d.htoD(in, unsafe.Pointer(&xx[0]), uintptr(len(xx)*4))); err != nil {
			t.Fatal(err)
		}
		params[3], params[4] = unsafe.Pointer(&in), unsafe.Pointer(&out)
		if err := cudaErr("launch grouped gemv", d.launch(ops.kGEMV, uint32((rows+3)/4), 2, 1, 128, 1, 1, 0, 0, &params[0], 0)); err != nil {
			t.Fatal(err)
		}
		y := make([]float32, 2*rows)
		if err := cudaErr("read grouped gemv", d.dtoH(unsafe.Pointer(&y[0]), out, uintptr(len(y)*4))); err != nil {
			t.Fatal(err)
		}
		for i, v := range got {
			if y[i] != v || y[rows+i] != -v {
				t.Fatalf("grouped gemv row %d: %g %g, want +/- %g", i, y[i], y[rows+i], v)
			}
		}
	}

	// 2. glimmer_nvfp4_qkv_gate_gemv
	mQ, refQ := makeMat(qDim, cols)
	mK, refK := makeMat(kvDim, cols)
	mV, refV := makeMat(kvDim, cols)
	mG, refG := makeMat(qDim, cols)
	dQC, dQS := upMat(mQ)
	dKC, dKS := upMat(mK)
	dVC, dVS := upMat(mV)
	dGC, dGS := upMat(mG)
	dOQ, dOK, dOV, dOG := alloc(qDim*4), alloc(kvDim*4), alloc(kvDim*4), alloc(qDim*4)
	qd32, kvd32 := int32(qDim), int32(kvDim)
	qs, ks, vs, gs := mQ.scale2, mK.scale2, mV.scale2, mG.scale2
	pQKV := []unsafe.Pointer{
		unsafe.Pointer(&dQC), unsafe.Pointer(&dQS), unsafe.Pointer(&qs),
		unsafe.Pointer(&dKC), unsafe.Pointer(&dKS), unsafe.Pointer(&ks),
		unsafe.Pointer(&dVC), unsafe.Pointer(&dVS), unsafe.Pointer(&vs),
		unsafe.Pointer(&dGC), unsafe.Pointer(&dGS), unsafe.Pointer(&gs),
		unsafe.Pointer(&dX),
		unsafe.Pointer(&dOQ), unsafe.Pointer(&dOK), unsafe.Pointer(&dOV), unsafe.Pointer(&dOG),
		unsafe.Pointer(&qd32), unsafe.Pointer(&kvd32), unsafe.Pointer(&c32),
	}
	if err := cudaErr("launch qkv_gate", d.launch(ops.kQKVGateGEMV, uint32((2*qDim+2*kvDim+3)/4), 1, 1, 128, 1, 1, 0, 0, &pQKV[0], 0)); err != nil {
		t.Fatal(err)
	}
	gotQ := make([]float32, qDim)
	gotK := make([]float32, kvDim)
	gotV := make([]float32, kvDim)
	gotG := make([]float32, qDim)
	_ = d.dtoH(unsafe.Pointer(&gotQ[0]), dOQ, uintptr(qDim*4))
	_ = d.dtoH(unsafe.Pointer(&gotK[0]), dOK, uintptr(kvDim*4))
	_ = d.dtoH(unsafe.Pointer(&gotV[0]), dOV, uintptr(kvDim*4))
	_ = d.dtoH(unsafe.Pointer(&gotG[0]), dOG, uintptr(qDim*4))
	checkCos("qkv_gate.Q", gotQ, matVec(refQ, qDim, cols))
	checkCos("qkv_gate.K", gotK, matVec(refK, kvDim, cols))
	checkCos("qkv_gate.V", gotV, matVec(refV, kvDim, cols))
	checkCos("qkv_gate.Gate", gotG, matVec(refG, qDim, cols))

	// 3. glimmer_nvfp4_gate_up_swiglu_gemv
	mMG, refMG := makeMat(inter, cols)
	mMU, refMU := makeMat(inter, cols)
	dMGC, dMGS := upMat(mMG)
	dMUC, dMUS := upMat(mMU)
	dAct := alloc(inter * 4)
	i32 := int32(inter)
	mgs, mus := mMG.scale2, mMU.scale2
	pGU := []unsafe.Pointer{
		unsafe.Pointer(&dMGC), unsafe.Pointer(&dMGS), unsafe.Pointer(&mgs),
		unsafe.Pointer(&dMUC), unsafe.Pointer(&dMUS), unsafe.Pointer(&mus),
		unsafe.Pointer(&dX), unsafe.Pointer(&dAct),
		unsafe.Pointer(&i32), unsafe.Pointer(&c32),
	}
	if err := cudaErr("launch gate_up", d.launch(ops.kGateUpSwiGLUGEMV, uint32((inter+3)/4), 1, 1, 128, 1, 1, 0, 0, &pGU[0], 0)); err != nil {
		t.Fatal(err)
	}
	gotAct := make([]float32, inter)
	_ = d.dtoH(unsafe.Pointer(&gotAct[0]), dAct, uintptr(inter*4))
	wantG := matVec(refMG, inter, cols)
	wantU := matVec(refMU, inter, cols)
	wantAct := make([]float32, inter)
	for i := range wantAct {
		wantAct[i] = float32(float64(wantG[i]) / (1.0 + math.Exp(-float64(wantG[i]))) * float64(wantU[i]))
	}
	checkCos("glimmer_nvfp4_gate_up_swiglu_gemv", gotAct, wantAct)

	// 4. 2-stage raw-logit lm_head argmax
	dBV := alloc(glimmerLMHeadArgmaxGrid * 4)
	dBI := alloc(glimmerLMHeadArgmaxGrid * 4)
	dBestID := alloc(4)
	dBestVal := alloc(4)
	grid32 := int32(glimmerLMHeadArgmaxGrid)
	outMult, softcap := float32(0.196116135), float32(20.0)
	pS1 := []unsafe.Pointer{
		unsafe.Pointer(&dWC), unsafe.Pointer(&dWS), unsafe.Pointer(&ws),
		unsafe.Pointer(&dX), unsafe.Pointer(&r32), unsafe.Pointer(&c32),
		unsafe.Pointer(&dBV), unsafe.Pointer(&dBI),
	}
	if err := cudaErr("launch lmhead s1", d.launch(ops.kLMHeadArgmax1, uint32(glimmerLMHeadArgmaxGrid), 1, 1, 128, 1, 1, 0, 0, &pS1[0], 0)); err != nil {
		t.Fatal(err)
	}
	pS2 := []unsafe.Pointer{
		unsafe.Pointer(&dBV), unsafe.Pointer(&dBI), unsafe.Pointer(&grid32),
		unsafe.Pointer(&outMult), unsafe.Pointer(&softcap),
		unsafe.Pointer(&dBestID), unsafe.Pointer(&dBestVal),
	}
	if err := cudaErr("launch lmhead s2", d.launch(ops.kLMHeadArgmax2, 1, 1, 1, 512, 1, 1, 0, 0, &pS2[0], 0)); err != nil {
		t.Fatal(err)
	}
	var gotID int32
	_ = d.dtoH(unsafe.Pointer(&gotID), dBestID, 4)
	wantLogits := matVec(refW, rows, cols)
	wantID := 0
	for i := 1; i < len(wantLogits); i++ {
		if wantLogits[i] > wantLogits[wantID] {
			wantID = i
		}
	}
	if int(gotID) != wantID {
		t.Fatalf("lmhead argmax id = %d, want %d (got=%f want=%f)", gotID, wantID, wantLogits[gotID], wantLogits[wantID])
	}
	t.Logf("lmhead_argmax_2stage: matched id=%d val=%.6f | hasGraphs=%v hasPinned=%v hasDtoD=%v",
		gotID, wantLogits[wantID], d.hasGraphs, d.hasPinned, d.hasDtoD)

	// Exercise partial row and token tiles as well as both MMA halves. Keep
	// launches on the thread holding the CUDA context. The CPU reference
	// rounds x to BF16, then accumulates in float64. E2M1 * E4M3 is exact
	// in BF16, and the per-tensor scale applies after the dot product.
	{
		const m, k = 73, 272
		w, _ := makeMat(m, k)
		decoded := dequantNVFP4Exact(w.codes, w.scales, 1, m, k)
		codes, scales := upMat(w)
		r, c := int32(m), int32(k)
		for _, batch := range []int{1, 3, 8, 16, 17, 65} {
			x := make([]float32, k*batch)
			for i := range x {
				x[i] = float32(rng.NormFloat64() * 0.5)
			}
			input := alloc(len(x) * 4)
			if err := cudaErr("htoD a16 input", d.htoD(input, unsafe.Pointer(&x[0]), uintptr(len(x)*4))); err != nil {
				t.Fatal(err)
			}
			for i, f := range x {
				u := math.Float32bits(f)
				x[i] = math.Float32frombits((u + 0x7fff + (u >> 16 & 1)) & 0xffff0000)
			}
			b := int32(batch)
			// Poison the expected output and guard an entire trailing tile.
			y := make([]float32, m*batch+128*16)
			for i := range y {
				y[i] = float32(math.NaN())
			}
			output := alloc(len(y) * 4)
			if err := cudaErr("htoD a16 guard", d.htoD(output, unsafe.Pointer(&y[0]), uintptr(len(y)*4))); err != nil {
				t.Fatal(err)
			}
			args := []unsafe.Pointer{
				unsafe.Pointer(&codes), unsafe.Pointer(&scales), unsafe.Pointer(&w.scale2),
				unsafe.Pointer(&input), unsafe.Pointer(&output), unsafe.Pointer(&r), unsafe.Pointer(&c), unsafe.Pointer(&b),
			}
			if err := cudaErr("launch gemm_a16", d.launch(ops.kGEMMA16, (m+63)/64, uint32((batch+15)/16), 1, 128, 1, 1, 0, 0, &args[0], 0)); err != nil {
				t.Fatal(err)
			}
			if err := cudaErr("dtoH a16", d.dtoH(unsafe.Pointer(&y[0]), output, uintptr(len(y)*4))); err != nil {
				t.Fatal(err)
			}
			var maxErr float64
			for i, got := range y[:m*batch] {
				var dot float64
				for j := 0; j < k; j++ {
					dot += float64(decoded[(i%m)*k+j]) * float64(x[(i/m)*k+j])
				}
				want := dot * float64(w.scale2)
				diff := math.Abs(float64(got) - want)
				if !(diff < 1e-5) {
					t.Fatalf("gemm_a16 batch %d, token %d, row %d: got %g want %g", batch, i/m, i%m, got, want)
				}
				maxErr = math.Max(maxErr, diff)
			}
			for i, v := range y[m*batch:] {
				if !math.IsNaN(float64(v)) {
					t.Fatalf("gemm_a16 batch %d: out-of-bounds write at offset %d", batch, m*batch+i)
				}
			}
			t.Logf("glimmer_nvfp4_gemm_a16 batch=%d maxAbs=%.6g", batch, maxErr)
		}
	}

	runtime.KeepAlive(params)
	runtime.KeepAlive(pQKV)
	runtime.KeepAlive(pGU)
	runtime.KeepAlive(pS1)
	runtime.KeepAlive(pS2)
}

func f32ToF16Bits(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xff) - 127 + 15
	mant := bits & 0x7fffff
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7c00
	}
	return sign | uint16(exp<<10) | uint16(mant>>13)
}

func TestGlimmerWaveUKernelsParity(t *testing.T) {
	lib, d, dev, info, err := openDriver(0)
	if err != nil || !info.Available || info.SMMajor < 12 {
		t.Skipf("SM120 CUDA unavailable: %v", err)
	}
	defer func() { _ = purego.Dlclose(lib) }()
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	var ctx uintptr
	if err := cudaErr("retain", d.retain(&ctx, dev)); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = d.release(dev) }()
	if err := cudaErr("push", d.push(ctx)); err != nil {
		t.Fatal(err)
	}
	defer func() { var p uintptr; _ = d.pop(&p) }()

	ops, err := compileGlimmerOps(d, info.SMMajor, info.SMMinor)
	if err != nil {
		t.Fatalf("compileGlimmerOps failed: %v", err)
	}
	defer ops.close(d)

	var allocs []uint64
	defer func() {
		for _, p := range allocs {
			if p != 0 {
				_ = d.free(p)
			}
		}
	}()
	alloc := func(n int) uint64 {
		var p uint64
		if err := cudaErr("alloc", d.alloc(&p, uintptr(n))); err != nil {
			t.Fatal(err)
		}
		allocs = append(allocs, p)
		return p
	}
	checkParity := func(name string, got, want []float32, maxTol float64) {
		t.Helper()
		var dot, ng, nw, maxAbs float64
		for i := range want {
			diff := math.Abs(float64(got[i] - want[i]))
			if diff > maxAbs {
				maxAbs = diff
			}
			dot += float64(got[i]) * float64(want[i])
			ng += float64(got[i]) * float64(got[i])
			nw += float64(want[i]) * float64(want[i])
		}
		cos := dot / (math.Sqrt(ng) * math.Sqrt(nw))
		t.Logf("%s: cosine=%.8f maxAbs=%.6g", name, cos, maxAbs)
		if cos < 0.99999 || maxAbs > maxTol || math.IsNaN(cos) {
			t.Fatalf("%s parity failed: cosine=%.8f maxAbs=%.6g (tol=%.6g)", name, cos, maxAbs, maxTol)
		}
	}

	const (
		nQ, nKV, hd = 32, 2, 128
		qDim        = nQ * hd
		kvDim       = nKV * hd
		maxSlots    = 2048
		splits      = 32
	)
	rng := rand.New(rand.NewSource(99))
	kHost := make([]uint16, maxSlots*kvDim)
	vHost := make([]uint16, maxSlots*kvDim)
	for i := range kHost {
		kHost[i] = f32ToF16Bits(float32(rng.NormFloat64() * 0.5))
		vHost[i] = f32ToF16Bits(float32(rng.NormFloat64() * 0.5))
	}
	qHost := make([]float32, qDim)
	gHost := make([]float32, qDim)
	for i := range qHost {
		qHost[i] = float32(rng.NormFloat64() * 0.5)
		gHost[i] = float32(rng.NormFloat64() * 1.0)
	}
	dKC := alloc(len(kHost) * 2)
	dVC := alloc(len(vHost) * 2)
	dQ := alloc(qDim * 4)
	dG := alloc(qDim * 4)
	dOutRef := alloc(qDim * 4)
	dOutNew := alloc(qDim * 4)
	dSplitM := alloc(nQ * splits * 4)
	dSplitL := alloc(nQ * splits * 4)
	dSplitO := alloc(nQ * splits * hd * 4)
	dState := alloc(8)
	_ = d.htoD(dKC, unsafe.Pointer(&kHost[0]), uintptr(len(kHost)*2))
	_ = d.htoD(dVC, unsafe.Pointer(&vHost[0]), uintptr(len(vHost)*2))
	_ = d.htoD(dQ, unsafe.Pointer(&qHost[0]), uintptr(qDim*4))
	_ = d.htoD(dG, unsafe.Pointer(&gHost[0]), uintptr(qDim*4))

	nq32, nkv32, hd32 := int32(nQ), int32(nKV), int32(hd)
	ms32, isl32, sw32, sp32 := int32(maxSlots), int32(1), int32(maxSlots), int32(splits)
	attnScale := float32(1.0 / math.Sqrt(float64(hd)))

	// A three-row tile at positions 5..7 crosses a six-row ring. Each
	// query sees just four positions. Zero scores give uniform attention,
	// and the zero gate halves the result.
	{
		const tile, stride, window, base = 3, 6, 4, 5
		zeros := make([]float32, tile*qDim)
		values := make([]uint16, stride*kvDim)
		for pos := base - window + 1; pos < base+tile; pos++ {
			for i := range kvDim {
				values[(pos%stride)*kvDim+i] = f32ToF16Bits(float32(pos))
			}
		}
		query, val, out := alloc(len(zeros)*4), alloc(len(values)*2), alloc(len(zeros)*4)
		if err := cudaErr("upload zeros", d.htoD(query, unsafe.Pointer(&zeros[0]), uintptr(len(zeros)*4))); err != nil {
			t.Fatal(err)
		}
		if err := cudaErr("upload ring", d.htoD(val, unsafe.Pointer(&values[0]), uintptr(len(values)*2))); err != nil {
			t.Fatal(err)
		}
		start, logical, physical := int32(base), int32(window), int32(stride)
		args := []unsafe.Pointer{
			unsafe.Pointer(&query), unsafe.Pointer(&query), unsafe.Pointer(&dKC), unsafe.Pointer(&val), unsafe.Pointer(&out),
			unsafe.Pointer(&nq32), unsafe.Pointer(&nkv32), unsafe.Pointer(&hd32),
			unsafe.Pointer(&start), unsafe.Pointer(&ms32), unsafe.Pointer(&isl32), unsafe.Pointer(&logical), unsafe.Pointer(&physical), unsafe.Pointer(&attnScale),
		}
		check := func(kernel uintptr, params []unsafe.Pointer, count int) {
			t.Helper()
			if err := cudaErr("launch wrapped attention", d.launch(kernel, nQ, uint32(count), 1, 32, 1, 1, 0, 0, &params[0], 0)); err != nil {
				t.Fatal(err)
			}
			result := make([]float32, count*qDim)
			if err := cudaErr("read wrapped attention", d.dtoH(unsafe.Pointer(&result[0]), out, uintptr(len(result)*4))); err != nil {
				t.Fatal(err)
			}
			for i, v := range result {
				want := float32(base+i/qDim)*0.5 - 0.75
				if v != want {
					t.Fatalf("wrapped attention %d rows at %d: got %g want %g", count, i, v, want)
				}
			}
		}
		check(ops.kGQAPrefillBatch, args, tile)
		meta := [2]int32{0, base}
		if err := cudaErr("upload ring metadata", d.htoD(dState, unsafe.Pointer(&meta[0]), 8)); err != nil {
			t.Fatal(err)
		}
		check(ops.kGQADecodeMultislot, append(args[:8:8], unsafe.Pointer(&dState), unsafe.Pointer(&physical), unsafe.Pointer(&logical), unsafe.Pointer(&attnScale)), 1)
	}

	// U1: Split-KV GQA parity across empty-split, partial-split, and full-context cases.
	for _, seqLen := range []int{1, 17, 65, 256, 1024, 2048} {
		seq32 := int32(seqLen)
		st := [2]int32{int32(seqLen - 1), seq32}
		_ = d.htoD(dState, unsafe.Pointer(&st[0]), 8)
		pRef := []unsafe.Pointer{
			unsafe.Pointer(&dQ), unsafe.Pointer(&dG), unsafe.Pointer(&dKC), unsafe.Pointer(&dVC), unsafe.Pointer(&dOutRef),
			unsafe.Pointer(&nq32), unsafe.Pointer(&nkv32), unsafe.Pointer(&hd32),
			unsafe.Pointer(&seq32), unsafe.Pointer(&ms32), unsafe.Pointer(&isl32), unsafe.Pointer(&sw32), unsafe.Pointer(&attnScale),
		}
		if err := cudaErr("gqa ref", d.launch(ops.kGQAGate, nQ, 1, 1, hd, 1, 1, 0, 0, &pRef[0], 0)); err != nil {
			t.Fatal(err)
		}
		pSplit := []unsafe.Pointer{
			unsafe.Pointer(&dQ), unsafe.Pointer(&dKC), unsafe.Pointer(&dVC),
			unsafe.Pointer(&dSplitM), unsafe.Pointer(&dSplitL), unsafe.Pointer(&dSplitO),
			unsafe.Pointer(&nq32), unsafe.Pointer(&nkv32), unsafe.Pointer(&hd32),
			unsafe.Pointer(&dState), unsafe.Pointer(&sp32),
			unsafe.Pointer(&ms32), unsafe.Pointer(&isl32), unsafe.Pointer(&sw32), unsafe.Pointer(&attnScale),
		}
		if err := cudaErr("gqa split", d.launch(ops.kGQASplitDev, splits, nQ/4, 1, 128, 1, 1, 0, 0, &pSplit[0], 0)); err != nil {
			t.Fatal(err)
		}
		pMerge := []unsafe.Pointer{
			unsafe.Pointer(&dSplitM), unsafe.Pointer(&dSplitL), unsafe.Pointer(&dSplitO),
			unsafe.Pointer(&dG), unsafe.Pointer(&dOutNew), unsafe.Pointer(&hd32), unsafe.Pointer(&sp32),
		}
		if err := cudaErr("gqa merge", d.launch(ops.kGQAMergeGateDev, nQ, 1, 1, hd, 1, 1, 0, 0, &pMerge[0], 0)); err != nil {
			t.Fatal(err)
		}
		gotRef := make([]float32, qDim)
		gotNew := make([]float32, qDim)
		_ = d.dtoH(unsafe.Pointer(&gotRef[0]), dOutRef, uintptr(qDim*4))
		_ = d.dtoH(unsafe.Pointer(&gotNew[0]), dOutNew, uintptr(qDim*4))
		checkParity(fmt.Sprintf("split_kv_gqa_seq%d", seqLen), gotNew, gotRef, 1e-4)
		runtime.KeepAlive(pRef)
		runtime.KeepAlive(pSplit)
		runtime.KeepAlive(pMerge)
	}

	// U2a: Zero-barrier 1-warp QK-norm + precomputed RoPE table parity vs original kernel.
	const maxRoPE = 256
	const theta = 500000.0
	ropeTbl := make([]float32, maxRoPE*(hd/2)*2)
	for pos := 0; pos < maxRoPE; pos++ {
		for i := 0; i < hd/2; i++ {
			f := float64(pos) / math.Pow(theta, float64(2*i)/float64(hd))
			ropeTbl[pos*hd+i*2] = float32(math.Cos(f))
			ropeTbl[pos*hd+i*2+1] = float32(math.Sin(f))
		}
	}
	dRoPE := alloc(len(ropeTbl) * 4)
	_ = d.htoD(dRoPE, unsafe.Pointer(&ropeTbl[0]), uintptr(len(ropeTbl)*4))
	kIn := make([]float32, kvDim)
	vIn := make([]float32, kvDim)
	for i := range kIn {
		kIn[i] = float32(rng.NormFloat64() * 0.5)
		vIn[i] = float32(rng.NormFloat64() * 0.5)
	}
	dQ1, dQ2 := alloc(qDim*4), alloc(qDim*4)
	dK1, dK2 := alloc(kvDim*4), alloc(kvDim*4)
	dV := alloc(kvDim * 4)
	_ = d.htoD(dQ1, unsafe.Pointer(&qHost[0]), uintptr(qDim*4))
	_ = d.htoD(dQ2, unsafe.Pointer(&qHost[0]), uintptr(qDim*4))
	_ = d.htoD(dK1, unsafe.Pointer(&kIn[0]), uintptr(kvDim*4))
	_ = d.htoD(dK2, unsafe.Pointer(&kIn[0]), uintptr(kvDim*4))
	_ = d.htoD(dV, unsafe.Pointer(&vIn[0]), uintptr(kvDim*4))
	pos32 := int32(137)
	stRoPE := [2]int32{pos32, pos32 + 1}
	_ = d.htoD(dState, unsafe.Pointer(&stRoPE[0]), 8)
	maxR32 := int32(maxRoPE)
	ropeT, qkScale, eps := float32(theta), float32(3.87), float32(1e-5)
	pQRRef := []unsafe.Pointer{
		unsafe.Pointer(&dQ1), unsafe.Pointer(&dK1), unsafe.Pointer(&dV), unsafe.Pointer(&dKC), unsafe.Pointer(&dVC),
		unsafe.Pointer(&nq32), unsafe.Pointer(&nkv32), unsafe.Pointer(&hd32),
		unsafe.Pointer(&pos32), unsafe.Pointer(&ms32), unsafe.Pointer(&isl32), unsafe.Pointer(&sw32),
		unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&eps),
	}
	pQRNew := []unsafe.Pointer{
		unsafe.Pointer(&dQ2), unsafe.Pointer(&dK2), unsafe.Pointer(&dV), unsafe.Pointer(&dKC), unsafe.Pointer(&dVC),
		unsafe.Pointer(&dRoPE), unsafe.Pointer(&maxR32),
		unsafe.Pointer(&nq32), unsafe.Pointer(&nkv32), unsafe.Pointer(&hd32),
		unsafe.Pointer(&dState), unsafe.Pointer(&ms32), unsafe.Pointer(&isl32), unsafe.Pointer(&sw32),
		unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&eps),
	}
	if err := cudaErr("qk ref", d.launch(ops.kQKNormRoPE, nQ+nKV, 1, 1, hd, 1, 1, 0, 0, &pQRRef[0], 0)); err != nil {
		t.Fatal(err)
	}
	if err := cudaErr("qk new", d.launch(ops.kQKNormRoPEDev, nQ+nKV, 1, 1, 32, 1, 1, 0, 0, &pQRNew[0], 0)); err != nil {
		t.Fatal(err)
	}
	q1Out := make([]float32, qDim)
	q2Out := make([]float32, qDim)
	_ = d.dtoH(unsafe.Pointer(&q1Out[0]), dQ1, uintptr(qDim*4))
	_ = d.dtoH(unsafe.Pointer(&q2Out[0]), dQ2, uintptr(qDim*4))
	checkParity("qk_norm_rope_1warp_pos137", q2Out, q1Out, 1e-4)

	// U2b: Register-resident block=512 glimmer_postnorm_add_prenorm_f32 parity vs CPU reference.
	const H = 6656
	inH := make([]float32, H)
	resH := make([]float32, H)
	wPost := make([]float32, H)
	wNext := make([]float32, H)
	for i := 0; i < H; i++ {
		inH[i] = float32(rng.NormFloat64() * 0.4)
		resH[i] = float32(rng.NormFloat64() * 0.5)
		wPost[i] = float32(rng.NormFloat64() * 0.1)
		wNext[i] = float32(rng.NormFloat64() * 0.1)
	}
	dInH, dResH, dWP, dWN, dOutH := alloc(H*4), alloc(H*4), alloc(H*4), alloc(H*4), alloc(H*4)
	_ = d.htoD(dInH, unsafe.Pointer(&inH[0]), H*4)
	_ = d.htoD(dResH, unsafe.Pointer(&resH[0]), H*4)
	_ = d.htoD(dWP, unsafe.Pointer(&wPost[0]), H*4)
	_ = d.htoD(dWN, unsafe.Pointer(&wNext[0]), H*4)
	h32, postEps, preEps, one32 := int32(H), float32(1e-8), float32(1e-5), int32(1)
	pPA := []unsafe.Pointer{
		unsafe.Pointer(&dInH), unsafe.Pointer(&dWP), unsafe.Pointer(&dResH),
		unsafe.Pointer(&dWN), unsafe.Pointer(&dOutH),
		unsafe.Pointer(&h32), unsafe.Pointer(&postEps), unsafe.Pointer(&preEps), unsafe.Pointer(&one32),
	}
	if err := cudaErr("postadd_prenorm", d.launch(ops.kPostAddPrenorm, 1, 1, 1, 512, 1, 1, 0, 0, &pPA[0], 0)); err != nil {
		t.Fatal(err)
	}
	gotRes := make([]float32, H)
	gotOut := make([]float32, H)
	_ = d.dtoH(unsafe.Pointer(&gotRes[0]), dResH, H*4)
	_ = d.dtoH(unsafe.Pointer(&gotOut[0]), dOutH, H*4)
	var ssPost, ssPre float64
	for i := 0; i < H; i++ {
		ssPost += float64(inH[i]) * float64(inH[i])
	}
	invPost := 1.0 / math.Sqrt(ssPost/float64(H)+float64(postEps))
	wantRes := make([]float32, H)
	for i := 0; i < H; i++ {
		r := float64(resH[i]) + float64(inH[i])*invPost*(1.0+float64(wPost[i]))
		wantRes[i] = float32(r)
		ssPre += r * r
	}
	invPre := 1.0 / math.Sqrt(ssPre/float64(H)+float64(preEps))
	wantOut := make([]float32, H)
	for i := 0; i < H; i++ {
		wantOut[i] = float32(float64(wantRes[i]) * invPre * (1.0 + float64(wNext[i])))
	}
	checkParity("postadd_prenorm_512_res", gotRes, wantRes, 1e-5)
	checkParity("postadd_prenorm_512_out", gotOut, wantOut, 1e-5)

	runtime.KeepAlive(pQRRef)
	runtime.KeepAlive(pQRNew)
	runtime.KeepAlive(pPA)
}
