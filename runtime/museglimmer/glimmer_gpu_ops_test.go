//go:build linux && (amd64 || arm64)

package museglimmer

import (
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

	runtime.KeepAlive(params)
	runtime.KeepAlive(pQKV)
	runtime.KeepAlive(pGU)
	runtime.KeepAlive(pS1)
	runtime.KeepAlive(pS2)
}
