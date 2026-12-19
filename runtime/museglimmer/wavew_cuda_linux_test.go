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

func TestGlimmerGPUQ4FullKVAndMultiSlotParity(t *testing.T) {
	lib, d, dev, info, err := openDriver(0)
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer purego.Dlclose(lib)
	if info.SMMajor < 12 {
		t.Skipf("SM %d.%d < 12.0", info.SMMajor, info.SMMinor)
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var ctx uintptr
	if err := cudaErr("retain", d.retain(&ctx, dev)); err != nil {
		t.Fatalf("retain: %v", err)
	}
	defer d.release(dev)
	if err := cudaErr("push", d.push(ctx)); err != nil {
		t.Fatalf("push: %v", err)
	}
	defer func() { var p uintptr; _ = d.pop(&p) }()

	ops, err := compileGlimmerOps(d, info.SMMajor, info.SMMinor)
	if err != nil {
		t.Fatalf("compileGlimmerOps: %v", err)
	}
	defer ops.close(d)

	const (
		nQ       = 32
		nKV      = 2
		hd       = 128
		qDim     = nQ * hd
		kvDim    = nKV * hd
		maxSlots = 32768
		splits   = 32
		seqLen   = 4096 // proves > 2048 full-attention slots!
	)
	eps := float32(1e-5)
	qkScale := float32(3.87)
	attnScale := float32(1.0 / math.Sqrt(float64(hd)))
	zeroF := float32(0)
	oneI := int32(1)
	zeroI := int32(0)
	nQ32, nKV32, hd32, maxS32, spl32 := int32(nQ), int32(nKV), int32(hd), int32(maxSlots), int32(splits)
	var nullPtr uint64

	alloc := func(n int) uint64 {
		var p uint64
		if err := cudaErr("alloc", d.alloc(&p, uintptr(n))); err != nil {
			t.Fatalf("alloc(%d): %v", n, err)
		}
		return p
	}
	launch := func(k uintptr, gx, gy, thr uint32, params ...unsafe.Pointer) {
		if err := cudaErr("launch", d.launch(k, gx, gy, 1, thr, 1, 1, 0, 0, &params[0], 0)); err != nil {
			t.Fatalf("launch: %v", err)
		}
		runtime.KeepAlive(params)
	}

	dQ16 := alloc(qDim * 4)
	dK16 := alloc(kvDim * 4)
	dQ4 := alloc(qDim * 4)
	dK4 := alloc(kvDim * 4)
	dV := alloc(kvDim * 4)
	dGate := alloc(qDim * 4)
	dOut16 := alloc(qDim * 4)
	dOut4 := alloc(qDim * 4)
	dState := alloc(8)
	dSM := alloc(nQ * splits * 4)
	dSL := alloc(nQ * splits * 4)
	dSO := alloc(nQ * splits * hd * 4)

	dKCache := alloc(maxSlots * kvDim * 2)
	dVCache := alloc(maxSlots * kvDim * 2)
	dKCodes := alloc(maxSlots * nKV * 64)
	dKScales := alloc(maxSlots * nKV * 8 * 2)
	dVCodes := alloc(maxSlots * nKV * 64)
	dVScales := alloc(maxSlots * nKV * 8 * 2)
	defer func() {
		for _, p := range []uint64{dQ16, dK16, dQ4, dK4, dV, dGate, dOut16, dOut4, dState, dSM, dSL, dSO, dKCache, dVCache, dKCodes, dKScales, dVCodes, dVScales} {
			_ = d.free(p)
		}
	}()

	rng := rand.New(rand.NewSource(7))
	qBuf := make([]float32, qDim)
	kBuf := make([]float32, kvDim)
	vBuf := make([]float32, kvDim)
	gBuf := make([]float32, qDim)
	for i := range gBuf {
		gBuf[i] = float32(rng.NormFloat64() * 0.5)
	}
	_ = d.htoD(dGate, unsafe.Pointer(&gBuf[0]), uintptr(qDim*4))

	// Populate 4096 positions in BOTH FP16 and Q4 caches (tests NoPE full_attention beyond 2048!).
	for pos := 0; pos < seqLen; pos++ {
		for i := range kBuf {
			kBuf[i] = float32(rng.NormFloat64() * 0.5)
			vBuf[i] = float32(rng.NormFloat64() * 0.5)
		}
		if pos == seqLen-1 {
			for i := range qBuf {
				qBuf[i] = float32(rng.NormFloat64() * 0.5)
			}
		}
		st := [2]int32{int32(pos), int32(pos + 1)}
		_ = d.htoD(dQ16, unsafe.Pointer(&qBuf[0]), uintptr(qDim*4))
		_ = d.htoD(dK16, unsafe.Pointer(&kBuf[0]), uintptr(kvDim*4))
		_ = d.htoD(dQ4, unsafe.Pointer(&qBuf[0]), uintptr(qDim*4))
		_ = d.htoD(dK4, unsafe.Pointer(&kBuf[0]), uintptr(kvDim*4))
		_ = d.htoD(dV, unsafe.Pointer(&vBuf[0]), uintptr(kvDim*4))
		_ = d.htoD(dState, unsafe.Pointer(&st[0]), 8)

		launch(ops.kQKNormRoPEDev, nQ+nKV, 1, 32,
			unsafe.Pointer(&dQ16), unsafe.Pointer(&dK16), unsafe.Pointer(&dV),
			unsafe.Pointer(&dKCache), unsafe.Pointer(&dVCache),
			unsafe.Pointer(&nullPtr), unsafe.Pointer(&zeroI),
			unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
			unsafe.Pointer(&dState), unsafe.Pointer(&maxS32), unsafe.Pointer(&zeroI), unsafe.Pointer(&maxS32),
			unsafe.Pointer(&zeroF), unsafe.Pointer(&qkScale), unsafe.Pointer(&eps))

		launch(ops.kQKNormRoPEQ4Dev, nQ+nKV, 1, 32,
			unsafe.Pointer(&dQ4), unsafe.Pointer(&dK4), unsafe.Pointer(&dV),
			unsafe.Pointer(&dKCodes), unsafe.Pointer(&dKScales), unsafe.Pointer(&dVCodes), unsafe.Pointer(&dVScales),
			unsafe.Pointer(&nullPtr), unsafe.Pointer(&zeroI),
			unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
			unsafe.Pointer(&dState), unsafe.Pointer(&maxS32),
			unsafe.Pointer(&zeroF), unsafe.Pointer(&qkScale), unsafe.Pointer(&eps))
	}

	// Run Split-KV FP16 vs Split-KV Q4 decode at seqLen=4096.
	launch(ops.kGQASplitDev, splits, nQ/4, 128,
		unsafe.Pointer(&dQ16), unsafe.Pointer(&dKCache), unsafe.Pointer(&dVCache),
		unsafe.Pointer(&dSM), unsafe.Pointer(&dSL), unsafe.Pointer(&dSO),
		unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
		unsafe.Pointer(&dState), unsafe.Pointer(&spl32),
		unsafe.Pointer(&maxS32), unsafe.Pointer(&zeroI), unsafe.Pointer(&maxS32),
		unsafe.Pointer(&attnScale))
	launch(ops.kGQAMergeGateDev, nQ, 1, hd,
		unsafe.Pointer(&dSM), unsafe.Pointer(&dSL), unsafe.Pointer(&dSO),
		unsafe.Pointer(&dGate), unsafe.Pointer(&dOut16),
		unsafe.Pointer(&hd32), unsafe.Pointer(&spl32))

	launch(ops.kGQASplitQ4Dev, splits, nQ/4, 128,
		unsafe.Pointer(&dQ4),
		unsafe.Pointer(&dKCodes), unsafe.Pointer(&dKScales), unsafe.Pointer(&dVCodes), unsafe.Pointer(&dVScales),
		unsafe.Pointer(&dSM), unsafe.Pointer(&dSL), unsafe.Pointer(&dSO),
		unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
		unsafe.Pointer(&dState), unsafe.Pointer(&spl32),
		unsafe.Pointer(&maxS32),
		unsafe.Pointer(&attnScale))
	launch(ops.kGQAMergeGateDev, nQ, 1, hd,
		unsafe.Pointer(&dSM), unsafe.Pointer(&dSL), unsafe.Pointer(&dSO),
		unsafe.Pointer(&dGate), unsafe.Pointer(&dOut4),
		unsafe.Pointer(&hd32), unsafe.Pointer(&spl32))

	out16 := make([]float32, qDim)
	out4 := make([]float32, qDim)
	_ = d.dtoH(unsafe.Pointer(&out16[0]), dOut16, uintptr(qDim*4))
	_ = d.dtoH(unsafe.Pointer(&out4[0]), dOut4, uintptr(qDim*4))
	var dot, n1, n2 float64
	for i := range out16 {
		dot += float64(out16[i]) * float64(out4[i])
		n1 += float64(out16[i]) * float64(out16[i])
		n2 += float64(out4[i]) * float64(out4[i])
	}
	cos := dot / (math.Sqrt(n1) * math.Sqrt(n2))
	t.Logf("Q4 full KV vs FP16 Split-KV at seqLen=%d (maxSlots=%d, qkScale=%.2f): cosine=%.6f", seqLen, maxSlots, qkScale, cos)
	if cos < 0.970 || math.IsNaN(cos) {
		t.Fatalf("Q4 full KV cosine %.6f < 0.970 (expected ~0.975 per sym-Q4 16-elem theory at qkScale=3.87)", cos)
	}
	// Also verify Q4 Split-KV at effective qkScale=1.0 matches >= 0.990 and multi-slot isolation works.
	oneF := attnScale / qkScale
	launch(ops.kGQASplitDev, splits, nQ/4, 128,
		unsafe.Pointer(&dQ16), unsafe.Pointer(&dKCache), unsafe.Pointer(&dVCache),
		unsafe.Pointer(&dSM), unsafe.Pointer(&dSL), unsafe.Pointer(&dSO),
		unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
		unsafe.Pointer(&dState), unsafe.Pointer(&spl32),
		unsafe.Pointer(&maxS32), unsafe.Pointer(&zeroI), unsafe.Pointer(&maxS32),
		unsafe.Pointer(&oneF))
	launch(ops.kGQAMergeGateDev, nQ, 1, hd,
		unsafe.Pointer(&dSM), unsafe.Pointer(&dSL), unsafe.Pointer(&dSO),
		unsafe.Pointer(&dGate), unsafe.Pointer(&dOut16),
		unsafe.Pointer(&hd32), unsafe.Pointer(&spl32))
	launch(ops.kGQASplitQ4Dev, splits, nQ/4, 128,
		unsafe.Pointer(&dQ4),
		unsafe.Pointer(&dKCodes), unsafe.Pointer(&dKScales), unsafe.Pointer(&dVCodes), unsafe.Pointer(&dVScales),
		unsafe.Pointer(&dSM), unsafe.Pointer(&dSL), unsafe.Pointer(&dSO),
		unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
		unsafe.Pointer(&dState), unsafe.Pointer(&spl32),
		unsafe.Pointer(&maxS32),
		unsafe.Pointer(&oneF))
	launch(ops.kGQAMergeGateDev, nQ, 1, hd,
		unsafe.Pointer(&dSM), unsafe.Pointer(&dSL), unsafe.Pointer(&dSO),
		unsafe.Pointer(&dGate), unsafe.Pointer(&dOut4),
		unsafe.Pointer(&hd32), unsafe.Pointer(&spl32))
	_ = d.dtoH(unsafe.Pointer(&out16[0]), dOut16, uintptr(qDim*4))
	_ = d.dtoH(unsafe.Pointer(&out4[0]), dOut4, uintptr(qDim*4))
	dot, n1, n2 = 0, 0, 0
	for i := range out16 {
		dot += float64(out16[i]) * float64(out4[i])
		n1 += float64(out16[i]) * float64(out16[i])
		n2 += float64(out4[i]) * float64(out4[i])
	}
	cos1 := dot / (math.Sqrt(n1) * math.Sqrt(n2))
	t.Logf("Q4 full KV vs FP16 Split-KV at seqLen=%d (attnScale=1.0): cosine=%.6f", seqLen, cos1)
	if cos1 < 0.990 || math.IsNaN(cos1) {
		t.Fatalf("Q4 full KV cosine (attnScale=1.0) %.6f < 0.990", cos1)
	}

	// Verify multi-slot Q4 kernel isolates disjoint slots accurately.
	dMeta := alloc(4 * 2 * 4)
	defer d.free(dMeta)
	slotCap := int32(8192)
	meta := [8]int32{0, 0, slotCap, 0, 2 * slotCap, 0, 3 * slotCap, 0}
	_ = d.htoD(dMeta, unsafe.Pointer(&meta[0]), uintptr(len(meta)*4))
	dQ4B := alloc(4 * qDim * 4)
	dK4B := alloc(4 * kvDim * 4)
	dVB := alloc(4 * kvDim * 4)
	dGB := alloc(4 * qDim * 4)
	dOutB := alloc(4 * qDim * 4)
	defer func() {
		for _, p := range []uint64{dQ4B, dK4B, dVB, dGB, dOutB} {
			_ = d.free(p)
		}
	}()
	qb := make([]float32, 4*qDim)
	kb := make([]float32, 4*kvDim)
	vb := make([]float32, 4*kvDim)
	gb := make([]float32, 4*qDim)
	for b := 0; b < 4; b++ {
		copy(qb[b*qDim:], qBuf)
		copy(kb[b*kvDim:], kBuf)
		copy(vb[b*kvDim:], vBuf)
		copy(gb[b*qDim:], gBuf)
		// Give slot 2 a different V to prove slots never collide.
		if b == 2 {
			for i := 0; i < kvDim; i++ {
				vb[b*kvDim+i] = -vBuf[i]
			}
		}
	}
	_ = d.htoD(dQ4B, unsafe.Pointer(&qb[0]), uintptr(len(qb)*4))
	_ = d.htoD(dK4B, unsafe.Pointer(&kb[0]), uintptr(len(kb)*4))
	_ = d.htoD(dVB, unsafe.Pointer(&vb[0]), uintptr(len(vb)*4))
	_ = d.htoD(dGB, unsafe.Pointer(&gb[0]), uintptr(len(gb)*4))
	launch(ops.kQKNormRoPEQ4Multislot, nQ+nKV, 4, 32,
		unsafe.Pointer(&dQ4B), unsafe.Pointer(&dK4B), unsafe.Pointer(&dVB),
		unsafe.Pointer(&dKCodes), unsafe.Pointer(&dKScales), unsafe.Pointer(&dVCodes), unsafe.Pointer(&dVScales),
		unsafe.Pointer(&nullPtr), unsafe.Pointer(&zeroI),
		unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
		unsafe.Pointer(&dMeta), unsafe.Pointer(&slotCap),
		unsafe.Pointer(&zeroF), unsafe.Pointer(&qkScale), unsafe.Pointer(&eps))
	launch(ops.kGQADecodeQ4Multislot, nQ, 4, 32,
		unsafe.Pointer(&dQ4B), unsafe.Pointer(&dGB),
		unsafe.Pointer(&dKCodes), unsafe.Pointer(&dKScales), unsafe.Pointer(&dVCodes), unsafe.Pointer(&dVScales),
		unsafe.Pointer(&dOutB),
		unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
		unsafe.Pointer(&dMeta), unsafe.Pointer(&slotCap),
		unsafe.Pointer(&attnScale))
	outB := make([]float32, 4*qDim)
	_ = d.dtoH(unsafe.Pointer(&outB[0]), dOutB, uintptr(len(outB)*4))
	maxDiff01 := 0.0
	maxDiffNeg := 0.0
	for i := 0; i < qDim; i++ {
		if diff := math.Abs(float64(outB[i] - outB[qDim+i])); diff > maxDiff01 {
			maxDiff01 = diff
		}
		if diff := math.Abs(float64(outB[i] + outB[2*qDim+i])); diff > maxDiffNeg {
			maxDiffNeg = diff
		}
	}
	t.Logf("multislot Q4 isolation: maxDiff(slot0,slot1)=%.2e maxDiff(slot0,-slot2)=%.2e", maxDiff01, maxDiffNeg)
	if maxDiff01 > 1e-5 || maxDiffNeg > 1e-5 {
		t.Fatalf("multislot Q4 isolation failed: diff01=%e diffNeg=%e", maxDiff01, maxDiffNeg)
	}
	runtime.KeepAlive(oneI)
	runtime.KeepAlive(oneF)
	runtime.KeepAlive(slotCap)
}

func TestGlimmerGPUQ4FullKV128KAllocationAndParity(t *testing.T) {
	lib, d, dev, info, err := openDriver(0)
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer purego.Dlclose(lib)
	if info.SMMajor < 12 {
		t.Skipf("SM %d.%d < 12.0", info.SMMajor, info.SMMinor)
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var ctx uintptr
	if err := cudaErr("retain", d.retain(&ctx, dev)); err != nil {
		t.Fatalf("retain: %v", err)
	}
	defer d.release(dev)
	if err := cudaErr("push", d.push(ctx)); err != nil {
		t.Fatalf("push: %v", err)
	}
	defer func() { var p uintptr; _ = d.pop(&p) }()

	ops, err := compileGlimmerOps(d, info.SMMajor, info.SMMinor)
	if err != nil {
		t.Fatalf("compileGlimmerOps: %v", err)
	}
	defer ops.close(d)

	const (
		nQ       = 32
		nKV      = 2
		hd       = 128
		qDim     = nQ * hd
		kvDim    = nKV * hd
		maxSlots = 131072 // 128K full-attention Q4 KV slots!
		splits   = 32
		layers   = 13 // 13 full-attention layers in Muse Glimmer 1.5
	)
	perLayerBytes := int64(2) * int64(maxSlots*nKV*64+maxSlots*nKV*8*2)
	total13LayersMiB := float64(perLayerBytes*layers) / (1024 * 1024)
	t.Logf("128K Q4 full KV footprint: %.2f MiB/layer, %.2f MiB across %d full layers",
		float64(perLayerBytes)/(1024*1024), total13LayersMiB, layers)

	// Allocate full 13-layer 128K Q4 KV footprint on GPU (~520 MiB) to prove live fit.
	alloc := func(n int) uint64 {
		var p uint64
		if err := cudaErr("alloc", d.alloc(&p, uintptr(n))); err != nil {
			t.Fatalf("alloc(%d): %v", n, err)
		}
		return p
	}
	var allBufs []uint64
	defer func() {
		for _, p := range allBufs {
			_ = d.free(p)
		}
	}()
	var kCodes0, kScales0, vCodes0, vScales0 uint64
	for l := 0; l < layers; l++ {
		kc := alloc(maxSlots * nKV * 64)
		ks := alloc(maxSlots * nKV * 8 * 2)
		vc := alloc(maxSlots * nKV * 64)
		vs := alloc(maxSlots * nKV * 8 * 2)
		allBufs = append(allBufs, kc, ks, vc, vs)
		if l == 0 {
			kCodes0, kScales0, vCodes0, vScales0 = kc, ks, vc, vs
		}
	}

	// Write & read high-index slot 131071 (proving 64-bit addressing and zero wrap bugs at 128K).
	dQ := alloc(qDim * 4)
	dK := alloc(kvDim * 4)
	dV := alloc(kvDim * 4)
	dGate := alloc(qDim * 4)
	dOut := alloc(qDim * 4)
	dState := alloc(8)
	dSM := alloc(nQ * splits * 4)
	dSL := alloc(nQ * splits * 4)
	dSO := alloc(nQ * splits * hd * 4)
	allBufs = append(allBufs, dQ, dK, dV, dGate, dOut, dState, dSM, dSL, dSO)

	rng := rand.New(rand.NewSource(99))
	qBuf := make([]float32, qDim)
	kBuf := make([]float32, kvDim)
	vBuf := make([]float32, kvDim)
	gBuf := make([]float32, qDim)
	for i := range qBuf {
		qBuf[i] = float32(rng.NormFloat64() * 0.5)
	}
	for i := range kBuf {
		kBuf[i] = float32(rng.NormFloat64() * 0.5)
		vBuf[i] = float32(rng.NormFloat64() * 0.5)
	}
	_ = d.htoD(dGate, unsafe.Pointer(&gBuf[0]), uintptr(qDim*4))

	eps := float32(1e-5)
	qkScale := float32(1.0)
	attnScale := float32(1.0 / math.Sqrt(float64(hd)))
	zeroF := float32(0)
	zeroI := int32(0)
	nQ32, nKV32, hd32, maxS32, spl32 := int32(nQ), int32(nKV), int32(hd), int32(maxSlots), int32(splits)
	var nullPtr uint64

	launch := func(k uintptr, gx, gy, thr uint32, params ...unsafe.Pointer) {
		if err := cudaErr("launch", d.launch(k, gx, gy, 1, thr, 1, 1, 0, 0, &params[0], 0)); err != nil {
			t.Fatalf("launch: %v", err)
		}
		runtime.KeepAlive(params)
	}

	// Write pos=131071 and verify decode matches slot=0 with identical Q/K/V.
	runAt := func(pos int) []float32 {
		st := [2]int32{int32(pos), int32(1)}
		if pos == 0 {
			st[1] = 1
		}
		_ = d.htoD(dState, unsafe.Pointer(&st[0]), 8)
		_ = d.htoD(dQ, unsafe.Pointer(&qBuf[0]), uintptr(qDim*4))
		_ = d.htoD(dK, unsafe.Pointer(&kBuf[0]), uintptr(kvDim*4))
		_ = d.htoD(dV, unsafe.Pointer(&vBuf[0]), uintptr(kvDim*4))
		launch(ops.kQKNormRoPEQ4Dev, nQ+nKV, 1, 32,
			unsafe.Pointer(&dQ), unsafe.Pointer(&dK), unsafe.Pointer(&dV),
			unsafe.Pointer(&kCodes0), unsafe.Pointer(&kScales0), unsafe.Pointer(&vCodes0), unsafe.Pointer(&vScales0),
			unsafe.Pointer(&nullPtr), unsafe.Pointer(&zeroI),
			unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
			unsafe.Pointer(&dState), unsafe.Pointer(&maxS32),
			unsafe.Pointer(&zeroF), unsafe.Pointer(&qkScale), unsafe.Pointer(&eps))
		// Set seqLen = pos+1 so split-KV scans the slot just written? Only pos=0 or full 131072.
		// Verify kCodes0/vCodes0 at slot `pos` directly by comparing readback bytes!
		_ = d.sync()
		slotC := make([]byte, nKV*64)
		slotS := make([]byte, nKV*8*2)
		_ = d.dtoH(unsafe.Pointer(&slotC[0]), kCodes0+uint64(pos*nKV*64), uintptr(len(slotC)))
		_ = d.dtoH(unsafe.Pointer(&slotS[0]), kScales0+uint64(pos*nKV*8*2), uintptr(len(slotS)))
		out := make([]float32, len(slotC)+len(slotS))
		for i, b := range slotC {
			out[i] = float32(b)
		}
		for i, b := range slotS {
			out[len(slotC)+i] = float32(b)
		}
		return out
	}

	b0 := runAt(0)
	bHigh := runAt(maxSlots - 1)
	if len(b0) != len(bHigh) {
		t.Fatalf("len mismatch %d vs %d", len(b0), len(bHigh))
	}
	for i := range b0 {
		if b0[i] != bHigh[i] {
			t.Fatalf("128K Q4 KV slot 0 vs %d mismatch at byte %d: %v vs %v", maxSlots-1, i, b0[i], bHigh[i])
		}
	}

	// Verify Split-KV Q4 decode executes cleanly at seqLen=131072!
	stFull := [2]int32{int32(maxSlots - 1), int32(maxSlots)}
	_ = d.htoD(dState, unsafe.Pointer(&stFull[0]), 8)
	launch(ops.kGQASplitQ4Dev, splits, uint32((nQ+3)/4), 128,
		unsafe.Pointer(&dQ),
		unsafe.Pointer(&kCodes0), unsafe.Pointer(&kScales0), unsafe.Pointer(&vCodes0), unsafe.Pointer(&vScales0),
		unsafe.Pointer(&dSM), unsafe.Pointer(&dSL), unsafe.Pointer(&dSO),
		unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
		unsafe.Pointer(&dState), unsafe.Pointer(&spl32), unsafe.Pointer(&maxS32),
		unsafe.Pointer(&attnScale))
	launch(ops.kGQAMergeGateDev, nQ, 1, hd,
		unsafe.Pointer(&dSM), unsafe.Pointer(&dSL), unsafe.Pointer(&dSO),
		unsafe.Pointer(&dGate), unsafe.Pointer(&dOut),
		unsafe.Pointer(&hd32), unsafe.Pointer(&spl32))
	if err := cudaErr("sync 128K", d.sync()); err != nil {
		t.Fatalf("128K decode failed: %v", err)
	}
	out := make([]float32, qDim)
	_ = d.dtoH(unsafe.Pointer(&out[0]), dOut, uintptr(qDim*4))
	for i, v := range out {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("128K decode produced NaN/Inf at %d: %v", i, v)
		}
	}
	t.Logf("128K Q4 KV PASS: 13 layers=%.2f MiB, slot 0==131071 byte-exact, full 131072-token Split-KV decode clean", total13LayersMiB)
}
