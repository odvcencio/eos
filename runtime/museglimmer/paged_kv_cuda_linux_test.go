//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"math"
	"math/rand"
	"runtime"
	"testing"
	"time"
	"unsafe"

	"github.com/ebitengine/purego"
)

func TestSM120PagedKVParityAndBench(t *testing.T) {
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

	pOps, err := openPagedKVCUDAOps(d, info.SMMajor, info.SMMinor)
	if err != nil {
		t.Fatalf("openPagedKVCUDAOps: %v", err)
	}
	defer pOps.close(d)

	const (
		nQ          = 32
		nKV         = 2
		hd          = 128
		qDim        = nQ * hd
		kvDim       = nKV * hd
		maxSlots    = 4
		slotCapFull = 4096
		maxBPS      = slotCapFull / PagedKVBlockSize
		totalRows   = maxSlots * slotCapFull
		numBlocks   = totalRows / PagedKVBlockSize
		maxRoPE     = 2048
	)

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
	syncDev := func() {
		if err := cudaErr("sync", d.sync()); err != nil {
			t.Fatalf("sync: %v", err)
		}
	}

	rng := rand.New(rand.NewSource(2026))
	qH := make([]float32, maxSlots*qDim)
	kH := make([]float32, maxSlots*kvDim)
	vH := make([]float32, maxSlots*kvDim)
	gH := make([]float32, maxSlots*qDim)
	for i := range qH {
		qH[i] = float32(rng.NormFloat64() * 0.4)
		gH[i] = float32(rng.NormFloat64() * 0.8)
	}
	for i := range kH {
		kH[i] = float32(rng.NormFloat64() * 0.4)
		vH[i] = float32(rng.NormFloat64() * 0.4)
	}

	dQRef := alloc(maxSlots * qDim * 4)
	dKRef := alloc(maxSlots * kvDim * 4)
	dQPag := alloc(maxSlots * qDim * 4)
	dKPag := alloc(maxSlots * kvDim * 4)
	dV := alloc(maxSlots * kvDim * 4)
	dGate := alloc(maxSlots * qDim * 4)
	dOutRef := alloc(maxSlots * qDim * 4)
	dOutPag := alloc(maxSlots * qDim * 4)
	dMetaRef := alloc(maxSlots * 2 * 4)
	dMetaPag := alloc(maxSlots * 2 * 4)
	dBT := alloc(maxSlots * maxBPS * 4)
	dK16Ref := alloc(totalRows * kvDim * 2)
	dV16Ref := alloc(totalRows * kvDim * 2)
	dK16Pag := alloc(totalRows * kvDim * 2)
	dV16Pag := alloc(totalRows * kvDim * 2)
	dKC4Ref := alloc(totalRows * nKV * 64)
	dKS4Ref := alloc(totalRows * nKV * 8 * 2)
	dVC4Ref := alloc(totalRows * nKV * 64)
	dVS4Ref := alloc(totalRows * nKV * 8 * 2)
	dKC4Pag := alloc(totalRows * nKV * 64)
	dKS4Pag := alloc(totalRows * nKV * 8 * 2)
	dVC4Pag := alloc(totalRows * nKV * 64)
	dVS4Pag := alloc(totalRows * nKV * 8 * 2)
	defer func() {
		for _, p := range []uint64{
			dQRef, dKRef, dQPag, dKPag, dV, dGate, dOutRef, dOutPag,
			dMetaRef, dMetaPag, dBT,
			dK16Ref, dV16Ref, dK16Pag, dV16Pag,
			dKC4Ref, dKS4Ref, dVC4Ref, dVS4Ref, dKC4Pag, dKS4Pag, dVC4Pag, dVS4Pag,
		} {
			_ = d.free(p)
		}
	}()

	_ = cudaErr("htoD V", d.htoD(dV, unsafe.Pointer(&vH[0]), uintptr(len(vH)*4)))
	_ = cudaErr("htoD Gate", d.htoD(dGate, unsafe.Pointer(&gH[0]), uintptr(len(gH)*4)))

	nQ32, nKV32, hd32 := int32(nQ), int32(nKV), int32(hd)
	cap32, maxBPS32, maxRoPE32 := int32(slotCapFull), int32(maxBPS), int32(maxRoPE)
	ropeT := float32(0)
	qkScale := float32(1.0)
	eps := float32(1e-5)
	attnScale := float32(1.0 / math.Sqrt(float64(hd)))
	var nullPtr uint64

	// Helper to run 1 step for both contiguous & paged with identical inputs.
	copyBlockQ4 := func(dstBlk, srcBlk int32) {
		cBytes := uintptr(PagedKVBlockSize * nKV * 64)
		sBytes := uintptr(PagedKVBlockSize * nKV * 8 * 2)
		cOffS := uint64(uintptr(srcBlk) * cBytes)
		cOffD := uint64(uintptr(dstBlk) * cBytes)
		sOffS := uint64(uintptr(srcBlk) * sBytes)
		sOffD := uint64(uintptr(dstBlk) * sBytes)
		if err := cudaErr("dtoDAsync kC", d.dtoDAsync(dKC4Pag+cOffD, dKC4Pag+cOffS, cBytes, 0)); err != nil {
			t.Fatal(err)
		}
		if err := cudaErr("dtoDAsync vC", d.dtoDAsync(dVC4Pag+cOffD, dVC4Pag+cOffS, cBytes, 0)); err != nil {
			t.Fatal(err)
		}
		if err := cudaErr("dtoDAsync kS", d.dtoDAsync(dKS4Pag+sOffD, dKS4Pag+sOffS, sBytes, 0)); err != nil {
			t.Fatal(err)
		}
		if err := cudaErr("dtoDAsync vS", d.dtoDAsync(dVS4Pag+sOffD, dVS4Pag+sOffS, sBytes, 0)); err != nil {
			t.Fatal(err)
		}
	}
	copyBlockF16 := func(dstBlk, srcBlk int32) {
		bytes := uintptr(PagedKVBlockSize * kvDim * 2)
		offS := uint64(uintptr(srcBlk) * bytes)
		offD := uint64(uintptr(dstBlk) * bytes)
		if err := cudaErr("dtoDAsync k16", d.dtoDAsync(dK16Pag+offD, dK16Pag+offS, bytes, 0)); err != nil {
			t.Fatal(err)
		}
		if err := cudaErr("dtoDAsync v16", d.dtoDAsync(dV16Pag+offD, dV16Pag+offS, bytes, 0)); err != nil {
			t.Fatal(err)
		}
	}

	// 1) CoW fork at non-aligned prefixLen = 23 + multi-slot radix sharing (KV4 & KV16).
	mgr := NewRadixKVManager(maxSlots, numBlocks, maxBPS)
	for pos := 0; pos < 35; pos++ {
		if _, err := mgr.EnsureBlocksForWrite(0, pos+1); err != nil {
			t.Fatalf("mgr Ensure(0, %d): %v", pos+1, err)
		}
		flat := mgr.BlockTableFlat()
		_ = d.htoD(dBT, unsafe.Pointer(&flat[0]), uintptr(len(flat)*4))
		mRef := []int32{0, int32(pos)}
		mPag := []int32{0, int32(pos)}
		_ = d.htoD(dMetaRef, unsafe.Pointer(&mRef[0]), 8)
		_ = d.htoD(dMetaPag, unsafe.Pointer(&mPag[0]), 8)
		for i := 0; i < kvDim; i++ {
			kH[i] = float32(rng.NormFloat64() * 0.4)
			vH[i] = float32(rng.NormFloat64() * 0.4)
		}
		for i := 0; i < qDim; i++ {
			qH[i] = float32(rng.NormFloat64() * 0.4)
		}
		_ = d.htoD(dQRef, unsafe.Pointer(&qH[0]), uintptr(qDim*4))
		_ = d.htoD(dKRef, unsafe.Pointer(&kH[0]), uintptr(kvDim*4))
		_ = d.htoD(dQPag, unsafe.Pointer(&qH[0]), uintptr(qDim*4))
		_ = d.htoD(dKPag, unsafe.Pointer(&kH[0]), uintptr(kvDim*4))
		_ = d.htoD(dV, unsafe.Pointer(&vH[0]), uintptr(kvDim*4))
		launch(ops.kQKNormRoPEMultislot, nQ+nKV, 1, 32,
			unsafe.Pointer(&dQRef), unsafe.Pointer(&dKRef), unsafe.Pointer(&dV),
			unsafe.Pointer(&dK16Ref), unsafe.Pointer(&dV16Ref),
			unsafe.Pointer(&nullPtr), unsafe.Pointer(&maxRoPE32),
			unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
			unsafe.Pointer(&dMetaRef), unsafe.Pointer(&cap32),
			unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&eps))
		launch(pOps.kQKNormRoPEPaged, nQ+nKV, 1, 32,
			unsafe.Pointer(&dQPag), unsafe.Pointer(&dKPag), unsafe.Pointer(&dV),
			unsafe.Pointer(&dK16Pag), unsafe.Pointer(&dV16Pag),
			unsafe.Pointer(&nullPtr), unsafe.Pointer(&maxRoPE32),
			unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
			unsafe.Pointer(&dMetaPag), unsafe.Pointer(&dBT), unsafe.Pointer(&maxBPS32),
			unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&eps))
		// Reset q/k for Q4
		_ = d.htoD(dQRef, unsafe.Pointer(&qH[0]), uintptr(qDim*4))
		_ = d.htoD(dKRef, unsafe.Pointer(&kH[0]), uintptr(kvDim*4))
		_ = d.htoD(dQPag, unsafe.Pointer(&qH[0]), uintptr(qDim*4))
		_ = d.htoD(dKPag, unsafe.Pointer(&kH[0]), uintptr(kvDim*4))
		launch(ops.kQKNormRoPEQ4Multislot, nQ+nKV, 1, 32,
			unsafe.Pointer(&dQRef), unsafe.Pointer(&dKRef), unsafe.Pointer(&dV),
			unsafe.Pointer(&dKC4Ref), unsafe.Pointer(&dKS4Ref), unsafe.Pointer(&dVC4Ref), unsafe.Pointer(&dVS4Ref),
			unsafe.Pointer(&nullPtr), unsafe.Pointer(&maxRoPE32),
			unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
			unsafe.Pointer(&dMetaRef), unsafe.Pointer(&cap32),
			unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&eps))
		launch(pOps.kQKNormRoPEQ4Paged, nQ+nKV, 1, 32,
			unsafe.Pointer(&dQPag), unsafe.Pointer(&dKPag), unsafe.Pointer(&dV),
			unsafe.Pointer(&dKC4Pag), unsafe.Pointer(&dKS4Pag), unsafe.Pointer(&dVC4Pag), unsafe.Pointer(&dVS4Pag),
			unsafe.Pointer(&nullPtr), unsafe.Pointer(&maxRoPE32),
			unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
			unsafe.Pointer(&dMetaPag), unsafe.Pointer(&dBT), unsafe.Pointer(&maxBPS32),
			unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&eps))
	}
	// Copy prefixLen=23 to slot 1 in reference contiguous KV.
	_ = d.dtoDAsync(dK16Ref+uint64(slotCapFull*kvDim*2), dK16Ref, uintptr(23*kvDim*2), 0)
	_ = d.dtoDAsync(dV16Ref+uint64(slotCapFull*kvDim*2), dV16Ref, uintptr(23*kvDim*2), 0)
	_ = d.dtoDAsync(dKC4Ref+uint64(slotCapFull*nKV*64), dKC4Ref, uintptr(23*nKV*64), 0)
	_ = d.dtoDAsync(dVC4Ref+uint64(slotCapFull*nKV*64), dVC4Ref, uintptr(23*nKV*64), 0)
	_ = d.dtoDAsync(dKS4Ref+uint64(slotCapFull*nKV*8*2), dKS4Ref, uintptr(23*nKV*8*2), 0)
	_ = d.dtoDAsync(dVS4Ref+uint64(slotCapFull*nKV*8*2), dVS4Ref, uintptr(23*nKV*8*2), 0)

	// Zero-copy share block 0 + CoW tail block at prefixLen = 23 in paged KV.
	aligned, err := mgr.SharePrefixZeroCopy(1, 0, 23)
	if err != nil || aligned != 16 {
		t.Fatalf("SharePrefixZeroCopy: aligned=%d err=%v", aligned, err)
	}
	srcTail, dstTail, hasTail, err := mgr.AllocateForkTailBlock(1, 0, 23)
	if err != nil || !hasTail {
		t.Fatalf("AllocateForkTailBlock: hasTail=%v err=%v", hasTail, err)
	}
	copyBlockF16(dstTail, srcTail)
	copyBlockQ4(dstTail, srcTail)
	// Also test 2 more slots zero-copy sharing aligned block 0 (1x physical block 0!).
	for _, s := range []int{2, 3} {
		if _, err := mgr.SharePrefixZeroCopy(s, 0, 16); err != nil {
			t.Fatalf("SharePrefixZeroCopy(%d): %v", s, err)
		}
	}
	if st := mgr.Stats(); st.UsedBlocks != 4 {
		t.Fatalf("expected UsedBlocks=4 (slot0:3, slot1:1 private tail, slots 2&3: 0 extra), got %+v", st)
	}
	flat := mgr.BlockTableFlat()
	_ = d.htoD(dBT, unsafe.Pointer(&flat[0]), uintptr(len(flat)*4))

	// Append diverging token at slot 0 (pos=35) and slot 1 (pos=23), then decode B=2.
	mRef2 := []int32{0, 35, int32(slotCapFull), 23}
	mPag2 := []int32{0, 35, 1, 23}
	_ = d.htoD(dMetaRef, unsafe.Pointer(&mRef2[0]), 16)
	_ = d.htoD(dMetaPag, unsafe.Pointer(&mPag2[0]), 16)
	checkMaxErr := func(label string) {
		outR := make([]float32, 2*qDim)
		outP := make([]float32, 2*qDim)
		_ = d.dtoH(unsafe.Pointer(&outR[0]), dOutRef, uintptr(len(outR)*4))
		_ = d.dtoH(unsafe.Pointer(&outP[0]), dOutPag, uintptr(len(outP)*4))
		var maxErr float64
		for i := range outR {
			if diff := math.Abs(float64(outR[i] - outP[i])); diff > maxErr {
				maxErr = diff
			}
		}
		if maxErr > 1e-6 {
			t.Fatalf("%s maxErr=%.6g > 1e-6", label, maxErr)
		}
		t.Logf("CUDA_PAGED_PARITY %s | maxErr=%.6g", label, maxErr)
	}

	// KV16 append + decode
	_ = d.htoD(dQRef, unsafe.Pointer(&qH[0]), uintptr(2*qDim*4))
	_ = d.htoD(dKRef, unsafe.Pointer(&kH[0]), uintptr(2*kvDim*4))
	_ = d.htoD(dQPag, unsafe.Pointer(&qH[0]), uintptr(2*qDim*4))
	_ = d.htoD(dKPag, unsafe.Pointer(&kH[0]), uintptr(2*kvDim*4))
	launch(ops.kQKNormRoPEMultislot, nQ+nKV, 2, 32,
		unsafe.Pointer(&dQRef), unsafe.Pointer(&dKRef), unsafe.Pointer(&dV),
		unsafe.Pointer(&dK16Ref), unsafe.Pointer(&dV16Ref),
		unsafe.Pointer(&nullPtr), unsafe.Pointer(&maxRoPE32),
		unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
		unsafe.Pointer(&dMetaRef), unsafe.Pointer(&cap32),
		unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&eps))
	launch(pOps.kQKNormRoPEPaged, nQ+nKV, 2, 32,
		unsafe.Pointer(&dQPag), unsafe.Pointer(&dKPag), unsafe.Pointer(&dV),
		unsafe.Pointer(&dK16Pag), unsafe.Pointer(&dV16Pag),
		unsafe.Pointer(&nullPtr), unsafe.Pointer(&maxRoPE32),
		unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
		unsafe.Pointer(&dMetaPag), unsafe.Pointer(&dBT), unsafe.Pointer(&maxBPS32),
		unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&eps))
	launch(ops.kGQADecodeMultislot, nQ, 2, 32,
		unsafe.Pointer(&dQRef), unsafe.Pointer(&dGate),
		unsafe.Pointer(&dK16Ref), unsafe.Pointer(&dV16Ref), unsafe.Pointer(&dOutRef),
		unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
		unsafe.Pointer(&dMetaRef), unsafe.Pointer(&cap32), unsafe.Pointer(&cap32), unsafe.Pointer(&attnScale))
	launch(pOps.kGQADecodePaged, nQ, 2, 32,
		unsafe.Pointer(&dQPag), unsafe.Pointer(&dGate),
		unsafe.Pointer(&dK16Pag), unsafe.Pointer(&dV16Pag), unsafe.Pointer(&dOutPag),
		unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
		unsafe.Pointer(&dMetaPag), unsafe.Pointer(&dBT), unsafe.Pointer(&maxBPS32), unsafe.Pointer(&attnScale))
	syncDev()
	checkMaxErr("KV16_CoWFork23_B2")

	// KV4 append + decode
	_ = d.htoD(dQRef, unsafe.Pointer(&qH[0]), uintptr(2*qDim*4))
	_ = d.htoD(dKRef, unsafe.Pointer(&kH[0]), uintptr(2*kvDim*4))
	_ = d.htoD(dQPag, unsafe.Pointer(&qH[0]), uintptr(2*qDim*4))
	_ = d.htoD(dKPag, unsafe.Pointer(&kH[0]), uintptr(2*kvDim*4))
	launch(ops.kQKNormRoPEQ4Multislot, nQ+nKV, 2, 32,
		unsafe.Pointer(&dQRef), unsafe.Pointer(&dKRef), unsafe.Pointer(&dV),
		unsafe.Pointer(&dKC4Ref), unsafe.Pointer(&dKS4Ref), unsafe.Pointer(&dVC4Ref), unsafe.Pointer(&dVS4Ref),
		unsafe.Pointer(&nullPtr), unsafe.Pointer(&maxRoPE32),
		unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
		unsafe.Pointer(&dMetaRef), unsafe.Pointer(&cap32),
		unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&eps))
	launch(pOps.kQKNormRoPEQ4Paged, nQ+nKV, 2, 32,
		unsafe.Pointer(&dQPag), unsafe.Pointer(&dKPag), unsafe.Pointer(&dV),
		unsafe.Pointer(&dKC4Pag), unsafe.Pointer(&dKS4Pag), unsafe.Pointer(&dVC4Pag), unsafe.Pointer(&dVS4Pag),
		unsafe.Pointer(&nullPtr), unsafe.Pointer(&maxRoPE32),
		unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
		unsafe.Pointer(&dMetaPag), unsafe.Pointer(&dBT), unsafe.Pointer(&maxBPS32),
		unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&eps))
	launch(ops.kGQADecodeQ4Multislot, nQ, 2, 32,
		unsafe.Pointer(&dQRef), unsafe.Pointer(&dGate),
		unsafe.Pointer(&dKC4Ref), unsafe.Pointer(&dKS4Ref), unsafe.Pointer(&dVC4Ref), unsafe.Pointer(&dVS4Ref),
		unsafe.Pointer(&dOutRef),
		unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
		unsafe.Pointer(&dMetaRef), unsafe.Pointer(&cap32), unsafe.Pointer(&attnScale))
	launch(pOps.kGQADecodeQ4Paged, nQ, 2, 32,
		unsafe.Pointer(&dQPag), unsafe.Pointer(&dGate),
		unsafe.Pointer(&dKC4Pag), unsafe.Pointer(&dKS4Pag), unsafe.Pointer(&dVC4Pag), unsafe.Pointer(&dVS4Pag),
		unsafe.Pointer(&dOutPag),
		unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
		unsafe.Pointer(&dMetaPag), unsafe.Pointer(&dBT), unsafe.Pointer(&maxBPS32), unsafe.Pointer(&attnScale))
	syncDev()
	checkMaxErr("KV4_CoWFork23_B2")

	// 2) Latency comparison at ctx=4096, B=4 (identity-mapped blocks).
	btIdent := make([]int32, maxSlots*maxBPS)
	for s := 0; s < maxSlots; s++ {
		for b := 0; b < maxBPS; b++ {
			btIdent[s*maxBPS+b] = int32(s*maxBPS + b)
		}
	}
	_ = d.htoD(dBT, unsafe.Pointer(&btIdent[0]), uintptr(len(btIdent)*4))
	mRef4 := []int32{0, 4095, int32(slotCapFull), 4095, int32(2 * slotCapFull), 4095, int32(3 * slotCapFull), 4095}
	mPag4 := []int32{0, 4095, 1, 4095, 2, 4095, 3, 4095}
	_ = d.htoD(dMetaRef, unsafe.Pointer(&mRef4[0]), uintptr(len(mRef4)*4))
	_ = d.htoD(dMetaPag, unsafe.Pointer(&mPag4[0]), uintptr(len(mPag4)*4))

	bench := func(label string, fn func()) float64 {
		for i := 0; i < 10; i++ {
			fn()
		}
		syncDev()
		const iters = 50
		t0 := time.Now()
		for i := 0; i < iters; i++ {
			fn()
		}
		syncDev()
		ms := float64(time.Since(t0).Microseconds()) / (1000.0 * float64(iters))
		_ = label
		return ms
	}

	c16 := bench("c16", func() {
		launch(ops.kGQADecodeMultislot, nQ, 4, 32,
			unsafe.Pointer(&dQRef), unsafe.Pointer(&dGate),
			unsafe.Pointer(&dK16Ref), unsafe.Pointer(&dV16Ref), unsafe.Pointer(&dOutRef),
			unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
			unsafe.Pointer(&dMetaRef), unsafe.Pointer(&cap32), unsafe.Pointer(&cap32), unsafe.Pointer(&attnScale))
	})
	p16 := bench("p16", func() {
		launch(pOps.kGQADecodePaged, nQ, 4, 32,
			unsafe.Pointer(&dQRef), unsafe.Pointer(&dGate),
			unsafe.Pointer(&dK16Ref), unsafe.Pointer(&dV16Ref), unsafe.Pointer(&dOutPag),
			unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
			unsafe.Pointer(&dMetaPag), unsafe.Pointer(&dBT), unsafe.Pointer(&maxBPS32), unsafe.Pointer(&attnScale))
	})
	c4 := bench("c4", func() {
		launch(ops.kGQADecodeQ4Multislot, nQ, 4, 32,
			unsafe.Pointer(&dQRef), unsafe.Pointer(&dGate),
			unsafe.Pointer(&dKC4Ref), unsafe.Pointer(&dKS4Ref), unsafe.Pointer(&dVC4Ref), unsafe.Pointer(&dVS4Ref),
			unsafe.Pointer(&dOutRef),
			unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
			unsafe.Pointer(&dMetaRef), unsafe.Pointer(&cap32), unsafe.Pointer(&attnScale))
	})
	p4 := bench("p4", func() {
		launch(pOps.kGQADecodeQ4Paged, nQ, 4, 32,
			unsafe.Pointer(&dQRef), unsafe.Pointer(&dGate),
			unsafe.Pointer(&dKC4Ref), unsafe.Pointer(&dKS4Ref), unsafe.Pointer(&dVC4Ref), unsafe.Pointer(&dVS4Ref),
			unsafe.Pointer(&dOutPag),
			unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
			unsafe.Pointer(&dMetaPag), unsafe.Pointer(&dBT), unsafe.Pointer(&maxBPS32), unsafe.Pointer(&attnScale))
	})
	t.Logf("CUDA_PAGED_BENCH ctx=4096 B=4 KV16 | contig=%.4f ms | paged=%.4f ms | delta=%+.2f%%", c16, p16, (p16-c16)/c16*100.0)
	t.Logf("CUDA_PAGED_BENCH ctx=4096 B=4 KV4  | contig=%.4f ms | paged=%.4f ms | delta=%+.2f%%", c4, p4, (p4-c4)/c4*100.0)
}
