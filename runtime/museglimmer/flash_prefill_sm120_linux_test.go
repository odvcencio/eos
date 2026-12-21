//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"fmt"
	"math"
	"math/rand"
	"runtime"
	"testing"
	"time"
	"unsafe"

	"github.com/ebitengine/purego"
)

func testLaunchKernel(t *testing.T, d nvfp4Driver, fn uintptr, gx, gy, threads uint32, params ...unsafe.Pointer) {
	t.Helper()
	if err := cudaErr("cuLaunchKernel", d.launch(fn, gx, gy, 1, threads, 1, 1, 0, 0, &params[0], 0)); err != nil {
		t.Fatalf("launch failed: %v", err)
	}
	runtime.KeepAlive(params)
}

func TestFlashPrefillSM120ParityAndBench(t *testing.T) {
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
	if err := cudaErr("cuDevicePrimaryCtxRetain", d.retain(&ctx, dev)); err != nil {
		t.Fatalf("retain ctx: %v", err)
	}
	defer d.release(dev)
	if err := cudaErr("cuCtxPushCurrent_v2", d.push(ctx)); err != nil {
		t.Fatalf("push ctx: %v", err)
	}
	var popped uintptr
	defer d.pop(&popped)

	ops, err := compileGlimmerOps(d, info.SMMajor, info.SMMinor)
	if err != nil {
		t.Fatalf("compileGlimmerOps: %v", err)
	}
	defer ops.close(d)
	fa2, err := compileFlashPrefillSM120Ops(d, info.SMMajor, info.SMMinor)
	if err != nil {
		t.Fatalf("compileFlashPrefillSM120Ops: %v", err)
	}
	defer fa2.close(d)

	rng := rand.New(rand.NewSource(42))
	const headDim = 128
	attnScale := float32(1.0 / math.Sqrt(float64(headDim)))

	type shapeCfg struct {
		nQ, nKV int
		maxSlots int
		sliding int
		winRows int
		isSlid  int32
		label   string
	}
	shapes := []shapeCfg{
		{nQ: 32, nKV: 4, maxSlots: 256, sliding: 256, winRows: 320, isSlid: 1, label: "slid_gqa8"},
		{nQ: 32, nKV: 4, maxSlots: 512, sliding: 256, winRows: 512, isSlid: 0, label: "full_gqa8"},
		{nQ: 6, nKV: 2, maxSlots: 512, sliding: 256, winRows: 320, isSlid: 1, label: "slid_gqa3"},
	}
	batches := []int{19, 64}
	basePositions := []int{0, 137, 2050}

	alloc := func(n int) uint64 {
		var p uint64
		if err := cudaErr("alloc", d.alloc(&p, uintptr(n))); err != nil {
			t.Fatalf("alloc %d: %v", n, err)
		}
		return p
	}

	// FP16 parity
	for _, sc := range shapes {
		stride := sc.maxSlots
		if sc.isSlid == 1 {
			stride = sc.winRows
		}
		kvDim := sc.nKV * headDim
		qDim := sc.nQ * headDim
		kH := make([]uint16, stride*kvDim)
		vH := make([]uint16, stride*kvDim)
		for i := range kH {
			kH[i] = f32ToF16Bits((rng.Float32()*2 - 1) * 0.5)
			vH[i] = f32ToF16Bits((rng.Float32()*2 - 1) * 0.5)
		}
		dK := alloc(len(kH) * 2)
		dV := alloc(len(vH) * 2)
		if err := cudaErr("htoD K", d.htoD(dK, unsafe.Pointer(&kH[0]), uintptr(len(kH)*2))); err != nil {
			t.Fatal(err)
		}
		if err := cudaErr("htoD V", d.htoD(dV, unsafe.Pointer(&vH[0]), uintptr(len(vH)*2))); err != nil {
			t.Fatal(err)
		}

		for _, B := range batches {
			qH := make([]float32, B*qDim)
			gH := make([]float32, B*qDim)
			for i := range qH {
				qH[i] = (rng.Float32()*2 - 1) * 0.5
				gH[i] = (rng.Float32()*2 - 1) * 2.0
			}
			dQ := alloc(len(qH) * 4)
			dG := alloc(len(gH) * 4)
			dRef := alloc(len(qH) * 4)
			dOut := alloc(len(qH) * 4)
			_ = d.htoD(dQ, unsafe.Pointer(&qH[0]), uintptr(len(qH)*4))
			_ = d.htoD(dG, unsafe.Pointer(&gH[0]), uintptr(len(gH)*4))
			refH := make([]float32, len(qH))
			outH := make([]float32, len(qH))

			gqa := sc.nQ / sc.nKV
			fa2GX := uint32(sc.nKV * ((gqa + 3) / 4))
			fa2GY := uint32((B + 3) / 4)

			for _, bp := range basePositions {
				nQ32, nKV32, hd32, b32 := int32(sc.nQ), int32(sc.nKV), int32(headDim), int32(B)
				bp32, ms32, sl32, w32, wr32 := int32(bp), int32(sc.maxSlots), sc.isSlid, int32(sc.sliding), int32(sc.winRows)
				testLaunchKernel(t, d, ops.kGQAPrefillBatch, uint32(sc.nQ), uint32(B), 32,
					unsafe.Pointer(&dQ), unsafe.Pointer(&dG),
					unsafe.Pointer(&dK), unsafe.Pointer(&dV), unsafe.Pointer(&dRef),
					unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
					unsafe.Pointer(&bp32), unsafe.Pointer(&ms32), unsafe.Pointer(&sl32), unsafe.Pointer(&w32),
					unsafe.Pointer(&wr32), unsafe.Pointer(&attnScale))
				testLaunchKernel(t, d, fa2.kF16, fa2GX, fa2GY, 128,
					unsafe.Pointer(&dQ), unsafe.Pointer(&dG),
					unsafe.Pointer(&dK), unsafe.Pointer(&dV), unsafe.Pointer(&dOut),
					unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
					unsafe.Pointer(&b32), unsafe.Pointer(&bp32), unsafe.Pointer(&ms32), unsafe.Pointer(&sl32), unsafe.Pointer(&w32),
					unsafe.Pointer(&wr32), unsafe.Pointer(&attnScale))
				if err := cudaErr("sync", d.sync()); err != nil {
					t.Fatal(err)
				}
				_ = d.dtoH(unsafe.Pointer(&refH[0]), dRef, uintptr(len(refH)*4))
				_ = d.dtoH(unsafe.Pointer(&outH[0]), dOut, uintptr(len(outH)*4))
				maxAbs := float64(0)
				for i := range refH {
					diff := math.Abs(float64(refH[i] - outH[i]))
					if diff > maxAbs {
						maxAbs = diff
					}
				}
				name := fmt.Sprintf("f16_%s_B%d_pos%d", sc.label, B, bp)
				if math.IsNaN(maxAbs) || maxAbs >= 2e-3 {
					t.Errorf("%s: max_abs=%.6e >= 2e-3", name, maxAbs)
				} else {
					t.Logf("%s: PASS max_abs=%.3e", name, maxAbs)
				}
			}
			_ = d.free(dQ)
			_ = d.free(dG)
			_ = d.free(dRef)
			_ = d.free(dOut)
		}
		_ = d.free(dK)
		_ = d.free(dV)
	}

	// Q4 parity
	for _, sc := range []shapeCfg{
		{nQ: 32, nKV: 4, maxSlots: 512, label: "q4_gqa8"},
		{nQ: 6, nKV: 2, maxSlots: 512, label: "q4_gqa3"},
	} {
		codeStride := sc.nKV * 64
		scaleStride := sc.nKV * 8
		qDim := sc.nQ * headDim
		kCodes := make([]byte, sc.maxSlots*codeStride)
		vCodes := make([]byte, sc.maxSlots*codeStride)
		kScales := make([]uint16, sc.maxSlots*scaleStride)
		vScales := make([]uint16, sc.maxSlots*scaleStride)
		for i := range kCodes {
			kCodes[i] = byte(rng.Intn(256))
			vCodes[i] = byte(rng.Intn(256))
		}
		for i := range kScales {
			kScales[i] = f32ToF16Bits(0.02 + rng.Float32()*0.08)
			vScales[i] = f32ToF16Bits(0.02 + rng.Float32()*0.08)
		}
		dKC := alloc(len(kCodes))
		dVC := alloc(len(vCodes))
		dKS := alloc(len(kScales) * 2)
		dVS := alloc(len(vScales) * 2)
		_ = d.htoD(dKC, unsafe.Pointer(&kCodes[0]), uintptr(len(kCodes)))
		_ = d.htoD(dVC, unsafe.Pointer(&vCodes[0]), uintptr(len(vCodes)))
		_ = d.htoD(dKS, unsafe.Pointer(&kScales[0]), uintptr(len(kScales)*2))
		_ = d.htoD(dVS, unsafe.Pointer(&vScales[0]), uintptr(len(vScales)*2))

		for _, B := range batches {
			qH := make([]float32, B*qDim)
			gH := make([]float32, B*qDim)
			for i := range qH {
				qH[i] = (rng.Float32()*2 - 1) * 0.5
				gH[i] = (rng.Float32()*2 - 1) * 2.0
			}
			dQ := alloc(len(qH) * 4)
			dG := alloc(len(gH) * 4)
			dRef := alloc(len(qH) * 4)
			dOut := alloc(len(qH) * 4)
			_ = d.htoD(dQ, unsafe.Pointer(&qH[0]), uintptr(len(qH)*4))
			_ = d.htoD(dG, unsafe.Pointer(&gH[0]), uintptr(len(gH)*4))
			refH := make([]float32, len(qH))
			outH := make([]float32, len(qH))

			gqa := sc.nQ / sc.nKV
			fa2GX := uint32(sc.nKV * ((gqa + 3) / 4))
			fa2GY := uint32((B + 3) / 4)

			for _, bp := range basePositions {
				nQ32, nKV32, hd32, b32 := int32(sc.nQ), int32(sc.nKV), int32(headDim), int32(B)
				bp32, ms32 := int32(bp), int32(sc.maxSlots)
				testLaunchKernel(t, d, ops.kGQAPrefillBatchQ4, uint32(sc.nQ), uint32(B), 32,
					unsafe.Pointer(&dQ), unsafe.Pointer(&dG),
					unsafe.Pointer(&dKC), unsafe.Pointer(&dKS), unsafe.Pointer(&dVC), unsafe.Pointer(&dVS),
					unsafe.Pointer(&dRef),
					unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
					unsafe.Pointer(&bp32), unsafe.Pointer(&ms32), unsafe.Pointer(&attnScale))
				testLaunchKernel(t, d, fa2.kQ4, fa2GX, fa2GY, 128,
					unsafe.Pointer(&dQ), unsafe.Pointer(&dG),
					unsafe.Pointer(&dKC), unsafe.Pointer(&dKS), unsafe.Pointer(&dVC), unsafe.Pointer(&dVS),
					unsafe.Pointer(&dOut),
					unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
					unsafe.Pointer(&b32), unsafe.Pointer(&bp32), unsafe.Pointer(&ms32), unsafe.Pointer(&attnScale))
				if err := cudaErr("sync", d.sync()); err != nil {
					t.Fatal(err)
				}
				_ = d.dtoH(unsafe.Pointer(&refH[0]), dRef, uintptr(len(refH)*4))
				_ = d.dtoH(unsafe.Pointer(&outH[0]), dOut, uintptr(len(outH)*4))
				maxAbs := float64(0)
				for i := range refH {
					diff := math.Abs(float64(refH[i] - outH[i]))
					if diff > maxAbs {
						maxAbs = diff
					}
				}
				name := fmt.Sprintf("%s_B%d_pos%d", sc.label, B, bp)
				if math.IsNaN(maxAbs) || maxAbs >= 5e-3 {
					t.Errorf("%s: max_abs=%.6e >= 5e-3", name, maxAbs)
				} else {
					t.Logf("%s: PASS max_abs=%.3e", name, maxAbs)
				}
			}
			_ = d.free(dQ)
			_ = d.free(dG)
			_ = d.free(dRef)
			_ = d.free(dOut)
		}
		_ = d.free(dKC)
		_ = d.free(dVC)
		_ = d.free(dKS)
		_ = d.free(dVS)
	}

	// Benchmark realistic Glimmer shape: nQ=32, nKV=4, headDim=128, B=64, maxSlots=4096, basePos=2050
	{
		const (
			nQ       = 32
			nKV      = 4
			B        = 64
			maxSlots = 4096
			sliding  = 2048
			winRows  = 2112
			basePos  = 2050
			iters    = 30
			warmup   = 5
		)
		qDim := nQ * headDim
		kvDim := nKV * headDim
		qH := make([]float32, B*qDim)
		gH := make([]float32, B*qDim)
		for i := range qH {
			qH[i] = (rng.Float32()*2 - 1) * 0.5
			gH[i] = (rng.Float32()*2 - 1) * 2.0
		}
		kH := make([]uint16, winRows*kvDim)
		vH := make([]uint16, winRows*kvDim)
		for i := range kH {
			kH[i] = f32ToF16Bits((rng.Float32()*2 - 1) * 0.5)
			vH[i] = f32ToF16Bits((rng.Float32()*2 - 1) * 0.5)
		}
		dQ := alloc(len(qH) * 4)
		dG := alloc(len(gH) * 4)
		dOut := alloc(len(qH) * 4)
		dK := alloc(len(kH) * 2)
		dV := alloc(len(vH) * 2)
		_ = d.htoD(dQ, unsafe.Pointer(&qH[0]), uintptr(len(qH)*4))
		_ = d.htoD(dG, unsafe.Pointer(&gH[0]), uintptr(len(gH)*4))
		_ = d.htoD(dK, unsafe.Pointer(&kH[0]), uintptr(len(kH)*2))
		_ = d.htoD(dV, unsafe.Pointer(&vH[0]), uintptr(len(vH)*2))

		nQ32, nKV32, hd32, b32 := int32(nQ), int32(nKV), int32(headDim), int32(B)
		bp32, ms32, sl32, w32, wr32 := int32(basePos), int32(maxSlots), int32(1), int32(sliding), int32(winRows)
		fa2GX := uint32(nKV * (((nQ / nKV) + 3) / 4))
		fa2GY := uint32((B + 3) / 4)

		timeFn := func(fn func()) float64 {
			for i := 0; i < warmup; i++ {
				fn()
			}
			_ = d.sync()
			t0 := time.Now()
			for i := 0; i < iters; i++ {
				fn()
			}
			_ = d.sync()
			return float64(time.Since(t0)) / float64(time.Millisecond) / iters
		}

		refF16MS := timeFn(func() {
			testLaunchKernel(t, d, ops.kGQAPrefillBatch, uint32(nQ), uint32(B), 32,
				unsafe.Pointer(&dQ), unsafe.Pointer(&dG),
				unsafe.Pointer(&dK), unsafe.Pointer(&dV), unsafe.Pointer(&dOut),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&bp32), unsafe.Pointer(&ms32), unsafe.Pointer(&sl32), unsafe.Pointer(&w32),
				unsafe.Pointer(&wr32), unsafe.Pointer(&attnScale))
		})
		fa2F16MS := timeFn(func() {
			testLaunchKernel(t, d, fa2.kF16, fa2GX, fa2GY, 128,
				unsafe.Pointer(&dQ), unsafe.Pointer(&dG),
				unsafe.Pointer(&dK), unsafe.Pointer(&dV), unsafe.Pointer(&dOut),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&b32), unsafe.Pointer(&bp32), unsafe.Pointer(&ms32), unsafe.Pointer(&sl32), unsafe.Pointer(&w32),
				unsafe.Pointer(&wr32), unsafe.Pointer(&attnScale))
		})
		t.Logf("BENCH FP16 sliding (nQ=32,nKV=4,B=64,pos=2050,win=2048): ref=%.3f ms  fa2=%.3f ms  speedup=%.2fx", refF16MS, fa2F16MS, refF16MS/fa2F16MS)

		_ = d.free(dK)
		_ = d.free(dV)

		codeStride := nKV * 64
		scaleStride := nKV * 8
		kCodes := make([]byte, maxSlots*codeStride)
		vCodes := make([]byte, maxSlots*codeStride)
		kScales := make([]uint16, maxSlots*scaleStride)
		vScales := make([]uint16, maxSlots*scaleStride)
		for i := range kCodes {
			kCodes[i] = byte(rng.Intn(256))
			vCodes[i] = byte(rng.Intn(256))
		}
		for i := range kScales {
			kScales[i] = f32ToF16Bits(0.05)
			vScales[i] = f32ToF16Bits(0.05)
		}
		dKC := alloc(len(kCodes))
		dVC := alloc(len(vCodes))
		dKS := alloc(len(kScales) * 2)
		dVS := alloc(len(vScales) * 2)
		_ = d.htoD(dKC, unsafe.Pointer(&kCodes[0]), uintptr(len(kCodes)))
		_ = d.htoD(dVC, unsafe.Pointer(&vCodes[0]), uintptr(len(vCodes)))
		_ = d.htoD(dKS, unsafe.Pointer(&kScales[0]), uintptr(len(kScales)*2))
		_ = d.htoD(dVS, unsafe.Pointer(&vScales[0]), uintptr(len(vScales)*2))

		refQ4MS := timeFn(func() {
			testLaunchKernel(t, d, ops.kGQAPrefillBatchQ4, uint32(nQ), uint32(B), 32,
				unsafe.Pointer(&dQ), unsafe.Pointer(&dG),
				unsafe.Pointer(&dKC), unsafe.Pointer(&dKS), unsafe.Pointer(&dVC), unsafe.Pointer(&dVS),
				unsafe.Pointer(&dOut),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&bp32), unsafe.Pointer(&ms32), unsafe.Pointer(&attnScale))
		})
		fa2Q4MS := timeFn(func() {
			testLaunchKernel(t, d, fa2.kQ4, fa2GX, fa2GY, 128,
				unsafe.Pointer(&dQ), unsafe.Pointer(&dG),
				unsafe.Pointer(&dKC), unsafe.Pointer(&dKS), unsafe.Pointer(&dVC), unsafe.Pointer(&dVS),
				unsafe.Pointer(&dOut),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&b32), unsafe.Pointer(&bp32), unsafe.Pointer(&ms32), unsafe.Pointer(&attnScale))
		})
		t.Logf("BENCH Q4 full (nQ=32,nKV=4,B=64,pos=2050,slots=4096): ref=%.3f ms  fa2=%.3f ms  speedup=%.2fx", refQ4MS, fa2Q4MS, refQ4MS/fa2Q4MS)

		_ = d.free(dKC)
		_ = d.free(dVC)
		_ = d.free(dKS)
		_ = d.free(dVS)
		_ = d.free(dQ)
		_ = d.free(dG)
		_ = d.free(dOut)
	}
}

func TestFlashPrefillSM120VerifyGraphTapsCache(t *testing.T) {
	var captures int
	var tapCopies int
	var nextExec uintptr = 100
	var destroyed []uintptr
	e := SM120Engine{
		hidden: 2, headDim: 128, nQ: 4, nKV: 2,
		layers: make([]hostLayer, 2), devLayers: make([]devLayer, 2),
		ops: &glimmerOps{}, stream: 1, lmOnGPU: true,
		dBLMOut: 1, dVerifySplitO: 1, dArgmaxBS1Vals: 1,
		graphVerify8: 13,
	}
	e.d = nvfp4Driver{
		hasDtoD: true, hasGraphs: true,
		dtoDAsync: func(dst, src uint64, n uintptr, stream uintptr) int32 {
			if stream != e.stream {
				t.Errorf("expected tap copy on e.stream=%d, got %d", e.stream, stream)
			}
			tapCopies++
			return 0
		},
		launch: func(uintptr, uint32, uint32, uint32, uint32, uint32, uint32, uint32, uintptr, *unsafe.Pointer, uintptr) int32 {
			return 0
		},
		alloc: func(dst *uint64, n uintptr) int32 {
			*dst = 4096 + uint64(captures*1024)
			return 0
		},
		free:         func(uint64) int32 { return 0 },
		beginCapture: func(uintptr, int32) int32 { captures++; return 0 },
		endCapture:   func(_ uintptr, g *uintptr) int32 { *g = 500; return 0 },
		graphDestroy: func(uintptr) int32 { return 0 },
		graphInst:    func(exec *uintptr, _ uintptr, _ uint64) int32 { nextExec++; *exec = nextExec; return 0 },
		graphExecDest: func(exec uintptr) int32 {
			destroyed = append(destroyed, exec)
			return 0
		},
	}
	if err := e.ensureTaps([]int{0, 1}); err != nil {
		t.Fatal(err)
	}
	e.captureTaps = true

	// EOS_VERIFY_GRAPH_TAPS=0 disables taps graph capture.
	t.Setenv("EOS_VERIFY_GRAPH_TAPS", "0")
	if g := e.ensureVerifyGraph8(); g != 0 {
		t.Fatalf("expected 0 when EOS_VERIFY_GRAPH_TAPS=0, got %d", g)
	}
	t.Setenv("EOS_VERIFY_GRAPH_TAPS", "1")

	// First call captures graphVerify8Taps (different handle from graphVerify8=13) with 2 tap copies baked in.
	g1 := e.ensureVerifyGraph8()
	if g1 == 0 || g1 == 13 || tapCopies != 2 {
		t.Fatalf("expected dedicated taps graph with 2 tap copies, got g=%d tapCopies=%d", g1, tapCopies)
	}
	if g2 := e.ensureVerifyGraph8(); g2 != g1 || captures != 1 {
		t.Fatalf("expected cached taps graph %d (captures=1), got %d (captures=%d)", g1, g2, captures)
	}

	// Changing tap layout invalidates graphVerify8Taps.
	if err := e.ensureTaps([]int{1}); err != nil {
		t.Fatal(err)
	}
	if e.graphVerify8Taps != 0 || len(destroyed) != 1 || destroyed[0] != g1 {
		t.Fatalf("expected g1=%d invalidated, got graph=%d destroyed=%v", g1, e.graphVerify8Taps, destroyed)
	}
	g3 := e.ensureVerifyGraph8()
	if g3 == 0 || g3 == g1 || captures != 2 || tapCopies != 3 {
		t.Fatalf("expected fresh taps graph after layout change, got g=%d captures=%d tapCopies=%d", g3, captures, tapCopies)
	}

	// Non-taps decode still returns original graphVerify8=13.
	e.captureTaps = false
	if g := e.ensureVerifyGraph8(); g != 13 {
		t.Fatalf("expected graphVerify8=13 when captureTaps=false, got %d", g)
	}
}
