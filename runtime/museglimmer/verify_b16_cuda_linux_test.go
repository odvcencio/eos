//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"math"
	"math/rand"
	"runtime"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/ebitengine/purego"
)

func TestVerifyB16SourceCheck(t *testing.T) {
	for _, needle := range []string{
		"glimmer_nvfp4_gemv_b16",
		"glimmer_gqa_decode_gate_batch128",
		"glimmer_nvfp4_qkv_gate_gemv_batch",
		"glimmer_gqa_decode_gate_batch128_dev",
		"glimmer_gqa_prefill_batch_q4_dev",
		"glimmer_block_sum_hd",
		"slot * kvDim + kvOff",
		"1.0f / (1.0f + __expf(-g))",
	} {
		if !strings.Contains(verifyB16CUDASrc, needle) {
			t.Fatalf("missing %q in verifyB16CUDASrc", needle)
		}
	}
	depth := 0
	for _, ch := range verifyB16CUDASrc {
		if ch == '{' {
			depth++
		} else if ch == '}' {
			depth--
			if depth < 0 {
				t.Fatalf("unbalanced braces in verifyB16CUDASrc")
			}
		}
	}
	if depth != 0 {
		t.Fatalf("unbalanced braces in verifyB16CUDASrc: depth=%d", depth)
	}
}

func TestVerifyB16ParityAndBench(t *testing.T) {
	lib, drv, dev, info, err := openDriver(0)
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer purego.Dlclose(lib)
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var ctx uintptr
	if err := cudaErr("retain", drv.retain(&ctx, dev)); err != nil {
		t.Skipf("CUDA retain failed: %v", err)
	}
	defer drv.release(dev)
	if err := cudaErr("push", drv.push(ctx)); err != nil {
		t.Fatal(err)
	}
	defer func() { var p uintptr; _ = drv.pop(&p) }()

	gops, err := compileGlimmerOps(drv, info.SMMajor, info.SMMinor)
	if err != nil {
		t.Fatalf("compileGlimmerOps: %v", err)
	}
	defer gops.close(drv)
	vops, err := openVerifyB16Ops(drv, info)
	if err != nil {
		t.Fatalf("openVerifyB16Ops: %v", err)
	}
	defer vops.Close(drv)

	rng := rand.New(rand.NewSource(42))
	allocUpload := func(raw []byte) uint64 {
		t.Helper()
		var p uint64
		if err := cudaErr("alloc", drv.alloc(&p, uintptr(len(raw)))); err != nil {
			t.Fatal(err)
		}
		if err := cudaErr("htoD", drv.htoD(p, unsafe.Pointer(&raw[0]), uintptr(len(raw)))); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = drv.free(p) })
		return p
	}
	allocF32 := func(data []float32) uint64 {
		t.Helper()
		var p uint64
		n := uintptr(len(data) * 4)
		if err := cudaErr("alloc", drv.alloc(&p, n)); err != nil {
			t.Fatal(err)
		}
		if err := cudaErr("htoD", drv.htoD(p, unsafe.Pointer(&data[0]), n)); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = drv.free(p) })
		return p
	}
	launch := func(k uintptr, gx, gy, thr uint32, params ...unsafe.Pointer) {
		t.Helper()
		if err := cudaErr("launch", drv.launch(k, gx, gy, 1, thr, 1, 1, 0, 0, &params[0], 0)); err != nil {
			t.Fatal(err)
		}
		runtime.KeepAlive(params)
	}

	// 1. Parity: glimmer_nvfp4_gemv_b16 vs kGEMVBatch across B=1, 8, 12, 16.
	rows, cols := 512, 1024
	wC := make([]byte, rows*(cols/2))
	wS := make([]byte, rows*(cols/16))
	for i := range wC {
		wC[i] = byte(rng.Intn(256))
	}
	for i := range wS {
		wS[i] = byte(1 + rng.Intn(120))
	}
	gs := float32(0.125)
	dWC := allocUpload(wC)
	dWS := allocUpload(wS)
	for _, B := range []int{1, 8, 12, 16} {
		x := make([]float32, B*cols)
		for i := range x {
			x[i] = float32(rng.NormFloat64() * 0.25)
		}
		dX := allocF32(x)
		dRef := allocF32(make([]float32, B*rows))
		dGot := allocF32(make([]float32, B*rows))
		r32, c32, b32 := int32(rows), int32(cols), int32(B)
		gy8 := uint32((B + 7) / 8)
		launch(gops.kGEMVBatch, uint32((rows+3)/4), gy8, 128,
			unsafe.Pointer(&dWC), unsafe.Pointer(&dWS), unsafe.Pointer(&gs),
			unsafe.Pointer(&dX), unsafe.Pointer(&dRef),
			unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&b32))
		launch(vops.kGEMVB16, uint32((rows+3)/4), 1, 128,
			unsafe.Pointer(&dWC), unsafe.Pointer(&dWS), unsafe.Pointer(&gs),
			unsafe.Pointer(&dX), unsafe.Pointer(&dGot),
			unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&b32))
		if err := cudaErr("sync", drv.sync()); err != nil {
			t.Fatal(err)
		}
		ref := make([]float32, B*rows)
		got := make([]float32, B*rows)
		_ = drv.dtoH(unsafe.Pointer(&ref[0]), dRef, uintptr(len(ref)*4))
		_ = drv.dtoH(unsafe.Pointer(&got[0]), dGot, uintptr(len(got)*4))
		maxAbs := 0.0
		for i := range ref {
			if d := math.Abs(float64(ref[i] - got[i])); d > maxAbs {
				maxAbs = d
			}
		}
		if maxAbs > 1e-6 {
			t.Fatalf("GEMV B=%d maxAbs=%e > 1e-6", B, maxAbs)
		}
		t.Logf("GEMV B16 parity B=%2d: maxAbs=%.3e EXACT", B, maxAbs)
	}

	// 2. Parity: glimmer_gqa_decode_gate_batch128 vs serial kGQAGate (full + wrapped sliding).
	nQ, nKV, hd, B := 8, 2, 128, 16
	kvDim := nKV * hd
	for _, tc := range []struct {
		name      string
		isSliding int32
		maxSlots  int32
		sw        int32
		basePos   int32
	}{
		{"full", 0, 128, 128, 37},
		{"sliding_wrapped", 1, 32, 32, 41},
	} {
		t.Run(tc.name, func(t *testing.T) {
			runtime.LockOSThread()
			defer runtime.UnlockOSThread()
			if err := cudaErr("push", drv.push(ctx)); err != nil {
				t.Fatal(err)
			}
			defer func() { var p uintptr; _ = drv.pop(&p) }()
			capS := int(tc.maxSlots)
			kCache := make([]byte, capS*kvDim*2)
			vCache := make([]byte, capS*kvDim*2)
			for i := 0; i < capS*kvDim; i++ {
				kh := floatToHalf(float32(rng.NormFloat64() * 0.3))
				vh := floatToHalf(float32(rng.NormFloat64() * 0.3))
				kCache[2*i], kCache[2*i+1] = byte(kh), byte(kh>>8)
				vCache[2*i], vCache[2*i+1] = byte(vh), byte(vh>>8)
			}
			q := make([]float32, B*nQ*hd)
			g := make([]float32, B*nQ*hd)
			for i := range q {
				q[i] = float32(rng.NormFloat64() * 0.3)
				g[i] = float32(rng.NormFloat64() * 0.5)
			}
			dK := allocUpload(kCache)
			dV := allocUpload(vCache)
			dQ := allocF32(q)
			dG := allocF32(g)
			dRef := allocF32(make([]float32, B*nQ*hd))
			dGot := allocF32(make([]float32, B*nQ*hd))
			nQ32, nKV32, hd32 := int32(nQ), int32(nKV), int32(hd)
			attnScale := float32(1.0 / math.Sqrt(float64(hd)))
			for row := 0; row < B; row++ {
				rq := dQ + uint64(row*nQ*hd*4)
				rg := dG + uint64(row*nQ*hd*4)
				ro := dRef + uint64(row*nQ*hd*4)
				seq32 := tc.basePos + int32(row) + 1
				launch(gops.kGQAGate, uint32(nQ), 1, uint32(hd),
					unsafe.Pointer(&rq), unsafe.Pointer(&rg),
					unsafe.Pointer(&dK), unsafe.Pointer(&dV), unsafe.Pointer(&ro),
					unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
					unsafe.Pointer(&seq32), unsafe.Pointer(&tc.maxSlots), unsafe.Pointer(&tc.isSliding), unsafe.Pointer(&tc.sw),
					unsafe.Pointer(&attnScale))
			}
			basePos32 := tc.basePos
			launch(vops.kGQADecodeGateBatch128, uint32(nQ), uint32(B), uint32(hd),
				unsafe.Pointer(&dQ), unsafe.Pointer(&dG),
				unsafe.Pointer(&dK), unsafe.Pointer(&dV), unsafe.Pointer(&dGot),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&basePos32), unsafe.Pointer(&tc.maxSlots), unsafe.Pointer(&tc.isSliding), unsafe.Pointer(&tc.sw),
				unsafe.Pointer(&attnScale))
			if err := cudaErr("sync", drv.sync()); err != nil {
				t.Fatal(err)
			}
			ref := make([]float32, B*nQ*hd)
			got := make([]float32, B*nQ*hd)
			_ = drv.dtoH(unsafe.Pointer(&ref[0]), dRef, uintptr(len(ref)*4))
			_ = drv.dtoH(unsafe.Pointer(&got[0]), dGot, uintptr(len(got)*4))
			maxAbs := 0.0
			for i := range ref {
				if d := math.Abs(float64(ref[i] - got[i])); d > maxAbs {
					maxAbs = d
				}
			}
			if maxAbs > 0 {
				t.Fatalf("GQA batch128 %s maxAbs=%e != 0", tc.name, maxAbs)
			}
			t.Logf("GQA batch128 (%s, B=%d) BIT-EXACT maxAbs=%.3e", tc.name, B, maxAbs)
		})
	}

	// 3. Quick B=16 GEMV microbench vs gy8=2 kGEMVBatch.
	bRows, bCols, bB := 6656, 6656, 16
	bwC := make([]byte, bRows*(bCols/2))
	bwS := make([]byte, bRows*(bCols/16))
	bx := make([]float32, bB*bCols)
	dBWC, dBWS, dBX := allocUpload(bwC), allocUpload(bwS), allocF32(bx)
	dBO := allocF32(make([]float32, bB*bRows))
	r32, c32, b32 := int32(bRows), int32(bCols), int32(bB)
	for i := 0; i < 5; i++ {
		launch(gops.kGEMVBatch, uint32((bRows+3)/4), 2, 128,
			unsafe.Pointer(&dBWC), unsafe.Pointer(&dBWS), unsafe.Pointer(&gs),
			unsafe.Pointer(&dBX), unsafe.Pointer(&dBO), unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&b32))
		launch(vops.kGEMVB16, uint32((bRows+3)/4), 1, 128,
			unsafe.Pointer(&dBWC), unsafe.Pointer(&dBWS), unsafe.Pointer(&gs),
			unsafe.Pointer(&dBX), unsafe.Pointer(&dBO), unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&b32))
	}
	_ = drv.sync()
	t0 := time.Now()
	for i := 0; i < 20; i++ {
		launch(gops.kGEMVBatch, uint32((bRows+3)/4), 2, 128,
			unsafe.Pointer(&dBWC), unsafe.Pointer(&dBWS), unsafe.Pointer(&gs),
			unsafe.Pointer(&dBX), unsafe.Pointer(&dBO), unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&b32))
	}
	_ = drv.sync()
	dt8 := time.Since(t0).Seconds() * 1000 / 20
	t1 := time.Now()
	for i := 0; i < 20; i++ {
		launch(vops.kGEMVB16, uint32((bRows+3)/4), 1, 128,
			unsafe.Pointer(&dBWC), unsafe.Pointer(&dBWS), unsafe.Pointer(&gs),
			unsafe.Pointer(&dBX), unsafe.Pointer(&dBO), unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&b32))
	}
	_ = drv.sync()
	dt16 := time.Since(t1).Seconds() * 1000 / 20
	t.Logf("GEMV 6656x6656 B=16: gy8=2 %.3f ms | b16_single_read %.3f ms (%.2fx)", dt8, dt16, dt8/dt16)

	// 4. Parity: glimmer_nvfp4_qkv_gate_gemv_batch vs 4x kGEMVBatch across B=1, 8, 12.
	t.Run("qkv_gate_batch", func(t *testing.T) {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		if err := cudaErr("push", drv.push(ctx)); err != nil {
			t.Fatal(err)
		}
		defer func() { var p uintptr; _ = drv.pop(&p) }()
		qDim, kvDim, hCols := 512, 128, 1024
		mkW := func(r int) (uint64, uint64, float32) {
			wc := make([]byte, r*(hCols/2))
			ws := make([]byte, r*(hCols/16))
			for i := range wc {
				wc[i] = byte(rng.Intn(256))
			}
			for i := range ws {
				ws[i] = byte(1 + rng.Intn(120))
			}
			return allocUpload(wc), allocUpload(ws), float32(0.05 + rng.Float64()*0.15)
		}
		qC, qS, qSc := mkW(qDim)
		kC, kS, kSc := mkW(kvDim)
		vC, vS, vSc := mkW(kvDim)
		gC, gS, gSc := mkW(qDim)
		for _, BB := range []int{1, 8, 12} {
			x := make([]float32, BB*hCols)
			for i := range x {
				x[i] = float32(rng.NormFloat64() * 0.25)
			}
			dX := allocF32(x)
			refQ, refK, refV, refG := allocF32(make([]float32, BB*qDim)), allocF32(make([]float32, BB*kvDim)), allocF32(make([]float32, BB*kvDim)), allocF32(make([]float32, BB*qDim))
			gotQ, gotK, gotV, gotG := allocF32(make([]float32, BB*qDim)), allocF32(make([]float32, BB*kvDim)), allocF32(make([]float32, BB*kvDim)), allocF32(make([]float32, BB*qDim))
			q32, kv32, c32, bb32 := int32(qDim), int32(kvDim), int32(hCols), int32(BB)
			gy := uint32((BB + 7) / 8)
			launch(gops.kGEMVBatch, uint32((qDim+3)/4), gy, 128, unsafe.Pointer(&qC), unsafe.Pointer(&qS), unsafe.Pointer(&qSc), unsafe.Pointer(&dX), unsafe.Pointer(&refQ), unsafe.Pointer(&q32), unsafe.Pointer(&c32), unsafe.Pointer(&bb32))
			launch(gops.kGEMVBatch, uint32((kvDim+3)/4), gy, 128, unsafe.Pointer(&kC), unsafe.Pointer(&kS), unsafe.Pointer(&kSc), unsafe.Pointer(&dX), unsafe.Pointer(&refK), unsafe.Pointer(&kv32), unsafe.Pointer(&c32), unsafe.Pointer(&bb32))
			launch(gops.kGEMVBatch, uint32((kvDim+3)/4), gy, 128, unsafe.Pointer(&vC), unsafe.Pointer(&vS), unsafe.Pointer(&vSc), unsafe.Pointer(&dX), unsafe.Pointer(&refV), unsafe.Pointer(&kv32), unsafe.Pointer(&c32), unsafe.Pointer(&bb32))
			launch(gops.kGEMVBatch, uint32((qDim+3)/4), gy, 128, unsafe.Pointer(&gC), unsafe.Pointer(&gS), unsafe.Pointer(&gSc), unsafe.Pointer(&dX), unsafe.Pointer(&refG), unsafe.Pointer(&q32), unsafe.Pointer(&c32), unsafe.Pointer(&bb32))
			launch(vops.kQKVGateBatch, uint32((2*qDim+2*kvDim+3)/4), gy, 128,
				unsafe.Pointer(&qC), unsafe.Pointer(&qS), unsafe.Pointer(&qSc),
				unsafe.Pointer(&kC), unsafe.Pointer(&kS), unsafe.Pointer(&kSc),
				unsafe.Pointer(&vC), unsafe.Pointer(&vS), unsafe.Pointer(&vSc),
				unsafe.Pointer(&gC), unsafe.Pointer(&gS), unsafe.Pointer(&gSc),
				unsafe.Pointer(&dX),
				unsafe.Pointer(&gotQ), unsafe.Pointer(&gotK), unsafe.Pointer(&gotV), unsafe.Pointer(&gotG),
				unsafe.Pointer(&q32), unsafe.Pointer(&kv32), unsafe.Pointer(&c32), unsafe.Pointer(&bb32))
			if err := cudaErr("sync", drv.sync()); err != nil {
				t.Fatal(err)
			}
			for _, p := range []struct {
				name     string
				ref, got uint64
				n        int
			}{
				{"Q", refQ, gotQ, BB * qDim},
				{"K", refK, gotK, BB * kvDim},
				{"V", refV, gotV, BB * kvDim},
				{"G", refG, gotG, BB * qDim},
			} {
				rh, gh := make([]float32, p.n), make([]float32, p.n)
				_ = drv.dtoH(unsafe.Pointer(&rh[0]), p.ref, uintptr(p.n*4))
				_ = drv.dtoH(unsafe.Pointer(&gh[0]), p.got, uintptr(p.n*4))
				maxAbs := 0.0
				for i := range rh {
					if d := math.Abs(float64(rh[i] - gh[i])); d > maxAbs {
						maxAbs = d
					}
				}
				if maxAbs != 0 {
					t.Fatalf("qkv_gate_batch B=%d %s maxAbs=%e != 0", BB, p.name, maxAbs)
				}
			}
			t.Logf("QKV+Gate batch parity B=%2d: BIT-EXACT maxAbs=0.000e+00", BB)
		}
	})

	// 5. Parity: glimmer_gqa_decode_gate_batch128_dev vs non-dev (with dummy tail rows).
	t.Run("gqa_decode_gate_batch128_dev", func(t *testing.T) {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		if err := cudaErr("push", drv.push(ctx)); err != nil {
			t.Fatal(err)
		}
		defer func() { var p uintptr; _ = drv.pop(&p) }()
		capS, validB, maxB, basePos := 32, 5, 8, int32(41)
		isSlid, sw := int32(1), int32(32)
		kCache, vCache := make([]byte, capS*kvDim*2), make([]byte, capS*kvDim*2)
		for i := 0; i < capS*kvDim; i++ {
			kh := floatToHalf(float32(rng.NormFloat64() * 0.3))
			vh := floatToHalf(float32(rng.NormFloat64() * 0.3))
			kCache[2*i], kCache[2*i+1] = byte(kh), byte(kh>>8)
			vCache[2*i], vCache[2*i+1] = byte(vh), byte(vh>>8)
		}
		q, g := make([]float32, maxB*nQ*hd), make([]float32, maxB*nQ*hd)
		for i := range q {
			q[i] = float32(rng.NormFloat64() * 0.3)
			g[i] = float32(rng.NormFloat64() * 0.5)
		}
		dK, dV, dQ, dG := allocUpload(kCache), allocUpload(vCache), allocF32(q), allocF32(g)
		dRef, dGot := allocF32(make([]float32, maxB*nQ*hd)), allocF32(make([]float32, maxB*nQ*hd))
		st := []int32{basePos, int32(validB)}
		var dSt uint64
		if err := cudaErr("alloc st", drv.alloc(&dSt, 8)); err != nil {
			t.Fatal(err)
		}
		defer drv.free(dSt)
		if err := cudaErr("htoD st", drv.htoD(dSt, unsafe.Pointer(&st[0]), 8)); err != nil {
			t.Fatal(err)
		}
		nQ32, nKV32, hd32, maxS32 := int32(nQ), int32(nKV), int32(hd), int32(capS)
		attnScale := float32(1.0 / math.Sqrt(float64(hd)))
		launch(vops.kGQADecodeGateBatch128, uint32(nQ), uint32(validB), uint32(hd),
			unsafe.Pointer(&dQ), unsafe.Pointer(&dG), unsafe.Pointer(&dK), unsafe.Pointer(&dV), unsafe.Pointer(&dRef),
			unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
			unsafe.Pointer(&basePos), unsafe.Pointer(&maxS32), unsafe.Pointer(&isSlid), unsafe.Pointer(&sw), unsafe.Pointer(&attnScale))
		launch(vops.kGQADecodeGateBatch128Dev, uint32(nQ), uint32(maxB), uint32(hd),
			unsafe.Pointer(&dQ), unsafe.Pointer(&dG), unsafe.Pointer(&dK), unsafe.Pointer(&dV), unsafe.Pointer(&dGot),
			unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
			unsafe.Pointer(&dSt), unsafe.Pointer(&maxS32), unsafe.Pointer(&isSlid), unsafe.Pointer(&sw), unsafe.Pointer(&attnScale))
		if err := cudaErr("sync", drv.sync()); err != nil {
			t.Fatal(err)
		}
		ref, got := make([]float32, maxB*nQ*hd), make([]float32, maxB*nQ*hd)
		_ = drv.dtoH(unsafe.Pointer(&ref[0]), dRef, uintptr(len(ref)*4))
		_ = drv.dtoH(unsafe.Pointer(&got[0]), dGot, uintptr(len(got)*4))
		for i := 0; i < validB*nQ*hd; i++ {
			if ref[i] != got[i] {
				t.Fatalf("gqa_decode_gate_batch128_dev idx=%d ref=%g got=%g", i, ref[i], got[i])
			}
		}
		for i := validB * nQ * hd; i < len(got); i++ {
			if got[i] != 0 {
				t.Fatalf("gqa_decode_gate_batch128_dev dummy idx=%d wrote %g != 0", i, got[i])
			}
		}
		t.Logf("GQA batch128 dev parity (validB=%d/%d): BIT-EXACT maxAbs=0.000e+00", validB, maxB)
	})

	// 6. Parity: glimmer_gqa_prefill_batch_q4_dev vs kGQAPrefillBatchQ4 (with dummy tail rows).
	t.Run("gqa_prefill_batch_q4_dev", func(t *testing.T) {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		if err := cudaErr("push", drv.push(ctx)); err != nil {
			t.Fatal(err)
		}
		defer func() { var p uintptr; _ = drv.pop(&p) }()
		capS, validB, maxB, basePos := 64, 5, 8, int32(55)
		kCodes, vCodes := make([]byte, capS*nKV*64), make([]byte, capS*nKV*64)
		kScales, vScales := make([]byte, capS*nKV*8*2), make([]byte, capS*nKV*8*2)
		for i := range kCodes {
			kCodes[i] = byte(rng.Intn(256))
			vCodes[i] = byte(rng.Intn(256))
		}
		for i := 0; i < capS*nKV*8; i++ {
			kh := floatToHalf(float32(0.05 + rng.Float64()*0.2))
			vh := floatToHalf(float32(0.05 + rng.Float64()*0.2))
			kScales[2*i], kScales[2*i+1] = byte(kh), byte(kh>>8)
			vScales[2*i], vScales[2*i+1] = byte(vh), byte(vh>>8)
		}
		q, g := make([]float32, maxB*nQ*hd), make([]float32, maxB*nQ*hd)
		for i := range q {
			q[i] = float32(rng.NormFloat64() * 0.3)
			g[i] = float32(rng.NormFloat64() * 0.5)
		}
		dKC, dKS := allocUpload(kCodes), allocUpload(kScales)
		dVC, dVS := allocUpload(vCodes), allocUpload(vScales)
		dQ, dG := allocF32(q), allocF32(g)
		dRef, dGot := allocF32(make([]float32, maxB*nQ*hd)), allocF32(make([]float32, maxB*nQ*hd))
		st := []int32{basePos, int32(validB)}
		var dSt uint64
		if err := cudaErr("alloc st", drv.alloc(&dSt, 8)); err != nil {
			t.Fatal(err)
		}
		defer drv.free(dSt)
		if err := cudaErr("htoD st", drv.htoD(dSt, unsafe.Pointer(&st[0]), 8)); err != nil {
			t.Fatal(err)
		}
		nQ32, nKV32, hd32, maxS32 := int32(nQ), int32(nKV), int32(hd), int32(capS)
		attnScale := float32(1.0 / math.Sqrt(float64(hd)))
		launch(gops.kGQAPrefillBatchQ4, uint32(nQ), uint32(validB), 32,
			unsafe.Pointer(&dQ), unsafe.Pointer(&dG),
			unsafe.Pointer(&dKC), unsafe.Pointer(&dKS), unsafe.Pointer(&dVC), unsafe.Pointer(&dVS),
			unsafe.Pointer(&dRef),
			unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
			unsafe.Pointer(&basePos), unsafe.Pointer(&maxS32), unsafe.Pointer(&attnScale))
		launch(vops.kGQAPrefillBatchQ4Dev, uint32(nQ), uint32(maxB), 32,
			unsafe.Pointer(&dQ), unsafe.Pointer(&dG),
			unsafe.Pointer(&dKC), unsafe.Pointer(&dKS), unsafe.Pointer(&dVC), unsafe.Pointer(&dVS),
			unsafe.Pointer(&dGot),
			unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
			unsafe.Pointer(&dSt), unsafe.Pointer(&maxS32), unsafe.Pointer(&attnScale))
		if err := cudaErr("sync", drv.sync()); err != nil {
			t.Fatal(err)
		}
		ref, got := make([]float32, maxB*nQ*hd), make([]float32, maxB*nQ*hd)
		_ = drv.dtoH(unsafe.Pointer(&ref[0]), dRef, uintptr(len(ref)*4))
		_ = drv.dtoH(unsafe.Pointer(&got[0]), dGot, uintptr(len(got)*4))
		for i := 0; i < validB*nQ*hd; i++ {
			if ref[i] != got[i] {
				t.Fatalf("gqa_prefill_batch_q4_dev idx=%d ref=%g got=%g", i, ref[i], got[i])
			}
		}
		for i := validB * nQ * hd; i < len(got); i++ {
			if got[i] != 0 {
				t.Fatalf("gqa_prefill_batch_q4_dev dummy idx=%d wrote %g != 0", i, got[i])
			}
		}
		t.Logf("GQA prefill Q4 dev parity (validB=%d/%d): BIT-EXACT maxAbs=0.000e+00", validB, maxB)
	})
}
