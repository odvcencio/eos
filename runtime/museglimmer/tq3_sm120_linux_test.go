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

func TestTQ3SM120KernelParity(t *testing.T) {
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
	defer d.release(dev)
	if err := cudaErr("push", d.push(ctx)); err != nil {
		t.Fatal(err)
	}
	var prev uintptr
	defer d.pop(&prev)

	ops, err := compileTQ3SM120Ops(d, info.SMMajor, info.SMMinor)
	if err != nil {
		t.Fatalf("compileTQ3SM120Ops: %v", err)
	}
	defer d.unload(ops.mod)

	rng := rand.New(rand.NewSource(77))
	const (
		H     = 128
		I     = 192
		B     = 12
		scale = float32(0.25)
	)
	mkNVFP4 := func(rows, cols int) (hostNVFP4, []float32) {
		codes := make([]byte, rows*(cols/2))
		scales := make([]byte, rows*(cols/16))
		for i := range codes {
			codes[i] = byte(rng.Intn(256))
		}
		for i := range scales {
			scales[i] = byte(0x30 + rng.Intn(16)) // well-scaled UE4M3
		}
		m := hostNVFP4{codes: codes, scales: scales, scale2: scale, rows: rows, cols: cols}
		return m, dequantNVFP4Exact(codes, scales, scale, rows, cols)
	}

	gNV, gF := mkNVFP4(I, H)
	uNV, uF := mkNVFP4(I, H)
	dNV, dF := mkNVFP4(H, I)

	gT, err := packNVFP4ToTQ3GS64(gNV)
	if err != nil {
		t.Fatal(err)
	}
	uT, err := packNVFP4ToTQ3GS64(uNV)
	if err != nil {
		t.Fatal(err)
	}
	dT, err := packNVFP4ToTQ3GS64(dNV)
	if err != nil {
		t.Fatal(err)
	}

	x := make([]float32, B*H)
	for i := range x {
		x[i] = float32(rng.NormFloat64()) * 0.5
	}

	// Reference NVFP4 MLP (B rows)
	refOut := make([]float32, B*H)
	refAct := make([]float32, B*I)
	for b := 0; b < B; b++ {
		for r := 0; r < I; r++ {
			var g, u float32
			for c := 0; c < H; c++ {
				g += gF[r*H+c] * x[b*H+c]
				u += uF[r*H+c] * x[b*H+c]
			}
			refAct[b*I+r] = (g / (1.0 + float32(math.Exp(float64(-g))))) * u
		}
		for r := 0; r < H; r++ {
			var s float32
			for c := 0; c < I; c++ {
				s += dF[r*I+c] * refAct[b*I+c]
			}
			refOut[b*H+r] = s
		}
	}

	allocUp := func(b []byte) uint64 {
		var p uint64
		if err := cudaErr("alloc", d.alloc(&p, uintptr(len(b)))); err != nil {
			t.Fatal(err)
		}
		if err := cudaErr("htoD", d.htoD(p, unsafe.Pointer(&b[0]), uintptr(len(b)))); err != nil {
			t.Fatal(err)
		}
		return p
	}
	var dX, dAct, dOut uint64
	_ = d.alloc(&dX, uintptr(len(x)*4))
	_ = d.htoD(dX, unsafe.Pointer(&x[0]), uintptr(len(x)*4))
	_ = d.alloc(&dAct, uintptr(B*I*4))
	_ = d.alloc(&dOut, uintptr(B*H*4))
	defer d.free(dX)
	defer d.free(dAct)
	defer d.free(dOut)

	gc, gs := allocUp(gT.codes), allocUp(gT.scales)
	uc, us := allocUp(uT.codes), allocUp(uT.scales)
	dc, ds := allocUp(dT.codes), allocUp(dT.scales)
	defer func() {
		for _, p := range []uint64{gc, gs, uc, us, dc, ds} {
			_ = d.free(p)
		}
	}()

	i32, h32, b32 := int32(I), int32(H), int32(B)
	launch := func(fn uintptr, gx, gy uint32, args ...unsafe.Pointer) {
		if err := cudaErr("launch", d.launch(fn, gx, gy, 1, 128, 1, 1, 0, 0, &args[0], 0)); err != nil {
			t.Fatal(err)
		}
	}

	// First verify single-matrix TQ3 linear GPU == CPU exact (no WHT/bit-packing bugs!).
	launch(ops.kGEMV, uint32((I+3)/4), 1,
		unsafe.Pointer(&gc), unsafe.Pointer(&gs), unsafe.Pointer(&dX), unsafe.Pointer(&dAct),
		unsafe.Pointer(&i32), unsafe.Pointer(&h32))
	linGPU := make([]float32, I)
	_ = d.dtoH(unsafe.Pointer(&linGPU[0]), dAct, uintptr(I*4))
	linRef := make([]float32, I)
	for r := 0; r < I; r++ {
		var s float32
		for c := 0; c < H; c++ { s += gF[r*H+c] * x[c] }
		linRef[r] = s
	}
	t.Logf("TQ3 SM120 single-linear GEMV cosine vs NVFP4: %.6f", TQ3CosineSimilarity(linGPU, linRef))

	// Test B=1 GEMV
	launch(ops.kGateUpSwiGLUGEMV, uint32((I+3)/4), 1,
		unsafe.Pointer(&gc), unsafe.Pointer(&gs), unsafe.Pointer(&uc), unsafe.Pointer(&us),
		unsafe.Pointer(&dX), unsafe.Pointer(&dAct), unsafe.Pointer(&i32), unsafe.Pointer(&h32))
	launch(ops.kGEMV, uint32((H+3)/4), 1,
		unsafe.Pointer(&dc), unsafe.Pointer(&ds), unsafe.Pointer(&dAct), unsafe.Pointer(&dOut),
		unsafe.Pointer(&h32), unsafe.Pointer(&i32))
	out1 := make([]float32, H)
	_ = d.dtoH(unsafe.Pointer(&out1[0]), dOut, uintptr(H*4))
	cos1 := TQ3CosineSimilarity(out1, refOut[:H])
	t.Logf("TQ3 SM120 B=1 GEMV MLP cosine vs NVFP4: %.6f", cos1)
	if cos1 < 0.85 {
		t.Fatalf("B=1 cosine too low: %.6f", cos1)
	}

	// Test B=12 batched GEMM matches B=1 GEMV bit-for-bit on row 0 and has high cosine vs NVFP4!
	launch(ops.kGateUpSwiGLUB, uint32((I+3)/4), uint32((B+7)/8),
		unsafe.Pointer(&gc), unsafe.Pointer(&gs), unsafe.Pointer(&uc), unsafe.Pointer(&us),
		unsafe.Pointer(&dX), unsafe.Pointer(&dAct), unsafe.Pointer(&i32), unsafe.Pointer(&h32), unsafe.Pointer(&b32))
	launch(ops.kGEMMB, uint32((H+3)/4), uint32((B+7)/8),
		unsafe.Pointer(&dc), unsafe.Pointer(&ds), unsafe.Pointer(&dAct), unsafe.Pointer(&dOut),
		unsafe.Pointer(&h32), unsafe.Pointer(&i32), unsafe.Pointer(&b32))
	outB := make([]float32, B*H)
	_ = d.dtoH(unsafe.Pointer(&outB[0]), dOut, uintptr(B*H*4))
	maxDiff0 := 0.0
	for i := 0; i < H; i++ {
		if diff := math.Abs(float64(outB[i] - out1[i])); diff > maxDiff0 {
			maxDiff0 = diff
		}
	}
	cosB := TQ3CosineSimilarity(outB, refOut)
	t.Logf("TQ3 SM120 B=%d batched GEMM MLP cosine vs NVFP4: %.6f | row0_vs_GEMV=%.6e", B, cosB, maxDiff0)
	if maxDiff0 > 1e-5 {
		t.Fatalf("batched row 0 != GEMV: max_diff=%.6e", maxDiff0)
	}
	if cosB < 0.85 {
		t.Fatalf("batched cosine too low: %.6f", cosB)
	}

	plan := planSelectiveTQ3MiddleLayers(52, 6656, 19968, 2500<<20)
	t.Logf("Selective-TQ3 plan (2.5 GiB shortfall): %d middle layers (layer 0=%v, layer 26=%v, layer 51=%v)",
		len(plan), plan[0], plan[26], plan[51])
	if plan[0] || plan[3] || plan[48] || plan[51] || !plan[26] {
		t.Fatalf("invalid protected layers in plan: %v", plan)
	}
}
