//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"math"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"unsafe"

	"github.com/ebitengine/purego"
)

func TestGlimmerB64PTXASZeroSpillGate(t *testing.T) {
	ptxasPath, err := exec.LookPath("ptxas")
	if err != nil {
		if _, stErr := os.Stat("/usr/local/cuda-13.0/bin/ptxas"); stErr == nil {
			ptxasPath = "/usr/local/cuda-13.0/bin/ptxas"
		} else {
			t.Skip("ptxas not installed")
		}
	}
	ptx, err := compileNVRTCSourceToPTX(waveYB64CUDASource, "wave_y_b64.cu", 12, 0)
	if err != nil {
		t.Skipf("NVRTC unavailable: %v", err)
	}
	tmp := t.TempDir()
	ptxFile := filepath.Join(tmp, "wave_y_b64.ptx")
	cubinFile := filepath.Join(tmp, "wave_y_b64.cubin")
	if err := os.WriteFile(ptxFile, ptx, 0o600); err != nil {
		t.Fatalf("write ptx: %v", err)
	}
	cmd := exec.Command(ptxasPath, "-v", "-arch=sm_120a", ptxFile, "-o", cubinFile)
	outBytes, err := cmd.CombinedOutput()
	out := string(outBytes)
	if err != nil {
		t.Fatalf("ptxas failed: %v\n%s", err, out)
	}

	reFn := regexp.MustCompile(`Compiling entry function '([^']+)'`)
	reSpill := regexp.MustCompile(`(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads`)
	reRegs := regexp.MustCompile(`Used\s+(\d+)\s+registers`)
	curFn := ""
	regsByFn := map[string]int{}
	spillsByFn := map[string][2]int{}
	for _, ln := range strings.Split(out, "\n") {
		if m := reFn.FindStringSubmatch(ln); m != nil {
			curFn = m[1]
		}
		if m := reRegs.FindStringSubmatch(ln); m != nil && curFn != "" {
			regsByFn[curFn], _ = strconv.Atoi(m[1])
		}
		if m := reSpill.FindStringSubmatch(ln); m != nil && curFn != "" {
			s1, _ := strconv.Atoi(m[1])
			s2, _ := strconv.Atoi(m[2])
			spillsByFn[curFn] = [2]int{s1, s2}
		}
	}
	for _, name := range []string{"glimmer_nvfp4_gemm_b64", "glimmer_nvfp4_down_add_b64", "glimmer_nvfp4_gate_up_swiglu_b64"} {
		sp, ok := spillsByFn[name]
		if !ok {
			t.Errorf("ptxas did not report %s\n%s", name, out)
			continue
		}
		t.Logf("ptxas %-36s regs=%3d spill_stores=%d spill_loads=%d", name, regsByFn[name], sp[0], sp[1])
		if sp[0] != 0 || sp[1] != 0 {
			t.Errorf("SPILL DETECTED on %s: stores=%d loads=%d", name, sp[0], sp[1])
		}
	}
}

func TestGlimmerB64ParityMatrix(t *testing.T) {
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

	runner, err := NewCUDANVFP4Runner(0)
	if err != nil {
		t.Fatalf("NewCUDANVFP4Runner: %v", err)
	}
	defer runner.Close()
	b64, err := compileWaveYB64Ops(d, info.SMMajor, info.SMMinor)
	if err != nil {
		t.Fatalf("compileWaveYB64Ops: %v", err)
	}
	defer b64.close(d)

	const rows, cols = 192, 256
	rng := rand.New(rand.NewSource(2026))
	randBytes := func(n int) []byte {
		b := make([]byte, n)
		for i := range b {
			b[i] = byte(rng.Intn(0x7e))
		}
		return b
	}
	wC := randBytes(rows * (cols / 2))
	wS := randBytes(rows * (cols / 16))
	uC := randBytes(rows * (cols / 2))
	uS := randBytes(rows * (cols / 16))
	gScale := float32(0.03)
	uScale := float32(0.04)

	var dWC, dWS, dUC, dUS, dXC, dXS, dXG, dRef, dGot, dGU uint64
	allocUp := func(dst *uint64, data []byte) {
		_ = d.alloc(dst, uintptr(len(data)))
		_ = d.htoD(*dst, unsafe.Pointer(&data[0]), uintptr(len(data)))
	}
	allocUp(&dWC, wC)
	allocUp(&dWS, wS)
	allocUp(&dUC, uC)
	allocUp(&dUS, uS)
	defer func() {
		for _, p := range []uint64{dWC, dWS, dUC, dUS, dXC, dXS, dXG, dRef, dGot, dGU} {
			if p != 0 {
				_ = d.free(p)
			}
		}
	}()

	for _, B := range []int{16, 31, 32, 33, 63, 64, 65, 128} {
		xC := randBytes(B * (cols / 2))
		xS := randBytes(B * (cols / 16))
		xG := make([]float32, B)
		for i := range xG {
			xG[i] = float32(0.02 + rng.Float64()*0.05)
		}
		if dXC != 0 {
			_ = d.free(dXC)
			_ = d.free(dXS)
			_ = d.free(dXG)
			_ = d.free(dRef)
			_ = d.free(dGot)
			_ = d.free(dGU)
		}
		allocUp(&dXC, xC)
		allocUp(&dXS, xS)
		_ = d.alloc(&dXG, uintptr(B*4))
		_ = d.htoD(dXG, unsafe.Pointer(&xG[0]), uintptr(B*4))
		_ = d.alloc(&dRef, uintptr(B*rows*4))
		_ = d.alloc(&dGot, uintptr(B*rows*4))
		_ = d.alloc(&dGU, uintptr(B*rows*4))

		r32, c32, b32 := int32(rows), int32(cols), int32(B)
		// Run reference _b8 GEMM.
		pRef := []unsafe.Pointer{
			unsafe.Pointer(&dWC), unsafe.Pointer(&dWS), unsafe.Pointer(&gScale),
			unsafe.Pointer(&dXC), unsafe.Pointer(&dXS), unsafe.Pointer(&dXG),
			unsafe.Pointer(&dRef), unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&b32),
		}
		if err := cudaErr("ref b8", d.launch(runner.kGEMM, uint32((rows+15)/16), uint32((B+7)/8), 1, 128, 1, 1, 0, 0, &pRef[0], 0)); err != nil {
			t.Fatalf("B=%d ref b8: %v", B, err)
		}
		runtime.KeepAlive(pRef)

		// Run new weight-reusing B=64 GEMM.
		pGot := []unsafe.Pointer{
			unsafe.Pointer(&dWC), unsafe.Pointer(&dWS), unsafe.Pointer(&gScale),
			unsafe.Pointer(&dXC), unsafe.Pointer(&dXS), unsafe.Pointer(&dXG),
			unsafe.Pointer(&dGot), unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&b32),
		}
		if err := cudaErr("got b64", d.launch(b64.kGEMMB64, uint32((rows+63)/64), uint32((B+63)/64), 1, 256, 1, 1, 0, 0, &pGot[0], 0)); err != nil {
			t.Fatalf("B=%d b64: %v", B, err)
		}
		runtime.KeepAlive(pGot)

		ref := make([]float32, B*rows)
		got := make([]float32, B*rows)
		_ = d.dtoH(unsafe.Pointer(&ref[0]), dRef, uintptr(len(ref)*4))
		_ = d.dtoH(unsafe.Pointer(&got[0]), dGot, uintptr(len(got)*4))
		var dot, n1, n2 float64
		for i := range ref {
			dot += float64(ref[i]) * float64(got[i])
			n1 += float64(ref[i]) * float64(ref[i])
			n2 += float64(got[i]) * float64(got[i])
		}
		cos := dot / (math.Sqrt(n1) * math.Sqrt(n2))
		if cos < 0.99999 || math.IsNaN(cos) {
			t.Fatalf("gemm_b64 B=%d cosine=%.8f < 0.99999", B, cos)
		}

		// Verify fused Gate+Up+SwiGLU B=64 vs reference _b8 Gate+Up.
		pGU := []unsafe.Pointer{
			unsafe.Pointer(&dWC), unsafe.Pointer(&dWS), unsafe.Pointer(&gScale),
			unsafe.Pointer(&dUC), unsafe.Pointer(&dUS), unsafe.Pointer(&uScale),
			unsafe.Pointer(&dXC), unsafe.Pointer(&dXS), unsafe.Pointer(&dXG),
			unsafe.Pointer(&dGU), unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&b32),
		}
		if err := cudaErr("gu b64", d.launch(b64.kGateUpB64, uint32((rows+31)/32), uint32((B+63)/64), 1, 256, 1, 1, 0, 0, &pGU[0], 0)); err != nil {
			t.Fatalf("B=%d gu b64: %v", B, err)
		}
		runtime.KeepAlive(pGU)
		pGURef := []unsafe.Pointer{
			unsafe.Pointer(&dWC), unsafe.Pointer(&dWS), unsafe.Pointer(&gScale),
			unsafe.Pointer(&dUC), unsafe.Pointer(&dUS), unsafe.Pointer(&uScale),
			unsafe.Pointer(&dXC), unsafe.Pointer(&dXS), unsafe.Pointer(&dXG),
			unsafe.Pointer(&dRef), unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&b32),
		}
		if err := cudaErr("gu ref b8", d.launch(runner.kGateUp, uint32((rows+15)/16), uint32((B+7)/8), 1, 128, 1, 1, 0, 0, &pGURef[0], 0)); err != nil {
			t.Fatalf("B=%d gu ref b8: %v", B, err)
		}
		runtime.KeepAlive(pGURef)
		_ = d.dtoH(unsafe.Pointer(&ref[0]), dRef, uintptr(len(ref)*4))
		_ = d.dtoH(unsafe.Pointer(&got[0]), dGU, uintptr(len(got)*4))
		dot, n1, n2 = 0, 0, 0
		for i := range ref {
			dot += float64(ref[i]) * float64(got[i])
			n1 += float64(ref[i]) * float64(ref[i])
			n2 += float64(got[i]) * float64(got[i])
		}
		cosGU := dot / (math.Sqrt(n1) * math.Sqrt(n2))
		t.Logf("B=%3d: gemm_b64 cos=%.8f | gate_up_swiglu_b64 cos=%.8f", B, cos, cosGU)
		if cosGU < 0.99999 || math.IsNaN(cosGU) {
			t.Fatalf("gate_up_swiglu_b64 B=%d cosine=%.8f < 0.99999", B, cosGU)
		}
	}
}
