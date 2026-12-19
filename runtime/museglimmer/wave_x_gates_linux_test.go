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
	"time"
	"unsafe"

	"github.com/ebitengine/purego"
)

func TestGlimmerFusionFlagsAndEffGeoMean(t *testing.T) {
	t.Setenv("EOS_FUSED_ALL_PROMOTED", "0")
	f := FusionFlagsFromEnv()
	if f.AllPromoted || f.QKVGate || f.GateUpSwiGLU || f.PostNormPreNorm || f.SplitKVAttention || f.LMHeadArgmax {
		t.Fatalf("expected kill switch to disable all fusions, got %+v", f)
	}
	t.Setenv("EOS_FUSED_ALL_PROMOTED", "1")
	t.Setenv("EOS_FUSED_QKV_GATE", "0")
	f2 := FusionFlagsFromEnv()
	if !f2.AllPromoted || f2.QKVGate || !f2.GateUpSwiGLU {
		t.Fatalf("expected selective override, got %+v", f2)
	}
	if AlignGEMMDim(19) != 24 || !IsGEMMAligned(64) || IsGEMMAligned(19) {
		t.Fatalf("unexpected GEMM alignment helper results")
	}
	// Full-N Eff-Geo scoring a missing/failed kernel as 1.0x:
	got := EffGeoMean([]float64{4.0}, 2)
	if math.Abs(got-2.0) > 1e-9 {
		t.Fatalf("EffGeoMean([4], 2)=%f want 2.0", got)
	}
}

func TestGlimmerPTXASZeroSpillGate(t *testing.T) {
	ptxasPath, err := exec.LookPath("ptxas")
	if err != nil {
		if _, stErr := os.Stat("/usr/local/cuda-13.0/bin/ptxas"); stErr == nil {
			ptxasPath = "/usr/local/cuda-13.0/bin/ptxas"
		} else {
			t.Skip("ptxas not installed")
		}
	}
	ptx, err := compileNVRTCSourceToPTX(glimmerOpsCUDASource, "glimmer_ops.cu", 12, 0)
	if err != nil {
		t.Skipf("NVRTC unavailable: %v", err)
	}
	tmp := t.TempDir()
	ptxFile := filepath.Join(tmp, "glimmer_ops.ptx")
	cubinFile := filepath.Join(tmp, "glimmer_ops.cubin")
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
	lines := strings.Split(out, "\n")
	curFn := ""
	regsByFn := map[string]int{}
	spillsByFn := map[string][2]int{}
	for _, ln := range lines {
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
	hot := []string{
		"glimmer_nvfp4_gemv",
		"glimmer_nvfp4_qkv_gate_gemv",
		"glimmer_nvfp4_gate_up_swiglu_gemv",
		"glimmer_gqa_decode_split_dev",
		"glimmer_gqa_decode_split_q4_dev",
		"glimmer_postnorm_add_prenorm_f32",
		"glimmer_qk_norm_rope_kv_append_dev",
		"glimmer_qk_norm_rope_kv_append_q4_dev",
	}
	for _, name := range hot {
		sp, ok := spillsByFn[name]
		if !ok {
			t.Errorf("ptxas did not report %s", name)
			continue
		}
		t.Logf("ptxas %-40s regs=%3d spill_stores=%d spill_loads=%d", name, regsByFn[name], sp[0], sp[1])
		if sp[0] != 0 || sp[1] != 0 {
			t.Errorf("SPILL DETECTED on %s: stores=%d loads=%d", name, sp[0], sp[1])
		}
	}
}

func TestGlimmerOddShapeParityGate(t *testing.T) {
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

	// Odd prime shapes: M=19, V=1003, Q=137, P=91 (rounded inner cols to multiple of 16 for NVFP4 packing).
	rng := rand.New(rand.NewSource(99))
	for _, tc := range []struct {
		name string
		rows int
		cols int
	}{
		{"odd_Q137_K96", 137, 96},
		{"odd_V1003_K144", 1003, 144},
		{"odd_M19_K160", 19, 160},
	} {
		codes := make([]byte, tc.rows*(tc.cols/2))
		scales := make([]byte, tc.rows*(tc.cols/16))
		x := make([]float32, tc.cols)
		for i := range codes {
			codes[i] = byte(rng.Intn(256))
		}
		for i := range scales {
			scales[i] = byte(0x30 + rng.Intn(16))
		}
		for i := range x {
			x[i] = float32(rng.NormFloat64() * 0.5)
		}
		gScale := float32(0.05)

		// CPU reference.
		ref := make([]float32, tc.rows)
		for r := 0; r < tc.rows; r++ {
			var acc float32
			for g := 0; g < tc.cols/16; g++ {
				sc := DecodeFP8E4M3(scales[r*(tc.cols/16)+g]) * gScale
				cb := r*(tc.cols/2) + g*8
				base := g * 16
				var gs float32
				for j := 0; j < 8; j++ {
					b := codes[cb+j]
					gs += DecodeFP4E2M1(b&0x0f) * x[base+j*2]
					gs += DecodeFP4E2M1(b>>4) * x[base+j*2+1]
				}
				acc += gs * sc
			}
			ref[r] = acc
		}

		var dC, dS, dX, dO uint64
		_ = d.alloc(&dC, uintptr(len(codes)))
		_ = d.alloc(&dS, uintptr(len(scales)))
		_ = d.alloc(&dX, uintptr(len(x)*4))
		_ = d.alloc(&dO, uintptr(tc.rows*4))
		_ = d.htoD(dC, unsafe.Pointer(&codes[0]), uintptr(len(codes)))
		_ = d.htoD(dS, unsafe.Pointer(&scales[0]), uintptr(len(scales)))
		_ = d.htoD(dX, unsafe.Pointer(&x[0]), uintptr(len(x)*4))
		r32, c32 := int32(tc.rows), int32(tc.cols)
		params := []unsafe.Pointer{
			unsafe.Pointer(&dC), unsafe.Pointer(&dS), unsafe.Pointer(&gScale),
			unsafe.Pointer(&dX), unsafe.Pointer(&dO),
			unsafe.Pointer(&r32), unsafe.Pointer(&c32),
		}
		if err := cudaErr("launch gemv", d.launch(ops.kGEMV, uint32((tc.rows+3)/4), 1, 1, 128, 1, 1, 0, 0, &params[0], 0)); err != nil {
			t.Fatalf("%s launch: %v", tc.name, err)
		}
		runtime.KeepAlive(params)
		got := make([]float32, tc.rows)
		_ = d.dtoH(unsafe.Pointer(&got[0]), dO, uintptr(tc.rows*4))
		_ = d.free(dC)
		_ = d.free(dS)
		_ = d.free(dX)
		_ = d.free(dO)

		var dot, n1, n2 float64
		for i := range ref {
			dot += float64(ref[i]) * float64(got[i])
			n1 += float64(ref[i]) * float64(ref[i])
			n2 += float64(got[i]) * float64(got[i])
		}
		cos := dot / (math.Sqrt(n1) * math.Sqrt(n2))
		t.Logf("odd-shape %s: cosine=%.8f", tc.name, cos)
		if cos < 0.9999 || math.IsNaN(cos) {
			t.Fatalf("%s cosine=%.8f < 0.9999", tc.name, cos)
		}
	}
}

func TestGlimmerTwoPassJSDCECUDA(t *testing.T) {
	lib, d, dev, info, err := openDriver(0)
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer purego.Dlclose(lib)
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

	ptx, err := compileNVRTCSourceToPTX(twoPassJSDCECUDASource, "two_pass_jsd_ce.cu", info.SMMajor, info.SMMinor)
	if err != nil {
		t.Fatalf("compile JSD/CE: %v", err)
	}
	var mod, fn uintptr
	if err := cudaErr("load mod", d.load(&mod, unsafe.Pointer(&ptx[0]))); err != nil {
		t.Fatalf("load mod: %v", err)
	}
	defer d.unload(mod)
	cname := []byte("eos_two_pass_jsd_ce_f32\x00")
	if err := cudaErr("get fn", d.fn(&fn, mod, &cname[0])); err != nil {
		t.Fatalf("get fn: %v", err)
	}
	runtime.KeepAlive(ptx)
	runtime.KeepAlive(cname)

	const rows, vocab = 64, 4096
	rng := rand.New(rand.NewSource(31))
	student := make([]float32, rows*vocab)
	teacher := make([]float32, rows*vocab)
	targets := make([]int32, rows)
	for i := range student {
		student[i] = float32(rng.NormFloat64() * 2.0)
		teacher[i] = float32(rng.NormFloat64() * 2.0)
	}
	for r := 0; r < rows; r++ {
		if r%7 == 0 {
			targets[r] = -1 // masked row: skipped on device without host sync!
		} else {
			targets[r] = int32(rng.Intn(vocab))
		}
	}

	var dS, dT, dTgt, dOut uint64
	_ = d.alloc(&dS, uintptr(len(student)*4))
	_ = d.alloc(&dT, uintptr(len(teacher)*4))
	_ = d.alloc(&dTgt, uintptr(len(targets)*4))
	_ = d.alloc(&dOut, uintptr(rows*4*4))
	defer func() {
		_ = d.free(dS)
		_ = d.free(dT)
		_ = d.free(dTgt)
		_ = d.free(dOut)
	}()
	_ = d.htoD(dS, unsafe.Pointer(&student[0]), uintptr(len(student)*4))
	_ = d.htoD(dT, unsafe.Pointer(&teacher[0]), uintptr(len(teacher)*4))
	_ = d.htoD(dTgt, unsafe.Pointer(&targets[0]), uintptr(len(targets)*4))

	v32 := int32(vocab)
	beta := float32(0.5)
	temp := float32(1.0)
	softcap := float32(20.0)
	params := []unsafe.Pointer{
		unsafe.Pointer(&dS), unsafe.Pointer(&dT), unsafe.Pointer(&dTgt),
		unsafe.Pointer(&v32), unsafe.Pointer(&beta), unsafe.Pointer(&temp),
		unsafe.Pointer(&softcap), unsafe.Pointer(&dOut),
	}
	// Warmup + benchmark.
	for i := 0; i < 10; i++ {
		if err := cudaErr("launch jsd", d.launch(fn, rows, 1, 1, 256, 1, 1, 0, 0, &params[0], 0)); err != nil {
			t.Fatalf("launch: %v", err)
		}
	}
	_ = d.sync()
	t0 := time.Now()
	const iters = 50
	for i := 0; i < iters; i++ {
		_ = d.launch(fn, rows, 1, 1, 256, 1, 1, 0, 0, &params[0], 0)
	}
	_ = d.sync()
	ms := float64(time.Since(t0)) / float64(time.Millisecond) / iters
	runtime.KeepAlive(params)

	out := make([]float32, rows*4)
	_ = d.dtoH(unsafe.Pointer(&out[0]), dOut, uintptr(len(out)*4))
	maxDiff := 0.0
	for r := 0; r < rows; r++ {
		if targets[r] < 0 {
			if out[r*4+3] != 0 {
				t.Fatalf("masked row %d not skipped: loss=%f", r, out[r*4+3])
			}
			continue
		}
		// CPU FP64-ish ref via softcap.
		sr := make([]float32, vocab)
		tr := make([]float32, vocab)
		for i := 0; i < vocab; i++ {
			x := student[r*vocab+i]
			y := teacher[r*vocab+i]
			sr[i] = softcap * float32(math.Tanh(float64(x/softcap)))
			tr[i] = softcap * float32(math.Tanh(float64(y/softcap)))
		}
		ms0, mt0 := -1e30, -1e30
		for i := 0; i < vocab; i++ {
			if float64(sr[i]) > ms0 {
				ms0 = float64(sr[i])
			}
			if float64(tr[i]) > mt0 {
				mt0 = float64(tr[i])
			}
		}
		ss0, st0 := 0.0, 0.0
		for i := 0; i < vocab; i++ {
			ss0 += math.Exp(float64(sr[i]) - ms0)
			st0 += math.Exp(float64(tr[i]) - mt0)
		}
		ls0, lt0 := ms0+math.Log(ss0), mt0+math.Log(st0)
		jsd0 := 0.0
		for i := 0; i < vocab; i++ {
			lps, lpt := float64(sr[i])-ls0, float64(tr[i])-lt0
			ps, pt := math.Exp(lps), math.Exp(lpt)
			pm := 0.5*ps + 0.5*pt
			if pm > 0 {
				jsd0 += 0.5*ps*(lps-math.Log(pm)) + 0.5*pt*(lpt-math.Log(pm))
			}
		}
		if d := math.Abs(float64(out[r*4+3]) - jsd0); d > maxDiff {
			maxDiff = d
		}
	}
	t.Logf("two_pass_jsd_ce_f32 (%dx%d, softcap=%.1f): %.3f ms/iter, maxAbs=%.2e, saved=4 scalars/row", rows, vocab, softcap, ms, maxDiff)
	if maxDiff > 1e-4 || math.IsNaN(maxDiff) {
		t.Fatalf("JSD CUDA maxDiff %.2e > 1e-4", maxDiff)
	}
}
