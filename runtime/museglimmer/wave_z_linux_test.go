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

func TestWaveZBK128AndLMHeadV4GatesAndBench(t *testing.T) {
	// 1) ptxas zero-spill gate on sm_120a.
	ptxasPath := "/usr/local/cuda-13.0/bin/ptxas"
	if p, err := exec.LookPath("ptxas"); err == nil {
		ptxasPath = p
	}
	ptx, err := compileNVRTCSourceToPTX(waveZB128CUDASource, "wave_z.cu", 12, 0)
	if err != nil {
		t.Skipf("NVRTC unavailable: %v", err)
	}
	tmp := t.TempDir()
	pf := filepath.Join(tmp, "wave_z.ptx")
	cf := filepath.Join(tmp, "wave_z.cubin")
	_ = os.WriteFile(pf, ptx, 0o600)
	outBytes, err := exec.Command(ptxasPath, "-v", "-arch=sm_120a", pf, "-o", cf).CombinedOutput()
	if err != nil {
		t.Fatalf("ptxas wave_z failed: %v\n%s", err, string(outBytes))
	}
	reFn := regexp.MustCompile(`Compiling entry function '([^']+)'`)
	reSp := regexp.MustCompile(`(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads`)
	reRg := regexp.MustCompile(`Used\s+(\d+)\s+registers`)
	cur := ""
	regs := map[string]int{}
	spills := map[string][2]int{}
	for _, ln := range strings.Split(string(outBytes), "\n") {
		if m := reFn.FindStringSubmatch(ln); m != nil {
			cur = m[1]
		}
		if m := reRg.FindStringSubmatch(ln); m != nil && cur != "" {
			regs[cur], _ = strconv.Atoi(m[1])
		}
		if m := reSp.FindStringSubmatch(ln); m != nil && cur != "" {
			s1, _ := strconv.Atoi(m[1])
			s2, _ := strconv.Atoi(m[2])
			spills[cur] = [2]int{s1, s2}
		}
	}
	for _, name := range []string{"glimmer_nvfp4_gemm_b64_bk128", "glimmer_nvfp4_lmhead_argmax_s1_v4"} {
		sp := spills[name]
		t.Logf("ptxas %-36s regs=%3d spill_stores=%d spill_loads=%d", name, regs[name], sp[0], sp[1])
		if sp[0] != 0 || sp[1] != 0 {
			t.Errorf("SPILL on %s: %v", name, sp)
		}
	}

	// 2) Live GPU parity + Cold-L2 benchmark (BK=128 transposed vs BK=64, and lm_head v4 vs u2).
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

	opsY, err := compileWaveYB64Ops(d, info.SMMajor, info.SMMinor)
	if err != nil {
		t.Fatalf("compileWaveYB64Ops: %v", err)
	}
	defer opsY.close(d)
	opsZ, err := compileWaveZOps(d, info.SMMajor, info.SMMinor)
	if err != nil {
		t.Fatalf("compileWaveZOps: %v", err)
	}
	defer opsZ.close(d)
	opsU, err := compileGlimmerOps(d, info.SMMajor, info.SMMinor)
	if err != nil {
		t.Fatalf("compileGlimmerOps: %v", err)
	}
	defer opsU.close(d)

	var memsetD32 func(uint64, uint32, uintptr) int32
	if addr, e := purego.Dlsym(lib, "cuMemsetD32_v2"); e == nil {
		purego.RegisterFunc(&memsetD32, addr)
	}
	var dFlush uint64
	const flushBytes = 168 << 20
	_ = d.alloc(&dFlush, flushBytes)
	defer d.free(dFlush)

	rng := rand.New(rand.NewSource(77))
	randBytes := func(n int) []byte {
		b := make([]byte, n)
		for i := range b {
			b[i] = byte(rng.Intn(0x7e))
		}
		return b
	}

	// Benchmark BK=128 (transposed scales) vs BK=64 at real Glimmer MLP shape (rows=19968, cols=6656, B=64/128).
	const rows, cols = 19968, 6656
	wC := randBytes(rows * (cols / 2))
	wS := randBytes(rows * (cols / 16))
	wST := TransposeNVFP4Scales(wS, rows, cols)
	gScale := float32(0.02)

	var dWC, dWS, dWST uint64
	_ = d.alloc(&dWC, uintptr(len(wC)))
	_ = d.alloc(&dWS, uintptr(len(wS)))
	_ = d.alloc(&dWST, uintptr(len(wST)))
	_ = d.htoD(dWC, unsafe.Pointer(&wC[0]), uintptr(len(wC)))
	_ = d.htoD(dWS, unsafe.Pointer(&wS[0]), uintptr(len(wS)))
	_ = d.htoD(dWST, unsafe.Pointer(&wST[0]), uintptr(len(wST)))
	defer func() { _ = d.free(dWC); _ = d.free(dWS); _ = d.free(dWST) }()

	for _, B := range []int{64, 128} {
		xC := randBytes(B * (cols / 2))
		xS := randBytes(B * (cols / 16))
		xG := make([]float32, B)
		for i := range xG {
			xG[i] = float32(0.03)
		}
		var dXC, dXS, dXG, dO64, dO128 uint64
		_ = d.alloc(&dXC, uintptr(len(xC)))
		_ = d.alloc(&dXS, uintptr(len(xS)))
		_ = d.alloc(&dXG, uintptr(B*4))
		_ = d.alloc(&dO64, uintptr(B*rows*4))
		_ = d.alloc(&dO128, uintptr(B*rows*4))
		_ = d.htoD(dXC, unsafe.Pointer(&xC[0]), uintptr(len(xC)))
		_ = d.htoD(dXS, unsafe.Pointer(&xS[0]), uintptr(len(xS)))
		_ = d.htoD(dXG, unsafe.Pointer(&xG[0]), uintptr(B*4))

		r32, c32, b32 := int32(rows), int32(cols), int32(B)
		gx, gy := uint32((rows+63)/64), uint32((B+63)/64)
		p64 := []unsafe.Pointer{unsafe.Pointer(&dWC), unsafe.Pointer(&dWS), unsafe.Pointer(&gScale), unsafe.Pointer(&dXC), unsafe.Pointer(&dXS), unsafe.Pointer(&dXG), unsafe.Pointer(&dO64), unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&b32)}
		p128 := []unsafe.Pointer{unsafe.Pointer(&dWC), unsafe.Pointer(&dWST), unsafe.Pointer(&gScale), unsafe.Pointer(&dXC), unsafe.Pointer(&dXS), unsafe.Pointer(&dXG), unsafe.Pointer(&dO128), unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&b32)}

		// Warmup + parity check.
		_ = d.launch(opsY.kGEMMB64, gx, gy, 1, 256, 1, 1, 0, 0, &p64[0], 0)
		_ = d.launch(opsZ.kGEMMB64BK128, gx, gy, 1, 256, 1, 1, 0, 0, &p128[0], 0)
		_ = d.sync()
		o64 := make([]float32, B*rows)
		o128 := make([]float32, B*rows)
		_ = d.dtoH(unsafe.Pointer(&o64[0]), dO64, uintptr(len(o64)*4))
		_ = d.dtoH(unsafe.Pointer(&o128[0]), dO128, uintptr(len(o128)*4))
		var dot, n1, n2 float64
		for i := range o64 {
			dot += float64(o64[i]) * float64(o128[i])
			n1 += float64(o64[i]) * float64(o64[i])
			n2 += float64(o128[i]) * float64(o128[i])
		}
		cos := dot / (math.Sqrt(n1) * math.Sqrt(n2))
		if cos < 0.99999 {
			t.Fatalf("BK128 B=%d cosine=%.8f < 0.99999", B, cos)
		}

		// Cold-L2 timing.
		benchK := func(k uintptr, params []unsafe.Pointer) float64 {
			for i := 0; i < 4; i++ {
				_ = d.launch(k, gx, gy, 1, 256, 1, 1, 0, 0, &params[0], 0)
			}
			_ = d.sync()
			best := 1e9
			for i := 0; i < 15; i++ {
				if memsetD32 != nil {
					_ = memsetD32(dFlush, uint32(i+1), flushBytes/4)
					_ = d.sync()
				}
				t0 := time.Now()
				_ = d.launch(k, gx, gy, 1, 256, 1, 1, 0, 0, &params[0], 0)
				_ = d.sync()
				if ms := float64(time.Since(t0)) / float64(time.Millisecond); ms < best {
					best = ms
				}
			}
			return best
		}
		t64 := benchK(opsY.kGEMMB64, p64)
		t128 := benchK(opsZ.kGEMMB64BK128, p128)
		runtime.KeepAlive(p64)
		runtime.KeepAlive(p128)
		t.Logf("MLP 19968x6656 B=%3d cold-L2: BK64=%.3f ms | BK128+transposed=%.3f ms (%.2fx) | cos=%.8f", B, t64, t128, t64/t128, cos)
		_ = d.free(dXC)
		_ = d.free(dXS)
		_ = d.free(dXG)
		_ = d.free(dO64)
		_ = d.free(dO128)
	}

	// Z2) lm_head uint4 vs u2 across 202,048 x 6,656 (grid=560).
	const vocab = 202048
	const lmGrid = 560
	lmC := randBytes(vocab * (cols / 2))
	lmS := randBytes(vocab * (cols / 16))
	xLM := make([]float32, cols)
	for i := range xLM {
		xLM[i] = float32(rng.NormFloat64() * 0.3)
	}
	var dLMC, dLMS, dXLM, dV1, dI1, dV2, dI2 uint64
	_ = d.alloc(&dLMC, uintptr(len(lmC)))
	_ = d.alloc(&dLMS, uintptr(len(lmS)))
	_ = d.alloc(&dXLM, uintptr(cols*4))
	_ = d.alloc(&dV1, uintptr(lmGrid*4))
	_ = d.alloc(&dI1, uintptr(lmGrid*4))
	_ = d.alloc(&dV2, uintptr(lmGrid*4))
	_ = d.alloc(&dI2, uintptr(lmGrid*4))
	_ = d.htoD(dLMC, unsafe.Pointer(&lmC[0]), uintptr(len(lmC)))
	_ = d.htoD(dLMS, unsafe.Pointer(&lmS[0]), uintptr(len(lmS)))
	_ = d.htoD(dXLM, unsafe.Pointer(&xLM[0]), uintptr(cols*4))
	defer func() {
		for _, p := range []uint64{dLMC, dLMS, dXLM, dV1, dI1, dV2, dI2} {
			_ = d.free(p)
		}
	}()
	v32, c32 := int32(vocab), int32(cols)
	pU2 := []unsafe.Pointer{unsafe.Pointer(&dLMC), unsafe.Pointer(&dLMS), unsafe.Pointer(&gScale), unsafe.Pointer(&dXLM), unsafe.Pointer(&v32), unsafe.Pointer(&c32), unsafe.Pointer(&dV1), unsafe.Pointer(&dI1)}
	pV4 := []unsafe.Pointer{unsafe.Pointer(&dLMC), unsafe.Pointer(&dLMS), unsafe.Pointer(&gScale), unsafe.Pointer(&dXLM), unsafe.Pointer(&v32), unsafe.Pointer(&c32), unsafe.Pointer(&dV2), unsafe.Pointer(&dI2)}
	_ = d.launch(opsU.kLMHeadArgmax1, lmGrid, 1, 1, 128, 1, 1, 0, 0, &pU2[0], 0)
	_ = d.launch(opsZ.kLMHeadS1V4, lmGrid, 1, 1, 128, 1, 1, 0, 0, &pV4[0], 0)
	_ = d.sync()
	bv1, bv2 := make([]float32, lmGrid), make([]float32, lmGrid)
	bi1, bi2 := make([]int32, lmGrid), make([]int32, lmGrid)
	_ = d.dtoH(unsafe.Pointer(&bv1[0]), dV1, uintptr(lmGrid*4))
	_ = d.dtoH(unsafe.Pointer(&bv2[0]), dV2, uintptr(lmGrid*4))
	_ = d.dtoH(unsafe.Pointer(&bi1[0]), dI1, uintptr(lmGrid*4))
	_ = d.dtoH(unsafe.Pointer(&bi2[0]), dI2, uintptr(lmGrid*4))
	w1, w2 := 0, 0
	for i := 1; i < lmGrid; i++ {
		if bv1[i] > bv1[w1] {
			w1 = i
		}
		if bv2[i] > bv2[w2] {
			w2 = i
		}
	}
	if bi1[w1] != bi2[w2] {
		t.Fatalf("lm_head v4 argmax mismatch: u2=%d(%.4f) v4=%d(%.4f)", bi1[w1], bv1[w1], bi2[w2], bv2[w2])
	}
	benchLM := func(k uintptr, p []unsafe.Pointer) float64 {
		best := 1e9
		for i := 0; i < 15; i++ {
			if memsetD32 != nil {
				_ = memsetD32(dFlush, uint32(i+1), flushBytes/4)
				_ = d.sync()
			}
			t0 := time.Now()
			_ = d.launch(k, lmGrid, 1, 1, 128, 1, 1, 0, 0, &p[0], 0)
			_ = d.sync()
			if ms := float64(time.Since(t0)) / float64(time.Millisecond); ms < best {
				best = ms
			}
		}
		return best
	}
	tu2 := benchLM(opsU.kLMHeadArgmax1, pU2)
	tv4 := benchLM(opsZ.kLMHeadS1V4, pV4)
	runtime.KeepAlive(pU2)
	runtime.KeepAlive(pV4)
	lmBytes := float64(len(lmC) + len(lmS))
	t.Logf("lm_head 202048x6656 cold-L2: u2=%.3f ms (%.1f GB/s) | v4=%.3f ms (%.1f GB/s) | winner_id=%d",
		tu2, lmBytes/(tu2*1e6), tv4, lmBytes/(tv4*1e6), bi1[w1])
}

func TestWaveZRealLayer0FP64ParityAudit(t *testing.T) {
	const modelDir = "/home/draco/work/eos/datasets/muse-glimmer-1.5-30b-nvfp4"
	if _, err := os.Stat(modelDir + "/config.json"); err != nil {
		t.Skip("real checkpoint absent")
	}
	store, err := OpenSafetensorsDir(modelDir)
	if err != nil {
		t.Fatalf("open safetensors: %v", err)
	}
	defer store.Close()

	// Audit real Layer 0 q_proj NVFP4 GEMV: exact FP64 reference (using fixed DecodeUE4M3) vs SM 12.0 GPU!
	qMat, err := readNVFP4Checked(store, "model.language_model.layers.0.self_attn.q_proj")
	if err != nil {
		t.Fatalf("read q_proj: %v", err)
	}
	normW, _, err := store.ReadFloat32("model.language_model.layers.0.input_layernorm.weight")
	if err != nil {
		t.Fatalf("read norm: %v", err)
	}
	x := make([]float32, qMat.cols)
	for i := range x {
		x[i] = float32(math.Sin(float64(i)*0.017)) * (1.0 + normW[i])
	}

	// Exact FP64 CPU reference on first 256 rows (fast!) + GPU on full matrix.
	const checkRows = 256
	ref64 := make([]float64, checkRows)
	for r := 0; r < checkRows; r++ {
		var acc float64
		for g := 0; g < qMat.cols/16; g++ {
			sc := float64(DecodeUE4M3(qMat.scales[r*(qMat.cols/16)+g])) * float64(qMat.scale2)
			cb := r*(qMat.cols/2) + g*8
			base := g * 16
			var gs float64
			for j := 0; j < 8; j++ {
				b := qMat.codes[cb+j]
				gs += float64(DecodeFP4E2M1(b&0x0f)) * float64(x[base+j*2])
				gs += float64(DecodeFP4E2M1(b>>4)) * float64(x[base+j*2+1])
			}
			acc += gs * sc
		}
		ref64[r] = acc
	}

	lib, d, dev, info, err := openDriver(0)
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer purego.Dlclose(lib)
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var ctx uintptr
	_ = d.retain(&ctx, dev)
	defer d.release(dev)
	_ = d.push(ctx)
	defer func() { var p uintptr; _ = d.pop(&p) }()
	ops, err := compileGlimmerOps(d, info.SMMajor, info.SMMinor)
	if err != nil {
		t.Fatalf("compileGlimmerOps: %v", err)
	}
	defer ops.close(d)

	var dC, dS, dX, dO uint64
	_ = d.alloc(&dC, uintptr(len(qMat.codes)))
	_ = d.alloc(&dS, uintptr(len(qMat.scales)))
	_ = d.alloc(&dX, uintptr(len(x)*4))
	_ = d.alloc(&dO, uintptr(qMat.rows*4))
	_ = d.htoD(dC, unsafe.Pointer(&qMat.codes[0]), uintptr(len(qMat.codes)))
	_ = d.htoD(dS, unsafe.Pointer(&qMat.scales[0]), uintptr(len(qMat.scales)))
	_ = d.htoD(dX, unsafe.Pointer(&x[0]), uintptr(len(x)*4))
	defer func() { _ = d.free(dC); _ = d.free(dS); _ = d.free(dX); _ = d.free(dO) }()

	r32, c32 := int32(qMat.rows), int32(qMat.cols)
	gs := qMat.scale2
	p := []unsafe.Pointer{unsafe.Pointer(&dC), unsafe.Pointer(&dS), unsafe.Pointer(&gs), unsafe.Pointer(&dX), unsafe.Pointer(&dO), unsafe.Pointer(&r32), unsafe.Pointer(&c32)}
	_ = d.launch(ops.kGEMV, uint32((qMat.rows+3)/4), 1, 1, 128, 1, 1, 0, 0, &p[0], 0)
	_ = d.sync()
	runtime.KeepAlive(p)
	got := make([]float32, checkRows)
	_ = d.dtoH(unsafe.Pointer(&got[0]), dO, uintptr(checkRows*4))

	var dot, n1, n2, maxAbs float64
	for i := 0; i < checkRows; i++ {
		dot += ref64[i] * float64(got[i])
		n1 += ref64[i] * ref64[i]
		n2 += float64(got[i]) * float64(got[i])
		if ad := math.Abs(ref64[i] - float64(got[i])); ad > maxAbs {
			maxAbs = ad
		}
	}
	cos := dot / (math.Sqrt(n1) * math.Sqrt(n2))

	// Also compute softmax KL(FP64 || GPU) over the 256 logits.
	sm := func(vals []float64) []float64 {
		m := -1e30
		for _, v := range vals {
			if v > m {
				m = v
			}
		}
		out := make([]float64, len(vals))
		sum := 0.0
		for i, v := range vals {
			out[i] = math.Exp(v - m)
			sum += out[i]
		}
		for i := range out {
			out[i] /= sum
		}
		return out
	}
	got64 := make([]float64, checkRows)
	for i := range got64 {
		got64[i] = float64(got[i])
	}
	pRef, pGot := sm(ref64), sm(got64)
	kl := 0.0
	for i := range pRef {
		if pRef[i] > 0 && pGot[i] > 0 {
			kl += pRef[i] * math.Log(pRef[i]/pGot[i])
		}
	}
	t.Logf("REAL Layer 0 q_proj FP64 audit (vs SM120 GPU): cosine=%.10f maxAbs=%.3e KL=%.3e", cos, maxAbs, kl)
	if cos < 0.999999 || kl > 1e-8 {
		t.Fatalf("Layer 0 FP64 audit failed: cos=%.10f kl=%.3e", cos, kl)
	}
}

func TestWaveZQuantizedCPUDFlash2ParityAndBench(t *testing.T) {
	const rows, cols = 2048, 2048
	rng := rand.New(rand.NewSource(123))
	w := make([]float32, rows*cols)
	x := make([]float32, cols)
	for i := range w {
		w[i] = float32(rng.NormFloat64() * 0.05)
	}
	for i := range x {
		x[i] = float32(rng.NormFloat64() * 0.5)
	}
	ref := make([]float32, rows)
	for r := 0; r < rows; r++ {
		var s float32
		for c := 0; c < cols; c++ {
			s += w[r*cols+c] * x[c]
		}
		ref[r] = s
	}
	for _, bits := range []int{8, 4} {
		q, err := QuantizeLinearCPU(w, nil, rows, cols, bits)
		if err != nil {
			t.Fatalf("QuantizeLinearCPU(%d): %v", bits, err)
		}
		out := make([]float32, rows)
		q.MatVec(x, out)
		t0 := time.Now()
		const iters = 10
		for i := 0; i < iters; i++ {
			q.MatVec(x, out)
		}
		ms := float64(time.Since(t0)) / float64(time.Millisecond) / iters
		var dot, n1, n2 float64
		for i := range ref {
			dot += float64(ref[i]) * float64(out[i])
			n1 += float64(ref[i]) * float64(ref[i])
			n2 += float64(out[i]) * float64(out[i])
		}
		cos := dot / (math.Sqrt(n1) * math.Sqrt(n2))
		fp32Bytes := int64(rows * cols * 4)
		t.Logf("DFlash-2 CPU INT%d (%dx%d): %.2f ms/matvec, cos=%.6f, %.2fx compression (%.2f MiB vs %.2f MiB FP32)",
			bits, rows, cols, ms, cos, float64(fp32Bytes)/float64(q.ByteSize()), float64(q.ByteSize())/(1<<20), float64(fp32Bytes)/(1<<20))
		minCos := 0.995
		if bits == 8 {
			minCos = 0.9995
		}
		if cos < minCos {
			t.Fatalf("INT%d cosine=%.6f < %f", bits, cos, minCos)
		}
	}
}
