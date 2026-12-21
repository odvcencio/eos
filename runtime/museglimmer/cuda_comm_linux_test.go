//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"math"
	"math/rand"
	"os"
	"runtime"
	"testing"
	"unsafe"

	"github.com/ebitengine/purego"
)

const testNVFP4OpsCUDA = `
__device__ __forceinline__ float decode_e2m1(unsigned char n) {
    const float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = lut[n & 7u];
    return (n & 8u) ? -v : v;
}

__device__ __forceinline__ float decode_ue4m3(unsigned char b) {
    if (b == 0x7fu) return 0.0f;
    float sign = (b & 0x80u) ? -1.0f : 1.0f;
    int e = (int)((b >> 3) & 15u);
    int m = (int)(b & 7u);
    if (e == 0) return sign * (float)m * (1.0f / 512.0f);
    return sign * (1.0f + (float)m * 0.125f) * ldexpf(1.0f, e - 7);
}

extern "C" __global__ void test_nvfp4_matvec_f32(
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ scales,
    float scale2,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const unsigned char* rc = codes + (size_t)r * (cols >> 1);
    const unsigned char* rs = scales + (size_t)r * (cols >> 4);
    float acc = 0.0f;
    for (int c = 0; c < cols; c += 16) {
        float sc = decode_ue4m3(rs[c >> 4]) * scale2;
        float blk = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; j += 2) {
            unsigned char pk = rc[(c + j) >> 1];
            blk += decode_e2m1(pk & 0x0fu) * x[c + j];
            blk += decode_e2m1((pk >> 4) & 0x0fu) * x[c + j + 1];
        }
        acc += blk * sc;
    }
    y[r] = acc;
}

extern "C" __global__ void test_swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float silu = g / (1.0f + expf(-g));
    out[i] = silu * up[i];
}

extern "C" __global__ void test_add_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = a[i] + b[i];
}

extern "C" __global__ void test_gated_attn_1tok_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int nQ,
    int nKV,
    int headDim
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = nQ * headDim;
    if (i >= total) return;
    int qh = i / headDim;
    int d = i % headDim;
    int kvh = qh / (nQ / nKV);
    float qk = q[i] * k[kvh * headDim + d];
    (void)qk;
    // Single-token causal attention: softmax([score]) == 1.0, so output = v[kvh, d] * sigmoid(gate[qh, d]).
    float g = gate[i];
    float sig = 1.0f / (1.0f + expf(-g));
    out[i] = v[kvh * headDim + d] * sig;
}
`

type testRankKernels struct {
	mod       uintptr
	matvec    uintptr
	swiglu    uintptr
	add       uintptr
	gatedAttn uintptr
}

func compileTestNVFP4PTX(t *testing.T) []byte {
	t.Helper()
	var nvLib uintptr
	var err error
	for _, name := range []string{"libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"} {
		nvLib, err = purego.Dlopen(name, purego.RTLD_NOW|purego.RTLD_LOCAL)
		if err == nil {
			break
		}
	}
	if nvLib == 0 {
		t.Skipf("libnvrtc unavailable: %v", err)
	}
	defer func() { _ = purego.Dlclose(nvLib) }()

	var (
		nvCreate  func(*uintptr, *byte, *byte, int32, **byte, **byte) int32
		nvCompile func(uintptr, int32, **byte) int32
		nvPTXSize func(uintptr, *uintptr) int32
		nvPTX     func(uintptr, *byte) int32
		nvDestroy func(*uintptr) int32
		nvLogSize func(uintptr, *uintptr) int32
		nvLog     func(uintptr, *byte) int32
	)
	for _, s := range []struct {
		n string
		p any
	}{
		{"nvrtcCreateProgram", &nvCreate},
		{"nvrtcCompileProgram", &nvCompile},
		{"nvrtcGetPTXSize", &nvPTXSize},
		{"nvrtcGetPTX", &nvPTX},
		{"nvrtcDestroyProgram", &nvDestroy},
		{"nvrtcGetProgramLogSize", &nvLogSize},
		{"nvrtcGetProgramLog", &nvLog},
	} {
		addr, e := purego.Dlsym(nvLib, s.n)
		if e != nil {
			t.Skipf("missing %s: %v", s.n, e)
		}
		purego.RegisterFunc(s.p, addr)
	}
	src := append([]byte(testNVFP4OpsCUDA), 0)
	fname := []byte("test_tp_pp.cu\x00")
	var prog uintptr
	if rc := nvCreate(&prog, &src[0], &fname[0], 0, nil, nil); rc != 0 {
		t.Fatalf("nvrtcCreateProgram: %d", rc)
	}
	defer func() { _ = nvDestroy(&prog) }()
	arch := []byte("--gpu-architecture=compute_80\x00")
	opts := []*byte{&arch[0]}
	rc := nvCompile(prog, 1, &opts[0])
	if rc != 0 {
		rc = nvCompile(prog, 0, nil)
	}
	runtime.KeepAlive(arch)
	runtime.KeepAlive(opts)
	runtime.KeepAlive(src)
	runtime.KeepAlive(fname)
	if rc != 0 {
		var lsz uintptr
		_ = nvLogSize(prog, &lsz)
		buf := make([]byte, lsz)
		if lsz > 0 {
			_ = nvLog(prog, &buf[0])
		}
		t.Fatalf("nvrtcCompileProgram failed (%d): %s", rc, string(buf))
	}
	var psz uintptr
	if rc := nvPTXSize(prog, &psz); rc != 0 {
		t.Fatalf("nvrtcGetPTXSize: %d", rc)
	}
	ptx := make([]byte, psz)
	if rc := nvPTX(prog, &ptx[0]); rc != 0 {
		t.Fatalf("nvrtcGetPTX: %d", rc)
	}
	return ptx
}

func loadTestRankKernels(t *testing.T, comm *CUDAComm, rank int, ptx []byte) testRankKernels {
	t.Helper()
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := comm.PushRank(rank); err != nil {
		t.Fatalf("PushRank(%d): %v", rank, err)
	}
	defer func() { _ = comm.PopRank() }()
	var k testRankKernels
	if err := cudaErr("cuModuleLoadData", comm.d.moduleLoad(&k.mod, unsafe.Pointer(&ptx[0]))); err != nil {
		t.Fatalf("rank %d moduleLoad: %v", rank, err)
	}
	runtime.KeepAlive(ptx)
	loadFn := func(name string) uintptr {
		cn := append([]byte(name), 0)
		var fn uintptr
		if err := cudaErr("cuModuleGetFunction("+name+")", comm.d.moduleGetFn(&fn, k.mod, &cn[0])); err != nil {
			t.Fatalf("rank %d get %s: %v", rank, name, err)
		}
		runtime.KeepAlive(cn)
		return fn
	}
	k.matvec = loadFn("test_nvfp4_matvec_f32")
	k.swiglu = loadFn("test_swiglu_f32")
	k.add = loadFn("test_add_f32")
	k.gatedAttn = loadFn("test_gated_attn_1tok_f32")
	return k
}

type gpuNVFP4Mat struct {
	codes  uint64
	scales uint64
	scale2 float32
	rows   int
	cols   int
}

func uploadNVFP4Mat(t *testing.T, comm *CUDAComm, rank int, mat NVFP4Tensor) gpuNVFP4Mat {
	t.Helper()
	cPtr, err := comm.Alloc(rank, uintptr(len(mat.Codes)))
	if err != nil {
		t.Fatal(err)
	}
	sPtr, err := comm.Alloc(rank, uintptr(len(mat.Scales)))
	if err != nil {
		t.Fatal(err)
	}
	if err := comm.CopyHtoD(rank, cPtr, mat.Codes); err != nil {
		t.Fatal(err)
	}
	if err := comm.CopyHtoD(rank, sPtr, mat.Scales); err != nil {
		t.Fatal(err)
	}
	return gpuNVFP4Mat{codes: cPtr, scales: sPtr, scale2: mat.Scale2, rows: mat.Rows, cols: mat.Cols}
}

func freeNVFP4Mat(comm *CUDAComm, rank int, m gpuNVFP4Mat) {
	_ = comm.Free(rank, m.codes)
	_ = comm.Free(rank, m.scales)
}

func launchMatvec(t *testing.T, comm *CUDAComm, rank int, k testRankKernels, m gpuNVFP4Mat, dX, dY uint64) {
	t.Helper()
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := comm.PushRank(rank); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = comm.PopRank() }()
	s2 := m.scale2
	r32, c32 := int32(m.rows), int32(m.cols)
	grid := uint32((m.rows + 127) / 128)
	params := [7]unsafe.Pointer{
		unsafe.Pointer(&m.codes), unsafe.Pointer(&m.scales), unsafe.Pointer(&s2),
		unsafe.Pointer(&dX), unsafe.Pointer(&dY),
		unsafe.Pointer(&r32), unsafe.Pointer(&c32),
	}
	if err := cudaErr("launch matvec", comm.d.launchKernel(k.matvec, grid, 1, 1, 128, 1, 1, 0, comm.Stream(rank), &params[0], 0)); err != nil {
		t.Fatal(err)
	}
	runtime.KeepAlive(params)
}

func launchVec3(t *testing.T, comm *CUDAComm, rank int, fn uintptr, dA, dB, dOut uint64, n int) {
	t.Helper()
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := comm.PushRank(rank); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = comm.PopRank() }()
	n32 := int32(n)
	grid := uint32((n + 127) / 128)
	params := [4]unsafe.Pointer{
		unsafe.Pointer(&dA), unsafe.Pointer(&dB), unsafe.Pointer(&dOut), unsafe.Pointer(&n32),
	}
	if err := cudaErr("launch vec3", comm.d.launchKernel(fn, grid, 1, 1, 128, 1, 1, 0, comm.Stream(rank), &params[0], 0)); err != nil {
		t.Fatal(err)
	}
	runtime.KeepAlive(params)
}

func launchGatedAttn(t *testing.T, comm *CUDAComm, rank int, k testRankKernels, dQ, dK, dV, dGate, dOut uint64, nQ, nKV, hd int) {
	t.Helper()
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := comm.PushRank(rank); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = comm.PopRank() }()
	nq32, nkv32, hd32 := int32(nQ), int32(nKV), int32(hd)
	total := nQ * hd
	grid := uint32((total + 127) / 128)
	params := [8]unsafe.Pointer{
		unsafe.Pointer(&dQ), unsafe.Pointer(&dK), unsafe.Pointer(&dV),
		unsafe.Pointer(&dGate), unsafe.Pointer(&dOut),
		unsafe.Pointer(&nq32), unsafe.Pointer(&nkv32), unsafe.Pointer(&hd32),
	}
	if err := cudaErr("launch gatedAttn", comm.d.launchKernel(k.gatedAttn, grid, 1, 1, 128, 1, 1, 0, comm.Stream(rank), &params[0], 0)); err != nil {
		t.Fatal(err)
	}
	runtime.KeepAlive(params)
}

func makeRandNVFP4(t *testing.T, rng *rand.Rand, rows, cols int) NVFP4Tensor {
	t.Helper()
	w := make([]float32, rows*cols)
	scale := float32(1.0 / math.Sqrt(float64(cols)))
	for i := range w {
		w[i] = float32(rng.NormFloat64()) * scale
	}
	codes, scales, s2, err := QuantizeNVFP4CPU(w, rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	return NVFP4Tensor{Codes: codes, Scales: scales, Scale2: s2, Rows: rows, Cols: cols}
}

type hostLayerNVFP4 struct {
	q, k, v, gate, o         NVFP4Tensor
	mlpGate, mlpUp, mlpDown  NVFP4Tensor
}

func makeRandLayerNVFP4(t *testing.T, rng *rand.Rand, hidden, inter, qDim, kvDim int) hostLayerNVFP4 {
	t.Helper()
	return hostLayerNVFP4{
		q:       makeRandNVFP4(t, rng, qDim, hidden),
		k:       makeRandNVFP4(t, rng, kvDim, hidden),
		v:       makeRandNVFP4(t, rng, kvDim, hidden),
		gate:    makeRandNVFP4(t, rng, qDim, hidden),
		o:       makeRandNVFP4(t, rng, hidden, qDim),
		mlpGate: makeRandNVFP4(t, rng, inter, hidden),
		mlpUp:   makeRandNVFP4(t, rng, inter, hidden),
		mlpDown: makeRandNVFP4(t, rng, hidden, inter),
	}
}

func runGPULayerSingle(t *testing.T, comm *CUDAComm, rank int, k testRankKernels, l hostLayerNVFP4, x []float32, nQ, nKV, hd int) []float32 {
	t.Helper()
	hidden := l.q.Cols
	qDim := nQ * hd
	kvDim := nKV * hd
	inter := l.mlpGate.Rows

	gq := uploadNVFP4Mat(t, comm, rank, l.q)
	gk := uploadNVFP4Mat(t, comm, rank, l.k)
	gv := uploadNVFP4Mat(t, comm, rank, l.v)
	gg := uploadNVFP4Mat(t, comm, rank, l.gate)
	goM := uploadNVFP4Mat(t, comm, rank, l.o)
	gmg := uploadNVFP4Mat(t, comm, rank, l.mlpGate)
	gmu := uploadNVFP4Mat(t, comm, rank, l.mlpUp)
	gmd := uploadNVFP4Mat(t, comm, rank, l.mlpDown)
	defer func() {
		for _, m := range []gpuNVFP4Mat{gq, gk, gv, gg, goM, gmg, gmu, gmd} {
			freeNVFP4Mat(comm, rank, m)
		}
	}()

	allocF := func(n int) uint64 {
		p, err := comm.Alloc(rank, uintptr(n*4))
		if err != nil {
			t.Fatal(err)
		}
		return p
	}
	dX := allocF(hidden)
	dQ := allocF(qDim)
	dK := allocF(kvDim)
	dV := allocF(kvDim)
	dG := allocF(qDim)
	dAttn := allocF(qDim)
	dO := allocF(hidden)
	dH := allocF(hidden)
	dMG := allocF(inter)
	dMU := allocF(inter)
	dAct := allocF(inter)
	dMO := allocF(hidden)
	dY := allocF(hidden)
	defer func() {
		for _, p := range []uint64{dX, dQ, dK, dV, dG, dAttn, dO, dH, dMG, dMU, dAct, dMO, dY} {
			_ = comm.Free(rank, p)
		}
	}()

	if err := comm.CopyHtoDF32(rank, dX, x); err != nil {
		t.Fatal(err)
	}
	launchMatvec(t, comm, rank, k, gq, dX, dQ)
	launchMatvec(t, comm, rank, k, gk, dX, dK)
	launchMatvec(t, comm, rank, k, gv, dX, dV)
	launchMatvec(t, comm, rank, k, gg, dX, dG)
	launchGatedAttn(t, comm, rank, k, dQ, dK, dV, dG, dAttn, nQ, nKV, hd)
	launchMatvec(t, comm, rank, k, goM, dAttn, dO)
	launchVec3(t, comm, rank, k.add, dX, dO, dH, hidden)
	launchMatvec(t, comm, rank, k, gmg, dH, dMG)
	launchMatvec(t, comm, rank, k, gmu, dH, dMU)
	launchVec3(t, comm, rank, k.swiglu, dMG, dMU, dAct, inter)
	launchMatvec(t, comm, rank, k, gmd, dAct, dMO)
	launchVec3(t, comm, rank, k.add, dH, dMO, dY, hidden)
	if err := comm.SyncAll(); err != nil {
		t.Fatal(err)
	}
	out := make([]float32, hidden)
	if err := comm.CopyDtoHF32(rank, out, dY); err != nil {
		t.Fatal(err)
	}
	return out
}

func TestCUDACommTP2AndPP2Parity(t *testing.T) {
	if _, err := os.Stat("/usr/lib/x86_64-linux-gnu/libcuda.so.1"); err != nil {
		if _, err2 := os.Stat("/usr/local/cuda/lib64/libcuda.so.1"); err2 != nil {
			t.Skip("CUDA driver library unavailable")
		}
	}
	ptx := compileTestNVFP4PTX(t)
	comm, err := NewCUDAComm(2)
	if err != nil {
		t.Skipf("NewCUDAComm(2) unavailable: %v", err)
	}
	defer func() { _ = comm.Close() }()

	k0 := loadTestRankKernels(t, comm, 0, ptx)
	k1 := loadTestRankKernels(t, comm, 1, ptx)
	defer func() {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		if comm.PushRank(0) == nil {
			_ = comm.d.moduleUnload(k0.mod)
			_ = comm.PopRank()
		}
		if comm.PushRank(1) == nil {
			_ = comm.d.moduleUnload(k1.mod)
			_ = comm.PopRank()
		}
	}()
	ks := []testRankKernels{k0, k1}

	const (
		hidden = 128
		inter  = 256
		nQ     = 4
		nKV    = 2
		hd     = 32
		qDim   = nQ * hd
		kvDim  = nKV * hd
	)
	cfg := Config{
		TextConfig: TextConfig{
			HiddenSize:        hidden,
			IntermediateSize:  inter,
			NumAttentionHeads: nQ,
			NumKeyValueHeads:  nKV,
			HeadDim:           hd,
			NumHiddenLayers:   4,
		},
	}

	rng := rand.New(rand.NewSource(20261221))
	x := make([]float32, hidden)
	for i := range x {
		x[i] = float32(rng.NormFloat64()) * 0.5
	}

	// =========================================================================
	// 1. TP=2 parity: Megatron Column+Row sharded NVFP4 layer + AllReduceSumF32
	// =========================================================================
	layer := makeRandLayerNVFP4(t, rng, hidden, inter, qDim, kvDim)
	refTP := runGPULayerSingle(t, comm, 0, ks[0], layer, x, nQ, nKV, hd)

	plans, err := PlanTPShards(cfg, 2)
	if err != nil {
		t.Fatal(err)
	}
	type rankBufs struct {
		q, k, v, gate, o        gpuNVFP4Mat
		mlpGate, mlpUp, mlpDown gpuNVFP4Mat
		dX, dQ, dK, dV, dG      uint64
		dAttn, dO, dH           uint64
		dMG, dMU, dAct, dMO, dY uint64
	}
	var rb [2]rankBufs
	for r := 0; r < 2; r++ {
		p := plans[r]
		must := func(m NVFP4Tensor, err error) NVFP4Tensor {
			if err != nil {
				t.Fatalf("rank %d shard: %v", r, err)
			}
			return m
		}
		qS := must(ShardNVFP4Rows(layer.q, p.QHeadStart*hd, p.QRows))
		kS := must(ShardNVFP4Rows(layer.k, p.KVHeadStart*hd, p.KRows))
		vS := must(ShardNVFP4Rows(layer.v, p.KVHeadStart*hd, p.VRows))
		gS := must(ShardNVFP4Rows(layer.gate, p.QHeadStart*hd, p.GateRows))
		oS := must(ShardNVFP4Cols(layer.o, p.QHeadStart*hd, p.OCols))
		mgS := must(ShardNVFP4Rows(layer.mlpGate, p.InterStart, p.MLPGateRows))
		muS := must(ShardNVFP4Rows(layer.mlpUp, p.InterStart, p.MLPUpRows))
		mdS := must(ShardNVFP4Cols(layer.mlpDown, p.InterStart, p.MLPDownCols))

		rb[r].q = uploadNVFP4Mat(t, comm, r, qS)
		rb[r].k = uploadNVFP4Mat(t, comm, r, kS)
		rb[r].v = uploadNVFP4Mat(t, comm, r, vS)
		rb[r].gate = uploadNVFP4Mat(t, comm, r, gS)
		rb[r].o = uploadNVFP4Mat(t, comm, r, oS)
		rb[r].mlpGate = uploadNVFP4Mat(t, comm, r, mgS)
		rb[r].mlpUp = uploadNVFP4Mat(t, comm, r, muS)
		rb[r].mlpDown = uploadNVFP4Mat(t, comm, r, mdS)

		alloc := func(n int) uint64 {
			ptr, err := comm.Alloc(r, uintptr(n*4))
			if err != nil {
				t.Fatal(err)
			}
			return ptr
		}
		rb[r].dX = alloc(hidden)
		rb[r].dQ = alloc(p.QRows)
		rb[r].dK = alloc(p.KRows)
		rb[r].dV = alloc(p.VRows)
		rb[r].dG = alloc(p.GateRows)
		rb[r].dAttn = alloc(p.QRows)
		rb[r].dO = alloc(hidden)
		rb[r].dH = alloc(hidden)
		rb[r].dMG = alloc(p.MLPGateRows)
		rb[r].dMU = alloc(p.MLPUpRows)
		rb[r].dAct = alloc(p.InterCount)
		rb[r].dMO = alloc(hidden)
		rb[r].dY = alloc(hidden)
		if err := comm.CopyHtoDF32(r, rb[r].dX, x); err != nil {
			t.Fatal(err)
		}
	}
	defer func() {
		for r := 0; r < 2; r++ {
			for _, m := range []gpuNVFP4Mat{rb[r].q, rb[r].k, rb[r].v, rb[r].gate, rb[r].o, rb[r].mlpGate, rb[r].mlpUp, rb[r].mlpDown} {
				freeNVFP4Mat(comm, r, m)
			}
			for _, ptr := range []uint64{rb[r].dX, rb[r].dQ, rb[r].dK, rb[r].dV, rb[r].dG, rb[r].dAttn, rb[r].dO, rb[r].dH, rb[r].dMG, rb[r].dMU, rb[r].dAct, rb[r].dMO, rb[r].dY} {
				_ = comm.Free(r, ptr)
			}
		}
	}()

	for r := 0; r < 2; r++ {
		p := plans[r]
		launchMatvec(t, comm, r, ks[r], rb[r].q, rb[r].dX, rb[r].dQ)
		launchMatvec(t, comm, r, ks[r], rb[r].k, rb[r].dX, rb[r].dK)
		launchMatvec(t, comm, r, ks[r], rb[r].v, rb[r].dX, rb[r].dV)
		launchMatvec(t, comm, r, ks[r], rb[r].gate, rb[r].dX, rb[r].dG)
		launchGatedAttn(t, comm, r, ks[r], rb[r].dQ, rb[r].dK, rb[r].dV, rb[r].dG, rb[r].dAttn, p.QHeadCount, p.KVHeadCount, hd)
		launchMatvec(t, comm, r, ks[r], rb[r].o, rb[r].dAttn, rb[r].dO)
	}
	if err := comm.AllReduceSumF32([]uint64{rb[0].dO, rb[1].dO}, hidden); err != nil {
		t.Fatalf("TP2 AllReduce(O): %v", err)
	}
	for r := 0; r < 2; r++ {
		launchVec3(t, comm, r, ks[r].add, rb[r].dX, rb[r].dO, rb[r].dH, hidden)
		launchMatvec(t, comm, r, ks[r], rb[r].mlpGate, rb[r].dH, rb[r].dMG)
		launchMatvec(t, comm, r, ks[r], rb[r].mlpUp, rb[r].dH, rb[r].dMU)
		launchVec3(t, comm, r, ks[r].swiglu, rb[r].dMG, rb[r].dMU, rb[r].dAct, plans[r].InterCount)
		launchMatvec(t, comm, r, ks[r], rb[r].mlpDown, rb[r].dAct, rb[r].dMO)
	}
	if err := comm.AllReduceSumF32([]uint64{rb[0].dMO, rb[1].dMO}, hidden); err != nil {
		t.Fatalf("TP2 AllReduce(MLPDown): %v", err)
	}
	for r := 0; r < 2; r++ {
		launchVec3(t, comm, r, ks[r].add, rb[r].dH, rb[r].dMO, rb[r].dY, hidden)
	}
	if err := comm.SyncAll(); err != nil {
		t.Fatal(err)
	}

	var maxAbsTP float64
	for r := 0; r < 2; r++ {
		got := make([]float32, hidden)
		if err := comm.CopyDtoHF32(r, got, rb[r].dY); err != nil {
			t.Fatal(err)
		}
		for i := range refTP {
			if d := math.Abs(float64(got[i] - refTP[i])); d > maxAbsTP {
				maxAbsTP = d
			}
		}
	}
	t.Logf("TP=2 NVFP4 parity (emulated=%v, devices=%d, allreduce_calls=%d, last_bytes=%d): max_abs=%.6e",
		comm.Emulated(), comm.DeviceCount(), comm.AllReduceCalls, comm.LastBytesTransferred, maxAbsTP)
	if maxAbsTP > 1e-4 {
		t.Fatalf("TP=2 max_abs=%.6e > 1e-4", maxAbsTP)
	}

	// =========================================================================
	// 2. PP=2 parity: 4-layer NVFP4 stack split across 2 stages via CopyPeerAsync
	// =========================================================================
	layers := make([]hostLayerNVFP4, 4)
	for li := range layers {
		layers[li] = makeRandLayerNVFP4(t, rng, hidden, inter, qDim, kvDim)
	}
	refPP := append([]float32(nil), x...)
	for li := range layers {
		refPP = runGPULayerSingle(t, comm, 0, ks[0], layers[li], refPP, nQ, nKV, hd)
	}

	stages, err := PlanPPStages(len(layers), 2)
	if err != nil {
		t.Fatal(err)
	}
	act := append([]float32(nil), x...)
	for _, st := range stages {
		for li := st.StartLayer; li < st.EndLayer; li++ {
			act = runGPULayerSingle(t, comm, st.Stage, ks[st.Stage], layers[li], act, nQ, nKV, hd)
		}
		if st.Stage == 0 {
			// Exercise cross-context peer copy for stage activation handoff.
			dSrc, err := comm.Alloc(0, uintptr(hidden*4))
			if err != nil {
				t.Fatal(err)
			}
			dDst, err := comm.Alloc(1, uintptr(hidden*4))
			if err != nil {
				_ = comm.Free(0, dSrc)
				t.Fatal(err)
			}
			if err := comm.CopyHtoDF32(0, dSrc, act); err != nil {
				_ = comm.Free(0, dSrc)
				_ = comm.Free(1, dDst)
				t.Fatal(err)
			}
			if err := comm.CopyPeerAsync(1, dDst, 0, dSrc, uintptr(hidden*4)); err != nil {
				_ = comm.Free(0, dSrc)
				_ = comm.Free(1, dDst)
				t.Fatal(err)
			}
			if err := comm.SyncAll(); err != nil {
				_ = comm.Free(0, dSrc)
				_ = comm.Free(1, dDst)
				t.Fatal(err)
			}
			if err := comm.CopyDtoHF32(1, act, dDst); err != nil {
				_ = comm.Free(0, dSrc)
				_ = comm.Free(1, dDst)
				t.Fatal(err)
			}
			_ = comm.Free(0, dSrc)
			_ = comm.Free(1, dDst)
		}
	}
	var maxAbsPP float64
	for i := range refPP {
		if d := math.Abs(float64(act[i] - refPP[i])); d > maxAbsPP {
			maxAbsPP = d
		}
	}
	t.Logf("PP=2 NVFP4 4-layer parity (stages=%+v): max_abs=%.6e", stages, maxAbsPP)
	if maxAbsPP > 1e-4 {
		t.Fatalf("PP=2 max_abs=%.6e > 1e-4", maxAbsPP)
	}
}
