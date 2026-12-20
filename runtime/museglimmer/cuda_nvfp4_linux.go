//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"bytes"
	"compress/gzip"
	"errors"
	"fmt"
	"io"
	"math/rand"
	"runtime"
	"sort"
	"sync"
	"time"
	"unsafe"

	"github.com/ebitengine/purego"
	"m31labs.dev/eos/runtime/backends/cuda"
)

var ErrCUDAUnavailable = errors.New("museglimmer: CUDA runtime/driver unavailable")

type CUDAHardwareInfo struct {
	Available      bool   `json:"available"`
	DeviceName     string `json:"device_name"`
	SMMajor        int    `json:"sm_major"`
	SMMinor        int    `json:"sm_minor"`
	FreeVRAMBytes  uint64 `json:"free_vram_bytes"`
	TotalVRAMBytes uint64 `json:"total_vram_bytes"`
}

type BenchOptions struct {
	WarmupMS  int `json:"warmup_ms"`
	ColdL2MiB int `json:"cold_l2_mib"`
}

type LayerBenchResult struct {
	DeviceName              string  `json:"device_name"`
	SMMajor                 int     `json:"sm_major"`
	SMMinor                 int     `json:"sm_minor"`
	Hidden                  int     `json:"hidden"`
	Inter                   int     `json:"inter"`
	Tokens                  int     `json:"tokens"`
	Iters                   int     `json:"iters"`
	WarmupMS                int     `json:"warmup_ms"`
	ColdL2MiB               int     `json:"cold_l2_mib"`
	FusedPromoted           bool    `json:"fused_promoted"`
	LayerWeightMiB          float64 `json:"layer_weight_mib"`
	ElapsedMS               float64 `json:"elapsed_ms"`
	MSPerLayer              float64 `json:"ms_per_layer"`
	P50MS                   float64 `json:"p50_ms"`
	P95MS                   float64 `json:"p95_ms"`
	MinMS                   float64 `json:"min_ms"`
	MaxMS                   float64 `json:"max_ms"`
	Projected52LayerTokPerS float64 `json:"projected_52_layer_tok_per_sec"`
	EffectiveGBPerSec       float64 `json:"effective_gb_per_sec"`
}

type nvfp4Driver struct {
	init      func(uint32) int32
	device    func(*int32, int32) int32
	attr      func(*int32, int32, int32) int32
	name      func(*byte, int32, int32) int32
	retain    func(*uintptr, int32) int32
	release   func(int32) int32
	push      func(uintptr) int32
	pop       func(*uintptr) int32
	memInfo   func(*uintptr, *uintptr) int32
	alloc     func(*uint64, uintptr) int32
	free      func(uint64) int32
	htoD      func(uint64, unsafe.Pointer, uintptr) int32
	dtoH      func(unsafe.Pointer, uint64, uintptr) int32
	dtoD      func(uint64, uint64, uintptr) int32
	dtoDAsync func(uint64, uint64, uintptr, uintptr) int32
	memsetD32 func(uint64, uint32, uintptr) int32
	hasMemset bool
	load      func(*uintptr, unsafe.Pointer) int32
	fn        func(*uintptr, uintptr, *byte) int32
	unload    func(uintptr) int32
	launch    func(uintptr, uint32, uint32, uint32, uint32, uint32, uint32, uint32, uintptr, *unsafe.Pointer, uintptr) int32
	sync      func() int32

	// Optional CUDA Stream / Graph / Pinned Host Memory symbols.
	streamCreate    func(*uintptr, uint32) int32
	streamDestroy   func(uintptr) int32
	streamSync      func(uintptr) int32
	beginCapture    func(uintptr, int32) int32
	endCapture      func(uintptr, *uintptr) int32
	graphInst       func(*uintptr, uintptr, uint64) int32
	graphDestroy    func(uintptr) int32
	graphLaunch     func(uintptr, uintptr) int32
	graphExecDest   func(uintptr) int32
	htoDAsync       func(uint64, unsafe.Pointer, uintptr, uintptr) int32
	dtoHAsync       func(unsafe.Pointer, uint64, uintptr, uintptr) int32
	hostAlloc       func(*unsafe.Pointer, uintptr, uint32) int32
	hostFree        func(unsafe.Pointer) int32
	hasGraphs       bool
	hasPinned       bool
	hasDtoD         bool
	eventCreate     func(*uintptr, uint32) int32
	eventDestroy    func(uintptr) int32
	eventRecord     func(uintptr, uintptr) int32
	streamWaitEvent func(uintptr, uintptr, uint32) int32
	hasEvents       bool
}

type CUDANVFP4Runner struct {
	mu      sync.Mutex
	d       nvfp4Driver
	lib     uintptr
	ctx     uintptr
	module  uintptr
	dev     int32
	info    CUDAHardwareInfo
	kQuant  uintptr
	kGEMM   uintptr
	kQKV    uintptr
	kGateUp uintptr
	kDown   uintptr
	closed  bool
}

func cudaErr(op string, code int32) error {
	if code != 0 {
		return fmt.Errorf("CUDA %s returned error %d", op, code)
	}
	return nil
}

func openDriver(device int) (uintptr, nvfp4Driver, int32, CUDAHardwareInfo, error) {
	var d nvfp4Driver
	var info CUDAHardwareInfo
	if device < 0 {
		return 0, d, 0, info, fmt.Errorf("invalid CUDA device %d", device)
	}
	var lib uintptr
	var err error
	for _, name := range []string{"libcuda.so.1", "libcuda.so"} {
		lib, err = purego.Dlopen(name, purego.RTLD_NOW|purego.RTLD_LOCAL)
		if err == nil {
			break
		}
	}
	if lib == 0 {
		return 0, d, 0, info, fmt.Errorf("%w: %v", ErrCUDAUnavailable, err)
	}
	syms := []struct {
		name string
		ptr  any
	}{
		{"cuInit", &d.init},
		{"cuDeviceGet", &d.device},
		{"cuDeviceGetAttribute", &d.attr},
		{"cuDeviceGetName", &d.name},
		{"cuDevicePrimaryCtxRetain", &d.retain},
		{"cuDevicePrimaryCtxRelease_v2", &d.release},
		{"cuCtxPushCurrent_v2", &d.push},
		{"cuCtxPopCurrent_v2", &d.pop},
		{"cuMemGetInfo_v2", &d.memInfo},
		{"cuMemAlloc_v2", &d.alloc},
		{"cuMemFree_v2", &d.free},
		{"cuMemcpyHtoD_v2", &d.htoD},
		{"cuMemcpyDtoH_v2", &d.dtoH},
		{"cuModuleLoadData", &d.load},
		{"cuModuleGetFunction", &d.fn},
		{"cuModuleUnload", &d.unload},
		{"cuLaunchKernel", &d.launch},
		{"cuCtxSynchronize", &d.sync},
	}
	for _, s := range syms {
		addr, e := purego.Dlsym(lib, s.name)
		if e != nil {
			_ = purego.Dlclose(lib)
			return 0, d, 0, info, fmt.Errorf("%w: missing symbol %s: %v", ErrCUDAUnavailable, s.name, e)
		}
		purego.RegisterFunc(s.ptr, addr)
	}
	// Optional DtoD, Stream, Graph, and Pinned Host Memory symbols.
	if addr, e := purego.Dlsym(lib, "cuMemcpyDtoD_v2"); e == nil {
		purego.RegisterFunc(&d.dtoD, addr)
		d.hasDtoD = true
	}
	if addr, e := purego.Dlsym(lib, "cuMemcpyDtoDAsync_v2"); e == nil {
		purego.RegisterFunc(&d.dtoDAsync, addr)
	}
	if addr, e := purego.Dlsym(lib, "cuMemsetD32_v2"); e == nil {
		purego.RegisterFunc(&d.memsetD32, addr)
		d.hasMemset = true
	}
	graphOK := true
	for _, s := range []struct {
		name string
		ptr  any
	}{
		{"cuStreamCreate", &d.streamCreate},
		{"cuStreamDestroy_v2", &d.streamDestroy},
		{"cuStreamSynchronize", &d.streamSync},
		{"cuStreamBeginCapture_v2", &d.beginCapture},
		{"cuStreamEndCapture", &d.endCapture},
		{"cuGraphInstantiateWithFlags", &d.graphInst},
		{"cuGraphDestroy", &d.graphDestroy},
		{"cuGraphLaunch", &d.graphLaunch},
		{"cuGraphExecDestroy", &d.graphExecDest},
		{"cuMemcpyHtoDAsync_v2", &d.htoDAsync},
		{"cuMemcpyDtoHAsync_v2", &d.dtoHAsync},
	} {
		addr, e := purego.Dlsym(lib, s.name)
		if e != nil {
			graphOK = false
			break
		}
		purego.RegisterFunc(s.ptr, addr)
	}
	d.hasGraphs = graphOK

	pinOK := true
	for _, s := range []struct {
		name string
		ptr  any
	}{
		{"cuMemHostAlloc", &d.hostAlloc},
		{"cuMemFreeHost", &d.hostFree},
	} {
		addr, e := purego.Dlsym(lib, s.name)
		if e != nil {
			pinOK = false
			break
		}
		purego.RegisterFunc(s.ptr, addr)
	}
	d.hasPinned = pinOK
	eventOK := true
	for _, s := range []struct {
		name string
		ptr  any
	}{
		{"cuEventCreate", &d.eventCreate},
		{"cuEventDestroy_v2", &d.eventDestroy},
		{"cuEventRecord", &d.eventRecord},
		{"cuStreamWaitEvent", &d.streamWaitEvent},
	} {
		addr, e := purego.Dlsym(lib, s.name)
		if e != nil {
			eventOK = false
			break
		}
		purego.RegisterFunc(s.ptr, addr)
	}
	d.hasEvents = eventOK
	if e := cudaErr("cuInit", d.init(0)); e != nil {
		_ = purego.Dlclose(lib)
		return 0, d, 0, info, fmt.Errorf("%w: %v", ErrCUDAUnavailable, e)
	}
	var dev int32
	if e := cudaErr("cuDeviceGet", d.device(&dev, int32(device))); e != nil {
		_ = purego.Dlclose(lib)
		return 0, d, 0, info, fmt.Errorf("%w: %v", ErrCUDAUnavailable, e)
	}
	var maj, min int32
	_ = d.attr(&maj, 75, dev)
	_ = d.attr(&min, 76, dev)
	var nameBuf [256]byte
	if e := cudaErr("cuDeviceGetName", d.name(&nameBuf[0], 256, dev)); e != nil {
		_ = purego.Dlclose(lib)
		return 0, d, 0, info, fmt.Errorf("%w: %v", ErrCUDAUnavailable, e)
	}
	devName := string(bytes.TrimRight(nameBuf[:], "\x00"))
	if i := bytes.IndexByte(nameBuf[:], 0); i >= 0 {
		devName = string(nameBuf[:i])
	}
	info = CUDAHardwareInfo{
		Available:  true,
		DeviceName: devName,
		SMMajor:    int(maj),
		SMMinor:    int(min),
	}
	return lib, d, dev, info, nil
}

// QueryCUDAHardware reports device name, compute capability, and live free/total VRAM.
func QueryCUDAHardware(device int) (CUDAHardwareInfo, error) {
	lib, d, dev, info, err := openDriver(device)
	if err != nil {
		return CUDAHardwareInfo{}, err
	}
	defer func() { _ = purego.Dlclose(lib) }()

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	var ctx uintptr
	if e := cudaErr("cuDevicePrimaryCtxRetain", d.retain(&ctx, dev)); e != nil {
		return CUDAHardwareInfo{}, fmt.Errorf("%w: %v", ErrCUDAUnavailable, e)
	}
	defer func() { _ = d.release(dev) }()
	if e := cudaErr("cuCtxPushCurrent", d.push(ctx)); e != nil {
		return CUDAHardwareInfo{}, fmt.Errorf("%w: %v", ErrCUDAUnavailable, e)
	}
	defer func() { var p uintptr; _ = d.pop(&p) }()

	var freeB, totalB uintptr
	if e := cudaErr("cuMemGetInfo_v2", d.memInfo(&freeB, &totalB)); e != nil {
		return info, e
	}
	info.FreeVRAMBytes = uint64(freeB)
	info.TotalVRAMBytes = uint64(totalB)
	return info, nil
}

func decompressPTX(gz []byte) ([]byte, error) {
	if len(gz) == 0 {
		return nil, fmt.Errorf("%w: embedded SM 12.0 NVFP4 PTX is empty", ErrCUDAUnavailable)
	}
	zr, err := gzip.NewReader(bytes.NewReader(gz))
	if err != nil {
		return nil, err
	}
	ptx, err := io.ReadAll(zr)
	_ = zr.Close()
	if err != nil {
		return nil, err
	}
	return append(ptx, 0), nil
}

// NewCUDANVFP4Runner loads Eos's embedded Blackwell SM 12.0 NVFP4 Tensor Core PTX.
func NewCUDANVFP4Runner(device int) (*CUDANVFP4Runner, error) {
	lib, d, dev, info, err := openDriver(device)
	if err != nil {
		return nil, err
	}
	if info.SMMajor < 12 {
		_ = purego.Dlclose(lib)
		return nil, fmt.Errorf("%w: device %q is sm_%d%d; Blackwell NVFP4 requires sm_120+", ErrCUDAUnavailable, info.DeviceName, info.SMMajor, info.SMMinor)
	}
	ptx, err := decompressPTX(cuda.NVFP4SM120PTX())
	if err != nil {
		_ = purego.Dlclose(lib)
		return nil, err
	}

	r := &CUDANVFP4Runner{d: d, lib: lib, dev: dev, info: info}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	if e := cudaErr("cuDevicePrimaryCtxRetain", r.d.retain(&r.ctx, r.dev)); e != nil {
		_ = purego.Dlclose(lib)
		return nil, fmt.Errorf("%w: %v", ErrCUDAUnavailable, e)
	}
	if e := cudaErr("cuCtxPushCurrent", r.d.push(r.ctx)); e != nil {
		_ = r.d.release(r.dev)
		_ = purego.Dlclose(lib)
		return nil, fmt.Errorf("%w: %v", ErrCUDAUnavailable, e)
	}
	defer func() { var p uintptr; _ = r.d.pop(&p) }()

	var freeB, totalB uintptr
	if r.d.memInfo(&freeB, &totalB) == 0 {
		r.info.FreeVRAMBytes = uint64(freeB)
		r.info.TotalVRAMBytes = uint64(totalB)
	}

	if e := cudaErr("cuModuleLoadData", r.d.load(&r.module, unsafe.Pointer(&ptx[0]))); e != nil {
		_ = r.d.release(r.dev)
		_ = purego.Dlclose(lib)
		return nil, e
	}
	runtime.KeepAlive(ptx)

	for _, spec := range []struct {
		name string
		dst  *uintptr
	}{
		{"eos_nvfp4_quantize_input", &r.kQuant},
		{"eos_nvfp4_gemm_b8", &r.kGEMM},
		{"eos_nvfp4_qkv_b8", &r.kQKV},
		{"eos_nvfp4_gate_up_swiglu_b8", &r.kGateUp},
		{"eos_nvfp4_down_add_b8", &r.kDown},
	} {
		cname := append([]byte(spec.name), 0)
		e := cudaErr("cuModuleGetFunction("+spec.name+")", r.d.fn(spec.dst, r.module, &cname[0]))
		runtime.KeepAlive(cname)
		if e != nil {
			_ = r.d.unload(r.module)
			_ = r.d.release(r.dev)
			_ = purego.Dlclose(lib)
			return nil, e
		}
	}
	return r, nil
}

func (r *CUDANVFP4Runner) Info() CUDAHardwareInfo {
	if r == nil {
		return CUDAHardwareInfo{}
	}
	return r.info
}

func (r *CUDANVFP4Runner) launch(k uintptr, gx, gy, threads uint32, params ...unsafe.Pointer) error {
	err := cudaErr("cuLaunchKernel", r.d.launch(k, gx, gy, 1, threads, 1, 1, 0, 0, &params[0], 0))
	runtime.KeepAlive(params)
	return err
}

func (r *CUDANVFP4Runner) MatMul(wCodes, wScales []byte, wGlobalScale float32, x []float32, rows, cols, tokens int) ([]float32, error) {
	if r == nil {
		return nil, ErrCUDAUnavailable
	}
	if rows <= 0 || cols <= 0 || tokens <= 0 || cols%16 != 0 {
		return nil, fmt.Errorf("invalid MatMul dimensions rows=%d cols=%d tokens=%d", rows, cols, tokens)
	}
	if len(wCodes) != rows*(cols/2) || len(wScales) != rows*(cols/16) || len(x) != tokens*cols {
		return nil, fmt.Errorf("invalid MatMul buffer lengths")
	}

	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed {
		return nil, fmt.Errorf("CUDA NVFP4 runner is closed")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := cudaErr("cuCtxPushCurrent", r.d.push(r.ctx)); err != nil {
		return nil, err
	}
	defer func() { var p uintptr; _ = r.d.pop(&p) }()

	var dWC, dWS, dX, dXC, dXS, dXG, dOut uint64
	defer func() {
		for _, ptr := range []uint64{dWC, dWS, dX, dXC, dXS, dXG, dOut} {
			if ptr != 0 {
				_ = r.d.free(ptr)
			}
		}
	}()
	alloc := func(p *uint64, n uintptr) error { return cudaErr("cuMemAlloc_v2", r.d.alloc(p, n)) }
	if err := alloc(&dWC, uintptr(len(wCodes))); err != nil {
		return nil, err
	}
	if err := alloc(&dWS, uintptr(len(wScales))); err != nil {
		return nil, err
	}
	if err := alloc(&dX, uintptr(len(x)*4)); err != nil {
		return nil, err
	}
	if err := alloc(&dXC, uintptr(tokens*(cols/2))); err != nil {
		return nil, err
	}
	if err := alloc(&dXS, uintptr(tokens*(cols/16))); err != nil {
		return nil, err
	}
	if err := alloc(&dXG, uintptr(tokens*4)); err != nil {
		return nil, err
	}
	if err := alloc(&dOut, uintptr(tokens*rows*4)); err != nil {
		return nil, err
	}

	if err := cudaErr("upload wCodes", r.d.htoD(dWC, unsafe.Pointer(&wCodes[0]), uintptr(len(wCodes)))); err != nil {
		return nil, err
	}
	if err := cudaErr("upload wScales", r.d.htoD(dWS, unsafe.Pointer(&wScales[0]), uintptr(len(wScales)))); err != nil {
		return nil, err
	}
	if err := cudaErr("upload x", r.d.htoD(dX, unsafe.Pointer(&x[0]), uintptr(len(x)*4))); err != nil {
		return nil, err
	}

	cols32, rows32, tok32 := int32(cols), int32(rows), int32(tokens)
	wg := wGlobalScale
	if err := r.launch(r.kQuant, 1, uint32(tokens), 256,
		unsafe.Pointer(&dX), unsafe.Pointer(&dXC), unsafe.Pointer(&dXS), unsafe.Pointer(&dXG), unsafe.Pointer(&cols32)); err != nil {
		return nil, err
	}
	if err := r.launch(r.kGEMM, uint32((rows+15)/16), uint32((tokens+7)/8), 128,
		unsafe.Pointer(&dWC), unsafe.Pointer(&dWS), unsafe.Pointer(&wg),
		unsafe.Pointer(&dXC), unsafe.Pointer(&dXS), unsafe.Pointer(&dXG),
		unsafe.Pointer(&dOut), unsafe.Pointer(&rows32), unsafe.Pointer(&cols32), unsafe.Pointer(&tok32)); err != nil {
		return nil, err
	}
	if err := cudaErr("cuCtxSynchronize", r.d.sync()); err != nil {
		return nil, err
	}
	runtime.KeepAlive(wCodes)
	runtime.KeepAlive(wScales)
	runtime.KeepAlive(x)
	runtime.KeepAlive(cols32)
	runtime.KeepAlive(rows32)
	runtime.KeepAlive(tok32)
	runtime.KeepAlive(wg)

	out := make([]float32, tokens*rows)
	if err := cudaErr("download out", r.d.dtoH(unsafe.Pointer(&out[0]), dOut, uintptr(len(out)*4))); err != nil {
		return nil, err
	}
	return out, nil
}

// BenchmarkGlimmerLayer allocates one full Muse Glimmer 1.5 NVFP4 layer (Q/K/V/Gate/O + SwiGLU MLP)
// on GPU, runs SM120 P-state clock-ramp warmup (>=120 ms) + 168 MiB cold-L2 flush before every
// timed launch, and reports honest cold-L2 throughput and latency percentiles.
func (r *CUDANVFP4Runner) BenchmarkGlimmerLayer(hidden, inter, tokens, iters int) (LayerBenchResult, error) {
	return r.BenchmarkGlimmerLayerWithOptions(hidden, inter, tokens, iters, BenchOptions{
		WarmupMS:  120,
		ColdL2MiB: 168,
	})
}

func (r *CUDANVFP4Runner) BenchmarkGlimmerLayerWithOptions(hidden, inter, tokens, iters int, opts BenchOptions) (LayerBenchResult, error) {
	if r == nil {
		return LayerBenchResult{}, ErrCUDAUnavailable
	}
	if hidden <= 0 || inter <= 0 || tokens <= 0 || iters <= 0 || hidden%16 != 0 || inter%16 != 0 {
		return LayerBenchResult{}, fmt.Errorf("invalid benchmark dimensions hidden=%d inter=%d tokens=%d iters=%d", hidden, inter, tokens, iters)
	}
	flags := FusionFlagsFromEnv()
	if opts.WarmupMS < 0 {
		opts.WarmupMS = 0
	}
	if opts.ColdL2MiB < 0 {
		opts.ColdL2MiB = 0
	}
	// Muse Glimmer uses 32 Q heads / 2 KV heads (qDim=hidden proxy, kvDim=hidden/16 rounded up to 16).
	qRows := hidden
	kvRows := ((hidden / 16) + 15) / 16 * 16
	if kvRows < 16 {
		kvRows = 16
	}

	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed {
		return LayerBenchResult{}, fmt.Errorf("CUDA NVFP4 runner is closed")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := cudaErr("cuCtxPushCurrent", r.d.push(r.ctx)); err != nil {
		return LayerBenchResult{}, err
	}
	defer func() { var p uintptr; _ = r.d.pop(&p) }()

	rng := rand.New(rand.NewSource(15))
	fillRand := func(n int) []byte {
		b := make([]byte, n)
		for i := range b {
			b[i] = byte(rng.Intn(0x7e))
		}
		return b
	}

	var allocs []uint64
	defer func() {
		for _, p := range allocs {
			if p != 0 {
				_ = r.d.free(p)
			}
		}
	}()
	alloc := func(n int) (uint64, error) {
		var p uint64
		if err := cudaErr("cuMemAlloc_v2", r.d.alloc(&p, uintptr(n))); err != nil {
			return 0, err
		}
		allocs = append(allocs, p)
		return p, nil
	}
	uploadNVFP4 := func(rows, cols int) (uint64, uint64, int, error) {
		cBytes := rows * (cols / 2)
		sBytes := rows * (cols / 16)
		dC, err := alloc(cBytes)
		if err != nil {
			return 0, 0, 0, err
		}
		dS, err := alloc(sBytes)
		if err != nil {
			return 0, 0, 0, err
		}
		hc := fillRand(cBytes)
		hs := fillRand(sBytes)
		if err := cudaErr("upload codes", r.d.htoD(dC, unsafe.Pointer(&hc[0]), uintptr(cBytes))); err != nil {
			return 0, 0, 0, err
		}
		if err := cudaErr("upload scales", r.d.htoD(dS, unsafe.Pointer(&hs[0]), uintptr(sBytes))); err != nil {
			return 0, 0, 0, err
		}
		return dC, dS, cBytes + sBytes, nil
	}

	dQC, dQS, wbQ, err := uploadNVFP4(qRows, hidden)
	if err != nil {
		return LayerBenchResult{}, err
	}
	dKC, dKS, wbK, err := uploadNVFP4(kvRows, hidden)
	if err != nil {
		return LayerBenchResult{}, err
	}
	dVC, dVS, wbV, err := uploadNVFP4(kvRows, hidden)
	if err != nil {
		return LayerBenchResult{}, err
	}
	dGC, dGS, wbG, err := uploadNVFP4(qRows, hidden)
	if err != nil {
		return LayerBenchResult{}, err
	}
	dOC, dOS, wbO, err := uploadNVFP4(hidden, qRows)
	if err != nil {
		return LayerBenchResult{}, err
	}
	dMGC, dMGS, wbMG, err := uploadNVFP4(inter, hidden)
	if err != nil {
		return LayerBenchResult{}, err
	}
	dMUC, dMUS, wbMU, err := uploadNVFP4(inter, hidden)
	if err != nil {
		return LayerBenchResult{}, err
	}
	dMDC, dMDS, wbMD, err := uploadNVFP4(hidden, inter)
	if err != nil {
		return LayerBenchResult{}, err
	}
	totalWeightBytes := wbQ + wbK + wbV + wbG + wbO + wbMG + wbMU + wbMD

	dIn, err := alloc(tokens * hidden * 4)
	if err != nil {
		return LayerBenchResult{}, err
	}
	xHost := make([]float32, tokens*hidden)
	for i := range xHost {
		xHost[i] = float32(rng.NormFloat64() * 0.5)
	}
	if err := cudaErr("upload xHost", r.d.htoD(dIn, unsafe.Pointer(&xHost[0]), uintptr(len(xHost)*4))); err != nil {
		return LayerBenchResult{}, err
	}
	dXC, err := alloc(tokens * (hidden / 2))
	if err != nil {
		return LayerBenchResult{}, err
	}
	dXS, err := alloc(tokens * (hidden / 16))
	if err != nil {
		return LayerBenchResult{}, err
	}
	dXG, err := alloc(tokens * 4)
	if err != nil {
		return LayerBenchResult{}, err
	}
	dAct, err := alloc(tokens * inter * 4)
	if err != nil {
		return LayerBenchResult{}, err
	}
	dActC, err := alloc(tokens * (inter / 2))
	if err != nil {
		return LayerBenchResult{}, err
	}
	dActS, err := alloc(tokens * (inter / 16))
	if err != nil {
		return LayerBenchResult{}, err
	}
	dActG, err := alloc(tokens * 4)
	if err != nil {
		return LayerBenchResult{}, err
	}
	dQOut, err := alloc(tokens * qRows * 4)
	if err != nil {
		return LayerBenchResult{}, err
	}
	dKOut, err := alloc(tokens * kvRows * 4)
	if err != nil {
		return LayerBenchResult{}, err
	}
	dVOut, err := alloc(tokens * kvRows * 4)
	if err != nil {
		return LayerBenchResult{}, err
	}
	dGOut, err := alloc(tokens * qRows * 4)
	if err != nil {
		return LayerBenchResult{}, err
	}
	dOOut, err := alloc(tokens * hidden * 4)
	if err != nil {
		return LayerBenchResult{}, err
	}
	dCoeff, err := alloc(tokens * 4)
	if err != nil {
		return LayerBenchResult{}, err
	}
	coeffHost := make([]float32, tokens)
	for i := range coeffHost {
		coeffHost[i] = 1.0
	}
	if err := cudaErr("upload coeff", r.d.htoD(dCoeff, unsafe.Pointer(&coeffHost[0]), uintptr(len(coeffHost)*4))); err != nil {
		return LayerBenchResult{}, err
	}

	h32, q32, kv32, i32, t32, one32 := int32(hidden), int32(qRows), int32(kvRows), int32(inter), int32(tokens), int32(1)
	gs := float32(0.01)
	gy := uint32((tokens + 7) / 8)

	var b64 *waveYB64Ops
	var wz *waveZOps
	var dQST, dKST, dVST, dGST, dOST, dMGST, dMUST, dMDST uint64
	if tokens >= 16 && flags.AllPromoted {
		if bo, berr := compileWaveYB64Ops(r.d, r.info.SMMajor, r.info.SMMinor); berr == nil {
			b64 = bo
			defer b64.close(r.d)
		}
		if hidden%128 == 0 && inter%128 == 0 && qRows%128 == 0 {
			if zo, zerr := compileWaveZOps(r.d, r.info.SMMajor, r.info.SMMinor); zerr == nil {
				wz = zo
				defer wz.close(r.d)
				upT := func(rows, cols int, srcDev uint64) uint64 {
					raw := make([]byte, rows*(cols/16))
					_ = r.d.dtoH(unsafe.Pointer(&raw[0]), srcDev, uintptr(len(raw)))
					tr := TransposeNVFP4Scales(raw, rows, cols)
					p, perr := alloc(len(tr))
					if perr != nil {
						return 0
					}
					_ = r.d.htoD(p, unsafe.Pointer(&tr[0]), uintptr(len(tr)))
					return p
				}
				dQST = upT(qRows, hidden, dQS)
				dKST = upT(kvRows, hidden, dKS)
				dVST = upT(kvRows, hidden, dVS)
				dGST = upT(qRows, hidden, dGS)
				dOST = upT(hidden, qRows, dOS)
				dMGST = upT(inter, hidden, dMGS)
				dMUST = upT(inter, hidden, dMUS)
				dMDST = upT(hidden, inter, dMDS)
			}
		}
	}

	runOnce := func() error {
		// Quantize hidden -> Q/K/V fused + Gate + O (or BK=128 transposed / BK=64 weight-reusing MMA when tokens >= 16!).
		if err := r.launch(r.kQuant, 1, uint32(tokens), 256,
			unsafe.Pointer(&dIn), unsafe.Pointer(&dXC), unsafe.Pointer(&dXS), unsafe.Pointer(&dXG), unsafe.Pointer(&h32)); err != nil {
			return err
		}
		if wz != nil && dQST != 0 && dMGST != 0 && dMUST != 0 && dMDST != 0 {
			gy64 := uint32((tokens + 63) / 64)
			qBlocks64 := uint32((qRows + 63) / 64)
			kvBlocks64 := uint32((kvRows + 63) / 64)
			hBlocks64 := uint32((hidden + 63) / 64)
			iBlocks32 := uint32((inter + 31) / 32)
			for _, pr := range []struct {
				wc, ws, dst uint64
				rows, cols  int32
				gx          uint32
			}{
				{dQC, dQST, dQOut, q32, h32, qBlocks64},
				{dKC, dKST, dKOut, kv32, h32, kvBlocks64},
				{dVC, dVST, dVOut, kv32, h32, kvBlocks64},
				{dGC, dGST, dGOut, q32, h32, qBlocks64},
				{dOC, dOST, dOOut, h32, q32, hBlocks64},
			} {
				rr, cc := pr.rows, pr.cols
				if err := r.launch(wz.kGEMMB64BK128, pr.gx, gy64, 256,
					unsafe.Pointer(&pr.wc), unsafe.Pointer(&pr.ws), unsafe.Pointer(&gs),
					unsafe.Pointer(&dXC), unsafe.Pointer(&dXS), unsafe.Pointer(&dXG),
					unsafe.Pointer(&pr.dst), unsafe.Pointer(&rr), unsafe.Pointer(&cc), unsafe.Pointer(&t32)); err != nil {
					return err
				}
			}
			if err := r.launch(wz.kGateUpB64BK128, iBlocks32, gy64, 256,
				unsafe.Pointer(&dMGC), unsafe.Pointer(&dMGST), unsafe.Pointer(&gs),
				unsafe.Pointer(&dMUC), unsafe.Pointer(&dMUST), unsafe.Pointer(&gs),
				unsafe.Pointer(&dXC), unsafe.Pointer(&dXS), unsafe.Pointer(&dXG),
				unsafe.Pointer(&dAct), unsafe.Pointer(&i32), unsafe.Pointer(&h32), unsafe.Pointer(&t32)); err != nil {
				return err
			}
			if err := r.launch(r.kQuant, 1, uint32(tokens), 256,
				unsafe.Pointer(&dAct), unsafe.Pointer(&dActC), unsafe.Pointer(&dActS), unsafe.Pointer(&dActG), unsafe.Pointer(&i32)); err != nil {
				return err
			}
			return r.launch(wz.kDownB64BK128, hBlocks64, gy64, 256,
				unsafe.Pointer(&dMDC), unsafe.Pointer(&dMDST), unsafe.Pointer(&gs),
				unsafe.Pointer(&dActC), unsafe.Pointer(&dActS), unsafe.Pointer(&dActG),
				unsafe.Pointer(&dCoeff), unsafe.Pointer(&dOOut),
				unsafe.Pointer(&h32), unsafe.Pointer(&i32), unsafe.Pointer(&t32), unsafe.Pointer(&one32))
		}
		if b64 != nil {
			gy64 := uint32((tokens + 63) / 64)
			qBlocks64 := uint32((qRows + 63) / 64)
			kvBlocks64 := uint32((kvRows + 63) / 64)
			hBlocks64 := uint32((hidden + 63) / 64)
			iBlocks32 := uint32((inter + 31) / 32)
			for _, pr := range []struct {
				wc, ws, dst uint64
				rows, cols  int32
				gx          uint32
			}{
				{dQC, dQS, dQOut, q32, h32, qBlocks64},
				{dKC, dKS, dKOut, kv32, h32, kvBlocks64},
				{dVC, dVS, dVOut, kv32, h32, kvBlocks64},
				{dGC, dGS, dGOut, q32, h32, qBlocks64},
				{dOC, dOS, dOOut, h32, q32, hBlocks64},
			} {
				rr, cc := pr.rows, pr.cols
				if err := r.launch(b64.kGEMMB64, pr.gx, gy64, 256,
					unsafe.Pointer(&pr.wc), unsafe.Pointer(&pr.ws), unsafe.Pointer(&gs),
					unsafe.Pointer(&dXC), unsafe.Pointer(&dXS), unsafe.Pointer(&dXG),
					unsafe.Pointer(&pr.dst), unsafe.Pointer(&rr), unsafe.Pointer(&cc), unsafe.Pointer(&t32)); err != nil {
					return err
				}
			}
			if err := r.launch(b64.kGateUpB64, iBlocks32, gy64, 256,
				unsafe.Pointer(&dMGC), unsafe.Pointer(&dMGS), unsafe.Pointer(&gs),
				unsafe.Pointer(&dMUC), unsafe.Pointer(&dMUS), unsafe.Pointer(&gs),
				unsafe.Pointer(&dXC), unsafe.Pointer(&dXS), unsafe.Pointer(&dXG),
				unsafe.Pointer(&dAct), unsafe.Pointer(&i32), unsafe.Pointer(&h32), unsafe.Pointer(&t32)); err != nil {
				return err
			}
			if err := r.launch(r.kQuant, 1, uint32(tokens), 256,
				unsafe.Pointer(&dAct), unsafe.Pointer(&dActC), unsafe.Pointer(&dActS), unsafe.Pointer(&dActG), unsafe.Pointer(&i32)); err != nil {
				return err
			}
			return r.launch(b64.kDownB64, hBlocks64, gy64, 256,
				unsafe.Pointer(&dMDC), unsafe.Pointer(&dMDS), unsafe.Pointer(&gs),
				unsafe.Pointer(&dActC), unsafe.Pointer(&dActS), unsafe.Pointer(&dActG),
				unsafe.Pointer(&dCoeff), unsafe.Pointer(&dOOut),
				unsafe.Pointer(&h32), unsafe.Pointer(&i32), unsafe.Pointer(&t32), unsafe.Pointer(&one32))
		}
		qkvBlocks := uint32((qRows+15)/16 + 2*((kvRows+15)/16))
		if err := r.launch(r.kQKV, qkvBlocks, gy, 128,
			unsafe.Pointer(&dQC), unsafe.Pointer(&dQS), unsafe.Pointer(&gs),
			unsafe.Pointer(&dKC), unsafe.Pointer(&dKS), unsafe.Pointer(&gs),
			unsafe.Pointer(&dVC), unsafe.Pointer(&dVS), unsafe.Pointer(&gs),
			unsafe.Pointer(&dXC), unsafe.Pointer(&dXS), unsafe.Pointer(&dXG),
			unsafe.Pointer(&dQOut), unsafe.Pointer(&dKOut), unsafe.Pointer(&dVOut),
			unsafe.Pointer(&q32), unsafe.Pointer(&kv32), unsafe.Pointer(&h32), unsafe.Pointer(&t32)); err != nil {
			return err
		}
		if err := r.launch(r.kGEMM, uint32((qRows+15)/16), gy, 128,
			unsafe.Pointer(&dGC), unsafe.Pointer(&dGS), unsafe.Pointer(&gs),
			unsafe.Pointer(&dXC), unsafe.Pointer(&dXS), unsafe.Pointer(&dXG),
			unsafe.Pointer(&dGOut), unsafe.Pointer(&q32), unsafe.Pointer(&h32), unsafe.Pointer(&t32)); err != nil {
			return err
		}
		if err := r.launch(r.kGEMM, uint32((hidden+15)/16), gy, 128,
			unsafe.Pointer(&dOC), unsafe.Pointer(&dOS), unsafe.Pointer(&gs),
			unsafe.Pointer(&dXC), unsafe.Pointer(&dXS), unsafe.Pointer(&dXG),
			unsafe.Pointer(&dOOut), unsafe.Pointer(&h32), unsafe.Pointer(&q32), unsafe.Pointer(&t32)); err != nil {
			return err
		}
		// Fused Gate+Up SwiGLU -> quantize -> Down.
		if err := r.launch(r.kGateUp, uint32((inter+15)/16), gy, 128,
			unsafe.Pointer(&dMGC), unsafe.Pointer(&dMGS), unsafe.Pointer(&gs),
			unsafe.Pointer(&dMUC), unsafe.Pointer(&dMUS), unsafe.Pointer(&gs),
			unsafe.Pointer(&dXC), unsafe.Pointer(&dXS), unsafe.Pointer(&dXG),
			unsafe.Pointer(&dAct), unsafe.Pointer(&i32), unsafe.Pointer(&h32), unsafe.Pointer(&t32)); err != nil {
			return err
		}
		if err := r.launch(r.kQuant, 1, uint32(tokens), 256,
			unsafe.Pointer(&dAct), unsafe.Pointer(&dActC), unsafe.Pointer(&dActS), unsafe.Pointer(&dActG), unsafe.Pointer(&i32)); err != nil {
			return err
		}
		return r.launch(r.kDown, uint32((hidden+15)/16), gy, 128,
			unsafe.Pointer(&dMDC), unsafe.Pointer(&dMDS), unsafe.Pointer(&gs),
			unsafe.Pointer(&dActC), unsafe.Pointer(&dActS), unsafe.Pointer(&dActG),
			unsafe.Pointer(&dCoeff), unsafe.Pointer(&dOOut),
			unsafe.Pointer(&h32), unsafe.Pointer(&i32), unsafe.Pointer(&t32), unsafe.Pointer(&one32))
	}

	// Optional cold-L2 flush buffer (168 MiB default on SM120 so microbenches never lie with L2 hits).
	var dFlush uint64
	flushBytes := 0
	if opts.ColdL2MiB > 0 && r.d.hasMemset {
		flushBytes = opts.ColdL2MiB << 20
		if fb, ferr := alloc(flushBytes); ferr == nil {
			dFlush = fb
		} else {
			flushBytes = 0
		}
	}

	// SM120 P-state boost clock-ramp warmup (>= 120 ms by default).
	if err := runOnce(); err != nil {
		return LayerBenchResult{}, err
	}
	if err := cudaErr("cuCtxSynchronize(warmup0)", r.d.sync()); err != nil {
		return LayerBenchResult{}, err
	}
	warmupTarget := time.Duration(opts.WarmupMS) * time.Millisecond
	warmStart := time.Now()
	for w := 0; w < 2 || time.Since(warmStart) < warmupTarget; w++ {
		if err := runOnce(); err != nil {
			return LayerBenchResult{}, err
		}
		if w%2 == 1 {
			if err := cudaErr("cuCtxSynchronize(warmup)", r.d.sync()); err != nil {
				return LayerBenchResult{}, err
			}
		}
	}
	if err := cudaErr("cuCtxSynchronize(warmup_end)", r.d.sync()); err != nil {
		return LayerBenchResult{}, err
	}

	// Per-iteration cold-L2 flush + honest per-launch wall timing.
	samples := make([]float64, iters)
	totalMS := 0.0
	for i := 0; i < iters; i++ {
		if dFlush != 0 && flushBytes > 0 {
			if err := cudaErr("cuMemsetD32_v2(flush)", r.d.memsetD32(dFlush, uint32(i+1), uintptr(flushBytes/4))); err != nil {
				return LayerBenchResult{}, err
			}
			if err := cudaErr("cuCtxSynchronize(flush)", r.d.sync()); err != nil {
				return LayerBenchResult{}, err
			}
		}
		t0 := time.Now()
		if err := runOnce(); err != nil {
			return LayerBenchResult{}, err
		}
		if err := cudaErr("cuCtxSynchronize(iter)", r.d.sync()); err != nil {
			return LayerBenchResult{}, err
		}
		ms := float64(time.Since(t0)) / float64(time.Millisecond)
		samples[i] = ms
		totalMS += ms
	}
	sorted := append([]float64(nil), samples...)
	sort.Float64s(sorted)
	p50 := sorted[len(sorted)/2]
	p95Idx := int(float64(len(sorted)-1) * 0.95)
	p95 := sorted[p95Idx]
	minMS := sorted[0]
	maxMS := sorted[len(sorted)-1]
	elapsedMS := totalMS
	msPerLayer := p50
	tokPerSec := float64(tokens) * 1000.0 / (msPerLayer * 52.0)
	gbPerSec := float64(totalWeightBytes) / (msPerLayer * 1e6)

	runtime.KeepAlive(h32)
	runtime.KeepAlive(q32)
	runtime.KeepAlive(kv32)
	runtime.KeepAlive(i32)
	runtime.KeepAlive(t32)
	runtime.KeepAlive(one32)
	runtime.KeepAlive(gs)

	return LayerBenchResult{
		DeviceName:              r.info.DeviceName,
		SMMajor:                 r.info.SMMajor,
		SMMinor:                 r.info.SMMinor,
		Hidden:                  hidden,
		Inter:                   inter,
		Tokens:                  tokens,
		Iters:                   iters,
		WarmupMS:                opts.WarmupMS,
		ColdL2MiB:               flushBytes >> 20,
		FusedPromoted:           flags.AllPromoted,
		LayerWeightMiB:          float64(totalWeightBytes) / (1024 * 1024),
		ElapsedMS:               elapsedMS,
		MSPerLayer:              msPerLayer,
		P50MS:                   p50,
		P95MS:                   p95,
		MinMS:                   minMS,
		MaxMS:                   maxMS,
		Projected52LayerTokPerS: tokPerSec,
		EffectiveGBPerSec:       gbPerSec,
	}, nil
}

func (r *CUDANVFP4Runner) Close() error {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed {
		return nil
	}
	r.closed = true
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := cudaErr("cuCtxPushCurrent", r.d.push(r.ctx)); err != nil {
		return err
	}
	var out error
	if r.module != 0 {
		out = cudaErr("cuModuleUnload", r.d.unload(r.module))
	}
	var p uintptr
	if e := cudaErr("cuCtxPopCurrent", r.d.pop(&p)); out == nil {
		out = e
	}
	if e := cudaErr("cuDevicePrimaryCtxRelease_v2", r.d.release(r.dev)); out == nil {
		out = e
	}
	if e := purego.Dlclose(r.lib); out == nil {
		out = e
	}
	return out
}
