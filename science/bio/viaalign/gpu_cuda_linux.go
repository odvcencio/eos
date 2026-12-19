//go:build linux && (amd64 || arm64)

package viaalign

import (
	"fmt"
	"runtime"
	"strconv"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

type cudaDriver struct {
	init     func(uint32) int32
	device   func(*int32, int32) int32
	attr     func(*int32, int32, int32) int32
	name     func(*byte, int32, int32) int32
	retain   func(*uintptr, int32) int32
	release  func(int32) int32
	push     func(uintptr) int32
	pop      func(*uintptr) int32
	alloc    func(*uint64, uintptr) int32
	free     func(uint64) int32
	htoD     func(uint64, unsafe.Pointer, uintptr) int32
	dtoH     func(unsafe.Pointer, uint64, uintptr) int32
	load     func(*uintptr, unsafe.Pointer) int32
	function func(*uintptr, uintptr, *byte) int32
	unload   func(uintptr) int32
	launch   func(uintptr, uint32, uint32, uint32, uint32, uint32, uint32, uint32, uintptr, *unsafe.Pointer, uintptr) int32
	sync     func() int32
}
type nvrtcAPI struct {
	create  func(*uintptr, *byte, *byte, int32, **byte, **byte) int32
	compile func(uintptr, int32, **byte) int32
	ptxSize func(uintptr, *uintptr) int32
	ptx     func(uintptr, *byte) int32
	logSize func(uintptr, *uintptr) int32
	log     func(uintptr, *byte) int32
	destroy func(*uintptr) int32
}
type CUDABatchScorer struct {
	mu                                                 sync.Mutex
	driver                                             cudaDriver
	nvrtc                                              nvrtcAPI
	cudaLib, nvrtcLib, ctx, module, kernel, kernelFast uintptr
	device                                             int32
	name                                               string
	closed                                             bool
}

func cudaError(op string, code int32) error {
	if code != 0 {
		return fmt.Errorf("CUDA %s returned error %d", op, code)
	}
	return nil
}
func bindCUDA(lib uintptr, name string, fn any) error {
	p, e := purego.Dlsym(lib, name)
	if e != nil {
		return e
	}
	purego.RegisterFunc(fn, p)
	return nil
}
func NewCUDABatchScorer(device int) (*CUDABatchScorer, error) {
	if device < 0 {
		return nil, fmt.Errorf("invalid CUDA device %d", device)
	}
	c := &CUDABatchScorer{}
	fail := func(err error) (*CUDABatchScorer, error) {
		if c.module != 0 {
			_ = c.driver.unload(c.module)
		}
		if c.ctx != 0 {
			_ = c.driver.release(c.device)
		}
		if c.nvrtcLib != 0 {
			_ = purego.Dlclose(c.nvrtcLib)
		}
		if c.cudaLib != 0 {
			_ = purego.Dlclose(c.cudaLib)
		}
		return nil, fmt.Errorf("%w: %v", ErrCUDAUnavailable, err)
	}
	var err error
	for _, n := range []string{"libcuda.so.1", "libcuda.so"} {
		c.cudaLib, err = purego.Dlopen(n, purego.RTLD_NOW|purego.RTLD_LOCAL)
		if err == nil {
			break
		}
	}
	if c.cudaLib == 0 {
		return fail(err)
	}
	d := []struct {
		n string
		f any
	}{{"cuInit", &c.driver.init}, {"cuDeviceGet", &c.driver.device}, {"cuDeviceGetAttribute", &c.driver.attr}, {"cuDeviceGetName", &c.driver.name}, {"cuDevicePrimaryCtxRetain", &c.driver.retain}, {"cuDevicePrimaryCtxRelease_v2", &c.driver.release}, {"cuCtxPushCurrent_v2", &c.driver.push}, {"cuCtxPopCurrent_v2", &c.driver.pop}, {"cuMemAlloc_v2", &c.driver.alloc}, {"cuMemFree_v2", &c.driver.free}, {"cuMemcpyHtoD_v2", &c.driver.htoD}, {"cuMemcpyDtoH_v2", &c.driver.dtoH}, {"cuModuleLoadData", &c.driver.load}, {"cuModuleGetFunction", &c.driver.function}, {"cuModuleUnload", &c.driver.unload}, {"cuLaunchKernel", &c.driver.launch}, {"cuCtxSynchronize", &c.driver.sync}}
	for _, s := range d {
		if err = bindCUDA(c.cudaLib, s.n, s.f); err != nil {
			return fail(err)
		}
	}
	if err = cudaError("cuInit", c.driver.init(0)); err != nil {
		return fail(err)
	}
	if err = cudaError("cuDeviceGet", c.driver.device(&c.device, int32(device))); err != nil {
		return fail(err)
	}
	var nm [256]byte
	if err = cudaError("cuDeviceGetName", c.driver.name(&nm[0], 256, c.device)); err != nil {
		return fail(err)
	}
	for i, b := range nm {
		if b == 0 {
			c.name = string(nm[:i])
			break
		}
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err = cudaError("cuDevicePrimaryCtxRetain", c.driver.retain(&c.ctx, c.device)); err == nil {
		err = cudaError("cuCtxPushCurrent", c.driver.push(c.ctx))
	}
	if err != nil {
		return fail(err)
	}
	defer func() { var p uintptr; _ = c.driver.pop(&p) }()
	for _, n := range []string{"libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12", "/usr/local/cuda/lib64/libnvrtc.so", "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so"} {
		c.nvrtcLib, err = purego.Dlopen(n, purego.RTLD_NOW|purego.RTLD_LOCAL)
		if err == nil {
			break
		}
	}
	if c.nvrtcLib == 0 {
		return fail(err)
	}
	nv := []struct {
		n string
		f any
	}{{"nvrtcCreateProgram", &c.nvrtc.create}, {"nvrtcCompileProgram", &c.nvrtc.compile}, {"nvrtcGetPTXSize", &c.nvrtc.ptxSize}, {"nvrtcGetPTX", &c.nvrtc.ptx}, {"nvrtcGetProgramLogSize", &c.nvrtc.logSize}, {"nvrtcGetProgramLog", &c.nvrtc.log}, {"nvrtcDestroyProgram", &c.nvrtc.destroy}}
	for _, s := range nv {
		if err = bindCUDA(c.nvrtcLib, s.n, s.f); err != nil {
			return fail(err)
		}
	}
	src := append([]byte(CUDABatchDALIKernelSource), 0)
	name := []byte("viaalign.cu\x00")
	var prog uintptr
	if c.nvrtc.create(&prog, &src[0], &name[0], 0, nil, nil) != 0 {
		return fail(fmt.Errorf("nvrtcCreateProgram failed"))
	}
	var maj, min int32
	_ = c.driver.attr(&maj, 75, c.device)
	_ = c.driver.attr(&min, 76, c.device)
	arch := []byte("--gpu-architecture=compute_" + strconv.Itoa(int(maj)) + strconv.Itoa(int(min)) + "\x00")
	opts := []*byte{&arch[0]}
	cr := c.nvrtc.compile(prog, 1, &opts[0])
	runtime.KeepAlive(src)
	runtime.KeepAlive(name)
	runtime.KeepAlive(arch)
	runtime.KeepAlive(opts)
	if cr != 0 {
		cr = c.nvrtc.compile(prog, 0, nil)
	}
	if cr != 0 {
		var sz uintptr
		_ = c.nvrtc.logSize(prog, &sz)
		log := make([]byte, sz)
		if sz > 0 {
			_ = c.nvrtc.log(prog, &log[0])
		}
		_ = c.nvrtc.destroy(&prog)
		return fail(fmt.Errorf("NVRTC compile: %s", string(log)))
	}
	var sz uintptr
	if c.nvrtc.ptxSize(prog, &sz) != 0 || sz == 0 {
		_ = c.nvrtc.destroy(&prog)
		return fail(fmt.Errorf("NVRTC PTX size failed"))
	}
	ptx := make([]byte, sz)
	if c.nvrtc.ptx(prog, &ptx[0]) != 0 {
		_ = c.nvrtc.destroy(&prog)
		return fail(fmt.Errorf("NVRTC PTX retrieval failed"))
	}
	_ = c.nvrtc.destroy(&prog)
	if err = cudaError("cuModuleLoadData", c.driver.load(&c.module, unsafe.Pointer(&ptx[0]))); err != nil {
		return fail(err)
	}
	kn := []byte("viaalign_batch_dali_score\x00")
	if err = cudaError("cuModuleGetFunction", c.driver.function(&c.kernel, c.module, &kn[0])); err != nil {
		return fail(err)
	}
	knFast := []byte("viaalign_batch_dali_score_fast\x00")
	if err = cudaError("cuModuleGetFunction", c.driver.function(&c.kernelFast, c.module, &knFast[0])); err != nil {
		return fail(err)
	}
	runtime.KeepAlive(kn)
	runtime.KeepAlive(ptx)
	return c, nil
}
func (c *CUDABatchScorer) DeviceName() string { return c.name }
func (c *CUDABatchScorer) ScorePacked(q, t []float32, batch, length int) (out []float32, err error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return nil, fmt.Errorf("CUDA scorer is closed")
	}
	if batch < 0 || length < 0 || len(q) != length*3 || len(t) != batch*length*3 {
		return nil, fmt.Errorf("viaalign: invalid packed batch dimensions")
	}
	out = make([]float32, batch)
	if batch == 0 {
		return out, nil
	}
	if length == 0 {
		return out, nil
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err = cudaError("cuCtxPushCurrent", c.driver.push(c.ctx)); err != nil {
		return nil, err
	}
	defer func() { var p uintptr; err = joinErrors(err, cudaError("cuCtxPopCurrent", c.driver.pop(&p))) }()
	qDists, err := PrecomputeQueryDists(q, length)
	if err != nil {
		return nil, err
	}
	var dq, dt, ds uint64
	defer func() {
		if dq != 0 {
			_ = c.driver.free(dq)
		}
		if dt != 0 {
			_ = c.driver.free(dt)
		}
		if ds != 0 {
			_ = c.driver.free(ds)
		}
	}()
	alloc := func(p *uint64, n uintptr) error { return cudaError("cuMemAlloc", c.driver.alloc(p, n)) }
	if err = alloc(&dq, uintptr(len(qDists)*4)); err != nil {
		return nil, err
	}
	if err = alloc(&dt, uintptr(len(t)*4)); err != nil {
		return nil, err
	}
	if err = alloc(&ds, uintptr(batch*4)); err != nil {
		return nil, err
	}
	if err = cudaError("upload query distances", c.driver.htoD(dq, unsafe.Pointer(&qDists[0]), uintptr(len(qDists)*4))); err != nil {
		return nil, err
	}
	if err = cudaError("upload targets", c.driver.htoD(dt, unsafe.Pointer(&t[0]), uintptr(len(t)*4))); err != nil {
		return nil, err
	}
	bi, li := int32(batch), int32(length)
	args := []unsafe.Pointer{unsafe.Pointer(&dq), unsafe.Pointer(&dt), unsafe.Pointer(&ds), unsafe.Pointer(&bi), unsafe.Pointer(&li)}
	if err = cudaError("cuLaunchKernel", c.driver.launch(c.kernelFast, uint32((batch+127)/128), 1, 1, 128, 1, 1, 0, 0, &args[0], 0)); err != nil {
		return nil, err
	}
	err = cudaError("cuCtxSynchronize", c.driver.sync())
	runtime.KeepAlive(q)
	runtime.KeepAlive(qDists)
	runtime.KeepAlive(t)
	runtime.KeepAlive(out)
	runtime.KeepAlive(args)
	runtime.KeepAlive(dq)
	runtime.KeepAlive(dt)
	runtime.KeepAlive(ds)
	runtime.KeepAlive(bi)
	runtime.KeepAlive(li)
	if err != nil {
		return nil, err
	}
	if err = cudaError("download scores", c.driver.dtoH(unsafe.Pointer(&out[0]), ds, uintptr(batch*4))); err != nil {
		return nil, err
	}
	return out, nil
}
func joinErrors(a, b error) error {
	if a != nil {
		return a
	}
	return b
}
func (c *CUDABatchScorer) ScoreChains(q *Chain, ts []*Chain, l int) ([]float64, error) {
	packed, e := PackChainCoords([]*Chain{q}, l)
	if e != nil {
		return nil, e
	}
	targets, e := PackChainCoords(ts, l)
	if e != nil {
		return nil, e
	}
	scores, e := c.ScorePacked(packed, targets, len(ts), l)
	if e != nil {
		return nil, e
	}
	out := make([]float64, len(scores))
	for i, v := range scores {
		out[i] = float64(v)
	}
	return out, nil
}
func (c *CUDABatchScorer) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return nil
	}
	c.closed = true
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if e := cudaError("cuCtxPushCurrent", c.driver.push(c.ctx)); e != nil {
		return e
	}
	var out error
	if c.module != 0 {
		out = cudaError("cuModuleUnload", c.driver.unload(c.module))
	}
	var p uintptr
	out = joinErrors(out, cudaError("cuCtxPopCurrent", c.driver.pop(&p)))
	out = joinErrors(out, cudaError("cuDevicePrimaryCtxRelease", c.driver.release(c.device)))
	out = joinErrors(out, purego.Dlclose(c.nvrtcLib))
	out = joinErrors(out, purego.Dlclose(c.cudaLib))
	return out
}
func CUDAAvailable() bool {
	c, e := NewCUDABatchScorer(0)
	if e != nil {
		return false
	}
	_ = c.Close()
	return true
}
func BatchDALIScoreCUDA(q *Chain, ts []*Chain, l int) ([]float64, error) {
	c, e := NewCUDABatchScorer(0)
	if e != nil {
		return nil, e
	}
	defer c.Close()
	return c.ScoreChains(q, ts, l)
}
