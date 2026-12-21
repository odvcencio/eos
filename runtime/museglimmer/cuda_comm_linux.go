//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

const cuErrPeerAccessAlreadyEnabled = 704

// Tiny PTX vector addition kernel (forward-compatible across sm_80 .. sm_120+ via driver JIT).
const cudaCommAddF32PTX = `.version 7.8
.target sm_80
.address_size 64

.visible .entry eos_comm_add_f32(
	.param .u64 dst,
	.param .u64 src,
	.param .u32 n
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<6>;
	.reg .f32 %f<4>;
	.reg .b64 %rd<7>;

	ld.param.u64 %rd1, [dst];
	ld.param.u64 %rd2, [src];
	ld.param.u32 %r1, [n];

	mov.u32 %r2, %ctaid.x;
	mov.u32 %r3, %ntid.x;
	mov.u32 %r4, %tid.x;
	mad.lo.u32 %r5, %r2, %r3, %r4;
	setp.ge.u32 %p1, %r5, %r1;
	@%p1 bra DONE;

	mul.wide.u32 %rd3, %r5, 4;
	add.u64 %rd4, %rd1, %rd3;
	add.u64 %rd5, %rd2, %rd3;
	ld.global.f32 %f1, [%rd4];
	ld.global.f32 %f2, [%rd5];
	add.f32 %f3, %f1, %f2;
	st.global.f32 [%rd4], %f3;
DONE:
	ret;
}
`

type cudaCommDriver struct {
	init         func(uint32) int32
	deviceCount  func(*int32) int32
	deviceGet    func(*int32, int32) int32
	primaryRet   func(*uintptr, int32) int32
	primaryRel   func(int32) int32
	ctxCreate    func(*uintptr, uint32, int32) int32
	ctxDestroy   func(uintptr) int32
	ctxPush      func(uintptr) int32
	ctxPop       func(*uintptr) int32
	ctxSync      func() int32
	canAccess    func(*int32, int32, int32) int32
	enablePeer   func(uintptr, uint32) int32
	memcpyPeerAs func(uint64, uintptr, uint64, uintptr, uintptr, uintptr) int32
	memAlloc     func(*uint64, uintptr) int32
	memFree      func(uint64) int32
	htoD         func(uint64, unsafe.Pointer, uintptr) int32
	dtoH         func(unsafe.Pointer, uint64, uintptr) int32
	dtoDAsync    func(uint64, uint64, uintptr, uintptr) int32
	streamCreate func(*uintptr, uint32) int32
	streamDest   func(uintptr) int32
	streamSync   func(uintptr) int32
	moduleLoad   func(*uintptr, unsafe.Pointer) int32
	moduleUnload func(uintptr) int32
	moduleGetFn  func(*uintptr, uintptr, *byte) int32
	launchKernel func(uintptr, uint32, uint32, uint32, uint32, uint32, uint32, uint32, uintptr, *unsafe.Pointer, uintptr) int32
}

// CUDAComm manages pure-Go multi-GPU CUDA peer-to-peer communication across TP/PP ranks.
// When numDevices == 1 and worldSize > 1, it transparently creates distinct CUDA contexts
// on device 0 to enable single-GPU multi-rank testing and parity verification.
type CUDAComm struct {
	mu          sync.Mutex
	lib         uintptr
	d           cudaCommDriver
	worldSize   int
	deviceCount int
	emulated    bool
	closed      bool

	devs    []int32
	ctxs    []uintptr
	primary []bool
	streams []uintptr
	mods    []uintptr
	addFns  []uintptr
	peerOK  [][]bool

	// Reusable staging buffers on rank 0 (and host fallback when peer copy unavailable).
	stagePtr   uint64
	stageBytes uintptr
	hostStage  [][]byte

	LastBytesTransferred uint64
	AllReduceCalls       uint64
}

// NewCUDAComm initializes a pure-Go CUDA communicator for worldSize ranks.
func NewCUDAComm(worldSize int) (*CUDAComm, error) {
	if worldSize < 1 {
		return nil, fmt.Errorf("NewCUDAComm: worldSize must be >= 1, got %d", worldSize)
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
		return nil, fmt.Errorf("%w: %v", ErrCUDAUnavailable, err)
	}

	var d cudaCommDriver
	syms := []struct {
		name string
		ptr  any
	}{
		{"cuInit", &d.init},
		{"cuDeviceGetCount", &d.deviceCount},
		{"cuDeviceGet", &d.deviceGet},
		{"cuDevicePrimaryCtxRetain", &d.primaryRet},
		{"cuDevicePrimaryCtxRelease_v2", &d.primaryRel},
		{"cuCtxCreate_v2", &d.ctxCreate},
		{"cuCtxDestroy_v2", &d.ctxDestroy},
		{"cuCtxPushCurrent_v2", &d.ctxPush},
		{"cuCtxPopCurrent_v2", &d.ctxPop},
		{"cuCtxSynchronize", &d.ctxSync},
		{"cuDeviceCanAccessPeer", &d.canAccess},
		{"cuCtxEnablePeerAccess", &d.enablePeer},
		{"cuMemcpyPeerAsync", &d.memcpyPeerAs},
		{"cuMemAlloc_v2", &d.memAlloc},
		{"cuMemFree_v2", &d.memFree},
		{"cuMemcpyHtoD_v2", &d.htoD},
		{"cuMemcpyDtoH_v2", &d.dtoH},
		{"cuStreamCreate", &d.streamCreate},
		{"cuStreamDestroy_v2", &d.streamDest},
		{"cuStreamSynchronize", &d.streamSync},
		{"cuModuleLoadData", &d.moduleLoad},
		{"cuModuleUnload", &d.moduleUnload},
		{"cuModuleGetFunction", &d.moduleGetFn},
		{"cuLaunchKernel", &d.launchKernel},
	}
	for _, s := range syms {
		addr, e := purego.Dlsym(lib, s.name)
		if e != nil {
			_ = purego.Dlclose(lib)
			return nil, fmt.Errorf("%w: missing symbol %s: %v", ErrCUDAUnavailable, s.name, e)
		}
		purego.RegisterFunc(s.ptr, addr)
	}
	if addr, e := purego.Dlsym(lib, "cuMemcpyDtoDAsync_v2"); e == nil {
		purego.RegisterFunc(&d.dtoDAsync, addr)
	}

	if e := cudaErr("cuInit", d.init(0)); e != nil {
		_ = purego.Dlclose(lib)
		return nil, fmt.Errorf("%w: %v", ErrCUDAUnavailable, e)
	}
	var devCount int32
	if e := cudaErr("cuDeviceGetCount", d.deviceCount(&devCount)); e != nil {
		_ = purego.Dlclose(lib)
		return nil, fmt.Errorf("%w: %v", ErrCUDAUnavailable, e)
	}
	if devCount <= 0 {
		_ = purego.Dlclose(lib)
		return nil, fmt.Errorf("%w: no CUDA devices found", ErrCUDAUnavailable)
	}

	emulated := int(devCount) < worldSize
	if emulated && devCount != 1 {
		_ = purego.Dlclose(lib)
		return nil, fmt.Errorf("NewCUDAComm: worldSize=%d exceeds deviceCount=%d (emulation supported only for 1 device)", worldSize, devCount)
	}

	c := &CUDAComm{
		lib:         lib,
		d:           d,
		worldSize:   worldSize,
		deviceCount: int(devCount),
		emulated:    emulated,
		devs:        make([]int32, worldSize),
		ctxs:        make([]uintptr, worldSize),
		primary:     make([]bool, worldSize),
		streams:     make([]uintptr, worldSize),
		mods:        make([]uintptr, worldSize),
		addFns:      make([]uintptr, worldSize),
		peerOK:      make([][]bool, worldSize),
		hostStage:   make([][]byte, worldSize),
	}
	for i := range c.peerOK {
		c.peerOK[i] = make([]bool, worldSize)
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	ptxBytes := append([]byte(cudaCommAddF32PTX), 0)
	fnName := append([]byte("eos_comm_add_f32"), 0)

	cleanup := func() {
		_ = c.Close()
	}

	for r := 0; r < worldSize; r++ {
		devIdx := int32(r)
		if emulated {
			devIdx = 0
		}
		var dev int32
		if e := cudaErr("cuDeviceGet", d.deviceGet(&dev, devIdx)); e != nil {
			cleanup()
			return nil, e
		}
		c.devs[r] = dev

		var ctx uintptr
		if emulated && worldSize > 1 {
			if e := cudaErr("cuCtxCreate_v2", d.ctxCreate(&ctx, 0, dev)); e != nil {
				cleanup()
				return nil, e
			}
			c.ctxs[r] = ctx
			c.primary[r] = false
			// cuCtxCreate pushes the new context onto the thread stack.
			var popped uintptr
			_ = d.ctxPop(&popped)
		} else {
			if e := cudaErr("cuDevicePrimaryCtxRetain", d.primaryRet(&ctx, dev)); e != nil {
				cleanup()
				return nil, e
			}
			c.ctxs[r] = ctx
			c.primary[r] = true
		}

		if e := cudaErr("cuCtxPushCurrent", d.ctxPush(ctx)); e != nil {
			cleanup()
			return nil, e
		}
		var st uintptr
		stErr := cudaErr("cuStreamCreate", d.streamCreate(&st, 0))
		var mod, fn uintptr
		var modErr, fnErr error
		if stErr == nil {
			c.streams[r] = st
			modErr = cudaErr("cuModuleLoadData(eos_comm)", d.moduleLoad(&mod, unsafe.Pointer(&ptxBytes[0])))
			if modErr == nil {
				c.mods[r] = mod
				fnErr = cudaErr("cuModuleGetFunction(eos_comm_add_f32)", d.moduleGetFn(&fn, mod, &fnName[0]))
				if fnErr == nil {
					c.addFns[r] = fn
				}
			}
		}
		var popped uintptr
		_ = d.ctxPop(&popped)
		if stErr != nil {
			cleanup()
			return nil, stErr
		}
		if modErr != nil {
			cleanup()
			return nil, modErr
		}
		if fnErr != nil {
			cleanup()
			return nil, fnErr
		}
	}
	runtime.KeepAlive(ptxBytes)
	runtime.KeepAlive(fnName)

	// Enable P2P access between distinct physical devices where supported.
	for src := 0; src < worldSize; src++ {
		for dst := 0; dst < worldSize; dst++ {
			if src == dst {
				c.peerOK[src][dst] = true
				continue
			}
			if c.devs[src] == c.devs[dst] {
				// Distinct contexts on the same device: try peer copy lazily; UVA allows it on modern drivers.
				c.peerOK[src][dst] = true
				continue
			}
			var can int32
			if d.canAccess(&can, c.devs[src], c.devs[dst]) == 0 && can == 1 {
				if d.ctxPush(c.ctxs[src]) == 0 {
					rc := d.enablePeer(c.ctxs[dst], 0)
					var popped uintptr
					_ = d.ctxPop(&popped)
					if rc == 0 || rc == cuErrPeerAccessAlreadyEnabled {
						c.peerOK[src][dst] = true
					}
				}
			}
		}
	}

	return c, nil
}

func (c *CUDAComm) WorldSize() int   { return c.worldSize }
func (c *CUDAComm) DeviceCount() int { return c.deviceCount }
func (c *CUDAComm) Emulated() bool   { return c.emulated }

func (c *CUDAComm) PeerEnabled(srcRank, dstRank int) bool {
	if srcRank < 0 || srcRank >= c.worldSize || dstRank < 0 || dstRank >= c.worldSize {
		return false
	}
	return c.peerOK[srcRank][dstRank]
}

func (c *CUDAComm) Context(rank int) uintptr {
	if rank < 0 || rank >= c.worldSize {
		return 0
	}
	return c.ctxs[rank]
}

func (c *CUDAComm) Stream(rank int) uintptr {
	if rank < 0 || rank >= c.worldSize {
		return 0
	}
	return c.streams[rank]
}

func (c *CUDAComm) PushRank(rank int) error {
	if rank < 0 || rank >= c.worldSize {
		return fmt.Errorf("CUDAComm.PushRank: rank %d out of range [0,%d)", rank, c.worldSize)
	}
	return cudaErr("cuCtxPushCurrent", c.d.ctxPush(c.ctxs[rank]))
}

func (c *CUDAComm) PopRank() error {
	var p uintptr
	return cudaErr("cuCtxPopCurrent", c.d.ctxPop(&p))
}

func (c *CUDAComm) Alloc(rank int, bytes uintptr) (uint64, error) {
	if rank < 0 || rank >= c.worldSize {
		return 0, fmt.Errorf("CUDAComm.Alloc: rank %d out of range", rank)
	}
	if bytes == 0 {
		return 0, nil
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := c.PushRank(rank); err != nil {
		return 0, err
	}
	defer func() { _ = c.PopRank() }()
	var ptr uint64
	if err := cudaErr("cuMemAlloc_v2", c.d.memAlloc(&ptr, bytes)); err != nil {
		return 0, err
	}
	return ptr, nil
}

func (c *CUDAComm) Free(rank int, ptr uint64) error {
	if ptr == 0 {
		return nil
	}
	if rank < 0 || rank >= c.worldSize {
		return fmt.Errorf("CUDAComm.Free: rank %d out of range", rank)
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := c.PushRank(rank); err != nil {
		return err
	}
	defer func() { _ = c.PopRank() }()
	return cudaErr("cuMemFree_v2", c.d.memFree(ptr))
}

func (c *CUDAComm) CopyHtoD(rank int, dst uint64, src []byte) error {
	if len(src) == 0 {
		return nil
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := c.PushRank(rank); err != nil {
		return err
	}
	defer func() { _ = c.PopRank() }()
	err := cudaErr("cuMemcpyHtoD_v2", c.d.htoD(dst, unsafe.Pointer(&src[0]), uintptr(len(src))))
	runtime.KeepAlive(src)
	return err
}

func (c *CUDAComm) CopyDtoH(rank int, dst []byte, src uint64) error {
	if len(dst) == 0 {
		return nil
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := c.PushRank(rank); err != nil {
		return err
	}
	defer func() { _ = c.PopRank() }()
	err := cudaErr("cuMemcpyDtoH_v2", c.d.dtoH(unsafe.Pointer(&dst[0]), src, uintptr(len(dst))))
	runtime.KeepAlive(dst)
	return err
}

func (c *CUDAComm) CopyHtoDF32(rank int, dst uint64, src []float32) error {
	if len(src) == 0 {
		return nil
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := c.PushRank(rank); err != nil {
		return err
	}
	defer func() { _ = c.PopRank() }()
	err := cudaErr("cuMemcpyHtoD_v2", c.d.htoD(dst, unsafe.Pointer(&src[0]), uintptr(len(src)*4)))
	runtime.KeepAlive(src)
	return err
}

func (c *CUDAComm) CopyDtoHF32(rank int, dst []float32, src uint64) error {
	if len(dst) == 0 {
		return nil
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := c.PushRank(rank); err != nil {
		return err
	}
	defer func() { _ = c.PopRank() }()
	err := cudaErr("cuMemcpyDtoH_v2", c.d.dtoH(unsafe.Pointer(&dst[0]), src, uintptr(len(dst)*4)))
	runtime.KeepAlive(dst)
	return err
}

// CopyPeerAsync copies bytes from srcPtr on srcRank to dstPtr on dstRank using cuMemcpyPeerAsync
// when peer access is available (falling back cleanly to host staging if disallowed).
func (c *CUDAComm) CopyPeerAsync(dstRank int, dstPtr uint64, srcRank int, srcPtr uint64, bytes uintptr) error {
	if dstRank < 0 || dstRank >= c.worldSize || srcRank < 0 || srcRank >= c.worldSize {
		return fmt.Errorf("CUDAComm.CopyPeerAsync: rank out of range dst=%d src=%d world=%d", dstRank, srcRank, c.worldSize)
	}
	if bytes == 0 {
		return nil
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if srcRank == dstRank {
		if c.d.dtoDAsync != nil {
			if err := c.PushRank(dstRank); err != nil {
				return err
			}
			defer func() { _ = c.PopRank() }()
			return cudaErr("cuMemcpyDtoDAsync_v2", c.d.dtoDAsync(dstPtr, srcPtr, bytes, c.streams[dstRank]))
		}
	}
	if c.peerOK[dstRank][srcRank] {
		if err := c.PushRank(dstRank); err != nil {
			return err
		}
		rc := c.d.memcpyPeerAs(dstPtr, c.ctxs[dstRank], srcPtr, c.ctxs[srcRank], bytes, c.streams[dstRank])
		_ = c.PopRank()
		if rc == 0 {
			c.LastBytesTransferred += uint64(bytes)
			return nil
		}
	}
	// Host-staged fallback for non-P2P or restricted single-GPU cross-context copies.
	buf := make([]byte, bytes)
	if err := c.PushRank(srcRank); err != nil {
		return err
	}
	_ = c.d.streamSync(c.streams[srcRank])
	dErr := cudaErr("cuMemcpyDtoH_v2(fallback)", c.d.dtoH(unsafe.Pointer(&buf[0]), srcPtr, bytes))
	_ = c.PopRank()
	if dErr != nil {
		return dErr
	}
	if err := c.PushRank(dstRank); err != nil {
		return err
	}
	hErr := cudaErr("cuMemcpyHtoD_v2(fallback)", c.d.htoD(dstPtr, unsafe.Pointer(&buf[0]), bytes))
	_ = c.PopRank()
	runtime.KeepAlive(buf)
	if hErr != nil {
		return hErr
	}
	c.LastBytesTransferred += uint64(bytes)
	return nil
}

func (c *CUDAComm) ensureStage(bytes uintptr) error {
	if c.stagePtr != 0 && c.stageBytes >= bytes {
		return nil
	}
	if c.stagePtr != 0 {
		_ = c.Free(0, c.stagePtr)
		c.stagePtr = 0
		c.stageBytes = 0
	}
	ptr, err := c.Alloc(0, bytes)
	if err != nil {
		return err
	}
	c.stagePtr = ptr
	c.stageBytes = bytes
	return nil
}

// AllReduceSumF32 sums count float32 elements across all ranks in-place, leaving
// the identical reduced vector in every rank's device pointer ptrs[r].
// Uses star P2P gather/reduce/broadcast via cuMemcpyPeerAsync + GPU eos_comm_add_f32,
// with transparent single-GPU multi-context emulation when DeviceCount == 1.
func (c *CUDAComm) AllReduceSumF32(ptrs []uint64, count int) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return fmt.Errorf("CUDAComm is closed")
	}
	if len(ptrs) != c.worldSize {
		return fmt.Errorf("AllReduceSumF32: len(ptrs)=%d != worldSize=%d", len(ptrs), c.worldSize)
	}
	if count < 0 {
		return fmt.Errorf("AllReduceSumF32: negative count %d", count)
	}
	if count == 0 || c.worldSize == 1 {
		return nil
	}

	bytes := uintptr(count * 4)
	if err := c.SyncAll(); err != nil {
		return err
	}

	// Fast P2P path: gather each rank into rank-0 staging buffer, add on GPU, broadcast back.
	p2pOK := true
	if err := c.ensureStage(bytes); err != nil {
		p2pOK = false
	}
	if p2pOK {
		runtime.LockOSThread()
		n32 := uint32(count)
		gridX := (n32 + 255) / 256
		totalMoved := uint64(0)
		for r := 1; r < c.worldSize; r++ {
			if err := c.PushRank(0); err != nil {
				p2pOK = false
				break
			}
			rc := c.d.memcpyPeerAs(c.stagePtr, c.ctxs[0], ptrs[r], c.ctxs[r], bytes, c.streams[0])
			if rc != 0 {
				_ = c.PopRank()
				p2pOK = false
				break
			}
			totalMoved += uint64(bytes)
			dstP := ptrs[0]
			srcP := c.stagePtr
			params := [3]unsafe.Pointer{unsafe.Pointer(&dstP), unsafe.Pointer(&srcP), unsafe.Pointer(&n32)}
			lrc := c.d.launchKernel(c.addFns[0], gridX, 1, 1, 256, 1, 1, 0, c.streams[0], &params[0], 0)
			runtime.KeepAlive(params)
			_ = c.PopRank()
			if lrc != 0 {
				p2pOK = false
				break
			}
		}
		if p2pOK {
			if err := c.PushRank(0); err != nil {
				p2pOK = false
			} else {
				_ = c.d.streamSync(c.streams[0])
				_ = c.PopRank()
			}
		}
		if p2pOK {
			for r := 1; r < c.worldSize; r++ {
				if err := c.PushRank(r); err != nil {
					p2pOK = false
					break
				}
				rc := c.d.memcpyPeerAs(ptrs[r], c.ctxs[r], ptrs[0], c.ctxs[0], bytes, c.streams[r])
				_ = c.d.streamSync(c.streams[r])
				_ = c.PopRank()
				if rc != 0 {
					p2pOK = false
					break
				}
				totalMoved += uint64(bytes)
			}
		}
		runtime.UnlockOSThread()
		if p2pOK {
			c.LastBytesTransferred = totalMoved
			c.AllReduceCalls++
			return nil
		}
	}

	// Deterministic host-staged fallback (preserves exact rank-order FP32 summation).
	acc := make([]float32, count)
	tmp := make([]byte, bytes)
	for r := 0; r < c.worldSize; r++ {
		if err := c.CopyDtoH(r, tmp, ptrs[r]); err != nil {
			return err
		}
		for i := 0; i < count; i++ {
			acc[i] += math.Float32frombits(binary.LittleEndian.Uint32(tmp[i*4 : i*4+4]))
		}
	}
	for i := 0; i < count; i++ {
		binary.LittleEndian.PutUint32(tmp[i*4:i*4+4], math.Float32bits(acc[i]))
	}
	for r := 0; r < c.worldSize; r++ {
		if err := c.CopyHtoD(r, ptrs[r], tmp); err != nil {
			return err
		}
	}
	c.LastBytesTransferred = uint64(c.worldSize) * uint64(bytes) * 2
	c.AllReduceCalls++
	return nil
}

// SyncAll synchronizes every rank's CUDA stream.
func (c *CUDAComm) SyncAll() error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	for r := 0; r < c.worldSize; r++ {
		if c.ctxs[r] == 0 {
			continue
		}
		if err := c.PushRank(r); err != nil {
			return err
		}
		err := cudaErr("cuStreamSynchronize", c.d.streamSync(c.streams[r]))
		_ = c.PopRank()
		if err != nil {
			return err
		}
	}
	return nil
}

// Close releases staging allocations, streams, modules, and CUDA contexts.
func (c *CUDAComm) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return nil
	}
	c.closed = true
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	if c.stagePtr != 0 && c.ctxs[0] != 0 {
		if c.d.ctxPush(c.ctxs[0]) == 0 {
			_ = c.d.memFree(c.stagePtr)
			var p uintptr
			_ = c.d.ctxPop(&p)
		}
		c.stagePtr = 0
		c.stageBytes = 0
	}
	for r := 0; r < c.worldSize; r++ {
		if c.ctxs[r] != 0 {
			if c.d.ctxPush(c.ctxs[r]) == 0 {
				if c.mods[r] != 0 {
					_ = c.d.moduleUnload(c.mods[r])
					c.mods[r] = 0
				}
				if c.streams[r] != 0 {
					_ = c.d.streamDest(c.streams[r])
					c.streams[r] = 0
				}
				var p uintptr
				_ = c.d.ctxPop(&p)
			}
			if c.primary[r] {
				_ = c.d.primaryRel(c.devs[r])
			} else {
				_ = c.d.ctxDestroy(c.ctxs[r])
			}
			c.ctxs[r] = 0
		}
	}
	if c.lib != 0 {
		_ = purego.Dlclose(c.lib)
		c.lib = 0
	}
	return nil
}
