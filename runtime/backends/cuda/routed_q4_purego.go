//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"bytes"
	"container/list"
	_ "embed"
	"errors"
	"fmt"
	"math"
	"os"
	"runtime"
	"sync"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

//go:generate nvcc -arch=compute_75 --fmad=false -ptx routed_q4.cu -o routed_q4.ptx
//go:embed routed_q4.ptx.gz
var q4ExpertPTX []byte

//go:embed recurrent_moe_nvfp4_sm120.ptx.gz
var nvfp4SM120PTX []byte

type routedQ4Driver struct {
	init          func(uint32) int32
	device        func(*int32, int32) int32
	devAttr       func(*int32, int32, int32) int32
	name          func(*byte, int32, int32) int32
	retain        func(*uintptr, int32) int32
	release       func(int32) int32
	push          func(uintptr) int32
	pop           func(*uintptr) int32
	alloc         func(*uint64, uintptr) int32
	memInfo       func(*uintptr, *uintptr) int32
	free          func(uint64) int32
	hostAlloc     func(*unsafe.Pointer, uintptr, uint32) int32
	hostFree      func(unsafe.Pointer) int32
	hostGetDevPtr func(*uint64, unsafe.Pointer, uint32) int32
	memset32      func(uint64, uint32, uintptr) int32
	upload          func(uint64, unsafe.Pointer, uintptr) int32
	download        func(unsafe.Pointer, uint64, uintptr) int32
	copy            func(uint64, uint64, uintptr) int32
	copyAsync       func(uint64, uint64, uintptr, uintptr) int32
	streamCreate    func(*uintptr, uint32) int32
	streamDestroy   func(uintptr) int32
	streamSync      func(uintptr) int32
	streamWaitEvent func(uintptr, uintptr, uint32) int32
	eventCreate     func(*uintptr, uint32) int32
	eventDestroy    func(uintptr) int32
	eventRecord     func(uintptr, uintptr) int32
	uploadAsync     func(uint64, unsafe.Pointer, uintptr, uintptr) int32
	downloadAsync   func(unsafe.Pointer, uint64, uintptr, uintptr) int32
	hasAsync        bool
	load            func(*uintptr, string) int32
	function        func(*uintptr, uintptr, string) int32
	unload          func(uintptr) int32
	launch          func(uintptr, uint32, uint32, uint32, uint32, uint32, uint32, uint32, uintptr, unsafe.Pointer, unsafe.Pointer) int32
}

// RoutedQ4 shares a device workspace across layers with the same expert geometry.
// It uses the CUDA driver ABI and Eos's embedded kernels from a Go-only build.
type RoutedQ4 struct {
	mu                          sync.Mutex
	d                           routedQ4Driver
	lib, ctx, module            uintptr
	kuda                        kudaLooped
	nedoKudaModule              uintptr
	kudaSumModule, kudaSum      uintptr
	tq3Kernels                  kudaTQ3Kernels
	selection                   kudaSelection
	routes                      kudaRoutes
	transpose                   kudaTranspose
	tc                          loopedTCState
	prefillModule               uintptr
	densePrefillModule          uintptr
	densePrefillSM80            bool
	dflashModule                uintptr
	nvfp4Module                 uintptr
	nvfp4Quantize               uintptr
	nvfp4GEMM                   uintptr
	nvfp4QKV                    uintptr
	nvfp4GateUpSwiGLU           uintptr
	nvfp4DownAdd                uintptr
	smMajor, smMinor            int
	launchStream                uintptr
	decodeGraphs                *routedDecodeGraphs
	device                      int32
	matvec, swiglu, reduce      uintptr
	softcapSwiglu               uintptr
	hidden, width, topK         int
	gateSoftcap, upSoftcap      float32
	gateBytes, downBytes        int
	gateUp, down, x, coef       uint64
	gateOut, activated, partial uint64
	out                         uint64
	allocations                 []uint64
	hostAllocations             []unsafe.Pointer
	cache                       *routedQ4Cache
	hot                         *hotExperts
	stats                       RoutedQ4Stats
}

type expertKey struct{ layer, expert int }

type expertSlot struct {
	key   expertKey
	index int32
}

type routedQ4Cache struct {
	router2048     uintptr
	routerWarp2048 uintptr
	routerModule   uintptr
	routerTensor   uintptr
	readAhead      bool
	entries        map[expertKey]*list.Element
	lru            list.List
	free           []int32
	ids            uint64  // Device array of slot indices in route order.
	matvec         uintptr // eos_resident_expert_matvec in Q4 mode.
}

func NewRoutedQ4(device, hidden, width, topK int) (*RoutedQ4, error) {
	return NewRoutedQ4WithCache(device, hidden, width, topK, 0)
}

// NewRoutedQ4WithCache retains whole expert pages in the given byte budget.
// Zero or a budget below one top-K batch uses staging. A budget of -1 uses
// 75% of free device memory, up to the 16.875 GiB RecurrentMoE Q4 expert bank.
func NewRoutedQ4WithCache(device, hidden, width, topK int, cacheBytes int64) (*RoutedQ4, error) {
	if cacheBytes < -1 {
		return nil, fmt.Errorf("invalid CUDA expert cache budget %d", cacheBytes)
	}
	return newRoutedQ4(device, hidden, width, topK, true, cacheBytes)
}

func newRoutedWorkspace(device, hidden, width, topK int, stageWeights bool) (*RoutedQ4, error) {
	return newRoutedQ4(device, hidden, width, topK, stageWeights, 0)
}

// openCUDAWorkspace loads only the driver and retains the primary context.
// Callers select their own modules and allocations. Close releases both.
func openCUDAWorkspace(device int) (*RoutedQ4, error) {
	lib, err := openCUDADriverLib()
	if err != nil {
		return nil, fmt.Errorf("load CUDA driver: %w", err)
	}
	release := true
	defer func() {
		if release {
			_ = closeCUDADriverLib(lib)
		}
	}()
	r := &RoutedQ4{lib: lib}
	mode := os.Getenv("EOS_KUDA")
	r.kuda.standalone = mode == "all"
	r.kuda.enabled = mode == "1" || r.kuda.standalone
	for _, s := range []struct {
		name string
		fn   any
	}{
		{"cuInit", &r.d.init}, {"cuDeviceGet", &r.d.device}, {"cuDeviceGetAttribute", &r.d.devAttr}, {"cuDeviceGetName", &r.d.name},
		{"cuDevicePrimaryCtxRetain", &r.d.retain}, {"cuDevicePrimaryCtxRelease_v2", &r.d.release},
		{"cuCtxPushCurrent_v2", &r.d.push}, {"cuCtxPopCurrent_v2", &r.d.pop},
		{"cuMemAlloc_v2", &r.d.alloc}, {"cuMemFree_v2", &r.d.free},
		{"cuMemHostAlloc", &r.d.hostAlloc}, {"cuMemFreeHost", &r.d.hostFree}, {"cuMemHostGetDevicePointer_v2", &r.d.hostGetDevPtr},
		{"cuMemGetInfo_v2", &r.d.memInfo},
		{"cuMemsetD32_v2", &r.d.memset32},
		{"cuMemcpyHtoD_v2", &r.d.upload}, {"cuMemcpyDtoH_v2", &r.d.download}, {"cuMemcpyDtoD_v2", &r.d.copy}, {"cuMemcpyDtoDAsync_v2", &r.d.copyAsync},
		{"cuModuleLoadData", &r.d.load}, {"cuModuleGetFunction", &r.d.function}, {"cuModuleUnload", &r.d.unload},
		{"cuLaunchKernel", &r.d.launch},
	} {
		addr, err := lookupCUDASym(lib, s.name)
		if err != nil {
			return nil, fmt.Errorf("load CUDA symbol %s: %w", s.name, err)
		}
		registerCUDAFunc(s.fn, addr)
	}
	asyncOK := true
	for _, s := range []struct {
		name string
		fn   any
	}{
		{"cuStreamCreate", &r.d.streamCreate},
		{"cuStreamDestroy_v2", &r.d.streamDestroy},
		{"cuStreamSynchronize", &r.d.streamSync},
		{"cuStreamWaitEvent", &r.d.streamWaitEvent},
		{"cuEventCreate", &r.d.eventCreate},
		{"cuEventDestroy_v2", &r.d.eventDestroy},
		{"cuEventRecord", &r.d.eventRecord},
		{"cuMemcpyHtoDAsync_v2", &r.d.uploadAsync},
		{"cuMemcpyDtoHAsync_v2", &r.d.downloadAsync},
	} {
		addr, err := lookupCUDASym(lib, s.name)
		if err != nil {
			asyncOK = false
			break
		}
		registerCUDAFunc(s.fn, addr)
	}
	r.d.hasAsync = asyncOK
	if err := routedCUDAError("cuInit", r.d.init(0)); err != nil {
		return nil, err
	}
	if err := routedCUDAError("cuDeviceGet", r.d.device(&r.device, int32(device))); err != nil {
		return nil, err
	}
	const (
		cuAttrComputeCapMajor = 75
		cuAttrComputeCapMinor = 76
	)
	var maj, minAttr int32
	if err := routedCUDAError("cuDeviceGetAttribute(SM major)", r.d.devAttr(&maj, cuAttrComputeCapMajor, r.device)); err != nil {
		return nil, err
	}
	if err := routedCUDAError("cuDeviceGetAttribute(SM minor)", r.d.devAttr(&minAttr, cuAttrComputeCapMinor, r.device)); err != nil {
		return nil, err
	}
	r.smMajor, r.smMinor = int(maj), int(minAttr)
	var name [256]byte
	if err := routedCUDAError("cuDeviceGetName", r.d.name(&name[0], int32(len(name)), r.device)); err != nil {
		return nil, err
	}
	r.stats.Device = string(bytes.TrimRight(name[:], "\x00"))
	if err := routedCUDAError("cuDevicePrimaryCtxRetain", r.d.retain(&r.ctx, r.device)); err != nil {
		return nil, err
	}
	release = false
	return r, nil
}

func newRoutedQ4(device, hidden, width, topK int, stageWeights bool, cacheBytes int64) (_ *RoutedQ4, setupErr error) {
	if device < 0 || hidden <= 0 || width <= 0 || hidden%backend.RoutedQ4GroupSize != 0 || width%backend.RoutedQ4GroupSize != 0 ||
		hidden > 16384 || width > 16384 || topK <= 0 || topK > 32 {
		return nil, fmt.Errorf("invalid CUDA Q4 expert geometry")
	}
	r, err := openCUDAWorkspace(device)
	if err != nil {
		return nil, err
	}
	r.hidden, r.width, r.topK = hidden, width, topK
	r.gateBytes = backend.Q4PageMatrixBytes(2*width, hidden)
	r.downBytes = backend.Q4PageMatrixBytes(hidden, width)
	defer func() {
		if setupErr != nil {
			_ = r.Close()
		}
	}()
	if err := r.withContext(func() error {
		if err := routedCUDAError("cuModuleLoadData", loadPTXGZ(r.d.load, &r.module, q4ExpertPTX)); err != nil {
			return err
		}
		for _, kernel := range []struct {
			name string
			fn   *uintptr
		}{
			{"eos_routed_q4_matvec", &r.matvec}, {"eos_routed_q4_swiglu", &r.swiglu}, {"eos_routed_q4_softcap_swiglu", &r.softcapSwiglu}, {"eos_routed_q4_reduce", &r.reduce},
		} {
			if err := routedCUDAError(kernel.name, r.d.function(kernel.fn, r.module, kernel.name)); err != nil {
				return err
			}
		}
		// Resolve before recording any graphs. The packed four-column
		// reduction also handles the shared expert in recurrent decoding.
		if r.kuda.standalone && r.smMajor*10+r.smMinor >= 75 && hidden%4 == 0 {
			if err := routedCUDAError("load Kuda expert sum", loadPTXGZ(r.d.load, &r.kudaSumModule, kudaReadoutPTX)); err != nil {
				return err
			}
			if err := routedCUDAError("resolve Kuda expert sum", r.d.function(&r.kudaSum, r.kudaSumModule, "kd_expert_sum4")); err != nil {
				return err
			}
		}
		inputWords := hidden + topK
		if !stageWeights {
			inputWords += topK // Resident mode also sends the expert IDs.
		}
		if err := r.allocate(&r.x, inputWords*4, true); err != nil {
			return err
		}
		r.coef = r.x + uint64(hidden*4)
		allocations := []struct {
			ptr   *uint64
			bytes int
		}{
			{&r.gateOut, topK * 2 * width * 4}, {&r.activated, topK * width * 4}, {&r.partial, topK * hidden * 4}, {&r.out, hidden * 4},
		}
		for _, allocation := range allocations {
			if err := r.allocate(allocation.ptr, allocation.bytes, true); err != nil {
				return err
			}
		}
		if stageWeights {
			return r.allocateExpertPages(cacheBytes)
		}
		return nil
	}); err != nil {
		return nil, err
	}
	return r, nil
}

func (r *RoutedQ4) allocateExpertPages(cacheBytes int64) error {
	if cacheBytes == -1 {
		var free, total uintptr
		if err := routedCUDAError("query expert cache memory", r.d.memInfo(&free, &total)); err != nil {
			return err
		}
		const bankBytes = 17280 << 20 // 16.875 GiB
		cacheBytes = int64(min(free-free/4, bankBytes))
	}
	pageBytes := r.gateBytes + r.downBytes
	slots := int(cacheBytes / int64(pageBytes))
	if slots < r.topK {
		r.stats.ExpertBufferBytes = uint64(r.topK * pageBytes)
		if err := r.allocate(&r.gateUp, r.topK*r.gateBytes, true); err != nil {
			return err
		}
		return r.allocate(&r.down, r.topK*r.downBytes, true)
	}
	if slots > math.MaxInt32 {
		return fmt.Errorf("CUDA expert cache needs %d slots, exceeding the kernel index range", slots)
	}
	cache := &routedQ4Cache{}
	if err := routedCUDAError("load cached Q4 matvec", r.d.function(&cache.matvec, r.module, "eos_resident_expert_matvec")); err != nil {
		return err
	}
	if err := r.allocate(&cache.ids, r.topK*4, true); err != nil {
		return err
	}
	// The slab has a gate/up bank followed by a down bank. The same slot
	// index selects both matrices without a device-to-device gather.
	if err := r.allocate(&r.gateUp, slots*pageBytes, true); err != nil {
		return err
	}
	r.down = r.gateUp + uint64(slots*r.gateBytes)
	cache.entries = make(map[expertKey]*list.Element)
	cache.free = make([]int32, slots)
	for i := range cache.free {
		cache.free[i] = int32(slots - 1 - i)
	}
	r.cache = cache
	r.stats.CacheSlots = slots
	r.stats.CacheBytes = uint64(slots * pageBytes)
	r.stats.ExpertBufferBytes = r.stats.CacheBytes
	return nil
}

func (r *RoutedQ4) allocate(ptr *uint64, bytes int, workspace bool) error {
	if err := routedCUDAError("cuMemAlloc", r.d.alloc(ptr, uintptr(bytes))); err != nil {
		return err
	}
	r.allocations = append(r.allocations, *ptr)
	if workspace {
		r.stats.TotalDeviceBufferBytes += uint64(bytes)
	}
	return nil
}

func (r *RoutedQ4) allocatePinnedUVA(hostPtr *unsafe.Pointer, devPtr *uint64, bytes int) error {
	const cuMemHostAllocDevicemap = 2
	var h unsafe.Pointer
	if err := routedCUDAError("cuMemHostAlloc", r.d.hostAlloc(&h, uintptr(bytes), cuMemHostAllocDevicemap)); err != nil {
		return err
	}
	var dev uint64
	if err := routedCUDAError("cuMemHostGetDevicePointer", r.d.hostGetDevPtr(&dev, h, 0)); err != nil {
		_ = r.d.hostFree(h)
		return err
	}
	r.hostAllocations = append(r.hostAllocations, h)
	if hostPtr != nil {
		*hostPtr = h
	}
	if devPtr != nil {
		*devPtr = dev
	}
	return nil
}

func (r *RoutedQ4) hasNVFP4() bool {
	return r.smMajor >= 12 && len(nvfp4SM120PTX) > 0
}

func (r *RoutedQ4) ensureNVFP4Kernels() error {
	if r.nvfp4Module != 0 {
		return nil
	}
	if !r.hasNVFP4() {
		return fmt.Errorf("Blackwell NVFP4 requires sm_120+ (device sm_%d%d)", r.smMajor, r.smMinor)
	}
	var mod uintptr
	if err := routedCUDAError("load Blackwell NVFP4 PTX", loadPTXGZ(r.d.load, &mod, nvfp4SM120PTX)); err != nil {
		return err
	}
	r.nvfp4Module = mod
	for _, spec := range []struct {
		name string
		fn   *uintptr
	}{
		{"eos_nvfp4_quantize_input", &r.nvfp4Quantize},
		{"eos_nvfp4_gemm_b8", &r.nvfp4GEMM},
		{"eos_nvfp4_qkv_b8", &r.nvfp4QKV},
		{"eos_nvfp4_gate_up_swiglu_b8", &r.nvfp4GateUpSwiGLU},
		{"eos_nvfp4_down_add_b8", &r.nvfp4DownAdd},
	} {
		if err := routedCUDAError(spec.name, r.d.function(spec.fn, r.nvfp4Module, spec.name)); err != nil {
			return err
		}
	}
	return nil
}

func routedCUDAError(op string, code int32) error {
	if code != 0 {
		return fmt.Errorf("CUDA %s returned driver error %d", op, code)
	}
	return nil
}

func (r *RoutedQ4) withContext(fn func() error) (err error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := routedCUDAError("cuCtxPushCurrent", r.d.push(r.ctx)); err != nil {
		return err
	}
	defer func() {
		var popped uintptr
		err = errors.Join(err, routedCUDAError("cuCtxPopCurrent", r.d.pop(&popped)))
	}()
	return fn()
}

func (r *RoutedQ4) gpuLaunch(kernel uintptr, gx, gy, threads int, params ...unsafe.Pointer) error {
	return r.gpuLaunchShared(kernel, gx, gy, threads, 0, params...)
}

func (r *RoutedQ4) gpuLaunchShared(kernel uintptr, gx, gy, threads, shared int, params ...unsafe.Pointer) error {
	return routedCUDAError("cuLaunchKernel", r.d.launch(kernel, uint32(gx), uint32(gy), 1,
		uint32(threads), 1, 1, uint32(shared), r.launchStream, unsafe.Pointer(&params[0]), nil))
}

func (r *RoutedQ4) matVec(weights, input, output uint64, rows, cols, stride, inputStride, count int) error {
	r32, c32, s32, i32 := int32(rows), int32(cols), int32(stride), int32(inputStride)
	if r.cache != nil {
		ids := r.cache.ids
		var centroids uint64
		var tq3 int32
		return r.gpuLaunch(r.cache.matvec, (rows+3)/4, count, 128, unsafe.Pointer(&weights), unsafe.Pointer(&input), unsafe.Pointer(&output),
			unsafe.Pointer(&ids), unsafe.Pointer(&centroids), unsafe.Pointer(&tq3),
			unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&s32), unsafe.Pointer(&i32))
	}
	return r.gpuLaunch(r.matvec, (rows+3)/4, count, 128, unsafe.Pointer(&weights), unsafe.Pointer(&input), unsafe.Pointer(&output),
		unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&s32), unsafe.Pointer(&i32))
}

func (r *RoutedQ4) uploadPage(slot int32, page backend.Q4ExpertPage) error {
	if err := routedCUDAError("upload gate and up", r.d.upload(r.gateUp+uint64(slot)*uint64(r.gateBytes), unsafe.Pointer(&page.GateUp[0]), uintptr(r.gateBytes))); err != nil {
		return err
	}
	r.stats.ExpertBytesUploaded += uint64(r.gateBytes)
	if err := routedCUDAError("upload down", r.d.upload(r.down+uint64(slot)*uint64(r.downBytes), unsafe.Pointer(&page.Down[0]), uintptr(r.downBytes))); err != nil {
		return err
	}
	r.stats.ExpertBytesUploaded += uint64(r.downBytes)
	return nil
}

const maxQ4Reads = 4

func (r *RoutedQ4) q4ReadLimit() int {
	if !r.cache.readAhead {
		return 1
	}
	return min(maxQ4Reads, max(1, (8<<20)/(r.gateBytes+r.downBytes)))
}

// Read a bounded window of distinct misses. Only the submitting thread
// touches the LRU or CUDA. Keep the original route order for uploads,
// eviction, and reporting the first error.
func (r *RoutedQ4) readQ4Misses(pages []backend.Q4ExpertPage, read func(int, int) (backend.Q4ExpertPage, error)) error {
	limit := r.q4ReadLimit()
	var pending [maxQ4Reads]*backend.Q4ExpertPage
	// The caller has already identified the first miss.
	pending[0] = &pages[0]
	n := 1
next:
	for i := 1; i < len(pages) && n < limit; i++ {
		p := &pages[i]
		if r.cache.entries[expertKey{p.Layer, p.Expert}] != nil {
			continue
		}
		for _, prev := range pending[:n] {
			if prev.Layer == p.Layer && prev.Expert == p.Expert {
				continue next
			}
		}
		pending[n] = p
		n++
	}
	return r.readQ4Window(pending[:n], read)
}

func (r *RoutedQ4) readQ4Window(pending []*backend.Q4ExpertPage, read func(int, int) (backend.Q4ExpertPage, error)) error {
	n := len(pending)
	var errs [maxQ4Reads]error
	load := func(i int) {
		p := pending[i]
		page, err := read(p.Layer, p.Expert)
		if err != nil {
			errs[i] = fmt.Errorf("read Q4 layer %d expert %d: %w", p.Layer, p.Expert, err)
		} else if len(page.GateUp) != r.gateBytes || len(page.Down) != r.downBytes {
			errs[i] = fmt.Errorf("invalid Q4 page size at layer %d expert %d", p.Layer, p.Expert)
		} else {
			p.GateUp, p.Down = page.GateUp, page.Down
		}
	}
	var wg sync.WaitGroup
	for i := 1; i < n; i++ {
		wg.Go(func() { load(i) })
	}
	load(0)
	wg.Wait()
	for _, err := range errs[:n] {
		if err != nil {
			return err
		}
	}
	return nil
}

func (r *RoutedQ4) preparePages(pages []backend.Q4ExpertPage, read func(int, int) (backend.Q4ExpertPage, error)) error {
	c := r.cache
	if c == nil {
		for i, page := range pages {
			if err := r.uploadPage(int32(i), page); err != nil {
				return err
			}
		}
		return nil
	}

	// Protect every resident member before processing the first miss.
	// At least topK slots fit, so the LRU victim is always outside the batch.
	for _, page := range pages {
		if entry := c.entries[expertKey{page.Layer, page.Expert}]; entry != nil {
			c.lru.MoveToFront(entry)
		}
	}
	var ids [32]int32
	for i, page := range pages {
		key := expertKey{page.Layer, page.Expert}
		if entry := c.entries[key]; entry != nil {
			c.lru.MoveToFront(entry)
			ids[i] = entry.Value.(expertSlot).index
			r.stats.CacheHits++
			continue
		}
		if read != nil {
			if page.GateUp == nil {
				if err := r.readQ4Misses(pages[i:], read); err != nil {
					return err
				}
				page = pages[i]
			}
			// Drop the staging references before starting the next window.
			pages[i].GateUp, pages[i].Down = nil, nil
		}
		r.stats.CacheMisses++
		var slot int32
		if n := len(c.free); n > 0 {
			slot = c.free[n-1]
			c.free = c.free[:n-1]
		} else {
			victim := c.lru.Remove(c.lru.Back()).(expertSlot)
			delete(c.entries, victim.key)
			slot = victim.index
			r.stats.CacheEvictions++
		}
		if err := r.uploadPage(slot, page); err != nil {
			c.free = append(c.free, slot)
			return err
		}
		c.entries[key] = c.lru.PushFront(expertSlot{key, slot})
		ids[i] = slot
	}
	return routedCUDAError("upload expert cache slot indices", r.d.upload(c.ids, unsafe.Pointer(&ids[0]), uintptr(len(pages)*4)))
}

func (r *RoutedQ4) Forward(dst, input, weights []float32, pages []backend.Q4ExpertPage) error {
	count := len(pages)
	if len(dst) != r.hidden || len(input) != r.hidden || count == 0 || count > r.topK || len(weights) != count {
		return fmt.Errorf("invalid selected Q4 expert inputs")
	}
	for _, page := range pages {
		if len(page.GateUp) != r.gateBytes || len(page.Down) != r.downBytes {
			return fmt.Errorf("invalid selected Q4 expert page size")
		}
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 {
		return fmt.Errorf("CUDA expert workspace is closed")
	}
	return r.withContext(func() error {
		if err := r.preparePages(pages, nil); err != nil {
			return err
		}
		if err := routedCUDAError("upload expert input", r.d.upload(r.x, unsafe.Pointer(&input[0]), uintptr(len(input)*4))); err != nil {
			return err
		}
		if err := routedCUDAError("upload route weights", r.d.upload(r.coef, unsafe.Pointer(&weights[0]), uintptr(count*4))); err != nil {
			return err
		}
		if err := r.matVec(r.gateUp, r.x, r.gateOut, 2*r.width, r.hidden, r.gateBytes, 0, count); err != nil {
			return err
		}
		if err := r.activate(count); err != nil {
			return err
		}
		if err := r.matVec(r.down, r.activated, r.partial, r.hidden, r.width, r.downBytes, r.width, count); err != nil {
			return err
		}
		return r.finish(dst, count)
	})
}

func (r *RoutedQ4) SetSoftcaps(gateCap, upCap float32) error {
	if gateCap < 0 || math.IsNaN(float64(gateCap)) || math.IsInf(float64(gateCap), 0) {
		return fmt.Errorf("invalid softcaps %v, %v: must be finite and non-negative", gateCap, upCap)
	}
	if upCap < 0 || math.IsNaN(float64(upCap)) || math.IsInf(float64(upCap), 0) {
		return fmt.Errorf("invalid softcaps %v, %v: must be finite and non-negative", gateCap, upCap)
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.gateSoftcap, r.upSoftcap = gateCap, upCap
	return nil
}

func (r *RoutedQ4) activate(count int) error {
	gate, act, width := r.gateOut, r.activated, int32(r.width)
	gateCap, upCap := r.gateSoftcap, r.upSoftcap
	if gateCap > 0 || upCap > 0 {
		return r.gpuLaunch(r.softcapSwiglu, (r.width+127)/128, count, 128, unsafe.Pointer(&gate), unsafe.Pointer(&act), unsafe.Pointer(&width), unsafe.Pointer(&gateCap), unsafe.Pointer(&upCap))
	}
	return r.gpuLaunch(r.swiglu, (r.width+127)/128, count, 128, unsafe.Pointer(&gate), unsafe.Pointer(&act), unsafe.Pointer(&width))
}

func (r *RoutedQ4) finish(dst []float32, count int) error {
	if err := r.reduceExperts(count); err != nil {
		return err
	}
	return r.readExpertOutput(dst, count)
}

func (r *RoutedQ4) reduceExperts(count int) error {
	return r.reduceExpertsWithBias(count, 0)
}

func (r *RoutedQ4) reduceExpertsWithBias(count int, bias uint64) error {
	return r.sumExpertRows(r.partial, r.coef, r.out, bias, count)
}

func (r *RoutedQ4) sumExpertRows(partial, coeff, out, bias uint64, count int) error {
	hidden, n := int32(r.hidden), int32(count)
	blocks, threads := (r.hidden+127)/128, 128
	fn := r.reduce
	// The native fallback also uses one thread per channel on unaligned
	// inputs. Launch the smaller vector grid only for aligned float4 rows.
	if r.hidden%4 == 0 && (partial|out|bias)&15 == 0 {
		threads = 32
		if r.kudaSum != 0 {
			fn = r.kudaSum
		}
	}
	err := r.gpuLaunch(fn, blocks, 1, threads, unsafe.Pointer(&partial), unsafe.Pointer(&coeff), unsafe.Pointer(&out), unsafe.Pointer(&bias), unsafe.Pointer(&hidden), unsafe.Pointer(&n))
	if err == nil && fn != 0 && fn == r.kudaSum {
		r.stats.KudaExpertSum = true
	}
	return err
}

func (r *RoutedQ4) readExpertOutput(dst []float32, count int) error {
	if err := routedCUDAError("download expert output", r.d.download(unsafe.Pointer(&dst[0]), r.out, uintptr(len(dst)*4))); err != nil {
		return err
	}
	r.stats.ExpertBatches++
	r.stats.ExpertEvaluations += uint64(count)
	return nil
}

func (r *RoutedQ4) Stats() RoutedQ4Stats {
	r.mu.Lock()
	defer r.mu.Unlock()
	if h := r.hot; h != nil && r.lib != 0 {
		// Read counters on demand only, never during routing or graph capture.
		var counters [4]uint64
		err := r.withContext(func() error {
			return routedCUDAError("download hot expert counters", r.d.download(unsafe.Pointer(&counters[0]), h.stats, unsafe.Sizeof(counters)))
		})
		if err == nil {
			r.stats.CacheHits, r.stats.CacheMisses = counters[0], counters[1]
			r.stats.CacheEvictions, r.stats.ExpertBytesUploaded = counters[2], counters[3]
		}
	}
	return r.stats
}

func (r *RoutedQ4) Close() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 {
		return nil
	}
	err := r.withContext(func() error {
		var freeErr error
		if r.decodeGraphs != nil {
			freeErr = r.decodeGraphs.close()
		}
		if r.hot != nil {
			freeErr = errors.Join(freeErr, r.hot.close())
		}
		for _, ptr := range r.allocations {
			freeErr = errors.Join(freeErr, routedCUDAError("cuMemFree", r.d.free(ptr)))
		}
		for _, hp := range r.hostAllocations {
			freeErr = errors.Join(freeErr, routedCUDAError("cuMemFreeHost", r.d.hostFree(hp)))
		}
		freeErr = errors.Join(freeErr, r.releaseLoopedTCLocked())
		if r.transpose.module != 0 {
			freeErr = errors.Join(freeErr, routedCUDAError("unload Kuda transpose module", r.d.unload(r.transpose.module)))
			r.transpose = kudaTranspose{}
		}
		if r.routes.module != 0 {
			freeErr = errors.Join(freeErr, routedCUDAError("unload Kuda routes module", r.d.unload(r.routes.module)))
			r.routes = kudaRoutes{}
		}
		if r.selection.module != 0 {
			freeErr = errors.Join(freeErr, routedCUDAError("unload Kuda selection module", r.d.unload(r.selection.module)))
			r.selection = kudaSelection{}
		}
		if r.tq3Kernels.tensorModule != 0 {
			freeErr = errors.Join(freeErr, routedCUDAError("unload Kuda TQ3 tensor kernels", r.d.unload(r.tq3Kernels.tensorModule)))
		}
		if r.tq3Kernels.module != 0 {
			freeErr = errors.Join(freeErr, routedCUDAError("unload Kuda TQ3 kernels", r.d.unload(r.tq3Kernels.module)))
			r.tq3Kernels = kudaTQ3Kernels{}
		}
		if r.cache != nil && r.cache.routerModule != 0 {
			freeErr = errors.Join(freeErr, routedCUDAError("unload Kuda BF16 router", r.d.unload(r.cache.routerModule)))
		}
		if r.kudaSumModule != 0 {
			freeErr = errors.Join(freeErr, routedCUDAError("unload Kuda expert sum", r.d.unload(r.kudaSumModule)))
			r.kudaSumModule, r.kudaSum = 0, 0
		}
		if r.nedoKudaModule != 0 {
			freeErr = errors.Join(freeErr, routedCUDAError("unload Kuda NeDO module", r.d.unload(r.nedoKudaModule)))
			r.nedoKudaModule = 0
		}
		if r.kuda.module != 0 {
			freeErr = errors.Join(freeErr, routedCUDAError("unload Kuda looped module", r.d.unload(r.kuda.module)))
			r.kuda = kudaLooped{}
		}
		if r.nvfp4Module != 0 {
			freeErr = errors.Join(freeErr, routedCUDAError("unload NVFP4 module", r.d.unload(r.nvfp4Module)))
		}
		if r.module != 0 {
			freeErr = errors.Join(freeErr, routedCUDAError("cuModuleUnload", r.d.unload(r.module)))
		}
		if r.prefillModule != 0 {
			freeErr = errors.Join(freeErr, routedCUDAError("unload prefill module", r.d.unload(r.prefillModule)))
		}
		if r.densePrefillModule != 0 {
			freeErr = errors.Join(freeErr, routedCUDAError("unload dense prefill module", r.d.unload(r.densePrefillModule)))
		}
		if r.dflashModule != 0 {
			freeErr = errors.Join(freeErr, routedCUDAError("unload DFlash2 module", r.d.unload(r.dflashModule)))
		}
		return freeErr
	})
	err = errors.Join(err, routedCUDAError("cuDevicePrimaryCtxRelease", r.d.release(r.device)), closeCUDADriverLib(r.lib))
	r.lib = 0
	r.cache = nil
	return err
}
