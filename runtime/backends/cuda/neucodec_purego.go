//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"bytes"
	_ "embed"
	"errors"
	"fmt"
	"math"
	"os"
	"runtime"
	"sync"
	"unsafe"
)

var neuCodecTCInitHook func(c *NeuCodecCUDA, smMajor, smMinor int)

const neuCodecGraphCacheMax = 8

type ncGraphKey struct {
	frames   int
	waveform bool
}

type ncGraphEntry struct {
	key  ncGraphKey
	exec uintptr
	used uint64
}

//go:generate nvcc -arch=compute_75 -ptx neucodec.cu -o neucodec.ptx
//go:embed neucodec.ptx.gz
var neuCodecPTX []byte

type neuCodecProjDevice struct {
	weight, bias  uint64
	in, out, taps int
}

type neuCodecNormDevice struct {
	weight, bias uint64
}

type neuCodecResDevice struct {
	norm1, norm2 neuCodecNormDevice
	conv1, conv2 neuCodecProjDevice
}

type neuCodecBlockDevice struct {
	attNorm, ffnNorm   neuCodecNormDevice
	qkv, out, up, down neuCodecProjDevice
}

// NeuCodecCUDA runs the full-size NeuCodec decoder on CUDA using embedded PTX
// and purego (no CGO or cuBLAS dependency).
type NeuCodecCUDA struct {
	mu      sync.Mutex
	d       routedQ4Driver
	lib     uintptr
	ctx     uintptr
	module  uintptr
	device  int32
	devName string

	kudaModule, kudaFSQ uintptr

	unpackFn, im2colFn, gemmFn, gemmTCFn, gemmTC32x64Fn, groupNormFn, layerNormFn, attnFn uintptr
	istftFn, overlapAddFn                                                                uintptr
	smMajor, smMinor                                                                     int

	// Optional CUDA Stream / Graph / Pinned host staging for per-frame-count LRU graph replay.
	stream        uintptr
	hasGraphs     bool
	createStream  func(*uintptr, uint32) int32
	destroyStream func(uintptr) int32
	syncStream    func(uintptr) int32
	beginCapture  func(uintptr, int32) int32
	endCapture    func(uintptr, *uintptr) int32
	graphInst     func(*uintptr, uintptr, uint64) int32
	graphDestroy  func(uintptr) int32
	graphLaunch   func(uintptr, uintptr) int32
	graphExecDest func(uintptr) int32
	htoDAsync     func(uint64, unsafe.Pointer, uintptr, uintptr) int32
	dtoHAsync     func(unsafe.Pointer, uint64, uintptr, uintptr) int32
	hostAllocFn   func(*unsafe.Pointer, uintptr, uint32) int32
	hostFreeFn    func(unsafe.Pointer) int32
	devAttrFn     func(*int32, int32, int32) int32
	hostCodesPtr  unsafe.Pointer
	hostCodes     []uint16
	hostOutPtr    unsafe.Pointer
	hostOut       []float32
	hostOutCap    int
	graphCache    []ncGraphEntry
	graphClock    uint64

	width, heads, fftSize, maxCodes int
	fsq, expand, embed, spectrum    neuCodecProjDevice
	prior, post                     [2]neuCodecResDevice
	blocks                          [12]neuCodecBlockDevice
	finalNorm                       neuCodecNormDevice
	fftRootsBuf, fftWindowBuf       uint64

	weightsAlloc uint64
	scratchAlloc uint64
	vramBytes    uint64

	// Scratch buffers inside scratchAlloc
	codesBuf, levelsBuf, xBuf, hiddenBuf, tempBuf, wideBuf, colsBuf uint64
	istftFramesBuf, waveformBuf                                     uint64
}

func NewNeuCodecCUDA(device int, w NeuCodecWeights) (_ *NeuCodecCUDA, setupErr error) {
	if device < 0 || w.Width <= 0 || w.Heads <= 0 || w.Width%w.Heads != 0 || w.FFTSize <= 0 || w.MaxCodes <= 0 || w.MaxCodes > 128 {
		return nil, fmt.Errorf("invalid CUDA NeuCodec geometry")
	}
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
	c := &NeuCodecCUDA{
		lib:      lib,
		width:    w.Width,
		heads:    w.Heads,
		fftSize:  w.FFTSize,
		maxCodes: w.MaxCodes,
	}
	for _, s := range []struct {
		name string
		fn   any
	}{
		{"cuInit", &c.d.init}, {"cuDeviceGet", &c.d.device}, {"cuDeviceGetName", &c.d.name},
		{"cuDevicePrimaryCtxRetain", &c.d.retain}, {"cuDevicePrimaryCtxRelease_v2", &c.d.release},
		{"cuCtxPushCurrent_v2", &c.d.push}, {"cuCtxPopCurrent_v2", &c.d.pop},
		{"cuMemAlloc_v2", &c.d.alloc}, {"cuMemFree_v2", &c.d.free},
		{"cuMemcpyHtoD_v2", &c.d.upload}, {"cuMemcpyDtoH_v2", &c.d.download},
		{"cuModuleLoadData", &c.d.load}, {"cuModuleGetFunction", &c.d.function}, {"cuModuleUnload", &c.d.unload},
		{"cuLaunchKernel", &c.d.launch},
	} {
		addr, err := lookupCUDASym(lib, s.name)
		if err != nil {
			return nil, fmt.Errorf("load CUDA symbol %s: %w", s.name, err)
		}
		registerCUDAFunc(s.fn, addr)
	}
	if addr, e := lookupCUDASym(lib, "cuDeviceGetAttribute"); e == nil {
		registerCUDAFunc(&c.devAttrFn, addr)
	}
	graphOK := true
	for _, s := range []struct {
		name string
		fn   any
	}{
		{"cuStreamCreate", &c.createStream},
		{"cuStreamDestroy_v2", &c.destroyStream},
		{"cuStreamSynchronize", &c.syncStream},
		{"cuStreamBeginCapture_v2", &c.beginCapture},
		{"cuStreamEndCapture", &c.endCapture},
		{"cuGraphInstantiateWithFlags", &c.graphInst},
		{"cuGraphDestroy", &c.graphDestroy},
		{"cuGraphLaunch", &c.graphLaunch},
		{"cuGraphExecDestroy", &c.graphExecDest},
		{"cuMemcpyHtoDAsync_v2", &c.htoDAsync},
		{"cuMemcpyDtoHAsync_v2", &c.dtoHAsync},
		{"cuMemHostAlloc", &c.hostAllocFn},
		{"cuMemFreeHost", &c.hostFreeFn},
	} {
		addr, e := lookupCUDASym(lib, s.name)
		if e != nil {
			graphOK = false
			break
		}
		registerCUDAFunc(s.fn, addr)
	}
	c.hasGraphs = graphOK
	if err := routedCUDAError("cuInit", c.d.init(0)); err != nil {
		return nil, err
	}
	if err := routedCUDAError("cuDeviceGet", c.d.device(&c.device, int32(device))); err != nil {
		return nil, err
	}
	if c.devAttrFn != nil {
		var maj, mn int32
		if c.devAttrFn(&maj, 75, c.device) == 0 && c.devAttrFn(&mn, 76, c.device) == 0 {
			c.smMajor, c.smMinor = int(maj), int(mn)
		}
	}
	var name [256]byte
	if err := routedCUDAError("cuDeviceGetName", c.d.name(&name[0], int32(len(name)), c.device)); err != nil {
		return nil, err
	}
	c.devName = string(bytes.TrimRight(name[:], "\x00"))
	if err := routedCUDAError("cuDevicePrimaryCtxRetain", c.d.retain(&c.ctx, c.device)); err != nil {
		return nil, err
	}
	release = false
	defer func() {
		if setupErr != nil {
			_ = c.Close()
		}
	}()

	type uploadSlice struct {
		dst  *uint64
		data []float32
	}
	var uploads []uploadSlice
	addSlice := func(dst *uint64, data []float32) {
		if len(data) == 0 {
			return
		}
		uploads = append(uploads, uploadSlice{dst: dst, data: data})
	}
	addProj := func(dst *neuCodecProjDevice, src NeuCodecProjectionWeights) {
		dst.in, dst.out, dst.taps = src.In, src.Out, src.Taps
		addSlice(&dst.weight, src.Weight)
		addSlice(&dst.bias, src.Bias)
	}
	addNorm := func(dst *neuCodecNormDevice, src NeuCodecNormWeights) {
		addSlice(&dst.weight, src.Weight)
		addSlice(&dst.bias, src.Bias)
	}
	addRes := func(dst *neuCodecResDevice, src NeuCodecResidualWeights) {
		addNorm(&dst.norm1, src.Norm1)
		addNorm(&dst.norm2, src.Norm2)
		addProj(&dst.conv1, src.Conv1)
		addProj(&dst.conv2, src.Conv2)
	}
	addProj(&c.fsq, w.FSQ)
	addProj(&c.expand, w.Expand)
	addProj(&c.embed, w.Embed)
	addProj(&c.spectrum, w.Spectrum)
	addNorm(&c.finalNorm, w.FinalNorm)
	for i := range c.prior {
		addRes(&c.prior[i], w.Prior[i])
		addRes(&c.post[i], w.Post[i])
	}
	for i := range c.blocks {
		addNorm(&c.blocks[i].attNorm, w.Blocks[i].AttNorm)
		addNorm(&c.blocks[i].ffnNorm, w.Blocks[i].FFNNorm)
		addProj(&c.blocks[i].qkv, w.Blocks[i].QKV)
		addProj(&c.blocks[i].out, w.Blocks[i].Out)
		addProj(&c.blocks[i].up, w.Blocks[i].Up)
		addProj(&c.blocks[i].down, w.Blocks[i].Down)
	}
	fftRoots := make([]float32, 2*w.FFTSize)
	fftWindow := make([]float32, w.FFTSize)
	for i := range w.FFTSize {
		sine, cosine := math.Sincos(2 * math.Pi * float64(i) / float64(w.FFTSize))
		fftRoots[2*i] = float32(cosine)
		fftRoots[2*i+1] = float32(sine)
		fftWindow[i] = float32(0.5 - 0.5*cosine)
	}
	addSlice(&c.fftRootsBuf, fftRoots)
	addSlice(&c.fftWindowBuf, fftWindow)

	align256 := func(n int) int { return (n + 255) &^ 255 }
	weightBytes := 0
	for _, u := range uploads {
		weightBytes += align256(4 * len(u.data))
	}

	maxF := w.MaxCodes
	scratchParts := []struct {
		dst   *uint64
		bytes int
	}{
		{&c.codesBuf, align256(2 * maxF)},
		{&c.levelsBuf, align256(4 * maxF * 8)},
		{&c.xBuf, align256(4 * maxF * w.Width)},
		{&c.hiddenBuf, align256(4 * maxF * w.Width)},
		{&c.tempBuf, align256(4 * maxF * w.Width)},
		{&c.wideBuf, align256(4 * maxF * max(4*w.Width, w.FFTSize+2))},
		{&c.colsBuf, align256(4 * maxF * w.Width * 7)},
		{&c.istftFramesBuf, align256(4 * maxF * w.FFTSize)},
		{&c.waveformBuf, align256(4 * maxF * max(w.FFTSize/4, 1))},
	}
	scratchBytes := 0
	for _, p := range scratchParts {
		scratchBytes += p.bytes
	}

	if err := c.withContext(func() error {
		if err := routedCUDAError("load NeuCodec PTX", loadPTXGZ(c.d.load, &c.module, neuCodecPTX)); err != nil {
			return err
		}
		// Keep the existing projection for alternate codebooks. For eight
		// input levels Kuda reads codes directly and fuses the first GEMM.
		if os.Getenv("EOS_KUDA") == "all" && c.smMajor*10+c.smMinor >= 75 && c.fsq.in == 8 && c.fsq.taps == 1 && c.fsq.out > 0 &&
			c.fsq.out <= math.MaxInt32/maxF && len(w.FSQ.Weight) == 8*c.fsq.out && (len(w.FSQ.Bias) == 0 || len(w.FSQ.Bias) == c.fsq.out) {
			if err := routedCUDAError("load Kuda NeuCodec", loadPTXGZ(c.d.load, &c.kudaModule, kudaReadoutPTX)); err != nil {
				return err
			}
			if err := routedCUDAError("resolve Kuda NeuCodec", c.d.function(&c.kudaFSQ, c.kudaModule, "kd_neucodec_fsq")); err != nil {
				return err
			}
		}
		for _, k := range []struct {
			name string
			fn   *uintptr
		}{
			{"eos_neucodec_unpack_codes", &c.unpackFn},
			{"eos_neucodec_im2col", &c.im2colFn},
			{"eos_neucodec_gemm_f32", &c.gemmFn},
			{"eos_neucodec_group_norm_silu", &c.groupNormFn},
			{"eos_neucodec_layer_norm", &c.layerNormFn},
			{"eos_neucodec_attention", &c.attnFn},
			{"eos_neucodec_istft", &c.istftFn},
			{"eos_neucodec_overlap_add", &c.overlapAddFn},
		} {
			if err := routedCUDAError(k.name, c.d.function(k.fn, c.module, k.name)); err != nil {
				return err
			}
		}
		if err := routedCUDAError("allocate NeuCodec weights", c.d.alloc(&c.weightsAlloc, uintptr(weightBytes))); err != nil {
			return err
		}
		addr := c.weightsAlloc
		for _, u := range uploads {
			*u.dst = addr
			n := 4 * len(u.data)
			if err := routedCUDAError("upload NeuCodec weights", c.d.upload(addr, unsafe.Pointer(&u.data[0]), uintptr(n))); err != nil {
				return err
			}
			addr += uint64(align256(n))
		}
		if err := routedCUDAError("allocate NeuCodec scratch", c.d.alloc(&c.scratchAlloc, uintptr(scratchBytes))); err != nil {
			return err
		}
		addr = c.scratchAlloc
		for _, p := range scratchParts {
			*p.dst = addr
			addr += uint64(p.bytes)
		}
		if neuCodecTCInitHook != nil {
			neuCodecTCInitHook(c, c.smMajor, c.smMinor)
		}
		if c.hasGraphs && os.Getenv("EOS_NEUCODEC_NO_GRAPH") != "1" {
			if err := routedCUDAError("create NeuCodec stream", c.createStream(&c.stream, 1)); err == nil {
				var pCodes, pOut unsafe.Pointer
				outCap := maxF * max(w.FFTSize+2, max(w.FFTSize/4, 1))
				if c.hostAllocFn(&pCodes, uintptr(2*maxF), 0) == 0 && c.hostAllocFn(&pOut, uintptr(4*outCap), 0) == 0 {
					c.hostCodesPtr = pCodes
					c.hostCodes = unsafe.Slice((*uint16)(pCodes), maxF)
					c.hostOutPtr = pOut
					c.hostOut = unsafe.Slice((*float32)(pOut), outCap)
					c.hostOutCap = outCap
				} else {
					if pCodes != nil {
						_ = c.hostFreeFn(pCodes)
					}
					if pOut != nil {
						_ = c.hostFreeFn(pOut)
					}
					_ = c.destroyStream(c.stream)
					c.stream = 0
					c.hasGraphs = false
				}
			} else {
				c.hasGraphs = false
			}
		}
		c.vramBytes = uint64(weightBytes + scratchBytes)
		return nil
	}); err != nil {
		return nil, err
	}
	return c, nil
}

func (c *NeuCodecCUDA) DeviceName() string { return c.devName }
func (c *NeuCodecCUDA) VRAMBytes() uint64  { return c.vramBytes }

func (c *NeuCodecCUDA) withContext(fn func() error) (err error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := routedCUDAError("cuCtxPushCurrent", c.d.push(c.ctx)); err != nil {
		return err
	}
	defer func() {
		var popped uintptr
		err = errors.Join(err, routedCUDAError("cuCtxPopCurrent", c.d.pop(&popped)))
	}()
	return fn()
}

func (c *NeuCodecCUDA) launch(fn uintptr, gx, gy, bx int, args ...unsafe.Pointer) error {
	return routedCUDAError("cuLaunchKernel", c.d.launch(
		fn, uint32(gx), uint32(gy), 1, uint32(bx), 1, 1, 0, c.stream,
		unsafe.Pointer(&args[0]), nil,
	))
}

func (c *NeuCodecCUDA) applyProj(p neuCodecProjDevice, dst, input uint64, frames int, silu, addDst int32) error {
	stride := p.in * p.taps
	if p.taps > 1 {
		f32, ch32, t32 := int32(frames), int32(p.in), int32(p.taps)
		if err := c.launch(c.im2colFn, frames, (p.in+127)/128, 128,
			unsafe.Pointer(&input), unsafe.Pointer(&c.colsBuf),
			unsafe.Pointer(&f32), unsafe.Pointer(&ch32), unsafe.Pointer(&t32)); err != nil {
			return err
		}
		input = c.colsBuf
	}
	m32, n32, k32 := int32(p.out), int32(frames), int32(stride)
	if c.gemmTCFn != 0 && frames >= 16 && p.out%16 == 0 && stride%16 == 0 && os.Getenv("EOS_NEUCODEC_NO_TC") != "1" {
		if frames >= 32 && c.gemmTC32x64Fn != 0 {
			return c.launch(c.gemmTC32x64Fn, (p.out+63)/64, (frames+31)/32, 128,
				unsafe.Pointer(&p.weight), unsafe.Pointer(&input), unsafe.Pointer(&p.bias), unsafe.Pointer(&dst),
				unsafe.Pointer(&m32), unsafe.Pointer(&n32), unsafe.Pointer(&k32),
				unsafe.Pointer(&silu), unsafe.Pointer(&addDst))
		}
		return c.launch(c.gemmTCFn, (p.out+63)/64, (frames+15)/16, 128,
			unsafe.Pointer(&p.weight), unsafe.Pointer(&input), unsafe.Pointer(&p.bias), unsafe.Pointer(&dst),
			unsafe.Pointer(&m32), unsafe.Pointer(&n32), unsafe.Pointer(&k32),
			unsafe.Pointer(&silu), unsafe.Pointer(&addDst))
	}
	return c.launch(c.gemmFn, (p.out+63)/64, (frames+31)/32, 128,
		unsafe.Pointer(&p.weight), unsafe.Pointer(&input), unsafe.Pointer(&p.bias), unsafe.Pointer(&dst),
		unsafe.Pointer(&m32), unsafe.Pointer(&n32), unsafe.Pointer(&k32),
		unsafe.Pointer(&silu), unsafe.Pointer(&addDst))
}

func (c *NeuCodecCUDA) applyGroupNormSiLU(n neuCodecNormDevice, dst, src uint64, frames int) error {
	const groups = 32
	f32, w32, g32 := int32(frames), int32(c.width), int32(groups)
	return c.launch(c.groupNormFn, groups, 1, 256,
		unsafe.Pointer(&src), unsafe.Pointer(&dst), unsafe.Pointer(&n.weight), unsafe.Pointer(&n.bias),
		unsafe.Pointer(&f32), unsafe.Pointer(&w32), unsafe.Pointer(&g32))
}

func (c *NeuCodecCUDA) applyLayerNorm(n neuCodecNormDevice, dst, src uint64, frames int, rms int32) error {
	f32, w32 := int32(frames), int32(c.width)
	return c.launch(c.layerNormFn, frames, 1, 256,
		unsafe.Pointer(&src), unsafe.Pointer(&dst), unsafe.Pointer(&n.weight), unsafe.Pointer(&n.bias),
		unsafe.Pointer(&f32), unsafe.Pointer(&w32), unsafe.Pointer(&rms))
}

func (c *NeuCodecCUDA) applyRes(b neuCodecResDevice, frames int) error {
	if err := c.applyGroupNormSiLU(b.norm1, c.hiddenBuf, c.xBuf, frames); err != nil {
		return err
	}
	if err := c.applyProj(b.conv1, c.tempBuf, c.hiddenBuf, frames, 0, 0); err != nil {
		return err
	}
	if err := c.applyGroupNormSiLU(b.norm2, c.hiddenBuf, c.tempBuf, frames); err != nil {
		return err
	}
	return c.applyProj(b.conv2, c.xBuf, c.hiddenBuf, frames, 0, 1)
}

func (c *NeuCodecCUDA) applyBlock(b neuCodecBlockDevice, frames int) error {
	if err := c.applyLayerNorm(b.attNorm, c.hiddenBuf, c.xBuf, frames, 1); err != nil {
		return err
	}
	if err := c.applyProj(b.qkv, c.wideBuf, c.hiddenBuf, frames, 0, 0); err != nil {
		return err
	}
	f32, w32, h32 := int32(frames), int32(c.width), int32(c.heads)
	if err := c.launch(c.attnFn, c.heads, frames, c.width/c.heads,
		unsafe.Pointer(&c.wideBuf), unsafe.Pointer(&c.hiddenBuf),
		unsafe.Pointer(&f32), unsafe.Pointer(&w32), unsafe.Pointer(&h32)); err != nil {
		return err
	}
	if err := c.applyProj(b.out, c.xBuf, c.hiddenBuf, frames, 0, 1); err != nil {
		return err
	}
	if err := c.applyLayerNorm(b.ffnNorm, c.hiddenBuf, c.xBuf, frames, 1); err != nil {
		return err
	}
	if err := c.applyProj(b.up, c.wideBuf, c.hiddenBuf, frames, 1, 0); err != nil {
		return err
	}
	return c.applyProj(b.down, c.xBuf, c.wideBuf, frames, 0, 1)
}

func (c *NeuCodecCUDA) projectCodes(frames int) error {
	if c.kudaFSQ != 0 {
		width := int32(c.fsq.out)
		return c.launch(c.kudaFSQ, (c.fsq.out+127)/128, frames, 128,
			unsafe.Pointer(&c.codesBuf), unsafe.Pointer(&c.fsq.weight), unsafe.Pointer(&c.fsq.bias),
			unsafe.Pointer(&c.wideBuf), unsafe.Pointer(&width))
	}
	f32 := int32(frames)
	if err := c.launch(c.unpackFn, (frames*8+127)/128, 1, 128,
		unsafe.Pointer(&c.codesBuf), unsafe.Pointer(&c.levelsBuf), unsafe.Pointer(&f32)); err != nil {
		return err
	}
	return c.applyProj(c.fsq, c.wideBuf, c.levelsBuf, frames, 0, 0)
}

func (c *NeuCodecCUDA) runSpectrumKernelsLocked(frames int) error {
	if err := c.projectCodes(frames); err != nil {
		return err
	}
	if err := c.applyProj(c.expand, c.hiddenBuf, c.wideBuf, frames, 0, 0); err != nil {
		return err
	}
	if err := c.applyProj(c.embed, c.xBuf, c.hiddenBuf, frames, 0, 0); err != nil {
		return err
	}
	for i := range c.prior {
		if err := c.applyRes(c.prior[i], frames); err != nil {
			return err
		}
	}
	for i := range c.blocks {
		if err := c.applyBlock(c.blocks[i], frames); err != nil {
			return err
		}
	}
	for i := range c.post {
		if err := c.applyRes(c.post[i], frames); err != nil {
			return err
		}
	}
	if err := c.applyLayerNorm(c.finalNorm, c.hiddenBuf, c.xBuf, frames, 0); err != nil {
		return err
	}
	return c.applyProj(c.spectrum, c.wideBuf, c.hiddenBuf, frames, 0, 0)
}

func (c *NeuCodecCUDA) runSpectrumLocked(codes []uint16) error {
	frames := len(codes)
	if c.stream != 0 && c.htoDAsync != nil {
		copy(c.hostCodes[:frames], codes)
		if err := routedCUDAError("upload NeuCodec codes async", c.htoDAsync(c.codesBuf, c.hostCodesPtr, uintptr(2*frames), c.stream)); err != nil {
			return err
		}
	} else {
		if err := routedCUDAError("upload NeuCodec codes", c.d.upload(c.codesBuf, unsafe.Pointer(&codes[0]), uintptr(2*frames))); err != nil {
			return err
		}
	}
	return c.runSpectrumKernelsLocked(frames)
}

func (c *NeuCodecCUDA) getOrCaptureGraphLocked(frames int, waveform bool, outFloats int, outDev uint64) (uintptr, error) {
	key := ncGraphKey{frames: frames, waveform: waveform}
	c.graphClock++
	for i := range c.graphCache {
		if c.graphCache[i].key == key {
			c.graphCache[i].used = c.graphClock
			return c.graphCache[i].exec, nil
		}
	}
	if err := routedCUDAError("cuStreamBeginCapture", c.beginCapture(c.stream, 0)); err != nil {
		return 0, err
	}
	capErr := func() error {
		if err := routedCUDAError("capture codes HtoD", c.htoDAsync(c.codesBuf, c.hostCodesPtr, uintptr(2*frames), c.stream)); err != nil {
			return err
		}
		if err := c.runSpectrumKernelsLocked(frames); err != nil {
			return err
		}
		if waveform {
			f32 := int32(frames)
			if err := c.launch(c.istftFn, frames, 1, 480,
				unsafe.Pointer(&c.wideBuf), unsafe.Pointer(&c.fftRootsBuf),
				unsafe.Pointer(&c.istftFramesBuf), unsafe.Pointer(&f32)); err != nil {
				return err
			}
			if err := c.launch(c.overlapAddFn, (outFloats+255)/256, 1, 256,
				unsafe.Pointer(&c.istftFramesBuf), unsafe.Pointer(&c.fftWindowBuf),
				unsafe.Pointer(&c.waveformBuf), unsafe.Pointer(&f32)); err != nil {
				return err
			}
		}
		return routedCUDAError("capture out DtoH", c.dtoHAsync(c.hostOutPtr, outDev, uintptr(4*outFloats), c.stream))
	}()
	var graph uintptr
	endErr := routedCUDAError("cuStreamEndCapture", c.endCapture(c.stream, &graph))
	if capErr != nil {
		if graph != 0 {
			_ = c.graphDestroy(graph)
		}
		return 0, capErr
	}
	if endErr != nil {
		if graph != 0 {
			_ = c.graphDestroy(graph)
		}
		return 0, endErr
	}
	var exec uintptr
	if err := routedCUDAError("cuGraphInstantiateWithFlags", c.graphInst(&exec, graph, 0)); err != nil {
		_ = c.graphDestroy(graph)
		return 0, err
	}
	_ = c.graphDestroy(graph)
	if len(c.graphCache) >= neuCodecGraphCacheMax {
		victim := 0
		for i := 1; i < len(c.graphCache); i++ {
			if c.graphCache[i].used < c.graphCache[victim].used {
				victim = i
			}
		}
		_ = c.graphExecDest(c.graphCache[victim].exec)
		c.graphCache[victim] = ncGraphEntry{key: key, exec: exec, used: c.graphClock}
	} else {
		c.graphCache = append(c.graphCache, ncGraphEntry{key: key, exec: exec, used: c.graphClock})
	}
	return exec, nil
}

// DecodeSpectrum runs the neural NeuCodec forward pass on GPU and downloads
// the [frames, fftSize+2] log-magnitude + phase spectrum into dst.
func (c *NeuCodecCUDA) DecodeSpectrum(codes []uint16, dst []float32) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.lib == 0 {
		return fmt.Errorf("CUDA NeuCodec is closed")
	}
	frames := len(codes)
	want := frames * (c.fftSize + 2)
	if frames < 1 || frames > c.maxCodes || len(dst) != want {
		return fmt.Errorf("invalid CUDA NeuCodec decode shape: frames=%d dst=%d", frames, len(dst))
	}
	return c.withContext(func() error {
		if c.hasGraphs && c.stream != 0 && want <= c.hostOutCap && os.Getenv("EOS_NEUCODEC_NO_GRAPH") != "1" {
			exec, err := c.getOrCaptureGraphLocked(frames, false, want, c.wideBuf)
			if err == nil {
				copy(c.hostCodes[:frames], codes)
				if err := routedCUDAError("cuGraphLaunch(NeuCodec spectrum)", c.graphLaunch(exec, c.stream)); err != nil {
					return err
				}
				if err := routedCUDAError("cuStreamSynchronize(NeuCodec spectrum)", c.syncStream(c.stream)); err != nil {
					return err
				}
				copy(dst, c.hostOut[:want])
				return nil
			}
		}
		if err := c.runSpectrumLocked(codes); err != nil {
			return err
		}
		if c.stream != 0 && c.dtoHAsync != nil {
			if err := routedCUDAError("download NeuCodec spectrum async", c.dtoHAsync(c.hostOutPtr, c.wideBuf, uintptr(4*want), c.stream)); err != nil {
				return err
			}
			if err := routedCUDAError("sync NeuCodec spectrum", c.syncStream(c.stream)); err != nil {
				return err
			}
			copy(dst, c.hostOut[:want])
			return nil
		}
		return routedCUDAError("download NeuCodec spectrum", c.d.download(unsafe.Pointer(&dst[0]), c.wideBuf, uintptr(4*want)))
	})
}

// DecodeWaveform runs the full NeuCodec decoder + 1920-point inverse STFT +
// periodic Hann window overlap-add entirely on GPU, downloading only the
// frames * 480 mono waveform samples into dst.
func (c *NeuCodecCUDA) DecodeWaveform(codes []uint16, dst []float32) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.lib == 0 {
		return fmt.Errorf("CUDA NeuCodec is closed")
	}
	if c.fftSize != 1920 {
		return fmt.Errorf("CUDA NeuCodec GPU iSTFT requires fftSize=1920, got %d", c.fftSize)
	}
	frames := len(codes)
	hop := c.fftSize / 4
	want := frames * hop
	if frames < 1 || frames > c.maxCodes || len(dst) != want {
		return fmt.Errorf("invalid CUDA NeuCodec waveform shape: frames=%d dst=%d want=%d", frames, len(dst), want)
	}
	return c.withContext(func() error {
		if c.hasGraphs && c.stream != 0 && want <= c.hostOutCap && os.Getenv("EOS_NEUCODEC_NO_GRAPH") != "1" {
			exec, err := c.getOrCaptureGraphLocked(frames, true, want, c.waveformBuf)
			if err == nil {
				copy(c.hostCodes[:frames], codes)
				if err := routedCUDAError("cuGraphLaunch(NeuCodec waveform)", c.graphLaunch(exec, c.stream)); err != nil {
					return err
				}
				if err := routedCUDAError("cuStreamSynchronize(NeuCodec waveform)", c.syncStream(c.stream)); err != nil {
					return err
				}
				copy(dst, c.hostOut[:want])
				return nil
			}
		}
		if err := c.runSpectrumLocked(codes); err != nil {
			return err
		}
		f32 := int32(frames)
		if err := c.launch(c.istftFn, frames, 1, 480,
			unsafe.Pointer(&c.wideBuf), unsafe.Pointer(&c.fftRootsBuf),
			unsafe.Pointer(&c.istftFramesBuf), unsafe.Pointer(&f32)); err != nil {
			return err
		}
		if err := c.launch(c.overlapAddFn, (want+255)/256, 1, 256,
			unsafe.Pointer(&c.istftFramesBuf), unsafe.Pointer(&c.fftWindowBuf),
			unsafe.Pointer(&c.waveformBuf), unsafe.Pointer(&f32)); err != nil {
			return err
		}
		if c.stream != 0 && c.dtoHAsync != nil {
			if err := routedCUDAError("download NeuCodec waveform async", c.dtoHAsync(c.hostOutPtr, c.waveformBuf, uintptr(4*want), c.stream)); err != nil {
				return err
			}
			if err := routedCUDAError("sync NeuCodec waveform", c.syncStream(c.stream)); err != nil {
				return err
			}
			copy(dst, c.hostOut[:want])
			return nil
		}
		return routedCUDAError("download NeuCodec waveform", c.d.download(unsafe.Pointer(&dst[0]), c.waveformBuf, uintptr(4*want)))
	})
}

func (c *NeuCodecCUDA) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.lib == 0 {
		return nil
	}
	var err error
	if c.ctx != 0 {
		err = errors.Join(err, c.withContext(func() error {
			var inner error
			for _, ge := range c.graphCache {
				if ge.exec != 0 && c.graphExecDest != nil {
					_ = c.graphExecDest(ge.exec)
				}
			}
			c.graphCache = nil
			if c.stream != 0 && c.destroyStream != nil {
				_ = c.destroyStream(c.stream)
				c.stream = 0
			}
			if c.hostCodesPtr != nil && c.hostFreeFn != nil {
				_ = c.hostFreeFn(c.hostCodesPtr)
				c.hostCodesPtr = nil
				c.hostCodes = nil
			}
			if c.hostOutPtr != nil && c.hostFreeFn != nil {
				_ = c.hostFreeFn(c.hostOutPtr)
				c.hostOutPtr = nil
				c.hostOut = nil
			}
			if c.scratchAlloc != 0 {
				inner = errors.Join(inner, routedCUDAError("free NeuCodec scratch", c.d.free(c.scratchAlloc)))
				c.scratchAlloc = 0
			}
			if c.weightsAlloc != 0 {
				inner = errors.Join(inner, routedCUDAError("free NeuCodec weights", c.d.free(c.weightsAlloc)))
				c.weightsAlloc = 0
			}
			if c.kudaModule != 0 {
				inner = errors.Join(inner, routedCUDAError("unload Kuda NeuCodec", c.d.unload(c.kudaModule)))
				c.kudaModule, c.kudaFSQ = 0, 0
			}
			if c.module != 0 {
				inner = errors.Join(inner, routedCUDAError("unload NeuCodec module", c.d.unload(c.module)))
				c.module = 0
			}
			return inner
		}))
		err = errors.Join(err, routedCUDAError("release CUDA context", c.d.release(c.device)))
		c.ctx = 0
	}
	err = errors.Join(err, closeCUDADriverLib(c.lib))
	c.lib = 0
	return err
}
