//go:build darwin && cgo

package metal

/*
#cgo CFLAGS: -x objective-c -fobjc-arc
#cgo LDFLAGS: -framework Metal -framework Foundation
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

typedef struct {
    void *w1;
    unsigned long w1Off;
    void *w3;
    unsigned long w3Off;
    void *dn;
    unsigned long dnOff;
    unsigned long midOff;
    unsigned long outOff;
    float m1, m3, m2;
    float routeWeight;
} MistralSJRoutedOp;

static void *mistralSJAlloc(void *dev, unsigned long n) {
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)dev;
        return (__bridge_retained void *)[device newBufferWithLength:n options:MTLResourceStorageModeShared];
    }
}

static void *mistralSJData(void *buf) {
    return [(__bridge id<MTLBuffer>)buf contents];
}

static void mistralSJRelease(void *obj) {
    if (obj) (void)(__bridge_transfer id)obj;
}

// Execute all top-K routed experts + activation + router-order weighted sum in
// ONE Metal command buffer using zero-copy unified memory.
static int mistralSJExecute(
    void *queue,
    void *pipeGateUp,
    void *pipeProj,
    void *pipeSqReLU,
    void *pipeReduce,
    void *dX,
    void *dMid,
    void *dOut,
    void *dFinal,
    void *dWeights,
    const MistralSJRoutedOp *ops,
    unsigned numOps,
    unsigned format,
    unsigned dim,
    unsigned hiddenDim,
    unsigned outStrideFloats,
    float tanhClamp)
{
    @autoreleasepool {
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        if (!cb || !e) return 1;

        id<MTLComputePipelineState> pGU = (__bridge id<MTLComputePipelineState>)pipeGateUp;
        id<MTLComputePipelineState> pProj = (__bridge id<MTLComputePipelineState>)pipeProj;
        id<MTLComputePipelineState> pSq = (__bridge id<MTLComputePipelineState>)pipeSqReLU;
        id<MTLComputePipelineState> pRed = (__bridge id<MTLComputePipelineState>)pipeReduce;
        id<MTLBuffer> bX = (__bridge id<MTLBuffer>)dX;
        id<MTLBuffer> bMid = (__bridge id<MTLBuffer>)dMid;
        id<MTLBuffer> bOut = (__bridge id<MTLBuffer>)dOut;
        id<MTLBuffer> bFinal = (__bridge id<MTLBuffer>)dFinal;
        id<MTLBuffer> bWeights = (__bridge id<MTLBuffer>)dWeights;

        // Phase 1: Gate/Up (+ SwiGLU for fmt=3, or Proj + SquaredReLU for fmt=4) for ALL routes.
        unsigned one = 1u;
        float oneF = 1.0f;
        for (unsigned i = 0; i < numOps; i++) {
            unsigned long midByte = ops[i].midOff * 4ul;
            if (format == 3u) {
                [e setComputePipelineState:pGU];
                [e setBuffer:(__bridge id<MTLBuffer>)ops[i].w1 offset:ops[i].w1Off atIndex:0];
                [e setBuffer:(__bridge id<MTLBuffer>)ops[i].w3 offset:ops[i].w3Off atIndex:1];
                [e setBuffer:bX offset:0 atIndex:2];
                [e setBuffer:bMid offset:midByte atIndex:3];
                [e setBytes:&hiddenDim length:4 atIndex:4];
                [e setBytes:&dim length:4 atIndex:5];
                [e setBytes:&format length:4 atIndex:6];
                [e setBytes:&ops[i].m1 length:4 atIndex:7];
                [e setBytes:&ops[i].m3 length:4 atIndex:8];
                [e dispatchThreadgroups:MTLSizeMake((hiddenDim + 3u) / 4u, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [e setComputePipelineState:pProj];
                [e setBuffer:(__bridge id<MTLBuffer>)ops[i].w1 offset:ops[i].w1Off atIndex:0];
                [e setBuffer:bX offset:0 atIndex:1];
                [e setBuffer:bMid offset:midByte atIndex:2];
                [e setBytes:&hiddenDim length:4 atIndex:3];
                [e setBytes:&dim length:4 atIndex:4];
                [e setBytes:&one length:4 atIndex:5];
                [e setBytes:&format length:4 atIndex:6];
                [e setBytes:&oneF length:4 atIndex:7];
                [e dispatchThreadgroups:MTLSizeMake((hiddenDim + 3u) / 4u, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [e setComputePipelineState:pSq];
                [e setBuffer:bMid offset:midByte atIndex:0];
                [e setBytes:&hiddenDim length:4 atIndex:1];
                [e setBytes:&tanhClamp length:4 atIndex:2];
                [e dispatchThreadgroups:MTLSizeMake((hiddenDim + 255u) / 256u, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        // Phase 2: Down projections for ALL routes.
        [e setComputePipelineState:pProj];
        for (unsigned i = 0; i < numOps; i++) {
            unsigned long midByte = ops[i].midOff * 4ul;
            unsigned long outByte = ops[i].outOff * 4ul;
            float mul = (format == 3u) ? ops[i].m2 : 1.0f;
            [e setBuffer:(__bridge id<MTLBuffer>)ops[i].dn offset:ops[i].dnOff atIndex:0];
            [e setBuffer:bMid offset:midByte atIndex:1];
            [e setBuffer:bOut offset:outByte atIndex:2];
            [e setBytes:&dim length:4 atIndex:3];
            [e setBytes:&hiddenDim length:4 atIndex:4];
            [e setBytes:&one length:4 atIndex:5];
            [e setBytes:&format length:4 atIndex:6];
            [e setBytes:&mul length:4 atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake((dim + 3u) / 4u, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        // Phase 3: Exact router-order weighted sum into dFinal.
        [e setComputePipelineState:pRed];
        [e setBuffer:bOut offset:0 atIndex:0];
        [e setBuffer:bWeights offset:0 atIndex:1];
        [e setBuffer:bFinal offset:0 atIndex:2];
        [e setBytes:&dim length:4 atIndex:3];
        [e setBytes:&outStrideFloats length:4 atIndex:4];
        [e setBytes:&numOps length:4 atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake((dim + 255u) / 256u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return cb.status != MTLCommandBufferStatusCompleted;
    }
}
*/
import "C"

import (
	"fmt"
	"sync"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/backends/internal/mistralops"
	"m31labs.dev/eos/runtime/moecache"
)

const mistralSJExtraMetal = `
#include <metal_stdlib>
using namespace metal;

kernel void mistral_sj_squared_relu(
    device float* x [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    constant float& clamp [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    float v = max(0.0f, x[i]);
    float u = (clamp > 0.0f) ? (clamp * tanh(v / clamp)) : v;
    x[i] = u * u;
}

kernel void mistral_sj_reduce(
    device const float* outs [[buffer(0)]],
    device const float* weights [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant uint& stride [[buffer(4)]],
    constant uint& count [[buffer(5)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= dim) return;
    float acc = 0.0f;
    for (uint j = 0; j < count; j++) {
        acc += outs[ulong(j) * stride + i] * weights[j];
    }
    dst[i] = acc;
}
`

type metalPinEntry struct {
	buf  unsafe.Pointer
	size int
}

// MistralMetalSplitJoin executes all top-K routed experts (gate/up + activation +
// down projection + router-order weighted sum) in a single Metal command buffer
// using zero-copy Apple Silicon unified memory.
type MistralMetalSplitJoin struct {
	p              *MistralProjector
	format         int
	dim            int
	hiddenDim      int
	topK           int
	residentSlots  int
	transientSlots int
	tanhClamp      float32

	w1Size    int
	guSize    int
	dnSize    int
	midStride int // aligned to 64 floats (256 bytes)
	outStride int // aligned to 64 floats (256 bytes)

	pGateUp *deviceKernel
	pProj   *deviceKernel
	pSqReLU *deviceKernel
	pReduce *deviceKernel

	resGU   []unsafe.Pointer
	resW3   []unsafe.Pointer // used only if w1Size is not 16-byte aligned
	resDN   []unsafe.Pointer
	resGain [][3]float32

	transGU   []unsafe.Pointer
	transW3   []unsafe.Pointer
	transDN   []unsafe.Pointer
	transGain [][3]float32

	dX       unsafe.Pointer
	dMid     unsafe.Pointer
	dOut     unsafe.Pointer
	dFinal   unsafe.Pointer
	dWeights unsafe.Pointer

	pinsMu sync.Mutex
	pins   map[unsafe.Pointer]metalPinEntry
	closed bool
}

func align64Floats(n int) int {
	return (n + 63) &^ 63
}

func mistralMetalPackedBytes(rows, cols, format int) (int, error) {
	if rows <= 0 || cols <= 0 {
		return 0, fmt.Errorf("metal split-join: invalid matrix shape %dx%d", rows, cols)
	}
	block := 16
	if format == 4 {
		block = 32
	} else if format != 3 {
		return 0, fmt.Errorf("metal split-join: unsupported format %d (want 3 or 4)", format)
	}
	return rows * ((cols+1)/2 + (cols+block-1)/block), nil
}

// NewSplitJoinExecutor creates a unified-memory Metal split-join MoE executor
// matching runtime/mistral's splitJoinExecutor interface.
func (p *MistralProjector) NewSplitJoinExecutor(format, dim, hiddenDim, topK, residentSlots, transientSlots int, tanhClamp float32) (*MistralMetalSplitJoin, error) {
	if p == nil || p.rt == nil {
		return nil, fmt.Errorf("metal split-join: closed projector")
	}
	if dim <= 0 || hiddenDim <= 0 || topK <= 0 || residentSlots < 0 || transientSlots < 0 {
		return nil, fmt.Errorf("metal split-join: invalid config fmt=%d dim=%d hidden=%d topK=%d res=%d trans=%d",
			format, dim, hiddenDim, topK, residentSlots, transientSlots)
	}
	w1Size, err := mistralMetalPackedBytes(hiddenDim, dim, format)
	if err != nil {
		return nil, err
	}
	dnSize, err := mistralMetalPackedBytes(dim, hiddenDim, format)
	if err != nil {
		return nil, err
	}
	guSize := w1Size
	if format == 3 {
		guSize = 2 * w1Size
	}
	if transientSlots == 0 {
		transientSlots = 2 * topK
	}
	if transientSlots < topK {
		transientSlots = topK
	}

	p.mu.Lock()
	defer p.mu.Unlock()
	if p.rt == nil {
		return nil, fmt.Errorf("metal split-join: projector closed")
	}
	fp, err := p.fastMetalPipesLocked()
	if err != nil {
		return nil, err
	}
	pSq, err := p.rt.compileKernel(backend.CompiledKernel{Source: mistralSJExtraMetal, Entry: "mistral_sj_squared_relu"}, 0)
	if err != nil {
		return nil, err
	}
	pRed, err := p.rt.compileKernel(backend.CompiledKernel{Source: mistralSJExtraMetal, Entry: "mistral_sj_reduce"}, 0)
	if err != nil {
		pSq.close()
		return nil, err
	}

	s := &MistralMetalSplitJoin{
		p:              p,
		format:         format,
		dim:            dim,
		hiddenDim:      hiddenDim,
		topK:           topK,
		residentSlots:  residentSlots,
		transientSlots: transientSlots,
		tanhClamp:      tanhClamp,
		w1Size:         w1Size,
		guSize:         guSize,
		dnSize:         dnSize,
		midStride:      align64Floats(hiddenDim),
		outStride:      align64Floats(dim),
		pGateUp:        fp.gateUp,
		pProj:          p.kernel,
		pSqReLU:        pSq,
		pReduce:        pRed,
		pins:           make(map[unsafe.Pointer]metalPinEntry),
	}

	dev := p.rt.ptr.device
	needW3Split := format == 3 && (w1Size&15) != 0

	s.resGU = make([]unsafe.Pointer, residentSlots)
	s.resDN = make([]unsafe.Pointer, residentSlots)
	s.resGain = make([][3]float32, residentSlots)
	if needW3Split {
		s.resW3 = make([]unsafe.Pointer, residentSlots)
	}
	for i := 0; i < residentSlots; i++ {
		s.resGU[i] = C.mistralSJAlloc(dev, C.ulong(guSize))
		s.resDN[i] = C.mistralSJAlloc(dev, C.ulong(dnSize))
		if needW3Split {
			s.resW3[i] = C.mistralSJAlloc(dev, C.ulong(w1Size))
		}
		if s.resGU[i] == nil || s.resDN[i] == nil || (needW3Split && s.resW3[i] == nil) {
			s.Close()
			return nil, fmt.Errorf("metal split-join: allocate resident slot %d failed", i)
		}
	}

	s.transGU = make([]unsafe.Pointer, transientSlots)
	s.transDN = make([]unsafe.Pointer, transientSlots)
	s.transGain = make([][3]float32, transientSlots)
	if needW3Split {
		s.transW3 = make([]unsafe.Pointer, transientSlots)
	}
	for i := 0; i < transientSlots; i++ {
		s.transGU[i] = C.mistralSJAlloc(dev, C.ulong(guSize))
		s.transDN[i] = C.mistralSJAlloc(dev, C.ulong(dnSize))
		if needW3Split {
			s.transW3[i] = C.mistralSJAlloc(dev, C.ulong(w1Size))
		}
		if s.transGU[i] == nil || s.transDN[i] == nil || (needW3Split && s.transW3[i] == nil) {
			s.Close()
			return nil, fmt.Errorf("metal split-join: allocate transient slot %d failed", i)
		}
	}

	s.dX = C.mistralSJAlloc(dev, C.ulong(max(dim*4, 16)))
	s.dMid = C.mistralSJAlloc(dev, C.ulong(max(topK*s.midStride*4, 16)))
	s.dOut = C.mistralSJAlloc(dev, C.ulong(max(topK*s.outStride*4, 16)))
	s.dFinal = C.mistralSJAlloc(dev, C.ulong(max(dim*4, 16)))
	s.dWeights = C.mistralSJAlloc(dev, C.ulong(max(topK*4, 16)))
	if s.dX == nil || s.dMid == nil || s.dOut == nil || s.dFinal == nil || s.dWeights == nil {
		s.Close()
		return nil, fmt.Errorf("metal split-join: allocate activation buffers failed")
	}
	return s, nil
}

// PinHost allocates a shared Metal unified-memory buffer usable zero-copy by both CPU and GPU.
func (s *MistralMetalSplitJoin) PinHost(n int) (unsafe.Pointer, []byte, error) {
	if s == nil || s.closed || n <= 0 || s.p == nil || s.p.rt == nil {
		return nil, nil, fmt.Errorf("metal split-join: invalid PinHost args")
	}
	buf := C.mistralSJAlloc(s.p.rt.ptr.device, C.ulong(n))
	if buf == nil {
		return nil, nil, fmt.Errorf("metal split-join: PinHost(%d) allocation failed", n)
	}
	ptr := C.mistralSJData(buf)
	if ptr == nil {
		C.mistralSJRelease(buf)
		return nil, nil, fmt.Errorf("metal split-join: PinHost(%d) returned nil contents", n)
	}
	s.pinsMu.Lock()
	s.pins[ptr] = metalPinEntry{buf: buf, size: n}
	s.pinsMu.Unlock()
	return ptr, unsafe.Slice((*byte)(ptr), n), nil
}

// FreeHost releases a unified-memory buffer allocated by PinHost.
func (s *MistralMetalSplitJoin) FreeHost(ptr unsafe.Pointer) {
	if s == nil || ptr == nil {
		return
	}
	s.pinsMu.Lock()
	entry, ok := s.pins[ptr]
	if ok {
		delete(s.pins, ptr)
	}
	s.pinsMu.Unlock()
	if ok {
		C.mistralSJRelease(entry.buf)
	}
}

// SetResidentSlot preloads a resident unified-memory expert slot.
func (s *MistralMetalSplitJoin) SetResidentSlot(slot int, gateUp, down []byte, gain [3]float32) error {
	if s == nil || s.closed {
		return fmt.Errorf("metal split-join: closed")
	}
	if slot < 0 || slot >= s.residentSlots {
		return fmt.Errorf("metal split-join: slot %d out of range [0,%d)", slot, s.residentSlots)
	}
	if len(gateUp) != s.guSize || len(down) != s.dnSize {
		return fmt.Errorf("metal split-join: bad payload sizes gu=%d/%d dn=%d/%d", len(gateUp), s.guSize, len(down), s.dnSize)
	}
	copy(unsafe.Slice((*byte)(C.mistralSJData(s.resGU[slot])), s.guSize), gateUp)
	if s.resW3 != nil {
		copy(unsafe.Slice((*byte)(C.mistralSJData(s.resW3[slot])), s.w1Size), gateUp[s.w1Size:])
	}
	copy(unsafe.Slice((*byte)(C.mistralSJData(s.resDN[slot])), s.dnSize), down)
	s.resGain[slot] = gain
	return nil
}

// ExecutePlanRaw executes all top-K routed experts in a single Metal command buffer
// with zero-copy unified memory and returns the exact router-order weighted sum.
func (s *MistralMetalSplitJoin) ExecutePlanRaw(
	plan moecache.Plan,
	x []float32,
	scale float32,
	guPtrs, dnPtrs []unsafe.Pointer,
	guBytes, dnBytes [][]byte,
	gains [][3]float32,
) ([]float32, error) {
	if s == nil || s.closed {
		return nil, fmt.Errorf("metal split-join: closed")
	}
	if len(x) != s.dim {
		return nil, fmt.Errorf("metal split-join: input len %d != %d", len(x), s.dim)
	}
	if len(plan.Routes) > s.topK {
		return nil, fmt.Errorf("metal split-join: route count %d exceeds topK %d", len(plan.Routes), s.topK)
	}
	if len(plan.Routes) == 0 {
		return make([]float32, s.dim), nil
	}

	s.p.mu.Lock()
	defer s.p.mu.Unlock()
	if s.p.rt == nil {
		return nil, fmt.Errorf("metal split-join: projector closed")
	}

	copy(unsafe.Slice((*float32)(C.mistralSJData(s.dX)), s.dim), x)

	numRoutes := len(plan.Routes)
	ops := make([]C.MistralSJRoutedOp, numRoutes)
	weights := unsafe.Slice((*float32)(C.mistralSJData(s.dWeights)), numRoutes)
	for j, rt := range plan.Routes {
		weights[j] = rt.Weight * scale
	}

	fillOp := func(row int, w1Buf unsafe.Pointer, w1Off uint64, w3Buf unsafe.Pointer, w3Off uint64, dnBuf unsafe.Pointer, dnOff uint64, g [3]float32) {
		ops[row] = C.MistralSJRoutedOp{
			w1:          w1Buf,
			w1Off:       C.ulong(w1Off),
			w3:          w3Buf,
			w3Off:       C.ulong(w3Off),
			dn:          dnBuf,
			dnOff:       C.ulong(dnOff),
			midOff:      C.ulong(row * s.midStride),
			outOff:      C.ulong(row * s.outStride),
			m1:          C.float(g[0]),
			m3:          C.float(g[1]),
			m2:          C.float(g[2]),
			routeWeight: C.float(weights[row]),
		}
	}

	// Resident hits: direct zero-copy MTLBuffer reference.
	for _, h := range plan.Hits {
		if h.Slot < 0 || int(h.Slot) >= s.residentSlots {
			return nil, fmt.Errorf("metal split-join: invalid hit slot %d", h.Slot)
		}
		g := s.resGain[h.Slot]
		w3Buf := s.resGU[h.Slot]
		w3Off := uint64(s.w1Size)
		if s.resW3 != nil {
			w3Buf = s.resW3[h.Slot]
			w3Off = 0
		}
		for _, row := range h.Rows {
			fillOp(row, s.resGU[h.Slot], 0, w3Buf, w3Off, s.resDN[h.Slot], 0, g)
		}
	}

	// Misses: zero-copy directly from pinned MTLBuffer when not admitted and aligned;
	// otherwise copy into resident slot (if admitted) or transient shared slot.
	needW3Split := s.format == 3 && (s.w1Size&15) != 0
	transIdx := 0
	s.pinsMu.Lock()
	for k, m := range plan.Misses {
		var g [3]float32
		if k < len(gains) {
			g = gains[k]
		}
		var guRaw, dnRaw []byte
		if k < len(guBytes) {
			guRaw = guBytes[k]
		}
		if k < len(dnBytes) {
			dnRaw = dnBytes[k]
		}
		var guPtr, dnPtr unsafe.Pointer
		if k < len(guPtrs) {
			guPtr = guPtrs[k]
		}
		if k < len(dnPtrs) {
			dnPtr = dnPtrs[k]
		}

		// Admitted misses always materialize into their resident slot.
		if m.Admit && m.Slot >= 0 && int(m.Slot) < s.residentSlots {
			if len(guRaw) < s.guSize || len(dnRaw) < s.dnSize {
				s.pinsMu.Unlock()
				return nil, fmt.Errorf("metal split-join: missing payload for admitted miss %d", k)
			}
			copy(unsafe.Slice((*byte)(C.mistralSJData(s.resGU[m.Slot])), s.guSize), guRaw[:s.guSize])
			if s.resW3 != nil {
				copy(unsafe.Slice((*byte)(C.mistralSJData(s.resW3[m.Slot])), s.w1Size), guRaw[s.w1Size:s.guSize])
			}
			copy(unsafe.Slice((*byte)(C.mistralSJData(s.resDN[m.Slot])), s.dnSize), dnRaw[:s.dnSize])
			s.resGain[m.Slot] = g
			w3Buf, w3Off := s.resGU[m.Slot], uint64(s.w1Size)
			if s.resW3 != nil {
				w3Buf, w3Off = s.resW3[m.Slot], 0
			}
			for _, row := range m.Rows {
				fillOp(row, s.resGU[m.Slot], 0, w3Buf, w3Off, s.resDN[m.Slot], 0, g)
			}
			continue
		}

		// Fast zero-copy path: if caller pinned the whole contiguous expert in PinHost.
		if pin, ok := s.pins[guPtr]; ok && !needW3Split && pin.size >= s.guSize+s.dnSize && dnPtr == unsafe.Add(guPtr, s.guSize) {
			for _, row := range m.Rows {
				fillOp(row, pin.buf, 0, pin.buf, uint64(s.w1Size), pin.buf, uint64(s.guSize), g)
			}
			continue
		}

		// Transient shared slot fallback.
		if len(guRaw) < s.guSize || len(dnRaw) < s.dnSize {
			s.pinsMu.Unlock()
			return nil, fmt.Errorf("metal split-join: missing payload for transient miss %d", k)
		}
		ti := transIdx % s.transientSlots
		transIdx++
		copy(unsafe.Slice((*byte)(C.mistralSJData(s.transGU[ti])), s.guSize), guRaw[:s.guSize])
		if s.transW3 != nil {
			copy(unsafe.Slice((*byte)(C.mistralSJData(s.transW3[ti])), s.w1Size), guRaw[s.w1Size:s.guSize])
		}
		copy(unsafe.Slice((*byte)(C.mistralSJData(s.transDN[ti])), s.dnSize), dnRaw[:s.dnSize])
		s.transGain[ti] = g
		w3Buf, w3Off := s.transGU[ti], uint64(s.w1Size)
		if s.transW3 != nil {
			w3Buf, w3Off = s.transW3[ti], 0
		}
		for _, row := range m.Rows {
			fillOp(row, s.transGU[ti], 0, w3Buf, w3Off, s.transDN[ti], 0, g)
		}
	}
	s.pinsMu.Unlock()

	rc := C.mistralSJExecute(
		s.p.rt.ptr.queue,
		s.pGateUp.ptr.pipeline,
		s.pProj.ptr.pipeline,
		s.pSqReLU.ptr.pipeline,
		s.pReduce.ptr.pipeline,
		s.dX,
		s.dMid,
		s.dOut,
		s.dFinal,
		s.dWeights,
		&ops[0],
		C.uint(numRoutes),
		C.uint(s.format),
		C.uint(s.dim),
		C.uint(s.hiddenDim),
		C.uint(s.outStride),
		C.float(s.tanhClamp),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal split-join: command buffer execution failed")
	}

	out := make([]float32, s.dim)
	copy(out, unsafe.Slice((*float32)(C.mistralSJData(s.dFinal)), s.dim))
	return out, mistralops.Check(out)
}

// Close releases all shared Metal buffers and auxiliary pipelines.
func (s *MistralMetalSplitJoin) Close() {
	if s == nil || s.closed {
		return
	}
	s.closed = true
	for _, b := range s.resGU {
		C.mistralSJRelease(b)
	}
	for _, b := range s.resW3 {
		C.mistralSJRelease(b)
	}
	for _, b := range s.resDN {
		C.mistralSJRelease(b)
	}
	for _, b := range s.transGU {
		C.mistralSJRelease(b)
	}
	for _, b := range s.transW3 {
		C.mistralSJRelease(b)
	}
	for _, b := range s.transDN {
		C.mistralSJRelease(b)
	}
	for _, b := range []unsafe.Pointer{s.dX, s.dMid, s.dOut, s.dFinal, s.dWeights} {
		C.mistralSJRelease(b)
	}
	s.pinsMu.Lock()
	for _, entry := range s.pins {
		C.mistralSJRelease(entry.buf)
	}
	s.pins = nil
	s.pinsMu.Unlock()
	if s.pSqReLU != nil {
		s.pSqReLU.close()
		s.pSqReLU = nil
	}
	if s.pReduce != nil {
		s.pReduce.close()
		s.pReduce = nil
	}
}
