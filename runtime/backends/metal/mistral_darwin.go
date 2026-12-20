//go:build darwin && cgo

package metal

/*
#cgo CFLAGS: -x objective-c -fobjc-arc
#cgo LDFLAGS: -framework Metal -framework Foundation
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdlib.h>

typedef struct {
 void *pipe, *input, *output;
} MistralBuffers;

static void mistralRelease(void *obj) {
 if (obj) (void)(__bridge_transfer id)obj;
}

static void* mistralArray(void *dev, unsigned long n) {
 @autoreleasepool {
 id<MTLDevice> device = (__bridge id<MTLDevice>)dev;
 return (__bridge_retained void*)[device newBufferWithLength:n options:MTLResourceStorageModeShared];
 }
}
static void* mistralData(void *buf) {
 return [(__bridge id<MTLBuffer>)buf contents];
}
static int mistralRun(void *queue, MistralBuffers m, void *w, unsigned rows, unsigned cols,
 unsigned groups, unsigned format, float gain) {
 @autoreleasepool {
 id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
 id<MTLCommandBuffer> cb = [q commandBuffer];
 id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
 id<MTLComputePipelineState> ps = (__bridge id<MTLComputePipelineState>)m.pipe;
 if (!cb || !e || ps.threadExecutionWidth!=32) return 1;
 [e setComputePipelineState:ps];
 [e setBuffer:(__bridge id<MTLBuffer>)w offset:0 atIndex:0];
 [e setBuffer:(__bridge id<MTLBuffer>)m.input offset:0 atIndex:1];
 [e setBuffer:(__bridge id<MTLBuffer>)m.output offset:0 atIndex:2];
 [e setBytes:&rows length:4 atIndex:3];
 [e setBytes:&cols length:4 atIndex:4];
 [e setBytes:&groups length:4 atIndex:5];
 [e setBytes:&format length:4 atIndex:6];
 [e setBytes:&gain length:4 atIndex:7];
 [e dispatchThreadgroups:MTLSizeMake((rows+3u)/4u,groups,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
 [e endEncoding];
 [cb commit];
 [cb waitUntilCompleted];
 return cb.status!=MTLCommandBufferStatusCompleted;
 }
}
*/
import "C"

import (
	_ "embed"
	"fmt"
	"sync"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/backends/internal/mistralops"
)

//go:embed mistral.metal
var mistralSource string

type mistralArrayBinding struct {
	ptr  unsafe.Pointer
	size int
}

// MistralProjector owns shared Metal buffers for a token decoder.
type MistralProjector struct {
	state   mistralState
	mu      sync.Mutex
	rt      *deviceRuntime
	kernel  *deviceKernel
	buffers C.MistralBuffers
	slots   map[uint64]mistralArrayBinding
	next    uint64
}

func NewMistralProjector(device int) (*MistralProjector, error) {
	if device != 0 {
		return nil, fmt.Errorf("Mistral Metal supports the default device only")
	}
	rt, err := newDeviceRuntime()
	if err != nil {
		return nil, err
	}
	p := &MistralProjector{rt: rt, slots: make(map[uint64]mistralArrayBinding)}
	p.kernel, err = rt.compileKernel(backend.CompiledKernel{Source: mistralSource, Entry: "mistral_project"}, 0)
	if err != nil {
		rt.close()
		return nil, err
	}
	p.buffers.pipe = p.kernel.ptr.pipeline
	p.buffers.input = C.mistralArray(rt.ptr.device, 4<<20)
	p.buffers.output = C.mistralArray(rt.ptr.device, 4<<20)
	if p.buffers.input == nil || p.buffers.output == nil {
		p.Close()
		return nil, fmt.Errorf("Metal: allocate Mistral activation buffers")
	}
	if err := p.initState(); err != nil {
		p.Close()
		return nil, err
	}
	return p, nil
}

func (p *MistralProjector) Upload(data []byte) (uint64, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.rt == nil || len(data) == 0 {
		return 0, fmt.Errorf("Metal: empty payload or closed projector")
	}
	ptr := C.mistralArray(p.rt.ptr.device, C.ulong(len(data)))
	if ptr == nil {
		return 0, fmt.Errorf("Metal: allocate %d bytes for Mistral weights", len(data))
	}
	copy(unsafe.Slice((*byte)(C.mistralData(ptr)), len(data)), data)
	p.next++
	p.slots[p.next] = mistralArrayBinding{ptr, len(data)}
	return p.next, nil
}
func (p *MistralProjector) Replace(id uint64, data []byte) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	b, ok := p.slots[id]
	if !ok || b.size != len(data) {
		return fmt.Errorf("Metal: invalid Mistral allocation")
	}
	copy(unsafe.Slice((*byte)(C.mistralData(b.ptr)), b.size), data)
	return nil
}
func (p *MistralProjector) Free(id uint64) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	b, ok := p.slots[id]
	if !ok {
		return fmt.Errorf("Metal: unknown Mistral allocation")
	}
	C.mistralRelease(b.ptr)
	delete(p.slots, id)
	return nil
}
func (p *MistralProjector) MatVec(id uint64, format, rows, cols, groups int, gain float32, x []float32) ([]float32, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	b, ok := p.slots[id]
	if !ok {
		return nil, fmt.Errorf("Metal: unknown Mistral allocation")
	}
	if err := mistralops.Validate(b.size, format, rows, cols, groups, gain, len(x)); err != nil {
		return nil, err
	}
	copy(unsafe.Slice((*float32)(C.mistralData(p.buffers.input)), len(x)), x)
	if C.mistralRun(p.rt.ptr.queue, p.buffers, b.ptr, C.uint(rows), C.uint(cols), C.uint(groups), C.uint(format), C.float(gain)) != 0 {
		return nil, fmt.Errorf("Metal: Mistral projection failed")
	}
	out := append([]float32(nil), unsafe.Slice((*float32)(C.mistralData(p.buffers.output)), rows*groups)...)
	return out, mistralops.Check(out)
}
func (p *MistralProjector) Close() error {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.rt == nil {
		return nil
	}
	p.closeState()
	for _, b := range p.slots {
		C.mistralRelease(b.ptr)
	}
	p.slots = nil
	C.mistralRelease(p.buffers.input)
	C.mistralRelease(p.buffers.output)
	p.kernel.close()
	p.rt.close()
	p.rt = nil
	return nil
}
