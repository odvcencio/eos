//go:build darwin && cgo

package metal

/*
#cgo CFLAGS: -x objective-c -fobjc-arc
#cgo LDFLAGS: -framework Metal -framework Foundation
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static void* mistralFastData(void *buf) {
    return [(__bridge id<MTLBuffer>)buf contents];
}

static int mistralRunGateUp(void *queue, void *pipe, void *input, void *output,
                            void *w1, void *w3, unsigned rows, unsigned cols,
                            unsigned format, float m1, float m3) {
    @autoreleasepool {
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        id<MTLComputePipelineState> ps = (__bridge id<MTLComputePipelineState>)pipe;
        if (!cb || !e || ps.threadExecutionWidth != 32) return 1;
        [e setComputePipelineState:ps];
        [e setBuffer:(__bridge id<MTLBuffer>)w1 offset:0 atIndex:0];
        [e setBuffer:(__bridge id<MTLBuffer>)w3 offset:0 atIndex:1];
        [e setBuffer:(__bridge id<MTLBuffer>)input offset:0 atIndex:2];
        [e setBuffer:(__bridge id<MTLBuffer>)output offset:0 atIndex:3];
        [e setBytes:&rows length:4 atIndex:4];
        [e setBytes:&cols length:4 atIndex:5];
        [e setBytes:&format length:4 atIndex:6];
        [e setBytes:&m1 length:4 atIndex:7];
        [e setBytes:&m3 length:4 atIndex:8];
        [e dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return cb.status != MTLCommandBufferStatusCompleted;
    }
}

static int mistralRunGEMM(void *queue, void *pipe, void *input, void *output,
                          void *w, unsigned rows, unsigned cols, unsigned batch,
                          unsigned format, float gain) {
    @autoreleasepool {
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        id<MTLComputePipelineState> ps = (__bridge id<MTLComputePipelineState>)pipe;
        if (!cb || !e || ps.threadExecutionWidth != 32) return 1;
        [e setComputePipelineState:ps];
        [e setBuffer:(__bridge id<MTLBuffer>)w offset:0 atIndex:0];
        [e setBuffer:(__bridge id<MTLBuffer>)input offset:0 atIndex:1];
        [e setBuffer:(__bridge id<MTLBuffer>)output offset:0 atIndex:2];
        [e setBytes:&rows length:4 atIndex:3];
        [e setBytes:&cols length:4 atIndex:4];
        [e setBytes:&batch length:4 atIndex:5];
        [e setBytes:&format length:4 atIndex:6];
        [e setBytes:&gain length:4 atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(rows, (batch + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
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
)

type mistralFastMetalPipes struct {
	gateUp *deviceKernel
	gemm   *deviceKernel
}

var (
	mistralFastMetalMu    sync.Mutex
	mistralFastMetalCache = map[*MistralProjector]*mistralFastMetalPipes{}
)

func (p *MistralProjector) fastMetalPipesLocked() (*mistralFastMetalPipes, error) {
	mistralFastMetalMu.Lock()
	defer mistralFastMetalMu.Unlock()
	if fp, ok := mistralFastMetalCache[p]; ok {
		return fp, nil
	}
	gu, err := p.rt.compileKernel(backend.CompiledKernel{Source: mistralSource, Entry: "mistral_gate_up_swiglu"}, 0)
	if err != nil {
		return nil, err
	}
	gm, err := p.rt.compileKernel(backend.CompiledKernel{Source: mistralSource, Entry: "mistral_gemm"}, 0)
	if err != nil {
		gu.close()
		return nil, err
	}
	fp := &mistralFastMetalPipes{gateUp: gu, gemm: gm}
	mistralFastMetalCache[p] = fp
	return fp, nil
}

// GateUpSwiGLU computes silu(W1 @ x) * (W3 @ x) in one Metal dispatch reading x once.
func (p *MistralProjector) GateUpSwiGLU(h1, h3 uint64, format, rows, cols int, m1, m3 float32, x []float32) ([]float32, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	b1, ok1 := p.slots[h1]
	b3, ok3 := p.slots[h3]
	if !ok1 || !ok3 {
		return nil, fmt.Errorf("Metal: unknown Mistral allocation")
	}
	if err := mistralops.Validate(b1.size, format, rows, cols, 1, m1, len(x)); err != nil {
		return nil, err
	}
	if err := mistralops.Validate(b3.size, format, rows, cols, 1, m3, len(x)); err != nil {
		return nil, err
	}
	if format != 3 {
		m1, m3 = 1, 1
	}
	if len(x)*4 > 4<<20 || rows*4 > 4<<20 {
		return nil, fmt.Errorf("Metal: Mistral GateUpSwiGLU exceeds scratch buffer")
	}
	fp, err := p.fastMetalPipesLocked()
	if err != nil {
		return nil, err
	}
	copy(unsafe.Slice((*float32)(C.mistralFastData(p.buffers.input)), len(x)), x)
	if C.mistralRunGateUp(p.rt.ptr.queue, fp.gateUp.ptr.pipeline, p.buffers.input, p.buffers.output,
		b1.ptr, b3.ptr, C.uint(rows), C.uint(cols), C.uint(format), C.float(m1), C.float(m3)) != 0 {
		return nil, fmt.Errorf("Metal: Mistral GateUpSwiGLU failed")
	}
	out := append([]float32(nil), unsafe.Slice((*float32)(C.mistralFastData(p.buffers.output)), rows)...)
	return out, mistralops.Check(out)
}

// MatMul computes Y[batch, rows] = X[batch, cols] @ W^T reusing each weight row across up to 8 tokens.
func (p *MistralProjector) MatMul(h uint64, format, rows, cols, batch int, multiplier float32, x []float32) ([]float32, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	b, ok := p.slots[h]
	if !ok {
		return nil, fmt.Errorf("Metal: unknown Mistral allocation")
	}
	if batch <= 0 || len(x) != batch*cols {
		return nil, fmt.Errorf("Metal: invalid Mistral batch shape")
	}
	if err := mistralops.Validate(b.size, format, rows, cols, 1, multiplier, cols); err != nil {
		return nil, err
	}
	if format != 3 {
		multiplier = 1
	}
	if len(x)*4 > 4<<20 || batch*rows*4 > 4<<20 {
		return nil, fmt.Errorf("Metal: Mistral MatMul exceeds scratch buffer")
	}
	fp, err := p.fastMetalPipesLocked()
	if err != nil {
		return nil, err
	}
	copy(unsafe.Slice((*float32)(C.mistralFastData(p.buffers.input)), len(x)), x)
	if C.mistralRunGEMM(p.rt.ptr.queue, fp.gemm.ptr.pipeline, p.buffers.input, p.buffers.output,
		b.ptr, C.uint(rows), C.uint(cols), C.uint(batch), C.uint(format), C.float(multiplier)) != 0 {
		return nil, fmt.Errorf("Metal: Mistral MatMul failed")
	}
	out := append([]float32(nil), unsafe.Slice((*float32)(C.mistralFastData(p.buffers.output)), batch*rows)...)
	return out, mistralops.Check(out)
}
