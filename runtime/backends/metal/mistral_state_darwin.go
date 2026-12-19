//go:build darwin && cgo

package metal

/*
#cgo CFLAGS: -x objective-c -fobjc-arc
#cgo LDFLAGS: -framework Metal -framework Foundation
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

typedef struct {
    unsigned heads, dim, extra, count, sparse, splits;
    float scale;
} MistralAttentionParams;

typedef struct {
    unsigned heads, keyDim, valueDim, steps, reset;
} MistralDeltaParams;

static void *mistralStateAlloc(void *dev, size_t bytes, int delta) {
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)dev;
        if (bytes > device.maxBufferLength) return NULL;
        MTLResourceOptions mode = delta ? MTLResourceStorageModePrivate : MTLResourceStorageModeShared;
        return (__bridge_retained void *)[device newBufferWithLength:bytes options:mode];
    }
}

static void mistralStateFree(void *buf) {
    (void)(__bridge_transfer id)buf;
}

static void *mistralStateData(void *buf) {
    return [(__bridge id<MTLBuffer>)buf contents];
}

static int mistralStateRun(void *queue, void *pipeline, void *merge, void *input,
                           void *output, void *state, void *args, size_t size,
                           unsigned width, unsigned heads) {
    @autoreleasepool {
        id<MTLComputePipelineState> ps = (__bridge id<MTLComputePipelineState>)pipeline;
        id<MTLComputePipelineState> reduce = (__bridge id<MTLComputePipelineState>)merge;
        if (ps.threadExecutionWidth != 32 ||
            (reduce && (reduce.threadExecutionWidth != 32 || reduce.maxTotalThreadsPerThreadgroup < 256))) return 1;

        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        if (!e) return 1;
        [e setComputePipelineState:ps];
        [e setBuffer:(__bridge id<MTLBuffer>)input offset:0 atIndex:0];
        [e setBuffer:(__bridge id<MTLBuffer>)output offset:0 atIndex:1];
        [e setBuffer:(__bridge id<MTLBuffer>)state offset:0 atIndex:2];
        [e setBytes:args length:size atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(width,heads,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [e endEncoding];

        // Split attention reuses the consumed query buffer for the final result.
        if (reduce) {
            e = [cb computeCommandEncoder];
            if (!e) return 1;
            [e setComputePipelineState:reduce];
            [e setBuffer:(__bridge id<MTLBuffer>)output offset:0 atIndex:0];
            [e setBuffer:(__bridge id<MTLBuffer>)input offset:0 atIndex:1];
            [e setBytes:args length:size atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(heads,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [e endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        return cb.status != MTLCommandBufferStatusCompleted;
    }
}
*/
import "C"

import (
	_ "embed"
	"fmt"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/backends/internal/mistralops"
)

//go:embed mistral_state.metal
var mistralStateSource string

type mistralState struct {
	attention, merge, delta *deviceKernel
	layers                  map[int]*mistralLayer
}

type mistralLayerShape struct {
	heads, dim, extra, capacity int // attention
	keyDim, valueDim, steps     int // delta uses heads and these fields
}

type mistralLayer struct {
	shape     mistralLayerShape
	buffer    unsafe.Pointer
	next      int
	cacheRows int // allocated KV rows, independent of the logical prefix length
	bytes     int // requested allocation size, excluding driver overhead
}

// MistralStateBytes reports current allocation sizes, including spare KV rows.
func (p *MistralProjector) MistralStateBytes() (kv, recurrent uint64) {
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, l := range p.state.layers {
		if l.shape.steps == 0 {
			kv += uint64(l.bytes)
		} else {
			recurrent += uint64(l.bytes)
		}
	}
	return kv, recurrent
}

func (p *MistralProjector) initState() error {
	p.state.layers = make(map[int]*mistralLayer)
	for _, k := range []struct {
		name string
		dst  **deviceKernel
	}{
		{"mistral_attention", &p.state.attention},
		{"mistral_attention_merge", &p.state.merge},
		{"mistral_delta", &p.state.delta},
	} {
		kernel, err := p.rt.compileKernel(backend.CompiledKernel{Source: mistralStateSource, Entry: k.name}, 0)
		if err != nil {
			return err
		}
		*k.dst = kernel
	}
	return nil
}

func (p *MistralProjector) closeState() {
	for _, l := range p.state.layers {
		C.mistralStateFree(l.buffer)
	}
	for _, k := range []*deviceKernel{p.state.attention, p.state.merge, p.state.delta} {
		if k != nil {
			k.close()
		}
	}
	p.state = mistralState{}
}

func mistralCacheRows(rows, need, capacity int) int {
	if need <= rows {
		return rows
	}
	return min(capacity, max(128, need, rows+rows/2))
}

// A cache can discard a suffix by overwriting it. Delta state has no history,
// so only a complete reset can rewind it. For attention, stride counts FP32
// words in one KV row. Delta has no KV rows and passes zero.
func (p *MistralProjector) stateLayer(layer, pos int, shape mistralLayerShape, stride int) (*mistralLayer, error) {
	if p.rt == nil {
		return nil, fmt.Errorf("Metal: closed Mistral projector")
	}
	l := p.state.layers[layer]
	if l == nil {
		if pos != 0 {
			return nil, fmt.Errorf("Metal: Mistral layer %d must start at position 0", layer)
		}
		l = &mistralLayer{shape: shape}
	}
	if l.shape != shape {
		return nil, fmt.Errorf("Metal: Mistral layer %d changed shape", layer)
	}
	if pos != 0 && (pos > l.next || shape.steps != 0 && pos != l.next) {
		return nil, fmt.Errorf("Metal: invalid position %d for Mistral layer %d at %d", pos, layer, l.next)
	}
	if shape.steps != 0 {
		if l.buffer == nil {
			bytes := shape.heads * shape.keyDim * shape.valueDim * 4
			l.buffer = C.mistralStateAlloc(p.rt.ptr.device, C.size_t(bytes), 1)
			if l.buffer == nil {
				return nil, fmt.Errorf("Metal: allocate %d bytes for Mistral delta layer %d", bytes, layer)
			}
			l.bytes = bytes
			p.state.layers[layer] = l
		}
		return l, nil
	}

	rows := mistralCacheRows(l.cacheRows, pos+1, shape.capacity)
	if rows == l.cacheRows {
		return l, nil
	}
	bytes := rows * stride * 4
	buf := C.mistralStateAlloc(p.rt.ptr.device, C.size_t(bytes), 0)
	if buf == nil {
		return nil, fmt.Errorf("Metal: allocate %d bytes for Mistral attention layer %d", bytes, layer)
	}
	if l.buffer != nil {
		// All dispatches wait under p.mu. Copy the live prefix directly between
		// shared buffers only after the replacement allocation succeeds.
		n := l.next * stride * 4
		copy(unsafe.Slice((*byte)(C.mistralStateData(buf)), n),
			unsafe.Slice((*byte)(C.mistralStateData(l.buffer)), n))
		C.mistralStateFree(l.buffer)
	}
	l.buffer, l.cacheRows, l.bytes = buf, rows, bytes
	p.state.layers[layer] = l
	return l, nil
}

func (p *MistralProjector) runState(l *mistralLayer, pos int, kernel *deviceKernel, merge unsafe.Pointer, args unsafe.Pointer, size uintptr, width, n int) ([]float32, error) {
	// A failed command may have overwritten state. Require pos=0 on retry.
	l.next = 0
	if C.mistralStateRun(p.rt.ptr.queue, kernel.ptr.pipeline, merge, p.buffers.input, p.buffers.output, l.buffer, args, C.size_t(size), C.uint(width), C.uint(l.shape.heads)) != 0 {
		return nil, fmt.Errorf("Metal: Mistral state dispatch failed")
	}
	result := p.buffers.output
	if merge != nil {
		result = p.buffers.input
	}
	out := append([]float32(nil), unsafe.Slice((*float32)(C.mistralStateData(result)), n)...)
	if err := mistralops.Check(out); err != nil {
		return nil, err
	}
	l.next = pos + 1
	return out, nil
}

// Attention appends one KV row and returns the attention output for every
// query head. A nil position list selects the whole prefix through pos.
func (p *MistralProjector) Attention(layer, pos, capacity, heads, dim, extra int, scale float32, q, k, v []float32, positions []int) ([]float32, error) {
	if err := mistralops.ValidateAttention(layer, pos, capacity, heads, dim, extra, scale, q, k, v, positions); err != nil {
		return nil, err
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	stride := dim + extra
	if extra == 0 {
		stride += dim
	}
	shape := mistralLayerShape{heads: heads, dim: dim, extra: extra, capacity: capacity}
	l, err := p.stateLayer(layer, pos, shape, stride)
	if err != nil {
		return nil, err
	}
	row := unsafe.Slice((*float32)(unsafe.Add(C.mistralStateData(l.buffer), pos*stride*4)), stride)
	copy(row, k)
	if extra == 0 {
		copy(row[dim:], v)
	}

	input := C.mistralStateData(p.buffers.input)
	copy(unsafe.Slice((*float32)(input), len(q)), q)
	count := pos + 1
	args := C.MistralAttentionParams{heads: C.uint(heads), dim: C.uint(dim), extra: C.uint(extra), scale: C.float(scale)}
	if positions != nil {
		count = len(positions)
		args.sparse = 1
		indices := unsafe.Slice((*uint32)(unsafe.Add(input, len(q)*4)), count)
		for i, t := range positions {
			indices[i] = uint32(t)
		}
	}

	// Each partial stores its maximum, normalizer and dim weighted sums.
	// Very wide queries can skip the scratch buffer by taking one split.
	splits := max(1, min(128, (count+15)/16, mistralops.StateWorkspace/(heads*(dim+2))))
	args.count, args.splits = C.uint(count), C.uint(splits)
	var merge unsafe.Pointer
	if splits > 1 {
		merge = p.state.merge.ptr.pipeline
	}
	return p.runState(l, pos, p.state.attention, merge, unsafe.Pointer(&args), unsafe.Sizeof(args), splits, heads*dim)
}

// Delta applies decay once, performs the step-major gated updates, then
// returns q^T S / sqrt(keyDim). The full FP32 matrix stays in private memory.
func (p *MistralProjector) Delta(layer, pos, heads, keyDim, valueDim, steps int, q, k, v, beta, decay []float32) ([]float32, error) {
	if err := mistralops.ValidateDelta(layer, pos, heads, keyDim, valueDim, steps, q, k, v, beta, decay); err != nil {
		return nil, err
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	shape := mistralLayerShape{heads: heads, keyDim: keyDim, valueDim: valueDim, steps: steps}
	l, err := p.stateLayer(layer, pos, shape, 0)
	if err != nil {
		return nil, err
	}
	input := unsafe.Slice((*float32)(C.mistralStateData(p.buffers.input)), mistralops.StateWorkspace)
	for _, x := range [][]float32{q, k, v, beta, decay} {
		input = input[copy(input, x):]
	}
	args := C.MistralDeltaParams{heads: C.uint(heads), keyDim: C.uint(keyDim), valueDim: C.uint(valueDim), steps: C.uint(steps)}
	if pos == 0 {
		args.reset = 1
	}
	return p.runState(l, pos, p.state.delta, nil, unsafe.Pointer(&args), unsafe.Sizeof(args), valueDim, heads*valueDim)
}
