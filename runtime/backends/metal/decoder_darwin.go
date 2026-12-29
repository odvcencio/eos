//go:build darwin && cgo

package metal

/*
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdlib.h>
#include <string.h>
#include "../internal/portable/dispatch.h"

typedef struct {
    void *device, *queue, *pipeline, *rows, *prefill, *elements, *norm, *attention, *readback;
    void *last_pipeline; // borrowed from the retained pipelines above
} eos_metal_decoder;

typedef struct {
    void *weights, *scratch, *kv;
} eos_metal_group;

static char *decoder_error(NSError *err, const char *fallback) {
    return strdup(err ? err.localizedDescription.UTF8String : fallback);
}

static id<MTLComputePipelineState> decoder_kuda_pipeline(id<MTLDevice> device,
        id<MTLLibrary> lib, NSString *name, NSUInteger threads) {
    NSError *error = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) return nil;
    id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
    if (!pipeline || pipeline.threadExecutionWidth != 32 || pipeline.maxTotalThreadsPerThreadgroup < threads) return nil;
    return pipeline;
}

static eos_metal_decoder *eos_metal_decoder_create(const char *source, const char *kudaSource, char **err) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) {
            *err = decoder_error(nil, "no Metal command queue");
            return NULL;
        }
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:[NSString stringWithUTF8String:source] options:nil error:&error];
        id<MTLFunction> fn = [lib newFunctionWithName:@"eos_decoder"];
        if (!fn) {
            *err = decoder_error(error, "missing Metal decoder kernel");
            return NULL;
        }
        id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
        if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup < 64) {
            *err = decoder_error(error, "unsupported Metal decoder pipeline");
            return NULL;
        }
        id<MTLComputePipelineState> rows = nil, prefill = nil, elements = nil, norm = nil, attention = nil;
        if (kudaSource && pipeline.threadExecutionWidth == 32) {
            NSError *kudaError = nil;
            id<MTLLibrary> kudaLib = [device newLibraryWithSource:[NSString stringWithUTF8String:kudaSource] options:nil error:&kudaError];
            if (kudaLib) {
                rows = decoder_kuda_pipeline(device, kudaLib, @"kd_metal_rows", 128);
                prefill = decoder_kuda_pipeline(device, kudaLib, @"kd_metal_prefill", 128);
                elements = decoder_kuda_pipeline(device, kudaLib, @"kd_metal_elements", 64);
                norm = decoder_kuda_pipeline(device, kudaLib, @"kd_metal_norm_kv", 32);
                attention = decoder_kuda_pipeline(device, kudaLib, @"kd_metal_attention", 256);
            }
        }
        eos_metal_decoder *decoder = calloc(1, sizeof(*decoder));
        if (!decoder) {
            *err = decoder_error(nil, "allocate Metal decoder context");
            return NULL;
        }
        decoder->device = (__bridge_retained void *)device;
        decoder->queue = (__bridge_retained void *)queue;
        decoder->pipeline = (__bridge_retained void *)pipeline;
        decoder->rows = (__bridge_retained void *)rows;
        decoder->norm = (__bridge_retained void *)norm;
        decoder->prefill = (__bridge_retained void *)prefill;
        decoder->elements = (__bridge_retained void *)elements;
        decoder->attention = (__bridge_retained void *)attention;
        return decoder;
    }
}

static void eos_metal_decoder_release(void *object) {
    if (object) (void)CFBridgingRelease(object);
}

static void eos_metal_decoder_close(eos_metal_decoder *decoder) {
    eos_metal_decoder_release(decoder->readback);
    eos_metal_decoder_release(decoder->attention);
    eos_metal_decoder_release(decoder->norm);
    eos_metal_decoder_release(decoder->prefill);
    eos_metal_decoder_release(decoder->elements);
    eos_metal_decoder_release(decoder->rows);
    eos_metal_decoder_release(decoder->pipeline);
    eos_metal_decoder_release(decoder->queue);
    eos_metal_decoder_release(decoder->device);
    free(decoder);
}

static void *eos_metal_decoder_buffer(eos_metal_decoder *decoder, size_t size, const void *data) {
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)decoder->device;
        id<MTLBuffer> buffer = data ? [device newBufferWithBytes:data length:size options:MTLResourceStorageModeShared]
                                    : [device newBufferWithLength:size options:MTLResourceStorageModePrivate];
        return (__bridge_retained void *)buffer;
    }
}

static int eos_metal_decoder_execute(eos_metal_decoder *decoder, const eos_metal_group *groups,
                                    const eos_decoder_dispatch *commands, size_t count,
                                    size_t offset, size_t size, float *out, char **err) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)decoder->queue;
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> compute = [command computeCommandEncoder];
        if (!compute) {
            *err = decoder_error(nil, "create Metal decoder command encoder");
            return 1;
        }
        void *active = NULL;
        uint32_t lastSet = UINT32_MAX;
        for (size_t i = 0; i < count; ++i) {
            const eos_decoder_dispatch *step = &commands[i];
            const eos_decoder_params *p = &step->params;
            void *next = decoder->pipeline;
            uint32_t groupsX = step->x, groupsZ = 1, threads = 64;
            // Op numbers follow the shared portable decoder schedule.
            if (decoder->rows && p->op == 1 && (p->format == 1 || p->format == 2)
                    && p->group_size == 64 && p->width > 0 && p->width % 64 == 0) {
                next = p->c > 1 ? decoder->prefill : decoder->rows;
                if (p->c > 1) groupsZ = (p->c + 3) / 4;
                groupsX = (step->x + 3) / 4;
                threads = 128;
            } else if (decoder->elements && (p->op == 0 || p->op == 6 || p->op == 7 || p->op == 8)) {
                next = decoder->elements;
            } else if ((decoder->norm && p->op == 2 && !p->b) || p->op == 9) {
                next = decoder->norm;
                threads = 32;
            } else if (p->op == 10) {
                next = decoder->attention;
                threads = 256;
            }
            if (!next) {
                [compute endEncoding];
                *err = decoder_error(nil, "missing fused Metal decoder pipeline");
                return 1;
            }
            if (active != next) {
                [compute setComputePipelineState:(__bridge id<MTLComputePipelineState>)next];
                active = next;
            }
            if (step->set != lastSet) {
                const eos_metal_group *group = &groups[step->set];
                [compute setBuffer:(__bridge id<MTLBuffer>)group->weights offset:0 atIndex:0];
                [compute setBuffer:(__bridge id<MTLBuffer>)group->scratch offset:0 atIndex:1];
                [compute setBuffer:(__bridge id<MTLBuffer>)group->kv offset:0 atIndex:2];
                lastSet = step->set;
            }
            [compute setBytes:&step->params length:sizeof(step->params) atIndex:3];
            [compute dispatchThreadgroups:MTLSizeMake(groupsX, step->y, groupsZ)
                   threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            if (i+1 < count) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [compute endEncoding];
        // Record the final pipeline once per command buffer for dispatch checks.
        decoder->last_pipeline = active;
        id<MTLBuffer> readback = (__bridge id<MTLBuffer>)decoder->readback;
        if (size > 0) {
            if (readback.length < size) {
                id<MTLDevice> device = (__bridge id<MTLDevice>)decoder->device;
                readback = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
                if (!readback) {
                    *err = decoder_error(nil, "allocate Metal decoder readback");
                    return 1;
                }
                eos_metal_decoder_release(decoder->readback);
                decoder->readback = (__bridge_retained void *)readback;
            }
            id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
            if (!blit) {
                *err = decoder_error(nil, "create Metal decoder readback encoder");
                return 1;
            }
            [blit copyFromBuffer:(__bridge id<MTLBuffer>)groups[0].scratch sourceOffset:offset
                        toBuffer:readback destinationOffset:0 size:size];
            [blit endEncoding];
        }
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) {
            *err = decoder_error(command.error, "execute Metal decoder command buffer");
            return 1;
        }
        if (size > 0) memcpy(out, readback.contents, size);
        return 0;
    }
}
*/
import "C"

import (
	_ "embed"
	"fmt"
	"os"
	"unsafe"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/backends/internal/portable"
)

//go:embed decoder.metal
var decoderSource string

//go:embed kuda_rows.metal
var kudaRowsSource string

//go:embed kuda_decoder.metal
var kudaDecoderSource string

type decoderDevice struct{ native *C.eos_metal_decoder }
type decoderBuffer struct{ ptr unsafe.Pointer }

func init() {
	backend.RegisterPortableDecoder(eosartifact.BackendMetal, newDecoder)
}

func newDecoder(cfg backend.FastDecoderConfig, embed backend.FastDecoderLinearWeight, layers []backend.FastDecoderLayerWeights, norm []float32, head backend.FastDecoderLinearWeight) (backend.PortableDecoder, error) {
	device, err := newDecoderDevice(os.Getenv("EOS_KUDA") == "all")
	if err != nil {
		return nil, err
	}
	return portable.New(device, cfg, embed, layers, norm, head)
}

func newDecoderDevice(useKuda bool) (*decoderDevice, error) {
	source := C.CString(decoderSource)
	defer C.free(unsafe.Pointer(source))
	var kudaSource *C.char
	if useKuda {
		kudaSource = C.CString(decoderSource + "\n" + kudaRowsSource + "\n" + kudaDecoderSource)
		defer C.free(unsafe.Pointer(kudaSource))
	}
	var failure *C.char
	native := C.eos_metal_decoder_create(source, kudaSource, &failure)
	if native == nil {
		return nil, metalDecoderError(failure)
	}
	return &decoderDevice{native}, nil
}

func metalDecoderError(failure *C.char) error {
	defer C.free(unsafe.Pointer(failure))
	return fmt.Errorf("Metal decoder: %s", C.GoString(failure))
}

func (d *decoderDevice) SupportsFusedAttention(headDim int) bool {
	return d.native.norm != nil && d.native.attention != nil && (headDim == 64 || headDim == 128)
}

func (d *decoderDevice) SupportsPackedPrefill() bool {
	return d.native.rows != nil && d.native.prefill != nil && d.native.elements != nil
}

func (d *decoderDevice) Upload(data []byte) (portable.Buffer, error) {
	return d.alloc(len(data), unsafe.Pointer(unsafe.SliceData(data)))
}

func (d *decoderDevice) Allocate(size int) (portable.Buffer, error) {
	return d.alloc(size, nil)
}

func (d *decoderDevice) alloc(size int, data unsafe.Pointer) (portable.Buffer, error) {
	ptr := C.eos_metal_decoder_buffer(d.native, C.size_t(size), data)
	if ptr == nil {
		return nil, fmt.Errorf("Metal decoder could not allocate %d bytes", size)
	}
	return &decoderBuffer{ptr}, nil
}

func (b *decoderBuffer) Close() { C.eos_metal_decoder_release(b.ptr) }
func (d *decoderDevice) Close() { C.eos_metal_decoder_close(d.native) }

func (d *decoderDevice) Execute(groups []portable.Group, commands []portable.Dispatch, outputOffset uint32, out []float32) error {
	sets := make([]C.eos_metal_group, len(groups))
	for i, group := range groups {
		sets[i] = C.eos_metal_group{weights: group.Weights.(*decoderBuffer).ptr,
			scratch: group.Scratch.(*decoderBuffer).ptr, kv: group.KV.(*decoderBuffer).ptr}
	}
	var failure *C.char
	if C.eos_metal_decoder_execute(d.native, unsafe.SliceData(sets), (*C.eos_decoder_dispatch)(unsafe.Pointer(unsafe.SliceData(commands))), C.size_t(len(commands)),
		C.size_t(outputOffset)*4, C.size_t(len(out))*4, (*C.float)(unsafe.Pointer(unsafe.SliceData(out))), &failure) != 0 {
		return metalDecoderError(failure)
	}
	return nil
}
