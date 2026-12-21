//go:build darwin && cgo

package metal

/*
#cgo CFLAGS: -x objective-c -fobjc-arc
#cgo LDFLAGS: -framework Foundation -framework Metal -framework MetalPerformanceShaders
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <dispatch/dispatch.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
	void* device;
	void* queue;
} EosMetalRuntime;

typedef struct {
	void* pipeline;
} EosMetalKernel;

static char* manta_dup_cstr(const char* s) {
	if (s == NULL) {
		return NULL;
	}
	size_t n = strlen(s) + 1;
	char* out = (char*)malloc(n);
	if (out == NULL) {
		return NULL;
	}
	memcpy(out, s, n);
	return out;
}

static char* manta_dup_format(const char* prefix, const char* value) {
	if (prefix == NULL) prefix = "error";
	if (value == NULL) value = "unknown";
	size_t n = strlen(prefix) + strlen(value) + 3;
	char* out = (char*)malloc(n);
	if (out == NULL) {
		return NULL;
	}
	snprintf(out, n, "%s: %s", prefix, value);
	return out;
}

static char* manta_dup_ns_error(const char* prefix, NSError* error) {
	if (error == nil) {
		return manta_dup_format(prefix, "unknown");
	}
	NSString* desc = [error localizedDescription];
	return manta_dup_format(prefix, [desc UTF8String]);
}

static int eosMetalRuntimeCreate(EosMetalRuntime** out, char** err) {
	@autoreleasepool {
		id<MTLDevice> device = MTLCreateSystemDefaultDevice();
		if (device == nil) {
			*err = manta_dup_format("MTLCreateSystemDefaultDevice", "no Metal device");
			return 1;
		}
		id<MTLCommandQueue> queue = [device newCommandQueue];
		if (queue == nil) {
			*err = manta_dup_format("newCommandQueue", "failed");
			return 1;
		}
		EosMetalRuntime* rt = (EosMetalRuntime*)malloc(sizeof(EosMetalRuntime));
		if (rt == NULL) {
			*err = manta_dup_format("malloc", "failed to allocate runtime");
			return 1;
		}
		rt->device = (__bridge_retained void*)device;
		rt->queue = (__bridge_retained void*)queue;
		*out = rt;
		return 0;
	}
}

static void eosMetalRuntimeDestroy(EosMetalRuntime* rt) {
	if (rt == NULL) {
		return;
	}
	if (rt->device != NULL) {
		(void)(__bridge_transfer id)rt->device;
	}
	if (rt->queue != NULL) {
		(void)(__bridge_transfer id)rt->queue;
	}
	free(rt);
}

static int eosMetalCompileKernel(EosMetalRuntime* rt, const char* src, const char* entry, EosMetalKernel** out, char** err) {
	@autoreleasepool {
		id<MTLDevice> device = (__bridge id<MTLDevice>)rt->device;
		NSString* source = [NSString stringWithUTF8String:src];
		NSString* entryName = [NSString stringWithUTF8String:entry];
		if (source == nil || entryName == nil) {
			*err = manta_dup_format("NSString", "invalid UTF-8");
			return 1;
		}
		NSError* nsErr = nil;
		id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&nsErr];
		if (library == nil) {
			*err = manta_dup_ns_error("newLibraryWithSource", nsErr);
			return 1;
		}
		id<MTLFunction> function = [library newFunctionWithName:entryName];
		if (function == nil) {
			*err = manta_dup_format("newFunctionWithName", "entry not found");
			return 1;
		}
		id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&nsErr];
		if (pipeline == nil) {
			*err = manta_dup_ns_error("newComputePipelineStateWithFunction", nsErr);
			return 1;
		}
		EosMetalKernel* kernel = (EosMetalKernel*)malloc(sizeof(EosMetalKernel));
		if (kernel == NULL) {
			*err = manta_dup_format("malloc", "failed to allocate kernel");
			return 1;
		}
		kernel->pipeline = (__bridge_retained void*)pipeline;
		*out = kernel;
		return 0;
	}
}

static int eosMetalLoadKernelBinary(EosMetalRuntime* rt, const void* data, size_t size, const char* entry, EosMetalKernel** out, char** err) {
	@autoreleasepool {
		if (rt == NULL || data == NULL || size == 0 || entry == NULL || out == NULL) {
			*err = manta_dup_format("newLibraryWithData", "invalid offline metallib image");
			return 1;
		}
		id<MTLDevice> device = (__bridge id<MTLDevice>)rt->device;
		NSString* entryName = [NSString stringWithUTF8String:entry];
		dispatch_data_t image = dispatch_data_create(data, size, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
		NSError* nsErr = nil;
		id<MTLLibrary> library = [device newLibraryWithData:image error:&nsErr];
		if (library == nil) {
			*err = manta_dup_ns_error("newLibraryWithData", nsErr);
			return 1;
		}
		id<MTLFunction> function = [library newFunctionWithName:entryName];
		if (function == nil) {
			*err = manta_dup_format("newFunctionWithName(offline)", "entry not found");
			return 1;
		}
		id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&nsErr];
		if (pipeline == nil) {
			*err = manta_dup_ns_error("newComputePipelineStateWithFunction(offline)", nsErr);
			return 1;
		}
		EosMetalKernel* kernel = (EosMetalKernel*)malloc(sizeof(EosMetalKernel));
		if (kernel == NULL) {
			*err = manta_dup_format("malloc", "failed to allocate offline kernel");
			return 1;
		}
		kernel->pipeline = (__bridge_retained void*)pipeline;
		*out = kernel;
		return 0;
	}
}

static void eosMetalKernelDestroy(EosMetalKernel* kernel) {
	if (kernel == NULL) {
		return;
	}
	if (kernel->pipeline != NULL) {
		(void)(__bridge_transfer id)kernel->pipeline;
	}
	free(kernel);
}

static int eosMetalLaunchRowWise(EosMetalRuntime* rt, EosMetalKernel* kernel, const float* in0, float* out0, int rows, int cols, int seqLen, int threadgroupSize, int warpPerRow, char** err) {
	@autoreleasepool {
		id<MTLDevice> device = (__bridge id<MTLDevice>)rt->device;
		id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)rt->queue;
		id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)kernel->pipeline;
		NSUInteger elements = (NSUInteger)rows * (NSUInteger)cols;
		NSUInteger bytes = elements * sizeof(float);
		id<MTLBuffer> inBuf = [device newBufferWithBytes:in0 length:bytes options:MTLResourceStorageModeShared];
		id<MTLBuffer> outBuf = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
		id<MTLBuffer> rowsBuf = [device newBufferWithBytes:&rows length:sizeof(int) options:MTLResourceStorageModeShared];
		id<MTLBuffer> colsBuf = [device newBufferWithBytes:&cols length:sizeof(int) options:MTLResourceStorageModeShared];
		if (inBuf == nil || outBuf == nil || rowsBuf == nil || colsBuf == nil) {
			*err = manta_dup_format("newBuffer", "failed");
			return 1;
		}
		id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
		id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
		if (commandBuffer == nil || encoder == nil) {
			*err = manta_dup_format("commandBuffer", "failed");
			return 1;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inBuf offset:0 atIndex:0];
		[encoder setBuffer:outBuf offset:0 atIndex:1];
		[encoder setBuffer:rowsBuf offset:0 atIndex:2];
		[encoder setBuffer:colsBuf offset:0 atIndex:3];
		if (seqLen > 0) [encoder setBytes:&seqLen length:sizeof(int) atIndex:4];
		NSUInteger tg = threadgroupSize > 0 ? (NSUInteger)threadgroupSize : 1;
		NSUInteger maxTG = pipeline.maxTotalThreadsPerThreadgroup;
		if (tg > maxTG) {
			tg = maxTG;
		}
		NSUInteger totalThreads = (NSUInteger)rows;
		if (warpPerRow) {
			if (tg < 32 || (tg % 32) != 0) {
				tg = 128;
			}
			if (tg > maxTG) {
				tg = (maxTG / 32) * 32;
			}
			if (tg < 32) {
				tg = 32;
			}
			totalThreads = (NSUInteger)rows * 32;
		}
		MTLSize grid = MTLSizeMake(totalThreads, 1, 1);
		MTLSize group = MTLSizeMake(tg, 1, 1);
		[encoder dispatchThreads:grid threadsPerThreadgroup:group];
		[encoder endEncoding];
		[commandBuffer commit];
		[commandBuffer waitUntilCompleted];
		if (commandBuffer.error != nil) {
			*err = manta_dup_ns_error("commandBuffer", commandBuffer.error);
			return 1;
		}
		memcpy(out0, [outBuf contents], bytes);
		return 0;
	}
}

static int eosMetalLaunchElementWise(EosMetalRuntime* rt, EosMetalKernel* kernel, const float* lhs, const float* rhs, float* out0, int elements, int threadgroupSize, char** err) {
	@autoreleasepool {
		id<MTLDevice> device = (__bridge id<MTLDevice>)rt->device;
		id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)rt->queue;
		id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)kernel->pipeline;
		NSUInteger bytes = (NSUInteger)elements * sizeof(float);
		id<MTLBuffer> lhsBuf = [device newBufferWithBytes:lhs length:bytes options:MTLResourceStorageModeShared];
		id<MTLBuffer> rhsBuf = [device newBufferWithBytes:rhs length:bytes options:MTLResourceStorageModeShared];
		id<MTLBuffer> outBuf = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
		id<MTLBuffer> elementsBuf = [device newBufferWithBytes:&elements length:sizeof(int) options:MTLResourceStorageModeShared];
		if (lhsBuf == nil || rhsBuf == nil || outBuf == nil || elementsBuf == nil) {
			*err = manta_dup_format("newBuffer", "failed");
			return 1;
		}
		id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
		id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
		if (commandBuffer == nil || encoder == nil) {
			*err = manta_dup_format("commandBuffer", "failed");
			return 1;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:lhsBuf offset:0 atIndex:0];
		[encoder setBuffer:rhsBuf offset:0 atIndex:1];
		[encoder setBuffer:outBuf offset:0 atIndex:2];
		[encoder setBuffer:elementsBuf offset:0 atIndex:3];
		NSUInteger tg = threadgroupSize > 0 ? (NSUInteger)threadgroupSize : 1;
		if (tg > pipeline.maxTotalThreadsPerThreadgroup) {
			tg = pipeline.maxTotalThreadsPerThreadgroup;
		}
		MTLSize grid = MTLSizeMake((NSUInteger)elements, 1, 1);
		MTLSize group = MTLSizeMake(tg, 1, 1);
		[encoder dispatchThreads:grid threadsPerThreadgroup:group];
		[encoder endEncoding];
		[commandBuffer commit];
		[commandBuffer waitUntilCompleted];
		if (commandBuffer.error != nil) {
			*err = manta_dup_ns_error("commandBuffer", commandBuffer.error);
			return 1;
		}
		memcpy(out0, [outBuf contents], bytes);
		return 0;
	}
}

static int eosMetalLaunchUnary(EosMetalRuntime* rt, EosMetalKernel* kernel, const float* in0, float* out0, int elements, int threadgroupSize, char** err) {
	@autoreleasepool {
		id<MTLDevice> device = (__bridge id<MTLDevice>)rt->device;
		id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)rt->queue;
		id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)kernel->pipeline;
		NSUInteger bytes = (NSUInteger)elements * sizeof(float);
		id<MTLBuffer> inBuf = [device newBufferWithBytes:in0 length:bytes options:MTLResourceStorageModeShared];
		id<MTLBuffer> outBuf = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
		id<MTLBuffer> elementsBuf = [device newBufferWithBytes:&elements length:sizeof(int) options:MTLResourceStorageModeShared];
		if (inBuf == nil || outBuf == nil || elementsBuf == nil) {
			*err = manta_dup_format("newBuffer", "failed");
			return 1;
		}
		id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
		id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
		if (commandBuffer == nil || encoder == nil) {
			*err = manta_dup_format("commandBuffer", "failed");
			return 1;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inBuf offset:0 atIndex:0];
		[encoder setBuffer:outBuf offset:0 atIndex:1];
		[encoder setBuffer:elementsBuf offset:0 atIndex:2];
		NSUInteger tg = threadgroupSize > 0 ? (NSUInteger)threadgroupSize : 1;
		if (tg > pipeline.maxTotalThreadsPerThreadgroup) {
			tg = pipeline.maxTotalThreadsPerThreadgroup;
		}
		MTLSize grid = MTLSizeMake((NSUInteger)elements, 1, 1);
		MTLSize group = MTLSizeMake(tg, 1, 1);
		[encoder dispatchThreads:grid threadsPerThreadgroup:group];
		[encoder endEncoding];
		[commandBuffer commit];
		[commandBuffer waitUntilCompleted];
		if (commandBuffer.error != nil) {
			*err = manta_dup_ns_error("commandBuffer", commandBuffer.error);
			return 1;
		}
		memcpy(out0, [outBuf contents], bytes);
		return 0;
	}
}

static int eosMetalLaunchScore(EosMetalRuntime* rt, EosMetalKernel* kernel, const float* query, const float* docs, float* out0, int rows, int cols, int threadgroupSize, int warpPerRow, char** err) {
	@autoreleasepool {
		id<MTLDevice> device = (__bridge id<MTLDevice>)rt->device;
		id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)rt->queue;
		id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)kernel->pipeline;
		NSUInteger queryBytes = (NSUInteger)cols * sizeof(float);
		NSUInteger docsBytes = (NSUInteger)rows * (NSUInteger)cols * sizeof(float);
		NSUInteger outBytes = (NSUInteger)rows * sizeof(float);
		id<MTLBuffer> queryBuf = [device newBufferWithBytes:query length:queryBytes options:MTLResourceStorageModeShared];
		id<MTLBuffer> docsBuf = [device newBufferWithBytes:docs length:docsBytes options:MTLResourceStorageModeShared];
		id<MTLBuffer> outBuf = [device newBufferWithLength:outBytes options:MTLResourceStorageModeShared];
		id<MTLBuffer> rowsBuf = [device newBufferWithBytes:&rows length:sizeof(int) options:MTLResourceStorageModeShared];
		id<MTLBuffer> colsBuf = [device newBufferWithBytes:&cols length:sizeof(int) options:MTLResourceStorageModeShared];
		if (queryBuf == nil || docsBuf == nil || outBuf == nil || rowsBuf == nil || colsBuf == nil) {
			*err = manta_dup_format("newBuffer", "failed");
			return 1;
		}
		id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
		id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
		if (commandBuffer == nil || encoder == nil) {
			*err = manta_dup_format("commandBuffer", "failed");
			return 1;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:queryBuf offset:0 atIndex:0];
		[encoder setBuffer:docsBuf offset:0 atIndex:1];
		[encoder setBuffer:outBuf offset:0 atIndex:2];
		[encoder setBuffer:rowsBuf offset:0 atIndex:3];
		[encoder setBuffer:colsBuf offset:0 atIndex:4];
		NSUInteger tg = threadgroupSize > 0 ? (NSUInteger)threadgroupSize : 1;
		NSUInteger maxTG = pipeline.maxTotalThreadsPerThreadgroup;
		if (tg > maxTG) {
			tg = maxTG;
		}
		NSUInteger totalThreads = (NSUInteger)rows;
		if (warpPerRow) {
			if (tg < 32 || (tg % 32) != 0) {
				tg = 128;
			}
			if (tg > maxTG) {
				tg = (maxTG / 32) * 32;
			}
			if (tg < 32) {
				tg = 32;
			}
			totalThreads = (NSUInteger)rows * 32;
		}
		MTLSize grid = MTLSizeMake(totalThreads, 1, 1);
		MTLSize group = MTLSizeMake(tg, 1, 1);
		[encoder dispatchThreads:grid threadsPerThreadgroup:group];
		[encoder endEncoding];
		[commandBuffer commit];
		[commandBuffer waitUntilCompleted];
		if (commandBuffer.error != nil) {
			*err = manta_dup_ns_error("commandBuffer", commandBuffer.error);
			return 1;
		}
		memcpy(out0, [outBuf contents], outBytes);
		return 0;
	}
}

static void* eosMetalRetainBuffer(EosMetalRuntime* rt, const float* data, size_t bytes) {
	@autoreleasepool {
		id<MTLDevice> device = (__bridge id<MTLDevice>)rt->device;
		id<MTLBuffer> buffer = [device newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
		return buffer == nil ? NULL : (void*)CFBridgingRetain(buffer);
	}
}

static void eosMetalReleaseBuffer(void* buffer) {
	if (buffer != NULL) CFRelease(buffer);
}

static int eosMetalMatMulMPS(EosMetalRuntime* rt, const float* lhs, const float* rhs, void* residentLeft, void* residentRight, float* out0, int lhsRows, int lhsCols, int rhsRows, int rhsCols, int transposeLeft, int transposeRight, float alpha, char** err) {
	@autoreleasepool {
		id<MTLDevice> device = (__bridge id<MTLDevice>)rt->device;
		id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)rt->queue;
		NSUInteger lhsBytes = (NSUInteger)lhsRows * (NSUInteger)lhsCols * sizeof(float);
		NSUInteger rhsBytes = (NSUInteger)rhsRows * (NSUInteger)rhsCols * sizeof(float);
		NSUInteger rows = transposeLeft ? (NSUInteger)lhsCols : (NSUInteger)lhsRows;
		NSUInteger inner = transposeLeft ? (NSUInteger)lhsRows : (NSUInteger)lhsCols;
		NSUInteger rhsInner = transposeRight ? (NSUInteger)rhsCols : (NSUInteger)rhsRows;
		NSUInteger cols = transposeRight ? (NSUInteger)rhsRows : (NSUInteger)rhsCols;
		if (inner != rhsInner) {
			*err = manta_dup_format("MPSMatrixMultiplication", "shape mismatch");
			return 1;
		}
		NSUInteger outBytes = (NSUInteger)rows * (NSUInteger)cols * sizeof(float);
		id<MTLBuffer> lhsBuf = residentLeft ? (__bridge id<MTLBuffer>)residentLeft : [device newBufferWithBytes:lhs length:lhsBytes options:MTLResourceStorageModeShared];
		id<MTLBuffer> rhsBuf = residentRight ? (__bridge id<MTLBuffer>)residentRight : [device newBufferWithBytes:rhs length:rhsBytes options:MTLResourceStorageModeShared];
		id<MTLBuffer> outBuf = [device newBufferWithLength:outBytes options:MTLResourceStorageModeShared];
		if (lhsBuf == nil || rhsBuf == nil || outBuf == nil) {
			*err = manta_dup_format("newBuffer", "failed");
			return 1;
		}
		id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
		if (commandBuffer == nil) {
			*err = manta_dup_format("commandBuffer", "failed");
			return 1;
		}
		MPSMatrixDescriptor* lhsDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)lhsRows
		                                                                     columns:(NSUInteger)lhsCols
		                                                                    rowBytes:(NSUInteger)lhsCols * sizeof(float)
		                                                                    dataType:MPSDataTypeFloat32];
		MPSMatrixDescriptor* rhsDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)rhsRows
		                                                                     columns:(NSUInteger)rhsCols
		                                                                    rowBytes:(NSUInteger)rhsCols * sizeof(float)
		                                                                    dataType:MPSDataTypeFloat32];
		MPSMatrixDescriptor* outDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:rows
		                                                                     columns:cols
		                                                                    rowBytes:cols * sizeof(float)
		                                                                    dataType:MPSDataTypeFloat32];
		if (lhsDesc == nil || rhsDesc == nil || outDesc == nil) {
			*err = manta_dup_format("MPSMatrixDescriptor", "failed");
			return 1;
		}
		MPSMatrix* lhsMatrix = [[MPSMatrix alloc] initWithBuffer:lhsBuf descriptor:lhsDesc];
		MPSMatrix* rhsMatrix = [[MPSMatrix alloc] initWithBuffer:rhsBuf descriptor:rhsDesc];
		MPSMatrix* outMatrix = [[MPSMatrix alloc] initWithBuffer:outBuf descriptor:outDesc];
		if (lhsMatrix == nil || rhsMatrix == nil || outMatrix == nil) {
			*err = manta_dup_format("MPSMatrix", "failed");
			return 1;
		}
		MPSMatrixMultiplication* op = [[MPSMatrixMultiplication alloc] initWithDevice:device
		                                                                        transposeLeft:transposeLeft ? YES : NO
		                                                                       transposeRight:transposeRight ? YES : NO
		                                                                           resultRows:rows
		                                                                        resultColumns:cols
		                                                                      interiorColumns:inner
		                                                                                  alpha:alpha
		                                                                                   beta:0.0];
		if (op == nil) {
			*err = manta_dup_format("MPSMatrixMultiplication", "failed");
			return 1;
		}
		[op encodeToCommandBuffer:commandBuffer leftMatrix:lhsMatrix rightMatrix:rhsMatrix resultMatrix:outMatrix];
		[commandBuffer commit];
		[commandBuffer waitUntilCompleted];
		if (commandBuffer.error != nil) {
			*err = manta_dup_ns_error("commandBuffer", commandBuffer.error);
			return 1;
		}
		memcpy(out0, [outBuf contents], outBytes);
		return 0;
	}
}

static void eosMetalFreeCString(char* s) {
	if (s != NULL) {
		free(s);
	}
}
*/
import "C"

import (
	"errors"
	"fmt"
	"strings"
	"unsafe"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
)

type deviceRuntime struct {
	ptr *C.EosMetalRuntime
}

type deviceKernel struct {
	ptr       *C.EosMetalKernel
	shapeKind metalShapeKind
}

func (k *deviceKernel) close() {
	C.eosMetalKernelDestroy(k.ptr)
	k.ptr = nil
}

type metalShapeKind int

const (
	metalShapeUnsupported metalShapeKind = iota
	metalShapeRowWise
	metalShapeElementWiseBinary
	metalShapeElementWiseUnary
	metalShapeRowScore
)

func newDeviceRuntime() (*deviceRuntime, error) {
	var rt *C.EosMetalRuntime
	var errStr *C.char
	if C.eosMetalRuntimeCreate(&rt, &errStr) != 0 {
		return nil, cStringError(errStr)
	}
	return &deviceRuntime{ptr: rt}, nil
}

func (rt *deviceRuntime) close() {
	if rt == nil || rt.ptr == nil {
		return
	}
	C.eosMetalRuntimeDestroy(rt.ptr)
	rt.ptr = nil
}

func (rt *deviceRuntime) attachDeviceExecution(prog *backend.NativeKernelProgram, kernel eosartifact.Kernel) error {
	shapeKind := classifyMetalKernel(kernel)
	if shapeKind == metalShapeUnsupported {
		prog.LaunchConfig["device_execution"] = false
		prog.LaunchConfig["execution_mode"] = "host_fallback"
		return nil
	}
	if kernel.Body[0].Op == "rope" && !strings.Contains(prog.Compiled.Source, "seq_len [[buffer(4)]]") {
		prog.LaunchConfig["device_execution"] = false
		prog.LaunchConfig["execution_mode"] = "host_fallback"
		prog.LaunchConfig["fallback_reason"] = "stale_rope_abi"
		return nil
	}
	deviceKernel, err := rt.compileKernel(prog.Compiled, shapeKind)
	if err != nil {
		return err
	}
	prog.LaunchConfig["device_execution"] = true
	prog.LaunchConfig["execution_mode"] = "metal_device"
	prog.LaunchConfig["launch_compiler"] = compiledMetalKernelCompiler(prog.Compiled)
	prog.Run = func(inputs []*backend.Tensor) ([]*backend.Tensor, error) {
		return rt.runKernel(deviceKernel, kernel, prog, inputs)
	}
	return nil
}

func (rt *deviceRuntime) compileKernel(compiled backend.CompiledKernel, shapeKind metalShapeKind) (*deviceKernel, error) {
	entry := C.CString(compiled.Entry)
	defer C.free(unsafe.Pointer(entry))

	var kernel *C.EosMetalKernel
	var errStr *C.char
	var rc C.int
	if compiled.Binary != nil && compiled.Binary.Format == "metallib" && len(compiled.Binary.Data) > 0 {
		image := C.CBytes(compiled.Binary.Data)
		defer C.free(image)
		rc = C.eosMetalLoadKernelBinary(rt.ptr, image, C.size_t(len(compiled.Binary.Data)), entry, &kernel, &errStr)
	} else {
		src := C.CString(compiled.Source)
		defer C.free(unsafe.Pointer(src))
		rc = C.eosMetalCompileKernel(rt.ptr, src, entry, &kernel, &errStr)
	}
	if rc != 0 {
		return nil, cStringError(errStr)
	}
	return &deviceKernel{ptr: kernel, shapeKind: shapeKind}, nil
}

func compiledMetalKernelCompiler(compiled backend.CompiledKernel) string {
	if compiled.Binary != nil && compiled.Binary.Format == "metallib" {
		return "offline_metallib"
	}
	return "metal_runtime"
}

func (rt *deviceRuntime) runKernel(deviceKernel *deviceKernel, kernel eosartifact.Kernel, prog *backend.NativeKernelProgram, inputs []*backend.Tensor) ([]*backend.Tensor, error) {
	switch deviceKernel.shapeKind {
	case metalShapeRowWise:
		return rt.runRowWiseKernel(deviceKernel, kernel, prog, inputs)
	case metalShapeElementWiseBinary:
		return rt.runElementWiseKernel(deviceKernel, kernel, prog, inputs)
	case metalShapeElementWiseUnary:
		return rt.runUnaryKernel(deviceKernel, kernel, prog, inputs)
	case metalShapeRowScore:
		return rt.runScoreKernel(deviceKernel, kernel, prog, inputs)
	default:
		return prog.Run(inputs)
	}
}

func (rt *deviceRuntime) runRowWiseKernel(deviceKernel *deviceKernel, kernel eosartifact.Kernel, prog *backend.NativeKernelProgram, inputs []*backend.Tensor) ([]*backend.Tensor, error) {
	if len(inputs) != 1 {
		return nil, fmt.Errorf("kernel %q expected 1 input for row-wise launch, got %d", kernel.Name, len(inputs))
	}
	in := inputs[0]
	if in == nil || (len(in.Shape) != 2 && len(in.Shape) != 3) {
		return nil, fmt.Errorf("kernel %q expected rank-2 or rank-3 input", kernel.Name)
	}
	outShape := append([]int(nil), in.Shape...)
	rows := in.Shape[0]
	cols := in.Shape[len(in.Shape)-1]
	if len(in.Shape) == 3 {
		rows = in.Shape[0] * in.Shape[1]
	}
	outHost := make([]float32, rows*cols)
	tg := C.int(firstIntValue(prog.LaunchConfig["launch_threadgroup_size"], 128))
	var inPtr *C.float
	var outPtr *C.float
	if len(in.F32) > 0 {
		inPtr = (*C.float)(unsafe.Pointer(&in.F32[0]))
	}
	if len(outHost) > 0 {
		outPtr = (*C.float)(unsafe.Pointer(&outHost[0]))
	}
	seqLen := 0
	if kernel.Body[0].Op == "rope" {
		seqLen = in.Shape[len(in.Shape)-2]
	}
	warpPerRow := C.int(0)
	if strings.Contains(prog.Compiled.Source, "/* eos:warp_per_row */") {
		warpPerRow = 1
	}
	var errStr *C.char
	if C.eosMetalLaunchRowWise(rt.ptr, deviceKernel.ptr, inPtr, outPtr, C.int(rows), C.int(cols), C.int(seqLen), tg, warpPerRow, &errStr) != 0 {
		return nil, cStringError(errStr)
	}
	return []*backend.Tensor{newOutputTensor(kernel, outShape, outHost)}, nil
}

func (rt *deviceRuntime) runElementWiseKernel(deviceKernel *deviceKernel, kernel eosartifact.Kernel, prog *backend.NativeKernelProgram, inputs []*backend.Tensor) ([]*backend.Tensor, error) {
	if len(inputs) != 2 {
		return nil, fmt.Errorf("kernel %q expected 2 inputs for element-wise launch, got %d", kernel.Name, len(inputs))
	}
	lhs := inputs[0]
	rhs := inputs[1]
	if lhs == nil || rhs == nil || !lhs.EqualShape(rhs) {
		return nil, fmt.Errorf("kernel %q expected matching input shapes", kernel.Name)
	}
	elements := lhs.Elements()
	outHost := make([]float32, elements)
	tg := C.int(firstIntValue(prog.LaunchConfig["launch_threadgroup_size"], 128))
	var lhsPtr, rhsPtr, outPtr *C.float
	if len(lhs.F32) > 0 {
		lhsPtr = (*C.float)(unsafe.Pointer(&lhs.F32[0]))
	}
	if len(rhs.F32) > 0 {
		rhsPtr = (*C.float)(unsafe.Pointer(&rhs.F32[0]))
	}
	if len(outHost) > 0 {
		outPtr = (*C.float)(unsafe.Pointer(&outHost[0]))
	}
	var errStr *C.char
	if C.eosMetalLaunchElementWise(rt.ptr, deviceKernel.ptr, lhsPtr, rhsPtr, outPtr, C.int(elements), tg, &errStr) != 0 {
		return nil, cStringError(errStr)
	}
	return []*backend.Tensor{newOutputTensor(kernel, append([]int(nil), lhs.Shape...), outHost)}, nil
}

func (rt *deviceRuntime) runUnaryKernel(deviceKernel *deviceKernel, kernel eosartifact.Kernel, prog *backend.NativeKernelProgram, inputs []*backend.Tensor) ([]*backend.Tensor, error) {
	if len(inputs) != 1 {
		return nil, fmt.Errorf("kernel %q expected 1 input for unary launch, got %d", kernel.Name, len(inputs))
	}
	in := inputs[0]
	if in == nil {
		return nil, fmt.Errorf("kernel %q expected non-nil input", kernel.Name)
	}
	elements := in.Elements()
	outHost := make([]float32, elements)
	tg := C.int(firstIntValue(prog.LaunchConfig["launch_threadgroup_size"], 128))
	var inPtr, outPtr *C.float
	if len(in.F32) > 0 {
		inPtr = (*C.float)(unsafe.Pointer(&in.F32[0]))
	}
	if len(outHost) > 0 {
		outPtr = (*C.float)(unsafe.Pointer(&outHost[0]))
	}
	var errStr *C.char
	if C.eosMetalLaunchUnary(rt.ptr, deviceKernel.ptr, inPtr, outPtr, C.int(elements), tg, &errStr) != 0 {
		return nil, cStringError(errStr)
	}
	return []*backend.Tensor{newOutputTensor(kernel, append([]int(nil), in.Shape...), outHost)}, nil
}

func (rt *deviceRuntime) runScoreKernel(deviceKernel *deviceKernel, kernel eosartifact.Kernel, prog *backend.NativeKernelProgram, inputs []*backend.Tensor) ([]*backend.Tensor, error) {
	if len(inputs) != 2 {
		return nil, fmt.Errorf("kernel %q expected 2 inputs for score launch, got %d", kernel.Name, len(inputs))
	}
	query := inputs[0]
	docs := inputs[1]
	if query == nil || docs == nil || len(query.Shape) != 1 || len(docs.Shape) != 2 || query.Shape[0] != docs.Shape[1] {
		return nil, fmt.Errorf("kernel %q expected query rank-1 and docs rank-2 inputs", kernel.Name)
	}
	rows := docs.Shape[0]
	cols := docs.Shape[1]
	outHost := make([]float32, rows)
	tg := C.int(firstIntValue(prog.LaunchConfig["launch_threadgroup_size"], 128))
	var queryPtr, docsPtr, outPtr *C.float
	if len(query.F32) > 0 {
		queryPtr = (*C.float)(unsafe.Pointer(&query.F32[0]))
	}
	if len(docs.F32) > 0 {
		docsPtr = (*C.float)(unsafe.Pointer(&docs.F32[0]))
	}
	if len(outHost) > 0 {
		outPtr = (*C.float)(unsafe.Pointer(&outHost[0]))
	}
	warpPerRow := C.int(0)
	if strings.Contains(prog.Compiled.Source, "/* eos:warp_per_row */") {
		warpPerRow = 1
	}
	var errStr *C.char
	if C.eosMetalLaunchScore(rt.ptr, deviceKernel.ptr, queryPtr, docsPtr, outPtr, C.int(rows), C.int(cols), tg, warpPerRow, &errStr) != 0 {
		return nil, cStringError(errStr)
	}
	return []*backend.Tensor{newOutputTensor(kernel, []int{rows}, outHost)}, nil
}

func classifyMetalKernel(kernel eosartifact.Kernel) metalShapeKind {
	switch kernel.DirectKernelOp() {
	case "normalize", "rmsnorm", "layernorm", "softmax", "rope":
		return metalShapeRowWise
	case "binary_add", "binary_sub", "binary_mul", "binary_div":
		return metalShapeElementWiseBinary
	case "dequant", "gelu":
		return metalShapeElementWiseUnary
	case "dot", "cosine", "l2_distance":
		return metalShapeRowScore
	default:
		return metalShapeUnsupported
	}
}

func newOutputTensor(kernel eosartifact.Kernel, shape []int, data []float32) *backend.Tensor {
	dtype := "f16"
	if len(kernel.Outputs) > 0 && kernel.Outputs[0].Type.Tensor != nil && kernel.Outputs[0].Type.Tensor.DType != "" {
		dtype = kernel.Outputs[0].Type.Tensor.DType
	}
	switch dtype {
	case "f32":
		return &backend.Tensor{DType: "f32", Shape: append([]int(nil), shape...), F32: data}
	default:
		return &backend.Tensor{DType: "f16", Shape: append([]int(nil), shape...), F32: data}
	}
}

func cStringError(value *C.char) error {
	if value == nil {
		return fmt.Errorf("metal error")
	}
	defer C.eosMetalFreeCString(value)
	return errors.New(C.GoString(value))
}

func (rt *deviceRuntime) runMatMulWithTranspose(inputs []*backend.Tensor, outputType eosartifact.ValueType, transposeLeft, transposeRight bool) (backend.StepDispatchResult, error) {
	return rt.runMatMulWithBuffers(inputs, outputType, transposeLeft, transposeRight, nil, nil, 1)
}

type residentMatMulBuffer struct{ ptr unsafe.Pointer }

func (rt *deviceRuntime) bindMatMulBuffer(data []float32) (*residentMatMulBuffer, error) {
	ptr := C.eosMetalRetainBuffer(rt.ptr, (*C.float)(unsafe.Pointer(unsafe.SliceData(data))), C.size_t(len(data))*4)
	if ptr == nil {
		return nil, fmt.Errorf("allocate resident Metal buffer of %d bytes", len(data)*4)
	}
	return &residentMatMulBuffer{ptr: ptr}, nil
}

func (b *residentMatMulBuffer) close() {
	if b != nil {
		C.eosMetalReleaseBuffer(b.ptr)
	}
}

func (rt *deviceRuntime) runMatMulWithBuffers(inputs []*backend.Tensor, outputType eosartifact.ValueType, transposeLeft, transposeRight bool, boundLeft, boundRight *residentMatMulBuffer, scale float32) (backend.StepDispatchResult, error) {
	if len(inputs) != 2 {
		return backend.StepDispatchResult{}, fmt.Errorf("matmul expects 2 inputs, got %d", len(inputs))
	}
	batches, rows, inner, cols, rhsBatched, outShape, err := matmulLayout(inputs[0], inputs[1])
	if transposeLeft || transposeRight {
		batches, rows, inner, cols, rhsBatched, outShape, err = matmulLayoutWithTranspose(inputs[0], inputs[1], transposeLeft, transposeRight)
	}
	if err != nil {
		return backend.StepDispatchResult{}, err
	}
	for i, resident := range []*residentMatMulBuffer{boundLeft, boundRight} {
		if resident == nil {
			if err := validateMatrixData(inputs[i]); err != nil {
				return backend.StepDispatchResult{}, err
			}
		}
	}
	compiled := metalBuiltinMatMulCompiledKernel()
	outHost := make([]float32, batches*rows*cols)
	submissions := 1
	if !rhsBatched {
		var lhsPtr, rhsPtr, outPtr *C.float
		if len(inputs[0].F32) > 0 {
			lhsPtr = (*C.float)(unsafe.Pointer(&inputs[0].F32[0]))
		}
		if len(inputs[1].F32) > 0 {
			rhsPtr = (*C.float)(unsafe.Pointer(&inputs[1].F32[0]))
		}
		if len(outHost) > 0 {
			outPtr = (*C.float)(unsafe.Pointer(&outHost[0]))
		}
		var errStr *C.char
		lhsRows, lhsCols := batches*rows, inner
		rhsRows, rhsCols := inner, cols
		if transposeLeft || transposeRight {
			lhsRows, lhsCols = matrixShape(inputs[0])
			rhsRows, rhsCols = matrixShape(inputs[1])
		}
		var residentLeft, residentRight unsafe.Pointer
		if boundLeft != nil {
			residentLeft = boundLeft.ptr
		}
		if boundRight != nil {
			residentRight = boundRight.ptr
		}
		if C.eosMetalMatMulMPS(rt.ptr, lhsPtr, rhsPtr, residentLeft, residentRight, outPtr, C.int(lhsRows), C.int(lhsCols), C.int(rhsRows), C.int(rhsCols), boolToCInt(transposeLeft), boolToCInt(transposeRight), C.float(scale), &errStr) != 0 {
			return backend.StepDispatchResult{}, cStringError(errStr)
		}
	} else {
		submissions = batches
		lhsRows, lhsCols := rows, inner
		rhsRows, rhsCols := inner, cols
		if transposeLeft || transposeRight {
			lhsRows, lhsCols = matrixShape(inputs[0])
			rhsRows, rhsCols = matrixShape(inputs[1])
		}
		lhsStride := lhsRows * lhsCols
		rhsStride := rhsRows * rhsCols
		outStride := rows * cols
		for b := 0; b < batches; b++ {
			lhsSlice := inputs[0].F32[b*lhsStride : (b+1)*lhsStride]
			rhsSlice := inputs[1].F32[b*rhsStride : (b+1)*rhsStride]
			outSlice := outHost[b*outStride : (b+1)*outStride]
			var lhsPtr, rhsPtr, outPtr *C.float
			if len(lhsSlice) > 0 {
				lhsPtr = (*C.float)(unsafe.Pointer(&lhsSlice[0]))
			}
			if len(rhsSlice) > 0 {
				rhsPtr = (*C.float)(unsafe.Pointer(&rhsSlice[0]))
			}
			if len(outSlice) > 0 {
				outPtr = (*C.float)(unsafe.Pointer(&outSlice[0]))
			}
			var errStr *C.char
			if C.eosMetalMatMulMPS(rt.ptr, lhsPtr, rhsPtr, nil, nil, outPtr, C.int(lhsRows), C.int(lhsCols), C.int(rhsRows), C.int(rhsCols), boolToCInt(transposeLeft), boolToCInt(transposeRight), C.float(scale), &errStr) != 0 {
				return backend.StepDispatchResult{}, cStringError(errStr)
			}
		}
	}
	return backend.StepDispatchResult{
		Outputs:      []*backend.Tensor{newStepOutputTensor(outputType, outShape, outHost)},
		VariantEntry: compiled.Entry,
		SourceHash:   compiled.SourceHash,
		Metadata: map[string]any{
			"dispatch_mode":    "backend_native",
			"execution_mode":   "metal_device",
			"device_execution": true,
			"launch_api":       "MPSMatrixMultiplication",
			"launch_compiler":  "metal_performance_shaders",
			"backend_library":  "MetalPerformanceShaders",
			"output_scale":     scale,
			"upload_bytes":     (int64(len(inputs[0].F32)) + int64(len(inputs[1].F32))) * 4,
			"download_bytes":   int64(len(outHost)) * 4,
			"sync_count":       submissions,
			"transpose_left":   transposeLeft,
			"transpose_right":  transposeRight,
		},
	}, nil
}

func metalBuiltinMatMulCompiledKernel() backend.CompiledKernel {
	return backend.CompiledKernel{
		Name:       "__builtin_matmul",
		Backend:    eosartifact.BackendMetal,
		Entry:      "mps_matrix_multiplication",
		Source:     "library:mps_matrix_multiplication",
		SourceHash: "library:mps_matrix_multiplication",
		Meta: map[string]string{
			"library":      "MetalPerformanceShaders",
			"vector_width": "backend_selected",
			"memory":       "device_local",
		},
	}
}

func matmulLayout(lhs, rhs *backend.Tensor) (batches, rows, inner, cols int, rhsBatched bool, outShape []int, err error) {
	if lhs == nil || rhs == nil {
		return 0, 0, 0, 0, false, nil, fmt.Errorf("nil matmul input")
	}
	switch len(lhs.Shape) {
	case 2:
		if len(rhs.Shape) != 2 {
			return 0, 0, 0, 0, false, nil, fmt.Errorf("matmul rank-2 lhs requires rank-2 rhs tensor")
		}
		cols = rhs.Shape[1]
		if lhs.Shape[1] != rhs.Shape[0] {
			return 0, 0, 0, 0, false, nil, fmt.Errorf("matmul mismatch %v x %v", lhs.Shape, rhs.Shape)
		}
		return 1, lhs.Shape[0], lhs.Shape[1], cols, false, []int{lhs.Shape[0], rhs.Shape[1]}, nil
	case 3:
		switch len(rhs.Shape) {
		case 2:
			cols = rhs.Shape[1]
			if lhs.Shape[2] != rhs.Shape[0] {
				return 0, 0, 0, 0, false, nil, fmt.Errorf("matmul mismatch %v x %v", lhs.Shape, rhs.Shape)
			}
			return lhs.Shape[0], lhs.Shape[1], lhs.Shape[2], cols, false, []int{lhs.Shape[0], lhs.Shape[1], rhs.Shape[1]}, nil
		case 3:
			cols = rhs.Shape[2]
			if lhs.Shape[0] != rhs.Shape[0] || lhs.Shape[2] != rhs.Shape[1] {
				return 0, 0, 0, 0, false, nil, fmt.Errorf("matmul mismatch %v x %v", lhs.Shape, rhs.Shape)
			}
			return lhs.Shape[0], lhs.Shape[1], lhs.Shape[2], cols, true, []int{lhs.Shape[0], lhs.Shape[1], rhs.Shape[2]}, nil
		default:
			return 0, 0, 0, 0, false, nil, fmt.Errorf("matmul rank-3 lhs requires rank-2 or rank-3 rhs tensor")
		}
	default:
		return 0, 0, 0, 0, false, nil, fmt.Errorf("matmul expects rank-2 or rank-3 lhs tensor")
	}
}

func matmulLayoutWithTranspose(lhs, rhs *backend.Tensor, transposeLeft, transposeRight bool) (batches, rows, inner, cols int, rhsBatched bool, outShape []int, err error) {
	if lhs == nil || rhs == nil {
		return 0, 0, 0, 0, false, nil, fmt.Errorf("nil matmul input")
	}
	switch len(lhs.Shape) {
	case 2:
		if len(rhs.Shape) != 2 {
			return 0, 0, 0, 0, false, nil, fmt.Errorf("transposed rank-2 lhs requires rank-2 rhs tensor")
		}
		rows = lhs.Shape[0]
		inner = lhs.Shape[1]
		if transposeLeft {
			rows, inner = inner, rows
		}
		rhsInner := rhs.Shape[0]
		cols = rhs.Shape[1]
		if transposeRight {
			rhsInner, cols = cols, rhsInner
		}
		if inner != rhsInner {
			return 0, 0, 0, 0, false, nil, fmt.Errorf("matmul mismatch %v x %v with transpose_left=%t transpose_right=%t", lhs.Shape, rhs.Shape, transposeLeft, transposeRight)
		}
		return 1, rows, inner, cols, false, []int{rows, cols}, nil
	case 3:
		if len(rhs.Shape) != 3 {
			return 0, 0, 0, 0, false, nil, fmt.Errorf("transposed rank-3 lhs requires rank-3 rhs tensor")
		}
		if lhs.Shape[0] != rhs.Shape[0] {
			return 0, 0, 0, 0, false, nil, fmt.Errorf("matmul batch mismatch %v x %v", lhs.Shape, rhs.Shape)
		}
		rows = lhs.Shape[1]
		inner = lhs.Shape[2]
		if transposeLeft {
			rows, inner = inner, rows
		}
		rhsInner := rhs.Shape[1]
		cols = rhs.Shape[2]
		if transposeRight {
			rhsInner, cols = cols, rhsInner
		}
		if inner != rhsInner {
			return 0, 0, 0, 0, false, nil, fmt.Errorf("matmul mismatch %v x %v with transpose_left=%t transpose_right=%t", lhs.Shape, rhs.Shape, transposeLeft, transposeRight)
		}
		return lhs.Shape[0], rows, inner, cols, true, []int{lhs.Shape[0], rows, cols}, nil
	default:
		return 0, 0, 0, 0, false, nil, fmt.Errorf("transposed matmul expects rank-2 or rank-3 lhs tensor")
	}
}

func matrixShape(t *backend.Tensor) (rows, cols int) {
	if t == nil || len(t.Shape) < 2 {
		return 0, 0
	}
	return t.Shape[len(t.Shape)-2], t.Shape[len(t.Shape)-1]
}

func boolToCInt(v bool) C.int {
	if v {
		return 1
	}
	return 0
}

func newStepOutputTensor(outputType eosartifact.ValueType, shape []int, data []float32) *backend.Tensor {
	dtype := "f16"
	if outputType.Tensor != nil && outputType.Tensor.DType != "" {
		dtype = outputType.Tensor.DType
	}
	switch dtype {
	case "f32":
		return &backend.Tensor{DType: "f32", Shape: append([]int(nil), shape...), F32: data}
	default:
		return &backend.Tensor{DType: "f16", Shape: append([]int(nil), shape...), F32: data}
	}
}

func firstIntValue(value any, fallback int) int {
	switch v := value.(type) {
	case int:
		return v
	case int32:
		return int(v)
	case int64:
		return int(v)
	case float64:
		return int(v)
	default:
		return fallback
	}
}
