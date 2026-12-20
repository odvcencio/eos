//go:build darwin && cgo

package metal

/*
#cgo CFLAGS: -x objective-c -fobjc-arc
#cgo LDFLAGS: -framework Metal -framework Foundation
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    void *dev;
    void *queue;
    void *lib;
    void *pGemm;
    void *pGateUp;
} gmMMAState;

static char *gmMMADupErr(NSString *s) {
    const char *c = [s UTF8String];
    if (!c) return strdup("unknown Metal error");
    return strdup(c);
}

static gmMMAState *gmMMANew(const char *src, char **errOut) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { *errOut = strdup("Metal device unavailable"); return NULL; }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) { *errOut = strdup("newCommandQueue failed"); return NULL; }
        NSError *err = nil;
        NSString *ns = [NSString stringWithUTF8String:src];
        id<MTLLibrary> lib = [dev newLibraryWithSource:ns options:nil error:&err];
        if (!lib) { *errOut = gmMMADupErr(err ? err.localizedDescription : @"newLibraryWithSource failed"); return NULL; }
        id<MTLFunction> fG = [lib newFunctionWithName:@"glimmer_nvfp4_gemm_mma"];
        id<MTLFunction> fU = [lib newFunctionWithName:@"glimmer_nvfp4_gate_up_swiglu_mma"];
        if (!fG || !fU) { *errOut = strdup("missing glimmer MMA kernel function"); return NULL; }
        id<MTLComputePipelineState> pG = [dev newComputePipelineStateWithFunction:fG error:&err];
        if (!pG) { *errOut = gmMMADupErr(err ? err.localizedDescription : @"pipeline gemm failed"); return NULL; }
        id<MTLComputePipelineState> pU = [dev newComputePipelineStateWithFunction:fU error:&err];
        if (!pU) { *errOut = gmMMADupErr(err ? err.localizedDescription : @"pipeline gate_up failed"); return NULL; }
        gmMMAState *st = (gmMMAState *)calloc(1, sizeof(gmMMAState));
        st->dev = (__bridge_retained void *)dev;
        st->queue = (__bridge_retained void *)q;
        st->lib = (__bridge_retained void *)lib;
        st->pGemm = (__bridge_retained void *)pG;
        st->pGateUp = (__bridge_retained void *)pU;
        return st;
    }
}

static void gmMMARelease(void *p) {
    if (p) (void)(__bridge_transfer id)p;
}

static void gmMMAClose(gmMMAState *st) {
    if (!st) return;
    gmMMARelease(st->pGateUp);
    gmMMARelease(st->pGemm);
    gmMMARelease(st->lib);
    gmMMARelease(st->queue);
    gmMMARelease(st->dev);
    free(st);
}

static void *gmMMAAlloc(gmMMAState *st, const void *data, unsigned long n) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)st->dev;
        id<MTLBuffer> buf = data
            ? [dev newBufferWithBytes:data length:n options:MTLResourceStorageModeShared]
            : [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
        if (!buf) return NULL;
        return (__bridge_retained void *)buf;
    }
}

static void *gmMMAContents(void *buf) {
    return [(__bridge id<MTLBuffer>)buf contents];
}

static int gmMMARunGemm(gmMMAState *st, void *w, void *s, void *x, void *y,
                        unsigned rows, unsigned cols, unsigned batch, unsigned tileB, int iters) {
    @autoreleasepool {
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)st->queue;
        id<MTLComputePipelineState> ps = (__bridge id<MTLComputePipelineState>)st->pGemm;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        if (!cb) return 1;
        MTLSize grid = MTLSizeMake((rows + 63u) / 64u, (batch + tileB - 1u) / tileB, 1);
        MTLSize tpg = MTLSizeMake(128, 1, 1);
        for (int i = 0; i < iters; ++i) {
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            if (!e) return 2;
            [e setComputePipelineState:ps];
            [e setBuffer:(__bridge id<MTLBuffer>)w offset:0 atIndex:0];
            [e setBuffer:(__bridge id<MTLBuffer>)s offset:0 atIndex:1];
            [e setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:2];
            [e setBuffer:(__bridge id<MTLBuffer>)y offset:0 atIndex:3];
            [e setBytes:&rows length:4 atIndex:4];
            [e setBytes:&cols length:4 atIndex:5];
            [e setBytes:&batch length:4 atIndex:6];
            [e dispatchThreadgroups:grid threadsPerThreadgroup:tpg];
            [e endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        return cb.status != MTLCommandBufferStatusCompleted;
    }
}

static int gmMMARunGateUp(gmMMAState *st, void *gW, void *gS, void *uW, void *uS,
                          void *x, void *y, unsigned rows, unsigned cols, unsigned batch, unsigned tileB, int iters) {
    @autoreleasepool {
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)st->queue;
        id<MTLComputePipelineState> ps = (__bridge id<MTLComputePipelineState>)st->pGateUp;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        if (!cb) return 1;
        MTLSize grid = MTLSizeMake((rows + 63u) / 64u, (batch + tileB - 1u) / tileB, 1);
        MTLSize tpg = MTLSizeMake(128, 1, 1);
        for (int i = 0; i < iters; ++i) {
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            if (!e) return 2;
            [e setComputePipelineState:ps];
            [e setBuffer:(__bridge id<MTLBuffer>)gW offset:0 atIndex:0];
            [e setBuffer:(__bridge id<MTLBuffer>)gS offset:0 atIndex:1];
            [e setBuffer:(__bridge id<MTLBuffer>)uW offset:0 atIndex:2];
            [e setBuffer:(__bridge id<MTLBuffer>)uS offset:0 atIndex:3];
            [e setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:4];
            [e setBuffer:(__bridge id<MTLBuffer>)y offset:0 atIndex:5];
            [e setBytes:&rows length:4 atIndex:6];
            [e setBytes:&cols length:4 atIndex:7];
            [e setBytes:&batch length:4 atIndex:8];
            [e dispatchThreadgroups:grid threadsPerThreadgroup:tpg];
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
	"fmt"
	"time"
	"unsafe"
)

const glimmerMMATileB = 16

type glimmerMMARunner struct {
	st    *C.gmMMAState
	tileB int
}

func newGlimmerMMARunner() (*glimmerMMARunner, error) {
	return newGlimmerMMARunnerWithSource(MuseGlimmerMMASource, glimmerMMATileB)
}

func newGlimmerMMARunnerWithSource(src string, tileB int) (*glimmerMMARunner, error) {
	csrc := C.CString(src)
	defer C.free(unsafe.Pointer(csrc))
	var cerr *C.char
	st := C.gmMMANew(csrc, &cerr)
	if st == nil {
		msg := "gmMMANew failed"
		if cerr != nil {
			msg = C.GoString(cerr)
			C.free(unsafe.Pointer(cerr))
		}
		return nil, fmt.Errorf("muse glimmer mma: %s", msg)
	}
	return &glimmerMMARunner{st: st, tileB: tileB}, nil
}

func (r *glimmerMMARunner) Close() {
	if r != nil && r.st != nil {
		C.gmMMAClose(r.st)
		r.st = nil
	}
}

func (r *glimmerMMARunner) RunGemm(w, scales []byte, xF16 []uint16, rows, cols, batch, iters int) ([]float32, time.Duration, error) {
	bw := C.gmMMAAlloc(r.st, unsafe.Pointer(&w[0]), C.ulong(len(w)))
	bs := C.gmMMAAlloc(r.st, unsafe.Pointer(&scales[0]), C.ulong(len(scales)))
	bx := C.gmMMAAlloc(r.st, unsafe.Pointer(&xF16[0]), C.ulong(len(xF16)*2))
	outLen := batch * rows
	by := C.gmMMAAlloc(r.st, nil, C.ulong(outLen*4))
	defer func() {
		C.gmMMARelease(bw)
		C.gmMMARelease(bs)
		C.gmMMARelease(bx)
		C.gmMMARelease(by)
	}()
	if rc := C.gmMMARunGemm(r.st, bw, bs, bx, by, C.uint(rows), C.uint(cols), C.uint(batch), C.uint(r.tileB), 8); rc != 0 {
		return nil, 0, fmt.Errorf("gemm warmup failed rc=%d", int(rc))
	}
	t0 := time.Now()
	if rc := C.gmMMARunGemm(r.st, bw, bs, bx, by, C.uint(rows), C.uint(cols), C.uint(batch), C.uint(r.tileB), C.int(iters)); rc != 0 {
		return nil, 0, fmt.Errorf("gemm run failed rc=%d", int(rc))
	}
	dur := time.Since(t0)
	out := make([]float32, outLen)
	copy(out, unsafe.Slice((*float32)(C.gmMMAContents(by)), outLen))
	return out, dur, nil
}

func (r *glimmerMMARunner) RunGateUp(gW, gS, uW, uS []byte, xF16 []uint16, rows, cols, batch, iters int) ([]float32, time.Duration, error) {
	bgw := C.gmMMAAlloc(r.st, unsafe.Pointer(&gW[0]), C.ulong(len(gW)))
	bgs := C.gmMMAAlloc(r.st, unsafe.Pointer(&gS[0]), C.ulong(len(gS)))
	buw := C.gmMMAAlloc(r.st, unsafe.Pointer(&uW[0]), C.ulong(len(uW)))
	bus := C.gmMMAAlloc(r.st, unsafe.Pointer(&uS[0]), C.ulong(len(uS)))
	bx := C.gmMMAAlloc(r.st, unsafe.Pointer(&xF16[0]), C.ulong(len(xF16)*2))
	outLen := batch * rows
	by := C.gmMMAAlloc(r.st, nil, C.ulong(outLen*4))
	defer func() {
		C.gmMMARelease(bgw)
		C.gmMMARelease(bgs)
		C.gmMMARelease(buw)
		C.gmMMARelease(bus)
		C.gmMMARelease(bx)
		C.gmMMARelease(by)
	}()
	if rc := C.gmMMARunGateUp(r.st, bgw, bgs, buw, bus, bx, by, C.uint(rows), C.uint(cols), C.uint(batch), C.uint(r.tileB), 8); rc != 0 {
		return nil, 0, fmt.Errorf("gate_up warmup failed rc=%d", int(rc))
	}
	t0 := time.Now()
	if rc := C.gmMMARunGateUp(r.st, bgw, bgs, buw, bus, bx, by, C.uint(rows), C.uint(cols), C.uint(batch), C.uint(r.tileB), C.int(iters)); rc != 0 {
		return nil, 0, fmt.Errorf("gate_up run failed rc=%d", int(rc))
	}
	dur := time.Since(t0)
	out := make([]float32, outLen)
	copy(out, unsafe.Slice((*float32)(C.gmMMAContents(by)), outLen))
	return out, dur, nil
}
