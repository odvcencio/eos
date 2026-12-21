//go:build darwin && cgo

package nemotronh

/*
#cgo CFLAGS: -x objective-c -fobjc-arc
#cgo LDFLAGS: -framework Metal -framework Foundation
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    int32_t interSize, groupSize;
    float eps;
    int32_t hasZ;
} nh_rms_params;

typedef struct {
    int32_t seqLen, numHeads, headDim, stateSize, nGroups, chunkSize, nChunks;
    float dtMin, dtMax;
} nh_mamba_params;

typedef struct {
    int32_t hidden, inter;
} nh_moe_params;

typedef struct {
    int32_t seqLen, numQHeads, numKV, headDim;
    float scale;
} nh_gqa_params;

typedef struct {
    int32_t rows, cols, hadamard;
} nh_gemv_params;

typedef struct {
    void* dev;
    void* queue;
    void *pRMS, *pStep, *pScan, *pSSDPrep, *pSSDGram, *pSSDSt, *pSSDInter, *pSSDOut;
    void *pMoECmp, *pMoEDn, *pMoESp, *pGQA, *pQ4GEMV, *pTQ3GEMV;
} nh_mtl_ctx;

static char* nh_strdup(NSString* s) {
    const char* c = [s UTF8String];
    return strdup(c ? c : "unknown Metal error");
}

static void nh_rel(void* p) {
    if (p) (void)(__bridge_transfer id)p;
}

static void* nh_pipe(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name, char** errOut) {
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) {
        if (errOut) *errOut = nh_strdup([NSString stringWithFormat:@"missing MSL kernel %s", name]);
        return NULL;
    }
    NSError* err = nil;
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!ps) {
        if (errOut) *errOut = nh_strdup(err ? err.localizedDescription : @"pipeline failed");
        return NULL;
    }
    return (__bridge_retained void*)ps;
}

static void nh_mtl_destroy(nh_mtl_ctx* c) {
    if (!c) return;
    @autoreleasepool {
        nh_rel(c->pRMS); nh_rel(c->pStep); nh_rel(c->pScan);
        nh_rel(c->pSSDPrep); nh_rel(c->pSSDGram); nh_rel(c->pSSDSt); nh_rel(c->pSSDInter); nh_rel(c->pSSDOut);
        nh_rel(c->pMoECmp); nh_rel(c->pMoEDn); nh_rel(c->pMoESp);
        nh_rel(c->pGQA); nh_rel(c->pQ4GEMV); nh_rel(c->pTQ3GEMV);
        nh_rel(c->queue); nh_rel(c->dev);
        free(c);
    }
}

static nh_mtl_ctx* nh_mtl_create(const char* src, char** devNameOut, char** errOut) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { if (errOut) *errOut = strdup("no Metal device"); return NULL; }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) { if (errOut) *errOut = strdup("no Metal queue"); return NULL; }
        NSError* err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:opts error:&err];
        if (!lib) { if (errOut) *errOut = nh_strdup(err ? err.localizedDescription : @"MSL compile error"); return NULL; }

        nh_mtl_ctx* c = (nh_mtl_ctx*)calloc(1, sizeof(nh_mtl_ctx));
        c->dev = (__bridge_retained void*)dev;
        c->queue = (__bridge_retained void*)q;
        if (!(c->pRMS = nh_pipe(dev, lib, "mamba_rmsnorm_gated_f32", errOut)) ||
            !(c->pStep = nh_pipe(dev, lib, "mamba2_selective_state_update_f32", errOut)) ||
            !(c->pScan = nh_pipe(dev, lib, "mamba2_seq_scan_f32", errOut)) ||
            !(c->pSSDPrep = nh_pipe(dev, lib, "mamba2_ssd_prep_f32", errOut)) ||
            !(c->pSSDGram = nh_pipe(dev, lib, "mamba2_ssd_gram_cb_mma", errOut)) ||
            !(c->pSSDSt = nh_pipe(dev, lib, "mamba2_ssd_chunk_states_mma", errOut)) ||
            !(c->pSSDInter = nh_pipe(dev, lib, "mamba2_ssd_inter_chunk_f32", errOut)) ||
            !(c->pSSDOut = nh_pipe(dev, lib, "mamba2_ssd_output_mma", errOut)) ||
            !(c->pMoECmp = nh_pipe(dev, lib, "moe_relu2_compact_f32", errOut)) ||
            !(c->pMoEDn = nh_pipe(dev, lib, "moe_relu2_dense_down_f32", errOut)) ||
            !(c->pMoESp = nh_pipe(dev, lib, "moe_relu2_sparse_down_f32", errOut)) ||
            !(c->pGQA = nh_pipe(dev, lib, "nope_gqa_decode_q4_f32", errOut)) ||
            !(c->pQ4GEMV = nh_pipe(dev, lib, "q4_0_gemv_f32", errOut)) ||
            !(c->pTQ3GEMV = nh_pipe(dev, lib, "tq3_hadamard_gemv_f32", errOut))) {
            nh_mtl_destroy(c);
            return NULL;
        }
        if (devNameOut) *devNameOut = nh_strdup(dev.name);
        return c;
    }
}

static id<MTLBuffer> nh_buf(id<MTLDevice> dev, const void* src, size_t n) {
    if (n == 0) n = 4;
    id<MTLBuffer> b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
    if (src) memcpy([b contents], src, n);
    return b;
}

static int nh_run_rmsnorm(nh_mtl_ctx* c, const float* x, const float* z, const float* w, float* out,
                          int seqLen, int inter, int group, float eps) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)c->dev;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)c->queue;
        size_t xBytes = (size_t)seqLen * inter * 4;
        id<MTLBuffer> bx = nh_buf(dev, x, xBytes);
        id<MTLBuffer> bz = nh_buf(dev, z, z ? xBytes : 4);
        id<MTLBuffer> bw = nh_buf(dev, w, (size_t)inter * 4);
        id<MTLBuffer> bo = nh_buf(dev, NULL, xBytes);
        nh_rms_params p = {inter, group, eps, z ? 1 : 0};
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pRMS];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bz offset:0 atIndex:1];
        [enc setBuffer:bw offset:0 atIndex:2];
        [enc setBuffer:bo offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(seqLen, inter/group, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        memcpy(out, [bo contents], xBytes);
        return cb.status == MTLCommandBufferStatusCompleted ? 0 : -1;
    }
}

static int nh_run_mamba_step(nh_mtl_ctx* c, float* ssm, const float* x, const float* B, const float* C,
                             const float* dt, const float* dtB, const float* aLog, const float* D, float* y,
                             int nH, int hD, int nS, int nG, float dtMin, float dtMax) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)c->dev;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)c->queue;
        int inter = nH * hD;
        id<MTLBuffer> bS = nh_buf(dev, ssm, (size_t)inter * nS * 4);
        id<MTLBuffer> bX = nh_buf(dev, x, (size_t)inter * 4);
        id<MTLBuffer> bB = nh_buf(dev, B, (size_t)nG * nS * 4);
        id<MTLBuffer> bC = nh_buf(dev, C, (size_t)nG * nS * 4);
        id<MTLBuffer> bDT = nh_buf(dev, dt, (size_t)nH * 4);
        id<MTLBuffer> bDTB = nh_buf(dev, dtB, (size_t)nH * 4);
        id<MTLBuffer> bA = nh_buf(dev, aLog, (size_t)nH * 4);
        id<MTLBuffer> bD = nh_buf(dev, D, (size_t)nH * 4);
        id<MTLBuffer> bY = nh_buf(dev, NULL, (size_t)inter * 4);
        nh_mamba_params p = {1, nH, hD, nS, nG, 128, 1, dtMin, dtMax};
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pStep];
        [enc setBuffer:bS offset:0 atIndex:0]; [enc setBuffer:bX offset:0 atIndex:1];
        [enc setBuffer:bB offset:0 atIndex:2]; [enc setBuffer:bC offset:0 atIndex:3];
        [enc setBuffer:bDT offset:0 atIndex:4]; [enc setBuffer:bDTB offset:0 atIndex:5];
        [enc setBuffer:bA offset:0 atIndex:6]; [enc setBuffer:bD offset:0 atIndex:7];
        [enc setBuffer:bY offset:0 atIndex:8]; [enc setBytes:&p length:sizeof(p) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(nH, (hD+3)/4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        memcpy(y, [bY contents], (size_t)inter * 4);
        memcpy(ssm, [bS contents], (size_t)inter * nS * 4);
        return cb.status == MTLCommandBufferStatusCompleted ? 0 : -1;
    }
}

static int nh_bench_ssd_vs_scan(nh_mtl_ctx* c, const float* x, const float* B, const float* C,
                                const float* dt, const float* dtB, const float* aLog, const float* D,
                                float* ssdY, float* ssdS, float* scanY, float* scanS,
                                int seqLen, int nH, int hD, int nS, int nG, int Q,
                                float dtMin, float dtMax, int iters, double* ssdMS, double* scanMS) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)c->dev;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)c->queue;
        int nChunks = (seqLen + Q - 1) / Q;
        int hc = nChunks * nH;
        int inter = nH * hD;
        id<MTLBuffer> bX = nh_buf(dev, x, (size_t)seqLen * inter * 4);
        id<MTLBuffer> bB = nh_buf(dev, B, (size_t)seqLen * nG * nS * 4);
        id<MTLBuffer> bC = nh_buf(dev, C, (size_t)seqLen * nG * nS * 4);
        id<MTLBuffer> bDT = nh_buf(dev, dt, (size_t)seqLen * nH * 4);
        id<MTLBuffer> bDTB = nh_buf(dev, dtB, (size_t)nH * 4);
        id<MTLBuffer> bA = nh_buf(dev, aLog, (size_t)nH * 4);
        id<MTLBuffer> bD = nh_buf(dev, D, (size_t)nH * 4);
        id<MTLBuffer> bYSSD = nh_buf(dev, NULL, (size_t)seqLen * inter * 4);
        id<MTLBuffer> bSSSD = nh_buf(dev, NULL, (size_t)inter * nS * 4);
        id<MTLBuffer> bYScan = nh_buf(dev, NULL, (size_t)seqLen * inter * 4);
        id<MTLBuffer> bSScan = nh_buf(dev, NULL, (size_t)inter * nS * 4);

        id<MTLBuffer> bDTPad = nh_buf(dev, NULL, (size_t)hc * Q * 4);
        id<MTLBuffer> bACum = nh_buf(dev, NULL, (size_t)hc * Q * 4);
        id<MTLBuffer> bSDO = nh_buf(dev, NULL, (size_t)hc * Q * 4);
        id<MTLBuffer> bDS = nh_buf(dev, NULL, (size_t)hc * Q * 4);
        id<MTLBuffer> bCD = nh_buf(dev, NULL, (size_t)hc * 4);
        id<MTLBuffer> bM = nh_buf(dev, NULL, (size_t)hc * Q * Q * 4);
        id<MTLBuffer> bLoc = nh_buf(dev, NULL, (size_t)hc * hD * nS * 4);
        id<MTLBuffer> bStIn = nh_buf(dev, NULL, (size_t)hc * hD * nS * 4);

        nh_mamba_params p = {seqLen, nH, hD, nS, nG, Q, nChunks, dtMin, dtMax};
        MTLSize gQ = MTLSizeMake((Q+15)/16, (Q+15)/16, hc);
        MTLSize gSt = MTLSizeMake((nS+15)/16, (hD+15)/16, hc);
        MTLSize gOut = MTLSizeMake((hD+15)/16, (Q+15)/16, hc);

        double tSSD = 0.0;
        for (int it = -2; it < iters; ++it) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pSSDPrep];
            [enc setBuffer:bDT offset:0 atIndex:0]; [enc setBuffer:bDTB offset:0 atIndex:1];
            [enc setBuffer:bA offset:0 atIndex:2]; [enc setBuffer:bDTPad offset:0 atIndex:3];
            [enc setBuffer:bACum offset:0 atIndex:4]; [enc setBuffer:bSDO offset:0 atIndex:5];
            [enc setBuffer:bDS offset:0 atIndex:6]; [enc setBuffer:bCD offset:0 atIndex:7];
            [enc setBytes:&p length:sizeof(p) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(nChunks, nH, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pSSDGram];
            [enc setBuffer:bB offset:0 atIndex:0]; [enc setBuffer:bC offset:0 atIndex:1];
            [enc setBuffer:bACum offset:0 atIndex:2]; [enc setBuffer:bM offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:gQ threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pSSDSt];
            [enc setBuffer:bX offset:0 atIndex:0]; [enc setBuffer:bB offset:0 atIndex:1];
            [enc setBuffer:bDTPad offset:0 atIndex:2]; [enc setBuffer:bDS offset:0 atIndex:3];
            [enc setBuffer:bLoc offset:0 atIndex:4]; [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:gSt threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pSSDInter];
            [enc setBuffer:bLoc offset:0 atIndex:0]; [enc setBuffer:bCD offset:0 atIndex:1];
            [enc setBuffer:bStIn offset:0 atIndex:2]; [enc setBuffer:bSSSD offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(nH, (hD*nS+255)/256, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pSSDOut];
            [enc setBuffer:bM offset:0 atIndex:0]; [enc setBuffer:bX offset:0 atIndex:1];
            [enc setBuffer:bC offset:0 atIndex:2]; [enc setBuffer:bStIn offset:0 atIndex:3];
            [enc setBuffer:bDTPad offset:0 atIndex:4]; [enc setBuffer:bSDO offset:0 atIndex:5];
            [enc setBuffer:bD offset:0 atIndex:6]; [enc setBuffer:bYSSD offset:0 atIndex:7];
            [enc setBytes:&p length:sizeof(p) atIndex:8];
            [enc dispatchThreadgroups:gOut threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (it >= 0) tSSD += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        *ssdMS = tSSD / iters;

        double tScan = 0.0;
        for (int it = -2; it < iters; ++it) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pScan];
            [enc setBuffer:bX offset:0 atIndex:0]; [enc setBuffer:bB offset:0 atIndex:1];
            [enc setBuffer:bC offset:0 atIndex:2]; [enc setBuffer:bDT offset:0 atIndex:3];
            [enc setBuffer:bDTB offset:0 atIndex:4]; [enc setBuffer:bA offset:0 atIndex:5];
            [enc setBuffer:bD offset:0 atIndex:6]; [enc setBuffer:bSScan offset:0 atIndex:7];
            [enc setBuffer:bYScan offset:0 atIndex:8]; [enc setBytes:&p length:sizeof(p) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(nH, (hD+3)/4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (it >= 0) tScan += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        *scanMS = tScan / iters;

        memcpy(ssdY, [bYSSD contents], (size_t)seqLen * inter * 4);
        memcpy(ssdS, [bSSSD contents], (size_t)inter * nS * 4);
        memcpy(scanY, [bYScan contents], (size_t)seqLen * inter * 4);
        memcpy(scanS, [bSScan contents], (size_t)inter * nS * 4);
        return 0;
    }
}

static int nh_bench_moe(nh_mtl_ctx* c, const float* upOut, const float* wDownT, const float* wts,
                        float* spOut, float* dnOut, int hidden, int inter, int topk, int iters,
                        double* spMS, double* dnMS) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)c->dev;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)c->queue;
        id<MTLBuffer> bUp = nh_buf(dev, upOut, (size_t)topk * inter * 4);
        id<MTLBuffer> bW = nh_buf(dev, wDownT, (size_t)topk * inter * hidden * 4);
        id<MTLBuffer> bWt = nh_buf(dev, wts, (size_t)topk * 4);
        id<MTLBuffer> bOutS = nh_buf(dev, NULL, (size_t)topk * hidden * 4);
        id<MTLBuffer> bOutD = nh_buf(dev, NULL, (size_t)topk * hidden * 4);
        id<MTLBuffer> bIdx = nh_buf(dev, NULL, (size_t)topk * inter * 4);
        id<MTLBuffer> bVal = nh_buf(dev, NULL, (size_t)topk * inter * 4);
        id<MTLBuffer> bCnt = nh_buf(dev, NULL, (size_t)topk * 4);
        nh_moe_params p = {hidden, inter};
        MTLSize grid = MTLSizeMake((hidden+255)/256 * 256, topk, 1);
        MTLSize tg = MTLSizeMake(256, 1, 1);

        double tDn = 0.0;
        for (int it = -3; it < iters; ++it) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pMoEDn];
            [enc setBuffer:bUp offset:0 atIndex:0]; [enc setBuffer:bW offset:0 atIndex:1];
            [enc setBuffer:bWt offset:0 atIndex:2]; [enc setBuffer:bOutD offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreads:grid threadsPerThreadgroup:tg];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (it >= 0) tDn += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        *dnMS = tDn / iters;

        double tSp = 0.0;
        for (int it = -3; it < iters; ++it) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pMoECmp];
            [enc setBuffer:bUp offset:0 atIndex:0]; [enc setBuffer:bIdx offset:0 atIndex:1];
            [enc setBuffer:bVal offset:0 atIndex:2]; [enc setBuffer:bCnt offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(topk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pMoESp];
            [enc setBuffer:bIdx offset:0 atIndex:0]; [enc setBuffer:bVal offset:0 atIndex:1];
            [enc setBuffer:bCnt offset:0 atIndex:2]; [enc setBuffer:bW offset:0 atIndex:3];
            [enc setBuffer:bWt offset:0 atIndex:4]; [enc setBuffer:bOutS offset:0 atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc dispatchThreads:grid threadsPerThreadgroup:tg];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (it >= 0) tSp += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        *spMS = tSp / iters;

        memcpy(spOut, [bOutS contents], (size_t)topk * hidden * 4);
        memcpy(dnOut, [bOutD contents], (size_t)topk * hidden * 4);
        return 0;
    }
}

static int nh_run_gqa_q4(nh_mtl_ctx* c, const float* qv, const uint8_t* kC, const uint16_t* kS,
                         const uint8_t* vC, const uint16_t* vS, float* out,
                         int seqLen, int nQ, int nKV, int hd, float scale) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)c->dev;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)c->queue;
        size_t cBytes = (size_t)seqLen * nKV * (hd / 2);
        size_t sBytes = (size_t)seqLen * nKV * (hd / 16) * 2;
        id<MTLBuffer> bQ = nh_buf(dev, qv, (size_t)nQ * hd * 4);
        id<MTLBuffer> bKC = nh_buf(dev, kC, cBytes);
        id<MTLBuffer> bKS = nh_buf(dev, kS, sBytes);
        id<MTLBuffer> bVC = nh_buf(dev, vC, cBytes);
        id<MTLBuffer> bVS = nh_buf(dev, vS, sBytes);
        id<MTLBuffer> bO = nh_buf(dev, NULL, (size_t)nQ * hd * 4);
        nh_gqa_params p = {seqLen, nQ, nKV, hd, scale};
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pGQA];
        [enc setBuffer:bQ offset:0 atIndex:0]; [enc setBuffer:bKC offset:0 atIndex:1];
        [enc setBuffer:bKS offset:0 atIndex:2]; [enc setBuffer:bVC offset:0 atIndex:3];
        [enc setBuffer:bVS offset:0 atIndex:4]; [enc setBuffer:bO offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(nQ, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        memcpy(out, [bO contents], (size_t)nQ * hd * 4);
        return cb.status == MTLCommandBufferStatusCompleted ? 0 : -1;
    }
}

static int nh_run_gemv(nh_mtl_ctx* c, int isTQ3, const uint8_t* codes, size_t cBytes,
                       const uint16_t* scales, size_t sBytes, const float* x, float* out,
                       int rows, int cols, int hadamard) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)c->dev;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)c->queue;
        id<MTLBuffer> bC = nh_buf(dev, codes, cBytes);
        id<MTLBuffer> bS = nh_buf(dev, scales, sBytes);
        id<MTLBuffer> bX = nh_buf(dev, x, (size_t)cols * 4);
        id<MTLBuffer> bO = nh_buf(dev, NULL, (size_t)rows * 4);
        nh_gemv_params p = {rows, cols, hadamard};
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)(isTQ3 ? c->pTQ3GEMV : c->pQ4GEMV)];
        [enc setBuffer:bC offset:0 atIndex:0]; [enc setBuffer:bS offset:0 atIndex:1];
        [enc setBuffer:bX offset:0 atIndex:2]; [enc setBuffer:bO offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((rows+3)/4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        memcpy(out, [bO contents], (size_t)rows * 4);
        return cb.status == MTLCommandBufferStatusCompleted ? 0 : -1;
    }
}
*/
import "C"

import (
	_ "embed"
	"fmt"
	"math"
	"unsafe"
)

//go:embed nemotronh_metal.metal
var nemotronhMetalSrc string

type MetalEngine struct {
	ctx        *C.nh_mtl_ctx
	DeviceName string
}

func NewMetalEngine() (*MetalEngine, error) {
	cSrc := C.CString(nemotronhMetalSrc)
	defer C.free(unsafe.Pointer(cSrc))
	var cDev, cErr *C.char
	ctx := C.nh_mtl_create(cSrc, &cDev, &cErr)
	if ctx == nil {
		msg := "unknown error"
		if cErr != nil {
			msg = C.GoString(cErr)
			C.free(unsafe.Pointer(cErr))
		}
		return nil, fmt.Errorf("nemotronh metal init: %s", msg)
	}
	devName := ""
	if cDev != nil {
		devName = C.GoString(cDev)
		C.free(unsafe.Pointer(cDev))
	}
	return &MetalEngine{ctx: ctx, DeviceName: devName}, nil
}

func (e *MetalEngine) Close() {
	if e != nil && e.ctx != nil {
		C.nh_mtl_destroy(e.ctx)
		e.ctx = nil
	}
}

func (e *MetalEngine) RunMambaRMSNormGated(x, z, weight []float32, seqLen, interSize, groupSize int, eps float32) ([]float32, error) {
	out := make([]float32, len(x))
	var zPtr *C.float
	if len(z) > 0 {
		zPtr = (*C.float)(unsafe.Pointer(&z[0]))
	}
	rc := C.nh_run_rmsnorm(e.ctx, (*C.float)(unsafe.Pointer(&x[0])), zPtr, (*C.float)(unsafe.Pointer(&weight[0])),
		(*C.float)(unsafe.Pointer(&out[0])), C.int(seqLen), C.int(interSize), C.int(groupSize), C.float(eps))
	if rc != 0 {
		return nil, fmt.Errorf("metal mamba_rmsnorm_gated_f32 failed")
	}
	return out, nil
}

func (e *MetalEngine) RunMamba2Step(ssmState, x, B, Cvec, dtRaw, dtBias, ALog, D []float32,
	numHeads, headDim, stateSize, nGroups int, dtMin, dtMax float32) ([]float32, []float32, error) {
	st := append([]float32(nil), ssmState...)
	y := make([]float32, numHeads*headDim)
	rc := C.nh_run_mamba_step(e.ctx,
		(*C.float)(unsafe.Pointer(&st[0])), (*C.float)(unsafe.Pointer(&x[0])),
		(*C.float)(unsafe.Pointer(&B[0])), (*C.float)(unsafe.Pointer(&Cvec[0])),
		(*C.float)(unsafe.Pointer(&dtRaw[0])), (*C.float)(unsafe.Pointer(&dtBias[0])),
		(*C.float)(unsafe.Pointer(&ALog[0])), (*C.float)(unsafe.Pointer(&D[0])),
		(*C.float)(unsafe.Pointer(&y[0])),
		C.int(numHeads), C.int(headDim), C.int(stateSize), C.int(nGroups),
		C.float(dtMin), C.float(dtMax))
	if rc != 0 {
		return nil, nil, fmt.Errorf("metal mamba2_selective_state_update_f32 failed")
	}
	return y, st, nil
}

func (e *MetalEngine) BenchMamba2SSDvsScan(x, B, Cvec, dtRaw, dtBias, ALog, D []float32,
	seqLen, numHeads, headDim, stateSize, nGroups, chunkSize int,
	dtMin, dtMax float32, iters int) (ssdY, ssdState, scanY, scanState []float32, ssdMS, scanMS float64, err error) {
	inter := numHeads * headDim
	ssdY = make([]float32, seqLen*inter)
	scanY = make([]float32, seqLen*inter)
	ssdState = make([]float32, inter*stateSize)
	scanState = make([]float32, inter*stateSize)
	var cSSD, cScan C.double
	rc := C.nh_bench_ssd_vs_scan(e.ctx,
		(*C.float)(unsafe.Pointer(&x[0])), (*C.float)(unsafe.Pointer(&B[0])),
		(*C.float)(unsafe.Pointer(&Cvec[0])), (*C.float)(unsafe.Pointer(&dtRaw[0])),
		(*C.float)(unsafe.Pointer(&dtBias[0])), (*C.float)(unsafe.Pointer(&ALog[0])),
		(*C.float)(unsafe.Pointer(&D[0])),
		(*C.float)(unsafe.Pointer(&ssdY[0])), (*C.float)(unsafe.Pointer(&ssdState[0])),
		(*C.float)(unsafe.Pointer(&scanY[0])), (*C.float)(unsafe.Pointer(&scanState[0])),
		C.int(seqLen), C.int(numHeads), C.int(headDim), C.int(stateSize), C.int(nGroups), C.int(chunkSize),
		C.float(dtMin), C.float(dtMax), C.int(iters), &cSSD, &cScan)
	if rc != 0 {
		return nil, nil, nil, nil, 0, 0, fmt.Errorf("metal SSD bench failed")
	}
	return ssdY, ssdState, scanY, scanState, float64(cSSD), float64(cScan), nil
}

func (e *MetalEngine) BenchMoESparseReLU2(upOut, wDownT, weights []float32,
	hidden, inter, topk, iters int) (sparseOut, denseOut []float32, sparseMS, denseMS float64, err error) {
	sparseOut = make([]float32, topk*hidden)
	denseOut = make([]float32, topk*hidden)
	var cSp, cDn C.double
	rc := C.nh_bench_moe(e.ctx,
		(*C.float)(unsafe.Pointer(&upOut[0])), (*C.float)(unsafe.Pointer(&wDownT[0])),
		(*C.float)(unsafe.Pointer(&weights[0])),
		(*C.float)(unsafe.Pointer(&sparseOut[0])), (*C.float)(unsafe.Pointer(&denseOut[0])),
		C.int(hidden), C.int(inter), C.int(topk), C.int(iters), &cSp, &cDn)
	if rc != 0 {
		return nil, nil, 0, 0, fmt.Errorf("metal MoE bench failed")
	}
	return sparseOut, denseOut, float64(cSp), float64(cDn), nil
}

func (e *MetalEngine) RunNoPEGQADecodeQ4(q []float32, cache *AttnLayerKVCache, numQHeads int) ([]float32, error) {
	out := make([]float32, numQHeads*cache.HeadDim)
	scale := float32(1.0 / math.Sqrt(float64(cache.HeadDim)))
	rc := C.nh_run_gqa_q4(e.ctx,
		(*C.float)(unsafe.Pointer(&q[0])),
		(*C.uint8_t)(unsafe.Pointer(&cache.KCodes[0])), (*C.uint16_t)(unsafe.Pointer(&cache.KScales[0])),
		(*C.uint8_t)(unsafe.Pointer(&cache.VCodes[0])), (*C.uint16_t)(unsafe.Pointer(&cache.VScales[0])),
		(*C.float)(unsafe.Pointer(&out[0])),
		C.int(cache.SeqLen), C.int(numQHeads), C.int(cache.NumKV), C.int(cache.HeadDim), C.float(scale))
	if rc != 0 {
		return nil, fmt.Errorf("metal nope_gqa_decode_q4_f32 failed")
	}
	return out, nil
}

func (e *MetalEngine) RunQ4GEMV(m Q4Matrix, x []float32) ([]float32, error) {
	out := make([]float32, m.Rows)
	rc := C.nh_run_gemv(e.ctx, 0,
		(*C.uint8_t)(unsafe.Pointer(&m.Codes[0])), C.size_t(len(m.Codes)),
		(*C.uint16_t)(unsafe.Pointer(&m.Scales[0])), C.size_t(len(m.Scales)*2),
		(*C.float)(unsafe.Pointer(&x[0])), (*C.float)(unsafe.Pointer(&out[0])),
		C.int(m.Rows), C.int(m.Cols), 0)
	if rc != 0 {
		return nil, fmt.Errorf("metal q4_0_gemv_f32 failed")
	}
	return out, nil
}

func (e *MetalEngine) RunTQ3GEMV(m TQ3Matrix, x []float32) ([]float32, error) {
	out := make([]float32, m.Rows)
	had := 0
	if m.Hadamard {
		had = 1
	}
	rc := C.nh_run_gemv(e.ctx, 1,
		(*C.uint8_t)(unsafe.Pointer(&m.Codes[0])), C.size_t(len(m.Codes)),
		(*C.uint16_t)(unsafe.Pointer(&m.Scales[0])), C.size_t(len(m.Scales)*2),
		(*C.float)(unsafe.Pointer(&x[0])), (*C.float)(unsafe.Pointer(&out[0])),
		C.int(m.Rows), C.int(m.Cols), C.int(had))
	if rc != 0 {
		return nil, fmt.Errorf("metal tq3_hadamard_gemv_f32 failed")
	}
	return out, nil
}
