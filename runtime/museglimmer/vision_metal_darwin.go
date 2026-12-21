//go:build darwin && cgo

package museglimmer

/*
#cgo CFLAGS: -x objective-c -fobjc-arc
#cgo LDFLAGS: -framework Metal -framework Foundation
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    void* w;
    void* scales;
    void* bias;
    int32_t kind; // 0=BF16, 1=MXFP8, 2=NVFP4
    int32_t rows;
    int32_t cols;
    int32_t hasBias;
    float scale2;
} mv_linear;

typedef struct {
    void *norm1W, *norm1B;
    void *norm2W, *norm2B;
    mv_linear q, k, v, proj;
    mv_linear fc1, fc2;
} mv_layer;

typedef struct {
    int32_t B, N, K, hasBias, applyGelu;
    float scale2;
} mv_gemm_params;

typedef struct {
    int32_t nP, nHeads, headDim, BC;
    float scale;
} mv_mha_params;

typedef struct {
    void* dev;
    void* queue;
    void *pAddPos, *pRoPE2D, *pLN, *pRMSNormUnit, *pAdd, *pMerge, *pMHA;
    void *pBF16MMA, *pMXFP8MMA, *pNVFP4MMA;
    void *pBF16MMAF32, *pMXFP8MMAF32, *pNVFP4MMAF32;
    void *pBF16F32, *pMXFP8F32, *pNVFP4F32;

    mv_linear patchW, adapterFC1, adapterFC2, projection;
    void *posTable, *lnPreW, *lnPreB, *lnPostW, *lnPostB;
    mv_layer* layers;
    int32_t nLayers, hidden, inter, nHeads, headDim, peH, peW;
    float eps, ropeTheta, rmsNormEps;
    int32_t useMMA;

    int32_t capNP, capMerged;
    void *dPatches, *dX, *dNorm, *dQ, *dK, *dV, *dAttn, *dProj, *dMLPMid, *dMerged, *dA1, *dA2, *dOut;
    uint64_t metalBytes;
} mv_ctx;

static char* mv_strdup(NSString* s) {
    const char* c = [s UTF8String];
    return strdup(c ? c : "unknown Metal error");
}

static void mv_rel(void* p) {
    if (p) (void)(__bridge_transfer id)p;
}

static void* mv_alloc(id<MTLDevice> dev, size_t n, const void* src, uint64_t* total) {
    if (n == 0) return NULL;
    id<MTLBuffer> b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
    if (!b) return NULL;
    if (src) memcpy([b contents], src, n);
    if (total) *total += (uint64_t)n;
    return (__bridge_retained void*)b;
}

static void* mv_make_pipe(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name, char** errOut) {
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) {
        if (errOut) *errOut = strdup([[NSString stringWithFormat:@"missing MSL kernel %s", name] UTF8String]);
        return NULL;
    }
    NSError* err = nil;
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!ps) {
        if (errOut) *errOut = mv_strdup(err ? err.localizedDescription : @"pipeline creation failed");
        return NULL;
    }
    return (__bridge_retained void*)ps;
}

static void mv_free_linear(mv_linear* l) {
    mv_rel(l->w); l->w = NULL;
    mv_rel(l->scales); l->scales = NULL;
    mv_rel(l->bias); l->bias = NULL;
}

static void mv_free_scratch(mv_ctx* c) {
    void** ps[] = {
        &c->dPatches, &c->dX, &c->dNorm, &c->dQ, &c->dK, &c->dV,
        &c->dAttn, &c->dProj, &c->dMLPMid, &c->dMerged, &c->dA1, &c->dA2, &c->dOut
    };
    for (int i = 0; i < 13; ++i) {
        mv_rel(*ps[i]);
        *ps[i] = NULL;
    }
    c->capNP = 0;
    c->capMerged = 0;
}

static void mv_destroy(mv_ctx* c) {
    if (!c) return;
    @autoreleasepool {
        mv_free_scratch(c);
        mv_free_linear(&c->patchW);
        mv_free_linear(&c->adapterFC1);
        mv_free_linear(&c->adapterFC2);
        mv_free_linear(&c->projection);
        mv_rel(c->posTable);
        mv_rel(c->lnPreW);
        mv_rel(c->lnPreB);
        mv_rel(c->lnPostW);
        mv_rel(c->lnPostB);
        if (c->layers) {
            for (int i = 0; i < c->nLayers; ++i) {
                mv_layer* ly = &c->layers[i];
                mv_rel(ly->norm1W); mv_rel(ly->norm1B);
                mv_rel(ly->norm2W); mv_rel(ly->norm2B);
                mv_free_linear(&ly->q);
                mv_free_linear(&ly->k);
                mv_free_linear(&ly->v);
                mv_free_linear(&ly->proj);
                mv_free_linear(&ly->fc1);
                mv_free_linear(&ly->fc2);
            }
            free(c->layers);
        }
        mv_rel(c->pAddPos); mv_rel(c->pRoPE2D); mv_rel(c->pLN); mv_rel(c->pRMSNormUnit); mv_rel(c->pAdd); mv_rel(c->pMerge); mv_rel(c->pMHA);
        mv_rel(c->pBF16MMA); mv_rel(c->pMXFP8MMA); mv_rel(c->pNVFP4MMA);
        mv_rel(c->pBF16MMAF32); mv_rel(c->pMXFP8MMAF32); mv_rel(c->pNVFP4MMAF32);
        mv_rel(c->pBF16F32); mv_rel(c->pMXFP8F32); mv_rel(c->pNVFP4F32);
        mv_rel(c->queue);
        mv_rel(c->dev);
        free(c);
    }
}

static mv_ctx* mv_create(const char* mslSrc, int32_t nLayers, int32_t hidden, int32_t inter,
                         int32_t nHeads, int32_t headDim, int32_t peH, int32_t peW,
                         float eps, float ropeTheta, float rmsNormEps, int32_t useMMA, char** errOut) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            if (errOut) *errOut = strdup("no Metal device available");
            return NULL;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) {
            if (errOut) *errOut = strdup("failed to create Metal command queue");
            return NULL;
        }
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:mslSrc] options:opts error:&err];
        if (!lib) {
            if (errOut) *errOut = mv_strdup(err ? err.localizedDescription : @"MSL compile failed");
            return NULL;
        }
        mv_ctx* c = (mv_ctx*)calloc(1, sizeof(mv_ctx));
        c->dev = (__bridge_retained void*)dev;
        c->queue = (__bridge_retained void*)q;
        c->nLayers = nLayers;
        c->hidden = hidden;
        c->inter = inter;
        c->nHeads = nHeads;
        c->headDim = headDim;
        c->peH = peH;
        c->peW = peW;
        c->eps = eps;
        c->ropeTheta = (ropeTheta > 0.0f) ? ropeTheta : 10000.0f;
        c->rmsNormEps = (rmsNormEps > 0.0f) ? rmsNormEps : 1e-5f;
        c->useMMA = useMMA;
        c->layers = (mv_layer*)calloc((size_t)nLayers, sizeof(mv_layer));

        if (!(c->pAddPos      = mv_make_pipe(dev, lib, "vision_add_pos_f32", errOut)) ||
            !(c->pRoPE2D      = mv_make_pipe(dev, lib, "vision_rope_2d_f32", errOut)) ||
            !(c->pLN          = mv_make_pipe(dev, lib, "vision_layernorm_f32", errOut)) ||
            !(c->pRMSNormUnit = mv_make_pipe(dev, lib, "vision_rmsnorm_unit_f32", errOut)) ||
            !(c->pAdd      = mv_make_pipe(dev, lib, "vision_add_f32", errOut)) ||
            !(c->pMerge    = mv_make_pipe(dev, lib, "vision_merge_2d_f32", errOut)) ||
            !(c->pMHA      = mv_make_pipe(dev, lib, "vision_mha_f32", errOut)) ||
            !(c->pBF16MMA     = mv_make_pipe(dev, lib, "vision_bf16_gemm_mma", errOut)) ||
            !(c->pMXFP8MMA    = mv_make_pipe(dev, lib, "vision_mxfp8_gemm_mma", errOut)) ||
            !(c->pNVFP4MMA    = mv_make_pipe(dev, lib, "vision_nvfp4_gemm_mma", errOut)) ||
            !(c->pBF16MMAF32  = mv_make_pipe(dev, lib, "vision_bf16_gemm_mma_f32", errOut)) ||
            !(c->pMXFP8MMAF32 = mv_make_pipe(dev, lib, "vision_mxfp8_gemm_mma_f32", errOut)) ||
            !(c->pNVFP4MMAF32 = mv_make_pipe(dev, lib, "vision_nvfp4_gemm_mma_f32", errOut)) ||
            !(c->pBF16F32     = mv_make_pipe(dev, lib, "vision_bf16_gemm_f32", errOut)) ||
            !(c->pMXFP8F32    = mv_make_pipe(dev, lib, "vision_mxfp8_gemm_f32", errOut)) ||
            !(c->pNVFP4F32    = mv_make_pipe(dev, lib, "vision_nvfp4_gemm_f32", errOut))) {
            mv_destroy(c);
            return NULL;
        }
        return c;
    }
}

static int mv_set_linear(mv_ctx* c, mv_linear* dst, int32_t kind, int32_t rows, int32_t cols,
                         const void* w, size_t wLen, const void* sc, size_t scLen,
                         float scale2, const float* bias, size_t biasLen) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)c->dev;
        dst->kind = kind;
        dst->rows = rows;
        dst->cols = cols;
        dst->scale2 = scale2;
        dst->hasBias = (bias && biasLen > 0) ? 1 : 0;
        if (!(dst->w = mv_alloc(dev, wLen, w, &c->metalBytes))) return -1;
        if (sc && scLen > 0) {
            if (!(dst->scales = mv_alloc(dev, scLen, sc, &c->metalBytes))) return -1;
        }
        if (dst->hasBias) {
            if (!(dst->bias = mv_alloc(dev, biasLen * sizeof(float), bias, &c->metalBytes))) return -1;
        }
        return 0;
    }
}

static void* mv_alloc_f32(mv_ctx* c, const float* src, size_t count) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)c->dev;
        return mv_alloc(dev, count * sizeof(float), src, &c->metalBytes);
    }
}

static int mv_ensure_scratch(mv_ctx* c, int32_t nP, int32_t nMerged, int32_t ms) {
    if (nP <= c->capNP && nMerged <= c->capMerged) return 0;
    @autoreleasepool {
        mv_free_scratch(c);
        id<MTLDevice> dev = (__bridge id<MTLDevice>)c->dev;
        size_t H = (size_t)c->hidden;
        size_t I = (size_t)c->inter;
        if (!(c->dPatches = mv_alloc(dev, (size_t)nP * (size_t)c->patchW.cols * 4, NULL, &c->metalBytes)) ||
            !(c->dX       = mv_alloc(dev, (size_t)nP * H * 4, NULL, &c->metalBytes)) ||
            !(c->dNorm    = mv_alloc(dev, (size_t)nP * H * 4, NULL, &c->metalBytes)) ||
            !(c->dQ       = mv_alloc(dev, (size_t)nP * H * 4, NULL, &c->metalBytes)) ||
            !(c->dK       = mv_alloc(dev, (size_t)nP * H * 4, NULL, &c->metalBytes)) ||
            !(c->dV       = mv_alloc(dev, (size_t)nP * H * 4, NULL, &c->metalBytes)) ||
            !(c->dAttn    = mv_alloc(dev, (size_t)nP * H * 4, NULL, &c->metalBytes)) ||
            !(c->dProj    = mv_alloc(dev, (size_t)nP * H * 4, NULL, &c->metalBytes)) ||
            !(c->dMLPMid  = mv_alloc(dev, (size_t)nP * I * 4, NULL, &c->metalBytes)) ||
            !(c->dMerged  = mv_alloc(dev, (size_t)nMerged * (size_t)(ms * ms) * H * 4, NULL, &c->metalBytes)) ||
            !(c->dA1      = mv_alloc(dev, (size_t)nMerged * (size_t)c->adapterFC1.rows * 4, NULL, &c->metalBytes)) ||
            !(c->dA2      = mv_alloc(dev, (size_t)nMerged * (size_t)c->adapterFC2.rows * 4, NULL, &c->metalBytes)) ||
            !(c->dOut     = mv_alloc(dev, (size_t)nMerged * (size_t)c->projection.rows * 4, NULL, &c->metalBytes))) {
            return -1;
        }
        c->capNP = nP;
        c->capMerged = nMerged;
        return 0;
    }
}

static void mv_enc_linear(id<MTLComputeCommandEncoder> enc, mv_ctx* c, const mv_linear* l,
                          void* xBuf, void* outBuf, int32_t B, int32_t applyGelu) {
    int mode = (B >= 8) ? c->useMMA : 0; // 0=fp32 tiled, 1=half MMA, 2=f32 MMA
    id<MTLComputePipelineState> pso = nil;
    mv_gemm_params P = {B, l->rows, l->cols, l->hasBias, applyGelu, l->scale2};
    id<MTLBuffer> bx = (__bridge id<MTLBuffer>)xBuf;
    id<MTLBuffer> bw = (__bridge id<MTLBuffer>)l->w;
    id<MTLBuffer> bo = (__bridge id<MTLBuffer>)outBuf;
    id<MTLBuffer> bb = l->bias ? (__bridge id<MTLBuffer>)l->bias : bo;
    if (l->kind == 0) {
        void* p = (mode == 1) ? c->pBF16MMA : (mode == 2 ? c->pBF16MMAF32 : c->pBF16F32);
        pso = (__bridge id<MTLComputePipelineState>)p;
        [enc setComputePipelineState:pso];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bw offset:0 atIndex:1];
        [enc setBuffer:bb offset:0 atIndex:2];
        [enc setBuffer:bo offset:0 atIndex:3];
        [enc setBytes:&P length:sizeof(P) atIndex:4];
    } else {
        id<MTLBuffer> bs = (__bridge id<MTLBuffer>)l->scales;
        void* p = NULL;
        if (l->kind == 1) {
            p = (mode == 1) ? c->pMXFP8MMA : (mode == 2 ? c->pMXFP8MMAF32 : c->pMXFP8F32);
        } else {
            p = (mode == 1) ? c->pNVFP4MMA : (mode == 2 ? c->pNVFP4MMAF32 : c->pNVFP4F32);
        }
        pso = (__bridge id<MTLComputePipelineState>)p;
        [enc setComputePipelineState:pso];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bw offset:0 atIndex:1];
        [enc setBuffer:bs offset:0 atIndex:2];
        [enc setBuffer:bb offset:0 atIndex:3];
        [enc setBuffer:bo offset:0 atIndex:4];
        [enc setBytes:&P length:sizeof(P) atIndex:5];
    }
    NSUInteger gx, gy, tpg;
    if (mode == 2) {
        gx = (NSUInteger)((l->rows + 63) / 64);
        gy = (NSUInteger)((B + 63) / 64);
        tpg = 256;
    } else {
        gx = (NSUInteger)((l->rows + 31) / 32);
        gy = (NSUInteger)((B + 31) / 32);
        tpg = (mode == 1) ? 128 : 256;
    }
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
}

static void mv_enc_ln(id<MTLComputeCommandEncoder> enc, mv_ctx* c, void* xBuf, void* wBuf, void* bBuf, void* outBuf, int32_t B) {
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pLN];
    [enc setBuffer:(__bridge id<MTLBuffer>)xBuf offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)wBuf offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)bBuf offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)outBuf offset:0 atIndex:3];
    [enc setBytes:&c->hidden length:sizeof(int32_t) atIndex:4];
    [enc setBytes:&c->eps length:sizeof(float) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void mv_enc_add(id<MTLComputeCommandEncoder> enc, mv_ctx* c, void* xBuf, void* dBuf, int32_t n) {
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pAdd];
    [enc setBuffer:(__bridge id<MTLBuffer>)xBuf offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)dBuf offset:0 atIndex:1];
    [enc setBytes:&n length:sizeof(int32_t) atIndex:2];
    NSUInteger tg = (NSUInteger)((n + 255) / 256);
    [enc dispatchThreadgroups:MTLSizeMake(tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static int mv_encode(mv_ctx* c, const float* patches, int32_t gridH, int32_t gridW, int32_t ms,
                     float* outHost, char** errOut) {
    @autoreleasepool {
        int32_t nP = gridH * gridW;
        int32_t nMerged = (gridH / ms) * (gridW / ms);
        if (mv_ensure_scratch(c, nP, nMerged, ms) != 0) {
            if (errOut) *errOut = strdup("failed to allocate Metal vision scratch buffers");
            return -1;
        }
        id<MTLBuffer> bPatches = (__bridge id<MTLBuffer>)c->dPatches;
        memcpy([bPatches contents], patches, (size_t)nP * (size_t)c->patchW.cols * sizeof(float));

        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)c->queue;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        mv_enc_linear(enc, c, &c->patchW, c->dPatches, c->dX, nP, 0);

        if (c->posTable) {
            int32_t dims[4] = {gridH, gridW, c->peH, c->peW};
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pAddPos];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dX offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->posTable offset:0 atIndex:1];
            [enc setBytes:dims length:sizeof(dims) atIndex:2];
            [enc setBytes:&c->hidden length:sizeof(int32_t) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nP, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        mv_enc_ln(enc, c, c->dX, c->lnPreW, c->lnPreB, c->dX, nP);

        int32_t bc = 32;
        while (bc > 1 && (2 * bc + 8) * c->headDim * 4 > 30720) bc >>= 1;
        NSUInteger smemBytes = (NSUInteger)((2 * bc + 8) * c->headDim * 4);
        mv_mha_params mp = {nP, c->nHeads, c->headDim, bc, 1.0f / sqrtf((float)c->headDim)};
        int32_t nPH = nP * c->hidden;

        for (int i = 0; i < c->nLayers; ++i) {
            mv_layer* ly = &c->layers[i];
            mv_enc_ln(enc, c, c->dX, ly->norm1W, ly->norm1B, c->dNorm, nP);
            mv_enc_linear(enc, c, &ly->q, c->dNorm, c->dQ, nP, 0);
            mv_enc_linear(enc, c, &ly->k, c->dNorm, c->dK, nP, 0);
            {
                int32_t rDims[4] = {gridH, gridW, c->nHeads, c->headDim};
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pRoPE2D];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dQ offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dK offset:0 atIndex:1];
                [enc setBytes:rDims length:sizeof(rDims) atIndex:2];
                [enc setBytes:&c->ropeTheta length:sizeof(float) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nP, (NSUInteger)c->nHeads, 1)
                    threadsPerThreadgroup:MTLSizeMake((NSUInteger)(c->headDim / 2), 1, 1)];
            }
            mv_enc_linear(enc, c, &ly->v, c->dNorm, c->dV, nP, 0);

            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pMHA];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dQ offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dK offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dV offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dAttn offset:0 atIndex:3];
            [enc setBytes:&mp length:sizeof(mp) atIndex:4];
            [enc setThreadgroupMemoryLength:smemBytes atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((nP + 3) / 4), (NSUInteger)c->nHeads, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            mv_enc_linear(enc, c, &ly->proj, c->dAttn, c->dProj, nP, 0);
            mv_enc_add(enc, c, c->dX, c->dProj, nPH);
            mv_enc_ln(enc, c, c->dX, ly->norm2W, ly->norm2B, c->dNorm, nP);
            mv_enc_linear(enc, c, &ly->fc1, c->dNorm, c->dMLPMid, nP, 1);
            mv_enc_linear(enc, c, &ly->fc2, c->dMLPMid, c->dProj, nP, 0);
            mv_enc_add(enc, c, c->dX, c->dProj, nPH);
        }

        mv_enc_ln(enc, c, c->dX, c->lnPostW, c->lnPostB, c->dX, nP);

        int32_t mDims[4] = {gridH, gridW, ms, c->hidden};
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pMerge];
        [enc setBuffer:(__bridge id<MTLBuffer>)c->dX offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)c->dMerged offset:0 atIndex:1];
        [enc setBytes:mDims length:sizeof(mDims) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nMerged, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        mv_enc_linear(enc, c, &c->adapterFC1, c->dMerged, c->dA1, nMerged, 1);
        mv_enc_linear(enc, c, &c->adapterFC2, c->dA1, c->dA2, nMerged, 1);
        mv_enc_linear(enc, c, &c->projection, c->dA2, c->dOut, nMerged, 0);
        {
            int32_t outH = c->projection.rows;
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pRMSNormUnit];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dOut offset:0 atIndex:0];
            [enc setBytes:&outH length:sizeof(int32_t) atIndex:1];
            [enc setBytes:&c->rmsNormEps length:sizeof(float) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nMerged, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            if (errOut) *errOut = mv_strdup(cb.error ? cb.error.localizedDescription : @"Metal command buffer failed");
            return -1;
        }
        id<MTLBuffer> bOut = (__bridge id<MTLBuffer>)c->dOut;
        memcpy(outHost, [bOut contents], (size_t)nMerged * (size_t)c->projection.rows * sizeof(float));
        return 0;
    }
}
*/
import "C"

import (
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"m31labs.dev/eos/runtime/backends/metal"
)

func init() {
	initVisionAccel = func(v *RealVisionTower) (visionAccelerator, error) {
		return newVisionMetalAccel(v, 2) // default: exact FP32 simdgroup_float8x8 MMA
	}
}

func loadVisionMetalSource() (string, error) {
	return metal.MuseGlimmerVisionMetalSource(), nil
}

type visionMetalAccel struct {
	mu  sync.Mutex
	v   *RealVisionTower
	ctx *C.mv_ctx
}

func kindCode(kind string) (C.int32_t, error) {
	switch kind {
	case "BF16":
		return 0, nil
	case "MXFP8":
		return 1, nil
	case "NVFP4":
		return 2, nil
	default:
		return -1, fmt.Errorf("vision_metal: unsupported linear kind %q", kind)
	}
}

func setMetalLinear(ctx *C.mv_ctx, dst *C.mv_linear, l *realLinear) error {
	kc, err := kindCode(l.kind)
	if err != nil {
		return err
	}
	var wPtr, scPtr unsafe.Pointer
	var bPtr *C.float
	if len(l.data) > 0 {
		wPtr = unsafe.Pointer(&l.data[0])
	}
	if len(l.scales) > 0 {
		scPtr = unsafe.Pointer(&l.scales[0])
	}
	if len(l.bias) > 0 {
		bPtr = (*C.float)(unsafe.Pointer(&l.bias[0]))
	}
	rc := C.mv_set_linear(ctx, dst, kc, C.int32_t(l.rows), C.int32_t(l.cols),
		wPtr, C.size_t(len(l.data)), scPtr, C.size_t(len(l.scales)),
		C.float(l.scale2), bPtr, C.size_t(len(l.bias)))
	runtime.KeepAlive(l.data)
	runtime.KeepAlive(l.scales)
	runtime.KeepAlive(l.bias)
	if rc != 0 {
		return fmt.Errorf("vision_metal: failed to upload linear (%s %dx%d)", l.kind, l.rows, l.cols)
	}
	return nil
}

func allocMetalF32(ctx *C.mv_ctx, f []float32) (unsafe.Pointer, error) {
	if len(f) == 0 {
		return nil, nil
	}
	p := C.mv_alloc_f32(ctx, (*C.float)(unsafe.Pointer(&f[0])), C.size_t(len(f)))
	runtime.KeepAlive(f)
	if p == nil {
		return nil, fmt.Errorf("vision_metal: failed to allocate %d float32s", len(f))
	}
	return p, nil
}

func newVisionMetalAccel(v *RealVisionTower, mmaMode int) (*visionMetalAccel, error) {
	src, err := loadVisionMetalSource()
	if err != nil {
		return nil, err
	}
	peH := v.Config.VisionConfig.PosEmbHeight
	peW := v.Config.VisionConfig.PosEmbWidth
	if peH <= 0 || peW <= 0 || len(v.posTable) != peH*peW*v.hidden {
		peH, peW = 32, 32
	}
	mmaFlag := C.int32_t(mmaMode)
	cSrc := C.CString(src)
	defer C.free(unsafe.Pointer(cSrc))
	var cErr *C.char
	ctx := C.mv_create(cSrc, C.int32_t(len(v.layers)), C.int32_t(v.hidden), C.int32_t(v.inter),
		C.int32_t(v.nHeads), C.int32_t(v.headDim), C.int32_t(peH), C.int32_t(peW),
		C.float(v.layerNormEp), C.float(v.ropeTheta), C.float(v.rmsNormEps), mmaFlag, &cErr)
	if ctx == nil {
		msg := "unknown error"
		if cErr != nil {
			msg = C.GoString(cErr)
			C.free(unsafe.Pointer(cErr))
		}
		return nil, fmt.Errorf("vision_metal: %s", msg)
	}
	cleanup := true
	defer func() {
		if cleanup {
			C.mv_destroy(ctx)
		}
	}()

	if err := setMetalLinear(ctx, &ctx.patchW, &v.patchW); err != nil {
		return nil, err
	}
	if len(v.posTable) == peH*peW*v.hidden {
		if ctx.posTable, err = allocMetalF32(ctx, v.posTable); err != nil {
			return nil, err
		}
	}
	if ctx.lnPreW, err = allocMetalF32(ctx, v.lnPreW); err != nil {
		return nil, err
	}
	if ctx.lnPreB, err = allocMetalF32(ctx, v.lnPreB); err != nil {
		return nil, err
	}
	if ctx.lnPostW, err = allocMetalF32(ctx, v.lnPostW); err != nil {
		return nil, err
	}
	if ctx.lnPostB, err = allocMetalF32(ctx, v.lnPostB); err != nil {
		return nil, err
	}
	layersSlice := unsafe.Slice(ctx.layers, len(v.layers))
	for i := range v.layers {
		srcL := &v.layers[i]
		dstL := &layersSlice[i]
		if dstL.norm1W, err = allocMetalF32(ctx, srcL.norm1W); err != nil {
			return nil, err
		}
		if dstL.norm1B, err = allocMetalF32(ctx, srcL.norm1B); err != nil {
			return nil, err
		}
		if dstL.norm2W, err = allocMetalF32(ctx, srcL.norm2W); err != nil {
			return nil, err
		}
		if dstL.norm2B, err = allocMetalF32(ctx, srcL.norm2B); err != nil {
			return nil, err
		}
		if err := setMetalLinear(ctx, &dstL.q, &srcL.q); err != nil {
			return nil, err
		}
		if err := setMetalLinear(ctx, &dstL.k, &srcL.k); err != nil {
			return nil, err
		}
		if err := setMetalLinear(ctx, &dstL.v, &srcL.v); err != nil {
			return nil, err
		}
		if err := setMetalLinear(ctx, &dstL.proj, &srcL.proj); err != nil {
			return nil, err
		}
		if err := setMetalLinear(ctx, &dstL.fc1, &srcL.fc1); err != nil {
			return nil, err
		}
		if err := setMetalLinear(ctx, &dstL.fc2, &srcL.fc2); err != nil {
			return nil, err
		}
	}
	if err := setMetalLinear(ctx, &ctx.adapterFC1, &v.adapterFC1); err != nil {
		return nil, err
	}
	if err := setMetalLinear(ctx, &ctx.adapterFC2, &v.adapterFC2); err != nil {
		return nil, err
	}
	if err := setMetalLinear(ctx, &ctx.projection, &v.projection); err != nil {
		return nil, err
	}

	cleanup = false
	return &visionMetalAccel{v: v, ctx: ctx}, nil
}

func (a *visionMetalAccel) name() string { return "metal" }

func (a *visionMetalAccel) metalBytes() uint64 {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.ctx == nil {
		return 0
	}
	return uint64(a.ctx.metalBytes)
}

func (a *visionMetalAccel) encodeImage(patches []float32, gridH, gridW int) ([][]float32, error) {
	nP := gridH * gridW
	if nP <= 0 || len(patches) != nP*a.v.patchW.cols {
		return nil, fmt.Errorf("invalid patches len=%d for grid %dx%d (patchDim=%d)", len(patches), gridH, gridW, a.v.patchW.cols)
	}
	ms := a.v.Config.VisionConfig.MergeSize
	if ms <= 0 {
		ms = 2
	}
	if gridH%ms != 0 || gridW%ms != 0 {
		return nil, fmt.Errorf("grid %dx%d must be divisible by merge_size=%d", gridH, gridW, ms)
	}
	nMerged := (gridH / ms) * (gridW / ms)
	outRows := a.v.projection.rows
	flat := make([]float32, nMerged*outRows)

	a.mu.Lock()
	defer a.mu.Unlock()
	if a.ctx == nil {
		return nil, fmt.Errorf("vision_metal: accelerator closed")
	}
	var cErr *C.char
	rc := C.mv_encode(a.ctx, (*C.float)(unsafe.Pointer(&patches[0])),
		C.int32_t(gridH), C.int32_t(gridW), C.int32_t(ms),
		(*C.float)(unsafe.Pointer(&flat[0])), &cErr)
	runtime.KeepAlive(patches)
	runtime.KeepAlive(flat)
	if rc != 0 {
		msg := "unknown error"
		if cErr != nil {
			msg = C.GoString(cErr)
			C.free(unsafe.Pointer(cErr))
		}
		return nil, fmt.Errorf("vision_metal: %s", msg)
	}
	out := make([][]float32, nMerged)
	for i := 0; i < nMerged; i++ {
		out[i] = flat[i*outRows : (i+1)*outRows]
	}
	return out, nil
}

func (a *visionMetalAccel) close() {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.ctx != nil {
		C.mv_destroy(a.ctx)
		a.ctx = nil
	}
}
