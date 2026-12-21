//go:build darwin && cgo

package metal

/*
#cgo CFLAGS: -x objective-c -fobjc-arc
#cgo LDFLAGS: -framework Metal -framework Foundation

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t n;
    uint32_t h;
    float eps;
    uint32_t useLap;
    uint32_t useGlob;
    uint32_t useEdgeWeight;
} EosNeDOAggParams;

typedef struct {
    uint32_t n;
    uint32_t inner;
    uint32_t width;
    uint32_t act;
    uint32_t hasResidual;
} EosNeDOLinearParams;

typedef struct {
    uint32_t n;
    uint32_t f;
    uint32_t h;
    float eps;
    float limit;
    float low;
    float high;
} EosNeDOScaleParams;

typedef struct {
    void *device;
    void *queue;
    void *pRMSWarp;
    void *pPackV1;
    void *pV4Stats;
    void *pV4Pack;
    void *pGlobMean;
    void *pNorm;
    void *pNormAgg;
    void *pLinearF32;
    void *pLinearMMA;
    void *pLinearMMA64;
    void *pScale;
    void *pOutV1;
    void *pOutLocal;
    void *pOutV4Skip;
} EosNeDOMetalCtx;

typedef struct {
    uint32_t offW;
    uint32_t offB;
    uint32_t offWH;
    uint32_t offLNWeight;
    uint32_t offLNBias;
    uint32_t offAggW1;
    uint32_t offAggB1;
    uint32_t offAggW1H;
    uint32_t offAggW2;
    uint32_t offAggB2;
    uint32_t offAggW2H;
} EosNeDOAggLayerOff;

typedef struct {
    uint32_t n;
    uint32_t h;
    uint32_t f;
    uint32_t kHis;
    uint32_t numAgg;
    uint32_t aggIn;
    uint32_t dirOutDim;
    uint32_t isV4;
    uint32_t useCurv;
    uint32_t useLap;
    uint32_t useGlob;
    uint32_t useEdgeWeight;
    uint32_t useLocalScale;
    uint32_t useResidualSkip;
    uint32_t useMMA;
    float lnEps;
    float rmsEps;
    float maxLogDelta;
    float sMin;
    float sMax;
    float localScaleMax;

    uint32_t encW1, encB1, encW1H;
    uint32_t encW2, encB2, encW2H;
    uint32_t dirLNWeight, dirLNBias;
    uint32_t dirW1, dirB1, dirW1H;
    uint32_t dirW2, dirB2, dirW2H;
    uint32_t scaleLNWeight, scaleLNBias;
    uint32_t scaleW1, scaleB1;
    uint32_t scaleW2, scaleB2;

    EosNeDOAggLayerOff agg[4];
} EosNeDORunDesc;

static char *eos_nedo_dup_err(NSString *s) {
    if (!s) return NULL;
    const char *c = [s UTF8String];
    return c ? strdup(c) : NULL;
}

static int eos_nedo_ctx_create(const char *src, EosNeDOMetalCtx **outCtx, char **errOut) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            *errOut = strdup("Metal device unavailable");
            return -1;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) {
            *errOut = strdup("newCommandQueue failed");
            return -1;
        }
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
        if (!lib) {
            *errOut = eos_nedo_dup_err(err ? err.localizedDescription : @"failed to compile nedo_metal.metal");
            return -1;
        }
        id<MTLComputePipelineState> (^mk)(NSString *) = ^id<MTLComputePipelineState>(NSString *name) {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) return nil;
            NSError *pe = nil;
            return [dev newComputePipelineStateWithFunction:fn error:&pe];
        };
        EosNeDOMetalCtx *c = (EosNeDOMetalCtx *)calloc(1, sizeof(EosNeDOMetalCtx));
        id<MTLComputePipelineState> pRMS = mk(@"nedo_rms_reduce_warp");
        id<MTLComputePipelineState> pPack = mk(@"nedo_pack_v1");
        id<MTLComputePipelineState> pV4S = mk(@"nedo_v4_reduce_stats");
        id<MTLComputePipelineState> pV4P = mk(@"nedo_v4_pack_precond");
        id<MTLComputePipelineState> pGM = mk(@"nedo_global_mean");
        id<MTLComputePipelineState> pNrm = mk(@"nedo_norm");
        id<MTLComputePipelineState> pAgg = mk(@"nedo_v4_norm_lap_glob_weighted");
        id<MTLComputePipelineState> pLin = mk(@"nedo_linear_f32");
        id<MTLComputePipelineState> pMMA = mk(@"nedo_linear_mma_f32");
        id<MTLComputePipelineState> pMMA64 = mk(@"nedo_linear_mma64_f32");
        id<MTLComputePipelineState> pSc = mk(@"nedo_scale");
        id<MTLComputePipelineState> pOV1 = mk(@"nedo_output_v1");
        id<MTLComputePipelineState> pOL = mk(@"nedo_output_local_scale");
        id<MTLComputePipelineState> pOS = mk(@"nedo_v4_output_newton_skip");
        if (!pRMS || !pPack || !pV4S || !pV4P || !pGM || !pNrm || !pAgg || !pLin || !pMMA || !pMMA64 || !pSc || !pOV1 || !pOL || !pOS) {
            free(c);
            *errOut = strdup("missing NeDO Metal kernel pipeline");
            return -2;
        }
        c->device = (__bridge_retained void *)dev;
        c->queue = (__bridge_retained void *)q;
        c->pRMSWarp = (__bridge_retained void *)pRMS;
        c->pPackV1 = (__bridge_retained void *)pPack;
        c->pV4Stats = (__bridge_retained void *)pV4S;
        c->pV4Pack = (__bridge_retained void *)pV4P;
        c->pGlobMean = (__bridge_retained void *)pGM;
        c->pNorm = (__bridge_retained void *)pNrm;
        c->pNormAgg = (__bridge_retained void *)pAgg;
        c->pLinearF32 = (__bridge_retained void *)pLin;
        c->pLinearMMA = (__bridge_retained void *)pMMA;
        c->pLinearMMA64 = (__bridge_retained void *)pMMA64;
        c->pScale = (__bridge_retained void *)pSc;
        c->pOutV1 = (__bridge_retained void *)pOV1;
        c->pOutLocal = (__bridge_retained void *)pOL;
        c->pOutV4Skip = (__bridge_retained void *)pOS;
        *outCtx = c;
        return 0;
    }
}

static void eos_nedo_rel(void *p) {
    if (p) (void)(__bridge_transfer id)p;
}

static void eos_nedo_ctx_destroy(EosNeDOMetalCtx *c) {
    if (!c) return;
    eos_nedo_rel(c->pOutV4Skip);
    eos_nedo_rel(c->pOutLocal);
    eos_nedo_rel(c->pOutV1);
    eos_nedo_rel(c->pScale);
    eos_nedo_rel(c->pLinearMMA64);
    eos_nedo_rel(c->pLinearMMA);
    eos_nedo_rel(c->pLinearF32);
    eos_nedo_rel(c->pNormAgg);
    eos_nedo_rel(c->pNorm);
    eos_nedo_rel(c->pGlobMean);
    eos_nedo_rel(c->pV4Pack);
    eos_nedo_rel(c->pV4Stats);
    eos_nedo_rel(c->pPackV1);
    eos_nedo_rel(c->pRMSWarp);
    eos_nedo_rel(c->queue);
    eos_nedo_rel(c->device);
    free(c);
}

static void *eos_nedo_alloc(EosNeDOMetalCtx *c, const void *data, size_t nBytes) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)c->device;
        id<MTLBuffer> b = data
            ? [dev newBufferWithBytes:data length:nBytes options:MTLResourceStorageModeShared]
            : [dev newBufferWithLength:nBytes options:MTLResourceStorageModeShared];
        if (!b) return NULL;
        return (__bridge_retained void *)b;
    }
}

static void *eos_nedo_contents(void *buf) {
    return [(__bridge id<MTLBuffer>)buf contents];
}

static inline void eos_nedo_enc_linear(
    id<MTLComputeCommandEncoder> e,
    EosNeDOMetalCtx *c,
    id<MTLBuffer> x,
    id<MTLBuffer> wF32,
    id<MTLBuffer> wH,
    uint32_t wOffF32,
    uint32_t bOffF32,
    uint32_t wOffH,
    id<MTLBuffer> residual,
    id<MTLBuffer> y,
    uint32_t n, uint32_t inner, uint32_t width, uint32_t act, uint32_t hasResidual, uint32_t useMMA)
{
    EosNeDOLinearParams lp;
    lp.n = n;
    lp.inner = inner;
    lp.width = width;
    lp.act = act;
    lp.hasResidual = hasResidual;

    if (useMMA && n >= 32u && (inner % 16u == 0u) && (width % 16u == 0u)) {
        bool use64 = (n >= 64u && width >= 64u);
        id<MTLComputePipelineState> ps = (__bridge id<MTLComputePipelineState>)(use64 ? c->pLinearMMA64 : c->pLinearMMA);
        uint32_t tile = use64 ? 64u : 32u;
        [e setComputePipelineState:ps];
        [e setBuffer:x offset:0 atIndex:0];
        [e setBuffer:wH offset:(size_t)wOffH * 2u atIndex:1];
        [e setBuffer:wF32 offset:(size_t)bOffF32 * 4u atIndex:2];
        [e setBuffer:residual offset:0 atIndex:3];
        [e setBuffer:y offset:0 atIndex:4];
        [e setBytes:&lp length:sizeof(lp) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake((width + tile - 1u) / tile, (n + tile - 1u) / tile, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    [e setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pLinearF32];
    [e setBuffer:x offset:0 atIndex:0];
    [e setBuffer:wF32 offset:(size_t)wOffF32 * 4u atIndex:1];
    [e setBuffer:wF32 offset:(size_t)bOffF32 * 4u atIndex:2];
    [e setBuffer:residual offset:0 atIndex:3];
    [e setBuffer:y offset:0 atIndex:4];
    [e setBytes:&lp length:sizeof(lp) atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake((width + 31u) / 32u, (n + 3u) / 4u, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

// Execute the entire NeDO v1 / v2 / v3 / v4 forward pass in a single Metal command buffer.
static int eos_nedo_forward_1cb(
    EosNeDOMetalCtx *c,
    const EosNeDORunDesc *d,
    void *wF32Ptr, void *wHPtr,
    void *rowPtrPtr, void *colIdxPtr,
    void *inPtr, void *outPtr,
    void *widePtr, void *aPtr, void *bPtr, void *v1Ptr, void *gmeanPtr,
    void *dirRawPtr,
    void *diagHPtr, void *pCurrPtr, void *sqrtDiagPtr, void *logDiagPtr, void *statsPtr)
{
    @autoreleasepool {
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)c->queue;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        if (!cb) return 1;
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        if (!e) return 2;

        id<MTLBuffer> wF32 = (__bridge id<MTLBuffer>)wF32Ptr;
        id<MTLBuffer> wH = (__bridge id<MTLBuffer>)wHPtr;
        id<MTLBuffer> rowPtr = (__bridge id<MTLBuffer>)rowPtrPtr;
        id<MTLBuffer> colIdx = (__bridge id<MTLBuffer>)colIdxPtr;
        id<MTLBuffer> inB = (__bridge id<MTLBuffer>)inPtr;
        id<MTLBuffer> outB = (__bridge id<MTLBuffer>)outPtr;
        id<MTLBuffer> wide = (__bridge id<MTLBuffer>)widePtr;
        id<MTLBuffer> bufA = (__bridge id<MTLBuffer>)aPtr;
        id<MTLBuffer> bufB = (__bridge id<MTLBuffer>)bPtr;
        id<MTLBuffer> bufV1 = (__bridge id<MTLBuffer>)v1Ptr;
        id<MTLBuffer> gmean = (__bridge id<MTLBuffer>)gmeanPtr;
        id<MTLBuffer> dirRaw = dirRawPtr ? (__bridge id<MTLBuffer>)dirRawPtr : outB;
        id<MTLBuffer> diagH = diagHPtr ? (__bridge id<MTLBuffer>)diagHPtr : inB;
        id<MTLBuffer> pCurr = pCurrPtr ? (__bridge id<MTLBuffer>)pCurrPtr : inB;
        id<MTLBuffer> sqrtDiag = sqrtDiagPtr ? (__bridge id<MTLBuffer>)sqrtDiagPtr : inB;
        id<MTLBuffer> logDiag = logDiagPtr ? (__bridge id<MTLBuffer>)logDiagPtr : inB;
        id<MTLBuffer> stats = statsPtr ? (__bridge id<MTLBuffer>)statsPtr : inB;

        uint32_t n = d->n, h = d->h, f = d->f;
        uint32_t normTG = ((h + 31u) / 32u) * 32u;
        if (normTG < 32u) normTG = 32u;

        // 1. Stats + Pack
        if (d->isV4) {
            [e setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pV4Stats];
            [e setBuffer:inB offset:0 atIndex:0];
            [e setBuffer:diagH offset:0 atIndex:1];
            [e setBuffer:pCurr offset:0 atIndex:2];
            [e setBuffer:sqrtDiag offset:0 atIndex:3];
            [e setBuffer:logDiag offset:0 atIndex:4];
            [e setBuffer:stats offset:0 atIndex:5];
            [e setBytes:&n length:4 atIndex:6];
            [e setBytes:&d->rmsEps length:4 atIndex:7];
            [e setBytes:&d->useCurv length:4 atIndex:8];
            [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (d->useCurv && f >= 3u + 6u * d->kHis + 4u) {
                [e setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pV4Pack];
                [e setBuffer:inB offset:0 atIndex:0];
                [e setBuffer:diagH offset:0 atIndex:1];
                [e setBuffer:pCurr offset:0 atIndex:2];
                [e setBuffer:logDiag offset:0 atIndex:3];
                [e setBuffer:stats offset:0 atIndex:4];
                [e setBuffer:wide offset:0 atIndex:5];
                [e setBytes:&n length:4 atIndex:6];
                [e setBytes:&d->kHis length:4 atIndex:7];
                [e setBytes:&f length:4 atIndex:8];
                [e setBytes:&d->rmsEps length:4 atIndex:9];
                [e dispatchThreadgroups:MTLSizeMake((n + 127u) / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                uint32_t nf = n * f;
                [e setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pPackV1];
                [e setBuffer:inB offset:0 atIndex:0];
                [e setBuffer:wide offset:0 atIndex:1];
                [e setBytes:&n length:4 atIndex:2];
                [e setBytes:&f length:4 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((nf + 127u) / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        } else {
            uint32_t n3 = 3u * n;
            [e setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pRMSWarp];
            [e setBuffer:inB offset:0 atIndex:0];
            [e setBuffer:inB offset:(size_t)(n * f) * 4u atIndex:1];
            [e setBytes:&n3 length:4 atIndex:2];
            [e setBytes:&d->rmsEps length:4 atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            uint32_t nf = n * f;
            [e setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pPackV1];
            [e setBuffer:inB offset:0 atIndex:0];
            [e setBuffer:wide offset:0 atIndex:1];
            [e setBytes:&n length:4 atIndex:2];
            [e setBytes:&f length:4 atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((nf + 127u) / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        // 2. Encoder MLP: wide -> bufB (GELU) -> bufA (linear)
        eos_nedo_enc_linear(e, c, wide, wF32, wH, d->encW1, d->encB1, d->encW1H, bufA, bufB, n, f, h, 1u, 0u, d->useMMA);
        eos_nedo_enc_linear(e, c, bufB, wF32, wH, d->encW2, d->encB2, d->encW2H, bufA, bufA, n, h, h, 0u, 0u, d->useMMA);

        // 3. Aggregation layers (ping-pong bufA <-> bufV1)
        id<MTLBuffer> cur = bufA;
        id<MTLBuffer> next = bufV1;
        for (uint32_t l = 0u; l < d->numAgg; ++l) {
            EosNeDOAggLayerOff lo = d->agg[l];
            if (d->useGlob) {
                [e setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pGlobMean];
                [e setBuffer:cur offset:0 atIndex:0];
                [e setBuffer:gmean offset:0 atIndex:1];
                [e setBytes:&n length:4 atIndex:2];
                [e setBytes:&h length:4 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(h, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            EosNeDOAggParams ap;
            ap.n = n; ap.h = h; ap.eps = d->lnEps;
            ap.useLap = d->useLap; ap.useGlob = d->useGlob; ap.useEdgeWeight = d->useEdgeWeight;
            [e setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pNormAgg];
            [e setBuffer:cur offset:0 atIndex:0];
            [e setBuffer:rowPtr offset:0 atIndex:1];
            [e setBuffer:colIdx offset:0 atIndex:2];
            [e setBuffer:sqrtDiag offset:0 atIndex:3];
            [e setBuffer:gmean offset:0 atIndex:4];
            [e setBuffer:wF32 offset:(size_t)lo.offLNWeight * 4u atIndex:5];
            [e setBuffer:wF32 offset:(size_t)lo.offLNBias * 4u atIndex:6];
            [e setBuffer:bufB offset:0 atIndex:7];
            [e setBytes:&ap length:sizeof(ap) atIndex:8];
            [e dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(normTG, 1, 1)];

            eos_nedo_enc_linear(e, c, bufB, wF32, wH, lo.offAggW1, lo.offAggB1, lo.offAggW1H, cur, wide, n, d->aggIn, 4u * h, 1u, 0u, d->useMMA);
            eos_nedo_enc_linear(e, c, wide, wF32, wH, lo.offAggW2, lo.offAggB2, lo.offAggW2H, cur, next, n, 4u * h, h, 0u, 1u, d->useMMA);

            id<MTLBuffer> tmp = cur;
            cur = next;
            next = tmp;
        }

        // 4. Direction LayerNorm + Scale head
        id<MTLBuffer> vFinal = cur;
        [e setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pNorm];
        [e setBuffer:vFinal offset:0 atIndex:0];
        [e setBuffer:wF32 offset:(size_t)d->dirLNWeight * 4u atIndex:1];
        [e setBuffer:wF32 offset:(size_t)d->dirLNBias * 4u atIndex:2];
        [e setBuffer:bufB offset:0 atIndex:3];
        [e setBytes:&n length:4 atIndex:4];
        [e setBytes:&h length:4 atIndex:5];
        [e setBytes:&d->lnEps length:4 atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(normTG, 1, 1)];

        EosNeDOScaleParams sp;
        sp.n = n; sp.f = f; sp.h = h;
        sp.eps = d->lnEps; sp.limit = d->maxLogDelta;
        sp.low = d->sMin; sp.high = d->sMax;
        [e setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pScale];
        [e setBuffer:vFinal offset:0 atIndex:0];
        [e setBuffer:inB offset:0 atIndex:1];
        [e setBuffer:wF32 offset:(size_t)d->scaleLNWeight * 4u atIndex:2];
        [e setBuffer:wF32 offset:(size_t)d->scaleLNBias * 4u atIndex:3];
        [e setBuffer:wF32 offset:(size_t)d->scaleW1 * 4u atIndex:4];
        [e setBuffer:wF32 offset:(size_t)d->scaleB1 * 4u atIndex:5];
        [e setBuffer:wF32 offset:(size_t)d->scaleW2 * 4u atIndex:6];
        [e setBuffer:wF32 offset:(size_t)d->scaleB2 * 4u atIndex:7];
        [e setBuffer:outB offset:0 atIndex:8];
        [e setBytes:&sp length:sizeof(sp) atIndex:9];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(normTG, 1, 1)];

        // 5. Direction MLP: bufB -> bufA (GELU) -> output head
        eos_nedo_enc_linear(e, c, bufB, wF32, wH, d->dirW1, d->dirB1, d->dirW1H, bufA, bufA, n, h, h, 1u, 0u, d->useMMA);

        if (d->useResidualSkip && d->dirOutDim == 5u) {
            eos_nedo_enc_linear(e, c, bufA, wF32, wH, d->dirW2, d->dirB2, d->dirW2H, dirRaw, dirRaw, n, h, 5u, 0u, 0u, 0u);
            [e setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pOutV4Skip];
            [e setBuffer:dirRaw offset:0 atIndex:0];
            [e setBuffer:pCurr offset:0 atIndex:1];
            [e setBuffer:outB offset:(size_t)(3u * n) * 4u atIndex:2];
            [e setBuffer:stats offset:4u atIndex:3];
            [e setBytes:&d->localScaleMax length:4 atIndex:4];
            [e setBuffer:outB offset:0 atIndex:5];
            [e setBytes:&n length:4 atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake((n + 127u) / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (d->useLocalScale) {
            [e setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pOutLocal];
            [e setBuffer:bufA offset:0 atIndex:0];
            [e setBuffer:wF32 offset:(size_t)d->dirW2 * 4u atIndex:1];
            [e setBuffer:wF32 offset:(size_t)d->dirB2 * 4u atIndex:2];
            [e setBuffer:outB offset:0 atIndex:3];
            [e setBytes:&n length:4 atIndex:4];
            [e setBytes:&h length:4 atIndex:5];
            [e setBytes:&d->localScaleMax length:4 atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake((n + 127u) / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            uint32_t n3 = n * 3u;
            [e setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pOutV1];
            [e setBuffer:bufA offset:0 atIndex:0];
            [e setBuffer:wF32 offset:(size_t)d->dirW2 * 4u atIndex:1];
            [e setBuffer:wF32 offset:(size_t)d->dirB2 * 4u atIndex:2];
            [e setBuffer:outB offset:0 atIndex:3];
            [e setBytes:&n length:4 atIndex:4];
            [e setBytes:&h length:4 atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake((n3 + 127u) / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return (cb.status != MTLCommandBufferStatusCompleted) ? 3 : 0;
    }
}
*/
import "C"

import (
	"fmt"
	"math"
	"os"
	"slices"
	"sync"
	"unsafe"

	"m31labs.dev/eos/runtime/nedo"
)

// NeDOMetalRunner executes NeDO v1/v2/v3/v4 inference in a single Metal command
// buffer using unified shared buffers and simdgroup_half8x8 MMA linear layers.
type NeDOMetalRunner struct {
	mu   sync.Mutex
	ctx  *C.EosNeDOMetalCtx
	w    *nedo.Weights
	cfg  nedo.Config
	n    int
	desc C.EosNeDORunDesc
	csrR []uint32
	csrC []uint32

	wF32, wH                 unsafe.Pointer
	rowPtr, colIdx           unsafe.Pointer
	inBuf, outBuf            unsafe.Pointer
	wide, bufA, bufB, bufV1  unsafe.Pointer
	gmean, dirRaw            unsafe.Pointer
	diagH, pCurr             unsafe.Pointer
	sqrtDiag, logDiag, stats unsafe.Pointer

	inSlice    []float32
	outSlice   []float32
	diagSlice  []float32
	statsSlice []float32
	closed     bool
}

var _ nedo.Predictor = (*NeDOMetalRunner)(nil)

func float32ToHalfBits(value float32) uint16 {
	bits := math.Float32bits(value)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xff) - 127 + 15
	mant := bits & 0x7fffff
	switch {
	case exp <= 0:
		if exp < -10 {
			return sign
		}
		mant |= 0x800000
		shift := uint32(14 - exp)
		half := uint16(mant >> shift)
		if (mant>>(shift-1))&1 != 0 {
			half++
		}
		return sign | half
	case exp >= 0x1f:
		if mant == 0 {
			return sign | 0x7c00
		}
		return sign | 0x7c00 | uint16(mant>>13)
	default:
		halfExp := uint16(exp) << 10
		halfMant := uint16(mant >> 13)
		if mant&0x00001000 != 0 {
			halfMant++
			if halfMant&0x0400 != 0 {
				halfMant = 0
				halfExp += 0x0400
				if halfExp >= 0x7c00 {
					halfExp = 0x7c00
				}
			}
		}
		return sign | halfExp | halfMant
	}
}

// NewNeDOMetalRunner compiles the embedded NeDO Metal 4 shader library and
// allocates shared unified-memory buffers for the given weights and CSR mesh.
func NewNeDOMetalRunner(w *nedo.Weights, rowPtr, colIdx []uint32) (*NeDOMetalRunner, error) {
	if w == nil {
		return nil, fmt.Errorf("metal nedo: nil weights")
	}
	flat, off, err := w.PackFlatWeights()
	if err != nil {
		return nil, err
	}
	n := len(rowPtr) - 1
	if n <= 0 {
		return nil, fmt.Errorf("metal nedo: invalid CSR rowPtr len %d", len(rowPtr))
	}
	if int(rowPtr[n]) > len(colIdx) {
		return nil, fmt.Errorf("metal nedo: csr rowPtr[%d]=%d exceeds colIdx len %d", n, rowPtr[n], len(colIdx))
	}
	cfg := w.Config
	if cfg.EffectiveAggLayers() > 4 {
		return nil, fmt.Errorf("metal nedo: num_agg_layers %d > 4", cfg.EffectiveAggLayers())
	}

	csrc := C.CString(nedoMetalSource)
	defer C.free(unsafe.Pointer(csrc))
	var ctx *C.EosNeDOMetalCtx
	var cerr *C.char
	if rc := C.eos_nedo_ctx_create(csrc, &ctx, &cerr); rc != 0 {
		msg := "init failed"
		if cerr != nil {
			msg = C.GoString(cerr)
			C.free(unsafe.Pointer(cerr))
		}
		return nil, fmt.Errorf("metal nedo: %s", msg)
	}

	// Pack FP16 mirrors of every matrix used by simdgroup_half8x8 MMA.
	wH := make([]uint16, 0, len(flat))
	appendH := func(src []float32) C.uint32_t {
		o := C.uint32_t(len(wH))
		for _, v := range src {
			wH = append(wH, float32ToHalfBits(v))
		}
		return o
	}

	sMin, sMax := cfg.EffectiveScaleBounds()
	isV4 := cfg.CurvaturePrecond || cfg.EdgeWeightAgg || cfg.ResidualSkip
	b2u := func(b bool) C.uint32_t {
		if b {
			return 1
		}
		return 0
	}
	useMMA := os.Getenv("EOS_NEDO_METAL_NO_MMA") != "1"
	desc := C.EosNeDORunDesc{
		n:               C.uint32_t(n),
		h:               C.uint32_t(cfg.LatentDim),
		f:               C.uint32_t(cfg.InputDim),
		kHis:            C.uint32_t(cfg.KHis),
		numAgg:          C.uint32_t(cfg.EffectiveAggLayers()),
		aggIn:           C.uint32_t(cfg.AggInputDim()),
		dirOutDim:       C.uint32_t(cfg.DirOutDim()),
		isV4:            b2u(isV4),
		useCurv:         b2u(cfg.CurvaturePrecond),
		useLap:          b2u(cfg.LaplacianAgg),
		useGlob:         b2u(cfg.GlobalContext),
		useEdgeWeight:   b2u(cfg.EdgeWeightAgg),
		useLocalScale:   b2u(cfg.LocalScale),
		useResidualSkip: b2u(cfg.ResidualSkip),
		useMMA:          b2u(useMMA),
		lnEps:           C.float(cfg.LayerNormEps),
		rmsEps:          C.float(cfg.RMSEps),
		maxLogDelta:     C.float(cfg.MaxLogScaleDelta),
		sMin:            C.float(sMin),
		sMax:            C.float(sMax),
		localScaleMax:   C.float(cfg.EffectiveLocalScaleMax()),

		encW1:  C.uint32_t(off.EncW1),
		encB1:  C.uint32_t(off.EncB1),
		encW1H: appendH(w.EncW1),
		encW2:  C.uint32_t(off.EncW2),
		encB2:  C.uint32_t(off.EncB2),
		encW2H: appendH(w.EncW2),

		dirLNWeight: C.uint32_t(off.DirLNWeight),
		dirLNBias:   C.uint32_t(off.DirLNBias),
		dirW1:       C.uint32_t(off.DirW1),
		dirB1:       C.uint32_t(off.DirB1),
		dirW1H:      appendH(w.DirW1),
		dirW2:       C.uint32_t(off.DirW2),
		dirB2:       C.uint32_t(off.DirB2),
		dirW2H:      appendH(w.DirW2),

		scaleLNWeight: C.uint32_t(off.ScaleLNWeight),
		scaleLNBias:   C.uint32_t(off.ScaleLNBias),
		scaleW1:       C.uint32_t(off.ScaleW1),
		scaleB1:       C.uint32_t(off.ScaleB1),
		scaleW2:       C.uint32_t(off.ScaleW2),
		scaleB2:       C.uint32_t(off.ScaleB2),
	}
	for l := 0; l < cfg.EffectiveAggLayers(); l++ {
		if l == 0 {
			desc.agg[l] = C.EosNeDOAggLayerOff{
				offLNWeight: C.uint32_t(off.AggLNWeight),
				offLNBias:   C.uint32_t(off.AggLNBias),
				offAggW1:    C.uint32_t(off.AggW1),
				offAggB1:    C.uint32_t(off.AggB1),
				offAggW1H:   appendH(w.AggW1),
				offAggW2:    C.uint32_t(off.AggW2),
				offAggB2:    C.uint32_t(off.AggB2),
				offAggW2H:   appendH(w.AggW2),
			}
		} else {
			eo := off.ExtraAgg[l-1]
			ew := w.ExtraAgg[l-1]
			desc.agg[l] = C.EosNeDOAggLayerOff{
				offLNWeight: C.uint32_t(eo.LNWeight),
				offLNBias:   C.uint32_t(eo.LNBias),
				offAggW1:    C.uint32_t(eo.W1),
				offAggB1:    C.uint32_t(eo.B1),
				offAggW1H:   appendH(ew.W1),
				offAggW2:    C.uint32_t(eo.W2),
				offAggB2:    C.uint32_t(eo.B2),
				offAggW2H:   appendH(ew.W2),
			}
		}
	}

	h, f := cfg.LatentDim, cfg.InputDim
	inLen, outLen := n*f+2, n*3+2
	var colPtr unsafe.Pointer
	if len(colIdx) > 0 {
		colPtr = unsafe.Pointer(&colIdx[0])
	}
	colBytes := max(4, len(colIdx)*4)
	r := &NeDOMetalRunner{
		ctx:    ctx,
		w:      w,
		cfg:    cfg,
		n:      n,
		desc:   desc,
		csrR:   slices.Clone(rowPtr),
		csrC:   slices.Clone(colIdx),
		wF32:   C.eos_nedo_alloc(ctx, unsafe.Pointer(&flat[0]), C.size_t(len(flat)*4)),
		wH:     C.eos_nedo_alloc(ctx, unsafe.Pointer(&wH[0]), C.size_t(len(wH)*2)),
		rowPtr: C.eos_nedo_alloc(ctx, unsafe.Pointer(&rowPtr[0]), C.size_t(len(rowPtr)*4)),
		colIdx: C.eos_nedo_alloc(ctx, colPtr, C.size_t(colBytes)),
		inBuf:  C.eos_nedo_alloc(ctx, nil, C.size_t(inLen*4)),
		outBuf: C.eos_nedo_alloc(ctx, nil, C.size_t(outLen*4)),
		wide:   C.eos_nedo_alloc(ctx, nil, C.size_t(n*max(f, 4*h)*4)),
		bufA:   C.eos_nedo_alloc(ctx, nil, C.size_t(n*h*4)),
		bufB:   C.eos_nedo_alloc(ctx, nil, C.size_t(n*max(h, cfg.AggInputDim())*4)),
		bufV1:  C.eos_nedo_alloc(ctx, nil, C.size_t(n*h*4)),
		gmean:  C.eos_nedo_alloc(ctx, nil, C.size_t(max(1, h)*4)),
	}
	if cfg.DirOutDim() == 5 {
		r.dirRaw = C.eos_nedo_alloc(ctx, nil, C.size_t(n*5*4))
	}
	if isV4 {
		r.diagH = C.eos_nedo_alloc(ctx, nil, C.size_t(n*4))
		r.pCurr = C.eos_nedo_alloc(ctx, nil, C.size_t(3*n*4))
		r.sqrtDiag = C.eos_nedo_alloc(ctx, nil, C.size_t(n*4))
		r.logDiag = C.eos_nedo_alloc(ctx, nil, C.size_t(n*4))
		r.stats = C.eos_nedo_alloc(ctx, nil, C.size_t(8*4))
		r.diagSlice = unsafe.Slice((*float32)(C.eos_nedo_contents(r.diagH)), n)
		r.statsSlice = unsafe.Slice((*float32)(C.eos_nedo_contents(r.stats)), 8)
		for i := range r.diagSlice {
			r.diagSlice[i] = 1.0
		}
	}
	r.inSlice = unsafe.Slice((*float32)(C.eos_nedo_contents(r.inBuf)), inLen)
	r.outSlice = unsafe.Slice((*float32)(C.eos_nedo_contents(r.outBuf)), outLen)
	return r, nil
}

// Close releases all Metal buffers and pipelines owned by r.
func (r *NeDOMetalRunner) Close() error {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed {
		return nil
	}
	r.closed = true
	for _, p := range []unsafe.Pointer{
		r.wF32, r.wH, r.rowPtr, r.colIdx, r.inBuf, r.outBuf,
		r.wide, r.bufA, r.bufB, r.bufV1, r.gmean, r.dirRaw,
		r.diagH, r.pCurr, r.sqrtDiag, r.logDiag, r.stats,
	} {
		if p != nil {
			C.eos_nedo_rel(p)
		}
	}
	C.eos_nedo_ctx_destroy(r.ctx)
	r.ctx = nil
	return nil
}

// Check verifies that the runner matches the given weights and CSR topology.
func (r *NeDOMetalRunner) Check(w *nedo.Weights, rowPtr, colIdx []uint32) error {
	if r == nil {
		return fmt.Errorf("metal nedo: nil runner")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed {
		return fmt.Errorf("metal nedo: closed runner")
	}
	if r.w != w || w.Config != r.cfg || !slices.Equal(rowPtr, r.csrR) || !slices.Equal(colIdx, r.csrC) {
		return fmt.Errorf("metal nedo: weights or topology changed")
	}
	return nil
}

// Predict implements nedo.Predictor.
func (r *NeDOMetalRunner) Predict(dst, grad []float32, state *nedo.HistoryState) (float32, error) {
	res, err := r.Forward(dst, grad, state)
	return res.ScaleNew, err
}

// Forward runs one complete NeDO forward pass in a single Metal command buffer.
func (r *NeDOMetalRunner) Forward(dst, grad []float32, state *nedo.HistoryState) (nedo.ForwardResult, error) {
	if r == nil {
		return nedo.ForwardResult{}, fmt.Errorf("metal nedo: nil runner")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed {
		return nedo.ForwardResult{}, fmt.Errorf("metal nedo: closed runner")
	}
	n3 := 3 * r.n
	k := r.cfg.KHis
	if state == nil || state.NumVerts != r.n || state.KHis != k || len(grad) != n3 || len(dst) != n3 || len(state.GradHist) != k*n3 || len(state.DXHist) != k*n3 {
		return nedo.ForwardResult{}, fmt.Errorf("metal nedo: invalid dimensions")
	}
	if !(state.Scale > 0 && state.Scale <= math.MaxFloat32) {
		return nedo.ForwardResult{}, fmt.Errorf("metal nedo: invalid scale %g", state.Scale)
	}
	isV4 := r.desc.isV4 != 0
	if isV4 && len(state.DiagH) != 0 && len(state.DiagH) != r.n {
		return nedo.ForwardResult{}, fmt.Errorf("metal nedo: diagH len %d != 0 and != n (%d)", len(state.DiagH), r.n)
	}

	copy(r.inSlice, grad)
	copy(r.inSlice[n3:], state.GradHist)
	copy(r.inSlice[n3*(1+k):], state.DXHist)
	r.inSlice[len(r.inSlice)-1] = state.Scale
	if isV4 {
		if len(state.DiagH) == r.n {
			copy(r.diagSlice, state.DiagH)
		} else {
			for i := range r.diagSlice {
				r.diagSlice[i] = 1.0
			}
		}
	}

	if rc := C.eos_nedo_forward_1cb(
		r.ctx, &r.desc,
		r.wF32, r.wH, r.rowPtr, r.colIdx,
		r.inBuf, r.outBuf,
		r.wide, r.bufA, r.bufB, r.bufV1, r.gmean, r.dirRaw,
		r.diagH, r.pCurr, r.sqrtDiag, r.logDiag, r.stats,
	); rc != 0 {
		return nedo.ForwardResult{}, fmt.Errorf("metal nedo: 1-CB forward failed rc=%d", int(rc))
	}
	copy(dst, r.outSlice[:n3])
	rms := r.inSlice[len(r.inSlice)-2]
	if isV4 {
		rms = r.statsSlice[0]
	}
	return nedo.ForwardResult{
		DXPred:        dst,
		RMS:           rms,
		ScaleNew:      r.outSlice[n3],
		LogScaleDelta: r.outSlice[n3+1],
	}, nil
}

// PredictMetal runs a single NeDO forward pass on Metal using a fresh 1-CB runner.
func PredictMetal(w *nedo.Weights, grad []float32, state *nedo.HistoryState, rowPtr, colIdx []uint32) ([]float32, float32, error) {
	r, err := NewNeDOMetalRunner(w, rowPtr, colIdx)
	if err != nil {
		return nil, 0, err
	}
	defer r.Close()
	dst := make([]float32, len(grad))
	scaleNew, err := r.Predict(dst, grad, state)
	if err != nil {
		return nil, 0, err
	}
	return dst, scaleNew, nil
}
