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
    void* codes;
    void* scales;
    float scale2;
    uint32_t rows, cols;
} gmd_nvfp4;

typedef struct {
    void* ptr;
    uint32_t rows, cols;
} gmd_bf16;

typedef struct {
    void *inputNorm, *postNorm, *qNorm, *kNorm;
    void *attnConvBase, *mlpConvBase;
    gmd_bf16 attnConvProj, mlpConvProj;
    gmd_nvfp4 q, k, v, o, gate, up, down;
    void *kCache, *vCache; // FP16 [ctxWindow, kvDim]
    int hasAttnConv, hasMlpConv;
} gmd_layer;

typedef struct {
    void* dev;
    void* queue;
    int ownsQueue;
    void *pBF16, *pNVFP4, *pRMSNorm, *pConv, *pResAdd, *pSwiGLU, *pCopy, *pGQA, *pTopK1, *pTopK2;
    void *pF32ToF16, *pNVFP4MMA, *pGateUpMMA, *pTopK1MMA, *pKCacheF16, *pKNormRoPEBlk, *pGQACtx;
    void *pPackTapsF16, *pPrepareBlock, *pRMSNormH, *pConvH;
    void *pNVFP4B8LUT, *pQKVB8LUT, *pGateUpB8LUT, *pBF16B8H, *pTopK1LUT, *pTopK2Par, *pNVFP4B32MMA;
    void *pQKVB8MMA, *pGateUpB8MMAH, *pTopK1MMAFast, *pNVFP4B8K32MMA;
    void *pNVFP4B8K64NoSO;
    void *pKCacheF16Slots, *pKNormRoPEBlkSlots, *pGQACtxSlots, *pConvHSlots, *pPrepareBlockMulti, *pGatherDraftRows;
    void *lmCodes, *lmScales;
    float lmScale2;
    uint32_t vocab;

    uint32_t hidden, inter, qDim, kvDim, nQ, nKV, headDim, nTaps, convK, convG, convOutDim, rank, topK, maxBlock, lmBlocks, nLayers;
    uint32_t ctxWindow, maxIngest;
    float eps, theta;
    int hasHiddenNorm, hasNormW;

    gmd_nvfp4 fc;
    void *hiddenNorm, *normW, *dMask;
    gmd_bf16 hiddenProj;
    gmd_layer* layers;

    void *dLut256, *dXH, *dStageTapsH;
    void *dConcat, *dContext, *dKNew, *dVNew, *dBlockX, *dNormY, *dDelta, *dConvOut, *dKVIn;
    void *dQ, *dK, *dV, *dAttn, *dO, *dGate, *dUp, *dDown, *dZ;
    void *dTopS1V, *dTopS1I, *dTopV, *dTopI;
    void *dCtxMeta, *dDraftMeta, *dAnchors;
    uint32_t maxSlots;
    uint32_t actBatchCap;
    void *pendingCBs[32];
    int numPendingCBs;
    uint64_t metalBytes;
} gmd_engine;

static char* gmd_strdup(NSString* s) {
    const char* c = [s UTF8String];
    if (!c) return strdup("unknown Metal error");
    return strdup(c);
}

static void gmd_release(void* p) {
    if (p) (void)(__bridge_transfer id)p;
}

static void* gmd_test_default_device(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        return dev ? (__bridge_retained void*)dev : NULL;
    }
}

static void* gmd_test_new_queue(void* devPtr) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)devPtr;
        id<MTLCommandQueue> q = [dev newCommandQueue];
        return q ? (__bridge_retained void*)q : NULL;
    }
}

static void* gmd_test_alloc_shared(void* devPtr, size_t n, const void* src) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)devPtr;
        id<MTLBuffer> b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
        if (!b) return NULL;
        if (src) memcpy([b contents], src, n);
        return (__bridge_retained void*)b;
    }
}

static void* gmd_alloc_buf(id<MTLDevice> dev, size_t n, const void* src, uint64_t* total) {
    if (n == 0) return NULL;
    id<MTLBuffer> b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
    if (!b) return NULL;
    if (src) memcpy([b contents], src, n);
    if (total) *total += (uint64_t)n;
    return (__bridge_retained void*)b;
}

static void* gmd_make_pipe(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name, char** errOut) {
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) {
        if (errOut) *errOut = strdup([[NSString stringWithFormat:@"missing MSL kernel %s", name] UTF8String]);
        return NULL;
    }
    NSError* err = nil;
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!ps) {
        if (errOut) *errOut = gmd_strdup(err ? err.localizedDescription : @"pipeline creation failed");
        return NULL;
    }
    return (__bridge_retained void*)ps;
}

static gmd_engine* gmd_init(void* devPtr, void* queuePtr, void* lmCodes, void* lmScales, float lmScale2, uint32_t vocab,
    const char* mslSrc, uint32_t hidden, uint32_t inter, uint32_t nQ, uint32_t nKV, uint32_t headDim,
    uint32_t nTaps, uint32_t convK, uint32_t convG, uint32_t rank, uint32_t topK, uint32_t maxBlock,
    uint32_t nLayers, uint32_t ctxWindow, uint32_t maxIngest, float eps, float theta, char** errOut)
{
    @autoreleasepool {
        id<MTLDevice> dev = devPtr ? (__bridge id<MTLDevice>)devPtr : MTLCreateSystemDefaultDevice();
        if (!dev) {
            if (errOut) *errOut = strdup("no Metal device available");
            return NULL;
        }
        int ownsQueue = 0;
        id<MTLCommandQueue> q = queuePtr ? (__bridge id<MTLCommandQueue>)queuePtr : nil;
        if (!q) {
            q = [dev newCommandQueue];
            ownsQueue = 1;
        }
        if (!q) {
            if (errOut) *errOut = strdup("failed to create Metal command queue");
            return NULL;
        }
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:mslSrc] options:opts error:&err];
        if (!lib) {
            if (errOut) *errOut = gmd_strdup(err ? err.localizedDescription : @"MSL compile failed");
            return NULL;
        }
        gmd_engine* e = (gmd_engine*)calloc(1, sizeof(gmd_engine));
        e->dev = (__bridge_retained void*)dev;
        e->queue = (__bridge_retained void*)q;
        e->ownsQueue = ownsQueue;
        e->lmCodes = lmCodes;
        e->lmScales = lmScales;
        e->lmScale2 = lmScale2;
        e->vocab = vocab;
        e->hidden = hidden;
        e->inter = inter;
        e->nQ = nQ;
        e->nKV = nKV;
        e->headDim = headDim;
        e->qDim = nQ * headDim;
        e->kvDim = nKV * headDim;
        e->nTaps = nTaps;
        e->convK = convK;
        e->convG = convG;
        e->convOutDim = 2u * convK * (hidden / convG);
        e->rank = rank;
        e->topK = topK;
        e->maxBlock = maxBlock;
        e->ctxWindow = ctxWindow > 0u ? ctxWindow : 2048u;
        e->maxIngest = maxIngest > 0u ? maxIngest : 64u;
        e->lmBlocks = vocab > 2560u ? 320u : (vocab + 7u) / 8u;
        if (e->lmBlocks == 0u) e->lmBlocks = 1u;
        e->nLayers = nLayers;
        e->eps = eps;
        e->theta = theta;
        e->layers = (gmd_layer*)calloc(nLayers, sizeof(gmd_layer));

        const char* names[39] = {
            "dflash_metal_bf16_gemm_f32", "dflash_metal_nvfp4_gemm_f32", "dflash_metal_rmsnorm_f32",
            "dflash_metal_dynamic_conv_f32", "dflash_metal_res_add_f32", "dflash_metal_swiglu_f32",
            "dflash_metal_copy_f32", "dflash_metal_noncausal_gqa_f32", "dflash_metal_lmhead_topk_s1",
            "dflash_metal_lmhead_topk_s2", "dflash_metal_f32_to_f16", "dflash_metal_nvfp4_gemm_mma",
            "dflash_metal_nvfp4_gate_up_swiglu_mma", "dflash_metal_lmhead_topk_s1_mma",
            "dflash_metal_k_norm_rope_cache_f16", "dflash_metal_k_norm_rope_blk_f32",
            "dflash_metal_noncausal_gqa_ctx_f32",
            "dflash_metal_pack_taps_f16", "dflash_metal_prepare_block_f32",
            "dflash_metal_rmsnorm_f32_h", "dflash_metal_dynamic_conv_f32_h",
            "dflash_metal_nvfp4_gemm_b8_lut", "dflash_metal_nvfp4_qkv_b8_lut",
            "dflash_metal_nvfp4_gate_up_swiglu_b8_lut", "dflash_metal_bf16_gemm_b8_h",
            "dflash_metal_lmhead_topk_s1_lut", "dflash_metal_lmhead_topk_s2_par",
            "dflash_metal_nvfp4_gemm_b32_mma",
            "dflash_metal_nvfp4_qkv_b8_mma", "dflash_metal_nvfp4_gate_up_swiglu_b8_mma_h",
            "dflash_metal_lmhead_topk_s1_mma_fast", "dflash_metal_nvfp4_gemm_b8_k32_mma",
            "dflash_metal_nvfp4_gemm_b8_k64_mma_noso",
            "dflash_metal_k_norm_rope_cache_f16_slots",
            "dflash_metal_k_norm_rope_blk_slots_f32",
            "dflash_metal_noncausal_gqa_ctx_slots_f32",
            "dflash_metal_dynamic_conv_f32_h_slots",
            "dflash_metal_prepare_block_multi_f32",
            "dflash_metal_gather_draft_rows_f32"
        };
        void** pipes[39] = {
            &e->pBF16, &e->pNVFP4, &e->pRMSNorm, &e->pConv, &e->pResAdd,
            &e->pSwiGLU, &e->pCopy, &e->pGQA, &e->pTopK1, &e->pTopK2,
            &e->pF32ToF16, &e->pNVFP4MMA, &e->pGateUpMMA, &e->pTopK1MMA,
            &e->pKCacheF16, &e->pKNormRoPEBlk, &e->pGQACtx,
            &e->pPackTapsF16, &e->pPrepareBlock, &e->pRMSNormH, &e->pConvH,
            &e->pNVFP4B8LUT, &e->pQKVB8LUT, &e->pGateUpB8LUT, &e->pBF16B8H,
            &e->pTopK1LUT, &e->pTopK2Par, &e->pNVFP4B32MMA,
            &e->pQKVB8MMA, &e->pGateUpB8MMAH, &e->pTopK1MMAFast, &e->pNVFP4B8K32MMA,
            &e->pNVFP4B8K64NoSO,
            &e->pKCacheF16Slots, &e->pKNormRoPEBlkSlots, &e->pGQACtxSlots,
            &e->pConvHSlots, &e->pPrepareBlockMulti, &e->pGatherDraftRows
        };
        for (int i = 0; i < 39; i++) {
            *pipes[i] = gmd_make_pipe(dev, lib, names[i], errOut);
            if (!*pipes[i]) return NULL;
        }

        {
            static const float e2m1[16] = {0,0.5f,1,1.5f,2,3,4,6,-0.0f,-0.5f,-1,-1.5f,-2,-3,-4,-6};
            _Float16 lutH[512];
            for (int i = 0; i < 256; ++i) {
                lutH[i * 2 + 0] = (_Float16)e2m1[i & 15];
                lutH[i * 2 + 1] = (_Float16)e2m1[(i >> 4) & 15];
            }
            e->dLut256 = gmd_alloc_buf(dev, sizeof(lutH), lutH, &e->metalBytes);
        }

        uint32_t B = maxBlock;
        uint32_t MI = e->maxIngest;
        uint32_t maxRowB = B > MI ? B : MI;
        uint32_t maxDim = nTaps * hidden;
        if (inter > maxDim) maxDim = inter;
        if (e->qDim > maxDim) maxDim = e->qDim;
        e->dXH = gmd_alloc_buf(dev, (size_t)maxRowB * maxDim * 2, NULL, &e->metalBytes);
        e->dStageTapsH = gmd_alloc_buf(dev, (size_t)MI * nTaps * hidden * 2, NULL, &e->metalBytes);

        for (uint32_t li = 0; li < nLayers; li++) {
            size_t cacheBytes = (size_t)e->ctxWindow * e->kvDim * 2;
            e->layers[li].kCache = gmd_alloc_buf(dev, cacheBytes, NULL, &e->metalBytes);
            e->layers[li].vCache = gmd_alloc_buf(dev, cacheBytes, NULL, &e->metalBytes);
        }

        e->dConcat  = gmd_alloc_buf(dev, (size_t)MI * nTaps * hidden * 4, NULL, &e->metalBytes);
        e->dContext = gmd_alloc_buf(dev, (size_t)MI * hidden * 4, NULL, &e->metalBytes);
        e->dKNew    = gmd_alloc_buf(dev, (size_t)MI * e->kvDim * 4, NULL, &e->metalBytes);
        e->dVNew    = gmd_alloc_buf(dev, (size_t)MI * e->kvDim * 4, NULL, &e->metalBytes);
        e->dBlockX  = gmd_alloc_buf(dev, (size_t)B * hidden * 4, NULL, &e->metalBytes);
        e->dNormY   = gmd_alloc_buf(dev, (size_t)B * hidden * 4, NULL, &e->metalBytes);
        e->dDelta   = gmd_alloc_buf(dev, (size_t)B * e->convOutDim * 4, NULL, &e->metalBytes);
        e->dConvOut = gmd_alloc_buf(dev, (size_t)B * hidden * 4, NULL, &e->metalBytes);
        e->dKVIn    = gmd_alloc_buf(dev, (size_t)(B + 1) * hidden * 4, NULL, &e->metalBytes);
        e->dQ       = gmd_alloc_buf(dev, (size_t)B * e->qDim * 4, NULL, &e->metalBytes);
        e->dK       = gmd_alloc_buf(dev, (size_t)(B + 1) * e->kvDim * 4, NULL, &e->metalBytes);
        e->dV       = gmd_alloc_buf(dev, (size_t)(B + 1) * e->kvDim * 4, NULL, &e->metalBytes);
        e->dAttn    = gmd_alloc_buf(dev, (size_t)B * e->qDim * 4, NULL, &e->metalBytes);
        e->dO       = gmd_alloc_buf(dev, (size_t)B * hidden * 4, NULL, &e->metalBytes);
        e->dGate    = gmd_alloc_buf(dev, (size_t)B * inter * 4, NULL, &e->metalBytes);
        e->dUp      = gmd_alloc_buf(dev, (size_t)B * inter * 4, NULL, &e->metalBytes);
        e->dDown    = gmd_alloc_buf(dev, (size_t)B * hidden * 4, NULL, &e->metalBytes);
        e->dZ       = gmd_alloc_buf(dev, (size_t)(rank > 0 ? rank : 1) * B * 4, NULL, &e->metalBytes);
        e->dTopS1V  = gmd_alloc_buf(dev, (size_t)B * e->lmBlocks * topK * 4, NULL, &e->metalBytes);
        e->dTopS1I  = gmd_alloc_buf(dev, (size_t)B * e->lmBlocks * topK * 4, NULL, &e->metalBytes);
        e->dTopV    = gmd_alloc_buf(dev, (size_t)B * topK * 4, NULL, &e->metalBytes);
        e->dTopI    = gmd_alloc_buf(dev, (size_t)B * topK * 4, NULL, &e->metalBytes);
        e->dMask    = gmd_alloc_buf(dev, (size_t)hidden * 4, NULL, &e->metalBytes);
        e->maxSlots = 1u;
        e->actBatchCap = B;
        void* bufs_dummy = NULL; (void)bufs_dummy;
        return e;
    }
}

static int gmd_wait_ingest(gmd_engine* e, char** errOut);

static void gmd_free(gmd_engine* e) {
    if (!e) return;
    @autoreleasepool {
        gmd_wait_ingest(e, NULL);
        gmd_release(e->fc.codes); gmd_release(e->fc.scales);
        gmd_release(e->hiddenNorm); gmd_release(e->normW); gmd_release(e->dMask);
        gmd_release(e->hiddenProj.ptr);
        if (e->layers) {
            for (uint32_t i = 0; i < e->nLayers; i++) {
                gmd_layer* l = &e->layers[i];
                gmd_release(l->inputNorm); gmd_release(l->postNorm);
                gmd_release(l->qNorm); gmd_release(l->kNorm);
                gmd_release(l->attnConvBase); gmd_release(l->mlpConvBase);
                gmd_release(l->attnConvProj.ptr); gmd_release(l->mlpConvProj.ptr);
                gmd_nvfp4* ws[7] = {&l->q, &l->k, &l->v, &l->o, &l->gate, &l->up, &l->down};
                for (int j = 0; j < 7; j++) { gmd_release(ws[j]->codes); gmd_release(ws[j]->scales); }
                gmd_release(l->kCache); gmd_release(l->vCache);
            }
            free(e->layers);
        }
        void* bufs[28] = {
            e->dLut256, e->dXH, e->dStageTapsH,
            e->dConcat, e->dContext, e->dKNew, e->dVNew, e->dBlockX, e->dNormY, e->dDelta, e->dConvOut, e->dKVIn,
            e->dQ, e->dK, e->dV, e->dAttn, e->dO, e->dGate, e->dUp, e->dDown, e->dZ,
            e->dTopS1V, e->dTopS1I, e->dTopV, e->dTopI,
            e->dCtxMeta, e->dDraftMeta, e->dAnchors
        };
        for (int i = 0; i < 28; i++) gmd_release(bufs[i]);
        void* pipes[39] = {
            e->pBF16, e->pNVFP4, e->pRMSNorm, e->pConv, e->pResAdd,
            e->pSwiGLU, e->pCopy, e->pGQA, e->pTopK1, e->pTopK2,
            e->pF32ToF16, e->pNVFP4MMA, e->pGateUpMMA, e->pTopK1MMA,
            e->pKCacheF16, e->pKNormRoPEBlk, e->pGQACtx,
            e->pPackTapsF16, e->pPrepareBlock, e->pRMSNormH, e->pConvH,
            e->pNVFP4B8LUT, e->pQKVB8LUT, e->pGateUpB8LUT, e->pBF16B8H,
            e->pTopK1LUT, e->pTopK2Par, e->pNVFP4B32MMA,
            e->pQKVB8MMA, e->pGateUpB8MMAH, e->pTopK1MMAFast, e->pNVFP4B8K32MMA,
            e->pNVFP4B8K64NoSO,
            e->pKCacheF16Slots, e->pKNormRoPEBlkSlots, e->pGQACtxSlots,
            e->pConvHSlots, e->pPrepareBlockMulti, e->pGatherDraftRows
        };
        for (int i = 0; i < 39; i++) gmd_release(pipes[i]);
        gmd_release(e->queue);
        gmd_release(e->dev);
        free(e);
    }
}

static void gmd_set_nvfp4(gmd_engine* e, gmd_nvfp4* dst, const void* c, size_t cn, const void* s, size_t sn, float s2, uint32_t rows, uint32_t cols) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)e->dev;
        dst->codes = gmd_alloc_buf(dev, cn, c, &e->metalBytes);
        dst->scales = gmd_alloc_buf(dev, sn, s, &e->metalBytes);
        dst->scale2 = s2; dst->rows = rows; dst->cols = cols;
    }
}

static void gmd_set_bf16(gmd_engine* e, gmd_bf16* dst, const void* p, size_t pn, uint32_t rows, uint32_t cols) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)e->dev;
        dst->ptr = gmd_alloc_buf(dev, pn, p, &e->metalBytes);
        dst->rows = rows; dst->cols = cols;
    }
}

static void* gmd_upload_f32(gmd_engine* e, const float* p, uint32_t n) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)e->dev;
        return gmd_alloc_buf(dev, (size_t)n * 4, p, &e->metalBytes);
    }
}

static void gmd_enc_f32_to_f16(id<MTLComputeCommandEncoder> enc, gmd_engine* e, void* src, size_t sOff, uint32_t n) {
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pF32ToF16];
    [enc setBuffer:(__bridge id<MTLBuffer>)src offset:sOff atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:1];
    [enc setBytes:&n length:4 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void gmd_enc_nvfp4(id<MTLComputeCommandEncoder> enc, gmd_engine* e, gmd_nvfp4 w, void* x, size_t xOff, void* y, size_t yOff, uint32_t batch) {
    if ((w.cols & 63u) == 0u && batch >= 2u && e->pNVFP4MMA) {
        gmd_enc_f32_to_f16(enc, e, x, xOff, batch * w.cols);
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pNVFP4MMA];
        [enc setBuffer:(__bridge id<MTLBuffer>)w.codes offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)w.scales offset:0 atIndex:1];
        [enc setBytes:&w.scale2 length:4 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)y offset:yOff atIndex:4];
        [enc setBytes:&w.rows length:4 atIndex:5];
        [enc setBytes:&w.cols length:4 atIndex:6];
        [enc setBytes:&batch length:4 atIndex:7];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((w.rows + 63u) / 64u, (batch + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pNVFP4];
    [enc setBuffer:(__bridge id<MTLBuffer>)w.codes offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)w.scales offset:0 atIndex:1];
    [enc setBytes:&w.scale2 length:4 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:xOff atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)y offset:yOff atIndex:4];
    [enc setBytes:&w.rows length:4 atIndex:5];
    [enc setBytes:&w.cols length:4 atIndex:6];
    [enc setBytes:&batch length:4 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((w.rows + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void gmd_enc_swiglu(id<MTLComputeCommandEncoder> enc, gmd_engine* e, void* g, void* u, uint32_t n);

static void gmd_enc_gate_up_swiglu(id<MTLComputeCommandEncoder> enc, gmd_engine* e, gmd_nvfp4 gW, gmd_nvfp4 uW, void* x, void* out, uint32_t batch) {
    if ((gW.cols & 63u) == 0u && batch >= 2u && e->pGateUpMMA) {
        gmd_enc_f32_to_f16(enc, e, x, 0, batch * gW.cols);
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGateUpMMA];
        [enc setBuffer:(__bridge id<MTLBuffer>)gW.codes offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)gW.scales offset:0 atIndex:1];
        [enc setBytes:&gW.scale2 length:4 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)uW.codes offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)uW.scales offset:0 atIndex:4];
        [enc setBytes:&uW.scale2 length:4 atIndex:5];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:6];
        [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:7];
        [enc setBytes:&e->inter length:4 atIndex:8];
        [enc setBytes:&gW.cols length:4 atIndex:9];
        [enc setBytes:&batch length:4 atIndex:10];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake((e->inter + 31u) / 32u, (batch + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    gmd_enc_nvfp4(enc, e, gW, x, 0, e->dGate, 0, batch);
    gmd_enc_nvfp4(enc, e, uW, x, 0, e->dUp, 0, batch);
    gmd_enc_swiglu(enc, e, e->dGate, e->dUp, batch * e->inter);
}

static void gmd_enc_bf16(id<MTLComputeCommandEncoder> enc, gmd_engine* e, gmd_bf16 w, void* x, size_t xOff, void* y, size_t yOff, uint32_t batch) {
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pBF16];
    [enc setBuffer:(__bridge id<MTLBuffer>)w.ptr offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:xOff atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)y offset:yOff atIndex:2];
    [enc setBytes:&w.rows length:4 atIndex:3];
    [enc setBytes:&w.cols length:4 atIndex:4];
    [enc setBytes:&batch length:4 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((w.rows + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void gmd_enc_rmsnorm(id<MTLComputeCommandEncoder> enc, gmd_engine* e, void* x, size_t xOff, void* w, void* y, uint32_t batch) {
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pRMSNorm];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:xOff atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)w offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)y offset:0 atIndex:2];
    [enc setBytes:&e->hidden length:4 atIndex:3];
    [enc setBytes:&batch length:4 atIndex:4];
    [enc setBytes:&e->eps length:4 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(batch, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void gmd_enc_conv(id<MTLComputeCommandEncoder> enc, gmd_engine* e, void* x, void* base, void* delta, void* out, uint32_t batch, uint32_t side) {
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pConv];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)base offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)delta offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:3];
    [enc setBytes:&batch length:4 atIndex:4];
    [enc setBytes:&e->hidden length:4 atIndex:5];
    [enc setBytes:&e->convG length:4 atIndex:6];
    [enc setBytes:&e->convK length:4 atIndex:7];
    [enc setBytes:&side length:4 atIndex:8];
    uint32_t n = batch * e->hidden;
    [enc dispatchThreadgroups:MTLSizeMake((n + 127u) / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void gmd_enc_copy(id<MTLComputeCommandEncoder> enc, gmd_engine* e, void* dst, size_t dOff, void* src, size_t sOff, uint32_t n) {
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pCopy];
    [enc setBuffer:(__bridge id<MTLBuffer>)dst offset:dOff atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)src offset:sOff atIndex:1];
    [enc setBytes:&n length:4 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((n + 127u) / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void gmd_enc_res(id<MTLComputeCommandEncoder> enc, gmd_engine* e, void* x, void* y, uint32_t n) {
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pResAdd];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)y offset:0 atIndex:1];
    [enc setBytes:&n length:4 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((n + 127u) / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void gmd_enc_swiglu(id<MTLComputeCommandEncoder> enc, gmd_engine* e, void* g, void* u, uint32_t n) {
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pSwiGLU];
    [enc setBuffer:(__bridge id<MTLBuffer>)g offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)u offset:0 atIndex:1];
    [enc setBytes:&n length:4 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((n + 127u) / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void gmd_set_mask(gmd_engine* e, const float* mask, uint32_t n) {
    if (!e || !e->dMask || !mask || n != e->hidden) return;
    memcpy([(__bridge id<MTLBuffer>)e->dMask contents], mask, (size_t)n * 4);
}

static void gmd_enc_pack_taps_f16_dst(id<MTLComputeCommandEncoder> enc, gmd_engine* e, void* dTaps, uint32_t capRows, uint32_t startRow, void* dstH, size_t dstOff, uint32_t nRows) {
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pPackTapsF16];
    [enc setBuffer:(__bridge id<MTLBuffer>)dTaps offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)dstH offset:dstOff atIndex:1];
    [enc setBytes:&e->nTaps length:4 atIndex:2];
    [enc setBytes:&capRows length:4 atIndex:3];
    [enc setBytes:&startRow length:4 atIndex:4];
    [enc setBytes:&nRows length:4 atIndex:5];
    [enc setBytes:&e->hidden length:4 atIndex:6];
    uint32_t total = nRows * e->nTaps * e->hidden;
    [enc dispatchThreadgroups:MTLSizeMake((total + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void gmd_enc_pack_taps_f16(id<MTLComputeCommandEncoder> enc, gmd_engine* e, void* dTaps, uint32_t capRows, uint32_t startRow, uint32_t nRows) {
    gmd_enc_pack_taps_f16_dst(enc, e, dTaps, capRows, startRow, e->dXH, 0, nRows);
}

static void gmd_enc_prepare_block(id<MTLComputeCommandEncoder> enc, gmd_engine* e, void* dAnchor, uint32_t count) {
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pPrepareBlock];
    [enc setBuffer:(__bridge id<MTLBuffer>)dAnchor offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)e->dMask offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBlockX offset:0 atIndex:2];
    [enc setBytes:&e->hidden length:4 atIndex:3];
    [enc setBytes:&count length:4 atIndex:4];
    uint32_t total = (count + 1u) * e->hidden;
    [enc dispatchThreadgroups:MTLSizeMake((total + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void gmd_enc_rmsnorm_h(id<MTLComputeCommandEncoder> enc, gmd_engine* e, void* x, size_t xOff, void* w, void* y, void* yH, uint32_t batch, uint32_t writeH) {
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pRMSNormH];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:xOff atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)w offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)y offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)yH offset:0 atIndex:3];
    [enc setBytes:&e->hidden length:4 atIndex:4];
    [enc setBytes:&batch length:4 atIndex:5];
    [enc setBytes:&e->eps length:4 atIndex:6];
    [enc setBytes:&writeH length:4 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(batch, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void gmd_enc_conv_h(id<MTLComputeCommandEncoder> enc, gmd_engine* e, void* x, void* base, void* delta, void* out, void* outH, uint32_t batch, uint32_t side, uint32_t writeH) {
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pConvH];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)base offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)delta offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)outH offset:0 atIndex:4];
    [enc setBytes:&batch length:4 atIndex:5];
    [enc setBytes:&e->hidden length:4 atIndex:6];
    [enc setBytes:&e->convG length:4 atIndex:7];
    [enc setBytes:&e->convK length:4 atIndex:8];
    [enc setBytes:&side length:4 atIndex:9];
    [enc setBytes:&writeH length:4 atIndex:10];
    uint32_t n = batch * e->hidden;
    [enc dispatchThreadgroups:MTLSizeMake((n + 127u) / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

// NVFP4 GEMM reading pre-converted half activations xH directly (zero f32_to_f16 dispatch!).
static void gmd_enc_nvfp4_h(id<MTLComputeCommandEncoder> enc, gmd_engine* e, gmd_nvfp4 w, void* xH, void* y, size_t yOff, uint32_t batch) {
    if ((w.cols & 63u) == 0u && batch > 16u && e->pNVFP4B32MMA) {
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pNVFP4B32MMA];
        [enc setBuffer:(__bridge id<MTLBuffer>)w.codes offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)w.scales offset:0 atIndex:1];
        [enc setBytes:&w.scale2 length:4 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)xH offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)y offset:yOff atIndex:4];
        [enc setBytes:&w.rows length:4 atIndex:5];
        [enc setBytes:&w.cols length:4 atIndex:6];
        [enc setBytes:&batch length:4 atIndex:7];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((w.rows + 63u) / 64u, (batch + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if ((w.cols & 15u) == 0u && batch == 1u && e->pNVFP4B8LUT) {
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pNVFP4B8LUT];
        [enc setBuffer:(__bridge id<MTLBuffer>)w.codes offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)w.scales offset:0 atIndex:1];
        [enc setBytes:&w.scale2 length:4 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)xH offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)y offset:yOff atIndex:4];
        [enc setBytes:&w.rows length:4 atIndex:5];
        [enc setBytes:&w.cols length:4 atIndex:6];
        [enc setBytes:&batch length:4 atIndex:7];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((w.rows + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    if ((w.cols & 63u) == 0u && batch >= 2u && batch <= 16u && e->pNVFP4B8K64NoSO) {
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pNVFP4B8K64NoSO];
        [enc setBuffer:(__bridge id<MTLBuffer>)w.codes offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)w.scales offset:0 atIndex:1];
        [enc setBytes:&w.scale2 length:4 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)xH offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)y offset:yOff atIndex:4];
        [enc setBytes:&w.rows length:4 atIndex:5];
        [enc setBytes:&w.cols length:4 atIndex:6];
        [enc setBytes:&batch length:4 atIndex:7];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((w.rows + 63u) / 64u, (batch + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pNVFP4MMA];
    [enc setBuffer:(__bridge id<MTLBuffer>)w.codes offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)w.scales offset:0 atIndex:1];
    [enc setBytes:&w.scale2 length:4 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)xH offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)y offset:yOff atIndex:4];
    [enc setBytes:&w.rows length:4 atIndex:5];
    [enc setBytes:&w.cols length:4 atIndex:6];
    [enc setBytes:&batch length:4 atIndex:7];
    [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake((w.rows + 63u) / 64u, (batch + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void gmd_enc_qkv_h(id<MTLComputeCommandEncoder> enc, gmd_engine* e, gmd_layer* l, void* xH, uint32_t batch) {
    if ((l->q.cols & 63u) == 0u && (e->qDim & 63u) == 0u && (e->kvDim & 63u) == 0u && batch >= 2u && batch <= 8u && e->pQKVB8MMA) {
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pQKVB8MMA];
        [enc setBuffer:(__bridge id<MTLBuffer>)l->q.codes offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)l->q.scales offset:0 atIndex:1];
        [enc setBytes:&l->q.scale2 length:4 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)l->k.codes offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)l->k.scales offset:0 atIndex:4];
        [enc setBytes:&l->k.scale2 length:4 atIndex:5];
        [enc setBuffer:(__bridge id<MTLBuffer>)l->v.codes offset:0 atIndex:6];
        [enc setBuffer:(__bridge id<MTLBuffer>)l->v.scales offset:0 atIndex:7];
        [enc setBytes:&l->v.scale2 length:4 atIndex:8];
        [enc setBuffer:(__bridge id<MTLBuffer>)xH offset:0 atIndex:9];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dQ offset:0 atIndex:10];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dK offset:0 atIndex:11];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dV offset:0 atIndex:12];
        [enc setBytes:&e->qDim length:4 atIndex:13];
        [enc setBytes:&e->kvDim length:4 atIndex:14];
        [enc setBytes:&l->q.cols length:4 atIndex:15];
        [enc setBytes:&batch length:4 atIndex:16];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:17];
        uint32_t totalRows = e->qDim + 2u * e->kvDim;
        [enc dispatchThreadgroups:MTLSizeMake(totalRows / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if ((l->q.cols & 15u) == 0u && batch >= 1u && batch <= 8u && e->pQKVB8LUT) {
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pQKVB8LUT];
        [enc setBuffer:(__bridge id<MTLBuffer>)l->q.codes offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)l->q.scales offset:0 atIndex:1];
        [enc setBytes:&l->q.scale2 length:4 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)l->k.codes offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)l->k.scales offset:0 atIndex:4];
        [enc setBytes:&l->k.scale2 length:4 atIndex:5];
        [enc setBuffer:(__bridge id<MTLBuffer>)l->v.codes offset:0 atIndex:6];
        [enc setBuffer:(__bridge id<MTLBuffer>)l->v.scales offset:0 atIndex:7];
        [enc setBytes:&l->v.scale2 length:4 atIndex:8];
        [enc setBuffer:(__bridge id<MTLBuffer>)xH offset:0 atIndex:9];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dQ offset:0 atIndex:10];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dK offset:0 atIndex:11];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dV offset:0 atIndex:12];
        [enc setBytes:&e->qDim length:4 atIndex:13];
        [enc setBytes:&e->kvDim length:4 atIndex:14];
        [enc setBytes:&l->q.cols length:4 atIndex:15];
        [enc setBytes:&batch length:4 atIndex:16];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:17];
        uint32_t totalRows = e->qDim + 2u * e->kvDim;
        [enc dispatchThreadgroups:MTLSizeMake((totalRows + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    gmd_enc_nvfp4_h(enc, e, l->q, xH, e->dQ, 0, batch);
    gmd_enc_nvfp4_h(enc, e, l->k, xH, e->dK, 0, batch);
    gmd_enc_nvfp4_h(enc, e, l->v, xH, e->dV, 0, batch);
}

static void gmd_enc_bf16_h(id<MTLComputeCommandEncoder> enc, gmd_engine* e, gmd_bf16 w, void* xH, void* y, size_t yOff, uint32_t batch) {
    if ((w.cols & 3u) == 0u && batch >= 1u && e->pBF16B8H) {
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pBF16B8H];
        [enc setBuffer:(__bridge id<MTLBuffer>)w.ptr offset:0 atIndex:0];
        [enc setBytes:&w.rows length:4 atIndex:3];
        [enc setBytes:&w.cols length:4 atIndex:4];
        for (uint32_t bOff = 0u; bOff < batch; bOff += 8u) {
            uint32_t chunk = batch - bOff;
            if (chunk > 8u) chunk = 8u;
            [enc setBuffer:(__bridge id<MTLBuffer>)xH offset:(size_t)bOff * (size_t)w.cols * 2u atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)y offset:yOff + (size_t)bOff * (size_t)w.rows * 4u atIndex:2];
            [enc setBytes:&chunk length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((w.rows + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        return;
    }
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pBF16];
    [enc setBuffer:(__bridge id<MTLBuffer>)w.ptr offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)e->dNormY offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)y offset:yOff atIndex:2];
    [enc setBytes:&w.rows length:4 atIndex:3];
    [enc setBytes:&w.cols length:4 atIndex:4];
    [enc setBytes:&batch length:4 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((w.rows + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void gmd_enc_gate_up_swiglu_h(id<MTLComputeCommandEncoder> enc, gmd_engine* e, gmd_nvfp4 gW, gmd_nvfp4 uW, void* xH, void* outH, uint32_t batch) {
    if ((gW.cols & 63u) == 0u && batch >= 2u && e->pGateUpB8MMAH) {
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGateUpB8MMAH];
        [enc setBuffer:(__bridge id<MTLBuffer>)gW.codes offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)gW.scales offset:0 atIndex:1];
        [enc setBytes:&gW.scale2 length:4 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)uW.codes offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)uW.scales offset:0 atIndex:4];
        [enc setBytes:&uW.scale2 length:4 atIndex:5];
        [enc setBuffer:(__bridge id<MTLBuffer>)xH offset:0 atIndex:6];
        [enc setBuffer:(__bridge id<MTLBuffer>)outH offset:0 atIndex:7];
        [enc setBytes:&e->inter length:4 atIndex:8];
        [enc setBytes:&gW.cols length:4 atIndex:9];
        [enc setBytes:&batch length:4 atIndex:10];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake((e->inter + 31u) / 32u, (batch + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if ((gW.cols & 15u) == 0u && batch >= 1u && batch <= 8u && e->pGateUpB8LUT) {
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGateUpB8LUT];
        [enc setBuffer:(__bridge id<MTLBuffer>)gW.codes offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)gW.scales offset:0 atIndex:1];
        [enc setBytes:&gW.scale2 length:4 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)uW.codes offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)uW.scales offset:0 atIndex:4];
        [enc setBytes:&uW.scale2 length:4 atIndex:5];
        [enc setBuffer:(__bridge id<MTLBuffer>)xH offset:0 atIndex:6];
        [enc setBuffer:(__bridge id<MTLBuffer>)outH offset:0 atIndex:7];
        [enc setBytes:&e->inter length:4 atIndex:8];
        [enc setBytes:&gW.cols length:4 atIndex:9];
        [enc setBytes:&batch length:4 atIndex:10];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake((e->inter + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    gmd_enc_gate_up_swiglu(enc, e, gW, uW, e->dNormY, e->dGate, batch);
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pF32ToF16];
    [enc setBuffer:(__bridge id<MTLBuffer>)e->dGate offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)outH offset:0 atIndex:1];
    uint32_t n = batch * e->inter;
    [enc setBytes:&n length:4 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static int gmd_wait_ingest(gmd_engine* e, char** errOut) {
    if (!e || e->numPendingCBs <= 0) return 0;
    @autoreleasepool {
        int rc = 0;
        int n = e->numPendingCBs;
        e->numPendingCBs = 0;
        for (int i = 0; i < n; i++) {
            id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>)e->pendingCBs[i];
            e->pendingCBs[i] = NULL;
            if (!cb) continue;
            [cb waitUntilCompleted];
            if (rc == 0 && cb.status != MTLCommandBufferStatusCompleted) {
                if (errOut) *errOut = gmd_strdup(cb.error ? cb.error.localizedDescription : @"Metal async ingest failed");
                rc = 1;
            }
        }
        return rc;
    }
}

static int gmd_track_cb(gmd_engine* e, id<MTLCommandBuffer> cb, int sync, char** errOut) {
    if (sync || e->ownsQueue) {
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            if (errOut) *errOut = gmd_strdup(cb.error ? cb.error.localizedDescription : @"Metal ingest failed");
            return 1;
        }
        return 0;
    }
    // Reap any already-completed CBs from the head to stay bounded without stalling.
    int rc = 0;
    while (e->numPendingCBs > 0) {
        id<MTLCommandBuffer> head = (__bridge id<MTLCommandBuffer>)e->pendingCBs[0];
        if (head.status == MTLCommandBufferStatusCompleted || head.status == MTLCommandBufferStatusError) {
            (void)(__bridge_transfer id<MTLCommandBuffer>)e->pendingCBs[0];
            memmove(&e->pendingCBs[0], &e->pendingCBs[1], (size_t)(e->numPendingCBs - 1) * sizeof(void*));
            e->numPendingCBs--;
            if (rc == 0 && head.status == MTLCommandBufferStatusError) {
                if (errOut) *errOut = gmd_strdup(head.error ? head.error.localizedDescription : @"Metal async ingest failed");
                rc = 1;
            }
        } else {
            break;
        }
    }
    if (e->numPendingCBs >= 32) {
        id<MTLCommandBuffer> head = (__bridge_transfer id<MTLCommandBuffer>)e->pendingCBs[0];
        memmove(&e->pendingCBs[0], &e->pendingCBs[1], (size_t)(e->numPendingCBs - 1) * sizeof(void*));
        e->numPendingCBs--;
        [head waitUntilCompleted];
        if (rc == 0 && head.status != MTLCommandBufferStatusCompleted) {
            if (errOut) *errOut = gmd_strdup(head.error ? head.error.localizedDescription : @"Metal async ingest failed");
            rc = 1;
        }
    }
    e->pendingCBs[e->numPendingCBs++] = (__bridge_retained void*)cb;
    return rc;
}

static int gmd_stage_taps_f16_async(gmd_engine* e, void* dTaps, uint32_t capRows, uint32_t startRow, uint32_t dstRow, uint32_t nNew, char** errOut) {
    if (nNew == 0u) return 0;
    @autoreleasepool {
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)e->queue;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!cb || !enc) {
            if (errOut) *errOut = strdup("failed to create Metal stage command buffer");
            return 1;
        }
        size_t dstOff = (size_t)dstRow * (size_t)e->nTaps * (size_t)e->hidden * 2u;
        gmd_enc_pack_taps_f16_dst(enc, e, dTaps, capRows, startRow, e->dStageTapsH, dstOff, nNew);
        [enc endEncoding];
        [cb commit];
        return gmd_track_cb(e, cb, 0, errOut);
    }
}

// Encodes context ingest (nNew <= maxIngest rows) from host concat, zero-copy device dTaps,
// or pre-packed FP16 dStageTapsH into the per-layer FP16 ring KV cache.
static int gmd_ingest_context_impl(gmd_engine* e, const float* concat, void* dTaps, int useStaged, int asyncCommit, uint32_t capRows, uint32_t startRow, uint32_t ctxStart, uint32_t nNew, char** errOut) {
    if (nNew == 0u) return 0;
    @autoreleasepool {
        uint32_t h = e->hidden;
        if (!dTaps && !useStaged) {
            if (gmd_wait_ingest(e, errOut) != 0) return 1;
            memcpy([(__bridge id<MTLBuffer>)e->dConcat contents], concat, (size_t)nNew * e->nTaps * h * 4);
        }
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)e->queue;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!cb || !enc) {
            if (errOut) *errOut = strdup("failed to create Metal command buffer");
            return 1;
        }
        void* fcInH = e->dXH;
        if (useStaged) {
            fcInH = e->dStageTapsH;
        } else if (dTaps) {
            gmd_enc_pack_taps_f16(enc, e, dTaps, capRows, startRow, nNew);
        } else {
            gmd_enc_f32_to_f16(enc, e, e->dConcat, 0, nNew * e->nTaps * h);
        }
        if ((e->fc.cols & 15u) == 0u) {
            gmd_enc_nvfp4_h(enc, e, e->fc, fcInH, e->dContext, 0, nNew);
        } else {
            gmd_enc_nvfp4(enc, e, e->fc, e->dConcat, 0, e->dContext, 0, nNew);
        }
        if (e->hasHiddenNorm) {
            gmd_enc_rmsnorm_h(enc, e, e->dContext, 0, e->hiddenNorm, e->dContext, e->dXH, nNew, 1u);
        } else {
            gmd_enc_f32_to_f16(enc, e, e->dContext, 0, nNew * h);
        }
        for (uint32_t li = 0; li < e->nLayers; li++) {
            gmd_layer* l = &e->layers[li];
            if ((l->k.cols & 15u) == 0u) {
                gmd_enc_nvfp4_h(enc, e, l->k, e->dXH, e->dKNew, 0, nNew);
                gmd_enc_nvfp4_h(enc, e, l->v, e->dXH, e->dVNew, 0, nNew);
            } else {
                gmd_enc_nvfp4(enc, e, l->k, e->dContext, 0, e->dKNew, 0, nNew);
                gmd_enc_nvfp4(enc, e, l->v, e->dContext, 0, e->dVNew, 0, nNew);
            }
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pKCacheF16];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dKNew offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dVNew offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->kNorm offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->kCache offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->vCache offset:0 atIndex:4];
            [enc setBytes:&e->nKV length:4 atIndex:5];
            [enc setBytes:&e->headDim length:4 atIndex:6];
            [enc setBytes:&e->eps length:4 atIndex:7];
            [enc setBytes:&e->theta length:4 atIndex:8];
            [enc setBytes:&ctxStart length:4 atIndex:9];
            [enc setBytes:&nNew length:4 atIndex:10];
            [enc setBytes:&e->ctxWindow length:4 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(e->nKV, nNew, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        return gmd_track_cb(e, cb, asyncCommit ? 0 : 1, errOut);
    }
}

static int gmd_ingest_context(gmd_engine* e, const float* concat, uint32_t ctxStart, uint32_t nNew, char** errOut) {
    return gmd_ingest_context_impl(e, concat, NULL, 0, 0, 0u, 0u, ctxStart, nNew, errOut);
}

static int gmd_ingest_context_device(gmd_engine* e, void* dTaps, uint32_t capRows, uint32_t startRow, uint32_t ctxStart, uint32_t nNew, char** errOut) {
    return gmd_ingest_context_impl(e, NULL, dTaps, 0, 0, capRows, startRow, ctxStart, nNew, errOut);
}

static int gmd_ingest_context_device_async(gmd_engine* e, void* dTaps, uint32_t capRows, uint32_t startRow, uint32_t ctxStart, uint32_t nNew, char** errOut) {
    return gmd_ingest_context_impl(e, NULL, dTaps, 0, 1, capRows, startRow, ctxStart, nNew, errOut);
}

static int gmd_ingest_context_staged_async(gmd_engine* e, uint32_t ctxStart, uint32_t nNew, char** errOut) {
    return gmd_ingest_context_impl(e, NULL, NULL, 1, 1, 0u, 0u, ctxStart, nNew, errOut);
}

// Encodes optional new context KV append (host or zero-copy device taps) + all 5 DFlash-2 layers
// + final norm + hiddenProj + batched LM-head top-K into ONE MTLCommandBuffer.
static int gmd_run_draft_ctx_impl(gmd_engine* e, const float* concat, void* dTaps, uint32_t capRows, uint32_t startRow,
    uint32_t ctxStart, uint32_t nNew, const float* blockIn, void* dAnchor, uint32_t count,
    float* topVOut, int32_t* topIOut, float* zOut, char** errOut)
{
    @autoreleasepool {
        uint32_t B = count + 1u;
        uint32_t h = e->hidden;
        uint32_t totalCtx = ctxStart + nNew;
        if (nNew > 0u && !dTaps) {
            memcpy([(__bridge id<MTLBuffer>)e->dConcat contents], concat, (size_t)nNew * e->nTaps * h * 4);
        }
        if (!dAnchor) {
            memcpy([(__bridge id<MTLBuffer>)e->dBlockX contents], blockIn, (size_t)B * h * 4);
        }

        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)e->queue;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!cb || !enc) {
            if (errOut) *errOut = strdup("failed to create Metal command buffer");
            return 1;
        }

        if (dAnchor) {
            gmd_enc_prepare_block(enc, e, dAnchor, count);
        }

        if (nNew > 0u) {
            if (dTaps) {
                gmd_enc_pack_taps_f16(enc, e, dTaps, capRows, startRow, nNew);
            } else {
                gmd_enc_f32_to_f16(enc, e, e->dConcat, 0, nNew * e->nTaps * h);
            }
            if ((e->fc.cols & 15u) == 0u) {
                gmd_enc_nvfp4_h(enc, e, e->fc, e->dXH, e->dContext, 0, nNew);
            } else {
                gmd_enc_nvfp4(enc, e, e->fc, e->dConcat, 0, e->dContext, 0, nNew);
            }
            if (e->hasHiddenNorm) {
                gmd_enc_rmsnorm_h(enc, e, e->dContext, 0, e->hiddenNorm, e->dContext, e->dXH, nNew, 1u);
            } else {
                gmd_enc_f32_to_f16(enc, e, e->dContext, 0, nNew * h);
            }
        }

        // Phase 1: ingest new context K/V for all layers while dXH holds half(dContext).
        if (nNew > 0u) {
            for (uint32_t li = 0; li < e->nLayers; li++) {
                gmd_layer* l = &e->layers[li];
                if ((l->k.cols & 15u) == 0u) {
                    gmd_enc_nvfp4_h(enc, e, l->k, e->dXH, e->dKNew, 0, nNew);
                    gmd_enc_nvfp4_h(enc, e, l->v, e->dXH, e->dVNew, 0, nNew);
                } else {
                    gmd_enc_nvfp4(enc, e, l->k, e->dContext, 0, e->dKNew, 0, nNew);
                    gmd_enc_nvfp4(enc, e, l->v, e->dContext, 0, e->dVNew, 0, nNew);
                }
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pKCacheF16];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dKNew offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dVNew offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->kNorm offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->kCache offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->vCache offset:0 atIndex:4];
                [enc setBytes:&e->nKV length:4 atIndex:5];
                [enc setBytes:&e->headDim length:4 atIndex:6];
                [enc setBytes:&e->eps length:4 atIndex:7];
                [enc setBytes:&e->theta length:4 atIndex:8];
                [enc setBytes:&ctxStart length:4 atIndex:9];
                [enc setBytes:&nNew length:4 atIndex:10];
                [enc setBytes:&e->ctxWindow length:4 atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(e->nKV, nNew, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }

        // Phase 2: draft block through all layers using fused half2 LUT256 kernels.
        for (uint32_t li = 0; li < e->nLayers; li++) {
            gmd_layer* l = &e->layers[li];
            gmd_enc_rmsnorm_h(enc, e, e->dBlockX, 0, l->inputNorm, e->dNormY, e->dXH, B, 1u);
            if (l->hasAttnConv) {
                gmd_enc_bf16_h(enc, e, l->attnConvProj, e->dXH, e->dDelta, 0, B);
                gmd_enc_conv_h(enc, e, e->dNormY, l->attnConvBase, e->dDelta, e->dConvOut, e->dXH, B, 0u, 1u);
            }
            gmd_enc_qkv_h(enc, e, l, e->dXH, B);

            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pKNormRoPEBlk];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dK offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->kNorm offset:0 atIndex:1];
            [enc setBytes:&e->nKV length:4 atIndex:2];
            [enc setBytes:&e->headDim length:4 atIndex:3];
            [enc setBytes:&e->eps length:4 atIndex:4];
            [enc setBytes:&e->theta length:4 atIndex:5];
            [enc setBytes:&totalCtx length:4 atIndex:6];
            [enc setBytes:&B length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(e->nKV, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGQACtx];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dQ offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->kCache offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->vCache offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dK offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dV offset:0 atIndex:4];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->qNorm offset:0 atIndex:5];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dAttn offset:0 atIndex:6];
            [enc setBytes:&e->nQ length:4 atIndex:7];
            [enc setBytes:&e->nKV length:4 atIndex:8];
            [enc setBytes:&e->headDim length:4 atIndex:9];
            [enc setBytes:&e->eps length:4 atIndex:10];
            [enc setBytes:&e->theta length:4 atIndex:11];
            [enc setBytes:&totalCtx length:4 atIndex:12];
            [enc setBytes:&e->ctxWindow length:4 atIndex:13];
            [enc setBytes:&B length:4 atIndex:14];
            [enc dispatchThreadgroups:MTLSizeMake(e->nQ, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            gmd_enc_f32_to_f16(enc, e, e->dAttn, 0, B * e->qDim);
            gmd_enc_nvfp4_h(enc, e, l->o, e->dXH, e->dO, 0, B);
            void* attnOut = e->dO;
            if (l->hasAttnConv) {
                gmd_enc_conv_h(enc, e, e->dO, l->attnConvBase, e->dDelta, e->dConvOut, e->dXH, B, 1u, 0u);
                attnOut = e->dConvOut;
            }
            gmd_enc_res(enc, e, e->dBlockX, attnOut, B * h);

            gmd_enc_rmsnorm_h(enc, e, e->dBlockX, 0, l->postNorm, e->dNormY, e->dXH, B, 1u);
            if (l->hasMlpConv) {
                gmd_enc_bf16_h(enc, e, l->mlpConvProj, e->dXH, e->dDelta, 0, B);
                gmd_enc_conv_h(enc, e, e->dNormY, l->mlpConvBase, e->dDelta, e->dConvOut, e->dXH, B, 0u, 1u);
            }
            // Write half SwiGLU activation directly into dGate (sized B*inter*4 >= B*inter*2).
            gmd_enc_gate_up_swiglu_h(enc, e, l->gate, l->up, e->dXH, e->dGate, B);
            gmd_enc_nvfp4_h(enc, e, l->down, e->dGate, e->dDown, 0, B);
            void* mlpOut = e->dDown;
            if (l->hasMlpConv) {
                gmd_enc_conv_h(enc, e, e->dDown, l->mlpConvBase, e->dDelta, e->dConvOut, e->dXH, B, 1u, 0u);
                mlpOut = e->dConvOut;
            }
            gmd_enc_res(enc, e, e->dBlockX, mlpOut, B * h);
        }

        if (e->hasNormW) {
            gmd_enc_rmsnorm_h(enc, e, e->dBlockX, (size_t)h * 4, e->normW, e->dNormY, e->dXH, count, 1u);
        } else {
            gmd_enc_copy(enc, e, e->dNormY, 0, e->dBlockX, (size_t)h * 4, count * h);
            gmd_enc_f32_to_f16(enc, e, e->dNormY, 0, count * h);
        }
        if (e->rank > 0u) {
            gmd_enc_bf16_h(enc, e, e->hiddenProj, e->dXH, e->dZ, 0, count);
        }

        uint32_t lmBlocks = e->lmBlocks;
        if ((e->hidden & 63u) == 0u && count >= 2u && count <= 16u && e->pTopK1MMAFast) {
            uint32_t maxB = (e->vocab + 63u) / 64u;
            if (maxB < lmBlocks) lmBlocks = maxB;
            if (lmBlocks == 0u) lmBlocks = 1u;
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pTopK1MMAFast];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->lmCodes offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->lmScales offset:0 atIndex:1];
            [enc setBytes:&e->lmScale2 length:4 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopS1V offset:0 atIndex:4];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopS1I offset:0 atIndex:5];
            [enc setBytes:&e->vocab length:4 atIndex:6];
            [enc setBytes:&e->hidden length:4 atIndex:7];
            [enc setBytes:&count length:4 atIndex:8];
            [enc setBytes:&e->topK length:4 atIndex:9];
            [enc setBytes:&lmBlocks length:4 atIndex:10];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(lmBlocks, (count + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if ((e->hidden & 15u) == 0u && count >= 1u && count <= 8u && e->pTopK1LUT) {
            uint32_t maxB = (e->vocab + 7u) / 8u;
            if (maxB < lmBlocks) lmBlocks = maxB;
            if (lmBlocks == 0u) lmBlocks = 1u;
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pTopK1LUT];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->lmCodes offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->lmScales offset:0 atIndex:1];
            [enc setBytes:&e->lmScale2 length:4 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopS1V offset:0 atIndex:4];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopS1I offset:0 atIndex:5];
            [enc setBytes:&e->vocab length:4 atIndex:6];
            [enc setBytes:&e->hidden length:4 atIndex:7];
            [enc setBytes:&count length:4 atIndex:8];
            [enc setBytes:&e->topK length:4 atIndex:9];
            [enc setBytes:&lmBlocks length:4 atIndex:10];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(lmBlocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pTopK1];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->lmCodes offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->lmScales offset:0 atIndex:1];
            [enc setBytes:&e->lmScale2 length:4 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dNormY offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopS1V offset:0 atIndex:4];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopS1I offset:0 atIndex:5];
            [enc setBytes:&e->vocab length:4 atIndex:6];
            [enc setBytes:&e->hidden length:4 atIndex:7];
            [enc setBytes:&count length:4 atIndex:8];
            [enc setBytes:&e->topK length:4 atIndex:9];
            [enc setBytes:&lmBlocks length:4 atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(lmBlocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pTopK2Par];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopS1V offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopS1I offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopV offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopI offset:0 atIndex:3];
        [enc setBytes:&lmBlocks length:4 atIndex:4];
        [enc setBytes:&count length:4 atIndex:5];
        [enc setBytes:&e->topK length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            if (errOut) *errOut = gmd_strdup(cb.error ? cb.error.localizedDescription : @"Metal command buffer failed");
            return 1;
        }
        memcpy(topVOut, [(__bridge id<MTLBuffer>)e->dTopV contents], (size_t)count * e->topK * 4);
        memcpy(topIOut, [(__bridge id<MTLBuffer>)e->dTopI contents], (size_t)count * e->topK * 4);
        if (e->rank > 0u) {
            memcpy(zOut, [(__bridge id<MTLBuffer>)e->dZ contents], (size_t)count * e->rank * 4);
        }
        return 0;
    }
}

static int gmd_run_draft_ctx(gmd_engine* e, const float* concat, uint32_t ctxStart, uint32_t nNew,
    const float* blockIn, uint32_t count, float* topVOut, int32_t* topIOut, float* zOut, char** errOut)
{
    return gmd_run_draft_ctx_impl(e, concat, NULL, 0u, 0u, ctxStart, nNew, blockIn, NULL, count, topVOut, topIOut, zOut, errOut);
}

static int gmd_run_draft_ctx_device(gmd_engine* e, void* dTaps, uint32_t capRows, uint32_t startRow,
    uint32_t ctxStart, uint32_t nNew, void* dAnchor, uint32_t count,
    float* topVOut, int32_t* topIOut, float* zOut, char** errOut)
{
    return gmd_run_draft_ctx_impl(e, NULL, dTaps, capRows, startRow, ctxStart, nNew, NULL, dAnchor, count, topVOut, topIOut, zOut, errOut);
}

static void gmd_replace_buf(id<MTLDevice> dev, void** slot, size_t oldBytes, size_t newBytes, uint64_t* total) {
    if (*slot) {
        gmd_release(*slot);
        *slot = NULL;
        if (*total >= (uint64_t)oldBytes) *total -= (uint64_t)oldBytes;
    }
    *slot = gmd_alloc_buf(dev, newBytes, NULL, total);
}

static int gmd_enable_multislot(gmd_engine* e, uint32_t maxSlots, char** errOut) {
    if (!e || maxSlots == 0u) {
        if (errOut) *errOut = strdup("invalid maxSlots");
        return 1;
    }
    if (gmd_wait_ingest(e, errOut) != 0) return 1;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)e->dev;
        uint32_t oldSlots = e->maxSlots > 0u ? e->maxSlots : 1u;
        size_t oldCacheBytes = (size_t)oldSlots * e->ctxWindow * e->kvDim * 2u;
        size_t newCacheBytes = (size_t)maxSlots * e->ctxWindow * e->kvDim * 2u;
        for (uint32_t li = 0; li < e->nLayers; li++) {
            gmd_replace_buf(dev, &e->layers[li].kCache, oldCacheBytes, newCacheBytes, &e->metalBytes);
            gmd_replace_buf(dev, &e->layers[li].vCache, oldCacheBytes, newCacheBytes, &e->metalBytes);
            if (!e->layers[li].kCache || !e->layers[li].vCache) {
                if (errOut) *errOut = strdup("failed to allocate multi-slot KV cache");
                return 1;
            }
        }
        uint32_t B = e->actBatchCap > 0u ? e->actBatchCap : e->maxBlock;
        const uint32_t msB = 16u;
        if (B < msB) {
            uint32_t h = e->hidden, inter = e->inter, qd = e->qDim, kvd = e->kvDim;
            uint32_t maxRowB = msB > e->maxIngest ? msB : e->maxIngest;
            uint32_t oldMaxRowB = B > e->maxIngest ? B : e->maxIngest;
            uint32_t maxDim = e->nTaps * h;
            if (inter > maxDim) maxDim = inter;
            if (qd > maxDim) maxDim = qd;
            if (maxRowB > oldMaxRowB) {
                gmd_replace_buf(dev, &e->dXH, (size_t)oldMaxRowB * maxDim * 2u, (size_t)maxRowB * maxDim * 2u, &e->metalBytes);
            }
            gmd_replace_buf(dev, &e->dBlockX,  (size_t)B * h * 4u,              (size_t)msB * h * 4u, &e->metalBytes);
            gmd_replace_buf(dev, &e->dNormY,   (size_t)B * h * 4u,              (size_t)msB * h * 4u, &e->metalBytes);
            gmd_replace_buf(dev, &e->dDelta,   (size_t)B * e->convOutDim * 4u,  (size_t)msB * e->convOutDim * 4u, &e->metalBytes);
            gmd_replace_buf(dev, &e->dConvOut, (size_t)B * h * 4u,              (size_t)msB * h * 4u, &e->metalBytes);
            gmd_replace_buf(dev, &e->dKVIn,    (size_t)(B + 1u) * h * 4u,       (size_t)(msB + 1u) * h * 4u, &e->metalBytes);
            gmd_replace_buf(dev, &e->dQ,       (size_t)B * qd * 4u,             (size_t)msB * qd * 4u, &e->metalBytes);
            gmd_replace_buf(dev, &e->dK,       (size_t)(B + 1u) * kvd * 4u,     (size_t)(msB + 1u) * kvd * 4u, &e->metalBytes);
            gmd_replace_buf(dev, &e->dV,       (size_t)(B + 1u) * kvd * 4u,     (size_t)(msB + 1u) * kvd * 4u, &e->metalBytes);
            gmd_replace_buf(dev, &e->dAttn,    (size_t)B * qd * 4u,             (size_t)msB * qd * 4u, &e->metalBytes);
            gmd_replace_buf(dev, &e->dO,       (size_t)B * h * 4u,              (size_t)msB * h * 4u, &e->metalBytes);
            gmd_replace_buf(dev, &e->dGate,    (size_t)B * inter * 4u,          (size_t)msB * inter * 4u, &e->metalBytes);
            gmd_replace_buf(dev, &e->dUp,      (size_t)B * inter * 4u,          (size_t)msB * inter * 4u, &e->metalBytes);
            gmd_replace_buf(dev, &e->dDown,    (size_t)B * h * 4u,              (size_t)msB * h * 4u, &e->metalBytes);
            uint32_t rk = e->rank > 0u ? e->rank : 1u;
            gmd_replace_buf(dev, &e->dZ,       (size_t)rk * B * 4u,             (size_t)rk * msB * 4u, &e->metalBytes);
            gmd_replace_buf(dev, &e->dTopS1V,  (size_t)B * e->lmBlocks * e->topK * 4u, (size_t)msB * e->lmBlocks * e->topK * 4u, &e->metalBytes);
            gmd_replace_buf(dev, &e->dTopS1I,  (size_t)B * e->lmBlocks * e->topK * 4u, (size_t)msB * e->lmBlocks * e->topK * 4u, &e->metalBytes);
            gmd_replace_buf(dev, &e->dTopV,    (size_t)B * e->topK * 4u,        (size_t)msB * e->topK * 4u, &e->metalBytes);
            gmd_replace_buf(dev, &e->dTopI,    (size_t)B * e->topK * 4u,        (size_t)msB * e->topK * 4u, &e->metalBytes);
            e->actBatchCap = msB;
        }
        if (!e->dCtxMeta) {
            e->dCtxMeta = gmd_alloc_buf(dev, (size_t)e->maxIngest * 2u * 4u, NULL, &e->metalBytes);
        }
        if (!e->dDraftMeta) {
            e->dDraftMeta = gmd_alloc_buf(dev, (size_t)msB * 2u * 4u, NULL, &e->metalBytes);
        }
        if (!e->dAnchors) {
            e->dAnchors = gmd_alloc_buf(dev, (size_t)msB * e->hidden * 4u, NULL, &e->metalBytes);
        }
        if (!e->dCtxMeta || !e->dDraftMeta || !e->dAnchors) {
            if (errOut) *errOut = strdup("failed to allocate multi-slot metadata buffers");
            return 1;
        }
        e->maxSlots = maxSlots;
        return 0;
    }
}

static int gmd_copy_slot_context(gmd_engine* e, uint32_t dstSlot, uint32_t srcSlot, uint32_t startIdx, uint32_t first, uint32_t second, char** errOut) {
    if (gmd_wait_ingest(e, errOut) != 0) return 1;
    if (first == 0u && second == 0u) return 0;
    @autoreleasepool {
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)e->queue;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (!cb || !blit) {
            if (errOut) *errOut = strdup("failed to create Metal blit encoder");
            return 1;
        }
        size_t rowBytes = (size_t)e->kvDim * 2u;
        size_t slotStride = (size_t)e->ctxWindow * rowBytes;
        size_t srcBase = (size_t)srcSlot * slotStride;
        size_t dstBase = (size_t)dstSlot * slotStride;
        for (uint32_t li = 0; li < e->nLayers; li++) {
            id<MTLBuffer> kc = (__bridge id<MTLBuffer>)e->layers[li].kCache;
            id<MTLBuffer> vc = (__bridge id<MTLBuffer>)e->layers[li].vCache;
            if (first > 0u) {
                size_t off = (size_t)startIdx * rowBytes;
                size_t len = (size_t)first * rowBytes;
                [blit copyFromBuffer:kc sourceOffset:srcBase + off toBuffer:kc destinationOffset:dstBase + off size:len];
                [blit copyFromBuffer:vc sourceOffset:srcBase + off toBuffer:vc destinationOffset:dstBase + off size:len];
            }
            if (second > 0u) {
                size_t len = (size_t)second * rowBytes;
                [blit copyFromBuffer:kc sourceOffset:srcBase toBuffer:kc destinationOffset:dstBase size:len];
                [blit copyFromBuffer:vc sourceOffset:srcBase toBuffer:vc destinationOffset:dstBase size:len];
            }
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            if (errOut) *errOut = gmd_strdup(cb.error ? cb.error.localizedDescription : @"Metal blit copy failed");
            return 1;
        }
        return 0;
    }
}

static int gmd_ingest_context_slot_impl(gmd_engine* e, uint32_t slot, const float* concat, void* dTaps, uint32_t capRows, uint32_t startRow, uint32_t ctxStart, uint32_t nNew, char** errOut) {
    if (nNew == 0u) return 0;
    @autoreleasepool {
        uint32_t h = e->hidden;
        if (!dTaps) {
            if (gmd_wait_ingest(e, errOut) != 0) return 1;
            memcpy([(__bridge id<MTLBuffer>)e->dConcat contents], concat, (size_t)nNew * e->nTaps * h * 4);
        }
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)e->queue;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!cb || !enc) {
            if (errOut) *errOut = strdup("failed to create Metal command buffer");
            return 1;
        }
        if (dTaps) {
            gmd_enc_pack_taps_f16(enc, e, dTaps, capRows, startRow, nNew);
        } else {
            gmd_enc_f32_to_f16(enc, e, e->dConcat, 0, nNew * e->nTaps * h);
        }
        if ((e->fc.cols & 15u) == 0u) {
            gmd_enc_nvfp4_h(enc, e, e->fc, e->dXH, e->dContext, 0, nNew);
        } else {
            gmd_enc_nvfp4(enc, e, e->fc, e->dConcat, 0, e->dContext, 0, nNew);
        }
        if (e->hasHiddenNorm) {
            gmd_enc_rmsnorm_h(enc, e, e->dContext, 0, e->hiddenNorm, e->dContext, e->dXH, nNew, 1u);
        } else {
            gmd_enc_f32_to_f16(enc, e, e->dContext, 0, nNew * h);
        }
        size_t slotOff = (size_t)slot * (size_t)e->ctxWindow * (size_t)e->kvDim * 2u;
        for (uint32_t li = 0; li < e->nLayers; li++) {
            gmd_layer* l = &e->layers[li];
            if ((l->k.cols & 15u) == 0u) {
                gmd_enc_nvfp4_h(enc, e, l->k, e->dXH, e->dKNew, 0, nNew);
                gmd_enc_nvfp4_h(enc, e, l->v, e->dXH, e->dVNew, 0, nNew);
            } else {
                gmd_enc_nvfp4(enc, e, l->k, e->dContext, 0, e->dKNew, 0, nNew);
                gmd_enc_nvfp4(enc, e, l->v, e->dContext, 0, e->dVNew, 0, nNew);
            }
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pKCacheF16];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dKNew offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dVNew offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->kNorm offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->kCache offset:slotOff atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->vCache offset:slotOff atIndex:4];
            [enc setBytes:&e->nKV length:4 atIndex:5];
            [enc setBytes:&e->headDim length:4 atIndex:6];
            [enc setBytes:&e->eps length:4 atIndex:7];
            [enc setBytes:&e->theta length:4 atIndex:8];
            [enc setBytes:&ctxStart length:4 atIndex:9];
            [enc setBytes:&nNew length:4 atIndex:10];
            [enc setBytes:&e->ctxWindow length:4 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(e->nKV, nNew, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        return gmd_track_cb(e, cb, 1, errOut);
    }
}

static int gmd_ingest_context_slots_meta(gmd_engine* e, const float* concat, const uint32_t* ctxMeta, uint32_t nNew, char** errOut) {
    if (nNew == 0u) return 0;
    if (gmd_wait_ingest(e, errOut) != 0) return 1;
    @autoreleasepool {
        uint32_t h = e->hidden;
        memcpy([(__bridge id<MTLBuffer>)e->dConcat contents], concat, (size_t)nNew * e->nTaps * h * 4);
        memcpy([(__bridge id<MTLBuffer>)e->dCtxMeta contents], ctxMeta, (size_t)nNew * 2u * 4);
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)e->queue;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!cb || !enc) {
            if (errOut) *errOut = strdup("failed to create Metal command buffer");
            return 1;
        }
        gmd_enc_f32_to_f16(enc, e, e->dConcat, 0, nNew * e->nTaps * h);
        if ((e->fc.cols & 15u) == 0u) {
            gmd_enc_nvfp4_h(enc, e, e->fc, e->dXH, e->dContext, 0, nNew);
        } else {
            gmd_enc_nvfp4(enc, e, e->fc, e->dConcat, 0, e->dContext, 0, nNew);
        }
        if (e->hasHiddenNorm) {
            gmd_enc_rmsnorm_h(enc, e, e->dContext, 0, e->hiddenNorm, e->dContext, e->dXH, nNew, 1u);
        } else {
            gmd_enc_f32_to_f16(enc, e, e->dContext, 0, nNew * h);
        }
        for (uint32_t li = 0; li < e->nLayers; li++) {
            gmd_layer* l = &e->layers[li];
            if ((l->k.cols & 15u) == 0u) {
                gmd_enc_nvfp4_h(enc, e, l->k, e->dXH, e->dKNew, 0, nNew);
                gmd_enc_nvfp4_h(enc, e, l->v, e->dXH, e->dVNew, 0, nNew);
            } else {
                gmd_enc_nvfp4(enc, e, l->k, e->dContext, 0, e->dKNew, 0, nNew);
                gmd_enc_nvfp4(enc, e, l->v, e->dContext, 0, e->dVNew, 0, nNew);
            }
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pKCacheF16Slots];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dKNew offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dVNew offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->kNorm offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->kCache offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->vCache offset:0 atIndex:4];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dCtxMeta offset:0 atIndex:5];
            [enc setBytes:&e->nKV length:4 atIndex:6];
            [enc setBytes:&e->headDim length:4 atIndex:7];
            [enc setBytes:&e->eps length:4 atIndex:8];
            [enc setBytes:&e->theta length:4 atIndex:9];
            [enc setBytes:&nNew length:4 atIndex:10];
            [enc setBytes:&e->ctxWindow length:4 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(e->nKV, nNew, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        return gmd_track_cb(e, cb, 1, errOut);
    }
}

static void gmd_enc_conv_h_slots(id<MTLComputeCommandEncoder> enc, gmd_engine* e, void* x, void* base, void* delta, void* out, void* outH, uint32_t batch, uint32_t side, uint32_t writeH, uint32_t blkSize) {
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pConvHSlots];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)base offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)delta offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)outH offset:0 atIndex:4];
    [enc setBytes:&batch length:4 atIndex:5];
    [enc setBytes:&e->hidden length:4 atIndex:6];
    [enc setBytes:&e->convG length:4 atIndex:7];
    [enc setBytes:&e->convK length:4 atIndex:8];
    [enc setBytes:&side length:4 atIndex:9];
    [enc setBytes:&writeH length:4 atIndex:10];
    [enc setBytes:&blkSize length:4 atIndex:11];
    uint32_t n = batch * e->hidden;
    [enc dispatchThreadgroups:MTLSizeMake((n + 127u) / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static int gmd_run_draft_multislot(gmd_engine* e, void* dAnchors, const float* hostAnchors,
    const uint32_t* draftMeta, uint32_t numSlots, uint32_t count,
    float* topVOut, int32_t* topIOut, float* zOut, char** errOut)
{
    @autoreleasepool {
        uint32_t blk = count + 1u;
        uint32_t B = numSlots * blk;
        uint32_t totalDraft = numSlots * count;
        uint32_t h = e->hidden;

        if (hostAnchors) {
            memcpy([(__bridge id<MTLBuffer>)e->dAnchors contents], hostAnchors, (size_t)numSlots * h * 4u);
            dAnchors = e->dAnchors;
        }
        memcpy([(__bridge id<MTLBuffer>)e->dDraftMeta contents], draftMeta, (size_t)numSlots * 2u * 4u);

        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)e->queue;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!cb || !enc) {
            if (errOut) *errOut = strdup("failed to create Metal command buffer");
            return 1;
        }

        // 1. Prepare block input [S * blk, hidden] from S anchors + shared dMask.
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pPrepareBlockMulti];
        [enc setBuffer:(__bridge id<MTLBuffer>)dAnchors offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dMask offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBlockX offset:0 atIndex:2];
        [enc setBytes:&h length:4 atIndex:3];
        [enc setBytes:&numSlots length:4 atIndex:4];
        [enc setBytes:&blk length:4 atIndex:5];
        uint32_t prepN = B * h;
        [enc dispatchThreadgroups:MTLSizeMake((prepN + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 2. All DFlash-2 layers in one command buffer.
        for (uint32_t li = 0; li < e->nLayers; li++) {
            gmd_layer* l = &e->layers[li];
            gmd_enc_rmsnorm_h(enc, e, e->dBlockX, 0, l->inputNorm, e->dNormY, e->dXH, B, 1u);
            if (l->hasAttnConv) {
                gmd_enc_bf16_h(enc, e, l->attnConvProj, e->dXH, e->dDelta, 0, B);
                gmd_enc_conv_h_slots(enc, e, e->dNormY, l->attnConvBase, e->dDelta, e->dConvOut, e->dXH, B, 0u, 1u, blk);
            }
            gmd_enc_qkv_h(enc, e, l, e->dXH, B);

            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pKNormRoPEBlkSlots];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dK offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->kNorm offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dDraftMeta offset:0 atIndex:2];
            [enc setBytes:&e->nKV length:4 atIndex:3];
            [enc setBytes:&e->headDim length:4 atIndex:4];
            [enc setBytes:&e->eps length:4 atIndex:5];
            [enc setBytes:&e->theta length:4 atIndex:6];
            [enc setBytes:&blk length:4 atIndex:7];
            [enc setBytes:&B length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(e->nKV, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGQACtxSlots];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dQ offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->kCache offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->vCache offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dK offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dV offset:0 atIndex:4];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->qNorm offset:0 atIndex:5];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dDraftMeta offset:0 atIndex:6];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dAttn offset:0 atIndex:7];
            [enc setBytes:&e->nQ length:4 atIndex:8];
            [enc setBytes:&e->nKV length:4 atIndex:9];
            [enc setBytes:&e->headDim length:4 atIndex:10];
            [enc setBytes:&e->eps length:4 atIndex:11];
            [enc setBytes:&e->theta length:4 atIndex:12];
            [enc setBytes:&e->ctxWindow length:4 atIndex:13];
            [enc setBytes:&blk length:4 atIndex:14];
            [enc setBytes:&B length:4 atIndex:15];
            [enc dispatchThreadgroups:MTLSizeMake(e->nQ, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            gmd_enc_f32_to_f16(enc, e, e->dAttn, 0, B * e->qDim);
            gmd_enc_nvfp4_h(enc, e, l->o, e->dXH, e->dO, 0, B);
            void* attnOut = e->dO;
            if (l->hasAttnConv) {
                gmd_enc_conv_h_slots(enc, e, e->dO, l->attnConvBase, e->dDelta, e->dConvOut, e->dXH, B, 1u, 0u, blk);
                attnOut = e->dConvOut;
            }
            gmd_enc_res(enc, e, e->dBlockX, attnOut, B * h);

            gmd_enc_rmsnorm_h(enc, e, e->dBlockX, 0, l->postNorm, e->dNormY, e->dXH, B, 1u);
            if (l->hasMlpConv) {
                gmd_enc_bf16_h(enc, e, l->mlpConvProj, e->dXH, e->dDelta, 0, B);
                gmd_enc_conv_h_slots(enc, e, e->dNormY, l->mlpConvBase, e->dDelta, e->dConvOut, e->dXH, B, 0u, 1u, blk);
            }
            gmd_enc_gate_up_swiglu_h(enc, e, l->gate, l->up, e->dXH, e->dGate, B);
            gmd_enc_nvfp4_h(enc, e, l->down, e->dGate, e->dDown, 0, B);
            void* mlpOut = e->dDown;
            if (l->hasMlpConv) {
                gmd_enc_conv_h_slots(enc, e, e->dDown, l->mlpConvBase, e->dDelta, e->dConvOut, e->dXH, B, 1u, 0u, blk);
                mlpOut = e->dConvOut;
            }
            gmd_enc_res(enc, e, e->dBlockX, mlpOut, B * h);
        }

        // 3. Compact draft-only rows [S*count, h] into dO (skipping anchor row 0 of each slot).
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGatherDraftRows];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBlockX offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dO offset:0 atIndex:1];
        [enc setBytes:&h length:4 atIndex:2];
        [enc setBytes:&numSlots length:4 atIndex:3];
        [enc setBytes:&count length:4 atIndex:4];
        uint32_t draftN = totalDraft * h;
        [enc dispatchThreadgroups:MTLSizeMake((draftN + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 4. Final norm -> BOTH dNormY (FP32) and dXH (FP16) for hiddenProj & LM-head.
        if (e->hasNormW) {
            gmd_enc_rmsnorm_h(enc, e, e->dO, 0, e->normW, e->dNormY, e->dXH, totalDraft, 1u);
        } else {
            gmd_enc_copy(enc, e, e->dNormY, 0, e->dO, 0, draftN);
            gmd_enc_f32_to_f16(enc, e, e->dNormY, 0, draftN);
        }
        if (e->rank > 0u) {
            gmd_enc_bf16_h(enc, e, e->hiddenProj, e->dXH, e->dZ, 0, totalDraft);
        }

        // 5. Batched LM-head top-K over all S*count draft rows in ONE pass.
        uint32_t lmBlocks = e->lmBlocks;
        if ((e->hidden & 63u) == 0u && totalDraft >= 2u && totalDraft <= 16u && e->pTopK1MMAFast) {
            uint32_t maxB = (e->vocab + 63u) / 64u;
            if (maxB < lmBlocks) lmBlocks = maxB;
            if (lmBlocks == 0u) lmBlocks = 1u;
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pTopK1MMAFast];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->lmCodes offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->lmScales offset:0 atIndex:1];
            [enc setBytes:&e->lmScale2 length:4 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopS1V offset:0 atIndex:4];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopS1I offset:0 atIndex:5];
            [enc setBytes:&e->vocab length:4 atIndex:6];
            [enc setBytes:&e->hidden length:4 atIndex:7];
            [enc setBytes:&totalDraft length:4 atIndex:8];
            [enc setBytes:&e->topK length:4 atIndex:9];
            [enc setBytes:&lmBlocks length:4 atIndex:10];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(lmBlocks, (totalDraft + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if ((e->hidden & 15u) == 0u && totalDraft >= 1u && totalDraft <= 8u && e->pTopK1LUT) {
            uint32_t maxB = (e->vocab + 7u) / 8u;
            if (maxB < lmBlocks) lmBlocks = maxB;
            if (lmBlocks == 0u) lmBlocks = 1u;
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pTopK1LUT];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->lmCodes offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->lmScales offset:0 atIndex:1];
            [enc setBytes:&e->lmScale2 length:4 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopS1V offset:0 atIndex:4];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopS1I offset:0 atIndex:5];
            [enc setBytes:&e->vocab length:4 atIndex:6];
            [enc setBytes:&e->hidden length:4 atIndex:7];
            [enc setBytes:&totalDraft length:4 atIndex:8];
            [enc setBytes:&e->topK length:4 atIndex:9];
            [enc setBytes:&lmBlocks length:4 atIndex:10];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(lmBlocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pTopK1];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->lmCodes offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->lmScales offset:0 atIndex:1];
            [enc setBytes:&e->lmScale2 length:4 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dNormY offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopS1V offset:0 atIndex:4];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopS1I offset:0 atIndex:5];
            [enc setBytes:&e->vocab length:4 atIndex:6];
            [enc setBytes:&e->hidden length:4 atIndex:7];
            [enc setBytes:&totalDraft length:4 atIndex:8];
            [enc setBytes:&e->topK length:4 atIndex:9];
            [enc setBytes:&lmBlocks length:4 atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(lmBlocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pTopK2Par];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopS1V offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopS1I offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopV offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopI offset:0 atIndex:3];
        [enc setBytes:&lmBlocks length:4 atIndex:4];
        [enc setBytes:&totalDraft length:4 atIndex:5];
        [enc setBytes:&e->topK length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(totalDraft, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            if (errOut) *errOut = gmd_strdup(cb.error ? cb.error.localizedDescription : @"Metal multi-slot command buffer failed");
            return 1;
        }
        memcpy(topVOut, [(__bridge id<MTLBuffer>)e->dTopV contents], (size_t)totalDraft * e->topK * 4u);
        memcpy(topIOut, [(__bridge id<MTLBuffer>)e->dTopI contents], (size_t)totalDraft * e->topK * 4u);
        if (e->rank > 0u) {
            memcpy(zOut, [(__bridge id<MTLBuffer>)e->dZ contents], (size_t)totalDraft * e->rank * 4u);
        }
        return 0;
    }
}

static double gmd_time_block(id<MTLCommandQueue> q, void (^block)(id<MTLComputeCommandEncoder>)) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        block(enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }
}

static void gmd_bench_breakdown(gmd_engine* e, uint32_t totalCtx, uint32_t count, int warmup, int iters, double* outMs) {
    // outMs[10]: 0=qkv, 1=gqa, 2=o, 3=gu, 4=down, 5=normConv, 6=lmS1, 7=lmS2, 8=f16, 9=hiddenProj
    for (int i = 0; i < 10; i++) outMs[i] = 0.0;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)e->queue;
    gmd_layer* l = &e->layers[0];
    uint32_t B = count + 1u;
    uint32_t lmBlocks = e->lmBlocks;
    uint32_t tiles = (e->vocab + 63u) / 64u;
    if (tiles < lmBlocks) lmBlocks = tiles;
    if (lmBlocks == 0u) lmBlocks = 1u;
    for (int it = 0; it < warmup + iters; it++) {
        int rec = (it >= warmup);
        double t;
        t = gmd_time_block(q, ^(id<MTLComputeCommandEncoder> enc) {
            gmd_enc_f32_to_f16(enc, e, e->dNormY, 0, B * e->hidden);
        });
        if (rec) outMs[8] += t;
        t = gmd_time_block(q, ^(id<MTLComputeCommandEncoder> enc) {
            gmd_enc_qkv_h(enc, e, l, e->dXH, B);
        });
        if (rec) outMs[0] += t;
        t = gmd_time_block(q, ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pKNormRoPEBlk];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dK offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->kNorm offset:0 atIndex:1];
            [enc setBytes:&e->nKV length:4 atIndex:2];
            [enc setBytes:&e->headDim length:4 atIndex:3];
            [enc setBytes:&e->eps length:4 atIndex:4];
            [enc setBytes:&e->theta length:4 atIndex:5];
            [enc setBytes:&totalCtx length:4 atIndex:6];
            [enc setBytes:&B length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(e->nKV, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGQACtx];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dQ offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->kCache offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->vCache offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dK offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dV offset:0 atIndex:4];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->qNorm offset:0 atIndex:5];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dAttn offset:0 atIndex:6];
            [enc setBytes:&e->nQ length:4 atIndex:7];
            [enc setBytes:&e->nKV length:4 atIndex:8];
            [enc setBytes:&e->headDim length:4 atIndex:9];
            [enc setBytes:&e->eps length:4 atIndex:10];
            [enc setBytes:&e->theta length:4 atIndex:11];
            [enc setBytes:&totalCtx length:4 atIndex:12];
            [enc setBytes:&e->ctxWindow length:4 atIndex:13];
            [enc setBytes:&B length:4 atIndex:14];
            [enc dispatchThreadgroups:MTLSizeMake(e->nQ, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        if (rec) outMs[1] += t;
        t = gmd_time_block(q, ^(id<MTLComputeCommandEncoder> enc) {
            gmd_enc_f32_to_f16(enc, e, e->dAttn, 0, B * e->qDim);
            gmd_enc_nvfp4_h(enc, e, l->o, e->dXH, e->dO, 0, B);
        });
        if (rec) outMs[2] += t;
        t = gmd_time_block(q, ^(id<MTLComputeCommandEncoder> enc) {
            gmd_enc_gate_up_swiglu_h(enc, e, l->gate, l->up, e->dXH, e->dGate, B);
        });
        if (rec) outMs[3] += t;
        t = gmd_time_block(q, ^(id<MTLComputeCommandEncoder> enc) {
            gmd_enc_nvfp4_h(enc, e, l->down, e->dGate, e->dDown, 0, B);
        });
        if (rec) outMs[4] += t;
        t = gmd_time_block(q, ^(id<MTLComputeCommandEncoder> enc) {
            gmd_enc_rmsnorm_h(enc, e, e->dBlockX, 0, l->inputNorm, e->dNormY, e->dXH, B, 1u);
            if (l->hasAttnConv) {
                gmd_enc_bf16_h(enc, e, l->attnConvProj, e->dXH, e->dDelta, 0, B);
                gmd_enc_conv_h(enc, e, e->dNormY, l->attnConvBase, e->dDelta, e->dConvOut, e->dXH, B, 0u, 1u);
                gmd_enc_conv_h(enc, e, e->dO, l->attnConvBase, e->dDelta, e->dConvOut, e->dXH, B, 1u, 0u);
            }
            gmd_enc_res(enc, e, e->dBlockX, e->dO, B * e->hidden);
        });
        if (rec) outMs[5] += t;
        t = gmd_time_block(q, ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pTopK1MMAFast];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->lmCodes offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->lmScales offset:0 atIndex:1];
            [enc setBytes:&e->lmScale2 length:4 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopS1V offset:0 atIndex:4];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopS1I offset:0 atIndex:5];
            [enc setBytes:&e->vocab length:4 atIndex:6];
            [enc setBytes:&e->hidden length:4 atIndex:7];
            [enc setBytes:&count length:4 atIndex:8];
            [enc setBytes:&e->topK length:4 atIndex:9];
            [enc setBytes:&lmBlocks length:4 atIndex:10];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(lmBlocks, (count + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        if (rec) outMs[6] += t;
        t = gmd_time_block(q, ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pTopK2Par];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopS1V offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopS1I offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopV offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopI offset:0 atIndex:3];
            [enc setBytes:&lmBlocks length:4 atIndex:4];
            [enc setBytes:&count length:4 atIndex:5];
            [enc setBytes:&e->topK length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        if (rec) outMs[7] += t;
        t = gmd_time_block(q, ^(id<MTLComputeCommandEncoder> enc) {
            if (e->rank > 0u) gmd_enc_bf16_h(enc, e, e->hiddenProj, e->dXH, e->dZ, 0, count);
        });
        if (rec) outMs[9] += t;
    }
    for (int i = 0; i < 10; i++) outMs[i] /= (double)iters;
}

*/
import "C"

import (
	"fmt"
	"math"
	"os"
	"unsafe"

	"m31labs.dev/eos/runtime/backends/metal"
)

type dflash2MetalEngine struct {
	eng        *C.gmd_engine
	targetIDs  []int
	hidden     int
	vocab      int
	rank       int
	topK       int
	maxBlock   int
	ctxWindow  int
	ctxLen     int
	maxSlots   int
	slotCtxLen []int
	stageRows  int
	maxIngest  int
	predBook   []float32
	succBook   []float32

	concatHost []float32
	blockHost  []float32
	topVHost   []float32
	topIHost   []int32
	zHost      []float32
	maskSet    bool
}

func gmdTakeErr(ce *C.char) error {
	if ce == nil {
		return fmt.Errorf("dflash2 metal: unknown error")
	}
	defer C.free(unsafe.Pointer(ce))
	return fmt.Errorf("dflash2 metal: %s", C.GoString(ce))
}

func gmdUploadNVFP4(e *C.gmd_engine, dst *C.gmd_nvfp4, m *draftLinear) error {
	if m.kind != "NVFP4" || len(m.data) == 0 || len(m.scales) == 0 {
		return fmt.Errorf("dflash2 metal: expected raw NVFP4 matrix (%dx%d, kind=%s)", m.rows, m.cols, m.kind)
	}
	C.gmd_set_nvfp4(e, dst, unsafe.Pointer(&m.data[0]), C.size_t(len(m.data)), unsafe.Pointer(&m.scales[0]), C.size_t(len(m.scales)), C.float(m.scale2), C.uint32_t(m.rows), C.uint32_t(m.cols))
	return nil
}

func gmdUploadBF16(e *C.gmd_engine, dst *C.gmd_bf16, m *draftLinear) error {
	if m.kind != "BF16" || len(m.data) == 0 {
		return fmt.Errorf("dflash2 metal: expected raw BF16 matrix (%dx%d, kind=%s)", m.rows, m.cols, m.kind)
	}
	C.gmd_set_bf16(e, dst, unsafe.Pointer(&m.data[0]), C.size_t(len(m.data)), C.uint32_t(m.rows), C.uint32_t(m.cols))
	return nil
}

func newDFlash2MetalEngine(device, queue, lmCodes, lmScales unsafe.Pointer, lmScale2 float32, drafter *RealDFlash2Drafter) (*dflash2MetalEngine, error) {
	if drafter == nil || drafter.synthetic != nil {
		return nil, fmt.Errorf("dflash2 metal: real DFlash-2 drafter required")
	}
	c := drafter.Config
	if len(drafter.layers) != c.NumHiddenLayers || len(drafter.layers) == 0 {
		return nil, fmt.Errorf("dflash2 metal: incomplete drafter layers (%d/%d)", len(drafter.layers), c.NumHiddenLayers)
	}
	if drafter.fc.rows != c.HiddenSize || len(drafter.fc.data) == 0 {
		return nil, fmt.Errorf("dflash2 metal: raw fc weights missing (attach GPU drafter before QuantizeINT8)")
	}
	if lmCodes == nil || lmScales == nil {
		return nil, fmt.Errorf("dflash2 metal: nil target lm_head Metal buffers")
	}
	maxBlock := max(2, c.DFlashConfig.BlockSize)
	if maxBlock > 16 {
		maxBlock = 16
	}
	topK := min(16, max(1, c.DFlashConfig.SelectorTopK))
	theta := float32(drafter.theta)
	if theta <= 0 {
		theta = 500000
	}
	ctxWindow := c.EffectiveSlidingWindow()
	if ctxWindow < 1 {
		ctxWindow = 1
	}
	const maxIngest = 256
	eps := float32(c.RMSNormEps)
	if eps <= 0 {
		eps = 1e-5
	}
	src := C.CString(metal.MuseGlimmerDFlashMetalSource())
	defer C.free(unsafe.Pointer(src))
	var cerr *C.char
	eng := C.gmd_init(
		device, queue, lmCodes, lmScales, C.float(lmScale2), C.uint32_t(c.VocabSize),
		src, C.uint32_t(c.HiddenSize), C.uint32_t(c.IntermediateSize),
		C.uint32_t(c.NumAttentionHeads), C.uint32_t(c.NumKeyValueHeads), C.uint32_t(c.HeadDim),
		C.uint32_t(len(drafter.targetIDs)), C.uint32_t(c.DFlashConfig.ConvKernelSize), C.uint32_t(c.DFlashConfig.ConvGroupSize),
		C.uint32_t(c.DFlashConfig.SelectorRank), C.uint32_t(topK), C.uint32_t(maxBlock),
		C.uint32_t(len(drafter.layers)), C.uint32_t(ctxWindow), C.uint32_t(maxIngest), C.float(eps), C.float(theta), &cerr,
	)
	if eng == nil {
		return nil, gmdTakeErr(cerr)
	}
	fail := func(err error) (*dflash2MetalEngine, error) {
		C.gmd_free(eng)
		return nil, err
	}
	if err := gmdUploadNVFP4(eng, &eng.fc, &drafter.fc); err != nil {
		return fail(err)
	}
	if drafter.hiddenNorm != nil {
		eng.hiddenNorm = C.gmd_upload_f32(eng, (*C.float)(&drafter.hiddenNorm[0]), C.uint32_t(len(drafter.hiddenNorm)))
		eng.hasHiddenNorm = 1
	}
	if drafter.normW != nil {
		eng.normW = C.gmd_upload_f32(eng, (*C.float)(&drafter.normW[0]), C.uint32_t(len(drafter.normW)))
		eng.hasNormW = 1
	}
	if c.DFlashConfig.SelectorRank > 0 {
		if err := gmdUploadBF16(eng, &eng.hiddenProj, &drafter.hiddenProj); err != nil {
			return fail(err)
		}
	}
	cLayers := unsafe.Slice(eng.layers, len(drafter.layers))
	for i := range drafter.layers {
		srcL := &drafter.layers[i]
		dstL := &cLayers[i]
		dstL.inputNorm = C.gmd_upload_f32(eng, (*C.float)(&srcL.inputNorm[0]), C.uint32_t(len(srcL.inputNorm)))
		dstL.postNorm = C.gmd_upload_f32(eng, (*C.float)(&srcL.postNorm[0]), C.uint32_t(len(srcL.postNorm)))
		dstL.qNorm = C.gmd_upload_f32(eng, (*C.float)(&srcL.qNorm[0]), C.uint32_t(len(srcL.qNorm)))
		dstL.kNorm = C.gmd_upload_f32(eng, (*C.float)(&srcL.kNorm[0]), C.uint32_t(len(srcL.kNorm)))
		if srcL.attentionConv.base != nil {
			dstL.attnConvBase = C.gmd_upload_f32(eng, (*C.float)(&srcL.attentionConv.base[0]), C.uint32_t(len(srcL.attentionConv.base)))
			if err := gmdUploadBF16(eng, &dstL.attnConvProj, &srcL.attentionConv.proj); err != nil {
				return fail(err)
			}
			dstL.hasAttnConv = 1
		}
		if srcL.mlpConv.base != nil {
			dstL.mlpConvBase = C.gmd_upload_f32(eng, (*C.float)(&srcL.mlpConv.base[0]), C.uint32_t(len(srcL.mlpConv.base)))
			if err := gmdUploadBF16(eng, &dstL.mlpConvProj, &srcL.mlpConv.proj); err != nil {
				return fail(err)
			}
			dstL.hasMlpConv = 1
		}
		for _, pair := range []struct {
			dst *C.gmd_nvfp4
			src *draftLinear
		}{
			{&dstL.q, &srcL.q}, {&dstL.k, &srcL.k}, {&dstL.v, &srcL.v}, {&dstL.o, &srcL.o},
			{&dstL.gate, &srcL.gate}, {&dstL.up, &srcL.up}, {&dstL.down, &srcL.down},
		} {
			if err := gmdUploadNVFP4(eng, pair.dst, pair.src); err != nil {
				return fail(err)
			}
		}
	}
	return &dflash2MetalEngine{
		eng:        eng,
		targetIDs:  append([]int(nil), drafter.targetIDs...),
		hidden:     c.HiddenSize,
		vocab:      c.VocabSize,
		rank:       c.DFlashConfig.SelectorRank,
		topK:       topK,
		maxBlock:   maxBlock,
		ctxWindow:  ctxWindow,
		maxIngest:  maxIngest,
		predBook:   drafter.predBook,
		succBook:   drafter.succBook,
		concatHost: make([]float32, maxIngest*len(drafter.targetIDs)*c.HiddenSize),
		blockHost:  make([]float32, maxBlock*c.HiddenSize),
		topVHost:   make([]float32, maxBlock*topK),
		topIHost:   make([]int32, maxBlock*topK),
		zHost:      make([]float32, max(1, c.DFlashConfig.SelectorRank)*maxBlock),
	}, nil
}

func (m *dflash2MetalEngine) WaitPendingIngest() error {
	if m == nil || m.eng == nil {
		return nil
	}
	var cerr *C.char
	if C.gmd_wait_ingest(m.eng, &cerr) != 0 {
		return gmdTakeErr(cerr)
	}
	return nil
}

func (m *dflash2MetalEngine) FlushPendingIngest() error {
	if m == nil || m.eng == nil {
		return fmt.Errorf("dflash2 metal: engine closed")
	}
	if m.stageRows > 0 {
		var cerr *C.char
		rc := C.gmd_ingest_context_staged_async(m.eng, C.uint32_t(m.ctxLen), C.uint32_t(m.stageRows), &cerr)
		if rc != 0 {
			m.stageRows = 0
			_ = m.WaitPendingIngest()
			return gmdTakeErr(cerr)
		}
		m.ctxLen += m.stageRows
		m.stageRows = 0
	}
	return m.WaitPendingIngest()
}

func (m *dflash2MetalEngine) ResetContext() {
	if m == nil {
		return
	}
	_ = m.WaitPendingIngest()
	m.ctxLen = 0
	m.stageRows = 0
	if len(m.slotCtxLen) > 0 {
		m.slotCtxLen[0] = 0
	}
}

func (m *dflash2MetalEngine) TruncateContext(n int) {
	if m == nil {
		return
	}
	_ = m.WaitPendingIngest()
	m.stageRows = 0
	if n < 0 {
		n = 0
	}
	if n < m.ctxLen {
		m.ctxLen = n
	}
	if len(m.slotCtxLen) > 0 {
		m.slotCtxLen[0] = m.ctxLen
	}
}

func (m *dflash2MetalEngine) ContextLen() int {
	if m == nil {
		return 0
	}
	return m.ctxLen
}

func (m *dflash2MetalEngine) ContextWindow() int {
	if m == nil {
		return 0
	}
	return m.ctxWindow
}

func (m *dflash2MetalEngine) packContextRows(tapsByRow [][][]float32) (int, error) {
	nNew := len(tapsByRow)
	if nNew == 0 {
		return 0, nil
	}
	if nNew > m.maxIngest {
		return 0, fmt.Errorf("dflash2 metal: chunk %d exceeds maxIngest %d", nNew, m.maxIngest)
	}
	nTaps := len(m.targetIDs)
	concatCols := nTaps * m.hidden
	for r, taps := range tapsByRow {
		if len(taps) != nTaps {
			return 0, fmt.Errorf("dflash2 metal: row %d has %d taps, want %d", r, len(taps), nTaps)
		}
		rowOff := r * concatCols
		for ti, tap := range taps {
			if len(tap) != m.hidden {
				return 0, fmt.Errorf("dflash2 metal: row %d tap %d len %d != %d", r, ti, len(tap), m.hidden)
			}
			copy(m.concatHost[rowOff+ti*m.hidden:rowOff+(ti+1)*m.hidden], tap)
		}
	}
	return nNew, nil
}

func (m *dflash2MetalEngine) IngestContext(tapsByRow [][][]float32) error {
	if m == nil || m.eng == nil {
		return fmt.Errorf("dflash2 metal: engine closed")
	}
	if err := m.FlushPendingIngest(); err != nil {
		return err
	}
	if len(tapsByRow) == 0 {
		return nil
	}
	for off := 0; off < len(tapsByRow); off += m.maxIngest {
		end := min(off+m.maxIngest, len(tapsByRow))
		nNew, err := m.packContextRows(tapsByRow[off:end])
		if err != nil {
			return err
		}
		var cerr *C.char
		rc := C.gmd_ingest_context(m.eng, (*C.float)(&m.concatHost[0]), C.uint32_t(m.ctxLen), C.uint32_t(nNew), &cerr)
		if rc != 0 {
			return gmdTakeErr(cerr)
		}
		m.ctxLen += nNew
	}
	return nil
}

func (m *dflash2MetalEngine) SetMask(mask []float32) {
	if m == nil || m.eng == nil || len(mask) != m.hidden {
		return
	}
	C.gmd_set_mask(m.eng, (*C.float)(&mask[0]), C.uint32_t(len(mask)))
	m.maskSet = true
}

// IngestContextDevice appends committed target tap rows directly from the target
// engine's Metal tap buffer ([nTaps, capRows, hidden]) into the persistent FP16
// ring KV cache with zero CPU round-trips.
func (m *dflash2MetalEngine) IngestContextDevice(dTaps unsafe.Pointer, capRows, startRow, nRows int) error {
	if m == nil || m.eng == nil {
		return fmt.Errorf("dflash2 metal: engine closed")
	}
	if err := m.FlushPendingIngest(); err != nil {
		return err
	}
	if nRows <= 0 {
		return nil
	}
	if dTaps == nil || capRows <= 0 || startRow < 0 || startRow+nRows > capRows {
		return fmt.Errorf("dflash2 metal: invalid device tap range [%d..%d) cap=%d", startRow, startRow+nRows, capRows)
	}
	if nRows > m.ctxWindow {
		skip := nRows - m.ctxWindow
		m.ctxLen += skip
		startRow += skip
		nRows = m.ctxWindow
	}
	for off := 0; off < nRows; off += m.maxIngest {
		chunk := min(m.maxIngest, nRows-off)
		var cerr *C.char
		rc := C.gmd_ingest_context_device(
			m.eng, dTaps, C.uint32_t(capRows), C.uint32_t(startRow+off),
			C.uint32_t(m.ctxLen), C.uint32_t(chunk), &cerr,
		)
		if rc != 0 {
			return gmdTakeErr(cerr)
		}
		m.ctxLen += chunk
	}
	return nil
}

// StageContextDeviceAsync packs committed tap rows directly into the FP16 staging buffer
// on the shared Metal command queue without waiting for completion. Whenever maxIngest (256)
// rows accumulate, it asynchronously submits a single batched context ingest CB.
func (m *dflash2MetalEngine) StageContextDeviceAsync(dTaps unsafe.Pointer, capRows, startRow, nRows int) error {
	if m == nil || m.eng == nil {
		return fmt.Errorf("dflash2 metal: engine closed")
	}
	if nRows <= 0 {
		return nil
	}
	if dTaps == nil || capRows <= 0 || startRow < 0 || startRow+nRows > capRows {
		return fmt.Errorf("dflash2 metal: invalid device tap range [%d..%d) cap=%d", startRow, startRow+nRows, capRows)
	}
	if nRows > m.ctxWindow {
		skip := nRows - m.ctxWindow
		if err := m.FlushPendingIngest(); err != nil {
			return err
		}
		m.ctxLen += skip
		startRow += skip
		nRows = m.ctxWindow
	}
	for off := 0; off < nRows; {
		space := m.maxIngest - m.stageRows
		take := min(space, nRows-off)
		var cerr *C.char
		if C.gmd_stage_taps_f16_async(m.eng, dTaps, C.uint32_t(capRows), C.uint32_t(startRow+off), C.uint32_t(m.stageRows), C.uint32_t(take), &cerr) != 0 {
			return gmdTakeErr(cerr)
		}
		m.stageRows += take
		off += take
		if m.stageRows == m.maxIngest {
			if C.gmd_ingest_context_staged_async(m.eng, C.uint32_t(m.ctxLen), C.uint32_t(m.stageRows), &cerr) != 0 {
				m.stageRows = 0
				return gmdTakeErr(cerr)
			}
			m.ctxLen += m.stageRows
			m.stageRows = 0
		}
	}
	return nil
}

// IngestContextDeviceAsync commits context ingest directly from dTaps on the shared
// Metal command queue without blocking on waitUntilCompleted.
func (m *dflash2MetalEngine) IngestContextDeviceAsync(dTaps unsafe.Pointer, capRows, startRow, nRows int) error {
	if m == nil || m.eng == nil {
		return fmt.Errorf("dflash2 metal: engine closed")
	}
	if m.stageRows > 0 {
		var cerr *C.char
		if C.gmd_ingest_context_staged_async(m.eng, C.uint32_t(m.ctxLen), C.uint32_t(m.stageRows), &cerr) != 0 {
			m.stageRows = 0
			return gmdTakeErr(cerr)
		}
		m.ctxLen += m.stageRows
		m.stageRows = 0
	}
	if nRows <= 0 {
		return nil
	}
	if dTaps == nil || capRows <= 0 || startRow < 0 || startRow+nRows > capRows {
		return fmt.Errorf("dflash2 metal: invalid device tap range [%d..%d) cap=%d", startRow, startRow+nRows, capRows)
	}
	if nRows > m.ctxWindow {
		skip := nRows - m.ctxWindow
		m.ctxLen += skip
		startRow += skip
		nRows = m.ctxWindow
	}
	for off := 0; off < nRows; off += m.maxIngest {
		chunk := min(m.maxIngest, nRows-off)
		var cerr *C.char
		if C.gmd_ingest_context_device_async(m.eng, dTaps, C.uint32_t(capRows), C.uint32_t(startRow+off), C.uint32_t(m.ctxLen), C.uint32_t(chunk), &cerr) != 0 {
			return gmdTakeErr(cerr)
		}
		m.ctxLen += chunk
	}
	return nil
}

// DraftBatchWithDeviceTaps runs optional zero-copy context KV ingest from dTaps
// plus GPU block preparation from dAnchor [hidden] and cached dMask, all 5 layers,
// final norm, hiddenProj, and batched LM-head top-K in one MTLCommandBuffer.
func (m *dflash2MetalEngine) DraftBatchWithDeviceTaps(dAnchor unsafe.Pointer, mask []float32, dTaps unsafe.Pointer, capRows, startRow, nNewRows, prevTok, maxDraft int, outputMultiplier, softcap float32) ([]int, error) {
	if m == nil || m.eng == nil {
		return nil, fmt.Errorf("dflash2 metal: engine closed")
	}
	if err := m.FlushPendingIngest(); err != nil {
		return nil, err
	}
	if maxDraft <= 0 {
		return nil, nil
	}
	count := min(maxDraft, m.maxBlock-1)
	if count <= 0 || dAnchor == nil {
		return nil, fmt.Errorf("dflash2 metal: invalid device draft geometry")
	}
	if prevTok < 0 || prevTok >= m.vocab {
		return nil, fmt.Errorf("dflash2 metal: prevTok %d out of range", prevTok)
	}
	if !m.maskSet {
		if len(mask) != m.hidden {
			return nil, fmt.Errorf("dflash2 metal: mask len %d != %d", len(mask), m.hidden)
		}
		m.SetMask(mask)
	}
	if nNewRows > 0 {
		if dTaps == nil || capRows <= 0 || startRow < 0 || startRow+nNewRows > capRows {
			return nil, fmt.Errorf("dflash2 metal: invalid device tap range [%d..%d) cap=%d", startRow, startRow+nNewRows, capRows)
		}
		if nNewRows > m.maxIngest {
			prefix := nNewRows - m.maxIngest
			if err := m.IngestContextDevice(dTaps, capRows, startRow, prefix); err != nil {
				return nil, err
			}
			startRow += prefix
			nNewRows = m.maxIngest
		}
	} else {
		nNewRows = 0
		dTaps = nil
	}
	var cerr *C.char
	rc := C.gmd_run_draft_ctx_device(
		m.eng, dTaps, C.uint32_t(capRows), C.uint32_t(startRow),
		C.uint32_t(m.ctxLen), C.uint32_t(nNewRows), dAnchor, C.uint32_t(count),
		(*C.float)(&m.topVHost[0]), (*C.int32_t)(&m.topIHost[0]), (*C.float)(&m.zHost[0]), &cerr,
	)
	if rc != 0 {
		return nil, gmdTakeErr(cerr)
	}
	m.ctxLen += nNewRows
	return m.decodeDraft(prevTok, count, outputMultiplier, softcap), nil
}

func (m *dflash2MetalEngine) decodeDraft(prevTok, count int, outputMultiplier, softcap float32) []int {
	return m.decodeDraftAt(prevTok, 0, count, outputMultiplier, softcap)
}

func (m *dflash2MetalEngine) decodeDraftAt(prevTok, rowOff, count int, outputMultiplier, softcap float32) []int {
	mult := outputMultiplier
	if mult == 0 {
		mult = 1
	}
	draft := make([]int, 0, count)
	prev := prevTok
	for pos := 0; pos < count; pos++ {
		p := rowOff + pos
		bestID, bestScore := -1, float32(math.Inf(-1))
		var pred, z []float32
		if m.rank > 0 && len(m.predBook) == m.vocab*m.rank && len(m.succBook) == m.vocab*m.rank {
			pred = m.predBook[prev*m.rank : (prev+1)*m.rank]
			z = m.zHost[p*m.rank : (p+1)*m.rank]
		}
		for j := 0; j < m.topK; j++ {
			id := int(m.topIHost[p*m.topK+j])
			if id < 0 || id >= m.vocab {
				continue
			}
			s := m.topVHost[p*m.topK+j] * mult
			if softcap > 0 {
				s = softcap * float32(math.Tanh(float64(s/softcap)))
			}
			if pred != nil {
				succ := m.succBook[id*m.rank : (id+1)*m.rank]
				for r := 0; r < m.rank; r++ {
					s += z[r] * pred[r] * succ[r]
				}
			}
			if math.IsNaN(float64(s)) || math.IsInf(float64(s), 0) {
				return draft
			}
			if s > bestScore {
				bestID, bestScore = id, s
			}
		}
		if bestID < 0 {
			break
		}
		draft = append(draft, bestID)
		prev = bestID
	}
	return draft
}

func (m *dflash2MetalEngine) DraftBatch(anchor, mask []float32, taps [][]float32, prevTok, maxDraft int, outputMultiplier float32) ([]int, error) {
	m.ResetContext()
	return m.DraftBatchWithContext(anchor, mask, [][][]float32{taps}, prevTok, maxDraft, outputMultiplier, 0)
}

func (m *dflash2MetalEngine) DraftBatchWithContext(anchor, mask []float32, newTaps [][][]float32, prevTok, maxDraft int, outputMultiplier, softcap float32) ([]int, error) {
	if m == nil || m.eng == nil {
		return nil, fmt.Errorf("dflash2 metal: engine closed")
	}
	if err := m.FlushPendingIngest(); err != nil {
		return nil, err
	}
	if maxDraft <= 0 {
		return nil, nil
	}
	count := min(maxDraft, m.maxBlock-1)
	if count <= 0 || len(anchor) != m.hidden || len(mask) != m.hidden {
		return nil, fmt.Errorf("dflash2 metal: invalid draft geometry")
	}
	if prevTok < 0 || prevTok >= m.vocab {
		return nil, fmt.Errorf("dflash2 metal: prevTok %d out of range", prevTok)
	}
	if len(newTaps) > m.maxIngest {
		if err := m.IngestContext(newTaps[:len(newTaps)-m.maxIngest]); err != nil {
			return nil, err
		}
		newTaps = newTaps[len(newTaps)-m.maxIngest:]
	}
	nNew, err := m.packContextRows(newTaps)
	if err != nil {
		return nil, err
	}
	copy(m.blockHost[:m.hidden], anchor)
	for pos := 1; pos <= count; pos++ {
		copy(m.blockHost[pos*m.hidden:(pos+1)*m.hidden], mask)
	}
	var cerr *C.char
	var concatPtr *C.float
	if nNew > 0 {
		concatPtr = (*C.float)(&m.concatHost[0])
	}
	rc := C.gmd_run_draft_ctx(
		m.eng,
		concatPtr,
		C.uint32_t(m.ctxLen),
		C.uint32_t(nNew),
		(*C.float)(&m.blockHost[0]),
		C.uint32_t(count),
		(*C.float)(&m.topVHost[0]),
		(*C.int32_t)(&m.topIHost[0]),
		(*C.float)(&m.zHost[0]),
		&cerr,
	)
	if rc != 0 {
		return nil, gmdTakeErr(cerr)
	}
	m.ctxLen += nNew
	return m.decodeDraft(prevTok, count, outputMultiplier, softcap), nil
}

func (m *dflash2MetalEngine) EnableMultiSlot(maxSlots int) error {
	if m == nil || m.eng == nil {
		return fmt.Errorf("dflash2 metal: engine closed")
	}
	if os.Getenv("EOS_DFLASH2_NO_MULTISLOT") == "1" {
		return fmt.Errorf("dflash2 metal: multi-slot disabled by EOS_DFLASH2_NO_MULTISLOT=1")
	}
	if maxSlots < 1 {
		return fmt.Errorf("dflash2 metal: maxSlots %d < 1", maxSlots)
	}
	if m.maxSlots == maxSlots && len(m.slotCtxLen) == maxSlots {
		return nil
	}
	var cerr *C.char
	if C.gmd_enable_multislot(m.eng, C.uint32_t(maxSlots), &cerr) != 0 {
		return gmdTakeErr(cerr)
	}
	m.maxSlots = maxSlots
	m.slotCtxLen = make([]int, maxSlots)
	m.ctxLen = 0
	m.stageRows = 0
	const msB = 16
	if len(m.blockHost) < msB*m.hidden {
		m.blockHost = make([]float32, msB*m.hidden)
	}
	if len(m.topVHost) < msB*m.topK {
		m.topVHost = make([]float32, msB*m.topK)
	}
	if len(m.topIHost) < msB*m.topK {
		m.topIHost = make([]int32, msB*m.topK)
	}
	if len(m.zHost) < max(1, m.rank)*msB {
		m.zHost = make([]float32, max(1, m.rank)*msB)
	}
	return nil
}

func (m *dflash2MetalEngine) MaxSlots() int {
	if m == nil {
		return 0
	}
	if m.maxSlots <= 0 {
		return 1
	}
	return m.maxSlots
}

func (m *dflash2MetalEngine) ResetSlotContext(slot int) {
	if m == nil || slot < 0 || slot >= m.MaxSlots() {
		return
	}
	if slot == 0 {
		m.ResetContext()
		return
	}
	_ = m.WaitPendingIngest()
	if slot < len(m.slotCtxLen) {
		m.slotCtxLen[slot] = 0
	}
}

func (m *dflash2MetalEngine) TruncateSlotContext(slot, n int) {
	if m == nil || slot < 0 || slot >= m.MaxSlots() {
		return
	}
	if slot == 0 {
		m.TruncateContext(n)
		return
	}
	_ = m.WaitPendingIngest()
	if n < 0 {
		n = 0
	}
	if slot < len(m.slotCtxLen) && n < m.slotCtxLen[slot] {
		m.slotCtxLen[slot] = n
	}
}

func (m *dflash2MetalEngine) SlotContextLen(slot int) int {
	if m == nil || slot < 0 || slot >= m.MaxSlots() {
		return 0
	}
	if slot == 0 {
		return m.ctxLen
	}
	if slot < len(m.slotCtxLen) {
		return m.slotCtxLen[slot]
	}
	return 0
}

func (m *dflash2MetalEngine) CopySlotContext(dstSlot, srcSlot, prefixLen int) error {
	if m == nil || m.eng == nil {
		return fmt.Errorf("dflash2 metal: engine closed")
	}
	if m.maxSlots < 1 || len(m.slotCtxLen) == 0 {
		return fmt.Errorf("dflash2 metal: multi-slot not enabled")
	}
	if srcSlot < 0 || srcSlot >= m.maxSlots || dstSlot < 0 || dstSlot >= m.maxSlots {
		return fmt.Errorf("dflash2 metal: slot out of range (dst=%d src=%d max=%d)", dstSlot, srcSlot, m.maxSlots)
	}
	srcLen := m.SlotContextLen(srcSlot)
	if prefixLen < 0 || prefixLen > srcLen {
		return fmt.Errorf("dflash2 metal: invalid prefixLen %d (srcLen=%d)", prefixLen, srcLen)
	}
	if dstSlot == srcSlot {
		m.TruncateSlotContext(dstSlot, prefixLen)
		return nil
	}
	if prefixLen == 0 {
		m.slotCtxLen[dstSlot] = 0
		if dstSlot == 0 {
			m.ctxLen = 0
			m.stageRows = 0
		}
		return nil
	}
	active := min(prefixLen, m.ctxWindow)
	startPos := prefixLen - active
	if srcLen > m.ctxWindow && prefixLen < srcLen && startPos < srcLen-m.ctxWindow {
		return fmt.Errorf("dflash2 metal: prefixLen %d already evicted from ring (srcLen=%d window=%d)", prefixLen, srcLen, m.ctxWindow)
	}
	startIdx := startPos % m.ctxWindow
	first := min(active, m.ctxWindow-startIdx)
	second := active - first
	var cerr *C.char
	if C.gmd_copy_slot_context(m.eng, C.uint32_t(dstSlot), C.uint32_t(srcSlot), C.uint32_t(startIdx), C.uint32_t(first), C.uint32_t(second), &cerr) != 0 {
		return gmdTakeErr(cerr)
	}
	m.slotCtxLen[dstSlot] = prefixLen
	if dstSlot == 0 {
		m.ctxLen = prefixLen
		m.stageRows = 0
	}
	return nil
}

func (m *dflash2MetalEngine) IngestSlotContext(slot int, tapsByRow [][][]float32) error {
	if m == nil || m.eng == nil {
		return fmt.Errorf("dflash2 metal: engine closed")
	}
	if slot == 0 {
		if err := m.IngestContext(tapsByRow); err != nil {
			return err
		}
		if len(m.slotCtxLen) > 0 {
			m.slotCtxLen[0] = m.ctxLen
		}
		return nil
	}
	if m.maxSlots < 1 || slot < 0 || slot >= m.maxSlots {
		return fmt.Errorf("dflash2 metal: slot %d out of range [0,%d)", slot, m.MaxSlots())
	}
	if len(tapsByRow) == 0 {
		return nil
	}
	for off := 0; off < len(tapsByRow); off += m.maxIngest {
		end := min(off+m.maxIngest, len(tapsByRow))
		nNew, err := m.packContextRows(tapsByRow[off:end])
		if err != nil {
			return err
		}
		var cerr *C.char
		rc := C.gmd_ingest_context_slot_impl(m.eng, C.uint32_t(slot), (*C.float)(&m.concatHost[0]), nil, 0, 0, C.uint32_t(m.slotCtxLen[slot]), C.uint32_t(nNew), &cerr)
		if rc != 0 {
			return gmdTakeErr(cerr)
		}
		m.slotCtxLen[slot] += nNew
	}
	return nil
}

func (m *dflash2MetalEngine) IngestSlotContextDevice(slot int, dTaps unsafe.Pointer, capRows, startRow, nRows int) error {
	if m == nil || m.eng == nil {
		return fmt.Errorf("dflash2 metal: engine closed")
	}
	if slot == 0 {
		if err := m.IngestContextDevice(dTaps, capRows, startRow, nRows); err != nil {
			return err
		}
		if len(m.slotCtxLen) > 0 {
			m.slotCtxLen[0] = m.ctxLen
		}
		return nil
	}
	if m.maxSlots < 1 || slot < 0 || slot >= m.maxSlots {
		return fmt.Errorf("dflash2 metal: slot %d out of range [0,%d)", slot, m.MaxSlots())
	}
	if nRows <= 0 {
		return nil
	}
	if dTaps == nil || capRows <= 0 || startRow < 0 || startRow+nRows > capRows {
		return fmt.Errorf("dflash2 metal: invalid device tap range [%d..%d) cap=%d", startRow, startRow+nRows, capRows)
	}
	if nRows > m.ctxWindow {
		skip := nRows - m.ctxWindow
		m.slotCtxLen[slot] += skip
		startRow += skip
		nRows = m.ctxWindow
	}
	for off := 0; off < nRows; off += m.maxIngest {
		chunk := min(m.maxIngest, nRows-off)
		var cerr *C.char
		rc := C.gmd_ingest_context_slot_impl(
			m.eng, C.uint32_t(slot), nil, dTaps,
			C.uint32_t(capRows), C.uint32_t(startRow+off),
			C.uint32_t(m.slotCtxLen[slot]), C.uint32_t(chunk), &cerr,
		)
		if rc != 0 {
			return gmdTakeErr(cerr)
		}
		m.slotCtxLen[slot] += chunk
	}
	return nil
}

// IngestSlotsContextMeta appends heterogeneous (slot, ctxPos) rows using the
// dflash_metal_k_norm_rope_cache_f16_slots kernel.
func (m *dflash2MetalEngine) IngestSlotsContextMeta(slots, ctxPos []int, tapsByRow [][][]float32) error {
	if m == nil || m.eng == nil {
		return fmt.Errorf("dflash2 metal: engine closed")
	}
	if m.maxSlots < 1 || len(m.slotCtxLen) == 0 {
		return fmt.Errorf("dflash2 metal: multi-slot not enabled")
	}
	n := len(tapsByRow)
	if n == 0 {
		return nil
	}
	if len(slots) != n || len(ctxPos) != n {
		return fmt.Errorf("dflash2 metal: meta length mismatch slots=%d ctxPos=%d rows=%d", len(slots), len(ctxPos), n)
	}
	for off := 0; off < n; off += m.maxIngest {
		end := min(off+m.maxIngest, n)
		chunk := end - off
		if _, err := m.packContextRows(tapsByRow[off:end]); err != nil {
			return err
		}
		meta := make([]uint32, chunk*2)
		for i := 0; i < chunk; i++ {
			s := slots[off+i]
			p := ctxPos[off+i]
			if s < 0 || s >= m.maxSlots || p < 0 {
				return fmt.Errorf("dflash2 metal: invalid meta (slot=%d pos=%d)", s, p)
			}
			meta[2*i] = uint32(s)
			meta[2*i+1] = uint32(p)
		}
		var cerr *C.char
		rc := C.gmd_ingest_context_slots_meta(m.eng, (*C.float)(&m.concatHost[0]), (*C.uint32_t)(&meta[0]), C.uint32_t(chunk), &cerr)
		if rc != 0 {
			return gmdTakeErr(cerr)
		}
		for i := 0; i < chunk; i++ {
			s := slots[off+i]
			p := ctxPos[off+i]
			if p+1 > m.slotCtxLen[s] {
				m.slotCtxLen[s] = p + 1
				if s == 0 {
					m.ctxLen = p + 1
				}
			}
		}
	}
	return nil
}

func (m *dflash2MetalEngine) draftBatchMultiSlotInner(slots []int, dAnchors unsafe.Pointer, hostAnchors []float32, prevToks []int, count int, outputMultiplier, softcap float32) ([][]int, error) {
	if m == nil || m.eng == nil {
		return nil, fmt.Errorf("dflash2 metal: engine closed")
	}
	if os.Getenv("EOS_DFLASH2_NO_MULTISLOT") == "1" {
		return nil, fmt.Errorf("dflash2 metal: multi-slot disabled by EOS_DFLASH2_NO_MULTISLOT=1")
	}
	if m.maxSlots < 1 || len(m.slotCtxLen) == 0 {
		return nil, fmt.Errorf("dflash2 metal: multi-slot not enabled")
	}
	if err := m.FlushPendingIngest(); err != nil {
		return nil, err
	}
	numSlots := len(slots)
	if numSlots == 0 {
		return nil, nil
	}
	if len(prevToks) != numSlots {
		return nil, fmt.Errorf("dflash2 metal: prevToks len %d != slots len %d", len(prevToks), numSlots)
	}
	if count <= 0 || count > m.maxBlock-1 {
		return nil, fmt.Errorf("dflash2 metal: count %d out of range [1,%d]", count, m.maxBlock-1)
	}
	blk := count + 1
	if numSlots*blk > 16 {
		return nil, fmt.Errorf("dflash2 metal: total batch %d (%d*%d) exceeds max 16", numSlots*blk, numSlots, blk)
	}
	if !m.maskSet {
		return nil, fmt.Errorf("dflash2 metal: mask not set (call SetMask first)")
	}
	draftMeta := make([]uint32, numSlots*2)
	for s, slot := range slots {
		if slot < 0 || slot >= m.maxSlots {
			return nil, fmt.Errorf("dflash2 metal: slot %d out of range [0,%d)", slot, m.maxSlots)
		}
		if prevToks[s] < 0 || prevToks[s] >= m.vocab {
			return nil, fmt.Errorf("dflash2 metal: prevTok %d out of range [0,%d)", prevToks[s], m.vocab)
		}
		draftMeta[2*s] = uint32(slot)
		draftMeta[2*s+1] = uint32(m.SlotContextLen(slot))
	}
	var hostPtr *C.float
	if hostAnchors != nil {
		hostPtr = (*C.float)(&hostAnchors[0])
	} else if dAnchors == nil {
		return nil, fmt.Errorf("dflash2 metal: nil dAnchors")
	}
	var cerr *C.char
	rc := C.gmd_run_draft_multislot(
		m.eng, dAnchors, hostPtr, (*C.uint32_t)(&draftMeta[0]),
		C.uint32_t(numSlots), C.uint32_t(count),
		(*C.float)(&m.topVHost[0]), (*C.int32_t)(&m.topIHost[0]), (*C.float)(&m.zHost[0]), &cerr,
	)
	if rc != 0 {
		return nil, gmdTakeErr(cerr)
	}
	out := make([][]int, numSlots)
	for s := 0; s < numSlots; s++ {
		out[s] = m.decodeDraftAt(prevToks[s], s*count, count, outputMultiplier, softcap)
	}
	return out, nil
}

// DraftBatchMultiSlot runs S blocks of (count+1) rows (S*(count+1) <= 16) in one
// Metal command buffer. dAnchors is a contiguous [len(slots), hidden] float32 MTLBuffer.
func (m *dflash2MetalEngine) DraftBatchMultiSlot(slots []int, dAnchors unsafe.Pointer, prevToks []int, count int, outputMultiplier, softcap float32) ([][]int, error) {
	return m.draftBatchMultiSlotInner(slots, dAnchors, nil, prevToks, count, outputMultiplier, softcap)
}

// DraftBatchMultiSlotHost runs multi-slot drafting from host anchor slices ([len(slots)][hidden]).
func (m *dflash2MetalEngine) DraftBatchMultiSlotHost(slots []int, anchors [][]float32, prevToks []int, count int, outputMultiplier, softcap float32) ([][]int, error) {
	if m == nil || m.eng == nil {
		return nil, fmt.Errorf("dflash2 metal: engine closed")
	}
	if len(anchors) != len(slots) {
		return nil, fmt.Errorf("dflash2 metal: anchors len %d != slots len %d", len(anchors), len(slots))
	}
	flat := make([]float32, len(slots)*m.hidden)
	for s, a := range anchors {
		if len(a) != m.hidden {
			return nil, fmt.Errorf("dflash2 metal: anchor[%d] len %d != %d", s, len(a), m.hidden)
		}
		copy(flat[s*m.hidden:(s+1)*m.hidden], a)
	}
	return m.draftBatchMultiSlotInner(slots, nil, flat, prevToks, count, outputMultiplier, softcap)
}

func (m *dflash2MetalEngine) MetalBytes() uint64 {
	if m == nil || m.eng == nil {
		return 0
	}
	return uint64(m.eng.metalBytes)
}

func (m *dflash2MetalEngine) benchBreakdown(totalCtx, count, warmup, iters int) [10]float64 {
	var out [10]C.double
	C.gmd_bench_breakdown(m.eng, C.uint32_t(totalCtx), C.uint32_t(count), C.int(warmup), C.int(iters), &out[0])
	var res [10]float64
	for i := range res {
		res[i] = float64(out[i])
	}
	return res
}

func (m *dflash2MetalEngine) Close() {
	if m != nil && m.eng != nil {
		C.gmd_free(m.eng)
		m.eng = nil
	}
}

func gmdTestDefaultDevice() unsafe.Pointer { return C.gmd_test_default_device() }
func gmdTestNewQueue(dev unsafe.Pointer) unsafe.Pointer { return C.gmd_test_new_queue(dev) }
func gmdTestAllocShared(dev unsafe.Pointer, src []byte) unsafe.Pointer {
	if len(src) == 0 {
		return nil
	}
	return C.gmd_test_alloc_shared(dev, C.size_t(len(src)), unsafe.Pointer(&src[0]))
}
func gmdTestRelease(p unsafe.Pointer) { C.gmd_release(p) }
