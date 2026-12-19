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
    int hasAttnConv, hasMlpConv;
} gmd_layer;

typedef struct {
    void* dev;
    void* queue;
    int ownsQueue;
    void *pBF16, *pNVFP4, *pRMSNorm, *pConv, *pResAdd, *pSwiGLU, *pCopy, *pGQA, *pTopK1, *pTopK2;
    void *lmCodes, *lmScales;
    float lmScale2;
    uint32_t vocab;

    uint32_t hidden, inter, qDim, kvDim, nQ, nKV, headDim, nTaps, convK, convG, convOutDim, rank, topK, maxBlock, lmBlocks, nLayers;
    float eps, theta;
    int hasHiddenNorm, hasNormW;

    gmd_nvfp4 fc;
    void *hiddenNorm, *normW;
    gmd_bf16 hiddenProj;
    gmd_layer* layers;

    void *dConcat, *dContext, *dBlockX, *dNormY, *dDelta, *dConvOut, *dKVIn;
    void *dQ, *dK, *dV, *dAttn, *dO, *dGate, *dUp, *dDown, *dZ;
    void *dTopS1V, *dTopS1I, *dTopV, *dTopI;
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
    uint32_t nLayers, float eps, float theta, char** errOut)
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
        e->lmBlocks = vocab > 256u ? 160u : (vocab + 3u) / 4u;
        if (e->lmBlocks == 0u) e->lmBlocks = 1u;
        e->nLayers = nLayers;
        e->eps = eps;
        e->theta = theta;
        e->layers = (gmd_layer*)calloc(nLayers, sizeof(gmd_layer));

        const char* names[10] = {
            "dflash_metal_bf16_gemm_f32", "dflash_metal_nvfp4_gemm_f32", "dflash_metal_rmsnorm_f32",
            "dflash_metal_dynamic_conv_f32", "dflash_metal_res_add_f32", "dflash_metal_swiglu_f32",
            "dflash_metal_copy_f32", "dflash_metal_noncausal_gqa_f32", "dflash_metal_lmhead_topk_s1",
            "dflash_metal_lmhead_topk_s2"
        };
        void** pipes[10] = {
            &e->pBF16, &e->pNVFP4, &e->pRMSNorm, &e->pConv, &e->pResAdd,
            &e->pSwiGLU, &e->pCopy, &e->pGQA, &e->pTopK1, &e->pTopK2
        };
        for (int i = 0; i < 10; i++) {
            *pipes[i] = gmd_make_pipe(dev, lib, names[i], errOut);
            if (!*pipes[i]) return NULL;
        }

        uint32_t B = maxBlock;
        e->dConcat  = gmd_alloc_buf(dev, (size_t)nTaps * hidden * 4, NULL, &e->metalBytes);
        e->dContext = gmd_alloc_buf(dev, (size_t)hidden * 4, NULL, &e->metalBytes);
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
        return e;
    }
}

static void gmd_free(gmd_engine* e) {
    if (!e) return;
    @autoreleasepool {
        gmd_release(e->fc.codes); gmd_release(e->fc.scales);
        gmd_release(e->hiddenNorm); gmd_release(e->normW);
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
            }
            free(e->layers);
        }
        void* bufs[20] = {
            e->dConcat, e->dContext, e->dBlockX, e->dNormY, e->dDelta, e->dConvOut, e->dKVIn,
            e->dQ, e->dK, e->dV, e->dAttn, e->dO, e->dGate, e->dUp, e->dDown, e->dZ,
            e->dTopS1V, e->dTopS1I, e->dTopV, e->dTopI
        };
        for (int i = 0; i < 20; i++) gmd_release(bufs[i]);
        void* pipes[10] = {
            e->pBF16, e->pNVFP4, e->pRMSNorm, e->pConv, e->pResAdd,
            e->pSwiGLU, e->pCopy, e->pGQA, e->pTopK1, e->pTopK2
        };
        for (int i = 0; i < 10; i++) gmd_release(pipes[i]);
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

static void gmd_enc_nvfp4(id<MTLComputeCommandEncoder> enc, gmd_engine* e, gmd_nvfp4 w, void* x, size_t xOff, void* y, size_t yOff, uint32_t batch) {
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

// Encodes all 5 DFlash-2 layers + final norm + hiddenProj + batched LM-head top-K
// into ONE MTLCommandBuffer (single commit + waitUntilCompleted per draft round).
static int gmd_run_draft(gmd_engine* e, const float* concat, const float* blockIn, uint32_t count,
    float* topVOut, int32_t* topIOut, float* zOut, char** errOut)
{
    @autoreleasepool {
        uint32_t B = count + 1u;
        uint32_t h = e->hidden;
        memcpy([(__bridge id<MTLBuffer>)e->dConcat contents], concat, (size_t)e->nTaps * h * 4);
        memcpy([(__bridge id<MTLBuffer>)e->dBlockX contents], blockIn, (size_t)B * h * 4);

        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)e->queue;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!cb || !enc) {
            if (errOut) *errOut = strdup("failed to create Metal command buffer");
            return 1;
        }

        gmd_enc_nvfp4(enc, e, e->fc, e->dConcat, 0, e->dContext, 0, 1u);
        if (e->hasHiddenNorm) gmd_enc_rmsnorm(enc, e, e->dContext, 0, e->hiddenNorm, e->dContext, 1u);

        for (uint32_t li = 0; li < e->nLayers; li++) {
            gmd_layer* l = &e->layers[li];
            gmd_enc_rmsnorm(enc, e, e->dBlockX, 0, l->inputNorm, e->dNormY, B);
            void* attnIn = e->dNormY;
            if (l->hasAttnConv) {
                gmd_enc_bf16(enc, e, l->attnConvProj, e->dNormY, 0, e->dDelta, 0, B);
                gmd_enc_conv(enc, e, e->dNormY, l->attnConvBase, e->dDelta, e->dConvOut, B, 0u);
                attnIn = e->dConvOut;
            }
            gmd_enc_copy(enc, e, e->dKVIn, 0, e->dContext, 0, h);
            gmd_enc_copy(enc, e, e->dKVIn, (size_t)h * 4, attnIn, 0, B * h);
            gmd_enc_nvfp4(enc, e, l->q, attnIn, 0, e->dQ, 0, B);
            gmd_enc_nvfp4(enc, e, l->k, e->dKVIn, 0, e->dK, 0, B + 1u);
            gmd_enc_nvfp4(enc, e, l->v, e->dKVIn, 0, e->dV, 0, B + 1u);

            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGQA];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dQ offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dK offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dV offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->qNorm offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->kNorm offset:0 atIndex:4];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dAttn offset:0 atIndex:5];
            [enc setBytes:&e->nQ length:4 atIndex:6];
            [enc setBytes:&e->nKV length:4 atIndex:7];
            [enc setBytes:&e->headDim length:4 atIndex:8];
            [enc setBytes:&e->eps length:4 atIndex:9];
            [enc setBytes:&e->theta length:4 atIndex:10];
            [enc setBytes:&B length:4 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(e->nQ, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            gmd_enc_nvfp4(enc, e, l->o, e->dAttn, 0, e->dO, 0, B);
            void* attnOut = e->dO;
            if (l->hasAttnConv) {
                gmd_enc_conv(enc, e, e->dO, l->attnConvBase, e->dDelta, e->dConvOut, B, 1u);
                attnOut = e->dConvOut;
            }
            gmd_enc_res(enc, e, e->dBlockX, attnOut, B * h);

            gmd_enc_rmsnorm(enc, e, e->dBlockX, 0, l->postNorm, e->dNormY, B);
            void* mlpIn = e->dNormY;
            if (l->hasMlpConv) {
                gmd_enc_bf16(enc, e, l->mlpConvProj, e->dNormY, 0, e->dDelta, 0, B);
                gmd_enc_conv(enc, e, e->dNormY, l->mlpConvBase, e->dDelta, e->dConvOut, B, 0u);
                mlpIn = e->dConvOut;
            }
            gmd_enc_nvfp4(enc, e, l->gate, mlpIn, 0, e->dGate, 0, B);
            gmd_enc_nvfp4(enc, e, l->up, mlpIn, 0, e->dUp, 0, B);
            gmd_enc_swiglu(enc, e, e->dGate, e->dUp, B * e->inter);
            gmd_enc_nvfp4(enc, e, l->down, e->dGate, 0, e->dDown, 0, B);
            void* mlpOut = e->dDown;
            if (l->hasMlpConv) {
                gmd_enc_conv(enc, e, e->dDown, l->mlpConvBase, e->dDelta, e->dConvOut, B, 1u);
                mlpOut = e->dConvOut;
            }
            gmd_enc_res(enc, e, e->dBlockX, mlpOut, B * h);
        }

        if (e->hasNormW) {
            gmd_enc_rmsnorm(enc, e, e->dBlockX, (size_t)h * 4, e->normW, e->dNormY, count);
        } else {
            gmd_enc_copy(enc, e, e->dNormY, 0, e->dBlockX, (size_t)h * 4, count * h);
        }
        if (e->rank > 0u) {
            gmd_enc_bf16(enc, e, e->hiddenProj, e->dNormY, 0, e->dZ, 0, count);
        }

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
        [enc setBytes:&e->lmBlocks length:4 atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(e->lmBlocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pTopK2];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopS1V offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopS1I offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopV offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dTopI offset:0 atIndex:3];
        [enc setBytes:&e->lmBlocks length:4 atIndex:4];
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
*/
import "C"

import (
	"fmt"
	"math"
	"unsafe"

	"m31labs.dev/eos/runtime/backends/metal"
)

type dflash2MetalEngine struct {
	eng       *C.gmd_engine
	targetIDs []int
	hidden    int
	vocab     int
	rank      int
	topK      int
	maxBlock  int
	predBook  []float32
	succBook  []float32

	concatHost []float32
	blockHost  []float32
	topVHost   []float32
	topIHost   []int32
	zHost      []float32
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
		C.uint32_t(len(drafter.layers)), C.float(eps), C.float(theta), &cerr,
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
		predBook:   drafter.predBook,
		succBook:   drafter.succBook,
		concatHost: make([]float32, len(drafter.targetIDs)*c.HiddenSize),
		blockHost:  make([]float32, maxBlock*c.HiddenSize),
		topVHost:   make([]float32, maxBlock*topK),
		topIHost:   make([]int32, maxBlock*topK),
		zHost:      make([]float32, max(1, c.DFlashConfig.SelectorRank)*maxBlock),
	}, nil
}

func (m *dflash2MetalEngine) DraftBatch(anchor, mask []float32, taps [][]float32, prevTok, maxDraft int, outputMultiplier float32) ([]int, error) {
	if m == nil || m.eng == nil {
		return nil, fmt.Errorf("dflash2 metal: engine closed")
	}
	if maxDraft <= 0 {
		return nil, nil
	}
	count := min(maxDraft, m.maxBlock-1)
	if count <= 0 || len(anchor) != m.hidden || len(mask) != m.hidden || len(taps) != len(m.targetIDs) {
		return nil, fmt.Errorf("dflash2 metal: invalid draft geometry")
	}
	if prevTok < 0 || prevTok >= m.vocab {
		return nil, fmt.Errorf("dflash2 metal: prevTok %d out of range", prevTok)
	}
	for i, tap := range taps {
		copy(m.concatHost[i*m.hidden:(i+1)*m.hidden], tap)
	}
	copy(m.blockHost[:m.hidden], anchor)
	for pos := 1; pos <= count; pos++ {
		copy(m.blockHost[pos*m.hidden:(pos+1)*m.hidden], mask)
	}
	var cerr *C.char
	rc := C.gmd_run_draft(
		m.eng,
		(*C.float)(&m.concatHost[0]),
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
	mult := outputMultiplier
	if mult == 0 {
		mult = 1
	}
	draft := make([]int, 0, count)
	prev := prevTok
	for pos := 0; pos < count; pos++ {
		bestID, bestScore := -1, float32(math.Inf(-1))
		var pred, z []float32
		if m.rank > 0 && len(m.predBook) == m.vocab*m.rank && len(m.succBook) == m.vocab*m.rank {
			pred = m.predBook[prev*m.rank : (prev+1)*m.rank]
			z = m.zHost[pos*m.rank : (pos+1)*m.rank]
		}
		for j := 0; j < m.topK; j++ {
			id := int(m.topIHost[pos*m.topK+j])
			if id < 0 || id >= m.vocab {
				continue
			}
			s := m.topVHost[pos*m.topK+j] * mult
			if pred != nil {
				succ := m.succBook[id*m.rank : (id+1)*m.rank]
				for r := 0; r < m.rank; r++ {
					s += z[r] * pred[r] * succ[r]
				}
			}
			if math.IsNaN(float64(s)) || math.IsInf(float64(s), 0) {
				return draft, nil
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
	return draft, nil
}

func (m *dflash2MetalEngine) MetalBytes() uint64 {
	if m == nil || m.eng == nil {
		return 0
	}
	return uint64(m.eng.metalBytes)
}

func (m *dflash2MetalEngine) Close() {
	if m != nil && m.eng != nil {
		C.gmd_free(m.eng)
		m.eng = nil
	}
}
