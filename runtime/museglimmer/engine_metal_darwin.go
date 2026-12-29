//go:build darwin && cgo

package museglimmer

/*
#cgo CFLAGS: -x objective-c -fobjc-arc
#cgo LDFLAGS: -framework Foundation -framework Metal
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdlib.h>
#include <string.h>

enum { gmMaxPrefill = 128, gmMaxVerify = 16, gmMaxTaps = 5 };

typedef struct {
    int available;
    char name[256];
    uint64_t unifiedBytes;
    uint64_t maxBufBytes;
    int hasUnified;
} EosGlimmerMetalInfo;

typedef struct {
    void *codes;
    void *scales;
    float scale2;
} EosGlimmerMetalMat;

typedef struct {
    void *inNorm;
    void *postAttnNorm;
    void *preFFNNorm;
    void *postFFNNorm;
    EosGlimmerMetalMat q, k, v, gate, o;
    EosGlimmerMetalMat mlpGate, mlpUp, mlpDown;
    void *kCache;
    void *vCache;
    void *kCodes, *kScales, *vCodes, *vScales;
    int isSliding, isQ4KV, slots;
    int tapIndex; // One-based index in the assistant's target layer list.
    float ropeTheta;
} EosGlimmerMetalLayer;

typedef struct {
    void *device;
    void *queue;
    void *library;

    // Compute pipelines from runtime/backends/metal/muse_glimmer.metal.
    void *pEmbedDequant;
    void *pEmbedNormPrenorm;
    void *pPostAddPrenorm;
    void *pGEMV;
    void *pQKVGateGEMV;
    void *pGateUpSwiGLUGEMV;
    void *pLMHeadS1;
    void *pLMHeadS2;
    void *pQKNormRoPEDev;
    void *pGQASplitDev;
    void *pGQAMergeGateDev;
    void *pEmbedDequantBatch;
    void *pRMSNormBatch;
    void *pPostAddBatch;
    void *pKudaNormPair;
    void *pKudaFlashSlots, *pKudaFlashQ4Slots;
    int kudaDecode;
    void *pGEMMB8;
    void *pQKVGateB8;
    void *pGateUpSwiGLUB8;
    void *pQKNormRoPEBatchDev;
    void *pGQAPrefillBatchDev;
    void *pArgmaxBatchS1;
    void *pArgmaxBatchS2;

    // Metal 4 tuned LUT256 + half4 (B=1) and hardware simdgroup_half8x8 MMA (B<=8) pipelines.
    void *pF32ToF16;
    void *pGEMVH;
    void *pQKVGateGEMVH;
    void *pGateUpSwiGLUGEMVH;
    void *pLMHeadS1H;
    void *pGEMMB8MMA;
    void *pQKVGateB8MMA;
    void *pGateUpSwiGLUB8MMA;
    void *pLMHeadArgmaxB8MMA;
    // Register-tiled zero-sW zero-barrier B<=8 GEMV pipelines.
    void *pGEMMB4GEMVH, *pQKVGateB4GEMVH, *pGateUpSwiGLUB4GEMVH, *pLMHeadArgmaxB4GEMVH;
    void *pGEMMB8GEMVH, *pQKVGateB8GEMVH, *pGateUpSwiGLUB8GEMVH, *pLMHeadArgmaxB8GEMVH;
    int b8Mode; // EOS_GLIMMER_METAL_B8_MODE: 0=auto, 1=gemv, 2=mma
    void *pGEMMB64MMA, *pQKVGateB64MMA, *pGateUpSwiGLUB64MMA;
    void *pGateUpSwiGLUB128SLUT;
    void *pGEMMB64K64MMA, *pQKVGateB64K64MMA;
    void *pGEMMB64_64x64K64MMA, *pQKVGateB64_64x64K64MMA, *pGateUpSwiGLUB128K64MMA;
    void *pQKNormRoPEQ4, *pGQASplitQ4Dev, *pQKNormRoPEQ4BatchDev, *pGQAPrefillQ4BatchDev;
    void *pGQAPrefillFA2BatchDev, *pGQAPrefillFA2Q4BatchDev;
    void *pQKNormRoPESlots, *pGQADecodeGateSlots, *pQKNormRoPEQ4Slots, *pGQADecodeGateQ4Slots;
    void *pGQADecodeSplitSlots, *pGQADecodeSplitQ4Slots, *pGQADecodeMergeGateSlots;
    void *pQKNormRoPEPaged, *pGQADecodeGatePaged, *pGQADecodeSplitPaged;
    void *pQKNormRoPEQ4Paged, *pGQADecodeGateQ4Paged, *pGQADecodeSplitQ4Paged;
    void *dSlotMeta;
    void *dBlockTable;
    void *dLogitRows;
    int maxBatchSlots, slotCapSlide, slotCapFull;
    int maxBlocksPerSlot, usePagedKV, fullSlotBaseRow;
    int prefillMode; // EOS_GLIMMER_METAL_PREFILL_MODE: 0=auto, 1=legacy_64x32, 2=new_64x64, 3=k64_u4
    int explicitBarriers; // EOS_GLIMMER_METAL_BARRIERS kill-switch (default 1)
    int slotSplits; // Split-K partitions for multi-slot decode >= slotSplitMinLen (default 32)
    int slotSplitMinLen; // Min maxActiveLen to engage split-K multi-slot decode (512)
    void *pCopyF32;
    void *pGatherRowsF32;
    void *dLut256;
    void *dXH;
    void *dActH;
    int gemvWarps;
    int useTuned;
    int useFA2;

    int numLayers;
    int hidden, inter, qDim, kvDim, nQ, nKV, headDim, vocab;
    int slidingWindow, slidingRingSlots, maxFullSlots, maxRoPEPos, fullKVBits;
    float preEps, postEps, qkScale, attnScale, outMult, softcap;

    EosGlimmerMetalMat embed;
    EosGlimmerMetalMat lmHead;
    void *finalNorm;
    void *ropeTable;
    EosGlimmerMetalLayer *layers;

    // Decode scratch (MTLResourceStorageModeShared - zero copy on Apple Silicon!).
    void *dX, *dNorm, *dOutH, *dOutQ, *dOutK, *dOutV, *dOutGate, *dAttn, *dAct;
    void *dState; // [pos, seqLen, tokenID]
    void *dSplitM, *dSplitL, *dSplitO;
    void *dArgmaxVals, *dArgmaxIdx;
    void *dBestID, *dBestVal, *dLMOut;

    // Up to gmMaxPrefill input rows and gmMaxVerify vocabulary rows.
    void *dTaps; // [target layer, verification row, hidden]
    int captureTaps;
    int skipEmbed;
    void *dBX, *dBNorm, *dBOutH, *dBOutQ, *dBOutK, *dBOutV, *dBOutGate, *dBAttn, *dBAct;
    void *dBLMOut, *dTokenIDs, *dVerifyState; // [basePos, validB]
    void *dArgmaxBS1Vals, *dArgmaxBS1Idx, *dBestIDs;
    void *dNullW; // dummy buffer for weightless RMSNorm

    uint64_t usedBytes;
} EosGlimmerMetalEngine;

static char* gm_dup_err(const char* prefix, NSError* err) {
    const char* msg = err ? err.localizedDescription.UTF8String : "unknown";
    size_t n = strlen(prefix) + strlen(msg) + 3;
    char* out = (char*)malloc(n);
    if (out) snprintf(out, n, "%s: %s", prefix, msg);
    return out;
}

static char* gm_dup_msg(const char* msg) {
    return msg ? strdup(msg) : strdup("unknown error");
}

static void gm_release(void *p) {
    if (p) (void)CFBridgingRelease(p);
}

static int gm_query_info(EosGlimmerMetalInfo *out) {
    @autoreleasepool {
        memset(out, 0, sizeof(*out));
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 1;
        out->available = 1;
        const char *name = dev.name ? dev.name.UTF8String : "Apple GPU";
        strncpy(out->name, name, sizeof(out->name) - 1);
        out->unifiedBytes = (uint64_t)dev.recommendedMaxWorkingSetSize;
        out->maxBufBytes = (uint64_t)dev.maxBufferLength;
        out->hasUnified = dev.hasUnifiedMemory ? 1 : 0;
        return 0;
    }
}

static void* gm_alloc_shared(EosGlimmerMetalEngine *e, size_t bytes, const void *src, char **err) {
    @autoreleasepool {
        if (err && *err) return NULL;
        if (bytes == 0) bytes = 16;
        id<MTLDevice> dev = (__bridge id<MTLDevice>)e->device;
        id<MTLBuffer> buf = src
            ? [dev newBufferWithBytes:src length:bytes options:MTLResourceStorageModeShared]
            : [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!buf) {
            if (err) *err = gm_dup_msg("Metal shared buffer allocation failed");
            return NULL;
        }
        e->usedBytes += (uint64_t)bytes;
        return (__bridge_retained void*)buf;
    }
}

static void* gm_make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char *name, char **err) {
    NSError *nsErr = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) {
        *err = gm_dup_msg(name);
        return NULL;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&nsErr];
    if (!pso) {
        *err = gm_dup_err(name, nsErr);
        return NULL;
    }
    return (__bridge_retained void*)pso;
}

static void gm_free_mat(EosGlimmerMetalMat *m) {
    gm_release(m->codes); m->codes = NULL;
    gm_release(m->scales); m->scales = NULL;
}

static void gm_destroy(EosGlimmerMetalEngine *e) {
    if (!e) return;
    @autoreleasepool {
        if (e->layers) {
            for (int i = 0; i < e->numLayers; ++i) {
                EosGlimmerMetalLayer *l = &e->layers[i];
                gm_release(l->inNorm);
                gm_release(l->postAttnNorm);
                gm_release(l->preFFNNorm);
                gm_release(l->postFFNNorm);
                gm_free_mat(&l->q); gm_free_mat(&l->k); gm_free_mat(&l->v);
                gm_free_mat(&l->gate); gm_free_mat(&l->o);
                gm_free_mat(&l->mlpGate); gm_free_mat(&l->mlpUp); gm_free_mat(&l->mlpDown);
                gm_release(l->kCache);
                gm_release(l->vCache);
                gm_release(l->kCodes); gm_release(l->kScales);
                gm_release(l->vCodes); gm_release(l->vScales);
            }
            free(e->layers);
        }
        gm_free_mat(&e->embed);
        gm_free_mat(&e->lmHead);
        gm_release(e->finalNorm);
        gm_release(e->ropeTable);
        gm_release(e->dX); gm_release(e->dNorm); gm_release(e->dOutH);
        gm_release(e->dOutQ); gm_release(e->dOutK); gm_release(e->dOutV);
        gm_release(e->dOutGate); gm_release(e->dAttn); gm_release(e->dAct);
        gm_release(e->dState);
        gm_release(e->dSplitM); gm_release(e->dSplitL); gm_release(e->dSplitO);
        gm_release(e->dArgmaxVals); gm_release(e->dArgmaxIdx);
        gm_release(e->dBestID); gm_release(e->dBestVal); gm_release(e->dLMOut);
        gm_release(e->dBX); gm_release(e->dBNorm); gm_release(e->dBOutH);
        gm_release(e->dBOutQ); gm_release(e->dBOutK); gm_release(e->dBOutV);
        gm_release(e->dBOutGate); gm_release(e->dBAttn); gm_release(e->dBAct);
        gm_release(e->dBLMOut); gm_release(e->dTokenIDs); gm_release(e->dVerifyState);
        gm_release(e->dArgmaxBS1Vals); gm_release(e->dArgmaxBS1Idx); gm_release(e->dBestIDs);
        gm_release(e->dNullW); gm_release(e->dTaps);

        gm_release(e->pEmbedDequant); gm_release(e->pEmbedNormPrenorm); gm_release(e->pPostAddPrenorm);
        gm_release(e->pGEMV); gm_release(e->pQKVGateGEMV); gm_release(e->pGateUpSwiGLUGEMV);
        gm_release(e->pLMHeadS1); gm_release(e->pLMHeadS2);
        gm_release(e->pQKNormRoPEDev); gm_release(e->pGQASplitDev); gm_release(e->pGQAMergeGateDev);
        gm_release(e->pEmbedDequantBatch); gm_release(e->pRMSNormBatch); gm_release(e->pPostAddBatch); gm_release(e->pKudaNormPair);
        gm_release(e->pKudaFlashSlots); gm_release(e->pKudaFlashQ4Slots);
        gm_release(e->pGEMMB8); gm_release(e->pQKVGateB8); gm_release(e->pGateUpSwiGLUB8);
        gm_release(e->pQKNormRoPEBatchDev); gm_release(e->pGQAPrefillBatchDev);
        gm_release(e->pArgmaxBatchS1); gm_release(e->pArgmaxBatchS2);
        gm_release(e->pF32ToF16); gm_release(e->pGEMVH); gm_release(e->pQKVGateGEMVH);
        gm_release(e->pGateUpSwiGLUGEMVH); gm_release(e->pLMHeadS1H);
        gm_release(e->pGEMMB8MMA); gm_release(e->pQKVGateB8MMA); gm_release(e->pGateUpSwiGLUB8MMA);
        gm_release(e->pLMHeadArgmaxB8MMA);
        gm_release(e->pGEMMB4GEMVH); gm_release(e->pQKVGateB4GEMVH); gm_release(e->pGateUpSwiGLUB4GEMVH); gm_release(e->pLMHeadArgmaxB4GEMVH);
        gm_release(e->pGEMMB8GEMVH); gm_release(e->pQKVGateB8GEMVH); gm_release(e->pGateUpSwiGLUB8GEMVH); gm_release(e->pLMHeadArgmaxB8GEMVH);
        gm_release(e->pGEMMB64MMA); gm_release(e->pQKVGateB64MMA); gm_release(e->pGateUpSwiGLUB64MMA);
        gm_release(e->pGateUpSwiGLUB128SLUT);
        gm_release(e->pGEMMB64K64MMA); gm_release(e->pQKVGateB64K64MMA);
        gm_release(e->pGEMMB64_64x64K64MMA); gm_release(e->pQKVGateB64_64x64K64MMA); gm_release(e->pGateUpSwiGLUB128K64MMA);
        gm_release(e->pQKNormRoPEQ4); gm_release(e->pGQASplitQ4Dev);
        gm_release(e->pQKNormRoPEQ4BatchDev); gm_release(e->pGQAPrefillQ4BatchDev);
        gm_release(e->pGQAPrefillFA2BatchDev); gm_release(e->pGQAPrefillFA2Q4BatchDev);
        gm_release(e->pQKNormRoPESlots); gm_release(e->pGQADecodeGateSlots);
        gm_release(e->pQKNormRoPEQ4Slots); gm_release(e->pGQADecodeGateQ4Slots);
        gm_release(e->pGQADecodeSplitSlots); gm_release(e->pGQADecodeSplitQ4Slots);
        gm_release(e->pGQADecodeMergeGateSlots);
        gm_release(e->pQKNormRoPEPaged); gm_release(e->pGQADecodeGatePaged); gm_release(e->pGQADecodeSplitPaged);
        gm_release(e->pQKNormRoPEQ4Paged); gm_release(e->pGQADecodeGateQ4Paged); gm_release(e->pGQADecodeSplitQ4Paged);
        gm_release(e->dSlotMeta);
        gm_release(e->dBlockTable);
        gm_release(e->dLogitRows);
        gm_release(e->pCopyF32);
        gm_release(e->pGatherRowsF32);
        gm_release(e->dLut256); gm_release(e->dXH); gm_release(e->dActH);

        gm_release(e->library);
        gm_release(e->queue);
        gm_release(e->device);
        free(e);
    }
}

static EosGlimmerMetalEngine* gm_create(const char *mslSrc, int numLayers,
                                        int hidden, int inter, int nQ, int nKV, int headDim, int vocab,
                                        int slidingWindow, int maxFullSlots, int maxRoPEPos, int fullKVBits,
                                        float preEps, float postEps, float qkScale,
                                        float outMult, float softcap, char **err) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            *err = gm_dup_msg("no Metal device available");
            return NULL;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            *err = gm_dup_msg("failed to create Metal command queue");
            return NULL;
        }
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        NSError *nsErr = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:mslSrc] options:opts error:&nsErr];
        if (!lib) {
            *err = gm_dup_err("newLibraryWithSource(muse_glimmer.metal)", nsErr);
            return NULL;
        }
        EosGlimmerMetalEngine *e = (EosGlimmerMetalEngine*)calloc(1, sizeof(*e));
        if (!e) {
            *err = gm_dup_msg("calloc EosGlimmerMetalEngine failed");
            return NULL;
        }
        e->device = (__bridge_retained void*)dev;
        e->queue = (__bridge_retained void*)queue;
        e->library = (__bridge_retained void*)lib;

        e->numLayers = numLayers;
        e->hidden = hidden; e->inter = inter;
        e->nQ = nQ; e->nKV = nKV; e->headDim = headDim;
        e->qDim = nQ * headDim; e->kvDim = nKV * headDim;
        e->vocab = vocab;
        e->slidingWindow = slidingWindow;
        int minRing = slidingWindow + gmMaxPrefill - 1;
        e->slidingRingSlots = minRing;
        if (slidingWindow >= 256 && dev.recommendedMaxWorkingSetSize >= (32ULL << 30)) {
            int desired = slidingWindow + 2048;
            if (maxFullSlots > desired) e->slidingRingSlots = desired;
            else if (maxFullSlots > minRing) e->slidingRingSlots = maxFullSlots;
        }
        e->maxFullSlots = maxFullSlots;
        e->maxBatchSlots = 1;
        e->slotCapSlide = e->slidingRingSlots;
        e->slotCapFull = maxFullSlots;
        e->fullKVBits = fullKVBits;
        e->maxRoPEPos = maxRoPEPos;
        e->preEps = preEps; e->postEps = postEps;
        e->qkScale = qkScale;
        e->attnScale = 1.0f / sqrtf((float)headDim);
        e->outMult = outMult;
        e->softcap = softcap;

        struct { const char *name; void **dst; } psoSpecs[] = {
            {"glimmer_metal_embed_dequant", &e->pEmbedDequant},
            {"glimmer_metal_embed_norm_prenorm", &e->pEmbedNormPrenorm},
            {"glimmer_metal_postnorm_add_prenorm", &e->pPostAddPrenorm},
            {"glimmer_metal_nvfp4_gemv", &e->pGEMV},
            {"glimmer_metal_nvfp4_qkv_gate_gemv", &e->pQKVGateGEMV},
            {"glimmer_metal_nvfp4_gate_up_swiglu_gemv", &e->pGateUpSwiGLUGEMV},
            {"glimmer_metal_nvfp4_lmhead_argmax_s1", &e->pLMHeadS1},
            {"glimmer_metal_nvfp4_lmhead_argmax_s2", &e->pLMHeadS2},
            {"glimmer_metal_qk_norm_rope_kv_append_dev", &e->pQKNormRoPEDev},
            {"glimmer_metal_gqa_decode_split_dev", &e->pGQASplitDev},
            {"glimmer_metal_gqa_decode_merge_gate_dev", &e->pGQAMergeGateDev},
            {"glimmer_metal_embed_dequant_batch", &e->pEmbedDequantBatch},
            {"glimmer_metal_rmsnorm_batch", &e->pRMSNormBatch},
            {"glimmer_metal_postnorm_res_add_batch", &e->pPostAddBatch},
            {"glimmer_metal_nvfp4_gemm_b8", &e->pGEMMB8},
            {"glimmer_metal_nvfp4_qkv_gate_b8", &e->pQKVGateB8},
            {"glimmer_metal_nvfp4_gate_up_swiglu_b8", &e->pGateUpSwiGLUB8},
            {"glimmer_metal_qk_norm_rope_kv_append_batch_dev", &e->pQKNormRoPEBatchDev},
            {"glimmer_metal_gqa_prefill_gate_batch_dev", &e->pGQAPrefillBatchDev},
            {"glimmer_metal_argmax_batch_s1", &e->pArgmaxBatchS1},
            {"glimmer_metal_argmax_batch_s2", &e->pArgmaxBatchS2},
            {"glimmer_metal_f32_to_f16", &e->pF32ToF16},
            {"glimmer_metal_nvfp4_gemv_h", &e->pGEMVH},
            {"glimmer_metal_nvfp4_qkv_gate_gemv_h", &e->pQKVGateGEMVH},
            {"glimmer_metal_nvfp4_gate_up_swiglu_gemv_h", &e->pGateUpSwiGLUGEMVH},
            {"glimmer_metal_nvfp4_lmhead_argmax_s1_h", &e->pLMHeadS1H},
            {"glimmer_metal_nvfp4_gemm_b8_mma", &e->pGEMMB8MMA},
            {"glimmer_metal_nvfp4_qkv_gate_b8_mma", &e->pQKVGateB8MMA},
            {"glimmer_metal_nvfp4_gate_up_swiglu_b8_mma", &e->pGateUpSwiGLUB8MMA},
            {"glimmer_metal_nvfp4_lmhead_argmax_b8_mma", &e->pLMHeadArgmaxB8MMA},
            {"glimmer_metal_nvfp4_gemm_b4_gemv_h", &e->pGEMMB4GEMVH},
            {"glimmer_metal_nvfp4_qkv_gate_b4_gemv_h", &e->pQKVGateB4GEMVH},
            {"glimmer_metal_nvfp4_gate_up_swiglu_b4_gemv_h", &e->pGateUpSwiGLUB4GEMVH},
            {"glimmer_metal_nvfp4_lmhead_argmax_b4_gemv_h", &e->pLMHeadArgmaxB4GEMVH},
            {"glimmer_metal_nvfp4_gemm_b8_gemv_h", &e->pGEMMB8GEMVH},
            {"glimmer_metal_nvfp4_qkv_gate_b8_gemv_h", &e->pQKVGateB8GEMVH},
            {"glimmer_metal_nvfp4_gate_up_swiglu_b8_gemv_h", &e->pGateUpSwiGLUB8GEMVH},
            {"glimmer_metal_nvfp4_lmhead_argmax_b8_gemv_h", &e->pLMHeadArgmaxB8GEMVH},
            {"glimmer_metal_nvfp4_gemm_b64_mma", &e->pGEMMB64MMA},
            {"glimmer_metal_nvfp4_qkv_gate_b64_mma", &e->pQKVGateB64MMA},
            {"glimmer_metal_nvfp4_gate_up_swiglu_b64_mma", &e->pGateUpSwiGLUB64MMA},
            {"glimmer_metal_nvfp4_gate_up_swiglu_b128_32x64_slut", &e->pGateUpSwiGLUB128SLUT},
            {"glimmer_metal_nvfp4_gemm_b64_k64_mma", &e->pGEMMB64K64MMA},
            {"glimmer_metal_nvfp4_qkv_gate_b64_k64_mma", &e->pQKVGateB64K64MMA},
            {"glimmer_metal_nvfp4_gemm_b64_64x64_k64_mma", &e->pGEMMB64_64x64K64MMA},
            {"glimmer_metal_nvfp4_qkv_gate_b64_64x64_k64_mma", &e->pQKVGateB64_64x64K64MMA},
            {"glimmer_metal_nvfp4_gate_up_swiglu_b128_32x64_k64_mma", &e->pGateUpSwiGLUB128K64MMA},
            {"glimmer_metal_qk_norm_rope_kv_append_q4", &e->pQKNormRoPEQ4},
            {"glimmer_metal_gqa_decode_split_q4_dev", &e->pGQASplitQ4Dev},
            {"glimmer_metal_qk_norm_rope_kv_append_q4_batch_dev", &e->pQKNormRoPEQ4BatchDev},
            {"glimmer_metal_gqa_prefill_gate_q4_batch_dev", &e->pGQAPrefillQ4BatchDev},
            {"glimmer_metal_gqa_prefill_fa2_batch_dev", &e->pGQAPrefillFA2BatchDev},
            {"glimmer_metal_gqa_prefill_fa2_q4_batch_dev", &e->pGQAPrefillFA2Q4BatchDev},
            {"glimmer_metal_qk_norm_rope_kv_append_slots", &e->pQKNormRoPESlots},
            {"glimmer_metal_gqa_decode_gate_slots", &e->pGQADecodeGateSlots},
            {"glimmer_metal_qk_norm_rope_kv_append_q4_slots", &e->pQKNormRoPEQ4Slots},
            {"glimmer_metal_gqa_decode_gate_q4_slots", &e->pGQADecodeGateQ4Slots},
            {"glimmer_metal_gqa_decode_split_slots", &e->pGQADecodeSplitSlots},
            {"glimmer_metal_gqa_decode_split_q4_slots", &e->pGQADecodeSplitQ4Slots},
            {"glimmer_metal_gqa_decode_merge_gate_slots", &e->pGQADecodeMergeGateSlots},
            {"glimmer_metal_qk_norm_rope_kv_append_paged", &e->pQKNormRoPEPaged},
            {"glimmer_metal_gqa_decode_gate_paged", &e->pGQADecodeGatePaged},
            {"glimmer_metal_gqa_decode_split_paged", &e->pGQADecodeSplitPaged},
            {"glimmer_metal_qk_norm_rope_kv_append_q4_paged", &e->pQKNormRoPEQ4Paged},
            {"glimmer_metal_gqa_decode_gate_q4_paged", &e->pGQADecodeGateQ4Paged},
            {"glimmer_metal_gqa_decode_split_q4_paged", &e->pGQADecodeSplitQ4Paged},
            {"glimmer_metal_copy_f32", &e->pCopyF32},
            {"glimmer_metal_gather_rows_f32", &e->pGatherRowsF32},
        };
        for (size_t i = 0; i < sizeof(psoSpecs)/sizeof(psoSpecs[0]); ++i) {
            *psoSpecs[i].dst = gm_make_pso(dev, lib, psoSpecs[i].name, err);
            if (!*psoSpecs[i].dst) { gm_destroy(e); return NULL; }
        }

        if (hidden == 6656 && [lib.functionNames containsObject:@"kd_glimmer_norm_pair"]) {
            // The same generated module selects the packed projections and
            // attention helpers at library compile time, independently of norm dispatch.
            e->kudaDecode = 1;
            void *pipeline = gm_make_pso(dev, lib, "kd_glimmer_norm_pair", err);
            if (!pipeline) { gm_destroy(e); return NULL; }
            id<MTLComputePipelineState> pair = (__bridge id<MTLComputePipelineState>)pipeline;
            if (pair.threadExecutionWidth == 32 && pair.maxTotalThreadsPerThreadgroup >= 256)
                e->pKudaNormPair = pipeline;
            else
                gm_release(pipeline);
        }

        e->layers = (EosGlimmerMetalLayer*)calloc((size_t)numLayers, sizeof(EosGlimmerMetalLayer));
        if (!e->layers) { *err = gm_dup_msg("calloc layers failed"); gm_destroy(e); return NULL; }

        const int splits = 32;
        const int lmGrid = 1024;
        const int maxB = gmMaxPrefill;
        const int bArgGrid = 1024;

        e->dX = gm_alloc_shared(e, (size_t)hidden * 4, NULL, err);
        e->dNorm = gm_alloc_shared(e, (size_t)hidden * 4, NULL, err);
        e->dOutH = gm_alloc_shared(e, (size_t)hidden * 4, NULL, err);
        e->dOutQ = gm_alloc_shared(e, (size_t)e->qDim * 4, NULL, err);
        e->dOutK = gm_alloc_shared(e, (size_t)e->kvDim * 4, NULL, err);
        e->dOutV = gm_alloc_shared(e, (size_t)e->kvDim * 4, NULL, err);
        e->dOutGate = gm_alloc_shared(e, (size_t)e->qDim * 4, NULL, err);
        e->dAttn = gm_alloc_shared(e, (size_t)e->qDim * 4, NULL, err);
        e->dAct = gm_alloc_shared(e, (size_t)inter * 4, NULL, err);
        e->dState = gm_alloc_shared(e, 3 * sizeof(int), NULL, err);
        e->dSplitM = gm_alloc_shared(e, (size_t)gmMaxVerify * (size_t)nQ * splits * 4, NULL, err);
        e->dSplitL = gm_alloc_shared(e, (size_t)gmMaxVerify * (size_t)nQ * splits * 4, NULL, err);
        e->dSplitO = gm_alloc_shared(e, (size_t)gmMaxVerify * (size_t)nQ * splits * headDim * 4, NULL, err);
        e->dArgmaxVals = gm_alloc_shared(e, (size_t)lmGrid * 4, NULL, err);
        e->dArgmaxIdx = gm_alloc_shared(e, (size_t)lmGrid * 4, NULL, err);
        e->dBestID = gm_alloc_shared(e, 4, NULL, err);
        e->dBestVal = gm_alloc_shared(e, 4, NULL, err);
        e->dLMOut = gm_alloc_shared(e, (size_t)vocab * 4, NULL, err);

        e->dBX = gm_alloc_shared(e, (size_t)maxB * hidden * 4, NULL, err);
        e->dBNorm = gm_alloc_shared(e, (size_t)maxB * hidden * 4, NULL, err);
        e->dBOutH = gm_alloc_shared(e, (size_t)maxB * hidden * 4, NULL, err);
        e->dBOutQ = gm_alloc_shared(e, (size_t)maxB * e->qDim * 4, NULL, err);
        e->dBOutK = gm_alloc_shared(e, (size_t)maxB * e->kvDim * 4, NULL, err);
        e->dBOutV = gm_alloc_shared(e, (size_t)maxB * e->kvDim * 4, NULL, err);
        e->dBOutGate = gm_alloc_shared(e, (size_t)maxB * e->qDim * 4, NULL, err);
        e->dBAttn = gm_alloc_shared(e, (size_t)maxB * e->qDim * 4, NULL, err);
        e->dBAct = gm_alloc_shared(e, (size_t)maxB * inter * 4, NULL, err);
        e->dBLMOut = gm_alloc_shared(e, (size_t)gmMaxVerify * vocab * 4, NULL, err);
        e->dTokenIDs = gm_alloc_shared(e, (size_t)maxB * sizeof(int), NULL, err);
        e->dVerifyState = gm_alloc_shared(e, 2 * sizeof(int), NULL, err);
        e->dArgmaxBS1Vals = gm_alloc_shared(e, (size_t)gmMaxVerify * bArgGrid * 4, NULL, err);
        e->dArgmaxBS1Idx = gm_alloc_shared(e, (size_t)gmMaxVerify * bArgGrid * 4, NULL, err);
        e->dBestIDs = gm_alloc_shared(e, (size_t)gmMaxVerify * sizeof(int), NULL, err);
        e->dNullW = gm_alloc_shared(e, 16, NULL, err);
        e->dSlotMeta = gm_alloc_shared(e, gmMaxPrefill * 2 * sizeof(int), NULL, err);
        e->dLogitRows = gm_alloc_shared(e, gmMaxVerify * sizeof(int), NULL, err);
        {
            static const float e2m1[16] = {0,0.5f,1,1.5f,2,3,4,6,-0.0f,-0.5f,-1,-1.5f,-2,-3,-4,-6};
            _Float16 lutH[512];
            for (int i = 0; i < 256; ++i) {
                lutH[i * 2 + 0] = (_Float16)e2m1[i & 15];
                lutH[i * 2 + 1] = (_Float16)e2m1[(i >> 4) & 15];
            }
            e->dLut256 = gm_alloc_shared(e, sizeof(lutH), lutH, err);
            int maxDim = hidden;
            if (inter > maxDim) maxDim = inter;
            if (e->qDim > maxDim) maxDim = e->qDim;
            e->dXH = gm_alloc_shared(e, (size_t)maxB * (size_t)maxDim * 2, NULL, err);
            e->dActH = gm_alloc_shared(e, (size_t)maxB * (size_t)inter * 2, NULL, err);
            e->gemvWarps = 8;
            e->prefillMode = 0;
            const char *pfEnv = getenv("EOS_GLIMMER_METAL_PREFILL_MODE");
            if (pfEnv) {
                if (strcmp(pfEnv, "1") == 0 || strcmp(pfEnv, "legacy_64x32") == 0) e->prefillMode = 1;
                else if (strcmp(pfEnv, "2") == 0 || strcmp(pfEnv, "new_64x64") == 0) e->prefillMode = 2;
                else if (strcmp(pfEnv, "3") == 0 || strcmp(pfEnv, "k64_u4") == 0) e->prefillMode = 3;
            }
            e->b8Mode = 0;
            const char *b8Env = getenv("EOS_GLIMMER_METAL_B8_MODE");
            if (b8Env) {
                if (strcmp(b8Env, "gemv") == 0) e->b8Mode = 1;
                else if (strcmp(b8Env, "mma") == 0) e->b8Mode = 2;
            }
            e->slotSplits = 32;
            e->slotSplitMinLen = 512;
            const char *barEnv = getenv("EOS_GLIMMER_METAL_BARRIERS");
            e->explicitBarriers = (barEnv && strcmp(barEnv, "0") == 0) ? 0 : 1;
            e->useTuned = ((hidden % 64 == 0) && (inter % 64 == 0) && (e->qDim % 64 == 0) && (e->kvDim % 64 == 0)) ? 1 : 0;
            const char *fa2Env = getenv("EOS_GLIMMER_METAL_FA2");
            e->useFA2 = (fa2Env && strcmp(fa2Env, "0") == 0) ? 0 : 1;
            const char *mixed = getenv("EOS_GLIMMER_METAL_MIXED_FA2");
            if ((!mixed || strcmp(mixed, "0") != 0) && e->kudaDecode && e->useFA2 && e->useTuned &&
                headDim == 128 && nKV > 0 && nQ == 16 * nKV) {
                e->pKudaFlashSlots = gm_make_pso(dev, lib, "kd_glimmer_flash_slots", err);
                if (!e->pKudaFlashSlots) { gm_destroy(e); return NULL; }
                e->pKudaFlashQ4Slots = gm_make_pso(dev, lib, "kd_glimmer_flash_q4_slots", err);
                if (!e->pKudaFlashQ4Slots) { gm_destroy(e); return NULL; }
            }
        }
        if (*err) {
            gm_destroy(e);
            return NULL;
        }
        return e;
    }
}

static int gm_set_mat(EosGlimmerMetalEngine *e, EosGlimmerMetalMat *m,
                      const void *codes, size_t cBytes,
                      const void *scales, size_t sBytes,
                      float scale2, char **err) {
    m->codes = gm_alloc_shared(e, cBytes, codes, err);
    if (!m->codes) return 1;
    m->scales = gm_alloc_shared(e, sBytes, scales, err);
    if (!m->scales) return 1;
    m->scale2 = scale2;
    return 0;
}

static void gm_configure_slots(EosGlimmerMetalEngine *e, int maxBatchSlots, int slotCapSlide, int slotCapFull) {
    if (!e) return;
    e->maxBatchSlots = maxBatchSlots > 0 ? maxBatchSlots : 1;
    e->slotCapSlide = slotCapSlide > 0 ? slotCapSlide : e->slidingRingSlots;
    e->slotCapFull = slotCapFull > 0 ? slotCapFull : e->maxFullSlots;
    e->fullSlotBaseRow = -1;
}

static int gm_enable_paged_kv(EosGlimmerMetalEngine *e, int maxBlocksPerSlot, char **err) {
    if (!e || maxBlocksPerSlot < 1) {
        if (err) *err = gm_dup_msg("invalid Metal paged KV maxBlocksPerSlot");
        return 1;
    }
    gm_release(e->dBlockTable);
    size_t bytes = (size_t)e->maxBatchSlots * (size_t)maxBlocksPerSlot * sizeof(int);
    e->dBlockTable = gm_alloc_shared(e, bytes, NULL, err);
    if (!e->dBlockTable) return 1;
    memset([(__bridge id<MTLBuffer>)e->dBlockTable contents], 0xff, bytes);
    e->maxBlocksPerSlot = maxBlocksPerSlot;
    e->usePagedKV = 1;
    return 0;
}

// Single MTLBlitCommandEncoder copying one 16-token physical KV block
// (srcBlock -> dstBlock) across all full-attention layers for CoW splits.
static int gm_copy_kv_block(EosGlimmerMetalEngine *e, int dstBlock, int srcBlock, char **err) {
    @autoreleasepool {
        if (dstBlock < 0 || srcBlock < 0 || dstBlock == srcBlock) return 0;
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)e->queue;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (!blit) {
            *err = gm_dup_msg("blitCommandEncoder(copy_kv_block) failed");
            return 1;
        }
        const size_t rows = 16u;
        const size_t sRow = (size_t)srcBlock * rows;
        const size_t dRow = (size_t)dstBlock * rows;
        const size_t fp16RowBytes = (size_t)e->kvDim * 2u;
        const size_t q4CodeRowBytes = (size_t)e->nKV * 64u;
        const size_t q4ScaleRowBytes = (size_t)e->nKV * 8u * 2u;
        for (int li = 0; li < e->numLayers; ++li) {
            EosGlimmerMetalLayer *l = &e->layers[li];
            if (l->isSliding) continue;
            if (l->isQ4KV) {
                const size_t cOffS = sRow * q4CodeRowBytes;
                const size_t cOffD = dRow * q4CodeRowBytes;
                const size_t cBytes = rows * q4CodeRowBytes;
                const size_t scOffS = sRow * q4ScaleRowBytes;
                const size_t scOffD = dRow * q4ScaleRowBytes;
                const size_t scBytes = rows * q4ScaleRowBytes;
                [blit copyFromBuffer:(__bridge id<MTLBuffer>)l->kCodes sourceOffset:cOffS
                            toBuffer:(__bridge id<MTLBuffer>)l->kCodes destinationOffset:cOffD size:cBytes];
                [blit copyFromBuffer:(__bridge id<MTLBuffer>)l->vCodes sourceOffset:cOffS
                            toBuffer:(__bridge id<MTLBuffer>)l->vCodes destinationOffset:cOffD size:cBytes];
                [blit copyFromBuffer:(__bridge id<MTLBuffer>)l->kScales sourceOffset:scOffS
                            toBuffer:(__bridge id<MTLBuffer>)l->kScales destinationOffset:scOffD size:scBytes];
                [blit copyFromBuffer:(__bridge id<MTLBuffer>)l->vScales sourceOffset:scOffS
                            toBuffer:(__bridge id<MTLBuffer>)l->vScales destinationOffset:scOffD size:scBytes];
            } else {
                const size_t offS = sRow * fp16RowBytes;
                const size_t offD = dRow * fp16RowBytes;
                const size_t bytes = rows * fp16RowBytes;
                [blit copyFromBuffer:(__bridge id<MTLBuffer>)l->kCache sourceOffset:offS
                            toBuffer:(__bridge id<MTLBuffer>)l->kCache destinationOffset:offD size:bytes];
                [blit copyFromBuffer:(__bridge id<MTLBuffer>)l->vCache sourceOffset:offS
                            toBuffer:(__bridge id<MTLBuffer>)l->vCache destinationOffset:offD size:bytes];
            }
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            *err = gm_dup_err("Metal copy_kv_block failed", cb.error);
            return 1;
        }
        return 0;
    }
}

static int gm_set_layer_meta(EosGlimmerMetalEngine *e, int li,
                             const float *inN, const float *paN, const float *pfN, const float *pffN,
                             int isSliding, float ropeTheta, char **err) {
    EosGlimmerMetalLayer *l = &e->layers[li];
    size_t nBytes = (size_t)e->hidden * 4;
    l->inNorm = gm_alloc_shared(e, nBytes, inN, err);
    l->postAttnNorm = gm_alloc_shared(e, nBytes, paN, err);
    l->preFFNNorm = gm_alloc_shared(e, nBytes, pfN, err);
    l->postFFNNorm = gm_alloc_shared(e, nBytes, pffN, err);
    // Allocate disjoint partitions for all batch slots.
    const int cap = isSliding ? e->slotCapSlide : e->slotCapFull;
    l->slots = e->maxBatchSlots * cap;
    l->isSliding = isSliding;
    l->isQ4KV = !isSliding && e->fullKVBits == 4;
    l->ropeTheta = ropeTheta;
    if (l->isQ4KV) {
        size_t heads = (size_t)l->slots * e->nKV;
        l->kCodes = gm_alloc_shared(e, heads * 64, NULL, err);
        l->vCodes = gm_alloc_shared(e, heads * 64, NULL, err);
        l->kScales = gm_alloc_shared(e, heads * 8 * sizeof(uint16_t), NULL, err);
        l->vScales = gm_alloc_shared(e, heads * 8 * sizeof(uint16_t), NULL, err);
    } else {
        size_t kvBytes = (size_t)l->slots * e->kvDim * 2;
        l->kCache = gm_alloc_shared(e, kvBytes, NULL, err);
        l->vCache = gm_alloc_shared(e, kvBytes, NULL, err);
    }
    return *err != NULL;
}

static void *gm_contents(void *buffer) {
    return [(__bridge id<MTLBuffer>)buffer contents];
}

static inline void gm_barrier(id<MTLComputeCommandEncoder> enc, EosGlimmerMetalEngine *e) {
    if (e->explicitBarriers) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

static inline void gm_pick_batch_kernels(EosGlimmerMetalEngine *e, int B,
                                         void **outGemm, void **outQKV, void **outGU, void **outLMHead,
                                         NSUInteger *outGemmRowDiv, NSUInteger *outQKVRowDiv, NSUInteger *outGURowDiv,
                                         NSUInteger *outGemmTiles, NSUInteger *outGUTiles, NSUInteger *outThreads) {
    if (B <= 8) {
        // M4 Pro crossover: zero-sW register GEMV strictly beats b8_mma for B=1..7
        // (2-row/sg b4_gemv_h for B<=5; 4-row/sg b8_gemv_h for B=6..7 and lm_head B=3..6).
        // b8_mma wins at B=8 (and lm_head B=7..8 when V%64==0).
        if (e->b8Mode == 2 || (e->b8Mode == 0 && B == 8)) {
            *outGemm = e->pGEMMB8MMA;
            *outQKV = e->pQKVGateB8MMA;
            *outGU = e->pGateUpSwiGLUB8MMA;
            if (outLMHead) *outLMHead = e->pLMHeadArgmaxB8MMA;
            *outGemmRowDiv = 64;
            *outQKVRowDiv = 64;
            *outGURowDiv = 32;
            *outGemmTiles = 1;
            *outGUTiles = 1;
            if (outThreads) *outThreads = 128;
            return;
        }
        if (B <= 5) {
            *outGemm = e->pGEMMB4GEMVH;
            *outQKV = e->pQKVGateB4GEMVH;
            *outGU = e->pGateUpSwiGLUB4GEMVH;
            *outGemmRowDiv = 16;
            *outQKVRowDiv = 16;
            *outGURowDiv = 16;
        } else {
            *outGemm = e->pGEMMB8GEMVH;
            *outQKV = e->pQKVGateB8GEMVH;
            *outGU = e->pGateUpSwiGLUB8GEMVH;
            *outGemmRowDiv = 32;
            *outQKVRowDiv = 32;
            *outGURowDiv = 16;
        }
        if (outLMHead) {
            if (e->b8Mode == 0 && B == 7 && (e->vocab % 64 == 0)) {
                // Handled separately when dispatching lmHeadFused (uses 128 threads for MMA).
                *outLMHead = e->pLMHeadArgmaxB8MMA;
            } else if (B <= 2) {
                *outLMHead = e->pLMHeadArgmaxB4GEMVH;
            } else {
                *outLMHead = e->pLMHeadArgmaxB8GEMVH;
            }
        }
        *outGemmTiles = 1;
        *outGUTiles = 1;
        if (outThreads) *outThreads = 256;
        return;
    }
    const int cols64 = ((e->hidden % 64) == 0 && (e->qDim % 64) == 0 && (e->inter % 64) == 0);
    if (outLMHead) *outLMHead = NULL;
    if (e->prefillMode == 2 && B > 32 && cols64 && e->pGEMMB64_64x64K64MMA && e->pQKVGateB64_64x64K64MMA && e->pGateUpSwiGLUB128K64MMA) {
        const NSUInteger tiles64 = (NSUInteger)((B + 63) / 64);
        *outGemm = e->pGEMMB64_64x64K64MMA;
        *outQKV = e->pQKVGateB64_64x64K64MMA;
        *outGU = e->pGateUpSwiGLUB128K64MMA;
        *outGemmRowDiv = 64;
        *outQKVRowDiv = 64;
        *outGURowDiv = 32;
        *outGemmTiles = tiles64;
        *outGUTiles = tiles64;
        if (outThreads) *outThreads = 256;
        return;
    }
    const NSUInteger tiles32 = (NSUInteger)((B + 31) / 32);
    // Glimmer 30B Q4 on M4 Pro prefers K32 projections. Use the smaller
    // gate tile only on full 64-row blocks, where neither kernel pads rows.
    const int compactQ4 = e->prefillMode == 0 && e->kudaDecode && e->fullKVBits == 4 &&
                          e->headDim == 128 && e->nQ == 16 * e->nKV;
    if ((e->prefillMode == 3 || (e->prefillMode == 0 && !compactQ4)) && cols64 && e->pGEMMB64K64MMA && e->pQKVGateB64K64MMA) {
        *outGemm = e->pGEMMB64K64MMA;
        *outQKV = e->pQKVGateB64K64MMA;
    } else {
        *outGemm = e->pGEMMB64MMA;
        *outQKV = e->pQKVGateB64MMA;
    }
    *outGemmRowDiv = 64;
    *outQKVRowDiv = 64;
    *outGemmTiles = tiles32;
    if (outThreads) *outThreads = 128;
    if (B > 32 && e->prefillMode != 1 && !(compactQ4 && B % 64 == 0)) {
        *outGU = e->pGateUpSwiGLUB128SLUT;
        *outGURowDiv = 32;
        *outGUTiles = (NSUInteger)((B + 63) / 64);
    } else {
        *outGU = e->pGateUpSwiGLUB64MMA;
        *outGURowDiv = 64;
        *outGUTiles = tiles32;
    }
}

// Save every verification row inside the active compute encoder (no blit split!)
// so a rejected suffix never becomes the next proposal's context.
static id<MTLComputeCommandEncoder> gm_capture_tap(EosGlimmerMetalEngine *e,
        id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> enc,
        int tapIndex, void *residual, int rows, char **err) {
    (void)cb; (void)err;
    uint32_t count = (uint32_t)(rows * e->hidden);
    uint32_t n4 = (count + 3u) >> 2;
    size_t dstOff = (size_t)(tapIndex - 1) * (size_t)gmMaxPrefill * (size_t)e->hidden * sizeof(float);
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pCopyF32];
    [enc setBuffer:(__bridge id<MTLBuffer>)residual offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)e->dTaps offset:dstOff atIndex:1];
    [enc setBytes:&count length:4 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((n4 + 255u) / 256u), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    gm_barrier(enc, e);
    return enc;
}

static void gm_f32_to_f16(id<MTLComputeCommandEncoder> enc, EosGlimmerMetalEngine *e,
                          void *srcF32, int count) {
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pF32ToF16];
    [enc setBuffer:(__bridge id<MTLBuffer>)srcF32 offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:1];
    [enc setBytes:&count length:4 atIndex:2];
    NSUInteger n4 = (NSUInteger)((count + 3) / 4);
    [enc dispatchThreadgroups:MTLSizeMake((n4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    gm_barrier(enc, e);
}

// The single-token and batch append kernels use the same bindings. The
// packed kernels replace the two sliding-window arguments with scale arrays.
// When slotIdx < 0, single-sequence mode writes into slot 0 using the full
// unpartitioned allocation for full-attention layers and slotCapSlide for sliding layers.
static void gm_append_kv_slot(id<MTLComputeCommandEncoder> enc, EosGlimmerMetalEngine *e,
                              EosGlimmerMetalLayer *l, int batch, int slotIdx) {
    const int batched = batch > 0;
    const int effSlot = (slotIdx >= 0) ? slotIdx : 0;
    const int slotCap = (slotIdx >= 0) ? (l->isSliding ? e->slotCapSlide : e->slotCapFull)
                                       : (l->isSliding ? e->slotCapSlide : l->slots);
    const size_t baseRow = (!l->isSliding && slotIdx >= 0 && e->fullSlotBaseRow >= 0)
        ? (size_t)e->fullSlotBaseRow
        : (size_t)effSlot * (size_t)slotCap;
    void *pso = batched ? (l->isQ4KV ? e->pQKNormRoPEQ4BatchDev : e->pQKNormRoPEBatchDev)
                        : (l->isQ4KV ? e->pQKNormRoPEQ4 : e->pQKNormRoPEDev);
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso];
    [enc setBuffer:(__bridge id<MTLBuffer>)(batched ? e->dBOutQ : e->dOutQ) offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)(batched ? e->dBOutK : e->dOutK) offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)(batched ? e->dBOutV : e->dOutV) offset:0 atIndex:2];
    if (l->isQ4KV) {
        NSUInteger cOff = (NSUInteger)(baseRow * (size_t)e->nKV * 64);
        NSUInteger sOff = (NSUInteger)(baseRow * (size_t)e->nKV * 8 * sizeof(uint16_t));
        [enc setBuffer:(__bridge id<MTLBuffer>)l->kCodes offset:cOff atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)l->kScales offset:sOff atIndex:4];
        [enc setBuffer:(__bridge id<MTLBuffer>)l->vCodes offset:cOff atIndex:5];
        [enc setBuffer:(__bridge id<MTLBuffer>)l->vScales offset:sOff atIndex:6];
    } else {
        NSUInteger kvOff = (NSUInteger)(baseRow * (size_t)e->kvDim * 2);
        [enc setBuffer:(__bridge id<MTLBuffer>)l->kCache offset:kvOff atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)l->vCache offset:kvOff atIndex:4];
        [enc setBytes:&l->isSliding length:4 atIndex:12];
        [enc setBytes:&e->slidingWindow length:4 atIndex:13];
    }
    const NSUInteger extra = l->isQ4KV ? 2 : 0;
    [enc setBuffer:(__bridge id<MTLBuffer>)e->ropeTable offset:0 atIndex:5+extra];
    [enc setBytes:&e->maxRoPEPos length:4 atIndex:6+extra];
    [enc setBytes:&e->nQ length:4 atIndex:7+extra];
    [enc setBytes:&e->nKV length:4 atIndex:8+extra];
    [enc setBytes:&e->headDim length:4 atIndex:9+extra];
    [enc setBuffer:(__bridge id<MTLBuffer>)(batched ? e->dVerifyState : e->dState) offset:0 atIndex:10+extra];
    [enc setBytes:&slotCap length:4 atIndex:11+extra];
    [enc setBytes:&l->ropeTheta length:4 atIndex:14];
    [enc setBytes:&e->qkScale length:4 atIndex:15];
    [enc setBytes:&e->preEps length:4 atIndex:16];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(e->nQ + e->nKV), batched ? batch : 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    gm_barrier(enc, e);
}

static void gm_append_kv(id<MTLComputeCommandEncoder> enc, EosGlimmerMetalEngine *e,
                         EosGlimmerMetalLayer *l, int batch) {
    gm_append_kv_slot(enc, e, l, batch, -1);
}

static void gm_encode_logits(EosGlimmerMetalEngine *e, id<MTLComputeCommandEncoder> enc, int useHalf) {
    const int H = e->hidden, V = e->vocab;
    if (useHalf && e->useTuned) {
        const int gw = (e->gemvWarps == 8) ? 8 : 4;
        const NSUInteger gThr = (NSUInteger)(gw * 32);
        const NSUInteger gRows = (NSUInteger)(gw * 2);
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGEMVH];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.codes offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.scales offset:0 atIndex:1];
        [enc setBytes:&e->lmHead.scale2 length:4 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dLMOut offset:0 atIndex:4];
        [enc setBytes:&V length:4 atIndex:5];
        [enc setBytes:&H length:4 atIndex:6];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)V + gRows - 1) / gRows, 1, 1) threadsPerThreadgroup:MTLSizeMake(gThr, 1, 1)];
        return;
    }
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGEMV];
    [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.codes offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.scales offset:0 atIndex:1];
    [enc setBytes:&e->lmHead.scale2 length:4 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)e->dNorm offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)e->dLMOut offset:0 atIndex:4];
    [enc setBytes:&V length:4 atIndex:5];
    [enc setBytes:&H length:4 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((V + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

// Between verification rounds dNorm and dTokenIDs are idle. Dequantize the
// newly emitted anchor token directly into dNorm on GPU with zero CPU decode.
static int gm_embed_anchor(EosGlimmerMetalEngine *e, int token, char **err) {
    @autoreleasepool {
        *(int*)gm_contents(e->dTokenIDs) = token;
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)e->queue;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) {
            *err = gm_dup_msg("Metal embed anchor encoder failed");
            return 1;
        }
        const int H = e->hidden, one = 1;
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pEmbedDequantBatch];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->embed.codes offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->embed.scales offset:0 atIndex:1];
        [enc setBytes:&e->embed.scale2 length:4 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dTokenIDs offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dNorm offset:0 atIndex:4];
        [enc setBytes:&H length:4 atIndex:5];
        [enc setBytes:&one length:4 atIndex:6];
        NSUInteger groups = (NSUInteger)(H >> 4);
        [enc dispatchThreadgroups:MTLSizeMake((groups + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            *err = gm_dup_err("Metal embed anchor failed", cb.error);
            return 1;
        }
        return 0;
    }
}

// Between verification rounds dNorm and dLMOut are idle. Use the target
// head directly on the assistant's normalized row without writing target KV.
static int gm_draft_logits(EosGlimmerMetalEngine *e, const float *h, char **err) {
    @autoreleasepool {
        memcpy(gm_contents(e->dNorm), h, (size_t)e->hidden * 4);
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)e->queue;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) {
            *err = gm_dup_msg("Metal draft logits encoder failed");
            return 1;
        }
        gm_encode_logits(e, enc, 0);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            *err = gm_dup_err("Metal draft logits failed", cb.error);
            return 1;
        }
        return 0;
    }
}

// A single command buffer covers the entire token, including optional tap copies.
static int gm_decode_step(EosGlimmerMetalEngine *e, int pos, int tokenID, int greedy,
                          int *outBestID, float *outLogits, char **err) {
    @autoreleasepool {
        int *st = (int*)[(__bridge id<MTLBuffer>)e->dState contents];
        st[0] = pos;
        st[1] = pos + 1;
        st[2] = tokenID;

        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)e->queue;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) {
            *err = gm_dup_msg("computeCommandEncoder failed");
            return 1;
        }

        const int H = e->hidden, I = e->inter, Q = e->qDim, KV = e->kvDim, V = e->vocab;
        const int nQ = e->nQ, nKV = e->nKV, hd = e->headDim;
        const int one = 1, zero = 0, splits = 32, lmGrid = 1024;
        const int sw = e->slidingWindow;
        const float preEps = e->preEps, postEps = e->postEps, attnScale = e->attnScale;
        const float outMult = e->outMult, softcap = e->softcap;

        // 1) Direct GPU NVFP4 embedding lookup.
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pEmbedDequant];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->embed.codes offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->embed.scales offset:0 atIndex:1];
        [enc setBytes:&e->embed.scale2 length:4 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dState offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dX offset:0 atIndex:4];
        [enc setBytes:&H length:4 atIndex:5];
        NSUInteger groups = (NSUInteger)(H >> 4);
        [enc dispatchThreadgroups:MTLSizeMake((groups + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        gm_barrier(enc, e);

        const int gw = (e->gemvWarps == 8) ? 8 : 4;
        const NSUInteger gThr = (NSUInteger)(gw * 32);
        const NSUInteger gRows = (NSUInteger)(gw * 2);

        // 2) Weightless embed RMSNorm + layer 0 GemmaRMSNorm(1 + inNorm) (+ fused half dXH).
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pEmbedNormPrenorm];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dX offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->layers[0].inNorm offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dNorm offset:0 atIndex:2];
        [enc setBytes:&H length:4 atIndex:3];
        [enc setBytes:&preEps length:4 atIndex:4];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:5];
        [enc setBytes:&e->useTuned length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        gm_barrier(enc, e);

        for (int li = 0; li < e->numLayers; ++li) {
            EosGlimmerMetalLayer *l = &e->layers[li];
            const int maxSlots = l->isSliding ? e->slotCapSlide : l->slots;

            // Fused Q+K+V+Gate GEMV (zero-TG dual-row, dXH populated by producer!)
            if (e->useTuned) {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pQKVGateGEMVH];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->q.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->q.scales offset:0 atIndex:1];
                [enc setBytes:&l->q.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->k.codes offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->k.scales offset:0 atIndex:4];
                [enc setBytes:&l->k.scale2 length:4 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->v.codes offset:0 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->v.scales offset:0 atIndex:7];
                [enc setBytes:&l->v.scale2 length:4 atIndex:8];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->gate.codes offset:0 atIndex:9];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->gate.scales offset:0 atIndex:10];
                [enc setBytes:&l->gate.scale2 length:4 atIndex:11];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:12];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutQ offset:0 atIndex:13];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutK offset:0 atIndex:14];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutV offset:0 atIndex:15];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutGate offset:0 atIndex:16];
                [enc setBytes:&Q length:4 atIndex:17];
                [enc setBytes:&KV length:4 atIndex:18];
                [enc setBytes:&H length:4 atIndex:19];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:20];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)(2 * Q + 2 * KV) + gRows - 1) / gRows, 1, 1) threadsPerThreadgroup:MTLSizeMake(gThr, 1, 1)];
            } else {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pQKVGateGEMV];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->q.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->q.scales offset:0 atIndex:1];
                [enc setBytes:&l->q.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->k.codes offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->k.scales offset:0 atIndex:4];
                [enc setBytes:&l->k.scale2 length:4 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->v.codes offset:0 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->v.scales offset:0 atIndex:7];
                [enc setBytes:&l->v.scale2 length:4 atIndex:8];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->gate.codes offset:0 atIndex:9];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->gate.scales offset:0 atIndex:10];
                [enc setBytes:&l->gate.scale2 length:4 atIndex:11];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dNorm offset:0 atIndex:12];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutQ offset:0 atIndex:13];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutK offset:0 atIndex:14];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutV offset:0 atIndex:15];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutGate offset:0 atIndex:16];
                [enc setBytes:&Q length:4 atIndex:17];
                [enc setBytes:&KV length:4 atIndex:18];
                [enc setBytes:&H length:4 atIndex:19];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((2 * Q + 2 * KV + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            gm_barrier(enc, e);

            gm_append_kv(enc, e, l, 0);

            // Split-KV Flash-Decoding (256 TGs, 4 Q heads/TG, zero barriers)
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)(l->isQ4KV ? e->pGQASplitQ4Dev : e->pGQASplitDev)];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutQ offset:0 atIndex:0];
            if (l->isQ4KV) {
                [enc setBuffer:(__bridge id<MTLBuffer>)l->kCodes offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->kScales offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->vCodes offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->vScales offset:0 atIndex:4];
            } else {
                [enc setBuffer:(__bridge id<MTLBuffer>)l->kCache offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->vCache offset:0 atIndex:2];
                [enc setBytes:&l->isSliding length:4 atIndex:12];
                [enc setBytes:&sw length:4 atIndex:13];
            }
            const NSUInteger extra = l->isQ4KV ? 2 : 0;
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitM offset:0 atIndex:3+extra];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitL offset:0 atIndex:4+extra];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitO offset:0 atIndex:5+extra];
            [enc setBytes:&nQ length:4 atIndex:6+extra];
            [enc setBytes:&nKV length:4 atIndex:7+extra];
            [enc setBytes:&hd length:4 atIndex:8+extra];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dState offset:0 atIndex:9+extra];
            [enc setBytes:&splits length:4 atIndex:10+extra];
            [enc setBytes:&maxSlots length:4 atIndex:11+extra];
            [enc setBytes:&attnScale length:4 atIndex:14];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)splits, (NSUInteger)((nQ + 3) / 4), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            gm_barrier(enc, e);

            // Split-KV merge + sigmoid output gate (+ fused half dXH)
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGQAMergeGateDev];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitM offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitL offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitO offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutGate offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dAttn offset:0 atIndex:4];
            [enc setBytes:&hd length:4 atIndex:5];
            [enc setBytes:&splits length:4 atIndex:6];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:7];
            [enc setBytes:&e->useTuned length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nQ, 1, 1) threadsPerThreadgroup:MTLSizeMake(e->kudaDecode ? 32 : (NSUInteger)hd, 1, 1)];
            gm_barrier(enc, e);

            // o_proj GEMV (zero-TG dual-row, dXH populated by merge_gate!)
            if (e->useTuned) {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGEMVH];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->o.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->o.scales offset:0 atIndex:1];
                [enc setBytes:&l->o.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutH offset:0 atIndex:4];
                [enc setBytes:&H length:4 atIndex:5];
                [enc setBytes:&Q length:4 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)H + gRows - 1) / gRows, 1, 1) threadsPerThreadgroup:MTLSizeMake(gThr, 1, 1)];
            } else {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGEMV];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->o.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->o.scales offset:0 atIndex:1];
                [enc setBytes:&l->o.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dAttn offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutH offset:0 atIndex:4];
                [enc setBytes:&H length:4 atIndex:5];
                [enc setBytes:&Q length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((H + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            gm_barrier(enc, e);

            // postAttnNorm + residual + preFFNNorm (+ fused half dXH)
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pPostAddPrenorm];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutH offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->postAttnNorm offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dX offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->preFFNNorm offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dNorm offset:0 atIndex:4];
            [enc setBytes:&H length:4 atIndex:5];
            [enc setBytes:&postEps length:4 atIndex:6];
            [enc setBytes:&preEps length:4 atIndex:7];
            [enc setBytes:&one length:4 atIndex:8];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:9];
            [enc setBytes:&e->useTuned length:4 atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            gm_barrier(enc, e);

            // Fused Gate+Up+SwiGLU GEMV (zero-TG dual-row, emits half dActH!)
            if (e->useTuned) {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGateUpSwiGLUGEMVH];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpGate.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpGate.scales offset:0 atIndex:1];
                [enc setBytes:&l->mlpGate.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpUp.codes offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpUp.scales offset:0 atIndex:4];
                [enc setBytes:&l->mlpUp.scale2 length:4 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dAct offset:0 atIndex:7];
                [enc setBytes:&I length:4 atIndex:8];
                [enc setBytes:&H length:4 atIndex:9];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:10];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dActH offset:0 atIndex:11];
                [enc setBytes:&one length:4 atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)I + gRows - 1) / gRows, 1, 1) threadsPerThreadgroup:MTLSizeMake(gThr, 1, 1)];
            } else {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGateUpSwiGLUGEMV];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpGate.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpGate.scales offset:0 atIndex:1];
                [enc setBytes:&l->mlpGate.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpUp.codes offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpUp.scales offset:0 atIndex:4];
                [enc setBytes:&l->mlpUp.scale2 length:4 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dNorm offset:0 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dAct offset:0 atIndex:7];
                [enc setBytes:&I length:4 atIndex:8];
                [enc setBytes:&H length:4 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((I + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            gm_barrier(enc, e);

            // mlpDown GEMV (reads dActH directly — zero race, zero f32_to_f16!)
            if (e->useTuned) {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGEMVH];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpDown.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpDown.scales offset:0 atIndex:1];
                [enc setBytes:&l->mlpDown.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dActH offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutH offset:0 atIndex:4];
                [enc setBytes:&H length:4 atIndex:5];
                [enc setBytes:&I length:4 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)H + gRows - 1) / gRows, 1, 1) threadsPerThreadgroup:MTLSizeMake(gThr, 1, 1)];
            } else {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGEMV];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpDown.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpDown.scales offset:0 atIndex:1];
                [enc setBytes:&l->mlpDown.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dAct offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutH offset:0 atIndex:4];
                [enc setBytes:&H length:4 atIndex:5];
                [enc setBytes:&I length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((H + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            gm_barrier(enc, e);

            // postFFNNorm + residual + next inputNorm (or finalNorm with addOne=0) (+ fused half dXH)
            void *nextW = (li + 1 < e->numLayers) ? e->layers[li + 1].inNorm : e->finalNorm;
            int nextAddOne = (li + 1 < e->numLayers) ? one : zero;
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pPostAddPrenorm];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutH offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->postFFNNorm offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dX offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)nextW offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dNorm offset:0 atIndex:4];
            [enc setBytes:&H length:4 atIndex:5];
            [enc setBytes:&postEps length:4 atIndex:6];
            [enc setBytes:&preEps length:4 atIndex:7];
            [enc setBytes:&nextAddOne length:4 atIndex:8];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:9];
            [enc setBytes:&e->useTuned length:4 atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            gm_barrier(enc, e);
            if (e->captureTaps && l->tapIndex) {
                enc = gm_capture_tap(e, cb, enc, l->tapIndex, e->dX, 1, err);
                if (!enc) return 1;
            }
        }

        if (greedy) {
            if (e->useTuned) {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pLMHeadS1H];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.scales offset:0 atIndex:1];
                [enc setBytes:&e->lmHead.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:3];
                [enc setBytes:&V length:4 atIndex:4];
                [enc setBytes:&H length:4 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxVals offset:0 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxIdx offset:0 atIndex:7];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)lmGrid, 1, 1) threadsPerThreadgroup:MTLSizeMake(gThr, 1, 1)];
            } else {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pLMHeadS1];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.scales offset:0 atIndex:1];
                [enc setBytes:&e->lmHead.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dNorm offset:0 atIndex:3];
                [enc setBytes:&V length:4 atIndex:4];
                [enc setBytes:&H length:4 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxVals offset:0 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxIdx offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)lmGrid, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            gm_barrier(enc, e);

            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pLMHeadS2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxVals offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxIdx offset:0 atIndex:1];
            [enc setBytes:&lmGrid length:4 atIndex:2];
            [enc setBytes:&outMult length:4 atIndex:3];
            [enc setBytes:&softcap length:4 atIndex:4];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBestID offset:0 atIndex:5];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBestVal offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        } else {
            gm_encode_logits(e, enc, 1);
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            *err = gm_dup_err("Metal decode command buffer failed", cb.error);
            return 1;
        }
        if (greedy) {
            *outBestID = *(int*)[(__bridge id<MTLBuffer>)e->dBestID contents];
        } else if (outLogits) {
            memcpy(outLogits, [(__bridge id<MTLBuffer>)e->dLMOut contents], (size_t)V * 4);
        }
        return 0;
    }
}

static void gm_preload_bx(EosGlimmerMetalEngine *e, const float *src, int B) {
    memcpy([(__bridge id<MTLBuffer>)e->dBX contents], src, (size_t)B * (size_t)e->hidden * sizeof(float));
    e->skipEmbed = 1;
}

// Normalize the embedding (post == NULL) or add a post-normalized projection
// to the residual stream. The final readout has its own RMSNorm without +1.
static inline void gm_norm_pair(id<MTLComputeCommandEncoder> enc, EosGlimmerMetalEngine *e,
                                int B, void *post, void *next) {
    const int H = e->hidden, one = 1, zero = 0;
    const float preEps = e->preEps, postEps = e->postEps;
    if (e->pKudaNormPair && next) {
        const int embed = post == NULL;
        const float eps = embed ? preEps : postEps;
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pKudaNormPair];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutH offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)(post ? post : e->dNullW) offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBX offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)next offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBNorm offset:0 atIndex:4];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:5];
        [enc setBytes:&eps length:4 atIndex:6];
        [enc setBytes:&preEps length:4 atIndex:7];
        [enc setBytes:&embed length:4 atIndex:8];
        [enc setBytes:&e->useTuned length:4 atIndex:9];
        [enc setBytes:&H length:4 atIndex:10];
        [enc setBytes:&one length:4 atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(1, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        gm_barrier(enc, e);
        return;
    }
    if (post) {
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pPostAddBatch];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutH offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)post offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBX offset:0 atIndex:2];
        [enc setBytes:&H length:4 atIndex:3];
        [enc setBytes:&postEps length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        gm_barrier(enc, e);
    } else {
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pRMSNormBatch];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBX offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dNullW offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBX offset:0 atIndex:2];
        [enc setBytes:&H length:4 atIndex:3];
        [enc setBytes:&preEps length:4 atIndex:4];
        [enc setBytes:&zero length:4 atIndex:5];
        [enc setBytes:&zero length:4 atIndex:6];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:7];
        [enc setBytes:&zero length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(1, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        gm_barrier(enc, e);
    }
    if (next) {
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pRMSNormBatch];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBX offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)next offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBNorm offset:0 atIndex:2];
        [enc setBytes:&H length:4 atIndex:3];
        [enc setBytes:&preEps length:4 atIndex:4];
        [enc setBytes:&one length:4 atIndex:5];
        [enc setBytes:&one length:4 atIndex:6];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:7];
        [enc setBytes:&e->useTuned length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(1, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        gm_barrier(enc, e);
    }
}

// Prefill may skip the output head. Verification produces one prediction per row.
// When slotIdx >= 0, reads/writes that disjoint KV slot partition.
enum { gmHeadNone = 0, gmHeadAll = 1, gmHeadLast = 2 };

static int gm_verify_batch_slot(EosGlimmerMetalEngine *e, int slotIdx, int basePos, const int *tokens, int B,
                                int runLMHead, int *outBestIDs, char **err) {
    @autoreleasepool {
        if (B < 1 || B > gmMaxPrefill || (B > gmMaxVerify && (runLMHead == gmHeadAll || !e->useTuned))) {
            *err = gm_dup_msg("unsupported Metal prefill or verification batch");
            return 1;
        }
        if (slotIdx >= 0 && slotIdx >= e->maxBatchSlots) {
            *err = gm_dup_msg("Metal KV slot index out of range");
            return 1;
        }
        int *vs = (int*)[(__bridge id<MTLBuffer>)e->dVerifyState contents];
        vs[0] = basePos;
        vs[1] = B;
        int *tids = (int*)[(__bridge id<MTLBuffer>)e->dTokenIDs contents];
        memcpy(tids, tokens, (size_t)B * sizeof(int));

        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)e->queue;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) {
            *err = gm_dup_msg("computeCommandEncoder(verify) failed");
            return 1;
        }

        const int H = e->hidden, I = e->inter, Q = e->qDim, KV = e->kvDim, V = e->vocab;
        const int nQ = e->nQ, nKV = e->nKV, hd = e->headDim;
        const int one = 1, zero = 0, bArgGrid = 1024;
        const int sw = e->slidingWindow;
        const float preEps = e->preEps, attnScale = e->attnScale;
        const int effSlot = (slotIdx >= 0) ? slotIdx : 0;

        NSUInteger gemmTiles, gateUpTiles, qkvRowDiv, gemmRowDiv, guRowDiv, bThreads;
        void *gemm, *qkv, *gateUp, *lmHeadFused;
        gm_pick_batch_kernels(e, B, &gemm, &qkv, &gateUp, &lmHeadFused, &gemmRowDiv, &qkvRowDiv, &guRowDiv, &gemmTiles, &gateUpTiles, &bThreads);

        // Direct GPU batched embed lookup (skipped when caller preloaded override rows into dBX).
        if (e->skipEmbed) {
            e->skipEmbed = 0;
        } else {
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pEmbedDequantBatch];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->embed.codes offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->embed.scales offset:0 atIndex:1];
            [enc setBytes:&e->embed.scale2 length:4 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dTokenIDs offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBX offset:0 atIndex:4];
            [enc setBytes:&H length:4 atIndex:5];
            [enc setBytes:&B length:4 atIndex:6];
            NSUInteger groups = (NSUInteger)(H >> 4);
            [enc dispatchThreadgroups:MTLSizeMake((groups + 63) / 64, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            gm_barrier(enc, e);
        }

        // Weightless embed RMSNorm.
        gm_norm_pair(enc, e, B, NULL, e->layers[0].inNorm);

        for (int li = 0; li < e->numLayers; ++li) {
            EosGlimmerMetalLayer *l = &e->layers[li];
            const int maxSlots = (slotIdx >= 0) ? (l->isSliding ? e->slotCapSlide : e->slotCapFull)
                                                : (l->isSliding ? e->slotCapSlide : l->slots);

            if (e->useTuned) {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)qkv];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->q.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->q.scales offset:0 atIndex:1];
                [enc setBytes:&l->q.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->k.codes offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->k.scales offset:0 atIndex:4];
                [enc setBytes:&l->k.scale2 length:4 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->v.codes offset:0 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->v.scales offset:0 atIndex:7];
                [enc setBytes:&l->v.scale2 length:4 atIndex:8];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->gate.codes offset:0 atIndex:9];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->gate.scales offset:0 atIndex:10];
                [enc setBytes:&l->gate.scale2 length:4 atIndex:11];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:12];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:13];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutK offset:0 atIndex:14];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutV offset:0 atIndex:15];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutGate offset:0 atIndex:16];
                [enc setBytes:&Q length:4 atIndex:17];
                [enc setBytes:&KV length:4 atIndex:18];
                [enc setBytes:&H length:4 atIndex:19];
                [enc setBytes:&B length:4 atIndex:20];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:21];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)(2 * Q + 2 * KV) + qkvRowDiv - 1) / qkvRowDiv, gemmTiles, 1) threadsPerThreadgroup:MTLSizeMake(bThreads, 1, 1)];
            } else {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pQKVGateB8];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->q.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->q.scales offset:0 atIndex:1];
                [enc setBytes:&l->q.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->k.codes offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->k.scales offset:0 atIndex:4];
                [enc setBytes:&l->k.scale2 length:4 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->v.codes offset:0 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->v.scales offset:0 atIndex:7];
                [enc setBytes:&l->v.scale2 length:4 atIndex:8];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->gate.codes offset:0 atIndex:9];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->gate.scales offset:0 atIndex:10];
                [enc setBytes:&l->gate.scale2 length:4 atIndex:11];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBNorm offset:0 atIndex:12];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:13];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutK offset:0 atIndex:14];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutV offset:0 atIndex:15];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutGate offset:0 atIndex:16];
                [enc setBytes:&Q length:4 atIndex:17];
                [enc setBytes:&KV length:4 atIndex:18];
                [enc setBytes:&H length:4 atIndex:19];
                [enc setBytes:&B length:4 atIndex:20];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((2 * Q + 2 * KV + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            gm_barrier(enc, e);

            gm_append_kv_slot(enc, e, l, B, slotIdx);
            // A cache-only slot chunk ends at the final KV write. DFlash
            // may still need the final layer's residual for its context.
            if (slotIdx >= 0 && e->kudaDecode && !runLMHead && !e->captureTaps && li + 1 == e->numLayers) break;

            const int useFA2 = (e->useFA2 && B >= 8);
            void *attnPSO = useFA2
                ? (l->isQ4KV ? e->pGQAPrefillFA2Q4BatchDev : e->pGQAPrefillFA2BatchDev)
                : (l->isQ4KV ? e->pGQAPrefillQ4BatchDev : e->pGQAPrefillBatchDev);
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)attnPSO];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutGate offset:0 atIndex:1];
            const size_t fullBaseRow = (!l->isSliding && slotIdx >= 0 && e->fullSlotBaseRow >= 0)
                ? (size_t)e->fullSlotBaseRow
                : (size_t)effSlot * (size_t)maxSlots;
            if (l->isQ4KV) {
                NSUInteger cOff = (NSUInteger)(fullBaseRow * (size_t)nKV * 64);
                NSUInteger sOff = (NSUInteger)(fullBaseRow * (size_t)nKV * 8 * sizeof(uint16_t));
                [enc setBuffer:(__bridge id<MTLBuffer>)l->kCodes offset:cOff atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->kScales offset:sOff atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->vCodes offset:cOff atIndex:4];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->vScales offset:sOff atIndex:5];
            } else {
                NSUInteger kvOff = (NSUInteger)(fullBaseRow * (size_t)KV * 2);
                [enc setBuffer:(__bridge id<MTLBuffer>)l->kCache offset:kvOff atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->vCache offset:kvOff atIndex:3];
                [enc setBytes:&l->isSliding length:4 atIndex:10];
                [enc setBytes:&sw length:4 atIndex:11];
            }
            const NSUInteger extra = l->isQ4KV ? 2 : 0;
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAttn offset:0 atIndex:4+extra];
            [enc setBytes:&nQ length:4 atIndex:5+extra];
            [enc setBytes:&nKV length:4 atIndex:6+extra];
            [enc setBytes:&hd length:4 atIndex:7+extra];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dVerifyState offset:0 atIndex:8+extra];
            [enc setBytes:&maxSlots length:4 atIndex:9+extra];
            [enc setBytes:&attnScale length:4 atIndex:12];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:13];
            [enc setBytes:&e->useTuned length:4 atIndex:14];
            if (useFA2) {
                int G = nQ / nKV;
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nKV, (NSUInteger)((B * G + 15) / 16), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nQ, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            gm_barrier(enc, e);

            if (e->useTuned) {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)gemm];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->o.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->o.scales offset:0 atIndex:1];
                [enc setBytes:&l->o.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutH offset:0 atIndex:4];
                [enc setBytes:&H length:4 atIndex:5];
                [enc setBytes:&Q length:4 atIndex:6];
                [enc setBytes:&B length:4 atIndex:7];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)H + gemmRowDiv - 1) / gemmRowDiv, gemmTiles, 1) threadsPerThreadgroup:MTLSizeMake(bThreads, 1, 1)];
            } else {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGEMMB8];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->o.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->o.scales offset:0 atIndex:1];
                [enc setBytes:&l->o.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAttn offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutH offset:0 atIndex:4];
                [enc setBytes:&H length:4 atIndex:5];
                [enc setBytes:&Q length:4 atIndex:6];
                [enc setBytes:&B length:4 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((H + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            gm_barrier(enc, e);

            gm_norm_pair(enc, e, B, l->postAttnNorm, l->preFFNNorm);

            if (e->useTuned) {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)gateUp];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpGate.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpGate.scales offset:0 atIndex:1];
                [enc setBytes:&l->mlpGate.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpUp.codes offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpUp.scales offset:0 atIndex:4];
                [enc setBytes:&l->mlpUp.scale2 length:4 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAct offset:0 atIndex:7];
                [enc setBytes:&I length:4 atIndex:8];
                [enc setBytes:&H length:4 atIndex:9];
                [enc setBytes:&B length:4 atIndex:10];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:11];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dActH offset:0 atIndex:12];
                [enc setBytes:&one length:4 atIndex:13];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)I + guRowDiv - 1) / guRowDiv, gateUpTiles, 1) threadsPerThreadgroup:MTLSizeMake(bThreads, 1, 1)];
            } else {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGateUpSwiGLUB8];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpGate.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpGate.scales offset:0 atIndex:1];
                [enc setBytes:&l->mlpGate.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpUp.codes offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpUp.scales offset:0 atIndex:4];
                [enc setBytes:&l->mlpUp.scale2 length:4 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBNorm offset:0 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAct offset:0 atIndex:7];
                [enc setBytes:&I length:4 atIndex:8];
                [enc setBytes:&H length:4 atIndex:9];
                [enc setBytes:&B length:4 atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((I + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            gm_barrier(enc, e);

            if (e->useTuned) {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)gemm];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpDown.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpDown.scales offset:0 atIndex:1];
                [enc setBytes:&l->mlpDown.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dActH offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutH offset:0 atIndex:4];
                [enc setBytes:&H length:4 atIndex:5];
                [enc setBytes:&I length:4 atIndex:6];
                [enc setBytes:&B length:4 atIndex:7];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)H + gemmRowDiv - 1) / gemmRowDiv, gemmTiles, 1) threadsPerThreadgroup:MTLSizeMake(bThreads, 1, 1)];
            } else {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGEMMB8];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpDown.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpDown.scales offset:0 atIndex:1];
                [enc setBytes:&l->mlpDown.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAct offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutH offset:0 atIndex:4];
                [enc setBytes:&H length:4 atIndex:5];
                [enc setBytes:&I length:4 atIndex:6];
                [enc setBytes:&B length:4 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((H + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            gm_barrier(enc, e);

            gm_norm_pair(enc, e, B, l->postFFNNorm,
                         li + 1 < e->numLayers ? e->layers[li + 1].inNorm : NULL);
            if (e->captureTaps && l->tapIndex) {
                enc = gm_capture_tap(e, cb, enc, l->tapIndex, e->dBX, B, err);
                if (!enc) return 1;
            }
        }

        if (runLMHead) {
            // Final prefill needs just one prediction. Keep the residuals and
            // captured taps in place, then bind the last row directly.
            NSUInteger offset = 0;
            if (runLMHead == gmHeadLast) {
                offset = (NSUInteger)(B - 1) * H * sizeof(float);
                B = 1;
                gm_pick_batch_kernels(e, B, &gemm, &qkv, &gateUp, &lmHeadFused,
                    &gemmRowDiv, &qkvRowDiv, &guRowDiv, &gemmTiles, &gateUpTiles, &bThreads);
            }
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pRMSNormBatch];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBX offset:offset atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->finalNorm offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBNorm offset:0 atIndex:2];
            [enc setBytes:&H length:4 atIndex:3];
            [enc setBytes:&preEps length:4 atIndex:4];
            [enc setBytes:&one length:4 atIndex:5];
            [enc setBytes:&zero length:4 atIndex:6];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:7];
            [enc setBytes:&e->useTuned length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(1, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            gm_barrier(enc, e);

            if (e->useTuned && B <= 8 && lmHeadFused != NULL && (lmHeadFused != e->pLMHeadArgmaxB8MMA || (V % 64 == 0))) {
                NSUInteger lmThr = (lmHeadFused == e->pLMHeadArgmaxB8MMA) ? 128 : bThreads;
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)lmHeadFused];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.scales offset:0 atIndex:1];
                [enc setBytes:&e->lmHead.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:3];
                [enc setBytes:&V length:4 atIndex:4];
                [enc setBytes:&H length:4 atIndex:5];
                [enc setBytes:&B length:4 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Vals offset:0 atIndex:7];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Idx offset:0 atIndex:8];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)bArgGrid, 1, 1) threadsPerThreadgroup:MTLSizeMake(lmThr, 1, 1)];
            } else {
                if (e->useTuned) {
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)gemm];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.codes offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.scales offset:0 atIndex:1];
                    [enc setBytes:&e->lmHead.scale2 length:4 atIndex:2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:3];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBLMOut offset:0 atIndex:4];
                    [enc setBytes:&V length:4 atIndex:5];
                    [enc setBytes:&H length:4 atIndex:6];
                    [enc setBytes:&B length:4 atIndex:7];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)V + gemmRowDiv - 1) / gemmRowDiv, gemmTiles, 1) threadsPerThreadgroup:MTLSizeMake(bThreads, 1, 1)];
                } else {
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGEMMB8];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.codes offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.scales offset:0 atIndex:1];
                    [enc setBytes:&e->lmHead.scale2 length:4 atIndex:2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBNorm offset:0 atIndex:3];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBLMOut offset:0 atIndex:4];
                    [enc setBytes:&V length:4 atIndex:5];
                    [enc setBytes:&H length:4 atIndex:6];
                    [enc setBytes:&B length:4 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((V + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                gm_barrier(enc, e);

                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pArgmaxBatchS1];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBLMOut offset:0 atIndex:0];
                [enc setBytes:&V length:4 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Vals offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Idx offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)bArgGrid, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            gm_barrier(enc, e);

            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pArgmaxBatchS2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Vals offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Idx offset:0 atIndex:1];
            [enc setBytes:&bArgGrid length:4 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBestIDs offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            *err = gm_dup_err("Metal verify batch failed", cb.error);
            return 1;
        }
        if (runLMHead && outBestIDs) {
            memcpy(outBestIDs, [(__bridge id<MTLBuffer>)e->dBestIDs contents], (size_t)B * sizeof(int));
        }
        return 0;
    }
}

static int gm_verify_batch(EosGlimmerMetalEngine *e, int basePos, const int *tokens, int B,
                           int runLMHead, int *outBestIDs, char **err) {
    return gm_verify_batch_slot(e, -1, basePos, tokens, B, runLMHead, outBestIDs, err);
}

// Large mixed batches include both single-token decode and prompt rows.
// Each tile gets its slot and absolute position from the existing append metadata.
static int gm_mixed_flash(EosGlimmerMetalEngine *e, int batch) {
    return e->pKudaFlashSlots && e->useTuned && batch > gmMaxVerify;
}

static void gm_flash_slots(id<MTLComputeCommandEncoder> enc, EosGlimmerMetalEngine *e,
                           EosGlimmerMetalLayer *l, int B, int slotCap, int paged) {
    int config[4] = {e->nKV, slotCap, l->isSliding ? e->slidingWindow : slotCap,
                     paged ? e->maxBlocksPerSlot : 0};
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)(l->isQ4KV ? e->pKudaFlashQ4Slots : e->pKudaFlashSlots)];
    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutGate offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)(l->isQ4KV ? l->kCodes : l->kCache) offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)(l->isQ4KV ? l->vCodes : l->vCache) offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAttn offset:0 atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)e->dSlotMeta offset:0 atIndex:6];
    // The nonpaged specialization ignores the table binding.
    [enc setBuffer:(__bridge id<MTLBuffer>)(paged ? e->dBlockTable : e->dSlotMeta) offset:0 atIndex:7];
    [enc setBytes:config length:sizeof(config) atIndex:8];
    [enc setBytes:&e->attnScale length:4 atIndex:9];
    if (l->isQ4KV) {
        [enc setBuffer:(__bridge id<MTLBuffer>)l->kScales offset:0 atIndex:10];
        [enc setBuffer:(__bridge id<MTLBuffer>)l->vScales offset:0 atIndex:11];
    }
    // Both slot kernels require one 128-thread group per (KV head, token).
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)e->nKV, (NSUInteger)B, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

// Advances 1..gmMaxPrefill arbitrary (slot, pos, tokenID) rows in one Metal 4 command buffer,
// optionally evaluating greedy LM-head argmax only for the row indices in logitRows.
static int gm_step_slots_mixed_impl(EosGlimmerMetalEngine *e, const int *slots, const int *positions,
                                    const int *tokens, int B,
                                    const int *logitRows, int numLogitRows,
                                    int *outBestIDs,
                                    double *outGpuMs, double *outWallMs, char **err) {
    @autoreleasepool {
        CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
        if (B < 1 || B > gmMaxPrefill || (B > 8 && !e->useTuned)) {
            *err = gm_dup_msg("unsupported Metal mixed batch size");
            return 1;
        }
        if (numLogitRows < 0 || numLogitRows > gmMaxVerify) {
            *err = gm_dup_msg("unsupported Metal logitRows count");
            return 1;
        }
        for (int i = 0; i < numLogitRows; ++i) {
            if (!logitRows || logitRows[i] < 0 || logitRows[i] >= B) {
                *err = gm_dup_msg("Metal logitRows index out of range");
                return 1;
            }
        }
        int *meta = (int*)[(__bridge id<MTLBuffer>)e->dSlotMeta contents];
        for (int b = 0; b < B; ++b) {
            if (slots[b] < 0 || slots[b] >= e->maxBatchSlots || positions[b] < 0) {
                *err = gm_dup_msg("invalid Metal slot index or position");
                return 1;
            }
            meta[b * 2 + 0] = slots[b];
            meta[b * 2 + 1] = positions[b];
        }
        int *tids = (int*)[(__bridge id<MTLBuffer>)e->dTokenIDs contents];
        memcpy(tids, tokens, (size_t)B * sizeof(int));

        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)e->queue;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) {
            *err = gm_dup_msg("computeCommandEncoder(step_slots_mixed) failed");
            return 1;
        }

        const int H = e->hidden, I = e->inter, Q = e->qDim, KV = e->kvDim, V = e->vocab;
        const int nQ = e->nQ, nKV = e->nKV, hd = e->headDim;
        const int one = 1, zero = 0, bArgGrid = 1024;
        const int sw = e->slidingWindow;
        const float preEps = e->preEps, attnScale = e->attnScale;
        NSUInteger gemmTiles, gateUpTiles, qkvRowDiv, gemmRowDiv, guRowDiv, bThreads;
        void *gemm, *qkv, *gateUp, *lmHeadFused;
        gm_pick_batch_kernels(e, B, &gemm, &qkv, &gateUp, &lmHeadFused, &gemmRowDiv, &qkvRowDiv, &guRowDiv, &gemmTiles, &gateUpTiles, &bThreads);

        // Batched embed lookup (skipped when caller preloaded override rows into dBX).
        if (e->skipEmbed) {
            e->skipEmbed = 0;
        } else {
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pEmbedDequantBatch];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->embed.codes offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->embed.scales offset:0 atIndex:1];
            [enc setBytes:&e->embed.scale2 length:4 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dTokenIDs offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBX offset:0 atIndex:4];
            [enc setBytes:&H length:4 atIndex:5];
            [enc setBytes:&B length:4 atIndex:6];
            NSUInteger groups = (NSUInteger)(H >> 4);
            [enc dispatchThreadgroups:MTLSizeMake((groups + 63) / 64, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            gm_barrier(enc, e);
        }

        // Weightless embed RMSNorm.
        gm_norm_pair(enc, e, B, NULL, e->layers[0].inNorm);

        for (int li = 0; li < e->numLayers; ++li) {
            EosGlimmerMetalLayer *l = &e->layers[li];
            const int slotCap = l->isSliding ? e->slotCapSlide : e->slotCapFull;

            if (e->useTuned) {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)qkv];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->q.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->q.scales offset:0 atIndex:1];
                [enc setBytes:&l->q.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->k.codes offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->k.scales offset:0 atIndex:4];
                [enc setBytes:&l->k.scale2 length:4 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->v.codes offset:0 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->v.scales offset:0 atIndex:7];
                [enc setBytes:&l->v.scale2 length:4 atIndex:8];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->gate.codes offset:0 atIndex:9];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->gate.scales offset:0 atIndex:10];
                [enc setBytes:&l->gate.scale2 length:4 atIndex:11];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:12];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:13];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutK offset:0 atIndex:14];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutV offset:0 atIndex:15];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutGate offset:0 atIndex:16];
                [enc setBytes:&Q length:4 atIndex:17];
                [enc setBytes:&KV length:4 atIndex:18];
                [enc setBytes:&H length:4 atIndex:19];
                [enc setBytes:&B length:4 atIndex:20];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:21];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)(2 * Q + 2 * KV) + qkvRowDiv - 1) / qkvRowDiv, gemmTiles, 1) threadsPerThreadgroup:MTLSizeMake(bThreads, 1, 1)];
            } else {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pQKVGateB8];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->q.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->q.scales offset:0 atIndex:1];
                [enc setBytes:&l->q.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->k.codes offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->k.scales offset:0 atIndex:4];
                [enc setBytes:&l->k.scale2 length:4 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->v.codes offset:0 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->v.scales offset:0 atIndex:7];
                [enc setBytes:&l->v.scale2 length:4 atIndex:8];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->gate.codes offset:0 atIndex:9];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->gate.scales offset:0 atIndex:10];
                [enc setBytes:&l->gate.scale2 length:4 atIndex:11];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBNorm offset:0 atIndex:12];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:13];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutK offset:0 atIndex:14];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutV offset:0 atIndex:15];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutGate offset:0 atIndex:16];
                [enc setBytes:&Q length:4 atIndex:17];
                [enc setBytes:&KV length:4 atIndex:18];
                [enc setBytes:&H length:4 atIndex:19];
                [enc setBytes:&B length:4 atIndex:20];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((2 * Q + 2 * KV + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            gm_barrier(enc, e);

            // Slot-indexed QK-norm + RoPE + KV append + GQA decode with sigmoid gate.
            int maxActiveLen = 0;
            for (int b = 0; b < B; ++b) {
                int sLen = positions[b] + 1;
                int cap = l->isSliding ? (sw < slotCap ? sw : slotCap) : slotCap;
                int act = sLen < cap ? sLen : cap;
                if (act > maxActiveLen) maxActiveLen = act;
            }
            // Kuda walks contiguous spans. On a 32-head M4 Pro, eight
            // partitions pay off earlier for a few slots. More slots already
            // supply parallelism, so avoid the merge on short contexts.
            int minLen = e->slotSplitMinLen;
            int parts = e->slotSplits;
            // Q4 full-attention layers can amplify a change in reduction
            // order in earlier FP16 sliding layers. Preserve the original
            // partition schedule for the entire mixed-cache model.
            if (e->kudaDecode && e->fullKVBits == 16 && nQ == 32 && nKV == 2 && B <= 8 && parts == 32) {
                minLen = B <= 4 ? 64 : 128;
                parts = maxActiveLen < 320 || (B > 4 && maxActiveLen < 1024) ? 8 : 16;
            }
            const int useSplitK = B <= gmMaxVerify && maxActiveLen >= minLen && parts > 1;
            const int splits = parts > 32 ? 32 : parts;
            const int usePaged = (e->usePagedKV && !l->isSliding && e->dBlockTable != NULL && e->maxBlocksPerSlot > 0);
            const int maxBPS = e->maxBlocksPerSlot;
            if (l->isQ4KV) {
                if (usePaged) {
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pQKNormRoPEQ4Paged];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutK offset:0 atIndex:1];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutV offset:0 atIndex:2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->kCodes offset:0 atIndex:3];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->kScales offset:0 atIndex:4];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->vCodes offset:0 atIndex:5];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->vScales offset:0 atIndex:6];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->ropeTable offset:0 atIndex:7];
                    [enc setBytes:&e->maxRoPEPos length:4 atIndex:8];
                    [enc setBytes:&nQ length:4 atIndex:9];
                    [enc setBytes:&nKV length:4 atIndex:10];
                    [enc setBytes:&hd length:4 atIndex:11];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dSlotMeta offset:0 atIndex:12];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBlockTable offset:0 atIndex:13];
                    [enc setBytes:&l->ropeTheta length:4 atIndex:14];
                    [enc setBytes:&e->qkScale length:4 atIndex:15];
                    [enc setBytes:&preEps length:4 atIndex:16];
                    [enc setBytes:&maxBPS length:4 atIndex:17];
                } else {
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pQKNormRoPEQ4Slots];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutK offset:0 atIndex:1];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutV offset:0 atIndex:2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->kCodes offset:0 atIndex:3];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->kScales offset:0 atIndex:4];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->vCodes offset:0 atIndex:5];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->vScales offset:0 atIndex:6];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->ropeTable offset:0 atIndex:7];
                    [enc setBytes:&e->maxRoPEPos length:4 atIndex:8];
                    [enc setBytes:&nQ length:4 atIndex:9];
                    [enc setBytes:&nKV length:4 atIndex:10];
                    [enc setBytes:&hd length:4 atIndex:11];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dSlotMeta offset:0 atIndex:12];
                    [enc setBytes:&slotCap length:4 atIndex:13];
                    [enc setBytes:&l->ropeTheta length:4 atIndex:14];
                    [enc setBytes:&e->qkScale length:4 atIndex:15];
                    [enc setBytes:&preEps length:4 atIndex:16];
                }
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(nQ + nKV), (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                gm_barrier(enc, e);

                if (gm_mixed_flash(e, B)) {
                    gm_flash_slots(enc, e, l, B, slotCap, usePaged);
                } else if (useSplitK) {
                    if (usePaged) {
                        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGQADecodeSplitQ4Paged];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:0];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->kCodes offset:0 atIndex:1];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->kScales offset:0 atIndex:2];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->vCodes offset:0 atIndex:3];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->vScales offset:0 atIndex:4];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitM offset:0 atIndex:5];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitL offset:0 atIndex:6];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitO offset:0 atIndex:7];
                        [enc setBytes:&nQ length:4 atIndex:8];
                        [enc setBytes:&nKV length:4 atIndex:9];
                        [enc setBytes:&hd length:4 atIndex:10];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSlotMeta offset:0 atIndex:11];
                        [enc setBytes:&splits length:4 atIndex:12];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBlockTable offset:0 atIndex:13];
                        [enc setBytes:&attnScale length:4 atIndex:14];
                        [enc setBytes:&maxBPS length:4 atIndex:15];
                    } else {
                        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGQADecodeSplitQ4Slots];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:0];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->kCodes offset:0 atIndex:1];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->kScales offset:0 atIndex:2];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->vCodes offset:0 atIndex:3];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->vScales offset:0 atIndex:4];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitM offset:0 atIndex:5];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitL offset:0 atIndex:6];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitO offset:0 atIndex:7];
                        [enc setBytes:&nQ length:4 atIndex:8];
                        [enc setBytes:&nKV length:4 atIndex:9];
                        [enc setBytes:&hd length:4 atIndex:10];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSlotMeta offset:0 atIndex:11];
                        [enc setBytes:&splits length:4 atIndex:12];
                        [enc setBytes:&slotCap length:4 atIndex:13];
                        [enc setBytes:&attnScale length:4 atIndex:14];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)splits, (NSUInteger)((nQ + 3) / 4), (NSUInteger)B) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    gm_barrier(enc, e);

                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGQADecodeMergeGateSlots];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitM offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitL offset:0 atIndex:1];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitO offset:0 atIndex:2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutGate offset:0 atIndex:3];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAttn offset:0 atIndex:4];
                    [enc setBytes:&nQ length:4 atIndex:5];
                    [enc setBytes:&hd length:4 atIndex:6];
                    [enc setBytes:&splits length:4 atIndex:7];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:8];
                    [enc setBytes:&e->useTuned length:4 atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nQ, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(e->kudaDecode ? 32 : (NSUInteger)hd, 1, 1)];
                } else {
                    if (usePaged) {
                        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGQADecodeGateQ4Paged];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:0];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutGate offset:0 atIndex:1];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->kCodes offset:0 atIndex:2];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->kScales offset:0 atIndex:3];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->vCodes offset:0 atIndex:4];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->vScales offset:0 atIndex:5];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAttn offset:0 atIndex:6];
                        [enc setBytes:&nQ length:4 atIndex:7];
                        [enc setBytes:&nKV length:4 atIndex:8];
                        [enc setBytes:&hd length:4 atIndex:9];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSlotMeta offset:0 atIndex:10];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBlockTable offset:0 atIndex:11];
                        [enc setBytes:&attnScale length:4 atIndex:12];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:13];
                        [enc setBytes:&e->useTuned length:4 atIndex:14];
                        [enc setBytes:&maxBPS length:4 atIndex:15];
                    } else {
                        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGQADecodeGateQ4Slots];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:0];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutGate offset:0 atIndex:1];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->kCodes offset:0 atIndex:2];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->kScales offset:0 atIndex:3];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->vCodes offset:0 atIndex:4];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->vScales offset:0 atIndex:5];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAttn offset:0 atIndex:6];
                        [enc setBytes:&nQ length:4 atIndex:7];
                        [enc setBytes:&nKV length:4 atIndex:8];
                        [enc setBytes:&hd length:4 atIndex:9];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSlotMeta offset:0 atIndex:10];
                        [enc setBytes:&slotCap length:4 atIndex:11];
                        [enc setBytes:&attnScale length:4 atIndex:12];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:13];
                        [enc setBytes:&e->useTuned length:4 atIndex:14];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nQ, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
            } else {
                if (usePaged) {
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pQKNormRoPEPaged];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutK offset:0 atIndex:1];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutV offset:0 atIndex:2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->kCache offset:0 atIndex:3];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->vCache offset:0 atIndex:4];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->ropeTable offset:0 atIndex:5];
                    [enc setBytes:&e->maxRoPEPos length:4 atIndex:6];
                    [enc setBytes:&nQ length:4 atIndex:7];
                    [enc setBytes:&nKV length:4 atIndex:8];
                    [enc setBytes:&hd length:4 atIndex:9];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dSlotMeta offset:0 atIndex:10];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBlockTable offset:0 atIndex:11];
                    [enc setBytes:&l->ropeTheta length:4 atIndex:12];
                    [enc setBytes:&e->qkScale length:4 atIndex:13];
                    [enc setBytes:&preEps length:4 atIndex:14];
                    [enc setBytes:&maxBPS length:4 atIndex:15];
                } else {
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pQKNormRoPESlots];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutK offset:0 atIndex:1];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutV offset:0 atIndex:2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->kCache offset:0 atIndex:3];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->vCache offset:0 atIndex:4];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->ropeTable offset:0 atIndex:5];
                    [enc setBytes:&e->maxRoPEPos length:4 atIndex:6];
                    [enc setBytes:&nQ length:4 atIndex:7];
                    [enc setBytes:&nKV length:4 atIndex:8];
                    [enc setBytes:&hd length:4 atIndex:9];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dSlotMeta offset:0 atIndex:10];
                    [enc setBytes:&slotCap length:4 atIndex:11];
                    [enc setBytes:&l->ropeTheta length:4 atIndex:12];
                    [enc setBytes:&e->qkScale length:4 atIndex:13];
                    [enc setBytes:&preEps length:4 atIndex:14];
                }
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(nQ + nKV), (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                gm_barrier(enc, e);

                if (gm_mixed_flash(e, B)) {
                    gm_flash_slots(enc, e, l, B, slotCap, usePaged);
                } else if (useSplitK) {
                    if (usePaged) {
                        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGQADecodeSplitPaged];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:0];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->kCache offset:0 atIndex:1];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->vCache offset:0 atIndex:2];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitM offset:0 atIndex:3];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitL offset:0 atIndex:4];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitO offset:0 atIndex:5];
                        [enc setBytes:&nQ length:4 atIndex:6];
                        [enc setBytes:&nKV length:4 atIndex:7];
                        [enc setBytes:&hd length:4 atIndex:8];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSlotMeta offset:0 atIndex:9];
                        [enc setBytes:&splits length:4 atIndex:10];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBlockTable offset:0 atIndex:11];
                        [enc setBytes:&l->isSliding length:4 atIndex:12];
                        [enc setBytes:&sw length:4 atIndex:13];
                        [enc setBytes:&attnScale length:4 atIndex:14];
                        [enc setBytes:&maxBPS length:4 atIndex:15];
                    } else {
                        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGQADecodeSplitSlots];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:0];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->kCache offset:0 atIndex:1];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->vCache offset:0 atIndex:2];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitM offset:0 atIndex:3];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitL offset:0 atIndex:4];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitO offset:0 atIndex:5];
                        [enc setBytes:&nQ length:4 atIndex:6];
                        [enc setBytes:&nKV length:4 atIndex:7];
                        [enc setBytes:&hd length:4 atIndex:8];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSlotMeta offset:0 atIndex:9];
                        [enc setBytes:&splits length:4 atIndex:10];
                        [enc setBytes:&slotCap length:4 atIndex:11];
                        [enc setBytes:&l->isSliding length:4 atIndex:12];
                        [enc setBytes:&sw length:4 atIndex:13];
                        [enc setBytes:&attnScale length:4 atIndex:14];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)splits, (NSUInteger)((nQ + 3) / 4), (NSUInteger)B) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    gm_barrier(enc, e);

                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGQADecodeMergeGateSlots];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitM offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitL offset:0 atIndex:1];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitO offset:0 atIndex:2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutGate offset:0 atIndex:3];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAttn offset:0 atIndex:4];
                    [enc setBytes:&nQ length:4 atIndex:5];
                    [enc setBytes:&hd length:4 atIndex:6];
                    [enc setBytes:&splits length:4 atIndex:7];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:8];
                    [enc setBytes:&e->useTuned length:4 atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nQ, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(e->kudaDecode ? 32 : (NSUInteger)hd, 1, 1)];
                } else {
                    if (usePaged) {
                        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGQADecodeGatePaged];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:0];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutGate offset:0 atIndex:1];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->kCache offset:0 atIndex:2];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->vCache offset:0 atIndex:3];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAttn offset:0 atIndex:4];
                        [enc setBytes:&nQ length:4 atIndex:5];
                        [enc setBytes:&nKV length:4 atIndex:6];
                        [enc setBytes:&hd length:4 atIndex:7];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSlotMeta offset:0 atIndex:8];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBlockTable offset:0 atIndex:9];
                        [enc setBytes:&l->isSliding length:4 atIndex:10];
                        [enc setBytes:&sw length:4 atIndex:11];
                        [enc setBytes:&attnScale length:4 atIndex:12];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:13];
                        [enc setBytes:&e->useTuned length:4 atIndex:14];
                        [enc setBytes:&maxBPS length:4 atIndex:15];
                    } else {
                        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGQADecodeGateSlots];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:0];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutGate offset:0 atIndex:1];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->kCache offset:0 atIndex:2];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->vCache offset:0 atIndex:3];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAttn offset:0 atIndex:4];
                        [enc setBytes:&nQ length:4 atIndex:5];
                        [enc setBytes:&nKV length:4 atIndex:6];
                        [enc setBytes:&hd length:4 atIndex:7];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSlotMeta offset:0 atIndex:8];
                        [enc setBytes:&slotCap length:4 atIndex:9];
                        [enc setBytes:&l->isSliding length:4 atIndex:10];
                        [enc setBytes:&sw length:4 atIndex:11];
                        [enc setBytes:&attnScale length:4 atIndex:12];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:13];
                        [enc setBytes:&e->useTuned length:4 atIndex:14];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nQ, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
            }
            gm_barrier(enc, e);

            if (e->useTuned) {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)gemm];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->o.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->o.scales offset:0 atIndex:1];
                [enc setBytes:&l->o.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutH offset:0 atIndex:4];
                [enc setBytes:&H length:4 atIndex:5];
                [enc setBytes:&Q length:4 atIndex:6];
                [enc setBytes:&B length:4 atIndex:7];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)H + gemmRowDiv - 1) / gemmRowDiv, gemmTiles, 1) threadsPerThreadgroup:MTLSizeMake(bThreads, 1, 1)];
            } else {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGEMMB8];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->o.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->o.scales offset:0 atIndex:1];
                [enc setBytes:&l->o.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAttn offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutH offset:0 atIndex:4];
                [enc setBytes:&H length:4 atIndex:5];
                [enc setBytes:&Q length:4 atIndex:6];
                [enc setBytes:&B length:4 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((H + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            gm_barrier(enc, e);

            gm_norm_pair(enc, e, B, l->postAttnNorm, l->preFFNNorm);

            if (e->useTuned) {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)gateUp];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpGate.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpGate.scales offset:0 atIndex:1];
                [enc setBytes:&l->mlpGate.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpUp.codes offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpUp.scales offset:0 atIndex:4];
                [enc setBytes:&l->mlpUp.scale2 length:4 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAct offset:0 atIndex:7];
                [enc setBytes:&I length:4 atIndex:8];
                [enc setBytes:&H length:4 atIndex:9];
                [enc setBytes:&B length:4 atIndex:10];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:11];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dActH offset:0 atIndex:12];
                [enc setBytes:&one length:4 atIndex:13];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)I + guRowDiv - 1) / guRowDiv, gateUpTiles, 1) threadsPerThreadgroup:MTLSizeMake(bThreads, 1, 1)];
            } else {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGateUpSwiGLUB8];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpGate.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpGate.scales offset:0 atIndex:1];
                [enc setBytes:&l->mlpGate.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpUp.codes offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpUp.scales offset:0 atIndex:4];
                [enc setBytes:&l->mlpUp.scale2 length:4 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBNorm offset:0 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAct offset:0 atIndex:7];
                [enc setBytes:&I length:4 atIndex:8];
                [enc setBytes:&H length:4 atIndex:9];
                [enc setBytes:&B length:4 atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((I + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            gm_barrier(enc, e);

            if (e->useTuned) {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)gemm];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpDown.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpDown.scales offset:0 atIndex:1];
                [enc setBytes:&l->mlpDown.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dActH offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutH offset:0 atIndex:4];
                [enc setBytes:&H length:4 atIndex:5];
                [enc setBytes:&I length:4 atIndex:6];
                [enc setBytes:&B length:4 atIndex:7];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)H + gemmRowDiv - 1) / gemmRowDiv, gemmTiles, 1) threadsPerThreadgroup:MTLSizeMake(bThreads, 1, 1)];
            } else {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGEMMB8];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpDown.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpDown.scales offset:0 atIndex:1];
                [enc setBytes:&l->mlpDown.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAct offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutH offset:0 atIndex:4];
                [enc setBytes:&H length:4 atIndex:5];
                [enc setBytes:&I length:4 atIndex:6];
                [enc setBytes:&B length:4 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((H + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            gm_barrier(enc, e);

            gm_norm_pair(enc, e, B, l->postFFNNorm,
                         li + 1 < e->numLayers ? e->layers[li + 1].inNorm : NULL);

            if (e->captureTaps && l->tapIndex) {
                enc = gm_capture_tap(e, cb, enc, l->tapIndex, e->dBX, B, err);
                if (!enc) return 1;
            }
        }

        // Sparse LM-head: skip completely when numLogitRows == 0; gather non-identity rows
        // into dBOutH so RMSNorm and LM-head run at batch size numLogitRows (not B).
        if (numLogitRows > 0) {
            int isIdentity = (numLogitRows == B);
            if (isIdentity) {
                for (int i = 0; i < numLogitRows; ++i) {
                    if (logitRows[i] != i) { isIdentity = 0; break; }
                }
            }
            void *lmSrc = e->dBX;
            if (!isIdentity) {
                int *lr = (int*)[(__bridge id<MTLBuffer>)e->dLogitRows contents];
                memcpy(lr, logitRows, (size_t)numLogitRows * sizeof(int));
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGatherRowsF32];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBX offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutH offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dLogitRows offset:0 atIndex:2];
                [enc setBytes:&H length:4 atIndex:3];
                [enc setBytes:&numLogitRows length:4 atIndex:4];
                NSUInteger gx = ((((NSUInteger)H + 3) / 4) + 63) / 64;
                [enc dispatchThreadgroups:MTLSizeMake(gx, (NSUInteger)numLogitRows, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                gm_barrier(enc, e);
                lmSrc = e->dBOutH;
            }

            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pRMSNormBatch];
            [enc setBuffer:(__bridge id<MTLBuffer>)lmSrc offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->finalNorm offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBNorm offset:0 atIndex:2];
            [enc setBytes:&H length:4 atIndex:3];
            [enc setBytes:&preEps length:4 atIndex:4];
            [enc setBytes:&one length:4 atIndex:5];
            [enc setBytes:&zero length:4 atIndex:6];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:7];
            [enc setBytes:&e->useTuned length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(1, (NSUInteger)numLogitRows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            gm_barrier(enc, e);

            gm_pick_batch_kernels(e, numLogitRows, &gemm, &qkv, &gateUp, &lmHeadFused, &gemmRowDiv, &qkvRowDiv, &guRowDiv, &gemmTiles, &gateUpTiles, &bThreads);

            if (e->useTuned && numLogitRows <= 8 && lmHeadFused != NULL && (lmHeadFused != e->pLMHeadArgmaxB8MMA || (V % 64 == 0))) {
                NSUInteger lmThr = (lmHeadFused == e->pLMHeadArgmaxB8MMA) ? 128 : bThreads;
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)lmHeadFused];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.scales offset:0 atIndex:1];
                [enc setBytes:&e->lmHead.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:3];
                [enc setBytes:&V length:4 atIndex:4];
                [enc setBytes:&H length:4 atIndex:5];
                [enc setBytes:&numLogitRows length:4 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Vals offset:0 atIndex:7];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Idx offset:0 atIndex:8];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)bArgGrid, 1, 1) threadsPerThreadgroup:MTLSizeMake(lmThr, 1, 1)];
            } else {
                if (e->useTuned) {
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)gemm];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.codes offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.scales offset:0 atIndex:1];
                    [enc setBytes:&e->lmHead.scale2 length:4 atIndex:2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:3];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBLMOut offset:0 atIndex:4];
                    [enc setBytes:&V length:4 atIndex:5];
                    [enc setBytes:&H length:4 atIndex:6];
                    [enc setBytes:&numLogitRows length:4 atIndex:7];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)V + gemmRowDiv - 1) / gemmRowDiv, gemmTiles, 1) threadsPerThreadgroup:MTLSizeMake(bThreads, 1, 1)];
                } else {
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGEMMB8];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.codes offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.scales offset:0 atIndex:1];
                    [enc setBytes:&e->lmHead.scale2 length:4 atIndex:2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBNorm offset:0 atIndex:3];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBLMOut offset:0 atIndex:4];
                    [enc setBytes:&V length:4 atIndex:5];
                    [enc setBytes:&H length:4 atIndex:6];
                    [enc setBytes:&numLogitRows length:4 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((V + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                gm_barrier(enc, e);

                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pArgmaxBatchS1];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBLMOut offset:0 atIndex:0];
                [enc setBytes:&V length:4 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Vals offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Idx offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)bArgGrid, (NSUInteger)numLogitRows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            gm_barrier(enc, e);

            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pArgmaxBatchS2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Vals offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Idx offset:0 atIndex:1];
            [enc setBytes:&bArgGrid length:4 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBestIDs offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)numLogitRows, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CFAbsoluteTime t1 = CFAbsoluteTimeGetCurrent();
        if (outGpuMs) *outGpuMs = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        if (outWallMs) *outWallMs = (t1 - t0) * 1000.0;
        if (cb.error) {
            *err = gm_dup_err("Metal step_slots_mixed failed", cb.error);
            return 1;
        }
        if (numLogitRows > 0 && outBestIDs) {
            memcpy(outBestIDs, [(__bridge id<MTLBuffer>)e->dBestIDs contents], (size_t)numLogitRows * sizeof(int));
        }
        return 0;
    }
}

static int gm_step_slots_mixed(EosGlimmerMetalEngine *e, const int *slots, const int *positions,
                               const int *tokens, int B, const int *logitRows, int numLogitRows,
                               int *outBestIDs, char **err) {
    return gm_step_slots_mixed_impl(e, slots, positions, tokens, B, logitRows, numLogitRows, outBestIDs, NULL, NULL, err);
}

static int gm_step_slots_impl(EosGlimmerMetalEngine *e, const int *slots, const int *positions,
                              const int *tokens, int B, int *outBestIDs,
                              double *outGpuMs, double *outWallMs, char **err) {
    if (B < 1 || B > gmMaxVerify) {
        *err = gm_dup_msg("unsupported Metal continuous batch size");
        return 1;
    }
    int idRows[gmMaxVerify];
    for (int i = 0; i < B; ++i) idRows[i] = i;
    return gm_step_slots_mixed_impl(e, slots, positions, tokens, B, idRows, B, outBestIDs, outGpuMs, outWallMs, err);
}

// Single command-buffer + single blit-encoder KV prefix copy across all layers
// (full FP16, full Q4 codes+scales, and sliding-window ring wrap copy).
// When slidingOnly != 0, skips full-attention layers (used when PagedAttention
// zero-copy pins aligned full-attention blocks via RadixKVManager).
static int gm_copy_slot_prefix_ex(EosGlimmerMetalEngine *e, int dstSlot, int srcSlot,
                                  int prefixLen, int srcSeqLen, int slidingOnly, char **err) {
    @autoreleasepool {
        if (dstSlot < 0 || dstSlot >= e->maxBatchSlots || srcSlot < 0 || srcSlot >= e->maxBatchSlots) {
            *err = gm_dup_msg("invalid Metal slot index for prefix copy");
            return 1;
        }
        if (dstSlot == srcSlot || prefixLen <= 0) {
            *err = gm_dup_msg("invalid Metal prefix copy args");
            return 1;
        }
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)e->queue;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (!blit) {
            *err = gm_dup_msg("blitCommandEncoder(copy_slot_prefix) failed");
            return 1;
        }
        const size_t fp16RowBytes = (size_t)e->kvDim * 2u;
        const size_t q4CodeRowBytes = (size_t)e->nKV * 64u;
        const size_t q4ScaleRowBytes = (size_t)e->nKV * 8u * 2u;
        int anyCopied = 0;
        for (int li = 0; li < e->numLayers; ++li) {
            EosGlimmerMetalLayer *l = &e->layers[li];
            if (slidingOnly && !l->isSliding) continue;
            const int slotCap = l->isSliding ? e->slotCapSlide : e->slotCapFull;
            if (slotCap <= 0) {
                [blit endEncoding];
                *err = gm_dup_msg("invalid Metal slotCap for prefix copy");
                return 1;
            }
            int segStarts[2] = {0, 0};
            int segLens[2] = {0, 0};
            int numSegs = 0;
            if (l->isSliding) {
                int maxPos = (srcSeqLen > prefixLen) ? srcSeqLen : prefixLen;
                int keepStart = maxPos - slotCap;
                if (keepStart < 0) keepStart = 0;
                int count = prefixLen - keepStart;
                if (count > 0) {
                    int startRing = keepStart % slotCap;
                    int first = slotCap - startRing;
                    if (first > count) first = count;
                    int second = count - first;
                    segStarts[0] = startRing;
                    segLens[0] = first;
                    numSegs = 1;
                    if (second > 0) {
                        segStarts[1] = 0;
                        segLens[1] = second;
                        numSegs = 2;
                    }
                }
            } else {
                segStarts[0] = 0;
                segLens[0] = prefixLen;
                numSegs = 1;
            }
            const size_t srcBase = (size_t)srcSlot * (size_t)slotCap;
            const size_t dstBase = (size_t)dstSlot * (size_t)slotCap;
            for (int si = 0; si < numSegs; ++si) {
                const size_t sRow = srcBase + (size_t)segStarts[si];
                const size_t dRow = dstBase + (size_t)segStarts[si];
                const size_t rows = (size_t)segLens[si];
                if (rows == 0) continue;
                anyCopied = 1;
                if (l->isQ4KV) {
                    const size_t cOffS = sRow * q4CodeRowBytes;
                    const size_t cOffD = dRow * q4CodeRowBytes;
                    const size_t cBytes = rows * q4CodeRowBytes;
                    const size_t scOffS = sRow * q4ScaleRowBytes;
                    const size_t scOffD = dRow * q4ScaleRowBytes;
                    const size_t scBytes = rows * q4ScaleRowBytes;
                    [blit copyFromBuffer:(__bridge id<MTLBuffer>)l->kCodes sourceOffset:cOffS
                                toBuffer:(__bridge id<MTLBuffer>)l->kCodes destinationOffset:cOffD size:cBytes];
                    [blit copyFromBuffer:(__bridge id<MTLBuffer>)l->vCodes sourceOffset:cOffS
                                toBuffer:(__bridge id<MTLBuffer>)l->vCodes destinationOffset:cOffD size:cBytes];
                    [blit copyFromBuffer:(__bridge id<MTLBuffer>)l->kScales sourceOffset:scOffS
                                toBuffer:(__bridge id<MTLBuffer>)l->kScales destinationOffset:scOffD size:scBytes];
                    [blit copyFromBuffer:(__bridge id<MTLBuffer>)l->vScales sourceOffset:scOffS
                                toBuffer:(__bridge id<MTLBuffer>)l->vScales destinationOffset:scOffD size:scBytes];
                } else {
                    const size_t offS = sRow * fp16RowBytes;
                    const size_t offD = dRow * fp16RowBytes;
                    const size_t bytes = rows * fp16RowBytes;
                    [blit copyFromBuffer:(__bridge id<MTLBuffer>)l->kCache sourceOffset:offS
                                toBuffer:(__bridge id<MTLBuffer>)l->kCache destinationOffset:offD size:bytes];
                    [blit copyFromBuffer:(__bridge id<MTLBuffer>)l->vCache sourceOffset:offS
                                toBuffer:(__bridge id<MTLBuffer>)l->vCache destinationOffset:offD size:bytes];
                }
            }
        }
        [blit endEncoding];
        if (!anyCopied) {
            return 0;
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            *err = gm_dup_err("Metal copy_slot_prefix failed", cb.error);
            return 1;
        }
        return 0;
    }
}

static int gm_copy_slot_prefix(EosGlimmerMetalEngine *e, int dstSlot, int srcSlot,
                               int prefixLen, int srcSeqLen, char **err) {
    return gm_copy_slot_prefix_ex(e, dstSlot, srcSlot, prefixLen, srcSeqLen, 0, err);
}

static int gm_step_slots(EosGlimmerMetalEngine *e, const int *slots, const int *positions,
                         const int *tokens, int B, int *outBestIDs, char **err) {
    return gm_step_slots_impl(e, slots, positions, tokens, B, outBestIDs, NULL, NULL, err);
}

static int gm_step_slots_timed(EosGlimmerMetalEngine *e, const int *slots, const int *positions,
                               const int *tokens, int B, int *outBestIDs,
                               double *outGpuMs, double *outWallMs, char **err) {
    return gm_step_slots_impl(e, slots, positions, tokens, B, outBestIDs, outGpuMs, outWallMs, err);
}

static double gm_time_single_enc(id<MTLCommandQueue> queue, void (^encode)(id<MTLComputeCommandEncoder> enc), double *outWallMs);

// Direct parity + timing comparison of contiguous vs paged multi-slot GQA decode (FP16 or Q4).
static int gm_bench_slot_attn_mode(EosGlimmerMetalEngine *e, const int *slots, const int *positions,
                                   int B, int splits, int useSplit, int usePaged, int warmup, int iters,
                                   double *outGpuMs, float *outBuf, char **err) {
    @autoreleasepool {
        EosGlimmerMetalLayer *l = &e->layers[0];
        const int nQ = e->nQ, nKV = e->nKV, hd = e->headDim, sw = e->slidingWindow;
        const int slotCap = l->isSliding ? e->slotCapSlide : e->slotCapFull;
        const int maxBPS = e->maxBlocksPerSlot;
        const float attnScale = e->attnScale;
        const int one = 1;
        int *meta = (int*)gm_contents(e->dSlotMeta);
        for (int b = 0; b < B; ++b) {
            meta[b * 2 + 0] = slots[b];
            meta[b * 2 + 1] = positions[b];
        }
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)e->queue;
        double sum = 0.0;
        for (int i = 0; i < warmup + iters; ++i) {
            double g = gm_time_single_enc(queue, ^(id<MTLComputeCommandEncoder> enc) {
                if (useSplit) {
                    if (l->isQ4KV) {
                        if (usePaged) {
                            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGQADecodeSplitQ4Paged];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:0];
                            [enc setBuffer:(__bridge id<MTLBuffer>)l->kCodes offset:0 atIndex:1];
                            [enc setBuffer:(__bridge id<MTLBuffer>)l->kScales offset:0 atIndex:2];
                            [enc setBuffer:(__bridge id<MTLBuffer>)l->vCodes offset:0 atIndex:3];
                            [enc setBuffer:(__bridge id<MTLBuffer>)l->vScales offset:0 atIndex:4];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitM offset:0 atIndex:5];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitL offset:0 atIndex:6];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitO offset:0 atIndex:7];
                            [enc setBytes:&nQ length:4 atIndex:8];
                            [enc setBytes:&nKV length:4 atIndex:9];
                            [enc setBytes:&hd length:4 atIndex:10];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dSlotMeta offset:0 atIndex:11];
                            [enc setBytes:&splits length:4 atIndex:12];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBlockTable offset:0 atIndex:13];
                            [enc setBytes:&attnScale length:4 atIndex:14];
                            [enc setBytes:&maxBPS length:4 atIndex:15];
                        } else {
                            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGQADecodeSplitQ4Slots];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:0];
                            [enc setBuffer:(__bridge id<MTLBuffer>)l->kCodes offset:0 atIndex:1];
                            [enc setBuffer:(__bridge id<MTLBuffer>)l->kScales offset:0 atIndex:2];
                            [enc setBuffer:(__bridge id<MTLBuffer>)l->vCodes offset:0 atIndex:3];
                            [enc setBuffer:(__bridge id<MTLBuffer>)l->vScales offset:0 atIndex:4];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitM offset:0 atIndex:5];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitL offset:0 atIndex:6];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitO offset:0 atIndex:7];
                            [enc setBytes:&nQ length:4 atIndex:8];
                            [enc setBytes:&nKV length:4 atIndex:9];
                            [enc setBytes:&hd length:4 atIndex:10];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dSlotMeta offset:0 atIndex:11];
                            [enc setBytes:&splits length:4 atIndex:12];
                            [enc setBytes:&slotCap length:4 atIndex:13];
                            [enc setBytes:&attnScale length:4 atIndex:14];
                        }
                    } else {
                        if (usePaged) {
                            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGQADecodeSplitPaged];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:0];
                            [enc setBuffer:(__bridge id<MTLBuffer>)l->kCache offset:0 atIndex:1];
                            [enc setBuffer:(__bridge id<MTLBuffer>)l->vCache offset:0 atIndex:2];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitM offset:0 atIndex:3];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitL offset:0 atIndex:4];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitO offset:0 atIndex:5];
                            [enc setBytes:&nQ length:4 atIndex:6];
                            [enc setBytes:&nKV length:4 atIndex:7];
                            [enc setBytes:&hd length:4 atIndex:8];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dSlotMeta offset:0 atIndex:9];
                            [enc setBytes:&splits length:4 atIndex:10];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBlockTable offset:0 atIndex:11];
                            [enc setBytes:&l->isSliding length:4 atIndex:12];
                            [enc setBytes:&sw length:4 atIndex:13];
                            [enc setBytes:&attnScale length:4 atIndex:14];
                            [enc setBytes:&maxBPS length:4 atIndex:15];
                        } else {
                            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGQADecodeSplitSlots];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:0];
                            [enc setBuffer:(__bridge id<MTLBuffer>)l->kCache offset:0 atIndex:1];
                            [enc setBuffer:(__bridge id<MTLBuffer>)l->vCache offset:0 atIndex:2];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitM offset:0 atIndex:3];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitL offset:0 atIndex:4];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitO offset:0 atIndex:5];
                            [enc setBytes:&nQ length:4 atIndex:6];
                            [enc setBytes:&nKV length:4 atIndex:7];
                            [enc setBytes:&hd length:4 atIndex:8];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dSlotMeta offset:0 atIndex:9];
                            [enc setBytes:&splits length:4 atIndex:10];
                            [enc setBytes:&slotCap length:4 atIndex:11];
                            [enc setBytes:&l->isSliding length:4 atIndex:12];
                            [enc setBytes:&sw length:4 atIndex:13];
                            [enc setBytes:&attnScale length:4 atIndex:14];
                        }
                    }
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)splits, (NSUInteger)((nQ + 3) / 4), (NSUInteger)B) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGQADecodeMergeGateSlots];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitM offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitL offset:0 atIndex:1];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitO offset:0 atIndex:2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutGate offset:0 atIndex:3];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAttn offset:0 atIndex:4];
                    [enc setBytes:&nQ length:4 atIndex:5];
                    [enc setBytes:&hd length:4 atIndex:6];
                    [enc setBytes:&splits length:4 atIndex:7];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:8];
                    [enc setBytes:&one length:4 atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nQ, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(e->kudaDecode ? 32 : (NSUInteger)hd, 1, 1)];
                }
            }, NULL);
            if (i >= warmup) sum += g;
        }
        *outGpuMs = sum / (double)iters;
        if (outBuf) {
            memcpy(outBuf, gm_contents(e->dBAttn), (size_t)B * (size_t)nQ * (size_t)hd * 4u);
        }
        return 0;
    }
}

// Direct parity + timing comparison of 1-pass vs split-K multi-slot GQA decode (FP16 or Q4).
static int gm_bench_slot_attn(EosGlimmerMetalEngine *e, const int *slots, const int *positions,
                              int B, int splits, int useSplit, int warmup, int iters,
                              double *outGpuMs, float *outBuf, char **err) {
    @autoreleasepool {
        EosGlimmerMetalLayer *l = &e->layers[0];
        const int nQ = e->nQ, nKV = e->nKV, hd = e->headDim, sw = e->slidingWindow;
        const int slotCap = l->isSliding ? e->slotCapSlide : e->slotCapFull;
        const float attnScale = e->attnScale;
        const int one = 1;
        int *meta = (int*)gm_contents(e->dSlotMeta);
        for (int b = 0; b < B; ++b) {
            meta[b * 2 + 0] = slots[b];
            meta[b * 2 + 1] = positions[b];
        }
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)e->queue;
        double sum = 0.0;
        for (int i = 0; i < warmup + iters; ++i) {
            double g = gm_time_single_enc(queue, ^(id<MTLComputeCommandEncoder> enc) {
                if (useSplit) {
                    if (l->isQ4KV) {
                        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGQADecodeSplitQ4Slots];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:0];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->kCodes offset:0 atIndex:1];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->kScales offset:0 atIndex:2];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->vCodes offset:0 atIndex:3];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->vScales offset:0 atIndex:4];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitM offset:0 atIndex:5];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitL offset:0 atIndex:6];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitO offset:0 atIndex:7];
                        [enc setBytes:&nQ length:4 atIndex:8];
                        [enc setBytes:&nKV length:4 atIndex:9];
                        [enc setBytes:&hd length:4 atIndex:10];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSlotMeta offset:0 atIndex:11];
                        [enc setBytes:&splits length:4 atIndex:12];
                        [enc setBytes:&slotCap length:4 atIndex:13];
                        [enc setBytes:&attnScale length:4 atIndex:14];
                    } else {
                        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGQADecodeSplitSlots];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:0];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->kCache offset:0 atIndex:1];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->vCache offset:0 atIndex:2];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitM offset:0 atIndex:3];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitL offset:0 atIndex:4];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitO offset:0 atIndex:5];
                        [enc setBytes:&nQ length:4 atIndex:6];
                        [enc setBytes:&nKV length:4 atIndex:7];
                        [enc setBytes:&hd length:4 atIndex:8];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSlotMeta offset:0 atIndex:9];
                        [enc setBytes:&splits length:4 atIndex:10];
                        [enc setBytes:&slotCap length:4 atIndex:11];
                        [enc setBytes:&l->isSliding length:4 atIndex:12];
                        [enc setBytes:&sw length:4 atIndex:13];
                        [enc setBytes:&attnScale length:4 atIndex:14];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)splits, (NSUInteger)((nQ + 3) / 4), (NSUInteger)B) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGQADecodeMergeGateSlots];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitM offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitL offset:0 atIndex:1];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitO offset:0 atIndex:2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutGate offset:0 atIndex:3];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAttn offset:0 atIndex:4];
                    [enc setBytes:&nQ length:4 atIndex:5];
                    [enc setBytes:&hd length:4 atIndex:6];
                    [enc setBytes:&splits length:4 atIndex:7];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:8];
                    [enc setBytes:&one length:4 atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nQ, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(e->kudaDecode ? 32 : (NSUInteger)hd, 1, 1)];
                } else {
                    if (l->isQ4KV) {
                        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGQADecodeGateQ4Slots];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:0];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutGate offset:0 atIndex:1];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->kCodes offset:0 atIndex:2];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->kScales offset:0 atIndex:3];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->vCodes offset:0 atIndex:4];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->vScales offset:0 atIndex:5];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAttn offset:0 atIndex:6];
                        [enc setBytes:&nQ length:4 atIndex:7];
                        [enc setBytes:&nKV length:4 atIndex:8];
                        [enc setBytes:&hd length:4 atIndex:9];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSlotMeta offset:0 atIndex:10];
                        [enc setBytes:&slotCap length:4 atIndex:11];
                        [enc setBytes:&attnScale length:4 atIndex:12];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:13];
                        [enc setBytes:&one length:4 atIndex:14];
                    } else {
                        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGQADecodeGateSlots];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:0];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutGate offset:0 atIndex:1];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->kCache offset:0 atIndex:2];
                        [enc setBuffer:(__bridge id<MTLBuffer>)l->vCache offset:0 atIndex:3];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAttn offset:0 atIndex:4];
                        [enc setBytes:&nQ length:4 atIndex:5];
                        [enc setBytes:&nKV length:4 atIndex:6];
                        [enc setBytes:&hd length:4 atIndex:7];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dSlotMeta offset:0 atIndex:8];
                        [enc setBytes:&slotCap length:4 atIndex:9];
                        [enc setBytes:&l->isSliding length:4 atIndex:10];
                        [enc setBytes:&sw length:4 atIndex:11];
                        [enc setBytes:&attnScale length:4 atIndex:12];
                        [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:13];
                        [enc setBytes:&one length:4 atIndex:14];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nQ, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
            }, NULL);
            if (i >= warmup) sum += g;
        }
        if (outGpuMs) *outGpuMs = sum / (iters > 0 ? iters : 1);
        if (outBuf) memcpy(outBuf, gm_contents(e->dBAttn), (size_t)B * nQ * hd * sizeof(float));
        (void)err;
        return 0;
    }
}

typedef struct {
    double qkvMs;
    double attnMs;
    double oMs;
    double mlpGateUpMs;
    double mlpDownMs;
    double normMs;
    double f16Ms;
    double lmHeadMs;
    double totalGpuMs;
    double totalWallMs;
} EosGlimmerMetalBenchBreakdown;

static double gm_time_single_enc(id<MTLCommandQueue> queue, void (^encode)(id<MTLComputeCommandEncoder> enc), double *outWallMs) {
    @autoreleasepool {
        CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode(enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CFAbsoluteTime t1 = CFAbsoluteTimeGetCurrent();
        if (outWallMs) *outWallMs += (t1 - t0) * 1000.0;
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }
}

static int gm_bench_decode_step_timed(EosGlimmerMetalEngine *e, int pos, int tokenID, int greedy,
                                      int *outBestID, float *outLogits,
                                      double *outGpuMs, double *outWallMs, char **err) {
    @autoreleasepool {
        CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
        int *st = (int*)[(__bridge id<MTLBuffer>)e->dState contents];
        st[0] = pos;
        st[1] = pos + 1;
        st[2] = tokenID;

        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)e->queue;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) {
            *err = gm_dup_msg("computeCommandEncoder failed");
            return 1;
        }
        const int H = e->hidden, I = e->inter, Q = e->qDim, KV = e->kvDim, V = e->vocab;
        const int nQ = e->nQ, nKV = e->nKV, hd = e->headDim;
        const int one = 1, zero = 0, splits = 32, lmGrid = 1024;
        const int sw = e->slidingWindow;
        const float preEps = e->preEps, postEps = e->postEps, attnScale = e->attnScale;
        const float outMult = e->outMult, softcap = e->softcap;
        const int gw = (e->gemvWarps == 8) ? 8 : 4;
        const NSUInteger gThr = (NSUInteger)(gw * 32);
        const NSUInteger gRows = (NSUInteger)(gw * 2);

        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pEmbedDequant];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->embed.codes offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->embed.scales offset:0 atIndex:1];
        [enc setBytes:&e->embed.scale2 length:4 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dState offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dX offset:0 atIndex:4];
        [enc setBytes:&H length:4 atIndex:5];
        NSUInteger groups = (NSUInteger)(H >> 4);
        [enc dispatchThreadgroups:MTLSizeMake((groups + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        gm_barrier(enc, e);

        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pEmbedNormPrenorm];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dX offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->layers[0].inNorm offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dNorm offset:0 atIndex:2];
        [enc setBytes:&H length:4 atIndex:3];
        [enc setBytes:&preEps length:4 atIndex:4];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:5];
        [enc setBytes:&e->useTuned length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        gm_barrier(enc, e);

        for (int li = 0; li < e->numLayers; ++li) {
            EosGlimmerMetalLayer *l = &e->layers[li];
            const int maxSlots = l->isSliding ? e->slotCapSlide : l->slots;
            if (e->useTuned) {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pQKVGateGEMVH];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->q.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->q.scales offset:0 atIndex:1];
                [enc setBytes:&l->q.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->k.codes offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->k.scales offset:0 atIndex:4];
                [enc setBytes:&l->k.scale2 length:4 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->v.codes offset:0 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->v.scales offset:0 atIndex:7];
                [enc setBytes:&l->v.scale2 length:4 atIndex:8];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->gate.codes offset:0 atIndex:9];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->gate.scales offset:0 atIndex:10];
                [enc setBytes:&l->gate.scale2 length:4 atIndex:11];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:12];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutQ offset:0 atIndex:13];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutK offset:0 atIndex:14];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutV offset:0 atIndex:15];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutGate offset:0 atIndex:16];
                [enc setBytes:&Q length:4 atIndex:17];
                [enc setBytes:&KV length:4 atIndex:18];
                [enc setBytes:&H length:4 atIndex:19];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:20];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)(2 * Q + 2 * KV) + gRows - 1) / gRows, 1, 1) threadsPerThreadgroup:MTLSizeMake(gThr, 1, 1)];
            } else {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pQKVGateGEMV];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->q.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->q.scales offset:0 atIndex:1];
                [enc setBytes:&l->q.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->k.codes offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->k.scales offset:0 atIndex:4];
                [enc setBytes:&l->k.scale2 length:4 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->v.codes offset:0 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->v.scales offset:0 atIndex:7];
                [enc setBytes:&l->v.scale2 length:4 atIndex:8];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->gate.codes offset:0 atIndex:9];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->gate.scales offset:0 atIndex:10];
                [enc setBytes:&l->gate.scale2 length:4 atIndex:11];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dNorm offset:0 atIndex:12];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutQ offset:0 atIndex:13];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutK offset:0 atIndex:14];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutV offset:0 atIndex:15];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutGate offset:0 atIndex:16];
                [enc setBytes:&Q length:4 atIndex:17];
                [enc setBytes:&KV length:4 atIndex:18];
                [enc setBytes:&H length:4 atIndex:19];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((2 * Q + 2 * KV + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            gm_barrier(enc, e);
            gm_append_kv(enc, e, l, 0);
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)(l->isQ4KV ? e->pGQASplitQ4Dev : e->pGQASplitDev)];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutQ offset:0 atIndex:0];
            if (l->isQ4KV) {
                [enc setBuffer:(__bridge id<MTLBuffer>)l->kCodes offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->kScales offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->vCodes offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->vScales offset:0 atIndex:4];
            } else {
                [enc setBuffer:(__bridge id<MTLBuffer>)l->kCache offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->vCache offset:0 atIndex:2];
                [enc setBytes:&l->isSliding length:4 atIndex:12];
                [enc setBytes:&sw length:4 atIndex:13];
            }
            const NSUInteger extra = l->isQ4KV ? 2 : 0;
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitM offset:0 atIndex:3+extra];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitL offset:0 atIndex:4+extra];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitO offset:0 atIndex:5+extra];
            [enc setBytes:&nQ length:4 atIndex:6+extra];
            [enc setBytes:&nKV length:4 atIndex:7+extra];
            [enc setBytes:&hd length:4 atIndex:8+extra];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dState offset:0 atIndex:9+extra];
            [enc setBytes:&splits length:4 atIndex:10+extra];
            [enc setBytes:&maxSlots length:4 atIndex:11+extra];
            [enc setBytes:&attnScale length:4 atIndex:14];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)splits, (NSUInteger)((nQ + 3) / 4), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            gm_barrier(enc, e);
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGQAMergeGateDev];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitM offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitL offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dSplitO offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutGate offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dAttn offset:0 atIndex:4];
            [enc setBytes:&hd length:4 atIndex:5];
            [enc setBytes:&splits length:4 atIndex:6];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:7];
            [enc setBytes:&e->useTuned length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nQ, 1, 1) threadsPerThreadgroup:MTLSizeMake(e->kudaDecode ? 32 : (NSUInteger)hd, 1, 1)];
            gm_barrier(enc, e);
            if (e->useTuned) {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGEMVH];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->o.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->o.scales offset:0 atIndex:1];
                [enc setBytes:&l->o.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutH offset:0 atIndex:4];
                [enc setBytes:&H length:4 atIndex:5];
                [enc setBytes:&Q length:4 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)H + gRows - 1) / gRows, 1, 1) threadsPerThreadgroup:MTLSizeMake(gThr, 1, 1)];
            } else {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGEMV];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->o.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->o.scales offset:0 atIndex:1];
                [enc setBytes:&l->o.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dAttn offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutH offset:0 atIndex:4];
                [enc setBytes:&H length:4 atIndex:5];
                [enc setBytes:&Q length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((H + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            gm_barrier(enc, e);
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pPostAddPrenorm];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutH offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->postAttnNorm offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dX offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->preFFNNorm offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dNorm offset:0 atIndex:4];
            [enc setBytes:&H length:4 atIndex:5];
            [enc setBytes:&postEps length:4 atIndex:6];
            [enc setBytes:&preEps length:4 atIndex:7];
            [enc setBytes:&one length:4 atIndex:8];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:9];
            [enc setBytes:&e->useTuned length:4 atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            gm_barrier(enc, e);
            if (e->useTuned) {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGateUpSwiGLUGEMVH];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpGate.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpGate.scales offset:0 atIndex:1];
                [enc setBytes:&l->mlpGate.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpUp.codes offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpUp.scales offset:0 atIndex:4];
                [enc setBytes:&l->mlpUp.scale2 length:4 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dAct offset:0 atIndex:7];
                [enc setBytes:&I length:4 atIndex:8];
                [enc setBytes:&H length:4 atIndex:9];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:10];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dActH offset:0 atIndex:11];
                [enc setBytes:&one length:4 atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)I + gRows - 1) / gRows, 1, 1) threadsPerThreadgroup:MTLSizeMake(gThr, 1, 1)];
            } else {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGateUpSwiGLUGEMV];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpGate.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpGate.scales offset:0 atIndex:1];
                [enc setBytes:&l->mlpGate.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpUp.codes offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpUp.scales offset:0 atIndex:4];
                [enc setBytes:&l->mlpUp.scale2 length:4 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dNorm offset:0 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dAct offset:0 atIndex:7];
                [enc setBytes:&I length:4 atIndex:8];
                [enc setBytes:&H length:4 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((I + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            gm_barrier(enc, e);
            if (e->useTuned) {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGEMVH];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpDown.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpDown.scales offset:0 atIndex:1];
                [enc setBytes:&l->mlpDown.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dActH offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutH offset:0 atIndex:4];
                [enc setBytes:&H length:4 atIndex:5];
                [enc setBytes:&I length:4 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)H + gRows - 1) / gRows, 1, 1) threadsPerThreadgroup:MTLSizeMake(gThr, 1, 1)];
            } else {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGEMV];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpDown.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpDown.scales offset:0 atIndex:1];
                [enc setBytes:&l->mlpDown.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dAct offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutH offset:0 atIndex:4];
                [enc setBytes:&H length:4 atIndex:5];
                [enc setBytes:&I length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((H + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            gm_barrier(enc, e);
            void *nextW = (li + 1 < e->numLayers) ? e->layers[li + 1].inNorm : e->finalNorm;
            int nextAddOne = (li + 1 < e->numLayers) ? one : zero;
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pPostAddPrenorm];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutH offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->postFFNNorm offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dX offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)nextW offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dNorm offset:0 atIndex:4];
            [enc setBytes:&H length:4 atIndex:5];
            [enc setBytes:&postEps length:4 atIndex:6];
            [enc setBytes:&preEps length:4 atIndex:7];
            [enc setBytes:&nextAddOne length:4 atIndex:8];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:9];
            [enc setBytes:&e->useTuned length:4 atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            gm_barrier(enc, e);
        }
        if (greedy == 1) {
            if (e->useTuned) {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pLMHeadS1H];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.scales offset:0 atIndex:1];
                [enc setBytes:&e->lmHead.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:3];
                [enc setBytes:&V length:4 atIndex:4];
                [enc setBytes:&H length:4 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxVals offset:0 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxIdx offset:0 atIndex:7];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)lmGrid, 1, 1) threadsPerThreadgroup:MTLSizeMake(gThr, 1, 1)];
            } else {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pLMHeadS1];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.scales offset:0 atIndex:1];
                [enc setBytes:&e->lmHead.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dNorm offset:0 atIndex:3];
                [enc setBytes:&V length:4 atIndex:4];
                [enc setBytes:&H length:4 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxVals offset:0 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxIdx offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)lmGrid, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            gm_barrier(enc, e);
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pLMHeadS2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxVals offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxIdx offset:0 atIndex:1];
            [enc setBytes:&lmGrid length:4 atIndex:2];
            [enc setBytes:&outMult length:4 atIndex:3];
            [enc setBytes:&softcap length:4 atIndex:4];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBestID offset:0 atIndex:5];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBestVal offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        } else if (greedy == 0) {
            gm_encode_logits(e, enc, 1);
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CFAbsoluteTime t1 = CFAbsoluteTimeGetCurrent();
        if (cb.error) { *err = gm_dup_err("Metal timed decode failed", cb.error); return 1; }
        if (outGpuMs) *outGpuMs = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        if (outWallMs) *outWallMs = (t1 - t0) * 1000.0;
        if (greedy == 1 && outBestID) *outBestID = *(int*)gm_contents(e->dBestID);
        else if (greedy == 0 && outLogits) memcpy(outLogits, gm_contents(e->dLMOut), (size_t)V * 4);
        return 0;
    }
}

static int gm_bench_layer_kernels(EosGlimmerMetalEngine *e, int B, int warmup, int iters,
                                  EosGlimmerMetalBenchBreakdown *out, char **err) {
    @autoreleasepool {
        memset(out, 0, sizeof(*out));
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)e->queue;
        EosGlimmerMetalLayer *l = &e->layers[0];
        const int H = e->hidden, I = e->inter, Q = e->qDim, KV = e->kvDim, V = e->vocab;
        const int lmGrid = 1024;
        const float outMult = e->outMult, softcap = e->softcap;
        const int one = 1, zero = 0;
        const float preEps = e->preEps, postEps = e->postEps;
        NSUInteger gemmTiles, gateUpTiles, qkvRowDiv, gemmRowDiv, guRowDiv, bThreads;
        void *gemm, *qkv, *gateUp, *lmHeadFused;
        gm_pick_batch_kernels(e, B, &gemm, &qkv, &gateUp, &lmHeadFused, &gemmRowDiv, &qkvRowDiv, &guRowDiv, &gemmTiles, &gateUpTiles, &bThreads);
        const int gw = (e->gemvWarps == 8) ? 8 : 4;
        const NSUInteger gThr = (NSUInteger)(gw * 32);
        const NSUInteger gRows = (NSUInteger)(gw * 2);

        if (B == 1) {
            int *st = (int*)gm_contents(e->dState);
            st[0] = 64; st[1] = 65; st[2] = 1;
            for (int i = 0; i < warmup + iters; ++i) {
                double w = 0, g = 0;
                g = gm_time_single_enc(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    gm_f32_to_f16(enc, e, e->dNorm, H);
                }, &w);
                if (i >= warmup) out->f16Ms += g;
                g = gm_time_single_enc(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pQKVGateGEMVH];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->q.codes offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->q.scales offset:0 atIndex:1];
                    [enc setBytes:&l->q.scale2 length:4 atIndex:2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->k.codes offset:0 atIndex:3];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->k.scales offset:0 atIndex:4];
                    [enc setBytes:&l->k.scale2 length:4 atIndex:5];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->v.codes offset:0 atIndex:6];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->v.scales offset:0 atIndex:7];
                    [enc setBytes:&l->v.scale2 length:4 atIndex:8];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->gate.codes offset:0 atIndex:9];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->gate.scales offset:0 atIndex:10];
                    [enc setBytes:&l->gate.scale2 length:4 atIndex:11];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:12];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutQ offset:0 atIndex:13];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutK offset:0 atIndex:14];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutV offset:0 atIndex:15];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutGate offset:0 atIndex:16];
                    [enc setBytes:&Q length:4 atIndex:17];
                    [enc setBytes:&KV length:4 atIndex:18];
                    [enc setBytes:&H length:4 atIndex:19];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:20];
                    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)(2 * Q + 2 * KV) + gRows - 1) / gRows, 1, 1) threadsPerThreadgroup:MTLSizeMake(gThr, 1, 1)];
                }, &w);
                if (i >= warmup) out->qkvMs += g;
                g = gm_time_single_enc(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGEMVH];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->o.codes offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->o.scales offset:0 atIndex:1];
                    [enc setBytes:&l->o.scale2 length:4 atIndex:2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:3];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutH offset:0 atIndex:4];
                    [enc setBytes:&H length:4 atIndex:5];
                    [enc setBytes:&Q length:4 atIndex:6];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)H + gRows - 1) / gRows, 1, 1) threadsPerThreadgroup:MTLSizeMake(gThr, 1, 1)];
                }, &w);
                if (i >= warmup) out->oMs += g;
                g = gm_time_single_enc(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGateUpSwiGLUGEMVH];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpGate.codes offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpGate.scales offset:0 atIndex:1];
                    [enc setBytes:&l->mlpGate.scale2 length:4 atIndex:2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpUp.codes offset:0 atIndex:3];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpUp.scales offset:0 atIndex:4];
                    [enc setBytes:&l->mlpUp.scale2 length:4 atIndex:5];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:6];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dAct offset:0 atIndex:7];
                    [enc setBytes:&I length:4 atIndex:8];
                    [enc setBytes:&H length:4 atIndex:9];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:10];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dActH offset:0 atIndex:11];
                    [enc setBytes:&one length:4 atIndex:12];
                    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)I + gRows - 1) / gRows, 1, 1) threadsPerThreadgroup:MTLSizeMake(gThr, 1, 1)];
                }, &w);
                if (i >= warmup) out->mlpGateUpMs += g;
                g = gm_time_single_enc(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGEMVH];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpDown.codes offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpDown.scales offset:0 atIndex:1];
                    [enc setBytes:&l->mlpDown.scale2 length:4 atIndex:2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dActH offset:0 atIndex:3];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutH offset:0 atIndex:4];
                    [enc setBytes:&H length:4 atIndex:5];
                    [enc setBytes:&I length:4 atIndex:6];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)H + gRows - 1) / gRows, 1, 1) threadsPerThreadgroup:MTLSizeMake(gThr, 1, 1)];
                }, &w);
                if (i >= warmup) out->mlpDownMs += g;
                g = gm_time_single_enc(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pLMHeadS1H];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.codes offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.scales offset:0 atIndex:1];
                    [enc setBytes:&e->lmHead.scale2 length:4 atIndex:2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:3];
                    [enc setBytes:&V length:4 atIndex:4];
                    [enc setBytes:&H length:4 atIndex:5];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxVals offset:0 atIndex:6];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxIdx offset:0 atIndex:7];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)lmGrid, 1, 1) threadsPerThreadgroup:MTLSizeMake(gThr, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pLMHeadS2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxVals offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxIdx offset:0 atIndex:1];
                    [enc setBytes:&lmGrid length:4 atIndex:2];
                    [enc setBytes:&outMult length:4 atIndex:3];
                    [enc setBytes:&softcap length:4 atIndex:4];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBestID offset:0 atIndex:5];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBestVal offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                }, &w);
                if (i >= warmup) out->lmHeadMs += g;
                g = gm_time_single_enc(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pPostAddPrenorm];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dOutH offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->postAttnNorm offset:0 atIndex:1];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dX offset:0 atIndex:2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->preFFNNorm offset:0 atIndex:3];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dNorm offset:0 atIndex:4];
                    [enc setBytes:&H length:4 atIndex:5];
                    [enc setBytes:&postEps length:4 atIndex:6];
                    [enc setBytes:&preEps length:4 atIndex:7];
                    [enc setBytes:&one length:4 atIndex:8];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:9];
                    [enc setBytes:&one length:4 atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                }, &w);
                if (i >= warmup) out->normMs += g;
            }
        } else {
            for (int i = 0; i < warmup + iters; ++i) {
                double w = 0, g = 0;
                g = gm_time_single_enc(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    gm_f32_to_f16(enc, e, e->dBNorm, B * H);
                }, &w);
                if (i >= warmup) out->f16Ms += g;
                g = gm_time_single_enc(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)qkv];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->q.codes offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->q.scales offset:0 atIndex:1];
                    [enc setBytes:&l->q.scale2 length:4 atIndex:2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->k.codes offset:0 atIndex:3];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->k.scales offset:0 atIndex:4];
                    [enc setBytes:&l->k.scale2 length:4 atIndex:5];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->v.codes offset:0 atIndex:6];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->v.scales offset:0 atIndex:7];
                    [enc setBytes:&l->v.scale2 length:4 atIndex:8];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->gate.codes offset:0 atIndex:9];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->gate.scales offset:0 atIndex:10];
                    [enc setBytes:&l->gate.scale2 length:4 atIndex:11];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:12];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:13];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutK offset:0 atIndex:14];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutV offset:0 atIndex:15];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutGate offset:0 atIndex:16];
                    [enc setBytes:&Q length:4 atIndex:17];
                    [enc setBytes:&KV length:4 atIndex:18];
                    [enc setBytes:&H length:4 atIndex:19];
                    [enc setBytes:&B length:4 atIndex:20];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:21];
                    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)(2 * Q + 2 * KV) + qkvRowDiv - 1) / qkvRowDiv, gemmTiles, 1) threadsPerThreadgroup:MTLSizeMake(bThreads, 1, 1)];
                }, &w);
                if (i >= warmup) out->qkvMs += g;
                g = gm_time_single_enc(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)gemm];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->o.codes offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->o.scales offset:0 atIndex:1];
                    [enc setBytes:&l->o.scale2 length:4 atIndex:2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:3];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutH offset:0 atIndex:4];
                    [enc setBytes:&H length:4 atIndex:5];
                    [enc setBytes:&Q length:4 atIndex:6];
                    [enc setBytes:&B length:4 atIndex:7];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)H + gemmRowDiv - 1) / gemmRowDiv, gemmTiles, 1) threadsPerThreadgroup:MTLSizeMake(bThreads, 1, 1)];
                }, &w);
                if (i >= warmup) out->oMs += g;
                g = gm_time_single_enc(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)gateUp];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpGate.codes offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpGate.scales offset:0 atIndex:1];
                    [enc setBytes:&l->mlpGate.scale2 length:4 atIndex:2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpUp.codes offset:0 atIndex:3];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpUp.scales offset:0 atIndex:4];
                    [enc setBytes:&l->mlpUp.scale2 length:4 atIndex:5];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:6];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAct offset:0 atIndex:7];
                    [enc setBytes:&I length:4 atIndex:8];
                    [enc setBytes:&H length:4 atIndex:9];
                    [enc setBytes:&B length:4 atIndex:10];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:11];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dActH offset:0 atIndex:12];
                    [enc setBytes:&one length:4 atIndex:13];
                    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)I + guRowDiv - 1) / guRowDiv, gateUpTiles, 1) threadsPerThreadgroup:MTLSizeMake(bThreads, 1, 1)];
                }, &w);
                if (i >= warmup) out->mlpGateUpMs += g;
                g = gm_time_single_enc(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)gemm];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpDown.codes offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpDown.scales offset:0 atIndex:1];
                    [enc setBytes:&l->mlpDown.scale2 length:4 atIndex:2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dActH offset:0 atIndex:3];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutH offset:0 atIndex:4];
                    [enc setBytes:&H length:4 atIndex:5];
                    [enc setBytes:&I length:4 atIndex:6];
                    [enc setBytes:&B length:4 atIndex:7];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)H + gemmRowDiv - 1) / gemmRowDiv, gemmTiles, 1) threadsPerThreadgroup:MTLSizeMake(bThreads, 1, 1)];
                }, &w);
                if (i >= warmup) out->mlpDownMs += g;
                if (B <= gmMaxVerify) {
                    const int bArgGrid = 1024;
                    if (e->useTuned && B <= 8 && lmHeadFused != NULL && (lmHeadFused != e->pLMHeadArgmaxB8MMA || (V % 64 == 0))) {
                        NSUInteger lmThr = (lmHeadFused == e->pLMHeadArgmaxB8MMA) ? 128 : bThreads;
                        g = gm_time_single_enc(queue, ^(id<MTLComputeCommandEncoder> enc) {
                            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)lmHeadFused];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.codes offset:0 atIndex:0];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.scales offset:0 atIndex:1];
                            [enc setBytes:&e->lmHead.scale2 length:4 atIndex:2];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:3];
                            [enc setBytes:&V length:4 atIndex:4];
                            [enc setBytes:&H length:4 atIndex:5];
                            [enc setBytes:&B length:4 atIndex:6];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Vals offset:0 atIndex:7];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Idx offset:0 atIndex:8];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:9];
                            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)bArgGrid, 1, 1) threadsPerThreadgroup:MTLSizeMake(lmThr, 1, 1)];
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pArgmaxBatchS2];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Vals offset:0 atIndex:0];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Idx offset:0 atIndex:1];
                            [enc setBytes:&bArgGrid length:4 atIndex:2];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBestIDs offset:0 atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        }, &w);
                    } else {
                        g = gm_time_single_enc(queue, ^(id<MTLComputeCommandEncoder> enc) {
                            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)gemm];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.codes offset:0 atIndex:0];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.scales offset:0 atIndex:1];
                            [enc setBytes:&e->lmHead.scale2 length:4 atIndex:2];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:3];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBLMOut offset:0 atIndex:4];
                            [enc setBytes:&V length:4 atIndex:5];
                            [enc setBytes:&H length:4 atIndex:6];
                            [enc setBytes:&B length:4 atIndex:7];
                            [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:8];
                            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)V + gemmRowDiv - 1) / gemmRowDiv, gemmTiles, 1) threadsPerThreadgroup:MTLSizeMake(bThreads, 1, 1)];
                        }, &w);
                    }
                    if (i >= warmup) out->lmHeadMs += g;
                }
                g = gm_time_single_enc(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pRMSNormBatch];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBX offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)l->inNorm offset:0 atIndex:1];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBNorm offset:0 atIndex:2];
                    [enc setBytes:&H length:4 atIndex:3];
                    [enc setBytes:&preEps length:4 atIndex:4];
                    [enc setBytes:&one length:4 atIndex:5];
                    [enc setBytes:&one length:4 atIndex:6];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:7];
                    [enc setBytes:&one length:4 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(1, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }, &w);
                if (i >= warmup) out->normMs += g;
            }
            (void)zero;
        }
        out->f16Ms /= iters;
        out->qkvMs /= iters;
        out->oMs /= iters;
        out->mlpGateUpMs /= iters;
        out->mlpDownMs /= iters;
        out->lmHeadMs /= iters;
        out->normMs /= iters;
        return 0;
    }
}

static int gm_bench_verify_batch_timed(EosGlimmerMetalEngine *e, int basePos, const int *tokens, int B,
                                       int runLMHead, int *outBestIDs,
                                       double *outGpuMs, double *outWallMs, char **err) {
    @autoreleasepool {
        CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
        if (B < 1 || B > gmMaxPrefill || (B > gmMaxVerify && (runLMHead || !e->useTuned))) {
            *err = gm_dup_msg("unsupported Metal prefill or verification batch");
            return 1;
        }
        int *vs = (int*)gm_contents(e->dVerifyState);
        vs[0] = basePos;
        vs[1] = B;
        memcpy(gm_contents(e->dTokenIDs), tokens, (size_t)B * sizeof(int));
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)e->queue;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) { *err = gm_dup_msg("computeCommandEncoder(verify timed) failed"); return 1; }
        const int H = e->hidden, I = e->inter, Q = e->qDim, KV = e->kvDim, V = e->vocab;
        const int nQ = e->nQ, nKV = e->nKV, hd = e->headDim;
        const int one = 1, zero = 0, bArgGrid = 1024, sw = e->slidingWindow;
        const float preEps = e->preEps, postEps = e->postEps, attnScale = e->attnScale;
        NSUInteger gemmTiles, gateUpTiles, qkvRowDiv, gemmRowDiv, guRowDiv, bThreads;
        void *gemm, *qkv, *gateUp, *lmHeadFused;
        gm_pick_batch_kernels(e, B, &gemm, &qkv, &gateUp, &lmHeadFused, &gemmRowDiv, &qkvRowDiv, &guRowDiv, &gemmTiles, &gateUpTiles, &bThreads);
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pEmbedDequantBatch];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->embed.codes offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->embed.scales offset:0 atIndex:1];
        [enc setBytes:&e->embed.scale2 length:4 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dTokenIDs offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBX offset:0 atIndex:4];
        [enc setBytes:&H length:4 atIndex:5];
        [enc setBytes:&B length:4 atIndex:6];
        NSUInteger groups = (NSUInteger)(H >> 4);
        [enc dispatchThreadgroups:MTLSizeMake((groups + 63) / 64, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        gm_barrier(enc, e);
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pRMSNormBatch];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBX offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dNullW offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dBX offset:0 atIndex:2];
        [enc setBytes:&H length:4 atIndex:3];
        [enc setBytes:&preEps length:4 atIndex:4];
        [enc setBytes:&zero length:4 atIndex:5];
        [enc setBytes:&zero length:4 atIndex:6];
        [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:7];
        [enc setBytes:&zero length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(1, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        gm_barrier(enc, e);
        for (int li = 0; li < e->numLayers; ++li) {
            EosGlimmerMetalLayer *l = &e->layers[li];
            const int maxSlots = l->isSliding ? e->slotCapSlide : l->slots;
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pRMSNormBatch];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBX offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->inNorm offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBNorm offset:0 atIndex:2];
            [enc setBytes:&H length:4 atIndex:3];
            [enc setBytes:&preEps length:4 atIndex:4];
            [enc setBytes:&one length:4 atIndex:5];
            [enc setBytes:&one length:4 atIndex:6];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:7];
            [enc setBytes:&e->useTuned length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(1, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            gm_barrier(enc, e);
            if (e->useTuned) {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)qkv];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->q.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->q.scales offset:0 atIndex:1];
                [enc setBytes:&l->q.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->k.codes offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->k.scales offset:0 atIndex:4];
                [enc setBytes:&l->k.scale2 length:4 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->v.codes offset:0 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->v.scales offset:0 atIndex:7];
                [enc setBytes:&l->v.scale2 length:4 atIndex:8];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->gate.codes offset:0 atIndex:9];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->gate.scales offset:0 atIndex:10];
                [enc setBytes:&l->gate.scale2 length:4 atIndex:11];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:12];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:13];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutK offset:0 atIndex:14];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutV offset:0 atIndex:15];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutGate offset:0 atIndex:16];
                [enc setBytes:&Q length:4 atIndex:17];
                [enc setBytes:&KV length:4 atIndex:18];
                [enc setBytes:&H length:4 atIndex:19];
                [enc setBytes:&B length:4 atIndex:20];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:21];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)(2 * Q + 2 * KV) + qkvRowDiv - 1) / qkvRowDiv, gemmTiles, 1) threadsPerThreadgroup:MTLSizeMake(bThreads, 1, 1)];
            } else {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pQKVGateB8];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->q.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->q.scales offset:0 atIndex:1];
                [enc setBytes:&l->q.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->k.codes offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->k.scales offset:0 atIndex:4];
                [enc setBytes:&l->k.scale2 length:4 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->v.codes offset:0 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->v.scales offset:0 atIndex:7];
                [enc setBytes:&l->v.scale2 length:4 atIndex:8];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->gate.codes offset:0 atIndex:9];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->gate.scales offset:0 atIndex:10];
                [enc setBytes:&l->gate.scale2 length:4 atIndex:11];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBNorm offset:0 atIndex:12];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:13];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutK offset:0 atIndex:14];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutV offset:0 atIndex:15];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutGate offset:0 atIndex:16];
                [enc setBytes:&Q length:4 atIndex:17];
                [enc setBytes:&KV length:4 atIndex:18];
                [enc setBytes:&H length:4 atIndex:19];
                [enc setBytes:&B length:4 atIndex:20];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((2 * Q + 2 * KV + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            gm_barrier(enc, e);
            gm_append_kv(enc, e, l, B);
            const int useFA2 = (e->useFA2 && B >= 8);
            void *attnPSO = useFA2
                ? (l->isQ4KV ? e->pGQAPrefillFA2Q4BatchDev : e->pGQAPrefillFA2BatchDev)
                : (l->isQ4KV ? e->pGQAPrefillQ4BatchDev : e->pGQAPrefillBatchDev);
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)attnPSO];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutGate offset:0 atIndex:1];
            if (l->isQ4KV) {
                [enc setBuffer:(__bridge id<MTLBuffer>)l->kCodes offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->kScales offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->vCodes offset:0 atIndex:4];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->vScales offset:0 atIndex:5];
            } else {
                [enc setBuffer:(__bridge id<MTLBuffer>)l->kCache offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->vCache offset:0 atIndex:3];
                [enc setBytes:&l->isSliding length:4 atIndex:10];
                [enc setBytes:&sw length:4 atIndex:11];
            }
            const NSUInteger extra = l->isQ4KV ? 2 : 0;
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAttn offset:0 atIndex:4+extra];
            [enc setBytes:&nQ length:4 atIndex:5+extra];
            [enc setBytes:&nKV length:4 atIndex:6+extra];
            [enc setBytes:&hd length:4 atIndex:7+extra];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dVerifyState offset:0 atIndex:8+extra];
            [enc setBytes:&maxSlots length:4 atIndex:9+extra];
            [enc setBytes:&attnScale length:4 atIndex:12];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:13];
            [enc setBytes:&e->useTuned length:4 atIndex:14];
            if (useFA2) {
                int G = nQ / nKV;
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nKV, (NSUInteger)((B * G + 15) / 16), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nQ, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            gm_barrier(enc, e);
            if (e->useTuned) {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)gemm];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->o.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->o.scales offset:0 atIndex:1];
                [enc setBytes:&l->o.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutH offset:0 atIndex:4];
                [enc setBytes:&H length:4 atIndex:5];
                [enc setBytes:&Q length:4 atIndex:6];
                [enc setBytes:&B length:4 atIndex:7];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)H + gemmRowDiv - 1) / gemmRowDiv, gemmTiles, 1) threadsPerThreadgroup:MTLSizeMake(bThreads, 1, 1)];
            } else {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGEMMB8];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->o.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->o.scales offset:0 atIndex:1];
                [enc setBytes:&l->o.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAttn offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutH offset:0 atIndex:4];
                [enc setBytes:&H length:4 atIndex:5];
                [enc setBytes:&Q length:4 atIndex:6];
                [enc setBytes:&B length:4 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((H + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            gm_barrier(enc, e);
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pPostAddBatch];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutH offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->postAttnNorm offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBX offset:0 atIndex:2];
            [enc setBytes:&H length:4 atIndex:3];
            [enc setBytes:&postEps length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            gm_barrier(enc, e);
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pRMSNormBatch];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBX offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->preFFNNorm offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBNorm offset:0 atIndex:2];
            [enc setBytes:&H length:4 atIndex:3];
            [enc setBytes:&preEps length:4 atIndex:4];
            [enc setBytes:&one length:4 atIndex:5];
            [enc setBytes:&one length:4 atIndex:6];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:7];
            [enc setBytes:&e->useTuned length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(1, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            gm_barrier(enc, e);
            if (e->useTuned) {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)gateUp];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpGate.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpGate.scales offset:0 atIndex:1];
                [enc setBytes:&l->mlpGate.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpUp.codes offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpUp.scales offset:0 atIndex:4];
                [enc setBytes:&l->mlpUp.scale2 length:4 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAct offset:0 atIndex:7];
                [enc setBytes:&I length:4 atIndex:8];
                [enc setBytes:&H length:4 atIndex:9];
                [enc setBytes:&B length:4 atIndex:10];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:11];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dActH offset:0 atIndex:12];
                [enc setBytes:&one length:4 atIndex:13];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)I + guRowDiv - 1) / guRowDiv, gateUpTiles, 1) threadsPerThreadgroup:MTLSizeMake(bThreads, 1, 1)];
            } else {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGateUpSwiGLUB8];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpGate.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpGate.scales offset:0 atIndex:1];
                [enc setBytes:&l->mlpGate.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpUp.codes offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpUp.scales offset:0 atIndex:4];
                [enc setBytes:&l->mlpUp.scale2 length:4 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBNorm offset:0 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAct offset:0 atIndex:7];
                [enc setBytes:&I length:4 atIndex:8];
                [enc setBytes:&H length:4 atIndex:9];
                [enc setBytes:&B length:4 atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((I + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            gm_barrier(enc, e);
            if (e->useTuned) {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)gemm];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpDown.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpDown.scales offset:0 atIndex:1];
                [enc setBytes:&l->mlpDown.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dActH offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutH offset:0 atIndex:4];
                [enc setBytes:&H length:4 atIndex:5];
                [enc setBytes:&I length:4 atIndex:6];
                [enc setBytes:&B length:4 atIndex:7];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)H + gemmRowDiv - 1) / gemmRowDiv, gemmTiles, 1) threadsPerThreadgroup:MTLSizeMake(bThreads, 1, 1)];
            } else {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGEMMB8];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpDown.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpDown.scales offset:0 atIndex:1];
                [enc setBytes:&l->mlpDown.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAct offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutH offset:0 atIndex:4];
                [enc setBytes:&H length:4 atIndex:5];
                [enc setBytes:&I length:4 atIndex:6];
                [enc setBytes:&B length:4 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((H + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            gm_barrier(enc, e);
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pPostAddBatch];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutH offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->postFFNNorm offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBX offset:0 atIndex:2];
            [enc setBytes:&H length:4 atIndex:3];
            [enc setBytes:&postEps length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            gm_barrier(enc, e);
        }
        if (runLMHead) {
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pRMSNormBatch];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBX offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->finalNorm offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBNorm offset:0 atIndex:2];
            [enc setBytes:&H length:4 atIndex:3];
            [enc setBytes:&preEps length:4 atIndex:4];
            [enc setBytes:&one length:4 atIndex:5];
            [enc setBytes:&zero length:4 atIndex:6];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:7];
            [enc setBytes:&e->useTuned length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(1, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            gm_barrier(enc, e);
            if (e->useTuned && B <= 8 && lmHeadFused != NULL && (lmHeadFused != e->pLMHeadArgmaxB8MMA || (V % 64 == 0))) {
                NSUInteger lmThr = (lmHeadFused == e->pLMHeadArgmaxB8MMA) ? 128 : bThreads;
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)lmHeadFused];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.codes offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.scales offset:0 atIndex:1];
                [enc setBytes:&e->lmHead.scale2 length:4 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:3];
                [enc setBytes:&V length:4 atIndex:4];
                [enc setBytes:&H length:4 atIndex:5];
                [enc setBytes:&B length:4 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Vals offset:0 atIndex:7];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Idx offset:0 atIndex:8];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)bArgGrid, 1, 1) threadsPerThreadgroup:MTLSizeMake(lmThr, 1, 1)];
            } else {
                if (e->useTuned) {
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)gemm];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.codes offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.scales offset:0 atIndex:1];
                    [enc setBytes:&e->lmHead.scale2 length:4 atIndex:2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:3];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBLMOut offset:0 atIndex:4];
                    [enc setBytes:&V length:4 atIndex:5];
                    [enc setBytes:&H length:4 atIndex:6];
                    [enc setBytes:&B length:4 atIndex:7];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)V + gemmRowDiv - 1) / gemmRowDiv, gemmTiles, 1) threadsPerThreadgroup:MTLSizeMake(bThreads, 1, 1)];
                } else {
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGEMMB8];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.codes offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.scales offset:0 atIndex:1];
                    [enc setBytes:&e->lmHead.scale2 length:4 atIndex:2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBNorm offset:0 atIndex:3];
                    [enc setBuffer:(__bridge id<MTLBuffer>)e->dBLMOut offset:0 atIndex:4];
                    [enc setBytes:&V length:4 atIndex:5];
                    [enc setBytes:&H length:4 atIndex:6];
                    [enc setBytes:&B length:4 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((V + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                gm_barrier(enc, e);
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pArgmaxBatchS1];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dBLMOut offset:0 atIndex:0];
                [enc setBytes:&V length:4 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Vals offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Idx offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)bArgGrid, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            gm_barrier(enc, e);
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pArgmaxBatchS2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Vals offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Idx offset:0 atIndex:1];
            [enc setBytes:&bArgGrid length:4 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBestIDs offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CFAbsoluteTime t1 = CFAbsoluteTimeGetCurrent();
        if (cb.error) { *err = gm_dup_err("Metal timed verify failed", cb.error); return 1; }
        if (outGpuMs) *outGpuMs = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        if (outWallMs) *outWallMs = (t1 - t0) * 1000.0;
        if (runLMHead && outBestIDs) memcpy(outBestIDs, gm_contents(e->dBestIDs), (size_t)B * sizeof(int));
        return 0;
    }
}

static int gm_run_gemm_parity_one(EosGlimmerMetalEngine *e, int B, float *outMaxErr, char **err) {
    @autoreleasepool {
        EosGlimmerMetalLayer *l = &e->layers[0];
        const int H = e->hidden, Q = e->qDim, KV = e->kvDim, I = e->inter;
        NSUInteger gemmTiles, gateUpTiles, qkvRowDiv, gemmRowDiv, guRowDiv, bThreads;
        void *gemm, *qkv, *gateUp, *lmHeadFused;
        gm_pick_batch_kernels(e, B, &gemm, &qkv, &gateUp, &lmHeadFused, &gemmRowDiv, &qkvRowDiv, &guRowDiv, &gemmTiles, &gateUpTiles, &bThreads);
        const int one = 1;
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)e->queue;

        // Input is already filled in dBNorm (B*H floats).
        float *refQ = (float*)calloc((size_t)B * Q, 4);
        float *refK = (float*)calloc((size_t)B * KV, 4);
        float *refV = (float*)calloc((size_t)B * KV, 4);
        float *refG = (float*)calloc((size_t)B * Q, 4);
        float *refO = (float*)calloc((size_t)B * H, 4);
        float *refGU = (float*)calloc((size_t)B * I, 4);
        float *refD = (float*)calloc((size_t)B * H, 4);

        // Reference via scalar b8 kernel in chunks of 8.
        for (int b0 = 0; b0 < B; b0 += 8) {
            int subB = (B - b0 < 8) ? (B - b0) : 8;
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pQKVGateB8];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->q.codes offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->q.scales offset:0 atIndex:1];
            [enc setBytes:&l->q.scale2 length:4 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->k.codes offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->k.scales offset:0 atIndex:4];
            [enc setBytes:&l->k.scale2 length:4 atIndex:5];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->v.codes offset:0 atIndex:6];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->v.scales offset:0 atIndex:7];
            [enc setBytes:&l->v.scale2 length:4 atIndex:8];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->gate.codes offset:0 atIndex:9];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->gate.scales offset:0 atIndex:10];
            [enc setBytes:&l->gate.scale2 length:4 atIndex:11];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBNorm offset:(NSUInteger)b0 * H * 4 atIndex:12];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:13];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutK offset:0 atIndex:14];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutV offset:0 atIndex:15];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutGate offset:0 atIndex:16];
            [enc setBytes:&Q length:4 atIndex:17];
            [enc setBytes:&KV length:4 atIndex:18];
            [enc setBytes:&H length:4 atIndex:19];
            [enc setBytes:&subB length:4 atIndex:20];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((2 * Q + 2 * KV + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGEMMB8];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->o.codes offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->o.scales offset:0 atIndex:1];
            [enc setBytes:&l->o.scale2 length:4 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBNorm offset:(NSUInteger)b0 * Q * 4 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutH offset:0 atIndex:4];
            [enc setBytes:&H length:4 atIndex:5];
            [enc setBytes:&Q length:4 atIndex:6];
            [enc setBytes:&subB length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((H + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGateUpSwiGLUB8];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpGate.codes offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpGate.scales offset:0 atIndex:1];
            [enc setBytes:&l->mlpGate.scale2 length:4 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpUp.codes offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpUp.scales offset:0 atIndex:4];
            [enc setBytes:&l->mlpUp.scale2 length:4 atIndex:5];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBNorm offset:(NSUInteger)b0 * H * 4 atIndex:6];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAct offset:0 atIndex:7];
            [enc setBytes:&I length:4 atIndex:8];
            [enc setBytes:&H length:4 atIndex:9];
            [enc setBytes:&subB length:4 atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((I + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGEMMB8];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpDown.codes offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpDown.scales offset:0 atIndex:1];
            [enc setBytes:&l->mlpDown.scale2 length:4 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAct offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBX offset:0 atIndex:4];
            [enc setBytes:&H length:4 atIndex:5];
            [enc setBytes:&I length:4 atIndex:6];
            [enc setBytes:&subB length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((H + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                free(refQ); free(refK); free(refV); free(refG); free(refO); free(refGU); free(refD);
                *err = gm_dup_err("ref b8 parity failed", cb.error);
                return 1;
            }
            memcpy(refQ + (size_t)b0 * Q, gm_contents(e->dBOutQ), (size_t)subB * Q * 4);
            memcpy(refK + (size_t)b0 * KV, gm_contents(e->dBOutK), (size_t)subB * KV * 4);
            memcpy(refV + (size_t)b0 * KV, gm_contents(e->dBOutV), (size_t)subB * KV * 4);
            memcpy(refG + (size_t)b0 * Q, gm_contents(e->dBOutGate), (size_t)subB * Q * 4);
            memcpy(refO + (size_t)b0 * H, gm_contents(e->dBOutH), (size_t)subB * H * 4);
            memcpy(refGU + (size_t)b0 * I, gm_contents(e->dBAct), (size_t)subB * I * 4);
            memcpy(refD + (size_t)b0 * H, gm_contents(e->dBX), (size_t)subB * H * 4);
        }

        // Now run tuned MMA kernels for full B.
        memset(gm_contents(e->dBOutQ), 0x7f, (size_t)B * Q * 4);
        memset(gm_contents(e->dBOutK), 0x7f, (size_t)B * KV * 4);
        memset(gm_contents(e->dBOutV), 0x7f, (size_t)B * KV * 4);
        memset(gm_contents(e->dBOutGate), 0x7f, (size_t)B * Q * 4);
        memset(gm_contents(e->dBOutH), 0x7f, (size_t)B * H * 4);
        memset(gm_contents(e->dBAct), 0x7f, (size_t)B * I * 4);
        memset(gm_contents(e->dBX), 0x7f, (size_t)B * H * 4);
        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            gm_f32_to_f16(enc, e, e->dBNorm, B * H);
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)qkv];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->q.codes offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->q.scales offset:0 atIndex:1];
            [enc setBytes:&l->q.scale2 length:4 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->k.codes offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->k.scales offset:0 atIndex:4];
            [enc setBytes:&l->k.scale2 length:4 atIndex:5];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->v.codes offset:0 atIndex:6];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->v.scales offset:0 atIndex:7];
            [enc setBytes:&l->v.scale2 length:4 atIndex:8];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->gate.codes offset:0 atIndex:9];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->gate.scales offset:0 atIndex:10];
            [enc setBytes:&l->gate.scale2 length:4 atIndex:11];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:12];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:13];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutK offset:0 atIndex:14];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutV offset:0 atIndex:15];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutGate offset:0 atIndex:16];
            [enc setBytes:&Q length:4 atIndex:17];
            [enc setBytes:&KV length:4 atIndex:18];
            [enc setBytes:&H length:4 atIndex:19];
            [enc setBytes:&B length:4 atIndex:20];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:21];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)(2 * Q + 2 * KV) + qkvRowDiv - 1) / qkvRowDiv, gemmTiles, 1) threadsPerThreadgroup:MTLSizeMake(bThreads, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)gemm];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->o.codes offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->o.scales offset:0 atIndex:1];
            [enc setBytes:&l->o.scale2 length:4 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutH offset:0 atIndex:4];
            [enc setBytes:&H length:4 atIndex:5];
            [enc setBytes:&Q length:4 atIndex:6];
            [enc setBytes:&B length:4 atIndex:7];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)H + gemmRowDiv - 1) / gemmRowDiv, gemmTiles, 1) threadsPerThreadgroup:MTLSizeMake(bThreads, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)gateUp];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpGate.codes offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpGate.scales offset:0 atIndex:1];
            [enc setBytes:&l->mlpGate.scale2 length:4 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpUp.codes offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpUp.scales offset:0 atIndex:4];
            [enc setBytes:&l->mlpUp.scale2 length:4 atIndex:5];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:6];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAct offset:0 atIndex:7];
            [enc setBytes:&I length:4 atIndex:8];
            [enc setBytes:&H length:4 atIndex:9];
            [enc setBytes:&B length:4 atIndex:10];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:11];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dActH offset:0 atIndex:12];
            [enc setBytes:&one length:4 atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)I + guRowDiv - 1) / guRowDiv, gateUpTiles, 1) threadsPerThreadgroup:MTLSizeMake(bThreads, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)gemm];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpDown.codes offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)l->mlpDown.scales offset:0 atIndex:1];
            [enc setBytes:&l->mlpDown.scale2 length:4 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dActH offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBX offset:0 atIndex:4];
            [enc setBytes:&H length:4 atIndex:5];
            [enc setBytes:&I length:4 atIndex:6];
            [enc setBytes:&B length:4 atIndex:7];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)H + gemmRowDiv - 1) / gemmRowDiv, gemmTiles, 1) threadsPerThreadgroup:MTLSizeMake(bThreads, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                free(refQ); free(refK); free(refV); free(refG); free(refO); free(refGU); free(refD);
                *err = gm_dup_err("tuned mma parity failed", cb.error);
                return 1;
            }
        }

        // Compute maxAbsErr for each output tensor.
        float *outs[7] = {
            (float*)gm_contents(e->dBOutQ),
            (float*)gm_contents(e->dBOutK),
            (float*)gm_contents(e->dBOutV),
            (float*)gm_contents(e->dBOutGate),
            (float*)gm_contents(e->dBOutH),
            (float*)gm_contents(e->dBAct),
            (float*)gm_contents(e->dBX),
        };
        float *refs[7] = { refQ, refK, refV, refG, refO, refGU, refD };
        size_t lens[7] = { (size_t)B * Q, (size_t)B * KV, (size_t)B * KV, (size_t)B * Q, (size_t)B * H, (size_t)B * I, (size_t)B * H };
        for (int k = 0; k < 7; ++k) {
            float mx = 0.0f;
            for (size_t i = 0; i < lens[k]; ++i) {
                float d = fabsf(outs[k][i] - refs[k][i]);
                if (!(d <= mx)) mx = (isnan(d) ? 1e30f : d);
            }
            outMaxErr[k] = mx;
        }
        free(refQ); free(refK); free(refV); free(refG); free(refO); free(refGU); free(refD);
        return 0;
    }
}

// Compares fused b8 online-argmax lm_head against full b8_mma logits + pArgmaxBatchS1/S2.
static int gm_check_lmhead_argmax_b8_parity(EosGlimmerMetalEngine *e, int B, int *outMatches, char **err) {
    @autoreleasepool {
        if (B < 1 || B > 8) { *err = gm_dup_msg("B must be 1..8"); return 1; }
        const int H = e->hidden, V = e->vocab, bArgGrid = 1024;
        if (V % 64 != 0) { *err = gm_dup_msg("V must be multiple of 64"); return 1; }
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)e->queue;
        int refIDs[8] = {0}, gotIDs[8] = {0};

        // 1) Reference: full logits via pGEMMB8MMA -> pArgmaxBatchS1 -> pArgmaxBatchS2.
        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            gm_f32_to_f16(enc, e, e->dBNorm, B * H);
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pGEMMB8MMA];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.codes offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.scales offset:0 atIndex:1];
            [enc setBytes:&e->lmHead.scale2 length:4 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBLMOut offset:0 atIndex:4];
            [enc setBytes:&V length:4 atIndex:5];
            [enc setBytes:&H length:4 atIndex:6];
            [enc setBytes:&B length:4 atIndex:7];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(V / 64), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pArgmaxBatchS1];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBLMOut offset:0 atIndex:0];
            [enc setBytes:&V length:4 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Vals offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Idx offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)bArgGrid, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pArgmaxBatchS2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Vals offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Idx offset:0 atIndex:1];
            [enc setBytes:&bArgGrid length:4 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBestIDs offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) { *err = gm_dup_err("ref lmhead parity failed", cb.error); return 1; }
            memcpy(refIDs, gm_contents(e->dBestIDs), (size_t)B * sizeof(int));
        }

        // 2) Fused online-argmax: selected lmHeadFused -> pArgmaxBatchS2.
        NSUInteger gemmTiles_lm, gateUpTiles_lm, qkvRowDiv_lm, gemmRowDiv_lm, guRowDiv_lm, lmThreads;
        void *gemm_lm, *qkv_lm, *gu_lm, *lmHeadFused;
        gm_pick_batch_kernels(e, B, &gemm_lm, &qkv_lm, &gu_lm, &lmHeadFused, &gemmRowDiv_lm, &qkvRowDiv_lm, &guRowDiv_lm, &gemmTiles_lm, &gateUpTiles_lm, &lmThreads);
        memset(gm_contents(e->dBestIDs), 0xff, (size_t)B * sizeof(int));
        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)lmHeadFused];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.codes offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->lmHead.scales offset:0 atIndex:1];
            [enc setBytes:&e->lmHead.scale2 length:4 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:3];
            [enc setBytes:&V length:4 atIndex:4];
            [enc setBytes:&H length:4 atIndex:5];
            [enc setBytes:&B length:4 atIndex:6];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Vals offset:0 atIndex:7];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Idx offset:0 atIndex:8];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dLut256 offset:0 atIndex:9];
            NSUInteger lmThr = (lmHeadFused == e->pLMHeadArgmaxB8MMA) ? 128 : lmThreads;
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)bArgGrid, 1, 1) threadsPerThreadgroup:MTLSizeMake(lmThr, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->pArgmaxBatchS2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Vals offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dArgmaxBS1Idx offset:0 atIndex:1];
            [enc setBytes:&bArgGrid length:4 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBestIDs offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) { *err = gm_dup_err("fused lmhead parity failed", cb.error); return 1; }
            memcpy(gotIDs, gm_contents(e->dBestIDs), (size_t)B * sizeof(int));
        }

        int m = 0;
        for (int b = 0; b < B; ++b) if (refIDs[b] == gotIDs[b]) m++;
        *outMatches = m;
        return 0;
    }
}

static int gm_append_kv_test(EosGlimmerMetalEngine *e, int chunk, int slotIdx, int isSliding, char **err) {
    @autoreleasepool {
        EosGlimmerMetalLayer *l = &e->layers[0];
        int savedSliding = l->isSliding;
        l->isSliding = isSliding;
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)e->queue;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        gm_append_kv_slot(enc, e, l, chunk, slotIdx);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        l->isSliding = savedSliding;
        if (cb.error) { *err = gm_dup_err("append kv test failed", cb.error); return 1; }
        return 0;
    }
}

// Compares tiled FA2 prefill kernel against scalar batch prefill kernel on layer 0.
static int gm_check_fa2_parity(EosGlimmerMetalEngine *e, int basePos, int B, int isSliding, int slotIdx, float *outMaxErr, char **err) {
    @autoreleasepool {
        EosGlimmerMetalLayer *l = &e->layers[0];
        const int nQ = e->nQ, nKV = e->nKV, hd = e->headDim, KV = e->kvDim;
        const int sw = e->slidingWindow, one = 1;
        const float attnScale = e->attnScale;
        const int effSlot = (slotIdx >= 0) ? slotIdx : 0;
        const int maxSlots = (slotIdx >= 0) ? (isSliding ? e->slotCapSlide : e->slotCapFull)
                                            : (isSliding ? e->slotCapSlide : l->slots);
        int *vs = (int*)gm_contents(e->dVerifyState);
        vs[0] = basePos;
        vs[1] = B;
        int G = nQ / nKV;
        size_t outLen = (size_t)B * nQ * hd;
        float *ref = (float*)malloc(outLen * 4);
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)e->queue;

        // Run scalar kernel.
        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)(l->isQ4KV ? e->pGQAPrefillQ4BatchDev : e->pGQAPrefillBatchDev)];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutGate offset:0 atIndex:1];
            if (l->isQ4KV) {
                NSUInteger cOff = (NSUInteger)((size_t)effSlot * (size_t)maxSlots * (size_t)nKV * 64);
                NSUInteger sOff = (NSUInteger)((size_t)effSlot * (size_t)maxSlots * (size_t)nKV * 8 * sizeof(uint16_t));
                [enc setBuffer:(__bridge id<MTLBuffer>)l->kCodes offset:cOff atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->kScales offset:sOff atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->vCodes offset:cOff atIndex:4];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->vScales offset:sOff atIndex:5];
            } else {
                NSUInteger kvOff = (NSUInteger)((size_t)effSlot * (size_t)maxSlots * (size_t)KV * 2);
                [enc setBuffer:(__bridge id<MTLBuffer>)l->kCache offset:kvOff atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->vCache offset:kvOff atIndex:3];
                [enc setBytes:&isSliding length:4 atIndex:10];
                [enc setBytes:&sw length:4 atIndex:11];
            }
            const NSUInteger extra = l->isQ4KV ? 2 : 0;
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAttn offset:0 atIndex:4+extra];
            [enc setBytes:&nQ length:4 atIndex:5+extra];
            [enc setBytes:&nKV length:4 atIndex:6+extra];
            [enc setBytes:&hd length:4 atIndex:7+extra];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dVerifyState offset:0 atIndex:8+extra];
            [enc setBytes:&maxSlots length:4 atIndex:9+extra];
            [enc setBytes:&attnScale length:4 atIndex:12];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:13];
            [enc setBytes:&one length:4 atIndex:14];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nQ, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) { free(ref); *err = gm_dup_err("scalar attn parity failed", cb.error); return 1; }
            memcpy(ref, gm_contents(e->dBAttn), outLen * 4);
        }

        // Run FA2 kernel.
        memset(gm_contents(e->dBAttn), 0x7f, outLen * 4);
        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)(l->isQ4KV ? e->pGQAPrefillFA2Q4BatchDev : e->pGQAPrefillFA2BatchDev)];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutQ offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBOutGate offset:0 atIndex:1];
            if (l->isQ4KV) {
                NSUInteger cOff = (NSUInteger)((size_t)effSlot * (size_t)maxSlots * (size_t)nKV * 64);
                NSUInteger sOff = (NSUInteger)((size_t)effSlot * (size_t)maxSlots * (size_t)nKV * 8 * sizeof(uint16_t));
                [enc setBuffer:(__bridge id<MTLBuffer>)l->kCodes offset:cOff atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->kScales offset:sOff atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->vCodes offset:cOff atIndex:4];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->vScales offset:sOff atIndex:5];
            } else {
                NSUInteger kvOff = (NSUInteger)((size_t)effSlot * (size_t)maxSlots * (size_t)KV * 2);
                [enc setBuffer:(__bridge id<MTLBuffer>)l->kCache offset:kvOff atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)l->vCache offset:kvOff atIndex:3];
                [enc setBytes:&isSliding length:4 atIndex:10];
                [enc setBytes:&sw length:4 atIndex:11];
            }
            const NSUInteger extra = l->isQ4KV ? 2 : 0;
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dBAttn offset:0 atIndex:4+extra];
            [enc setBytes:&nQ length:4 atIndex:5+extra];
            [enc setBytes:&nKV length:4 atIndex:6+extra];
            [enc setBytes:&hd length:4 atIndex:7+extra];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dVerifyState offset:0 atIndex:8+extra];
            [enc setBytes:&maxSlots length:4 atIndex:9+extra];
            [enc setBytes:&attnScale length:4 atIndex:12];
            [enc setBuffer:(__bridge id<MTLBuffer>)e->dXH offset:0 atIndex:13];
            [enc setBytes:&one length:4 atIndex:14];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nKV, (NSUInteger)((B * G + 15) / 16), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) { free(ref); *err = gm_dup_err("fa2 attn parity failed", cb.error); return 1; }
        }

        float *got = (float*)gm_contents(e->dBAttn);
        float mx = 0.0f;
        for (size_t i = 0; i < outLen; ++i) {
            float d = fabsf(got[i] - ref[i]);
            if (!(d <= mx)) mx = (isnan(d) ? 1e30f : d);
        }
        *outMaxErr = mx;
        free(ref);
        return 0;
    }
}
*/
import "C"

import (
	"errors"
	"fmt"
	"math"
	"math/rand"
	"os"
	"sort"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"m31labs.dev/eos/runtime/backends/metal"
)

const (
	metalMaxBatch   = int(C.gmMaxVerify)
	metalMaxPrefill = int(C.gmMaxPrefill)
)

// ErrMetalUnavailable indicates Apple Silicon Metal is unavailable on this host.
var ErrMetalUnavailable = errors.New("museglimmer: Apple Silicon Metal unavailable")

// MetalHardwareInfo reports Apple Silicon Metal device and unified memory details.
type MetalHardwareInfo struct {
	Available          bool   `json:"available"`
	DeviceName         string `json:"device_name"`
	UnifiedMemoryBytes uint64 `json:"unified_memory_bytes"`
	MaxBufferBytes     uint64 `json:"max_buffer_bytes"`
	HasUnifiedMemory   bool   `json:"has_unified_memory"`
}

// QueryMetalHardware returns the system default Metal GPU device metadata.
func QueryMetalHardware() (MetalHardwareInfo, error) {
	var ci C.EosGlimmerMetalInfo
	if C.gm_query_info(&ci) != 0 || ci.available == 0 {
		return MetalHardwareInfo{}, ErrMetalUnavailable
	}
	return MetalHardwareInfo{
		Available:          true,
		DeviceName:         C.GoString(&ci.name[0]),
		UnifiedMemoryBytes: uint64(ci.unifiedBytes),
		MaxBufferBytes:     uint64(ci.maxBufBytes),
		HasUnifiedMemory:   ci.hasUnified != 0,
	}, nil
}

type metalHostNVFP4 struct {
	codes  []byte
	scales []byte
	scale2 float32
	rows   int
	cols   int
}

func metalReadNVFP4Checked(store *SafetensorsStore, prefix string) (metalHostNVFP4, error) {
	c, infoC, err := store.ReadRaw(prefix + ".weight")
	if err != nil {
		return metalHostNVFP4{}, err
	}
	if len(infoC.Shape) != 2 {
		return metalHostNVFP4{}, fmt.Errorf("%s.weight must be rank 2, got %v", prefix, infoC.Shape)
	}
	rows := infoC.Shape[0]
	if rows <= 0 || len(c)%rows != 0 {
		return metalHostNVFP4{}, fmt.Errorf("%s.weight invalid shape %v byteLen=%d", prefix, infoC.Shape, len(c))
	}
	cols := (len(c) / rows) * 2
	s, _, err := store.ReadRaw(prefix + ".weight_scale")
	if err != nil {
		return metalHostNVFP4{}, err
	}
	if len(s) != rows*(cols/16) {
		return metalHostNVFP4{}, fmt.Errorf("%s.weight_scale length %d != %d", prefix, len(s), rows*(cols/16))
	}
	s2v, _, err := store.ReadFloat32(prefix + ".weight_scale_2")
	if err != nil {
		return metalHostNVFP4{}, err
	}
	if len(s2v) != 1 {
		return metalHostNVFP4{}, fmt.Errorf("%s.weight_scale_2 must be scalar, got len=%d", prefix, len(s2v))
	}
	return metalHostNVFP4{codes: c, scales: s, scale2: s2v[0], rows: rows, cols: cols}, nil
}

func metalSampleToken(logits []float32, temp, topP float64, rng *rand.Rand) int {
	if temp <= 0 {
		best := 0
		for i := 1; i < len(logits); i++ {
			if logits[i] > logits[best] {
				best = i
			}
		}
		return best
	}
	type cand struct {
		id int
		p  float64
	}
	maxL := math.Inf(-1)
	for _, v := range logits {
		if float64(v) > maxL {
			maxL = float64(v)
		}
	}
	cands := make([]cand, len(logits))
	sum := 0.0
	for i, v := range logits {
		p := math.Exp((float64(v) - maxL) / temp)
		cands[i] = cand{id: i, p: p}
		sum += p
	}
	sort.Slice(cands, func(i, j int) bool { return cands[i].p > cands[j].p })
	cutoff := sum * topP
	if topP <= 0 || topP > 1 {
		cutoff = sum
	}
	acc := 0.0
	keep := 0
	for i := range cands {
		acc += cands[i].p
		keep = i + 1
		if acc >= cutoff {
			break
		}
	}
	r := rng.Float64() * acc
	cur := 0.0
	for i := 0; i < keep; i++ {
		cur += cands[i].p
		if cur >= r {
			return cands[i].id
		}
	}
	return cands[0].id
}

func takeCErr(ce *C.char) error {
	if ce == nil {
		return nil
	}
	defer C.free(unsafe.Pointer(ce))
	return errors.New(C.GoString(ce))
}

// MetalEngine runs Muse Glimmer 1.5 NVFP4 weights natively on Apple Silicon Metal
// using shared buffers and one command buffer per step.
type MetalEngine struct {
	// Writers hold mu and briefly take statsMu to publish changes. Readers
	// can then sample stats even from an OnToken callback that holds mu.
	statsMu        sync.Mutex
	mixedFlashRows atomic.Uint64

	mu     sync.Mutex
	cfg    Config
	info   MetalHardwareInfo
	eng    *C.EosGlimmerMetalEngine
	seqLen int
	closed bool

	drafter         TokenDrafter
	dflashGPU       *dflash2MetalEngine
	dflashMask      []float32
	lastKVTokens    []int
	dflashCtxBase   int
	dflashCtxEnd    int
	msDFlashReady   bool
	msDFlash        *RealDFlash2Drafter
	msDFlashAnchors unsafe.Pointer
	msSpecSlots     []int
	msSpecPos       []int
	slotSeqLens     []int
	radixKV         *RadixKVManager
	vocab         int
	logitsBuf     []float32
	stats         GenerateStats
}

func glimmerMetalSource(hidden int) string {
	if os.Getenv("EOS_KUDA") == "all" && hidden == 6656 {
		return metal.KudaGlimmerMetalSource()
	}
	return metal.MuseGlimmerMetalSource()
}

// OpenMetalEngine loads Muse Glimmer 1.5 NVFP4 weights into Apple Silicon unified memory
// and compiles the Metal compute pipelines upfront.
func OpenMetalEngine(modelDir string, vramCapGiB float64, fullKVBits int) (*MetalEngine, error) {
	return OpenMetalEngineWithOptions(modelDir, SM120Options{VRAMCapGiB: vramCapGiB, FullKVBits: fullKVBits})
}

// OpenMetalEngineWithOptions accepts the shared context, precision and prefill
// options. Apple Silicon uses unified memory and up to 128 rows per prefill tile.
func OpenMetalEngineWithOptions(modelDir string, opts SM120Options) (*MetalEngine, error) {
	loadStart := time.Now()
	info, err := QueryMetalHardware()
	if err != nil {
		return nil, err
	}
	cfg, err := LoadConfigFile(modelDir + "/config.json")
	if err != nil {
		return nil, err
	}
	tc := cfg.TextConfig
	if tc.HeadDim != 128 || tc.NumKeyValueHeads < 1 || tc.NumAttentionHeads < 1 ||
		tc.NumAttentionHeads%tc.NumKeyValueHeads != 0 || tc.NumHiddenLayers < 1 ||
		tc.HiddenSize < 16 || tc.HiddenSize%16 != 0 || tc.IntermediateSize < 16 ||
		tc.IntermediateSize%16 != 0 || tc.VocabSize < 1 {
		return nil, fmt.Errorf("museglimmer metal: unsupported attention or projection geometry")
	}
	sw := tc.SlidingWindow
	if sw <= 0 {
		sw = 2048
	}
	fullKVBits := opts.FullKVBits
	if fullKVBits == 0 {
		fullKVBits = 4
	}
	if fullKVBits != 4 && fullKVBits != 16 {
		return nil, fmt.Errorf("museglimmer metal: full KV precision must be 4 or 16")
	}
	maxFull := opts.MaxFullSlots
	if maxFull <= 0 {
		maxFull = 2048
		if fullKVBits == 4 {
			maxFull = 32768
			if info.UnifiedMemoryBytes >= 32<<30 {
				maxFull = 131072
			}
		}
	}
	if tc.MaxPositionEmbeddings > 0 {
		maxFull = min(maxFull, tc.MaxPositionEmbeddings)
	}
	maxBatch := opts.MaxBatchSlots
	if maxBatch > 0 {
		maxBatch = min(maxBatch, 8)
	} else if info.UnifiedMemoryBytes >= 32<<30 && maxFull >= 4096 {
		maxBatch = 4
	} else {
		maxBatch = 1
	}
	slotCapFull := maxFull
	if maxBatch > 1 {
		slotCapFull = (maxFull / maxBatch) &^ 1
		if slotCapFull < 2 {
			return nil, fmt.Errorf("museglimmer metal: context %d too small for %d batch slots", maxFull, maxBatch)
		}
		maxFull = slotCapFull * maxBatch
	}
	if maxFull > math.MaxInt32/(tc.NumKeyValueHeads*tc.HeadDim) || sw > math.MaxInt32/(tc.NumKeyValueHeads*tc.HeadDim)-metalMaxPrefill {
		return nil, fmt.Errorf("museglimmer metal: context exceeds kernel index range")
	}
	maxRoPE := sw
	if maxRoPE < 2048 {
		maxRoPE = 2048
	}
	preEps := float32(cfg.TextConfig.RMSNormEps)
	postEps := float32(cfg.TextConfig.PostNormEps)
	if postEps <= 0 {
		postEps = preEps
	}
	qkScale := float32(cfg.TextConfig.QKScaleFactor)
	if qkScale == 0 {
		qkScale = 1.0
	}
	outMult := float32(cfg.TextConfig.OutputMultiplier)
	if outMult == 0 {
		outMult = 1.0
	}
	softcap := float32(cfg.TextConfig.FinalLogitSoftcapping)

	src := C.CString(glimmerMetalSource(cfg.TextConfig.HiddenSize))
	defer C.free(unsafe.Pointer(src))
	var cerr *C.char
	ce := C.gm_create(src, C.int(cfg.TextConfig.NumHiddenLayers),
		C.int(cfg.TextConfig.HiddenSize), C.int(cfg.TextConfig.IntermediateSize),
		C.int(cfg.TextConfig.NumAttentionHeads), C.int(cfg.TextConfig.NumKeyValueHeads),
		C.int(cfg.TextConfig.HeadDim), C.int(cfg.TextConfig.VocabSize),
		C.int(sw), C.int(maxFull), C.int(maxRoPE), C.int(fullKVBits),
		C.float(preEps), C.float(postEps), C.float(qkScale),
		C.float(outMult), C.float(softcap), &cerr)
	if ce == nil {
		return nil, fmt.Errorf("museglimmer metal init: %w", takeCErr(cerr))
	}
	slotCapSlide := int(ce.slidingRingSlots)
	if maxBatch > 1 && slotCapSlide > slotCapFull {
		slotCapSlide = max(sw+metalMaxPrefill-1, slotCapFull)
	}
	C.gm_configure_slots(ce, C.int(maxBatch), C.int(slotCapSlide), C.int(slotCapFull))

	e := &MetalEngine{
		cfg:         cfg,
		info:        info,
		eng:         ce,
		slotSeqLens: make([]int, maxBatch),
		vocab:       cfg.TextConfig.VocabSize,
		logitsBuf:   make([]float32, cfg.TextConfig.VocabSize),
	}
	if err := e.maybeInitPagedKVLocked(maxBatch, slotCapFull); err != nil {
		_ = e.Close()
		return nil, err
	}

	store, err := OpenSafetensorsDir(modelDir)
	if err != nil {
		_ = e.Close()
		return nil, err
	}
	defer store.Close()

	uploadMat := func(dst *C.EosGlimmerMetalMat, m metalHostNVFP4) error {
		var cErr *C.char
		rc := C.gm_set_mat(e.eng, dst,
			unsafe.Pointer(&m.codes[0]), C.size_t(len(m.codes)),
			unsafe.Pointer(&m.scales[0]), C.size_t(len(m.scales)),
			C.float(m.scale2), &cErr)
		if rc != 0 {
			return takeCErr(cErr)
		}
		return nil
	}

	embed, err := metalReadNVFP4Checked(store, "model.language_model.embed_tokens")
	if err != nil {
		_ = e.Close()
		return nil, err
	}
	if embed.rows != tc.VocabSize || embed.cols != tc.HiddenSize {
		_ = e.Close()
		return nil, fmt.Errorf("museglimmer metal: token embedding shape %dx%d, want %dx%d", embed.rows, embed.cols, tc.VocabSize, tc.HiddenSize)
	}
	if err := uploadMat(&e.eng.embed, embed); err != nil {
		_ = e.Close()
		return nil, err
	}
	lmHead, err := metalReadNVFP4Checked(store, "lm_head")
	if err != nil {
		_ = e.Close()
		return nil, err
	}
	if err := uploadMat(&e.eng.lmHead, lmHead); err != nil {
		_ = e.Close()
		return nil, err
	}
	finalNorm, _, err := store.ReadFloat32("model.language_model.norm.weight")
	if err != nil {
		_ = e.Close()
		return nil, err
	}
	e.eng.finalNorm = C.gm_alloc_shared(e.eng, C.size_t(len(finalNorm)*4), unsafe.Pointer(&finalNorm[0]), &cerr)
	if e.eng.finalNorm == nil {
		_ = e.Close()
		return nil, takeCErr(cerr)
	}

	// Precompute FP32 RoPE cos/sin table on CPU once into unified memory.
	slidingTheta := 500000.0
	for _, th := range cfg.TextConfig.LayerRopeTheta {
		if th > 0 {
			slidingTheta = th
			break
		}
	}
	hd := cfg.TextConfig.HeadDim
	half := hd / 2
	ropeTbl := make([]float32, maxRoPE*half*2)
	for pos := 0; pos < maxRoPE; pos++ {
		base := pos * half * 2
		for i := 0; i < half; i++ {
			freq := float64(pos) / math.Pow(slidingTheta, float64(2*i)/float64(hd))
			ropeTbl[base+i*2] = float32(math.Cos(freq))
			ropeTbl[base+i*2+1] = float32(math.Sin(freq))
		}
	}
	e.eng.ropeTable = C.gm_alloc_shared(e.eng, C.size_t(len(ropeTbl)*4), unsafe.Pointer(&ropeTbl[0]), &cerr)
	if e.eng.ropeTable == nil {
		_ = e.Close()
		return nil, takeCErr(cerr)
	}

	nL := cfg.TextConfig.NumHiddenLayers
	layersSlice := unsafe.Slice(e.eng.layers, nL)
	for li := 0; li < nL; li++ {
		pfx := fmt.Sprintf("model.language_model.layers.%d", li)
		inN, _, err := store.ReadFloat32(pfx + ".input_layernorm.weight")
		if err != nil {
			_ = e.Close()
			return nil, err
		}
		paN, _, err := store.ReadFloat32(pfx + ".post_attention_layernorm.weight")
		if err != nil {
			_ = e.Close()
			return nil, err
		}
		pfN, _, err := store.ReadFloat32(pfx + ".pre_feedforward_layernorm.weight")
		if err != nil {
			_ = e.Close()
			return nil, err
		}
		pffN, _, err := store.ReadFloat32(pfx + ".post_feedforward_layernorm.weight")
		if err != nil {
			_ = e.Close()
			return nil, err
		}
		isSlid := 0
		if li < len(cfg.TextConfig.LayerTypes) && cfg.TextConfig.LayerTypes[li] == "sliding_attention" {
			isSlid = 1
		}
		ropeT := float32(0)
		if li < len(cfg.TextConfig.LayerRopeTheta) {
			ropeT = float32(cfg.TextConfig.LayerRopeTheta[li])
		}
		if C.gm_set_layer_meta(e.eng, C.int(li),
			(*C.float)(&inN[0]), (*C.float)(&paN[0]), (*C.float)(&pfN[0]), (*C.float)(&pffN[0]),
			C.int(isSlid), C.float(ropeT), &cerr) != 0 {
			_ = e.Close()
			return nil, takeCErr(cerr)
		}
		cl := &layersSlice[li]
		for _, spec := range []struct {
			suffix string
			dst    *C.EosGlimmerMetalMat
		}{
			{".self_attn.q_proj", &cl.q},
			{".self_attn.k_proj", &cl.k},
			{".self_attn.v_proj", &cl.v},
			{".self_attn.gate_proj", &cl.gate},
			{".self_attn.o_proj", &cl.o},
			{".mlp.gate_proj", &cl.mlpGate},
			{".mlp.up_proj", &cl.mlpUp},
			{".mlp.down_proj", &cl.mlpDown},
		} {
			m, rerr := metalReadNVFP4Checked(store, pfx+spec.suffix)
			if rerr != nil {
				_ = e.Close()
				return nil, rerr
			}
			if uerr := uploadMat(spec.dst, m); uerr != nil {
				_ = e.Close()
				return nil, uerr
			}
		}
	}

	prefill := opts.PrefillBatch
	if prefill <= 0 {
		prefill = metalMaxPrefill
	}
	prefill = min(max(prefill, metalMaxBatch), metalMaxPrefill)
	if e.eng.useTuned == 0 {
		prefill = metalMaxBatch
	}
	e.stats = GenerateStats{
		KudaNormPair:     e.eng.pKudaNormPair != nil,
		KudaNVFP4:        e.eng.kudaDecode != 0 && e.eng.useTuned != 0,
		KudaMMA:          e.eng.kudaDecode != 0 && e.eng.useTuned != 0,
		KudaFlashPrefill: e.eng.kudaDecode != 0 && e.eng.useFA2 != 0,
		KudaMixedFlash:   e.eng.pKudaFlashSlots != nil,
		KudaAttention:    e.eng.kudaDecode != 0,
		KudaVocab:        e.eng.kudaDecode != 0,
		KudaSplitMerge:   e.eng.kudaDecode != 0,
		KudaKVAppend:     e.eng.kudaDecode != 0,
		FullKVBits:       fullKVBits,
		MaxFullSlots:     maxFull,
		MaxBatchSlots:    maxBatch,
		PrefillBatch:     prefill,
		DeviceName:       info.DeviceName,
		GPULayers:        nL,
		CPULayers:        0,
		LoadMS:           float64(time.Since(loadStart)) / float64(time.Millisecond),
		GPUUsedMiB:       float64(e.eng.usedBytes) / (1024 * 1024),
		LMHeadOnGPU:      true,
		GraphCaptured:    false,
	}
	return e, nil
}

func (e *MetalEngine) Config() Config { return e.cfg }

func (e *MetalEngine) Stats() GenerateStats {
	e.statsMu.Lock()
	st := e.stats
	e.statsMu.Unlock()
	st.KudaMixedFlashRows = e.mixedFlashRows.Load()
	return st
}

// MaxBatchSlots returns the number of disjoint KV slots available for continuous batching.
func (e *MetalEngine) MaxBatchSlots() int {
	if e == nil || e.eng == nil {
		return 0
	}
	return int(e.eng.maxBatchSlots)
}

// SlotContextCap returns the per-slot full-attention KV capacity.
func (e *MetalEngine) SlotContextCap() int {
	if e == nil || e.eng == nil {
		return 0
	}
	// The physical stride may end with a partial page. Keep that
	// storage for linear generation, but never admit it via the page table.
	if e.eng.usePagedKV != 0 {
		return int(e.eng.maxBlocksPerSlot) * PagedKVBlockSize
	}
	return int(e.eng.slotCapFull)
}

// SlotSlidingCap returns the per-slot sliding-attention ring capacity.
func (e *MetalEngine) SlotSlidingCap() int {
	if e == nil || e.eng == nil {
		return 0
	}
	return int(e.eng.slotCapSlide)
}

// SlotSlidingWindow returns the logical sliding attention window size.
func (e *MetalEngine) SlotSlidingWindow() int {
	if e == nil || e.eng == nil {
		return 0
	}
	return int(e.eng.slidingWindow)
}

// GenerateSlidingCap lets single-user greedy Generate retain GPU DFlash-2 and
// prefix caching across the full single-sequence context window on Apple Silicon.
func (e *MetalEngine) GenerateSlidingCap() int {
	if e == nil {
		return 0
	}
	return e.Stats().MaxFullSlots
}

func (e *MetalEngine) clearSlotsLocked() {
	// Single-sequence kernels write the same storage linearly. A previous
	// radix prefix must never be reused after those pages are overwritten.
	if e.radixKV != nil && e.radixKV.invalidatePages() {
		e.uploadBlockTableLocked()
	}
	for i := range e.slotSeqLens {
		e.slotSeqLens[i] = 0
		if e.dflashGPU != nil && e.msDFlashReady && i < e.dflashGPU.MaxSlots() {
			e.dflashGPU.ResetSlotContext(i)
		}
	}
	e.msSpecSlots = e.msSpecSlots[:0]
	e.msSpecPos = e.msSpecPos[:0]
}

func (e *MetalEngine) clearSingleLocked() {
	wasSingle := e.seqLen > 0 || len(e.lastKVTokens) > 0 || e.dflashCtxEnd > 0
	e.seqLen = 0
	e.lastKVTokens = nil
	e.dflashCtxBase = 0
	e.dflashCtxEnd = 0
	if wasSingle && e.dflashGPU != nil {
		e.dflashGPU.ResetContext()
	}
}

func (e *MetalEngine) maybeInitPagedKVLocked(maxBatch, slotCapFull int) error {
	if maxBatch <= 1 || os.Getenv("EOS_PAGED_KV") == "0" {
		return nil
	}
	maxBlocksPerSlot := slotCapFull / PagedKVBlockSize
	numBlocks := (maxBatch * slotCapFull) / PagedKVBlockSize
	if maxBlocksPerSlot < 1 || numBlocks < 1 {
		return nil
	}
	var cerr *C.char
	if C.gm_enable_paged_kv(e.eng, C.int(maxBlocksPerSlot), &cerr) != 0 {
		return takeCErr(cerr)
	}
	e.radixKV = NewRadixKVManager(maxBatch, numBlocks, maxBlocksPerSlot)
	e.uploadBlockTableLocked()
	return nil
}

// PagedKVEnabled reports whether block-table PagedAttention and RadixKV prefix
// sharing are active for full-attention layers on this MetalEngine.
func (e *MetalEngine) PagedKVEnabled() bool {
	if e == nil {
		return false
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.radixKV != nil && e.eng != nil && e.eng.usePagedKV != 0
}

// PagedKVStats returns live physical block pool and radix prefix cache metrics.
func (e *MetalEngine) PagedKVStats() PagedKVStats {
	if e == nil {
		return PagedKVStats{}
	}
	e.mu.Lock()
	mgr := e.radixKV
	e.mu.Unlock()
	if mgr == nil {
		return PagedKVStats{}
	}
	return mgr.Stats()
}

// RadixMatchAndPin matches full 16-token blocks of promptIDs against the radix
// prefix tree (leaving >=1 token un-matched for logits), pins them into slot,
// uploads the block table, and returns the matched token count.
func (e *MetalEngine) RadixMatchAndPin(slot int, promptIDs []int) int {
	if e == nil {
		return 0
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed || e.radixKV == nil || e.eng == nil {
		return 0
	}
	matched, _ := e.radixKV.MatchAndPin(slot, promptIDs)
	if slot >= 0 && slot < len(e.slotSeqLens) {
		e.slotSeqLens[slot] = matched
	}
	e.uploadBlockTableLocked()
	return matched
}

// RadixCommitSlot inserts newly completed aligned 16-token blocks from slot
// into the radix prefix tree and uploads the updated block table.
func (e *MetalEngine) RadixCommitSlot(slot int, tokens []int) {
	if e == nil {
		return
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed || e.radixKV == nil || e.eng == nil {
		return
	}
	e.radixKV.CommitRadixBlocks(slot, tokens)
	e.uploadBlockTableLocked()
}

func (e *MetalEngine) uploadBlockTableLocked() {
	if e.radixKV == nil || e.eng == nil || e.eng.dBlockTable == nil {
		return
	}
	flat := e.radixKV.BlockTableFlat()
	if len(flat) == 0 {
		return
	}
	dst := unsafe.Slice((*int32)(C.gm_contents(e.eng.dBlockTable)), len(flat))
	copy(dst, flat)
}

func (e *MetalEngine) preparePagedWritesLocked(slots, positions []int) error {
	if e.radixKV == nil {
		return nil
	}
	maxTarget := make(map[int]int, len(slots))
	for i, s := range slots {
		t := positions[i] + 1
		if t > maxTarget[s] {
			maxTarget[s] = t
		}
	}
	for s, targetLen := range maxTarget {
		cows, err := e.radixKV.EnsureBlocksForWrite(s, targetLen)
		if err != nil {
			return err
		}
		for _, pair := range cows {
			var cerr *C.char
			if C.gm_copy_kv_block(e.eng, C.int(pair[1]), C.int(pair[0]), &cerr) != 0 {
				return takeCErr(cerr)
			}
		}
	}
	e.uploadBlockTableLocked()
	return nil
}

func (e *MetalEngine) ResetSlot(slot int) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if slot >= 0 && slot < len(e.slotSeqLens) {
		e.slotSeqLens[slot] = 0
		if e.radixKV != nil {
			e.radixKV.ReleaseSlot(slot)
			e.uploadBlockTableLocked()
		}
		if e.dflashGPU != nil && e.msDFlashReady && slot < e.dflashGPU.MaxSlots() {
			e.dflashGPU.ResetSlotContext(slot)
		}
	}
}

// SetSlotSeqLen explicitly updates the committed KV length for `slot` (e.g., after
// verifying speculative tokens proposed for multiple slots in StepSpecBatchSlots).
func (e *MetalEngine) SetSlotSeqLen(slot, seqLen int) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if slot >= 0 && slot < len(e.slotSeqLens) && seqLen >= 0 && (e.eng == nil || seqLen <= e.SlotContextCap()) {
		e.slotSeqLens[slot] = seqLen
		if e.radixKV != nil {
			e.radixKV.SetSlotLen(slot, seqLen)
		}
	}
}

// PrefillSlot prefills promptIDs into disjoint KV partition `slot` and returns the first greedy token.
func (e *MetalEngine) PrefillSlot(slot int, promptIDs []int, overrides map[int][]float32) (int, error) {
	return e.PrefillSlotReuse(slot, promptIDs, 0, overrides)
}

func (e *MetalEngine) msDFlashEnabledLocked() bool {
	return e.msDFlashReady && e.dflashGPU != nil && e.eng != nil && os.Getenv("EOS_MULTISLOT_DFLASH") != "0" && os.Getenv("EOS_DFLASH2_NO_MULTISLOT") != "1"
}

func (e *MetalEngine) ingestCommittedRunLocked(slot, startRow, startPos, count int) {
	if !e.msDFlashEnabledLocked() || count <= 0 || slot < 0 || slot >= e.dflashGPU.MaxSlots() {
		return
	}
	if e.eng.dTaps == nil {
		return
	}
	cur := e.dflashGPU.SlotContextLen(slot)
	// Skip rows already ingested; require contiguous start to stay exact.
	if startPos < cur {
		skip := cur - startPos
		if skip >= count {
			return
		}
		startRow += skip
		startPos += skip
		count -= skip
	}
	if startPos != cur {
		// Context fell out of sync; keep slot disabled until reset/reuse.
		return
	}
	_ = e.dflashGPU.IngestSlotContextDevice(slot, e.eng.dTaps, metalMaxPrefill, startRow, count)
}

func (e *MetalEngine) syncSlotDFlashPrefixLocked(slot, reuse int) {
	if !e.msDFlashEnabledLocked() || slot < 0 || slot >= e.dflashGPU.MaxSlots() {
		return
	}
	if reuse == 0 {
		e.dflashGPU.ResetSlotContext(slot)
		return
	}
	cur := e.dflashGPU.SlotContextLen(slot)
	win := e.dflashGPU.ContextWindow()
	if reuse == cur {
		return
	}
	if reuse < cur && cur <= win {
		e.dflashGPU.TruncateSlotContext(slot, reuse)
		return
	}
	e.dflashGPU.ResetSlotContext(slot)
}

// MultiSlotDFlashReady reports whether GPU multi-slot DFlash-2 drafting is active.
func (e *MetalEngine) MultiSlotDFlashReady() bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.msDFlashEnabledLocked()
}

// DraftMultiSlot proposes up to maxDraft speculative tokens per slot in a single
// batched Metal DFlash-2 command buffer. Slots whose DFlash context length does
// not match the target slotSeqLen return nil for that slot (graceful skip).
func (e *MetalEngine) DraftMultiSlot(slots, anchorToks []int, maxDraft int) ([][]int, error) {
	if len(slots) == 0 || len(slots) != len(anchorToks) || maxDraft <= 0 {
		return nil, nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed || e.eng == nil || !e.msDFlashEnabledLocked() {
		return nil, nil
	}
	out := make([][]int, len(slots))
	validIdx := make([]int, 0, len(slots))
	validSlots := make([]int, 0, len(slots))
	validAnchors := make([]int, 0, len(slots))
	for i, s := range slots {
		if s < 0 || s >= e.dflashGPU.MaxSlots() || s >= len(e.slotSeqLens) {
			continue
		}
		tok := anchorToks[i]
		if tok < 0 || tok >= e.vocab {
			continue
		}
		if e.dflashGPU.SlotContextLen(s) != e.slotSeqLens[s] {
			continue
		}
		validIdx = append(validIdx, i)
		validSlots = append(validSlots, s)
		validAnchors = append(validAnchors, tok)
	}
	if len(validSlots) == 0 {
		return out, nil
	}
	count := min(maxDraft, (metalMaxBatch/len(validSlots))-1)
	if count <= 0 {
		return out, nil
	}
	h := e.cfg.TextConfig.HiddenSize
	if e.msDFlashAnchors == nil {
		var cerr *C.char
		e.msDFlashAnchors = C.gm_alloc_shared(e.eng, C.size_t(metalMaxBatch*h*4), nil, &cerr)
		if e.msDFlashAnchors == nil {
			return nil, takeCErr(cerr)
		}
	}
	dstBase := C.gm_contents(e.msDFlashAnchors)
	srcNorm := C.gm_contents(e.eng.dNorm)
	rowBytes := h * 4
	for j, tok := range validAnchors {
		var cerr *C.char
		if C.gm_embed_anchor(e.eng, C.int(tok), &cerr) != 0 {
			return nil, takeCErr(cerr)
		}
		copy(unsafe.Slice((*byte)(unsafe.Add(dstBase, j*rowBytes)), rowBytes), unsafe.Slice((*byte)(srcNorm), rowBytes))
	}
	mult := float32(1.0)
	softcap := float32(0)
	if e.msDFlash != nil {
		mult = e.msDFlash.Config.DFlashConfig.EffectiveOutputMultiplier()
		softcap = e.msDFlash.Config.DFlashConfig.EffectiveFinalLogitSoftcapping()
	}
	drafts, err := e.dflashGPU.DraftBatchMultiSlot(validSlots, e.msDFlashAnchors, validAnchors, count, mult, softcap)
	if err != nil {
		return nil, err
	}
	for j, origIdx := range validIdx {
		if j >= len(drafts) {
			break
		}
		d := drafts[j]
		if len(d) > count {
			d = d[:count]
		}
		for k, id := range d {
			if id < 0 || id >= e.vocab {
				d = d[:k]
				break
			}
		}
		out[origIdx] = d
	}
	return out, nil
}

// CommitMultiSlotDraft ingests the accepted contiguous tap rows for `slot` from
// the most recent StepSpecBatchSlots call so DFlash-2 context stays aligned with
// the target KV length.
func (e *MetalEngine) CommitMultiSlotDraft(slot, newSeqLen int) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if !e.msDFlashEnabledLocked() || slot < 0 || slot >= e.dflashGPU.MaxSlots() || e.eng.dTaps == nil {
		return
	}
	cur := e.dflashGPU.SlotContextLen(slot)
	if newSeqLen < cur {
		if cur <= e.dflashGPU.ContextWindow() {
			e.dflashGPU.TruncateSlotContext(slot, newSeqLen)
		} else {
			e.dflashGPU.ResetSlotContext(slot)
		}
		return
	}
	if newSeqLen == cur || len(e.msSpecSlots) == 0 {
		return
	}
	// Walk contiguous matching runs belonging to `slot` within [cur, newSeqLen).
	runStart := -1
	runPos := -1
	runLen := 0
	flush := func() {
		if runLen > 0 {
			e.ingestCommittedRunLocked(slot, runStart, runPos, runLen)
			runStart = -1
			runPos = -1
			runLen = 0
		}
	}
	for i, s := range e.msSpecSlots {
		p := e.msSpecPos[i]
		if s == slot && p >= cur && p < newSeqLen {
			if runLen > 0 && p == runPos+runLen {
				runLen++
			} else {
				flush()
				runStart = i
				runPos = p
				runLen = 1
			}
		} else {
			flush()
		}
	}
	flush()
}

func (e *MetalEngine) preloadOverridesLocked(toks []int, baseOff int, overrides map[int][]float32) (bool, error) {
	if len(overrides) == 0 {
		return false, nil
	}
	hasOv := false
	for i := range toks {
		if _, ok := overrides[baseOff+i]; ok {
			hasOv = true
			break
		}
	}
	if !hasOv {
		return false, nil
	}
	h := e.cfg.TextConfig.HiddenSize
	xHost := make([]float32, len(toks)*h)
	for i, tid := range toks {
		if ov, ok := overrides[baseOff+i]; ok {
			if len(ov) != h {
				return false, fmt.Errorf("Metal embedding override at %d has len %d != %d", baseOff+i, len(ov), h)
			}
			copy(xHost[i*h:(i+1)*h], ov)
		} else {
			codes := unsafe.Slice((*byte)(unsafe.Add(C.gm_contents(e.eng.embed.codes), tid*(h/2))), h/2)
			scales := unsafe.Slice((*byte)(unsafe.Add(C.gm_contents(e.eng.embed.scales), tid*(h/16))), h/16)
			row, derr := DequantNVFP4(codes, scales, float32(e.eng.embed.scale2), 1, h)
			if derr != nil {
				return false, derr
			}
			copy(xHost[i*h:(i+1)*h], row)
		}
	}
	C.gm_preload_bx(e.eng, (*C.float)(&xHost[0]), C.int(len(toks)))
	return true, nil
}

// PrefillSlotReuse prefills promptIDs into disjoint KV partition `slot`, skipping
// the first `reuse` tokens when they are safely resident in the slot's KV cache.
func (e *MetalEngine) PrefillSlotReuse(slot int, promptIDs []int, reuse int, overrides map[int][]float32) (int, error) {
	if len(promptIDs) == 0 {
		return 0, fmt.Errorf("promptIDs is empty")
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed || e.eng == nil {
		return 0, fmt.Errorf("MetalEngine is closed")
	}
	maxSlots := int(e.eng.maxBatchSlots)
	slotCapFull := e.SlotContextCap()
	slotCapSlide := int(e.eng.slotCapSlide)
	sw := int(e.eng.slidingWindow)
	if slot < 0 || slot >= maxSlots {
		return 0, fmt.Errorf("Metal slot %d out of range [0,%d)", slot, maxSlots)
	}
	if len(promptIDs) > slotCapFull {
		return 0, fmt.Errorf("Metal slot prompt (%d) exceeds slot context (%d)", len(promptIDs), slotCapFull)
	}
	for _, id := range promptIDs {
		if id < 0 || id >= e.vocab {
			return 0, fmt.Errorf("Metal prompt token %d outside [0,%d)", id, e.vocab)
		}
	}
	e.clearSingleLocked()

	off := 0
	if reuse > 0 && reuse < len(promptIDs) {
		if okReuse, ok := ComputeLongPrefixReuse(e.slotSeqLens[slot], slotCapSlide, sw, slotCapFull, reuse, 0, 0, false); ok && okReuse == reuse {
			off = reuse
			e.slotSeqLens[slot] = reuse
		} else {
			e.slotSeqLens[slot] = 0
		}
	} else {
		e.slotSeqLens[slot] = 0
	}
	e.syncSlotDFlashPrefixLocked(slot, off)
	wantMSTaps := e.msDFlashEnabledLocked() && e.eng.dTaps != nil
	if wantMSTaps {
		e.eng.captureTaps = 1
		defer func() { e.eng.captureTaps = 0 }()
	}
	dfWin := 0
	if wantMSTaps {
		dfWin = e.dflashGPU.ContextWindow()
	}

	maxHead := metalMaxBatch
	if e.eng.useTuned == 0 && maxHead > 8 {
		maxHead = 8
	}
	// This mode changes the tile containing the final token. Keep it
	// opt-in so callers can request the original reduction order.
	lastRow := e.eng.kudaDecode != 0 && e.eng.fullKVBits == 4 && e.eng.useTuned != 0 &&
		e.eng.useFA2 != 0 && os.Getenv("EOS_GLIMMER_METAL_Q4_LAST_ROW") == "1"
	cTokens := make([]C.int, metalMaxPrefill)
	cPreds := make([]C.int, maxHead)
	firstTok := 0
	for off < len(promptIDs) {
		rem := len(promptIDs) - off
		batchLen := min(rem, e.stats.PrefillBatch)
		if rem > maxHead && !lastRow {
			batchLen = min(batchLen, rem-1)
		}
		isLast := batchLen == rem
		for i := 0; i < batchLen; i++ {
			cTokens[i] = C.int(promptIDs[off+i])
		}
		if _, err := e.preloadOverridesLocked(promptIDs[off:off+batchLen], off, overrides); err != nil {
			return 0, err
		}
		hl := C.int(C.gmHeadNone)
		predRow := batchLen - 1
		if isLast {
			hl = C.gmHeadAll
			if lastRow && batchLen > maxHead {
				hl = C.gmHeadLast
				predRow = 0
			}
		}
		var cerr *C.char
		if e.radixKV != nil {
			if err := e.preparePagedWritesLocked([]int{slot}, []int{off + batchLen - 1}); err != nil {
				return 0, err
			}
			if baseBlk, ok := e.radixKV.IsSlotRangeContiguous(slot, off+batchLen); ok {
				e.eng.fullSlotBaseRow = C.int(baseBlk * PagedKVBlockSize)
			} else {
				e.eng.fullSlotBaseRow = -1
				// Non-contiguous paged slot: run through paged mixed-batch path.
				pSlots := make([]C.int, batchLen)
				pPos := make([]C.int, batchLen)
				for i := 0; i < batchLen; i++ {
					pSlots[i] = C.int(slot)
					pPos[i] = C.int(off + i)
				}
				var lPtr, prPtr *C.int
				var lRows []C.int
				nL := C.int(0)
				if isLast {
					lRows = []C.int{C.int(batchLen - 1)}
					lPtr = &lRows[0]
					prPtr = &cPreds[predRow]
					nL = 1
				}
				if C.gm_step_slots_mixed(e.eng, &pSlots[0], &pPos[0], &cTokens[0], C.int(batchLen), lPtr, nL, prPtr, &cerr) != 0 {
					e.slotSeqLens[slot] = 0
					e.radixKV.ReleaseSlot(slot)
					e.uploadBlockTableLocked()
					if wantMSTaps {
						e.dflashGPU.ResetSlotContext(slot)
					}
					return 0, takeCErr(cerr)
				}
				if C.gm_mixed_flash(e.eng, C.int(batchLen)) != 0 {
					e.mixedFlashRows.Add(uint64(batchLen))
				}
				goto afterPrefillChunk
			}
		} else {
			e.eng.fullSlotBaseRow = -1
		}
		if C.gm_verify_batch_slot(e.eng, C.int(slot), C.int(off), &cTokens[0], C.int(batchLen), hl, &cPreds[0], &cerr) != 0 {
			e.eng.fullSlotBaseRow = -1
			e.slotSeqLens[slot] = 0
			if e.radixKV != nil {
				e.radixKV.ReleaseSlot(slot)
				e.uploadBlockTableLocked()
			}
			if wantMSTaps {
				e.dflashGPU.ResetSlotContext(slot)
			}
			return 0, takeCErr(cerr)
		}
		e.eng.fullSlotBaseRow = -1
	afterPrefillChunk:
		if wantMSTaps && (dfWin <= 0 || off+batchLen > len(promptIDs)-dfWin) {
			e.ingestCommittedRunLocked(slot, 0, off, batchLen)
		}
		off += batchLen
		e.slotSeqLens[slot] = off
		if isLast {
			firstTok = int(cPreds[predRow])
		}
	}
	return firstTok, nil
}

// StepBatchSlots advances up to maxBatchSlots active slots simultaneously in one Metal 4 command buffer.
func (e *MetalEngine) StepBatchSlots(slots []int, tokenIDs []int) ([]int, error) {
	if len(slots) == 0 || len(slots) != len(tokenIDs) {
		return nil, fmt.Errorf("invalid StepBatchSlots args")
	}
	if len(slots) > 8 {
		return nil, fmt.Errorf("Metal batch %d exceeds 8", len(slots))
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed || e.eng == nil {
		return nil, fmt.Errorf("MetalEngine is closed")
	}
	maxSlots := int(e.eng.maxBatchSlots)
	slotCapFull := e.SlotContextCap()
	if len(slots) > maxSlots {
		return nil, fmt.Errorf("Metal batch %d exceeds maxBatchSlots %d", len(slots), maxSlots)
	}
	var seen uint32
	cSlots := make([]C.int, len(slots))
	cPos := make([]C.int, len(slots))
	cToks := make([]C.int, len(slots))
	cPreds := make([]C.int, len(slots))
	for i, s := range slots {
		if s < 0 || s >= maxSlots || seen&(1<<uint(s)) != 0 {
			return nil, fmt.Errorf("invalid or duplicate Metal slot %d", s)
		}
		seen |= 1 << uint(s)
		tok := tokenIDs[i]
		if tok < 0 || tok >= e.vocab {
			return nil, fmt.Errorf("Metal token %d outside [0,%d)", tok, e.vocab)
		}
		if e.slotSeqLens[s] >= slotCapFull {
			return nil, fmt.Errorf("Metal slot %d exceeded context cap %d", s, slotCapFull)
		}
		cSlots[i] = C.int(s)
		cPos[i] = C.int(e.slotSeqLens[s])
		cToks[i] = C.int(tok)
	}
	e.clearSingleLocked()
	if e.radixKV != nil {
		posSlice := make([]int, len(slots))
		for i, s := range slots {
			posSlice[i] = e.slotSeqLens[s]
		}
		if err := e.preparePagedWritesLocked(slots, posSlice); err != nil {
			return nil, err
		}
	}
	wantMSTaps := e.msDFlashEnabledLocked() && e.eng.dTaps != nil
	if wantMSTaps {
		e.eng.captureTaps = 1
		defer func() { e.eng.captureTaps = 0 }()
	}
	var cerr *C.char
	if C.gm_step_slots(e.eng, &cSlots[0], &cPos[0], &cToks[0], C.int(len(slots)), &cPreds[0], &cerr) != 0 {
		return nil, takeCErr(cerr)
	}
	out := make([]int, len(slots))
	for i, s := range slots {
		if wantMSTaps {
			e.ingestCommittedRunLocked(s, i, e.slotSeqLens[s], 1)
		}
		e.slotSeqLens[s]++
		out[i] = int(cPreds[i])
	}
	return out, nil
}

// StepSpecBatchSlots advances up to 16 (slot, pos, tokenID) speculative rows simultaneously
// in a single Metal 4 command buffer (using b64_mma when len > 8 and b8_mma otherwise).
// Callers are responsible for updating committed sequence lengths via SetSlotSeqLen.
func (e *MetalEngine) StepSpecBatchSlots(slots, positions, tokenIDs []int) ([]int, error) {
	n := len(slots)
	if n == 0 || n != len(positions) || n != len(tokenIDs) {
		return nil, fmt.Errorf("invalid StepSpecBatchSlots args")
	}
	if n > metalMaxBatch {
		return nil, fmt.Errorf("Metal spec batch %d exceeds %d", n, metalMaxBatch)
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed || e.eng == nil {
		return nil, fmt.Errorf("MetalEngine is closed")
	}
	if e.eng.useTuned == 0 && n > 8 {
		return nil, fmt.Errorf("untuned Metal spec batch %d exceeds 8", n)
	}
	maxSlots := int(e.eng.maxBatchSlots)
	slotCapFull := e.SlotContextCap()
	type slotPos struct{ slot, pos int }
	seen := make(map[slotPos]bool, n)
	cSlots := make([]C.int, n)
	cPos := make([]C.int, n)
	cToks := make([]C.int, n)
	cPreds := make([]C.int, n)
	for i := 0; i < n; i++ {
		s, p, tok := slots[i], positions[i], tokenIDs[i]
		if s < 0 || s >= maxSlots {
			return nil, fmt.Errorf("invalid Metal slot %d", s)
		}
		if p < 0 || p >= slotCapFull {
			return nil, fmt.Errorf("Metal slot %d position %d outside [0,%d)", s, p, slotCapFull)
		}
		if tok < 0 || tok >= e.vocab {
			return nil, fmt.Errorf("Metal token %d outside [0,%d)", tok, e.vocab)
		}
		sp := slotPos{slot: s, pos: p}
		if seen[sp] {
			return nil, fmt.Errorf("duplicate Metal (slot=%d, pos=%d) in StepSpecBatchSlots", s, p)
		}
		seen[sp] = true
		cSlots[i] = C.int(s)
		cPos[i] = C.int(p)
		cToks[i] = C.int(tok)
	}
	e.clearSingleLocked()
	if e.radixKV != nil {
		if err := e.preparePagedWritesLocked(slots, positions); err != nil {
			return nil, err
		}
	}
	wantMSTaps := e.msDFlashEnabledLocked() && e.eng.dTaps != nil
	if wantMSTaps {
		e.eng.captureTaps = 1
		defer func() { e.eng.captureTaps = 0 }()
	}
	var cerr *C.char
	if C.gm_step_slots(e.eng, &cSlots[0], &cPos[0], &cToks[0], C.int(n), &cPreds[0], &cerr) != 0 {
		return nil, takeCErr(cerr)
	}
	if wantMSTaps {
		e.msSpecSlots = append(e.msSpecSlots[:0], slots...)
		e.msSpecPos = append(e.msSpecPos[:0], positions...)
	} else {
		e.msSpecSlots = e.msSpecSlots[:0]
		e.msSpecPos = e.msSpecPos[:0]
	}
	out := make([]int, n)
	for i := 0; i < n; i++ {
		out[i] = int(cPreds[i])
	}
	return out, nil
}

// MaxMixedBatchTokens returns the maximum number of (slot, pos, tokenID) rows
// that StepMixedBatchSlots can evaluate in a single Metal 4 command buffer.
func (e *MetalEngine) MaxMixedBatchTokens() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed || e.eng == nil {
		return 0
	}
	if e.eng.useTuned == 0 {
		return 8
	}
	return metalMaxPrefill
}

// StepMixedBatchSlots evaluates 1..MaxMixedBatchTokens() arbitrary (slot, pos, tokenID)
// rows in one Metal 4 command buffer and computes greedy argmax only for row indices
// in logitRows (len(logitRows) <= 16). It does NOT mutate slotSeqLens.
func (e *MetalEngine) StepMixedBatchSlots(slots, positions, tokenIDs, logitRows []int) ([]int, error) {
	n := len(slots)
	if n == 0 || n != len(positions) || n != len(tokenIDs) {
		return nil, fmt.Errorf("invalid StepMixedBatchSlots args")
	}
	numL := len(logitRows)
	if numL > metalMaxBatch {
		return nil, fmt.Errorf("Metal mixed batch logitRows %d exceeds %d", numL, metalMaxBatch)
	}
	for _, r := range logitRows {
		if r < 0 || r >= n {
			return nil, fmt.Errorf("Metal mixed batch logitRow %d out of range [0,%d)", r, n)
		}
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed || e.eng == nil {
		return nil, fmt.Errorf("MetalEngine is closed")
	}
	maxB := metalMaxPrefill
	if e.eng.useTuned == 0 {
		maxB = 8
	}
	if n > maxB {
		return nil, fmt.Errorf("Metal mixed batch %d exceeds %d", n, maxB)
	}
	maxSlots := int(e.eng.maxBatchSlots)
	slotCapFull := e.SlotContextCap()
	slotCapSlide := int(e.eng.slotCapSlide)
	sw := int(e.eng.slidingWindow)
	type slotPos struct{ slot, pos int }
	seen := make(map[slotPos]bool, n)
	minPos := make(map[int]int, maxSlots)
	maxPos := make(map[int]int, maxSlots)
	cSlots := make([]C.int, n)
	cPos := make([]C.int, n)
	cToks := make([]C.int, n)
	for i := 0; i < n; i++ {
		s, p, tok := slots[i], positions[i], tokenIDs[i]
		if s < 0 || s >= maxSlots {
			return nil, fmt.Errorf("invalid Metal slot %d", s)
		}
		if p < 0 || p >= slotCapFull {
			return nil, fmt.Errorf("Metal slot %d position %d outside [0,%d)", s, p, slotCapFull)
		}
		if tok < 0 || tok >= e.vocab {
			return nil, fmt.Errorf("Metal token %d outside [0,%d)", tok, e.vocab)
		}
		sp := slotPos{slot: s, pos: p}
		if seen[sp] {
			return nil, fmt.Errorf("duplicate Metal (slot=%d, pos=%d) in StepMixedBatchSlots", s, p)
		}
		seen[sp] = true
		if cur, ok := minPos[s]; !ok || p < cur {
			minPos[s] = p
		}
		if cur, ok := maxPos[s]; !ok || p > cur {
			maxPos[s] = p
		}
		cSlots[i] = C.int(s)
		cPos[i] = C.int(p)
		cToks[i] = C.int(tok)
	}
	if slotCapSlide > 0 {
		for s, mx := range maxPos {
			mn := minPos[s]
			span := mx - mn + 1
			if span > slotCapSlide {
				return nil, fmt.Errorf("Metal mixed batch slot %d span %d exceeds sliding cap %d", s, span, slotCapSlide)
			}
			if sw > 0 && mx >= sw {
				safeSpan := max(1, slotCapSlide-sw+1)
				if span > safeSpan {
					return nil, fmt.Errorf("Metal mixed batch slot %d wrapped span %d exceeds safe sliding span %d (cap=%d win=%d)", s, span, safeSpan, slotCapSlide, sw)
				}
			}
		}
	}
	var cLogitPtr *C.int
	var cPredPtr *C.int
	var cLogit []C.int
	var cPreds []C.int
	if numL > 0 {
		cLogit = make([]C.int, numL)
		cPreds = make([]C.int, numL)
		for i, r := range logitRows {
			cLogit[i] = C.int(r)
		}
		cLogitPtr = &cLogit[0]
		cPredPtr = &cPreds[0]
	}
	e.clearSingleLocked()
	if e.radixKV != nil {
		if err := e.preparePagedWritesLocked(slots, positions); err != nil {
			return nil, err
		}
	}
	wantMSTaps := e.msDFlashEnabledLocked() && e.eng.dTaps != nil
	if wantMSTaps {
		e.eng.captureTaps = 1
		defer func() { e.eng.captureTaps = 0 }()
	}
	var cerr *C.char
	singleContig := n >= 16 && numL == 0
	if singleContig {
		s0, p0 := slots[0], positions[0]
		for i := 1; i < n; i++ {
			if slots[i] != s0 || positions[i] != p0+i {
				singleContig = false
				break
			}
		}
	}
	if singleContig && e.radixKV != nil {
		if baseBlk, ok := e.radixKV.IsSlotRangeContiguous(slots[0], positions[0]+n); ok {
			e.eng.fullSlotBaseRow = C.int(baseBlk * PagedKVBlockSize)
		} else {
			singleContig = false
		}
	} else {
		e.eng.fullSlotBaseRow = -1
	}
	if singleContig {
		// Un-mixed contiguous prefill chunk: route through Metal FA2 fast path.
		if C.gm_verify_batch_slot(e.eng, C.int(slots[0]), C.int(positions[0]), &cToks[0], C.int(n), C.int(0), nil, &cerr) != 0 {
			e.eng.fullSlotBaseRow = -1
			return nil, takeCErr(cerr)
		}
		e.eng.fullSlotBaseRow = -1
	} else {
		if C.gm_step_slots_mixed(e.eng, &cSlots[0], &cPos[0], &cToks[0], C.int(n), cLogitPtr, C.int(numL), cPredPtr, &cerr) != 0 {
			return nil, takeCErr(cerr)
		}
		if C.gm_mixed_flash(e.eng, C.int(n)) != 0 {
			e.mixedFlashRows.Add(uint64(n))
		}
	}
	if wantMSTaps {
		runStart, runSlot, runPos, runLen := 0, slots[0], positions[0], 1
		for i := 1; i < n; i++ {
			if slots[i] == runSlot && positions[i] == runPos+runLen {
				runLen++
			} else {
				e.ingestCommittedRunLocked(runSlot, runStart, runPos, runLen)
				runStart, runSlot, runPos, runLen = i, slots[i], positions[i], 1
			}
		}
		e.ingestCommittedRunLocked(runSlot, runStart, runPos, runLen)
	}
	if numL == 0 {
		return nil, nil
	}
	out := make([]int, numL)
	for i := 0; i < numL; i++ {
		out[i] = int(cPreds[i])
	}
	return out, nil
}

// CopySlotPrefix GPU-blits KV state for [0..prefixLen) from srcSlot to dstSlot
// in a single MTLBlitCommandEncoder and sets slotSeqLens[dstSlot] = prefixLen.
func (e *MetalEngine) CopySlotPrefix(dstSlot, srcSlot, prefixLen int) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed || e.eng == nil {
		return fmt.Errorf("MetalEngine is closed")
	}
	maxSlots := int(e.eng.maxBatchSlots)
	slotCapFull := e.SlotContextCap()
	slotCapSlide := int(e.eng.slotCapSlide)
	sw := int(e.eng.slidingWindow)
	if dstSlot < 0 || dstSlot >= maxSlots || srcSlot < 0 || srcSlot >= maxSlots {
		return fmt.Errorf("CopySlotPrefix slot out of range [0,%d): dst=%d src=%d", maxSlots, dstSlot, srcSlot)
	}
	if dstSlot == srcSlot {
		return fmt.Errorf("CopySlotPrefix dstSlot == srcSlot (%d)", dstSlot)
	}
	srcLen := e.slotSeqLens[srcSlot]
	if okReuse, ok := ComputeLongPrefixReuse(srcLen, slotCapSlide, sw, slotCapFull, prefixLen, 0, 0, false); !ok || okReuse != prefixLen {
		return fmt.Errorf("CopySlotPrefix invalid prefixLen=%d for srcSlot=%d (srcLen=%d slideCap=%d win=%d fullCap=%d)",
			prefixLen, srcSlot, srcLen, slotCapSlide, sw, slotCapFull)
	}
	e.clearSingleLocked()
	var cerr *C.char
	if e.radixKV != nil {
		// Zero-copy pin aligned 16-token full-attention blocks, copy ONLY the
		// partial tail block (if prefixLen%16 != 0), and blit ONLY sliding layers.
		alignedLen, err := e.radixKV.SharePrefixZeroCopy(dstSlot, srcSlot, prefixLen)
		if err != nil {
			return err
		}
		if prefixLen > alignedLen {
			srcTail, dstTail, hasTail, terr := e.radixKV.AllocateForkTailBlock(dstSlot, srcSlot, prefixLen)
			if terr != nil {
				e.radixKV.ReleaseSlot(dstSlot)
				e.uploadBlockTableLocked()
				return terr
			}
			if hasTail {
				if C.gm_copy_kv_block(e.eng, C.int(dstTail), C.int(srcTail), &cerr) != 0 {
					e.radixKV.ReleaseSlot(dstSlot)
					e.uploadBlockTableLocked()
					return takeCErr(cerr)
				}
			}
		}
		e.uploadBlockTableLocked()
		if C.gm_copy_slot_prefix_ex(e.eng, C.int(dstSlot), C.int(srcSlot), C.int(prefixLen), C.int(srcLen), C.int(1), &cerr) != 0 {
			e.radixKV.ReleaseSlot(dstSlot)
			e.uploadBlockTableLocked()
			return takeCErr(cerr)
		}
	} else {
		if C.gm_copy_slot_prefix(e.eng, C.int(dstSlot), C.int(srcSlot), C.int(prefixLen), C.int(srcLen), &cerr) != 0 {
			return takeCErr(cerr)
		}
	}
	e.slotSeqLens[dstSlot] = prefixLen
	if e.msDFlashEnabledLocked() && srcSlot < e.dflashGPU.MaxSlots() && dstSlot < e.dflashGPU.MaxSlots() {
		if err := e.dflashGPU.CopySlotContext(dstSlot, srcSlot, prefixLen); err != nil {
			e.dflashGPU.ResetSlotContext(dstSlot)
		}
	}
	return nil
}

// SetDrafter installs the default greedy proposer. A per-request drafter takes precedence.
func (e *MetalEngine) SetDrafter(d TokenDrafter) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.drafter = d
}

// AttachDFlash2GPU uploads a real DFlash-2 assistant into shared Metal unified memory
// sharing the target engine's MTLDevice, MTLCommandQueue, and lm_head zero-copy.
// Must be called BEFORE QuantizeINT8 clears raw NVFP4/BF16 weights.
func (e *MetalEngine) AttachDFlash2GPU(d *RealDFlash2Drafter, mode string) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed || e.eng == nil {
		return fmt.Errorf("dflash2 metal: target engine closed")
	}
	if mode == "cpu" {
		return nil
	}
	if mode == "staged" {
		mode = "gpu" // unified memory on Apple Silicon has no PCIe staging benefit
	}
	eng, err := newDFlash2MetalEngine(e.eng.device, e.eng.queue, e.eng.lmHead.codes, e.eng.lmHead.scales, float32(e.eng.lmHead.scale2), d)
	if err != nil {
		return err
	}
	h := e.cfg.TextConfig.HiddenSize
	maskTok := d.Config.DFlashConfig.MaskTokenID
	if maskTok < 0 || maskTok >= e.vocab {
		eng.Close()
		return fmt.Errorf("dflash2 metal: invalid mask token ID %d", maskTok)
	}
	codes := unsafe.Slice((*byte)(unsafe.Add(C.gm_contents(e.eng.embed.codes), maskTok*(h/2))), h/2)
	scales := unsafe.Slice((*byte)(unsafe.Add(C.gm_contents(e.eng.embed.scales), maskTok*(h/16))), h/16)
	mask, err := DequantNVFP4(codes, scales, float32(e.eng.embed.scale2), 1, h)
	if err != nil {
		eng.Close()
		return err
	}
	if e.dflashGPU != nil {
		e.dflashGPU.Close()
	}
	if e.msDFlashAnchors != nil {
		C.gm_release(e.msDFlashAnchors)
		e.msDFlashAnchors = nil
	}
	e.msDFlashReady = false
	e.msDFlash = nil
	eng.SetMask(mask)
	e.dflashGPU = eng
	e.dflashMask = mask
	e.drafter = d
	if e.eng.maxBatchSlots > 1 && os.Getenv("EOS_MULTISLOT_DFLASH") != "0" && os.Getenv("EOS_DFLASH2_NO_MULTISLOT") != "1" {
		if err := eng.EnableMultiSlot(int(e.eng.maxBatchSlots)); err == nil {
			if _, tapErr := e.configureTaps(d); tapErr == nil {
				e.eng.captureTaps = 0
				e.msDFlash = d
				e.msDFlashReady = true
			}
		}
	}
	e.statsMu.Lock()
	e.stats.DFlashMode = "metal-gpu"
	e.stats.GPUUsedMiB += float64(eng.MetalBytes()) / (1024 * 1024)
	e.statsMu.Unlock()
	return nil
}

// configureTaps runs under the engine lock. Each requested layer writes into
// its original list position, including when target IDs are out of order.
func (e *MetalEngine) configureTaps(d TokenDrafter) ([][]float32, error) {
	ids := d.TargetLayerIDs()
	if len(ids) > int(C.gmMaxTaps) {
		return nil, fmt.Errorf("Metal drafter requests %d taps, limit is %d", len(ids), C.gmMaxTaps)
	}
	if len(ids) == 0 {
		return nil, nil
	}
	layers := unsafe.Slice(e.eng.layers, e.cfg.TextConfig.NumHiddenLayers)
	for i := range layers {
		layers[i].tapIndex = 0
	}
	h := e.cfg.TextConfig.HiddenSize
	taps := make([][]float32, len(ids))
	for i, id := range ids {
		if id < 0 || id >= len(layers) || layers[id].tapIndex != 0 {
			return nil, fmt.Errorf("invalid or duplicate Metal drafter layer %d", id)
		}
		layers[id].tapIndex = C.int(i + 1)
		taps[i] = make([]float32, h)
	}
	if e.eng.dTaps == nil {
		var cerr *C.char
		e.eng.dTaps = C.gm_alloc_shared(e.eng, C.size_t(int(C.gmMaxTaps)*metalMaxPrefill*h*4), nil, &cerr)
		if e.eng.dTaps == nil {
			return nil, takeCErr(cerr)
		}
	}
	e.eng.captureTaps = 1
	return taps, nil
}

func (e *MetalEngine) readTapRows(nTaps, startRow, count int) [][][]float32 {
	if count <= 0 || nTaps <= 0 || e.eng.dTaps == nil {
		return nil
	}
	h := e.cfg.TextConfig.HiddenSize
	out := make([][][]float32, count)
	for r := 0; r < count; r++ {
		out[r] = make([][]float32, nTaps)
		for ti := 0; ti < nTaps; ti++ {
			ptr := unsafe.Add(C.gm_contents(e.eng.dTaps), (ti*metalMaxPrefill+startRow+r)*h*4)
			row := make([]float32, h)
			copy(row, unsafe.Slice((*float32)(ptr), h))
			out[r][ti] = row
		}
	}
	return out
}

// Zero-copy device-tap draft path: embeds the anchor on GPU into dNorm and reads
// committed tap rows directly from e.eng.dTaps without any CPU tap/anchor copies.
func (e *MetalEngine) proposeDevice(d TokenDrafter, nNewRows int, history []int, maxDraft int) ([]int, error) {
	if len(history) == 0 {
		return nil, nil
	}
	mult := float32(1.0)
	softcap := float32(0)
	if realDF, ok := d.(*RealDFlash2Drafter); ok && realDF != nil {
		mult = realDF.Config.DFlashConfig.EffectiveOutputMultiplier()
		softcap = realDF.Config.DFlashConfig.EffectiveFinalLogitSoftcapping()
	}
	prevTok := history[len(history)-1]
	if prevTok < 0 || prevTok >= e.vocab {
		return nil, fmt.Errorf("invalid Metal embedding row %d", prevTok)
	}
	var cerr *C.char
	if C.gm_embed_anchor(e.eng, C.int(prevTok), &cerr) != 0 {
		return nil, takeCErr(cerr)
	}
	draft, err := e.dflashGPU.DraftBatchWithDeviceTaps(e.eng.dNorm, e.dflashMask, e.eng.dTaps, metalMaxPrefill, 0, nNewRows, prevTok, maxDraft, mult, softcap)
	if err != nil {
		return nil, err
	}
	draft = draft[:min(len(draft), maxDraft)]
	for i, id := range draft {
		if id < 0 || id >= e.vocab {
			return draft[:i], nil
		}
	}
	return draft, nil
}

// The anchor is the newly emitted token's input embedding. Its predecessor's
// residuals are read only after the Metal command buffer has completed.
func (e *MetalEngine) propose(d TokenDrafter, taps [][]float32, newTaps [][][]float32, history []int, maxDraft int) ([]int, error) {
	h := e.cfg.TextConfig.HiddenSize
	mult := float32(1.0)
	softcap := float32(0)
	if realDF, ok := d.(*RealDFlash2Drafter); ok && realDF != nil {
		mult = realDF.Config.DFlashConfig.EffectiveOutputMultiplier()
		softcap = realDF.Config.DFlashConfig.EffectiveFinalLogitSoftcapping()
	}
	embed := func(token int) ([]float32, error) {
		if token < 0 || token >= e.vocab {
			return nil, fmt.Errorf("invalid Metal embedding row %d", token)
		}
		codes := unsafe.Slice((*byte)(unsafe.Add(C.gm_contents(e.eng.embed.codes), token*(h/2))), h/2)
		scales := unsafe.Slice((*byte)(unsafe.Add(C.gm_contents(e.eng.embed.scales), token*(h/16))), h/16)
		return DequantNVFP4(codes, scales, float32(e.eng.embed.scale2), 1, h)
	}
	logits := func(hidden []float32) ([]float32, error) {
		var cerr *C.char
		if C.gm_draft_logits(e.eng, (*C.float)(&hidden[0]), &cerr) != 0 {
			return nil, takeCErr(cerr)
		}
		return unsafe.Slice((*float32)(C.gm_contents(e.eng.dLMOut)), e.vocab), nil
	}
	anchor, err := embed(history[len(history)-1])
	if err != nil {
		return nil, err
	}
	var draft []int
	if e.dflashGPU != nil && len(e.dflashMask) == h {
		draft, err = e.dflashGPU.DraftBatchWithContext(anchor, e.dflashMask, newTaps, history[len(history)-1], maxDraft, mult, softcap)
		if err != nil {
			return nil, err
		}
	} else {
		var lastTap [][]float32
		if len(newTaps) > 0 {
			lastTap = newTaps[len(newTaps)-1]
		} else {
			lastTap = taps
		}
		draft, err = proposeWithTarget(d, anchor, lastTap, history, maxDraft, e.vocab, embed, logits, mult)
		if err != nil {
			return nil, err
		}
	}
	draft = draft[:min(len(draft), maxDraft)]
	for i, id := range draft {
		if id < 0 || id >= e.vocab {
			return draft[:i], nil
		}
	}
	return draft, nil
}

func (e *MetalEngine) Reset() {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.clearSingleLocked()
	e.clearSlotsLocked()
}

func (e *MetalEngine) ForwardToken(tokenID int) ([]float32, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return nil, fmt.Errorf("MetalEngine is closed")
	}
	if tokenID < 0 || tokenID >= e.vocab || e.seqLen >= e.stats.MaxFullSlots {
		return nil, fmt.Errorf("Metal token %d or context position %d out of range", tokenID, e.seqLen)
	}
	e.clearSlotsLocked()
	e.lastKVTokens = nil
	e.dflashCtxBase = 0
	e.dflashCtxEnd = 0
	var cerr *C.char
	var dummy C.int
	if C.gm_decode_step(e.eng, C.int(e.seqLen), C.int(tokenID), 0, &dummy, (*C.float)(&e.logitsBuf[0]), &cerr) != 0 {
		return nil, takeCErr(cerr)
	}
	e.seqLen++
	outMult := float64(e.cfg.TextConfig.OutputMultiplier)
	if outMult == 0 {
		outMult = 1.0
	}
	softcap := float64(e.cfg.TextConfig.FinalLogitSoftcapping)
	for i, raw := range e.logitsBuf {
		v := float64(raw) * outMult
		if softcap > 0 {
			v = softcap * math.Tanh(v/softcap)
		}
		e.logitsBuf[i] = float32(v)
	}
	return e.logitsBuf, nil
}

func (e *MetalEngine) ForwardTokenGreedy(tokenID int) (int, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return 0, fmt.Errorf("MetalEngine is closed")
	}
	if tokenID < 0 || tokenID >= e.vocab || e.seqLen >= e.stats.MaxFullSlots {
		return 0, fmt.Errorf("Metal token %d or context position %d out of range", tokenID, e.seqLen)
	}
	e.clearSlotsLocked()
	e.lastKVTokens = nil
	e.dflashCtxBase = 0
	e.dflashCtxEnd = 0
	var cerr *C.char
	var bestID C.int
	if C.gm_decode_step(e.eng, C.int(e.seqLen), C.int(tokenID), 1, &bestID, nil, &cerr) != 0 {
		return 0, takeCErr(cerr)
	}
	e.seqLen++
	return int(bestID), nil
}

func (e *MetalEngine) Generate(promptIDs []int, opts GenerateOptions) ([]int, GenerateStats, error) {
	if len(promptIDs) == 0 {
		return nil, e.Stats(), fmt.Errorf("promptIDs is empty")
	}
	maxTok := opts.MaxTokens
	if maxTok <= 0 {
		maxTok = 32
	}
	stopSet := map[int]bool{
		e.cfg.TextConfig.EOSTokenID: true,
		200001:                      true,
		200008:                      true,
	}
	for _, id := range opts.StopIDs {
		stopSet[id] = true
	}
	greedy := opts.Temperature <= 0 && opts.Constraint == nil
	rng := rand.New(rand.NewSource(42))

	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return nil, e.stats, fmt.Errorf("MetalEngine is closed")
	}

	if len(promptIDs) > e.stats.MaxFullSlots || maxTok-1 > e.stats.MaxFullSlots-len(promptIDs) {
		return nil, e.stats, fmt.Errorf("Metal prompt (%d) and generation (%d) exceed the %d-slot context", len(promptIDs), maxTok, e.stats.MaxFullSlots)
	}
	e.clearSlotsLocked()
	for _, id := range promptIDs {
		if id < 0 || id >= e.vocab {
			return nil, e.stats, fmt.Errorf("Metal prompt token %d outside [0,%d)", id, e.vocab)
		}
	}
	sw := e.cfg.TextConfig.SlidingWindow
	if sw <= 0 {
		sw = 2048
	}
	lcp := 0
	if len(opts.EmbeddingOverrides) == 0 && len(e.lastKVTokens) > 0 {
		limit := min(len(promptIDs)-1, len(e.lastKVTokens))
		for lcp < limit && promptIDs[lcp] == e.lastKVTokens[lcp] {
			lcp++
		}
		ringSlots := int(e.eng.slotCapSlide)
		if ringSlots <= 0 {
			ringSlots = int(e.eng.slidingRingSlots)
		}
		if ringSlots <= 0 {
			ringSlots = sw + metalMaxPrefill - 1
		}
		needStart := max(0, lcp-sw)
		if len(e.lastKVTokens)-ringSlots > needStart {
			lcp = 0
		}
	}
	e.seqLen = lcp
	e.statsMu.Lock()
	e.stats.PrefixCachedTokens = lcp
	e.statsMu.Unlock()
	if lcp == 0 {
		e.lastKVTokens = nil
	}
	drafter := opts.Drafter
	if drafter == nil {
		drafter = e.drafter
	}
	var taps [][]float32
	dflashWindow := 2048
	if greedy && drafter != nil && maxTok >= 3 {
		var err error
		taps, err = e.configureTaps(drafter)
		if err != nil {
			return nil, e.stats, err
		}
		if realDF, ok := drafter.(*RealDFlash2Drafter); ok && realDF != nil {
			dflashWindow = realDF.Config.EffectiveSlidingWindow()
			realDF.ResetContext()
		}
		defer func() { e.eng.captureTaps = 0 }()
	}
	ctxStartPos := max(lcp, len(promptIDs)-dflashWindow)
	if e.dflashGPU != nil {
		if lcp > 0 && lcp >= e.dflashCtxBase && lcp <= e.dflashCtxEnd && e.dflashCtxEnd-e.dflashCtxBase <= dflashWindow {
			e.dflashGPU.TruncateContext(lcp - e.dflashCtxBase)
			e.dflashCtxEnd = lcp
			ctxStartPos = lcp
		} else {
			e.dflashGPU.ResetContext()
			e.dflashCtxBase = ctxStartPos
			e.dflashCtxEnd = ctxStartPos
		}
	}
	genOK := false
	defer func() {
		if !genOK {
			e.lastKVTokens = nil
			e.dflashCtxBase = 0
			e.dflashCtxEnd = 0
			if e.dflashGPU != nil {
				e.dflashGPU.ResetContext()
			}
		}
	}()
	cTokens := make([]C.int, metalMaxPrefill)
	cPreds := make([]C.int, metalMaxBatch)

	runBatch := func(toks []int, runLMHead bool) ([]int, error) {
		for i, id := range toks {
			cTokens[i] = C.int(id)
		}
		var cerr *C.char
		hl := C.int(0)
		if runLMHead {
			hl = 1
		}
		if C.gm_verify_batch(e.eng, C.int(e.seqLen), &cTokens[0], C.int(len(toks)), hl, &cPreds[0], &cerr) != 0 {
			return nil, takeCErr(cerr)
		}
		if !runLMHead {
			return nil, nil
		}
		out := make([]int, len(toks))
		for i := range toks {
			out[i] = int(cPreds[i])
		}
		return out, nil
	}

	stepOne := func(tok int) (int, error) {
		var cerr *C.char
		var bestID C.int
		if greedy {
			if C.gm_decode_step(e.eng, C.int(e.seqLen), C.int(tok), 1, &bestID, nil, &cerr) != 0 {
				return 0, takeCErr(cerr)
			}
			e.seqLen++
			return int(bestID), nil
		}
		if C.gm_decode_step(e.eng, C.int(e.seqLen), C.int(tok), 0, &bestID, (*C.float)(&e.logitsBuf[0]), &cerr) != 0 {
			return 0, takeCErr(cerr)
		}
		e.seqLen++
		outMult := float64(e.cfg.TextConfig.OutputMultiplier)
		if outMult == 0 {
			outMult = 1.0
		}
		softcap := float64(e.cfg.TextConfig.FinalLogitSoftcapping)
		for i, raw := range e.logitsBuf {
			v := float64(raw) * outMult
			if softcap > 0 {
				v = softcap * math.Tanh(v/softcap)
			}
			e.logitsBuf[i] = float32(v)
		}
		if opts.Constraint != nil {
			tok, _, cerr := opts.Constraint.Pick(e.logitsBuf)
			if cerr != nil {
				return 0, cerr
			}
			return tok, nil
		}
		return metalSampleToken(e.logitsBuf, opts.Temperature, opts.TopP, rng), nil
	}

	tPrefill := time.Now()
	var nextTok int
	wantTaps := e.eng.captureTaps != 0
	cancelled := false
	off := lcp
	for off < len(promptIDs) {
		if opts.Cancel != nil {
			select {
			case <-opts.Cancel:
				cancelled = true
			default:
			}
			if cancelled {
				if e.seqLen > 0 && len(opts.EmbeddingOverrides) == 0 {
					e.lastKVTokens = append(e.lastKVTokens[:0], promptIDs[:e.seqLen]...)
					genOK = true
				}
				if e.dflashGPU != nil && e.dflashCtxEnd != e.seqLen {
					e.dflashGPU.ResetContext()
					e.dflashCtxBase = 0
					e.dflashCtxEnd = 0
				}
				return nil, e.stats, nil
			}
		}
		rem := len(promptIDs) - off
		// Leave one to eight rows for the LM head, or only the final
		// token when the sampler needs all vocabulary logits.
		batchLen := min(rem, e.stats.PrefillBatch)
		if rem > metalMaxBatch || !greedy && rem > 1 {
			batchLen = min(batchLen, rem-1)
		}
		isLast := batchLen == rem
		if wantTaps && off+batchLen > ctxStartPos {
			e.eng.captureTaps = 1
		} else {
			e.eng.captureTaps = 0
		}
		hasOv, err := e.preloadOverridesLocked(promptIDs[off:off+batchLen], off, opts.EmbeddingOverrides)
		if err != nil {
			return nil, e.stats, err
		}
		if batchLen == 1 && isLast && !hasOv {
			for i := 0; i < batchLen; i++ {
				tok, err := stepOne(promptIDs[off+i])
				if err != nil {
					return nil, e.stats, err
				}
				nextTok = tok
			}
			if e.eng.captureTaps != 0 && e.dflashGPU != nil && off >= ctxStartPos {
				if err := e.dflashGPU.StageContextDeviceAsync(e.eng.dTaps, metalMaxPrefill, 0, 1); err != nil {
					return nil, e.stats, err
				}
				e.dflashCtxEnd++
			} else if e.eng.captureTaps != 0 && e.dflashGPU == nil {
				for i := range taps {
					ptr := unsafe.Add(C.gm_contents(e.eng.dTaps), i*metalMaxPrefill*e.cfg.TextConfig.HiddenSize*4)
					copy(taps[i], unsafe.Slice((*float32)(ptr), e.cfg.TextConfig.HiddenSize))
				}
			}
			off += batchLen
			continue
		}
		preds, err := runBatch(promptIDs[off:off+batchLen], isLast)
		if err != nil {
			return nil, e.stats, err
		}
		if e.eng.captureTaps != 0 && e.dflashGPU != nil && off+batchLen > ctxStartPos {
			startInTile := max(0, ctxStartPos-off)
			nIngest := batchLen - startInTile
			if err := e.dflashGPU.StageContextDeviceAsync(e.eng.dTaps, metalMaxPrefill, startInTile, nIngest); err != nil {
				return nil, e.stats, err
			}
			e.dflashCtxEnd += nIngest
		}
		e.seqLen += batchLen
		if isLast {
			nextTok = preds[batchLen-1]
			if e.eng.captureTaps != 0 && e.dflashGPU == nil {
				for i := range taps {
					ptr := unsafe.Add(C.gm_contents(e.eng.dTaps), (i*metalMaxPrefill+batchLen-1)*e.cfg.TextConfig.HiddenSize*4)
					copy(taps[i], unsafe.Slice((*float32)(ptr), e.cfg.TextConfig.HiddenSize))
				}
			}
		}
		off += batchLen
	}
	if wantTaps && e.dflashGPU != nil {
		if err := e.dflashGPU.FlushPendingIngest(); err != nil {
			return nil, e.stats, err
		}
	}
	if wantTaps {
		e.eng.captureTaps = 1
	}
	prefillDur := time.Since(tPrefill)

	history := make([]int, len(promptIDs), len(promptIDs)+maxTok)
	copy(history, promptIDs)
	gen := make([]int, 0, maxTok)
	var specRounds, specProposed, specAccepted, specCommitted int
	emit := func(tok int) bool {
		gen = append(gen, tok)
		history = append(history, tok)
		if opts.OnToken != nil {
			opts.OnToken(tok)
		}
		return stopSet[tok] || (opts.Constraint != nil && opts.Constraint.Complete())
	}

	tDecode := time.Now()
	pendingNewTaps := 0
	if !emit(nextTok) {
		draftLen := min(7, metalMaxBatch-1)
		for len(gen) < maxTok {
			if opts.Cancel != nil {
				select {
				case <-opts.Cancel:
					cancelled = true
				default:
				}
				if cancelled {
					break
				}
			}
			rem := maxTok - len(gen)
			if (opts.SpeculateLookup || drafter != nil) && greedy && rem >= 2 {
				maxDraft := draftLen
				if rem-1 < maxDraft {
					maxDraft = rem - 1
				}
				var draft []int
				usedDrafter := false
				if pl := lookupDraft(history, maxDraft); len(pl) >= 4 {
					draft = pl
				}
				if len(draft) == 0 && drafter != nil {
					var err error
					if e.dflashGPU != nil && len(e.dflashMask) == e.cfg.TextConfig.HiddenSize {
						draft, err = e.proposeDevice(drafter, pendingNewTaps, history, maxDraft)
					} else {
						var newTaps [][][]float32
						if pendingNewTaps > 0 {
							newTaps = e.readTapRows(len(taps), 0, pendingNewTaps)
						}
						draft, err = e.propose(drafter, taps, newTaps, history, maxDraft)
					}
					if err != nil {
						return gen, e.stats, err
					}
					if e.dflashGPU != nil {
						e.dflashCtxEnd += pendingNewTaps
					}
					pendingNewTaps = 0
					usedDrafter = len(draft) > 0
				}
				if len(draft) == 0 {
					draft = lookupDraft(history, maxDraft)
				}
				if len(draft) >= 1 {
					if !usedDrafter && e.eng.captureTaps != 0 && e.dflashGPU != nil && pendingNewTaps > 0 {
						if err := e.dflashGPU.IngestContextDevice(e.eng.dTaps, metalMaxPrefill, 0, pendingNewTaps); err != nil {
							return gen, e.stats, err
						}
						e.dflashCtxEnd += pendingNewTaps
						pendingNewTaps = 0
					}
					basePos := e.seqLen
					batch := make([]int, 1+len(draft))
					batch[0] = nextTok
					copy(batch[1:], draft)
					preds, err := runBatch(batch, true)
					if err != nil {
						return gen, e.stats, err
					}
					specRounds++
					specProposed += len(draft)
					accepted := 0
					stopped := false
					for k := 0; k < len(draft); k++ {
						if preds[k] == draft[k] {
							accepted++
							nextTok = draft[k]
							if emit(nextTok) {
								stopped = true
								break
							}
						} else {
							nextTok = preds[k]
							if emit(nextTok) {
								stopped = true
							}
							break
						}
					}
					if !stopped && accepted == len(draft) {
						nextTok = preds[len(draft)]
						if emit(nextTok) {
							stopped = true
						}
					}
					if usedDrafter {
						truncateDraft(drafter, len(draft), accepted)
					}
					if accepted >= 6 && metalMaxBatch >= 16 {
						draftLen = metalMaxBatch - 1
					} else if accepted <= 3 {
						draftLen = min(7, metalMaxBatch-1)
					}
					specAccepted += accepted
					committed := accepted + 1
					specCommitted += committed
					// A rejected suffix occupies only unused KV slots. Resume
					// from the last committed row in both KV and hidden taps.
					e.seqLen = basePos + committed
					pendingNewTaps = committed
					if e.dflashGPU == nil && e.eng.captureTaps != 0 {
						for i := range taps {
							ptr := unsafe.Add(C.gm_contents(e.eng.dTaps), (i*metalMaxPrefill+committed-1)*e.cfg.TextConfig.HiddenSize*4)
							copy(taps[i], unsafe.Slice((*float32)(ptr), e.cfg.TextConfig.HiddenSize))
						}
					}
					if usedDrafter && stopColdDraft(drafter, specRounds, specAccepted) {
						drafter = nil
						e.eng.captureTaps = 0
					}
					if stopped {
						break
					}
					continue
				}
			}
			tok, err := stepOne(nextTok)
			if err != nil {
				return gen, e.stats, err
			}
			if e.eng.captureTaps != 0 {
				pendingNewTaps = 1
			}
			nextTok = tok
			if emit(nextTok) {
				break
			}
		}
	}
	decodeDur := time.Since(tDecode)
	if e.eng.captureTaps != 0 && e.dflashGPU != nil && pendingNewTaps > 0 && pendingNewTaps <= metalMaxPrefill && e.dflashCtxEnd+pendingNewTaps == e.seqLen {
		if err := e.dflashGPU.IngestContextDevice(e.eng.dTaps, metalMaxPrefill, 0, pendingNewTaps); err == nil {
			e.dflashCtxEnd += pendingNewTaps
		}
	}
	if len(opts.EmbeddingOverrides) == 0 {
		e.lastKVTokens = append(e.lastKVTokens[:0], history[:e.seqLen]...)
	} else {
		e.lastKVTokens = nil
	}
	genOK = true

	st := e.stats
	st.GPUUsedMiB = float64(e.eng.usedBytes) / (1024 * 1024)
	if e.dflashGPU != nil {
		st.GPUUsedMiB += float64(e.dflashGPU.MetalBytes()) / (1024 * 1024)
	}
	st.PromptTokens = len(promptIDs)
	st.PrefixCachedTokens = lcp
	st.GeneratedTokens = len(gen)
	st.PrefillMS = float64(prefillDur) / float64(time.Millisecond)
	st.DecodeMS = float64(decodeDur) / float64(time.Millisecond)
	if prefillDur > 0 {
		st.PrefillTokPerSec = float64(len(promptIDs)) / prefillDur.Seconds()
	}
	if decodeDur > 0 && len(gen) > 0 {
		st.DecodeTokPerSec = float64(len(gen)) / decodeDur.Seconds()
	}
	st.SpecRounds = specRounds
	st.SpecProposed = specProposed
	st.SpecAccepted = specAccepted
	if specRounds > 0 {
		st.MeanCommitsPerRound = float64(specCommitted) / float64(specRounds)
	} else {
		st.MeanCommitsPerRound = 0
	}
	e.statsMu.Lock()
	e.stats = st
	e.statsMu.Unlock()
	return gen, st, nil
}

func (e *MetalEngine) Close() error {
	if e == nil {
		return nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return nil
	}
	e.closed = true
	if e.dflashGPU != nil {
		e.dflashGPU.Close()
		e.dflashGPU = nil
	}
	if e.msDFlashAnchors != nil {
		C.gm_release(e.msDFlashAnchors)
		e.msDFlashAnchors = nil
	}
	e.msDFlashReady = false
	e.msDFlash = nil
	if e.eng != nil {
		C.gm_destroy(e.eng)
		e.eng = nil
	}
	return nil
}

// Synthetic benchmark / parity helpers for Darwin M4 Pro tuning.
type metalBenchBreakdown struct {
	qkvMs       float64
	oMs         float64
	mlpGateUpMs float64
	mlpDownMs   float64
	lmHeadMs    float64
	f16Ms       float64
	normMs      float64
}

func newSyntheticMetalEngine(numLayers, hidden, inter, nQ, nKV, headDim, vocab int, seed int64) (*MetalEngine, error) {
	return newSyntheticMetalEngineKV(numLayers, hidden, inter, nQ, nKV, headDim, vocab, seed, 16)
}

func newSyntheticMetalEngineKV(numLayers, hidden, inter, nQ, nKV, headDim, vocab int, seed int64, bits int) (*MetalEngine, error) {
	return newSyntheticMetalSlotEngine(numLayers, hidden, inter, nQ, nKV, headDim, vocab, seed, bits, 1, 2048, bits != 4)
}

func newSyntheticMetalSlotEngine(numLayers, hidden, inter, nQ, nKV, headDim, vocab int, seed int64, bits, slots, sw int, sliding bool) (*MetalEngine, error) {
	info, err := QueryMetalHardware()
	if err != nil {
		return nil, err
	}
	maxFull := slots * 512
	maxRoPE := 2048
	preEps := float32(1e-5)
	postEps := float32(1e-6)
	qkScale := float32(1.0)
	outMult := float32(1.0)
	softcap := float32(30.0)

	src := C.CString(glimmerMetalSource(hidden))
	defer C.free(unsafe.Pointer(src))
	var cerr *C.char
	ce := C.gm_create(src, C.int(numLayers), C.int(hidden), C.int(inter),
		C.int(nQ), C.int(nKV), C.int(headDim), C.int(vocab),
		C.int(sw), C.int(maxFull), C.int(maxRoPE), C.int(bits),
		C.float(preEps), C.float(postEps), C.float(qkScale),
		C.float(outMult), C.float(softcap), &cerr)
	if ce == nil {
		return nil, takeCErr(cerr)
	}
	e := &MetalEngine{
		info:        info,
		eng:         ce,
		vocab:       vocab,
		logitsBuf:   make([]float32, vocab),
		slotSeqLens: make([]int, slots),
	}
	if slots > 1 {
		C.gm_configure_slots(ce, C.int(slots), C.int(sw+metalMaxPrefill-1), C.int(maxFull/slots))
		if err := e.maybeInitPagedKVLocked(slots, maxFull/slots); err != nil {
			_ = e.Close()
			return nil, err
		}
	}
	rng := rand.New(rand.NewSource(seed))
	fillMat := func(dst *C.EosGlimmerMetalMat, rows, cols int, scale2 float32) error {
		cLen := rows * (cols / 2)
		sLen := rows * (cols / 16)
		codes := make([]byte, cLen)
		scales := make([]byte, sLen)
		// Random packed E2M1 codes.
		for i := range codes {
			codes[i] = byte(rng.Intn(256))
		}
		// Realistic UE4M3 scales in [0x20..0x3f] (small positive FP8 values ~0.06..1.875).
		for i := range scales {
			scales[i] = byte(0x20 + rng.Intn(0x18))
		}
		var cErr *C.char
		if C.gm_set_mat(e.eng, dst, unsafe.Pointer(&codes[0]), C.size_t(cLen),
			unsafe.Pointer(&scales[0]), C.size_t(sLen), C.float(scale2), &cErr) != 0 {
			return takeCErr(cErr)
		}
		return nil
	}
	normBuf := make([]float32, hidden)
	for i := range normBuf {
		normBuf[i] = float32(rng.NormFloat64() * 0.05)
	}
	embedVocab := min(vocab, 2048)
	// Allocate minimal embed buffer >= 2048 rows (or full vocab if smaller) and keep token IDs < embedVocab.
	if err := fillMat(&e.eng.embed, embedVocab, hidden, 0.05); err != nil {
		_ = e.Close()
		return nil, err
	}
	if err := fillMat(&e.eng.lmHead, vocab, hidden, 0.02); err != nil {
		_ = e.Close()
		return nil, err
	}
	fnBuf := make([]float32, hidden)
	for i := range fnBuf {
		fnBuf[i] = 1.0 + float32(rng.NormFloat64()*0.05)
	}
	e.eng.finalNorm = C.gm_alloc_shared(e.eng, C.size_t(hidden*4), unsafe.Pointer(&fnBuf[0]), &cerr)
	if e.eng.finalNorm == nil {
		_ = e.Close()
		return nil, takeCErr(cerr)
	}
	ropeTbl := make([]float32, maxRoPE*headDim)
	half := headDim / 2
	for pos := 0; pos < maxRoPE; pos++ {
		for i := 0; i < half; i++ {
			freq := float64(pos) / math.Pow(500000.0, float64(2*i)/float64(headDim))
			ropeTbl[pos*headDim+i*2] = float32(math.Cos(freq))
			ropeTbl[pos*headDim+i*2+1] = float32(math.Sin(freq))
		}
	}
	e.eng.ropeTable = C.gm_alloc_shared(e.eng, C.size_t(len(ropeTbl)*4), unsafe.Pointer(&ropeTbl[0]), &cerr)
	if e.eng.ropeTable == nil {
		_ = e.Close()
		return nil, takeCErr(cerr)
	}
	layersSlice := unsafe.Slice(e.eng.layers, numLayers)
	qDim := nQ * headDim
	kvDim := nKV * headDim
	// Separate norms expose accidental swaps across layers and FFN/attention.
	// Keep the synthetic projection weight stream independent.
	norms := make([]float32, 4*hidden)
	normRNG := rand.New(rand.NewSource(seed + 1))
	isSliding := C.int(0)
	if sliding {
		isSliding = 1
	}
	for li := 0; li < numLayers; li++ {
		for i := range norms {
			norms[i] = float32(normRNG.NormFloat64() * 0.05)
		}
		if C.gm_set_layer_meta(e.eng, C.int(li),
			(*C.float)(&norms[0]), (*C.float)(&norms[hidden]), (*C.float)(&norms[2*hidden]), (*C.float)(&norms[3*hidden]),
			isSliding, C.float(500000.0), &cerr) != 0 {
			_ = e.Close()
			return nil, takeCErr(cerr)
		}
		cl := &layersSlice[li]
		for _, spec := range []struct {
			dst  *C.EosGlimmerMetalMat
			rows int
			cols int
			sc2  float32
		}{
			{&cl.q, qDim, hidden, 0.02},
			{&cl.k, kvDim, hidden, 0.02},
			{&cl.v, kvDim, hidden, 0.02},
			{&cl.gate, qDim, hidden, 0.02},
			{&cl.o, hidden, qDim, 0.02},
			{&cl.mlpGate, inter, hidden, 0.02},
			{&cl.mlpUp, inter, hidden, 0.02},
			{&cl.mlpDown, hidden, inter, 0.015},
		} {
			if err := fillMat(spec.dst, spec.rows, spec.cols, spec.sc2); err != nil {
				_ = e.Close()
				return nil, err
			}
		}
	}
	e.stats.GPUUsedMiB = float64(e.eng.usedBytes) / (1024 * 1024)
	return e, nil
}

// The synthetic parity tests inspect this view before the next submission.
func (e *MetalEngine) batchAttention(rows int) []float32 {
	return unsafe.Slice((*float32)(C.gm_contents(e.eng.dBAttn)), rows*int(e.eng.qDim))
}

func (e *MetalEngine) batchResidual(rows int) []float32 {
	return unsafe.Slice((*float32)(C.gm_contents(e.eng.dBX)), rows*int(e.eng.hidden))
}

func (e *MetalEngine) setUseTuned(on bool) {
	if on {
		e.eng.useTuned = 1
	} else {
		e.eng.useTuned = 0
	}
}

func (e *MetalEngine) setGemvWarps(w int) {
	e.eng.gemvWarps = C.int(w)
}

func (e *MetalEngine) setPrefillMode(mode int) {
	e.eng.prefillMode = C.int(mode)
}

func (e *MetalEngine) setB8Mode(mode int) {
	e.eng.b8Mode = C.int(mode)
}

func (e *MetalEngine) setExplicitBarriers(on int) {
	e.eng.explicitBarriers = C.int(on)
}

func (e *MetalEngine) setSlotSplits(splits int) {
	e.eng.slotSplits = C.int(splits)
}

func (e *MetalEngine) stepSlotsTimed(slots, positions, tokens []int) (gpuMs, wallMs float64, preds []int, err error) {
	B := len(slots)
	cSlots := make([]C.int, B)
	cPos := make([]C.int, B)
	cToks := make([]C.int, B)
	cPreds := make([]C.int, B)
	for i := range B {
		cSlots[i] = C.int(slots[i])
		cPos[i] = C.int(positions[i])
		cToks[i] = C.int(tokens[i])
	}
	var cGpu, cWall C.double
	var cerr *C.char
	if C.gm_step_slots_timed(e.eng, &cSlots[0], &cPos[0], &cToks[0], C.int(B), &cPreds[0], &cGpu, &cWall, &cerr) != 0 {
		return 0, 0, nil, takeCErr(cerr)
	}
	preds = make([]int, B)
	for i := range B {
		preds[i] = int(cPreds[i])
	}
	return float64(cGpu), float64(cWall), preds, nil
}

func (e *MetalEngine) checkAndBenchSlotAttnSplit(slots, positions []int, splits, warmup, iters int, seed int64) (onePassMs, splitMs float64, maxErr float32, err error) {
	B := len(slots)
	nQ := int(e.eng.nQ)
	nKV := int(e.eng.nKV)
	hd := int(e.eng.headDim)
	rng := rand.New(rand.NewSource(seed))
	// Populate each slot's full KV ring up to positions[b]+1 in chunks of metalMaxPrefill.
	qBuf := unsafe.Slice((*float32)(C.gm_contents(e.eng.dBOutQ)), metalMaxPrefill*nQ*hd)
	gBuf := unsafe.Slice((*float32)(C.gm_contents(e.eng.dBOutGate)), metalMaxPrefill*nQ*hd)
	kBuf := unsafe.Slice((*float32)(C.gm_contents(e.eng.dBOutK)), metalMaxPrefill*nKV*hd)
	vBuf := unsafe.Slice((*float32)(C.gm_contents(e.eng.dBOutV)), metalMaxPrefill*nKV*hd)
	isSliding := int(unsafe.Slice(e.eng.layers, 1)[0].isSliding)
	for b := range B {
		total := positions[b] + 1
		for off := 0; off < total; off += metalMaxPrefill {
			chunk := min(metalMaxPrefill, total-off)
			for i := 0; i < chunk*nKV*hd; i++ {
				kBuf[i] = float32(rng.NormFloat64() * 0.5)
				vBuf[i] = float32(rng.NormFloat64() * 0.5)
			}
			vs := unsafe.Slice((*C.int)(C.gm_contents(e.eng.dVerifyState)), 2)
			vs[0] = C.int(off)
			vs[1] = C.int(chunk)
			var cerr *C.char
			if C.gm_append_kv_test(e.eng, C.int(chunk), C.int(slots[b]), C.int(isSliding), &cerr) != 0 {
				return 0, 0, 0, takeCErr(cerr)
			}
		}
	}
	for i := 0; i < B*nQ*hd; i++ {
		qBuf[i] = float32(rng.NormFloat64() * 0.5)
		gBuf[i] = float32(rng.NormFloat64() * 1.0)
	}
	cSlots := make([]C.int, B)
	cPos := make([]C.int, B)
	for i := range B {
		cSlots[i] = C.int(slots[i])
		cPos[i] = C.int(positions[i])
	}
	ref := make([]float32, B*nQ*hd)
	got := make([]float32, B*nQ*hd)
	var cOne, cSplit C.double
	var cerr *C.char
	if C.gm_bench_slot_attn(e.eng, &cSlots[0], &cPos[0], C.int(B), C.int(splits), 0, C.int(warmup), C.int(iters), &cOne, (*C.float)(&ref[0]), &cerr) != 0 {
		return 0, 0, 0, takeCErr(cerr)
	}
	if C.gm_bench_slot_attn(e.eng, &cSlots[0], &cPos[0], C.int(B), C.int(splits), 1, C.int(warmup), C.int(iters), &cSplit, (*C.float)(&got[0]), &cerr) != 0 {
		return 0, 0, 0, takeCErr(cerr)
	}
	for i := range ref {
		d := float32(math.Abs(float64(ref[i] - got[i])))
		if !(d <= maxErr) {
			maxErr = d
		}
	}
	return float64(cOne), float64(cSplit), maxErr, nil
}

func (e *MetalEngine) benchDecodeTimed(pos, tokenID, greedy int) (gpuMs, wallMs float64, bestID int, logits []float32, err error) {
	var cerr *C.char
	var cBest C.int
	var cGpu, cWall C.double
	var lPtr *C.float
	if greedy == 0 {
		logits = make([]float32, e.vocab)
		lPtr = (*C.float)(&logits[0])
	}
	if C.gm_bench_decode_step_timed(e.eng, C.int(pos), C.int(tokenID), C.int(greedy), &cBest, lPtr, &cGpu, &cWall, &cerr) != 0 {
		return 0, 0, 0, nil, takeCErr(cerr)
	}
	return float64(cGpu), float64(cWall), int(cBest), logits, nil
}

func (e *MetalEngine) benchVerifyTimed(basePos int, tokens []int, runLMHead bool) (gpuMs, wallMs float64, preds []int, err error) {
	cToks := make([]C.int, len(tokens))
	for i, tok := range tokens {
		cToks[i] = C.int(tok)
	}
	cPreds := make([]C.int, max(1, len(tokens)))
	hl := C.int(0)
	if runLMHead {
		hl = 1
	}
	var cerr *C.char
	var cGpu, cWall C.double
	if C.gm_bench_verify_batch_timed(e.eng, C.int(basePos), &cToks[0], C.int(len(tokens)), hl, &cPreds[0], &cGpu, &cWall, &cerr) != 0 {
		return 0, 0, nil, takeCErr(cerr)
	}
	if runLMHead {
		preds = make([]int, len(tokens))
		for i := range tokens {
			preds[i] = int(cPreds[i])
		}
	}
	return float64(cGpu), float64(cWall), preds, nil
}

func (e *MetalEngine) benchKernels(B, warmup, iters int) (metalBenchBreakdown, error) {
	var cb C.EosGlimmerMetalBenchBreakdown
	var cerr *C.char
	if C.gm_bench_layer_kernels(e.eng, C.int(B), C.int(warmup), C.int(iters), &cb, &cerr) != 0 {
		return metalBenchBreakdown{}, takeCErr(cerr)
	}
	return metalBenchBreakdown{
		qkvMs:       float64(cb.qkvMs),
		oMs:         float64(cb.oMs),
		mlpGateUpMs: float64(cb.mlpGateUpMs),
		mlpDownMs:   float64(cb.mlpDownMs),
		lmHeadMs:    float64(cb.lmHeadMs),
		f16Ms:       float64(cb.f16Ms),
		normMs:      float64(cb.normMs),
	}, nil
}

func (e *MetalEngine) checkBatchParity(B int, seed int64) ([7]float32, error) {
	h := int(e.eng.hidden)
	in := unsafe.Slice((*float32)(C.gm_contents(e.eng.dBNorm)), B*h)
	rng := rand.New(rand.NewSource(seed))
	for i := range in {
		in[i] = float32(rng.NormFloat64() * 0.5)
	}
	var errs [7]C.float
	var cerr *C.char
	if C.gm_run_gemm_parity_one(e.eng, C.int(B), &errs[0], &cerr) != 0 {
		return [7]float32{}, takeCErr(cerr)
	}
	var out [7]float32
	for i := range errs {
		out[i] = float32(errs[i])
	}
	return out, nil
}

func newSyntheticMetalEngineOpts(numLayers, hidden, inter, nQ, nKV, headDim, vocab, sw, maxFull, fullKVBits, maxBatchSlots int, seed int64) (*MetalEngine, error) {
	info, err := QueryMetalHardware()
	if err != nil {
		return nil, err
	}
	maxRoPE := max(sw, 2048)
	src := C.CString(glimmerMetalSource(hidden))
	defer C.free(unsafe.Pointer(src))
	var cerr *C.char
	ce := C.gm_create(src, C.int(numLayers), C.int(hidden), C.int(inter),
		C.int(nQ), C.int(nKV), C.int(headDim), C.int(vocab),
		C.int(sw), C.int(maxFull), C.int(maxRoPE), C.int(fullKVBits),
		C.float(1e-5), C.float(1e-6), C.float(1.0),
		C.float(1.0), C.float(30.0), &cerr)
	if ce == nil {
		return nil, takeCErr(cerr)
	}
	if maxBatchSlots > 1 {
		slotCapFull := maxFull / maxBatchSlots
		slotCapSlide := max(sw+metalMaxPrefill-1, slotCapFull)
		C.gm_configure_slots(ce, C.int(maxBatchSlots), C.int(slotCapSlide), C.int(slotCapFull))
	}
	e := &MetalEngine{
		info:        info,
		eng:         ce,
		slotSeqLens: make([]int, max(1, maxBatchSlots)),
		vocab:       vocab,
		logitsBuf:   make([]float32, vocab),
	}
	if maxBatchSlots > 1 {
		slotCapFull := maxFull / maxBatchSlots
		if err := e.maybeInitPagedKVLocked(maxBatchSlots, slotCapFull); err != nil {
			_ = e.Close()
			return nil, err
		}
	}
	rng := rand.New(rand.NewSource(seed))
	normBuf := make([]float32, hidden)
	for i := range normBuf {
		normBuf[i] = float32(rng.NormFloat64() * 0.05)
	}
	ropeTbl := make([]float32, maxRoPE*headDim)
	half := headDim / 2
	for pos := 0; pos < maxRoPE; pos++ {
		for i := 0; i < half; i++ {
			freq := float64(pos) / math.Pow(500000.0, float64(2*i)/float64(headDim))
			ropeTbl[pos*headDim+i*2] = float32(math.Cos(freq))
			ropeTbl[pos*headDim+i*2+1] = float32(math.Sin(freq))
		}
	}
	e.eng.ropeTable = C.gm_alloc_shared(e.eng, C.size_t(len(ropeTbl)*4), unsafe.Pointer(&ropeTbl[0]), &cerr)
	if e.eng.ropeTable == nil {
		_ = e.Close()
		return nil, takeCErr(cerr)
	}
	isSlid := 1
	if fullKVBits == 4 {
		isSlid = 0
	}
	for li := 0; li < numLayers; li++ {
		if C.gm_set_layer_meta(e.eng, C.int(li),
			(*C.float)(&normBuf[0]), (*C.float)(&normBuf[0]), (*C.float)(&normBuf[0]), (*C.float)(&normBuf[0]),
			C.int(isSlid), C.float(500000.0), &cerr) != 0 {
			_ = e.Close()
			return nil, takeCErr(cerr)
		}
	}
	return e, nil
}

func (e *MetalEngine) checkLMHeadArgmaxB8Parity(B int, seed int64) (int, error) {
	h := int(e.eng.hidden)
	in := unsafe.Slice((*float32)(C.gm_contents(e.eng.dBNorm)), B*h)
	rng := rand.New(rand.NewSource(seed))
	for i := range in {
		in[i] = float32(rng.NormFloat64() * 0.5)
	}
	var matches C.int
	var cerr *C.char
	if C.gm_check_lmhead_argmax_b8_parity(e.eng, C.int(B), &matches, &cerr) != 0 {
		return 0, takeCErr(cerr)
	}
	return int(matches), nil
}

func (e *MetalEngine) checkFA2Parity(basePos, B, isSliding, slotIdx int, seed int64) (float32, error) {
	nQ := int(e.eng.nQ)
	nKV := int(e.eng.nKV)
	hd := int(e.eng.headDim)
	rng := rand.New(rand.NewSource(seed))
	qBuf := unsafe.Slice((*float32)(C.gm_contents(e.eng.dBOutQ)), metalMaxPrefill*nQ*hd)
	gBuf := unsafe.Slice((*float32)(C.gm_contents(e.eng.dBOutGate)), metalMaxPrefill*nQ*hd)
	kBuf := unsafe.Slice((*float32)(C.gm_contents(e.eng.dBOutK)), metalMaxPrefill*nKV*hd)
	vBuf := unsafe.Slice((*float32)(C.gm_contents(e.eng.dBOutV)), metalMaxPrefill*nKV*hd)
	effSlot := max(0, slotIdx)
	// Populate K/V cache positions [0 .. basePos + B - 1] via append kernel so both FP16 & Q4 caches are realistic.
	total := basePos + B
	for off := 0; off < total; off += B {
		chunk := min(B, total-off)
		for i := range qBuf[:chunk*nQ*hd] {
			qBuf[i] = float32(rng.NormFloat64() * 0.5)
		}
		for i := range kBuf[:chunk*nKV*hd] {
			kBuf[i] = float32(rng.NormFloat64() * 0.5)
			vBuf[i] = float32(rng.NormFloat64() * 0.5)
		}
		vs := unsafe.Slice((*C.int)(C.gm_contents(e.eng.dVerifyState)), 2)
		vs[0] = C.int(off)
		vs[1] = C.int(chunk)
		var cerr *C.char
		if C.gm_append_kv_test(e.eng, C.int(chunk), C.int(effSlot), C.int(isSliding), &cerr) != 0 {
			return 0, takeCErr(cerr)
		}
	}
	for i := range qBuf[:B*nQ*hd] {
		qBuf[i] = float32(rng.NormFloat64() * 0.5)
		gBuf[i] = float32(rng.NormFloat64() * 1.0)
	}
	var maxErr C.float
	var cerr *C.char
	if C.gm_check_fa2_parity(e.eng, C.int(basePos), C.int(B), C.int(isSliding), C.int(slotIdx), &maxErr, &cerr) != 0 {
		return 0, takeCErr(cerr)
	}
	return float32(maxErr), nil
}

func (e *MetalEngine) benchPagedVsContigSplitAttn(slots, positions []int, splits, warmup, iters int, seed int64, remap bool) (contigMs, pagedMs float64, maxErr float32, err error) {
	B := len(slots)
	nQ := int(e.eng.nQ)
	nKV := int(e.eng.nKV)
	hd := int(e.eng.headDim)
	rng := rand.New(rand.NewSource(seed))
	qBuf := unsafe.Slice((*float32)(C.gm_contents(e.eng.dBOutQ)), metalMaxPrefill*nQ*hd)
	gBuf := unsafe.Slice((*float32)(C.gm_contents(e.eng.dBOutGate)), metalMaxPrefill*nQ*hd)
	kBuf := unsafe.Slice((*float32)(C.gm_contents(e.eng.dBOutK)), metalMaxPrefill*nKV*hd)
	vBuf := unsafe.Slice((*float32)(C.gm_contents(e.eng.dBOutV)), metalMaxPrefill*nKV*hd)
	maxBPS := int(e.eng.maxBlocksPerSlot)
	// Map each slot identically to contiguous layout so we can compare kernel latency apples-to-apples.
	bt := unsafe.Slice((*int32)(C.gm_contents(e.eng.dBlockTable)), int(e.eng.maxBatchSlots)*maxBPS)
	for s := 0; s < int(e.eng.maxBatchSlots); s++ {
		for b := 0; b < maxBPS; b++ {
			bt[s*maxBPS+b] = int32(s*maxBPS + b)
		}
	}
	for b := range B {
		total := positions[b] + 1
		for off := 0; off < total; off += metalMaxPrefill {
			chunk := min(metalMaxPrefill, total-off)
			for i := 0; i < chunk*nKV*hd; i++ {
				kBuf[i] = float32(rng.NormFloat64() * 0.5)
				vBuf[i] = float32(rng.NormFloat64() * 0.5)
			}
			vs := unsafe.Slice((*C.int)(C.gm_contents(e.eng.dVerifyState)), 2)
			vs[0] = C.int(off)
			vs[1] = C.int(chunk)
			var cerr *C.char
			if C.gm_append_kv_test(e.eng, C.int(chunk), C.int(slots[b]), 0, &cerr) != 0 {
				return 0, 0, 0, takeCErr(cerr)
			}
		}
	}
	for i := 0; i < B*nQ*hd; i++ {
		qBuf[i] = float32(rng.NormFloat64() * 0.5)
		gBuf[i] = float32(rng.NormFloat64() * 1.0)
	}
	cSlots := make([]C.int, B)
	cPos := make([]C.int, B)
	for i := range B {
		cSlots[i] = C.int(slots[i])
		cPos[i] = C.int(positions[i])
	}
	ref := make([]float32, B*nQ*hd)
	got := make([]float32, B*nQ*hd)
	var cContig, cPaged C.double
	var cerr *C.char
	if C.gm_bench_slot_attn_mode(e.eng, &cSlots[0], &cPos[0], C.int(B), C.int(splits), 1, 0, C.int(warmup), C.int(iters), &cContig, (*C.float)(&ref[0]), &cerr) != 0 {
		return 0, 0, 0, takeCErr(cerr)
	}
	// Permute the first and final (possibly partial) page through a spare
	// physical block. A kernel that assumes an identity table now sees
	// different keys and values. Keep the timed reference contiguous.
	if remap {
		first := slots[0] * maxBPS
		last := first + positions[0]/PagedKVBlockSize
		spare := first + maxBPS - 1
		if last <= first || last >= spare || spare >= len(bt) {
			return 0, 0, 0, fmt.Errorf("paged fixture needs two active pages and a spare")
		}
		for _, pair := range [][2]int{{first, spare}, {last, first}, {spare, last}} {
			if C.gm_copy_kv_block(e.eng, C.int(pair[1]), C.int(pair[0]), &cerr) != 0 {
				return 0, 0, 0, takeCErr(cerr)
			}
		}
		bt[first], bt[last] = bt[last], bt[first]
	}
	if C.gm_bench_slot_attn_mode(e.eng, &cSlots[0], &cPos[0], C.int(B), C.int(splits), 1, 1, C.int(warmup), C.int(iters), &cPaged, (*C.float)(&got[0]), &cerr) != 0 {
		return 0, 0, 0, takeCErr(cerr)
	}
	for i := range ref {
		d := float32(math.Abs(float64(ref[i] - got[i])))
		if !(d <= maxErr) {
			maxErr = d
		}
	}
	return float64(cContig), float64(cPaged), maxErr, nil
}

func (e *MetalEngine) benchStepSlotsMixedTimed(slots, positions, tokens, logitRows []int) (gpuMs, wallMs float64, preds []int, err error) {
	if e.radixKV != nil {
		if err := e.preparePagedWritesLocked(slots, positions); err != nil {
			return 0, 0, nil, err
		}
	}
	cSlots := make([]C.int, len(slots))
	cPos := make([]C.int, len(positions))
	cToks := make([]C.int, len(tokens))
	for i := range slots {
		cSlots[i] = C.int(slots[i])
		cPos[i] = C.int(positions[i])
		cToks[i] = C.int(tokens[i])
	}
	var cLogitPtr, cPredPtr *C.int
	var cLogit, cPreds []C.int
	if len(logitRows) > 0 {
		cLogit = make([]C.int, len(logitRows))
		cPreds = make([]C.int, len(logitRows))
		for i, r := range logitRows {
			cLogit[i] = C.int(r)
		}
		cLogitPtr = &cLogit[0]
		cPredPtr = &cPreds[0]
	}
	var cg, cw C.double
	var cerr *C.char
	if C.gm_step_slots_mixed_impl(e.eng, &cSlots[0], &cPos[0], &cToks[0], C.int(len(slots)),
		cLogitPtr, C.int(len(logitRows)), cPredPtr, &cg, &cw, &cerr) != 0 {
		return 0, 0, nil, takeCErr(cerr)
	}
	if len(logitRows) > 0 {
		preds = make([]int, len(logitRows))
		for i := range preds {
			preds[i] = int(cPreds[i])
		}
	}
	return float64(cg), float64(cw), preds, nil
}
