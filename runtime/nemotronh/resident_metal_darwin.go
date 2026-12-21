//go:build darwin && cgo

package nemotronh

/*
#cgo CFLAGS: -x objective-c -fobjc-arc
#cgo LDFLAGS: -framework Metal -framework Foundation
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    void *w, *s, *b;
    int32_t rows, cols, gs;
} nhx_lin;

typedef struct {
    int32_t kind; // 0=mamba, 1=moe, 2=attn
    void *normW;  // [hidden] F32
    // Mamba-2
    nhx_lin inProj, outProj;
    void *convW, *convB, *aLog, *D, *dtBias, *mNormW;
    void *convState, *ssmState;
    // MoE
    void *gateWBF16, *eBias;
    nhx_lin fc1, fc2; // stacked [E, ...]
    nhx_lin shUp, shDown;
    // Attention
    nhx_lin qProj, kProj, vProj, oProj;
    void *kCache, *vCache;
} nhx_layer;

typedef struct {
    void *dev, *queue;
    void *pEmbed, *pRMS, *pAdd, *pGEMV, *pConv, *pMamba, *pGatedNorm;
    void *pRouter, *pMoEFC1, *pMoEFC2, *pKVAppend, *pGQADec, *pGQASplit, *pGQACombine, *pLMS1, *pArgS2;
    void *pEmbedB, *pRMSB, *pGEMMB, *pConvB, *pMambaB, *pGatedNormB;
    void *pRouterB, *pMoEBuild, *pMoEFC1G, *pMoEFC2G, *pMoERed, *pKVAppendB, *pGQAPrefillB;

    nhx_lin embed, lmHead;
    void *normFW;
    nhx_layer *layers;
    int32_t nLayers, hidden, vocab, maxCtx, gs;
    int32_t mHeads, mHeadDim, mState, mGroups, mConvK, mInter, mConvDim;
    int32_t nExperts, topK, moeInter, shInter, normTopk;
    float dtMin, dtMax, eps, routedScale, attnScale;
    int32_t nQHeads, nKVHeads, headDim;

    void *dTokID, *dX, *dNorm, *dTmp, *dInProj, *dConvOut, *dMambaY, *dMambaOut;
    void *dTopIdx, *dTopW, *dMoEAct, *dShAct;
    void *dQ, *dK, *dV, *dAttnOut;
    void *dSplitM, *dSplitL, *dSplitO;
    void *dTokIDsB, *dXB, *dNormB, *dInProjB, *dConvOutB, *dMambaYB, *dMambaOutB;
    void *dTopIdxB, *dTopWB, *dGrpOff, *dGrpLen, *dGrpTok, *dGrpSlot, *dGrpW;
    void *dMoEActB, *dMoEPartialB, *dShActB;
    void *dQB, *dKB, *dVB, *dAttnOutB;
    void *dLogits, *dArgVals, *dArgIdx, *dOutTok;
    int32_t lmTGs, maxPrefillB, maxSplits;
    uint64_t usedBytes;
} nhx_ctx;

typedef struct { int32_t rows, cols, gs, flags; } nhx_gemv_p;
typedef struct { int32_t convDim, kSize, inProjOff; } nhx_conv_p;
typedef struct { int32_t numHeads, headDim, stateSize, nGroups, inter, convDim; float dtMin, dtMax; } nhx_mamba_p;
typedef struct { int32_t inter, groupSize; float eps; } nhx_gnorm_p;
typedef struct { int32_t numExperts, hidden, topK, normTopk; float routedScale; } nhx_router_p;
typedef struct { int32_t hidden, inter, topK, gs; } nhx_moe_p;
typedef struct { int32_t pos, numQHeads, numKVHeads, headDim; float scale; int32_t numSplits, batch; } nhx_gqa_p;
typedef struct { int32_t vocab, cols, gs, writeLogits; } nhx_lm_p;
typedef struct { int32_t rows, cols, gs, batch, flags; } nhx_batch_p;
typedef struct { int32_t n, batch; float eps; } nhx_rmsb_p;
typedef struct { int32_t convDim, kSize, inProjOff, inProjStride, batch; } nhx_convb_p;
typedef struct { int32_t numHeads, headDim, stateSize, nGroups, inter, convDim, inProjStride, batch; float dtMin, dtMax; } nhx_mambab_p;
typedef struct { int32_t inter, groupSize, inProjStride, batch; float eps; } nhx_gnormb_p;
typedef struct { int32_t numExperts, hidden, topK, normTopk, batch; float routedScale; } nhx_routerb_p;
typedef struct { int32_t hidden, inter, numExperts, topK, batch, gs; } nhx_moeb_p;

static void nhx_rel(void *p) { if (p) (void)(__bridge_transfer id)p; }
static char* nhx_dup(NSString *s) { return strdup(s ? s.UTF8String : "Metal error"); }

static void* nhx_mk_pipe(id<MTLDevice> dev, id<MTLLibrary> lib, const char *name, char **errOut) {
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) { if (errOut) *errOut = nhx_dup([NSString stringWithFormat:@"missing MSL kernel %s", name]); return NULL; }
    NSError *err = nil;
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!ps) { if (errOut) *errOut = nhx_dup(err ? err.localizedDescription : @"pipe err"); return NULL; }
    return (__bridge_retained void*)ps;
}

static void* nhx_alloc(nhx_ctx *c, size_t n, const void *src) {
    if (n == 0) n = 4;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)c->dev;
    id<MTLBuffer> b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
    if (!b) return NULL;
    if (src) memcpy([b contents], src, n);
    c->usedBytes += (uint64_t)n;
    return (__bridge_retained void*)b;
}

static void nhx_free_lin(nhx_lin *l) {
    nhx_rel(l->w); l->w = NULL;
    nhx_rel(l->s); l->s = NULL;
    nhx_rel(l->b); l->b = NULL;
}

static void nhx_destroy(nhx_ctx *c) {
    if (!c) return;
    @autoreleasepool {
        nhx_free_lin(&c->embed);
        nhx_free_lin(&c->lmHead);
        nhx_rel(c->normFW);
        if (c->layers) {
            for (int i = 0; i < c->nLayers; ++i) {
                nhx_layer *ly = &c->layers[i];
                nhx_rel(ly->normW);
                nhx_free_lin(&ly->inProj); nhx_free_lin(&ly->outProj);
                nhx_rel(ly->convW); nhx_rel(ly->convB); nhx_rel(ly->aLog); nhx_rel(ly->D);
                nhx_rel(ly->dtBias); nhx_rel(ly->mNormW);
                nhx_rel(ly->convState); nhx_rel(ly->ssmState);
                nhx_rel(ly->gateWBF16); nhx_rel(ly->eBias);
                nhx_free_lin(&ly->fc1); nhx_free_lin(&ly->fc2);
                nhx_free_lin(&ly->shUp); nhx_free_lin(&ly->shDown);
                nhx_free_lin(&ly->qProj); nhx_free_lin(&ly->kProj); nhx_free_lin(&ly->vProj); nhx_free_lin(&ly->oProj);
                nhx_rel(ly->kCache); nhx_rel(ly->vCache);
            }
            free(c->layers);
        }
        nhx_rel(c->dTokID); nhx_rel(c->dX); nhx_rel(c->dNorm); nhx_rel(c->dTmp);
        nhx_rel(c->dInProj); nhx_rel(c->dConvOut); nhx_rel(c->dMambaY); nhx_rel(c->dMambaOut);
        nhx_rel(c->dTopIdx); nhx_rel(c->dTopW); nhx_rel(c->dMoEAct); nhx_rel(c->dShAct);
        nhx_rel(c->dQ); nhx_rel(c->dK); nhx_rel(c->dV); nhx_rel(c->dAttnOut);
        nhx_rel(c->dSplitM); nhx_rel(c->dSplitL); nhx_rel(c->dSplitO);
        nhx_rel(c->dTokIDsB); nhx_rel(c->dXB); nhx_rel(c->dNormB);
        nhx_rel(c->dInProjB); nhx_rel(c->dConvOutB); nhx_rel(c->dMambaYB); nhx_rel(c->dMambaOutB);
        nhx_rel(c->dTopIdxB); nhx_rel(c->dTopWB);
        nhx_rel(c->dGrpOff); nhx_rel(c->dGrpLen); nhx_rel(c->dGrpTok); nhx_rel(c->dGrpSlot); nhx_rel(c->dGrpW);
        nhx_rel(c->dMoEActB); nhx_rel(c->dMoEPartialB); nhx_rel(c->dShActB);
        nhx_rel(c->dQB); nhx_rel(c->dKB); nhx_rel(c->dVB); nhx_rel(c->dAttnOutB);
        nhx_rel(c->dLogits); nhx_rel(c->dArgVals); nhx_rel(c->dArgIdx); nhx_rel(c->dOutTok);
        nhx_rel(c->pEmbed); nhx_rel(c->pRMS); nhx_rel(c->pAdd); nhx_rel(c->pGEMV);
        nhx_rel(c->pConv); nhx_rel(c->pMamba); nhx_rel(c->pGatedNorm);
        nhx_rel(c->pRouter); nhx_rel(c->pMoEFC1); nhx_rel(c->pMoEFC2);
        nhx_rel(c->pKVAppend); nhx_rel(c->pGQADec); nhx_rel(c->pGQASplit); nhx_rel(c->pGQACombine);
        nhx_rel(c->pLMS1); nhx_rel(c->pArgS2);
        nhx_rel(c->pEmbedB); nhx_rel(c->pRMSB); nhx_rel(c->pGEMMB); nhx_rel(c->pConvB); nhx_rel(c->pMambaB); nhx_rel(c->pGatedNormB);
        nhx_rel(c->pRouterB); nhx_rel(c->pMoEBuild); nhx_rel(c->pMoEFC1G); nhx_rel(c->pMoEFC2G); nhx_rel(c->pMoERed);
        nhx_rel(c->pKVAppendB); nhx_rel(c->pGQAPrefillB);
        nhx_rel(c->queue); nhx_rel(c->dev);
        free(c);
    }
}

static nhx_ctx* nhx_create(const char *mslSrc, int32_t nLayers, int32_t hidden, int32_t vocab,
                           int32_t maxCtx, int32_t gs,
                           int32_t mHeads, int32_t mHeadDim, int32_t mState, int32_t mGroups, int32_t mConvK,
                           float dtMin, float dtMax, float eps,
                           int32_t nExperts, int32_t topK, int32_t moeInter, int32_t shInter,
                           int32_t normTopk, float routedScale,
                           int32_t nQHeads, int32_t nKVHeads, int32_t headDim,
                           char **errOut) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { if (errOut) *errOut = strdup("no Metal device"); return NULL; }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) { if (errOut) *errOut = strdup("no Metal queue"); return NULL; }
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:mslSrc]
                                               options:[[MTLCompileOptions alloc] init] error:&err];
        if (!lib) { if (errOut) *errOut = nhx_dup(err ? err.localizedDescription : @"MSL compile error"); return NULL; }

        nhx_ctx *c = (nhx_ctx*)calloc(1, sizeof(nhx_ctx));
        c->dev = (__bridge_retained void*)dev;
        c->queue = (__bridge_retained void*)q;
        c->nLayers = nLayers; c->hidden = hidden; c->vocab = vocab; c->maxCtx = maxCtx; c->gs = gs;
        c->mHeads = mHeads; c->mHeadDim = mHeadDim; c->mState = mState; c->mGroups = mGroups; c->mConvK = mConvK;
        c->mInter = mHeads * mHeadDim;
        c->mConvDim = c->mInter + 2 * mGroups * mState;
        c->dtMin = dtMin; c->dtMax = dtMax; c->eps = eps;
        c->nExperts = nExperts; c->topK = topK; c->moeInter = moeInter; c->shInter = shInter;
        c->normTopk = normTopk; c->routedScale = routedScale;
        c->nQHeads = nQHeads; c->nKVHeads = nKVHeads; c->headDim = headDim;
        c->attnScale = (headDim > 0) ? (1.0f / sqrtf((float)headDim)) : 1.0f;
        c->lmTGs = 512;
        c->maxPrefillB = 32;
        c->maxSplits = 32;
        c->layers = (nhx_layer*)calloc((size_t)nLayers, sizeof(nhx_layer));

        if (!(c->pEmbed = nhx_mk_pipe(dev, lib, "nh_mlx4_embed_lookup", errOut)) ||
            !(c->pRMS = nhx_mk_pipe(dev, lib, "nh_rmsnorm_f32", errOut)) ||
            !(c->pAdd = nhx_mk_pipe(dev, lib, "nh_res_add_f32", errOut)) ||
            !(c->pGEMV = nhx_mk_pipe(dev, lib, "nh_mlx4_gemv", errOut)) ||
            !(c->pConv = nhx_mk_pipe(dev, lib, "nh_conv1d_step_silu", errOut)) ||
            !(c->pMamba = nhx_mk_pipe(dev, lib, "nh_mamba2_step_f32", errOut)) ||
            !(c->pGatedNorm = nhx_mk_pipe(dev, lib, "nh_mamba_rmsnorm_gated_f32", errOut)) ||
            !(c->pRouter = nhx_mk_pipe(dev, lib, "nh_router_topk_f32", errOut)) ||
            !(c->pMoEFC1 = nhx_mk_pipe(dev, lib, "nh_mlx4_moe_fc1_relu2", errOut)) ||
            !(c->pMoEFC2 = nhx_mk_pipe(dev, lib, "nh_mlx4_moe_fc2_sparse_accum", errOut)) ||
            !(c->pKVAppend = nhx_mk_pipe(dev, lib, "nh_kv_append_fp16", errOut)) ||
            !(c->pGQADec = nhx_mk_pipe(dev, lib, "nh_nope_gqa_decode_fp16", errOut)) ||
            !(c->pGQASplit = nhx_mk_pipe(dev, lib, "nh_nope_gqa_split_fp16", errOut)) ||
            !(c->pGQACombine = nhx_mk_pipe(dev, lib, "nh_nope_gqa_split_combine", errOut)) ||
            !(c->pLMS1 = nhx_mk_pipe(dev, lib, "nh_mlx4_lmhead_s1", errOut)) ||
            !(c->pArgS2 = nhx_mk_pipe(dev, lib, "nh_argmax_s2", errOut)) ||
            !(c->pEmbedB = nhx_mk_pipe(dev, lib, "nh_mlx4_embed_batch", errOut)) ||
            !(c->pRMSB = nhx_mk_pipe(dev, lib, "nh_rmsnorm_batch", errOut)) ||
            !(c->pGEMMB = nhx_mk_pipe(dev, lib, "nh_mlx4_gemm_batch", errOut)) ||
            !(c->pConvB = nhx_mk_pipe(dev, lib, "nh_conv1d_batch_silu", errOut)) ||
            !(c->pMambaB = nhx_mk_pipe(dev, lib, "nh_mamba2_batch_f32", errOut)) ||
            !(c->pGatedNormB = nhx_mk_pipe(dev, lib, "nh_mamba_rmsnorm_gated_batch", errOut)) ||
            !(c->pRouterB = nhx_mk_pipe(dev, lib, "nh_router_topk_batch_f32", errOut)) ||
            !(c->pMoEBuild = nhx_mk_pipe(dev, lib, "nh_moe_build_groups", errOut)) ||
            !(c->pMoEFC1G = nhx_mk_pipe(dev, lib, "nh_mlx4_moe_fc1_grouped_relu2", errOut)) ||
            !(c->pMoEFC2G = nhx_mk_pipe(dev, lib, "nh_mlx4_moe_fc2_grouped_sparse", errOut)) ||
            !(c->pMoERed = nhx_mk_pipe(dev, lib, "nh_moe_reduce_batch", errOut)) ||
            !(c->pKVAppendB = nhx_mk_pipe(dev, lib, "nh_kv_append_batch_fp16", errOut)) ||
            !(c->pGQAPrefillB = nhx_mk_pipe(dev, lib, "nh_nope_gqa_prefill_batch_fp16", errOut))) {
            nhx_destroy(c);
            return NULL;
        }

        int32_t inProjDim = c->mInter + c->mConvDim + mHeads;
        int32_t qDim = nQHeads * headDim;
        int32_t kvDim = nKVHeads * headDim;
        size_t MB = (size_t)c->maxPrefillB;
        size_t btK = MB * (size_t)(topK > 0 ? topK : 1);
        c->dTokID = nhx_alloc(c, 4, NULL);
        c->dX = nhx_alloc(c, (size_t)hidden * 4, NULL);
        c->dNorm = nhx_alloc(c, (size_t)hidden * 4, NULL);
        c->dTmp = nhx_alloc(c, (size_t)hidden * 4, NULL);
        c->dInProj = nhx_alloc(c, (size_t)(inProjDim > 0 ? inProjDim : 4) * 4, NULL);
        c->dConvOut = nhx_alloc(c, (size_t)(c->mConvDim > 0 ? c->mConvDim : 4) * 4, NULL);
        c->dMambaY = nhx_alloc(c, (size_t)(c->mInter > 0 ? c->mInter : 4) * 4, NULL);
        c->dMambaOut = nhx_alloc(c, (size_t)(c->mInter > 0 ? c->mInter : 4) * 4, NULL);
        c->dTopIdx = nhx_alloc(c, (size_t)(topK > 0 ? topK : 4) * 4, NULL);
        c->dTopW = nhx_alloc(c, (size_t)(topK > 0 ? topK : 4) * 4, NULL);
        c->dMoEAct = nhx_alloc(c, (size_t)(topK * moeInter > 0 ? topK * moeInter : 4) * 4, NULL);
        c->dShAct = nhx_alloc(c, (size_t)(shInter > 0 ? shInter : 4) * 4, NULL);
        c->dQ = nhx_alloc(c, (size_t)(qDim > 0 ? qDim : 4) * 4, NULL);
        c->dK = nhx_alloc(c, (size_t)(kvDim > 0 ? kvDim : 4) * 4, NULL);
        c->dV = nhx_alloc(c, (size_t)(kvDim > 0 ? kvDim : 4) * 4, NULL);
        c->dAttnOut = nhx_alloc(c, (size_t)(qDim > 0 ? qDim : 4) * 4, NULL);
        c->dSplitM = nhx_alloc(c, (size_t)(nQHeads > 0 ? nQHeads * c->maxSplits : 4) * 4, NULL);
        c->dSplitL = nhx_alloc(c, (size_t)(nQHeads > 0 ? nQHeads * c->maxSplits : 4) * 4, NULL);
        c->dSplitO = nhx_alloc(c, (size_t)(qDim > 0 ? qDim * c->maxSplits : 4) * 4, NULL);
        c->dTokIDsB = nhx_alloc(c, MB * 4, NULL);
        c->dXB = nhx_alloc(c, MB * (size_t)hidden * 4, NULL);
        c->dNormB = nhx_alloc(c, MB * (size_t)hidden * 4, NULL);
        c->dInProjB = nhx_alloc(c, MB * (size_t)(inProjDim > 0 ? inProjDim : 1) * 4, NULL);
        c->dConvOutB = nhx_alloc(c, MB * (size_t)(c->mConvDim > 0 ? c->mConvDim : 1) * 4, NULL);
        c->dMambaYB = nhx_alloc(c, MB * (size_t)(c->mInter > 0 ? c->mInter : 1) * 4, NULL);
        c->dMambaOutB = nhx_alloc(c, MB * (size_t)(c->mInter > 0 ? c->mInter : 1) * 4, NULL);
        c->dTopIdxB = nhx_alloc(c, btK * 4, NULL);
        c->dTopWB = nhx_alloc(c, btK * 4, NULL);
        c->dGrpOff = nhx_alloc(c, (size_t)(nExperts > 0 ? nExperts : 1) * 4, NULL);
        c->dGrpLen = nhx_alloc(c, (size_t)(nExperts > 0 ? nExperts : 1) * 4, NULL);
        c->dGrpTok = nhx_alloc(c, btK * 4, NULL);
        c->dGrpSlot = nhx_alloc(c, btK * 4, NULL);
        c->dGrpW = nhx_alloc(c, btK * 4, NULL);
        c->dMoEActB = nhx_alloc(c, btK * (size_t)(moeInter > 0 ? moeInter : 1) * 4, NULL);
        c->dMoEPartialB = nhx_alloc(c, btK * (size_t)hidden * 4, NULL);
        c->dShActB = nhx_alloc(c, MB * (size_t)(shInter > 0 ? shInter : 1) * 4, NULL);
        c->dQB = nhx_alloc(c, MB * (size_t)(qDim > 0 ? qDim : 1) * 4, NULL);
        c->dKB = nhx_alloc(c, MB * (size_t)(kvDim > 0 ? kvDim : 1) * 4, NULL);
        c->dVB = nhx_alloc(c, MB * (size_t)(kvDim > 0 ? kvDim : 1) * 4, NULL);
        c->dAttnOutB = nhx_alloc(c, MB * (size_t)(qDim > 0 ? qDim : 1) * 4, NULL);
        c->dLogits = nhx_alloc(c, (size_t)vocab * 4, NULL);
        c->dArgVals = nhx_alloc(c, (size_t)c->lmTGs * 4, NULL);
        c->dArgIdx = nhx_alloc(c, (size_t)c->lmTGs * 4, NULL);
        c->dOutTok = nhx_alloc(c, 4, NULL);
        return c;
    }
}

static void nhx_zero_buf(void *p) {
    if (!p) return;
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)p;
    memset([b contents], 0, [b length]);
}

static void nhx_reset_state(nhx_ctx *c) {
    for (int i = 0; i < c->nLayers; ++i) {
        nhx_layer *ly = &c->layers[i];
        if (ly->kind == 0) {
            nhx_zero_buf(ly->convState);
            nhx_zero_buf(ly->ssmState);
        }
    }
}

static void nhx_enc_gemv(id<MTLComputeCommandEncoder> enc, nhx_ctx *c, nhx_lin *l,
                         void *xBuf, void *outBuf, int32_t flags) {
    nhx_gemv_p gp = {l->rows, l->cols, l->gs, flags};
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pGEMV];
    [enc setBuffer:(__bridge id<MTLBuffer>)l->w offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)l->s offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)l->b offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)xBuf offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)outBuf offset:0 atIndex:4];
    [enc setBytes:&gp length:sizeof(gp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((l->rows + 3) / 4), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void nhx_encode_token(id<MTLComputeCommandEncoder> enc, nhx_ctx *c,
                             int32_t tokID, int32_t pos, int32_t runHead, int32_t wantLogits) {
    int32_t H = c->hidden;
    float eps = c->eps;

    // 1. Embedding lookup
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pEmbed];
    [enc setBuffer:(__bridge id<MTLBuffer>)c->embed.w offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)c->embed.s offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)c->embed.b offset:0 atIndex:2];
    [enc setBytes:&tokID length:4 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)c->dX offset:0 atIndex:4];
    [enc setBytes:&H length:4 atIndex:5];
    [enc setBytes:&c->gs length:4 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((H + 127) / 128), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    // 2. All 52 hybrid layers in a single command buffer!
    for (int li = 0; li < c->nLayers; ++li) {
        nhx_layer *ly = &c->layers[li];

        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pRMS];
        [enc setBuffer:(__bridge id<MTLBuffer>)c->dX offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ly->normW offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)c->dNorm offset:0 atIndex:2];
        [enc setBytes:&H length:4 atIndex:3];
        [enc setBytes:&eps length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (ly->kind == 0) {
            // Mamba-2 layer
            nhx_enc_gemv(enc, c, &ly->inProj, c->dNorm, c->dInProj, 0);

            nhx_conv_p cp = {c->mConvDim, c->mConvK, c->mInter};
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pConv];
            [enc setBuffer:(__bridge id<MTLBuffer>)ly->convState offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dInProj offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)ly->convW offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)ly->convB offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dConvOut offset:0 atIndex:4];
            [enc setBytes:&cp length:sizeof(cp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((c->mConvDim + 127) / 128), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            nhx_mamba_p mp = {c->mHeads, c->mHeadDim, c->mState, c->mGroups, c->mInter, c->mConvDim, c->dtMin, c->dtMax};
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pMamba];
            [enc setBuffer:(__bridge id<MTLBuffer>)ly->ssmState offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dConvOut offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dInProj offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)ly->dtBias offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)ly->aLog offset:0 atIndex:4];
            [enc setBuffer:(__bridge id<MTLBuffer>)ly->D offset:0 atIndex:5];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dMambaY offset:0 atIndex:6];
            [enc setBytes:&mp length:sizeof(mp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)c->mHeads, (NSUInteger)((c->mHeadDim + 3) / 4), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            int32_t gSz = c->mInter / c->mGroups;
            nhx_gnorm_p gp = {c->mInter, gSz, eps};
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pGatedNorm];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dMambaY offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dInProj offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)ly->mNormW offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dMambaOut offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)c->mGroups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            nhx_enc_gemv(enc, c, &ly->outProj, c->dMambaOut, c->dX, 2);
        } else if (ly->kind == 1) {
            // ReLU^2 MoE layer (128 routed top-6 + 1 shared expert)
            nhx_router_p rp = {c->nExperts, H, c->topK, c->normTopk, c->routedScale};
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pRouter];
            [enc setBuffer:(__bridge id<MTLBuffer>)ly->gateWBF16 offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)ly->eBias offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dNorm offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dTopIdx offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dTopW offset:0 atIndex:4];
            [enc setBytes:&rp length:sizeof(rp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            nhx_moe_p mp = {H, c->moeInter, c->topK, c->gs};
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pMoEFC1];
            [enc setBuffer:(__bridge id<MTLBuffer>)ly->fc1.w offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)ly->fc1.s offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)ly->fc1.b offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dNorm offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dTopIdx offset:0 atIndex:4];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dMoEAct offset:0 atIndex:5];
            [enc setBytes:&mp length:sizeof(mp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((c->moeInter + 3) / 4), (NSUInteger)c->topK, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pMoEFC2];
            [enc setBuffer:(__bridge id<MTLBuffer>)ly->fc2.w offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)ly->fc2.s offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)ly->fc2.b offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dMoEAct offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dTopIdx offset:0 atIndex:4];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dTopW offset:0 atIndex:5];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dX offset:0 atIndex:6];
            [enc setBytes:&mp length:sizeof(mp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((H + 3) / 4), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            if (ly->shUp.w && ly->shDown.w) {
                nhx_enc_gemv(enc, c, &ly->shUp, c->dNorm, c->dShAct, 1); // bit0=relu2
                nhx_enc_gemv(enc, c, &ly->shDown, c->dShAct, c->dX, 6);  // bit1=add_to_out | bit2=sparse_x
            }
        } else {
            // NoPE GQA attention layer (barrier-free short path + FlashDecoding Split-KV for seqLen >= 128)
            nhx_enc_gemv(enc, c, &ly->qProj, c->dNorm, c->dQ, 0);
            nhx_enc_gemv(enc, c, &ly->kProj, c->dNorm, c->dK, 0);
            nhx_enc_gemv(enc, c, &ly->vProj, c->dNorm, c->dV, 0);

            int32_t seqLen = pos + 1;
            int32_t nSplits = 1;
            if (seqLen >= 128) {
                nSplits = (seqLen + 63) / 64;
                if (nSplits > c->maxSplits) nSplits = c->maxSplits;
            }
            nhx_gqa_p ap = {pos, c->nQHeads, c->nKVHeads, c->headDim, c->attnScale, nSplits, 1};
            int32_t kvDim = c->nKVHeads * c->headDim;
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pKVAppend];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dK offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dV offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)ly->kCache offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)ly->vCache offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((kvDim + 127) / 128), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            if (nSplits > 1) {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pGQASplit];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dQ offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)ly->kCache offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)ly->vCache offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dSplitM offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dSplitL offset:0 atIndex:4];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dSplitO offset:0 atIndex:5];
                [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((c->nQHeads + 3) / 4), (NSUInteger)nSplits, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pGQACombine];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dSplitM offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dSplitL offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dSplitO offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dAttnOut offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)c->nQHeads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pGQADec];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dQ offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)ly->kCache offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)ly->vCache offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dAttnOut offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)c->nQHeads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            nhx_enc_gemv(enc, c, &ly->oProj, c->dAttnOut, c->dX, 2);
        }
    }

    if (runHead != 0) {
        // 3. Final norm
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pRMS];
        [enc setBuffer:(__bridge id<MTLBuffer>)c->dX offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)c->normFW offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)c->dNorm offset:0 atIndex:2];
        [enc setBytes:&H length:4 atIndex:3];
        [enc setBytes:&eps length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 4. LM Head + online argmax
        nhx_lm_p lp = {c->vocab, H, c->gs, wantLogits};
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pLMS1];
        [enc setBuffer:(__bridge id<MTLBuffer>)c->lmHead.w offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)c->lmHead.s offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)c->lmHead.b offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)c->dNorm offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)c->dLogits offset:0 atIndex:4];
        [enc setBuffer:(__bridge id<MTLBuffer>)c->dArgVals offset:0 atIndex:5];
        [enc setBuffer:(__bridge id<MTLBuffer>)c->dArgIdx offset:0 atIndex:6];
        [enc setBytes:&lp length:sizeof(lp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)c->lmTGs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pArgS2];
        [enc setBuffer:(__bridge id<MTLBuffer>)c->dArgVals offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)c->dArgIdx offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)c->dOutTok offset:0 atIndex:2];
        [enc setBytes:&c->lmTGs length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

static int nhx_prefill_chunk(nhx_ctx *c, const int32_t *tokIDs, int32_t count, int32_t startPos,
                             int32_t runFinalHead, int32_t wantLogits,
                             int32_t *outTok, float *outLogits, char **errOut) {
    @autoreleasepool {
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)c->queue;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        for (int32_t i = 0; i < count; ++i) {
            int32_t isLast = (i == count - 1);
            int32_t rh = (runFinalHead != 0 && isLast) ? 1 : 0;
            int32_t wl = (rh != 0 && wantLogits != 0) ? 1 : 0;
            nhx_encode_token(enc, c, tokIDs[i], startPos + i, rh, wl);
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            if (errOut) *errOut = nhx_dup(cb.error ? cb.error.localizedDescription : @"command buffer failed");
            return -1;
        }
        if (runFinalHead != 0 && outTok) {
            *outTok = *(int32_t*)[(__bridge id<MTLBuffer>)c->dOutTok contents];
        }
        if (runFinalHead != 0 && wantLogits != 0 && outLogits) {
            memcpy(outLogits, [(__bridge id<MTLBuffer>)c->dLogits contents], (size_t)c->vocab * 4);
        }
        return 0;
    }
}

static void nhx_enc_gemm_b(id<MTLComputeCommandEncoder> enc, nhx_ctx *c, nhx_lin *l,
                           void *xBuf, void *outBuf, int32_t B, int32_t flags) {
    nhx_batch_p bp = {l->rows, l->cols, l->gs, B, flags};
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pGEMMB];
    [enc setBuffer:(__bridge id<MTLBuffer>)l->w offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)l->s offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)l->b offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)xBuf offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)outBuf offset:0 atIndex:4];
    [enc setBytes:&bp length:sizeof(bp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((l->rows + 3) / 4), (NSUInteger)((B + 15) / 16), 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static int nhx_prefill_batch32(nhx_ctx *c, const int32_t *tokIDs, int32_t B, int32_t startPos,
                               int32_t runFinalHead, int32_t wantLogits,
                               int32_t *outTok, float *outLogits, char **errOut) {
    @autoreleasepool {
        memcpy([(__bridge id<MTLBuffer>)c->dTokIDsB contents], tokIDs, (size_t)B * 4);
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)c->queue;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        int32_t H = c->hidden;
        float eps = c->eps;
        int32_t inProjDim = c->mInter + c->mConvDim + c->mHeads;

        // 1. Batched embedding lookup
        nhx_batch_p ep = {H, H, c->gs, B, 0};
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pEmbedB];
        [enc setBuffer:(__bridge id<MTLBuffer>)c->embed.w offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)c->embed.s offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)c->embed.b offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)c->dTokIDsB offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)c->dXB offset:0 atIndex:4];
        [enc setBytes:&ep length:sizeof(ep) atIndex:5];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)H, (NSUInteger)B, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // 2. All 52 hybrid layers batched across B tokens!
        for (int li = 0; li < c->nLayers; ++li) {
            nhx_layer *ly = &c->layers[li];

            nhx_rmsb_p rp = {H, B, eps};
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pRMSB];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dXB offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)ly->normW offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dNormB offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (ly->kind == 0) {
                nhx_enc_gemm_b(enc, c, &ly->inProj, c->dNormB, c->dInProjB, B, 0);

                nhx_convb_p cp = {c->mConvDim, c->mConvK, c->mInter, inProjDim, B};
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pConvB];
                [enc setBuffer:(__bridge id<MTLBuffer>)ly->convState offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dInProjB offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)ly->convW offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)ly->convB offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dConvOutB offset:0 atIndex:4];
                [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((c->mConvDim + 127) / 128), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                nhx_mambab_p mp = {c->mHeads, c->mHeadDim, c->mState, c->mGroups, c->mInter, c->mConvDim, inProjDim, B, c->dtMin, c->dtMax};
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pMambaB];
                [enc setBuffer:(__bridge id<MTLBuffer>)ly->ssmState offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dConvOutB offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dInProjB offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)ly->dtBias offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)ly->aLog offset:0 atIndex:4];
                [enc setBuffer:(__bridge id<MTLBuffer>)ly->D offset:0 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dMambaYB offset:0 atIndex:6];
                [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)c->mHeads, (NSUInteger)((c->mHeadDim + 3) / 4), 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                int32_t gSz = c->mInter / c->mGroups;
                nhx_gnormb_p gp = {c->mInter, gSz, inProjDim, B, eps};
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pGatedNormB];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dMambaYB offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dInProjB offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)ly->mNormW offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dMambaOutB offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)c->mGroups, (NSUInteger)B, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                nhx_enc_gemm_b(enc, c, &ly->outProj, c->dMambaOutB, c->dXB, B, 2);
            } else if (ly->kind == 1) {
                nhx_routerb_p rbp = {c->nExperts, H, c->topK, c->normTopk, B, c->routedScale};
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pRouterB];
                [enc setBuffer:(__bridge id<MTLBuffer>)ly->gateWBF16 offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)ly->eBias offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dNormB offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dTopIdxB offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dTopWB offset:0 atIndex:4];
                [enc setBytes:&rbp length:sizeof(rbp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                nhx_moeb_p mbp = {H, c->moeInter, c->nExperts, c->topK, B, c->gs};
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pMoEBuild];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dTopIdxB offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dTopWB offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dGrpOff offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dGrpLen offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dGrpTok offset:0 atIndex:4];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dGrpSlot offset:0 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dGrpW offset:0 atIndex:6];
                [enc setBytes:&mbp length:sizeof(mbp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pMoEFC1G];
                [enc setBuffer:(__bridge id<MTLBuffer>)ly->fc1.w offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)ly->fc1.s offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)ly->fc1.b offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dNormB offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dGrpOff offset:0 atIndex:4];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dGrpLen offset:0 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dGrpTok offset:0 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dGrpSlot offset:0 atIndex:7];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dMoEActB offset:0 atIndex:8];
                [enc setBytes:&mbp length:sizeof(mbp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((c->moeInter + 3) / 4), (NSUInteger)c->nExperts, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pMoEFC2G];
                [enc setBuffer:(__bridge id<MTLBuffer>)ly->fc2.w offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)ly->fc2.s offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)ly->fc2.b offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dMoEActB offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dGrpOff offset:0 atIndex:4];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dGrpLen offset:0 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dGrpSlot offset:0 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dGrpW offset:0 atIndex:7];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dMoEPartialB offset:0 atIndex:8];
                [enc setBytes:&mbp length:sizeof(mbp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((H + 3) / 4), (NSUInteger)c->nExperts, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pMoERed];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dMoEPartialB offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dXB offset:0 atIndex:1];
                [enc setBytes:&mbp length:sizeof(mbp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)H, (NSUInteger)B, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                if (ly->shUp.w && ly->shDown.w) {
                    nhx_enc_gemm_b(enc, c, &ly->shUp, c->dNormB, c->dShActB, B, 1);
                    nhx_enc_gemm_b(enc, c, &ly->shDown, c->dShActB, c->dXB, B, 2);
                }
            } else {
                nhx_enc_gemm_b(enc, c, &ly->qProj, c->dNormB, c->dQB, B, 0);
                nhx_enc_gemm_b(enc, c, &ly->kProj, c->dNormB, c->dKB, B, 0);
                nhx_enc_gemm_b(enc, c, &ly->vProj, c->dNormB, c->dVB, B, 0);

                nhx_gqa_p ap = {startPos, c->nQHeads, c->nKVHeads, c->headDim, c->attnScale, 1, B};
                int32_t kvDim = c->nKVHeads * c->headDim;
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pKVAppendB];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dKB offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dVB offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)ly->kCache offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)ly->vCache offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)kvDim, (NSUInteger)B, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pGQAPrefillB];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dQB offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)ly->kCache offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)ly->vCache offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->dAttnOutB offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((c->nQHeads + 3) / 4), (NSUInteger)B, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                nhx_enc_gemm_b(enc, c, &ly->oProj, c->dAttnOutB, c->dXB, B, 2);
            }
        }

        if (runFinalHead != 0) {
            NSUInteger lastOff = (NSUInteger)(B - 1) * (NSUInteger)H * 4;
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pRMS];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dXB offset:lastOff atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->normFW offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dNorm offset:0 atIndex:2];
            [enc setBytes:&H length:4 atIndex:3];
            [enc setBytes:&eps length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            nhx_lm_p lp = {c->vocab, H, c->gs, wantLogits};
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pLMS1];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->lmHead.w offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->lmHead.s offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->lmHead.b offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dNorm offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dLogits offset:0 atIndex:4];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dArgVals offset:0 atIndex:5];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dArgIdx offset:0 atIndex:6];
            [enc setBytes:&lp length:sizeof(lp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)c->lmTGs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pArgS2];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dArgVals offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dArgIdx offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)c->dOutTok offset:0 atIndex:2];
            [enc setBytes:&c->lmTGs length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            if (errOut) *errOut = nhx_dup(cb.error ? cb.error.localizedDescription : @"batch command buffer failed");
            return -1;
        }
        if (runFinalHead != 0 && outTok) {
            *outTok = *(int32_t*)[(__bridge id<MTLBuffer>)c->dOutTok contents];
        }
        if (runFinalHead != 0 && wantLogits != 0 && outLogits) {
            memcpy(outLogits, [(__bridge id<MTLBuffer>)c->dLogits contents], (size_t)c->vocab * 4);
        }
        return 0;
    }
}

static int nhx_step_token(nhx_ctx *c, int32_t tokID, int32_t pos, int32_t wantLogits,
                          int32_t *outTok, float *outLogits, char **errOut) {
    return nhx_prefill_chunk(c, &tokID, 1, pos, 1, wantLogits, outTok, outLogits, errOut);
}
*/
import "C"

import (
	_ "embed"
	"encoding/binary"
	"fmt"
	"math"
	"path/filepath"
	"runtime"
	"sync"
	"unsafe"
)

//go:embed nemotronh_mlx4_metal.metal
var nemotronhMLX4MetalSource string

// ResidentMetalModel holds a full resident MLX-4bit NemotronH/Cascade-3 model on Apple Silicon Metal 4.
type ResidentMetalModel struct {
	mu     sync.Mutex
	ctx    *C.nhx_ctx
	cfg    NemotronHConfig
	maxCtx int
	seqLen int
}

func (m *ResidentMetalModel) Config() NemotronHConfig { return m.cfg }
func (m *ResidentMetalModel) SeqLen() int             { return m.seqLen }
func (m *ResidentMetalModel) UsedBytes() uint64 {
	if m == nil || m.ctx == nil {
		return 0
	}
	return uint64(m.ctx.usedBytes)
}

func (m *ResidentMetalModel) Reset() {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.ctx != nil {
		C.nhx_reset_state(m.ctx)
	}
	m.seqLen = 0
}

func (m *ResidentMetalModel) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.ctx != nil {
		C.nhx_destroy(m.ctx)
		m.ctx = nil
	}
	return nil
}

func nhxAllocBytes(ctx *C.nhx_ctx, b []byte) (unsafe.Pointer, error) {
	if len(b) == 0 {
		return nil, nil
	}
	p := C.nhx_alloc(ctx, C.size_t(len(b)), unsafe.Pointer(&b[0]))
	runtime.KeepAlive(b)
	if p == nil {
		return nil, fmt.Errorf("nemotronh metal: alloc %d bytes failed", len(b))
	}
	return p, nil
}

func nhxAllocF32(ctx *C.nhx_ctx, f []float32) (unsafe.Pointer, error) {
	if len(f) == 0 {
		return nil, nil
	}
	p := C.nhx_alloc(ctx, C.size_t(len(f)*4), unsafe.Pointer(&f[0]))
	runtime.KeepAlive(f)
	if p == nil {
		return nil, fmt.Errorf("nemotronh metal: alloc %d float32s failed", len(f))
	}
	return p, nil
}

func nhxLoadLin(ctx *C.nhx_ctx, r *SafetensorsReader, prefix string, rows, cols, gs int) (C.nhx_lin, error) {
	var out C.nhx_lin
	wRaw, _, err := r.readRaw(prefix + ".weight")
	if err != nil {
		return out, fmt.Errorf("read %s.weight: %w", prefix, err)
	}
	sRaw, _, err := r.readRaw(prefix + ".scales")
	if err != nil {
		return out, fmt.Errorf("read %s.scales: %w", prefix, err)
	}
	bRaw, _, err := r.readRaw(prefix + ".biases")
	if err != nil {
		return out, fmt.Errorf("read %s.biases: %w", prefix, err)
	}
	out.w, err = nhxAllocBytes(ctx, wRaw)
	if err != nil {
		return out, err
	}
	out.s, err = nhxAllocBytes(ctx, sRaw)
	if err != nil {
		return out, err
	}
	out.b, err = nhxAllocBytes(ctx, bRaw)
	if err != nil {
		return out, err
	}
	out.rows = C.int32_t(rows)
	out.cols = C.int32_t(cols)
	out.gs = C.int32_t(gs)
	return out, nil
}

func nhxReadRaw(r *SafetensorsReader, name string) ([]byte, []int, error) {
	var out []byte
	meta, ok := r.Info(name)
	if !ok {
		return nil, nil, fmt.Errorf("tensor %q not found", name)
	}
	err := r.StreamTensor(name, 8<<20, func(chunk []byte, _ int64) error {
		out = append(out, chunk...)
		return nil
	})
	return out, meta.Shape, err
}

func (r *SafetensorsReader) readRaw(name string) ([]byte, []int, error) {
	return nhxReadRaw(r, name)
}

func nhxReadF32(r *SafetensorsReader, name string) ([]float32, error) {
	f, _, err := r.ReadFloat32(name)
	return f, err
}

func nhxReadBF16Bytes(r *SafetensorsReader, name string) ([]byte, error) {
	raw, meta, err := r.readRaw(name)
	if err != nil {
		return nil, err
	}
	if meta != nil && len(raw) > 0 {
		if info, ok := r.Info(name); ok && info.DType == "F32" {
			// Convert F32 -> BF16 bytes on load if needed.
			n := len(raw) / 4
			out := make([]byte, n*2)
			for i := 0; i < n; i++ {
				fv := math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
				binary.LittleEndian.PutUint16(out[i*2:], MLX4F32ToBF16(fv))
			}
			return out, nil
		}
	}
	return raw, nil
}

// OpenResidentMLX4Metal loads a complete MLX affine 4-bit NemotronH/Cascade-3 checkpoint onto Metal 4.
func OpenResidentMLX4Metal(modelDir string, maxCtx int) (*ResidentMetalModel, error) {
	if maxCtx <= 0 {
		maxCtx = 32768
	}
	cfg, err := LoadConfigFile(filepath.Join(modelDir, "config.json"))
	if err != nil {
		return nil, err
	}
	gs := 64
	if cfg.Quantization != nil && cfg.Quantization.GroupSize > 0 {
		gs = cfg.Quantization.GroupSize
	}
	reader, err := OpenSafetensors(modelDir)
	if err != nil {
		return nil, err
	}
	defer reader.Close()

	dtMin := float32(cfg.TimeStepLimit[0])
	dtMax := float32(cfg.TimeStepLimit[1])
	if dtMax == 0 || math.IsInf(float64(dtMax), 1) || math.IsNaN(float64(dtMax)) {
		dtMax = 1e30
	}
	eps := float32(cfg.LayerNormEpsilon)
	if eps <= 0 {
		eps = 1e-5
	}
	normTopk := int32(0)
	if cfg.NormTopkProb {
		normTopk = 1
	}

	cSrc := C.CString(nemotronhMLX4MetalSource)
	defer C.free(unsafe.Pointer(cSrc))
	var cErr *C.char
	ctx := C.nhx_create(cSrc,
		C.int32_t(cfg.NumHiddenLayers), C.int32_t(cfg.HiddenSize), C.int32_t(cfg.VocabSize),
		C.int32_t(maxCtx), C.int32_t(gs),
		C.int32_t(cfg.MambaNumHeads), C.int32_t(cfg.MambaHeadDim), C.int32_t(cfg.SSMStateSize),
		C.int32_t(cfg.NGroups), C.int32_t(cfg.ConvKernel),
		C.float(dtMin), C.float(dtMax), C.float(eps),
		C.int32_t(cfg.NRoutedExperts), C.int32_t(cfg.NumExpertsPerTok),
		C.int32_t(cfg.MoeIntermediateSize), C.int32_t(cfg.MoeSharedExpertIntermediateSize),
		C.int32_t(normTopk), C.float(cfg.RoutedScalingFactor),
		C.int32_t(cfg.NumAttentionHeads), C.int32_t(cfg.NumKeyValueHeads), C.int32_t(cfg.HeadDim),
		&cErr)
	if ctx == nil {
		msg := "unknown Metal init error"
		if cErr != nil {
			msg = C.GoString(cErr)
			C.free(unsafe.Pointer(cErr))
		}
		return nil, fmt.Errorf("nemotronh metal: %s", msg)
	}
	cleanup := true
	defer func() {
		if cleanup {
			C.nhx_destroy(ctx)
		}
	}()

	H := cfg.HiddenSize
	if ctx.embed, err = nhxLoadLin(ctx, reader, "backbone.embeddings", cfg.VocabSize, H, gs); err != nil {
		return nil, err
	}
	if ctx.lmHead, err = nhxLoadLin(ctx, reader, "lm_head", cfg.VocabSize, H, gs); err != nil {
		return nil, err
	}
	normF, err := nhxReadF32(reader, "backbone.norm_f.weight")
	if err != nil {
		return nil, err
	}
	if ctx.normFW, err = nhxAllocF32(ctx, normF); err != nil {
		return nil, err
	}

	mInter := cfg.MambaIntermediateSize()
	mConvDim := cfg.MambaConvDim()
	mInProj := cfg.MambaInProjDim()
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	layers := unsafe.Slice(ctx.layers, cfg.NumHiddenLayers)

	for li := 0; li < cfg.NumHiddenLayers; li++ {
		ly := &layers[li]
		pfx := fmt.Sprintf("backbone.layers.%d", li)
		nw, err := nhxReadF32(reader, pfx+".norm.weight")
		if err != nil {
			return nil, fmt.Errorf("layer %d norm: %w", li, err)
		}
		if ly.normW, err = nhxAllocF32(ctx, nw); err != nil {
			return nil, err
		}

		switch cfg.LayersBlockType[li] {
		case LayerMamba:
			ly.kind = 0
			mp := pfx + ".mixer"
			if ly.inProj, err = nhxLoadLin(ctx, reader, mp+".in_proj", mInProj, H, gs); err != nil {
				return nil, err
			}
			if ly.outProj, err = nhxLoadLin(ctx, reader, mp+".out_proj", H, mInter, gs); err != nil {
				return nil, err
			}
			cw, err := nhxReadF32(reader, mp+".conv1d.weight")
			if err != nil {
				return nil, err
			}
			cb, err := nhxReadF32(reader, mp+".conv1d.bias")
			if err != nil {
				return nil, err
			}
			al, err := nhxReadF32(reader, mp+".A_log")
			if err != nil {
				return nil, err
			}
			dv, err := nhxReadF32(reader, mp+".D")
			if err != nil {
				return nil, err
			}
			dtb, err := nhxReadF32(reader, mp+".dt_bias")
			if err != nil {
				return nil, err
			}
			mnw, err := nhxReadF32(reader, mp+".norm.weight")
			if err != nil {
				return nil, err
			}
			if ly.convW, err = nhxAllocF32(ctx, cw); err != nil {
				return nil, err
			}
			if ly.convB, err = nhxAllocF32(ctx, cb); err != nil {
				return nil, err
			}
			if ly.aLog, err = nhxAllocF32(ctx, al); err != nil {
				return nil, err
			}
			if ly.D, err = nhxAllocF32(ctx, dv); err != nil {
				return nil, err
			}
			if ly.dtBias, err = nhxAllocF32(ctx, dtb); err != nil {
				return nil, err
			}
			if ly.mNormW, err = nhxAllocF32(ctx, mnw); err != nil {
				return nil, err
			}
			ly.convState = C.nhx_alloc(ctx, C.size_t(mConvDim*cfg.ConvKernel*4), nil)
			ly.ssmState = C.nhx_alloc(ctx, C.size_t(mInter*cfg.SSMStateSize*4), nil)
			C.nhx_zero_buf(ly.convState)
			C.nhx_zero_buf(ly.ssmState)

		case LayerMoE:
			ly.kind = 1
			mp := pfx + ".mixer"
			gwBytes, err := nhxReadBF16Bytes(reader, mp+".gate.weight")
			if err != nil {
				return nil, err
			}
			if ly.gateWBF16, err = nhxAllocBytes(ctx, gwBytes); err != nil {
				return nil, err
			}
			eb, err := nhxReadF32(reader, mp+".gate.e_score_correction_bias")
			if err != nil {
				return nil, err
			}
			if ly.eBias, err = nhxAllocF32(ctx, eb); err != nil {
				return nil, err
			}
			if ly.fc1, err = nhxLoadLin(ctx, reader, mp+".switch_mlp.fc1", cfg.MoeIntermediateSize, H, gs); err != nil {
				return nil, err
			}
			if ly.fc2, err = nhxLoadLin(ctx, reader, mp+".switch_mlp.fc2", H, cfg.MoeIntermediateSize, gs); err != nil {
				return nil, err
			}
			if ly.shUp, err = nhxLoadLin(ctx, reader, mp+".shared_experts.up_proj", cfg.MoeSharedExpertIntermediateSize, H, gs); err != nil {
				return nil, err
			}
			if ly.shDown, err = nhxLoadLin(ctx, reader, mp+".shared_experts.down_proj", H, cfg.MoeSharedExpertIntermediateSize, gs); err != nil {
				return nil, err
			}

		case LayerAttention:
			ly.kind = 2
			mp := pfx + ".mixer"
			if ly.qProj, err = nhxLoadLin(ctx, reader, mp+".q_proj", cfg.NumAttentionHeads*cfg.HeadDim, H, gs); err != nil {
				return nil, err
			}
			if ly.kProj, err = nhxLoadLin(ctx, reader, mp+".k_proj", kvDim, H, gs); err != nil {
				return nil, err
			}
			if ly.vProj, err = nhxLoadLin(ctx, reader, mp+".v_proj", kvDim, H, gs); err != nil {
				return nil, err
			}
			if ly.oProj, err = nhxLoadLin(ctx, reader, mp+".o_proj", H, cfg.NumAttentionHeads*cfg.HeadDim, gs); err != nil {
				return nil, err
			}
			ly.kCache = C.nhx_alloc(ctx, C.size_t(maxCtx*kvDim*2), nil)
			ly.vCache = C.nhx_alloc(ctx, C.size_t(maxCtx*kvDim*2), nil)

		default:
			return nil, fmt.Errorf("nemotronh metal: unsupported layer type %q at layer %d", cfg.LayersBlockType[li], li)
		}
	}

	cleanup = false
	return &ResidentMetalModel{ctx: ctx, cfg: cfg, maxCtx: maxCtx}, nil
}

// StepToken executes one full 52-layer forward pass in a single Metal 4 command buffer.
// Returns the greedy argmax token ID and, when wantLogits is true, a copy of the vocab logits.
func (m *ResidentMetalModel) StepToken(tokID int, wantLogits bool) (int, []float32, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.ctx == nil {
		return 0, nil, fmt.Errorf("nemotronh metal: model is closed")
	}
	if tokID < 0 || tokID >= m.cfg.VocabSize {
		return 0, nil, fmt.Errorf("nemotronh metal: token %d out of [0,%d)", tokID, m.cfg.VocabSize)
	}
	if m.seqLen >= m.maxCtx {
		return 0, nil, fmt.Errorf("nemotronh metal: context full (%d >= %d)", m.seqLen, m.maxCtx)
	}
	var logits []float32
	var lPtr *C.float
	wl := C.int32_t(0)
	if wantLogits {
		logits = make([]float32, m.cfg.VocabSize)
		lPtr = (*C.float)(unsafe.Pointer(&logits[0]))
		wl = 1
	}
	var outTok C.int32_t
	var cErr *C.char
	rc := C.nhx_step_token(m.ctx, C.int32_t(tokID), C.int32_t(m.seqLen), wl, &outTok, lPtr, &cErr)
	if rc != 0 {
		msg := "step failed"
		if cErr != nil {
			msg = C.GoString(cErr)
			C.free(unsafe.Pointer(cErr))
		}
		return 0, nil, fmt.Errorf("nemotronh metal: %s", msg)
	}
	m.seqLen++
	return int(outTok), logits, nil
}

// PrefillTokens processes a prompt sequence in 32-token Metal command buffers,
// skipping norm_f + lm_head on all non-final tokens for faster prefill while
// matching sequential StepToken bit-for-bit.
func (m *ResidentMetalModel) PrefillTokens(tokIDs []int, wantLogits bool) (int, []float32, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.ctx == nil {
		return 0, nil, fmt.Errorf("nemotronh metal: model is closed")
	}
	if len(tokIDs) == 0 {
		return 0, nil, fmt.Errorf("nemotronh metal: empty prefill tokens")
	}
	if m.seqLen+len(tokIDs) > m.maxCtx {
		return 0, nil, fmt.Errorf("nemotronh metal: context full (%d+%d > %d)", m.seqLen, len(tokIDs), m.maxCtx)
	}
	cIDs := make([]C.int32_t, len(tokIDs))
	for i, id := range tokIDs {
		if id < 0 || id >= m.cfg.VocabSize {
			return 0, nil, fmt.Errorf("nemotronh metal: token %d out of [0,%d)", id, m.cfg.VocabSize)
		}
		cIDs[i] = C.int32_t(id)
	}

	var logits []float32
	var lPtr *C.float
	wl := C.int32_t(0)
	if wantLogits {
		logits = make([]float32, m.cfg.VocabSize)
		lPtr = (*C.float)(unsafe.Pointer(&logits[0]))
		wl = 1
	}

	const chunkSize = 32
	var outTok C.int32_t
	startPos := m.seqLen
	for off := 0; off < len(cIDs); off += chunkSize {
		end := off + chunkSize
		if end > len(cIDs) {
			end = len(cIDs)
		}
		runHead := C.int32_t(0)
		chunkWL := C.int32_t(0)
		if end == len(cIDs) {
			runHead = 1
			chunkWL = wl
		}
		var cErr *C.char
		var rc C.int
		if end-off >= 4 {
			rc = C.nhx_prefill_batch32(m.ctx, &cIDs[off], C.int32_t(end-off), C.int32_t(startPos+off), runHead, chunkWL, &outTok, lPtr, &cErr)
		} else {
			rc = C.nhx_prefill_chunk(m.ctx, &cIDs[off], C.int32_t(end-off), C.int32_t(startPos+off), runHead, chunkWL, &outTok, lPtr, &cErr)
		}
		if rc != 0 {
			msg := "prefill failed"
			if cErr != nil {
				msg = C.GoString(cErr)
				C.free(unsafe.Pointer(cErr))
			}
			m.seqLen = startPos + off
			return 0, nil, fmt.Errorf("nemotronh metal: %s", msg)
		}
	}
	m.seqLen += len(tokIDs)
	return int(outTok), logits, nil
}
