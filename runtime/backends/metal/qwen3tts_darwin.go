//go:build darwin && cgo

package metal

/*
#cgo LDFLAGS: -framework Foundation -framework Metal
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int T, inDim, outDim, hasBias, groupSize;
} Q3TLinearParams;

typedef struct {
    int T, C;
    float eps;
    int hasWeight, hasBias;
} Q3TNormParams;

typedef struct {
    int T, numHeads, headDim, startPos;
    float invThetaLog;
} Q3TRoPEParams;

typedef struct {
    int startPos, T, kvDim;
} Q3TKVAppendParams;

typedef struct {
    int startPos, T, numQHeads, numKVHeads, headDim;
    float scale;
    int window;
} Q3TAttnParams;

typedef struct {
    int T, C, hasGamma;
} Q3TScaledResParams;

typedef struct {
    int frames, numQuantizers, qStart, qCount, codebookSize, vqDim;
} Q3TRVQParams;

typedef struct {
    int inCh, outCh, T, hasBias, accum;
} Q3TConvK1Params;

typedef struct {
    int inCh, outCh, T, kernelSize, dilation, hasBias, addResidual, clampOut;
} Q3TConv1dParams;

typedef struct {
    int C, T, kernelSize, hasBias;
} Q3TDWConvParams;

typedef struct {
    int inCh, outCh, inT, kernelSize, stride, hasBias;
} Q3TConvTransParams;

typedef struct {
    int C, T;
} Q3TSnakeParams;

typedef struct {
    int srcRows, srcCols;
} Q3TTransposeParams;

typedef struct {
    int prevIdx, projVocab, projDim, rawVocab, rawDim, doProj, doSum;
} Q3TCPEmbedStepParams;

typedef struct {
    int vocab, outIdx, doSample, topK;
    float invTemp, topP;
    unsigned int seedLo, seedHi;
} Q3TSampleParams;

typedef struct {
    int C;
    float eps;
    int hasWeight;
} Q3TAddNormParams;

typedef struct {
    int startPos, numQHeads, numKVHeads, headDim;
    float eps, invThetaLog;
    int hasQNorm, hasKNorm;
} Q3TQKNormRoPEKVParams;

typedef struct {
    int rows, cols, groupSize;
} Q3TFusedMLPParams;

typedef struct {
    int qDim, kvDim, cols, groupSize, hasBQ, hasBK, hasBV;
} Q3TFusedQKVParams;

typedef struct {
    int B, numQHeads, numKVHeads, headDim, layerIdx, layerStrideFloats;
    float eps, invThetaLog;
    int hasQNorm, hasKNorm;
} Q3TBSQKNormRoPEKVParams;

typedef struct {
    int B, numQHeads, numKVHeads, headDim, layerIdx, layerStrideFloats;
    float scale;
    int window;
} Q3TBSAttnParams;

typedef struct {
    int B, inDim, outDim, hasBias, groupSize;
} Q3TBSLinearParams;

typedef struct {
    void *device;
    void *queue;
    void *library;
    void *dummy;
    void *psoLinearF32;
    void *psoGemvF32;
    void *psoLinearQ8;
    void *psoLinearQ4;
    void *psoRMSNorm;
    void *psoLayerNorm;
    void *psoRoPE;
    void *psoKVAppend;
    void *psoAttn;
    void *psoSwiGLU;
    void *psoAdd;
    void *psoScaledRes;
    void *psoRVQGather;
    void *psoConvK1;
    void *psoConv1d;
    void *psoDWConv1d;
    void *psoConvTrans;
    void *psoSnakeBeta;
    void *psoTranspose;
    void *psoGELU;
    void *psoCPEmbedStep;
    void *psoSample;
    void *psoAddRMSNorm;
    void *psoQKNormRoPEKV;
    void *psoGemvGateUpQ8;
    void *psoGemvGateUpQ4;
    void *psoGemvQKVQ8;
    void *psoGemvQKVQ4;
    void *psoLinearF32MMA;
    void *psoLinearQ8MMA;
    void *psoLinearQ4MMA;
    void *psoConvK1MMA;
    void *psoConv1dMMA;
    void *psoGemvF32B2;
    void *psoGemvQ8B2;
    void *psoGemvQ4B2;
    void *psoGemvQKVQ8B2;
    void *psoGemvQKVQ4B2;
    void *psoGemvGateUpQ8B2;
    void *psoGemvGateUpQ4B2;
    void *psoBSAddRMSNorm;
    void *psoBSQKNormRoPEKV;
    void *psoBSAttnDecode;
    void *psoBSGemmF32[4];
    void *psoBSGemmQ8[4];
    void *psoBSGemmQ4[4];
    void *psoBSGateUpQ8[4];
    void *psoBSGateUpQ4[4];
    int useMMA;
} q3t_metal_ctx;

static char *q3t_ns_err(NSError *err, const char *fallback) {
    return strdup(err ? err.localizedDescription.UTF8String : fallback);
}

static void q3t_rel(void *obj) {
    if (obj) (void)CFBridgingRelease(obj);
}

static void *q3t_load_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char *name, char **err) {
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) {
        *err = q3t_ns_err(nil, name);
        return NULL;
    }
    NSError *e = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&e];
    if (!pso) {
        *err = q3t_ns_err(e, name);
        return NULL;
    }
    return (__bridge_retained void *)pso;
}

static void q3t_ctx_close(q3t_metal_ctx *ctx) {
    if (!ctx) return;
    q3t_rel(ctx->psoLinearF32);
    q3t_rel(ctx->psoGemvF32);
    q3t_rel(ctx->psoLinearQ8);
    q3t_rel(ctx->psoLinearQ4);
    q3t_rel(ctx->psoRMSNorm);
    q3t_rel(ctx->psoLayerNorm);
    q3t_rel(ctx->psoRoPE);
    q3t_rel(ctx->psoKVAppend);
    q3t_rel(ctx->psoAttn);
    q3t_rel(ctx->psoSwiGLU);
    q3t_rel(ctx->psoAdd);
    q3t_rel(ctx->psoScaledRes);
    q3t_rel(ctx->psoRVQGather);
    q3t_rel(ctx->psoConvK1);
    q3t_rel(ctx->psoConv1d);
    q3t_rel(ctx->psoDWConv1d);
    q3t_rel(ctx->psoConvTrans);
    q3t_rel(ctx->psoSnakeBeta);
    q3t_rel(ctx->psoTranspose);
    q3t_rel(ctx->psoGELU);
    q3t_rel(ctx->psoCPEmbedStep);
    q3t_rel(ctx->psoSample);
    q3t_rel(ctx->psoAddRMSNorm);
    q3t_rel(ctx->psoQKNormRoPEKV);
    q3t_rel(ctx->psoGemvGateUpQ8);
    q3t_rel(ctx->psoGemvGateUpQ4);
    q3t_rel(ctx->psoGemvQKVQ8);
    q3t_rel(ctx->psoGemvQKVQ4);
    q3t_rel(ctx->psoLinearF32MMA);
    q3t_rel(ctx->psoLinearQ8MMA);
    q3t_rel(ctx->psoLinearQ4MMA);
    q3t_rel(ctx->psoConvK1MMA);
    q3t_rel(ctx->psoConv1dMMA);
    q3t_rel(ctx->psoGemvF32B2);
    q3t_rel(ctx->psoGemvQ8B2);
    q3t_rel(ctx->psoGemvQ4B2);
    q3t_rel(ctx->psoGemvQKVQ8B2);
    q3t_rel(ctx->psoGemvQKVQ4B2);
    q3t_rel(ctx->psoGemvGateUpQ8B2);
    q3t_rel(ctx->psoGemvGateUpQ4B2);
    q3t_rel(ctx->psoBSAddRMSNorm);
    q3t_rel(ctx->psoBSQKNormRoPEKV);
    q3t_rel(ctx->psoBSAttnDecode);
    for (int i = 0; i < 4; ++i) {
        q3t_rel(ctx->psoBSGemmF32[i]);
        q3t_rel(ctx->psoBSGemmQ8[i]);
        q3t_rel(ctx->psoBSGemmQ4[i]);
        q3t_rel(ctx->psoBSGateUpQ8[i]);
        q3t_rel(ctx->psoBSGateUpQ4[i]);
    }
    q3t_rel(ctx->dummy);
    q3t_rel(ctx->library);
    q3t_rel(ctx->queue);
    q3t_rel(ctx->device);
    free(ctx);
}

static q3t_metal_ctx *q3t_ctx_create(const char *src, char **err) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { *err = q3t_ns_err(nil, "no Metal device"); return NULL; }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) { *err = q3t_ns_err(nil, "no Metal command queue"); return NULL; }
        NSError *e = nil;
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:opts error:&e];
        if (!lib) { *err = q3t_ns_err(e, "compile qwen3tts_metal.metal failed"); return NULL; }
        q3t_metal_ctx *ctx = calloc(1, sizeof(*ctx));
        ctx->device = (__bridge_retained void *)dev;
        ctx->queue = (__bridge_retained void *)queue;
        ctx->library = (__bridge_retained void *)lib;
        float zero = 0.0f;
        id<MTLBuffer> dummy = [dev newBufferWithBytes:&zero length:16 options:MTLResourceStorageModeShared];
        ctx->dummy = (__bridge_retained void *)dummy;

        #define LOAD(field, fnname) ctx->field = q3t_load_pso(dev, lib, fnname, err); if (!ctx->field) { q3t_ctx_close(ctx); return NULL; }
        LOAD(psoLinearF32,   "q3t_m_linear_f32")
        LOAD(psoGemvF32,     "q3t_m_gemv_f32")
        LOAD(psoLinearQ8,    "q3t_m_linear_q8")
        LOAD(psoLinearQ4,    "q3t_m_linear_q4")
        LOAD(psoRMSNorm,     "q3t_m_rmsnorm_f32")
        LOAD(psoLayerNorm,   "q3t_m_layernorm_f32")
        LOAD(psoRoPE,        "q3t_m_rope_f32")
        LOAD(psoKVAppend,    "q3t_m_kv_append_f32")
        LOAD(psoAttn,        "q3t_m_attn_f32")
        LOAD(psoSwiGLU,      "q3t_m_swiglu_f32")
        LOAD(psoAdd,         "q3t_m_add_f32")
        LOAD(psoScaledRes,   "q3t_m_scaled_res_f32")
        LOAD(psoRVQGather,   "q3t_m_rvq_gather_sum_f32")
        LOAD(psoConvK1,      "q3t_m_conv1d_k1_f32")
        LOAD(psoConv1d,      "q3t_m_causal_conv1d_f32")
        LOAD(psoDWConv1d,    "q3t_m_causal_dwconv1d_f32")
        LOAD(psoConvTrans,   "q3t_m_causal_conv_transpose1d_f32")
        LOAD(psoSnakeBeta,   "q3t_m_snake_beta_f32")
        LOAD(psoTranspose,   "q3t_m_transpose_f32")
        LOAD(psoGELU,        "q3t_m_gelu_f32")
        LOAD(psoCPEmbedStep,  "q3t_m_cp_embed_step_f32")
        LOAD(psoSample,       "q3t_m_sample_topk_topp")
        LOAD(psoAddRMSNorm,   "q3t_m_add_rmsnorm_f32")
        LOAD(psoQKNormRoPEKV, "q3t_m_qknorm_rope_kv_f32")
        LOAD(psoGemvGateUpQ8, "q3t_m_gemv_gate_up_swiglu_q8")
        LOAD(psoGemvGateUpQ4, "q3t_m_gemv_gate_up_swiglu_q4")
        LOAD(psoGemvQKVQ8,    "q3t_m_gemv_qkv_q8")
        LOAD(psoGemvQKVQ4,    "q3t_m_gemv_qkv_q4")
        LOAD(psoLinearF32MMA, "q3t_m_linear_f32_mma")
        LOAD(psoLinearQ8MMA,  "q3t_m_linear_q8_mma")
        LOAD(psoLinearQ4MMA,  "q3t_m_linear_q4_mma")
        LOAD(psoConvK1MMA,    "q3t_m_conv1d_k1_mma")
        LOAD(psoConv1dMMA,    "q3t_m_causal_conv1d_mma")
        LOAD(psoGemvF32B2,    "q3t_m_gemv_f32_b2")
        LOAD(psoGemvQ8B2,     "q3t_m_gemv_q8_b2")
        LOAD(psoGemvQ4B2,     "q3t_m_gemv_q4_b2")
        LOAD(psoGemvQKVQ8B2,  "q3t_m_gemv_qkv_q8_b2")
        LOAD(psoGemvQKVQ4B2,  "q3t_m_gemv_qkv_q4_b2")
        LOAD(psoGemvGateUpQ8B2, "q3t_m_gemv_gate_up_swiglu_q8_b2")
        LOAD(psoGemvGateUpQ4B2, "q3t_m_gemv_gate_up_swiglu_q4_b2")
        LOAD(psoBSAddRMSNorm,   "q3t_m_bs_add_rmsnorm_f32")
        LOAD(psoBSQKNormRoPEKV, "q3t_m_bs_qknorm_rope_kv_f32")
        LOAD(psoBSAttnDecode,   "q3t_m_bs_attn_decode_f32")
        LOAD(psoBSGemmF32[0],   "q3t_m_bs_gemm_f32_b2")
        LOAD(psoBSGemmF32[1],   "q3t_m_bs_gemm_f32_b4")
        LOAD(psoBSGemmF32[2],   "q3t_m_bs_gemm_f32_b8")
        LOAD(psoBSGemmF32[3],   "q3t_m_bs_gemm_f32_b16")
        LOAD(psoBSGemmQ8[0],    "q3t_m_bs_gemm_q8_b2")
        LOAD(psoBSGemmQ8[1],    "q3t_m_bs_gemm_q8_b4")
        LOAD(psoBSGemmQ8[2],    "q3t_m_bs_gemm_q8_b8")
        LOAD(psoBSGemmQ8[3],    "q3t_m_bs_gemm_q8_b16")
        LOAD(psoBSGemmQ4[0],    "q3t_m_bs_gemm_q4_b2")
        LOAD(psoBSGemmQ4[1],    "q3t_m_bs_gemm_q4_b4")
        LOAD(psoBSGemmQ4[2],    "q3t_m_bs_gemm_q4_b8")
        LOAD(psoBSGemmQ4[3],    "q3t_m_bs_gemm_q4_b16")
        LOAD(psoBSGateUpQ8[0],  "q3t_m_bs_gate_up_swiglu_q8_b2")
        LOAD(psoBSGateUpQ8[1],  "q3t_m_bs_gate_up_swiglu_q8_b4")
        LOAD(psoBSGateUpQ8[2],  "q3t_m_bs_gate_up_swiglu_q8_b8")
        LOAD(psoBSGateUpQ8[3],  "q3t_m_bs_gate_up_swiglu_q8_b16")
        LOAD(psoBSGateUpQ4[0],  "q3t_m_bs_gate_up_swiglu_q4_b2")
        LOAD(psoBSGateUpQ4[1],  "q3t_m_bs_gate_up_swiglu_q4_b4")
        LOAD(psoBSGateUpQ4[2],  "q3t_m_bs_gate_up_swiglu_q4_b8")
        LOAD(psoBSGateUpQ4[3],  "q3t_m_bs_gate_up_swiglu_q4_b16")
        #undef LOAD
        const char *noMMA = getenv("EOS_Q3T_METAL_NO_MMA");
        ctx->useMMA = (noMMA && strcmp(noMMA, "1") == 0) ? 0 : 1;
        return ctx;
    }
}

static void *q3t_buf_alloc(q3t_metal_ctx *ctx, size_t bytes, const void *data) {
    @autoreleasepool {
        if (bytes == 0) bytes = 16;
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device;
        id<MTLBuffer> buf = data
            ? [dev newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared]
            : [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        return (__bridge_retained void *)buf;
    }
}

static void *q3t_buf_contents(void *buf) {
    return buf ? [(__bridge id<MTLBuffer>)buf contents] : NULL;
}

static void *q3t_cmd_begin(q3t_metal_ctx *ctx) {
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx->queue;
    id<MTLCommandBuffer> cb = [q commandBuffer];
    return (__bridge_retained void *)cb;
}

static void *q3t_enc_begin(void *cbPtr) {
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cbPtr;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    return (__bridge_retained void *)enc;
}

static int q3t_cmd_commit_wait(void *encPtr, void *cbPtr, char **err) {
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = CFBridgingRelease(encPtr);
        id<MTLCommandBuffer> cb = CFBridgingRelease(cbPtr);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            *err = q3t_ns_err(cb.error, "Metal command buffer failed");
            return 1;
        }
        return 0;
    }
}

static inline id<MTLBuffer> q3t_or_dummy(q3t_metal_ctx *ctx, void *p) {
    return (__bridge id<MTLBuffer>)(p ? p : ctx->dummy);
}

static void q3t_enc_barrier(void *encPtr) {
    [(__bridge id<MTLComputeCommandEncoder>)encPtr memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_linear_f32_ex(q3t_metal_ctx *ctx, void *encPtr, void *x, size_t xOff, void *w, void *b, void *out, size_t oOff, int T, int inD, int outD, int hasBias, int bar) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TLinearParams p = {T, inD, outD, hasBias, 0};
    if (T == 1) {
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoGemvF32];
        [enc setBuffer:(__bridge id<MTLBuffer>)x offset:xOff atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)w offset:0 atIndex:1];
        [enc setBuffer:q3t_or_dummy(ctx, b) offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)out offset:oOff atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((outD + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (ctx->useMMA && T >= 8 && (outD & 15) == 0 && (inD & 15) == 0 && outD >= 16 && inD >= 16) {
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoLinearF32MMA];
        [enc setBuffer:(__bridge id<MTLBuffer>)x offset:xOff atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)w offset:0 atIndex:1];
        [enc setBuffer:q3t_or_dummy(ctx, b) offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)out offset:oOff atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        MTLSize tg = MTLSizeMake((outD + 63) / 64, (T + 63) / 64, 1);
        [enc dispatchThreadgroups:tg threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoLinearF32];
        [enc setBuffer:(__bridge id<MTLBuffer>)x offset:xOff atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)w offset:0 atIndex:1];
        [enc setBuffer:q3t_or_dummy(ctx, b) offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)out offset:oOff atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        MTLSize tg = MTLSizeMake((outD + 31) / 32, (T + 31) / 32, 1);
        [enc dispatchThreadgroups:tg threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }
    if (bar) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_linear_f32(q3t_metal_ctx *ctx, void *encPtr, void *x, size_t xOff, void *w, void *b, void *out, size_t oOff, int T, int inD, int outD, int hasBias) {
    q3t_enc_linear_f32_ex(ctx, encPtr, x, xOff, w, b, out, oOff, T, inD, outD, hasBias, 1);
}

static void q3t_enc_linear_q_ex(q3t_metal_ctx *ctx, void *encPtr, int isQ4, void *x, size_t xOff, void *w, void *sc, void *b, void *out, size_t oOff, int T, int inD, int outD, int hasBias, int gs, int bar) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TLinearParams p = {T, inD, outD, hasBias, gs};
    if (ctx->useMMA && T >= 8 && (outD & 15) == 0 && (inD & 15) == 0 && outD >= 16 && inD >= 16) {
        void *pso = isQ4 ? ctx->psoLinearQ4MMA : ctx->psoLinearQ8MMA;
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)x offset:xOff atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)w offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)sc offset:0 atIndex:2];
        [enc setBuffer:q3t_or_dummy(ctx, b) offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)out offset:oOff atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        MTLSize tg = MTLSizeMake((outD + 63) / 64, (T + 63) / 64, 1);
        [enc dispatchThreadgroups:tg threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        void *pso = isQ4 ? ctx->psoLinearQ4 : ctx->psoLinearQ8;
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)x offset:xOff atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)w offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)sc offset:0 atIndex:2];
        [enc setBuffer:q3t_or_dummy(ctx, b) offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)out offset:oOff atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        MTLSize tg = MTLSizeMake((outD + 7) / 8, (T + 3) / 4, 1);
        [enc dispatchThreadgroups:tg threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    if (bar) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_rmsnorm_ex(q3t_metal_ctx *ctx, void *encPtr, void *x, size_t xOff, void *w, void *out, size_t oOff, int T, int C, float eps, int hasW, int bar) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TNormParams p = {T, C, eps, hasW, 0};
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoRMSNorm];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:xOff atIndex:0];
    [enc setBuffer:q3t_or_dummy(ctx, w) offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:oOff atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    int tsz = (C <= 128) ? 64 : ((C <= 512) ? 128 : 256);
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(tsz, 1, 1)];
    if (bar) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_rmsnorm(q3t_metal_ctx *ctx, void *encPtr, void *x, size_t xOff, void *w, void *out, size_t oOff, int T, int C, float eps, int hasW) {
    q3t_enc_rmsnorm_ex(ctx, encPtr, x, xOff, w, out, oOff, T, C, eps, hasW, 1);
}

static void q3t_enc_layernorm(q3t_metal_ctx *ctx, void *encPtr, void *x, void *w, void *b, void *out, int T, int C, float eps) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TNormParams p = {T, C, eps, w != NULL, b != NULL};
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoLayerNorm];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
    [enc setBuffer:q3t_or_dummy(ctx, w) offset:0 atIndex:1];
    [enc setBuffer:q3t_or_dummy(ctx, b) offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_rope_ex(q3t_metal_ctx *ctx, void *encPtr, void *x, int T, int heads, int hd, int startPos, float invThetaLog, int bar) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TRoPEParams p = {T, heads, hd, startPos, invThetaLog};
    int total = T * heads * (hd / 2);
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoRoPE];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
    [enc setBytes:&p length:sizeof(p) atIndex:1];
    [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(total < 256 ? total : 256, 1, 1)];
    if (bar) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_rope(q3t_metal_ctx *ctx, void *encPtr, void *x, int T, int heads, int hd, int startPos, float invThetaLog) {
    q3t_enc_rope_ex(ctx, encPtr, x, T, heads, hd, startPos, invThetaLog, 1);
}

static void q3t_enc_kv_append(q3t_metal_ctx *ctx, void *encPtr, void *kCache, void *vCache, size_t layerOff, void *kIn, void *vIn, int startPos, int T, int kvDim) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TKVAppendParams p = {startPos, T, kvDim};
    int total = T * kvDim;
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoKVAppend];
    [enc setBuffer:(__bridge id<MTLBuffer>)kCache offset:layerOff atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)vCache offset:layerOff atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)kIn offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)vIn offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(total < 256 ? total : 256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_attn(q3t_metal_ctx *ctx, void *encPtr, void *Q, void *K, size_t kOff, void *V, size_t vOff, void *Out, int startPos, int T, int qH, int kvH, int hd, float scale, int win) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TAttnParams p = {startPos, T, qH, kvH, hd, scale, win};
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoAttn];
    [enc setBuffer:(__bridge id<MTLBuffer>)Q offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)K offset:kOff atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)V offset:vOff atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)Out offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(T * qH, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_swiglu(q3t_metal_ctx *ctx, void *encPtr, void *gate, void *up, int n) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoSwiGLU];
    [enc setBuffer:(__bridge id<MTLBuffer>)gate offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)up offset:0 atIndex:1];
    [enc setBytes:&n length:sizeof(n) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(n < 256 ? n : 256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_add(q3t_metal_ctx *ctx, void *encPtr, void *dst, void *src, int n) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoAdd];
    [enc setBuffer:(__bridge id<MTLBuffer>)dst offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)src offset:0 atIndex:1];
    [enc setBytes:&n length:sizeof(n) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(n < 256 ? n : 256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_scaled_res(q3t_metal_ctx *ctx, void *encPtr, void *res, void *x, void *gamma, int T, int C) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TScaledResParams p = {T, C, gamma != NULL};
    int total = T * C;
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoScaledRes];
    [enc setBuffer:(__bridge id<MTLBuffer>)res offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:1];
    [enc setBuffer:q3t_or_dummy(ctx, gamma) offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(total < 256 ? total : 256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_rvq_gather(q3t_metal_ctx *ctx, void *encPtr, void *codes, void *cbs, void *out, int frames, int nq, int qStart, int qCount, int cbSize, int vqDim) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TRVQParams p = {frames, nq, qStart, qCount, cbSize, vqDim};
    int total = frames * vqDim;
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoRVQGather];
    [enc setBuffer:(__bridge id<MTLBuffer>)codes offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)cbs offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(total < 256 ? total : 256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_conv_k1(q3t_metal_ctx *ctx, void *encPtr, void *x, void *w, void *b, void *out, int inCh, int outCh, int T, int accum) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TConvK1Params p = {inCh, outCh, T, b != NULL, accum};
    if (ctx->useMMA && T >= 16 && (outCh & 15) == 0 && (inCh & 15) == 0 && outCh >= 16 && inCh >= 16) {
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoConvK1MMA];
        [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)w offset:0 atIndex:1];
        [enc setBuffer:q3t_or_dummy(ctx, b) offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((T + 63) / 64, (outCh + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoConvK1];
        [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)w offset:0 atIndex:1];
        [enc setBuffer:q3t_or_dummy(ctx, b) offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((T + 31) / 32, (outCh + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_conv1d(q3t_metal_ctx *ctx, void *encPtr, void *x, void *w, void *b, void *out, int inCh, int outCh, int T, int k, int dil, int addRes, int clampOut) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TConv1dParams p = {inCh, outCh, T, k, dil, b != NULL, addRes, clampOut};
    if (ctx->useMMA && T >= 16 && outCh >= 32 && inCh >= 32 && (outCh & 15) == 0 && (inCh & 15) == 0) {
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoConv1dMMA];
        [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)w offset:0 atIndex:1];
        [enc setBuffer:q3t_or_dummy(ctx, b) offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((T + 63) / 64, (outCh + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoConv1d];
        [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)w offset:0 atIndex:1];
        [enc setBuffer:q3t_or_dummy(ctx, b) offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((T + 31) / 32, (outCh + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_dwconv1d(q3t_metal_ctx *ctx, void *encPtr, void *x, void *w, void *b, void *out, int C, int T, int k) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TDWConvParams p = {C, T, k, b != NULL};
    int total = C * T;
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoDWConv1d];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)w offset:0 atIndex:1];
    [enc setBuffer:q3t_or_dummy(ctx, b) offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(total < 256 ? total : 256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_conv_trans(q3t_metal_ctx *ctx, void *encPtr, void *x, void *w, void *b, void *out, int inCh, int outCh, int inT, int k, int stride) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TConvTransParams p = {inCh, outCh, inT, k, stride, b != NULL};
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoConvTrans];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)w offset:0 atIndex:1];
    [enc setBuffer:q3t_or_dummy(ctx, b) offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((inT + 31) / 32, (outCh + 31) / 32, stride) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_snake(q3t_metal_ctx *ctx, void *encPtr, void *x, void *alpha, void *beta, void *out, int C, int T) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TSnakeParams p = {C, T};
    int total = C * T;
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoSnakeBeta];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)alpha offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)beta offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(total < 256 ? total : 256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_transpose(q3t_metal_ctx *ctx, void *encPtr, void *src, void *dst, int rows, int cols) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TTransposeParams p = {rows, cols};
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoTranspose];
    [enc setBuffer:(__bridge id<MTLBuffer>)src offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)dst offset:0 atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((cols + 31) / 32, (rows + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_gelu(q3t_metal_ctx *ctx, void *encPtr, void *x, int n) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoGELU];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
    [enc setBytes:&n length:sizeof(n) atIndex:1];
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(n < 256 ? n : 256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_cp_embed_step(
    q3t_metal_ctx *ctx, void *encPtr,
    void *outCodes, int prevIdx,
    void *projTable, void *dstProj, int projVocab, int projDim, int doProj,
    void *rawTable, void *dstSum, int rawVocab, int rawDim, int doSum
) {
    int maxN = (doProj ? projDim : 0);
    if (doSum && rawDim > maxN) maxN = rawDim;
    if (maxN <= 0) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TCPEmbedStepParams p = {prevIdx, projVocab, projDim, rawVocab, rawDim, doProj, doSum};
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoCPEmbedStep];
    [enc setBuffer:(__bridge id<MTLBuffer>)outCodes offset:0 atIndex:0];
    [enc setBuffer:q3t_or_dummy(ctx, projTable) offset:0 atIndex:1];
    [enc setBuffer:q3t_or_dummy(ctx, dstProj) offset:0 atIndex:2];
    [enc setBuffer:q3t_or_dummy(ctx, rawTable) offset:0 atIndex:3];
    [enc setBuffer:q3t_or_dummy(ctx, dstSum) offset:0 atIndex:4];
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreads:MTLSizeMake(maxN, 1, 1) threadsPerThreadgroup:MTLSizeMake(maxN < 256 ? maxN : 256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_sample(
    q3t_metal_ctx *ctx, void *encPtr,
    void *logits, void *outCodes, int vocab, int outIdx,
    int doSample, float invTemp, int topK, float topP,
    unsigned int seedLo, unsigned int seedHi
) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TSampleParams p = {vocab, outIdx, doSample, topK, invTemp, topP, seedLo, seedHi};
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoSample];
    [enc setBuffer:(__bridge id<MTLBuffer>)logits offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)outCodes offset:0 atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_add_rmsnorm(q3t_metal_ctx *ctx, void *encPtr, void *x, void *delta, void *w, void *out, int C, float eps, int hasW) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TAddNormParams p = {C, eps, hasW};
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoAddRMSNorm];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)delta offset:0 atIndex:1];
    [enc setBuffer:q3t_or_dummy(ctx, w) offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    int tsz = (C <= 128) ? 64 : ((C <= 512) ? 128 : 256);
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tsz, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_qknorm_rope_kv(
    q3t_metal_ctx *ctx, void *encPtr,
    void *Q, void *K, void *V, void *kCache, void *vCache, size_t layerOff,
    void *qNorm, void *kNorm, int startPos, int numQHeads, int numKVHeads, int headDim,
    float eps, float invThetaLog
) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TQKNormRoPEKVParams p = {startPos, numQHeads, numKVHeads, headDim, eps, invThetaLog, qNorm != NULL, kNorm != NULL};
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoQKNormRoPEKV];
    [enc setBuffer:(__bridge id<MTLBuffer>)Q offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)K offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)V offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)kCache offset:layerOff atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)vCache offset:layerOff atIndex:4];
    [enc setBuffer:q3t_or_dummy(ctx, qNorm) offset:0 atIndex:5];
    [enc setBuffer:q3t_or_dummy(ctx, kNorm) offset:0 atIndex:6];
    [enc setBytes:&p length:sizeof(p) atIndex:7];
    int gx = (numQHeads + numKVHeads + 3) / 4;
    [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_gemv_gate_up_swiglu_q(
    q3t_metal_ctx *ctx, void *encPtr, int isQ4,
    void *wGate, void *sGate, void *wUp, void *sUp,
    void *x, void *out, int rows, int cols, int gs
) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TFusedMLPParams p = {rows, cols, gs};
    void *pso = isQ4 ? ctx->psoGemvGateUpQ4 : ctx->psoGemvGateUpQ8;
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso];
    [enc setBuffer:(__bridge id<MTLBuffer>)wGate offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)sGate offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)wUp offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)sUp offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:5];
    [enc setBytes:&p length:sizeof(p) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((rows + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_gemv_qkv_q(
    q3t_metal_ctx *ctx, void *encPtr, int isQ4,
    void *wQ, void *sQ, void *bQ,
    void *wK, void *sK, void *bK,
    void *wV, void *sV, void *bV,
    void *x, void *outQ, void *outK, void *outV,
    int qDim, int kvDim, int cols, int gs
) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TFusedQKVParams p = {qDim, kvDim, cols, gs, bQ != NULL, bK != NULL, bV != NULL};
    void *pso = isQ4 ? ctx->psoGemvQKVQ4 : ctx->psoGemvQKVQ8;
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso];
    [enc setBuffer:(__bridge id<MTLBuffer>)wQ offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)sQ offset:0 atIndex:1];
    [enc setBuffer:q3t_or_dummy(ctx, bQ) offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)wK offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)sK offset:0 atIndex:4];
    [enc setBuffer:q3t_or_dummy(ctx, bK) offset:0 atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)wV offset:0 atIndex:6];
    [enc setBuffer:(__bridge id<MTLBuffer>)sV offset:0 atIndex:7];
    [enc setBuffer:q3t_or_dummy(ctx, bV) offset:0 atIndex:8];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:9];
    [enc setBuffer:(__bridge id<MTLBuffer>)outQ offset:0 atIndex:10];
    [enc setBuffer:(__bridge id<MTLBuffer>)outK offset:0 atIndex:11];
    [enc setBuffer:(__bridge id<MTLBuffer>)outV offset:0 atIndex:12];
    [enc setBytes:&p length:sizeof(p) atIndex:13];
    int gx = (qDim + 2 * kvDim + 7) / 8;
    [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_gemv_f32_b2(q3t_metal_ctx *ctx, void *encPtr, void *x0, void *x1, void *w, void *b, void *out0, void *out1, int inD, int outD, int hasBias) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TLinearParams p = {1, inD, outD, hasBias, 0};
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoGemvF32B2];
    [enc setBuffer:(__bridge id<MTLBuffer>)x0 offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)x1 offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)w offset:0 atIndex:2];
    [enc setBuffer:q3t_or_dummy(ctx, b) offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)out0 offset:0 atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)out1 offset:0 atIndex:5];
    [enc setBytes:&p length:sizeof(p) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((outD + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_gemv_q_b2(q3t_metal_ctx *ctx, void *encPtr, int isQ4, void *x0, void *x1, void *w, void *s, void *b, void *out0, void *out1, int inD, int outD, int gs, int hasBias) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TLinearParams p = {1, inD, outD, hasBias, gs};
    void *pso = isQ4 ? ctx->psoGemvQ4B2 : ctx->psoGemvQ8B2;
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso];
    [enc setBuffer:(__bridge id<MTLBuffer>)x0 offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)x1 offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)w offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)s offset:0 atIndex:3];
    [enc setBuffer:q3t_or_dummy(ctx, b) offset:0 atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)out0 offset:0 atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)out1 offset:0 atIndex:6];
    [enc setBytes:&p length:sizeof(p) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((outD + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_gemv_qkv_q_b2(
    q3t_metal_ctx *ctx, void *encPtr, int isQ4,
    void *wQ, void *sQ, void *bQ,
    void *wK, void *sK, void *bK,
    void *wV, void *sV, void *bV,
    void *x0, void *x1,
    void *outQ0, void *outK0, void *outV0,
    void *outQ1, void *outK1, void *outV1,
    int qDim, int kvDim, int cols, int gs
) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TFusedQKVParams p = {qDim, kvDim, cols, gs, bQ != NULL, bK != NULL, bV != NULL};
    void *pso = isQ4 ? ctx->psoGemvQKVQ4B2 : ctx->psoGemvQKVQ8B2;
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso];
    [enc setBuffer:(__bridge id<MTLBuffer>)wQ offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)sQ offset:0 atIndex:1];
    [enc setBuffer:q3t_or_dummy(ctx, bQ) offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)wK offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)sK offset:0 atIndex:4];
    [enc setBuffer:q3t_or_dummy(ctx, bK) offset:0 atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)wV offset:0 atIndex:6];
    [enc setBuffer:(__bridge id<MTLBuffer>)sV offset:0 atIndex:7];
    [enc setBuffer:q3t_or_dummy(ctx, bV) offset:0 atIndex:8];
    [enc setBuffer:(__bridge id<MTLBuffer>)x0 offset:0 atIndex:9];
    [enc setBuffer:(__bridge id<MTLBuffer>)x1 offset:0 atIndex:10];
    [enc setBuffer:(__bridge id<MTLBuffer>)outQ0 offset:0 atIndex:11];
    [enc setBuffer:(__bridge id<MTLBuffer>)outK0 offset:0 atIndex:12];
    [enc setBuffer:(__bridge id<MTLBuffer>)outV0 offset:0 atIndex:13];
    [enc setBuffer:(__bridge id<MTLBuffer>)outQ1 offset:0 atIndex:14];
    [enc setBuffer:(__bridge id<MTLBuffer>)outK1 offset:0 atIndex:15];
    [enc setBuffer:(__bridge id<MTLBuffer>)outV1 offset:0 atIndex:16];
    [enc setBytes:&p length:sizeof(p) atIndex:17];
    int gx = (qDim + 2 * kvDim + 7) / 8;
    [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_gemv_gate_up_swiglu_q_b2(
    q3t_metal_ctx *ctx, void *encPtr, int isQ4,
    void *wGate, void *sGate, void *wUp, void *sUp,
    void *x0, void *x1, void *out0, void *out1,
    int rows, int cols, int gs
) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TFusedMLPParams p = {rows, cols, gs};
    void *pso = isQ4 ? ctx->psoGemvGateUpQ4B2 : ctx->psoGemvGateUpQ8B2;
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso];
    [enc setBuffer:(__bridge id<MTLBuffer>)wGate offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)sGate offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)wUp offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)sUp offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)x0 offset:0 atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)x1 offset:0 atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)out0 offset:0 atIndex:6];
    [enc setBuffer:(__bridge id<MTLBuffer>)out1 offset:0 atIndex:7];
    [enc setBytes:&p length:sizeof(p) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake((rows + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_add_rmsnorm_ex(q3t_metal_ctx *ctx, void *encPtr, void *x, void *delta, void *w, void *out, int C, float eps, int hasW, int bar) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TAddNormParams p = {C, eps, hasW};
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoAddRMSNorm];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)delta offset:0 atIndex:1];
    [enc setBuffer:q3t_or_dummy(ctx, w) offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    int tsz = (C <= 128) ? 64 : ((C <= 512) ? 128 : 256);
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tsz, 1, 1)];
    if (bar) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_qknorm_rope_kv_ex(
    q3t_metal_ctx *ctx, void *encPtr,
    void *Q, void *K, void *V, void *kCache, void *vCache, size_t layerOff,
    void *qNorm, void *kNorm, int startPos, int numQHeads, int numKVHeads, int headDim,
    float eps, float invThetaLog, int bar
) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TQKNormRoPEKVParams p = {startPos, numQHeads, numKVHeads, headDim, eps, invThetaLog, qNorm != NULL, kNorm != NULL};
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoQKNormRoPEKV];
    [enc setBuffer:(__bridge id<MTLBuffer>)Q offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)K offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)V offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)kCache offset:layerOff atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)vCache offset:layerOff atIndex:4];
    [enc setBuffer:q3t_or_dummy(ctx, qNorm) offset:0 atIndex:5];
    [enc setBuffer:q3t_or_dummy(ctx, kNorm) offset:0 atIndex:6];
    [enc setBytes:&p length:sizeof(p) atIndex:7];
    int gx = (numQHeads + numKVHeads + 3) / 4;
    [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    if (bar) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_attn_ex(q3t_metal_ctx *ctx, void *encPtr, void *Q, void *K, size_t kOff, void *V, size_t vOff, void *Out, int startPos, int T, int qH, int kvH, int hd, float scale, int win, int bar) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TAttnParams p = {startPos, T, qH, kvH, hd, scale, win};
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoAttn];
    [enc setBuffer:(__bridge id<MTLBuffer>)Q offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)K offset:kOff atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)V offset:vOff atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)Out offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(T * qH, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    if (bar) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_swiglu_ex(q3t_metal_ctx *ctx, void *encPtr, void *gate, void *up, int n, int bar) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoSwiGLU];
    [enc setBuffer:(__bridge id<MTLBuffer>)gate offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)up offset:0 atIndex:1];
    [enc setBytes:&n length:sizeof(n) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(n < 256 ? n : 256, 1, 1)];
    if (bar) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static unsigned long long q3t_buf_gpu_addr(void *buf) {
    return buf ? (unsigned long long)[(__bridge id<MTLBuffer>)buf gpuAddress] : 0ULL;
}

static void q3t_enc_use_rw(void *encPtr, void *buf) {
    if (!buf) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    [enc useResource:(__bridge id<MTLBuffer>)buf usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
}

static void q3t_enc_bs_add_rmsnorm(q3t_metal_ctx *ctx, void *encPtr, void *x, void *delta, void *w, void *out, int B, int C, float eps, int hasW) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TAddNormParams p = {C, eps, hasW};
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoBSAddRMSNorm];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)delta offset:0 atIndex:1];
    [enc setBuffer:q3t_or_dummy(ctx, w) offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    int tsz = (C <= 128) ? 64 : ((C <= 512) ? 128 : 256);
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(tsz, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_bs_qknorm_rope_kv(
    q3t_metal_ctx *ctx, void *encPtr,
    void *Q, void *K, void *V, void *kAddrs, void *vAddrs, void *seqLens,
    void *qNorm, void *kNorm,
    int B, int numQHeads, int numKVHeads, int headDim, int layerIdx, int layerStrideFloats,
    float eps, float invThetaLog
) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TBSQKNormRoPEKVParams p = {B, numQHeads, numKVHeads, headDim, layerIdx, layerStrideFloats, eps, invThetaLog, qNorm != NULL, kNorm != NULL};
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoBSQKNormRoPEKV];
    [enc setBuffer:(__bridge id<MTLBuffer>)Q offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)K offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)V offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)kAddrs offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)vAddrs offset:0 atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)seqLens offset:0 atIndex:5];
    [enc setBuffer:q3t_or_dummy(ctx, qNorm) offset:0 atIndex:6];
    [enc setBuffer:q3t_or_dummy(ctx, kNorm) offset:0 atIndex:7];
    [enc setBytes:&p length:sizeof(p) atIndex:8];
    int gx = (numQHeads + numKVHeads + 3) / 4;
    [enc dispatchThreadgroups:MTLSizeMake(gx, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_bs_attn_decode(
    q3t_metal_ctx *ctx, void *encPtr,
    void *Q, void *kAddrs, void *vAddrs, void *seqLens, void *Out,
    int B, int numQHeads, int numKVHeads, int headDim, int layerIdx, int layerStrideFloats,
    float scale, int win
) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TBSAttnParams p = {B, numQHeads, numKVHeads, headDim, layerIdx, layerStrideFloats, scale, win};
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoBSAttnDecode];
    [enc setBuffer:(__bridge id<MTLBuffer>)Q offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)kAddrs offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)vAddrs offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)seqLens offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)Out offset:0 atIndex:4];
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(numQHeads, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static int q3t_bs_bucket_idx(int B) {
    if (B <= 2) return 0;
    if (B <= 4) return 1;
    if (B <= 8) return 2;
    return 3;
}

static void q3t_enc_bs_gemm_f32(q3t_metal_ctx *ctx, void *encPtr, void *x, void *w, void *b, void *out, int B, int inD, int outD, int hasBias, int useMMA) {
    if (useMMA && B >= 8 && (outD & 15) == 0 && (inD & 15) == 0 && outD >= 16 && inD >= 16) {
        q3t_enc_linear_f32_ex(ctx, encPtr, x, 0, w, b, out, 0, B, inD, outD, hasBias, 1);
        return;
    }
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TBSLinearParams p = {B, inD, outD, hasBias, 0};
    int bi = q3t_bs_bucket_idx(B);
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->psoBSGemmF32[bi]];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)w offset:0 atIndex:1];
    [enc setBuffer:q3t_or_dummy(ctx, b) offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((outD + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_bs_gemm_q(q3t_metal_ctx *ctx, void *encPtr, int isQ4, void *x, void *w, void *sc, void *b, void *out, int B, int inD, int outD, int gs, int hasBias, int useMMA) {
    if (useMMA && B >= 8 && (outD & 15) == 0 && (inD & 15) == 0 && outD >= 16 && inD >= 16) {
        q3t_enc_linear_q_ex(ctx, encPtr, isQ4, x, 0, w, sc, b, out, 0, B, inD, outD, hasBias, gs, 1);
        return;
    }
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TBSLinearParams p = {B, inD, outD, hasBias, gs};
    int bi = q3t_bs_bucket_idx(B);
    void *pso = isQ4 ? ctx->psoBSGemmQ4[bi] : ctx->psoBSGemmQ8[bi];
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)w offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)sc offset:0 atIndex:2];
    [enc setBuffer:q3t_or_dummy(ctx, b) offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:4];
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((outD + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q3t_enc_bs_gate_up_q(q3t_metal_ctx *ctx, void *encPtr, int isQ4, void *wG, void *sG, void *wU, void *sU, void *x, void *out, int B, int rows, int cols, int gs) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encPtr;
    Q3TFusedMLPParams p = {rows, cols, gs};
    int bi = q3t_bs_bucket_idx(B);
    void *pso = isQ4 ? ctx->psoBSGateUpQ4[bi] : ctx->psoBSGateUpQ8[bi];
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso];
    [enc setBuffer:(__bridge id<MTLBuffer>)wG offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)sG offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)wU offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)sU offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:5];
    [enc setBytes:&p length:sizeof(p) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((rows + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}
*/
import "C"

import (
	_ "embed"
	"fmt"
	"math"
	"os"
	"strings"
	"sync"
	"time"
	"unsafe"
)

//go:embed qwen3tts_metal.metal
var qwen3TTSMetalSource string

func q3tMetalErr(failure *C.char) error {
	defer C.free(unsafe.Pointer(failure))
	return fmt.Errorf("Metal Qwen3TTS: %s", C.GoString(failure))
}

func q3tNewCtx() (*C.q3t_metal_ctx, error) {
	cSrc := C.CString(qwen3TTSMetalSource)
	defer C.free(unsafe.Pointer(cSrc))
	var failure *C.char
	ctx := C.q3t_ctx_create(cSrc, &failure)
	if ctx == nil {
		return nil, q3tMetalErr(failure)
	}
	return ctx, nil
}

func q3tAllocF32(ctx *C.q3t_metal_ctx, data []float32) unsafe.Pointer {
	if len(data) == 0 {
		return nil
	}
	return C.q3t_buf_alloc(ctx, C.size_t(len(data)*4), unsafe.Pointer(&data[0]))
}

func q3tAllocEmpty(ctx *C.q3t_metal_ctx, bytes int) unsafe.Pointer {
	return C.q3t_buf_alloc(ctx, C.size_t(bytes), nil)
}

func benchQ3TMetalConv(x, w, bias []float32, inCh, outCh, T, k, dil int, isK1 bool, iters int) ([]float32, float64, error) {
	ctx, err := q3tNewCtx()
	if err != nil {
		return nil, 0, err
	}
	defer C.q3t_ctx_close(ctx)
	bx := q3tAllocF32(ctx, x)
	bw := q3tAllocF32(ctx, w)
	bb := q3tAllocF32(ctx, bias)
	bo := q3tAllocEmpty(ctx, outCh*T*4)
	defer func() {
		C.q3t_rel(bx)
		C.q3t_rel(bw)
		C.q3t_rel(bb)
		C.q3t_rel(bo)
	}()
	runOnce := func() error {
		cb := C.q3t_cmd_begin(ctx)
		enc := C.q3t_enc_begin(cb)
		if isK1 {
			C.q3t_enc_conv_k1(ctx, enc, bx, bw, bb, bo, C.int(inCh), C.int(outCh), C.int(T), 0)
		} else {
			C.q3t_enc_conv1d(ctx, enc, bx, bw, bb, bo, C.int(inCh), C.int(outCh), C.int(T), C.int(k), C.int(dil), 0, 0)
		}
		var failure *C.char
		if C.q3t_cmd_commit_wait(enc, cb, &failure) != 0 {
			return q3tMetalErr(failure)
		}
		return nil
	}
	if err := runOnce(); err != nil {
		return nil, 0, err
	}
	t0 := time.Now()
	for i := 0; i < iters; i++ {
		if err := runOnce(); err != nil {
			return nil, 0, err
		}
	}
	ms := float64(time.Since(t0).Microseconds()) / float64(iters) / 1000.0
	out := make([]float32, outCh*T)
	copy(out, unsafe.Slice((*float32)(C.q3t_buf_contents(bo)), len(out)))
	return out, ms, nil
}

type q3tMetalLinear struct {
	format    string // "f32", "q8", "q4"
	groupSize int
	inDim     int
	outDim    int
	weight    unsafe.Pointer
	scales    unsafe.Pointer
	bias      unsafe.Pointer
}

func (l *q3tMetalLinear) release() {
	C.q3t_rel(l.weight)
	C.q3t_rel(l.scales)
	C.q3t_rel(l.bias)
	*l = q3tMetalLinear{}
}

func (l *q3tMetalLinear) encodeEx(ctx *C.q3t_metal_ctx, enc unsafe.Pointer, x unsafe.Pointer, xOff int, out unsafe.Pointer, oOff int, T int, bar int) {
	hasBias := 0
	if l.bias != nil {
		hasBias = 1
	}
	switch l.format {
	case "q8":
		C.q3t_enc_linear_q_ex(ctx, enc, 0, x, C.size_t(xOff), l.weight, l.scales, l.bias, out, C.size_t(oOff),
			C.int(T), C.int(l.inDim), C.int(l.outDim), C.int(hasBias), C.int(l.groupSize), C.int(bar))
	case "q4":
		C.q3t_enc_linear_q_ex(ctx, enc, 1, x, C.size_t(xOff), l.weight, l.scales, l.bias, out, C.size_t(oOff),
			C.int(T), C.int(l.inDim), C.int(l.outDim), C.int(hasBias), C.int(l.groupSize), C.int(bar))
	default:
		C.q3t_enc_linear_f32_ex(ctx, enc, x, C.size_t(xOff), l.weight, l.bias, out, C.size_t(oOff),
			C.int(T), C.int(l.inDim), C.int(l.outDim), C.int(hasBias), C.int(bar))
	}
}

func (l *q3tMetalLinear) encode(ctx *C.q3t_metal_ctx, enc unsafe.Pointer, x unsafe.Pointer, xOff int, out unsafe.Pointer, oOff int, T int) {
	l.encodeEx(ctx, enc, x, xOff, out, oOff, T, 1)
}

func uploadQ3TMetalLinear(ctx *C.q3t_metal_ctx, src Qwen3TTSDecoderLinear, wantOut, wantIn int) (q3tMetalLinear, error) {
	fmtStr := strings.ToLower(strings.TrimSpace(src.Format))
	if fmtStr == "" {
		if len(src.Q8) > 0 {
			fmtStr = "q8"
		} else if len(src.Q4) > 0 {
			fmtStr = "q4"
		} else {
			fmtStr = "f32"
		}
	}
	out := q3tMetalLinear{format: fmtStr, inDim: wantIn, outDim: wantOut, groupSize: src.GroupSize}
	if len(src.Bias) > 0 {
		if len(src.Bias) != wantOut {
			return q3tMetalLinear{}, fmt.Errorf("bias len=%d, want %d", len(src.Bias), wantOut)
		}
		out.bias = q3tAllocF32(ctx, src.Bias)
	}
	switch fmtStr {
	case "f32":
		if len(src.F32) != wantOut*wantIn {
			out.release()
			return q3tMetalLinear{}, fmt.Errorf("f32 weight len=%d, want %d", len(src.F32), wantOut*wantIn)
		}
		out.weight = q3tAllocF32(ctx, src.F32)
	case "q8":
		if len(src.Q8) != wantOut*wantIn || out.groupSize <= 0 {
			out.release()
			return q3tMetalLinear{}, fmt.Errorf("invalid q8 weight")
		}
		out.weight = C.q3t_buf_alloc(ctx, C.size_t(len(src.Q8)), unsafe.Pointer(&src.Q8[0]))
		out.scales = q3tAllocF32(ctx, src.Scales)
	case "q4":
		bytesPerRow := (wantIn + 1) / 2
		if len(src.Q4) != wantOut*bytesPerRow || out.groupSize <= 0 {
			out.release()
			return q3tMetalLinear{}, fmt.Errorf("invalid q4 weight")
		}
		out.weight = C.q3t_buf_alloc(ctx, C.size_t(len(src.Q4)), unsafe.Pointer(&src.Q4[0]))
		out.scales = q3tAllocF32(ctx, src.Scales)
	default:
		out.release()
		return q3tMetalLinear{}, fmt.Errorf("unsupported linear format %q", fmtStr)
	}
	return out, nil
}

type q3tMetalDecLayer struct {
	norm1, qNorm, kNorm, norm2 unsafe.Pointer
	wq, wk, wv, wo             q3tMetalLinear
	wGate, wUp, wDown          q3tMetalLinear
}

// Qwen3TTSDecoderMetal runs the Qwen3-TTS Talker or CodePredictor Transformer
// natively on Apple Silicon GPUs via Metal.
type Qwen3TTSDecoderMetal struct {
	mu     sync.Mutex
	ctx    *C.q3t_metal_ctx
	cfg    Qwen3TTSDecoderConfig
	qDim   int
	kvDim  int
	seqLen int

	layers    []q3tMetalDecLayer
	finalNorm unsafe.Pointer
	lmHead    q3tMetalLinear
	hasLMHead bool

	kCache unsafe.Pointer
	vCache unsafe.Pointer

	// Optional secondary KV cache + B=2 scratch buffers (lazily allocated for CFG).
	activeSlot int
	seqLenAlt  int
	kCacheAlt  unsafe.Pointer
	vCacheAlt  unsafe.Pointer
	bX1        unsafe.Pointer
	bXNorm1    unsafe.Pointer
	bQ1        unsafe.Pointer
	bK1        unsafe.Pointer
	bV1        unsafe.Pointer
	bAttn1     unsafe.Pointer
	bO1        unsafe.Pointer
	bGate1     unsafe.Pointer
	bUp1       unsafe.Pointer
	bDown1     unsafe.Pointer
	bLastNorm1 unsafe.Pointer
	bLogits1   unsafe.Pointer

	// Multi-slot KV caches (slots 2..15 lazily allocated; slots 0/1 map to kCache/kCacheAlt).
	extraK      [16]unsafe.Pointer
	extraV      [16]unsafe.Pointer
	extraSeqLen [16]int
	bsInit      bool
	bsKAddrs    unsafe.Pointer
	bsVAddrs    unsafe.Pointer
	bsSeqLens   unsafe.Pointer
	bsX         unsafe.Pointer
	bsXNorm     unsafe.Pointer
	bsQ         unsafe.Pointer
	bsK         unsafe.Pointer
	bsV         unsafe.Pointer
	bsAttn      unsafe.Pointer
	bsO         unsafe.Pointer
	bsGate      unsafe.Pointer
	bsUp        unsafe.Pointer
	bsDown      unsafe.Pointer
	bsLastNorm  unsafe.Pointer
	bsLogits    unsafe.Pointer

	scratchCap int
	bX         unsafe.Pointer
	bXNorm     unsafe.Pointer
	bQ         unsafe.Pointer
	bK         unsafe.Pointer
	bV         unsafe.Pointer
	bAttn      unsafe.Pointer
	bO         unsafe.Pointer
	bGate      unsafe.Pointer
	bUp        unsafe.Pointer
	bDown      unsafe.Pointer
	bLastNorm  unsafe.Pointer
	bLogits    unsafe.Pointer
}

func NewQwen3TTSDecoderMetal(cfg Qwen3TTSDecoderConfig, w Qwen3TTSDecoderWeights) (*Qwen3TTSDecoderMetal, error) {
	cfg = cfg.withDefaults()
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	if len(w.Layers) != cfg.NumHiddenLayers {
		return nil, fmt.Errorf("qwen3tts metal decoder: layers len=%d, want %d", len(w.Layers), cfg.NumHiddenLayers)
	}
	ctx, err := q3tNewCtx()
	if err != nil {
		return nil, err
	}
	d := &Qwen3TTSDecoderMetal{
		ctx:    ctx,
		cfg:    cfg,
		qDim:   cfg.NumAttentionHeads * cfg.HeadDim,
		kvDim:  cfg.NumKeyValueHeads * cfg.HeadDim,
		layers: make([]q3tMetalDecLayer, cfg.NumHiddenLayers),
	}
	cleanup := func(err error) (*Qwen3TTSDecoderMetal, error) {
		_ = d.Close()
		return nil, err
	}
	d.finalNorm = q3tAllocF32(ctx, w.FinalNorm)
	if !w.LMHead.isEmpty() {
		vocab := cfg.VocabSize
		if vocab <= 0 {
			vocab = w.LMHead.Rows
			d.cfg.VocabSize = vocab
		}
		if d.lmHead, err = uploadQ3TMetalLinear(ctx, w.LMHead, vocab, cfg.HiddenSize); err != nil {
			return cleanup(err)
		}
		d.hasLMHead = true
		d.bLogits = q3tAllocEmpty(ctx, vocab*4)
	}
	for i, lw := range w.Layers {
		dl := &d.layers[i]
		dl.norm1 = q3tAllocF32(ctx, lw.InputLayernorm)
		dl.qNorm = q3tAllocF32(ctx, lw.QNorm)
		dl.kNorm = q3tAllocF32(ctx, lw.KNorm)
		dl.norm2 = q3tAllocF32(ctx, lw.PostAttentionLayernorm)
		if dl.wq, err = uploadQ3TMetalLinear(ctx, lw.QProj, d.qDim, cfg.HiddenSize); err != nil {
			return cleanup(err)
		}
		if dl.wk, err = uploadQ3TMetalLinear(ctx, lw.KProj, d.kvDim, cfg.HiddenSize); err != nil {
			return cleanup(err)
		}
		if dl.wv, err = uploadQ3TMetalLinear(ctx, lw.VProj, d.kvDim, cfg.HiddenSize); err != nil {
			return cleanup(err)
		}
		if dl.wo, err = uploadQ3TMetalLinear(ctx, lw.OProj, cfg.HiddenSize, d.qDim); err != nil {
			return cleanup(err)
		}
		if dl.wGate, err = uploadQ3TMetalLinear(ctx, lw.GateProj, cfg.IntermediateSize, cfg.HiddenSize); err != nil {
			return cleanup(err)
		}
		if dl.wUp, err = uploadQ3TMetalLinear(ctx, lw.UpProj, cfg.IntermediateSize, cfg.HiddenSize); err != nil {
			return cleanup(err)
		}
		if dl.wDown, err = uploadQ3TMetalLinear(ctx, lw.DownProj, cfg.HiddenSize, cfg.IntermediateSize); err != nil {
			return cleanup(err)
		}
	}
	kvBytes := cfg.NumHiddenLayers * cfg.MaxPositionEmbeddings * d.kvDim * 4
	d.kCache = q3tAllocEmpty(ctx, kvBytes)
	d.vCache = q3tAllocEmpty(ctx, kvBytes)
	d.bLastNorm = q3tAllocEmpty(ctx, cfg.HiddenSize*4)
	d.ensureScratch(64)
	return d, nil
}

func (d *Qwen3TTSDecoderMetal) freeScratch() {
	for _, p := range []unsafe.Pointer{d.bX, d.bXNorm, d.bQ, d.bK, d.bV, d.bAttn, d.bO, d.bGate, d.bUp, d.bDown} {
		C.q3t_rel(p)
	}
	d.bX, d.bXNorm, d.bQ, d.bK, d.bV, d.bAttn, d.bO, d.bGate, d.bUp, d.bDown = nil, nil, nil, nil, nil, nil, nil, nil, nil, nil
	d.scratchCap = 0
}

func (d *Qwen3TTSDecoderMetal) ensureScratch(T int) {
	if T <= d.scratchCap {
		return
	}
	d.freeScratch()
	capT := T
	if capT < 64 {
		capT = 64
	}
	d.bX = q3tAllocEmpty(d.ctx, capT*d.cfg.HiddenSize*4)
	d.bXNorm = q3tAllocEmpty(d.ctx, capT*d.cfg.HiddenSize*4)
	d.bQ = q3tAllocEmpty(d.ctx, capT*d.qDim*4)
	d.bK = q3tAllocEmpty(d.ctx, capT*d.kvDim*4)
	d.bV = q3tAllocEmpty(d.ctx, capT*d.kvDim*4)
	d.bAttn = q3tAllocEmpty(d.ctx, capT*d.qDim*4)
	d.bO = q3tAllocEmpty(d.ctx, capT*d.cfg.HiddenSize*4)
	d.bGate = q3tAllocEmpty(d.ctx, capT*d.cfg.IntermediateSize*4)
	d.bUp = q3tAllocEmpty(d.ctx, capT*d.cfg.IntermediateSize*4)
	d.bDown = q3tAllocEmpty(d.ctx, capT*d.cfg.HiddenSize*4)
	d.scratchCap = capT
}

func (d *Qwen3TTSDecoderMetal) ForwardEmbeddings(embeds []float32, computeLogits bool) (logits, lastHidden []float32, err error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.ctx == nil {
		return nil, nil, fmt.Errorf("Qwen3TTSDecoderMetal is closed")
	}
	hidden := d.cfg.HiddenSize
	if len(embeds) == 0 || len(embeds)%hidden != 0 {
		return nil, nil, fmt.Errorf("ForwardEmbeddings len=%d not divisible by HiddenSize=%d", len(embeds), hidden)
	}
	if computeLogits && !d.hasLMHead {
		return nil, nil, fmt.Errorf("Qwen3TTSDecoderMetal has no LMHead weights")
	}
	T := len(embeds) / hidden
	if d.seqLen+T > d.cfg.MaxPositionEmbeddings {
		return nil, nil, fmt.Errorf("KV cache overflow: seqLen=%d + T=%d > max=%d", d.seqLen, T, d.cfg.MaxPositionEmbeddings)
	}
	d.ensureScratch(T)
	copy(unsafe.Slice((*float32)(C.q3t_buf_contents(d.bX)), len(embeds)), embeds)

	cb := C.q3t_cmd_begin(d.ctx)
	enc := C.q3t_enc_begin(cb)
	invThetaLog := C.float(math.Log(d.cfg.RopeTheta))
	attnScale := C.float(1.0 / math.Sqrt(float64(d.cfg.HeadDim)))
	layerBytes := d.cfg.MaxPositionEmbeddings * d.kvDim * 4
	startPos := d.seqLen

	fusedPrevAddNorm := false
	canFuseQK := T == 1 && (d.cfg.HeadDim&1) == 0 && d.cfg.HeadDim <= 256
	for l := range d.layers {
		dl := &d.layers[l]
		hasN1 := 0
		if dl.norm1 != nil {
			hasN1 = 1
		}
		if !fusedPrevAddNorm {
			C.q3t_enc_rmsnorm(d.ctx, enc, d.bX, 0, dl.norm1, d.bXNorm, 0, C.int(T), C.int(hidden), C.float(d.cfg.RMSNormEps), C.int(hasN1))
		}
		fusedQKV := false
		if T == 1 && (d.qDim&1) == 0 && (d.kvDim&1) == 0 &&
			(dl.wq.format == "q8" || dl.wq.format == "q4") &&
			dl.wq.format == dl.wk.format && dl.wq.format == dl.wv.format &&
			dl.wq.groupSize == dl.wk.groupSize && dl.wq.groupSize == dl.wv.groupSize {
			isQ4 := C.int(0)
			if dl.wq.format == "q4" {
				isQ4 = 1
			}
			C.q3t_enc_gemv_qkv_q(d.ctx, enc, isQ4,
				dl.wq.weight, dl.wq.scales, dl.wq.bias,
				dl.wk.weight, dl.wk.scales, dl.wk.bias,
				dl.wv.weight, dl.wv.scales, dl.wv.bias,
				d.bXNorm, d.bQ, d.bK, d.bV,
				C.int(d.qDim), C.int(d.kvDim), C.int(hidden), C.int(dl.wq.groupSize))
			fusedQKV = true
		}
		if !fusedQKV {
			dl.wq.encodeEx(d.ctx, enc, d.bXNorm, 0, d.bQ, 0, T, 0)
			dl.wk.encodeEx(d.ctx, enc, d.bXNorm, 0, d.bK, 0, T, 0)
			dl.wv.encodeEx(d.ctx, enc, d.bXNorm, 0, d.bV, 0, T, 1)
		}
		lOff := C.size_t(l * layerBytes)
		if canFuseQK {
			C.q3t_enc_qknorm_rope_kv(d.ctx, enc, d.bQ, d.bK, d.bV, d.kCache, d.vCache, lOff,
				dl.qNorm, dl.kNorm, C.int(startPos), C.int(d.cfg.NumAttentionHeads),
				C.int(d.cfg.NumKeyValueHeads), C.int(d.cfg.HeadDim), C.float(d.cfg.RMSNormEps), invThetaLog)
		} else {
			if dl.qNorm != nil || dl.kNorm != nil {
				if dl.qNorm != nil {
					C.q3t_enc_rmsnorm_ex(d.ctx, enc, d.bQ, 0, dl.qNorm, d.bQ, 0, C.int(T*d.cfg.NumAttentionHeads), C.int(d.cfg.HeadDim), C.float(d.cfg.RMSNormEps), 1, 0)
				}
				if dl.kNorm != nil {
					C.q3t_enc_rmsnorm_ex(d.ctx, enc, d.bK, 0, dl.kNorm, d.bK, 0, C.int(T*d.cfg.NumKeyValueHeads), C.int(d.cfg.HeadDim), C.float(d.cfg.RMSNormEps), 1, 0)
				}
				C.q3t_enc_barrier(enc)
			}
			C.q3t_enc_rope_ex(d.ctx, enc, d.bQ, C.int(T), C.int(d.cfg.NumAttentionHeads), C.int(d.cfg.HeadDim), C.int(startPos), invThetaLog, 0)
			C.q3t_enc_rope_ex(d.ctx, enc, d.bK, C.int(T), C.int(d.cfg.NumKeyValueHeads), C.int(d.cfg.HeadDim), C.int(startPos), invThetaLog, 1)
			C.q3t_enc_kv_append(d.ctx, enc, d.kCache, d.vCache, lOff, d.bK, d.bV, C.int(startPos), C.int(T), C.int(d.kvDim))
		}
		C.q3t_enc_attn(d.ctx, enc, d.bQ, d.kCache, lOff, d.vCache, lOff, d.bAttn, C.int(startPos), C.int(T),
			C.int(d.cfg.NumAttentionHeads), C.int(d.cfg.NumKeyValueHeads), C.int(d.cfg.HeadDim), attnScale, C.int(d.cfg.SlidingWindow))
		dl.wo.encode(d.ctx, enc, d.bAttn, 0, d.bO, 0, T)

		hasN2 := 0
		if dl.norm2 != nil {
			hasN2 = 1
		}
		if T == 1 {
			C.q3t_enc_add_rmsnorm(d.ctx, enc, d.bX, d.bO, dl.norm2, d.bXNorm, C.int(hidden), C.float(d.cfg.RMSNormEps), C.int(hasN2))
		} else {
			C.q3t_enc_add(d.ctx, enc, d.bX, d.bO, C.int(T*hidden))
			C.q3t_enc_rmsnorm(d.ctx, enc, d.bX, 0, dl.norm2, d.bXNorm, 0, C.int(T), C.int(hidden), C.float(d.cfg.RMSNormEps), C.int(hasN2))
		}

		fusedMLP := false
		if T == 1 && dl.wGate.bias == nil && dl.wUp.bias == nil &&
			(dl.wGate.format == "q8" || dl.wGate.format == "q4") &&
			dl.wGate.format == dl.wUp.format && dl.wGate.groupSize == dl.wUp.groupSize {
			isQ4 := C.int(0)
			if dl.wGate.format == "q4" {
				isQ4 = 1
			}
			C.q3t_enc_gemv_gate_up_swiglu_q(d.ctx, enc, isQ4,
				dl.wGate.weight, dl.wGate.scales, dl.wUp.weight, dl.wUp.scales,
				d.bXNorm, d.bGate, C.int(d.cfg.IntermediateSize), C.int(hidden), C.int(dl.wGate.groupSize))
			fusedMLP = true
		}
		if !fusedMLP {
			dl.wGate.encodeEx(d.ctx, enc, d.bXNorm, 0, d.bGate, 0, T, 0)
			dl.wUp.encodeEx(d.ctx, enc, d.bXNorm, 0, d.bUp, 0, T, 1)
			C.q3t_enc_swiglu(d.ctx, enc, d.bGate, d.bUp, C.int(T*d.cfg.IntermediateSize))
		}
		dl.wDown.encode(d.ctx, enc, d.bGate, 0, d.bDown, 0, T)
		if T == 1 {
			if l+1 < len(d.layers) {
				nextW := d.layers[l+1].norm1
				hasNext := C.int(0)
				if nextW != nil {
					hasNext = 1
				}
				C.q3t_enc_add_rmsnorm(d.ctx, enc, d.bX, d.bDown, nextW, d.bXNorm, C.int(hidden), C.float(d.cfg.RMSNormEps), hasNext)
			} else {
				hasFN := C.int(0)
				if d.finalNorm != nil {
					hasFN = 1
				}
				C.q3t_enc_add_rmsnorm(d.ctx, enc, d.bX, d.bDown, d.finalNorm, d.bLastNorm, C.int(hidden), C.float(d.cfg.RMSNormEps), hasFN)
			}
			fusedPrevAddNorm = true
		} else {
			C.q3t_enc_add(d.ctx, enc, d.bX, d.bDown, C.int(T*hidden))
			fusedPrevAddNorm = false
		}
	}

	if !fusedPrevAddNorm {
		hasFN := 0
		if d.finalNorm != nil {
			hasFN = 1
		}
		C.q3t_enc_rmsnorm(d.ctx, enc, d.bX, C.size_t((T-1)*hidden*4), d.finalNorm, d.bLastNorm, 0, 1, C.int(hidden), C.float(d.cfg.RMSNormEps), C.int(hasFN))
	}
	if computeLogits {
		d.lmHead.encode(d.ctx, enc, d.bLastNorm, 0, d.bLogits, 0, 1)
	}
	var failure *C.char
	if C.q3t_cmd_commit_wait(enc, cb, &failure) != 0 {
		return nil, nil, q3tMetalErr(failure)
	}
	d.seqLen += T
	lastHidden = make([]float32, hidden)
	copy(lastHidden, unsafe.Slice((*float32)(C.q3t_buf_contents(d.bLastNorm)), hidden))
	if computeLogits {
		logits = make([]float32, d.cfg.VocabSize)
		copy(logits, unsafe.Slice((*float32)(C.q3t_buf_contents(d.bLogits)), d.cfg.VocabSize))
	}
	return logits, lastHidden, nil
}

func (d *Qwen3TTSDecoderMetal) ensureDualBuffersLocked() {
	if d.kCacheAlt == nil {
		kvBytes := d.cfg.NumHiddenLayers * d.cfg.MaxPositionEmbeddings * d.kvDim * 4
		d.kCacheAlt = q3tAllocEmpty(d.ctx, kvBytes)
		d.vCacheAlt = q3tAllocEmpty(d.ctx, kvBytes)
	}
	if d.bX1 == nil {
		d.bX1 = q3tAllocEmpty(d.ctx, d.cfg.HiddenSize*4)
		d.bXNorm1 = q3tAllocEmpty(d.ctx, d.cfg.HiddenSize*4)
		d.bQ1 = q3tAllocEmpty(d.ctx, d.qDim*4)
		d.bK1 = q3tAllocEmpty(d.ctx, d.kvDim*4)
		d.bV1 = q3tAllocEmpty(d.ctx, d.kvDim*4)
		d.bAttn1 = q3tAllocEmpty(d.ctx, d.qDim*4)
		d.bO1 = q3tAllocEmpty(d.ctx, d.cfg.HiddenSize*4)
		d.bGate1 = q3tAllocEmpty(d.ctx, d.cfg.IntermediateSize*4)
		d.bUp1 = q3tAllocEmpty(d.ctx, d.cfg.IntermediateSize*4)
		d.bDown1 = q3tAllocEmpty(d.ctx, d.cfg.HiddenSize*4)
		d.bLastNorm1 = q3tAllocEmpty(d.ctx, d.cfg.HiddenSize*4)
		if d.hasLMHead {
			d.bLogits1 = q3tAllocEmpty(d.ctx, d.cfg.VocabSize*4)
		}
	}
}

// MaxBatchDecoderSlots is the maximum number of concurrent KV slots supported
// by Qwen3TTSDecoderMetal.ForwardEmbeddingsBatch.
const MaxBatchDecoderSlots = 16

func (d *Qwen3TTSDecoderMetal) MaxBatchSlots() int { return MaxBatchDecoderSlots }

func (d *Qwen3TTSDecoderMetal) slotPtrsLocked(slot int) (kc, vc unsafe.Pointer, seqLen int) {
	if d.activeSlot == slot {
		return d.kCache, d.vCache, d.seqLen
	}
	if slot == 0 || slot == 1 {
		if d.activeSlot == 0 || d.activeSlot == 1 {
			return d.kCacheAlt, d.vCacheAlt, d.seqLenAlt
		}
	}
	return d.extraK[slot], d.extraV[slot], d.extraSeqLen[slot]
}

func (d *Qwen3TTSDecoderMetal) setSlotSeqLenLocked(slot int, val int) {
	if d.activeSlot == slot {
		d.seqLen = val
		return
	}
	if (slot == 0 || slot == 1) && (d.activeSlot == 0 || d.activeSlot == 1) {
		d.seqLenAlt = val
		return
	}
	d.extraSeqLen[slot] = val
}

func (d *Qwen3TTSDecoderMetal) ensureBatchSlotLocked(slot int) error {
	if slot < 0 || slot >= MaxBatchDecoderSlots {
		return fmt.Errorf("invalid metal cache slot %d (want 0..%d)", slot, MaxBatchDecoderSlots-1)
	}
	if slot == 0 {
		return nil
	}
	if slot == 1 {
		d.ensureDualBuffersLocked()
		return nil
	}
	if d.activeSlot == slot {
		return nil
	}
	if d.extraK[slot] == nil {
		kvBytes := d.cfg.NumHiddenLayers * d.cfg.MaxPositionEmbeddings * d.kvDim * 4
		d.extraK[slot] = q3tAllocEmpty(d.ctx, kvBytes)
		d.extraV[slot] = q3tAllocEmpty(d.ctx, kvBytes)
	}
	return nil
}

func (d *Qwen3TTSDecoderMetal) EnsureBatchSlots(n int) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.ctx == nil {
		return fmt.Errorf("Qwen3TTSDecoderMetal is closed")
	}
	if n < 0 || n > MaxBatchDecoderSlots {
		return fmt.Errorf("invalid metal batch slots %d (want 0..%d)", n, MaxBatchDecoderSlots)
	}
	for i := 0; i < n; i++ {
		if err := d.ensureBatchSlotLocked(i); err != nil {
			return err
		}
	}
	return nil
}

func (d *Qwen3TTSDecoderMetal) ensureBatchScratchLocked() {
	if d.bsInit {
		return
	}
	B := MaxBatchDecoderSlots
	d.bsKAddrs = q3tAllocEmpty(d.ctx, B*8)
	d.bsVAddrs = q3tAllocEmpty(d.ctx, B*8)
	d.bsSeqLens = q3tAllocEmpty(d.ctx, B*4)
	d.bsX = q3tAllocEmpty(d.ctx, B*d.cfg.HiddenSize*4)
	d.bsXNorm = q3tAllocEmpty(d.ctx, B*d.cfg.HiddenSize*4)
	d.bsQ = q3tAllocEmpty(d.ctx, B*d.qDim*4)
	d.bsK = q3tAllocEmpty(d.ctx, B*d.kvDim*4)
	d.bsV = q3tAllocEmpty(d.ctx, B*d.kvDim*4)
	d.bsAttn = q3tAllocEmpty(d.ctx, B*d.qDim*4)
	d.bsO = q3tAllocEmpty(d.ctx, B*d.cfg.HiddenSize*4)
	d.bsGate = q3tAllocEmpty(d.ctx, B*d.cfg.IntermediateSize*4)
	d.bsUp = q3tAllocEmpty(d.ctx, B*d.cfg.IntermediateSize*4)
	d.bsDown = q3tAllocEmpty(d.ctx, B*d.cfg.HiddenSize*4)
	d.bsLastNorm = q3tAllocEmpty(d.ctx, B*d.cfg.HiddenSize*4)
	if d.hasLMHead {
		d.bsLogits = q3tAllocEmpty(d.ctx, B*d.cfg.VocabSize*4)
	}
	d.bsInit = true
}

func (d *Qwen3TTSDecoderMetal) SetActiveCache(slot int) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	if slot < 0 || slot >= MaxBatchDecoderSlots {
		return fmt.Errorf("invalid metal cache slot %d (want 0..%d)", slot, MaxBatchDecoderSlots-1)
	}
	if d.ctx == nil {
		return fmt.Errorf("Qwen3TTSDecoderMetal is closed")
	}
	if slot == d.activeSlot {
		return nil
	}
	if err := d.ensureBatchSlotLocked(slot); err != nil {
		return err
	}
	// Preserve fast 0<->1 swap semantics so existing tests and DualCFG stay identical.
	if (d.activeSlot == 0 && slot == 1) || (d.activeSlot == 1 && slot == 0) {
		d.seqLen, d.seqLenAlt = d.seqLenAlt, d.seqLen
		d.kCache, d.kCacheAlt = d.kCacheAlt, d.kCache
		d.vCache, d.vCacheAlt = d.vCacheAlt, d.vCache
		d.activeSlot = slot
		return nil
	}
	// General switch involving slot >= 2: stash current active into extra[oldSlot] (or slot0/1) and load target.
	old := d.activeSlot
	oldK, oldV, oldS := d.kCache, d.vCache, d.seqLen
	if old == 0 || old == 1 {
		d.extraK[old], d.extraV[old], d.extraSeqLen[old] = oldK, oldV, oldS
		d.extraK[1-old], d.extraV[1-old], d.extraSeqLen[1-old] = d.kCacheAlt, d.vCacheAlt, d.seqLenAlt
		d.kCacheAlt, d.vCacheAlt, d.seqLenAlt = nil, nil, 0
	} else {
		d.extraK[old], d.extraV[old], d.extraSeqLen[old] = oldK, oldV, oldS
	}
	if slot == 0 || slot == 1 {
		d.kCache, d.vCache, d.seqLen = d.extraK[slot], d.extraV[slot], d.extraSeqLen[slot]
		d.kCacheAlt, d.vCacheAlt, d.seqLenAlt = d.extraK[1-slot], d.extraV[1-slot], d.extraSeqLen[1-slot]
		d.extraK[0], d.extraV[0], d.extraSeqLen[0] = nil, nil, 0
		d.extraK[1], d.extraV[1], d.extraSeqLen[1] = nil, nil, 0
	} else {
		d.kCache, d.vCache, d.seqLen = d.extraK[slot], d.extraV[slot], d.extraSeqLen[slot]
		d.extraK[slot], d.extraV[slot], d.extraSeqLen[slot] = nil, nil, 0
	}
	d.activeSlot = slot
	return nil
}

func (d *Qwen3TTSDecoderMetal) ResetCache(slot int) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if slot < 0 || slot >= MaxBatchDecoderSlots {
		return
	}
	d.setSlotSeqLenLocked(slot, 0)
}

func q3tMetalBatchBucket(n int) int {
	switch {
	case n <= 2:
		return 2
	case n <= 4:
		return 4
	case n <= 8:
		return 8
	default:
		return 16
	}
}

// ForwardEmbeddingsBatch runs a single 1-command-buffer batched decode step across
// up to MaxBatchDecoderSlots (16) KV cache slots, sharing weight reads across all
// utterances in the bucket.
func (d *Qwen3TTSDecoderMetal) ForwardEmbeddingsBatch(slots []int, embeds []float32, computeLogits bool) (logits, hiddens []float32, err error) {
	n := len(slots)
	if n == 0 {
		return nil, nil, nil
	}
	if n > MaxBatchDecoderSlots {
		return nil, nil, fmt.Errorf("ForwardEmbeddingsBatch: batch size %d exceeds max=%d", n, MaxBatchDecoderSlots)
	}
	if n == 1 {
		if err := d.SetActiveCache(slots[0]); err != nil {
			return nil, nil, err
		}
		return d.ForwardEmbeddings(embeds, computeLogits)
	}
	for i := 0; i < n; i++ {
		if slots[i] < 0 || slots[i] >= MaxBatchDecoderSlots {
			return nil, nil, fmt.Errorf("ForwardEmbeddingsBatch: invalid slot %d", slots[i])
		}
		for j := i + 1; j < n; j++ {
			if slots[i] == slots[j] {
				return nil, nil, fmt.Errorf("ForwardEmbeddingsBatch: duplicate slot %d", slots[i])
			}
		}
	}

	d.mu.Lock()
	defer d.mu.Unlock()
	if d.ctx == nil {
		return nil, nil, fmt.Errorf("Qwen3TTSDecoderMetal is closed")
	}
	hidden := d.cfg.HiddenSize
	if len(embeds) != n*hidden {
		return nil, nil, fmt.Errorf("ForwardEmbeddingsBatch: embeds len=%d, want %d*%d=%d", len(embeds), n, hidden, n*hidden)
	}
	if computeLogits && !d.hasLMHead {
		return nil, nil, fmt.Errorf("Qwen3TTSDecoderMetal has no LMHead weights")
	}
	if d.cfg.HeadDim > 256 {
		return nil, nil, fmt.Errorf("ForwardEmbeddingsBatch: headDim=%d > 256 unsupported", d.cfg.HeadDim)
	}
	for _, sl := range slots {
		if err := d.ensureBatchSlotLocked(sl); err != nil {
			return nil, nil, err
		}
	}
	d.ensureBatchScratchLocked()

	bucketB := q3tMetalBatchBucket(n)
	kAddrSlice := unsafe.Slice((*uint64)(C.q3t_buf_contents(d.bsKAddrs)), bucketB)
	vAddrSlice := unsafe.Slice((*uint64)(C.q3t_buf_contents(d.bsVAddrs)), bucketB)
	seqSlice := unsafe.Slice((*int32)(C.q3t_buf_contents(d.bsSeqLens)), bucketB)
	xSlice := unsafe.Slice((*float32)(C.q3t_buf_contents(d.bsX)), bucketB*hidden)

	kBufs := make([]unsafe.Pointer, n)
	vBufs := make([]unsafe.Pointer, n)
	for i, sl := range slots {
		kc, vc, pos := d.slotPtrsLocked(sl)
		if kc == nil || vc == nil {
			return nil, nil, fmt.Errorf("ForwardEmbeddingsBatch: slot %d not initialized", sl)
		}
		if pos+1 > d.cfg.MaxPositionEmbeddings {
			return nil, nil, fmt.Errorf("KV cache overflow slot %d: pos=%d max=%d", sl, pos, d.cfg.MaxPositionEmbeddings)
		}
		kBufs[i] = kc
		vBufs[i] = vc
		kAddrSlice[i] = uint64(C.q3t_buf_gpu_addr(kc))
		vAddrSlice[i] = uint64(C.q3t_buf_gpu_addr(vc))
		seqSlice[i] = int32(pos)
	}
	copy(xSlice[:n*hidden], embeds)
	for i := n; i < bucketB; i++ {
		kAddrSlice[i] = 0
		vAddrSlice[i] = 0
		seqSlice[i] = 0
		clear(xSlice[i*hidden : (i+1)*hidden])
	}

	useMMA := C.int(0)
	if os.Getenv("EOS_Q3T_METAL_BATCH_MMA") == "1" {
		useMMA = 1
	}
	encLinear := func(enc unsafe.Pointer, l *q3tMetalLinear, x, out unsafe.Pointer) {
		hasBias := C.int(0)
		if l.bias != nil {
			hasBias = 1
		}
		switch l.format {
		case "q8":
			C.q3t_enc_bs_gemm_q(d.ctx, enc, 0, x, l.weight, l.scales, l.bias, out, C.int(bucketB), C.int(l.inDim), C.int(l.outDim), C.int(l.groupSize), hasBias, useMMA)
		case "q4":
			C.q3t_enc_bs_gemm_q(d.ctx, enc, 1, x, l.weight, l.scales, l.bias, out, C.int(bucketB), C.int(l.inDim), C.int(l.outDim), C.int(l.groupSize), hasBias, useMMA)
		default:
			C.q3t_enc_bs_gemm_f32(d.ctx, enc, x, l.weight, l.bias, out, C.int(bucketB), C.int(l.inDim), C.int(l.outDim), hasBias, useMMA)
		}
	}

	cb := C.q3t_cmd_begin(d.ctx)
	enc := C.q3t_enc_begin(cb)
	// Declare all active KV cache buffers resident for indirect gpuAddress reads/writes.
	for i := 0; i < n; i++ {
		C.q3t_enc_use_rw(enc, kBufs[i])
		C.q3t_enc_use_rw(enc, vBufs[i])
	}
	invThetaLog := C.float(math.Log(d.cfg.RopeTheta))
	attnScale := C.float(1.0 / math.Sqrt(float64(d.cfg.HeadDim)))
	layerStrideFloats := C.int(d.cfg.MaxPositionEmbeddings * d.kvDim)

	fusedPrev := false
	for l := range d.layers {
		dl := &d.layers[l]
		hasN1 := C.int(0)
		if dl.norm1 != nil {
			hasN1 = 1
		}
		if !fusedPrev {
			C.q3t_enc_rmsnorm(d.ctx, enc, d.bsX, 0, dl.norm1, d.bsXNorm, 0, C.int(bucketB), C.int(hidden), C.float(d.cfg.RMSNormEps), hasN1)
		}
		encLinear(enc, &dl.wq, d.bsXNorm, d.bsQ)
		encLinear(enc, &dl.wk, d.bsXNorm, d.bsK)
		encLinear(enc, &dl.wv, d.bsXNorm, d.bsV)

		C.q3t_enc_bs_qknorm_rope_kv(d.ctx, enc, d.bsQ, d.bsK, d.bsV, d.bsKAddrs, d.bsVAddrs, d.bsSeqLens,
			dl.qNorm, dl.kNorm, C.int(bucketB), C.int(d.cfg.NumAttentionHeads), C.int(d.cfg.NumKeyValueHeads),
			C.int(d.cfg.HeadDim), C.int(l), layerStrideFloats, C.float(d.cfg.RMSNormEps), invThetaLog)

		C.q3t_enc_bs_attn_decode(d.ctx, enc, d.bsQ, d.bsKAddrs, d.bsVAddrs, d.bsSeqLens, d.bsAttn,
			C.int(bucketB), C.int(d.cfg.NumAttentionHeads), C.int(d.cfg.NumKeyValueHeads),
			C.int(d.cfg.HeadDim), C.int(l), layerStrideFloats, attnScale, C.int(d.cfg.SlidingWindow))

		encLinear(enc, &dl.wo, d.bsAttn, d.bsO)

		hasN2 := C.int(0)
		if dl.norm2 != nil {
			hasN2 = 1
		}
		C.q3t_enc_bs_add_rmsnorm(d.ctx, enc, d.bsX, d.bsO, dl.norm2, d.bsXNorm, C.int(bucketB), C.int(hidden), C.float(d.cfg.RMSNormEps), hasN2)

		fusedMLP := false
		if dl.wGate.bias == nil && dl.wUp.bias == nil &&
			(dl.wGate.format == "q8" || dl.wGate.format == "q4") &&
			dl.wGate.format == dl.wUp.format && dl.wGate.groupSize == dl.wUp.groupSize &&
			((dl.wGate.format == "q8" && (hidden&127) == 0 && (dl.wGate.groupSize&3) == 0) ||
				(dl.wGate.format == "q4" && (hidden&255) == 0 && (dl.wGate.groupSize&7) == 0)) &&
			(dl.wGate.groupSize >= hidden || (dl.wGate.groupSize&(dl.wGate.groupSize-1)) == 0) {
			isQ4 := C.int(0)
			if dl.wGate.format == "q4" {
				isQ4 = 1
			}
			C.q3t_enc_bs_gate_up_q(d.ctx, enc, isQ4, dl.wGate.weight, dl.wGate.scales, dl.wUp.weight, dl.wUp.scales,
				d.bsXNorm, d.bsGate, C.int(bucketB), C.int(d.cfg.IntermediateSize), C.int(hidden), C.int(dl.wGate.groupSize))
			fusedMLP = true
		}
		if !fusedMLP {
			encLinear(enc, &dl.wGate, d.bsXNorm, d.bsGate)
			encLinear(enc, &dl.wUp, d.bsXNorm, d.bsUp)
			C.q3t_enc_swiglu(d.ctx, enc, d.bsGate, d.bsUp, C.int(bucketB*d.cfg.IntermediateSize))
		}
		encLinear(enc, &dl.wDown, d.bsGate, d.bsDown)

		if l+1 < len(d.layers) {
			nextW := d.layers[l+1].norm1
			hasNext := C.int(0)
			if nextW != nil {
				hasNext = 1
			}
			C.q3t_enc_bs_add_rmsnorm(d.ctx, enc, d.bsX, d.bsDown, nextW, d.bsXNorm, C.int(bucketB), C.int(hidden), C.float(d.cfg.RMSNormEps), hasNext)
		} else {
			hasFN := C.int(0)
			if d.finalNorm != nil {
				hasFN = 1
			}
			C.q3t_enc_bs_add_rmsnorm(d.ctx, enc, d.bsX, d.bsDown, d.finalNorm, d.bsLastNorm, C.int(bucketB), C.int(hidden), C.float(d.cfg.RMSNormEps), hasFN)
		}
		fusedPrev = true
	}

	if computeLogits {
		encLinear(enc, &d.lmHead, d.bsLastNorm, d.bsLogits)
	}
	var failure *C.char
	if C.q3t_cmd_commit_wait(enc, cb, &failure) != 0 {
		return nil, nil, q3tMetalErr(failure)
	}

	for _, sl := range slots {
		_, _, pos := d.slotPtrsLocked(sl)
		d.setSlotSeqLenLocked(sl, pos+1)
	}
	hiddens = make([]float32, n*hidden)
	copy(hiddens, unsafe.Slice((*float32)(C.q3t_buf_contents(d.bsLastNorm)), n*hidden))
	if computeLogits {
		logits = make([]float32, n*d.cfg.VocabSize)
		copy(logits, unsafe.Slice((*float32)(C.q3t_buf_contents(d.bsLogits)), n*d.cfg.VocabSize))
	}
	return logits, hiddens, nil
}

func (d *Qwen3TTSDecoderMetal) encodeGemvB2(enc unsafe.Pointer, l *q3tMetalLinear, x0, x1, out0, out1 unsafe.Pointer) {
	hasBias := C.int(0)
	if l.bias != nil {
		hasBias = 1
	}
	switch l.format {
	case "q8":
		C.q3t_enc_gemv_q_b2(d.ctx, enc, 0, x0, x1, l.weight, l.scales, l.bias, out0, out1, C.int(l.inDim), C.int(l.outDim), C.int(l.groupSize), hasBias)
	case "q4":
		C.q3t_enc_gemv_q_b2(d.ctx, enc, 1, x0, x1, l.weight, l.scales, l.bias, out0, out1, C.int(l.inDim), C.int(l.outDim), C.int(l.groupSize), hasBias)
	default:
		C.q3t_enc_gemv_f32_b2(d.ctx, enc, x0, x1, l.weight, l.bias, out0, out1, C.int(l.inDim), C.int(l.outDim), hasBias)
	}
}

// ForwardEmbeddingsDual runs a single fused B=2 decode step across both KV cache
// slots (0 and 1) inside a single Metal command buffer, reading every weight matrix once.
func (d *Qwen3TTSDecoderMetal) ForwardEmbeddingsDual(embed0, embed1 []float32, computeLogits bool) (logits0, hidden0, logits1, hidden1 []float32, err error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.ctx == nil {
		return nil, nil, nil, nil, fmt.Errorf("Qwen3TTSDecoderMetal is closed")
	}
	hidden := d.cfg.HiddenSize
	if len(embed0) != hidden || len(embed1) != hidden {
		return nil, nil, nil, nil, fmt.Errorf("ForwardEmbeddingsDual expects len=%d for both branches, got %d and %d", hidden, len(embed0), len(embed1))
	}
	if computeLogits && !d.hasLMHead {
		return nil, nil, nil, nil, fmt.Errorf("Qwen3TTSDecoderMetal has no LMHead weights")
	}
	d.ensureDualBuffersLocked()
	d.ensureScratch(1)

	var (
		kc0, vc0, kc1, vc1 unsafe.Pointer
		pos0, pos1         int
	)
	if d.activeSlot == 0 {
		kc0, vc0, pos0 = d.kCache, d.vCache, d.seqLen
		kc1, vc1, pos1 = d.kCacheAlt, d.vCacheAlt, d.seqLenAlt
	} else {
		kc0, vc0, pos0 = d.kCacheAlt, d.vCacheAlt, d.seqLenAlt
		kc1, vc1, pos1 = d.kCache, d.vCache, d.seqLen
	}
	if pos0+1 > d.cfg.MaxPositionEmbeddings || pos1+1 > d.cfg.MaxPositionEmbeddings {
		return nil, nil, nil, nil, fmt.Errorf("KV cache overflow: pos0=%d pos1=%d max=%d", pos0, pos1, d.cfg.MaxPositionEmbeddings)
	}

	copy(unsafe.Slice((*float32)(C.q3t_buf_contents(d.bX)), hidden), embed0)
	copy(unsafe.Slice((*float32)(C.q3t_buf_contents(d.bX1)), hidden), embed1)

	cb := C.q3t_cmd_begin(d.ctx)
	enc := C.q3t_enc_begin(cb)
	invThetaLog := C.float(math.Log(d.cfg.RopeTheta))
	attnScale := C.float(1.0 / math.Sqrt(float64(d.cfg.HeadDim)))
	layerBytes := d.cfg.MaxPositionEmbeddings * d.kvDim * 4
	canFuseQK := (d.cfg.HeadDim&1) == 0 && d.cfg.HeadDim <= 256

	fusedPrevAddNorm := false
	for l := range d.layers {
		dl := &d.layers[l]
		hasN1 := C.int(0)
		if dl.norm1 != nil {
			hasN1 = 1
		}
		if !fusedPrevAddNorm {
			C.q3t_enc_rmsnorm_ex(d.ctx, enc, d.bX, 0, dl.norm1, d.bXNorm, 0, 1, C.int(hidden), C.float(d.cfg.RMSNormEps), hasN1, 0)
			C.q3t_enc_rmsnorm_ex(d.ctx, enc, d.bX1, 0, dl.norm1, d.bXNorm1, 0, 1, C.int(hidden), C.float(d.cfg.RMSNormEps), hasN1, 1)
		}

		if (d.qDim&1) == 0 && (d.kvDim&1) == 0 &&
			(dl.wq.format == "q8" || dl.wq.format == "q4") &&
			dl.wq.format == dl.wk.format && dl.wq.format == dl.wv.format &&
			dl.wq.groupSize == dl.wk.groupSize && dl.wq.groupSize == dl.wv.groupSize {
			isQ4 := C.int(0)
			if dl.wq.format == "q4" {
				isQ4 = 1
			}
			C.q3t_enc_gemv_qkv_q_b2(d.ctx, enc, isQ4,
				dl.wq.weight, dl.wq.scales, dl.wq.bias,
				dl.wk.weight, dl.wk.scales, dl.wk.bias,
				dl.wv.weight, dl.wv.scales, dl.wv.bias,
				d.bXNorm, d.bXNorm1,
				d.bQ, d.bK, d.bV,
				d.bQ1, d.bK1, d.bV1,
				C.int(d.qDim), C.int(d.kvDim), C.int(hidden), C.int(dl.wq.groupSize))
		} else {
			d.encodeGemvB2(enc, &dl.wq, d.bXNorm, d.bXNorm1, d.bQ, d.bQ1)
			d.encodeGemvB2(enc, &dl.wk, d.bXNorm, d.bXNorm1, d.bK, d.bK1)
			d.encodeGemvB2(enc, &dl.wv, d.bXNorm, d.bXNorm1, d.bV, d.bV1)
		}

		lOff := C.size_t(l * layerBytes)
		if canFuseQK {
			C.q3t_enc_qknorm_rope_kv_ex(d.ctx, enc, d.bQ, d.bK, d.bV, kc0, vc0, lOff,
				dl.qNorm, dl.kNorm, C.int(pos0), C.int(d.cfg.NumAttentionHeads),
				C.int(d.cfg.NumKeyValueHeads), C.int(d.cfg.HeadDim), C.float(d.cfg.RMSNormEps), invThetaLog, 0)
			C.q3t_enc_qknorm_rope_kv_ex(d.ctx, enc, d.bQ1, d.bK1, d.bV1, kc1, vc1, lOff,
				dl.qNorm, dl.kNorm, C.int(pos1), C.int(d.cfg.NumAttentionHeads),
				C.int(d.cfg.NumKeyValueHeads), C.int(d.cfg.HeadDim), C.float(d.cfg.RMSNormEps), invThetaLog, 1)
		} else {
			if dl.qNorm != nil {
				C.q3t_enc_rmsnorm_ex(d.ctx, enc, d.bQ, 0, dl.qNorm, d.bQ, 0, C.int(d.cfg.NumAttentionHeads), C.int(d.cfg.HeadDim), C.float(d.cfg.RMSNormEps), 1, 0)
				C.q3t_enc_rmsnorm_ex(d.ctx, enc, d.bQ1, 0, dl.qNorm, d.bQ1, 0, C.int(d.cfg.NumAttentionHeads), C.int(d.cfg.HeadDim), C.float(d.cfg.RMSNormEps), 1, 0)
			}
			if dl.kNorm != nil {
				C.q3t_enc_rmsnorm_ex(d.ctx, enc, d.bK, 0, dl.kNorm, d.bK, 0, C.int(d.cfg.NumKeyValueHeads), C.int(d.cfg.HeadDim), C.float(d.cfg.RMSNormEps), 1, 0)
				C.q3t_enc_rmsnorm_ex(d.ctx, enc, d.bK1, 0, dl.kNorm, d.bK1, 0, C.int(d.cfg.NumKeyValueHeads), C.int(d.cfg.HeadDim), C.float(d.cfg.RMSNormEps), 1, 0)
			}
			if dl.qNorm != nil || dl.kNorm != nil {
				C.q3t_enc_barrier(enc)
			}
			C.q3t_enc_rope_ex(d.ctx, enc, d.bQ, 1, C.int(d.cfg.NumAttentionHeads), C.int(d.cfg.HeadDim), C.int(pos0), invThetaLog, 0)
			C.q3t_enc_rope_ex(d.ctx, enc, d.bQ1, 1, C.int(d.cfg.NumAttentionHeads), C.int(d.cfg.HeadDim), C.int(pos1), invThetaLog, 0)
			C.q3t_enc_rope_ex(d.ctx, enc, d.bK, 1, C.int(d.cfg.NumKeyValueHeads), C.int(d.cfg.HeadDim), C.int(pos0), invThetaLog, 0)
			C.q3t_enc_rope_ex(d.ctx, enc, d.bK1, 1, C.int(d.cfg.NumKeyValueHeads), C.int(d.cfg.HeadDim), C.int(pos1), invThetaLog, 1)
			C.q3t_enc_kv_append(d.ctx, enc, kc0, vc0, lOff, d.bK, d.bV, C.int(pos0), 1, C.int(d.kvDim))
			C.q3t_enc_kv_append(d.ctx, enc, kc1, vc1, lOff, d.bK1, d.bV1, C.int(pos1), 1, C.int(d.kvDim))
		}

		C.q3t_enc_attn_ex(d.ctx, enc, d.bQ, kc0, lOff, vc0, lOff, d.bAttn, C.int(pos0), 1,
			C.int(d.cfg.NumAttentionHeads), C.int(d.cfg.NumKeyValueHeads), C.int(d.cfg.HeadDim), attnScale, C.int(d.cfg.SlidingWindow), 0)
		C.q3t_enc_attn_ex(d.ctx, enc, d.bQ1, kc1, lOff, vc1, lOff, d.bAttn1, C.int(pos1), 1,
			C.int(d.cfg.NumAttentionHeads), C.int(d.cfg.NumKeyValueHeads), C.int(d.cfg.HeadDim), attnScale, C.int(d.cfg.SlidingWindow), 1)

		d.encodeGemvB2(enc, &dl.wo, d.bAttn, d.bAttn1, d.bO, d.bO1)

		hasN2 := C.int(0)
		if dl.norm2 != nil {
			hasN2 = 1
		}
		C.q3t_enc_add_rmsnorm_ex(d.ctx, enc, d.bX, d.bO, dl.norm2, d.bXNorm, C.int(hidden), C.float(d.cfg.RMSNormEps), hasN2, 0)
		C.q3t_enc_add_rmsnorm_ex(d.ctx, enc, d.bX1, d.bO1, dl.norm2, d.bXNorm1, C.int(hidden), C.float(d.cfg.RMSNormEps), hasN2, 1)

		if dl.wGate.bias == nil && dl.wUp.bias == nil &&
			(dl.wGate.format == "q8" || dl.wGate.format == "q4") &&
			dl.wGate.format == dl.wUp.format && dl.wGate.groupSize == dl.wUp.groupSize {
			isQ4 := C.int(0)
			if dl.wGate.format == "q4" {
				isQ4 = 1
			}
			C.q3t_enc_gemv_gate_up_swiglu_q_b2(d.ctx, enc, isQ4,
				dl.wGate.weight, dl.wGate.scales, dl.wUp.weight, dl.wUp.scales,
				d.bXNorm, d.bXNorm1, d.bGate, d.bGate1,
				C.int(d.cfg.IntermediateSize), C.int(hidden), C.int(dl.wGate.groupSize))
		} else {
			d.encodeGemvB2(enc, &dl.wGate, d.bXNorm, d.bXNorm1, d.bGate, d.bGate1)
			d.encodeGemvB2(enc, &dl.wUp, d.bXNorm, d.bXNorm1, d.bUp, d.bUp1)
			C.q3t_enc_swiglu_ex(d.ctx, enc, d.bGate, d.bUp, C.int(d.cfg.IntermediateSize), 0)
			C.q3t_enc_swiglu_ex(d.ctx, enc, d.bGate1, d.bUp1, C.int(d.cfg.IntermediateSize), 1)
		}
		d.encodeGemvB2(enc, &dl.wDown, d.bGate, d.bGate1, d.bDown, d.bDown1)

		if l+1 < len(d.layers) {
			nextW := d.layers[l+1].norm1
			hasNext := C.int(0)
			if nextW != nil {
				hasNext = 1
			}
			C.q3t_enc_add_rmsnorm_ex(d.ctx, enc, d.bX, d.bDown, nextW, d.bXNorm, C.int(hidden), C.float(d.cfg.RMSNormEps), hasNext, 0)
			C.q3t_enc_add_rmsnorm_ex(d.ctx, enc, d.bX1, d.bDown1, nextW, d.bXNorm1, C.int(hidden), C.float(d.cfg.RMSNormEps), hasNext, 1)
		} else {
			hasFN := C.int(0)
			if d.finalNorm != nil {
				hasFN = 1
			}
			C.q3t_enc_add_rmsnorm_ex(d.ctx, enc, d.bX, d.bDown, d.finalNorm, d.bLastNorm, C.int(hidden), C.float(d.cfg.RMSNormEps), hasFN, 0)
			C.q3t_enc_add_rmsnorm_ex(d.ctx, enc, d.bX1, d.bDown1, d.finalNorm, d.bLastNorm1, C.int(hidden), C.float(d.cfg.RMSNormEps), hasFN, 1)
		}
		fusedPrevAddNorm = true
	}

	if computeLogits {
		d.encodeGemvB2(enc, &d.lmHead, d.bLastNorm, d.bLastNorm1, d.bLogits, d.bLogits1)
	}

	var failure *C.char
	if C.q3t_cmd_commit_wait(enc, cb, &failure) != 0 {
		return nil, nil, nil, nil, q3tMetalErr(failure)
	}
	if d.activeSlot == 0 {
		d.seqLen++
		d.seqLenAlt++
	} else {
		d.seqLenAlt++
		d.seqLen++
	}
	hidden0 = make([]float32, hidden)
	hidden1 = make([]float32, hidden)
	copy(hidden0, unsafe.Slice((*float32)(C.q3t_buf_contents(d.bLastNorm)), hidden))
	copy(hidden1, unsafe.Slice((*float32)(C.q3t_buf_contents(d.bLastNorm1)), hidden))
	if computeLogits {
		logits0 = make([]float32, d.cfg.VocabSize)
		logits1 = make([]float32, d.cfg.VocabSize)
		copy(logits0, unsafe.Slice((*float32)(C.q3t_buf_contents(d.bLogits)), d.cfg.VocabSize))
		copy(logits1, unsafe.Slice((*float32)(C.q3t_buf_contents(d.bLogits1)), d.cfg.VocabSize))
	}
	return logits0, hidden0, logits1, hidden1, nil
}

func (d *Qwen3TTSDecoderMetal) Reset() {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.seqLen = 0
}

func (d *Qwen3TTSDecoderMetal) SeqLen() int {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.seqLen
}

func (d *Qwen3TTSDecoderMetal) Snapshot() (*Qwen3TTSKVSnapshot, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.ctx == nil {
		return nil, fmt.Errorf("Qwen3TTSDecoderMetal is closed")
	}
	snap := &Qwen3TTSKVSnapshot{SeqLen: d.seqLen}
	if d.seqLen == 0 {
		return snap, nil
	}
	active := d.seqLen * d.kvDim
	layerStride := d.cfg.MaxPositionEmbeddings * d.kvDim
	total := d.cfg.NumHiddenLayers * active
	snap.K = make([]float32, total)
	snap.V = make([]float32, total)
	srcK := unsafe.Slice((*float32)(C.q3t_buf_contents(d.kCache)), d.cfg.NumHiddenLayers*layerStride)
	srcV := unsafe.Slice((*float32)(C.q3t_buf_contents(d.vCache)), d.cfg.NumHiddenLayers*layerStride)
	for l := 0; l < d.cfg.NumHiddenLayers; l++ {
		copy(snap.K[l*active:(l+1)*active], srcK[l*layerStride:l*layerStride+active])
		copy(snap.V[l*active:(l+1)*active], srcV[l*layerStride:l*layerStride+active])
	}
	return snap, nil
}

func (d *Qwen3TTSDecoderMetal) Restore(snap *Qwen3TTSKVSnapshot) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.ctx == nil {
		return fmt.Errorf("Qwen3TTSDecoderMetal is closed")
	}
	if snap == nil {
		return fmt.Errorf("nil snapshot")
	}
	if snap.SeqLen < 0 || snap.SeqLen > d.cfg.MaxPositionEmbeddings {
		return fmt.Errorf("invalid snapshot seqLen=%d", snap.SeqLen)
	}
	if snap.SeqLen > 0 {
		active := snap.SeqLen * d.kvDim
		want := d.cfg.NumHiddenLayers * active
		if len(snap.K) != want || len(snap.V) != want {
			return fmt.Errorf("snapshot size mismatch")
		}
		layerStride := d.cfg.MaxPositionEmbeddings * d.kvDim
		dstK := unsafe.Slice((*float32)(C.q3t_buf_contents(d.kCache)), d.cfg.NumHiddenLayers*layerStride)
		dstV := unsafe.Slice((*float32)(C.q3t_buf_contents(d.vCache)), d.cfg.NumHiddenLayers*layerStride)
		for l := 0; l < d.cfg.NumHiddenLayers; l++ {
			copy(dstK[l*layerStride:l*layerStride+active], snap.K[l*active:(l+1)*active])
			copy(dstV[l*layerStride:l*layerStride+active], snap.V[l*active:(l+1)*active])
		}
	}
	d.seqLen = snap.SeqLen
	return nil
}

func (d *Qwen3TTSDecoderMetal) Close() error {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.ctx == nil {
		return nil
	}
	d.freeScratch()
	C.q3t_rel(d.bLastNorm)
	C.q3t_rel(d.bLogits)
	C.q3t_rel(d.kCache)
	C.q3t_rel(d.vCache)
	for i := range d.extraK {
		C.q3t_rel(d.extraK[i])
		C.q3t_rel(d.extraV[i])
		d.extraK[i], d.extraV[i] = nil, nil
	}
	for _, p := range []unsafe.Pointer{
		d.bsKAddrs, d.bsVAddrs, d.bsSeqLens,
		d.bsX, d.bsXNorm, d.bsQ, d.bsK, d.bsV, d.bsAttn, d.bsO,
		d.bsGate, d.bsUp, d.bsDown, d.bsLastNorm, d.bsLogits,
	} {
		C.q3t_rel(p)
	}
	d.bsInit = false
	for _, p := range []unsafe.Pointer{
		d.kCacheAlt, d.vCacheAlt, d.bX1, d.bXNorm1, d.bQ1, d.bK1, d.bV1,
		d.bAttn1, d.bO1, d.bGate1, d.bUp1, d.bDown1, d.bLastNorm1, d.bLogits1,
	} {
		C.q3t_rel(p)
	}
	d.kCacheAlt, d.vCacheAlt = nil, nil
	d.bX1, d.bXNorm1, d.bQ1, d.bK1, d.bV1 = nil, nil, nil, nil, nil
	d.bAttn1, d.bO1, d.bGate1, d.bUp1, d.bDown1 = nil, nil, nil, nil, nil
	d.bLastNorm1, d.bLogits1 = nil, nil
	C.q3t_rel(d.finalNorm)
	d.lmHead.release()
	for i := range d.layers {
		dl := &d.layers[i]
		C.q3t_rel(dl.norm1)
		C.q3t_rel(dl.qNorm)
		C.q3t_rel(dl.kNorm)
		C.q3t_rel(dl.norm2)
		dl.wq.release()
		dl.wk.release()
		dl.wv.release()
		dl.wo.release()
		dl.wGate.release()
		dl.wUp.release()
		dl.wDown.release()
	}
	C.q3t_ctx_close(d.ctx)
	d.ctx = nil
	return nil
}

// ---------- 12Hz Waveform Decoder ----------

type q3tMLin struct {
	w, b    unsafe.Pointer
	in, out int
}

type q3tMConv1d struct {
	w, b                                 unsafe.Pointer
	inCh, outCh, kernelSize, dil, groups int
}

type q3tMConvTrans struct {
	w, b                        unsafe.Pointer
	inCh, outCh, kernelSize, st int
}

type q3tMSnake struct{ alpha, beta unsafe.Pointer }

type q3tMConvNeXt struct {
	dwconv           q3tMConv1d
	normW, normB     unsafe.Pointer
	pwconv1, pwconv2 q3tMLin
	gamma            unsafe.Pointer
}

type q3tMUpsample struct {
	transConv q3tMConvTrans
	convNeXt  q3tMConvNeXt
}

type q3tMPreLayer struct {
	norm1, norm2, attnLS, mlpLS unsafe.Pointer
	q, k, v, o, gate, up, down  q3tMLin
}

type q3tMResUnit struct {
	act1, act2   q3tMSnake
	conv1, conv2 q3tMConv1d
}

type q3tMDecBlock struct {
	act       q3tMSnake
	transConv q3tMConvTrans
	resUnits  [3]q3tMResUnit
}

// Qwen3TTSCodec12HzMetal runs the Qwen3-TTS 12Hz waveform decoder on Apple Silicon via Metal.
type Qwen3TTSCodec12HzMetal struct {
	mu  sync.Mutex
	ctx *C.q3t_metal_ctx
	cfg Qwen3TTSCodec12HzConfig

	bufs []unsafe.Pointer

	firstCB, firstOutProj unsafe.Pointer
	restCB, restOutProj   unsafe.Pointer
	preConv               q3tMConv1d
	preInProj             q3tMLin
	preLayers             []q3tMPreLayer
	preNorm               unsafe.Pointer
	preOutProj            q3tMLin
	upsample              []q3tMUpsample
	decInConv             q3tMConv1d
	decBlocks             []q3tMDecBlock
	decAct                q3tMSnake
	decOutConv            q3tMConv1d

	scratchCap                                   int
	codesBuf                                     unsafe.Pointer
	bA, bB, bC, bD, bE, bF, bG, bH               unsafe.Pointer
}

func NewQwen3TTSCodec12HzMetal(w Qwen3TTSCodec12HzWeights) (*Qwen3TTSCodec12HzMetal, error) {
	cfg := w.Config.withDefaults()
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	ctx, err := q3tNewCtx()
	if err != nil {
		return nil, err
	}
	c := &Qwen3TTSCodec12HzMetal{
		ctx:       ctx,
		cfg:       cfg,
		preLayers: make([]q3tMPreLayer, cfg.NumHiddenLayers),
		upsample:  make([]q3tMUpsample, len(cfg.UpsamplingRatios)),
		decBlocks: make([]q3tMDecBlock, len(cfg.UpsampleRates)),
	}
	track := func(p unsafe.Pointer) unsafe.Pointer {
		if p != nil {
			c.bufs = append(c.bufs, p)
		}
		return p
	}
	upF := func(d []float32) unsafe.Pointer { return track(q3tAllocF32(ctx, d)) }
	upLin := func(s Qwen3TTSLinearWeight, inD, outD int) q3tMLin {
		return q3tMLin{w: upF(s.Weight), b: upF(s.Bias), in: inD, out: outD}
	}
	upConv := func(s Qwen3TTSConv1dWeight, inC, outC, k, dil, g int) q3tMConv1d {
		if s.InCh > 0 { inC = s.InCh }
		if s.OutCh > 0 { outC = s.OutCh }
		if s.KernelSize > 0 { k = s.KernelSize }
		if s.Dilation > 0 { dil = s.Dilation }
		if s.Groups > 0 { g = s.Groups }
		if dil <= 0 { dil = 1 }
		if g <= 0 { g = 1 }
		return q3tMConv1d{w: upF(s.Weight), b: upF(s.Bias), inCh: inC, outCh: outC, kernelSize: k, dil: dil, groups: g}
	}
	upTrans := func(s Qwen3TTSConvTranspose1dWeight, inC, outC, k, st int) q3tMConvTrans {
		if s.InCh > 0 { inC = s.InCh }
		if s.OutCh > 0 { outC = s.OutCh }
		if s.KernelSize > 0 { k = s.KernelSize }
		if s.Stride > 0 { st = s.Stride }
		return q3tMConvTrans{w: upF(s.Weight), b: upF(s.Bias), inCh: inC, outCh: outC, kernelSize: k, st: st}
	}
	upSnake := func(s Qwen3TTSSnakeBetaWeights) q3tMSnake {
		expA := make([]float32, len(s.Alpha))
		for i, v := range s.Alpha {
			expA[i] = float32(math.Exp(float64(v)))
		}
		invExpB := make([]float32, len(s.Beta))
		for i, v := range s.Beta {
			invExpB[i] = float32(1.0 / (math.Exp(float64(v)) + 1e-9))
		}
		return q3tMSnake{alpha: upF(expA), beta: upF(invExpB)}
	}

	vqDim := cfg.CodebookDim / 2
	cbElems := cfg.CodebookSize * vqDim
	restFlat := make([]float32, len(w.RVQRest.Codebooks)*cbElems)
	for i, cb := range w.RVQRest.Codebooks {
		copy(restFlat[i*cbElems:], cb)
	}
	c.firstCB = upF(w.RVQFirst.Codebooks[0])
	c.firstOutProj = upF(w.RVQFirst.OutputProj)
	c.restCB = upF(restFlat)
	c.restOutProj = upF(w.RVQRest.OutputProj)
	c.preConv = upConv(w.PreConv, cfg.CodebookDim, cfg.LatentDim, 3, 1, 1)
	c.preInProj = upLin(w.PreTransformer.InputProj, cfg.LatentDim, cfg.HiddenSize)
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	for i, l := range w.PreTransformer.Layers {
		c.preLayers[i] = q3tMPreLayer{
			norm1: upF(l.InputLayernorm),
			q:     upLin(l.QProj, cfg.HiddenSize, qDim),
			k:     upLin(l.KProj, cfg.HiddenSize, kvDim),
			v:     upLin(l.VProj, cfg.HiddenSize, kvDim),
			o:     upLin(l.OProj, qDim, cfg.HiddenSize),
			attnLS: upF(l.SelfAttnLayerScale),
			norm2: upF(l.PostAttentionLayernorm),
			gate:  upLin(l.GateProj, cfg.HiddenSize, cfg.IntermediateSize),
			up:    upLin(l.UpProj, cfg.HiddenSize, cfg.IntermediateSize),
			down:  upLin(l.DownProj, cfg.IntermediateSize, cfg.HiddenSize),
			mlpLS: upF(l.MLPLayerScale),
		}
	}
	c.preNorm = upF(w.PreTransformer.Norm)
	c.preOutProj = upLin(w.PreTransformer.OutputProj, cfg.HiddenSize, cfg.LatentDim)
	for i, st := range w.Upsample {
		r := cfg.UpsamplingRatios[i]
		c.upsample[i] = q3tMUpsample{
			transConv: upTrans(st.TransConv, cfg.LatentDim, cfg.LatentDim, r, r),
			convNeXt: q3tMConvNeXt{
				dwconv:  upConv(st.ConvNeXt.DWConv, cfg.LatentDim, cfg.LatentDim, 7, 1, cfg.LatentDim),
				normW:   upF(st.ConvNeXt.NormW),
				normB:   upF(st.ConvNeXt.NormB),
				pwconv1: upLin(st.ConvNeXt.PWConv1, cfg.LatentDim, 4*cfg.LatentDim),
				pwconv2: upLin(st.ConvNeXt.PWConv2, 4*cfg.LatentDim, cfg.LatentDim),
				gamma:   upF(st.ConvNeXt.Gamma),
			},
		}
	}
	c.decInConv = upConv(w.DecoderInConv, cfg.LatentDim, cfg.DecoderDim, 7, 1, 1)
	dils := [3]int{1, 3, 9}
	for i, blk := range w.DecoderBlocks {
		inD := cfg.DecoderDim >> i
		outD := cfg.DecoderDim >> (i + 1)
		rate := cfg.UpsampleRates[i]
		var rus [3]q3tMResUnit
		for rIdx, ru := range blk.ResUnits {
			rus[rIdx] = q3tMResUnit{
				act1:  upSnake(ru.Act1),
				conv1: upConv(ru.Conv1, outD, outD, 7, dils[rIdx], 1),
				act2:  upSnake(ru.Act2),
				conv2: upConv(ru.Conv2, outD, outD, 1, 1, 1),
			}
		}
		c.decBlocks[i] = q3tMDecBlock{
			act:       upSnake(blk.Act),
			transConv: upTrans(blk.TransConv, inD, outD, 2*rate, rate),
			resUnits:  rus,
		}
	}
	c.decAct = upSnake(w.DecoderAct)
	c.decOutConv = upConv(w.DecoderOutConv, cfg.DecoderDim>>len(cfg.UpsampleRates), 1, 7, 1, 1)
	return c, nil
}

func (c *Qwen3TTSCodec12HzMetal) freeScratch() {
	for _, p := range []unsafe.Pointer{c.codesBuf, c.bA, c.bB, c.bC, c.bD, c.bE, c.bF, c.bG, c.bH} {
		C.q3t_rel(p)
	}
	c.codesBuf, c.bA, c.bB, c.bC, c.bD, c.bE, c.bF, c.bG, c.bH = nil, nil, nil, nil, nil, nil, nil, nil, nil
	c.scratchCap = 0
}

func (c *Qwen3TTSCodec12HzMetal) ensureScratch(frames int) {
	if frames <= c.scratchCap {
		return
	}
	c.freeScratch()
	cfg := c.cfg
	vqDim := cfg.CodebookDim / 2
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	peak := frames * max(cfg.CodebookDim, max(cfg.LatentDim, max(cfg.DecoderDim, max(cfg.HiddenSize, vqDim))))
	tUp := frames
	for _, r := range cfg.UpsamplingRatios {
		tUp *= r
		if e := tUp * cfg.LatentDim; e > peak {
			peak = e
		}
	}
	if e := tUp * 4 * cfg.LatentDim; e > peak {
		peak = e
	}
	tDec := tUp
	if e := tDec * cfg.DecoderDim; e > peak {
		peak = e
	}
	for i, r := range cfg.UpsampleRates {
		tDec *= r
		if e := tDec * (cfg.DecoderDim >> (i + 1)); e > peak {
			peak = e
		}
	}
	trE := frames * max(cfg.HiddenSize, cfg.LatentDim)
	qE := frames * qDim
	kvE := frames * kvDim
	mlpE := frames * cfg.IntermediateSize

	c.codesBuf = q3tAllocEmpty(c.ctx, frames*cfg.NumQuantizers*4)
	c.bA = q3tAllocEmpty(c.ctx, peak*4)
	c.bB = q3tAllocEmpty(c.ctx, peak*4)
	c.bC = q3tAllocEmpty(c.ctx, peak*4)
	c.bD = q3tAllocEmpty(c.ctx, trE*4)
	c.bE = q3tAllocEmpty(c.ctx, max(qE, mlpE)*4)
	c.bF = q3tAllocEmpty(c.ctx, max(kvE, mlpE)*4)
	c.bG = q3tAllocEmpty(c.ctx, kvE*4)
	c.bH = q3tAllocEmpty(c.ctx, max(qE, trE)*4)
	c.scratchCap = frames
}

func (c *Qwen3TTSCodec12HzMetal) encConv(enc unsafe.Pointer, cv q3tMConv1d, x, out unsafe.Pointer, T, addRes, clampOut int) {
	if cv.groups == cv.inCh && cv.inCh == cv.outCh && cv.dil == 1 {
		C.q3t_enc_dwconv1d(c.ctx, enc, x, cv.w, cv.b, out, C.int(cv.inCh), C.int(T), C.int(cv.kernelSize))
		return
	}
	if cv.kernelSize == 1 && cv.groups == 1 && clampOut == 0 {
		C.q3t_enc_conv_k1(c.ctx, enc, x, cv.w, cv.b, out, C.int(cv.inCh), C.int(cv.outCh), C.int(T), C.int(addRes))
		return
	}
	C.q3t_enc_conv1d(c.ctx, enc, x, cv.w, cv.b, out, C.int(cv.inCh), C.int(cv.outCh), C.int(T), C.int(cv.kernelSize), C.int(cv.dil), C.int(addRes), C.int(clampOut))
}

func (c *Qwen3TTSCodec12HzMetal) encLin(enc unsafe.Pointer, l q3tMLin, x, out unsafe.Pointer, T int) {
	hasB := 0
	if l.b != nil {
		hasB = 1
	}
	C.q3t_enc_linear_f32(c.ctx, enc, x, 0, l.w, l.b, out, 0, C.int(T), C.int(l.in), C.int(l.out), C.int(hasB))
}

func (c *Qwen3TTSCodec12HzMetal) Decode(codes []int32, frames int) ([]float32, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.ctx == nil {
		return nil, fmt.Errorf("Qwen3TTSCodec12HzMetal is closed")
	}
	cfg := c.cfg
	if frames <= 0 || len(codes) != frames*cfg.NumQuantizers {
		return nil, fmt.Errorf("qwen3tts metal codec: invalid codes len=%d for frames=%d numQ=%d", len(codes), frames, cfg.NumQuantizers)
	}
	c.ensureScratch(frames)
	copy(unsafe.Slice((*int32)(C.q3t_buf_contents(c.codesBuf)), len(codes)), codes)

	cb := C.q3t_cmd_begin(c.ctx)
	enc := C.q3t_enc_begin(cb)
	vqDim := cfg.CodebookDim / 2

	// Stage 1: RVQ decode
	C.q3t_enc_rvq_gather(c.ctx, enc, c.codesBuf, c.firstCB, c.bB, C.int(frames), C.int(cfg.NumQuantizers), 0, 1, C.int(cfg.CodebookSize), C.int(vqDim))
	C.q3t_enc_conv_k1(c.ctx, enc, c.bB, c.firstOutProj, nil, c.bA, C.int(vqDim), C.int(cfg.CodebookDim), C.int(frames), 0)
	C.q3t_enc_rvq_gather(c.ctx, enc, c.codesBuf, c.restCB, c.bB, C.int(frames), C.int(cfg.NumQuantizers), 1, C.int(cfg.NumQuantizers-1), C.int(cfg.CodebookSize), C.int(vqDim))
	C.q3t_enc_conv_k1(c.ctx, enc, c.bB, c.restOutProj, nil, c.bA, C.int(vqDim), C.int(cfg.CodebookDim), C.int(frames), 1)

	// Stage 2: pre_conv
	c.encConv(enc, c.preConv, c.bA, c.bB, frames, 0, 0)
	C.q3t_enc_transpose(c.ctx, enc, c.bB, c.bD, C.int(cfg.LatentDim), C.int(frames))

	// Stage 3: PreTransformer
	c.encLin(enc, c.preInProj, c.bD, c.bA, frames)
	invThetaLog := C.float(math.Log(cfg.RopeTheta))
	attnScale := C.float(1.0 / math.Sqrt(float64(cfg.HeadDim)))
	for _, l := range c.preLayers {
		C.q3t_enc_rmsnorm(c.ctx, enc, c.bA, 0, l.norm1, c.bD, 0, C.int(frames), C.int(cfg.HiddenSize), C.float(cfg.RMSNormEps), 1)
		c.encLin(enc, l.q, c.bD, c.bE, frames)
		c.encLin(enc, l.k, c.bD, c.bF, frames)
		c.encLin(enc, l.v, c.bD, c.bG, frames)
		C.q3t_enc_rope(c.ctx, enc, c.bE, C.int(frames), C.int(cfg.NumAttentionHeads), C.int(cfg.HeadDim), 0, invThetaLog)
		C.q3t_enc_rope(c.ctx, enc, c.bF, C.int(frames), C.int(cfg.NumKeyValueHeads), C.int(cfg.HeadDim), 0, invThetaLog)
		C.q3t_enc_attn(c.ctx, enc, c.bE, c.bF, 0, c.bG, 0, c.bH, 0, C.int(frames), C.int(cfg.NumAttentionHeads), C.int(cfg.NumKeyValueHeads), C.int(cfg.HeadDim), attnScale, C.int(cfg.SlidingWindow))
		c.encLin(enc, l.o, c.bH, c.bB, frames)
		C.q3t_enc_scaled_res(c.ctx, enc, c.bA, c.bB, l.attnLS, C.int(frames), C.int(cfg.HiddenSize))

		C.q3t_enc_rmsnorm(c.ctx, enc, c.bA, 0, l.norm2, c.bD, 0, C.int(frames), C.int(cfg.HiddenSize), C.float(cfg.RMSNormEps), 1)
		c.encLin(enc, l.gate, c.bD, c.bE, frames)
		c.encLin(enc, l.up, c.bD, c.bF, frames)
		C.q3t_enc_swiglu(c.ctx, enc, c.bE, c.bF, C.int(frames*cfg.IntermediateSize))
		c.encLin(enc, l.down, c.bE, c.bB, frames)
		C.q3t_enc_scaled_res(c.ctx, enc, c.bA, c.bB, l.mlpLS, C.int(frames), C.int(cfg.HiddenSize))
	}
	C.q3t_enc_rmsnorm(c.ctx, enc, c.bA, 0, c.preNorm, c.bD, 0, C.int(frames), C.int(cfg.HiddenSize), C.float(cfg.RMSNormEps), 1)
	c.encLin(enc, c.preOutProj, c.bD, c.bH, frames)
	C.q3t_enc_transpose(c.ctx, enc, c.bH, c.bA, C.int(frames), C.int(cfg.LatentDim))

	// Stage 4: upsample blocks
	curT := frames
	for i, st := range c.upsample {
		tc := st.transConv
		C.q3t_enc_conv_trans(c.ctx, enc, c.bA, tc.w, tc.b, c.bB, C.int(tc.inCh), C.int(tc.outCh), C.int(curT), C.int(tc.kernelSize), C.int(tc.st))
		curT *= cfg.UpsamplingRatios[i]
		cn := st.convNeXt
		c.encConv(enc, cn.dwconv, c.bB, c.bA, curT, 0, 0)
		C.q3t_enc_transpose(c.ctx, enc, c.bA, c.bC, C.int(cfg.LatentDim), C.int(curT))
		C.q3t_enc_layernorm(c.ctx, enc, c.bC, cn.normW, cn.normB, c.bA, C.int(curT), C.int(cfg.LatentDim), 1e-6)
		c.encLin(enc, cn.pwconv1, c.bA, c.bC, curT)
		C.q3t_enc_gelu(c.ctx, enc, c.bC, C.int(curT*4*cfg.LatentDim))
		c.encLin(enc, cn.pwconv2, c.bC, c.bA, curT)
		C.q3t_enc_transpose(c.ctx, enc, c.bB, c.bC, C.int(cfg.LatentDim), C.int(curT))
		C.q3t_enc_scaled_res(c.ctx, enc, c.bC, c.bA, cn.gamma, C.int(curT), C.int(cfg.LatentDim))
		C.q3t_enc_transpose(c.ctx, enc, c.bC, c.bA, C.int(curT), C.int(cfg.LatentDim))
	}

	// Stage 5: decoder blocks
	c.encConv(enc, c.decInConv, c.bA, c.bB, curT, 0, 0)
	curBuf, tmp1, tmp2 := c.bB, c.bA, c.bC
	for i, blk := range c.decBlocks {
		inD := cfg.DecoderDim >> i
		outD := cfg.DecoderDim >> (i + 1)
		C.q3t_enc_snake(c.ctx, enc, curBuf, blk.act.alpha, blk.act.beta, tmp1, C.int(inD), C.int(curT))
		tc := blk.transConv
		C.q3t_enc_conv_trans(c.ctx, enc, tmp1, tc.w, tc.b, curBuf, C.int(tc.inCh), C.int(tc.outCh), C.int(curT), C.int(tc.kernelSize), C.int(tc.st))
		curT *= cfg.UpsampleRates[i]
		for _, ru := range blk.resUnits {
			C.q3t_enc_snake(c.ctx, enc, curBuf, ru.act1.alpha, ru.act1.beta, tmp1, C.int(outD), C.int(curT))
			c.encConv(enc, ru.conv1, tmp1, tmp2, curT, 0, 0)
			C.q3t_enc_snake(c.ctx, enc, tmp2, ru.act2.alpha, ru.act2.beta, tmp1, C.int(outD), C.int(curT))
			c.encConv(enc, ru.conv2, tmp1, curBuf, curT, 1, 0)
		}
	}
	outCh := cfg.DecoderDim >> len(cfg.UpsampleRates)
	C.q3t_enc_snake(c.ctx, enc, curBuf, c.decAct.alpha, c.decAct.beta, tmp1, C.int(outCh), C.int(curT))
	c.encConv(enc, c.decOutConv, tmp1, curBuf, curT, 0, 1)

	var failure *C.char
	if C.q3t_cmd_commit_wait(enc, cb, &failure) != 0 {
		return nil, q3tMetalErr(failure)
	}
	outLen := frames * cfg.TotalUpsample()
	out := make([]float32, outLen)
	copy(out, unsafe.Slice((*float32)(C.q3t_buf_contents(curBuf)), outLen))
	return out, nil
}

func (c *Qwen3TTSCodec12HzMetal) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.ctx == nil {
		return nil
	}
	c.freeScratch()
	for _, p := range c.bufs {
		C.q3t_rel(p)
	}
	c.bufs = nil
	C.q3t_ctx_close(c.ctx)
	c.ctx = nil
	return nil
}

// ---------- 1-Command-Buffer CodePredictor ----------

func dequantQ3TLinearF32(src Qwen3TTSDecoderLinear, wantOut, wantIn int) ([]float32, []float32, error) {
	fmtStr := strings.ToLower(strings.TrimSpace(src.Format))
	if fmtStr == "" {
		if len(src.Q8) > 0 {
			fmtStr = "q8"
		} else if len(src.Q4) > 0 {
			fmtStr = "q4"
		} else {
			fmtStr = "f32"
		}
	}
	var bias []float32
	if len(src.Bias) > 0 {
		if len(src.Bias) != wantOut {
			return nil, nil, fmt.Errorf("proj bias len=%d, want %d", len(src.Bias), wantOut)
		}
		bias = src.Bias
	}
	out := make([]float32, wantOut*wantIn)
	switch fmtStr {
	case "f32":
		if len(src.F32) != wantOut*wantIn {
			return nil, nil, fmt.Errorf("proj f32 len=%d, want %d", len(src.F32), wantOut*wantIn)
		}
		copy(out, src.F32)
	case "q8":
		if len(src.Q8) != wantOut*wantIn || src.GroupSize <= 0 {
			return nil, nil, fmt.Errorf("invalid proj q8 weight")
		}
		gpr := (wantIn + src.GroupSize - 1) / src.GroupSize
		for r := 0; r < wantOut; r++ {
			for c := 0; c < wantIn; c++ {
				out[r*wantIn+c] = float32(src.Q8[r*wantIn+c]) * src.Scales[r*gpr+c/src.GroupSize]
			}
		}
	case "q4":
		bpr := (wantIn + 1) >> 1
		if len(src.Q4) != wantOut*bpr || src.GroupSize <= 0 {
			return nil, nil, fmt.Errorf("invalid proj q4 weight")
		}
		gpr := (wantIn + src.GroupSize - 1) / src.GroupSize
		for r := 0; r < wantOut; r++ {
			for c := 0; c < wantIn; c++ {
				b := src.Q4[r*bpr+(c>>1)]
				nib := int(b & 0x0F)
				if (c & 1) != 0 {
					nib = int(b >> 4)
				}
				out[r*wantIn+c] = float32(nib-8) * src.Scales[r*gpr+c/src.GroupSize]
			}
		}
	default:
		return nil, nil, fmt.Errorf("unsupported proj format %q", fmtStr)
	}
	return out, bias, nil
}

func projectTableRows(table []float32, rows, inD, outD int, projW, projBias []float32) []float32 {
	out := make([]float32, rows*outD)
	for r := 0; r < rows; r++ {
		src := table[r*inD : (r+1)*inD]
		dst := out[r*outD : (r+1)*outD]
		for o := 0; o < outD; o++ {
			var acc float32
			if len(projBias) > 0 {
				acc = projBias[o]
			}
			wRow := projW[o*inD : (o+1)*inD]
			for i := 0; i < inD; i++ {
				acc += src[i] * wRow[i]
			}
			dst[o] = acc
		}
	}
	return out
}

// Qwen3TTSCodePredictorMetal executes all NumSubCodes autoregressive steps,
// LM heads, GPU Top-K/Top-P/greedy SplitMix64 sampling, and raw sumEmbed accumulation
// inside a single Metal command buffer (zero intermediate CPU syncs).
type Qwen3TTSCodePredictorMetal struct {
	mu          sync.Mutex
	ctx         *C.q3t_metal_ctx
	cfg         Qwen3TTSCodePredictorConfig
	qDim        int
	kvDim       int
	maxSeq      int
	talkerVocab int
	cpVocabs    []int
	sumCPCount  int
	hasProj     bool

	talkerRaw  []float32
	talkerProj []float32
	proj       q3tMetalLinear

	cpRawBufs  []unsafe.Pointer
	cpProjBufs []unsafe.Pointer

	layers    []q3tMetalDecLayer
	finalNorm unsafe.Pointer
	lmHeads   []q3tMetalLinear
	lmVocabs  []int

	kCache      unsafe.Pointer
	vCache      unsafe.Pointer
	bPastHidden unsafe.Pointer
	bX          unsafe.Pointer
	bXNorm      unsafe.Pointer
	bQ          unsafe.Pointer
	bK          unsafe.Pointer
	bV          unsafe.Pointer
	bAttn       unsafe.Pointer
	bO          unsafe.Pointer
	bGate       unsafe.Pointer
	bUp         unsafe.Pointer
	bDown       unsafe.Pointer
	bLastNorm   unsafe.Pointer
	bLogits     unsafe.Pointer
	bOutSub     unsafe.Pointer
	bSumEmbed   unsafe.Pointer
}

func NewQwen3TTSCodePredictorMetal(cfg Qwen3TTSCodePredictorConfig, w Qwen3TTSCodePredictorWeights) (*Qwen3TTSCodePredictorMetal, error) {
	cfg = cfg.withDefaults()
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	if len(w.Layers) != cfg.NumHiddenLayers {
		return nil, fmt.Errorf("qwen3tts metal code_predictor: layers len=%d, want %d", len(w.Layers), cfg.NumHiddenLayers)
	}
	if len(w.LMHeads) < cfg.NumSubCodes {
		return nil, fmt.Errorf("qwen3tts metal code_predictor: lmHeads len=%d < numSubCodes=%d", len(w.LMHeads), cfg.NumSubCodes)
	}
	if len(w.TalkerCodecEmbed) == 0 || len(w.TalkerCodecEmbed)%cfg.TalkerHiddenSize != 0 {
		return nil, fmt.Errorf("qwen3tts metal code_predictor: invalid TalkerCodecEmbed len=%d for TalkerHiddenSize=%d", len(w.TalkerCodecEmbed), cfg.TalkerHiddenSize)
	}
	needCPEmbeds := cfg.NumSubCodes - 1
	if len(w.CPCodecEmbeds) < needCPEmbeds {
		return nil, fmt.Errorf("qwen3tts metal code_predictor: CPCodecEmbeds len=%d < %d", len(w.CPCodecEmbeds), needCPEmbeds)
	}
	hasProj := w.SmallToMTPProj != nil && !w.SmallToMTPProj.isEmpty()
	if !hasProj && cfg.TalkerHiddenSize != cfg.HiddenSize {
		return nil, fmt.Errorf("qwen3tts metal code_predictor: missing SmallToMTPProj for %d -> %d", cfg.TalkerHiddenSize, cfg.HiddenSize)
	}
	talkerVocab := len(w.TalkerCodecEmbed) / cfg.TalkerHiddenSize
	sumCPCount := cfg.NumSubCodes
	if len(w.CPCodecEmbeds) < sumCPCount {
		sumCPCount = len(w.CPCodecEmbeds)
	}
	cpVocabs := make([]int, sumCPCount)
	for g := 0; g < sumCPCount; g++ {
		if len(w.CPCodecEmbeds[g]) == 0 || len(w.CPCodecEmbeds[g])%cfg.TalkerHiddenSize != 0 {
			return nil, fmt.Errorf("qwen3tts metal code_predictor: invalid CPCodecEmbeds[%d] len=%d", g, len(w.CPCodecEmbeds[g]))
		}
		cpVocabs[g] = len(w.CPCodecEmbeds[g]) / cfg.TalkerHiddenSize
	}

	ctx, err := q3tNewCtx()
	if err != nil {
		return nil, err
	}
	cp := &Qwen3TTSCodePredictorMetal{
		ctx:         ctx,
		cfg:         cfg,
		qDim:        cfg.NumAttentionHeads * cfg.HeadDim,
		kvDim:       cfg.NumKeyValueHeads * cfg.HeadDim,
		maxSeq:      cfg.NumSubCodes + 2,
		talkerVocab: talkerVocab,
		cpVocabs:    cpVocabs,
		sumCPCount:  sumCPCount,
		hasProj:     hasProj,
		talkerRaw:   append([]float32(nil), w.TalkerCodecEmbed...),
		cpRawBufs:   make([]unsafe.Pointer, sumCPCount),
		cpProjBufs:  make([]unsafe.Pointer, max(needCPEmbeds, 0)),
		layers:      make([]q3tMetalDecLayer, cfg.NumHiddenLayers),
		lmHeads:     make([]q3tMetalLinear, cfg.NumSubCodes),
		lmVocabs:    make([]int, cfg.NumSubCodes),
	}
	cleanup := func(err error) (*Qwen3TTSCodePredictorMetal, error) {
		_ = cp.Close()
		return nil, err
	}

	var projWF32, projBF32 []float32
	if hasProj {
		if cp.proj, err = uploadQ3TMetalLinear(ctx, *w.SmallToMTPProj, cfg.HiddenSize, cfg.TalkerHiddenSize); err != nil {
			return cleanup(err)
		}
		if projWF32, projBF32, err = dequantQ3TLinearF32(*w.SmallToMTPProj, cfg.HiddenSize, cfg.TalkerHiddenSize); err != nil {
			return cleanup(err)
		}
		cp.talkerProj = projectTableRows(w.TalkerCodecEmbed, talkerVocab, cfg.TalkerHiddenSize, cfg.HiddenSize, projWF32, projBF32)
	} else {
		cp.talkerProj = cp.talkerRaw
	}

	for g := 0; g < sumCPCount; g++ {
		cp.cpRawBufs[g] = q3tAllocF32(ctx, w.CPCodecEmbeds[g])
		if g < needCPEmbeds {
			if hasProj {
				projected := projectTableRows(w.CPCodecEmbeds[g], cpVocabs[g], cfg.TalkerHiddenSize, cfg.HiddenSize, projWF32, projBF32)
				cp.cpProjBufs[g] = q3tAllocF32(ctx, projected)
			} else {
				cp.cpProjBufs[g] = cp.cpRawBufs[g]
			}
		}
	}

	cp.finalNorm = q3tAllocF32(ctx, w.FinalNorm)
	for i, lw := range w.Layers {
		dl := &cp.layers[i]
		dl.norm1 = q3tAllocF32(ctx, lw.InputLayernorm)
		dl.qNorm = q3tAllocF32(ctx, lw.QNorm)
		dl.kNorm = q3tAllocF32(ctx, lw.KNorm)
		dl.norm2 = q3tAllocF32(ctx, lw.PostAttentionLayernorm)
		if dl.wq, err = uploadQ3TMetalLinear(ctx, lw.QProj, cp.qDim, cfg.HiddenSize); err != nil {
			return cleanup(err)
		}
		if dl.wk, err = uploadQ3TMetalLinear(ctx, lw.KProj, cp.kvDim, cfg.HiddenSize); err != nil {
			return cleanup(err)
		}
		if dl.wv, err = uploadQ3TMetalLinear(ctx, lw.VProj, cp.kvDim, cfg.HiddenSize); err != nil {
			return cleanup(err)
		}
		if dl.wo, err = uploadQ3TMetalLinear(ctx, lw.OProj, cfg.HiddenSize, cp.qDim); err != nil {
			return cleanup(err)
		}
		if dl.wGate, err = uploadQ3TMetalLinear(ctx, lw.GateProj, cfg.IntermediateSize, cfg.HiddenSize); err != nil {
			return cleanup(err)
		}
		if dl.wUp, err = uploadQ3TMetalLinear(ctx, lw.UpProj, cfg.IntermediateSize, cfg.HiddenSize); err != nil {
			return cleanup(err)
		}
		if dl.wDown, err = uploadQ3TMetalLinear(ctx, lw.DownProj, cfg.HiddenSize, cfg.IntermediateSize); err != nil {
			return cleanup(err)
		}
	}

	maxVocab := cfg.VocabSize
	for g := 0; g < cfg.NumSubCodes; g++ {
		v := w.LMHeads[g].Rows
		if v <= 0 {
			v = cfg.VocabSize
		}
		cp.lmVocabs[g] = v
		if v > maxVocab {
			maxVocab = v
		}
		if cp.lmHeads[g], err = uploadQ3TMetalLinear(ctx, w.LMHeads[g], v, cfg.HiddenSize); err != nil {
			return cleanup(err)
		}
	}

	// Scratch buffers sized for prefill T=2 (and reused for decode T=1).
	kvBytes := cfg.NumHiddenLayers * cp.maxSeq * cp.kvDim * 4
	cp.kCache = q3tAllocEmpty(ctx, kvBytes)
	cp.vCache = q3tAllocEmpty(ctx, kvBytes)
	cp.bPastHidden = q3tAllocEmpty(ctx, cfg.TalkerHiddenSize*4)
	cp.bX = q3tAllocEmpty(ctx, 2*cfg.HiddenSize*4)
	cp.bXNorm = q3tAllocEmpty(ctx, 2*cfg.HiddenSize*4)
	cp.bQ = q3tAllocEmpty(ctx, 2*cp.qDim*4)
	cp.bK = q3tAllocEmpty(ctx, 2*cp.kvDim*4)
	cp.bV = q3tAllocEmpty(ctx, 2*cp.kvDim*4)
	cp.bAttn = q3tAllocEmpty(ctx, 2*cp.qDim*4)
	cp.bO = q3tAllocEmpty(ctx, 2*cfg.HiddenSize*4)
	cp.bGate = q3tAllocEmpty(ctx, 2*cfg.IntermediateSize*4)
	cp.bUp = q3tAllocEmpty(ctx, 2*cfg.IntermediateSize*4)
	cp.bDown = q3tAllocEmpty(ctx, 2*cfg.HiddenSize*4)
	cp.bLastNorm = q3tAllocEmpty(ctx, cfg.HiddenSize*4)
	cp.bLogits = q3tAllocEmpty(ctx, maxVocab*4)
	cp.bOutSub = q3tAllocEmpty(ctx, cfg.NumSubCodes*4)
	cp.bSumEmbed = q3tAllocEmpty(ctx, cfg.TalkerHiddenSize*4)
	return cp, nil
}

func (cp *Qwen3TTSCodePredictorMetal) encodeStep(enc unsafe.Pointer, T, startPos int, invThetaLog, attnScale C.float, layerBytes int, fuseFinalNorm bool) {
	hidden := cp.cfg.HiddenSize
	fusedPrevAddNorm := false
	canFuseQK := T == 1 && (cp.cfg.HeadDim&1) == 0 && cp.cfg.HeadDim <= 256
	for l := range cp.layers {
		dl := &cp.layers[l]
		hasN1 := 0
		if dl.norm1 != nil {
			hasN1 = 1
		}
		if !fusedPrevAddNorm {
			C.q3t_enc_rmsnorm(cp.ctx, enc, cp.bX, 0, dl.norm1, cp.bXNorm, 0, C.int(T), C.int(hidden), C.float(cp.cfg.RMSNormEps), C.int(hasN1))
		}
		fusedQKV := false
		if T == 1 && (cp.qDim&1) == 0 && (cp.kvDim&1) == 0 &&
			(dl.wq.format == "q8" || dl.wq.format == "q4") &&
			dl.wq.format == dl.wk.format && dl.wq.format == dl.wv.format &&
			dl.wq.groupSize == dl.wk.groupSize && dl.wq.groupSize == dl.wv.groupSize {
			isQ4 := C.int(0)
			if dl.wq.format == "q4" {
				isQ4 = 1
			}
			C.q3t_enc_gemv_qkv_q(cp.ctx, enc, isQ4,
				dl.wq.weight, dl.wq.scales, dl.wq.bias,
				dl.wk.weight, dl.wk.scales, dl.wk.bias,
				dl.wv.weight, dl.wv.scales, dl.wv.bias,
				cp.bXNorm, cp.bQ, cp.bK, cp.bV,
				C.int(cp.qDim), C.int(cp.kvDim), C.int(hidden), C.int(dl.wq.groupSize))
			fusedQKV = true
		}
		if !fusedQKV {
			dl.wq.encodeEx(cp.ctx, enc, cp.bXNorm, 0, cp.bQ, 0, T, 0)
			dl.wk.encodeEx(cp.ctx, enc, cp.bXNorm, 0, cp.bK, 0, T, 0)
			dl.wv.encodeEx(cp.ctx, enc, cp.bXNorm, 0, cp.bV, 0, T, 1)
		}
		lOff := C.size_t(l * layerBytes)
		if canFuseQK {
			C.q3t_enc_qknorm_rope_kv(cp.ctx, enc, cp.bQ, cp.bK, cp.bV, cp.kCache, cp.vCache, lOff,
				dl.qNorm, dl.kNorm, C.int(startPos), C.int(cp.cfg.NumAttentionHeads),
				C.int(cp.cfg.NumKeyValueHeads), C.int(cp.cfg.HeadDim), C.float(cp.cfg.RMSNormEps), invThetaLog)
		} else {
			if dl.qNorm != nil || dl.kNorm != nil {
				if dl.qNorm != nil {
					C.q3t_enc_rmsnorm_ex(cp.ctx, enc, cp.bQ, 0, dl.qNorm, cp.bQ, 0, C.int(T*cp.cfg.NumAttentionHeads), C.int(cp.cfg.HeadDim), C.float(cp.cfg.RMSNormEps), 1, 0)
				}
				if dl.kNorm != nil {
					C.q3t_enc_rmsnorm_ex(cp.ctx, enc, cp.bK, 0, dl.kNorm, cp.bK, 0, C.int(T*cp.cfg.NumKeyValueHeads), C.int(cp.cfg.HeadDim), C.float(cp.cfg.RMSNormEps), 1, 0)
				}
				C.q3t_enc_barrier(enc)
			}
			C.q3t_enc_rope_ex(cp.ctx, enc, cp.bQ, C.int(T), C.int(cp.cfg.NumAttentionHeads), C.int(cp.cfg.HeadDim), C.int(startPos), invThetaLog, 0)
			C.q3t_enc_rope_ex(cp.ctx, enc, cp.bK, C.int(T), C.int(cp.cfg.NumKeyValueHeads), C.int(cp.cfg.HeadDim), C.int(startPos), invThetaLog, 1)
			C.q3t_enc_kv_append(cp.ctx, enc, cp.kCache, cp.vCache, lOff, cp.bK, cp.bV, C.int(startPos), C.int(T), C.int(cp.kvDim))
		}
		C.q3t_enc_attn(cp.ctx, enc, cp.bQ, cp.kCache, lOff, cp.vCache, lOff, cp.bAttn, C.int(startPos), C.int(T),
			C.int(cp.cfg.NumAttentionHeads), C.int(cp.cfg.NumKeyValueHeads), C.int(cp.cfg.HeadDim), attnScale, 0)
		dl.wo.encode(cp.ctx, enc, cp.bAttn, 0, cp.bO, 0, T)

		hasN2 := 0
		if dl.norm2 != nil {
			hasN2 = 1
		}
		if T == 1 {
			C.q3t_enc_add_rmsnorm(cp.ctx, enc, cp.bX, cp.bO, dl.norm2, cp.bXNorm, C.int(hidden), C.float(cp.cfg.RMSNormEps), C.int(hasN2))
		} else {
			C.q3t_enc_add(cp.ctx, enc, cp.bX, cp.bO, C.int(T*hidden))
			C.q3t_enc_rmsnorm(cp.ctx, enc, cp.bX, 0, dl.norm2, cp.bXNorm, 0, C.int(T), C.int(hidden), C.float(cp.cfg.RMSNormEps), C.int(hasN2))
		}

		fusedMLP := false
		if T == 1 && dl.wGate.bias == nil && dl.wUp.bias == nil &&
			(dl.wGate.format == "q8" || dl.wGate.format == "q4") &&
			dl.wGate.format == dl.wUp.format && dl.wGate.groupSize == dl.wUp.groupSize {
			isQ4 := C.int(0)
			if dl.wGate.format == "q4" {
				isQ4 = 1
			}
			C.q3t_enc_gemv_gate_up_swiglu_q(cp.ctx, enc, isQ4,
				dl.wGate.weight, dl.wGate.scales, dl.wUp.weight, dl.wUp.scales,
				cp.bXNorm, cp.bGate, C.int(cp.cfg.IntermediateSize), C.int(hidden), C.int(dl.wGate.groupSize))
			fusedMLP = true
		}
		if !fusedMLP {
			dl.wGate.encodeEx(cp.ctx, enc, cp.bXNorm, 0, cp.bGate, 0, T, 0)
			dl.wUp.encodeEx(cp.ctx, enc, cp.bXNorm, 0, cp.bUp, 0, T, 1)
			C.q3t_enc_swiglu(cp.ctx, enc, cp.bGate, cp.bUp, C.int(T*cp.cfg.IntermediateSize))
		}
		dl.wDown.encode(cp.ctx, enc, cp.bGate, 0, cp.bDown, 0, T)
		if T == 1 && (l+1 < len(cp.layers) || fuseFinalNorm) {
			nextW := cp.finalNorm
			dst := cp.bLastNorm
			if l+1 < len(cp.layers) {
				nextW = cp.layers[l+1].norm1
				dst = cp.bXNorm
			}
			hasNext := C.int(0)
			if nextW != nil {
				hasNext = 1
			}
			C.q3t_enc_add_rmsnorm(cp.ctx, enc, cp.bX, cp.bDown, nextW, dst, C.int(hidden), C.float(cp.cfg.RMSNormEps), hasNext)
			fusedPrevAddNorm = true
		} else {
			C.q3t_enc_add(cp.ctx, enc, cp.bX, cp.bDown, C.int(T*hidden))
			fusedPrevAddNorm = false
		}
	}
}

func (cp *Qwen3TTSCodePredictorMetal) PredictFrame(
	pastHidden []float32,
	code0 int32,
	outSub []int32,
	sumEmbed []float32,
	doSample bool,
	temperature float64,
	topK int,
	topP float64,
	seed uint64,
) error {
	cp.mu.Lock()
	defer cp.mu.Unlock()
	if cp.ctx == nil {
		return fmt.Errorf("Qwen3TTSCodePredictorMetal is closed")
	}
	talkerH := cp.cfg.TalkerHiddenSize
	hidden := cp.cfg.HiddenSize
	if len(pastHidden) != talkerH {
		return fmt.Errorf("PredictFrame pastHidden len=%d, want %d", len(pastHidden), talkerH)
	}
	if len(outSub) != cp.cfg.NumSubCodes {
		return fmt.Errorf("PredictFrame outSub len=%d, want %d", len(outSub), cp.cfg.NumSubCodes)
	}
	if code0 < 0 || int(code0) >= cp.talkerVocab {
		return fmt.Errorf("PredictFrame code0=%d out of range [0,%d)", code0, cp.talkerVocab)
	}
	wantSum := len(sumEmbed) > 0
	if wantSum && len(sumEmbed) != talkerH {
		return fmt.Errorf("PredictFrame sumEmbed len=%d, want %d", len(sumEmbed), talkerH)
	}

	// Stage initial unified-memory inputs before committing the single command buffer.
	xSlice := unsafe.Slice((*float32)(C.q3t_buf_contents(cp.bX)), 2*hidden)
	if cp.hasProj {
		copy(unsafe.Slice((*float32)(C.q3t_buf_contents(cp.bPastHidden)), talkerH), pastHidden)
	} else {
		copy(xSlice[:hidden], pastHidden)
	}
	c0 := int(code0)
	copy(xSlice[hidden:2*hidden], cp.talkerProj[c0*hidden:(c0+1)*hidden])
	if wantSum {
		copy(unsafe.Slice((*float32)(C.q3t_buf_contents(cp.bSumEmbed)), talkerH), cp.talkerRaw[c0*talkerH:(c0+1)*talkerH])
	}

	doS := 0
	invTemp := C.float(0)
	if doSample && temperature > 0 {
		doS = 1
		invTemp = C.float(1.0 / temperature)
	}
	topPF := C.float(topP)
	seedLo := C.uint(seed & 0xffffffff)
	seedHi := C.uint(seed >> 32)
	invThetaLog := C.float(math.Log(cp.cfg.RopeTheta))
	attnScale := C.float(1.0 / math.Sqrt(float64(cp.cfg.HeadDim)))
	layerBytes := cp.maxSeq * cp.kvDim * 4
	hasFN := 0
	if cp.finalNorm != nil {
		hasFN = 1
	}

	cb := C.q3t_cmd_begin(cp.ctx)
	enc := C.q3t_enc_begin(cb)

	// Project pastHidden on GPU if SmallToMTPProj is present (writes token 0 of bX).
	if cp.hasProj {
		cp.proj.encode(cp.ctx, enc, cp.bPastHidden, 0, cp.bX, 0, 1)
	}

	// Step 0: prefill T=2 -> finalNorm(tok 1) -> LMHead[0] -> sample outSub[0].
	cp.encodeStep(enc, 2, 0, invThetaLog, attnScale, layerBytes, false)
	C.q3t_enc_rmsnorm(cp.ctx, enc, cp.bX, C.size_t(hidden*4), cp.finalNorm, cp.bLastNorm, 0, 1, C.int(hidden), C.float(cp.cfg.RMSNormEps), C.int(hasFN))
	cp.lmHeads[0].encode(cp.ctx, enc, cp.bLastNorm, 0, cp.bLogits, 0, 1)
	C.q3t_enc_sample(cp.ctx, enc, cp.bLogits, cp.bOutSub, C.int(cp.lmVocabs[0]), 0, C.int(doS), invTemp, C.int(topK), topPF, seedLo, seedHi)

	// Steps 1..NumSubCodes-1: fused embed lookup (+ raw sumEmbed accum) -> decode T=1 (fuses finalNorm) -> LMHead[g] -> sample outSub[g].
	for g := 1; g < cp.cfg.NumSubCodes; g++ {
		prev := g - 1
		var rawBuf unsafe.Pointer
		rawVocab := 0
		doSum := 0
		if wantSum && prev < cp.sumCPCount {
			rawBuf = cp.cpRawBufs[prev]
			rawVocab = cp.cpVocabs[prev]
			doSum = 1
		}
		C.q3t_enc_cp_embed_step(
			cp.ctx, enc,
			cp.bOutSub, C.int(prev),
			cp.cpProjBufs[prev], cp.bX, C.int(cp.cpVocabs[prev]), C.int(hidden), 1,
			rawBuf, cp.bSumEmbed, C.int(rawVocab), C.int(talkerH), C.int(doSum),
		)
		cp.encodeStep(enc, 1, g+1, invThetaLog, attnScale, layerBytes, true)
		cp.lmHeads[g].encode(cp.ctx, enc, cp.bLastNorm, 0, cp.bLogits, 0, 1)
		C.q3t_enc_sample(cp.ctx, enc, cp.bLogits, cp.bOutSub, C.int(cp.lmVocabs[g]), C.int(g), C.int(doS), invTemp, C.int(topK), topPF, seedLo, seedHi)
	}

	// Accumulate final raw CP embedding into sumEmbed if present.
	lastIdx := cp.cfg.NumSubCodes - 1
	if wantSum && lastIdx < cp.sumCPCount {
		C.q3t_enc_cp_embed_step(
			cp.ctx, enc,
			cp.bOutSub, C.int(lastIdx),
			nil, nil, 0, 0, 0,
			cp.cpRawBufs[lastIdx], cp.bSumEmbed, C.int(cp.cpVocabs[lastIdx]), C.int(talkerH), 1,
		)
	}

	var failure *C.char
	if C.q3t_cmd_commit_wait(enc, cb, &failure) != 0 {
		return q3tMetalErr(failure)
	}
	copy(outSub, unsafe.Slice((*int32)(C.q3t_buf_contents(cp.bOutSub)), cp.cfg.NumSubCodes))
	if wantSum {
		copy(sumEmbed, unsafe.Slice((*float32)(C.q3t_buf_contents(cp.bSumEmbed)), talkerH))
	}
	return nil
}

func (cp *Qwen3TTSCodePredictorMetal) Close() error {
	cp.mu.Lock()
	defer cp.mu.Unlock()
	if cp.ctx == nil {
		return nil
	}
	for _, p := range []unsafe.Pointer{
		cp.kCache, cp.vCache, cp.bPastHidden, cp.bX, cp.bXNorm,
		cp.bQ, cp.bK, cp.bV, cp.bAttn, cp.bO,
		cp.bGate, cp.bUp, cp.bDown, cp.bLastNorm,
		cp.bLogits, cp.bOutSub, cp.bSumEmbed, cp.finalNorm,
	} {
		C.q3t_rel(p)
	}
	cp.proj.release()
	if cp.hasProj {
		for _, p := range cp.cpProjBufs {
			C.q3t_rel(p)
		}
	}
	for _, p := range cp.cpRawBufs {
		C.q3t_rel(p)
	}
	for i := range cp.lmHeads {
		cp.lmHeads[i].release()
	}
	for i := range cp.layers {
		dl := &cp.layers[i]
		C.q3t_rel(dl.norm1)
		C.q3t_rel(dl.qNorm)
		C.q3t_rel(dl.kNorm)
		C.q3t_rel(dl.norm2)
		dl.wq.release()
		dl.wk.release()
		dl.wv.release()
		dl.wo.release()
		dl.wGate.release()
		dl.wUp.release()
		dl.wDown.release()
	}
	C.q3t_ctx_close(cp.ctx)
	cp.ctx = nil
	return nil
}
