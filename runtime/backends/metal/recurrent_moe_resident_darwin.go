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

enum {
    Q4_PIPE_SEED = 0,
    Q4_PIPE_INJECT,
    Q4_PIPE_RES_ADD_NORM,
    Q4_PIPE_RES_ACT_LOW,
    Q4_PIPE_RES_COMBINE,
    Q4_PIPE_RES_UP_COMBINE_B1,
    Q4_PIPE_RES_UP_COMBINE_B2_B4,
    Q4_PIPE_RES_UP_COMBINE_B4,
    Q4_PIPE_RES_UP_COMBINE_B8,
    Q4_PIPE_RES_INJ_GATE,
    Q4_PIPE_Q4_MATVEC_B1,
    Q4_PIPE_Q4_MATVEC_B1_SMALL,
    Q4_PIPE_Q4_MATVEC_B2_B4,
    Q4_PIPE_Q4_MATVEC_B2_B4_SMALL,
    Q4_PIPE_PACK_B2_X,
    Q4_PIPE_Q4_MATVEC_B2_PACKED,
    Q4_PIPE_Q4_MATVEC_B2_PACKED_SMALL,
    Q4_PIPE_PACK_BX,
    Q4_PIPE_Q4_MATVEC_B8_PACKED_SMALL,
    Q4_PIPE_Q4_MATVEC_B4,
    Q4_PIPE_Q4_MATVEC_B8,
    Q4_PIPE_Q4_MATVEC_B32,
    Q4_PIPE_Q4_MATVEC_B64,
    Q4_PIPE_VOCAB_GREEDY_B1,
    Q4_PIPE_VOCAB_GREEDY_B2,
    Q4_PIPE_VOCAB_GREEDY_B8,
    Q4_PIPE_Q4_GEMM_SMALL_B4,
    Q4_PIPE_Q4_GEMM_SMALL_B8,
    Q4_PIPE_DELTA_CONV,
    Q4_PIPE_DELTA_CONV_CAUSAL,
    Q4_PIPE_DELTA_RECUR,
    Q4_PIPE_DELTA_RECUR_CAUSAL,
    Q4_PIPE_DELTA_OUT_GATE,
    Q4_PIPE_IDX_PREP,
    Q4_PIPE_IDX_ATTEND,
    Q4_PIPE_IDX_ATTEND_GQA_SPLITK,
    Q4_PIPE_IDX_ATTEND_GQA_REDUCE,
    Q4_PIPE_IDX_PROJ,
    Q4_PIPE_IDX_UPDATE,
    Q4_PIPE_IDX_SCORE,
    Q4_PIPE_IDX_TOPK,
    Q4_PIPE_IDX_TOPK_HIST1,
    Q4_PIPE_IDX_TOPK_FIND1,
    Q4_PIPE_IDX_TOPK_FILTER,
    Q4_PIPE_IDX_TOPK_FINISH,
    Q4_PIPE_PLE_NORM,
    Q4_PIPE_PLE_UPDATE,
    Q4_PIPE_PLE_UPDATE_CAUSAL,
    Q4_PIPE_ROUTER_BF16_B1,
    Q4_PIPE_ROUTER_BF16_B2_B4,
    Q4_PIPE_ROUTER_BF16_B4,
    Q4_PIPE_ROUTER_BF16_B8,
    Q4_PIPE_ROUTE_SELECT,
    Q4_PIPE_SHARED_GATE_UP_B1,
    Q4_PIPE_SHARED_GATE_UP_B2_B4,
    Q4_PIPE_SHARED_GATE_UP_B4,
    Q4_PIPE_SHARED_GATE_UP_B8,
    Q4_PIPE_SHARED_DOWN_B1,
    Q4_PIPE_SHARED_DOWN_B2_B4,
    Q4_PIPE_SHARED_DOWN_B4,
    Q4_PIPE_SHARED_DOWN_B8,
    Q4_PIPE_TQ3_ROTATE,
    Q4_PIPE_SWIGLU_ROTATE,
    Q4_PIPE_TQ3_MATVEC,
    Q4_PIPE_TQ3_GROUP_ROUTES,
    Q4_PIPE_TQ3_SINGLE,
    Q4_PIPE_TQ3_PAIR,
    Q4_PIPE_TQ3_MULTI,
    Q4_PIPE_TQ3_MULTI16,
    Q4_PIPE_TQ3_GATE_UP_MATVEC,
    Q4_PIPE_TQ3_GATE_UP_SINGLE,
    Q4_PIPE_TQ3_GATE_UP_PAIR,
    Q4_PIPE_TQ3_GATE_UP_MULTI,
    Q4_PIPE_TQ3_GATE_UP_MULTI16,
    Q4_PIPE_EXPERT_REDUCE,
    Q4_PIPE_VOCAB_TOPK_PARTIAL,
    Q4_PIPE_VOCAB_TOPK_FINAL,
    Q4_PIPE_VOCAB_ARGMAX_PARTIAL,
    Q4_PIPE_VOCAB_ARGMAX_FINAL,
    Q4_PIPE_VOCAB_GATHER_SEL,
    Q4_PIPE_LORA_DOWN_F32,
    Q4_PIPE_LORA_UP_BF16,
    Q4_PIPE_MTP_RMSNORM,
    Q4_PIPE_MTP_ADD_EMBED,
    Q4_PIPE_COPY_F32,
    Q4_PIPE_DFLASH_TAP_COPY,
    Q4_PIPE_DFLASH_FILL_BLOCK,
    Q4_PIPE_DFLASH_RMSNORM,
    Q4_PIPE_DFLASH_GROUPED_CONV,
    Q4_PIPE_DFLASH_CONV_RES_RMSNORM,
    Q4_PIPE_DFLASH_KV_WRITE_CTX,
    Q4_PIPE_DFLASH_QK_PREP,
    Q4_PIPE_DFLASH_ATTEND,
    Q4_PIPE_DFLASH_SWIGLU,
    Q4_PIPE_VOCAB_TOPK16_B8,
    Q4_PIPE_VOCAB_TOPK16_PARTIAL,
    Q4_PIPE_VOCAB_TOPK16_FINAL,
    Q4_PIPE_VOCAB_PACK_SUBSET,
    Q4_PIPE_DFLASH_SELECT_GREEDY,
    Q4_PIPE_BF16_MM_B8,
    Q4_PIPE_BF16_MM_B16,
    Q4_PIPE_DFLASH_GU_BF16_B8,
    Q4_PIPE_DELTA_WY_PREP,
    Q4_PIPE_DELTA_WY_SCAN,
    Q4_PIPE_DFLASH_MM_NVFP4_B8,
    Q4_PIPE_DFLASH_MM_NVFP4_B16,
    Q4_PIPE_DFLASH_GU_NVFP4_B8,
    Q4_PIPE_LOOPED_RMSNORM,
    Q4_PIPE_LOOPED_FIRST = Q4_PIPE_LOOPED_RMSNORM,
    Q4_PIPE_LOOPED_BLOCK_ATTNRES,
    Q4_PIPE_LOOPED_Q4_MATVEC_ADD,
    Q4_PIPE_LOOPED_F32_MATVEC_ADD,
    Q4_PIPE_LOOPED_LORA_APPLY,
    Q4_PIPE_LOOPED_MSG_GATE,
    Q4_PIPE_LOOPED_CONCAT_RMS,
    Q4_PIPE_LOOPED_L2CLIP_SCALE,
    Q4_PIPE_LOOPED_STATIC_SCONV,
    Q4_PIPE_LOOPED_DYN_SCONV,
    Q4_PIPE_LOOPED_V_RMSNORM,
    Q4_PIPE_LOOPED_KV_STORE_FP32,
    Q4_PIPE_LOOPED_KV_STORE_Q4,
    Q4_PIPE_LOOPED_ATTN_FORWARD,
    Q4_PIPE_LOOPED_BIASED_TOPK,
    Q4_PIPE_LOOPED_VEC_ADD,
    Q4_PIPE_LOOPED_VEC_SCALE_ADD,
    Q4_PIPE_LOOPED_SOFTCAP_VEC,
    Q4_PIPE_LOOPED_ARGMAX,
    Q4_PIPE_LOOPED_LORA_FWD_BATCH,
    Q4_PIPE_LOOPED_LORA_BWD_DA,
    Q4_PIPE_LOOPED_LORA_BWD_DB,
    Q4_PIPE_LOOPED_LORA_BWD_DX,
    Q4_PIPE_LOOPED_ADAMW_UPDATE,
    Q4_PIPE_COUNT
};

static const char *q4_pipe_names[Q4_PIPE_COUNT] = {
    "eos_rmoe_seed_streams",
    "eos_rmoe_inject_streams",
    "eos_rmoe_residual_add_norm",
    "eos_rmoe_residual_activate_low",
    "eos_rmoe_residual_combine",
    "eos_rmoe_residual_up_combine_b1",
    "eos_rmoe_residual_up_combine_b2_b4",
    "eos_rmoe_residual_up_combine_b4",
    "eos_rmoe_residual_up_combine_b8",
    "eos_rmoe_residual_injection_gate",
    "eos_rmoe_q4_matvec_b1",
    "eos_rmoe_q4_matvec_b1_small",
    "eos_rmoe_q4_matvec_b2_b4",
    "eos_rmoe_q4_matvec_b2_b4_small",
    "eos_rmoe_pack_b2_x",
    "eos_rmoe_q4_matvec_b2_packed",
    "eos_rmoe_q4_matvec_b2_packed_small",
    "eos_rmoe_pack_bx",
    "eos_rmoe_q4_matvec_b8_packed_small",
    "eos_rmoe_q4_matvec_b4",
    "eos_rmoe_q4_matvec_b8",
    "eos_rmoe_q4_matvec_b32",
    "eos_rmoe_q4_matvec_b64",
    "eos_rmoe_vocab_greedy_b1",
    "eos_rmoe_vocab_greedy_b2",
    "eos_rmoe_vocab_greedy_b8",
    "eos_rmoe_q4_gemm_small_b4",
    "eos_rmoe_q4_gemm_small_b8",
    "eos_rmoe_delta_conv_qk_gates",
    "eos_rmoe_delta_conv_causal",
    "eos_rmoe_delta_recurrent",
    "eos_rmoe_delta_recurrent_causal",
    "eos_rmoe_delta_output_gate",
    "eos_rmoe_indexed_prep",
    "eos_rmoe_indexed_attend",
    "eos_rmoe_indexed_attend_gqa_splitk",
    "eos_rmoe_indexed_attend_gqa_reduce",
    "eos_rmoe_indexer_project",
    "eos_rmoe_indexer_update",
    "eos_rmoe_indexer_score",
    "eos_rmoe_indexer_topk",
    "eos_rmoe_indexer_topk_hist1",
    "eos_rmoe_indexer_topk_find1",
    "eos_rmoe_indexer_topk_filter",
    "eos_rmoe_indexer_topk_finish",
    "eos_rmoe_ple_norm",
    "eos_rmoe_ple_update",
    "eos_rmoe_ple_update_causal",
    "eos_rmoe_router_bf16_b1",
    "eos_rmoe_router_bf16_b2_b4",
    "eos_rmoe_router_bf16_b4",
    "eos_rmoe_router_bf16_b8",
    "eos_rmoe_route_select",
    "eos_rmoe_shared_gate_up_bf16_b1",
    "eos_rmoe_shared_gate_up_bf16_b2_b4",
    "eos_rmoe_shared_gate_up_bf16_b4",
    "eos_rmoe_shared_gate_up_bf16_b8",
    "eos_rmoe_shared_down_bf16_b1",
    "eos_rmoe_shared_down_bf16_b2_b4",
    "eos_rmoe_shared_down_bf16_b4",
    "eos_rmoe_shared_down_bf16_b8",
    "eos_rmoe_tq3_rotate",
    "eos_rmoe_swiglu_rotate",
    "eos_rmoe_tq3_expert_matvec",
    "eos_rmoe_tq3_group_routes",
    "eos_rmoe_tq3_expert_single",
    "eos_rmoe_tq3_expert_pair",
    "eos_rmoe_tq3_expert_multi",
    "eos_rmoe_tq3_expert_multi16",
    "eos_rmoe_tq3_gate_up_matvec",
    "eos_rmoe_tq3_gate_up_single",
    "eos_rmoe_tq3_gate_up_pair",
    "eos_rmoe_tq3_gate_up_multi",
    "eos_rmoe_tq3_gate_up_multi16",
    "eos_rmoe_expert_reduce",
    "eos_rmoe_vocab_topk_partial",
    "eos_rmoe_vocab_topk_final",
    "eos_rmoe_vocab_argmax_partial",
    "eos_rmoe_vocab_argmax_final",
    "eos_rmoe_vocab_gather_selected",
    "eos_rmoe_lora_down_f32",
    "eos_rmoe_lora_up_bf16",
    "eos_rmoe_mtp_rmsnorm",
    "eos_rmoe_mtp_add_embedding",
    "eos_rmoe_copy_f32",
    "eos_rmoe_dflash_tap_copy",
    "eos_rmoe_dflash_fill_block",
    "eos_rmoe_dflash_rmsnorm",
    "eos_rmoe_dflash_grouped_conv",
    "eos_rmoe_dflash_conv_res_rmsnorm",
    "eos_rmoe_dflash_kv_write_ctx",
    "eos_rmoe_dflash_qk_prep",
    "eos_rmoe_dflash_attend",
    "eos_rmoe_dflash_swiglu",
    "eos_rmoe_vocab_topk16_b8",
    "eos_rmoe_vocab_topk16_partial",
    "eos_rmoe_vocab_topk16_final",
    "eos_rmoe_vocab_pack_subset",
    "eos_rmoe_dflash_select_greedy",
    "eos_rmoe_bf16_mm_b8",
    "eos_rmoe_bf16_mm_b16",
    "eos_rmoe_dflash_gate_up_swiglu_bf16_b8",
    "eos_rmoe_delta_wy_prep",
    "eos_rmoe_delta_wy_scan",
    "eos_rmoe_dflash_nvfp4_mm_b8",
    "eos_rmoe_dflash_nvfp4_mm_b16",
    "eos_rmoe_dflash_nvfp4_gu_b8",
    "eos_mtl_looped_rmsnorm",
    "eos_mtl_looped_block_attnres",
    "eos_mtl_looped_q4_matvec_add",
    "eos_mtl_looped_f32_matvec_add",
    "eos_mtl_looped_lora_apply",
    "eos_mtl_looped_msg_gate",
    "eos_mtl_looped_concat_rms",
    "eos_mtl_looped_l2clip_scale",
    "eos_mtl_looped_static_sconv",
    "eos_mtl_looped_dyn_sconv",
    "eos_mtl_looped_v_rmsnorm",
    "eos_mtl_looped_kv_store_fp32",
    "eos_mtl_looped_kv_store_q4",
    "eos_mtl_looped_attn_forward",
    "eos_mtl_looped_biased_topk",
    "eos_mtl_looped_vec_add",
    "eos_mtl_looped_vec_scale_add",
    "eos_mtl_looped_softcap_vec",
    "eos_mtl_looped_argmax",
    "eos_mtl_lora_fwd_batch",
    "eos_mtl_lora_bwd_da",
    "eos_mtl_lora_bwd_db",
    "eos_mtl_lora_bwd_dx",
    "eos_mtl_adamw_update",
};

typedef struct {
    void *device;
    void *queue;
    void *library;
    void *library_moe;
    void *library_looped;
    void *pipes[Q4_PIPE_COUNT];
    void *pending_blit_cb;
    void *pending_blit_enc;
    int pending_stages;
    char device_name[256];
    uint64_t recommended_working_set;
} eos_mtl_recurrentMoE_ctx;

typedef struct {
    void *cmd;
    void *enc;
    eos_mtl_recurrentMoE_ctx *ctx;
} eos_mtl_recurrentMoE_cmd;

static char *q4_mtl_err(NSError *err, const char *fallback) {
    if (err && err.localizedDescription) {
        return strdup(err.localizedDescription.UTF8String);
    }
    return strdup(fallback ? fallback : "unknown Metal error");
}

static int eos_mtl_recurrentMoE_ensure_pipe(eos_mtl_recurrentMoE_ctx *ctx, int pipeIdx, char **errOut) {
    if (!ctx || pipeIdx < 0 || pipeIdx >= Q4_PIPE_COUNT) {
        *errOut = q4_mtl_err(nil, "invalid RecurrentMoE pipeline index");
        return 1;
    }
    if (ctx->pipes[pipeIdx]) return 0;
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)ctx->device;
        id<MTLLibrary> lib = nil;
        if (pipeIdx >= Q4_PIPE_LOOPED_FIRST && ctx->library_looped) lib = (__bridge id<MTLLibrary>)ctx->library_looped;
        if (!lib) {
            lib = (__bridge id<MTLLibrary>)ctx->library;
            NSString *name = [NSString stringWithUTF8String:q4_pipe_names[pipeIdx]];
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) {
                lib = (__bridge id<MTLLibrary>)ctx->library_moe;
                fn = [lib newFunctionWithName:name];
            }
            if (!fn) {
                *errOut = q4_mtl_err(nil, q4_pipe_names[pipeIdx]);
                return 1;
            }
            NSError *error = nil;
            id<MTLComputePipelineState> pipe = [device newComputePipelineStateWithFunction:fn error:&error];
            if (!pipe) {
                *errOut = q4_mtl_err(error, q4_pipe_names[pipeIdx]);
                return 1;
            }
            ctx->pipes[pipeIdx] = (__bridge_retained void *)pipe;
            return 0;
        }
        NSString *name = [NSString stringWithUTF8String:q4_pipe_names[pipeIdx]];
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        if (!fn) { *errOut = q4_mtl_err(nil, q4_pipe_names[pipeIdx]); return 1; }
        NSError *error = nil;
        id<MTLComputePipelineState> pipe = [device newComputePipelineStateWithFunction:fn error:&error];
        if (!pipe) { *errOut = q4_mtl_err(error, q4_pipe_names[pipeIdx]); return 1; }
        ctx->pipes[pipeIdx] = (__bridge_retained void *)pipe;
        return 0;
    }
}

static eos_mtl_recurrentMoE_ctx *eos_mtl_recurrentMoE_create(const char *source, const char *sourceMoE, char **errOut) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            *errOut = q4_mtl_err(nil, "no Metal GPU device available");
            return NULL;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) {
            *errOut = q4_mtl_err(nil, "failed to create Metal command queue");
            return NULL;
        }
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion3_0;
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
        }
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                                  options:opts
                                                    error:&error];
        if (!lib) {
            *errOut = q4_mtl_err(error, "failed to compile RecurrentMoE Metal core shader library");
            return NULL;
        }
        id<MTLLibrary> libMoE = [device newLibraryWithSource:[NSString stringWithUTF8String:sourceMoE]
                                                     options:opts
                                                       error:&error];
        if (!libMoE) {
            *errOut = q4_mtl_err(error, "failed to compile RecurrentMoE Metal MoE shader library");
            return NULL;
        }
        eos_mtl_recurrentMoE_ctx *ctx = (eos_mtl_recurrentMoE_ctx *)calloc(1, sizeof(*ctx));
        if (!ctx) {
            *errOut = q4_mtl_err(nil, "out of host memory for Metal RecurrentMoE context");
            return NULL;
        }
        ctx->device = (__bridge_retained void *)device;
        ctx->queue = (__bridge_retained void *)queue;
        ctx->library = (__bridge_retained void *)lib;
        ctx->library_moe = (__bridge_retained void *)libMoE;
        if (device.name) {
            strlcpy(ctx->device_name, device.name.UTF8String, sizeof(ctx->device_name));
        }
        ctx->recommended_working_set = (uint64_t)device.recommendedMaxWorkingSetSize;

        for (int i = 0; i < Q4_PIPE_LORA_DOWN_F32; ++i) {
            if (eos_mtl_recurrentMoE_ensure_pipe(ctx, i, errOut)) {
                for (int j = 0; j < Q4_PIPE_COUNT; ++j) if (ctx->pipes[j]) (void)CFBridgingRelease(ctx->pipes[j]);
                (void)CFBridgingRelease(ctx->library_moe);
                (void)CFBridgingRelease(ctx->library);
                (void)CFBridgingRelease(ctx->queue);
                (void)CFBridgingRelease(ctx->device);
                free(ctx);
                return NULL;
            }
        }
        return ctx;
    }
}

static int eos_mtl_recurrentMoE_compile_looped(eos_mtl_recurrentMoE_ctx *ctx, const char *source, char **errOut) {
    if (!ctx || !source) {
        *errOut = q4_mtl_err(nil, "invalid Metal looped compile arguments");
        return 1;
    }
    if (ctx->library_looped) return 0;
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)ctx->device;
        if (!device) {
            *errOut = q4_mtl_err(nil, "no Metal GPU device available");
            return 1;
        }
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion3_0;
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
        }
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:[NSString stringWithUTF8String:source] options:opts error:&error];
        if (!lib) {
            *errOut = q4_mtl_err(error, "failed to compile Metal looped shader library");
            return 1;
        }
        ctx->library_looped = (__bridge_retained void *)lib;
        for (int i = Q4_PIPE_LOOPED_FIRST; i < Q4_PIPE_COUNT; ++i) {
            NSString *fnName = [NSString stringWithUTF8String:q4_pipe_names[i]];
            id<MTLFunction> fn = [lib newFunctionWithName:fnName];
            if (!fn) {
                char msg[256];
                snprintf(msg, sizeof(msg), "missing Metal looped function %s", q4_pipe_names[i]);
                *errOut = q4_mtl_err(nil, msg);
                for (int j = Q4_PIPE_LOOPED_FIRST; j < i; ++j) if (ctx->pipes[j]) { (void)CFBridgingRelease(ctx->pipes[j]); ctx->pipes[j] = NULL; }
                (void)CFBridgingRelease(ctx->library_looped);
                ctx->library_looped = NULL;
                return 1;
            }
            id<MTLComputePipelineState> pipe = [device newComputePipelineStateWithFunction:fn error:&error];
            if (!pipe) {
                *errOut = q4_mtl_err(error, q4_pipe_names[i]);
                for (int j = Q4_PIPE_LOOPED_FIRST; j < i; ++j) if (ctx->pipes[j]) { (void)CFBridgingRelease(ctx->pipes[j]); ctx->pipes[j] = NULL; }
                (void)CFBridgingRelease(ctx->library_looped);
                ctx->library_looped = NULL;
                return 1;
            }
            ctx->pipes[i] = (__bridge_retained void *)pipe;
        }
        return 0;
    }
}

static void eos_mtl_recurrentMoE_close(eos_mtl_recurrentMoE_ctx *ctx) {
    if (!ctx) return;
    @autoreleasepool {
        for (int i = 0; i < Q4_PIPE_COUNT; ++i) {
            if (ctx->pipes[i]) (void)CFBridgingRelease(ctx->pipes[i]);
        }
        if (ctx->pending_blit_enc) (void)CFBridgingRelease(ctx->pending_blit_enc);
        if (ctx->pending_blit_cb) (void)CFBridgingRelease(ctx->pending_blit_cb);
        if (ctx->library_looped) (void)CFBridgingRelease(ctx->library_looped);
        if (ctx->library_moe) (void)CFBridgingRelease(ctx->library_moe);
        if (ctx->library) (void)CFBridgingRelease(ctx->library);
        if (ctx->queue) (void)CFBridgingRelease(ctx->queue);
        if (ctx->device) (void)CFBridgingRelease(ctx->device);
        free(ctx);
    }
}

static uint64_t eos_mtl_recurrentMoE_current_allocated_size(eos_mtl_recurrentMoE_ctx *ctx) {
    id<MTLDevice> device = (__bridge id<MTLDevice>)ctx->device;
    return (uint64_t)device.currentAllocatedSize;
}

static void *eos_mtl_recurrentMoE_alloc_shared(eos_mtl_recurrentMoE_ctx *ctx, size_t bytes, const void *data, char **errOut) {
    @autoreleasepool {
        if (bytes == 0) bytes = 16;
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device;
        id<MTLBuffer> buf = data ? [dev newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared]
                                 : [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!buf) {
            *errOut = q4_mtl_err(nil, "failed to allocate shared Metal buffer");
            return NULL;
        }
        if (!data) memset(buf.contents, 0, bytes);
        return (__bridge_retained void *)buf;
    }
}

static int eos_mtl_recurrentMoE_begin_upload_batch(eos_mtl_recurrentMoE_ctx *ctx, char **errOut) {
    if (!ctx) { *errOut = q4_mtl_err(nil, "invalid upload batch context"); return 1; }
    if (ctx->pending_blit_cb) return 0;
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx->queue;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> enc = [cb blitCommandEncoder];
    if (!cb || !enc) { *errOut = q4_mtl_err(nil, "failed to create Metal upload batch"); return 1; }
    ctx->pending_blit_cb = (__bridge_retained void *)cb;
    ctx->pending_blit_enc = (__bridge_retained void *)enc;
    ctx->pending_stages = 0;
    return 0;
}

static int eos_mtl_recurrentMoE_end_upload_batch(eos_mtl_recurrentMoE_ctx *ctx, char **errOut) {
    if (!ctx || !ctx->pending_blit_cb) return 0;
    id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>)ctx->pending_blit_cb;
    id<MTLBlitCommandEncoder> enc = (__bridge_transfer id<MTLBlitCommandEncoder>)ctx->pending_blit_enc;
    ctx->pending_blit_cb = NULL; ctx->pending_blit_enc = NULL;
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) { *errOut = q4_mtl_err(cb.error, "Metal upload batch failed"); return 1; }
    ctx->pending_stages = 0;
    return 0;
}

static void *eos_mtl_recurrentMoE_alloc_private(eos_mtl_recurrentMoE_ctx *ctx, size_t bytes, const void *data, int zeroInit, char **errOut) {
    @autoreleasepool {
        if (bytes == 0) bytes = 16;
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device;
        id<MTLBuffer> priv = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!priv) {
            *errOut = q4_mtl_err(nil, "failed to allocate private Metal buffer");
            return NULL;
        }
        if (data || zeroInit) {
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx->queue;
            id<MTLCommandBuffer> cb = ctx->pending_blit_cb ? (__bridge id<MTLCommandBuffer>)ctx->pending_blit_cb : [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = ctx->pending_blit_enc ? (__bridge id<MTLBlitCommandEncoder>)ctx->pending_blit_enc : [cb blitCommandEncoder];
            if (data) {
                id<MTLBuffer> stage = [dev newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
                if (!stage) {
                    *errOut = q4_mtl_err(nil, "failed to allocate Metal staging buffer");
                    return NULL;
                }
                [blit copyFromBuffer:stage sourceOffset:0 toBuffer:priv destinationOffset:0 size:bytes];
            } else {
                [blit fillBuffer:priv range:NSMakeRange(0, bytes) value:0];
            }
            if (ctx->pending_blit_cb) {
                ctx->pending_stages++;
            } else {
                [blit endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    *errOut = q4_mtl_err(cb.error, "Metal private buffer init blit failed");
                    return NULL;
                }
            }
        }
        return (__bridge_retained void *)priv;
    }
}

static void eos_mtl_recurrentMoE_free_buf(void *buf) {
    if (buf) (void)CFBridgingRelease(buf);
}

static uint64_t eos_mtl_recurrentMoE_gpu_addr(void *buf) {
    if (!buf) return 0;
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
    return (uint64_t)b.gpuAddress;
}

static void *eos_mtl_recurrentMoE_contents(void *buf) {
    if (!buf) return NULL;
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
    return b.contents;
}

static int eos_mtl_recurrentMoE_blit_copy(eos_mtl_recurrentMoE_ctx *ctx, void *src, size_t srcOff, void *dst, size_t dstOff, size_t bytes, char **errOut) {
    if (bytes == 0) return 0;
    @autoreleasepool {
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx->queue;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:(__bridge id<MTLBuffer>)src sourceOffset:srcOff
                    toBuffer:(__bridge id<MTLBuffer>)dst destinationOffset:dstOff size:bytes];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            *errOut = q4_mtl_err(cb.error, "Metal blit copy failed");
            return 1;
        }
        return 0;
    }
}

static int eos_mtl_recurrentMoE_blit_multi(eos_mtl_recurrentMoE_ctx *ctx, void **srcs, size_t *srcOffs, void **dsts, size_t *dstOffs, size_t *sizes, int count, char **errOut) {
    if (count <= 0) return 0;
    @autoreleasepool {
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx->queue;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        for (int i = 0; i < count; ++i) {
            if (sizes[i] == 0) continue;
            [blit copyFromBuffer:(__bridge id<MTLBuffer>)srcs[i] sourceOffset:srcOffs[i]
                        toBuffer:(__bridge id<MTLBuffer>)dsts[i] destinationOffset:dstOffs[i] size:sizes[i]];
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            *errOut = q4_mtl_err(cb.error, "Metal multi-blit copy failed");
            return 1;
        }
        return 0;
    }
}

typedef struct {
    int pipe; // -1 => memoryBarrierWithScope:MTLBarrierScopeBuffers
    uint32_t gx, gy, tx;
    void *bufs[12];
    size_t offs[12];
    int num_bufs;
    uint8_t params[64];
    size_t param_bytes;
    void *indirect_buf;
    size_t indirect_off;
} eos_mtl_recurrentMoE_op;

static int eos_mtl_recurrentMoE_exec_ops(
        eos_mtl_recurrentMoE_ctx *ctx,
        void **useRes, const int *useWritable, int numUseRes,
        const eos_mtl_recurrentMoE_op *ops, int numOps,
        double *gpuMsOut, char **errOut) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx->queue;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!cb || !enc) {
            *errOut = q4_mtl_err(nil, "failed to create Metal concurrent compute encoder");
            return 1;
        }
        for (int i = 0; i < numUseRes; ++i) {
            if (!useRes[i]) continue;
            MTLResourceUsage u = MTLResourceUsageRead | (useWritable[i] ? MTLResourceUsageWrite : 0);
            [enc useResource:(__bridge id<MTLBuffer>)useRes[i] usage:u];
        }
        int lastPipe = -2;
        for (int i = 0; i < numOps; ++i) {
            const eos_mtl_recurrentMoE_op *op = &ops[i];
            if (op->pipe < 0) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                continue;
            }
            if (!ctx->pipes[op->pipe] && eos_mtl_recurrentMoE_ensure_pipe(ctx, op->pipe, errOut)) return 1;
            if (op->pipe != lastPipe) {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->pipes[op->pipe]];
                lastPipe = op->pipe;
            }
            for (int b = 0; b < op->num_bufs; ++b) {
                if (op->bufs[b]) {
                    [enc setBuffer:(__bridge id<MTLBuffer>)op->bufs[b] offset:op->offs[b] atIndex:(NSUInteger)b];
                } else {
                    [enc setBuffer:nil offset:0 atIndex:(NSUInteger)b];
                }
            }
            if (op->param_bytes > 0) {
                [enc setBytes:op->params length:op->param_bytes atIndex:(NSUInteger)op->num_bufs];
            }
            if (op->indirect_buf) {
                [enc dispatchThreadgroupsWithIndirectBuffer:(__bridge id<MTLBuffer>)op->indirect_buf
                                       indirectBufferOffset:op->indirect_off
                                      threadsPerThreadgroup:MTLSizeMake(op->tx, 1, 1)];
            } else {
                [enc dispatchThreadgroups:MTLSizeMake(op->gx, op->gy, 1)
                    threadsPerThreadgroup:MTLSizeMake(op->tx, 1, 1)];
            }
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            *errOut = q4_mtl_err(cb.error, "Metal concurrent compute command buffer failed");
            return 1;
        }
        if (gpuMsOut) {
            *gpuMsOut = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        return 0;
    }
}
*/
import "C"

import (
	"context"
	_ "embed"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"runtime"
	"strings"
	"sync"
	"time"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

//go:embed recurrent_moe_resident.metal
var recurrentMoEResidentMetalSource string

//go:embed recurrent_moe_resident_moe.metal
var recurrentMoEResidentMetalMoESource string

const (
	metalRecurrentMoEMaxBatch       = 16
	metalRecurrentMoEMaxPrefill     = 128
	metalRecurrentMoETopKBlocks     = 32
	metalRecurrentMoETopKWords      = 64 + 64 + 4
	metalRecurrentMoETopK16Blocks   = 128
	metalRecurrentMoETopK16OutWords = 16 + 16 + 2
	metalRecurrentMoERouterOK       = int32(0x7fffffff)
	metalRecurrentMoELoRADescBytes  = 24
)

// RecurrentMoEMetalStats reports residency and execution telemetry for the Metal 4 RecurrentMoE backend.
type RecurrentMoEMetalStats struct {
	Device                     string `json:"device"`
	ResidentExpertBytes        uint64 `json:"resident_expert_bytes"`
	StartupExpertBytes         uint64 `json:"startup_expert_bytes"`
	ReusedExpertBytes          uint64 `json:"reused_expert_bytes"`
	ResidentVocabHeadBytes     uint64 `json:"resident_vocab_head_bytes"`
	TotalDeviceBufferBytes     uint64 `json:"total_device_buffer_bytes"`
	DeviceAllocatedBytes       uint64 `json:"device_allocated_bytes"`
	RecommendedWorkingSetBytes uint64 `json:"recommended_working_set_bytes"`
	TQ3NormBytes               int    `json:"tq3_norm_bytes"`
	RoutedDecodeTokens         uint64 `json:"routed_decode_tokens"`
	RoutedDecodeNanos          uint64 `json:"routed_decode_nanos"`
	ExpertEvaluations          uint64 `json:"expert_evaluations"`
	VocabHeadEvaluations       uint64 `json:"vocab_head_evaluations"`
	FP16KV                     bool   `json:"fp16_kv"`
	FP16Delta                  bool   `json:"fp16_delta"`
	KVFormat                   string `json:"kv_format"`
	SparseIndexer              bool   `json:"sparse_indexer"`
	ResidentMTPBytes           uint64 `json:"resident_mtp_bytes,omitempty"`
	MTPResidentExpertBytes     uint64 `json:"mtp_resident_expert_bytes,omitempty"`
	MTPPrimeTokens             uint64 `json:"mtp_prime_tokens,omitempty"`
	MTPDraftTokens             uint64 `json:"mtp_draft_tokens,omitempty"`
	MTPDraftNanos              uint64 `json:"mtp_draft_nanos,omitempty"`
	DraftVerifyRounds          uint64 `json:"draft_verify_rounds,omitempty"`
	DraftEvaluatedTokens       uint64 `json:"draft_evaluated_tokens,omitempty"`
	DraftAcceptedTokens        uint64 `json:"draft_accepted_tokens,omitempty"`
	DraftRollbacks             uint64 `json:"draft_rollbacks,omitempty"`
}

const (
	mtlPipeResAddNorm           = int(C.Q4_PIPE_RES_ADD_NORM)
	mtlPipeResInjGate           = int(C.Q4_PIPE_RES_INJ_GATE)
	mtlPipeResUpCombineB1       = int(C.Q4_PIPE_RES_UP_COMBINE_B1)
	mtlPipeResUpCombineB2B4     = int(C.Q4_PIPE_RES_UP_COMBINE_B2_B4)
	mtlPipeResUpCombineB4       = int(C.Q4_PIPE_RES_UP_COMBINE_B4)
	mtlPipeResUpCombineB8       = int(C.Q4_PIPE_RES_UP_COMBINE_B8)
	mtlPipeIdxPrep              = int(C.Q4_PIPE_IDX_PREP)
	mtlPipeIdxProj              = int(C.Q4_PIPE_IDX_PROJ)
	mtlPipeIdxUpdate            = int(C.Q4_PIPE_IDX_UPDATE)
	mtlPipeIdxScore             = int(C.Q4_PIPE_IDX_SCORE)
	mtlPipeRouterB1             = int(C.Q4_PIPE_ROUTER_BF16_B1)
	mtlPipeSharedGUB1           = int(C.Q4_PIPE_SHARED_GATE_UP_B1)
	mtlPipeSharedGUB4           = int(C.Q4_PIPE_SHARED_GATE_UP_B4)
	mtlPipeSharedDownB1         = int(C.Q4_PIPE_SHARED_DOWN_B1)
	mtlPipeRouteSelect          = int(C.Q4_PIPE_ROUTE_SELECT)
	mtlPipeTQ3Rotate            = int(C.Q4_PIPE_TQ3_ROTATE)
	mtlPipeTQ3MatVec            = int(C.Q4_PIPE_TQ3_MATVEC)
	mtlPipeTQ3GroupRoutes       = int(C.Q4_PIPE_TQ3_GROUP_ROUTES)
	mtlPipeTQ3Single            = int(C.Q4_PIPE_TQ3_SINGLE)
	mtlPipeTQ3Pair              = int(C.Q4_PIPE_TQ3_PAIR)
	mtlPipeTQ3Multi             = int(C.Q4_PIPE_TQ3_MULTI)
	mtlPipeTQ3Multi16           = int(C.Q4_PIPE_TQ3_MULTI16)
	mtlPipeTQ3GateUpMatVec      = int(C.Q4_PIPE_TQ3_GATE_UP_MATVEC)
	mtlPipeTQ3GateUpSingle      = int(C.Q4_PIPE_TQ3_GATE_UP_SINGLE)
	mtlPipeTQ3GateUpPair        = int(C.Q4_PIPE_TQ3_GATE_UP_PAIR)
	mtlPipeTQ3GateUpMulti       = int(C.Q4_PIPE_TQ3_GATE_UP_MULTI)
	mtlPipeTQ3GateUpMulti16     = int(C.Q4_PIPE_TQ3_GATE_UP_MULTI16)
	mtlPipeSwiGLURotate         = int(C.Q4_PIPE_SWIGLU_ROTATE)
	mtlPipeExpertReduce         = int(C.Q4_PIPE_EXPERT_REDUCE)
	mtlPipeVocabArgmaxPart      = int(C.Q4_PIPE_VOCAB_ARGMAX_PARTIAL)
	mtlPipeVocabArgmaxFinal     = int(C.Q4_PIPE_VOCAB_ARGMAX_FINAL)
	mtlPipeVocabTopKPart        = int(C.Q4_PIPE_VOCAB_TOPK_PARTIAL)
	mtlPipeVocabTopKFinal       = int(C.Q4_PIPE_VOCAB_TOPK_FINAL)
	mtlPipeVocabTopK16B8        = int(C.Q4_PIPE_VOCAB_TOPK16_B8)
	mtlPipeVocabTopK16Part      = int(C.Q4_PIPE_VOCAB_TOPK16_PARTIAL)
	mtlPipeVocabTopK16Final     = int(C.Q4_PIPE_VOCAB_TOPK16_FINAL)
	mtlPipeVocabGreedyB1        = int(C.Q4_PIPE_VOCAB_GREEDY_B1)
	mtlPipeVocabGreedyB2        = int(C.Q4_PIPE_VOCAB_GREEDY_B2)
	mtlPipeVocabGreedyB8        = int(C.Q4_PIPE_VOCAB_GREEDY_B8)
	mtlPipePackBX               = int(C.Q4_PIPE_PACK_BX)
	mtlPipeQ4MatVecB8Small      = int(C.Q4_PIPE_Q4_MATVEC_B8_PACKED_SMALL)
	mtlPipeRouterB2B4           = int(C.Q4_PIPE_ROUTER_BF16_B2_B4)
	mtlPipeRouterB4             = int(C.Q4_PIPE_ROUTER_BF16_B4)
	mtlPipeRouterB8             = int(C.Q4_PIPE_ROUTER_BF16_B8)
	mtlPipeMTPRMSNorm           = int(C.Q4_PIPE_MTP_RMSNORM)
	mtlPipeMTPAddEmbed          = int(C.Q4_PIPE_MTP_ADD_EMBED)
	mtlPipeCopyF32              = int(C.Q4_PIPE_COPY_F32)
	mtlPipeDFlashTapCopy        = int(C.Q4_PIPE_DFLASH_TAP_COPY)
	mtlPipeDFlashFillBlock      = int(C.Q4_PIPE_DFLASH_FILL_BLOCK)
	mtlPipeDFlashRMSNorm        = int(C.Q4_PIPE_DFLASH_RMSNORM)
	mtlPipeDFlashGroupedConv    = int(C.Q4_PIPE_DFLASH_GROUPED_CONV)
	mtlPipeDFlashConvResRMSNorm = int(C.Q4_PIPE_DFLASH_CONV_RES_RMSNORM)
	mtlPipeDFlashKVWriteCtx     = int(C.Q4_PIPE_DFLASH_KV_WRITE_CTX)
	mtlPipeDFlashQKPrep         = int(C.Q4_PIPE_DFLASH_QK_PREP)
	mtlPipeDFlashAttend         = int(C.Q4_PIPE_DFLASH_ATTEND)
	mtlPipeDFlashSwiGLU         = int(C.Q4_PIPE_DFLASH_SWIGLU)
	mtlPipeVocabPackSubset      = int(C.Q4_PIPE_VOCAB_PACK_SUBSET)
	mtlPipeDFlashSelectGreedy   = int(C.Q4_PIPE_DFLASH_SELECT_GREEDY)
	mtlPipeBF16MMB8             = int(C.Q4_PIPE_BF16_MM_B8)
	mtlPipeBF16MMB16            = int(C.Q4_PIPE_BF16_MM_B16)
	mtlPipeDFlashGUBF16B8       = int(C.Q4_PIPE_DFLASH_GU_BF16_B8)
	mtlPipeDeltaRecurCausal     = int(C.Q4_PIPE_DELTA_RECUR_CAUSAL)
	mtlPipeDeltaWYPrep          = int(C.Q4_PIPE_DELTA_WY_PREP)
	mtlPipeDeltaWYScan          = int(C.Q4_PIPE_DELTA_WY_SCAN)
	mtlPipeDFlashMMNVFP4B8      = int(C.Q4_PIPE_DFLASH_MM_NVFP4_B8)
	mtlPipeDFlashMMNVFP4B16     = int(C.Q4_PIPE_DFLASH_MM_NVFP4_B16)
	mtlPipeDFlashGUNVFP4B8      = int(C.Q4_PIPE_DFLASH_GU_NVFP4_B8)
	mtlPipeLoopedRMSNorm        = int(C.Q4_PIPE_LOOPED_RMSNORM)
	mtlPipeLoopedBlockAttnRes   = int(C.Q4_PIPE_LOOPED_BLOCK_ATTNRES)
	mtlPipeLoopedQ4MatVecAdd    = int(C.Q4_PIPE_LOOPED_Q4_MATVEC_ADD)
	mtlPipeLoopedF32MatVecAdd   = int(C.Q4_PIPE_LOOPED_F32_MATVEC_ADD)
	mtlPipeLoopedLoRAApply      = int(C.Q4_PIPE_LOOPED_LORA_APPLY)
	mtlPipeLoopedMsgGate        = int(C.Q4_PIPE_LOOPED_MSG_GATE)
	mtlPipeLoopedConcatRMS      = int(C.Q4_PIPE_LOOPED_CONCAT_RMS)
	mtlPipeLoopedL2Clip         = int(C.Q4_PIPE_LOOPED_L2CLIP_SCALE)
	mtlPipeLoopedStaticSConv    = int(C.Q4_PIPE_LOOPED_STATIC_SCONV)
	mtlPipeLoopedDynSConv       = int(C.Q4_PIPE_LOOPED_DYN_SCONV)
	mtlPipeLoopedVRMSNorm       = int(C.Q4_PIPE_LOOPED_V_RMSNORM)
	mtlPipeLoopedKVStoreFP32    = int(C.Q4_PIPE_LOOPED_KV_STORE_FP32)
	mtlPipeLoopedKVStoreQ4      = int(C.Q4_PIPE_LOOPED_KV_STORE_Q4)
	mtlPipeLoopedAttnForward    = int(C.Q4_PIPE_LOOPED_ATTN_FORWARD)
	mtlPipeLoopedBiasedTopK     = int(C.Q4_PIPE_LOOPED_BIASED_TOPK)
	mtlPipeLoopedVecAdd         = int(C.Q4_PIPE_LOOPED_VEC_ADD)
	mtlPipeLoopedVecScaleAdd    = int(C.Q4_PIPE_LOOPED_VEC_SCALE_ADD)
	mtlPipeLoopedSoftcapVec     = int(C.Q4_PIPE_LOOPED_SOFTCAP_VEC)
	mtlPipeLoopedArgmax         = int(C.Q4_PIPE_LOOPED_ARGMAX)
	mtlPipeLoopedLoRAFwdBatch   = int(C.Q4_PIPE_LOOPED_LORA_FWD_BATCH)
	mtlPipeLoopedLoRABwdDA      = int(C.Q4_PIPE_LOOPED_LORA_BWD_DA)
	mtlPipeLoopedLoRABwdDB      = int(C.Q4_PIPE_LOOPED_LORA_BWD_DB)
	mtlPipeLoopedLoRABwdDX      = int(C.Q4_PIPE_LOOPED_LORA_BWD_DX)
	mtlPipeLoopedAdamW          = int(C.Q4_PIPE_LOOPED_ADAMW_UPDATE)
)

func metalDeltaNetWYPrefillEnabled() bool {
	return os.Getenv("EOS_DELTANET_WY_PREFILL") != "0"
}

func (m *RecurrentMoEResident) ensureDeltaWYScratchLocked(numChunks, valueHeads int) error {
	const wyHalfsPerHeadChunk = 17408
	wantWYBytes := numChunks * valueHeads * wyHalfsPerHeadChunk * 2
	wantMetaBytes := numChunks * valueHeads * 8
	if m.deltaWYBuf != nil && m.deltaWYBuf.bytes >= wantWYBytes && m.deltaWYMetaBuf != nil && m.deltaWYMetaBuf.bytes >= wantMetaBytes {
		return nil
	}
	if m.deltaWYBuf != nil {
		m.freeBufLocked(m.deltaWYBuf)
		m.deltaWYBuf = nil
	}
	if m.deltaWYMetaBuf != nil {
		m.freeBufLocked(m.deltaWYMetaBuf)
		m.deltaWYMetaBuf = nil
	}
	wyBuf, err := m.allocPrivateLocked(wantWYBytes, nil, false)
	if err != nil {
		return err
	}
	metaBuf, err := m.allocPrivateLocked(wantMetaBytes, nil, false)
	if err != nil {
		m.freeBufLocked(wyBuf)
		return err
	}
	m.deltaWYBuf = wyBuf
	m.deltaWYMetaBuf = metaBuf
	return nil
}

var (
	_ backend.ResidentExpertExecutor             = (*RecurrentMoEResident)(nil)
	_ backend.ResidentExpertBlockExecutor        = (*RecurrentMoEResident)(nil)
	_ backend.ResidentSharedExpertExecutor       = (*RecurrentMoEResident)(nil)
	_ backend.ResidentRouterPrefillExecutor      = (*RecurrentMoEResident)(nil)
	_ backend.DeltaNetPrefillExecutor            = (*RecurrentMoEResident)(nil)
	_ backend.ResidualMixExecutor                = (*RecurrentMoEResident)(nil)
	_ backend.IndexedAttentionExecutor           = (*RecurrentMoEResident)(nil)
	_ backend.DeltaNetDecodeExecutor             = (*RecurrentMoEResident)(nil)
	_ backend.DeltaNetZeroDecodeExecutor         = (*RecurrentMoEResident)(nil)
	_ backend.RecurrentMoERoutedDecodeExecutor   = (*RecurrentMoEResident)(nil)
	_ backend.RecurrentMoEGreedyReadoutExecutor  = (*RecurrentMoEResident)(nil)
	_ backend.RecurrentMoEBatchExecutor          = (*RecurrentMoEResident)(nil)
	_ backend.RecurrentMoECompactReadoutExecutor = (*RecurrentMoEResident)(nil)
	_ backend.RecurrentMoELoRAManager            = (*RecurrentMoEResident)(nil)
	_ backend.RecurrentMoESparseIndexerExecutor  = (*RecurrentMoEResident)(nil)
	_ backend.RecurrentMoEKVFormatExecutor       = (*RecurrentMoEResident)(nil)
	_ backend.RecurrentMoEMTPExecutor            = (*RecurrentMoEResident)(nil)
	_ backend.RecurrentMoEDFlashExecutor         = (*RecurrentMoEResident)(nil)
	_ backend.ResidentSoftcapExecutor            = (*RecurrentMoEResident)(nil)

	_ backend.DeltaNetDecodeSession              = (*metalRecurrentMoESession)(nil)
	_ backend.IndexedAttentionDecodeSession      = (*metalRecurrentMoESession)(nil)
	_ backend.RecurrentMoERoutedDecodeSession    = (*metalRecurrentMoESession)(nil)
	_ backend.RecurrentMoEGreedyReadoutSession   = (*metalRecurrentMoESession)(nil)
	_ backend.RecurrentMoEResidentPrefillSession = (*metalRecurrentMoESession)(nil)
	_ backend.RecurrentMoECloneableSession       = (*metalRecurrentMoESession)(nil)
	_ backend.RecurrentMoEAdapterSession         = (*metalRecurrentMoESession)(nil)
	_ backend.RecurrentMoEGrowableKVSession      = (*metalRecurrentMoESession)(nil)
	_ backend.RecurrentMoEDraftSession           = (*metalRecurrentMoESession)(nil)
	_ backend.RecurrentMoEMTPSession             = (*metalRecurrentMoESession)(nil)
	_ backend.RecurrentMoEDFlashSession          = (*metalRecurrentMoESession)(nil)
)

type mtlBuf struct {
	ptr     unsafe.Pointer
	bytes   int
	gpuAddr uint64
	shared  bool
}

type mtlMixLayer struct {
	down, up, norm, injection *mtlBuf
	epsilon                   float32
}

type mtlDeltaLayer struct {
	qkv, z, a, b, output *mtlBuf
	conv, aLog, dtBias   *mtlBuf
	norm                 *mtlBuf
	epsilon              float32
	siluGate             uint32
}

type mtlIndexedLayer struct {
	q, k, v, output    *mtlBuf
	queryNorm, keyNorm *mtlBuf
	idxQK              *mtlBuf // FP16 [(idxHeads+1)*idxWidth, hidden]
	idxQNorm, idxKNorm *mtlBuf // FP32 [idxWidth]
	epsilon            float32
}

type mtlPLELayer struct {
	key, value         *mtlBuf
	keyNorm, queryNorm *mtlBuf
	convNorm, conv     *mtlBuf
	ngram, kernel      int
	embedWidth         int
	epsilon            float32
}

type mtlSharedLayer struct {
	gate, up, down, score *mtlBuf
}

// RecurrentMoEResident implements the complete RecurrentMoE-35B-A3B resident GPU engine on Apple Silicon Metal 4:
// TQ3 Hadamard MoE, Q4 dense projections, BF16 shared experts & routers, ResidualMix, DeltaNet,
// IndexedAttention, PLE, GPU Top-64/online-softmax/SkipReadout/SelectedLogits, D2D Clone/CopyFrom,
// and 5.31 MiB BF16 Multi-LoRA.
type RecurrentMoEResident struct {
	mu      sync.Mutex
	ctx     *C.eos_mtl_recurrentMoE_ctx
	stats   RecurrentMoEMetalStats
	buffers []*mtlBuf
	closed  bool

	hidden      int
	expertWidth int
	sharedWidth int
	topK        int
	numLayers   int
	numExperts  int
	streams     int
	resRank     int
	packing     backend.ExpertPacking
	tq3Mode     uint32 // 0=Q4, 1=TQ3 FP32 norms, 2=TQ3 log8 norms
	gateBytes   int
	downBytes   int
	rotRounds   uint32

	// Weight banks
	banks       [][2]*mtlBuf // [layer][0=gate_up, 1=down]
	permBuf     *mtlBuf
	sign1Buf    *mtlBuf
	sign2Buf    *mtlBuf
	centroids   *mtlBuf
	mixLayers   [][2]mtlMixLayer
	readoutMix  mtlMixLayer
	shared      []mtlSharedLayer
	routers     []*mtlBuf
	deltaLayers []mtlDeltaLayer
	isDelta     []bool
	deltaShape  struct {
		keyHeads, valueHeads, keyWidth, valueWidth, convWidth int
	}
	idxLayers []mtlIndexedLayer
	idxShape  struct {
		heads, kvHeads, width, rotaryHalf, maxVisible int
		idxHeads, idxWidth, idxBlock, idxBudget       int
	}
	sparseIndexer    bool
	invFreq          []float64
	pleLayers        []mtlPLELayer
	pleOrder         []int
	vocabBuf         *mtlBuf
	vocabRows        int
	mtp              *mtlMTP
	pendingMTPAnchor *metalRecurrentMoESession
	dflash           *mtlDFlash
	pendingDFlash    *metalRecurrentMoESession

	// Shared scratch buffers (sized for maxBatch = 16)
	scratchReady     bool
	logitCap         int
	streamsBuf       *mtlBuf // [maxBatch, streams * hidden]
	normedBuf        *mtlBuf // [maxBatch, streams * hidden]
	mixLowBuf        *mtlBuf // [maxBatch, resRank]
	mixUpBuf         *mtlBuf // [maxBatch, streams * hidden]
	mixedBuf         *mtlBuf // [maxBatch, hidden]
	injGateBuf       *mtlBuf // [maxBatch, streams]
	deltaQKVBuf      *mtlBuf // [maxBatch, qkvRows]
	deltaConvBuf     *mtlBuf // [maxBatch, qkvRows]
	deltaWYBuf       *mtlBuf // [maxChunks, valueHeads, 17408] half (lazy)
	deltaWYMetaBuf   *mtlBuf // [maxChunks, valueHeads] float2 (lazy)
	deltaDotBuf      *mtlBuf // [maxBatch, keyHeads]
	deltaABuf        *mtlBuf // [maxBatch, valueHeads]
	deltaBBuf        *mtlBuf // [maxBatch, valueHeads]
	deltaDecBuf      *mtlBuf // [maxBatch, valueHeads]
	deltaBetaBuf     *mtlBuf // [maxBatch, valueHeads]
	deltaZBuf        *mtlBuf // [maxBatch, valueDim]
	deltaGateBuf     *mtlBuf // [maxBatch, valueDim]
	deltaOutBuf      *mtlBuf // [maxBatch, hidden]
	idxQBuf          *mtlBuf // [maxBatch, 2 * heads * width]
	idxKBuf          *mtlBuf // [maxBatch, kvHeads * width]
	idxVBuf          *mtlBuf // [maxBatch, kvHeads * width]
	idxAttnBuf       *mtlBuf // [maxBatch, heads * width]
	idxOutBuf        *mtlBuf // [maxBatch, hidden]
	idxSplitBuf      *mtlBuf // [128, heads, 260] float32 (Split-K FlashDecoding partials)
	idxQKOutBuf      *mtlBuf // [maxBatch, (idxHeads+1) * idxWidth]
	idxSelBlocksBuf  *mtlBuf // [maxBatch, idxBudgetBlocks] uint32
	idxTopKHistBuf   *mtlBuf // [maxBatch, 2048] uint32 (zero-initialized multi-TG Top-K histogram)
	idxTopKMetaBuf   *mtlBuf // [maxBatch, 8] uint32 (multi-TG Top-K meta counters)
	idxTopKCandBuf   *mtlBuf // [maxBatch, 65536] uint32 (lazy multi-TG Top-K candidate list)
	idxScoresBuf     *mtlBuf // [maxBatch, idxScoreCap] float32 (grown dynamically)
	idxScoreCap      int
	pleKeyBuf        *mtlBuf // [maxBatch, streams * hidden]
	pleQueryBuf      *mtlBuf // [maxBatch, streams * hidden]
	pleValBuf        *mtlBuf // [maxBatch, hidden]
	pleGatedBuf      *mtlBuf // [maxBatch, streams * hidden]
	routerScrBuf     *mtlBuf // [maxBatch, numExperts]
	routeIDsBuf      *mtlBuf // [maxBatch * topK] int32
	routeWBuf        *mtlBuf // [maxBatch * topK] float32
	sharedActBuf     *mtlBuf // [maxBatch, sharedWidth]
	sharedWBuf       *mtlBuf // [maxBatch] float32
	sharedOutBuf     *mtlBuf // [maxBatch, hidden]
	expInRotBuf      *mtlBuf // [maxBatch, hidden]
	expGateUpBuf     *mtlBuf // [maxBatch * topK, 2 * expertWidth]
	expActRotBuf     *mtlBuf // [maxBatch * topK, expertWidth]
	expPartBuf       *mtlBuf // [maxBatch * topK, hidden]
	expOutBuf        *mtlBuf // [maxBatch, hidden]
	tq3TilesBuf      *mtlBuf // [maxBatch * topK] TQ3SingleTile (8 bytes each)
	tq3PairTilesBuf  *mtlBuf // [maxBatch * topK] TQ3PairTile (12 bytes each)
	tq3MultiTilesBuf   *mtlBuf // [maxBatch * topK] TQ3MultiTile (40 bytes each, 3..8 slots)
	tq3Multi16TilesBuf *mtlBuf // [ceil(maxBatch * topK / 9)] TQ3Multi16Tile (72 bytes each, 9..16 slots)
	tq3IndirectBuf     *mtlBuf // 8 x MTLDispatchThreadgroupsIndirectArguments (96 bytes)
	packB2Buf        *mtlBuf // [maxCols/8, 4] half4 pre-packed B=2 activations
	logitsBuf        *mtlBuf // [logitCap, vocabRows]
	argmaxPart       *mtlBuf // [logitCap * 1280 * 3]
	topkPartBuf      *mtlBuf // [logitCap * 32 * 132]
	loraMidBuf       *mtlBuf // [maxBatch * 16]

	// Zero-copy Apple Silicon Shared buffers for host<->GPU staging & readback
	inputStage       *mtlBuf // [maxBatch, hidden]
	rotaryStage      *mtlBuf // [maxBatch, 2 * rotaryHalf]
	idxBlockRotStage *mtlBuf // [maxBatch, 2 * rotaryHalf]
	pleEmbStage      *mtlBuf // [len(pleOrder), maxBatch * pleEmbedWidth]
	posStage         *mtlBuf // [maxBatch] uint32
	statusStage      *mtlBuf // [2] int32 (router status)
	choicesStage     *mtlBuf // [maxBatch * 2] int32
	topkOutStage     *mtlBuf // [maxBatch * 132] uint32
	selCountsStage   *mtlBuf // [maxBatch] int32
	selIDsStage      *mtlBuf // [maxBatch * 64] int32
	selValsStage     *mtlBuf // [maxBatch * 64] float32
	loraTblStage     *mtlBuf // [16] uint64 (LoRA descriptor table gpuAddresses)
	ptrTablesStage   *mtlBuf // per-layer ptr tables [layers * 6 + pleCount] x 16 uint64

	kvFormat  backend.RecurrentMoEKVFormat
	fp16KV    bool
	fp16Delta bool

	gateSoftcap float32
	upSoftcap   float32
	looped      *mtlLoopedDeviceState

	// Reusable command-list staging slices (zero per-token heap allocations, 1 CGo call/step!)
	ops         []C.eos_mtl_recurrentMoE_op
	useRes      []unsafe.Pointer
	useWritable []C.int
	lastGPUMs   float64
}

func mtlErrFromC(cErr *C.char) error {
	if cErr == nil {
		return nil
	}
	defer C.free(unsafe.Pointer(cErr))
	return fmt.Errorf("Metal RecurrentMoE: %s", C.GoString(cErr))
}

func (m *RecurrentMoEResident) allocPrivateLocked(bytes int, data unsafe.Pointer, zeroInit bool) (*mtlBuf, error) {
	var cErr *C.char
	z := C.int(0)
	if zeroInit {
		z = 1
	}
	ptr := C.eos_mtl_recurrentMoE_alloc_private(m.ctx, C.size_t(bytes), data, z, &cErr)
	if ptr == nil {
		return nil, mtlErrFromC(cErr)
	}
	b := &mtlBuf{ptr: ptr, bytes: bytes, gpuAddr: uint64(C.eos_mtl_recurrentMoE_gpu_addr(ptr))}
	m.buffers = append(m.buffers, b)
	m.stats.TotalDeviceBufferBytes += uint64(bytes)
	return b, nil
}

func (m *RecurrentMoEResident) allocSharedLocked(bytes int, data unsafe.Pointer) (*mtlBuf, error) {
	var cErr *C.char
	ptr := C.eos_mtl_recurrentMoE_alloc_shared(m.ctx, C.size_t(bytes), data, &cErr)
	if ptr == nil {
		return nil, mtlErrFromC(cErr)
	}
	b := &mtlBuf{ptr: ptr, bytes: bytes, gpuAddr: uint64(C.eos_mtl_recurrentMoE_gpu_addr(ptr)), shared: true}
	m.buffers = append(m.buffers, b)
	m.stats.TotalDeviceBufferBytes += uint64(bytes)
	return b, nil
}

func (b *mtlBuf) f32Slice(n int) []float32 {
	return unsafe.Slice((*float32)(C.eos_mtl_recurrentMoE_contents(b.ptr)), n)
}
func (b *mtlBuf) u32Slice(n int) []uint32 {
	return unsafe.Slice((*uint32)(C.eos_mtl_recurrentMoE_contents(b.ptr)), n)
}
func (b *mtlBuf) i32Slice(n int) []int32 {
	return unsafe.Slice((*int32)(C.eos_mtl_recurrentMoE_contents(b.ptr)), n)
}
func (b *mtlBuf) u64Slice(n int) []uint64 {
	return unsafe.Slice((*uint64)(C.eos_mtl_recurrentMoE_contents(b.ptr)), n)
}
func (b *mtlBuf) u16Slice(n int) []uint16 {
	return unsafe.Slice((*uint16)(C.eos_mtl_recurrentMoE_contents(b.ptr)), n)
}

func (m *RecurrentMoEResident) addUseResLocked(b *mtlBuf, writable bool) {
	if b == nil {
		return
	}
	w := C.int(0)
	if writable {
		w = 1
	}
	m.useRes = append(m.useRes, b.ptr)
	m.useWritable = append(m.useWritable, w)
}

func (m *RecurrentMoEResident) blitMultiCopyLocked(srcs []*mtlBuf, srcOffs []int, dsts []*mtlBuf, dstOffs []int, sizes []int) error {
	if len(srcs) == 0 {
		return nil
	}
	sPtrs := make([]unsafe.Pointer, len(srcs))
	dPtrs := make([]unsafe.Pointer, len(dsts))
	sOff := make([]C.size_t, len(srcOffs))
	dOff := make([]C.size_t, len(dstOffs))
	sz := make([]C.size_t, len(sizes))
	for i := range srcs {
		sPtrs[i] = srcs[i].ptr
		dPtrs[i] = dsts[i].ptr
		sOff[i] = C.size_t(srcOffs[i])
		dOff[i] = C.size_t(dstOffs[i])
		sz[i] = C.size_t(sizes[i])
	}
	var cErr *C.char
	if C.eos_mtl_recurrentMoE_blit_multi(m.ctx, &sPtrs[0], &sOff[0], &dPtrs[0], &dOff[0], &sz[0], C.int(len(srcs)), &cErr) != 0 {
		return mtlErrFromC(cErr)
	}
	return nil
}

func (m *RecurrentMoEResident) freeBufLocked(b *mtlBuf) {
	if b == nil || b.ptr == nil {
		return
	}
	C.eos_mtl_recurrentMoE_free_buf(b.ptr)
	b.ptr = nil
	if m.stats.TotalDeviceBufferBytes >= uint64(b.bytes) {
		m.stats.TotalDeviceBufferBytes -= uint64(b.bytes)
	}
	for i, existing := range m.buffers {
		if existing == b {
			m.buffers[i] = m.buffers[len(m.buffers)-1]
			m.buffers = m.buffers[:len(m.buffers)-1]
			break
		}
	}
}

func (m *RecurrentMoEResident) uploadQ4Locked(w backend.Q4Projection, rows, cols int) (*mtlBuf, error) {
	if w.Rows != rows || w.Cols != cols || len(w.Codes) != rows*(cols/2) || len(w.Scales) != rows*(cols/64) {
		return nil, fmt.Errorf("invalid Metal Q4 projection shape (%dx%d), want (%dx%d)", w.Rows, w.Cols, rows, cols)
	}
	raw := make([]byte, len(w.Codes)+4*len(w.Scales))
	copy(raw, w.Codes)
	sDst := raw[len(w.Codes):]
	for i, s := range w.Scales {
		binary.LittleEndian.PutUint32(sDst[4*i:], math.Float32bits(s))
	}
	return m.allocPrivateLocked(len(raw), unsafe.Pointer(&raw[0]), false)
}

func (m *RecurrentMoEResident) uploadF32Locked(vals []float32) (*mtlBuf, error) {
	if len(vals) == 0 {
		return m.allocPrivateLocked(16, nil, true)
	}
	return m.allocPrivateLocked(4*len(vals), unsafe.Pointer(&vals[0]), false)
}

func mtlFloat32ToFP16(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xff) - 127
	frac := bits & 0x7fffff
	if exp == 128 {
		if frac != 0 {
			return sign | 0x7e00
		}
		return sign | 0x7c00
	}
	if exp > 15 {
		return sign | 0x7c00
	}
	if exp < -14 {
		if exp < -25 {
			return sign
		}
		mant := frac | 0x800000
		shift := uint(-exp - 1)
		round := uint32(1) << (shift - 1)
		sticky := mant & (round - 1)
		res := mant >> shift
		if (mant&round) != 0 && (sticky != 0 || (res&1) != 0) {
			res++
		}
		return sign | uint16(res)
	}
	round := uint32(0x1000)
	sticky := frac & 0xfff
	res := frac >> 13
	if (frac&round) != 0 && (sticky != 0 || (res&1) != 0) {
		res++
		if res == 0x400 {
			res = 0
			exp++
			if exp > 15 {
				return sign | 0x7c00
			}
		}
	}
	return sign | uint16((exp+15)<<10) | uint16(res)
}

func mtlKVMode(format backend.RecurrentMoEKVFormat) uint32 {
	switch format {
	case backend.RecurrentMoEKVFP16:
		return 1
	case backend.RecurrentMoEKVQ8:
		return 2
	case backend.RecurrentMoEKVQ4:
		return 3
	default:
		return 0
	}
}

func (m *RecurrentMoEResident) uploadFP16FromF32Locked(vals []float32) (*mtlBuf, error) {
	if len(vals) == 0 {
		return m.allocPrivateLocked(16, nil, true)
	}
	raw := make([]uint16, len(vals))
	for i, v := range vals {
		raw[i] = mtlFloat32ToFP16(v)
	}
	return m.allocPrivateLocked(2*len(raw), unsafe.Pointer(&raw[0]), false)
}

func (m *RecurrentMoEResident) uploadBytesLocked(data []byte) (*mtlBuf, error) {
	if len(data) == 0 {
		return m.allocPrivateLocked(16, nil, true)
	}
	return m.allocPrivateLocked(len(data), unsafe.Pointer(&data[0]), false)
}

// NewRecurrentMoEResident creates a resident Metal 4 RecurrentMoE-35B-A3B engine on Apple Silicon.
func NewRecurrentMoEResident(ctx context.Context, hidden, width, topK, layers, experts int,
	packing backend.ExpertPacking, spec turboquant.QuantizerSpec, read backend.ExpertBankReader, tqNormBytes int) (_ *RecurrentMoEResident, setupErr error) {
	if _, err := backend.ParseExpertPacking(string(packing)); err != nil {
		return nil, err
	}
	if read == nil || layers < 1 || experts < topK || experts > 65536 || hidden%packing.GroupSize() != 0 || width%packing.GroupSize() != 0 {
		return nil, fmt.Errorf("invalid Metal RecurrentMoE resident expert bank geometry")
	}
	src := C.CString(recurrentMoEResidentMetalSource)
	defer C.free(unsafe.Pointer(src))
	srcMoE := C.CString(recurrentMoEResidentMetalMoESource)
	defer C.free(unsafe.Pointer(srcMoE))
	var cErr *C.char
	mctx := C.eos_mtl_recurrentMoE_create(src, srcMoE, &cErr)
	if mctx == nil {
		return nil, mtlErrFromC(cErr)
	}
	m := &RecurrentMoEResident{
		ctx:         mctx,
		hidden:      hidden,
		expertWidth: width,
		topK:        topK,
		numLayers:   layers,
		numExperts:  experts,
		packing:     packing,
		gateBytes:   packing.MatrixBytes(2*width, hidden),
		downBytes:   packing.MatrixBytes(hidden, width),
		banks:       make([][2]*mtlBuf, layers),
		mixLayers:   make([][2]mtlMixLayer, layers),
		shared:      make([]mtlSharedLayer, layers),
		routers:     make([]*mtlBuf, layers),
		deltaLayers: make([]mtlDeltaLayer, layers),
		isDelta:     make([]bool, layers),
		idxLayers:   make([]mtlIndexedLayer, layers),
		pleLayers:   make([]mtlPLELayer, layers),
	}
	m.stats.Device = C.GoString(&mctx.device_name[0])
	defer func() {
		if setupErr != nil {
			_ = m.Close()
		}
	}()

	if packing == backend.ExpertTQ3 {
		if err := m.setRotationLocked(spec); err != nil {
			return nil, err
		}
		m.stats.TQ3NormBytes = 4
		if tqNormBytes == 1 {
			m.gateBytes = mtlTQ3CompactBytes(2*width, hidden)
			m.downBytes = mtlTQ3CompactBytes(hidden, width)
			m.tq3Mode = 2
			m.stats.TQ3NormBytes = 1
		}
	}

	gateOrig := packing.MatrixBytes(2*width, hidden)
	downOrig := packing.MatrixBytes(hidden, width)
	for l := range layers {
		for col, stride := range []int{gateOrig, downOrig} {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			data, err := read(l, col == 1)
			if err != nil {
				return nil, fmt.Errorf("read Metal expert bank layer %d: %w", l, err)
			}
			if len(data) != stride*experts {
				return nil, fmt.Errorf("Metal expert bank layer %d part %d len=%d, want %d", l, col, len(data), stride*experts)
			}
			if m.tq3Mode == 2 {
				rows, cols := 2*width, hidden
				if col == 1 {
					rows, cols = hidden, width
				}
				data, err = mtlCompactTQ3Bank(data, experts, rows, cols)
				if err != nil {
					return nil, err
				}
			} else if m.tq3Mode == 1 {
				rows, cols := 2*width, hidden
				if col == 1 {
					rows, cols = hidden, width
				}
				data = mtlRepackTQ3Bank(data, experts, rows, cols)
			}
			buf, err := m.uploadBytesLocked(data)
			if err != nil {
				return nil, err
			}
			m.banks[l][col] = buf
			m.stats.ResidentExpertBytes += uint64(len(data))
			m.stats.StartupExpertBytes += uint64(len(data))
		}
	}

	m.kvFormat = backend.RecurrentMoEKVFP32
	switch strings.ToLower(strings.TrimSpace(os.Getenv("EOS_RECURRENT_MOE_FP16_STATE"))) {
	case "kv":
		m.fp16KV = true
		m.kvFormat = backend.RecurrentMoEKVFP16
	case "delta":
		m.fp16Delta = true
	case "all", "1", "true":
		m.fp16KV = true
		m.fp16Delta = true
		m.kvFormat = backend.RecurrentMoEKVFP16
	}
	if envKV := strings.TrimSpace(os.Getenv("EOS_RECURRENT_MOE_KV_FORMAT")); envKV != "" {
		if parsed, err := backend.ParseRecurrentMoEKVFormat(envKV); err == nil {
			m.kvFormat = parsed
			m.fp16KV = (parsed == backend.RecurrentMoEKVFP16)
		}
	}
	m.stats.FP16KV = m.fp16KV
	m.stats.FP16Delta = m.fp16Delta
	m.stats.KVFormat = string(m.kvFormat)
	return m, nil
}

func mtlTQ3CompactBytes(rows, cols int) int {
	return rows * (cols*3/8 + cols/backend.RoutedTQ3GroupSize)
}

func mtlRepackTQ3RowPlanes(dst, src []byte, rows, cols int) {
	subGroups := cols / 32
	rowBytes := cols * 3 / 8
	p1Off := subGroups * 4
	p2Off := subGroups * 8
	for r := range rows {
		sr := src[r*rowBytes : (r+1)*rowBytes]
		dr := dst[r*rowBytes : (r+1)*rowBytes]
		for s := range subGroups {
			so := s * 12
			do := s * 4
			copy(dr[do:do+4], sr[so:so+4])
			copy(dr[p1Off+do:p1Off+do+4], sr[so+4:so+8])
			copy(dr[p2Off+do:p2Off+do+4], sr[so+8:so+12])
		}
	}
}

func mtlRepackTQ3Bank(data []byte, experts, rows, cols int) []byte {
	stride := backend.ExpertTQ3.MatrixBytes(rows, cols)
	codes := rows * cols * 3 / 8
	out := make([]byte, len(data))
	repackExpert := func(id int) {
		src := data[id*stride : (id+1)*stride]
		dst := out[id*stride : (id+1)*stride]
		mtlRepackTQ3RowPlanes(dst[:codes], src[:codes], rows, cols)
		copy(dst[codes:], src[codes:])
	}
	workers := min(runtime.GOMAXPROCS(0), experts)
	if workers <= 1 || experts < 8 {
		for id := range experts {
			repackExpert(id)
		}
		return out
	}
	var wg sync.WaitGroup
	for w := range workers {
		start := w * experts / workers
		end := (w + 1) * experts / workers
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			for id := start; id < end; id++ {
				repackExpert(id)
			}
		}(start, end)
	}
	wg.Wait()
	return out
}

func mtlCompactTQ3Bank(data []byte, experts, rows, cols int) ([]byte, error) {
	oldStride := backend.ExpertTQ3.MatrixBytes(rows, cols)
	newStride := mtlTQ3CompactBytes(rows, cols)
	codes := rows * cols * 3 / 8
	out := make([]byte, experts*newStride)
	minNorm, maxNorm := math.Exp2(-16), math.Exp2(15.75)
	compactExpert := func(id int) error {
		src := data[id*oldStride : (id+1)*oldStride]
		dst := out[id*newStride : (id+1)*newStride]
		mtlRepackTQ3RowPlanes(dst[:codes], src[:codes], rows, cols)
		for i := range newStride - codes {
			norm := float64(math.Float32frombits(binary.LittleEndian.Uint32(src[codes+i*4:])))
			if norm == 0 {
				continue
			}
			if norm < minNorm || norm > maxNorm || math.IsNaN(norm) {
				return fmt.Errorf("expert %d norm %g outside log8 range", id, norm)
			}
			dst[codes+i] = byte(int(math.Round(math.Log2(norm)*8)) + 129)
		}
		return nil
	}
	workers := min(runtime.GOMAXPROCS(0), experts)
	if workers <= 1 || experts < 8 {
		for id := range experts {
			if err := compactExpert(id); err != nil {
				return nil, err
			}
		}
		return out, nil
	}
	errs := make([]error, workers)
	var wg sync.WaitGroup
	for w := range workers {
		start := w * experts / workers
		end := (w + 1) * experts / workers
		wg.Add(1)
		go func(w, start, end int) {
			defer wg.Done()
			for id := start; id < end; id++ {
				if err := compactExpert(id); err != nil {
					errs[w] = err
					return
				}
			}
		}(w, start, end)
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

func (m *RecurrentMoEResident) setRotationLocked(spec turboquant.QuantizerSpec) error {
	const dim = backend.RoutedTQ3GroupSize
	if spec.Dim != dim || spec.BitWidth != 3 || len(spec.Centroids) != 8 || len(spec.Rounds) < 1 {
		return fmt.Errorf("invalid TQ3 rotation spec")
	}
	var perm []int32
	var s1, s2 []float32
	for _, rnd := range spec.Rounds {
		for _, p := range rnd.Perm {
			perm = append(perm, int32(p))
		}
		s1 = append(s1, rnd.Signs1...)
		s2 = append(s2, rnd.Signs2...)
	}
	cents := append([]float32(nil), spec.Centroids...)
	cents = append(cents, 0)
	for i := 1; i < 256; i++ {
		cents = append(cents, float32(math.Exp2(float64(i-129)/8)))
	}
	// Append exact FP16-safe scaled odd-polynomial coefficients [hp0, hp1, hp2, hp3, isSym] at offset 264:
	// With s = (idx - 3.5) * 0.25 in {-0.875..-0.125, +0.125..+0.875}, s and s^2 are exact in FP16
	// and c[idx] == s*(hp0 + s^2*(hp1 + s^2*(hp2 + s^2*hp3))) runs at 2x FP16 ALU rate on Apple GPU!
	var poly [5]float32
	s0, s1v, s2v, s3v := 0.125, 0.375, 0.625, 0.875
	u0, u1, u2, u3 := s0*s0, s1v*s1v, s2v*s2v, s3v*s3v
	y0 := float64(spec.Centroids[4]) / s0
	y1 := float64(spec.Centroids[5]) / s1v
	y2 := float64(spec.Centroids[6]) / s2v
	y3 := float64(spec.Centroids[7]) / s3v
	d1 := (y1 - y0) / (u1 - u0)
	d1b := (y2 - y1) / (u2 - u1)
	d1c := (y3 - y2) / (u3 - u2)
	d2 := (d1b - d1) / (u2 - u0)
	d2b := (d1c - d1b) / (u3 - u1)
	d3 := (d2b - d2) / (u3 - u0)
	p3 := d3
	p2 := d2 - d3*(u0+u1+u2)
	p1 := d1 - d2*(u0+u1) + d3*(u0*u1+u0*u2+u1*u2)
	p0 := y0 - d1*u0 + d2*(u0*u1) - d3*(u0*u1*u2)
	symOK := true
	for idx := range 8 {
		sv := (float64(idx) - 3.5) * 0.25
		s2x := sv * sv
		got := float32(sv * (p0 + s2x*(p1+s2x*(p2+s2x*p3))))
		if math.Abs(float64(got-spec.Centroids[idx])) > 1e-5 {
			symOK = false
			break
		}
	}
	if symOK {
		poly = [5]float32{float32(p0), float32(p1), float32(p2), float32(p3), 1.0}
	}
	cents = append(cents, poly[:]...)
	// Pad to offset 272 (16-byte aligned) and append 64-entry half2 pair LUT:
	// lut64[c0 | (c1<<3)] = half2(centroids[c0], centroids[c1]) -> 256 bytes total (4 L1 cache lines)!
	for len(cents) < 272 {
		cents = append(cents, 0)
	}
	for c1 := range 8 {
		h1 := mtlFloat32ToFP16(spec.Centroids[c1])
		for c0 := range 8 {
			h0 := mtlFloat32ToFP16(spec.Centroids[c0])
			cents = append(cents, math.Float32frombits(uint32(h0)|(uint32(h1)<<16)))
		}
	}
	var err error
	if m.permBuf, err = m.allocPrivateLocked(4*len(perm), unsafe.Pointer(&perm[0]), false); err != nil {
		return err
	}
	if m.sign1Buf, err = m.uploadF32Locked(s1); err != nil {
		return err
	}
	if m.sign2Buf, err = m.uploadF32Locked(s2); err != nil {
		return err
	}
	if m.centroids, err = m.uploadF32Locked(cents); err != nil {
		return err
	}
	m.rotRounds = uint32(len(spec.Rounds))
	m.tq3Mode = 1
	return nil
}

func (m *RecurrentMoEResident) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return nil
	}
	m.closed = true
	m.looped = nil
	for _, b := range m.buffers {
		if b != nil && b.ptr != nil {
			C.eos_mtl_recurrentMoE_free_buf(b.ptr)
			b.ptr = nil
		}
	}
	m.buffers = nil
	if m.ctx != nil {
		C.eos_mtl_recurrentMoE_close(m.ctx)
		m.ctx = nil
	}
	return nil
}

func (m *RecurrentMoEResident) Stats() RecurrentMoEMetalStats {
	m.mu.Lock()
	defer m.mu.Unlock()
	stats := m.stats
	if m.ctx != nil {
		stats.DeviceAllocatedBytes = uint64(C.eos_mtl_recurrentMoE_current_allocated_size(m.ctx))
		stats.RecommendedWorkingSetBytes = uint64(m.ctx.recommended_working_set)
	}
	return stats
}

func (m *RecurrentMoEResident) SetFP16State(kv, delta bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.fp16Delta = delta
	m.stats.FP16Delta = delta
	if m.kvFormat == "" || m.kvFormat == backend.RecurrentMoEKVFP32 || m.kvFormat == backend.RecurrentMoEKVFP16 {
		m.fp16KV = kv
		if kv {
			m.kvFormat = backend.RecurrentMoEKVFP16
		} else {
			m.kvFormat = backend.RecurrentMoEKVFP32
		}
		m.stats.FP16KV = m.fp16KV
		m.stats.KVFormat = string(m.kvFormat)
	}
}

func (m *RecurrentMoEResident) SetKVFormat(format backend.RecurrentMoEKVFormat) error {
	parsed, err := backend.ParseRecurrentMoEKVFormat(string(format))
	if err != nil {
		return err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.kvFormat = parsed
	m.fp16KV = (parsed == backend.RecurrentMoEKVFP16)
	m.stats.FP16KV = m.fp16KV
	m.stats.KVFormat = string(parsed)
	return nil
}

func (m *RecurrentMoEResident) KVFormat() backend.RecurrentMoEKVFormat {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.kvFormat == "" {
		return backend.RecurrentMoEKVFP32
	}
	return m.kvFormat
}

func (m *RecurrentMoEResident) SupportsSparseIndexer() bool { return true }

// SetSoftcaps sets SwiGLU softcap values.
func (m *RecurrentMoEResident) SetSoftcaps(gateSoftcap, upSoftcap float32) error {
	if gateSoftcap < 0 || upSoftcap < 0 {
		return fmt.Errorf("Metal SwiGLU softcaps must be non-negative")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.gateSoftcap = gateSoftcap
	m.upSoftcap = upSoftcap
	return nil
}

// compileLoopedPipelinesLocked lazily compiles looped pipelines.
func (m *RecurrentMoEResident) compileLoopedPipelinesLocked() error {
	if m.ctx == nil {
		return fmt.Errorf("Metal RecurrentMoE resident workspace is closed")
	}
	src := C.CString(loopedMetalSource)
	defer C.free(unsafe.Pointer(src))
	var cErr *C.char
	if C.eos_mtl_recurrentMoE_compile_looped(m.ctx, src, &cErr) != 0 {
		return mtlErrFromC(cErr)
	}
	return nil
}
func (m *RecurrentMoEResident) EnableTQ3PrefillWithTile(_, _ int) error { return nil }
func (m *RecurrentMoEResident) EnableRoutedDecodeGraph() error          { return nil }
func (m *RecurrentMoEResident) MaxResidentBatch() int                   { return metalRecurrentMoEMaxBatch }
func (m *RecurrentMoEResident) SupportsCompactReadout() bool            { return true }

// Weight loaders matching runtime/backend interfaces.
func (m *RecurrentMoEResident) LoadResidualMix(layer int, mlp bool, w backend.ResidualMixWeights) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed || layer < 0 || layer >= m.numLayers {
		return fmt.Errorf("invalid Metal ResidualMix layer %d", layer)
	}
	width := w.Streams * m.hidden
	if len(w.Norm) != width || len(w.Injection) != w.Streams*width {
		return fmt.Errorf("invalid Metal ResidualMix vectors")
	}
	if m.streams == 0 {
		m.streams = w.Streams
		m.resRank = w.Down.Rows
	}
	down, err := m.uploadQ4Locked(w.Down, m.resRank, width)
	if err != nil {
		return err
	}
	up, err := m.uploadQ4Locked(w.Up, width, m.resRank)
	if err != nil {
		return err
	}
	norm, err := m.uploadF32Locked(w.Norm)
	if err != nil {
		return err
	}
	inj, err := m.uploadF32Locked(w.Injection)
	if err != nil {
		return err
	}
	slot := 0
	if mlp {
		slot = 1
	}
	m.mixLayers[layer][slot] = mtlMixLayer{down: down, up: up, norm: norm, injection: inj, epsilon: w.Epsilon}
	return nil
}

func (m *RecurrentMoEResident) LoadGreedyReadout(w backend.ResidualMixWeights) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	width := w.Streams * m.hidden
	if len(w.Norm) != width {
		return fmt.Errorf("invalid Metal greedy readout norm")
	}
	down, err := m.uploadQ4Locked(w.Down, w.Down.Rows, width)
	if err != nil {
		return err
	}
	up, err := m.uploadQ4Locked(w.Up, width, w.Down.Rows)
	if err != nil {
		return err
	}
	norm, err := m.uploadF32Locked(w.Norm)
	if err != nil {
		return err
	}
	m.readoutMix = mtlMixLayer{down: down, up: up, norm: norm, epsilon: w.Epsilon}
	return nil
}

func (m *RecurrentMoEResident) LoadSharedExpertBF16(layer int, w backend.SharedExpertBF16Weights) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed || layer < 0 || layer >= m.numLayers {
		return fmt.Errorf("invalid Metal shared expert layer %d", layer)
	}
	m.sharedWidth = w.Width
	gate, err := m.uploadBytesLocked(w.Gate)
	if err != nil {
		return err
	}
	up, err := m.uploadBytesLocked(w.Up)
	if err != nil {
		return err
	}
	down, err := m.uploadBytesLocked(w.Down)
	if err != nil {
		return err
	}
	score, err := m.uploadBytesLocked(w.Score)
	if err != nil {
		return err
	}
	m.shared[layer] = mtlSharedLayer{gate: gate, up: up, down: down, score: score}
	return nil
}

func (m *RecurrentMoEResident) LoadPrefillRouterBF16(layer int, weights []byte) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed || layer < 0 || layer >= m.numLayers || len(weights) != 2*m.numExperts*m.hidden {
		return fmt.Errorf("invalid Metal router BF16 payload")
	}
	buf, err := m.uploadBytesLocked(weights)
	if err != nil {
		return err
	}
	m.routers[layer] = buf
	return nil
}

func (m *RecurrentMoEResident) LoadDeltaNetPrefillLayer(layer int, w backend.DeltaNetPrefillWeights) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed || layer < 0 || layer >= m.numLayers {
		return fmt.Errorf("invalid Metal DeltaNet layer %d", layer)
	}
	qkvRows := (2*w.KeyHeads + w.ValueHeads) * w.KeyWidth
	valDim := w.ValueHeads * w.ValueWidth
	qkv, err := m.uploadQ4Locked(w.QKV, qkvRows, m.hidden)
	if err != nil {
		return err
	}
	z, err := m.uploadQ4Locked(w.Z, valDim, m.hidden)
	if err != nil {
		return err
	}
	a, err := m.uploadQ4Locked(w.A, w.ValueHeads, m.hidden)
	if err != nil {
		return err
	}
	b, err := m.uploadQ4Locked(w.B, w.ValueHeads, m.hidden)
	if err != nil {
		return err
	}
	out, err := m.uploadQ4Locked(w.Output, m.hidden, valDim)
	if err != nil {
		return err
	}
	conv, err := m.uploadF32Locked(w.Convolution)
	if err != nil {
		return err
	}
	aLog, err := m.uploadF32Locked(w.DecayLog)
	if err != nil {
		return err
	}
	dtBias, err := m.uploadF32Locked(w.TimeBias)
	if err != nil {
		return err
	}
	norm, err := m.uploadF32Locked(w.Norm)
	if err != nil {
		return err
	}
	silu := uint32(0)
	if w.SiLUOutputGate {
		silu = 1
	}
	m.deltaShape.keyHeads = w.KeyHeads
	m.deltaShape.valueHeads = w.ValueHeads
	m.deltaShape.keyWidth = w.KeyWidth
	m.deltaShape.valueWidth = w.ValueWidth
	m.deltaShape.convWidth = w.ConvolutionWidth
	m.deltaLayers[layer] = mtlDeltaLayer{
		qkv: qkv, z: z, a: a, b: b, output: out,
		conv: conv, aLog: aLog, dtBias: dtBias, norm: norm,
		epsilon: w.Epsilon, siluGate: silu,
	}
	m.isDelta[layer] = true
	return nil
}

func (m *RecurrentMoEResident) LoadIndexedAttention(layer int, w backend.IndexedAttentionWeights) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed || layer < 0 || layer >= m.numLayers {
		return fmt.Errorf("invalid Metal IndexedAttention layer %d", layer)
	}
	qRows := 2 * w.Heads * w.Width
	kvRows := w.KVHeads * w.Width
	outCols := w.Heads * w.Width
	q, err := m.uploadQ4Locked(w.Q, qRows, m.hidden)
	if err != nil {
		return err
	}
	k, err := m.uploadQ4Locked(w.K, kvRows, m.hidden)
	if err != nil {
		return err
	}
	v, err := m.uploadQ4Locked(w.V, kvRows, m.hidden)
	if err != nil {
		return err
	}
	out, err := m.uploadQ4Locked(w.Output, m.hidden, outCols)
	if err != nil {
		return err
	}
	qn, err := m.uploadF32Locked(w.QueryNorm)
	if err != nil {
		return err
	}
	kn, err := m.uploadF32Locked(w.KeyNorm)
	if err != nil {
		return err
	}
	var idxQK, idxQN, idxKN *mtlBuf
	if len(w.IndexQK) > 0 && w.IndexHeads > 0 && w.IndexWidth > 0 && w.IndexBlock > 0 && w.IndexBudget >= w.IndexBlock && w.IndexBudget%w.IndexBlock == 0 {
		wantQK := (w.IndexHeads + 1) * w.IndexWidth * m.hidden
		if len(w.IndexQK) != wantQK || len(w.IndexQueryNorm) != w.IndexWidth || len(w.IndexKeyNorm) != w.IndexWidth {
			return fmt.Errorf("invalid Metal sparse indexer shape layer %d (qk=%d want %d)", layer, len(w.IndexQK), wantQK)
		}
		if idxQK, err = m.uploadFP16FromF32Locked(w.IndexQK); err != nil {
			return err
		}
		if idxQN, err = m.uploadF32Locked(w.IndexQueryNorm); err != nil {
			return err
		}
		if idxKN, err = m.uploadF32Locked(w.IndexKeyNorm); err != nil {
			return err
		}
		m.idxShape.idxHeads = w.IndexHeads
		m.idxShape.idxWidth = w.IndexWidth
		m.idxShape.idxBlock = w.IndexBlock
		m.idxShape.idxBudget = w.IndexBudget
		if len(w.RotaryInvFreq) > 0 && len(m.invFreq) == 0 {
			m.invFreq = append([]float64(nil), w.RotaryInvFreq...)
		}
		m.sparseIndexer = true
		m.stats.SparseIndexer = true
	}
	m.idxShape.heads = w.Heads
	m.idxShape.kvHeads = w.KVHeads
	m.idxShape.width = w.Width
	m.idxShape.rotaryHalf = w.RotaryHalf
	m.idxShape.maxVisible = w.MaxVisible
	m.idxLayers[layer] = mtlIndexedLayer{
		q: q, k: k, v: v, output: out, queryNorm: qn, keyNorm: kn,
		idxQK: idxQK, idxQNorm: idxQN, idxKNorm: idxKN, epsilon: w.Epsilon,
	}
	m.isDelta[layer] = false
	return nil
}

func (m *RecurrentMoEResident) LoadDecodePLE(layer int, w backend.RecurrentMoEDecodePLEWeights) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed || layer < 0 || layer >= m.numLayers {
		return fmt.Errorf("invalid Metal PLE layer %d", layer)
	}
	width := m.streams * m.hidden
	key, err := m.uploadQ4Locked(w.Key, width, w.Key.Cols)
	if err != nil {
		return err
	}
	val, err := m.uploadQ4Locked(w.Value, m.hidden, w.Value.Cols)
	if err != nil {
		return err
	}
	kn, err := m.uploadF32Locked(w.KeyNorm)
	if err != nil {
		return err
	}
	qn, err := m.uploadF32Locked(w.QueryNorm)
	if err != nil {
		return err
	}
	cn, err := m.uploadF32Locked(w.ConvNorm)
	if err != nil {
		return err
	}
	conv, err := m.uploadF32Locked(w.Conv)
	if err != nil {
		return err
	}
	m.pleLayers[layer] = mtlPLELayer{
		key: key, value: val, keyNorm: kn, queryNorm: qn, convNorm: cn, conv: conv,
		ngram: w.NGram, kernel: w.Kernel, embedWidth: w.Key.Cols, epsilon: w.Epsilon,
	}
	m.pleOrder = append(m.pleOrder, layer)
	return nil
}

func (m *RecurrentMoEResident) LoadQ4VocabHead(rows, cols int, codes []byte, scales []float32) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	buf, err := m.uploadQ4Locked(backend.Q4Projection{Rows: rows, Cols: cols, Codes: codes, Scales: scales}, rows, cols)
	if err != nil {
		return err
	}
	m.vocabBuf = buf
	m.vocabRows = rows
	m.stats.ResidentVocabHeadBytes = uint64(buf.bytes)
	return nil
}

func (m *RecurrentMoEResident) ensureScratchLocked() error {
	if m.scratchReady {
		return nil
	}
	const maxB = metalRecurrentMoEMaxBatch
	const maxP = metalRecurrentMoEMaxPrefill
	width := m.streams * m.hidden
	qkvRows := (2*m.deltaShape.keyHeads + m.deltaShape.valueHeads) * m.deltaShape.keyWidth
	valDim := m.deltaShape.valueHeads * m.deltaShape.valueWidth
	attnOut := m.idxShape.heads * m.idxShape.width
	kvDim := m.idxShape.kvHeads * m.idxShape.width

	allocP := func(dst **mtlBuf, floats int) error {
		b, err := m.allocPrivateLocked(4*max(floats, 4), nil, false)
		if err != nil {
			return err
		}
		*dst = b
		return nil
	}
	allocS := func(dst **mtlBuf, bytes int) error {
		b, err := m.allocSharedLocked(max(bytes, 16), nil)
		if err != nil {
			return err
		}
		*dst = b
		return nil
	}

	m.logitCap = maxB
	for _, fn := range []func() error{
		func() error { return allocP(&m.streamsBuf, maxP*width) },
		func() error { return allocP(&m.normedBuf, maxP*width) },
		func() error { return allocP(&m.mixLowBuf, maxP*m.resRank) },
		func() error { return allocP(&m.mixUpBuf, maxP*width) },
		func() error { return allocP(&m.mixedBuf, maxP*m.hidden) },
		func() error { return allocP(&m.injGateBuf, maxP*m.streams) },
		func() error { return allocP(&m.deltaQKVBuf, maxP*qkvRows) },
		func() error { return allocP(&m.deltaConvBuf, maxP*qkvRows) },
		func() error { return allocP(&m.deltaDotBuf, maxP*max(1, m.deltaShape.keyHeads)) },
		func() error { return allocP(&m.deltaABuf, maxP*max(1, m.deltaShape.valueHeads)) },
		func() error { return allocP(&m.deltaBBuf, maxP*max(1, m.deltaShape.valueHeads)) },
		func() error { return allocP(&m.deltaDecBuf, maxP*max(1, m.deltaShape.valueHeads)) },
		func() error { return allocP(&m.deltaBetaBuf, maxP*max(1, m.deltaShape.valueHeads)) },
		func() error { return allocP(&m.deltaZBuf, maxP*max(1, valDim)) },
		func() error { return allocP(&m.deltaGateBuf, maxP*max(1, valDim)) },
		func() error { return allocP(&m.deltaOutBuf, maxP*m.hidden) },
		func() error { return allocP(&m.idxQBuf, maxP*max(1, 2*attnOut)) },
		func() error { return allocP(&m.idxKBuf, maxP*max(1, kvDim)) },
		func() error { return allocP(&m.idxVBuf, maxP*max(1, kvDim)) },
		func() error { return allocP(&m.idxAttnBuf, maxP*max(1, attnOut)) },
		func() error { return allocP(&m.idxOutBuf, maxP*m.hidden) },
		func() error { return allocP(&m.idxSplitBuf, 128*max(1, m.idxShape.heads)*260) },
		func() error {
			idxQKSize := max(1, (m.idxShape.idxHeads+1)*m.idxShape.idxWidth)
			return allocP(&m.idxQKOutBuf, maxP*idxQKSize)
		},
		func() error {
			budgetBlocks := 1
			if m.idxShape.idxBlock > 0 && m.idxShape.idxBudget >= m.idxShape.idxBlock {
				budgetBlocks = m.idxShape.idxBudget / m.idxShape.idxBlock
			}
			return allocP(&m.idxSelBlocksBuf, maxP*budgetBlocks)
		},
		func() error {
			b, err := m.allocPrivateLocked(4*maxP*2048, nil, true)
			if err != nil {
				return err
			}
			m.idxTopKHistBuf = b
			return nil
		},
		func() error {
			b, err := m.allocPrivateLocked(4*maxP*8, nil, true)
			if err != nil {
				return err
			}
			m.idxTopKMetaBuf = b
			return nil
		},
		func() error { return allocP(&m.pleKeyBuf, maxP*width) },
		func() error { return allocP(&m.pleQueryBuf, maxP*width) },
		func() error { return allocP(&m.pleValBuf, maxP*m.hidden) },
		func() error { return allocP(&m.pleGatedBuf, maxP*width) },
		func() error { return allocP(&m.routerScrBuf, maxP*m.numExperts) },
		func() error { return allocP(&m.routeIDsBuf, maxP*m.topK) },
		func() error { return allocP(&m.routeWBuf, maxP*m.topK) },
		func() error { return allocP(&m.sharedActBuf, maxP*max(1, m.sharedWidth)) },
		func() error { return allocP(&m.sharedWBuf, maxP) },
		func() error { return allocP(&m.sharedOutBuf, maxP*m.hidden) },
		func() error { return allocP(&m.expInRotBuf, maxP*m.hidden) },
		func() error { return allocP(&m.expGateUpBuf, maxP*m.topK*2*m.expertWidth) },
		func() error { return allocP(&m.expActRotBuf, maxP*m.topK*m.expertWidth) },
		func() error { return allocP(&m.expPartBuf, maxP*m.topK*m.hidden) },
		func() error { return allocP(&m.expOutBuf, maxP*m.hidden) },
		func() error { return allocP(&m.tq3TilesBuf, maxP*m.topK*2) },
		func() error { return allocP(&m.tq3PairTilesBuf, maxP*m.topK*3) },
		func() error { return allocP(&m.tq3MultiTilesBuf, maxP*m.topK*10) },
		func() error { return allocP(&m.tq3Multi16TilesBuf, max(16, (maxP*m.topK+8)/9)*18) },
		func() error { return allocP(&m.tq3IndirectBuf, 24) },
		func() error { return allocP(&m.packB2Buf, 4*max(width, max(valDim, attnOut))) },
		func() error { return allocS(&m.logitsBuf, 4*m.logitCap*max(1, m.vocabRows)) },
		func() error { return allocP(&m.argmaxPart, m.logitCap*1280*3) },
		func() error {
			return allocP(&m.topkPartBuf, max(m.logitCap*metalRecurrentMoETopKBlocks*metalRecurrentMoETopKWords, 8*256*32))
		},
		func() error { return allocP(&m.loraMidBuf, maxP*backend.RecurrentMoELoRAMaxRank) },
		func() error { return allocS(&m.inputStage, 4*maxP*m.hidden) },
		func() error { return allocS(&m.rotaryStage, 4*maxP*max(2, 2*m.idxShape.rotaryHalf)) },
		func() error { return allocS(&m.idxBlockRotStage, 4*maxP*max(2, 2*m.idxShape.rotaryHalf)) },
		func() error {
			pleEmbed := m.hidden
			if len(m.pleOrder) > 0 && m.pleLayers[m.pleOrder[0]].embedWidth > 0 {
				pleEmbed = m.pleLayers[m.pleOrder[0]].embedWidth
			}
			return allocS(&m.pleEmbStage, 4*max(1, len(m.pleOrder))*maxP*pleEmbed)
		},
		func() error { return allocS(&m.posStage, 4*maxP) },
		func() error { return allocS(&m.statusStage, 8) },
		func() error { return allocS(&m.choicesStage, 4*maxB*2) },
		func() error { return allocS(&m.topkOutStage, 4*maxB*metalRecurrentMoETopKWords) },
		func() error { return allocS(&m.selCountsStage, 4*maxB) },
		func() error { return allocS(&m.selIDsStage, 4*maxB*backend.RecurrentMoEBatchMaxSelectedLogits) },
		func() error { return allocS(&m.selValsStage, 4*maxB*backend.RecurrentMoEBatchMaxSelectedLogits) },
		func() error { return allocS(&m.loraTblStage, 8*maxP) },
		func() error { return allocS(&m.ptrTablesStage, 8*maxB*(6*m.numLayers+max(1, len(m.pleOrder)))) },
	} {
		if err := fn(); err != nil {
			return err
		}
	}
	m.scratchReady = true
	return nil
}

const metalRecurrentMoETopKCandCap = 65536

func (m *RecurrentMoEResident) ensureIdxScoreScratchLocked(needBlocks, batch int) error {
	if needBlocks > 8192 && m.idxTopKCandBuf == nil {
		candBuf, err := m.allocPrivateLocked(4*metalRecurrentMoEMaxPrefill*metalRecurrentMoETopKCandCap, nil, false)
		if err != nil {
			return err
		}
		m.idxTopKCandBuf = candBuf
	}
	slots := metalRecurrentMoEMaxBatch
	if batch > slots {
		slots = metalRecurrentMoEMaxPrefill
	}
	needBytes := 4 * slots * max(1024, needBlocks)
	if needBlocks <= m.idxScoreCap && m.idxScoresBuf != nil && m.idxScoresBuf.bytes >= needBytes {
		return nil
	}
	capBlocks := max(1024, m.idxScoreCap)
	for capBlocks < needBlocks {
		capBlocks *= 2
	}
	allocSlots := slots
	if capBlocks <= 32768 {
		allocSlots = metalRecurrentMoEMaxPrefill
	}
	buf, err := m.allocPrivateLocked(4*allocSlots*capBlocks, nil, false)
	if err != nil {
		return err
	}
	m.freeBufLocked(m.idxScoresBuf)
	m.idxScoresBuf = buf
	m.idxScoreCap = capBlocks
	return nil
}

// ---------------------------------------------------------------------------
// Multi-LoRA Resident Handle (5.31 MiB Path A BF16, reference-counted leases)
// ---------------------------------------------------------------------------

type metalRecurrentMoELoRA struct {
	model     *RecurrentMoEResident
	adapterID string
	digest    string
	buf       *mtlBuf
	refs      int
	released  bool
}

func (h *metalRecurrentMoELoRA) AdapterID() string { return h.adapterID }
func (h *metalRecurrentMoELoRA) Digest() string    { return h.digest }
func (h *metalRecurrentMoELoRA) DeviceBytes() int {
	if h.buf == nil {
		return 0
	}
	return h.buf.bytes
}

func (h *metalRecurrentMoELoRA) Release() error {
	if h == nil || h.model == nil {
		return nil
	}
	h.model.mu.Lock()
	defer h.model.mu.Unlock()
	if h.released {
		return nil
	}
	h.released = true
	h.releaseLocked()
	return nil
}

func (h *metalRecurrentMoELoRA) acquireLocked() {
	if h != nil {
		h.refs++
	}
}

func (h *metalRecurrentMoELoRA) releaseLocked() {
	if h == nil || h.refs <= 0 {
		return
	}
	h.refs--
	if h.refs == 0 && h.buf != nil {
		h.model.freeBufLocked(h.buf)
		h.buf = nil
	}
}

func mtlAlign16(n int) int { return (n + 15) &^ 15 }

func (m *RecurrentMoEResident) LoadRecurrentMoELoRA(weights backend.RecurrentMoELoRAWeights) (backend.RecurrentMoELoRAHandle, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return nil, fmt.Errorf("Metal RecurrentMoE resident workspace is closed")
	}
	totalSlots := m.numLayers * backend.RecurrentMoELoRATargetCount
	descBytes := mtlAlign16(totalSlots * metalRecurrentMoELoRADescBytes)
	payloadBytes := 0
	type packed struct {
		slot, rank, inDim, outDim, aOff, bOff int
		scale                                 float32
		src                                   backend.RecurrentMoELoRAProjection
	}
	var items []packed
	seen := make([]bool, totalSlots)
	for _, p := range weights.Projections {
		if p.Layer < 0 || p.Layer >= m.numLayers || p.Target < 0 || p.Target >= backend.RecurrentMoELoRATargetCount ||
			p.Rank < 1 || p.Rank > backend.RecurrentMoELoRAMaxRank {
			return nil, fmt.Errorf("invalid Metal RecurrentMoE LoRA projection layer=%d target=%d rank=%d", p.Layer, p.Target, p.Rank)
		}
		slot := p.Layer*backend.RecurrentMoELoRATargetCount + p.Target
		if seen[slot] {
			return nil, fmt.Errorf("duplicate Metal RecurrentMoE LoRA slot (%d,%d)", p.Layer, p.Target)
		}
		seen[slot] = true
		if len(p.A) != p.Rank*p.InDim || len(p.B) != p.OutDim*p.Rank {
			return nil, fmt.Errorf("invalid Metal RecurrentMoE LoRA payload lengths")
		}
		aOff := descBytes + payloadBytes
		payloadBytes += mtlAlign16(2 * p.Rank * p.InDim)
		bOff := descBytes + payloadBytes
		payloadBytes += mtlAlign16(2 * p.Rank * p.OutDim)
		items = append(items, packed{slot: slot, rank: p.Rank, inDim: p.InDim, outDim: p.OutDim, aOff: aOff, bOff: bOff, scale: p.Scale, src: p})
	}
	totalBytes := descBytes + payloadBytes
	buf, err := m.allocSharedLocked(totalBytes, nil)
	if err != nil {
		return nil, err
	}
	raw := unsafe.Slice((*byte)(C.eos_mtl_recurrentMoE_contents(buf.ptr)), totalBytes)
	clear(raw)
	for _, pp := range items {
		dOff := pp.slot * metalRecurrentMoELoRADescBytes
		binary.LittleEndian.PutUint64(raw[dOff+0:], buf.gpuAddr+uint64(pp.aOff))
		binary.LittleEndian.PutUint64(raw[dOff+8:], buf.gpuAddr+uint64(pp.bOff))
		binary.LittleEndian.PutUint32(raw[dOff+16:], math.Float32bits(pp.scale))
		binary.LittleEndian.PutUint32(raw[dOff+20:], uint32(pp.rank))
		for i, v := range pp.src.A {
			binary.LittleEndian.PutUint16(raw[pp.aOff+2*i:], v)
		}
		for o := range pp.outDim {
			for r := range pp.rank {
				v := pp.src.B[o*pp.rank+r]
				binary.LittleEndian.PutUint16(raw[pp.bOff+2*(r*pp.outDim+o):], v)
			}
		}
	}
	return &metalRecurrentMoELoRA{
		model:     m,
		adapterID: weights.AdapterID,
		digest:    weights.Digest,
		buf:       buf,
		refs:      1,
	}, nil
}

// ---------------------------------------------------------------------------
// Resident Decode Session (DeltaNet + IndexedAttn KV + PLE + Clone/CopyFrom + aLoRA)
// ---------------------------------------------------------------------------

type metalRecurrentMoESession struct {
	model        *RecurrentMoEResident
	deltaBuf     *mtlBuf // single contiguous private buffer for all DeltaNet layers' conv+recur
	deltaConvOff []int   // byte offsets per layer
	deltaRecOff  []int
	deltaBytes   int
	fp16Delta    bool

	kvBufs        []*mtlBuf // per-layer [2 * kvPlaneBytes] private buffers (K at 0, V at kvPlaneBytes)
	kvPlaneBytes  int
	kvRowBytes    int
	kvBytes       int
	kvCap         int
	kvPos         int
	kvFormat      backend.RecurrentMoEKVFormat
	fp16KV        bool
	idxLayersList []int
	idxKeysBufs   []*mtlBuf // per-layer FP16 block keys [(kvCap/idxBlock) * idxWidth * 2]
	idxKeysBytes  int
	idxSumBuf     *mtlBuf // contiguous private buffer for all indexed layers' float32 block sums
	idxSumOff     []int
	idxSumBytes   int

	pleBuf    *mtlBuf // single contiguous private buffer for all PLE layers' history
	pleOff    []int
	pleBytes  int
	normalize bool

	adapter      *metalRecurrentMoELoRA
	adapterIdent backend.RecurrentMoEAdapterIdentity
	mtp          *mtlMTPSession
	dflash       *mtlDFlashSession
	ckptDelta    [backend.RecurrentMoEMaxDraftTokens]*mtlBuf
	ckptPLE      [backend.RecurrentMoEMaxDraftTokens]*mtlBuf
	ckptIdxSum   [backend.RecurrentMoEMaxDraftTokens]*mtlBuf
	closed       bool
}

func (m *RecurrentMoEResident) StartZeroDeltaNetDecode(layers []int) (backend.DeltaNetDecodeSession, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return nil, fmt.Errorf("Metal RecurrentMoE workspace is closed")
	}
	qkvRows := (2*m.deltaShape.keyHeads + m.deltaShape.valueHeads) * m.deltaShape.keyWidth
	histBytes := 4 * qkvRows * (m.deltaShape.convWidth - 1)
	recElem := 4
	if m.fp16Delta {
		recElem = 2
	}
	recBytes := recElem * m.deltaShape.valueHeads * m.deltaShape.keyWidth * m.deltaShape.valueWidth
	stride := mtlAlign16(histBytes) + mtlAlign16(recBytes)
	total := stride * len(layers)
	buf, err := m.allocPrivateLocked(total, nil, true)
	if err != nil {
		return nil, err
	}
	s := &metalRecurrentMoESession{
		model:        m,
		deltaBuf:     buf,
		deltaConvOff: make([]int, m.numLayers),
		deltaRecOff:  make([]int, m.numLayers),
		deltaBytes:   total,
		fp16Delta:    m.fp16Delta,
		kvBufs:       make([]*mtlBuf, m.numLayers),
		idxKeysBufs:  make([]*mtlBuf, m.numLayers),
		idxSumOff:    make([]int, m.numLayers),
		pleOff:       make([]int, m.numLayers),
		adapterIdent: backend.RecurrentMoEAdapterIdentity{ActivatedAtPos: -1},
	}
	for i := range s.deltaConvOff {
		s.deltaConvOff[i] = -1
		s.deltaRecOff[i] = -1
		s.idxSumOff[i] = -1
		s.pleOff[i] = -1
	}
	for i, l := range layers {
		s.deltaConvOff[l] = i * stride
		s.deltaRecOff[l] = i*stride + mtlAlign16(histBytes)
	}
	return s, nil
}

func (m *RecurrentMoEResident) StartDeltaNetDecode(state []backend.DeltaNetBoundary) (backend.DeltaNetDecodeSession, error) {
	layers := make([]int, len(state))
	for i, b := range state {
		layers[i] = b.Layer
	}
	return m.StartZeroDeltaNetDecode(layers)
}

func (s *metalRecurrentMoESession) freeKVLocked() {
	m := s.model
	for i, b := range s.kvBufs {
		if b != nil {
			m.freeBufLocked(b)
			s.kvBufs[i] = nil
		}
	}
	for i, b := range s.idxKeysBufs {
		if b != nil {
			m.freeBufLocked(b)
			s.idxKeysBufs[i] = nil
		}
	}
	if s.idxSumBuf != nil {
		m.freeBufLocked(s.idxSumBuf)
		s.idxSumBuf = nil
	}
}

func (s *metalRecurrentMoESession) LoadIndexedAttentionContext(layers []backend.IndexedAttentionBoundary, capacity int) (bool, error) {
	m := s.model
	m.mu.Lock()
	defer m.mu.Unlock()
	if s.closed || m.closed {
		return false, fmt.Errorf("Metal RecurrentMoE session closed")
	}
	s.freeKVLocked()
	kvFmt := m.kvFormat
	if kvFmt == "" {
		kvFmt = backend.RecurrentMoEKVFP32
	}
	if kvFmt == backend.RecurrentMoEKVFP32 && m.fp16KV {
		kvFmt = backend.RecurrentMoEKVFP16
	}
	headBytes := kvFmt.HeadBytes(m.idxShape.width)
	kvRowBytes := m.idxShape.kvHeads * headBytes
	planeBytes := mtlAlign16(capacity * kvRowBytes)

	layerIDs := make([]int, len(layers))
	totalBytes := 0
	for i, lb := range layers {
		layerIDs[i] = lb.Layer
		buf, err := m.allocPrivateLocked(2*planeBytes, nil, false)
		if err != nil {
			s.freeKVLocked()
			return false, err
		}
		s.kvBufs[lb.Layer] = buf
		totalBytes += 2 * planeBytes
	}

	var idxKeysBytes, idxSumBytes int
	if m.sparseIndexer && m.idxShape.idxBlock > 0 && m.idxShape.idxWidth > 0 && len(layers) > 0 {
		maxBlocks := max(1, capacity/m.idxShape.idxBlock)
		idxKeysBytes = mtlAlign16(maxBlocks * m.idxShape.idxWidth * 2)
		sumStride := mtlAlign16(4 * m.idxShape.idxWidth)
		idxSumBytes = sumStride * len(layers)
		sumBuf, err := m.allocPrivateLocked(idxSumBytes, nil, true)
		if err != nil {
			s.freeKVLocked()
			return false, err
		}
		s.idxSumBuf = sumBuf
		totalBytes += idxSumBytes
		for i, lb := range layers {
			kb, err := m.allocPrivateLocked(idxKeysBytes, nil, false)
			if err != nil {
				s.freeKVLocked()
				return false, err
			}
			s.idxKeysBufs[lb.Layer] = kb
			s.idxSumOff[lb.Layer] = i * sumStride
			totalBytes += idxKeysBytes
		}
	}

	s.idxLayersList = layerIDs
	s.kvPlaneBytes = planeBytes
	s.kvRowBytes = kvRowBytes
	s.kvBytes = totalBytes
	s.kvCap = capacity
	s.kvPos = 0
	s.kvFormat = kvFmt
	s.fp16KV = (kvFmt == backend.RecurrentMoEKVFP16)
	s.idxKeysBytes = idxKeysBytes
	s.idxSumBytes = idxSumBytes
	return true, nil
}

func (s *metalRecurrentMoESession) KVCapacity() int {
	s.model.mu.Lock()
	defer s.model.mu.Unlock()
	return s.kvCap
}

func (s *metalRecurrentMoESession) GrowKV(newCapacity int) error {
	m := s.model
	m.mu.Lock()
	defer m.mu.Unlock()
	return s.growKVLocked(newCapacity)
}

func (s *metalRecurrentMoESession) growKVLocked(newCapacity int) error {
	m := s.model
	if s.closed || m.closed {
		return fmt.Errorf("Metal RecurrentMoE session closed")
	}
	if len(s.idxLayersList) == 0 || newCapacity <= s.kvCap {
		return nil
	}
	newPlaneBytes := mtlAlign16(newCapacity * s.kvRowBytes)
	newKVBufs := make([]*mtlBuf, m.numLayers)
	var newIdxKeysBufs []*mtlBuf
	var newIdxKeysBytes int
	hasIdx := s.idxSumBuf != nil && m.idxShape.idxBlock > 0 && m.idxShape.idxWidth > 0
	if hasIdx {
		newBlocks := max(1, newCapacity/m.idxShape.idxBlock)
		newIdxKeysBytes = mtlAlign16(newBlocks * m.idxShape.idxWidth * 2)
		newIdxKeysBufs = make([]*mtlBuf, m.numLayers)
	}
	freeNew := func() {
		for _, b := range newKVBufs {
			m.freeBufLocked(b)
		}
		for _, b := range newIdxKeysBufs {
			m.freeBufLocked(b)
		}
	}
	for _, l := range s.idxLayersList {
		buf, err := m.allocPrivateLocked(2*newPlaneBytes, nil, false)
		if err != nil {
			freeNew()
			return err
		}
		newKVBufs[l] = buf
		if hasIdx {
			kb, err := m.allocPrivateLocked(newIdxKeysBytes, nil, false)
			if err != nil {
				freeNew()
				return err
			}
			newIdxKeysBufs[l] = kb
		}
	}

	activeKV := s.kvPos * s.kvRowBytes
	activeIdx := 0
	if hasIdx {
		activeIdx = (s.kvPos / m.idxShape.idxBlock) * m.idxShape.idxWidth * 2
	}
	if activeKV > 0 || activeIdx > 0 {
		capOps := 3 * len(s.idxLayersList)
		srcs := make([]unsafe.Pointer, 0, capOps)
		dsts := make([]unsafe.Pointer, 0, capOps)
		srcOffs := make([]C.size_t, 0, capOps)
		dstOffs := make([]C.size_t, 0, capOps)
		sizes := make([]C.size_t, 0, capOps)
		for _, l := range s.idxLayersList {
			if activeKV > 0 {
				srcs = append(srcs, s.kvBufs[l].ptr, s.kvBufs[l].ptr)
				dsts = append(dsts, newKVBufs[l].ptr, newKVBufs[l].ptr)
				srcOffs = append(srcOffs, 0, C.size_t(s.kvPlaneBytes))
				dstOffs = append(dstOffs, 0, C.size_t(newPlaneBytes))
				sizes = append(sizes, C.size_t(activeKV), C.size_t(activeKV))
			}
			if activeIdx > 0 && hasIdx {
				srcs = append(srcs, s.idxKeysBufs[l].ptr)
				dsts = append(dsts, newIdxKeysBufs[l].ptr)
				srcOffs = append(srcOffs, 0)
				dstOffs = append(dstOffs, 0)
				sizes = append(sizes, C.size_t(activeIdx))
			}
		}
		var cErr *C.char
		if C.eos_mtl_recurrentMoE_blit_multi(m.ctx, &srcs[0], &srcOffs[0], &dsts[0], &dstOffs[0], &sizes[0], C.int(len(srcs)), &cErr) != 0 {
			freeNew()
			return mtlErrFromC(cErr)
		}
	}

	for _, l := range s.idxLayersList {
		m.freeBufLocked(s.kvBufs[l])
		s.kvBufs[l] = newKVBufs[l]
		if hasIdx {
			m.freeBufLocked(s.idxKeysBufs[l])
			s.idxKeysBufs[l] = newIdxKeysBufs[l]
		}
	}
	s.kvPlaneBytes = newPlaneBytes
	s.kvCap = newCapacity
	s.idxKeysBytes = newIdxKeysBytes
	s.kvBytes = len(s.idxLayersList)*2*newPlaneBytes + len(s.idxLayersList)*newIdxKeysBytes + s.idxSumBytes
	if s.mtp != nil {
		if err := s.growMTPKVLocked(newCapacity); err != nil {
			return err
		}
	}
	return nil
}

func (s *metalRecurrentMoESession) StartRoutedDecode(ple []backend.RecurrentMoEDecodePLEBoundary, normalizeTopK bool) (bool, error) {
	m := s.model
	m.mu.Lock()
	defer m.mu.Unlock()
	if s.closed || m.closed {
		return false, fmt.Errorf("Metal RecurrentMoE session closed")
	}
	s.normalize = normalizeTopK
	if len(ple) > 0 {
		total := 0
		for _, p := range ple {
			s.pleOff[p.Layer] = total
			total += mtlAlign16(4 * len(p.History))
		}
		buf, err := m.allocPrivateLocked(total, nil, true)
		if err != nil {
			return false, err
		}
		s.pleBuf = buf
		s.pleBytes = total
	}
	return true, nil
}

func (s *metalRecurrentMoESession) StartResidentPrefill() (bool, error) {
	m := s.model
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.ensureScratchLocked(); err != nil {
		return false, err
	}
	return true, nil
}

func (s *metalRecurrentMoESession) ForwardDeltaNetToken(_ int, _, _ []float32) error {
	return fmt.Errorf("Metal resident session does not support standalone ForwardDeltaNetToken; use ForwardRoutedDecodeToken")
}
func (s *metalRecurrentMoESession) ForwardIndexedAttentionToken(_ int, _, _, _ []float32) error {
	return fmt.Errorf("Metal resident session does not support standalone ForwardIndexedAttentionToken; use ForwardRoutedDecodeToken")
}
func (s *metalRecurrentMoESession) ForwardRoutedDecodeToken(streams, rotary []float32, embeddings [][]float32) error {
	m := s.model
	if len(streams) < m.hidden {
		return fmt.Errorf("Metal routed decode streams too short (%d < %d)", len(streams), m.hidden)
	}
	if _, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
		Session:     s,
		Input:       streams[:m.hidden],
		Rotary:      rotary,
		Embeddings:  embeddings,
		SkipReadout: true,
	}}); err != nil {
		return err
	}
	if len(streams) >= m.streams*m.hidden {
		m.mu.Lock()
		stage, err := m.allocSharedLocked(4*m.streams*m.hidden, nil)
		if err == nil {
			var cErr *C.char
			if C.eos_mtl_recurrentMoE_blit_copy(m.ctx, m.streamsBuf.ptr, 0, stage.ptr, 0, C.size_t(4*m.streams*m.hidden), &cErr) == 0 {
				copy(streams[:m.streams*m.hidden], unsafe.Slice((*float32)(C.eos_mtl_recurrentMoE_contents(stage.ptr)), m.streams*m.hidden))
			} else if cErr != nil {
				C.free(unsafe.Pointer(cErr))
			}
			m.freeBufLocked(stage)
		}
		m.mu.Unlock()
	}
	return nil
}
func (s *metalRecurrentMoESession) ForwardRoutedDecodeGreedy(streams, rotary []float32, embeddings [][]float32) (int32, error) {
	m := s.model
	if len(streams) < m.hidden {
		return 0, fmt.Errorf("Metal routed greedy streams too short (%d < %d)", len(streams), m.hidden)
	}
	res, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
		Session:    s,
		Input:      streams[:m.hidden],
		Rotary:     rotary,
		Embeddings: embeddings,
	}})
	if err != nil {
		return 0, err
	}
	return res[0].GreedyToken, nil
}

func (s *metalRecurrentMoESession) ForwardResidentPrefill(lastStreams, input, rotary []float32, embeddings [][]float32) error {
	m := s.model
	tokens := len(input) / m.hidden
	if tokens < 1 {
		return fmt.Errorf("empty Metal resident prefill")
	}
	rotWords := len(rotary) / tokens
	needFinal := len(lastStreams) == m.streams*m.hidden

	m.mu.Lock()
	defer m.mu.Unlock()
	if s.closed || m.closed {
		return fmt.Errorf("Metal RecurrentMoE session closed")
	}
	if err := m.flushPendingMTPAnchorLocked(); err != nil {
		return err
	}
	if err := m.flushPendingDFlashLocked(); err != nil {
		return err
	}
	if len(s.idxLayersList) > 0 && s.kvPos+tokens > s.kvCap {
		need := s.kvPos + tokens
		if m.idxShape.maxVisible > 0 && need > m.idxShape.maxVisible {
			return fmt.Errorf("Metal RecurrentMoE prefill exceeds max context (%d + %d > %d)", s.kvPos, tokens, m.idxShape.maxVisible)
		}
		newCap := max(s.kvCap*2, need)
		if m.idxShape.maxVisible > 0 && newCap > m.idxShape.maxVisible {
			newCap = m.idxShape.maxVisible
		}
		if err := s.growKVLocked(newCap); err != nil {
			return err
		}
	}
	var totalGPUMs float64
	lastChunk := 0
	for off := 0; off < tokens; {
		chunkLimit := metalRecurrentMoEMaxPrefill
		// Above 128K context (32768 blocks), keep prefill chunks at 16 so idxScoresBuf stays <= 16 MiB.
		if m.sparseIndexer && m.idxShape.idxBlock > 0 && (s.kvPos+chunkLimit)/m.idxShape.idxBlock > 32768 {
			chunkLimit = metalRecurrentMoEMaxBatch
		}
		chunk := min(chunkLimit, tokens-off)
		lastChunk = chunk
		isLast := off+chunk >= tokens
		items := make([]backend.RecurrentMoEBatchStepItem, chunk)
		for t := range chunk {
			tokIdx := off + t
			pleIn := make([][]float32, len(embeddings))
			for i, emb := range embeddings {
				w := len(emb) / tokens
				pleIn[i] = emb[tokIdx*w : (tokIdx+1)*w]
			}
			items[t] = backend.RecurrentMoEBatchStepItem{
				Session:     s,
				Input:       input[tokIdx*m.hidden : (tokIdx+1)*m.hidden],
				Rotary:      rotary[tokIdx*rotWords : (tokIdx+1)*rotWords],
				Embeddings:  pleIn,
				SkipReadout: true,
			}
		}
		if s.mtp != nil && s.mtp.anchored {
			if err := s.primeMTPBridgeLocked(input[off*m.hidden : (off+1)*m.hidden]); err != nil {
				return err
			}
		}
		if _, err := m.stepResidentBatchLocked(items, true, (isLast && needFinal) || s.mtp != nil, false); err != nil {
			return err
		}
		totalGPUMs += m.lastGPUMs
		if s.mtp != nil {
			if err := s.anchorMTPLocked(chunk, m.streamsBuf, m.inputStage, m.rotaryStage); err != nil {
				return err
			}
		}
		off += chunk
	}
	m.lastGPUMs = totalGPUMs
	// Copy final token's streams for caller if requested (lastStreams length == streams*hidden).
	if needFinal && lastChunk > 0 {
		stage, err := m.allocSharedLocked(4*len(lastStreams), nil)
		if err == nil {
			var cErr *C.char
			srcOff := C.size_t(4 * (lastChunk - 1) * len(lastStreams))
			if C.eos_mtl_recurrentMoE_blit_copy(m.ctx, m.streamsBuf.ptr, srcOff, stage.ptr, 0, C.size_t(4*len(lastStreams)), &cErr) == 0 {
				copy(lastStreams, unsafe.Slice((*float32)(C.eos_mtl_recurrentMoE_contents(stage.ptr)), len(lastStreams)))
			} else if cErr != nil {
				C.free(unsafe.Pointer(cErr))
			}
			m.freeBufLocked(stage)
		}
	}
	return nil
}

func (s *metalRecurrentMoESession) AdapterIdentity() backend.RecurrentMoEAdapterIdentity {
	s.model.mu.Lock()
	defer s.model.mu.Unlock()
	return s.adapterIdent
}

func (s *metalRecurrentMoESession) ActivateAdapter(raw backend.RecurrentMoELoRAHandle, atPos int) error {
	m := s.model
	m.mu.Lock()
	defer m.mu.Unlock()
	if s.closed || m.closed {
		return fmt.Errorf("cannot activate adapter on closed Metal session")
	}
	if raw == nil {
		if s.adapterIdent.Active {
			return fmt.Errorf("cannot deactivate adapter %q on mutated Metal session", s.adapterIdent.AdapterID)
		}
		return nil
	}
	h, ok := raw.(*metalRecurrentMoELoRA)
	if !ok || h == nil || h.model != m || h.buf == nil || h.refs <= 0 {
		return fmt.Errorf("invalid or released Metal RecurrentMoE LoRA handle")
	}
	if s.adapterIdent.Active {
		if s.adapter == h || (s.adapterIdent.Digest != "" && s.adapterIdent.Digest == h.digest) {
			return nil
		}
		return fmt.Errorf("cannot switch Metal session adapter from %q to %q", s.adapterIdent.AdapterID, h.adapterID)
	}
	h.acquireLocked()
	s.adapter = h
	s.adapterIdent = backend.RecurrentMoEAdapterIdentity{
		AdapterID:      h.adapterID,
		Digest:         h.digest,
		ActivatedAtPos: atPos,
		Active:         true,
	}
	if s.mtp != nil {
		s.mtp.anchored = false
	}
	return nil
}

func (s *metalRecurrentMoESession) Clone() (backend.DeltaNetDecodeSession, error) {
	m := s.model
	m.mu.Lock()
	defer m.mu.Unlock()
	if s.closed || m.closed {
		return nil, fmt.Errorf("cannot clone closed Metal RecurrentMoE session")
	}
	if err := m.flushPendingMTPAnchorLocked(); err != nil {
		return nil, err
	}
	if err := m.flushPendingDFlashLocked(); err != nil {
		return nil, err
	}
	dst := &metalRecurrentMoESession{
		model:         m,
		deltaConvOff:  append([]int(nil), s.deltaConvOff...),
		deltaRecOff:   append([]int(nil), s.deltaRecOff...),
		deltaBytes:    s.deltaBytes,
		fp16Delta:     s.fp16Delta,
		kvBufs:        make([]*mtlBuf, m.numLayers),
		kvPlaneBytes:  s.kvPlaneBytes,
		kvRowBytes:    s.kvRowBytes,
		kvBytes:       s.kvBytes,
		kvCap:         s.kvCap,
		kvPos:         s.kvPos,
		kvFormat:      s.kvFormat,
		fp16KV:        s.fp16KV,
		idxLayersList: append([]int(nil), s.idxLayersList...),
		idxKeysBufs:   make([]*mtlBuf, m.numLayers),
		idxKeysBytes:  s.idxKeysBytes,
		idxSumOff:     append([]int(nil), s.idxSumOff...),
		idxSumBytes:   s.idxSumBytes,
		pleOff:        append([]int(nil), s.pleOff...),
		pleBytes:      s.pleBytes,
		normalize:     s.normalize,
		adapter:       s.adapter,
		adapterIdent:  s.adapterIdent,
	}
	cleanup := func() {
		dst.closeDFlashLocked()
		m.freeBufLocked(dst.pleBuf)
		dst.freeKVLocked()
		m.freeBufLocked(dst.deltaBuf)
	}
	var err error
	if dst.deltaBuf, err = m.allocPrivateLocked(s.deltaBytes, nil, false); err != nil {
		return nil, err
	}
	for _, l := range s.idxLayersList {
		if s.kvBufs[l] != nil {
			if dst.kvBufs[l], err = m.allocPrivateLocked(2*s.kvPlaneBytes, nil, false); err != nil {
				cleanup()
				return nil, err
			}
		}
		if s.idxKeysBufs[l] != nil {
			if dst.idxKeysBufs[l], err = m.allocPrivateLocked(s.idxKeysBytes, nil, false); err != nil {
				cleanup()
				return nil, err
			}
		}
	}
	if s.idxSumBuf != nil {
		if dst.idxSumBuf, err = m.allocPrivateLocked(s.idxSumBytes, nil, false); err != nil {
			cleanup()
			return nil, err
		}
	}
	if s.pleBuf != nil {
		if dst.pleBuf, err = m.allocPrivateLocked(s.pleBytes, nil, false); err != nil {
			cleanup()
			return nil, err
		}
	}
	if s.dflash != nil {
		if dst.dflash, err = m.allocDFlashSessionLocked(s.dflash.pos, false); err != nil {
			cleanup()
			return nil, err
		}
	}
	if err := copyMetalSessionD2DLocked(m, dst, s); err != nil {
		cleanup()
		return nil, err
	}
	if dst.adapter != nil {
		dst.adapter.acquireLocked()
	}
	return dst, nil
}

func (s *metalRecurrentMoESession) CopyFrom(raw backend.DeltaNetDecodeSession) error {
	if raw == s {
		return nil
	}
	src, ok := raw.(*metalRecurrentMoESession)
	if !ok || src == nil || src.model != s.model {
		return fmt.Errorf("Metal CopyFrom requires session from same model")
	}
	m := s.model
	m.mu.Lock()
	defer m.mu.Unlock()
	if s.closed || src.closed || m.closed {
		return fmt.Errorf("cannot CopyFrom closed Metal session")
	}
	if err := m.flushPendingMTPAnchorLocked(); err != nil {
		return err
	}
	if err := m.flushPendingDFlashLocked(); err != nil {
		return err
	}
	if src.dflash != nil && s.dflash == nil {
		df, err := m.allocDFlashSessionLocked(src.dflash.pos, false)
		if err != nil {
			return err
		}
		s.dflash = df
	}
	if len(src.idxLayersList) > 0 {
		if s.kvFormat != src.kvFormat {
			return fmt.Errorf("Metal CopyFrom KV format mismatch (%q vs %q)", s.kvFormat, src.kvFormat)
		}
		if s.kvCap < src.kvPos {
			if err := s.growKVLocked(src.kvCap); err != nil {
				return err
			}
		}
	}
	if err := copyMetalSessionD2DLocked(m, s, src); err != nil {
		return err
	}
	s.kvPos = src.kvPos
	if s.adapter != src.adapter {
		if src.adapter != nil {
			src.adapter.acquireLocked()
		}
		if s.adapter != nil {
			s.adapter.releaseLocked()
		}
		s.adapter = src.adapter
	}
	s.adapterIdent = src.adapterIdent
	if s.mtp != nil {
		s.mtp.anchored = false
	}
	if s.dflash != nil && src.dflash != nil {
		s.dflash.pos = src.dflash.pos
		s.dflash.pendingCount = 0
	}
	return nil
}

func copyMetalSessionD2DLocked(m *RecurrentMoEResident, dst, src *metalRecurrentMoESession) error {
	dfLayers := 0
	if src.dflash != nil && dst.dflash != nil && m.dflash != nil {
		dfLayers = m.dflash.cfg.NumLayers
	}
	capOps := 4 + 3*len(src.idxLayersList) + 2*dfLayers
	srcs := make([]unsafe.Pointer, 0, capOps)
	dsts := make([]unsafe.Pointer, 0, capOps)
	srcOffs := make([]C.size_t, 0, capOps)
	dstOffs := make([]C.size_t, 0, capOps)
	sizes := make([]C.size_t, 0, capOps)
	addCopy := func(sBuf, dBuf *mtlBuf, sOff, dOff, sz int) {
		if sBuf != nil && dBuf != nil && sz > 0 {
			srcs = append(srcs, sBuf.ptr)
			dsts = append(dsts, dBuf.ptr)
			srcOffs = append(srcOffs, C.size_t(sOff))
			dstOffs = append(dstOffs, C.size_t(dOff))
			sizes = append(sizes, C.size_t(sz))
		}
	}
	addCopy(src.deltaBuf, dst.deltaBuf, 0, 0, src.deltaBytes)
	addCopy(src.pleBuf, dst.pleBuf, 0, 0, src.pleBytes)
	addCopy(src.idxSumBuf, dst.idxSumBuf, 0, 0, src.idxSumBytes)
	if src.dflash != nil && dst.dflash != nil {
		if src.dflash.pos <= 0 {
			// Empty ring KV: nothing valid to copy.
		} else if m.dflash != nil && src.dflash.pos < src.dflash.ringCap && src.dflash.ringCap > 0 {
			// Ring has not wrapped yet: copy only active [0..pos-1] K and V slices per layer.
			planeBytes := src.dflash.layerKVBytes / 2
			rowBytes := planeBytes / src.dflash.ringCap
			activeDF := src.dflash.pos * rowBytes
			for l := range dfLayers {
				base := l * src.dflash.layerKVBytes
				addCopy(src.dflash.kvBuf, dst.dflash.kvBuf, base, base, activeDF)
				addCopy(src.dflash.kvBuf, dst.dflash.kvBuf, base+planeBytes, base+planeBytes, activeDF)
			}
		} else {
			addCopy(src.dflash.kvBuf, dst.dflash.kvBuf, 0, 0, src.dflash.totalBytes)
		}
	}

	activeKV := src.kvPos * src.kvRowBytes
	activeIdx := 0
	if src.idxSumBuf != nil && m.idxShape.idxBlock > 0 && m.idxShape.idxWidth > 0 {
		activeIdx = (src.kvPos / m.idxShape.idxBlock) * m.idxShape.idxWidth * 2
	}
	for _, l := range src.idxLayersList {
		if activeKV > 0 {
			addCopy(src.kvBufs[l], dst.kvBufs[l], 0, 0, activeKV)
			addCopy(src.kvBufs[l], dst.kvBufs[l], src.kvPlaneBytes, dst.kvPlaneBytes, activeKV)
		}
		if activeIdx > 0 {
			addCopy(src.idxKeysBufs[l], dst.idxKeysBufs[l], 0, 0, activeIdx)
		}
	}
	if len(srcs) == 0 {
		return nil
	}
	var cErr *C.char
	if C.eos_mtl_recurrentMoE_blit_multi(m.ctx, &srcs[0], &srcOffs[0], &dsts[0], &dstOffs[0], &sizes[0], C.int(len(srcs)), &cErr) != 0 {
		return mtlErrFromC(cErr)
	}
	return nil
}

func (s *metalRecurrentMoESession) Close() error {
	m := s.model
	m.mu.Lock()
	defer m.mu.Unlock()
	if s.closed {
		return nil
	}
	s.closed = true
	if m.pendingMTPAnchor == s {
		m.pendingMTPAnchor = nil
	}
	s.closeMTPLocked()
	s.closeDFlashLocked()
	s.freeCkptLocked()
	m.freeBufLocked(s.deltaBuf)
	s.freeKVLocked()
	m.freeBufLocked(s.pleBuf)
	if s.adapter != nil {
		s.adapter.releaseLocked()
		s.adapter = nil
	}
	return nil
}

// ---------------------------------------------------------------------------
// Single-Command-Buffer Batched Decode (B=1..16 + SkipReadout + GPU Top-64 + Multi-LoRA)
// ---------------------------------------------------------------------------

type (
	mtlSeedParams    struct{ hidden, width uint32 }
	mtlInjectParams  struct{ hidden, streams uint32 }
	mtlResNormParams struct {
		hidden, streams uint32
		eps             float32
		hasPending      uint32
	}
	mtlResCombineParams   struct{ hidden, streams, hasInj uint32 }
	mtlResUpCombineParams struct {
		hidden, streams, rank, tokens uint32
		invStreams                    float32
	}
	mtlQ4Params struct {
		rows, cols, tokens, inOff, outOff uint32
		residualActInvStreams             float32
	}
	mtlPackB2Params        struct{ cols, inOff uint32 }
	mtlVocabGreedyParams   struct{ rows, cols, inOff, blocks uint32 }
	mtlVocabGreedyB8Params struct{ rows, cols, inOff, blocks, tokens uint32 }
	mtlDeltaParams         struct {
		keyHeads, valueHeads, keyWidth, valueWidth, qkvRows, convWidth uint32
		eps                                                            float32
		siluGate, fp16State, batch, seqOffset, saveCkpt                uint32
	}
	mtlIdxParams struct {
		heads, kvHeads, width, rotaryHalf, rotaryWords uint32
		eps, scale                                     float32
		kvMode, batch, sparseActive                    uint32
		idxBudget, idxBlock, idxBudgetBlocks           uint32
		kvHeadBytes, numSplits, prefillCausal          uint32
	}
	mtlIndexerParams struct {
		hidden, idxHeads, idxWidth, rotaryHalf, rotaryWords uint32
		idxBlock, idxBudgetBlocks                           uint32
		eps                                                 float32
		batch, prefillCausal, scoreStride                   uint32
		keyOnly, numTG, candCap, saveCkpt, seqOffset        uint32
	}
	mtlPLEParams struct {
		hidden, streams, ngram, kernelSize uint32
		invSqrt, eps                       float32
		seqOffset, saveCkpt, count         uint32
	}
	mtlRouterParams struct{ hidden, numExperts, topK, tokens, normalize, layer uint32 }
	mtlSharedParams struct {
		hidden, width, tokens, overwrite uint32
		gateSoftcap, upSoftcap           float32
	}
	mtlRotateParams struct {
		cols, rounds           uint32
		gateSoftcap, upSoftcap float32
	}
	mtlTQ3Params      struct{ rows, cols, weightStride, inputStride, topK, isTQ3, sharedIn uint32 }
	mtlTQ3GroupParams struct {
		routes, numExperts, gateSingleGX, gatePairGX, gateMultiGX, downSingleGX, downPairGX, downMultiGX uint32
	}
	mtlReduceParams     struct{ hidden, topK, hasBias uint32 }
	mtlVocabParams      struct{ rows, blocks, maxSel, firstTok, outTokOff uint32 }
	mtlLoRAParams       struct{ targetIdx, inDim, outDim, hasGate uint32 }
	mtlMTPRMSNormParams struct {
		cols uint32
		eps  float32
	}
	mtlMTPAddEmbedParams struct{ hidden, width uint32 }
	mtlCopyF32Params     struct{ count uint32 }
)

func (m *RecurrentMoEResident) appendOpLocked(pipe int, gx, gy, tx int, bufs []*mtlBuf, offs []int, params unsafe.Pointer, paramBytes uintptr) {
	var op C.eos_mtl_recurrentMoE_op
	op.pipe = C.int(pipe)
	op.gx = C.uint32_t(gx)
	op.gy = C.uint32_t(gy)
	op.tx = C.uint32_t(tx)
	op.num_bufs = C.int(len(bufs))
	for i, b := range bufs {
		if b != nil {
			op.bufs[i] = b.ptr
		}
		if i < len(offs) {
			op.offs[i] = C.size_t(offs[i])
		}
	}
	if params != nil && paramBytes > 0 {
		op.param_bytes = C.size_t(paramBytes)
		src := unsafe.Slice((*byte)(params), paramBytes)
		dst := unsafe.Slice((*byte)(unsafe.Pointer(&op.params[0])), len(op.params))
		copy(dst, src)
	}
	m.ops = append(m.ops, op)
}

func (m *RecurrentMoEResident) appendIndirectOpLocked(pipe int, indBuf *mtlBuf, indOff int, tx int, bufs []*mtlBuf, offs []int, params unsafe.Pointer, paramBytes uintptr) {
	var op C.eos_mtl_recurrentMoE_op
	op.pipe = C.int(pipe)
	op.tx = C.uint32_t(tx)
	op.indirect_buf = indBuf.ptr
	op.indirect_off = C.size_t(indOff)
	op.num_bufs = C.int(len(bufs))
	for i, b := range bufs {
		if b != nil {
			op.bufs[i] = b.ptr
		}
		if i < len(offs) {
			op.offs[i] = C.size_t(offs[i])
		}
	}
	if params != nil && paramBytes > 0 {
		op.param_bytes = C.size_t(paramBytes)
		src := unsafe.Slice((*byte)(params), paramBytes)
		dst := unsafe.Slice((*byte)(unsafe.Pointer(&op.params[0])), len(op.params))
		copy(dst, src)
	}
	m.ops = append(m.ops, op)
}

func (m *RecurrentMoEResident) appendBarrierLocked() {
	var op C.eos_mtl_recurrentMoE_op
	op.pipe = -1
	m.ops = append(m.ops, op)
}

func (m *RecurrentMoEResident) appendQ4MatVecLocked(w, in, out *mtlBuf, rows, cols, toks, inOff, outOff int, actInvStreams float32) {
	p := mtlQ4Params{uint32(rows), uint32(cols), uint32(toks), uint32(inOff), uint32(outOff), actInvStreams}
	if toks == 1 {
		if rows <= 512 && (cols&127) == 0 && cols >= 2048 {
			m.appendOpLocked(C.Q4_PIPE_Q4_MATVEC_B1_SMALL, (rows+1)/2, 1, 128,
				[]*mtlBuf{w, in, out}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
			return
		}
		m.appendOpLocked(C.Q4_PIPE_Q4_MATVEC_B1, (rows+7)/8, 1, 128,
			[]*mtlBuf{w, in, out}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
		return
	}
	if toks == 2 {
		if rows <= 512 && (cols&127) == 0 && cols >= 2048 {
			m.appendOpLocked(C.Q4_PIPE_Q4_MATVEC_B2_B4_SMALL, (rows+1)/2, 1, 128,
				[]*mtlBuf{w, in, out}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
			return
		}
		m.appendOpLocked(C.Q4_PIPE_Q4_MATVEC_B2_B4, (rows+7)/8, 1, 128,
			[]*mtlBuf{w, in, out}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
		return
	}
	if rows <= 512 {
		if toks <= 8 {
			m.appendOpLocked(C.Q4_PIPE_Q4_GEMM_SMALL_B4, (rows+7)/8, 1, 128,
				[]*mtlBuf{w, in, out}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
			return
		}
		m.appendOpLocked(C.Q4_PIPE_Q4_GEMM_SMALL_B8, (rows+7)/8, (toks+15)/16, 128,
			[]*mtlBuf{w, in, out}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
		return
	}
	if toks <= 8 {
		m.appendOpLocked(C.Q4_PIPE_Q4_MATVEC_B4, (rows+31)/32, 1, 128,
			[]*mtlBuf{w, in, out}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
		return
	}
	if toks <= 16 {
		m.appendOpLocked(C.Q4_PIPE_Q4_MATVEC_B8, (rows+31)/32, 1, 128,
			[]*mtlBuf{w, in, out}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
		return
	}
	if toks <= 32 {
		m.appendOpLocked(C.Q4_PIPE_Q4_MATVEC_B32, (rows+31)/32, (toks+31)/32, 128,
			[]*mtlBuf{w, in, out}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
		return
	}
	m.appendOpLocked(C.Q4_PIPE_Q4_MATVEC_B64, (rows+31)/32, (toks+63)/64, 128,
		[]*mtlBuf{w, in, out}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
}

func (m *RecurrentMoEResident) appendPackB2Locked(in *mtlBuf, cols, inOff int) {
	pp := mtlPackB2Params{uint32(cols), uint32(inOff)}
	num8 := cols >> 3
	m.appendOpLocked(C.Q4_PIPE_PACK_B2_X, (num8+63)/64, 1, 64,
		[]*mtlBuf{in, m.packB2Buf}, nil, unsafe.Pointer(&pp), unsafe.Sizeof(pp))
}

type mtlPackBXParams struct {
	cols, tokens, inOff uint32
}

func (m *RecurrentMoEResident) appendPackBXLocked(in *mtlBuf, cols, toks, inOff int) {
	pp := mtlPackBXParams{uint32(cols), uint32(toks), uint32(inOff)}
	num8 := cols >> 3
	m.appendOpLocked(C.Q4_PIPE_PACK_BX, (num8+63)/64, toks, 64,
		[]*mtlBuf{in, m.packB2Buf}, nil, unsafe.Pointer(&pp), unsafe.Sizeof(pp))
}

func (m *RecurrentMoEResident) appendQ4MatVecPackedBXSmallLocked(w, packedIn, out *mtlBuf, rows, cols, toks, outOff int, actInvStreams float32) {
	p := mtlQ4Params{uint32(rows), uint32(cols), uint32(toks), 0, uint32(outOff), actInvStreams}
	m.appendOpLocked(C.Q4_PIPE_Q4_MATVEC_B8_PACKED_SMALL, rows, 1, 128,
		[]*mtlBuf{w, packedIn, out}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
}

func (m *RecurrentMoEResident) appendQ4MatVecPackedB2Locked(w, packedIn, out *mtlBuf, rows, cols, outOff int, actInvStreams float32) {
	p := mtlQ4Params{uint32(rows), uint32(cols), 2, 0, uint32(outOff), actInvStreams}
	if rows <= 512 && (cols&127) == 0 && cols >= 2048 {
		m.appendOpLocked(C.Q4_PIPE_Q4_MATVEC_B2_PACKED_SMALL, (rows+1)/2, 1, 128,
			[]*mtlBuf{w, packedIn, out}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
		return
	}
	m.appendOpLocked(C.Q4_PIPE_Q4_MATVEC_B2_PACKED, (rows+7)/8, 1, 128,
		[]*mtlBuf{w, packedIn, out}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
}

func mtlIdxNumSplits(batch, attendEst int) int {
	if attendEst <= 64 {
		return 1
	}
	s := 4
	switch {
	case batch <= 2:
		s = 16
	case batch <= 4:
		s = 8
	}
	maxByLen := max(1, (attendEst+15)/16)
	if s > maxByLen {
		s = maxByLen
	}
	if batch*s > 128 {
		s = max(1, 128/batch)
	}
	return s
}

func (m *RecurrentMoEResident) appendIndexedAttendLocked(ip mtlIdxParams, batch, kvKeyOff, kvValOff, attendEst int) {
	if attendEst >= 384 && m.idxShape.kvHeads > 0 && m.idxShape.heads == m.idxShape.kvHeads*8 && m.idxShape.width == 256 {
		splits := mtlIdxNumSplits(batch, attendEst)
		ip.numSplits = uint32(splits)
		outBuf := m.idxAttnBuf
		if splits > 1 {
			outBuf = m.idxSplitBuf
		}
		m.appendOpLocked(C.Q4_PIPE_IDX_ATTEND_GQA_SPLITK, m.idxShape.kvHeads*splits, batch, 256,
			[]*mtlBuf{m.idxQBuf, m.ptrTablesStage, m.ptrTablesStage, m.posStage, m.idxSelBlocksBuf, outBuf},
			[]int{0, kvKeyOff, kvValOff, 0, 0, 0},
			unsafe.Pointer(&ip), unsafe.Sizeof(ip))
		m.appendBarrierLocked()
		if splits > 1 {
			m.appendOpLocked(C.Q4_PIPE_IDX_ATTEND_GQA_REDUCE, m.idxShape.heads, batch, 32,
				[]*mtlBuf{m.idxQBuf, m.idxSplitBuf, m.idxAttnBuf}, nil,
				unsafe.Pointer(&ip), unsafe.Sizeof(ip))
			m.appendBarrierLocked()
		}
		return
	}
	m.appendOpLocked(C.Q4_PIPE_IDX_ATTEND, m.idxShape.heads, batch, 128,
		[]*mtlBuf{m.idxQBuf, m.ptrTablesStage, m.ptrTablesStage, m.posStage, m.idxSelBlocksBuf, m.idxAttnBuf},
		[]int{0, kvKeyOff, kvValOff, 0, 0, 0},
		unsafe.Pointer(&ip), unsafe.Sizeof(ip))
	m.appendBarrierLocked()
}

func (m *RecurrentMoEResident) appendIndexerTopKLocked(idxP mtlIndexerParams, batch, maxBlocks int) {
	if maxBlocks <= 8192 {
		m.appendOpLocked(C.Q4_PIPE_IDX_TOPK, 1, batch, 256,
			[]*mtlBuf{m.idxScoresBuf, m.posStage, m.idxSelBlocksBuf}, nil,
			unsafe.Pointer(&idxP), unsafe.Sizeof(idxP))
		m.appendBarrierLocked()
		return
	}
	numTG := min(64, max(1, (maxBlocks+1023)/1024))
	idxP.numTG = uint32(numTG)
	idxP.candCap = metalRecurrentMoETopKCandCap
	m.appendOpLocked(C.Q4_PIPE_IDX_TOPK_HIST1, numTG, batch, 256,
		[]*mtlBuf{m.idxScoresBuf, m.posStage, m.idxTopKHistBuf, m.idxTopKMetaBuf}, nil,
		unsafe.Pointer(&idxP), unsafe.Sizeof(idxP))
	m.appendBarrierLocked()
	m.appendOpLocked(C.Q4_PIPE_IDX_TOPK_FIND1, 1, batch, 256,
		[]*mtlBuf{m.posStage, m.idxTopKHistBuf, m.idxTopKMetaBuf}, nil,
		unsafe.Pointer(&idxP), unsafe.Sizeof(idxP))
	m.appendBarrierLocked()
	m.appendOpLocked(C.Q4_PIPE_IDX_TOPK_FILTER, numTG, batch, 256,
		[]*mtlBuf{m.idxScoresBuf, m.posStage, m.idxTopKMetaBuf, m.idxSelBlocksBuf, m.idxTopKCandBuf}, nil,
		unsafe.Pointer(&idxP), unsafe.Sizeof(idxP))
	m.appendBarrierLocked()
	m.appendOpLocked(C.Q4_PIPE_IDX_TOPK_FINISH, 1, batch, 256,
		[]*mtlBuf{m.idxScoresBuf, m.posStage, m.idxTopKMetaBuf, m.idxSelBlocksBuf, m.idxTopKCandBuf}, nil,
		unsafe.Pointer(&idxP), unsafe.Sizeof(idxP))
	m.appendBarrierLocked()
}

func (m *RecurrentMoEResident) execOpsLocked() (float64, error) {
	var resPtr *unsafe.Pointer
	var wPtr *C.int
	if len(m.useRes) > 0 {
		resPtr = &m.useRes[0]
		wPtr = &m.useWritable[0]
	}
	var opPtr *C.eos_mtl_recurrentMoE_op
	if len(m.ops) > 0 {
		opPtr = &m.ops[0]
	}
	var gpuMs C.double
	var cErr *C.char
	if C.eos_mtl_recurrentMoE_exec_ops(m.ctx, resPtr, wPtr, C.int(len(m.useRes)), opPtr, C.int(len(m.ops)), &gpuMs, &cErr) != 0 {
		return 0, mtlErrFromC(cErr)
	}
	m.lastGPUMs = float64(gpuMs)
	return float64(gpuMs), nil
}

func (m *RecurrentMoEResident) appendRunResMixLocked(mix mtlMixLayer, streamsBuf, pending *mtlBuf, hasInj bool, batch int) {
	width := m.streams * m.hidden
	invStreams := float32(1.0 / float64(m.streams))
	hasP := uint32(0)
	pBuf := m.mixedBuf
	if pending != nil {
		hasP = 1
		pBuf = pending
	}
	np := mtlResNormParams{uint32(m.hidden), uint32(m.streams), mix.epsilon, hasP}
	m.appendOpLocked(mtlPipeResAddNorm, m.streams, batch, 256,
		[]*mtlBuf{streamsBuf, pBuf, m.injGateBuf, mix.norm, m.normedBuf}, nil, unsafe.Pointer(&np), unsafe.Sizeof(np))
	m.appendBarrierLocked()
	// res_down (with fused silu(x/streams)!) and res_inj_gate run CONCURRENTLY!
	cp := mtlResCombineParams{uint32(m.hidden), uint32(m.streams), uint32(batch)}
	if batch >= 3 && batch <= 8 && width >= 2048 && (width&127) == 0 && m.resRank <= 512 {
		// Pack normedBuf into half4 CONCURRENTLY with res_inj_gate, then run 256-TG 128-bit Split-K res_down (-1.8 ms on ResMix81)!
		m.appendPackBXLocked(m.normedBuf, width, batch, 0)
		if hasInj && mix.injection != nil {
			m.appendOpLocked(mtlPipeResInjGate, m.streams, (batch+7)/8, 256,
				[]*mtlBuf{m.normedBuf, mix.injection, m.injGateBuf}, nil, unsafe.Pointer(&cp), unsafe.Sizeof(cp))
		}
		m.appendBarrierLocked()
		m.appendQ4MatVecPackedBXSmallLocked(mix.down, m.packB2Buf, m.mixLowBuf, m.resRank, width, batch, 0, invStreams)
		m.appendBarrierLocked()
	} else {
		m.appendQ4MatVecLocked(mix.down, m.normedBuf, m.mixLowBuf, m.resRank, width, batch, 0, 0, invStreams)
		if hasInj && mix.injection != nil {
			m.appendOpLocked(mtlPipeResInjGate, m.streams, (batch+7)/8, 256,
				[]*mtlBuf{m.normedBuf, mix.injection, m.injGateBuf}, nil, unsafe.Pointer(&cp), unsafe.Sizeof(cp))
		}
		m.appendBarrierLocked()
	}
	ucp := mtlResUpCombineParams{uint32(m.hidden), uint32(m.streams), uint32(m.resRank), uint32(batch), invStreams}
	if batch == 1 {
		m.appendOpLocked(mtlPipeResUpCombineB1, (m.hidden+7)/8, 1, 128,
			[]*mtlBuf{mix.up, m.mixLowBuf, m.normedBuf, m.mixedBuf}, nil, unsafe.Pointer(&ucp), unsafe.Sizeof(ucp))
		m.appendBarrierLocked()
	} else if batch == 2 {
		m.appendOpLocked(mtlPipeResUpCombineB2B4, (m.hidden+3)/4, 1, 128,
			[]*mtlBuf{mix.up, m.mixLowBuf, m.normedBuf, m.mixedBuf}, nil, unsafe.Pointer(&ucp), unsafe.Sizeof(ucp))
		m.appendBarrierLocked()
	} else if batch <= 8 {
		m.appendOpLocked(mtlPipeResUpCombineB4, (m.hidden+15)/16, 1, 64,
			[]*mtlBuf{mix.up, m.mixLowBuf, m.normedBuf, m.mixedBuf}, nil, unsafe.Pointer(&ucp), unsafe.Sizeof(ucp))
		m.appendBarrierLocked()
	} else {
		m.appendOpLocked(mtlPipeResUpCombineB8, (m.hidden+15)/16, (batch+15)/16, 64,
			[]*mtlBuf{mix.up, m.mixLowBuf, m.normedBuf, m.mixedBuf}, nil, unsafe.Pointer(&ucp), unsafe.Sizeof(ucp))
		m.appendBarrierLocked()
	}
}

func (m *RecurrentMoEResident) StepResidentBatch(items []backend.RecurrentMoEBatchStepItem) ([]backend.RecurrentMoEBatchStepResult, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.stepResidentBatchLocked(items, false, false, false)
}

type mtlDraftSeqGroup struct {
	session *metalRecurrentMoESession
	offset  int
	count   int
}

func (m *RecurrentMoEResident) stepResidentBatchLocked(items []backend.RecurrentMoEBatchStepItem, prefillCausal bool, injectFinalStreams bool, saveCkpt bool) ([]backend.RecurrentMoEBatchStepResult, error) {
	return m.stepResidentBatchWithGroupsLocked(items, prefillCausal, injectFinalStreams, saveCkpt, nil)
}

func (m *RecurrentMoEResident) stepResidentBatchWithGroupsLocked(items []backend.RecurrentMoEBatchStepItem, prefillCausal bool, injectFinalStreams bool, saveCkpt bool, groups []mtlDraftSeqGroup) ([]backend.RecurrentMoEBatchStepResult, error) {
	batch := len(items)
	grouped := len(groups) > 0
	maxAllowed := metalRecurrentMoEMaxBatch
	if prefillCausal && !grouped {
		maxAllowed = metalRecurrentMoEMaxPrefill
	}
	if batch < 1 || batch > maxAllowed {
		return nil, fmt.Errorf("invalid Metal RecurrentMoE batch size %d", batch)
	}
	if m.closed {
		return nil, fmt.Errorf("Metal RecurrentMoE resident workspace is closed")
	}
	if err := m.ensureScratchLocked(); err != nil {
		return nil, err
	}
	if err := m.flushPendingMTPAnchorLocked(); err != nil {
		return nil, err
	}
	if err := m.flushPendingDFlashLocked(); err != nil {
		return nil, err
	}

	var grpPosOff []int
	if grouped {
		grpPosOff = make([]int, batch)
		cursor := 0
		for gi, g := range groups {
			if g.session == nil || g.session.model != m || g.session.closed || g.count < 1 || g.offset != cursor || g.offset+g.count > batch {
				return nil, fmt.Errorf("invalid Metal RecurrentMoE draft group %d", gi)
			}
			for k := range g.count {
				grpPosOff[g.offset+k] = k
			}
			cursor += g.count
		}
		if cursor != batch {
			return nil, fmt.Errorf("Metal RecurrentMoE draft group coverage mismatch %d != %d", cursor, batch)
		}
	}

	allSkip := true
	wantTopK := false
	wantSel := false
	wantFull := false
	loraActive := false
	anyDFlash := false
	sessions := make([]*metalRecurrentMoESession, batch)
	for b, it := range items {
		s, ok := it.Session.(*metalRecurrentMoESession)
		if !ok || s == nil || s.model != m || s.closed {
			return nil, fmt.Errorf("invalid Metal RecurrentMoE session at slot %d", b)
		}
		if it.NeedLogits {
			wantFull = true
		}
		if it.TopK > 0 {
			wantTopK = true
		}
		if len(it.SelectedLogits) > 0 {
			wantSel = true
		}
		if !it.SkipReadout || it.NeedLogits || it.TopK > 0 || len(it.SelectedLogits) > 0 {
			allSkip = false
		}
		if s.adapter != nil {
			loraActive = true
		}
		if s.dflash != nil {
			anyDFlash = true
		}
		if b > 0 && len(s.idxLayersList) > 0 && len(sessions[0].idxLayersList) > 0 && s.kvFormat != sessions[0].kvFormat {
			return nil, fmt.Errorf("Metal RecurrentMoE batch KV format mismatch (%q vs %q)", s.kvFormat, sessions[0].kvFormat)
		}
		if grouped && b > 0 {
			if s.normalize != sessions[0].normalize {
				return nil, fmt.Errorf("Metal RecurrentMoE draft batch normalize mismatch")
			}
			if s.fp16Delta != sessions[0].fp16Delta {
				return nil, fmt.Errorf("Metal RecurrentMoE draft batch DeltaNet precision mismatch")
			}
		}
		sessions[b] = s
	}

	// Ensure KV capacities accommodate this step (auto-growing geometrically when needed).
	if grouped {
		for _, g := range groups {
			s := g.session
			if len(s.idxLayersList) > 0 && s.kvPos+g.count > s.kvCap {
				need := s.kvPos + g.count
				if m.idxShape.maxVisible > 0 && need > m.idxShape.maxVisible {
					return nil, fmt.Errorf("Metal RecurrentMoE draft exceeds max context (%d + %d > %d)", s.kvPos, g.count, m.idxShape.maxVisible)
				}
				newCap := max(s.kvCap*2, need)
				if m.idxShape.maxVisible > 0 && newCap > m.idxShape.maxVisible {
					newCap = m.idxShape.maxVisible
				}
				if err := s.growKVLocked(newCap); err != nil {
					return nil, err
				}
			}
		}
	} else if prefillCausal {
		s0 := sessions[0]
		if len(s0.idxLayersList) > 0 && s0.kvPos+batch > s0.kvCap {
			need := s0.kvPos + batch
			if m.idxShape.maxVisible > 0 && need > m.idxShape.maxVisible {
				return nil, fmt.Errorf("Metal RecurrentMoE prefill exceeds max context (%d + %d > %d)", s0.kvPos, batch, m.idxShape.maxVisible)
			}
			newCap := max(s0.kvCap*2, need)
			if m.idxShape.maxVisible > 0 && newCap > m.idxShape.maxVisible {
				newCap = m.idxShape.maxVisible
			}
			if err := s0.growKVLocked(newCap); err != nil {
				return nil, err
			}
		}
	} else {
		for _, s := range sessions {
			if len(s.idxLayersList) > 0 && s.kvPos+1 > s.kvCap {
				need := s.kvPos + 1
				if m.idxShape.maxVisible > 0 && need > m.idxShape.maxVisible {
					return nil, fmt.Errorf("Metal RecurrentMoE decode exceeds max context (%d >= %d)", s.kvPos, m.idxShape.maxVisible)
				}
				newCap := max(s.kvCap*2, need)
				if m.idxShape.maxVisible > 0 && newCap > m.idxShape.maxVisible {
					newCap = m.idxShape.maxVisible
				}
				if err := s.growKVLocked(newCap); err != nil {
					return nil, err
				}
			}
		}
	}

	started := time.Now()
	const maxB = metalRecurrentMoEMaxBatch
	const maxP = metalRecurrentMoEMaxPrefill
	width := m.streams * m.hidden
	rotWords := 2 * m.idxShape.rotaryHalf
	pleEmbed := m.hidden
	if len(m.pleOrder) > 0 && m.pleLayers[m.pleOrder[0]].embedWidth > 0 {
		pleEmbed = m.pleLayers[m.pleOrder[0]].embedWidth
	}

	// Zero-copy write directly into Apple Silicon Unified Memory Shared staging buffers!
	inDst := unsafe.Slice((*float32)(C.eos_mtl_recurrentMoE_contents(m.inputStage.ptr)), maxP*m.hidden)
	rotDst := unsafe.Slice((*float32)(C.eos_mtl_recurrentMoE_contents(m.rotaryStage.ptr)), maxP*max(2, rotWords))
	blockRotDst := unsafe.Slice((*float32)(C.eos_mtl_recurrentMoE_contents(m.idxBlockRotStage.ptr)), maxP*max(2, rotWords))
	pleDst := unsafe.Slice((*float32)(C.eos_mtl_recurrentMoE_contents(m.pleEmbStage.ptr)), max(1, len(m.pleOrder))*maxP*pleEmbed)
	posDst := unsafe.Slice((*uint32)(C.eos_mtl_recurrentMoE_contents(m.posStage.ptr)), maxP)
	statusDst := unsafe.Slice((*int32)(C.eos_mtl_recurrentMoE_contents(m.statusStage.ptr)), 2)
	statusDst[0] = metalRecurrentMoERouterOK
	statusDst[1] = 0
	loraTblDst := unsafe.Slice((*uint64)(C.eos_mtl_recurrentMoE_contents(m.loraTblStage.ptr)), maxP)
	ptrTables := unsafe.Slice((*uint64)(C.eos_mtl_recurrentMoE_contents(m.ptrTablesStage.ptr)), maxB*(6*m.numLayers+max(1, len(m.pleOrder))))

	// Table index helpers (byte offset into m.ptrTablesStage)
	deltaConvTblOff := func(l int) int { return (6*l + 0) * maxB * 8 }
	deltaRecTblOff := func(l int) int { return (6*l + 1) * maxB * 8 }
	kvKeyTblOff := func(l int) int { return (6*l + 2) * maxB * 8 }
	kvValTblOff := func(l int) int { return (6*l + 3) * maxB * 8 }
	idxKeysTblOff := func(l int) int { return (6*l + 4) * maxB * 8 }
	idxSumTblOff := func(l int) int { return (6*l + 5) * maxB * 8 }
	pleHistTblOff := func(pIdx int) int { return (6*m.numLayers + pIdx) * maxB * 8 }

	maxPos := 0
	for b, s := range sessions {
		copy(inDst[b*m.hidden:(b+1)*m.hidden], items[b].Input)
		if rotWords > 0 && len(items[b].Rotary) == rotWords {
			copy(rotDst[b*rotWords:(b+1)*rotWords], items[b].Rotary)
		}
		pos := s.kvPos
		if grouped {
			pos = s.kvPos + grpPosOff[b]
		} else if prefillCausal {
			pos = s.kvPos + b
		}
		posDst[b] = uint32(pos)
		if pos > maxPos {
			maxPos = pos
		}
		if m.sparseIndexer && m.idxShape.idxBlock > 0 && rotWords > 0 && (pos+1)%m.idxShape.idxBlock == 0 {
			blockStart := pos + 1 - m.idxShape.idxBlock
			base := b * rotWords
			half := m.idxShape.rotaryHalf
			if len(m.invFreq) >= half {
				for i := range half {
					sv, cv := math.Sincos(float64(blockStart) * m.invFreq[i])
					blockRotDst[base+i] = float32(sv)
					blockRotDst[base+half+i] = float32(cv)
				}
			} else if len(items[b].Rotary) == rotWords {
				copy(blockRotDst[base:base+rotWords], items[b].Rotary)
			}
		}
		isGroupHead := grouped && grpPosOff[b] == 0
		if !prefillCausal || grouped || b == 0 {
			for l := range m.numLayers {
				if m.isDelta[l] {
					if !grouped || isGroupHead {
						ptrTables[(6*l+0)*maxB+b] = s.deltaBuf.gpuAddr + uint64(s.deltaConvOff[l])
						ptrTables[(6*l+1)*maxB+b] = s.deltaBuf.gpuAddr + uint64(s.deltaRecOff[l])
					}
				} else if s.kvBufs[l] != nil {
					ptrTables[(6*l+2)*maxB+b] = s.kvBufs[l].gpuAddr
					ptrTables[(6*l+3)*maxB+b] = s.kvBufs[l].gpuAddr + uint64(s.kvPlaneBytes)
					if s.idxKeysBufs[l] != nil && s.idxSumBuf != nil && s.idxSumOff[l] >= 0 {
						ptrTables[(6*l+4)*maxB+b] = s.idxKeysBufs[l].gpuAddr
						if !grouped || isGroupHead {
							ptrTables[(6*l+5)*maxB+b] = s.idxSumBuf.gpuAddr + uint64(s.idxSumOff[l])
						}
					}
				}
			}
		}
		for pIdx, l := range m.pleOrder {
			if ((!prefillCausal && !grouped) || isGroupHead || (prefillCausal && !grouped && b == 0)) && s.pleBuf != nil && s.pleOff[l] >= 0 {
				ptrTables[(6*m.numLayers+pIdx)*maxB+b] = s.pleBuf.gpuAddr + uint64(s.pleOff[l])
			}
			if pIdx < len(items[b].Embeddings) {
				copy(pleDst[(pIdx*maxP+b)*pleEmbed:(pIdx*maxP+b+1)*pleEmbed], items[b].Embeddings[pIdx])
			}
		}
		if s.adapter != nil && s.adapter.buf != nil {
			loraTblDst[b] = s.adapter.buf.gpuAddr
		} else {
			loraTblDst[b] = 0
		}
	}
	saveFlag := uint32(0)
	if saveCkpt && grouped {
		saveFlag = 1
		for _, g := range groups {
			sg := g.session
			for k := 1; k < g.count; k++ {
				slot := g.offset + k
				ckD := sg.ckptDelta[k-1]
				ckI := sg.ckptIdxSum[k-1]
				ckP := sg.ckptPLE[k-1]
				for l := range m.numLayers {
					if m.isDelta[l] && ckD != nil {
						ptrTables[(6*l+0)*maxB+slot] = ckD.gpuAddr + uint64(sg.deltaConvOff[l])
						ptrTables[(6*l+1)*maxB+slot] = ckD.gpuAddr + uint64(sg.deltaRecOff[l])
					} else if sg.idxSumBuf != nil && sg.idxSumOff[l] >= 0 && ckI != nil {
						ptrTables[(6*l+5)*maxB+slot] = ckI.gpuAddr + uint64(sg.idxSumOff[l])
					}
				}
				if sg.pleBuf != nil && ckP != nil {
					for pIdx, l := range m.pleOrder {
						if sg.pleOff[l] >= 0 {
							ptrTables[(6*m.numLayers+pIdx)*maxB+slot] = ckP.gpuAddr + uint64(sg.pleOff[l])
						}
					}
				}
			}
		}
	} else if saveCkpt && prefillCausal && batch > 1 {
		saveFlag = 1
		s0 := sessions[0]
		for k := 1; k < batch; k++ {
			ckD := s0.ckptDelta[k-1]
			ckI := s0.ckptIdxSum[k-1]
			ckP := s0.ckptPLE[k-1]
			for l := range m.numLayers {
				if m.isDelta[l] && ckD != nil {
					ptrTables[(6*l+0)*maxB+k] = ckD.gpuAddr + uint64(s0.deltaConvOff[l])
					ptrTables[(6*l+1)*maxB+k] = ckD.gpuAddr + uint64(s0.deltaRecOff[l])
				} else if s0.idxSumBuf != nil && s0.idxSumOff[l] >= 0 && ckI != nil {
					ptrTables[(6*l+5)*maxB+k] = ckI.gpuAddr + uint64(s0.idxSumOff[l])
				}
			}
			if s0.pleBuf != nil && ckP != nil {
				for pIdx, l := range m.pleOrder {
					if s0.pleOff[l] >= 0 {
						ptrTables[(6*m.numLayers+pIdx)*maxB+k] = ckP.gpuAddr + uint64(s0.pleOff[l])
					}
				}
			}
		}
	}

	idxBudgetBlocks := 0
	maxBlocks := 0
	needSparseSelect := false
	if m.sparseIndexer && m.idxShape.idxBlock > 0 && m.idxShape.idxBudget >= m.idxShape.idxBlock {
		idxBudgetBlocks = m.idxShape.idxBudget / m.idxShape.idxBlock
		maxBlocks = (maxPos + 1) / m.idxShape.idxBlock
		if maxBlocks > idxBudgetBlocks {
			needSparseSelect = true
			if err := m.ensureIdxScoreScratchLocked(maxBlocks, batch); err != nil {
				return nil, err
			}
		}
	}

	if wantSel {
		cntDst := unsafe.Slice((*int32)(C.eos_mtl_recurrentMoE_contents(m.selCountsStage.ptr)), maxB)
		idsDst := unsafe.Slice((*int32)(C.eos_mtl_recurrentMoE_contents(m.selIDsStage.ptr)), maxB*backend.RecurrentMoEBatchMaxSelectedLogits)
		for b := range batch {
			sel := items[b].SelectedLogits
			cntDst[b] = int32(len(sel))
			for j, id := range sel {
				idsDst[b*backend.RecurrentMoEBatchMaxSelectedLogits+j] = id
			}
		}
	}

	m.ops = m.ops[:0]
	m.useRes = m.useRes[:0]
	m.useWritable = m.useWritable[:0]
	addRes := func(b *mtlBuf, writable int) {
		if b != nil {
			m.useRes = append(m.useRes, b.ptr)
			m.useWritable = append(m.useWritable, C.int(writable))
		}
	}
	addSessionRes := func(s *metalRecurrentMoESession) {
		addRes(s.deltaBuf, 1)
		for _, l := range s.idxLayersList {
			addRes(s.kvBufs[l], 1)
			addRes(s.idxKeysBufs[l], 1)
		}
		addRes(s.idxSumBuf, 1)
		addRes(s.pleBuf, 1)
		if s.adapter != nil {
			addRes(s.adapter.buf, 0)
		}
	}
	if grouped {
		for _, g := range groups {
			addSessionRes(g.session)
			if saveFlag != 0 {
				for k := range g.count - 1 {
					addRes(g.session.ckptDelta[k], 1)
					addRes(g.session.ckptPLE[k], 1)
					addRes(g.session.ckptIdxSum[k], 1)
				}
			}
		}
	} else if prefillCausal {
		addSessionRes(sessions[0])
		if saveFlag != 0 {
			s0 := sessions[0]
			for k := range batch - 1 {
				addRes(s0.ckptDelta[k], 1)
				addRes(s0.ckptPLE[k], 1)
				addRes(s0.ckptIdxSum[k], 1)
			}
		}
	} else {
		for _, s := range sessions {
			addSessionRes(s)
		}
	}

	routerPipe, sharedGUPipe, sharedDownPipe, bf16Y := C.Q4_PIPE_ROUTER_BF16_B8, C.Q4_PIPE_SHARED_GATE_UP_B8, C.Q4_PIPE_SHARED_DOWN_B8, (batch+15)/16
	routerX, sharedGUX, sharedDownX := (m.numExperts+7)/8, (m.sharedWidth+7)/8+1, (m.hidden+31)/32
	if batch == 1 {
		routerPipe, sharedGUPipe, sharedDownPipe, bf16Y = C.Q4_PIPE_ROUTER_BF16_B1, C.Q4_PIPE_SHARED_GATE_UP_B1, C.Q4_PIPE_SHARED_DOWN_B1, 1
		routerX, sharedGUX, sharedDownX = (m.numExperts+7)/8, (m.sharedWidth+1+3)/4, (m.hidden+7)/8
	} else if batch == 2 {
		routerPipe, sharedGUPipe, sharedDownPipe, bf16Y = C.Q4_PIPE_ROUTER_BF16_B2_B4, C.Q4_PIPE_SHARED_GATE_UP_B2_B4, C.Q4_PIPE_SHARED_DOWN_B2_B4, 1
		routerX, sharedGUX, sharedDownX = (m.numExperts+3)/4, (m.sharedWidth+1+3)/4, (m.hidden+3)/4
	} else if batch <= 8 {
		routerPipe, sharedGUPipe, sharedDownPipe, bf16Y = C.Q4_PIPE_ROUTER_BF16_B4, C.Q4_PIPE_SHARED_GATE_UP_B4, C.Q4_PIPE_SHARED_DOWN_B4, 1
	}

	runResMix := func(mix mtlMixLayer, pending *mtlBuf, hasInj bool) {
		m.appendRunResMixLocked(mix, m.streamsBuf, pending, hasInj, batch)
	}

	runLoRA := func(x, gate, out *mtlBuf, targetIdx, inDim, outDim int) {
		hasG := uint32(0)
		gBuf := m.sharedWBuf
		if gate != nil {
			hasG = 1
			gBuf = gate
		}
		lp := mtlLoRAParams{uint32(targetIdx), uint32(inDim), uint32(outDim), hasG}
		m.appendOpLocked(C.Q4_PIPE_LORA_DOWN_F32, backend.RecurrentMoELoRAMaxRank, batch, 256,
			[]*mtlBuf{x, gBuf, m.loraTblStage, m.loraMidBuf}, nil, unsafe.Pointer(&lp), unsafe.Sizeof(lp))
		m.appendBarrierLocked()
		m.appendOpLocked(C.Q4_PIPE_LORA_UP_BF16, (outDim+255)/256, batch, 256,
			[]*mtlBuf{m.loraMidBuf, m.loraTblStage, out}, nil, unsafe.Pointer(&lp), unsafe.Sizeof(lp))
		m.appendBarrierLocked()
	}

	// 1. Seed 4 residual streams from token embeddings.
	captureDFlash := m.dflash != nil && ((grouped && anyDFlash) || (prefillCausal && sessions[0].dflash != nil) || (!prefillCausal && batch == 1 && sessions[0].dflash != nil))
	dflashStartPos := sessions[0].kvPos
	sp := mtlSeedParams{uint32(m.hidden), uint32(width)}
	m.appendOpLocked(C.Q4_PIPE_SEED, (width+255)/256, batch, 256,
		[]*mtlBuf{m.inputStage, m.streamsBuf}, nil, unsafe.Pointer(&sp), unsafe.Sizeof(sp))
	m.appendBarrierLocked()

	// 2. Execute all 40 decoder layers inside this SINGLE concurrent Metal command buffer!
	pleIdx := 0
	var pendingUpdate *mtlBuf
	qkvRows := (2*m.deltaShape.keyHeads + m.deltaShape.valueHeads) * m.deltaShape.keyWidth
	valDim := m.deltaShape.valueHeads * m.deltaShape.valueWidth
	attnOut := m.idxShape.heads * m.idxShape.width
	kvDim := m.idxShape.kvHeads * m.idxShape.width
	normFlag := uint32(0)
	if sessions[0].normalize {
		normFlag = 1
	}

	for l := range m.numLayers {
		if pleIdx < len(m.pleOrder) && m.pleOrder[pleIdx] == l {
			if pendingUpdate != nil {
				ip := mtlInjectParams{uint32(m.hidden), uint32(m.streams)}
				m.appendOpLocked(C.Q4_PIPE_INJECT, (width+255)/256, batch, 256,
					[]*mtlBuf{m.streamsBuf, pendingUpdate, m.injGateBuf}, nil, unsafe.Pointer(&ip), unsafe.Sizeof(ip))
				m.appendBarrierLocked()
				pendingUpdate = nil
			}
			pl := m.pleLayers[l]
			embOff := pleIdx * maxP * pleEmbed
			// key + value run CONCURRENTLY (sharing pre-packed half4 input at B=2)!
			if batch == 2 {
				m.appendPackB2Locked(m.pleEmbStage, pl.embedWidth, embOff)
				m.appendBarrierLocked()
				m.appendQ4MatVecPackedB2Locked(pl.key, m.packB2Buf, m.pleKeyBuf, width, pl.embedWidth, 0, 0)
				m.appendQ4MatVecPackedB2Locked(pl.value, m.packB2Buf, m.pleValBuf, m.hidden, pl.embedWidth, 0, 0)
			} else {
				m.appendQ4MatVecLocked(pl.key, m.pleEmbStage, m.pleKeyBuf, width, pl.embedWidth, batch, embOff, 0, 0)
				m.appendQ4MatVecLocked(pl.value, m.pleEmbStage, m.pleValBuf, m.hidden, pl.embedWidth, batch, embOff, 0, 0)
			}
			m.appendBarrierLocked()
			pp := mtlPLEParams{
				hidden: uint32(m.hidden), streams: uint32(m.streams),
				ngram: uint32(pl.ngram), kernelSize: uint32(pl.kernel),
				invSqrt: float32(1.0 / math.Sqrt(float64(m.hidden))), eps: pl.epsilon,
				saveCkpt: saveFlag,
			}
			m.appendOpLocked(C.Q4_PIPE_PLE_NORM, 2*m.streams, batch, 256,
				[]*mtlBuf{m.pleKeyBuf, m.streamsBuf, m.pleQueryBuf, pl.keyNorm, pl.queryNorm}, nil, unsafe.Pointer(&pp), unsafe.Sizeof(pp))
			m.appendBarrierLocked()
			if grouped {
				for _, g := range groups {
					ppt := pp
					ppt.seqOffset = uint32(g.offset)
					ppt.count = uint32(g.count)
					m.appendOpLocked(C.Q4_PIPE_PLE_UPDATE_CAUSAL, m.streams, 1, 256,
						[]*mtlBuf{m.streamsBuf, m.pleKeyBuf, m.pleQueryBuf, m.pleValBuf, m.pleGatedBuf, pl.convNorm, pl.conv, m.ptrTablesStage},
						[]int{0, 0, 0, 0, 0, 0, 0, pleHistTblOff(pleIdx)}, unsafe.Pointer(&ppt), unsafe.Sizeof(ppt))
				}
				m.appendBarrierLocked()
			} else if prefillCausal && batch > 1 {
				ppt := pp
				ppt.seqOffset = uint32(batch)
				m.appendOpLocked(C.Q4_PIPE_PLE_UPDATE_CAUSAL, m.streams, 1, 256,
					[]*mtlBuf{m.streamsBuf, m.pleKeyBuf, m.pleQueryBuf, m.pleValBuf, m.pleGatedBuf, pl.convNorm, pl.conv, m.ptrTablesStage},
					[]int{0, 0, 0, 0, 0, 0, 0, pleHistTblOff(pleIdx)}, unsafe.Pointer(&ppt), unsafe.Sizeof(ppt))
				m.appendBarrierLocked()
			} else {
				m.appendOpLocked(C.Q4_PIPE_PLE_UPDATE, m.streams, batch, 256,
					[]*mtlBuf{m.streamsBuf, m.pleKeyBuf, m.pleQueryBuf, m.pleValBuf, m.pleGatedBuf, pl.convNorm, pl.conv, m.ptrTablesStage},
					[]int{0, 0, 0, 0, 0, 0, 0, pleHistTblOff(pleIdx)}, unsafe.Pointer(&pp), unsafe.Sizeof(pp))
				m.appendBarrierLocked()
			}
			pleIdx++
		}

		// Attention / DeltaNet pre-mix (fusing previous layer's MoE injection!)
		runResMix(m.mixLayers[l][0], pendingUpdate, true)
		pendingUpdate = nil
		if captureDFlash && m.dflash.tapSlot[l] >= 0 {
			tp := mtlDFlashTapParams{uint32(m.hidden), uint32(len(m.dflash.cfg.TargetLayerIDs)), uint32(m.dflash.tapSlot[l]), uint32(batch)}
			m.appendOpLocked(C.Q4_PIPE_DFLASH_TAP_COPY, (m.hidden+255)/256, batch, 256,
				[]*mtlBuf{m.mixedBuf, m.dflash.tapBuf}, nil, unsafe.Pointer(&tp), unsafe.Sizeof(tp))
		}

		var attnUpdate *mtlBuf
		if m.isDelta[l] {
			dl := m.deltaLayers[l]
			// ALL FOUR DeltaNet input projections (qkv, z, a, b) run CONCURRENTLY (sharing pre-packed half4 at B=2)!
			if batch == 2 {
				m.appendPackB2Locked(m.mixedBuf, m.hidden, 0)
				m.appendBarrierLocked()
				m.appendQ4MatVecPackedB2Locked(dl.qkv, m.packB2Buf, m.deltaQKVBuf, qkvRows, m.hidden, 0, 0)
				m.appendQ4MatVecPackedB2Locked(dl.z, m.packB2Buf, m.deltaZBuf, valDim, m.hidden, 0, 0)
				m.appendQ4MatVecPackedB2Locked(dl.a, m.packB2Buf, m.deltaABuf, m.deltaShape.valueHeads, m.hidden, 0, 0)
				m.appendQ4MatVecPackedB2Locked(dl.b, m.packB2Buf, m.deltaBBuf, m.deltaShape.valueHeads, m.hidden, 0, 0)
			} else {
				m.appendQ4MatVecLocked(dl.qkv, m.mixedBuf, m.deltaQKVBuf, qkvRows, m.hidden, batch, 0, 0, 0)
				m.appendQ4MatVecLocked(dl.z, m.mixedBuf, m.deltaZBuf, valDim, m.hidden, batch, 0, 0, 0)
				m.appendQ4MatVecLocked(dl.a, m.mixedBuf, m.deltaABuf, m.deltaShape.valueHeads, m.hidden, batch, 0, 0, 0)
				m.appendQ4MatVecLocked(dl.b, m.mixedBuf, m.deltaBBuf, m.deltaShape.valueHeads, m.hidden, batch, 0, 0, 0)
			}
			m.appendBarrierLocked()
			fp16D := uint32(0)
			if sessions[0].fp16Delta {
				fp16D = 1
			}
			dp := mtlDeltaParams{
				keyHeads: uint32(m.deltaShape.keyHeads), valueHeads: uint32(m.deltaShape.valueHeads),
				keyWidth: uint32(m.deltaShape.keyWidth), valueWidth: uint32(m.deltaShape.valueWidth),
				qkvRows: uint32(qkvRows), convWidth: uint32(m.deltaShape.convWidth),
				eps: dl.epsilon, siluGate: dl.siluGate, fp16State: fp16D, batch: uint32(batch),
				saveCkpt: saveFlag,
			}
			if grouped {
				for _, g := range groups {
					gdp := dp
					gdp.seqOffset = uint32(g.offset)
					gdp.batch = uint32(g.count)
					m.appendOpLocked(C.Q4_PIPE_DELTA_CONV_CAUSAL, m.deltaShape.keyHeads+m.deltaShape.valueHeads, 1, 128,
						[]*mtlBuf{m.deltaQKVBuf, m.ptrTablesStage, dl.conv, m.deltaConvBuf, m.deltaDotBuf,
							m.deltaABuf, m.deltaBBuf, dl.aLog, dl.dtBias, m.deltaDecBuf, m.deltaBetaBuf},
						[]int{0, deltaConvTblOff(l), 0, 0, 0, 0, 0, 0, 0, 0, 0}, unsafe.Pointer(&gdp), unsafe.Sizeof(gdp))
				}
				m.appendBarrierLocked()
				for _, g := range groups {
					gdp := dp
					gdp.seqOffset = uint32(g.offset)
					gdp.batch = uint32(g.count)
					m.appendOpLocked(C.Q4_PIPE_DELTA_RECUR_CAUSAL, m.deltaShape.valueHeads*2, 1, 256,
						[]*mtlBuf{m.deltaConvBuf, m.deltaDotBuf, m.deltaDecBuf, m.deltaBetaBuf,
							m.ptrTablesStage, m.ptrTablesStage, m.deltaGateBuf},
						[]int{0, 0, 0, 0, deltaRecTblOff(l), deltaRecTblOff(l), 0}, unsafe.Pointer(&gdp), unsafe.Sizeof(gdp))
				}
				m.appendBarrierLocked()
			} else if prefillCausal && batch > 1 {
				m.appendOpLocked(C.Q4_PIPE_DELTA_CONV_CAUSAL, m.deltaShape.keyHeads+m.deltaShape.valueHeads, 1, 128,
					[]*mtlBuf{m.deltaQKVBuf, m.ptrTablesStage, dl.conv, m.deltaConvBuf, m.deltaDotBuf,
						m.deltaABuf, m.deltaBBuf, dl.aLog, dl.dtBias, m.deltaDecBuf, m.deltaBetaBuf},
					[]int{0, deltaConvTblOff(l), 0, 0, 0, 0, 0, 0, 0, 0, 0}, unsafe.Pointer(&dp), unsafe.Sizeof(dp))
				m.appendBarrierLocked()
				if batch >= 32 && saveFlag == 0 && m.deltaShape.keyWidth == 128 && m.deltaShape.valueWidth == 128 && metalDeltaNetWYPrefillEnabled() && m.ensureDeltaWYScratchLocked(batch/32, m.deltaShape.valueHeads) == nil {
					numChunks := batch / 32
					m.appendOpLocked(mtlPipeDeltaWYPrep, m.deltaShape.valueHeads, numChunks, 128,
						[]*mtlBuf{m.deltaConvBuf, m.deltaDotBuf, m.deltaDecBuf, m.deltaBetaBuf,
							m.deltaWYBuf, m.deltaWYMetaBuf}, nil, unsafe.Pointer(&dp), unsafe.Sizeof(dp))
					m.appendBarrierLocked()
					m.appendOpLocked(mtlPipeDeltaWYScan, m.deltaShape.valueHeads*4, 1, 128,
						[]*mtlBuf{m.deltaConvBuf, m.deltaDotBuf, m.deltaDecBuf, m.deltaBetaBuf,
							m.ptrTablesStage, m.ptrTablesStage, m.deltaGateBuf, m.deltaWYBuf, m.deltaWYMetaBuf},
						[]int{0, 0, 0, 0, deltaRecTblOff(l), deltaRecTblOff(l), 0, 0, 0}, unsafe.Pointer(&dp), unsafe.Sizeof(dp))
				} else {
					m.appendOpLocked(C.Q4_PIPE_DELTA_RECUR_CAUSAL, m.deltaShape.valueHeads*2, 1, 256,
						[]*mtlBuf{m.deltaConvBuf, m.deltaDotBuf, m.deltaDecBuf, m.deltaBetaBuf,
							m.ptrTablesStage, m.ptrTablesStage, m.deltaGateBuf},
						[]int{0, 0, 0, 0, deltaRecTblOff(l), deltaRecTblOff(l), 0}, unsafe.Pointer(&dp), unsafe.Sizeof(dp))
				}
				m.appendBarrierLocked()
			} else {
				m.appendOpLocked(C.Q4_PIPE_DELTA_CONV, m.deltaShape.keyHeads+m.deltaShape.valueHeads, batch, 128,
					[]*mtlBuf{m.deltaQKVBuf, m.ptrTablesStage, dl.conv, m.deltaConvBuf, m.deltaDotBuf,
						m.deltaABuf, m.deltaBBuf, dl.aLog, dl.dtBias, m.deltaDecBuf, m.deltaBetaBuf},
					[]int{0, deltaConvTblOff(l), 0, 0, 0, 0, 0, 0, 0, 0, 0}, unsafe.Pointer(&dp), unsafe.Sizeof(dp))
				m.appendBarrierLocked()
				m.appendOpLocked(C.Q4_PIPE_DELTA_RECUR, m.deltaShape.valueHeads*2, batch, 256,
					[]*mtlBuf{m.deltaConvBuf, m.deltaDotBuf, m.deltaDecBuf, m.deltaBetaBuf,
						m.ptrTablesStage, m.ptrTablesStage, m.deltaGateBuf},
					[]int{0, 0, 0, 0, deltaRecTblOff(l), deltaRecTblOff(l), 0}, unsafe.Pointer(&dp), unsafe.Sizeof(dp))
				m.appendBarrierLocked()
			}
			m.appendOpLocked(C.Q4_PIPE_DELTA_OUT_GATE, m.deltaShape.valueHeads, batch, 128,
				[]*mtlBuf{m.deltaGateBuf, m.deltaZBuf, dl.norm}, nil, unsafe.Pointer(&dp), unsafe.Sizeof(dp))
			m.appendBarrierLocked()
			if batch == 2 {
				m.appendPackB2Locked(m.deltaGateBuf, valDim, 0)
				m.appendBarrierLocked()
				m.appendQ4MatVecPackedB2Locked(dl.output, m.packB2Buf, m.deltaOutBuf, m.hidden, valDim, 0, 0)
			} else {
				m.appendQ4MatVecLocked(dl.output, m.deltaGateBuf, m.deltaOutBuf, m.hidden, valDim, batch, 0, 0, 0)
			}
			m.appendBarrierLocked()
			if loraActive {
				runLoRA(m.deltaGateBuf, nil, m.deltaOutBuf, l*backend.RecurrentMoELoRATargetCount+backend.RecurrentMoELoRATargetAttnOut, valDim, m.hidden)
			}
			attnUpdate = m.deltaOutBuf
		} else {
			il := m.idxLayers[l]
			hasIndexer := il.idxQK != nil && m.sparseIndexer && sessions[0].idxKeysBufs[l] != nil && sessions[0].idxSumBuf != nil
			layerSparse := hasIndexer && needSparseSelect
			var idxP mtlIndexerParams
			if hasIndexer {
				prefillFlag := uint32(0)
				if prefillCausal && !grouped {
					prefillFlag = 1
				}
				keyOnlyFlag := uint32(0)
				if !layerSparse {
					keyOnlyFlag = 1
				}
				idxP = mtlIndexerParams{
					hidden:          uint32(m.hidden),
					idxHeads:        uint32(m.idxShape.idxHeads),
					idxWidth:        uint32(m.idxShape.idxWidth),
					rotaryHalf:      uint32(m.idxShape.rotaryHalf),
					rotaryWords:     uint32(rotWords),
					idxBlock:        uint32(m.idxShape.idxBlock),
					idxBudgetBlocks: uint32(idxBudgetBlocks),
					eps:             il.epsilon,
					batch:           uint32(batch),
					prefillCausal:   prefillFlag,
					scoreStride:     uint32(m.idxScoreCap),
					keyOnly:         keyOnlyFlag,
					saveCkpt:        saveFlag,
				}
			}
			// ALL IndexedAttention projections (q, k, v, and optional indexer QK) run CONCURRENTLY!
			if batch == 2 {
				m.appendPackB2Locked(m.mixedBuf, m.hidden, 0)
				if hasIndexer {
					projRows := (m.idxShape.idxHeads + 1) * m.idxShape.idxWidth
					if !layerSparse {
						projRows = m.idxShape.idxWidth
					}
					m.appendOpLocked(C.Q4_PIPE_IDX_PROJ, (projRows+3)/4, batch, 128,
						[]*mtlBuf{il.idxQK, m.mixedBuf, m.idxQKOutBuf}, nil, unsafe.Pointer(&idxP), unsafe.Sizeof(idxP))
				}
				m.appendBarrierLocked()
				m.appendQ4MatVecPackedB2Locked(il.q, m.packB2Buf, m.idxQBuf, 2*attnOut, m.hidden, 0, 0)
				m.appendQ4MatVecPackedB2Locked(il.k, m.packB2Buf, m.idxKBuf, kvDim, m.hidden, 0, 0)
				m.appendQ4MatVecPackedB2Locked(il.v, m.packB2Buf, m.idxVBuf, kvDim, m.hidden, 0, 0)
			} else {
				m.appendQ4MatVecLocked(il.q, m.mixedBuf, m.idxQBuf, 2*attnOut, m.hidden, batch, 0, 0, 0)
				m.appendQ4MatVecLocked(il.k, m.mixedBuf, m.idxKBuf, kvDim, m.hidden, batch, 0, 0, 0)
				m.appendQ4MatVecLocked(il.v, m.mixedBuf, m.idxVBuf, kvDim, m.hidden, batch, 0, 0, 0)
				if hasIndexer {
					projRows := (m.idxShape.idxHeads + 1) * m.idxShape.idxWidth
					if !layerSparse {
						projRows = m.idxShape.idxWidth
					}
					m.appendOpLocked(C.Q4_PIPE_IDX_PROJ, (projRows+3)/4, batch, 128,
						[]*mtlBuf{il.idxQK, m.mixedBuf, m.idxQKOutBuf}, nil, unsafe.Pointer(&idxP), unsafe.Sizeof(idxP))
				}
			}
			m.appendBarrierLocked()

			kvFmt := sessions[0].kvFormat
			if kvFmt == "" {
				kvFmt = backend.RecurrentMoEKVFP32
			}
			sparseFlag := uint32(0)
			if layerSparse {
				sparseFlag = 1
			}
			prefillFlag := uint32(0)
			if prefillCausal && !grouped {
				prefillFlag = 1
			}
			ip := mtlIdxParams{
				heads: uint32(m.idxShape.heads), kvHeads: uint32(m.idxShape.kvHeads),
				width: uint32(m.idxShape.width), rotaryHalf: uint32(m.idxShape.rotaryHalf),
				rotaryWords: uint32(rotWords), eps: il.epsilon,
				scale:  float32(1.0 / math.Sqrt(float64(m.idxShape.width))),
				kvMode: mtlKVMode(kvFmt), batch: uint32(batch),
				sparseActive: sparseFlag,
				idxBudget:    uint32(m.idxShape.idxBudget), idxBlock: uint32(m.idxShape.idxBlock),
				idxBudgetBlocks: uint32(idxBudgetBlocks),
				kvHeadBytes:     uint32(kvFmt.HeadBytes(m.idxShape.width)),
				prefillCausal:   prefillFlag,
			}
			// KV prep (Q/K RMSNorm + RoPE + FP32/FP16/Q8/Q4 append) and Indexer update run CONCURRENTLY!
			m.appendOpLocked(C.Q4_PIPE_IDX_PREP, m.idxShape.heads+m.idxShape.kvHeads, batch, m.idxShape.width,
				[]*mtlBuf{m.idxQBuf, m.idxKBuf, m.idxVBuf, il.queryNorm, il.keyNorm, m.rotaryStage,
					m.ptrTablesStage, m.ptrTablesStage, m.posStage},
				[]int{0, 0, 0, 0, 0, 0, kvKeyTblOff(l), kvValTblOff(l), 0},
				unsafe.Pointer(&ip), unsafe.Sizeof(ip))
			if hasIndexer {
				if grouped {
					for _, g := range groups {
						gIdxP := idxP
						gIdxP.prefillCausal = 1
						gIdxP.seqOffset = uint32(g.offset)
						gIdxP.batch = uint32(g.count)
						gIdxP.saveCkpt = saveFlag
						m.appendOpLocked(C.Q4_PIPE_IDX_UPDATE, 1, 1, 128,
							[]*mtlBuf{m.idxQKOutBuf, il.idxQNorm, il.idxKNorm, m.rotaryStage, m.idxBlockRotStage,
								m.ptrTablesStage, m.ptrTablesStage, m.posStage},
							[]int{0, 0, 0, 0, 0, idxKeysTblOff(l), idxSumTblOff(l), 0},
							unsafe.Pointer(&gIdxP), unsafe.Sizeof(gIdxP))
					}
				} else {
					updateGY := batch
					if prefillCausal {
						updateGY = 1
					}
					m.appendOpLocked(C.Q4_PIPE_IDX_UPDATE, 1, updateGY, 128,
						[]*mtlBuf{m.idxQKOutBuf, il.idxQNorm, il.idxKNorm, m.rotaryStage, m.idxBlockRotStage,
							m.ptrTablesStage, m.ptrTablesStage, m.posStage},
						[]int{0, 0, 0, 0, 0, idxKeysTblOff(l), idxSumTblOff(l), 0},
						unsafe.Pointer(&idxP), unsafe.Sizeof(idxP))
				}
			}
			m.appendBarrierLocked()
			if layerSparse {
				m.appendOpLocked(C.Q4_PIPE_IDX_SCORE, (maxBlocks+255)/256, batch, 256,
					[]*mtlBuf{m.idxQKOutBuf, m.ptrTablesStage, m.posStage, m.idxScoresBuf},
					[]int{0, idxKeysTblOff(l), 0, 0},
					unsafe.Pointer(&idxP), unsafe.Sizeof(idxP))
				m.appendBarrierLocked()
				m.appendIndexerTopKLocked(idxP, batch, maxBlocks)
			}
			attendEst := maxPos + 1
			if layerSparse && m.idxShape.idxBudget > 0 {
				attendEst = m.idxShape.idxBudget + m.idxShape.idxBlock
			}
			m.appendIndexedAttendLocked(ip, batch, kvKeyTblOff(l), kvValTblOff(l), attendEst)
			if batch == 2 {
				m.appendPackB2Locked(m.idxAttnBuf, attnOut, 0)
				m.appendBarrierLocked()
				m.appendQ4MatVecPackedB2Locked(il.output, m.packB2Buf, m.idxOutBuf, m.hidden, attnOut, 0, 0)
			} else {
				m.appendQ4MatVecLocked(il.output, m.idxAttnBuf, m.idxOutBuf, m.hidden, attnOut, batch, 0, 0, 0)
			}
			m.appendBarrierLocked()
			if loraActive {
				runLoRA(m.idxAttnBuf, nil, m.idxOutBuf, l*backend.RecurrentMoELoRATargetCount+backend.RecurrentMoELoRATargetAttnOut, attnOut, m.hidden)
			}
			attnUpdate = m.idxOutBuf
		}

		// MoE pre-mix (fusing attnUpdate injection before RMSNorm!)
		runResMix(m.mixLayers[l][1], attnUpdate, true)

		// Wave A: Shared gate_up + Router BF16 + TQ3 input rotate ALL THREE CONCURRENTLY!
		sh := m.shared[l]
		shp := mtlSharedParams{uint32(m.hidden), uint32(m.sharedWidth), uint32(batch), 1, m.gateSoftcap, m.upSoftcap}
		rp := mtlRouterParams{uint32(m.hidden), uint32(m.numExperts), uint32(m.topK), uint32(batch), normFlag, uint32(l)}
		rotInP := mtlRotateParams{uint32(m.hidden), m.rotRounds, m.gateSoftcap, m.upSoftcap}
		m.appendOpLocked(sharedGUPipe, sharedGUX, bf16Y, 128,
			[]*mtlBuf{sh.gate, sh.up, sh.score, m.mixedBuf, m.sharedActBuf, m.sharedWBuf}, nil, unsafe.Pointer(&shp), unsafe.Sizeof(shp))
		m.appendOpLocked(routerPipe, routerX, bf16Y, 128,
			[]*mtlBuf{m.routers[l], m.mixedBuf, m.routerScrBuf}, nil, unsafe.Pointer(&rp), unsafe.Sizeof(rp))
		m.appendOpLocked(C.Q4_PIPE_TQ3_ROTATE, m.hidden/128, batch, 128,
			[]*mtlBuf{m.mixedBuf, m.expInRotBuf, m.permBuf, m.sign1Buf, m.sign2Buf}, nil, unsafe.Pointer(&rotInP), unsafe.Sizeof(rotInP))
		m.appendBarrierLocked()

		routes := batch * m.topK
		gateP := mtlTQ3Params{uint32(m.expertWidth), uint32(m.hidden), uint32(m.gateBytes), uint32(m.hidden), uint32(m.topK), m.tq3Mode, 1}
		downP := mtlTQ3Params{uint32(m.hidden), uint32(m.expertWidth), uint32(m.downBytes), uint32(m.expertWidth), uint32(m.topK), m.tq3Mode, 0}

		if batch == 1 || m.numExperts > 256 {
			// Wave B: Shared down runs CONCURRENTLY with parallel RouteSelect!
			m.appendOpLocked(sharedDownPipe, sharedDownX, bf16Y, 128,
				[]*mtlBuf{sh.down, m.sharedActBuf, m.sharedWBuf, m.sharedOutBuf}, nil, unsafe.Pointer(&shp), unsafe.Sizeof(shp))
			m.appendOpLocked(C.Q4_PIPE_ROUTE_SELECT, batch, 1, 256,
				[]*mtlBuf{m.routerScrBuf, m.routeIDsBuf, m.routeWBuf, m.statusStage}, nil, unsafe.Pointer(&rp), unsafe.Sizeof(rp))
			m.appendBarrierLocked()

			// Wave C: Fused TQ3 gate+up+SwiGLU (and optional SharedDown LoRA down CONCURRENTLY!)
			m.appendOpLocked(C.Q4_PIPE_TQ3_GATE_UP_MATVEC, (m.expertWidth+3)/4, routes, 128,
				[]*mtlBuf{m.banks[l][0], m.expInRotBuf, m.expGateUpBuf, m.routeIDsBuf, m.centroids}, nil, unsafe.Pointer(&gateP), unsafe.Sizeof(gateP))
			if loraActive {
				lp := mtlLoRAParams{uint32(l*backend.RecurrentMoELoRATargetCount + backend.RecurrentMoELoRATargetSharedDown), uint32(m.sharedWidth), uint32(m.hidden), 1}
				m.appendOpLocked(C.Q4_PIPE_LORA_DOWN_F32, backend.RecurrentMoELoRAMaxRank, batch, 256,
					[]*mtlBuf{m.sharedActBuf, m.sharedWBuf, m.loraTblStage, m.loraMidBuf}, nil, unsafe.Pointer(&lp), unsafe.Sizeof(lp))
			}
			m.appendBarrierLocked()

			// Wave D: 128-pt FWHT rotate only (and optional SharedDown LoRA up CONCURRENTLY!)
			rotActP := mtlRotateParams{uint32(m.expertWidth), m.rotRounds, m.gateSoftcap, m.upSoftcap}
			m.appendOpLocked(C.Q4_PIPE_TQ3_ROTATE, m.expertWidth/128, routes, 128,
				[]*mtlBuf{m.expGateUpBuf, m.expActRotBuf, m.permBuf, m.sign1Buf, m.sign2Buf}, nil, unsafe.Pointer(&rotActP), unsafe.Sizeof(rotActP))
			if loraActive {
				lp := mtlLoRAParams{uint32(l*backend.RecurrentMoELoRATargetCount + backend.RecurrentMoELoRATargetSharedDown), uint32(m.sharedWidth), uint32(m.hidden), 1}
				m.appendOpLocked(C.Q4_PIPE_LORA_UP_BF16, (m.hidden+255)/256, batch, 256,
					[]*mtlBuf{m.loraMidBuf, m.loraTblStage, m.sharedOutBuf}, nil, unsafe.Pointer(&lp), unsafe.Sizeof(lp))
			}
			m.appendBarrierLocked()

			// Wave E: TQ3 down
			downGX := (m.hidden + 7) / 8
			if m.expertWidth == 512 {
				downGX = (m.hidden + 15) / 16
			}
			m.appendOpLocked(C.Q4_PIPE_TQ3_MATVEC, downGX, routes, 128,
				[]*mtlBuf{m.banks[l][1], m.expActRotBuf, m.expPartBuf, m.routeIDsBuf, m.centroids}, nil, unsafe.Pointer(&downP), unsafe.Sizeof(downP))
			m.appendBarrierLocked()
		} else {
			// B > 1 GPU-Indirect Grouped Batched Experts:
			// Wave B1: RouteSelect (~2 us)
			m.appendOpLocked(C.Q4_PIPE_ROUTE_SELECT, batch, 1, 256,
				[]*mtlBuf{m.routerScrBuf, m.routeIDsBuf, m.routeWBuf, m.statusStage}, nil, unsafe.Pointer(&rp), unsafe.Sizeof(rp))
			m.appendBarrierLocked()

			// Wave B2: Shared down runs CONCURRENTLY with 3-bucket GPU expert route grouper (+ optional LoRA down)!
			downSingleGX := (m.hidden + 7) / 8
			if m.expertWidth == 512 {
				downSingleGX = (m.hidden + 15) / 16
			}
			grpP := mtlTQ3GroupParams{
				routes: uint32(routes), numExperts: uint32(m.numExperts),
				gateSingleGX: uint32((m.expertWidth + 3) / 4),
				gatePairGX:   uint32((m.expertWidth + 7) / 8),
				gateMultiGX:  uint32((m.expertWidth + 31) / 32),
				downSingleGX: uint32(downSingleGX),
				downPairGX:   uint32((m.hidden + 7) / 8),
				downMultiGX:  uint32((m.hidden + 31) / 32),
			}
			m.appendOpLocked(sharedDownPipe, sharedDownX, bf16Y, 128,
				[]*mtlBuf{sh.down, m.sharedActBuf, m.sharedWBuf, m.sharedOutBuf}, nil, unsafe.Pointer(&shp), unsafe.Sizeof(shp))
			m.appendOpLocked(C.Q4_PIPE_TQ3_GROUP_ROUTES, 1, 1, 256,
				[]*mtlBuf{m.routeIDsBuf, m.tq3TilesBuf, m.tq3PairTilesBuf, m.tq3MultiTilesBuf, m.tq3Multi16TilesBuf, m.tq3IndirectBuf}, nil, unsafe.Pointer(&grpP), unsafe.Sizeof(grpP))
			if loraActive {
				lp := mtlLoRAParams{uint32(l*backend.RecurrentMoELoRATargetCount + backend.RecurrentMoELoRATargetSharedDown), uint32(m.sharedWidth), uint32(m.hidden), 1}
				m.appendOpLocked(C.Q4_PIPE_LORA_DOWN_F32, backend.RecurrentMoELoRAMaxRank, batch, 256,
					[]*mtlBuf{m.sharedActBuf, m.sharedWBuf, m.loraTblStage, m.loraMidBuf}, nil, unsafe.Pointer(&lp), unsafe.Sizeof(lp))
			}
			m.appendBarrierLocked()

			// Wave C: Indirect single (rem==1) + pair (rem==2) + multi (3..8) + multi16 (9..16) fused TQ3 gate_up+SwiGLU CONCURRENTLY!
			m.appendIndirectOpLocked(C.Q4_PIPE_TQ3_GATE_UP_SINGLE, m.tq3IndirectBuf, 0, 128,
				[]*mtlBuf{m.banks[l][0], m.expInRotBuf, m.expGateUpBuf, m.tq3TilesBuf, m.centroids}, nil, unsafe.Pointer(&gateP), unsafe.Sizeof(gateP))
			m.appendIndirectOpLocked(C.Q4_PIPE_TQ3_GATE_UP_PAIR, m.tq3IndirectBuf, 12, 128,
				[]*mtlBuf{m.banks[l][0], m.expInRotBuf, m.expGateUpBuf, m.tq3PairTilesBuf, m.centroids}, nil, unsafe.Pointer(&gateP), unsafe.Sizeof(gateP))
			if batch >= 3 {
				m.appendIndirectOpLocked(C.Q4_PIPE_TQ3_GATE_UP_MULTI, m.tq3IndirectBuf, 24, 128,
					[]*mtlBuf{m.banks[l][0], m.expInRotBuf, m.expGateUpBuf, m.tq3MultiTilesBuf, m.centroids}, nil, unsafe.Pointer(&gateP), unsafe.Sizeof(gateP))
			}
			if batch >= 9 {
				m.appendIndirectOpLocked(C.Q4_PIPE_TQ3_GATE_UP_MULTI16, m.tq3IndirectBuf, 36, 128,
					[]*mtlBuf{m.banks[l][0], m.expInRotBuf, m.expGateUpBuf, m.tq3Multi16TilesBuf, m.centroids}, nil, unsafe.Pointer(&gateP), unsafe.Sizeof(gateP))
			}
			if loraActive {
				lp := mtlLoRAParams{uint32(l*backend.RecurrentMoELoRATargetCount + backend.RecurrentMoELoRATargetSharedDown), uint32(m.sharedWidth), uint32(m.hidden), 1}
				m.appendOpLocked(C.Q4_PIPE_LORA_UP_BF16, (m.hidden+255)/256, batch, 256,
					[]*mtlBuf{m.loraMidBuf, m.loraTblStage, m.sharedOutBuf}, nil, unsafe.Pointer(&lp), unsafe.Sizeof(lp))
			}
			m.appendBarrierLocked()

			// Wave D: 128-pt FWHT rotate only
			rotActP := mtlRotateParams{uint32(m.expertWidth), m.rotRounds, m.gateSoftcap, m.upSoftcap}
			m.appendOpLocked(C.Q4_PIPE_TQ3_ROTATE, m.expertWidth/128, routes, 128,
				[]*mtlBuf{m.expGateUpBuf, m.expActRotBuf, m.permBuf, m.sign1Buf, m.sign2Buf}, nil, unsafe.Pointer(&rotActP), unsafe.Sizeof(rotActP))
			m.appendBarrierLocked()

			// Wave E: Indirect single + pair + multi + multi16 TQ3 down CONCURRENTLY!
			m.appendIndirectOpLocked(C.Q4_PIPE_TQ3_SINGLE, m.tq3IndirectBuf, 48, 128,
				[]*mtlBuf{m.banks[l][1], m.expActRotBuf, m.expPartBuf, m.tq3TilesBuf, m.centroids}, nil, unsafe.Pointer(&downP), unsafe.Sizeof(downP))
			m.appendIndirectOpLocked(C.Q4_PIPE_TQ3_PAIR, m.tq3IndirectBuf, 60, 128,
				[]*mtlBuf{m.banks[l][1], m.expActRotBuf, m.expPartBuf, m.tq3PairTilesBuf, m.centroids}, nil, unsafe.Pointer(&downP), unsafe.Sizeof(downP))
			if batch >= 3 {
				m.appendIndirectOpLocked(C.Q4_PIPE_TQ3_MULTI, m.tq3IndirectBuf, 72, 128,
					[]*mtlBuf{m.banks[l][1], m.expActRotBuf, m.expPartBuf, m.tq3MultiTilesBuf, m.centroids}, nil, unsafe.Pointer(&downP), unsafe.Sizeof(downP))
			}
			if batch >= 9 {
				m.appendIndirectOpLocked(C.Q4_PIPE_TQ3_MULTI16, m.tq3IndirectBuf, 84, 128,
					[]*mtlBuf{m.banks[l][1], m.expActRotBuf, m.expPartBuf, m.tq3Multi16TilesBuf, m.centroids}, nil, unsafe.Pointer(&downP), unsafe.Sizeof(downP))
			}
			m.appendBarrierLocked()
		}

		// Wave F: Weighted expert reduce + shared bias
		redP := mtlReduceParams{uint32(m.hidden), uint32(m.topK), 1}
		m.appendOpLocked(C.Q4_PIPE_EXPERT_REDUCE, (m.hidden/4+255)/256, batch, 256,
			[]*mtlBuf{m.expPartBuf, m.routeWBuf, m.sharedOutBuf, m.expOutBuf}, nil, unsafe.Pointer(&redP), unsafe.Sizeof(redP))
		m.appendBarrierLocked()
		pendingUpdate = m.expOutBuf
	}

	// 3. Final readout (completely skipped when allSkip == true!).
	if allSkip && injectFinalStreams && pendingUpdate != nil {
		ip := mtlInjectParams{uint32(m.hidden), uint32(m.streams)}
		m.appendOpLocked(C.Q4_PIPE_INJECT, (width+255)/256, batch, 256,
			[]*mtlBuf{m.streamsBuf, pendingUpdate, m.injGateBuf}, nil, unsafe.Pointer(&ip), unsafe.Sizeof(ip))
	}
	if !allSkip {
		runResMix(m.readoutMix, pendingUpdate, false)
		if !wantFull && !wantTopK && !wantSel {
			// Greedy-only readout: chunk by <=8 to stay on zero-logitsBuf persistent fused kernels even at B=16!
			for off := 0; off < batch; off += 8 {
				chunk := min(8, batch-off)
				if chunk == 1 || chunk == 2 {
					blocks := min(1280, max(1, (m.vocabRows+7)/8))
					vg := mtlVocabGreedyParams{uint32(m.vocabRows), uint32(m.hidden), uint32(off * m.hidden), uint32(blocks)}
					if chunk == 1 {
						m.appendOpLocked(C.Q4_PIPE_VOCAB_GREEDY_B1, blocks, 1, 128,
							[]*mtlBuf{m.vocabBuf, m.mixedBuf, m.argmaxPart}, nil, unsafe.Pointer(&vg), unsafe.Sizeof(vg))
					} else {
						m.appendPackB2Locked(m.mixedBuf, m.hidden, off*m.hidden)
						m.appendBarrierLocked()
						m.appendOpLocked(C.Q4_PIPE_VOCAB_GREEDY_B2, blocks, 1, 128,
							[]*mtlBuf{m.vocabBuf, m.packB2Buf, m.argmaxPart}, nil, unsafe.Pointer(&vg), unsafe.Sizeof(vg))
					}
					m.appendBarrierLocked()
					vp := mtlVocabParams{uint32(m.vocabRows), uint32(blocks), 0, uint32(off), uint32(off)}
					m.appendOpLocked(C.Q4_PIPE_VOCAB_ARGMAX_FINAL, 1, chunk, 128,
						[]*mtlBuf{m.argmaxPart, m.choicesStage}, nil, unsafe.Pointer(&vp), unsafe.Sizeof(vp))
				} else {
					blocks := min(1280, max(1, (m.vocabRows+31)/32))
					vg8 := mtlVocabGreedyB8Params{uint32(m.vocabRows), uint32(m.hidden), uint32(off * m.hidden), uint32(blocks), uint32(chunk)}
					m.appendOpLocked(C.Q4_PIPE_VOCAB_GREEDY_B8, blocks, 1, 128,
						[]*mtlBuf{m.vocabBuf, m.mixedBuf, m.argmaxPart}, nil, unsafe.Pointer(&vg8), unsafe.Sizeof(vg8))
					m.appendBarrierLocked()
					vp := mtlVocabParams{uint32(m.vocabRows), uint32(blocks), 0, uint32(off), uint32(off)}
					m.appendOpLocked(C.Q4_PIPE_VOCAB_ARGMAX_FINAL, 1, chunk, 128,
						[]*mtlBuf{m.argmaxPart, m.choicesStage}, nil, unsafe.Pointer(&vp), unsafe.Sizeof(vp))
				}
				if off+8 < batch {
					m.appendBarrierLocked()
				}
			}
		} else {
			for off := 0; off < batch; off += m.logitCap {
				chunk := min(m.logitCap, batch-off)
				if chunk == 2 {
					m.appendPackB2Locked(m.mixedBuf, m.hidden, off*m.hidden)
					m.appendBarrierLocked()
					m.appendQ4MatVecPackedB2Locked(m.vocabBuf, m.packB2Buf, m.logitsBuf, m.vocabRows, m.hidden, 0, 0)
				} else {
					m.appendQ4MatVecLocked(m.vocabBuf, m.mixedBuf, m.logitsBuf, m.vocabRows, m.hidden, chunk, off*m.hidden, 0, 0)
				}
				m.appendBarrierLocked()
				if wantSel {
					vp := mtlVocabParams{uint32(m.vocabRows), 1, backend.RecurrentMoEBatchMaxSelectedLogits, uint32(off), uint32(off)}
					m.appendOpLocked(C.Q4_PIPE_VOCAB_GATHER_SEL, chunk, 1, backend.RecurrentMoEBatchMaxSelectedLogits,
						[]*mtlBuf{m.logitsBuf, m.selIDsStage, m.selCountsStage, m.selValsStage}, nil, unsafe.Pointer(&vp), unsafe.Sizeof(vp))
				}
				if wantTopK || wantSel {
					blocks := min(metalRecurrentMoETopKBlocks, max(1, (m.vocabRows+255)/256))
					vp := mtlVocabParams{uint32(m.vocabRows), uint32(blocks), backend.RecurrentMoEBatchMaxSelectedLogits, uint32(off), uint32(off)}
					m.appendOpLocked(C.Q4_PIPE_VOCAB_TOPK_PARTIAL, blocks, chunk, 256,
						[]*mtlBuf{m.logitsBuf, m.topkPartBuf}, nil, unsafe.Pointer(&vp), unsafe.Sizeof(vp))
					m.appendBarrierLocked()
					m.appendOpLocked(C.Q4_PIPE_VOCAB_TOPK_FINAL, 1, chunk, 256,
						[]*mtlBuf{m.topkPartBuf, m.topkOutStage, m.choicesStage}, nil, unsafe.Pointer(&vp), unsafe.Sizeof(vp))
				} else {
					blocks := min(128, max(1, (m.vocabRows+127)/128))
					vp := mtlVocabParams{uint32(m.vocabRows), uint32(blocks), 0, uint32(off), uint32(off)}
					m.appendOpLocked(C.Q4_PIPE_VOCAB_ARGMAX_PARTIAL, blocks, chunk, 128,
						[]*mtlBuf{m.logitsBuf, m.argmaxPart}, nil, unsafe.Pointer(&vp), unsafe.Sizeof(vp))
					m.appendBarrierLocked()
					m.appendOpLocked(C.Q4_PIPE_VOCAB_ARGMAX_FINAL, 1, chunk, 128,
						[]*mtlBuf{m.argmaxPart, m.choicesStage}, nil, unsafe.Pointer(&vp), unsafe.Sizeof(vp))
				}
				if off+m.logitCap < batch {
					m.appendBarrierLocked()
				}
			}
		}
	}

	if captureDFlash && !saveCkpt && !grouped {
		m.appendBarrierLocked()
		m.appendDFlashCommitContextLocked(sessions[0], dflashStartPos, batch)
	}

	if _, err := m.execOpsLocked(); err != nil {
		return nil, err
	}

	if statusDst[0] != metalRecurrentMoERouterOK {
		bad := int(statusDst[0])
		return nil, fmt.Errorf("Metal RecurrentMoE router layer %d non-finite expert %d", bad/m.numExperts, bad%m.numExperts)
	}

	results := make([]backend.RecurrentMoEBatchStepResult, batch)
	if !grouped {
		if prefillCausal {
			sessions[0].kvPos += batch
		} else {
			for _, s := range sessions {
				s.kvPos++
				if batch > 1 && s.dflash != nil {
					s.closeDFlashLocked()
				}
				if s.mtp != nil {
					s.mtp.anchored = false
				}
			}
		}
	}
	if !allSkip {
		chSrc := unsafe.Slice((*int32)(C.eos_mtl_recurrentMoE_contents(m.choicesStage.ptr)), maxB*2)
		for b := range batch {
			tok, inv := chSrc[2*b], chSrc[2*b+1]
			if inv != math.MaxInt32 || tok < 0 || int(tok) >= m.vocabRows {
				return nil, fmt.Errorf("Metal RecurrentMoE slot %d non-finite vocab logit %d", b, inv)
			}
			results[b].GreedyToken = tok
		}
		if wantTopK {
			topSrc := unsafe.Slice((*uint32)(C.eos_mtl_recurrentMoE_contents(m.topkOutStage.ptr)), batch*metalRecurrentMoETopKWords)
			for b := range batch {
				k := min(items[b].TopK, m.vocabRows)
				if k <= 0 {
					continue
				}
				base := b * metalRecurrentMoETopKWords
				ids := make([]int32, k)
				vals := make([]float32, k)
				for j := range k {
					ids[j] = int32(topSrc[base+j])
					vals[j] = math.Float32frombits(topSrc[base+64+j])
				}
				results[b].TopKIDs = ids
				results[b].TopKLogits = vals
				results[b].LogitMax = math.Float32frombits(topSrc[base+128])
				results[b].LogZ = math.Float32frombits(topSrc[base+129])
				results[b].Entropy = math.Float32frombits(topSrc[base+130])
			}
		}
		if wantSel {
			selSrc := unsafe.Slice((*float32)(C.eos_mtl_recurrentMoE_contents(m.selValsStage.ptr)), maxB*backend.RecurrentMoEBatchMaxSelectedLogits)
			for b := range batch {
				n := len(items[b].SelectedLogits)
				if n == 0 {
					continue
				}
				vals := make([]float32, n)
				copy(vals, selSrc[b*backend.RecurrentMoEBatchMaxSelectedLogits:b*backend.RecurrentMoEBatchMaxSelectedLogits+n])
				results[b].SelectedValues = vals
			}
		}
		if wantFull {
			if batch <= m.logitCap {
				logSrc := unsafe.Slice((*float32)(C.eos_mtl_recurrentMoE_contents(m.logitsBuf.ptr)), batch*m.vocabRows)
				for b := range batch {
					if !items[b].NeedLogits {
						continue
					}
					out := make([]float32, m.vocabRows)
					copy(out, logSrc[b*m.vocabRows:(b+1)*m.vocabRows])
					results[b].Logits = out
				}
			} else {
				// Recompute earlier vocab chunks only if full logits were requested across > logitCap slots.
				lastOff := ((batch - 1) / m.logitCap) * m.logitCap
				for off := lastOff; off >= 0; off -= m.logitCap {
					chunk := min(m.logitCap, batch-off)
					need := false
					for b := off; b < off+chunk; b++ {
						if items[b].NeedLogits {
							need = true
							break
						}
					}
					if !need {
						continue
					}
					if off < lastOff {
						m.ops = m.ops[:0]
						m.useRes = m.useRes[:0]
						m.useWritable = m.useWritable[:0]
						m.appendQ4MatVecLocked(m.vocabBuf, m.mixedBuf, m.logitsBuf, m.vocabRows, m.hidden, chunk, off*m.hidden, 0, 0)
						if _, err := m.execOpsLocked(); err != nil {
							return nil, err
						}
					}
					logSrc := unsafe.Slice((*float32)(C.eos_mtl_recurrentMoE_contents(m.logitsBuf.ptr)), chunk*m.vocabRows)
					for b := off; b < off+chunk; b++ {
						if !items[b].NeedLogits {
							continue
						}
						out := make([]float32, m.vocabRows)
						copy(out, logSrc[(b-off)*m.vocabRows:(b-off+1)*m.vocabRows])
						results[b].Logits = out
					}
				}
			}
		}
		m.stats.VocabHeadEvaluations += uint64(batch)
	}

	m.stats.RoutedDecodeTokens += uint64(batch)
	m.stats.RoutedDecodeNanos += uint64(time.Since(started))
	m.stats.ExpertEvaluations += uint64(m.numLayers * batch * m.topK)
	return results, nil
}

// ForwardVocabHead & ForwardGreedyVocabHead satisfy eosruntime.RecurrentMoEVocabHead / recurrentMoEGreedyVocabHead.
func (m *RecurrentMoEResident) ForwardVocabHead(logits, input []float32) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.ensureScratchLocked(); err != nil {
		return err
	}
	if err := m.flushPendingMTPAnchorLocked(); err != nil {
		return err
	}
	if err := m.flushPendingDFlashLocked(); err != nil {
		return err
	}
	copy(unsafe.Slice((*float32)(C.eos_mtl_recurrentMoE_contents(m.inputStage.ptr)), m.hidden), input)
	m.ops = m.ops[:0]
	m.useRes = m.useRes[:0]
	m.useWritable = m.useWritable[:0]
	m.appendQ4MatVecLocked(m.vocabBuf, m.inputStage, m.logitsBuf, m.vocabRows, m.hidden, 1, 0, 0, 0)
	if _, err := m.execOpsLocked(); err != nil {
		return err
	}
	copy(logits, unsafe.Slice((*float32)(C.eos_mtl_recurrentMoE_contents(m.logitsBuf.ptr)), m.vocabRows))
	m.stats.VocabHeadEvaluations++
	return nil
}

func (m *RecurrentMoEResident) ForwardGreedyVocabHead(input []float32) (int32, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.ensureScratchLocked(); err != nil {
		return 0, err
	}
	if err := m.flushPendingMTPAnchorLocked(); err != nil {
		return 0, err
	}
	copy(unsafe.Slice((*float32)(C.eos_mtl_recurrentMoE_contents(m.inputStage.ptr)), m.hidden), input)
	m.ops = m.ops[:0]
	m.useRes = m.useRes[:0]
	m.useWritable = m.useWritable[:0]
	blocks := min(1280, max(1, (m.vocabRows+7)/8))
	vg := mtlVocabGreedyParams{uint32(m.vocabRows), uint32(m.hidden), 0, uint32(blocks)}
	m.appendOpLocked(C.Q4_PIPE_VOCAB_GREEDY_B1, blocks, 1, 128,
		[]*mtlBuf{m.vocabBuf, m.inputStage, m.argmaxPart}, nil, unsafe.Pointer(&vg), unsafe.Sizeof(vg))
	m.appendBarrierLocked()
	vp := mtlVocabParams{uint32(m.vocabRows), uint32(blocks), 0, 0, 0}
	m.appendOpLocked(C.Q4_PIPE_VOCAB_ARGMAX_FINAL, 1, 1, 128,
		[]*mtlBuf{m.argmaxPart, m.choicesStage}, nil, unsafe.Pointer(&vp), unsafe.Sizeof(vp))
	if _, err := m.execOpsLocked(); err != nil {
		return 0, err
	}
	ch := unsafe.Slice((*int32)(C.eos_mtl_recurrentMoE_contents(m.choicesStage.ptr)), 2)
	m.stats.VocabHeadEvaluations++
	return ch[0], nil
}

// Residual / DeltaNet / Indexed / ResidentExpert fallback interface adapters (for non-resident host prefill).
func (m *RecurrentMoEResident) ForwardResident(_ int, _, _ []float32, _ []backend.ExpertRoute) error {
	return fmt.Errorf("Metal RecurrentMoE uses full resident batched path")
}
func (m *RecurrentMoEResident) ForwardResidentBlock(_ int, _, _ []float32, _ []backend.ExpertRoute) error {
	return fmt.Errorf("Metal RecurrentMoE uses full resident batched path")
}
func (m *RecurrentMoEResident) ForwardResidentBlockWithRouter(_ int, _, _ []float32, _ func([]float32) ([]backend.ExpertRoute, error)) error {
	return fmt.Errorf("Metal RecurrentMoE uses full resident batched path")
}
func (m *RecurrentMoEResident) ForwardDeltaNetPrefill(_ int, _, _, _, _ []float32) error {
	return fmt.Errorf("Metal RecurrentMoE uses full resident prefill path")
}
func (m *RecurrentMoEResident) ForwardResidualMix(_ int, _ bool, _, _, _ []float32) error {
	return fmt.Errorf("Metal RecurrentMoE uses full resident prefill path")
}
func (m *RecurrentMoEResident) ForwardIndexedAttention(_ int, _, _, _, _, _ []float32, _, _ []int32) error {
	return fmt.Errorf("Metal RecurrentMoE uses full resident prefill path")
}

// profileStageGPU measures isolated Metal GPU execution time (in ms, scaled to 40 layers)
// for each major stage of RecurrentMoE-35B-A3B at the given batch size.
func (m *RecurrentMoEResident) profileStageGPU(sessions []*metalRecurrentMoESession) (map[string]float64, error) {
	batch := len(sessions)
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.ensureScratchLocked(); err != nil {
		return nil, err
	}
	m.useRes = m.useRes[:0]
	m.useWritable = m.useWritable[:0]
	for _, s := range sessions {
		if s.deltaBuf != nil {
			m.useRes = append(m.useRes, s.deltaBuf.ptr)
			m.useWritable = append(m.useWritable, 1)
		}
		for _, l := range s.idxLayersList {
			if s.kvBufs[l] != nil {
				m.useRes = append(m.useRes, s.kvBufs[l].ptr)
				m.useWritable = append(m.useWritable, 1)
			}
			if s.idxKeysBufs[l] != nil {
				m.useRes = append(m.useRes, s.idxKeysBufs[l].ptr)
				m.useWritable = append(m.useWritable, 1)
			}
		}
		if s.idxSumBuf != nil {
			m.useRes = append(m.useRes, s.idxSumBuf.ptr)
			m.useWritable = append(m.useWritable, 1)
		}
		if s.pleBuf != nil {
			m.useRes = append(m.useRes, s.pleBuf.ptr)
			m.useWritable = append(m.useWritable, 1)
		}
	}
	run := func(build func()) (float64, error) {
		m.ops = m.ops[:0]
		build()
		for range 3 {
			if _, err := m.execOpsLocked(); err != nil {
				return 0, err
			}
		}
		const iters = 10
		var sum float64
		for range iters {
			g, err := m.execOpsLocked()
			if err != nil {
				return 0, err
			}
			sum += g
		}
		return sum / iters, nil
	}

	width := m.streams * m.hidden
	qkvRows := (2*m.deltaShape.keyHeads + m.deltaShape.valueHeads) * m.deltaShape.keyWidth
	valDim := m.deltaShape.valueHeads * m.deltaShape.valueWidth
	attnOut := m.idxShape.heads * m.idxShape.width
	kvDim := m.idxShape.kvHeads * m.idxShape.width
	invStreams := float32(1.0 / float64(m.streams))
	routerPipe, sharedGUPipe, sharedDownPipe := C.Q4_PIPE_ROUTER_BF16_B8, C.Q4_PIPE_SHARED_GATE_UP_B8, C.Q4_PIPE_SHARED_DOWN_B8
	routerX, sharedGUX, sharedDownX := (m.numExperts+7)/8, (m.sharedWidth+7)/8+1, (m.hidden+31)/32
	if batch == 1 {
		routerPipe, sharedGUPipe, sharedDownPipe = C.Q4_PIPE_ROUTER_BF16_B1, C.Q4_PIPE_SHARED_GATE_UP_B1, C.Q4_PIPE_SHARED_DOWN_B1
		routerX, sharedGUX, sharedDownX = (m.numExperts+7)/8, (m.sharedWidth+1+3)/4, (m.hidden+7)/8
	} else if batch == 2 {
		routerPipe, sharedGUPipe, sharedDownPipe = C.Q4_PIPE_ROUTER_BF16_B2_B4, C.Q4_PIPE_SHARED_GATE_UP_B2_B4, C.Q4_PIPE_SHARED_DOWN_B2_B4
		routerX, sharedGUX, sharedDownX = (m.numExperts+3)/4, (m.sharedWidth+1+3)/4, (m.hidden+3)/4
	} else if batch <= 8 {
		routerPipe, sharedGUPipe, sharedDownPipe = C.Q4_PIPE_ROUTER_BF16_B4, C.Q4_PIPE_SHARED_GATE_UP_B4, C.Q4_PIPE_SHARED_DOWN_B4
	}
	out := make(map[string]float64)
	var err error
	// 1. ResidualMix (81x)
	if out["ResidualMix_81x"], err = run(func() {
		for l := range 4 {
			for k := range 2 {
				mix := m.mixLayers[l][k]
				np := mtlResNormParams{uint32(m.hidden), uint32(m.streams), mix.epsilon, 1}
				m.appendOpLocked(C.Q4_PIPE_RES_ADD_NORM, m.streams, batch, 256,
					[]*mtlBuf{m.streamsBuf, m.expOutBuf, m.injGateBuf, mix.norm, m.normedBuf}, nil, unsafe.Pointer(&np), unsafe.Sizeof(np))
				m.appendBarrierLocked()
				cp := mtlResCombineParams{uint32(m.hidden), uint32(m.streams), uint32(batch)}
				if batch >= 3 && batch <= 8 && width >= 2048 && (width&127) == 0 && m.resRank <= 512 {
					m.appendPackBXLocked(m.normedBuf, width, batch, 0)
					m.appendOpLocked(C.Q4_PIPE_RES_INJ_GATE, m.streams, (batch+7)/8, 256,
						[]*mtlBuf{m.normedBuf, mix.injection, m.injGateBuf}, nil, unsafe.Pointer(&cp), unsafe.Sizeof(cp))
					m.appendBarrierLocked()
					m.appendQ4MatVecPackedBXSmallLocked(mix.down, m.packB2Buf, m.mixLowBuf, m.resRank, width, batch, 0, invStreams)
					m.appendBarrierLocked()
				} else {
					m.appendQ4MatVecLocked(mix.down, m.normedBuf, m.mixLowBuf, m.resRank, width, batch, 0, 0, invStreams)
					m.appendOpLocked(C.Q4_PIPE_RES_INJ_GATE, m.streams, (batch+7)/8, 256,
						[]*mtlBuf{m.normedBuf, mix.injection, m.injGateBuf}, nil, unsafe.Pointer(&cp), unsafe.Sizeof(cp))
					m.appendBarrierLocked()
				}
				ucp := mtlResUpCombineParams{uint32(m.hidden), uint32(m.streams), uint32(m.resRank), uint32(batch), invStreams}
				if batch == 1 {
					m.appendOpLocked(C.Q4_PIPE_RES_UP_COMBINE_B1, (m.hidden+7)/8, 1, 128,
						[]*mtlBuf{mix.up, m.mixLowBuf, m.normedBuf, m.mixedBuf}, nil, unsafe.Pointer(&ucp), unsafe.Sizeof(ucp))
				} else if batch == 2 {
					m.appendOpLocked(C.Q4_PIPE_RES_UP_COMBINE_B2_B4, (m.hidden+3)/4, 1, 128,
						[]*mtlBuf{mix.up, m.mixLowBuf, m.normedBuf, m.mixedBuf}, nil, unsafe.Pointer(&ucp), unsafe.Sizeof(ucp))
				} else if batch <= 8 {
					m.appendOpLocked(C.Q4_PIPE_RES_UP_COMBINE_B4, (m.hidden+15)/16, 1, 64,
						[]*mtlBuf{mix.up, m.mixLowBuf, m.normedBuf, m.mixedBuf}, nil, unsafe.Pointer(&ucp), unsafe.Sizeof(ucp))
				} else {
					m.appendOpLocked(C.Q4_PIPE_RES_UP_COMBINE_B8, (m.hidden+15)/16, 1, 64,
						[]*mtlBuf{mix.up, m.mixLowBuf, m.normedBuf, m.mixedBuf}, nil, unsafe.Pointer(&ucp), unsafe.Sizeof(ucp))
				}
				m.appendBarrierLocked()
			}
		}
	}); err != nil {
		return nil, err
	}
	out["ResidualMix_81x"] *= 81.0 / 8.0

	// 2. DeltaNet Q4 projections (30x)
	if out["DeltaQ4_30x"], err = run(func() {
		for l := range 3 {
			dl := m.deltaLayers[l]
			if batch == 2 {
				m.appendPackB2Locked(m.mixedBuf, m.hidden, 0)
				m.appendBarrierLocked()
				m.appendQ4MatVecPackedB2Locked(dl.qkv, m.packB2Buf, m.deltaQKVBuf, qkvRows, m.hidden, 0, 0)
				m.appendQ4MatVecPackedB2Locked(dl.z, m.packB2Buf, m.deltaZBuf, valDim, m.hidden, 0, 0)
				m.appendQ4MatVecPackedB2Locked(dl.a, m.packB2Buf, m.deltaABuf, m.deltaShape.valueHeads, m.hidden, 0, 0)
				m.appendQ4MatVecPackedB2Locked(dl.b, m.packB2Buf, m.deltaBBuf, m.deltaShape.valueHeads, m.hidden, 0, 0)
				m.appendBarrierLocked()
				m.appendPackB2Locked(m.deltaGateBuf, valDim, 0)
				m.appendBarrierLocked()
				m.appendQ4MatVecPackedB2Locked(dl.output, m.packB2Buf, m.deltaOutBuf, m.hidden, valDim, 0, 0)
			} else {
				m.appendQ4MatVecLocked(dl.qkv, m.mixedBuf, m.deltaQKVBuf, qkvRows, m.hidden, batch, 0, 0, 0)
				m.appendQ4MatVecLocked(dl.z, m.mixedBuf, m.deltaZBuf, valDim, m.hidden, batch, 0, 0, 0)
				m.appendQ4MatVecLocked(dl.a, m.mixedBuf, m.deltaABuf, m.deltaShape.valueHeads, m.hidden, batch, 0, 0, 0)
				m.appendQ4MatVecLocked(dl.b, m.mixedBuf, m.deltaBBuf, m.deltaShape.valueHeads, m.hidden, batch, 0, 0, 0)
				m.appendBarrierLocked()
				m.appendQ4MatVecLocked(dl.output, m.deltaGateBuf, m.deltaOutBuf, m.hidden, valDim, batch, 0, 0, 0)
			}
			m.appendBarrierLocked()
		}
	}); err != nil {
		return nil, err
	}
	out["DeltaQ4_30x"] *= 10.0

	// 3. DeltaNet state kernels (30x)
	if out["DeltaRec_30x"], err = run(func() {
		for l := range 3 {
			dl := m.deltaLayers[l]
			dp := mtlDeltaParams{keyHeads: uint32(m.deltaShape.keyHeads), valueHeads: uint32(m.deltaShape.valueHeads),
				keyWidth: uint32(m.deltaShape.keyWidth), valueWidth: uint32(m.deltaShape.valueWidth), qkvRows: uint32(qkvRows), convWidth: uint32(m.deltaShape.convWidth),
				eps: dl.epsilon, siluGate: dl.siluGate, fp16State: 1, batch: uint32(batch)}
			m.appendOpLocked(C.Q4_PIPE_DELTA_CONV, m.deltaShape.keyHeads+m.deltaShape.valueHeads, batch, 128,
				[]*mtlBuf{m.deltaQKVBuf, m.ptrTablesStage, dl.conv, m.deltaConvBuf, m.deltaDotBuf,
					m.deltaABuf, m.deltaBBuf, dl.aLog, dl.dtBias, m.deltaDecBuf, m.deltaBetaBuf},
				[]int{0, (6 * l) * metalRecurrentMoEMaxBatch * 8, 0, 0, 0, 0, 0, 0, 0, 0, 0}, unsafe.Pointer(&dp), unsafe.Sizeof(dp))
			m.appendBarrierLocked()
			m.appendOpLocked(C.Q4_PIPE_DELTA_RECUR, m.deltaShape.valueHeads*2, batch, 256,
				[]*mtlBuf{m.deltaConvBuf, m.deltaDotBuf, m.deltaDecBuf, m.deltaBetaBuf,
					m.ptrTablesStage, m.ptrTablesStage, m.deltaGateBuf},
				[]int{0, 0, 0, 0, (6*l + 1) * metalRecurrentMoEMaxBatch * 8, (6*l + 1) * metalRecurrentMoEMaxBatch * 8, 0}, unsafe.Pointer(&dp), unsafe.Sizeof(dp))
			m.appendBarrierLocked()
			m.appendOpLocked(C.Q4_PIPE_DELTA_OUT_GATE, m.deltaShape.valueHeads, batch, 128,
				[]*mtlBuf{m.deltaGateBuf, m.deltaZBuf, dl.norm}, nil, unsafe.Pointer(&dp), unsafe.Sizeof(dp))
			m.appendBarrierLocked()
		}
	}); err != nil {
		return nil, err
	}
	out["DeltaRec_30x"] *= 10.0

	// 4. IndexedAttn (10x)
	if out["IdxAttn_10x"], err = run(func() {
		il := m.idxLayers[3]
		m.appendQ4MatVecLocked(il.q, m.mixedBuf, m.idxQBuf, 2*attnOut, m.hidden, batch, 0, 0, 0)
		m.appendQ4MatVecLocked(il.k, m.mixedBuf, m.idxKBuf, kvDim, m.hidden, batch, 0, 0, 0)
		m.appendQ4MatVecLocked(il.v, m.mixedBuf, m.idxVBuf, kvDim, m.hidden, batch, 0, 0, 0)
		m.appendBarrierLocked()
		kvFmt := sessions[0].kvFormat
		if kvFmt == "" {
			kvFmt = backend.RecurrentMoEKVFP16
		}
		ip := mtlIdxParams{
			heads: uint32(m.idxShape.heads), kvHeads: uint32(m.idxShape.kvHeads), width: uint32(m.idxShape.width),
			rotaryHalf: uint32(m.idxShape.rotaryHalf), rotaryWords: uint32(2 * m.idxShape.rotaryHalf),
			eps: il.epsilon, scale: float32(1.0 / math.Sqrt(float64(m.idxShape.width))),
			kvMode: mtlKVMode(kvFmt), batch: uint32(batch),
			kvHeadBytes: uint32(kvFmt.HeadBytes(m.idxShape.width)),
		}
		m.appendOpLocked(C.Q4_PIPE_IDX_PREP, m.idxShape.heads+m.idxShape.kvHeads, batch, m.idxShape.width,
			[]*mtlBuf{m.idxQBuf, m.idxKBuf, m.idxVBuf, il.queryNorm, il.keyNorm, m.rotaryStage,
				m.ptrTablesStage, m.ptrTablesStage, m.posStage},
			[]int{0, 0, 0, 0, 0, 0, (6*3 + 2) * metalRecurrentMoEMaxBatch * 8, (6*3 + 3) * metalRecurrentMoEMaxBatch * 8, 0},
			unsafe.Pointer(&ip), unsafe.Sizeof(ip))
		m.appendBarrierLocked()
		m.appendOpLocked(C.Q4_PIPE_IDX_ATTEND, m.idxShape.heads, batch, 128,
			[]*mtlBuf{m.idxQBuf, m.ptrTablesStage, m.ptrTablesStage, m.posStage, m.idxSelBlocksBuf, m.idxAttnBuf},
			[]int{0, (6*3 + 2) * metalRecurrentMoEMaxBatch * 8, (6*3 + 3) * metalRecurrentMoEMaxBatch * 8, 0, 0, 0},
			unsafe.Pointer(&ip), unsafe.Sizeof(ip))
		m.appendBarrierLocked()
		m.appendQ4MatVecLocked(il.output, m.idxAttnBuf, m.idxOutBuf, m.hidden, attnOut, batch, 0, 0, 0)
	}); err != nil {
		return nil, err
	}
	out["IdxAttn_10x"] *= 10.0

	// 5. Shared + Router BF16 (40x)
	if out["SharedRouter_40x"], err = run(func() {
		for l := range 4 {
			sh := m.shared[l]
			shp := mtlSharedParams{uint32(m.hidden), uint32(m.sharedWidth), uint32(batch), 1, m.gateSoftcap, m.upSoftcap}
			rp := mtlRouterParams{uint32(m.hidden), uint32(m.numExperts), uint32(m.topK), uint32(batch), 1, uint32(l)}
			m.appendOpLocked(sharedGUPipe, sharedGUX, 1, 128,
				[]*mtlBuf{sh.gate, sh.up, sh.score, m.mixedBuf, m.sharedActBuf, m.sharedWBuf}, nil, unsafe.Pointer(&shp), unsafe.Sizeof(shp))
			m.appendOpLocked(routerPipe, routerX, 1, 128,
				[]*mtlBuf{m.routers[l], m.mixedBuf, m.routerScrBuf}, nil, unsafe.Pointer(&rp), unsafe.Sizeof(rp))
			m.appendBarrierLocked()
			m.appendOpLocked(sharedDownPipe, sharedDownX, 1, 128,
				[]*mtlBuf{sh.down, m.sharedActBuf, m.sharedWBuf, m.sharedOutBuf}, nil, unsafe.Pointer(&shp), unsafe.Sizeof(shp))
			m.appendOpLocked(C.Q4_PIPE_ROUTE_SELECT, batch, 1, 256,
				[]*mtlBuf{m.routerScrBuf, m.routeIDsBuf, m.routeWBuf, m.statusStage}, nil, unsafe.Pointer(&rp), unsafe.Sizeof(rp))
			m.appendBarrierLocked()
		}
	}); err != nil {
		return nil, err
	}
	out["SharedRouter_40x"] *= 10.0

	// 6. TQ3 Routed Experts (40x)
	if out["TQ3Experts_40x"], err = run(func() {
		routes := batch * m.topK
		for l := range 4 {
			rotInP := mtlRotateParams{uint32(m.hidden), m.rotRounds, m.gateSoftcap, m.upSoftcap}
			m.appendOpLocked(C.Q4_PIPE_TQ3_ROTATE, m.hidden/128, batch, 128,
				[]*mtlBuf{m.mixedBuf, m.expInRotBuf, m.permBuf, m.sign1Buf, m.sign2Buf}, nil, unsafe.Pointer(&rotInP), unsafe.Sizeof(rotInP))
			m.appendBarrierLocked()
			gateP := mtlTQ3Params{uint32(m.expertWidth), uint32(m.hidden), uint32(m.gateBytes), uint32(m.hidden), uint32(m.topK), m.tq3Mode, 1}
			downP := mtlTQ3Params{uint32(m.hidden), uint32(m.expertWidth), uint32(m.downBytes), uint32(m.expertWidth), uint32(m.topK), m.tq3Mode, 0}
			if batch == 1 || m.numExperts > 256 {
				m.appendOpLocked(C.Q4_PIPE_TQ3_GATE_UP_MATVEC, (m.expertWidth+3)/4, routes, 128,
					[]*mtlBuf{m.banks[l][0], m.expInRotBuf, m.expGateUpBuf, m.routeIDsBuf, m.centroids}, nil, unsafe.Pointer(&gateP), unsafe.Sizeof(gateP))
				m.appendBarrierLocked()
				rotActP := mtlRotateParams{uint32(m.expertWidth), m.rotRounds, m.gateSoftcap, m.upSoftcap}
				m.appendOpLocked(C.Q4_PIPE_TQ3_ROTATE, m.expertWidth/128, routes, 128,
					[]*mtlBuf{m.expGateUpBuf, m.expActRotBuf, m.permBuf, m.sign1Buf, m.sign2Buf}, nil, unsafe.Pointer(&rotActP), unsafe.Sizeof(rotActP))
				m.appendBarrierLocked()
				downGX := (m.hidden + 7) / 8
				if m.expertWidth == 512 {
					downGX = (m.hidden + 15) / 16
				}
				m.appendOpLocked(C.Q4_PIPE_TQ3_MATVEC, downGX, routes, 128,
					[]*mtlBuf{m.banks[l][1], m.expActRotBuf, m.expPartBuf, m.routeIDsBuf, m.centroids}, nil, unsafe.Pointer(&downP), unsafe.Sizeof(downP))
			} else {
				downSingleGX := (m.hidden + 7) / 8
				if m.expertWidth == 512 {
					downSingleGX = (m.hidden + 15) / 16
				}
				grpP := mtlTQ3GroupParams{
					routes: uint32(routes), numExperts: uint32(m.numExperts),
					gateSingleGX: uint32((m.expertWidth + 3) / 4),
					gatePairGX:   uint32((m.expertWidth + 7) / 8),
					gateMultiGX:  uint32((m.expertWidth + 31) / 32),
					downSingleGX: uint32(downSingleGX),
					downPairGX:   uint32((m.hidden + 7) / 8),
					downMultiGX:  uint32((m.hidden + 31) / 32),
				}
				m.appendOpLocked(C.Q4_PIPE_TQ3_GROUP_ROUTES, 1, 1, 256,
					[]*mtlBuf{m.routeIDsBuf, m.tq3TilesBuf, m.tq3PairTilesBuf, m.tq3MultiTilesBuf, m.tq3Multi16TilesBuf, m.tq3IndirectBuf}, nil, unsafe.Pointer(&grpP), unsafe.Sizeof(grpP))
				m.appendBarrierLocked()
				m.appendIndirectOpLocked(C.Q4_PIPE_TQ3_GATE_UP_SINGLE, m.tq3IndirectBuf, 0, 128,
					[]*mtlBuf{m.banks[l][0], m.expInRotBuf, m.expGateUpBuf, m.tq3TilesBuf, m.centroids}, nil, unsafe.Pointer(&gateP), unsafe.Sizeof(gateP))
				m.appendIndirectOpLocked(C.Q4_PIPE_TQ3_GATE_UP_PAIR, m.tq3IndirectBuf, 12, 128,
					[]*mtlBuf{m.banks[l][0], m.expInRotBuf, m.expGateUpBuf, m.tq3PairTilesBuf, m.centroids}, nil, unsafe.Pointer(&gateP), unsafe.Sizeof(gateP))
				if batch >= 3 {
					m.appendIndirectOpLocked(C.Q4_PIPE_TQ3_GATE_UP_MULTI, m.tq3IndirectBuf, 24, 128,
						[]*mtlBuf{m.banks[l][0], m.expInRotBuf, m.expGateUpBuf, m.tq3MultiTilesBuf, m.centroids}, nil, unsafe.Pointer(&gateP), unsafe.Sizeof(gateP))
				}
				if batch >= 9 {
					m.appendIndirectOpLocked(C.Q4_PIPE_TQ3_GATE_UP_MULTI16, m.tq3IndirectBuf, 36, 128,
						[]*mtlBuf{m.banks[l][0], m.expInRotBuf, m.expGateUpBuf, m.tq3Multi16TilesBuf, m.centroids}, nil, unsafe.Pointer(&gateP), unsafe.Sizeof(gateP))
				}
				m.appendBarrierLocked()
				rotActP := mtlRotateParams{uint32(m.expertWidth), m.rotRounds, m.gateSoftcap, m.upSoftcap}
				m.appendOpLocked(C.Q4_PIPE_TQ3_ROTATE, m.expertWidth/128, routes, 128,
					[]*mtlBuf{m.expGateUpBuf, m.expActRotBuf, m.permBuf, m.sign1Buf, m.sign2Buf}, nil, unsafe.Pointer(&rotActP), unsafe.Sizeof(rotActP))
				m.appendBarrierLocked()
				m.appendIndirectOpLocked(C.Q4_PIPE_TQ3_SINGLE, m.tq3IndirectBuf, 48, 128,
					[]*mtlBuf{m.banks[l][1], m.expActRotBuf, m.expPartBuf, m.tq3TilesBuf, m.centroids}, nil, unsafe.Pointer(&downP), unsafe.Sizeof(downP))
				m.appendIndirectOpLocked(C.Q4_PIPE_TQ3_PAIR, m.tq3IndirectBuf, 60, 128,
					[]*mtlBuf{m.banks[l][1], m.expActRotBuf, m.expPartBuf, m.tq3PairTilesBuf, m.centroids}, nil, unsafe.Pointer(&downP), unsafe.Sizeof(downP))
				if batch >= 3 {
					m.appendIndirectOpLocked(C.Q4_PIPE_TQ3_MULTI, m.tq3IndirectBuf, 72, 128,
						[]*mtlBuf{m.banks[l][1], m.expActRotBuf, m.expPartBuf, m.tq3MultiTilesBuf, m.centroids}, nil, unsafe.Pointer(&downP), unsafe.Sizeof(downP))
				}
				if batch >= 9 {
					m.appendIndirectOpLocked(C.Q4_PIPE_TQ3_MULTI16, m.tq3IndirectBuf, 84, 128,
						[]*mtlBuf{m.banks[l][1], m.expActRotBuf, m.expPartBuf, m.tq3Multi16TilesBuf, m.centroids}, nil, unsafe.Pointer(&downP), unsafe.Sizeof(downP))
				}
			}
			m.appendBarrierLocked()
			redP := mtlReduceParams{uint32(m.hidden), uint32(m.topK), 1}
			m.appendOpLocked(C.Q4_PIPE_EXPERT_REDUCE, (m.hidden/4+255)/256, batch, 256,
				[]*mtlBuf{m.expPartBuf, m.routeWBuf, m.sharedOutBuf, m.expOutBuf}, nil, unsafe.Pointer(&redP), unsafe.Sizeof(redP))
			m.appendBarrierLocked()
		}
	}); err != nil {
		return nil, err
	}
	out["TQ3Experts_40x"] *= 10.0

	// 6b. Single PLE layer (1x real RecurrentMoE-35B-A3B has ple_layer_ids=[2] -> 1 PLE layer total!)
	if len(m.pleOrder) > 0 {
		l := m.pleOrder[0]
		pl := m.pleLayers[l]
		if out["PLE_1x"], err = run(func() {
			m.appendQ4MatVecLocked(pl.key, m.pleEmbStage, m.pleKeyBuf, width, pl.embedWidth, batch, 0, 0, 0)
			m.appendQ4MatVecLocked(pl.value, m.pleEmbStage, m.pleValBuf, m.hidden, pl.embedWidth, batch, 0, 0, 0)
			m.appendBarrierLocked()
			pp := mtlPLEParams{hidden: uint32(m.hidden), streams: uint32(m.streams), ngram: uint32(pl.ngram), kernelSize: uint32(pl.kernel),
				invSqrt: float32(1.0 / math.Sqrt(float64(m.hidden))), eps: pl.epsilon}
			m.appendOpLocked(C.Q4_PIPE_PLE_NORM, 2*m.streams, batch, 256,
				[]*mtlBuf{m.pleKeyBuf, m.streamsBuf, m.pleQueryBuf, pl.keyNorm, pl.queryNorm}, nil, unsafe.Pointer(&pp), unsafe.Sizeof(pp))
			m.appendBarrierLocked()
			m.appendOpLocked(C.Q4_PIPE_PLE_UPDATE, m.streams, batch, 256,
				[]*mtlBuf{m.streamsBuf, m.pleKeyBuf, m.pleQueryBuf, m.pleValBuf, m.pleGatedBuf, pl.convNorm, pl.conv, m.ptrTablesStage},
				[]int{0, 0, 0, 0, 0, 0, 0, (6 * m.numLayers) * metalRecurrentMoEMaxBatch * 8}, unsafe.Pointer(&pp), unsafe.Sizeof(pp))
		}); err != nil {
			return nil, err
		}
	}

	// 7. VocabHead Q4 fused greedy path.
	if out["VocabHead_1x"], err = run(func() {
		if batch == 1 || batch == 2 {
			blocks := min(1280, max(1, (m.vocabRows+7)/8))
			vg := mtlVocabGreedyParams{uint32(m.vocabRows), uint32(m.hidden), 0, uint32(blocks)}
			if batch == 1 {
				m.appendOpLocked(C.Q4_PIPE_VOCAB_GREEDY_B1, blocks, 1, 128,
					[]*mtlBuf{m.vocabBuf, m.mixedBuf, m.argmaxPart}, nil, unsafe.Pointer(&vg), unsafe.Sizeof(vg))
			} else {
				m.appendPackB2Locked(m.mixedBuf, m.hidden, 0)
				m.appendBarrierLocked()
				m.appendOpLocked(C.Q4_PIPE_VOCAB_GREEDY_B2, blocks, 1, 128,
					[]*mtlBuf{m.vocabBuf, m.packB2Buf, m.argmaxPart}, nil, unsafe.Pointer(&vg), unsafe.Sizeof(vg))
			}
			m.appendBarrierLocked()
			vp := mtlVocabParams{uint32(m.vocabRows), uint32(blocks), 0, 0, 0}
			m.appendOpLocked(C.Q4_PIPE_VOCAB_ARGMAX_FINAL, 1, batch, 128,
				[]*mtlBuf{m.argmaxPart, m.choicesStage}, nil, unsafe.Pointer(&vp), unsafe.Sizeof(vp))
		} else if batch >= 3 && batch <= 8 {
			blocks := min(1280, max(1, (m.vocabRows+31)/32))
			vg8 := mtlVocabGreedyB8Params{uint32(m.vocabRows), uint32(m.hidden), 0, uint32(blocks), uint32(batch)}
			m.appendOpLocked(C.Q4_PIPE_VOCAB_GREEDY_B8, blocks, 1, 128,
				[]*mtlBuf{m.vocabBuf, m.mixedBuf, m.argmaxPart}, nil, unsafe.Pointer(&vg8), unsafe.Sizeof(vg8))
			m.appendBarrierLocked()
			vp := mtlVocabParams{uint32(m.vocabRows), uint32(blocks), 0, 0, 0}
			m.appendOpLocked(C.Q4_PIPE_VOCAB_ARGMAX_FINAL, 1, batch, 128,
				[]*mtlBuf{m.argmaxPart, m.choicesStage}, nil, unsafe.Pointer(&vp), unsafe.Sizeof(vp))
		} else {
			m.appendQ4MatVecLocked(m.vocabBuf, m.mixedBuf, m.logitsBuf, m.vocabRows, m.hidden, batch, 0, 0, 0)
		}
	}); err != nil {
		return nil, err
	}
	return out, nil
}

// profileLongContextGPU measures isolated 10-layer IndexedAttention + sparse indexer stages
// at B=1 and context length ctxLen (scaled to 10 attention layers of RecurrentMoE-35B-A3B).
func (m *RecurrentMoEResident) profileLongContextGPU(sess *metalRecurrentMoESession, ctxLen int) (map[string]float64, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.ensureScratchLocked(); err != nil {
		return nil, err
	}
	maxBlocks := ctxLen / max(1, m.idxShape.idxBlock)
	idxBudgetBlocks := 0
	if m.idxShape.idxBlock > 0 {
		idxBudgetBlocks = m.idxShape.idxBudget / m.idxShape.idxBlock
	}
	sparseFlag := uint32(0)
	if m.sparseIndexer && maxBlocks > idxBudgetBlocks {
		sparseFlag = 1
		if err := m.ensureIdxScoreScratchLocked(maxBlocks, 1); err != nil {
			return nil, err
		}
	}
	posDst := unsafe.Slice((*uint32)(C.eos_mtl_recurrentMoE_contents(m.posStage.ptr)), metalRecurrentMoEMaxPrefill)
	posDst[0] = uint32(ctxLen - 1)
	ptrTables := unsafe.Slice((*uint64)(C.eos_mtl_recurrentMoE_contents(m.ptrTablesStage.ptr)), metalRecurrentMoEMaxBatch*(6*m.numLayers+max(1, len(m.pleOrder))))
	const maxB = metalRecurrentMoEMaxBatch
	l := sess.idxLayersList[0]
	ptrTables[(6*l+2)*maxB+0] = sess.kvBufs[l].gpuAddr
	ptrTables[(6*l+3)*maxB+0] = sess.kvBufs[l].gpuAddr + uint64(sess.kvPlaneBytes)
	if sess.idxKeysBufs[l] != nil && sess.idxSumBuf != nil && sess.idxSumOff[l] >= 0 {
		ptrTables[(6*l+4)*maxB+0] = sess.idxKeysBufs[l].gpuAddr
		ptrTables[(6*l+5)*maxB+0] = sess.idxSumBuf.gpuAddr + uint64(sess.idxSumOff[l])
	}
	m.useRes = m.useRes[:0]
	m.useWritable = m.useWritable[:0]
	for _, b := range []*mtlBuf{sess.kvBufs[l], sess.idxKeysBufs[l], sess.idxSumBuf} {
		if b != nil {
			m.useRes = append(m.useRes, b.ptr)
			m.useWritable = append(m.useWritable, 1)
		}
	}
	run := func(build func()) (float64, error) {
		m.ops = m.ops[:0]
		build()
		for range 3 {
			if _, err := m.execOpsLocked(); err != nil {
				return 0, err
			}
		}
		const iters = 8
		var sum float64
		for range iters {
			g, err := m.execOpsLocked()
			if err != nil {
				return 0, err
			}
			sum += g
		}
		return sum / iters, nil
	}
	il := m.idxLayers[l]
	kvFmt := sess.kvFormat
	if kvFmt == "" {
		kvFmt = backend.RecurrentMoEKVFP32
	}
	idxP := mtlIndexerParams{
		hidden: uint32(m.hidden), idxHeads: uint32(m.idxShape.idxHeads), idxWidth: uint32(m.idxShape.idxWidth),
		rotaryHalf: uint32(m.idxShape.rotaryHalf), rotaryWords: uint32(2 * m.idxShape.rotaryHalf),
		idxBlock: uint32(m.idxShape.idxBlock), idxBudgetBlocks: uint32(idxBudgetBlocks),
		eps: il.epsilon, batch: 1, scoreStride: uint32(m.idxScoreCap),
	}
	ip := mtlIdxParams{
		heads: uint32(m.idxShape.heads), kvHeads: uint32(m.idxShape.kvHeads), width: uint32(m.idxShape.width),
		rotaryHalf: uint32(m.idxShape.rotaryHalf), rotaryWords: uint32(2 * m.idxShape.rotaryHalf),
		eps: il.epsilon, scale: float32(1.0 / math.Sqrt(float64(m.idxShape.width))),
		kvMode: mtlKVMode(kvFmt), batch: 1, sparseActive: sparseFlag,
		idxBudget: uint32(m.idxShape.idxBudget), idxBlock: uint32(m.idxShape.idxBlock),
		idxBudgetBlocks: uint32(idxBudgetBlocks), kvHeadBytes: uint32(kvFmt.HeadBytes(m.idxShape.width)),
	}
	kvKeyOff := (6*l + 2) * maxB * 8
	kvValOff := (6*l + 3) * maxB * 8
	idxKeysOff := (6*l + 4) * maxB * 8
	out := make(map[string]float64)
	if il.idxQK != nil {
		idxRows := (m.idxShape.idxHeads + 1) * m.idxShape.idxWidth
		t, err := run(func() {
			m.appendOpLocked(C.Q4_PIPE_IDX_PROJ, (idxRows+3)/4, 1, 128,
				[]*mtlBuf{il.idxQK, m.mixedBuf, m.idxQKOutBuf}, nil, unsafe.Pointer(&idxP), unsafe.Sizeof(idxP))
		})
		if err != nil {
			return nil, err
		}
		out["Proj_10x"] = 10.0 * t
	}
	if sparseFlag != 0 {
		t, err := run(func() {
			m.appendOpLocked(C.Q4_PIPE_IDX_SCORE, (maxBlocks+255)/256, 1, 256,
				[]*mtlBuf{m.idxQKOutBuf, m.ptrTablesStage, m.posStage, m.idxScoresBuf},
				[]int{0, idxKeysOff, 0, 0}, unsafe.Pointer(&idxP), unsafe.Sizeof(idxP))
		})
		if err != nil {
			return nil, err
		}
		out["Score_10x"] = 10.0 * t
		t, err = run(func() {
			m.appendIndexerTopKLocked(idxP, 1, maxBlocks)
		})
		if err != nil {
			return nil, err
		}
		out["TopK_10x"] = 10.0 * t
	}
	attendEst := ctxLen
	if sparseFlag != 0 && m.idxShape.idxBudget > 0 {
		attendEst = m.idxShape.idxBudget + m.idxShape.idxBlock
	}
	t, err := run(func() {
		m.appendIndexedAttendLocked(ip, 1, kvKeyOff, kvValOff, attendEst)
	})
	if err != nil {
		return nil, err
	}
	out["Attend_10x"] = 10.0 * t
	return out, nil
}

// profileCausalPrefillGPU measures isolated B=16 causal DeltaNet and IndexedAttention stages.
func (m *RecurrentMoEResident) profileCausalPrefillGPU(sess *metalRecurrentMoESession, startCtx int) (map[string]float64, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.ensureScratchLocked(); err != nil {
		return nil, err
	}
	const batch = 16
	const maxB = metalRecurrentMoEMaxBatch
	posDst := unsafe.Slice((*uint32)(C.eos_mtl_recurrentMoE_contents(m.posStage.ptr)), maxB)
	for b := range batch {
		posDst[b] = uint32(startCtx + b)
	}
	ptrTables := unsafe.Slice((*uint64)(C.eos_mtl_recurrentMoE_contents(m.ptrTablesStage.ptr)), maxB*(6*m.numLayers+max(1, len(m.pleOrder))))
	for b := range batch {
		for l := range m.numLayers {
			if m.isDelta[l] {
				ptrTables[(6*l+0)*maxB+b] = sess.deltaBuf.gpuAddr + uint64(sess.deltaConvOff[l])
				ptrTables[(6*l+1)*maxB+b] = sess.deltaBuf.gpuAddr + uint64(sess.deltaRecOff[l])
			} else if sess.kvBufs[l] != nil {
				ptrTables[(6*l+2)*maxB+b] = sess.kvBufs[l].gpuAddr
				ptrTables[(6*l+3)*maxB+b] = sess.kvBufs[l].gpuAddr + uint64(sess.kvPlaneBytes)
				if sess.idxKeysBufs[l] != nil && sess.idxSumBuf != nil && sess.idxSumOff[l] >= 0 {
					ptrTables[(6*l+4)*maxB+b] = sess.idxKeysBufs[l].gpuAddr
					ptrTables[(6*l+5)*maxB+b] = sess.idxSumBuf.gpuAddr + uint64(sess.idxSumOff[l])
				}
			}
		}
	}
	m.useRes = m.useRes[:0]
	m.useWritable = m.useWritable[:0]
	for _, b := range []*mtlBuf{sess.deltaBuf, sess.kvBufs[3], sess.idxKeysBufs[3], sess.idxSumBuf, sess.pleBuf} {
		if b != nil {
			m.useRes = append(m.useRes, b.ptr)
			m.useWritable = append(m.useWritable, 1)
		}
	}
	run := func(build func()) (float64, error) {
		m.ops = m.ops[:0]
		build()
		for range 2 {
			if _, err := m.execOpsLocked(); err != nil {
				return 0, err
			}
		}
		const iters = 5
		var sum float64
		for range iters {
			g, err := m.execOpsLocked()
			if err != nil {
				return 0, err
			}
			sum += g
		}
		return sum / iters, nil
	}
	out := make(map[string]float64)
	tDelta, err := run(func() {
		for l := range 3 {
			dl := m.deltaLayers[l]
			dp := mtlDeltaParams{keyHeads: uint32(m.deltaShape.keyHeads), valueHeads: uint32(m.deltaShape.valueHeads),
				keyWidth: uint32(m.deltaShape.keyWidth), valueWidth: uint32(m.deltaShape.valueWidth),
				qkvRows:   uint32((2*m.deltaShape.keyHeads + m.deltaShape.valueHeads) * m.deltaShape.keyWidth),
				convWidth: uint32(m.deltaShape.convWidth), eps: dl.epsilon, siluGate: dl.siluGate, fp16State: 1, batch: batch}
			m.appendOpLocked(C.Q4_PIPE_DELTA_CONV_CAUSAL, m.deltaShape.keyHeads+m.deltaShape.valueHeads, 1, 128,
				[]*mtlBuf{m.deltaQKVBuf, m.ptrTablesStage, dl.conv, m.deltaConvBuf, m.deltaDotBuf,
					m.deltaABuf, m.deltaBBuf, dl.aLog, dl.dtBias, m.deltaDecBuf, m.deltaBetaBuf},
				[]int{0, (6 * l) * maxB * 8, 0, 0, 0, 0, 0, 0, 0, 0, 0}, unsafe.Pointer(&dp), unsafe.Sizeof(dp))
			m.appendBarrierLocked()
			m.appendOpLocked(C.Q4_PIPE_DELTA_RECUR_CAUSAL, m.deltaShape.valueHeads*2, 1, 256,
				[]*mtlBuf{m.deltaConvBuf, m.deltaDotBuf, m.deltaDecBuf, m.deltaBetaBuf,
					m.ptrTablesStage, m.ptrTablesStage, m.deltaGateBuf},
				[]int{0, 0, 0, 0, (6*l + 1) * maxB * 8, (6*l + 1) * maxB * 8, 0}, unsafe.Pointer(&dp), unsafe.Sizeof(dp))
			m.appendBarrierLocked()
		}
	})
	if err != nil {
		return nil, err
	}
	out["DeltaCausal_30x"] = 10.0 * tDelta
	l := sess.idxLayersList[0]
	il := m.idxLayers[l]
	kvFmt := sess.kvFormat
	if kvFmt == "" {
		kvFmt = backend.RecurrentMoEKVFP32
	}
	maxBlocks := (startCtx + batch) / max(1, m.idxShape.idxBlock)
	idxBudgetBlocks := 0
	if m.idxShape.idxBlock > 0 {
		idxBudgetBlocks = m.idxShape.idxBudget / m.idxShape.idxBlock
	}
	sparseFlag := uint32(0)
	if m.sparseIndexer && maxBlocks > idxBudgetBlocks {
		sparseFlag = 1
		if err := m.ensureIdxScoreScratchLocked(maxBlocks, batch); err != nil {
			return nil, err
		}
	}
	ip := mtlIdxParams{
		heads: uint32(m.idxShape.heads), kvHeads: uint32(m.idxShape.kvHeads), width: uint32(m.idxShape.width),
		rotaryHalf: uint32(m.idxShape.rotaryHalf), rotaryWords: uint32(2 * m.idxShape.rotaryHalf),
		eps: il.epsilon, scale: float32(1.0 / math.Sqrt(float64(m.idxShape.width))),
		kvMode: mtlKVMode(kvFmt), batch: batch, sparseActive: sparseFlag,
		idxBudget: uint32(m.idxShape.idxBudget), idxBlock: uint32(m.idxShape.idxBlock),
		idxBudgetBlocks: uint32(idxBudgetBlocks), kvHeadBytes: uint32(kvFmt.HeadBytes(m.idxShape.width)),
		prefillCausal: 1,
	}
	attendEst := startCtx + batch
	if sparseFlag != 0 && m.idxShape.idxBudget > 0 {
		attendEst = m.idxShape.idxBudget + m.idxShape.idxBlock
	}
	tAttend, err := run(func() {
		m.appendIndexedAttendLocked(ip, batch, (6*l+2)*maxB*8, (6*l+3)*maxB*8, attendEst)
	})
	if err != nil {
		return nil, err
	}
	out["Attend16_10x"] = 10.0 * tAttend
	if sparseFlag != 0 {
		idxP := mtlIndexerParams{
			hidden: uint32(m.hidden), idxHeads: uint32(m.idxShape.idxHeads), idxWidth: uint32(m.idxShape.idxWidth),
			rotaryHalf: uint32(m.idxShape.rotaryHalf), rotaryWords: uint32(2 * m.idxShape.rotaryHalf),
			idxBlock: uint32(m.idxShape.idxBlock), idxBudgetBlocks: uint32(idxBudgetBlocks),
			eps: il.epsilon, batch: batch, prefillCausal: 1, scoreStride: uint32(m.idxScoreCap),
		}
		tSc, err := run(func() {
			m.appendOpLocked(C.Q4_PIPE_IDX_SCORE, (maxBlocks+255)/256, batch, 256,
				[]*mtlBuf{m.idxQKOutBuf, m.ptrTablesStage, m.posStage, m.idxScoresBuf},
				[]int{0, (6*l + 4) * maxB * 8, 0, 0}, unsafe.Pointer(&idxP), unsafe.Sizeof(idxP))
			m.appendBarrierLocked()
			m.appendIndexerTopKLocked(idxP, batch, maxBlocks)
		})
		if err != nil {
			return nil, err
		}
		out["IdxScoreTopK16_10x"] = 10.0 * tSc
	}
	return out, nil
}
