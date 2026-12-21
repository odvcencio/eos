//go:build darwin && cgo

package nrc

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
    uint32_t inDim;
    uint32_t h;
    uint32_t numLayers;
    uint32_t useGELU;
    uint32_t useSoftplus;
    uint32_t offW[4];
    uint32_t offB[4];
    uint32_t offOutW;
    uint32_t offOutB;
} EosNRCQueryParams;

typedef struct {
    uint32_t n;
    uint32_t inDim;
    uint32_t h;
    uint32_t numLayers;
    uint32_t totalParams;
    uint32_t useGELU;
    uint32_t useSoftplus;
    float invScale;
    uint32_t offW[4];
    uint32_t offB[4];
    uint32_t offOutW;
    uint32_t offOutB;
} EosNRCTrainParams;

typedef struct {
    uint32_t totalParams;
    uint32_t numBlocks;
    float lr;
    float beta1;
    float beta2;
    float eps;
    float bc1;
    float bc2;
    float gradClip;
} EosNRCAdamParams;

typedef struct {
    void *device;
    void *queue;
    void *pQuery;
    void *pQuery8;
    void *pTrain;
    void *pAdam;
} EosNRCMetalCtx;

static const char *eosNRCMetalSource =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"struct NRCQueryParams {\n"
"    uint n, inDim, h, numLayers, useGELU, useSoftplus;\n"
"    uint offW[4], offB[4];\n"
"    uint offOutW, offOutB;\n"
"};\n"
"\n"
"struct NRCTrainParams {\n"
"    uint n, inDim, h, numLayers, totalParams, useGELU, useSoftplus;\n"
"    float invScale;\n"
"    uint offW[4], offB[4];\n"
"    uint offOutW, offOutB;\n"
"};\n"
"\n"
"struct NRCAdamParams {\n"
"    uint totalParams, numBlocks;\n"
"    float lr, beta1, beta2, eps, bc1, bc2, gradClip;\n"
"};\n"
"\n"
"inline float nrc_gelu_tanh(float x) {\n"
"    const float c = 0.7978845608f;\n"
"    float u = c * (x + 0.044715f * x * x * x);\n"
"    u = clamp(u, -15.0f, 15.0f);\n"
"    return 0.5f * x * (1.0f + tanh(u));\n"
"}\n"
"\n"
"inline float nrc_hidden_act(float x, uint useGELU) {\n"
"    return useGELU ? nrc_gelu_tanh(x) : max(x, 0.0f);\n"
"}\n"
"\n"
"inline float nrc_hidden_act_deriv(float x, uint useGELU) {\n"
"    if (!useGELU) return x > 0.0f ? 1.0f : 0.0f;\n"
"    const float c = 0.7978845608f;\n"
"    const float k = 0.044715f;\n"
"    float u = c * (x + k * x * x * x);\n"
"    if (u > 15.0f) return 1.0f;\n"
"    if (u < -15.0f) return 0.0f;\n"
"    float th = tanh(u);\n"
"    float sech2 = 1.0f - th * th;\n"
"    float du = c * (1.0f + 3.0f * k * x * x);\n"
"    return 0.5f * (1.0f + th) + 0.5f * x * sech2 * du;\n"
"}\n"
"\n"
"inline float nrc_softplus(float x) {\n"
"    if (x > 20.0f) return x;\n"
"    if (x < -20.0f) return exp(x);\n"
"    return log(1.0f + exp(x));\n"
"}\n"
"\n"
"inline float nrc_sigmoid(float x) {\n"
"    if (x >= 0.0f) {\n"
"        float e = exp(-x);\n"
"        return 1.0f / (1.0f + e);\n"
"    }\n"
"    float e = exp(x);\n"
"    return e / (1.0f + e);\n"
"}\n"
"\n"
"// Fused inference: zero intermediate DRAM round-trips.\n"
"// 1 simdgroup (32 threads) handles 1 ray; activations live in threadgroup memory.\n"
"template<uint NUM_SG, uint RAYS>\n"
"inline void nrc_query_multiray_impl(\n"
"    device const float *inputs,\n"
"    device const float *weightsT,\n"
"    device float *out,\n"
"    constant NRCQueryParams &p,\n"
"    uint tid, uint tgid,\n"
"    threadgroup float *sActBase)\n"
"{\n"
"    uint sg = tid >> 5;\n"
"    uint lane = tid & 31u;\n"
"    uint baseRay = (tgid * NUM_SG + sg) * RAYS;\n"
"    if (baseRay >= p.n) return;\n"
"    uint validRays = (baseRay + RAYS <= p.n) ? RAYS : (p.n - baseRay);\n"
"\n"
"    threadgroup float *sAct = sActBase + sg * RAYS * 64u;\n"
"\n"
"    for (uint r = 0u; r < RAYS; ++r) {\n"
"        if (r < validRays) {\n"
"            device const float *inRow = inputs + size_t(baseRay + r) * 48u;\n"
"            threadgroup float *dst = sAct + r * 64u;\n"
"            for (uint k = lane; k < p.inDim; k += 32u) dst[k] = inRow[k];\n"
"        }\n"
"    }\n"
"    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"    uint h = p.h;\n"
"    uint o0 = lane;\n"
"    uint o1 = lane + 32u;\n"
"    bool has0 = (o0 < h);\n"
"    bool has1 = (o1 < h);\n"
"\n"
"    // Layer 0\n"
"    {\n"
"        device const float *wT = weightsT + p.offW[0];\n"
"        device const float *b = weightsT + p.offB[0];\n"
"        float b0 = has0 ? b[o0] : 0.0f;\n"
"        float b1 = has1 ? b[o1] : 0.0f;\n"
"        float a0[RAYS], a1[RAYS];\n"
"        for (uint r = 0u; r < RAYS; ++r) { a0[r] = b0; a1[r] = b1; }\n"
"        for (uint k = 0u; k < p.inDim; ++k) {\n"
"            device const float *wRow = wT + k * h;\n"
"            float w0 = has0 ? wRow[o0] : 0.0f;\n"
"            float w1 = has1 ? wRow[o1] : 0.0f;\n"
"            for (uint r = 0u; r < RAYS; ++r) {\n"
"                float xk = sAct[r * 64u + k];\n"
"                a0[r] = fma(w0, xk, a0[r]);\n"
"                a1[r] = fma(w1, xk, a1[r]);\n"
"            }\n"
"        }\n"
"        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint r = 0u; r < RAYS; ++r) {\n"
"            if (has0) sAct[r * 64u + o0] = nrc_hidden_act(a0[r], p.useGELU);\n"
"            if (has1) sAct[r * 64u + o1] = nrc_hidden_act(a1[r], p.useGELU);\n"
"        }\n"
"        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"\n"
"    // Hidden layers 1..numLayers-1\n"
"    for (uint l = 1u; l < p.numLayers; ++l) {\n"
"        device const float *wT = weightsT + p.offW[l];\n"
"        device const float *b = weightsT + p.offB[l];\n"
"        float b0 = has0 ? b[o0] : 0.0f;\n"
"        float b1 = has1 ? b[o1] : 0.0f;\n"
"        float a0[RAYS], a1[RAYS];\n"
"        for (uint r = 0u; r < RAYS; ++r) { a0[r] = b0; a1[r] = b1; }\n"
"        for (uint k = 0u; k < h; ++k) {\n"
"            device const float *wRow = wT + k * h;\n"
"            float w0 = has0 ? wRow[o0] : 0.0f;\n"
"            float w1 = has1 ? wRow[o1] : 0.0f;\n"
"            for (uint r = 0u; r < RAYS; ++r) {\n"
"                float xk = sAct[r * 64u + k];\n"
"                a0[r] = fma(w0, xk, a0[r]);\n"
"                a1[r] = fma(w1, xk, a1[r]);\n"
"            }\n"
"        }\n"
"        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint r = 0u; r < RAYS; ++r) {\n"
"            if (has0) sAct[r * 64u + o0] = nrc_hidden_act(a0[r], p.useGELU);\n"
"            if (has1) sAct[r * 64u + o1] = nrc_hidden_act(a1[r], p.useGELU);\n"
"        }\n"
"        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"\n"
"    // Output layer h -> 3 via simd_sum\n"
"    device const float *outW = weightsT + p.offOutW;\n"
"    device const float *outB = weightsT + p.offOutB;\n"
"    float w00 = has0 ? outW[0u * h + o0] : 0.0f;\n"
"    float w10 = has0 ? outW[1u * h + o0] : 0.0f;\n"
"    float w20 = has0 ? outW[2u * h + o0] : 0.0f;\n"
"    float w01 = has1 ? outW[0u * h + o1] : 0.0f;\n"
"    float w11 = has1 ? outW[1u * h + o1] : 0.0f;\n"
"    float w21 = has1 ? outW[2u * h + o1] : 0.0f;\n"
"    float ob0 = outB[0], ob1 = outB[1], ob2 = outB[2];\n"
"    for (uint r = 0u; r < RAYS; ++r) {\n"
"        if (r >= validRays) break;\n"
"        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;\n"
"        if (has0) {\n"
"            float xk = sAct[r * 64u + o0];\n"
"            c0 = fma(w00, xk, c0); c1 = fma(w10, xk, c1); c2 = fma(w20, xk, c2);\n"
"        }\n"
"        if (has1) {\n"
"            float xk = sAct[r * 64u + o1];\n"
"            c0 = fma(w01, xk, c0); c1 = fma(w11, xk, c1); c2 = fma(w21, xk, c2);\n"
"        }\n"
"        c0 = simd_sum(c0); c1 = simd_sum(c1); c2 = simd_sum(c2);\n"
"        if (lane == 0u) {\n"
"            c0 += ob0; c1 += ob1; c2 += ob2;\n"
"            device float *oPtr = out + size_t(baseRay + r) * 3u;\n"
"            if (p.useSoftplus) {\n"
"                oPtr[0] = nrc_softplus(c0);\n"
"                oPtr[1] = nrc_softplus(c1);\n"
"                oPtr[2] = nrc_softplus(c2);\n"
"            } else {\n"
"                oPtr[0] = max(c0, 0.0f);\n"
"                oPtr[1] = max(c1, 0.0f);\n"
"                oPtr[2] = max(c2, 0.0f);\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"kernel void nrc_query_fused(\n"
"    device const float *inputs [[buffer(0)]],\n"
"    device const float *weightsT [[buffer(1)]],\n"
"    device float *out [[buffer(2)]],\n"
"    constant NRCQueryParams &p [[buffer(3)]],\n"
"    uint tid [[thread_index_in_threadgroup]],\n"
"    uint tgid [[threadgroup_position_in_grid]])\n"
"{\n"
"    threadgroup float sAct[4 * 64];\n"
"    nrc_query_multiray_impl<4, 1>(inputs, weightsT, out, p, tid, tgid, sAct);\n"
"}\n"
"\n"
"kernel void nrc_query_fused_8w(\n"
"    device const float *inputs [[buffer(0)]],\n"
"    device const float *weightsT [[buffer(1)]],\n"
"    device float *out [[buffer(2)]],\n"
"    constant NRCQueryParams &p [[buffer(3)]],\n"
"    uint tid [[thread_index_in_threadgroup]],\n"
"    uint tgid [[threadgroup_position_in_grid]])\n"
"{\n"
"    threadgroup float sAct[4 * 8 * 64];\n"
"    nrc_query_multiray_impl<4, 8>(inputs, weightsT, out, p, tid, tgid, sAct);\n"
"}\n"
"\n"
"// Contention-free fused forward+backward kernel (no float atomics!).\n"
"kernel void nrc_train_bwd(\n"
"    device const float *inputs [[buffer(0)]],\n"
"    device const float *targets [[buffer(1)]],\n"
"    device const float *weights [[buffer(2)]],\n"
"    device float *partialGrads [[buffer(3)]],\n"
"    device float *blockLosses [[buffer(4)]],\n"
"    constant NRCTrainParams &p [[buffer(5)]],\n"
"    uint tid [[thread_index_in_threadgroup]],\n"
"    uint bid [[threadgroup_position_in_grid]],\n"
"    uint gridSize [[threadgroups_per_grid]])\n"
"{\n"
"    threadgroup float sPre[4 * 64];\n"
"    threadgroup float sAct[4 * 64];\n"
"    threadgroup float sD0[64];\n"
"    threadgroup float sD1[64];\n"
"    threadgroup float sDZ[64];\n"
"    threadgroup float sDOut[3];\n"
"    threadgroup float sLoss[3];\n"
"\n"
"    device float *myGrads = partialGrads + size_t(bid) * p.totalParams;\n"
"    for (uint i = tid; i < p.totalParams; i += 128u) myGrads[i] = 0.0f;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"    // Kahan compensated loss accumulation (MSL has no fp64).\n"
"    float lossSum = 0.0f, lossComp = 0.0f;\n"
"    uint h = p.h;\n"
"\n"
"    for (uint s = bid; s < p.n; s += gridSize) {\n"
"        device const float *inRow = inputs + size_t(s) * 48u;\n"
"        device const float *tgtRow = targets + size_t(s) * 3u;\n"
"\n"
"        for (uint l = 0u; l < p.numLayers; ++l) {\n"
"            uint prevDim = (l == 0u) ? p.inDim : h;\n"
"            device const float *wL = weights + p.offW[l];\n"
"            device const float *bL = weights + p.offB[l];\n"
"            if (tid < h) {\n"
"                float acc = bL[tid];\n"
"                device const float *row = wL + tid * prevDim;\n"
"                if (l == 0u) {\n"
"                    for (uint k = 0u; k < prevDim; ++k) acc += row[k] * inRow[k];\n"
"                } else {\n"
"                    threadgroup float *prev = sAct + (l - 1u) * 64u;\n"
"                    for (uint k = 0u; k < prevDim; ++k) acc += row[k] * prev[k];\n"
"                }\n"
"                sPre[l * 64u + tid] = acc;\n"
"                sAct[l * 64u + tid] = nrc_hidden_act(acc, p.useGELU);\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        }\n"
"\n"
"        threadgroup float *lastAct = sAct + (p.numLayers - 1u) * 64u;\n"
"        if (tid < 3u) {\n"
"            device const float *wRow = weights + p.offOutW + tid * h;\n"
"            float acc = weights[p.offOutB + tid];\n"
"            for (uint k = 0u; k < h; ++k) acc += wRow[k] * lastAct[k];\n"
"            float pred, dAct;\n"
"            if (p.useSoftplus) {\n"
"                pred = nrc_softplus(acc);\n"
"                dAct = nrc_sigmoid(acc);\n"
"            } else {\n"
"                pred = max(acc, 0.0f);\n"
"                dAct = acc > 0.0f ? 1.0f : 0.0f;\n"
"            }\n"
"            float tVal = max(tgtRow[tid], 0.0f);\n"
"            float diff = pred - tVal;\n"
"            float y = (diff * diff) - lossComp;\n"
"            float t = lossSum + y;\n"
"            lossComp = (t - lossSum) - y;\n"
"            lossSum = t;\n"
"            sDOut[tid] = diff * p.invScale * dAct;\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"        if (tid < 3u) myGrads[p.offOutB + tid] += sDOut[tid];\n"
"        for (uint idx = tid; idx < 3u * h; idx += 128u) {\n"
"            uint c = idx / h;\n"
"            uint k = idx - c * h;\n"
"            myGrads[p.offOutW + idx] += sDOut[c] * lastAct[k];\n"
"        }\n"
"        if (tid < h) {\n"
"            float acc = 0.0f;\n"
"            for (uint c = 0u; c < 3u; ++c) acc += weights[p.offOutW + c * h + tid] * sDOut[c];\n"
"            sD0[tid] = acc;\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"        threadgroup float *dCurr = sD0;\n"
"        threadgroup float *dPrev = sD1;\n"
"        for (int l = int(p.numLayers) - 1; l >= 0; --l) {\n"
"            uint lu = uint(l);\n"
"            uint prevDim = (lu == 0u) ? p.inDim : h;\n"
"            device const float *wL = weights + p.offW[lu];\n"
"            if (tid < h) {\n"
"                float dz = dCurr[tid] * nrc_hidden_act_deriv(sPre[lu * 64u + tid], p.useGELU);\n"
"                sDZ[tid] = dz;\n"
"                myGrads[p.offB[lu] + tid] += dz;\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            uint wCount = h * prevDim;\n"
"            if (lu == 0u) {\n"
"                for (uint idx = tid; idx < wCount; idx += 128u) {\n"
"                    uint o = idx / prevDim;\n"
"                    uint k = idx - o * prevDim;\n"
"                    myGrads[p.offW[0] + idx] += sDZ[o] * inRow[k];\n"
"                }\n"
"            } else {\n"
"                threadgroup float *prev = sAct + (lu - 1u) * 64u;\n"
"                for (uint idx = tid; idx < wCount; idx += 128u) {\n"
"                    uint o = idx / prevDim;\n"
"                    uint k = idx - o * prevDim;\n"
"                    myGrads[p.offW[lu] + idx] += sDZ[o] * prev[k];\n"
"                }\n"
"                if (tid < h) {\n"
"                    float acc = 0.0f;\n"
"                    for (uint o = 0u; o < h; ++o) acc += wL[o * h + tid] * sDZ[o];\n"
"                    dPrev[tid] = acc;\n"
"                }\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            if (lu > 0u) {\n"
"                threadgroup float *tmp = dCurr;\n"
"                dCurr = dPrev;\n"
"                dPrev = tmp;\n"
"            }\n"
"        }\n"
"    }\n"
"\n"
"    if (tid < 3u) sLoss[tid] = lossSum;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid == 0u) blockLosses[bid] = sLoss[0] + sLoss[1] + sLoss[2];\n"
"}\n"
"\n"
"kernel void nrc_adam_reduce_update(\n"
"    device float *weights [[buffer(0)]],\n"
"    device const float *partialGrads [[buffer(1)]],\n"
"    device float *adamM [[buffer(2)]],\n"
"    device float *adamV [[buffer(3)]],\n"
"    constant NRCAdamParams &p [[buffer(4)]],\n"
"    uint i [[thread_position_in_grid]])\n"
"{\n"
"    if (i >= p.totalParams) return;\n"
"    float g = 0.0f;\n"
"    for (uint b = 0u; b < p.numBlocks; ++b) {\n"
"        g += partialGrads[size_t(b) * p.totalParams + i];\n"
"    }\n"
"    g = clamp(g, -p.gradClip, p.gradClip);\n"
"    float m = p.beta1 * adamM[i] + (1.0f - p.beta1) * g;\n"
"    float v = p.beta2 * adamV[i] + (1.0f - p.beta2) * g * g;\n"
"    adamM[i] = m;\n"
"    adamV[i] = v;\n"
"    float mHat = m / p.bc1;\n"
"    float vHat = v / p.bc2;\n"
"    weights[i] -= p.lr * mHat / (sqrt(vHat) + p.eps);\n"
"}\n";

static char *eos_nrc_dup_err(NSString *s) {
    if (!s) return NULL;
    const char *c = [s UTF8String];
    return c ? strdup(c) : NULL;
}

static int eos_nrc_ctx_create(EosNRCMetalCtx **outCtx, char **errOut) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { *errOut = strdup("Metal device unavailable"); return -1; }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) { *errOut = strdup("newCommandQueue failed"); return -1; }
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:eosNRCMetalSource] options:nil error:&err];
        if (!lib) { *errOut = eos_nrc_dup_err(err ? err.localizedDescription : @"NRC Metal compile failed"); return -1; }
        id<MTLComputePipelineState> (^mk)(NSString *) = ^id<MTLComputePipelineState>(NSString *name) {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) return nil;
            NSError *pe = nil;
            return [dev newComputePipelineStateWithFunction:fn error:&pe];
        };
        id<MTLComputePipelineState> pQ = mk(@"nrc_query_fused");
        id<MTLComputePipelineState> pQ8 = mk(@"nrc_query_fused_8w");
        id<MTLComputePipelineState> pT = mk(@"nrc_train_bwd");
        id<MTLComputePipelineState> pA = mk(@"nrc_adam_reduce_update");
        if (!pQ || !pQ8 || !pT || !pA) { *errOut = strdup("missing NRC Metal pipeline"); return -2; }
        EosNRCMetalCtx *c = (EosNRCMetalCtx *)calloc(1, sizeof(EosNRCMetalCtx));
        c->device = (__bridge_retained void *)dev;
        c->queue = (__bridge_retained void *)q;
        c->pQuery = (__bridge_retained void *)pQ;
        c->pQuery8 = (__bridge_retained void *)pQ8;
        c->pTrain = (__bridge_retained void *)pT;
        c->pAdam = (__bridge_retained void *)pA;
        *outCtx = c;
        return 0;
    }
}

static void eos_nrc_rel(void *p) { if (p) (void)(__bridge_transfer id)p; }

static void eos_nrc_ctx_destroy(EosNRCMetalCtx *c) {
    if (!c) return;
    eos_nrc_rel(c->pAdam);
    eos_nrc_rel(c->pTrain);
    eos_nrc_rel(c->pQuery8);
    eos_nrc_rel(c->pQuery);
    eos_nrc_rel(c->queue);
    eos_nrc_rel(c->device);
    free(c);
}

static void *eos_nrc_alloc(EosNRCMetalCtx *c, size_t nBytes) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)c->device;
        id<MTLBuffer> b = [dev newBufferWithLength:nBytes options:MTLResourceStorageModeShared];
        return b ? (__bridge_retained void *)b : NULL;
    }
}

static void *eos_nrc_contents(void *buf) { return [(__bridge id<MTLBuffer>)buf contents]; }

static int eos_nrc_run_query(EosNRCMetalCtx *c, void *inBuf, void *wtBuf, void *outBuf, const EosNRCQueryParams *p) {
    @autoreleasepool {
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)c->queue;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        if (!cb || !e) return 1;
        bool use8 = (p->n >= 1024u);
        id<MTLComputePipelineState> ps = (__bridge id<MTLComputePipelineState>)(use8 ? c->pQuery8 : c->pQuery);
        uint32_t raysPerTG = use8 ? 32u : 4u;
        uint32_t threads = 128u;
        [e setComputePipelineState:ps];
        [e setBuffer:(__bridge id<MTLBuffer>)inBuf offset:0 atIndex:0];
        [e setBuffer:(__bridge id<MTLBuffer>)wtBuf offset:0 atIndex:1];
        [e setBuffer:(__bridge id<MTLBuffer>)outBuf offset:0 atIndex:2];
        [e setBytes:p length:sizeof(*p) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((p->n + raysPerTG - 1u) / raysPerTG, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return cb.status != MTLCommandBufferStatusCompleted;
    }
}

static int eos_nrc_run_train(
    EosNRCMetalCtx *c,
    void *inBuf, void *tgtBuf, void *wBuf,
    void *pgBuf, void *blBuf, void *mBuf, void *vBuf,
    const EosNRCTrainParams *tp, const EosNRCAdamParams *ap)
{
    @autoreleasepool {
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)c->queue;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        if (!cb || !e) return 1;

        [e setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pTrain];
        [e setBuffer:(__bridge id<MTLBuffer>)inBuf offset:0 atIndex:0];
        [e setBuffer:(__bridge id<MTLBuffer>)tgtBuf offset:0 atIndex:1];
        [e setBuffer:(__bridge id<MTLBuffer>)wBuf offset:0 atIndex:2];
        [e setBuffer:(__bridge id<MTLBuffer>)pgBuf offset:0 atIndex:3];
        [e setBuffer:(__bridge id<MTLBuffer>)blBuf offset:0 atIndex:4];
        [e setBytes:tp length:sizeof(*tp) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(ap->numBlocks, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [e setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pAdam];
        [e setBuffer:(__bridge id<MTLBuffer>)wBuf offset:0 atIndex:0];
        [e setBuffer:(__bridge id<MTLBuffer>)pgBuf offset:0 atIndex:1];
        [e setBuffer:(__bridge id<MTLBuffer>)mBuf offset:0 atIndex:2];
        [e setBuffer:(__bridge id<MTLBuffer>)vBuf offset:0 atIndex:3];
        [e setBytes:ap length:sizeof(*ap) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake((ap->totalParams + 255u) / 256u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return cb.status != MTLCommandBufferStatusCompleted;
    }
}
*/
import "C"

import (
	"fmt"
	"math"
	"os"
	"sync"
	"unsafe"
)

const nrcMetalMaxTrainBlks = 64

// MetalRunner holds compiled Metal pipelines and unified shared buffers for
// zero-copy NRC inference and online Adam training on Apple Silicon.
type MetalRunner struct {
	mu  sync.Mutex
	ctx *C.EosNRCMetalCtx

	bIn, bOut, bTgt        unsafe.Pointer
	bWT, bW, bAdamM, bAdamV unsafe.Pointer
	bPG, bBL               unsafe.Pointer

	capIn, capOut, capTgt int
	capParams, capPG      int
	hostWT                []float32
	closed                bool
}

var (
	defaultNRCMetalMu sync.Mutex
	defaultNRCMetal   *MetalRunner
)

func getDefaultNRCMetalRunner() (*MetalRunner, error) {
	defaultNRCMetalMu.Lock()
	defer defaultNRCMetalMu.Unlock()
	if defaultNRCMetal != nil {
		return defaultNRCMetal, nil
	}
	r, err := NewMetalRunner()
	if err != nil {
		return nil, err
	}
	defaultNRCMetal = r
	return r, nil
}

// NewMetalRunner initializes an NRC Metal runner on the default Metal device.
func NewMetalRunner() (*MetalRunner, error) {
	var ctx *C.EosNRCMetalCtx
	var cerr *C.char
	if rc := C.eos_nrc_ctx_create(&ctx, &cerr); rc != 0 {
		msg := "init failed"
		if cerr != nil {
			msg = C.GoString(cerr)
			C.free(unsafe.Pointer(cerr))
		}
		return nil, fmt.Errorf("nrc metal: %s", msg)
	}
	return &MetalRunner{ctx: ctx}, nil
}

// Close releases all Metal buffers and pipelines owned by r.
func (r *MetalRunner) Close() error {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed {
		return nil
	}
	r.closed = true
	for _, p := range []unsafe.Pointer{r.bIn, r.bOut, r.bTgt, r.bWT, r.bW, r.bAdamM, r.bAdamV, r.bPG, r.bBL} {
		if p != nil {
			C.eos_nrc_rel(p)
		}
	}
	C.eos_nrc_ctx_destroy(r.ctx)
	r.ctx = nil
	return nil
}

func (r *MetalRunner) ensureBuf(buf *unsafe.Pointer, cap *int, elems int) {
	if elems <= *cap && *buf != nil {
		return
	}
	if *buf != nil {
		C.eos_nrc_rel(*buf)
	}
	*buf = C.eos_nrc_alloc(r.ctx, C.size_t(elems*4))
	*cap = elems
}

func packNRCMetalTransposed(w *Weights, flat, wt []float32, off WeightOffsets) {
	h := w.Config.HiddenDim
	inDim := w.Config.InputDim
	copy(wt, flat)
	for l := 0; l < w.Config.NumLayers; l++ {
		prevDim := h
		if l == 0 {
			prevDim = inDim
		}
		src := w.Hidden[l].W
		dst := wt[off.HiddenW[l]:]
		for o := 0; o < h; o++ {
			for k := 0; k < prevDim; k++ {
				dst[k*h+o] = src[o*prevDim+k]
			}
		}
	}
}

// UploadWeights packs and stages transposed query weights in unified memory.
func (r *MetalRunner) UploadWeights(w *Weights) (WeightOffsets, error) {
	flat, off, err := w.PackFlatWeights()
	if err != nil {
		return WeightOffsets{}, err
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	total := len(flat)
	r.ensureBuf(&r.bWT, &r.capParams, total)
	if cap(r.hostWT) < total {
		r.hostWT = make([]float32, total)
	} else {
		r.hostWT = r.hostWT[:total]
	}
	packNRCMetalTransposed(w, flat, r.hostWT, off)
	dst := unsafe.Slice((*float32)(C.eos_nrc_contents(r.bWT)), total)
	copy(dst, r.hostWT)
	return off, nil
}

// QueryResident runs fused NRC inference on Metal using pre-uploaded weights.
func (r *MetalRunner) QueryResident(w *Weights, off WeightOffsets, inputs [][48]float32, out [][3]float32) error {
	n := len(inputs)
	if n == 0 {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.ensureBuf(&r.bIn, &r.capIn, n*48)
	r.ensureBuf(&r.bOut, &r.capOut, n*3)
	inDst := unsafe.Slice((*float32)(C.eos_nrc_contents(r.bIn)), n*48)
	copy(inDst, unsafe.Slice(&inputs[0][0], n*48))

	useGELU := C.uint32_t(0)
	if w.Config.Activation == ActivationGELU {
		useGELU = 1
	}
	useSoftplus := C.uint32_t(0)
	if w.Config.OutputAct != OutputActReLU {
		useSoftplus = 1
	}
	p := C.EosNRCQueryParams{
		n:           C.uint32_t(n),
		inDim:       C.uint32_t(w.Config.InputDim),
		h:           C.uint32_t(w.Config.HiddenDim),
		numLayers:   C.uint32_t(w.Config.NumLayers),
		useGELU:     useGELU,
		useSoftplus: useSoftplus,
		offOutW:     C.uint32_t(off.OutW),
		offOutB:     C.uint32_t(off.OutB),
	}
	for l := 0; l < 4; l++ {
		p.offW[l] = C.uint32_t(off.HiddenW[l])
		p.offB[l] = C.uint32_t(off.HiddenB[l])
	}
	if rc := C.eos_nrc_run_query(r.ctx, r.bIn, r.bWT, r.bOut, &p); rc != 0 {
		return fmt.Errorf("nrc metal: query failed rc=%d", int(rc))
	}
	outSrc := unsafe.Slice((*float32)(C.eos_nrc_contents(r.bOut)), n*3)
	copy(unsafe.Slice(&out[0][0], n*3), outSrc)
	return nil
}

// Query runs fused NRC inference on Metal (uploads weights each call for freshness).
func (r *MetalRunner) Query(w *Weights, inputs [][48]float32, out [][3]float32) error {
	off, err := r.UploadWeights(w)
	if err != nil {
		return err
	}
	return r.QueryResident(w, off, inputs, out)
}

// OnlineTrainStep runs one online backpropagation + gradient-clipped Adam step
// in a single Metal command buffer and syncs updated weights/state back into w.
func (r *MetalRunner) OnlineTrainStep(w *Weights, inputs [][48]float32, targetRadiance [][3]float32, lr float32) (float32, error) {
	n := len(inputs)
	if w == nil || n == 0 || len(targetRadiance) != n {
		return 0, nil
	}
	if lr <= 0 {
		lr = w.Config.LearningRate
	}
	gradClip := w.Config.EffectiveGradClip()
	flat, off, err := w.PackFlatWeights()
	if err != nil {
		return 0, err
	}
	totalParams := len(flat)
	numBlocks := min(nrcMetalMaxTrainBlks, max(1, (n+15)/16))
	if len(w.adamM) != totalParams || len(w.adamV) != totalParams {
		w.adamM = make([]float32, totalParams)
		w.adamV = make([]float32, totalParams)
		w.adamStep = 0
	}

	r.mu.Lock()
	defer r.mu.Unlock()
	r.ensureBuf(&r.bIn, &r.capIn, n*48)
	r.ensureBuf(&r.bTgt, &r.capTgt, n*3)
	var wCap int = r.capParams
	r.ensureBuf(&r.bW, &wCap, totalParams)
	var mCap int = r.capParams
	r.ensureBuf(&r.bAdamM, &mCap, totalParams)
	var vCap int = r.capParams
	r.ensureBuf(&r.bAdamV, &vCap, totalParams)
	if wCap > r.capParams {
		r.capParams = wCap
	}
	r.ensureBuf(&r.bPG, &r.capPG, numBlocks*totalParams)
	if r.bBL == nil {
		r.bBL = C.eos_nrc_alloc(r.ctx, C.size_t(nrcMetalMaxTrainBlks*4))
	}

	copy(unsafe.Slice((*float32)(C.eos_nrc_contents(r.bIn)), n*48), unsafe.Slice(&inputs[0][0], n*48))
	copy(unsafe.Slice((*float32)(C.eos_nrc_contents(r.bTgt)), n*3), unsafe.Slice(&targetRadiance[0][0], n*3))
	copy(unsafe.Slice((*float32)(C.eos_nrc_contents(r.bW)), totalParams), flat)
	copy(unsafe.Slice((*float32)(C.eos_nrc_contents(r.bAdamM)), totalParams), w.adamM)
	copy(unsafe.Slice((*float32)(C.eos_nrc_contents(r.bAdamV)), totalParams), w.adamV)

	useGELU := C.uint32_t(0)
	if w.Config.Activation == ActivationGELU {
		useGELU = 1
	}
	useSoftplus := C.uint32_t(0)
	if w.Config.OutputAct != OutputActReLU {
		useSoftplus = 1
	}
	tp := C.EosNRCTrainParams{
		n:           C.uint32_t(n),
		inDim:       C.uint32_t(w.Config.InputDim),
		h:           C.uint32_t(w.Config.HiddenDim),
		numLayers:   C.uint32_t(w.Config.NumLayers),
		totalParams: C.uint32_t(totalParams),
		useGELU:     useGELU,
		useSoftplus: useSoftplus,
		invScale:    C.float(float32(2.0 / float64(n*DefaultOutputDim))),
		offOutW:     C.uint32_t(off.OutW),
		offOutB:     C.uint32_t(off.OutB),
	}
	for l := 0; l < 4; l++ {
		tp.offW[l] = C.uint32_t(off.HiddenW[l])
		tp.offB[l] = C.uint32_t(off.HiddenB[l])
	}
	nextStep := w.adamStep + 1
	bc1 := float32(1.0 - math.Pow(float64(DefaultAdamBeta1), float64(nextStep)))
	bc2 := float32(1.0 - math.Pow(float64(DefaultAdamBeta2), float64(nextStep)))
	ap := C.EosNRCAdamParams{
		totalParams: C.uint32_t(totalParams),
		numBlocks:   C.uint32_t(numBlocks),
		lr:          C.float(lr),
		beta1:       C.float(DefaultAdamBeta1),
		beta2:       C.float(DefaultAdamBeta2),
		eps:         C.float(DefaultAdamEps),
		bc1:         C.float(bc1),
		bc2:         C.float(bc2),
		gradClip:    C.float(gradClip),
	}
	if rc := C.eos_nrc_run_train(r.ctx, r.bIn, r.bTgt, r.bW, r.bPG, r.bBL, r.bAdamM, r.bAdamV, &tp, &ap); rc != 0 {
		return 0, fmt.Errorf("nrc metal: train failed rc=%d", int(rc))
	}

	losses := unsafe.Slice((*float32)(C.eos_nrc_contents(r.bBL)), numBlocks)
	var totalLoss float64
	for _, lv := range losses {
		totalLoss += float64(lv)
	}
	copy(flat, unsafe.Slice((*float32)(C.eos_nrc_contents(r.bW)), totalParams))
	copy(w.adamM, unsafe.Slice((*float32)(C.eos_nrc_contents(r.bAdamM)), totalParams))
	copy(w.adamV, unsafe.Slice((*float32)(C.eos_nrc_contents(r.bAdamV)), totalParams))
	w.adamStep = nextStep
	if err := w.UnpackFlatWeights(flat); err != nil {
		return 0, err
	}
	return float32(totalLoss / float64(n*DefaultOutputDim)), nil
}

// QueryMetal executes fused NRC inference on Metal, falling back to QueryCPU
// when EOS_NRC_NO_GPU=1 or Metal is unavailable.
func QueryMetal(w *Weights, inputs [][48]float32) ([][3]float32, error) {
	if w == nil || len(inputs) == 0 {
		return nil, nil
	}
	if os.Getenv("EOS_NRC_NO_GPU") == "1" {
		return QueryCPU(w, inputs), nil
	}
	r, err := getDefaultNRCMetalRunner()
	if err != nil {
		return QueryCPU(w, inputs), nil
	}
	out := make([][3]float32, len(inputs))
	if err := r.Query(w, inputs, out); err != nil {
		return nil, err
	}
	return out, nil
}

// OnlineTrainStepMetal runs one online backpropagation + gradient-clipped Adam
// step on Metal, falling back to OnlineTrainStepCPU when EOS_NRC_NO_GPU=1 or
// Metal is unavailable.
func OnlineTrainStepMetal(w *Weights, inputs [][48]float32, targetRadiance [][3]float32, lr float32) (float32, error) {
	if w == nil || len(inputs) == 0 || len(targetRadiance) != len(inputs) {
		return 0, nil
	}
	if os.Getenv("EOS_NRC_NO_GPU") == "1" {
		return OnlineTrainStepCPU(w, inputs, targetRadiance, lr), nil
	}
	r, err := getDefaultNRCMetalRunner()
	if err != nil {
		return OnlineTrainStepCPU(w, inputs, targetRadiance, lr), nil
	}
	return r.OnlineTrainStep(w, inputs, targetRadiance, lr)
}
