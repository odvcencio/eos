//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"fmt"
	"math"
	"os"
	"runtime"
	"unsafe"
)

type dfCUDAWeightNVFP4 struct {
	codes  uint64
	scales uint64
	scale2 float32
	rows   int
	cols   int
}

type dfCUDAWeightBF16 struct {
	ptr  uint64
	rows int
	cols int
}

type dfCUDAHostMatrix struct {
	kind   string // "NVFP4" or "BF16"
	offC   int
	offS   int
	lenC   int
	lenS   int
	scale2 float32
	rows   int
	cols   int
}

type dfCUDAHostLayer struct {
	pinned unsafe.Pointer
	heap   []byte
	bytes  int
	q, k, v, o, gate, up, down dfCUDAHostMatrix
	attnConvProj, mlpConvProj  dfCUDAHostMatrix
}

type dfCUDALayer struct {
	inputNorm, postNorm, qNorm, kNorm uint64
	attnConvBase, mlpConvBase         uint64
	attnConvProj, mlpConvProj         dfCUDAWeightBF16
	q, k, v, o, gate, up, down        dfCUDAWeightNVFP4
	kCache, vCache                    uint64 // FP16 [ctxWindow, kvDim]
	stagedAttn                        dfCUDAHostLayer
	stagedMLP                         dfCUDAHostLayer
}

type dflash2CUDAStageOpts struct {
	extBases     [2]uint64
	extCap       int
	preferStaged bool
}

// dflash2CUDAEngine runs the 5-layer DFlash-2 speculative drafter natively on CUDA
// in either resident ("gpu", ~1.66 GB VRAM) or pinned-staged ("staged", ~44 MiB
// VRAM when sharing target spill staging buffers, or ~315 MiB standalone) mode.
// The candidate selector codebooks stay in host RAM (0 VRAM) because only 1
// predecessor + top-K successor rows are read per drafted token.
type dfGraphKey struct {
	blockCount int
	newTier    int // 0: no new taps, 1: nNew==1, 2: nNew in [2..8], 3: nNew in [9..16]
	dTaps      uint64
	tapCapRows int
}

type dfGraphOps struct {
	module       uintptr
	gatherTapsDS uintptr
	kCacheF16DS  uintptr
	kNormRoPEDS  uintptr
	attentionDS  uintptr
}

const dflash2GraphDSSource = `
__device__ __forceinline__ unsigned short dfg_f32_to_f16(float x) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

__device__ __forceinline__ float dfg_f16_to_f32(unsigned short h) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h));
    return x;
}

__device__ __forceinline__ float dfg_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

// Device-state tap gather: state = [ctxStart, nNew, totalCtx, startRow].
extern "C" __global__ __launch_bounds__(256) void dflash_gather_taps_ds(
    float* __restrict__ dst,
    const float* __restrict__ dTaps,
    int tapCapRows, int nTaps, int hidden,
    const int* __restrict__ state)
{
    const int nNew = state[1];
    const int startRow = state[3];
    const int total = nNew * nTaps * hidden;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int h = idx % hidden;
    const int tmp = idx / hidden;
    const int ti = tmp % nTaps;
    const int r = tmp / nTaps;
    dst[idx] = dTaps[((size_t)ti * tapCapRows + startRow + r) * hidden + h];
}

// Device-state wrapper matching dflash_k_norm_rope_cache_f16 bit-for-bit.
// state = [ctxStart, nNew, totalCtx, startRow].
extern "C" __global__ __launch_bounds__(128) void dflash_k_norm_rope_cache_f16_ds(
    const float* __restrict__ kIn,
    const float* __restrict__ vIn,
    const float* __restrict__ kNorm,
    unsigned short* __restrict__ kCache,
    unsigned short* __restrict__ vCache,
    int nKV, int headDim, float eps, float ropeTheta,
    const int* __restrict__ state, int window)
{
    const int ctxStart = state[0];
    const int nNew = state[1];
    const int kvh = blockIdx.x;
    const int row = blockIdx.y;
    if (kvh >= nKV || row >= nNew || headDim <= 0 || headDim > 256 || window <= 0) return;
    if (row + window < nNew) return;

    const int t = threadIdx.x;
    const int half = headDim >> 1;
    const int pos = ctxStart + row;
    const int slot = pos % window;
    const size_t inOff = ((size_t)row * nKV + kvh) * headDim;
    const size_t outOff = ((size_t)slot * nKV + kvh) * headDim;
    const float* kSrc = kIn + inOff;
    const float* vSrc = vIn + inOff;
    unsigned short* kDst = kCache + outOff;
    unsigned short* vDst = vCache + outOff;

    __shared__ float smK[256];
    __shared__ float smRed[128];

    float sq = 0.0f;
    for (int i = t; i < headDim; i += 128) {
        const float val = kSrc[i];
        sq = fmaf(val, val, sq);
    }
    smRed[t] = sq;
    __syncthreads();
    #pragma unroll
    for (int s = 64; s > 0; s >>= 1) {
        if (t < s) smRed[t] += smRed[t + s];
        __syncthreads();
    }
    const float inv = rsqrtf(smRed[0] / (float)headDim + eps);
    for (int i = t; i < headDim; i += 128) {
        smK[i] = kSrc[i] * inv * kNorm[i];
    }
    __syncthreads();
    for (int i = t; i < half; i += 128) {
        const float ang = (float)pos * powf(ropeTheta, -(float)i / (float)half);
        float sn, cs;
        __sincosf(ang, &sn, &cs);
        const float u = smK[i];
        const float w = smK[i + half];
        kDst[i] = dfg_f32_to_f16(cs * u - sn * w);
        kDst[i + half] = dfg_f32_to_f16(sn * u + cs * w);
    }
    for (int i = t; i < headDim; i += 128) {
        vDst[i] = dfg_f32_to_f16(vSrc[i]);
    }
}

// Device-state wrapper matching dflash_k_norm_rope_blk_f32 bit-for-bit.
// state = [ctxStart, nNew, totalCtx, startRow].
extern "C" __global__ __launch_bounds__(128) void dflash_k_norm_rope_blk_f32_ds(
    float* __restrict__ kBlk,
    const float* __restrict__ kNorm,
    int nKV, int headDim, float eps, float ropeTheta,
    const int* __restrict__ state, int batch)
{
    const int totalCtx = state[2];
    const int kvh = blockIdx.x;
    const int row = blockIdx.y;
    if (kvh >= nKV || row >= batch || headDim <= 0 || headDim > 256) return;

    const int t = threadIdx.x;
    const int half = headDim >> 1;
    const int pos = totalCtx + row;
    float* kp = kBlk + ((size_t)row * nKV + kvh) * headDim;

    __shared__ float smK[256];
    __shared__ float smRed[128];

    float sq = 0.0f;
    for (int i = t; i < headDim; i += 128) {
        const float val = kp[i];
        sq = fmaf(val, val, sq);
    }
    smRed[t] = sq;
    __syncthreads();
    #pragma unroll
    for (int s = 64; s > 0; s >>= 1) {
        if (t < s) smRed[t] += smRed[t + s];
        __syncthreads();
    }
    const float inv = rsqrtf(smRed[0] / (float)headDim + eps);
    for (int i = t; i < headDim; i += 128) {
        smK[i] = kp[i] * inv * kNorm[i];
    }
    __syncthreads();
    for (int i = t; i < half; i += 128) {
        const float ang = (float)pos * powf(ropeTheta, -(float)i / (float)half);
        float sn, cs;
        __sincosf(ang, &sn, &cs);
        const float u = smK[i];
        const float w = smK[i + half];
        kp[i] = cs * u - sn * w;
        kp[i + half] = sn * u + cs * w;
    }
}

// Device-state wrapper matching dflash_noncausal_gqa_ctx_f32 bit-for-bit.
// state = [ctxStart, nNew, totalCtx, startRow].
extern "C" __global__ __launch_bounds__(128) void dflash_noncausal_gqa_ctx_f32_ds(
    const float* __restrict__ q,
    const unsigned short* __restrict__ kCache,
    const unsigned short* __restrict__ vCache,
    const float* __restrict__ kBlk,
    const float* __restrict__ vBlk,
    const float* __restrict__ qNorm,
    float* __restrict__ out,
    int nQ, int nKV, int headDim, float eps, float ropeTheta,
    const int* __restrict__ state, int window, int batch)
{
    const int totalCtx = state[2];
    const int head = blockIdx.x;
    const int qRow = blockIdx.y;
    if (head >= nQ || qRow >= batch || batch <= 0 || batch > 16 || headDim <= 0 || headDim > 256 || window <= 0) return;

    const int group = nQ / nKV;
    const int kvHead = head / group;
    const int half = headDim >> 1;
    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int qPos = totalCtx + qRow;
    const float scale = rsqrtf((float)headDim);

    __shared__ float smQ[256];
    __shared__ float smRed[4];

    const float* qSrc = q + ((size_t)qRow * nQ + head) * headDim;
    float qSq = 0.0f;
    for (int i = t; i < headDim; i += 128) {
        const float val = qSrc[i];
        qSq = fmaf(val, val, qSq);
    }
    qSq = dfg_warp_sum(qSq);
    if (lane == 0) smRed[warp] = qSq;
    __syncthreads();
    if (t == 0) smRed[0] = rsqrtf((smRed[0] + smRed[1] + smRed[2] + smRed[3]) / (float)headDim + eps);
    __syncthreads();
    const float qInv = smRed[0];
    for (int i = t; i < headDim; i += 128) {
        smQ[i] = qSrc[i] * qInv * qNorm[i];
    }
    __syncthreads();
    for (int i = t; i < half; i += 128) {
        const float ang = (float)qPos * powf(ropeTheta, -(float)i / (float)half);
        float sn, cs;
        __sincosf(ang, &sn, &cs);
        const float u = smQ[i];
        const float w = smQ[i + half];
        smQ[i] = cs * u - sn * w;
        smQ[i + half] = sn * u + cs * w;
    }
    __syncthreads();

    float m = -3.402823466e+38f;
    float l = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;
    const bool has0 = (t < headDim);
    const bool has1 = (t + 128 < headDim);

    const int activeCtx = min(totalCtx, window);
    const int startPos = totalCtx - activeCtx;
    for (int p = startPos; p < totalCtx; p++) {
        if (qPos - p >= window) continue;
        const int slot = p % window;
        const size_t kvOff = ((size_t)slot * nKV + kvHead) * headDim;
        const unsigned short* kPtr = kCache + kvOff;
        const unsigned short* vPtr = vCache + kvOff;
        float dot = 0.0f;
        if (has0) dot = fmaf(smQ[t], dfg_f16_to_f32(kPtr[t]), dot);
        if (has1) dot = fmaf(smQ[t + 128], dfg_f16_to_f32(kPtr[t + 128]), dot);
        dot = dfg_warp_sum(dot);
        if (lane == 0) smRed[warp] = dot;
        __syncthreads();
        const float sc = (smRed[0] + smRed[1] + smRed[2] + smRed[3]) * scale;
        const float newM = fmaxf(m, sc);
        const float alpha = expf(m - newM);
        const float beta = expf(sc - newM);
        l = l * alpha + beta;
        if (has0) acc0 = fmaf(acc0, alpha, beta * dfg_f16_to_f32(vPtr[t]));
        if (has1) acc1 = fmaf(acc1, alpha, beta * dfg_f16_to_f32(vPtr[t + 128]));
        m = newM;
        __syncthreads();
    }

    for (int kb = 0; kb < batch; kb++) {
        const size_t kvOff = ((size_t)kb * nKV + kvHead) * headDim;
        const float* kPtr = kBlk + kvOff;
        const float* vPtr = vBlk + kvOff;
        float dot = 0.0f;
        if (has0) dot = fmaf(smQ[t], kPtr[t], dot);
        if (has1) dot = fmaf(smQ[t + 128], kPtr[t + 128], dot);
        dot = dfg_warp_sum(dot);
        if (lane == 0) smRed[warp] = dot;
        __syncthreads();
        const float sc = (smRed[0] + smRed[1] + smRed[2] + smRed[3]) * scale;
        const float newM = fmaxf(m, sc);
        const float alpha = expf(m - newM);
        const float beta = expf(sc - newM);
        l = l * alpha + beta;
        if (has0) acc0 = fmaf(acc0, alpha, beta * vPtr[t]);
        if (has1) acc1 = fmaf(acc1, alpha, beta * vPtr[t + 128]);
        m = newM;
        __syncthreads();
    }

    const float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* dst = out + ((size_t)qRow * nQ + head) * headDim;
    if (has0) dst[t] = acc0 * invL;
    if (has1) dst[t + 128] = acc1 * invL;
}
`

func compileDFlash2GraphOps(d nvfp4Driver, info CUDAHardwareInfo) (*dfGraphOps, error) {
	ptx, err := compileNVRTCSourceToPTX(dflash2GraphDSSource, "dflash2_graph_ds.cu", info.SMMajor, info.SMMinor)
	if err != nil {
		return nil, err
	}
	o := &dfGraphOps{}
	if err := cudaErr("cuModuleLoadData(dflash2_graph_ds)", d.load(&o.module, unsafe.Pointer(&ptx[0]))); err != nil {
		return nil, err
	}
	runtime.KeepAlive(ptx)
	for _, spec := range []struct {
		n string
		p *uintptr
	}{
		{"dflash_gather_taps_ds", &o.gatherTapsDS},
		{"dflash_k_norm_rope_cache_f16_ds", &o.kCacheF16DS},
		{"dflash_k_norm_rope_blk_f32_ds", &o.kNormRoPEDS},
		{"dflash_noncausal_gqa_ctx_f32_ds", &o.attentionDS},
	} {
		name := append([]byte(spec.n), 0)
		if err := cudaErr("cuModuleGetFunction("+spec.n+")", d.fn(spec.p, o.module, &name[0])); err != nil {
			o.close(d)
			return nil, err
		}
		runtime.KeepAlive(name)
	}
	return o, nil
}

func (o *dfGraphOps) close(d nvfp4Driver) {
	if o == nil {
		return
	}
	if o.module != 0 && d.unload != nil {
		_ = d.unload(o.module)
		o.module = 0
	}
}

type dflash2CUDAEngine struct {
	ops           *dflash2CUDAOps
	d             nvfp4Driver
	stream        uintptr
	copyStream    uintptr
	computeStream uintptr
	copyDone      [2]uintptr
	computeDone   [2]uintptr
	asyncStage    bool
	mode          string
	forceFP32     bool
	ownsLM        bool

	cfg       AssistantConfig
	targetIDs []int
	theta     float32
	eps       float32

	hidden, inter, qDim, kvDim int
	nQ, nKV, headDim, vocab    int
	convK, convG, convOutDim   int
	rank, topK, maxBlock       int
	lmBlocks                   int
	ctxWindow, ctxLen          int
	maxIngest                  int

	lmDev    devNVFP4
	predBook []float32
	succBook []float32

	fc         dfCUDAWeightNVFP4
	fcStaged   dfCUDAHostLayer
	fcPrestaged bool
	hiddenNorm uint64
	normW      uint64
	hiddenProj dfCUDAWeightBF16
	layers     []dfCUDALayer

	stageBases [2]uint64
	ownsStage  [2]bool
	stageCap   int

	// Reusable device activation buffers sized for maxBlock / maxIngest.
	dConcat     uint64
	dContext    uint64
	dKNew       uint64
	dVNew       uint64
	dBlockX     uint64
	dNormY      uint64
	dDelta      uint64
	dConvOut    uint64
	dKVIn       uint64
	dQ, dK, dV  uint64
	dAttn, dO   uint64
	dGate, dUp  uint64
	dDown       uint64
	dZ          uint64
	dTopS1Vals  uint64
	dTopS1IDs   uint64
	dTopVals    uint64
	dTopIDs     uint64

	concatHost []float32
	blockHost  []float32
	zHost      []float32
	topVHost   []float32
	topIHost   []int32

	gpuBytes    uint64
	pinnedBytes uint64

	// Per-(blockCount, hasNewTaps tier, dTaps) CUDA Graph capture for resident GPU mode.
	graphEnabled    bool
	graphOps        *dfGraphOps
	graphStream     uintptr
	ownsGraphStream bool
	dDraftState     uint64 // int32[4]: [ctxStart, nNew, totalCtx, startRow]
	draftStateHost  [4]int32
	graphs          map[dfGraphKey]uintptr
	graphHits       uint64
	graphCaptures   uint64
	smMajor         int
	smMinor         int

	// Multi-slot KV ring & scratch state (enabled via EnableMultiSlot).
	maxSlots    int
	slotCtxLen  []int
	actBatchCap int
	msOps       *dfMultiSlotOps
	dCtxMeta    uint64
	dDraftMeta  uint64
	dMask       uint64
	dAnchors    uint64
	maskSet     bool
}

type dfMultiSlotOps struct {
	module            uintptr
	kCacheF16Slots    uintptr
	kNormRoPEBlkSlots uintptr
	attentionCtxSlots uintptr
	convSlots         uintptr
	prepareBlockMulti uintptr
	gatherDraftRows   uintptr
}

const dflash2MultiSlotSource = `
__device__ __forceinline__ unsigned short dfms_f32_to_f16(float x) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

__device__ __forceinline__ float dfms_f16_to_f32(unsigned short h) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h));
    return x;
}

__device__ __forceinline__ float dfms_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

// Appends nNew context rows into arbitrary (slotIdx, ctxPos) pairs using
// ctxMeta[2*row] = slotIdx, ctxMeta[2*row+1] = ctxPos.
extern "C" __global__ __launch_bounds__(128) void dflash_k_norm_rope_cache_f16_slots(
    const float* __restrict__ kIn,
    const float* __restrict__ vIn,
    const float* __restrict__ kNorm,
    unsigned short* __restrict__ kCache,
    unsigned short* __restrict__ vCache,
    const unsigned int* __restrict__ ctxMeta,
    int nKV, int headDim, float eps, float ropeTheta,
    int nNew, int window)
{
    const int kvh = blockIdx.x;
    const int row = blockIdx.y;
    if (kvh >= nKV || row >= nNew || headDim <= 0 || headDim > 256 || window <= 0) return;

    const int slotIdx = (int)ctxMeta[2 * row];
    const int pos = (int)ctxMeta[2 * row + 1];
    const int ringSlot = pos % window;
    const int t = threadIdx.x;
    const int half = headDim >> 1;
    const size_t inOff = ((size_t)row * nKV + kvh) * headDim;
    const size_t outOff = (((size_t)slotIdx * window + ringSlot) * nKV + kvh) * headDim;
    const float* kSrc = kIn + inOff;
    const float* vSrc = vIn + inOff;
    unsigned short* kDst = kCache + outOff;
    unsigned short* vDst = vCache + outOff;

    __shared__ float smK[256];
    __shared__ float smRed[128];

    float sq = 0.0f;
    for (int i = t; i < headDim; i += 128) {
        const float val = kSrc[i];
        sq = fmaf(val, val, sq);
    }
    smRed[t] = sq;
    __syncthreads();
    #pragma unroll
    for (int s = 64; s > 0; s >>= 1) {
        if (t < s) smRed[t] += smRed[t + s];
        __syncthreads();
    }
    const float inv = rsqrtf(smRed[0] / (float)headDim + eps);
    for (int i = t; i < headDim; i += 128) {
        smK[i] = kSrc[i] * inv * kNorm[i];
    }
    __syncthreads();
    for (int i = t; i < half; i += 128) {
        const float ang = (float)pos * powf(ropeTheta, -(float)i / (float)half);
        float sn, cs;
        __sincosf(ang, &sn, &cs);
        const float u = smK[i];
        const float w = smK[i + half];
        kDst[i] = dfms_f32_to_f16(cs * u - sn * w);
        kDst[i + half] = dfms_f32_to_f16(sn * u + cs * w);
    }
    for (int i = t; i < headDim; i += 128) {
        vDst[i] = dfms_f32_to_f16(vSrc[i]);
    }
}

// Per-slot K norm + split-half RoPE: pos = draftMeta[2*s + 1] + localRow.
extern "C" __global__ __launch_bounds__(128) void dflash_k_norm_rope_blk_slots_f32(
    float* __restrict__ kBlk,
    const float* __restrict__ kNorm,
    const unsigned int* __restrict__ draftMeta,
    int nKV, int headDim, float eps, float ropeTheta,
    int blk, int totalBatch)
{
    const int kvh = blockIdx.x;
    const int row = blockIdx.y;
    if (kvh >= nKV || row >= totalBatch || blk <= 0 || headDim <= 0 || headDim > 256) return;

    const int s = row / blk;
    const int localRow = row - s * blk;
    const int totalCtx = (int)draftMeta[2 * s + 1];
    const int pos = totalCtx + localRow;
    const int t = threadIdx.x;
    const int half = headDim >> 1;
    float* kp = kBlk + ((size_t)row * nKV + kvh) * headDim;

    __shared__ float smK[256];
    __shared__ float smRed[128];

    float sq = 0.0f;
    for (int i = t; i < headDim; i += 128) {
        const float val = kp[i];
        sq = fmaf(val, val, sq);
    }
    smRed[t] = sq;
    __syncthreads();
    #pragma unroll
    for (int st = 64; st > 0; st >>= 1) {
        if (t < st) smRed[t] += smRed[t + st];
        __syncthreads();
    }
    const float inv = rsqrtf(smRed[0] / (float)headDim + eps);
    for (int i = t; i < headDim; i += 128) {
        smK[i] = kp[i] * inv * kNorm[i];
    }
    __syncthreads();
    for (int i = t; i < half; i += 128) {
        const float ang = (float)pos * powf(ropeTheta, -(float)i / (float)half);
        float sn, cs;
        __sincosf(ang, &sn, &cs);
        const float u = smK[i];
        const float w = smK[i + half];
        kp[i] = cs * u - sn * w;
        kp[i + half] = sn * u + cs * w;
    }
}

// Multi-slot online-softmax non-causal GQA (strictly isolated per slot).
extern "C" __global__ __launch_bounds__(128) void dflash_noncausal_gqa_ctx_slots_f32(
    const float* __restrict__ q,
    const unsigned short* __restrict__ kCache,
    const unsigned short* __restrict__ vCache,
    const float* __restrict__ kBlk,
    const float* __restrict__ vBlk,
    const float* __restrict__ qNorm,
    const unsigned int* __restrict__ draftMeta,
    float* __restrict__ out,
    int nQ, int nKV, int headDim, float eps, float ropeTheta,
    int window, int blk, int totalBatch)
{
    const int head = blockIdx.x;
    const int qRow = blockIdx.y;
    if (head >= nQ || qRow >= totalBatch || totalBatch <= 0 || totalBatch > 16 || blk <= 0 || blk > 16 || headDim <= 0 || headDim > 256 || window <= 0) return;

    const int s = qRow / blk;
    const int localRow = qRow - s * blk;
    const int slotIdx = (int)draftMeta[2 * s];
    const int totalCtx = (int)draftMeta[2 * s + 1];

    const int group = nQ / nKV;
    const int kvHead = head / group;
    const int half = headDim >> 1;
    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int qPos = totalCtx + localRow;
    const float scale = rsqrtf((float)headDim);

    __shared__ float smQ[256];
    __shared__ float smRed[4];

    const float* qSrc = q + ((size_t)qRow * nQ + head) * headDim;
    float qSq = 0.0f;
    for (int i = t; i < headDim; i += 128) {
        const float val = qSrc[i];
        qSq = fmaf(val, val, qSq);
    }
    qSq = dfms_warp_sum(qSq);
    if (lane == 0) smRed[warp] = qSq;
    __syncthreads();
    if (t == 0) smRed[0] = rsqrtf((smRed[0] + smRed[1] + smRed[2] + smRed[3]) / (float)headDim + eps);
    __syncthreads();
    const float qInv = smRed[0];
    for (int i = t; i < headDim; i += 128) {
        smQ[i] = qSrc[i] * qInv * qNorm[i];
    }
    __syncthreads();
    for (int i = t; i < half; i += 128) {
        const float ang = (float)qPos * powf(ropeTheta, -(float)i / (float)half);
        float sn, cs;
        __sincosf(ang, &sn, &cs);
        const float u = smQ[i];
        const float w = smQ[i + half];
        smQ[i] = cs * u - sn * w;
        smQ[i + half] = sn * u + cs * w;
    }
    __syncthreads();

    float m = -3.402823466e+38f;
    float l = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;
    const bool has0 = (t < headDim);
    const bool has1 = (t + 128 < headDim);

    const int activeCtx = min(totalCtx, window);
    const int startPos = totalCtx - activeCtx;
    const size_t slotBase = (size_t)slotIdx * window;
    for (int p = startPos; p < totalCtx; p++) {
        if (qPos - p >= window) continue;
        const int ringSlot = p % window;
        const size_t kvOff = ((slotBase + ringSlot) * nKV + kvHead) * headDim;
        const unsigned short* kPtr = kCache + kvOff;
        const unsigned short* vPtr = vCache + kvOff;
        float dot = 0.0f;
        if (has0) dot = fmaf(smQ[t], dfms_f16_to_f32(kPtr[t]), dot);
        if (has1) dot = fmaf(smQ[t + 128], dfms_f16_to_f32(kPtr[t + 128]), dot);
        dot = dfms_warp_sum(dot);
        if (lane == 0) smRed[warp] = dot;
        __syncthreads();
        const float sc = (smRed[0] + smRed[1] + smRed[2] + smRed[3]) * scale;
        const float newM = fmaxf(m, sc);
        const float alpha = expf(m - newM);
        const float beta = expf(sc - newM);
        l = l * alpha + beta;
        if (has0) acc0 = fmaf(acc0, alpha, beta * dfms_f16_to_f32(vPtr[t]));
        if (has1) acc1 = fmaf(acc1, alpha, beta * dfms_f16_to_f32(vPtr[t + 128]));
        m = newM;
        __syncthreads();
    }

    const int blkStart = s * blk;
    for (int kb = 0; kb < blk; kb++) {
        const size_t kvOff = ((size_t)(blkStart + kb) * nKV + kvHead) * headDim;
        const float* kPtr = kBlk + kvOff;
        const float* vPtr = vBlk + kvOff;
        float dot = 0.0f;
        if (has0) dot = fmaf(smQ[t], kPtr[t], dot);
        if (has1) dot = fmaf(smQ[t + 128], kPtr[t + 128], dot);
        dot = dfms_warp_sum(dot);
        if (lane == 0) smRed[warp] = dot;
        __syncthreads();
        const float sc = (smRed[0] + smRed[1] + smRed[2] + smRed[3]) * scale;
        const float newM = fmaxf(m, sc);
        const float alpha = expf(m - newM);
        const float beta = expf(sc - newM);
        l = l * alpha + beta;
        if (has0) acc0 = fmaf(acc0, alpha, beta * vPtr[t]);
        if (has1) acc1 = fmaf(acc1, alpha, beta * vPtr[t + 128]);
        m = newM;
        __syncthreads();
    }

    const float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* dst = out + ((size_t)qRow * nQ + head) * headDim;
    if (has0) dst[t] = acc0 * invL;
    if (has1) dst[t + 128] = acc1 * invL;
}

// Multi-slot dynamic grouped causal convolution clamped strictly to [s*blk .. (s+1)*blk).
extern "C" __global__ void dflash_dynamic_conv_slots_f32(
    const float* __restrict__ x,
    const float* __restrict__ base,
    const float* __restrict__ delta,
    float* __restrict__ out,
    int hidden, int groupSize, int kernelSize, int side, int batch, int blkSize)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = hidden * batch;
    if (i >= n || blkSize <= 0) return;
    const int pos = i / hidden;
    const int ch = i - pos * hidden;
    const int localPos = pos % blkSize;
    const int nGroups = hidden / groupSize;
    const int deltaStride = 2 * kernelSize * nGroups;
    const int grp = ch / groupSize;
    float acc = 0.0f;
    for (int lag = 0; lag < kernelSize && lag <= localPos; lag++) {
        const int tap = side * kernelSize + lag;
        const float coeff = base[(size_t)tap * hidden + ch] + delta[(size_t)pos * deltaStride + tap * nGroups + grp];
        acc = fmaf(x[(size_t)(pos - lag) * hidden + ch], coeff, acc);
    }
    out[i] = acc;
}

// Prepares dBlockX [S*blk, hidden] from contiguous anchors [S, hidden] and shared mask [hidden].
extern "C" __global__ __launch_bounds__(256) void dflash_prepare_block_multi_f32(
    const float* __restrict__ anchors,
    const float* __restrict__ mask,
    float* __restrict__ blockX,
    int hidden, int numSlots, int blk)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = numSlots * blk * hidden;
    if (i >= total || blk <= 0) return;
    const int row = i / hidden;
    const int c = i - row * hidden;
    const int s = row / blk;
    const int localRow = row - s * blk;
    blockX[i] = (localRow == 0) ? anchors[(size_t)s * hidden + c] : mask[c];
}

// Compacts draft-only rows [S*count, hidden] (skipping row 0 anchor of each slot).
extern "C" __global__ __launch_bounds__(256) void dflash_gather_draft_rows_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int hidden, int numSlots, int count)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = numSlots * count * hidden;
    if (i >= total || count <= 0) return;
    const int outRow = i / hidden;
    const int c = i - outRow * hidden;
    const int s = outRow / count;
    const int d = outRow - s * count;
    const int inRow = s * (count + 1) + 1 + d;
    dst[i] = src[(size_t)inRow * hidden + c];
}
`

func compileDFlash2MultiSlotOps(d nvfp4Driver, smMajor, smMinor int) (*dfMultiSlotOps, error) {
	ptx, err := compileNVRTCSourceToPTX(dflash2MultiSlotSource, "dflash2_multislot.cu", smMajor, smMinor)
	if err != nil {
		return nil, err
	}
	o := &dfMultiSlotOps{}
	if err := cudaErr("cuModuleLoadData(dflash2_multislot)", d.load(&o.module, unsafe.Pointer(&ptx[0]))); err != nil {
		return nil, err
	}
	runtime.KeepAlive(ptx)
	for _, spec := range []struct {
		n string
		p *uintptr
	}{
		{"dflash_k_norm_rope_cache_f16_slots", &o.kCacheF16Slots},
		{"dflash_k_norm_rope_blk_slots_f32", &o.kNormRoPEBlkSlots},
		{"dflash_noncausal_gqa_ctx_slots_f32", &o.attentionCtxSlots},
		{"dflash_dynamic_conv_slots_f32", &o.convSlots},
		{"dflash_prepare_block_multi_f32", &o.prepareBlockMulti},
		{"dflash_gather_draft_rows_f32", &o.gatherDraftRows},
	} {
		name := append([]byte(spec.n), 0)
		if err := cudaErr("cuModuleGetFunction("+spec.n+")", d.fn(spec.p, o.module, &name[0])); err != nil {
			o.close(d)
			return nil, err
		}
		runtime.KeepAlive(name)
	}
	return o, nil
}

func (o *dfMultiSlotOps) close(d nvfp4Driver) {
	if o == nil {
		return
	}
	if o.module != 0 && d.unload != nil {
		_ = d.unload(o.module)
		o.module = 0
	}
}

func dfAlign256(n int) int { return (n + 255) &^ 255 }

func dfPackMatrix(cur int, m *draftLinear) (dfCUDAHostMatrix, int, error) {
	if m.rows <= 0 || m.cols <= 0 || len(m.data) == 0 {
		return dfCUDAHostMatrix{}, 0, fmt.Errorf("dflash2 cuda: missing raw matrix bytes (%s %dx%d) — attach GPU drafter before QuantizeINT8", m.kind, m.rows, m.cols)
	}
	hm := dfCUDAHostMatrix{kind: m.kind, rows: m.rows, cols: m.cols, scale2: m.scale2}
	switch m.kind {
	case "NVFP4":
		if len(m.scales) == 0 {
			return dfCUDAHostMatrix{}, 0, fmt.Errorf("dflash2 cuda: missing NVFP4 scales (%dx%d)", m.rows, m.cols)
		}
		hm.offC = cur
		hm.lenC = len(m.data)
		cur += dfAlign256(len(m.data))
		hm.offS = cur
		hm.lenS = len(m.scales)
		cur += dfAlign256(len(m.scales))
	case "BF16":
		hm.offC = cur
		hm.lenC = len(m.data)
		cur += dfAlign256(len(m.data))
	default:
		return dfCUDAHostMatrix{}, 0, fmt.Errorf("dflash2 cuda: unsupported matrix kind %q", m.kind)
	}
	return hm, cur, nil
}

func dfWriteMatrix(dst []byte, hm dfCUDAHostMatrix, m *draftLinear) {
	copy(dst[hm.offC:hm.offC+hm.lenC], m.data)
	if hm.kind == "NVFP4" {
		copy(dst[hm.offS:hm.offS+hm.lenS], m.scales)
	}
}

func (g *dflash2CUDAEngine) allocDev(dst *uint64, nBytes int) error {
	if nBytes <= 0 {
		return nil
	}
	if err := cudaErr("dflash2 alloc", g.d.alloc(dst, uintptr(nBytes))); err != nil {
		return err
	}
	g.gpuBytes += uint64(nBytes)
	return nil
}

func (g *dflash2CUDAEngine) uploadBytes(raw []byte) (uint64, error) {
	var p uint64
	if err := g.allocDev(&p, len(raw)); err != nil {
		return 0, err
	}
	if err := cudaErr("dflash2 htoD", g.d.htoD(p, unsafe.Pointer(&raw[0]), uintptr(len(raw)))); err != nil {
		_ = g.d.free(p)
		g.gpuBytes -= uint64(len(raw))
		return 0, err
	}
	return p, nil
}

func (g *dflash2CUDAEngine) uploadF32(x []float32) (uint64, error) {
	return g.uploadBytes(unsafe.Slice((*byte)(unsafe.Pointer(&x[0])), len(x)*4))
}

func (g *dflash2CUDAEngine) uploadNVFP4(m *draftLinear) (dfCUDAWeightNVFP4, error) {
	if m.kind != "NVFP4" || len(m.data) == 0 || len(m.scales) == 0 {
		return dfCUDAWeightNVFP4{}, fmt.Errorf("dflash2 cuda: expected raw NVFP4 matrix (%dx%d, kind=%s)", m.rows, m.cols, m.kind)
	}
	c, err := g.uploadBytes(m.data)
	if err != nil {
		return dfCUDAWeightNVFP4{}, err
	}
	s, err := g.uploadBytes(m.scales)
	if err != nil {
		_ = g.d.free(c)
		g.gpuBytes -= uint64(len(m.data))
		return dfCUDAWeightNVFP4{}, err
	}
	return dfCUDAWeightNVFP4{codes: c, scales: s, scale2: m.scale2, rows: m.rows, cols: m.cols}, nil
}

func (g *dflash2CUDAEngine) uploadBF16(m *draftLinear) (dfCUDAWeightBF16, error) {
	if m.kind != "BF16" || len(m.data) == 0 {
		return dfCUDAWeightBF16{}, fmt.Errorf("dflash2 cuda: expected raw BF16 matrix (%dx%d, kind=%s)", m.rows, m.cols, m.kind)
	}
	p, err := g.uploadBytes(m.data)
	if err != nil {
		return dfCUDAWeightBF16{}, err
	}
	return dfCUDAWeightBF16{ptr: p, rows: m.rows, cols: m.cols}, nil
}

func (g *dflash2CUDAEngine) allocPinnedSlab(n int) (unsafe.Pointer, []byte, error) {
	if g.d.hasPinned {
		var p unsafe.Pointer
		if g.d.hostAlloc(&p, uintptr(n), cuHostAllocPortable) == 0 && p != nil {
			g.pinnedBytes += uint64(n)
			return p, unsafe.Slice((*byte)(p), n), nil
		}
	}
	buf := make([]byte, n)
	return nil, buf, nil
}

func newDFlash2CUDAEngine(d nvfp4Driver, info CUDAHardwareInfo, drafter *RealDFlash2Drafter, lmDev devNVFP4, mode string, stream uintptr) (*dflash2CUDAEngine, error) {
	return newDFlash2CUDAEngineWithStage(d, info, drafter, lmDev, mode, stream, dflash2CUDAStageOpts{})
}

func newDFlash2CUDAEngineWithStage(d nvfp4Driver, info CUDAHardwareInfo, drafter *RealDFlash2Drafter, lmDev devNVFP4, mode string, stream uintptr, stageOpts dflash2CUDAStageOpts) (*dflash2CUDAEngine, error) {
	if drafter == nil || drafter.synthetic != nil {
		return nil, fmt.Errorf("dflash2 cuda: real DFlash-2 drafter required")
	}
	c := drafter.Config
	if len(drafter.layers) != c.NumHiddenLayers || len(drafter.layers) == 0 {
		return nil, fmt.Errorf("dflash2 cuda: incomplete drafter layers (%d/%d)", len(drafter.layers), c.NumHiddenLayers)
	}
	if drafter.fc.rows != c.HiddenSize || len(drafter.fc.data) == 0 {
		return nil, fmt.Errorf("dflash2 cuda: raw fc weights missing (attach GPU drafter before QuantizeINT8)")
	}
	if lmDev.codes == 0 || lmDev.scales == 0 || lmDev.rows <= 0 || lmDev.cols != c.HiddenSize {
		return nil, fmt.Errorf("dflash2 cuda: invalid target lm_head device matrix (%dx%d)", lmDev.rows, lmDev.cols)
	}
	if mode == "" || mode == "auto" {
		if stageOpts.preferStaged {
			mode = "staged"
		} else {
			var freeB, totalB uintptr
			if d.memInfo != nil && d.memInfo(&freeB, &totalB) == 0 && freeB >= (2200<<20) {
				mode = "gpu"
			} else if info.FreeVRAMBytes >= (2200 << 20) {
				mode = "gpu"
			} else {
				mode = "staged"
			}
		}
	}
	if mode != "gpu" && mode != "staged" {
		return nil, fmt.Errorf("dflash2 cuda: invalid mode %q (want auto, gpu, or staged)", mode)
	}

	ops, err := compileDFlash2CUDAOps(d, info)
	if err != nil {
		return nil, err
	}

	convK := c.DFlashConfig.ConvKernelSize
	convG := c.DFlashConfig.ConvGroupSize
	if convK <= 0 || convG <= 0 || c.HiddenSize%convG != 0 {
		ops.close(d)
		return nil, fmt.Errorf("dflash2 cuda: invalid conv geometry (K=%d G=%d H=%d)", convK, convG, c.HiddenSize)
	}
	maxBlock := max(2, c.DFlashConfig.BlockSize)
	if maxBlock > 16 {
		maxBlock = 16
	}
	lmBlocks := min(280, max(1, (lmDev.rows+3)/4))
	ctxWindow := c.EffectiveSlidingWindow()
	if ctxWindow < 1 {
		ctxWindow = 1
	}
	const maxIngest = 16

	g := &dflash2CUDAEngine{
		ops:        ops,
		d:          d,
		stream:     stream,
		mode:       mode,
		forceFP32:  os.Getenv("EOS_DFLASH_FP32") == "1",
		cfg:        c,
		targetIDs:  append([]int(nil), drafter.targetIDs...),
		theta:      float32(drafter.theta),
		eps:        float32(c.RMSNormEps),
		hidden:     c.HiddenSize,
		inter:      c.IntermediateSize,
		nQ:         c.NumAttentionHeads,
		nKV:        c.NumKeyValueHeads,
		headDim:    c.HeadDim,
		qDim:       c.NumAttentionHeads * c.HeadDim,
		kvDim:      c.NumKeyValueHeads * c.HeadDim,
		vocab:      lmDev.rows,
		convK:      convK,
		convG:      convG,
		convOutDim: 2 * convK * (c.HiddenSize / convG),
		rank:       c.DFlashConfig.SelectorRank,
		topK:       min(16, max(1, c.DFlashConfig.SelectorTopK)),
		maxBlock:   maxBlock,
		lmBlocks:   lmBlocks,
		ctxWindow:  ctxWindow,
		maxIngest:  maxIngest,
		lmDev:      lmDev,
		predBook:   drafter.predBook,
		succBook:   drafter.succBook,
		layers:     make([]dfCUDALayer, len(drafter.layers)),
	}
	if g.theta <= 0 {
		g.theta = 500000
	}
	if g.eps <= 0 {
		g.eps = 1e-5
	}

	// Small shared norms + candidate selector hidden projection always stay on GPU (<4 MB).
	var werr error
	if drafter.hiddenNorm != nil {
		if g.hiddenNorm, werr = g.uploadF32(drafter.hiddenNorm); werr != nil {
			g.Close()
			return nil, werr
		}
	}
	if drafter.normW != nil {
		if g.normW, werr = g.uploadF32(drafter.normW); werr != nil {
			g.Close()
			return nil, werr
		}
	}
	if g.rank > 0 {
		if g.hiddenProj, werr = g.uploadBF16(&drafter.hiddenProj); werr != nil {
			g.Close()
			return nil, werr
		}
	}

	if mode == "gpu" {
		if g.fc, werr = g.uploadNVFP4(&drafter.fc); werr != nil {
			g.Close()
			return nil, werr
		}
		for i := range drafter.layers {
			src := &drafter.layers[i]
			dst := &g.layers[i]
			if dst.inputNorm, werr = g.uploadF32(src.inputNorm); werr != nil {
				g.Close()
				return nil, werr
			}
			if dst.postNorm, werr = g.uploadF32(src.postNorm); werr != nil {
				g.Close()
				return nil, werr
			}
			if dst.qNorm, werr = g.uploadF32(src.qNorm); werr != nil {
				g.Close()
				return nil, werr
			}
			if dst.kNorm, werr = g.uploadF32(src.kNorm); werr != nil {
				g.Close()
				return nil, werr
			}
			if src.attentionConv.base != nil {
				if dst.attnConvBase, werr = g.uploadF32(src.attentionConv.base); werr != nil {
					g.Close()
					return nil, werr
				}
				if dst.attnConvProj, werr = g.uploadBF16(&src.attentionConv.proj); werr != nil {
					g.Close()
					return nil, werr
				}
			}
			if src.mlpConv.base != nil {
				if dst.mlpConvBase, werr = g.uploadF32(src.mlpConv.base); werr != nil {
					g.Close()
					return nil, werr
				}
				if dst.mlpConvProj, werr = g.uploadBF16(&src.mlpConv.proj); werr != nil {
					g.Close()
					return nil, werr
				}
			}
			if dst.q, werr = g.uploadNVFP4(&src.q); werr != nil {
				g.Close()
				return nil, werr
			}
			if dst.k, werr = g.uploadNVFP4(&src.k); werr != nil {
				g.Close()
				return nil, werr
			}
			if dst.v, werr = g.uploadNVFP4(&src.v); werr != nil {
				g.Close()
				return nil, werr
			}
			if dst.o, werr = g.uploadNVFP4(&src.o); werr != nil {
				g.Close()
				return nil, werr
			}
			if dst.gate, werr = g.uploadNVFP4(&src.gate); werr != nil {
				g.Close()
				return nil, werr
			}
			if dst.up, werr = g.uploadNVFP4(&src.up); werr != nil {
				g.Close()
				return nil, werr
			}
			if dst.down, werr = g.uploadNVFP4(&src.down); werr != nil {
				g.Close()
				return nil, werr
			}
		}
	} else {
		// Staged mode: pack fc + each layer into portable pinned host slabs and
		// stream them through ONE reusable device staging buffer (~315 MiB).
		maxSlab := 0
		fcHm, fcSize, ferr := dfPackMatrix(0, &drafter.fc)
		if ferr != nil {
			g.Close()
			return nil, ferr
		}
		pin, slab, perr := g.allocPinnedSlab(fcSize)
		if perr != nil {
			g.Close()
			return nil, perr
		}
		dfWriteMatrix(slab, fcHm, &drafter.fc)
		g.fcStaged = dfCUDAHostLayer{pinned: pin, bytes: fcSize, q: fcHm}
		if pin == nil {
			g.fcStaged.heap = slab
		}
		maxSlab = max(maxSlab, fcSize)

		for i := range drafter.layers {
			src := &drafter.layers[i]
			dst := &g.layers[i]
			if dst.inputNorm, werr = g.uploadF32(src.inputNorm); werr != nil {
				g.Close()
				return nil, werr
			}
			if dst.postNorm, werr = g.uploadF32(src.postNorm); werr != nil {
				g.Close()
				return nil, werr
			}
			if dst.qNorm, werr = g.uploadF32(src.qNorm); werr != nil {
				g.Close()
				return nil, werr
			}
			if dst.kNorm, werr = g.uploadF32(src.kNorm); werr != nil {
				g.Close()
				return nil, werr
			}
			if src.attentionConv.base != nil {
				if dst.attnConvBase, werr = g.uploadF32(src.attentionConv.base); werr != nil {
					g.Close()
					return nil, werr
				}
			}
			if src.mlpConv.base != nil {
				if dst.mlpConvBase, werr = g.uploadF32(src.mlpConv.base); werr != nil {
					g.Close()
					return nil, werr
				}
			}
			packSubSlab := func(st *dfCUDAHostLayer, entries []struct {
				dst *dfCUDAHostMatrix
				src *draftLinear
				req bool
			}) error {
				cur := 0
				for _, pair := range entries {
					if !pair.req {
						continue
					}
					hm, next, merr := dfPackMatrix(cur, pair.src)
					if merr != nil {
						return merr
					}
					*pair.dst = hm
					cur = next
				}
				lp, lbuf, lerr := g.allocPinnedSlab(cur)
				if lerr != nil {
					return lerr
				}
				for _, pair := range entries {
					if pair.req && pair.dst.rows > 0 {
						dfWriteMatrix(lbuf, *pair.dst, pair.src)
					}
				}
				st.bytes = cur
				st.pinned = lp
				if lp == nil {
					st.heap = lbuf
				}
				return nil
			}
			var stA, stM dfCUDAHostLayer
			if werr = packSubSlab(&stA, []struct {
				dst *dfCUDAHostMatrix
				src *draftLinear
				req bool
			}{
				{&stA.q, &src.q, true},
				{&stA.k, &src.k, true},
				{&stA.v, &src.v, true},
				{&stA.o, &src.o, true},
				{&stA.attnConvProj, &src.attentionConv.proj, src.attentionConv.base != nil},
			}); werr != nil {
				g.Close()
				return nil, werr
			}
			if werr = packSubSlab(&stM, []struct {
				dst *dfCUDAHostMatrix
				src *draftLinear
				req bool
			}{
				{&stM.gate, &src.gate, true},
				{&stM.up, &src.up, true},
				{&stM.down, &src.down, true},
				{&stM.mlpConvProj, &src.mlpConv.proj, src.mlpConv.base != nil},
			}); werr != nil {
				g.Close()
				return nil, werr
			}
			dst.stagedAttn = stA
			dst.stagedMLP = stM
			maxSlab = max(maxSlab, max(stA.bytes, stM.bytes))
		}
		allPinned := g.fcStaged.pinned != nil
		for i := range g.layers {
			if g.layers[i].stagedAttn.pinned == nil || g.layers[i].stagedMLP.pinned == nil {
				allPinned = false
				break
			}
		}
		if stageOpts.extBases[0] != 0 && stageOpts.extCap >= maxSlab {
			g.stageBases = stageOpts.extBases
			g.ownsStage = [2]bool{false, false}
			g.stageCap = stageOpts.extCap
		} else {
			g.stageCap = maxSlab
			if werr = g.allocDev(&g.stageBases[0], maxSlab); werr != nil {
				g.Close()
				return nil, werr
			}
			g.ownsStage[0] = true
			if allPinned && d.hasEvents && d.hasGraphs && d.hasPinned && os.Getenv("EOS_ASYNC_DFLASH_STAGE") != "0" {
				var freeB, totalB uintptr
				if d.memInfo != nil && d.memInfo(&freeB, &totalB) == 0 && uint64(freeB) >= uint64(maxSlab)+(256<<20) {
					if aerr := g.allocDev(&g.stageBases[1], maxSlab); aerr == nil {
						g.ownsStage[1] = true
					}
				}
			}
		}
		if allPinned && g.stageBases[1] != 0 && d.hasEvents && d.hasGraphs && d.hasPinned && os.Getenv("EOS_ASYNC_DFLASH_STAGE") != "0" {
			if err := g.initAsyncStage(); err != nil {
				g.destroyAsyncStage()
			}
		}
	}

	// Allocate per-layer FP16 sliding-window context KV caches + activation scratch.
	h, inter, qd, kvd, B := g.hidden, g.inter, g.qDim, g.kvDim, g.maxBlock
	cacheBytes := g.ctxWindow * kvd * 2
	for li := range g.layers {
		if werr = g.allocDev(&g.layers[li].kCache, cacheBytes); werr != nil {
			g.Close()
			return nil, werr
		}
		if werr = g.allocDev(&g.layers[li].vCache, cacheBytes); werr != nil {
			g.Close()
			return nil, werr
		}
	}
	for _, spec := range []struct {
		dst *uint64
		n   int
	}{
		{&g.dConcat, g.maxIngest * len(g.targetIDs) * h * 4},
		{&g.dContext, g.maxIngest * h * 4},
		{&g.dKNew, g.maxIngest * kvd * 4},
		{&g.dVNew, g.maxIngest * kvd * 4},
		{&g.dBlockX, B * h * 4},
		{&g.dNormY, B * h * 4},
		{&g.dDelta, B * g.convOutDim * 4},
		{&g.dConvOut, B * h * 4},
		{&g.dKVIn, (B + 1) * h * 4},
		{&g.dQ, B * qd * 4},
		{&g.dK, (B + 1) * kvd * 4},
		{&g.dV, (B + 1) * kvd * 4},
		{&g.dAttn, B * qd * 4},
		{&g.dO, B * h * 4},
		{&g.dGate, B * inter * 4},
		{&g.dUp, B * inter * 4},
		{&g.dDown, B * h * 4},
		{&g.dZ, max(1, g.rank) * B * 4},
		{&g.dTopS1Vals, B * g.lmBlocks * g.topK * 4},
		{&g.dTopS1IDs, B * g.lmBlocks * g.topK * 4},
		{&g.dTopVals, B * g.topK * 4},
		{&g.dTopIDs, B * g.topK * 4},
	} {
		if werr = g.allocDev(spec.dst, spec.n); werr != nil {
			g.Close()
			return nil, werr
		}
	}

	g.concatHost = make([]float32, g.maxIngest*len(g.targetIDs)*h)
	g.blockHost = make([]float32, B*h)
	g.zHost = make([]float32, max(1, g.rank)*B)
	g.topVHost = make([]float32, B*g.topK)
	g.topIHost = make([]int32, B*g.topK)
	g.smMajor = info.SMMajor
	g.smMinor = info.SMMinor
	g.maxSlots = 1
	g.actBatchCap = B
	if g.mode == "gpu" && g.d.hasGraphs && os.Getenv("EOS_DFLASH2_NO_GRAPH") != "1" {
		if gops, gerr := compileDFlash2GraphOps(g.d, info); gerr == nil {
			var statePtr uint64
			if aerr := g.allocDev(&statePtr, 256); aerr == nil {
				gs := g.stream
				ownsGS := false
				if gs == 0 {
					if err := cudaErr("dflash2 graph stream", g.d.streamCreate(&gs, cuStreamNonBlocking)); err != nil {
						gs = 0
					} else {
						ownsGS = true
					}
				}
				if gs != 0 {
					g.graphOps = gops
					g.dDraftState = statePtr
					g.graphStream = gs
					g.ownsGraphStream = ownsGS
					g.graphs = make(map[dfGraphKey]uintptr)
					g.graphEnabled = true
				} else {
					_ = g.d.free(statePtr)
					g.gpuBytes -= 256
					gops.close(g.d)
				}
			} else {
				gops.close(g.d)
			}
		}
	}
	return g, nil
}

func (g *dflash2CUDAEngine) initAsyncStage() error {
	if err := cudaErr("dflash2 copy stream", g.d.streamCreate(&g.copyStream, cuStreamNonBlocking)); err != nil {
		return err
	}
	if err := cudaErr("dflash2 compute stream", g.d.streamCreate(&g.computeStream, cuStreamNonBlocking)); err != nil {
		return err
	}
	for i := 0; i < 2; i++ {
		if err := cudaErr("dflash2 copy event", g.d.eventCreate(&g.copyDone[i], cuEventDisableTiming)); err != nil {
			return err
		}
		if err := cudaErr("dflash2 compute event", g.d.eventCreate(&g.computeDone[i], cuEventDisableTiming)); err != nil {
			return err
		}
	}
	g.asyncStage = true
	return nil
}

func (g *dflash2CUDAEngine) destroyAsyncStage() {
	if g.copyStream != 0 {
		_ = g.d.streamSync(g.copyStream)
	}
	if g.computeStream != 0 {
		_ = g.d.streamSync(g.computeStream)
	}
	for i := range g.copyDone {
		if g.copyDone[i] != 0 {
			_ = g.d.eventDestroy(g.copyDone[i])
			g.copyDone[i] = 0
		}
	}
	for i := range g.computeDone {
		if g.computeDone[i] != 0 {
			_ = g.d.eventDestroy(g.computeDone[i])
			g.computeDone[i] = 0
		}
	}
	if g.copyStream != 0 {
		_ = g.d.streamDestroy(g.copyStream)
		g.copyStream = 0
	}
	if g.computeStream != 0 {
		_ = g.d.streamDestroy(g.computeStream)
		g.computeStream = 0
	}
	g.asyncStage = false
}

func (g *dflash2CUDAEngine) activeStream() uintptr {
	if g.asyncStage {
		return g.computeStream
	}
	if g.graphEnabled && g.graphStream != 0 {
		return g.graphStream
	}
	return g.stream
}

func (g *dflash2CUDAEngine) stageHostSlabTo(base uint64, st *dfCUDAHostLayer, stream uintptr) error {
	var src unsafe.Pointer
	if st.pinned != nil {
		src = st.pinned
	} else {
		src = unsafe.Pointer(&st.heap[0])
	}
	if stream != 0 && g.d.hasGraphs && st.pinned != nil {
		return cudaErr("dflash2 stage async", g.d.htoDAsync(base, src, uintptr(st.bytes), stream))
	}
	return cudaErr("dflash2 stage", g.d.htoD(base, src, uintptr(st.bytes)))
}

func (g *dflash2CUDAEngine) stageHostSlab(st *dfCUDAHostLayer) error {
	return g.stageHostSlabTo(g.stageBases[0], st, g.activeStream())
}

func (g *dflash2CUDAEngine) bindStagedNVFP4Base(base uint64, hm dfCUDAHostMatrix) dfCUDAWeightNVFP4 {
	return dfCUDAWeightNVFP4{
		codes:  base + uint64(hm.offC),
		scales: base + uint64(hm.offS),
		scale2: hm.scale2,
		rows:   hm.rows,
		cols:   hm.cols,
	}
}

func (g *dflash2CUDAEngine) bindStagedBF16Base(base uint64, hm dfCUDAHostMatrix) dfCUDAWeightBF16 {
	return dfCUDAWeightBF16{
		ptr:  base + uint64(hm.offC),
		rows: hm.rows,
		cols: hm.cols,
	}
}

func (g *dflash2CUDAEngine) bindStagedNVFP4(hm dfCUDAHostMatrix) dfCUDAWeightNVFP4 {
	return g.bindStagedNVFP4Base(g.stageBases[0], hm)
}

func (g *dflash2CUDAEngine) bindStagedBF16(hm dfCUDAHostMatrix) dfCUDAWeightBF16 {
	return g.bindStagedBF16Base(g.stageBases[0], hm)
}

func (g *dflash2CUDAEngine) launch(k uintptr, gx, gy, gz, threads uint32, params ...unsafe.Pointer) error {
	err := cudaErr("dflash2 launch", g.d.launch(k, gx, gy, gz, threads, 1, 1, 0, g.activeStream(), &params[0], 0))
	runtime.KeepAlive(params)
	return err
}

func (g *dflash2CUDAEngine) htoDF32(dst uint64, src []float32) error {
	n := uintptr(len(src) * 4)
	st := g.activeStream()
	if st != 0 && g.d.hasGraphs {
		return cudaErr("dflash2 htoDAsync", g.d.htoDAsync(dst, unsafe.Pointer(&src[0]), n, st))
	}
	return cudaErr("dflash2 htoD", g.d.htoD(dst, unsafe.Pointer(&src[0]), n))
}

func (g *dflash2CUDAEngine) launchNVFP4(w dfCUDAWeightNVFP4, x, out uint64, rows, cols, batch int) error {
	r32, c32, b32 := int32(rows), int32(cols), int32(batch)
	s2 := w.scale2
	if !g.forceFP32 && g.ops.smMajor >= 8 && g.ops.nvfp4A16 != 0 && batch >= 2 && cols%16 == 0 {
		err := g.launch(g.ops.nvfp4A16, uint32((rows+63)/64), uint32((batch+15)/16), 1, 128,
			unsafe.Pointer(&w.codes), unsafe.Pointer(&w.scales), unsafe.Pointer(&s2),
			unsafe.Pointer(&x), unsafe.Pointer(&out),
			unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&b32))
		runtime.KeepAlive(r32)
		runtime.KeepAlive(c32)
		runtime.KeepAlive(b32)
		runtime.KeepAlive(s2)
		return err
	}
	err := g.launch(g.ops.nvfp4, uint32((rows+3)/4), 1, 1, 128,
		unsafe.Pointer(&w.codes), unsafe.Pointer(&w.scales), unsafe.Pointer(&s2),
		unsafe.Pointer(&x), unsafe.Pointer(&out),
		unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&b32))
	runtime.KeepAlive(r32)
	runtime.KeepAlive(c32)
	runtime.KeepAlive(b32)
	runtime.KeepAlive(s2)
	return err
}

func (g *dflash2CUDAEngine) SyncPrestage() error {
	if g == nil || !g.fcPrestaged {
		return nil
	}
	g.fcPrestaged = false
	if g.copyStream != 0 {
		return cudaErr("dflash2 sync prestage", g.d.streamSync(g.copyStream))
	}
	return nil
}

func (g *dflash2CUDAEngine) ResetContext() {
	if g == nil {
		return
	}
	_ = g.SyncPrestage()
	g.ctxLen = 0
	if len(g.slotCtxLen) > 0 {
		g.slotCtxLen[0] = 0
	}
}

func (g *dflash2CUDAEngine) TruncateContext(n int) {
	if g == nil {
		return
	}
	_ = g.SyncPrestage()
	if n < 0 {
		n = 0
	}
	if n < g.ctxLen {
		g.ctxLen = n
	}
	if len(g.slotCtxLen) > 0 {
		g.slotCtxLen[0] = g.ctxLen
	}
}

func (g *dflash2CUDAEngine) ContextLen() int {
	if g == nil {
		return 0
	}
	return g.ctxLen
}

func (g *dflash2CUDAEngine) ContextWindow() int {
	if g == nil {
		return 0
	}
	return g.ctxWindow
}

// PrestageFCAsync starts copying fcStaged into stage slot 0 on copyStream
// so the DMA overlaps behind the target model's lm_head projection.
func (g *dflash2CUDAEngine) PrestageFCAsync() error {
	if g == nil || g.mode != "staged" || !g.asyncStage || g.fcPrestaged || g.fcStaged.pinned == nil {
		return nil
	}
	if err := g.enqueueStage(0, &g.fcStaged); err != nil {
		return err
	}
	g.fcPrestaged = true
	return nil
}

func (g *dflash2CUDAEngine) assembleDeviceTapsToConcat(dTaps uint64, tapCapRows, startRow, nNew int) error {
	if nNew <= 0 {
		return nil
	}
	if dTaps == 0 || tapCapRows <= 0 || startRow < 0 || startRow+nNew > tapCapRows {
		return fmt.Errorf("dflash2 cuda: invalid device tap slice [%d:%d] (cap=%d dTaps=%#x)", startRow, startRow+nNew, tapCapRows, dTaps)
	}
	nTaps := len(g.targetIDs)
	rowBytes := uintptr(g.hidden * 4)
	concatColsBytes := uint64(nTaps) * uint64(rowBytes)
	stream := g.activeStream()
	if stream != 0 && g.d.dtoDAsync != nil {
		for r := 0; r < nNew; r++ {
			dstRow := g.dConcat + uint64(r)*concatColsBytes
			for ti := 0; ti < nTaps; ti++ {
				src := dTaps + uint64((ti*tapCapRows+startRow+r)*g.hidden*4)
				dst := dstRow + uint64(ti)*uint64(rowBytes)
				if err := cudaErr("dflash2 gather tap async", g.d.dtoDAsync(dst, src, rowBytes, stream)); err != nil {
					return err
				}
			}
		}
		return nil
	}
	if g.d.dtoD == nil {
		return fmt.Errorf("dflash2 cuda: cuMemcpyDtoD_v2 unavailable")
	}
	if err := g.syncActiveStream("dflash2 gather tap pre-sync"); err != nil {
		return err
	}
	for r := 0; r < nNew; r++ {
		dstRow := g.dConcat + uint64(r)*concatColsBytes
		for ti := 0; ti < nTaps; ti++ {
			src := dTaps + uint64((ti*tapCapRows+startRow+r)*g.hidden*4)
			dst := dstRow + uint64(ti)*uint64(rowBytes)
			if err := cudaErr("dflash2 gather tap", g.d.dtoD(dst, src, rowBytes)); err != nil {
				return err
			}
		}
	}
	return nil
}

func (g *dflash2CUDAEngine) projectConcatToContext(nNew int, stageBase uint64, preStaged bool) (int, error) {
	concatCols := len(g.targetIDs) * g.hidden
	fcW := g.fc
	if g.mode == "staged" {
		if !preStaged {
			if err := g.stageHostSlabTo(stageBase, &g.fcStaged, g.activeStream()); err != nil {
				return 0, err
			}
		}
		fcW = g.bindStagedNVFP4Base(stageBase, g.fcStaged.q)
	}
	if err := g.launchNVFP4(fcW, g.dConcat, g.dContext, g.hidden, concatCols, nNew); err != nil {
		return 0, err
	}
	if g.hiddenNorm != 0 {
		h32, n32, eps := int32(g.hidden), int32(nNew), g.eps
		if err := g.launch(g.ops.rmsnorm, uint32(nNew), 1, 1, 256,
			unsafe.Pointer(&g.dContext), unsafe.Pointer(&g.hiddenNorm), unsafe.Pointer(&g.dContext),
			unsafe.Pointer(&h32), unsafe.Pointer(&eps), unsafe.Pointer(&n32)); err != nil {
			return 0, err
		}
		runtime.KeepAlive(h32)
		runtime.KeepAlive(n32)
		runtime.KeepAlive(eps)
	}
	return nNew, nil
}

func (g *dflash2CUDAEngine) projectContextDeviceWithBase(dTaps uint64, tapCapRows, startRow, nNew int, stageBase uint64, preStaged bool) (int, error) {
	if nNew == 0 {
		return 0, nil
	}
	if nNew > g.maxIngest {
		return 0, fmt.Errorf("dflash2 cuda: device context chunk %d exceeds maxIngest %d", nNew, g.maxIngest)
	}
	if err := g.assembleDeviceTapsToConcat(dTaps, tapCapRows, startRow, nNew); err != nil {
		return 0, err
	}
	return g.projectConcatToContext(nNew, stageBase, preStaged)
}

func (g *dflash2CUDAEngine) projectContextRowsWithBase(tapsByRow [][][]float32, stageBase uint64, preStaged bool) (int, error) {
	nNew := len(tapsByRow)
	if nNew == 0 {
		return 0, nil
	}
	if nNew > g.maxIngest {
		return 0, fmt.Errorf("dflash2 cuda: context chunk %d exceeds maxIngest %d", nNew, g.maxIngest)
	}
	nTaps := len(g.targetIDs)
	concatCols := nTaps * g.hidden
	for r, taps := range tapsByRow {
		if len(taps) != nTaps {
			return 0, fmt.Errorf("dflash2 cuda: row %d has %d taps, want %d", r, len(taps), nTaps)
		}
		rowOff := r * concatCols
		for ti, tap := range taps {
			if len(tap) != g.hidden {
				return 0, fmt.Errorf("dflash2 cuda: row %d tap %d length %d != %d", r, ti, len(tap), g.hidden)
			}
			copy(g.concatHost[rowOff+ti*g.hidden:rowOff+(ti+1)*g.hidden], tap)
		}
	}
	if err := g.htoDF32(g.dConcat, g.concatHost[:nNew*concatCols]); err != nil {
		return 0, err
	}
	return g.projectConcatToContext(nNew, stageBase, preStaged)
}

func (g *dflash2CUDAEngine) projectContextRows(tapsByRow [][][]float32) (int, error) {
	return g.projectContextRowsWithBase(tapsByRow, g.stageBases[0], false)
}

func (g *dflash2CUDAEngine) enqueueStage(slot int, st *dfCUDAHostLayer) error {
	if err := g.stageHostSlabTo(g.stageBases[slot], st, g.copyStream); err != nil {
		return err
	}
	return cudaErr("dflash2 copy event", g.d.eventRecord(g.copyDone[slot], g.copyStream))
}

func (g *dflash2CUDAEngine) syncActiveStream(label string) error {
	if st := g.activeStream(); st != 0 {
		return cudaErr(label, g.d.streamSync(st))
	}
	return nil
}

// IngestContext appends committed target tap rows ([row][tapIdx][H]) into the
// persistent per-layer FP16 sliding-window context KV ring. In staged mode with
// more than maxIngest rows, it runs layer-outer so fc and each of the 5 layers
// are staged over PCIe exactly ONCE for the whole prompt.
func (g *dflash2CUDAEngine) IngestContext(tapsByRow [][][]float32) error {
	if g == nil || g.ops == nil {
		return fmt.Errorf("dflash2 cuda: engine closed")
	}
	g.fcPrestaged = false
	if len(tapsByRow) == 0 {
		return nil
	}
	if len(tapsByRow) > g.ctxWindow {
		g.ctxLen += len(tapsByRow) - g.ctxWindow
		tapsByRow = tapsByRow[len(tapsByRow)-g.ctxWindow:]
	}
	nkv32, hd32, win32 := int32(g.nKV), int32(g.headDim), int32(g.ctxWindow)
	eps, theta := g.eps, g.theta

	if g.mode == "staged" && len(tapsByRow) > g.maxIngest {
		baseCtxLen := g.ctxLen
		totalRows := len(tapsByRow)
		allCtx := make([]float32, totalRows*g.hidden)
		var slotUsed [2]bool

		if g.asyncStage {
			if err := g.enqueueStage(0, &g.fcStaged); err != nil {
				return err
			}
			if len(g.layers) > 0 {
				if err := g.enqueueStage(1, &g.layers[0].stagedAttn); err != nil {
					return err
				}
			}
			if err := cudaErr("dflash2 wait fc", g.d.streamWaitEvent(g.computeStream, g.copyDone[0], 0)); err != nil {
				return err
			}
		} else {
			if err := g.stageHostSlabTo(g.stageBases[0], &g.fcStaged, g.activeStream()); err != nil {
				return err
			}
		}

		for off := 0; off < totalRows; off += g.maxIngest {
			end := min(off+g.maxIngest, totalRows)
			nNew, err := g.projectContextRowsWithBase(tapsByRow[off:end], g.stageBases[0], true)
			if err != nil {
				return err
			}
			if err := g.syncActiveStream("dflash2 ingest fc sync"); err != nil {
				return err
			}
			dst := allCtx[off*g.hidden : (off+nNew)*g.hidden]
			if err := cudaErr("dflash2 ingest read ctx", g.d.dtoH(unsafe.Pointer(&dst[0]), g.dContext, uintptr(len(dst)*4))); err != nil {
				return err
			}
		}
		if g.asyncStage {
			if err := cudaErr("dflash2 compute done fc", g.d.eventRecord(g.computeDone[0], g.computeStream)); err != nil {
				return err
			}
			slotUsed[0] = true
		}

		for li := range g.layers {
			l := &g.layers[li]
			slot := 0
			if g.asyncStage {
				slot = (1 + li) & 1
				other := slot ^ 1
				if err := cudaErr("dflash2 wait layer", g.d.streamWaitEvent(g.computeStream, g.copyDone[slot], 0)); err != nil {
					return err
				}
				if li+1 < len(g.layers) {
					if slotUsed[other] {
						if err := cudaErr("dflash2 wait copy reuse", g.d.streamWaitEvent(g.copyStream, g.computeDone[other], 0)); err != nil {
							return err
						}
					}
					if err := g.enqueueStage(other, &g.layers[li+1].stagedAttn); err != nil {
						return err
					}
				}
			} else {
				if err := g.stageHostSlabTo(g.stageBases[0], &l.stagedAttn, g.activeStream()); err != nil {
					return err
				}
			}
			base := g.stageBases[slot]
			kW := g.bindStagedNVFP4Base(base, l.stagedAttn.k)
			vW := g.bindStagedNVFP4Base(base, l.stagedAttn.v)
			for off := 0; off < totalRows; off += g.maxIngest {
				end := min(off+g.maxIngest, totalRows)
				nNew := end - off
				src := allCtx[off*g.hidden : end*g.hidden]
				if err := g.htoDF32(g.dContext, src); err != nil {
					return err
				}
				if err := g.launchNVFP4(kW, g.dContext, g.dKNew, g.kvDim, g.hidden, nNew); err != nil {
					return err
				}
				if err := g.launchNVFP4(vW, g.dContext, g.dVNew, g.kvDim, g.hidden, nNew); err != nil {
					return err
				}
				ctxStart32, nNew32 := int32(baseCtxLen+off), int32(nNew)
				if err := g.launch(g.ops.kCacheF16, uint32(g.nKV), uint32(nNew), 1, 128,
					unsafe.Pointer(&g.dKNew), unsafe.Pointer(&g.dVNew), unsafe.Pointer(&l.kNorm),
					unsafe.Pointer(&l.kCache), unsafe.Pointer(&l.vCache),
					unsafe.Pointer(&nkv32), unsafe.Pointer(&hd32), unsafe.Pointer(&eps), unsafe.Pointer(&theta),
					unsafe.Pointer(&ctxStart32), unsafe.Pointer(&nNew32), unsafe.Pointer(&win32)); err != nil {
					return err
				}
			}
			if g.asyncStage {
				if err := cudaErr("dflash2 compute done layer", g.d.eventRecord(g.computeDone[slot], g.computeStream)); err != nil {
					return err
				}
				slotUsed[slot] = true
			}
		}
		g.ctxLen = baseCtxLen + totalRows
		if err := g.syncActiveStream("dflash2 ingest sync"); err != nil {
			return err
		}
		runtime.KeepAlive(nkv32)
		runtime.KeepAlive(hd32)
		runtime.KeepAlive(win32)
		runtime.KeepAlive(eps)
		runtime.KeepAlive(theta)
		return nil
	}

	for off := 0; off < len(tapsByRow); off += g.maxIngest {
		end := min(off+g.maxIngest, len(tapsByRow))
		var slotUsed [2]bool
		if g.mode == "staged" && g.asyncStage {
			if err := g.enqueueStage(0, &g.fcStaged); err != nil {
				return err
			}
			if len(g.layers) > 0 {
				if err := g.enqueueStage(1, &g.layers[0].stagedAttn); err != nil {
					return err
				}
			}
			if err := cudaErr("dflash2 wait fc", g.d.streamWaitEvent(g.computeStream, g.copyDone[0], 0)); err != nil {
				return err
			}
		}
		nNew, err := g.projectContextRowsWithBase(tapsByRow[off:end], g.stageBases[0], g.mode == "staged" && g.asyncStage)
		if err != nil {
			return err
		}
		if g.mode == "staged" && g.asyncStage {
			if err := cudaErr("dflash2 compute done fc", g.d.eventRecord(g.computeDone[0], g.computeStream)); err != nil {
				return err
			}
			slotUsed[0] = true
		}
		ctxStart32, nNew32 := int32(g.ctxLen), int32(nNew)
		for li := range g.layers {
			l := &g.layers[li]
			kW, vW := l.k, l.v
			slot := 0
			if g.mode == "staged" {
				if g.asyncStage {
					slot = (1 + li) & 1
					other := slot ^ 1
					if err := cudaErr("dflash2 wait layer", g.d.streamWaitEvent(g.computeStream, g.copyDone[slot], 0)); err != nil {
						return err
					}
					if li+1 < len(g.layers) {
						if slotUsed[other] {
							if err := cudaErr("dflash2 wait copy reuse", g.d.streamWaitEvent(g.copyStream, g.computeDone[other], 0)); err != nil {
								return err
							}
						}
						if err := g.enqueueStage(other, &g.layers[li+1].stagedAttn); err != nil {
							return err
						}
					}
				} else {
					if err := g.stageHostSlabTo(g.stageBases[0], &l.stagedAttn, g.activeStream()); err != nil {
						return err
					}
				}
				base := g.stageBases[slot]
				kW = g.bindStagedNVFP4Base(base, l.stagedAttn.k)
				vW = g.bindStagedNVFP4Base(base, l.stagedAttn.v)
			}
			if err := g.launchNVFP4(kW, g.dContext, g.dKNew, g.kvDim, g.hidden, nNew); err != nil {
				return err
			}
			if err := g.launchNVFP4(vW, g.dContext, g.dVNew, g.kvDim, g.hidden, nNew); err != nil {
				return err
			}
			if err := g.launch(g.ops.kCacheF16, uint32(g.nKV), uint32(nNew), 1, 128,
				unsafe.Pointer(&g.dKNew), unsafe.Pointer(&g.dVNew), unsafe.Pointer(&l.kNorm),
				unsafe.Pointer(&l.kCache), unsafe.Pointer(&l.vCache),
				unsafe.Pointer(&nkv32), unsafe.Pointer(&hd32), unsafe.Pointer(&eps), unsafe.Pointer(&theta),
				unsafe.Pointer(&ctxStart32), unsafe.Pointer(&nNew32), unsafe.Pointer(&win32)); err != nil {
				return err
			}
			if g.mode == "staged" && g.asyncStage {
				if err := cudaErr("dflash2 compute done layer", g.d.eventRecord(g.computeDone[slot], g.computeStream)); err != nil {
					return err
				}
				slotUsed[slot] = true
			}
		}
		g.ctxLen += nNew
	}
	if err := g.syncActiveStream("dflash2 ingest sync"); err != nil {
		return err
	}
	runtime.KeepAlive(nkv32)
	runtime.KeepAlive(hd32)
	runtime.KeepAlive(win32)
	runtime.KeepAlive(eps)
	runtime.KeepAlive(theta)
	return nil
}

// IngestContextDevice appends committed target tap rows directly from the
// target engine's device tap buffer ([nTaps][tapCapRows][H]) into the
// persistent context KV ring without host roundtrips.
func (g *dflash2CUDAEngine) IngestContextDevice(dTaps uint64, tapCapRows, startRow, nRows int) error {
	if g == nil || g.ops == nil {
		return fmt.Errorf("dflash2 cuda: engine closed")
	}
	g.fcPrestaged = false
	if nRows <= 0 {
		return nil
	}
	if nRows > g.ctxWindow {
		skip := nRows - g.ctxWindow
		g.ctxLen += skip
		startRow += skip
		nRows = g.ctxWindow
	}
	nkv32, hd32, win32 := int32(g.nKV), int32(g.headDim), int32(g.ctxWindow)
	eps, theta := g.eps, g.theta
	for off := 0; off < nRows; off += g.maxIngest {
		chunk := min(g.maxIngest, nRows-off)
		var slotUsed [2]bool
		if g.mode == "staged" && g.asyncStage {
			if err := g.enqueueStage(0, &g.fcStaged); err != nil {
				return err
			}
			if len(g.layers) > 0 {
				if err := g.enqueueStage(1, &g.layers[0].stagedAttn); err != nil {
					return err
				}
			}
			if err := cudaErr("dflash2 wait fc", g.d.streamWaitEvent(g.computeStream, g.copyDone[0], 0)); err != nil {
				return err
			}
		}
		nNew, err := g.projectContextDeviceWithBase(dTaps, tapCapRows, startRow+off, chunk, g.stageBases[0], g.mode == "staged" && g.asyncStage)
		if err != nil {
			return err
		}
		if g.mode == "staged" && g.asyncStage {
			if err := cudaErr("dflash2 compute done fc", g.d.eventRecord(g.computeDone[0], g.computeStream)); err != nil {
				return err
			}
			slotUsed[0] = true
		}
		ctxStart32, nNew32 := int32(g.ctxLen), int32(nNew)
		for li := range g.layers {
			l := &g.layers[li]
			kW, vW := l.k, l.v
			slot := 0
			if g.mode == "staged" {
				if g.asyncStage {
					slot = (1 + li) & 1
					other := slot ^ 1
					if err := cudaErr("dflash2 wait layer", g.d.streamWaitEvent(g.computeStream, g.copyDone[slot], 0)); err != nil {
						return err
					}
					if li+1 < len(g.layers) {
						if slotUsed[other] {
							if err := cudaErr("dflash2 wait copy reuse", g.d.streamWaitEvent(g.copyStream, g.computeDone[other], 0)); err != nil {
								return err
							}
						}
						if err := g.enqueueStage(other, &g.layers[li+1].stagedAttn); err != nil {
							return err
						}
					}
				} else if err := g.stageHostSlabTo(g.stageBases[0], &l.stagedAttn, g.activeStream()); err != nil {
					return err
				}
				kW = g.bindStagedNVFP4Base(g.stageBases[slot], l.stagedAttn.k)
				vW = g.bindStagedNVFP4Base(g.stageBases[slot], l.stagedAttn.v)
			}
			if err := g.launchNVFP4(kW, g.dContext, g.dKNew, g.kvDim, g.hidden, nNew); err != nil {
				return err
			}
			if err := g.launchNVFP4(vW, g.dContext, g.dVNew, g.kvDim, g.hidden, nNew); err != nil {
				return err
			}
			if err := g.launch(g.ops.kCacheF16, uint32(g.nKV), uint32(nNew), 1, 128,
				unsafe.Pointer(&g.dKNew), unsafe.Pointer(&g.dVNew), unsafe.Pointer(&l.kNorm),
				unsafe.Pointer(&l.kCache), unsafe.Pointer(&l.vCache),
				unsafe.Pointer(&nkv32), unsafe.Pointer(&hd32), unsafe.Pointer(&eps), unsafe.Pointer(&theta),
				unsafe.Pointer(&ctxStart32), unsafe.Pointer(&nNew32), unsafe.Pointer(&win32)); err != nil {
				return err
			}
			if g.mode == "staged" && g.asyncStage {
				if err := cudaErr("dflash2 compute done layer", g.d.eventRecord(g.computeDone[slot], g.computeStream)); err != nil {
					return err
				}
				slotUsed[slot] = true
			}
		}
		g.ctxLen += nNew
	}
	if err := g.syncActiveStream("dflash2 ingest dev sync"); err != nil {
		return err
	}
	runtime.KeepAlive(nkv32)
	runtime.KeepAlive(hd32)
	runtime.KeepAlive(win32)
	runtime.KeepAlive(eps)
	runtime.KeepAlive(theta)
	return nil
}

func (g *dflash2CUDAEngine) DraftBatch(anchor, mask []float32, taps [][]float32, prevTok, maxDraft int, outputMultiplier float32) ([]int, error) {
	g.ResetContext()
	return g.DraftBatchWithContext(anchor, mask, [][][]float32{taps}, prevTok, maxDraft, outputMultiplier, 0)
}

func (g *dflash2CUDAEngine) DraftBatchWithDeviceTaps(anchor, mask []float32, dTaps uint64, tapCapRows, startRow, nNewRows, prevTok, maxDraft int, outputMultiplier, softcap float32) ([]int, error) {
	if g == nil || g.ops == nil {
		return nil, fmt.Errorf("dflash2 cuda: engine closed")
	}
	if nNewRows > g.maxIngest {
		prefix := nNewRows - g.maxIngest
		if err := g.IngestContextDevice(dTaps, tapCapRows, startRow, prefix); err != nil {
			return nil, err
		}
		startRow += prefix
		nNewRows = g.maxIngest
	}
	if g.canUseDraftGraph(nNewRows) {
		return g.draftBatchGraph(anchor, mask, dTaps, tapCapRows, startRow, nNewRows, nil, prevTok, maxDraft, outputMultiplier, softcap)
	}
	return g.draftBatchInner(anchor, mask, nNewRows, func(stageBase uint64, preStaged bool) (int, error) {
		return g.projectContextDeviceWithBase(dTaps, tapCapRows, startRow, nNewRows, stageBase, preStaged)
	}, prevTok, maxDraft, outputMultiplier, softcap)
}

func (g *dflash2CUDAEngine) DraftBatchWithContext(anchor, mask []float32, newTaps [][][]float32, prevTok, maxDraft int, outputMultiplier, softcap float32) ([]int, error) {
	if g == nil || g.ops == nil {
		return nil, fmt.Errorf("dflash2 cuda: engine closed")
	}
	// If more than maxIngest new rows arrived, ingest the prefix first and fuse the tail.
	if len(newTaps) > g.maxIngest {
		if err := g.IngestContext(newTaps[:len(newTaps)-g.maxIngest]); err != nil {
			return nil, err
		}
		newTaps = newTaps[len(newTaps)-g.maxIngest:]
	}
	if g.canUseDraftGraph(len(newTaps)) {
		return g.draftBatchGraph(anchor, mask, 0, 0, 0, len(newTaps), newTaps, prevTok, maxDraft, outputMultiplier, softcap)
	}
	return g.draftBatchInner(anchor, mask, len(newTaps), func(stageBase uint64, preStaged bool) (int, error) {
		return g.projectContextRowsWithBase(newTaps, stageBase, preStaged)
	}, prevTok, maxDraft, outputMultiplier, softcap)
}

func (g *dflash2CUDAEngine) canUseDraftGraph(nNew int) bool {
	return g.graphEnabled && g.mode == "gpu" && g.graphStream != 0 && g.graphOps != nil &&
		g.dDraftState != 0 && nNew >= 0 && nNew <= g.maxIngest &&
		os.Getenv("EOS_DFLASH2_NO_GRAPH") != "1"
}

func dfNewTapTier(nNew int) (tier int, capBatch int) {
	switch {
	case nNew <= 0:
		return 0, 0
	case nNew == 1:
		return 1, 1
	case nNew <= 8:
		return 2, 8
	default:
		return 3, 16
	}
}

func (g *dflash2CUDAEngine) launchOnStream(st uintptr, k uintptr, gx, gy, gz, threads uint32, params ...unsafe.Pointer) error {
	err := cudaErr("dflash2 graph launch", g.d.launch(k, gx, gy, gz, threads, 1, 1, 0, st, &params[0], 0))
	runtime.KeepAlive(params)
	return err
}

func (g *dflash2CUDAEngine) captureDraftGraph(key dfGraphKey, capBatch, count int) (uintptr, error) {
	st := g.graphStream
	B := count + 1
	if err := cudaErr("dflash2 beginCapture", g.d.beginCapture(st, 1)); err != nil {
		return 0, err
	}
	capErr := func() error {
		h32, qd32 := int32(g.hidden), int32(g.qDim)
		nq32, nkv32, hd32 := int32(g.nQ), int32(g.nKV), int32(g.headDim)
		b32, c32, one32 := int32(B), int32(count), int32(1)
		cg32, ck32, zero32 := int32(g.convG), int32(g.convK), int32(0)
		win32 := int32(g.ctxWindow)
		eps, theta := g.eps, g.theta
		bh32 := int32(B * g.hidden)
		bi32 := int32(B * g.inter)
		convOutDim32 := int32(g.convOutDim)

		launchNVFP4St := func(w dfCUDAWeightNVFP4, x, out uint64, rows, cols, batch int) error {
			r32, cc32, bb32 := int32(rows), int32(cols), int32(batch)
			s2 := w.scale2
			if !g.forceFP32 && g.ops.smMajor >= 8 && g.ops.nvfp4A16 != 0 && batch >= 2 && cols%16 == 0 {
				return g.launchOnStream(st, g.ops.nvfp4A16, uint32((rows+63)/64), uint32((batch+15)/16), 1, 128,
					unsafe.Pointer(&w.codes), unsafe.Pointer(&w.scales), unsafe.Pointer(&s2),
					unsafe.Pointer(&x), unsafe.Pointer(&out),
					unsafe.Pointer(&r32), unsafe.Pointer(&cc32), unsafe.Pointer(&bb32))
			}
			return g.launchOnStream(st, g.ops.nvfp4, uint32((rows+3)/4), 1, 1, 128,
				unsafe.Pointer(&w.codes), unsafe.Pointer(&w.scales), unsafe.Pointer(&s2),
				unsafe.Pointer(&x), unsafe.Pointer(&out),
				unsafe.Pointer(&r32), unsafe.Pointer(&cc32), unsafe.Pointer(&bb32))
		}

		// 1. Optional device tap gather + FC + hiddenNorm.
		if capBatch > 0 {
			nTaps := len(g.targetIDs)
			concatCols := nTaps * g.hidden
			if key.dTaps != 0 {
				tapCap32, nTaps32 := int32(key.tapCapRows), int32(nTaps)
				total := capBatch * concatCols
				if err := g.launchOnStream(st, g.graphOps.gatherTapsDS, uint32((total+255)/256), 1, 1, 256,
					unsafe.Pointer(&g.dConcat), unsafe.Pointer(&key.dTaps),
					unsafe.Pointer(&tapCap32), unsafe.Pointer(&nTaps32), unsafe.Pointer(&h32),
					unsafe.Pointer(&g.dDraftState)); err != nil {
					return err
				}
			}
			if err := launchNVFP4St(g.fc, g.dConcat, g.dContext, g.hidden, concatCols, capBatch); err != nil {
				return err
			}
			if g.hiddenNorm != 0 {
				cb32 := int32(capBatch)
				if err := g.launchOnStream(st, g.ops.rmsnorm, uint32(capBatch), 1, 1, 256,
					unsafe.Pointer(&g.dContext), unsafe.Pointer(&g.hiddenNorm), unsafe.Pointer(&g.dContext),
					unsafe.Pointer(&h32), unsafe.Pointer(&eps), unsafe.Pointer(&cb32)); err != nil {
					return err
				}
			}
		}

		// 2. All DFlash-2 layers.
		for li := range g.layers {
			l := &g.layers[li]
			if capBatch > 0 {
				if err := launchNVFP4St(l.k, g.dContext, g.dKNew, g.kvDim, g.hidden, capBatch); err != nil {
					return err
				}
				if err := launchNVFP4St(l.v, g.dContext, g.dVNew, g.kvDim, g.hidden, capBatch); err != nil {
					return err
				}
				if err := g.launchOnStream(st, g.graphOps.kCacheF16DS, uint32(g.nKV), uint32(capBatch), 1, 128,
					unsafe.Pointer(&g.dKNew), unsafe.Pointer(&g.dVNew), unsafe.Pointer(&l.kNorm),
					unsafe.Pointer(&l.kCache), unsafe.Pointer(&l.vCache),
					unsafe.Pointer(&nkv32), unsafe.Pointer(&hd32), unsafe.Pointer(&eps), unsafe.Pointer(&theta),
					unsafe.Pointer(&g.dDraftState), unsafe.Pointer(&win32)); err != nil {
					return err
				}
			}

			// Attention branch
			if err := g.launchOnStream(st, g.ops.rmsnorm, uint32(B), 1, 1, 256,
				unsafe.Pointer(&g.dBlockX), unsafe.Pointer(&l.inputNorm), unsafe.Pointer(&g.dNormY),
				unsafe.Pointer(&h32), unsafe.Pointer(&eps), unsafe.Pointer(&b32)); err != nil {
				return err
			}
			attnIn := g.dNormY
			if l.attnConvBase != 0 {
				if err := g.launchOnStream(st, g.ops.bf16, uint32((g.convOutDim+3)/4), 1, 1, 128,
					unsafe.Pointer(&l.attnConvProj.ptr), unsafe.Pointer(&g.dNormY), unsafe.Pointer(&g.dDelta),
					unsafe.Pointer(&convOutDim32), unsafe.Pointer(&h32), unsafe.Pointer(&b32)); err != nil {
					return err
				}
				if err := g.launchOnStream(st, g.ops.conv, uint32((B*g.hidden+127)/128), 1, 1, 128,
					unsafe.Pointer(&g.dNormY), unsafe.Pointer(&l.attnConvBase), unsafe.Pointer(&g.dDelta),
					unsafe.Pointer(&g.dConvOut), unsafe.Pointer(&h32), unsafe.Pointer(&cg32), unsafe.Pointer(&ck32),
					unsafe.Pointer(&zero32), unsafe.Pointer(&b32)); err != nil {
					return err
				}
				attnIn = g.dConvOut
			}
			if err := launchNVFP4St(l.q, attnIn, g.dQ, g.qDim, g.hidden, B); err != nil {
				return err
			}
			if err := launchNVFP4St(l.k, attnIn, g.dK, g.kvDim, g.hidden, B); err != nil {
				return err
			}
			if err := launchNVFP4St(l.v, attnIn, g.dV, g.kvDim, g.hidden, B); err != nil {
				return err
			}
			if err := g.launchOnStream(st, g.graphOps.kNormRoPEDS, uint32(g.nKV), uint32(B), 1, 128,
				unsafe.Pointer(&g.dK), unsafe.Pointer(&l.kNorm),
				unsafe.Pointer(&nkv32), unsafe.Pointer(&hd32), unsafe.Pointer(&eps), unsafe.Pointer(&theta),
				unsafe.Pointer(&g.dDraftState), unsafe.Pointer(&b32)); err != nil {
				return err
			}
			if err := g.launchOnStream(st, g.graphOps.attentionDS, uint32(g.nQ), uint32(B), 1, 128,
				unsafe.Pointer(&g.dQ), unsafe.Pointer(&l.kCache), unsafe.Pointer(&l.vCache),
				unsafe.Pointer(&g.dK), unsafe.Pointer(&g.dV), unsafe.Pointer(&l.qNorm),
				unsafe.Pointer(&g.dAttn),
				unsafe.Pointer(&nq32), unsafe.Pointer(&nkv32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&eps), unsafe.Pointer(&theta),
				unsafe.Pointer(&g.dDraftState), unsafe.Pointer(&win32), unsafe.Pointer(&b32)); err != nil {
				return err
			}
			if err := launchNVFP4St(l.o, g.dAttn, g.dO, g.hidden, g.qDim, B); err != nil {
				return err
			}
			attnOut := g.dO
			if l.attnConvBase != 0 {
				if err := g.launchOnStream(st, g.ops.conv, uint32((B*g.hidden+127)/128), 1, 1, 128,
					unsafe.Pointer(&g.dO), unsafe.Pointer(&l.attnConvBase), unsafe.Pointer(&g.dDelta),
					unsafe.Pointer(&g.dConvOut), unsafe.Pointer(&h32), unsafe.Pointer(&cg32), unsafe.Pointer(&ck32),
					unsafe.Pointer(&one32), unsafe.Pointer(&b32)); err != nil {
					return err
				}
				attnOut = g.dConvOut
			}
			if err := g.launchOnStream(st, g.ops.residual, uint32((B*g.hidden+127)/128), 1, 1, 128,
				unsafe.Pointer(&g.dBlockX), unsafe.Pointer(&attnOut), unsafe.Pointer(&bh32)); err != nil {
				return err
			}

			// MLP branch
			if err := g.launchOnStream(st, g.ops.rmsnorm, uint32(B), 1, 1, 256,
				unsafe.Pointer(&g.dBlockX), unsafe.Pointer(&l.postNorm), unsafe.Pointer(&g.dNormY),
				unsafe.Pointer(&h32), unsafe.Pointer(&eps), unsafe.Pointer(&b32)); err != nil {
				return err
			}
			mlpIn := g.dNormY
			if l.mlpConvBase != 0 {
				if err := g.launchOnStream(st, g.ops.bf16, uint32((g.convOutDim+3)/4), 1, 1, 128,
					unsafe.Pointer(&l.mlpConvProj.ptr), unsafe.Pointer(&g.dNormY), unsafe.Pointer(&g.dDelta),
					unsafe.Pointer(&convOutDim32), unsafe.Pointer(&h32), unsafe.Pointer(&b32)); err != nil {
					return err
				}
				if err := g.launchOnStream(st, g.ops.conv, uint32((B*g.hidden+127)/128), 1, 1, 128,
					unsafe.Pointer(&g.dNormY), unsafe.Pointer(&l.mlpConvBase), unsafe.Pointer(&g.dDelta),
					unsafe.Pointer(&g.dConvOut), unsafe.Pointer(&h32), unsafe.Pointer(&cg32), unsafe.Pointer(&ck32),
					unsafe.Pointer(&zero32), unsafe.Pointer(&b32)); err != nil {
					return err
				}
				mlpIn = g.dConvOut
			}
			if err := launchNVFP4St(l.gate, mlpIn, g.dGate, g.inter, g.hidden, B); err != nil {
				return err
			}
			if err := launchNVFP4St(l.up, mlpIn, g.dUp, g.inter, g.hidden, B); err != nil {
				return err
			}
			if err := g.launchOnStream(st, g.ops.swiglu, uint32((B*g.inter+127)/128), 1, 1, 128,
				unsafe.Pointer(&g.dGate), unsafe.Pointer(&g.dUp), unsafe.Pointer(&bi32)); err != nil {
				return err
			}
			if err := launchNVFP4St(l.down, g.dGate, g.dDown, g.hidden, g.inter, B); err != nil {
				return err
			}
			mlpOut := g.dDown
			if l.mlpConvBase != 0 {
				if err := g.launchOnStream(st, g.ops.conv, uint32((B*g.hidden+127)/128), 1, 1, 128,
					unsafe.Pointer(&g.dDown), unsafe.Pointer(&l.mlpConvBase), unsafe.Pointer(&g.dDelta),
					unsafe.Pointer(&g.dConvOut), unsafe.Pointer(&h32), unsafe.Pointer(&cg32), unsafe.Pointer(&ck32),
					unsafe.Pointer(&one32), unsafe.Pointer(&b32)); err != nil {
					return err
				}
				mlpOut = g.dConvOut
			}
			if err := g.launchOnStream(st, g.ops.residual, uint32((B*g.hidden+127)/128), 1, 1, 128,
				unsafe.Pointer(&g.dBlockX), unsafe.Pointer(&mlpOut), unsafe.Pointer(&bh32)); err != nil {
				return err
			}
		}

		// 3. Final norm.
		draftRowsPtr := g.dBlockX + uint64(g.hidden*4)
		if g.normW != 0 {
			if err := g.launchOnStream(st, g.ops.rmsnorm, uint32(count), 1, 1, 256,
				unsafe.Pointer(&draftRowsPtr), unsafe.Pointer(&g.normW), unsafe.Pointer(&g.dNormY),
				unsafe.Pointer(&h32), unsafe.Pointer(&eps), unsafe.Pointer(&c32)); err != nil {
				return err
			}
		} else {
			ch32 := int32(count * g.hidden)
			if err := g.launchOnStream(st, g.ops.copy, uint32((count*g.hidden+127)/128), 1, 1, 128,
				unsafe.Pointer(&g.dNormY), unsafe.Pointer(&draftRowsPtr), unsafe.Pointer(&ch32)); err != nil {
				return err
			}
		}

		// 4. Hidden projection -> dZ.
		if g.rank > 0 {
			r32 := int32(g.rank)
			if err := g.launchOnStream(st, g.ops.bf16, uint32((g.rank+3)/4), 1, 1, 128,
				unsafe.Pointer(&g.hiddenProj.ptr), unsafe.Pointer(&g.dNormY), unsafe.Pointer(&g.dZ),
				unsafe.Pointer(&r32), unsafe.Pointer(&h32), unsafe.Pointer(&c32)); err != nil {
				return err
			}
		}

		// 5. LM-head top-K.
		v32, k32 := int32(g.vocab), int32(g.topK)
		lmS2 := g.lmDev.scale2
		lmGrid := g.lmBlocks
		topkKernel := g.ops.topk1
		if !g.forceFP32 && g.ops.smMajor >= 8 && g.ops.topk1A16 != 0 && count >= 2 && g.hidden%16 == 0 {
			topkKernel = g.ops.topk1A16
			lmGrid = min(g.lmBlocks, max(1, (g.vocab+63)/64))
		}
		nb32 := int32(lmGrid)
		if err := g.launchOnStream(st, topkKernel, uint32(lmGrid), 1, 1, 128,
			unsafe.Pointer(&g.lmDev.codes), unsafe.Pointer(&g.lmDev.scales), unsafe.Pointer(&lmS2),
			unsafe.Pointer(&g.dNormY), unsafe.Pointer(&g.dTopS1Vals), unsafe.Pointer(&g.dTopS1IDs),
			unsafe.Pointer(&v32), unsafe.Pointer(&h32), unsafe.Pointer(&c32), unsafe.Pointer(&k32)); err != nil {
			return err
		}
		runtime.KeepAlive(qd32)
		return g.launchOnStream(st, g.ops.topk2, uint32(count), 1, 1, 128,
			unsafe.Pointer(&g.dTopS1Vals), unsafe.Pointer(&g.dTopS1IDs),
			unsafe.Pointer(&g.dTopVals), unsafe.Pointer(&g.dTopIDs),
			unsafe.Pointer(&nb32), unsafe.Pointer(&c32), unsafe.Pointer(&k32))
	}()
	var graph uintptr
	endErr := cudaErr("dflash2 endCapture", g.d.endCapture(st, &graph))
	if capErr != nil {
		if graph != 0 {
			_ = g.d.graphDestroy(graph)
		}
		return 0, capErr
	}
	if endErr != nil {
		if graph != 0 {
			_ = g.d.graphDestroy(graph)
		}
		return 0, endErr
	}
	var exec uintptr
	if err := cudaErr("dflash2 graphInst", g.d.graphInst(&exec, graph, 0)); err != nil {
		_ = g.d.graphDestroy(graph)
		return 0, err
	}
	_ = g.d.graphDestroy(graph)
	g.graphs[key] = exec
	g.graphCaptures++
	return exec, nil
}

func (g *dflash2CUDAEngine) draftBatchGraph(anchor, mask []float32, dTaps uint64, tapCapRows, startRow, nNew int, newTaps [][][]float32, prevTok, maxDraft int, outputMultiplier, softcap float32) ([]int, error) {
	if maxDraft <= 0 {
		return nil, nil
	}
	count := min(maxDraft, g.maxBlock-1)
	if count <= 0 || len(anchor) != g.hidden || len(mask) != g.hidden {
		return nil, fmt.Errorf("dflash2 cuda: invalid draft geometry (count=%d anchor=%d mask=%d)",
			count, len(anchor), len(mask))
	}
	if prevTok < 0 || prevTok >= g.vocab {
		return nil, fmt.Errorf("dflash2 cuda: prevTok %d out of range [0,%d)", prevTok, g.vocab)
	}
	if nNew > 0 && dTaps != 0 && (tapCapRows <= 0 || startRow < 0 || startRow+nNew > tapCapRows) {
		return nil, fmt.Errorf("dflash2 cuda: invalid device tap slice [%d:%d] (cap=%d)", startRow, startRow+nNew, tapCapRows)
	}

	B := count + 1
	copy(g.blockHost[:g.hidden], anchor)
	for pos := 1; pos < B; pos++ {
		copy(g.blockHost[pos*g.hidden:(pos+1)*g.hidden], mask)
	}
	tier, capBatch := dfNewTapTier(nNew)
	key := dfGraphKey{blockCount: count, newTier: tier}
	if tier > 0 && dTaps != 0 {
		key.dTaps = dTaps
		key.tapCapRows = tapCapRows
	}
	exec, ok := g.graphs[key]
	if !ok {
		var err error
		exec, err = g.captureDraftGraph(key, capBatch, count)
		if err != nil {
			// Fall back cleanly to eager path if capture fails on this driver.
			return g.draftBatchInner(anchor, mask, nNew, func(stageBase uint64, preStaged bool) (int, error) {
				if dTaps != 0 {
					return g.projectContextDeviceWithBase(dTaps, tapCapRows, startRow, nNew, stageBase, preStaged)
				}
				return g.projectContextRowsWithBase(newTaps, stageBase, preStaged)
			}, prevTok, maxDraft, outputMultiplier, softcap)
		}
	} else {
		g.graphHits++
	}

	st := g.graphStream
	if err := cudaErr("dflash2 graph blockX htoD", g.d.htoDAsync(g.dBlockX, unsafe.Pointer(&g.blockHost[0]), uintptr(B*g.hidden*4), st)); err != nil {
		return nil, err
	}
	if nNew > 0 && dTaps == 0 {
		nTaps := len(g.targetIDs)
		concatCols := nTaps * g.hidden
		for r, taps := range newTaps {
			if len(taps) != nTaps {
				return nil, fmt.Errorf("dflash2 cuda: row %d has %d taps, want %d", r, len(taps), nTaps)
			}
			rowOff := r * concatCols
			for ti, tap := range taps {
				if len(tap) != g.hidden {
					return nil, fmt.Errorf("dflash2 cuda: row %d tap %d length %d != %d", r, ti, len(tap), g.hidden)
				}
				copy(g.concatHost[rowOff+ti*g.hidden:rowOff+(ti+1)*g.hidden], tap)
			}
		}
		if err := cudaErr("dflash2 graph concat htoD", g.d.htoDAsync(g.dConcat, unsafe.Pointer(&g.concatHost[0]), uintptr(nNew*concatCols*4), st)); err != nil {
			return nil, err
		}
	}
	ctxStart := g.ctxLen
	totalCtx := ctxStart + nNew
	g.draftStateHost = [4]int32{int32(ctxStart), int32(nNew), int32(totalCtx), int32(startRow)}
	if err := cudaErr("dflash2 graph state htoD", g.d.htoDAsync(g.dDraftState, unsafe.Pointer(&g.draftStateHost[0]), 16, st)); err != nil {
		return nil, err
	}
	if err := cudaErr("dflash2 cuGraphLaunch", g.d.graphLaunch(exec, st)); err != nil {
		return nil, err
	}
	g.ctxLen = totalCtx

	if err := cudaErr("dflash2 graph sync", g.d.streamSync(st)); err != nil {
		return nil, err
	}
	if err := cudaErr("dflash2 read topV", g.d.dtoH(unsafe.Pointer(&g.topVHost[0]), g.dTopVals, uintptr(count*g.topK*4))); err != nil {
		return nil, err
	}
	if err := cudaErr("dflash2 read topI", g.d.dtoH(unsafe.Pointer(&g.topIHost[0]), g.dTopIDs, uintptr(count*g.topK*4))); err != nil {
		return nil, err
	}
	if g.rank > 0 {
		if err := cudaErr("dflash2 read z", g.d.dtoH(unsafe.Pointer(&g.zHost[0]), g.dZ, uintptr(count*g.rank*4))); err != nil {
			return nil, err
		}
	}
	return g.selectDraftTokensCPU(count, prevTok, outputMultiplier, softcap), nil
}

func (g *dflash2CUDAEngine) selectDraftTokensCPU(count, prevTok int, outputMultiplier, softcap float32) []int {
	return g.selectDraftTokensCPUAt(0, count, prevTok, outputMultiplier, softcap)
}

func (g *dflash2CUDAEngine) selectDraftTokensCPUAt(rowOff, count, prevTok int, outputMultiplier, softcap float32) []int {
	mult := outputMultiplier
	if mult == 0 {
		mult = 1
	}
	draft := make([]int, 0, count)
	prev := prevTok
	for pos := 0; pos < count; pos++ {
		p := rowOff + pos
		bestID, bestScore := -1, float32(math.Inf(-1))
		var pred []float32
		var z []float32
		if g.rank > 0 && len(g.predBook) == g.vocab*g.rank && len(g.succBook) == g.vocab*g.rank {
			pred = g.predBook[prev*g.rank : (prev+1)*g.rank]
			z = g.zHost[p*g.rank : (p+1)*g.rank]
		}
		for j := 0; j < g.topK; j++ {
			id := int(g.topIHost[p*g.topK+j])
			if id < 0 || id >= g.vocab {
				continue
			}
			s := g.topVHost[p*g.topK+j] * mult
			if softcap > 0 {
				s = softcap * float32(math.Tanh(float64(s/softcap)))
			}
			if pred != nil {
				succ := g.succBook[id*g.rank : (id+1)*g.rank]
				for r := 0; r < g.rank; r++ {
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

func (g *dflash2CUDAEngine) draftBatchInner(anchor, mask []float32, nNewReq int, prepFC func(stageBase uint64, preStaged bool) (int, error), prevTok, maxDraft int, outputMultiplier, softcap float32) ([]int, error) {
	if maxDraft <= 0 {
		return nil, nil
	}
	count := min(maxDraft, g.maxBlock-1)
	if count <= 0 || len(anchor) != g.hidden || len(mask) != g.hidden {
		return nil, fmt.Errorf("dflash2 cuda: invalid draft geometry (count=%d anchor=%d mask=%d)",
			count, len(anchor), len(mask))
	}
	if prevTok < 0 || prevTok >= g.vocab {
		return nil, fmt.Errorf("dflash2 cuda: prevTok %d out of range [0,%d)", prevTok, g.vocab)
	}

	B := count + 1
	copy(g.blockHost[:g.hidden], anchor)
	for pos := 1; pos < B; pos++ {
		copy(g.blockHost[pos*g.hidden:(pos+1)*g.hidden], mask)
	}
	if err := g.htoDF32(g.dBlockX, g.blockHost[:B*g.hidden]); err != nil {
		return nil, err
	}

	// 1. Project new target context tap rows -> dContext (fused K/V cache write inside layer loop).
	// When staged+async, immediately overlap layer 0 prefetch behind fc + hiddenNorm.
	ctxStart := g.ctxLen
	startSlot := 0
	var slotUsed [2]bool
	if g.mode == "staged" && g.asyncStage {
		if nNewReq > 0 {
			if !g.fcPrestaged {
				if err := g.enqueueStage(0, &g.fcStaged); err != nil {
					return nil, err
				}
			}
			g.fcPrestaged = false
			if len(g.layers) > 0 {
				if err := g.enqueueStage(1, &g.layers[0].stagedAttn); err != nil {
					return nil, err
				}
			}
			if err := cudaErr("dflash2 wait fc", g.d.streamWaitEvent(g.computeStream, g.copyDone[0], 0)); err != nil {
				return nil, err
			}
			startSlot = 1
		} else if len(g.layers) > 0 {
			g.fcPrestaged = false
			if err := g.enqueueStage(0, &g.layers[0].stagedAttn); err != nil {
				return nil, err
			}
			startSlot = 0
		}
	}
	nNew, err := prepFC(g.stageBases[0], g.mode == "staged" && g.asyncStage)
	if err != nil {
		return nil, err
	}
	if g.mode == "staged" && g.asyncStage && nNewReq > 0 {
		if err := cudaErr("dflash2 compute done fc", g.d.eventRecord(g.computeDone[0], g.computeStream)); err != nil {
			return nil, err
		}
		slotUsed[0] = true
	}
	totalCtx := ctxStart + nNew

	h32, qd32 := int32(g.hidden), int32(g.qDim)
	nq32, nkv32, hd32 := int32(g.nQ), int32(g.nKV), int32(g.headDim)
	b32, c32, one32 := int32(B), int32(count), int32(1)
	cg32, ck32, zero32 := int32(g.convG), int32(g.convK), int32(0)
	ctxStart32, nNew32, totalCtx32, win32 := int32(ctxStart), int32(nNew), int32(totalCtx), int32(g.ctxWindow)
	eps, theta := g.eps, g.theta
	bh32 := int32(B * g.hidden)
	bi32 := int32(B * g.inter)
	convOutDim32 := int32(g.convOutDim)

	// 2. Run all 5 DFlash-2 layers (2-sub-slab double-buffered async prefetch in staged mode:
	// stagedAttn ~59 MiB + stagedMLP ~245 MiB both fit inside SM120Engine.spillCapacity ~278 MiB).
	for li := range g.layers {
		l := &g.layers[li]
		qW, kW, vW, oW := l.q, l.k, l.v, l.o
		gateW, upW, downW := l.gate, l.up, l.down
		acProj, mcProj := l.attnConvProj, l.mlpConvProj
		attnSlot, mlpSlot := 0, 0
		if g.mode == "staged" {
			if g.asyncStage {
				attnSlot = (startSlot + 2*li) & 1
				mlpSlot = attnSlot ^ 1
				if err := cudaErr("dflash2 wait attn", g.d.streamWaitEvent(g.computeStream, g.copyDone[attnSlot], 0)); err != nil {
					return nil, err
				}
				if slotUsed[mlpSlot] {
					if err := cudaErr("dflash2 wait copy mlp reuse", g.d.streamWaitEvent(g.copyStream, g.computeDone[mlpSlot], 0)); err != nil {
						return nil, err
					}
				}
				if err := g.enqueueStage(mlpSlot, &l.stagedMLP); err != nil {
					return nil, err
				}
			} else {
				if err := g.stageHostSlabTo(g.stageBases[0], &l.stagedAttn, g.activeStream()); err != nil {
					return nil, err
				}
			}
			aBase := g.stageBases[attnSlot]
			qW = g.bindStagedNVFP4Base(aBase, l.stagedAttn.q)
			kW = g.bindStagedNVFP4Base(aBase, l.stagedAttn.k)
			vW = g.bindStagedNVFP4Base(aBase, l.stagedAttn.v)
			oW = g.bindStagedNVFP4Base(aBase, l.stagedAttn.o)
			if l.attnConvBase != 0 {
				acProj = g.bindStagedBF16Base(aBase, l.stagedAttn.attnConvProj)
			}
		}

		// Fused context K/V projection + FP16 ring cache append.
		if nNew > 0 {
			if err := g.launchNVFP4(kW, g.dContext, g.dKNew, g.kvDim, g.hidden, nNew); err != nil {
				return nil, err
			}
			if err := g.launchNVFP4(vW, g.dContext, g.dVNew, g.kvDim, g.hidden, nNew); err != nil {
				return nil, err
			}
			if err := g.launch(g.ops.kCacheF16, uint32(g.nKV), uint32(nNew), 1, 128,
				unsafe.Pointer(&g.dKNew), unsafe.Pointer(&g.dVNew), unsafe.Pointer(&l.kNorm),
				unsafe.Pointer(&l.kCache), unsafe.Pointer(&l.vCache),
				unsafe.Pointer(&nkv32), unsafe.Pointer(&hd32), unsafe.Pointer(&eps), unsafe.Pointer(&theta),
				unsafe.Pointer(&ctxStart32), unsafe.Pointer(&nNew32), unsafe.Pointer(&win32)); err != nil {
				return nil, err
			}
		}

		// Attention branch
		if err := g.launch(g.ops.rmsnorm, uint32(B), 1, 1, 256,
			unsafe.Pointer(&g.dBlockX), unsafe.Pointer(&l.inputNorm), unsafe.Pointer(&g.dNormY),
			unsafe.Pointer(&h32), unsafe.Pointer(&eps), unsafe.Pointer(&b32)); err != nil {
			return nil, err
		}
		attnIn := g.dNormY
		if l.attnConvBase != 0 {
			if err := g.launch(g.ops.bf16, uint32((g.convOutDim+3)/4), 1, 1, 128,
				unsafe.Pointer(&acProj.ptr), unsafe.Pointer(&g.dNormY), unsafe.Pointer(&g.dDelta),
				unsafe.Pointer(&convOutDim32), unsafe.Pointer(&h32), unsafe.Pointer(&b32)); err != nil {
				return nil, err
			}
			if err := g.launch(g.ops.conv, uint32((B*g.hidden+127)/128), 1, 1, 128,
				unsafe.Pointer(&g.dNormY), unsafe.Pointer(&l.attnConvBase), unsafe.Pointer(&g.dDelta),
				unsafe.Pointer(&g.dConvOut), unsafe.Pointer(&h32), unsafe.Pointer(&cg32), unsafe.Pointer(&ck32),
				unsafe.Pointer(&zero32), unsafe.Pointer(&b32)); err != nil {
				return nil, err
			}
			attnIn = g.dConvOut
		}

		if err := g.launchNVFP4(qW, attnIn, g.dQ, g.qDim, g.hidden, B); err != nil {
			return nil, err
		}
		if err := g.launchNVFP4(kW, attnIn, g.dK, g.kvDim, g.hidden, B); err != nil {
			return nil, err
		}
		if err := g.launchNVFP4(vW, attnIn, g.dV, g.kvDim, g.hidden, B); err != nil {
			return nil, err
		}
		if err := g.launch(g.ops.kNormRoPEBlk, uint32(g.nKV), uint32(B), 1, 128,
			unsafe.Pointer(&g.dK), unsafe.Pointer(&l.kNorm),
			unsafe.Pointer(&nkv32), unsafe.Pointer(&hd32), unsafe.Pointer(&eps), unsafe.Pointer(&theta),
			unsafe.Pointer(&totalCtx32), unsafe.Pointer(&b32)); err != nil {
			return nil, err
		}
		if err := g.launch(g.ops.attentionCtx, uint32(g.nQ), uint32(B), 1, 128,
			unsafe.Pointer(&g.dQ), unsafe.Pointer(&l.kCache), unsafe.Pointer(&l.vCache),
			unsafe.Pointer(&g.dK), unsafe.Pointer(&g.dV), unsafe.Pointer(&l.qNorm),
			unsafe.Pointer(&g.dAttn),
			unsafe.Pointer(&nq32), unsafe.Pointer(&nkv32), unsafe.Pointer(&hd32),
			unsafe.Pointer(&eps), unsafe.Pointer(&theta),
			unsafe.Pointer(&totalCtx32), unsafe.Pointer(&win32), unsafe.Pointer(&b32)); err != nil {
			return nil, err
		}
		if err := g.launchNVFP4(oW, g.dAttn, g.dO, g.hidden, g.qDim, B); err != nil {
			return nil, err
		}
		attnOut := g.dO
		if l.attnConvBase != 0 {
			if err := g.launch(g.ops.conv, uint32((B*g.hidden+127)/128), 1, 1, 128,
				unsafe.Pointer(&g.dO), unsafe.Pointer(&l.attnConvBase), unsafe.Pointer(&g.dDelta),
				unsafe.Pointer(&g.dConvOut), unsafe.Pointer(&h32), unsafe.Pointer(&cg32), unsafe.Pointer(&ck32),
				unsafe.Pointer(&one32), unsafe.Pointer(&b32)); err != nil {
				return nil, err
			}
			attnOut = g.dConvOut
		}
		if err := g.launch(g.ops.residual, uint32((B*g.hidden+127)/128), 1, 1, 128,
			unsafe.Pointer(&g.dBlockX), unsafe.Pointer(&attnOut), unsafe.Pointer(&bh32)); err != nil {
			return nil, err
		}
		if g.mode == "staged" {
			if g.asyncStage {
				if err := cudaErr("dflash2 compute done attn", g.d.eventRecord(g.computeDone[attnSlot], g.computeStream)); err != nil {
					return nil, err
				}
				slotUsed[attnSlot] = true
				if err := cudaErr("dflash2 wait mlp", g.d.streamWaitEvent(g.computeStream, g.copyDone[mlpSlot], 0)); err != nil {
					return nil, err
				}
				if li+1 < len(g.layers) {
					if err := cudaErr("dflash2 wait copy attn reuse", g.d.streamWaitEvent(g.copyStream, g.computeDone[attnSlot], 0)); err != nil {
						return nil, err
					}
					if err := g.enqueueStage(attnSlot, &g.layers[li+1].stagedAttn); err != nil {
						return nil, err
					}
				}
			} else {
				if err := g.stageHostSlabTo(g.stageBases[0], &l.stagedMLP, g.activeStream()); err != nil {
					return nil, err
				}
			}
			mBase := g.stageBases[mlpSlot]
			gateW = g.bindStagedNVFP4Base(mBase, l.stagedMLP.gate)
			upW = g.bindStagedNVFP4Base(mBase, l.stagedMLP.up)
			downW = g.bindStagedNVFP4Base(mBase, l.stagedMLP.down)
			if l.mlpConvBase != 0 {
				mcProj = g.bindStagedBF16Base(mBase, l.stagedMLP.mlpConvProj)
			}
		}

		// MLP branch
		if err := g.launch(g.ops.rmsnorm, uint32(B), 1, 1, 256,
			unsafe.Pointer(&g.dBlockX), unsafe.Pointer(&l.postNorm), unsafe.Pointer(&g.dNormY),
			unsafe.Pointer(&h32), unsafe.Pointer(&eps), unsafe.Pointer(&b32)); err != nil {
			return nil, err
		}
		mlpIn := g.dNormY
		if l.mlpConvBase != 0 {
			if err := g.launch(g.ops.bf16, uint32((g.convOutDim+3)/4), 1, 1, 128,
				unsafe.Pointer(&mcProj.ptr), unsafe.Pointer(&g.dNormY), unsafe.Pointer(&g.dDelta),
				unsafe.Pointer(&convOutDim32), unsafe.Pointer(&h32), unsafe.Pointer(&b32)); err != nil {
				return nil, err
			}
			if err := g.launch(g.ops.conv, uint32((B*g.hidden+127)/128), 1, 1, 128,
				unsafe.Pointer(&g.dNormY), unsafe.Pointer(&l.mlpConvBase), unsafe.Pointer(&g.dDelta),
				unsafe.Pointer(&g.dConvOut), unsafe.Pointer(&h32), unsafe.Pointer(&cg32), unsafe.Pointer(&ck32),
				unsafe.Pointer(&zero32), unsafe.Pointer(&b32)); err != nil {
				return nil, err
			}
			mlpIn = g.dConvOut
		}
		if err := g.launchNVFP4(gateW, mlpIn, g.dGate, g.inter, g.hidden, B); err != nil {
			return nil, err
		}
		if err := g.launchNVFP4(upW, mlpIn, g.dUp, g.inter, g.hidden, B); err != nil {
			return nil, err
		}
		if err := g.launch(g.ops.swiglu, uint32((B*g.inter+127)/128), 1, 1, 128,
			unsafe.Pointer(&g.dGate), unsafe.Pointer(&g.dUp), unsafe.Pointer(&bi32)); err != nil {
			return nil, err
		}
		if err := g.launchNVFP4(downW, g.dGate, g.dDown, g.hidden, g.inter, B); err != nil {
			return nil, err
		}
		mlpOut := g.dDown
		if l.mlpConvBase != 0 {
			if err := g.launch(g.ops.conv, uint32((B*g.hidden+127)/128), 1, 1, 128,
				unsafe.Pointer(&g.dDown), unsafe.Pointer(&l.mlpConvBase), unsafe.Pointer(&g.dDelta),
				unsafe.Pointer(&g.dConvOut), unsafe.Pointer(&h32), unsafe.Pointer(&cg32), unsafe.Pointer(&ck32),
				unsafe.Pointer(&one32), unsafe.Pointer(&b32)); err != nil {
				return nil, err
			}
			mlpOut = g.dConvOut
		}
		if err := g.launch(g.ops.residual, uint32((B*g.hidden+127)/128), 1, 1, 128,
			unsafe.Pointer(&g.dBlockX), unsafe.Pointer(&mlpOut), unsafe.Pointer(&bh32)); err != nil {
			return nil, err
		}
		if g.mode == "staged" && g.asyncStage {
			if err := cudaErr("dflash2 compute done mlp", g.d.eventRecord(g.computeDone[mlpSlot], g.computeStream)); err != nil {
				return nil, err
			}
			slotUsed[mlpSlot] = true
		}
	}
	g.ctxLen = totalCtx

	// 3. Final norm on rows 1..count -> dNormY.
	draftRowsPtr := g.dBlockX + uint64(g.hidden*4)
	if g.normW != 0 {
		if err := g.launch(g.ops.rmsnorm, uint32(count), 1, 1, 256,
			unsafe.Pointer(&draftRowsPtr), unsafe.Pointer(&g.normW), unsafe.Pointer(&g.dNormY),
			unsafe.Pointer(&h32), unsafe.Pointer(&eps), unsafe.Pointer(&c32)); err != nil {
			return nil, err
		}
	} else {
		ch32 := int32(count * g.hidden)
		if err := g.launch(g.ops.copy, uint32((count*g.hidden+127)/128), 1, 1, 128,
			unsafe.Pointer(&g.dNormY), unsafe.Pointer(&draftRowsPtr), unsafe.Pointer(&ch32)); err != nil {
			return nil, err
		}
	}

	// 4. Batched hidden_projection (BF16) -> dZ [count, rank].
	if g.rank > 0 {
		r32 := int32(g.rank)
		if err := g.launch(g.ops.bf16, uint32((g.rank+3)/4), 1, 1, 128,
			unsafe.Pointer(&g.hiddenProj.ptr), unsafe.Pointer(&g.dNormY), unsafe.Pointer(&g.dZ),
			unsafe.Pointer(&r32), unsafe.Pointer(&h32), unsafe.Pointer(&c32)); err != nil {
			return nil, err
		}
	}

	// 5. ONE batched NVFP4 LM-head top-K pass over all count rows (Tensor Core A16 on SM80+/SM120!).
	v32, k32 := int32(g.vocab), int32(g.topK)
	lmS2 := g.lmDev.scale2
	lmGrid := g.lmBlocks
	topkKernel := g.ops.topk1
	if !g.forceFP32 && g.ops.smMajor >= 8 && g.ops.topk1A16 != 0 && count >= 2 && g.hidden%16 == 0 {
		topkKernel = g.ops.topk1A16
		lmGrid = min(g.lmBlocks, max(1, (g.vocab+63)/64))
	}
	nb32 := int32(lmGrid)
	if err := g.launch(topkKernel, uint32(lmGrid), 1, 1, 128,
		unsafe.Pointer(&g.lmDev.codes), unsafe.Pointer(&g.lmDev.scales), unsafe.Pointer(&lmS2),
		unsafe.Pointer(&g.dNormY), unsafe.Pointer(&g.dTopS1Vals), unsafe.Pointer(&g.dTopS1IDs),
		unsafe.Pointer(&v32), unsafe.Pointer(&h32), unsafe.Pointer(&c32), unsafe.Pointer(&k32)); err != nil {
		return nil, err
	}
	if err := g.launch(g.ops.topk2, uint32(count), 1, 1, 128,
		unsafe.Pointer(&g.dTopS1Vals), unsafe.Pointer(&g.dTopS1IDs),
		unsafe.Pointer(&g.dTopVals), unsafe.Pointer(&g.dTopIDs),
		unsafe.Pointer(&nb32), unsafe.Pointer(&c32), unsafe.Pointer(&k32)); err != nil {
		return nil, err
	}

	// 6. Tiny DtoH of top-K shortlist + z vectors.
	if err := g.syncActiveStream("dflash2 sync"); err != nil {
		return nil, err
	}
	if err := cudaErr("dflash2 read topV", g.d.dtoH(unsafe.Pointer(&g.topVHost[0]), g.dTopVals, uintptr(count*g.topK*4))); err != nil {
		return nil, err
	}
	if err := cudaErr("dflash2 read topI", g.d.dtoH(unsafe.Pointer(&g.topIHost[0]), g.dTopIDs, uintptr(count*g.topK*4))); err != nil {
		return nil, err
	}
	if g.rank > 0 {
		if err := cudaErr("dflash2 read z", g.d.dtoH(unsafe.Pointer(&g.zHost[0]), g.dZ, uintptr(count*g.rank*4))); err != nil {
			return nil, err
		}
	}

	// 7. Exact CPU rank-256 candidate selection (0 bytes VRAM for 207 MB codebooks).
	mult := outputMultiplier
	if mult == 0 {
		mult = 1
	}
	draft := make([]int, 0, count)
	prev := prevTok
	for pos := 0; pos < count; pos++ {
		bestID, bestScore := -1, float32(math.Inf(-1))
		var pred []float32
		var z []float32
		if g.rank > 0 && len(g.predBook) == g.vocab*g.rank && len(g.succBook) == g.vocab*g.rank {
			pred = g.predBook[prev*g.rank : (prev+1)*g.rank]
			z = g.zHost[pos*g.rank : (pos+1)*g.rank]
		}
		for j := 0; j < g.topK; j++ {
			id := int(g.topIHost[pos*g.topK+j])
			if id < 0 || id >= g.vocab {
				continue
			}
			s := g.topVHost[pos*g.topK+j] * mult
			if softcap > 0 {
				s = softcap * float32(math.Tanh(float64(s/softcap)))
			}
			if pred != nil {
				succ := g.succBook[id*g.rank : (id+1)*g.rank]
				for r := 0; r < g.rank; r++ {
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
	runtime.KeepAlive(qd32)
	return draft, nil
}

func (g *dflash2CUDAEngine) replaceDev(dst *uint64, oldBytes, newBytes int) error {
	if *dst != 0 && g.d.free != nil {
		_ = g.d.free(*dst)
		*dst = 0
		if g.gpuBytes >= uint64(oldBytes) {
			g.gpuBytes -= uint64(oldBytes)
		}
	}
	return g.allocDev(dst, newBytes)
}

func (g *dflash2CUDAEngine) EnableMultiSlot(maxSlots int) error {
	if g == nil || g.ops == nil {
		return fmt.Errorf("dflash2 cuda: engine closed")
	}
	if os.Getenv("EOS_DFLASH2_NO_MULTISLOT") == "1" {
		return fmt.Errorf("dflash2 cuda: multi-slot disabled by EOS_DFLASH2_NO_MULTISLOT=1")
	}
	if maxSlots < 1 {
		return fmt.Errorf("dflash2 cuda: maxSlots %d < 1", maxSlots)
	}
	if g.maxSlots == maxSlots && g.msOps != nil && len(g.slotCtxLen) == maxSlots {
		return nil
	}
	if err := g.syncActiveStream("dflash2 enable multislot sync"); err != nil {
		return err
	}

	// Check live free VRAM before reallocating KV rings & activations.
	oldSlots := max(1, g.maxSlots)
	oldCacheBytes := oldSlots * g.ctxWindow * g.kvDim * 2
	newCacheBytes := maxSlots * g.ctxWindow * g.kvDim * 2
	var extraBytes uint64
	if newCacheBytes > oldCacheBytes {
		extraBytes += uint64(len(g.layers)*2) * uint64(newCacheBytes-oldCacheBytes)
	}
	const msB = 16
	h, inter, qd, kvd := g.hidden, g.inter, g.qDim, g.kvDim
	if g.actBatchCap < msB {
		grow := uint64(msB - g.actBatchCap)
		perRow := uint64((3*h + g.convOutDim + h + 2*qd + 2*kvd + 2*inter + max(1, g.rank) + 2*g.lmBlocks*g.topK + 2*g.topK) * 4)
		extraBytes += grow * perRow
	}
	extraBytes += uint64((g.maxIngest*2 + msB*2 + h + msB*h) * 4)
	if g.d.memInfo != nil {
		var freeB, totalB uintptr
		if g.d.memInfo(&freeB, &totalB) == 0 {
			const safetyMargin = uint64(256 << 20)
			if uint64(freeB) < extraBytes+safetyMargin {
				return fmt.Errorf("dflash2 cuda: insufficient VRAM for %d slots (need %.1f MiB + 256 MiB margin, free %.1f MiB)",
					maxSlots, float64(extraBytes)/(1024*1024), float64(freeB)/(1024*1024))
			}
		}
	}

	if g.msOps == nil {
		msOps, err := compileDFlash2MultiSlotOps(g.d, g.smMajor, g.smMinor)
		if err != nil {
			return err
		}
		g.msOps = msOps
	}

	// Invalidate captured single-slot CUDA graphs because KV/activation pointers will move.
	for k, exec := range g.graphs {
		if exec != 0 && g.d.graphExecDest != nil {
			_ = g.d.graphExecDest(exec)
		}
		delete(g.graphs, k)
	}

	for li := range g.layers {
		if err := g.replaceDev(&g.layers[li].kCache, oldCacheBytes, newCacheBytes); err != nil {
			return err
		}
		if err := g.replaceDev(&g.layers[li].vCache, oldCacheBytes, newCacheBytes); err != nil {
			return err
		}
	}

	if g.actBatchCap < msB {
		B := g.actBatchCap
		for _, spec := range []struct {
			dst  *uint64
			oldN int
			newN int
		}{
			{&g.dBlockX, B * h * 4, msB * h * 4},
			{&g.dNormY, B * h * 4, msB * h * 4},
			{&g.dDelta, B * g.convOutDim * 4, msB * g.convOutDim * 4},
			{&g.dConvOut, B * h * 4, msB * h * 4},
			{&g.dKVIn, (B + 1) * h * 4, (msB + 1) * h * 4},
			{&g.dQ, B * qd * 4, msB * qd * 4},
			{&g.dK, (B + 1) * kvd * 4, (msB + 1) * kvd * 4},
			{&g.dV, (B + 1) * kvd * 4, (msB + 1) * kvd * 4},
			{&g.dAttn, B * qd * 4, msB * qd * 4},
			{&g.dO, B * h * 4, msB * h * 4},
			{&g.dGate, B * inter * 4, msB * inter * 4},
			{&g.dUp, B * inter * 4, msB * inter * 4},
			{&g.dDown, B * h * 4, msB * h * 4},
			{&g.dZ, max(1, g.rank) * B * 4, max(1, g.rank) * msB * 4},
			{&g.dTopS1Vals, B * g.lmBlocks * g.topK * 4, msB * g.lmBlocks * g.topK * 4},
			{&g.dTopS1IDs, B * g.lmBlocks * g.topK * 4, msB * g.lmBlocks * g.topK * 4},
			{&g.dTopVals, B * g.topK * 4, msB * g.topK * 4},
			{&g.dTopIDs, B * g.topK * 4, msB * g.topK * 4},
		} {
			if err := g.replaceDev(spec.dst, spec.oldN, spec.newN); err != nil {
				return err
			}
		}
		g.actBatchCap = msB
	}
	if g.dCtxMeta == 0 {
		if err := g.allocDev(&g.dCtxMeta, g.maxIngest*2*4); err != nil {
			return err
		}
	}
	if g.dDraftMeta == 0 {
		if err := g.allocDev(&g.dDraftMeta, msB*2*4); err != nil {
			return err
		}
	}
	if g.dMask == 0 {
		if err := g.allocDev(&g.dMask, h*4); err != nil {
			return err
		}
	}
	if g.dAnchors == 0 {
		if err := g.allocDev(&g.dAnchors, msB*h*4); err != nil {
			return err
		}
	}
	if len(g.blockHost) < msB*h {
		g.blockHost = make([]float32, msB*h)
	}
	if len(g.zHost) < max(1, g.rank)*msB {
		g.zHost = make([]float32, max(1, g.rank)*msB)
	}
	if len(g.topVHost) < msB*g.topK {
		g.topVHost = make([]float32, msB*g.topK)
	}
	if len(g.topIHost) < msB*g.topK {
		g.topIHost = make([]int32, msB*g.topK)
	}
	g.maxSlots = maxSlots
	g.slotCtxLen = make([]int, maxSlots)
	g.ctxLen = 0
	return nil
}

func (g *dflash2CUDAEngine) MaxSlots() int {
	if g == nil {
		return 0
	}
	if g.maxSlots <= 0 {
		return 1
	}
	return g.maxSlots
}

func (g *dflash2CUDAEngine) ResetSlotContext(slot int) {
	if g == nil || slot < 0 || slot >= g.MaxSlots() {
		return
	}
	if slot == 0 {
		g.ResetContext()
		return
	}
	_ = g.SyncPrestage()
	if slot < len(g.slotCtxLen) {
		g.slotCtxLen[slot] = 0
	}
}

func (g *dflash2CUDAEngine) TruncateSlotContext(slot, n int) {
	if g == nil || slot < 0 || slot >= g.MaxSlots() {
		return
	}
	if slot == 0 {
		g.TruncateContext(n)
		return
	}
	_ = g.SyncPrestage()
	if n < 0 {
		n = 0
	}
	if slot < len(g.slotCtxLen) && n < g.slotCtxLen[slot] {
		g.slotCtxLen[slot] = n
	}
}

func (g *dflash2CUDAEngine) SlotContextLen(slot int) int {
	if g == nil || slot < 0 || slot >= g.MaxSlots() {
		return 0
	}
	if slot == 0 {
		return g.ctxLen
	}
	if slot < len(g.slotCtxLen) {
		return g.slotCtxLen[slot]
	}
	return 0
}

func (g *dflash2CUDAEngine) SetMask(mask []float32) {
	if g == nil || g.ops == nil || len(mask) != g.hidden {
		return
	}
	if g.dMask == 0 {
		if err := g.allocDev(&g.dMask, g.hidden*4); err != nil {
			return
		}
	}
	if err := g.htoDF32(g.dMask, mask); err != nil {
		return
	}
	_ = g.syncActiveStream("dflash2 setMask sync")
	g.maskSet = true
}

func (g *dflash2CUDAEngine) CopySlotContext(dstSlot, srcSlot, prefixLen int) error {
	if g == nil || g.ops == nil {
		return fmt.Errorf("dflash2 cuda: engine closed")
	}
	if g.msOps == nil || len(g.slotCtxLen) == 0 {
		return fmt.Errorf("dflash2 cuda: multi-slot not enabled")
	}
	if srcSlot < 0 || srcSlot >= g.maxSlots || dstSlot < 0 || dstSlot >= g.maxSlots {
		return fmt.Errorf("dflash2 cuda: slot out of range (dst=%d src=%d max=%d)", dstSlot, srcSlot, g.maxSlots)
	}
	srcLen := g.SlotContextLen(srcSlot)
	if prefixLen < 0 || prefixLen > srcLen {
		return fmt.Errorf("dflash2 cuda: invalid prefixLen %d (srcLen=%d)", prefixLen, srcLen)
	}
	if dstSlot == srcSlot {
		g.TruncateSlotContext(dstSlot, prefixLen)
		return nil
	}
	if prefixLen == 0 {
		g.slotCtxLen[dstSlot] = 0
		if dstSlot == 0 {
			g.ctxLen = 0
		}
		return nil
	}
	active := min(prefixLen, g.ctxWindow)
	startPos := prefixLen - active
	if srcLen > g.ctxWindow && prefixLen < srcLen && startPos < srcLen-g.ctxWindow {
		return fmt.Errorf("dflash2 cuda: prefixLen %d already evicted from ring (srcLen=%d window=%d)", prefixLen, srcLen, g.ctxWindow)
	}
	startIdx := startPos % g.ctxWindow
	first := min(active, g.ctxWindow-startIdx)
	second := active - first

	rowBytes := uint64(g.kvDim * 2)
	slotStride := uint64(g.ctxWindow) * rowBytes
	srcBase := uint64(srcSlot) * slotStride
	dstBase := uint64(dstSlot) * slotStride
	st := g.activeStream()
	copySeg := func(dst, src uint64, n uintptr) error {
		if st != 0 && g.d.dtoDAsync != nil {
			return cudaErr("dflash2 copy slot async", g.d.dtoDAsync(dst, src, n, st))
		}
		if g.d.dtoD == nil {
			return fmt.Errorf("dflash2 cuda: cuMemcpyDtoD_v2 unavailable")
		}
		return cudaErr("dflash2 copy slot", g.d.dtoD(dst, src, n))
	}
	for li := range g.layers {
		kc := g.layers[li].kCache
		vc := g.layers[li].vCache
		if first > 0 {
			off := uint64(startIdx) * rowBytes
			n := uintptr(uint64(first) * rowBytes)
			if err := copySeg(dstBase+kc+off, srcBase+kc+off, n); err != nil {
				return err
			}
			if err := copySeg(dstBase+vc+off, srcBase+vc+off, n); err != nil {
				return err
			}
		}
		if second > 0 {
			n := uintptr(uint64(second) * rowBytes)
			if err := copySeg(dstBase+kc, srcBase+kc, n); err != nil {
				return err
			}
			if err := copySeg(dstBase+vc, srcBase+vc, n); err != nil {
				return err
			}
		}
	}
	if err := g.syncActiveStream("dflash2 copy slot sync"); err != nil {
		return err
	}
	g.slotCtxLen[dstSlot] = prefixLen
	if dstSlot == 0 {
		g.ctxLen = prefixLen
	}
	return nil
}

func (g *dflash2CUDAEngine) IngestSlotContext(slot int, tapsByRow [][][]float32) error {
	if g == nil || g.ops == nil {
		return fmt.Errorf("dflash2 cuda: engine closed")
	}
	if slot == 0 {
		if err := g.IngestContext(tapsByRow); err != nil {
			return err
		}
		if len(g.slotCtxLen) > 0 {
			g.slotCtxLen[0] = g.ctxLen
		}
		return nil
	}
	if g.msOps == nil || slot < 0 || slot >= g.maxSlots {
		return fmt.Errorf("dflash2 cuda: slot %d out of range [0,%d)", slot, g.MaxSlots())
	}
	if len(tapsByRow) == 0 {
		return nil
	}
	if len(tapsByRow) > g.ctxWindow {
		g.slotCtxLen[slot] += len(tapsByRow) - g.ctxWindow
		tapsByRow = tapsByRow[len(tapsByRow)-g.ctxWindow:]
	}
	slotOffBytes := uint64(slot) * uint64(g.ctxWindow) * uint64(g.kvDim) * 2
	nkv32, hd32, win32 := int32(g.nKV), int32(g.headDim), int32(g.ctxWindow)
	eps, theta := g.eps, g.theta
	for off := 0; off < len(tapsByRow); off += g.maxIngest {
		end := min(off+g.maxIngest, len(tapsByRow))
		nNew, err := g.projectContextRows(tapsByRow[off:end])
		if err != nil {
			return err
		}
		ctxStart32, nNew32 := int32(g.slotCtxLen[slot]), int32(nNew)
		for li := range g.layers {
			l := &g.layers[li]
			if err := g.launchNVFP4(l.k, g.dContext, g.dKNew, g.kvDim, g.hidden, nNew); err != nil {
				return err
			}
			if err := g.launchNVFP4(l.v, g.dContext, g.dVNew, g.kvDim, g.hidden, nNew); err != nil {
				return err
			}
			kc := l.kCache + slotOffBytes
			vc := l.vCache + slotOffBytes
			if err := g.launch(g.ops.kCacheF16, uint32(g.nKV), uint32(nNew), 1, 128,
				unsafe.Pointer(&g.dKNew), unsafe.Pointer(&g.dVNew), unsafe.Pointer(&l.kNorm),
				unsafe.Pointer(&kc), unsafe.Pointer(&vc),
				unsafe.Pointer(&nkv32), unsafe.Pointer(&hd32), unsafe.Pointer(&eps), unsafe.Pointer(&theta),
				unsafe.Pointer(&ctxStart32), unsafe.Pointer(&nNew32), unsafe.Pointer(&win32)); err != nil {
				return err
			}
		}
		g.slotCtxLen[slot] += nNew
	}
	return g.syncActiveStream("dflash2 ingest slot sync")
}

func (g *dflash2CUDAEngine) IngestSlotContextDevice(slot int, dTaps uint64, tapCapRows, startRow, nRows int) error {
	if g == nil || g.ops == nil {
		return fmt.Errorf("dflash2 cuda: engine closed")
	}
	if slot == 0 {
		if err := g.IngestContextDevice(dTaps, tapCapRows, startRow, nRows); err != nil {
			return err
		}
		if len(g.slotCtxLen) > 0 {
			g.slotCtxLen[0] = g.ctxLen
		}
		return nil
	}
	if g.msOps == nil || slot < 0 || slot >= g.maxSlots {
		return fmt.Errorf("dflash2 cuda: slot %d out of range [0,%d)", slot, g.MaxSlots())
	}
	if nRows <= 0 {
		return nil
	}
	if nRows > g.ctxWindow {
		skip := nRows - g.ctxWindow
		g.slotCtxLen[slot] += skip
		startRow += skip
		nRows = g.ctxWindow
	}
	slotOffBytes := uint64(slot) * uint64(g.ctxWindow) * uint64(g.kvDim) * 2
	nkv32, hd32, win32 := int32(g.nKV), int32(g.headDim), int32(g.ctxWindow)
	eps, theta := g.eps, g.theta
	for off := 0; off < nRows; off += g.maxIngest {
		chunk := min(g.maxIngest, nRows-off)
		nNew, err := g.projectContextDeviceWithBase(dTaps, tapCapRows, startRow+off, chunk, g.stageBases[0], false)
		if err != nil {
			return err
		}
		ctxStart32, nNew32 := int32(g.slotCtxLen[slot]), int32(nNew)
		for li := range g.layers {
			l := &g.layers[li]
			if err := g.launchNVFP4(l.k, g.dContext, g.dKNew, g.kvDim, g.hidden, nNew); err != nil {
				return err
			}
			if err := g.launchNVFP4(l.v, g.dContext, g.dVNew, g.kvDim, g.hidden, nNew); err != nil {
				return err
			}
			kc := l.kCache + slotOffBytes
			vc := l.vCache + slotOffBytes
			if err := g.launch(g.ops.kCacheF16, uint32(g.nKV), uint32(nNew), 1, 128,
				unsafe.Pointer(&g.dKNew), unsafe.Pointer(&g.dVNew), unsafe.Pointer(&l.kNorm),
				unsafe.Pointer(&kc), unsafe.Pointer(&vc),
				unsafe.Pointer(&nkv32), unsafe.Pointer(&hd32), unsafe.Pointer(&eps), unsafe.Pointer(&theta),
				unsafe.Pointer(&ctxStart32), unsafe.Pointer(&nNew32), unsafe.Pointer(&win32)); err != nil {
				return err
			}
		}
		g.slotCtxLen[slot] += nNew
	}
	return g.syncActiveStream("dflash2 ingest slot dev sync")
}

// IngestSlotsContextMeta appends heterogeneous (slot, ctxPos) rows using
// dflash_k_norm_rope_cache_f16_slots.
func (g *dflash2CUDAEngine) IngestSlotsContextMeta(slots, ctxPos []int, tapsByRow [][][]float32) error {
	if g == nil || g.ops == nil {
		return fmt.Errorf("dflash2 cuda: engine closed")
	}
	if g.msOps == nil || len(g.slotCtxLen) == 0 {
		return fmt.Errorf("dflash2 cuda: multi-slot not enabled")
	}
	n := len(tapsByRow)
	if n == 0 {
		return nil
	}
	if len(slots) != n || len(ctxPos) != n {
		return fmt.Errorf("dflash2 cuda: meta length mismatch slots=%d ctxPos=%d rows=%d", len(slots), len(ctxPos), n)
	}
	nkv32, hd32, win32 := int32(g.nKV), int32(g.headDim), int32(g.ctxWindow)
	eps, theta := g.eps, g.theta
	st := g.activeStream()
	for off := 0; off < n; off += g.maxIngest {
		end := min(off+g.maxIngest, n)
		chunk := end - off
		nNew, err := g.projectContextRows(tapsByRow[off:end])
		if err != nil {
			return err
		}
		meta := make([]uint32, chunk*2)
		for i := 0; i < chunk; i++ {
			s := slots[off+i]
			p := ctxPos[off+i]
			if s < 0 || s >= g.maxSlots || p < 0 {
				return fmt.Errorf("dflash2 cuda: invalid meta (slot=%d pos=%d)", s, p)
			}
			meta[2*i] = uint32(s)
			meta[2*i+1] = uint32(p)
		}
		if st != 0 && g.d.hasGraphs {
			if err := cudaErr("dflash2 ctxMeta htoD", g.d.htoDAsync(g.dCtxMeta, unsafe.Pointer(&meta[0]), uintptr(len(meta)*4), st)); err != nil {
				return err
			}
		} else if err := cudaErr("dflash2 ctxMeta htoD", g.d.htoD(g.dCtxMeta, unsafe.Pointer(&meta[0]), uintptr(len(meta)*4))); err != nil {
			return err
		}
		nNew32 := int32(nNew)
		for li := range g.layers {
			l := &g.layers[li]
			if err := g.launchNVFP4(l.k, g.dContext, g.dKNew, g.kvDim, g.hidden, nNew); err != nil {
				return err
			}
			if err := g.launchNVFP4(l.v, g.dContext, g.dVNew, g.kvDim, g.hidden, nNew); err != nil {
				return err
			}
			if err := g.launch(g.msOps.kCacheF16Slots, uint32(g.nKV), uint32(nNew), 1, 128,
				unsafe.Pointer(&g.dKNew), unsafe.Pointer(&g.dVNew), unsafe.Pointer(&l.kNorm),
				unsafe.Pointer(&l.kCache), unsafe.Pointer(&l.vCache), unsafe.Pointer(&g.dCtxMeta),
				unsafe.Pointer(&nkv32), unsafe.Pointer(&hd32), unsafe.Pointer(&eps), unsafe.Pointer(&theta),
				unsafe.Pointer(&nNew32), unsafe.Pointer(&win32)); err != nil {
				return err
			}
		}
		runtime.KeepAlive(meta)
		for i := 0; i < chunk; i++ {
			s := slots[off+i]
			p := ctxPos[off+i]
			if p+1 > g.slotCtxLen[s] {
				g.slotCtxLen[s] = p + 1
				if s == 0 {
					g.ctxLen = p + 1
				}
			}
		}
	}
	return g.syncActiveStream("dflash2 ingest slots meta sync")
}

func (g *dflash2CUDAEngine) draftBatchMultiSlotInner(slots []int, dAnchors uint64, hostAnchors []float32, prevToks []int, count int, outputMultiplier, softcap float32) ([][]int, error) {
	if g == nil || g.ops == nil {
		return nil, fmt.Errorf("dflash2 cuda: engine closed")
	}
	if os.Getenv("EOS_DFLASH2_NO_MULTISLOT") == "1" {
		return nil, fmt.Errorf("dflash2 cuda: multi-slot disabled by EOS_DFLASH2_NO_MULTISLOT=1")
	}
	if g.msOps == nil || len(g.slotCtxLen) == 0 {
		return nil, fmt.Errorf("dflash2 cuda: multi-slot not enabled")
	}
	if g.mode != "gpu" {
		return nil, fmt.Errorf("dflash2 cuda: multi-slot currently requires resident gpu mode (got %q)", g.mode)
	}
	numSlots := len(slots)
	if numSlots == 0 {
		return nil, nil
	}
	if len(prevToks) != numSlots {
		return nil, fmt.Errorf("dflash2 cuda: prevToks len %d != slots len %d", len(prevToks), numSlots)
	}
	if count <= 0 || count > g.maxBlock-1 {
		return nil, fmt.Errorf("dflash2 cuda: count %d out of range [1,%d]", count, g.maxBlock-1)
	}
	blk := count + 1
	B := numSlots * blk
	if B > 16 {
		return nil, fmt.Errorf("dflash2 cuda: total batch %d (%d*%d) exceeds max 16", B, numSlots, blk)
	}
	if !g.maskSet || g.dMask == 0 {
		return nil, fmt.Errorf("dflash2 cuda: mask not set (call SetMask first)")
	}
	draftMeta := make([]uint32, numSlots*2)
	for s, slot := range slots {
		if slot < 0 || slot >= g.maxSlots {
			return nil, fmt.Errorf("dflash2 cuda: slot %d out of range [0,%d)", slot, g.maxSlots)
		}
		if prevToks[s] < 0 || prevToks[s] >= g.vocab {
			return nil, fmt.Errorf("dflash2 cuda: prevTok %d out of range [0,%d)", prevToks[s], g.vocab)
		}
		draftMeta[2*s] = uint32(slot)
		draftMeta[2*s+1] = uint32(g.SlotContextLen(slot))
	}
	st := g.activeStream()
	if hostAnchors != nil {
		if err := g.htoDF32(g.dAnchors, hostAnchors); err != nil {
			return nil, err
		}
		dAnchors = g.dAnchors
	} else if dAnchors == 0 {
		return nil, fmt.Errorf("dflash2 cuda: nil dAnchors")
	}
	if st != 0 && g.d.hasGraphs {
		if err := cudaErr("dflash2 draftMeta htoD", g.d.htoDAsync(g.dDraftMeta, unsafe.Pointer(&draftMeta[0]), uintptr(len(draftMeta)*4), st)); err != nil {
			return nil, err
		}
	} else if err := cudaErr("dflash2 draftMeta htoD", g.d.htoD(g.dDraftMeta, unsafe.Pointer(&draftMeta[0]), uintptr(len(draftMeta)*4))); err != nil {
		return nil, err
	}

	h32, s32, blk32, c32 := int32(g.hidden), int32(numSlots), int32(blk), int32(count)
	b32 := int32(B)
	totalDraft := numSlots * count
	td32 := int32(totalDraft)
	nq32, nkv32, hd32 := int32(g.nQ), int32(g.nKV), int32(g.headDim)
	cg32, ck32, zero32, one32 := int32(g.convG), int32(g.convK), int32(0), int32(1)
	win32 := int32(g.ctxWindow)
	eps, theta := g.eps, g.theta
	bh32 := int32(B * g.hidden)
	bi32 := int32(B * g.inter)
	convOutDim32 := int32(g.convOutDim)

	// 1. Prepare dBlockX [S*blk, hidden].
	if err := g.launch(g.msOps.prepareBlockMulti, uint32((B*g.hidden+255)/256), 1, 1, 256,
		unsafe.Pointer(&dAnchors), unsafe.Pointer(&g.dMask), unsafe.Pointer(&g.dBlockX),
		unsafe.Pointer(&h32), unsafe.Pointer(&s32), unsafe.Pointer(&blk32)); err != nil {
		return nil, err
	}

	// 2. All layers with strictly isolated per-slot KV attention and dynamic conv.
	for li := range g.layers {
		l := &g.layers[li]
		if err := g.launch(g.ops.rmsnorm, uint32(B), 1, 1, 256,
			unsafe.Pointer(&g.dBlockX), unsafe.Pointer(&l.inputNorm), unsafe.Pointer(&g.dNormY),
			unsafe.Pointer(&h32), unsafe.Pointer(&eps), unsafe.Pointer(&b32)); err != nil {
			return nil, err
		}
		attnIn := g.dNormY
		if l.attnConvBase != 0 {
			if err := g.launch(g.ops.bf16, uint32((g.convOutDim+3)/4), 1, 1, 128,
				unsafe.Pointer(&l.attnConvProj.ptr), unsafe.Pointer(&g.dNormY), unsafe.Pointer(&g.dDelta),
				unsafe.Pointer(&convOutDim32), unsafe.Pointer(&h32), unsafe.Pointer(&b32)); err != nil {
				return nil, err
			}
			if err := g.launch(g.msOps.convSlots, uint32((B*g.hidden+127)/128), 1, 1, 128,
				unsafe.Pointer(&g.dNormY), unsafe.Pointer(&l.attnConvBase), unsafe.Pointer(&g.dDelta),
				unsafe.Pointer(&g.dConvOut), unsafe.Pointer(&h32), unsafe.Pointer(&cg32), unsafe.Pointer(&ck32),
				unsafe.Pointer(&zero32), unsafe.Pointer(&b32), unsafe.Pointer(&blk32)); err != nil {
				return nil, err
			}
			attnIn = g.dConvOut
		}
		if err := g.launchNVFP4(l.q, attnIn, g.dQ, g.qDim, g.hidden, B); err != nil {
			return nil, err
		}
		if err := g.launchNVFP4(l.k, attnIn, g.dK, g.kvDim, g.hidden, B); err != nil {
			return nil, err
		}
		if err := g.launchNVFP4(l.v, attnIn, g.dV, g.kvDim, g.hidden, B); err != nil {
			return nil, err
		}
		if err := g.launch(g.msOps.kNormRoPEBlkSlots, uint32(g.nKV), uint32(B), 1, 128,
			unsafe.Pointer(&g.dK), unsafe.Pointer(&l.kNorm), unsafe.Pointer(&g.dDraftMeta),
			unsafe.Pointer(&nkv32), unsafe.Pointer(&hd32), unsafe.Pointer(&eps), unsafe.Pointer(&theta),
			unsafe.Pointer(&blk32), unsafe.Pointer(&b32)); err != nil {
			return nil, err
		}
		if err := g.launch(g.msOps.attentionCtxSlots, uint32(g.nQ), uint32(B), 1, 128,
			unsafe.Pointer(&g.dQ), unsafe.Pointer(&l.kCache), unsafe.Pointer(&l.vCache),
			unsafe.Pointer(&g.dK), unsafe.Pointer(&g.dV), unsafe.Pointer(&l.qNorm), unsafe.Pointer(&g.dDraftMeta),
			unsafe.Pointer(&g.dAttn),
			unsafe.Pointer(&nq32), unsafe.Pointer(&nkv32), unsafe.Pointer(&hd32),
			unsafe.Pointer(&eps), unsafe.Pointer(&theta),
			unsafe.Pointer(&win32), unsafe.Pointer(&blk32), unsafe.Pointer(&b32)); err != nil {
			return nil, err
		}
		if err := g.launchNVFP4(l.o, g.dAttn, g.dO, g.hidden, g.qDim, B); err != nil {
			return nil, err
		}
		attnOut := g.dO
		if l.attnConvBase != 0 {
			if err := g.launch(g.msOps.convSlots, uint32((B*g.hidden+127)/128), 1, 1, 128,
				unsafe.Pointer(&g.dO), unsafe.Pointer(&l.attnConvBase), unsafe.Pointer(&g.dDelta),
				unsafe.Pointer(&g.dConvOut), unsafe.Pointer(&h32), unsafe.Pointer(&cg32), unsafe.Pointer(&ck32),
				unsafe.Pointer(&one32), unsafe.Pointer(&b32), unsafe.Pointer(&blk32)); err != nil {
				return nil, err
			}
			attnOut = g.dConvOut
		}
		if err := g.launch(g.ops.residual, uint32((B*g.hidden+127)/128), 1, 1, 128,
			unsafe.Pointer(&g.dBlockX), unsafe.Pointer(&attnOut), unsafe.Pointer(&bh32)); err != nil {
			return nil, err
		}

		if err := g.launch(g.ops.rmsnorm, uint32(B), 1, 1, 256,
			unsafe.Pointer(&g.dBlockX), unsafe.Pointer(&l.postNorm), unsafe.Pointer(&g.dNormY),
			unsafe.Pointer(&h32), unsafe.Pointer(&eps), unsafe.Pointer(&b32)); err != nil {
			return nil, err
		}
		mlpIn := g.dNormY
		if l.mlpConvBase != 0 {
			if err := g.launch(g.ops.bf16, uint32((g.convOutDim+3)/4), 1, 1, 128,
				unsafe.Pointer(&l.mlpConvProj.ptr), unsafe.Pointer(&g.dNormY), unsafe.Pointer(&g.dDelta),
				unsafe.Pointer(&convOutDim32), unsafe.Pointer(&h32), unsafe.Pointer(&b32)); err != nil {
				return nil, err
			}
			if err := g.launch(g.msOps.convSlots, uint32((B*g.hidden+127)/128), 1, 1, 128,
				unsafe.Pointer(&g.dNormY), unsafe.Pointer(&l.mlpConvBase), unsafe.Pointer(&g.dDelta),
				unsafe.Pointer(&g.dConvOut), unsafe.Pointer(&h32), unsafe.Pointer(&cg32), unsafe.Pointer(&ck32),
				unsafe.Pointer(&zero32), unsafe.Pointer(&b32), unsafe.Pointer(&blk32)); err != nil {
				return nil, err
			}
			mlpIn = g.dConvOut
		}
		if err := g.launchNVFP4(l.gate, mlpIn, g.dGate, g.inter, g.hidden, B); err != nil {
			return nil, err
		}
		if err := g.launchNVFP4(l.up, mlpIn, g.dUp, g.inter, g.hidden, B); err != nil {
			return nil, err
		}
		if err := g.launch(g.ops.swiglu, uint32((B*g.inter+127)/128), 1, 1, 128,
			unsafe.Pointer(&g.dGate), unsafe.Pointer(&g.dUp), unsafe.Pointer(&bi32)); err != nil {
			return nil, err
		}
		if err := g.launchNVFP4(l.down, g.dGate, g.dDown, g.hidden, g.inter, B); err != nil {
			return nil, err
		}
		mlpOut := g.dDown
		if l.mlpConvBase != 0 {
			if err := g.launch(g.msOps.convSlots, uint32((B*g.hidden+127)/128), 1, 1, 128,
				unsafe.Pointer(&g.dDown), unsafe.Pointer(&l.mlpConvBase), unsafe.Pointer(&g.dDelta),
				unsafe.Pointer(&g.dConvOut), unsafe.Pointer(&h32), unsafe.Pointer(&cg32), unsafe.Pointer(&ck32),
				unsafe.Pointer(&one32), unsafe.Pointer(&b32), unsafe.Pointer(&blk32)); err != nil {
				return nil, err
			}
			mlpOut = g.dConvOut
		}
		if err := g.launch(g.ops.residual, uint32((B*g.hidden+127)/128), 1, 1, 128,
			unsafe.Pointer(&g.dBlockX), unsafe.Pointer(&mlpOut), unsafe.Pointer(&bh32)); err != nil {
			return nil, err
		}
	}

	// 3. Compact draft-only rows [S*count, hidden] -> dO (skipping anchor row 0 of each slot).
	draftN := totalDraft * g.hidden
	if err := g.launch(g.msOps.gatherDraftRows, uint32((draftN+255)/256), 1, 1, 256,
		unsafe.Pointer(&g.dBlockX), unsafe.Pointer(&g.dO),
		unsafe.Pointer(&h32), unsafe.Pointer(&s32), unsafe.Pointer(&c32)); err != nil {
		return nil, err
	}

	// 4. Final norm -> dNormY.
	if g.normW != 0 {
		if err := g.launch(g.ops.rmsnorm, uint32(totalDraft), 1, 1, 256,
			unsafe.Pointer(&g.dO), unsafe.Pointer(&g.normW), unsafe.Pointer(&g.dNormY),
			unsafe.Pointer(&h32), unsafe.Pointer(&eps), unsafe.Pointer(&td32)); err != nil {
			return nil, err
		}
	} else {
		dn32 := int32(draftN)
		if err := g.launch(g.ops.copy, uint32((draftN+127)/128), 1, 1, 128,
			unsafe.Pointer(&g.dNormY), unsafe.Pointer(&g.dO), unsafe.Pointer(&dn32)); err != nil {
			return nil, err
		}
	}

	// 5. Hidden projection -> dZ [S*count, rank].
	if g.rank > 0 {
		r32 := int32(g.rank)
		if err := g.launch(g.ops.bf16, uint32((g.rank+3)/4), 1, 1, 128,
			unsafe.Pointer(&g.hiddenProj.ptr), unsafe.Pointer(&g.dNormY), unsafe.Pointer(&g.dZ),
			unsafe.Pointer(&r32), unsafe.Pointer(&h32), unsafe.Pointer(&td32)); err != nil {
			return nil, err
		}
	}

	// 6. ONE batched LM-head top-K over all S*count draft rows.
	v32, k32 := int32(g.vocab), int32(g.topK)
	lmS2 := g.lmDev.scale2
	lmGrid := g.lmBlocks
	topkKernel := g.ops.topk1
	if !g.forceFP32 && g.ops.smMajor >= 8 && g.ops.topk1A16 != 0 && totalDraft >= 2 && g.hidden%16 == 0 {
		topkKernel = g.ops.topk1A16
		lmGrid = min(g.lmBlocks, max(1, (g.vocab+63)/64))
	}
	nb32 := int32(lmGrid)
	if err := g.launch(topkKernel, uint32(lmGrid), 1, 1, 128,
		unsafe.Pointer(&g.lmDev.codes), unsafe.Pointer(&g.lmDev.scales), unsafe.Pointer(&lmS2),
		unsafe.Pointer(&g.dNormY), unsafe.Pointer(&g.dTopS1Vals), unsafe.Pointer(&g.dTopS1IDs),
		unsafe.Pointer(&v32), unsafe.Pointer(&h32), unsafe.Pointer(&td32), unsafe.Pointer(&k32)); err != nil {
		return nil, err
	}
	if err := g.launch(g.ops.topk2, uint32(totalDraft), 1, 1, 128,
		unsafe.Pointer(&g.dTopS1Vals), unsafe.Pointer(&g.dTopS1IDs),
		unsafe.Pointer(&g.dTopVals), unsafe.Pointer(&g.dTopIDs),
		unsafe.Pointer(&nb32), unsafe.Pointer(&td32), unsafe.Pointer(&k32)); err != nil {
		return nil, err
	}

	if err := g.syncActiveStream("dflash2 multislot sync"); err != nil {
		return nil, err
	}
	if err := cudaErr("dflash2 read topV", g.d.dtoH(unsafe.Pointer(&g.topVHost[0]), g.dTopVals, uintptr(totalDraft*g.topK*4))); err != nil {
		return nil, err
	}
	if err := cudaErr("dflash2 read topI", g.d.dtoH(unsafe.Pointer(&g.topIHost[0]), g.dTopIDs, uintptr(totalDraft*g.topK*4))); err != nil {
		return nil, err
	}
	if g.rank > 0 {
		if err := cudaErr("dflash2 read z", g.d.dtoH(unsafe.Pointer(&g.zHost[0]), g.dZ, uintptr(totalDraft*g.rank*4))); err != nil {
			return nil, err
		}
	}
	runtime.KeepAlive(draftMeta)

	out := make([][]int, numSlots)
	for s := 0; s < numSlots; s++ {
		out[s] = g.selectDraftTokensCPUAt(s*count, count, prevToks[s], outputMultiplier, softcap)
	}
	return out, nil
}

// DraftBatchMultiSlot runs S blocks of (count+1) rows (S*(count+1) <= 16) in one
// pass. dAnchors is a contiguous [len(slots), hidden] float32 device pointer.
func (g *dflash2CUDAEngine) DraftBatchMultiSlot(slots []int, dAnchors uint64, prevToks []int, count int, outputMultiplier, softcap float32) ([][]int, error) {
	return g.draftBatchMultiSlotInner(slots, dAnchors, nil, prevToks, count, outputMultiplier, softcap)
}

// DraftBatchMultiSlotHost runs multi-slot drafting from host anchor slices ([len(slots)][hidden]).
func (g *dflash2CUDAEngine) DraftBatchMultiSlotHost(slots []int, anchors [][]float32, prevToks []int, count int, outputMultiplier, softcap float32) ([][]int, error) {
	if g == nil || g.ops == nil {
		return nil, fmt.Errorf("dflash2 cuda: engine closed")
	}
	if len(anchors) != len(slots) {
		return nil, fmt.Errorf("dflash2 cuda: anchors len %d != slots len %d", len(anchors), len(slots))
	}
	flat := make([]float32, len(slots)*g.hidden)
	for s, a := range anchors {
		if len(a) != g.hidden {
			return nil, fmt.Errorf("dflash2 cuda: anchor[%d] len %d != %d", s, len(a), g.hidden)
		}
		copy(flat[s*g.hidden:(s+1)*g.hidden], a)
	}
	return g.draftBatchMultiSlotInner(slots, 0, flat, prevToks, count, outputMultiplier, softcap)
}

func (g *dflash2CUDAEngine) Mode() string {
	if g == nil {
		return ""
	}
	return g.mode
}

func (g *dflash2CUDAEngine) GPUBytes() uint64 {
	if g == nil {
		return 0
	}
	return g.gpuBytes
}

func (g *dflash2CUDAEngine) PinnedBytes() uint64 {
	if g == nil {
		return 0
	}
	return g.pinnedBytes
}

func (g *dflash2CUDAEngine) Close() {
	if g == nil {
		return
	}
	free := func(p *uint64) {
		if *p != 0 && g.d.free != nil {
			_ = g.d.free(*p)
			*p = 0
		}
	}
	freePin := func(st *dfCUDAHostLayer) {
		if st.pinned != nil && g.d.hostFree != nil {
			_ = g.d.hostFree(st.pinned)
			st.pinned = nil
		}
		st.heap = nil
	}
	g.destroyAsyncStage()
	for k, exec := range g.graphs {
		if exec != 0 && g.d.graphExecDest != nil {
			_ = g.d.graphExecDest(exec)
		}
		delete(g.graphs, k)
	}
	g.graphs = nil
	if g.ownsGraphStream && g.graphStream != 0 && g.d.streamDestroy != nil {
		_ = g.d.streamDestroy(g.graphStream)
	}
	g.graphStream = 0
	g.ownsGraphStream = false
	g.graphEnabled = false
	free(&g.dDraftState)
	free(&g.dCtxMeta)
	free(&g.dDraftMeta)
	free(&g.dMask)
	free(&g.dAnchors)
	if g.msOps != nil {
		g.msOps.close(g.d)
		g.msOps = nil
	}
	if g.graphOps != nil {
		g.graphOps.close(g.d)
		g.graphOps = nil
	}
	free(&g.fc.codes)
	free(&g.fc.scales)
	freePin(&g.fcStaged)
	free(&g.hiddenNorm)
	free(&g.normW)
	free(&g.hiddenProj.ptr)
	for i := range g.stageBases {
		if g.ownsStage[i] {
			free(&g.stageBases[i])
			g.ownsStage[i] = false
		} else {
			g.stageBases[i] = 0
		}
	}
	for i := range g.layers {
		l := &g.layers[i]
		free(&l.inputNorm)
		free(&l.postNorm)
		free(&l.qNorm)
		free(&l.kNorm)
		free(&l.attnConvBase)
		free(&l.mlpConvBase)
		free(&l.attnConvProj.ptr)
		free(&l.mlpConvProj.ptr)
		for _, w := range []*dfCUDAWeightNVFP4{&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down} {
			free(&w.codes)
			free(&w.scales)
		}
		free(&l.kCache)
		free(&l.vCache)
		freePin(&l.stagedAttn)
		freePin(&l.stagedMLP)
	}
	for _, p := range []*uint64{
		&g.dConcat, &g.dContext, &g.dKNew, &g.dVNew, &g.dBlockX, &g.dNormY, &g.dDelta, &g.dConvOut, &g.dKVIn,
		&g.dQ, &g.dK, &g.dV, &g.dAttn, &g.dO, &g.dGate, &g.dUp, &g.dDown, &g.dZ,
		&g.dTopS1Vals, &g.dTopS1IDs, &g.dTopVals, &g.dTopIDs,
	} {
		free(p)
	}
	if g.ops != nil {
		g.ops.close(g.d)
		g.ops = nil
	}
	g.gpuBytes = 0
	g.pinnedBytes = 0
}
