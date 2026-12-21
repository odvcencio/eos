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
