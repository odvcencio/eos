//go:build linux && (amd64 || arm64)

package nrc

import (
	"fmt"
	"math"
	"os"
	"runtime"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

const (
	nrcCUDASuccess  = 0
	nrcNVRTCSuccess = 0
	nrcMaxTrainBlks = 64
)

const nrcCUDASource = `
static __device__ __forceinline__ float nrc_gelu_tanh(float x) {
    const double c = 0.7978845608028654;
    double xf = (double)x;
    double u = c * (xf + 0.044715 * xf * xf * xf);
    if (u > 15.0) u = 15.0;
    else if (u < -15.0) u = -15.0;
    return (float)(0.5 * xf * (1.0 + tanh(u)));
}

static __device__ __forceinline__ float nrc_hidden_act(float x, int useGELU) {
    if (!useGELU) return x > 0.0f ? x : 0.0f;
    return nrc_gelu_tanh(x);
}

static __device__ __forceinline__ float nrc_hidden_act_deriv(float x, int useGELU) {
    if (!useGELU) return x > 0.0f ? 1.0f : 0.0f;
    const double c = 0.7978845608028654;
    const double k = 0.044715;
    double xf = (double)x;
    double u = c * (xf + k * xf * xf * xf);
    if (u > 15.0) return 1.0f;
    if (u < -15.0) return 0.0f;
    double th = tanh(u);
    double sech2 = 1.0 - th * th;
    double du = c * (1.0 + 3.0 * k * xf * xf);
    return (float)(0.5 * (1.0 + th) + 0.5 * xf * sech2 * du);
}

static __device__ __forceinline__ float nrc_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return (float)exp((double)x);
    return (float)log1p(exp((double)x));
}

static __device__ __forceinline__ float nrc_sigmoid(float x) {
    if (x >= 0.0f) {
        double e = exp((double)(-x));
        return (float)(1.0 / (1.0 + e));
    }
    double e = exp((double)x);
    return (float)(e / (1.0 + e));
}

// Fused inference kernel: zero intermediate DRAM round-trips.
// Each warp (32 threads) processes one ray at a time, keeping input and hidden
// activations entirely in shared memory (and registers for accumulators).
// Hidden weights are stored pre-transposed [in, out] for coalesced warp loads.
// Grid: ceil(n / 4), Block: 128 (4 warps).
extern "C" __global__ __launch_bounds__(128) void nrc_query_fused(
    const float* __restrict__ inputs,
    const float* __restrict__ weightsT,
    const float* __restrict__ outW,
    const float* __restrict__ outB,
    float* __restrict__ out,
    int n, int inDim, int h, int numLayers,
    int useGELU, int useSoftplus,
    int offW0, int offB0,
    int offW1, int offB1,
    int offW2, int offB2,
    int offW3, int offB3)
{
    __shared__ float sIn[4][48];
    __shared__ float sAct[4][64];

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int s = (int)blockIdx.x * 4 + warp;
    if (s >= n) return;

    const int offW[4] = {offW0, offW1, offW2, offW3};
    const int offB[4] = {offB0, offB1, offB2, offB3};

    // Load encoded input [48] into per-warp shared memory.
    const float* inRow = inputs + (size_t)s * 48;
    for (int k = lane; k < inDim; k += 32) {
        sIn[warp][k] = __ldg(inRow + k);
    }
    __syncwarp();

    const int o0 = lane;
    const int o1 = lane + 32;

    // Layer 0: inDim -> h
    {
        const float* wT = weightsT + offW[0];
        const float* b = weightsT + offB[0];
        float a0 = (o0 < h) ? __ldg(b + o0) : 0.0f;
        float a1 = (o1 < h) ? __ldg(b + o1) : 0.0f;
        for (int k = 0; k < inDim; ++k) {
            float xk = sIn[warp][k];
            const float* wRow = wT + k * h;
            if (o0 < h) a0 += __ldg(wRow + o0) * xk;
            if (o1 < h) a1 += __ldg(wRow + o1) * xk;
        }
        if (o0 < h) sAct[warp][o0] = nrc_hidden_act(a0, useGELU);
        if (o1 < h) sAct[warp][o1] = nrc_hidden_act(a1, useGELU);
        __syncwarp();
    }

    // Hidden layers 1..numLayers-1: h -> h (all in shared memory!)
    for (int l = 1; l < numLayers; ++l) {
        const float* wT = weightsT + offW[l];
        const float* b = weightsT + offB[l];
        float a0 = (o0 < h) ? __ldg(b + o0) : 0.0f;
        float a1 = (o1 < h) ? __ldg(b + o1) : 0.0f;
        for (int k = 0; k < h; ++k) {
            float xk = sAct[warp][k];
            const float* wRow = wT + k * h;
            if (o0 < h) a0 += __ldg(wRow + o0) * xk;
            if (o1 < h) a1 += __ldg(wRow + o1) * xk;
        }
        __syncwarp();
        if (o0 < h) sAct[warp][o0] = nrc_hidden_act(a0, useGELU);
        if (o1 < h) sAct[warp][o1] = nrc_hidden_act(a1, useGELU);
        __syncwarp();
    }

    // Output layer: h -> 3 with warp shuffle reduction.
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
    for (int k = lane; k < h; k += 32) {
        float xk = sAct[warp][k];
        c0 += __ldg(outW + 0 * h + k) * xk;
        c1 += __ldg(outW + 1 * h + k) * xk;
        c2 += __ldg(outW + 2 * h + k) * xk;
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        c0 += __shfl_down_sync(0xffffffffu, c0, offset);
        c1 += __shfl_down_sync(0xffffffffu, c1, offset);
        c2 += __shfl_down_sync(0xffffffffu, c2, offset);
    }
    if (lane == 0) {
        c0 += __ldg(outB + 0);
        c1 += __ldg(outB + 1);
        c2 += __ldg(outB + 2);
        float* oPtr = out + (size_t)s * 3;
        if (useSoftplus) {
            oPtr[0] = nrc_softplus(c0);
            oPtr[1] = nrc_softplus(c1);
            oPtr[2] = nrc_softplus(c2);
        } else {
            oPtr[0] = c0 > 0.0f ? c0 : 0.0f;
            oPtr[1] = c1 > 0.0f ? c1 : 0.0f;
            oPtr[2] = c2 > 0.0f ? c2 : 0.0f;
        }
    }
}

// Ultra-fast fused inference kernel: each warp (32 threads) processes 8 rays
// simultaneously, reusing every loaded weight across all 8 rays (8x fewer
// weight loads, high ILP), while keeping ALL hidden activations in shared
// memory (zero intermediate DRAM round-trips!).
template<int RAYS>
static __device__ __forceinline__ void nrc_query_multiray_impl(
    const float* __restrict__ inputs,
    const float* __restrict__ weightsT,
    const float* __restrict__ outW,
    const float* __restrict__ outB,
    float* __restrict__ out,
    int n, int inDim, int h, int numLayers,
    int useGELU, int useSoftplus,
    int offW0, int offB0,
    int offW1, int offB1,
    int offW2, int offB2,
    int offW3, int offB3,
    float* sActBase)
{
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int baseRay = ((int)blockIdx.x * 4 + warp) * RAYS;
    if (baseRay >= n) return;
    const int validRays = (baseRay + RAYS <= n) ? RAYS : (n - baseRay);

    const int offW[4] = {offW0, offW1, offW2, offW3};
    const int offB[4] = {offB0, offB1, offB2, offB3};

    // sAct[RAYS][64] per warp: reuse for input [0..inDim-1] too (inDim <= 48 <= 64).
    float (*sAct)[64] = reinterpret_cast<float (*)[64]>(sActBase + warp * RAYS * 64);

    // Load encoded inputs cooperatively into shared memory.
    #pragma unroll
    for (int r = 0; r < RAYS; ++r) {
        if (r < validRays) {
            const float* inRow = inputs + (size_t)(baseRay + r) * 48;
            for (int k = lane; k < inDim; k += 32) {
                sAct[r][k] = __ldg(inRow + k);
            }
        }
    }
    __syncwarp();

    const int o0 = lane;
    const int o1 = lane + 32;
    const bool has0 = (o0 < h);
    const bool has1 = (o1 < h);

    // Layer 0: inDim -> h
    {
        const float* wT = weightsT + offW[0];
        const float* b = weightsT + offB[0];
        float b0 = has0 ? __ldg(b + o0) : 0.0f;
        float b1 = has1 ? __ldg(b + o1) : 0.0f;
        float a0[RAYS], a1[RAYS];
        #pragma unroll
        for (int r = 0; r < RAYS; ++r) { a0[r] = b0; a1[r] = b1; }
        for (int k = 0; k < inDim; ++k) {
            const float* wRow = wT + k * h;
            float w0 = has0 ? __ldg(wRow + o0) : 0.0f;
            float w1 = has1 ? __ldg(wRow + o1) : 0.0f;
            #pragma unroll
            for (int r = 0; r < RAYS; ++r) {
                float xk = sAct[r][k];
                a0[r] = fmaf(w0, xk, a0[r]);
                a1[r] = fmaf(w1, xk, a1[r]);
            }
        }
        __syncwarp();
        #pragma unroll
        for (int r = 0; r < RAYS; ++r) {
            if (has0) sAct[r][o0] = nrc_hidden_act(a0[r], useGELU);
            if (has1) sAct[r][o1] = nrc_hidden_act(a1[r], useGELU);
        }
        __syncwarp();
    }

    // Hidden layers 1..numLayers-1: h -> h (all in shared memory!)
    for (int l = 1; l < numLayers; ++l) {
        const float* wT = weightsT + offW[l];
        const float* b = weightsT + offB[l];
        float b0 = has0 ? __ldg(b + o0) : 0.0f;
        float b1 = has1 ? __ldg(b + o1) : 0.0f;
        float a0[RAYS], a1[RAYS];
        #pragma unroll
        for (int r = 0; r < RAYS; ++r) { a0[r] = b0; a1[r] = b1; }
        for (int k = 0; k < h; ++k) {
            const float* wRow = wT + k * h;
            float w0 = has0 ? __ldg(wRow + o0) : 0.0f;
            float w1 = has1 ? __ldg(wRow + o1) : 0.0f;
            #pragma unroll
            for (int r = 0; r < RAYS; ++r) {
                float xk = sAct[r][k];
                a0[r] = fmaf(w0, xk, a0[r]);
                a1[r] = fmaf(w1, xk, a1[r]);
            }
        }
        __syncwarp();
        #pragma unroll
        for (int r = 0; r < RAYS; ++r) {
            if (has0) sAct[r][o0] = nrc_hidden_act(a0[r], useGELU);
            if (has1) sAct[r][o1] = nrc_hidden_act(a1[r], useGELU);
        }
        __syncwarp();
    }

    // Output layer: h -> 3 via warp shuffle reduction.
    float wOut0[2] = {0.0f, 0.0f};
    float wOut1[2] = {0.0f, 0.0f};
    float wOut2[2] = {0.0f, 0.0f};
    if (lane < h) {
        wOut0[0] = __ldg(outW + 0 * h + lane);
        wOut1[0] = __ldg(outW + 1 * h + lane);
        wOut2[0] = __ldg(outW + 2 * h + lane);
    }
    if (lane + 32 < h) {
        wOut0[1] = __ldg(outW + 0 * h + lane + 32);
        wOut1[1] = __ldg(outW + 1 * h + lane + 32);
        wOut2[1] = __ldg(outW + 2 * h + lane + 32);
    }
    float ob0 = __ldg(outB + 0);
    float ob1 = __ldg(outB + 1);
    float ob2 = __ldg(outB + 2);
    #pragma unroll
    for (int r = 0; r < RAYS; ++r) {
        if (r >= validRays) break;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
        if (lane < h) {
            float xk = sAct[r][lane];
            c0 = fmaf(wOut0[0], xk, c0);
            c1 = fmaf(wOut1[0], xk, c1);
            c2 = fmaf(wOut2[0], xk, c2);
        }
        if (lane + 32 < h) {
            float xk = sAct[r][lane + 32];
            c0 = fmaf(wOut0[1], xk, c0);
            c1 = fmaf(wOut1[1], xk, c1);
            c2 = fmaf(wOut2[1], xk, c2);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            c0 += __shfl_down_sync(0xffffffffu, c0, offset);
            c1 += __shfl_down_sync(0xffffffffu, c1, offset);
            c2 += __shfl_down_sync(0xffffffffu, c2, offset);
        }
        if (lane == 0) {
            c0 += ob0; c1 += ob1; c2 += ob2;
            float* oPtr = out + (size_t)(baseRay + r) * 3;
            if (useSoftplus) {
                oPtr[0] = nrc_softplus(c0);
                oPtr[1] = nrc_softplus(c1);
                oPtr[2] = nrc_softplus(c2);
            } else {
                oPtr[0] = c0 > 0.0f ? c0 : 0.0f;
                oPtr[1] = c1 > 0.0f ? c1 : 0.0f;
                oPtr[2] = c2 > 0.0f ? c2 : 0.0f;
            }
        }
    }
}

// 4 warps x 8 rays/warp = 32 rays/block, 16 KB shared memory.
extern "C" __global__ __launch_bounds__(128) void nrc_query_fused_8w(
    const float* __restrict__ inputs,
    const float* __restrict__ weightsT,
    const float* __restrict__ outW,
    const float* __restrict__ outB,
    float* __restrict__ out,
    int n, int inDim, int h, int numLayers,
    int useGELU, int useSoftplus,
    int offW0, int offB0,
    int offW1, int offB1,
    int offW2, int offB2,
    int offW3, int offB3)
{
    __shared__ float sAct[4 * 8 * 64];
    nrc_query_multiray_impl<8>(
        inputs, weightsT, outW, outB, out,
        n, inDim, h, numLayers, useGELU, useSoftplus,
        offW0, offB0, offW1, offB1, offW2, offB2, offW3, offB3,
        sAct);
}

// Contention-free fused forward+backward training kernel.
// Each block owns a private partialGrads[blockIdx.x * totalParams] slice,
// so NO floating-point atomics are needed. Activations & deltas stay in
// shared memory (zero DRAM round-trips for intermediates).
extern "C" __global__ __launch_bounds__(128) void nrc_train_bwd(
    const float* __restrict__ inputs,
    const float* __restrict__ targets,
    const float* __restrict__ weights,
    float* __restrict__ partialGrads,
    double* __restrict__ blockLosses,
    int n, int inDim, int h, int numLayers, int totalParams,
    int useGELU, int useSoftplus, float invScale,
    int offW0, int offB0,
    int offW1, int offB1,
    int offW2, int offB2,
    int offW3, int offB3,
    int offOutW, int offOutB)
{
    __shared__ float sPre[4][64];
    __shared__ float sAct[4][64];
    __shared__ float sD0[64];
    __shared__ float sD1[64];
    __shared__ float sDZ[64];
    __shared__ float sDOut[3];

    const int tid = (int)threadIdx.x;
    const int offW[4] = {offW0, offW1, offW2, offW3};
    const int offB[4] = {offB0, offB1, offB2, offB3};

    float* myGrads = partialGrads + (size_t)blockIdx.x * totalParams;
    for (int i = tid; i < totalParams; i += 128) {
        myGrads[i] = 0.0f;
    }
    __syncthreads();

    double localLoss = 0.0;

    for (int s = (int)blockIdx.x; s < n; s += (int)gridDim.x) {
        const float* inRow = inputs + (size_t)s * 48;
        const float* tgtRow = targets + (size_t)s * 3;

        // Forward pass caching pre-activations and activations in shared memory.
        for (int l = 0; l < numLayers; ++l) {
            const int prevDim = (l == 0) ? inDim : h;
            const float* prev = (l == 0) ? inRow : sAct[l - 1];
            const float* wL = weights + offW[l];
            const float* bL = weights + offB[l];
            if (tid < h) {
                float acc = bL[tid];
                const float* row = wL + tid * prevDim;
                for (int k = 0; k < prevDim; ++k) {
                    acc += row[k] * prev[k];
                }
                sPre[l][tid] = acc;
                sAct[l][tid] = nrc_hidden_act(acc, useGELU);
            }
            __syncthreads();
        }

        // Output layer forward + loss + output gradient.
        const float* lastAct = sAct[numLayers - 1];
        if (tid < 3) {
            const float* wRow = weights + offOutW + tid * h;
            float acc = weights[offOutB + tid];
            for (int k = 0; k < h; ++k) {
                acc += wRow[k] * lastAct[k];
            }
            float pred, dAct;
            if (useSoftplus) {
                pred = nrc_softplus(acc);
                dAct = nrc_sigmoid(acc);
            } else {
                pred = acc > 0.0f ? acc : 0.0f;
                dAct = acc > 0.0f ? 1.0f : 0.0f;
            }
            float tVal = tgtRow[tid] > 0.0f ? tgtRow[tid] : 0.0f;
            float diff = pred - tVal;
            localLoss += (double)(diff * diff);
            sDOut[tid] = diff * invScale * dAct;
        }
        __syncthreads();

        // Accumulate output layer gradients and backprop to last hidden layer.
        if (tid < 3) {
            myGrads[offOutB + tid] += sDOut[tid];
        }
        for (int idx = tid; idx < 3 * h; idx += 128) {
            int c = idx / h;
            int k = idx - c * h;
            myGrads[offOutW + idx] += sDOut[c] * lastAct[k];
        }
        if (tid < h) {
            float acc = 0.0f;
            for (int c = 0; c < 3; ++c) {
                acc += weights[offOutW + c * h + tid] * sDOut[c];
            }
            sD0[tid] = acc;
        }
        __syncthreads();

        float* dCurr = sD0;
        float* dPrev = sD1;
        for (int l = numLayers - 1; l >= 0; --l) {
            const int prevDim = (l == 0) ? inDim : h;
            const float* prev = (l == 0) ? inRow : sAct[l - 1];
            const float* wL = weights + offW[l];

            if (tid < h) {
                float dz = dCurr[tid] * nrc_hidden_act_deriv(sPre[l][tid], useGELU);
                sDZ[tid] = dz;
                myGrads[offB[l] + tid] += dz;
            }
            __syncthreads();

            const int wCount = h * prevDim;
            for (int idx = tid; idx < wCount; idx += 128) {
                int o = idx / prevDim;
                int k = idx - o * prevDim;
                myGrads[offW[l] + idx] += sDZ[o] * prev[k];
            }
            if (l > 0) {
                if (tid < h) {
                    float acc = 0.0f;
                    for (int o = 0; o < h; ++o) {
                        acc += wL[o * h + tid] * sDZ[o];
                    }
                    dPrev[tid] = acc;
                }
                __syncthreads();
                float* tmp = dCurr;
                dCurr = dPrev;
                dPrev = tmp;
            } else {
                __syncthreads();
            }
        }
    }

    // Reduce block loss across threads 0..2.
    __shared__ double sLoss[3];
    if (tid < 3) sLoss[tid] = localLoss;
    __syncthreads();
    if (tid == 0) {
        blockLosses[blockIdx.x] = sLoss[0] + sLoss[1] + sLoss[2];
    }
}

extern "C" __global__ __launch_bounds__(256) void nrc_adam_reduce_update(
    float* __restrict__ weights,
    const float* __restrict__ partialGrads,
    float* __restrict__ adamM,
    float* __restrict__ adamV,
    int totalParams, int numBlocks,
    float lr, float beta1, float beta2, float eps,
    float bc1, float bc2, float gradClip)
{
    const int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i >= totalParams) return;

    float g = 0.0f;
    for (int b = 0; b < numBlocks; ++b) {
        g += partialGrads[(size_t)b * totalParams + i];
    }
    if (g > gradClip) g = gradClip;
    else if (g < -gradClip) g = -gradClip;

    float m = beta1 * adamM[i] + (1.0f - beta1) * g;
    float v = beta2 * adamV[i] + (1.0f - beta2) * g * g;
    adamM[i] = m;
    adamV[i] = v;
    float mHat = m / bc1;
    float vHat = v / bc2;
    weights[i] -= lr * mHat / ((float)sqrt((double)vHat) + eps);
}
`

type nrcCUDADriver struct {
	lib       uintptr
	init      func(uint32) int32
	devGet    func(*int32, int32) int32
	devAttr   func(*int32, int32, int32) int32
	retain    func(*uintptr, int32) int32
	release   func(int32) int32
	push      func(uintptr) int32
	pop       func(*uintptr) int32
	alloc     func(*uint64, uintptr) int32
	free      func(uint64) int32
	upload    func(uint64, unsafe.Pointer, uintptr) int32
	download  func(unsafe.Pointer, uint64, uintptr) int32
	loadPTX   func(*uintptr, *byte) int32
	function  func(*uintptr, uintptr, string) int32
	unload    func(uintptr) int32
	launch    func(uintptr, uint32, uint32, uint32, uint32, uint32, uint32, uint32, uintptr, unsafe.Pointer, unsafe.Pointer) int32
	ctxSync   func() int32
}

type nrcNVRTC struct {
	lib            uintptr
	createProgram  func(*uintptr, string, string, int32, unsafe.Pointer, unsafe.Pointer) int32
	compileProgram func(uintptr, int32, unsafe.Pointer) int32
	getLogSize     func(uintptr, *uintptr) int32
	getLog         func(uintptr, *byte) int32
	getPTXSize     func(uintptr, *uintptr) int32
	getPTX         func(uintptr, *byte) int32
	destroyProgram func(*uintptr) int32
	getErrorString func(int32) string
}

var (
	nrcDrvOnce sync.Once
	nrcDrv     *nrcCUDADriver
	nrcDrvErr  error

	nrcNVRTCOnce sync.Once
	nrcNVRTCAPI  *nrcNVRTC
	nrcNVRTCErr  error
)

func loadNRCCUDADriver() (*nrcCUDADriver, error) {
	nrcDrvOnce.Do(func() {
		lib, err := purego.Dlopen("libcuda.so.1", purego.RTLD_NOW|purego.RTLD_LOCAL)
		if err != nil {
			nrcDrvErr = fmt.Errorf("nrc cuda: dlopen libcuda.so.1: %w", err)
			return
		}
		d := &nrcCUDADriver{lib: lib}
		for _, sym := range []struct {
			name string
			fn   any
		}{
			{"cuInit", &d.init},
			{"cuDeviceGet", &d.devGet},
			{"cuDeviceGetAttribute", &d.devAttr},
			{"cuDevicePrimaryCtxRetain", &d.retain},
			{"cuDevicePrimaryCtxRelease", &d.release},
			{"cuCtxPushCurrent_v2", &d.push},
			{"cuCtxPopCurrent_v2", &d.pop},
			{"cuMemAlloc_v2", &d.alloc},
			{"cuMemFree_v2", &d.free},
			{"cuMemcpyHtoD_v2", &d.upload},
			{"cuMemcpyDtoH_v2", &d.download},
			{"cuModuleLoadData", &d.loadPTX},
			{"cuModuleGetFunction", &d.function},
			{"cuModuleUnload", &d.unload},
			{"cuLaunchKernel", &d.launch},
			{"cuCtxSynchronize", &d.ctxSync},
		} {
			addr, err := purego.Dlsym(lib, sym.name)
			if err != nil {
				nrcDrvErr = fmt.Errorf("nrc cuda: dlsym %s: %w", sym.name, err)
				return
			}
			purego.RegisterFunc(sym.fn, addr)
		}
		if res := d.init(0); res != nrcCUDASuccess {
			nrcDrvErr = fmt.Errorf("nrc cuda: cuInit failed (%d)", res)
			return
		}
		nrcDrv = d
	})
	return nrcDrv, nrcDrvErr
}

func loadNRCNVRTC() (*nrcNVRTC, error) {
	nrcNVRTCOnce.Do(func() {
		candidates := []string{
			"libnvrtc.so",
			"libnvrtc.so.13",
			"libnvrtc.so.12",
			"/usr/local/cuda/lib64/libnvrtc.so",
			"/usr/local/cuda-13.0/targets/x86_64-linux/lib/libnvrtc.so",
		}
		var lib uintptr
		var lastErr error
		for _, c := range candidates {
			h, err := purego.Dlopen(c, purego.RTLD_NOW|purego.RTLD_LOCAL)
			if err == nil {
				lib = h
				break
			}
			lastErr = err
		}
		if lib == 0 {
			nrcNVRTCErr = fmt.Errorf("nrc cuda: load libnvrtc: %w", lastErr)
			return
		}
		a := &nrcNVRTC{lib: lib}
		for _, sym := range []struct {
			name string
			fn   any
		}{
			{"nvrtcCreateProgram", &a.createProgram},
			{"nvrtcCompileProgram", &a.compileProgram},
			{"nvrtcGetProgramLogSize", &a.getLogSize},
			{"nvrtcGetProgramLog", &a.getLog},
			{"nvrtcGetPTXSize", &a.getPTXSize},
			{"nvrtcGetPTX", &a.getPTX},
			{"nvrtcDestroyProgram", &a.destroyProgram},
			{"nvrtcGetErrorString", &a.getErrorString},
		} {
			addr, err := purego.Dlsym(lib, sym.name)
			if err != nil {
				nrcNVRTCErr = fmt.Errorf("nrc cuda: dlsym %s: %w", sym.name, err)
				return
			}
			purego.RegisterFunc(sym.fn, addr)
		}
		nrcNVRTCAPI = a
	})
	return nrcNVRTCAPI, nrcNVRTCErr
}

// CUDARunner holds resident pure-Go CUDA device buffers and compiled NVRTC
// kernels for NRC inference and online Adam training.
type CUDARunner struct {
	mu      sync.Mutex
	d       *nrcCUDADriver
	dev     int32
	ctx     uintptr
	mod     uintptr
	kQuery  uintptr
	kQuery8 uintptr
	kTrain  uintptr
	kAdam   uintptr

	dIn, dOut, dTgt        uint64
	dWT, dW, dAdamM, dAdamV uint64
	dPartialGrads          uint64
	dBlockLosses           uint64

	capIn, capOut, capTgt int
	capParams             int
	capPartial            int

	hostFlat    []float32
	hostWT      []float32
	hostLosses  []float64
	lastWeights *Weights
	lastStep    int
}

var (
	defaultNRCUDAMu sync.Mutex
	defaultNRCUDA   *CUDARunner
)

func getDefaultNRCCUDARunner() (*CUDARunner, error) {
	defaultNRCUDAMu.Lock()
	defer defaultNRCUDAMu.Unlock()
	if defaultNRCUDA != nil {
		return defaultNRCUDA, nil
	}
	r, err := NewCUDARunner(0)
	if err != nil {
		return nil, err
	}
	defaultNRCUDA = r
	return r, nil
}

// NewCUDARunner initializes a pure-Go CUDA NRC runner on the specified device.
func NewCUDARunner(device int) (*CUDARunner, error) {
	d, err := loadNRCCUDADriver()
	if err != nil {
		return nil, err
	}
	api, err := loadNRCNVRTC()
	if err != nil {
		return nil, err
	}
	var dev int32
	if res := d.devGet(&dev, int32(device)); res != nrcCUDASuccess {
		return nil, fmt.Errorf("nrc cuda: cuDeviceGet(%d) failed (%d)", device, res)
	}
	var smMajor, smMinor int32
	d.devAttr(&smMajor, 75, dev) // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
	d.devAttr(&smMinor, 76, dev) // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR

	var ctx uintptr
	if res := d.retain(&ctx, dev); res != nrcCUDASuccess {
		return nil, fmt.Errorf("nrc cuda: cuDevicePrimaryCtxRetain failed (%d)", res)
	}
	r := &CUDARunner{d: d, dev: dev, ctx: ctx, hostLosses: make([]float64, nrcMaxTrainBlks)}
	err = r.withCtx(func() error {
		ptx, err := compileNRCCUDAPTX(api, int(smMajor), int(smMinor))
		if err != nil {
			return err
		}
		if res := d.loadPTX(&r.mod, &ptx[0]); res != nrcCUDASuccess {
			return fmt.Errorf("nrc cuda: cuModuleLoadData failed (%d)", res)
		}
		runtime.KeepAlive(ptx)
		for _, k := range []struct {
			name string
			fn   *uintptr
		}{
			{"nrc_query_fused", &r.kQuery},
			{"nrc_query_fused_8w", &r.kQuery8},
			{"nrc_train_bwd", &r.kTrain},
			{"nrc_adam_reduce_update", &r.kAdam},
		} {
			if res := d.function(k.fn, r.mod, k.name); res != nrcCUDASuccess {
				return fmt.Errorf("nrc cuda: cuModuleGetFunction(%s) failed (%d)", k.name, res)
			}
		}
		return nil
	})
	if err != nil {
		_ = r.Close()
		return nil, err
	}
	return r, nil
}

func compileNRCCUDAPTX(api *nrcNVRTC, smMajor, smMinor int) ([]byte, error) {
	archs := []string{}
	if smMajor >= 7 {
		archs = append(archs, fmt.Sprintf("--gpu-architecture=compute_%d%d", smMajor, smMinor))
	}
	archs = append(archs, "--gpu-architecture=compute_80", "--gpu-architecture=compute_75")
	var lastErr error
	for _, archOpt := range archs {
		var prog uintptr
		if res := api.createProgram(&prog, nrcCUDASource, "eos_nrc_cuda.cu", 0, nil, nil); res != nrcNVRTCSuccess {
			return nil, fmt.Errorf("nvrtcCreateProgram: %s", api.getErrorString(res))
		}
		opts := []string{"--std=c++14", archOpt}
		cOpts := make([][]byte, len(opts))
		ptrs := make([]*byte, len(opts))
		for i, o := range opts {
			b := make([]byte, len(o)+1)
			copy(b, o)
			cOpts[i] = b
			ptrs[i] = &b[0]
		}
		res := api.compileProgram(prog, int32(len(ptrs)), unsafe.Pointer(&ptrs[0]))
		runtime.KeepAlive(cOpts)
		runtime.KeepAlive(ptrs)
		if res != nrcNVRTCSuccess {
			var logSize uintptr
			api.getLogSize(prog, &logSize)
			var logStr string
			if logSize > 1 {
				buf := make([]byte, logSize)
				api.getLog(prog, &buf[0])
				logStr = string(buf[:logSize-1])
			}
			api.destroyProgram(&prog)
			lastErr = fmt.Errorf("nvrtcCompileProgram(%s): %s\n%s", archOpt, api.getErrorString(res), logStr)
			continue
		}
		var ptxSize uintptr
		if res := api.getPTXSize(prog, &ptxSize); res != nrcNVRTCSuccess {
			api.destroyProgram(&prog)
			return nil, fmt.Errorf("nvrtcGetPTXSize: %s", api.getErrorString(res))
		}
		ptx := make([]byte, ptxSize+1)
		if res := api.getPTX(prog, &ptx[0]); res != nrcNVRTCSuccess {
			api.destroyProgram(&prog)
			return nil, fmt.Errorf("nvrtcGetPTX: %s", api.getErrorString(res))
		}
		api.destroyProgram(&prog)
		return ptx, nil
	}
	return nil, lastErr
}

func (r *CUDARunner) withCtx(fn func() error) error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if res := r.d.push(r.ctx); res != nrcCUDASuccess {
		return fmt.Errorf("nrc cuda: cuCtxPushCurrent failed (%d)", res)
	}
	defer func() {
		var prev uintptr
		_ = r.d.pop(&prev)
	}()
	return fn()
}

// Close releases all CUDA device allocations and module resources owned by r.
func (r *CUDARunner) Close() error {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.ctx == 0 {
		return nil
	}
	_ = r.withCtx(func() error {
		for _, p := range []*uint64{&r.dIn, &r.dOut, &r.dTgt, &r.dWT, &r.dW, &r.dAdamM, &r.dAdamV, &r.dPartialGrads, &r.dBlockLosses} {
			if *p != 0 {
				_ = r.d.free(*p)
				*p = 0
			}
		}
		if r.mod != 0 {
			_ = r.d.unload(r.mod)
			r.mod = 0
		}
		return nil
	})
	_ = r.d.release(r.dev)
	r.ctx = 0
	return nil
}

func (r *CUDARunner) ensureBuf(ptr *uint64, cap *int, elems int, elemBytes int) error {
	if elems <= *cap && *ptr != 0 {
		return nil
	}
	if *ptr != 0 {
		_ = r.d.free(*ptr)
		*ptr = 0
	}
	if res := r.d.alloc(ptr, uintptr(elems*elemBytes)); res != nrcCUDASuccess {
		return fmt.Errorf("nrc cuda: cuMemAlloc(%d bytes) failed (%d)", elems*elemBytes, res)
	}
	*cap = elems
	return nil
}

func packTransposedFlat(w *Weights, flat []float32, wt []float32, off WeightOffsets) {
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

// UploadWeights packs and uploads w (including transposed query weights) to GPU.
func (r *CUDARunner) UploadWeights(w *Weights) (WeightOffsets, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	flat, off, err := w.PackFlatWeights()
	if err != nil {
		return WeightOffsets{}, err
	}
	return off, r.withCtx(func() error {
		return r.uploadWeightsLocked(w, flat, off, false)
	})
}

func (r *CUDARunner) uploadWeightsLocked(w *Weights, flat []float32, off WeightOffsets, withAdam bool) error {
	total := len(flat)
	if err := r.ensureBuf(&r.dW, &r.capParams, total, 4); err != nil {
		return err
	}
	var wtCap int
	if r.dWT == 0 || cap(r.hostWT) < total {
		r.hostWT = make([]float32, total)
	} else {
		r.hostWT = r.hostWT[:total]
	}
	wtCap = total
	if err := r.ensureBuf(&r.dWT, &wtCap, total, 4); err != nil {
		return err
	}
	packTransposedFlat(w, flat, r.hostWT, off)
	if res := r.d.upload(r.dW, unsafe.Pointer(&flat[0]), uintptr(total*4)); res != nrcCUDASuccess {
		return fmt.Errorf("nrc cuda: upload weights failed (%d)", res)
	}
	if res := r.d.upload(r.dWT, unsafe.Pointer(&r.hostWT[0]), uintptr(total*4)); res != nrcCUDASuccess {
		return fmt.Errorf("nrc cuda: upload transposed weights failed (%d)", res)
	}
	if withAdam {
		if err := r.ensureBuf(&r.dAdamM, &wtCap, total, 4); err != nil {
			return err
		}
		if err := r.ensureBuf(&r.dAdamV, &wtCap, total, 4); err != nil {
			return err
		}
		if len(w.adamM) != total || len(w.adamV) != total {
			w.adamM = make([]float32, total)
			w.adamV = make([]float32, total)
			w.adamStep = 0
		}
		if res := r.d.upload(r.dAdamM, unsafe.Pointer(&w.adamM[0]), uintptr(total*4)); res != nrcCUDASuccess {
			return fmt.Errorf("nrc cuda: upload adamM failed (%d)", res)
		}
		if res := r.d.upload(r.dAdamV, unsafe.Pointer(&w.adamV[0]), uintptr(total*4)); res != nrcCUDASuccess {
			return fmt.Errorf("nrc cuda: upload adamV failed (%d)", res)
		}
	}
	r.lastWeights = w
	r.lastStep = w.adamStep
	return nil
}

// Query executes fused NRC inference on GPU with zero intermediate DRAM round-trips.
func (r *CUDARunner) Query(w *Weights, inputs [][48]float32, out [][3]float32) error {
	n := len(inputs)
	if n == 0 {
		return nil
	}
	flat, off, err := w.PackFlatWeights()
	if err != nil {
		return err
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.withCtx(func() error {
		if err := r.ensureBuf(&r.dIn, &r.capIn, n*48, 4); err != nil {
			return err
		}
		if err := r.ensureBuf(&r.dOut, &r.capOut, n*3, 4); err != nil {
			return err
		}
		if err := r.uploadWeightsLocked(w, flat, off, false); err != nil {
			return err
		}
		if res := r.d.upload(r.dIn, unsafe.Pointer(&inputs[0][0]), uintptr(n*48*4)); res != nrcCUDASuccess {
			return fmt.Errorf("nrc cuda: upload inputs failed (%d)", res)
		}
		return r.launchQueryLocked(w, off, n, out)
	})
}

// QueryResident runs fused inference using weights already uploaded via UploadWeights.
func (r *CUDARunner) QueryResident(w *Weights, off WeightOffsets, inputs [][48]float32, out [][3]float32) error {
	n := len(inputs)
	if n == 0 {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.withCtx(func() error {
		if err := r.ensureBuf(&r.dIn, &r.capIn, n*48, 4); err != nil {
			return err
		}
		if err := r.ensureBuf(&r.dOut, &r.capOut, n*3, 4); err != nil {
			return err
		}
		if res := r.d.upload(r.dIn, unsafe.Pointer(&inputs[0][0]), uintptr(n*48*4)); res != nrcCUDASuccess {
			return fmt.Errorf("nrc cuda: upload inputs failed (%d)", res)
		}
		return r.launchQueryLocked(w, off, n, out)
	})
}

func (r *CUDARunner) launchQueryLocked(w *Weights, off WeightOffsets, n int, out [][3]float32) error {
	inPtr := r.dIn
	wtPtr := r.dWT
	outWPtr := r.dWT + uint64(off.OutW)*4
	outBPtr := r.dWT + uint64(off.OutB)*4
	outPtr := r.dOut
	n32 := int32(n)
	inDim := int32(w.Config.InputDim)
	h := int32(w.Config.HiddenDim)
	nl := int32(w.Config.NumLayers)
	useGELU := int32(0)
	if w.Config.Activation == ActivationGELU {
		useGELU = 1
	}
	useSoftplus := int32(0)
	if w.Config.OutputAct != OutputActReLU {
		useSoftplus = 1
	}
	ow0, ob0 := int32(off.HiddenW[0]), int32(off.HiddenB[0])
	ow1, ob1 := int32(off.HiddenW[1]), int32(off.HiddenB[1])
	ow2, ob2 := int32(off.HiddenW[2]), int32(off.HiddenB[2])
	ow3, ob3 := int32(off.HiddenW[3]), int32(off.HiddenB[3])

	fn, gx, threads := r.kQuery, uint32((n+3)/4), uint32(128)
	if n >= 1024 {
		fn, gx, threads = r.kQuery8, uint32((n+31)/32), uint32(128)
	}
	params := []unsafe.Pointer{
		unsafe.Pointer(&inPtr), unsafe.Pointer(&wtPtr),
		unsafe.Pointer(&outWPtr), unsafe.Pointer(&outBPtr),
		unsafe.Pointer(&outPtr),
		unsafe.Pointer(&n32), unsafe.Pointer(&inDim), unsafe.Pointer(&h), unsafe.Pointer(&nl),
		unsafe.Pointer(&useGELU), unsafe.Pointer(&useSoftplus),
		unsafe.Pointer(&ow0), unsafe.Pointer(&ob0),
		unsafe.Pointer(&ow1), unsafe.Pointer(&ob1),
		unsafe.Pointer(&ow2), unsafe.Pointer(&ob2),
		unsafe.Pointer(&ow3), unsafe.Pointer(&ob3),
	}
	if res := r.d.launch(fn, gx, 1, 1, threads, 1, 1, 0, 0, unsafe.Pointer(&params[0]), nil); res != nrcCUDASuccess {
		return fmt.Errorf("nrc cuda: launch nrc_query_fused failed (%d)", res)
	}
	runtime.KeepAlive(params)
	if res := r.d.download(unsafe.Pointer(&out[0][0]), r.dOut, uintptr(n*3*4)); res != nrcCUDASuccess {
		return fmt.Errorf("nrc cuda: download output failed (%d)", res)
	}
	return nil
}

// OnlineTrainStep runs one exact online backpropagation + gradient-clipped Adam step
// on CUDA, syncing updated weights and Adam state back into w.
func (r *CUDARunner) OnlineTrainStep(w *Weights, inputs [][48]float32, targetRadiance [][3]float32, lr float32) (float32, error) {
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
	numBlocks := min(nrcMaxTrainBlks, max(1, (n+15)/16))

	r.mu.Lock()
	defer r.mu.Unlock()
	var loss float32
	err = r.withCtx(func() error {
		if err := r.ensureBuf(&r.dIn, &r.capIn, n*48, 4); err != nil {
			return err
		}
		if err := r.ensureBuf(&r.dTgt, &r.capTgt, n*3, 4); err != nil {
			return err
		}
		if err := r.ensureBuf(&r.dPartialGrads, &r.capPartial, numBlocks*totalParams, 4); err != nil {
			return err
		}
		if r.dBlockLosses == 0 {
			if res := r.d.alloc(&r.dBlockLosses, uintptr(nrcMaxTrainBlks*8)); res != nrcCUDASuccess {
				return fmt.Errorf("nrc cuda: alloc blockLosses failed (%d)", res)
			}
		}
		if err := r.uploadWeightsLocked(w, flat, off, true); err != nil {
			return err
		}
		if res := r.d.upload(r.dIn, unsafe.Pointer(&inputs[0][0]), uintptr(n*48*4)); res != nrcCUDASuccess {
			return fmt.Errorf("nrc cuda: upload train inputs failed (%d)", res)
		}
		if res := r.d.upload(r.dTgt, unsafe.Pointer(&targetRadiance[0][0]), uintptr(n*3*4)); res != nrcCUDASuccess {
			return fmt.Errorf("nrc cuda: upload train targets failed (%d)", res)
		}
		inPtr, tgtPtr, wPtr := r.dIn, r.dTgt, r.dW
		pgPtr, blPtr := r.dPartialGrads, r.dBlockLosses
		n32 := int32(n)
		inDim := int32(w.Config.InputDim)
		h := int32(w.Config.HiddenDim)
		nl := int32(w.Config.NumLayers)
		tp32 := int32(totalParams)
		useGELU := int32(0)
		if w.Config.Activation == ActivationGELU {
			useGELU = 1
		}
		useSoftplus := int32(0)
		if w.Config.OutputAct != OutputActReLU {
			useSoftplus = 1
		}
		invScale := float32(2.0 / float64(n*DefaultOutputDim))
		ow0, ob0 := int32(off.HiddenW[0]), int32(off.HiddenB[0])
		ow1, ob1 := int32(off.HiddenW[1]), int32(off.HiddenB[1])
		ow2, ob2 := int32(off.HiddenW[2]), int32(off.HiddenB[2])
		ow3, ob3 := int32(off.HiddenW[3]), int32(off.HiddenB[3])
		oOutW, oOutB := int32(off.OutW), int32(off.OutB)

		pTrain := []unsafe.Pointer{
			unsafe.Pointer(&inPtr), unsafe.Pointer(&tgtPtr), unsafe.Pointer(&wPtr),
			unsafe.Pointer(&pgPtr), unsafe.Pointer(&blPtr),
			unsafe.Pointer(&n32), unsafe.Pointer(&inDim), unsafe.Pointer(&h),
			unsafe.Pointer(&nl), unsafe.Pointer(&tp32),
			unsafe.Pointer(&useGELU), unsafe.Pointer(&useSoftplus), unsafe.Pointer(&invScale),
			unsafe.Pointer(&ow0), unsafe.Pointer(&ob0),
			unsafe.Pointer(&ow1), unsafe.Pointer(&ob1),
			unsafe.Pointer(&ow2), unsafe.Pointer(&ob2),
			unsafe.Pointer(&ow3), unsafe.Pointer(&ob3),
			unsafe.Pointer(&oOutW), unsafe.Pointer(&oOutB),
		}
		if res := r.d.launch(r.kTrain, uint32(numBlocks), 1, 1, 128, 1, 1, 0, 0, unsafe.Pointer(&pTrain[0]), nil); res != nrcCUDASuccess {
			return fmt.Errorf("nrc cuda: launch nrc_train_bwd failed (%d)", res)
		}
		runtime.KeepAlive(pTrain)

		nextStep := w.adamStep + 1
		bc1 := float32(1.0 - math.Pow(float64(DefaultAdamBeta1), float64(nextStep)))
		bc2 := float32(1.0 - math.Pow(float64(DefaultAdamBeta2), float64(nextStep)))
		nb32 := int32(numBlocks)
		b1, b2, eps := DefaultAdamBeta1, DefaultAdamBeta2, DefaultAdamEps
		amPtr, avPtr := r.dAdamM, r.dAdamV
		pAdam := []unsafe.Pointer{
			unsafe.Pointer(&wPtr), unsafe.Pointer(&pgPtr),
			unsafe.Pointer(&amPtr), unsafe.Pointer(&avPtr),
			unsafe.Pointer(&tp32), unsafe.Pointer(&nb32),
			unsafe.Pointer(&lr), unsafe.Pointer(&b1), unsafe.Pointer(&b2),
			unsafe.Pointer(&eps), unsafe.Pointer(&bc1), unsafe.Pointer(&bc2),
			unsafe.Pointer(&gradClip),
		}
		if res := r.d.launch(r.kAdam, uint32((totalParams+255)/256), 1, 1, 256, 1, 1, 0, 0, unsafe.Pointer(&pAdam[0]), nil); res != nrcCUDASuccess {
			return fmt.Errorf("nrc cuda: launch nrc_adam_reduce_update failed (%d)", res)
		}
		runtime.KeepAlive(pAdam)

		if res := r.d.download(unsafe.Pointer(&r.hostLosses[0]), r.dBlockLosses, uintptr(numBlocks*8)); res != nrcCUDASuccess {
			return fmt.Errorf("nrc cuda: download losses failed (%d)", res)
		}
		if res := r.d.download(unsafe.Pointer(&flat[0]), r.dW, uintptr(totalParams*4)); res != nrcCUDASuccess {
			return fmt.Errorf("nrc cuda: download weights failed (%d)", res)
		}
		if res := r.d.download(unsafe.Pointer(&w.adamM[0]), r.dAdamM, uintptr(totalParams*4)); res != nrcCUDASuccess {
			return fmt.Errorf("nrc cuda: download adamM failed (%d)", res)
		}
		if res := r.d.download(unsafe.Pointer(&w.adamV[0]), r.dAdamV, uintptr(totalParams*4)); res != nrcCUDASuccess {
			return fmt.Errorf("nrc cuda: download adamV failed (%d)", res)
		}
		var totalLoss float64
		for b := 0; b < numBlocks; b++ {
			totalLoss += r.hostLosses[b]
		}
		loss = float32(totalLoss / float64(n*DefaultOutputDim))
		w.adamStep = nextStep
		return w.UnpackFlatWeights(flat)
	})
	return loss, err
}

// QueryCUDA executes NRC inference on CUDA (pure-Go NVRTC), falling back to
// QueryCPU when EOS_NRC_NO_GPU=1 or CUDA is unavailable.
func QueryCUDA(w *Weights, inputs [][48]float32) ([][3]float32, error) {
	if w == nil || len(inputs) == 0 {
		return nil, nil
	}
	if os.Getenv("EOS_NRC_NO_GPU") == "1" {
		return QueryCPU(w, inputs), nil
	}
	r, err := getDefaultNRCCUDARunner()
	if err != nil {
		return QueryCPU(w, inputs), nil
	}
	out := make([][3]float32, len(inputs))
	if err := r.Query(w, inputs, out); err != nil {
		return nil, err
	}
	return out, nil
}

// OnlineTrainStepCUDA runs one online backpropagation + gradient-clipped Adam
// step on CUDA, falling back to OnlineTrainStepCPU when EOS_NRC_NO_GPU=1 or
// CUDA is unavailable.
func OnlineTrainStepCUDA(w *Weights, inputs [][48]float32, targetRadiance [][3]float32, lr float32) (float32, error) {
	if w == nil || len(inputs) == 0 || len(targetRadiance) != len(inputs) {
		return 0, nil
	}
	if os.Getenv("EOS_NRC_NO_GPU") == "1" {
		return OnlineTrainStepCPU(w, inputs, targetRadiance, lr), nil
	}
	r, err := getDefaultNRCCUDARunner()
	if err != nil {
		return OnlineTrainStepCPU(w, inputs, targetRadiance, lr), nil
	}
	return r.OnlineTrainStep(w, inputs, targetRadiance, lr)
}
