//go:build linux && cgo

package cuda

/*
#cgo CFLAGS: -I/usr/local/cuda/include -I${SRCDIR}
#include <cuda.h>
#include "eos_cuda_abi.h"

// eosNedoLaunch queues one kernel on the runtime stream and does not wait.
// kinds[i] selects pointers[i] (0) or ints[i] (1) as argument i. The NeDO
// engine waits once per pass, before it reads results back.
static CUresult eosNedoLaunch(EosCudaRuntime* rt, EosCudaKernel* kernel, unsigned int grid, unsigned int block,
	const int* kinds, CUdeviceptr* pointers, int* ints, int count) {
	void* args[16];
	if (count < 1 || count > 16) return CUDA_ERROR_INVALID_VALUE;
	for (int i = 0; i < count; i++) {
		args[i] = kinds[i] == 0 ? (void*)&pointers[i] : (void*)&ints[i];
	}
	CUresult res = cuCtxSetCurrent(rt->ctx);
	if (res != CUDA_SUCCESS) return res;
	return cuLaunchKernel(kernel->function, grid, 1, 1, block, 1, 1, 0, rt->stream, args, NULL);
}
*/
import "C"

import (
	"fmt"
	"math"
)

// nedoTrainKernelSource holds the row-wise kernels of the NeDO trunk
// (encoder, 1-ring aggregation, direction head) for training. The dense
// products run on cuBLAS; these kernels cover everything else. The math
// matches the CPU trainer (runtime/nedo/nedotrain) operation for operation.
const nedoTrainKernelSource = `
// x = gelu_tanh(x + bias), deriv = gelu_tanh'(x + bias). x is [rows x cols].
extern "C" __global__ void nedo_bias_gelu(float* x, const float* bias, float* deriv, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) return;
    float v = x[idx] + bias[idx % cols];
    float v2 = v * v;
    float t = tanhf(0.7978845608028654f * (v + 0.044715f * v * v2));
    x[idx] = 0.5f * v * (1.0f + t);
    deriv[idx] = 0.5f * (1.0f + t) + 0.5f * v * (1.0f - t * t) * 0.7978845608028654f * (1.0f + 3.0f * 0.044715f * v2);
}

// x += bias, broadcast over rows.
extern "C" __global__ void nedo_add_bias(float* x, const float* bias, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) return;
    x[idx] += bias[idx % cols];
}

// dst = src + bias, broadcast over rows.
extern "C" __global__ void nedo_copy_add_bias(float* dst, const float* src, const float* bias, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) return;
    dst[idx] = src[idx] + bias[idx % cols];
}

// x *= y, elementwise.
extern "C" __global__ void nedo_mul(float* x, const float* y, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    x[idx] *= y[idx];
}

// out[i] = mean of v over the CSR neighbours of row i (zero for degree 0).
extern "C" __global__ void nedo_csr_mean(const float* v, const int* rowPtr, const int* colIdx, float* out, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) return;
    int row = idx / cols;
    int c = idx - row * cols;
    int s = rowPtr[row];
    int e = rowPtr[row + 1];
    float acc = 0.0f;
    for (int k = s; k < e; k++) acc += v[colIdx[k] * cols + c];
    out[idx] = e > s ? acc * (1.0f / (float)(e - s)) : 0.0f;
}

// Backward of nedo_csr_mean for a symmetric graph:
// out[j] += sum over neighbours i of j of dm[i] / degree(i).
extern "C" __global__ void nedo_csr_scatter(const float* dm, const int* rowPtr, const int* colIdx, float* out, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) return;
    int row = idx / cols;
    int c = idx - row * cols;
    float acc = 0.0f;
    for (int k = rowPtr[row]; k < rowPtr[row + 1]; k++) {
        int i = colIdx[k];
        acc += dm[i * cols + c] * (1.0f / (float)(rowPtr[i + 1] - rowPtr[i]));
    }
    out[idx] += acc;
}

// out[row*(2*h) + c] = mean of v over the CSR neighbours of row and
// out[row*(2*h) + h + c] = v[row*h + c] - mean (the Laplacian input).
extern "C" __global__ void nedo_csr_mean_lap(const float* v, const int* rowPtr, const int* colIdx, float* out, int rows, int h) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * h) return;
    int row = idx / h;
    int c = idx - row * h;
    int s = rowPtr[row];
    int e = rowPtr[row + 1];
    float acc = 0.0f;
    for (int k = s; k < e; k++) acc += v[colIdx[k] * h + c];
    float mean = e > s ? acc * (1.0f / (float)(e - s)) : 0.0f;
    out[row * (2 * h) + c] = mean;
    out[row * (2 * h) + h + c] = v[row * h + c] - mean;
}

// Backward of nedo_csr_mean_lap for a symmetric graph: out[row*h + c] +=
// dIn[row*(2*h) + h + c] plus, for each neighbour i of row,
// (dIn[i*(2*h) + c] - dIn[i*(2*h) + h + c]) / degree(i).
extern "C" __global__ void nedo_csr_scatter_lap(const float* dIn, const int* rowPtr, const int* colIdx, float* out, int rows, int h) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * h) return;
    int row = idx / h;
    int c = idx - row * h;
    float acc = dIn[row * (2 * h) + h + c];
    for (int k = rowPtr[row]; k < rowPtr[row + 1]; k++) {
        int i = colIdx[k];
        int deg = rowPtr[i + 1] - rowPtr[i];
        if (deg > 0) acc += (dIn[i * (2 * h) + c] - dIn[i * (2 * h) + h + c]) * (1.0f / (float)deg);
    }
    out[row * h + c] += acc;
}

// Row LayerNorm with biased variance: xhat = (x - mean) / std,
// y = xhat * w + b, invstd[row] = 1 / std. One thread per row.
extern "C" __global__ void nedo_layernorm(const float* x, const float* w, const float* b, const float* eps,
    float* xhat, float* y, float* invstd, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const float* r = x + (size_t)row * cols;
    float sum = 0.0f;
    for (int c = 0; c < cols; c++) sum += r[c];
    float mean = sum / (float)cols;
    float var = 0.0f;
    for (int c = 0; c < cols; c++) { float d = r[c] - mean; var += d * d; }
    float inv = 1.0f / sqrtf(var / (float)cols + eps[0]);
    float* xh = xhat + (size_t)row * cols;
    float* yr = y + (size_t)row * cols;
    for (int c = 0; c < cols; c++) {
        float h = (r[c] - mean) * inv;
        xh[c] = h;
        yr[c] = h * w[c] + b[c];
    }
    invstd[row] = inv;
}

// LayerNorm backward in place: d holds dL/dy on entry and dL/dx on exit.
extern "C" __global__ void nedo_layernorm_bwd(float* d, const float* xhat, const float* w, const float* invstd, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float* dr = d + (size_t)row * cols;
    const float* xh = xhat + (size_t)row * cols;
    float m1 = 0.0f, m2 = 0.0f;
    for (int c = 0; c < cols; c++) { float g = dr[c] * w[c]; m1 += g; m2 += g * xh[c]; }
    m1 /= (float)cols;
    m2 /= (float)cols;
    float inv = invstd[row];
    for (int c = 0; c < cols; c++) dr[c] = inv * (dr[c] * w[c] - m1 - xh[c] * m2);
}

// Per-segment column sums of a (or of a*b when useB != 0):
// out[seg*outStride + outOffset + c] = sum over the rows of seg.
extern "C" __global__ void nedo_seg_colsum(const float* a, const float* b, const int* segStart, float* out,
    int segs, int cols, int useB, int outStride, int outOffset) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= segs * cols) return;
    int seg = idx / cols;
    int c = idx - seg * cols;
    double acc = 0.0;
    for (int row = segStart[seg]; row < segStart[seg + 1]; row++) {
        size_t at = (size_t)row * cols + c;
        acc += useB ? (double)a[at] * (double)b[at] : (double)a[at];
    }
    out[(size_t)seg * outStride + outOffset + c] = (float)acc;
}

// x[row] += add[rowSeg[row]], broadcast of one vector per segment.
extern "C" __global__ void nedo_add_seg(float* x, const float* add, const int* rowSeg, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) return;
    int row = idx / cols;
    x[idx] += add[rowSeg[row] * cols + (idx - row * cols)];
}

// --- NeDO v3 global-context kernels -------------------------------------
// Layout of one aggregation input row (aggIn wide, H = h):
//   [0:h]           neighbour mean over the CSR 1-ring
//   [h:2h]   (lap)  v[row] - neighbour mean
//   [globOff:globOff+h] (glob) gMean[seg(row)], the per-segment mean of v
// where globOff = lap ? 2*h : h. gMean is recomputed per aggregation layer
// in Forward and dGMean per layer in Backward (see the Go launch sites,
// which reuse e.vSum in Forward and e.dVBar in Backward for them, so no
// extra device allocation is needed). These kernels must compile cleanly
// as CUDA C++ with nvcc; only the entry points below are looked up.

// out[seg*h + c] = mean of v over the rows of seg, i.e.
// (sum over rows in [segStart[seg], segStart[seg+1]) of v[row*h + c]) /
// (segStart[seg+1] - segStart[seg]); 0 for an empty segment. Every output
// element is written, so out need not be zeroed first.
extern "C" __global__ void nedo_seg_colmean(const float* v, const int* segStart, float* out, int segs, int h) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= segs * h) return;
    int seg = idx / h;
    int c = idx - seg * h;
    double acc = 0.0;
    for (int row = segStart[seg]; row < segStart[seg + 1]; row++) {
        acc += (double)v[(size_t)row * h + c];
    }
    int n = segStart[seg + 1] - segStart[seg];
    out[(size_t)seg * h + c] = n > 0 ? (float)(acc / (double)n) : 0.0f;
}

// Generalised nedo_csr_mean_lap: additionally writes the global-context
// block out[row*aggIn + globOff + c] = gMean[rowSeg[row]*h + c] when glob
// is set. lap and glob are 0/1 flags, so this one kernel covers the H, 2H
// and 3H layouts (aggIn is the row stride of out).
extern "C" __global__ void nedo_csr_mean_lap_glob(const float* v, const int* rowPtr, const int* colIdx,
    const float* gMean, const int* rowSeg, float* out, int rows, int h, int lap, int glob, int aggIn) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * h) return;
    int row = idx / h;
    int c = idx - row * h;
    int s = rowPtr[row];
    int e = rowPtr[row + 1];
    float acc = 0.0f;
    for (int k = s; k < e; k++) acc += v[colIdx[k] * h + c];
    float mean = e > s ? acc * (1.0f / (float)(e - s)) : 0.0f;
    size_t base = (size_t)row * aggIn;
    out[base + c] = mean;
    if (lap != 0) out[base + h + c] = v[(size_t)row * h + c] - mean;
    if (glob != 0) {
        int globOff = lap != 0 ? 2 * h : h;
        out[base + globOff + c] = gMean[(size_t)rowSeg[row] * h + c];
    }
}

// Backward reduction of the global-context block:
// out[seg*h + c] = (sum over rows v in seg of dIn[v*aggIn + globOff + c])
// divided by the segment size (segStart[seg+1] - segStart[seg]); this is
// dL/d(gMean[seg]) broadcast-ready as dGMean.
extern "C" __global__ void nedo_reduce_glob_grad(const float* dIn, const int* segStart, float* out,
    int segs, int h, int aggIn, int globOff) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= segs * h) return;
    int seg = idx / h;
    int c = idx - seg * h;
    double acc = 0.0;
    for (int row = segStart[seg]; row < segStart[seg + 1]; row++) {
        acc += (double)dIn[(size_t)row * aggIn + globOff + c];
    }
    int n = segStart[seg + 1] - segStart[seg];
    out[(size_t)seg * h + c] = n > 0 ? (float)(acc / (double)n) : 0.0f;
}

// Generalised nedo_csr_scatter_lap: as nedo_csr_scatter_lap, plus when glob
// is set out[row*h + c] += dGMean[rowSeg[row]*h + c]. dGMean is produced by
// nedo_reduce_glob_grad from the global block of dIn.
extern "C" __global__ void nedo_csr_scatter_lap_glob(const float* dIn, const int* rowPtr, const int* colIdx,
    const float* dGMean, const int* rowSeg, float* out, int rows, int h, int lap, int glob, int aggIn) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * h) return;
    int row = idx / h;
    int c = idx - row * h;
    float acc = 0.0f;
    size_t base = (size_t)row * aggIn;
    if (lap != 0) acc += dIn[base + h + c];
    for (int k = rowPtr[row]; k < rowPtr[row + 1]; k++) {
        int i = colIdx[k];
        int deg = rowPtr[i + 1] - rowPtr[i];
        if (deg > 0) {
            float term = dIn[(size_t)i * aggIn + c];
            if (lap != 0) term -= dIn[(size_t)i * aggIn + h + c];
            acc += term * (1.0f / (float)deg);
        }
    }
    if (glob != 0) acc += dGMean[(size_t)rowSeg[row] * h + c];
    out[(size_t)row * h + c] += acc;
}

// --- NeDO v4 edge-weighted aggregation kernels ---------------------------
// Neighbour j of row i carries weight sqrt_diag[j] (from SetDiagH). The
// weighted mean of row i is (sum_j w_j * v[j]) / w_sum[i] when deg > 0 and
// w_sum[i] > 0, and v[i] itself otherwise (the fallback in model.go).
// w_inv[row] = 1 / w_sum[row] (0 on the fallback) is precomputed once per
// Forward by nedo_compute_w_inv and shared by every aggregation layer and
// by the backward transpose below. With useEdgeWeight == 0 both kernels
// below are bit-identical to nedo_csr_mean_lap_glob /
// nedo_csr_scatter_lap_glob.

// sqrtDiag[i] = sqrtf(fmaxf(diagH[i], 1e-8f)).
extern "C" __global__ void nedo_sqrt_diag(const float* diagH, float* sqrtDiag, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    sqrtDiag[idx] = sqrtf(fmaxf(diagH[idx], 1e-8f));
}

// wInv[row] = 1 / (sum of sqrt_diag[col] over the CSR neighbours col of
// row), or 0 when row has no neighbours or the weight sum is not positive.
// One thread per row.
extern "C" __global__ void nedo_compute_w_inv(const float* sqrtDiag, const int* rowPtr, const int* colIdx, float* wInv, int rows) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    int s = rowPtr[row];
    int e = rowPtr[row + 1];
    if (e <= s) { wInv[row] = 0.0f; return; }
    float wSum = 0.0f;
    for (int k = s; k < e; k++) wSum += sqrtDiag[colIdx[k]];
    wInv[row] = wSum > 0.0f ? 1.0f / wSum : 0.0f;
}

// Weighted nedo_csr_mean_lap_glob: out[base + c] is the sqrt_diag-weighted
// neighbour mean (v[row] on the wInv[row] == 0 fallback), out[base + h + c]
// the optional Laplacian v[row] - mean and out[base + globOff + c] the
// optional per-segment global mean (see nedo_csr_mean_lap_glob layout).
extern "C" __global__ void nedo_csr_mean_lap_glob_w(const float* v, const int* rowPtr, const int* colIdx,
    const float* gMean, const int* rowSeg, const float* sqrtDiag, const float* wInv, float* out,
    int rows, int h, int lap, int glob, int aggIn, int useEdgeWeight) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * h) return;
    int row = idx / h;
    int c = idx - row * h;
    int s = rowPtr[row];
    int e = rowPtr[row + 1];
    float mean;
    if (useEdgeWeight != 0) {
        float invW = wInv[row];
        if (invW != 0.0f) {
            float acc = 0.0f;
            for (int k = s; k < e; k++) {
                int j = colIdx[k];
                acc += sqrtDiag[j] * v[(size_t)j * h + c];
            }
            mean = acc * invW;
        } else {
            mean = v[(size_t)row * h + c];
        }
    } else {
        float acc = 0.0f;
        for (int k = s; k < e; k++) acc += v[(size_t)colIdx[k] * h + c];
        mean = e > s ? acc * (1.0f / (float)(e - s)) : 0.0f;
    }
    size_t base = (size_t)row * aggIn;
    out[base + c] = mean;
    if (lap != 0) out[base + h + c] = v[(size_t)row * h + c] - mean;
    if (glob != 0) {
        int globOff = lap != 0 ? 2 * h : h;
        out[base + globOff + c] = gMean[(size_t)rowSeg[row] * h + c];
    }
}

// Weighted nedo_csr_scatter_lap_glob: the exact transpose of the weighted
// mean for a symmetric CSR graph, computed row-wise with no atomics. For
// vertex row the neighbour i contributes sqrt_diag[row] * wInv[i] times
// (dMean[i] - dLap[i]) (or dMean[i] without the Laplacian block), because
// in the forward mean of i, v[row] carries weight sqrt_diag[row] /
// w_sum[i]. On the fallback (wInv[row] == 0) row's own mean is v[row], so
// the contribution is dMean[row] and neighbours of fallback vertices
// contribute 0 through their wInv == 0 factor -- exactly model.go.
extern "C" __global__ void nedo_csr_scatter_lap_glob_w(const float* dIn, const int* rowPtr, const int* colIdx,
    const float* dGMean, const int* rowSeg, const float* sqrtDiag, const float* wInv, float* out,
    int rows, int h, int lap, int glob, int aggIn, int useEdgeWeight) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * h) return;
    int row = idx / h;
    int c = idx - row * h;
    float acc = 0.0f;
    size_t base = (size_t)row * aggIn;
    if (useEdgeWeight != 0) {
        if (wInv[row] == 0.0f) {
            acc += dIn[base + c];
        } else {
            if (lap != 0) acc += dIn[base + h + c];
            float wRow = sqrtDiag[row];
            for (int k = rowPtr[row]; k < rowPtr[row + 1]; k++) {
                int i = colIdx[k];
                float term = dIn[(size_t)i * aggIn + c];
                if (lap != 0) term -= dIn[(size_t)i * aggIn + h + c];
                acc += wRow * wInv[i] * term;
            }
        }
    } else {
        if (lap != 0) acc += dIn[base + h + c];
        for (int k = rowPtr[row]; k < rowPtr[row + 1]; k++) {
            int i = colIdx[k];
            int deg = rowPtr[i + 1] - rowPtr[i];
            if (deg > 0) {
                float term = dIn[(size_t)i * aggIn + c];
                if (lap != 0) term -= dIn[(size_t)i * aggIn + h + c];
                acc += term * (1.0f / (float)deg);
            }
        }
    }
    if (glob != 0) acc += dGMean[(size_t)rowSeg[row] * h + c];
    out[(size_t)row * h + c] += acc;
}
`

const (
	nedoEncW1 = iota
	nedoEncB1
	nedoEncW2
	nedoEncB2
)

// Tensor offsets within one aggregation layer (the direction head has the
// same layout). The encoder tensors come first, then EffectiveAggLayers()
// aggregation layers, then the direction head.
const (
	nedoOffLNW = iota
	nedoOffLNB
	nedoOffW1
	nedoOffB1
	nedoOffW2
	nedoOffB2
)

const nedoTensorsPerAggLayer = 6

// nedoAggTensor returns the trunk tensor index of aggregation layer l's
// tensor at offset off (see nedoOff*).
func nedoAggTensor(l, off int) int {
	return 4 + l*nedoTensorsPerAggLayer + off
}

// nedoDirTensor returns the trunk tensor index of direction-head tensor off.
func nedoDirTensor(layers, off int) int {
	return 4 + layers*nedoTensorsPerAggLayer + off
}

type nedoKernels struct {
	biasGelu, addBias, copyAddBias, mul, csrMean, csrScatter, csrMeanLap, csrScatterLap, layerNorm, layerNormBwd, segColSum, addSeg *auxKernel
	// NeDO v3 global-context kernels (see nedoTrainKernelSource).
	segColMean, csrMeanLapGlob, reduceGlobGrad, csrScatterLapGlob *auxKernel
	// NeDO v4 edge-weighted aggregation kernels (see nedoTrainKernelSource).
	sqrtDiag, computeWInv, csrMeanLapGlobW, csrScatterLapGlobW *auxKernel
}

// nedoAggBuffers holds the saved activations of one aggregation layer.
type nedoAggBuffers struct {
	vIn, xhat, ln, inv, h, d C.CUdeviceptr
}

// NeDOTrainEngine runs the NeDO trunk (v1, v2, v3 or v4) forward and backward pass
// for a batch of meshes on one CUDA device. It is not safe for concurrent use.
type NeDOTrainEngine struct {
	cfg    NeDOTrainConfig
	rt     *deviceRuntime
	k      nedoKernels
	sizes  []int
	offs   []int // offset of each tensor inside one segment's gradient block
	params int   // trunk parameters per segment

	weights []C.CUdeviceptr
	aggs    []nedoAggBuffers
	eps     C.CUdeviceptr

	// NeDO v4 edge-weighted aggregation state. diagH/sqrtDiag are uploaded
	// by SetDiagH and persist across batches (grown on demand, freed in
	// Close); wInv is per-batch (recomputed in Forward, sized by ensure
	// like the other batch buffers). diagHCount == 0 disables weighting.
	diagH, sqrtDiag, wInv                   C.CUdeviceptr
	capDiagH, capSqrtDiag, capVerts         int // capacities of diagH, sqrtDiag and wInv (vertices)
	diagHCount                              int // valid diagH/sqrtDiag entries (0 = disabled)
	useEdgeWeight                           bool

	capRows, capNNZ, capSegs int
	rows, segs               int     // sizes of the batch held by the last Forward
	segStart32               []int32 // host copy of the segment starts
	rowSeg32                 []int32

	feat, encH, encD, v0, v1, vTmp           C.CUdeviceptr // [M x F], [M x H]...
	dirXhat, dirLN, dirInv, dirH, dirD, dOut C.CUdeviceptr
	gd, scratchA, wide                       C.CUdeviceptr
	rowPtr, colIdx, segStart, rowSeg         C.CUdeviceptr
	vSum, dVBar, grads                       C.CUdeviceptr
}

// NeDOTrainAvailable reports whether this build can create a NeDOTrainEngine.
// It does not probe for a device; NewNeDOTrainEngine does.
func NeDOTrainAvailable() bool { return true }

// Name identifies the engine in logs and reports.
func (e *NeDOTrainEngine) Name() string { return "eos-cuda" }

// NewNeDOTrainEngine creates the engine on the default CUDA device and
// compiles its kernels.
func NewNeDOTrainEngine(cfg NeDOTrainConfig) (*NeDOTrainEngine, error) {
	if cfg.LatentDim < 1 || cfg.InputDim < 1 || !(cfg.LayerNormEps > 0) {
		return nil, fmt.Errorf("cuda nedo train: invalid config %+v", cfg)
	}
	rt, err := newDeviceRuntime()
	if err != nil {
		return nil, fmt.Errorf("cuda nedo train: %w", err)
	}
	if rt == nil {
		return nil, fmt.Errorf("cuda nedo train: no CUDA device")
	}
	e := &NeDOTrainEngine{cfg: cfg, rt: rt, sizes: NeDOTrunkTensorSizes(cfg), useEdgeWeight: cfg.EdgeWeightAgg}
	e.weights = make([]C.CUdeviceptr, len(e.sizes))
	e.aggs = make([]nedoAggBuffers, cfg.EffectiveAggLayers())
	for _, n := range e.sizes {
		e.offs = append(e.offs, e.params)
		e.params += n
	}
	for _, kd := range []struct {
		dst   **auxKernel
		entry string
	}{
		{&e.k.biasGelu, "nedo_bias_gelu"}, {&e.k.addBias, "nedo_add_bias"}, {&e.k.copyAddBias, "nedo_copy_add_bias"},
		{&e.k.mul, "nedo_mul"}, {&e.k.csrMean, "nedo_csr_mean"}, {&e.k.csrScatter, "nedo_csr_scatter"},
		{&e.k.csrMeanLap, "nedo_csr_mean_lap"}, {&e.k.csrScatterLap, "nedo_csr_scatter_lap"},
		{&e.k.layerNorm, "nedo_layernorm"}, {&e.k.layerNormBwd, "nedo_layernorm_bwd"},
		{&e.k.segColSum, "nedo_seg_colsum"}, {&e.k.addSeg, "nedo_add_seg"},
		{&e.k.segColMean, "nedo_seg_colmean"}, {&e.k.csrMeanLapGlob, "nedo_csr_mean_lap_glob"},
		{&e.k.reduceGlobGrad, "nedo_reduce_glob_grad"}, {&e.k.csrScatterLapGlob, "nedo_csr_scatter_lap_glob"},
		{&e.k.sqrtDiag, "nedo_sqrt_diag"}, {&e.k.computeWInv, "nedo_compute_w_inv"},
		{&e.k.csrMeanLapGlobW, "nedo_csr_mean_lap_glob_w"}, {&e.k.csrScatterLapGlobW, "nedo_csr_scatter_lap_glob_w"},
	} {
		kernel, err := rt.compileAuxKernel(nedoTrainKernelSource, kd.entry)
		if err != nil {
			e.Close()
			return nil, fmt.Errorf("cuda nedo train: compile %s: %w", kd.entry, err)
		}
		*kd.dst = kernel
	}
	for i, n := range e.sizes {
		if e.weights[i], err = rt.allocFloat32(n); err != nil {
			e.Close()
			return nil, fmt.Errorf("cuda nedo train: alloc weights: %w", err)
		}
	}
	if e.eps, err = rt.uploadFloat32([]float32{cfg.LayerNormEps}); err != nil {
		e.Close()
		return nil, fmt.Errorf("cuda nedo train: %w", err)
	}
	return e, nil
}

// Params returns the number of trunk parameters, the size of one segment's
// gradient block.
func (e *NeDOTrainEngine) Params() int { return e.params }

// EffectiveLocalScaleMax returns the configured per-vertex local scale
// exponent bound (see NeDOTrainConfig.effectiveLocalScaleMax). The trunk
// kernels in this file emit the raw direction-head output, including the
// raw local-scale exponent when LocalScale is set; there is deliberately
// no hardcoded 2.0 clamp in the CUDA source. The clamp to
// [-EffectiveLocalScaleMax(), +EffectiveLocalScaleMax()] and its backward
// stay with the caller (nedotrain / runtime/nedo), which already receives
// the raw exponent in d and applies the bound there, so this accessor is
// the single point that forwards e.cfg.effectiveLocalScaleMax() instead
// of a literal.
func (e *NeDOTrainEngine) EffectiveLocalScaleMax() float32 {
	return e.cfg.effectiveLocalScaleMax()
}

// Close frees the device buffers, kernels and the CUDA runtime.
func (e *NeDOTrainEngine) Close() error {
	if e == nil || e.rt == nil {
		return nil
	}
	e.freeBatchBuffers()
	_ = e.rt.freeBuffer(e.diagH)
	e.diagH = 0
	_ = e.rt.freeBuffer(e.sqrtDiag)
	e.sqrtDiag = 0
	e.capDiagH, e.capSqrtDiag, e.diagHCount = 0, 0, 0
	for i := range e.weights {
		_ = e.rt.freeBuffer(e.weights[i])
		e.weights[i] = 0
	}
	_ = e.rt.freeBuffer(e.eps)
	for _, k := range []*auxKernel{e.k.biasGelu, e.k.addBias, e.k.copyAddBias, e.k.mul, e.k.csrMean, e.k.csrScatter, e.k.csrMeanLap, e.k.csrScatterLap,
		e.k.layerNorm, e.k.layerNormBwd, e.k.segColSum, e.k.addSeg,
		e.k.segColMean, e.k.csrMeanLapGlob, e.k.reduceGlobGrad, e.k.csrScatterLapGlob,
		e.k.sqrtDiag, e.k.computeWInv, e.k.csrMeanLapGlobW, e.k.csrScatterLapGlobW} {
		e.rt.destroyAuxKernel(k)
	}
	e.rt.close()
	e.rt = nil
	return nil
}

func (e *NeDOTrainEngine) batchBuffers() []*C.CUdeviceptr {
	ptrs := []*C.CUdeviceptr{
		&e.feat, &e.encH, &e.encD, &e.v0, &e.v1, &e.vTmp,
		&e.dirXhat, &e.dirLN, &e.dirInv, &e.dirH, &e.dirD, &e.dOut,
		&e.gd, &e.scratchA, &e.wide,
		&e.rowPtr, &e.colIdx, &e.segStart, &e.rowSeg,
		&e.vSum, &e.dVBar, &e.grads, &e.wInv,
	}
	for i := range e.aggs {
		ptrs = append(ptrs, &e.aggs[i].vIn, &e.aggs[i].xhat, &e.aggs[i].ln, &e.aggs[i].inv, &e.aggs[i].h, &e.aggs[i].d)
	}
	return ptrs
}

func (e *NeDOTrainEngine) freeBatchBuffers() {
	for _, p := range e.batchBuffers() {
		_ = e.rt.freeBuffer(*p)
		*p = 0
	}
	e.capRows, e.capNNZ, e.capSegs, e.capVerts = 0, 0, 0, 0
}

// ensure grows the batch buffers to hold rows vertices, nnz edges and segs
// meshes. Buffers only grow, with headroom, so steady-state steps allocate
// nothing.
func (e *NeDOTrainEngine) ensure(rows, nnz, segs int) error {
	if rows <= e.capRows && nnz <= e.capNNZ && segs <= e.capSegs {
		return nil
	}
	capRows := max(e.capRows, rows+rows/4)
	capNNZ := max(e.capNNZ, nnz+nnz/4)
	capSegs := max(e.capSegs, segs)
	e.freeBatchBuffers()
	h, f := e.cfg.LatentDim, e.cfg.InputDim
	aggIn := e.cfg.AggInputDim()
	dirOut := e.cfg.DirOutDim()
	if len(e.aggs) != e.cfg.EffectiveAggLayers() {
		e.aggs = make([]nedoAggBuffers, e.cfg.EffectiveAggLayers())
	}
	type floatBuf struct {
		dst *C.CUdeviceptr
		n   int
	}
	floats := []floatBuf{
		{&e.feat, capRows * f}, {&e.encH, capRows * h}, {&e.encD, capRows * h}, {&e.v0, capRows * h}, {&e.v1, capRows * h}, {&e.vTmp, capRows * h},
		{&e.dirXhat, capRows * h}, {&e.dirLN, capRows * h}, {&e.dirInv, capRows},
		{&e.dirH, capRows * h}, {&e.dirD, capRows * h}, {&e.dOut, capRows * dirOut},
		{&e.gd, capRows * dirOut}, {&e.scratchA, capRows * aggIn}, {&e.wide, capRows * 4 * h},
		{&e.wInv, capRows},
		{&e.vSum, capSegs * h}, {&e.dVBar, capSegs * h}, {&e.grads, capSegs * e.params},
	}
	for i := range e.aggs {
		act := &e.aggs[i]
		floats = append(floats,
			floatBuf{&act.vIn, capRows * aggIn}, floatBuf{&act.xhat, capRows * aggIn},
			floatBuf{&act.ln, capRows * aggIn}, floatBuf{&act.inv, capRows},
			floatBuf{&act.h, capRows * 4 * h}, floatBuf{&act.d, capRows * 4 * h},
		)
	}
	var err error
	for _, b := range floats {
		if *b.dst, err = e.rt.allocFloat32(b.n); err != nil {
			e.freeBatchBuffers()
			return fmt.Errorf("cuda nedo train: alloc %d floats: %w", b.n, err)
		}
	}
	ints := []struct {
		dst *C.CUdeviceptr
		n   int
	}{{&e.rowPtr, capRows + 1}, {&e.colIdx, max(capNNZ, 1)}, {&e.segStart, capSegs + 1}, {&e.rowSeg, capRows}}
	for _, b := range ints {
		if *b.dst, err = e.rt.allocInt32(b.n); err != nil {
			e.freeBatchBuffers()
			return fmt.Errorf("cuda nedo train: alloc %d ints: %w", b.n, err)
		}
	}
	e.capRows, e.capNNZ, e.capSegs, e.capVerts = capRows, capNNZ, capSegs, capRows
	return nil
}

// SetWeights uploads the trunk tensors (see NeDOTrunkTensorSizes).
func (e *NeDOTrainEngine) SetWeights(tensors [][]float32) error {
	if len(tensors) != len(e.sizes) {
		return fmt.Errorf("cuda nedo train: %d weight tensors, want %d", len(tensors), len(e.sizes))
	}
	for i, t := range tensors {
		if len(t) != e.sizes[i] {
			return fmt.Errorf("cuda nedo train: weight tensor %d has %d values, want %d", i, len(t), e.sizes[i])
		}
		if err := e.rt.copyFloat32ToBuffer(e.weights[i], t); err != nil {
			return fmt.Errorf("cuda nedo train: upload weights: %w", err)
		}
	}
	return nil
}

// SetDiagH uploads the per-vertex curvature diagonal for edge-weighted
// aggregation (NeDO v4) and computes sqrt_diag on the device. It stores
// len(diagH) in diagHCount: a zero length disables weighting (the caller
// falls back to the unweighted, weight-1 aggregation), and Forward uses
// the weighted kernels only when diagHCount covers the whole batch.
// The diagH/sqrtDiag buffers grow on demand and persist across batches;
// they are freed in Close.
func (e *NeDOTrainEngine) SetDiagH(diagH []float32) error {
	if e == nil || e.rt == nil {
		return fmt.Errorf("cuda nedo train: SetDiagH on an unavailable engine")
	}
	e.diagHCount = len(diagH)
	if len(diagH) == 0 {
		return nil
	}
	if e.k.sqrtDiag == nil {
		return fmt.Errorf("cuda nedo train: SetDiagH kernel unavailable")
	}
	grow := func(dst *C.CUdeviceptr, capDst *int, n int) error {
		if n <= *capDst {
			return nil
		}
		if *dst != 0 {
			_ = e.rt.freeBuffer(*dst)
			*dst = 0
			*capDst = 0
		}
		p, err := e.rt.allocFloat32(n)
		if err != nil {
			return err
		}
		*dst = p
		*capDst = n
		return nil
	}
	if err := grow(&e.diagH, &e.capDiagH, len(diagH)); err != nil {
		return fmt.Errorf("cuda nedo train: alloc diagH: %w", err)
	}
	if err := grow(&e.sqrtDiag, &e.capSqrtDiag, len(diagH)); err != nil {
		return fmt.Errorf("cuda nedo train: alloc sqrtDiag: %w", err)
	}
	// Synchronous H2D copy (cuMemcpyHtoD inside copyFloat32ToBuffer);
	// the zero-length case returned above, so 0 bytes is a no-op here.
	if err := e.rt.copyFloat32ToBuffer(e.diagH, diagH); err != nil {
		return fmt.Errorf("cuda nedo train: upload diagH: %w", err)
	}
	// sqrt_diag[i] = sqrtf(fmaxf(diag_h[i], 1e-8f)); queued on the runtime
	// stream, so the next Forward's kernels observe it in order.
	if err := e.launch(e.k.sqrtDiag, len(diagH), nedoPtr(e.diagH), nedoPtr(e.sqrtDiag), nedoInt(len(diagH))); err != nil {
		return fmt.Errorf("cuda nedo train: launch nedo_sqrt_diag: %w", err)
	}
	return nil
}

func nedoPtr(p C.CUdeviceptr) cudaTypedLaunchArg { return cudaPointerLaunchArg(p) }
func nedoInt(v int) cudaTypedLaunchArg           { return cudaIntLaunchArg(C.int(v)) }

// launch queues a kernel over n threads (one per element or per row) on the
// runtime stream. It does not wait: Forward and Backward synchronize once,
// before they download results.
func (e *NeDOTrainEngine) launch(k *auxKernel, n int, args ...cudaTypedLaunchArg) error {
	const block = 256
	var kinds [16]C.int
	var pointers [16]C.CUdeviceptr
	var ints [16]C.int
	if len(args) > len(kinds) {
		return fmt.Errorf("cuda nedo train: %d kernel arguments, limit %d", len(args), len(kinds))
	}
	for i, a := range args {
		kinds[i], pointers[i], ints[i] = a.kind, a.pointer, a.value
	}
	if res := C.eosNedoLaunch(e.rt.ptr, k.ptr, C.uint((n+block-1)/block), block,
		&kinds[0], &pointers[0], &ints[0], C.int(len(args))); res != C.CUDA_SUCCESS {
		return fmt.Errorf("cuda nedo train: cuLaunchKernel failed with CUDA error %d", int(res))
	}
	return nil
}

// gemm computes out = op(lhs) * op(rhs) (+ out when accumulate) on row-major
// matrices.
func (e *NeDOTrainEngine) gemm(lhs C.CUdeviceptr, lhsRows, lhsCols int, tLeft bool,
	rhs C.CUdeviceptr, rhsRows, rhsCols int, tRight bool, out C.CUdeviceptr, accumulate bool) error {
	var beta float32
	if accumulate {
		beta = 1
	}
	return e.rt.matMulCublasWithBetaNoSyncInts(lhs, rhs, out, lhsRows, lhsCols, rhsRows, rhsCols, tLeft, tRight, beta)
}

// rowsAt returns the device pointer of row `row` of a float32 matrix with
// cols columns.
func rowsAt(p C.CUdeviceptr, row, cols int) C.CUdeviceptr {
	return p + C.CUdeviceptr(uint64(row)*uint64(cols)*4)
}

// Forward runs the trunk on a batch: the vertices of all sampled meshes,
// concatenated. Segment s owns rows [segStart[s], segStart[s+1]). features is
// [M x F]; rowPtr [M+1] and colIdx (global row indices) are the CSR of the
// concatenated 1-ring graph, which must be symmetric.
//
// Forward writes the unscaled direction d [M x DirOutDim] and, per segment,
// the column sums of the final latent into vSum [B x H] (the caller divides
// by the segment size to get the scale head's input). The activations stay
// on the device for Backward.
func (e *NeDOTrainEngine) Forward(features []float32, segStart, rowPtr, colIdx []int32, d, vSum []float32) error {
	h, f := e.cfg.LatentDim, e.cfg.InputDim
	h4 := 4 * h
	aggIn := e.cfg.AggInputDim()
	layers := e.cfg.EffectiveAggLayers()
	dirOut := e.cfg.DirOutDim()
	// Not valid for Backward until this Forward completes.
	e.rows, e.segs = 0, 0
	segs := len(segStart) - 1
	if segs < 1 {
		return fmt.Errorf("cuda nedo train: batch has no segments")
	}
	rows := int(segStart[segs])
	if segStart[0] != 0 || rows < 1 || len(features) != rows*f || len(rowPtr) != rows+1 || len(d) != rows*dirOut || len(vSum) != segs*h {
		return fmt.Errorf("cuda nedo train: batch sizes do not match (rows %d, features %d, rowPtr %d, d %d, vSum %d)",
			rows, len(features), len(rowPtr), len(d), len(vSum))
	}
	// The kernels index elements with 32-bit ints; the widest matrix is
	// [rows x 4H].
	if rows > math.MaxInt32/h4 || rows > math.MaxInt32/max(f, 1) {
		return fmt.Errorf("cuda nedo train: batch of %d rows is too large (limit %d for H=%d)", rows, math.MaxInt32/h4, h)
	}
	if rowPtr[0] != 0 || int(rowPtr[rows]) != len(colIdx) {
		return fmt.Errorf("cuda nedo train: rowPtr spans [%d, %d] but colIdx has %d entries", rowPtr[0], rowPtr[rows], len(colIdx))
	}
	for r := 0; r < rows; r++ {
		if rowPtr[r] > rowPtr[r+1] {
			return fmt.Errorf("cuda nedo train: rowPtr decreases at row %d", r)
		}
	}
	for i, c := range colIdx {
		if c < 0 || int(c) >= rows {
			return fmt.Errorf("cuda nedo train: colIdx[%d] = %d is outside [0, %d)", i, c, rows)
		}
	}
	if err := e.ensure(rows, len(colIdx), segs); err != nil {
		return err
	}
	if cap(e.rowSeg32) < rows {
		e.rowSeg32 = make([]int32, rows+rows/4)
	}
	rowSeg := e.rowSeg32[:rows]
	for s := 0; s < segs; s++ {
		if segStart[s] >= segStart[s+1] {
			return fmt.Errorf("cuda nedo train: segment %d is empty", s)
		}
		for r := segStart[s]; r < segStart[s+1]; r++ {
			rowSeg[r] = int32(s)
		}
	}
	e.segStart32 = append(e.segStart32[:0], segStart...)
	rt := e.rt
	steps := []func() error{
		func() error { return rt.copyFloat32ToBuffer(e.feat, features) },
		func() error { return rt.copyInt32ToBuffer(e.rowPtr, rowPtr) },
		func() error {
			if len(colIdx) == 0 {
				return nil
			}
			return rt.copyInt32ToBuffer(e.colIdx, colIdx)
		},
		func() error { return rt.copyInt32ToBuffer(e.segStart, segStart) },
		func() error { return rt.copyInt32ToBuffer(e.rowSeg, rowSeg) },

		// Encoder: F -> H (gelu) -> H.
		func() error { return e.gemm(e.feat, rows, f, false, e.weights[nedoEncW1], h, f, true, e.encH, false) },
		func() error {
			return e.launch(e.k.biasGelu, rows*h, nedoPtr(e.encH), nedoPtr(e.weights[nedoEncB1]), nedoPtr(e.encD), nedoInt(rows), nedoInt(h))
		},
		func() error { return e.gemm(e.encH, rows, h, false, e.weights[nedoEncW2], h, h, true, e.v0, false) },
		func() error {
			return e.launch(e.k.addBias, rows*h, nedoPtr(e.v0), nedoPtr(e.weights[nedoEncB2]), nedoInt(rows), nedoInt(h))
		},
	}
	// Aggregation layers: 1-ring (Laplacian) input, LayerNorm over aggIn,
	// aggIn -> 4H (gelu) -> H, residual with ping-pong latents vCur/vNext.
	// Edge-weighted (v4) aggregation is active only when the engine was
	// configured for it and SetDiagH supplied a diagonal covering this
	// batch; then wInv is precomputed once for the whole batch (the graph
	// and sqrt_diag are fixed across layers) and reused by every layer
	// here and by Backward's transpose. Otherwise the unweighted kernels
	// below run unchanged.
	weighted := e.useEdgeWeight && e.diagHCount >= rows && e.wInv != 0 && e.sqrtDiag != 0
	if weighted {
		steps = append(steps, func() error {
			return e.launch(e.k.computeWInv, rows, nedoPtr(e.sqrtDiag), nedoPtr(e.rowPtr), nedoPtr(e.colIdx), nedoPtr(e.wInv), nedoInt(rows))
		})
	}
	vCur, vNext := e.v0, e.v1
	for l := 0; l < layers; l++ {
		act := &e.aggs[l]
		cur, next := vCur, vNext
		vIn, xhat, ln, inv, ah, ad := act.vIn, act.xhat, act.ln, act.inv, act.h, act.d
		lnW := e.weights[nedoAggTensor(l, nedoOffLNW)]
		lnB := e.weights[nedoAggTensor(l, nedoOffLNB)]
		aggW1 := e.weights[nedoAggTensor(l, nedoOffW1)]
		aggB1 := e.weights[nedoAggTensor(l, nedoOffB1)]
		aggW2 := e.weights[nedoAggTensor(l, nedoOffW2)]
		aggB2 := e.weights[nedoAggTensor(l, nedoOffB2)]
		if weighted {
			lap := 0
			if e.cfg.LaplacianAgg {
				lap = 1
			}
			glob := 0
			if e.cfg.GlobalContext {
				glob = 1
				steps = append(steps, func() error {
					return e.launch(e.k.segColMean, segs*h, nedoPtr(cur), nedoPtr(e.segStart), nedoPtr(e.vSum), nedoInt(segs), nedoInt(h))
				})
			}
			steps = append(steps, func() error {
				return e.launch(e.k.csrMeanLapGlobW, rows*h, nedoPtr(cur), nedoPtr(e.rowPtr), nedoPtr(e.colIdx),
					nedoPtr(e.vSum), nedoPtr(e.rowSeg), nedoPtr(e.sqrtDiag), nedoPtr(e.wInv), nedoPtr(vIn),
					nedoInt(rows), nedoInt(h), nedoInt(lap), nedoInt(glob), nedoInt(aggIn), nedoInt(1))
			})
		} else if e.cfg.GlobalContext {
			// v3 global context: gMean[seg] = per-segment mean of cur.
			// Buffer reuse: e.vSum ([capSegs x H]) is only written after
			// the aggregation loop, where the direction/scale step
			// stores the final-latent segment sums into it for download.
			// During the agg loop it is therefore free, so it holds this
			// layer's gMean with zero extra GPU allocation; the next
			// layer (or the final segment sum) overwrites it after the
			// mean kernel below has consumed it on the same stream.
			// Backward does not need gMean itself: it reads the saved
			// per-layer activations (act.ln/xhat/inv/h/d, notably act.ln
			// for the W1 weight gradient), not a recomputed agg input,
			// so only dGMean is needed there (see Backward).
			lap := 0
			if e.cfg.LaplacianAgg {
				lap = 1
			}
			steps = append(steps, func() error {
				return e.launch(e.k.segColMean, segs*h, nedoPtr(cur), nedoPtr(e.segStart), nedoPtr(e.vSum), nedoInt(segs), nedoInt(h))
			})
			steps = append(steps, func() error {
				return e.launch(e.k.csrMeanLapGlob, rows*h, nedoPtr(cur), nedoPtr(e.rowPtr), nedoPtr(e.colIdx),
					nedoPtr(e.vSum), nedoPtr(e.rowSeg), nedoPtr(vIn), nedoInt(rows), nedoInt(h), nedoInt(lap), nedoInt(1), nedoInt(aggIn))
			})
		} else if e.cfg.LaplacianAgg {
			steps = append(steps, func() error {
				return e.launch(e.k.csrMeanLap, rows*h, nedoPtr(cur), nedoPtr(e.rowPtr), nedoPtr(e.colIdx), nedoPtr(vIn), nedoInt(rows), nedoInt(h))
			})
		} else {
			steps = append(steps, func() error {
				return e.launch(e.k.csrMean, rows*h, nedoPtr(cur), nedoPtr(e.rowPtr), nedoPtr(e.colIdx), nedoPtr(vIn), nedoInt(rows), nedoInt(h))
			})
		}
		steps = append(steps,
			func() error {
				return e.launch(e.k.layerNorm, rows, nedoPtr(vIn), nedoPtr(lnW), nedoPtr(lnB),
					nedoPtr(e.eps), nedoPtr(xhat), nedoPtr(ln), nedoPtr(inv), nedoInt(rows), nedoInt(aggIn))
			},
			func() error { return e.gemm(ln, rows, aggIn, false, aggW1, h4, aggIn, true, ah, false) },
			func() error {
				return e.launch(e.k.biasGelu, rows*h4, nedoPtr(ah), nedoPtr(aggB1), nedoPtr(ad), nedoInt(rows), nedoInt(h4))
			},
			func() error {
				return e.launch(e.k.copyAddBias, rows*h, nedoPtr(next), nedoPtr(cur), nedoPtr(aggB2), nedoInt(rows), nedoInt(h))
			},
			func() error { return e.gemm(ah, rows, h4, false, aggW2, h, h4, true, next, true) },
		)
		vCur, vNext = next, cur
	}

	// Direction head: LayerNorm, H -> H (gelu) -> dirOut, on the final latent.
	dirIn := vCur
	steps = append(steps,
		func() error {
			return e.launch(e.k.layerNorm, rows, nedoPtr(dirIn), nedoPtr(e.weights[nedoDirTensor(layers, nedoOffLNW)]), nedoPtr(e.weights[nedoDirTensor(layers, nedoOffLNB)]),
				nedoPtr(e.eps), nedoPtr(e.dirXhat), nedoPtr(e.dirLN), nedoPtr(e.dirInv), nedoInt(rows), nedoInt(h))
		},
		func() error {
			return e.gemm(e.dirLN, rows, h, false, e.weights[nedoDirTensor(layers, nedoOffW1)], h, h, true, e.dirH, false)
		},
		func() error {
			return e.launch(e.k.biasGelu, rows*h, nedoPtr(e.dirH), nedoPtr(e.weights[nedoDirTensor(layers, nedoOffB1)]), nedoPtr(e.dirD), nedoInt(rows), nedoInt(h))
		},
		func() error {
			return e.gemm(e.dirH, rows, h, false, e.weights[nedoDirTensor(layers, nedoOffW2)], dirOut, h, true, e.dOut, false)
		},
		func() error {
			return e.launch(e.k.addBias, rows*dirOut, nedoPtr(e.dOut), nedoPtr(e.weights[nedoDirTensor(layers, nedoOffB2)]), nedoInt(rows), nedoInt(dirOut))
		},

		// Per-mesh latent sums for the scale head.
		func() error {
			return e.launch(e.k.segColSum, segs*h, nedoPtr(dirIn), nedoPtr(dirIn), nedoPtr(e.segStart), nedoPtr(e.vSum),
				nedoInt(segs), nedoInt(h), nedoInt(0), nedoInt(h), nedoInt(0))
		},
		rt.synchronize,
		func() error { return rt.downloadFloat32(d, e.dOut) },
		func() error { return rt.downloadFloat32(vSum, e.vSum) },
	)
	for _, step := range steps {
		if err := step(); err != nil {
			return fmt.Errorf("cuda nedo train forward: %w", err)
		}
	}
	e.rows, e.segs = rows, segs
	return nil
}

// Backward runs the trunk backward pass for the batch of the last Forward.
// gd is dL/dd [M x DirOutDim]. dVBar [B x H] is the gradient that the scale
// head sends to every row of its segment (already divided by the segment
// size). grads receives one gradient block per segment, [B x Params()],
// each block holding the trunk tensors in canonical order.
func (e *NeDOTrainEngine) Backward(gd, dVBar, grads []float32) error {
	h, f := e.cfg.LatentDim, e.cfg.InputDim
	h4 := 4 * h
	aggIn := e.cfg.AggInputDim()
	layers := e.cfg.EffectiveAggLayers()
	dirOut := e.cfg.DirOutDim()
	rows, segs := e.rows, e.segs
	if rows == 0 {
		return fmt.Errorf("cuda nedo train: Backward without a completed Forward")
	}
	if len(gd) != rows*dirOut || len(dVBar) != segs*h || len(grads) != segs*e.params {
		return fmt.Errorf("cuda nedo train: backward sizes do not match (gd %d, dVBar %d, grads %d)", len(gd), len(dVBar), len(grads))
	}
	rt := e.rt
	a, bb, wide := e.scratchA, e.vTmp, e.wide

	// colSum writes the per-segment column sums of x (times y when y != 0)
	// into tensor t of every segment's gradient block.
	colSum := func(x, y C.CUdeviceptr, cols, tensor int) func() error {
		return func() error {
			useB, second := 0, x
			if y != 0 {
				useB, second = 1, y
			}
			return e.launch(e.k.segColSum, segs*cols, nedoPtr(x), nedoPtr(second), nedoPtr(e.segStart), nedoPtr(e.grads),
				nedoInt(segs), nedoInt(cols), nedoInt(useB), nedoInt(e.params), nedoInt(e.offs[tensor]))
		}
	}
	// weightGrad writes dY^T X of every segment into tensor t of its block.
	weightGrad := func(dy C.CUdeviceptr, out int, x C.CUdeviceptr, in, tensor int) func() error {
		return func() error {
			seg := e.segStart32
			for s := 0; s < segs; s++ {
				r0, n := int(seg[s]), int(seg[s+1]-seg[s])
				dst := e.grads + C.CUdeviceptr(uint64(s*e.params+e.offs[tensor])*4)
				if err := e.gemm(rowsAt(dy, r0, out), n, out, true, rowsAt(x, r0, in), n, in, false, dst, false); err != nil {
					return err
				}
			}
			return nil
		}
	}
	mul := func(x, y C.CUdeviceptr, n int) func() error {
		return func() error { return e.launch(e.k.mul, n, nedoPtr(x), nedoPtr(y), nedoInt(n)) }
	}
	lnBwd := func(d, xhat C.CUdeviceptr, w int, inv C.CUdeviceptr, cols int) func() error {
		return func() error {
			return e.launch(e.k.layerNormBwd, rows, nedoPtr(d), nedoPtr(xhat), nedoPtr(e.weights[w]), nedoPtr(inv), nedoInt(rows), nedoInt(cols))
		}
	}

	steps := []func() error{
		func() error { return rt.copyFloat32ToBuffer(e.gd, gd) },
		func() error { return rt.copyFloat32ToBuffer(e.dVBar, dVBar) },
	}
	// Direction head: d = dirH W2^T + b2. bb becomes dL/d(final latent):
	// the direction head's share plus the scale head's per-segment share.
	{
		dirLNW := nedoDirTensor(layers, nedoOffLNW)
		dirLNB := nedoDirTensor(layers, nedoOffLNB)
		dirW1 := nedoDirTensor(layers, nedoOffW1)
		dirB1 := nedoDirTensor(layers, nedoOffB1)
		dirW2 := nedoDirTensor(layers, nedoOffW2)
		dirB2 := nedoDirTensor(layers, nedoOffB2)
		steps = append(steps,
			colSum(e.gd, 0, dirOut, dirB2),
			weightGrad(e.gd, dirOut, e.dirH, h, dirW2),
			func() error { return e.gemm(e.gd, rows, dirOut, false, e.weights[dirW2], dirOut, h, false, a, false) },
			mul(a, e.dirD, rows*h), // a = dL/d(dir pre-activation)
			colSum(a, 0, h, dirB1),
			weightGrad(a, h, e.dirLN, h, dirW1),
			func() error { return e.gemm(a, rows, h, false, e.weights[dirW1], h, h, false, bb, false) },
			colSum(bb, e.dirXhat, h, dirLNW),
			colSum(bb, 0, h, dirLNB),
			lnBwd(bb, e.dirXhat, dirLNW, e.dirInv, h),
			func() error { // bb += the scale head's share, per segment
				return e.launch(e.k.addSeg, rows*h, nedoPtr(bb), nedoPtr(e.dVBar), nedoPtr(e.rowSeg), nedoInt(rows), nedoInt(h))
			},
		)
	}

	// Aggregation backward, last layer first. At entry of each layer bb
	// holds dL/d(v_after_layer); the residual keeps it as the starting
	// dL/d(v_before_layer) and the scattered neighbour contribution is
	// added into bb in place, so bb then holds dL/d(v_before_layer) for
	// the previous layer (or the encoder, after layer 0).
	// Edge-weighted (v4) backward reuses the wInv/sqrtDiag computed for
	// the last Forward: nedo_csr_scatter_lap_glob_w is its exact symmetric
	// transpose (see the kernel comment). It is active under the same
	// condition as Forward.
	weighted := e.useEdgeWeight && e.diagHCount >= rows && e.wInv != 0 && e.sqrtDiag != 0
	for l := layers - 1; l >= 0; l-- {
		act := &e.aggs[l]
		lnW := nedoAggTensor(l, nedoOffLNW)
		lnB := nedoAggTensor(l, nedoOffLNB)
		aggW1 := nedoAggTensor(l, nedoOffW1)
		aggB1 := nedoAggTensor(l, nedoOffB1)
		aggW2 := nedoAggTensor(l, nedoOffW2)
		aggB2 := nedoAggTensor(l, nedoOffB2)
		actH, actD, actLN, actXhat, actInv := act.h, act.d, act.ln, act.xhat, act.inv
		steps = append(steps,
			colSum(bb, 0, h, aggB2),
			weightGrad(bb, h, actH, h4, aggW2),
			func() error { return e.gemm(bb, rows, h, false, e.weights[aggW2], h, h4, false, wide, false) },
			mul(wide, actD, rows*h4), // wide = dL/d(agg pre-activation)
			colSum(wide, 0, h4, aggB1),
			weightGrad(wide, h4, actLN, aggIn, aggW1),
			func() error { return e.gemm(wide, rows, h4, false, e.weights[aggW1], h4, aggIn, false, a, false) },
			colSum(a, actXhat, aggIn, lnW),
			colSum(a, 0, aggIn, lnB),
			lnBwd(a, actXhat, lnW, actInv, aggIn), // a = dL/d(agg input)
		)
		if weighted {
			lap := 0
			glob := 0
			globOff := h
			if e.cfg.LaplacianAgg {
				lap = 1
				globOff = 2 * h
			}
			if e.cfg.GlobalContext {
				glob = 1
				steps = append(steps, func() error { // dGMean[seg] = mean over seg of a[:, globOff:]
					return e.launch(e.k.reduceGlobGrad, segs*h, nedoPtr(a), nedoPtr(e.segStart), nedoPtr(e.dVBar),
						nedoInt(segs), nedoInt(h), nedoInt(aggIn), nedoInt(globOff))
				})
			}
			steps = append(steps, func() error { // bb = residual plus weighted scattered mean/Laplacian plus dGMean[seg(row)]
				return e.launch(e.k.csrScatterLapGlobW, rows*h, nedoPtr(a), nedoPtr(e.rowPtr), nedoPtr(e.colIdx),
					nedoPtr(e.dVBar), nedoPtr(e.rowSeg), nedoPtr(e.sqrtDiag), nedoPtr(e.wInv), nedoPtr(bb),
					nedoInt(rows), nedoInt(h), nedoInt(lap), nedoInt(glob), nedoInt(aggIn), nedoInt(1))
			})
		} else if e.cfg.GlobalContext {
			// v3 global context. Buffer reuse: e.dVBar ([capSegs x H])
			// holds the caller's per-segment scale-head gradient. Its
			// last use is the addSeg in the direction head above
			// (bb += dVBar[seg]); after that it is dead for the rest of
			// Backward (the next Backward re-uploads it). So it now
			// holds this layer's dGMean with zero extra GPU allocation,
			// overwritten by the next (earlier) layer after the scatter
			// below has consumed it on the same stream.
			// No agg input is recomputed here: the W1 weight gradient
			// above already used the saved act.ln, and `a` (after
			// lnBwd) is dL/d(agg input) for this layer.
			lap := 0
			globOff := h
			if e.cfg.LaplacianAgg {
				lap = 1
				globOff = 2 * h
			}
			steps = append(steps, func() error { // dGMean[seg] = mean over seg of a[:, globOff:]
				return e.launch(e.k.reduceGlobGrad, segs*h, nedoPtr(a), nedoPtr(e.segStart), nedoPtr(e.dVBar),
					nedoInt(segs), nedoInt(h), nedoInt(aggIn), nedoInt(globOff))
			})
			steps = append(steps, func() error { // bb = residual plus scattered mean/Laplacian plus dGMean[seg(row)]
				return e.launch(e.k.csrScatterLapGlob, rows*h, nedoPtr(a), nedoPtr(e.rowPtr), nedoPtr(e.colIdx),
					nedoPtr(e.dVBar), nedoPtr(e.rowSeg), nedoPtr(bb), nedoInt(rows), nedoInt(h), nedoInt(lap), nedoInt(1), nedoInt(aggIn))
			})
		} else if e.cfg.LaplacianAgg {
			steps = append(steps, func() error { // bb = residual share plus the scattered Laplacian
				return e.launch(e.k.csrScatterLap, rows*h, nedoPtr(a), nedoPtr(e.rowPtr), nedoPtr(e.colIdx), nedoPtr(bb), nedoInt(rows), nedoInt(h))
			})
		} else {
			steps = append(steps, func() error { // bb = residual share plus the scattered mean
				return e.launch(e.k.csrScatter, rows*h, nedoPtr(a), nedoPtr(e.rowPtr), nedoPtr(e.colIdx), nedoPtr(bb), nedoInt(rows), nedoInt(h))
			})
		}
	}

	// Encoder: v0 = encH W2^T + b2, encH = gelu(F W1^T + b1).
	steps = append(steps,
		colSum(bb, 0, h, nedoEncB2),
		weightGrad(bb, h, e.encH, h, nedoEncW2),
		func() error { return e.gemm(bb, rows, h, false, e.weights[nedoEncW2], h, h, false, a, false) },
		mul(a, e.encD, rows*h),
		colSum(a, 0, h, nedoEncB1),
		weightGrad(a, h, e.feat, f, nedoEncW1),
		rt.synchronize,
		func() error { return rt.downloadFloat32(grads, e.grads) },
	)
	for _, step := range steps {
		if err := step(); err != nil {
			return fmt.Errorf("cuda nedo train backward: %w", err)
		}
	}
	return nil
}
