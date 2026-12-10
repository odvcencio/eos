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

// nedoTrainKernelSource holds the row-wise kernels of the NeDO v1 trunk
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
`

const (
	nedoEncW1 = iota
	nedoEncB1
	nedoEncW2
	nedoEncB2
	nedoAggLNW
	nedoAggLNB
	nedoAggW1
	nedoAggB1
	nedoAggW2
	nedoAggB2
	nedoDirLNW
	nedoDirLNB
	nedoDirW1
	nedoDirB1
	nedoDirW2
	nedoDirB2
	nedoTrunkTensors
)

type nedoKernels struct {
	biasGelu, addBias, copyAddBias, mul, csrMean, csrScatter, layerNorm, layerNormBwd, segColSum, addSeg *auxKernel
}

// NeDOTrainEngine runs the NeDO v1 trunk forward and backward pass for a
// batch of meshes on one CUDA device. It is not safe for concurrent use.
type NeDOTrainEngine struct {
	cfg    NeDOTrainConfig
	rt     *deviceRuntime
	k      nedoKernels
	sizes  []int
	offs   []int // offset of each tensor inside one segment's gradient block
	params int   // trunk parameters per segment

	weights [nedoTrunkTensors]C.CUdeviceptr
	eps     C.CUdeviceptr

	capRows, capNNZ, capSegs int
	rows, segs               int     // sizes of the batch held by the last Forward
	segStart32               []int32 // host copy of the segment starts
	rowSeg32                 []int32

	feat, encH, encD, v0, v1                 C.CUdeviceptr // [M x F], [M x H]...
	aggXhat, aggLN, aggInv, aggH, aggD       C.CUdeviceptr
	dirXhat, dirLN, dirInv, dirH, dirD, dOut C.CUdeviceptr
	gd, scratchA, scratchB, wide             C.CUdeviceptr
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
	e := &NeDOTrainEngine{cfg: cfg, rt: rt, sizes: NeDOTrunkTensorSizes(cfg)}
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
		{&e.k.layerNorm, "nedo_layernorm"}, {&e.k.layerNormBwd, "nedo_layernorm_bwd"},
		{&e.k.segColSum, "nedo_seg_colsum"}, {&e.k.addSeg, "nedo_add_seg"},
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

// Close frees the device buffers, kernels and the CUDA runtime.
func (e *NeDOTrainEngine) Close() error {
	if e == nil || e.rt == nil {
		return nil
	}
	e.freeBatchBuffers()
	for i := range e.weights {
		_ = e.rt.freeBuffer(e.weights[i])
		e.weights[i] = 0
	}
	_ = e.rt.freeBuffer(e.eps)
	for _, k := range []*auxKernel{e.k.biasGelu, e.k.addBias, e.k.copyAddBias, e.k.mul, e.k.csrMean, e.k.csrScatter,
		e.k.layerNorm, e.k.layerNormBwd, e.k.segColSum, e.k.addSeg} {
		e.rt.destroyAuxKernel(k)
	}
	e.rt.close()
	e.rt = nil
	return nil
}

func (e *NeDOTrainEngine) batchBuffers() []*C.CUdeviceptr {
	return []*C.CUdeviceptr{
		&e.feat, &e.encH, &e.encD, &e.v0, &e.v1,
		&e.aggXhat, &e.aggLN, &e.aggInv, &e.aggH, &e.aggD,
		&e.dirXhat, &e.dirLN, &e.dirInv, &e.dirH, &e.dirD, &e.dOut,
		&e.gd, &e.scratchA, &e.scratchB, &e.wide,
		&e.rowPtr, &e.colIdx, &e.segStart, &e.rowSeg,
		&e.vSum, &e.dVBar, &e.grads,
	}
}

func (e *NeDOTrainEngine) freeBatchBuffers() {
	for _, p := range e.batchBuffers() {
		_ = e.rt.freeBuffer(*p)
		*p = 0
	}
	e.capRows, e.capNNZ, e.capSegs = 0, 0, 0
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
	floats := []struct {
		dst *C.CUdeviceptr
		n   int
	}{
		{&e.feat, capRows * f}, {&e.encH, capRows * h}, {&e.encD, capRows * h}, {&e.v0, capRows * h}, {&e.v1, capRows * h},
		{&e.aggXhat, capRows * h}, {&e.aggLN, capRows * h}, {&e.aggInv, capRows},
		{&e.aggH, capRows * 4 * h}, {&e.aggD, capRows * 4 * h},
		{&e.dirXhat, capRows * h}, {&e.dirLN, capRows * h}, {&e.dirInv, capRows},
		{&e.dirH, capRows * h}, {&e.dirD, capRows * h}, {&e.dOut, capRows * 3},
		{&e.gd, capRows * 3}, {&e.scratchA, capRows * h}, {&e.scratchB, capRows * h}, {&e.wide, capRows * 4 * h},
		{&e.vSum, capSegs * h}, {&e.dVBar, capSegs * h}, {&e.grads, capSegs * e.params},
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
	e.capRows, e.capNNZ, e.capSegs = capRows, capNNZ, capSegs
	return nil
}

// SetWeights uploads the 16 trunk tensors (see NeDOTrunkTensorSizes).
func (e *NeDOTrainEngine) SetWeights(tensors [][]float32) error {
	if len(tensors) != nedoTrunkTensors {
		return fmt.Errorf("cuda nedo train: %d weight tensors, want %d", len(tensors), nedoTrunkTensors)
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
// Forward writes the unscaled direction d [M x 3] and, per segment, the
// column sums of the latent v1 into vSum [B x H] (the caller divides by the
// segment size to get the scale head's input). The activations stay on the
// device for Backward.
func (e *NeDOTrainEngine) Forward(features []float32, segStart, rowPtr, colIdx []int32, d, vSum []float32) error {
	h, f := e.cfg.LatentDim, e.cfg.InputDim
	h4 := 4 * h
	// Not valid for Backward until this Forward completes.
	e.rows, e.segs = 0, 0
	segs := len(segStart) - 1
	if segs < 1 {
		return fmt.Errorf("cuda nedo train: batch has no segments")
	}
	rows := int(segStart[segs])
	if segStart[0] != 0 || rows < 1 || len(features) != rows*f || len(rowPtr) != rows+1 || len(d) != rows*3 || len(vSum) != segs*h {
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

		// 1-ring mean, LayerNorm, H -> 4H (gelu) -> H, residual.
		func() error {
			return e.launch(e.k.csrMean, rows*h, nedoPtr(e.v0), nedoPtr(e.rowPtr), nedoPtr(e.colIdx), nedoPtr(e.scratchA), nedoInt(rows), nedoInt(h))
		},
		func() error {
			return e.launch(e.k.layerNorm, rows, nedoPtr(e.scratchA), nedoPtr(e.weights[nedoAggLNW]), nedoPtr(e.weights[nedoAggLNB]),
				nedoPtr(e.eps), nedoPtr(e.aggXhat), nedoPtr(e.aggLN), nedoPtr(e.aggInv), nedoInt(rows), nedoInt(h))
		},
		func() error { return e.gemm(e.aggLN, rows, h, false, e.weights[nedoAggW1], h4, h, true, e.aggH, false) },
		func() error {
			return e.launch(e.k.biasGelu, rows*h4, nedoPtr(e.aggH), nedoPtr(e.weights[nedoAggB1]), nedoPtr(e.aggD), nedoInt(rows), nedoInt(h4))
		},
		func() error {
			return e.launch(e.k.copyAddBias, rows*h, nedoPtr(e.v1), nedoPtr(e.v0), nedoPtr(e.weights[nedoAggB2]), nedoInt(rows), nedoInt(h))
		},
		func() error { return e.gemm(e.aggH, rows, h4, false, e.weights[nedoAggW2], h, h4, true, e.v1, true) },

		// Direction head: LayerNorm, H -> H (gelu) -> 3.
		func() error {
			return e.launch(e.k.layerNorm, rows, nedoPtr(e.v1), nedoPtr(e.weights[nedoDirLNW]), nedoPtr(e.weights[nedoDirLNB]),
				nedoPtr(e.eps), nedoPtr(e.dirXhat), nedoPtr(e.dirLN), nedoPtr(e.dirInv), nedoInt(rows), nedoInt(h))
		},
		func() error { return e.gemm(e.dirLN, rows, h, false, e.weights[nedoDirW1], h, h, true, e.dirH, false) },
		func() error {
			return e.launch(e.k.biasGelu, rows*h, nedoPtr(e.dirH), nedoPtr(e.weights[nedoDirB1]), nedoPtr(e.dirD), nedoInt(rows), nedoInt(h))
		},
		func() error { return e.gemm(e.dirH, rows, h, false, e.weights[nedoDirW2], 3, h, true, e.dOut, false) },
		func() error {
			return e.launch(e.k.addBias, rows*3, nedoPtr(e.dOut), nedoPtr(e.weights[nedoDirB2]), nedoInt(rows), nedoInt(3))
		},

		// Per-mesh latent sums for the scale head.
		func() error {
			return e.launch(e.k.segColSum, segs*h, nedoPtr(e.v1), nedoPtr(e.v1), nedoPtr(e.segStart), nedoPtr(e.vSum),
				nedoInt(segs), nedoInt(h), nedoInt(0), nedoInt(h), nedoInt(0))
		},
		rt.synchronize,
		func() error { return rt.downloadFloat32(d, e.dOut) },
		func() error { return rt.downloadFloat32(vSum, e.vSum) },
	}
	for _, step := range steps {
		if err := step(); err != nil {
			return fmt.Errorf("cuda nedo train forward: %w", err)
		}
	}
	e.rows, e.segs = rows, segs
	return nil
}

// Backward runs the trunk backward pass for the batch of the last Forward.
// gd is dL/dd [M x 3]. dVBar [B x H] is the gradient that the scale head
// sends to every row of its segment (already divided by the segment size).
// grads receives one gradient block per segment, [B x Params()], each block
// holding the 16 trunk tensors in canonical order.
func (e *NeDOTrainEngine) Backward(gd, dVBar, grads []float32) error {
	h, f := e.cfg.LatentDim, e.cfg.InputDim
	h4 := 4 * h
	rows, segs := e.rows, e.segs
	if rows == 0 {
		return fmt.Errorf("cuda nedo train: Backward without a completed Forward")
	}
	if len(gd) != rows*3 || len(dVBar) != segs*h || len(grads) != segs*e.params {
		return fmt.Errorf("cuda nedo train: backward sizes do not match (gd %d, dVBar %d, grads %d)", len(gd), len(dVBar), len(grads))
	}
	rt := e.rt
	a, bb, wide := e.scratchA, e.scratchB, e.wide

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
	lnBwd := func(d, xhat C.CUdeviceptr, w int, inv C.CUdeviceptr) func() error {
		return func() error {
			return e.launch(e.k.layerNormBwd, rows, nedoPtr(d), nedoPtr(xhat), nedoPtr(e.weights[w]), nedoPtr(inv), nedoInt(rows), nedoInt(h))
		}
	}

	steps := []func() error{
		func() error { return rt.copyFloat32ToBuffer(e.gd, gd) },
		func() error { return rt.copyFloat32ToBuffer(e.dVBar, dVBar) },

		// Direction head: d = dirH W2^T + b2.
		colSum(e.gd, 0, 3, nedoDirB2),
		weightGrad(e.gd, 3, e.dirH, h, nedoDirW2),
		func() error { return e.gemm(e.gd, rows, 3, false, e.weights[nedoDirW2], 3, h, false, a, false) },
		mul(a, e.dirD, rows*h), // a = dL/d(dir pre-activation)
		colSum(a, 0, h, nedoDirB1),
		weightGrad(a, h, e.dirLN, h, nedoDirW1),
		func() error { return e.gemm(a, rows, h, false, e.weights[nedoDirW1], h, h, false, bb, false) },
		colSum(bb, e.dirXhat, h, nedoDirLNW),
		colSum(bb, 0, h, nedoDirLNB),
		lnBwd(bb, e.dirXhat, nedoDirLNW, e.dirInv),
		func() error { // bb = dL/dv1: direction head plus the scale head's share
			return e.launch(e.k.addSeg, rows*h, nedoPtr(bb), nedoPtr(e.dVBar), nedoPtr(e.rowSeg), nedoInt(rows), nedoInt(h))
		},

		// Aggregation residual: v1 = v0 + aggH W2^T + b2.
		colSum(bb, 0, h, nedoAggB2),
		weightGrad(bb, h, e.aggH, h4, nedoAggW2),
		func() error { return e.gemm(bb, rows, h, false, e.weights[nedoAggW2], h, h4, false, wide, false) },
		mul(wide, e.aggD, rows*h4), // wide = dL/d(agg pre-activation)
		colSum(wide, 0, h4, nedoAggB1),
		weightGrad(wide, h4, e.aggLN, h, nedoAggW1),
		func() error { return e.gemm(wide, rows, h4, false, e.weights[nedoAggW1], h4, h, false, a, false) },
		colSum(a, e.aggXhat, h, nedoAggLNW),
		colSum(a, 0, h, nedoAggLNB),
		lnBwd(a, e.aggXhat, nedoAggLNW, e.aggInv), // a = dL/d(neighbour mean)
		func() error { // bb = dL/dv0: residual share plus the scattered mean
			return e.launch(e.k.csrScatter, rows*h, nedoPtr(a), nedoPtr(e.rowPtr), nedoPtr(e.colIdx), nedoPtr(bb), nedoInt(rows), nedoInt(h))
		},

		// Encoder: v0 = encH W2^T + b2, encH = gelu(F W1^T + b1).
		colSum(bb, 0, h, nedoEncB2),
		weightGrad(bb, h, e.encH, h, nedoEncW2),
		func() error { return e.gemm(bb, rows, h, false, e.weights[nedoEncW2], h, h, false, a, false) },
		mul(a, e.encD, rows*h),
		colSum(a, 0, h, nedoEncB1),
		weightGrad(a, h, e.feat, f, nedoEncW1),

		rt.synchronize,
		func() error { return rt.downloadFloat32(grads, e.grads) },
	}
	for _, step := range steps {
		if err := step(); err != nil {
			return fmt.Errorf("cuda nedo train backward: %w", err)
		}
	}
	return nil
}
