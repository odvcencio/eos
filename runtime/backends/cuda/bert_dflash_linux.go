//go:build linux && cgo

package cuda

/*
#cgo CFLAGS: -I/usr/local/cuda/include
#include <cuda.h>
*/
import "C"

import (
	"fmt"
	"math"
	"sync"
)

const bertDFlashKernelSource = `
extern "C" __global__ void eos_bert_dflash_conv_side_fp32(
    const float* src,
    const float* raw_delta,
    const int* attention_mask,
    const float* base_kernel,
    float* out0,
    int batch,
    int tokens,
    int hidden,
    int kernel_size,
    int group_size,
    int bidirectional,
    int side
) {
    int total = batch * tokens * hidden;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    int row = idx / hidden;
    int d = idx % hidden;
    int b = row / tokens;
    int t = row % tokens;
    int mask_base = b * tokens;
    if (attention_mask[mask_base + t] == 0) {
        out0[idx] = 0.0f;
        return;
    }
    int center = bidirectional ? (kernel_size / 2) : (kernel_size - 1);
    int num_groups = hidden / group_size;
    int delta_stride = 2 * kernel_size * num_groups;
    int group = d / group_size;
    int delta_row_base = row * delta_stride;
    int side_k_base = side * kernel_size;

    double acc = 0.0;
    for (int k = 0; k < kernel_size; ++k) {
        int src_t = t + (k - center);
        if (src_t < 0 || src_t >= tokens) {
            continue;
        }
        int src_row = mask_base + src_t;
        if (attention_mask[src_row] == 0) {
            continue;
        }
        double bk = (double)base_kernel[(side_k_base + k) * hidden + d];
        double dg = (double)raw_delta[delta_row_base + (side_k_base + k) * num_groups + group];
        double sv = (double)src[src_row * hidden + d];
        acc += (bk + dg) * sv;
    }
    out0[idx] = (float)acc;
}

extern "C" __global__ void eos_bert_dflash_tap_copy_fp32(
    const float* src,
    float* tap_concat,
    int rows,
    int hidden,
    int tap_count,
    int tap_slot
) {
    int total = rows * hidden;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    int r = idx / hidden;
    int d = idx % hidden;
    tap_concat[(r * tap_count + tap_slot) * hidden + d] = src[idx];
}

extern "C" __global__ void eos_bert_dflash_tap_fusion_fp32(
    const float* hidden_in,
    const float* proj,
    const float* norm_w,
    const float* norm_b,
    const float* gate,
    float* out0,
    int rows,
    int hidden,
    int eps_lo,
    int eps_hi
) {
    int r = blockIdx.x;
    if (r >= rows) {
        return;
    }
    int tid = threadIdx.x;
    int base = r * hidden;
    __shared__ double s_buf[256];

    double local_sum = 0.0;
    for (int d = tid; d < hidden; d += blockDim.x) {
        local_sum += (double)proj[base + d];
    }
    s_buf[tid] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_buf[tid] += s_buf[tid + stride];
        }
        __syncthreads();
    }
    double mean = s_buf[0] / (double)hidden;

    double local_var = 0.0;
    for (int d = tid; d < hidden; d += blockDim.x) {
        double diff = (double)proj[base + d] - mean;
        local_var += diff * diff;
    }
    s_buf[tid] = local_var;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_buf[tid] += s_buf[tid + stride];
        }
        __syncthreads();
    }
    double eps = __hiloint2double(eps_hi, eps_lo);
    double inv_std = rsqrt(s_buf[0] / (double)hidden + eps);

    for (int d = tid; d < hidden; d += blockDim.x) {
        double normed = ((double)proj[base + d] - mean) * inv_std * (double)norm_w[d] + (double)norm_b[d];
        double tg = tanh((double)gate[d]);
        out0[base + d] = (float)((double)hidden_in[base + d] + tg * normed);
    }
}
`

type bertDFlashCachedKernels struct {
	convSide  *auxKernel
	tapCopy   *auxKernel
	tapFusion *auxKernel
}

var (
	bertDFlashCacheMu     sync.Mutex
	bertDFlashKernelCache = map[*deviceRuntime]*bertDFlashCachedKernels{}
)

func getGenericBERTDFlashKernels(rt *deviceRuntime) (*bertDFlashCachedKernels, error) {
	bertDFlashCacheMu.Lock()
	cached := bertDFlashKernelCache[rt]
	bertDFlashCacheMu.Unlock()
	if cached != nil {
		return cached, nil
	}
	convSide, err := rt.compileAuxKernel(bertDFlashKernelSource, "eos_bert_dflash_conv_side_fp32")
	if err != nil {
		return nil, fmt.Errorf("compile CUDA DFlash conv kernel: %w", err)
	}
	tapCopy, err := rt.compileAuxKernel(bertDFlashKernelSource, "eos_bert_dflash_tap_copy_fp32")
	if err != nil {
		rt.destroyAuxKernel(convSide)
		return nil, fmt.Errorf("compile CUDA DFlash tap copy kernel: %w", err)
	}
	tapFusion, err := rt.compileAuxKernel(bertDFlashKernelSource, "eos_bert_dflash_tap_fusion_fp32")
	if err != nil {
		rt.destroyAuxKernel(convSide)
		rt.destroyAuxKernel(tapCopy)
		return nil, fmt.Errorf("compile CUDA DFlash tap fusion kernel: %w", err)
	}
	entry := &bertDFlashCachedKernels{
		convSide:  convSide,
		tapCopy:   tapCopy,
		tapFusion: tapFusion,
	}
	bertDFlashCacheMu.Lock()
	if existing := bertDFlashKernelCache[rt]; existing != nil {
		bertDFlashCacheMu.Unlock()
		rt.destroyAuxKernel(convSide)
		rt.destroyAuxKernel(tapCopy)
		rt.destroyAuxKernel(tapFusion)
		return existing, nil
	}
	bertDFlashKernelCache[rt] = entry
	bertDFlashCacheMu.Unlock()
	return entry, nil
}

func (rt *deviceRuntime) runBERTDFlashConvSideDevice(
	k *bertDFlashCachedKernels,
	src, rawDelta, maskBuf C.CUdeviceptr,
	baseKernelName string,
	out C.CUdeviceptr,
	batch, tokens, hidden, kernelSize, groupSize int,
	bidirectional bool,
	side int,
) error {
	bk, err := rt.residentBERTTensor(baseKernelName)
	if err != nil {
		return err
	}
	rows, err := checkedProduct("cuda dflash conv rows", batch, tokens)
	if err != nil {
		return err
	}
	elements, err := checkedProduct("cuda dflash conv elements", rows, hidden)
	if err != nil {
		return err
	}
	grid, block, err := checkedLaunch1D("cuda dflash conv", elements, 256)
	if err != nil {
		return err
	}
	bidiArg := C.int(0)
	if bidirectional {
		bidiArg = 1
	}
	return rt.launchTyped1D(k.convSide.ptr, grid, block, []cudaTypedLaunchArg{
		cudaPointerLaunchArg(src),
		cudaPointerLaunchArg(rawDelta),
		cudaPointerLaunchArg(maskBuf),
		cudaPointerLaunchArg(bk.ptr),
		cudaPointerLaunchArg(out),
		cudaIntLaunchArg(C.int(batch)),
		cudaIntLaunchArg(C.int(tokens)),
		cudaIntLaunchArg(C.int(hidden)),
		cudaIntLaunchArg(C.int(kernelSize)),
		cudaIntLaunchArg(C.int(groupSize)),
		cudaIntLaunchArg(bidiArg),
		cudaIntLaunchArg(C.int(side)),
	})
}

func (rt *deviceRuntime) runBERTDFlashTapCopyDevice(
	k *bertDFlashCachedKernels,
	src, tapConcat C.CUdeviceptr,
	rows, hidden, tapCount, tapSlot int,
) error {
	elements, err := checkedProduct("cuda dflash tap copy", rows, hidden)
	if err != nil {
		return err
	}
	grid, block, err := checkedLaunch1D("cuda dflash tap copy", elements, 256)
	if err != nil {
		return err
	}
	return rt.launchTyped1D(k.tapCopy.ptr, grid, block, []cudaTypedLaunchArg{
		cudaPointerLaunchArg(src),
		cudaPointerLaunchArg(tapConcat),
		cudaIntLaunchArg(C.int(rows)),
		cudaIntLaunchArg(C.int(hidden)),
		cudaIntLaunchArg(C.int(tapCount)),
		cudaIntLaunchArg(C.int(tapSlot)),
	})
}

func (rt *deviceRuntime) runBERTDFlashTapFusionDevice(
	k *bertDFlashCachedKernels,
	hiddenIn, proj C.CUdeviceptr,
	normWName, normBName, gateName string,
	out C.CUdeviceptr,
	rows, hidden int,
	epsilon float64,
) error {
	normW, err := rt.residentBERTTensor(normWName)
	if err != nil {
		return err
	}
	normB, err := rt.residentBERTTensor(normBName)
	if err != nil {
		return err
	}
	gate, err := rt.residentBERTTensor(gateName)
	if err != nil {
		return err
	}
	grid, err := checkedCUint("cuda dflash tap fusion grid", uint(rows))
	if err != nil {
		return err
	}
	epsBits := math.Float64bits(epsilon)
	epsLo := C.int(int32(uint32(epsBits)))
	epsHi := C.int(int32(uint32(epsBits >> 32)))
	return rt.launchTyped1D(k.tapFusion.ptr, grid, 256, []cudaTypedLaunchArg{
		cudaPointerLaunchArg(hiddenIn),
		cudaPointerLaunchArg(proj),
		cudaPointerLaunchArg(normW.ptr),
		cudaPointerLaunchArg(normB.ptr),
		cudaPointerLaunchArg(gate.ptr),
		cudaPointerLaunchArg(out),
		cudaIntLaunchArg(C.int(rows)),
		cudaIntLaunchArg(C.int(hidden)),
		cudaIntLaunchArg(epsLo),
		cudaIntLaunchArg(epsHi),
	})
}
