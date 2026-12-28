//go:build linux && cgo

package cuda

/*
#cgo CFLAGS: -I/usr/local/cuda/include
#include <cuda.h>
*/
import "C"

import (
	"fmt"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"unsafe"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
)

const bertMaskedMeanL2KernelSource = `
extern "C" __global__ void manta_bert_masked_mean_l2_fp32(
    const float* hidden_states,
    const int* attention_mask,
    float* out0,
    int batch,
    int tokens,
    int hidden
) {
    __shared__ int s_count;
    __shared__ float s_norm_partial[128];

    int b = blockIdx.x;
    if (b >= batch) {
        return;
    }
    int mask_base = b * tokens;
    int out_base = b * hidden;

    if (threadIdx.x == 0) {
        int count = 0;
        for (int t = 0; t < tokens; ++t) {
            if (attention_mask[mask_base + t] != 0) {
                count += 1;
            }
        }
        s_count = count;
    }
    __syncthreads();

    int count = s_count;
    if (count == 0) {
        for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
            out0[out_base + d] = 0.0f;
        }
        return;
    }

    float inv_count = 1.0f / (float)count;
    float local_norm2 = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < tokens; ++t) {
            if (attention_mask[mask_base + t] != 0) {
                acc += hidden_states[(mask_base + t) * hidden + d];
            }
        }
        float mean_val = acc * inv_count;
        out0[out_base + d] = mean_val;
        local_norm2 += mean_val * mean_val;
    }
    s_norm_partial[threadIdx.x] = local_norm2;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_norm_partial[threadIdx.x] += s_norm_partial[threadIdx.x + stride];
        }
        __syncthreads();
    }

    float norm2 = s_norm_partial[0];
    if (norm2 == 0.0f) {
        for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
            out0[out_base + d] = 0.0f;
        }
        return;
    }
    float inv_norm = rsqrtf(norm2);
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        out0[out_base + d] *= inv_norm;
    }
}
`

const bertWarp32AttentionContextKernelSource = `
extern "C" __global__ void manta_bert_attention_context_warp32_fp32(
    const float* query,
    const float* key,
    const float* value,
    const int* attention_mask,
    float* out0,
    int batch,
    int tokens,
    int hidden,
    int heads,
    int head_dim
) {
    int job = blockIdx.x;
    int jobs = batch * tokens * heads;
    if (job >= jobs || head_dim <= 0 || head_dim > 32) {
        return;
    }
    int lane = threadIdx.x;
    int head = job % heads;
    int query_index = job / heads;
    int b = query_index / tokens;
    int query_token = query_index % tokens;
    int query_row = b * tokens + query_token;
    int head_base = head * head_dim;
    float scale = rsqrtf((float)head_dim);

    float qv = (lane < head_dim) ? query[query_row * hidden + head_base + lane] : 0.0f;
    float acc = 0.0f;
    float running_max = -3.402823466e38f;
    float running_sum = 0.0f;
    int active = 0;

    int mask_base = b * tokens;
    for (int key_token = 0; key_token < tokens; ++key_token) {
        if (attention_mask[mask_base + key_token] == 0) {
            continue;
        }
        int key_row = mask_base + key_token;
        float kv = (lane < head_dim) ? key[key_row * hidden + head_base + lane] : 0.0f;
        float dot = qv * kv;
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        float logit = dot * scale;
        float alpha, beta;
        if (active == 0) {
            running_max = logit;
            running_sum = 1.0f;
            alpha = 0.0f;
            beta = 1.0f;
            active = 1;
        } else if (logit > running_max) {
            alpha = expf(running_max - logit);
            running_max = logit;
            running_sum = running_sum * alpha + 1.0f;
            beta = 1.0f;
        } else {
            beta = expf(logit - running_max);
            running_sum += beta;
            alpha = 1.0f;
        }
        float vv = (lane < head_dim) ? value[key_row * hidden + head_base + lane] : 0.0f;
        acc = acc * alpha + beta * vv;
    }

    if (lane < head_dim) {
        int out_base = query_row * hidden + head_base;
        if (active == 0 || running_sum == 0.0f) {
            out0[out_base + lane] = 0.0f;
        } else {
            out0[out_base + lane] = acc / running_sum;
        }
    }
}
`

const bertGenericAttentionContextKernelSource = `
extern "C" __global__ void manta_bert_attention_context_generic_fp32(
    const float* query,
    const float* key,
    const float* value,
    const int* attention_mask,
    float* out0,
    int batch,
    int tokens,
    int hidden,
    int heads,
    int head_dim
) {
    __shared__ float qvec[256];
    __shared__ float acc[256];
    __shared__ float partial[64];
    __shared__ float s_alpha;
    __shared__ float s_beta;
    __shared__ float s_running_max;
    __shared__ float s_running_sum;
    __shared__ int s_active;

    int job = blockIdx.x;
    int jobs = batch * tokens * heads;
    if (job >= jobs || head_dim <= 0 || head_dim > 256) {
        return;
    }
    int head = job % heads;
    int query_index = job / heads;
    int b = query_index / tokens;
    int query_token = query_index % tokens;
    int query_row = b * tokens + query_token;
    int head_base = head * head_dim;
    float scale = rsqrtf((float)head_dim);

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        qvec[d] = query[query_row * hidden + head_base + d];
        acc[d] = 0.0f;
    }
    if (threadIdx.x == 0) {
        s_running_max = -3.402823466e38f;
        s_running_sum = 0.0f;
        s_active = 0;
    }
    __syncthreads();

    int mask_base = b * tokens;
    for (int key_token = 0; key_token < tokens; ++key_token) {
        if (attention_mask[mask_base + key_token] == 0) {
            continue;
        }
        int key_row = mask_base + key_token;
        float local_dot = 0.0f;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            local_dot += qvec[d] * key[key_row * hidden + head_base + d];
        }
        partial[threadIdx.x] = local_dot;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                partial[threadIdx.x] += partial[threadIdx.x + stride];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            float logit = partial[0] * scale;
            if (s_active == 0) {
                s_running_max = logit;
                s_running_sum = 1.0f;
                s_alpha = 0.0f;
                s_beta = 1.0f;
                s_active = 1;
            } else if (logit > s_running_max) {
                float alpha = expf(s_running_max - logit);
                s_running_max = logit;
                s_running_sum = s_running_sum * alpha + 1.0f;
                s_alpha = alpha;
                s_beta = 1.0f;
            } else {
                float beta = expf(logit - s_running_max);
                s_running_sum += beta;
                s_alpha = 1.0f;
                s_beta = beta;
            }
        }
        __syncthreads();
        float alpha = s_alpha;
        float beta = s_beta;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            acc[d] = acc[d] * alpha + beta * value[key_row * hidden + head_base + d];
        }
        __syncthreads();
    }

    int out_base = query_row * hidden + head_base;
    if (s_active == 0 || s_running_sum == 0.0f) {
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            out0[out_base + d] = 0.0f;
        }
        return;
    }
    float inv_sum = 1.0f / s_running_sum;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        out0[out_base + d] = acc[d] * inv_sum;
    }
}
`

type bertGenericCachedKernels struct {
	warp32Attn  *auxKernel
	genericAttn *auxKernel
	maskedMean  *auxKernel
	kudaPool    bool
}

type bertGenericFastBinding struct {
	generation string
	dtype      string
	f32Ptr     unsafe.Pointer
	f32Len     int
	shape      []int
}

var (
	bertGenericCacheMu      sync.Mutex
	bertGenericKernelCache  = map[*deviceRuntime]*bertGenericCachedKernels{}
	bertGenericBindingCache = map[*deviceRuntime]map[string]bertGenericFastBinding{}
)

// Select once per device runtime, alongside the attention modules.
func loadMaskedMean(rt *deviceRuntime, kuda bool) (*auxKernel, error) {
	if !kuda {
		return rt.compileAuxKernel(bertMaskedMeanL2KernelSource, "manta_bert_masked_mean_l2_fp32")
	}
	ptx, err := decompressPTX(kudaReadoutPTX)
	if err != nil {
		return nil, err
	}
	k, err := rt.compileKernel(backend.CompiledKernel{
		Entry:  "kd_masked_mean_l2",
		Binary: &eosartifact.KernelBinary{Format: "ptx", Data: []byte(ptx)},
	}, 0)
	if err != nil {
		return nil, err
	}
	return &auxKernel{ptr: k.ptr}, nil
}

func cleanupGenericBERTInferenceState(rt *deviceRuntime) {
	bertGenericCacheMu.Lock()
	kernels := bertGenericKernelCache[rt]
	delete(bertGenericKernelCache, rt)
	delete(bertGenericBindingCache, rt)
	bertGenericCacheMu.Unlock()
	if kernels != nil {
		rt.destroyAuxKernel(kernels.warp32Attn)
		rt.destroyAuxKernel(kernels.genericAttn)
		rt.destroyAuxKernel(kernels.maskedMean)
	}
}

func getGenericBERTKernels(rt *deviceRuntime) (*bertGenericCachedKernels, error) {
	bertGenericCacheMu.Lock()
	cached := bertGenericKernelCache[rt]
	bertGenericCacheMu.Unlock()
	if cached != nil {
		return cached, nil
	}
	warp32, err := rt.compileAuxKernel(bertWarp32AttentionContextKernelSource, "manta_bert_attention_context_warp32_fp32")
	if err != nil {
		return nil, fmt.Errorf("compile generic BERT warp32 attention kernel: %w", err)
	}
	generic, err := rt.compileAuxKernel(bertGenericAttentionContextKernelSource, "manta_bert_attention_context_generic_fp32")
	if err != nil {
		rt.destroyAuxKernel(warp32)
		return nil, fmt.Errorf("compile generic BERT attention kernel: %w", err)
	}
	useKuda := os.Getenv("EOS_KUDA") == "all" && int(rt.ptr.major)*10+int(rt.ptr.minor) >= 75
	maskedMean, err := loadMaskedMean(rt, useKuda)
	if err != nil {
		rt.destroyAuxKernel(warp32)
		rt.destroyAuxKernel(generic)
		return nil, fmt.Errorf("compile generic BERT masked mean L2 kernel: %w", err)
	}
	entry := &bertGenericCachedKernels{
		warp32Attn:  warp32,
		genericAttn: generic,
		maskedMean:  maskedMean,
		kudaPool:    useKuda,
	}
	bertGenericCacheMu.Lock()
	if existing := bertGenericKernelCache[rt]; existing != nil {
		bertGenericCacheMu.Unlock()
		rt.destroyAuxKernel(warp32)
		rt.destroyAuxKernel(generic)
		rt.destroyAuxKernel(maskedMean)
		return existing, nil
	}
	bertGenericKernelCache[rt] = entry
	bertGenericCacheMu.Unlock()
	return entry, nil
}

type genericBERTConfig struct {
	layers                  int
	hidden                  int
	heads                   int
	headDim                 int
	intermediate            int
	vocab                   int
	maxPositions            int
	typeVocab               int
	epsilon                 float64
	hiddenAct               string
	pooling                 string
	normalization           string
	dflashConvKernelSize    int
	dflashConvGroupSize     int
	dflashConvBidirectional bool
	dflashTapLayerIDs       []int
}

type genericBERTWeightBinding struct {
	inputIndex int
	name       string
	isMatrix   bool
	role       bertCUDAWeightRole
}

// runGenericBERTCUDA executes an arbitrary-depth/width BERT encoder step on
// CUDA by deriving layer count, hidden/head/intermediate sizes, pooling, and
// LayerNorm epsilon dynamically from step.Attributes and input tensor shapes.
func runGenericBERTCUDA(rt *deviceRuntime, mod *eosartifact.Module, step eosartifact.Step, inputs []*backend.Tensor) (*backend.Tensor, error) {
	out, _, err := runGenericBERTCUDAWithMeta(rt, mod, step, inputs, nil)
	return out, err
}

func runGenericBERTCUDAWithMeta(rt *deviceRuntime, mod *eosartifact.Module, step eosartifact.Step, inputs []*backend.Tensor, memory *backend.BERTMemoryStats) (*backend.Tensor, string, error) {
	if rt == nil || rt.ptr == nil {
		return nil, "", fmt.Errorf("cuda generic BERT executor: runtime is not initialized")
	}
	cfg, bindings, err := parseAndValidateGenericBERTConfig(step, inputs)
	if err != nil {
		return nil, "", err
	}

	precision := resolveFastBERTPrecision(rt)
	hasDFlash := cfg.dflashConvKernelSize > 0 || len(cfg.dflashTapLayerIDs) > 0
	if !hasDFlash && (precision == "bf16" || precision == "tf32") {
		out, usedFast, err := runFastBERTCUDA(rt, mod, cfg, inputs, precision, memory)
		if err != nil {
			return nil, "", err
		}
		if usedFast {
			return out, precision, nil
		}
	}

	out, err := runGenericBERTCUDAFP32WithConfig(rt, mod, cfg, bindings, inputs, memory)
	return out, "fp32", err
}

func runGenericBERTCUDAFP32WithConfig(rt *deviceRuntime, mod *eosartifact.Module, cfg genericBERTConfig, bindings []genericBERTWeightBinding, inputs []*backend.Tensor, memory *backend.BERTMemoryStats) (*backend.Tensor, error) {

	inputIDs, attentionMask, tokenTypeIDs := inputs[0], inputs[1], inputs[2]
	batch, tokens := inputIDs.Shape[0], inputIDs.Shape[1]
	rows, err := checkedProduct("cuda generic BERT rows", batch, tokens)
	if err != nil {
		return nil, err
	}
	hiddenElements, err := checkedProduct("cuda generic BERT hidden elements", rows, cfg.hidden)
	if err != nil {
		return nil, err
	}
	intermediateElements, err := checkedProduct("cuda generic BERT intermediate elements", rows, cfg.intermediate)
	if err != nil {
		return nil, err
	}
	finalElements, err := checkedProduct("cuda generic BERT output elements", batch, cfg.hidden)
	if err != nil {
		return nil, err
	}

	generation := "generic"
	if mod != nil {
		if gen := moduleStringMetadata(mod, "pretrained_bert_package_weight_set_generation"); gen != "" {
			generation = gen
		}
	}
	if err := bindGenericBERTResidentWeights(rt, bindings, inputs, generation); err != nil {
		return nil, err
	}

	inputBuf, err := rt.uploadInt32(inputIDs.I32)
	if err != nil {
		return nil, err
	}
	defer rt.freeBuffer(inputBuf)
	maskBuf, err := rt.uploadInt32(attentionMask.I32)
	if err != nil {
		return nil, err
	}
	defer rt.freeBuffer(maskBuf)
	typeBuf, err := rt.uploadInt32(tokenTypeIDs.I32)
	if err != nil {
		return nil, err
	}
	defer rt.freeBuffer(typeBuf)
	statusBuf, err := rt.uploadInt32([]int32{0})
	if err != nil {
		return nil, err
	}
	defer rt.freeBuffer(statusBuf)

	hiddenA, err := rt.matMulScratchFloat32("bert_generic_hidden_a", hiddenElements)
	if err != nil {
		return nil, err
	}
	hiddenB, err := rt.matMulScratchFloat32("bert_generic_hidden_b", hiddenElements)
	if err != nil {
		return nil, err
	}
	qBuf, err := rt.matMulScratchFloat32("bert_generic_q", hiddenElements)
	if err != nil {
		return nil, err
	}
	kBuf, err := rt.matMulScratchFloat32("bert_generic_k", hiddenElements)
	if err != nil {
		return nil, err
	}
	vBuf, err := rt.matMulScratchFloat32("bert_generic_v", hiddenElements)
	if err != nil {
		return nil, err
	}
	contextBuf, err := rt.matMulScratchFloat32("bert_generic_context", hiddenElements)
	if err != nil {
		return nil, err
	}
	attentionProjectedBuf, err := rt.matMulScratchFloat32("bert_generic_attention_projected", hiddenElements)
	if err != nil {
		return nil, err
	}
	attentionLayerBuf, err := rt.matMulScratchFloat32("bert_generic_attention_layer", hiddenElements)
	if err != nil {
		return nil, err
	}
	intermediateBuf, err := rt.matMulScratchFloat32("bert_generic_intermediate", intermediateElements)
	if err != nil {
		return nil, err
	}
	intermediateGELUBuf, err := rt.matMulScratchFloat32("bert_generic_intermediate_gelu", intermediateElements)
	if err != nil {
		return nil, err
	}
	outputProjectedBuf, err := rt.matMulScratchFloat32("bert_generic_output_projected", hiddenElements)
	if err != nil {
		return nil, err
	}
	finalBuf, err := rt.matMulScratchFloat32("bert_generic_final_embeddings", finalElements)
	if err != nil {
		return nil, err
	}

	var dflashKernels *bertDFlashCachedKernels
	var dflashDeltaBuf, dflashSide0Buf, dflashSide1Buf C.CUdeviceptr
	if cfg.dflashConvKernelSize > 0 {
		dflashKernels, err = getGenericBERTDFlashKernels(rt)
		if err != nil {
			return nil, err
		}
		numGroups := cfg.hidden / cfg.dflashConvGroupSize
		deltaElems, err := checkedProduct("cuda generic BERT dflash delta", rows, 2*cfg.dflashConvKernelSize*numGroups)
		if err != nil {
			return nil, err
		}
		dflashDeltaBuf, err = rt.matMulScratchFloat32("bert_generic_dflash_delta", deltaElems)
		if err != nil {
			return nil, err
		}
		dflashSide0Buf, err = rt.matMulScratchFloat32("bert_generic_dflash_side0", hiddenElements)
		if err != nil {
			return nil, err
		}
		dflashSide1Buf, err = rt.matMulScratchFloat32("bert_generic_dflash_side1", hiddenElements)
		if err != nil {
			return nil, err
		}
	}
	var tapConcatBuf, tapProjBuf C.CUdeviceptr
	if len(cfg.dflashTapLayerIDs) > 0 {
		if dflashKernels == nil {
			dflashKernels, err = getGenericBERTDFlashKernels(rt)
			if err != nil {
				return nil, err
			}
		}
		tapElems, err := checkedProduct("cuda generic BERT dflash tap concat", rows, len(cfg.dflashTapLayerIDs)*cfg.hidden)
		if err != nil {
			return nil, err
		}
		tapConcatBuf, err = rt.matMulScratchFloat32("bert_generic_dflash_tap_concat", tapElems)
		if err != nil {
			return nil, err
		}
		tapProjBuf, err = rt.matMulScratchFloat32("bert_generic_dflash_tap_proj", hiddenElements)
		if err != nil {
			return nil, err
		}
	}

	if cfg.headDim > 256 {
		return nil, fmt.Errorf("cuda generic BERT head_dim=%d exceeds maximum supported 256", cfg.headDim)
	}
	kernels, err := getGenericBERTKernels(rt)
	if err != nil {
		return nil, err
	}

	launched := false
	defer func() {
		if launched {
			_ = rt.synchronize()
		}
	}()

	weightName := func(idx int) string {
		return bindings[idx-3].name
	}
	if err := rt.runBERTEmbeddingAffineLayerNormDevice(
		weightName(3), weightName(4), weightName(5), weightName(6), weightName(7),
		inputBuf, typeBuf, hiddenA, statusBuf, batch, tokens, cfg.epsilon,
	); err != nil {
		return nil, err
	}
	launched = true

	perLayer := 16
	if cfg.dflashConvKernelSize > 0 {
		perLayer = 20
	}
	nextTapIdx := 0
	cur, next := hiddenA, hiddenB
	for layer := 0; layer < cfg.layers; layer++ {
		base := 8 + layer*perLayer
		attnInBuf := cur
		if cfg.dflashConvKernelSize > 0 {
			if err := rt.runResidentBERTGEMM(cur, rows, cfg.hidden, weightName(base+17), dflashDeltaBuf, true); err != nil {
				return nil, err
			}
			if err := rt.runBERTDFlashConvSideDevice(dflashKernels, cur, dflashDeltaBuf, maskBuf, weightName(base+16), dflashSide0Buf, batch, tokens, cfg.hidden, cfg.dflashConvKernelSize, cfg.dflashConvGroupSize, cfg.dflashConvBidirectional, 0); err != nil {
				return nil, err
			}
			attnInBuf = dflashSide0Buf
		}
		for _, proj := range []struct {
			weightIdx int
			biasIdx   int
			out       C.CUdeviceptr
		}{
			{base + 0, base + 1, qBuf},
			{base + 2, base + 3, kBuf},
			{base + 4, base + 5, vBuf},
		} {
			if err := rt.runResidentBERTGEMM(attnInBuf, rows, cfg.hidden, weightName(proj.weightIdx), proj.out, true); err != nil {
				return nil, err
			}
			if err := rt.runBERTBiasAddDevice(proj.out, weightName(proj.biasIdx), rows, cfg.hidden); err != nil {
				return nil, err
			}
		}

		jobs, err := checkedProduct("cuda generic BERT attention jobs", batch, tokens, cfg.heads)
		if err != nil {
			return nil, err
		}
		grid, err := checkedCUint("cuda generic BERT attention grid", uint(jobs))
		if err != nil {
			return nil, err
		}
		attnKernel := kernels.genericAttn.ptr
		attnBlock := C.uint(64)
		if cfg.headDim <= 32 {
			attnKernel = kernels.warp32Attn.ptr
			attnBlock = 32
		}
		if err := rt.launchTyped1D(attnKernel, grid, attnBlock, []cudaTypedLaunchArg{
			cudaPointerLaunchArg(qBuf),
			cudaPointerLaunchArg(kBuf),
			cudaPointerLaunchArg(vBuf),
			cudaPointerLaunchArg(maskBuf),
			cudaPointerLaunchArg(contextBuf),
			cudaIntLaunchArg(C.int(batch)),
			cudaIntLaunchArg(C.int(tokens)),
			cudaIntLaunchArg(C.int(cfg.hidden)),
			cudaIntLaunchArg(C.int(cfg.heads)),
			cudaIntLaunchArg(C.int(cfg.headDim)),
		}); err != nil {
			return nil, err
		}

		if err := rt.runResidentBERTGEMM(contextBuf, rows, cfg.hidden, weightName(base+6), attentionProjectedBuf, true); err != nil {
			return nil, err
		}
		if err := rt.runBERTBiasAddDevice(attentionProjectedBuf, weightName(base+7), rows, cfg.hidden); err != nil {
			return nil, err
		}
		attnOutMixedBuf := attentionProjectedBuf
		if cfg.dflashConvKernelSize > 0 {
			if err := rt.runBERTDFlashConvSideDevice(dflashKernels, attentionProjectedBuf, dflashDeltaBuf, maskBuf, weightName(base+16), dflashSide1Buf, batch, tokens, cfg.hidden, cfg.dflashConvKernelSize, cfg.dflashConvGroupSize, cfg.dflashConvBidirectional, 1); err != nil {
				return nil, err
			}
			attnOutMixedBuf = dflashSide1Buf
		}
		if err := rt.runBERTResidualAffineLayerNormDevice(attnOutMixedBuf, cur, weightName(base+8), weightName(base+9), attentionLayerBuf, rows, cfg.hidden, cfg.epsilon); err != nil {
			return nil, err
		}

		mlpInBuf := attentionLayerBuf
		if cfg.dflashConvKernelSize > 0 {
			if err := rt.runResidentBERTGEMM(attentionLayerBuf, rows, cfg.hidden, weightName(base+19), dflashDeltaBuf, true); err != nil {
				return nil, err
			}
			if err := rt.runBERTDFlashConvSideDevice(dflashKernels, attentionLayerBuf, dflashDeltaBuf, maskBuf, weightName(base+18), dflashSide0Buf, batch, tokens, cfg.hidden, cfg.dflashConvKernelSize, cfg.dflashConvGroupSize, cfg.dflashConvBidirectional, 0); err != nil {
				return nil, err
			}
			mlpInBuf = dflashSide0Buf
		}
		if err := rt.runResidentBERTGEMM(mlpInBuf, rows, cfg.hidden, weightName(base+10), intermediateBuf, true); err != nil {
			return nil, err
		}
		if err := rt.runBERTBiasAddDevice(intermediateBuf, weightName(base+11), rows, cfg.intermediate); err != nil {
			return nil, err
		}
		if err := rt.runBERTExactGELUDevice(intermediateBuf, intermediateGELUBuf, intermediateElements); err != nil {
			return nil, err
		}

		if err := rt.runResidentBERTGEMM(intermediateGELUBuf, rows, cfg.intermediate, weightName(base+12), outputProjectedBuf, true); err != nil {
			return nil, err
		}
		if err := rt.runBERTBiasAddDevice(outputProjectedBuf, weightName(base+13), rows, cfg.hidden); err != nil {
			return nil, err
		}
		mlpOutMixedBuf := outputProjectedBuf
		if cfg.dflashConvKernelSize > 0 {
			if err := rt.runBERTDFlashConvSideDevice(dflashKernels, outputProjectedBuf, dflashDeltaBuf, maskBuf, weightName(base+18), dflashSide1Buf, batch, tokens, cfg.hidden, cfg.dflashConvKernelSize, cfg.dflashConvGroupSize, cfg.dflashConvBidirectional, 1); err != nil {
				return nil, err
			}
			mlpOutMixedBuf = dflashSide1Buf
		}
		if err := rt.runBERTResidualAffineLayerNormDevice(mlpOutMixedBuf, attentionLayerBuf, weightName(base+14), weightName(base+15), next, rows, cfg.hidden, cfg.epsilon); err != nil {
			return nil, err
		}
		if nextTapIdx < len(cfg.dflashTapLayerIDs) && layer == cfg.dflashTapLayerIDs[nextTapIdx] {
			if err := rt.runBERTDFlashTapCopyDevice(dflashKernels, next, tapConcatBuf, rows, cfg.hidden, len(cfg.dflashTapLayerIDs), nextTapIdx); err != nil {
				return nil, err
			}
			nextTapIdx++
		}
		cur, next = next, cur
	}
	if len(cfg.dflashTapLayerIDs) > 0 {
		tapBase := 8 + cfg.layers*perLayer
		tapInDim := len(cfg.dflashTapLayerIDs) * cfg.hidden
		if err := rt.runResidentBERTGEMM(tapConcatBuf, rows, tapInDim, weightName(tapBase+0), tapProjBuf, true); err != nil {
			return nil, err
		}
		if err := rt.runBERTBiasAddDevice(tapProjBuf, weightName(tapBase+1), rows, cfg.hidden); err != nil {
			return nil, err
		}
		if err := rt.runBERTDFlashTapFusionDevice(dflashKernels, cur, tapProjBuf, weightName(tapBase+2), weightName(tapBase+3), weightName(tapBase+4), next, rows, cfg.hidden, cfg.epsilon); err != nil {
			return nil, err
		}
		cur, next = next, cur
	}

	switch cfg.pooling {
	case "cls":
		if err := rt.runBERTCLSL2Device(cur, finalBuf, batch, tokens, cfg.hidden); err != nil {
			return nil, err
		}
		if err := rt.synchronize(); err != nil {
			return nil, err
		}
	case "masked_mean":
		grid, err := checkedCUint("cuda generic BERT masked mean L2", uint(batch))
		if err != nil {
			return nil, err
		}
		if err := rt.launchTyped1D(kernels.maskedMean.ptr, grid, 128, []cudaTypedLaunchArg{
			cudaPointerLaunchArg(cur),
			cudaPointerLaunchArg(maskBuf),
			cudaPointerLaunchArg(finalBuf),
			cudaIntLaunchArg(C.int(batch)),
			cudaIntLaunchArg(C.int(tokens)),
			cudaIntLaunchArg(C.int(cfg.hidden)),
		}); err != nil {
			return nil, err
		}
		if err := rt.synchronize(); err != nil {
			return nil, err
		}
	default:
		return nil, fmt.Errorf("cuda generic BERT unsupported pooling %q", cfg.pooling)
	}
	launched = false

	status := []int32{0}
	if err := rt.downloadInt32(status, statusBuf); err != nil {
		return nil, err
	}
	if status[0] != 0 {
		return nil, fmt.Errorf("cuda generic BERT embedding device status=%d", status[0])
	}
	out := make([]float32, finalElements)
	if err := rt.downloadFloat32(out, finalBuf); err != nil {
		return nil, err
	}
	if memory != nil {
		memory.KudaMaskedMean = kernels.kudaPool && cfg.pooling == "masked_mean"
	}
	return backend.NewTensorF32([]int{batch, cfg.hidden}, out), nil
}

func parseAndValidateGenericBERTConfig(step eosartifact.Step, inputs []*backend.Tensor) (genericBERTConfig, []genericBERTWeightBinding, error) {
	if step.Kind != eosartifact.StepBERTEmbedder {
		return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT executor supports only StepBERTEmbedder, got %s", step.Kind)
	}
	dflashKernel := 0
	if raw := firstNonEmptyAttr(step.Attributes, "dflash_conv_kernel_size"); raw != "" {
		parsed, err := strconv.Atoi(raw)
		if err != nil || parsed < 0 {
			return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT invalid dflash_conv_kernel_size %q", raw)
		}
		dflashKernel = parsed
	}
	dflashGroup := 0
	if raw := firstNonEmptyAttr(step.Attributes, "dflash_conv_group_size"); raw != "" {
		parsed, err := strconv.Atoi(raw)
		if err != nil || parsed < 0 {
			return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT invalid dflash_conv_group_size %q", raw)
		}
		dflashGroup = parsed
	}
	dflashBidi := true
	if raw := firstNonEmptyAttr(step.Attributes, "dflash_conv_bidirectional"); raw != "" {
		parsed, err := strconv.ParseBool(raw)
		if err != nil {
			return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT invalid dflash_conv_bidirectional %q", raw)
		}
		dflashBidi = parsed
	}
	var tapLayerIDs []int
	if raw := strings.TrimSpace(firstNonEmptyAttr(step.Attributes, "dflash_tap_layer_ids")); raw != "" {
		for _, part := range strings.Split(raw, ",") {
			part = strings.TrimSpace(part)
			if part == "" {
				continue
			}
			parsed, err := strconv.Atoi(part)
			if err != nil {
				return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT invalid dflash_tap_layer_ids %q", raw)
			}
			tapLayerIDs = append(tapLayerIDs, parsed)
		}
		sort.Ints(tapLayerIDs)
	}
	perLayer := 16
	if dflashKernel > 0 {
		perLayer = 20
		if dflashGroup <= 0 {
			return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT dflash_conv_group_size must be positive when dflash_conv_kernel_size=%d", dflashKernel)
		}
	}
	tapTensors := 0
	if len(tapLayerIDs) > 0 {
		tapTensors = 5
	}
	if len(inputs) < 8+perLayer+tapTensors || (len(inputs)-8-tapTensors)%perLayer != 0 {
		return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT expects 8 + %d*layers + %d inputs, got %d", perLayer, tapTensors, len(inputs))
	}
	inferredLayers := (len(inputs) - 8 - tapTensors) / perLayer
	layers := inferredLayers
	if raw := firstNonEmptyAttr(step.Attributes, "num_hidden_layers", "layers"); raw != "" {
		parsed, err := strconv.Atoi(raw)
		if err != nil || parsed <= 0 {
			return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT invalid layers attr %q", raw)
		}
		layers = parsed
	}
	if len(inputs) != 8+layers*perLayer+tapTensors {
		return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT expects %d inputs for %d layers, got %d", 8+layers*perLayer+tapTensors, layers, len(inputs))
	}
	prevTap := -1
	for _, id := range tapLayerIDs {
		if id < 0 || id >= layers || id <= prevTap {
			return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT invalid dflash_tap_layer_ids %v for %d layers", tapLayerIDs, layers)
		}
		prevTap = id
	}

	headsRaw := firstNonEmptyAttr(step.Attributes, "num_attention_heads", "heads")
	if headsRaw == "" {
		return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT missing num_attention_heads attribute")
	}
	heads, err := strconv.Atoi(headsRaw)
	if err != nil || heads <= 0 {
		return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT invalid num_attention_heads %q", headsRaw)
	}

	epsilon := 1e-12
	if raw := firstNonEmptyAttr(step.Attributes, "epsilon"); raw != "" {
		parsed, err := strconv.ParseFloat(raw, 64)
		if err != nil || parsed < 0 {
			return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT invalid epsilon %q", raw)
		}
		epsilon = parsed
	}
	hiddenAct := firstNonEmptyAttr(step.Attributes, "hidden_act")
	if hiddenAct == "" {
		hiddenAct = "gelu"
	}
	if hiddenAct != "gelu" {
		return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT unsupported hidden_act %q; only gelu is supported", hiddenAct)
	}
	pooling := strings.ToLower(strings.TrimSpace(firstNonEmptyAttr(step.Attributes, "pooling")))
	if pooling == "" {
		pooling = "masked_mean"
	}
	if pooling != "masked_mean" && pooling != "cls" {
		return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT unsupported pooling %q; want masked_mean or cls", pooling)
	}
	normalization := strings.ToLower(strings.TrimSpace(firstNonEmptyAttr(step.Attributes, "normalization")))
	if normalization == "" {
		normalization = "l2"
	}
	if normalization != "l2" {
		return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT unsupported normalization %q; only l2 is supported", normalization)
	}

	if err := validateBGEInputIDs(inputs[0], "input_ids"); err != nil {
		return genericBERTConfig{}, nil, err
	}
	if err := validateBGEInputIDs(inputs[1], "attention_mask"); err != nil {
		return genericBERTConfig{}, nil, err
	}
	if err := validateBGEInputIDs(inputs[2], "token_type_ids"); err != nil {
		return genericBERTConfig{}, nil, err
	}
	if !inputs[0].EqualShape(inputs[1]) || !inputs[0].EqualShape(inputs[2]) {
		return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT input_ids, attention_mask, and token_type_ids shapes must match")
	}

	if inputs[3] == nil || len(inputs[3].Shape) != 2 || inputs[3].Shape[0] <= 0 || inputs[3].Shape[1] <= 0 {
		return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT token_embeddings must have rank-2 positive shape")
	}
	vocab, hidden := inputs[3].Shape[0], inputs[3].Shape[1]
	if raw := firstNonEmptyAttr(step.Attributes, "hidden_size", "hidden"); raw != "" {
		parsed, err := strconv.Atoi(raw)
		if err != nil || parsed <= 0 || parsed != hidden {
			return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT hidden_size attr %q does not match token_embeddings width %d", raw, hidden)
		}
	}
	if hidden%heads != 0 {
		return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT hidden=%d must be divisible by heads=%d", hidden, heads)
	}
	if inputs[4] == nil || len(inputs[4].Shape) != 2 || inputs[4].Shape[0] <= 0 || inputs[4].Shape[1] != hidden {
		return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT position_embeddings must have shape [max_positions, %d]", hidden)
	}
	maxPositions := inputs[4].Shape[0]
	if inputs[5] == nil || len(inputs[5].Shape) != 2 || inputs[5].Shape[0] <= 0 || inputs[5].Shape[1] != hidden {
		return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT token_type_embeddings must have shape [type_vocab, %d]", hidden)
	}
	typeVocab := inputs[5].Shape[0]
	if inputs[0].Shape[1] > maxPositions {
		return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT sequence length %d exceeds max_positions %d", inputs[0].Shape[1], maxPositions)
	}

	// Validate input ID ranges dynamically against inferred vocab/maxPositions/typeVocab.
	tokens := inputs[0].Shape[1]
	for i, tokenID := range inputs[0].I32 {
		if tokenID < 0 || int(tokenID) >= vocab {
			return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT input_ids[%d]=%d out of range [0,%d)", i, tokenID, vocab)
		}
		if posID := i % tokens; posID < 0 || posID >= maxPositions {
			return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT position_id[%d]=%d out of range [0,%d)", i, posID, maxPositions)
		}
		if typeID := inputs[2].I32[i]; typeID < 0 || int(typeID) >= typeVocab {
			return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT token_type_ids[%d]=%d out of range [0,%d)", i, typeID, typeVocab)
		}
		if mask := inputs[1].I32[i]; mask != 0 && mask != 1 {
			return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT attention_mask[%d]=%d is invalid, want 0 or 1", i, mask)
		}
	}

	interTensor := inputs[8+10]
	if interTensor == nil || len(interTensor.Shape) != 2 || interTensor.Shape[0] <= 0 || interTensor.Shape[1] != hidden {
		return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT encoder_layer_0_intermediate_weight must have shape [intermediate, %d]", hidden)
	}
	intermediate := interTensor.Shape[0]
	if raw := firstNonEmptyAttr(step.Attributes, "intermediate_size", "intermediate"); raw != "" {
		parsed, err := strconv.Atoi(raw)
		if err != nil || parsed <= 0 || parsed != intermediate {
			return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT intermediate_size attr %q does not match weight shape %d", raw, intermediate)
		}
	}

	if dflashKernel > 0 && hidden%dflashGroup != 0 {
		return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT hidden=%d must be divisible by dflash_conv_group_size=%d", hidden, dflashGroup)
	}

	cfg := genericBERTConfig{
		layers:                  layers,
		hidden:                  hidden,
		heads:                   heads,
		headDim:                 hidden / heads,
		intermediate:            intermediate,
		vocab:                   vocab,
		maxPositions:            maxPositions,
		typeVocab:               typeVocab,
		epsilon:                 epsilon,
		hiddenAct:               hiddenAct,
		pooling:                 pooling,
		normalization:           normalization,
		dflashConvKernelSize:    dflashKernel,
		dflashConvGroupSize:     dflashGroup,
		dflashConvBidirectional: dflashBidi,
		dflashTapLayerIDs:       tapLayerIDs,
	}

	type spec struct {
		slot     string
		shape    []int
		isMatrix bool
		role     bertCUDAWeightRole
	}
	expected := make([]spec, 0, len(inputs)-3)
	expected = append(expected,
		spec{"token_embeddings", []int{vocab, hidden}, false, bertCUDAWeightEmbedding},
		spec{"position_embeddings", []int{maxPositions, hidden}, false, bertCUDAWeightEmbedding},
		spec{"token_type_embeddings", []int{typeVocab, hidden}, false, bertCUDAWeightEmbedding},
		spec{"embedding_layernorm_weight", []int{hidden}, false, bertCUDAWeightVector},
		spec{"embedding_layernorm_bias", []int{hidden}, false, bertCUDAWeightVector},
	)
	for layer := 0; layer < layers; layer++ {
		prefix := fmt.Sprintf("encoder_layer_%d_", layer)
		expected = append(expected,
			spec{prefix + "attention_query_weight", []int{hidden, hidden}, true, bertCUDAWeightDenseMatrix},
			spec{prefix + "attention_query_bias", []int{hidden}, false, bertCUDAWeightDenseBias},
			spec{prefix + "attention_key_weight", []int{hidden, hidden}, true, bertCUDAWeightDenseMatrix},
			spec{prefix + "attention_key_bias", []int{hidden}, false, bertCUDAWeightDenseBias},
			spec{prefix + "attention_value_weight", []int{hidden, hidden}, true, bertCUDAWeightDenseMatrix},
			spec{prefix + "attention_value_bias", []int{hidden}, false, bertCUDAWeightDenseBias},
			spec{prefix + "attention_output_weight", []int{hidden, hidden}, true, bertCUDAWeightDenseMatrix},
			spec{prefix + "attention_output_bias", []int{hidden}, false, bertCUDAWeightDenseBias},
			spec{prefix + "attention_layernorm_weight", []int{hidden}, false, bertCUDAWeightVector},
			spec{prefix + "attention_layernorm_bias", []int{hidden}, false, bertCUDAWeightVector},
			spec{prefix + "intermediate_weight", []int{intermediate, hidden}, true, bertCUDAWeightDenseMatrix},
			spec{prefix + "intermediate_bias", []int{intermediate}, false, bertCUDAWeightDenseBias},
			spec{prefix + "output_weight", []int{hidden, intermediate}, true, bertCUDAWeightDenseMatrix},
			spec{prefix + "output_bias", []int{hidden}, false, bertCUDAWeightDenseBias},
			spec{prefix + "output_layernorm_weight", []int{hidden}, false, bertCUDAWeightVector},
			spec{prefix + "output_layernorm_bias", []int{hidden}, false, bertCUDAWeightVector},
		)
		if dflashKernel > 0 {
			numGroups := hidden / dflashGroup
			projRows := 2 * dflashKernel * numGroups
			expected = append(expected,
				spec{prefix + "attention_conv_base_kernel", []int{2, dflashKernel, hidden}, false, bertCUDAWeightVector},
				spec{prefix + "attention_conv_kernel_proj_weight", []int{projRows, hidden}, true, bertCUDAWeightDenseMatrix},
				spec{prefix + "mlp_conv_base_kernel", []int{2, dflashKernel, hidden}, false, bertCUDAWeightVector},
				spec{prefix + "mlp_conv_kernel_proj_weight", []int{projRows, hidden}, true, bertCUDAWeightDenseMatrix},
			)
		}
	}
	if len(tapLayerIDs) > 0 {
		tapInDim := len(tapLayerIDs) * hidden
		expected = append(expected,
			spec{"dflash_tap_fusion_fc_weight", []int{hidden, tapInDim}, true, bertCUDAWeightDenseMatrix},
			spec{"dflash_tap_fusion_fc_bias", []int{hidden}, false, bertCUDAWeightDenseBias},
			spec{"dflash_tap_fusion_norm_weight", []int{hidden}, false, bertCUDAWeightVector},
			spec{"dflash_tap_fusion_norm_bias", []int{hidden}, false, bertCUDAWeightVector},
			spec{"dflash_tap_fusion_gate", []int{hidden}, false, bertCUDAWeightVector},
		)
	}

	bindings := make([]genericBERTWeightBinding, len(expected))
	seenNames := make(map[string]int, len(expected))
	for i, sp := range expected {
		idx := 3 + i
		if err := validateBGEFloatTensor(inputs[idx], sp.slot, sp.shape); err != nil {
			return genericBERTConfig{}, nil, err
		}
		name := "bert_generic:" + sp.slot
		if len(step.Inputs) == len(inputs) && step.Inputs[idx] != "" {
			name = "bert_generic:" + step.Inputs[idx]
		}
		if prev, dup := seenNames[name]; dup {
			return genericBERTConfig{}, nil, fmt.Errorf("cuda generic BERT duplicate weight name %q at inputs %d and %d", name, prev, idx)
		}
		seenNames[name] = idx
		bindings[i] = genericBERTWeightBinding{
			inputIndex: idx,
			name:       name,
			isMatrix:   sp.isMatrix,
			role:       sp.role,
		}
	}
	return cfg, bindings, nil
}

func bindGenericBERTResidentWeights(rt *deviceRuntime, bindings []genericBERTWeightBinding, inputs []*backend.Tensor, generation string) error {
	if rt.bertResidentCache == nil {
		rt.bertResidentCache = map[string]bertCUDAResidentBindingCache{}
	}
	useFastPtrCache := generation != "" && generation != "generic"
	var fastMap map[string]bertGenericFastBinding
	if useFastPtrCache {
		bertGenericCacheMu.Lock()
		fastMap = bertGenericBindingCache[rt]
		if fastMap == nil {
			fastMap = map[string]bertGenericFastBinding{}
			bertGenericBindingCache[rt] = fastMap
		}
		bertGenericCacheMu.Unlock()
	}
	for _, b := range bindings {
		tensor := inputs[b.inputIndex]
		var f32Ptr unsafe.Pointer
		f32Len := len(tensor.F32)
		if f32Len > 0 {
			f32Ptr = unsafe.Pointer(&tensor.F32[0])
		}
		stillBound := cachedResidentStillBound(rt, bertCUDAResidentWeight{Name: b.name, Role: b.role})
		if useFastPtrCache && stillBound && f32Ptr != nil {
			bertGenericCacheMu.Lock()
			fast, ok := fastMap[b.name]
			bertGenericCacheMu.Unlock()
			if ok &&
				fast.generation == generation &&
				fast.dtype == tensor.DType &&
				fast.f32Ptr == f32Ptr &&
				fast.f32Len == f32Len &&
				equalIntSlices(fast.shape, tensor.Shape) {
				continue
			}
		}
		bytes, err := checkedResidentTensorBytes(b.name, tensor)
		if err != nil {
			return err
		}
		fp, err := tensorF32ContentFingerprint(tensor)
		if err != nil {
			return fmt.Errorf("fingerprint %q: %w", b.name, err)
		}
		if cached, ok := rt.bertResidentCache[b.name]; ok &&
			stillBound &&
			cached.DType == tensor.DType &&
			cached.Fingerprint == fp &&
			cached.WeightSetGeneration == generation &&
			equalIntSlices(cached.Shape, tensor.Shape) {
			if useFastPtrCache && f32Ptr != nil {
				bertGenericCacheMu.Lock()
				fastMap[b.name] = bertGenericFastBinding{
					generation: generation,
					dtype:      tensor.DType,
					f32Ptr:     f32Ptr,
					f32Len:     f32Len,
					shape:      append([]int(nil), tensor.Shape...),
				}
				bertGenericCacheMu.Unlock()
			}
			continue
		}
		if b.isMatrix {
			if err := rt.bindMatMulRight(b.name, tensor); err != nil {
				return fmt.Errorf("bind generic BERT matrix %q: %w", b.name, err)
			}
		} else {
			if err := rt.bindBERTResidentTensor(b.name, tensor); err != nil {
				return fmt.Errorf("bind generic BERT tensor %q: %w", b.name, err)
			}
		}
		rt.bertResidentCache[b.name] = bertCUDAResidentBindingCache{
			DType:               tensor.DType,
			Shape:               append([]int(nil), tensor.Shape...),
			Fingerprint:         fp,
			WeightSetGeneration: generation,
			Bytes:               bytes,
		}
		if useFastPtrCache && f32Ptr != nil {
			bertGenericCacheMu.Lock()
			fastMap[b.name] = bertGenericFastBinding{
				generation: generation,
				dtype:      tensor.DType,
				f32Ptr:     f32Ptr,
				f32Len:     f32Len,
				shape:      append([]int(nil), tensor.Shape...),
			}
			bertGenericCacheMu.Unlock()
		}
	}
	return nil
}

func firstNonEmptyAttr(attrs map[string]string, keys ...string) string {
	if attrs == nil {
		return ""
	}
	for _, k := range keys {
		if v := attrs[k]; v != "" {
			return v
		}
	}
	return ""
}
