//go:build linux && cgo

package cuda

import (
	"fmt"
	"math"
	"os"
	"strings"
	"sync"
	"unsafe"

	/*
		#cgo CFLAGS: -I/usr/local/cuda/include
		#include <cuda.h>
	*/
	"C"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
)

const bertFastInferKernelSource = `
typedef unsigned short eos_bf16;

__device__ __forceinline__ float bf16_to_f32(eos_bf16 v) {
    unsigned int u = ((unsigned int)v) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ eos_bf16 f32_to_bf16(float f) {
    unsigned int bits = __float_as_uint(f);
    unsigned int lsb = (bits >> 16) & 1u;
    unsigned int rounding_bias = 0x7FFFu + lsb;
    bits += rounding_bias;
    return (eos_bf16)(bits >> 16);
}

__device__ __forceinline__ float load_f32(const float* p, int idx) { return p[idx]; }
__device__ __forceinline__ float load_f32(const eos_bf16* p, int idx) { return bf16_to_f32(p[idx]); }
__device__ __forceinline__ void store_f32(float* p, int idx, float v) { p[idx] = v; }
__device__ __forceinline__ void store_f32(eos_bf16* p, int idx, float v) { p[idx] = f32_to_bf16(v); }

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    v = warp_reduce_sum(v);
    if (lane == 0) {
        smem[warp] = v;
    }
    __syncthreads();
    float out = 0.0f;
    if (warp == 0) {
        int numWarps = (int)(blockDim.x >> 5);
        out = (lane < numWarps) ? smem[lane] : 0.0f;
        out = warp_reduce_sum(out);
        if (lane == 0) {
            smem[0] = out;
        }
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float bert_token_value(const float* table, int idx, int bits, float scale) {
    if (bits == 32) return table[idx];
    int q;
    if (bits == 8) {
        q = ((const signed char*)table)[idx];
    } else {
        int packed = ((const unsigned char*)table)[idx >> 1];
        q = (((packed >> ((idx & 1) * 4)) & 15) ^ 8) - 8;
    }
    // Match the host's dequantized FP32 value before adding position/type.
    return __fmul_rn((float)q, scale);
}

template<typename OutT>
__device__ __forceinline__ void bert_fast_embed_ln_impl(
    const int* inputIDs,
    const int* typeIDs,
    const float* tokEmb, const float* tokScales, int tokBits,
    const float* posEmb,
    const float* typeEmb,
    const float* lnW,
    const float* lnB,
    OutT* out,
    int rows,
    int tokens,
    int hidden,
    float eps
) {
    int r = (int)blockIdx.x;
    if (r >= rows) return;
    int tid = (int)threadIdx.x;
    int t = r % tokens;
    int token = inputIDs[r];
    int tokBase = token * hidden;
    float tokScale = tokBits == 32 ? 1.0f : tokScales[token];
    int posBase = t * hidden;
    int typeBase = typeIDs[r] * hidden;
    int outBase = r * hidden;

    __shared__ float smem[8];
    float localSum = 0.0f;

    if (hidden <= 4096) {
        float regs[16];
        int it = 0;
        for (int d = tid; d < hidden; d += (int)blockDim.x, ++it) {
            float v = bert_token_value(tokEmb, tokBase + d, tokBits, tokScale) + posEmb[posBase + d] + typeEmb[typeBase + d];
            regs[it] = v;
            localSum += v;
        }
        float mean = block_reduce_sum(localSum, smem) / (float)hidden;
        float varSum = 0.0f;
        it = 0;
        for (int d = tid; d < hidden; d += (int)blockDim.x, ++it) {
            float diff = regs[it] - mean;
            regs[it] = diff;
            varSum += diff * diff;
        }
        float invStd = rsqrtf(block_reduce_sum(varSum, smem) / (float)hidden + eps);
        it = 0;
        for (int d = tid; d < hidden; d += (int)blockDim.x, ++it) {
            store_f32(out, outBase + d, regs[it] * invStd * lnW[d] + lnB[d]);
        }
        return;
    }

    for (int d = tid; d < hidden; d += (int)blockDim.x) {
        localSum += bert_token_value(tokEmb, tokBase + d, tokBits, tokScale) + posEmb[posBase + d] + typeEmb[typeBase + d];
    }
    float mean = block_reduce_sum(localSum, smem) / (float)hidden;
    float varSum = 0.0f;
    for (int d = tid; d < hidden; d += (int)blockDim.x) {
        float diff = (bert_token_value(tokEmb, tokBase + d, tokBits, tokScale) + posEmb[posBase + d] + typeEmb[typeBase + d]) - mean;
        varSum += diff * diff;
    }
    float invStd = rsqrtf(block_reduce_sum(varSum, smem) / (float)hidden + eps);
    for (int d = tid; d < hidden; d += (int)blockDim.x) {
        float diff = (bert_token_value(tokEmb, tokBase + d, tokBits, tokScale) + posEmb[posBase + d] + typeEmb[typeBase + d]) - mean;
        store_f32(out, outBase + d, diff * invStd * lnW[d] + lnB[d]);
    }
}

extern "C" __global__ void eos_bert_fast_embed_ln_bf16(
    const int* inputIDs, const int* typeIDs,
    const float* tokEmb, const float* tokScales, int tokBits, const float* posEmb, const float* typeEmb,
    const float* lnW, const float* lnB, eos_bf16* out,
    int rows, int tokens, int hidden, float eps
) {
    bert_fast_embed_ln_impl(inputIDs, typeIDs, tokEmb, tokScales, tokBits, posEmb, typeEmb, lnW, lnB, out, rows, tokens, hidden, eps);
}

extern "C" __global__ void eos_bert_fast_embed_ln_f32(
    const int* inputIDs, const int* typeIDs,
    const float* tokEmb, const float* tokScales, int tokBits, const float* posEmb, const float* typeEmb,
    const float* lnW, const float* lnB, float* out,
    int rows, int tokens, int hidden, float eps
) {
    bert_fast_embed_ln_impl(inputIDs, typeIDs, tokEmb, tokScales, tokBits, posEmb, typeEmb, lnW, lnB, out, rows, tokens, hidden, eps);
}

template<typename ScalarT>
__device__ __forceinline__ void bert_fast_qkv_split_bias_impl(
    const ScalarT* qkv,
    const float* bQKV,
    ScalarT* Q,
    ScalarT* K,
    ScalarT* V,
    int rows,
    int hidden
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = rows * hidden;
    if (idx >= total) return;
    int r = idx / hidden;
    int c = idx - r * hidden;
    int srcBase = r * (3 * hidden) + c;
    store_f32(Q, idx, load_f32(qkv, srcBase) + bQKV[c]);
    store_f32(K, idx, load_f32(qkv, srcBase + hidden) + bQKV[hidden + c]);
    store_f32(V, idx, load_f32(qkv, srcBase + 2 * hidden) + bQKV[2 * hidden + c]);
}

extern "C" __global__ void eos_bert_fast_qkv_split_bias_bf16(
    const eos_bf16* qkv, const float* bQKV, eos_bf16* Q, eos_bf16* K, eos_bf16* V, int rows, int hidden
) {
    bert_fast_qkv_split_bias_impl(qkv, bQKV, Q, K, V, rows, hidden);
}

extern "C" __global__ void eos_bert_fast_qkv_split_bias_f32(
    const float* qkv, const float* bQKV, float* Q, float* K, float* V, int rows, int hidden
) {
    bert_fast_qkv_split_bias_impl(qkv, bQKV, Q, K, V, rows, hidden);
}

template<typename ScalarT>
__device__ __forceinline__ void bert_fast_bias_res_ln_impl(
    const ScalarT* proj,
    const float* bias,
    const ScalarT* residual,
    const float* lnW,
    const float* lnB,
    ScalarT* out,
    int rows,
    int hidden,
    float eps
) {
    int r = (int)blockIdx.x;
    if (r >= rows) return;
    int tid = (int)threadIdx.x;
    int base = r * hidden;

    __shared__ float smem[8];
    float localSum = 0.0f;

    if (hidden <= 4096) {
        float regs[16];
        int it = 0;
        for (int d = tid; d < hidden; d += (int)blockDim.x, ++it) {
            float v = load_f32(proj, base + d) + bias[d] + load_f32(residual, base + d);
            regs[it] = v;
            localSum += v;
        }
        float mean = block_reduce_sum(localSum, smem) / (float)hidden;
        float varSum = 0.0f;
        it = 0;
        for (int d = tid; d < hidden; d += (int)blockDim.x, ++it) {
            float diff = regs[it] - mean;
            regs[it] = diff;
            varSum += diff * diff;
        }
        float invStd = rsqrtf(block_reduce_sum(varSum, smem) / (float)hidden + eps);
        it = 0;
        for (int d = tid; d < hidden; d += (int)blockDim.x, ++it) {
            store_f32(out, base + d, regs[it] * invStd * lnW[d] + lnB[d]);
        }
        return;
    }

    for (int d = tid; d < hidden; d += (int)blockDim.x) {
        localSum += load_f32(proj, base + d) + bias[d] + load_f32(residual, base + d);
    }
    float mean = block_reduce_sum(localSum, smem) / (float)hidden;
    float varSum = 0.0f;
    for (int d = tid; d < hidden; d += (int)blockDim.x) {
        float diff = (load_f32(proj, base + d) + bias[d] + load_f32(residual, base + d)) - mean;
        varSum += diff * diff;
    }
    float invStd = rsqrtf(block_reduce_sum(varSum, smem) / (float)hidden + eps);
    for (int d = tid; d < hidden; d += (int)blockDim.x) {
        float diff = (load_f32(proj, base + d) + bias[d] + load_f32(residual, base + d)) - mean;
        store_f32(out, base + d, diff * invStd * lnW[d] + lnB[d]);
    }
}

extern "C" __global__ void eos_bert_fast_bias_res_ln_bf16(
    const eos_bf16* proj, const float* bias, const eos_bf16* residual,
    const float* lnW, const float* lnB, eos_bf16* out,
    int rows, int hidden, float eps
) {
    bert_fast_bias_res_ln_impl(proj, bias, residual, lnW, lnB, out, rows, hidden, eps);
}

extern "C" __global__ void eos_bert_fast_bias_res_ln_f32(
    const float* proj, const float* bias, const float* residual,
    const float* lnW, const float* lnB, float* out,
    int rows, int hidden, float eps
) {
    bert_fast_bias_res_ln_impl(proj, bias, residual, lnW, lnB, out, rows, hidden, eps);
}

template<typename ScalarT>
__device__ __forceinline__ void bert_fast_bias_gelu_impl(
    ScalarT* buf,
    const float* bias,
    int total,
    int dim
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total) return;
    int c = idx % dim;
    float x = load_f32(buf, idx) + bias[c];
    float y = 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
    store_f32(buf, idx, y);
}

extern "C" __global__ void eos_bert_fast_bias_gelu_bf16(eos_bf16* buf, const float* bias, int total, int dim) {
    bert_fast_bias_gelu_impl(buf, bias, total, dim);
}

extern "C" __global__ void eos_bert_fast_bias_gelu_f32(float* buf, const float* bias, int total, int dim) {
    bert_fast_bias_gelu_impl(buf, bias, total, dim);
}

template<typename InT>
__device__ __forceinline__ void bert_fast_pool_l2_impl(
    const InT* hiddenStates,
    const int* mask,
    float* out,
    int batch,
    int tokens,
    int hidden,
    int isCLS
) {
    int b = (int)blockIdx.x;
    if (b >= batch) return;
    int tid = (int)threadIdx.x;
    __shared__ float smem[8];

    int count = 1;
    if (!isCLS) {
        int c = 0;
        int mBase = b * tokens;
        for (int t = 0; t < tokens; ++t) {
            if (mask[mBase + t] != 0) c++;
        }
        count = c > 0 ? c : 1;
    }

    float localNormSq = 0.0f;
    if (hidden <= 4096) {
        float regs[16];
        int it = 0;
        for (int d = tid; d < hidden; d += (int)blockDim.x, ++it) {
            float v = 0.0f;
            if (isCLS) {
                v = load_f32(hiddenStates, b * tokens * hidden + d);
            } else {
                float acc = 0.0f;
                int mBase = b * tokens;
                int hBase = b * tokens * hidden + d;
                for (int t = 0; t < tokens; ++t) {
                    if (mask[mBase + t] != 0) {
                        acc += load_f32(hiddenStates, hBase + t * hidden);
                    }
                }
                v = acc / (float)count;
            }
            regs[it] = v;
            localNormSq += v * v;
        }
        float norm = sqrtf(block_reduce_sum(localNormSq, smem));
        float scale = (norm > 0.0f) ? (1.0f / norm) : 0.0f;
        it = 0;
        int outBase = b * hidden;
        for (int d = tid; d < hidden; d += (int)blockDim.x, ++it) {
            out[outBase + d] = regs[it] * scale;
        }
        return;
    }

    int outBase = b * hidden;
    for (int d = tid; d < hidden; d += (int)blockDim.x) {
        float v = 0.0f;
        if (isCLS) {
            v = load_f32(hiddenStates, b * tokens * hidden + d);
        } else {
            float acc = 0.0f;
            int mBase = b * tokens;
            int hBase = b * tokens * hidden + d;
            for (int t = 0; t < tokens; ++t) {
                if (mask[mBase + t] != 0) {
                    acc += load_f32(hiddenStates, hBase + t * hidden);
                }
            }
            v = acc / (float)count;
        }
        out[outBase + d] = v;
        localNormSq += v * v;
    }
    float norm = sqrtf(block_reduce_sum(localNormSq, smem));
    float scale = (norm > 0.0f) ? (1.0f / norm) : 0.0f;
    for (int d = tid; d < hidden; d += (int)blockDim.x) {
        out[outBase + d] *= scale;
    }
}

extern "C" __global__ void eos_bert_fast_pool_l2_bf16_to_f32(
    const eos_bf16* hiddenStates, const int* mask, float* out,
    int batch, int tokens, int hidden, int isCLS
) {
    bert_fast_pool_l2_impl(hiddenStates, mask, out, batch, tokens, hidden, isCLS);
}

extern "C" __global__ void eos_bert_fast_pool_l2_f32_to_f32(
    const float* hiddenStates, const int* mask, float* out,
    int batch, int tokens, int hidden, int isCLS
) {
    bert_fast_pool_l2_impl(hiddenStates, mask, out, batch, tokens, hidden, isCLS);
}
`

type bertFastInferKernelKind int

const (
	bfkEmbedLNBF16 bertFastInferKernelKind = iota
	bfkEmbedLNF32
	bfkQKVSplitBiasBF16
	bfkQKVSplitBiasF32
	bfkBiasResLNBF16
	bfkBiasResLNF32
	bfkBiasGELUBF16
	bfkBiasGELUF32
	bfkPoolL2BF16
	bfkPoolL2F32
	bfkCount
)

var bertFastInferKernelNames = [bfkCount]string{
	bfkEmbedLNBF16:      "eos_bert_fast_embed_ln_bf16",
	bfkEmbedLNF32:       "eos_bert_fast_embed_ln_f32",
	bfkQKVSplitBiasBF16: "eos_bert_fast_qkv_split_bias_bf16",
	bfkQKVSplitBiasF32:  "eos_bert_fast_qkv_split_bias_f32",
	bfkBiasResLNBF16:    "eos_bert_fast_bias_res_ln_bf16",
	bfkBiasResLNF32:     "eos_bert_fast_bias_res_ln_f32",
	bfkBiasGELUBF16:     "eos_bert_fast_bias_gelu_bf16",
	bfkBiasGELUF32:      "eos_bert_fast_bias_gelu_f32",
	bfkPoolL2BF16:       "eos_bert_fast_pool_l2_bf16_to_f32",
	bfkPoolL2F32:        "eos_bert_fast_pool_l2_f32_to_f32",
}

type fastBERTLayerResident struct {
	wQKV uint64 // BF16 or FP32: [3*H, H]
	bQKV uint64 // FP32: [3*H]
	wO   uint64 // BF16 or FP32: [H, H]
	bO   uint64 // FP32: [H]
	ln1W uint64 // FP32: [H]
	ln1B uint64 // FP32: [H]
	wFF1 uint64 // BF16 or FP32: [inter, H]
	bFF1 uint64 // FP32: [inter]
	wFF2 uint64 // BF16 or FP32: [H, inter]
	bFF2 uint64 // FP32: [H]
	ln2W uint64 // FP32: [H]
	ln2B uint64 // FP32: [H]
}

type fastBERTModelKey struct {
	tokenMode  string
	generation string
	precision  string
	layers     int
	hidden     int
	heads      int
	inter      int
	vocab      int
	maxPos     int
	typeVocab  int
	tokPtr     uintptr
	q0Ptr      uintptr
}

type fastBERTWeights struct {
	ptrs        []uint64
	deviceBytes int
	mapped      unsafe.Pointer
	pinnedBytes int
}

type fastBERTModelResident struct {
	key       fastBERTModelKey
	weights   fastBERTWeights
	tokBits   int
	tokBytes  int
	tokScales uint64
	lastUsed  uint64
	tokEmb    uint64
	posEmb    uint64
	typeEmb   uint64
	embLNW    uint64
	embLNB    uint64
	layers    []fastBERTLayerResident
}

type fastBERTScratchSlot struct {
	ptr      uint64
	capacity int // in bytes
}

type fastBERTGraphKey struct {
	modelGen  string
	modelKey  fastBERTModelKey
	precision string
	batch     int
	tokens    int
	maxSeqLen int
	isCLS     bool
	eps       float32
}

type fastBERTGraphEntry struct {
	key      fastBERTGraphKey
	graph    *cudaGraph
	lastUsed uint64
}

const fastBERTMaxGraphs = 8

type fastBERTInferenceState struct {
	rt       *deviceRuntime
	lt       *FastCublasLt
	fk       *FastKernels
	inferMod *fastCustomModule
	kudaPool *fastCustomModule

	useClock          uint64
	models            map[fastBERTModelKey]*fastBERTModelResident
	scratch           map[string]fastBERTScratchSlot
	scratchGen        uint64
	graphClock        uint64
	graphScratchGen   uint64
	graphWorkspacePtr uint64
	graphs            map[fastBERTGraphKey]*fastBERTGraphEntry
}

const fastBERTMaxResidentModels = 8

var (
	fastBERTStateMu    sync.Mutex
	fastBERTStateCache = map[*deviceRuntime]*fastBERTInferenceState{}
)

func resolveFastBERTPrecision(rt *deviceRuntime) string {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("EOS_BERT_CUDA_PRECISION"))) {
	case "fp32", "f32":
		return "fp32"
	case "bf16":
		if rt != nil && rt.ptr != nil && int(rt.ptr.major) >= 8 {
			return "bf16"
		}
		return "fp32"
	case "tf32":
		if rt != nil && rt.ptr != nil && int(rt.ptr.major) >= 8 {
			return "tf32"
		}
		return "fp32"
	default:
		if rt != nil && rt.ptr != nil && int(rt.ptr.major) >= 8 {
			return "tf32"
		}
		return "fp32"
	}
}

func cleanupFastBERTInferenceState(rt *deviceRuntime) {
	if rt == nil {
		return
	}
	fastBERTStateMu.Lock()
	st := fastBERTStateCache[rt]
	delete(fastBERTStateCache, rt)
	fastBERTStateMu.Unlock()
	if st != nil {
		st.close()
	}
}

func getFastBERTInferenceState(rt *deviceRuntime) (*fastBERTInferenceState, error) {
	fastBERTStateMu.Lock()
	st := fastBERTStateCache[rt]
	fastBERTStateMu.Unlock()
	if st != nil {
		return st, nil
	}

	lt, err := newFastCublasLt(rt, 0)
	if err != nil {
		return nil, err
	}
	fk, err := NewFastKernels(rt)
	if err != nil {
		lt.Close()
		return nil, err
	}

	mod, err := compileFastCustomModule(rt, bertFastInferKernelSource, bertFastInferKernelNames[:])
	if err != nil {
		fk.Close()
		lt.Close()
		return nil, err
	}

	created := &fastBERTInferenceState{
		rt:       rt,
		lt:       lt,
		fk:       fk,
		inferMod: mod,
		models:   map[fastBERTModelKey]*fastBERTModelResident{},
		scratch:  map[string]fastBERTScratchSlot{},
		graphs:   map[fastBERTGraphKey]*fastBERTGraphEntry{},
	}
	// Bind before graph capture and keep the module alive for every replay.
	if os.Getenv("EOS_KUDA") == "all" {
		ptx, err := decompressPTX(kudaReadoutPTX)
		if err != nil {
			created.close()
			return nil, err
		}
		created.kudaPool, err = newFastCustomModule(rt, ptx, []string{"kd_masked_mean_l2"}, true)
		if err != nil {
			created.close()
			return nil, fmt.Errorf("load Kuda embedding pooling: %w", err)
		}
	}
	fastBERTStateMu.Lock()
	if existing := fastBERTStateCache[rt]; existing != nil {
		fastBERTStateMu.Unlock()
		created.close()
		return existing, nil
	}
	fastBERTStateCache[rt] = created
	fastBERTStateMu.Unlock()
	return created, nil
}

func (st *fastBERTInferenceState) clearGraphs() {
	if st == nil || len(st.graphs) == 0 {
		return
	}
	for k, entry := range st.graphs {
		if entry != nil && entry.graph != nil {
			entry.graph.destroy()
		}
		delete(st.graphs, k)
	}
}

func (st *fastBERTInferenceState) clearGraphsForModel(modelKey fastBERTModelKey) {
	if st == nil || len(st.graphs) == 0 {
		return
	}
	for k, entry := range st.graphs {
		if k.modelKey == modelKey {
			if entry != nil && entry.graph != nil {
				entry.graph.destroy()
			}
			delete(st.graphs, k)
		}
	}
}

func (st *fastBERTInferenceState) putGraph(key fastBERTGraphKey, g *cudaGraph) {
	if st == nil || g == nil {
		return
	}
	if st.graphs == nil {
		st.graphs = map[fastBERTGraphKey]*fastBERTGraphEntry{}
	}
	if existing, ok := st.graphs[key]; ok {
		if existing != nil && existing.graph != nil {
			existing.graph.destroy()
		}
		delete(st.graphs, key)
	}
	for len(st.graphs) >= fastBERTMaxGraphs {
		var oldestKey fastBERTGraphKey
		var oldest *fastBERTGraphEntry
		for k, entry := range st.graphs {
			if oldest == nil || entry.lastUsed < oldest.lastUsed {
				oldest = entry
				oldestKey = k
			}
		}
		if oldest == nil {
			break
		}
		if oldest.graph != nil {
			oldest.graph.destroy()
		}
		delete(st.graphs, oldestKey)
	}
	st.graphClock++
	st.graphs[key] = &fastBERTGraphEntry{
		key:      key,
		graph:    g,
		lastUsed: st.graphClock,
	}
}

func (st *fastBERTInferenceState) close() {
	if st == nil {
		return
	}
	st.clearGraphs()
	if st.fk != nil {
		for k, slot := range st.scratch {
			st.fk.Free(slot.ptr)
			delete(st.scratch, k)
		}
		for k, model := range st.models {
			st.releaseWeights(model.weights)
			delete(st.models, k)
		}
	}
	if st.kudaPool != nil {
		st.kudaPool.Close()
		st.kudaPool = nil
	}
	if st.inferMod != nil {
		st.inferMod.Close()
		st.inferMod = nil
	}
	if st.fk != nil {
		st.fk.Close()
		st.fk = nil
	}
	if st.lt != nil {
		st.lt.Close()
		st.lt = nil
	}
}

func (st *fastBERTInferenceState) ensureScratchBytes(name string, neededBytes int) (uint64, error) {
	if neededBytes <= 0 {
		neededBytes = 4
	}
	slot := st.scratch[name]
	if slot.ptr != 0 && slot.capacity >= neededBytes {
		return slot.ptr, nil
	}
	if slot.ptr != 0 {
		st.fk.Free(slot.ptr)
	}
	elems := (neededBytes + 3) / 4
	p, err := st.fk.AllocF32(elems)
	if err != nil {
		delete(st.scratch, name)
		return 0, err
	}
	st.scratch[name] = fastBERTScratchSlot{ptr: p, capacity: elems * 4}
	st.scratchGen++
	return p, nil
}

func (st *fastBERTInferenceState) uploadTensorAsF32(data []float32, track *fastBERTWeights) (uint64, error) {
	ptr, err := st.fk.UploadF32(data)
	if err != nil {
		return 0, err
	}
	track.ptrs = append(track.ptrs, ptr)
	track.deviceBytes += len(data) * 4
	return ptr, nil
}

func (st *fastBERTInferenceState) uploadTensorAsWeights(data []float32, bf16 bool, track *fastBERTWeights) (uint64, error) {
	if !bf16 {
		return st.uploadTensorAsF32(data, track)
	}
	tmpF32, err := st.fk.UploadF32(data)
	if err != nil {
		return 0, err
	}
	defer st.fk.Free(tmpF32)
	dst, err := st.fk.AllocBF16(len(data))
	if err != nil {
		return 0, err
	}
	if err := st.fk.F32ToBF16(st.fk.Stream(), tmpF32, dst, len(data)); err != nil {
		st.fk.Free(dst)
		return 0, err
	}
	if err := st.fk.Sync(); err != nil {
		st.fk.Free(dst)
		return 0, err
	}
	track.ptrs = append(track.ptrs, dst)
	track.deviceBytes += len(data) * 2
	return dst, nil
}

func (st *fastBERTInferenceState) releaseWeights(w fastBERTWeights) {
	for _, p := range w.ptrs {
		st.fk.Free(p)
	}
	if w.mapped != nil {
		st.rt.unmapBERTTable(w.mapped)
	}
}

func (st *fastBERTInferenceState) bindTokens(m *fastBERTModelResident, data []float32) error {
	var words []int32
	m.tokBits = 32
	if m.key.tokenMode != "fp32" {
		words, m.tokBits = packBERTTokenTable(data, m.key.hidden)
	}
	src := unsafe.Pointer(unsafe.SliceData(data))
	m.tokBytes = len(data) * 4
	if words != nil {
		src = unsafe.Pointer(unsafe.SliceData(words))
		m.tokBytes = len(words) * 4
	}
	var err error
	switch {
	case m.key.tokenMode == "mapped":
		m.weights.mapped, m.tokEmb, err = st.rt.mapBERTTable(src, m.tokBytes)
		if err == nil {
			m.weights.pinnedBytes = m.tokBytes
		}
	case words != nil:
		m.tokEmb, err = st.fk.UploadI32(words)
		if err == nil {
			m.weights.ptrs = append(m.weights.ptrs, m.tokEmb)
			m.weights.deviceBytes += m.tokBytes
		}
	default:
		m.tokEmb, err = st.uploadTensorAsF32(data, &m.weights)
	}
	if err == nil && words != nil {
		m.tokScales = m.tokEmb + uint64((len(words)-m.key.vocab)*4)
	}
	return err
}

func (st *fastBERTInferenceState) getOrBindModel(cfg genericBERTConfig, inputs []*backend.Tensor, generation, precision string) (*fastBERTModelResident, error) {
	tokT := inputs[3]
	q0T := inputs[8]
	var tokPtr, q0Ptr uintptr
	if len(tokT.F32) > 0 {
		tokPtr = uintptr(unsafe.Pointer(&tokT.F32[0]))
	}
	if len(q0T.F32) > 0 {
		q0Ptr = uintptr(unsafe.Pointer(&q0T.F32[0]))
	}
	tokenMode := strings.ToLower(strings.TrimSpace(os.Getenv("EOS_BERT_CUDA_TOKEN_TABLE")))
	switch tokenMode {
	case "", "auto":
		tokenMode = "auto"
	case "fp32", "mapped":
	default:
		return nil, fmt.Errorf("cuda: EOS_BERT_CUDA_TOKEN_TABLE must be auto, fp32 or mapped, got %q", tokenMode)
	}
	key := fastBERTModelKey{
		tokenMode:  tokenMode,
		generation: generation,
		precision:  precision,
		layers:     cfg.layers,
		hidden:     cfg.hidden,
		heads:      cfg.heads,
		inter:      cfg.intermediate,
		vocab:      cfg.vocab,
		maxPos:     cfg.maxPositions,
		typeVocab:  cfg.typeVocab,
		tokPtr:     tokPtr,
		q0Ptr:      q0Ptr,
	}
	st.useClock++
	if m, ok := st.models[key]; ok {
		m.lastUsed = st.useClock
		return m, nil
	}

	if len(st.models) >= fastBERTMaxResidentModels {
		var oldestKey fastBERTModelKey
		var oldest *fastBERTModelResident
		for k, m := range st.models {
			if oldest == nil || m.lastUsed < oldest.lastUsed {
				oldest = m
				oldestKey = k
			}
		}
		if oldest != nil {
			st.clearGraphsForModel(oldestKey)
			st.releaseWeights(oldest.weights)
			delete(st.models, oldestKey)
		}
	}

	resident := &fastBERTModelResident{key: key, lastUsed: st.useClock}
	weights := &resident.weights
	// A failed bind must release both driver allocations and pinned memory.
	bound := false
	defer func() {
		if !bound {
			st.releaseWeights(*weights)
		}
	}()
	if err := st.bindTokens(resident, tokT.F32); err != nil {
		return nil, err
	}
	posEmb, err := st.uploadTensorAsF32(inputs[4].F32, weights)
	if err != nil {
		return nil, err
	}
	typeEmb, err := st.uploadTensorAsF32(inputs[5].F32, weights)
	if err != nil {
		return nil, err
	}
	embLNW, err := st.uploadTensorAsF32(inputs[6].F32, weights)
	if err != nil {
		return nil, err
	}
	embLNB, err := st.uploadTensorAsF32(inputs[7].F32, weights)
	if err != nil {
		return nil, err
	}

	bf16 := precision == "bf16"
	layers := make([]fastBERTLayerResident, cfg.layers)
	qkvMatScratch := make([]float32, 3*cfg.hidden*cfg.hidden)
	qkvBiasScratch := make([]float32, 3*cfg.hidden)
	hhSize := cfg.hidden * cfg.hidden

	for layer := 0; layer < cfg.layers; layer++ {
		base := 8 + layer*16
		copy(qkvMatScratch[0:hhSize], inputs[base+0].F32)
		copy(qkvMatScratch[hhSize:2*hhSize], inputs[base+2].F32)
		copy(qkvMatScratch[2*hhSize:3*hhSize], inputs[base+4].F32)
		wQKV, err := st.uploadTensorAsWeights(qkvMatScratch, bf16, weights)
		if err != nil {
			return nil, err
		}

		copy(qkvBiasScratch[0:cfg.hidden], inputs[base+1].F32)
		copy(qkvBiasScratch[cfg.hidden:2*cfg.hidden], inputs[base+3].F32)
		copy(qkvBiasScratch[2*cfg.hidden:3*cfg.hidden], inputs[base+5].F32)
		bQKV, err := st.uploadTensorAsF32(qkvBiasScratch, weights)
		if err != nil {
			return nil, err
		}

		wO, err := st.uploadTensorAsWeights(inputs[base+6].F32, bf16, weights)
		if err != nil {
			return nil, err
		}
		bO, err := st.uploadTensorAsF32(inputs[base+7].F32, weights)
		if err != nil {
			return nil, err
		}
		ln1W, err := st.uploadTensorAsF32(inputs[base+8].F32, weights)
		if err != nil {
			return nil, err
		}
		ln1B, err := st.uploadTensorAsF32(inputs[base+9].F32, weights)
		if err != nil {
			return nil, err
		}
		wFF1, err := st.uploadTensorAsWeights(inputs[base+10].F32, bf16, weights)
		if err != nil {
			return nil, err
		}
		bFF1, err := st.uploadTensorAsF32(inputs[base+11].F32, weights)
		if err != nil {
			return nil, err
		}
		wFF2, err := st.uploadTensorAsWeights(inputs[base+12].F32, bf16, weights)
		if err != nil {
			return nil, err
		}
		bFF2, err := st.uploadTensorAsF32(inputs[base+13].F32, weights)
		if err != nil {
			return nil, err
		}
		ln2W, err := st.uploadTensorAsF32(inputs[base+14].F32, weights)
		if err != nil {
			return nil, err
		}
		ln2B, err := st.uploadTensorAsF32(inputs[base+15].F32, weights)
		if err != nil {
			return nil, err
		}

		layers[layer] = fastBERTLayerResident{
			wQKV: wQKV,
			bQKV: bQKV,
			wO:   wO,
			bO:   bO,
			ln1W: ln1W,
			ln1B: ln1B,
			wFF1: wFF1,
			bFF1: bFF1,
			wFF2: wFF2,
			bFF2: bFF2,
			ln2W: ln2W,
			ln2B: ln2B,
		}
	}

	resident.posEmb = posEmb
	resident.typeEmb = typeEmb
	resident.embLNW = embLNW
	resident.embLNB = embLNB
	resident.layers = layers
	bound = true
	st.models[key] = resident
	return resident, nil
}

func extractRightPaddedSeqLens(mask []int32, batch, tokens int) ([]int32, bool) {
	seqLens := make([]int32, batch)
	for b := 0; b < batch; b++ {
		base := b * tokens
		seenZero := false
		active := int32(0)
		for t := 0; t < tokens; t++ {
			v := mask[base+t]
			if v == 1 {
				if seenZero {
					return nil, false
				}
				active++
			} else {
				seenZero = true
			}
		}
		seqLens[b] = active
	}
	return seqLens, true
}

// Kernel launches use fastCustomModule.LaunchTyped1D with flat C args (zero Go pointers passed to cgo).

func runFastBERTCUDA(rt *deviceRuntime, mod *eosartifact.Module, cfg genericBERTConfig, inputs []*backend.Tensor, precision string, memory *backend.BERTMemoryStats) (*backend.Tensor, bool, error) {
	if rt == nil || rt.ptr == nil {
		return nil, false, fmt.Errorf("cuda fast BERT executor: runtime is not initialized")
	}
	if cfg.headDim > 256 || cfg.hidden%8 != 0 || cfg.intermediate%8 != 0 {
		return nil, false, nil
	}

	inputIDs, attentionMask, tokenTypeIDs := inputs[0], inputs[1], inputs[2]
	batch, tokens := inputIDs.Shape[0], inputIDs.Shape[1]
	seqLens, rightPadded := extractRightPaddedSeqLens(attentionMask.I32, batch, tokens)
	if !rightPadded {
		return nil, false, nil
	}

	st, err := getFastBERTInferenceState(rt)
	if err != nil {
		return nil, false, err
	}

	generation := "generic"
	if mod != nil {
		if gen := moduleStringMetadata(mod, "pretrained_bert_package_weight_set_generation"); gen != "" {
			generation = gen
		}
	}
	modelRes, err := st.getOrBindModel(cfg, inputs, generation, precision)
	if err != nil {
		return nil, true, err
	}

	rows, err := checkedProduct("cuda fast BERT rows", batch, tokens)
	if err != nil {
		return nil, true, err
	}
	hiddenElements, err := checkedProduct("cuda fast BERT hidden elements", rows, cfg.hidden)
	if err != nil {
		return nil, true, err
	}
	qkvElements, err := checkedProduct("cuda fast BERT qkv elements", rows, 3*cfg.hidden)
	if err != nil {
		return nil, true, err
	}
	intermediateElements, err := checkedProduct("cuda fast BERT intermediate elements", rows, cfg.intermediate)
	if err != nil {
		return nil, true, err
	}
	finalElements, err := checkedProduct("cuda fast BERT final elements", batch, cfg.hidden)
	if err != nil {
		return nil, true, err
	}

	bf16 := precision == "bf16"
	elemBytes := 4
	if bf16 {
		elemBytes = 2
	}

	inputPtr, err := st.ensureScratchBytes("input_ids", rows*4)
	if err != nil {
		return nil, true, err
	}
	maskPtr, err := st.ensureScratchBytes("mask", rows*4)
	if err != nil {
		return nil, true, err
	}
	typePtr, err := st.ensureScratchBytes("type_ids", rows*4)
	if err != nil {
		return nil, true, err
	}
	seqLensPtr, err := st.ensureScratchBytes("seqlens", batch*4)
	if err != nil {
		return nil, true, err
	}
	// All consumers use the same stream. The fused QKV product dies at
	// split, its storage then holds attention context, then the MLP.
	// The residual survives until the first layer norm only. The second
	// layer norm writes the next layer's input back to that same slot.
	hidden, err := st.ensureScratchBytes("hidden", hiddenElements*elemBytes)
	if err != nil {
		return nil, true, err
	}
	work, err := st.ensureScratchBytes("projection", max(qkvElements, intermediateElements)*elemBytes)
	if err != nil {
		return nil, true, err
	}
	qkvBuf, contextBuf, interBuf := work, work, work
	qBuf, err := st.ensureScratchBytes("q", hiddenElements*elemBytes)
	if err != nil {
		return nil, true, err
	}
	kBuf, err := st.ensureScratchBytes("k", hiddenElements*elemBytes)
	if err != nil {
		return nil, true, err
	}
	vBuf, err := st.ensureScratchBytes("v", hiddenElements*elemBytes)
	if err != nil {
		return nil, true, err
	}
	// Flash attention is the last reader of Q, K and V.
	attnProjBuf, attnLayerBuf, outProjBuf := qBuf, kBuf, vBuf
	finalBuf, err := st.ensureScratchBytes("final_f32", finalElements*4)
	if err != nil {
		return nil, true, err
	}

	if err := rt.copyInt32ToBuffer(C.CUdeviceptr(inputPtr), inputIDs.I32); err != nil {
		return nil, true, err
	}
	if err := rt.copyInt32ToBuffer(C.CUdeviceptr(maskPtr), attentionMask.I32); err != nil {
		return nil, true, err
	}
	if err := rt.copyInt32ToBuffer(C.CUdeviceptr(typePtr), tokenTypeIDs.I32); err != nil {
		return nil, true, err
	}
	if err := rt.copyInt32ToBuffer(C.CUdeviceptr(seqLensPtr), seqLens); err != nil {
		return nil, true, err
	}

	stream := st.fk.Stream()
	matmul := func(a, b, c uint64, m, n, k int) error {
		if bf16 {
			return st.lt.MatMulBF16(stream, a, b, c, m, n, k, false, true, 1, 0)
		}
		return st.lt.MatMulTF32(stream, a, b, c, m, n, k, false, true, 1, 0)
	}

	embedFn := bfkEmbedLNF32
	splitFn := bfkQKVSplitBiasF32
	resLnFn := bfkBiasResLNF32
	geluFn := bfkBiasGELUF32
	poolFn := bfkPoolL2F32
	if bf16 {
		embedFn = bfkEmbedLNBF16
		splitFn = bfkQKVSplitBiasBF16
		resLnFn = bfkBiasResLNBF16
		geluFn = bfkBiasGELUBF16
		poolFn = bfkPoolL2BF16
	}

	isCLSInt := 0
	if cfg.pooling == "cls" {
		isCLSInt = 1
	}
	// TF32 matrix products leave FP32 activations. BF16 and CLS retain
	// their existing kernels, whose inputs have different semantics.
	useKudaPool := st.kudaPool != nil && !bf16 && cfg.pooling == "masked_mean"
	epsF32 := float32(cfg.epsilon)
	scale := float32(1.0 / math.Sqrt(float64(cfg.headDim)))
	splitGrid := uint32((hiddenElements + 255) / 256)
	geluGrid := uint32((intermediateElements + 255) / 256)

	enqueueForward := func() error {
		if err := st.inferMod.LaunchTyped1D(stream, int(embedFn), uint32(rows), 256, []fastTypedArg{
			fastPtrArg(inputPtr),
			fastPtrArg(typePtr),
			fastPtrArg(modelRes.tokEmb),
			fastPtrArg(modelRes.tokScales),
			fastIntArg(modelRes.tokBits),
			fastPtrArg(modelRes.posEmb),
			fastPtrArg(modelRes.typeEmb),
			fastPtrArg(modelRes.embLNW),
			fastPtrArg(modelRes.embLNB),
			fastPtrArg(hidden),
			fastIntArg(rows),
			fastIntArg(tokens),
			fastIntArg(cfg.hidden),
			fastFloatArg(epsF32),
		}); err != nil {
			return err
		}

		for i := 0; i < cfg.layers; i++ {
			lr := modelRes.layers[i]
			if err := matmul(hidden, lr.wQKV, qkvBuf, rows, 3*cfg.hidden, cfg.hidden); err != nil {
				return err
			}
			if err := st.inferMod.LaunchTyped1D(stream, int(splitFn), splitGrid, 256, []fastTypedArg{
				fastPtrArg(qkvBuf),
				fastPtrArg(lr.bQKV),
				fastPtrArg(qBuf),
				fastPtrArg(kBuf),
				fastPtrArg(vBuf),
				fastIntArg(rows),
				fastIntArg(cfg.hidden),
			}); err != nil {
				return err
			}
			if err := st.fk.FlashAttnFwd(
				stream,
				qBuf, kBuf, vBuf, contextBuf, 0, seqLensPtr,
				batch, tokens, cfg.heads, cfg.heads, cfg.headDim,
				scale, false, bf16,
			); err != nil {
				return err
			}
			if err := matmul(contextBuf, lr.wO, attnProjBuf, rows, cfg.hidden, cfg.hidden); err != nil {
				return err
			}
			if err := st.inferMod.LaunchTyped1D(stream, int(resLnFn), uint32(rows), 256, []fastTypedArg{
				fastPtrArg(attnProjBuf),
				fastPtrArg(lr.bO),
				fastPtrArg(hidden),
				fastPtrArg(lr.ln1W),
				fastPtrArg(lr.ln1B),
				fastPtrArg(attnLayerBuf),
				fastIntArg(rows),
				fastIntArg(cfg.hidden),
				fastFloatArg(epsF32),
			}); err != nil {
				return err
			}
			if err := matmul(attnLayerBuf, lr.wFF1, interBuf, rows, cfg.intermediate, cfg.hidden); err != nil {
				return err
			}
			if err := st.inferMod.LaunchTyped1D(stream, int(geluFn), geluGrid, 256, []fastTypedArg{
				fastPtrArg(interBuf),
				fastPtrArg(lr.bFF1),
				fastIntArg(intermediateElements),
				fastIntArg(cfg.intermediate),
			}); err != nil {
				return err
			}
			if err := matmul(interBuf, lr.wFF2, outProjBuf, rows, cfg.hidden, cfg.intermediate); err != nil {
				return err
			}
			if err := st.inferMod.LaunchTyped1D(stream, int(resLnFn), uint32(rows), 256, []fastTypedArg{
				fastPtrArg(outProjBuf),
				fastPtrArg(lr.bFF2),
				fastPtrArg(attnLayerBuf),
				fastPtrArg(lr.ln2W),
				fastPtrArg(lr.ln2B),
				fastPtrArg(hidden),
				fastIntArg(rows),
				fastIntArg(cfg.hidden),
				fastFloatArg(epsF32),
			}); err != nil {
				return err
			}
		}

		if useKudaPool {
			return st.kudaPool.LaunchTyped1D(stream, 0, uint32(batch), 128, []fastTypedArg{
				fastPtrArg(hidden), fastPtrArg(maskPtr), fastPtrArg(finalBuf),
				fastIntArg(batch), fastIntArg(tokens), fastIntArg(cfg.hidden),
			})
		}
		return st.inferMod.LaunchTyped1D(stream, int(poolFn), uint32(batch), 256, []fastTypedArg{
			fastPtrArg(hidden),
			fastPtrArg(maskPtr),
			fastPtrArg(finalBuf),
			fastIntArg(batch),
			fastIntArg(tokens),
			fastIntArg(cfg.hidden),
			fastIntArg(isCLSInt),
		})
	}

	useGraph := os.Getenv("EOS_CUDA_BERT_NO_GRAPH") != "1"
	if useGraph {
		if st.scratchGen != st.graphScratchGen || uint64(st.lt.workspace) != st.graphWorkspacePtr {
			st.clearGraphs()
			st.graphScratchGen = st.scratchGen
			st.graphWorkspacePtr = uint64(st.lt.workspace)
		}
		maxSeqLen := 0
		for _, l := range seqLens {
			if int(l) > maxSeqLen {
				maxSeqLen = int(l)
			}
		}
		gKey := fastBERTGraphKey{
			modelGen:  generation,
			modelKey:  modelRes.key,
			precision: precision,
			batch:     batch,
			tokens:    tokens,
			maxSeqLen: maxSeqLen,
			isCLS:     isCLSInt == 1,
			eps:       epsF32,
		}
		if entry, ok := st.graphs[gKey]; ok && entry != nil && entry.graph != nil {
			st.graphClock++
			entry.lastUsed = st.graphClock
			if err := rt.launchGraphNoSync(entry.graph); err != nil {
				return nil, true, err
			}
		} else {
			// Execute eagerly first so cuBLASLt plans are created and workspace
			// allocations settle before capturing into a CUDA Graph.
			if err := enqueueForward(); err != nil {
				return nil, true, err
			}
			if uint64(st.lt.workspace) != st.graphWorkspacePtr {
				st.clearGraphs()
				st.graphWorkspacePtr = uint64(st.lt.workspace)
			}
			st.graphScratchGen = st.scratchGen
			if capBeginErr := rt.beginCapture(); capBeginErr == nil {
				capErr := enqueueForward()
				g, endErr := rt.endCapture()
				if capErr == nil && endErr == nil && g != nil {
					st.putGraph(gKey, g)
				} else if g != nil {
					g.destroy()
				}
			}
		}
	} else {
		if err := enqueueForward(); err != nil {
			return nil, true, err
		}
	}

	out := make([]float32, finalElements)
	if err := st.fk.DownloadF32(out, finalBuf); err != nil {
		return nil, true, err
	}
	if memory != nil {
		*memory = backend.BERTMemoryStats{
			KudaMaskedMean:   useKudaPool,
			TokenTableBits:   modelRes.tokBits,
			TokenTableBytes:  modelRes.tokBytes,
			TokenTableMapped: modelRes.weights.mapped != nil,
			ResidentModels:   len(st.models),
			WorkspaceBytes:   st.lt.workspaceBytes,
		}
		for _, m := range st.models {
			memory.WeightBytes += m.weights.deviceBytes
			memory.PinnedHostBytes += m.weights.pinnedBytes
		}
		for _, slot := range st.scratch {
			memory.ScratchBytes += slot.capacity
		}
	}
	return backend.NewTensorF32([]int{batch, cfg.hidden}, out), true, nil
}
