//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"fmt"
	"runtime"
	"strconv"
	"unsafe"

	"github.com/ebitengine/purego"
)

// glimmerOpsCUDASource contains self-contained (zero #include!) CUDA kernels
// for 100% GPU-resident Muse Glimmer 1.5 decode on Blackwell SM 12.0 GPUs.
const glimmerOpsCUDASource = `
__device__ __forceinline__ unsigned short f32_to_f16(float x) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h));
    return x;
}

extern "C" __global__ void glimmer_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int n,
    float eps,
    int has_w,
    int add_one
) {
    __shared__ float smem[256];
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = x[i];
        sum += v * v;
    }
    smem[tid] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf(smem[0] / (float)n + eps);
    for (int i = tid; i < n; i += blockDim.x) {
        float scale = 1.0f;
        if (has_w) {
            scale = add_one ? (1.0f + w[i]) : w[i];
        }
        out[i] = x[i] * inv * scale;
    }
}

extern "C" __global__ void glimmer_postnorm_res_add_f32(
    const float* __restrict__ in,
    const float* __restrict__ w,
    float* __restrict__ residual,
    int n,
    float eps
) {
    __shared__ float smem[256];
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = in[i];
        sum += v * v;
    }
    smem[tid] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf(smem[0] / (float)n + eps);
    for (int i = tid; i < n; i += blockDim.x) {
        residual[i] += in[i] * inv * (1.0f + w[i]);
    }
}

// Grid: (nQ + nKV), Block: headDim (assumed <= 256, Muse Glimmer uses 128).
extern "C" __global__ void glimmer_qk_norm_rope_kv_append(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    unsigned short* __restrict__ kCache,
    unsigned short* __restrict__ vCache,
    int nQ,
    int nKV,
    int headDim,
    int pos,
    int maxSlots,
    int isSliding,
    int slidingWindow,
    float ropeTheta,
    float qkScale,
    float eps
) {
    __shared__ float smem[256];
    __shared__ float vec[256];
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int isQ = (bid < nQ);
    int head = isQ ? bid : (bid - nQ);
    int off = head * headDim;
    float val = (tid < headDim) ? (isQ ? q[off + tid] : k[off + tid]) : 0.0f;
    smem[tid] = val * val;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf(smem[0] / (float)headDim + eps);
    if (tid < headDim) {
        vec[tid] = val * inv;
    }
    __syncthreads();

    int half = headDim >> 1;
    float outVal = (tid < headDim) ? vec[tid] : 0.0f;
    if (ropeTheta > 0.0f && tid < half) {
        float freq = (float)pos / powf(ropeTheta, (float)(2 * tid) / (float)headDim);
        float c = cosf(freq);
        float s = sinf(freq);
        float x0 = vec[tid];
        float x1 = vec[tid + half];
        vec[tid] = x0 * c - x1 * s;
        vec[tid + half] = x0 * s + x1 * c;
    }
    __syncthreads();
    if (tid < headDim) {
        outVal = vec[tid];
        if (isQ) {
            q[off + tid] = outVal * qkScale;
        } else {
            int kvDim = nKV * headDim;
            int slot = isSliding ? (pos % slidingWindow) : (pos % maxSlots);
            int cOff = slot * kvDim + off + tid;
            kCache[cOff] = f32_to_f16(outVal);
            vCache[cOff] = f32_to_f16(v[off + tid]);
        }
    }
}

// Grid: nQ (32), Block: headDim (128).
// Online streaming softmax over FP16 KV cache (O(1) shared memory!) + sigmoid output gate.
extern "C" __global__ void glimmer_gqa_decode_gate(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const unsigned short* __restrict__ kCache,
    const unsigned short* __restrict__ vCache,
    float* __restrict__ out,
    int nQ,
    int nKV,
    int headDim,
    int seqLen,
    int maxSlots,
    int isSliding,
    int slidingWindow,
    float attnScale
) {
    __shared__ float dotBuf[128];
    __shared__ float qSh[128];
    int qh = blockIdx.x;
    int d = threadIdx.x;
    int kvh = qh / (nQ / nKV);
    int qOff = qh * headDim;
    int kvDim = nKV * headDim;
    int kvOff = kvh * headDim;
    qSh[d] = q[qOff + d];
    __syncthreads();

    int cap = isSliding ? slidingWindow : maxSlots;
    int activeLen = seqLen < cap ? seqLen : cap;
    int startPos = seqLen > cap ? (seqLen - cap) : 0;

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (int i = 0; i < activeLen; ++i) {
        int pos = startPos + i;
        int slot = pos % cap;
        int base = slot * kvDim + kvOff;
        float prod = qSh[d] * f16_to_f32(kCache[base + d]);
        dotBuf[d] = prod;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (d < s) dotBuf[d] += dotBuf[d + s];
            __syncthreads();
        }
        float sc = dotBuf[0] * attnScale;
        float newM = sc > m ? sc : m;
        float alpha = __expf(m - newM);
        float beta = __expf(sc - newM);
        l = l * alpha + beta;
        acc = acc * alpha + beta * f16_to_f32(vCache[base + d]);
        m = newM;
        __syncthreads();
    }

    float a = (l > 0.0f) ? (acc / l) : 0.0f;
    float g = gate[qOff + d];
    float sig = 1.0f / (1.0f + __expf(-g));
    out[qOff + d] = a * sig;
}

extern "C" __global__ void glimmer_softcap_argmax(
    const float* __restrict__ logits,
    int vocab,
    float outMult,
    float softcap,
    int* __restrict__ outBestID,
    float* __restrict__ outBestVal
) {
    __shared__ float sVal[256];
    __shared__ int sIdx[256];
    int tid = threadIdx.x;
    float bestV = -1e30f;
    int bestI = 0;
    for (int i = tid; i < vocab; i += blockDim.x) {
        float v = logits[i] * outMult;
        if (softcap > 0.0f) {
            v = softcap * tanhf(v / softcap);
        }
        if (v > bestV) {
            bestV = v;
            bestI = i;
        }
    }
    sVal[tid] = bestV;
    sIdx[tid] = bestI;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            float rv = sVal[tid + s];
            int ri = sIdx[tid + s];
            if (rv > sVal[tid] || (rv == sVal[tid] && ri < sIdx[tid])) {
                sVal[tid] = rv;
                sIdx[tid] = ri;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        outBestID[0] = sIdx[0];
        outBestVal[0] = sVal[0];
    }
}
`

type glimmerOps struct {
	nvrtcLib    uintptr
	module      uintptr
	kRMSNorm    uintptr
	kPostAdd    uintptr
	kQKNormRoPE uintptr
	kGQAGate    uintptr
	kArgmax     uintptr
}

type nvrtcOpsAPI struct {
	create  func(*uintptr, *byte, *byte, int32, **byte, **byte) int32
	compile func(uintptr, int32, **byte) int32
	ptxSize func(uintptr, *uintptr) int32
	ptx     func(uintptr, *byte) int32
	logSize func(uintptr, *uintptr) int32
	log     func(uintptr, *byte) int32
	destroy func(*uintptr) int32
}

func compileGlimmerOps(d nvfp4Driver, smMajor, smMinor int) (*glimmerOps, error) {
	var nvLib uintptr
	var err error
	for _, name := range []string{
		"libnvrtc.so",
		"libnvrtc.so.13",
		"libnvrtc.so.12",
		"/usr/local/cuda/lib64/libnvrtc.so",
		"/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so",
	} {
		nvLib, err = purego.Dlopen(name, purego.RTLD_NOW|purego.RTLD_LOCAL)
		if err == nil {
			break
		}
	}
	if nvLib == 0 {
		return nil, fmt.Errorf("%w: libnvrtc not found: %v", ErrCUDAUnavailable, err)
	}
	var nv nvrtcOpsAPI
	for _, s := range []struct {
		n string
		p any
	}{
		{"nvrtcCreateProgram", &nv.create},
		{"nvrtcCompileProgram", &nv.compile},
		{"nvrtcGetPTXSize", &nv.ptxSize},
		{"nvrtcGetPTX", &nv.ptx},
		{"nvrtcGetProgramLogSize", &nv.logSize},
		{"nvrtcGetProgramLog", &nv.log},
		{"nvrtcDestroyProgram", &nv.destroy},
	} {
		addr, e := purego.Dlsym(nvLib, s.n)
		if e != nil {
			_ = purego.Dlclose(nvLib)
			return nil, fmt.Errorf("%w: missing %s: %v", ErrCUDAUnavailable, s.n, e)
		}
		purego.RegisterFunc(s.p, addr)
	}

	src := append([]byte(glimmerOpsCUDASource), 0)
	fname := []byte("glimmer_ops.cu\x00")
	var prog uintptr
	if rc := nv.create(&prog, &src[0], &fname[0], 0, nil, nil); rc != 0 {
		_ = purego.Dlclose(nvLib)
		return nil, fmt.Errorf("nvrtcCreateProgram failed: %d", rc)
	}
	arch := []byte("--gpu-architecture=compute_" + strconv.Itoa(smMajor) + strconv.Itoa(smMinor) + "\x00")
	opts := []*byte{&arch[0]}
	rc := nv.compile(prog, 1, &opts[0])
	runtime.KeepAlive(src)
	runtime.KeepAlive(fname)
	runtime.KeepAlive(arch)
	runtime.KeepAlive(opts)
	if rc != 0 {
		rc = nv.compile(prog, 0, nil)
	}
	if rc != 0 {
		var lsz uintptr
		_ = nv.logSize(prog, &lsz)
		logBuf := make([]byte, lsz)
		if lsz > 0 {
			_ = nv.log(prog, &logBuf[0])
		}
		_ = nv.destroy(&prog)
		_ = purego.Dlclose(nvLib)
		return nil, fmt.Errorf("glimmer_ops NVRTC compile error (%d): %s", rc, string(logBuf))
	}
	var psz uintptr
	if rc := nv.ptxSize(prog, &psz); rc != 0 || psz == 0 {
		_ = nv.destroy(&prog)
		_ = purego.Dlclose(nvLib)
		return nil, fmt.Errorf("nvrtcGetPTXSize failed: %d", rc)
	}
	ptx := make([]byte, psz)
	if rc := nv.ptx(prog, &ptx[0]); rc != 0 {
		_ = nv.destroy(&prog)
		_ = purego.Dlclose(nvLib)
		return nil, fmt.Errorf("nvrtcGetPTX failed: %d", rc)
	}
	_ = nv.destroy(&prog)

	ops := &glimmerOps{nvrtcLib: nvLib}
	if err := cudaErr("cuModuleLoadData(glimmer_ops)", d.load(&ops.module, unsafe.Pointer(&ptx[0]))); err != nil {
		_ = purego.Dlclose(nvLib)
		return nil, err
	}
	runtime.KeepAlive(ptx)

	for _, s := range []struct {
		n   string
		dst *uintptr
	}{
		{"glimmer_rmsnorm_f32", &ops.kRMSNorm},
		{"glimmer_postnorm_res_add_f32", &ops.kPostAdd},
		{"glimmer_qk_norm_rope_kv_append", &ops.kQKNormRoPE},
		{"glimmer_gqa_decode_gate", &ops.kGQAGate},
		{"glimmer_softcap_argmax", &ops.kArgmax},
	} {
		cn := append([]byte(s.n), 0)
		e := cudaErr("cuModuleGetFunction("+s.n+")", d.fn(s.dst, ops.module, &cn[0]))
		runtime.KeepAlive(cn)
		if e != nil {
			_ = d.unload(ops.module)
			_ = purego.Dlclose(nvLib)
			return nil, e
		}
	}
	return ops, nil
}

func (o *glimmerOps) close(d nvfp4Driver) {
	if o == nil {
		return
	}
	if o.module != 0 {
		_ = d.unload(o.module)
		o.module = 0
	}
	if o.nvrtcLib != 0 {
		_ = purego.Dlclose(o.nvrtcLib)
		o.nvrtcLib = 0
	}
}
