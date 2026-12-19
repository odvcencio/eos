//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"fmt"
	"runtime"
	"strconv"

	"github.com/ebitengine/purego"
)

// twoPassJSDCECUDASource computes two-pass register-only FP32 JSD + softcapped CE
// (saving ONLY 4 scalars per row: lse_s, lse_t, beta/k_s, loss) with zero shared-memory
// probability materialization and 0 B register spill on SM 12.0.
const twoPassJSDCECUDASource = `
__device__ __forceinline__ float eos_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float eos_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_xor_sync(0xffffffffu, v, off);
        if (o > v) v = o;
    }
    return v;
}

__device__ __forceinline__ float eos_safe_odd_tanh(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabsf(x);
    if (ax < 0.05f) {
        float x2 = ax * ax;
        return sign * ax * (1.0f + x2 * (-1.0f / 3.0f + x2 * (2.0f / 15.0f - x2 * (17.0f / 315.0f))));
    }
    float e = expf(-2.0f * ax);
    return sign * (1.0f - e) / (1.0f + e);
}

// Grid: (numRows), Block: 256 (8 warps).
// Skips masked rows (targets[row] < 0) without any host sync!
extern "C" __global__ void eos_two_pass_jsd_ce_f32(
    const float* __restrict__ student,
    const float* __restrict__ teacher,
    const int* __restrict__ targets,
    int vocab,
    float beta,
    float temp,
    float softcap,
    float* __restrict__ outScalars // [numRows * 4]: lseS, lseT, kS, loss
) {
    __shared__ float sWarp[8];
    __shared__ float sWarp2[8];
    int row = blockIdx.x;
    int tgt = targets[row];
    if (tgt < 0) {
        if (threadIdx.x == 0) {
            outScalars[row * 4 + 0] = 0.0f;
            outScalars[row * 4 + 1] = 0.0f;
            outScalars[row * 4 + 2] = 0.0f;
            outScalars[row * 4 + 3] = 0.0f;
        }
        return;
    }
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    float invT = 1.0f / temp;
    const float* sr = student + (size_t)row * vocab;
    const float* tr = teacher + (size_t)row * vocab;

    // Pass 1a: row-wise max for student and teacher.
    float ms = -1e30f;
    float mt = -1e30f;
    for (int i = tid; i < vocab; i += blockDim.x) {
        float sv = sr[i];
        float tv = tr[i];
        if (softcap > 0.0f) {
            sv = softcap * eos_safe_odd_tanh(sv / softcap);
            tv = softcap * eos_safe_odd_tanh(tv / softcap);
        }
        sv *= invT;
        tv *= invT;
        if (sv > ms) ms = sv;
        if (tv > mt) mt = tv;
    }
    ms = eos_warp_max(ms);
    mt = eos_warp_max(mt);
    if (lane == 0) {
        sWarp[warp] = ms;
        sWarp2[warp] = mt;
    }
    __syncthreads();
    ms = sWarp[0]; mt = sWarp2[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (sWarp[w] > ms) ms = sWarp[w];
        if (sWarp2[w] > mt) mt = sWarp2[w];
    }

    // Pass 1b: row-wise sum-exp -> lseS, lseT.
    float ss = 0.0f;
    float st = 0.0f;
    for (int i = tid; i < vocab; i += blockDim.x) {
        float sv = sr[i];
        float tv = tr[i];
        if (softcap > 0.0f) {
            sv = softcap * eos_safe_odd_tanh(sv / softcap);
            tv = softcap * eos_safe_odd_tanh(tv / softcap);
        }
        ss += expf(sv * invT - ms);
        st += expf(tv * invT - mt);
    }
    ss = eos_warp_sum(ss);
    st = eos_warp_sum(st);
    if (lane == 0) {
        sWarp[warp] = ss;
        sWarp2[warp] = st;
    }
    __syncthreads();
    float totS = 0.0f, totT = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        totS += sWarp[w];
        totT += sWarp2[w];
    }
    float lseS = ms + logf(totS);
    float lseT = mt + logf(totT);

    // Pass 2: register-only generalized JSD!
    float ob = 1.0f - beta;
    float jsd = 0.0f;
    for (int i = tid; i < vocab; i += blockDim.x) {
        float sv = sr[i];
        float tv = tr[i];
        if (softcap > 0.0f) {
            sv = softcap * eos_safe_odd_tanh(sv / softcap);
            tv = softcap * eos_safe_odd_tanh(tv / softcap);
        }
        float logPs = sv * invT - lseS;
        float logPt = tv * invT - lseT;
        float ps = expf(logPs);
        float pt = expf(logPt);
        float pm = beta * ps + ob * pt;
        if (pm > 0.0f) {
            float logPm = logf(pm);
            jsd += beta * ps * (logPs - logPm) + ob * pt * (logPt - logPm);
        }
    }
    jsd = eos_warp_sum(jsd);
    if (lane == 0) sWarp[warp] = jsd;
    __syncthreads();
    if (tid == 0) {
        float totJ = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) totJ += sWarp[w];
        float ks = sr[tgt];
        if (softcap > 0.0f) ks = softcap * eos_safe_odd_tanh(ks / softcap);
        outScalars[row * 4 + 0] = lseS;
        outScalars[row * 4 + 1] = lseT;
        outScalars[row * 4 + 2] = ks * invT;
        outScalars[row * 4 + 3] = totJ;
    }
}
`

func compileNVRTCSourceToPTX(srcText, fileName string, smMajor, smMinor int) ([]byte, error) {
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
	defer purego.Dlclose(nvLib)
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
			return nil, fmt.Errorf("%w: missing %s: %v", ErrCUDAUnavailable, s.n, e)
		}
		purego.RegisterFunc(s.p, addr)
	}
	src := append([]byte(srcText), 0)
	fname := append([]byte(fileName), 0)
	var prog uintptr
	if rc := nv.create(&prog, &src[0], &fname[0], 0, nil, nil); rc != 0 {
		return nil, fmt.Errorf("nvrtcCreateProgram failed: %d", rc)
	}
	defer nv.destroy(&prog)
	archStr := "--gpu-architecture=compute_" + strconv.Itoa(smMajor) + strconv.Itoa(smMinor)
	if smMajor >= 12 {
		archStr += "a"
	}
	arch := append([]byte(archStr), 0)
	opts := []*byte{&arch[0]}
	rc := nv.compile(prog, 1, &opts[0])
	if rc != 0 && smMajor >= 12 {
		fb := append([]byte("--gpu-architecture=compute_"+strconv.Itoa(smMajor)+strconv.Itoa(smMinor)), 0)
		optsFB := []*byte{&fb[0]}
		rc = nv.compile(prog, 1, &optsFB[0])
		runtime.KeepAlive(fb)
		runtime.KeepAlive(optsFB)
	}
	runtime.KeepAlive(src)
	runtime.KeepAlive(fname)
	runtime.KeepAlive(arch)
	runtime.KeepAlive(opts)
	if rc != 0 {
		var lsz uintptr
		_ = nv.logSize(prog, &lsz)
		logBuf := make([]byte, lsz)
		if lsz > 0 {
			_ = nv.log(prog, &logBuf[0])
		}
		return nil, fmt.Errorf("NVRTC compile error (%d): %s", rc, string(logBuf))
	}
	var psz uintptr
	if rc := nv.ptxSize(prog, &psz); rc != 0 || psz == 0 {
		return nil, fmt.Errorf("nvrtcGetPTXSize failed: %d", rc)
	}
	ptx := make([]byte, psz)
	if rc := nv.ptx(prog, &ptx[0]); rc != 0 {
		return nil, fmt.Errorf("nvrtcGetPTX failed: %d", rc)
	}
	for len(ptx) > 0 && ptx[len(ptx)-1] == 0 {
		ptx = ptx[:len(ptx)-1]
	}
	return ptx, nil
}
