//go:build linux && (amd64 || arm64)

package cuda

import (
	"fmt"
	"math"
	"runtime"
	"sync"
	"unsafe"
)

const distillJSDCESource = `
static __device__ __forceinline__ double dj_safe_odd_tanh(double x) {
    double sign = 1.0;
    double ax = x;
    if (ax < 0.0) {
        sign = -1.0;
        ax = -ax;
    }
    if (ax < 0.05) {
        double x2 = ax * ax;
        return sign * ax * (1.0 + x2 * (-1.0 / 3.0 + x2 * (2.0 / 15.0 - x2 * (17.0 / 315.0))));
    }
    double e = exp(-2.0 * ax);
    return sign * (1.0 - e) / (1.0 + e);
}

static __device__ __forceinline__ double dj_apply_softcap(float x, float softcap) {
    if (softcap <= 0.0f) return (double)x;
    double sc = (double)softcap;
    return sc * dj_safe_odd_tanh((double)x / sc);
}

static __device__ __forceinline__ double dj_apply_softcap_deriv(float x, float softcap) {
    if (softcap <= 0.0f) return 1.0;
    double t = dj_safe_odd_tanh((double)x / (double)softcap);
    return 1.0 - t * t;
}

static __device__ __forceinline__ double dj_warp_sum_d(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ void dj_online_combine(double& m1, double& s1, double m2, double s2) {
    if (s2 == 0.0) return;
    if (s1 == 0.0) {
        m1 = m2;
        s1 = s2;
        return;
    }
    if (m2 > m1) {
        s1 = s1 * exp(m1 - m2) + s2;
        m1 = m2;
    } else {
        s1 = s1 + s2 * exp(m2 - m1);
    }
}

static __device__ __forceinline__ double dj_block_reduce_lse(double localM, double localS, double* shM, double* shS) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        double om = __shfl_down_sync(0xffffffffu, localM, off);
        double os = __shfl_down_sync(0xffffffffu, localS, off);
        dj_online_combine(localM, localS, om, os);
    }
    if (lane == 0) {
        shM[warp] = localM;
        shS[warp] = localS;
    }
    __syncthreads();
    if (warp == 0) {
        double wm = (lane < 8) ? shM[lane] : -1e300;
        double ws = (lane < 8) ? shS[lane] : 0.0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            double om = __shfl_down_sync(0xffffffffu, wm, off);
            double os = __shfl_down_sync(0xffffffffu, ws, off);
            dj_online_combine(wm, ws, om, os);
        }
        if (lane == 0) {
            shM[0] = wm + log(ws);
        }
    }
    __syncthreads();
    return shM[0];
}

static __device__ __forceinline__ double dj_block_reduce_sum(double v, double* sh) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    v = dj_warp_sum_d(v);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    if (warp == 0) {
        double wv = (lane < 8) ? sh[lane] : 0.0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            wv += __shfl_down_sync(0xffffffffu, wv, off);
        }
        if (lane == 0) sh[0] = wv;
    }
    __syncthreads();
    return sh[0];
}

// One CTA (256 threads) per row. Saves only 4 FP32 scalars/row: [LSES, LSET=0, KS, Loss].
// Zero-sync active-row skipping when targets[b] < 0 || targets[b] >= V.
extern "C" __global__ __launch_bounds__(256) void eos_two_pass_softcap_ce_fwd(
        const float* __restrict__ logits,
        const int* __restrict__ targets,
        float softcap,
        float* __restrict__ outScalars,
        int B, int V) {
    const int row = blockIdx.x;
    if (row >= B) return;
    const int tid = threadIdx.x;
    const int tgt = targets[row];
    float* sOut = outScalars + (size_t)row * 4;
    if (tgt < 0 || tgt >= V) {
        if (tid == 0) {
            sOut[0] = 0.0f; sOut[1] = 0.0f; sOut[2] = 0.0f; sOut[3] = 0.0f;
        }
        return;
    }

    const float* z = logits + (size_t)row * V;
    double localM = -1e300;
    double localS = 0.0;
    for (int i = tid; i < V; i += 256) {
        double v = dj_apply_softcap(z[i], softcap);
        if (localS == 0.0) {
            localM = v;
            localS = 1.0;
        } else if (v > localM) {
            localS = localS * exp(localM - v) + 1.0;
            localM = v;
        } else {
            localS += exp(v - localM);
        }
    }

    __shared__ double shM[8];
    __shared__ double shS[8];
    double lse = dj_block_reduce_lse(localM, localS, shM, shS);
    if (tid == 0) {
        double ks = dj_apply_softcap(z[tgt], softcap);
        sOut[0] = (float)lse;
        sOut[1] = 0.0f;
        sOut[2] = (float)ks;
        sOut[3] = (float)(lse - ks);
    }
}

extern "C" __global__ __launch_bounds__(256) void eos_two_pass_softcap_ce_bwd(
        const float* __restrict__ logits,
        const int* __restrict__ targets,
        float softcap,
        const float* __restrict__ savedScalars,
        float* __restrict__ outGrad,
        int B, int V) {
    const int row = blockIdx.x;
    if (row >= B) return;
    const int tid = threadIdx.x;
    const int tgt = targets[row];
    float* g = outGrad + (size_t)row * V;
    if (tgt < 0 || tgt >= V) {
        for (int i = tid; i < V; i += 256) g[i] = 0.0f;
        return;
    }

    const float* z = logits + (size_t)row * V;
    const double lse = (double)savedScalars[(size_t)row * 4];
    for (int i = tid; i < V; i += 256) {
        float zv = z[i];
        double sc = dj_apply_softcap(zv, softcap);
        double p = exp(sc - lse);
        if (i == tgt) p -= 1.0;
        g[i] = (float)(p * dj_apply_softcap_deriv(zv, softcap));
    }
}

// Generalized JSD forward using online softmax + pure-register second pass.
// Optional targets mask pointer: if non-null and targets[row] < 0, skips row with zero sync.
extern "C" __global__ __launch_bounds__(256) void eos_two_pass_jsd_fwd(
        const float* __restrict__ student,
        const float* __restrict__ teacher,
        const int* __restrict__ targets,
        float beta,
        float temp,
        float* __restrict__ outScalars,
        int B, int V) {
    const int row = blockIdx.x;
    if (row >= B) return;
    const int tid = threadIdx.x;
    float* sOut = outScalars + (size_t)row * 4;
    if (targets != nullptr && targets[row] < 0) {
        if (tid == 0) {
            sOut[0] = 0.0f; sOut[1] = 0.0f; sOut[2] = 0.0f; sOut[3] = 0.0f;
        }
        return;
    }

    if (beta <= 0.0f || beta >= 1.0f) beta = 0.5f;
    if (temp <= 0.0f) temp = 1.0f;
    const double invT = 1.0 / (double)temp;
    const double b = (double)beta;
    const double ob = 1.0 - b;

    const float* sRow = student + (size_t)row * V;
    const float* tRow = teacher + (size_t)row * V;

    double ms = -1e300, ss = 0.0;
    double mt = -1e300, st = 0.0;
    for (int i = tid; i < V; i += 256) {
        double sv = (double)sRow[i] * invT;
        double tv = (double)tRow[i] * invT;
        if (ss == 0.0) {
            ms = sv; ss = 1.0;
        } else if (sv > ms) {
            ss = ss * exp(ms - sv) + 1.0; ms = sv;
        } else {
            ss += exp(sv - ms);
        }
        if (st == 0.0) {
            mt = tv; st = 1.0;
        } else if (tv > mt) {
            st = st * exp(mt - tv) + 1.0; mt = tv;
        } else {
            st += exp(tv - mt);
        }
    }

    __shared__ double shM[8];
    __shared__ double shS[8];
    double lseS = dj_block_reduce_lse(ms, ss, shM, shS);
    double lseT = dj_block_reduce_lse(mt, st, shM, shS);

    double localLoss = 0.0;
    for (int i = tid; i < V; i += 256) {
        double logPs = (double)sRow[i] * invT - lseS;
        double logPt = (double)tRow[i] * invT - lseT;
        double ps = exp(logPs);
        double pt = exp(logPt);
        double pm = b * ps + ob * pt;
        if (pm > 0.0) {
            double logPm = log(pm);
            localLoss += b * ps * (logPs - logPm) + ob * pt * (logPt - logPm);
        }
    }
    double loss = dj_block_reduce_sum(localLoss, shS);
    if (tid == 0) {
        sOut[0] = (float)lseS;
        sOut[1] = (float)lseT;
        sOut[2] = beta;
        sOut[3] = (float)loss;
    }
}

extern "C" __global__ __launch_bounds__(256) void eos_two_pass_jsd_bwd(
        const float* __restrict__ student,
        const float* __restrict__ teacher,
        const int* __restrict__ targets,
        float beta,
        float temp,
        const float* __restrict__ savedScalars,
        float* __restrict__ outGrad,
        int B, int V) {
    const int row = blockIdx.x;
    if (row >= B) return;
    const int tid = threadIdx.x;
    float* gRow = outGrad + (size_t)row * V;
    if (targets != nullptr && targets[row] < 0) {
        for (int i = tid; i < V; i += 256) gRow[i] = 0.0f;
        return;
    }

    if (beta <= 0.0f || beta >= 1.0f) beta = 0.5f;
    if (temp <= 0.0f) temp = 1.0f;
    const double invT = 1.0 / (double)temp;
    const double b = (double)beta;
    const double ob = 1.0 - b;
    const double lseS = (double)savedScalars[(size_t)row * 4 + 0];
    const double lseT = (double)savedScalars[(size_t)row * 4 + 1];

    const float* sRow = student + (size_t)row * V;
    const float* tRow = teacher + (size_t)row * V;

    double localMean = 0.0;
    for (int i = tid; i < V; i += 256) {
        double logPs = (double)sRow[i] * invT - lseS;
        double logPt = (double)tRow[i] * invT - lseT;
        double ps = exp(logPs);
        double pt = exp(logPt);
        double pm = b * ps + ob * pt;
        if (pm > 0.0) {
            localMean += ps * (logPs - log(pm));
        }
    }
    __shared__ double sh[8];
    double meanKL = dj_block_reduce_sum(localMean, sh);

    for (int i = tid; i < V; i += 256) {
        double logPs = (double)sRow[i] * invT - lseS;
        double logPt = (double)tRow[i] * invT - lseT;
        double ps = exp(logPs);
        double pt = exp(logPt);
        double pm = b * ps + ob * pt;
        double klTerm = 0.0;
        if (pm > 0.0) {
            klTerm = logPs - log(pm);
        }
        gRow[i] = (float)(b * invT * ps * (klTerm - meanKL));
    }
}
`

type distillJSDCEKernels struct {
	mod   uintptr
	ceFwd uintptr
	ceBwd uintptr
	jsFwd uintptr
	jsBwd uintptr
}

var (
	distillJSDCEMu    sync.Mutex
	distillJSDCECache = map[uintptr]distillJSDCEKernels{}
)

func (r *RoutedQ4) ensureDistillJSDCEKernels() (distillJSDCEKernels, error) {
	distillJSDCEMu.Lock()
	defer distillJSDCEMu.Unlock()
	if k, ok := distillJSDCECache[r.module]; ok {
		return k, nil
	}
	mod, err := compileNVRTCModule(r, "eos_distill_jsd_ce.cu", distillJSDCESource)
	if err != nil {
		return distillJSDCEKernels{}, err
	}
	k := distillJSDCEKernels{mod: mod}
	for _, spec := range []struct {
		name string
		fn   *uintptr
	}{
		{"eos_two_pass_softcap_ce_fwd", &k.ceFwd},
		{"eos_two_pass_softcap_ce_bwd", &k.ceBwd},
		{"eos_two_pass_jsd_fwd", &k.jsFwd},
		{"eos_two_pass_jsd_bwd", &k.jsBwd},
	} {
		if err := routedCUDAError(spec.name, r.d.function(spec.fn, mod, spec.name)); err != nil {
			_ = r.d.unload(mod)
			return distillJSDCEKernels{}, err
		}
	}
	distillJSDCECache[r.module] = k
	return k, nil
}

// LaunchSoftcapCEForward launches eos_two_pass_softcap_ce_fwd on device pointers.
// outScalars holds 4 FP32 values per row: [LSES, LSET, KS, Loss].
func (r *RoutedQ4) LaunchSoftcapCEForward(dLogits, dTargets, dOutScalars uint64, softcap float32, batch, vocab int) error {
	if batch <= 0 || vocab <= 0 {
		return fmt.Errorf("distill jsd/ce: invalid shape B=%d V=%d", batch, vocab)
	}
	k, err := r.ensureDistillJSDCEKernels()
	if err != nil {
		return err
	}
	b32, v32 := int32(batch), int32(vocab)
	sc := softcap
	err = r.gpuLaunch(k.ceFwd, batch, 1, 256,
		unsafe.Pointer(&dLogits), unsafe.Pointer(&dTargets),
		unsafe.Pointer(&sc), unsafe.Pointer(&dOutScalars),
		unsafe.Pointer(&b32), unsafe.Pointer(&v32))
	runtime.KeepAlive(b32)
	runtime.KeepAlive(v32)
	runtime.KeepAlive(sc)
	return err
}

// LaunchSoftcapCEBackward launches eos_two_pass_softcap_ce_bwd on device pointers.
func (r *RoutedQ4) LaunchSoftcapCEBackward(dLogits, dTargets, dSavedScalars, dOutGrad uint64, softcap float32, batch, vocab int) error {
	if batch <= 0 || vocab <= 0 {
		return fmt.Errorf("distill jsd/ce: invalid shape B=%d V=%d", batch, vocab)
	}
	k, err := r.ensureDistillJSDCEKernels()
	if err != nil {
		return err
	}
	b32, v32 := int32(batch), int32(vocab)
	sc := softcap
	err = r.gpuLaunch(k.ceBwd, batch, 1, 256,
		unsafe.Pointer(&dLogits), unsafe.Pointer(&dTargets),
		unsafe.Pointer(&sc), unsafe.Pointer(&dSavedScalars),
		unsafe.Pointer(&dOutGrad),
		unsafe.Pointer(&b32), unsafe.Pointer(&v32))
	runtime.KeepAlive(b32)
	runtime.KeepAlive(v32)
	runtime.KeepAlive(sc)
	return err
}

// LaunchJSDForward launches eos_two_pass_jsd_fwd on device pointers.
// dTargets may be 0 to compute all rows without masking.
func (r *RoutedQ4) LaunchJSDForward(dStudent, dTeacher, dTargets, dOutScalars uint64, beta, temp float32, batch, vocab int) error {
	if batch <= 0 || vocab <= 0 {
		return fmt.Errorf("distill jsd/ce: invalid shape B=%d V=%d", batch, vocab)
	}
	k, err := r.ensureDistillJSDCEKernels()
	if err != nil {
		return err
	}
	b32, v32 := int32(batch), int32(vocab)
	bf, tf := beta, temp
	err = r.gpuLaunch(k.jsFwd, batch, 1, 256,
		unsafe.Pointer(&dStudent), unsafe.Pointer(&dTeacher),
		unsafe.Pointer(&dTargets), unsafe.Pointer(&bf), unsafe.Pointer(&tf),
		unsafe.Pointer(&dOutScalars),
		unsafe.Pointer(&b32), unsafe.Pointer(&v32))
	runtime.KeepAlive(b32)
	runtime.KeepAlive(v32)
	runtime.KeepAlive(bf)
	runtime.KeepAlive(tf)
	return err
}

// LaunchJSDBackward launches eos_two_pass_jsd_bwd on device pointers.
// dTargets may be 0 to compute all rows without masking.
func (r *RoutedQ4) LaunchJSDBackward(dStudent, dTeacher, dTargets, dSavedScalars, dOutGrad uint64, beta, temp float32, batch, vocab int) error {
	if batch <= 0 || vocab <= 0 {
		return fmt.Errorf("distill jsd/ce: invalid shape B=%d V=%d", batch, vocab)
	}
	k, err := r.ensureDistillJSDCEKernels()
	if err != nil {
		return err
	}
	b32, v32 := int32(batch), int32(vocab)
	bf, tf := beta, temp
	err = r.gpuLaunch(k.jsBwd, batch, 1, 256,
		unsafe.Pointer(&dStudent), unsafe.Pointer(&dTeacher),
		unsafe.Pointer(&dTargets), unsafe.Pointer(&bf), unsafe.Pointer(&tf),
		unsafe.Pointer(&dSavedScalars), unsafe.Pointer(&dOutGrad),
		unsafe.Pointer(&b32), unsafe.Pointer(&v32))
	runtime.KeepAlive(b32)
	runtime.KeepAlive(v32)
	runtime.KeepAlive(bf)
	runtime.KeepAlive(tf)
	return err
}

// Ensure math import stays clear even if helper changes.
var _ = math.IsNaN
