// One replay covers inertia through history correction. Ordered reductions
// and vertex gathers preserve the CPU results bit for bit.
// data holds material[6], positions, gradients, then the pending hinge state.
// ctrl holds 16 scalars (see SolveContactFree), anchors, actual displacements,
// inverse masses, masses, targets, previous positions and normals.
// in and out are the same buffers as the standalone prediction graph.
#include "nedo_contact.cuh"
#include "nedo_mesh.cuh"
#include <float.h>

extern "C" __global__ void nedo_inertia(float *ctrl, float *data, float *in, float *out, int n,
                                        int k) {
    (void)in;
    (void)out;
    (void)k;

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ctrl[13] = 0.0f;
        ctrl[14] = 0.0f;
    }

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }

    const float invH = ctrl[0];
    const float invH2 = ctrl[1];

    float drag = ctrl[4];
    const float lift = ctrl[5];
    const float windX = ctrl[6];
    const float windY = ctrl[7];
    const float windZ = ctrl[8];

    const bool hasWind = (windX != 0.0f) || (windY != 0.0f) || (windZ != 0.0f);
    if (hasWind && drag <= 0.0f && lift <= 0.0f) {
        drag = 0.05f;
    }

    float *pos = data + 6;
    float *grad = data + 6 + 3 * n;
    float *invMass = ctrl + 16 + 6 * n;
    float *mass = ctrl + 16 + 7 * n;
    float *target = ctrl + 16 + 8 * n;
    float *prev = ctrl + 16 + 11 * n;
    float *normal = ctrl + 16 + 14 * n;

    const int b = i * 3;

    if (invMass[i] <= 0.0f) {
        grad[b + 0] = 0.0f;
        grad[b + 1] = 0.0f;
        grad[b + 2] = 0.0f;
        return;
    }

    const float mInvH2 = mass[i] * invH2;

    const float x = pos[b + 0];
    const float y = pos[b + 1];
    const float z = pos[b + 2];

    const float tx = target[b + 0];
    const float ty = target[b + 1];
    const float tz = target[b + 2];

    float gx = mInvH2 * (x - tx);
    float gy = mInvH2 * (y - ty);
    float gz = mInvH2 * (z - tz);

    if (drag > 0.0f || lift > 0.0f) {
        const float xPrev = prev[b + 0];
        const float yPrev = prev[b + 1];
        const float zPrev = prev[b + 2];

        const float nx = normal[b + 0];
        const float ny = normal[b + 1];
        const float nz = normal[b + 2];

        const float vCurrX = (x - xPrev) * invH;
        const float vCurrY = (y - yPrev) * invH;
        const float vCurrZ = (z - zPrev) * invH;

        const float vRelX = windX - vCurrX;
        const float vRelY = windY - vCurrY;
        const float vRelZ = windZ - vCurrZ;

        const float vnDot = vRelX * nx + vRelY * ny + vRelZ * nz;

        const float vnX = nx * vnDot;
        const float vnY = ny * vnDot;
        const float vnZ = nz * vnDot;

        const float vtX = vRelX - vnX;
        const float vtY = vRelY - vnY;
        const float vtZ = vRelZ - vnZ;

        gx -= drag * vnX + lift * vtX;
        gy -= drag * vnY + lift * vtY;
        gz -= drag * vnZ + lift * vtZ;
    }

    grad[b + 0] = 0.0f;
    grad[b + 1] = 0.0f;
    grad[b + 2] = 0.0f;

    grad[b + 0] += gx;
    grad[b + 1] += gy;
    grad[b + 2] += gz;
}

extern "C" __global__ void nedo_pins(float *ctrl, float *data, float *in, float *out, int n,
                                     int k) {
    (void)out;
    (void)k;

    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    float *grad = data + 6 + 3 * n;
    float *invMass = ctrl + 16 + 6 * n;

    unsigned int bits = 0u;

    if (i < n) {
        const int b = i * 3;

        float gx = grad[b + 0];
        float gy = grad[b + 1];
        float gz = grad[b + 2];

        if (invMass[i] <= 0.0f) {
            gx = 0.0f;
            gy = 0.0f;
            gz = 0.0f;
            grad[b + 0] = 0.0f;
            grad[b + 1] = 0.0f;
            grad[b + 2] = 0.0f;
        } else if (ctrl[16 + 17 * n] > 0.0f && ctrl[16 + 17 * n + 3] == 0.0f) {
            const float *pos = data + 6 + b;
            const float *prev = ctrl + 16 + 11 * n + b;
            nedoContactGrad(ctrl + 16 + 17 * n, make_float3(pos[0], pos[1], pos[2]),
                            make_float3(prev[0], prev[1], prev[2]), &gx, &gy, &gz);
            grad[b] = gx;
            grad[b + 1] = gy;
            grad[b + 2] = gz;
        }

        in[b + 0] = gx;
        in[b + 1] = gy;
        in[b + 2] = gz;

        const float residualSquared = gx * gx + gy * gy + gz * gz;
        bits = __float_as_uint(residualSquared);
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const unsigned int other = __shfl_down_sync(0xffffffffu, bits, offset);
        bits = max(bits, other);
    }

    if ((threadIdx.x & 31) == 0) {
        atomicMax(reinterpret_cast<unsigned int *>(&ctrl[13]), bits);
    }
}

extern "C" __global__ void nedo_rms(float *ctrl, float *data, float *in, float *out, int n, int k) {
    // A single CTA fetches contiguous tiles, leaving the ordered FP32
    // sum in lane zero. Alternate the buffers so the next tile can be
    // filled while the previous tile is being consumed.
    __shared__ float buf[2][256];

    const int tid = (int)threadIdx.x;
    const int n3 = 3 * n;

    float sum = 0.0f;

    if (n3 > 0) {
        buf[0][tid] = (tid < n3) ? in[tid] : 0.0f;
        buf[0][tid + 128] = (tid + 128 < n3) ? in[tid + 128] : 0.0f;
        __syncthreads();

        int cur = 0;

        for (int base = 0; base < n3; base += 256) {
            const int next_base = base + 256;
            const bool has_next = next_base < n3;

            float nxt0 = 0.0f;
            float nxt1 = 0.0f;

            if (has_next) {
                nxt0 = (next_base + tid < n3) ? in[next_base + tid] : 0.0f;
                nxt1 = (next_base + tid + 128 < n3) ? in[next_base + tid + 128] : 0.0f;
            }

            if (tid == 0) {
                const int rem = n3 - base;
                const int valid = (rem < 256) ? rem : 256;
#pragma unroll 16
                for (int i = 0; i < valid; ++i) {
                    const float v = buf[cur][i];
                    sum = __fadd_rn(sum, __fmul_rn(v, v));
                }
            }

            if (!has_next) {
                break;
            }

            const int nxt = cur ^ 1;
            buf[nxt][tid] = nxt0;
            buf[nxt][tid + 128] = nxt1;
            __syncthreads();
            cur = nxt;
        }
    }

    if (tid != 0) {
        return;
    }

    const float rms = sqrtf(sum / (float)n3) + ctrl[9];

    in[n * (3 + 6 * k)] = rms;

    if (!(rms > 0.0f && rms <= FLT_MAX)) {
        ctrl[15] = 1.0f;
    }
}

__device__ __forceinline__ float nedoClamp(float x, float a, float b) {
    return x < a ? a : (x > b ? b : x);
}
__device__ __forceinline__ float nedoAnchorLimit(float alpha, float a0, float a1, float a2,
                                                 float d0, float d1, float d2, float r2) {
    float qa = d0 * d0 + d1 * d1 + d2 * d2;
    if (qa > 1e-12f) {
        float qb = a0 * d0 + a1 * d1 + a2 * d2;
        float qc = a0 * a0 + a1 * a1 + a2 * a2 - r2;
        if (qc <= 0.0f) {
            float disc = fmaxf(qb * qb - qa * qc, 0.0f);
            float t = (-qb + (float)sqrt((double)disc)) / qa;
            if (t < 0.0f) t = 0.0f;
            if (t < alpha) alpha = t;
        } else if (qb < 0.0f) {
            float t = -qb / qa;
            if (t < 0.0f) t = 0.0f;
            if (t < alpha) alpha = t;
        } else
            alpha = 0.0f;
    }
    return alpha;
}
__device__ __forceinline__ void nedoSticky(float *ctrl) {
    atomicMax((int *)&ctrl[15], __float_as_int(2.0f));
}

extern "C" __global__ void nedo_dat(float *ctrl, float *data, float *in, float *out, int n, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int b = 3 * i;
    float *pred = out + b;
    float *actual = ctrl + 16 + 3 * n + b;
    float dx0 = pred[0], dx1 = pred[1], dx2 = pred[2];
    bool bad = !isfinite(dx0) || !isfinite(dx1) || !isfinite(dx2);
    if (bad) nedoSticky(ctrl);
    if (bad || ctrl[16 + 6 * n + i] <= 0.0f) {
        pred[0] = pred[1] = pred[2] = 0.0f;
        actual[0] = actual[1] = actual[2] = 0.0f;
        return;
    }
    float *pos = data + 6 + b;
    float *anchor = ctrl + 16 + b;
    float x0 = pos[0], x1 = pos[1], x2 = pos[2];
    float gamma = ctrl[2], rq = ctrl[3];
    float alpha = nedoContactAlpha(ctrl + 16 + 17 * n, make_float3(x0, x1, x2),
                                   make_float3(dx0, dx1, dx2), gamma);
    if (ctrl[16 + 17 * n + 3] != 0.0f) alpha = fminf(alpha, actual[0]);
    if (rq > 0.0f) {
        float rAllow = 0.5f * gamma * rq;
        float rAllow2 = rAllow * rAllow;
        float a0 = x0 - anchor[0], a1 = x1 - anchor[1], a2 = x2 - anchor[2];
        float c0 = a0 + dx0 * alpha, c1 = a1 + dx1 * alpha, c2 = a2 + dx2 * alpha;
        if (c0 * c0 + c1 * c1 + c2 * c2 > rAllow2)
            alpha = nedoAnchorLimit(alpha, a0, a1, a2, dx0, dx1, dx2, rAllow2);
    }
    alpha = alpha < 0.0f ? 0.0f : (alpha > 1.0f ? 1.0f : alpha);
    dx0 *= alpha;
    dx1 *= alpha;
    dx2 *= alpha;
    x0 += dx0;
    x1 += dx1;
    x2 += dx2;
    actual[0] = dx0;
    actual[1] = dx1;
    actual[2] = dx2;
    pos[0] = x0;
    pos[1] = x1;
    pos[2] = x2;
    if (rq > 0.0f) {
        float e0 = x0 - anchor[0], e1 = x1 - anchor[1], e2 = x2 - anchor[2];
        float disp2 = e0 * e0 + e1 * e1 + e2 * e2;
        if (disp2 >= 0.0f)
            atomicMax((unsigned int *)&ctrl[14], (unsigned int)__float_as_uint(disp2));
    }
}

// Squaring float inputs in double is exact. Every nonzero partial sum
// is normal, even for subnormal float inputs. For m <= INT_MAX each
// nonnegative sum (serial or tree) has relative error <= m*u/(1-m*u),
// u=2^-53. The band below covers both errors and rounds outwards. Accept
// only if the entire interval gives one float. Otherwise replay in order.
static __device__ __forceinline__ float nedoOrderedNorm(const float *x, int m, double sum) {
    double band = 8.0 * ((double)m + 1.0) * DBL_EPSILON;
    float lo = (float)sqrt(__dmul_rd(sum, 1.0 - band));
    float hi = (float)sqrt(__dmul_ru(sum, 1.0 + band));
    if (lo == hi) return lo;
    double serial = 0;
#pragma unroll 16
    for (int j = 0; j < m; ++j) {
        double v = x[j];
        serial += v * v;
    }
    return (float)sqrt(serial);
}

// One 128-thread CTA handles both norms. Only thread zero consumes them.
static __device__ __forceinline__ void nedoNormPair(const float *pred, const float *actual, int m,
                                                    float &normPred, float &normActual) {
    __shared__ double ps[4], as[4];
    int t = threadIdx.x;
    double p = 0, a = 0;
#pragma unroll 8
    for (int j = t; j < m; j += 128) {
        double x = pred[j], y = actual[j];
        p += x * x;
        a += y * y;
    }
#pragma unroll
    for (int off = 16; off; off /= 2) {
        p += __shfl_down_sync(0xffffffffu, p, off);
        a += __shfl_down_sync(0xffffffffu, a, off);
    }
    if ((t & 31) == 0) {
        ps[t / 32] = p;
        as[t / 32] = a;
    }
    __syncthreads();
    if (t == 0) {
        normPred = nedoOrderedNorm(pred, m, (ps[0] + ps[1]) + (ps[2] + ps[3]));
        normActual = nedoOrderedNorm(actual, m, (as[0] + as[1]) + (as[2] + as[3]));
    }
}

extern "C" __global__ void nedo_correction(float *ctrl, float *data, float *in, float *out, int n,
                                           int k) {
    int m = 3 * n;
    float normPred, normActual;
    nedoNormPair(out, ctrl + 16 + m, m, normPred, normActual);
    if (threadIdx.x != 0) return;
    int scaleIdx = n * (3 + 6 * k) + 1;
    float oldScale = out[m];
    bool bad = !isfinite(normPred) || !isfinite(normActual) || !(oldScale > 0.0f) ||
               !isfinite(oldScale) || !isfinite(out[m + 1]);
    float ratio = 1.0f;
    if (!bad && normPred > ctrl[10]) {
        ratio = nedoClamp(normActual / (normPred + ctrl[10]), 0.1f, 1.0f);
        if (!isfinite(ratio)) {
            bad = true;
            ratio = 1.0f;
        }
    }
    float scaleNew = oldScale * ratio;
    if (!bad) {
        scaleNew = nedoClamp(scaleNew, ctrl[11], ctrl[12]);
        if (!isfinite(scaleNew)) bad = true;
    }
    if (bad) nedoSticky(ctrl);
    in[scaleIdx] = scaleNew;
}

extern "C" __global__ void nedo_history(float *ctrl, float *data, float *in, float *out, int n,
                                        int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int b = 3 * i, m = 3 * n;
    float *gradHist = in + m;
    float *dxHist = in + m + k * m;
    for (int h = k - 1; h >= 1; h--) {
        int dst = h * m + b, src = (h - 1) * m + b;
        gradHist[dst] = gradHist[src];
        gradHist[dst + 1] = gradHist[src + 1];
        gradHist[dst + 2] = gradHist[src + 2];
        dxHist[dst] = dxHist[src];
        dxHist[dst + 1] = dxHist[src + 1];
        dxHist[dst + 2] = dxHist[src + 2];
    }
    if (k > 0) {
        const float *actual = ctrl + 16 + 3 * n;
        gradHist[b] = in[b];
        gradHist[b + 1] = in[b + 1];
        gradHist[b + 2] = in[b + 2];
        dxHist[b] = actual[b];
        dxHist[b + 1] = actual[b + 1];
        dxHist[b + 2] = actual[b + 2];
    }
    float gamma = ctrl[2], rq = ctrl[3];
    if (rq > 0.0f && sqrtf(ctrl[14]) >= 0.45f * gamma * rq) {
        float *pos = data + 6 + b;
        float *anchor = ctrl + 16 + b;
        anchor[0] = pos[0];
        anchor[1] = pos[1];
        anchor[2] = pos[2];
    }
}
