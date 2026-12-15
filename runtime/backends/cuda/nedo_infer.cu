// NeDO v1, inference only. Regenerate with go generate -run nedo_infer.
// Keep FP32 products and sums separate (--fmad=false). The CPU oracle
// accumulates in index order, including bias first and residual last.
static __device__ __forceinline__ float gelu(float x) {
    float cube = x * x * x;
    float a = 0.7978845608f * (x + 0.044715f * cube);
    return (0.5f * x) * (1.0f + (float)tanh((double)a));
}

static __device__ __forceinline__ float clamp_f32(float v, float lo, float hi) {
    if (isnan(v)) return (lo <= 0.0f && hi >= 0.0f) ? 0.0f : lo;
    return fminf(hi, fmaxf(lo, v));
}

// The host input is grad, K gradient slots, K displacement slots, RMS, scale.
extern "C" __global__ void nedo_pack(const float *in, float *features, int n, int f) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * f) return;
    int v = i / f, k = i % f;
    float denom = in[n * f + (k >= (f + 3) / 2)];
    features[i] = in[(k / 3 * n + v) * 3 + k % 3] / denom;
}

// Pretranspose W once on upload. A warp owns 32 output channels and
// broadcasts a tile of X, preserving the serial dot order in each lane.
// All lanes execute the shuffle, including the last partial output tile.
extern "C" __global__ void nedo_dense(
    const float *x, const float *w, const float *bias, float *y,
    const float *residual, int n, int inner, int width, int activate) {
    int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (r >= n) return;
    int lane = threadIdx.x % 32, c = 32 * blockIdx.y + lane;
    float acc = c < width ? bias[c] : 0.0f;
    int k = 0;
    for (; k + 32 <= inner; k += 32) {
        float xi = x[r * inner + k + lane];
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            float weight = c < width ? w[(k+j)*width + c] : 0.0f;
            acc = __fadd_rn(acc, __fmul_rn(__shfl_sync(0xffffffff, xi, j), weight));
        }
    }
    if (c >= width) return;
    for (; k < inner; ++k)
        acc = __fadd_rn(acc, __fmul_rn(x[r * inner + k], w[k * width + c]));
    if (activate) acc = gelu(acc);
    if (residual) acc = residual[r * width + c] + acc;
    y[r * width + c] = acc;
}

// For aligned dense layers, share X and W across 16 rows by 32 outputs.
// Each thread owns two rows by two columns and accumulates each dot in
// increasing K order. Alternating buffers need only one barrier per tile.
extern "C" __global__ void nedo_dense_tiled(
    const float *x, const float *w, const float *bias, float *y,
    const float *residual, int n, int inner, int width, int activate) {
    __shared__ float xs[2][16][36], ws[2][32][32];
    int row = blockIdx.x * 16, col = blockIdx.y * 32;
    int t = threadIdx.x, lane = t % 32;
    int r = (t / 16) * 2, c = (t % 16) * 2;
    float a = bias[col+c], b = bias[col+c+1], d = a, e = b;
    for (int k = 0, buf = 0; k < inner; k += 32, buf ^= 1) {
        #pragma unroll
        for (int i = 0; i < 16; i += 4) {
            int j = i + t/32;
            xs[buf][j][lane] = row+j < n ? x[(row+j)*inner+k+lane] : 0.0f;
        }
        #pragma unroll
        for (int i = 0; i < 32; i += 4) {
            int j = i + t/32;
            ws[buf][j][lane] = w[(k+j)*width+col+lane];
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            float x0 = xs[buf][r][j], x1 = xs[buf][r+1][j];
            float w0 = ws[buf][j][c], w1 = ws[buf][j][c+1];
            a = __fadd_rn(a, __fmul_rn(x0, w0));
            b = __fadd_rn(b, __fmul_rn(x0, w1));
            d = __fadd_rn(d, __fmul_rn(x1, w0));
            e = __fadd_rn(e, __fmul_rn(x1, w1));
        }
    }
    float acc[4] = {a,b,d,e};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int v = row+r+i/2;
        if (v < n) {
            int idx = v*width+col+c+i%2;
            float value = activate ? gelu(acc[i]) : acc[i];
            y[idx] = residual ? residual[idx]+value : value;
        }
    }
}

// Every block handles one vertex. Reduce channels in CPU order.
static __device__ __forceinline__ float normalize(
    float *row, const float *gain, const float *bias, int h, float eps) {
    int c = threadIdx.x;
    __shared__ float mean, inv;
    __syncthreads();
    if (!c) {
        float sum = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < h; ++i) sum += row[i];
        mean = sum / (float)h;
        float var = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < h; ++i) {
            float d = row[i] - mean;
            var += d * d;
        }
        inv = 1.0f / sqrtf(var / (float)h + eps);
    }
    __syncthreads();
    return c < h ? (row[c]-mean) * inv * gain[c] + bias[c] : 0.0f;
}

// CSR is stored as row offsets followed by column indices. A null pointer
// selects ordinary LayerNorm for the direction head.
extern "C" __global__ void nedo_norm(
    const float *x, const unsigned *csr, const float *gain, const float *bias,
    float *y, int n, int h, float eps) {
    int v = blockIdx.x, c = threadIdx.x;
    __shared__ float row[128];
    if (c < h) {
        if (csr) {
            unsigned start = csr[v], end = csr[v+1];
            float sum = 0.0f;
            for (unsigned j = start; j < end; ++j)
                sum += x[csr[n+1+j] * h + c];
            row[c] = start == end ? 0.0f : sum * (1.0f / (float)(end-start));
        } else {
            row[c] = x[v*h+c];
        }
    }
    float z = normalize(row, gain, bias, h, eps);
    if (c < h) y[v*h+c] = z;
}

// The scale MLP operates once per mesh. Both dense matrices are stored in
// input-major order. Output layout: 3*N displacements, scale, log delta.
extern "C" __global__ void nedo_scale(
    const float *v, const float *in, const float *gain, const float *bias,
    const float *w1, const float *b1, const float *w2, const float *b2,
    float *out, int n, int f, int h, float eps, float limit, float low, float high) {
    int c = threadIdx.x;
    __shared__ float row[128], hidden[128];
    if (c < h) {
        float acc = 0.0f;
        #pragma unroll 16
        for (int j = 0; j < n; ++j) acc += v[j*h+c];
        row[c] = acc * (1.0f/(float)n);
    }
    float z = normalize(row, gain, bias, h, eps);
    if (c < h) row[c] = z;
    __syncthreads();
    if (c < h) {
        float acc = b1[c];
        #pragma unroll 8
        for (int i = 0; i < h; ++i) acc += w1[i*h+c] * row[i];
        hidden[c] = gelu(acc);
    }
    __syncthreads();
    if (!c) {
        float delta = b2[0];
        #pragma unroll 8
        for (int i = 0; i < h; ++i) delta += w2[i] * hidden[i];
        delta = clamp_f32(delta, -limit, limit);
        out[3*n+1] = delta;
        out[3*n] = clamp_f32(in[n*f+1] * (float)exp((double)delta), low, high);
    }
}

// The last three outputs have too few channels to use a full warp per row.
extern "C" __global__ void nedo_output(
    const float *x, const float *w, const float *bias, float *out, int n, int h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n*3) return;
    int r = i/3, c = i%3;
    float acc = bias[c];
    #pragma unroll 8
    for (int k = 0; k < h; k++) acc += w[k*3+c] * x[r*h+k];
    out[i] = acc * out[n*3];
}

// normalize384 is normalize() for up to 384 channels (3 * MaxLatentDim).
// Every thread normalizes channels threadIdx.x, threadIdx.x + blockDim.x,
// ... in place in row, in CPU channel order for mean and variance.
static __device__ __forceinline__ float normalize384(
    float *row, const float *gain, const float *bias, int dim, float eps) {
    __shared__ float mean, inv;
    __syncthreads();
    if (!threadIdx.x) {
        float sum = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < dim; ++i) sum += row[i];
        mean = sum / (float)dim;
        float var = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < dim; ++i) {
            float d = row[i] - mean;
            var += d * d;
        }
        inv = 1.0f / sqrtf(var / (float)dim + eps);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < dim; i += blockDim.x)
        row[i] = (row[i] - mean) * inv * gain[i] + bias[i];
    __syncthreads();
    return threadIdx.x < dim ? row[threadIdx.x] : 0.0f;
}

// Laplacian aggregation norm: channels [0, h) hold the 1-ring mean
// (0 for a vertex with no neighbors) and channels [h, 2*h) hold
// x - mean, matching the CPU LaplacianAgg layout before LayerNorm.
extern "C" __global__ void nedo_norm_lap(
    const float *x, const unsigned *csr, const float *gain, const float *bias,
    float *y, int n, int h, float eps) {
    int v = blockIdx.x, c = threadIdx.x;
    __shared__ float row[384];
    if (c < h) {
        unsigned start = csr[v], end = csr[v+1];
        float m = 0.0f;
        if (start != end) {
            float sum = 0.0f;
            for (unsigned j = start; j < end; ++j)
                sum += x[csr[n+1+j] * h + c];
            m = sum * (1.0f / (float)(end-start));
        }
        row[c] = m;
        row[h + c] = x[v*h + c] - m;
    }
    normalize384(row, gain, bias, 2*h, eps);
    if (c < h) {
        y[v*(2*h) + c] = row[c];
        y[v*(2*h) + c + h] = row[h + c];
    }
}

// Per-channel global mean over all vertices: one block per channel,
// threads stride over vertices and tree-reduce. Launch 256 threads.
extern "C" __global__ void nedo_global_mean_infer(const float *v_in, float *g_mean, int n, int h) {
    int c = blockIdx.x;
    if (c >= h) return;
    __shared__ float partial[256];
    float acc = 0.0f;
    if (n > 0) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) acc += v_in[i*h + c];
    }
    partial[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < (unsigned)stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
    }
    if (!threadIdx.x) g_mean[c] = n > 0 ? partial[0] * (1.0f / (float)n) : 0.0f;
}

// Global-context aggregation norm: channels hold the 1-ring mean, then
// x - mean when use_lap, then the global mean when use_glob, matching
// the CPU aggMean layout before LayerNorm over aggDim <= 384 channels.
extern "C" __global__ void nedo_norm_lap_glob(
    const float *x, const unsigned *csr, const float *g_mean,
    const float *gain, const float *bias, float *y,
    int n, int h, float eps, int use_lap, int use_glob) {
    int v = blockIdx.x, c = threadIdx.x;
    __shared__ float row[384];
    int aggDim = h * (1 + use_lap + use_glob);
    if (c < h) {
        unsigned start = csr[v], end = csr[v+1];
        float m = 0.0f;
        if (start != end) {
            float sum = 0.0f;
            for (unsigned j = start; j < end; ++j)
                sum += x[csr[n+1+j] * h + c];
            m = sum * (1.0f / (float)(end-start));
        }
        row[c] = m;
        if (use_lap) row[h + c] = x[v*h + c] - m;
        if (use_glob) row[h * (1 + use_lap) + c] = g_mean[c];
    }
    normalize384(row, gain, bias, aggDim, eps);
    for (int i = threadIdx.x; i < aggDim; i += blockDim.x)
        y[v*aggDim + i] = row[i];
}

// Local-scale direction head: w is host-transposed to [h, 4] like
// nedo_output, so w[k*4 + o] reads the logical element w[o*h + k].
// The fourth output is the clamped per-vertex log scale.
extern "C" __global__ void nedo_output_local_scale(
    const float *x, const float *w, const float *bias, float *out, int n, int h,
    float local_scale_max) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;
    float d0 = bias[0], d1 = bias[1], d2 = bias[2], d3 = bias[3];
    #pragma unroll 8
    for (int k = 0; k < h; ++k) {
        float xk = x[v*h + k];
        d0 += w[k*4 + 0] * xk;
        d1 += w[k*4 + 1] * xk;
        d2 += w[k*4 + 2] * xk;
        d3 += w[k*4 + 3] * xk;
    }
    float a = clamp_f32(d3, -local_scale_max, local_scale_max);
    float eff = out[n*3] * expf(a);
    out[3*v + 0] = eff * d0;
    out[3*v + 1] = eff * d1;
    out[3*v + 2] = eff * d2;
}

// ---- NeDO v4 (CurvaturePrecond / EdgeWeightAgg / ResidualSkip) ----
//
// diag_h is refreshed every iteration by the host (captured memcpy of the
// pinned DiagH staging buffer, or 1.0 fill when absent), so it must never
// be baked into the graph as a scalar. stats[3] holds
// [rms_g, rms_p, mean_log_h] computed on device; s_new / rms_p are read
// through pointers below for the same reason (they change every step).

// Block-0 reduction: launch exactly 1 block of 256 threads. Sums of
// squares use double accumulation so extreme (e.g. 1e6x) gradients do
// not overflow float32 the way the legacy float32 sum would.
//   hi  = fmaxf(diag_h[i], 1e-8f)   (diag_h buffer is 1.0-filled if absent)
//   p   = use_precond ? g/hi : g
// Also writes p_curr, sqrt_diag = sqrtf(hi), log_diag = logf(hi)
// (log_diag is 0 when precond is off, matching the CPU workspace).
extern "C" __global__ void nedo_v4_reduce_stats(
    const float *grad_curr, const float *diag_h, float *p_curr,
    float *sqrt_diag, float *log_diag, float *stats,
    int n, float rms_eps, int use_precond) {
    __shared__ double sh_g[256], sh_p[256], sh_l[256];
    double sq_g = 0.0, sq_p = 0.0, log_sum = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float hi = fmaxf(diag_h ? diag_h[i] : 1.0f, 1e-8f);
        float lg = use_precond ? logf(hi) : 0.0f;
        if (log_diag) log_diag[i] = lg;
        if (sqrt_diag) sqrt_diag[i] = sqrtf(hi);
        log_sum += (double)lg;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            float g = grad_curr[3*i + c];
            float p = use_precond ? g / hi : g;
            if (p_curr) p_curr[3*i + c] = p;
            sq_g += (double)g * (double)g;
            sq_p += (double)p * (double)p;
        }
    }
    sh_g[threadIdx.x] = sq_g;
    sh_p[threadIdx.x] = sq_p;
    sh_l[threadIdx.x] = log_sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < (unsigned)stride) {
            sh_g[threadIdx.x] += sh_g[threadIdx.x + stride];
            sh_p[threadIdx.x] += sh_p[threadIdx.x + stride];
            sh_l[threadIdx.x] += sh_l[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (!threadIdx.x) {
        double denom = 3.0 * (double)n;
        float rms_g = (float)sqrt(sh_g[0] / denom);
        float rms_p = (float)sqrt(sh_p[0] / denom);
        stats[0] = rms_g + rms_eps;
        stats[1] = rms_p + rms_eps;
        stats[2] = use_precond ? (float)(sh_l[0] / (double)n) : 0.0f;
        stats[3] = stats[4] = stats[5] = stats[6] = stats[7] = 0.0f;
    }
}

// Pack the v4 encoder input (F = 3 + 6*k_his + 4) from the host input
// buffer `in` ([gradCurr | gradHist | dxHist | rms | scalePrev], where
// scalePrev lives at in[n*f+1] exactly as in nedo_scale):
//   [0..2]                p_curr / rms_p
//   [3+3*slot ..]         (gradHist[slot] / hi) / rms_p
//   [3+3*k_his+3*slot ..] dxHist[slot] / (scalePrev*rms_p + rms_eps)
//   [3+6*k_his .. +2]     gradCurr / rms_g
//   [3+6*k_his+3]         clamp(logDiag[i]-mean_log_h, -8, 8) * 0.25f
extern "C" __global__ void nedo_v4_pack_precond(
    const float *in, const float *diag_h, const float *p_curr,
    const float *log_diag, const float *stats, float *enc_in,
    int n, int k_his, int f, float rms_eps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float rms_g = stats[0], rms_p = stats[1], mean_log_h = stats[2];
    float scale_prev = in[n*f + 1];
    float dx_denom = scale_prev * rms_p + rms_eps;
    float hi = fmaxf(diag_h ? diag_h[i] : 1.0f, 1e-8f);
    float *feat = enc_in + i*f;
    const float *grad_hist = in + 3*n;
    const float *dx_hist = in + 3*n + k_his*3*n;
    #pragma unroll
    for (int c = 0; c < 3; ++c)
        feat[c] = p_curr[3*i + c] / rms_p;
    for (int slot = 0; slot < k_his; ++slot) {
        int h_base = (slot*n + i) * 3;
        int g_off = 3 + 3*slot;
        int d_off = 3 + 3*k_his + 3*slot;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            feat[g_off + c] = (grad_hist[h_base + c] / hi) / rms_p;
            feat[d_off + c] = dx_hist[h_base + c] / dx_denom;
        }
    }
    int extra = 3 + 6*k_his;
    #pragma unroll
    for (int c = 0; c < 3; ++c)
        feat[extra + c] = in[3*i + c] / rms_g;
    float ld = clamp_f32(log_diag[i] - mean_log_h, -8.0f, 8.0f);
    feat[extra + 3] = ld * 0.25f;
}

// Weighted Laplacian/global aggregation norm. row_ptr/col_idx are split
// views of the combined CSR buffer (col_idx points past row_ptr[n]).
// Edge-weighted mean uses w_j = sqrt_diag[j] with fallback to the
// vertex itself when deg==0 || wSum<=0; the uniform branch matches
// nedo_norm_lap_glob (0 for deg==0). Then LayerNorm over aggDim.
extern "C" __global__ void nedo_v4_norm_lap_glob_weighted(
    const float *v_in, const unsigned *row_ptr, const unsigned *col_idx,
    const float *sqrt_diag, const float *g_mean,
    const float *gain, const float *bias, float *y,
    int n, int h, float eps, int use_lap, int use_glob, int use_edge_weight) {
    int v = blockIdx.x, c = threadIdx.x;
    __shared__ float row[384];
    int agg_dim = h * (1 + use_lap + use_glob);
    if (c < h) {
        unsigned start = row_ptr[v], end = row_ptr[v+1];
        float m;
        if (use_edge_weight) {
            if (start == end) {
                m = v_in[v*h + c];
            } else {
                float w_sum = 0.0f, acc = 0.0f;
                for (unsigned j = start; j < end; ++j) {
                    unsigned nb = col_idx[j];
                    float wgt = sqrt_diag ? sqrt_diag[nb] : 1.0f;
                    w_sum += wgt;
                    acc += wgt * v_in[nb*h + c];
                }
                m = w_sum > 0.0f ? acc * (1.0f / w_sum) : v_in[v*h + c];
            }
        } else if (start == end) {
            m = 0.0f;
        } else {
            float sum = 0.0f;
            for (unsigned j = start; j < end; ++j)
                sum += v_in[col_idx[j] * h + c];
            m = sum * (1.0f / (float)(end-start));
        }
        row[c] = m;
        if (use_lap) row[h + c] = v_in[v*h + c] - m;
        if (use_glob) row[h * (1 + use_lap) + c] = g_mean[c];
    }
    normalize384(row, gain, bias, agg_dim, eps);
    for (int i = threadIdx.x; i < agg_dim; i += blockDim.x)
        y[v*agg_dim + i] = row[i];
}

// Newton/residual direction output (DirOutDim=5):
//   a     = clamp(dir_raw[5*i+3], -lmax, lmax), u = s_new * expf(a)
//   r4    = clamp(dir_raw[5*i+4], -12, 12), alpha = 0.5/(1+expf(-r4))
//   dx    = u * rms_p*dir_raw[5*i+c] - alpha*p_curr[3*i+c]
// s_new and rms_p are device pointers (out[3*n] and stats[1]).
extern "C" __global__ void nedo_v4_output_newton_skip(
    const float *dir_raw, const float *p_curr,
    const float *s_new, const float *rms_p,
    float local_scale_max, float *dx_out, int n) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;
    const float *raw = dir_raw + 5*v;
    float a = clamp_f32(raw[3], -local_scale_max, local_scale_max);
    float u = s_new[0] * expf(a);
    float r4 = clamp_f32(raw[4], -12.0f, 12.0f);
    float alpha = 0.5f / (1.0f + expf(-r4));
    float rp = rms_p[0];
    #pragma unroll
    for (int c = 0; c < 3; ++c)
        dx_out[3*v + c] = u * rp * raw[c] - alpha * p_curr[3*v + c];
}

#include "nedo_elastic.cuh"
#include "nedo_iterations.cuh"
