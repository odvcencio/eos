// Each element writes its own contiguous slots. An ordered vertex gather
// preserves triangle/hinge/tet summation order with no float atomics.
static __device__ __forceinline__ float3 add(float3 a, float3 b) {
    return make_float3(a.x+b.x, a.y+b.y, a.z+b.z);
}
static __device__ __forceinline__ float3 sub(float3 a, float3 b) {
    return make_float3(a.x-b.x, a.y-b.y, a.z-b.z);
}
static __device__ __forceinline__ float3 mul(float3 a, float s) {
    return make_float3(a.x*s, a.y*s, a.z*s);
}
static __device__ __forceinline__ float3 neg(float3 a) {
    return make_float3(-a.x, -a.y, -a.z);
}
static __device__ __forceinline__ float dot(float3 a, float3 b) {
    return a.x*b.x + a.y*b.y + a.z*b.z;
}
static __device__ __forceinline__ float3 cross(float3 a, float3 b) {
    return make_float3(a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x);
}
static __device__ __forceinline__ float clip(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

// Material constants: mu, lambda, thickness, bending stiffness, plastic
// yield angle and hardening. They can change between graph replays.
extern "C" __global__ void nedo_tri(const float3 *x, const unsigned *idx, const float *inv, const float *area, const float *mat, float3 *out, int count) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) {
        return;
    }

    const float mu = mat[0];
    const float lam = mat[1];
    const float thick = mat[2];

    float3 *o0 = &out[t * 3 + 0];
    float3 *o1 = &out[t * 3 + 1];
    float3 *o2 = &out[t * 3 + 2];

    if (mu == 0.0f && lam == 0.0f) {
        const float3 zero = {0.0f, 0.0f, 0.0f};
        *o0 = zero;
        *o1 = zero;
        *o2 = zero;
        return;
    }

    const unsigned v0 = idx[t * 3 + 0];
    const unsigned v1 = idx[t * 3 + 1];
    const unsigned v2 = idx[t * 3 + 2];

    const float3 x0 = x[v0];
    const float3 x1 = x[v1];
    const float3 x2 = x[v2];

    const float3 e1 = sub(x1, x0);
    const float3 e2 = sub(x2, x0);

    const int db = t * 4;
    const float b00 = inv[db + 0];
    const float b01 = inv[db + 1];
    const float b10 = inv[db + 2];
    const float b11 = inv[db + 3];

    const float3 f0 = add(mul(e1, b00), mul(e2, b10));
    const float3 f1 = add(mul(e1, b01), mul(e2, b11));

    const float3 cr = cross(f0, f1);
    const float jVal = (float)sqrt((double)dot(cr, cr) + 1e-12);
    const float3 nHat = mul(cr, 1.0f / jVal);

    const float dPsiDJ_term = lam * (jVal - 1.0f);
    const float dPsiDJ = dPsiDJ_term - mu;

    const float3 p0 = add(mul(f0, mu), mul(cross(f1, nHat), dPsiDJ));
    const float3 p1 = add(mul(f1, mu), mul(cross(nHat, f0), dPsiDJ));

    const float vol = area[t] * thick;

    const float3 g1 = mul(add(mul(p0, b00), mul(p1, b01)), vol);
    const float3 g2 = mul(add(mul(p0, b10), mul(p1, b11)), vol);
    const float3 g0 = sub(neg(g1), g2);

    *o0 = g0;
    *o1 = g1;
    *o2 = g2;
}

extern "C" __global__ void nedo_bend(const float3 *x, const unsigned *idx, const float *weights, const float *mat, float *state, float3 *out, int count) {
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= count) {
        return;
    }

    float3 *outH = out + h * 4;
    outH[0] = make_float3(0.0f, 0.0f, 0.0f);
    outH[1] = make_float3(0.0f, 0.0f, 0.0f);
    outH[2] = make_float3(0.0f, 0.0f, 0.0f);
    outH[3] = make_float3(0.0f, 0.0f, 0.0f);

    float kb = mat[3];
    if (!(kb > 0.0f)) return;
    float thetaY = mat[4];
    float hard = mat[5];
    if (hard < 0.0f) {
        hard = 0.0f;
    }

    int hb = h * 4;
    unsigned v0 = idx[hb + 0];
    unsigned v1 = idx[hb + 1];
    unsigned v2 = idx[hb + 2];
    unsigned v3 = idx[hb + 3];

    float3 x0 = x[v0];
    float3 x1 = x[v1];
    float3 x2 = x[v2];
    float3 x3 = x[v3];

    float3 e = sub(x1, x0);
    float3 e1 = sub(x2, x0);
    float3 e2 = sub(x3, x0);

    float eLen2 = dot(e, e);
    float3 n1 = cross(e, e1);
    float3 n2 = cross(e2, e);
    float n1Len2 = dot(n1, n1);
    float n2Len2 = dot(n2, n2);

    if (eLen2 <= 1e-10f || n1Len2 <= 1e-10f || n2Len2 <= 1e-10f) {
        return;
    }

    float eLen = (float)sqrt((double)eLen2);
    float n1Len = (float)sqrt((double)n1Len2);
    float n2Len = (float)sqrt((double)n2Len2);

    float3 eHat = mul(e, 1.0f / eLen);
    float3 n1Hat = mul(n1, 1.0f / n1Len);
    float3 n2Hat = mul(n2, 1.0f / n2Len);

    float cosT = clip(dot(n1Hat, n2Hat), -1.0f, 1.0f);
    float sinT = dot(cross(n1Hat, n2Hat), eHat);
    float theta = (float)atan2((double)sinT, (double)cosT);

    float pOld = state[hb + 0];
    float alphaOld = state[hb + 1];
    float trial = theta - pOld;
    float pNew = pOld;
    float alphaNew = alphaOld;

    if (thetaY > 0.0f) {
        float absTrial = (float)fabs((double)trial);
        float crit = thetaY + hard * alphaOld;
        if (absTrial > crit) {
            float dGamma = (absTrial - crit) / (1.0f + hard);
            float dir = 1.0f;
            if (trial < 0.0f) {
                dir = -1.0f;
            }
            pNew = pOld + dir * dGamma;
            alphaNew = alphaOld + dGamma;
        }
    }

    state[hb + 2] = pNew;
    state[hb + 3] = alphaNew;

    float dTheta = theta - pNew;
    float kw = kb * weights[h];
    float scale = kw * dTheta;

    float3 g2 = mul(n1, -eLen / n1Len2);
    float3 g3 = mul(n2, -eLen / n2Len2);
    float w1 = dot(e1, e) / eLen2;
    float w2 = dot(e2, e) / eLen2;
    float3 g1 = sub(mul(g2, -w1), mul(g3, w2));
    float3 g0 = sub(sub(neg(g1), g2), g3);

    outH[0] = mul(g0, scale);
    outH[1] = mul(g1, scale);
    outH[2] = mul(g2, scale);
    outH[3] = mul(g3, scale);
}

extern "C" __global__ void nedo_tet(const float3 *x, const unsigned *idx, const float *inv, const float *volumes, const float *mat, float3 *out, int count) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;

    const float mu = mat[0];
    const float lam = mat[1];

    int tb = t * 4;
    if (mu == 0.0f && lam == 0.0f) {
        for (int j = 0; j < 4; ++j) out[tb+j] = make_float3(0, 0, 0);
        return;
    }
    unsigned v0 = idx[tb];
    unsigned v1 = idx[tb + 1];
    unsigned v2 = idx[tb + 2];
    unsigned v3 = idx[tb + 3];

    float3 x0 = x[v0];
    float3 x1 = x[v1];
    float3 x2 = x[v2];
    float3 x3 = x[v3];

    float3 e1 = sub(x1, x0);
    float3 e2 = sub(x2, x0);
    float3 e3 = sub(x3, x0);

    int db = t * 9;
    float b00 = inv[db + 0];
    float b01 = inv[db + 1];
    float b02 = inv[db + 2];
    float b10 = inv[db + 3];
    float b11 = inv[db + 4];
    float b12 = inv[db + 5];
    float b20 = inv[db + 6];
    float b21 = inv[db + 7];
    float b22 = inv[db + 8];

    float3 f0 = add(add(mul(e1, b00), mul(e2, b10)), mul(e3, b20));
    float3 f1 = add(add(mul(e1, b01), mul(e2, b11)), mul(e3, b21));
    float3 f2 = add(add(mul(e1, b02), mul(e2, b12)), mul(e3, b22));

    float3 c0 = cross(f1, f2);
    float3 c1 = cross(f2, f0);
    float3 c2 = cross(f0, f1);
    float jVal = dot(f0, c0);
    float dPsiDJ = lam * (jVal - 1.0f) - mu;

    float3 p0 = add(mul(f0, mu), mul(c0, dPsiDJ));
    float3 p1 = add(mul(f1, mu), mul(c1, dPsiDJ));
    float3 p2 = add(mul(f2, mu), mul(c2, dPsiDJ));

    float vol = volumes[t];
    float3 g1 = mul(add(add(mul(p0, b00), mul(p1, b01)), mul(p2, b02)), vol);
    float3 g2 = mul(add(add(mul(p0, b10), mul(p1, b11)), mul(p2, b12)), vol);
    float3 g3 = mul(add(add(mul(p0, b20), mul(p1, b21)), mul(p2, b22)), vol);
    float3 g0 = sub(sub(neg(g1), g2), g3);

    out[tb + 0] = g0;
    out[tb + 1] = g1;
    out[tb + 2] = g2;
    out[tb + 3] = g3;
}

extern "C" __global__ void nedo_gather(const float3 *slots, const unsigned *csr,
                                       float3 *gradient, int n) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;
    float3 sum = gradient[v];
    for (unsigned j = csr[v]; j < csr[v+1]; ++j) {
        sum = add(sum, slots[csr[n+1+j]]);
    }
    gradient[v] = sum;
}
