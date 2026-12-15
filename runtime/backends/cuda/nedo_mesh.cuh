#pragma once

// Counts, then up to nedoMeshCap sorted force keys per vertex, then a
// bitset of separating planes padded to a full CTA per vertex. Distinct
// vertices make each force key unique within its destination. The order
// (point, triangle, slot) is the same as evalGradMeshSelfContact.
// Keep in sync with nedoMeshCap in nedo_mesh_linux.go.
static constexpr unsigned nedoMeshCap = 96;

static __device__ __forceinline__ float3 nedoClosest(float3 p, float3 a, float3 b, float3 c,
                                                     float3 *weights) {
    float3 ab = sub(b, a);
    float3 ac = sub(c, a);
    float3 ap = sub(p, a);
    float d1 = dot(ab, ap);
    float d2 = dot(ac, ap);
    if (d1 <= 0.f && d2 <= 0.f) {
        weights->x = 1.f;
        weights->y = 0.f;
        weights->z = 0.f;
        return a;
    }
    float3 bp = sub(p, b);
    float d3 = dot(ab, bp);
    float d4 = dot(ac, bp);
    if (d3 >= 0.f && d4 <= d3) {
        weights->x = 0.f;
        weights->y = 1.f;
        weights->z = 0.f;
        return b;
    }
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.f && d1 >= 0.f && d3 <= 0.f) {
        float v = d1 / fmaxf(d1 - d3, 1e-12f);
        float wa = 1.f - v;
        float wb = v;
        weights->x = wa;
        weights->y = wb;
        weights->z = 0.f;
        return add(mul(a, wa), mul(b, wb));
    }
    float3 cp = sub(p, c);
    float d5 = dot(ab, cp);
    float d6 = dot(ac, cp);
    if (d6 >= 0.f && d5 <= d6) {
        weights->x = 0.f;
        weights->y = 0.f;
        weights->z = 1.f;
        return c;
    }
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.f && d2 >= 0.f && d6 <= 0.f) {
        float w = d2 / fmaxf(d2 - d6, 1e-12f);
        float wa = 1.f - w;
        float wc = w;
        weights->x = wa;
        weights->y = 0.f;
        weights->z = wc;
        return add(mul(a, wa), mul(c, wc));
    }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.f && (d4 - d3) >= 0.f && (d5 - d6) >= 0.f) {
        float w = (d4 - d3) / fmaxf((d4 - d3) + (d5 - d6), 1e-12f);
        float wb = 1.f - w;
        float wc = w;
        weights->x = 0.f;
        weights->y = wb;
        weights->z = wc;
        return add(mul(b, wb), mul(c, wc));
    }
    float denom = 1.f / fmaxf(va + vb + vc, 1e-12f);
    float wb = vb * denom;
    float wc = vc * denom;
    float wa = 1.f - wb - wc;
    float3 q = add(add(mul(a, wa), mul(b, wb)), mul(c, wc));
    weights->x = wa;
    weights->y = wb;
    weights->z = wc;
    return q;
}

// Reuse actual.x for the plane limit until DAT writes the final step.
// Never clear the sticky overflow flag between iterations.
extern "C" __global__ void nedo_mesh_reset(float *ctrl, unsigned *work, int n) {
    unsigned v = blockIdx.x * blockDim.x + threadIdx.x;
    if ((int)v < n) {
        work[v] = 0u;
        ctrl[16 + 3 * n + 3 * (int)v] = 1.0f;
    }
}
extern "C" __global__ void nedo_mesh_pairs(float *ctrl, const float *data, const unsigned *idx,
                                           unsigned *work, int n, int nt) {
    float *h = ctrl + 16 + 17 * n;
    float rc = h[2];
    float rq = ctrl[3];
    if (rq < rc) rq = rc;
    float kc = h[4 + 12 * (int)h[0]];
    const float3 *x = (const float3 *)(data + 6);
    unsigned v = blockIdx.y;
    unsigned t = blockIdx.x * 128u + threadIdx.x;
    bool plane = false;
    if (t < (unsigned)nt) {
        if (kc > 0.0f && rq > 0.0f) {
            unsigned t0 = idx[t * 3u + 0u];
            unsigned t1 = idx[t * 3u + 1u];
            unsigned t2 = idx[t * 3u + 2u];
            if (v != t0 && v != t1 && v != t2) {
                float3 p = x[v];
                float3 a = x[t0];
                float3 b = x[t1];
                float3 c = x[t2];
                float minx = fminf(fminf(a.x, b.x), c.x) - rq;
                float miny = fminf(fminf(a.y, b.y), c.y) - rq;
                float minz = fminf(fminf(a.z, b.z), c.z) - rq;
                float maxx = fmaxf(fmaxf(a.x, b.x), c.x) + rq;
                float maxy = fmaxf(fmaxf(a.y, b.y), c.y) + rq;
                float maxz = fmaxf(fmaxf(a.z, b.z), c.z) + rq;
                if (p.x >= minx && p.x <= maxx && p.y >= miny && p.y <= maxy && p.z >= minz &&
                    p.z <= maxz) {
                    float3 weights;
                    float3 q = nedoClosest(p, a, b, c, &weights);
                    float dist = nedoContactLen(sub(p, q));
                    if (dist > 1e-8f && dist < rq) plane = true;
                    if (dist < rc) {
                        unsigned keyBase = ((v * (unsigned)nt + t) * 4u);
                        unsigned ids[4] = {v, t0, t1, t2};
#pragma unroll
                        for (unsigned slot = 0; slot < 4; ++slot) {
                            unsigned dst = ids[slot];
                            unsigned k = atomicAdd(&work[dst], 1u);
                            if (k < nedoMeshCap)
                                work[n + dst * nedoMeshCap + k] = keyBase + slot;
                            else
                                atomicExch(reinterpret_cast<unsigned *>(h + 3), __float_as_uint(2.f));
                        }
                    }
                }
            }
        }
    }
    unsigned mask = __ballot_sync(0xffffffffu, plane);
    if ((threadIdx.x & 31u) == 0u) {
        work[(unsigned)n + (unsigned)n * nedoMeshCap + v * (4u * gridDim.x) + (t >> 5u)] = mask;
    }
}

extern "C" __global__ void nedo_mesh_gather(const float *ctrl, float *data, const unsigned *idx,
                                            unsigned *work, int n, int nt) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    if (ctrl[16 + 6 * n + i] <= 0.0f) return;
    const float3 *x = (const float3 *)(data + 6);
    float3 *gradient = (float3 *)(data + 6 + 3 * n);
    const float3 *prev = (const float3 *)(ctrl + 16 + 11 * n);
    const float *h = ctrl + 16 + 17 * n;
    // Apply analytical forces before normal and tangential mesh forces.
    float3 g = gradient[i];
    if (h[0] > 0.0f) {
        float gx = g.x;
        float gy = g.y;
        float gz = g.z;
        nedoContactGrad(h, x[i], prev[i], &gx, &gy, &gz);
        g = make_float3(gx, gy, gz);
    }
    if (work[i] > 0u) {
        unsigned count = work[i];
        unsigned m = count < nedoMeshCap ? count : nedoMeshCap;
        unsigned *keys = work + n + (unsigned)i * nedoMeshCap;
        for (unsigned s = 1u; s < m; ++s) {
            unsigned key = keys[s];
            unsigned j = s;
            while (j > 0u && keys[j - 1u] > key) {
                keys[j] = keys[j - 1u];
                --j;
            }
            keys[j] = key;
        }
        float rc = h[2];
        float kc = h[4 + 12 * (int)h[0]];
        float muF = h[5 + 12 * (int)h[0]];
        float eps = h[1];
        if (eps < 1e-8f) eps = 1e-8f;
        for (unsigned s = 0u; s < m; ++s) {
            unsigned key = keys[s];
            unsigned slot = key & 3u;
            unsigned tmp = key >> 2;
            unsigned t = tmp % (unsigned)nt;
            unsigned v = tmp / (unsigned)nt;
            unsigned t0 = idx[3u * t];
            unsigned t1 = idx[3u * t + 1u];
            unsigned t2 = idx[3u * t + 2u];
            float3 xv = x[v];
            float3 a = x[t0];
            float3 b = x[t1];
            float3 d = x[t2];
            float3 wts;
            float3 q = nedoClosest(xv, a, b, d, &wts);
            float wa = wts.x;
            float wb = wts.y;
            float wc = wts.z;
            float3 rVec = sub(xv, q);
            float dist = nedoContactLen(rVec);
            if (!(dist < rc)) continue;
            float3 nrm;
            if (dist > 1e-8f) {
                nrm = mul(rVec, 1.0f / dist);
            } else {
                float3 fn = cross(sub(b, a), sub(d, a));
                float len = nedoContactLen(fn);
                nrm = len > 1e-12f ? mul(fn, 1.0f / len) : make_float3(0, 0, 0);
                if (nedoContactLen(nrm) == 0.f) nrm = make_float3(0, 1, 0);
            }
            float gap = rc - dist;
            float normalMag = 3.0f * kc * gap * gap;
            float weights[4];
            weights[0] = 1.0f;
            weights[1] = -wa;
            weights[2] = -wb;
            weights[3] = -wc;
            g = add(g, mul(nrm, -normalMag * weights[slot]));
            if (muF > 0.0f) {
                float3 dx0 = sub(xv, prev[v]);
                float3 dx1 = sub(a, prev[t0]);
                float3 dx2 = sub(b, prev[t1]);
                float3 dx3 = sub(d, prev[t2]);
                float3 dxRel = add(add(mul(dx0, weights[0]), mul(dx1, weights[1])),
                                   add(mul(dx2, weights[2]), mul(dx3, weights[3])));
                float3 uTan = sub(dxRel, mul(nrm, dot(dxRel, nrm)));
                float slip = nedoContactLen(uTan);
                float fScale;
                if (slip < eps)
                    fScale = (2.0f - slip / eps) / eps;
                else
                    fScale = 1.0f / slip;
                g = add(g, mul(uTan, muF * normalMag * fScale * weights[slot]));
            }
        }
    }
    gradient[i] = g;
}

// Fractions are nonnegative, so unsigned integer minimum is exact.
static __device__ __forceinline__ void nedoMeshApplyPlane(float *ctrl, int n, int i, float3 pn,
                                                          float poff, float3 xi, float3 dxCand,
                                                          float gamma) {
    if (dot(pn, pn) <= 1e-12f) {
        return;
    }
    float vn = dot(pn, dxCand);
    if (vn < -1e-10f) {
        float frac = 1.0f;
        float d0 = dot(pn, xi) - poff;
        if (d0 <= 0.0f) {
            frac = 0.0f;
        } else {
            float aPlane = (gamma * d0) / (-vn);
            if (aPlane <= 0.0f) {
                aPlane = 0.0f;
            }
            frac = aPlane;
        }
        if (frac < 1.0f) {
            atomicMin(reinterpret_cast<unsigned *>(ctrl + 16 + 3 * n + 3 * i), __float_as_uint(frac));
        }
    }
}
extern "C" __global__ void nedo_mesh_planes(float *ctrl, const float *data, const float *out,
                                            const unsigned *idx, const unsigned *work, int n, int nt) {
    unsigned v = blockIdx.y;
    unsigned t = blockIdx.x * 128u + threadIdx.x;
    unsigned mask = work[(unsigned)n * (1u + nedoMeshCap) + v * (4u * gridDim.x) + (t >> 5u)];
    if ((int)t >= nt) {
        return;
    }
    if (((mask >> (t & 31u)) & 1u) == 0u) {
        return;
    }
    unsigned t0 = idx[3u * t];
    unsigned t1 = idx[3u * t + 1u];
    unsigned t2 = idx[3u * t + 2u];
    const float3 *x = (const float3 *)(data + 6);
    float3 xv = x[v];
    float3 a = x[t0];
    float3 b = x[t1];
    float3 c = x[t2];
    float3 weights;
    float3 q = nedoClosest(xv, a, b, c, &weights);
    float3 diff = sub(xv, q);
    float dist = nedoContactLen(diff);
    if (dist <= 1e-8f) {
        return;
    }
    float3 nrm = mul(diff, 1.0f / dist);
    float3 mid = mul(add(xv, q), 0.5f);
    float offA = dot(nrm, mid);
    float3 negN = neg(nrm);
    float offB = -offA;
    float gamma = ctrl[2];
    const float3 *pred = (const float3 *)out;
    nedoMeshApplyPlane(ctrl, n, (int)v, nrm, offA, xv, pred[v], gamma);
    nedoMeshApplyPlane(ctrl, n, (int)t0, negN, offB, a, pred[t0], gamma);
    nedoMeshApplyPlane(ctrl, n, (int)t1, negN, offB, b, pred[t1], gamma);
    nedoMeshApplyPlane(ctrl, n, (int)t2, negN, offB, c, pred[t2], gamma);
}
