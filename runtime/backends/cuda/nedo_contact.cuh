// Analytical primitive contacts in the same order as runtime/nedo/sim.go.
// The header following the iteration state stores the count, smoothed
// friction velocity, default contact radius and one reserved word.
// Each ColliderRecord contains three consecutive four-float vectors.
#pragma once

static __device__ __forceinline__ float nedoContactLen(float3 a) {
    return __fsqrt_rn(dot(a, a));
}
static __device__ __forceinline__ float nedoContactSign(float v) { // Go signF32
    return v < 0.0f ? -1.0f : 1.0f;
}
static __device__ __forceinline__ float nedoContactMax0(float v) { // Go maxF32(v, 0)
    return v > 0.0f ? v : 0.0f;
}
static __device__ __forceinline__ int nedoContactCount(const float *hdr) {
    return (int)hdr[0];
}

// Signed distance + outward unit normal. col points at 12 floats A,B,C.
static __device__ __forceinline__ float nedoContactSDF(const float *col, float3 x, float3 *normal) {
    float dist = 1e6f;
    float3 nrm = make_float3(0.0f, 1.0f, 0.0f);
    int kind = (int)(col[3] + 0.5f); // Go: ColliderKind(A[3] + 0.5)

    if (kind == 0) { // Plane: A=normal, B.x=offset
        float3 nRaw = make_float3(col[0], col[1], col[2]);
        float nLen = nedoContactLen(nRaw);
        if (nLen > 1e-8f) {
            float s = 1.0f / nLen;
            nrm = make_float3(nRaw.x * s, nRaw.y * s, nRaw.z * s);
            dist = dot(nrm, x) - col[4];
        }
    } else if (kind == 1) { // Sphere: A=center, B.w=radius
        float3 diff = make_float3(x.x - col[0], x.y - col[1], x.z - col[2]);
        float dLen = nedoContactLen(diff);
        if (dLen > 1e-8f) {
            float s = 1.0f / dLen;
            nrm = make_float3(diff.x * s, diff.y * s, diff.z * s);
            dist = dLen - col[7];
        } else {
            nrm = make_float3(0.0f, 1.0f, 0.0f);
            dist = -col[7];
        }
    } else if (kind == 2) { // Capsule: A=p0, B.xyz=p1, B.w=radius
        float3 p0 = make_float3(col[0], col[1], col[2]);
        float3 ab = make_float3(col[4] - p0.x, col[5] - p0.y, col[6] - p0.z);
        float ab2 = dot(ab, ab);
        float tSeg = 0.0f;
        if (ab2 > 1e-12f) {
            float3 ap = sub(x, p0);
            tSeg = clip(dot(ap, ab) / ab2, 0.0f, 1.0f);
        }
        float3 closest = make_float3(p0.x + ab.x * tSeg, p0.y + ab.y * tSeg, p0.z + ab.z * tSeg);
        float3 diff = make_float3(x.x - closest.x, x.y - closest.y, x.z - closest.z);
        float dLen = nedoContactLen(diff);
        if (dLen > 1e-8f) {
            float s = 1.0f / dLen;
            nrm = make_float3(diff.x * s, diff.y * s, diff.z * s);
            dist = dLen - col[7];
        } else {
            nrm = make_float3(0.0f, 1.0f, 0.0f);
            dist = -col[7];
        }
    } else if (kind == 3) { // Box: A=center, B.xyz=halfExtents, B.w=bevel
        float3 rel = make_float3(x.x - col[0], x.y - col[1], x.z - col[2]);
        float qx = fabsf(rel.x) - col[4];
        float qy = fabsf(rel.y) - col[5];
        float qz = fabsf(rel.z) - col[6];
        float ox = nedoContactMax0(qx);
        float oy = nedoContactMax0(qy);
        float oz = nedoContactMax0(qz);
        float outLen = __fsqrt_rn(ox * ox + oy * oy + oz * oz);
        float sx = nedoContactSign(rel.x);
        float sy = nedoContactSign(rel.y);
        float sz = nedoContactSign(rel.z);
        if (outLen > 1e-8f) {
            dist = outLen - col[7];
            nrm = make_float3(sx * ox / outLen, sy * oy / outLen, sz * oz / outLen);
        } else {
            float bestQ = qx;
            float bx = sx, by = 0.0f, bz = 0.0f;
            if (qy > bestQ) {
                bestQ = qy;
                bx = 0.0f;
                by = sy;
                bz = 0.0f;
            }
            if (qz > bestQ) {
                bestQ = qz;
                bx = 0.0f;
                by = 0.0f;
                bz = sz;
            }
            dist = bestQ - col[7];
            nrm = make_float3(bx, by, bz);
        }
    }
    // Unknown kind: keep dist=1e6, nrm=(0,1,0), as in Go.
    *normal = nrm;
    return dist;
}

// Adds normal+friction contact gradient for one vertex, records in order.
// hdr points at the contact header described above (ctrl+16+17*n).
static __device__ __forceinline__ void nedoContactGrad(const float *hdr, float3 x, float3 prev,
                                                       float *gx, float *gy, float *gz) {
    float eps = hdr[1];
    if (eps < 1e-8f) eps = 1e-8f;
    float3 dxStep = sub(x, prev);

    int count = nedoContactCount(hdr);
    for (int i = 0; i < count; i++) {
        const float *col = hdr + 4 + 12 * i;
        float kc = col[8];
        if (kc <= 0.0f || col[11] < -0.5f) continue;
        float muF = col[9];
        float rc = col[10];
        if (rc <= 0.0f) rc = hdr[2];

        float3 nrm;
        float dist = nedoContactSDF(col, x, &nrm);
        if (dist < rc) {
            float gap = rc - dist;
            float normalMag = 3.0f * kc * gap * gap;
            float s = -normalMag;
            *gx += nrm.x * s;
            *gy += nrm.y * s;
            *gz += nrm.z * s;

            if (muF > 0.0f) {
                float dn = dot(dxStep, nrm);
                float3 uTan = make_float3(dxStep.x - nrm.x * dn, dxStep.y - nrm.y * dn,
                                          dxStep.z - nrm.z * dn);
                float slip = nedoContactLen(uTan);
                float fScale = (slip < eps) ? (2.0f - slip / eps) / eps : 1.0f / slip;
                float fs = muF * normalMag * fScale;
                *gx += uTan.x * fs;
                *gy += uTan.y * fs;
                *gz += uTan.z * fs;
            }
        }
    }
}

// Min over records of Go's TruncationFraction(position=x, displacement=dx,
// relaxation=gamma); 1 if no record truncates. Disabled records skipped.
static __device__ __forceinline__ float nedoContactAlpha(const float *hdr, float3 x, float3 dx,
                                                         float gamma) {
    float alpha = 1.0f;
    int count = nedoContactCount(hdr);
    for (int i = 0; i < count; i++) {
        const float *col = hdr + 4 + 12 * i;
        if (col[8] <= 0.0f || col[11] < -0.5f) continue;
        float3 nrm;
        float dist = nedoContactSDF(col, x, &nrm);
        float inward = -dot(nrm, dx);
        if (!(inward > 1e-10f)) continue;
        float cand = gamma * nedoContactMax0(dist) / inward;
        if (cand < alpha) alpha = cand;
    }
    return alpha;
}
