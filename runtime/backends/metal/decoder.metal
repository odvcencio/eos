#include <metal_stdlib>
using namespace metal;

struct Params {
    uint op, src, dst, width;
    uint weights, scales, bias, groupSize;
    uint format, a, b, c, d, e, f, g;
};

float row_reduce(threadgroup float *partial, uint lane, float value, bool maximum) {
    partial[lane] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 32; stride > 0; stride >>= 1) {
        if (lane < stride)
            partial[lane] = maximum ? max(partial[lane], partial[lane+stride]) : partial[lane] + partial[lane+stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float result = partial[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}

float matrix_value(device const uint *w, constant Params &p, uint row, uint col) {
    if (p.format == 0) return as_type<float>(w[p.weights + row*p.width + col]);
    uint stride = p.format == 1 ? p.width : (p.width+1)/2;
    uint byteIndex = row*stride + (p.format == 1 ? col : col/2);
    uint packed = (w[p.weights + byteIndex/4] >> ((byteIndex%4)*8)) & 255;
    int v = p.format == 1 ? int(packed) - (packed >= 128 ? 256 : 0)
                         : int((packed >> ((col%2)*4)) & 15) - 8;
    uint scale = p.scales + row*((p.width-1)/p.groupSize+1) + col/p.groupSize;
    return float(v)*as_type<float>(w[scale]);
}

float q4_aligned_dot(device const uint *w, device const float *s, constant Params &p, uint row, uint lane) {
    uint words = p.width/8;
    uint scales = p.scales + row*((p.width-1)/p.groupSize+1);
    float dot = 0.0f;
    for (uint block = lane; block < words; block += 64) {
        uint bits = w[p.weights+row*words+block];
        uint col = block*8;
        float sum = 0.0f;
        for (uint i = 0; i < 8; ++i) {
            sum += float(int(bits & 15)-8)*s[p.src+col+i];
            bits >>= 4;
        }
        dot += sum*as_type<float>(w[scales+col/p.groupSize]);
    }
    return dot;
}

kernel void eos_decoder(device const uint *w [[buffer(0)]], device float *s [[buffer(1)]],
                        device float *kv [[buffer(2)]], constant Params &p [[buffer(3)]],
                        uint lane [[thread_index_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]]) {
    threadgroup float partial[64];
    uint element = group.x*64 + lane;
    if (p.op == 0) {
        if (element < p.width) s[p.dst+element] = matrix_value(w, p, p.a, element);
    } else if (p.op == 1) {
        uint row = group.x + group.y*p.b;
        if (row >= p.a) return;
        float dot = 0.0f;
        if (p.format == 2 && (p.width%8) == 0 && (p.groupSize%8) == 0) {
            dot = q4_aligned_dot(w, s, p, row, lane);
        } else {
            for (uint col = lane; col < p.width; col += 64) dot += matrix_value(w, p, row, col)*s[p.src+col];
        }
        float total = row_reduce(partial, lane, dot, false);
        if (lane == 0) s[p.dst+row] = total + (p.bias == 0 ? 0.0f : as_type<float>(w[p.bias+row]));
    } else if (p.op == 2) {
        uint src = p.src + group.x*p.width, dst = p.dst + group.x*p.width;
        float inv = 1.0f;
        if (p.weights != 0) {
            float squares = 0.0f;
            for (uint i = lane; i < p.width; i += 64) squares += s[src+i]*s[src+i];
            inv = rsqrt(row_reduce(partial, lane, squares, false)/float(p.width) + as_type<float>(p.c));
        }
        if (p.b == 0) {
            for (uint i = lane; i < p.width; i += 64) s[dst+i] = s[src+i]*inv*as_type<float>(w[p.weights+i]);
        } else {
            uint halfWidth = p.width/2;
            for (uint i = lane; i < halfWidth; i += 64) {
                float u = s[src+i], v = s[src+i+halfWidth];
                if (p.weights != 0) {
                    u *= inv*as_type<float>(w[p.weights+i]);
                    v *= inv*as_type<float>(w[p.weights+i+halfWidth]);
                }
                float phase = float(p.a)*as_type<float>(w[p.b+i]);
                float cs = cos(phase), sn = sin(phase);
                s[dst+i] = u*cs - v*sn;
                s[dst+i+halfWidth] = v*cs + u*sn;
            }
        }
    } else if (p.op == 3) {
        if (element < p.width) {
            kv[p.a*p.width+element] = s[p.src+element];
            kv[(p.b+p.a)*p.width+element] = s[p.dst+element];
        }
    } else if (p.op == 4) {
        uint q = p.src + group.y*p.width;
        uint k = (p.e+group.x)*p.b + (group.y/p.a)*p.width;
        float dot = 0.0f;
        for (uint i = lane; i < p.width; i += 64) dot += s[q+i]*kv[k+i];
        float score = row_reduce(partial, lane, dot, false)*rsqrt(float(p.width));
        if (lane == 0) s[p.dst+group.y*p.d+group.x] = score;
    } else if (p.op == 5) {
        uint scores = p.src + group.x*p.d;
        float v = -INFINITY;
        for (uint i = lane; i < p.c; i += 64) v = max(v, s[scores+i]);
        float maxScore = row_reduce(partial, lane, v, true);
        float sum = 0.0f;
        for (uint i = lane; i < p.c; i += 64) sum += exp(s[scores+i]-maxScore);
        float inv = 1.0f/row_reduce(partial, lane, sum, false);
        for (uint i = lane; i < p.c; i += 64) s[scores+i] = exp(s[scores+i]-maxScore)*inv;
        threadgroup_barrier(mem_flags::mem_device);
        uint value = (p.f+p.e)*p.b + (group.x/p.a)*p.width;
        for (uint i = lane; i < p.width; i += 64) {
            float total = 0.0f;
            for (uint j = 0; j < p.c; ++j) total += s[scores+j]*kv[value+j*p.b+i];
            s[p.dst+group.x*p.width+i] = total;
        }
    } else if (element < p.width) {
        uint dst = p.dst + element;
        if (p.op == 6) s[dst] += s[p.src+element];
        if (p.op == 7) s[dst] = (s[dst]/(1.0f+exp(-s[dst])))*s[p.src+element];
        if (p.op == 8) {
            float cap = as_type<float>(p.a);
            s[dst] = cap*tanh(s[dst]/cap);
        }
    }
}
