package compiler

import (
	"fmt"
	"strings"

	"m31labs.dev/eos/ir/lir"
)

var vulkanNativeEmitter = nativeKernelEmitter{
	rowKernel:     emitVulkanRowKernel,
	ropeKernel:    emitVulkanRoPEKernel,
	scoreKernel:   emitVulkanScoreKernel,
	geluKernel:    emitVulkanGELUKernel,
	binaryKernel:  emitVulkanElementwiseBinaryKernel,
	dequantKernel: emitVulkanDequantKernel,
	binaryExpr:    vulkanBinaryExpr,
	normalizeBody: vulkanNormalizeBody,
	layerNormBody: vulkanLayerNormBody,
	softmaxBody:   vulkanSoftmaxBody,
	ropeBody:      vulkanRoPEBody,
	scoreBodies: map[string]string{
		"dot":         vulkanDotBody,
		"cosine":      vulkanCosineBody,
		"l2_distance": vulkanL2DistanceBody,
	},
}

const vulkanWorkgroupSize = 64

func emitVulkanRowKernel(kernel lir.Kernel, body string) string {
	var b strings.Builder
	fmt.Fprintf(&b, `#version 450
// entry: %s_vulkan
layout(local_size_x = %d, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer In0 {
    float in0[];
};
layout(std430, binding = 1) buffer Out0 {
    float out0[];
};
layout(push_constant) uniform Params {
    int rows;
    int cols;
} params;

shared float sdata[%d];

void %s_vulkan() {
%s}

void main() {
    %s_vulkan();
}
`, kernel.Name, vulkanWorkgroupSize, vulkanWorkgroupSize, kernel.Name, body, kernel.Name)
	return b.String()
}

func emitVulkanRoPEKernel(kernel lir.Kernel, body string) string {
	var b strings.Builder
	fmt.Fprintf(&b, `#version 450
// entry: %s_vulkan
layout(local_size_x = %d, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer In0 {
    float in0[];
};
layout(std430, binding = 1) buffer Out0 {
    float out0[];
};
layout(push_constant) uniform Params {
    int rows;
    int cols;
    int seq_len;
} params;

void %s_vulkan() {
%s}

void main() {
    %s_vulkan();
}
`, kernel.Name, vulkanWorkgroupSize, kernel.Name, body, kernel.Name)
	return b.String()
}

func emitVulkanScoreKernel(kernel lir.Kernel, body string) string {
	var b strings.Builder
	extraShared := ""
	if strings.Contains(body, "sdata_q") {
		extraShared = fmt.Sprintf("shared float sdata_q[%d];\nshared float sdata_d[%d];\n", vulkanWorkgroupSize, vulkanWorkgroupSize)
	}
	fmt.Fprintf(&b, `#version 450
// entry: %s_vulkan
layout(local_size_x = %d, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer Query {
    float query[];
};
layout(std430, binding = 1) readonly buffer Docs {
    float docs[];
};
layout(std430, binding = 2) buffer Out0 {
    float out0[];
};
layout(push_constant) uniform Params {
    int rows;
    int cols;
} params;

shared float sdata[%d];
%s
void %s_vulkan() {
%s}

void main() {
    %s_vulkan();
}
`, kernel.Name, vulkanWorkgroupSize, vulkanWorkgroupSize, extraShared, kernel.Name, body, kernel.Name)
	return b.String()
}

func emitVulkanGELUKernel(kernel lir.Kernel) string {
	var b strings.Builder
	fmt.Fprintf(&b, `#version 450
// entry: %s_vulkan
layout(local_size_x = %d, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer In0 {
    float in0[];
};
layout(std430, binding = 1) buffer Out0 {
    float out0[];
};
layout(push_constant) uniform Params {
    int elements;
} params;

void %s_vulkan() {
    int idx = int(gl_GlobalInvocationID.x);
    if (idx >= params.elements) return;
    float x = in0[idx];
    float cubic = x * x * x;
    float inner = 0.7978845608 * (x + 0.044715 * cubic);
    out0[idx] = 0.5 * x * (1.0 + tanh(inner));
}

void main() {
    %s_vulkan();
}
`, kernel.Name, vulkanWorkgroupSize, kernel.Name, kernel.Name)
	return b.String()
}

func emitVulkanElementwiseBinaryKernel(kernel lir.Kernel, expr string) string {
	var b strings.Builder
	fmt.Fprintf(&b, `#version 450
// entry: %s_vulkan
layout(local_size_x = %d, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer Lhs {
    float lhs[];
};
layout(std430, binding = 1) readonly buffer Rhs {
    float rhs[];
};
layout(std430, binding = 2) buffer Out0 {
    float out0[];
};
layout(push_constant) uniform Params {
    int elements;
} params;

void %s_vulkan() {
    int idx = int(gl_GlobalInvocationID.x);
    if (idx >= params.elements) return;
    out0[idx] = %s;
}

void main() {
    %s_vulkan();
}
`, kernel.Name, vulkanWorkgroupSize, kernel.Name, expr, kernel.Name)
	return b.String()
}

func emitVulkanDequantKernel(kernel lir.Kernel) string {
	var b strings.Builder
	fmt.Fprintf(&b, `#version 450
// entry: %s_vulkan
layout(local_size_x = %d, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer In0 {
    float in0[];
};
layout(std430, binding = 1) buffer Out0 {
    float out0[];
};
layout(push_constant) uniform Params {
    int elements;
} params;

void %s_vulkan() {
    int idx = int(gl_GlobalInvocationID.x);
    if (idx >= params.elements) return;
    out0[idx] = in0[idx];
}

void main() {
    %s_vulkan();
}
`, kernel.Name, vulkanWorkgroupSize, kernel.Name, kernel.Name)
	return b.String()
}

func vulkanBinaryExpr(op string) string {
	switch op {
	case "binary_sub":
		return "lhs[idx] - rhs[idx]"
	case "binary_mul":
		return "lhs[idx] * rhs[idx]"
	case "binary_div":
		return "lhs[idx] / rhs[idx]"
	default:
		return "lhs[idx] + rhs[idx]"
	}
}

const vulkanNormalizeBody = `    int row = int(gl_WorkGroupID.x);
    int tid = int(gl_LocalInvocationID.x);
    if (row >= params.rows || params.cols <= 0) return;
    int base = row * params.cols;
    float sum = 0.0;
    for (int c = tid; c < params.cols; c += 64) {
        float v = in0[base + c];
        sum += v * v;
    }
    sdata[tid] = sum;
    barrier();
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        barrier();
    }
    float norm = sqrt(sdata[0]);
    if (norm == 0.0) norm = 1.0;
    float inv_norm = 1.0 / norm;
    for (int c = tid; c < params.cols; c += 64) {
        out0[base + c] = in0[base + c] * inv_norm;
    }
`

const vulkanLayerNormBody = `    int row = int(gl_WorkGroupID.x);
    int tid = int(gl_LocalInvocationID.x);
    if (row >= params.rows || params.cols <= 0) return;
    int base = row * params.cols;
    float local_sum = 0.0;
    for (int c = tid; c < params.cols; c += 64) {
        local_sum += in0[base + c];
    }
    sdata[tid] = local_sum;
    barrier();
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        barrier();
    }
    float mean = sdata[0] / float(params.cols);
    barrier();
    float local_var = 0.0;
    for (int c = tid; c < params.cols; c += 64) {
        float centered = in0[base + c] - mean;
        local_var += centered * centered;
    }
    sdata[tid] = local_var;
    barrier();
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        barrier();
    }
    float variance = sdata[0] / float(params.cols);
    float inv_std = inversesqrt(variance + 1.0e-5);
    for (int c = tid; c < params.cols; c += 64) {
        out0[base + c] = (in0[base + c] - mean) * inv_std;
    }
`

const vulkanSoftmaxBody = `    int row = int(gl_WorkGroupID.x);
    int tid = int(gl_LocalInvocationID.x);
    if (row >= params.rows || params.cols <= 0) return;
    int base = row * params.cols;
    float local_max = uintBitsToFloat(0xff800000u);
    for (int c = tid; c < params.cols; c += 64) {
        float v = in0[base + c];
        if (v > local_max) local_max = v;
    }
    sdata[tid] = local_max;
    barrier();
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float other = sdata[tid + stride];
            if (other > sdata[tid]) sdata[tid] = other;
        }
        barrier();
    }
    float max_v = sdata[0];
    barrier();
    float local_sum = 0.0;
    for (int c = tid; c < params.cols; c += 64) {
        float v = exp(in0[base + c] - max_v);
        out0[base + c] = v;
        local_sum += v;
    }
    sdata[tid] = local_sum;
    barrier();
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        barrier();
    }
    float sum = sdata[0];
    if (sum == 0.0) sum = 1.0;
    float inv_sum = 1.0 / sum;
    for (int c = tid; c < params.cols; c += 64) {
        out0[base + c] *= inv_sum;
    }
`

const vulkanRoPEBody = `    int row = int(gl_GlobalInvocationID.x);
    if (row >= params.rows) return;
    int pos = (params.seq_len > 0) ? (row % params.seq_len) : row;
    int base = row * params.cols;
    for (int c = 0; c + 1 < params.cols; c += 2) {
        float theta = float(pos) / pow(10000.0, float(c) / float(params.cols));
        float cos_theta = cos(theta);
        float sin_theta = sin(theta);
        float x0 = in0[base + c];
        float x1 = in0[base + c + 1];
        out0[base + c] = x0 * cos_theta - x1 * sin_theta;
        out0[base + c + 1] = x0 * sin_theta + x1 * cos_theta;
    }
    if ((params.cols & 1) != 0) {
        out0[base + params.cols - 1] = in0[base + params.cols - 1];
    }
`

const vulkanDotBody = `    int row = int(gl_WorkGroupID.x);
    int tid = int(gl_LocalInvocationID.x);
    if (row >= params.rows) return;
    int base = row * params.cols;
    float dot = 0.0;
    for (int c = tid; c < params.cols; c += 64) {
        dot += query[c] * docs[base + c];
    }
    sdata[tid] = dot;
    barrier();
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        barrier();
    }
    if (tid == 0) {
        out0[row] = sdata[0];
    }
`

const vulkanCosineBody = `    int row = int(gl_WorkGroupID.x);
    int tid = int(gl_LocalInvocationID.x);
    if (row >= params.rows) return;
    int base = row * params.cols;
    float dot = 0.0;
    float q_norm = 0.0;
    float d_norm = 0.0;
    for (int c = tid; c < params.cols; c += 64) {
        float q = query[c];
        float d = docs[base + c];
        dot += q * d;
        q_norm += q * q;
        d_norm += d * d;
    }
    sdata[tid] = dot;
    sdata_q[tid] = q_norm;
    sdata_d[tid] = d_norm;
    barrier();
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
            sdata_q[tid] += sdata_q[tid + stride];
            sdata_d[tid] += sdata_d[tid + stride];
        }
        barrier();
    }
    if (tid == 0) {
        float denom = sqrt(sdata_q[0]) * sqrt(sdata_d[0]);
        out0[row] = denom == 0.0 ? 0.0 : sdata[0] / denom;
    }
`

const vulkanL2DistanceBody = `    int row = int(gl_WorkGroupID.x);
    int tid = int(gl_LocalInvocationID.x);
    if (row >= params.rows) return;
    int base = row * params.cols;
    float dist = 0.0;
    for (int c = tid; c < params.cols; c += 64) {
        float diff = query[c] - docs[base + c];
        dist += diff * diff;
    }
    sdata[tid] = dist;
    barrier();
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        barrier();
    }
    if (tid == 0) {
        out0[row] = sqrt(sdata[0]);
    }
`
