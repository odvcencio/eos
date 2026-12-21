package compiler

import (
	"fmt"
	"strings"

	"m31labs.dev/eos/ir/lir"
)

var webgpuNativeEmitter = nativeKernelEmitter{
	rowKernel:     emitWebGPURowKernel,
	ropeKernel:    emitWebGPURoPEKernel,
	scoreKernel:   emitWebGPUScoreKernel,
	geluKernel:    emitWebGPUGELUKernel,
	binaryKernel:  emitWebGPUElementwiseBinaryKernel,
	dequantKernel: emitWebGPUDequantKernel,
	binaryExpr:    webgpuBinaryExpr,
	normalizeBody: webgpuNormalizeBody,
	layerNormBody: webgpuLayerNormBody,
	softmaxBody:   webgpuSoftmaxBody,
	ropeBody:      webgpuRoPEBody,
	scoreBodies: map[string]string{
		"dot":         webgpuDotBody,
		"cosine":      webgpuCosineBody,
		"l2_distance": webgpuL2DistanceBody,
	},
}

// webgpuNativeWorkgroupSize returns a power-of-two 1D workgroup size (64 or 128)
// derived from kernel schedule hints for native WGSL reduction/elementwise kernels.
func webgpuNativeWorkgroupSize(h lir.ScheduleHints) int {
	dims := h.Subgroup2D
	if len(dims) == 0 {
		dims = h.Tile2D
	}
	if len(dims) == 0 {
		dims = h.Tile
	}
	total := 0
	if len(dims) > 0 {
		total = 1
		for _, d := range dims {
			if d > 0 {
				total *= d
			}
		}
	}
	if total >= 128 {
		return 128
	}
	return 64
}

func emitWebGPURowKernel(kernel lir.Kernel, body string) string {
	wg := webgpuNativeWorkgroupSize(kernel.Hints)
	half := wg / 2
	var b strings.Builder
	fmt.Fprintf(&b, `struct Params {
    rows: u32,
    cols: u32,
};

@group(0) @binding(0) var<storage, read> in0: array<f32>;
@group(0) @binding(1) var<storage, read_write> out0: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

var<workgroup> sdata: array<f32, %d>;

@compute @workgroup_size(%d)
fn %s_webgpu(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
%s}
`, wg, wg, kernel.Name, strings.ReplaceAll(strings.ReplaceAll(body, "__WG__", fmt.Sprintf("%du", wg)), "__HALF__", fmt.Sprintf("%du", half)))
	return b.String()
}

func emitWebGPURoPEKernel(kernel lir.Kernel, body string) string {
	wg := webgpuNativeWorkgroupSize(kernel.Hints)
	var b strings.Builder
	fmt.Fprintf(&b, `struct Params {
    rows: u32,
    cols: u32,
    seq_len: u32,
};

@group(0) @binding(0) var<storage, read> in0: array<f32>;
@group(0) @binding(1) var<storage, read_write> out0: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(%d)
fn %s_webgpu(@builtin(global_invocation_id) gid: vec3<u32>) {
%s}
`, wg, kernel.Name, body)
	return b.String()
}

func emitWebGPUScoreKernel(kernel lir.Kernel, body string) string {
	wg := webgpuNativeWorkgroupSize(kernel.Hints)
	half := wg / 2
	extraShared := ""
	if strings.Contains(body, "sdata_q") {
		extraShared = fmt.Sprintf("var<workgroup> sdata_q: array<f32, %d>;\nvar<workgroup> sdata_d: array<f32, %d>;\n", wg, wg)
	}
	var b strings.Builder
	fmt.Fprintf(&b, `struct Params {
    rows: u32,
    cols: u32,
};

@group(0) @binding(0) var<storage, read> query: array<f32>;
@group(0) @binding(1) var<storage, read> docs: array<f32>;
@group(0) @binding(2) var<storage, read_write> out0: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> sdata: array<f32, %d>;
%s
@compute @workgroup_size(%d)
fn %s_webgpu(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
%s}
`, wg, extraShared, wg, kernel.Name, strings.ReplaceAll(strings.ReplaceAll(body, "__WG__", fmt.Sprintf("%du", wg)), "__HALF__", fmt.Sprintf("%du", half)))
	return b.String()
}

func emitWebGPUGELUKernel(kernel lir.Kernel) string {
	wg := webgpuNativeWorkgroupSize(kernel.Hints)
	var b strings.Builder
	fmt.Fprintf(&b, `struct Params {
    elements: u32,
};

@group(0) @binding(0) var<storage, read> in0: array<f32>;
@group(0) @binding(1) var<storage, read_write> out0: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(%d)
fn %s_webgpu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.elements) {
        return;
    }
    let x = in0[idx];
    let cubic = x * x * x;
    let inner = 0.7978845608 * (x + 0.044715 * cubic);
    out0[idx] = 0.5 * x * (1.0 + tanh(inner));
}
`, wg, kernel.Name)
	return b.String()
}

func emitWebGPUElementwiseBinaryKernel(kernel lir.Kernel, expr string) string {
	wg := webgpuNativeWorkgroupSize(kernel.Hints)
	var b strings.Builder
	fmt.Fprintf(&b, `struct Params {
    elements: u32,
};

@group(0) @binding(0) var<storage, read> lhs: array<f32>;
@group(0) @binding(1) var<storage, read> rhs: array<f32>;
@group(0) @binding(2) var<storage, read_write> out0: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(%d)
fn %s_webgpu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.elements) {
        return;
    }
    out0[idx] = %s;
}
`, wg, kernel.Name, expr)
	return b.String()
}

func emitWebGPUDequantKernel(kernel lir.Kernel) string {
	wg := webgpuNativeWorkgroupSize(kernel.Hints)
	var b strings.Builder
	fmt.Fprintf(&b, `struct Params {
    elements: u32,
};

@group(0) @binding(0) var<storage, read> in0: array<f32>;
@group(0) @binding(1) var<storage, read_write> out0: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(%d)
fn %s_webgpu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.elements) {
        return;
    }
    out0[idx] = in0[idx];
}
`, wg, kernel.Name)
	return b.String()
}

func webgpuBinaryExpr(op string) string {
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

const webgpuNormalizeBody = `    let row = wgid.x;
    let tid = lid.x;
    let in_bounds = (row < params.rows) && (params.cols > 0u);
    let base = row * params.cols;
    var sum: f32 = 0.0;
    if (in_bounds) {
        for (var c = tid; c < params.cols; c = c + __WG__) {
            let v = in0[base + c];
            sum = sum + v * v;
        }
    }
    sdata[tid] = sum;
    workgroupBarrier();
    for (var stride = __HALF__; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            sdata[tid] = sdata[tid] + sdata[tid + stride];
        }
        workgroupBarrier();
    }
    let norm = select(sqrt(sdata[0]), 1.0, sdata[0] == 0.0);
    let inv_norm = 1.0 / norm;
    if (in_bounds) {
        for (var c = tid; c < params.cols; c = c + __WG__) {
            out0[base + c] = in0[base + c] * inv_norm;
        }
    }
`

const webgpuLayerNormBody = `    let row = wgid.x;
    let tid = lid.x;
    let in_bounds = (row < params.rows) && (params.cols > 0u);
    let base = row * params.cols;
    var local_sum: f32 = 0.0;
    if (in_bounds) {
        for (var c = tid; c < params.cols; c = c + __WG__) {
            local_sum = local_sum + in0[base + c];
        }
    }
    sdata[tid] = local_sum;
    workgroupBarrier();
    for (var stride = __HALF__; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            sdata[tid] = sdata[tid] + sdata[tid + stride];
        }
        workgroupBarrier();
    }
    let cols_f = f32(max(params.cols, 1u));
    let mean = sdata[0] / cols_f;
    workgroupBarrier();
    var local_var: f32 = 0.0;
    if (in_bounds) {
        for (var c = tid; c < params.cols; c = c + __WG__) {
            let centered = in0[base + c] - mean;
            local_var = local_var + centered * centered;
        }
    }
    sdata[tid] = local_var;
    workgroupBarrier();
    for (var stride = __HALF__; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            sdata[tid] = sdata[tid] + sdata[tid + stride];
        }
        workgroupBarrier();
    }
    let variance = sdata[0] / cols_f;
    let inv_std = inverseSqrt(variance + 1.0e-5);
    if (in_bounds) {
        for (var c = tid; c < params.cols; c = c + __WG__) {
            out0[base + c] = (in0[base + c] - mean) * inv_std;
        }
    }
`

const webgpuSoftmaxBody = `    let row = wgid.x;
    let tid = lid.x;
    let in_bounds = (row < params.rows) && (params.cols > 0u);
    let base = row * params.cols;
    var local_max: f32 = -3.402823466e+38;
    if (in_bounds) {
        for (var c = tid; c < params.cols; c = c + __WG__) {
            let v = in0[base + c];
            if (v > local_max) {
                local_max = v;
            }
        }
    }
    sdata[tid] = local_max;
    workgroupBarrier();
    for (var stride = __HALF__; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            let other = sdata[tid + stride];
            if (other > sdata[tid]) {
                sdata[tid] = other;
            }
        }
        workgroupBarrier();
    }
    let max_v = sdata[0];
    workgroupBarrier();
    var local_sum: f32 = 0.0;
    if (in_bounds) {
        for (var c = tid; c < params.cols; c = c + __WG__) {
            let v = exp(in0[base + c] - max_v);
            out0[base + c] = v;
            local_sum = local_sum + v;
        }
    }
    sdata[tid] = local_sum;
    workgroupBarrier();
    for (var stride = __HALF__; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            sdata[tid] = sdata[tid] + sdata[tid + stride];
        }
        workgroupBarrier();
    }
    let sum = select(sdata[0], 1.0, sdata[0] == 0.0);
    let inv_sum = 1.0 / sum;
    if (in_bounds) {
        for (var c = tid; c < params.cols; c = c + __WG__) {
            out0[base + c] = out0[base + c] * inv_sum;
        }
    }
`

const webgpuRoPEBody = `    let row = gid.x;
    if (row >= params.rows) {
        return;
    }
    let pos = select(row, row % params.seq_len, params.seq_len > 0u);
    let base = row * params.cols;
    let cols_f = f32(max(params.cols, 1u));
    var c: u32 = 0u;
    loop {
        if (c + 1u >= params.cols) {
            break;
        }
        let theta = f32(pos) / pow(10000.0, f32(c) / cols_f);
        let cos_theta = cos(theta);
        let sin_theta = sin(theta);
        let x0 = in0[base + c];
        let x1 = in0[base + c + 1u];
        out0[base + c] = x0 * cos_theta - x1 * sin_theta;
        out0[base + c + 1u] = x0 * sin_theta + x1 * cos_theta;
        c = c + 2u;
    }
    if ((params.cols & 1u) != 0u) {
        out0[base + params.cols - 1u] = in0[base + params.cols - 1u];
    }
`

const webgpuDotBody = `    let row = wgid.x;
    let tid = lid.x;
    let in_bounds = row < params.rows;
    let base = row * params.cols;
    var dot: f32 = 0.0;
    if (in_bounds) {
        for (var c = tid; c < params.cols; c = c + __WG__) {
            dot = dot + query[c] * docs[base + c];
        }
    }
    sdata[tid] = dot;
    workgroupBarrier();
    for (var stride = __HALF__; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            sdata[tid] = sdata[tid] + sdata[tid + stride];
        }
        workgroupBarrier();
    }
    if (in_bounds && tid == 0u) {
        out0[row] = sdata[0];
    }
`

const webgpuCosineBody = `    let row = wgid.x;
    let tid = lid.x;
    let in_bounds = row < params.rows;
    let base = row * params.cols;
    var dot: f32 = 0.0;
    var q_norm: f32 = 0.0;
    var d_norm: f32 = 0.0;
    if (in_bounds) {
        for (var c = tid; c < params.cols; c = c + __WG__) {
            let q = query[c];
            let d = docs[base + c];
            dot = dot + q * d;
            q_norm = q_norm + q * q;
            d_norm = d_norm + d * d;
        }
    }
    sdata[tid] = dot;
    sdata_q[tid] = q_norm;
    sdata_d[tid] = d_norm;
    workgroupBarrier();
    for (var stride = __HALF__; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            sdata[tid] = sdata[tid] + sdata[tid + stride];
            sdata_q[tid] = sdata_q[tid] + sdata_q[tid + stride];
            sdata_d[tid] = sdata_d[tid] + sdata_d[tid + stride];
        }
        workgroupBarrier();
    }
    if (in_bounds && tid == 0u) {
        let denom = sqrt(sdata_q[0]) * sqrt(sdata_d[0]);
        out0[row] = select(sdata[0] / denom, 0.0, denom == 0.0);
    }
`

const webgpuL2DistanceBody = `    let row = wgid.x;
    let tid = lid.x;
    let in_bounds = row < params.rows;
    let base = row * params.cols;
    var dist: f32 = 0.0;
    if (in_bounds) {
        for (var c = tid; c < params.cols; c = c + __WG__) {
            let diff = query[c] - docs[base + c];
            dist = dist + diff * diff;
        }
    }
    sdata[tid] = dist;
    workgroupBarrier();
    for (var stride = __HALF__; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            sdata[tid] = sdata[tid] + sdata[tid + stride];
        }
        workgroupBarrier();
    }
    if (in_bounds && tid == 0u) {
        out0[row] = sqrt(sdata[0]);
    }
`
