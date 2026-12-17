package webgpu

// WebGPUFeatureFlags describes optional WGSL language features supported by a device.
type WebGPUFeatureFlags struct {
	F16       bool
	Subgroups bool
}

// NeDOFastFusedWGSLKernels returns a baseline-compatible fused direction/scale update.
func NeDOFastFusedWGSLKernels() []NeDOKernel {
	return []NeDOKernel{{Stage: "direction_scale_fused", Entry: "nedo_direction_scale_fused", Source: nedoDirectionScaleFusedWGSL, WorkgroupSize: [3]uint32{64, 1, 1}}}
}

// NeDOFastF16WGSLKernels returns the optional f16 variant.
func NeDOFastF16WGSLKernels() []NeDOKernel {
	return []NeDOKernel{{Stage: "f16", Entry: "nedo_fast_f16", Source: "enable f16;\n@group(0) @binding(0) var<storage, read> x: array<f16>;\n@group(0) @binding(1) var<storage, read_write> y: array<f16>;\n@compute @workgroup_size(64) fn nedo_fast_f16(@builtin(global_invocation_id) id: vec3<u32>) { y[id.x] = x[id.x]; }\n", WorkgroupSize: [3]uint32{64, 1, 1}}}
}

// NeDOFastSubgroupWGSLKernels returns the optional subgroup RMS variant.
func NeDOFastSubgroupWGSLKernels() []NeDOKernel {
	return []NeDOKernel{{Stage: "subgroup_rms", Entry: "nedo_fast_subgroup_rms", Source: "enable subgroups;\n@group(0) @binding(0) var<storage, read> x: array<f32>;\n@group(0) @binding(1) var<storage, read_write> y: array<f32>;\n@compute @workgroup_size(64) fn nedo_fast_subgroup_rms(@builtin(global_invocation_id) id: vec3<u32>, @builtin(subgroup_invocation_id) lane: u32) { let v = x[id.x]; let sum = subgroupAdd(v * v); if (lane == 0u) { y[id.x] = sqrt(sum); } }\n", WorkgroupSize: [3]uint32{64, 1, 1}}}
}

// SelectNeDOFastWGSLKernels returns the baseline variant and enabled feature variants.
func SelectNeDOFastWGSLKernels(flags WebGPUFeatureFlags) []NeDOKernel {
	kernels := NeDOFastFusedWGSLKernels()
	if flags.F16 {
		kernels = append(kernels, NeDOFastF16WGSLKernels()...)
	}
	if flags.Subgroups {
		kernels = append(kernels, NeDOFastSubgroupWGSLKernels()...)
	}
	return kernels
}

const nedoDirectionScaleFusedWGSL = `struct Params { count: u32, scale: f32, }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> direction: array<f32>;
@group(0) @binding(2) var<storage, read_write> update: array<f32>;
@compute @workgroup_size(64)
fn nedo_direction_scale_fused(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < p.count) { update[id.x] = direction[id.x] * p.scale; }
}
`

// Prevent accidental omission of the baseline shader from selector tests.
var _ = nedoDirectionScaleFusedWGSL
