package webgpu

import (
	"crypto/sha256"
	"encoding/hex"
)

// OmniWGSLKernel describes a compute shader for Omni embedding generation.
type OmniWGSLKernel struct {
	Entry         string
	Source        string
	WorkgroupSize [3]uint32
}

// SourceHash returns the SHA-256 digest of the WGSL source.
func (k OmniWGSLKernel) SourceHash() string {
	sum := sha256.Sum256([]byte(k.Source))
	return hex.EncodeToString(sum[:])
}

// OmniWGSLKernels returns bitplane pooling and L2 normalization shaders.
func OmniWGSLKernels() []OmniWGSLKernel {
	return []OmniWGSLKernel{
		{Entry: "omni_bitplane_pool", Source: omniBitplanePoolWGSL, WorkgroupSize: [3]uint32{64, 1, 1}},
		{Entry: "omni_l2_normalize", Source: omniL2NormalizeWGSL, WorkgroupSize: [3]uint32{64, 1, 1}},
	}
}

const omniBitplanePoolWGSL = `struct Params { width: u32, bits: u32, token_count: u32, pad: u32, }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> packed: array<u32>;
@group(0) @binding(2) var<storage, read> ids: array<u32>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read> idf: array<f32>;
@group(0) @binding(5) var<storage, read_write> output: array<f32>;
@compute @workgroup_size(64)
fn omni_bitplane_pool(@builtin(global_invocation_id) gid: vec3<u32>) {
 let d = gid.x; if (d >= p.width) { return; }
 let plane = p.width / 8u; let stride = plane * p.bits; var acc = 0.0;
 for (var t = 0u; t < p.token_count; t = t + 1u) {
  let id = ids[t]; let byte_index = d / 8u; let bit = d % 8u; var code = 0u;
  for (var b = 0u; b < p.bits; b = b + 1u) {
   let offset = id * stride + b * plane + byte_index;
   let word = packed[offset / 4u]; let byte = (word >> ((offset % 4u) * 8u)) & 255u;
   code = code | (((byte >> bit) & 1u) << b);
  }
  let midpoint = (1u << p.bits) - 1u;
  acc = acc + (2.0 * f32(code) - f32(midpoint)) * scales[id] * idf[t];
 }
 output[d] = acc;
}
`

const omniL2NormalizeWGSL = `struct Params { width: u32, pad0: u32, pad1: u32, pad2: u32, }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> values: array<f32>;
@group(0) @binding(2) var<storage, read_write> partials: array<f32>;
var<workgroup> sums: array<f32, 64>;
@compute @workgroup_size(64)
fn omni_l2_normalize(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
 let i = gid.x; var v = 0.0; if (i < p.width) { v = values[i]; }
 sums[lid.x] = v * v; workgroupBarrier();
 var step = 32u; loop { if (step == 0u) { break; } if (lid.x < step) { sums[lid.x] = sums[lid.x] + sums[lid.x + step]; } workgroupBarrier(); step = step >> 1u; }
 if (lid.x == 0u) { partials[0] = inverseSqrt(max(sums[0], 1e-30)); }
}
`
