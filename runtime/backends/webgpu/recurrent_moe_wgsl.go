package webgpu

import (
	"crypto/sha256"
	"encoding/hex"
)

// RecurrentMoEUniformBytes is the exact byte size of WGSL struct RecurrentMoEUniforms (16 x u32 = 64 bytes).
const RecurrentMoEUniformBytes = 64

// RecurrentMoEBindingSpec documents one @group(0) @binding(N) slot in a RecurrentMoE WGSL compute shader.
type RecurrentMoEBindingSpec struct {
	Binding uint32
	Name    string
	Kind    string // "uniform", "storage_read", "storage_read_write"
}

// RecurrentMoEWGSLKernel describes one baseline-WebGPU WGSL compute shader in Eos's RecurrentMoE-35B-A3B pipeline.
type RecurrentMoEWGSLKernel struct {
	Stage         string
	Entry         string
	Source        string
	WorkgroupSize [3]uint32
	Bindings      []RecurrentMoEBindingSpec
}

// SourceHash returns the SHA-256 hex digest of the WGSL shader source.
func (k RecurrentMoEWGSLKernel) SourceHash() string {
	sum := sha256.Sum256([]byte(k.Source))
	return hex.EncodeToString(sum[:])
}

// RecurrentMoEWGSLKernels returns all 25 baseline-WebGPU WGSL compute shaders covering every
// custom RecurrentMoE-35B-A3B operation (ResidualMix, Q4, BF16 Router & Shared Expert, TQ3 Hadamard
// MoE with FP32/log8 norms, Gated DeltaNet FP32/FP16, IndexedAttention FP32/FP16, PLE,
// Exact Top-64 + online-softmax + SelectedLogits + Argmax, and 5.31 MiB BF16 Multi-LoRA).
// Every kernel respects baseline WebGPU limits (workgroup size <= 256, storage buffers <= 8,
// zero vendor extensions).
func RecurrentMoEWGSLKernels() []RecurrentMoEWGSLKernel {
	return []RecurrentMoEWGSLKernel{
		{
			Stage: "seed_streams", Entry: "recurrentMoE_seed_streams", Source: recurrentMoESeedStreamsWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []RecurrentMoEBindingSpec{
				{0, "u", "uniform"}, {1, "input_buf", "storage_read"}, {2, "streams", "storage_read_write"},
			},
		},
		{
			Stage: "inject_streams", Entry: "recurrentMoE_inject_streams", Source: recurrentMoEInjectStreamsWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []RecurrentMoEBindingSpec{
				{0, "u", "uniform"}, {1, "update_buf", "storage_read"}, {2, "gates", "storage_read"}, {3, "streams", "storage_read_write"},
			},
		},
		{
			Stage: "residual_add_norm", Entry: "recurrentMoE_residual_add_norm", Source: recurrentMoEResidualAddNormWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []RecurrentMoEBindingSpec{
				{0, "u", "uniform"}, {1, "pending_upd", "storage_read"}, {2, "pending_gates", "storage_read"},
				{3, "norm_w", "storage_read"}, {4, "streams", "storage_read_write"}, {5, "normed_out", "storage_read_write"},
			},
		},
		{
			Stage: "residual_combine", Entry: "recurrentMoE_residual_combine", Source: recurrentMoEResidualCombineWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []RecurrentMoEBindingSpec{
				{0, "u", "uniform"}, {1, "normed", "storage_read"}, {2, "mix_up", "storage_read"}, {3, "mixed_out", "storage_read_write"},
			},
		},
		{
			Stage: "residual_inj_gate", Entry: "recurrentMoE_residual_inj_gate", Source: recurrentMoEResidualInjGateWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []RecurrentMoEBindingSpec{
				{0, "u", "uniform"}, {1, "normed", "storage_read"}, {2, "inj_w", "storage_read"}, {3, "gates_out", "storage_read_write"},
			},
		},
		{
			Stage: "q4_matvec", Entry: "recurrentMoE_q4_matvec", Source: recurrentMoEQ4MatVecWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []RecurrentMoEBindingSpec{
				{0, "u", "uniform"}, {1, "weight", "storage_read"}, {2, "input_buf", "storage_read"}, {3, "output_buf", "storage_read_write"},
			},
		},
		{
			Stage: "router_bf16", Entry: "recurrent_moe_router_bf16", Source: recurrentMoERouterBF16WGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []RecurrentMoEBindingSpec{
				{0, "u", "uniform"}, {1, "weight", "storage_read"}, {2, "input_buf", "storage_read"}, {3, "scores_out", "storage_read_write"},
			},
		},
		{
			Stage: "route_select", Entry: "recurrentMoE_route_select", Source: recurrentMoERouteSelectWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []RecurrentMoEBindingSpec{
				{0, "u", "uniform"}, {1, "scores", "storage_read"}, {2, "ids_out", "storage_read_write"},
				{3, "weights_out", "storage_read_write"}, {4, "status_buf", "storage_read_write"},
			},
		},
		{
			Stage: "shared_gate_up_bf16", Entry: "recurrentMoE_shared_gate_up_bf16", Source: recurrentMoESharedGateUpBF16WGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []RecurrentMoEBindingSpec{
				{0, "u", "uniform"}, {1, "gate_w", "storage_read"}, {2, "up_w", "storage_read"}, {3, "score_w", "storage_read"},
				{4, "input_buf", "storage_read"}, {5, "act_out", "storage_read_write"}, {6, "coeff_out", "storage_read_write"},
			},
		},
		{
			Stage: "shared_down_bf16", Entry: "recurrentMoE_shared_down_bf16", Source: recurrentMoESharedDownBF16WGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []RecurrentMoEBindingSpec{
				{0, "u", "uniform"}, {1, "down_w", "storage_read"}, {2, "act_in", "storage_read"},
				{3, "coeff_in", "storage_read"}, {4, "output_buf", "storage_read_write"},
			},
		},
		{
			Stage: "tq3_rotate", Entry: "recurrentMoE_tq3_rotate", Source: recurrentMoETQ3RotateWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []RecurrentMoEBindingSpec{
				{0, "u", "uniform"}, {1, "input_buf", "storage_read"}, {2, "perm", "storage_read"},
				{3, "signs1", "storage_read"}, {4, "signs2", "storage_read"}, {5, "output_buf", "storage_read_write"},
			},
		},
		{
			Stage: "swiglu_rotate", Entry: "recurrentMoE_swiglu_rotate", Source: recurrentMoESwiGLURotateWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []RecurrentMoEBindingSpec{
				{0, "u", "uniform"}, {1, "gate_up", "storage_read"}, {2, "perm", "storage_read"},
				{3, "signs1", "storage_read"}, {4, "signs2", "storage_read"}, {5, "output_buf", "storage_read_write"},
			},
		},
		{
			Stage: "tq3_expert_matvec", Entry: "recurrentMoE_tq3_expert_matvec", Source: recurrentMoETQ3ExpertMatVecWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []RecurrentMoEBindingSpec{
				{0, "u", "uniform"}, {1, "bank", "storage_read"}, {2, "x_buf", "storage_read"},
				{3, "route_ids", "storage_read"}, {4, "centroids", "storage_read"}, {5, "out_buf", "storage_read_write"},
			},
		},
		{
			Stage: "expert_reduce", Entry: "recurrentMoE_expert_reduce", Source: recurrentMoEExpertReduceWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []RecurrentMoEBindingSpec{
				{0, "u", "uniform"}, {1, "partials", "storage_read"}, {2, "weights", "storage_read"},
				{3, "bias", "storage_read"}, {4, "out_buf", "storage_read_write"},
			},
		},
		{
			Stage: "delta_conv_qk_gates", Entry: "recurrentMoE_delta_conv_qk_gates", Source: recurrentMoEDeltaConvQKGatesWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []RecurrentMoEBindingSpec{
				{0, "u", "uniform"}, {1, "qkv", "storage_read"}, {2, "conv_params", "storage_read"},
				{3, "a_in", "storage_read"}, {4, "b_in", "storage_read"}, {5, "delta_state", "storage_read_write"},
				{6, "conv_out", "storage_read_write"}, {7, "dot_out", "storage_read_write"}, {8, "dec_beta_out", "storage_read_write"},
			},
		},
		{
			Stage: "delta_recurrent", Entry: "recurrentMoE_delta_recurrent", Source: recurrentMoEDeltaRecurrentWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []RecurrentMoEBindingSpec{
				{0, "u", "uniform"}, {1, "conv_out", "storage_read"}, {2, "dot_in", "storage_read"},
				{3, "dec_beta_in", "storage_read"}, {4, "delta_state", "storage_read_write"}, {5, "gated_out", "storage_read_write"},
			},
		},
		{
			Stage: "delta_output_gate", Entry: "recurrentMoE_delta_output_gate", Source: recurrentMoEDeltaOutputGateWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []RecurrentMoEBindingSpec{
				{0, "u", "uniform"}, {1, "z_in", "storage_read"}, {2, "norm_w", "storage_read"}, {3, "gated", "storage_read_write"},
			},
		},
		{
			Stage: "indexed_prep", Entry: "recurrentMoE_indexed_prep", Source: recurrentMoEIndexedPrepWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []RecurrentMoEBindingSpec{
				{0, "u", "uniform"}, {1, "next_k", "storage_read"}, {2, "next_v", "storage_read"},
				{3, "qk_norm", "storage_read"}, {4, "rotary", "storage_read"},
				{5, "query_gate", "storage_read_write"}, {6, "kv_cache", "storage_read_write"},
			},
		},
		{
			Stage: "indexed_attend", Entry: "recurrentMoE_indexed_attend", Source: recurrentMoEIndexedAttendWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []RecurrentMoEBindingSpec{
				{0, "u", "uniform"}, {1, "query_gate", "storage_read"}, {2, "kv_cache", "storage_read"}, {3, "attn_out", "storage_read_write"},
			},
		},
		{
			Stage: "ple_norm", Entry: "recurrentMoE_ple_norm", Source: recurrentMoEPLENormWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []RecurrentMoEBindingSpec{
				{0, "u", "uniform"}, {1, "streams", "storage_read"}, {2, "key_norm", "storage_read"},
				{3, "query_norm", "storage_read"}, {4, "keys", "storage_read_write"}, {5, "queries", "storage_read_write"},
			},
		},
		{
			Stage: "ple_update", Entry: "recurrentMoE_ple_update", Source: recurrentMoEPLEUpdateWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []RecurrentMoEBindingSpec{
				{0, "u", "uniform"}, {1, "keys", "storage_read"}, {2, "queries", "storage_read"},
				{3, "values", "storage_read"}, {4, "conv_params", "storage_read"},
				{5, "streams", "storage_read_write"}, {6, "gated", "storage_read_write"}, {7, "ple_hist", "storage_read_write"},
			},
		},
		{
			Stage: "vocab_topk_partial", Entry: "recurrentMoE_vocab_topk_partial", Source: recurrentMoEVocabTopKPartialWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []RecurrentMoEBindingSpec{
				{0, "u", "uniform"}, {1, "logits", "storage_read"}, {2, "partial_out", "storage_read_write"},
			},
		},
		{
			Stage: "vocab_topk_final", Entry: "recurrentMoE_vocab_topk_final", Source: recurrentMoEVocabTopKFinalWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []RecurrentMoEBindingSpec{
				{0, "u", "uniform"}, {1, "partial_in", "storage_read"}, {2, "topk_out", "storage_read_write"}, {3, "choices", "storage_read_write"},
			},
		},
		{
			Stage: "vocab_gather_selected", Entry: "recurrentMoE_vocab_gather_selected", Source: recurrentMoEVocabGatherSelectedWGSL,
			WorkgroupSize: [3]uint32{64, 1, 1},
			Bindings: []RecurrentMoEBindingSpec{
				{0, "u", "uniform"}, {1, "logits", "storage_read"}, {2, "sel_ids", "storage_read"},
				{3, "sel_counts", "storage_read"}, {4, "out_vals", "storage_read_write"},
			},
		},
		{
			Stage: "lora_down_up_bf16", Entry: "recurrent_moe_lora_down_up_bf16", Source: recurrentMoELoRADownUpBF16WGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []RecurrentMoEBindingSpec{
				{0, "u", "uniform"}, {1, "x_buf", "storage_read"}, {2, "tok_gate", "storage_read"},
				{3, "adapter_buf", "storage_read"}, {4, "mid_buf", "storage_read_write"}, {5, "out_buf", "storage_read_write"},
			},
		},
	}
}

// RecurrentMoEWGSLKernelByEntry looks up a RecurrentMoE WGSL kernel by entry point name.
func RecurrentMoEWGSLKernelByEntry(entry string) (RecurrentMoEWGSLKernel, bool) {
	for _, k := range RecurrentMoEWGSLKernels() {
		if k.Entry == entry {
			return k, true
		}
	}
	return RecurrentMoEWGSLKernel{}, false
}

const recurrentMoEUniformHeaderWGSL = `
struct RecurrentMoEUniforms {
    a: u32, b: u32, c: u32, d: u32,
    e: u32, f: u32, g: u32, h: u32,
    i: u32, j: u32, k: u32, l: u32,
    m: u32, n: u32, o: u32, p: u32,
};

fn q4_sigmoid(x: f32) -> f32 {
    return 1.0 / (1.0 + exp(-x));
}

fn q4_bf16_lo(w: u32) -> f32 {
    return bitcast<f32>((w & 0xffffu) << 16u);
}

fn q4_bf16_hi(w: u32) -> f32 {
    return bitcast<f32>(w & 0xffff0000u);
}

fn q4_is_finite(v: f32) -> bool {
    let bits = bitcast<u32>(v);
    return (bits & 0x7f800000u) != 0x7f800000u;
}

fn q4_f16_to_f32(h: u32) -> f32 {
    let s = (h & 0x8000u) << 16u;
    let e = (h >> 10u) & 0x1fu;
    let m = h & 0x3ffu;
    if (e == 0u) {
        if (m == 0u) { return bitcast<f32>(s); }
        let v = f32(m) * exp2(-24.0);
        return select(v, -v, s != 0u);
    }
    if (e == 31u) {
        return bitcast<f32>(s | 0x7f800000u | (m << 13u));
    }
    return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u));
}

fn q4_f32_to_f16(v: f32) -> u32 {
    let bits = bitcast<u32>(v);
    let s = (bits >> 16u) & 0x8000u;
    let e = i32((bits >> 23u) & 0xffu) - 127;
    let m = bits & 0x7fffffu;
    if (e < -14) { return s; }
    if (e > 15) { return s | 0x7c00u; }
    return s | (u32(e + 15) << 10u) | (m >> 13u);
}

fn q4_unpack_f16x2(w: u32) -> vec2<f32> {
    return vec2<f32>(q4_f16_to_f32(w & 0xffffu), q4_f16_to_f32(w >> 16u));
}

fn q4_pack_f16x2(v: vec2<f32>) -> u32 {
    return q4_f32_to_f16(v.x) | (q4_f32_to_f16(v.y) << 16u);
}
`

const recurrentMoESeedStreamsWGSL = recurrentMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: RecurrentMoEUniforms;
@group(0) @binding(1) var<storage, read> input_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> streams: array<f32>;

@compute @workgroup_size(128, 1, 1)
fn recurrentMoE_seed_streams(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    let tok = gid.y;
    if (col < u.b) {
        streams[tok * u.b + col] = input_buf[tok * u.a + (col % u.a)];
    }
}
`

const recurrentMoEInjectStreamsWGSL = recurrentMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: RecurrentMoEUniforms;
@group(0) @binding(1) var<storage, read> update_buf: array<f32>;
@group(0) @binding(2) var<storage, read> gates: array<f32>;
@group(0) @binding(3) var<storage, read_write> streams: array<f32>;

@compute @workgroup_size(128, 1, 1)
fn recurrentMoE_inject_streams(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = u.a * u.b;
    let col = gid.x;
    let tok = gid.y;
    if (col < width) {
        let s = col / u.a;
        let h = col % u.a;
        let g = gates[tok * u.b + s];
        streams[tok * width + col] = streams[tok * width + col] + g * update_buf[tok * u.a + h];
    }
}
`

const recurrentMoEResidualAddNormWGSL = recurrentMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: RecurrentMoEUniforms;
@group(0) @binding(1) var<storage, read> pending_upd: array<f32>;
@group(0) @binding(2) var<storage, read> pending_gates: array<f32>;
@group(0) @binding(3) var<storage, read> norm_w: array<f32>;
@group(0) @binding(4) var<storage, read_write> streams: array<f32>;
@group(0) @binding(5) var<storage, read_write> normed_out: array<f32>;

var<workgroup> sh_red: array<f32, 128>;
var<workgroup> sh_inv: f32;

@compute @workgroup_size(128, 1, 1)
fn recurrentMoE_residual_add_norm(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
    let tid = lid.x;
    let stream = wgid.x;
    let tok = wgid.y;
    let width = u.a * u.b;
    let base = tok * width + stream * u.a;
    let norm_base = stream * u.a;
    let g = select(0.0, pending_gates[tok * u.b + stream], u.d != 0u);
    var sq: f32 = 0.0;
    for (var idx = tid; idx < u.a; idx = idx + 128u) {
        var v = streams[base + idx];
        if (u.d != 0u) {
            v = v + g * pending_upd[tok * u.a + idx];
            streams[base + idx] = v;
        }
        sq = sq + v * v;
    }
    sh_red[tid] = sq;
    workgroupBarrier();
    for (var s = 64u; s > 0u; s = s >> 1u) {
        if (tid < s) { sh_red[tid] = sh_red[tid] + sh_red[tid + s]; }
        workgroupBarrier();
    }
    if (tid == 0u) {
        sh_inv = inverseSqrt(sh_red[0] / f32(u.a) + bitcast<f32>(u.c));
    }
    workgroupBarrier();
    let sc = sh_inv;
    for (var idx = tid; idx < u.a; idx = idx + 128u) {
        normed_out[base + idx] = (streams[base + idx] * sc) * norm_w[norm_base + idx];
    }
}
`

const recurrentMoEResidualCombineWGSL = recurrentMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: RecurrentMoEUniforms;
@group(0) @binding(1) var<storage, read> normed: array<f32>;
@group(0) @binding(2) var<storage, read> mix_up: array<f32>;
@group(0) @binding(3) var<storage, read_write> mixed_out: array<f32>;

@compute @workgroup_size(128, 1, 1)
fn recurrentMoE_residual_combine(@builtin(global_invocation_id) gid: vec3<u32>) {
    let h = gid.x;
    let tok = gid.y;
    if (h >= u.a) { return; }
    let width = u.a * u.b;
    let base = tok * width;
    var acc: f32 = 0.0;
    for (var s = 0u; s < u.b; s = s + 1u) {
        let off = base + s * u.a + h;
        acc = acc + q4_sigmoid(mix_up[off]) * normed[off];
    }
    mixed_out[tok * u.a + h] = acc / f32(u.b);
}
`

const recurrentMoEResidualInjGateWGSL = recurrentMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: RecurrentMoEUniforms;
@group(0) @binding(1) var<storage, read> normed: array<f32>;
@group(0) @binding(2) var<storage, read> inj_w: array<f32>;
@group(0) @binding(3) var<storage, read_write> gates_out: array<f32>;

var<workgroup> sh_red: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn recurrentMoE_residual_inj_gate(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
    let tid = lid.x;
    let s = wgid.x;
    let tok = wgid.y;
    let width = u.a * u.b;
    var acc: f32 = 0.0;
    for (var idx = tid; idx < width; idx = idx + 128u) {
        acc = acc + inj_w[s * width + idx] * normed[tok * width + idx];
    }
    sh_red[tid] = acc;
    workgroupBarrier();
    for (var step = 64u; step > 0u; step = step >> 1u) {
        if (tid < step) { sh_red[tid] = sh_red[tid] + sh_red[tid + step]; }
        workgroupBarrier();
    }
    if (tid == 0u) {
        gates_out[tok * u.b + s] = 2.0 * q4_sigmoid(sh_red[0] / f32(u.b));
    }
}
`

const recurrentMoEQ4MatVecWGSL = recurrentMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: RecurrentMoEUniforms;
@group(0) @binding(1) var<storage, read> weight: array<u32>;
@group(0) @binding(2) var<storage, read> input_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_buf: array<f32>;

var<workgroup> sh_red: array<f32, 128>;

fn q4_dot8(q: u32, x_off: u32) -> f32 {
    var v: f32 = 0.0;
    v = v + f32(i32((q >>  0u) & 15u) - 8) * input_buf[x_off + 0u];
    v = v + f32(i32((q >>  4u) & 15u) - 8) * input_buf[x_off + 1u];
    v = v + f32(i32((q >>  8u) & 15u) - 8) * input_buf[x_off + 2u];
    v = v + f32(i32((q >> 12u) & 15u) - 8) * input_buf[x_off + 3u];
    v = v + f32(i32((q >> 16u) & 15u) - 8) * input_buf[x_off + 4u];
    v = v + f32(i32((q >> 20u) & 15u) - 8) * input_buf[x_off + 5u];
    v = v + f32(i32((q >> 24u) & 15u) - 8) * input_buf[x_off + 6u];
    v = v + f32(i32((q >> 28u) & 15u) - 8) * input_buf[x_off + 7u];
    return v;
}

fn reduce32(val: f32, tid: u32) -> f32 {
    let base = tid & ~31u;
    let lane = tid & 31u;
    sh_red[tid] = val;
    workgroupBarrier();
    if (lane < 16u) { sh_red[tid] = sh_red[tid] + sh_red[tid + 16u]; }
    workgroupBarrier();
    if (lane < 8u)  { sh_red[tid] = sh_red[tid] + sh_red[tid + 8u]; }
    workgroupBarrier();
    if (lane < 4u)  { sh_red[tid] = sh_red[tid] + sh_red[tid + 4u]; }
    workgroupBarrier();
    if (lane < 2u)  { sh_red[tid] = sh_red[tid] + sh_red[tid + 2u]; }
    workgroupBarrier();
    if (lane == 0u) { sh_red[tid] = sh_red[tid] + sh_red[tid + 1u]; }
    workgroupBarrier();
    return sh_red[base];
}

fn post_act(v: f32, inv_s: f32) -> f32 {
    if (inv_s == 0.0) { return v; }
    let x = v * inv_s;
    return x * q4_sigmoid(x);
}

@compute @workgroup_size(128, 1, 1)
fn recurrentMoE_q4_matvec(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
    let tid = lid.x;
    let warp = tid >> 5u;
    let lane = tid & 31u;
    let row = wgid.x * 4u + warp;
    let first_tok = wgid.y * 4u;
    let valid = select(0u, min(4u, u.c - first_tok), first_tok < u.c);
    let active_row = (row < u.a) && (valid > 0u);
    let words_per_row = u.b >> 3u;
    let groups_per_row = u.b >> 6u;
    let packed_base = select(0u, row * words_per_row, active_row);
    let scales_base = u.a * words_per_row + select(0u, row * groups_per_row, active_row);
    let last_tok = select(0u, u.c - 1u, u.c > 0u);
    let x0 = u.d + first_tok * u.b;
    let x1 = u.d + min(first_tok + 1u, last_tok) * u.b;
    let x2 = u.d + min(first_tok + 2u, last_tok) * u.b;
    let x3 = u.d + min(first_tok + 3u, last_tok) * u.b;
    let inv_s = bitcast<f32>(u.f);

    var s0: f32 = 0.0; var s1: f32 = 0.0; var s2: f32 = 0.0; var s3: f32 = 0.0;
    if (active_row) {
        for (var w = lane; w < words_per_row; w = w + 32u) {
            let q = weight[packed_base + w];
            let sc = bitcast<f32>(weight[scales_base + (w >> 3u)]);
            let off = w << 3u;
            s0 = s0 + q4_dot8(q, x0 + off) * sc;
            if (valid > 1u) { s1 = s1 + q4_dot8(q, x1 + off) * sc; }
            if (valid > 2u) { s2 = s2 + q4_dot8(q, x2 + off) * sc; }
            if (valid > 3u) { s3 = s3 + q4_dot8(q, x3 + off) * sc; }
        }
    }
    s0 = reduce32(s0, tid);
    s1 = reduce32(s1, tid);
    s2 = reduce32(s2, tid);
    s3 = reduce32(s3, tid);
    if (active_row && lane == 0u) {
        output_buf[u.e + (first_tok + 0u) * u.a + row] = post_act(s0, inv_s);
        if (valid > 1u) { output_buf[u.e + (first_tok + 1u) * u.a + row] = post_act(s1, inv_s); }
        if (valid > 2u) { output_buf[u.e + (first_tok + 2u) * u.a + row] = post_act(s2, inv_s); }
        if (valid > 3u) { output_buf[u.e + (first_tok + 3u) * u.a + row] = post_act(s3, inv_s); }
    }
}
`

const recurrentMoERouterBF16WGSL = recurrentMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: RecurrentMoEUniforms;
@group(0) @binding(1) var<storage, read> weight: array<u32>;
@group(0) @binding(2) var<storage, read> input_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> scores_out: array<f32>;

var<workgroup> sh_red: array<f32, 128>;

fn reduce32(val: f32, tid: u32) -> f32 {
    let base = tid & ~31u;
    let lane = tid & 31u;
    sh_red[tid] = val;
    workgroupBarrier();
    if (lane < 16u) { sh_red[tid] = sh_red[tid] + sh_red[tid + 16u]; }
    workgroupBarrier();
    if (lane < 8u)  { sh_red[tid] = sh_red[tid] + sh_red[tid + 8u]; }
    workgroupBarrier();
    if (lane < 4u)  { sh_red[tid] = sh_red[tid] + sh_red[tid + 4u]; }
    workgroupBarrier();
    if (lane < 2u)  { sh_red[tid] = sh_red[tid] + sh_red[tid + 2u]; }
    workgroupBarrier();
    if (lane == 0u) { sh_red[tid] = sh_red[tid] + sh_red[tid + 1u]; }
    workgroupBarrier();
    return sh_red[base];
}

@compute @workgroup_size(128, 1, 1)
fn recurrent_moe_router_bf16(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
    let tid = lid.x;
    let warp = tid >> 5u;
    let lane = tid & 31u;
    let row = wgid.x * 4u + warp;
    let first_tok = wgid.y * 4u;
    let valid = select(0u, min(4u, u.c - first_tok), first_tok < u.c);
    let active_row = (row < u.b) && (valid > 0u);
    let words_per_row = u.a >> 1u;
    let w_base = select(0u, row * words_per_row, active_row);
    let last_tok = select(0u, u.c - 1u, u.c > 0u);
    let x0 = first_tok * u.a;
    let x1 = min(first_tok + 1u, last_tok) * u.a;
    let x2 = min(first_tok + 2u, last_tok) * u.a;
    let x3 = min(first_tok + 3u, last_tok) * u.a;
    var s0: f32 = 0.0; var s1: f32 = 0.0; var s2: f32 = 0.0; var s3: f32 = 0.0;
    if (active_row) {
        for (var w = lane; w < words_per_row; w = w + 32u) {
            let bw = weight[w_base + w];
            let a0 = q4_bf16_lo(bw); let a1 = q4_bf16_hi(bw);
            let off = w << 1u;
            s0 = s0 + a0 * input_buf[x0 + off] + a1 * input_buf[x0 + off + 1u];
            if (valid > 1u) { s1 = s1 + a0 * input_buf[x1 + off] + a1 * input_buf[x1 + off + 1u]; }
            if (valid > 2u) { s2 = s2 + a0 * input_buf[x2 + off] + a1 * input_buf[x2 + off + 1u]; }
            if (valid > 3u) { s3 = s3 + a0 * input_buf[x3 + off] + a1 * input_buf[x3 + off + 1u]; }
        }
    }
    s0 = reduce32(s0, tid); s1 = reduce32(s1, tid); s2 = reduce32(s2, tid); s3 = reduce32(s3, tid);
    if (active_row && lane == 0u) {
        scores_out[(first_tok + 0u) * u.b + row] = s0;
        if (valid > 1u) { scores_out[(first_tok + 1u) * u.b + row] = s1; }
        if (valid > 2u) { scores_out[(first_tok + 2u) * u.b + row] = s2; }
        if (valid > 3u) { scores_out[(first_tok + 3u) * u.b + row] = s3; }
    }
}
`

const recurrentMoERouteSelectWGSL = recurrentMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: RecurrentMoEUniforms;
@group(0) @binding(1) var<storage, read> scores: array<f32>;
@group(0) @binding(2) var<storage, read_write> ids_out: array<i32>;
@group(0) @binding(3) var<storage, read_write> weights_out: array<f32>;
@group(0) @binding(4) var<storage, read_write> status_buf: array<atomic<i32>>;

var<workgroup> sh_val: array<f32, 256>;
var<workgroup> sh_max: f32;

@compute @workgroup_size(128, 1, 1)
fn recurrentMoE_route_select(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
    let tid = lid.x;
    let tok = wgid.x;
    let row_base = tok * u.a;
    let neg_inf = bitcast<f32>(0xff800000u);
    for (var e = tid; e < 256u; e = e + 128u) {
        var v = neg_inf;
        if (e < u.a) {
            v = scores[row_base + e];
            if (!q4_is_finite(v)) {
                atomicMin(&status_buf[0], i32(u.d * u.a + e));
                v = neg_inf;
            }
        }
        sh_val[e] = v;
    }
    workgroupBarrier();
    if (tid == 0u) {
        var m = neg_inf;
        for (var e = 0u; e < u.a; e = e + 1u) { m = max(m, sh_val[e]); }
        sh_max = m;
    }
    workgroupBarrier();
    let mv = sh_max;
    for (var e = tid; e < u.a; e = e + 128u) {
        sh_val[e] = exp(sh_val[e] - mv);
    }
    workgroupBarrier();
    if (tid == 0u) {
        var s: f32 = 0.0;
        for (var e = 0u; e < u.a; e = e + 1u) { s = s + sh_val[e]; }
        let inv_sum = 1.0 / s;
        var picked_sum: f32 = 0.0;
        for (var k = 0u; k < u.b; k = k + 1u) {
            var best: f32 = -1.0;
            var best_idx: i32 = 0;
            for (var e = 0u; e < u.a; e = e + 1u) {
                if (sh_val[e] > best) {
                    best = sh_val[e];
                    best_idx = i32(e);
                }
            }
            sh_val[u32(best_idx)] = -2.0;
            let prob = best * inv_sum;
            ids_out[tok * u.b + k] = best_idx;
            weights_out[tok * u.b + k] = prob;
            picked_sum = picked_sum + prob;
        }
        if (u.c != 0u && picked_sum > 0.0) {
            let inv_p = 1.0 / picked_sum;
            for (var k = 0u; k < u.b; k = k + 1u) {
                weights_out[tok * u.b + k] = weights_out[tok * u.b + k] * inv_p;
            }
        }
    }
}
`

const recurrentMoESharedGateUpBF16WGSL = recurrentMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: RecurrentMoEUniforms;
@group(0) @binding(1) var<storage, read> gate_w: array<u32>;
@group(0) @binding(2) var<storage, read> up_w: array<u32>;
@group(0) @binding(3) var<storage, read> score_w: array<u32>;
@group(0) @binding(4) var<storage, read> input_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> act_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> coeff_out: array<f32>;

var<workgroup> sh_red: array<f32, 128>;

fn reduce32(val: f32, tid: u32) -> f32 {
    let base = tid & ~31u;
    let lane = tid & 31u;
    sh_red[tid] = val;
    workgroupBarrier();
    if (lane < 16u) { sh_red[tid] = sh_red[tid] + sh_red[tid + 16u]; }
    workgroupBarrier();
    if (lane < 8u)  { sh_red[tid] = sh_red[tid] + sh_red[tid + 8u]; }
    workgroupBarrier();
    if (lane < 4u)  { sh_red[tid] = sh_red[tid] + sh_red[tid + 4u]; }
    workgroupBarrier();
    if (lane < 2u)  { sh_red[tid] = sh_red[tid] + sh_red[tid + 2u]; }
    workgroupBarrier();
    if (lane == 0u) { sh_red[tid] = sh_red[tid] + sh_red[tid + 1u]; }
    workgroupBarrier();
    return sh_red[base];
}

@compute @workgroup_size(128, 1, 1)
fn recurrentMoE_shared_gate_up_bf16(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
    let tid = lid.x;
    let warp = tid >> 5u;
    let lane = tid & 31u;
    let row = wgid.x * 4u + warp;
    let first_tok = wgid.y * 4u;
    let valid = select(0u, min(4u, u.c - first_tok), first_tok < u.c);
    let is_score = (row == u.b) && (valid > 0u);
    let is_gu = (row < u.b) && (valid > 0u);
    let words_per_row = u.a >> 1u;
    let last_tok = select(0u, u.c - 1u, u.c > 0u);
    let x0 = first_tok * u.a;
    let x1 = min(first_tok + 1u, last_tok) * u.a;
    let x2 = min(first_tok + 2u, last_tok) * u.a;
    let x3 = min(first_tok + 3u, last_tok) * u.a;
    var g0: f32 = 0.0; var g1: f32 = 0.0; var g2: f32 = 0.0; var g3: f32 = 0.0;
    var u0: f32 = 0.0; var u1: f32 = 0.0; var u2: f32 = 0.0; var u3: f32 = 0.0;
    if (is_score) {
        for (var w = lane; w < words_per_row; w = w + 32u) {
            let bw = score_w[w];
            let a0 = q4_bf16_lo(bw); let a1 = q4_bf16_hi(bw);
            let off = w << 1u;
            g0 = g0 + a0 * input_buf[x0 + off] + a1 * input_buf[x0 + off + 1u];
            if (valid > 1u) { g1 = g1 + a0 * input_buf[x1 + off] + a1 * input_buf[x1 + off + 1u]; }
            if (valid > 2u) { g2 = g2 + a0 * input_buf[x2 + off] + a1 * input_buf[x2 + off + 1u]; }
            if (valid > 3u) { g3 = g3 + a0 * input_buf[x3 + off] + a1 * input_buf[x3 + off + 1u]; }
        }
    } else if (is_gu) {
        let wb = row * words_per_row;
        for (var w = lane; w < words_per_row; w = w + 32u) {
            let gw = gate_w[wb + w]; let uw = up_w[wb + w];
            let ga0 = q4_bf16_lo(gw); let ga1 = q4_bf16_hi(gw);
            let ua0 = q4_bf16_lo(uw); let ua1 = q4_bf16_hi(uw);
            let off = w << 1u;
            let vx0 = input_buf[x0 + off]; let vx1 = input_buf[x0 + off + 1u];
            g0 = g0 + ga0 * vx0 + ga1 * vx1; u0 = u0 + ua0 * vx0 + ua1 * vx1;
            if (valid > 1u) { let vy0 = input_buf[x1 + off]; let vy1 = input_buf[x1 + off + 1u]; g1 = g1 + ga0 * vy0 + ga1 * vy1; u1 = u1 + ua0 * vy0 + ua1 * vy1; }
            if (valid > 2u) { let vz0 = input_buf[x2 + off]; let vz1 = input_buf[x2 + off + 1u]; g2 = g2 + ga0 * vz0 + ga1 * vz1; u2 = u2 + ua0 * vz0 + ua1 * vz1; }
            if (valid > 3u) { let vw0 = input_buf[x3 + off]; let vw1 = input_buf[x3 + off + 1u]; g3 = g3 + ga0 * vw0 + ga1 * vw1; u3 = u3 + ua0 * vw0 + ua1 * vw1; }
        }
    }
    g0 = reduce32(g0, tid); u0 = reduce32(u0, tid);
    g1 = reduce32(g1, tid); u1 = reduce32(u1, tid);
    g2 = reduce32(g2, tid); u2 = reduce32(u2, tid);
    g3 = reduce32(g3, tid); u3 = reduce32(u3, tid);
    if (lane == 0u) {
        if (is_score) {
            coeff_out[first_tok + 0u] = q4_sigmoid(g0);
            if (valid > 1u) { coeff_out[first_tok + 1u] = q4_sigmoid(g1); }
            if (valid > 2u) { coeff_out[first_tok + 2u] = q4_sigmoid(g2); }
            if (valid > 3u) { coeff_out[first_tok + 3u] = q4_sigmoid(g3); }
        } else if (is_gu) {
            act_out[(first_tok + 0u) * u.b + row] = g0 * q4_sigmoid(g0) * u0;
            if (valid > 1u) { act_out[(first_tok + 1u) * u.b + row] = g1 * q4_sigmoid(g1) * u1; }
            if (valid > 2u) { act_out[(first_tok + 2u) * u.b + row] = g2 * q4_sigmoid(g2) * u2; }
            if (valid > 3u) { act_out[(first_tok + 3u) * u.b + row] = g3 * q4_sigmoid(g3) * u3; }
        }
    }
}
`

const recurrentMoESharedDownBF16WGSL = recurrentMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: RecurrentMoEUniforms;
@group(0) @binding(1) var<storage, read> down_w: array<u32>;
@group(0) @binding(2) var<storage, read> act_in: array<f32>;
@group(0) @binding(3) var<storage, read> coeff_in: array<f32>;
@group(0) @binding(4) var<storage, read_write> output_buf: array<f32>;

var<workgroup> sh_red: array<f32, 128>;

fn reduce32(val: f32, tid: u32) -> f32 {
    let base = tid & ~31u;
    let lane = tid & 31u;
    sh_red[tid] = val;
    workgroupBarrier();
    if (lane < 16u) { sh_red[tid] = sh_red[tid] + sh_red[tid + 16u]; }
    workgroupBarrier();
    if (lane < 8u)  { sh_red[tid] = sh_red[tid] + sh_red[tid + 8u]; }
    workgroupBarrier();
    if (lane < 4u)  { sh_red[tid] = sh_red[tid] + sh_red[tid + 4u]; }
    workgroupBarrier();
    if (lane < 2u)  { sh_red[tid] = sh_red[tid] + sh_red[tid + 2u]; }
    workgroupBarrier();
    if (lane == 0u) { sh_red[tid] = sh_red[tid] + sh_red[tid + 1u]; }
    workgroupBarrier();
    return sh_red[base];
}

@compute @workgroup_size(128, 1, 1)
fn recurrentMoE_shared_down_bf16(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
    let tid = lid.x;
    let warp = tid >> 5u;
    let lane = tid & 31u;
    let row = wgid.x * 4u + warp;
    let first_tok = wgid.y * 4u;
    let valid = select(0u, min(4u, u.c - first_tok), first_tok < u.c);
    let active_row = (row < u.a) && (valid > 0u);
    let words_per_row = u.b >> 1u;
    let wb = select(0u, row * words_per_row, active_row);
    let last_tok = select(0u, u.c - 1u, u.c > 0u);
    let x0 = first_tok * u.b;
    let x1 = min(first_tok + 1u, last_tok) * u.b;
    let x2 = min(first_tok + 2u, last_tok) * u.b;
    let x3 = min(first_tok + 3u, last_tok) * u.b;
    var s0: f32 = 0.0; var s1: f32 = 0.0; var s2: f32 = 0.0; var s3: f32 = 0.0;
    if (active_row) {
        for (var w = lane; w < words_per_row; w = w + 32u) {
            let bw = down_w[wb + w];
            let a0 = q4_bf16_lo(bw); let a1 = q4_bf16_hi(bw);
            let off = w << 1u;
            s0 = s0 + a0 * act_in[x0 + off] + a1 * act_in[x0 + off + 1u];
            if (valid > 1u) { s1 = s1 + a0 * act_in[x1 + off] + a1 * act_in[x1 + off + 1u]; }
            if (valid > 2u) { s2 = s2 + a0 * act_in[x2 + off] + a1 * act_in[x2 + off + 1u]; }
            if (valid > 3u) { s3 = s3 + a0 * act_in[x3 + off] + a1 * act_in[x3 + off + 1u]; }
        }
    }
    s0 = reduce32(s0, tid); s1 = reduce32(s1, tid); s2 = reduce32(s2, tid); s3 = reduce32(s3, tid);
    if (active_row && lane == 0u) {
        let v0 = s0 * coeff_in[first_tok + 0u];
        let o0 = (first_tok + 0u) * u.a + row;
        output_buf[o0] = select(output_buf[o0] + v0, v0, u.d != 0u);
        if (valid > 1u) { let v1 = s1 * coeff_in[first_tok + 1u]; let o1 = (first_tok + 1u) * u.a + row; output_buf[o1] = select(output_buf[o1] + v1, v1, u.d != 0u); }
        if (valid > 2u) { let v2 = s2 * coeff_in[first_tok + 2u]; let o2 = (first_tok + 2u) * u.a + row; output_buf[o2] = select(output_buf[o2] + v2, v2, u.d != 0u); }
        if (valid > 3u) { let v3 = s3 * coeff_in[first_tok + 3u]; let o3 = (first_tok + 3u) * u.a + row; output_buf[o3] = select(output_buf[o3] + v3, v3, u.d != 0u); }
    }
}
`

const recurrentMoETQ3RotateWGSL = recurrentMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: RecurrentMoEUniforms;
@group(0) @binding(1) var<storage, read> input_buf: array<f32>;
@group(0) @binding(2) var<storage, read> perm: array<u32>;
@group(0) @binding(3) var<storage, read> signs1: array<f32>;
@group(0) @binding(4) var<storage, read> signs2: array<f32>;
@group(0) @binding(5) var<storage, read_write> output_buf: array<f32>;

var<workgroup> sh_work: array<f32, 128>;
var<workgroup> sh_rot: array<f32, 128>;

fn fwht128(v: f32, lane: u32) -> f32 {
    sh_work[lane] = v;
    workgroupBarrier();
    for (var step = 1u; step < 128u; step = step << 1u) {
        let other = sh_work[lane ^ step];
        let cur = sh_work[lane];
        let next = select(cur + other, other - cur, (lane & step) != 0u);
        workgroupBarrier();
        sh_work[lane] = next;
        workgroupBarrier();
    }
    return sh_work[lane];
}

@compute @workgroup_size(128, 1, 1)
fn recurrentMoE_tq3_rotate(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
    let lane = lid.x;
    let base = wgid.y * u.a + wgid.x * 128u;
    for (var r = 0u; r < u.b; r = r + 1u) {
        let idx = r * 128u + lane;
        let src = perm[idx];
        let raw = select(sh_rot[src], input_buf[base + src], r == 0u);
        let v = fwht128(raw * signs1[idx], lane);
        let out_val = v * (signs2[idx] * 0.08838834764831845);
        sh_rot[src] = out_val;
        workgroupBarrier();
        if (r + 1u == u.b) {
            output_buf[base + src] = out_val;
        }
    }
}
`

const recurrentMoESwiGLURotateWGSL = recurrentMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: RecurrentMoEUniforms;
@group(0) @binding(1) var<storage, read> gate_up: array<f32>;
@group(0) @binding(2) var<storage, read> perm: array<u32>;
@group(0) @binding(3) var<storage, read> signs1: array<f32>;
@group(0) @binding(4) var<storage, read> signs2: array<f32>;
@group(0) @binding(5) var<storage, read_write> output_buf: array<f32>;

var<workgroup> sh_work: array<f32, 128>;
var<workgroup> sh_rot: array<f32, 128>;

fn fwht128(v: f32, lane: u32) -> f32 {
    sh_work[lane] = v;
    workgroupBarrier();
    for (var step = 1u; step < 128u; step = step << 1u) {
        let other = sh_work[lane ^ step];
        let cur = sh_work[lane];
        let next = select(cur + other, other - cur, (lane & step) != 0u);
        workgroupBarrier();
        sh_work[lane] = next;
        workgroupBarrier();
    }
    return sh_work[lane];
}

@compute @workgroup_size(128, 1, 1)
fn recurrentMoE_swiglu_rotate(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
    let lane = lid.x;
    let exp_base = wgid.y * (2u * u.a);
    let grp_off = wgid.x * 128u;
    let dst_base = wgid.y * u.a + grp_off;
    for (var r = 0u; r < u.b; r = r + 1u) {
        let idx = r * 128u + lane;
        let src = perm[idx];
        var val: f32 = sh_rot[src];
        if (r == 0u) {
            let gv = gate_up[exp_base + grp_off + src];
            let uv = gate_up[exp_base + u.a + grp_off + src];
            val = (gv * q4_sigmoid(gv)) * uv;
        }
        let v = fwht128(val * signs1[idx], lane);
        let out_val = v * (signs2[idx] * 0.08838834764831845);
        sh_rot[src] = out_val;
        workgroupBarrier();
        if (r + 1u == u.b) {
            output_buf[dst_base + src] = out_val;
        }
    }
}
`

const recurrentMoETQ3ExpertMatVecWGSL = recurrentMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: RecurrentMoEUniforms;
@group(0) @binding(1) var<storage, read> bank: array<u32>;
@group(0) @binding(2) var<storage, read> x_buf: array<f32>;
@group(0) @binding(3) var<storage, read> route_ids: array<u32>;
@group(0) @binding(4) var<storage, read> centroids: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_buf: array<f32>;

var<workgroup> sh_c: array<f32, 8>;
var<workgroup> sh_red: array<f32, 128>;

fn tq3_dot32(u0: u32, u1: u32, u2: u32, x_off: u32) -> f32 {
    let c10 = (u0 >> 30u) | ((u1 & 1u) << 2u);
    let c21 = (u1 >> 31u) | ((u2 & 3u) << 1u);
    var acc: f32 = 0.0;
    acc = acc + sh_c[(u0 >>  0u) & 7u] * x_buf[x_off +  0u] + sh_c[(u0 >>  3u) & 7u] * x_buf[x_off +  1u];
    acc = acc + sh_c[(u0 >>  6u) & 7u] * x_buf[x_off +  2u] + sh_c[(u0 >>  9u) & 7u] * x_buf[x_off +  3u];
    acc = acc + sh_c[(u0 >> 12u) & 7u] * x_buf[x_off +  4u] + sh_c[(u0 >> 15u) & 7u] * x_buf[x_off +  5u];
    acc = acc + sh_c[(u0 >> 18u) & 7u] * x_buf[x_off +  6u] + sh_c[(u0 >> 21u) & 7u] * x_buf[x_off +  7u];
    acc = acc + sh_c[(u0 >> 24u) & 7u] * x_buf[x_off +  8u] + sh_c[(u0 >> 27u) & 7u] * x_buf[x_off +  9u];
    acc = acc + sh_c[c10]              * x_buf[x_off + 10u] + sh_c[(u1 >>  1u) & 7u] * x_buf[x_off + 11u];
    acc = acc + sh_c[(u1 >>  4u) & 7u] * x_buf[x_off + 12u] + sh_c[(u1 >>  7u) & 7u] * x_buf[x_off + 13u];
    acc = acc + sh_c[(u1 >> 10u) & 7u] * x_buf[x_off + 14u] + sh_c[(u1 >> 13u) & 7u] * x_buf[x_off + 15u];
    acc = acc + sh_c[(u1 >> 16u) & 7u] * x_buf[x_off + 16u] + sh_c[(u1 >> 19u) & 7u] * x_buf[x_off + 17u];
    acc = acc + sh_c[(u1 >> 22u) & 7u] * x_buf[x_off + 18u] + sh_c[(u1 >> 25u) & 7u] * x_buf[x_off + 19u];
    acc = acc + sh_c[(u1 >> 28u) & 7u] * x_buf[x_off + 20u] + sh_c[c21]              * x_buf[x_off + 21u];
    acc = acc + sh_c[(u2 >>  2u) & 7u] * x_buf[x_off + 22u] + sh_c[(u2 >>  5u) & 7u] * x_buf[x_off + 23u];
    acc = acc + sh_c[(u2 >>  8u) & 7u] * x_buf[x_off + 24u] + sh_c[(u2 >> 11u) & 7u] * x_buf[x_off + 25u];
    acc = acc + sh_c[(u2 >> 14u) & 7u] * x_buf[x_off + 26u] + sh_c[(u2 >> 17u) & 7u] * x_buf[x_off + 27u];
    acc = acc + sh_c[(u2 >> 20u) & 7u] * x_buf[x_off + 28u] + sh_c[(u2 >> 23u) & 7u] * x_buf[x_off + 29u];
    acc = acc + sh_c[(u2 >> 26u) & 7u] * x_buf[x_off + 30u] + sh_c[(u2 >> 29u) & 7u] * x_buf[x_off + 31u];
    return acc;
}

@compute @workgroup_size(128, 1, 1)
fn recurrentMoE_tq3_expert_matvec(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
    let tid = lid.x;
    if (tid < 8u) { sh_c[tid] = centroids[tid]; }
    workgroupBarrier();

    let slot = wgid.y;
    let warp = tid >> 5u;
    let lane = tid & 31u;
    let row = wgid.x * 4u + warp;
    let active_row = row < u.a;
    let expert_id = route_ids[slot];
    let w_base = expert_id * u.c;
    let x_idx = select(slot, slot / u.e, u.g != 0u);
    let x_base = x_idx * u.d;
    let groups = u.b >> 7u;
    let row_words = (u.b * 3u) >> 5u;
    let norm_base = w_base + u.a * row_words;
    let log8 = (u.f == 2u);
    let g_local = lane >> 2u;
    let sub = lane & 3u;

    var sum: f32 = 0.0;
    if (active_row) {
        let rp = w_base + row * row_words;
        for (var g_base = 0u; g_base < groups; g_base = g_base + 8u) {
            let grp = g_base + g_local;
            if (grp < groups) {
                let wo = rp + grp * 12u + sub * 3u;
                let xo = x_base + grp * 128u + sub * 32u;
                let elem = row * groups + grp;
                var nrm: f32 = 0.0;
                if (log8) {
                    let nw = bank[norm_base + (elem >> 2u)];
                    nrm = centroids[8u + ((nw >> ((elem & 3u) * 8u)) & 255u)];
                } else {
                    nrm = bitcast<f32>(bank[norm_base + elem]);
                }
                sum = sum + tq3_dot32(bank[wo], bank[wo + 1u], bank[wo + 2u], xo) * nrm;
            }
        }
    }
    let base = tid & ~31u;
    sh_red[tid] = sum;
    workgroupBarrier();
    if (lane < 16u) { sh_red[tid] = sh_red[tid] + sh_red[tid + 16u]; }
    workgroupBarrier();
    if (lane < 8u)  { sh_red[tid] = sh_red[tid] + sh_red[tid + 8u]; }
    workgroupBarrier();
    if (lane < 4u)  { sh_red[tid] = sh_red[tid] + sh_red[tid + 4u]; }
    workgroupBarrier();
    if (lane < 2u)  { sh_red[tid] = sh_red[tid] + sh_red[tid + 2u]; }
    workgroupBarrier();
    if (lane == 0u) { sh_red[tid] = sh_red[tid] + sh_red[tid + 1u]; }
    workgroupBarrier();
    if (active_row && lane == 0u) {
        out_buf[slot * u.a + row] = sh_red[base];
    }
}
`

const recurrentMoEExpertReduceWGSL = recurrentMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: RecurrentMoEUniforms;
@group(0) @binding(1) var<storage, read> partials: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;

@compute @workgroup_size(128, 1, 1)
fn recurrentMoE_expert_reduce(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    let tok = gid.y;
    if (col >= u.a) { return; }
    var sum = select(0.0, bias[tok * u.a + col], u.c != 0u);
    let base = tok * u.b;
    for (var k = 0u; k < u.b; k = k + 1u) {
        sum = sum + partials[(base + k) * u.a + col] * weights[base + k];
    }
    out_buf[tok * u.a + col] = sum;
}
`

const recurrentMoEDeltaConvQKGatesWGSL = recurrentMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: RecurrentMoEUniforms;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read> conv_params: array<f32>;
@group(0) @binding(3) var<storage, read> a_in: array<f32>;
@group(0) @binding(4) var<storage, read> b_in: array<f32>;
@group(0) @binding(5) var<storage, read_write> delta_state: array<f32>;
@group(0) @binding(6) var<storage, read_write> conv_out: array<f32>;
@group(0) @binding(7) var<storage, read_write> dot_out: array<f32>;
@group(0) @binding(8) var<storage, read_write> dec_beta_out: array<f32>;

var<workgroup> sh_red: array<f32, 128>;
var<workgroup> sh_s0: f32;
var<workgroup> sh_s1: f32;

fn softplus(x: f32) -> f32 {
    if (x > 20.0) { return x; }
    if (x < -20.0) { return exp(x); }
    return log(1.0 + exp(x));
}

@compute @workgroup_size(128, 1, 1)
fn recurrentMoE_delta_conv_qk_gates(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
    let tid = lid.x;
    let gx = wgid.x;
    let seq = u.g;
    let kw = u.c;
    let hist_w = u.e - 1u;
    let seq_qkv = seq * u.d;

    if (gx < u.a) {
        let q_ch = gx * kw + tid;
        let k_ch = (u.a + gx) * kw + tid;

        let q_raw = qkv[seq_qkv + q_ch];
        let wq = q_ch * u.e;
        let hq = u.h + q_ch * hist_w;
        var q_sum = q_raw * conv_params[wq + hist_w];
        for (var j = 0u; j < hist_w; j = j + 1u) { q_sum = q_sum + delta_state[hq + j] * conv_params[wq + j]; }
        for (var j = 1u; j < hist_w; j = j + 1u) { delta_state[hq + j - 1u] = delta_state[hq + j]; }
        if (hist_w > 0u) { delta_state[hq + hist_w - 1u] = q_raw; }
        var q_val = q_sum * q4_sigmoid(q_sum);

        let k_raw = qkv[seq_qkv + k_ch];
        let wk = k_ch * u.e;
        let hk = u.h + k_ch * hist_w;
        var k_sum = k_raw * conv_params[wk + hist_w];
        for (var j = 0u; j < hist_w; j = j + 1u) { k_sum = k_sum + delta_state[hk + j] * conv_params[wk + j]; }
        for (var j = 1u; j < hist_w; j = j + 1u) { delta_state[hk + j - 1u] = delta_state[hk + j]; }
        if (hist_w > 0u) { delta_state[hk + hist_w - 1u] = k_raw; }
        var k_val = k_sum * q4_sigmoid(k_sum);

        sh_red[tid] = q_val * q_val;
        workgroupBarrier();
        for (var s = 64u; s > 0u; s = s >> 1u) { if (tid < s) { sh_red[tid] = sh_red[tid] + sh_red[tid + s]; } workgroupBarrier(); }
        if (tid == 0u) { sh_s0 = (1.0 / sqrt(f32(kw))) * inverseSqrt(sh_red[0] + 1e-6); }
        workgroupBarrier();

        sh_red[tid] = k_val * k_val;
        workgroupBarrier();
        for (var s = 64u; s > 0u; s = s >> 1u) { if (tid < s) { sh_red[tid] = sh_red[tid] + sh_red[tid + s]; } workgroupBarrier(); }
        if (tid == 0u) { sh_s1 = inverseSqrt(sh_red[0] + 1e-6); }
        workgroupBarrier();

        q_val = q_val * sh_s0;
        k_val = k_val * sh_s1;
        conv_out[seq_qkv + q_ch] = q_val;
        conv_out[seq_qkv + k_ch] = k_val;

        sh_red[tid] = q_val * k_val;
        workgroupBarrier();
        for (var s = 64u; s > 0u; s = s >> 1u) { if (tid < s) { sh_red[tid] = sh_red[tid] + sh_red[tid + s]; } workgroupBarrier(); }
        if (tid == 0u) { dot_out[seq * u.a + gx] = sh_red[0]; }
        return;
    }

    let vh = gx - u.a;
    let v_ch = (2u * u.a + vh) * kw + tid;
    let v_raw = qkv[seq_qkv + v_ch];
    let wv = v_ch * u.e;
    let hv = u.h + v_ch * hist_w;
    var v_sum = v_raw * conv_params[wv + hist_w];
    for (var j = 0u; j < hist_w; j = j + 1u) { v_sum = v_sum + delta_state[hv + j] * conv_params[wv + j]; }
    for (var j = 1u; j < hist_w; j = j + 1u) { delta_state[hv + j - 1u] = delta_state[hv + j]; }
    if (hist_w > 0u) { delta_state[hv + hist_w - 1u] = v_raw; }
    conv_out[seq_qkv + v_ch] = v_sum * q4_sigmoid(v_sum);
    if (tid == 0u) {
        let av = a_in[seq * u.b + vh];
        let bv = b_in[seq * u.b + vh];
        let a_log = conv_params[u.f + vh];
        let dt_bias = conv_params[u.f + u.b + vh];
        let dec_off = seq * u.b + vh;
        dec_beta_out[dec_off] = exp(-exp(a_log) * softplus(av + dt_bias));
        dec_beta_out[u.i + dec_off] = q4_sigmoid(bv);
    }
}
`

const recurrentMoEDeltaRecurrentWGSL = recurrentMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: RecurrentMoEUniforms;
@group(0) @binding(1) var<storage, read> conv_out: array<f32>;
@group(0) @binding(2) var<storage, read> dot_in: array<f32>;
@group(0) @binding(3) var<storage, read> dec_beta_in: array<f32>;
@group(0) @binding(4) var<storage, read_write> delta_state: array<u32>;
@group(0) @binding(5) var<storage, read_write> gated_out: array<f32>;

var<workgroup> sh_q: array<f32, 128>;
var<workgroup> sh_k: array<f32, 128>;
var<workgroup> sh_upd: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn recurrentMoE_delta_recurrent(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
    let j = lid.x;
    let vh = wgid.x;
    let seq = u.g;
    let qh = vh / (u.b / u.a);
    let seq_conv = seq * u.c;
    sh_q[j] = conv_out[seq_conv + qh * 128u + j];
    sh_k[j] = conv_out[seq_conv + (u.a + qh) * 128u + j];
    workgroupBarrier();

    let v_val = conv_out[seq_conv + (2u * u.a + vh) * 128u + j];
    let q_dot_k = dot_in[seq * u.a + qh];
    let dec = dec_beta_in[seq * u.b + vh];
    let beta = dec_beta_in[u.e + seq * u.b + vh];

    var pred: f32 = 0.0;
    var res: f32 = 0.0;
    if (u.d != 0u) {
        let head_base = u.f + vh * 8192u;
        let pair_col = j >> 1u;
        let hi_half = (j & 1u) != 0u;
        for (var row = 0u; row < 128u; row = row + 1u) {
            let hv = q4_unpack_f16x2(delta_state[head_base + row * 64u + pair_col]);
            let s = select(hv.x, hv.y, hi_half) * dec;
            pred = pred + s * sh_k[row];
            res = res + s * sh_q[row];
        }
        let delta = (v_val - pred) * beta;
        res = res + q_dot_k * delta;
        for (var row = 0u; row < 128u; row = row + 1u) {
            let w_idx = head_base + row * 64u + pair_col;
            let hv = q4_unpack_f16x2(delta_state[w_idx]);
            let s = select(hv.x, hv.y, hi_half) * dec;
            sh_upd[j] = s + sh_k[row] * delta;
            workgroupBarrier();
            if (!hi_half) {
                delta_state[w_idx] = q4_pack_f16x2(vec2<f32>(sh_upd[j], sh_upd[j + 1u]));
            }
            workgroupBarrier();
        }
    } else {
        let head_base = u.f + vh * 16384u;
        for (var row = 0u; row < 128u; row = row + 1u) {
            let s = bitcast<f32>(delta_state[head_base + row * 128u + j]) * dec;
            pred = pred + s * sh_k[row];
            res = res + s * sh_q[row];
        }
        let delta = (v_val - pred) * beta;
        res = res + q_dot_k * delta;
        for (var row = 0u; row < 128u; row = row + 1u) {
            let idx = head_base + row * 128u + j;
            let s = bitcast<f32>(delta_state[idx]) * dec;
            delta_state[idx] = bitcast<u32>(s + sh_k[row] * delta);
        }
    }
    gated_out[(seq * u.b + vh) * 128u + j] = res;
}
`

const recurrentMoEDeltaOutputGateWGSL = recurrentMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: RecurrentMoEUniforms;
@group(0) @binding(1) var<storage, read> z_in: array<f32>;
@group(0) @binding(2) var<storage, read> norm_w: array<f32>;
@group(0) @binding(3) var<storage, read_write> gated: array<f32>;

var<workgroup> sh_red: array<f32, 128>;
var<workgroup> sh_inv: f32;

@compute @workgroup_size(128, 1, 1)
fn recurrentMoE_delta_output_gate(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
    let tid = lid.x;
    let off = (wgid.y * u.a + wgid.x) * 128u;
    let x = gated[off + tid];
    sh_red[tid] = x * x;
    workgroupBarrier();
    for (var s = 64u; s > 0u; s = s >> 1u) { if (tid < s) { sh_red[tid] = sh_red[tid] + sh_red[tid + s]; } workgroupBarrier(); }
    if (tid == 0u) { sh_inv = inverseSqrt(sh_red[0] / 128.0 + bitcast<f32>(u.b)); }
    workgroupBarrier();
    let z = z_in[off + tid];
    var g = q4_sigmoid(z);
    if (u.c != 0u) { g = g * z; }
    gated[off + tid] = ((x * sh_inv) * norm_w[tid]) * g;
}
`

const recurrentMoEIndexedPrepWGSL = recurrentMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: RecurrentMoEUniforms;
@group(0) @binding(1) var<storage, read> next_k: array<f32>;
@group(0) @binding(2) var<storage, read> next_v: array<f32>;
@group(0) @binding(3) var<storage, read> qk_norm: array<f32>;
@group(0) @binding(4) var<storage, read> rotary: array<f32>;
@group(0) @binding(5) var<storage, read_write> query_gate: array<f32>;
@group(0) @binding(6) var<storage, read_write> kv_cache: array<u32>;

var<workgroup> sh_red: array<f32, 128>;
var<workgroup> sh_a: array<f32, 256>;
var<workgroup> sh_b: array<f32, 256>;
var<workgroup> sh_inv: f32;

@compute @workgroup_size(128, 1, 1)
fn recurrentMoE_indexed_prep(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
    let tid = lid.x;
    let gx = wgid.x;
    let w = u.c;
    let seq = u.g;
    let sin_off = seq * (2u * u.d);
    let cos_off = sin_off + u.d;

    if (gx < u.a) {
        let q_off = (seq * u.a + gx) * (2u * w);
        let x0 = query_gate[q_off + tid];
        let x1 = query_gate[q_off + tid + 128u];
        sh_red[tid] = x0 * x0 + x1 * x1;
        workgroupBarrier();
        for (var s = 64u; s > 0u; s = s >> 1u) { if (tid < s) { sh_red[tid] = sh_red[tid] + sh_red[tid + s]; } workgroupBarrier(); }
        if (tid == 0u) { sh_inv = inverseSqrt(sh_red[0] / f32(w) + bitcast<f32>(u.e)); }
        workgroupBarrier();
        sh_a[tid] = (x0 * sh_inv) * qk_norm[tid];
        sh_a[tid + 128u] = (x1 * sh_inv) * qk_norm[tid + 128u];
        workgroupBarrier();
        var o0 = sh_a[tid];
        if (tid < u.d) {
            o0 = sh_a[tid] * rotary[cos_off + tid] - sh_a[tid + u.d] * rotary[sin_off + tid];
        } else if (tid < 2u * u.d) {
            let pair = tid - u.d;
            o0 = sh_a[tid] * rotary[cos_off + pair] + sh_a[pair] * rotary[sin_off + pair];
        }
        query_gate[q_off + tid] = o0;
        query_gate[q_off + tid + 128u] = sh_a[tid + 128u];
        return;
    }

    let kvh = gx - u.a;
    let kv_stride = u.b * w;
    let src_off = seq * kv_stride + kvh * w;
    let k0 = next_k[src_off + tid];
    let k1 = next_k[src_off + tid + 128u];
    sh_red[tid] = k0 * k0 + k1 * k1;
    workgroupBarrier();
    for (var s = 64u; s > 0u; s = s >> 1u) { if (tid < s) { sh_red[tid] = sh_red[tid] + sh_red[tid + s]; } workgroupBarrier(); }
    if (tid == 0u) { sh_inv = inverseSqrt(sh_red[0] / f32(w) + bitcast<f32>(u.e)); }
    workgroupBarrier();
    sh_a[tid] = (k0 * sh_inv) * qk_norm[w + tid];
    sh_a[tid + 128u] = (k1 * sh_inv) * qk_norm[w + tid + 128u];
    workgroupBarrier();
    var ko0 = sh_a[tid];
    if (tid < u.d) {
        ko0 = sh_a[tid] * rotary[cos_off + tid] - sh_a[tid + u.d] * rotary[sin_off + tid];
    } else if (tid < 2u * u.d) {
        let pair = tid - u.d;
        ko0 = sh_a[tid] * rotary[cos_off + pair] + sh_a[pair] * rotary[sin_off + pair];
    }
    let ko1 = sh_a[tid + 128u];
    let vo0 = next_v[src_off + tid];
    let vo1 = next_v[src_off + tid + 128u];
    let dst_elem = u.j * kv_stride + kvh * w;
    if (u.f != 0u) {
        sh_a[tid] = ko0; sh_a[tid + 128u] = ko1;
        sh_b[tid] = vo0; sh_b[tid + 128u] = vo1;
        workgroupBarrier();
        kv_cache[u.h + (dst_elem >> 1u) + tid] = q4_pack_f16x2(vec2<f32>(sh_a[2u * tid], sh_a[2u * tid + 1u]));
        kv_cache[u.i + (dst_elem >> 1u) + tid] = q4_pack_f16x2(vec2<f32>(sh_b[2u * tid], sh_b[2u * tid + 1u]));
    } else {
        kv_cache[u.h + dst_elem + tid] = bitcast<u32>(ko0);
        kv_cache[u.h + dst_elem + tid + 128u] = bitcast<u32>(ko1);
        kv_cache[u.i + dst_elem + tid] = bitcast<u32>(vo0);
        kv_cache[u.i + dst_elem + tid + 128u] = bitcast<u32>(vo1);
    }
}
`

const recurrentMoEIndexedAttendWGSL = recurrentMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: RecurrentMoEUniforms;
@group(0) @binding(1) var<storage, read> query_gate: array<f32>;
@group(0) @binding(2) var<storage, read> kv_cache: array<u32>;
@group(0) @binding(3) var<storage, read_write> attn_out: array<f32>;

var<workgroup> sh_red: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn recurrentMoE_indexed_attend(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
    let tid = lid.x;
    let h = wgid.x;
    let seq = u.g;
    let w = u.c;
    let kvh = h / (u.a / u.b);
    let kv_stride = u.b * w;
    let total_len = u.j + 1u;
    let scale = bitcast<f32>(u.d);

    let q_base = (seq * u.a + h) * (2u * w);
    let q0 = query_gate[q_base + tid];
    let q1 = query_gate[q_base + tid + 128u];
    let g0 = q4_sigmoid(query_gate[q_base + w + tid]);
    let g1 = q4_sigmoid(query_gate[q_base + w + tid + 128u]);

    var run_max = bitcast<f32>(0xff800000u);
    var run_sum: f32 = 0.0;
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;

    for (var pos = 0u; pos < total_len; pos = pos + 1u) {
        let row_elem = pos * kv_stride + kvh * w;
        var k0: f32 = 0.0; var k1: f32 = 0.0; var v0: f32 = 0.0; var v1: f32 = 0.0;
        if (u.e != 0u) {
            let hk_a = q4_unpack_f16x2(kv_cache[u.h + ((row_elem + tid) >> 1u)]);
            let hk_b = q4_unpack_f16x2(kv_cache[u.h + ((row_elem + tid + 128u) >> 1u)]);
            let hv_a = q4_unpack_f16x2(kv_cache[u.i + ((row_elem + tid) >> 1u)]);
            let hv_b = q4_unpack_f16x2(kv_cache[u.i + ((row_elem + tid + 128u) >> 1u)]);
            k0 = select(hk_a.y, hk_a.x, (tid & 1u) == 0u);
            k1 = select(hk_b.y, hk_b.x, ((tid + 128u) & 1u) == 0u);
            v0 = select(hv_a.y, hv_a.x, (tid & 1u) == 0u);
            v1 = select(hv_b.y, hv_b.x, ((tid + 128u) & 1u) == 0u);
        } else {
            k0 = bitcast<f32>(kv_cache[u.h + row_elem + tid]);
            k1 = bitcast<f32>(kv_cache[u.h + row_elem + tid + 128u]);
            v0 = bitcast<f32>(kv_cache[u.i + row_elem + tid]);
            v1 = bitcast<f32>(kv_cache[u.i + row_elem + tid + 128u]);
        }
        sh_red[tid] = q0 * k0 + q1 * k1;
        workgroupBarrier();
        for (var s = 64u; s > 0u; s = s >> 1u) { if (tid < s) { sh_red[tid] = sh_red[tid] + sh_red[tid + s]; } workgroupBarrier(); }
        let sc = sh_red[0] * scale;
        let new_max = max(run_max, sc);
        let alpha = select(exp(run_max - new_max), 0.0, run_sum == 0.0);
        let wt = exp(sc - new_max);
        run_sum = run_sum * alpha + wt;
        acc0 = acc0 * alpha + wt * v0;
        acc1 = acc1 * alpha + wt * v1;
        run_max = new_max;
    }
    let out_base = (seq * u.a + h) * w;
    attn_out[out_base + tid] = (acc0 / run_sum) * g0;
    attn_out[out_base + tid + 128u] = (acc1 / run_sum) * g1;
}
`

const recurrentMoEPLENormWGSL = recurrentMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: RecurrentMoEUniforms;
@group(0) @binding(1) var<storage, read> streams: array<f32>;
@group(0) @binding(2) var<storage, read> key_norm: array<f32>;
@group(0) @binding(3) var<storage, read> query_norm: array<f32>;
@group(0) @binding(4) var<storage, read_write> keys: array<f32>;
@group(0) @binding(5) var<storage, read_write> queries: array<f32>;

var<workgroup> sh_red: array<f32, 128>;
var<workgroup> sh_inv: f32;

@compute @workgroup_size(128, 1, 1)
fn recurrentMoE_ple_norm(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
    let tid = lid.x;
    let is_q = wgid.x >= u.b;
    let s = wgid.x % u.b;
    let width = u.b * u.a;
    let start = s * u.a;
    let off = wgid.y * width + start;
    var sq: f32 = 0.0;
    for (var idx = tid; idx < u.a; idx = idx + 128u) {
        let v = select(keys[off + idx], streams[off + idx], is_q);
        sq = sq + v * v;
    }
    sh_red[tid] = sq;
    workgroupBarrier();
    for (var step = 64u; step > 0u; step = step >> 1u) { if (tid < step) { sh_red[tid] = sh_red[tid] + sh_red[tid + step]; } workgroupBarrier(); }
    if (tid == 0u) { sh_inv = inverseSqrt(sh_red[0] / f32(u.a) + bitcast<f32>(u.c)); }
    workgroupBarrier();
    let sc = sh_inv;
    for (var idx = tid; idx < u.a; idx = idx + 128u) {
        let v = select(keys[off + idx], streams[off + idx], is_q);
        let w = select(key_norm[start + idx], query_norm[start + idx], is_q);
        if (is_q) { queries[off + idx] = (v * sc) * w; } else { keys[off + idx] = (v * sc) * w; }
    }
}
`

const recurrentMoEPLEUpdateWGSL = recurrentMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: RecurrentMoEUniforms;
@group(0) @binding(1) var<storage, read> keys: array<f32>;
@group(0) @binding(2) var<storage, read> queries: array<f32>;
@group(0) @binding(3) var<storage, read> values: array<f32>;
@group(0) @binding(4) var<storage, read> conv_params: array<f32>;
@group(0) @binding(5) var<storage, read_write> streams: array<f32>;
@group(0) @binding(6) var<storage, read_write> gated: array<f32>;
@group(0) @binding(7) var<storage, read_write> ple_hist: array<f32>;

var<workgroup> sh_red: array<f32, 128>;
var<workgroup> sh_s0: f32;
var<workgroup> sh_s1: f32;

@compute @workgroup_size(128, 1, 1)
fn recurrentMoE_ple_update(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
    let tid = lid.x;
    let s = wgid.x;
    let seq = u.g;
    let width = u.b * u.a;
    let start = s * u.a;
    let seq_base = seq * width;

    var d: f32 = 0.0;
    for (var idx = tid; idx < u.a; idx = idx + 128u) {
        d = d + keys[seq_base + start + idx] * queries[seq_base + start + idx];
    }
    sh_red[tid] = d;
    workgroupBarrier();
    for (var step = 64u; step > 0u; step = step >> 1u) { if (tid < step) { sh_red[tid] = sh_red[tid] + sh_red[tid + step]; } workgroupBarrier(); }
    if (tid == 0u) {
        let score = sh_red[0] * bitcast<f32>(u.e);
        let mag = sqrt(max(1e-6, abs(score)));
        let gate = select(select(-mag, mag, score > 0.0), 0.0, score == 0.0);
        sh_s0 = q4_sigmoid(gate);
    }
    workgroupBarrier();

    let coeff = sh_s0;
    var sq: f32 = 0.0;
    for (var idx = tid; idx < u.a; idx = idx + 128u) {
        let v = values[seq * u.a + idx] * coeff;
        streams[seq_base + start + idx] = streams[seq_base + start + idx] + v;
        gated[seq_base + start + idx] = v;
        sq = sq + v * v;
    }
    sh_red[tid] = sq;
    workgroupBarrier();
    for (var step = 64u; step > 0u; step = step >> 1u) { if (tid < step) { sh_red[tid] = sh_red[tid] + sh_red[tid + step]; } workgroupBarrier(); }
    if (tid == 0u) { sh_s1 = inverseSqrt(sh_red[0] / f32(u.a) + bitcast<f32>(u.f)); }
    workgroupBarrier();

    let sc = sh_s1;
    let hist_w = (u.d - 1u) * u.c;
    for (var idx = tid; idx < u.a; idx = idx + 128u) {
        let row = start + idx;
        let cur = (gated[seq_base + row] * sc) * conv_params[row];
        let wb = width + row * u.d;
        let tb = u.h + row * hist_w;
        var sum: f32 = 0.0;
        for (var j = 0u; j < u.d - 1u; j = j + 1u) { sum = sum + ple_hist[tb + j * u.c] * conv_params[wb + j]; }
        sum = sum + cur * conv_params[wb + u.d - 1u];
        streams[seq_base + row] = streams[seq_base + row] + sum * q4_sigmoid(sum);
        for (var j = 1u; j < hist_w; j = j + 1u) { ple_hist[tb + j - 1u] = ple_hist[tb + j]; }
        if (hist_w > 0u) { ple_hist[tb + hist_w - 1u] = cur; }
    }
}
`

const recurrentMoETopKHelpersWGSL = `
fn topk_better(va: f32, ia: i32, vb: f32, ib: i32) -> bool {
    return (va > vb) || (va == vb && ia < ib);
}

struct SoftmaxAcc { m: f32, z: f32, d: f32, inv: i32 };

fn softmax_merge(a: SoftmaxAcc, b: SoftmaxAcc) -> SoftmaxAcc {
    let inv = min(a.inv, b.inv);
    if (a.z == 0.0) { return SoftmaxAcc(b.m, b.z, b.d, inv); }
    if (b.z == 0.0) { return SoftmaxAcc(a.m, a.z, a.d, inv); }
    let m = max(a.m, b.m);
    let sa = exp(a.m - m);
    let sb = exp(b.m - m);
    let d = sa * (a.d + (a.m - m) * a.z) + sb * (b.d + (b.m - m) * b.z);
    let z = sa * a.z + sb * b.z;
    return SoftmaxAcc(m, z, d, inv);
}
`

const recurrentMoEVocabTopKPartialWGSL = recurrentMoEUniformHeaderWGSL + recurrentMoETopKHelpersWGSL + `
@group(0) @binding(0) var<uniform> u: RecurrentMoEUniforms;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> partial_out: array<u32>;

var<workgroup> sh_v: array<f32, 256>;
var<workgroup> sh_i: array<i32, 256>;
var<workgroup> sh_cnt: atomic<u32>;
var<workgroup> sh_m: array<f32, 128>;
var<workgroup> sh_z: array<f32, 128>;
var<workgroup> sh_d: array<f32, 128>;
var<workgroup> sh_inv: array<i32, 128>;

fn bitonic256(tid: u32) {
    for (var k = 2u; k <= 256u; k = k << 1u) {
        for (var j = k >> 1u; j > 0u; j = j >> 1u) {
            let mask = j - 1u;
            let lo = ((tid & ~mask) << 1u) | (tid & mask);
            let hi = lo + j;
            let asc = (lo & k) != 0u;
            let vlo = sh_v[lo]; let vhi = sh_v[hi];
            let ilo = sh_i[lo]; let ihi = sh_i[hi];
            let do_swap = select(topk_better(vhi, ihi, vlo, ilo), topk_better(vlo, ilo, vhi, ihi), asc);
            if (do_swap) {
                sh_v[lo] = vhi; sh_i[lo] = ihi;
                sh_v[hi] = vlo; sh_i[hi] = ilo;
            }
            workgroupBarrier();
        }
    }
}

@compute @workgroup_size(128, 1, 1)
fn recurrentMoE_vocab_topk_partial(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
    let tid = lid.x;
    let sentinel: i32 = 0x7fffffff;
    let neg_inf = bitcast<f32>(0xff800000u);
    let row_base = wgid.y * u.a;
    let dst_base = (wgid.y * u.b + wgid.x) * 132u;

    sh_v[tid] = neg_inf; sh_i[tid] = sentinel;
    sh_v[tid + 128u] = neg_inf; sh_i[tid + 128u] = sentinel;
    if (tid == 0u) { atomicStore(&sh_cnt, 0u); }
    workgroupBarrier();

    var m = neg_inf; var z: f32 = 0.0; var d: f32 = 0.0;
    var inv = sentinel;
    let stride = u.b * 128u;
    for (var base = wgid.x * 128u; base < u.a; base = base + stride) {
        let i = base + tid;
        if (i < u.a) {
            let v = logits[row_base + i];
            if (q4_is_finite(v)) {
                if (z == 0.0) {
                    m = v; z = 1.0; d = 0.0;
                } else if (v > m) {
                    let s = exp(m - v);
                    d = s * (d + (m - v) * z);
                    z = s * z + 1.0;
                    m = v;
                } else {
                    let dv = v - m;
                    let ev = exp(dv);
                    z = z + ev;
                    d = d + dv * ev;
                }
                if (topk_better(v, i32(i), sh_v[63], sh_i[63])) {
                    let sl = atomicAdd(&sh_cnt, 1u);
                    sh_v[64u + sl] = v;
                    sh_i[64u + sl] = i32(i);
                }
            } else {
                inv = min(inv, i32(i));
            }
        }
        workgroupBarrier();
        let cnt = atomicLoad(&sh_cnt);
        if (cnt > 64u) {
            let used = 64u + cnt;
            if (tid >= used) { sh_v[tid] = neg_inf; sh_i[tid] = sentinel; }
            if (tid + 128u >= used) { sh_v[tid + 128u] = neg_inf; sh_i[tid + 128u] = sentinel; }
            workgroupBarrier();
            bitonic256(tid);
            if (tid == 0u) { atomicStore(&sh_cnt, 0u); }
            workgroupBarrier();
        }
    }
    let rem = atomicLoad(&sh_cnt);
    if (rem > 0u) {
        let used = 64u + rem;
        if (tid >= used) { sh_v[tid] = neg_inf; sh_i[tid] = sentinel; }
        if (tid + 128u >= used) { sh_v[tid + 128u] = neg_inf; sh_i[tid + 128u] = sentinel; }
        workgroupBarrier();
        bitonic256(tid);
    }

    sh_m[tid] = m; sh_z[tid] = z; sh_d[tid] = d; sh_inv[tid] = inv;
    workgroupBarrier();
    for (var off = 64u; off > 0u; off = off >> 1u) {
        if (tid < off) {
            let merged = softmax_merge(
                SoftmaxAcc(sh_m[tid], sh_z[tid], sh_d[tid], sh_inv[tid]),
                SoftmaxAcc(sh_m[tid + off], sh_z[tid + off], sh_d[tid + off], sh_inv[tid + off]));
            sh_m[tid] = merged.m; sh_z[tid] = merged.z; sh_d[tid] = merged.d; sh_inv[tid] = merged.inv;
        }
        workgroupBarrier();
    }
    if (tid < 64u) {
        partial_out[dst_base + tid] = bitcast<u32>(sh_v[tid]);
        partial_out[dst_base + 64u + tid] = bitcast<u32>(sh_i[tid]);
    }
    if (tid == 0u) {
        partial_out[dst_base + 128u] = bitcast<u32>(sh_m[0]);
        partial_out[dst_base + 129u] = bitcast<u32>(sh_z[0]);
        partial_out[dst_base + 130u] = bitcast<u32>(sh_d[0]);
        partial_out[dst_base + 131u] = bitcast<u32>(sh_inv[0]);
    }
}
`

const recurrentMoEVocabTopKFinalWGSL = recurrentMoEUniformHeaderWGSL + recurrentMoETopKHelpersWGSL + `
@group(0) @binding(0) var<uniform> u: RecurrentMoEUniforms;
@group(0) @binding(1) var<storage, read> partial_in: array<u32>;
@group(0) @binding(2) var<storage, read_write> topk_out: array<u32>;
@group(0) @binding(3) var<storage, read_write> choices: array<i32>;

var<workgroup> sh_v: array<f32, 256>;
var<workgroup> sh_i: array<i32, 256>;
var<workgroup> sh_cnt: atomic<u32>;
var<workgroup> sh_m: array<f32, 64>;
var<workgroup> sh_z: array<f32, 64>;
var<workgroup> sh_d: array<f32, 64>;
var<workgroup> sh_inv: array<i32, 64>;

fn bitonic256(tid: u32) {
    for (var k = 2u; k <= 256u; k = k << 1u) {
        for (var j = k >> 1u; j > 0u; j = j >> 1u) {
            let mask = j - 1u;
            let lo = ((tid & ~mask) << 1u) | (tid & mask);
            let hi = lo + j;
            let asc = (lo & k) != 0u;
            let vlo = sh_v[lo]; let vhi = sh_v[hi];
            let ilo = sh_i[lo]; let ihi = sh_i[hi];
            let do_swap = select(topk_better(vhi, ihi, vlo, ilo), topk_better(vlo, ilo, vhi, ihi), asc);
            if (do_swap) {
                sh_v[lo] = vhi; sh_i[lo] = ihi;
                sh_v[hi] = vlo; sh_i[hi] = ilo;
            }
            workgroupBarrier();
        }
    }
}

@compute @workgroup_size(128, 1, 1)
fn recurrentMoE_vocab_topk_final(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
    let tid = lid.x;
    let sentinel: i32 = 0x7fffffff;
    let neg_inf = bitcast<f32>(0xff800000u);
    let out_tok = u.c + wgid.y;
    let in_base = wgid.y * u.b * 132u;
    let out_base = out_tok * 132u;

    sh_v[tid] = neg_inf; sh_i[tid] = sentinel;
    sh_v[tid + 128u] = neg_inf; sh_i[tid + 128u] = sentinel;
    if (tid == 0u) { atomicStore(&sh_cnt, 0u); }
    if (tid < 64u) {
        if (tid < u.b) {
            let blk = in_base + tid * 132u;
            sh_m[tid] = bitcast<f32>(partial_in[blk + 128u]);
            sh_z[tid] = bitcast<f32>(partial_in[blk + 129u]);
            sh_d[tid] = bitcast<f32>(partial_in[blk + 130u]);
            sh_inv[tid] = bitcast<i32>(partial_in[blk + 131u]);
        } else {
            sh_m[tid] = neg_inf; sh_z[tid] = 0.0; sh_d[tid] = 0.0; sh_inv[tid] = sentinel;
        }
    }
    workgroupBarrier();
    for (var off = 32u; off > 0u; off = off >> 1u) {
        if (tid < off) {
            let merged = softmax_merge(
                SoftmaxAcc(sh_m[tid], sh_z[tid], sh_d[tid], sh_inv[tid]),
                SoftmaxAcc(sh_m[tid + off], sh_z[tid + off], sh_d[tid + off], sh_inv[tid + off]));
            sh_m[tid] = merged.m; sh_z[tid] = merged.z; sh_d[tid] = merged.d; sh_inv[tid] = merged.inv;
        }
        workgroupBarrier();
    }

    let total = u.b * 64u;
    for (var base = 0u; base < total; base = base + 128u) {
        let elem = base + tid;
        if (elem < total) {
            let blk = in_base + (elem >> 6u) * 132u;
            let k = elem & 63u;
            let v = bitcast<f32>(partial_in[blk + k]);
            let idx = bitcast<i32>(partial_in[blk + 64u + k]);
            if (idx != sentinel && topk_better(v, idx, sh_v[63], sh_i[63])) {
                let sl = atomicAdd(&sh_cnt, 1u);
                sh_v[64u + sl] = v;
                sh_i[64u + sl] = idx;
            }
        }
        workgroupBarrier();
        let cnt = atomicLoad(&sh_cnt);
        if (cnt > 64u) {
            let used = 64u + cnt;
            if (tid >= used) { sh_v[tid] = neg_inf; sh_i[tid] = sentinel; }
            if (tid + 128u >= used) { sh_v[tid + 128u] = neg_inf; sh_i[tid + 128u] = sentinel; }
            workgroupBarrier();
            bitonic256(tid);
            if (tid == 0u) { atomicStore(&sh_cnt, 0u); }
            workgroupBarrier();
        }
    }
    let rem = atomicLoad(&sh_cnt);
    if (rem > 0u) {
        let used = 64u + rem;
        if (tid >= used) { sh_v[tid] = neg_inf; sh_i[tid] = sentinel; }
        if (tid + 128u >= used) { sh_v[tid + 128u] = neg_inf; sh_i[tid + 128u] = sentinel; }
        workgroupBarrier();
        bitonic256(tid);
    }

    if (tid < 64u) {
        let idx = sh_i[tid];
        topk_out[out_base + tid] = bitcast<u32>(select(idx, -1, idx == sentinel));
        topk_out[out_base + 64u + tid] = bitcast<u32>(sh_v[tid]);
    }
    if (tid == 0u) {
        let gm = sh_m[0]; let gz = sh_z[0]; let gd = sh_d[0];
        var log_z = neg_inf; var ent: f32 = 0.0;
        if (gz > 0.0) {
            let lnz = log(gz);
            log_z = gm + lnz;
            ent = max(0.0, lnz - (gd / gz));
        }
        topk_out[out_base + 128u] = bitcast<u32>(gm);
        topk_out[out_base + 129u] = bitcast<u32>(log_z);
        topk_out[out_base + 130u] = bitcast<u32>(ent);
        topk_out[out_base + 131u] = bitcast<u32>(sh_inv[0]);
        choices[out_tok * 2u + 0u] = sh_i[0];
        choices[out_tok * 2u + 1u] = sh_inv[0];
    }
}
`

const recurrentMoEVocabGatherSelectedWGSL = recurrentMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: RecurrentMoEUniforms;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read> sel_ids: array<i32>;
@group(0) @binding(3) var<storage, read> sel_counts: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_vals: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn recurrentMoE_vocab_gather_selected(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
    let j = lid.x;
    let slot = u.c + wgid.x;
    let cnt = sel_counts[slot];
    if (j >= cnt || j >= u.b) { return; }
    let id = sel_ids[slot * u.b + j];
    let neg_inf = bitcast<f32>(0xff800000u);
    out_vals[slot * u.b + j] = select(neg_inf, logits[wgid.x * u.a + u32(id)], id >= 0 && u32(id) < u.a);
}
`

const recurrentMoELoRADownUpBF16WGSL = recurrentMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: RecurrentMoEUniforms;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read> tok_gate: array<f32>;
@group(0) @binding(3) var<storage, read> adapter_buf: array<u32>;
@group(0) @binding(4) var<storage, read_write> mid_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_buf: array<f32>;

var<workgroup> sh_red: array<f32, 128>;

// Unified 5.31 MiB Path A BF16 Multi-LoRA pass: u.e == 0 runs down (A @ x * scale * gate -> mid),
// u.e == 1 runs up (out += B @ mid).
@compute @workgroup_size(128, 1, 1)
fn recurrent_moe_lora_down_up_bf16(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
    let tid = lid.x;
    let desc_base = u.a * 4u;
    let a_word_off = adapter_buf[desc_base + 0u];
    let b_word_off = adapter_buf[desc_base + 1u];
    let scale = bitcast<f32>(adapter_buf[desc_base + 2u]);
    let rank = adapter_buf[desc_base + 3u];
    let valid_adapter = (rank > 0u) && (a_word_off != 0u) && (b_word_off != 0u) && (scale != 0.0);

    if (u.e == 0u) {
        let r = wgid.x;
        let active_r = valid_adapter && (r < rank);
        var acc: f32 = 0.0;
        if (active_r) {
            let words_per_row = u.b >> 1u;
            let row_off = a_word_off + r * words_per_row;
            let x_off = u.c * u.b;
            for (var w = tid; w < words_per_row; w = w + 128u) {
                let bw = adapter_buf[row_off + w];
                acc = acc + q4_bf16_lo(bw) * x_buf[x_off + (w << 1u)] + q4_bf16_hi(bw) * x_buf[x_off + (w << 1u) + 1u];
            }
        }
        sh_red[tid] = acc;
        workgroupBarrier();
        for (var s = 64u; s > 0u; s = s >> 1u) { if (tid < s) { sh_red[tid] = sh_red[tid] + sh_red[tid + s]; } workgroupBarrier(); }
        if (active_r && tid == 0u) {
            let gate = select(1.0, tok_gate[u.c], u.d != 0u);
            mid_buf[u.c * 16u + r] = sh_red[0] * (scale * gate);
        }
        return;
    }

    if (valid_adapter && tid < rank) {
        sh_red[tid] = mid_buf[u.c * 16u + tid];
    }
    workgroupBarrier();
    let o = wgid.x * 128u + tid;
    if (!valid_adapter || o >= u.b) { return; }
    let words_per_row = u.b >> 1u;
    let w_idx = o >> 1u;
    let hi = (o & 1u) != 0u;
    var acc: f32 = 0.0;
    for (var r = 0u; r < rank; r = r + 1u) {
        let bw = adapter_buf[b_word_off + r * words_per_row + w_idx];
        acc = acc + select(q4_bf16_lo(bw), q4_bf16_hi(bw), hi) * sh_red[r];
    }
    out_buf[u.c * u.b + o] = out_buf[u.c * u.b + o] + acc;
}
`
