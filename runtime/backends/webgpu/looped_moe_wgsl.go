package webgpu

import (
	"crypto/sha256"
	"encoding/hex"
)

// LoopedMoEUniformBytes is uniform size.
const LoopedMoEUniformBytes = 96

// LoopedMoEBindingSpec describes one shader binding.
type LoopedMoEBindingSpec struct {
	Binding uint32
	Name    string
	Kind    string
}

// LoopedMoEWGSLShader describes one compute shader.
type LoopedMoEWGSLShader struct {
	Stage         string
	Entry         string
	Source        string
	WorkgroupSize [3]uint32
	Bindings      []LoopedMoEBindingSpec
}

// SourceHash returns source SHA-256 hex.
func (s LoopedMoEWGSLShader) SourceHash() string {
	sum := sha256.Sum256([]byte(s.Source))
	return hex.EncodeToString(sum[:])
}

// LoopedMoEWGSLShaders returns all eight shaders.
func LoopedMoEWGSLShaders() []LoopedMoEWGSLShader {
	return []LoopedMoEWGSLShader{
		{
			Stage: "rmsnorm", Entry: "loopedMoE_rmsnorm", Source: loopedMoERMSNormWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []LoopedMoEBindingSpec{
				{0, "u", "uniform"}, {1, "x_buf", "storage_read"},
				{2, "weight", "storage_read"}, {3, "out_buf", "storage_read_write"},
			},
		},
		{
			Stage: "block_attnres", Entry: "loopedMoE_block_attnres", Source: loopedMoEBlockAttnResWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []LoopedMoEBindingSpec{
				{0, "u", "uniform"}, {1, "states", "storage_read"},
				{2, "block_weights", "storage_read"}, {3, "out_buf", "storage_read_write"},
			},
		},
		{
			Stage: "q4_matvec_add", Entry: "loopedMoE_q4_matvec_add", Source: loopedMoEQ4MatVecAddWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []LoopedMoEBindingSpec{
				{0, "u", "uniform"}, {1, "weight", "storage_read"}, {2, "scales", "storage_read"},
				{3, "x_buf", "storage_read"}, {4, "out_buf", "storage_read_write"},
			},
		},
		{
			Stage: "softcap_swiglu", Entry: "loopedMoE_softcap_swiglu", Source: loopedMoESoftcapSwiGLUWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []LoopedMoEBindingSpec{
				{0, "u", "uniform"}, {1, "gate_up", "storage_read"}, {2, "out_buf", "storage_read_write"},
			},
		},
		{
			Stage: "short_conv", Entry: "loopedMoE_short_conv", Source: loopedMoEShortConvWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []LoopedMoEBindingSpec{
				{0, "u", "uniform"}, {1, "x_buf", "storage_read"}, {2, "conv_w", "storage_read"},
				{3, "bias", "storage_read"}, {4, "out_buf", "storage_read_write"},
			},
		},
		{
			Stage: "ring_kv_attention", Entry: "loopedMoE_ring_kv_attention", Source: loopedMoERingKVAttentionWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []LoopedMoEBindingSpec{
				{0, "u", "uniform"}, {1, "q_buf", "storage_read"}, {2, "k_new", "storage_read"},
				{3, "v_new", "storage_read"}, {4, "k_cache", "storage_read_write"},
				{5, "v_cache", "storage_read_write"}, {6, "attn_out", "storage_read_write"},
			},
		},
		{
			Stage: "lora_apply", Entry: "loopedMoE_lora_apply", Source: loopedMoELoRAApplyWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []LoopedMoEBindingSpec{
				{0, "u", "uniform"}, {1, "x_buf", "storage_read"}, {2, "a_buf", "storage_read"},
				{3, "b_buf", "storage_read"}, {4, "out_buf", "storage_read_write"},
			},
		},
		{
			Stage: "adamw_update", Entry: "loopedMoE_adamw_update", Source: loopedMoEAdamWUpdateWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []LoopedMoEBindingSpec{
				{0, "u", "uniform"}, {1, "param_buf", "storage_read_write"}, {2, "grad_buf", "storage_read"},
				{3, "m_buf", "storage_read_write"}, {4, "v_buf", "storage_read_write"},
			},
		},
	}
}

// LoopedMoEWGSLShaderByEntry finds shader by entry.
func LoopedMoEWGSLShaderByEntry(entry string) (LoopedMoEWGSLShader, bool) {
	for _, s := range LoopedMoEWGSLShaders() {
		if s.Entry == entry {
			return s, true
		}
	}
	return LoopedMoEWGSLShader{}, false
}

// Uniform word map (all u32, little-endian on host):
// hidden, expert_width, heads, kv_heads, head_dim, top_k, conv_kernel,
// ring_slots, pos, batch, seq_len, num_blocks, out_dim, in_dim, numel,
// lora_rank, step, flags, softcap_bits, aux_bits, lr_bits, wd_bits,
// beta1_bits, beta2_bits. aux_bits is eps for rmsnorm/adamw and scale
// for lora_apply; hosts set it per dispatch.
const loopedMoEUniformHeaderWGSL = `
struct LoopedMoEUniforms {
    hidden: u32,
    expert_width: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    top_k: u32,
    conv_kernel: u32,
    ring_slots: u32,
    pos: u32,
    batch: u32,
    seq_len: u32,
    num_blocks: u32,
    out_dim: u32,
    in_dim: u32,
    numel: u32,
    lora_rank: u32,
    step: u32,
    flags: u32,
    softcap_bits: u32,
    aux_bits: u32,
    lr_bits: u32,
    wd_bits: u32,
    beta1_bits: u32,
    beta2_bits: u32,
};

fn silu(x: f32) -> f32 {
    return x / (1.0 + exp(-x));
}

fn apply_softcap(x: f32, cap: f32) -> f32 {
    if (cap <= 0.0) { return x; }
    return tanh(x / cap) * cap;
}

fn is_finite(x: f32) -> bool {
    let bits = bitcast<u32>(x);
    return (bits & 0x7f800000u) != 0x7f800000u;
}
`

const loopedMoERMSNormWGSL = loopedMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: LoopedMoEUniforms;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;

var<workgroup> red: array<f32, 128>;
var<workgroup> inv_rms: f32;

@compute @workgroup_size(128, 1, 1)
fn loopedMoE_rmsnorm(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
    let tid = lid.x;
    let row = wgid.x;
    if (u.hidden == 0u) { return; }
    var sq: f32 = 0.0;
    for (var idx = tid; idx < u.hidden; idx = idx + 128u) {
        let v = x_buf[row * u.hidden + idx];
        sq = sq + v * v;
    }
    red[tid] = sq;
    workgroupBarrier();
    for (var s = 64u; s > 0u; s = s >> 1u) {
        if (tid < s) { red[tid] = red[tid] + red[tid + s]; }
        workgroupBarrier();
    }
    if (tid == 0u) {
        let eps = bitcast<f32>(u.aux_bits);
        inv_rms = inverseSqrt(red[0] / f32(u.hidden) + eps);
    }
    workgroupBarrier();
    let sc = inv_rms;
    for (var idx = tid; idx < u.hidden; idx = idx + 128u) {
        out_buf[row * u.hidden + idx] = (x_buf[row * u.hidden + idx] * sc) * weight[idx];
    }
}
`

const loopedMoEBlockAttnResWGSL = loopedMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: LoopedMoEUniforms;
@group(0) @binding(1) var<storage, read> states: array<f32>;
@group(0) @binding(2) var<storage, read> block_weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;

@compute @workgroup_size(128, 1, 1)
fn loopedMoE_block_attnres(@builtin(global_invocation_id) gid: vec3<u32>) {
    let h = gid.x;
    let tok = gid.y;
    if (h >= u.hidden || u.num_blocks == 0u) { return; }
    let blocks = u.num_blocks;
    var wmax: f32 = -3.4028235e38;
    for (var b = 0u; b < blocks; b = b + 1u) {
        wmax = max(wmax, block_weights[tok * blocks + b]);
    }
    var denom: f32 = 0.0;
    for (var b = 0u; b < blocks; b = b + 1u) {
        denom = denom + exp(block_weights[tok * blocks + b] - wmax);
    }
    var acc: f32 = 0.0;
    for (var b = 0u; b < blocks; b = b + 1u) {
        let w = exp(block_weights[tok * blocks + b] - wmax) / denom;
        acc = acc + w * states[(tok * blocks + b) * u.hidden + h];
    }
    out_buf[tok * u.hidden + h] = acc;
}
`

const loopedMoEQ4MatVecAddWGSL = loopedMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: LoopedMoEUniforms;
@group(0) @binding(1) var<storage, read> weight: array<u32>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read> x_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;

@compute @workgroup_size(128, 1, 1)
fn loopedMoE_q4_matvec_add(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    let tok = gid.y;
    if (row >= u.out_dim || u.in_dim == 0u) { return; }
    let packed_per_row = u.in_dim / 8u;
    if (packed_per_row == 0u) { return; }
    var acc: f32 = 0.0;
    for (var p = 0u; p < packed_per_row; p = p + 1u) {
        let word = weight[row * packed_per_row + p];
        for (var j = 0u; j < 8u; j = j + 1u) {
            let k = p * 8u + j;
            if (k >= u.in_dim) { break; }
            let nib = (word >> (j * 8u)) & 0xfu;
            let w = (f32(nib) - 8.0) * scales[row];
            acc = acc + w * x_buf[tok * u.in_dim + k];
        }
    }
    let out_idx = tok * u.out_dim + row;
    out_buf[out_idx] = out_buf[out_idx] + acc;
}
`

const loopedMoESoftcapSwiGLUWGSL = loopedMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: LoopedMoEUniforms;
@group(0) @binding(1) var<storage, read> gate_up: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<f32>;

@compute @workgroup_size(128, 1, 1)
fn loopedMoE_softcap_swiglu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let route = gid.y;
    if (i >= u.expert_width) { return; }
    let base = route * 2u * u.expert_width;
    let cap = bitcast<f32>(u.softcap_bits);
    let g = apply_softcap(gate_up[base + i], cap);
    let up = gate_up[base + u.expert_width + i];
    out_buf[route * u.expert_width + i] = silu(g) * up;
}
`

const loopedMoEShortConvWGSL = loopedMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: LoopedMoEUniforms;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read> conv_w: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;

@compute @workgroup_size(128, 1, 1)
fn loopedMoE_short_conv(@builtin(global_invocation_id) gid: vec3<u32>) {
    let channel = gid.x;
    if (channel >= u.hidden || u.seq_len == 0u || u.conv_kernel == 0u) { return; }
    let pos = gid.y % u.seq_len;
    let tok = gid.y / u.seq_len;
    var acc: f32 = bias[channel];
    for (var t = 0u; t < u.conv_kernel; t = t + 1u) {
        let lag = u.conv_kernel - 1u - t;
        if (pos >= lag) {
            let src = pos - lag;
            acc = acc + x_buf[(tok * u.seq_len + src) * u.hidden + channel] * conv_w[channel * u.conv_kernel + t];
        }
    }
    out_buf[(tok * u.seq_len + pos) * u.hidden + channel] = acc;
}
`

const loopedMoERingKVAttentionWGSL = loopedMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: LoopedMoEUniforms;
@group(0) @binding(1) var<storage, read> q_buf: array<f32>;
@group(0) @binding(2) var<storage, read> k_new: array<f32>;
@group(0) @binding(3) var<storage, read> v_new: array<f32>;
@group(0) @binding(4) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(5) var<storage, read_write> v_cache: array<f32>;
@group(0) @binding(6) var<storage, read_write> attn_out: array<f32>;

var<workgroup> red: array<f32, 128>;
var<workgroup> score_sh: f32;

@compute @workgroup_size(128, 1, 1)
fn loopedMoE_ring_kv_attention(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
    let tid = lid.x;
    if (u.heads == 0u || u.kv_heads == 0u || u.head_dim == 0u || u.ring_slots == 0u) { return; }
    let tok = wgid.x / u.heads;
    let head = wgid.x % u.heads;
    let head_group = u.heads / u.kv_heads;
    let kv_head = head / head_group;
    let layer_base = (tok * u.kv_heads + kv_head) * u.ring_slots * u.head_dim;
    let slot = u.pos % u.ring_slots;
    if (tid < u.head_dim) {
        let src = (tok * u.kv_heads + kv_head) * u.head_dim + tid;
        k_cache[layer_base + slot * u.head_dim + tid] = k_new[src];
        v_cache[layer_base + slot * u.head_dim + tid] = v_new[src];
    }
    workgroupBarrier();
    let q_base = (tok * u.heads + head) * u.head_dim;
    let qval = select(0.0, q_buf[q_base + tid], tid < u.head_dim);
    let scale = inverseSqrt(f32(u.head_dim));
    let cap = bitcast<f32>(u.softcap_bits);
    let valid = min(u.seq_len, u.ring_slots);
    var m: f32 = -3.4028235e38;
    var l: f32 = 0.0;
    var acc: f32 = 0.0;
    for (var s = 0u; s < valid; s = s + 1u) {
        let kval = select(0.0, k_cache[layer_base + s * u.head_dim + tid], tid < u.head_dim);
        red[tid] = qval * kval;
        workgroupBarrier();
        for (var step = 64u; step > 0u; step = step >> 1u) {
            if (tid < step) { red[tid] = red[tid] + red[tid + step]; }
            workgroupBarrier();
        }
        if (tid == 0u) { score_sh = apply_softcap(red[0] * scale, cap); }
        workgroupBarrier();
        let score = score_sh;
        let new_m = max(m, score);
        let corr = select(0.0, exp(m - new_m), l > 0.0);
        let p = exp(score - new_m);
        let vval = select(0.0, v_cache[layer_base + s * u.head_dim + tid], tid < u.head_dim);
        acc = acc * corr + p * vval;
        l = l * corr + p;
        m = new_m;
    }
    if (tid < u.head_dim) {
        let denom = select(1.0, l, l > 0.0);
        attn_out[q_base + tid] = acc / denom;
    }
}
`

const loopedMoELoRAApplyWGSL = loopedMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: LoopedMoEUniforms;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read> a_buf: array<f32>;
@group(0) @binding(3) var<storage, read> b_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;

@compute @workgroup_size(128, 1, 1)
fn loopedMoE_lora_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    let tok = gid.y;
    if (row >= u.out_dim || u.lora_rank == 0u) { return; }
    var acc: f32 = 0.0;
    for (var r = 0u; r < u.lora_rank; r = r + 1u) {
        var down: f32 = 0.0;
        for (var i = 0u; i < u.in_dim; i = i + 1u) {
            down = down + a_buf[r * u.in_dim + i] * x_buf[tok * u.in_dim + i];
        }
        acc = acc + b_buf[row * u.lora_rank + r] * down;
    }
    let raw_scale = bitcast<f32>(u.aux_bits);
    let scale = select(1.0, raw_scale, raw_scale != 0.0);
    let out_idx = tok * u.out_dim + row;
    out_buf[out_idx] = out_buf[out_idx] + acc * scale;
}
`

const loopedMoEAdamWUpdateWGSL = loopedMoEUniformHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: LoopedMoEUniforms;
@group(0) @binding(1) var<storage, read_write> param_buf: array<f32>;
@group(0) @binding(2) var<storage, read> grad_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> m_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> v_buf: array<f32>;

@compute @workgroup_size(128, 1, 1)
fn loopedMoE_adamw_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.numel) { return; }
    let g = grad_buf[i];
    if (!is_finite(g)) { return; }
    let b1 = bitcast<f32>(u.beta1_bits);
    let b2 = bitcast<f32>(u.beta2_bits);
    let lr = bitcast<f32>(u.lr_bits);
    let wd = bitcast<f32>(u.wd_bits);
    let eps = bitcast<f32>(u.aux_bits);
    let m_new = b1 * m_buf[i] + (1.0 - b1) * g;
    let v_new = b2 * v_buf[i] + (1.0 - b2) * g * g;
    m_buf[i] = m_new;
    v_buf[i] = v_new;
    let step = f32(max(u.step, 1u));
    let mhat = m_new / (1.0 - pow(b1, step));
    let vhat = v_new / (1.0 - pow(b2, step));
    let p = param_buf[i];
    param_buf[i] = p - lr * (mhat / (sqrt(vhat) + eps) + wd * p);
}
`
