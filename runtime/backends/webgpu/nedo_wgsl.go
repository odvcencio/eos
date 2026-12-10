package webgpu

import (
	"crypto/sha256"
	"encoding/hex"
)

const (
	// NeDOUniformBytes is the exact byte size of struct NeDOUniforms (36 x 4 = 144 bytes).
	NeDOUniformBytes = 144
	// NeDORMSMaxWorkgroups caps stage-1 RMS reduction workgroups so stage-2 fits in 1 workgroup of 256 threads.
	NeDORMSMaxWorkgroups uint32 = 256
	// NeDOPoolMaxWorkgroups caps stage-1 v1 mean-pool workgroups per channel.
	NeDOPoolMaxWorkgroups uint32 = 64
	// NeDOScaleStateFloats is the number of f32 slots in caller-owned ScaleState buffer:
	//   [0] = s (s_prev on input, updated to s_new by nedo_scale_finalize)
	//   [1] = rms (written by nedo_rms_finalize)
	//   [2] = log_scale_delta l (written by nedo_scale_finalize)
	//   [3] = s_prev snapshot (written by nedo_scale_finalize)
	NeDOScaleStateFloats uint32 = 4
)

// NeDOBindingSpec documents one @group(0) @binding(N) slot in a NeDO compute shader.
type NeDOBindingSpec struct {
	Binding uint32
	Name    string
	Kind    string // "uniform", "storage_read", "storage_read_write"
}

// NeDOKernel describes one resident WebGPU WGSL compute shader in the NeDO v1 pipeline.
type NeDOKernel struct {
	Stage         string
	Entry         string
	Source        string
	WorkgroupSize [3]uint32
	Bindings      []NeDOBindingSpec
}

// SourceHash returns the SHA-256 hex digest of the WGSL shader source.
func (k NeDOKernel) SourceHash() string {
	sum := sha256.Sum256([]byte(k.Source))
	return hex.EncodeToString(sum[:])
}

// NeDOWGSLKernels returns all 8 production WGSL compute shaders (covering all 5
// stages of NeDO v1) in exact dispatch order. All shaders are parameterized via
// NeDOUniforms so one compiled pipeline set supports both H=32 and H=96 (up to H=128)
// within baseline WebGPU limits (workgroup size <= 256, storage buffers <= 6 per stage).
func NeDOWGSLKernels() []NeDOKernel {
	return []NeDOKernel{
		{
			Stage:         "rms_reduce_part",
			Entry:         "nedo_rms_reduce_part",
			Source:        nedoRMSReducePartWGSL,
			WorkgroupSize: [3]uint32{256, 1, 1},
			Bindings: []NeDOBindingSpec{
				{Binding: 0, Name: "u", Kind: "uniform"},
				{Binding: 1, Name: "grad_curr", Kind: "storage_read"},
				{Binding: 2, Name: "rms_partials", Kind: "storage_read_write"},
			},
		},
		{
			Stage:         "rms_finalize",
			Entry:         "nedo_rms_finalize",
			Source:        nedoRMSFinalizeWGSL,
			WorkgroupSize: [3]uint32{256, 1, 1},
			Bindings: []NeDOBindingSpec{
				{Binding: 0, Name: "u", Kind: "uniform"},
				{Binding: 1, Name: "rms_partials", Kind: "storage_read"},
				{Binding: 2, Name: "scale_state", Kind: "storage_read_write"},
			},
		},
		{
			Stage:         "encode_mlp",
			Entry:         "nedo_encode_mlp",
			Source:        nedoEncodeMLPWGSL,
			WorkgroupSize: [3]uint32{64, 1, 1},
			Bindings: []NeDOBindingSpec{
				{Binding: 0, Name: "u", Kind: "uniform"},
				{Binding: 1, Name: "grad_curr", Kind: "storage_read"},
				{Binding: 2, Name: "grad_hist", Kind: "storage_read"},
				{Binding: 3, Name: "dx_hist", Kind: "storage_read"},
				{Binding: 4, Name: "scale_state", Kind: "storage_read"},
				{Binding: 5, Name: "weights", Kind: "storage_read"},
				{Binding: 6, Name: "v0", Kind: "storage_read_write"},
			},
		},
		{
			Stage:         "csr_agg_ffn",
			Entry:         "nedo_csr_agg_ffn",
			Source:        nedoCSRAggFFNWGSL,
			WorkgroupSize: [3]uint32{64, 1, 1},
			Bindings: []NeDOBindingSpec{
				{Binding: 0, Name: "u", Kind: "uniform"},
				{Binding: 1, Name: "v0", Kind: "storage_read"},
				{Binding: 2, Name: "csr_row_ptr", Kind: "storage_read"},
				{Binding: 3, Name: "csr_col_idx", Kind: "storage_read"},
				{Binding: 4, Name: "weights", Kind: "storage_read"},
				{Binding: 5, Name: "v1", Kind: "storage_read_write"},
			},
		},
		{
			Stage:         "dir_head",
			Entry:         "nedo_dir_head",
			Source:        nedoDirHeadWGSL,
			WorkgroupSize: [3]uint32{64, 1, 1},
			Bindings: []NeDOBindingSpec{
				{Binding: 0, Name: "u", Kind: "uniform"},
				{Binding: 1, Name: "v1", Kind: "storage_read"},
				{Binding: 2, Name: "weights", Kind: "storage_read"},
				{Binding: 3, Name: "dir_out", Kind: "storage_read_write"},
			},
		},
		{
			Stage:         "scale_pool_part",
			Entry:         "nedo_scale_pool_part",
			Source:        nedoScalePoolPartWGSL,
			WorkgroupSize: [3]uint32{256, 1, 1},
			Bindings: []NeDOBindingSpec{
				{Binding: 0, Name: "u", Kind: "uniform"},
				{Binding: 1, Name: "v1", Kind: "storage_read"},
				{Binding: 2, Name: "pool_partials", Kind: "storage_read_write"},
			},
		},
		{
			Stage:         "scale_finalize",
			Entry:         "nedo_scale_finalize",
			Source:        nedoScaleFinalizeWGSL,
			WorkgroupSize: [3]uint32{256, 1, 1},
			Bindings: []NeDOBindingSpec{
				{Binding: 0, Name: "u", Kind: "uniform"},
				{Binding: 1, Name: "pool_partials", Kind: "storage_read"},
				{Binding: 2, Name: "weights", Kind: "storage_read"},
				{Binding: 3, Name: "scale_state", Kind: "storage_read_write"},
			},
		},
		{
			Stage:         "apply_scale",
			Entry:         "nedo_apply_scale",
			Source:        nedoApplyScaleWGSL,
			WorkgroupSize: [3]uint32{256, 1, 1},
			Bindings: []NeDOBindingSpec{
				{Binding: 0, Name: "u", Kind: "uniform"},
				{Binding: 1, Name: "dir_out", Kind: "storage_read"},
				{Binding: 2, Name: "scale_state", Kind: "storage_read"},
				{Binding: 3, Name: "dx_pred", Kind: "storage_read_write"},
			},
		},
	}
}

// NeDOWGSLKernelByEntry looks up a NeDO WGSL kernel by its entry point name.
func NeDOWGSLKernelByEntry(entry string) (NeDOKernel, bool) {
	for _, k := range NeDOWGSLKernels() {
		if k.Entry == entry {
			return k, true
		}
	}
	return NeDOKernel{}, false
}

const nedoUniformStructWGSL = `/* wgsl */
struct NeDOUniforms {
  num_verts: u32,
  latent_dim: u32,
  k_his: u32,
  input_dim: u32,
  rms_num_groups: u32,
  pool_num_groups: u32,
  rms_eps: f32,
  ln_eps: f32,
  max_log_scale_delta: f32,
  scale_min: f32,
  scale_max: f32,
  pad0: u32,
  off_enc_w1: u32,
  off_enc_b1: u32,
  off_enc_w2: u32,
  off_enc_b2: u32,
  off_agg_ln_w: u32,
  off_agg_ln_b: u32,
  off_agg_w1: u32,
  off_agg_b1: u32,
  off_agg_w2: u32,
  off_agg_b2: u32,
  off_dir_ln_w: u32,
  off_dir_ln_b: u32,
  off_dir_w1: u32,
  off_dir_b1: u32,
  off_dir_w2: u32,
  off_dir_b2: u32,
  off_scale_ln_w: u32,
  off_scale_ln_b: u32,
  off_scale_w1: u32,
  off_scale_b1: u32,
  off_scale_w2: u32,
  off_scale_b2: u32,
  pad1: u32,
  pad2: u32,
}
`

const nedoGELUHelperWGSL = `
fn gelu_tanh(x: f32) -> f32 {
  let x3 = x * x * x;
  let inner = clamp(0.7978845608 * (x + 0.044715 * x3), -15.0, 15.0);
  return 0.5 * x * (1.0 + tanh(inner));
}
`

const nedoRMSReducePartWGSL = nedoUniformStructWGSL + `
@group(0) @binding(0) var<uniform> u: NeDOUniforms;
@group(0) @binding(1) var<storage, read> grad_curr: array<f32>;
@group(0) @binding(2) var<storage, read_write> rms_partials: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn nedo_rms_reduce_part(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let total = 3u * u.num_verts;
  let stride_grid = u.rms_num_groups * 256u;
  var acc: f32 = 0.0;
  var idx = gid.x;
  loop {
    if (idx >= total) {
      break;
    }
    let g = grad_curr[idx];
    acc = acc + g * g;
    idx = idx + stride_grid;
  }
  smem[lid.x] = acc;
  workgroupBarrier();

  var step: u32 = 128u;
  loop {
    if (step == 0u) {
      break;
    }
    if (lid.x < step) {
      smem[lid.x] = smem[lid.x] + smem[lid.x + step];
    }
    workgroupBarrier();
    step = step >> 1u;
  }
  if (lid.x == 0u) {
    rms_partials[wid.x] = smem[0];
  }
}
`

const nedoRMSFinalizeWGSL = nedoUniformStructWGSL + `
@group(0) @binding(0) var<uniform> u: NeDOUniforms;
@group(0) @binding(1) var<storage, read> rms_partials: array<f32>;
@group(0) @binding(2) var<storage, read_write> scale_state: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn nedo_rms_finalize(@builtin(local_invocation_id) lid: vec3<u32>) {
  var acc: f32 = 0.0;
  if (lid.x < u.rms_num_groups) {
    acc = rms_partials[lid.x];
  }
  smem[lid.x] = acc;
  workgroupBarrier();

  var step: u32 = 128u;
  loop {
    if (step == 0u) {
      break;
    }
    if (lid.x < step) {
      smem[lid.x] = smem[lid.x] + smem[lid.x + step];
    }
    workgroupBarrier();
    step = step >> 1u;
  }
  if (lid.x == 0u) {
    let denom = max(f32(3u * u.num_verts), 1.0);
    scale_state[1] = sqrt(smem[0] / denom) + u.rms_eps;
  }
}
`

const nedoEncodeMLPWGSL = nedoUniformStructWGSL + nedoGELUHelperWGSL + `
@group(0) @binding(0) var<uniform> u: NeDOUniforms;
@group(0) @binding(1) var<storage, read> grad_curr: array<f32>;
@group(0) @binding(2) var<storage, read> grad_hist: array<f32>;
@group(0) @binding(3) var<storage, read> dx_hist: array<f32>;
@group(0) @binding(4) var<storage, read> scale_state: array<f32>;
@group(0) @binding(5) var<storage, read> weights: array<f32>;
@group(0) @binding(6) var<storage, read_write> v0: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn nedo_encode_mlp(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.num_verts || u.latent_dim > 128u || u.input_dim > 32u) {
    return;
  }

  let s_prev = scale_state[0];
  let rms = scale_state[1];

  var feat: array<f32, 32>;
  let base3 = i * 3u;
  feat[0] = grad_curr[base3 + 0u] / rms;
  feat[1] = grad_curr[base3 + 1u] / rms;
  feat[2] = grad_curr[base3 + 2u] / rms;

  for (var slot: u32 = 0u; slot < u.k_his; slot = slot + 1u) {
    let h_base = (slot * u.num_verts + i) * 3u;
    let g_off = 3u + 3u * slot;
    feat[g_off + 0u] = grad_hist[h_base + 0u] / rms;
    feat[g_off + 1u] = grad_hist[h_base + 1u] / rms;
    feat[g_off + 2u] = grad_hist[h_base + 2u] / rms;

    let dx_off = 3u + 3u * u.k_his + 3u * slot;
    feat[dx_off + 0u] = dx_hist[h_base + 0u] / s_prev;
    feat[dx_off + 1u] = dx_hist[h_base + 1u] / s_prev;
    feat[dx_off + 2u] = dx_hist[h_base + 2u] / s_prev;
  }

  let h = u.latent_dim;
  let f = u.input_dim;
  var h1: array<f32, 128>;
  for (var o: u32 = 0u; o < h; o = o + 1u) {
    var acc = weights[u.off_enc_b1 + o];
    let row = u.off_enc_w1 + o * f;
    for (var k: u32 = 0u; k < f; k = k + 1u) {
      acc = acc + weights[row + k] * feat[k];
    }
    h1[o] = gelu_tanh(acc);
  }

  let v0_base = i * h;
  for (var o: u32 = 0u; o < h; o = o + 1u) {
    var acc = weights[u.off_enc_b2 + o];
    let row = u.off_enc_w2 + o * h;
    for (var k: u32 = 0u; k < h; k = k + 1u) {
      acc = acc + weights[row + k] * h1[k];
    }
    v0[v0_base + o] = acc;
  }
}
`

const nedoCSRAggFFNWGSL = nedoUniformStructWGSL + nedoGELUHelperWGSL + `
@group(0) @binding(0) var<uniform> u: NeDOUniforms;
@group(0) @binding(1) var<storage, read> v0: array<f32>;
@group(0) @binding(2) var<storage, read> csr_row_ptr: array<u32>;
@group(0) @binding(3) var<storage, read> csr_col_idx: array<u32>;
@group(0) @binding(4) var<storage, read> weights: array<f32>;
@group(0) @binding(5) var<storage, read_write> v1: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn nedo_csr_agg_ffn(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.num_verts || u.latent_dim > 128u) {
    return;
  }
  let h = u.latent_dim;
  let h4 = 4u * h;

  var m: array<f32, 128>;
  for (var c: u32 = 0u; c < h; c = c + 1u) {
    m[c] = 0.0;
  }

  let start = csr_row_ptr[i];
  let end = csr_row_ptr[i + 1u];
  let deg = end - start;
  if (deg > 0u) {
    for (var e: u32 = start; e < end; e = e + 1u) {
      let nb_base = csr_col_idx[e] * h;
      for (var c: u32 = 0u; c < h; c = c + 1u) {
        m[c] = m[c] + v0[nb_base + c];
      }
    }
    let inv_deg = 1.0 / f32(deg);
    for (var c: u32 = 0u; c < h; c = c + 1u) {
      m[c] = m[c] * inv_deg;
    }
  }

  // LayerNorm(m, agg.ln.weight, agg.ln.bias, ln_eps)
  var sum: f32 = 0.0;
  for (var c: u32 = 0u; c < h; c = c + 1u) {
    sum = sum + m[c];
  }
  let mean = sum / f32(h);
  var var_sum: f32 = 0.0;
  for (var c: u32 = 0u; c < h; c = c + 1u) {
    let diff = m[c] - mean;
    var_sum = var_sum + diff * diff;
  }
  let inv_std = 1.0 / sqrt(var_sum / f32(h) + u.ln_eps);
  for (var c: u32 = 0u; c < h; c = c + 1u) {
    m[c] = (m[c] - mean) * inv_std * weights[u.off_agg_ln_w + c] + weights[u.off_agg_ln_b + c];
  }

  // Streaming FFN (H -> 4H -> H) keeps per-thread private memory small.
  var out_vec: array<f32, 128>;
  for (var o: u32 = 0u; o < h; o = o + 1u) {
    out_vec[o] = weights[u.off_agg_b2 + o];
  }
  for (var j: u32 = 0u; j < h4; j = j + 1u) {
    var pre = weights[u.off_agg_b1 + j];
    let row1 = u.off_agg_w1 + j * h;
    for (var k: u32 = 0u; k < h; k = k + 1u) {
      pre = pre + weights[row1 + k] * m[k];
    }
    let act = gelu_tanh(pre);
    for (var o: u32 = 0u; o < h; o = o + 1u) {
      out_vec[o] = out_vec[o] + weights[u.off_agg_w2 + o * h4 + j] * act;
    }
  }

  let v_base = i * h;
  for (var o: u32 = 0u; o < h; o = o + 1u) {
    v1[v_base + o] = v0[v_base + o] + out_vec[o];
  }
}
`

const nedoDirHeadWGSL = nedoUniformStructWGSL + nedoGELUHelperWGSL + `
@group(0) @binding(0) var<uniform> u: NeDOUniforms;
@group(0) @binding(1) var<storage, read> v1: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> dir_out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn nedo_dir_head(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.num_verts || u.latent_dim > 128u) {
    return;
  }
  let h = u.latent_dim;
  let v_base = i * h;

  var v: array<f32, 128>;
  var sum: f32 = 0.0;
  for (var c: u32 = 0u; c < h; c = c + 1u) {
    let val = v1[v_base + c];
    v[c] = val;
    sum = sum + val;
  }
  let mean = sum / f32(h);
  var var_sum: f32 = 0.0;
  for (var c: u32 = 0u; c < h; c = c + 1u) {
    let diff = v[c] - mean;
    var_sum = var_sum + diff * diff;
  }
  let inv_std = 1.0 / sqrt(var_sum / f32(h) + u.ln_eps);
  for (var c: u32 = 0u; c < h; c = c + 1u) {
    v[c] = (v[c] - mean) * inv_std * weights[u.off_dir_ln_w + c] + weights[u.off_dir_ln_b + c];
  }

  var d0 = weights[u.off_dir_b2 + 0u];
  var d1 = weights[u.off_dir_b2 + 1u];
  var d2 = weights[u.off_dir_b2 + 2u];
  for (var j: u32 = 0u; j < h; j = j + 1u) {
    var pre = weights[u.off_dir_b1 + j];
    let row1 = u.off_dir_w1 + j * h;
    for (var k: u32 = 0u; k < h; k = k + 1u) {
      pre = pre + weights[row1 + k] * v[k];
    }
    let act = gelu_tanh(pre);
    d0 = d0 + weights[u.off_dir_w2 + 0u * h + j] * act;
    d1 = d1 + weights[u.off_dir_w2 + 1u * h + j] * act;
    d2 = d2 + weights[u.off_dir_w2 + 2u * h + j] * act;
  }

  let out_base = i * 3u;
  dir_out[out_base + 0u] = d0;
  dir_out[out_base + 1u] = d1;
  dir_out[out_base + 2u] = d2;
}
`

const nedoScalePoolPartWGSL = nedoUniformStructWGSL + `
@group(0) @binding(0) var<uniform> u: NeDOUniforms;
@group(0) @binding(1) var<storage, read> v1: array<f32>;
@group(0) @binding(2) var<storage, read_write> pool_partials: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn nedo_scale_pool_part(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let c = wid.y;
  if (c >= u.latent_dim || wid.x >= u.pool_num_groups) {
    return;
  }
  let stride_grid = u.pool_num_groups * 256u;
  var acc: f32 = 0.0;
  var i = wid.x * 256u + lid.x;
  loop {
    if (i >= u.num_verts) {
      break;
    }
    acc = acc + v1[i * u.latent_dim + c];
    i = i + stride_grid;
  }
  smem[lid.x] = acc;
  workgroupBarrier();

  var step: u32 = 128u;
  loop {
    if (step == 0u) {
      break;
    }
    if (lid.x < step) {
      smem[lid.x] = smem[lid.x] + smem[lid.x + step];
    }
    workgroupBarrier();
    step = step >> 1u;
  }
  if (lid.x == 0u) {
    pool_partials[c * u.pool_num_groups + wid.x] = smem[0];
  }
}
`

const nedoScaleFinalizeWGSL = nedoUniformStructWGSL + nedoGELUHelperWGSL + `
@group(0) @binding(0) var<uniform> u: NeDOUniforms;
@group(0) @binding(1) var<storage, read> pool_partials: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> scale_state: array<f32>;

var<workgroup> v_bar: array<f32, 128>;
var<workgroup> reduce_buf: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn nedo_scale_finalize(@builtin(local_invocation_id) lid: vec3<u32>) {
  if (u.latent_dim == 0u || u.latent_dim > 128u) {
    return;
  }
  let h = u.latent_dim;
  let inv_n = 1.0 / max(f32(u.num_verts), 1.0);

  // Step 1: Finish channel mean v_bar[c] = (1/N) * sum_g pool_partials[c, g]
  var ch_val: f32 = 0.0;
  if (lid.x < h) {
    let base = lid.x * u.pool_num_groups;
    var s: f32 = 0.0;
    for (var g: u32 = 0u; g < u.pool_num_groups; g = g + 1u) {
      s = s + pool_partials[base + g];
    }
    ch_val = s * inv_n;
    v_bar[lid.x] = ch_val;
  }
  reduce_buf[lid.x] = ch_val;
  workgroupBarrier();

  // Step 2: Parallel sum for LayerNorm mean
  var step: u32 = 128u;
  loop {
    if (step == 0u) {
      break;
    }
    if (lid.x < step) {
      reduce_buf[lid.x] = reduce_buf[lid.x] + reduce_buf[lid.x + step];
    }
    workgroupBarrier();
    step = step >> 1u;
  }
  let mean = reduce_buf[0] / f32(h);
  workgroupBarrier();

  // Step 3: Parallel sum for LayerNorm variance
  var sq_diff: f32 = 0.0;
  if (lid.x < h) {
    let diff = v_bar[lid.x] - mean;
    sq_diff = diff * diff;
  }
  reduce_buf[lid.x] = sq_diff;
  workgroupBarrier();

  step = 128u;
  loop {
    if (step == 0u) {
      break;
    }
    if (lid.x < step) {
      reduce_buf[lid.x] = reduce_buf[lid.x] + reduce_buf[lid.x + step];
    }
    workgroupBarrier();
    step = step >> 1u;
  }
  let inv_std = 1.0 / sqrt(reduce_buf[0] / f32(h) + u.ln_eps);
  workgroupBarrier();

  // Step 4: Normalize v_bar in-place with scale.ln.weight & scale.ln.bias
  if (lid.x < h) {
    v_bar[lid.x] = (v_bar[lid.x] - mean) * inv_std * weights[u.off_scale_ln_w + lid.x] + weights[u.off_scale_ln_b + lid.x];
  }
  workgroupBarrier();

  // Step 5: Scale MLP (H -> H -> 1): each thread lid.x < H computes hidden neuron lid.x * scale.w2[lid.x]
  var contrib: f32 = 0.0;
  if (lid.x < h) {
    var pre = weights[u.off_scale_b1 + lid.x];
    let row = u.off_scale_w1 + lid.x * h;
    for (var k: u32 = 0u; k < h; k = k + 1u) {
      pre = pre + weights[row + k] * v_bar[k];
    }
    contrib = weights[u.off_scale_w2 + lid.x] * gelu_tanh(pre);
  }
  reduce_buf[lid.x] = contrib;
  workgroupBarrier();

  step = 128u;
  loop {
    if (step == 0u) {
      break;
    }
    if (lid.x < step) {
      reduce_buf[lid.x] = reduce_buf[lid.x] + reduce_buf[lid.x + step];
    }
    workgroupBarrier();
    step = step >> 1u;
  }

  if (lid.x == 0u) {
    let raw_l = weights[u.off_scale_b2] + reduce_buf[0];
    let l = clamp(raw_l, -u.max_log_scale_delta, u.max_log_scale_delta);
    let s_prev = scale_state[0];
    let s_new = clamp(s_prev * exp(l), u.scale_min, u.scale_max);
    scale_state[0] = s_new;
    scale_state[2] = l;
    scale_state[3] = s_prev;
  }
}
`

const nedoApplyScaleWGSL = nedoUniformStructWGSL + `
@group(0) @binding(0) var<uniform> u: NeDOUniforms;
@group(0) @binding(1) var<storage, read> dir_out: array<f32>;
@group(0) @binding(2) var<storage, read> scale_state: array<f32>;
@group(0) @binding(3) var<storage, read_write> dx_pred: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn nedo_apply_scale(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= 3u * u.num_verts) {
    return;
  }
  dx_pred[idx] = scale_state[0] * dir_out[idx];
}
`
