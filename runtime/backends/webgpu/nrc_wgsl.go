package webgpu

import (
	eosartifact "m31labs.dev/eos/artifact/eos"
)

const (
	// NRCUniformBytes is the exact byte size of struct NRCUniforms (32 x 4 = 128 bytes).
	NRCUniformBytes = 128
	// NRCQueryStrideFloats is the per-query float32 record stride (16 floats = 64 bytes):
	//   [0..2]  pos (xyz)
	//   [3]     roughness
	//   [4..6]  viewDir (xyz)
	//   [7]     validFlag (> 0.5 evaluates NRC; <= 0.5 writes zero sky/miss)
	//   [8..10] normal (xyz)
	//   [11]    pad
	//   [12..14] albedo (rgb)
	//   [15]    pad
	NRCQueryStrideFloats uint32 = 16
	// NRCTrainActStrideFloats is the per-sample activation scratch stride (48 + 4*64 = 304).
	NRCTrainActStrideFloats uint32 = 304
	// NRCTrainDeltaStrideFloats is the per-sample backprop delta scratch stride (4*64 + 3 = 259).
	NRCTrainDeltaStrideFloats uint32 = 259
)

// NRCWGSLKernels returns all 3 WebGPU compute shaders for Eos's Tiny Neural
// Radiance Cache: zero-readback batched radiance query plus lock-free online
// backpropagation and Adam parameter updates.
// All shaders target strict baseline WebGPU (@workgroup_size(64, 1, 1), <= 5
// storage buffers, <= 16 KiB workgroup storage, no WGSL extensions).
func NRCWGSLKernels() []BuiltinKernel {
	return []BuiltinKernel{
		{
			StepKind:      eosartifact.StepKind("nrc_query_radiance"),
			Entry:         "nrc_query_radiance",
			Source:        nrcQueryRadianceWGSL,
			WorkgroupSize: [3]int{64, 1, 1},
			Grid:          "1d",
		},
		{
			StepKind:      eosartifact.StepKind("nrc_train_forward_backward"),
			Entry:         "nrc_train_forward_backward",
			Source:        nrcTrainForwardBackwardWGSL,
			WorkgroupSize: [3]int{64, 1, 1},
			Grid:          "1d",
		},
		{
			StepKind:      eosartifact.StepKind("nrc_train_adam_update"),
			Entry:         "nrc_train_adam_update",
			Source:        nrcTrainAdamUpdateWGSL,
			WorkgroupSize: [3]int{64, 1, 1},
			Grid:          "1d",
		},
	}
}

// NRCWGSLKernelByEntry looks up an NRC WGSL kernel by entry point name.
func NRCWGSLKernelByEntry(entry string) (BuiltinKernel, bool) {
	for _, k := range NRCWGSLKernels() {
		if k.Entry == entry {
			return k, true
		}
	}
	return BuiltinKernel{}, false
}

const nrcCommonHeaderWGSL = `/* wgsl */
struct NRCUniforms {
  num_queries: u32,
  num_train: u32,
  hidden_dim: u32,
  num_layers: u32,
  freq_bands: u32,
  input_dim: u32,
  query_stride: u32,
  out_stride: u32,
  act_mode: u32,
  out_act_mode: u32,
  param_count: u32,
  pad0: u32,
  lr: f32,
  grad_clip: f32,
  beta1: f32,
  beta2: f32,
  bias_corr1: f32,
  bias_corr2: f32,
  adam_eps: f32,
  pad1: u32,
  off_w0: u32,
  off_b0: u32,
  off_w1: u32,
  off_b1: u32,
  off_w2: u32,
  off_b2: u32,
  off_w3: u32,
  off_b3: u32,
  off_out_w: u32,
  off_out_b: u32,
  pad2: u32,
  pad3: u32,
}

fn nrc_hidden_act(x: f32, mode: u32) -> f32 {
  if (mode == 0u) {
    return max(x, 0.0);
  }
  let x3 = x * x * x;
  let inner = clamp(0.7978845608 * (x + 0.044715 * x3), -15.0, 15.0);
  return 0.5 * x * (1.0 + tanh(inner));
}

fn nrc_hidden_act_deriv(x: f32, mode: u32) -> f32 {
  if (mode == 0u) {
    return select(0.0, 1.0, x > 0.0);
  }
  let c = 0.7978845608;
  let k = 0.044715;
  let inner = c * (x + k * x * x * x);
  if (inner > 15.0) {
    return 1.0;
  }
  if (inner < -15.0) {
    return 0.0;
  }
  let th = tanh(inner);
  let sech2 = 1.0 - th * th;
  let du = c * (1.0 + 3.0 * k * x * x);
  return 0.5 * (1.0 + th) + 0.5 * x * sech2 * du;
}

fn nrc_softplus(x: f32) -> f32 {
  if (x > 20.0) {
    return x;
  }
  if (x < -20.0) {
    return exp(x);
  }
  return log(1.0 + exp(x));
}

fn nrc_sigmoid(x: f32) -> f32 {
  let xc = clamp(x, -20.0, 20.0);
  return 1.0 / (1.0 + exp(-xc));
}

fn nrc_out_act(x: f32, mode: u32) -> f32 {
  if (mode == 1u) {
    return max(x, 0.0);
  }
  return nrc_softplus(x);
}

fn nrc_out_act_deriv(x: f32, mode: u32) -> f32 {
  if (mode == 1u) {
    return select(0.0, 1.0, x > 0.0);
  }
  return nrc_sigmoid(x);
}

fn nrc_safe_norm3(v: vec3<f32>) -> vec3<f32> {
  let l2 = dot(v, v);
  if (l2 < 1e-12) {
    return vec3<f32>(0.0, 0.0, 1.0);
  }
  return v * inverseSqrt(l2);
}

fn nrc_layer_w_off(u: NRCUniforms, l: u32) -> u32 {
  if (l == 0u) { return u.off_w0; }
  if (l == 1u) { return u.off_w1; }
  if (l == 2u) { return u.off_w2; }
  return u.off_w3;
}

fn nrc_layer_b_off(u: NRCUniforms, l: u32) -> u32 {
  if (l == 0u) { return u.off_b0; }
  if (l == 1u) { return u.off_b1; }
  if (l == 2u) { return u.off_b2; }
  return u.off_b3;
}
`

const nrcQueryRadianceWGSL = nrcCommonHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: NRCUniforms;
@group(0) @binding(1) var<storage, read> queries: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_radiance: array<f32>;

// Cooperative weight strip cache: 16 output rows x 64 input cols (4,096 B) + 64 biases (256 B).
var<workgroup> w_strip: array<f32, 1024>;
var<workgroup> b_strip: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn nrc_query_radiance(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let q = gid.x;
  let tid = lid.x;
  let is_active = q < u.num_queries;
  let h = min(u.hidden_dim, 64u);
  let in_dim = min(u.input_dim, 48u);

  var feat: array<f32, 48>;
  var valid = false;

  if (is_active) {
    let base = q * u.query_stride;
    valid = queries[base + 7u] > 0.5;
    if (valid) {
      let pos = vec3<f32>(queries[base + 0u], queries[base + 1u], queries[base + 2u]);
      let rough = clamp(queries[base + 3u], 0.0, 1.0);
      let vdir = nrc_safe_norm3(vec3<f32>(queries[base + 4u], queries[base + 5u], queries[base + 6u]));
      let nrm = nrc_safe_norm3(vec3<f32>(queries[base + 8u], queries[base + 9u], queries[base + 10u]));
      let alb = max(vec3<f32>(queries[base + 12u], queries[base + 13u], queries[base + 14u]), vec3<f32>(0.0));

      var idx: u32 = 0u;
      var freq: f32 = 3.141592653589793;
      let bands = min(u.freq_bands, 6u);
      for (var b: u32 = 0u; b < bands; b = b + 1u) {
        let ax = freq * pos.x;
        let ay = freq * pos.y;
        let az = freq * pos.z;
        feat[idx + 0u] = sin(ax);
        feat[idx + 1u] = cos(ax);
        feat[idx + 2u] = sin(ay);
        feat[idx + 3u] = cos(ay);
        feat[idx + 4u] = sin(az);
        feat[idx + 5u] = cos(az);
        idx = idx + 6u;
        freq = freq * 2.0;
      }
      feat[idx + 0u] = vdir.x;
      feat[idx + 1u] = vdir.y;
      feat[idx + 2u] = vdir.z;
      feat[idx + 3u] = nrm.x;
      feat[idx + 4u] = nrm.y;
      feat[idx + 5u] = nrm.z;
      feat[idx + 6u] = rough;
      feat[idx + 7u] = rough * rough;
      feat[idx + 8u] = clamp(dot(nrm, vdir), -1.0, 1.0);
      feat[idx + 9u] = alb.x;
      feat[idx + 10u] = alb.y;
      feat[idx + 11u] = alb.z;
    }
  }

  // Layer 0: in_dim (48) -> h (64)
  var cur: array<f32, 64>;
  var nxt: array<f32, 64>;

  if (tid < h) {
    b_strip[tid] = weights[u.off_b0 + tid];
  }
  workgroupBarrier();

  let num_strips = (h + 15u) / 16u;
  for (var s: u32 = 0u; s < num_strips; s = s + 1u) {
    let row0 = s * 16u;
    let rows = min(16u, h - row0);
    let total = rows * in_dim;
    var wi = tid;
    loop {
      if (wi >= total) {
        break;
      }
      w_strip[wi] = weights[u.off_w0 + row0 * in_dim + wi];
      wi = wi + 64u;
    }
    workgroupBarrier();

    if (is_active && valid) {
      for (var r: u32 = 0u; r < rows; r = r + 1u) {
        let o = row0 + r;
        var acc = b_strip[o];
        let w_row = r * in_dim;
        for (var k: u32 = 0u; k < in_dim; k = k + 1u) {
          acc = acc + w_strip[w_row + k] * feat[k];
        }
        cur[o] = nrc_hidden_act(acc, u.act_mode);
      }
    }
    workgroupBarrier();
  }

  // Hidden layers 1 .. num_layers-1: h -> h
  for (var l: u32 = 1u; l < u.num_layers; l = l + 1u) {
    let w_off = nrc_layer_w_off(u, l);
    let b_off = nrc_layer_b_off(u, l);
    if (tid < h) {
      b_strip[tid] = weights[b_off + tid];
    }
    workgroupBarrier();

    for (var s: u32 = 0u; s < num_strips; s = s + 1u) {
      let row0 = s * 16u;
      let rows = min(16u, h - row0);
      let total = rows * h;
      var wi = tid;
      loop {
        if (wi >= total) {
          break;
        }
        w_strip[wi] = weights[w_off + row0 * h + wi];
        wi = wi + 64u;
      }
      workgroupBarrier();

      if (is_active && valid) {
        for (var r: u32 = 0u; r < rows; r = r + 1u) {
          let o = row0 + r;
          var acc = b_strip[o];
          let w_row = r * h;
          for (var k: u32 = 0u; k < h; k = k + 1u) {
            acc = acc + w_strip[w_row + k] * cur[k];
          }
          nxt[o] = nrc_hidden_act(acc, u.act_mode);
        }
      }
      workgroupBarrier();
    }

    if (is_active && valid) {
      for (var o: u32 = 0u; o < h; o = o + 1u) {
        cur[o] = nxt[o];
      }
    }
  }

  // Output projection: h -> 3 + non-negative HDR activation
  let out_total = 3u * h;
  var oi = tid;
  loop {
    if (oi >= out_total) {
      break;
    }
    w_strip[oi] = weights[u.off_out_w + oi];
    oi = oi + 64u;
  }
  if (tid < 3u) {
    b_strip[tid] = weights[u.off_out_b + tid];
  }
  workgroupBarrier();

  if (!is_active) {
    return;
  }

  let out_base = q * u.out_stride;
  if (!valid) {
    out_radiance[out_base + 0u] = 0.0;
    out_radiance[out_base + 1u] = 0.0;
    out_radiance[out_base + 2u] = 0.0;
    if (u.out_stride >= 4u) {
      out_radiance[out_base + 3u] = 0.0;
    }
    return;
  }

  var r0 = b_strip[0];
  var r1 = b_strip[1];
  var r2 = b_strip[2];
  for (var k: u32 = 0u; k < h; k = k + 1u) {
    let a = cur[k];
    r0 = r0 + w_strip[0u * h + k] * a;
    r1 = r1 + w_strip[1u * h + k] * a;
    r2 = r2 + w_strip[2u * h + k] * a;
  }
  out_radiance[out_base + 0u] = nrc_out_act(r0, u.out_act_mode);
  out_radiance[out_base + 1u] = nrc_out_act(r1, u.out_act_mode);
  out_radiance[out_base + 2u] = nrc_out_act(r2, u.out_act_mode);
  if (u.out_stride >= 4u) {
    out_radiance[out_base + 3u] = 1.0;
  }
}
`

const nrcTrainForwardBackwardWGSL = nrcCommonHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: NRCUniforms;
@group(0) @binding(1) var<storage, read> train_queries: array<f32>;
@group(0) @binding(2) var<storage, read> train_targets: array<f32>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;
@group(0) @binding(4) var<storage, read_write> train_acts: array<f32>;
@group(0) @binding(5) var<storage, read_write> train_deltas: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn nrc_train_forward_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
  let s = gid.x;
  if (s >= u.num_train) {
    return;
  }
  let h = min(u.hidden_dim, 64u);
  let in_dim = min(u.input_dim, 48u);
  let act_base = s * 304u;
  let del_base = s * 259u;

  let q_base = s * u.query_stride;
  let valid = train_queries[q_base + 7u] > 0.5;
  if (!valid) {
    for (var i: u32 = 0u; i < 259u; i = i + 1u) {
      train_deltas[del_base + i] = 0.0;
    }
    return;
  }

  // Encode 48-dim surface hit features into train_acts[act_base + 0..47].
  let pos = vec3<f32>(train_queries[q_base + 0u], train_queries[q_base + 1u], train_queries[q_base + 2u]);
  let rough = clamp(train_queries[q_base + 3u], 0.0, 1.0);
  let vdir = nrc_safe_norm3(vec3<f32>(train_queries[q_base + 4u], train_queries[q_base + 5u], train_queries[q_base + 6u]));
  let nrm = nrc_safe_norm3(vec3<f32>(train_queries[q_base + 8u], train_queries[q_base + 9u], train_queries[q_base + 10u]));
  let alb = max(vec3<f32>(train_queries[q_base + 12u], train_queries[q_base + 13u], train_queries[q_base + 14u]), vec3<f32>(0.0));

  var feat: array<f32, 48>;
  var idx: u32 = 0u;
  var freq: f32 = 3.141592653589793;
  let bands = min(u.freq_bands, 6u);
  for (var b: u32 = 0u; b < bands; b = b + 1u) {
    let ax = freq * pos.x;
    let ay = freq * pos.y;
    let az = freq * pos.z;
    feat[idx + 0u] = sin(ax);
    feat[idx + 1u] = cos(ax);
    feat[idx + 2u] = sin(ay);
    feat[idx + 3u] = cos(ay);
    feat[idx + 4u] = sin(az);
    feat[idx + 5u] = cos(az);
    idx = idx + 6u;
    freq = freq * 2.0;
  }
  feat[idx + 0u] = vdir.x;
  feat[idx + 1u] = vdir.y;
  feat[idx + 2u] = vdir.z;
  feat[idx + 3u] = nrm.x;
  feat[idx + 4u] = nrm.y;
  feat[idx + 5u] = nrm.z;
  feat[idx + 6u] = rough;
  feat[idx + 7u] = rough * rough;
  feat[idx + 8u] = clamp(dot(nrm, vdir), -1.0, 1.0);
  feat[idx + 9u] = alb.x;
  feat[idx + 10u] = alb.y;
  feat[idx + 11u] = alb.z;

  for (var k: u32 = 0u; k < in_dim; k = k + 1u) {
    train_acts[act_base + k] = feat[k];
  }

  // Forward pass caching pre-activations in registers and post-activations in train_acts.
  var pre0: array<f32, 64>;
  var pre1: array<f32, 64>;
  var pre2: array<f32, 64>;
  var pre3: array<f32, 64>;
  var cur: array<f32, 64>;
  var nxt: array<f32, 64>;

  for (var o: u32 = 0u; o < h; o = o + 1u) {
    var acc = weights[u.off_b0 + o];
    let row = u.off_w0 + o * in_dim;
    for (var k: u32 = 0u; k < in_dim; k = k + 1u) {
      acc = acc + weights[row + k] * feat[k];
    }
    pre0[o] = acc;
    let a = nrc_hidden_act(acc, u.act_mode);
    cur[o] = a;
    train_acts[act_base + 48u + o] = a;
  }

  for (var l: u32 = 1u; l < u.num_layers; l = l + 1u) {
    let w_off = nrc_layer_w_off(u, l);
    let b_off = nrc_layer_b_off(u, l);
    let a_off = 48u + l * 64u;
    for (var o: u32 = 0u; o < h; o = o + 1u) {
      var acc = weights[b_off + o];
      let row = w_off + o * h;
      for (var k: u32 = 0u; k < h; k = k + 1u) {
        acc = acc + weights[row + k] * cur[k];
      }
      if (l == 1u) { pre1[o] = acc; }
      else if (l == 2u) { pre2[o] = acc; }
      else { pre3[o] = acc; }
      let a = nrc_hidden_act(acc, u.act_mode);
      nxt[o] = a;
      train_acts[act_base + a_off + o] = a;
    }
    for (var o: u32 = 0u; o < h; o = o + 1u) {
      cur[o] = nxt[o];
    }
  }

  // Output layer forward + MSE gradient d_out[3].
  let inv_scale = 2.0 / max(f32(3u * u.num_train), 1.0);
  let t_base = s * 3u;
  var d_out: array<f32, 3>;
  for (var c: u32 = 0u; c < 3u; c = c + 1u) {
    var acc = weights[u.off_out_b + c];
    let row = u.off_out_w + c * h;
    for (var k: u32 = 0u; k < h; k = k + 1u) {
      acc = acc + weights[row + k] * cur[k];
    }
    let pred = nrc_out_act(acc, u.out_act_mode);
    let tgt = max(train_targets[t_base + c], 0.0);
    let dc = (pred - tgt) * inv_scale * nrc_out_act_deriv(acc, u.out_act_mode);
    d_out[c] = dc;
    train_deltas[del_base + 256u + c] = dc;
  }

  // Backpropagate output delta into last hidden layer.
  var d_cur: array<f32, 64>;
  var d_prev: array<f32, 64>;
  for (var k: u32 = 0u; k < h; k = k + 1u) {
    d_cur[k] = weights[u.off_out_w + 0u * h + k] * d_out[0]
             + weights[u.off_out_w + 1u * h + k] * d_out[1]
             + weights[u.off_out_w + 2u * h + k] * d_out[2];
  }

  // Backpropagate through hidden layers num_layers-1 .. 0.
  var l_i: i32 = i32(u.num_layers) - 1;
  loop {
    if (l_i < 0) {
      break;
    }
    let l = u32(l_i);
    let w_off = nrc_layer_w_off(u, l);
    let d_off = l * 64u;
    if (l > 0u) {
      for (var k: u32 = 0u; k < h; k = k + 1u) {
        d_prev[k] = 0.0;
      }
    }
    for (var o: u32 = 0u; o < h; o = o + 1u) {
      var z: f32 = pre0[o];
      if (l == 1u) { z = pre1[o]; }
      else if (l == 2u) { z = pre2[o]; }
      else if (l == 3u) { z = pre3[o]; }
      let dz = d_cur[o] * nrc_hidden_act_deriv(z, u.act_mode);
      train_deltas[del_base + d_off + o] = dz;
      if (l > 0u) {
        let row = w_off + o * h;
        for (var k: u32 = 0u; k < h; k = k + 1u) {
          d_prev[k] = d_prev[k] + weights[row + k] * dz;
        }
      }
    }
    if (l > 0u) {
      for (var k: u32 = 0u; k < h; k = k + 1u) {
        d_cur[k] = d_prev[k];
      }
    }
    l_i = l_i - 1;
  }
}
`

const nrcTrainAdamUpdateWGSL = nrcCommonHeaderWGSL + `
@group(0) @binding(0) var<uniform> u: NRCUniforms;
@group(0) @binding(1) var<storage, read> train_acts: array<f32>;
@group(0) @binding(2) var<storage, read> train_deltas: array<f32>;
@group(0) @binding(3) var<storage, read_write> weights: array<f32>;
@group(0) @binding(4) var<storage, read_write> adam_m: array<f32>;
@group(0) @binding(5) var<storage, read_write> adam_v: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn nrc_train_adam_update(@builtin(global_invocation_id) gid: vec3<u32>) {
  let p = gid.x;
  if (p >= u.param_count || u.num_train == 0u) {
    return;
  }

  let h = u.hidden_dim;
  let in_dim = u.input_dim;

  // Map flat parameter index p to (is_bias, delta_slot, act_slot).
  var is_bias = false;
  var delta_slot: u32 = 0u;
  var act_slot: u32 = 0u;

  if (p >= u.off_out_b) {
    is_bias = true;
    delta_slot = 256u + (p - u.off_out_b);
  } else if (p >= u.off_out_w) {
    let rel = p - u.off_out_w;
    let out_row = rel / h;
    let in_col = rel - out_row * h;
    delta_slot = 256u + out_row;
    act_slot = 48u + (u.num_layers - 1u) * 64u + in_col;
  } else {
    // Hidden layers 0 .. num_layers-1.
    var matched = false;
    for (var l: u32 = 0u; l < u.num_layers; l = l + 1u) {
      let w_off = nrc_layer_w_off(u, l);
      let b_off = nrc_layer_b_off(u, l);
      let cols = select(h, in_dim, l == 0u);
      let w_end = w_off + h * cols;
      let b_end = b_off + h;
      if (!matched && p >= w_off && p < w_end) {
        let rel = p - w_off;
        let out_row = rel / cols;
        let in_col = rel - out_row * cols;
        delta_slot = l * 64u + out_row;
        act_slot = select(48u + (l - 1u) * 64u + in_col, in_col, l == 0u);
        matched = true;
      } else if (!matched && p >= b_off && p < b_end) {
        is_bias = true;
        delta_slot = l * 64u + (p - b_off);
        matched = true;
      }
    }
  }

  // Lock-free reduction across all online training samples for this single parameter.
  var grad: f32 = 0.0;
  for (var s: u32 = 0u; s < u.num_train; s = s + 1u) {
    let d = train_deltas[s * 259u + delta_slot];
    if (is_bias) {
      grad = grad + d;
    } else {
      grad = grad + d * train_acts[s * 304u + act_slot];
    }
  }

  grad = clamp(grad, -u.grad_clip, u.grad_clip);

  let m = u.beta1 * adam_m[p] + (1.0 - u.beta1) * grad;
  let v = u.beta2 * adam_v[p] + (1.0 - u.beta2) * grad * grad;
  adam_m[p] = m;
  adam_v[p] = v;

  let m_hat = m / max(u.bias_corr1, 1e-6);
  let v_hat = v / max(u.bias_corr2, 1e-6);
  weights[p] = weights[p] - u.lr * m_hat / (sqrt(max(v_hat, 0.0)) + u.adam_eps);
}
`
