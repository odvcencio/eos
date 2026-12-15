package webgpu

import (
	eosartifact "m31labs.dev/eos/artifact/eos"
)

const (
	// DenoiserHiddenChannels matches imagerestore.HiddenChannels (16 feature channels).
	DenoiserHiddenChannels uint32 = 16
	// DenoiserRGBInputChannels is the 3-channel RGB stem width (eos-tiny-denoiser-w4-v1).
	DenoiserRGBInputChannels uint32 = 3
	// DenoiserGBufferInputChannels is the 13-channel temporal G-Buffer stem width
	// (eos-gbuf-denoiser-w4-v1): noisyRGB(3) + albedo(3) + normal(3) + depth(1) + reprojRGB(3).
	DenoiserGBufferInputChannels uint32 = 13

	// Uniform buffer byte sizes for the 4 denoiser WGSL compute shaders (all 16-byte aligned).
	DenoiserStemUniformBytes     = 64
	DenoiserBodyUniformBytes     = 64
	DenoiserHeadUniformBytes     = 64
	DenoiserTemporalUniformBytes = 64

	// Activation mode selectors shared by stem and body WGSL shaders.
	DenoiserActSiLU      uint32 = 0 // exact match to imagerestore eos-tiny-denoiser-w4-v1
	DenoiserActReLU      uint32 = 1
	DenoiserActLeakyReLU uint32 = 2

	// Output clamp mode selectors for eos_denoiser_head_f16.
	DenoiserClampNone uint32 = 0
	DenoiserClampSRGB uint32 = 1 // [0, 1]
	DenoiserClampHDR  uint32 = 2 // [0, +inf)

	// DefaultDenoiserQ4ZeroPoint matches imagerestore / CUDA offset-binary Q4 decoding:
	// signed code in [-7, +7] stored as nibble = code + 8 (0x88 encodes zero).
	DefaultDenoiserQ4ZeroPoint float32 = 8.0
)

// DenoiserWGSLKernels returns all 4 resident WebGPU compute shaders for Eos's
// zero-readback Q4 neural denoiser (supporting both eos-tiny-denoiser-w4-v1 RGB
// and eos-gbuf-denoiser-w4-v1 temporal G-Buffer GI/path-tracer modes).
// All shaders target strict baseline WebGPU (@workgroup_size(8, 8, 1), <= 6
// storage buffers, <= 16 KiB workgroup storage, no WGSL extensions).
func DenoiserWGSLKernels() []BuiltinKernel {
	return []BuiltinKernel{
		{
			StepKind:      eosartifact.StepConv2D,
			Entry:         "eos_denoiser_stem_f16",
			Source:        denoiserStemF16WGSL,
			WorkgroupSize: [3]int{8, 8, 1},
			Grid:          "2d",
		},
		{
			StepKind:      eosartifact.StepConv2D,
			Entry:         "eos_denoiser_body_q4",
			Source:        denoiserBodyQ4WGSL,
			WorkgroupSize: [3]int{8, 8, 1},
			Grid:          "2d",
		},
		{
			StepKind:      eosartifact.StepConv2D,
			Entry:         "eos_denoiser_head_f16",
			Source:        denoiserHeadF16WGSL,
			WorkgroupSize: [3]int{8, 8, 1},
			Grid:          "2d",
		},
		{
			StepKind:      eosartifact.StepKind("temporal_reproject"),
			Entry:         "eos_temporal_reproject",
			Source:        denoiserTemporalReprojectWGSL,
			WorkgroupSize: [3]int{8, 8, 1},
			Grid:          "2d",
		},
	}
}

// DenoiserWGSLKernelByEntry looks up a denoiser WGSL shader by entry point name.
func DenoiserWGSLKernelByEntry(entry string) (BuiltinKernel, bool) {
	for _, k := range DenoiserWGSLKernels() {
		if k.Entry == entry {
			return k, true
		}
	}
	return BuiltinKernel{}, false
}

const denoiserF16HelperWGSL = `
fn f16_bits_to_f32(h: u32) -> f32 {
  let sign = (h & 0x8000u) << 16u;
  let exp = (h >> 10u) & 0x1fu;
  let mant = h & 0x03ffu;
  if (exp == 0u) {
    if (mant == 0u) {
      return bitcast<f32>(sign);
    }
    let v = f32(mant) * 5.960464477539063e-8;
    return select(v, -v, sign != 0u);
  }
  if (exp == 31u) {
    return bitcast<f32>(sign | 0x7f800000u | (mant << 13u));
  }
  let exp32 = (exp + 112u) << 23u;
  return bitcast<f32>(sign | exp32 | (mant << 13u));
}
`

const denoiserActivationWGSL = `
fn apply_act(x: f32, mode: u32) -> f32 {
  if (mode == 1u) {
    return max(x, 0.0);
  }
  if (mode == 2u) {
    return select(0.1 * x, x, x >= 0.0);
  }
  // Mode 0: SiLU (exact match to imagerestore eos-tiny-denoiser-w4-v1).
  let xc = clamp(x, -20.0, 20.0);
  return x / (1.0 + exp(-xc));
}
`

const denoiserStemF16WGSL = `/* wgsl */
struct DenoiserStemUniforms {
  width: u32,
  height: u32,
  in_channels: u32,
  in_pixel_stride: u32,
  gbuf_stride: u32,
  reproj_stride: u32,
  weight_f16_off: u32,
  bias_f16_off: u32,
  act_mode: u32,
  log_hdr: u32,
  input_scale: f32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
  pad3: u32,
  pad4: u32,
}

@group(0) @binding(0) var<uniform> u: DenoiserStemUniforms;
@group(0) @binding(1) var<storage, read> noisy_rgb: array<f32>;
@group(0) @binding(2) var<storage, read> gbuf: array<f32>;
@group(0) @binding(3) var<storage, read> reproj_rgb: array<f32>;
@group(0) @binding(4) var<storage, read> weights_f16: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_feat: array<f32>;

// Shared cache for up to 16 x 13 x 9 = 1,872 unpacked FP16 stem weights (7,488 B) + 16 biases (64 B).
var<workgroup> w_stem: array<f32, 1872>;
var<workgroup> b_stem: array<f32, 16>;
` + denoiserF16HelperWGSL + `
fn load_half_at(idx: u32) -> f32 {
  let word = weights_f16[idx >> 1u];
  let bits = select(word & 0xffffu, word >> 16u, (idx & 1u) != 0u);
  return f16_bits_to_f32(bits);
}

fn prep_rgb(v: f32) -> f32 {
  let s = v * u.input_scale;
  if (u.log_hdr != 0u) {
    return log(1.0 + max(s, 0.0));
  }
  return s;
}
` + denoiserActivationWGSL + `
@compute @workgroup_size(8, 8, 1)
fn eos_denoiser_stem_f16(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tid = lid.y * 8u + lid.x;
  let in_c = min(u.in_channels, 13u);
  let total_w = 16u * in_c * 9u;

  var wi = tid;
  loop {
    if (wi >= total_w) {
      break;
    }
    w_stem[wi] = load_half_at(u.weight_f16_off + wi);
    wi = wi + 64u;
  }
  if (tid < 16u) {
    b_stem[tid] = load_half_at(u.bias_f16_off + tid);
  }
  workgroupBarrier();

  let ox = gid.x;
  let oy = gid.y;
  if (ox >= u.width || oy >= u.height) {
    return;
  }

  var acc: array<f32, 16>;
  for (var oc: u32 = 0u; oc < 16u; oc = oc + 1u) {
    acc[oc] = b_stem[oc];
  }

  let stride_oc = in_c * 9u;
  for (var ky: u32 = 0u; ky < 3u; ky = ky + 1u) {
    let iy = i32(oy) + i32(ky) - 1;
    if (iy < 0 || iy >= i32(u.height)) {
      continue;
    }
    for (var kx: u32 = 0u; kx < 3u; kx = kx + 1u) {
      let ix = i32(ox) + i32(kx) - 1;
      if (ix < 0 || ix >= i32(u.width)) {
        continue;
      }
      let p = u32(iy) * u.width + u32(ix);
      let rgb_base = p * u.in_pixel_stride;
      var pix: array<f32, 13>;
      pix[0] = prep_rgb(noisy_rgb[rgb_base + 0u]);
      pix[1] = prep_rgb(noisy_rgb[rgb_base + 1u]);
      pix[2] = prep_rgb(noisy_rgb[rgb_base + 2u]);

      if (in_c >= 13u) {
        let g_base = p * u.gbuf_stride;
        pix[3] = gbuf[g_base + 0u];
        pix[4] = gbuf[g_base + 1u];
        pix[5] = gbuf[g_base + 2u];
        pix[6] = gbuf[g_base + 3u];
        pix[7] = gbuf[g_base + 4u];
        pix[8] = gbuf[g_base + 5u];
        pix[9] = gbuf[g_base + 6u];
        let r_base = p * u.reproj_stride;
        pix[10] = prep_rgb(reproj_rgb[r_base + 0u]);
        pix[11] = prep_rgb(reproj_rgb[r_base + 1u]);
        pix[12] = prep_rgb(reproj_rgb[r_base + 2u]);
      }

      let k_off = ky * 3u + kx;
      for (var oc: u32 = 0u; oc < 16u; oc = oc + 1u) {
        var sum = acc[oc];
        let oc_base = oc * stride_oc + k_off;
        for (var ic: u32 = 0u; ic < in_c; ic = ic + 1u) {
          sum = sum + pix[ic] * w_stem[oc_base + ic * 9u];
        }
        acc[oc] = sum;
      }
    }
  }

  let out_base = (oy * u.width + ox) * 16u;
  for (var oc: u32 = 0u; oc < 16u; oc = oc + 1u) {
    out_feat[out_base + oc] = apply_act(acc[oc], u.act_mode);
  }
}
`

const denoiserBodyQ4WGSL = `/* wgsl */
struct DenoiserBodyUniforms {
  in_w: u32,
  in_h: u32,
  out_w: u32,
  out_h: u32,
  stride: u32,
  upsample: u32,
  add_skip: u32,
  act_mode: u32,
  weight_q4_off: u32,
  bias_f16_off: u32,
  scale_off: u32,
  q4_zero: f32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
  pad3: u32,
}

@group(0) @binding(0) var<uniform> u: DenoiserBodyUniforms;
@group(0) @binding(1) var<storage, read> in_feat: array<f32>;
@group(0) @binding(2) var<storage, read> skip_feat: array<f32>;
@group(0) @binding(3) var<storage, read> weights_q4: array<u32>;
@group(0) @binding(4) var<storage, read> biases_f16: array<u32>;
@group(0) @binding(5) var<storage, read> scales_f32: array<f32>;
@group(0) @binding(6) var<storage, read_write> out_feat: array<f32>;

// Shared memory budget: 2304*4 + 1600*4 + 16*4 = 15,680 B <= 16,384 B baseline WebGPU limit.
var<workgroup> w_tile: array<f32, 2304>;
var<workgroup> in_tile: array<f32, 1600>;
var<workgroup> b_tile: array<f32, 16>;
` + denoiserF16HelperWGSL + denoiserActivationWGSL + `
@compute @workgroup_size(8, 8, 1)
fn eos_denoiser_body_q4(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let tid = lid.y * 8u + lid.x;

  // Cooperatively unpack all 16 x 16 x 9 = 2,304 offset-binary Q4 weights (36 per thread).
  var wi = tid;
  loop {
    if (wi >= 2304u) {
      break;
    }
    let oc = wi / 144u;
    let word = weights_q4[u.weight_q4_off + (wi >> 3u)];
    let shift = (wi & 7u) * 4u;
    let q = (word >> shift) & 15u;
    w_tile[wi] = (f32(q) - u.q4_zero) * scales_f32[u.scale_off + oc];
    wi = wi + 64u;
  }
  if (tid < 16u) {
    let b_idx = u.bias_f16_off + tid;
    let word = biases_f16[b_idx >> 1u];
    let bits = select(word & 0xffffu, word >> 16u, (b_idx & 1u) != 0u);
    b_tile[tid] = f16_bits_to_f32(bits);
  }

  // For stride-1 non-upsampling convs, cooperatively stage the 10x10x16 halo tile in shared memory.
  let use_in_tile = (u.stride == 1u) && (u.upsample == 0u);
  if (use_in_tile) {
    let tile_x0 = i32(wid.x * 8u) - 1;
    let tile_y0 = i32(wid.y * 8u) - 1;
    var elem = tid;
    loop {
      if (elem >= 1600u) {
        break;
      }
      let pix = elem >> 4u;
      let ch = elem & 15u;
      let ly = i32(pix / 10u);
      let lx = i32(pix % 10u);
      let gx = tile_x0 + lx;
      let gy = tile_y0 + ly;
      var val = 0.0;
      if (gx >= 0 && gx < i32(u.in_w) && gy >= 0 && gy < i32(u.in_h)) {
        val = in_feat[(u32(gy) * u.in_w + u32(gx)) * 16u + ch];
      }
      in_tile[elem] = val;
      elem = elem + 64u;
    }
  }
  workgroupBarrier();

  let ox = gid.x;
  let oy = gid.y;
  if (ox >= u.out_w || oy >= u.out_h) {
    return;
  }

  var acc: array<f32, 16>;
  for (var oc: u32 = 0u; oc < 16u; oc = oc + 1u) {
    acc[oc] = b_tile[oc];
  }

  let bound_w = select(i32(u.in_w), i32(u.out_w), u.upsample != 0u);
  let bound_h = select(i32(u.in_h), i32(u.out_h), u.upsample != 0u);

  for (var ky: u32 = 0u; ky < 3u; ky = ky + 1u) {
    let y = i32(oy * u.stride) + i32(ky) - 1;
    if (!use_in_tile && (y < 0 || y >= bound_h)) {
      continue;
    }
    let iy = select(u32(max(y, 0)), (u32(max(y, 0)) * u.in_h) / max(u.out_h, 1u), u.upsample != 0u);

    for (var kx: u32 = 0u; kx < 3u; kx = kx + 1u) {
      let x = i32(ox * u.stride) + i32(kx) - 1;
      if (!use_in_tile && (x < 0 || x >= bound_w)) {
        continue;
      }
      var pix: array<f32, 16>;
      if (use_in_tile) {
        let t_base = ((lid.y + ky) * 10u + (lid.x + kx)) * 16u;
        for (var ic: u32 = 0u; ic < 16u; ic = ic + 1u) {
          pix[ic] = in_tile[t_base + ic];
        }
      } else {
        let ix = select(u32(max(x, 0)), (u32(max(x, 0)) * u.in_w) / max(u.out_w, 1u), u.upsample != 0u);
        let g_base = (iy * u.in_w + ix) * 16u;
        for (var ic: u32 = 0u; ic < 16u; ic = ic + 1u) {
          pix[ic] = in_feat[g_base + ic];
        }
      }

      let k_off = ky * 3u + kx;
      for (var oc: u32 = 0u; oc < 16u; oc = oc + 1u) {
        var sum = acc[oc];
        let oc_base = oc * 144u + k_off;
        for (var ic: u32 = 0u; ic < 16u; ic = ic + 1u) {
          sum = sum + pix[ic] * w_tile[oc_base + ic * 9u];
        }
        acc[oc] = sum;
      }
    }
  }

  let out_base = (oy * u.out_w + ox) * 16u;
  for (var oc: u32 = 0u; oc < 16u; oc = oc + 1u) {
    var v = apply_act(acc[oc], u.act_mode);
    if (u.add_skip != 0u) {
      v = v + skip_feat[out_base + oc];
    }
    out_feat[out_base + oc] = v;
  }
}
`

const denoiserHeadF16WGSL = `/* wgsl */
struct DenoiserHeadUniforms {
  width: u32,
  height: u32,
  skip_w: u32,
  skip_h: u32,
  use_skip: u32,
  in_pixel_stride: u32,
  out_pixel_stride: u32,
  reproj_stride: u32,
  weight_f16_off: u32,
  bias_f16_off: u32,
  clamp_mode: u32,
  log_hdr: u32,
  strength: f32,
  temporal_alpha: f32,
  input_scale: f32,
  pad0: u32,
}

@group(0) @binding(0) var<uniform> u: DenoiserHeadUniforms;
@group(0) @binding(1) var<storage, read> detail_feat: array<f32>;
@group(0) @binding(2) var<storage, read> skip_feat: array<f32>;
@group(0) @binding(3) var<storage, read> noisy_rgb: array<f32>;
@group(0) @binding(4) var<storage, read> reproj_rgb: array<f32>;
@group(0) @binding(5) var<storage, read> weights_f16: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_hdr: array<f32>;

// Shared cache for 3 x 16 x 9 = 432 unpacked FP16 head weights (1,728 B) + 3 biases (12 B).
var<workgroup> w_head: array<f32, 432>;
var<workgroup> b_head: array<f32, 3>;
` + denoiserF16HelperWGSL + `
fn load_half_at(idx: u32) -> f32 {
  let word = weights_f16[idx >> 1u];
  let bits = select(word & 0xffffu, word >> 16u, (idx & 1u) != 0u);
  return f16_bits_to_f32(bits);
}

@compute @workgroup_size(8, 8, 1)
fn eos_denoiser_head_f16(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tid = lid.y * 8u + lid.x;
  var wi = tid;
  loop {
    if (wi >= 432u) {
      break;
    }
    w_head[wi] = load_half_at(u.weight_f16_off + wi);
    wi = wi + 64u;
  }
  if (tid < 3u) {
    b_head[tid] = load_half_at(u.bias_f16_off + tid);
  }
  workgroupBarrier();

  let ox = gid.x;
  let oy = gid.y;
  if (ox >= u.width || oy >= u.height) {
    return;
  }

  var acc0 = b_head[0];
  var acc1 = b_head[1];
  var acc2 = b_head[2];

  for (var ky: u32 = 0u; ky < 3u; ky = ky + 1u) {
    let iy = i32(oy) + i32(ky) - 1;
    if (iy < 0 || iy >= i32(u.height)) {
      continue;
    }
    let sy = (u32(iy) * u.skip_h) / max(u.height, 1u);
    for (var kx: u32 = 0u; kx < 3u; kx = kx + 1u) {
      let ix = i32(ox) + i32(kx) - 1;
      if (ix < 0 || ix >= i32(u.width)) {
        continue;
      }
      let d_base = (u32(iy) * u.width + u32(ix)) * 16u;
      let sx = (u32(ix) * u.skip_w) / max(u.width, 1u);
      let s_base = (sy * u.skip_w + sx) * 16u;
      let k_off = ky * 3u + kx;
      for (var ic: u32 = 0u; ic < 16u; ic = ic + 1u) {
        var v = detail_feat[d_base + ic];
        if (u.use_skip != 0u) {
          v = v + skip_feat[s_base + ic];
        }
        let w_off = ic * 9u + k_off;
        acc0 = acc0 + v * w_head[0u * 144u + w_off];
        acc1 = acc1 + v * w_head[1u * 144u + w_off];
        acc2 = acc2 + v * w_head[2u * 144u + w_off];
      }
    }
  }

  let p = oy * u.width + ox;
  let in_base = p * u.in_pixel_stride;
  let src = vec3<f32>(
    noisy_rgb[in_base + 0u] * u.input_scale,
    noisy_rgb[in_base + 1u] * u.input_scale,
    noisy_rgb[in_base + 2u] * u.input_scale,
  );
  let delta = vec3<f32>(acc0, acc1, acc2);

  var denoised: vec3<f32>;
  if (u.log_hdr != 0u) {
    let log_in = log(vec3<f32>(1.0) + max(src, vec3<f32>(0.0)));
    denoised = exp(clamp(log_in + delta, vec3<f32>(0.0), vec3<f32>(16.0))) - vec3<f32>(1.0);
  } else {
    denoised = src + delta;
  }

  if (u.clamp_mode == 1u) {
    denoised = clamp(denoised, vec3<f32>(0.0), vec3<f32>(1.0));
  } else if (u.clamp_mode == 2u) {
    denoised = max(denoised, vec3<f32>(0.0));
  }

  var blended = mix(src, denoised, clamp(u.strength, 0.0, 1.0));

  if (u.temporal_alpha > 0.0) {
    let r_base = p * u.reproj_stride;
    let hist = vec3<f32>(reproj_rgb[r_base + 0u], reproj_rgb[r_base + 1u], reproj_rgb[r_base + 2u]);
    let conf = clamp(reproj_rgb[r_base + 3u], 0.0, 1.0);
    let eff_alpha = clamp(u.temporal_alpha * conf, 0.0, 0.95);
    blended = mix(blended, hist, eff_alpha);
  }

  let out_base = p * u.out_pixel_stride;
  out_hdr[out_base + 0u] = blended.x;
  out_hdr[out_base + 1u] = blended.y;
  out_hdr[out_base + 2u] = blended.z;
  if (u.out_pixel_stride >= 4u) {
    out_hdr[out_base + 3u] = 1.0;
  }
}
`

const denoiserTemporalReprojectWGSL = `/* wgsl */
struct DenoiserTemporalUniforms {
  width: u32,
  height: u32,
  in_pixel_stride: u32,
  prev_pixel_stride: u32,
  vel_stride: u32,
  gbuf_stride: u32,
  reproj_stride: u32,
  flags: u32,
  variance_gamma: f32,
  depth_threshold: f32,
  normal_threshold: f32,
  reactive_scale: f32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
  pad3: u32,
}

@group(0) @binding(0) var<uniform> u: DenoiserTemporalUniforms;
@group(0) @binding(1) var<storage, read> curr_noisy: array<f32>;
@group(0) @binding(2) var<storage, read> prev_hdr: array<f32>;
@group(0) @binding(3) var<storage, read> velocity: array<f32>;
@group(0) @binding(4) var<storage, read> curr_gbuf: array<f32>;
@group(0) @binding(5) var<storage, read> prev_gbuf: array<f32>;
@group(0) @binding(6) var<storage, read_write> reproj_out: array<f32>;

// 10x10 neighborhood tile for zero-extra-fetch 3x3 YCoCg variance clamping (1,600 B).
var<workgroup> curr_tile: array<vec3<f32>, 100>;

fn rgb_to_ycocg(c: vec3<f32>) -> vec3<f32> {
  let y  =  0.25 * c.x + 0.50 * c.y + 0.25 * c.z;
  let co =  0.50 * c.x              - 0.50 * c.z;
  let cg = -0.25 * c.x + 0.50 * c.y - 0.25 * c.z;
  return vec3<f32>(y, co, cg);
}

fn ycocg_to_rgb(c: vec3<f32>) -> vec3<f32> {
  let tmp = c.x - c.z;
  return max(vec3<f32>(tmp + c.y, c.x + c.z, tmp - c.y), vec3<f32>(0.0));
}

fn load_prev_rgb(x: u32, y: u32) -> vec3<f32> {
  let cx = min(x, u.width - 1u);
  let cy = min(y, u.height - 1u);
  let base = (cy * u.width + cx) * u.prev_pixel_stride;
  return vec3<f32>(prev_hdr[base + 0u], prev_hdr[base + 1u], prev_hdr[base + 2u]);
}

@compute @workgroup_size(8, 8, 1)
fn eos_temporal_reproject(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let tid = lid.y * 8u + lid.x;
  let tile_x0 = i32(wid.x * 8u) - 1;
  let tile_y0 = i32(wid.y * 8u) - 1;
  let max_x = i32(u.width) - 1;
  let max_y = i32(u.height) - 1;

  var t = tid;
  loop {
    if (t >= 100u) {
      break;
    }
    let ly = i32(t / 10u);
    let lx = i32(t % 10u);
    let gx = u32(clamp(tile_x0 + lx, 0, max_x));
    let gy = u32(clamp(tile_y0 + ly, 0, max_y));
    let base = (gy * u.width + gx) * u.in_pixel_stride;
    curr_tile[t] = vec3<f32>(curr_noisy[base + 0u], curr_noisy[base + 1u], curr_noisy[base + 2u]);
    t = t + 64u;
  }
  workgroupBarrier();

  let ox = gid.x;
  let oy = gid.y;
  if (ox >= u.width || oy >= u.height) {
    return;
  }

  let center_rgb = curr_tile[(lid.y + 1u) * 10u + (lid.x + 1u)];
  let out_base = (oy * u.width + ox) * u.reproj_stride;

  // Compute 3x3 YCoCg mean and standard deviation for variance clamping.
  var m1 = vec3<f32>(0.0);
  var m2 = vec3<f32>(0.0);
  for (var ky: u32 = 0u; ky < 3u; ky = ky + 1u) {
    for (var kx: u32 = 0u; kx < 3u; kx = kx + 1u) {
      let ycc = rgb_to_ycocg(curr_tile[(lid.y + ky) * 10u + (lid.x + kx)]);
      m1 = m1 + ycc;
      m2 = m2 + ycc * ycc;
    }
  }
  let inv9 = 1.0 / 9.0;
  m1 = m1 * inv9;
  m2 = m2 * inv9;
  let sigma = sqrt(max(m2 - m1 * m1, vec3<f32>(0.0)));
  let box_min = m1 - u.variance_gamma * sigma;
  let box_max = m1 + u.variance_gamma * sigma;

  let has_prev = (u.flags & 2u) != 0u;
  if (!has_prev) {
    reproj_out[out_base + 0u] = center_rgb.x;
    reproj_out[out_base + 1u] = center_rgb.y;
    reproj_out[out_base + 2u] = center_rgb.z;
    if (u.reproj_stride >= 4u) {
      reproj_out[out_base + 3u] = 0.0;
    }
    return;
  }

  let p = oy * u.width + ox;
  let v_base = p * u.vel_stride;
  let mv = vec2<f32>(velocity[v_base + 0u], velocity[v_base + 1u]);
  let reactive = clamp(velocity[v_base + 2u] * u.reactive_scale, 0.0, 1.0);

  let dims = vec2<f32>(f32(u.width), f32(u.height));
  let curr_uv = (vec2<f32>(f32(ox) + 0.5, f32(oy) + 0.5)) / dims;
  let prev_uv = curr_uv - mv;

  if (prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0) {
    reproj_out[out_base + 0u] = center_rgb.x;
    reproj_out[out_base + 1u] = center_rgb.y;
    reproj_out[out_base + 2u] = center_rgb.z;
    if (u.reproj_stride >= 4u) {
      reproj_out[out_base + 3u] = 0.0;
    }
    return;
  }

  // Bilinear sample of previous denoised HDR frame.
  let pf = prev_uv * dims - vec2<f32>(0.5, 0.5);
  let x0 = u32(clamp(floor(pf.x), 0.0, f32(u.width - 1u)));
  let y0 = u32(clamp(floor(pf.y), 0.0, f32(u.height - 1u)));
  let x1 = min(x0 + 1u, u.width - 1u);
  let y1 = min(y0 + 1u, u.height - 1u);
  let fx = clamp(pf.x - floor(pf.x), 0.0, 1.0);
  let fy = clamp(pf.y - floor(pf.y), 0.0, 1.0);

  let c00 = load_prev_rgb(x0, y0);
  let c10 = load_prev_rgb(x1, y0);
  let c01 = load_prev_rgb(x0, y1);
  let c11 = load_prev_rgb(x1, y1);
  let hist_rgb = mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);

  // Disocclusion check via G-Buffer depth & normal consistency + reactive cloth mask.
  var conf = 1.0 - reactive;
  if ((u.flags & 1u) != 0u) {
    let nx = u32(clamp(round(pf.x), 0.0, f32(u.width - 1u)));
    let ny = u32(clamp(round(pf.y), 0.0, f32(u.height - 1u)));
    let cg_base = p * u.gbuf_stride;
    let pg_base = (ny * u.width + nx) * u.gbuf_stride;

    let curr_n = vec3<f32>(curr_gbuf[cg_base + 3u], curr_gbuf[cg_base + 4u], curr_gbuf[cg_base + 5u]);
    let prev_n = vec3<f32>(prev_gbuf[pg_base + 3u], prev_gbuf[pg_base + 4u], prev_gbuf[pg_base + 5u]);
    let curr_d = curr_gbuf[cg_base + 6u];
    let prev_d = prev_gbuf[pg_base + 6u];

    let rel_depth = abs(prev_d - curr_d) / max(abs(curr_d), 0.0001);
    let ndot = dot(curr_n, prev_n);
    if (rel_depth > u.depth_threshold || ndot < u.normal_threshold) {
      conf = 0.0;
    }
  }

  let hist_ycc = rgb_to_ycocg(hist_rgb);
  let clamped_rgb = ycocg_to_rgb(clamp(hist_ycc, box_min, box_max));

  reproj_out[out_base + 0u] = clamped_rgb.x;
  reproj_out[out_base + 1u] = clamped_rgb.y;
  reproj_out[out_base + 2u] = clamped_rgb.z;
  if (u.reproj_stride >= 4u) {
    reproj_out[out_base + 3u] = clamp(conf, 0.0, 1.0);
  }
}
`
