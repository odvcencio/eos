package webgpu

import "encoding/hex"

// FastGEMMWGSLShader describes a tiled register-blocked GEMM or portable NVFP4
// dequantization GEMV compute shader.
type FastGEMMWGSLShader struct {
	Name          string
	Entry         string
	Source        string
	Tier          WGSLTier
	RequiresF16   bool
	WorkgroupSize [3]uint32
}

// SourceHash returns the SHA-256 hex digest of the shader source.
func (s FastGEMMWGSLShader) SourceHash() string {
	sum := cachedWGSLSourceHash(s.Source)
	return hex.EncodeToString(sum[:])
}

// FastGEMMWGSLShaders returns tiled 32×32 register-blocked f32/f16 GEMM WGSL
// kernels and portable NVFP4 (E2M1 + UE4M3 + scale2, exact subnormal pow2(-9))
// dequant GEMV WGSL kernels (baseline and subgroup-accelerated).
func FastGEMMWGSLShaders() []FastGEMMWGSLShader {
	return []FastGEMMWGSLShader{
		{
			Name:          "gemm_tiled_32x32_f32",
			Entry:         "eos_gemm_tiled_32x32_f32",
			Source:        gemmTiled32x32F32WGSL,
			Tier:          WGSLTierBaseline,
			RequiresF16:   false,
			WorkgroupSize: [3]uint32{8, 8, 1},
		},
		{
			Name:          "gemm_tiled_32x32_f16",
			Entry:         "eos_gemm_tiled_32x32_f16",
			Source:        gemmTiled32x32F16WGSL,
			Tier:          WGSLTierBaseline,
			RequiresF16:   true,
			WorkgroupSize: [3]uint32{8, 8, 1},
		},
		{
			Name:          "nvfp4_gemv_baseline",
			Entry:         "eos_nvfp4_gemv",
			Source:        nvfp4GEMVBaselineWGSL,
			Tier:          WGSLTierBaseline,
			RequiresF16:   false,
			WorkgroupSize: [3]uint32{128, 1, 1},
		},
		{
			Name:          "nvfp4_gemv_subgroup",
			Entry:         "eos_nvfp4_gemv_sg",
			Source:        nvfp4GEMVSubgroupWGSL,
			Tier:          WGSLTierSubgroups,
			RequiresF16:   false,
			WorkgroupSize: [3]uint32{128, 1, 1},
		},
	}
}

// SelectFastGEMMWGSLShaders returns the GEMM and NVFP4 GEMV shaders compatible
// with caps.
func SelectFastGEMMWGSLShaders(caps AdapterCapabilities) []FastGEMMWGSLShader {
	tier := SelectWGSLTier(caps)
	out := []FastGEMMWGSLShader{
		{
			Name:          "gemm_tiled_32x32_f32",
			Entry:         "eos_gemm_tiled_32x32_f32",
			Source:        gemmTiled32x32F32WGSL,
			Tier:          WGSLTierBaseline,
			RequiresF16:   false,
			WorkgroupSize: [3]uint32{8, 8, 1},
		},
	}
	if caps.ShaderF16 {
		out = append(out, FastGEMMWGSLShader{
			Name:          "gemm_tiled_32x32_f16",
			Entry:         "eos_gemm_tiled_32x32_f16",
			Source:        gemmTiled32x32F16WGSL,
			Tier:          tier,
			RequiresF16:   true,
			WorkgroupSize: [3]uint32{8, 8, 1},
		})
	}
	if caps.Subgroups {
		out = append(out, FastGEMMWGSLShader{
			Name:          "nvfp4_gemv_subgroup",
			Entry:         "eos_nvfp4_gemv_sg",
			Source:        nvfp4GEMVSubgroupWGSL,
			Tier:          WGSLTierSubgroups,
			RequiresF16:   false,
			WorkgroupSize: [3]uint32{128, 1, 1},
		})
	} else {
		out = append(out, FastGEMMWGSLShader{
			Name:          "nvfp4_gemv_baseline",
			Entry:         "eos_nvfp4_gemv",
			Source:        nvfp4GEMVBaselineWGSL,
			Tier:          WGSLTierBaseline,
			RequiresF16:   false,
			WorkgroupSize: [3]uint32{128, 1, 1},
		})
	}
	return out
}

// Tiled register-blocked 32x32 GEMM (f32):
// Each 8x8 workgroup computes one 32x32 output tile C[M, N] = A[M, K] * B[K, N]
// with each thread accumulating a 4x4 register micro-tile in f32.
const gemmTiled32x32F32WGSL = `struct GemmParams {
    M: u32,
    N: u32,
    K: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: GemmParams;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

var<workgroup> tileA: array<f32, 1024>; // 32 x 32
var<workgroup> tileB: array<f32, 1024>; // 32 x 32

@compute @workgroup_size(8, 8, 1)
fn eos_gemm_tiled_32x32_f32(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tx = lid.x; // 0..7
    let ty = lid.y; // 0..7
    let row_base = wgid.y * 32u + ty * 4u;
    let col_base = wgid.x * 32u + tx * 4u;

    var acc0: vec4<f32> = vec4<f32>(0.0);
    var acc1: vec4<f32> = vec4<f32>(0.0);
    var acc2: vec4<f32> = vec4<f32>(0.0);
    var acc3: vec4<f32> = vec4<f32>(0.0);

    let num_tiles = (params.K + 31u) / 32u;
    for (var t = 0u; t < num_tiles; t = t + 1u) {
        let k_base = t * 32u;
        // Cooperative load of 32x32 tileA and tileB (16 elements per thread).
        for (var i = 0u; i < 4u; i = i + 1u) {
            let r = ty * 4u + i;
            let gr = wgid.y * 32u + r;
            let br = k_base + r;
            for (var j = 0u; j < 4u; j = j + 1u) {
                let c = tx * 4u + j;
                let gc = k_base + c;
                let bc = wgid.x * 32u + c;
                var av: f32 = 0.0;
                if (gr < params.M && gc < params.K) {
                    av = A[gr * params.K + gc];
                }
                var bv: f32 = 0.0;
                if (br < params.K && bc < params.N) {
                    bv = B[br * params.N + bc];
                }
                tileA[r * 32u + c] = av;
                tileB[r * 32u + c] = bv;
            }
        }
        workgroupBarrier();

        for (var kk = 0u; kk < 32u; kk = kk + 1u) {
            let b_off = kk * 32u + tx * 4u;
            let bv = vec4<f32>(tileB[b_off], tileB[b_off + 1u], tileB[b_off + 2u], tileB[b_off + 3u]);
            let a0 = tileA[(ty * 4u + 0u) * 32u + kk];
            let a1 = tileA[(ty * 4u + 1u) * 32u + kk];
            let a2 = tileA[(ty * 4u + 2u) * 32u + kk];
            let a3 = tileA[(ty * 4u + 3u) * 32u + kk];
            acc0 = acc0 + a0 * bv;
            acc1 = acc1 + a1 * bv;
            acc2 = acc2 + a2 * bv;
            acc3 = acc3 + a3 * bv;
        }
        workgroupBarrier();
    }

    for (var j = 0u; j < 4u; j = j + 1u) {
        let gc = col_base + j;
        if (gc < params.N) {
            if (row_base + 0u < params.M) { C[(row_base + 0u) * params.N + gc] = acc0[j]; }
            if (row_base + 1u < params.M) { C[(row_base + 1u) * params.N + gc] = acc1[j]; }
            if (row_base + 2u < params.M) { C[(row_base + 2u) * params.N + gc] = acc2[j]; }
            if (row_base + 3u < params.M) { C[(row_base + 3u) * params.N + gc] = acc3[j]; }
        }
    }
}
`

// Tiled register-blocked 32x32 GEMM (f16 storage, f32 accumulation).
const gemmTiled32x32F16WGSL = `enable f16;

struct GemmParams {
    M: u32,
    N: u32,
    K: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: GemmParams;
@group(0) @binding(1) var<storage, read> A: array<f16>;
@group(0) @binding(2) var<storage, read> B: array<f16>;
@group(0) @binding(3) var<storage, read_write> C: array<f16>;

var<workgroup> tileA: array<f16, 1024>; // 32 x 32
var<workgroup> tileB: array<f16, 1024>; // 32 x 32

@compute @workgroup_size(8, 8, 1)
fn eos_gemm_tiled_32x32_f16(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tx = lid.x; // 0..7
    let ty = lid.y; // 0..7
    let row_base = wgid.y * 32u + ty * 4u;
    let col_base = wgid.x * 32u + tx * 4u;

    var acc0: vec4<f32> = vec4<f32>(0.0);
    var acc1: vec4<f32> = vec4<f32>(0.0);
    var acc2: vec4<f32> = vec4<f32>(0.0);
    var acc3: vec4<f32> = vec4<f32>(0.0);

    let num_tiles = (params.K + 31u) / 32u;
    for (var t = 0u; t < num_tiles; t = t + 1u) {
        let k_base = t * 32u;
        for (var i = 0u; i < 4u; i = i + 1u) {
            let r = ty * 4u + i;
            let gr = wgid.y * 32u + r;
            let br = k_base + r;
            for (var j = 0u; j < 4u; j = j + 1u) {
                let c = tx * 4u + j;
                let gc = k_base + c;
                let bc = wgid.x * 32u + c;
                var av: f16 = f16(0.0);
                if (gr < params.M && gc < params.K) {
                    av = A[gr * params.K + gc];
                }
                var bv: f16 = f16(0.0);
                if (br < params.K && bc < params.N) {
                    bv = B[br * params.N + bc];
                }
                tileA[r * 32u + c] = av;
                tileB[r * 32u + c] = bv;
            }
        }
        workgroupBarrier();

        for (var kk = 0u; kk < 32u; kk = kk + 1u) {
            let b_off = kk * 32u + tx * 4u;
            let bv = vec4<f32>(
                f32(tileB[b_off]),
                f32(tileB[b_off + 1u]),
                f32(tileB[b_off + 2u]),
                f32(tileB[b_off + 3u]),
            );
            let a0 = f32(tileA[(ty * 4u + 0u) * 32u + kk]);
            let a1 = f32(tileA[(ty * 4u + 1u) * 32u + kk]);
            let a2 = f32(tileA[(ty * 4u + 2u) * 32u + kk]);
            let a3 = f32(tileA[(ty * 4u + 3u) * 32u + kk]);
            acc0 = acc0 + a0 * bv;
            acc1 = acc1 + a1 * bv;
            acc2 = acc2 + a2 * bv;
            acc3 = acc3 + a3 * bv;
        }
        workgroupBarrier();
    }

    for (var j = 0u; j < 4u; j = j + 1u) {
        let gc = col_base + j;
        if (gc < params.N) {
            if (row_base + 0u < params.M) { C[(row_base + 0u) * params.N + gc] = f16(acc0[j]); }
            if (row_base + 1u < params.M) { C[(row_base + 1u) * params.N + gc] = f16(acc1[j]); }
            if (row_base + 2u < params.M) { C[(row_base + 2u) * params.N + gc] = f16(acc2[j]); }
            if (row_base + 3u < params.M) { C[(row_base + 3u) * params.N + gc] = f16(acc3[j]); }
        }
    }
}
`

const nvfp4DecodeHelpersWGSL = `
// NVFP4 E2M1 nibble decode (exact IEEE values):
// 0..7  -> {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
// 8..15 -> negated
fn nvfp4_decode_e2m1(nibble: u32) -> f32 {
    let mag = nibble & 7u;
    var v: f32 = 0.0;
    switch (mag) {
        case 0u: { v = 0.0; }
        case 1u: { v = 0.5; }
        case 2u: { v = 1.0; }
        case 3u: { v = 1.5; }
        case 4u: { v = 2.0; }
        case 5u: { v = 3.0; }
        case 6u: { v = 4.0; }
        default: { v = 6.0; }
    }
    return select(v, -v, (nibble & 8u) != 0u);
}

// NVFP4 UE4M3 (E4M3FN unsigned scale byte, bias = 7, group size = 16):
//   mag == 0x7f -> 0.0 (NaN code)
//   e == 0      -> m * pow2(-9) = m * (1.0 / 512.0)  (exact subnormal)
//   e > 0       -> (1.0 + m * 0.125) * pow2(e - 7)
fn nvfp4_decode_ue4m3(raw: u32) -> f32 {
    let s = raw & 0x7fu;
    if (s == 0x7fu) {
        return 0.0;
    }
    let e = (s >> 3u) & 0x0fu;
    let m = s & 0x07u;
    if (e == 0u) {
        return f32(m) * 0.001953125; // exact 2^-9
    }
    return (1.0 + f32(m) * 0.125) * ldexp(1.0, i32(e) - 7);
}
`

// Portable NVFP4 (E2M1 + UE4M3 + scale2) dequant GEMV (baseline WebGPU 1.0).
// Weight layout:
//   codes:  packed u32 words, 8 E2M1 nibbles/word, cols/2 bytes/row (cols % 16 == 0)
//   scales: packed u32 words, 4 UE4M3 bytes/word, 1 byte per 16-element group
//   params.scale2: global per-tensor f32 multiplier
const nvfp4GEMVBaselineWGSL = `struct NVFP4Params {
    rows: u32,
    cols: u32,
    scale2_bits: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: NVFP4Params;
@group(0) @binding(1) var<storage, read> codes: array<u32>;
@group(0) @binding(2) var<storage, read> scales: array<u32>;
@group(0) @binding(3) var<storage, read> x_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;

var<workgroup> sh_red: array<f32, 128>;
` + nvfp4DecodeHelpersWGSL + `
@compute @workgroup_size(128, 1, 1)
fn eos_nvfp4_gemv(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wgid.x;
    let tid = lid.x;
    let in_bounds = (row < params.rows) && (params.cols > 0u);
    let groups = params.cols >> 4u; // 16 elements per UE4M3 scale group
    let words_per_row = params.cols >> 3u;
    let scale_words_per_row = (groups + 3u) >> 2u;

    var acc: f32 = 0.0;
    if (in_bounds) {
        let code_row = row * words_per_row;
        let scale_row = row * scale_words_per_row;
        for (var g = tid; g < groups; g = g + 128u) {
            let sw = scales[scale_row + (g >> 2u)];
            let sb = (sw >> ((g & 3u) * 8u)) & 0xffu;
            let gs = nvfp4_decode_ue4m3(sb);
            let w0 = codes[code_row + g * 2u];
            let w1 = codes[code_row + g * 2u + 1u];
            let x_base = g * 16u;
            var gsum: f32 = 0.0;
            for (var i = 0u; i < 8u; i = i + 1u) {
                let n0 = (w0 >> (i * 4u)) & 0x0fu;
                let n1 = (w1 >> (i * 4u)) & 0x0fu;
                gsum = gsum + nvfp4_decode_e2m1(n0) * x_buf[x_base + i];
                gsum = gsum + nvfp4_decode_e2m1(n1) * x_buf[x_base + 8u + i];
            }
            acc = acc + gsum * gs;
        }
    }
    sh_red[tid] = acc;
    workgroupBarrier();
    for (var s = 64u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            sh_red[tid] = sh_red[tid] + sh_red[tid + s];
        }
        workgroupBarrier();
    }
    if (in_bounds && tid == 0u) {
        let scale2 = bitcast<f32>(params.scale2_bits);
        out_buf[row] = sh_red[0] * scale2;
    }
}
`

// Subgroup-accelerated NVFP4 (E2M1 + UE4M3 + scale2) dequant GEMV.
// Reduces 8 workgroupBarrier() calls down to 2 using subgroupAdd.
const nvfp4GEMVSubgroupWGSL = `enable subgroups;

struct NVFP4Params {
    rows: u32,
    cols: u32,
    scale2_bits: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: NVFP4Params;
@group(0) @binding(1) var<storage, read> codes: array<u32>;
@group(0) @binding(2) var<storage, read> scales: array<u32>;
@group(0) @binding(3) var<storage, read> x_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;
` + wgslSubgroupSumHelper + nvfp4DecodeHelpersWGSL + `
@compute @workgroup_size(128, 1, 1)
fn eos_nvfp4_gemv_sg(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(subgroup_size) sg_size: u32,
) {
    let row = wgid.x;
    let tid = lid.x;
    let in_bounds = (row < params.rows) && (params.cols > 0u);
    let groups = params.cols >> 4u;
    let words_per_row = params.cols >> 3u;
    let scale_words_per_row = (groups + 3u) >> 2u;

    var acc: f32 = 0.0;
    if (in_bounds) {
        let code_row = row * words_per_row;
        let scale_row = row * scale_words_per_row;
        for (var g = tid; g < groups; g = g + 128u) {
            let sw = scales[scale_row + (g >> 2u)];
            let sb = (sw >> ((g & 3u) * 8u)) & 0xffu;
            let gs = nvfp4_decode_ue4m3(sb);
            let w0 = codes[code_row + g * 2u];
            let w1 = codes[code_row + g * 2u + 1u];
            let x_base = g * 16u;
            var gsum: f32 = 0.0;
            for (var i = 0u; i < 8u; i = i + 1u) {
                let n0 = (w0 >> (i * 4u)) & 0x0fu;
                let n1 = (w1 >> (i * 4u)) & 0x0fu;
                gsum = gsum + nvfp4_decode_e2m1(n0) * x_buf[x_base + i];
                gsum = gsum + nvfp4_decode_e2m1(n1) * x_buf[x_base + 8u + i];
            }
            acc = acc + gsum * gs;
        }
    }
    let total = wg_reduce_sum_sg(acc, tid, sg_lane, sg_size);
    if (in_bounds && tid == 0u) {
        let scale2 = bitcast<f32>(params.scale2_bits);
        out_buf[row] = total * scale2;
    }
}
`
