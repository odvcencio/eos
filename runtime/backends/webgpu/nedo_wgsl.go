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
	// NeDOV4ScaleStateFloats is the number of f32 slots in the v4 ScaleState buffer:
	// slots [0..3] as in NeDOScaleStateFloats, [4] = rms_p and [5] = mean_log_h
	// (both written by nedo_v4_stats_finalize).
	NeDOV4ScaleStateFloats uint32 = 6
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

// NeDOV2WGSLKernels returns the 3 nedo_v2-specific WGSL compute shaders in
// dispatch order, replacing the v1 csr_agg_ffn, dir_head and apply_scale
// stages. The remaining v1 stages (rms_reduce_part, rms_finalize,
// encode_mlp, scale_pool_part, scale_finalize) are reused unchanged, which
// is why every v2 kernel consumes the same 144-byte NeDOUniforms layout:
// slot 11 carries the f32 local_scale_max bound and the former pad1/pad2
// slots carry the u32 laplacian_agg (bitmask) / local_scale flags.
// One csr_agg_lap_ffn dispatch runs a single aggregation layer (host sets
// off_agg_* to that layer's offsets); repeat it per aggregation layer and
// ping-pong v0/v1 between layers, exactly as the CPU forward does. The v2
// aggregation kernel supports AggInputDim up to 256 and has no global-mean
// input; GlobalContext configs must use the nedo_v3 kernels instead, so
// this v2 binding list is unchanged by v3.
func NeDOV2WGSLKernels() []NeDOKernel {
	return []NeDOKernel{
		{
			Stage:         "csr_agg_lap_ffn",
			Entry:         "nedo_csr_agg_lap_ffn",
			Source:        nedoCSRAggLapFFNWGSL,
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
			Stage:         "dir_local_scale_head",
			Entry:         "nedo_dir_local_scale_head",
			Source:        nedoDirLocalScaleHeadWGSL,
			WorkgroupSize: [3]uint32{64, 1, 1},
			Bindings: []NeDOBindingSpec{
				{Binding: 0, Name: "u", Kind: "uniform"},
				{Binding: 1, Name: "v1", Kind: "storage_read"},
				{Binding: 2, Name: "weights", Kind: "storage_read"},
				{Binding: 3, Name: "dir_out", Kind: "storage_read_write"},
			},
		},
		{
			Stage:         "apply_local_scale",
			Entry:         "nedo_apply_local_scale",
			Source:        nedoApplyLocalScaleWGSL,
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

// NeDOV2WGSLKernelByEntry looks up a nedo_v2 WGSL kernel by entry point name.
func NeDOV2WGSLKernelByEntry(entry string) (NeDOKernel, bool) {
	for _, k := range NeDOV2WGSLKernels() {
		if k.Entry == entry {
			return k, true
		}
	}
	return NeDOKernel{}, false
}

// NeDOV3WGSLKernels returns the 4 nedo_v3-specific WGSL compute shaders in
// dispatch order. nedo_global_mean reduces the current latent buffer to
// one mean per channel (g_mean), and nedo_csr_agg_lap_glob_ffn consumes it
// as the trailing block of a [neighbor_mean, v - neighbor_mean, g_mean]
// aggregation input of up to 384 channels (3 * 128), exactly matching the
// CPU forward's GlobalContext layout. The pair is repeated per aggregation
// layer (the host re-runs nedo_global_mean on the ping-ponged buffer
// between layers). The remaining entries are the nedo_dir_local_scale_head
// and nedo_apply_local_scale kernels shared with v2, updated to clamp the
// local-scale channel by the uniform local_scale_max (slot 11) with a
// 2.0 fallback, so v2 numeric behaviour is unchanged. Keeping the v3
// stages in their own list leaves NeDOV2WGSLKernels (and its binding
// lists) untouched.
func NeDOV3WGSLKernels() []NeDOKernel {
	return []NeDOKernel{
		{
			Stage:         "global_mean",
			Entry:         "nedo_global_mean",
			Source:        nedoGlobalMeanWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []NeDOBindingSpec{
				{Binding: 0, Name: "u", Kind: "uniform"},
				{Binding: 1, Name: "v_in", Kind: "storage_read"},
				{Binding: 2, Name: "g_mean", Kind: "storage_read_write"},
			},
		},
		{
			Stage:         "csr_agg_lap_glob_ffn",
			Entry:         "nedo_csr_agg_lap_glob_ffn",
			Source:        nedoCSRAggLapGlobFFNWGSL,
			WorkgroupSize: [3]uint32{64, 1, 1},
			Bindings: []NeDOBindingSpec{
				{Binding: 0, Name: "u", Kind: "uniform"},
				{Binding: 1, Name: "v0", Kind: "storage_read"},
				{Binding: 2, Name: "csr_row_ptr", Kind: "storage_read"},
				{Binding: 3, Name: "csr_col_idx", Kind: "storage_read"},
				{Binding: 4, Name: "weights", Kind: "storage_read"},
				{Binding: 5, Name: "g_mean", Kind: "storage_read"},
				{Binding: 6, Name: "v1", Kind: "storage_read_write"},
			},
		},
		{
			Stage:         "dir_local_scale_head",
			Entry:         "nedo_dir_local_scale_head",
			Source:        nedoDirLocalScaleHeadWGSL,
			WorkgroupSize: [3]uint32{64, 1, 1},
			Bindings: []NeDOBindingSpec{
				{Binding: 0, Name: "u", Kind: "uniform"},
				{Binding: 1, Name: "v1", Kind: "storage_read"},
				{Binding: 2, Name: "weights", Kind: "storage_read"},
				{Binding: 3, Name: "dir_out", Kind: "storage_read_write"},
			},
		},
		{
			Stage:         "apply_local_scale",
			Entry:         "nedo_apply_local_scale",
			Source:        nedoApplyLocalScaleWGSL,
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

// NeDOV3WGSLKernelByEntry looks up a nedo_v3 WGSL kernel by entry point name.
func NeDOV3WGSLKernelByEntry(entry string) (NeDOKernel, bool) {
	for _, k := range NeDOV3WGSLKernels() {
		if k.Entry == entry {
			return k, true
		}
	}
	return NeDOKernel{}, false
}

// NeDOV4WGSLKernels returns the 9 nedo_v4-specific WGSL compute shaders in
// dispatch order, replacing the v1 rms, encode, aggregation, direction and
// apply stages for ArchV4 (CurvaturePrecond, EdgeWeightAgg, ResidualSkip;
// DefaultConfigV4: InputDim=31, AggInputDim=384, AggLayers=4, DirOutDim=5).
// nedo_global_mean, nedo_scale_pool_part and nedo_scale_finalize are reused
// unchanged from v3/v1. Every v4 kernel consumes the same 144-byte
// NeDOUniforms layout: slot 11 carries local_scale_max, slot 34 is the
// aggregation bitmask (bit 0 LaplacianAgg, bit 1 GlobalContext, bit 2
// EdgeWeightAgg) and slot 35 is the output bitmask (bit 0 LocalScale,
// bit 1 ResidualSkip, bit 2 CurvaturePrecond), so v2/v3 packed uniforms
// stay bit-compatible. One nedo_global_mean + nedo_v4_csr_agg_lap_glob_ffn
// pair runs per aggregation layer (host sets off_agg_* per layer and
// ping-pongs the latent buffers), exactly as in v3.
func NeDOV4WGSLKernels() []NeDOKernel {
	return []NeDOKernel{
		{
			Stage:         "v4_stats_part",
			Entry:         "nedo_v4_stats_part",
			Source:        nedoV4StatsPartWGSL,
			WorkgroupSize: [3]uint32{256, 1, 1},
			Bindings: []NeDOBindingSpec{
				{Binding: 0, Name: "u", Kind: "uniform"},
				{Binding: 1, Name: "grad_curr", Kind: "storage_read"},
				{Binding: 2, Name: "diag_h", Kind: "storage_read"},
				{Binding: 3, Name: "rms_partials", Kind: "storage_read_write"},
				{Binding: 4, Name: "precond_stats", Kind: "storage_read_write"},
				{Binding: 5, Name: "p_curr", Kind: "storage_read_write"},
				{Binding: 6, Name: "sqrt_diag", Kind: "storage_read_write"},
			},
		},
		{
			Stage:         "v4_stats_finalize",
			Entry:         "nedo_v4_stats_finalize",
			Source:        nedoV4StatsFinalizeWGSL,
			WorkgroupSize: [3]uint32{256, 1, 1},
			Bindings: []NeDOBindingSpec{
				{Binding: 0, Name: "u", Kind: "uniform"},
				{Binding: 1, Name: "rms_partials", Kind: "storage_read"},
				{Binding: 2, Name: "precond_stats", Kind: "storage_read"},
				{Binding: 3, Name: "scale_state", Kind: "storage_read_write"},
			},
		},
		{
			Stage:         "v4_encode_mlp",
			Entry:         "nedo_v4_encode_mlp",
			Source:        nedoV4EncodeMLPWGSL,
			WorkgroupSize: [3]uint32{64, 1, 1},
			Bindings: []NeDOBindingSpec{
				{Binding: 0, Name: "u", Kind: "uniform"},
				{Binding: 1, Name: "grad_curr", Kind: "storage_read"},
				{Binding: 2, Name: "grad_hist", Kind: "storage_read"},
				{Binding: 3, Name: "dx_hist", Kind: "storage_read"},
				{Binding: 4, Name: "sqrt_diag", Kind: "storage_read_write"},
				{Binding: 5, Name: "scale_state", Kind: "storage_read"},
				{Binding: 6, Name: "weights", Kind: "storage_read"},
				{Binding: 7, Name: "p_curr", Kind: "storage_read_write"},
				{Binding: 8, Name: "v0", Kind: "storage_read_write"},
			},
		},
		{
			Stage:         "global_mean",
			Entry:         "nedo_global_mean",
			Source:        nedoGlobalMeanWGSL,
			WorkgroupSize: [3]uint32{128, 1, 1},
			Bindings: []NeDOBindingSpec{
				{Binding: 0, Name: "u", Kind: "uniform"},
				{Binding: 1, Name: "v_in", Kind: "storage_read"},
				{Binding: 2, Name: "g_mean", Kind: "storage_read_write"},
			},
		},
		{
			Stage:         "v4_csr_agg_lap_glob_ffn",
			Entry:         "nedo_v4_csr_agg_lap_glob_ffn",
			Source:        nedoV4CSRAggLapGlobFFNWGSL,
			WorkgroupSize: [3]uint32{64, 1, 1},
			Bindings: []NeDOBindingSpec{
				{Binding: 0, Name: "u", Kind: "uniform"},
				{Binding: 1, Name: "v0", Kind: "storage_read"},
				{Binding: 2, Name: "csr_row_ptr", Kind: "storage_read"},
				{Binding: 3, Name: "csr_col_idx", Kind: "storage_read"},
				{Binding: 4, Name: "weights", Kind: "storage_read"},
				{Binding: 5, Name: "g_mean", Kind: "storage_read"},
				{Binding: 6, Name: "sqrt_diag", Kind: "storage_read"},
				{Binding: 7, Name: "v1", Kind: "storage_read_write"},
			},
		},
		{
			Stage:         "v4_dir_newton_head",
			Entry:         "nedo_v4_dir_newton_head",
			Source:        nedoV4DirNewtonHeadWGSL,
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
			Stage:         "v4_apply_newton_skip",
			Entry:         "nedo_v4_apply_newton_skip",
			Source:        nedoV4ApplyNewtonSkipWGSL,
			WorkgroupSize: [3]uint32{64, 1, 1},
			Bindings: []NeDOBindingSpec{
				{Binding: 0, Name: "u", Kind: "uniform"},
				{Binding: 1, Name: "dir_out", Kind: "storage_read"},
				{Binding: 2, Name: "scale_state", Kind: "storage_read"},
				{Binding: 3, Name: "p_curr", Kind: "storage_read"},
				{Binding: 4, Name: "dx_pred", Kind: "storage_read_write"},
			},
		},
	}
}

// NeDOV4WGSLKernelByEntry looks up a nedo_v4 WGSL kernel by entry point name.
func NeDOV4WGSLKernelByEntry(entry string) (NeDOKernel, bool) {
	for _, k := range NeDOV4WGSLKernels() {
		if k.Entry == entry {
			return k, true
		}
	}
	return NeDOKernel{}, false
}

// nedoV2UniformStructWGSL mirrors nedoUniformStructWGSL slot-for-slot
// (36 x u32/f32 = 144 bytes) except that slot 11 (pad0) becomes the f32
// local_scale_max bound and pad1/pad2 become the u32 flags laplacian_agg
// (slot 34 bitmask: bit 0 = LaplacianAgg, bit 1 = GlobalContext) and
// local_scale. The struct keeps the WGSL name NeDOUniforms so v1, v2 and
// v3 kernels can share one uniform buffer.
const nedoV2UniformStructWGSL = `/* wgsl */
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
  local_scale_max: f32,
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
  laplacian_agg: u32,
  local_scale: u32,
}
`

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

const nedoCSRAggLapFFNWGSL = nedoV2UniformStructWGSL + nedoGELUHelperWGSL + `
@group(0) @binding(0) var<uniform> u: NeDOUniforms;
@group(0) @binding(1) var<storage, read> v0: array<f32>;
@group(0) @binding(2) var<storage, read> csr_row_ptr: array<u32>;
@group(0) @binding(3) var<storage, read> csr_col_idx: array<u32>;
@group(0) @binding(4) var<storage, read> weights: array<f32>;
@group(0) @binding(5) var<storage, read_write> v1: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn nedo_csr_agg_lap_ffn(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.num_verts || u.latent_dim == 0u || u.latent_dim > 128u) {
    return;
  }
  let h = u.latent_dim;
  let h4 = 4u * h;
  let agg_in = select(h, 2u * h, u.laplacian_agg != 0u);
  if (agg_in == 0u || agg_in > 256u) {
    return;
  }

  var m: array<f32, 256>;
  for (var c: u32 = 0u; c < agg_in; c = c + 1u) {
    m[c] = 0.0;
  }

  let v_base = i * h;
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

  // Laplacian input is [mean, v - mean]: the first h channels hold the
  // neighbor mean above and the remaining h channels hold v - mean,
  // giving agg_in = 2u * h (at most 256 channels for latent_dim <= 128).
  if (u.laplacian_agg != 0u) {
    for (var c: u32 = 0u; c < h; c = c + 1u) {
      m[h + c] = v0[v_base + c] - m[c];
    }
  }

  // LayerNorm over agg_in channels (h for v1-style mean, 2*h for Laplacian).
  var sum: f32 = 0.0;
  for (var c: u32 = 0u; c < agg_in; c = c + 1u) {
    sum = sum + m[c];
  }
  let ln_mean = sum / f32(agg_in);
  var var_sum: f32 = 0.0;
  for (var c: u32 = 0u; c < agg_in; c = c + 1u) {
    let diff = m[c] - ln_mean;
    var_sum = var_sum + diff * diff;
  }
  let inv_std = 1.0 / sqrt(var_sum / f32(agg_in) + u.ln_eps);
  for (var c: u32 = 0u; c < agg_in; c = c + 1u) {
    m[c] = (m[c] - ln_mean) * inv_std * weights[u.off_agg_ln_w + c] + weights[u.off_agg_ln_b + c];
  }

  // Streaming FFN (agg_in -> 4*h -> h) for this one aggregation layer.
  var out_vec: array<f32, 128>;
  for (var o: u32 = 0u; o < h; o = o + 1u) {
    out_vec[o] = weights[u.off_agg_b2 + o];
  }
  for (var j: u32 = 0u; j < h4; j = j + 1u) {
    var pre = weights[u.off_agg_b1 + j];
    let row1 = u.off_agg_w1 + j * agg_in;
    for (var k: u32 = 0u; k < agg_in; k = k + 1u) {
      pre = pre + weights[row1 + k] * m[k];
    }
    let act = gelu_tanh(pre);
    for (var o: u32 = 0u; o < h; o = o + 1u) {
      out_vec[o] = out_vec[o] + weights[u.off_agg_w2 + o * h4 + j] * act;
    }
  }

  for (var o: u32 = 0u; o < h; o = o + 1u) {
    v1[v_base + o] = v0[v_base + o] + out_vec[o];
  }
}
`

const nedoDirLocalScaleHeadWGSL = nedoV2UniformStructWGSL + nedoGELUHelperWGSL + `
@group(0) @binding(0) var<uniform> u: NeDOUniforms;
@group(0) @binding(1) var<storage, read> v1: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> dir_out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn nedo_dir_local_scale_head(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.num_verts || u.latent_dim == 0u || u.latent_dim > 128u) {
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
  let ln_mean = sum / f32(h);
  var var_sum: f32 = 0.0;
  for (var c: u32 = 0u; c < h; c = c + 1u) {
    let diff = v[c] - ln_mean;
    var_sum = var_sum + diff * diff;
  }
  let inv_std = 1.0 / sqrt(var_sum / f32(h) + u.ln_eps);
  for (var c: u32 = 0u; c < h; c = c + 1u) {
    v[c] = (v[c] - ln_mean) * inv_std * weights[u.off_dir_ln_w + c] + weights[u.off_dir_ln_b + c];
  }

  // Direction head: d0..d2 are the direction; when local_scale is set the
  // head has a 4th channel d3 (per-vertex local log-scale) and dir_out
  // stride is 4 floats per vertex, otherwise stride is 3 as in v1.
  var d0 = weights[u.off_dir_b2 + 0u];
  var d1 = weights[u.off_dir_b2 + 1u];
  var d2 = weights[u.off_dir_b2 + 2u];
  var d3: f32 = 0.0;
  if (u.local_scale != 0u) {
    d3 = weights[u.off_dir_b2 + 3u];
  }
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
    if (u.local_scale != 0u) {
      d3 = d3 + weights[u.off_dir_w2 + 3u * h + j] * act;
    }
  }

  if (u.local_scale != 0u) {
    // Configurable bound (slot 11): nedo_v3 sets 4.0 by default via
    // EffectiveLocalScaleMax; a zero slot (legacy/manual uniforms) or the
    // nedo_v2 default falls back to the historical 2.0 bound.
    let local_scale_max = select(2.0, u.local_scale_max, u.local_scale_max > 0.0);
    let d3_clamped = clamp(d3, -local_scale_max, local_scale_max);
    let out_base = i * 4u;
    dir_out[out_base + 0u] = d0;
    dir_out[out_base + 1u] = d1;
    dir_out[out_base + 2u] = d2;
    dir_out[out_base + 3u] = d3_clamped;
  } else {
    let out_base = i * 3u;
    dir_out[out_base + 0u] = d0;
    dir_out[out_base + 1u] = d1;
    dir_out[out_base + 2u] = d2;
  }
}
`

const nedoApplyLocalScaleWGSL = nedoV2UniformStructWGSL + `
@group(0) @binding(0) var<uniform> u: NeDOUniforms;
@group(0) @binding(1) var<storage, read> dir_out: array<f32>;
@group(0) @binding(2) var<storage, read> scale_state: array<f32>;
@group(0) @binding(3) var<storage, read_write> dx_pred: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn nedo_apply_local_scale(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= 3u * u.num_verts) {
    return;
  }
  let vert = idx / 3u;
  let channel = idx % 3u;
  let stride = select(3u, 4u, u.local_scale != 0u);
  var local_factor: f32 = 1.0;
  if (u.local_scale != 0u) {
    let d3 = dir_out[vert * stride + 3u];
    let local_scale_max = select(2.0, u.local_scale_max, u.local_scale_max > 0.0);
    local_factor = exp(clamp(d3, -local_scale_max, local_scale_max));
  }
  dx_pred[idx] = scale_state[0] * local_factor * dir_out[vert * stride + channel];
}
`

// nedoV4StatsPartWGSL is the v4 stage-1 reduction. One thread strides over
// vertices (grid-stride like nedo_rms_reduce_part), so each workgroup owns
// ceil(3*N/256) threads capped by rms_num_groups. Per vertex it reads
// hi = max(diag_h[i], 1e-8), writes the preconditioned gradient
// p_curr[3*i+c] = grad_curr[3*i+c] / hi and sqrt_diag[i] = sqrt(hi)
// (consumed by nedo_v4_encode_mlp and the EdgeWeightAgg aggregation), and
// accumulates sum_g2, sum_p2 and sum_log_h across its vertices.
// Lane 0 of each workgroup writes one partial triple: the gradient sum to
// rms_partials[wid] (the legacy buffer) and the preconditioned/log sums to
// precond_stats[2*wid] / precond_stats[2*wid+1].
const nedoV4StatsPartWGSL = nedoV2UniformStructWGSL + `
@group(0) @binding(0) var<uniform> u: NeDOUniforms;
@group(0) @binding(1) var<storage, read> grad_curr: array<f32>;
@group(0) @binding(2) var<storage, read> diag_h: array<f32>;
@group(0) @binding(3) var<storage, read_write> rms_partials: array<f32>;
@group(0) @binding(4) var<storage, read_write> precond_stats: array<f32>;
@group(0) @binding(5) var<storage, read_write> p_curr: array<f32>;
@group(0) @binding(6) var<storage, read_write> sqrt_diag: array<f32>;

var<workgroup> smem_g: array<f32, 256>;
var<workgroup> smem_p: array<f32, 256>;
var<workgroup> smem_l: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn nedo_v4_stats_part(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  if (u.rms_num_groups == 0u) {
    return;
  }
  var acc_g: f32 = 0.0;
  var acc_p: f32 = 0.0;
  var acc_l: f32 = 0.0;
  let total_threads = u.rms_num_groups * 256u;
  var i = gid.x;
  loop {
    if (i >= u.num_verts) {
      break;
    }
    let base3 = i * 3u;
    let g0 = grad_curr[base3 + 0u];
    let g1 = grad_curr[base3 + 1u];
    let g2 = grad_curr[base3 + 2u];
    let hi = max(diag_h[i], 1e-8);
    let p0 = g0 / hi;
    let p1 = g1 / hi;
    let p2 = g2 / hi;
    p_curr[base3 + 0u] = p0;
    p_curr[base3 + 1u] = p1;
    p_curr[base3 + 2u] = p2;
    sqrt_diag[i] = sqrt(hi);
    acc_g = acc_g + g0 * g0 + g1 * g1 + g2 * g2;
    acc_p = acc_p + p0 * p0 + p1 * p1 + p2 * p2;
    acc_l = acc_l + log(hi);
    i = i + total_threads;
  }
  smem_g[lid.x] = acc_g;
  smem_p[lid.x] = acc_p;
  smem_l[lid.x] = acc_l;
  workgroupBarrier();

  var step: u32 = 128u;
  loop {
    if (step == 0u) {
      break;
    }
    if (lid.x < step) {
      smem_g[lid.x] = smem_g[lid.x] + smem_g[lid.x + step];
      smem_p[lid.x] = smem_p[lid.x] + smem_p[lid.x + step];
      smem_l[lid.x] = smem_l[lid.x] + smem_l[lid.x + step];
    }
    workgroupBarrier();
    step = step >> 1u;
  }
  if (lid.x == 0u) {
    rms_partials[wid.x] = smem_g[0];
    precond_stats[wid.x * 2u + 0u] = smem_p[0];
    precond_stats[wid.x * 2u + 1u] = smem_l[0];
  }
}
`

// nedoV4StatsFinalizeWGSL reduces the nedo_v4_stats_part partials in a
// single 256-thread workgroup and writes the global preconditioning
// statistics into the extended v4 scale_state slots: rms_g to [1] (the
// legacy slot read by the v1 encode), rms_p to [4] and mean_log_h to [5].
// rms_g = sqrt(sum_g2 / (3*N)) + rms_eps, rms_p likewise from sum_p2, and
// mean_log_h = sum_log_h / N, matching the CPU forward exactly (the CPU
// accumulates in float64; this kernel reduces in float32 like the v1
// rms_finalize stage).
const nedoV4StatsFinalizeWGSL = nedoV2UniformStructWGSL + `
@group(0) @binding(0) var<uniform> u: NeDOUniforms;
@group(0) @binding(1) var<storage, read> rms_partials: array<f32>;
@group(0) @binding(2) var<storage, read> precond_stats: array<f32>;
@group(0) @binding(3) var<storage, read_write> scale_state: array<f32>;

var<workgroup> smem_g: array<f32, 256>;
var<workgroup> smem_p: array<f32, 256>;
var<workgroup> smem_l: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn nedo_v4_stats_finalize(@builtin(local_invocation_id) lid: vec3<u32>) {
  var acc_g: f32 = 0.0;
  var acc_p: f32 = 0.0;
  var acc_l: f32 = 0.0;
  if (lid.x < u.rms_num_groups) {
    acc_g = rms_partials[lid.x];
    acc_p = precond_stats[lid.x * 2u + 0u];
    acc_l = precond_stats[lid.x * 2u + 1u];
  }
  smem_g[lid.x] = acc_g;
  smem_p[lid.x] = acc_p;
  smem_l[lid.x] = acc_l;
  workgroupBarrier();

  var step: u32 = 128u;
  loop {
    if (step == 0u) {
      break;
    }
    if (lid.x < step) {
      smem_g[lid.x] = smem_g[lid.x] + smem_g[lid.x + step];
      smem_p[lid.x] = smem_p[lid.x] + smem_p[lid.x + step];
      smem_l[lid.x] = smem_l[lid.x] + smem_l[lid.x + step];
    }
    workgroupBarrier();
    step = step >> 1u;
  }
  if (lid.x == 0u) {
    let denom3 = max(f32(3u * u.num_verts), 1.0);
    let denom_n = max(f32(u.num_verts), 1.0);
    let rms_g = sqrt(smem_g[0] / denom3) + u.rms_eps;
    let rms_p = sqrt(smem_p[0] / denom3) + u.rms_eps;
    let mean_log_h = smem_l[0] / denom_n;
    scale_state[1] = rms_g;
    scale_state[4] = rms_p;
    scale_state[5] = mean_log_h;
  }
}
`

// nedoV4EncodeMLPWGSL packs the 31 curvature-preconditioned encoder features
// for DefaultConfigV4 (KHis=4, InputDim=31 = 3 + 6*KHis + 4) exactly like
// the CPU forward: p_curr/rms_p, per-slot (grad_hist/hi)/rms_p and
// dx_hist/(s_prev*rms_p + rms_eps), then grad_curr/rms_g and
// clamp(log(hi) - mean_log_h, -8, 8) / 4. When the CurvaturePrecond bit
// (slot 35 bit 2) is clear it falls back to the legacy v1 packing. The
// clamped diagonal hi is recovered from sqrt_diag[i] (written by
// nedo_v4_stats_part as sqrt(max(diag_h[i], 1e-8))), which keeps this
// stage at 8 storage buffers; the stage rewrites p_curr[i] and
// sqrt_diag[i] from grad_curr/hi so later stages (aggregation,
// newton-skip apply) read values consistent with the features above.
// scale_state layout at this point: [0] = s_prev, [1] = rms_g,
// [4] = rms_p, [5] = mean_log_h (nedo_scale_finalize runs later).
const nedoV4EncodeMLPWGSL = nedoV2UniformStructWGSL + nedoGELUHelperWGSL + `
@group(0) @binding(0) var<uniform> u: NeDOUniforms;
@group(0) @binding(1) var<storage, read> grad_curr: array<f32>;
@group(0) @binding(2) var<storage, read> grad_hist: array<f32>;
@group(0) @binding(3) var<storage, read> dx_hist: array<f32>;
@group(0) @binding(4) var<storage, read_write> sqrt_diag: array<f32>;
@group(0) @binding(5) var<storage, read> scale_state: array<f32>;
@group(0) @binding(6) var<storage, read> weights: array<f32>;
@group(0) @binding(7) var<storage, read_write> p_curr: array<f32>;
@group(0) @binding(8) var<storage, read_write> v0: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn nedo_v4_encode_mlp(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.num_verts || u.latent_dim > 128u || u.input_dim > 32u) {
    return;
  }
  let h = u.latent_dim;
  let f = u.input_dim;
  let s_prev = scale_state[0];
  let rms_g = scale_state[1];
  let rms_p = scale_state[4];
  let mean_log_h = scale_state[5];
  let curv = (u.local_scale & 4u) != 0u;

  // hi = max(diag_h[i], 1e-8), recovered as sqrt_diag[i] * sqrt_diag[i]
  // (sqrt_diag[i] was written by nedo_v4_stats_part); InputDim=31 here.
  let hi = max(sqrt_diag[i] * sqrt_diag[i], 1e-8);
  let base3 = i * 3u;
  let g0 = grad_curr[base3 + 0u];
  let g1 = grad_curr[base3 + 1u];
  let g2 = grad_curr[base3 + 2u];
  let p0 = g0 / hi;
  let p1 = g1 / hi;
  let p2 = g2 / hi;
  p_curr[base3 + 0u] = p0;
  p_curr[base3 + 1u] = p1;
  p_curr[base3 + 2u] = p2;
  sqrt_diag[i] = sqrt(hi);

  var feat: array<f32, 32>;
  if (curv) {
    feat[0] = p0 / rms_p;
    feat[1] = p1 / rms_p;
    feat[2] = p2 / rms_p;
    let scale_prev_norm = s_prev * rms_p + u.rms_eps;
    for (var slot: u32 = 0u; slot < u.k_his; slot = slot + 1u) {
      let h_base = (slot * u.num_verts + i) * 3u;
      let g_off = 3u + 3u * slot;
      feat[g_off + 0u] = (grad_hist[h_base + 0u] / hi) / rms_p;
      feat[g_off + 1u] = (grad_hist[h_base + 1u] / hi) / rms_p;
      feat[g_off + 2u] = (grad_hist[h_base + 2u] / hi) / rms_p;
      let dx_off = 3u + 3u * u.k_his + 3u * slot;
      feat[dx_off + 0u] = dx_hist[h_base + 0u] / scale_prev_norm;
      feat[dx_off + 1u] = dx_hist[h_base + 1u] / scale_prev_norm;
      feat[dx_off + 2u] = dx_hist[h_base + 2u] / scale_prev_norm;
    }
    let extra_off = 3u + 6u * u.k_his;
    if (f > extra_off + 3u) {
      feat[extra_off + 0u] = g0 / rms_g;
      feat[extra_off + 1u] = g1 / rms_g;
      feat[extra_off + 2u] = g2 / rms_g;
      feat[extra_off + 3u] = clamp(log(hi) - mean_log_h, -8.0, 8.0) / 4.0;
    }
  } else {
    feat[0] = g0 / rms_g;
    feat[1] = g1 / rms_g;
    feat[2] = g2 / rms_g;
    for (var slot: u32 = 0u; slot < u.k_his; slot = slot + 1u) {
      let h_base = (slot * u.num_verts + i) * 3u;
      let g_off = 3u + 3u * slot;
      feat[g_off + 0u] = grad_hist[h_base + 0u] / rms_g;
      feat[g_off + 1u] = grad_hist[h_base + 1u] / rms_g;
      feat[g_off + 2u] = grad_hist[h_base + 2u] / rms_g;
      let dx_off = 3u + 3u * u.k_his + 3u * slot;
      feat[dx_off + 0u] = dx_hist[h_base + 0u] / s_prev;
      feat[dx_off + 1u] = dx_hist[h_base + 1u] / s_prev;
      feat[dx_off + 2u] = dx_hist[h_base + 2u] / s_prev;
    }
  }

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

// nedoV4CSRAggLapGlobFFNWGSL is the nedo_v4 aggregation layer. It is the
// nedo_csr_agg_lap_glob_ffn layer (neighbor mean, optional Laplacian block
// v - mean, optional global-mean block g_mean, LayerNorm + FFN over up to
// 384 channels, residual add of v0) with EdgeWeightAgg neighbor weighting:
// when slot 34 bit 2 is set, neighbor j contributes with weight
// w_j = sqrt(max(diag_h[j], 1e-8)), precomputed into sqrt_diag[j] by the
// stats/encode stages, and the weighted sum is normalized by w_sum. The
// fallback Deg==0 or w_sum<=0 copies v0[i] itself as the neighbor mean,
// matching the CPU forward; without the edge bit the plain v3 mean (and
// its zero-vector deg==0 behaviour) is preserved.
const nedoV4CSRAggLapGlobFFNWGSL = nedoV2UniformStructWGSL + nedoGELUHelperWGSL + `
@group(0) @binding(0) var<uniform> u: NeDOUniforms;
@group(0) @binding(1) var<storage, read> v0: array<f32>;
@group(0) @binding(2) var<storage, read> csr_row_ptr: array<u32>;
@group(0) @binding(3) var<storage, read> csr_col_idx: array<u32>;
@group(0) @binding(4) var<storage, read> weights: array<f32>;
@group(0) @binding(5) var<storage, read> g_mean: array<f32>;
@group(0) @binding(6) var<storage, read> sqrt_diag: array<f32>;
@group(0) @binding(7) var<storage, read_write> v1: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn nedo_v4_csr_agg_lap_glob_ffn(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.num_verts || u.latent_dim == 0u || u.latent_dim > 128u) {
    return;
  }
  let h = u.latent_dim;
  let h4 = 4u * h;
  let lap = (u.laplacian_agg & 1u) != 0u;
  let glob = (u.laplacian_agg & 2u) != 0u;
  let edge = (u.laplacian_agg & 4u) != 0u;
  var agg_in: u32 = h;
  if (lap) {
    agg_in = agg_in + h;
  }
  if (glob) {
    agg_in = agg_in + h;
  }
  if (agg_in == 0u || agg_in > 384u) {
    return;
  }

  var m: array<f32, 384>;
  for (var c: u32 = 0u; c < agg_in; c = c + 1u) {
    m[c] = 0.0;
  }

  let v_base = i * h;
  let start = csr_row_ptr[i];
  let end = csr_row_ptr[i + 1u];
  let deg = end - start;
  if (edge) {
    // EdgeWeightAgg neighbor mean; deg == 0u || w_sum <= 0.0 falls back
    // to v0[i] below, exactly as the CPU forward does.
    if (deg > 0u) {
      var w_sum: f32 = 0.0;
      for (var e: u32 = start; e < end; e = e + 1u) {
        let j = csr_col_idx[e];
        // w_j = sqrt(max(diag_h[j], 1e-8)), precomputed into sqrt_diag[j].
        let w_j = sqrt_diag[j];
        w_sum = w_sum + w_j;
        let nb_base = j * h;
        for (var c: u32 = 0u; c < h; c = c + 1u) {
          m[c] = m[c] + w_j * v0[nb_base + c];
        }
      }
      if (w_sum > 0.0) {
        let inv_w = 1.0 / w_sum;
        for (var c: u32 = 0u; c < h; c = c + 1u) {
          m[c] = m[c] * inv_w;
        }
      } else {
        for (var c: u32 = 0u; c < h; c = c + 1u) {
          m[c] = v0[v_base + c];
        }
      }
    } else {
      for (var c: u32 = 0u; c < h; c = c + 1u) {
        m[c] = v0[v_base + c];
      }
    }
  } else if (deg > 0u) {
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

  if (lap) {
    for (var c: u32 = 0u; c < h; c = c + 1u) {
      m[h + c] = v0[v_base + c] - m[c];
    }
  }
  if (glob) {
    let glob_off = select(h, 2u * h, lap);
    for (var c: u32 = 0u; c < h; c = c + 1u) {
      m[glob_off + c] = g_mean[c];
    }
  }

  var sum: f32 = 0.0;
  for (var c: u32 = 0u; c < agg_in; c = c + 1u) {
    sum = sum + m[c];
  }
  let ln_mean = sum / f32(agg_in);
  var var_sum: f32 = 0.0;
  for (var c: u32 = 0u; c < agg_in; c = c + 1u) {
    let diff = m[c] - ln_mean;
    var_sum = var_sum + diff * diff;
  }
  let inv_std = 1.0 / sqrt(var_sum / f32(agg_in) + u.ln_eps);
  for (var c: u32 = 0u; c < agg_in; c = c + 1u) {
    m[c] = (m[c] - ln_mean) * inv_std * weights[u.off_agg_ln_w + c] + weights[u.off_agg_ln_b + c];
  }

  var out_vec: array<f32, 128>;
  for (var o: u32 = 0u; o < h; o = o + 1u) {
    out_vec[o] = weights[u.off_agg_b2 + o];
  }
  for (var j: u32 = 0u; j < h4; j = j + 1u) {
    var pre = weights[u.off_agg_b1 + j];
    let row1 = u.off_agg_w1 + j * agg_in;
    for (var k: u32 = 0u; k < agg_in; k = k + 1u) {
      pre = pre + weights[row1 + k] * m[k];
    }
    let act = gelu_tanh(pre);
    for (var o: u32 = 0u; o < h; o = o + 1u) {
      out_vec[o] = out_vec[o] + weights[u.off_agg_w2 + o * h4 + j] * act;
    }
  }

  for (var o: u32 = 0u; o < h; o = o + 1u) {
    v1[v_base + o] = v0[v_base + o] + out_vec[o];
  }
}
`

// nedoV4DirNewtonHeadWGSL is the nedo_v4 direction head: the v2/v3
// LayerNorm + MLP direction head extended with a 5th channel d4 (the
// ResidualSkip gate logit) when slot 35 bit 1 is set. dir_out stride is
// derived from the slot-35 bits (5 with ResidualSkip, 4 with LocalScale,
// else 3); d3 is clamped by local_scale_max here as in v3, while d4 is
// stored raw and clamped by nedo_v4_apply_newton_skip, matching the CPU
// forward where raw[4] is clamped at apply time.
const nedoV4DirNewtonHeadWGSL = nedoV2UniformStructWGSL + nedoGELUHelperWGSL + `
@group(0) @binding(0) var<uniform> u: NeDOUniforms;
@group(0) @binding(1) var<storage, read> v1: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> dir_out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn nedo_v4_dir_newton_head(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.num_verts || u.latent_dim == 0u || u.latent_dim > 128u) {
    return;
  }
  let h = u.latent_dim;
  let v_base = i * h;
  let local = (u.local_scale & 1u) != 0u;
  let resid = (u.local_scale & 2u) != 0u;

  var v: array<f32, 128>;
  var sum: f32 = 0.0;
  for (var c: u32 = 0u; c < h; c = c + 1u) {
    let val = v1[v_base + c];
    v[c] = val;
    sum = sum + val;
  }
  let ln_mean = sum / f32(h);
  var var_sum: f32 = 0.0;
  for (var c: u32 = 0u; c < h; c = c + 1u) {
    let diff = v[c] - ln_mean;
    var_sum = var_sum + diff * diff;
  }
  let inv_std = 1.0 / sqrt(var_sum / f32(h) + u.ln_eps);
  for (var c: u32 = 0u; c < h; c = c + 1u) {
    v[c] = (v[c] - ln_mean) * inv_std * weights[u.off_dir_ln_w + c] + weights[u.off_dir_ln_b + c];
  }

  var d0 = weights[u.off_dir_b2 + 0u];
  var d1 = weights[u.off_dir_b2 + 1u];
  var d2 = weights[u.off_dir_b2 + 2u];
  var d3: f32 = 0.0;
  var d4: f32 = 0.0;
  if (local) {
    d3 = weights[u.off_dir_b2 + 3u];
  }
  if (resid) {
    d4 = weights[u.off_dir_b2 + 4u];
  }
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
    if (local) {
      d3 = d3 + weights[u.off_dir_w2 + 3u * h + j] * act;
    }
    if (resid) {
      d4 = d4 + weights[u.off_dir_w2 + 4u * h + j] * act;
    }
  }

  if (resid) {
    let local_scale_max = select(2.0, u.local_scale_max, u.local_scale_max > 0.0);
    let d3_clamped = clamp(d3, -local_scale_max, local_scale_max);
    let out_base = i * 5u;
    dir_out[out_base + 0u] = d0;
    dir_out[out_base + 1u] = d1;
    dir_out[out_base + 2u] = d2;
    dir_out[out_base + 3u] = d3_clamped;
    dir_out[out_base + 4u] = d4;
  } else if (local) {
    let local_scale_max = select(2.0, u.local_scale_max, u.local_scale_max > 0.0);
    let d3_clamped = clamp(d3, -local_scale_max, local_scale_max);
    let out_base = i * 4u;
    dir_out[out_base + 0u] = d0;
    dir_out[out_base + 1u] = d1;
    dir_out[out_base + 2u] = d2;
    dir_out[out_base + 3u] = d3_clamped;
  } else {
    let out_base = i * 3u;
    dir_out[out_base + 0u] = d0;
    dir_out[out_base + 1u] = d1;
    dir_out[out_base + 2u] = d2;
  }
}
`

// nedoV4ApplyNewtonSkipWGSL applies the newton head output per vertex,
// matching the CPU ResidualSkip branch: with s_new in scale_state[0] (set
// by nedo_scale_finalize) and rms_p in scale_state[4],
// u_i = s_new * exp(clamp(r3, -lmax, lmax)),
// alpha = 0.5 / (1 + exp(-clamp(r4, -12, 12))),
// dx_pred[i] = u_i * rms_p * r[0..2] - alpha * p_curr[i],
// where r3 is the clamped local-scale channel and r4 the residual gate
// logit stored in dir_out (stride 5). Without ResidualSkip it falls back
// to the v3 local-scale apply (u_i * r[0..2]) and without LocalScale to
// the v1 apply (s_new * r[0..2]).
const nedoV4ApplyNewtonSkipWGSL = nedoV2UniformStructWGSL + `
@group(0) @binding(0) var<uniform> u: NeDOUniforms;
@group(0) @binding(1) var<storage, read> dir_out: array<f32>;
@group(0) @binding(2) var<storage, read> scale_state: array<f32>;
@group(0) @binding(3) var<storage, read> p_curr: array<f32>;
@group(0) @binding(4) var<storage, read_write> dx_pred: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn nedo_v4_apply_newton_skip(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.num_verts) {
    return;
  }
  let local = (u.local_scale & 1u) != 0u;
  let resid = (u.local_scale & 2u) != 0u;
  var stride: u32 = 3u;
  if (local) {
    stride = 4u;
  }
  if (resid) {
    stride = 5u;
  }
  let out_base = i * stride;
  let r0 = dir_out[out_base + 0u];
  let r1 = dir_out[out_base + 1u];
  let r2 = dir_out[out_base + 2u];
  var r3: f32 = 0.0;
  var r4: f32 = 0.0;
  if (local) {
    r3 = dir_out[out_base + 3u];
  }
  if (resid) {
    r4 = dir_out[out_base + 4u];
  }
  let local_scale_max = select(2.0, u.local_scale_max, u.local_scale_max > 0.0);
  let s_new = scale_state[0];
  let u_i = s_new * exp(clamp(r3, -local_scale_max, local_scale_max));
  let base3 = i * 3u;
  if (resid) {
    let rms_p = scale_state[4];
    let alpha = 0.5 / (1.0 + exp(-clamp(r4, -12.0, 12.0)));
    dx_pred[base3 + 0u] = u_i * rms_p * r0 - alpha * p_curr[base3 + 0u];
    dx_pred[base3 + 1u] = u_i * rms_p * r1 - alpha * p_curr[base3 + 1u];
    dx_pred[base3 + 2u] = u_i * rms_p * r2 - alpha * p_curr[base3 + 2u];
  } else if (local) {
    dx_pred[base3 + 0u] = u_i * r0;
    dx_pred[base3 + 1u] = u_i * r1;
    dx_pred[base3 + 2u] = u_i * r2;
  } else {
    dx_pred[base3 + 0u] = s_new * r0;
    dx_pred[base3 + 1u] = s_new * r1;
    dx_pred[base3 + 2u] = s_new * r2;
  }
}
`

// nedoGlobalMeanWGSL reduces the current latent buffer v_in [num_verts, h]
// to one global mean per channel, g_mean[c] = (1/N) * sum_i v_in[i*h + c],
// matching the CPU forward's per-layer vBar computation for GlobalContext.
// A single 128-thread workgroup is dispatched: lane c owns channel c
// (latent_dim <= 128) and accumulates that channel in vertex order, so the
// summation order matches the CPU loop exactly.
const nedoGlobalMeanWGSL = nedoV2UniformStructWGSL + `
@group(0) @binding(0) var<uniform> u: NeDOUniforms;
@group(0) @binding(1) var<storage, read> v_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> g_mean: array<f32>;

@compute @workgroup_size(128, 1, 1)
fn nedo_global_mean(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  if (c >= u.latent_dim || u.num_verts == 0u) {
    return;
  }
  var sum: f32 = 0.0;
  for (var i: u32 = 0u; i < u.num_verts; i = i + 1u) {
    sum = sum + v_in[i * u.latent_dim + c];
  }
  g_mean[c] = sum / f32(u.num_verts);
}
`

// nedoCSRAggLapGlobFFNWGSL is the nedo_v3 aggregation layer. Like
// nedo_csr_agg_lap_ffn it computes the neighbor mean of v0 over the CSR
// graph, but the aggregation input additionally carries the per-channel
// global mean produced by nedo_global_mean (binding 5, g_mean), giving
// agg_in = h (mean), 2*h (+ v - mean when LaplacianAgg, or + g_mean when
// GlobalContext) or 3*h (both), up to 384 channels at latent_dim 128.
// Slot 34 is decoded as a bitmask: bit 0 = LaplacianAgg, bit 1 =
// GlobalContext. The block layout matches the CPU forward exactly:
// [neighbor_mean, v - neighbor_mean (laplacian), g_mean (global)].
const nedoCSRAggLapGlobFFNWGSL = nedoV2UniformStructWGSL + nedoGELUHelperWGSL + `
@group(0) @binding(0) var<uniform> u: NeDOUniforms;
@group(0) @binding(1) var<storage, read> v0: array<f32>;
@group(0) @binding(2) var<storage, read> csr_row_ptr: array<u32>;
@group(0) @binding(3) var<storage, read> csr_col_idx: array<u32>;
@group(0) @binding(4) var<storage, read> weights: array<f32>;
@group(0) @binding(5) var<storage, read> g_mean: array<f32>;
@group(0) @binding(6) var<storage, read_write> v1: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn nedo_csr_agg_lap_glob_ffn(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.num_verts || u.latent_dim == 0u || u.latent_dim > 128u) {
    return;
  }
  let h = u.latent_dim;
  let h4 = 4u * h;
  let lap = (u.laplacian_agg & 1u) != 0u;
  let glob = (u.laplacian_agg & 2u) != 0u;
  var agg_in: u32 = h;
  if (lap) {
    agg_in = agg_in + h;
  }
  if (glob) {
    agg_in = agg_in + h;
  }
  if (agg_in == 0u || agg_in > 384u) {
    return;
  }

  var m: array<f32, 384>;
  for (var c: u32 = 0u; c < agg_in; c = c + 1u) {
    m[c] = 0.0;
  }

  let v_base = i * h;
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

  // Aggregation input blocks, in CPU order: the first h channels hold the
  // neighbor mean above, the next h hold v - mean (Laplacian), and the
  // trailing h hold the global per-channel mean g_mean (GlobalContext).
  if (lap) {
    for (var c: u32 = 0u; c < h; c = c + 1u) {
      m[h + c] = v0[v_base + c] - m[c];
    }
  }
  if (glob) {
    let glob_off = select(h, 2u * h, lap);
    for (var c: u32 = 0u; c < h; c = c + 1u) {
      m[glob_off + c] = g_mean[c];
    }
  }

  // LayerNorm over agg_in channels (h, 2*h or 3*h depending on the flags).
  var sum: f32 = 0.0;
  for (var c: u32 = 0u; c < agg_in; c = c + 1u) {
    sum = sum + m[c];
  }
  let ln_mean = sum / f32(agg_in);
  var var_sum: f32 = 0.0;
  for (var c: u32 = 0u; c < agg_in; c = c + 1u) {
    let diff = m[c] - ln_mean;
    var_sum = var_sum + diff * diff;
  }
  let inv_std = 1.0 / sqrt(var_sum / f32(agg_in) + u.ln_eps);
  for (var c: u32 = 0u; c < agg_in; c = c + 1u) {
    m[c] = (m[c] - ln_mean) * inv_std * weights[u.off_agg_ln_w + c] + weights[u.off_agg_ln_b + c];
  }

  // Streaming FFN (agg_in -> 4*h -> h) for this one aggregation layer.
  var out_vec: array<f32, 128>;
  for (var o: u32 = 0u; o < h; o = o + 1u) {
    out_vec[o] = weights[u.off_agg_b2 + o];
  }
  for (var j: u32 = 0u; j < h4; j = j + 1u) {
    var pre = weights[u.off_agg_b1 + j];
    let row1 = u.off_agg_w1 + j * agg_in;
    for (var k: u32 = 0u; k < agg_in; k = k + 1u) {
      pre = pre + weights[row1 + k] * m[k];
    }
    let act = gelu_tanh(pre);
    for (var o: u32 = 0u; o < h; o = o + 1u) {
      out_vec[o] = out_vec[o] + weights[u.off_agg_w2 + o * h4 + j] * act;
    }
  }

  for (var o: u32 = 0u; o < h; o = o + 1u) {
    v1[v_base + o] = v0[v_base + o] + out_vec[o];
  }
}
`
