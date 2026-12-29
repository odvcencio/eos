package metal

import (
	_ "embed"
	"strings"
)

//go:embed muse_glimmer.metal
var museGlimmerMetalSource string

//go:embed kuda_glimmer.metal
var kudaGlimmerSource string

// KudaGlimmerMetalSource inserts the generated functions after the shared
// reduction primitive and before the first Metal kernel that calls them.
func KudaGlimmerMetalSource() string {
	return strings.Replace(museGlimmerMetalSource, "// EOS_KUDA_GLIMMER", kudaGlimmerSource, 1)
}

func MuseGlimmerMetalSource() string { return museGlimmerMetalSource }

func MuseGlimmerMetalKernels() []MetalKernelSpec {
	entries := []string{
		"glimmer_metal_embed_dequant", "glimmer_metal_embed_norm_prenorm", "glimmer_metal_postnorm_add_prenorm",
		"glimmer_metal_nvfp4_gemv", "glimmer_metal_nvfp4_qkv_gate_gemv", "glimmer_metal_nvfp4_gate_up_swiglu_gemv",
		"glimmer_metal_nvfp4_lmhead_argmax_s1", "glimmer_metal_nvfp4_lmhead_argmax_s2",
		"glimmer_metal_qk_norm_rope_kv_append_dev", "glimmer_metal_gqa_decode_split_dev", "glimmer_metal_gqa_decode_merge_gate_dev",
		"glimmer_metal_embed_dequant_batch", "glimmer_metal_rmsnorm_batch", "glimmer_metal_postnorm_res_add_batch",
		"glimmer_metal_nvfp4_gemm_b8", "glimmer_metal_nvfp4_qkv_gate_b8", "glimmer_metal_nvfp4_gate_up_swiglu_b8",
		"glimmer_metal_qk_norm_rope_kv_append_batch_dev", "glimmer_metal_gqa_prefill_gate_batch_dev",
		"glimmer_metal_argmax_batch_s1", "glimmer_metal_argmax_batch_s2",
		"glimmer_metal_qk_norm_rope_kv_append_q4", "glimmer_metal_gqa_decode_split_q4_dev",
		"glimmer_metal_f32_to_f16",
		"glimmer_metal_nvfp4_gemv_h", "glimmer_metal_nvfp4_qkv_gate_gemv_h",
		"glimmer_metal_nvfp4_gate_up_swiglu_gemv_h", "glimmer_metal_nvfp4_lmhead_argmax_s1_h",
		"glimmer_metal_nvfp4_gemm_b8_mma", "glimmer_metal_nvfp4_qkv_gate_b8_mma",
		"glimmer_metal_nvfp4_gate_up_swiglu_b8_mma",
		"glimmer_metal_nvfp4_gemm_b64_mma", "glimmer_metal_nvfp4_qkv_gate_b64_mma",
		"glimmer_metal_nvfp4_gate_up_swiglu_b64_mma", "glimmer_metal_qk_norm_rope_kv_append_q4_batch_dev",
		"glimmer_metal_gqa_prefill_gate_q4_batch_dev", "glimmer_metal_copy_f32",
		"glimmer_metal_qk_norm_rope_kv_append_slots", "glimmer_metal_gqa_decode_gate_slots",
		"glimmer_metal_qk_norm_rope_kv_append_q4_slots", "glimmer_metal_gqa_decode_gate_q4_slots",
		"glimmer_metal_nvfp4_lmhead_argmax_b8_mma",
		"glimmer_metal_gqa_prefill_fa2_batch_dev", "glimmer_metal_gqa_prefill_fa2_q4_batch_dev",
	}
	kernels := make([]MetalKernelSpec, len(entries))
	for i, entry := range entries {
		kernels[i] = MetalKernelSpec{Name: entry, Entry: entry, Source: museGlimmerMetalSource}
	}
	return kernels
}

func LookupMuseGlimmerMetalKernel(name string) (MetalKernelSpec, bool) {
	for _, spec := range MuseGlimmerMetalKernels() {
		if spec.Name == name {
			return spec, true
		}
	}
	return MetalKernelSpec{}, false
}
