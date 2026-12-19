package metal

import _ "embed"

//go:embed muse_glimmer_dflash.metal
var museGlimmerDFlashMetalSource string

func MuseGlimmerDFlashMetalSource() string { return museGlimmerDFlashMetalSource }

func MuseGlimmerDFlashMetalKernels() []MetalKernelSpec {
 names := []string{"dflash_metal_bf16_gemm_f32", "dflash_metal_nvfp4_gemm_f32", "dflash_metal_rmsnorm_f32", "dflash_metal_dynamic_conv_f32", "dflash_metal_res_add_f32", "dflash_metal_swiglu_f32", "dflash_metal_copy_f32", "dflash_metal_noncausal_gqa_f32", "dflash_metal_lmhead_topk_s1", "dflash_metal_lmhead_topk_s2"}
 out := make([]MetalKernelSpec, len(names)); for i,n := range names { out[i]=MetalKernelSpec{Name:n,Entry:n,Source:museGlimmerDFlashMetalSource} }; return out
}
