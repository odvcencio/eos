package vulkan

import _ "embed"

//go:generate glslangValidator -V --target-env vulkan1.1 -Os -o glimmer_nvfp4.spv glimmer_nvfp4.comp
//go:generate glslangValidator -V --target-env vulkan1.1 -Os -o glimmer_nvfp4_subgroup.spv glimmer_nvfp4_subgroup.comp

//go:embed glimmer_nvfp4.spv
var glimmerNVFP4SPIRV []byte

//go:embed glimmer_nvfp4_subgroup.spv
var glimmerNVFP4SubgroupSPIRV []byte

// GlimmerNVFP4SPIRVBytes returns the portable Vulkan 1.1 SPIR-V bytes for NVFP4 + Q4 KV GQA.
func GlimmerNVFP4SPIRVBytes() []byte { return glimmerNVFP4SPIRV }

// GlimmerNVFP4SubgroupSPIRVBytes returns the subgroup-accelerated SPIR-V bytes for NVFP4 + Q4 KV GQA.
func GlimmerNVFP4SubgroupSPIRVBytes() []byte { return glimmerNVFP4SubgroupSPIRV }
