package vulkan

import _ "embed"

//go:generate glslangValidator -V --target-env vulkan1.1 -Os -o nedo_infer_subgroup.spv nedo_infer_subgroup.comp

//go:embed nedo_infer.comp
var nedoVulkanShader string

//go:embed nedo_infer_subgroup.comp
var nedoVulkanSubgroupShader string

//go:embed nedo_infer_subgroup.spv
var nedoVulkanSubgroupSPIRV []byte

//go:embed recurrent_moe_linear_subgroup.comp
var recurrentMoESubgroupShader string

// NeDOVulkanShaderSource returns the embedded NeDO compute shader source.
func NeDOVulkanShaderSource() string { return nedoVulkanShader }

// NeDOVulkanSubgroupShaderSource returns the embedded subgroup-accelerated NeDO shader source.
func NeDOVulkanSubgroupShaderSource() string { return nedoVulkanSubgroupShader }

// NeDOVulkanSubgroupSPIRVBytes returns the compiled subgroup-accelerated NeDO SPIR-V module.
func NeDOVulkanSubgroupSPIRVBytes() []byte { return nedoVulkanSubgroupSPIRV }

// RecurrentMoESubgroupShaderSource returns the embedded subgroup linear compute shader source.
func RecurrentMoESubgroupShaderSource() string { return recurrentMoESubgroupShader }

// VulkanShaderSpec describes an embedded GLSL compute shader.
type VulkanShaderSpec struct {
	Name   string
	Source string
}

// NeDOVulkanShaderSpec returns the NeDO compute shader specification.
func NeDOVulkanShaderSpec() VulkanShaderSpec {
	return VulkanShaderSpec{Name: "nedo_infer", Source: nedoVulkanShader}
}

// RecurrentMoESubgroupShaderSpec returns the recurrent MoE subgroup shader specification.
func RecurrentMoESubgroupShaderSpec() VulkanShaderSpec {
	return VulkanShaderSpec{Name: "recurrent_moe_linear_subgroup", Source: recurrentMoESubgroupShader}
}

// VulkanComputeShaderSources returns the shader sources covered by this registry.
func VulkanComputeShaderSources() []VulkanShaderSpec {
	return []VulkanShaderSpec{NeDOVulkanShaderSpec(), RecurrentMoESubgroupShaderSpec()}
}

// VulkanComputeShaderSpec looks up an embedded compute shader by name.
func VulkanComputeShaderSpec(name string) (VulkanShaderSpec, bool) {
	for _, shader := range VulkanComputeShaderSources() {
		if shader.Name == name {
			return shader, true
		}
	}
	return VulkanShaderSpec{}, false
}

// VulkanComputeShaderSource looks up an embedded compute shader source by name.
func VulkanComputeShaderSource(name string) (string, bool) {
	shader, ok := VulkanComputeShaderSpec(name)
	return shader.Source, ok
}
