package vulkan

import _ "embed"

//go:generate glslangValidator -V --target-env vulkan1.1 -Os -o recurrent_moe_linear.spv recurrent_moe_linear.comp
//go:generate glslangValidator -V --target-env vulkan1.1 -Os -o recurrent_moe_linear_subgroup.spv recurrent_moe_linear_subgroup.comp
//go:generate glslangValidator -V --target-env vulkan1.1 -Os -o recurrent_moe_moe_tq3.spv recurrent_moe_moe_tq3.comp
//go:generate glslangValidator -V --target-env vulkan1.1 -Os -o recurrent_moe_moe_tq3_subgroup.spv recurrent_moe_moe_tq3_subgroup.comp
//go:generate glslangValidator -V --target-env vulkan1.1 -Os -o recurrent_moe_state_vocab.spv recurrent_moe_state_vocab.comp

//go:embed recurrent_moe_linear.spv
var recurrentMoELinearSPIRV []byte

//go:embed recurrent_moe_linear_subgroup.spv
var recurrentMoELinearSubgroupSPIRV []byte

//go:embed recurrent_moe_moe_tq3.spv
var recurrentMoEMoETQ3SPIRV []byte

//go:embed recurrent_moe_moe_tq3_subgroup.spv
var recurrentMoEMoETQ3SubgroupSPIRV []byte

//go:embed recurrent_moe_state_vocab.spv
var recurrentMoEStateVocabSPIRV []byte

// RecurrentMoESPIRVModule describes one embedded Vulkan 1.1 SPIR-V compute module.
type RecurrentMoESPIRVModule struct {
	Name  string
	Bytes []byte
}

// RecurrentMoESPIRVShaders returns all 3 embedded Vulkan 1.1 SPIR-V modules implementing
// Eos's custom RecurrentMoE-35B-A3B kernels (ResidualMix, Q4, BF16 Shared/Router/Multi-LoRA,
// TQ3 Hadamard MoE, DeltaNet, IndexedAttention, PLE, Top-64/Online-Softmax/Selected).
func RecurrentMoESPIRVShaders() []RecurrentMoESPIRVModule {
	return []RecurrentMoESPIRVModule{
		{Name: "recurrent_moe_linear", Bytes: recurrentMoELinearSPIRV},
		{Name: "recurrent_moe_moe_tq3", Bytes: recurrentMoEMoETQ3SPIRV},
		{Name: "recurrent_moe_state_vocab", Bytes: recurrentMoEStateVocabSPIRV},
	}
}

// RecurrentMoESubgroupSPIRVShaders returns the GL_KHR_shader_subgroup_arithmetic-accelerated
// Vulkan 1.1 SPIR-V modules used automatically when the adapter advertises
// VK_SUBGROUP_FEATURE_ARITHMETIC_BIT with subgroupSize == 32.
func RecurrentMoESubgroupSPIRVShaders() []RecurrentMoESPIRVModule {
	return []RecurrentMoESPIRVModule{
		{Name: "recurrent_moe_linear_subgroup", Bytes: recurrentMoELinearSubgroupSPIRV},
		{Name: "recurrent_moe_moe_tq3_subgroup", Bytes: recurrentMoEMoETQ3SubgroupSPIRV},
	}
}
