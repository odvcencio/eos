package vulkan

import _ "embed"

//go:generate glslangValidator -V --target-env vulkan1.1 -Os -o qwen4_linear.spv qwen4_linear.comp
//go:generate glslangValidator -V --target-env vulkan1.1 -Os -o qwen4_moe_tq3.spv qwen4_moe_tq3.comp
//go:generate glslangValidator -V --target-env vulkan1.1 -Os -o qwen4_state_vocab.spv qwen4_state_vocab.comp

//go:embed qwen4_linear.spv
var qwen4LinearSPIRV []byte

//go:embed qwen4_moe_tq3.spv
var qwen4MoETQ3SPIRV []byte

//go:embed qwen4_state_vocab.spv
var qwen4StateVocabSPIRV []byte

// Qwen4SPIRVModule describes one embedded Vulkan 1.1 SPIR-V compute module.
type Qwen4SPIRVModule struct {
	Name  string
	Bytes []byte
}

// Qwen4SPIRVShaders returns all 3 embedded Vulkan 1.1 SPIR-V modules implementing
// Eos's custom Qwen4-35B-A3B kernels (ResidualMix, Q4, BF16 Shared/Router/Multi-LoRA,
// TQ3 Hadamard MoE, DeltaNet, IndexedAttention, PLE, Top-64/Online-Softmax/Selected).
func Qwen4SPIRVShaders() []Qwen4SPIRVModule {
	return []Qwen4SPIRVModule{
		{Name: "qwen4_linear", Bytes: qwen4LinearSPIRV},
		{Name: "qwen4_moe_tq3", Bytes: qwen4MoETQ3SPIRV},
		{Name: "qwen4_state_vocab", Bytes: qwen4StateVocabSPIRV},
	}
}
