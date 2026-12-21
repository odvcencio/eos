package nemotronh

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
)

// LayerType identifies the mixer type of a single NemotronH decoder block.
type LayerType string

const (
	LayerMamba     LayerType = "mamba"
	LayerMoE       LayerType = "moe"
	LayerAttention LayerType = "attention"
	LayerMLP       LayerType = "mlp"
)

// FlexIntSlice decodes either a single JSON integer (e.g. 11) or a JSON array of ints (e.g. [2, 11]).
type FlexIntSlice []int

func (f *FlexIntSlice) UnmarshalJSON(data []byte) error {
	if len(data) == 0 || string(data) == "null" {
		*f = nil
		return nil
	}
	var single int
	if err := json.Unmarshal(data, &single); err == nil {
		*f = []int{single}
		return nil
	}
	var arr []int
	if err := json.Unmarshal(data, &arr); err != nil {
		return fmt.Errorf("nemotronh: invalid int or []int: %s", string(data))
	}
	*f = arr
	return nil
}

// QuantizationMeta holds affine quantization metadata from MLX/HF config.json.
type QuantizationMeta struct {
	GroupSize int    `json:"group_size"`
	Bits      int    `json:"bits"`
	Mode      string `json:"mode"`
}

// NemotronHConfig matches NVIDIA's NemotronHConfig (including Cascade-3-30B-A3B).
type NemotronHConfig struct {
	ModelType                       string            `json:"model_type"`
	Architectures                   []string          `json:"architectures,omitempty"`
	HiddenSize                      int               `json:"hidden_size"`
	NumHiddenLayers                 int               `json:"num_hidden_layers"`
	HybridOverridePattern           string            `json:"hybrid_override_pattern"`
	VocabSize                       int               `json:"vocab_size"`
	MaxPositionEmbeddings           int               `json:"max_position_embeddings"`
	IntermediateSize                int               `json:"intermediate_size"`
	MambaNumHeads                   int               `json:"mamba_num_heads"`
	MambaHeadDim                    int               `json:"mamba_head_dim"`
	SSMStateSize                    int               `json:"ssm_state_size"`
	NGroups                         int               `json:"n_groups"`
	ConvKernel                      int               `json:"conv_kernel"`
	ChunkSize                       int               `json:"chunk_size"`
	UseConvBias                     bool              `json:"use_conv_bias"`
	MambaHiddenAct                  string            `json:"mamba_hidden_act"`
	MambaProjBias                   bool              `json:"mamba_proj_bias,omitempty"`
	UseBias                         bool              `json:"use_bias"`
	TimeStepLimit                   [2]float64        `json:"time_step_limit"`
	TimeStepMin                     float64           `json:"time_step_min"`
	TimeStepMax                     float64           `json:"time_step_max"`
	TimeStepFloor                   float64           `json:"time_step_floor"`
	NRoutedExperts                  int               `json:"n_routed_experts"`
	NumExpertsPerTok                int               `json:"num_experts_per_tok"`
	MoeIntermediateSize             int               `json:"moe_intermediate_size"`
	MoeSharedExpertIntermediateSize int               `json:"moe_shared_expert_intermediate_size"`
	NGroup                          int               `json:"n_group"`
	TopkGroup                       int               `json:"topk_group"`
	NormTopkProb                    bool              `json:"norm_topk_prob"`
	RoutedScalingFactor             float64           `json:"routed_scaling_factor"`
	MLPBias                         bool              `json:"mlp_bias"`
	MLPHiddenAct                    string            `json:"mlp_hidden_act"`
	NumAttentionHeads               int               `json:"num_attention_heads"`
	NumKeyValueHeads                int               `json:"num_key_value_heads"`
	HeadDim                         int               `json:"head_dim"`
	AttentionBias                   bool              `json:"attention_bias"`
	NormEps                         float64           `json:"norm_eps"`
	LayerNormEpsilon                float64           `json:"layer_norm_epsilon"`
	ResidualInFP32                  bool              `json:"residual_in_fp32"`
	TieWordEmbeddings               bool              `json:"tie_word_embeddings"`
	EOSTokenIDRaw                   FlexIntSlice      `json:"eos_token_id,omitempty"`
	EOSTokenID                      int               `json:"-"`
	EOSTokenIDs                     []int             `json:"-"`
	BOSTokenID                      int               `json:"bos_token_id,omitempty"`
	Quantization                    *QuantizationMeta `json:"quantization,omitempty"`
	LayersBlockType                 []LayerType       `json:"-"`
}

// DefaultCascade3Config returns the exact configuration for nvidia/Nemotron-Labs-Cascade-3-30B-A3B.
func DefaultCascade3Config() NemotronHConfig {
	cfg := NemotronHConfig{
		ModelType:                       "nemotron_h",
		Architectures:                   []string{"NemotronHForCausalLM"},
		HiddenSize:                      2688,
		NumHiddenLayers:                 52,
		HybridOverridePattern:           "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
		VocabSize:                       131072,
		MaxPositionEmbeddings:           1048576,
		IntermediateSize:                1856,
		MambaNumHeads:                   64,
		MambaHeadDim:                    64,
		SSMStateSize:                    128,
		NGroups:                         8,
		ConvKernel:                      4,
		ChunkSize:                       128,
		UseConvBias:                     true,
		MambaHiddenAct:                  "silu",
		UseBias:                         false,
		TimeStepLimit:                   [2]float64{0.0, math.Inf(1)},
		TimeStepMin:                     0.001,
		TimeStepMax:                     0.1,
		TimeStepFloor:                   1e-4,
		NRoutedExperts:                  128,
		NumExpertsPerTok:                6,
		MoeIntermediateSize:             1856,
		MoeSharedExpertIntermediateSize: 3712,
		NGroup:                          1,
		TopkGroup:                       1,
		NormTopkProb:                    true,
		RoutedScalingFactor:             2.5,
		MLPBias:                         false,
		MLPHiddenAct:                    "relu2",
		NumAttentionHeads:               32,
		NumKeyValueHeads:                2,
		HeadDim:                         128,
		AttentionBias:                   false,
		NormEps:                         1e-5,
		LayerNormEpsilon:                1e-5,
		ResidualInFP32:                  true,
		TieWordEmbeddings:               false,
	}
	cfg.LayersBlockType, _ = ParseHybridPattern(cfg.HybridOverridePattern)
	return cfg
}

// ParseHybridPattern parses a NemotronH hybrid_override_pattern string.
//   - 'M' = Mamba-2
//   - 'E' = ReLU^2 MoE
//   - '*' = Attention (NoPE GQA)
//   - '-' = Dense MLP (ReLU^2)
func ParseHybridPattern(pattern string) ([]LayerType, error) {
	if len(pattern) == 0 {
		return nil, fmt.Errorf("nemotronh: empty hybrid_override_pattern")
	}
	out := make([]LayerType, len(pattern))
	for i := 0; i < len(pattern); i++ {
		switch pattern[i] {
		case 'M':
			out[i] = LayerMamba
		case 'E':
			out[i] = LayerMoE
		case '*':
			out[i] = LayerAttention
		case '-':
			out[i] = LayerMLP
		default:
			return nil, fmt.Errorf("nemotronh: invalid hybrid_override_pattern char %q at index %d", pattern[i], i)
		}
	}
	return out, nil
}

// PatternCounts holds layer counts by mixer type.
type PatternCounts struct {
	Mamba     int `json:"mamba"`
	MoE       int `json:"moe"`
	Attention int `json:"attention"`
	MLP       int `json:"mlp"`
}

// CountLayers returns the number of Mamba-2, MoE, Attention, and MLP layers in the config.
func (c *NemotronHConfig) CountLayers() (PatternCounts, error) {
	types, err := ParseHybridPattern(c.HybridOverridePattern)
	if err != nil {
		return PatternCounts{}, err
	}
	var pc PatternCounts
	for _, t := range types {
		switch t {
		case LayerMamba:
			pc.Mamba++
		case LayerMoE:
			pc.MoE++
		case LayerAttention:
			pc.Attention++
		case LayerMLP:
			pc.MLP++
		}
	}
	return pc, nil
}

// MambaIntermediateSize returns mamba_num_heads * mamba_head_dim.
func (c *NemotronHConfig) MambaIntermediateSize() int {
	return c.MambaNumHeads * c.MambaHeadDim
}

// MambaGroupSize returns intermediate_size / n_groups.
func (c *NemotronHConfig) MambaGroupSize() int {
	if c.NGroups <= 0 {
		return 0
	}
	return c.MambaIntermediateSize() / c.NGroups
}

// MambaConvDim returns intermediate_size + 2 * n_groups * ssm_state_size.
func (c *NemotronHConfig) MambaConvDim() int {
	return c.MambaIntermediateSize() + 2*c.NGroups*c.SSMStateSize
}

// MambaInProjDim returns intermediate_size + conv_dim + mamba_num_heads.
func (c *NemotronHConfig) MambaInProjDim() int {
	return c.MambaIntermediateSize() + c.MambaConvDim() + c.MambaNumHeads
}

// EffectiveRMSNormEps returns layer_norm_epsilon if positive, else norm_eps, else 1e-5.
func (c *NemotronHConfig) EffectiveRMSNormEps() float32 {
	if c.LayerNormEpsilon > 0 {
		return float32(c.LayerNormEpsilon)
	}
	if c.NormEps > 0 {
		return float32(c.NormEps)
	}
	return 1e-5
}

// EffectiveTimeStepLimit returns (min, max) clamp limits for softplus(dt + dt_bias).
func (c *NemotronHConfig) EffectiveTimeStepLimit() (minVal, maxVal float32) {
	minVal = float32(c.TimeStepLimit[0])
	if c.TimeStepLimit[1] <= 0 || math.IsInf(c.TimeStepLimit[1], 1) || math.IsNaN(c.TimeStepLimit[1]) {
		maxVal = float32(math.Inf(1))
	} else {
		maxVal = float32(c.TimeStepLimit[1])
	}
	return minVal, maxVal
}

// Validate checks structural consistency of the config.
func (c *NemotronHConfig) Validate() error {
	types, err := ParseHybridPattern(c.HybridOverridePattern)
	if err != nil {
		return err
	}
	if c.NumHiddenLayers != len(types) {
		return fmt.Errorf("nemotronh: num_hidden_layers=%d != len(hybrid_override_pattern)=%d", c.NumHiddenLayers, len(types))
	}
	if c.HiddenSize <= 0 {
		return fmt.Errorf("nemotronh: hidden_size must be > 0")
	}
	pc, _ := c.CountLayers()
	if pc.Mamba > 0 {
		if c.MambaNumHeads <= 0 || c.MambaHeadDim <= 0 || c.SSMStateSize <= 0 || c.NGroups <= 0 || c.ConvKernel <= 0 {
			return fmt.Errorf("nemotronh: invalid mamba dimensions")
		}
		if c.MambaNumHeads%c.NGroups != 0 {
			return fmt.Errorf("nemotronh: mamba_num_heads=%d must be divisible by n_groups=%d", c.MambaNumHeads, c.NGroups)
		}
		if c.MambaIntermediateSize()%c.NGroups != 0 {
			return fmt.Errorf("nemotronh: mamba intermediate_size=%d must be divisible by n_groups=%d", c.MambaIntermediateSize(), c.NGroups)
		}
		if c.ChunkSize <= 0 {
			c.ChunkSize = 128
		}
	}
	if pc.Attention > 0 {
		if c.NumAttentionHeads <= 0 || c.NumKeyValueHeads <= 0 || c.HeadDim <= 0 {
			return fmt.Errorf("nemotronh: invalid attention dimensions")
		}
		if c.NumAttentionHeads%c.NumKeyValueHeads != 0 {
			return fmt.Errorf("nemotronh: num_attention_heads=%d must be divisible by num_key_value_heads=%d", c.NumAttentionHeads, c.NumKeyValueHeads)
		}
	}
	if pc.MoE > 0 {
		if c.NRoutedExperts <= 0 || c.NumExpertsPerTok <= 0 || c.NumExpertsPerTok > c.NRoutedExperts {
			return fmt.Errorf("nemotronh: invalid moe expert counts")
		}
		if c.MoeIntermediateSize <= 0 {
			return fmt.Errorf("nemotronh: moe_intermediate_size must be > 0")
		}
		if c.NGroup <= 0 {
			c.NGroup = 1
		}
		if c.TopkGroup <= 0 {
			c.TopkGroup = c.NGroup
		}
		if c.NRoutedExperts%c.NGroup != 0 {
			return fmt.Errorf("nemotronh: n_routed_experts=%d must be divisible by n_group=%d", c.NRoutedExperts, c.NGroup)
		}
		if c.TopkGroup > c.NGroup {
			return fmt.Errorf("nemotronh: topk_group=%d > n_group=%d", c.TopkGroup, c.NGroup)
		}
	}
	c.LayersBlockType = types
	return nil
}

// StateMemoryStats summarizes O(1) Mamba-2 state and per-token NoPE GQA KV cache memory.
type StateMemoryStats struct {
	MambaLayers         int     `json:"mamba_layers"`
	AttentionLayers     int     `json:"attention_layers"`
	MambaSSMBytesFP32   int64   `json:"mamba_ssm_bytes_fp32"`
	MambaConvBytesFP32  int64   `json:"mamba_conv_bytes_fp32"`
	MambaTotalBytesFP32 int64   `json:"mamba_total_bytes_fp32"`
	MambaTotalBytesFP16 int64   `json:"mamba_total_bytes_fp16"`
	KVBytesPerTokQ4     int64   `json:"kv_bytes_per_tok_q4"`
	KVBytesPerTokFP16   int64   `json:"kv_bytes_per_tok_fp16"`
	Q4Total1MiBTokMiB   float64 `json:"q4_total_1m_tok_mib"`
	FP16Total1MiBTokMiB float64 `json:"fp16_total_1m_tok_mib"`
}

// EstimateStateMemory computes exact byte requirements for the hybrid state cache.
// Q4 KV layout matches EOSKV1: group size 16, symmetric 4-bit nibbles + IEEE FP16 scale.
// Per head per token: head_dim/2 code bytes + (head_dim/16)*2 scale bytes.
func (c *NemotronHConfig) EstimateStateMemory() StateMemoryStats {
	pc, _ := c.CountLayers()
	ssmElems := int64(c.MambaNumHeads) * int64(c.MambaHeadDim) * int64(c.SSMStateSize)
	convElems := int64(c.MambaConvDim()) * int64(c.ConvKernel)
	mSSM32 := int64(pc.Mamba) * ssmElems * 4
	mConv32 := int64(pc.Mamba) * convElems * 4

	codeBytesPerHead := int64(c.HeadDim) / 2
	scaleBytesPerHead := int64((c.HeadDim + 15) / 16 * 2)
	kvBytesPerTokQ4 := int64(pc.Attention) * 2 * int64(c.NumKeyValueHeads) * (codeBytesPerHead + scaleBytesPerHead)
	kvBytesPerTokFP16 := int64(pc.Attention) * 2 * int64(c.NumKeyValueHeads) * int64(c.HeadDim) * 2

	const oneM = int64(1 << 20)
	return StateMemoryStats{
		MambaLayers:         pc.Mamba,
		AttentionLayers:     pc.Attention,
		MambaSSMBytesFP32:   mSSM32,
		MambaConvBytesFP32:  mConv32,
		MambaTotalBytesFP32: mSSM32 + mConv32,
		MambaTotalBytesFP16: (mSSM32 + mConv32) / 2,
		KVBytesPerTokQ4:     kvBytesPerTokQ4,
		KVBytesPerTokFP16:   kvBytesPerTokFP16,
		Q4Total1MiBTokMiB:   float64(mSSM32+mConv32+kvBytesPerTokQ4*oneM) / float64(oneM),
		FP16Total1MiBTokMiB: float64(mSSM32+mConv32+kvBytesPerTokFP16*oneM) / float64(oneM),
	}
}

// ParseConfigJSON decodes a HuggingFace config.json into NemotronHConfig.
// Supports time_step_limit containing string "inf" or null for +Inf.
func ParseConfigJSON(data []byte) (NemotronHConfig, error) {
	cfg := DefaultCascade3Config()
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return NemotronHConfig{}, fmt.Errorf("nemotronh: parse config json: %w", err)
	}
	// Handle non-numeric time_step_limit values (e.g., [0.0, "inf"] or [0.0, null]).
	if tslRaw, ok := raw["time_step_limit"]; ok {
		var vals []json.RawMessage
		if err := json.Unmarshal(tslRaw, &vals); err == nil && len(vals) == 2 {
			parseBound := func(b json.RawMessage, def float64) float64 {
				var f float64
				if err := json.Unmarshal(b, &f); err == nil {
					return f
				}
				var s string
				if err := json.Unmarshal(b, &s); err == nil && (s == "inf" || s == "Infinity" || s == "+inf") {
					return math.Inf(1)
				}
				return def
			}
			cfg.TimeStepLimit = [2]float64{parseBound(vals[0], 0.0), parseBound(vals[1], math.Inf(1))}
		}
		delete(raw, "time_step_limit")
	}
	cleaned, err := json.Marshal(raw)
	if err != nil {
		return NemotronHConfig{}, err
	}
	if err := json.Unmarshal(cleaned, &cfg); err != nil {
		return NemotronHConfig{}, fmt.Errorf("nemotronh: unmarshal config: %w", err)
	}
	if cfg.HeadDim == 0 && cfg.NumAttentionHeads > 0 {
		cfg.HeadDim = cfg.HiddenSize / cfg.NumAttentionHeads
	}
	if len(cfg.EOSTokenIDRaw) > 0 {
		cfg.EOSTokenIDs = append([]int(nil), cfg.EOSTokenIDRaw...)
		cfg.EOSTokenID = cfg.EOSTokenIDs[0]
	} else if cfg.EOSTokenID != 0 {
		cfg.EOSTokenIDs = []int{cfg.EOSTokenID}
	}
	if err := cfg.Validate(); err != nil {
		return NemotronHConfig{}, err
	}
	return cfg, nil
}

// LoadConfigFile reads and validates a HuggingFace config.json file.
func LoadConfigFile(path string) (NemotronHConfig, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return NemotronHConfig{}, err
	}
	return ParseConfigJSON(b)
}
