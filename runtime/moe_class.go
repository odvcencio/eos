package eosruntime

import (
	"encoding/json"
	"fmt"
	"strings"

	"m31labs.dev/eos/runtime/backend"
)

// MoE inference class.
type InferenceClass string

const (
	// Recurrent sparse class.
	InferenceClassRecurrentSparseMoE InferenceClass = "recurrent_sparse_moe"
	// Looped hybrid class.
	InferenceClassLoopedHybridMoE InferenceClass = "looped_hybrid_moe"
)

func unwrapMoETextConfig(configJSON []byte) ([]byte, error) {
	if len(strings.TrimSpace(string(configJSON))) == 0 {
		return nil, fmt.Errorf("empty MoE config")
	}
	var top map[string]json.RawMessage
	if err := json.Unmarshal(configJSON, &top); err != nil {
		return nil, fmt.Errorf("parse MoE config: %w", err)
	}
	if raw, ok := top["text_config"]; ok {
		s := strings.TrimSpace(string(raw))
		if s != "" && s != "null" && strings.HasPrefix(s, "{") {
			return raw, nil
		}
	}
	return configJSON, nil
}

// Detects MoE class from config.
func DetectMoEInferenceClass(configJSON []byte) (InferenceClass, error) {
	raw, err := unwrapMoETextConfig(configJSON)
	if err != nil {
		return "", err
	}
	var det struct {
		LoopConfig     json.RawMessage `json:"loop_config"`
		LoopStart      int             `json:"loop_layer_index_start"`
		LoopPasses     int             `json:"loop_num_passes"`
		AttnResBlock   int             `json:"n_layers_per_attn_res_block"`
		SConvKernel    int             `json:"sconv_kernel_size"`
		SWAHeads       int             `json:"swa_num_attention_heads"`
		HcCount        int             `json:"hc_count"`
		LinearKeyHeads int             `json:"linear_num_key_heads"`
		SharedWidth    int             `json:"shared_expert_intermediate_size"`
		LayerTypes     []string        `json:"layer_types"`
	}
	if err := json.Unmarshal(raw, &det); err != nil {
		return "", fmt.Errorf("parse MoE config: %w", err)
	}
	loopPresent := len(det.LoopConfig) > 0 && string(det.LoopConfig) != "null"
	if loopPresent || det.LoopStart > 0 || det.LoopPasses > 1 || det.AttnResBlock > 0 || det.SConvKernel > 0 || det.SWAHeads > 0 {
		return InferenceClassLoopedHybridMoE, nil
	}
	if det.HcCount > 0 || det.LinearKeyHeads > 0 || det.SharedWidth > 0 {
		return InferenceClassRecurrentSparseMoE, nil
	}
	for _, kind := range det.LayerTypes {
		k := strings.ToLower(strings.TrimSpace(kind))
		if strings.Contains(k, "linear_attention") || strings.Contains(k, "indexed_attention") {
			return InferenceClassRecurrentSparseMoE, nil
		}
	}
	return "", fmt.Errorf("unrecognized MoE inference class: no architectural markers present")
}

// VRAM budget for a class.
type MoEClassBudget struct {
	Class               InferenceClass
	ExpertBytes         int64
	DenseQ4Bytes        int64
	VocabHeadQ4Bytes    int64
	KVCacheBytes        int64
	AdapterBudgetBytes  int64
	TotalVRAMBytes      int64
	RecommendedGPUClass string
	PhysicalLayers      int
	LogicalLayers       int
	NumExperts          int
	ExpertsPerToken     int
}

type moeClassConfig struct {
	HiddenSize        int             `json:"hidden_size"`
	NumLayers         int             `json:"num_hidden_layers"`
	NumLayersAlt      int             `json:"num_layers"`
	VocabSize         int             `json:"vocab_size"`
	UnpaddedVocabSize int             `json:"unpadded_vocab_size"`
	KVHeads           int             `json:"num_key_value_heads"`
	HeadDim           int             `json:"head_dim"`
	SWAKVHeads        int             `json:"swa_num_key_value_heads"`
	SWAHeadDim        int             `json:"swa_head_dim"`
	SlidingWindowSize int             `json:"sliding_window_size"`
	LayerTypes        []string        `json:"layer_types"`
	LocalLayerIDs     []int           `json:"local_layer_ids"`
	NumExperts        int             `json:"num_experts"`
	NumRoutedExperts  int             `json:"n_routed_experts"`
	ExpertsPerToken   int             `json:"num_experts_per_tok"`
	ExpertWidth       int             `json:"moe_intermediate_size"`
	IntermediateSize  int             `json:"intermediate_size"`
	SharedExpertWidth int             `json:"shared_expert_intermediate_size"`
	LoopStart         int             `json:"loop_layer_index_start"`
	LoopEnd           int             `json:"loop_layer_index_end"`
	LoopPasses        int             `json:"loop_num_passes"`
	LoopConfig        *LoopCoreConfig `json:"loop_config"`
}

func moeClassMatrixBytes(packing backend.ExpertPacking, rows, cols, normBytes int) int64 {
	if rows <= 0 || cols <= 0 {
		return 0
	}
	b := int64(packing.MatrixBytes(rows, cols))
	if normBytes == 1 {
		if gs := packing.GroupSize(); gs > 0 {
			groups := int64(rows) * int64(cols/gs)
			adjusted := b - groups*3
			if adjusted >= 0 {
				b = adjusted
			}
		}
	}
	return b
}

func moeClassQ4Bytes(elements int64) int64 {
	if elements <= 0 {
		return 0
	}
	return elements * 9 / 16
}

func moeClassKVRatio(format string) (int64, int64) {
	f := strings.ToLower(strings.TrimSpace(format))
	switch f {
	case "fp32", "f32", "float32":
		return 4, 1
	case "q8", "int8", "i8":
		return 1, 1
	case "q4", "int4", "i4":
		return 9, 16
	}
	switch {
	case strings.Contains(f, "q4"):
		return 9, 16
	case strings.Contains(f, "q8"):
		return 1, 1
	case strings.Contains(f, "32"):
		return 4, 1
	default:
		return 2, 1
	}
}

func moeClassSlidingCount(cfg moeClassConfig, physical int) int {
	sliding := make(map[int]bool)
	for i, kind := range cfg.LayerTypes {
		if physical > 0 && i >= physical {
			break
		}
		if isSlidingLayerType(kind) {
			sliding[i] = true
		}
	}
	for _, id := range cfg.LocalLayerIDs {
		if id >= 0 && (physical <= 0 || id < physical) {
			sliding[id] = true
		}
	}
	return len(sliding)
}

// Plans VRAM budget from config.
func PlanMoEClassBudget(configJSON []byte, packing backend.ExpertPacking, normBytes int, kvFormat string, contextLen int, extraAdapterBytes int64) (MoEClassBudget, error) {
	class, err := DetectMoEInferenceClass(configJSON)
	if err != nil {
		return MoEClassBudget{}, err
	}
	raw, err := unwrapMoETextConfig(configJSON)
	if err != nil {
		return MoEClassBudget{}, err
	}
	var cfg moeClassConfig
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return MoEClassBudget{}, fmt.Errorf("parse MoE config: %w", err)
	}
	physical := cfg.NumLayers
	if physical == 0 {
		physical = cfg.NumLayersAlt
	}
	experts := cfg.NumExperts
	if experts == 0 {
		experts = cfg.NumRoutedExperts
	}
	expertWidth := cfg.ExpertWidth
	if expertWidth == 0 {
		expertWidth = cfg.IntermediateSize
	}
	hidden := cfg.HiddenSize
	if physical <= 0 || experts <= 0 || expertWidth <= 0 || hidden <= 0 {
		return MoEClassBudget{}, fmt.Errorf("invalid MoE config geometry for budget")
	}
	if contextLen < 0 {
		return MoEClassBudget{}, fmt.Errorf("negative context length")
	}
	passes := cfg.LoopPasses
	if cfg.LoopConfig != nil && cfg.LoopConfig.NumPasses > passes {
		passes = cfg.LoopConfig.NumPasses
	}
	if passes <= 0 {
		passes = 1
	}
	loopStart := cfg.LoopStart
	if loopStart == 0 && cfg.LoopConfig != nil {
		loopStart = cfg.LoopConfig.CoreStart
	}
	loopEnd := cfg.LoopEnd
	if loopEnd == 0 && cfg.LoopConfig != nil {
		loopEnd = cfg.LoopConfig.CoreEnd
	}
	core := loopEnd - loopStart
	if core < 0 {
		core = 0
	}
	logical := physical
	if class == InferenceClassLoopedHybridMoE && passes > 1 {
		if core > 0 {
			logical = physical + (passes-1)*core
		} else {
			logical = physical * passes
		}
	}
	perExpert := 2 * moeClassMatrixBytes(packing, expertWidth, hidden, normBytes)
	perExpert += moeClassMatrixBytes(packing, hidden, expertWidth, normBytes)
	expertBytes := int64(physical) * int64(experts) * perExpert
	denseElemsPerLayer := int64(4) * int64(hidden) * int64(hidden)
	if cfg.SharedExpertWidth > 0 {
		denseElemsPerLayer += int64(3) * int64(hidden) * int64(cfg.SharedExpertWidth)
	}
	denseBytes := moeClassQ4Bytes(int64(physical) * denseElemsPerLayer)
	vocab := cfg.UnpaddedVocabSize
	if vocab == 0 {
		vocab = cfg.VocabSize
	}
	vocabBytes := moeClassQ4Bytes(int64(vocab) * int64(hidden))
	kvHeads := cfg.KVHeads
	if kvHeads == 0 {
		kvHeads = cfg.SWAKVHeads
	}
	headDim := cfg.HeadDim
	if headDim == 0 {
		headDim = cfg.SWAHeadDim
	}
	var kvBytes int64
	if kvHeads > 0 && headDim > 0 && contextLen > 0 {
		var tokenLayers int64
		if class == InferenceClassLoopedHybridMoE {
			sliding := moeClassSlidingCount(cfg, physical)
			if sliding > physical {
				sliding = physical
			}
			full := physical - sliding
			slidingTokens := int64(contextLen)
			if cfg.SlidingWindowSize > 0 && int64(cfg.SlidingWindowSize) < slidingTokens {
				slidingTokens = int64(cfg.SlidingWindowSize)
			}
			tokenLayers = int64(full) * int64(contextLen)
			tokenLayers += int64(sliding) * slidingTokens * int64(passes)
		} else {
			tokenLayers = int64(physical) * int64(contextLen)
		}
		elems := tokenLayers * int64(2) * int64(kvHeads) * int64(headDim)
		num, den := moeClassKVRatio(kvFormat)
		kvBytes = elems * num / den
	}
	total := expertBytes + denseBytes + vocabBytes + kvBytes + extraAdapterBytes
	const giB = int64(1) << 30
	gpu := "40GB+"
	switch {
	case total <= 23*giB/2:
		gpu = "12GB"
	case total <= 15*giB:
		gpu = "16GB"
	case total <= 23*giB:
		gpu = "24GB"
	}
	return MoEClassBudget{
		Class:               class,
		ExpertBytes:         expertBytes,
		DenseQ4Bytes:        denseBytes,
		VocabHeadQ4Bytes:    vocabBytes,
		KVCacheBytes:        kvBytes,
		AdapterBudgetBytes:  extraAdapterBytes,
		TotalVRAMBytes:      total,
		RecommendedGPUClass: gpu,
		PhysicalLayers:      physical,
		LogicalLayers:       logical,
		NumExperts:          experts,
		ExpertsPerToken:     cfg.ExpertsPerToken,
	}, nil
}
