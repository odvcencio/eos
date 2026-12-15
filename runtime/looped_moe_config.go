package eosruntime

import (
	"encoding/json"
	"fmt"
	"os"
	"slices"
	"strings"
)

// LoopCoreConfig holds loop execution settings.
type LoopCoreConfig struct {
	CoreStart int  `json:"core_start"`
	CoreEnd   int  `json:"core_end"`
	NumPasses int  `json:"num_passes"`
	GateRank  int  `json:"gate_rank"`
	IsVarloop bool `json:"is_varloop"`
}

// UnmarshalJSON accepts common loop_config key variants.
func (c *LoopCoreConfig) UnmarshalJSON(data []byte) error {
	if string(data) == "null" {
		return nil
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	intField := func(dst *int, keys ...string) {
		for _, key := range keys {
			value, ok := raw[key]
			if !ok {
				continue
			}
			var number int
			if err := json.Unmarshal(value, &number); err == nil {
				*dst = number
				return
			}
			var floating float64
			if err := json.Unmarshal(value, &floating); err == nil {
				*dst = int(floating)
				return
			}
		}
	}
	boolField := func(dst *bool, keys ...string) {
		for _, key := range keys {
			value, ok := raw[key]
			if !ok {
				continue
			}
			var flag bool
			if err := json.Unmarshal(value, &flag); err == nil {
				*dst = flag
				return
			}
		}
	}
	intField(&c.CoreStart, "core_start", "core_layer_start", "core_start_index", "start_layer_index", "layer_index_start", "start_layer", "layer_start", "start_index", "start", "loop_start")
	intField(&c.CoreEnd, "core_end", "core_layer_end", "core_end_index", "end_layer_index", "layer_index_end", "end_layer", "layer_end", "end_index", "end", "loop_end")
	intField(&c.NumPasses, "num_passes", "loop_num_passes", "n_passes", "passes", "num_iterations")
	intField(&c.GateRank, "gate_rank", "loop_gate_rank", "gate_lowrank", "rank")
	boolField(&c.IsVarloop, "is_varloop", "is_var_loop", "is_variable_loop", "variable_loop", "varloop")
	return nil
}

// LoopedMoEConfig holds looped text geometry.
type LoopedMoEConfig struct {
	ModelType            string   `json:"model_type"`
	HiddenSize           int      `json:"hidden_size"`
	NumLayers            int      `json:"num_hidden_layers"`
	VocabSize            int      `json:"vocab_size"`
	UnpaddedVocabSize    int      `json:"unpadded_vocab_size"`
	AttentionHeads       int      `json:"num_attention_heads"`
	KVHeads              int      `json:"num_key_value_heads"`
	HeadWidth            int      `json:"head_dim"`
	SWAAttentionHeads    int      `json:"swa_num_attention_heads"`
	SWAKVHeads           int      `json:"swa_num_key_value_heads"`
	SWAHeadWidth         int      `json:"swa_head_dim"`
	SlidingWindowSize    int      `json:"sliding_window_size"`
	DRel                 int      `json:"d_rel"`
	RelExtent            int      `json:"rel_extent"`
	LogScalingNFloor     int      `json:"log_scaling_n_floor"`
	LogScalingAlpha      float32  `json:"log_scaling_alpha"`
	RMSNormEpsilon       float32  `json:"rms_norm_eps"`
	QKL2ClipThreshold    float32  `json:"qk_l2_clip_threshold"`
	RelL2ClipThreshold   float32  `json:"rel_l2_clip_threshold"`
	LocalLayerIDs        []int    `json:"local_layer_ids"`
	LayerTypes           []string `json:"layer_types"`
	SConvKernel          int      `json:"sconv_kernel_size"`
	ConvKernel           int      `json:"conv_kernel_size"`
	AttnResBlockSize     int      `json:"n_layers_per_attn_res_block"`
	NumExperts           int      `json:"n_routed_experts"`
	ExpertsPerToken      int      `json:"num_experts_per_tok"`
	IntermediateSize     int      `json:"intermediate_size"`
	MoEIntermediate      int      `json:"moe_intermediate_size"`
	MLPGateSoftcap       float32  `json:"mlp_gate_softcap"`
	MLPUpSoftcap         float32  `json:"mlp_up_softcap"`
	FinalLogitSoftcapping float32 `json:"final_logit_softcapping"`
	RouteScale           float32  `json:"route_scale"`
	RoutedScalingFactor  float32  `json:"routed_scaling_factor"`
	ScoringFunc          string       `json:"scoring_func"`
	UseGateBias          bool     `json:"use_gate_bias"`
	EndToken             int      `json:"eos_token_id"`
	PadTokenID           int      `json:"pad_token_id"`
	LoopConfig           LoopCoreConfig `json:"loop_config"`
	LoopStart            int      `json:"loop_layer_index_start"`
	LoopEnd              int      `json:"loop_layer_index_end"`
	LoopPasses           int      `json:"loop_num_passes"`
	GateRank             int      `json:"loop_gate_rank"`

	// Compatibility aliases.
	NumHiddenLayers      int     `json:"-"`
	NumAttentionHeads    int     `json:"-"`
	NumKeyValueHeads     int     `json:"-"`
	HeadDim              int     `json:"-"`
	SWANumAttentionHeads int     `json:"-"`
	SWANumKeyValueHeads  int     `json:"-"`
	SWAHeadDim           int     `json:"-"`
	SlidingWindow        int     `json:"-"`
	RelDim               int     `json:"-"`
	RMSNormEps           float32 `json:"-"`
	NumRoutedExperts     int     `json:"-"`
	NumExpertsPerTok     int     `json:"-"`
	MoEIntermediateSize  int     `json:"-"`
	ExpertWidth          int     `json:"-"`
	SConvKernelSize      int     `json:"-"`
	ConvKernelSize       int     `json:"-"`
	GateSoftcap          float32 `json:"-"`
	UpSoftcap            float32 `json:"-"`
	EOSTokenID           int     `json:"-"`
	EosTokenID           int     `json:"-"`
	PadToken             int     `json:"-"`
	LoopGateRank         int     `json:"-"`
	FinalLogitSoftcap    float32 `json:"-"`
}

// ReadLoopedMoEConfig reads and normalizes configuration.
func ReadLoopedMoEConfig(path string) (LoopedMoEConfig, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return LoopedMoEConfig{}, err
	}
	return ParseLoopedMoEConfig(data)
}

// Parses looped MoE configuration data.
func ParseLoopedMoEConfig(data []byte) (LoopedMoEConfig, error) {
	var outer struct {
		Text       *LoopedMoEConfig `json:"text_config"`
		EndToken   int              `json:"eos_token_id"`
		PadTokenID int              `json:"pad_token_id"`
	}
	if err := json.Unmarshal(data, &outer); err != nil {
		return LoopedMoEConfig{}, fmt.Errorf("read looped MoE config: %w", err)
	}
	if outer.Text == nil {
		outer.Text = &LoopedMoEConfig{}
		if err := json.Unmarshal(data, outer.Text); err != nil {
			return LoopedMoEConfig{}, fmt.Errorf("read looped MoE config: %w", err)
		}
	}
	if outer.Text.EndToken == 0 && outer.EndToken != 0 {
		outer.Text.EndToken = outer.EndToken
	}
	if outer.Text.PadTokenID == 0 && outer.PadTokenID != 0 {
		outer.Text.PadTokenID = outer.PadTokenID
	}
	cfg := outer.Text
	cfg.resolveAliases()
	if cfg.UnpaddedVocabSize == 0 {
		cfg.UnpaddedVocabSize = cfg.VocabSize
	}
	if cfg.SConvKernel == 0 {
		cfg.SConvKernel = cfg.convKernel()
	}
	if cfg.ConvKernel == 0 {
		cfg.ConvKernel = cfg.SConvKernel
	}
	if cfg.MoEIntermediate == 0 {
		cfg.MoEIntermediate = cfg.IntermediateSize
	}
	if cfg.AttnResBlockSize <= 0 {
		cfg.AttnResBlockSize = cfg.NumLayers
	}
	if cfg.LoopStart == 0 {
		cfg.LoopStart = cfg.LoopConfig.CoreStart
	}
	if cfg.LoopConfig.CoreStart == 0 {
		cfg.LoopConfig.CoreStart = cfg.LoopStart
	}
	if cfg.LoopEnd == 0 {
		cfg.LoopEnd = cfg.LoopConfig.CoreEnd
	}
	if cfg.LoopConfig.CoreEnd == 0 {
		cfg.LoopConfig.CoreEnd = cfg.LoopEnd
	}
	if cfg.LoopPasses == 0 {
		cfg.LoopPasses = cfg.LoopConfig.NumPasses
	}
	if cfg.LoopConfig.NumPasses == 0 {
		cfg.LoopConfig.NumPasses = cfg.LoopPasses
	}
	if cfg.LoopPasses <= 0 {
		cfg.LoopPasses = 1
	}
	if cfg.LoopConfig.NumPasses <= 0 {
		cfg.LoopConfig.NumPasses = cfg.LoopPasses
	}
	if cfg.GateRank == 0 {
		cfg.GateRank = cfg.LoopConfig.GateRank
	}
	if cfg.LoopConfig.GateRank == 0 {
		cfg.LoopConfig.GateRank = cfg.GateRank
	}
	cfg.normalizeLayerTypes()
	cfg.syncAliases()
	if cfg.ScoringFunc == "" {
		cfg.ScoringFunc = "sigmoid"
	}
	if cfg.HiddenSize <= 0 || cfg.numLayers() <= 0 || cfg.VocabSize <= 0 || cfg.numExperts() <= 0 {
		return LoopedMoEConfig{}, fmt.Errorf("invalid looped MoE config geometry")
	}
	return *cfg, nil
}

func (cfg *LoopedMoEConfig) resolveAliases() {
	if cfg.NumLayers == 0 {
		cfg.NumLayers = cfg.NumHiddenLayers
	}
	if cfg.AttentionHeads == 0 {
		cfg.AttentionHeads = cfg.NumAttentionHeads
	}
	if cfg.KVHeads == 0 {
		cfg.KVHeads = cfg.NumKeyValueHeads
	}
	if cfg.HeadWidth == 0 {
		cfg.HeadWidth = cfg.HeadDim
	}
	if cfg.SWAAttentionHeads == 0 {
		cfg.SWAAttentionHeads = cfg.SWANumAttentionHeads
	}
	if cfg.SWAKVHeads == 0 {
		cfg.SWAKVHeads = cfg.SWANumKeyValueHeads
	}
	if cfg.SWAHeadWidth == 0 {
		cfg.SWAHeadWidth = cfg.SWAHeadDim
	}
	if cfg.SlidingWindowSize == 0 {
		cfg.SlidingWindowSize = cfg.SlidingWindow
	}
	if cfg.DRel == 0 {
		cfg.DRel = cfg.RelDim
	}
	if cfg.RMSNormEpsilon == 0 {
		cfg.RMSNormEpsilon = cfg.RMSNormEps
	}
	if cfg.NumExperts == 0 {
		cfg.NumExperts = cfg.NumRoutedExperts
	}
	if cfg.ExpertsPerToken == 0 {
		cfg.ExpertsPerToken = cfg.NumExpertsPerTok
	}
	if cfg.MoEIntermediate == 0 {
		cfg.MoEIntermediate = cfg.MoEIntermediateSize
	}
	if cfg.MoEIntermediate == 0 {
		cfg.MoEIntermediate = cfg.ExpertWidth
	}
	if cfg.SConvKernel == 0 {
		cfg.SConvKernel = cfg.SConvKernelSize
	}
	if cfg.ConvKernel == 0 {
		cfg.ConvKernel = cfg.ConvKernelSize
	}
	if cfg.MLPGateSoftcap == 0 {
		cfg.MLPGateSoftcap = cfg.GateSoftcap
	}
	if cfg.MLPUpSoftcap == 0 {
		cfg.MLPUpSoftcap = cfg.UpSoftcap
	}
	if cfg.EndToken == 0 {
		cfg.EndToken = cfg.EOSTokenID
	}
	if cfg.EndToken == 0 {
		cfg.EndToken = cfg.EosTokenID
	}
	if cfg.FinalLogitSoftcapping == 0 {
		cfg.FinalLogitSoftcapping = cfg.FinalLogitSoftcap
	}
	if cfg.PadTokenID == 0 {
		cfg.PadTokenID = cfg.PadToken
	}
	if cfg.GateRank == 0 {
		cfg.GateRank = cfg.LoopGateRank
	}
}

func (cfg *LoopedMoEConfig) syncAliases() {
	cfg.NumHiddenLayers = cfg.NumLayers
	cfg.NumAttentionHeads = cfg.AttentionHeads
	cfg.NumKeyValueHeads = cfg.KVHeads
	cfg.HeadDim = cfg.HeadWidth
	cfg.SWANumAttentionHeads = cfg.SWAAttentionHeads
	cfg.SWANumKeyValueHeads = cfg.SWAKVHeads
	cfg.SWAHeadDim = cfg.SWAHeadWidth
	cfg.SlidingWindow = cfg.SlidingWindowSize
	cfg.RelDim = cfg.DRel
	cfg.RMSNormEps = cfg.RMSNormEpsilon
	cfg.NumRoutedExperts = cfg.NumExperts
	cfg.NumExpertsPerTok = cfg.ExpertsPerToken
	cfg.MoEIntermediateSize = cfg.MoEIntermediate
	cfg.ExpertWidth = cfg.MoEIntermediate
	cfg.SConvKernelSize = cfg.SConvKernel
	cfg.ConvKernelSize = cfg.ConvKernel
	cfg.GateSoftcap = cfg.MLPGateSoftcap
	cfg.UpSoftcap = cfg.MLPUpSoftcap
	cfg.EOSTokenID = cfg.EndToken
	cfg.EosTokenID = cfg.EndToken
	cfg.FinalLogitSoftcap = cfg.FinalLogitSoftcapping
	cfg.PadToken = cfg.PadTokenID
	cfg.LoopGateRank = cfg.GateRank
}

func (cfg *LoopedMoEConfig) normalizeLayerTypes() {
	if len(cfg.LayerTypes) == 0 && len(cfg.LocalLayerIDs) > 0 {
		n := cfg.numLayers()
		if n <= 0 {
			for _, id := range cfg.LocalLayerIDs {
				if id+1 > n {
					n = id + 1
				}
			}
		}
		if n > 0 {
			cfg.LayerTypes = make([]string, n)
			for i := range cfg.LayerTypes {
				cfg.LayerTypes[i] = "full_attention"
			}
			for _, id := range cfg.LocalLayerIDs {
				if id >= 0 && id < n {
					cfg.LayerTypes[id] = "sliding_attention"
				}
			}
		}
	}
	if len(cfg.LocalLayerIDs) == 0 && len(cfg.LayerTypes) > 0 {
		ids := make([]int, 0, len(cfg.LayerTypes))
		for i, kind := range cfg.LayerTypes {
			if isSlidingLayerType(kind) {
				ids = append(ids, i)
			}
		}
		if len(ids) > 0 {
			cfg.LocalLayerIDs = ids
		}
	}
	if len(cfg.LayerTypes) > 0 && len(cfg.LocalLayerIDs) > 0 {
		n := cfg.numLayers()
		if len(cfg.LayerTypes) > n {
			n = len(cfg.LayerTypes)
		}
		for _, id := range cfg.LocalLayerIDs {
			if id+1 > n {
				n = id + 1
			}
		}
		if n <= 0 {
			return
		}
		sliding := make([]bool, n)
		for _, id := range cfg.LocalLayerIDs {
			if id >= 0 && id < n {
				sliding[id] = true
			}
		}
		for i, kind := range cfg.LayerTypes {
			if i >= 0 && i < n && isSlidingLayerType(kind) {
				sliding[i] = true
			}
		}
		ids := make([]int, 0, n)
		for i := range sliding {
			if sliding[i] {
				ids = append(ids, i)
			}
		}
		cfg.LocalLayerIDs = ids
		for len(cfg.LayerTypes) < n {
			cfg.LayerTypes = append(cfg.LayerTypes, "full_attention")
		}
		for i := range sliding {
			if sliding[i] && !isSlidingLayerType(cfg.LayerTypes[i]) {
				cfg.LayerTypes[i] = "sliding_attention"
			}
		}
	}
}

// isSlidingLayerType recognizes sliding layer names.
func isSlidingLayerType(kind string) bool {
	s := strings.ToLower(kind)
	return strings.Contains(s, "sliding") || strings.Contains(s, "local") ||
		strings.Contains(s, "swa") || strings.Contains(s, "window")
}

func (cfg LoopedMoEConfig) numLayers() int {
	if cfg.NumLayers != 0 {
		return cfg.NumLayers
	}
	return cfg.NumHiddenLayers
}

func (cfg LoopedMoEConfig) attentionHeads() int {
	if cfg.AttentionHeads != 0 {
		return cfg.AttentionHeads
	}
	return cfg.NumAttentionHeads
}

func (cfg LoopedMoEConfig) kvHeads() int {
	if cfg.KVHeads != 0 {
		return cfg.KVHeads
	}
	return cfg.NumKeyValueHeads
}

func (cfg LoopedMoEConfig) headWidth() int {
	if cfg.HeadWidth != 0 {
		return cfg.HeadWidth
	}
	return cfg.HeadDim
}

func (cfg LoopedMoEConfig) swaAttentionHeads() int {
	if cfg.SWAAttentionHeads != 0 {
		return cfg.SWAAttentionHeads
	}
	return cfg.SWANumAttentionHeads
}

func (cfg LoopedMoEConfig) swaKVHeads() int {
	if cfg.SWAKVHeads != 0 {
		return cfg.SWAKVHeads
	}
	return cfg.SWANumKeyValueHeads
}

func (cfg LoopedMoEConfig) swaHeadWidth() int {
	if cfg.SWAHeadWidth != 0 {
		return cfg.SWAHeadWidth
	}
	return cfg.SWAHeadDim
}

func (cfg LoopedMoEConfig) slidingWindowSize() int {
	if cfg.SlidingWindowSize != 0 {
		return cfg.SlidingWindowSize
	}
	return cfg.SlidingWindow
}

func (cfg LoopedMoEConfig) numExperts() int {
	if cfg.NumExperts != 0 {
		return cfg.NumExperts
	}
	return cfg.NumRoutedExperts
}

func (cfg LoopedMoEConfig) expertsPerToken() int {
	if cfg.ExpertsPerToken != 0 {
		return cfg.ExpertsPerToken
	}
	return cfg.NumExpertsPerTok
}

func (cfg LoopedMoEConfig) moeIntermediate() int {
	if cfg.MoEIntermediate != 0 {
		return cfg.MoEIntermediate
	}
	if cfg.MoEIntermediateSize != 0 {
		return cfg.MoEIntermediateSize
	}
	return cfg.ExpertWidth
}

func (cfg LoopedMoEConfig) gateSoftcap() float32 {
	if cfg.MLPGateSoftcap != 0 {
		return cfg.MLPGateSoftcap
	}
	return cfg.GateSoftcap
}

func (cfg LoopedMoEConfig) upSoftcap() float32 {
	if cfg.MLPUpSoftcap != 0 {
		return cfg.MLPUpSoftcap
	}
	return cfg.UpSoftcap
}

func (cfg LoopedMoEConfig) convKernel() int {
	if cfg.ConvKernel != 0 {
		return cfg.ConvKernel
	}
	return cfg.ConvKernelSize
}

func (cfg LoopedMoEConfig) loopStart() int {
	if cfg.LoopStart != 0 {
		return cfg.LoopStart
	}
	return cfg.LoopConfig.CoreStart
}

func (cfg LoopedMoEConfig) loopEnd() int {
	if cfg.LoopEnd != 0 {
		return cfg.LoopEnd
	}
	return cfg.LoopConfig.CoreEnd
}

func (cfg LoopedMoEConfig) loopPasses() int {
	if cfg.LoopPasses > 0 {
		return cfg.LoopPasses
	}
	if cfg.LoopConfig.NumPasses > 0 {
		return cfg.LoopConfig.NumPasses
	}
	return 1
}

func (cfg LoopedMoEConfig) effectiveGateRank() int {
	if cfg.GateRank != 0 {
		return cfg.GateRank
	}
	if cfg.LoopConfig.GateRank != 0 {
		return cfg.LoopConfig.GateRank
	}
	return cfg.LoopGateRank
}

func (cfg LoopedMoEConfig) scoringFunc() string {
	if cfg.ScoringFunc == "" {
		return "sigmoid"
	}
	return cfg.ScoringFunc
}

// IsSlidingLayer reports sliding-window layer membership.
func (cfg LoopedMoEConfig) IsSlidingLayer(layer int) bool {
	if layer < 0 {
		return false
	}
	if n := cfg.numLayers(); n > 0 && layer >= n {
		return false
	}
	if slices.Contains(cfg.LocalLayerIDs, layer) {
		return true
	}
	if layer < len(cfg.LayerTypes) {
		return isSlidingLayerType(cfg.LayerTypes[layer])
	}
	return false
}

// IsLoopLayer reports loop-core layer membership.
func (cfg LoopedMoEConfig) IsLoopLayer(layer int) bool {
	return layer >= cfg.loopStart() && layer < cfg.loopEnd()
}

// IsBlockBoundary reports attention-residual block boundaries.
func (cfg LoopedMoEConfig) IsBlockBoundary(layer int) bool {
	size := cfg.AttnResBlockSize
	if size <= 0 || layer < 0 {
		return false
	}
	if n := cfg.numLayers(); n > 0 && layer >= n {
		return false
	}
	return layer%size == 0
}

// TotalLogicalLayers returns expanded layer count.
func (cfg LoopedMoEConfig) TotalLogicalLayers() int {
	n := cfg.numLayers()
	passes := cfg.loopPasses()
	core := cfg.loopEnd() - cfg.loopStart()
	if passes <= 1 || core <= 0 {
		return n
	}
	return n + (passes-1)*core
}

// LogicalCacheSlot returns logical cache position.
func (cfg LoopedMoEConfig) LogicalCacheSlot(layer, pass int) int {
	start, end := cfg.loopStart(), cfg.loopEnd()
	passes, core := cfg.loopPasses(), end-start
	if core <= 0 || passes <= 1 {
		return layer
	}
	if layer < start {
		return layer
	}
	if layer < end {
		if pass < 0 {
			pass = 0
		}
		return layer + pass*core
	}
	return layer + (passes-1)*core
}

// LayerGeometry returns per-layer attention geometry.
func (cfg LoopedMoEConfig) LayerGeometry(layer int) (heads, kvHeads, headDim, relExtent int, sliding bool) {
	heads, kvHeads, headDim, relExtent = cfg.attentionHeads(), cfg.kvHeads(), cfg.headWidth(), cfg.RelExtent
	sliding = cfg.IsSlidingLayer(layer)
	if sliding {
		if value := cfg.swaAttentionHeads(); value != 0 {
			heads = value
		}
		if value := cfg.swaKVHeads(); value != 0 {
			kvHeads = value
		}
		if value := cfg.swaHeadWidth(); value != 0 {
			headDim = value
		}
		if value := cfg.slidingWindowSize(); value != 0 {
			relExtent = value
		}
	}
	return heads, kvHeads, headDim, relExtent, sliding
}
