package museglimmer

import "math"

type Config struct {
	Architectures       []string            `json:"architectures"`
	ModelType           string              `json:"model_type"`
	ImageTokenID        int                 `json:"image_token_id"`
	VideoTokenID        int                 `json:"video_token_id"`
	OutHiddenSize       int                 `json:"out_hidden_size"`
	ProjectorHiddenAct  string              `json:"projector_hidden_act"`
	ProjectorHiddenSize int                 `json:"projector_hidden_size"`
	TextConfig          TextConfig          `json:"text_config"`
	VisionConfig        VisionConfig        `json:"vision_config"`
	QuantizationConfig  *QuantizationConfig `json:"quantization_config,omitempty"`
}
type TextConfig struct {
	HiddenSize            int       `json:"hidden_size"`
	IntermediateSize      int       `json:"intermediate_size"`
	NumHiddenLayers       int       `json:"num_hidden_layers"`
	NumAttentionHeads     int       `json:"num_attention_heads"`
	NumKeyValueHeads      int       `json:"num_key_value_heads"`
	HeadDim               int       `json:"head_dim"`
	VocabSize             int       `json:"vocab_size"`
	MaxPositionEmbeddings int       `json:"max_position_embeddings"`
	SlidingWindow         int       `json:"sliding_window"`
	LayerTypes            []string  `json:"layer_types"`
	LayerRopeTheta        []float64 `json:"layer_rope_theta"`
	FinalLogitSoftcapping float64   `json:"final_logit_softcapping"`
	OutputMultiplier      float64   `json:"output_multiplier"`
	QKScaleFactor         float64   `json:"qk_scale_factor"`
	RMSNormEps            float64   `json:"rms_norm_eps"`
	PostNormEps           float64   `json:"post_norm_eps"`
	TieWordEmbeddings     bool      `json:"tie_word_embeddings"`
	BOSTokenID            int       `json:"bos_token_id"`
	EOSTokenID            int       `json:"eos_token_id"`
	PadTokenID            int       `json:"pad_token_id"`
}
type VisionConfig struct {
	HiddenAct             string   `json:"hidden_act"`
	HiddenSize            int      `json:"hidden_size"`
	IntermediateSize      int      `json:"intermediate_size"`
	LayerNormEps          float64  `json:"layer_norm_eps"`
	LayerTypes            []string `json:"layer_types"`
	MaxPositionEmbeddings int      `json:"max_position_embeddings"`
	MergeSize             int      `json:"merge_size"`
	ModelType             string   `json:"model_type"`
	NumAttentionHeads     int      `json:"num_attention_heads"`
	NumHiddenLayers       int      `json:"num_hidden_layers"`
	PatchSize             int      `json:"patch_size"`
	PatchTemporal         int      `json:"patch_temporal"`
	PosEmbHeight          int      `json:"pos_emb_height"`
	PosEmbWidth           int      `json:"pos_emb_width"`
	UseIJPosEncoding      bool     `json:"use_ij_pos_encoding"`
	VideoCompressionRatio int      `json:"video_compression_ratio"`
	RopeParameters        struct {
		RopeTheta float64 `json:"rope_theta"`
		RopeType  string  `json:"rope_type"`
	} `json:"rope_parameters,omitempty"`
}
type QuantizationConfig struct {
	QuantMethod     string                      `json:"quant_method"`
	QuantAlgo       string                      `json:"quant_algo"`
	GroupSize       int                         `json:"group_size"`
	ExcludeModules  []string                    `json:"exclude_modules"`
	QuantizedLayers map[string]LayerQuantConfig `json:"quantized_layers"`
}
type LayerQuantConfig struct {
	QuantAlgo string `json:"quant_algo"`
	GroupSize int    `json:"group_size"`
}
type DFlash2Config struct {
	BlockSize             int     `json:"block_size"`
	MaskTokenID           int     `json:"mask_token_id"`
	TargetLayerIDs        []int   `json:"target_layer_ids"`
	ConvKernelSize        int     `json:"conv_kernel_size"`
	ConvGroupSize         int     `json:"conv_group_size"`
	SelectorRank          int     `json:"selector_rank"`
	SelectorTopK          int     `json:"selector_top_k"`
	OutputMultiplier      float64 `json:"output_multiplier,omitempty"`
	FinalLogitSoftcapping float64 `json:"final_logit_softcapping,omitempty"`
	InputEmbeddingScale   float64 `json:"input_embedding_scale,omitempty"`
}

func (c DFlash2Config) EffectiveOutputMultiplier() float32 {
	if c.OutputMultiplier > 0 {
		return float32(c.OutputMultiplier)
	}
	return 1.0
}

func (c DFlash2Config) EffectiveInputEmbeddingScale() float32 {
	if c.InputEmbeddingScale > 0 {
		return float32(c.InputEmbeddingScale)
	}
	return 1.0
}

func (c DFlash2Config) EffectiveFinalLogitSoftcapping() float32 {
	if c.FinalLogitSoftcapping > 0 {
		return float32(c.FinalLogitSoftcapping)
	}
	return 0
}

type AssistantConfig struct {
	Architectures     []string      `json:"architectures"`
	ModelType         string        `json:"model_type"`
	HiddenSize        int           `json:"hidden_size"`
	IntermediateSize  int           `json:"intermediate_size"`
	NumHiddenLayers   int           `json:"num_hidden_layers"`
	NumAttentionHeads int           `json:"num_attention_heads"`
	NumKeyValueHeads  int           `json:"num_key_value_heads"`
	HeadDim           int           `json:"head_dim"`
	RMSNormEps        float64       `json:"rms_norm_eps"`
	VocabSize         int           `json:"vocab_size"`
	NumTargetLayers   int           `json:"num_target_layers"`
	SlidingWindow     int           `json:"sliding_window"`
	DFlashConfig      DFlash2Config `json:"dflash_config"`
}

func (c AssistantConfig) EffectiveSlidingWindow() int {
	if c.SlidingWindow > 0 {
		return c.SlidingWindow
	}
	return 2048
}
type MemoryBudget struct {
	ContextLen               int
	FullKVBits               int
	IncludeVisionOnGPU       bool
	OffloadEmbeds            bool
	TextWeightsGiB           float64
	EmbedWeightsGiB          float64
	VisionWeightsGiB         float64
	SlidingKVCacheGiB        float64
	FullKVCacheGiB           float64
	ActivationOverheadGiB    float64
	TotalGPUGiB              float64
	Fits16GB                 bool
	Fits24GB                 bool
	Fits32GB                 bool
	EstSoloTokPerSec5070Ti   float64
	EstDFlashTokPerSec5070Ti float64
}

func DefaultGlimmer15Config() Config {
	layers := make([]string, 52)
	theta := make([]float64, 52)
	for i := range layers {
		if i%4 == 3 {
			layers[i] = "full_attention"
		} else {
			layers[i] = "sliding_attention"
			theta[i] = 500000
		}
	}
	vl := make([]string, 50)
	for i := range vl {
		vl[i] = "window_attention"
	}
	for i := 3; i < 50; i += 4 {
		vl[i] = "full_attention"
	}
	vl[49] = "full_attention"
	return Config{Architectures: []string{"MuseGlimmerForConditionalGeneration"}, ModelType: "muse_glimmer", ImageTokenID: 200092, VideoTokenID: 200091, OutHiddenSize: 6144, ProjectorHiddenAct: "gelu", ProjectorHiddenSize: 4096, TextConfig: TextConfig{HiddenSize: 6656, IntermediateSize: 19968, NumHiddenLayers: 52, NumAttentionHeads: 32, NumKeyValueHeads: 2, HeadDim: 128, VocabSize: 202048, MaxPositionEmbeddings: 1048576, SlidingWindow: 2048, LayerTypes: layers, LayerRopeTheta: theta, FinalLogitSoftcapping: 20, OutputMultiplier: 0.19611613513818404, QKScaleFactor: 3.87, RMSNormEps: 1e-5, PostNormEps: 1e-8}, VisionConfig: VisionConfig{HiddenAct: "gelu", HiddenSize: 1536, IntermediateSize: 8960, LayerNormEps: 1e-6, LayerTypes: vl, MaxPositionEmbeddings: 1024, MergeSize: 2, ModelType: "muse_vision", NumAttentionHeads: 16, NumHiddenLayers: 50, PatchSize: 14, PatchTemporal: 2, PosEmbHeight: 32, PosEmbWidth: 32, UseIJPosEncoding: true, VideoCompressionRatio: 4}}
}
func DefaultGlimmer15AssistantConfig() AssistantConfig {
	return AssistantConfig{Architectures: []string{"DFlashForCausalLM"}, ModelType: "dflash2", HiddenSize: 6656, IntermediateSize: 19968, NumHiddenLayers: 5, NumAttentionHeads: 32, NumKeyValueHeads: 8, HeadDim: 128, RMSNormEps: 1e-5, VocabSize: 202048, NumTargetLayers: 5, SlidingWindow: 2048, DFlashConfig: DFlash2Config{BlockSize: 16, MaskTokenID: 201818, TargetLayerIDs: []int{1, 13, 25, 37, 49}, ConvKernelSize: 2, ConvGroupSize: 16, SelectorRank: 256, SelectorTopK: 16}}
}
func EstimateMemoryBudget(cfg Config, ctxLen, fullKVBits int, vision, offload bool) MemoryBudget {
	t := cfg.TextConfig
	sliding, full := 0, 0
	for _, x := range t.LayerTypes {
		if x == "full_attention" {
			full++
		} else {
			sliding++
		}
	}
	// Estimate linear weights from transformer projection and MLP dimensions, plus norms.
	hidden, inter := float64(t.HiddenSize), float64(t.IntermediateSize)
	layers := float64(t.NumHiddenLayers)
	textParams := layers * (2*hidden*hidden + 3*hidden*inter)
	embedParams := float64(t.VocabSize) * hidden
	textBytes := textParams * 0.5625
	embedBytes := embedParams * 0.5625
	visionParams := float64(cfg.VisionConfig.NumHiddenLayers)*(4*float64(cfg.VisionConfig.HiddenSize*cfg.VisionConfig.HiddenSize)+3*float64(cfg.VisionConfig.HiddenSize*cfg.VisionConfig.IntermediateSize)) + float64(cfg.OutHiddenSize*cfg.ProjectorHiddenSize)
	visionBytes := visionParams
	window := ctxLen
	if t.SlidingWindow > 0 && window > t.SlidingWindow {
		window = t.SlidingWindow
	}
	slideBytes := float64(sliding * window * 2 * t.NumKeyValueHeads * t.HeadDim * 2)
	fullBytes := float64(full * ctxLen * 2 * t.NumKeyValueHeads * t.HeadDim * fullKVBits / 8)
	giB := float64(uint64(1) << 30)
	act := 1.2
	if vision {
		act = 2.2
	}
	gpu := textBytes/giB + slideBytes/giB + fullBytes/giB + act
	if !offload {
		gpu += embedBytes / giB
	}
	if vision {
		gpu += visionBytes / giB
	}
	read := textBytes + slideBytes + fullBytes
	if !offload {
		read += embedBytes
	}
	tok := 896e9 * .78 / read
	return MemoryBudget{ContextLen: ctxLen, FullKVBits: fullKVBits, IncludeVisionOnGPU: vision, OffloadEmbeds: offload, TextWeightsGiB: textBytes / giB, EmbedWeightsGiB: embedBytes / giB, VisionWeightsGiB: visionBytes / giB, SlidingKVCacheGiB: slideBytes / giB, FullKVCacheGiB: fullBytes / giB, ActivationOverheadGiB: act, TotalGPUGiB: gpu, Fits16GB: gpu <= 16, Fits24GB: gpu <= 24, Fits32GB: gpu <= 32, EstSoloTokPerSec5070Ti: tok, EstDFlashTokPerSec5070Ti: tok * 3.2}
}

var _ = math.MaxFloat64
