package qwen3tts

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

const (
	// DefaultSampleRate is the native Qwen3-TTS 12Hz output sample rate.
	DefaultSampleRate = 24000
	// DefaultCodecFrameRate is the 12Hz codec frame rate (24000 / 1920 = 12.5 Hz).
	DefaultCodecFrameRate = 12.5
)

// DialectValue decodes HF config.json entries in spk_is_dialect, which can be
// either a boolean false or a dialect name string (e.g. "sichuan_dialect").
type DialectValue string

func (d *DialectValue) UnmarshalJSON(data []byte) error {
	trimmed := strings.TrimSpace(string(data))
	if trimmed == "" || trimmed == "null" || trimmed == "false" {
		*d = ""
		return nil
	}
	var b bool
	if err := json.Unmarshal(data, &b); err == nil {
		*d = ""
		return nil
	}
	var s string
	if err := json.Unmarshal(data, &s); err != nil {
		return fmt.Errorf("invalid spk_is_dialect value %s: %w", trimmed, err)
	}
	*d = DialectValue(strings.ToLower(strings.TrimSpace(s)))
	return nil
}

// RopeScaling holds RoPE scaling metadata from talker_config.
type RopeScaling struct {
	Type         string `json:"type,omitempty"`
	RopeType     string `json:"rope_type,omitempty"`
	Interleaved  bool   `json:"interleaved,omitempty"`
	MRopeSection []int  `json:"mrope_section,omitempty"`
}

// CodePredictorConfig mirrors Qwen3TTSTalkerCodePredictorConfig.
type CodePredictorConfig struct {
	HiddenSize            int      `json:"hidden_size"`
	IntermediateSize      int      `json:"intermediate_size"`
	NumHiddenLayers       int      `json:"num_hidden_layers"`
	NumAttentionHeads     int      `json:"num_attention_heads"`
	NumKeyValueHeads      int      `json:"num_key_value_heads"`
	HeadDim               int      `json:"head_dim"`
	HiddenAct             string   `json:"hidden_act"`
	AttentionBias         bool     `json:"attention_bias"`
	RMSNormEps            float64  `json:"rms_norm_eps"`
	RopeTheta             float64  `json:"rope_theta"`
	VocabSize             int      `json:"vocab_size"`
	NumCodeGroups         int      `json:"num_code_groups"`
	SlidingWindow         *int     `json:"sliding_window"`
	LayerTypes            []string `json:"layer_types,omitempty"`
	MaxPositionEmbeddings int      `json:"max_position_embeddings"`
}

// TalkerConfig mirrors Qwen3TTSTalkerConfig.
type TalkerConfig struct {
	HiddenSize            int                     `json:"hidden_size"`
	IntermediateSize      int                     `json:"intermediate_size"`
	NumHiddenLayers       int                     `json:"num_hidden_layers"`
	NumAttentionHeads     int                     `json:"num_attention_heads"`
	NumKeyValueHeads      int                     `json:"num_key_value_heads"`
	HeadDim               int                     `json:"head_dim"`
	HiddenAct             string                  `json:"hidden_act"`
	AttentionBias         bool                    `json:"attention_bias"`
	RMSNormEps            float64                 `json:"rms_norm_eps"`
	RopeTheta             float64                 `json:"rope_theta"`
	RopeScaling           *RopeScaling            `json:"rope_scaling,omitempty"`
	VocabSize             int                     `json:"vocab_size"`
	TextVocabSize         int                     `json:"text_vocab_size"`
	TextHiddenSize        int                     `json:"text_hidden_size"`
	NumCodeGroups         int                     `json:"num_code_groups"`
	SlidingWindow         *int                    `json:"sliding_window"`
	MaxPositionEmbeddings int                     `json:"max_position_embeddings"`
	CodecPadID            int32                   `json:"codec_pad_id"`
	CodecBOSID            int32                   `json:"codec_bos_id"`
	CodecEOSTokenID       int32                   `json:"codec_eos_token_id"`
	CodecThinkID          int32                   `json:"codec_think_id"`
	CodecNoThinkID        int32                   `json:"codec_nothink_id"`
	CodecThinkBOSID       int32                   `json:"codec_think_bos_id"`
	CodecThinkEOSID       int32                   `json:"codec_think_eos_id"`
	CodecLanguageID       map[string]int32        `json:"codec_language_id,omitempty"`
	SpkID                 map[string]int32        `json:"spk_id,omitempty"`
	SpkIsDialect          map[string]DialectValue `json:"spk_is_dialect,omitempty"`
	CodePredictorConfig   CodePredictorConfig     `json:"code_predictor_config"`
}

// SpeakerEncoderConfig mirrors Qwen3TTSSpeakerEncoderConfig.
type SpeakerEncoderConfig struct {
	SampleRate           int   `json:"sample_rate"`
	EncDim               int   `json:"enc_dim"`
	MelDim               int   `json:"mel_dim"`
	EncChannels          []int `json:"enc_channels,omitempty"`
	EncKernelSizes       []int `json:"enc_kernel_sizes,omitempty"`
	EncDilations         []int `json:"enc_dilations,omitempty"`
	EncAttentionChannels int   `json:"enc_attention_channels,omitempty"`
	EncRes2NetScale      int   `json:"enc_res2net_scale,omitempty"`
	EncSEChannels        int   `json:"enc_se_channels,omitempty"`
}

// GenerationConfig holds optional defaults from generation_config.json.
type GenerationConfig struct {
	DoSample             *bool    `json:"do_sample,omitempty"`
	TopK                 *int     `json:"top_k,omitempty"`
	TopP                 *float64 `json:"top_p,omitempty"`
	Temperature          *float64 `json:"temperature,omitempty"`
	RepetitionPenalty    *float64 `json:"repetition_penalty,omitempty"`
	SubtalkerDoSample    *bool    `json:"subtalker_dosample,omitempty"`
	SubtalkerTopK        *int     `json:"subtalker_top_k,omitempty"`
	SubtalkerTopP        *float64 `json:"subtalker_top_p,omitempty"`
	SubtalkerTemperature *float64 `json:"subtalker_temperature,omitempty"`
	MaxNewTokens         *int     `json:"max_new_tokens,omitempty"`
}

// SpeechTokenizerDecoderConfig mirrors Qwen3TTSTokenizerV2DecoderConfig.
type SpeechTokenizerDecoderConfig struct {
	CodebookDim            int     `json:"codebook_dim"`
	CodebookSize           int     `json:"codebook_size"`
	NumQuantizers          int     `json:"num_quantizers"`
	LatentDim              int     `json:"latent_dim"`
	HiddenSize             int     `json:"hidden_size"`
	IntermediateSize       int     `json:"intermediate_size"`
	NumHiddenLayers        int     `json:"num_hidden_layers"`
	NumAttentionHeads      int     `json:"num_attention_heads"`
	NumKeyValueHeads       int     `json:"num_key_value_heads"`
	HeadDim                int     `json:"head_dim"`
	HiddenAct              string  `json:"hidden_act"`
	AttentionBias          bool    `json:"attention_bias"`
	RMSNormEps             float64 `json:"rms_norm_eps"`
	RopeTheta              float64 `json:"rope_theta"`
	SlidingWindow          int     `json:"sliding_window"`
	LayerScaleInitialScale float64 `json:"layer_scale_initial_scale"`
	DecoderDim             int     `json:"decoder_dim"`
	UpsampleRates          []int   `json:"upsample_rates"`
	UpsamplingRatios       []int   `json:"upsampling_ratios"`
	MaxPositionEmbeddings  int     `json:"max_position_embeddings"`
}

// TotalUpsample returns the product of upsampling_ratios and upsample_rates.
func (d SpeechTokenizerDecoderConfig) TotalUpsample() int {
	total := 1
	for _, r := range d.UpsamplingRatios {
		if r > 0 {
			total *= r
		}
	}
	for _, r := range d.UpsampleRates {
		if r > 0 {
			total *= r
		}
	}
	return total
}

// SpeechTokenizerEncoderConfig mirrors the Mimi encoder config inside speech_tokenizer/config.json.
type SpeechTokenizerEncoderConfig struct {
	AudioChannels         int     `json:"audio_channels"`
	NumFilters            int     `json:"num_filters"`
	HiddenSize            int     `json:"hidden_size"`
	IntermediateSize      int     `json:"intermediate_size"`
	NumHiddenLayers       int     `json:"num_hidden_layers"`
	NumAttentionHeads     int     `json:"num_attention_heads"`
	NumKeyValueHeads      int     `json:"num_key_value_heads"`
	HeadDim               int     `json:"head_dim"`
	KernelSize            int     `json:"kernel_size"`
	LastKernelSize        int     `json:"last_kernel_size"`
	ResidualKernelSize    int     `json:"residual_kernel_size"`
	Compress              int     `json:"compress"`
	DilationGrowthRate    int     `json:"dilation_growth_rate"`
	NormEps               float64 `json:"norm_eps"`
	RopeTheta             float64 `json:"rope_theta"`
	SlidingWindow         int     `json:"sliding_window"`
	UpsamplingRatios      []int   `json:"upsampling_ratios"`
	CodebookDim           int     `json:"codebook_dim"`
	CodebookSize          int     `json:"codebook_size"`
	NumQuantizers         int     `json:"num_quantizers"`
	NumSemanticQuantizers int     `json:"num_semantic_quantizers"`
	UseCausalConv         bool    `json:"use_causal_conv"`
	PadMode               string  `json:"pad_mode"`
	SamplingRate          int     `json:"sampling_rate"`
}

// SpeechTokenizerConfig mirrors speech_tokenizer/config.json.
type SpeechTokenizerConfig struct {
	ModelType           string                       `json:"model_type"`
	InputSampleRate     int                          `json:"input_sample_rate"`
	OutputSampleRate    int                          `json:"output_sample_rate"`
	DecodeUpsampleRate  int                          `json:"decode_upsample_rate"`
	EncodeDownsample    int                          `json:"encode_downsample_rate"`
	DecoderConfig       SpeechTokenizerDecoderConfig `json:"decoder_config"`
	EncoderConfig       SpeechTokenizerEncoderConfig `json:"encoder_config"`
	EncoderValidNumCode int                          `json:"encoder_valid_num_quantizers"`
}

// Config aggregates config.json, generation_config.json, and speech_tokenizer/config.json.
type Config struct {
	ModelType      string                `json:"model_type"`
	TokenizerType  string                `json:"tokenizer_type"`
	TTSModelType   string                `json:"tts_model_type"`
	TTSModelSize   string                `json:"tts_model_size"`
	TTSBOSTokenID  int32                 `json:"tts_bos_token_id"`
	TTSEOSTokenID  int32                 `json:"tts_eos_token_id"`
	TTSPadTokenID  int32                 `json:"tts_pad_token_id"`
	IMStartTokenID int32                 `json:"im_start_token_id"`
	IMEndTokenID   int32                 `json:"im_end_token_id"`
	Talker         TalkerConfig          `json:"talker_config"`
	SpeakerEncoder SpeakerEncoderConfig  `json:"speaker_encoder_config"`
	Generation     GenerationConfig      `json:"-"`
	SpeechTok      SpeechTokenizerConfig `json:"-"`
}

// DefaultLanguageIDs are fallback codec language token IDs when omitted from config.json.
// Real checkpoints always supply authoritative IDs in talker_config.codec_language_id.
var defaultCodecLanguageIDs = map[string]int32{
	"english":    2050,
	"german":     2053,
	"spanish":    2054,
	"chinese":    2055,
	"japanese":   2058,
	"french":     2061,
	"korean":     2064,
	"russian":    2069,
	"italian":    2070,
	"portuguese": 2071,
}

// LoadConfig loads config.json, optional generation_config.json, and
// speech_tokenizer/config.json from a Hugging Face Qwen3-TTS snapshot directory.
func LoadConfig(dir string) (*Config, error) {
	if strings.TrimSpace(dir) == "" {
		return nil, fmt.Errorf("model directory is required")
	}
	rawCfg, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("read config.json: %w", err)
	}
	var cfg Config
	if err := json.Unmarshal(rawCfg, &cfg); err != nil {
		return nil, fmt.Errorf("parse config.json: %w", err)
	}

	genPath := filepath.Join(dir, "generation_config.json")
	if data, err := os.ReadFile(genPath); err == nil {
		if err := json.Unmarshal(data, &cfg.Generation); err != nil {
			return nil, fmt.Errorf("parse generation_config.json: %w", err)
		}
	} else if !os.IsNotExist(err) {
		return nil, fmt.Errorf("read generation_config.json: %w", err)
	}

	tokCfgPath := filepath.Join(dir, "speech_tokenizer", "config.json")
	if data, err := os.ReadFile(tokCfgPath); err == nil {
		if err := json.Unmarshal(data, &cfg.SpeechTok); err != nil {
			return nil, fmt.Errorf("parse speech_tokenizer/config.json: %w", err)
		}
	} else if !os.IsNotExist(err) {
		return nil, fmt.Errorf("read speech_tokenizer/config.json: %w", err)
	}

	cfg.applyDefaults()
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	return &cfg, nil
}

func (c *Config) applyDefaults() {
	c.TTSModelType = strings.ToLower(strings.TrimSpace(c.TTSModelType))
	c.TTSModelSize = strings.ToLower(strings.TrimSpace(c.TTSModelSize))

	is06B := strings.Contains(c.TTSModelSize, "0b6") || strings.Contains(c.TTSModelSize, "0.6b")
	if c.Talker.HiddenSize == 0 {
		if is06B {
			c.Talker.HiddenSize = 1024
		} else {
			c.Talker.HiddenSize = 2048
		}
	}
	if c.Talker.IntermediateSize == 0 {
		if is06B || c.Talker.HiddenSize == 1024 {
			c.Talker.IntermediateSize = 3072
		} else {
			c.Talker.IntermediateSize = 6144
		}
	}
	if c.Talker.NumHiddenLayers == 0 {
		c.Talker.NumHiddenLayers = 28
	}
	if c.Talker.NumAttentionHeads == 0 {
		c.Talker.NumAttentionHeads = 16
	}
	if c.Talker.NumKeyValueHeads == 0 {
		c.Talker.NumKeyValueHeads = 8
	}
	if c.Talker.HeadDim == 0 {
		c.Talker.HeadDim = 128
	}
	if c.Talker.HiddenAct == "" {
		c.Talker.HiddenAct = "silu"
	}
	if c.Talker.RMSNormEps == 0 {
		c.Talker.RMSNormEps = 1e-6
	}
	if c.Talker.RopeTheta == 0 {
		c.Talker.RopeTheta = 1e6
	}
	if c.Talker.VocabSize == 0 {
		c.Talker.VocabSize = 3072
	}
	if c.Talker.TextVocabSize == 0 {
		c.Talker.TextVocabSize = 151936
	}
	if c.Talker.TextHiddenSize == 0 {
		c.Talker.TextHiddenSize = 2048
	}
	if c.Talker.NumCodeGroups == 0 {
		c.Talker.NumCodeGroups = 16
	}
	if c.Talker.CodecPadID == 0 {
		c.Talker.CodecPadID = 2148
	}
	if c.Talker.CodecBOSID == 0 {
		c.Talker.CodecBOSID = 2149
	}
	if c.Talker.CodecEOSTokenID == 0 {
		c.Talker.CodecEOSTokenID = 2150
	}
	if c.Talker.CodecThinkID == 0 {
		c.Talker.CodecThinkID = 2154
	}
	if c.Talker.CodecNoThinkID == 0 {
		c.Talker.CodecNoThinkID = 2155
	}
	if c.Talker.CodecThinkBOSID == 0 {
		c.Talker.CodecThinkBOSID = 2156
	}
	if c.Talker.CodecThinkEOSID == 0 {
		c.Talker.CodecThinkEOSID = 2157
	}
	if c.TTSPadTokenID == 0 {
		c.TTSPadTokenID = 151671
	}
	if c.TTSBOSTokenID == 0 {
		c.TTSBOSTokenID = 151672
	}
	if c.TTSEOSTokenID == 0 {
		c.TTSEOSTokenID = 151673
	}
	if c.IMStartTokenID == 0 {
		c.IMStartTokenID = 151644
	}
	if c.IMEndTokenID == 0 {
		c.IMEndTokenID = 151645
	}

	// Normalize maps to lowercase keys.
	if len(c.Talker.CodecLanguageID) == 0 {
		c.Talker.CodecLanguageID = make(map[string]int32, len(defaultCodecLanguageIDs))
		for k, v := range defaultCodecLanguageIDs {
			c.Talker.CodecLanguageID[k] = v
		}
	} else {
		norm := make(map[string]int32, len(c.Talker.CodecLanguageID))
		for k, v := range c.Talker.CodecLanguageID {
			norm[strings.ToLower(strings.TrimSpace(k))] = v
		}
		c.Talker.CodecLanguageID = norm
	}
	if len(c.Talker.SpkID) > 0 {
		norm := make(map[string]int32, len(c.Talker.SpkID))
		for k, v := range c.Talker.SpkID {
			norm[strings.ToLower(strings.TrimSpace(k))] = v
		}
		c.Talker.SpkID = norm
	}
	if len(c.Talker.SpkIsDialect) > 0 {
		norm := make(map[string]DialectValue, len(c.Talker.SpkIsDialect))
		for k, v := range c.Talker.SpkIsDialect {
			norm[strings.ToLower(strings.TrimSpace(k))] = DialectValue(strings.ToLower(strings.TrimSpace(string(v))))
		}
		c.Talker.SpkIsDialect = norm
	}

	cp := &c.Talker.CodePredictorConfig
	if cp.HiddenSize == 0 {
		cp.HiddenSize = 1024
	}
	if cp.IntermediateSize == 0 {
		cp.IntermediateSize = 3072
	}
	if cp.NumHiddenLayers == 0 {
		cp.NumHiddenLayers = 5
	}
	if cp.NumAttentionHeads == 0 {
		cp.NumAttentionHeads = 16
	}
	if cp.NumKeyValueHeads == 0 {
		cp.NumKeyValueHeads = 8
	}
	if cp.HeadDim == 0 {
		cp.HeadDim = 128
	}
	if cp.HiddenAct == "" {
		cp.HiddenAct = "silu"
	}
	if cp.RMSNormEps == 0 {
		cp.RMSNormEps = 1e-6
	}
	if cp.RopeTheta == 0 {
		cp.RopeTheta = 1e6
	}
	if cp.VocabSize == 0 {
		cp.VocabSize = 2048
	}
	if cp.NumCodeGroups == 0 {
		cp.NumCodeGroups = c.Talker.NumCodeGroups
	}

	if c.SpeakerEncoder.SampleRate == 0 {
		c.SpeakerEncoder.SampleRate = DefaultSampleRate
	}
	if c.SpeakerEncoder.EncDim == 0 {
		c.SpeakerEncoder.EncDim = 1024
	}
	if c.SpeakerEncoder.MelDim == 0 {
		c.SpeakerEncoder.MelDim = 128
	}
	if len(c.SpeakerEncoder.EncChannels) == 0 {
		c.SpeakerEncoder.EncChannels = []int{512, 512, 512, 512, 1536}
	}
	if len(c.SpeakerEncoder.EncKernelSizes) == 0 {
		c.SpeakerEncoder.EncKernelSizes = []int{5, 3, 3, 3, 1}
	}
	if len(c.SpeakerEncoder.EncDilations) == 0 {
		c.SpeakerEncoder.EncDilations = []int{1, 2, 3, 4, 1}
	}
	if c.SpeakerEncoder.EncAttentionChannels == 0 {
		c.SpeakerEncoder.EncAttentionChannels = 128
	}
	if c.SpeakerEncoder.EncRes2NetScale == 0 {
		c.SpeakerEncoder.EncRes2NetScale = 8
	}
	if c.SpeakerEncoder.EncSEChannels == 0 {
		c.SpeakerEncoder.EncSEChannels = 128
	}

	st := &c.SpeechTok
	if st.OutputSampleRate == 0 {
		st.OutputSampleRate = DefaultSampleRate
	}
	dc := &st.DecoderConfig
	if dc.CodebookDim == 0 {
		dc.CodebookDim = 512
	}
	if dc.CodebookSize == 0 {
		dc.CodebookSize = 2048
	}
	if dc.NumQuantizers == 0 {
		dc.NumQuantizers = c.Talker.NumCodeGroups
	}
	if dc.LatentDim == 0 {
		dc.LatentDim = 1024
	}
	if dc.HiddenSize == 0 {
		dc.HiddenSize = 512
	}
	if dc.IntermediateSize == 0 {
		dc.IntermediateSize = 1024
	}
	if dc.NumHiddenLayers == 0 {
		dc.NumHiddenLayers = 8
	}
	if dc.NumAttentionHeads == 0 {
		dc.NumAttentionHeads = 16
	}
	if dc.NumKeyValueHeads == 0 {
		dc.NumKeyValueHeads = dc.NumAttentionHeads
	}
	if dc.HeadDim == 0 {
		dc.HeadDim = 64
	}
	if dc.HiddenAct == "" {
		dc.HiddenAct = "silu"
	}
	if dc.RMSNormEps == 0 {
		dc.RMSNormEps = 1e-5
	}
	if dc.RopeTheta == 0 {
		dc.RopeTheta = 10000
	}
	if dc.SlidingWindow == 0 {
		dc.SlidingWindow = 72
	}
	if dc.LayerScaleInitialScale == 0 {
		dc.LayerScaleInitialScale = 0.01
	}
	if dc.DecoderDim == 0 {
		dc.DecoderDim = 1536
	}
	if len(dc.UpsamplingRatios) == 0 {
		dc.UpsamplingRatios = []int{2, 2}
	}
	if len(dc.UpsampleRates) == 0 {
		dc.UpsampleRates = []int{8, 5, 4, 3}
	}
	if st.DecodeUpsampleRate == 0 {
		st.DecodeUpsampleRate = dc.TotalUpsample()
	}
	if st.InputSampleRate == 0 {
		st.InputSampleRate = DefaultSampleRate
	}
	if st.EncodeDownsample == 0 {
		st.EncodeDownsample = 1920
	}
	if st.EncoderValidNumCode == 0 {
		st.EncoderValidNumCode = 16
	}
	ec := &st.EncoderConfig
	if ec.AudioChannels == 0 {
		ec.AudioChannels = 1
	}
	if ec.NumFilters == 0 {
		ec.NumFilters = 64
	}
	if ec.HiddenSize == 0 {
		ec.HiddenSize = 512
	}
	if ec.IntermediateSize == 0 {
		ec.IntermediateSize = 2048
	}
	if ec.NumHiddenLayers == 0 {
		ec.NumHiddenLayers = 8
	}
	if ec.NumAttentionHeads == 0 {
		ec.NumAttentionHeads = 8
	}
	if ec.NumKeyValueHeads == 0 {
		ec.NumKeyValueHeads = ec.NumAttentionHeads
	}
	if ec.HeadDim == 0 {
		ec.HeadDim = 64
	}
	if ec.KernelSize == 0 {
		ec.KernelSize = 7
	}
	if ec.LastKernelSize == 0 {
		ec.LastKernelSize = 3
	}
	if ec.ResidualKernelSize == 0 {
		ec.ResidualKernelSize = 3
	}
	if ec.Compress == 0 {
		ec.Compress = 2
	}
	if ec.DilationGrowthRate == 0 {
		ec.DilationGrowthRate = 2
	}
	if ec.NormEps == 0 {
		ec.NormEps = 1e-5
	}
	if ec.RopeTheta == 0 {
		ec.RopeTheta = 10000.0
	}
	if ec.SlidingWindow == 0 {
		ec.SlidingWindow = 250
	}
	if len(ec.UpsamplingRatios) == 0 {
		ec.UpsamplingRatios = []int{8, 6, 5, 4}
	}
	if ec.CodebookDim == 0 {
		ec.CodebookDim = 256
	}
	if ec.CodebookSize == 0 {
		ec.CodebookSize = 2048
	}
	if ec.NumQuantizers == 0 {
		ec.NumQuantizers = 32
	}
	if ec.NumSemanticQuantizers == 0 {
		ec.NumSemanticQuantizers = 1
	}
	if ec.PadMode == "" {
		ec.PadMode = "constant"
	}
	if ec.SamplingRate == 0 {
		ec.SamplingRate = DefaultSampleRate
	}
}

// Validate checks structural invariants required for inference.
func (c *Config) Validate() error {
	if c.Talker.HiddenSize <= 0 || c.Talker.NumHiddenLayers <= 0 || c.Talker.NumAttentionHeads <= 0 || c.Talker.NumKeyValueHeads <= 0 {
		return fmt.Errorf("invalid talker dimensions: hidden=%d layers=%d q_heads=%d kv_heads=%d",
			c.Talker.HiddenSize, c.Talker.NumHiddenLayers, c.Talker.NumAttentionHeads, c.Talker.NumKeyValueHeads)
	}
	if c.Talker.NumAttentionHeads%c.Talker.NumKeyValueHeads != 0 {
		return fmt.Errorf("talker q_heads (%d) must be divisible by kv_heads (%d)",
			c.Talker.NumAttentionHeads, c.Talker.NumKeyValueHeads)
	}
	if c.Talker.NumCodeGroups < 2 {
		return fmt.Errorf("talker num_code_groups must be >= 2, got %d", c.Talker.NumCodeGroups)
	}
	cp := c.Talker.CodePredictorConfig
	if cp.HiddenSize <= 0 || cp.NumHiddenLayers <= 0 || cp.NumAttentionHeads <= 0 || cp.NumKeyValueHeads <= 0 {
		return fmt.Errorf("invalid code_predictor dimensions: hidden=%d layers=%d q_heads=%d kv_heads=%d",
			cp.HiddenSize, cp.NumHiddenLayers, cp.NumAttentionHeads, cp.NumKeyValueHeads)
	}
	if cp.NumAttentionHeads%cp.NumKeyValueHeads != 0 {
		return fmt.Errorf("code_predictor q_heads (%d) must be divisible by kv_heads (%d)",
			cp.NumAttentionHeads, cp.NumKeyValueHeads)
	}
	dc := c.SpeechTok.DecoderConfig
	if dc.NumQuantizers != c.Talker.NumCodeGroups {
		return fmt.Errorf("speech tokenizer num_quantizers (%d) != talker num_code_groups (%d)",
			dc.NumQuantizers, c.Talker.NumCodeGroups)
	}
	if dc.CodebookDim <= 0 || dc.CodebookDim%2 != 0 {
		return fmt.Errorf("speech tokenizer codebook_dim must be positive and even, got %d", dc.CodebookDim)
	}
	if c.TTSModelType != "" && c.TTSModelType != "voice_design" && c.TTSModelType != "custom_voice" && c.TTSModelType != "base" {
		return fmt.Errorf("unsupported tts_model_type %q (want voice_design, custom_voice, or base)", c.TTSModelType)
	}
	return nil
}

// SupportsInstruct reports whether natural-language style instructions should be included.
// Upstream Qwen3TTSModel disables instruct for custom_voice 0.6B checkpoints.
func (c *Config) SupportsInstruct() bool {
	if c.TTSModelType == "custom_voice" && (strings.Contains(c.TTSModelSize, "0b6") || strings.Contains(c.TTSModelSize, "0.6b")) {
		return false
	}
	return true
}

// SupportedLanguages returns sorted supported language names including "auto".
func (c *Config) SupportedLanguages() []string {
	out := make([]string, 0, len(c.Talker.CodecLanguageID)+1)
	out = append(out, "auto")
	for k := range c.Talker.CodecLanguageID {
		if !strings.Contains(k, "dialect") {
			out = append(out, k)
		}
	}
	sort.Strings(out)
	return out
}

// SupportedSpeakers returns sorted speaker names defined by spk_id.
func (c *Config) SupportedSpeakers() []string {
	out := make([]string, 0, len(c.Talker.SpkID))
	for k := range c.Talker.SpkID {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// ResolveLanguageID returns (languageID, hasLanguageID) applying upstream dialect rules.
func (c *Config) ResolveLanguageID(language, speaker string) (int32, bool, error) {
	lang := strings.ToLower(strings.TrimSpace(language))
	if lang == "" {
		lang = "auto"
	}
	var (
		langID int32
		hasID  bool
	)
	if lang != "auto" {
		id, ok := c.Talker.CodecLanguageID[lang]
		if !ok {
			return 0, false, fmt.Errorf("unsupported language %q (supported: %s)", language, strings.Join(c.SupportedLanguages(), ", "))
		}
		langID = id
		hasID = true
	}
	spk := strings.ToLower(strings.TrimSpace(speaker))
	if spk != "" && (lang == "chinese" || lang == "auto") {
		if dialect := string(c.Talker.SpkIsDialect[spk]); dialect != "" {
			if id, ok := c.Talker.CodecLanguageID[dialect]; ok {
				langID = id
				hasID = true
			}
		}
	}
	return langID, hasID, nil
}

// ResolveSpeakerID returns (spkID, hasSpeaker) for CustomVoice models.
func (c *Config) ResolveSpeakerID(speaker string) (int32, bool, error) {
	spk := strings.ToLower(strings.TrimSpace(speaker))
	if spk == "" {
		return 0, false, nil
	}
	id, ok := c.Talker.SpkID[spk]
	if !ok {
		return 0, false, fmt.Errorf("unsupported speaker %q (supported: %s)", speaker, strings.Join(c.SupportedSpeakers(), ", "))
	}
	return id, true, nil
}
