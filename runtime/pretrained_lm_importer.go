package eosruntime

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	eosartifact "m31labs.dev/eos/artifact/eos"
	mll "m31labs.dev/mll"
)

const PretrainedLMPackageVersion = "manta/pretrained-lm-package/v1"

var tagXPLM = [4]byte{'X', 'P', 'L', 'M'}

const xplmBinaryMagic = "XPLM"
const xplmBinaryFormatVersion uint32 = 1

// PretrainedLMImportOptions configures importing a Hugging Face causal LM snapshot into a sealed .mll file.
type PretrainedLMImportOptions struct {
	SourceDir          string
	OutPath            string
	ModelName          string
	WeightFormat       WeightQuantFormat
	GroupSize          int
	AllowMissingLMHead bool
	// Set both fields for a calibrated Q4 import with selected Q8
	// projections. Each text starts a fresh context.
	CalibrationTexts []string
	Q8BudgetBytes    int64
}

// PretrainedLMImportReport summarizes a completed HF safetensors -> .mll import.
type PretrainedLMImportReport struct {
	Status         string            `json:"status"`
	SourceDir      string            `json:"source_dir"`
	OutputPath     string            `json:"output_path"`
	ModelName      string            `json:"model_name,omitempty"`
	Architecture   string            `json:"architecture,omitempty"`
	ModelType      string            `json:"model_type,omitempty"`
	WeightFormat   WeightQuantFormat `json:"weight_format"`
	GroupSize      int               `json:"group_size"`
	TensorCount    int               `json:"tensor_count"`
	PackageBytes   int64             `json:"package_bytes"`
	IdentitySHA256 string            `json:"identity_sha256"`
	WeightsSHA256  string            `json:"weights_sha256"`
	Config         DecoderConfig     `json:"config"`

	Precision *LMPrecisionReport `json:"precision,omitempty"`
}

// PretrainedLMPackage holds a source-free loaded causal LM runtime, tokenizer, and verified metadata.
type PretrainedLMPackage struct {
	Version        string
	ModelName      string
	Architecture   string
	Config         DecoderConfig
	WeightFormat   WeightQuantFormat
	GroupSize      int
	IdentitySHA256 string
	WeightsSHA256  string
	PackageSHA256  string
	ConfigJSON     []byte
	TokenizerJSON  []byte
	Model          *DecoderModel
	Tokenizer      *HFBPETokenizer
}

type hfLMConfigJSON struct {
	Architectures         []string        `json:"architectures,omitempty"`
	ModelType             string          `json:"model_type,omitempty"`
	VocabSize             int             `json:"vocab_size"`
	HiddenSize            int             `json:"hidden_size"`
	IntermediateSize      int             `json:"intermediate_size"`
	NumHiddenLayers       int             `json:"num_hidden_layers"`
	NumAttentionHeads     int             `json:"num_attention_heads"`
	NumKeyValueHeads      int             `json:"num_key_value_heads"`
	HeadDim               int             `json:"head_dim,omitempty"`
	MaxPositionEmbeddings int             `json:"max_position_embeddings"`
	RMSNormEps            float64         `json:"rms_norm_eps,omitempty"`
	RopeTheta             float64         `json:"rope_theta,omitempty"`
	TieWordEmbeddings     bool            `json:"tie_word_embeddings"`
	AttentionBias         bool            `json:"attention_bias,omitempty"`
	BOSTokenID            json.RawMessage `json:"bos_token_id,omitempty"`
	EOSTokenID            json.RawMessage `json:"eos_token_id,omitempty"`
	LoopStart             int             `json:"loop_start,omitempty"`
	LoopEnd               int             `json:"loop_end,omitempty"`
	LoopPasses            int             `json:"loop_passes,omitempty"`
	SlidingWindowSize     int             `json:"sliding_window_size,omitempty"`
	GlobalLayerStride     int             `json:"global_layer_stride,omitempty"`
	FinalLogitSoftcap     float64         `json:"final_logit_softcap,omitempty"`
	UseQKNorm             bool            `json:"use_qk_norm,omitempty"`
}

// ExportDecoderMLLOptions configures exporting an in-memory or trained decoder model
// (from HF-named or FastTransformerEngine-named FP32 weight maps) into a sealed .mll file.
type ExportDecoderMLLOptions struct {
	OutPath       string
	ModelName     string
	Architecture  string
	Config        DecoderConfig
	Weights       map[string][]float32
	TokenizerJSON []byte
	WeightFormat  WeightQuantFormat
	GroupSize     int
}

type pretrainedLMTensorDesc struct {
	Name         string            `json:"name"`
	Format       WeightQuantFormat `json:"format"`
	Shape        []int             `json:"shape"`
	GroupSize    int               `json:"group_size,omitempty"`
	DataOffset   uint64            `json:"data_offset"`
	DataLen      uint64            `json:"data_len"`
	ScalesOffset uint64            `json:"scales_offset,omitempty"`
	ScalesLen    uint64            `json:"scales_len,omitempty"`
	SHA256       string            `json:"sha256"`
}

type pretrainedLMManifest struct {
	Version              string                   `json:"version"`
	ModelName            string                   `json:"model_name,omitempty"`
	Architecture         string                   `json:"architecture,omitempty"`
	Config               DecoderConfig            `json:"config"`
	WeightFormat         WeightQuantFormat        `json:"weight_format"`
	GroupSize            int                      `json:"group_size"`
	ConfigJSON           []byte                   `json:"config_json"`
	TokenizerJSON        []byte                   `json:"tokenizer_json"`
	TokenizerConfigJSON  []byte                   `json:"tokenizer_config_json,omitempty"`
	GenerationConfigJSON []byte                   `json:"generation_config_json,omitempty"`
	Tensors              []pretrainedLMTensorDesc `json:"tensors"`
	WeightsSHA256        string                   `json:"weights_sha256"`
	IdentitySHA256       string                   `json:"identity_sha256"`
}

// ImportPretrainedLMFromDir converts a Hugging Face causal LM directory
// (config.json + *.safetensors + tokenizer.json) into a sealed .mll package.
func ImportPretrainedLMFromDir(opts PretrainedLMImportOptions) (PretrainedLMImportReport, error) {
	if opts.SourceDir == "" {
		return PretrainedLMImportReport{}, fmt.Errorf("source directory is required")
	}
	if opts.OutPath == "" {
		return PretrainedLMImportReport{}, fmt.Errorf("output .mll path is required")
	}
	format := opts.WeightFormat
	if format == "" {
		format = WeightFormatF32
	}
	if _, err := ParseWeightQuantFormat(string(format)); err != nil {
		return PretrainedLMImportReport{}, err
	}
	groupSize := opts.GroupSize
	if groupSize <= 0 {
		groupSize = defaultLinearWeightGroupSize
	}

	configJSON, err := os.ReadFile(filepath.Join(opts.SourceDir, "config.json"))
	if err != nil {
		return PretrainedLMImportReport{}, fmt.Errorf("read config.json: %w", err)
	}
	tokenizerJSON, err := os.ReadFile(filepath.Join(opts.SourceDir, "tokenizer.json"))
	if err != nil {
		return PretrainedLMImportReport{}, fmt.Errorf("read tokenizer.json: %w", err)
	}
	tok, err := LoadHFBPETokenizerFromBytes(tokenizerJSON)
	if err != nil {
		return PretrainedLMImportReport{}, fmt.Errorf("validate tokenizer.json: %w", err)
	}
	tokenizerConfigJSON, err := readOptionalPretrainedBERTPackageFile(opts.SourceDir, "tokenizer_config.json")
	if err != nil {
		return PretrainedLMImportReport{}, err
	}
	generationConfigJSON, err := readOptionalPretrainedBERTPackageFile(opts.SourceDir, "generation_config.json")
	if err != nil {
		return PretrainedLMImportReport{}, err
	}

	collection, err := readLMSafeTensorsCollectionFromDir(opts.SourceDir)
	if err != nil {
		return PretrainedLMImportReport{}, err
	}

	cfg, arch, err := parseHFLMConfig(configJSON, collection)
	if err != nil {
		return PretrainedLMImportReport{}, err
	}

	var prompts [][]int32
	if opts.Q8BudgetBytes != 0 || len(opts.CalibrationTexts) != 0 {
		if opts.Q8BudgetBytes <= 0 || format != WeightFormatQ4 || len(opts.CalibrationTexts) == 0 {
			return PretrainedLMImportReport{}, fmt.Errorf("calibration requires Q4, a positive Q8 byte budget and at least one prompt")
		}
		for i, s := range opts.CalibrationTexts {
			tokens := tok.Encode(s)
			if strings.TrimSpace(s) == "" || len(tokens) == 0 || len(tokens) > cfg.MaxPositionEmbeddings {
				return PretrainedLMImportReport{}, fmt.Errorf("calibration prompt %d must contain 1 to %d tokens", i+1, cfg.MaxPositionEmbeddings)
			}
			prompts = append(prompts, tokens)
		}
	}
	tensorDir := filepath.Dir(collection.Path)
	builder := newPretrainedLMPayloadBuilder(format, groupSize)

	loadTensorF32 := func(canonicalName string, wantShape ...int) ([]float32, error) {
		actualName, ok := resolveLMTensorName(collection, canonicalName)
		if !ok {
			actualName = canonicalName
		}
		loaded, err := LoadSafeTensorFloat32Data(collection, tensorDir, []string{actualName})
		if err != nil {
			return nil, err
		}
		td, ok := loaded[actualName]
		if !ok {
			return nil, fmt.Errorf("missing tensor %q", canonicalName)
		}
		if len(td.Shape) != len(wantShape) {
			return nil, fmt.Errorf("tensor %q rank = %d (%v), want %v", canonicalName, len(td.Shape), td.Shape, wantShape)
		}
		for i, dim := range wantShape {
			if int(td.Shape[i]) != dim {
				return nil, fmt.Errorf("tensor %q shape = %v, want %v", canonicalName, td.Shape, wantShape)
			}
		}
		return td.Values, nil
	}

	loadAndPack2D := func(name string, rows, cols int) error {
		vals, err := loadTensorF32(name, rows, cols)
		if err != nil {
			return err
		}
		return builder.pack2D(name, rows, cols, vals)
	}

	loadAndPack1D := func(name string, length int) error {
		vals, err := loadTensorF32(name, length)
		if err != nil {
			return err
		}
		return builder.pack1D(name, length, vals)
	}

	if err := loadAndPack2D("model.embed_tokens.weight", cfg.VocabSize, cfg.HiddenSize); err != nil {
		return PretrainedLMImportReport{}, err
	}

	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim

	for l := 0; l < cfg.NumHiddenLayers; l++ {
		prefix := fmt.Sprintf("model.layers.%d.", l)
		if err := loadAndPack1D(prefix+"input_layernorm.weight", cfg.HiddenSize); err != nil {
			return PretrainedLMImportReport{}, err
		}
		if err := loadAndPack2D(prefix+"self_attn.q_proj.weight", qDim, cfg.HiddenSize); err != nil {
			return PretrainedLMImportReport{}, err
		}
		if err := loadAndPack2D(prefix+"self_attn.k_proj.weight", kvDim, cfg.HiddenSize); err != nil {
			return PretrainedLMImportReport{}, err
		}
		if err := loadAndPack2D(prefix+"self_attn.v_proj.weight", kvDim, cfg.HiddenSize); err != nil {
			return PretrainedLMImportReport{}, err
		}
		if err := loadAndPack2D(prefix+"self_attn.o_proj.weight", cfg.HiddenSize, qDim); err != nil {
			return PretrainedLMImportReport{}, err
		}
		if _, ok := resolveLMTensorName(collection, prefix+"self_attn.q_proj.bias"); ok {
			if err := loadAndPack1D(prefix+"self_attn.q_proj.bias", qDim); err != nil {
				return PretrainedLMImportReport{}, err
			}
		} else if cfg.UseQKVBiases {
			return PretrainedLMImportReport{}, fmt.Errorf("missing expected Qwen2 bias tensor %q", prefix+"self_attn.q_proj.bias")
		}
		if _, ok := resolveLMTensorName(collection, prefix+"self_attn.k_proj.bias"); ok {
			if err := loadAndPack1D(prefix+"self_attn.k_proj.bias", kvDim); err != nil {
				return PretrainedLMImportReport{}, err
			}
		} else if cfg.UseQKVBiases {
			return PretrainedLMImportReport{}, fmt.Errorf("missing expected Qwen2 bias tensor %q", prefix+"self_attn.k_proj.bias")
		}
		if _, ok := resolveLMTensorName(collection, prefix+"self_attn.v_proj.bias"); ok {
			if err := loadAndPack1D(prefix+"self_attn.v_proj.bias", kvDim); err != nil {
				return PretrainedLMImportReport{}, err
			}
		} else if cfg.UseQKVBiases {
			return PretrainedLMImportReport{}, fmt.Errorf("missing expected Qwen2 bias tensor %q", prefix+"self_attn.v_proj.bias")
		}
		if _, ok := resolveLMTensorName(collection, prefix+"self_attn.o_proj.bias"); ok {
			if err := loadAndPack1D(prefix+"self_attn.o_proj.bias", cfg.HiddenSize); err != nil {
				return PretrainedLMImportReport{}, err
			}
		}
		if cfg.UseQKNorm {
			if err := loadAndPack1D(prefix+"self_attn.q_norm.weight", cfg.HeadDim); err != nil {
				return PretrainedLMImportReport{}, err
			}
			if err := loadAndPack1D(prefix+"self_attn.k_norm.weight", cfg.HeadDim); err != nil {
				return PretrainedLMImportReport{}, err
			}
		}
		if err := loadAndPack1D(prefix+"post_attention_layernorm.weight", cfg.HiddenSize); err != nil {
			return PretrainedLMImportReport{}, err
		}
		if err := loadAndPack2D(prefix+"mlp.gate_proj.weight", cfg.IntermediateSize, cfg.HiddenSize); err != nil {
			return PretrainedLMImportReport{}, err
		}
		if err := loadAndPack2D(prefix+"mlp.up_proj.weight", cfg.IntermediateSize, cfg.HiddenSize); err != nil {
			return PretrainedLMImportReport{}, err
		}
		if err := loadAndPack2D(prefix+"mlp.down_proj.weight", cfg.HiddenSize, cfg.IntermediateSize); err != nil {
			return PretrainedLMImportReport{}, err
		}
	}

	if err := loadAndPack1D("model.norm.weight", cfg.HiddenSize); err != nil {
		return PretrainedLMImportReport{}, err
	}
	if _, ok := resolveLMTensorName(collection, "lm_head.weight"); ok {
		if err := loadAndPack2D("lm_head.weight", cfg.VocabSize, cfg.HiddenSize); err != nil {
			return PretrainedLMImportReport{}, err
		}
	} else if !cfg.TieWordEmbeddings {
		if isEmbedderOnlyLMImport(opts, arch) {
			cfg.EmbeddingOnly = true
		} else {
			return PretrainedLMImportReport{}, fmt.Errorf("missing lm_head.weight when tie_word_embeddings is false")
		}
	}

	modelName := strings.TrimSpace(opts.ModelName)
	if modelName == "" {
		modelName = filepath.Base(filepath.Clean(opts.SourceDir))
	}
	var precision *LMPrecisionReport
	if len(prompts) > 0 {
		builder, precision, err = calibrateLM(builder, cfg, prompts, opts.Q8BudgetBytes, loadTensorF32)
		if err != nil {
			return PretrainedLMImportReport{}, fmt.Errorf("calibrate LM: %w", err)
		}
		if len(precision.Q8Projections) > 0 {
			format = "mixed"
		}
	}
	report, err := sealAndWritePretrainedLMPackage(
		opts.SourceDir,
		opts.OutPath,
		modelName,
		arch,
		cfg,
		format,
		groupSize,
		configJSON,
		tokenizerJSON,
		tokenizerConfigJSON,
		generationConfigJSON,
		builder,
	)
	report.Precision = precision
	return report, err
}

// ExportDecoderModelToMLL packages an in-memory or trained causal decoder weight map
// (accepting either HF tensor names or FastTransformerEngine.ExportWeightsF32() names)
// into a sealed XPLM .mll file.
func ExportDecoderModelToMLL(opts ExportDecoderMLLOptions) (PretrainedLMImportReport, error) {
	if opts.OutPath == "" {
		return PretrainedLMImportReport{}, fmt.Errorf("output .mll path is required")
	}
	if len(opts.Weights) == 0 {
		return PretrainedLMImportReport{}, fmt.Errorf("weights map is empty")
	}
	if len(bytes.TrimSpace(opts.TokenizerJSON)) == 0 {
		return PretrainedLMImportReport{}, fmt.Errorf("tokenizer.json bytes are required")
	}
	if _, err := LoadHFBPETokenizerFromBytes(opts.TokenizerJSON); err != nil {
		return PretrainedLMImportReport{}, fmt.Errorf("validate tokenizer.json: %w", err)
	}
	format := opts.WeightFormat
	if format == "" {
		format = WeightFormatF32
	}
	if _, err := ParseWeightQuantFormat(string(format)); err != nil {
		return PretrainedLMImportReport{}, err
	}
	groupSize := opts.GroupSize
	if groupSize <= 0 {
		groupSize = defaultLinearWeightGroupSize
	}

	cfg := opts.Config
	if err := cfg.NormalizeAndValidate(); err != nil {
		return PretrainedLMImportReport{}, err
	}

	arch := strings.TrimSpace(opts.Architecture)
	if arch == "" {
		switch strings.ToLower(strings.TrimSpace(cfg.ModelType)) {
		case "qwen3":
			arch = "Qwen3ForCausalLM"
		case "qwen2":
			arch = "Qwen2ForCausalLM"
		case "llama":
			arch = "LlamaForCausalLM"
		default:
			arch = "EosDecoderForCausalLM"
		}
	}

	lookupWeight := func(names ...string) ([]float32, bool) {
		for _, n := range names {
			if v, ok := opts.Weights[n]; ok {
				return v, true
			}
		}
		return nil, false
	}
	requireWeightLen := func(label string, wantLen int, names ...string) ([]float32, error) {
		vals, ok := lookupWeight(names...)
		if !ok {
			return nil, fmt.Errorf("missing weight %q (candidates: %v)", label, names)
		}
		if len(vals) != wantLen {
			return nil, fmt.Errorf("weight %q len = %d, want %d", label, len(vals), wantLen)
		}
		return vals, nil
	}

	builder := newPretrainedLMPayloadBuilder(format, groupSize)

	embedVals, err := requireWeightLen("model.embed_tokens.weight", cfg.VocabSize*cfg.HiddenSize,
		"model.embed_tokens.weight", "tok_embed")
	if err != nil {
		return PretrainedLMImportReport{}, err
	}
	if err := builder.pack2D("model.embed_tokens.weight", cfg.VocabSize, cfg.HiddenSize, embedVals); err != nil {
		return PretrainedLMImportReport{}, err
	}

	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim

	for l := 0; l < cfg.NumHiddenLayers; l++ {
		hfPrefix := fmt.Sprintf("model.layers.%d.", l)
		engPrefix := fmt.Sprintf("layer.%d.", l)

		norm1, err := requireWeightLen(hfPrefix+"input_layernorm.weight", cfg.HiddenSize,
			hfPrefix+"input_layernorm.weight", engPrefix+"norm1_w")
		if err != nil {
			return PretrainedLMImportReport{}, err
		}
		if err := builder.pack1D(hfPrefix+"input_layernorm.weight", cfg.HiddenSize, norm1); err != nil {
			return PretrainedLMImportReport{}, err
		}

		wq, err := requireWeightLen(hfPrefix+"self_attn.q_proj.weight", qDim*cfg.HiddenSize,
			hfPrefix+"self_attn.q_proj.weight", engPrefix+"wq")
		if err != nil {
			return PretrainedLMImportReport{}, err
		}
		if err := builder.pack2D(hfPrefix+"self_attn.q_proj.weight", qDim, cfg.HiddenSize, wq); err != nil {
			return PretrainedLMImportReport{}, err
		}

		wk, err := requireWeightLen(hfPrefix+"self_attn.k_proj.weight", kvDim*cfg.HiddenSize,
			hfPrefix+"self_attn.k_proj.weight", engPrefix+"wk")
		if err != nil {
			return PretrainedLMImportReport{}, err
		}
		if err := builder.pack2D(hfPrefix+"self_attn.k_proj.weight", kvDim, cfg.HiddenSize, wk); err != nil {
			return PretrainedLMImportReport{}, err
		}

		wv, err := requireWeightLen(hfPrefix+"self_attn.v_proj.weight", kvDim*cfg.HiddenSize,
			hfPrefix+"self_attn.v_proj.weight", engPrefix+"wv")
		if err != nil {
			return PretrainedLMImportReport{}, err
		}
		if err := builder.pack2D(hfPrefix+"self_attn.v_proj.weight", kvDim, cfg.HiddenSize, wv); err != nil {
			return PretrainedLMImportReport{}, err
		}

		wo, err := requireWeightLen(hfPrefix+"self_attn.o_proj.weight", cfg.HiddenSize*qDim,
			hfPrefix+"self_attn.o_proj.weight", engPrefix+"wo")
		if err != nil {
			return PretrainedLMImportReport{}, err
		}
		if err := builder.pack2D(hfPrefix+"self_attn.o_proj.weight", cfg.HiddenSize, qDim, wo); err != nil {
			return PretrainedLMImportReport{}, err
		}

		if qBias, ok := lookupWeight(hfPrefix+"self_attn.q_proj.bias", engPrefix+"bq"); ok {
			if len(qBias) != qDim {
				return PretrainedLMImportReport{}, fmt.Errorf("weight %sq_proj.bias len = %d, want %d", hfPrefix, len(qBias), qDim)
			}
			if err := builder.pack1D(hfPrefix+"self_attn.q_proj.bias", qDim, qBias); err != nil {
				return PretrainedLMImportReport{}, err
			}
		} else if cfg.UseQKVBiases {
			return PretrainedLMImportReport{}, fmt.Errorf("missing expected q_proj.bias for layer %d", l)
		}
		if kBias, ok := lookupWeight(hfPrefix+"self_attn.k_proj.bias", engPrefix+"bk"); ok {
			if len(kBias) != kvDim {
				return PretrainedLMImportReport{}, fmt.Errorf("weight %sk_proj.bias len = %d, want %d", hfPrefix, len(kBias), kvDim)
			}
			if err := builder.pack1D(hfPrefix+"self_attn.k_proj.bias", kvDim, kBias); err != nil {
				return PretrainedLMImportReport{}, err
			}
		} else if cfg.UseQKVBiases {
			return PretrainedLMImportReport{}, fmt.Errorf("missing expected k_proj.bias for layer %d", l)
		}
		if vBias, ok := lookupWeight(hfPrefix+"self_attn.v_proj.bias", engPrefix+"bv"); ok {
			if len(vBias) != kvDim {
				return PretrainedLMImportReport{}, fmt.Errorf("weight %sv_proj.bias len = %d, want %d", hfPrefix, len(vBias), kvDim)
			}
			if err := builder.pack1D(hfPrefix+"self_attn.v_proj.bias", kvDim, vBias); err != nil {
				return PretrainedLMImportReport{}, err
			}
		} else if cfg.UseQKVBiases {
			return PretrainedLMImportReport{}, fmt.Errorf("missing expected v_proj.bias for layer %d", l)
		}
		if oBias, ok := lookupWeight(hfPrefix+"self_attn.o_proj.bias", engPrefix+"bo"); ok {
			if len(oBias) != cfg.HiddenSize {
				return PretrainedLMImportReport{}, fmt.Errorf("weight %so_proj.bias len = %d, want %d", hfPrefix, len(oBias), cfg.HiddenSize)
			}
			if err := builder.pack1D(hfPrefix+"self_attn.o_proj.bias", cfg.HiddenSize, oBias); err != nil {
				return PretrainedLMImportReport{}, err
			}
		}

		if cfg.UseQKNorm {
			qn, err := requireWeightLen(hfPrefix+"self_attn.q_norm.weight", cfg.HeadDim,
				hfPrefix+"self_attn.q_norm.weight", engPrefix+"q_norm")
			if err != nil {
				return PretrainedLMImportReport{}, err
			}
			if err := builder.pack1D(hfPrefix+"self_attn.q_norm.weight", cfg.HeadDim, qn); err != nil {
				return PretrainedLMImportReport{}, err
			}
			kn, err := requireWeightLen(hfPrefix+"self_attn.k_norm.weight", cfg.HeadDim,
				hfPrefix+"self_attn.k_norm.weight", engPrefix+"k_norm")
			if err != nil {
				return PretrainedLMImportReport{}, err
			}
			if err := builder.pack1D(hfPrefix+"self_attn.k_norm.weight", cfg.HeadDim, kn); err != nil {
				return PretrainedLMImportReport{}, err
			}
		}

		norm2, err := requireWeightLen(hfPrefix+"post_attention_layernorm.weight", cfg.HiddenSize,
			hfPrefix+"post_attention_layernorm.weight", engPrefix+"norm2_w")
		if err != nil {
			return PretrainedLMImportReport{}, err
		}
		if err := builder.pack1D(hfPrefix+"post_attention_layernorm.weight", cfg.HiddenSize, norm2); err != nil {
			return PretrainedLMImportReport{}, err
		}

		gateSize := cfg.IntermediateSize * cfg.HiddenSize
		gateVals, hasGate := lookupWeight(hfPrefix+"mlp.gate_proj.weight", engPrefix+"wgate")
		upVals, hasUp := lookupWeight(hfPrefix+"mlp.up_proj.weight", engPrefix+"wup")
		if hasGate && hasUp {
			if len(gateVals) != gateSize {
				return PretrainedLMImportReport{}, fmt.Errorf("weight %smlp.gate_proj.weight len = %d, want %d", hfPrefix, len(gateVals), gateSize)
			}
			if len(upVals) != gateSize {
				return PretrainedLMImportReport{}, fmt.Errorf("weight %smlp.up_proj.weight len = %d, want %d", hfPrefix, len(upVals), gateSize)
			}
		} else {
			fused, ok := lookupWeight(engPrefix+"wgate_up", hfPrefix+"mlp.gate_up_proj.weight")
			if !ok {
				return PretrainedLMImportReport{}, fmt.Errorf("missing MLP gate/up weights for layer %d (expected gate_proj+up_proj or %swgate_up)", l, engPrefix)
			}
			if len(fused) != 2*gateSize {
				return PretrainedLMImportReport{}, fmt.Errorf("weight %swgate_up len = %d, want %d", engPrefix, len(fused), 2*gateSize)
			}
			gateVals = fused[:gateSize]
			upVals = fused[gateSize : 2*gateSize]
		}
		if err := builder.pack2D(hfPrefix+"mlp.gate_proj.weight", cfg.IntermediateSize, cfg.HiddenSize, gateVals); err != nil {
			return PretrainedLMImportReport{}, err
		}
		if err := builder.pack2D(hfPrefix+"mlp.up_proj.weight", cfg.IntermediateSize, cfg.HiddenSize, upVals); err != nil {
			return PretrainedLMImportReport{}, err
		}

		wdown, err := requireWeightLen(hfPrefix+"mlp.down_proj.weight", cfg.HiddenSize*cfg.IntermediateSize,
			hfPrefix+"mlp.down_proj.weight", engPrefix+"wdown")
		if err != nil {
			return PretrainedLMImportReport{}, err
		}
		if err := builder.pack2D(hfPrefix+"mlp.down_proj.weight", cfg.HiddenSize, cfg.IntermediateSize, wdown); err != nil {
			return PretrainedLMImportReport{}, err
		}
	}

	finalNorm, err := requireWeightLen("model.norm.weight", cfg.HiddenSize, "model.norm.weight", "final_norm_w")
	if err != nil {
		return PretrainedLMImportReport{}, err
	}
	if err := builder.pack1D("model.norm.weight", cfg.HiddenSize, finalNorm); err != nil {
		return PretrainedLMImportReport{}, err
	}

	lmHeadVals, hasLMHead := lookupWeight("lm_head.weight", "lm_head")
	if hasLMHead {
		if len(lmHeadVals) != cfg.VocabSize*cfg.HiddenSize {
			return PretrainedLMImportReport{}, fmt.Errorf("weight lm_head.weight len = %d, want %d", len(lmHeadVals), cfg.VocabSize*cfg.HiddenSize)
		}
		if !cfg.TieWordEmbeddings || !equalFloat32Slices(lmHeadVals, embedVals) {
			if err := builder.pack2D("lm_head.weight", cfg.VocabSize, cfg.HiddenSize, lmHeadVals); err != nil {
				return PretrainedLMImportReport{}, err
			}
		}
	} else if !cfg.TieWordEmbeddings && !cfg.EmbeddingOnly {
		return PretrainedLMImportReport{}, fmt.Errorf("missing lm_head.weight when tie_word_embeddings is false")
	}

	configJSON, err := buildHFLMConfigJSONBytes(cfg, arch)
	if err != nil {
		return PretrainedLMImportReport{}, err
	}

	modelName := strings.TrimSpace(opts.ModelName)
	if modelName == "" {
		modelName = strings.TrimSuffix(filepath.Base(opts.OutPath), filepath.Ext(opts.OutPath))
	}
	return sealAndWritePretrainedLMPackage(
		"",
		opts.OutPath,
		modelName,
		arch,
		cfg,
		format,
		groupSize,
		configJSON,
		opts.TokenizerJSON,
		nil,
		nil,
		builder,
	)
}

type pretrainedLMPayloadBuilder struct {
	format     WeightQuantFormat
	groupSize  int
	payloadBuf bytes.Buffer
	descs      []pretrainedLMTensorDesc
}

func newPretrainedLMPayloadBuilder(format WeightQuantFormat, groupSize int) *pretrainedLMPayloadBuilder {
	return &pretrainedLMPayloadBuilder{
		format:    format,
		groupSize: groupSize,
	}
}

func (b *pretrainedLMPayloadBuilder) pack1D(name string, length int, values []float32) error {
	if len(values) != length {
		return fmt.Errorf("tensor %q len = %d, want %d", name, len(values), length)
	}
	raw := encodeFloat32Bytes(values)
	offset := uint64(b.payloadBuf.Len())
	b.payloadBuf.Write(raw)
	b.descs = append(b.descs, pretrainedLMTensorDesc{
		Name:       name,
		Format:     WeightFormatF32,
		Shape:      []int{length},
		DataOffset: offset,
		DataLen:    uint64(len(raw)),
		SHA256:     sha256BytesHex(raw),
	})
	return nil
}

func (b *pretrainedLMPayloadBuilder) pack2D(name string, rows, cols int, values []float32) error {
	lw, err := QuantizeLinearWeight(rows, cols, values, b.format, b.groupSize)
	if err != nil {
		return fmt.Errorf("pack %q: %w", name, err)
	}
	var rawData []byte
	switch lw.Format {
	case WeightFormatF32:
		rawData = encodeFloat32Bytes(lw.F32)
	case WeightFormatQ8:
		rawData = make([]byte, len(lw.Q8))
		for i, v := range lw.Q8 {
			rawData[i] = byte(v)
		}
	case WeightFormatQ4:
		rawData = lw.Q4
	}
	dataOffset := uint64(b.payloadBuf.Len())
	b.payloadBuf.Write(rawData)

	var scalesOffset, scalesLen uint64
	var rawScales []byte
	if len(lw.Scales) > 0 {
		rawScales = encodeFloat32Bytes(lw.Scales)
		scalesOffset = uint64(b.payloadBuf.Len())
		scalesLen = uint64(len(rawScales))
		b.payloadBuf.Write(rawScales)
	}

	h := sha256.New()
	h.Write(rawData)
	h.Write(rawScales)
	b.descs = append(b.descs, pretrainedLMTensorDesc{
		Name:         name,
		Format:       lw.Format,
		Shape:        []int{lw.Rows, lw.Cols},
		GroupSize:    lw.GroupSize,
		DataOffset:   dataOffset,
		DataLen:      uint64(len(rawData)),
		ScalesOffset: scalesOffset,
		ScalesLen:    scalesLen,
		SHA256:       hex.EncodeToString(h.Sum(nil)),
	})
	return nil
}

func sealAndWritePretrainedLMPackage(
	sourceDir, outPath, modelName, arch string,
	cfg DecoderConfig,
	format WeightQuantFormat,
	groupSize int,
	configJSON, tokenizerJSON, tokenizerConfigJSON, generationConfigJSON []byte,
	builder *pretrainedLMPayloadBuilder,
) (PretrainedLMImportReport, error) {
	sort.Slice(builder.descs, func(i, j int) bool { return builder.descs[i].Name < builder.descs[j].Name })
	payloadBytes := builder.payloadBuf.Bytes()
	weightsSHA := sha256BytesHex(payloadBytes)

	manifest := pretrainedLMManifest{
		Version:              PretrainedLMPackageVersion,
		ModelName:            modelName,
		Architecture:         arch,
		Config:               cfg,
		WeightFormat:         format,
		GroupSize:            groupSize,
		ConfigJSON:           configJSON,
		TokenizerJSON:        tokenizerJSON,
		TokenizerConfigJSON:  tokenizerConfigJSON,
		GenerationConfigJSON: generationConfigJSON,
		Tensors:              builder.descs,
		WeightsSHA256:        weightsSHA,
	}
	manifest.IdentitySHA256 = computePretrainedLMIdentityHash(manifest)

	xplmBody, err := encodeXPLMSection(manifest, payloadBytes)
	if err != nil {
		return PretrainedLMImportReport{}, err
	}
	payloadBytes = nil
	builder.payloadBuf = bytes.Buffer{}

	pkgBytes, err := writePretrainedLMPackageMLLToFile(outPath, manifest, xplmBody)
	if err != nil {
		return PretrainedLMImportReport{}, err
	}

	return PretrainedLMImportReport{
		Status:         "ok",
		SourceDir:      sourceDir,
		OutputPath:     outPath,
		ModelName:      modelName,
		Architecture:   arch,
		ModelType:      cfg.ModelType,
		WeightFormat:   format,
		GroupSize:      groupSize,
		TensorCount:    len(builder.descs),
		PackageBytes:   pkgBytes,
		IdentitySHA256: manifest.IdentitySHA256,
		WeightsSHA256:  weightsSHA,
		Config:         cfg,
	}, nil
}

func resolveLMTensorName(collection SafeTensorsCollection, canonical string) (string, bool) {
	if _, ok := collection.Tensors[canonical]; ok {
		return canonical, true
	}
	if rest, ok := strings.CutPrefix(canonical, "model."); ok {
		if _, ok := collection.Tensors[rest]; ok {
			return rest, true
		}
	}
	return "", false
}

func isEmbedderOnlyLMImport(opts PretrainedLMImportOptions, arch string) bool {
	if opts.AllowMissingLMHead {
		return true
	}
	if info, err := os.Stat(filepath.Join(opts.SourceDir, "1_Pooling", "config.json")); err == nil && !info.IsDir() {
		return true
	}
	for _, s := range []string{opts.ModelName, filepath.Base(filepath.Clean(opts.SourceDir)), arch} {
		if strings.Contains(strings.ToLower(s), "embed") {
			return true
		}
	}
	return false
}

func buildHFLMConfigJSONBytes(cfg DecoderConfig, arch string) ([]byte, error) {
	modelType := cfg.ModelType
	if modelType == "" {
		modelType = "eos_tlm"
	}
	payload := map[string]any{
		"architectures":           []string{arch},
		"model_type":              modelType,
		"vocab_size":              cfg.VocabSize,
		"hidden_size":             cfg.HiddenSize,
		"intermediate_size":       cfg.IntermediateSize,
		"num_hidden_layers":       cfg.NumHiddenLayers,
		"num_attention_heads":     cfg.NumAttentionHeads,
		"num_key_value_heads":     cfg.NumKeyValueHeads,
		"head_dim":                cfg.HeadDim,
		"max_position_embeddings": cfg.MaxPositionEmbeddings,
		"rms_norm_eps":            cfg.RMSNormEps,
		"rope_theta":              cfg.RopeTheta,
		"tie_word_embeddings":     cfg.TieWordEmbeddings,
		"attention_bias":          cfg.UseQKVBiases,
	}
	if cfg.BOSTokenID != nil {
		payload["bos_token_id"] = *cfg.BOSTokenID
	}
	if len(cfg.EOSTokenIDs) > 0 {
		payload["eos_token_id"] = cfg.EOSTokenIDs
	} else if cfg.EOSTokenID != nil {
		payload["eos_token_id"] = *cfg.EOSTokenID
	}
	if cfg.LoopStart != 0 {
		payload["loop_start"] = cfg.LoopStart
	}
	if cfg.LoopEnd != 0 {
		payload["loop_end"] = cfg.LoopEnd
	}
	if cfg.LoopPasses != 0 {
		payload["loop_passes"] = cfg.LoopPasses
	}
	if cfg.SlidingWindowSize != 0 {
		payload["sliding_window_size"] = cfg.SlidingWindowSize
	}
	if cfg.GlobalLayerStride != 0 {
		payload["global_layer_stride"] = cfg.GlobalLayerStride
	}
	if cfg.FinalLogitSoftcap != 0 {
		payload["final_logit_softcap"] = cfg.FinalLogitSoftcap
	}
	if cfg.UseQKNorm {
		payload["use_qk_norm"] = true
	}
	return json.MarshalIndent(payload, "", "  ")
}

func equalFloat32Slices(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return false
		}
	}
	return true
}

// LoadPretrainedLMPackage loads a sealed .mll causal LM package completely source-free.
func LoadPretrainedLMPackage(path string) (*PretrainedLMPackage, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if !eosartifact.IsMLLBytes(data) {
		return nil, fmt.Errorf("pretrained LM package %q is not an MLL file", path)
	}
	pkgSHA := sha256BytesHex(data)
	reader, err := mll.ReadBytes(data, mll.WithDigestVerification())
	if err != nil {
		return nil, fmt.Errorf("read sealed MLL package %q: %w", path, err)
	}
	return loadPretrainedLMPackageFromReader(path, pkgSHA, reader)
}

func loadPretrainedLMPackageFromReader(path, pkgSHA string, reader *mll.Reader) (*PretrainedLMPackage, error) {
	if reader == nil {
		return nil, fmt.Errorf("nil MLL reader for %q", path)
	}
	if reader.Profile() != mll.ProfileSealed {
		return nil, fmt.Errorf("pretrained LM package profile = %d, want %d", reader.Profile(), mll.ProfileSealed)
	}
	body, ok := reader.Section(tagXPLM)
	if !ok {
		return nil, fmt.Errorf("pretrained LM package %q missing XPLM section", path)
	}

	manifest, payload, err := decodeXPLMSection(body)
	if err != nil {
		return nil, err
	}
	if manifest.Version != PretrainedLMPackageVersion {
		return nil, fmt.Errorf("unsupported XPLM package version %q", manifest.Version)
	}
	if err := manifest.Config.NormalizeAndValidate(); err != nil {
		return nil, fmt.Errorf("invalid embedded LM config: %w", err)
	}
	if sha256BytesHex(payload) != manifest.WeightsSHA256 {
		return nil, fmt.Errorf("pretrained LM weights sha256 mismatch")
	}
	if computePretrainedLMIdentityHash(manifest) != manifest.IdentitySHA256 {
		return nil, fmt.Errorf("pretrained LM identity sha256 mismatch")
	}

	tokenizer, err := LoadHFBPETokenizerFromBytes(manifest.TokenizerJSON)
	if err != nil {
		return nil, fmt.Errorf("decode embedded tokenizer.json: %w", err)
	}

	model, err := reconstructDecoderModel(manifest, payload)
	if err != nil {
		return nil, fmt.Errorf("reconstruct decoder model: %w", err)
	}
	model.Tokenizer = tokenizer

	return &PretrainedLMPackage{
		Version:        manifest.Version,
		ModelName:      manifest.ModelName,
		Architecture:   manifest.Architecture,
		Config:         manifest.Config,
		WeightFormat:   manifest.WeightFormat,
		GroupSize:      manifest.GroupSize,
		IdentitySHA256: manifest.IdentitySHA256,
		WeightsSHA256:  manifest.WeightsSHA256,
		PackageSHA256:  pkgSHA,
		ConfigJSON:     manifest.ConfigJSON,
		TokenizerJSON:  manifest.TokenizerJSON,
		Model:          model,
		Tokenizer:      tokenizer,
	}, nil
}

func readLMSafeTensorsCollectionFromDir(dir string) (SafeTensorsCollection, error) {
	col, err := ReadSafeTensorsCollectionFromDir(dir)
	if err == nil {
		return col, nil
	}
	matches, globErr := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	if globErr != nil || len(matches) == 0 {
		return SafeTensorsCollection{}, err
	}
	sort.Strings(matches)
	if len(matches) == 1 {
		meta, metaErr := ReadSafeTensorsMetadata(matches[0])
		if metaErr != nil {
			return SafeTensorsCollection{}, metaErr
		}
		base := filepath.Base(matches[0])
		return SafeTensorsCollection{
			Path:     matches[0],
			Metadata: cloneSafeTensorsStringMap(meta.Metadata),
			Files:    []string{base},
			Tensors:  cloneSafeTensorInfoMap(meta.Tensors),
			Shards:   map[string]SafeTensorsMetadata{base: meta},
		}, nil
	}
	// Multi-file without index: merge tensor tables cleanly.
	merged := SafeTensorsCollection{
		Path:     matches[0],
		Metadata: map[string]json.RawMessage{},
		Files:    make([]string, 0, len(matches)),
		Tensors:  map[string]SafeTensorInfo{},
		Shards:   map[string]SafeTensorsMetadata{},
	}
	for _, p := range matches {
		meta, metaErr := ReadSafeTensorsMetadata(p)
		if metaErr != nil {
			return SafeTensorsCollection{}, metaErr
		}
		base := filepath.Base(p)
		merged.Files = append(merged.Files, base)
		merged.Shards[base] = meta
		for name, info := range meta.Tensors {
			if _, exists := merged.Tensors[name]; exists {
				return SafeTensorsCollection{}, fmt.Errorf("duplicate tensor %q across safetensors files", name)
			}
			info.SourceFile = base
			merged.Tensors[name] = info
		}
	}
	return merged, nil
}

func parseHFLMConfig(configJSON []byte, collection SafeTensorsCollection) (DecoderConfig, string, error) {
	var raw hfLMConfigJSON
	if err := json.Unmarshal(configJSON, &raw); err != nil {
		return DecoderConfig{}, "", fmt.Errorf("parse config.json: %w", err)
	}
	arch := ""
	if len(raw.Architectures) > 0 {
		arch = raw.Architectures[0]
	}

	bosID, err := parseOptionalInt32Field(raw.BOSTokenID)
	if err != nil {
		return DecoderConfig{}, "", fmt.Errorf("parse bos_token_id: %w", err)
	}
	eosIDs, err := parseOptionalInt32List(raw.EOSTokenID)
	if err != nil {
		return DecoderConfig{}, "", fmt.Errorf("parse eos_token_id: %w", err)
	}
	var primaryEOS *int32
	if len(eosIDs) > 0 {
		v := eosIDs[0]
		primaryEOS = &v
	}

	_, hasQBias := resolveLMTensorName(collection, "model.layers.0.self_attn.q_proj.bias")
	_, hasQNorm := resolveLMTensorName(collection, "model.layers.0.self_attn.q_norm.weight")
	_, hasKNorm := resolveLMTensorName(collection, "model.layers.0.self_attn.k_norm.weight")

	cfg := DecoderConfig{
		ModelType:             raw.ModelType,
		VocabSize:             raw.VocabSize,
		HiddenSize:            raw.HiddenSize,
		IntermediateSize:      raw.IntermediateSize,
		NumHiddenLayers:       raw.NumHiddenLayers,
		NumAttentionHeads:     raw.NumAttentionHeads,
		NumKeyValueHeads:      raw.NumKeyValueHeads,
		HeadDim:               raw.HeadDim,
		MaxPositionEmbeddings: raw.MaxPositionEmbeddings,
		RMSNormEps:            raw.RMSNormEps,
		RopeTheta:             raw.RopeTheta,
		TieWordEmbeddings:     raw.TieWordEmbeddings,
		UseQKVBiases:          hasQBias || raw.AttentionBias,
		UseQKNorm:             hasQNorm && hasKNorm,
		LoopStart:             raw.LoopStart,
		LoopEnd:               raw.LoopEnd,
		LoopPasses:            raw.LoopPasses,
		SlidingWindowSize:     raw.SlidingWindowSize,
		GlobalLayerStride:     raw.GlobalLayerStride,
		FinalLogitSoftcap:     raw.FinalLogitSoftcap,
		BOSTokenID:            bosID,
		EOSTokenID:            primaryEOS,
		EOSTokenIDs:           eosIDs,
	}
	if err := cfg.NormalizeAndValidate(); err != nil {
		return DecoderConfig{}, "", err
	}
	return cfg, arch, nil
}

func parseOptionalInt32Field(raw json.RawMessage) (*int32, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || string(trimmed) == "null" {
		return nil, nil
	}
	var v int32
	if err := json.Unmarshal(trimmed, &v); err != nil {
		return nil, err
	}
	return &v, nil
}

func parseOptionalInt32List(raw json.RawMessage) ([]int32, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || string(trimmed) == "null" {
		return nil, nil
	}
	if trimmed[0] == '[' {
		var list []int32
		if err := json.Unmarshal(trimmed, &list); err != nil {
			return nil, err
		}
		return list, nil
	}
	var single int32
	if err := json.Unmarshal(trimmed, &single); err != nil {
		return nil, err
	}
	return []int32{single}, nil
}

func computePretrainedLMIdentityHash(m pretrainedLMManifest) string {
	type identity struct {
		Version        string                   `json:"version"`
		ModelName      string                   `json:"model_name,omitempty"`
		Architecture   string                   `json:"architecture,omitempty"`
		Config         DecoderConfig            `json:"config"`
		WeightFormat   WeightQuantFormat        `json:"weight_format"`
		GroupSize      int                      `json:"group_size"`
		ConfigSHA256   string                   `json:"config_sha256"`
		TokenSHA256    string                   `json:"tokenizer_sha256"`
		WeightsSHA256  string                   `json:"weights_sha256"`
		Tensors        []pretrainedLMTensorDesc `json:"tensors"`
	}
	b, _ := json.Marshal(identity{
		Version:       m.Version,
		ModelName:     m.ModelName,
		Architecture:  m.Architecture,
		Config:        m.Config,
		WeightFormat:  m.WeightFormat,
		GroupSize:     m.GroupSize,
		ConfigSHA256:  sha256BytesHex(m.ConfigJSON),
		TokenSHA256:   sha256BytesHex(m.TokenizerJSON),
		WeightsSHA256: m.WeightsSHA256,
		Tensors:       m.Tensors,
	})
	return sha256BytesHex(b)
}

func encodeXPLMSection(manifest pretrainedLMManifest, payload []byte) ([]byte, error) {
	manifestJSON, err := json.Marshal(manifest)
	if err != nil {
		return nil, err
	}
	buf := make([]byte, 0, len(xplmBinaryMagic)+4+4+len(manifestJSON)+len(payload))
	xplm := bytes.NewBuffer(buf)
	xplm.WriteString(xplmBinaryMagic)
	_ = binary.Write(xplm, binary.LittleEndian, xplmBinaryFormatVersion)
	_ = binary.Write(xplm, binary.LittleEndian, uint32(len(manifestJSON)))
	xplm.Write(manifestJSON)
	xplm.Write(payload)
	return xplm.Bytes(), nil
}

func buildPretrainedLMPackageSections(manifest pretrainedLMManifest, xplmBody []byte) ([]mll.SectionInput, error) {
	strg := mll.NewStringTableBuilder()
	strg.Intern("")
	var (
		dimsBuilder mll.DimsBuilder
		parmBuilder mll.ParmBuilder
		entrBuilder mll.EntrBuilder
		tnsrBuilder mll.TnsrBuilder
	)
	head := mll.HeadSection{
		Name:        strg.Intern("pretrained-lm-package"),
		Description: strg.Intern("Eos source-free causal LM package"),
		Metadata: []mll.HeadMetadataEntry{
			headStringMeta(strg, "pretrained_lm_package_version", manifest.Version),
			headStringMeta(strg, "model_name", manifest.ModelName),
			headStringMeta(strg, "architecture", manifest.Architecture),
			headStringMeta(strg, "model_type", manifest.Config.ModelType),
			headStringMeta(strg, "weight_format", string(manifest.WeightFormat)),
			headStringMeta(strg, "identity_sha256", manifest.IdentitySHA256),
			headStringMeta(strg, "weights_sha256", manifest.WeightsSHA256),
			headIntMeta(strg, "vocab_size", int64(manifest.Config.VocabSize)),
			headIntMeta(strg, "hidden_size", int64(manifest.Config.HiddenSize)),
			headIntMeta(strg, "num_hidden_layers", int64(manifest.Config.NumHiddenLayers)),
		},
	}

	sections := make([]mll.SectionInput, 0, 7)
	if headBody, digestBody, err := encodeHeadSection(head, mll.ProfileSealed); err != nil {
		return nil, err
	} else {
		sections = append(sections, mll.SectionInput{Tag: mll.TagHEAD, Body: headBody, DigestBody: digestBody, Flags: mll.SectionFlagRequired, SchemaVersion: 1})
	}
	if strgBody, err := encodeSection(strg.Write); err != nil {
		return nil, err
	} else {
		sections = append(sections, mll.SectionInput{Tag: mll.TagSTRG, Body: strgBody, Flags: mll.SectionFlagRequired, SchemaVersion: 1})
	}
	if dimsBody, err := encodeSection(dimsBuilder.Write); err != nil {
		return nil, err
	} else {
		sections = append(sections, mll.SectionInput{Tag: mll.TagDIMS, Body: dimsBody, Flags: mll.SectionFlagRequired, SchemaVersion: 1})
	}
	if parmBody, err := encodeSection(parmBuilder.Write); err != nil {
		return nil, err
	} else {
		sections = append(sections, mll.SectionInput{Tag: mll.TagPARM, Body: parmBody, Flags: mll.SectionFlagRequired, SchemaVersion: 1})
	}
	if entrBody, err := encodeSection(entrBuilder.Write); err != nil {
		return nil, err
	} else {
		sections = append(sections, mll.SectionInput{Tag: mll.TagENTR, Body: entrBody, Flags: mll.SectionFlagRequired, SchemaVersion: 1})
	}
	if tnsrBody, err := encodeSection(tnsrBuilder.Write); err != nil {
		return nil, err
	} else {
		sections = append(sections, mll.SectionInput{Tag: mll.TagTNSR, Body: tnsrBody, Flags: mll.SectionFlagRequired | mll.SectionFlagAligned, SchemaVersion: 1})
	}
	sections = append(sections, mll.SectionInput{
		Tag:           tagXPLM,
		Body:          xplmBody,
		Flags:         mll.SectionFlagSkippable | mll.SectionFlagSchemaless,
		SchemaVersion: 1,
	})
	return sections, nil
}

func writePretrainedLMPackageMLLToFile(outPath string, manifest pretrainedLMManifest, xplmBody []byte) (int64, error) {
	sections, err := buildPretrainedLMPackageSections(manifest, xplmBody)
	if err != nil {
		return 0, err
	}
	if err := os.MkdirAll(filepath.Dir(outPath), 0o755); err != nil {
		return 0, err
	}
	f, err := os.Create(outPath)
	if err != nil {
		return 0, err
	}
	w := mll.NewWriter(f, mll.ProfileSealed, mll.V1_0)
	for _, s := range sections {
		w.AddSection(s)
	}
	if err := w.Finish(); err != nil {
		_ = f.Close()
		return 0, err
	}
	info, err := f.Stat()
	if err != nil {
		_ = f.Close()
		return 0, err
	}
	if err := f.Close(); err != nil {
		return 0, err
	}
	return info.Size(), nil
}

func encodePretrainedLMPackageMLL(manifest pretrainedLMManifest, payload []byte) ([]byte, error) {
	xplmBody, err := encodeXPLMSection(manifest, payload)
	if err != nil {
		return nil, err
	}
	sections, err := buildPretrainedLMPackageSections(manifest, xplmBody)
	if err != nil {
		return nil, err
	}
	return mll.WriteToBytes(mll.ProfileSealed, mll.V1_0, sections)
}

func decodeXPLMSection(body []byte) (pretrainedLMManifest, []byte, error) {
	if len(body) < 12 {
		return pretrainedLMManifest{}, nil, fmt.Errorf("XPLM section truncated (%d bytes)", len(body))
	}
	if string(body[:4]) != xplmBinaryMagic {
		return pretrainedLMManifest{}, nil, fmt.Errorf("invalid XPLM magic %q", string(body[:4]))
	}
	ver := binary.LittleEndian.Uint32(body[4:8])
	if ver != xplmBinaryFormatVersion {
		return pretrainedLMManifest{}, nil, fmt.Errorf("unsupported XPLM binary format version %d", ver)
	}
	manifestLen := binary.LittleEndian.Uint32(body[8:12])
	if uint64(12)+uint64(manifestLen) > uint64(len(body)) {
		return pretrainedLMManifest{}, nil, fmt.Errorf("XPLM manifest length %d exceeds section size %d", manifestLen, len(body))
	}
	var manifest pretrainedLMManifest
	if err := json.Unmarshal(body[12:12+manifestLen], &manifest); err != nil {
		return pretrainedLMManifest{}, nil, fmt.Errorf("unmarshal XPLM manifest: %w", err)
	}
	payload := body[12+manifestLen:]
	return manifest, payload, nil
}

func reconstructDecoderModel(manifest pretrainedLMManifest, payload []byte) (*DecoderModel, error) {
	byName := make(map[string]pretrainedLMTensorDesc, len(manifest.Tensors))
	for _, td := range manifest.Tensors {
		byName[td.Name] = td
	}

	slicePayload := func(offset, length uint64, label string) ([]byte, error) {
		if offset > uint64(len(payload)) || length > uint64(len(payload))-offset {
			return nil, fmt.Errorf("tensor %q payload [%d:%d] out of bounds (%d)", label, offset, offset+length, len(payload))
		}
		return payload[offset : offset+length], nil
	}

	decodeF32Vec := func(name string) ([]float32, error) {
		td, ok := byName[name]
		if !ok {
			return nil, fmt.Errorf("missing tensor %q", name)
		}
		raw, err := slicePayload(td.DataOffset, td.DataLen, name)
		if err != nil {
			return nil, err
		}
		if len(raw)%4 != 0 {
			return nil, fmt.Errorf("tensor %q f32 byte len %d not aligned", name, len(raw))
		}
		out := make([]float32, len(raw)/4)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
		}
		return out, nil
	}

	decodeOptionalF32Vec := func(name string) ([]float32, error) {
		if _, ok := byName[name]; !ok {
			return nil, nil
		}
		return decodeF32Vec(name)
	}

	decodeLinear := func(name string) (*LinearWeight, error) {
		td, ok := byName[name]
		if !ok {
			return nil, fmt.Errorf("missing tensor %q", name)
		}
		if len(td.Shape) != 2 {
			return nil, fmt.Errorf("linear tensor %q rank = %d, want 2", name, len(td.Shape))
		}
		rows, cols := td.Shape[0], td.Shape[1]
		rawData, err := slicePayload(td.DataOffset, td.DataLen, name)
		if err != nil {
			return nil, err
		}
		var scales []float32
		if td.ScalesLen > 0 {
			rawScales, err := slicePayload(td.ScalesOffset, td.ScalesLen, name+".scales")
			if err != nil {
				return nil, err
			}
			if len(rawScales)%4 != 0 {
				return nil, fmt.Errorf("tensor %q scales byte len %d not aligned", name, len(rawScales))
			}
			scales = make([]float32, len(rawScales)/4)
			for i := range scales {
				scales[i] = math.Float32frombits(binary.LittleEndian.Uint32(rawScales[i*4:]))
			}
		}

		lw := &LinearWeight{
			Rows:      rows,
			Cols:      cols,
			Format:    td.Format,
			GroupSize: td.GroupSize,
			Scales:    scales,
		}
		switch td.Format {
		case WeightFormatF32:
			if len(rawData) != rows*cols*4 {
				return nil, fmt.Errorf("tensor %q f32 len = %d, want %d", name, len(rawData), rows*cols*4)
			}
			lw.F32 = make([]float32, rows*cols)
			for i := range lw.F32 {
				lw.F32[i] = math.Float32frombits(binary.LittleEndian.Uint32(rawData[i*4:]))
			}
		case WeightFormatQ8:
			if len(rawData) != rows*cols {
				return nil, fmt.Errorf("tensor %q q8 len = %d, want %d", name, len(rawData), rows*cols)
			}
			lw.Q8 = make([]int8, len(rawData))
			for i, b := range rawData {
				lw.Q8[i] = int8(b)
			}
		case WeightFormatQ4:
			wantBytes := rows * ((cols + 1) / 2)
			if len(rawData) != wantBytes {
				return nil, fmt.Errorf("tensor %q q4 len = %d, want %d", name, len(rawData), wantBytes)
			}
			// Alias immutable payload bytes directly to avoid duplicating multi-GB Q4 tensors in RAM.
			lw.Q4 = rawData
		default:
			return nil, fmt.Errorf("unsupported tensor format %q for %q", td.Format, name)
		}
		return lw, nil
	}

	cfg := manifest.Config
	embed, err := decodeLinear("model.embed_tokens.weight")
	if err != nil {
		return nil, err
	}

	layers := make([]DecoderLayerWeights, cfg.NumHiddenLayers)
	for l := 0; l < cfg.NumHiddenLayers; l++ {
		prefix := fmt.Sprintf("model.layers.%d.", l)
		var lw DecoderLayerWeights
		if lw.InputLayernorm, err = decodeF32Vec(prefix + "input_layernorm.weight"); err != nil {
			return nil, err
		}
		if lw.QProj, err = decodeLinear(prefix + "self_attn.q_proj.weight"); err != nil {
			return nil, err
		}
		if lw.KProj, err = decodeLinear(prefix + "self_attn.k_proj.weight"); err != nil {
			return nil, err
		}
		if lw.VProj, err = decodeLinear(prefix + "self_attn.v_proj.weight"); err != nil {
			return nil, err
		}
		if lw.OProj, err = decodeLinear(prefix + "self_attn.o_proj.weight"); err != nil {
			return nil, err
		}
		if lw.QBias, err = decodeOptionalF32Vec(prefix + "self_attn.q_proj.bias"); err != nil {
			return nil, err
		}
		if lw.KBias, err = decodeOptionalF32Vec(prefix + "self_attn.k_proj.bias"); err != nil {
			return nil, err
		}
		if lw.VBias, err = decodeOptionalF32Vec(prefix + "self_attn.v_proj.bias"); err != nil {
			return nil, err
		}
		if lw.OBias, err = decodeOptionalF32Vec(prefix + "self_attn.o_proj.bias"); err != nil {
			return nil, err
		}
		if lw.QNorm, err = decodeOptionalF32Vec(prefix + "self_attn.q_norm.weight"); err != nil {
			return nil, err
		}
		if lw.KNorm, err = decodeOptionalF32Vec(prefix + "self_attn.k_norm.weight"); err != nil {
			return nil, err
		}
		if lw.PostAttentionLayernorm, err = decodeF32Vec(prefix + "post_attention_layernorm.weight"); err != nil {
			return nil, err
		}
		if lw.GateProj, err = decodeLinear(prefix + "mlp.gate_proj.weight"); err != nil {
			return nil, err
		}
		if lw.UpProj, err = decodeLinear(prefix + "mlp.up_proj.weight"); err != nil {
			return nil, err
		}
		if lw.DownProj, err = decodeLinear(prefix + "mlp.down_proj.weight"); err != nil {
			return nil, err
		}
		layers[l] = lw
	}

	norm, err := decodeF32Vec("model.norm.weight")
	if err != nil {
		return nil, err
	}

	var lmHead *LinearWeight
	if _, hasLMHead := byName["lm_head.weight"]; hasLMHead {
		lmHead, err = decodeLinear("lm_head.weight")
		if err != nil {
			return nil, err
		}
	}

	return NewDecoderModel(cfg, embed, layers, norm, lmHead)
}
