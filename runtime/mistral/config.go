// Package mistral inspects native Mistral checkpoints and provides a CPU
// reference and device decoders for Small 4 and Nano text models.
package mistral

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"strings"
)

const maxMetadataBytes = 8 << 20

// Config contains the native params.json fields used by the estimator and decoder.
type Config struct {
	HiddenDim                 uint64              `json:"hidden_dim,omitempty"`
	NoPE                      string              `json:"nope,omitempty"`
	Residual                  *ResidualConfig     `json:"residual,omitempty"`
	FFNType                   string              `json:"ffn_type,omitempty"`
	SquaredReLUTanhClampScale float64             `json:"squared_relu_tanh_clamp_scale,omitempty"`
	QRank                     uint64              `json:"q_lora_rank,omitempty"`
	VocabSize                 uint64              `json:"vocab_size,omitempty"`
	NormEps                   float64             `json:"norm_eps,omitempty"`
	RopeTheta                 float64             `json:"rope_theta,omitempty"`
	YaRN                      *YaRNConfig         `json:"yarn,omitempty"`
	Llama4Scaling             *Llama4Scaling      `json:"llama_4_scaling,omitempty"`
	Dim                       uint64              `json:"dim"`
	Layers                    uint64              `json:"n_layers"`
	Heads                     uint64              `json:"n_heads"`
	KVHeads                   uint64              `json:"n_kv_heads"`
	HeadDim                   uint64              `json:"head_dim"`
	MaxContext                uint64              `json:"max_position_embeddings"`
	KVRank                    uint64              `json:"kv_lora_rank"`
	RopeDim                   uint64              `json:"qk_rope_head_dim"`
	NopeDim                   uint64              `json:"qk_nope_head_dim"`
	ValueDim                  uint64              `json:"v_head_dim"`
	Pattern                   string              `json:"hybrid_layer_pattern"`
	GDP                       *GDPConfig          `json:"gdp"`
	DSA                       *DSAConfig          `json:"dsa"`
	MoE                       *MoEConfig          `json:"moe"`
	QuantizationConfig        *QuantizationConfig `json:"quantization_config,omitempty"`
	Quantization              *Quantization       `json:"quantization,omitempty"`
	Converted                 *Converted          `json:"converted,omitempty"`
}

// QuantizationConfig describes the declared compressed-tensors format.
type QuantizationConfig struct {
	Method string `json:"quant_method"`
	Format string `json:"format"`
}

// Quantization describes native quantization metadata. Actual tensor types
// still need to be checked against the shard headers before loading.
type Quantization struct {
	WeightFormat string `json:"qformat_weight"`
	WeightScheme string `json:"qscheme_weight"`
}

type Converted struct {
	PackMxfp4RoutedExperts bool `json:"PackMxfp4RoutedExperts"`
}

type ResidualConfig struct {
	Wide struct {
		Count     uint64 `json:"num_residuals"`
		Embedding bool   `json:"wide_embedding"`
		Retention struct {
			MaxForget float64 `json:"max_forget"`
		} `json:"retention"`
	} `json:"wide_residual"`
}
type GDPConfig struct {
	ValueHeads uint64 `json:"n_v_heads"`
	Kernel     uint64 `json:"conv_kernel_size"`
	Steps      uint64 `json:"num_householder"`
	OutputGate string `json:"output_gate"`
	Decay      struct {
		Activation string   `json:"activation"`
		LowerBound *float64 `json:"lower_bound"`
	} `json:"decay"`
	QKHeadDim uint64 `json:"qk_head_dim"`
	VHeadDim  uint64 `json:"v_head_dim"`
	Heads     uint64 `json:"n_qk_heads"`
}

type DSAConfig struct {
	NormEps    float64 `json:"norm_eps"`
	RopeDim    uint64  `json:"rope_head_dim"`
	MatchNoPE  bool    `json:"match_nope"`
	Sharing    string  `json:"sharing"`
	TopK       uint64  `json:"topk"`
	HeadDim    uint64  `json:"head_dim"`
	Heads      uint64  `json:"n_heads"`
	FP8KV      bool    `json:"fp8_kv_cache"`
	FP8Indexer bool    `json:"fp8_indexer"`
}

type YaRNConfig struct {
	Factor      float64 `json:"factor"`
	Beta        float64 `json:"beta"`
	Alpha       float64 `json:"alpha"`
	ApplyScale  bool    `json:"apply_scale"`
	OriginalMax uint64  `json:"original_max_position_embeddings"`
}

type Llama4Scaling struct {
	Beta        float64 `json:"beta"`
	OriginalMax uint64  `json:"original_max_position_embeddings"`
}

type MoEConfig struct {
	Shortcut         bool    `json:"shortcut_moe_pos1,omitempty"`
	Groups           uint64  `json:"num_expert_groups,omitempty"`
	GroupsPerToken   uint64  `json:"num_expert_groups_per_tok,omitempty"`
	RoutedScale      float64 `json:"routed_scale,omitempty"`
	RenormStrategy   string  `json:"renorm_strategy,omitempty"`
	LatentNorm       bool    `json:"expert_latent_rms_norm,omitempty"`
	BiasSpace        string  `json:"router_bias_space,omitempty"`
	Experts          uint64  `json:"num_experts"`
	ExpertsPerToken  uint64  `json:"num_experts_per_tok"`
	HiddenDim        uint64  `json:"expert_hidden_dim,omitempty"`
	LatentDim        uint64  `json:"expert_latent_dim,omitempty"`
	SharedExperts    uint64  `json:"num_shared_experts"`
	ExpertsFakeQuant string  `json:"experts_fake_quant,omitempty"`
}

// ReadConfig reads and validates a native params.json file.
func ReadConfig(r io.Reader) (Config, error) {
	var c Config
	if err := readJSON(r, &c); err != nil {
		return c, err
	}
	if err := c.Validate(); err != nil {
		return c, err
	}
	return c, nil
}

func readJSON(r io.Reader, dst any) error {
	b, err := io.ReadAll(io.LimitReader(r, maxMetadataBytes+1))
	if err != nil {
		return err
	}
	if len(b) > maxMetadataBytes {
		return fmt.Errorf("metadata exceeds %d bytes", maxMetadataBytes)
	}
	if err := json.Unmarshal(bytes.TrimSpace(b), dst); err != nil {
		return fmt.Errorf("invalid metadata: %w", err)
	}
	return nil
}

// Validate accepts the MLA and hybrid GDP/sparse-MQA layouts used by the
// inspected checkpoints. Unknown layouts are rejected rather than estimated.
func (c Config) Validate() error {
	if c.Dim == 0 || c.Layers == 0 || c.Heads == 0 || c.KVHeads == 0 || c.HeadDim == 0 || c.MaxContext == 0 {
		return fmt.Errorf("missing or zero model dimensions")
	}
	if c.KVHeads > c.Heads || c.Heads%c.KVHeads != 0 {
		return fmt.Errorf("invalid KV head count")
	}
	if c.MoE == nil || c.MoE.Experts == 0 || c.MoE.ExpertsPerToken == 0 || c.MoE.ExpertsPerToken > c.MoE.Experts {
		return fmt.Errorf("invalid mixture-of-experts configuration")
	}
	if c.Pattern == "" {
		if c.GDP != nil || c.DSA != nil || c.KVRank == 0 || c.RopeDim == 0 || c.NopeDim == 0 || c.ValueDim == 0 {
			return fmt.Errorf("unsupported non-hybrid attention layout")
		}
		if c.RopeDim > math.MaxUint64-c.NopeDim || c.RopeDim+c.NopeDim != c.HeadDim {
			return fmt.Errorf("MLA query/key dimensions do not match head_dim")
		}
		return nil
	}
	if uint64(len(c.Pattern)) != c.Layers || c.GDP == nil || c.DSA == nil || c.KVHeads != 1 || c.KVRank != 0 {
		return fmt.Errorf("unsupported hybrid attention layout")
	}
	if c.GDP.Heads == 0 || c.GDP.QKHeadDim == 0 || c.GDP.VHeadDim == 0 || c.DSA.TopK == 0 || c.DSA.Heads == 0 || c.DSA.HeadDim == 0 {
		return fmt.Errorf("invalid GDP or sparse attention dimensions")
	}
	if strings.Trim(c.Pattern, "M-*E") != "" || !strings.Contains(c.Pattern, "*") || !strings.Contains(c.Pattern, "M") {
		return fmt.Errorf("unsupported hybrid layer pattern")
	}
	return nil
}

// Estimate describes only the primary attention cache in an idealized layout.
// It excludes weights, indexer cache, GDP state, MTP, padding and workspace.
type Estimate struct {
	Layout           string `json:"layout"`
	Context          uint64 `json:"context_tokens"`
	Batch            uint64 `json:"batch"`
	BytesPerElement  uint64 `json:"bytes_per_element"`
	AttentionLayers  uint64 `json:"attention_layers"`
	ElementsPerLayer uint64 `json:"elements_per_layer_per_token"`
	CacheBytes       uint64 `json:"primary_cache_bytes"`
}

// EstimateCache computes an idealized cache size at the requested precision.
// One byte does not include quantization scales. Context is per sequence.
func (c Config) EstimateCache(context, batch, bytesPerElement uint64) (Estimate, error) {
	var e Estimate
	if err := c.Validate(); err != nil {
		return e, err
	}
	if context == 0 || context > c.MaxContext || batch == 0 {
		return e, fmt.Errorf("context must be within model limit and batch must be positive")
	}
	if bytesPerElement != 1 && bytesPerElement != 2 && bytesPerElement != 4 {
		return e, fmt.Errorf("bytes per element must be 1, 2 or 4")
	}
	e = Estimate{Context: context, Batch: batch, BytesPerElement: bytesPerElement}
	if c.Pattern == "" {
		e.Layout = "MLA latent plus rotary key"
		e.AttentionLayers = c.Layers
		if c.KVRank > math.MaxUint64-c.RopeDim {
			return Estimate{}, fmt.Errorf("cache size overflow")
		}
		e.ElementsPerLayer = c.KVRank + c.RopeDim
	} else {
		e.Layout = "hybrid sparse MQA, dense retained keys and values"
		e.AttentionLayers = uint64(strings.Count(c.Pattern, "*"))
		var err error
		e.ElementsPerLayer, err = product(2, c.KVHeads, c.HeadDim)
		if err != nil {
			return Estimate{}, err
		}
	}
	var err error
	e.CacheBytes, err = product(e.AttentionLayers, e.ElementsPerLayer, context, batch, bytesPerElement)
	if err != nil {
		return Estimate{}, err
	}
	return e, nil
}

func product(values ...uint64) (uint64, error) {
	n := uint64(1)
	for _, v := range values {
		if v != 0 && n > math.MaxUint64/v {
			return 0, fmt.Errorf("cache size overflow")
		}
		n *= v
	}
	return n, nil
}

// ReadWeightBytes returns the index's declared tensor payload size. It is not
// a measurement of resident memory or a check of the shard files.
func ReadWeightBytes(r io.Reader) (uint64, error) {
	var index struct {
		Metadata struct {
			TotalSize uint64 `json:"total_size"`
		} `json:"metadata"`
		WeightMap map[string]string `json:"weight_map"`
	}
	if err := readJSON(r, &index); err != nil {
		return 0, err
	}
	if index.Metadata.TotalSize == 0 || len(index.WeightMap) == 0 {
		return 0, fmt.Errorf("index lacks total_size or weight_map")
	}
	for name, shard := range index.WeightMap {
		if name == "" || shard == "" {
			return 0, fmt.Errorf("index contains empty tensor or shard name")
		}
	}
	return index.Metadata.TotalSize, nil
}

// ReadConfigFile is a convenience for callers inspecting a local checkpoint.
func ReadConfigFile(path string) (Config, error) {
	f, err := os.Open(path)
	if err != nil {
		return Config{}, err
	}
	defer f.Close()
	return ReadConfig(f)
}
