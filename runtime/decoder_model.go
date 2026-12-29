package eosruntime

import (
	"fmt"
	"math"
	"math/rand"
	"slices"
	"strings"
	"sync"

	"m31labs.dev/eos/runtime/backend"
)

// WeightQuantFormat selects in-memory and serialized storage precision for 2D linear weights.
type WeightQuantFormat string

const (
	WeightFormatF32 WeightQuantFormat = "f32"
	WeightFormatQ8  WeightQuantFormat = "q8"
	WeightFormatQ4  WeightQuantFormat = "q4"
)

const defaultLinearWeightGroupSize = 64

// ParseWeightQuantFormat normalizes a weight quantization format string.
func ParseWeightQuantFormat(raw string) (WeightQuantFormat, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", "f32", "fp32":
		return WeightFormatF32, nil
	case "q8", "int8":
		return WeightFormatQ8, nil
	case "q4", "int4":
		return WeightFormatQ4, nil
	default:
		return "", fmt.Errorf("unsupported weight format %q (want f32, q8, or q4)", raw)
	}
}

// LinearWeight stores a [Rows, Cols] weight matrix in f32 or group-wise q8/q4 packed form
// with fast on-the-fly dequantizing GEMV.
type LinearWeight struct {
	Rows      int
	Cols      int
	Format    WeightQuantFormat
	GroupSize int

	F32    []float32
	Q8     []int8
	Q4     []byte
	Scales []float32
}

// NewLinearWeightF32 constructs a dense float32 LinearWeight [rows, cols].
func NewLinearWeightF32(rows, cols int, data []float32) (*LinearWeight, error) {
	if rows <= 0 || cols <= 0 {
		return nil, fmt.Errorf("linear weight dims [%d, %d] must be positive", rows, cols)
	}
	if len(data) != rows*cols {
		return nil, fmt.Errorf("linear weight data len = %d, want %d*%d=%d", len(data), rows, cols, rows*cols)
	}
	return &LinearWeight{
		Rows:   rows,
		Cols:   cols,
		Format: WeightFormatF32,
		F32:    append([]float32(nil), data...),
	}, nil
}

// QuantizeLinearWeight constructs a LinearWeight in f32, q8, or q4 format from float32 row-major data.
func QuantizeLinearWeight(rows, cols int, data []float32, format WeightQuantFormat, groupSize int) (*LinearWeight, error) {
	if rows <= 0 || cols <= 0 {
		return nil, fmt.Errorf("linear weight dims [%d, %d] must be positive", rows, cols)
	}
	if len(data) != rows*cols {
		return nil, fmt.Errorf("linear weight data len = %d, want %d", len(data), rows*cols)
	}
	if format == "" || format == WeightFormatF32 {
		return NewLinearWeightF32(rows, cols, data)
	}
	if groupSize <= 0 {
		groupSize = defaultLinearWeightGroupSize
	}
	groupsPerRow := (cols + groupSize - 1) / groupSize
	scales := make([]float32, rows*groupsPerRow)

	switch format {
	case WeightFormatQ8:
		q8 := make([]int8, rows*cols)
		for r := 0; r < rows; r++ {
			row := data[r*cols : (r+1)*cols]
			qRow := q8[r*cols : (r+1)*cols]
			for g := 0; g < groupsPerRow; g++ {
				start := g * groupSize
				end := min(start+groupSize, cols)
				var maxAbs float32
				for c := start; c < end; c++ {
					a := float32(math.Abs(float64(row[c])))
					if a > maxAbs {
						maxAbs = a
					}
				}
				var scale float32
				if maxAbs > 0 {
					scale = maxAbs / 127.0
					inv := 1.0 / scale
					for c := start; c < end; c++ {
						q := math.Round(float64(row[c] * inv))
						if q > 127 {
							q = 127
						} else if q < -127 {
							q = -127
						}
						qRow[c] = int8(q)
					}
				}
				scales[r*groupsPerRow+g] = scale
			}
		}
		return &LinearWeight{
			Rows:      rows,
			Cols:      cols,
			Format:    WeightFormatQ8,
			GroupSize: groupSize,
			Q8:        q8,
			Scales:    scales,
		}, nil

	case WeightFormatQ4:
		bytesPerRow := (cols + 1) / 2
		q4 := make([]byte, rows*bytesPerRow)
		for r := 0; r < rows; r++ {
			row := data[r*cols : (r+1)*cols]
			qRow := q4[r*bytesPerRow : (r+1)*bytesPerRow]
			// Initialize all zero nibbles to offset-binary 8 for odd trailing padding.
			for i := range qRow {
				qRow[i] = 0x88
			}
			for g := 0; g < groupsPerRow; g++ {
				start := g * groupSize
				end := min(start+groupSize, cols)
				var maxAbs float32
				for c := start; c < end; c++ {
					a := float32(math.Abs(float64(row[c])))
					if a > maxAbs {
						maxAbs = a
					}
				}
				var scale float32
				if maxAbs > 0 {
					scale = maxAbs / 7.0
					inv := 1.0 / scale
					for c := start; c < end; c++ {
						q := int(math.Round(float64(row[c] * inv)))
						if q > 7 {
							q = 7
						} else if q < -7 {
							q = -7
						}
						nibble := byte(q+8) & 0x0f
						if c%2 == 0 {
							qRow[c/2] = (qRow[c/2] & 0xf0) | nibble
						} else {
							qRow[c/2] = (qRow[c/2] & 0x0f) | (nibble << 4)
						}
					}
				}
				scales[r*groupsPerRow+g] = scale
			}
		}
		return &LinearWeight{
			Rows:      rows,
			Cols:      cols,
			Format:    WeightFormatQ4,
			GroupSize: groupSize,
			Q4:        q4,
			Scales:    scales,
		}, nil

	default:
		return nil, fmt.Errorf("unsupported weight format %q", format)
	}
}

// MemoryBytes returns the active payload footprint in bytes.
func (w *LinearWeight) MemoryBytes() int64 {
	if w == nil {
		return 0
	}
	return int64(len(w.F32)*4 + len(w.Q8) + len(w.Q4) + len(w.Scales)*4)
}

// LookupRow dequantizes row r into dst [Cols].
func (w *LinearWeight) LookupRow(r int, dst []float32) error {
	if w == nil {
		return fmt.Errorf("nil linear weight")
	}
	if r < 0 || r >= w.Rows {
		return fmt.Errorf("row %d out of range [0, %d)", r, w.Rows)
	}
	if len(dst) != w.Cols {
		return fmt.Errorf("dst len = %d, want %d", len(dst), w.Cols)
	}
	switch w.Format {
	case WeightFormatF32:
		copy(dst, w.F32[r*w.Cols:(r+1)*w.Cols])
	case WeightFormatQ8:
		gs := w.GroupSize
		groupsPerRow := (w.Cols + gs - 1) / gs
		qRow := w.Q8[r*w.Cols : (r+1)*w.Cols]
		for g := 0; g < groupsPerRow; g++ {
			scale := w.Scales[r*groupsPerRow+g]
			start := g * gs
			end := min(start+gs, w.Cols)
			for c := start; c < end; c++ {
				dst[c] = float32(qRow[c]) * scale
			}
		}
	case WeightFormatQ4:
		gs := w.GroupSize
		groupsPerRow := (w.Cols + gs - 1) / gs
		bytesPerRow := (w.Cols + 1) / 2
		qRow := w.Q4[r*bytesPerRow : (r+1)*bytesPerRow]
		for g := 0; g < groupsPerRow; g++ {
			scale := w.Scales[r*groupsPerRow+g]
			start := g * gs
			end := min(start+gs, w.Cols)
			for c := start; c < end; c++ {
				b := qRow[c/2]
				var nib int
				if c%2 == 0 {
					nib = int(b & 0x0f)
				} else {
					nib = int(b >> 4)
				}
				dst[c] = float32(nib-8) * scale
			}
		}
	default:
		return fmt.Errorf("unsupported linear weight format %q", w.Format)
	}
	return nil
}

// MatVec computes dst = W * x (+ bias if non-nil).
func (w *LinearWeight) MatVec(dst, x, bias []float32) {
	if w == nil || w.Rows <= 0 || w.Cols <= 0 {
		return
	}
	w.MatVecRows(dst, x, bias, 0, w.Rows)
}

// MatVecRows computes dst = W[rowStart:rowStart+rowCount] * x (+ bias slice if non-nil).
func (w *LinearWeight) MatVecRows(dst, x, bias []float32, rowStart, rowCount int) {
	if w == nil || rowCount <= 0 || w.Cols <= 0 || rowStart < 0 || rowStart+rowCount > w.Rows {
		return
	}
	gs := w.GroupSize
	if gs <= 0 {
		gs = defaultLinearWeightGroupSize
	}
	var biasSlice []float32
	if bias != nil {
		biasSlice = bias[rowStart : rowStart+rowCount]
	}
	switch w.Format {
	case WeightFormatF32:
		backend.MatVecF32(dst, w.F32[rowStart*w.Cols:(rowStart+rowCount)*w.Cols], x, biasSlice, rowCount, w.Cols)
	case WeightFormatQ8:
		groupsPerRow := (w.Cols + gs - 1) / gs
		backend.MatVecQ8(
			dst,
			w.Q8[rowStart*w.Cols:(rowStart+rowCount)*w.Cols],
			w.Scales[rowStart*groupsPerRow:(rowStart+rowCount)*groupsPerRow],
			x, biasSlice, rowCount, w.Cols, gs,
		)
	case WeightFormatQ4:
		bytesPerRow := (w.Cols + 1) / 2
		groupsPerRow := (w.Cols + gs - 1) / gs
		backend.MatVecQ4(
			dst,
			w.Q4[rowStart*bytesPerRow:(rowStart+rowCount)*bytesPerRow],
			w.Scales[rowStart*groupsPerRow:(rowStart+rowCount)*groupsPerRow],
			x, biasSlice, rowCount, w.Cols, gs,
		)
	}
}

// DecoderConfig describes Llama, Qwen2, and Qwen3 causal decoder architectures.
type DecoderConfig struct {
	ModelType             string  `json:"model_type,omitempty"`
	VocabSize             int     `json:"vocab_size"`
	HiddenSize            int     `json:"hidden_size"`
	IntermediateSize      int     `json:"intermediate_size"`
	NumHiddenLayers       int     `json:"num_hidden_layers"`
	NumAttentionHeads     int     `json:"num_attention_heads"`
	NumKeyValueHeads      int     `json:"num_key_value_heads"`
	HeadDim               int     `json:"head_dim"`
	MaxPositionEmbeddings int     `json:"max_position_embeddings"`
	RMSNormEps            float64 `json:"rms_norm_eps"`
	RopeTheta             float64 `json:"rope_theta"`
	TieWordEmbeddings     bool    `json:"tie_word_embeddings"`
	EmbeddingOnly         bool    `json:"embedding_only,omitempty"`
	UseQKVBiases          bool    `json:"use_qkv_biases"`
	UseQKNorm             bool    `json:"use_qk_norm"`
	LoopStart             int     `json:"loop_start,omitempty"`
	LoopEnd               int     `json:"loop_end,omitempty"`
	LoopPasses            int     `json:"loop_passes,omitempty"`
	SlidingWindowSize     int     `json:"sliding_window_size,omitempty"`
	GlobalLayerStride     int     `json:"global_layer_stride,omitempty"`
	FinalLogitSoftcap     float64 `json:"final_logit_softcap,omitempty"`
	BOSTokenID            *int32  `json:"bos_token_id,omitempty"`
	EOSTokenID            *int32  `json:"eos_token_id,omitempty"`
	EOSTokenIDs           []int32 `json:"eos_token_ids,omitempty"`
}

// LogicalLayers returns the effective depth after expanding any looped layer block.
func (c DecoderConfig) LogicalLayers() int {
	if c.LoopPasses <= 1 || c.LoopEnd <= c.LoopStart || c.LoopStart < 0 || c.LoopEnd > c.NumHiddenLayers {
		return c.NumHiddenLayers
	}
	return c.LoopStart + (c.LoopEnd-c.LoopStart)*c.LoopPasses + (c.NumHiddenLayers - c.LoopEnd)
}

// LogicalPhysicalLayer maps a logical depth index in [0, LogicalLayers()) to
// its backing physical layer index in [0, NumHiddenLayers).
func (c DecoderConfig) LogicalPhysicalLayer(logicalIdx int) int {
	if logicalIdx < 0 {
		return 0
	}
	if c.LoopPasses <= 1 || c.LoopEnd <= c.LoopStart || c.LoopStart < 0 || c.LoopEnd > c.NumHiddenLayers {
		return logicalIdx
	}
	if logicalIdx < c.LoopStart {
		return logicalIdx
	}
	loopLen := c.LoopEnd - c.LoopStart
	loopTotal := loopLen * c.LoopPasses
	if logicalIdx < c.LoopStart+loopTotal {
		return c.LoopStart + (logicalIdx-c.LoopStart)%loopLen
	}
	return c.LoopEnd + (logicalIdx - (c.LoopStart + loopTotal))
}

// WindowForLayer returns the attention sliding window size for logical layer
// logicalIdx (0 means full global causal attention).
func (c DecoderConfig) WindowForLayer(logicalIdx int) int {
	if c.SlidingWindowSize <= 0 {
		return 0
	}
	if c.GlobalLayerStride > 0 && (logicalIdx+1)%c.GlobalLayerStride == 0 {
		return 0
	}
	return c.SlidingWindowSize
}

// NormalizeAndValidate fills standard defaults and validates structural invariants.
func (c *DecoderConfig) NormalizeAndValidate() error {
	if c == nil {
		return fmt.Errorf("nil decoder config")
	}
	if c.VocabSize <= 0 {
		return fmt.Errorf("decoder config vocab_size must be > 0, got %d", c.VocabSize)
	}
	if c.HiddenSize <= 0 {
		return fmt.Errorf("decoder config hidden_size must be > 0, got %d", c.HiddenSize)
	}
	if c.IntermediateSize <= 0 {
		return fmt.Errorf("decoder config intermediate_size must be > 0, got %d", c.IntermediateSize)
	}
	if c.NumHiddenLayers <= 0 {
		return fmt.Errorf("decoder config num_hidden_layers must be > 0, got %d", c.NumHiddenLayers)
	}
	if c.LoopStart < 0 || c.LoopEnd < 0 || c.LoopEnd > c.NumHiddenLayers {
		return fmt.Errorf("decoder config loop range [%d, %d) out of bounds for %d layers", c.LoopStart, c.LoopEnd, c.NumHiddenLayers)
	}
	if c.LoopEnd > 0 && c.LoopEnd < c.LoopStart {
		return fmt.Errorf("decoder config loop_end (%d) must be >= loop_start (%d)", c.LoopEnd, c.LoopStart)
	}
	if c.LoopPasses < 0 {
		return fmt.Errorf("decoder config loop_passes must be >= 0, got %d", c.LoopPasses)
	}
	if c.SlidingWindowSize < 0 {
		return fmt.Errorf("decoder config sliding_window_size must be >= 0, got %d", c.SlidingWindowSize)
	}
	if c.GlobalLayerStride < 0 {
		return fmt.Errorf("decoder config global_layer_stride must be >= 0, got %d", c.GlobalLayerStride)
	}
	if c.FinalLogitSoftcap < 0 {
		return fmt.Errorf("decoder config final_logit_softcap must be >= 0, got %g", c.FinalLogitSoftcap)
	}
	if c.NumAttentionHeads <= 0 {
		return fmt.Errorf("decoder config num_attention_heads must be > 0, got %d", c.NumAttentionHeads)
	}
	if c.NumKeyValueHeads == 0 {
		c.NumKeyValueHeads = c.NumAttentionHeads
	}
	if c.NumKeyValueHeads <= 0 {
		return fmt.Errorf("decoder config num_key_value_heads must be > 0, got %d", c.NumKeyValueHeads)
	}
	if c.NumAttentionHeads%c.NumKeyValueHeads != 0 {
		return fmt.Errorf("decoder config num_attention_heads (%d) must be divisible by num_key_value_heads (%d)",
			c.NumAttentionHeads, c.NumKeyValueHeads)
	}
	if c.HeadDim == 0 {
		if c.HiddenSize%c.NumAttentionHeads != 0 {
			return fmt.Errorf("decoder config hidden_size (%d) must be divisible by num_attention_heads (%d) when head_dim is omitted",
				c.HiddenSize, c.NumAttentionHeads)
		}
		c.HeadDim = c.HiddenSize / c.NumAttentionHeads
	}
	if c.HeadDim <= 0 || c.HeadDim%2 != 0 {
		return fmt.Errorf("decoder config head_dim must be positive and even for RoPE, got %d", c.HeadDim)
	}
	if c.MaxPositionEmbeddings <= 0 {
		c.MaxPositionEmbeddings = 2048
	}
	if c.RMSNormEps <= 0 {
		c.RMSNormEps = 1e-6
	}
	if c.RopeTheta <= 0 {
		c.RopeTheta = 10000.0
	}
	return nil
}

// DecoderLayerWeights holds weights for one transformer decoder block.
type DecoderLayerWeights struct {
	InputLayernorm         []float32
	QProj                  *LinearWeight
	QBias                  []float32
	KProj                  *LinearWeight
	KBias                  []float32
	VProj                  *LinearWeight
	VBias                  []float32
	OProj                  *LinearWeight
	OBias                  []float32
	QNorm                  []float32 // Optional Qwen3 per-head RMSNorm [HeadDim]
	KNorm                  []float32 // Optional Qwen3 per-head RMSNorm [HeadDim]
	PostAttentionLayernorm []float32
	GateProj               *LinearWeight
	UpProj                 *LinearWeight
	DownProj               *LinearWeight
}

// DecoderLoRAMatrix holds a low-rank LoRA update A [Rank, InDim] and B [OutDim, Rank]
// in dense float32 or group-wise packed Q4 format.
type DecoderLoRAMatrix struct {
	Rank      int
	InDim     int
	OutDim    int
	Format    WeightQuantFormat // "" / "f32" (default) or "q4"
	GroupSize int
	A         []float32 // [Rank, InDim] row-major when Format is "" or "f32"
	B         []float32 // [OutDim, Rank] row-major when Format is "" or "f32"
	AQ4       []byte    // [Rank, (InDim+1)/2] packed nibbles when Format == "q4"
	AScales   []float32 // [Rank, (InDim+GroupSize-1)/GroupSize] scales when Format == "q4"
	BQ4       []byte    // [OutDim, (Rank+1)/2] packed nibbles when Format == "q4"
	BScales   []float32 // [OutDim, (Rank+GroupSize-1)/GroupSize] scales when Format == "q4"
}

// NewDecoderLoRAMatrixQ4 quantizes float32 A [Rank, InDim] and B [OutDim, Rank]
// matrices into a compact WeightFormatQ4 DecoderLoRAMatrix.
func NewDecoderLoRAMatrixQ4(rank, inDim, outDim int, a, b []float32, groupSize int) (*DecoderLoRAMatrix, error) {
	if rank <= 0 || inDim <= 0 || outDim <= 0 {
		return nil, fmt.Errorf("LoRA Q4 dims [rank=%d, in=%d, out=%d] must be positive", rank, inDim, outDim)
	}
	if groupSize <= 0 {
		groupSize = defaultLinearWeightGroupSize
	}
	lwA, err := QuantizeLinearWeight(rank, inDim, a, WeightFormatQ4, groupSize)
	if err != nil {
		return nil, fmt.Errorf("quantize LoRA A: %w", err)
	}
	lwB, err := QuantizeLinearWeight(outDim, rank, b, WeightFormatQ4, groupSize)
	if err != nil {
		return nil, fmt.Errorf("quantize LoRA B: %w", err)
	}
	return &DecoderLoRAMatrix{
		Rank:      rank,
		InDim:     inDim,
		OutDim:    outDim,
		Format:    WeightFormatQ4,
		GroupSize: groupSize,
		AQ4:       lwA.Q4,
		AScales:   lwA.Scales,
		BQ4:       lwB.Q4,
		BScales:   lwB.Scales,
	}, nil
}

// DecoderLoRALayer holds optional LoRA projection updates for one physical decoder layer.
type DecoderLoRALayer struct {
	QProj    *DecoderLoRAMatrix
	KProj    *DecoderLoRAMatrix
	VProj    *DecoderLoRAMatrix
	OProj    *DecoderLoRAMatrix
	GateProj *DecoderLoRAMatrix
	UpProj   *DecoderLoRAMatrix
	DownProj *DecoderLoRAMatrix
}

// DecoderLoRAAdapter defines a named LoRA adapter with effective scale across physical layers.
type DecoderLoRAAdapter struct {
	ID     string
	Scale  float32
	Layers []DecoderLoRALayer
}

// DecoderModel runs autoregressive Llama / Qwen2 / Qwen3 causal language modeling.
type DecoderModel struct {
	Config      DecoderConfig
	EmbedTokens *LinearWeight
	Layers      []DecoderLayerWeights
	Norm        []float32
	LMHead      *LinearWeight
	Tokenizer   *HFBPETokenizer // Optional attached tokenizer

	invFreq []float64

	deviceMu      sync.RWMutex
	cuda          *cudaDecoderState
	portable      *portableDecoderState
	logitRowStart int
	logitRowCount int

	loraMu      sync.RWMutex
	activeLoRAs []DecoderLoRAAdapter
}

// NewDecoderModel validates dimensions and constructs an executable DecoderModel.
func NewDecoderModel(cfg DecoderConfig, embed *LinearWeight, layers []DecoderLayerWeights, norm []float32, lmHead *LinearWeight) (*DecoderModel, error) {
	if err := cfg.NormalizeAndValidate(); err != nil {
		return nil, err
	}
	if embed == nil || embed.Rows != cfg.VocabSize || embed.Cols != cfg.HiddenSize {
		return nil, fmt.Errorf("embed_tokens shape mismatch: want [%d, %d]", cfg.VocabSize, cfg.HiddenSize)
	}
	if len(layers) != cfg.NumHiddenLayers {
		return nil, fmt.Errorf("layer count = %d, want %d", len(layers), cfg.NumHiddenLayers)
	}
	if len(norm) != cfg.HiddenSize {
		return nil, fmt.Errorf("final norm len = %d, want %d", len(norm), cfg.HiddenSize)
	}
	if lmHead == nil {
		if cfg.TieWordEmbeddings {
			lmHead = embed
		} else if !cfg.EmbeddingOnly {
			return nil, fmt.Errorf("lm_head is required when tie_word_embeddings is false")
		}
	} else if lmHead.Rows != cfg.VocabSize || lmHead.Cols != cfg.HiddenSize {
		return nil, fmt.Errorf("lm_head shape mismatch: want [%d, %d]", cfg.VocabSize, cfg.HiddenSize)
	}

	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	for i, l := range layers {
		if len(l.InputLayernorm) != cfg.HiddenSize {
			return nil, fmt.Errorf("layer %d input_layernorm len = %d, want %d", i, len(l.InputLayernorm), cfg.HiddenSize)
		}
		if err := checkLinearDims(fmt.Sprintf("layer %d q_proj", i), l.QProj, qDim, cfg.HiddenSize); err != nil {
			return nil, err
		}
		if err := checkLinearDims(fmt.Sprintf("layer %d k_proj", i), l.KProj, kvDim, cfg.HiddenSize); err != nil {
			return nil, err
		}
		if err := checkLinearDims(fmt.Sprintf("layer %d v_proj", i), l.VProj, kvDim, cfg.HiddenSize); err != nil {
			return nil, err
		}
		if err := checkLinearDims(fmt.Sprintf("layer %d o_proj", i), l.OProj, cfg.HiddenSize, qDim); err != nil {
			return nil, err
		}
		if l.QBias != nil && len(l.QBias) != qDim {
			return nil, fmt.Errorf("layer %d q_bias len = %d, want %d", i, len(l.QBias), qDim)
		}
		if l.KBias != nil && len(l.KBias) != kvDim {
			return nil, fmt.Errorf("layer %d k_bias len = %d, want %d", i, len(l.KBias), kvDim)
		}
		if l.VBias != nil && len(l.VBias) != kvDim {
			return nil, fmt.Errorf("layer %d v_bias len = %d, want %d", i, len(l.VBias), kvDim)
		}
		if l.OBias != nil && len(l.OBias) != cfg.HiddenSize {
			return nil, fmt.Errorf("layer %d o_bias len = %d, want %d", i, len(l.OBias), cfg.HiddenSize)
		}
		if cfg.UseQKNorm {
			if len(l.QNorm) != cfg.HeadDim || len(l.KNorm) != cfg.HeadDim {
				return nil, fmt.Errorf("layer %d q_norm/k_norm required with len %d when use_qk_norm is true", i, cfg.HeadDim)
			}
		}
		if len(l.PostAttentionLayernorm) != cfg.HiddenSize {
			return nil, fmt.Errorf("layer %d post_attention_layernorm len = %d, want %d", i, len(l.PostAttentionLayernorm), cfg.HiddenSize)
		}
		if err := checkLinearDims(fmt.Sprintf("layer %d gate_proj", i), l.GateProj, cfg.IntermediateSize, cfg.HiddenSize); err != nil {
			return nil, err
		}
		if err := checkLinearDims(fmt.Sprintf("layer %d up_proj", i), l.UpProj, cfg.IntermediateSize, cfg.HiddenSize); err != nil {
			return nil, err
		}
		if err := checkLinearDims(fmt.Sprintf("layer %d down_proj", i), l.DownProj, cfg.HiddenSize, cfg.IntermediateSize); err != nil {
			return nil, err
		}
	}

	half := cfg.HeadDim / 2
	invFreq := make([]float64, half)
	for i := 0; i < half; i++ {
		invFreq[i] = 1.0 / math.Pow(cfg.RopeTheta, float64(2*i)/float64(cfg.HeadDim))
	}

	return &DecoderModel{
		Config:      cfg,
		EmbedTokens: embed,
		Layers:      layers,
		Norm:        norm,
		LMHead:      lmHead,
		invFreq:     invFreq,
	}, nil
}

func checkLinearDims(name string, w *LinearWeight, rows, cols int) error {
	if w == nil {
		return fmt.Errorf("%s is nil", name)
	}
	if w.Rows != rows || w.Cols != cols {
		return fmt.Errorf("%s shape [%d, %d] != want [%d, %d]", name, w.Rows, w.Cols, rows, cols)
	}
	return nil
}

func validateDecoderLoRAMatrix(name string, mat *DecoderLoRAMatrix, wantIn, wantOut int) error {
	if mat == nil {
		return nil
	}
	if mat.Rank <= 0 {
		return fmt.Errorf("%s: LoRA rank must be > 0, got %d", name, mat.Rank)
	}
	if mat.InDim != wantIn || mat.OutDim != wantOut {
		return fmt.Errorf("%s: LoRA dims [%d -> %d], want [%d -> %d]", name, mat.InDim, mat.OutDim, wantIn, wantOut)
	}
	switch mat.Format {
	case "", WeightFormatF32:
		if len(mat.A) != mat.Rank*mat.InDim {
			return fmt.Errorf("%s: LoRA A len = %d, want %d*%d=%d", name, len(mat.A), mat.Rank, mat.InDim, mat.Rank*mat.InDim)
		}
		if len(mat.B) != mat.OutDim*mat.Rank {
			return fmt.Errorf("%s: LoRA B len = %d, want %d*%d=%d", name, len(mat.B), mat.OutDim, mat.Rank, mat.OutDim*mat.Rank)
		}
	case WeightFormatQ4:
		gs := mat.GroupSize
		if gs <= 0 {
			gs = defaultLinearWeightGroupSize
		}
		wantABytes := mat.Rank * ((mat.InDim + 1) / 2)
		wantAScales := mat.Rank * ((mat.InDim + gs - 1) / gs)
		wantBBytes := mat.OutDim * ((mat.Rank + 1) / 2)
		wantBScales := mat.OutDim * ((mat.Rank + gs - 1) / gs)
		if len(mat.AQ4) != wantABytes {
			return fmt.Errorf("%s: LoRA AQ4 len = %d, want %d", name, len(mat.AQ4), wantABytes)
		}
		if len(mat.AScales) != wantAScales {
			return fmt.Errorf("%s: LoRA AScales len = %d, want %d", name, len(mat.AScales), wantAScales)
		}
		if len(mat.BQ4) != wantBBytes {
			return fmt.Errorf("%s: LoRA BQ4 len = %d, want %d", name, len(mat.BQ4), wantBBytes)
		}
		if len(mat.BScales) != wantBScales {
			return fmt.Errorf("%s: LoRA BScales len = %d, want %d", name, len(mat.BScales), wantBScales)
		}
	default:
		return fmt.Errorf("%s: unsupported LoRA format %q (want f32 or q4)", name, mat.Format)
	}
	return nil
}

func (m *DecoderModel) validateLoRAAdapters(adapters []DecoderLoRAAdapter) error {
	hidden := m.Config.HiddenSize
	inter := m.Config.IntermediateSize
	qDim := m.Config.NumAttentionHeads * m.Config.HeadDim
	kvDim := m.Config.NumKeyValueHeads * m.Config.HeadDim
	for ai, ad := range adapters {
		if len(ad.Layers) != m.Config.NumHiddenLayers {
			return fmt.Errorf("lora adapter[%d] (%s) layer count = %d, want %d", ai, ad.ID, len(ad.Layers), m.Config.NumHiddenLayers)
		}
		for li, lay := range ad.Layers {
			prefix := fmt.Sprintf("adapter[%d].layer[%d]", ai, li)
			if err := validateDecoderLoRAMatrix(prefix+".q_proj", lay.QProj, hidden, qDim); err != nil {
				return err
			}
			if err := validateDecoderLoRAMatrix(prefix+".k_proj", lay.KProj, hidden, kvDim); err != nil {
				return err
			}
			if err := validateDecoderLoRAMatrix(prefix+".v_proj", lay.VProj, hidden, kvDim); err != nil {
				return err
			}
			if err := validateDecoderLoRAMatrix(prefix+".o_proj", lay.OProj, qDim, hidden); err != nil {
				return err
			}
			if err := validateDecoderLoRAMatrix(prefix+".gate_proj", lay.GateProj, hidden, inter); err != nil {
				return err
			}
			if err := validateDecoderLoRAMatrix(prefix+".up_proj", lay.UpProj, hidden, inter); err != nil {
				return err
			}
			if err := validateDecoderLoRAMatrix(prefix+".down_proj", lay.DownProj, inter, hidden); err != nil {
				return err
			}
		}
	}
	return nil
}

func cloneDecoderLoRAAdapters(adapters []DecoderLoRAAdapter) []DecoderLoRAAdapter {
	if len(adapters) == 0 {
		return nil
	}
	totalFloats := 0
	totalBytes := 0
	totalLayers := 0
	totalMats := 0
	countMat := func(m *DecoderLoRAMatrix) {
		if m != nil {
			totalFloats += len(m.A) + len(m.B) + len(m.AScales) + len(m.BScales)
			totalBytes += len(m.AQ4) + len(m.BQ4)
			totalMats++
		}
	}
	for i := range adapters {
		totalLayers += len(adapters[i].Layers)
		for j := range adapters[i].Layers {
			lay := &adapters[i].Layers[j]
			countMat(lay.QProj)
			countMat(lay.KProj)
			countMat(lay.VProj)
			countMat(lay.OProj)
			countMat(lay.GateProj)
			countMat(lay.UpProj)
			countMat(lay.DownProj)
		}
	}

	backing := make([]float32, totalFloats)
	var byteBacking []byte
	if totalBytes > 0 {
		byteBacking = make([]byte, totalBytes)
	}
	matSlab := make([]DecoderLoRAMatrix, totalMats)
	layerSlab := make([]DecoderLoRALayer, totalLayers)
	cursor := 0
	byteCursor := 0
	matIdx := 0
	sliceF32 := func(src []float32) []float32 {
		if len(src) == 0 {
			return nil
		}
		end := cursor + len(src)
		s := backing[cursor:end:end]
		copy(s, src)
		cursor = end
		return s
	}
	sliceBytes := func(src []byte) []byte {
		if len(src) == 0 {
			return nil
		}
		end := byteCursor + len(src)
		s := byteBacking[byteCursor:end:end]
		copy(s, src)
		byteCursor = end
		return s
	}
	cloneMat := func(src *DecoderLoRAMatrix) *DecoderLoRAMatrix {
		if src == nil {
			return nil
		}
		dst := &matSlab[matIdx]
		matIdx++
		*dst = DecoderLoRAMatrix{
			Rank:      src.Rank,
			InDim:     src.InDim,
			OutDim:    src.OutDim,
			Format:    src.Format,
			GroupSize: src.GroupSize,
			A:         sliceF32(src.A),
			B:         sliceF32(src.B),
			AQ4:       sliceBytes(src.AQ4),
			AScales:   sliceF32(src.AScales),
			BQ4:       sliceBytes(src.BQ4),
			BScales:   sliceF32(src.BScales),
		}
		return dst
	}

	out := make([]DecoderLoRAAdapter, len(adapters))
	layerOff := 0
	for i, ad := range adapters {
		nL := len(ad.Layers)
		layers := layerSlab[layerOff : layerOff+nL : layerOff+nL]
		layerOff += nL
		for j, lay := range ad.Layers {
			layers[j] = DecoderLoRALayer{
				QProj:    cloneMat(lay.QProj),
				KProj:    cloneMat(lay.KProj),
				VProj:    cloneMat(lay.VProj),
				OProj:    cloneMat(lay.OProj),
				GateProj: cloneMat(lay.GateProj),
				UpProj:   cloneMat(lay.UpProj),
				DownProj: cloneMat(lay.DownProj),
			}
		}
		out[i] = DecoderLoRAAdapter{
			ID:     ad.ID,
			Scale:  ad.Scale,
			Layers: layers,
		}
	}
	return out
}

// SetLoRA atomically replaces all active LoRA adapters on CPU and (when enabled) CUDA.
func (m *DecoderModel) SetLoRA(adapters []DecoderLoRAAdapter) error {
	if m == nil {
		return fmt.Errorf("nil decoder model")
	}
	if err := m.validateLoRAAdapters(adapters); err != nil {
		return err
	}
	cloned := cloneDecoderLoRAAdapters(adapters)

	m.deviceMu.RLock()
	defer m.deviceMu.RUnlock()
	if m.portable != nil && len(cloned) != 0 {
		return fmt.Errorf("%s decoder does not support LoRA adapters", m.portable.kind)
	}
	m.loraMu.Lock()
	defer m.loraMu.Unlock()

	if err := m.syncLoRACUDALocked(cloned); err != nil {
		return err
	}
	m.activeLoRAs = cloned
	return nil
}

// ClearLoRA removes all active LoRA adapters from CPU and CUDA.
func (m *DecoderModel) ClearLoRA() {
	if m == nil {
		return
	}
	m.deviceMu.RLock()
	defer m.deviceMu.RUnlock()
	m.loraMu.Lock()
	defer m.loraMu.Unlock()

	m.clearLoRACUDALocked()
	m.activeLoRAs = nil
}

// ActiveLoRA returns a deep-copied snapshot of the currently active LoRA adapters.
func (m *DecoderModel) ActiveLoRA() []DecoderLoRAAdapter {
	if m == nil {
		return nil
	}
	m.loraMu.RLock()
	defer m.loraMu.RUnlock()
	return cloneDecoderLoRAAdapters(m.activeLoRAs)
}

// NewKVCache allocates a DecoderKVCache sized to this model's geometry.
func (m *DecoderModel) NewKVCache(mode KVCacheMode, tqBits int, maxSeqLen int) (*DecoderKVCache, error) {
	if m == nil {
		return nil, fmt.Errorf("nil decoder model")
	}
	if maxSeqLen <= 0 {
		maxSeqLen = m.Config.MaxPositionEmbeddings
	}
	logical := m.Config.LogicalLayers()
	windows := make([]int, logical)
	for l := 0; l < logical; l++ {
		windows[l] = m.Config.WindowForLayer(l)
	}
	m.deviceMu.RLock()
	lazyDense := m.portable != nil
	m.deviceMu.RUnlock()
	return newDecoderKVCache(DecoderKVCacheConfig{
		NumLayers:      logical,
		NumKVHeads:     m.Config.NumKeyValueHeads,
		HeadDim:        m.Config.HeadDim,
		MaxSeqLen:      maxSeqLen,
		Mode:           mode,
		TurboQuantBits: tqBits,
		LayerWindows:   windows,
	}, lazyDense)
}

// ForwardLastHidden returns the last token's final RMS-normalized hidden state
// using the active decoder backend. It does not require an LM head.
func (m *DecoderModel) ForwardLastHidden(tokenIDs []int) ([]float32, error) {
	if m == nil {
		return nil, fmt.Errorf("nil decoder model")
	}
	if len(tokenIDs) == 0 || len(tokenIDs) > m.Config.MaxPositionEmbeddings {
		return nil, fmt.Errorf("decoder hidden forward requires 1 to %d tokens, got %d", m.Config.MaxPositionEmbeddings, len(tokenIDs))
	}
	for i, id := range tokenIDs {
		if id < 0 || id >= m.Config.VocabSize || id > math.MaxInt32 {
			return nil, fmt.Errorf("decoder token[%d] has invalid ID %d", i, id)
		}
	}
	if hidden, usedDevice, err := m.tryPortableHidden(tokenIDs); usedDevice {
		return hidden, err
	}
	if hidden, usedCUDA, err := m.tryForwardLastHiddenCUDA(tokenIDs); usedCUDA {
		return hidden, err
	}
	cache, err := m.NewKVCache(KVCacheModeDense, 0, len(tokenIDs))
	if err != nil {
		return nil, err
	}
	defer cache.Close()
	var hidden []float32
	for i, id := range tokenIDs {
		hidden, err = m.forwardToken(int32(id), cache, false)
		if err != nil {
			return nil, fmt.Errorf("decoder token[%d]=%d: %w", i, id, err)
		}
	}
	rmsNormInto(hidden, hidden, m.Norm, float32(m.Config.RMSNormEps))
	return hidden, nil
}

// Prefill processes prompt tokens through all layers, populating cache, and
// returns the next-token logits [VocabSize] for the final prompt token.
func (m *DecoderModel) Prefill(tokens []int32, cache *DecoderKVCache) ([]float32, error) {
	if m == nil {
		return nil, fmt.Errorf("nil decoder model")
	}
	if len(tokens) == 0 {
		return nil, fmt.Errorf("prefill requires at least one token")
	}
	if cache == nil {
		return nil, fmt.Errorf("prefill requires non-nil DecoderKVCache")
	}
	if err := m.validateCache(cache); err != nil {
		return nil, err
	}
	return m.runDecoderTokens(tokens, cache, m.shouldUseCUDA(nil, cache))
}

// SetLogitRowRange restricts LM-head projection and returned logits to the
// contiguous row slice [start, start+count). Passing count <= 0 resets to the
// full vocabulary [0, Config.VocabSize).
func (m *DecoderModel) SetLogitRowRange(start, count int) error {
	if m == nil {
		return fmt.Errorf("nil decoder model")
	}
	if count <= 0 {
		start, count = 0, 0
	} else {
		if start < 0 || start+count > m.Config.VocabSize {
			return fmt.Errorf("logit row range [%d, %d) out of vocab [0, %d)", start, start+count, m.Config.VocabSize)
		}
		if start == 0 && count == m.Config.VocabSize {
			count = 0
		}
	}
	m.deviceMu.Lock()
	defer m.deviceMu.Unlock()
	if err := m.setLogitRowRangeCUDALocked(start, count); err != nil {
		return err
	}
	m.logitRowStart = start
	m.logitRowCount = count
	return nil
}

// LogitRowRange returns the active LM-head row slice [start, start+count).
// When full-vocabulary output is active, returns (0, Config.VocabSize).
func (m *DecoderModel) LogitRowRange() (start, count int) {
	if m == nil {
		return 0, 0
	}
	m.deviceMu.RLock()
	start, count = m.logitRowStart, m.logitRowCount
	m.deviceMu.RUnlock()
	if count <= 0 {
		return 0, m.Config.VocabSize
	}
	return start, count
}

func (m *DecoderModel) runDecoderTokens(tokens []int32, cache *DecoderKVCache, useCUDA bool) ([]float32, error) {
	return m.runDecoderTokensInto(tokens, cache, useCUDA, nil)
}

func (m *DecoderModel) runDecoderTokensInto(tokens []int32, cache *DecoderKVCache, useCUDA bool, dst []float32) ([]float32, error) {
	if logits, usedDevice, err := m.tryPortableForward(tokens, cache); usedDevice {
		return logits, err
	}
	if useCUDA {
		return m.prefillCUDAInto(tokens, cache, dst)
	}
	return m.prefillCPUInto(tokens, cache, dst)
}

func (m *DecoderModel) prefillCPU(tokens []int32, cache *DecoderKVCache) ([]float32, error) {
	return m.prefillCPUInto(tokens, cache, nil)
}

func (m *DecoderModel) prefillCPUInto(tokens []int32, cache *DecoderKVCache, dst []float32) ([]float32, error) {
	var logits []float32
	for i, tok := range tokens {
		computeLogits := i == len(tokens)-1
		var stepDst []float32
		if computeLogits {
			stepDst = dst
		}
		stepLogits, err := m.forwardTokenInto(tok, cache, computeLogits, stepDst)
		if err != nil {
			return nil, fmt.Errorf("prefill token[%d]=%d: %w", i, tok, err)
		}
		logits = stepLogits
	}
	return logits, nil
}

// DecodeStep advances the decoder by one token at the current cache position
// and returns the next-token logits [VocabSize] (or the active logit row slice).
func (m *DecoderModel) DecodeStep(token int32, cache *DecoderKVCache) ([]float32, error) {
	return m.DecodeStepInto(token, cache, nil)
}

// DecodeStepInto advances the decoder by one token and writes the next-token
// logits into dst (reusing its backing array when cap(dst) suffices).
func (m *DecoderModel) DecodeStepInto(token int32, cache *DecoderKVCache, dst []float32) ([]float32, error) {
	if m == nil {
		return nil, fmt.Errorf("nil decoder model")
	}
	if cache == nil {
		return nil, fmt.Errorf("DecodeStep requires non-nil DecoderKVCache")
	}
	if err := m.validateCache(cache); err != nil {
		return nil, err
	}
	return m.runDecoderTokensInto([]int32{token}, cache, m.shouldUseCUDA(nil, cache), dst)
}

func (m *DecoderModel) validateCache(cache *DecoderKVCache) error {
	wantLayers := m.Config.LogicalLayers()
	if cache.NumLayers() != wantLayers {
		return fmt.Errorf("kv cache num_layers = %d, want %d", cache.NumLayers(), wantLayers)
	}
	if cache.NumKVHeads() != m.Config.NumKeyValueHeads {
		return fmt.Errorf("kv cache num_kv_heads = %d, want %d", cache.NumKVHeads(), m.Config.NumKeyValueHeads)
	}
	if cache.HeadDim() != m.Config.HeadDim {
		return fmt.Errorf("kv cache head_dim = %d, want %d", cache.HeadDim(), m.Config.HeadDim)
	}
	return nil
}

// ForwardTokenMaxLayers runs a partial-depth forward pass over the first maxLayers
// logical layers (appending KV entries only to layers [0, maxLayers)) and projects
// the resulting hidden state through the final RMSNorm, LMHead, and optional logit softcap.
func (m *DecoderModel) ForwardTokenMaxLayers(token int32, cache *DecoderKVCache, maxLayers int) ([]float32, error) {
	if m == nil {
		return nil, fmt.Errorf("nil decoder model")
	}
	if cache == nil {
		return nil, fmt.Errorf("ForwardTokenMaxLayers requires non-nil DecoderKVCache")
	}
	if err := m.validateCache(cache); err != nil {
		return nil, err
	}
	total := m.Config.LogicalLayers()
	if maxLayers <= 0 || maxLayers > total {
		return nil, fmt.Errorf("ForwardTokenMaxLayers: maxLayers=%d out of range [1, %d]", maxLayers, total)
	}
	layers := make([]int, maxLayers)
	for i := 0; i < maxLayers; i++ {
		layers[i] = i
	}
	return m.forwardTokenSubset(token, cache, layers, true, nil)
}

func (m *DecoderModel) forwardToken(token int32, cache *DecoderKVCache, computeLogits bool) ([]float32, error) {
	return m.forwardTokenSubset(token, cache, nil, computeLogits, nil)
}

func (m *DecoderModel) forwardTokenInto(token int32, cache *DecoderKVCache, computeLogits bool, dst []float32) ([]float32, error) {
	return m.forwardTokenSubset(token, cache, nil, computeLogits, dst)
}

func (m *DecoderModel) forwardTokenSubset(token int32, cache *DecoderKVCache, layerIndices []int, computeLogits bool, dst []float32) ([]float32, error) {
	return m.forwardObservedToken(token, cache, layerIndices, computeLogits, dst, nil)
}

func (m *DecoderModel) forwardObservedToken(token int32, cache *DecoderKVCache, layerIndices []int, computeLogits bool, dst []float32, moments lmInputMoments) ([]float32, error) {
	if token < 0 || int(token) >= m.Config.VocabSize {
		return nil, fmt.Errorf("token ID %d out of vocab range [0, %d)", token, m.Config.VocabSize)
	}

	hidden := m.Config.HiddenSize
	inter := m.Config.IntermediateSize
	qDim := m.Config.NumAttentionHeads * m.Config.HeadDim
	kvDim := m.Config.NumKeyValueHeads * m.Config.HeadDim
	headsPerKV := m.Config.NumAttentionHeads / m.Config.NumKeyValueHeads
	eps := float32(m.Config.RMSNormEps)
	attnScale := float32(1.0 / math.Sqrt(float64(m.Config.HeadDim)))
	numSteps := m.Config.LogicalLayers()
	if layerIndices != nil {
		numSteps = len(layerIndices)
	}

	x := make([]float32, hidden)
	if err := m.EmbedTokens.LookupRow(int(token), x); err != nil {
		return nil, err
	}

	xNorm := make([]float32, hidden)
	q := make([]float32, qDim)
	k := make([]float32, kvDim)
	v := make([]float32, kvDim)
	attnOut := make([]float32, qDim)
	oOut := make([]float32, hidden)
	gate := make([]float32, inter)
	up := make([]float32, inter)
	down := make([]float32, hidden)

	m.loraMu.RLock()
	loras := m.activeLoRAs
	m.loraMu.RUnlock()

	for step := 0; step < numSteps; step++ {
		l := step
		if layerIndices != nil {
			l = layerIndices[step]
		}
		physIdx := m.Config.LogicalPhysicalLayer(l)
		layer := &m.Layers[physIdx]
		pos := cache.SeqLen(l)
		window := m.Config.WindowForLayer(l)

		// Attention block
		rmsNormInto(xNorm, x, layer.InputLayernorm, eps)
		moments.observe(xNorm, layer.QProj, layer.KProj, layer.VProj)
		layer.QProj.MatVec(q, xNorm, layer.QBias)
		for i := range loras {
			applyLoRACPU(q, xNorm, loras[i].Layers[physIdx].QProj, loras[i].Scale)
		}
		layer.KProj.MatVec(k, xNorm, layer.KBias)
		for i := range loras {
			applyLoRACPU(k, xNorm, loras[i].Layers[physIdx].KProj, loras[i].Scale)
		}
		layer.VProj.MatVec(v, xNorm, layer.VBias)
		for i := range loras {
			applyLoRACPU(v, xNorm, loras[i].Layers[physIdx].VProj, loras[i].Scale)
		}

		if len(layer.QNorm) > 0 {
			for h := 0; h < m.Config.NumAttentionHeads; h++ {
				head := q[h*m.Config.HeadDim : (h+1)*m.Config.HeadDim]
				rmsNormInto(head, head, layer.QNorm, eps)
			}
		}
		if len(layer.KNorm) > 0 {
			for h := 0; h < m.Config.NumKeyValueHeads; h++ {
				head := k[h*m.Config.HeadDim : (h+1)*m.Config.HeadDim]
				rmsNormInto(head, head, layer.KNorm, eps)
			}
		}

		m.applyRoPE(q, m.Config.NumAttentionHeads, pos)
		m.applyRoPE(k, m.Config.NumKeyValueHeads, pos)

		if err := cache.Append(l, k, v); err != nil {
			return nil, err
		}

		for qh := 0; qh < m.Config.NumAttentionHeads; qh++ {
			kvh := qh / headsPerKV
			qHead := q[qh*m.Config.HeadDim : (qh+1)*m.Config.HeadDim]
			dstHead := attnOut[qh*m.Config.HeadDim : (qh+1)*m.Config.HeadDim]
			if err := cache.AttendIntoWindow(dstHead, l, kvh, qHead, attnScale, window); err != nil {
				return nil, err
			}
		}

		moments.observe(attnOut, layer.OProj)
		layer.OProj.MatVec(oOut, attnOut, layer.OBias)
		for i := range loras {
			applyLoRACPU(oOut, attnOut, loras[i].Layers[physIdx].OProj, loras[i].Scale)
		}
		for i := 0; i < hidden; i++ {
			x[i] += oOut[i]
		}

		// SwiGLU MLP block
		rmsNormInto(xNorm, x, layer.PostAttentionLayernorm, eps)
		moments.observe(xNorm, layer.GateProj, layer.UpProj)
		layer.GateProj.MatVec(gate, xNorm, nil)
		for i := range loras {
			applyLoRACPU(gate, xNorm, loras[i].Layers[physIdx].GateProj, loras[i].Scale)
		}
		layer.UpProj.MatVec(up, xNorm, nil)
		for i := range loras {
			applyLoRACPU(up, xNorm, loras[i].Layers[physIdx].UpProj, loras[i].Scale)
		}
		for i := 0; i < inter; i++ {
			g := gate[i]
			silu := g / (1.0 + float32(math.Exp(float64(-g))))
			gate[i] = silu * up[i]
		}
		moments.observe(gate, layer.DownProj)
		layer.DownProj.MatVec(down, gate, nil)
		for i := range loras {
			applyLoRACPU(down, gate, loras[i].Layers[physIdx].DownProj, loras[i].Scale)
		}
		for i := 0; i < hidden; i++ {
			x[i] += down[i]
		}
	}

	if !computeLogits {
		return x, nil
	}

	rmsNormInto(xNorm, x, m.Norm, eps)
	rowStart, rowCount := m.LogitRowRange()
	var logits []float32
	if cap(dst) >= rowCount {
		logits = dst[:rowCount]
	} else {
		logits = make([]float32, rowCount)
	}
	m.LMHead.MatVecRows(logits, xNorm, nil, rowStart, rowCount)
	if m.Config.FinalLogitSoftcap > 0 {
		capVal := m.Config.FinalLogitSoftcap
		for i, v := range logits {
			logits[i] = float32(capVal * math.Tanh(float64(v)/capVal))
		}
	}
	return logits, nil
}

func rmsNormInto(dst, src, weight []float32, eps float32) {
	var sumSq float64
	for _, v := range src {
		fv := float64(v)
		sumSq += fv * fv
	}
	invStd := float32(1.0 / math.Sqrt(sumSq/float64(len(src))+float64(eps)))
	for i := range src {
		dst[i] = src[i] * invStd * weight[i]
	}
}

func applyLoRACPU(out, x []float32, mat *DecoderLoRAMatrix, scale float32) {
	if mat == nil || mat.Rank <= 0 || scale == 0 {
		return
	}
	tmp := make([]float32, mat.Rank)
	if mat.Format == WeightFormatQ4 {
		gs := mat.GroupSize
		if gs <= 0 {
			gs = defaultLinearWeightGroupSize
		}
		lwA := LinearWeight{
			Rows:      mat.Rank,
			Cols:      mat.InDim,
			Format:    WeightFormatQ4,
			GroupSize: gs,
			Q4:        mat.AQ4,
			Scales:    mat.AScales,
		}
		lwA.MatVec(tmp, x, nil)

		bBytesPerRow := (mat.Rank + 1) / 2
		bGroupsPerRow := (mat.Rank + gs - 1) / gs
		for row := 0; row < mat.OutDim; row++ {
			qRow := mat.BQ4[row*bBytesPerRow : (row+1)*bBytesPerRow]
			scaleBase := row * bGroupsPerRow
			var sum float32
			for g := 0; g < bGroupsPerRow; g++ {
				s := mat.BScales[scaleBase+g]
				if s == 0 {
					continue
				}
				start := g * gs
				end := min(start+gs, mat.Rank)
				var gSum float32
				c := start
				if c < end && c%2 == 1 {
					nib := int(qRow[c/2] >> 4)
					gSum += float32(nib-8) * tmp[c]
					c++
				}
				for c+1 < end {
					b := qRow[c/2]
					lo := int(b&0x0f) - 8
					hi := int(b>>4) - 8
					gSum += float32(lo)*tmp[c] + float32(hi)*tmp[c+1]
					c += 2
				}
				if c < end {
					nib := int(qRow[c/2] & 0x0f)
					gSum += float32(nib-8) * tmp[c]
				}
				sum += gSum * s
			}
			out[row] += scale * sum
		}
		return
	}

	backend.MatVecF32(tmp, mat.A, x, nil, mat.Rank, mat.InDim)
	for row := 0; row < mat.OutDim; row++ {
		bRow := mat.B[row*mat.Rank : (row+1)*mat.Rank]
		out[row] += scale * backend.DotF32(bRow, tmp)
	}
}

func (m *DecoderModel) applyRoPE(vec []float32, numHeads, pos int) {
	headDim := m.Config.HeadDim
	half := headDim / 2
	for h := 0; h < numHeads; h++ {
		head := vec[h*headDim : (h+1)*headDim]
		for i := 0; i < half; i++ {
			angle := float64(pos) * m.invFreq[i]
			cos := float32(math.Cos(angle))
			sin := float32(math.Sin(angle))
			v0 := head[i]
			v1 := head[i+half]
			head[i] = v0*cos - v1*sin
			head[i+half] = v1*cos + v0*sin
		}
	}
}

// ASTDiagnostic records a syntax error or missing token span reported by an ASTDecodeHook.
type ASTDiagnostic struct {
	Message   string `json:"message"`
	StartByte uint32 `json:"start_byte"`
	EndByte   uint32 `json:"end_byte"`
	Row       uint32 `json:"row"`
	Column    uint32 `json:"column"`
}

// ASTDecodeDecision is returned by ASTDecodeHook after observing a generated token.
type ASTDecodeDecision struct {
	Stop        bool            `json:"stop"`
	Reason      string          `json:"reason,omitempty"`
	SyntaxValid bool            `json:"syntax_valid"`
	Score       float64         `json:"score"`
	ErrorCount  int             `json:"error_count"`
	Diagnostics []ASTDiagnostic `json:"diagnostics,omitempty"`
}

// ASTDecodeHook receives incremental generation state to support syntax-aware stopping.
type ASTDecodeHook interface {
	Observe(generatedTokens []int32, generatedText string) ASTDecodeDecision
}

// ASTCandidateScorer is an optional extension of ASTDecodeHook that scores
// speculative top-K candidate continuations before token selection.
type ASTCandidateScorer interface {
	ScoreCandidates(generatedText string, candidateTexts []string) []float64
}

// GenerateOptions controls autoregressive sampling, stopping, and KV caching.
type GenerateOptions struct {
	recurrentMoEGrammar *recurrentMoEGrammar
	MaxNewTokens        int
	Temperature         float64
	TopK                int
	TopP                float64
	PresencePenalty     float64
	FrequencyPenalty    float64
	RepetitionPenalty   float64
	Seed                int64
	StopTokenIDs        []int32
	StopStrings         []string
	Tokenizer           *HFBPETokenizer
	KVCache             *DecoderKVCache
	KVCacheMode         KVCacheMode
	TurboQuantBits      int
	ASTHook             ASTDecodeHook
	ASTLookaheadTopK    int
	UseCUDA             *bool
	KeepSpecialTokens   bool
}

// GenerateResult contains the generated token IDs, decoded text, and stopping metadata.
type GenerateResult struct {
	PromptTokens    []int32            `json:"prompt_tokens"`
	GeneratedTokens []int32            `json:"generated_tokens"`
	GeneratedText   string             `json:"generated_text,omitempty"`
	StopReason      string             `json:"stop_reason"`
	ASTDecision     *ASTDecodeDecision `json:"ast_decision,omitempty"`
	KVCacheBytes    uint64             `json:"kv_cache_bytes"`
	KVCompression   float64            `json:"kv_compression"`
}

func (opts GenerateOptions) maxNewTokens() int {
	if opts.MaxNewTokens <= 0 {
		return 64
	}
	return opts.MaxNewTokens
}

// Generate runs prefill + autoregressive token-by-token decoding with sampling and stop hooks.
func (m *DecoderModel) Generate(promptTokens []int32, opts GenerateOptions) (GenerateResult, error) {
	return m.generateWithStep(promptTokens, opts, nil)
}

func (m *DecoderModel) generateWithStep(promptTokens []int32, opts GenerateOptions, stepToken func(int32, *DecoderKVCache) ([]float32, error)) (GenerateResult, error) {
	if m == nil {
		return GenerateResult{}, fmt.Errorf("nil decoder model")
	}
	if len(promptTokens) == 0 {
		return GenerateResult{}, fmt.Errorf("Generate requires non-empty promptTokens")
	}
	maxNew := opts.maxNewTokens()

	tok := opts.Tokenizer
	if tok == nil {
		tok = m.Tokenizer
	}

	cache := opts.KVCache
	ownsCache := false
	if cache == nil {
		var err error
		cache, err = m.NewKVCache(opts.KVCacheMode, opts.TurboQuantBits, len(promptTokens)+maxNew)
		if err != nil {
			return GenerateResult{}, err
		}
		ownsCache = true
	}
	if ownsCache {
		defer cache.Close()
	}
	if err := m.validateCache(cache); err != nil {
		return GenerateResult{}, err
	}

	if opts.UseCUDA != nil && *opts.UseCUDA && m.BackendName() != "cuda" {
		if err := m.EnableCUDA(); err != nil {
			return GenerateResult{}, err
		}
	}
	useCUDA := m.shouldUseCUDA(opts.UseCUDA, cache)

	stopSet := make(map[int32]struct{})
	if m.Config.EOSTokenID != nil {
		stopSet[*m.Config.EOSTokenID] = struct{}{}
	}
	for _, id := range m.Config.EOSTokenIDs {
		stopSet[id] = struct{}{}
	}
	for _, id := range opts.StopTokenIDs {
		stopSet[id] = struct{}{}
	}
	if tok != nil {
		if eos, ok := tok.EOSTokenID(); ok && len(stopSet) == 0 {
			stopSet[eos] = struct{}{}
		}
	}

	seed := opts.Seed
	if seed == 0 {
		seed = 1
	}
	rng := rand.New(rand.NewSource(seed))

	logits, err := m.runDecoderTokens(promptTokens, cache, useCUDA)
	if err != nil {
		return GenerateResult{}, err
	}

	var generated []int32
	var generatedText string
	var lastAST *ASTDecodeDecision
	stopReason := "max_tokens"

	var scorer ASTCandidateScorer
	if opts.ASTLookaheadTopK > 1 && tok != nil {
		if s, ok := opts.ASTHook.(ASTCandidateScorer); ok && s != nil {
			scorer = s
		}
	}

	for step := 0; step < maxNew; step++ {
		stepLogits := logits
		if scorer != nil {
			stepLogits = applyASTCandidateLookahead(logits, opts.ASTLookaheadTopK, generated, generatedText, tok, stopSet, scorer)
		}
		nextID := sampleLogits(stepLogits, opts.Temperature, opts.TopK, opts.TopP, rng)
		if _, isEOS := stopSet[nextID]; isEOS {
			stopReason = "eos_token"
			break
		}
		generated = append(generated, nextID)

		if tok != nil {
			generatedText = tok.Decode(generated)
			trimmed, hitStop := trimStopString(generatedText, opts.StopStrings)
			if hitStop {
				generatedText = trimmed
				stopReason = "stop_string"
				break
			}
		}

		if opts.ASTHook != nil {
			decision := opts.ASTHook.Observe(generated, generatedText)
			decisionCopy := decision
			lastAST = &decisionCopy
			if decision.Stop {
				if decision.Reason != "" {
					stopReason = decision.Reason
				} else {
					stopReason = "ast_complete"
				}
				break
			}
		}

		if step+1 >= maxNew {
			break
		}
		if cache.MaxSeqLen() > 0 && cache.SeqLen(0) >= cache.MaxSeqLen() {
			stopReason = "max_seq_len"
			break
		}
		if stepToken != nil {
			logits, err = stepToken(nextID, cache)
		} else {
			logits, err = m.runDecoderTokens([]int32{nextID}, cache, useCUDA)
		}
		if err != nil {
			return GenerateResult{}, err
		}
	}

	return GenerateResult{
		PromptTokens:    append([]int32(nil), promptTokens...),
		GeneratedTokens: generated,
		GeneratedText:   generatedText,
		StopReason:      stopReason,
		ASTDecision:     lastAST,
		KVCacheBytes:    cache.LiveBytes(),
		KVCompression:   cache.CompressionRatio(),
	}, nil
}

func applyASTCandidateLookahead(
	logits []float32,
	topK int,
	generated []int32,
	generatedText string,
	tok *HFBPETokenizer,
	stopSet map[int32]struct{},
	scorer ASTCandidateScorer,
) []float32 {
	if topK <= 1 || len(logits) == 0 || tok == nil || scorer == nil {
		return logits
	}
	k := topK
	if k > len(logits) {
		k = len(logits)
	}
	if k <= 1 {
		return logits
	}

	top := topLogits(logits, k, 1)

	candIDs := make([]int32, len(generated)+1)
	copy(candIDs, generated)
	candTexts := make([]string, k)
	minTopLogit := float32(top[k-1].score)
	for i, c := range top {
		candIDs[len(generated)] = c.id
		if _, isEOS := stopSet[c.id]; isEOS {
			candTexts[i] = tok.DecodeWithOptions(candIDs, true)
		} else {
			candTexts[i] = tok.Decode(candIDs)
		}
	}

	scores := scorer.ScoreCandidates(generatedText, candTexts)
	if len(scores) != k {
		return logits
	}

	hasNonBroken := false
	for _, s := range scores {
		if s > 0 {
			hasNonBroken = true
			break
		}
	}

	adj := append([]float32(nil), logits...)
	for i, c := range top {
		s := scores[i]
		if s <= 0 {
			if hasNonBroken {
				adj[c.id] = minTopLogit - 100.0
			}
		} else {
			adj[c.id] += float32(2.0 * s)
		}
	}
	return adj
}

func trimStopString(text string, stops []string) (string, bool) {
	bestIdx := -1
	for _, s := range stops {
		if s == "" {
			continue
		}
		if idx := strings.Index(text, s); idx >= 0 {
			if bestIdx < 0 || idx < bestIdx {
				bestIdx = idx
			}
		}
	}
	if bestIdx >= 0 {
		return text[:bestIdx], true
	}
	return text, false
}

var sampleCandidatePool = sync.Pool{New: func() any { return make([]scoredID, 0, 256) }}

func sampleLogits(logits []float32, temperature float64, topK int, topP float64, rng *rand.Rand) int32 {
	n := len(logits)
	if n == 0 {
		return 0
	}
	if temperature <= 0 {
		bestID := 0
		bestVal := logits[0]
		for i := 1; i < n; i++ {
			if logits[i] > bestVal {
				bestVal = logits[i]
				bestID = i
			}
		}
		return int32(bestID)
	}

	invTemp := 1.0 / temperature
	cands := sampleCandidatePool.Get().([]scoredID)[:0]
	defer func() { sampleCandidatePool.Put(cands[:0]) }()

	if topK > 0 && topK < n {
		k := min(topK, n)
		if k < n/4 {
			if cap(cands) < k {
				cands = make([]scoredID, 0, k)
			}
			heap := scoreHeap(cands[:0:k])
			for i, v := range logits {
				if len(heap) == k && float64(v) <= heap[0].score {
					continue
				}
				heap = heap.add(i, float64(v))
			}
			if invTemp != 1 {
				for i := range heap {
					heap[i].score *= invTemp
				}
			}
			cands = []scoredID(heap)
			slices.SortFunc(cands, rankScore)
		} else {
			cands = topLogits(logits, k, invTemp)
		}
	} else {
		maxRaw := float64(logits[0])
		for i := 1; i < n; i++ {
			if v := float64(logits[i]); v > maxRaw {
				maxRaw = v
			}
		}
		rawCutoff := maxRaw - 30.0*temperature
		for i, v := range logits {
			if float64(v) >= rawCutoff {
				cands = append(cands, scoredID{id: int32(i), score: float64(v) * invTemp})
			}
		}
	}

	maxLogit := cands[0].score
	for _, c := range cands[1:] {
		if c.score > maxLogit {
			maxLogit = c.score
		}
	}
	var sum float64
	for i := range cands {
		p := math.Exp(cands[i].score - maxLogit)
		cands[i].score = p
		sum += p
	}
	invSum := 1.0 / sum
	for i := range cands {
		cands[i].score *= invSum
	}

	if topP > 0 && topP < 1.0 {
		if topK <= 0 || topK >= n {
			slices.SortFunc(cands, rankScore)
		}
		cum := 0.0
		cutoff := len(cands)
		for i, c := range cands {
			cum += c.score
			if cum >= topP {
				cutoff = i + 1
				break
			}
		}
		cands = cands[:cutoff]
		var renorm float64
		for _, c := range cands {
			renorm += c.score
		}
		for i := range cands {
			cands[i].score /= renorm
		}
	}

	r := rng.Float64()
	cum := 0.0
	for _, c := range cands {
		cum += c.score
		if r <= cum {
			return c.id
		}
	}
	return cands[len(cands)-1].id
}

func hasLogitPenalties(opts GenerateOptions) bool {
	return opts.PresencePenalty != 0 || opts.FrequencyPenalty != 0 || (opts.RepetitionPenalty > 0 && opts.RepetitionPenalty != 1)
}

func applyLogitPenalties(logits []float32, generated []int32, presence, frequency, repetition float64) {
	if len(logits) == 0 || len(generated) == 0 {
		return
	}
	hasRep := repetition > 0 && repetition != 1
	if presence == 0 && frequency == 0 && !hasRep {
		return
	}
	counts := make(map[int32]int, len(generated))
	for _, id := range generated {
		if id >= 0 && int(id) < len(logits) {
			counts[id]++
		}
	}
	for id, count := range counts {
		v := float64(logits[id])
		if hasRep {
			if v > 0 {
				v /= repetition
			} else {
				v *= repetition
			}
		}
		v -= presence + frequency*float64(count)
		logits[id] = float32(v)
	}
}
