package metal

import "fmt"

// Qwen3TTSDecoderConfig configures the Metal 4 Qwen3-TTS Transformer decoder (Talker or CodePredictor).
type Qwen3TTSDecoderConfig struct {
	VocabSize             int
	HiddenSize            int
	IntermediateSize      int
	NumHiddenLayers       int
	NumAttentionHeads     int
	NumKeyValueHeads      int
	HeadDim               int
	MaxPositionEmbeddings int
	RMSNormEps            float32
	RopeTheta             float64
	SlidingWindow         int
}

func (c Qwen3TTSDecoderConfig) withDefaults() Qwen3TTSDecoderConfig {
	if c.NumKeyValueHeads <= 0 {
		c.NumKeyValueHeads = c.NumAttentionHeads
	}
	if c.HeadDim <= 0 && c.NumAttentionHeads > 0 {
		c.HeadDim = c.HiddenSize / c.NumAttentionHeads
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
	return c
}

func (c Qwen3TTSDecoderConfig) validate() error {
	if c.HiddenSize <= 0 || c.IntermediateSize <= 0 || c.NumHiddenLayers <= 0 || c.NumAttentionHeads <= 0 {
		return fmt.Errorf("qwen3tts metal decoder: invalid config dims")
	}
	if c.NumKeyValueHeads <= 0 || c.NumAttentionHeads%c.NumKeyValueHeads != 0 {
		return fmt.Errorf("qwen3tts metal decoder: invalid heads q=%d kv=%d", c.NumAttentionHeads, c.NumKeyValueHeads)
	}
	if c.HeadDim <= 0 || c.HeadDim%2 != 0 || c.HeadDim > 256 {
		return fmt.Errorf("qwen3tts metal decoder: HeadDim=%d must be even and <= 256", c.HeadDim)
	}
	return nil
}

// Qwen3TTSDecoderLinear holds row-major [Rows, Cols] weights in f32, q8, or q4 format.
type Qwen3TTSDecoderLinear struct {
	Rows      int
	Cols      int
	Format    string // "f32" (default), "q8", or "q4"
	GroupSize int
	F32       []float32
	Q8        []int8
	Q4        []byte
	Scales    []float32
	Bias      []float32
}

func (l Qwen3TTSDecoderLinear) isEmpty() bool {
	return l.Rows == 0 && l.Cols == 0 && len(l.F32) == 0 && len(l.Q8) == 0 && len(l.Q4) == 0
}

// Qwen3TTSDecoderLayerWeights holds weights for one Qwen3 decoder layer.
type Qwen3TTSDecoderLayerWeights struct {
	InputLayernorm         []float32
	QProj                  Qwen3TTSDecoderLinear
	KProj                  Qwen3TTSDecoderLinear
	VProj                  Qwen3TTSDecoderLinear
	OProj                  Qwen3TTSDecoderLinear
	QNorm                  []float32
	KNorm                  []float32
	PostAttentionLayernorm []float32
	GateProj               Qwen3TTSDecoderLinear
	UpProj                 Qwen3TTSDecoderLinear
	DownProj               Qwen3TTSDecoderLinear
}

// Qwen3TTSDecoderWeights holds all weights for a Metal Qwen3-TTS decoder.
// LMHead may be empty when only hidden states are needed (computeLogits=false).
type Qwen3TTSDecoderWeights struct {
	Layers    []Qwen3TTSDecoderLayerWeights
	FinalNorm []float32
	LMHead    Qwen3TTSDecoderLinear
}

// Qwen3TTSKVSnapshot captures the active [0..SeqLen) KV cache state for instant restore.
type Qwen3TTSKVSnapshot struct {
	SeqLen int
	K      []float32
	V      []float32
}

// Qwen3TTSCodePredictorConfig configures the 1-command-buffer Metal Qwen3-TTS CodePredictor.
type Qwen3TTSCodePredictorConfig struct {
	TalkerHiddenSize  int
	HiddenSize        int
	IntermediateSize  int
	NumHiddenLayers   int
	NumAttentionHeads int
	NumKeyValueHeads  int
	HeadDim           int
	VocabSize         int
	NumSubCodes       int
	RMSNormEps        float32
	RopeTheta         float64
}

func (c Qwen3TTSCodePredictorConfig) withDefaults() Qwen3TTSCodePredictorConfig {
	if c.TalkerHiddenSize <= 0 {
		c.TalkerHiddenSize = c.HiddenSize
	}
	if c.NumKeyValueHeads <= 0 {
		c.NumKeyValueHeads = c.NumAttentionHeads
	}
	if c.HeadDim <= 0 && c.NumAttentionHeads > 0 {
		c.HeadDim = c.HiddenSize / c.NumAttentionHeads
	}
	if c.RMSNormEps <= 0 {
		c.RMSNormEps = 1e-6
	}
	if c.RopeTheta <= 0 {
		c.RopeTheta = 10000.0
	}
	return c
}

func (c Qwen3TTSCodePredictorConfig) validate() error {
	if c.TalkerHiddenSize <= 0 || c.HiddenSize <= 0 || c.IntermediateSize <= 0 || c.NumHiddenLayers <= 0 || c.NumAttentionHeads <= 0 {
		return fmt.Errorf("qwen3tts metal code_predictor: invalid config dims")
	}
	if c.NumKeyValueHeads <= 0 || c.NumAttentionHeads%c.NumKeyValueHeads != 0 {
		return fmt.Errorf("qwen3tts metal code_predictor: invalid heads q=%d kv=%d", c.NumAttentionHeads, c.NumKeyValueHeads)
	}
	if c.HeadDim <= 0 || c.HeadDim%2 != 0 || c.HeadDim > 256 {
		return fmt.Errorf("qwen3tts metal code_predictor: HeadDim=%d must be even and <= 256", c.HeadDim)
	}
	if c.VocabSize <= 0 || c.NumSubCodes <= 0 {
		return fmt.Errorf("qwen3tts metal code_predictor: invalid vocab=%d numSubCodes=%d", c.VocabSize, c.NumSubCodes)
	}
	return nil
}

// Qwen3TTSCodePredictorLayerWeights aliases Qwen3TTSDecoderLayerWeights.
type Qwen3TTSCodePredictorLayerWeights = Qwen3TTSDecoderLayerWeights

// Qwen3TTSCodePredictorWeights holds all weights for Qwen3TTSCodePredictorMetal.
type Qwen3TTSCodePredictorWeights struct {
	TalkerCodecEmbed []float32
	CPCodecEmbeds    [][]float32 // len == NumSubCodes (or NumSubCodes-1); add all available to sumEmbed
	SmallToMTPProj   *Qwen3TTSDecoderLinear
	Layers           []Qwen3TTSDecoderLayerWeights
	FinalNorm        []float32
	LMHeads          []Qwen3TTSDecoderLinear
}

// Qwen3TTSCodec12HzConfig describes the Qwen3-TTS 12Hz (TokenizerV2) waveform decoder geometry.
type Qwen3TTSCodec12HzConfig struct {
	NumQuantizers     int
	CodebookSize      int
	CodebookDim       int
	LatentDim         int
	DecoderDim        int
	UpsamplingRatios  []int
	UpsampleRates     []int
	HiddenSize        int
	IntermediateSize  int
	NumHiddenLayers   int
	NumAttentionHeads int
	NumKeyValueHeads  int
	HeadDim           int
	RMSNormEps        float32
	RopeTheta         float64
	SlidingWindow     int
}

// DefaultQwen3TTSCodec12HzConfig returns the upstream 12Hz decoder configuration.
func DefaultQwen3TTSCodec12HzConfig() Qwen3TTSCodec12HzConfig {
	return Qwen3TTSCodec12HzConfig{
		NumQuantizers:     16,
		CodebookSize:      2048,
		CodebookDim:       512,
		LatentDim:         1024,
		DecoderDim:        1536,
		UpsamplingRatios:  []int{2, 2},
		UpsampleRates:     []int{8, 5, 4, 3},
		HiddenSize:        512,
		IntermediateSize:  1024,
		NumHiddenLayers:   8,
		NumAttentionHeads: 16,
		NumKeyValueHeads:  16,
		HeadDim:           64,
		RMSNormEps:        1e-5,
		RopeTheta:         10000.0,
		SlidingWindow:     72,
	}
}

// TotalUpsample returns output PCM samples per codec frame.
func (c Qwen3TTSCodec12HzConfig) TotalUpsample() int {
	total := 1
	for _, r := range c.UpsamplingRatios {
		if r > 0 {
			total *= r
		}
	}
	for _, r := range c.UpsampleRates {
		if r > 0 {
			total *= r
		}
	}
	return total
}

func (c Qwen3TTSCodec12HzConfig) withDefaults() Qwen3TTSCodec12HzConfig {
	def := DefaultQwen3TTSCodec12HzConfig()
	if c.NumQuantizers <= 0 {
		c.NumQuantizers = def.NumQuantizers
	}
	if c.CodebookSize <= 0 {
		c.CodebookSize = def.CodebookSize
	}
	if c.CodebookDim <= 0 {
		c.CodebookDim = def.CodebookDim
	}
	if c.LatentDim <= 0 {
		c.LatentDim = def.LatentDim
	}
	if c.DecoderDim <= 0 {
		c.DecoderDim = def.DecoderDim
	}
	if len(c.UpsamplingRatios) == 0 {
		c.UpsamplingRatios = append([]int(nil), def.UpsamplingRatios...)
	}
	if len(c.UpsampleRates) == 0 {
		c.UpsampleRates = append([]int(nil), def.UpsampleRates...)
	}
	if c.HiddenSize <= 0 {
		c.HiddenSize = def.HiddenSize
	}
	if c.IntermediateSize <= 0 {
		c.IntermediateSize = def.IntermediateSize
	}
	if c.NumHiddenLayers <= 0 {
		c.NumHiddenLayers = def.NumHiddenLayers
	}
	if c.NumAttentionHeads <= 0 {
		c.NumAttentionHeads = def.NumAttentionHeads
	}
	if c.NumKeyValueHeads <= 0 {
		c.NumKeyValueHeads = c.NumAttentionHeads
	}
	if c.HeadDim <= 0 {
		c.HeadDim = c.HiddenSize / c.NumAttentionHeads
	}
	if c.RMSNormEps <= 0 {
		c.RMSNormEps = def.RMSNormEps
	}
	if c.RopeTheta <= 0 {
		c.RopeTheta = def.RopeTheta
	}
	if c.SlidingWindow <= 0 {
		c.SlidingWindow = def.SlidingWindow
	}
	return c
}

func (c Qwen3TTSCodec12HzConfig) validate() error {
	if c.NumQuantizers < 2 {
		return fmt.Errorf("qwen3tts metal codec: NumQuantizers=%d must be >= 2", c.NumQuantizers)
	}
	if c.CodebookSize <= 0 || c.CodebookDim <= 0 || c.CodebookDim%2 != 0 {
		return fmt.Errorf("qwen3tts metal codec: invalid codebook geometry size=%d dim=%d", c.CodebookSize, c.CodebookDim)
	}
	if c.LatentDim <= 0 || c.DecoderDim <= 0 {
		return fmt.Errorf("qwen3tts metal codec: invalid latent=%d decoder=%d", c.LatentDim, c.DecoderDim)
	}
	if c.HiddenSize <= 0 || c.IntermediateSize <= 0 || c.NumHiddenLayers <= 0 {
		return fmt.Errorf("qwen3tts metal codec: invalid transformer dims")
	}
	if c.NumAttentionHeads <= 0 || c.NumKeyValueHeads <= 0 || c.NumAttentionHeads%c.NumKeyValueHeads != 0 {
		return fmt.Errorf("qwen3tts metal codec: invalid heads q=%d kv=%d", c.NumAttentionHeads, c.NumKeyValueHeads)
	}
	if c.HeadDim <= 0 || c.HeadDim%2 != 0 || c.HeadDim > 256 {
		return fmt.Errorf("qwen3tts metal codec: HeadDim=%d must be even and <= 256", c.HeadDim)
	}
	for i, r := range c.UpsamplingRatios {
		if r <= 0 {
			return fmt.Errorf("qwen3tts metal codec: UpsamplingRatios[%d]=%d must be > 0", i, r)
		}
	}
	for i, r := range c.UpsampleRates {
		if r <= 0 {
			return fmt.Errorf("qwen3tts metal codec: UpsampleRates[%d]=%d must be > 0", i, r)
		}
	}
	if c.DecoderDim%(1<<len(c.UpsampleRates)) != 0 {
		return fmt.Errorf("qwen3tts metal codec: DecoderDim=%d not divisible by %d", c.DecoderDim, 1<<len(c.UpsampleRates))
	}
	return nil
}

// Qwen3TTSLinearWeight holds row-major [Out, In] weights and optional [Out] bias.
type Qwen3TTSLinearWeight struct {
	Weight []float32
	Bias   []float32
}

// Qwen3TTSConv1dWeight holds PyTorch Conv1d weights [Out, In/Groups, KernelSize] and optional [Out] bias.
type Qwen3TTSConv1dWeight struct {
	Weight     []float32
	Bias       []float32
	InCh       int
	OutCh      int
	KernelSize int
	Dilation   int
	Groups     int
}

// Qwen3TTSConvTranspose1dWeight holds PyTorch ConvTranspose1d weights [In, Out, KernelSize] and optional [Out] bias.
type Qwen3TTSConvTranspose1dWeight struct {
	Weight     []float32
	Bias       []float32
	InCh       int
	OutCh      int
	KernelSize int
	Stride     int
}

// Qwen3TTSSnakeBetaWeights holds per-channel [C] alpha and beta parameters (pre-exp).
type Qwen3TTSSnakeBetaWeights struct {
	Alpha []float32
	Beta  []float32
}

// Qwen3TTSConvNeXtWeights holds weights for one ConvNeXt block.
type Qwen3TTSConvNeXtWeights struct {
	DWConv  Qwen3TTSConv1dWeight
	NormW   []float32
	NormB   []float32
	PWConv1 Qwen3TTSLinearWeight
	PWConv2 Qwen3TTSLinearWeight
	Gamma   []float32
}

// Qwen3TTSUpsampleStageWeights holds one (CausalTransConvNet, ConvNeXtBlock) stage.
type Qwen3TTSUpsampleStageWeights struct {
	TransConv Qwen3TTSConvTranspose1dWeight
	ConvNeXt  Qwen3TTSConvNeXtWeights
}

// Qwen3TTSPreTransformerLayerWeights holds one sliding-window Transformer layer with LayerScale.
type Qwen3TTSPreTransformerLayerWeights struct {
	InputLayernorm         []float32
	QProj                  Qwen3TTSLinearWeight
	KProj                  Qwen3TTSLinearWeight
	VProj                  Qwen3TTSLinearWeight
	OProj                  Qwen3TTSLinearWeight
	SelfAttnLayerScale     []float32
	PostAttentionLayernorm []float32
	GateProj               Qwen3TTSLinearWeight
	UpProj                 Qwen3TTSLinearWeight
	DownProj               Qwen3TTSLinearWeight
	MLPLayerScale          []float32
}

// Qwen3TTSPreTransformerWeights holds the sliding-window PreTransformer.
type Qwen3TTSPreTransformerWeights struct {
	InputProj  Qwen3TTSLinearWeight
	Layers     []Qwen3TTSPreTransformerLayerWeights
	Norm       []float32
	OutputProj Qwen3TTSLinearWeight
}

// Qwen3TTSResidualUnitWeights holds one SnakeBeta -> CausalConv1d(k=7,d) -> SnakeBeta -> CausalConv1d(k=1) + residual unit.
type Qwen3TTSResidualUnitWeights struct {
	Act1  Qwen3TTSSnakeBetaWeights
	Conv1 Qwen3TTSConv1dWeight
	Act2  Qwen3TTSSnakeBetaWeights
	Conv2 Qwen3TTSConv1dWeight
}

// Qwen3TTSDecoderBlockWeights holds one SnakeBeta -> CausalTransConv1d -> 3 ResidualUnits block.
type Qwen3TTSDecoderBlockWeights struct {
	Act       Qwen3TTSSnakeBetaWeights
	TransConv Qwen3TTSConvTranspose1dWeight
	ResUnits  [3]Qwen3TTSResidualUnitWeights
}

// Qwen3TTSRVQWeights holds one ResidualVectorQuantizer decoder group.
type Qwen3TTSRVQWeights struct {
	Codebooks  [][]float32
	OutputProj []float32
}

// Qwen3TTSCodec12HzWeights holds all weights for the Metal 12Hz waveform decoder.
type Qwen3TTSCodec12HzWeights struct {
	Config         Qwen3TTSCodec12HzConfig
	RVQFirst       Qwen3TTSRVQWeights
	RVQRest        Qwen3TTSRVQWeights
	PreConv        Qwen3TTSConv1dWeight
	PreTransformer Qwen3TTSPreTransformerWeights
	Upsample       []Qwen3TTSUpsampleStageWeights
	DecoderInConv  Qwen3TTSConv1dWeight
	DecoderBlocks  []Qwen3TTSDecoderBlockWeights
	DecoderAct     Qwen3TTSSnakeBetaWeights
	DecoderOutConv Qwen3TTSConv1dWeight
}
