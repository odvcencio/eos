package cuda

// Qwen3TTSCodePredictorConfig describes the Qwen3-TTS 12Hz CodePredictor (MTP) transformer geometry.
type Qwen3TTSCodePredictorConfig struct {
	TalkerHiddenSize  int
	HiddenSize        int
	IntermediateSize  int
	NumHiddenLayers   int
	NumAttentionHeads int
	NumKeyValueHeads  int
	HeadDim           int
	VocabSize         int
	NumSubCodes       int // e.g., 15 (number of sub-codebook tokens to predict)
	RMSNormEps        float32
	RopeTheta         float64
}

// Qwen3TTSCodePredictorLinear holds a row-major linear weight in f32, q8, or q4 format.
// Packing convention:
//   - q4: bytesPerRow = (Cols+1)>>1, groupsPerRow = (Cols+GroupSize-1)/GroupSize.
//     Even col: low nibble b&0x0F; odd col: high nibble b>>4; dequant = float(nib-8)*scale.
//   - q8: int8[Rows*Cols], scales[Rows*groupsPerRow]; dequant = float(q)*scale.
type Qwen3TTSCodePredictorLinear struct {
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

// Qwen3TTSCodePredictorLayerWeights holds weights for one Qwen3 CodePredictor transformer layer.
type Qwen3TTSCodePredictorLayerWeights struct {
	InputLayernorm         []float32
	QProj                  Qwen3TTSCodePredictorLinear
	KProj                  Qwen3TTSCodePredictorLinear
	VProj                  Qwen3TTSCodePredictorLinear
	OProj                  Qwen3TTSCodePredictorLinear
	QNorm                  []float32
	KNorm                  []float32
	PostAttentionLayernorm []float32
	GateProj               Qwen3TTSCodePredictorLinear
	UpProj                 Qwen3TTSCodePredictorLinear
	DownProj               Qwen3TTSCodePredictorLinear
}

// Qwen3TTSCodePredictorWeights holds all weights for Qwen3TTSCodePredictorCUDA.
type Qwen3TTSCodePredictorWeights struct {
	TalkerCodecEmbed []float32                         // [TalkerVocab, TalkerHiddenSize] (TalkerVocab may exceed VocabSize)
	CPCodecEmbeds    [][]float32                       // [NumSubCodes] or [NumSubCodes-1] tables of [vocab, TalkerHiddenSize]
	SmallToMTPProj   *Qwen3TTSCodePredictorLinear      // optional; nil when TalkerHiddenSize == HiddenSize
	Layers           []Qwen3TTSCodePredictorLayerWeights
	FinalNorm        []float32                         // [HiddenSize]
	LMHeads          []Qwen3TTSCodePredictorLinear     // [NumSubCodes][VocabSize, HiddenSize]
}
