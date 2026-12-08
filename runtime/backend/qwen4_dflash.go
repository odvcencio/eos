package backend

// Qwen4DFlashConfig holds the runtime parameters of a DFlash2 block-diffusion
// speculative drafter (e.g., RadixArk/Qwen4-35B-A3B-Dflash2).
type Qwen4DFlashConfig struct {
	HiddenSize       int
	VocabSize        int
	NumLayers        int
	IntermediateSize int
	NumHeads         int
	NumKVHeads       int
	HeadDim          int
	SlidingWindow    int
	BlockSize        int
	MaskTokenID      int32
	TargetLayerIDs   []int
	ConvKernelSize   int
	ConvGroupSize    int
	SelectorRank     int
	SelectorTopK     int
	RoPETheta        float64
	RMSNormEps       float32
	IsCausal         bool
	OutputMultiplier float32
}

// Qwen4DFlashMatrix stores a dense projection matrix in raw BF16
// (row-major [Rows, Cols]), group-64 Q4, or Blackwell NVFP4 format.
type Qwen4DFlashMatrix struct {
	Rows, Cols int
	BF16       []byte
	Q4         Q4Projection
	NVFP4      NVFP4Projection
}

// IsQ4 reports whether the matrix uses Q4 quantized storage.
func (m Qwen4DFlashMatrix) IsQ4() bool {
	return len(m.Q4.Codes) > 0
}

// IsNVFP4 reports whether the matrix uses Blackwell NVFP4 storage.
func (m Qwen4DFlashMatrix) IsNVFP4() bool {
	return len(m.NVFP4.Codes) > 0
}

// Qwen4DFlashLayerWeights stores the weights of one DFlash2 decoder layer.
type Qwen4DFlashLayerWeights struct {
	InputNorm    []float32 // [HiddenSize]
	PostAttnNorm []float32 // [HiddenSize]
	QNorm        []float32 // [HeadDim]
	KNorm        []float32 // [HeadDim]

	// Two-tap grouped dynamic convolutions wrapping self-attention and MLP.
	// BaseKernel is flat [2 * ConvKernelSize * HiddenSize] laid out as [side(0=in,1=out), tap, channel].
	// KernelProj is [2 * ConvKernelSize * (HiddenSize/ConvGroupSize), HiddenSize] BF16.
	AttnConvBase []float32
	AttnConvProj Qwen4DFlashMatrix
	MLPConvBase  []float32
	MLPConvProj  Qwen4DFlashMatrix

	QProj    Qwen4DFlashMatrix // [NumHeads*HeadDim, HiddenSize]
	KProj    Qwen4DFlashMatrix // [NumKVHeads*HeadDim, HiddenSize]
	VProj    Qwen4DFlashMatrix // [NumKVHeads*HeadDim, HiddenSize]
	OProj    Qwen4DFlashMatrix // [HiddenSize, NumHeads*HeadDim]
	GateProj Qwen4DFlashMatrix // [IntermediateSize, HiddenSize]
	UpProj   Qwen4DFlashMatrix // [IntermediateSize, HiddenSize]
	DownProj Qwen4DFlashMatrix // [HiddenSize, IntermediateSize]
}

// Qwen4DFlashWeights holds all device-resident weights for a DFlash2 drafter.
// The low-rank candidate path selector codebooks live on host memory (via the
// runtime selector) because only ~119 rows are gathered per draft round.
type Qwen4DFlashWeights struct {
	Config             Qwen4DFlashConfig
	FC                 Qwen4DFlashMatrix // [HiddenSize, len(TargetLayerIDs)*HiddenSize]
	HiddenNorm         []float32         // [HiddenSize]
	FinalNorm          []float32         // [HiddenSize]
	SelectorHiddenProj Qwen4DFlashMatrix // optional [SelectorRank, HiddenSize] BF16 for GPU-side projection
	Layers             []Qwen4DFlashLayerWeights
}

// Qwen4DFlashExecutor loads a DFlash2 draft model onto a resident Qwen4 GPU backend.
type Qwen4DFlashExecutor interface {
	LoadQwen4DFlash(weights Qwen4DFlashWeights) error
}

// Qwen4DFlashSession maintains a sliding-window DFlash2 context KV ring buffer
// aligned with the parent target decode session and drafts blocks in parallel.
type Qwen4DFlashSession interface {
	StartResidentDFlash() (bool, error)
	// DraftResidentDFlash runs a parallel block forward pass for [anchor, MASK*count]
	// at the session's current target position, returning top-K candidate token IDs
	// [count*topK], unary logits [count*topK], and final draft hidden states
	// [count*hidden] for the proposal slots 1..count.
	DraftResidentDFlash(anchorEmbed, maskEmbed []float32, count int) (candIDs []int32, candLogits []float32, predHidden []float32, err error)
}

// Qwen4DFlashShortVocabExecutor enables a compact packed VocabHead subset
// dedicated exclusively to DFlash2 draft readout (keeping the target VocabHead
// 100% lossless over the full vocabulary).
type Qwen4DFlashShortVocabExecutor interface {
	EnableDFlashShortVocab(rowIDs []int32) error
}

// Qwen4DFlashGPUSelectorExecutor installs pinned/zero-copy predecessor and
// successor codebooks so DFlash2 candidate path selection runs completely on GPU.
type Qwen4DFlashGPUSelectorExecutor interface {
	LoadQwen4DFlashSelectorCodebooks(vocabSize, rank, topK int, outputMult float32, predBF16, succBF16 []byte) error
}

// Qwen4DFlashGPUSelectorSession runs DFlash2 forward + VocabHead top-K +
// transition selector + confidence early-exit inside one GPU graph and
// returns only the selected draft token IDs.
type Qwen4DFlashGPUSelectorSession interface {
	DraftResidentDFlashGreedy(anchorToken int32, anchorEmbed, maskEmbed []float32, count int, minCumProb float32) ([]int32, error)
}
