package backend

// RecurrentMoEDFlashConfig holds the runtime parameters of a DFlash2 block-diffusion
// speculative drafter (e.g., RadixArk/RecurrentMoE-35B-A3B-Dflash2).
type RecurrentMoEDFlashConfig struct {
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

// RecurrentMoEDFlashMatrix stores a dense projection matrix in raw BF16
// (row-major [Rows, Cols]), group-64 Q4, or Blackwell NVFP4 format.
type RecurrentMoEDFlashMatrix struct {
	Rows, Cols int
	BF16       []byte
	Q4         Q4Projection
	NVFP4      NVFP4Projection
}

// IsQ4 reports whether the matrix uses Q4 quantized storage.
func (m RecurrentMoEDFlashMatrix) IsQ4() bool {
	return len(m.Q4.Codes) > 0
}

// IsNVFP4 reports whether the matrix uses Blackwell NVFP4 storage.
func (m RecurrentMoEDFlashMatrix) IsNVFP4() bool {
	return len(m.NVFP4.Codes) > 0
}

// RecurrentMoEDFlashLayerWeights stores the weights of one DFlash2 decoder layer.
type RecurrentMoEDFlashLayerWeights struct {
	InputNorm    []float32 // [HiddenSize]
	PostAttnNorm []float32 // [HiddenSize]
	QNorm        []float32 // [HeadDim]
	KNorm        []float32 // [HeadDim]

	// Two-tap grouped dynamic convolutions wrapping self-attention and MLP.
	// BaseKernel is flat [2 * ConvKernelSize * HiddenSize] laid out as [side(0=in,1=out), tap, channel].
	// KernelProj is [2 * ConvKernelSize * (HiddenSize/ConvGroupSize), HiddenSize] BF16.
	AttnConvBase []float32
	AttnConvProj RecurrentMoEDFlashMatrix
	MLPConvBase  []float32
	MLPConvProj  RecurrentMoEDFlashMatrix

	QProj    RecurrentMoEDFlashMatrix // [NumHeads*HeadDim, HiddenSize]
	KProj    RecurrentMoEDFlashMatrix // [NumKVHeads*HeadDim, HiddenSize]
	VProj    RecurrentMoEDFlashMatrix // [NumKVHeads*HeadDim, HiddenSize]
	OProj    RecurrentMoEDFlashMatrix // [HiddenSize, NumHeads*HeadDim]
	GateProj RecurrentMoEDFlashMatrix // [IntermediateSize, HiddenSize]
	UpProj   RecurrentMoEDFlashMatrix // [IntermediateSize, HiddenSize]
	DownProj RecurrentMoEDFlashMatrix // [HiddenSize, IntermediateSize]
}

// RecurrentMoEDFlashWeights holds all device-resident weights for a DFlash2 drafter.
// The low-rank candidate path selector codebooks live on host memory (via the
// runtime selector) because only ~119 rows are gathered per draft round.
type RecurrentMoEDFlashWeights struct {
	Config             RecurrentMoEDFlashConfig
	FC                 RecurrentMoEDFlashMatrix // [HiddenSize, len(TargetLayerIDs)*HiddenSize]
	HiddenNorm         []float32         // [HiddenSize]
	FinalNorm          []float32         // [HiddenSize]
	SelectorHiddenProj RecurrentMoEDFlashMatrix // optional [SelectorRank, HiddenSize] BF16 for GPU-side projection
	Layers             []RecurrentMoEDFlashLayerWeights
}

// RecurrentMoEDFlashExecutor loads a DFlash2 draft model onto a resident RecurrentMoE GPU backend.
type RecurrentMoEDFlashExecutor interface {
	LoadRecurrentMoEDFlash(weights RecurrentMoEDFlashWeights) error
}

// RecurrentMoEDFlashSession maintains a sliding-window DFlash2 context KV ring buffer
// aligned with the parent target decode session and drafts blocks in parallel.
type RecurrentMoEDFlashSession interface {
	StartResidentDFlash() (bool, error)
	// DraftResidentDFlash runs a parallel block forward pass for [anchor, MASK*count]
	// at the session's current target position, returning top-K candidate token IDs
	// [count*topK], unary logits [count*topK], and final draft hidden states
	// [count*hidden] for the proposal slots 1..count.
	DraftResidentDFlash(anchorEmbed, maskEmbed []float32, count int) (candIDs []int32, candLogits []float32, predHidden []float32, err error)
}

// RecurrentMoEDFlashShortVocabExecutor enables a compact packed VocabHead subset
// dedicated exclusively to DFlash2 draft readout (keeping the target VocabHead
// 100% lossless over the full vocabulary).
type RecurrentMoEDFlashShortVocabExecutor interface {
	EnableDFlashShortVocab(rowIDs []int32) error
}

// RecurrentMoEDFlashGPUSelectorExecutor installs pinned/zero-copy predecessor and
// successor codebooks so DFlash2 candidate path selection runs completely on GPU.
type RecurrentMoEDFlashGPUSelectorExecutor interface {
	LoadRecurrentMoEDFlashSelectorCodebooks(vocabSize, rank, topK int, outputMult float32, predBF16, succBF16 []byte) error
}

// RecurrentMoEDFlashGPUSelectorSession runs DFlash2 forward + VocabHead top-K +
// transition selector + confidence early-exit inside one GPU graph and
// returns only the selected draft token IDs.
type RecurrentMoEDFlashGPUSelectorSession interface {
	DraftResidentDFlashGreedy(anchorToken int32, anchorEmbed, maskEmbed []float32, count int, minCumProb float32) ([]int32, error)
}
