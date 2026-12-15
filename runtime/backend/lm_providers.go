package backend

import (
	"fmt"
	"sync"
)

// FastTransformerConfig configures a unified encoder/decoder transformer engine.
type FastTransformerConfig struct {
	VocabSize               int
	MaxSeqLen               int
	MaxBatchSize            int
	ModelDim                int
	FFNDim                  int
	NumLayers               int
	NumQHeads               int
	NumKVHeads              int
	Causal                  bool
	UseRMSNorm              bool
	UseSwiGLU               bool
	UseBF16                 bool
	ActivationCheckpointing bool
	UseCUDAGraph            bool
	TieEmbeddings           bool
	NormEps                 float32
	RoPEBase                float32
	RoPEScale               float32
	LearningRate            float32
	WeightDecay             float32
	Beta1                   float32
	Beta2                   float32
	AdamEps                 float32
	MaxGradNorm             float32
	VocabChunkSize          int
	LoopStart               int
	LoopEnd                 int
	LoopPasses              int
	SlidingWindowSize       int
	GlobalLayerStride       int
	FinalLogitSoftcap       float32
	UseQKNorm               bool
	UseQ4Base               bool
	Q4GroupSize             int
	EmbeddingOnly           bool
	QATBits                 int
	QATGroupSize            int
	UseDocMask              bool
	LoRARank                int
	LoRAAlpha               float32
	LoRATargets             string
}

// FastQ4Weight holds row-major group-quantized Q4 weights for frozen-base QLoRA training.
type FastQ4Weight struct {
	Rows      int
	Cols      int
	GroupSize int
	Q4        []byte
	Scales    []float32
}

// FastTransformerQLoRAEngine is optionally implemented by FastTransformerEngine implementations
// that support frozen Q4 base weights and hidden-state backward passes (GradCache).
type FastTransformerQLoRAEngine interface {
	LoadWeightsQ4(q4Weights map[string]FastQ4Weight, normsF32 map[string][]float32) error
	BackwardFromHidden(dFinalNormOut []float32, batchSize, seqLen int, zeroGrads bool) error
}

// FastTransformerStepResult reports metrics from one training step.
type FastTransformerStepResult struct {
	Loss        float32
	Step        int
	GraphReplay bool
}

// FastTransformerEngine defines the backend-agnostic interface implemented by CUDA FastTransformerEngine.
type FastTransformerEngine interface {
	Close()
	TotalParams() int
	SlabBytes() (int, int, int, int)
	PrefetchBatch(tokens, targets []int32, batchSize, seqLen int) error
	TrainStep(tokens, targets []int32, batchSize, seqLen int) (FastTransformerStepResult, error)
	ComputeGradients(tokens, targets []int32, batchSize, seqLen int) (float32, error)
	ForwardHidden(tokens []int32, batchSize, seqLen int) ([]float32, error)
	SetLearningRate(lr float32) error
	ZeroGrads() error
	AccumulateGradients(tokens, targets []int32, batchSize, seqLen int) (float32, int, error)
	AccumulateGradientsDistill(tokens, targets, teacherIDs []int32, teacherProbs []float32, topK int, distillAlpha float32, batchSize, seqLen int) (float32, int, error)
	EvalLoss(tokens, targets []int32, batchSize, seqLen int) (float32, int, error)
	SetDocIDs(docIDs []int32, batchSize, seqLen int) error
	StepOptimizer(gradScale float32) (int, error)
	ExportWeightsF32() (map[string][]float32, error)
	LoadWeightsF32(weights map[string][]float32) error
	ExportCheckpoint(path string) error
	LoadCheckpoint(path string) error
	LoRAParams() int
	ExportLoRAF32() (map[string][]float32, error)
	LoadLoRAF32(weights map[string][]float32) error
	ResetLoRA(seed int64) error
}

// FastEmbedderTrainConfig configures a native CUDA contrastive/Matryoshka embedder trainer.
type FastEmbedderTrainConfig struct {
	VocabSize               int
	MaxSeqLen               int
	MaxBatchSize            int
	ModelDim                int
	FFNDim                  int
	NumLayers               int
	NumHeads                int
	NumKVHeads              int
	UseBF16                 bool
	UseRMSNorm              bool
	UseSwiGLU               bool
	ActivationCheckpointing bool
	NormEps                 float32
	RoPEBase                float32
	Pooling                 string
	Temperature             float32
	MatryoshkaDims          []int
	MatryoshkaWeights       []float32
	MarginMSEWeight         float32
	TurboQuantNoiseBits     int
	TurboQuantSeed          int64
	LearningRate            float32
	Beta1                   float32
	Beta2                   float32
	Epsilon                 float32
	WeightDecay             float32
	GradClip                float32
	InitSeed                int64
}

// FastEmbedderStepMetrics reports losses, cosine margins, and throughput counters from one contrastive step.
type FastEmbedderStepMetrics struct {
	Loss            float32
	ContrastiveLoss float32
	MarginMSELoss   float32
	MeanPosCosine   float32
	MeanNegCosine   float32
	DimLosses       []float32
	DimPosCosines   []float32
	DimNegCosines   []float32
	Step            int
	TokensProcessed int
	PairsProcessed  int
}

// FastEmbedderTrainer defines the backend-agnostic interface implemented by CUDA FastEmbedderTrainer.
type FastEmbedderTrainer interface {
	TotalParams() int
	SlabBytes() (int, int, int, int)
	StepContrastive(queryTokens, queryMasks, posTokens, posMasks []int32, batchSize, seqLen int, teacherMargins []float32) (FastEmbedderStepMetrics, error)
	ComputeGradientsContrastive(queryTokens, queryMasks, posTokens, posMasks []int32, batchSize, seqLen int, teacherMargins []float32) (FastEmbedderStepMetrics, error)
	EncodeBatch(tokens, masks []int32, batchSize, seqLen int) ([]float32, error)
	ExportWeightsF32() (map[string][]float32, error)
	LoadWeightsF32(weights map[string][]float32) error
	Close() error
}

// FastDecoderConfig configures GPU inference for Llama / Qwen2 / Qwen3 / Looped-SWA decoders.
type FastDecoderConfig struct {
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
	TieWordEmbeddings     bool
	LoopStart             int
	LoopEnd               int
	LoopPasses            int
	SlidingWindowSize     int
	GlobalLayerStride     int
	FinalLogitSoftcap     float64
}

// FastDecoderLinearWeight holds host weight data in f32, q8, or q4 format for a [Rows, Cols] matrix.
type FastDecoderLinearWeight struct {
	Rows      int
	Cols      int
	Format    string
	GroupSize int
	F32       []float32
	Q8        []int8
	Q4        []byte
	Scales    []float32
}

// FastDecoderLayerWeights holds host weight data for one physical decoder layer.
type FastDecoderLayerWeights struct {
	InputLayernorm         []float32
	QProj                  FastDecoderLinearWeight
	QBias                  []float32
	KProj                  FastDecoderLinearWeight
	KBias                  []float32
	VProj                  FastDecoderLinearWeight
	VBias                  []float32
	OProj                  FastDecoderLinearWeight
	OBias                  []float32
	QNorm                  []float32
	KNorm                  []float32
	PostAttentionLayernorm []float32
	GateProj               FastDecoderLinearWeight
	UpProj                 FastDecoderLinearWeight
	DownProj               FastDecoderLinearWeight
}

// FastDecoderKVCache defines GPU-resident KV cache operations for causal/looped decoder inference.
type FastDecoderKVCache interface {
	Reset()
	Close()
	StorageBytes() uint64
	SeqLen(layer int) int
	UploadLayerKV(layer int, keys, values []float32, seqLen int) error
}

// FastDecoderLoRAMatrix holds host LoRA low-rank matrices A [Rank, InDim] and B [OutDim, Rank].
type FastDecoderLoRAMatrix struct {
	Rank   int
	InDim  int
	OutDim int
	A      []float32 // [Rank, InDim] row-major
	B      []float32 // [OutDim, Rank] row-major
}

// FastDecoderLoRALayer holds optional LoRA projection updates for one physical decoder layer.
type FastDecoderLoRALayer struct {
	QProj, KProj, VProj, OProj *FastDecoderLoRAMatrix
	GateProj, UpProj, DownProj *FastDecoderLoRAMatrix
}

// FastDecoderLoRAAdapter holds a named LoRA adapter with effective scale across physical layers.
type FastDecoderLoRAAdapter struct {
	ID     string
	Scale  float32 // caller passes weight * (alpha / float32(rank))
	Layers []FastDecoderLoRALayer
}

// FastDecoderCUDA defines the GPU causal decoder inference engine interface.
type FastDecoderCUDA interface {
	Close()
	WeightVRAMBytes() uint64
	NewKVCache(maxSeqLen int) (FastDecoderKVCache, error)
	Forward(tokens []int32, cache FastDecoderKVCache) ([]float32, error)
	ForwardInto(tokens []int32, cache FastDecoderKVCache, dst []float32) ([]float32, error)
	SetLogitRowRange(start, count int) error
	SetLoRA(adapters []FastDecoderLoRAAdapter) error
	ClearLoRA()
	LoRAVRAMBytes() uint64
}

var (
	lmProvidersMu          sync.RWMutex
	fastTransformerNewFn   func(FastTransformerConfig) (FastTransformerEngine, error)
	fastTransformerCkptFn  func(string) (FastTransformerConfig, map[string][]float32, error)
	fastEmbedderNewFn      func(FastEmbedderTrainConfig) (FastEmbedderTrainer, error)
	fastDecoderNewFn       func(FastDecoderConfig, FastDecoderLinearWeight, []FastDecoderLayerWeights, []float32, FastDecoderLinearWeight) (FastDecoderCUDA, error)
)

// RegisterFastTransformerProvider registers the CUDA FastTransformerEngine constructor and checkpoint loader.
func RegisterFastTransformerProvider(
	newFn func(FastTransformerConfig) (FastTransformerEngine, error),
	loadCkptFn func(string) (FastTransformerConfig, map[string][]float32, error),
) {
	lmProvidersMu.Lock()
	defer lmProvidersMu.Unlock()
	fastTransformerNewFn = newFn
	fastTransformerCkptFn = loadCkptFn
}

// NewFastTransformerEngine constructs a registered GPU FastTransformerEngine.
func NewFastTransformerEngine(cfg FastTransformerConfig) (FastTransformerEngine, error) {
	lmProvidersMu.RLock()
	fn := fastTransformerNewFn
	lmProvidersMu.RUnlock()
	if fn == nil {
		return nil, fmt.Errorf("FastTransformerEngine provider not registered (requires linux && cgo with runtime/backends/cuda)")
	}
	return fn(cfg)
}

// LoadFastTransformerCheckpointWeights loads named weights and config from a FastTransformer checkpoint file.
func LoadFastTransformerCheckpointWeights(path string) (FastTransformerConfig, map[string][]float32, error) {
	lmProvidersMu.RLock()
	fn := fastTransformerCkptFn
	lmProvidersMu.RUnlock()
	if fn == nil {
		return FastTransformerConfig{}, nil, fmt.Errorf("FastTransformerEngine provider not registered (requires linux && cgo with runtime/backends/cuda)")
	}
	return fn(path)
}

// RegisterFastEmbedderProvider registers the CUDA FastEmbedderTrainer constructor.
func RegisterFastEmbedderProvider(newFn func(FastEmbedderTrainConfig) (FastEmbedderTrainer, error)) {
	lmProvidersMu.Lock()
	defer lmProvidersMu.Unlock()
	fastEmbedderNewFn = newFn
}

// NewFastEmbedderTrainer constructs a registered GPU FastEmbedderTrainer.
func NewFastEmbedderTrainer(cfg FastEmbedderTrainConfig) (FastEmbedderTrainer, error) {
	lmProvidersMu.RLock()
	fn := fastEmbedderNewFn
	lmProvidersMu.RUnlock()
	if fn == nil {
		return nil, fmt.Errorf("FastEmbedderTrainer provider not registered (requires linux && cgo with runtime/backends/cuda)")
	}
	return fn(cfg)
}

// RegisterFastDecoderProvider registers the CUDA FastDecoderCUDA constructor.
func RegisterFastDecoderProvider(
	newFn func(FastDecoderConfig, FastDecoderLinearWeight, []FastDecoderLayerWeights, []float32, FastDecoderLinearWeight) (FastDecoderCUDA, error),
) {
	lmProvidersMu.Lock()
	defer lmProvidersMu.Unlock()
	fastDecoderNewFn = newFn
}

// NewFastDecoderCUDA constructs a registered GPU FastDecoderCUDA engine.
func NewFastDecoderCUDA(
	cfg FastDecoderConfig,
	embedTokens FastDecoderLinearWeight,
	layers []FastDecoderLayerWeights,
	finalNorm []float32,
	lmHead FastDecoderLinearWeight,
) (FastDecoderCUDA, error) {
	lmProvidersMu.RLock()
	fn := fastDecoderNewFn
	lmProvidersMu.RUnlock()
	if fn == nil {
		return nil, fmt.Errorf("FastDecoderCUDA provider not registered (requires linux && cgo with runtime/backends/cuda)")
	}
	return fn(cfg, embedTokens, layers, finalNorm, lmHead)
}
