//go:build !linux || !cgo

package cuda

import "fmt"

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

// FastEmbedderTrainer stub for non-linux/non-cgo builds.
type FastEmbedderTrainer struct {
	cfg FastEmbedderTrainConfig
}

func NewFastEmbedderTrainer(cfg FastEmbedderTrainConfig) (*FastEmbedderTrainer, error) {
	return nil, fmt.Errorf("FastEmbedderTrainer requires linux && cgo with CUDA")
}

func (t *FastEmbedderTrainer) Config() FastEmbedderTrainConfig {
	if t == nil {
		return FastEmbedderTrainConfig{}
	}
	return t.cfg
}

func (t *FastEmbedderTrainer) TotalParams() int { return 0 }

func (t *FastEmbedderTrainer) SlabBytes() (int, int, int, int) { return 0, 0, 0, 0 }

func (t *FastEmbedderTrainer) ParamOffset(name string) (int, int, bool) { return 0, 0, false }

func (t *FastEmbedderTrainer) ReadMasterParams() ([]float32, error) {
	return nil, fmt.Errorf("FastEmbedderTrainer requires linux && cgo with CUDA")
}

func (t *FastEmbedderTrainer) WriteMasterParams(params []float32) error {
	return fmt.Errorf("FastEmbedderTrainer requires linux && cgo with CUDA")
}

func (t *FastEmbedderTrainer) ReadGradSlab() ([]float32, error) {
	return nil, fmt.Errorf("FastEmbedderTrainer requires linux && cgo with CUDA")
}

func (t *FastEmbedderTrainer) StepContrastive(queryTokens, queryMasks, posTokens, posMasks []int32, batchSize, seqLen int, teacherMargins []float32) (FastEmbedderStepMetrics, error) {
	return FastEmbedderStepMetrics{}, fmt.Errorf("FastEmbedderTrainer requires linux && cgo with CUDA")
}

func (t *FastEmbedderTrainer) ComputeGradientsContrastive(queryTokens, queryMasks, posTokens, posMasks []int32, batchSize, seqLen int, teacherMargins []float32) (FastEmbedderStepMetrics, error) {
	return FastEmbedderStepMetrics{}, fmt.Errorf("FastEmbedderTrainer requires linux && cgo with CUDA")
}

func (t *FastEmbedderTrainer) EncodeBatch(tokens, masks []int32, batchSize, seqLen int) ([]float32, error) {
	return nil, fmt.Errorf("FastEmbedderTrainer requires linux && cgo with CUDA")
}

func (t *FastEmbedderTrainer) ExportWeightsF32() (map[string][]float32, error) {
	return nil, fmt.Errorf("FastEmbedderTrainer requires linux && cgo with CUDA")
}

func (t *FastEmbedderTrainer) LoadWeightsF32(weights map[string][]float32) error {
	return fmt.Errorf("FastEmbedderTrainer requires linux && cgo with CUDA")
}

func (t *FastEmbedderTrainer) Close() error { return nil }
