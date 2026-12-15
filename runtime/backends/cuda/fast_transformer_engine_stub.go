//go:build !linux || !cgo

package cuda

import "fmt"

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

// LogicalLayers returns the number of logical transformer steps executed per forward pass.
func (c FastTransformerConfig) LogicalLayers() int {
	if c.NumLayers <= 0 {
		return 0
	}
	if c.LoopPasses <= 1 || c.LoopStart < 0 || c.LoopStart >= c.LoopEnd || c.LoopEnd > c.NumLayers {
		return c.NumLayers
	}
	return c.LoopStart + (c.LoopEnd-c.LoopStart)*c.LoopPasses + (c.NumLayers - c.LoopEnd)
}

// LogicalLayerSchedule returns the physical layer index executed at each logical step.
func (c FastTransformerConfig) LogicalLayerSchedule() []int {
	if c.NumLayers <= 0 {
		return nil
	}
	if c.LoopPasses <= 1 || c.LoopStart < 0 || c.LoopStart >= c.LoopEnd || c.LoopEnd > c.NumLayers {
		sched := make([]int, c.NumLayers)
		for i := 0; i < c.NumLayers; i++ {
			sched[i] = i
		}
		return sched
	}
	sched := make([]int, 0, c.LogicalLayers())
	for l := 0; l < c.LoopStart; l++ {
		sched = append(sched, l)
	}
	for p := 0; p < c.LoopPasses; p++ {
		for l := c.LoopStart; l < c.LoopEnd; l++ {
			sched = append(sched, l)
		}
	}
	for l := c.LoopEnd; l < c.NumLayers; l++ {
		sched = append(sched, l)
	}
	return sched
}

// WindowForLayer returns the sliding attention window size for logical layer logicalIdx (0 = full global attention).
func (c FastTransformerConfig) WindowForLayer(logicalIdx int) int {
	if c.SlidingWindowSize <= 0 {
		return 0
	}
	if c.GlobalLayerStride > 0 && (logicalIdx+1)%c.GlobalLayerStride == 0 {
		return 0
	}
	return c.SlidingWindowSize
}

// FastTransformerStepResult reports metrics from one training step.
type FastTransformerStepResult struct {
	Loss        float32
	Step        int
	GraphReplay bool
}

// FastTransformerEngine stub for non-linux/non-cgo builds.
type FastTransformerEngine struct {
	cfg FastTransformerConfig
}

func NewFastTransformerEngine(cfg FastTransformerConfig) (*FastTransformerEngine, error) {
	return nil, fmt.Errorf("FastTransformerEngine requires linux && cgo with CUDA")
}

func (e *FastTransformerEngine) Close() {}

func (e *FastTransformerEngine) Config() FastTransformerConfig {
	if e == nil {
		return FastTransformerConfig{}
	}
	return e.cfg
}

func (e *FastTransformerEngine) TotalParams() int { return 0 }

func (e *FastTransformerEngine) SlabBytes() (int, int, int, int) { return 0, 0, 0, 0 }

func (e *FastTransformerEngine) PrefetchBatch(tokens, targets []int32, batchSize, seqLen int) error {
	return fmt.Errorf("FastTransformerEngine requires linux && cgo with CUDA")
}

func (e *FastTransformerEngine) TrainStep(tokens, targets []int32, batchSize, seqLen int) (FastTransformerStepResult, error) {
	return FastTransformerStepResult{}, fmt.Errorf("FastTransformerEngine requires linux && cgo with CUDA")
}

func (e *FastTransformerEngine) ComputeGradients(tokens, targets []int32, batchSize, seqLen int) (float32, error) {
	return 0, fmt.Errorf("FastTransformerEngine requires linux && cgo with CUDA")
}

func (e *FastTransformerEngine) ForwardHidden(tokens []int32, batchSize, seqLen int) ([]float32, error) {
	return nil, fmt.Errorf("FastTransformerEngine requires linux && cgo with CUDA")
}

func (e *FastTransformerEngine) ReadMasterParams() ([]float32, error) {
	return nil, fmt.Errorf("FastTransformerEngine requires linux && cgo with CUDA")
}

func (e *FastTransformerEngine) WriteMasterParams(params []float32) error {
	return fmt.Errorf("FastTransformerEngine requires linux && cgo with CUDA")
}

func (e *FastTransformerEngine) ReadGradSlab() ([]float32, error) {
	return nil, fmt.Errorf("FastTransformerEngine requires linux && cgo with CUDA")
}

func (e *FastTransformerEngine) ParamOffset(name string) (int, int, bool) {
	return 0, 0, false
}

func (e *FastTransformerEngine) SetLearningRate(lr float32) error {
	return fmt.Errorf("FastTransformerEngine requires linux && cgo with CUDA")
}

func (e *FastTransformerEngine) ZeroGrads() error {
	return fmt.Errorf("FastTransformerEngine requires linux && cgo with CUDA")
}

func (e *FastTransformerEngine) AccumulateGradients(tokens, targets []int32, batchSize, seqLen int) (float32, int, error) {
	return 0, 0, fmt.Errorf("FastTransformerEngine requires linux && cgo with CUDA")
}

func (e *FastTransformerEngine) AccumulateGradientsDistill(tokens, targets, teacherIDs []int32, teacherProbs []float32, topK int, distillAlpha float32, batchSize, seqLen int) (float32, int, error) {
	return 0, 0, fmt.Errorf("FastTransformerEngine requires linux && cgo with CUDA")
}

func (e *FastTransformerEngine) EvalLoss(tokens, targets []int32, batchSize, seqLen int) (float32, int, error) {
	return 0, 0, fmt.Errorf("FastTransformerEngine requires linux && cgo with CUDA")
}

func (e *FastTransformerEngine) SetDocIDs(docIDs []int32, batchSize, seqLen int) error {
	return fmt.Errorf("FastTransformerEngine requires linux && cgo with CUDA")
}

func (e *FastTransformerEngine) StepOptimizer(gradScale float32) (int, error) {
	return 0, fmt.Errorf("FastTransformerEngine requires linux && cgo with CUDA")
}

func (e *FastTransformerEngine) ExportWeightsF32() (map[string][]float32, error) {
	return nil, fmt.Errorf("FastTransformerEngine requires linux && cgo with CUDA")
}

func (e *FastTransformerEngine) LoadWeightsF32(weights map[string][]float32) error {
	return fmt.Errorf("FastTransformerEngine requires linux && cgo with CUDA")
}

func (e *FastTransformerEngine) LoRAParams() int { return 0 }

func (e *FastTransformerEngine) ExportLoRAF32() (map[string][]float32, error) {
	return nil, fmt.Errorf("FastTransformerEngine requires linux && cgo with CUDA")
}

func (e *FastTransformerEngine) LoadLoRAF32(weights map[string][]float32) error {
	return fmt.Errorf("FastTransformerEngine requires linux && cgo with CUDA")
}

func (e *FastTransformerEngine) ResetLoRA(seed int64) error {
	return fmt.Errorf("FastTransformerEngine requires linux && cgo with CUDA")
}

func (e *FastTransformerEngine) ExportCheckpoint(path string) error {
	return fmt.Errorf("FastTransformerEngine requires linux && cgo with CUDA")
}

func (e *FastTransformerEngine) LoadCheckpoint(path string) error {
	return fmt.Errorf("FastTransformerEngine requires linux && cgo with CUDA")
}

func LoadFastTransformerCheckpointWeights(path string) (FastTransformerConfig, map[string][]float32, error) {
	return FastTransformerConfig{}, nil, fmt.Errorf("FastTransformerEngine requires linux && cgo with CUDA")
}
