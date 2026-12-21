//go:build !linux || !cgo

package cuda

import "fmt"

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

func (c FastDecoderConfig) LogicalLayers() int {
	if c.LoopPasses <= 1 || c.LoopEnd <= c.LoopStart || c.LoopStart < 0 || c.LoopEnd > c.NumHiddenLayers {
		return c.NumHiddenLayers
	}
	return c.LoopStart + (c.LoopEnd-c.LoopStart)*c.LoopPasses + (c.NumHiddenLayers - c.LoopEnd)
}

func (c FastDecoderConfig) LogicalPhysicalLayer(logicalIdx int) int {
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

func (c FastDecoderConfig) WindowForLayer(logicalIdx int) int {
	if c.SlidingWindowSize <= 0 {
		return 0
	}
	if c.GlobalLayerStride > 0 && (logicalIdx+1)%c.GlobalLayerStride == 0 {
		return 0
	}
	return c.SlidingWindowSize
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

// FastDecoderLoRAMatrix holds host LoRA low-rank matrices A [Rank, InDim] and B [OutDim, Rank].
type FastDecoderLoRAMatrix struct {
	Rank      int
	InDim     int
	OutDim    int
	Format    string
	GroupSize int
	A         []float32 // [Rank, InDim] row-major
	B         []float32 // [OutDim, Rank] row-major
	AQ4       []byte
	AScales   []float32
	BQ4       []byte
	BScales   []float32
}

// FastDecoderLoRALayer holds optional LoRA projection updates for one physical decoder layer.
type FastDecoderLoRALayer struct {
	QProj, KProj, VProj, OProj *FastDecoderLoRAMatrix
	GateProj, UpProj, DownProj *FastDecoderLoRAMatrix
}

// FastDecoderLoRAAdapter holds a named LoRA adapter with effective scale across physical layers.
type FastDecoderLoRAAdapter struct {
	ID     string
	Scale  float32
	Layers []FastDecoderLoRALayer
}

// FastDecoderKVSnapshot stub for non-linux/non-cgo builds.
type FastDecoderKVSnapshot struct{}

func (s *FastDecoderKVSnapshot) StorageBytes() uint64 { return 0 }
func (s *FastDecoderKVSnapshot) Close() error         { return nil }

// FastDecoderKVCache stub for non-linux/non-cgo builds.
type FastDecoderKVCache struct{}

func (c *FastDecoderKVCache) Reset()               {}
func (c *FastDecoderKVCache) Close()               {}
func (c *FastDecoderKVCache) StorageBytes() uint64 { return 0 }
func (c *FastDecoderKVCache) SeqLen(layer int) int { return 0 }
func (c *FastDecoderKVCache) SnapshotCompact() (*FastDecoderKVSnapshot, error) {
	return nil, fmt.Errorf("FastDecoderCUDA requires linux && cgo with CUDA")
}
func (c *FastDecoderKVCache) RestoreCompact(snap *FastDecoderKVSnapshot) error {
	return fmt.Errorf("FastDecoderCUDA requires linux && cgo with CUDA")
}
func (c *FastDecoderKVCache) Clone() (*FastDecoderKVCache, error) {
	return nil, fmt.Errorf("FastDecoderCUDA requires linux && cgo with CUDA")
}
func (c *FastDecoderKVCache) UploadLayerKV(layer int, keys, values []float32, seqLen int) error {
	return fmt.Errorf("FastDecoderCUDA requires linux && cgo with CUDA")
}
func (c *FastDecoderKVCache) EnableTurboQuant(bits int, seed int64, layerWindows []int) error {
	return fmt.Errorf("FastDecoderCUDA requires linux && cgo with CUDA")
}
func (c *FastDecoderKVCache) SetParentLoRAQuantized(
	ids []string,
	scales []float32,
	numLayers int,
	ranks, inDims, outDims []int,
	formats []string,
	groupSizes []int,
	aF32 [][]float32,
	aQ4 [][]byte,
	aScales [][]float32,
	bF32 [][]float32,
	bQ4 [][]byte,
	bScales [][]float32,
) error {
	return fmt.Errorf("FastDecoderCUDA requires linux && cgo with CUDA")
}

// FastDecoderCUDA stub for non-linux/non-cgo builds.
type FastDecoderCUDA struct{}

func NewFastDecoderCUDA(
	cfg FastDecoderConfig,
	embedTokens FastDecoderLinearWeight,
	layers []FastDecoderLayerWeights,
	finalNorm []float32,
	lmHead FastDecoderLinearWeight,
) (*FastDecoderCUDA, error) {
	return nil, fmt.Errorf("FastDecoderCUDA requires linux && cgo with CUDA")
}

func (d *FastDecoderCUDA) Close()                  {}
func (d *FastDecoderCUDA) WeightVRAMBytes() uint64 { return 0 }

func (d *FastDecoderCUDA) NewKVCache(maxSeqLen int) (*FastDecoderKVCache, error) {
	return nil, fmt.Errorf("FastDecoderCUDA requires linux && cgo with CUDA")
}

func (d *FastDecoderCUDA) Forward(tokens []int32, cache *FastDecoderKVCache) ([]float32, error) {
	return nil, fmt.Errorf("FastDecoderCUDA requires linux && cgo with CUDA")
}

func (d *FastDecoderCUDA) ForwardInto(tokens []int32, cache *FastDecoderKVCache, dst []float32) ([]float32, error) {
	return nil, fmt.Errorf("FastDecoderCUDA requires linux && cgo with CUDA")
}

func (d *FastDecoderCUDA) SetLogitRowRange(start, count int) error {
	return fmt.Errorf("FastDecoderCUDA requires linux && cgo with CUDA")
}

func (d *FastDecoderCUDA) ForwardLastHidden(tokens []int32, cache *FastDecoderKVCache) ([]float32, error) {
	return nil, fmt.Errorf("FastDecoderCUDA requires linux && cgo with CUDA")
}

func (d *FastDecoderCUDA) ForwardEmbeddings(embeds []float32, cache *FastDecoderKVCache, computeLogits bool) ([]float32, []float32, error) {
	return nil, nil, fmt.Errorf("FastDecoderCUDA requires linux && cgo with CUDA")
}

func (d *FastDecoderCUDA) SetLoRA(adapters []FastDecoderLoRAAdapter) error {
	return fmt.Errorf("FastDecoderCUDA requires linux && cgo with CUDA")
}

func (d *FastDecoderCUDA) ClearLoRA() {}

func (d *FastDecoderCUDA) LoRAVRAMBytes() uint64 { return 0 }
