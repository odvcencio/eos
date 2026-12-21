package museglimmer

import (
	"fmt"
	"math"
)

// TPShardKind describes how a weight matrix is partitioned across Tensor Parallel ranks.
type TPShardKind int

const (
	TPColumnParallel TPShardKind = iota
	TPRowParallel
	TPReplicated
)

// String returns a human-readable label for k.
func (k TPShardKind) String() string {
	switch k {
	case TPColumnParallel:
		return "column_parallel"
	case TPRowParallel:
		return "row_parallel"
	case TPReplicated:
		return "replicated"
	default:
		return fmt.Sprintf("TPShardKind(%d)", int(k))
	}
}

// TPShardPlan captures Megatron-style Tensor Parallel bounds for a single rank.
// Column-parallel projections (Q, K, V, Gate, MLPGate, MLPUp) split output rows.
// Row-parallel projections (O, MLPDown) split input columns and require an AllReduce.
// When NumKeyValueHeads is not divisible by WorldSize, K and V are cleanly replicated.
type TPShardPlan struct {
	Rank         int
	WorldSize    int
	QHeadStart   int
	QHeadCount   int
	KVHeadStart  int
	KVHeadCount  int
	KVReplicated bool
	InterStart   int
	InterCount   int
	HiddenSize   int
	HeadDim      int

	QRows, QCols             int
	KRows, KCols             int
	VRows, VCols             int
	GateRows, GateCols       int
	ORows, OCols             int
	MLPGateRows, MLPGateCols int
	MLPUpRows, MLPUpCols     int
	MLPDownRows, MLPDownCols int
}

// PlanTPShards validates model geometry and returns Megatron Column+Row TP shard plans
// for ranks [0..worldSize-1].
func PlanTPShards(cfg Config, worldSize int) ([]TPShardPlan, error) {
	tc := cfg.TextConfig
	if worldSize < 1 {
		return nil, fmt.Errorf("PlanTPShards: worldSize must be >= 1, got %d", worldSize)
	}
	if tc.HiddenSize <= 0 || tc.HiddenSize%16 != 0 {
		return nil, fmt.Errorf("PlanTPShards: hidden size %d must be > 0 and divisible by 16", tc.HiddenSize)
	}
	if tc.HeadDim <= 0 {
		return nil, fmt.Errorf("PlanTPShards: head dim %d must be > 0", tc.HeadDim)
	}
	if tc.NumAttentionHeads <= 0 || tc.NumAttentionHeads%worldSize != 0 {
		return nil, fmt.Errorf("PlanTPShards: num attention heads %d not divisible by worldSize %d", tc.NumAttentionHeads, worldSize)
	}
	if tc.NumKeyValueHeads <= 0 {
		return nil, fmt.Errorf("PlanTPShards: num KV heads %d must be > 0", tc.NumKeyValueHeads)
	}
	if tc.NumAttentionHeads%tc.NumKeyValueHeads != 0 {
		return nil, fmt.Errorf("PlanTPShards: num attention heads %d not divisible by num KV heads %d", tc.NumAttentionHeads, tc.NumKeyValueHeads)
	}
	if tc.IntermediateSize <= 0 || tc.IntermediateSize%worldSize != 0 {
		return nil, fmt.Errorf("PlanTPShards: intermediate size %d not divisible by worldSize %d", tc.IntermediateSize, worldSize)
	}

	qPerRank := tc.NumAttentionHeads / worldSize
	interPerRank := tc.IntermediateSize / worldSize
	qShardDim := qPerRank * tc.HeadDim
	if qShardDim%16 != 0 {
		return nil, fmt.Errorf("PlanTPShards: sharded Q dim %d (%d heads * %d) must be divisible by 16 for NVFP4", qShardDim, qPerRank, tc.HeadDim)
	}
	if interPerRank%16 != 0 {
		return nil, fmt.Errorf("PlanTPShards: sharded intermediate dim %d must be divisible by 16 for NVFP4", interPerRank)
	}

	kvReplicated := tc.NumKeyValueHeads%worldSize != 0
	kvPerRank := tc.NumKeyValueHeads
	if !kvReplicated {
		kvPerRank = tc.NumKeyValueHeads / worldSize
	}
	kvShardDim := kvPerRank * tc.HeadDim

	plans := make([]TPShardPlan, worldSize)
	for r := 0; r < worldSize; r++ {
		kvStart := 0
		if !kvReplicated {
			kvStart = r * kvPerRank
		}
		plans[r] = TPShardPlan{
			Rank:         r,
			WorldSize:    worldSize,
			QHeadStart:   r * qPerRank,
			QHeadCount:   qPerRank,
			KVHeadStart:  kvStart,
			KVHeadCount:  kvPerRank,
			KVReplicated: kvReplicated,
			InterStart:   r * interPerRank,
			InterCount:   interPerRank,
			HiddenSize:   tc.HiddenSize,
			HeadDim:      tc.HeadDim,

			QRows: qShardDim, QCols: tc.HiddenSize,
			KRows: kvShardDim, KCols: tc.HiddenSize,
			VRows: kvShardDim, VCols: tc.HiddenSize,
			GateRows: qShardDim, GateCols: tc.HiddenSize,
			ORows: tc.HiddenSize, OCols: qShardDim,
			MLPGateRows: interPerRank, MLPGateCols: tc.HiddenSize,
			MLPUpRows: interPerRank, MLPUpCols: tc.HiddenSize,
			MLPDownRows: tc.HiddenSize, MLPDownCols: interPerRank,
		}
	}
	return plans, nil
}

// PPStageRange describes a contiguous slice of transformer layers [StartLayer, EndLayer)
// owned by a Pipeline Parallel stage.
type PPStageRange struct {
	Stage      int
	WorldSize  int
	StartLayer int // inclusive
	EndLayer   int // exclusive
	NumLayers  int
}

// PlanPPStages partitions numLayers into worldSize balanced contiguous stages.
// Remainder layers are distributed one per stage starting from stage 0.
func PlanPPStages(numLayers, worldSize int) ([]PPStageRange, error) {
	if numLayers < 1 {
		return nil, fmt.Errorf("PlanPPStages: numLayers must be >= 1, got %d", numLayers)
	}
	if worldSize < 1 {
		return nil, fmt.Errorf("PlanPPStages: worldSize must be >= 1, got %d", worldSize)
	}
	if worldSize > numLayers {
		return nil, fmt.Errorf("PlanPPStages: worldSize %d exceeds numLayers %d", worldSize, numLayers)
	}
	base := numLayers / worldSize
	rem := numLayers % worldSize
	stages := make([]PPStageRange, worldSize)
	cur := 0
	for s := 0; s < worldSize; s++ {
		n := base
		if s < rem {
			n++
		}
		stages[s] = PPStageRange{
			Stage:      s,
			WorldSize:  worldSize,
			StartLayer: cur,
			EndLayer:   cur + n,
			NumLayers:  n,
		}
		cur += n
	}
	return stages, nil
}

// NVFP4Tensor holds a packed NVFP4 matrix: row-major E2M1 nibbles (2 values/byte),
// UE4M3 block-16 scales (1 byte/16 values), and the scalar global tensor scale2.
type NVFP4Tensor struct {
	Codes  []byte
	Scales []byte
	Scale2 float32
	Rows   int
	Cols   int
}

func validateNVFP4Tensor(src NVFP4Tensor) error {
	if src.Rows <= 0 || src.Cols <= 0 || src.Cols%16 != 0 {
		return fmt.Errorf("invalid NVFP4 shape %dx%d (cols must be > 0 and multiple of 16)", src.Rows, src.Cols)
	}
	wantCodes := src.Rows * (src.Cols / 2)
	wantScales := src.Rows * (src.Cols / 16)
	if len(src.Codes) != wantCodes {
		return fmt.Errorf("invalid NVFP4 codes len %d, want %d", len(src.Codes), wantCodes)
	}
	if len(src.Scales) != wantScales {
		return fmt.Errorf("invalid NVFP4 scales len %d, want %d", len(src.Scales), wantScales)
	}
	if math.IsNaN(float64(src.Scale2)) || math.IsInf(float64(src.Scale2), 0) {
		return fmt.Errorf("invalid NVFP4 scale2 %v", src.Scale2)
	}
	return nil
}

// ShardNVFP4Rows extracts rows [rowStart, rowStart+rowCount) directly from packed
// E2M1 codes and UE4M3 block-16 scales without dequantizing, preserving Scale2.
func ShardNVFP4Rows(src NVFP4Tensor, rowStart, rowCount int) (NVFP4Tensor, error) {
	if err := validateNVFP4Tensor(src); err != nil {
		return NVFP4Tensor{}, fmt.Errorf("ShardNVFP4Rows: %w", err)
	}
	if rowStart < 0 || rowCount <= 0 || rowStart+rowCount > src.Rows {
		return NVFP4Tensor{}, fmt.Errorf("ShardNVFP4Rows: range [%d,%d) out of bounds [0,%d)", rowStart, rowStart+rowCount, src.Rows)
	}
	rowCodeBytes := src.Cols / 2
	rowScaleBytes := src.Cols / 16
	cStart := rowStart * rowCodeBytes
	cEnd := (rowStart + rowCount) * rowCodeBytes
	sStart := rowStart * rowScaleBytes
	sEnd := (rowStart + rowCount) * rowScaleBytes

	codes := make([]byte, cEnd-cStart)
	copy(codes, src.Codes[cStart:cEnd])
	scales := make([]byte, sEnd-sStart)
	copy(scales, src.Scales[sStart:sEnd])
	return NVFP4Tensor{
		Codes:  codes,
		Scales: scales,
		Scale2: src.Scale2,
		Rows:   rowCount,
		Cols:   src.Cols,
	}, nil
}

// ShardNVFP4Cols extracts columns [colStart, colStart+colCount) directly from packed
// E2M1 codes and UE4M3 block-16 scales without dequantizing, preserving Scale2.
// Both colStart and colCount must be multiples of 16 to align on NVFP4 block boundaries.
func ShardNVFP4Cols(src NVFP4Tensor, colStart, colCount int) (NVFP4Tensor, error) {
	if err := validateNVFP4Tensor(src); err != nil {
		return NVFP4Tensor{}, fmt.Errorf("ShardNVFP4Cols: %w", err)
	}
	if colStart < 0 || colCount <= 0 || colStart+colCount > src.Cols {
		return NVFP4Tensor{}, fmt.Errorf("ShardNVFP4Cols: range [%d,%d) out of bounds [0,%d)", colStart, colStart+colCount, src.Cols)
	}
	if colStart%16 != 0 || colCount%16 != 0 {
		return NVFP4Tensor{}, fmt.Errorf("ShardNVFP4Cols: colStart=%d and colCount=%d must be multiples of 16", colStart, colCount)
	}
	srcCodeRow := src.Cols / 2
	srcScaleRow := src.Cols / 16
	dstCodeRow := colCount / 2
	dstScaleRow := colCount / 16
	cOff := colStart / 2
	sOff := colStart / 16

	codes := make([]byte, src.Rows*dstCodeRow)
	scales := make([]byte, src.Rows*dstScaleRow)
	for r := 0; r < src.Rows; r++ {
		copy(codes[r*dstCodeRow:(r+1)*dstCodeRow], src.Codes[r*srcCodeRow+cOff:r*srcCodeRow+cOff+dstCodeRow])
		copy(scales[r*dstScaleRow:(r+1)*dstScaleRow], src.Scales[r*srcScaleRow+sOff:r*srcScaleRow+sOff+dstScaleRow])
	}
	return NVFP4Tensor{
		Codes:  codes,
		Scales: scales,
		Scale2: src.Scale2,
		Rows:   src.Rows,
		Cols:   colCount,
	}, nil
}

// DequantNVFP4CPU dequantizes a packed NVFP4Tensor to row-major float32 values.
func DequantNVFP4CPU(t NVFP4Tensor) ([]float32, error) {
	if err := validateNVFP4Tensor(t); err != nil {
		return nil, fmt.Errorf("DequantNVFP4CPU: %w", err)
	}
	out := make([]float32, t.Rows*t.Cols)
	for r := 0; r < t.Rows; r++ {
		for c := 0; c < t.Cols; c++ {
			idx := r*t.Cols + c
			packed := t.Codes[idx/2]
			var nib byte
			if idx%2 == 0 {
				nib = packed & 0x0f
			} else {
				nib = (packed >> 4) & 0x0f
			}
			sc := DecodeUE4M3(t.Scales[idx/16])
			out[idx] = DecodeFP4E2M1(nib) * sc * t.Scale2
		}
	}
	return out, nil
}
