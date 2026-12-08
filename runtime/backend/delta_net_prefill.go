package backend

// Q4Projection is a row-major group-64 projection with FP32 group scales.
type Q4Projection struct {
	Rows, Cols int
	Codes      []byte
	Scales     []float32
}

// DeltaNetPrefillWeights holds one layer's projections and recurrent parameters.
type DeltaNetPrefillWeights struct {
	QKV, Z, A, B, Output                                         Q4Projection
	Convolution, DecayLog, TimeBias, Norm                        []float32
	KeyHeads, ValueHeads, KeyWidth, ValueWidth, ConvolutionWidth int
	Epsilon                                                      float32
	SiLUOutputGate                                               bool
}

// DeltaNetPrefillExecutor advances a causal block and returns its updated host
// state for subsequent blocks, prompt reuse, and single-token decode. A failed
// call invalidates the sequence using those buffers.
type DeltaNetPrefillExecutor interface {
	LoadDeltaNetPrefillLayer(layer int, weights DeltaNetPrefillWeights) error
	ForwardDeltaNetPrefill(layer int, dst, input, convolution, recurrent []float32) error
}

type DeltaNetBoundary struct {
	Layer                  int
	Convolution, Recurrent []float32
}

// DeltaNetDecodeSession owns one sequence's device state until Close.
type DeltaNetDecodeSession interface {
	ForwardDeltaNetToken(layer int, dst, input []float32) error
	Close() error
}

type DeltaNetDecodeExecutor interface {
	StartDeltaNetDecode(state []DeltaNetBoundary) (DeltaNetDecodeSession, error)
}

// DeltaNetZeroDecodeExecutor starts a fresh sequence with device-zeroed state.
type DeltaNetZeroDecodeExecutor interface {
	StartZeroDeltaNetDecode(layers []int) (DeltaNetDecodeSession, error)
}

// DeltaNetLayerDecodeSession can prepare one layer's MoE input in one device
// call. A false result leaves the inputs and sequence state untouched.
type DeltaNetLayerDecodeSession interface {
	PrepareDeltaNetMoE(layer int, streams, mixed, injection []float32) (bool, error)
}
