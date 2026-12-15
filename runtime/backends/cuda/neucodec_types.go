package cuda

// NeuCodecProjectionWeights holds FP32 row-major weights for one NeuCodec linear or 1D conv layer.
type NeuCodecProjectionWeights struct {
	Weight, Bias  []float32
	In, Out, Taps int
}

// NeuCodecNormWeights holds FP32 scale and optional bias for one NeuCodec norm layer.
type NeuCodecNormWeights struct {
	Weight, Bias []float32
}

// NeuCodecResidualWeights holds one NeuCodec prior/post GroupNorm+Conv1D residual block.
type NeuCodecResidualWeights struct {
	Norm1, Norm2 NeuCodecNormWeights
	Conv1, Conv2 NeuCodecProjectionWeights
}

// NeuCodecBlockWeights holds one NeuCodec Transformer block.
type NeuCodecBlockWeights struct {
	AttNorm, FFNNorm   NeuCodecNormWeights
	QKV, Out, Up, Down NeuCodecProjectionWeights
}

// NeuCodecWeights holds all FP32 weights required to run NeuCodec on CUDA.
type NeuCodecWeights struct {
	Width, Heads, FFTSize, MaxCodes int
	FSQ, Expand, Embed, Spectrum    NeuCodecProjectionWeights
	Prior, Post                     [2]NeuCodecResidualWeights
	Blocks                          [12]NeuCodecBlockWeights
	FinalNorm                       NeuCodecNormWeights
}
