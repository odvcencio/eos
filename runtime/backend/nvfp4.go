package backend

// NVFP4GroupSize is the hardware micro-block width (16 elements per UE4M3 scale)
// used by Blackwell sm_120a mxf4nvf4 block-scaled Tensor Cores.
const NVFP4GroupSize = 16

// NVFP4Projection holds a two-level block-16 FP4 E2M1 matrix ([Rows, Cols] row-major,
// Cols % 64 == 0). Codes pack 2 nibbles/byte (low nibble even col, high nibble odd col),
// Scales store 1 unsigned E4M3 (ue4m3) scale byte per 16 elements, and GlobalScale
// rescales the entire matrix.
type NVFP4Projection struct {
	Rows, Cols  int
	Codes       []byte
	Scales      []byte
	GlobalScale float32
}

// SharedExpertQ4Weights holds group-64 Q4 matrices for a quantized shared expert.
type SharedExpertQ4Weights struct {
	Gate, Up, Down Q4Projection
	Score          []byte // [Hidden] BF16 score vector
	Width          int
}

// SharedExpertNVFP4Weights holds Blackwell NVFP4 matrices for a quantized shared expert.
type SharedExpertNVFP4Weights struct {
	Gate, Up, Down NVFP4Projection
	Score          []byte // [Hidden] BF16 score vector
	Width          int
}
