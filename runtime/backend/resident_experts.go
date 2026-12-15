package backend

import "fmt"

// ExpertPacking identifies the on-disk and device layouts of routed weights.
type ExpertPacking string

const (
	ExpertQ4           ExpertPacking = "q4"
	ExpertTQ3          ExpertPacking = "tq3"
	RoutedTQ3GroupSize               = 128
)

func ParseExpertPacking(name string) (ExpertPacking, error) {
	switch packing := ExpertPacking(name); packing {
	case ExpertQ4, ExpertTQ3:
		return packing, nil
	default:
		return "", fmt.Errorf("unsupported expert packing %q, want q4 or tq3", name)
	}
}

func (p ExpertPacking) GroupSize() int {
	if p == ExpertTQ3 {
		return RoutedTQ3GroupSize
	}
	return RoutedQ4GroupSize
}

func (p ExpertPacking) MatrixBytes(rows, cols int) int {
	if p == ExpertTQ3 {
		return rows * (cols*3/8 + 4*(cols/RoutedTQ3GroupSize))
	}
	return Q4PageMatrixBytes(rows, cols)
}

type ExpertRoute struct {
	Expert int     `json:"expert"`
	Weight float32 `json:"weight"`
}

// ResidentExpertExecutor evaluates routes against device-resident layer banks.
type ResidentExpertExecutor interface {
	ForwardResident(layer int, dst, input []float32, routes []ExpertRoute) error
}

// Softcap configures SwiGLU activation caps.
type ResidentSoftcapExecutor interface {
	SetSoftcaps(gateSoftcap, upSoftcap float32) error
}

// MaxResidentExpertPrefillBlock bounds the temporary memory for resident prefill.
const MaxResidentExpertPrefillBlock = 1024

// ResidentExpertBlockExecutor evaluates token-major inputs and routes for one layer.
type ResidentExpertBlockExecutor interface {
	ResidentExpertExecutor
	ForwardResidentBlock(layer int, dst, input []float32, routes []ExpertRoute) error
}

// SharedExpertBF16Weights holds the little-endian checkpoint matrices for
// SwiGLU and the scalar gate that weights its output.
type SharedExpertBF16Weights struct {
	Gate, Up, Down, Score []byte
	Width                 int
}

// ResidentSharedExpertExecutor adds a shared expert to the resident layer's
// output. Once loaded, token and block forwards include that expert.
type ResidentSharedExpertExecutor interface {
	ResidentExpertExecutor
	LoadSharedExpertBF16(layer int, weights SharedExpertBF16Weights) error
}

// ResidentSharedExpertQ4Executor loads Q4_0 quantized shared expert weights for
// reduced HBM bandwidth during decode and speculative verification.
type ResidentSharedExpertQ4Executor interface {
	ResidentSharedExpertExecutor
	LoadSharedExpertQ4(layer int, weights SharedExpertQ4Weights) error
}

// ResidentSharedExpertNVFP4Executor loads Blackwell NVFP4 quantized shared
// expert weights for native mxf4nvf4 execution.
type ResidentSharedExpertNVFP4Executor interface {
	ResidentSharedExpertExecutor
	LoadSharedExpertNVFP4(layer int, weights SharedExpertNVFP4Weights) error
}

// ResidentRouterPrefillExecutor projects the router on the device and supplies
// the scores to the caller's canonical expert selection before executing MoE.
type ResidentRouterPrefillExecutor interface {
	ResidentExpertBlockExecutor
	LoadPrefillRouterBF16(layer int, weights []byte) error
	ForwardResidentBlockWithRouter(layer int, dst, input []float32, selectRoutes func([]float32) ([]ExpertRoute, error)) error
}

// ExpertBankReader returns a whole prepared matrix bank for a single upload.
type ExpertBankReader func(layer int, down bool) ([]byte, error)
