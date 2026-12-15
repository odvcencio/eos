//go:build !linux || !cgo

package cuda

import "errors"

var errNeDOTrainUnavailable = errors.New("cuda nedo train: this build has no CUDA support (needs linux and cgo)")

// NeDOTrainEngine is the stub for builds without linux && cgo.
type NeDOTrainEngine struct{}

// NeDOTrainAvailable reports whether this build can create a NeDOTrainEngine.
func NeDOTrainAvailable() bool { return false }

// NewNeDOTrainEngine always fails in this build.
func NewNeDOTrainEngine(NeDOTrainConfig) (*NeDOTrainEngine, error) {
	return nil, errNeDOTrainUnavailable
}

func (e *NeDOTrainEngine) Name() string { return "eos-cuda" }
func (e *NeDOTrainEngine) Params() int  { return 0 }
func (e *NeDOTrainEngine) Close() error { return nil }

func (e *NeDOTrainEngine) SetWeights([][]float32) error { return errNeDOTrainUnavailable }

func (e *NeDOTrainEngine) SetDiagH([]float32) error { return errNeDOTrainUnavailable }

func (e *NeDOTrainEngine) Forward(features []float32, segStart, rowPtr, colIdx []int32, d, vSum []float32) error {
	return errNeDOTrainUnavailable
}

func (e *NeDOTrainEngine) Backward(gd, dVBar, grads []float32) error {
	return errNeDOTrainUnavailable
}
