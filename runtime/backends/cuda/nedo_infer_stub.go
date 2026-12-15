//go:build !((linux && (amd64 || arm64)) || (windows && amd64))

package cuda

import (
	"errors"

	"m31labs.dev/eos/runtime/nedo"
)

var errNeDOInference = errors.New("cuda nedo: inference requires Linux amd64 or arm64 with the NVIDIA driver")

type NeDOPredictor struct{}
type nedoIterations struct{}

func NewNeDOPredictor(*nedo.Weights, []uint32, []uint32) (*NeDOPredictor, error) {
	return nil, errNeDOInference
}
func (*NeDOPredictor) Check(*nedo.Weights, []uint32, []uint32) error { return errNeDOInference }
func (*NeDOPredictor) Predict([]float32, []float32, *nedo.HistoryState) (float32, error) {
	return 0, errNeDOInference
}
func (*NeDOPredictor) Forward([]float32, []float32, *nedo.HistoryState) (nedo.ForwardResult, error) {
	return nedo.ForwardResult{}, errNeDOInference
}
func (*NeDOPredictor) Close() error                               { return nil }
func (*NeDOPredictor) Device() string                             { return "" }
func (*NeDOSolver) recordElastic() error                          { return errNeDOInference }
func (*NeDOSolver) AddElasticGradients(*nedo.DeformableSim) error { return errNeDOInference }

func (*NeDOSolver) SolveAnalytical(*nedo.DeformableSim, float32, float32, float32, int, []nedo.ColliderRecord) (float32, bool, error) {
	return 0, false, errNeDOInference
}
