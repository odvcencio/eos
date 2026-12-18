//go:build !(linux && (amd64 || arm64))

package viaalign

type CUDABatchScorer struct{}

func NewCUDABatchScorer(device int) (*CUDABatchScorer, error) { return nil, ErrCUDAUnavailable }
func (*CUDABatchScorer) DeviceName() string                   { return "" }
func (*CUDABatchScorer) ScorePacked([]float32, []float32, int, int) ([]float32, error) {
	return nil, ErrCUDAUnavailable
}
func (*CUDABatchScorer) ScoreChains(*Chain, []*Chain, int) ([]float64, error) {
	return nil, ErrCUDAUnavailable
}
func (*CUDABatchScorer) Close() error                             { return nil }
func CUDAAvailable() bool                                         { return false }
func BatchDALIScoreCUDA(*Chain, []*Chain, int) ([]float64, error) { return nil, ErrCUDAUnavailable }
