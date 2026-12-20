//go:build !((linux && (amd64 || arm64)) || (windows && amd64))

package cuda

import "fmt"

// Qwen3TTSCodePredictorCUDA stub for unsupported platforms.
type Qwen3TTSCodePredictorCUDA struct{}

func NewQwen3TTSCodePredictorCUDA(deviceID int, cfg Qwen3TTSCodePredictorConfig, w Qwen3TTSCodePredictorWeights) (*Qwen3TTSCodePredictorCUDA, error) {
	return nil, fmt.Errorf("Qwen3TTSCodePredictorCUDA is unavailable on this platform")
}

func (cp *Qwen3TTSCodePredictorCUDA) PredictFrame(
	pastHidden []float32,
	code0 int32,
	outSub []int32,
	sumEmbed []float32,
	doSample bool,
	temperature float64,
	topK int,
	topP float64,
	seed uint64,
) error {
	return fmt.Errorf("Qwen3TTSCodePredictorCUDA is unavailable on this platform")
}

func (cp *Qwen3TTSCodePredictorCUDA) Close() error { return nil }
