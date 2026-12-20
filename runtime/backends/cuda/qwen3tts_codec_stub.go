//go:build !((linux && (amd64 || arm64)) || (windows && amd64))

package cuda

import "fmt"

// Qwen3TTSCodec12HzCUDA stub for unsupported platforms.
type Qwen3TTSCodec12HzCUDA struct{}

func NewQwen3TTSCodec12HzCUDA(deviceID int, w Qwen3TTSCodec12HzWeights) (*Qwen3TTSCodec12HzCUDA, error) {
	return nil, fmt.Errorf("Qwen3TTSCodec12HzCUDA is unavailable on this platform")
}

// Decode decodes [frames, NumQuantizers] row-major codes into mono 24kHz PCM clamped to [-1, 1].
func (c *Qwen3TTSCodec12HzCUDA) Decode(codes []int32, frames int) ([]float32, error) {
	return nil, fmt.Errorf("Qwen3TTSCodec12HzCUDA is unavailable on this platform")
}

func (c *Qwen3TTSCodec12HzCUDA) Close() error { return nil }
