//go:build !((linux && (amd64 || arm64)) || (windows && amd64))

package qwen3tts

import "fmt"

// EnableCUDA is unavailable on this platform.
func (e *Engine) EnableCUDA(int) error {
	return fmt.Errorf("qwen3tts CUDA backend is unavailable on this platform")
}
