//go:build !(darwin && cgo)

package qwen3tts

import "fmt"

// EnableMetal is unavailable on this platform.
func (e *Engine) EnableMetal() error {
	return fmt.Errorf("qwen3tts Metal backend is unavailable on this platform")
}
