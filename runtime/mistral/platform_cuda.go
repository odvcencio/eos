//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package mistral

import (
	"fmt"

	"m31labs.dev/eos/runtime/backends/cuda"
)

func openSplitJoin(dev Device, format, dim, hiddenDim, topK, residentSlots, transientSlots int, tanhClamp float32) (splitJoinExecutor, error) {
	p, ok := dev.(*cuda.MistralProjector)
	if !ok || p == nil {
		return nil, nil
	}
	return p.NewSplitJoinExecutor(format, dim, hiddenDim, topK, residentSlots, transientSlots, tanhClamp)
}

// OpenDevice opens the requested native GPU on its default device.
// An explicit accelerator request never silently falls back to the CPU.
func OpenDevice(name string) (Device, error) {
	if name == "cuda" {
		return cuda.NewMistralProjector(0)
	}
	return nil, fmt.Errorf("mistral: backend %q unavailable in this build", name)
}
