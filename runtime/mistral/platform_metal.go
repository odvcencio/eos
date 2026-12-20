//go:build darwin && cgo

package mistral

import (
	"fmt"

	"m31labs.dev/eos/runtime/backends/metal"
)

func openSplitJoin(Device, int, int, int, int, int, int, float32) (splitJoinExecutor, error) {
	return nil, nil
}

// OpenDevice opens the requested native GPU on its default device.
// An explicit accelerator request never silently falls back to the CPU.
func OpenDevice(name string) (Device, error) {
	if name == "metal" {
		return metal.NewMistralProjector(0)
	}
	return nil, fmt.Errorf("mistral: backend %q unavailable in this build", name)
}
