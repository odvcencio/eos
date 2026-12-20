//go:build !(linux && (amd64 || arm64)) && !(windows && amd64) && !(darwin && cgo)

package mistral

import (
	"fmt"
)

func openSplitJoin(Device, int, int, int, int, int, int, float32) (splitJoinExecutor, error) {
	return nil, nil
}

// OpenDevice opens the requested native GPU on its default device.
// An explicit accelerator request never silently falls back to the CPU.
func OpenDevice(name string) (Device, error) {
	return nil, fmt.Errorf("mistral: backend %q unavailable in this build", name)
}
