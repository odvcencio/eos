//go:build (!linux && !windows) || !cgo

package vulkan

import "m31labs.dev/eos/runtime/backend"

// MatMulCompiled reports whether this build includes the Vulkan compute implementation.
const MatMulCompiled = false

// NewMatMulAccelerator reports that native Vulkan compute is unavailable on this build.
func NewMatMulAccelerator() (backend.MatMulAccelerator, error) { return nil, nil }
