package vulkan

import (
	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/backends/internal/fallback"
)

func init() {
	backend.RegisterMatMulAccelerator(eosartifact.BackendVulkan, NewMatMulAccelerator)
}

var probeBrowserAdapter func() (string, bool, error)

// ProbeBrowserAdapter requests and releases a WebGPU device on js/wasm.
// The first result is empty when the browser withholds adapter identity.
func ProbeBrowserAdapter() (string, bool, error) {
	if probeBrowserAdapter == nil {
		return "", false, nil
	}
	return probeBrowserAdapter()
}

// New returns the host fallback for Vulkan plans. Non-plan matmul callers use
// the registered compute accelerator.
func New() *fallback.Backend {
	return fallback.New(eosartifact.BackendVulkan, "Vulkan")
}
