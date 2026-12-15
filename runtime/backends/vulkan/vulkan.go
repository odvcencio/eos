package vulkan

import (
	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/backends/internal/fallback"
)

func init() {
	backend.RegisterMatMulAccelerator(eosartifact.BackendVulkan, NewMatMulAccelerator)
	backend.RegisterDefaultBackend(eosartifact.BackendVulkan, func() backend.Backend {
		if planHardwareAvailable() {
			return New()
		}
		return nil
	})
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

// New returns the Vulkan plan backend. Supported kernels share one compute
// context per process and unsupported kernels use the reference executor.
func New() *fallback.Backend {
	return fallback.NewWithDispatch(eosartifact.BackendVulkan, "Vulkan", dispatchPlanKernel, dispatchPlanStep)
}
