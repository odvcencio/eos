//go:build (!linux && !windows) || !cgo

package vulkan

import (
	"context"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
)

func planHardwareAvailable() bool { return false }

func dispatchPlanStep(context.Context, eosartifact.Step, eosartifact.ValueType, []*backend.Tensor) (backend.StepDispatchResult, bool, error) {
	return backend.StepDispatchResult{}, false, nil
}

func dispatchPlanKernel(context.Context, eosartifact.Kernel, []*backend.Tensor) (backend.KernelDispatchResult, bool, error) {
	return backend.KernelDispatchResult{}, false, nil
}
