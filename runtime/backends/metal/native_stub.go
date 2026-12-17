//go:build !darwin || !cgo

package metal

import (
	"fmt"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
)

type deviceRuntime struct{}

func newDeviceRuntime() (*deviceRuntime, error) {
	return nil, nil
}

func (rt *deviceRuntime) close() {}

func (rt *deviceRuntime) attachDeviceExecution(prog *backend.NativeKernelProgram, kernel eosartifact.Kernel) error {
	if prog.LaunchConfig == nil {
		prog.LaunchConfig = map[string]any{}
	}
	prog.LaunchConfig["device_execution"] = false
	prog.LaunchConfig["execution_mode"] = "host_fallback"
	return nil
}

func (rt *deviceRuntime) runMatMulWithTranspose(inputs []*backend.Tensor, outputType eosartifact.ValueType, transposeLeft, transposeRight bool) (backend.StepDispatchResult, error) {
	return backend.StepDispatchResult{}, fmt.Errorf("Metal device is unavailable")
}

type residentMatMulBuffer struct{}

func (b *residentMatMulBuffer) close() {}
func (rt *deviceRuntime) bindMatMulBuffer(_ []float32) (*residentMatMulBuffer, error) {
	return nil, fmt.Errorf("Metal device is unavailable")
}
func (rt *deviceRuntime) runMatMulWithBuffers(_ []*backend.Tensor, _ eosartifact.ValueType, _, _ bool, _, _ *residentMatMulBuffer, _ float32) (backend.StepDispatchResult, error) {
	return backend.StepDispatchResult{}, fmt.Errorf("Metal device is unavailable")
}
