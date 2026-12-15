//go:build (linux || windows) && cgo

package vulkan

/*
#include "matmul.h"
*/
import "C"

import (
	"context"
	"slices"
	"sync"
	"unsafe"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
)

// Programs do not expose a Close method. A single process-lived compute queue
// bounds native state across all loaded plans. The accelerator serializes queue
// submissions and uses the same buffers and lifetime rules as standalone matmul.
var planCompute = sync.OnceValue(func() *matMulAccelerator {
	accel, err := NewMatMulAccelerator()
	if err != nil || accel == nil {
		return nil
	}
	return accel.(*matMulAccelerator)
})

func planHardwareAvailable() bool {
	a := planCompute()
	return a != nil && a.HardwareGPU()
}

func dispatchPlanStep(ctx context.Context, step eosartifact.Step, output eosartifact.ValueType, inputs []*backend.Tensor) (backend.StepDispatchResult, bool, error) {
	if step.Kind != eosartifact.StepMatMul || len(inputs) != 2 || !planFloatTensor(inputs[0]) || !planFloatTensor(inputs[1]) {
		return backend.StepDispatchResult{}, false, nil
	}
	if err := ctx.Err(); err != nil {
		return backend.StepDispatchResult{}, true, err
	}
	a := planCompute()
	if a == nil || !a.planMatMulFits(inputs[0].Shape, inputs[1].Shape) {
		return backend.StepDispatchResult{}, false, nil
	}
	scale, err := backend.MatMulOutputScale(inputs[1], step.Attributes)
	if err != nil {
		return backend.StepDispatchResult{}, true, err
	}
	result, err := a.runMatMulWithScale(inputs, output, false, false, scale)
	return result, true, err
}

func planFloatTensor(input *backend.Tensor) bool {
	if input == nil || (input.DType != "f16" && input.DType != "f32") || len(input.F32) == 0 {
		return false
	}
	return len(input.Shape) == 2 || len(input.Shape) == 3
}

func (a *matMulAccelerator) planMatMulFits(lhs, rhs []int) bool {
	for _, shape := range [][]int{lhs, rhs} {
		if _, err := a.elements(shape); err != nil {
			return false
		}
	}
	rows, cols := lhs[len(lhs)-2], rhs[len(rhs)-1]
	batches := 1
	if len(lhs) == 3 {
		batches = lhs[0]
	}
	_, err := a.elements([]int{batches, rows, cols})
	return err == nil && a.matMulGridFits(batches, rows, cols)
}

func dispatchPlanKernel(ctx context.Context, kernel eosartifact.Kernel, inputs []*backend.Tensor) (backend.KernelDispatchResult, bool, error) {
	if len(inputs) != 1 || !planFloatTensor(inputs[0]) || len(kernel.Inputs) != 1 || len(kernel.Outputs) != 1 || len(kernel.Body) != 2 {
		return backend.KernelDispatchResult{}, false, nil
	}
	op, ret := kernel.Body[0], kernel.Body[1]
	if len(op.Inputs) != 1 || op.Inputs[0] != kernel.Inputs[0].Name || len(op.Outputs) != 1 || ret.Op != "return" || !slices.Equal(ret.Outputs, op.Outputs) {
		return backend.KernelDispatchResult{}, false, nil
	}
	var mode uint32
	switch op.Op {
	case "normalize", "rmsnorm": // The language's existing rmsnorm alias uses L2 normalization.
		mode = 0
	case "layernorm":
		mode = 1
	case "softmax":
		if axis := op.Attributes["axis"]; axis != "" && axis != "-1" {
			return backend.KernelDispatchResult{}, false, nil
		}
		mode = 2
	case "rope":
		mode = 3
	default:
		return backend.KernelDispatchResult{}, false, nil
	}
	if err := ctx.Err(); err != nil {
		return backend.KernelDispatchResult{}, true, err
	}
	a := planCompute()
	if a == nil {
		return backend.KernelDispatchResult{}, false, nil
	}
	return a.runPlanRowwise(inputs[0], op.Op, mode)
}

func (a *matMulAccelerator) runPlanRowwise(input *backend.Tensor, operation string, mode uint32) (backend.KernelDispatchResult, bool, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	n, err := a.elements(input.Shape)
	if err != nil || len(input.F32) != n {
		return backend.KernelDispatchResult{}, false, nil
	}
	cols := input.Shape[len(input.Shape)-1]
	rows := n / cols
	if uint32(rows) > uint32(a.limits.max_groups[0]) {
		return backend.KernelDispatchResult{}, false, nil
	}
	seq := input.Shape[len(input.Shape)-2]
	var failure C.vkmm_error
	if C.vkmm_enable_rowwise(a.device, (*C.uint32_t)(&rowwiseSPIRV[0]), C.size_t(len(rowwiseSPIRV)*4), &failure) != 0 {
		return backend.KernelDispatchResult{}, true, vkError(&failure)
	}
	in, err := a.alloc(n, input.F32)
	if err != nil {
		return backend.KernelDispatchResult{}, true, err
	}
	defer C.vkmm_free(a.device, in)
	out, err := a.alloc(n, nil)
	if err != nil {
		return backend.KernelDispatchResult{}, true, err
	}
	defer C.vkmm_free(a.device, out)
	layout := C.vkmm_layout{rows: C.uint32_t(rows), cols: C.uint32_t(cols), rhs_batch_stride: C.uint32_t(seq), transpose_left: C.uint32_t(mode)}
	data := make([]float32, n)
	if C.vkmm_run_rowwise(a.device, in, out, layout, (*C.float)(unsafe.Pointer(unsafe.SliceData(data))), &failure) != 0 {
		return backend.KernelDispatchResult{}, true, vkError(&failure)
	}
	meta := a.executionMetadata(int64(n)*4, int64(n)*4)
	meta["operation"] = operation
	return backend.KernelDispatchResult{
		Outputs:      []*backend.Tensor{{DType: input.DType, Shape: slices.Clone(input.Shape), F32: data}},
		VariantEntry: "eos_vulkan_rowwise", SourceHash: rowwiseSPIRVHash, Metadata: meta,
	}, true, nil
}
