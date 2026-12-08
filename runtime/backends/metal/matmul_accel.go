package metal

import (
	"fmt"
	"math"
	"sync"
	"time"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
)

type boundMatrix struct {
	tensor *backend.Tensor
	buffer *residentMatMulBuffer
}

type matMulAccelerator struct {
	mu     sync.Mutex
	device *deviceRuntime
	bound  map[string]boundMatrix
	stats  backend.MatMulAcceleratorStats
}

func init() {
	backend.RegisterMatMulAccelerator(eosartifact.BackendMetal, NewMatMulAccelerator)
}

// NewMatMulAccelerator exposes the Metal backend's library-backed matmul fast path.
func NewMatMulAccelerator() (backend.MatMulAccelerator, error) {
	device, err := newDeviceRuntime()
	if err != nil {
		return nil, err
	}
	if device == nil {
		return nil, nil
	}
	return &matMulAccelerator{device: device, bound: map[string]boundMatrix{}}, nil
}

func (a *matMulAccelerator) Backend() eosartifact.BackendKind {
	return eosartifact.BackendMetal
}

func (a *matMulAccelerator) RunMatMul(inputs []*backend.Tensor, outputType eosartifact.ValueType) (backend.StepDispatchResult, error) {
	return a.RunMatMulWithTranspose(inputs, outputType, false, false)
}

func (a *matMulAccelerator) RunMatMulWithTranspose(inputs []*backend.Tensor, outputType eosartifact.ValueType, transposeLeft, transposeRight bool) (backend.StepDispatchResult, error) {
	if a == nil {
		return backend.StepDispatchResult{}, fmt.Errorf("metal matmul accelerator is not initialized")
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.device == nil {
		return backend.StepDispatchResult{}, fmt.Errorf("metal matmul accelerator is not initialized")
	}
	start := time.Now()
	result, err := a.device.runMatMulWithTranspose(inputs, outputType, transposeLeft, transposeRight)
	if err != nil {
		return backend.StepDispatchResult{}, err
	}
	a.recordMatMulRun(start, inputs, result, false, false)
	return result, nil
}

func (a *matMulAccelerator) BindMatrix(name string, tensor *backend.Tensor) error {
	if a == nil {
		return fmt.Errorf("metal matmul accelerator is not initialized")
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.device == nil {
		return fmt.Errorf("metal matmul accelerator is not initialized")
	}
	if name == "" {
		return fmt.Errorf("metal matmul accelerator binding name is required")
	}
	if tensor == nil || len(tensor.Shape) != 2 {
		return fmt.Errorf("metal matmul accelerator binding %q must be a rank-2 tensor", name)
	}
	if err := validateMatrixData(tensor); err != nil {
		return err
	}
	start := time.Now()
	data := tensor.F32
	var fakeQuantized bool
	switch tensor.DType {
	case "q4":
		data = append([]float32(nil), data...)
		fakeQuantizeInPlace(data, 4)
		fakeQuantized = true
	case "q8":
		data = append([]float32(nil), data...)
		fakeQuantizeInPlace(data, 8)
		fakeQuantized = true
	}
	buffer, err := a.device.bindMatMulBuffer(data)
	if err != nil {
		return err
	}
	a.bound[name].buffer.close()
	a.bound[name] = boundMatrix{tensor: &backend.Tensor{DType: tensor.DType, Shape: append([]int(nil), tensor.Shape...)}, buffer: buffer}
	if fakeQuantized {
		a.stats.QuantizePasses++
		a.stats.QuantizedBytes += int64(len(data)) * 4
	}
	a.stats.BindCalls++
	a.stats.UploadedBytes += int64(len(data)) * 4
	a.stats.BindNanos += time.Since(start).Nanoseconds()
	a.stats.BoundMatrices = int64(len(a.bound))
	return nil
}

func (a *matMulAccelerator) UnbindMatrix(name string) error {
	if a == nil {
		return fmt.Errorf("metal matmul accelerator is not initialized")
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.device == nil {
		return fmt.Errorf("metal matmul accelerator is not initialized")
	}
	a.bound[name].buffer.close()
	delete(a.bound, name)
	a.stats.BoundMatrices = int64(len(a.bound))
	return nil
}

func (a *matMulAccelerator) RunMatMulWithBoundLeft(leftName string, rhs *backend.Tensor, outputType eosartifact.ValueType, transposeLeft, transposeRight bool) (backend.StepDispatchResult, error) {
	if a == nil {
		return backend.StepDispatchResult{}, fmt.Errorf("metal matmul accelerator is not initialized")
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.device == nil {
		return backend.StepDispatchResult{}, fmt.Errorf("metal matmul accelerator is not initialized")
	}
	lhs, ok := a.bound[leftName]
	if !ok {
		return backend.StepDispatchResult{}, fmt.Errorf("metal matmul accelerator binding %q is not resident", leftName)
	}
	start := time.Now()
	result, err := a.device.runMatMulWithBuffers([]*backend.Tensor{lhs.tensor, rhs}, outputType, transposeLeft, transposeRight, lhs.buffer, nil, 1)
	if err != nil {
		return backend.StepDispatchResult{}, err
	}
	a.recordMatMulRun(start, []*backend.Tensor{rhs}, result, true, false)
	if result.Metadata == nil {
		result.Metadata = map[string]any{}
	}
	result.Metadata["lhs_binding"] = leftName
	result.Metadata["lhs_residency"] = "device_resident"
	return result, nil
}

func (a *matMulAccelerator) RunMatMulWithBoundRight(lhs *backend.Tensor, rightName string, outputType eosartifact.ValueType, transposeLeft, transposeRight bool) (backend.StepDispatchResult, error) {
	if a == nil {
		return backend.StepDispatchResult{}, fmt.Errorf("metal matmul accelerator is not initialized")
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.device == nil {
		return backend.StepDispatchResult{}, fmt.Errorf("metal matmul accelerator is not initialized")
	}
	rhs, ok := a.bound[rightName]
	if !ok {
		return backend.StepDispatchResult{}, fmt.Errorf("metal matmul accelerator binding %q is not resident", rightName)
	}
	start := time.Now()
	result, err := a.device.runMatMulWithBuffers([]*backend.Tensor{lhs, rhs.tensor}, outputType, transposeLeft, transposeRight, nil, rhs.buffer, 1)
	if err != nil {
		return backend.StepDispatchResult{}, err
	}
	a.recordMatMulRun(start, []*backend.Tensor{lhs}, result, false, true)
	if result.Metadata == nil {
		result.Metadata = map[string]any{}
	}
	result.Metadata["rhs_binding"] = rightName
	result.Metadata["rhs_residency"] = "device_resident"
	return result, nil
}

func (a *matMulAccelerator) Stats() backend.MatMulAcceleratorStats {
	if a == nil {
		return backend.MatMulAcceleratorStats{}
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.stats
}

func (a *matMulAccelerator) recordMatMulRun(start time.Time, inputs []*backend.Tensor, result backend.StepDispatchResult, boundLeft, boundRight bool) {
	if a == nil {
		return
	}
	a.stats.RunCalls++
	if boundLeft {
		a.stats.BoundLeftCalls++
	}
	if boundRight {
		a.stats.BoundRightCalls++
	}
	for _, input := range inputs {
		a.stats.RunUploadedBytes += tensorFloat32Bytes(input)
	}
	for _, output := range result.Outputs {
		a.stats.RunDownloadedBytes += tensorFloat32Bytes(output)
	}
	a.stats.RunNanos += time.Since(start).Nanoseconds()
}

func tensorFloat32Bytes(tensor *backend.Tensor) int64 {
	if tensor == nil {
		return 0
	}
	return int64(len(tensor.F32) * 4)
}

func (a *matMulAccelerator) Close() {
	if a == nil {
		return
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.device == nil {
		return
	}
	for _, bound := range a.bound {
		bound.buffer.close()
	}
	a.stats.BoundMatrices = 0
	a.device.close()
	a.device = nil
	a.bound = nil
}

func validateMatrixData(t *backend.Tensor) error {
	if t == nil || len(t.Shape) < 2 || len(t.Shape) > 3 {
		return fmt.Errorf("Metal matmul requires a rank-2 or rank-3 tensor")
	}
	count := 1
	for _, dim := range t.Shape {
		if dim <= 0 || dim > math.MaxInt32/count {
			return fmt.Errorf("invalid or oversized Metal matrix shape %v", t.Shape)
		}
		count *= dim
	}
	if len(t.F32) != count {
		return fmt.Errorf("Metal matrix shape %v requires %d values, got %d", t.Shape, count, len(t.F32))
	}
	return nil
}

func fakeQuantizeInPlace(data []float32, bits int) {
	if bits <= 0 || len(data) == 0 {
		return
	}
	maxAbs := float32(0)
	for _, v := range data {
		abs := float32(math.Abs(float64(v)))
		if abs > maxAbs {
			maxAbs = abs
		}
	}
	if maxAbs == 0 {
		return
	}
	levelsInt := (1 << uint(bits-1)) - 1
	levels := float32(levelsInt)
	if levels <= 0 {
		return
	}
	scale := maxAbs / levels
	if scale == 0 {
		return
	}
	for i, v := range data {
		q := float32(math.Round(float64(v / scale)))
		if q > levels {
			q = levels
		}
		if q < -levels {
			q = -levels
		}
		data[i] = q * scale
	}
}
