//go:build (linux || windows) && cgo

package vulkan

/*
#cgo linux LDFLAGS: -ldl
#include "matmul.h"
*/
import "C"

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"sync"
	"time"
	"unsafe"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
)

// MatMulCompiled reports whether this build includes the Vulkan compute implementation.
const MatMulCompiled = true

type matMulAccelerator struct {
	mu     sync.Mutex
	device *C.vkmm_device
	limits C.vkmm_limits
	bound  map[string]matrix
	stats  backend.MatMulAcceleratorStats
}

type matrix struct {
	shape  []int
	data   []float32
	buffer *C.vkmm_buffer
}

// NewMatMulAccelerator opens a Vulkan 1.1 compute queue. A nil accelerator
// with a nil error means the loader or a compatible device is unavailable.
func NewMatMulAccelerator() (backend.MatMulAccelerator, error) {
	var device *C.vkmm_device
	var limits C.vkmm_limits
	var failure C.vkmm_error
	if C.vkmm_open((*C.uint32_t)(&matmulSPIRV[0]), C.size_t(len(matmulSPIRV)*4), &device, &limits, &failure) != 0 {
		return nil, vkError(&failure)
	}
	if device == nil {
		return nil, nil
	}
	if len(matmulTiledSPIRV) >= 20 && len(matmulTiledSPIRV)%4 == 0 {
		code := make([]uint32, len(matmulTiledSPIRV)/4)
		if _, err := binary.Decode(matmulTiledSPIRV, binary.LittleEndian, code); err == nil {
			_ = C.vkmm_enable_tiled(device, (*C.uint32_t)(unsafe.Pointer(unsafe.SliceData(code))), C.size_t(len(matmulTiledSPIRV)), &failure)
		}
	}
	return &matMulAccelerator{device: device, limits: limits, bound: make(map[string]matrix)}, nil
}

func vkError(f *C.vkmm_error) error { return fmt.Errorf("vulkan: %s", C.GoString(&f.message[0])) }

func (a *matMulAccelerator) Backend() eosartifact.BackendKind { return eosartifact.BackendVulkan }
func (a *matMulAccelerator) DeviceName() string               { return C.GoString(&a.limits.name[0]) }

// DeviceType reports the driver's Vulkan physical-device classification.
func (a *matMulAccelerator) DeviceType() string {
	switch a.limits.device_type {
	case 1:
		return "integrated_gpu"
	case 2:
		return "discrete_gpu"
	case 3:
		return "virtual_gpu"
	case 4:
		return "cpu"
	default:
		return "other"
	}
}

func (a *matMulAccelerator) HardwareGPU() bool {
	return isHardwareGPU(a.limits.device_type)
}

func isHardwareGPU(deviceType C.uint32_t) bool {
	return deviceType == 1 || deviceType == 2 || deviceType == 3
}

func (a *matMulAccelerator) executionMetadata(uploaded, downloaded int64) map[string]any {
	device := a.HardwareGPU()
	mode := "vulkan_device"
	if !device {
		mode = "vulkan_software"
	}
	meta := map[string]any{
		"dispatch_mode": "backend_native", "execution_mode": mode, "device_execution": device,
		"device_name": a.DeviceName(), "device_type": a.DeviceType(), "launch_api": "vkCmdDispatch",
		"upload_bytes": uploaded, "download_bytes": downloaded, "sync_count": 1,
	}
	if !device {
		meta["fallback_reason"] = "vulkan_non_gpu_device"
	}
	return meta
}

func (a *matMulAccelerator) Stats() backend.MatMulAcceleratorStats {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.stats
}

func (a *matMulAccelerator) Close() {
	a.mu.Lock()
	defer a.mu.Unlock()
	for _, m := range a.bound {
		C.vkmm_free(a.device, m.buffer)
	}
	a.bound = nil
	a.stats.BoundMatrices = 0
	C.vkmm_close(a.device)
	a.device = nil
}

// Check against the device's byte range before multiplying dimensions or
// allocating Go memory. This also bounds every shader index to uint32.
func (a *matMulAccelerator) elements(shape []int) (int, error) {
	limit := int(a.limits.max_buffer_bytes / 4)
	n := 1
	for _, dim := range shape {
		if dim <= 0 || dim > limit/n {
			return 0, fmt.Errorf("vulkan: invalid or oversized matrix shape %v", shape)
		}
		n *= dim
	}
	return n, nil
}

func (a *matMulAccelerator) operand(t *backend.Tensor, binding bool) (matrix, error) {
	if t == nil || (len(t.Shape) != 2 && len(t.Shape) != 3) {
		return matrix{}, fmt.Errorf("vulkan matmul expects a rank-2 or rank-3 tensor")
	}
	n, err := a.elements(t.Shape)
	if err != nil {
		return matrix{}, err
	}
	if len(t.F32) != n {
		return matrix{}, fmt.Errorf("vulkan matmul expects %d floating-point values for %s %v", n, t.DType, t.Shape)
	}
	switch t.DType {
	case "f32", "f16":
		return matrix{shape: t.Shape, data: t.F32}, nil
	case "q4", "q8":
		if binding {
			levels := float32(127)
			if t.DType == "q4" {
				levels = 7
			}
			return matrix{shape: t.Shape, data: fakeQuantizedWeights(t.F32, levels)}, nil
		}
	}
	return matrix{}, fmt.Errorf("vulkan matmul: unsupported operand dtype %q", t.DType)
}

// Like Metal bindings, Vulkan uploads floats rounded to a symmetric grid
// with one scale for the entire matrix. The caller retains its original data.
func fakeQuantizedWeights(data []float32, levels float32) []float32 {
	var peak float32
	for _, v := range data {
		if magnitude := float32(math.Abs(float64(v))); magnitude > peak {
			peak = magnitude
		}
	}
	scale := peak / levels
	if scale == 0 {
		return data
	}
	weights := make([]float32, len(data))
	for i, v := range data {
		q := float32(math.Round(float64(v / scale)))
		weights[i] = max(-levels, min(levels, q)) * scale
	}
	return weights
}

func (a *matMulAccelerator) alloc(elements int, data []float32) (*C.vkmm_buffer, error) {
	var buf *C.vkmm_buffer
	var failure C.vkmm_error
	if C.vkmm_alloc(a.device, C.size_t(elements)*4, (*C.float)(unsafe.Pointer(unsafe.SliceData(data))), &buf, &failure) != 0 {
		return nil, vkError(&failure)
	}
	return buf, nil
}

func (a *matMulAccelerator) BindMatrix(name string, t *backend.Tensor) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.device == nil {
		return fmt.Errorf("vulkan matmul accelerator is closed")
	}
	if name == "" || t == nil || len(t.Shape) != 2 {
		return fmt.Errorf("vulkan: binding requires a name and a rank-2 tensor")
	}
	start := time.Now()
	m, err := a.operand(t, true)
	if err != nil {
		return err
	}
	buf, err := a.alloc(len(m.data), m.data)
	if err != nil {
		return err
	}
	C.vkmm_free(a.device, a.bound[name].buffer)
	a.bound[name] = matrix{shape: slices.Clone(m.shape), buffer: buf}
	a.stats.BindCalls++
	if t.DType == "q8" || t.DType == "q4" {
		a.stats.QuantizePasses++
		a.stats.QuantizedBytes += int64(len(m.data)) * 4
	}
	a.stats.UploadedBytes += int64(len(m.data)) * 4
	a.stats.BindNanos += time.Since(start).Nanoseconds()
	a.stats.BoundMatrices = int64(len(a.bound))
	return nil
}

func (a *matMulAccelerator) UnbindMatrix(name string) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.device == nil {
		return fmt.Errorf("vulkan matmul accelerator is closed")
	}
	C.vkmm_free(a.device, a.bound[name].buffer)
	delete(a.bound, name)
	a.stats.BoundMatrices = int64(len(a.bound))
	return nil
}

func (a *matMulAccelerator) RunMatMul(inputs []*backend.Tensor, out eosartifact.ValueType) (backend.StepDispatchResult, error) {
	return a.RunMatMulWithTranspose(inputs, out, false, false)
}

func (a *matMulAccelerator) RunMatMulWithTranspose(inputs []*backend.Tensor, out eosartifact.ValueType, tl, tr bool) (backend.StepDispatchResult, error) {
	return a.runMatMulWithScale(inputs, out, tl, tr, 1)
}

func (a *matMulAccelerator) runMatMulMode(left, right *backend.Tensor, scale float32, mode int) ([]float32, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.device == nil {
		return nil, fmt.Errorf("vulkan matmul accelerator is closed")
	}
	l, err := a.operand(left, false)
	if err != nil {
		return nil, err
	}
	r, err := a.operand(right, false)
	if err != nil {
		return nil, err
	}
	rows, inner := matrixDims(l.shape, false)
	rightInner, cols := matrixDims(r.shape, false)
	if inner != rightInner {
		return nil, fmt.Errorf("vulkan: incompatible matrix shapes %v x %v", l.shape, r.shape)
	}
	n, err := a.elements([]int{rows, cols})
	if err != nil {
		return nil, err
	}
	lb, err := a.alloc(len(l.data), l.data)
	if err != nil {
		return nil, err
	}
	defer C.vkmm_free(a.device, lb)
	rb, err := a.alloc(len(r.data), r.data)
	if err != nil {
		return nil, err
	}
	defer C.vkmm_free(a.device, rb)
	ob, err := a.alloc(n, nil)
	if err != nil {
		return nil, err
	}
	defer C.vkmm_free(a.device, ob)
	layout := C.vkmm_layout{rows: C.uint32_t(rows), inner: C.uint32_t(inner), cols: C.uint32_t(cols), output_scale: C.float(scale)}
	data := make([]float32, n)
	var failure C.vkmm_error
	var rc C.int
	switch mode {
	case 0:
		rc = C.vkmm_run_baseline(a.device, lb, rb, ob, layout, 1, (*C.float)(unsafe.Pointer(&data[0])), &failure)
	case 1:
		rc = C.vkmm_run_tiled(a.device, lb, rb, ob, layout, 1, (*C.float)(unsafe.Pointer(&data[0])), &failure)
	default:
		rc = C.vkmm_run(a.device, lb, rb, ob, layout, 1, (*C.float)(unsafe.Pointer(&data[0])), &failure)
	}
	if rc != 0 {
		return nil, vkError(&failure)
	}
	return data, nil
}

// benchMatMulKernel benchmarks both amortized device-only kernel time (all DEVICE_LOCAL, N dispatches
// in one command buffer) and verifies output correctness via host readback.
func (a *matMulAccelerator) benchMatMulKernel(left, right []float32, m, k, n, iters int, tiled bool) ([]float32, time.Duration, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.device == nil {
		return nil, 0, fmt.Errorf("vulkan matmul accelerator is closed")
	}
	var lb, rb, obDev, obHost *C.vkmm_buffer
	var failure C.vkmm_error
	if C.vkmm_alloc_device(a.device, C.size_t(len(left))*4, unsafe.Pointer(unsafe.SliceData(left)), &lb, &failure) != 0 {
		return nil, 0, vkError(&failure)
	}
	defer C.vkmm_free(a.device, lb)
	if C.vkmm_alloc_device(a.device, C.size_t(len(right))*4, unsafe.Pointer(unsafe.SliceData(right)), &rb, &failure) != 0 {
		return nil, 0, vkError(&failure)
	}
	defer C.vkmm_free(a.device, rb)
	if C.vkmm_alloc_device(a.device, C.size_t(m*n)*4, nil, &obDev, &failure) != 0 {
		return nil, 0, vkError(&failure)
	}
	defer C.vkmm_free(a.device, obDev)
	if C.vkmm_alloc(a.device, C.size_t(m*n)*4, nil, &obHost, &failure) != 0 {
		return nil, 0, vkError(&failure)
	}
	defer C.vkmm_free(a.device, obHost)
	layout := C.vkmm_layout{rows: C.uint32_t(m), inner: C.uint32_t(k), cols: C.uint32_t(n), output_scale: 1}
	tiledInt := C.int(0)
	if tiled {
		tiledInt = 1
	}
	// Warmup + verify readback
	data := make([]float32, m*n)
	var rc C.int
	if tiled {
		rc = C.vkmm_run_tiled(a.device, lb, rb, obHost, layout, 1, (*C.float)(unsafe.Pointer(&data[0])), &failure)
	} else {
		rc = C.vkmm_run_baseline(a.device, lb, rb, obHost, layout, 1, (*C.float)(unsafe.Pointer(&data[0])), &failure)
	}
	if rc != 0 {
		return nil, 0, vkError(&failure)
	}
	// Amortized GPU-only dispatch timing: time (1 + iters) - 1 dispatch in single submit
	start1 := time.Now()
	if C.vkmm_dispatch_bench(a.device, lb, rb, obDev, layout, 1, 1, tiledInt, &failure) != 0 {
		return nil, 0, vkError(&failure)
	}
	d1 := time.Since(start1)
	startN := time.Now()
	if C.vkmm_dispatch_bench(a.device, lb, rb, obDev, layout, 1, C.uint32_t(iters+1), tiledInt, &failure) != 0 {
		return nil, 0, vkError(&failure)
	}
	dN := time.Since(startN)
	per := (dN - d1) / time.Duration(iters)
	if per <= 0 {
		per = dN / time.Duration(iters+1)
	}
	return data, per, nil
}

func (a *matMulAccelerator) runMatMulWithScale(inputs []*backend.Tensor, out eosartifact.ValueType, tl, tr bool, scale float32) (backend.StepDispatchResult, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if len(inputs) != 2 {
		return backend.StepDispatchResult{}, fmt.Errorf("vulkan matmul expects two inputs")
	}
	left, err := a.operand(inputs[0], false)
	if err != nil {
		return backend.StepDispatchResult{}, err
	}
	right, err := a.operand(inputs[1], false)
	if err != nil {
		return backend.StepDispatchResult{}, err
	}
	return a.run(left, right, out, tl, tr, scale)
}

func (a *matMulAccelerator) RunMatMulWithBoundLeft(name string, rhs *backend.Tensor, out eosartifact.ValueType, tl, tr bool) (backend.StepDispatchResult, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	left, ok := a.bound[name]
	if !ok {
		return backend.StepDispatchResult{}, fmt.Errorf("vulkan: missing left binding %q", name)
	}
	right, err := a.operand(rhs, false)
	if err != nil {
		return backend.StepDispatchResult{}, err
	}
	result, err := a.run(left, right, out, tl, tr, 1)
	if err == nil {
		result.Metadata["lhs_binding"] = name
		result.Metadata["lhs_residency"] = "device_resident"
	}
	return result, err
}

func (a *matMulAccelerator) RunMatMulWithBoundRight(lhs *backend.Tensor, name string, out eosartifact.ValueType, tl, tr bool) (backend.StepDispatchResult, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	right, ok := a.bound[name]
	if !ok {
		return backend.StepDispatchResult{}, fmt.Errorf("vulkan: missing right binding %q", name)
	}
	left, err := a.operand(lhs, false)
	if err != nil {
		return backend.StepDispatchResult{}, err
	}
	result, err := a.run(left, right, out, tl, tr, 1)
	if err == nil {
		result.Metadata["rhs_binding"] = name
		result.Metadata["rhs_residency"] = "device_resident"
	}
	return result, err
}

func matrixDims(shape []int, transpose bool) (int, int) {
	rows, cols := shape[len(shape)-2], shape[len(shape)-1]
	if transpose {
		return cols, rows
	}
	return rows, cols
}

func (a *matMulAccelerator) matMulGridFits(batches, rows, cols int) bool {
	return uint32((cols+7)/8) <= uint32(a.limits.max_groups[0]) &&
		uint32((rows+7)/8) <= uint32(a.limits.max_groups[1]) &&
		uint32(batches) <= uint32(a.limits.max_groups[2])
}

// The caller holds mu for the entire submission and readback. Bindings,
// descriptors and the command buffer can then be reused or freed immediately.
func (a *matMulAccelerator) run(left, right matrix, out eosartifact.ValueType, tl, tr bool, scale float32) (backend.StepDispatchResult, error) {
	if a.device == nil {
		return backend.StepDispatchResult{}, fmt.Errorf("vulkan matmul accelerator is closed")
	}
	start := time.Now()
	rows, inner := matrixDims(left.shape, tl)
	rightInner, cols := matrixDims(right.shape, tr)
	batches := 1
	shape := []int{rows, cols}
	if len(left.shape) == 3 {
		batches = left.shape[0]
		shape = []int{batches, rows, cols}
	}
	batchedRight := len(right.shape) == 3
	if inner != rightInner || (batchedRight && (len(left.shape) != 3 || right.shape[0] != batches)) ||
		((tl || tr) && len(left.shape) != len(right.shape)) {
		return backend.StepDispatchResult{}, fmt.Errorf("vulkan: incompatible matrix shapes %v x %v (transpose %t, %t)", left.shape, right.shape, tl, tr)
	}
	n, err := a.elements(shape)
	if err != nil {
		return backend.StepDispatchResult{}, err
	}
	if !a.matMulGridFits(batches, rows, cols) {
		return backend.StepDispatchResult{}, fmt.Errorf("vulkan: output %v exceeds compute dispatch limits", shape)
	}
	for _, m := range []*matrix{&left, &right} {
		if m.buffer == nil {
			m.buffer, err = a.alloc(len(m.data), m.data)
			if err != nil {
				return backend.StepDispatchResult{}, err
			}
			defer C.vkmm_free(a.device, m.buffer)
		}
	}
	output, err := a.alloc(n, nil)
	if err != nil {
		return backend.StepDispatchResult{}, err
	}
	defer C.vkmm_free(a.device, output)
	layout := C.vkmm_layout{rows: C.uint32_t(rows), inner: C.uint32_t(inner), cols: C.uint32_t(cols), output_scale: C.float(scale)}
	if batchedRight {
		layout.rhs_batch_stride = C.uint32_t(inner * cols)
	}
	if tl {
		layout.transpose_left = 1
	}
	if tr {
		layout.transpose_right = 1
	}
	data := make([]float32, n)
	var failure C.vkmm_error
	if C.vkmm_run(a.device, left.buffer, right.buffer, output, layout, C.uint32_t(batches), (*C.float)(unsafe.Pointer(&data[0])), &failure) != 0 {
		return backend.StepDispatchResult{}, vkError(&failure)
	}
	a.stats.RunCalls++
	if left.data == nil {
		a.stats.BoundLeftCalls++
	}
	if right.data == nil {
		a.stats.BoundRightCalls++
	}
	a.stats.RunUploadedBytes += (int64(len(left.data)) + int64(len(right.data))) * 4
	a.stats.RunDownloadedBytes += int64(n) * 4
	a.stats.RunNanos += time.Since(start).Nanoseconds()
	dtype := "f16"
	if out.Tensor != nil && out.Tensor.DType == "f32" {
		dtype = "f32"
	}
	meta := a.executionMetadata((int64(len(left.data))+int64(len(right.data)))*4, int64(n)*4)
	meta["transpose_left"], meta["transpose_right"] = tl, tr
	meta["output_scale"] = scale
	return backend.StepDispatchResult{
		Outputs: []*backend.Tensor{{DType: dtype, Shape: shape, F32: data}}, VariantEntry: "main", Metadata: meta,
	}, nil
}
