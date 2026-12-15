//go:build js && wasm

package webgpu

import (
	"context"
	"fmt"
	"syscall/js"
)

type nrcGPUResources struct {
	runtime *deviceRuntime

	weightsBuf     js.Value
	adamMBuf       js.Value
	adamVBuf       js.Value
	queryUnifBuf   js.Value
	trainUnifBuf   js.Value
	trainActsBuf   js.Value
	trainDeltasBuf js.Value

	pipelines [3]js.Value // 0: query, 1: train_fb, 2: train_adam

	queryBG         js.Value
	queryBound      bool
	boundQueryBufs  [2]js.Value
	trainFBBG       js.Value
	trainAdamBG     js.Value
	trainBound      bool
	boundTrainBufs  [2]js.Value

	uniformScratch [NRCUniformBytes]byte
	uniformJS      js.Value
}

func (s *NRCResidentSession) initGPU(ctx context.Context, externalDevice any, flatWeights []float32) error {
	var rt *deviceRuntime
	var err error
	if externalDevice != nil {
		rt, err = adoptDeviceRuntime(externalDevice)
	} else {
		rt, err = newDeviceRuntime(ctx)
	}
	if err != nil {
		return err
	}
	if rt == nil || !rt.device.Truthy() {
		return ErrWebGPUDeviceUnavailable
	}
	s.gpu.runtime = rt

	kernels := NRCWGSLKernels()
	if len(kernels) != len(s.gpu.pipelines) {
		return fmt.Errorf("webgpu nrc: expected %d WGSL kernels, got %d", len(s.gpu.pipelines), len(kernels))
	}
	for i, k := range kernels {
		module := rt.device.Call("createShaderModule", map[string]any{
			"label": k.Entry,
			"code":  k.Source,
		})
		promise := rt.device.Call("createComputePipelineAsync", map[string]any{
			"label":  k.Entry,
			"layout": "auto",
			"compute": map[string]any{
				"module":     module,
				"entryPoint": k.Entry,
			},
		})
		pipe, pipeErr := awaitPromise(ctx, promise)
		if pipeErr != nil {
			return fmt.Errorf("webgpu nrc: compile pipeline %s: %w", k.Entry, pipeErr)
		}
		s.gpu.pipelines[i] = pipe
	}

	storageUsage := gpuBufferUsage("STORAGE")
	uniformUsage := gpuBufferUsage("UNIFORM", "COPY_DST")
	layout := s.scratchLayout

	s.gpu.weightsBuf = rt.floatStorageBuffer(flatWeights)
	mkStorage := func(label string, sz uint64) js.Value {
		return rt.device.Call("createBuffer", map[string]any{
			"label": label,
			"size":  align4(int(sz)),
			"usage": storageUsage,
		})
	}
	mkUniform := func(label string) js.Value {
		return rt.device.Call("createBuffer", map[string]any{
			"label": label,
			"size":  NRCUniformBytes,
			"usage": uniformUsage,
		})
	}

	s.gpu.adamMBuf = mkStorage("eos_nrc_adam_m", layout.AdamMBytes)
	s.gpu.adamVBuf = mkStorage("eos_nrc_adam_v", layout.AdamVBytes)
	s.gpu.queryUnifBuf = mkUniform("eos_nrc_query_u")
	s.gpu.trainUnifBuf = mkUniform("eos_nrc_train_u")
	s.gpu.trainActsBuf = mkStorage("eos_nrc_train_acts", layout.TrainActsBytes)
	s.gpu.trainDeltasBuf = mkStorage("eos_nrc_train_deltas", layout.TrainDeltasBytes)

	// Adam update bind group only depends on session-owned buffers.
	s.gpu.trainAdamBG = rt.device.Call("createBindGroup", map[string]any{
		"layout": s.gpu.pipelines[2].Call("getBindGroupLayout", 0),
		"entries": []any{
			map[string]any{"binding": 0, "resource": map[string]any{"buffer": s.gpu.trainUnifBuf}},
			map[string]any{"binding": 1, "resource": map[string]any{"buffer": s.gpu.trainActsBuf}},
			map[string]any{"binding": 2, "resource": map[string]any{"buffer": s.gpu.trainDeltasBuf}},
			map[string]any{"binding": 3, "resource": map[string]any{"buffer": s.gpu.weightsBuf}},
			map[string]any{"binding": 4, "resource": map[string]any{"buffer": s.gpu.adamMBuf}},
			map[string]any{"binding": 5, "resource": map[string]any{"buffer": s.gpu.adamVBuf}},
		},
	})
	s.gpu.uniformJS = js.Global().Get("Uint8Array").New(NRCUniformBytes)
	return nil
}

// HasDevice reports whether this session owns live WebGPU pipelines and buffers.
func (s *NRCResidentSession) HasDevice() bool {
	return s != nil && !s.closed && s.gpu.runtime != nil && s.gpu.runtime.device.Truthy()
}

// BindQuery caches the bind group for caller-owned query & output radiance buffers.
func (s *NRCResidentSession) BindQuery(bindings NRCQueryBindings) error {
	if s == nil || s.closed {
		return fmt.Errorf("webgpu nrc: session is closed or nil")
	}
	if !s.HasDevice() {
		return ErrWebGPUDeviceUnavailable
	}
	if err := bindings.Validate(); err != nil {
		return err
	}
	qBuf, okQ := bindings.Queries.(js.Value)
	oBuf, okO := bindings.OutRadiance.(js.Value)
	if !okQ || !qBuf.Truthy() || !okO || !oBuf.Truthy() {
		return fmt.Errorf("webgpu nrc: Queries and OutRadiance must be live syscall/js GPUBuffers")
	}
	s.gpu.queryBG = s.gpu.runtime.device.Call("createBindGroup", map[string]any{
		"layout": s.gpu.pipelines[0].Call("getBindGroupLayout", 0),
		"entries": []any{
			map[string]any{"binding": 0, "resource": map[string]any{"buffer": s.gpu.queryUnifBuf}},
			map[string]any{"binding": 1, "resource": map[string]any{"buffer": qBuf}},
			map[string]any{"binding": 2, "resource": map[string]any{"buffer": s.gpu.weightsBuf}},
			map[string]any{"binding": 3, "resource": map[string]any{"buffer": oBuf}},
		},
	})
	s.gpu.boundQueryBufs = [2]js.Value{qBuf, oBuf}
	s.gpu.queryBound = true
	return nil
}

// BindTrain caches the bind group for caller-owned online training query/target buffers.
func (s *NRCResidentSession) BindTrain(bindings NRCTrainBindings) error {
	if s == nil || s.closed {
		return fmt.Errorf("webgpu nrc: session is closed or nil")
	}
	if !s.HasDevice() {
		return ErrWebGPUDeviceUnavailable
	}
	if err := bindings.Validate(); err != nil {
		return err
	}
	qBuf, okQ := bindings.TrainQueries.(js.Value)
	tBuf, okT := bindings.TrainTargets.(js.Value)
	if !okQ || !qBuf.Truthy() || !okT || !tBuf.Truthy() {
		return fmt.Errorf("webgpu nrc: TrainQueries and TrainTargets must be live syscall/js GPUBuffers")
	}
	s.gpu.trainFBBG = s.gpu.runtime.device.Call("createBindGroup", map[string]any{
		"layout": s.gpu.pipelines[1].Call("getBindGroupLayout", 0),
		"entries": []any{
			map[string]any{"binding": 0, "resource": map[string]any{"buffer": s.gpu.trainUnifBuf}},
			map[string]any{"binding": 1, "resource": map[string]any{"buffer": qBuf}},
			map[string]any{"binding": 2, "resource": map[string]any{"buffer": tBuf}},
			map[string]any{"binding": 3, "resource": map[string]any{"buffer": s.gpu.weightsBuf}},
			map[string]any{"binding": 4, "resource": map[string]any{"buffer": s.gpu.trainActsBuf}},
			map[string]any{"binding": 5, "resource": map[string]any{"buffer": s.gpu.trainDeltasBuf}},
		},
	})
	s.gpu.boundTrainBufs = [2]js.Value{qBuf, tBuf}
	s.gpu.trainBound = true
	return nil
}

// RecordQueryOnto records nrc_query_radiance directly onto GoSX's shared
// GPUCommandEncoder with zero CPU readback.
func (s *NRCResidentSession) RecordQueryOnto(encoder any, bindings NRCQueryBindings, numQueries uint32) error {
	if s == nil || s.closed {
		return fmt.Errorf("webgpu nrc: session is closed or nil")
	}
	if !s.HasDevice() {
		return ErrWebGPUDeviceUnavailable
	}
	if numQueries == 0 || numQueries > s.maxQueries {
		return fmt.Errorf("webgpu nrc: numQueries %d out of range [1, %d]", numQueries, s.maxQueries)
	}
	enc, ok := encoder.(js.Value)
	if !ok || !enc.Truthy() {
		return fmt.Errorf("webgpu nrc: encoder must be a live syscall/js GPUCommandEncoder, got %T", encoder)
	}
	qBuf, okQ := bindings.Queries.(js.Value)
	oBuf, okO := bindings.OutRadiance.(js.Value)
	if !okQ || !okO || !s.gpu.queryBound || !s.gpu.boundQueryBufs[0].Equal(qBuf) || !s.gpu.boundQueryBufs[1].Equal(oBuf) {
		if err := s.BindQuery(bindings); err != nil {
			return err
		}
	}

	outStride := bindings.OutStride
	if outStride == 0 {
		outStride = 4
	}
	if numQueries != s.lastNumQueries || outStride != s.lastOutStride {
		u := BuildNRCUniforms(s.cfg, s.offsets, numQueries, 0, outStride, s.cfg.LearningRate, maxInt(s.adamStep, 1))
		u.WriteBytes(s.gpu.uniformScratch[:])
		js.CopyBytesToJS(s.gpu.uniformJS, s.gpu.uniformScratch[:])
		s.gpu.runtime.queue.Call("writeBuffer", s.gpu.queryUnifBuf, 0, s.gpu.uniformJS)
		s.lastNumQueries = numQueries
		s.lastOutStride = outStride
	}

	pass := enc.Call("beginComputePass")
	pass.Call("setPipeline", s.gpu.pipelines[0])
	pass.Call("setBindGroup", 0, s.gpu.queryBG)
	pass.Call("dispatchWorkgroups", ceilDivU32(numQueries, 64), 1, 1)
	pass.Call("end")
	return nil
}

// RecordTrainStepOnto records one complete online backprop + Adam parameter
// update step onto GoSX's shared GPUCommandEncoder with zero CPU readback.
func (s *NRCResidentSession) RecordTrainStepOnto(encoder any, bindings NRCTrainBindings, numSamples uint32, lr float32) error {
	if s == nil || s.closed {
		return fmt.Errorf("webgpu nrc: session is closed or nil")
	}
	if !s.HasDevice() {
		return ErrWebGPUDeviceUnavailable
	}
	if numSamples == 0 || numSamples > s.maxTrainSamples {
		return fmt.Errorf("webgpu nrc: numSamples %d out of range [1, %d]", numSamples, s.maxTrainSamples)
	}
	enc, ok := encoder.(js.Value)
	if !ok || !enc.Truthy() {
		return fmt.Errorf("webgpu nrc: encoder must be a live syscall/js GPUCommandEncoder, got %T", encoder)
	}
	qBuf, okQ := bindings.TrainQueries.(js.Value)
	tBuf, okT := bindings.TrainTargets.(js.Value)
	if !okQ || !okT || !s.gpu.trainBound || !s.gpu.boundTrainBufs[0].Equal(qBuf) || !s.gpu.boundTrainBufs[1].Equal(tBuf) {
		if err := s.BindTrain(bindings); err != nil {
			return err
		}
	}

	s.adamStep++
	u := BuildNRCUniforms(s.cfg, s.offsets, 0, numSamples, 4, lr, s.adamStep)
	u.WriteBytes(s.gpu.uniformScratch[:])
	js.CopyBytesToJS(s.gpu.uniformJS, s.gpu.uniformScratch[:])
	s.gpu.runtime.queue.Call("writeBuffer", s.gpu.trainUnifBuf, 0, s.gpu.uniformJS)

	pass := enc.Call("beginComputePass")
	pass.Call("setPipeline", s.gpu.pipelines[1])
	pass.Call("setBindGroup", 0, s.gpu.trainFBBG)
	pass.Call("dispatchWorkgroups", ceilDivU32(numSamples, 64), 1, 1)

	pass.Call("setPipeline", s.gpu.pipelines[2])
	pass.Call("setBindGroup", 0, s.gpu.trainAdamBG)
	pass.Call("dispatchWorkgroups", ceilDivU32(s.offsets.TotalElements, 64), 1, 1)
	pass.Call("end")
	return nil
}

// Close destroys all session-owned GPU buffers without touching caller buffers or the shared GPUDevice.
func (s *NRCResidentSession) Close() {
	if s == nil || s.closed {
		return
	}
	s.closed = true
	destroyBuffers([]js.Value{
		s.gpu.weightsBuf,
		s.gpu.adamMBuf,
		s.gpu.adamVBuf,
		s.gpu.queryUnifBuf,
		s.gpu.trainUnifBuf,
		s.gpu.trainActsBuf,
		s.gpu.trainDeltasBuf,
	})
	s.gpu.queryBound = false
	s.gpu.trainBound = false
	s.lastNumQueries = 0
}
