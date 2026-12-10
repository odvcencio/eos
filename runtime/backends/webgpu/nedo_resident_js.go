//go:build js && wasm

package webgpu

import (
	"context"
	"fmt"
	"syscall/js"
)

type nedoGPUResources struct {
	runtime *deviceRuntime

	weightsBuf      js.Value
	uniformBuf      js.Value
	rmsPartialsBuf  js.Value
	v0Buf           js.Value
	v1Buf           js.Value
	dirOutBuf       js.Value
	poolPartialsBuf js.Value

	pipelines  [8]js.Value
	bindGroups [8]js.Value
	bound      bool
	boundBufs  [7]js.Value

	uniformScratch [NeDOUniformBytes]byte
	uniformJS      js.Value
}

func (s *NeDOResidentSession) initGPU(ctx context.Context, externalDevice any, flatWeights []float32) error {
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

	kernels := NeDOWGSLKernels()
	if len(kernels) != len(s.gpu.pipelines) {
		return fmt.Errorf("webgpu nedo: expected %d WGSL kernels, got %d", len(s.gpu.pipelines), len(kernels))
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
			return fmt.Errorf("webgpu nedo: compile pipeline %s: %w", k.Entry, pipeErr)
		}
		s.gpu.pipelines[i] = pipe
	}

	storageUsage := gpuBufferUsage("STORAGE")
	uniformUsage := gpuBufferUsage("UNIFORM", "COPY_DST")
	layout := s.scratchLayout

	s.gpu.weightsBuf = rt.floatStorageBuffer(flatWeights)
	s.gpu.uniformBuf = rt.device.Call("createBuffer", map[string]any{
		"label": "nedo_uniforms",
		"size":  align4(int(layout.UniformBytes)),
		"usage": uniformUsage,
	})
	s.gpu.rmsPartialsBuf = rt.device.Call("createBuffer", map[string]any{
		"label": "nedo_rms_partials",
		"size":  align4(int(layout.RMSPartialsBytes)),
		"usage": storageUsage,
	})
	s.gpu.v0Buf = rt.device.Call("createBuffer", map[string]any{
		"label": "nedo_v0",
		"size":  align4(int(layout.V0Bytes)),
		"usage": storageUsage,
	})
	s.gpu.v1Buf = rt.device.Call("createBuffer", map[string]any{
		"label": "nedo_v1",
		"size":  align4(int(layout.V1Bytes)),
		"usage": storageUsage,
	})
	s.gpu.dirOutBuf = rt.device.Call("createBuffer", map[string]any{
		"label": "nedo_dir_out",
		"size":  align4(int(layout.DirOutBytes)),
		"usage": storageUsage,
	})
	s.gpu.poolPartialsBuf = rt.device.Call("createBuffer", map[string]any{
		"label": "nedo_pool_partials",
		"size":  align4(int(layout.PoolPartialsBytes)),
		"usage": storageUsage,
	})
	s.gpu.uniformJS = js.Global().Get("Uint8Array").New(NeDOUniformBytes)
	return nil
}

// HasDevice reports whether this session owns live WebGPU pipelines and buffers.
func (s *NeDOResidentSession) HasDevice() bool {
	return s != nil && !s.closed && s.gpu.runtime != nil && s.gpu.runtime.device.Truthy()
}

// Bind prebuilds and caches all 8 WebGPU bind groups for the caller-owned
// buffers so subsequent RecordOnto calls perform zero bind-group allocations.
func (s *NeDOResidentSession) Bind(buf NeDOResidentBuffers) error {
	if s == nil || s.closed {
		return fmt.Errorf("webgpu nedo: session is closed or nil")
	}
	if !s.HasDevice() {
		return ErrWebGPUDeviceUnavailable
	}
	handles, err := extractNeDOBufferHandles(buf)
	if err != nil {
		return err
	}
	gradCurr := handles[0]
	gradHist := handles[1]
	dxHist := handles[2]
	csrRowPtr := handles[3]
	csrColIdx := handles[4]
	scaleState := handles[5]
	dxPred := handles[6]

	dev := s.gpu.runtime.device
	mkGroup := func(pipeIdx int, bufs ...js.Value) js.Value {
		entries := make([]any, len(bufs))
		for idx, b := range bufs {
			entries[idx] = map[string]any{
				"binding": idx,
				"resource": map[string]any{
					"buffer": b,
				},
			}
		}
		return dev.Call("createBindGroup", map[string]any{
			"layout":  s.gpu.pipelines[pipeIdx].Call("getBindGroupLayout", 0),
			"entries": entries,
		})
	}

	u := s.gpu.uniformBuf
	w := s.gpu.weightsBuf
	s.gpu.bindGroups[0] = mkGroup(0, u, gradCurr, s.gpu.rmsPartialsBuf)
	s.gpu.bindGroups[1] = mkGroup(1, u, s.gpu.rmsPartialsBuf, scaleState)
	s.gpu.bindGroups[2] = mkGroup(2, u, gradCurr, gradHist, dxHist, scaleState, w, s.gpu.v0Buf)
	s.gpu.bindGroups[3] = mkGroup(3, u, s.gpu.v0Buf, csrRowPtr, csrColIdx, w, s.gpu.v1Buf)
	s.gpu.bindGroups[4] = mkGroup(4, u, s.gpu.v1Buf, w, s.gpu.dirOutBuf)
	s.gpu.bindGroups[5] = mkGroup(5, u, s.gpu.v1Buf, s.gpu.poolPartialsBuf)
	s.gpu.bindGroups[6] = mkGroup(6, u, s.gpu.poolPartialsBuf, w, scaleState)
	s.gpu.bindGroups[7] = mkGroup(7, u, s.gpu.dirOutBuf, scaleState, dxPred)

	s.gpu.boundBufs = handles
	s.gpu.bound = true
	return nil
}

// RecordOnto records all 8 NeDO v1 compute dispatches directly onto GoSX's
// shared GPUCommandEncoder with zero GPU allocations and zero CPU readback.
// When Bind was called beforehand (or on steady-state subsequent calls with the
// same buffers and numVerts), RecordOnto allocates zero JS objects and performs
// zero queue.writeBuffer calls.
func (s *NeDOResidentSession) RecordOnto(encoder any, buf NeDOResidentBuffers, numVerts uint32) error {
	if s == nil || s.closed {
		return fmt.Errorf("webgpu nedo: session is closed or nil")
	}
	if !s.HasDevice() {
		return ErrWebGPUDeviceUnavailable
	}
	if numVerts == 0 || numVerts > s.maxVerts {
		return fmt.Errorf("webgpu nedo: numVerts %d out of range [1, %d]", numVerts, s.maxVerts)
	}
	enc, ok := encoder.(js.Value)
	if !ok || !enc.Truthy() {
		return fmt.Errorf("webgpu nedo: encoder must be a live syscall/js GPUCommandEncoder, got %T", encoder)
	}

	if !s.gpu.bound || !s.matchesBound(buf) {
		if err := s.Bind(buf); err != nil {
			return err
		}
	}

	rmsGroups := ceilDivU32(3*numVerts, 256)
	if rmsGroups > NeDORMSMaxWorkgroups {
		rmsGroups = NeDORMSMaxWorkgroups
	}
	poolGroups := ceilDivU32(numVerts, 256)
	if poolGroups > NeDOPoolMaxWorkgroups {
		poolGroups = NeDOPoolMaxWorkgroups
	}
	vertGroups64 := ceilDivU32(numVerts, 64)
	elemGroups256 := ceilDivU32(3*numVerts, 256)
	h := uint32(s.cfg.LatentDim)

	if numVerts != s.lastNumVerts {
		sMin, sMax := s.cfg.EffectiveScaleBounds()
		u := NeDOUniforms{
			NumVerts:         numVerts,
			LatentDim:        h,
			KHis:             uint32(s.cfg.KHis),
			InputDim:         uint32(s.cfg.InputDim),
			RMSNumGroups:     rmsGroups,
			PoolNumGroups:    poolGroups,
			RMSEps:           s.cfg.RMSEps,
			LNEps:            s.cfg.LayerNormEps,
			MaxLogScaleDelta: s.cfg.MaxLogScaleDelta,
			ScaleMin:         sMin,
			ScaleMax:         sMax,
			Offsets:          s.offsets,
		}
		u.WriteBytes(s.gpu.uniformScratch[:])
		js.CopyBytesToJS(s.gpu.uniformJS, s.gpu.uniformScratch[:])
		s.gpu.runtime.queue.Call("writeBuffer", s.gpu.uniformBuf, 0, s.gpu.uniformJS)
		s.lastNumVerts = numVerts
	}

	pass := enc.Call("beginComputePass")

	// Stage 1a: nedo_rms_reduce_part
	pass.Call("setPipeline", s.gpu.pipelines[0])
	pass.Call("setBindGroup", 0, s.gpu.bindGroups[0])
	pass.Call("dispatchWorkgroups", rmsGroups, 1, 1)

	// Stage 1b: nedo_rms_finalize -> scale_state[1] = rms
	pass.Call("setPipeline", s.gpu.pipelines[1])
	pass.Call("setBindGroup", 0, s.gpu.bindGroups[1])
	pass.Call("dispatchWorkgroups", 1, 1, 1)

	// Stage 2: nedo_encode_mlp -> v0
	pass.Call("setPipeline", s.gpu.pipelines[2])
	pass.Call("setBindGroup", 0, s.gpu.bindGroups[2])
	pass.Call("dispatchWorkgroups", vertGroups64, 1, 1)

	// Stage 3: nedo_csr_agg_ffn -> v1
	pass.Call("setPipeline", s.gpu.pipelines[3])
	pass.Call("setBindGroup", 0, s.gpu.bindGroups[3])
	pass.Call("dispatchWorkgroups", vertGroups64, 1, 1)

	// Stage 4: nedo_dir_head -> dir_out
	pass.Call("setPipeline", s.gpu.pipelines[4])
	pass.Call("setBindGroup", 0, s.gpu.bindGroups[4])
	pass.Call("dispatchWorkgroups", vertGroups64, 1, 1)

	// Stage 5a: nedo_scale_pool_part -> pool_partials
	pass.Call("setPipeline", s.gpu.pipelines[5])
	pass.Call("setBindGroup", 0, s.gpu.bindGroups[5])
	pass.Call("dispatchWorkgroups", poolGroups, h, 1)

	// Stage 5b: nedo_scale_finalize -> scale_state[0] = s_new
	pass.Call("setPipeline", s.gpu.pipelines[6])
	pass.Call("setBindGroup", 0, s.gpu.bindGroups[6])
	pass.Call("dispatchWorkgroups", 1, 1, 1)

	// Stage 5c: nedo_apply_scale -> dx_pred
	pass.Call("setPipeline", s.gpu.pipelines[7])
	pass.Call("setBindGroup", 0, s.gpu.bindGroups[7])
	pass.Call("dispatchWorkgroups", elemGroups256, 1, 1)

	pass.Call("end")
	return nil
}

// Close destroys all GPU buffers owned by this session without touching
// caller-owned NeDOResidentBuffers or the shared GPUDevice.
func (s *NeDOResidentSession) Close() {
	if s == nil || s.closed {
		return
	}
	s.closed = true
	destroyBuffers([]js.Value{
		s.gpu.weightsBuf,
		s.gpu.uniformBuf,
		s.gpu.rmsPartialsBuf,
		s.gpu.v0Buf,
		s.gpu.v1Buf,
		s.gpu.dirOutBuf,
		s.gpu.poolPartialsBuf,
	})
	s.gpu.bound = false
	s.lastNumVerts = 0
}

func (s *NeDOResidentSession) matchesBound(buf NeDOResidentBuffers) bool {
	b0, ok0 := buf.GradCurr.(js.Value)
	b1, ok1 := buf.GradHist.(js.Value)
	b2, ok2 := buf.DXHist.(js.Value)
	b3, ok3 := buf.CSRRowPtr.(js.Value)
	b4, ok4 := buf.CSRColIdx.(js.Value)
	b5, ok5 := buf.ScaleState.(js.Value)
	b6, ok6 := buf.DXPred.(js.Value)
	if !(ok0 && ok1 && ok2 && ok3 && ok4 && ok5 && ok6) {
		return false
	}
	return s.gpu.boundBufs[0].Equal(b0) &&
		s.gpu.boundBufs[1].Equal(b1) &&
		s.gpu.boundBufs[2].Equal(b2) &&
		s.gpu.boundBufs[3].Equal(b3) &&
		s.gpu.boundBufs[4].Equal(b4) &&
		s.gpu.boundBufs[5].Equal(b5) &&
		s.gpu.boundBufs[6].Equal(b6)
}

func extractNeDOBufferHandles(buf NeDOResidentBuffers) ([7]js.Value, error) {
	if err := buf.Validate(); err != nil {
		return [7]js.Value{}, err
	}
	raw := [7]any{
		buf.GradCurr,
		buf.GradHist,
		buf.DXHist,
		buf.CSRRowPtr,
		buf.CSRColIdx,
		buf.ScaleState,
		buf.DXPred,
	}
	names := [7]string{
		"GradCurr", "GradHist", "DXHist", "CSRRowPtr", "CSRColIdx", "ScaleState", "DXPred",
	}
	var out [7]js.Value
	for i, item := range raw {
		v, ok := item.(js.Value)
		if !ok || !v.Truthy() {
			return [7]js.Value{}, fmt.Errorf("webgpu nedo: %s must be a live syscall/js GPUBuffer, got %T", names[i], item)
		}
		out[i] = v
	}
	return out, nil
}
