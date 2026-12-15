//go:build js && wasm

package webgpu

import (
	"context"
	"fmt"
	"syscall/js"

	"m31labs.dev/eos/runtime/imagerestore"
)

type denoiserGPUResources struct {
	runtime *deviceRuntime

	weightsF16Buf js.Value
	weightsQ4Buf  js.Value
	scalesBuf     js.Value

	temporalUniformBuf js.Value
	stemUniformBuf     js.Value
	bodyUniformBufs    [4]js.Value
	headUniformBuf     js.Value

	detailBuf  js.Value
	halfBuf    js.Value
	quarterBuf js.Value
	bodyBuf    js.Value
	upOutBuf   js.Value
	reprojBuf  js.Value
	dummyBuf   js.Value

	pipelines [4]js.Value // 0: stem, 1: body_q4, 2: head, 3: temporal_reproject

	temporalBG js.Value
	stemBG     js.Value
	bodyBGs    [4]js.Value
	headBG     js.Value
	bound      bool
	boundBufs  [6]js.Value

	uniformScratch DenoiserFrameUniforms
	uniformJS64    js.Value
}

func (s *DenoiserResidentSession) initGPU(ctx context.Context, externalDevice any) error {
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

	kernels := DenoiserWGSLKernels()
	if len(kernels) != len(s.gpu.pipelines) {
		return fmt.Errorf("webgpu denoiser: expected %d WGSL kernels, got %d", len(s.gpu.pipelines), len(kernels))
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
			return fmt.Errorf("webgpu denoiser: compile pipeline %s: %w", k.Entry, pipeErr)
		}
		s.gpu.pipelines[i] = pipe
	}

	storageUsage := gpuBufferUsage("STORAGE")
	uniformUsage := gpuBufferUsage("UNIFORM", "COPY_DST")
	layout := s.scratchLayout

	s.gpu.weightsF16Buf = rt.uint32StorageBuffer(s.packed.WeightsF16U32)
	s.gpu.weightsQ4Buf = rt.uint32StorageBuffer(s.packed.WeightsQ4U32)
	s.gpu.scalesBuf = rt.floatStorageBuffer(s.packed.ScalesF32)

	mkUniform := func(label string, sz int) js.Value {
		return rt.device.Call("createBuffer", map[string]any{
			"label": label,
			"size":  align4(sz),
			"usage": uniformUsage,
		})
	}
	mkStorage := func(label string, sz uint64) js.Value {
		return rt.device.Call("createBuffer", map[string]any{
			"label": label,
			"size":  align4(int(sz)),
			"usage": storageUsage,
		})
	}

	s.gpu.temporalUniformBuf = mkUniform("eos_denoiser_temporal_u", DenoiserTemporalUniformBytes)
	s.gpu.stemUniformBuf = mkUniform("eos_denoiser_stem_u", DenoiserStemUniformBytes)
	for i := range s.gpu.bodyUniformBufs {
		s.gpu.bodyUniformBufs[i] = mkUniform(fmt.Sprintf("eos_denoiser_body_u_%d", i), DenoiserBodyUniformBytes)
	}
	s.gpu.headUniformBuf = mkUniform("eos_denoiser_head_u", DenoiserHeadUniformBytes)

	s.gpu.detailBuf = mkStorage("eos_denoiser_detail", layout.DetailBufBytes)
	s.gpu.halfBuf = mkStorage("eos_denoiser_half", layout.HalfBufBytes)
	s.gpu.quarterBuf = mkStorage("eos_denoiser_quarter", layout.QuarterBufBytes)
	s.gpu.bodyBuf = mkStorage("eos_denoiser_body", layout.BodyBufBytes)
	s.gpu.upOutBuf = mkStorage("eos_denoiser_up_out", layout.UpOutBufBytes)
	s.gpu.reprojBuf = mkStorage("eos_denoiser_reproj", layout.ReprojBufBytes)
	s.gpu.dummyBuf = mkStorage("eos_denoiser_dummy", 64)

	// Static body bind groups never depend on caller-owned buffers!
	dev := rt.device
	mkGroup := func(pipeIdx int, bufs ...js.Value) js.Value {
		entries := make([]any, len(bufs))
		for idx, b := range bufs {
			entries[idx] = map[string]any{
				"binding":  idx,
				"resource": map[string]any{"buffer": b},
			}
		}
		return dev.Call("createBindGroup", map[string]any{
			"layout":  s.gpu.pipelines[pipeIdx].Call("getBindGroupLayout", 0),
			"entries": entries,
		})
	}
	// Body pipeline is index 1: (u, in_feat, skip_feat, weights_q4, biases_f16, scales_f32, out_feat)
	wQ4, wF16, sc := s.gpu.weightsQ4Buf, s.gpu.weightsF16Buf, s.gpu.scalesBuf
	s.gpu.bodyBGs[0] = mkGroup(1, s.gpu.bodyUniformBufs[0], s.gpu.detailBuf, s.gpu.dummyBuf, wQ4, wF16, sc, s.gpu.halfBuf)
	s.gpu.bodyBGs[1] = mkGroup(1, s.gpu.bodyUniformBufs[1], s.gpu.halfBuf, s.gpu.dummyBuf, wQ4, wF16, sc, s.gpu.quarterBuf)
	s.gpu.bodyBGs[2] = mkGroup(1, s.gpu.bodyUniformBufs[2], s.gpu.quarterBuf, s.gpu.dummyBuf, wQ4, wF16, sc, s.gpu.bodyBuf)
	s.gpu.bodyBGs[3] = mkGroup(1, s.gpu.bodyUniformBufs[3], s.gpu.bodyBuf, s.gpu.halfBuf, wQ4, wF16, sc, s.gpu.upOutBuf)

	s.gpu.uniformJS64 = js.Global().Get("Uint8Array").New(64)
	return nil
}

// HasDevice reports whether this session owns live WebGPU pipelines and buffers.
func (s *DenoiserResidentSession) HasDevice() bool {
	return s != nil && !s.closed && s.gpu.runtime != nil && s.gpu.runtime.device.Truthy()
}

// Bind prebuilds and caches bind groups for caller-owned buffers so steady-state
// RecordOnto calls allocate zero bind groups and zero JS objects.
func (s *DenoiserResidentSession) Bind(bindings DenoiserBindings) error {
	if s == nil || s.closed {
		return fmt.Errorf("webgpu denoiser: session is closed or nil")
	}
	if !s.HasDevice() {
		return ErrWebGPUDeviceUnavailable
	}
	handles, err := extractDenoiserBufferHandles(bindings, s.cfg, s.gpu.dummyBuf)
	if err != nil {
		return err
	}
	noisyRGB, outHDR := handles[0], handles[1]
	prevHDR, velocity, currGBuf, prevGBuf := handles[2], handles[3], handles[4], handles[5]

	dev := s.gpu.runtime.device
	mkGroup := func(pipeIdx int, bufs ...js.Value) js.Value {
		entries := make([]any, len(bufs))
		for idx, b := range bufs {
			entries[idx] = map[string]any{
				"binding":  idx,
				"resource": map[string]any{"buffer": b},
			}
		}
		return dev.Call("createBindGroup", map[string]any{
			"layout":  s.gpu.pipelines[pipeIdx].Call("getBindGroupLayout", 0),
			"entries": entries,
		})
	}

	if s.cfg.TemporalEnabled() {
		s.gpu.temporalBG = mkGroup(3, s.gpu.temporalUniformBuf, noisyRGB, prevHDR, velocity, currGBuf, prevGBuf, s.gpu.reprojBuf)
	}
	s.gpu.stemBG = mkGroup(0, s.gpu.stemUniformBuf, noisyRGB, currGBuf, s.gpu.reprojBuf, s.gpu.weightsF16Buf, s.gpu.detailBuf)
	s.gpu.headBG = mkGroup(2, s.gpu.headUniformBuf, s.gpu.detailBuf, s.gpu.upOutBuf, noisyRGB, s.gpu.reprojBuf, s.gpu.weightsF16Buf, outHDR)

	s.gpu.boundBufs = handles
	s.gpu.bound = true
	return nil
}

// RecordOnto records all denoiser compute dispatches onto GoSX's shared
// GPUCommandEncoder (for PhaseBeforePostFX) with zero CPU readback.
func (s *DenoiserResidentSession) RecordOnto(encoder any, bindings DenoiserBindings, width, height uint32) error {
	if s == nil || s.closed {
		return fmt.Errorf("webgpu denoiser: session is closed or nil")
	}
	if !s.HasDevice() {
		return ErrWebGPUDeviceUnavailable
	}
	if width == 0 || height == 0 || width > s.cfg.MaxWidth || height > s.cfg.MaxHeight {
		return fmt.Errorf("webgpu denoiser: dimensions %dx%d out of [1..%d, 1..%d]",
			width, height, s.cfg.MaxWidth, s.cfg.MaxHeight)
	}
	enc, ok := encoder.(js.Value)
	if !ok || !enc.Truthy() {
		return fmt.Errorf("webgpu denoiser: encoder must be a live syscall/js GPUCommandEncoder, got %T", encoder)
	}
	if !s.gpu.bound || !s.matchesBound(bindings) {
		if err := s.Bind(bindings); err != nil {
			return err
		}
	}

	if !s.uniformsValid || width != s.lastW || height != s.lastH || bindings.HasPrevFrame != s.lastHasPrev {
		PackDenoiserFrameUniforms(&s.gpu.uniformScratch, s.cfg, s.packed, width, height, bindings.HasPrevFrame)
		writeU64 := func(buf js.Value, data []byte) {
			js.CopyBytesToJS(s.gpu.uniformJS64, data)
			s.gpu.runtime.queue.Call("writeBuffer", buf, 0, s.gpu.uniformJS64)
		}
		if s.cfg.TemporalEnabled() {
			writeU64(s.gpu.temporalUniformBuf, s.gpu.uniformScratch.Temporal[:])
		}
		writeU64(s.gpu.stemUniformBuf, s.gpu.uniformScratch.Stem[:])
		for i := 0; i < 4; i++ {
			writeU64(s.gpu.bodyUniformBufs[i], s.gpu.uniformScratch.Body[i][:])
		}
		writeU64(s.gpu.headUniformBuf, s.gpu.uniformScratch.Head[:])
		s.lastW, s.lastH, s.lastHasPrev = width, height, bindings.HasPrevFrame
		s.uniformsValid = true
	}

	halfW, halfH := (width+1)/2, (height+1)/2
	quarterW, quarterH := (halfW+1)/2, (halfH+1)/2
	fullX, fullY := ceilDivU32(width, 8), ceilDivU32(height, 8)
	halfX, halfY := ceilDivU32(halfW, 8), ceilDivU32(halfH, 8)
	qX, qY := ceilDivU32(quarterW, 8), ceilDivU32(quarterH, 8)

	pass := enc.Call("beginComputePass")
	if s.cfg.TemporalEnabled() {
		pass.Call("setPipeline", s.gpu.pipelines[3])
		pass.Call("setBindGroup", 0, s.gpu.temporalBG)
		pass.Call("dispatchWorkgroups", fullX, fullY, 1)
	}
	// Stem (3->16 or 13->16 FP16)
	pass.Call("setPipeline", s.gpu.pipelines[0])
	pass.Call("setBindGroup", 0, s.gpu.stemBG)
	pass.Call("dispatchWorkgroups", fullX, fullY, 1)
	// Four Q4 body layers (down1, down2, body, up+skip)
	pass.Call("setPipeline", s.gpu.pipelines[1])
	pass.Call("setBindGroup", 0, s.gpu.bodyBGs[0])
	pass.Call("dispatchWorkgroups", halfX, halfY, 1)
	pass.Call("setBindGroup", 0, s.gpu.bodyBGs[1])
	pass.Call("dispatchWorkgroups", qX, qY, 1)
	pass.Call("setBindGroup", 0, s.gpu.bodyBGs[2])
	pass.Call("dispatchWorkgroups", qX, qY, 1)
	pass.Call("setBindGroup", 0, s.gpu.bodyBGs[3])
	pass.Call("dispatchWorkgroups", halfX, halfY, 1)
	// Head (16->3 FP16 + residual + optional temporal blend)
	pass.Call("setPipeline", s.gpu.pipelines[2])
	pass.Call("setBindGroup", 0, s.gpu.headBG)
	pass.Call("dispatchWorkgroups", fullX, fullY, 1)

	pass.Call("end")
	return nil
}

// Close destroys all GPU buffers owned by this session without touching caller buffers or the shared GPUDevice.
func (s *DenoiserResidentSession) Close() {
	if s == nil || s.closed {
		return
	}
	s.closed = true
	destroyBuffers([]js.Value{
		s.gpu.weightsF16Buf,
		s.gpu.weightsQ4Buf,
		s.gpu.scalesBuf,
		s.gpu.temporalUniformBuf,
		s.gpu.stemUniformBuf,
		s.gpu.bodyUniformBufs[0],
		s.gpu.bodyUniformBufs[1],
		s.gpu.bodyUniformBufs[2],
		s.gpu.bodyUniformBufs[3],
		s.gpu.headUniformBuf,
		s.gpu.detailBuf,
		s.gpu.halfBuf,
		s.gpu.quarterBuf,
		s.gpu.bodyBuf,
		s.gpu.upOutBuf,
		s.gpu.reprojBuf,
		s.gpu.dummyBuf,
	})
	s.gpu.bound = false
	s.uniformsValid = false
}

func (s *DenoiserResidentSession) matchesBound(bindings DenoiserBindings) bool {
	handles, err := extractDenoiserBufferHandles(bindings, s.cfg, s.gpu.dummyBuf)
	if err != nil {
		return false
	}
	for i := range handles {
		if !s.gpu.boundBufs[i].Equal(handles[i]) {
			return false
		}
	}
	return true
}

func extractDenoiserBufferHandles(b DenoiserBindings, cfg DenoiserConfig, dummy js.Value) ([6]js.Value, error) {
	if err := b.Validate(cfg); err != nil {
		return [6]js.Value{}, err
	}
	extractReq := func(name string, v any) (js.Value, error) {
		jv, ok := v.(js.Value)
		if !ok || !jv.Truthy() {
			return js.Value{}, fmt.Errorf("webgpu denoiser: %s must be a live syscall/js GPUBuffer, got %T", name, v)
		}
		return jv, nil
	}
	extractOpt := func(name string, v any) (js.Value, error) {
		if v == nil {
			return dummy, nil
		}
		return extractReq(name, v)
	}
	var out [6]js.Value
	var err error
	if out[0], err = extractReq("NoisyRGB", b.NoisyRGB); err != nil {
		return out, err
	}
	if out[1], err = extractReq("OutHDR", b.OutHDR); err != nil {
		return out, err
	}
	if out[2], err = extractOpt("PrevHDR", b.PrevHDR); err != nil {
		return out, err
	}
	if out[3], err = extractOpt("Velocity", b.Velocity); err != nil {
		return out, err
	}
	if out[4], err = extractOpt("CurrGBuf", b.CurrGBuf); err != nil {
		return out, err
	}
	if out[5], err = extractOpt("PrevGBuf", b.PrevGBuf); err != nil {
		return out, err
	}
	return out, nil
}

func decodeSealedDenoiserBytes(_ []byte) (*imagerestore.Model, error) {
	return nil, fmt.Errorf("webgpu denoiser: file-backed imagerestore.Read is unavailable in browser wasm")
}
