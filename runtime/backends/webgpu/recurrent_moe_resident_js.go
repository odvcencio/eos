//go:build js && wasm

package webgpu

import (
	"context"
	"fmt"
	"syscall/js"
)

type recurrentMoEGPUResources struct {
	runtime    *deviceRuntime
	pipelines  map[string]js.Value
	uniformBuf js.Value
	uniformJS  js.Value
}

func (s *RecurrentMoEResidentSession) initGPU(ctx context.Context, externalDevice any) error {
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
	kernels := RecurrentMoEWGSLKernels()
	s.gpu.pipelines = make(map[string]js.Value, len(kernels))
	for _, k := range kernels {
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
			return fmt.Errorf("webgpu recurrentMoE: compile pipeline %s: %w", k.Entry, pipeErr)
		}
		s.gpu.pipelines[k.Entry] = pipe
	}
	s.gpu.uniformBuf = rt.device.Call("createBuffer", map[string]any{
		"label": "recurrentMoE_uniforms",
		"size":  RecurrentMoEUniformBytes,
		"usage": gpuBufferUsage("UNIFORM", "COPY_DST"),
	})
	s.gpu.uniformJS = js.Global().Get("Uint8Array").New(RecurrentMoEUniformBytes)
	return nil
}

// HasDevice reports whether this session holds compiled browser WebGPU pipelines.
func (s *RecurrentMoEResidentSession) HasDevice() bool {
	return s != nil && !s.closed && s.gpu.runtime != nil && s.gpu.runtime.device.Truthy()
}

// RecordDispatch encodes one RecurrentMoE WGSL compute dispatch onto an active GPUCommandEncoder.
func (s *RecurrentMoEResidentSession) RecordDispatch(encoder any, entry string, workgroups [3]uint32, uniforms RecurrentMoEUniforms, buffers []any) error {
	if !s.HasDevice() {
		return ErrWebGPUDeviceUnavailable
	}
	pipe, ok := s.gpu.pipelines[entry]
	if !ok || !pipe.Truthy() {
		return fmt.Errorf("webgpu recurrentMoE: unknown pipeline %q", entry)
	}
	enc, ok := encoder.(js.Value)
	if !ok || !enc.Truthy() {
		return fmt.Errorf("webgpu recurrentMoE: invalid GPUCommandEncoder")
	}
	var raw [RecurrentMoEUniformBytes]byte
	_ = uniforms.Encode(raw[:])
	js.CopyBytesToJS(s.gpu.uniformJS, raw[:])
	s.gpu.runtime.queue.Call("writeBuffer", s.gpu.uniformBuf, 0, s.gpu.uniformJS)

	entries := make([]any, 0, 1+len(buffers))
	entries = append(entries, map[string]any{
		"binding":  0,
		"resource": map[string]any{"buffer": s.gpu.uniformBuf},
	})
	for i, b := range buffers {
		bufVal, ok := b.(js.Value)
		if !ok || !bufVal.Truthy() {
			return fmt.Errorf("webgpu recurrentMoE: binding %d for %s is nil", i+1, entry)
		}
		entries = append(entries, map[string]any{
			"binding":  i + 1,
			"resource": map[string]any{"buffer": bufVal},
		})
	}
	bg := s.gpu.runtime.device.Call("createBindGroup", map[string]any{
		"layout":  pipe.Call("getBindGroupLayout", 0),
		"entries": entries,
	})
	pass := enc.Call("beginComputePass", map[string]any{"label": entry})
	pass.Call("setPipeline", pipe)
	pass.Call("setBindGroup", 0, bg)
	pass.Call("dispatchWorkgroups", workgroups[0], workgroups[1], workgroups[2])
	pass.Call("end")
	return nil
}

// Close releases browser WebGPU resources held by this session.
func (s *RecurrentMoEResidentSession) Close() {
	if s == nil || s.closed {
		return
	}
	s.closed = true
	if s.gpu.uniformBuf.Truthy() {
		s.gpu.uniformBuf.Call("destroy")
	}
	s.gpu.pipelines = nil
}
