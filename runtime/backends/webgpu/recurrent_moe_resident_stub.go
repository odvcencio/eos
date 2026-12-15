//go:build !js || !wasm

package webgpu

import (
	"context"
	"fmt"
)

type recurrentMoEGPUResources struct {
	kernelCount int
}

func (s *RecurrentMoEResidentSession) initGPU(_ context.Context, _ any) error {
	s.gpu.kernelCount = len(RecurrentMoEWGSLKernels())
	return nil
}

// HasDevice reports false on non-js/wasm host builds without a live browser WebGPU device.
func (s *RecurrentMoEResidentSession) HasDevice() bool { return false }

// RecordDispatch validates entry & uniform packing on host builds, returning ErrWebGPUDeviceUnavailable.
func (s *RecurrentMoEResidentSession) RecordDispatch(encoder any, entry string, workgroups [3]uint32, uniforms RecurrentMoEUniforms, _ []any) error {
	if s == nil || s.closed {
		return fmt.Errorf("webgpu recurrentMoE: session is closed or nil")
	}
	if encoder == nil {
		return fmt.Errorf("webgpu recurrentMoE: encoder is nil")
	}
	if _, ok := RecurrentMoEWGSLKernelByEntry(entry); !ok {
		return fmt.Errorf("webgpu recurrentMoE: unknown pipeline %q", entry)
	}
	if workgroups[0] == 0 || workgroups[1] == 0 || workgroups[2] == 0 {
		return fmt.Errorf("webgpu recurrentMoE: invalid workgroup grid %v", workgroups)
	}
	var raw [RecurrentMoEUniformBytes]byte
	if err := uniforms.Encode(raw[:]); err != nil {
		return err
	}
	return ErrWebGPUDeviceUnavailable
}

// Close marks the host-side session closed.
func (s *RecurrentMoEResidentSession) Close() {
	if s != nil {
		s.closed = true
	}
}
