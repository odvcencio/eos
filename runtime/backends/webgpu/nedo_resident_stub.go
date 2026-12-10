//go:build !js || !wasm

package webgpu

import (
	"context"
	"fmt"
)

type nedoGPUResources struct {
	packedWeightCount int
	bound             bool
}

func (s *NeDOResidentSession) initGPU(_ context.Context, _ any, flatWeights []float32) error {
	s.gpu.packedWeightCount = len(flatWeights)
	return nil
}

// HasDevice reports false on non-js/wasm host builds where no live browser
// WebGPU device runtime is bound.
func (s *NeDOResidentSession) HasDevice() bool {
	return false
}

// Bind validates the caller-owned buffer handles on host builds.
func (s *NeDOResidentSession) Bind(buf NeDOResidentBuffers) error {
	if s == nil || s.closed {
		return fmt.Errorf("webgpu nedo: session is closed or nil")
	}
	if err := buf.Validate(); err != nil {
		return err
	}
	s.gpu.bound = true
	return nil
}

// RecordOnto validates the encoder, buffers, and vertex bounds on host builds,
// then returns ErrWebGPUDeviceUnavailable since no live GPUCommandEncoder exists
// off js/wasm.
func (s *NeDOResidentSession) RecordOnto(encoder any, buf NeDOResidentBuffers, numVerts uint32) error {
	if s == nil || s.closed {
		return fmt.Errorf("webgpu nedo: session is closed or nil")
	}
	if encoder == nil {
		return fmt.Errorf("webgpu nedo: encoder is nil")
	}
	if err := buf.Validate(); err != nil {
		return err
	}
	if numVerts == 0 || numVerts > s.maxVerts {
		return fmt.Errorf("webgpu nedo: numVerts %d out of range [1, %d]", numVerts, s.maxVerts)
	}
	return ErrWebGPUDeviceUnavailable
}

// Close marks the host-side session closed.
func (s *NeDOResidentSession) Close() {
	if s == nil {
		return
	}
	s.closed = true
	s.gpu.bound = false
	s.lastNumVerts = 0
}
