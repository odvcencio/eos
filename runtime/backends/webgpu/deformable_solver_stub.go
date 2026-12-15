//go:build !js || !wasm

package webgpu

import (
	"context"
	"fmt"
)

type deformableGPUResources struct {
	uniformPack DeformableFrameUniforms
}

func (s *DeformableGPUSolver) initGPU(_ context.Context, _ any) error {
	return nil
}

// HasDevice reports false on non-js/wasm host builds where no live browser
// WebGPU device runtime is bound.
func (s *DeformableGPUSolver) HasDevice() bool {
	return false
}

// HasStrainWrinkle reports false on non-js/wasm host builds.
func (s *DeformableGPUSolver) HasStrainWrinkle() bool {
	return false
}

// CompiledPipelineCount reports 0 on host builds without a live WebGPU device.
func (s *DeformableGPUSolver) CompiledPipelineCount() int {
	return 0
}

// PositionsBuffer returns nil on host builds where no live WebGPU GPUBuffer exists.
func (s *DeformableGPUSolver) PositionsBuffer() any {
	return nil
}

// NormalsBuffer returns nil on host builds where no live WebGPU GPUBuffer exists.
func (s *DeformableGPUSolver) NormalsBuffer() any {
	return nil
}

// PrevPositionsBuffer returns nil on host builds where no live WebGPU GPUBuffer exists.
func (s *DeformableGPUSolver) PrevPositionsBuffer() any {
	return nil
}

// StrainAOBuffer returns nil on host builds where no live WebGPU GPUBuffer exists.
func (s *DeformableGPUSolver) StrainAOBuffer() any {
	return nil
}

// GradientsBuffer returns nil on host builds where no live WebGPU GPUBuffer exists.
func (s *DeformableGPUSolver) GradientsBuffer() any {
	return nil
}

// ScaleStateBuffer returns nil on host builds where no live WebGPU GPUBuffer exists.
func (s *DeformableGPUSolver) ScaleStateBuffer() any {
	return nil
}

// CollidersBuffer returns nil on host builds where no live WebGPU GPUBuffer exists.
func (s *DeformableGPUSolver) CollidersBuffer() any {
	return nil
}

// RecordFrame validates solver state, encoder, frame parameters, dispatch plan,
// and packs all 14 Elio uniform structs on host builds before returning
// ErrWebGPUDeviceUnavailable.
func (s *DeformableGPUSolver) RecordFrame(encoder any, params DeformableFrameParams) error {
	if s == nil {
		return fmt.Errorf("webgpu deformable: nil solver")
	}
	s.mu.RLock()
	closed := s.closed
	solverCfg := s.solverCfg
	s.mu.RUnlock()
	if closed {
		return fmt.Errorf("webgpu deformable: solver is closed")
	}
	if encoder == nil {
		return fmt.Errorf("webgpu deformable: encoder is nil")
	}
	if err := params.Validate(); err != nil {
		return err
	}
	if _, err := s.DispatchPlan(params); err != nil {
		return err
	}
	if params.WrinkleGain <= 0 {
		params.WrinkleGain = solverCfg.WrinkleGain
	}
	if params.StretchGain <= 0 {
		params.StretchGain = solverCfg.StretchGain
	}
	if params.AOStrength <= 0 {
		params.AOStrength = solverCfg.AOStrength
	}
	PackDeformableFrameUniforms(&s.gpu.uniformPack, s.cfg, s.mesh, params)
	return ErrWebGPUDeviceUnavailable
}

// Close marks the host-side solver and embedded NeDOResidentSession closed.
func (s *DeformableGPUSolver) Close() {
	if s == nil {
		return
	}
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return
	}
	s.closed = true
	s.mu.Unlock()
	if s.nedo != nil {
		s.nedo.Close()
	}
}
