//go:build !js || !wasm

package webgpu

import (
	"context"
	"fmt"
)

type nrcGPUResources struct {
	packedWeightCount int
	queryBound        bool
	trainBound        bool
}

func (s *NRCResidentSession) initGPU(_ context.Context, _ any, flatWeights []float32) error {
	s.gpu.packedWeightCount = len(flatWeights)
	return nil
}

// HasDevice reports false on non-js/wasm host builds.
func (s *NRCResidentSession) HasDevice() bool { return false }

// BindQuery validates caller-owned query buffer handles on host builds.
func (s *NRCResidentSession) BindQuery(bindings NRCQueryBindings) error {
	if s == nil || s.closed {
		return fmt.Errorf("webgpu nrc: session is closed or nil")
	}
	if err := bindings.Validate(); err != nil {
		return err
	}
	s.gpu.queryBound = true
	return nil
}

// BindTrain validates caller-owned training buffer handles on host builds.
func (s *NRCResidentSession) BindTrain(bindings NRCTrainBindings) error {
	if s == nil || s.closed {
		return fmt.Errorf("webgpu nrc: session is closed or nil")
	}
	if err := bindings.Validate(); err != nil {
		return err
	}
	s.gpu.trainBound = true
	return nil
}

// RecordQueryOnto validates query inputs on host builds, returning ErrWebGPUDeviceUnavailable.
func (s *NRCResidentSession) RecordQueryOnto(encoder any, bindings NRCQueryBindings, numQueries uint32) error {
	if s == nil || s.closed {
		return fmt.Errorf("webgpu nrc: session is closed or nil")
	}
	if encoder == nil {
		return fmt.Errorf("webgpu nrc: encoder is nil")
	}
	if err := bindings.Validate(); err != nil {
		return err
	}
	if numQueries == 0 || numQueries > s.maxQueries {
		return fmt.Errorf("webgpu nrc: numQueries %d out of range [1, %d]", numQueries, s.maxQueries)
	}
	return ErrWebGPUDeviceUnavailable
}

// RecordTrainStepOnto validates training inputs on host builds, returning ErrWebGPUDeviceUnavailable.
func (s *NRCResidentSession) RecordTrainStepOnto(encoder any, bindings NRCTrainBindings, numSamples uint32, _ float32) error {
	if s == nil || s.closed {
		return fmt.Errorf("webgpu nrc: session is closed or nil")
	}
	if encoder == nil {
		return fmt.Errorf("webgpu nrc: encoder is nil")
	}
	if err := bindings.Validate(); err != nil {
		return err
	}
	if numSamples == 0 || numSamples > s.maxTrainSamples {
		return fmt.Errorf("webgpu nrc: numSamples %d out of range [1, %d]", numSamples, s.maxTrainSamples)
	}
	return ErrWebGPUDeviceUnavailable
}

// Close marks the host-side session closed.
func (s *NRCResidentSession) Close() {
	if s == nil {
		return
	}
	s.closed = true
	s.gpu.queryBound = false
	s.gpu.trainBound = false
}
