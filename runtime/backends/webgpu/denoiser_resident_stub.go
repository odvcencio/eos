//go:build !js || !wasm

package webgpu

import (
	"context"
	"fmt"
	"os"
	"path/filepath"

	"m31labs.dev/eos/runtime/imagerestore"
)

type denoiserGPUResources struct {
	bound bool
}

func (s *DenoiserResidentSession) initGPU(_ context.Context, _ any) error {
	return nil
}

// HasDevice reports false on non-js/wasm host builds where no live browser
// WebGPU device runtime is bound.
func (s *DenoiserResidentSession) HasDevice() bool {
	return false
}

// Bind validates caller-owned buffer handles on host builds.
func (s *DenoiserResidentSession) Bind(bindings DenoiserBindings) error {
	if s == nil || s.closed {
		return fmt.Errorf("webgpu denoiser: session is closed or nil")
	}
	if err := bindings.Validate(s.cfg); err != nil {
		return err
	}
	s.gpu.bound = true
	return nil
}

// RecordOnto validates the encoder, bindings, and frame bounds on host builds,
// then returns ErrWebGPUDeviceUnavailable since no live GPUCommandEncoder exists
// off js/wasm.
func (s *DenoiserResidentSession) RecordOnto(encoder any, bindings DenoiserBindings, width, height uint32) error {
	if s == nil || s.closed {
		return fmt.Errorf("webgpu denoiser: session is closed or nil")
	}
	if encoder == nil {
		return fmt.Errorf("webgpu denoiser: encoder is nil")
	}
	if err := bindings.Validate(s.cfg); err != nil {
		return err
	}
	if width == 0 || height == 0 || width > s.cfg.MaxWidth || height > s.cfg.MaxHeight {
		return fmt.Errorf("webgpu denoiser: dimensions %dx%d out of [1..%d, 1..%d]",
			width, height, s.cfg.MaxWidth, s.cfg.MaxHeight)
	}
	return ErrWebGPUDeviceUnavailable
}

// Close marks the host-side session closed.
func (s *DenoiserResidentSession) Close() {
	if s == nil {
		return
	}
	s.closed = true
	s.gpu.bound = false
	s.uniformsValid = false
}

func decodeSealedDenoiserBytes(sealed []byte) (*imagerestore.Model, error) {
	dir, err := os.MkdirTemp("", "eos-denoiser-mll-*")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(dir)
	p := filepath.Join(dir, "model.mll")
	if err := os.WriteFile(p, sealed, 0o600); err != nil {
		return nil, err
	}
	return imagerestore.Read(p)
}
