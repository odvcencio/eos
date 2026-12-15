//go:build !linux || !cgo

package cuda

import (
	"fmt"

	"m31labs.dev/eos/runtime/imagerestore"
)

type TinyDenoiser struct{}

func NewTinyDenoiser(_ *imagerestore.Model, _, _ int) (*TinyDenoiser, error) {
	return nil, fmt.Errorf("native CUDA denoising requires Linux with cgo and CUDA")
}

func NewTinyDenoiserWithStrength(_ *imagerestore.Model, _, _ int, _ float32, _ *imagerestore.StrengthController) (*TinyDenoiser, error) {
	return NewTinyDenoiser(nil, 0, 0)
}

func (d *TinyDenoiser) DeviceBytes() int64 { return 0 }

func (d *TinyDenoiser) RunRGB(_ []byte, _ []float32) error {
	return fmt.Errorf("native CUDA denoising requires Linux with cgo and CUDA")
}

func (d *TinyDenoiser) Close() {}
