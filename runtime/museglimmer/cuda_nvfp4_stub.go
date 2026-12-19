//go:build !(linux && (amd64 || arm64))

package museglimmer

import "errors"

var ErrCUDAUnavailable = errors.New("museglimmer: CUDA runtime/driver unavailable")

type CUDAHardwareInfo struct {
	Available      bool   `json:"available"`
	DeviceName     string `json:"device_name"`
	SMMajor        int    `json:"sm_major"`
	SMMinor        int    `json:"sm_minor"`
	FreeVRAMBytes  uint64 `json:"free_vram_bytes"`
	TotalVRAMBytes uint64 `json:"total_vram_bytes"`
}

type LayerBenchResult struct {
	DeviceName              string  `json:"device_name"`
	SMMajor                 int     `json:"sm_major"`
	SMMinor                 int     `json:"sm_minor"`
	Hidden                  int     `json:"hidden"`
	Inter                   int     `json:"inter"`
	Tokens                  int     `json:"tokens"`
	Iters                   int     `json:"iters"`
	LayerWeightMiB          float64 `json:"layer_weight_mib"`
	ElapsedMS               float64 `json:"elapsed_ms"`
	MSPerLayer              float64 `json:"ms_per_layer"`
	Projected52LayerTokPerS float64 `json:"projected_52_layer_tok_per_sec"`
	EffectiveGBPerSec       float64 `json:"effective_gb_per_sec"`
}

type CUDANVFP4Runner struct{}

func QueryCUDAHardware(device int) (CUDAHardwareInfo, error) {
	return CUDAHardwareInfo{}, ErrCUDAUnavailable
}
func NewCUDANVFP4Runner(device int) (*CUDANVFP4Runner, error) { return nil, ErrCUDAUnavailable }
func (r *CUDANVFP4Runner) Info() CUDAHardwareInfo             { return CUDAHardwareInfo{} }
func (r *CUDANVFP4Runner) MatMul(wCodes, wScales []byte, wGlobalScale float32, x []float32, rows, cols, tokens int) ([]float32, error) {
	return nil, ErrCUDAUnavailable
}
func (r *CUDANVFP4Runner) BenchmarkGlimmerLayer(hidden, inter, tokens, iters int) (LayerBenchResult, error) {
	return LayerBenchResult{}, ErrCUDAUnavailable
}
func (r *CUDANVFP4Runner) Close() error { return nil }
