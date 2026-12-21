//go:build !((linux || windows) && cgo)

package vulkan

import "fmt"

// GlimmerNVFP4Compiled reports whether this build includes native Vulkan NVFP4 + Q4 KV compute.
const GlimmerNVFP4Compiled = false

// GlimmerNVFP4 is unavailable on non-Vulkan or cgo-disabled builds.
type GlimmerNVFP4 struct{}

func NewGlimmerNVFP4() (*GlimmerNVFP4, error) {
	return nil, fmt.Errorf("Vulkan Glimmer NVFP4 backend requires Linux or Windows with cgo")
}

func (*GlimmerNVFP4) Close()               {}
func (*GlimmerNVFP4) DeviceName() string   { return "" }
func (*GlimmerNVFP4) UsingSubgroups() bool { return false }
func (*GlimmerNVFP4) SubgroupSize() uint32 { return 0 }

func (*GlimmerNVFP4) NVFP4Linear(_, _ []byte, _ float32, _ []float32, _, _, _ int) ([]float32, error) {
	return nil, fmt.Errorf("Vulkan Glimmer NVFP4 backend requires Linux or Windows with cgo")
}

func (*GlimmerNVFP4) Q4KVGQADecode(_, _, _, _ []byte, _ []float32, _, _, _, _, _, _, _ int, _ float32) ([]float32, error) {
	return nil, fmt.Errorf("Vulkan Glimmer NVFP4 backend requires Linux or Windows with cgo")
}
