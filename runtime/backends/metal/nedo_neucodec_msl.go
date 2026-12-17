package metal

import (
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
)

// MetalKernelSpec describes an embedded Metal compute kernel source and entry point.
type MetalKernelSpec struct {
	Name   string
	Entry  string
	Source string
}

// SourceHash returns the lowercase hexadecimal SHA-256 of Source.
func (s MetalKernelSpec) SourceHash() string {
	sum := sha256.Sum256([]byte(s.Source))
	return hex.EncodeToString(sum[:])
}

//go:embed nedo_metal.metal
var nedoMetalSource string

//go:embed neucodec_metal.metal
var neuCodecMetalSource string

// NeDOMetalKernels returns the NeDO Metal kernel entry points.
func NeDOMetalKernels() []MetalKernelSpec {
	entries := []string{"nedo_rms_reduce", "nedo_csr_aggregate", "nedo_mlp_relu", "nedo_direction_scale"}
	kernels := make([]MetalKernelSpec, len(entries))
	for i, entry := range entries {
		kernels[i] = MetalKernelSpec{Name: entry, Entry: entry, Source: nedoMetalSource}
	}
	return kernels
}

// NeuCodecMetalKernels returns the NeuCodec Metal kernel entry points.
func NeuCodecMetalKernels() []MetalKernelSpec {
	entries := []string{"neucodec_conv1d", "neucodec_snake_act", "neucodec_istft_overlap_add"}
	kernels := make([]MetalKernelSpec, len(entries))
	for i, entry := range entries {
		kernels[i] = MetalKernelSpec{Name: entry, Entry: entry, Source: neuCodecMetalSource}
	}
	return kernels
}

// LookupNeDOMetalKernel returns the NeDO kernel with the given name.
func LookupNeDOMetalKernel(name string) (MetalKernelSpec, bool) {
	for _, spec := range NeDOMetalKernels() {
		if spec.Name == name {
			return spec, true
		}
	}
	return MetalKernelSpec{}, false
}

// LookupNeuCodecMetalKernel returns the NeuCodec kernel with the given name.
func LookupNeuCodecMetalKernel(name string) (MetalKernelSpec, bool) {
	for _, spec := range NeuCodecMetalKernels() {
		if spec.Name == name {
			return spec, true
		}
	}
	return MetalKernelSpec{}, false
}
