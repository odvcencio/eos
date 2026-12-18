//go:build wasm

package eos

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"strings"
)

// ValidateKernelVariantSource checks the required source fields without relying on Prism.
func ValidateKernelVariantSource(kernelName string, variant KernelVariant) error {
	switch variant.Backend {
	case BackendCUDA, BackendMetal, BackendVulkan, BackendDirectML, BackendWebGPU:
	default:
		return fmt.Errorf("unsupported backend %q", variant.Backend)
	}
	if variant.Entry == "" {
		return fmt.Errorf("kernel %q variant entry is required for backend %q", kernelName, variant.Backend)
	}
	if variant.Source == "" {
		return fmt.Errorf("kernel %q variant source is required for backend %q", kernelName, variant.Backend)
	}
	if !strings.Contains(variant.Source, variant.Entry) {
		return fmt.Errorf("kernel %q variant source does not contain entry %q", kernelName, variant.Entry)
	}
	return nil
}

// ValidateKernelVariant validates source plus typed ABI and offline image metadata.
func ValidateKernelVariant(kernelName string, variant KernelVariant) error {
	if err := ValidateKernelVariantSource(kernelName, variant); err != nil {
		return err
	}
	if err := validateKernelABI(kernelName, variant); err != nil {
		return err
	}
	if variant.ABI != nil {
		sum := sha256.Sum256([]byte(variant.Source))
		if !strings.EqualFold(variant.ABI.SourceSHA256, hex.EncodeToString(sum[:])) {
			return fmt.Errorf("kernel %q variant ABI source hash does not match source", kernelName)
		}
	}
	return validateKernelBinary(kernelName, variant)
}

// ValidateKernelSources checks every backend-specific kernel source in mod.
func ValidateKernelSources(mod *Module) error {
	if mod == nil {
		return fmt.Errorf("nil module")
	}
	for _, kernel := range mod.Kernels {
		for _, variant := range kernel.Variants {
			if err := ValidateKernelVariantSource(kernel.Name, variant); err != nil {
				return err
			}
		}
	}
	return nil
}
