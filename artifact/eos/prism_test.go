//go:build !wasm

package eos

import "testing"

func TestPrismSourceForKernelVariant(t *testing.T) {
	src, err := PrismSourceForKernelVariant("embed_kernel", KernelVariant{
		Backend: BackendWebGPU,
		Entry:   "embed_kernel_webgpu",
		Source:  "@compute @workgroup_size(1) fn embed_kernel_webgpu() {}",
	})
	if err != nil {
		t.Fatalf("PrismSourceForKernelVariant: %v", err)
	}
	if src.Name != "embed_kernel" || string(src.Backend) != string(BackendWebGPU) || src.Entry != "embed_kernel_webgpu" {
		t.Fatalf("unexpected Prism source descriptor: %+v", src)
	}
}
