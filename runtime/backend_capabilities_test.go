package eosruntime

import (
	"runtime"
	"testing"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/backends/vulkan"
)

func TestBackendCapabilities(t *testing.T) {
	reports := ProbeBackendCapabilities()
	kinds := []eosartifact.BackendKind{"cpu", eosartifact.BackendCUDA, eosartifact.BackendMetal, eosartifact.BackendVulkan, eosartifact.BackendWebGPU, eosartifact.BackendDirectML}
	if len(reports) != len(kinds) {
		t.Fatalf("got %d reports, want %d", len(reports), len(kinds))
	}
	for i, kind := range kinds {
		r := reports[i]
		if r.Backend != kind || r.Notes == "" {
			t.Fatalf("invalid report at %d: %+v", i, r)
		}
		if (r.Available && !r.Compiled) || (r.FallbackOnly && r.Available) ||
			((r.MatMulAccel || r.BERTFastAccel || r.DecoderAccel) && !r.Available) {
			t.Fatalf("inconsistent report: %+v", r)
		}
		if kind != eosartifact.BackendCUDA && (r.BERTFastAccel || r.DecoderAccel != (r.HardwareGPU && backend.PortableDecoderRegistered(kind))) {
			t.Fatalf("unexpected dedicated engine: %+v", r)
		}
		switch kind {
		case "cpu":
			if !r.Available || r.FallbackOnly || r.MatMulAccel {
				t.Fatalf("host reference: %+v", r)
			}
		case eosartifact.BackendDirectML:
			if !r.FallbackOnly || r.Compiled || r.MatMulAccel {
				t.Fatalf("DirectML: %+v", r)
			}
		case eosartifact.BackendVulkan:
			if r.Compiled != vulkan.MatMulCompiled || r.Available != r.MatMulAccel || r.FallbackOnly == r.Available || (r.Available && r.DeviceName == "") {
				t.Fatalf("Vulkan: %+v", r)
			}
			// Compare against the factory rather than an assumption about the machine.
			accel, err := vulkan.NewMatMulAccelerator()
			if accel != nil {
				defer accel.Close()
			}
			if r.Available != (err == nil && accel != nil) {
				t.Fatalf("Vulkan probe disagrees with factory: %+v, %v", r, err)
			}
		case eosartifact.BackendCUDA:
			if !cudaNativeRuntimeTestsAvailable && r.Compiled {
				t.Fatalf("CUDA stub reported as native: %+v", r)
			}
		case eosartifact.BackendMetal:
			if runtime.GOOS != "darwin" && r.Compiled {
				t.Fatalf("Metal stub reported as native: %+v", r)
			}
		case eosartifact.BackendWebGPU:
			if runtime.GOOS != "js" && (r.Compiled || !r.FallbackOnly) {
				t.Fatalf("WebGPU stub reported as native: %+v", r)
			}
		}
	}
}
