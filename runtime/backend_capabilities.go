package eosruntime

import (
	"runtime"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/backends/vulkan"
)

// BackendCapabilityReport describes native execution in this process.
// Compiled excludes host-only shims. Available means the host reference or a
// device could be opened. DeviceName is empty when the driver does not expose it.
// MatMulAccel is the standalone matmul interface. BERTFastAccel and DecoderAccel
// identify dedicated model engines on a live backend; model shape, precision
// and device architecture still determine whether a particular load uses them.
// FallbackOnly means that Eos can currently offer only host execution.
type BackendCapabilityReport struct {
	Backend       eosartifact.BackendKind
	Compiled      bool
	Available     bool
	DeviceName    string
	DeviceType    string
	HardwareGPU   bool
	MatMulAccel   bool
	BERTFastAccel bool
	DecoderAccel  bool
	FallbackOnly  bool
	Notes         string
}

// ProbeBackendCapabilities reports each backend in a stable order. It releases
// probe resources before returning and leaves optional CUDA linkage to the caller.
func ProbeBackendCapabilities() []BackendCapabilityReport {
	cpu := BackendCapabilityReport{Backend: "cpu", Compiled: true, Available: true, DeviceName: runtime.GOARCH, Notes: "Host reference implementation."}
	cuda := probeMatMulBackend(eosartifact.BackendCUDA)
	if cuda.Available && backend.FastDecoderRegistered() {
		cuda.DecoderAccel = true
		cuda.BERTFastAccel = true
		cuda.Notes = "CUDA matmul and dedicated model engines are linked. Fast BERT requires a compatible model and BF16 or TF32 on compute capability 8.0 or newer."
	}
	metal := probeMatMulBackend(eosartifact.BackendMetal)
	if metal.HardwareGPU && backend.PortableDecoderRegistered(eosartifact.BackendMetal) {
		metal.DecoderAccel = true
		metal.Notes = "Metal matmul and the packed-weight decoder are available."
	}
	vk := probeMatMulBackend(eosartifact.BackendVulkan)
	vk.Compiled = vulkan.MatMulCompiled
	switch {
	case vk.Available && vk.HardwareGPU:
		vk.Notes = "Vulkan GPU executes plan matmul and supported row operations. Other operations use host fallback."
		if backend.PortableDecoderRegistered(eosartifact.BackendVulkan) {
			vk.DecoderAccel = true
			vk.Notes = "Vulkan plan compute and the packed-weight decoder are available."
		}
	case vk.Available:
		vk.Notes = "Vulkan compute adapter is not a GPU. Plan dispatch is accounted for as software execution."
	case !vk.Compiled:
		vk.Notes = "Native Vulkan compute requires a Linux or Windows build with cgo."
	case vk.Notes == noMatMulImplementation:
		vk.Notes = "No Vulkan 1.1 compute device or loader available."
	}
	web := probeMatMulBackend(eosartifact.BackendWebGPU)
	if runtime.GOOS == "js" && runtime.GOARCH == "wasm" {
		web.Compiled = true
		name, ok, err := vulkan.ProbeBrowserAdapter()
		if ok {
			web.DeviceName = name
			web.Available = true
			web.FallbackOnly = false
			web.Notes = "Browser WebGPU device opened for supported plan operations."
		} else if !web.Available {
			web.Notes = "Browser did not provide a WebGPU device."
			if err != nil {
				web.Notes = err.Error()
			}
		}
	}
	directML := BackendCapabilityReport{Backend: eosartifact.BackendDirectML, FallbackOnly: true, Notes: "DirectML plans execute on the host."}
	return []BackendCapabilityReport{cpu, cuda, metal, vk, web, directML}
}

const noMatMulImplementation = "Native matmul implementation is not linked for this build."

func probeMatMulBackend(kind eosartifact.BackendKind) BackendCapabilityReport {
	r := BackendCapabilityReport{Backend: kind, FallbackOnly: true, Notes: noMatMulImplementation}
	accel, err := backend.ProbeMatMulAccelerator(kind)
	if err != nil {
		r.Compiled = true
		r.Notes = err.Error()
		return r
	}
	if accel == nil {
		return r
	}
	defer accel.Close()
	r.Compiled = true
	r.Available = true
	r.MatMulAccel = true
	r.FallbackOnly = false
	r.Notes = "Native matmul accelerator opened."
	r.HardwareGPU = kind == eosartifact.BackendCUDA || kind == eosartifact.BackendMetal
	if classified, ok := accel.(interface {
		DeviceType() string
		HardwareGPU() bool
	}); ok {
		r.DeviceType, r.HardwareGPU = classified.DeviceType(), classified.HardwareGPU()
	}
	if named, ok := accel.(interface{ DeviceName() string }); ok {
		r.DeviceName = named.DeviceName()
	}
	return r
}
