//go:build !((linux || windows) && cgo)

package vulkan

import (
	"fmt"

	"m31labs.dev/eos/runtime/backend"
)

var (
	_ backend.LoopedMoEDeviceExecutor   = (*RecurrentMoEResident)(nil)
	_ backend.LoopedMoETrainAccelerator = (*RecurrentMoEResident)(nil)
)

func vkLoopedStubErr() error {
	return fmt.Errorf("Vulkan looped MoE requires Linux or Windows with cgo")
}

// Initializes looped device model state.
func (*RecurrentMoEResident) InitLoopedDevice(backend.LoopedModelDeviceConfig) error {
	return vkLoopedStubErr()
}

// Loads one dense looped layer.
func (*RecurrentMoEResident) LoadLoopedDenseLayer(backend.LoopedLayerDenseWeightsQ4) error {
	return vkLoopedStubErr()
}

// Uploads a generalized needle adapter.
func (*RecurrentMoEResident) LoadLoopedLoRA(backend.MoELoRAWeights) (backend.MoELoRAHandle, error) {
	return nil, vkLoopedStubErr()
}

// Activates a previously loaded adapter.
func (*RecurrentMoEResident) SetActiveLoopedLoRA(backend.MoELoRAHandle) error {
	return vkLoopedStubErr()
}

// Clears recurrent device state.
func (*RecurrentMoEResident) ResetLoopedStateGPU() error { return vkLoopedStubErr() }

// Advances one token on device.
func (*RecurrentMoEResident) ForwardLoopedTokenGPU([]float32, bool, []float32, int) (int32, error) {
	return 0, vkLoopedStubErr()
}

// Captures recurrent device state.
func (*RecurrentMoEResident) SnapshotLoopedStateGPU() (*backend.LoopedMoEStateSnapshot, error) {
	return nil, vkLoopedStubErr()
}

// Restores recurrent device state.
func (*RecurrentMoEResident) RestoreLoopedStateGPU(*backend.LoopedMoEStateSnapshot) error {
	return vkLoopedStubErr()
}

// Returns train backend name.
func (*RecurrentMoEResident) TrainBackendName() string { return "vulkan" }

// Accumulates scaled low-rank forward output.
func (*RecurrentMoEResident) LoRAForwardBatch(x, a, b, dst []float32, batch, inDim, outDim, rank int, scale float32) error {
	return vkLoopedLoRAForwardHost(x, a, b, dst, batch, inDim, outDim, rank, scale)
}

// Accumulates low-rank parameter and input gradients.
func (*RecurrentMoEResident) LoRABackwardBatch(x, dy, a, b, dA, dB, dx []float32, batch, inDim, outDim, rank int, scale float32) error {
	return vkLoopedLoRABackwardHost(x, dy, a, b, dA, dB, dx, batch, inDim, outDim, rank, scale)
}

// Applies one AdamW optimizer step.
func (*RecurrentMoEResident) AdamWUpdate(param, grad, m, v []float32, lr, beta1, beta2, eps, weightDecay float32, step int) error {
	return vkLoopedAdamWHost(param, grad, m, v, lr, beta1, beta2, eps, weightDecay, step)
}

// Computes CE, KL gradients and losses.
func (*RecurrentMoEResident) CrossEntropyKLBackward(logits, baseLogits []float32, targets []int32, mask []uint8, lambdaKL float32, dLogits []float32) (float64, float64, int, error) {
	return vkLoopedCrossEntropyKLHost(logits, baseLogits, targets, mask, lambdaKL, dLogits)
}
