//go:build !((linux && (amd64 || arm64)) || (windows && amd64))

package cuda

import (
	"fmt"

	"m31labs.dev/eos/runtime/backend"
)

var _ backend.LoopedMoEDeviceExecutor = (*ResidentExperts)(nil)
var _ backend.LoopedMoEFastExecutor = (*ResidentExperts)(nil)
var _ backend.LoopedMoETopKExecutor = (*ResidentExperts)(nil)
var _ backend.LoopedMoEBatchPrefillExecutor = (*ResidentExperts)(nil)

const loopedStubUnavailable = "looped CUDA device requires Linux"

type loopedLoRAStubHandle struct {
	id     string
	digest string
	bytes  int
}

func (h *loopedLoRAStubHandle) AdapterID() string  { return h.id }
func (h *loopedLoRAStubHandle) Digest() string     { return h.digest }
func (h *loopedLoRAStubHandle) DeviceBytes() int   { return h.bytes }
func (h *loopedLoRAStubHandle) Release() error     { return nil }

func (*ResidentExperts) InitLoopedDevice(backend.LoopedModelDeviceConfig) error {
	return fmt.Errorf(loopedStubUnavailable)
}

func (*ResidentExperts) LoadLoopedDenseLayer(backend.LoopedLayerDenseWeightsQ4) error {
	return fmt.Errorf(loopedStubUnavailable)
}

func (*ResidentExperts) LoadLoopedLoRA(backend.MoELoRAWeights) (backend.MoELoRAHandle, error) {
	return nil, fmt.Errorf(loopedStubUnavailable)
}

func (*ResidentExperts) SetActiveLoopedLoRA(backend.MoELoRAHandle) error {
	return fmt.Errorf(loopedStubUnavailable)
}

func (*ResidentExperts) ResetLoopedStateGPU() error {
	return fmt.Errorf(loopedStubUnavailable)
}

func (*ResidentExperts) ForwardLoopedTokenGPU([]float32, bool, []float32, int) (int32, error) {
	return 0, fmt.Errorf(loopedStubUnavailable)
}

// Fast prefill stub unavailable.
func (*ResidentExperts) PrefillLoopedTokenGPU([]float32, int) error {
	return fmt.Errorf(loopedStubUnavailable)
}

// Fast greedy decode stub unavailable.
func (*ResidentExperts) DecodeGreedyLoopedTokenGPU([]float32, int) (int32, error) {
	return 0, fmt.Errorf(loopedStubUnavailable)
}

// Top-K decode stub unavailable.
func (*ResidentExperts) DecodeTopKLoopedTokenGPU([]float32, int) (backend.LoopedTopKResult, error) {
	return backend.LoopedTopKResult{}, fmt.Errorf(loopedStubUnavailable)
}

// Batched prefill stub unavailable.
func (*ResidentExperts) PrefillLoopedTokensGPU([][]float32, int) error {
	return fmt.Errorf(loopedStubUnavailable)
}

func (*ResidentExperts) SnapshotLoopedStateGPU() (*backend.LoopedMoEStateSnapshot, error) {
	return nil, fmt.Errorf(loopedStubUnavailable)
}

func (*ResidentExperts) RestoreLoopedStateGPU(*backend.LoopedMoEStateSnapshot) error {
	return fmt.Errorf(loopedStubUnavailable)
}
