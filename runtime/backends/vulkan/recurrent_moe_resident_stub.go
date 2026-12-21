//go:build !((linux || windows) && cgo)

package vulkan

import (
	"context"
	"fmt"
	"math"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

// RecurrentMoEResidentStats reports Vulkan resident RecurrentMoE memory and execution telemetry.
type RecurrentMoEResidentStats struct {
	Device                 string
	Packing                backend.ExpertPacking
	TQ3NormBytes           int
	ResidentExpertBytes    uint64
	StartupExpertBytes     uint64
	ReusedExpertBytes      uint64
	ResidentVocabHeadBytes uint64
	TotalDeviceBufferBytes uint64
	ExpertEvaluations      uint64
	RoutedDecodeTokens     uint64
	RoutedDecodeNanos      uint64
	VocabHeadEvaluations   uint64
	UsingSubgroups         bool
	SubgroupSize           uint32
}

// RecurrentMoEResident is unavailable on non-Vulkan or cgo-disabled builds.
type RecurrentMoEResident struct {
	gateSoftcap, upSoftcap float32
}

var _ backend.ResidentSoftcapExecutor = (*RecurrentMoEResident)(nil)

// Sets SwiGLU softcap values.
func (v *RecurrentMoEResident) SetSoftcaps(gateSoftcap, upSoftcap float32) error {
	if v == nil || math.IsNaN(float64(gateSoftcap)) || math.IsNaN(float64(upSoftcap)) ||
		math.IsInf(float64(gateSoftcap), 0) || math.IsInf(float64(upSoftcap), 0) ||
		gateSoftcap < 0 || upSoftcap < 0 {
		return fmt.Errorf("invalid Vulkan softcap values gate=%g up=%g", gateSoftcap, upSoftcap)
	}
	v.gateSoftcap = gateSoftcap
	v.upSoftcap = upSoftcap
	return nil
}

func NewRecurrentMoEResident(_ context.Context, _, _, _, _, _ int, _ backend.ExpertPacking,
	_ turboquant.QuantizerSpec, _ backend.ExpertBankReader, _ int) (*RecurrentMoEResident, error) {
	return nil, fmt.Errorf("Vulkan RecurrentMoE resident backend requires Linux or Windows with cgo")
}

func (*RecurrentMoEResident) Close() error              { return nil }
func (*RecurrentMoEResident) Stats() RecurrentMoEResidentStats { return RecurrentMoEResidentStats{} }
