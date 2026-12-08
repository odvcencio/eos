//go:build !((linux || windows) && cgo)

package vulkan

import (
	"context"
	"fmt"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

// Qwen4ResidentStats reports Vulkan resident Qwen4 memory and execution telemetry.
type Qwen4ResidentStats struct {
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
}

// Qwen4Resident is unavailable on non-Vulkan or cgo-disabled builds.
type Qwen4Resident struct{}

func NewQwen4Resident(_ context.Context, _, _, _, _, _ int, _ backend.ExpertPacking,
	_ turboquant.QuantizerSpec, _ backend.ExpertBankReader, _ int) (*Qwen4Resident, error) {
	return nil, fmt.Errorf("Vulkan Qwen4 resident backend requires Linux or Windows with cgo")
}

func (*Qwen4Resident) Close() error              { return nil }
func (*Qwen4Resident) Stats() Qwen4ResidentStats { return Qwen4ResidentStats{} }
