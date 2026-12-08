//go:build (linux || windows) && cgo

package main

import (
	"context"

	eos "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/backends/vulkan"
)

func openQwen4VulkanResident(ctx context.Context, cfg eos.Qwen4TextConfig,
	packing backend.ExpertPacking, read backend.ExpertBankReader, normBytes int) (openedQwen4Resident, error) {
	resident, err := vulkan.NewQwen4Resident(ctx, cfg.HiddenSize, cfg.ExpertWidth, cfg.ExpertsPerToken,
		cfg.NumLayers, cfg.NumExperts, packing, eos.Qwen4TQ3Spec(), read, normBytes)
	if err != nil {
		return openedQwen4Resident{}, err
	}
	s := resident.Stats()
	return openedQwen4Resident{
		device:        resident,
		activeBackend: "vulkan_resident",
		stats: qwen4ResidentStats{
			ResidentExpertBytes: s.ResidentExpertBytes,
			StartupExpertBytes:  s.StartupExpertBytes,
			ReusedExpertBytes:   s.ReusedExpertBytes,
			TQ3NormBytes:        s.TQ3NormBytes,
		},
		statsFn: func() any { return resident.Stats() },
	}, nil
}
