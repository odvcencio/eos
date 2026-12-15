//go:build (linux || windows) && cgo

package main

import (
	"context"
	"fmt"

	"m31labs.dev/eos/internal/moecheckpoint"
	eos "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/backends/vulkan"
)

// openMoEVulkanResident loads LoopedMoE expert banks onto a Vulkan resident
// device. The Vulkan resident also implements the LoopedMoE device executor.
func openMoEVulkanResident(ctx context.Context, source *moecheckpoint.Source, device, hidden, expertWidth, topK, numLayers, numExperts int, packing backend.ExpertPacking, normBytes, uvaLayers int) (openedMoEDevice, error) {
	_ = device
	_ = uvaLayers
	banks, total, err := source.ExpertBanks(packing)
	if err != nil {
		return openedMoEDevice{}, fmt.Errorf("load expert banks for Vulkan resident: %w", err)
	}
	resident, err := vulkan.NewRecurrentMoEResident(ctx, hidden, expertWidth, topK, numLayers, numExperts,
		packing, eos.DefaultTQ3Spec(), banks, normBytes)
	if err != nil {
		return openedMoEDevice{}, err
	}
	var vocab eos.VocabHeadExecutor
	if vh, ok := any(resident).(eos.VocabHeadExecutor); ok {
		vocab = vh
	}
	return openedMoEDevice{
		Experts:       resident,
		VocabHead:     vocab,
		ActiveBackend: "vulkan",
		ExpertBytes:   total,
		Close:         resident.Close,
	}, nil
}
