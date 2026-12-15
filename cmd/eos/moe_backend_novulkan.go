//go:build (!linux && !windows) || !cgo

package main

import (
	"context"
	"fmt"

	"m31labs.dev/eos/internal/moecheckpoint"
	"m31labs.dev/eos/runtime/backend"
)

// openMoEVulkanResident is unavailable off linux/windows (or without cgo).
func openMoEVulkanResident(ctx context.Context, source *moecheckpoint.Source, device, hidden, expertWidth, topK, numLayers, numExperts int, packing backend.ExpertPacking, normBytes, uvaLayers int) (openedMoEDevice, error) {
	_ = ctx
	_ = source
	_ = device
	_ = hidden
	_ = expertWidth
	_ = topK
	_ = numLayers
	_ = numExperts
	_ = packing
	_ = normBytes
	_ = uvaLayers
	return openedMoEDevice{}, fmt.Errorf("vulkan resident experts are unavailable on this platform")
}
