//go:build !((linux || windows) && cgo)

package main

import (
	"context"
	"fmt"

	eos "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backend"
)

func openRecurrentMoEVulkanResident(_ context.Context, _ eos.RecurrentMoETextConfig,
	_ backend.ExpertPacking, _ backend.ExpertBankReader, _ int) (openedRecurrentMoEResident, error) {
	return openedRecurrentMoEResident{}, fmt.Errorf("Vulkan RecurrentMoE resident backend requires Linux or Windows with cgo")
}
