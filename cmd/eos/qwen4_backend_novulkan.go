//go:build !((linux || windows) && cgo)

package main

import (
	"context"
	"fmt"

	eos "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backend"
)

func openQwen4VulkanResident(_ context.Context, _ eos.Qwen4TextConfig,
	_ backend.ExpertPacking, _ backend.ExpertBankReader, _ int) (openedQwen4Resident, error) {
	return openedQwen4Resident{}, fmt.Errorf("Vulkan Qwen4 resident backend requires Linux or Windows with cgo")
}
