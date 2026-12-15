//go:build !darwin || !cgo

package main

import (
	"context"
	"fmt"

	eos "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backend"
)

func openRecurrentMoEMetalResident(_ context.Context, _ eos.RecurrentMoETextConfig,
	_ backend.ExpertPacking, _ backend.ExpertBankReader, _ int) (openedRecurrentMoEResident, error) {
	return openedRecurrentMoEResident{}, fmt.Errorf("Metal RecurrentMoE resident backend requires macOS with cgo")
}
