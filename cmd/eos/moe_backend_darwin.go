//go:build darwin && cgo

package main

import (
	"context"
	"fmt"

	"m31labs.dev/eos/internal/moecheckpoint"
	eos "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/backends/metal"
)

// openMoEMetalResident loads LoopedMoE expert banks onto a Metal resident
// device. The Metal resident also implements the LoopedMoE device executor.
func openMoEMetalResident(ctx context.Context, source *moecheckpoint.Source, device, hidden, expertWidth, topK, numLayers, numExperts int, packing backend.ExpertPacking, normBytes, uvaLayers int) (openedMoEDevice, error) {
	_ = device
	_ = uvaLayers
	banks, total, err := source.ExpertBanks(packing)
	if err != nil {
		return openedMoEDevice{}, fmt.Errorf("load expert banks for Metal resident: %w", err)
	}
	resident, err := metal.NewRecurrentMoEResident(ctx, hidden, expertWidth, topK, numLayers, numExperts,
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
		ActiveBackend: "metal",
		ExpertBytes:   total,
		Close:         resident.Close,
	}, nil
}
