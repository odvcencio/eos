//go:build darwin && cgo

package main

import (
	"context"

	eos "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/backends/metal"
)

func openRecurrentMoEMetalResident(ctx context.Context, cfg eos.RecurrentMoETextConfig,
	packing backend.ExpertPacking, read backend.ExpertBankReader, normBytes int) (openedRecurrentMoEResident, error) {
	resident, err := metal.NewRecurrentMoEResident(ctx, cfg.HiddenSize, cfg.ExpertWidth, cfg.ExpertsPerToken,
		cfg.NumLayers, cfg.NumExperts, packing, eos.RecurrentMoETQ3Spec(), read, normBytes)
	if err != nil {
		return openedRecurrentMoEResident{}, err
	}
	s := resident.Stats()
	return openedRecurrentMoEResident{
		device:        resident,
		activeBackend: "metal_resident",
		stats: recurrentMoEResidentStats{
			ResidentExpertBytes: s.ResidentExpertBytes,
			StartupExpertBytes:  s.StartupExpertBytes,
			ReusedExpertBytes:   s.ReusedExpertBytes,
			TQ3NormBytes:        s.TQ3NormBytes,
		},
		statsFn: func() any { return resident.Stats() },
	}, nil
}
