package nedotrain

import (
	"context"
	"errors"
	"fmt"
)

// PressureCalibration holds learned relaxation weights for a fixed symmetric
// pressure preconditioner. The fine solve uses symmetric successive
// over-relaxation (SSOR). The coarse solve uses an additive Galerkin correction.
type PressureCalibration struct {
	FineRelaxation float32 `json:"fineRelaxation"`
	CoarseWeight   float32 `json:"coarseWeight"`
}

// PressureCalibrationTrial scores one profile across training timesteps.
// Return the aggregate certified solver work, in iterations or another
// comparable unit, and return an error if a timestep misses tolerance.
type PressureCalibrationTrial func(context.Context, PressureCalibration) (float64, error)

// CalibratePressurePreconditioner fits the relaxation weights from pressure
// solve trials. It searches a fixed grid of positive coarse weights and SSOR
// relaxations strictly between zero and two. Every profile therefore remains
// a fixed linear, symmetric positive preconditioner for outer CG. Use unseen
// timesteps to measure wall time after calibration.
func CalibratePressurePreconditioner(ctx context.Context, trial PressureCalibrationTrial) (PressureCalibration, float64, error) {
	var best PressureCalibration
	var bestWork float64
	if trial == nil {
		return best, 0, errors.New("nedotrain: pressure calibration needs a trial")
	}
	for _, fine := range [...]float32{.75, .9, 1, 1.1, 1.2, 1.35, 1.5, 1.65, 1.8} {
		for _, coarse := range [...]float32{.25, .5, 1, 2} {
			if err := ctx.Err(); err != nil {
				return PressureCalibration{}, 0, err
			}
			profile := PressureCalibration{FineRelaxation: fine, CoarseWeight: coarse}
			work, err := trial(ctx, profile)
			if err != nil {
				return PressureCalibration{}, 0, fmt.Errorf("nedotrain: pressure trial at relaxation %g and coarse weight %g: %w", fine, coarse, err)
			}
			if !isFinite(work) || work <= 0 {
				return PressureCalibration{}, 0, errors.New("nedotrain: pressure trial needs a finite positive work score")
			}
			if bestWork == 0 || work < bestWork {
				best, bestWork = profile, work
			}
		}
	}
	return best, bestWork, nil
}
