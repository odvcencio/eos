package nedotrain

import (
	"context"
	"math"
	"testing"
)

func TestCalibratePressurePreconditioner(t *testing.T) {
	profile, loss, err := CalibratePressurePreconditioner(context.Background(), func(_ context.Context, candidate PressureCalibration) (float64, error) {
		dx := float64(candidate.FineRelaxation - 1.5)
		dy := float64(candidate.CoarseWeight - .5)
		return 17 + dx*dx + dy*dy, nil
	})
	if err != nil || loss != 17 || profile != (PressureCalibration{1.5, .5}) {
		t.Fatalf("profile %+v loss %g error %v", profile, loss, err)
	}

	_, _, err = CalibratePressurePreconditioner(context.Background(), func(context.Context, PressureCalibration) (float64, error) {
		return math.NaN(), nil
	})
	if err == nil {
		t.Fatal("calibration accepted a non-finite result")
	}
}
