package portable

import (
	"math"
	"testing"
)

func TestScheduleTiledMatMul(t *testing.T) {
	d := ScheduleTiledMatMul(2, 3, 4, 5, 7, 9, 4)
	if len(d) != 1 || d[0].X != 2 || d[0].Y != 2 || d[0].Set != 2 {
		t.Fatalf("unexpected dispatch: %#v", d)
	}
	if d[0].Params.Src != 3 || d[0].Params.Dst != 4 || d[0].Params.Width != 7 || d[0].Params.A != 5 || d[0].Params.B != 9 || d[0].Params.C != 4 {
		t.Fatalf("unexpected params: %#v", d[0].Params)
	}
	if ScheduleTiledMatMul(0, 0, 0, 1, 1, 1, 0) != nil {
		t.Fatal("accepted zero tile")
	}
}
func TestScheduleRMSNorm(t *testing.T) {
	d := ScheduleRMSNorm(1, 2, 3, 64, 8, 9, 1e-5)
	if len(d) != 1 || d[0].X != 8 || d[0].Y != 1 || d[0].Set != 1 {
		t.Fatalf("unexpected dispatch: %#v", d)
	}
	if d[0].Params.Src != 2 || d[0].Params.Dst != 3 || d[0].Params.Width != 64 || d[0].Params.Weights != 9 || d[0].Params.C != math.Float32bits(1e-5) {
		t.Fatalf("unexpected params: %#v", d[0].Params)
	}
	if ScheduleRMSNorm(0, 0, 0, 0, 1, 0, 0) != nil {
		t.Fatal("accepted zero width")
	}
}
