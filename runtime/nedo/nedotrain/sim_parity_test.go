package nedotrain

import (
	"math"
	"slices"
	"testing"
)

func simMaxAbs(t *testing.T, name string, got, want []float64, tol float64) float64 {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: length %d, want %d", name, len(got), len(want))
	}
	worst := 0.0
	for i := range got {
		d := math.Abs(got[i] - want[i])
		worst = math.Max(worst, d)
		if !(d <= tol) {
			t.Errorf("%s[%d]: got %.12g want %.12g (err %.3g > %.0e)", name, i, got[i], want[i], d, tol)
		}
	}
	return worst
}

func TestVBDGravityInitParity(t *testing.T) {
	var fx struct {
		VBD struct {
			H       float64   `json:"h"`
			G       []float64 `json:"g_vec"`
			XPrev   []float64 `json:"x_prev"`
			VPrev   []float64 `json:"v_prev"`
			APrev   []float64 `json:"a_prev"`
			XInit   []float64 `json:"x_init"`
			YTarget []float64 `json:"y_target"`
		} `json:"vbd_init"`
	}
	loadFixture(t, "sim_helpers.json", &fx)
	f := fx.VBD
	xi, yt := vbdGravityInit(f.XPrev, f.VPrev, f.APrev, f.H, [3]float64{f.G[0], f.G[1], f.G[2]})
	const tol = 1e-9
	e1 := simMaxAbs(t, "x_init", xi, f.XInit, tol)
	e2 := simMaxAbs(t, "y_target", yt, f.YTarget, tol)
	t.Logf("largest abs error: x_init %.3g, y_target %.3g (tol %.0e)", e1, e2, tol)
}

func TestPushOutOfCapsulesParity(t *testing.T) {
	var fx struct {
		P struct {
			X      []float64 `json:"x"`
			Fixed  []int     `json:"fixed"`
			CapA   []float64 `json:"cap_a"`
			CapB   []float64 `json:"cap_b"`
			CapR   []float64 `json:"cap_r"`
			FloorY float64   `json:"floor_y"`
			Margin float64   `json:"margin"`
			Passes int       `json:"passes"`
			XOut   []float64 `json:"x_out"`
		} `json:"push_out"`
	}
	loadFixture(t, "sim_helpers.json", &fx)
	f := fx.P
	fixed := make([]bool, len(f.Fixed))
	for i, v := range f.Fixed {
		fixed[i] = v != 0
	}
	got := pushOutOfCapsules(f.X, fixed, f.CapA, f.CapB, f.CapR, f.FloorY, f.Margin, f.Passes)
	const tol = 1e-6
	e := simMaxAbs(t, "x_out", got, f.XOut, tol)
	t.Logf("largest abs error %.3g (tol %.0e)", e, tol)
	freeMoved := false
	for i, fx := range fixed {
		moved := false
		for c := 0; c < 3; c++ {
			if got[3*i+c] != f.X[3*i+c] {
				moved = true
			}
		}
		if fx && moved {
			t.Errorf("fixed vertex %d moved", i)
		}
		if !fx && moved {
			freeMoved = true
		}
	}
	if !freeMoved {
		t.Error("no free vertex moved")
	}
}

func TestActiveHorizonWindowParity(t *testing.T) {
	var fx struct {
		H struct {
			Interval  int     `json:"interval"`
			MaxWindow int     `json:"max_window"`
			Steps     []int   `json:"steps"`
			Windows   [][]int `json:"windows"`
		} `json:"horizon_window"`
	}
	loadFixture(t, "sim_helpers.json", &fx)
	f := fx.H
	if len(f.Steps) == 0 || len(f.Steps) != len(f.Windows) {
		t.Fatalf("steps %d, windows %d", len(f.Steps), len(f.Windows))
	}
	for i, s := range f.Steps {
		if got := ActiveHorizonWindow(s, f.Interval, f.MaxWindow); !slices.Equal(got, f.Windows[i]) {
			t.Errorf("step %d: got %v want %v", s, got, f.Windows[i])
		}
	}
}

func TestCosineLRParity(t *testing.T) {
	var fx struct {
		C struct {
			Total  int       `json:"total"`
			LRMax  float64   `json:"lr_max"`
			LRMin  float64   `json:"lr_min"`
			Warmup int       `json:"warmup"`
			Steps  []int     `json:"steps"`
			LR     []float64 `json:"lr"`
		} `json:"cosine_lr"`
	}
	loadFixture(t, "sim_helpers.json", &fx)
	f := fx.C
	if len(f.Steps) == 0 || len(f.Steps) != len(f.LR) {
		t.Fatalf("steps %d, lr %d", len(f.Steps), len(f.LR))
	}
	worst := 0.0
	for i, s := range f.Steps {
		got := CosineLR(s, f.Total, f.LRMax, f.LRMin, f.Warmup)
		r := math.Abs(got-f.LR[i]) / math.Max(math.Abs(f.LR[i]), 1e-300)
		worst = math.Max(worst, r)
		if !(r <= 1e-12) {
			t.Errorf("step %d: got %.17g want %.17g rel %.3g", s, got, f.LR[i], r)
		}
	}
	t.Logf("largest rel error %.3g (tol 1e-12)", worst)
}
