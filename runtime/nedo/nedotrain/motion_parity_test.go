package nedotrain

import (
	"math"
	"testing"
)

func TestMotionParity(t *testing.T) {
	var fx struct {
		Cases []struct {
			Kind     string    `json:"kind"`
			Speed    float64   `json:"speed"`
			Phase    float64   `json:"phase"`
			Amp      float64   `json:"amp"`
			YawRate  float64   `json:"yaw_rate"`
			DirAngle float64   `json:"dir_angle"`
			T        float64   `json:"t"`
			CapA     []float64 `json:"cap_a"`
			CapB     []float64 `json:"cap_b"`
			CapR     []float64 `json:"cap_r"`
			Pelvis   []float64 `json:"pelvis"`
			Collar   []float64 `json:"collar"`
			RotY     []float64 `json:"rot_y"`
		} `json:"cases"`
	}
	loadFixture(t, "motion.json", &fx)
	const tol = 2e-5
	kinds := map[string]bool{}
	worst := 0.0
	cmp := func(i int, name string, got, want []float64) {
		if len(got) != len(want) {
			t.Errorf("case %d %s: length %d, want %d", i, name, len(got), len(want))
			return
		}
		for k := range got {
			d := math.Abs(got[k] - want[k])
			if d > worst {
				worst = d
			}
			if !(d <= tol) {
				t.Errorf("case %d (%s) %s[%d]: got %.9g want %.9g (err %.3g)", i, fx.Cases[i].Kind, name, k, got[k], want[k], d)
			}
		}
	}
	for i, c := range fx.Cases {
		kinds[c.Kind] = true
		m := Motion{Kind: c.Kind, Speed: c.Speed, Phase: c.Phase, Amp: c.Amp, YawRate: c.YawRate, DirAngle: c.DirAngle}
		p := m.Evaluate(c.T)
		cmp(i, "CapA", p.CapA, c.CapA)
		cmp(i, "CapB", p.CapB, c.CapB)
		cmp(i, "CapR", p.CapR, c.CapR)
		cmp(i, "Pelvis", p.Pelvis[:], c.Pelvis)
		cmp(i, "Collar", p.Collar[:], c.Collar)
		cmp(i, "RotY", p.RotY[:], c.RotY)
	}
	if len(kinds) < 7 {
		t.Errorf("distinct kinds = %d, want >= 7", len(kinds))
	}
	if len(fx.Cases) < 40 {
		t.Errorf("cases = %d, want >= 40", len(fx.Cases))
	}
	t.Logf("%d cases, %d kinds, largest abs error %.3g (tol %.0e)", len(fx.Cases), len(kinds), worst, tol)
}
