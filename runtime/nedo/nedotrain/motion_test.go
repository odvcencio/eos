package nedotrain

import (
	"math"
	"testing"
)

var motionRadii = []float64{0.12, 0.13, 0.10, 0.078, 0.058, 0.078, 0.058, 0.048, 0.042, 0.048, 0.042, 0.135}

func finite(xs []float64) bool {
	for _, x := range xs {
		if math.IsNaN(x) || math.IsInf(x, 0) {
			return false
		}
	}
	return true
}

func TestMotionEvaluateShape(t *testing.T) {
	for _, kind := range MotionKinds {
		for seed := uint64(1); seed <= 4; seed++ {
			m := SampleMotion(NewRNG(seed))
			m.Kind = kind
			for _, tt := range []float64{0, 0.1, 0.25, 0.26, 0.7, 1.3, 2.0, 3.0} {
				p := m.Evaluate(tt)
				if len(p.CapA) != 36 || len(p.CapB) != 36 || len(p.CapR) != 12 {
					t.Fatalf("%s t=%g: bad lengths", kind, tt)
				}
				if !finite(p.CapA) || !finite(p.CapB) || !finite(p.CapR) ||
					!finite(p.Pelvis[:]) || !finite(p.Collar[:]) || !finite(p.RotY[:]) {
					t.Fatalf("%s t=%g: non-finite value", kind, tt)
				}
				for i, r := range motionRadii {
					if p.CapR[i] != r {
						t.Fatalf("%s: radius %d = %g, want %g", kind, i, p.CapR[i], r)
					}
				}
				r := p.RotY
				for i := 0; i < 3; i++ {
					for j := 0; j < 3; j++ {
						d := r[3*i]*r[3*j] + r[3*i+1]*r[3*j+1] + r[3*i+2]*r[3*j+2]
						want := 0.0
						if i == j {
							want = 1
						}
						if math.Abs(d-want) > 1e-12 {
							t.Fatalf("%s t=%g: RotY not orthonormal (%d,%d)=%g", kind, tt, i, j, d)
						}
					}
				}
			}
		}
	}
}

func TestMotionWalkRest(t *testing.T) {
	m := Motion{Kind: "walk", Speed: 1.2, Phase: 0, Amp: 1, YawRate: 3, DirAngle: 0}
	p := m.Evaluate(0)
	for i, want := range [3]float64{0, 0.94, 0} {
		if math.Abs(p.Pelvis[i]-want) > 1e-9 {
			t.Errorf("pelvis[%d] = %g, want %g", i, p.Pelvis[i], want)
		}
	}
	for i, want := range [3]float64{0, 1.44, 0} {
		if math.Abs(p.Collar[i]-want) > 1e-9 {
			t.Errorf("collar[%d] = %g, want %g", i, p.Collar[i], want)
		}
	}
}

func TestMotionSampleKinds(t *testing.T) {
	rng := NewRNG(11)
	seen := map[string]bool{}
	for i := 0; i < 200; i++ {
		m := SampleMotion(rng)
		seen[m.Kind] = true
		if m.Speed < 0.8 || m.Speed >= 1.8 || math.Abs(m.YawRate) < 2.5 || math.Abs(m.YawRate) >= 5.5 {
			t.Fatalf("out-of-range sample %+v", m)
		}
	}
	if len(seen) != len(MotionKinds) {
		t.Errorf("saw %d kinds, want %d", len(seen), len(MotionKinds))
	}
}
