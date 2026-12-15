package eosruntime

import (
	"math"
	"testing"
)

// Width=12 per direction, hidden=2. Forward/reverse unit 0 copies x[0];
// unit 1 copies x[1] plus the previous same-direction unit 0.
// Excluded logit is 100*unit1 - 85 for the chosen direction.
func engineeredIntentScope(concatIdx int) *recurrentMoEIntentScope {
	s := &recurrentMoEIntentScope{
		Width: 12, Input: make([]float32, 48), Recurrent: make([]float32, 288),
		Bias: make([]float32, 24), Output: make([]float32, 72), Offset: make([]float32, 3),
	}
	s.Input[0], s.Input[3] = 1, 1
	s.Input[24], s.Input[27] = 1, 1
	s.Recurrent[12], s.Recurrent[156] = 1, 1
	s.Output[48+concatIdx] = 100
	s.Offset[2] = -85
	return s
}

var (
	scopeWordX = []float64{1, 0}
	scopeWordY = []float64{0, 1}
)

func TestRecurrentMoEIntentScopePositionSensitivity(t *testing.T) {
	fwd := engineeredIntentScope(1)
	xy := fwd.score([][]float64{scopeWordX, scopeWordY}, []float64{1, 1}, 0.777)
	yx := fwd.score([][]float64{scopeWordY, scopeWordX}, []float64{1, 1}, 0.777)
	if xy == yx || xy >= 0 || yx != 0.777 {
		t.Fatalf("xy=%v yx=%v", xy, yx)
	}
}

func TestRecurrentMoEIntentScopeNoExclusionsPreservesFallback(t *testing.T) {
	var nilScope *recurrentMoEIntentScope
	if got := nilScope.score([][]float64{scopeWordX}, []float64{1}, 0.777); got != 0.777 {
		t.Fatalf("nil scope: %v", got)
	}
	fwd := engineeredIntentScope(1)
	if got := fwd.score([][]float64{scopeWordY, scopeWordX}, []float64{1, 1}, 0.777); got != 0.777 {
		t.Fatalf("abstaining scope: %v", got)
	}
}

func TestRecurrentMoEIntentScopeBothDirectionsMatter(t *testing.T) {
	fwd, rev := engineeredIntentScope(1), engineeredIntentScope(13)
	if got := fwd.score([][]float64{scopeWordX, scopeWordY}, []float64{1, 1}, 0.777); got == 0.777 {
		t.Fatal("forward direction did not activate")
	}
	if got := rev.score([][]float64{scopeWordY, scopeWordX}, []float64{1, 1}, 0.777); got == 0.777 {
		t.Fatal("reverse direction did not activate")
	}
	if got := rev.score([][]float64{scopeWordX, scopeWordY}, []float64{1, 1}, 0.777); got != 0.777 {
		t.Fatalf("reverse-only xy: %v", got)
	}
	both := engineeredIntentScope(1)
	both.Output[48+13] = 100
	for _, seq := range [][][]float64{{scopeWordX, scopeWordY}, {scopeWordY, scopeWordX}} {
		if got := both.score(seq, []float64{1, 1}, 0.777); got == 0.777 {
			t.Fatalf("both directions did not activate for %v", seq)
		}
	}
}

func TestRecurrentMoEIntentScopeStableSoftmax(t *testing.T) {
	s := engineeredIntentScope(1)
	s.Offset[2] = 10000
	got := s.score([][]float64{scopeWordX, scopeWordY}, []float64{1, 1}, 0.777)
	if math.IsNaN(got) || math.IsInf(got, 0) || math.Abs(got-float64(-2)) > 1e-12 {
		t.Fatalf("got %v want %v", got, float64(-2))
	}
}

func TestRecurrentMoEIntentScopeValidate(t *testing.T) {
	var nilScope *recurrentMoEIntentScope
	if err := nilScope.validate(2); err != nil {
		t.Fatalf("nil scope: %v", err)
	}
	if err := engineeredIntentScope(1).validate(2); err != nil {
		t.Fatalf("valid scope: %v", err)
	}
	if err := engineeredIntentScope(1).validate(0); err == nil {
		t.Fatal("hidden=0 accepted")
	}
	bad := map[string]func(*recurrentMoEIntentScope){
		"odd width":    func(s *recurrentMoEIntentScope) { s.Width = 11 },
		"zero width":   func(s *recurrentMoEIntentScope) { s.Width = 0 },
		"short input":  func(s *recurrentMoEIntentScope) { s.Input = s.Input[:23] },
		"short recur":  func(s *recurrentMoEIntentScope) { s.Recurrent = s.Recurrent[:71] },
		"short bias":   func(s *recurrentMoEIntentScope) { s.Bias = s.Bias[:11] },
		"short output": func(s *recurrentMoEIntentScope) { s.Output = s.Output[:35] },
		"short offset": func(s *recurrentMoEIntentScope) { s.Offset = s.Offset[:2] },
		"nan input":    func(s *recurrentMoEIntentScope) { s.Input[0] = float32(math.NaN()) },
		"inf output":   func(s *recurrentMoEIntentScope) { s.Output[0] = float32(math.Inf(1)) },
		"huge bias":    func(s *recurrentMoEIntentScope) { s.Bias[0] = 1e5 },
	}
	for name, mutate := range bad {
		s := engineeredIntentScope(1)
		mutate(s)
		if err := s.validate(2); err == nil {
			t.Fatalf("%s accepted", name)
		}
	}
}

func TestRecurrentMoEIntentScopeCalibrationBackwardCompatibility(t *testing.T) {
	const fallback = 0.777
	xy := [][]float64{scopeWordX, scopeWordY}
	yx := [][]float64{scopeWordY, scopeWordX}
	evidence := []float64{1, 1}

	s := engineeredIntentScope(1) // MinMass=0, MinPeak=nil
	active := s.score(xy, evidence, fallback)
	if active == fallback {
		t.Fatal("zero calibration blocked previously active scope")
	}
	if got := s.score(yx, evidence, fallback); got != fallback {
		t.Fatalf("zero calibration changed abstention: %v", got)
	}

	peak := 0.8
	s.MinPeak = &peak
	if got := s.score(xy, evidence, fallback); got != active {
		t.Fatalf("explicit 0.8 differs from missing peak: got %v want %v", got, active)
	}
}

func TestRecurrentMoEIntentScopeCalibrationExplicitZeroPeak(t *testing.T) {
	s := engineeredIntentScope(1)
	zero := 0.0
	s.MinPeak = &zero // explicit 0, unlike missing/nil

	got := s.score([][]float64{scopeWordY, scopeWordX}, []float64{1, 1}, 0.777)
	if math.Abs(got-1) > 0.01 {
		t.Fatalf("explicit zero peak: got %v want ~1", got)
	}
}

func TestRecurrentMoEIntentScopeCalibrationValidation(t *testing.T) {
	cases := []struct {
		name    string
		setup   func(*recurrentMoEIntentScope)
		wantErr bool
	}{
		{"defaults", func(s *recurrentMoEIntentScope) {}, false},
		{"mass upper bound", func(s *recurrentMoEIntentScope) { s.MinMass = 0.5 }, false},
		{"mass negative", func(s *recurrentMoEIntentScope) { s.MinMass = -1e-9 }, true},
		{"mass too large", func(s *recurrentMoEIntentScope) { s.MinMass = 0.5001 }, true},
		{"mass NaN", func(s *recurrentMoEIntentScope) { s.MinMass = math.NaN() }, true},
		{"mass Inf", func(s *recurrentMoEIntentScope) { s.MinMass = math.Inf(1) }, true},
		{"peak zero", func(s *recurrentMoEIntentScope) { v := 0.0; s.MinPeak = &v }, false},
		{"peak one", func(s *recurrentMoEIntentScope) { v := 1.0; s.MinPeak = &v }, false},
		{"peak negative", func(s *recurrentMoEIntentScope) { v := -1e-9; s.MinPeak = &v }, true},
		{"peak too large", func(s *recurrentMoEIntentScope) { v := 1.0001; s.MinPeak = &v }, true},
		{"peak NaN", func(s *recurrentMoEIntentScope) { v := math.NaN(); s.MinPeak = &v }, true},
		{"peak Inf", func(s *recurrentMoEIntentScope) { v := math.Inf(1); s.MinPeak = &v }, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s := engineeredIntentScope(1)
			tc.setup(s)
			if err := s.validate(2); (err != nil) != tc.wantErr {
				t.Fatalf("validate err=%v wantErr=%v", err, tc.wantErr)
			}
		})
	}
}

func TestRecurrentMoEIntentScopeCalibrationBlocksIsolatedEvidence(t *testing.T) {
	const fallback = 0.777

	// The first word has p(desired) ≈ 0.269. The second is almost
	// entirely excluded, so the mean desired mass is below 0.135.
	s := engineeredIntentScope(1)
	s.Offset[1] = -1
	s.MinMass = 0.25 // nil peak keeps the passing 0.8 peak gate
	if got := s.score([][]float64{scopeWordX, scopeWordY}, []float64{1, 1}, fallback); got != fallback {
		t.Fatalf("isolated excluded evidence activated scope: %v", got)
	}

	// Converse: desired mass ~0.5, excluded mass ~0. Explicit peak 0
	// isolates the mass gate from the peak gate.
	s = engineeredIntentScope(1)
	s.MinMass = 0.25
	zero := 0.0
	s.MinPeak = &zero
	if got := s.score([][]float64{scopeWordY, scopeWordY}, []float64{1, 1}, fallback); got != fallback {
		t.Fatalf("isolated desired evidence activated scope: %v", got)
	}
}

func TestRecurrentMoEIntentScopeCalibrationBothRoleEvidence(t *testing.T) {
	const fallback = 0.777
	evidence := []float64{1, 1, 1}

	// Forward: neutral, excluded, anti-excluded => both role means present.
	fwd := engineeredIntentScope(1)
	fwd.MinMass = 0.25
	if got := fwd.score([][]float64{scopeWordX, scopeWordY, scopeWordY}, evidence, fallback); got == fallback {
		t.Fatal("forward scope with both role masses did not activate")
	}

	// Reverse analogue: anti-excluded, excluded, neutral.
	rev := engineeredIntentScope(13)
	rev.MinMass = 0.25
	if got := rev.score([][]float64{scopeWordY, scopeWordY, scopeWordX}, evidence, fallback); got == fallback {
		t.Fatal("reverse scope with both role masses did not activate")
	}
}

func TestRecurrentMoEIntentScopeCalibrationMassThresholdEquality(t *testing.T) {
	const fallback = 0.777

	// Zero output/offset gives p=(1/3, 1/3, 1/3) at every token, so
	// both role means are exactly 1/3, free of tanh residuals.
	s := engineeredIntentScope(1)
	for i := range s.Output {
		s.Output[i] = 0
	}
	for i := range s.Offset {
		s.Offset[i] = 0
	}
	zero := 0.0
	s.MinPeak = &zero // isolate the mass gate

	threshold := 1.0 / 3.0 // gate blocks only on strict <
	for _, tc := range []struct {
		name    string
		minMass float64
		blocked bool
	}{
		{"just below", math.Nextafter(threshold, 0), false},
		{"equal", threshold, false},
		{"just above", math.Nextafter(threshold, math.Inf(1)), true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s.MinMass = tc.minMass
			got := s.score([][]float64{scopeWordX, scopeWordY}, []float64{1, 1}, fallback)
			if tc.blocked && got != fallback {
				t.Fatalf("MinMass=%v activated scope: %v", tc.minMass, got)
			}
			if !tc.blocked && got != 0 { // z = sum(pDesired-pExcluded) = 0
				t.Fatalf("MinMass=%v blocked scope: %v", tc.minMass, got)
			}
		})
	}
}

func engineeredEnsembleIntentScope() *recurrentMoEIntentScope {
	s := &recurrentMoEIntentScope{
		Width: 24, Input: make([]float32, 96), Recurrent: make([]float32, 1152),
		Bias: make([]float32, 48), Output: make([]float32, 144), Offset: make([]float32, 3),
	}
	for _, row := range []int{0, 12, 24, 36} { // fwdA, fwdB, revA, revB unit 0
		s.Input[row*2] = 1
		s.Input[(row+1)*2+1] = 1
		s.Recurrent[(row+1)*24+row] = 1
	}
	// Fold the 1/2 mixture into each output column before scoring.
	s.Output[25], s.Output[37] = 0.5, 1.5 // class0: revA.u1, revB.u1
	s.Output[48+13] = 1                   // class1: fwdB.u1 (member B only)
	s.Output[96+1] = 4                    // class2: fwdA.u1 (member A only)
	return s
}

func TestRecurrentMoEIntentScope24EnsembleAveragedLogits(t *testing.T) {
	s := engineeredEnsembleIntentScope()
	if err := s.validate(2); err != nil {
		t.Fatalf("valid ensemble rejected: %v", err)
	}
	// Asymmetric nonzero sequence X=[1,0], Y=[0,1].
	// t=Y: fwd.u1 = U (both blocks), rev.u1 = R (both blocks).
	// t=X: all unit1 = 0, so averaged logits are all zero (p1==p2).
	// At t=Y the averaged member logits are:
	//   class0=(R+3R)/2=2R, class1=(0+2U)/2=U, class2=(8U+0)/2=4U.
	u := math.Tanh(1 + math.Tanh(1))
	r := math.Tanh(1)
	e0, e1, e2 := math.Exp(2*r), math.Exp(u), math.Exp(4*u)
	want := (e1 - e2) / (e0 + e1 + e2)
	got := s.score([][]float64{scopeWordX, scopeWordY}, []float64{1, 1}, 0.777)
	if math.Abs(got-want) > 1e-9 {
		t.Fatalf("ensemble score=%v want averaged-logit %v", got, want)
	}
}
