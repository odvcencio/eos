package eosruntime

import (
	"math"
	"math/rand"
	"testing"
)

func TestTwoPassSoftcapCEAndJSDGradients(t *testing.T) {
	// Verify SafeOddTanh stability across tiny and huge magnitudes.
	for _, x := range []float32{-100, -10, -0.04, 0, 0.04, 1.5, 50, 1000} {
		got := SafeOddTanh(x)
		want := float32(math.Tanh(float64(x)))
		if math.Abs(float64(got-want)) > 1e-6 || math.IsNaN(float64(got)) {
			t.Fatalf("SafeOddTanh(%f)=%f want=%f", x, got, want)
		}
	}
	active := CompactActiveRows([]int{-1, 5, -1, 0, 9, -1})
	if len(active) != 3 || active[0] != 1 || active[1] != 3 || active[2] != 4 {
		t.Fatalf("unexpected active rows: %v", active)
	}

	rng := rand.New(rand.NewSource(42))
	const V = 16
	logits := make([]float32, V)
	teacher := make([]float32, V)
	for i := 0; i < V; i++ {
		logits[i] = float32(rng.NormFloat64() * 2.0)
		teacher[i] = float32(rng.NormFloat64() * 2.0)
	}

	// Finite-difference check on TwoPassSoftcapCE.
	const softcap = float32(20.0)
	const tgt = 3
	savedCE, err := TwoPassSoftcapCE(logits, tgt, softcap)
	if err != nil {
		t.Fatalf("TwoPassSoftcapCE: %v", err)
	}
	gradCE := make([]float32, V)
	if err := BackwardSoftcapCE(logits, tgt, softcap, savedCE, gradCE); err != nil {
		t.Fatalf("BackwardSoftcapCE: %v", err)
	}
	const eps = float32(1e-3)
	for i := 0; i < V; i++ {
		cp := append([]float32(nil), logits...)
		cp[i] += eps
		lp, _ := TwoPassSoftcapCE(cp, tgt, softcap)
		cp[i] -= 2 * eps
		lm, _ := TwoPassSoftcapCE(cp, tgt, softcap)
		fd := (lp.Loss - lm.Loss) / (2 * eps)
		if math.Abs(float64(gradCE[i]-fd)) > 5e-3 {
			t.Fatalf("CE grad[%d] analytical=%f fd=%f", i, gradCE[i], fd)
		}
	}

	// Finite-difference check on TwoPassJSD.
	savedJSD, err := TwoPassJSD(logits, teacher, 0.5, 1.5)
	if err != nil {
		t.Fatalf("TwoPassJSD: %v", err)
	}
	gradJSD := make([]float32, V)
	if err := BackwardJSD(logits, teacher, 0.5, 1.5, savedJSD, gradJSD); err != nil {
		t.Fatalf("BackwardJSD: %v", err)
	}
	for i := 0; i < V; i++ {
		cp := append([]float32(nil), logits...)
		cp[i] += eps
		lp, _ := TwoPassJSD(cp, teacher, 0.5, 1.5)
		cp[i] -= 2 * eps
		lm, _ := TwoPassJSD(cp, teacher, 0.5, 1.5)
		fd := (lp.Loss - lm.Loss) / (2 * eps)
		if math.Abs(float64(gradJSD[i]-fd)) > 5e-3 {
			t.Fatalf("JSD grad[%d] analytical=%f fd=%f", i, gradJSD[i], fd)
		}
	}
	t.Logf("TwoPassCE loss=%.5f | TwoPassJSD loss=%.5f (4 scalars/row, finite-diff verified)", savedCE.Loss, savedJSD.Loss)
}
