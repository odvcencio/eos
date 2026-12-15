package physics

import (
	"errors"
	"math"
	"testing"
)

func jacobiCounterexampleApply(x []float64) []float64 {
	sum := 0.0
	for _, v := range x {
		sum += v
	}
	out := make([]float64, len(x))
	for i := range x {
		out[i] = 0.1*x[i] + 0.9*sum
	}
	return out
}

func jacobiCounterexampleEnergy(x []float64) float64 {
	ax := jacobiCounterexampleApply(x)
	total := 0.0
	for i := range x {
		total += x[i] * ax[i]
	}
	return 0.5 * total
}

func TestCertifiedJacobiCounterexample(t *testing.T) {
	x0 := []float64{1, 1, 1, 1, 1}
	ax0 := jacobiCounterexampleApply(x0)
	for i, v := range ax0 {
		if math.Abs(v-4.6) > 1e-12 {
			t.Fatalf("Ax0[%d] = %v, want 4.6", i, v)
		}
	}
	for i := range x0 {
		e := make([]float64, len(x0))
		e[i] = 1
		ae := jacobiCounterexampleApply(e)
		if math.Abs(ae[i]-1) > 1e-12 {
			t.Fatalf("diag(A)[%d] = %v, want 1", i, ae[i])
		}
	}
	e0 := jacobiCounterexampleEnergy(x0)
	x1 := make([]float64, len(x0))
	for i := range x0 {
		x1[i] = x0[i] - 0.49*ax0[i]
	}
	ratio := jacobiCounterexampleEnergy(x1) / e0
	if math.Abs(ratio-1.572516) >= 1e-4 {
		t.Fatalf("uncertified energy ratio = %v, want 1.572516", ratio)
	}
	for _, logit := range []float64{-10, 0, 10} {
		logits := make([]float64, len(x0))
		for i := range logits {
			logits[i] = logit
		}
		step := make([]float64, len(x0))
		if err := CertifiedJacobiStep(step, ax0, logits, 4.6, 0.05); err != nil {
			t.Fatalf("logit %v: CertifiedJacobiStep error: %v", logit, err)
		}
		xNext := make([]float64, len(x0))
		for i := range x0 {
			xNext[i] = x0[i] - step[i]
		}
		if eNext := jacobiCounterexampleEnergy(xNext); !(eNext < e0) {
			t.Fatalf("logit %v: certified energy %v not below %v", logit, eNext, e0)
		}
	}
}

type adjointDotTestDenseOperator struct {
	matrix [][]float64
}

func (op adjointDotTestDenseOperator) Class() OperatorClass { return ClassNonsymmetric }

func (op adjointDotTestDenseOperator) Dim() int { return len(op.matrix) }

func (op adjointDotTestDenseOperator) applyVec(dst, vec []float64, transpose bool) error {
	if len(dst) != len(op.matrix) || len(vec) != len(op.matrix) {
		return errors.New("dimension mismatch")
	}
	for i := range dst {
		sum := 0.0
		for j := range vec {
			if transpose {
				sum += op.matrix[j][i] * vec[j]
			} else {
				sum += op.matrix[i][j] * vec[j]
			}
		}
		dst[i] = sum
	}
	return nil
}

func (op adjointDotTestDenseOperator) Residual(dst, u []float64) error {
	if err := op.Admissible(u); err != nil {
		return err
	}
	return op.applyVec(dst, u, false)
}

func (op adjointDotTestDenseOperator) JVP(dst, u, v []float64) error {
	if err := op.Admissible(u); err != nil {
		return err
	}
	return op.applyVec(dst, v, false)
}

func (op adjointDotTestDenseOperator) VJP(dst, u, w []float64) error {
	if err := op.Admissible(u); err != nil {
		return err
	}
	return op.applyVec(dst, w, true)
}

func (op adjointDotTestDenseOperator) Diagonal(dst, u []float64) error {
	if err := op.Admissible(u); err != nil {
		return err
	}
	if len(dst) != len(op.matrix) {
		return errors.New("dimension mismatch")
	}
	for i := range dst {
		dst[i] = op.matrix[i][i]
	}
	return nil
}

func (op adjointDotTestDenseOperator) Admissible(u []float64) error {
	if len(u) != len(op.matrix) {
		return errors.New("dimension mismatch")
	}
	for _, v := range u {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return errors.New("non-finite point")
		}
	}
	return nil
}

func TestAdjointDotTest(t *testing.T) {
	matrix := make([][]float64, 6)
	for i := range matrix {
		matrix[i] = make([]float64, 6)
		for j := range matrix[i] {
			matrix[i][j] = float64(i+1)*0.31 - float64(j)*0.23 + float64((i*j)%3)*0.17
		}
	}
	if matrix[0][1] == matrix[1][0] {
		t.Fatal("test matrix must be nonsymmetric")
	}
	op := adjointDotTestDenseOperator{matrix: matrix}
	u := []float64{1, -0.5, 2, 0.25, -1, 0.75}
	v := []float64{0.3, 1.2, -0.7, 0.9, -0.2, 1.5}
	w := []float64{-1.1, 0.4, 0.6, -0.8, 1.3, -0.35}
	rel, err := CheckAdjointDotTest(op, u, v, w, 1e-12)
	if err != nil {
		t.Fatalf("CheckAdjointDotTest error: %v (rel=%v)", err, rel)
	}
	if rel >= 1e-12 {
		t.Fatalf("relative adjoint error = %v, want < 1e-12", rel)
	}
}

func TestProjectLinearConservation(t *testing.T) {
	uStar := []float64{1.2, -0.4, 2.0, 0.3, -1.1, 0.7}
	rows := [][]float64{
		{1, 1, 1, 1, 1, 1},
		{1, 2, 3, 4, 5, 6},
	}
	rhs := []float64{1.5, 4.0}
	invW := []float64{0.5, 1.0, 2.0, 0.75, 1.5, 0.25}
	uProj, err := ProjectLinearConservation(uStar, rows, rhs, invW)
	if err != nil {
		t.Fatalf("ProjectLinearConservation error: %v", err)
	}
	if got := RelativeBudgetError(uProj, rows, rhs); got >= 1e-12 {
		t.Fatalf("RelativeBudgetError = %v, want < 1e-12", got)
	}
	weightedNormSq := func(x []float64) float64 {
		sum := 0.0
		for i := range x {
			d := x[i] - uStar[i]
			sum += d * d / invW[i]
		}
		return sum
	}
	projNorm := weightedNormSq(uProj)

	// Nullspace perturbation: 0.43*[1, -2, 1, 0, 0, 0] preserves both rows.
	uPert := make([]float64, len(uProj))
	copy(uPert, uProj)
	uPert[0] += 0.43
	uPert[1] -= 0.86
	uPert[2] += 0.43
	if got := RelativeBudgetError(uPert, rows, rhs); got >= 1e-12 {
		t.Fatalf("perturbed RelativeBudgetError = %v, want < 1e-12", got)
	}
	if got := weightedNormSq(uPert); !(got > projNorm) {
		t.Fatalf("perturbed weighted norm %v not above projection %v", got, projNorm)
	}

	// Deterministic pseudo-random feasible competitor.
	seed := uint64(88172645463325252)
	randVec := make([]float64, len(uStar))
	for i := range randVec {
		seed = seed*6364136223846793005 + 1442695040888963407
		randVec[i] = float64(seed>>11)/float64(uint64(1)<<53)*2 - 1
	}
	competitor, err := ProjectLinearConservation(randVec, rows, rhs, invW)
	if err != nil {
		t.Fatalf("random competitor projection error: %v", err)
	}
	if got := RelativeBudgetError(competitor, rows, rhs); got >= 1e-12 {
		t.Fatalf("competitor RelativeBudgetError = %v, want < 1e-12", got)
	}
	if got := weightedNormSq(competitor); !(got > projNorm) {
		t.Fatalf("competitor weighted norm %v not above projection %v", got, projNorm)
	}
}

func TestPlanTilesWebGPU(t *testing.T) {
	caps := DefaultWebGPUCaps()
	if caps.MaxStorageBufferBytes != 128<<20 {
		t.Fatalf("MaxStorageBufferBytes = %d, want %d", caps.MaxStorageBufferBytes, uint64(128<<20))
	}
	if caps.HasFP64 {
		t.Fatal("HasFP64 = true, want false")
	}
	if caps.MaxWorkgroupSize != 256 {
		t.Fatalf("MaxWorkgroupSize = %d, want 256", caps.MaxWorkgroupSize)
	}
	tileElems, numTiles, err := PlanTiles(64<<20, 4, caps)
	if err != nil {
		t.Fatalf("PlanTiles error: %v", err)
	}
	if tileElems > 32<<20 {
		t.Fatalf("tileElems = %d, want <= %d", tileElems, 32<<20)
	}
	if tileElems != 32<<20 {
		t.Fatalf("tileElems = %d, want %d", tileElems, 32<<20)
	}
	if numTiles != 2 {
		t.Fatalf("numTiles = %d, want 2", numTiles)
	}
}
