package physics

import (
	"errors"
	"fmt"
	"math"
)

// Operator class.
type OperatorClass uint8

// Class values.
const (
	ClassSPD OperatorClass = iota
	ClassSymIndefinite
	ClassNonsymmetric
	ClassDAE
)

// String returns name.
func (c OperatorClass) String() string {
	switch c {
	case ClassSPD:
		return "SPD"
	case ClassSymIndefinite:
		return "SymIndefinite"
	case ClassNonsymmetric:
		return "Nonsymmetric"
	case ClassDAE:
		return "DAE"
	default:
		return "Unknown"
	}
}

// Physical operator interface.
type PhysicalOperator interface {
	Class() OperatorClass
	Dim() int
	Residual(dst, u []float64) error
	JVP(dst, u, v []float64) error
	VJP(dst, u, w []float64) error
	Diagonal(dst, u []float64) error
	Admissible(u []float64) error
}

// Energy operator interface.
type EnergyOperator interface {
	PhysicalOperator
	Energy(u []float64) (float64, error)
}

func finiteFloat(x float64) bool {
	return !math.IsNaN(x) && !math.IsInf(x, 0)
}

func dotFloat(a, b []float64) float64 {
	sum := 0.0
	for i := range a {
		sum += a[i] * b[i]
	}
	return sum
}

// Adjoint dot test.
func CheckAdjointDotTest(op PhysicalOperator, u, v, w []float64, tol float64) (float64, error) {
	if op == nil {
		return 0, errors.New("physics: nil operator")
	}
	if !finiteFloat(tol) || tol < 0 {
		return 0, errors.New("physics: invalid tolerance")
	}
	dim := op.Dim()
	if dim <= 0 {
		return 0, errors.New("physics: invalid operator dimension")
	}
	if len(u) != dim || len(v) != dim || len(w) != dim {
		return 0, fmt.Errorf("physics: dimension mismatch: dim=%d len(u)=%d len(v)=%d len(w)=%d", dim, len(u), len(v), len(w))
	}
	if err := op.Admissible(u); err != nil {
		return 0, fmt.Errorf("physics: inadmissible point: %w", err)
	}
	jv := make([]float64, dim)
	jtw := make([]float64, dim)
	if err := op.JVP(jv, u, v); err != nil {
		return 0, fmt.Errorf("physics: JVP failed: %w", err)
	}
	if err := op.VJP(jtw, u, w); err != nil {
		return 0, fmt.Errorf("physics: VJP failed: %w", err)
	}
	for i := range jv {
		if !finiteFloat(jv[i]) || !finiteFloat(jtw[i]) {
			return math.Inf(1), errors.New("physics: non-finite adjoint result")
		}
	}
	left := dotFloat(jv, w)
	right := dotFloat(v, jtw)
	if !finiteFloat(left) || !finiteFloat(right) {
		return math.Inf(1), errors.New("physics: non-finite adjoint inner product")
	}
	denom := 1.0
	if a := math.Abs(left); a > denom {
		denom = a
	}
	if a := math.Abs(right); a > denom {
		denom = a
	}
	rel := math.Abs(left-right) / denom
	if !finiteFloat(rel) {
		return math.Inf(1), errors.New("physics: non-finite adjoint relative error")
	}
	if rel > tol {
		return rel, fmt.Errorf("physics: adjoint test failed: relative error %g exceeds tolerance %g", rel, tol)
	}
	return rel, nil
}

// Certified Jacobi alpha.
func CertifiedJacobiAlpha(logit, lipBound, margin float64) (float64, error) {
	if !finiteFloat(logit) || !finiteFloat(lipBound) || !finiteFloat(margin) {
		return 0, errors.New("physics: non-finite Jacobi input")
	}
	if lipBound <= 0 {
		return 0, errors.New("physics: Lipschitz bound must be positive")
	}
	if margin <= 0 || margin >= 1 {
		return 0, errors.New("physics: margin must lie in (0, 1)")
	}
	var sig float64
	if logit >= 0 {
		sig = 1.0 / (1.0 + math.Exp(-logit))
	} else {
		e := math.Exp(logit)
		sig = e / (1.0 + e)
	}
	alpha := (2.0 * (1.0 - margin) / lipBound) * sig
	if !finiteFloat(alpha) {
		return 0, errors.New("physics: non-finite Jacobi alpha")
	}
	return alpha, nil
}

// Certified Jacobi step.
func CertifiedJacobiStep(dst, p, logits []float64, lipBound, margin float64) error {
	if len(dst) != len(p) || len(dst) != len(logits) {
		return fmt.Errorf("physics: Jacobi step dimension mismatch: len(dst)=%d len(p)=%d len(logits)=%d", len(dst), len(p), len(logits))
	}
	if _, err := CertifiedJacobiAlpha(0, lipBound, margin); err != nil {
		return err
	}
	vals := make([]float64, len(dst))
	for i := range dst {
		if !finiteFloat(p[i]) {
			return fmt.Errorf("physics: non-finite Jacobi direction at %d", i)
		}
		alpha, err := CertifiedJacobiAlpha(logits[i], lipBound, margin)
		if err != nil {
			return err
		}
		vals[i] = alpha * p[i]
		if !finiteFloat(vals[i]) {
			return fmt.Errorf("physics: non-finite Jacobi step at %d", i)
		}
	}
	copy(dst, vals)
	return nil
}

func solveDenseSystem(matrix [][]float64, rhs []float64) ([]float64, error) {
	n := len(rhs)
	aug := make([][]float64, n)
	scale := 0.0
	for i := 0; i < n; i++ {
		if len(matrix[i]) != n {
			return nil, errors.New("physics: dimension mismatch in linear system")
		}
		aug[i] = make([]float64, n+1)
		copy(aug[i], matrix[i])
		aug[i][n] = rhs[i]
		for j := 0; j < n; j++ {
			if !finiteFloat(aug[i][j]) {
				return nil, errors.New("physics: non-finite linear system")
			}
			if a := math.Abs(aug[i][j]); a > scale {
				scale = a
			}
		}
		if !finiteFloat(aug[i][n]) {
			return nil, errors.New("physics: non-finite linear system")
		}
	}
	if n == 0 {
		return []float64{}, nil
	}
	if scale == 0 {
		return nil, errors.New("physics: singular conservation system")
	}
	for i := 0; i < n; i++ {
		rowScale := 0.0
		for j := 0; j < n; j++ {
			if a := math.Abs(aug[i][j]); a > rowScale {
				rowScale = a
			}
		}
		if rowScale == 0 || !finiteFloat(rowScale) {
			return nil, errors.New("physics: singular conservation system")
		}
		for j := 0; j <= n; j++ {
			aug[i][j] /= rowScale
			if !finiteFloat(aug[i][j]) {
				return nil, errors.New("physics: non-finite linear system")
			}
		}
	}
	scale = 1
	threshold := scale * 1e-12
	for col := 0; col < n; col++ {
		pivotRow := col
		pivotAbs := math.Abs(aug[col][col])
		for row := col + 1; row < n; row++ {
			if a := math.Abs(aug[row][col]); a > pivotAbs {
				pivotAbs = a
				pivotRow = row
			}
		}
		if !finiteFloat(pivotAbs) || pivotAbs <= threshold {
			return nil, errors.New("physics: singular conservation system")
		}
		if pivotRow != col {
			aug[col], aug[pivotRow] = aug[pivotRow], aug[col]
		}
		pivot := aug[col][col]
		for row := col + 1; row < n; row++ {
			factor := aug[row][col] / pivot
			if !finiteFloat(factor) {
				return nil, errors.New("physics: non-finite linear system")
			}
			aug[row][col] = 0
			for k := col + 1; k <= n; k++ {
				aug[row][k] -= factor * aug[col][k]
				if !finiteFloat(aug[row][k]) {
					return nil, errors.New("physics: non-finite linear system")
				}
			}
		}
	}
	solution := make([]float64, n)
	for row := n - 1; row >= 0; row-- {
		sum := aug[row][n]
		for k := row + 1; k < n; k++ {
			sum -= aug[row][k] * solution[k]
		}
		diag := aug[row][row]
		if !finiteFloat(diag) || math.Abs(diag) <= threshold {
			return nil, errors.New("physics: singular conservation system")
		}
		solution[row] = sum / diag
		if !finiteFloat(solution[row]) {
			return nil, errors.New("physics: non-finite linear system")
		}
	}
	return solution, nil
}

// Conservation projection.
func ProjectLinearConservation(uStar []float64, rows [][]float64, rhs, invW []float64) ([]float64, error) {
	m := len(rows)
	n := len(uStar)
	if len(rhs) != m {
		return nil, fmt.Errorf("physics: rhs dimension mismatch: len(rhs)=%d rows=%d", len(rhs), m)
	}
	for i, x := range uStar {
		if !finiteFloat(x) {
			return nil, fmt.Errorf("physics: non-finite point at %d", i)
		}
	}
	if m == 0 {
		if len(invW) != 0 && len(invW) != n {
			return nil, fmt.Errorf("physics: weight dimension mismatch: len(invW)=%d dim=%d", len(invW), n)
		}
		if len(invW) == n {
			for i, w := range invW {
				if !finiteFloat(w) || w <= 0 {
					return nil, fmt.Errorf("physics: invalid inverse weight at %d", i)
				}
			}
		}
		out := make([]float64, n)
		copy(out, uStar)
		return out, nil
	}
	if len(invW) != n {
		return nil, fmt.Errorf("physics: weight dimension mismatch: len(invW)=%d dim=%d", len(invW), n)
	}
	for i, w := range invW {
		if !finiteFloat(w) || w <= 0 {
			return nil, fmt.Errorf("physics: invalid inverse weight at %d", i)
		}
	}
	for i, row := range rows {
		if len(row) != n {
			return nil, fmt.Errorf("physics: row %d dimension mismatch: len=%d dim=%d", i, len(row), n)
		}
		for j, v := range row {
			if !finiteFloat(v) {
				return nil, fmt.Errorf("physics: non-finite constraint entry at (%d, %d)", i, j)
			}
		}
	}
	for i, r := range rhs {
		if !finiteFloat(r) {
			return nil, fmt.Errorf("physics: non-finite constraint rhs at %d", i)
		}
	}
	system := make([][]float64, m)
	d := make([]float64, m)
	for i := 0; i < m; i++ {
		system[i] = make([]float64, m)
		for j := 0; j < m; j++ {
			sum := 0.0
			for k := 0; k < n; k++ {
				sum += rows[i][k] * invW[k] * rows[j][k]
			}
			if !finiteFloat(sum) {
				return nil, errors.New("physics: non-finite conservation system")
			}
			system[i][j] = sum
		}
		dval := -rhs[i]
		for k := 0; k < n; k++ {
			dval += rows[i][k] * uStar[k]
		}
		if !finiteFloat(dval) {
			return nil, errors.New("physics: non-finite conservation residual")
		}
		d[i] = dval
	}
	lambda, err := solveDenseSystem(system, d)
	if err != nil {
		return nil, err
	}
	out := make([]float64, n)
	for j := 0; j < n; j++ {
		corr := 0.0
		for i := 0; i < m; i++ {
			corr += rows[i][j] * lambda[i]
		}
		out[j] = uStar[j] - invW[j]*corr
		if !finiteFloat(out[j]) {
			return nil, errors.New("physics: non-finite projected point")
		}
	}
	return out, nil
}

// Relative budget error.
func RelativeBudgetError(u []float64, rows [][]float64, rhs []float64) float64 {
	worst := 0.0
	for i, row := range rows {
		if i >= len(rhs) || len(row) != len(u) {
			return math.NaN()
		}
		sum := 0.0
		for j := range row {
			sum += row[j] * u[j]
		}
		resid := math.Abs(sum - rhs[i])
		if math.IsNaN(resid) {
			return math.NaN()
		}
		if math.IsInf(resid, 0) {
			return resid
		}
		denom := math.Abs(rhs[i])
		if denom < 1 {
			denom = 1
		}
		if ratio := resid / denom; ratio > worst {
			worst = ratio
		}
	}
	return worst
}

// Device capabilities.
type DeviceCaps struct {
	MaxStorageBufferBytes uint64
	HasFP64               bool
	MaxWorkgroupSize      uint32
}

// Default WebGPU capabilities.
func DefaultWebGPUCaps() DeviceCaps {
	return DeviceCaps{
		MaxStorageBufferBytes: 128 << 20,
		HasFP64:               false,
		MaxWorkgroupSize:      256,
	}
}

// Tile planning.
func PlanTiles(totalElems, elemBytes int, caps DeviceCaps) (tileElems, numTiles int, err error) {
	if totalElems <= 0 || elemBytes <= 0 {
		return 0, 0, errors.New("physics: invalid tile planning input")
	}
	if caps.MaxStorageBufferBytes < uint64(elemBytes) {
		return 0, 0, errors.New("physics: storage buffer too small for one element")
	}
	maxElems := caps.MaxStorageBufferBytes / uint64(elemBytes)
	if maxElems >= uint64(totalElems) {
		tileElems = totalElems
	} else {
		tileElems = int(maxElems)
	}
	if tileElems <= 0 {
		return 0, 0, errors.New("physics: invalid tile size")
	}
	numTiles = (totalElems-1)/tileElems + 1
	return tileElems, numTiles, nil
}
