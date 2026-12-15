package physics

import (
	"errors"
	"fmt"
	"math"

	"m31labs.dev/eos/runtime/nedo"
	"m31labs.dev/eos/runtime/solver"
)

// NeDOPreconditioner reuses inference buffers. Use one per concurrent solve.
type NeDOPreconditioner struct {
	Weights      *nedo.Weights
	State        *nedo.HistoryState
	CSRRowPtr    []uint32
	CSRColIdx    []uint32
	DiagH        []float32
	LipBound     float64
	Margin       float64
	FallbackDiag []float64
	Calls        int
	Fallbacks    int
	workspace    nedo.CPUWorkspace
	gradient     []float32
	step         []float32
	candidate    []float64
}

// Creates learned preconditioner.
func NewNeDOPreconditioner(w *nedo.Weights, csrRow, csrCol []uint32, diagH []float32, lipBound, margin float64) (*NeDOPreconditioner, error) {
	if w == nil {
		return nil, errors.New("physics: nil NeDO weights")
	}
	if !finiteFloat(lipBound) || lipBound <= 0 {
		return nil, errors.New("physics: Lipschitz bound must be positive")
	}
	if !finiteFloat(margin) || margin <= 0 || margin >= 1 {
		return nil, errors.New("physics: margin must lie in (0, 1)")
	}
	numVerts, err := validateNeDOCSR(csrRow, csrCol)
	if err != nil {
		return nil, err
	}
	if len(diagH) != 0 && len(diagH) != numVerts {
		return nil, fmt.Errorf("physics: diagH length %d != %d", len(diagH), numVerts)
	}
	for i, v := range diagH {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, fmt.Errorf("physics: non-finite diagH at %d", i)
		}
	}
	state, err := nedo.NewHistoryState(numVerts, w.Config)
	if err != nil {
		return nil, err
	}
	alpha, err := CertifiedJacobiAlpha(0, lipBound, margin)
	if err != nil {
		return nil, err
	}
	fallbackDiag := make([]float64, numVerts)
	for i := range fallbackDiag {
		fallbackDiag[i] = alpha
	}
	diagCopy := append([]float32(nil), diagH...)
	state.DiagH = append([]float32(nil), diagCopy...)
	return &NeDOPreconditioner{
		Weights:      w,
		State:        state,
		CSRRowPtr:    append([]uint32(nil), csrRow...),
		CSRColIdx:    append([]uint32(nil), csrCol...),
		DiagH:        diagCopy,
		LipBound:     lipBound,
		Margin:       margin,
		FallbackDiag: fallbackDiag,
	}, nil
}

func validateNeDOCSR(rowPtr, colIdx []uint32) (int, error) {
	if len(rowPtr) < 2 {
		return 0, errors.New("physics: CSR row pointer needs at least 2 entries")
	}
	numVerts := len(rowPtr) - 1
	if rowPtr[0] != 0 {
		return 0, errors.New("physics: CSR row pointer must start at 0")
	}
	for i := 0; i < numVerts; i++ {
		if rowPtr[i] > rowPtr[i+1] {
			return 0, fmt.Errorf("physics: CSR row pointer not monotonic at %d", i)
		}
	}
	if uint64(rowPtr[numVerts]) != uint64(len(colIdx)) {
		return 0, fmt.Errorf("physics: CSR row pointer end %d != col length %d", rowPtr[numVerts], len(colIdx))
	}
	for e, c := range colIdx {
		if int(c) >= numVerts {
			return 0, fmt.Errorf("physics: CSR col %d out of range at %d", c, e)
		}
	}
	return numVerts, nil
}

// Builds solver preconditioner builder.
func (n *NeDOPreconditioner) Build() solver.PrecondBuilder {
	if n == nil {
		return func(u, r []float64) solver.Preconditioner {
			return func(dst, rr []float64) error {
				return errors.New("physics: nil NeDO preconditioner")
			}
		}
	}
	return func(u, r []float64) solver.Preconditioner {
		return func(dst, rr []float64) error {
			return n.Apply(dst, rr)
		}
	}
}

// Applies learned preconditioner.
func (n *NeDOPreconditioner) Apply(dst, r []float64) error {
	if n == nil {
		return errors.New("physics: nil NeDO preconditioner")
	}
	n.Calls++
	if len(dst) != len(r) {
		return fmt.Errorf("physics: preconditioner length mismatch: %d != %d", len(dst), len(r))
	}
	if len(r) == 0 {
		return nil
	}
	for i, v := range r {
		if !finiteFloat(v) {
			return fmt.Errorf("physics: non-finite input at %d", i)
		}
	}
	rNorm := math.Sqrt(dotFloat(r, r))
	if !finiteFloat(rNorm) {
		return errors.New("physics: non-finite input norm")
	}
	if rNorm == 0 {
		for i := range dst {
			dst[i] = 0
		}
		return nil
	}
	numVerts := len(n.CSRRowPtr) - 1
	scalar := numVerts > 0 && len(r) == numVerts
	vector := numVerts > 0 && len(r) == 3*numVerts
	if !scalar && !vector {
		return fmt.Errorf("physics: input length %d is neither %d nor %d", len(r), numVerts, 3*numVerts)
	}
	if cap(n.candidate) < len(r) {
		n.candidate = make([]float64, len(r))
	}
	n.candidate = n.candidate[:len(r)]
	if n.tryLearned(dst, r, numVerts, scalar, rNorm) {
		return nil
	}
	n.Fallbacks++
	return n.applyFallback(dst, r)
}

func (n *NeDOPreconditioner) tryLearned(dst, r []float64, numVerts int, scalar bool, rNorm float64) bool {
	if n.Weights == nil {
		return false
	}
	alpha, err := CertifiedJacobiAlpha(0, n.LipBound, n.Margin)
	if err != nil || !finiteFloat(alpha) || alpha <= 0 {
		return false
	}
	state := n.State
	if state == nil {
		state, err = nedo.NewHistoryState(numVerts, n.Weights.Config)
		if err != nil {
			return false
		}
		n.State = state
	}
	if state.NumVerts != numVerts {
		return false
	}
	if len(n.gradient) != 3*numVerts {
		n.gradient = make([]float32, 3*numVerts)
		n.step = make([]float32, 3*numVerts)
	}
	gradCurr := n.gradient
	if scalar {
		clear(gradCurr) // A previous vector solve may have filled y and z.
		for i, v := range r {
			gradCurr[3*i] = float32(v)
		}
	} else {
		for i, v := range r {
			gradCurr[i] = float32(v)
		}
	}
	// Probing a candidate must not advance the solver's scale.
	probe := *state
	probe.DiagH = n.DiagH
	if err := n.Weights.StepCPUInto(n.step, &n.workspace, &probe, gradCurr, n.CSRRowPtr, n.CSRColIdx); err != nil {
		return false
	}
	candidate := n.candidate
	if scalar {
		for i := range r {
			candidate[i] = float64(n.step[3*i])
		}
	} else {
		for i := range r {
			candidate[i] = float64(n.step[i])
		}
	}
	candNormSq := 0.0
	dot := 0.0
	for i := range candidate {
		v := candidate[i]
		if !finiteFloat(v) {
			return false
		}
		candNormSq += v * v
		dot += r[i] * v
	}
	if !finiteFloat(candNormSq) || !finiteFloat(dot) || dot <= 0 {
		return false
	}
	candNorm := math.Sqrt(candNormSq)
	if candNorm == 0 || candNorm > 1e4*alpha*rNorm {
		return false
	}
	copy(dst, candidate)
	return true
}

func (n *NeDOPreconditioner) applyFallback(dst, r []float64) error {
	alpha, err := CertifiedJacobiAlpha(0, n.LipBound, n.Margin)
	if err != nil {
		return err
	}
	vals := n.candidate
	for i := range r {
		scale := alpha
		if len(n.FallbackDiag) == len(r) {
			scale = n.FallbackDiag[i]
		} else if len(n.FallbackDiag) == len(n.CSRRowPtr)-1 {
			scale = n.FallbackDiag[i/3]
		}
		if !finiteFloat(scale) {
			return fmt.Errorf("physics: non-finite fallback scale at %d", i)
		}
		vals[i] = scale * r[i]
		if !finiteFloat(vals[i]) {
			return fmt.Errorf("physics: non-finite fallback step at %d", i)
		}
	}
	copy(dst, vals)
	return nil
}

// Builds chain CSR graph.
func BuildChainCSR(n int) (rowPtr, colIdx []uint32) {
	if n <= 0 {
		return []uint32{0}, []uint32{}
	}
	rowPtr = make([]uint32, n+1)
	colIdx = make([]uint32, 0, 2*(n-1))
	for i := 0; i < n; i++ {
		if i > 0 {
			colIdx = append(colIdx, uint32(i-1))
		}
		if i < n-1 {
			colIdx = append(colIdx, uint32(i+1))
		}
		rowPtr[i+1] = uint32(len(colIdx))
	}
	return rowPtr, colIdx
}
