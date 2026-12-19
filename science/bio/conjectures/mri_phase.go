package conjectures

import (
	"fmt"
	"math"
	"math/rand"
)

const (
	// mu0Over4Pi is mu_0 / (4 * pi) in T*m/A.
	mu0Over4Pi = 1e-7

	// protonGyromagneticRatio is gamma for 1H in rad/(s*T).
	protonGyromagneticRatio = 2.6752218744e8

	// OpenNeuro ds005127 reference residual slope statistics (Conjecture #233).
	ds005127ResidualSlopeMean = 0.10
	ds005127ResidualSlopeSD   = 0.11

	// Deterministic seed for Monte Carlo MRI phase SNR simulation.
	mriPhaseSNRSeed = 233
)

// MRISeparationReport summarizes collinearity, conditioning, and magnetic field
// component ratios for separating focal cortical slow-wave currents from smooth
// white-matter currents and slow-wave-locked head-motion phase gradients
// (Conjecture #233).
type MRISeparationReport struct {
	NumVoxels         int
	CorticalVoxels    int
	BuriedVoxels      int
	Gram              [3][3]float64 // Normal-equations Gram matrix X^T X
	CosineSimilarity  [3][3]float64 // Column-normalized Gram matrix (pairwise cosines)
	MaxConfCosine     float64       // Max |cos(theta)| between focal dipole and confounds
	FocalConfoundR2   float64       // R^2 of focal dipole explained by WM sheet + motion gradient
	ProjectedResidual float64       // sqrt(1 - FocalConfoundR2), orthogonal focal fraction
	ConditionNumber   float64       // lambda_max / lambda_min of normalized Gram matrix
	Eigenvalues       [3]float64    // Ascending eigenvalues of normalized Gram matrix
	SensedBzRMS       float64       // RMS of B_z across voxels (Tesla)
	UnsensedBxRMS     float64       // RMS of B_x across voxels (Tesla)
	UnsensedByRMS     float64       // RMS of B_y across voxels (Tesla)
	SensedToUnsensed  float64       // Bz_rms / sqrt(Bx_rms^2 + By_rms^2)
	BzToBxRatio       float64       // Bz_rms / Bx_rms (0 if Bx_rms == 0)
	BzToByRatio       float64       // Bz_rms / By_rms (0 if By_rms == 0)
	ResidualSlopeMean float64       // OpenNeuro ds005127 residual slope reference mean (0.10)
	ResidualSlopeSD   float64       // OpenNeuro ds005127 residual slope reference SD (0.11)
}

// MRIPhaseSNRReport summarizes Monte Carlo recovery of a focal cortical
// slow-wave dipole amplitude from noisy 3T MRI phase measurements
// delta_phi = gamma * Bz * TE after regressing out the smooth white-matter
// current sheet and linear head-motion phase gradient (Conjecture #233).
type MRIPhaseSNRReport struct {
	TESeconds              float64
	PhaseNoiseRad          float64
	Trials                 int
	TrueMomentNAm          float64
	RecoveredMean          float64
	RecoveredStd           float64
	SNR                    float64
	MinDetectableMomentNAm float64
}

// MRIFeasibilityPoint reports analytical phase-SNR feasibility at one field
// strength and coherent averaging count.
type MRIFeasibilityPoint struct {
	FieldStrengthT         float64
	TESeconds              float64
	PhaseNoiseRad          float64
	CoherentTrials         int
	EffectiveNoiseRad      float64
	SingleDipoleSNR        float64
	MinDetectableMomentNAm float64
	TrialsForSNR3At10nAm   int
	FeasibleAt10nAm        bool
}

func biotSavartVec(voxel, srcPos, currentMoment [3]float64) [3]float64 {
	rx := voxel[0] - srcPos[0]
	ry := voxel[1] - srcPos[1]
	rz := voxel[2] - srcPos[2]
	if !finite(rx) || !finite(ry) || !finite(rz) ||
		!finite(currentMoment[0]) || !finite(currentMoment[1]) || !finite(currentMoment[2]) {
		return [3]float64{}
	}
	r2 := rx*rx + ry*ry + rz*rz
	if r2 == 0 || !finite(r2) {
		return [3]float64{}
	}
	r := math.Sqrt(r2)
	invR3 := mu0Over4Pi / (r2 * r)
	if !finite(invR3) {
		return [3]float64{}
	}
	px, py, pz := currentMoment[0], currentMoment[1], currentMoment[2]
	cx := py*rz - pz*ry
	cy := pz*rx - px*rz
	cz := px*ry - py*rx
	return [3]float64{cx * invR3, cy * invR3, cz * invR3}
}

// BiotSavartBz returns the z-component (Tesla) of the magnetic field generated
// at voxel by a current dipole at srcPos with moment currentMoment (A*m):
//
//	B_z = (mu_0 / (4*pi)) * (p x r)_z / |r|^3,   r = voxel - srcPos.
//
// Returns 0 if r == 0 or any input is non-finite.
func BiotSavartBz(voxel, srcPos, currentMoment [3]float64) float64 {
	return biotSavartVec(voxel, srcPos, currentMoment)[2]
}

// BuildSlowWaveDesign builds an N x 3 regression design matrix X over voxels:
//   - Column 0: focal cortical dipole B_z at dipolePos with moment dipoleDir.
//   - Column 1: smooth white-matter current sheet B_z (averaged over a planar
//     Gaussian-weighted 5x5 sheet positioned deeper along -z below dipolePos).
//   - Column 2: linear head-motion phase gradient along centered voxel coords.
func BuildSlowWaveDesign(voxels [][3]float64, dipolePos [3]float64, dipoleDir [3]float64) (X [][]float64) {
	n := len(voxels)
	X = make([][]float64, n)
	if n == 0 {
		return X
	}

	var meanX, meanY, meanZ float64
	for _, v := range voxels {
		meanX += v[0]
		meanY += v[1]
		meanZ += v[2]
	}
	invN := 1.0 / float64(n)
	meanX *= invN
	meanY *= invN
	meanZ *= invN

	// Smooth white-matter sheet: 5x5 dipoles spanning [-0.03, 0.03] m laterally,
	// seated 0.012 m deeper than the focal cortical dipole.
	const (
		sheetHalf  = 2
		sheetStep  = 0.015 // m
		sheetDepth = 0.012 // m
		sheetSigma = 0.025 // m
	)
	type weightedDipole struct {
		pos    [3]float64
		weight float64
	}
	sheet := make([]weightedDipole, 0, (2*sheetHalf+1)*(2*sheetHalf+1))
	var wSum float64
	invTwoSigma2 := 1.0 / (2.0 * sheetSigma * sheetSigma)
	for ix := -sheetHalf; ix <= sheetHalf; ix++ {
		for iy := -sheetHalf; iy <= sheetHalf; iy++ {
			dx := float64(ix) * sheetStep
			dy := float64(iy) * sheetStep
			w := math.Exp(-(dx*dx + dy*dy) * invTwoSigma2)
			sheet = append(sheet, weightedDipole{
				pos:    [3]float64{dipolePos[0] + dx, dipolePos[1] + dy, dipolePos[2] - sheetDepth},
				weight: w,
			})
			wSum += w
		}
	}
	invWSum := 1.0 / wSum

	// Unit linear motion-gradient axis combining in-plane and through-plane drift.
	invSqrt3 := 1.0 / math.Sqrt(3.0)
	for i, v := range voxels {
		focalBz := BiotSavartBz(v, dipolePos, dipoleDir)
		var sheetBz float64
		for _, sd := range sheet {
			sheetBz += sd.weight * BiotSavartBz(v, sd.pos, dipoleDir)
		}
		sheetBz *= invWSum
		motionGrad := ((v[0] - meanX) + (v[1] - meanY) + (v[2] - meanZ)) * invSqrt3
		X[i] = []float64{focalBz, sheetBz, motionGrad}
	}
	return X
}

// symmetricEigen3 computes ascending eigenvalues of a symmetric 3x3 matrix via
// Jacobi rotations.
func symmetricEigen3(a [3][3]float64) ([3]float64, error) {
	const maxIter = 64
	for iter := 0; iter < maxIter; iter++ {
		// Find largest off-diagonal entry.
		p, q := 0, 1
		maxOff := math.Abs(a[0][1])
		if v := math.Abs(a[0][2]); v > maxOff {
			p, q, maxOff = 0, 2, v
		}
		if v := math.Abs(a[1][2]); v > maxOff {
			p, q, maxOff = 1, 2, v
		}
		if maxOff <= 1e-15 {
			break
		}
		app, aqq, apq := a[p][p], a[q][q], a[p][q]
		tau := (aqq - app) / (2.0 * apq)
		var t float64
		if tau >= 0 {
			t = 1.0 / (tau + math.Sqrt(1.0+tau*tau))
		} else {
			t = -1.0 / (-tau + math.Sqrt(1.0+tau*tau))
		}
		c := 1.0 / math.Sqrt(1.0+t*t)
		s := t * c
		a[p][p] = app - t*apq
		a[q][q] = aqq + t*apq
		a[p][q] = 0
		a[q][p] = 0
		r := 3 - p - q
		arp, arq := a[r][p], a[r][q]
		a[r][p] = c*arp - s*arq
		a[p][r] = a[r][p]
		a[r][q] = s*arp + c*arq
		a[q][r] = a[r][q]
	}
	vals := [3]float64{a[0][0], a[1][1], a[2][2]}
	if !finite(vals[0]) || !finite(vals[1]) || !finite(vals[2]) {
		return [3]float64{}, fmt.Errorf("conjectures: non-finite Gram eigenvalues")
	}
	// Sort ascending (3-element network).
	if vals[0] > vals[1] {
		vals[0], vals[1] = vals[1], vals[0]
	}
	if vals[1] > vals[2] {
		vals[1], vals[2] = vals[2], vals[1]
	}
	if vals[0] > vals[1] {
		vals[0], vals[1] = vals[1], vals[0]
	}
	return vals, nil
}

func defaultSlowWaveSetup() (voxels [][3]float64, corticalCount int, dipolePos, dipoleDir [3]float64) {
	voxels = make([][3]float64, 0, 82)
	// Cortical patch: 5x5x2 voxels above the focal dipole.
	for ix := -2; ix <= 2; ix++ {
		for iy := -2; iy <= 2; iy++ {
			for iz := 0; iz < 2; iz++ {
				voxels = append(voxels, [3]float64{
					float64(ix) * 0.010,
					float64(iy) * 0.010,
					0.008 + float64(iz)*0.006,
				})
			}
		}
	}
	corticalCount = len(voxels)
	// Buried insula / sulcus patch: 4x4x2 voxels seated deeper below the cortex.
	for ix := 0; ix < 4; ix++ {
		for iy := 0; iy < 4; iy++ {
			for iz := 0; iz < 2; iz++ {
				voxels = append(voxels, [3]float64{
					-0.015 + float64(ix)*0.010,
					-0.015 + float64(iy)*0.010,
					-0.022 + float64(iz)*0.008,
				})
			}
		}
	}
	dipolePos = [3]float64{0.0, 0.0, 0.004}
	// Oblique macroscopic cortical current dipole (10 nA*m magnitude) so all
	// three field components (Bx, By, Bz) are non-zero across the voxel grid.
	dipoleDir = [3]float64{0.80e-8, 0.20e-8, 0.5656854249e-8}
	return voxels, corticalCount, dipolePos, dipoleDir
}

func invertSym3(a [3][3]float64) ([3][3]float64, error) {
	c00 := a[1][1]*a[2][2] - a[1][2]*a[2][1]
	c01 := -(a[1][0]*a[2][2] - a[1][2]*a[2][0])
	c02 := a[1][0]*a[2][1] - a[1][1]*a[2][0]
	det := a[0][0]*c00 + a[0][1]*c01 + a[0][2]*c02
	if !finite(det) || math.Abs(det) <= 1e-15 {
		return [3][3]float64{}, fmt.Errorf("conjectures: singular 3x3 normal-equations matrix (det=%g)", det)
	}
	invDet := 1.0 / det
	c11 := a[0][0]*a[2][2] - a[0][2]*a[2][0]
	c12 := -(a[0][0]*a[2][1] - a[0][1]*a[2][0])
	c22 := a[0][0]*a[1][1] - a[0][1]*a[1][0]
	return [3][3]float64{
		{c00 * invDet, c01 * invDet, c02 * invDet},
		{c01 * invDet, c11 * invDet, c12 * invDet},
		{c02 * invDet, c12 * invDet, c22 * invDet},
	}, nil
}

// SimulateMRIPhaseSNR simulates 3T MRI phase measurements
// delta_phi = gamma * Bz * TE with deterministic seeded Gaussian phase noise,
// solves the 3-regressor normal equations (focal cortical dipole + smooth
// white-matter sheet + linear motion phase gradient) across trials, and reports
// the recovered focal amplitude mean/std (nA*m), SNR, and minimum detectable
// dipole moment at SNR=3.
func SimulateMRIPhaseSNR(teSeconds, phaseNoiseRad float64, trials int) (MRIPhaseSNRReport, error) {
	if !finite(teSeconds) || teSeconds <= 0 {
		return MRIPhaseSNRReport{}, fmt.Errorf("conjectures: teSeconds must be finite and > 0, got %g", teSeconds)
	}
	if !finite(phaseNoiseRad) || phaseNoiseRad < 0 {
		return MRIPhaseSNRReport{}, fmt.Errorf("conjectures: phaseNoiseRad must be finite and > 0, got %g", phaseNoiseRad)
	}
	if trials <= 0 {
		return MRIPhaseSNRReport{}, fmt.Errorf("conjectures: trials must be > 0, got %d", trials)
	}

	voxels, _, dipolePos, dipoleDir := defaultSlowWaveSetup()
	trueMomentAm := math.Sqrt(dipoleDir[0]*dipoleDir[0] + dipoleDir[1]*dipoleDir[1] + dipoleDir[2]*dipoleDir[2])
	trueMomentNAm := trueMomentAm * 1e9

	X := BuildSlowWaveDesign(voxels, dipolePos, dipoleDir)
	n := len(X)

	// Scale dipole columns to phase (radians) per 1 nA*m focal moment.
	phasePerNAm := (protonGyromagneticRatio * teSeconds) / trueMomentNAm
	A := make([][3]float64, n)
	var colNorm2 [3]float64
	for i, row := range X {
		A[i] = [3]float64{
			phasePerNAm * row[0],
			phasePerNAm * row[1],
			row[2],
		}
		for k := 0; k < 3; k++ {
			colNorm2[k] += A[i][k] * A[i][k]
		}
	}

	var colNorm [3]float64
	for k := 0; k < 3; k++ {
		if colNorm2[k] <= 0 || !finite(colNorm2[k]) {
			return MRIPhaseSNRReport{}, fmt.Errorf("conjectures: degenerate phase design column %d", k)
		}
		colNorm[k] = math.Sqrt(colNorm2[k])
	}

	// Normalize columns before inverting the 3x3 normal matrix for stability.
	C := make([][3]float64, n)
	var gram [3][3]float64
	for i := 0; i < n; i++ {
		for k := 0; k < 3; k++ {
			C[i][k] = A[i][k] / colNorm[k]
		}
		for r := 0; r < 3; r++ {
			for c := 0; c < 3; c++ {
				gram[r][c] += C[i][r] * C[i][c]
			}
		}
	}

	invG, err := invertSym3(gram)
	if err != nil {
		return MRIPhaseSNRReport{}, err
	}

	// Linear OLS estimator weights for focal amplitude (nA*m): beta0 = sum_i w[i] * y[i].
	w := make([]float64, n)
	trueSignal := make([]float64, n)
	invNorm0 := 1.0 / colNorm[0]
	for i := 0; i < n; i++ {
		w[i] = (invG[0][0]*C[i][0] + invG[0][1]*C[i][1] + invG[0][2]*C[i][2]) * invNorm0
		trueSignal[i] = trueMomentNAm * A[i][0]
	}

	rng := rand.New(rand.NewSource(mriPhaseSNRSeed))
	estimates := make([]float64, trials)
	var sum float64
	for t := 0; t < trials; t++ {
		var beta0 float64
		for i := 0; i < n; i++ {
			y := trueSignal[i] + rng.NormFloat64()*phaseNoiseRad
			beta0 += w[i] * y
		}
		estimates[t] = beta0
		sum += beta0
	}
	mean := sum / float64(trials)
	var sumSq float64
	for _, est := range estimates {
		d := est - mean
		sumSq += d * d
	}
	std := math.Sqrt(sumSq / float64(trials-1))
	if !finite(std) || std <= 0 {
		return MRIPhaseSNRReport{}, fmt.Errorf("conjectures: degenerate recovered amplitude std %g", std)
	}
	snr := trueMomentNAm / std
	minDetectable := 3.0 * std

	return MRIPhaseSNRReport{
		TESeconds:              teSeconds,
		PhaseNoiseRad:          phaseNoiseRad,
		Trials:                 trials,
		TrueMomentNAm:          trueMomentNAm,
		RecoveredMean:          mean,
		RecoveredStd:           std,
		SNR:                    snr,
		MinDetectableMomentNAm: minDetectable,
	}, nil
}

// SimulateMRIPhaseSNRSweep computes an analytical feasibility frontier over field
// strengths and coherent averaging counts using the slow-wave design geometry.
func SimulateMRIPhaseSNRSweep(fieldsT []float64, teSeconds float64, baseNoiseAt3T float64, coherentTrials []int) ([]MRIFeasibilityPoint, error) {
	if len(fieldsT) == 0 {
		return nil, fmt.Errorf("conjectures: fieldsT must not be empty")
	}
	for _, field := range fieldsT {
		if !finite(field) || field <= 0 {
			return nil, fmt.Errorf("conjectures: field strengths must be finite and > 0, got %g", field)
		}
	}
	if !finite(teSeconds) || teSeconds <= 0 {
		return nil, fmt.Errorf("conjectures: teSeconds must be finite and > 0, got %g", teSeconds)
	}
	if !finite(baseNoiseAt3T) || baseNoiseAt3T <= 0 {
		return nil, fmt.Errorf("conjectures: baseNoiseAt3T must be finite and > 0, got %g", baseNoiseAt3T)
	}
	if len(coherentTrials) == 0 {
		return nil, fmt.Errorf("conjectures: coherentTrials must not be empty")
	}
	for _, trials := range coherentTrials {
		if trials <= 0 {
			return nil, fmt.Errorf("conjectures: coherent trial counts must be > 0, got %d", trials)
		}
	}

	voxels, _, dipolePos, dipoleDir := defaultSlowWaveSetup()
	momentNorm := math.Sqrt(dipoleDir[0]*dipoleDir[0] + dipoleDir[1]*dipoleDir[1] + dipoleDir[2]*dipoleDir[2])
	unitDir := [3]float64{dipoleDir[0] / momentNorm, dipoleDir[1] / momentNorm, dipoleDir[2] / momentNorm}
	X := BuildSlowWaveDesign(voxels, dipolePos, unitDir)
	var gram [3][3]float64
	for _, row := range X {
		for r := 0; r < 3; r++ {
			for c := 0; c < 3; c++ {
				gram[r][c] += row[r] * row[c]
			}
		}
	}
	var norms [3]float64
	for k := 0; k < 3; k++ {
		if gram[k][k] <= 0 || !finite(gram[k][k]) {
			return nil, fmt.Errorf("conjectures: degenerate MRI design column %d", k)
		}
		norms[k] = math.Sqrt(gram[k][k])
	}
	var corr [3][3]float64
	for r := 0; r < 3; r++ {
		for c := 0; c < 3; c++ {
			corr[r][c] = gram[r][c] / (norms[r] * norms[c])
		}
	}
	invCorr, err := invertSym3(corr)
	if err != nil {
		return nil, err
	}
	invGram00 := invCorr[0][0] / (norms[0] * norms[0])
	if !finite(invGram00) || invGram00 <= 0 {
		return nil, fmt.Errorf("conjectures: invalid analytical variance scale %g", invGram00)
	}
	sdPerRadAm := math.Sqrt(invGram00) / (protonGyromagneticRatio * teSeconds)
	points := make([]MRIFeasibilityPoint, 0, len(fieldsT)*len(coherentTrials))
	for _, field := range fieldsT {
		sigmaB0 := baseNoiseAt3T * (3.0 / field)
		baseSDNAm := sigmaB0 * sdPerRadAm * 1e9
		trialsForSNR3 := int(math.Ceil(math.Pow(3.0*baseSDNAm/10.0, 2)))
		if trialsForSNR3 < 1 {
			trialsForSNR3 = 1
		}
		for _, trials := range coherentTrials {
			effNoise := sigmaB0 / math.Sqrt(float64(trials))
			sdMomentNAm := effNoise * sdPerRadAm * 1e9
			snr := 10.0 / sdMomentNAm
			points = append(points, MRIFeasibilityPoint{
				FieldStrengthT: field, TESeconds: teSeconds, PhaseNoiseRad: sigmaB0,
				CoherentTrials: trials, EffectiveNoiseRad: effNoise,
				SingleDipoleSNR: snr, MinDetectableMomentNAm: 3.0 * sdMomentNAm,
				TrialsForSNR3At10nAm: trialsForSNR3, FeasibleAt10nAm: snr >= 3.0,
			})
		}
	}
	return points, nil
}

// DefaultMRIFeasibilitySweep returns a standard field-strength/coherent-averaging frontier.
func DefaultMRIFeasibilitySweep() ([]MRIFeasibilityPoint, error) {
	return SimulateMRIPhaseSNRSweep([]float64{3.0, 7.0, 11.7}, 0.030, 0.05, []int{1, 100, 10000})
}

// AnalyzeSlowWaveSeparation builds a synthetic 3D cortical patch plus a buried
// insula/sulcus voxel grid, constructs the slow-wave design matrix via
// BuildSlowWaveDesign, and reports the normal-equations Gram matrix, focal vs
// confound collinearity (max cosine similarity and R^2), condition number, and
// sensed (B_z) vs unsensed (B_x, B_y) field amplitude ratios.
func AnalyzeSlowWaveSeparation() (MRISeparationReport, error) {
	voxels, corticalCount, dipolePos, dipoleDir := defaultSlowWaveSetup()
	buriedCount := len(voxels) - corticalCount

	X := BuildSlowWaveDesign(voxels, dipolePos, dipoleDir)

	var gram [3][3]float64
	for _, row := range X {
		for r := 0; r < 3; r++ {
			for c := 0; c < 3; c++ {
				gram[r][c] += row[r] * row[c]
			}
		}
	}

	var norms [3]float64
	for k := 0; k < 3; k++ {
		if gram[k][k] <= 0 || !finite(gram[k][k]) {
			return MRISeparationReport{}, fmt.Errorf("conjectures: degenerate design column %d variance %g", k, gram[k][k])
		}
		norms[k] = math.Sqrt(gram[k][k])
	}

	var cosSim [3][3]float64
	for r := 0; r < 3; r++ {
		for c := 0; c < 3; c++ {
			cosSim[r][c] = gram[r][c] / (norms[r] * norms[c])
		}
	}

	maxConfCos := math.Max(math.Abs(cosSim[0][1]), math.Abs(cosSim[0][2]))
	r01, r02, r12 := cosSim[0][1], cosSim[0][2], cosSim[1][2]
	denom := 1.0 - r12*r12
	var r2 float64
	if denom <= 1e-15 {
		r2 = math.Max(r01*r01, r02*r02)
	} else {
		r2 = (r01*r01 + r02*r02 - 2.0*r01*r02*r12) / denom
	}
	if r2 < 0 {
		r2 = 0
	} else if r2 > 1 {
		r2 = 1
	}

	eigs, err := symmetricEigen3(cosSim)
	if err != nil {
		return MRISeparationReport{}, err
	}
	if eigs[0] <= 0 || !finite(eigs[2]/eigs[0]) {
		return MRISeparationReport{}, fmt.Errorf("conjectures: singular normalized Gram matrix (min eig=%g)", eigs[0])
	}
	cond := eigs[2] / eigs[0]

	var sumBx2, sumBy2, sumBz2 float64
	for _, v := range voxels {
		b := biotSavartVec(v, dipolePos, dipoleDir)
		sumBx2 += b[0] * b[0]
		sumBy2 += b[1] * b[1]
		sumBz2 += b[2] * b[2]
	}
	invN := 1.0 / float64(len(voxels))
	bxRMS := math.Sqrt(sumBx2 * invN)
	byRMS := math.Sqrt(sumBy2 * invN)
	bzRMS := math.Sqrt(sumBz2 * invN)
	unsensedRMS := math.Sqrt(bxRMS*bxRMS + byRMS*byRMS)
	if unsensedRMS == 0 || !finite(bzRMS/unsensedRMS) {
		return MRISeparationReport{}, fmt.Errorf("conjectures: zero unsensed field amplitude")
	}

	var bzToBx, bzToBy float64
	if bxRMS > 0 {
		bzToBx = bzRMS / bxRMS
	}
	if byRMS > 0 {
		bzToBy = bzRMS / byRMS
	}

	return MRISeparationReport{
		NumVoxels:         len(voxels),
		CorticalVoxels:    corticalCount,
		BuriedVoxels:      buriedCount,
		Gram:              gram,
		CosineSimilarity:  cosSim,
		MaxConfCosine:     maxConfCos,
		FocalConfoundR2:   r2,
		ProjectedResidual: math.Sqrt(math.Max(0, 1.0-r2)),
		ConditionNumber:   cond,
		Eigenvalues:       eigs,
		SensedBzRMS:       bzRMS,
		UnsensedBxRMS:     bxRMS,
		UnsensedByRMS:     byRMS,
		SensedToUnsensed:  bzRMS / unsensedRMS,
		BzToBxRatio:       bzToBx,
		BzToByRatio:       bzToBy,
		ResidualSlopeMean: ds005127ResidualSlopeMean,
		ResidualSlopeSD:   ds005127ResidualSlopeSD,
	}, nil
}
