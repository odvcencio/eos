package eosruntime

import (
	"errors"
	"math"
)

// SafeOddTanh computes an overflow-free odd FP32 tanh matching softcap_linear_ce.py:
// Taylor polynomial for |x| < 0.05 and (1 - exp(-2|x|)) / (1 + exp(-2|x|)) * sign(x) outside.
func SafeOddTanh(x float32) float32 {
	ax := float64(x)
	sign := 1.0
	if ax < 0 {
		sign = -1.0
		ax = -ax
	}
	if ax < 0.05 {
		x2 := ax * ax
		// x - x^3/3 + 2x^5/15 - 17x^7/315
		return float32(sign * ax * (1.0 + x2*(-1.0/3.0+x2*(2.0/15.0-x2*17.0/315.0))))
	}
	e := math.Exp(-2.0 * ax)
	return float32(sign * (1.0 - e) / (1.0 + e))
}

func safeOddTanhDeriv(x float32) float32 {
	t := float64(SafeOddTanh(x))
	return float32(1.0 - t*t)
}

// CompactActiveRows returns indices of unmasked rows (targets[i] >= 0), enabling
// masked prompt/padding rows to be skipped before lm_head/CE work.
func CompactActiveRows(targets []int) []int {
	out := make([]int, 0, len(targets))
	for i, t := range targets {
		if t >= 0 {
			out = append(out, i)
		}
	}
	return out
}

// RowScalars stores the O(1)-memory summary (only 4 FP32 scalars per row!) needed
// for exact analytical backward passes without materializing [N, V] probability matrices.
type RowScalars struct {
	LSES float32 // student log-sum-exp
	LSET float32 // teacher log-sum-exp (unused for pure CE)
	KS   float32 // student target logit (softcapped)
	Loss float32 // scalar loss value
}

func applySoftcap(x, softcap float32) float32 {
	if softcap <= 0 {
		return x
	}
	return softcap * SafeOddTanh(x/softcap)
}

func applySoftcapDeriv(x, softcap float32) float32 {
	if softcap <= 0 {
		return 1.0
	}
	return safeOddTanhDeriv(x / softcap)
}

// TwoPassSoftcapCE computes softcapped cross-entropy in FP32 using two streaming passes,
// storing only 4 scalars per row.
func TwoPassSoftcapCE(logits []float32, target int, softcap float32) (RowScalars, error) {
	if len(logits) == 0 || target < 0 || target >= len(logits) {
		return RowScalars{}, errors.New("jsd_ce: invalid logits or target")
	}
	m := float64(-math.MaxFloat32)
	for _, z := range logits {
		v := float64(applySoftcap(z, softcap))
		if v > m {
			m = v
		}
	}
	sum := 0.0
	for _, z := range logits {
		sum += math.Exp(float64(applySoftcap(z, softcap)) - m)
	}
	lse := float32(m + math.Log(sum))
	ks := applySoftcap(logits[target], softcap)
	return RowScalars{LSES: lse, KS: ks, Loss: lse - ks}, nil
}

// BackwardSoftcapCE computes dLoss/dLogit analytically from RowScalars (zero stored probs!).
func BackwardSoftcapCE(logits []float32, target int, softcap float32, saved RowScalars, outGrad []float32) error {
	if len(logits) == 0 || len(outGrad) != len(logits) || target < 0 || target >= len(logits) {
		return errors.New("jsd_ce: invalid backward shapes")
	}
	for i, z := range logits {
		sc := applySoftcap(z, softcap)
		p := math.Exp(float64(sc - saved.LSES))
		if i == target {
			p -= 1.0
		}
		outGrad[i] = float32(p) * applySoftcapDeriv(z, softcap)
	}
	return nil
}

// TwoPassJSD computes generalized Jensen-Shannon divergence between student and teacher
// logits in FP32 using two streaming passes and O(1) memory per row (4 scalars saved).
// beta in (0, 1) mixes M = beta*P_s + (1-beta)*P_t; beta=0.5 is symmetric JSD.
func TwoPassJSD(student, teacher []float32, beta, temp float32) (RowScalars, error) {
	if len(student) == 0 || len(student) != len(teacher) {
		return RowScalars{}, errors.New("jsd_ce: student/teacher length mismatch")
	}
	if beta <= 0 || beta >= 1 {
		beta = 0.5
	}
	if temp <= 0 {
		temp = 1.0
	}
	invT := float64(1.0 / temp)
	ms, mt := -math.MaxFloat64, -math.MaxFloat64
	for i := range student {
		sv := float64(student[i]) * invT
		tv := float64(teacher[i]) * invT
		if sv > ms {
			ms = sv
		}
		if tv > mt {
			mt = tv
		}
	}
	ss, st := 0.0, 0.0
	for i := range student {
		ss += math.Exp(float64(student[i])*invT - ms)
		st += math.Exp(float64(teacher[i])*invT - mt)
	}
	lseS := ms + math.Log(ss)
	lseT := mt + math.Log(st)

	// Pass 2: accumulate JSD purely in registers (zero heap allocation!).
	b := float64(beta)
	ob := 1.0 - b
	loss := 0.0
	for i := range student {
		logPs := float64(student[i])*invT - lseS
		logPt := float64(teacher[i])*invT - lseT
		ps := math.Exp(logPs)
		pt := math.Exp(logPt)
		pm := b*ps + ob*pt
		if pm > 0 {
			logPm := math.Log(pm)
			loss += b*ps*(logPs-logPm) + ob*pt*(logPt-logPm)
		}
	}
	return RowScalars{
		LSES: float32(lseS),
		LSET: float32(lseT),
		KS:   beta,
		Loss: float32(loss),
	}, nil
}

// BackwardJSD computes d(JSD)/d(student_i) analytically using only the 4 saved scalars!
func BackwardJSD(student, teacher []float32, beta, temp float32, saved RowScalars, outGrad []float32) error {
	if len(student) == 0 || len(student) != len(teacher) || len(outGrad) != len(student) {
		return errors.New("jsd_ce: invalid JSD backward shapes")
	}
	if beta <= 0 || beta >= 1 {
		beta = 0.5
	}
	if temp <= 0 {
		temp = 1.0
	}
	invT := float64(1.0 / temp)
	b := float64(beta)
	ob := 1.0 - b
	lseS := float64(saved.LSES)
	lseT := float64(saved.LSET)

	// Compute E_{P_s}[log(P_s / P_m)] in register pass 1.
	meanKL := 0.0
	for i := range student {
		logPs := float64(student[i])*invT - lseS
		logPt := float64(teacher[i])*invT - lseT
		ps := math.Exp(logPs)
		pt := math.Exp(logPt)
		pm := b*ps + ob*pt
		if pm > 0 {
			meanKL += ps * (logPs - math.Log(pm))
		}
	}
	for i := range student {
		logPs := float64(student[i])*invT - lseS
		logPt := float64(teacher[i])*invT - lseT
		ps := math.Exp(logPs)
		pt := math.Exp(logPt)
		pm := b*ps + ob*pt
		klTerm := 0.0
		if pm > 0 {
			klTerm = logPs - math.Log(pm)
		}
		outGrad[i] = float32(b * invT * ps * (klTerm - meanKL))
	}
	return nil
}
