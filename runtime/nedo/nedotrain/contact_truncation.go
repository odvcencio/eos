package nedotrain

import (
	"math"

	"m31labs.dev/eos/runtime/nedo"
)

const contactRelaxation float32 = 0.85

// finishInstanceStep is shared by CPU and accelerator training. The projection
// coefficient is detached in the backward pass. With a frozen active fraction
// the surrogate is <grad G(x + alpha*dX), alpha*dX>.
func finishInstanceStep(inst *SimInstance, res *stepResult, cfg nedo.Config, backward bool) error {
	for i, fixed := range inst.Mesh.Fixed {
		if fixed {
			clear(res.dx[3*i : 3*i+3])
		}
	}
	if inst.contactTruncation {
		if err := truncateContactStep(inst, res, cfg); err != nil {
			return err
		}
	}
	res.xNext = make([]float64, len(res.dx))
	res.maxX = 0
	for i, v := range inst.XCurr {
		x := v + float64(res.dx[i])
		res.xNext[i] = x
		if a := math.Abs(x); a > res.maxX || math.IsNaN(a) {
			res.maxX = a
		}
	}
	res.gNext = make([]float64, len(res.dx))
	res.eNext = ClothEnergyGrad(res.gNext, res.xNext, inst.YTarget, inst.Masses, inst.Mesh, inst.Mat, inst.H, inst.Ctx)
	if backward {
		res.up = grow(res.up, len(res.dx))
		for i, v := range res.gNext {
			res.up[i] = 0
			if !inst.Mesh.Fixed[i/3] {
				res.up[i] = float32(v)
				if inst.contactTruncation {
					res.up[i] *= res.contactFractions[i/3]
					// The detached applied update is the target of an auxiliary
					// loss weighted by the implicit Euler inertial stiffness.
					correction := float64(res.predicted[i]) - float64(res.dx[i])
					res.up[i] += float32(inst.contactPenalty * (inst.Masses[i/3] / (inst.H * inst.H)) * correction)
				}
			}
		}
	}
	return nil
}

func truncateContactStep(inst *SimInstance, res *stepResult, cfg nedo.Config) error {
	predicted := grow(res.predicted, len(res.dx))
	copy(predicted, res.dx)
	res.predicted = predicted
	n := inst.Mesh.N
	res.contactFractions = grow(res.contactFractions, n)
	colliders := makeAnalyticalColliders(inst.CapACur, inst.CapBCur, inst.CapR, inst.FloorY)
	for i := range n {
		offset := 3 * i
		position := vector32(inst.XCurr[offset:])
		dx := [3]float32(res.dx[offset : offset+3])
		fraction := float32(1)
		for _, collider := range colliders {
			fraction = min(fraction, collider.TruncationFraction(position, dx, contactRelaxation))
		}
		res.contactFractions[i] = fraction
		for j := range dx {
			res.dx[offset+j] *= fraction
		}
	}
	lo, hi := cfg.EffectiveScaleBounds()
	state := nedo.HistoryState{NumVerts: n, Scale: res.sNew, ScaleMin: lo, ScaleMax: hi, RMSEps: cfg.RMSEps}
	if err := state.UpdateAfterTruncation(res.g32, predicted, res.dx); err != nil {
		return err
	}
	res.sNew = state.Scale
	return nil
}

func vector32(v []float64) [3]float32 {
	return [3]float32{float32(v[0]), float32(v[1]), float32(v[2])}
}

func makeAnalyticalColliders(capA, capB, capR []float64, floorY float64) []nedo.ColliderRecord {
	colliders := make([]nedo.ColliderRecord, 1+len(capR))
	colliders[0] = nedo.NewPlaneCollider([3]float32{0, 1, 0}, float32(floorY), 1, 0, 0)
	for i, radius := range capR {
		colliders[i+1] = nedo.NewCapsuleCollider(vector32(capA[3*i:]), vector32(capB[3*i:]), float32(radius), 1, 0, 0)
	}
	return colliders
}

func recoverWarmStart(previous, predicted []float64, fixed []bool, capAPrev, capBPrev, capA, capB, capR []float64, floorY float64) {
	colliders := makeAnalyticalColliders(capA, capB, capR, floorY)
	motion := nedo.PrepareContactMotion(makeAnalyticalColliders(capAPrev, capBPrev, capR, floorY), colliders)
	for i, pinned := range fixed {
		if pinned {
			continue
		}
		j := 3 * i
		dx := [3]float32{float32(predicted[j] - previous[j]), float32(predicted[j+1] - previous[j+1]), float32(predicted[j+2] - previous[j+2])}
		start, _ := motion.WarmStart(vector32(previous[j:]), dx, contactRelaxation)
		for k, v := range start {
			predicted[j+k] = float64(v)
		}
	}
}
