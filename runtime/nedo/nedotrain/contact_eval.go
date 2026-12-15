package nedotrain

import (
	"fmt"
	"math"

	"m31labs.dev/eos/runtime/nedo"
)

// ContactRollout describes one fixed evaluation case under analytical contact.
type ContactRollout struct {
	Garment                    string  `json:"garment"`
	Motion                     string  `json:"motion"`
	Seed                       uint64  `json:"seed"`
	Vertices                   int     `json:"vertices"`
	Frames                     int     `json:"frames"`
	IterationsPerFrame         int     `json:"iterations_per_frame"`
	ClippedFraction            float64 `json:"clipped_vertex_fraction"`
	RemovedDisplacement        float64 `json:"removed_displacement_fraction"`
	MeanRelativeResidual       float64 `json:"mean_relative_residual"`
	MaxPenetration             float64 `json:"max_penetration_m"`
	MaxPreviousPosePenetration float64 `json:"max_previous_pose_penetration_m"`
	MaxWarmStartPenetration    float64 `json:"max_warm_start_penetration_m"`
}

// RunContactRollouts evaluates every weight file with the same deterministic
// held-out meshes, motions, solver budgets, and analytical contact projection.
func RunContactRollouts(weights *nedo.Weights, smoke, legacyWarmStart bool) ([]ContactRollout, error) {
	return RunContactRolloutsWithStep(weights, smoke, legacyWarmStart, (*nedo.Weights).StepCPU)
}

// RunContactRolloutsWithStep changes the proposal backend while preserving
// contact truncation and the history of accepted displacements.
func RunContactRolloutsWithStep(weights *nedo.Weights, smoke, legacyWarmStart bool, step EvalStep) ([]ContactRollout, error) {
	if step == nil || weights == nil {
		return nil, fmt.Errorf("nedotrain: weights and an evaluation step are required")
	}
	cases := []struct {
		garment string
		seed    uint64
		mesh    func(*RNG, int, int) (*Mesh, error)
	}{
		{"cape", 20261211, GenerateCape},
		{"skirt", 20261213, GenerateSkirt},
		{"cape", 20261217, GenerateCape},
		{"skirt", 20261219, GenerateSkirt},
	}
	frames, minVerts, maxVerts := 24, 120, 240
	if smoke {
		frames, minVerts, maxVerts = 3, 48, 80
	}
	const iterations = 10
	output := make([]ContactRollout, 0, len(cases))
	for _, test := range cases {
		rng := NewRNG(test.seed)
		mesh, err := test.mesh(rng, minVerts, maxVerts)
		if err != nil {
			return nil, err
		}
		inst, err := SpawnSim(rng, SpawnOptions{H: 1.0 / 300, ScaleInit: float64(weights.Config.ScaleInit),
			Horizons: []int{frames}, Library: []*Mesh{mesh}, ContactTruncation: true, legacyWarmStart: legacyWarmStart})
		if err != nil {
			return nil, err
		}
		report := ContactRollout{Garment: test.garment, Motion: inst.Motion.Kind, Seed: test.seed,
			Vertices: mesh.N, Frames: frames, IterationsPerFrame: iterations}
		state, err := nedo.NewHistoryState(mesh.N, weights.Config)
		if err != nil {
			return nil, err
		}
		freeProposals, clipped := 0, 0
		var proposedDistance, removedDistance float64
		res := stepResult{g32: make([]float32, 3*mesh.N)}
		for frame := range frames {
			// Measure the cloth carried from the previous frame against the
			// new colliders, then measure the inertial prediction separately.
			report.MaxPreviousPosePenetration = max(report.MaxPreviousPosePenetration, maxRolloutPenetration(inst, inst.XPrev))
			report.MaxWarmStartPenetration = max(report.MaxWarmStartPenetration, maxRolloutPenetration(inst, inst.XCurr))
			initial := math.Sqrt(dotF64(inst.GCurr, inst.GCurr))
			for iteration := range iterations {
				for i, v := range inst.GCurr {
					res.g32[i] = float32(v)
				}
				state.Scale = inst.SPrev
				if weights.Config.CurvaturePrecond || weights.Config.EdgeWeightAgg {
					state.DiagH = instanceDiagH(inst, inst.XCurr, state.DiagH)
				}
				dx, err := step(weights, state, res.g32, mesh.RowPtr, mesh.ColIdx)
				if err != nil {
					return nil, fmt.Errorf("contact rollout %s frame %d iteration %d: %w", test.garment, frame, iteration, err)
				}
				if len(dx) != len(res.g32) {
					return nil, fmt.Errorf("nedotrain: invalid contact proposal length %d", len(dx))
				}
				res.sNew = state.Scale
				res.dx = append(res.dx[:0], dx...)
				if err := finishInstanceStep(inst, &res, weights.Config, false); err != nil {
					return nil, err
				}
				if !isFinite(res.eNext) || !isFinite(res.maxX) {
					return nil, fmt.Errorf("nonfinite contact rollout for %s seed %d at frame %d iteration %d", test.garment, test.seed, frame, iteration)
				}
				for v, fraction := range res.contactFractions {
					if mesh.Fixed[v] {
						continue
					}
					i := 3 * v
					x, y, z := float64(res.predicted[i]), float64(res.predicted[i+1]), float64(res.predicted[i+2])
					length := math.Sqrt(x*x + y*y + z*z)
					proposedDistance += length
					removedDistance += length * (1 - float64(fraction))
					freeProposals++
					if fraction < 1 {
						clipped++
					}
				}
				if state.KHis > 0 {
					copy(state.GradHist[len(res.g32):], state.GradHist)
					copy(state.DXHist[len(res.dx):], state.DXHist)
					copy(state.GradHist, res.g32)
					copy(state.DXHist, res.dx)
				}
				inst.XCurr, inst.GCurr, inst.ECurr, inst.SPrev = res.xNext, res.gNext, res.eNext, res.sNew
			}
			report.MeanRelativeResidual += math.Sqrt(dotF64(inst.GCurr, inst.GCurr)) / max(initial, 1e-12)
			report.MaxPenetration = max(report.MaxPenetration, maxRolloutPenetration(inst, inst.XCurr))
			if frame+1 < frames {
				inst.Advance(false, rng)
			}
		}
		report.MeanRelativeResidual /= float64(frames)
		report.ClippedFraction = float64(clipped) / float64(max(freeProposals, 1))
		report.RemovedDisplacement = removedDistance / max(proposedDistance, 1e-12)
		output = append(output, report)
	}
	return output, nil
}

func maxRolloutPenetration(inst *SimInstance, positions []float64) float64 {
	var depth float64
	for i, fixed := range inst.Mesh.Fixed {
		if fixed {
			continue
		}
		j := 3 * i
		p := [3]float64(positions[j : j+3])
		depth = max(depth, inst.FloorY-p[1])
		for c, r := range inst.CapR {
			a := [3]float64(inst.CapACur[3*c : 3*c+3])
			b := [3]float64(inst.CapBCur[3*c : 3*c+3])
			d, _, _ := capsuleDistance(p, a, b, r)
			depth = max(depth, -d)
		}
	}
	return depth
}
