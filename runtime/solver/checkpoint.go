package solver

import (
	"fmt"
)

// StepModel defines one-step dynamics.
type StepModel interface {
	// StepForward advances one step.
	StepForward(step int, uPrev, theta []float64) (uNext []float64, err error)
	// StepAdjoint applies transposed step Jacobian.
	StepAdjoint(step int, uPrev, theta, adjNext []float64) (adjPrev, gradTheta []float64, err error)
	// FinalObjective evaluates terminal objective.
	FinalObjective(uFinal, theta []float64) (val float64, dJdU, dJdTheta []float64, err error)
}

// CheckpointConfig holds run settings.
type CheckpointConfig struct {
	NumSteps       int
	MaxCheckpoints int
}

// CheckpointResult holds adjoint outcome.
type CheckpointResult struct {
	FinalState          []float64
	Objective           float64
	GradTheta           []float64
	PeakSlots           int
	RecomputationSteps  int
}

// RunCheckpointedAdjoint computes checkpointed gradient.
func RunCheckpointedAdjoint(model StepModel, u0, theta []float64, cfg CheckpointConfig) (CheckpointResult, error) {
	if model == nil {
		return CheckpointResult{}, fmt.Errorf("solver: nil step model")
	}
	if cfg.NumSteps < 0 {
		return CheckpointResult{}, fmt.Errorf("solver: negative step count")
	}
	if len(u0) == 0 {
		return CheckpointResult{}, fmt.Errorf("solver: empty state")
	}
	if err := checkFinite(u0); err != nil {
		return CheckpointResult{}, err
	}
	if err := checkFinite(theta); err != nil {
		return CheckpointResult{}, err
	}
	n := len(u0)
	numSteps := cfg.NumSteps

	gradTheta := make([]float64, len(theta))
	addGrad := func(contrib []float64) error {
		if len(contrib) == 0 {
			return nil
		}
		if err := checkFinite(contrib); err != nil {
			return err
		}
		if len(gradTheta) == 0 && len(theta) == 0 {
			gradTheta = make([]float64, len(contrib))
		}
		if len(contrib) != len(gradTheta) {
			return fmt.Errorf("solver: gradient contribution length mismatch")
		}
		for i := range contrib {
			gradTheta[i] += contrib[i]
		}
		return nil
	}
	forwardStep := func(step int, uPrev []float64) ([]float64, error) {
		next, err := model.StepForward(step, cloneVec(uPrev), cloneVec(theta))
		if err != nil {
			return nil, err
		}
		if len(next) != n {
			return nil, fmt.Errorf("solver: forward state length mismatch")
		}
		if err := checkFinite(next); err != nil {
			return nil, err
		}
		return cloneVec(next), nil
	}

	// Evenly spaced slots, including zero.
	var slotSteps []int
	if numSteps == 0 {
		slotSteps = []int{0}
	} else {
		maxCheckpoints := cfg.MaxCheckpoints
		if maxCheckpoints < 2 {
			maxCheckpoints = 2
		}
		if maxCheckpoints > numSteps+1 {
			maxCheckpoints = numSteps + 1
		}
		slotSteps = make([]int, maxCheckpoints)
		for i := range slotSteps {
			slotSteps[i] = i * numSteps / (maxCheckpoints - 1)
		}
	}

	checkpoints := make([][]float64, len(slotSteps))
	peakSlots := 0
	storedSlots := 0
	nextSlot := 0
	recordCheckpoint := func(step int, state []float64) {
		for nextSlot < len(slotSteps) && slotSteps[nextSlot] == step {
			checkpoints[nextSlot] = cloneVec(state)
			nextSlot++
			storedSlots++
			if storedSlots > peakSlots {
				peakSlots = storedSlots
			}
		}
	}

	cur := cloneVec(u0)
	recordCheckpoint(0, cur)
	for step := 0; step < numSteps; step++ {
		next, err := forwardStep(step, cur)
		if err != nil {
			return CheckpointResult{}, err
		}
		cur = next
		recordCheckpoint(step+1, cur)
	}
	finalState := cloneVec(cur)

	objective, dJdU, dJdTheta, err := model.FinalObjective(cloneVec(finalState), cloneVec(theta))
	if err != nil {
		return CheckpointResult{}, err
	}
	if !isFiniteNumber(objective) {
		return CheckpointResult{}, fmt.Errorf("solver: non-finite objective")
	}
	if len(dJdU) != n {
		return CheckpointResult{}, fmt.Errorf("solver: dJdU length mismatch")
	}
	if err := checkFinite(dJdU); err != nil {
		return CheckpointResult{}, err
	}
	if err := addGrad(dJdTheta); err != nil {
		return CheckpointResult{}, err
	}
	adj := cloneVec(dJdU)

	recomputationSteps := 0
	for seg := len(slotSteps) - 2; seg >= 0; seg-- {
		segStart := slotSteps[seg]
		segEnd := slotSteps[seg+1]
		if segEnd <= segStart {
			continue
		}
		if checkpoints[seg] == nil {
			return CheckpointResult{}, fmt.Errorf("solver: missing checkpoint")
		}
		segStates := make([][]float64, segEnd-segStart)
		segStates[0] = cloneVec(checkpoints[seg])
		segCur := cloneVec(checkpoints[seg])
		for step := segStart; step < segEnd-1; step++ {
			next, ferr := forwardStep(step, segCur)
			if ferr != nil {
				return CheckpointResult{}, ferr
			}
			recomputationSteps++
			segCur = next
			segStates[step-segStart+1] = cloneVec(segCur)
		}
		for step := segEnd - 1; step >= segStart; step-- {
			adjPrev, stepGrad, aerr := model.StepAdjoint(step, cloneVec(segStates[step-segStart]), cloneVec(theta), cloneVec(adj))
			if aerr != nil {
				return CheckpointResult{}, aerr
			}
			if len(adjPrev) != n {
				return CheckpointResult{}, fmt.Errorf("solver: adjoint state length mismatch")
			}
			if err := checkFinite(adjPrev); err != nil {
				return CheckpointResult{}, err
			}
			if err := addGrad(stepGrad); err != nil {
				return CheckpointResult{}, err
			}
			adj = cloneVec(adjPrev)
		}
	}
	if err := checkFinite(gradTheta); err != nil {
		return CheckpointResult{}, err
	}
	return CheckpointResult{
		FinalState:         finalState,
		Objective:          objective,
		GradTheta:          gradTheta,
		PeakSlots:          peakSlots,
		RecomputationSteps: recomputationSteps,
	}, nil
}
