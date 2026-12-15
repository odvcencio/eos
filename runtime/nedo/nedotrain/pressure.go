package nedotrain

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"

	"m31labs.dev/eos/runtime/nedo"
)

// PressureSample is a Poisson problem on an open-cell graph, in CSR order.
// Use unit face conductance for a uniform MAC grid and summed face conductance
// for a piecewise-constant coarse grid. A row must list its neighbors once in
// ascending order. Each edge needs a reciprocal edge of the same conductance.
type PressureSample struct {
	RowPtr, ColIdx []uint32
	Conductance    []float32
	RHS            []float32
}

func (s PressureSample) validate() error {
	n := len(s.RHS)
	if n == 0 || len(s.RowPtr) != n+1 || len(s.ColIdx) != len(s.Conductance) ||
		s.RowPtr[0] != 0 || uint64(s.RowPtr[n]) != uint64(len(s.ColIdx)) {
		return errors.New("nedotrain: invalid pressure graph shape")
	}
	for i, rhs := range s.RHS {
		start, end := s.RowPtr[i], s.RowPtr[i+1]
		if start > end || uint64(end) > uint64(len(s.ColIdx)) || !isFinite(float64(rhs)) {
			return fmt.Errorf("nedotrain: invalid pressure row %d", i)
		}
		for j := start; j < end; j++ {
			neighbor := s.ColIdx[j]
			c := s.Conductance[j]
			if uint64(neighbor) >= uint64(n) || int(neighbor) == i || !(c > 0) || !isFinite(float64(c)) ||
				(j > start && s.ColIdx[j-1] >= neighbor) {
				return fmt.Errorf("nedotrain: invalid pressure face at row %d", i)
			}
		}
	}
	for i := range s.RHS {
		for j := s.RowPtr[i]; j < s.RowPtr[i+1]; j++ {
			neighbor := s.ColIdx[j]
			start, end := s.RowPtr[neighbor], s.RowPtr[neighbor+1]
			k, ok := slices.BinarySearch(s.ColIdx[start:end], uint32(i))
			if !ok || s.Conductance[start+uint32(k)] != s.Conductance[j] {
				return fmt.Errorf("nedotrain: pressure face %d–%d must have a reciprocal conductance", i, neighbor)
			}
		}
	}
	return nil
}

func (s PressureSample) apply(dst, p []float32) {
	for i := range dst {
		var sum float64
		for j := s.RowPtr[i]; j < s.RowPtr[i+1]; j++ {
			sum += float64(s.Conductance[j]) * (float64(p[i]) - float64(p[s.ColIdx[j]]))
		}
		dst[i] = float32(sum)
	}
}

// PressureTrainOptions controls detached one-iteration post-training. The
// existing NeDO weights are cloned and from-scratch runs can pass initialized
// weights. Pressure checkpoints use the existing Eos MLL weights format.
type PressureTrainOptions struct {
	Steps        int
	LearningRate float64
}

// PressureTrainStats records teacher-free divergence loss on training samples.
type PressureTrainStats struct {
	InitialLoss float64
	FinalLoss   float64
}

// TrainPressureWarmStart post-trains Eos NeDO on 1/2 ||Lp - b||² using the
// exact graph Laplacian. The backpropagated derivative is L(Lp - b). Only the
// first output channel represents pressure. The initial weights are untouched.
// An exact pressure projector should still certify the proposed iterate.
func TrainPressureWarmStart(ctx context.Context, initial *nedo.Weights, samples []PressureSample, opt PressureTrainOptions) (*nedo.Weights, PressureTrainStats, error) {
	var stats PressureTrainStats
	if initial == nil || initial.Config.Arch != nedo.ArchV1 || len(samples) == 0 ||
		opt.Steps <= 0 || opt.LearningRate <= 0 || !isFinite(opt.LearningRate) {
		return nil, stats, errors.New("nedotrain: pressure training needs NeDO v1 weights, samples, steps and a finite positive learning rate")
	}
	if err := initial.Validate(); err != nil {
		return nil, stats, err
	}
	for _, sample := range samples {
		if err := sample.validate(); err != nil {
			return nil, stats, err
		}
	}
	weights := NewZeroWeights(initial.Config)
	from, to := tensorRefs(initial), tensorRefs(weights)
	for i := range from {
		copy(*to[i].Data, *from[i].Data)
	}
	model, err := NewModel(weights)
	if err != nil {
		return nil, stats, err
	}
	optimizer := NewOptimizer(weights.Config, 0)
	gradients := NewZeroWeights(weights.Config)
	var workspace Workspace
	for i := range opt.Steps {
		if err := ctx.Err(); err != nil {
			return nil, stats, err
		}
		sample := samples[i%len(samples)]
		// One inference step is the intended proposal. Training and inference
		// share the cold history and normalization used by the Eos model.
		in, normalization := pressureInput(weights.Config, sample)
		dx, _, err := model.Forward(&workspace, in)
		if err != nil {
			return nil, stats, err
		}
		loss, up := pressureLoss(sample, dx, normalization, true)
		if !isFinite(loss) {
			return nil, stats, errors.New("nedotrain: pressure loss became non-finite")
		}
		zeroWeights(gradients)
		if err := model.Backward(&workspace, in, up, gradients); err != nil {
			return nil, stats, err
		}
		optimizer.Step(weights, gradients, opt.LearningRate)
		model.Sync()
	}
	for _, sample := range samples {
		initialLoss, err := evaluatePressureLoss(initial, sample)
		if err != nil {
			return nil, stats, err
		}
		finalLoss, err := evaluatePressureLoss(weights, sample)
		if err != nil {
			return nil, stats, err
		}
		stats.InitialLoss += initialLoss / float64(len(samples))
		stats.FinalLoss += finalLoss / float64(len(samples))
	}
	return weights, stats, nil
}

func pressureInput(config nedo.Config, sample PressureSample) (StepInput, float64) {
	n := len(sample.RHS)
	in := StepInput{
		GradCurr: make([]float32, 3*n), GradHist: make([]float32, config.KHis*3*n),
		DXHist: make([]float32, config.KHis*3*n), ScalePrev: config.ScaleInit,
		RowPtr: sample.RowPtr, ColIdx: sample.ColIdx,
	}
	return in, fillPressureGradient(in.GradCurr, sample.RHS)
}

// Only the first channel carries pressure. The other two start and stay zero.
func fillPressureGradient(grad, rhs []float32) float64 {
	var squareSum float64
	for _, x := range rhs {
		squareSum += float64(x) * float64(x)
	}
	normalization := math.Sqrt(squareSum / float64(len(rhs)))
	if normalization == 0 {
		normalization = 1
	}
	for i, x := range rhs {
		grad[3*i] = -float32(float64(x) / normalization)
	}
	return normalization
}

// The exact line minimizer rescales the model's direction in residual
// space. This removes the cloth checkpoint's displacement scale from the
// pressure task and permits a fair teacher-free direction comparison.
func pressureDirection(sample PressureSample, dx []float32, normalization float64) (p, response []float32, scale float32) {
	n := len(sample.RHS)
	p, response = make([]float32, n), make([]float32, n)
	return p, response, pressureDirectionInto(p, response, sample, dx, normalization)
}

func pressureDirectionInto(p, response []float32, sample PressureSample, dx []float32, normalization float64) float32 {
	n := len(p)
	var mean float64
	for i := range p {
		mean += float64(dx[3*i]) / float64(n)
	}
	for i := range p {
		p[i] = float32(float64(dx[3*i]) - mean)
	}
	sample.apply(response, p)
	var dot, square float64
	for i, x := range response {
		dot += float64(x) * (float64(sample.RHS[i]) / normalization)
		square += float64(x) * float64(x)
	}
	if square > 1e-24 {
		return float32(max(-1e6, min(dot/square, 1e6)))
	}
	return 0
}

func pressureLoss(sample PressureSample, dx []float32, normalization float64, backward bool) (float64, []float32) {
	p, residual, scale := pressureDirection(sample, dx, normalization)
	n := len(p)
	var loss float64
	for i := range residual {
		residual[i] = scale*residual[i] - float32(float64(sample.RHS[i])/normalization)
		r := float64(residual[i])
		loss += .5 * r * r / float64(n)
	}
	if !backward {
		return loss, nil
	}
	sample.apply(p, residual)
	grad := make([]float32, 3*n)
	for i := range p {
		grad[3*i] = scale * p[i] / float32(n)
	}
	return loss, grad
}

func evaluatePressureLoss(weights *nedo.Weights, sample PressureSample) (float64, error) {
	in, normalization := pressureInput(weights.Config, sample)
	result, err := weights.ForwardCPU(in.GradCurr, in.GradHist, in.DXHist, in.ScalePrev, in.RowPtr, in.ColIdx)
	if err != nil {
		return 0, err
	}
	loss, _ := pressureLoss(sample, result.DXPred, normalization, false)
	return loss, nil
}

// PredictPressureWarmStart evaluates one NeDO step and converts its pressure
// component back to physical units. Accept the result only after a divergence
// check and retain a conventional pressure projection to finish the solve.
func PredictPressureWarmStart(weights *nedo.Weights, sample PressureSample) ([]float32, error) {
	var ws PressureWorkspace
	dst := make([]float32, len(sample.RHS))
	if err := ws.PredictInto(dst, weights, sample); err != nil {
		return nil, err
	}
	return dst, nil
}

// PressureWorkspace reuses inference buffers across pressure solves. Its zero
// value is ready for use. Use one workspace per concurrent solver.
type PressureWorkspace struct {
	cpu                    nedo.CPUWorkspace
	history                *nedo.HistoryState
	gradient, dx, response []float32
}

// PredictInto writes a cold-history proposal to dst. Use one element per
// pressure row, disjoint from the input. Check divergence before accepting it.
func (ws *PressureWorkspace) PredictInto(dst []float32, weights *nedo.Weights, sample PressureSample) error {
	if weights == nil || weights.Config.Arch != nedo.ArchV1 {
		return errors.New("nedotrain: pressure prediction requires NeDO v1 weights")
	}
	if err := sample.validate(); err != nil {
		return err
	}
	n := len(sample.RHS)
	if len(dst) != n {
		return fmt.Errorf("nedotrain: pressure destination has %d rows, want %d", len(dst), n)
	}
	if ws.history == nil || ws.history.NumVerts != n || ws.history.KHis != weights.Config.KHis {
		history, err := nedo.NewHistoryState(n, weights.Config)
		if err != nil {
			return err
		}
		ws.history = history
		ws.gradient = make([]float32, 3*n)
		ws.dx = make([]float32, 3*n)
		ws.response = make([]float32, n)
	}
	// StepCPUInto only advances the scale. No solver history is carried over.
	ws.history.Scale = weights.Config.ScaleInit
	normalization := fillPressureGradient(ws.gradient, sample.RHS)
	if err := weights.StepCPUInto(ws.dx, &ws.cpu, ws.history, ws.gradient, sample.RowPtr, sample.ColIdx); err != nil {
		return err
	}
	scale := pressureDirectionInto(dst, ws.response, sample, ws.dx, normalization)
	for i, x := range dst {
		dst[i] = float32(float64(x) * float64(scale) * normalization)
		if !isFinite(float64(dst[i])) {
			return errors.New("nedotrain: non-finite pressure prediction")
		}
	}
	return nil
}
