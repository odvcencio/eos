//go:build !darwin || !cgo

package metal

import (
	"fmt"
	"math"

	"m31labs.dev/eos/runtime/backend"
)

var (
	_ backend.LoopedMoEDeviceExecutor   = (*RecurrentMoEResident)(nil)
	_ backend.LoopedMoETrainAccelerator = (*RecurrentMoEResident)(nil)
)

type mtlLoopedStubState struct {
	cfg backend.LoopedModelDeviceConfig
	pos int
}

var errLoopedMetalStub = fmt.Errorf("Metal looped MoE requires macOS with cgo")

// InitLoopedDevice initializes looped device state.
func (m *RecurrentMoEResident) InitLoopedDevice(_ backend.LoopedModelDeviceConfig) error {
	return errLoopedMetalStub
}

// LoadLoopedDenseLayer loads one dense layer.
func (m *RecurrentMoEResident) LoadLoopedDenseLayer(_ backend.LoopedLayerDenseWeightsQ4) error {
	return errLoopedMetalStub
}

// LoadLoopedLoRA loads a needle adapter.
func (m *RecurrentMoEResident) LoadLoopedLoRA(_ backend.MoELoRAWeights) (backend.MoELoRAHandle, error) {
	return nil, errLoopedMetalStub
}

// SetActiveLoopedLoRA activates a loaded adapter.
func (m *RecurrentMoEResident) SetActiveLoopedLoRA(_ backend.MoELoRAHandle) error {
	return errLoopedMetalStub
}

// ResetLoopedStateGPU clears recurrent state.
func (m *RecurrentMoEResident) ResetLoopedStateGPU() error {
	return errLoopedMetalStub
}

// ForwardLoopedTokenGPU advances one token.
func (m *RecurrentMoEResident) ForwardLoopedTokenGPU(_ []float32, _ bool, _ []float32, _ int) (int32, error) {
	return 0, errLoopedMetalStub
}

// SnapshotLoopedStateGPU captures recurrent state.
func (m *RecurrentMoEResident) SnapshotLoopedStateGPU() (*backend.LoopedMoEStateSnapshot, error) {
	return nil, errLoopedMetalStub
}

// RestoreLoopedStateGPU restores recurrent state.
func (m *RecurrentMoEResident) RestoreLoopedStateGPU(_ *backend.LoopedMoEStateSnapshot) error {
	return errLoopedMetalStub
}

// TrainBackendName reports accelerator name.
func (m *RecurrentMoEResident) TrainBackendName() string { return "metal" }

// LoRAForwardBatch accumulates low-rank forward output.
func (m *RecurrentMoEResident) LoRAForwardBatch(x, a, b, dst []float32, batch, inDim, outDim, rank int, scale float32) error {
	noop, err := loopedTrainValidateShapes(batch, inDim, outDim, rank)
	if err != nil || noop {
		return err
	}
	needX, needA, needB, needDst := batch*inDim, rank*inDim, outDim*rank, batch*outDim
	if len(x) < needX || len(a) < needA || len(b) < needB || len(dst) < needDst {
		return fmt.Errorf("looped LoRA forward slices too short: x=%d/%d a=%d/%d b=%d/%d dst=%d/%d",
			len(x), needX, len(a), needA, len(b), needB, len(dst), needDst)
	}
	loopedLoRAForwardCPU(x, a, b, dst, batch, inDim, outDim, rank, scale)
	return nil
}

// LoRABackwardBatch accumulates low-rank gradients.
func (m *RecurrentMoEResident) LoRABackwardBatch(x, dy, a, b, dA, dB, dx []float32, batch, inDim, outDim, rank int, scale float32) error {
	noop, err := loopedTrainValidateShapes(batch, inDim, outDim, rank)
	if err != nil || noop {
		return err
	}
	needX, needDY, needA, needB := batch*inDim, batch*outDim, rank*inDim, outDim*rank
	needDA, needDB, needDX := rank*inDim, outDim*rank, batch*inDim
	if len(x) < needX || len(dy) < needDY || len(a) < needA || len(b) < needB {
		return fmt.Errorf("looped LoRA backward inputs too short: x=%d/%d dy=%d/%d a=%d/%d b=%d/%d",
			len(x), needX, len(dy), needDY, len(a), needA, len(b), needB)
	}
	if (len(dA) > 0 && len(dA) < needDA) || (len(dB) > 0 && len(dB) < needDB) || (len(dx) > 0 && len(dx) < needDX) {
		return fmt.Errorf("looped LoRA backward gradient slices too short: dA=%d/%d dB=%d/%d dx=%d/%d",
			len(dA), needDA, len(dB), needDB, len(dx), needDX)
	}
	loopedLoRABackwardCPU(x, dy, a, b, dA, dB, dx, batch, inDim, outDim, rank, scale)
	return nil
}

// AdamWUpdate applies one optimizer step.
func (m *RecurrentMoEResident) AdamWUpdate(param, grad, mState, vState []float32, lr, beta1, beta2, eps, weightDecay float32, step int) error {
	if len(param) == 0 {
		return nil
	}
	if len(grad) != len(param) || len(mState) != len(param) || len(vState) != len(param) {
		return fmt.Errorf("looped AdamW slices must match: param=%d grad=%d m=%d v=%d", len(param), len(grad), len(mState), len(vState))
	}
	if step < 1 {
		step = 1
	}
	bc1, bc2 := loopedAdamWBiasCorrections(beta1, beta2, step)
	loopedAdamWStepCPU(param, grad, mState, vState, lr, beta1, beta2, eps, weightDecay, bc1, bc2)
	return nil
}

// CrossEntropyKLBackward computes CE/KL losses gradients.
func (m *RecurrentMoEResident) CrossEntropyKLBackward(logits, baseLogits []float32, targets []int32, mask []uint8, lambdaKL float32, dLogits []float32) (float64, float64, int, error) {
	return loopedCrossEntropyKLBackward(logits, baseLogits, targets, mask, lambdaKL, dLogits)
}

func loopedTrainValidateShapes(batch, inDim, outDim, rank int) (bool, error) {
	if batch < 0 || inDim < 0 || outDim < 0 || rank < 0 {
		return false, fmt.Errorf("looped LoRA shapes must be non-negative: batch=%d in=%d out=%d rank=%d", batch, inDim, outDim, rank)
	}
	if batch == 0 || inDim == 0 || outDim == 0 || rank == 0 {
		return true, nil
	}
	return false, nil
}

func loopedLoRAForwardCPU(x, a, b, dst []float32, batch, inDim, outDim, rank int, scale float32) {
	for bi := 0; bi < batch; bi++ {
		xRow := x[bi*inDim : bi*inDim+inDim]
		for o := 0; o < outDim; o++ {
			acc := float32(0)
			for r := 0; r < rank; r++ {
				h := float32(0)
				aRow := a[r*inDim : r*inDim+inDim]
				for i := 0; i < inDim; i++ {
					h += aRow[i] * xRow[i]
				}
				acc += b[o*rank+r] * h
			}
			dst[bi*outDim+o] += scale * acc
		}
	}
}

func loopedLoRABackwardCPU(x, dy, a, b, dA, dB, dx []float32, batch, inDim, outDim, rank int, scale float32) {
	h := make([]float32, rank)
	dh := make([]float32, rank)
	for bi := 0; bi < batch; bi++ {
		xRow := x[bi*inDim : bi*inDim+inDim]
		dyRow := dy[bi*outDim : bi*outDim+outDim]
		for r := 0; r < rank; r++ {
			acc := float32(0)
			aRow := a[r*inDim : r*inDim+inDim]
			for i := 0; i < inDim; i++ {
				acc += aRow[i] * xRow[i]
			}
			h[r] = acc
		}
		if len(dB) > 0 {
			for o := 0; o < outDim; o++ {
				for r := 0; r < rank; r++ {
					dB[o*rank+r] += scale * dyRow[o] * h[r]
				}
			}
		}
		for r := 0; r < rank; r++ {
			acc := float32(0)
			for o := 0; o < outDim; o++ {
				acc += dyRow[o] * b[o*rank+r]
			}
			dh[r] = scale * acc
		}
		if len(dA) > 0 {
			for r := 0; r < rank; r++ {
				for i := 0; i < inDim; i++ {
					dA[r*inDim+i] += dh[r] * xRow[i]
				}
			}
		}
		if len(dx) > 0 {
			for i := 0; i < inDim; i++ {
				acc := float32(0)
				for r := 0; r < rank; r++ {
					acc += dh[r] * a[r*inDim+i]
				}
				dx[bi*inDim+i] += acc
			}
		}
	}
}

func loopedAdamWStepCPU(param, grad, mState, vState []float32, lr, beta1, beta2, eps, weightDecay, bc1, bc2 float32) {
	for i := range param {
		g := grad[i]
		mi := beta1*mState[i] + (1-beta1)*g
		vi := beta2*vState[i] + (1-beta2)*g*g
		mState[i] = mi
		vState[i] = vi
		mhat := mi / bc1
		vhat := vi / bc2
		denom := float32(math.Sqrt(float64(vhat))) + eps
		adapt := float32(0)
		if denom > 0 {
			adapt = mhat / denom
		}
		param[i] -= lr * (adapt + weightDecay*param[i])
	}
}

func loopedAdamWBiasCorrections(beta1, beta2 float32, step int) (float32, float32) {
	bc1 := float32(1 - math.Pow(float64(beta1), float64(step)))
	bc2 := float32(1 - math.Pow(float64(beta2), float64(step)))
	if !(bc1 > 0) {
		bc1 = 1
	}
	if !(bc2 > 0) {
		bc2 = 1
	}
	return bc1, bc2
}

func loopedCrossEntropyKLBackward(logits, baseLogits []float32, targets []int32, mask []uint8, lambdaKL float32, dLogits []float32) (float64, float64, int, error) {
	tokens := len(targets)
	if tokens == 0 {
		return 0, 0, 0, nil
	}
	if len(logits) == 0 || len(logits)%tokens != 0 {
		return 0, 0, 0, fmt.Errorf("looped CE/KL logits %d not divisible by tokens %d", len(logits), tokens)
	}
	vocab := len(logits) / tokens
	if vocab <= 0 {
		return 0, 0, 0, fmt.Errorf("looped CE/KL vocab must be positive")
	}
	if len(baseLogits) != 0 && len(baseLogits) != len(logits) {
		return 0, 0, 0, fmt.Errorf("looped CE/KL base logits %d, want %d", len(baseLogits), len(logits))
	}
	if len(dLogits) != 0 && len(dLogits) != len(logits) {
		return 0, 0, 0, fmt.Errorf("looped CE/KL dLogits %d, want %d", len(dLogits), len(logits))
	}
	if len(mask) != 0 && len(mask) != tokens {
		return 0, 0, 0, fmt.Errorf("looped CE/KL mask %d, want %d", len(mask), tokens)
	}
	hasTeacher := len(baseLogits) != 0
	lam := float64(lambdaKL)
	for i := range dLogits {
		dLogits[i] = 0
	}
	probs := make([]float64, vocab)
	var qprobs []float64
	if hasTeacher {
		qprobs = make([]float64, vocab)
	}
	var ceSum, klSum float64
	valid := 0
	for t := 0; t < tokens; t++ {
		if len(mask) != 0 && mask[t] == 0 {
			continue
		}
		target := targets[t]
		if target < 0 || int(target) >= vocab {
			return 0, 0, 0, fmt.Errorf("looped CE/KL target %d out of range for vocab %d", target, vocab)
		}
		row := logits[t*vocab : t*vocab+vocab]
		mx := float64(row[0])
		for _, v := range row[1:] {
			if float64(v) > mx {
				mx = float64(v)
			}
		}
		var sumExp float64
		for i, v := range row {
			e := math.Exp(float64(v) - mx)
			probs[i] = e
			sumExp += e
		}
		lse := mx + math.Log(sumExp)
		for i := range probs {
			probs[i] /= sumExp
		}
		ceSum += lse - float64(row[target])
		if hasTeacher {
			brow := baseLogits[t*vocab : t*vocab+vocab]
			bmx := float64(brow[0])
			for _, v := range brow[1:] {
				if float64(v) > bmx {
					bmx = float64(v)
				}
			}
			var bSum float64
			for i, v := range brow {
				e := math.Exp(float64(v) - bmx)
				qprobs[i] = e
				bSum += e
			}
			blse := bmx + math.Log(bSum)
			for i := range qprobs {
				qprobs[i] /= bSum
				logq := float64(brow[i]) - blse
				logp := float64(row[i]) - lse
				klSum += qprobs[i] * (logq - logp)
			}
		}
		if len(dLogits) != 0 {
			for i := range probs {
				g := probs[i]
				if int32(i) == target {
					g--
				}
				if hasTeacher {
					g += lam * (probs[i] - qprobs[i])
				}
				dLogits[t*vocab+i] = float32(g)
			}
		}
		valid++
	}
	if valid == 0 {
		return 0, 0, 0, nil
	}
	if len(dLogits) != 0 {
		inv := float32(1.0 / float64(valid))
		for i := range dLogits {
			dLogits[i] *= inv
		}
	}
	return ceSum / float64(valid), klSum / float64(valid), valid, nil
}
