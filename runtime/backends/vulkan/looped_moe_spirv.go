package vulkan

import (
	_ "embed"
	"fmt"
	"math"
)

//go:generate glslangValidator -V --target-env vulkan1.1 -Os -o looped_moe.spv looped_moe.comp
//go:generate glslangValidator -V --target-env vulkan1.1 -Os -o looped_moe_subgroup.spv looped_moe_subgroup.comp

//go:embed looped_moe.spv
var loopedMoESPIRV []byte

//go:embed looped_moe_subgroup.spv
var loopedMoESubgroupSPIRV []byte

// Returns embedded looped SPIR-V bytes.
func LoopedMoESPIRVBytes() []byte { return loopedMoESPIRV }

// LoopedMoESubgroupSPIRVBytes returns the GL_KHR_shader_subgroup_arithmetic SPIR-V module.
func LoopedMoESubgroupSPIRVBytes() []byte { return loopedMoESubgroupSPIRV }

func vkLoopedFinite(x float32) bool {
	return !math.IsNaN(float64(x)) && !math.IsInf(float64(x), 0)
}

func vkLoopedSoftcapValue(x, cap float32) float32 {
	if cap > 0 {
		return cap * float32(math.Tanh(float64(x)/float64(cap)))
	}
	return x
}

func vkLoopedCheckLoRAShape(batch, inDim, outDim, rank int, scale float32) error {
	if batch < 1 || inDim < 1 || outDim < 1 || rank < 1 {
		return fmt.Errorf("invalid LoRA batch shape batch=%d in=%d out=%d rank=%d", batch, inDim, outDim, rank)
	}
	if !vkLoopedFinite(scale) {
		return fmt.Errorf("invalid LoRA scale %g", scale)
	}
	return nil
}

func vkLoopedLoRAForwardHost(x, a, b, dst []float32, batch, inDim, outDim, rank int, scale float32) error {
	if err := vkLoopedCheckLoRAShape(batch, inDim, outDim, rank, scale); err != nil {
		return err
	}
	if len(x) != batch*inDim || len(a) != rank*inDim || len(b) != outDim*rank || len(dst) != batch*outDim {
		return fmt.Errorf("LoRA forward length mismatch x=%d a=%d b=%d dst=%d", len(x), len(a), len(b), len(dst))
	}
	mid := make([]float32, rank)
	for t := range batch {
		for r := range rank {
			var s float32
			for i := range inDim {
				s += a[r*inDim+i] * x[t*inDim+i]
			}
			mid[r] = s
		}
		for o := range outDim {
			var s float32
			for r := range rank {
				s += b[o*rank+r] * mid[r]
			}
			dst[t*outDim+o] += scale * s
		}
	}
	return nil
}

func vkLoopedLoRABackwardHost(x, dy, a, b, dA, dB, dx []float32, batch, inDim, outDim, rank int, scale float32) error {
	if err := vkLoopedCheckLoRAShape(batch, inDim, outDim, rank, scale); err != nil {
		return err
	}
	if len(x) != batch*inDim || len(dy) != batch*outDim || len(a) != rank*inDim || len(b) != outDim*rank {
		return fmt.Errorf("LoRA backward length mismatch x=%d dy=%d a=%d b=%d", len(x), len(dy), len(a), len(b))
	}
	if dA != nil && len(dA) != rank*inDim {
		return fmt.Errorf("LoRA backward dA length %d, want %d", len(dA), rank*inDim)
	}
	if dB != nil && len(dB) != outDim*rank {
		return fmt.Errorf("LoRA backward dB length %d, want %d", len(dB), outDim*rank)
	}
	if dx != nil && len(dx) != batch*inDim {
		return fmt.Errorf("LoRA backward dx length %d, want %d", len(dx), batch*inDim)
	}
	mid := make([]float32, rank)
	dMid := make([]float32, rank)
	for t := range batch {
		for r := range rank {
			var s float32
			for i := range inDim {
				s += a[r*inDim+i] * x[t*inDim+i]
			}
			mid[r] = s
		}
		for r := range rank {
			var s float32
			for o := range outDim {
				s += b[o*rank+r] * dy[t*outDim+o]
			}
			dMid[r] = scale * s
		}
		if dB != nil {
			for o := range outDim {
				for r := range rank {
					dB[o*rank+r] += scale * dy[t*outDim+o] * mid[r]
				}
			}
		}
		if dA != nil {
			for r := range rank {
				for i := range inDim {
					dA[r*inDim+i] += dMid[r] * x[t*inDim+i]
				}
			}
		}
		if dx != nil {
			for i := range inDim {
				var s float32
				for r := range rank {
					s += a[r*inDim+i] * dMid[r]
				}
				dx[t*inDim+i] += s
			}
		}
	}
	return nil
}

func vkLoopedAdamWHost(param, grad, m, v []float32, lr, beta1, beta2, eps, weightDecay float32, step int) error {
	n := len(param)
	if n < 1 || len(grad) != n || len(m) != n || len(v) != n {
		return fmt.Errorf("AdamW length mismatch param=%d grad=%d m=%d v=%d", n, len(grad), len(m), len(v))
	}
	if step < 1 {
		return fmt.Errorf("AdamW step %d must be >= 1", step)
	}
	if !vkLoopedFinite(lr) || !vkLoopedFinite(beta1) || !vkLoopedFinite(beta2) ||
		!vkLoopedFinite(eps) || !vkLoopedFinite(weightDecay) ||
		lr < 0 || beta1 < 0 || beta1 >= 1 || beta2 < 0 || beta2 >= 1 || eps < 0 || weightDecay < 0 {
		return fmt.Errorf("invalid AdamW hyperparameters lr=%g beta1=%g beta2=%g eps=%g wd=%g", lr, beta1, beta2, eps, weightDecay)
	}
	bc1 := 1 - math.Pow(float64(beta1), float64(step))
	bc2 := 1 - math.Pow(float64(beta2), float64(step))
	for i := range n {
		g := float64(grad[i])
		nm := float64(beta1)*float64(m[i]) + (1-float64(beta1))*g
		nv := float64(beta2)*float64(v[i]) + (1-float64(beta2))*g*g
		m[i] = float32(nm)
		v[i] = float32(nv)
		mhat := nm / bc1
		vhat := nv / bc2
		param[i] -= float32(float64(lr) * (mhat/(math.Sqrt(vhat)+float64(eps)) + float64(weightDecay)*float64(param[i])))
	}
	return nil
}

func vkLoopedCrossEntropyKLHost(logits, baseLogits []float32, targets []int32, mask []uint8, lambdaKL float32, dLogits []float32) (float64, float64, int, error) {
	tokens := len(targets)
	if tokens < 1 || len(logits) < 1 || len(logits)%tokens != 0 {
		return 0, 0, 0, fmt.Errorf("invalid CE logits=%d targets=%d", len(logits), tokens)
	}
	vocab := len(logits) / tokens
	if vocab < 1 {
		return 0, 0, 0, fmt.Errorf("invalid CE vocab %d", vocab)
	}
	hasBase := len(baseLogits) > 0
	if hasBase && len(baseLogits) != len(logits) {
		return 0, 0, 0, fmt.Errorf("CE base logits length %d, want %d", len(baseLogits), len(logits))
	}
	if mask != nil && len(mask) != tokens {
		return 0, 0, 0, fmt.Errorf("CE mask length %d, want %d", len(mask), tokens)
	}
	if dLogits != nil && len(dLogits) != len(logits) {
		return 0, 0, 0, fmt.Errorf("CE dLogits length %d, want %d", len(dLogits), len(logits))
	}
	if !vkLoopedFinite(lambdaKL) || lambdaKL < 0 {
		return 0, 0, 0, fmt.Errorf("invalid CE lambdaKL %g", lambdaKL)
	}
	if dLogits != nil {
		for i := range dLogits {
			dLogits[i] = 0
		}
	}
	valid := 0
	for t := range tokens {
		if mask != nil && mask[t] == 0 {
			continue
		}
		target := targets[t]
		if target < 0 || int(target) >= vocab {
			return 0, 0, 0, fmt.Errorf("CE target %d out of range [0,%d)", target, vocab)
		}
		valid++
	}
	if valid == 0 {
		return 0, 0, 0, nil
	}
	var ceTotal, klTotal float64
	probs := make([]float64, vocab)
	baseProbs := make([]float64, vocab)
	for t := range tokens {
		if mask != nil && mask[t] == 0 {
			continue
		}
		row := logits[t*vocab : (t+1)*vocab]
		maxv := float64(row[0])
		for _, x := range row[1:] {
			if float64(x) > maxv {
				maxv = float64(x)
			}
		}
		var sum float64
		for i, x := range row {
			probs[i] = math.Exp(float64(x) - maxv)
			sum += probs[i]
		}
		lse := maxv + math.Log(sum)
		ceTotal += -(float64(row[targets[t]]) - lse)
		if hasBase {
			brow := baseLogits[t*vocab : (t+1)*vocab]
			bmax := float64(brow[0])
			for _, x := range brow[1:] {
				if float64(x) > bmax {
					bmax = float64(x)
				}
			}
			var bsum float64
			for i, x := range brow {
				baseProbs[i] = math.Exp(float64(x) - bmax)
				bsum += baseProbs[i]
			}
			blse := bmax + math.Log(bsum)
			for i := range vocab {
				p := probs[i] / sum
				q := baseProbs[i] / bsum
				if q > 0 && p > 0 {
					klTotal += q * ((float64(brow[i]) - blse) - (float64(row[i]) - lse))
				}
			}
		}
		if dLogits != nil {
			for i := range vocab {
				p := probs[i] / sum
				g := p
				if int32(i) == targets[t] {
					g--
				}
				if hasBase {
					g += float64(lambdaKL) * (p - baseProbs[i]/func() float64 {
						var bs float64
						for _, qv := range baseProbs {
							bs += qv
						}
						return bs
					}())
				}
				dLogits[t*vocab+i] = float32(g / float64(valid))
			}
		}
	}
	return ceTotal / float64(valid), klTotal / float64(valid), valid, nil
}
