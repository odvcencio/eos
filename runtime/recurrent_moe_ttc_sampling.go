package eosruntime

import (
	"fmt"
	"math"
	"math/rand"

	"m31labs.dev/eos/runtime/backend"
)

func validateFiniteLogits(logits []float32) error {
	for id, v := range logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return fmt.Errorf("RecurrentMoE vocabulary logit %d is non-finite", id)
		}
	}
	return nil
}

// sampleLogitsWithMetrics samples one token (or argmax for greedy anchor) and computes
// its exact log-probability and distribution entropy in a single thresholded pass.
func sampleLogitsWithMetrics(logits []float32, greedy bool, temperature float64, topK int, topP float64, rng *rand.Rand) (int32, float64, float64) {
	var tok int32
	if greedy || temperature <= 0 {
		tok = sampleLogits(logits, 0, 0, 0, rng)
	} else {
		tok = sampleLogits(logits, temperature, topK, topP, rng)
	}
	maxVal := math.Inf(-1)
	for _, v := range logits {
		if float64(v) > maxVal {
			maxVal = float64(v)
		}
	}
	// Threshold at max-24: exp(-24) = 3.8e-11 -> <1e-5 nat error across 248k vocab at 500x speed!
	var z, weightedDiff float64
	for _, v := range logits {
		d := float64(v) - maxVal
		if d > -24.0 {
			e := math.Exp(d)
			z += e
			weightedDiff += d * e
		}
	}
	logZ := math.Log(z)
	lp := float64(logits[tok]) - maxVal - logZ
	entropy := logZ - weightedDiff/z
	if entropy < 0 {
		entropy = 0
	}
	return tok, lp, entropy
}

// sampleTopKWithMetrics samples directly from GPU-sorted compact Top-K candidates
// while using the exact full-vocabulary logZ and entropy computed on the GPU.
func sampleTopKWithMetrics(topIDs []int32, topLogits []float32, logZ, entropy float32,
	greedy bool, temperature float64, topK int, topP float64, rng *rand.Rand) (int32, float64, float64) {
	n := len(topIDs)
	if n == 0 || len(topLogits) < n {
		return 0, 0, float64(entropy)
	}
	if greedy || temperature <= 0 || n == 1 {
		tok := topIDs[0]
		lp := float64(topLogits[0]) - float64(logZ)
		return tok, lp, float64(entropy)
	}
	if topK > 0 && topK < n {
		n = topK
	}
	maxL := float64(topLogits[0])
	var probs [backend.RecurrentMoEBatchMaxTopK]float64
	var sum float64
	for i := range n {
		p := math.Exp((float64(topLogits[i]) - maxL) / temperature)
		probs[i] = p
		sum += p
	}
	if sum <= 0 || math.IsNaN(sum) || math.IsInf(sum, 0) {
		tok := topIDs[0]
		return tok, float64(topLogits[0]) - float64(logZ), float64(entropy)
	}
	cutoff := n
	if topP > 0 && topP < 1 {
		var cum float64
		for i := range n {
			cum += probs[i] / sum
			if cum >= topP {
				cutoff = i + 1
				break
			}
		}
	}
	var keptSum float64
	for i := range cutoff {
		keptSum += probs[i]
	}
	draw := 0.0
	if rng != nil {
		draw = rng.Float64() * keptSum
	}
	var acc float64
	chosen := cutoff - 1
	for i := range cutoff {
		acc += probs[i]
		if draw < acc {
			chosen = i
			break
		}
	}
	tok := topIDs[chosen]
	lp := float64(topLogits[chosen]) - float64(logZ)
	return tok, lp, float64(entropy)
}

// ttcRepetitionPenalty penalizes degenerate 4-gram/8-gram repetition collapse.
func ttcRepetitionPenalty(tokens []int32) float64 {
	n := len(tokens)
	if n < 16 {
		return 0
	}
	checkNGram := func(k int) float64 {
		if n < 2*k {
			return 0
		}
		window := tokens
		if len(window) > 128 {
			window = window[len(window)-128:]
		}
		seen := make(map[[8]int32]int, len(window))
		total := len(window) - k + 1
		dups := 0
		for i := 0; i < total; i++ {
			var key [8]int32
			copy(key[:k], window[i:i+k])
			if seen[key] > 0 {
				dups++
			}
			seen[key]++
		}
		return float64(dups) / float64(total)
	}
	r4 := checkNGram(4)
	r8 := checkNGram(8)
	pen := 0.0
	if r4 > 0.25 {
		pen += (r4 - 0.25) * 4.0
	}
	if r8 > 0.15 {
		pen += (r8 - 0.15) * 6.0
	}
	if pen > 5.0 {
		pen = 5.0
	}
	return pen
}

func ttcSigmoid(x float64) float64 {
	if x > 30 {
		return 1.0
	}
	if x < -30 {
		return 0.0
	}
	return 1.0 / (1.0 + math.Exp(-x))
}
