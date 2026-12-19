package mistralops

import (
	"fmt"
	"math"
	"slices"
)

// StateWorkspace is the number of 32-bit words in each activation buffer.
const StateWorkspace = 1 << 20

// ValidateAttention bounds the packed query, current cache row and optional
// index list. Both GPU backends use signed 32-bit element offsets.
func ValidateAttention(layer, pos, capacity, heads, dim, extra int, scale float32, q, k, v []float32, positions []int) error {
	if layer < 0 || pos < 0 || pos >= capacity || heads < 1 || heads > 65535 ||
		dim < 1 || dim > 256 || extra < 0 || extra > 64 || !(scale > 0 && scale <= math.MaxFloat32) {
		return fmt.Errorf("invalid Mistral attention geometry, position or scale")
	}
	width, row := dim+extra, dim+extra
	if extra == 0 {
		row += dim
		if len(v) != dim {
			return fmt.Errorf("invalid MQA value size")
		}
	}
	if capacity > math.MaxInt32/row || len(q) != heads*width || len(k) != width ||
		len(positions) > StateWorkspace-heads*width-row {
		return fmt.Errorf("invalid Mistral attention cache or activation size")
	}
	if extra > 0 && v != nil && !slices.Equal(v, k[:dim]) {
		return fmt.Errorf("MLA value must match the latent key")
	}
	if positions != nil && (len(positions) == 0 || len(positions) > pos+1) {
		return fmt.Errorf("invalid Mistral sparse attention count")
	}
	for _, index := range positions {
		if index < 0 || index > pos {
			return fmt.Errorf("Mistral sparse attention position outside prefix")
		}
	}
	return checkStateInputs(q, k, v)
}

// ValidateDelta checks a step-major list of keys, values and update rates.
// The caller has already transformed beta and decay into rates in [0,1].
func ValidateDelta(layer, pos, heads, keyDim, valueDim, steps int, q, k, v, beta, decay []float32) error {
	if layer < 0 || pos < 0 || pos >= math.MaxInt32 || heads < 1 || heads > 65535 ||
		keyDim < 1 || keyDim > 256 || valueDim < 1 || valueDim > StateWorkspace/heads ||
		steps < 1 || steps > StateWorkspace/heads {
		return fmt.Errorf("invalid Mistral delta geometry or position")
	}
	keys, values := heads*keyDim, heads*valueDim
	if steps > (StateWorkspace-keys-heads)/(keys+values+heads) ||
		len(q) != keys || len(k) != steps*keys || len(v) != steps*values ||
		len(beta) != steps*heads || len(decay) != heads {
		return fmt.Errorf("invalid Mistral delta activation size")
	}
	for _, rates := range [][]float32{beta, decay} {
		for _, rate := range rates {
			if !(rate >= 0 && rate <= 1) {
				return fmt.Errorf("invalid Mistral delta rate")
			}
		}
	}
	return checkStateInputs(q, k, v)
}

func checkStateInputs(inputs ...[]float32) error {
	for _, input := range inputs {
		for _, x := range input {
			if !(x >= -math.MaxFloat32 && x <= math.MaxFloat32) {
				return fmt.Errorf("nonfinite Mistral state input")
			}
		}
	}
	return nil
}
