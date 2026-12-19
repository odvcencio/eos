package mistral

import (
	"fmt"
	"math"
)

// Routed evaluates one MoE token when both branches use the same input.
// Use RoutedWithSharedInput for Nano's separate shortcut and shared streams.
func Routed(c Config, x, routerLogits, bias []float32, scale float32, project func(expert int, projection string, input []float32) ([]float32, error)) ([]float32, error) {
	return RoutedWithSharedInput(c, x, x, routerLogits, bias, scale, project)
}

// RoutedWithSharedInput takes normalized inputs and precomputed logits for
// the routed stream. The caller supplies the routed scale from the checkpoint.
// project must leave inputs unchanged and return independently owned vectors.
// Small 4 uses gate/up/down (w1/w3/w2), Nano uses up/down (w1/w2). Expert -1
// is the full-width shared branch. Expert -2 supplies Nano's latent_in and
// latent_out projections. If LatentNorm is enabled, project must implement
// latent_norm as RMSNorm with routed_expert_norm.weight and the model epsilon.
// It runs once on the weighted sum immediately before latent_out.
func RoutedWithSharedInput(c Config, routed, shared, routerLogits, bias []float32, scale float32, project func(expert int, projection string, input []float32) ([]float32, error)) ([]float32, error) {
	return routeToken(c, routed, shared, routerLogits, bias, scale, nil, nil, project)
}

type tokenSelection struct {
	ids, order []int
	weights    []float64
}

func routeToken(c Config, routed, shared, routerLogits, bias []float32, scale float32,
	prepare func([]int, []float64) error, selected *tokenSelection,
	project func(int, string, []float32) ([]float32, error)) ([]float32, error) {
	m := c.MoE
	if m == nil || m.Experts == 0 || uint64(len(routerLogits)) != m.Experts ||
		m.ExpertsPerToken == 0 || m.ExpertsPerToken > m.Experts || m.SharedExperts > 1 ||
		m.HiddenDim == 0 || m.HiddenDim > math.MaxInt/4 || m.LatentDim > math.MaxInt/4 ||
		c.Dim == 0 || uint64(len(routed)) != c.Dim || m.SharedExperts == 1 && uint64(len(shared)) != c.Dim ||
		project == nil || !finite(scale) || scale <= 0 {
		return nil, fmt.Errorf("mistral: invalid routed expert arguments")
	}
	nano := m.RenormStrategy == "NORMALIZED_SIGMOID"
	if nano {
		if m.BiasSpace != "score" || len(bias) != len(routerLogits) || m.LatentDim == 0 ||
			(m.ExpertsFakeQuant != "" && m.ExpertsFakeQuant != "mxfp4") || c.FFNType != "squared_relu" ||
			!(c.SquaredReLUTanhClampScale > 0 && c.SquaredReLUTanhClampScale <= math.MaxFloat32) ||
			m.LatentNorm && !(c.NormEps > 0 && c.NormEps <= math.MaxFloat32) {
			return nil, fmt.Errorf("mistral: unsupported Nano expert configuration")
		}
	} else if m.RenormStrategy != "" || m.BiasSpace != "" || len(bias) != 0 || m.LatentDim != 0 ||
		m.LatentNorm || m.ExpertsFakeQuant != "" || c.Pattern != "" || c.FFNType != "" || c.SquaredReLUTanhClampScale != 0 {
		return nil, fmt.Errorf("mistral: unsupported Small 4 expert configuration")
	}
	if !finiteVector(routed) || !finiteVector(shared) || !finiteVector(routerLogits) || !finiteVector(bias) {
		return nil, fmt.Errorf("mistral: non-finite MoE input")
	}
	var ids []int
	var weights []float64
	if selected != nil {
		ids, weights = selected.ids, selected.weights
	} else {
		ids, weights = routedTopK(routerLogits, bias, int(m.ExpertsPerToken))
	}
	if prepare != nil {
		if err := prepare(ids, weights); err != nil {
			return nil, err
		}
	}
	apply := func(id int, name string, x []float32, size int) ([]float32, error) {
		y, err := project(id, name, x)
		if err != nil {
			return nil, fmt.Errorf("mistral: expert %d %s: %w", id, name, err)
		}
		if len(y) != size || !finiteVector(y) {
			return nil, fmt.Errorf("mistral: invalid expert %d %s output, expected %d finite values", id, name, size)
		}
		return y, nil
	}
	expert := func(id int, x []float32) ([]float32, error) {
		width := int(m.HiddenDim)
		var gate []float32
		var err error
		if !nano {
			gate, err = apply(id, "gate", x, width)
			if err != nil {
				return nil, err
			}
		}
		up, err := apply(id, "up", x, width)
		if err != nil {
			return nil, err
		}
		for i, v := range up {
			if nano {
				limit := c.SquaredReLUTanhClampScale
				u := limit * math.Tanh(math.Max(0, float64(v))/limit)
				up[i] = float32(u * u)
			} else {
				g := float64(gate[i])
				up[i] = float32(g / (1 + math.Exp(-g)) * float64(v))
			}
		}
		if !finiteVector(up) {
			return nil, fmt.Errorf("mistral: non-finite expert %d activation", id)
		}
		return apply(id, "down", up, len(x))
	}

	in := routed
	var err error
	if nano {
		in, err = apply(-2, "latent_in", routed, int(m.LatentDim))
		if err != nil {
			return nil, err
		}
	}
	out := make([]float32, len(in))
	// Execute hot experts while the cold reads are in flight. Keep each
	// contribution separate until it can be summed in the original order.
	var parts [][]float32
	if selected != nil {
		parts = make([][]float32, len(ids))
		for _, j := range selected.order {
			parts[j], err = expert(ids[j], in)
			if err != nil {
				return nil, err
			}
		}
	}
	for j, id := range ids {
		var v []float32
		if selected == nil {
			v, err = expert(id, in)
			if err != nil {
				return nil, err
			}
		} else {
			v = parts[j]
		}
		w := float32(weights[j]) * scale
		for i := range out {
			out[i] += v[i] * w
		}
	}
	if !finiteVector(out) {
		return nil, fmt.Errorf("mistral: non-finite routed reduction")
	}
	if m.LatentNorm {
		out, err = apply(-2, "latent_norm", out, len(out))
		if err != nil {
			return nil, err
		}
	}
	if nano {
		out, err = apply(-2, "latent_out", out, len(routed))
		if err != nil {
			return nil, err
		}
	}
	if m.SharedExperts == 1 {
		v, err := expert(-1, shared)
		if err != nil {
			return nil, err
		}
		for i := range out {
			out[i] += v[i]
		}
		if !finiteVector(out) {
			return nil, fmt.Errorf("mistral: non-finite shared expert sum")
		}
	}
	return out, nil
}

// routedTopK uses the score bias for selection only. Normalizing in log space
// keeps selected sigmoid weights meaningful even for very negative logits.
func routedTopK(logits, bias []float32, k int) ([]int, []float64) {
	// K is small (4 or 10). Keep the winners ordered and reuse the scores
	// for normalization. Strict comparisons preserve earlier IDs on ties.
	ids := make([]int, k)
	weights := make([]float64, k)
	if k == 0 {
		return ids, weights
	}
	size := 0
	for i, v := range logits {
		score := float64(v)
		if len(bias) != 0 {
			score = 1/(1+math.Exp(-score)) + float64(bias[i])
		}
		if size == k && score <= weights[k-1] {
			continue
		}
		pos := min(size, k-1)
		for pos > 0 && score > weights[pos-1] {
			ids[pos], weights[pos] = ids[pos-1], weights[pos-1]
			pos--
		}
		ids[pos], weights[pos] = i, score
		size = min(size+1, k)
	}
	peak := math.Inf(-1)
	for j, id := range ids {
		v := float64(logits[id])
		if len(bias) != 0 {
			v = math.Min(v, 0) - math.Log1p(math.Exp(-math.Abs(v)))
		}
		weights[j] = v
		peak = math.Max(peak, v)
	}
	total := 0.0
	for j, v := range weights {
		weights[j] = math.Exp(v - peak)
		total += weights[j]
	}
	for j := range weights {
		weights[j] /= total
	}
	return ids, weights
}

func finiteVector(x []float32) bool {
	for _, v := range x {
		if !finite(v) {
			return false
		}
	}
	return true
}

func finite(v float32) bool { return !math.IsNaN(float64(v)) && !math.IsInf(float64(v), 0) }
