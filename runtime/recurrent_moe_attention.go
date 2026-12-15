package eosruntime

import (
	"fmt"
	"math"
	"slices"

	"m31labs.dev/eos/runtime/backend"
)

type recurrentMoEAttention struct {
	q, k, v, out, index                   *LinearWeight
	qNorm, kNorm, indexQNorm, indexKNorm  []float32
	stride, heads, kvHeads, headWidth     int
	indexHeads, indexWidth, block, budget int
	eps                                   float32
	invFrequency                          []float64
}

type recurrentMoEAttentionState struct {
	keys, values, indexKeys, indexSum []float32
	position                          int
}

func newRecurrentMoEAttention(cfg RecurrentMoETextConfig, read RecurrentMoETensorReader, prefix string, format WeightQuantFormat) (*recurrentMoEAttention, error) {
	if cfg.AttentionBias || cfg.AttentionHeads <= 0 || cfg.KVHeads <= 0 || cfg.AttentionHeads%cfg.KVHeads != 0 || cfg.HeadWidth <= 0 ||
		cfg.IndexerHeads <= 0 || cfg.IndexerKVHeads != 1 || cfg.IndexerBlock <= 0 || cfg.IndexerBudget < cfg.IndexerBlock || cfg.IndexerBudget%cfg.IndexerBlock != 0 {
		return nil, fmt.Errorf("unsupported RecurrentMoE indexed attention geometry")
	}
	rotaryWidth := int(float64(cfg.HeadWidth) * cfg.Rope.Fraction)
	if cfg.Rope.Type != "default" || cfg.Rope.Theta <= 0 || rotaryWidth <= 0 || rotaryWidth%2 != 0 || rotaryWidth > min(cfg.HeadWidth, cfg.IndexerWidth) {
		return nil, fmt.Errorf("unsupported RecurrentMoE text rotary configuration")
	}
	a := &recurrentMoEAttention{stride: cfg.KVHeads * cfg.HeadWidth, heads: cfg.AttentionHeads, kvHeads: cfg.KVHeads, headWidth: cfg.HeadWidth,
		indexHeads: cfg.IndexerHeads, indexWidth: cfg.IndexerWidth, block: cfg.IndexerBlock, budget: cfg.IndexerBudget, eps: cfg.RMSNormEpsilon}
	a.invFrequency = make([]float64, rotaryWidth/2)
	for i := range a.invFrequency {
		a.invFrequency[i] = math.Pow(cfg.Rope.Theta, -float64(2*i)/float64(rotaryWidth))
	}
	var err error
	for _, p := range []struct {
		name       string
		rows, cols int
		dst        **LinearWeight
		format     WeightQuantFormat
	}{
		{"q_proj", a.heads * a.headWidth * 2, cfg.HiddenSize, &a.q, format},
		{"k_proj", a.stride, cfg.HiddenSize, &a.k, format},
		{"v_proj", a.stride, cfg.HiddenSize, &a.v, format},
		{"o_proj", cfg.HiddenSize, a.heads * a.headWidth, &a.out, format},
		{"indexer.index_qk_proj", (a.indexHeads + 1) * a.indexWidth, cfg.HiddenSize, &a.index, WeightFormatF32},
	} {
		*p.dst, err = recurrentMoEMatrixFormat(read, prefix+p.name+".weight", nil, p.rows, p.cols, p.format)
		if err != nil {
			return nil, err
		}
	}
	for _, p := range []struct {
		name  string
		width int
		dst   *[]float32
	}{
		{"q_norm", a.headWidth, &a.qNorm}, {"k_norm", a.headWidth, &a.kNorm},
		{"indexer.q_layernorm", a.indexWidth, &a.indexQNorm}, {"indexer.k_layernorm", a.indexWidth, &a.indexKNorm},
	} {
		*p.dst, err = recurrentMoETensor(read, prefix+p.name+".weight", nil, int64(p.width))
		if err != nil {
			return nil, err
		}
		for i := range *p.dst {
			(*p.dst)[i]++
		}
	}
	return a, nil
}

func (a *recurrentMoEAttention) rotary(position int) (sines, cosines []float32) {
	sines, cosines = make([]float32, len(a.invFrequency)), make([]float32, len(a.invFrequency))
	a.rotaryInto(position, sines, cosines)
	return sines, cosines
}

func (a *recurrentMoEAttention) rotaryInto(position int, sines, cosines []float32) {
	for i, f := range a.invFrequency {
		s, c := math.Sincos(float64(position) * f)
		sines[i], cosines[i] = float32(s), float32(c)
	}
}

func recurrentMoERotate(x, sines, cosines []float32) {
	for i, sin := range sines {
		j := i + len(sines)
		left, right := x[i], x[j]
		x[i] = left*cosines[i] - right*sin
		x[j] = right*cosines[i] + left*sin
	}
}

func (a *recurrentMoEAttention) selectTokens(x []float32, state *recurrentMoEAttentionState, sines, cosines []float32) []int {
	qk := make([]float32, a.index.Rows)
	a.index.MatVec(qk, x, nil)
	return a.selectProjectedTokens(qk, state, sines, cosines)
}

func (a *recurrentMoEAttention) selectProjectedTokens(qk []float32, state *recurrentMoEAttentionState, sines, cosines []float32) []int {
	current := qk[len(qk)-a.indexWidth:]
	for i, v := range current {
		state.indexSum[i] += v
	}
	tokens := state.position + 1
	if tokens%a.block == 0 {
		for i := range state.indexSum {
			state.indexSum[i] /= float32(a.block)
		}
		rmsNormInto(state.indexSum, state.indexSum, a.indexKNorm, a.eps)
		startSin, startCos := a.rotary(tokens - a.block)
		recurrentMoERotate(state.indexSum, startSin, startCos)
		state.indexKeys = append(state.indexKeys, state.indexSum...)
		clear(state.indexSum)
	}
	blocks, top := tokens/a.block, a.budget/a.block
	if blocks <= top {
		return nil // Every visible token is selected, including the current partial block.
	}
	queries := qk[:a.indexHeads*a.indexWidth]
	for head := range a.indexHeads {
		q := queries[head*a.indexWidth : (head+1)*a.indexWidth]
		rmsNormInto(q, q, a.indexQNorm, a.eps)
		recurrentMoERotate(q, sines, cosines)
	}
	return recurrentMoESelectBlocks(queries, state.indexKeys, a.indexHeads, a.indexWidth, a.block, top, tokens)
}

func recurrentMoESelectBlocks(queries, keys []float32, heads, width, block, top, tokens int) []int {
	blocks := tokens / block
	ranks := make(scoreHeap, 0, top)
	for i := range blocks {
		key := keys[i*width : (i+1)*width]
		var total float32
		for h := range heads {
			total += max(0, backend.DotF32(queries[h*width:(h+1)*width], key))
		}
		ranks = ranks.add(i, float64(total))
	}
	// Order the selected blocks once before expanding them into token positions.
	slices.SortFunc(ranks, func(a, b scoredID) int { return int(a.id) - int(b.id) })
	positions := make([]int, 0, top*block+tokens%block)
	for _, entry := range ranks {
		for j := range block {
			positions = append(positions, int(entry.id)*block+j)
		}
	}
	for i := blocks * block; i < tokens; i++ {
		positions = append(positions, i)
	}
	return positions
}

func (a *recurrentMoEAttention) step(dst, x []float32, state *recurrentMoEAttentionState) {
	queryGate, key, value := make([]float32, a.q.Rows), make([]float32, a.stride), make([]float32, a.stride)
	a.q.MatVec(queryGate, x, nil)
	a.k.MatVec(key, x, nil)
	a.v.MatVec(value, x, nil)
	result := make([]float32, a.heads*a.headWidth)
	a.attend(result, x, queryGate, key, value, state)
	a.out.MatVec(dst, result, nil)
}

func (a *recurrentMoEAttention) attend(result, x, queryGate, key, value []float32, state *recurrentMoEAttentionState) {
	sines, cosines := a.rotary(state.position)
	selection := a.selectTokens(x, state, sines, cosines)
	for h := range a.kvHeads {
		k := key[h*a.headWidth : (h+1)*a.headWidth]
		rmsNormInto(k, k, a.kNorm, a.eps)
		recurrentMoERotate(k, sines, cosines)
	}
	state.keys = append(state.keys, key...)
	state.values = append(state.values, value...)
	state.position++
	count := state.position
	if selection != nil {
		count = len(selection)
	}
	scores := make([]float32, count)
	scale := float32(1 / math.Sqrt(float64(a.headWidth)))
	for h := range a.heads {
		q := queryGate[2*h*a.headWidth : (2*h+1)*a.headWidth]
		gate := queryGate[(2*h+1)*a.headWidth : (2*h+2)*a.headWidth]
		rmsNormInto(q, q, a.qNorm, a.eps)
		recurrentMoERotate(q, sines, cosines)
		kvOffset := h / (a.heads / a.kvHeads) * a.headWidth
		maxScore := float32(math.Inf(-1))
		for i := range scores {
			pos := i
			if selection != nil {
				pos = selection[i]
			}
			start := pos*a.stride + kvOffset
			scores[i] = backend.DotF32(q, state.keys[start:start+a.headWidth]) * scale
			maxScore = max(maxScore, scores[i])
		}
		var total float32
		for i, score := range scores {
			scores[i] = float32(math.Exp(float64(score - maxScore)))
			total += scores[i]
		}
		out := result[h*a.headWidth : (h+1)*a.headWidth]
		for i, score := range scores {
			pos := i
			if selection != nil {
				pos = selection[i]
			}
			start := pos*a.stride + kvOffset
			weight := score / total
			for j, v := range state.values[start : start+a.headWidth] {
				out[j] += v * weight
			}
		}
		for i := range out {
			out[i] *= recurrentMoESigmoid(gate[i])
		}
	}
}
