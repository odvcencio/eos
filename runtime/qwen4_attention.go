package eosruntime

import (
	"fmt"
	"math"
	"slices"

	"m31labs.dev/eos/runtime/backend"
)

type qwen4Attention struct {
	q, k, v, out, index                   *LinearWeight
	qNorm, kNorm, indexQNorm, indexKNorm  []float32
	stride, heads, kvHeads, headWidth     int
	indexHeads, indexWidth, block, budget int
	eps                                   float32
	invFrequency                          []float64
}

type qwen4AttentionState struct {
	keys, values, indexKeys, indexSum []float32
	position                          int
}

func newQwen4Attention(cfg Qwen4TextConfig, read Qwen4TensorReader, prefix string, format WeightQuantFormat) (*qwen4Attention, error) {
	if cfg.AttentionBias || cfg.AttentionHeads <= 0 || cfg.KVHeads <= 0 || cfg.AttentionHeads%cfg.KVHeads != 0 || cfg.HeadWidth <= 0 ||
		cfg.IndexerHeads <= 0 || cfg.IndexerKVHeads != 1 || cfg.IndexerBlock <= 0 || cfg.IndexerBudget < cfg.IndexerBlock || cfg.IndexerBudget%cfg.IndexerBlock != 0 {
		return nil, fmt.Errorf("unsupported Qwen4 indexed attention geometry")
	}
	rotaryWidth := int(float64(cfg.HeadWidth) * cfg.Rope.Fraction)
	if cfg.Rope.Type != "default" || cfg.Rope.Theta <= 0 || rotaryWidth <= 0 || rotaryWidth%2 != 0 || rotaryWidth > min(cfg.HeadWidth, cfg.IndexerWidth) {
		return nil, fmt.Errorf("unsupported Qwen4 text rotary configuration")
	}
	a := &qwen4Attention{stride: cfg.KVHeads * cfg.HeadWidth, heads: cfg.AttentionHeads, kvHeads: cfg.KVHeads, headWidth: cfg.HeadWidth,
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
		*p.dst, err = qwen4MatrixFormat(read, prefix+p.name+".weight", nil, p.rows, p.cols, p.format)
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
		*p.dst, err = qwen4Tensor(read, prefix+p.name+".weight", nil, int64(p.width))
		if err != nil {
			return nil, err
		}
		for i := range *p.dst {
			(*p.dst)[i]++
		}
	}
	return a, nil
}

func (a *qwen4Attention) rotary(position int) (sines, cosines []float32) {
	sines, cosines = make([]float32, len(a.invFrequency)), make([]float32, len(a.invFrequency))
	for i, f := range a.invFrequency {
		s, c := math.Sincos(float64(position) * f)
		sines[i], cosines[i] = float32(s), float32(c)
	}
	return sines, cosines
}

func qwen4Rotate(x, sines, cosines []float32) {
	for i, sin := range sines {
		j := i + len(sines)
		left, right := x[i], x[j]
		x[i] = left*cosines[i] - right*sin
		x[j] = right*cosines[i] + left*sin
	}
}

func (a *qwen4Attention) selectTokens(x []float32, state *qwen4AttentionState, sines, cosines []float32) []int {
	qk := make([]float32, a.index.Rows)
	a.index.MatVec(qk, x, nil)
	return a.selectProjectedTokens(qk, state, sines, cosines)
}

func (a *qwen4Attention) selectProjectedTokens(qk []float32, state *qwen4AttentionState, sines, cosines []float32) []int {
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
		qwen4Rotate(state.indexSum, startSin, startCos)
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
		qwen4Rotate(q, sines, cosines)
	}
	return qwen4SelectBlocks(queries, state.indexKeys, a.indexHeads, a.indexWidth, a.block, top, tokens)
}

func qwen4SelectBlocks(queries, keys []float32, heads, width, block, top, tokens int) []int {
	type score struct {
		id    int
		value float32
	}
	ranks := make([]score, tokens/block)
	for i := range ranks {
		key := keys[i*width : (i+1)*width]
		var total float32
		for h := range heads {
			total += max(0, backend.DotF32(queries[h*width:(h+1)*width], key))
		}
		ranks[i] = score{id: i, value: total}
	}
	slices.SortFunc(ranks, func(a, b score) int {
		if a.value > b.value {
			return -1
		}
		if a.value < b.value {
			return 1
		}
		return a.id - b.id
	})
	positions := make([]int, 0, top*block+tokens%block)
	for _, entry := range ranks[:top] {
		for j := range block {
			positions = append(positions, entry.id*block+j)
		}
	}
	for i := len(ranks) * block; i < tokens; i++ {
		positions = append(positions, i)
	}
	slices.Sort(positions)
	return positions
}

func (a *qwen4Attention) step(dst, x []float32, state *qwen4AttentionState) {
	queryGate, key, value := make([]float32, a.q.Rows), make([]float32, a.stride), make([]float32, a.stride)
	a.q.MatVec(queryGate, x, nil)
	a.k.MatVec(key, x, nil)
	a.v.MatVec(value, x, nil)
	result := make([]float32, a.heads*a.headWidth)
	a.attend(result, x, queryGate, key, value, state)
	a.out.MatVec(dst, result, nil)
}

func (a *qwen4Attention) attend(result, x, queryGate, key, value []float32, state *qwen4AttentionState) {
	sines, cosines := a.rotary(state.position)
	selection := a.selectTokens(x, state, sines, cosines)
	for h := range a.kvHeads {
		k := key[h*a.headWidth : (h+1)*a.headWidth]
		rmsNormInto(k, k, a.kNorm, a.eps)
		qwen4Rotate(k, sines, cosines)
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
		qwen4Rotate(q, sines, cosines)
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
			out[i] *= qwen4Sigmoid(gate[i])
		}
	}
}
