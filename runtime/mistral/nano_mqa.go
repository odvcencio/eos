package mistral

import (
	"fmt"
	"math"
	"slices"
)

// nanoMQA shares one key, value and index key across the heads at each position.
type nanoMQA struct {
	heads, headDim, indexHeads, indexDim int
	topK, capacity, length               int
	keys, values, indexKeys              []float32

	// Set before the first step to delegate KV storage and attention. The
	// caller truncates that cache separately. Positions are borrowed for the
	// call and nil means the entire prefix, including the current token.
	attend func(q, k, v []float32, positions []int) ([]float32, error)

	// Reuse selection and softmax scratch across heads and tokens.
	candidates       []nanoCandidate
	positions        []int
	logits, weighted []float64
}

func newNanoMQA(c Config, capacity int) (*nanoMQA, error) {
	if c.Heads == 0 || c.HeadDim == 0 || c.KVHeads > 1 || c.DSA == nil ||
		c.DSA.Heads == 0 || c.DSA.HeadDim == 0 || c.DSA.TopK == 0 ||
		capacity <= 0 || (c.MaxContext != 0 && uint64(capacity) > c.MaxContext) {
		return nil, fmt.Errorf("mistral: invalid nano MQA shape or capacity")
	}
	for _, shape := range [][]uint64{
		{c.Heads, c.HeadDim}, {c.DSA.Heads, c.DSA.HeadDim},
		{uint64(capacity), c.HeadDim}, {uint64(capacity), c.DSA.HeadDim},
		{c.DSA.TopK, 2},
	} {
		if n, err := product(shape...); err != nil || n > math.MaxInt/8 {
			return nil, fmt.Errorf("mistral: nano MQA dimensions overflow")
		}
	}
	return &nanoMQA{
		heads: int(c.Heads), headDim: int(c.HeadDim),
		indexHeads: int(c.DSA.Heads), indexDim: int(c.DSA.HeadDim),
		topK: int(c.DSA.TopK), capacity: capacity,
	}, nil
}

func (a *nanoMQA) step(q, k, v, iq, ik, iw []float32) ([]float32, error) {
	if a == nil || a.length >= a.capacity || len(q) != a.heads*a.headDim ||
		len(k) != a.headDim || len(v) != a.headDim || len(ik) != a.indexDim && !(a.capacity <= a.topK && len(ik) == 0) {
		return nil, fmt.Errorf("mistral: invalid nano MQA inputs or cache full")
	}
	if a.length >= a.topK && (len(iq) != a.indexHeads*a.indexDim || len(iw) != a.indexHeads) {
		return nil, fmt.Errorf("mistral: invalid sparse indexer inputs")
	}
	if !finiteVector(q) || !finiteVector(k) || !finiteVector(v) || !finiteVector(ik) || !finiteVector(iq) || !finiteVector(iw) {
		return nil, fmt.Errorf("mistral: non-finite nano MQA input")
	}

	// Stage one position in the unused tail. A failed call leaves the
	// visible prefix unchanged, so the caller can retry at the same position.
	indexKeys := append(a.indexKeys, ik...)
	var positions []int
	if a.length >= a.topK {
		positions = a.selectPositions(iq, indexKeys, iw)
	}
	var out, keys, values []float32
	if a.attend != nil {
		var err error
		out, err = a.attend(q, k, v, positions)
		if err != nil {
			return nil, err
		}
	} else {
		keys, values = append(a.keys, k...), append(a.values, v...)
		out = a.attendCPU(q, keys, values, positions)
	}
	if len(out) != len(q) || !finiteVector(out) {
		return nil, fmt.Errorf("mistral: invalid nano MQA output")
	}
	a.keys, a.values, a.indexKeys = keys, values, indexKeys
	a.length++
	return out, nil
}

type nanoCandidate struct {
	pos   int
	score float64
}

// Keep the worst retained candidate at the root. Earlier tokens win ties.
func (c nanoCandidate) worse(other nanoCandidate) bool {
	return c.score < other.score || c.score == other.score && c.pos > other.pos
}

func nanoDot(x, y []float32) float64 {
	var sum float64
	for i, v := range x {
		sum += float64(v) * float64(y[i])
	}
	return sum
}

// Each index head scores the same key. Interleave four independent dot
// products so the key is loaded and converted once, without changing the
// accumulation order within a head or between heads.
func nanoIndexScore(iq, key, weights []float32) float64 {
	d := len(key)
	var score float64
	for len(weights) >= 4 {
		q0, q1, q2, q3 := iq[:d], iq[d:2*d], iq[2*d:3*d], iq[3*d:4*d]
		var s0, s1, s2, s3 float64
		for i, v := range key {
			k := float64(v)
			s0 += float64(q0[i]) * k
			s1 += float64(q1[i]) * k
			s2 += float64(q2[i]) * k
			s3 += float64(q3[i]) * k
		}
		for i, dot := range [4]float64{s0, s1, s2, s3} {
			if dot > 0 {
				score += float64(weights[i]) * dot
			}
		}
		iq, weights = iq[4*d:], weights[4:]
	}
	for h, weight := range weights {
		if dot := nanoDot(iq[h*d:(h+1)*d], key); dot > 0 {
			score += float64(weight) * dot
		}
	}
	return score
}

func (a *nanoMQA) selectPositions(iq, indexKeys, iw []float32) []int {
	if a.candidates == nil {
		a.candidates = make([]nanoCandidate, a.topK)
		a.positions = make([]int, a.topK)
	}
	for pos := 0; pos <= a.length; pos++ {
		key := indexKeys[pos*a.indexDim : (pos+1)*a.indexDim]
		score := nanoIndexScore(iq, key, iw)
		// The common positive scale 1/sqrt(indexDim*indexHeads) cannot
		// affect ranking. Heapify the first K once, then replace in place.
		c := nanoCandidate{pos, score}
		if pos < a.topK {
			a.candidates[pos] = c
			if pos+1 == a.topK {
				for i := a.topK/2 - 1; i >= 0; i-- {
					a.siftDown(i)
				}
			}
		} else if a.candidates[0].worse(c) {
			a.candidates[0] = c
			a.siftDown(0)
		}
	}
	for i, c := range a.candidates {
		a.positions[i] = c.pos
	}
	// Match the chronological reduction order of masked attention.
	slices.Sort(a.positions)
	return a.positions
}

// siftDown maintains the worst retained candidate at the root without
// interface dispatch or the temporary values used by container/heap.
func (a *nanoMQA) siftDown(root int) {
	n := a.topK
	for {
		child := root*2 + 1
		if child >= n {
			return
		}
		if child+1 < n && a.candidates[child+1].worse(a.candidates[child]) {
			child++
		}
		if !a.candidates[child].worse(a.candidates[root]) {
			return
		}
		a.candidates[root], a.candidates[child] = a.candidates[child], a.candidates[root]
		root = child
	}
}

func (a *nanoMQA) attendCPU(q, keys, values []float32, positions []int) []float32 {
	n := a.length + 1
	if positions != nil {
		n = len(positions)
	}
	if a.weighted == nil {
		a.weighted = make([]float64, a.headDim)
	}
	if len(a.logits) < n {
		a.logits = append(a.logits, 0)
	}
	logits := a.logits[:n]
	out := make([]float32, len(q))
	scale := 1 / math.Sqrt(float64(a.headDim))
	for h := 0; h < a.heads; h++ {
		query := q[h*a.headDim : (h+1)*a.headDim]
		peak := math.Inf(-1)
		for i := range logits {
			pos := i
			if positions != nil {
				pos = positions[i]
			}
			key := keys[pos*a.headDim : (pos+1)*a.headDim]
			logits[i] = nanoDot(query, key) * scale
			peak = max(peak, logits[i])
		}
		clear(a.weighted)
		var total float64
		for i, logit := range logits {
			pos := i
			if positions != nil {
				pos = positions[i]
			}
			w := math.Exp(logit - peak)
			total += w
			for d, v := range values[pos*a.headDim : (pos+1)*a.headDim] {
				a.weighted[d] += w * float64(v)
			}
		}
		for d, sum := range a.weighted {
			out[h*a.headDim+d] = float32(sum / total)
		}
	}
	return out
}

func (a *nanoMQA) truncate(n int) error {
	if a == nil || n < 0 || n > a.length {
		return fmt.Errorf("mistral: invalid nano MQA cache truncation")
	}
	a.length = n
	if len(a.indexKeys) > 0 {
		a.indexKeys = a.indexKeys[:n*a.indexDim]
	}
	if a.attend == nil {
		a.keys = a.keys[:n*a.headDim]
		a.values = a.values[:n*a.headDim]
	}
	return nil
}
