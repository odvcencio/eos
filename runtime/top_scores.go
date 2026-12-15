package eosruntime

import (
	"cmp"
	"slices"
)

type scoredID struct {
	id    int32
	score float64
}

// scoreHeap keeps the worst retained score at the root. Equal scores favor
// smaller IDs. Callers visit IDs in increasing order, so ties never displace
// an earlier candidate once the heap is full.
type scoreHeap []scoredID

func rankScore(a, b scoredID) int {
	if c := cmp.Compare(b.score, a.score); c != 0 {
		return c
	}
	return cmp.Compare(a.id, b.id)
}

func (h scoreHeap) down(i int) {
	for {
		child := 2*i + 1
		if child >= len(h) {
			return
		}
		if child+1 < len(h) && rankScore(h[child+1], h[child]) > 0 {
			child++
		}
		if rankScore(h[child], h[i]) <= 0 {
			return
		}
		h[child], h[i] = h[i], h[child]
		i = child
	}
}

// add accepts the next ID in order. Capacity defines the selection size.
func (h scoreHeap) add(id int, value float64) scoreHeap {
	if len(h) < cap(h) {
		h = append(h, scoredID{id: int32(id), score: value})
		if len(h) == cap(h) {
			for i := len(h)/2 - 1; i >= 0; i-- {
				h.down(i)
			}
		}
	} else if len(h) > 0 && value > h[0].score {
		h[0] = scoredID{id: int32(id), score: value}
		h.down(0)
	}
	return h
}

func topLogits(logits []float32, k int, scale float64) []scoredID {
	if k <= 0 {
		return nil
	}
	k = min(k, len(logits))
	h := make(scoreHeap, 0, k)
	for i, v := range logits {
		if len(h) == k && float64(v) <= h[0].score {
			continue
		}
		h = h.add(i, float64(v))
	}
	if scale != 1 {
		for i := range h {
			h[i].score *= scale
		}
	}
	slices.SortFunc(h, rankScore)
	return h
}
