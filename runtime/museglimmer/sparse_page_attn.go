package museglimmer

import (
	"fmt"
	"math"
	"sort"
)

// SparsePageIndex tracks conservative elementwise key bounds for KV pages.
type SparsePageIndex struct {
	pageSize int
	headDim  int
	count   int
	mins    [][]float32
	maxs    [][]float32
}

func newSparsePageIndex(pageSize, headDim int) (*SparsePageIndex, error) {
	if pageSize <= 0 || headDim <= 0 {
		return nil, fmt.Errorf("page size and head dimension must be positive")
	}
	return &SparsePageIndex{pageSize: pageSize, headDim: headDim}, nil
}

// AppendKey adds a key at its absolute position, growing page bounds as needed.
func (s *SparsePageIndex) AppendKey(pos int, k []float32) error {
	if s == nil || pos < 0 || len(k) != s.headDim {
		return fmt.Errorf("invalid sparse page key position or dimension")
	}
	page := pos / s.pageSize
	for len(s.mins) <= page {
		lo, hi := make([]float32, s.headDim), make([]float32, s.headDim)
		for d := range lo { lo[d] = float32(math.Inf(1)); hi[d] = float32(math.Inf(-1)) }
		s.mins = append(s.mins, lo); s.maxs = append(s.maxs, hi)
	}
	for d, v := range k {
		if v < s.mins[page][d] { s.mins[page][d] = v }
		if v > s.maxs[page][d] { s.maxs[page][d] = v }
	}
	if pos+1 > s.count { s.count = pos+1 }
	return nil
}

func (s *SparsePageIndex) NumPages() int {
	if s == nil { return 0 }
	return len(s.mins)
}

// SelectPages returns pages with the largest admissible dot-product bounds.
func (s *SparsePageIndex) SelectPages(q []float32, topK, alwaysLocalPages int) []int {
	if s == nil || len(q) != s.headDim || len(s.mins) == 0 { return nil }
	n := len(s.mins)
	keep := make(map[int]struct{})
	keep[0] = struct{}{}
	if alwaysLocalPages < 0 { alwaysLocalPages = 0 }
	for p := max(0, n-alwaysLocalPages); p < n; p++ { keep[p] = struct{}{} }
	type scored struct { page int; score float64 }
	scores := make([]scored, n)
	for p := 0; p < n; p++ {
		var score float64
		for d, v := range q {
			a, b := float64(v)*float64(s.mins[p][d]), float64(v)*float64(s.maxs[p][d])
			if a > b { a, b = b, a }; score += b
		}
		scores[p] = scored{p, score}
	}
	sort.Slice(scores, func(i,j int) bool { if scores[i].score == scores[j].score { return scores[i].page < scores[j].page }; return scores[i].score > scores[j].score })
	if topK < 0 { topK = 0 }
	added := 0
	for _, x := range scores {
		if added >= topK { break }
		if _, exists := keep[x.page]; exists { continue }
		keep[x.page] = struct{}{}
		added++
	}
	out := make([]int, 0, len(keep)); for p := range keep { out = append(out,p) }; sort.Ints(out); return out
}

func (s *SparsePageIndex) SelectedKVFraction(topK, alwaysLocalPages int) float64 {
	if s == nil || s.NumPages() == 0 { return 0 }
	selected := len(s.SelectPages(make([]float32, s.headDim), topK, alwaysLocalPages))
	return float64(selected) / float64(s.NumPages())
}
