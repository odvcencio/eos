package museglimmer

import "slices"

// RollingLookupIndex provides O(1) 3-gram/4-gram prompt-lookup drafting for long
// (32K+) histories and optionally pre-seeded project corpora (e.g. open source files).
type RollingLookupIndex struct {
	gram4 map[[4]int]int
	gram3 map[[3]int]int
	toks  []int
}

// NewRollingLookupIndex builds an index over seedTokens (e.g. open files or prompt prefix).
func NewRollingLookupIndex(seedTokens []int) *RollingLookupIndex {
	idx := &RollingLookupIndex{
		gram4: make(map[[4]int]int, len(seedTokens)),
		gram3: make(map[[3]int]int, len(seedTokens)),
		toks:  make([]int, 0, len(seedTokens)+256),
	}
	idx.Extend(seedTokens)
	return idx
}

// Extend appends newly committed tokens and indexes their trailing 3/4-grams in O(1) each.
func (idx *RollingLookupIndex) Extend(tokens []int) {
	if idx == nil || len(tokens) == 0 {
		return
	}
	start := len(idx.toks)
	idx.toks = append(idx.toks, tokens...)
	// A suffix with no continuation must not hide an earlier usable match.
	for next := start; next < len(idx.toks); next++ {
		if next >= 3 {
			idx.gram3[[3]int(idx.toks[next-3:next])] = next
		}
		if next >= 4 {
			idx.gram4[[4]int(idx.toks[next-4:next])] = next
		}
	}
}

// Draft prefers a four-token match. Positions refer to the seed corpus,
// which may be longer than the live history.
func (idx *RollingLookupIndex) Draft(history []int, maxDraft int) []int {
	n := len(history)
	if idx == nil || maxDraft <= 0 || n < 3 {
		return nil
	}
	var next int
	if n >= 4 {
		next = idx.gram4[[4]int(history[n-4:])]
	}
	if next == 0 {
		next = idx.gram3[[3]int(history[n-3:])]
	}
	return continuation(idx.toks, next, maxDraft)
}

func continuation(tokens []int, next, limit int) []int {
	if next == 0 {
		return nil
	}
	return slices.Clone(tokens[next : next+min(limit, len(tokens)-next)])
}

// lookupDraft needs no persistent state. Scan from newest to oldest once,
// keeping the longest match and preferring the latest continuation on ties.
func lookupDraft(history []int, maxDraft int) []int {
	n := len(history)
	if maxDraft <= 0 || n < 3 {
		return nil
	}
	next, longest := 0, 0
	for end := n - 1; end >= 2; end-- {
		if history[end-1] != history[n-1] || history[end-2] != history[n-2] {
			continue
		}
		length := 2
		if end >= 3 && history[end-3] == history[n-3] {
			if end >= 4 && history[end-4] == history[n-4] {
				next = end
				break
			}
			length = 3
		}
		if length > longest {
			next, longest = end, length
		}
	}
	return continuation(history, next, maxDraft)
}
