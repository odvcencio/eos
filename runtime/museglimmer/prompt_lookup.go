package museglimmer

// RollingLookupIndex provides O(1) 3-gram/4-gram prompt-lookup drafting for long
// (32K+) histories and optionally pre-seeded project corpora (e.g. open source files).
type RollingLookupIndex struct {
	gram4 map[uint64]int
	gram3 map[uint64]int
	toks  []int
}

// NewRollingLookupIndex builds an index over seedTokens (e.g. open files or prompt prefix).
func NewRollingLookupIndex(seedTokens []int) *RollingLookupIndex {
	idx := &RollingLookupIndex{
		gram4: make(map[uint64]int, len(seedTokens)),
		gram3: make(map[uint64]int, len(seedTokens)),
		toks:  make([]int, 0, len(seedTokens)+256),
	}
	idx.Extend(seedTokens)
	return idx
}

func packGram3(a, b, c int) uint64 {
	return (uint64(a&0x1fffff) << 42) | (uint64(b&0x1fffff) << 21) | uint64(c&0x1fffff)
}

func packGram4(a, b, c, d int) uint64 {
	h := uint64(a&0xffff) * 0x9e3779b97f4a7c15
	h ^= uint64(b&0xffff) * 0xbf58476d1ce4e5b9
	h = (h << 13) | (h >> 51)
	h ^= uint64(c&0xffff) * 0x94d049bb133111eb
	h = (h << 17) | (h >> 47)
	h ^= uint64(d&0xffff) * 0x2545f4914f6cdd1d
	return h
}

// Extend appends newly committed tokens and indexes their trailing 3/4-grams in O(1) each.
func (idx *RollingLookupIndex) Extend(tokens []int) {
	if idx == nil || len(tokens) == 0 {
		return
	}
	start := len(idx.toks)
	idx.toks = append(idx.toks, tokens...)
	n := len(idx.toks)
	for pos := start; pos < n; pos++ {
		if pos >= 2 {
			idx.gram3[packGram3(idx.toks[pos-2], idx.toks[pos-1], idx.toks[pos])] = pos + 1
		}
		if pos >= 3 {
			idx.gram4[packGram4(idx.toks[pos-3], idx.toks[pos-2], idx.toks[pos-1], idx.toks[pos])] = pos + 1
		}
	}
}

// Draft returns up to maxDraft predicted continuation tokens using 4-gram (preferred)
// then 3-gram O(1) lookup, avoiding linear backward scans over long contexts.
func (idx *RollingLookupIndex) Draft(history []int, maxDraft int) []int {
	if idx == nil || maxDraft <= 0 || len(history) < 3 {
		return nil
	}
	n := len(history)
	if n >= 4 {
		k4 := packGram4(history[n-4], history[n-3], history[n-2], history[n-1])
		if nextPos, ok := idx.gram4[k4]; ok && nextPos < len(idx.toks) && nextPos < n {
			end := nextPos + maxDraft
			if end > len(idx.toks) {
				end = len(idx.toks)
			}
			// Guard against overlapping with current live tail.
			if end <= n {
				out := make([]int, end-nextPos)
				copy(out, idx.toks[nextPos:end])
				return out
			}
		}
	}
	k3 := packGram3(history[n-3], history[n-2], history[n-1])
	if nextPos, ok := idx.gram3[k3]; ok && nextPos < len(idx.toks) {
		end := nextPos + maxDraft
		if end > len(idx.toks) {
			end = len(idx.toks)
		}
		if end > nextPos {
			out := make([]int, end-nextPos)
			copy(out, idx.toks[nextPos:end])
			return out
		}
	}
	return nil
}

// lookupDraft scans history using 4-gram, 3-gram, then 2-gram suffix matching to
// propose up to maxDraft continuation tokens with zero extra GPU memory.
// For long contexts (>= 256 tokens), uses O(1) rolling-hash indexing.
func lookupDraft(history []int, maxDraft int) []int {
	n := len(history)
	if maxDraft <= 0 || n < 3 {
		return nil
	}
	if n >= 256 {
		idx := NewRollingLookupIndex(history[:n-1])
		if d := idx.Draft(history, maxDraft); len(d) > 0 {
			return d
		}
	}
	for k := 4; k >= 2; k-- {
		if n < k+1 {
			continue
		}
		patStart := n - k
		for pos := patStart - 1; pos >= 0; pos-- {
			match := true
			for j := 0; j < k; j++ {
				if history[pos+j] != history[patStart+j] {
					match = false
					break
				}
			}
			if !match {
				continue
			}
			nextStart := pos + k
			if nextStart >= n {
				continue
			}
			avail := n - nextStart
			if avail > maxDraft {
				avail = maxDraft
			}
			out := make([]int, avail)
			copy(out, history[nextStart:nextStart+avail])
			return out
		}
	}
	return nil
}
