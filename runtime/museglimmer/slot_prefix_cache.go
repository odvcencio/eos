package museglimmer

import "sync"

type slotPrefixEntry struct {
	tokens []int
	used   uint64
	kvLen  int
}

// SlotPrefixTable tracks recent prompt+KV token prefixes per KV slot for LRU+LCP affinity reuse.
type SlotPrefixTable struct {
	mu            sync.Mutex
	entries       []slotPrefixEntry
	slide         int
	slidingWindow int
	full          int
	clock         uint64
}

type slotPrefixTable = SlotPrefixTable

func NewSlotPrefixTable(maxSlots, slotCapSlide, slotCapFull int) *SlotPrefixTable {
	if maxSlots < 0 {
		maxSlots = 0
	}
	return &SlotPrefixTable{
		entries:       make([]slotPrefixEntry, maxSlots),
		slide:         slotCapSlide,
		slidingWindow: slotCapSlide,
		full:          slotCapFull,
	}
}

func newSlotPrefixTable(maxSlots, slotCapSlide, slotCapFull int) *slotPrefixTable {
	return NewSlotPrefixTable(maxSlots, slotCapSlide, slotCapFull)
}

// SetSlidingWindow sets the logical sliding window size separately from the
// physical per-slot ring capacity so extra ring slack can be used for rollback.
func (t *SlotPrefixTable) SetSlidingWindow(w int) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.slidingWindow = w
}

// SetSlidingCaps updates both physical ring capacity and logical sliding window
// once the underlying engine initializes multi-slot KV state.
func (t *SlotPrefixTable) SetSlidingCaps(ringCap, window int) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if ringCap > 0 {
		t.slide = ringCap
	}
	if window > 0 {
		t.slidingWindow = window
	}
}

func (t *SlotPrefixTable) Record(slot int, tokens []int) {
	t.RecordWithKVLen(slot, tokens, len(tokens))
}

func (t *SlotPrefixTable) RecordWithKVLen(slot int, tokens []int, kvLen int) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if slot < 0 || slot >= len(t.entries) {
		return
	}
	t.clock++
	cp := append([]int(nil), tokens...)
	cap := t.full
	if cap <= 0 {
		cap = t.slide
	}
	if cap > 0 && len(cp) > cap {
		cp = cp[:cap]
	}
	t.entries[slot] = slotPrefixEntry{tokens: cp, used: t.clock, kvLen: kvLen}
}

// RecordActivePrefix makes a slot's prompt prefix immediately available to
// donate KV to other slots as soon as its prefill reaches the shared prefix.
func (t *SlotPrefixTable) RecordActivePrefix(slot int, tokens []int, kvLen int) {
	t.RecordWithKVLen(slot, tokens, kvLen)
}

// FindBestDonorSlot scans all slots s != excludeSlot (active & idle) to find
// the best KV donor for prompt. For active slots present in liveKVLens, the
// live KV length overrides the stored entry kvLen. Returned prefixLen is capped
// at len(prompt)-1, validated via ComputeLongPrefixReuse, and must be >= minReuse
// (and > 0). Returns (-1, 0) if no suitable donor exists.
func (t *SlotPrefixTable) FindBestDonorSlot(excludeSlot int, prompt []int, liveKVLens map[int]int, minReuse int) (srcSlot, prefixLen int) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if len(prompt) <= 1 {
		return -1, 0
	}
	bestSlot := -1
	bestLen := 0
	var bestUsed uint64
	for s, e := range t.entries {
		if s == excludeSlot || len(e.tokens) == 0 {
			continue
		}
		kvLen := e.kvLen
		if liveLen, ok := liveKVLens[s]; ok {
			kvLen = liveLen
		}
		if kvLen <= 0 {
			continue
		}
		n := len(e.tokens)
		if len(prompt) < n {
			n = len(prompt)
		}
		lcp := 0
		for lcp < n && e.tokens[lcp] == prompt[lcp] {
			lcp++
		}
		if lcp >= len(prompt) {
			lcp = len(prompt) - 1
		}
		reused, ok := ComputeLongPrefixReuse(kvLen, t.slide, t.slidingWindow, t.full, lcp, 0, 0, false)
		if !ok || reused <= 0 || reused < minReuse {
			continue
		}
		if reused > bestLen || (reused == bestLen && (bestSlot < 0 || e.used > bestUsed)) {
			bestSlot = s
			bestLen = reused
			bestUsed = e.used
		}
	}
	return bestSlot, bestLen
}

// LongestCommonPrefix returns the length of the longest common leading token
// sequence shared by all slices in seqs.
func LongestCommonPrefix(seqs [][]int) int {
	if len(seqs) == 0 {
		return 0
	}
	if len(seqs) == 1 {
		return len(seqs[0])
	}
	minLen := len(seqs[0])
	for _, s := range seqs[1:] {
		if len(s) < minLen {
			minLen = len(s)
		}
	}
	for i := 0; i < minLen; i++ {
		tok := seqs[0][i]
		for _, s := range seqs[1:] {
			if s[i] != tok {
				return i
			}
		}
	}
	return minLen
}

func (t *SlotPrefixTable) Clear(slot int) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if slot >= 0 && slot < len(t.entries) {
		t.entries[slot] = slotPrefixEntry{}
	}
}

func (t *SlotPrefixTable) ClearAll() {
	t.mu.Lock()
	defer t.mu.Unlock()
	for i := range t.entries {
		t.entries[i] = slotPrefixEntry{}
	}
}

func (t *SlotPrefixTable) LongestPrefix(slot int, prompt []int) int {
	t.mu.Lock()
	defer t.mu.Unlock()
	if slot < 0 || slot >= len(t.entries) {
		return 0
	}
	e := t.entries[slot]
	n := len(e.tokens)
	if len(prompt) < n {
		n = len(prompt)
	}
	i := 0
	for i < n && e.tokens[i] == prompt[i] {
		i++
	}
	t.clock++
	if len(e.tokens) > 0 {
		t.entries[slot].used = t.clock
	}
	return i
}

func (t *SlotPrefixTable) AcquireBestSlot(freeSlots []int, prompt []int) (int, int) {
	t.mu.Lock()
	defer t.mu.Unlock()
	best := -1
	reuse := 0
	oldest := uint64(^uint64(0))
	for _, s := range freeSlots {
		if s < 0 || s >= len(t.entries) {
			continue
		}
		e := t.entries[s]
		n := len(e.tokens)
		if len(prompt) < n {
			n = len(prompt)
		}
		i := 0
		for i < n && prompt[i] == e.tokens[i] {
			i++
		}
		if i >= len(prompt) {
			i = len(prompt) - 1
		}
		if reused, ok := ComputeLongPrefixReuse(e.kvLen, t.slide, t.slidingWindow, t.full, i, 0, 0, false); ok {
			i = reused
		} else {
			i = 0
		}
		if i > reuse || (i == reuse && (best < 0 || e.used < oldest)) {
			best = s
			reuse = i
			oldest = e.used
		}
	}
	if best >= 0 {
		t.clock++
		t.entries[best].used = t.clock
	}
	return best, reuse
}
