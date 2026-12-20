package museglimmer

// ComputeLongPrefixReuse computes how many leading prompt tokens can be safely
// reused from an existing target KV cache (and optional DFlash-2 context ring).
//
// When prevKVLen exceeds slidingWindow, the target sliding-window ring has
// wrapped. Reusing `cand` tokens requires that all sliding keys in
// [cand-(slidingWindow-1) .. cand-1] remain unoverwritten in a ring of size
// ringCap, i.e. prevKVLen - cand <= (ringCap - slidingWindow) + 1.
//
// DFlash-2's context ring carries no extra slack, so when DFlash-2 is active
// and its context has wrapped (dflashCtxLen > dflashWindow), reuse is allowed
// only at the exact end of the DFlash-2 context (cand == dflashCtxLen).
func ComputeLongPrefixReuse(prevKVLen, ringCap, slidingWindow, maxFullSlots, lcp, dflashCtxLen, dflashWindow int, useDFlash bool) (int, bool) {
	cand := min(lcp, prevKVLen)
	if useDFlash {
		cand = min(cand, dflashCtxLen)
	}
	if cand <= 0 {
		return 0, false
	}
	if maxFullSlots > 0 && prevKVLen > maxFullSlots {
		return 0, false
	}
	if slidingWindow > 0 && prevKVLen > slidingWindow {
		if ringCap < slidingWindow {
			return 0, false
		}
		slack := ringCap - slidingWindow
		if prevKVLen-cand > slack+1 {
			return 0, false
		}
	}
	if useDFlash && dflashWindow > 0 && dflashCtxLen > dflashWindow && cand != dflashCtxLen {
		return 0, false
	}
	return cand, true
}
