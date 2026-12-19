package museglimmer

// lookupDraft searches backwards through history for the most recent occurrence
// of the trailing 3-token (or fallback 2-token) n-gram and returns up to
// maxDraft continuation tokens. Zero VRAM cost; safe for exact target verification.
func lookupDraft(history []int, maxDraft int) []int {
	if maxDraft <= 0 || len(history) < 3 {
		return nil
	}
	n := len(history)
	for gram := 3; gram >= 2; gram-- {
		if n <= gram {
			continue
		}
		tail := history[n-gram:]
		// Search most recent match whose continuation does not merely repeat the tail itself.
		limit := n - gram - 1
		for i := limit; i >= 0; i-- {
			match := true
			for j := 0; j < gram; j++ {
				if history[i+j] != tail[j] {
					match = false
					break
				}
			}
			if !match {
				continue
			}
			start := i + gram
			avail := (n - 1) - start
			if avail <= 0 {
				continue
			}
			if avail > maxDraft {
				avail = maxDraft
			}
			out := make([]int, avail)
			copy(out, history[start:start+avail])
			return out
		}
	}
	return nil
}
