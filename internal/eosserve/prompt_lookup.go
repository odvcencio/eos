package eosserve

// PromptLookupDraft predicts up to maxDraft continuation tokens from the latest
// 4-gram, 3-gram, or 2-gram match in history (preferring longer matches and newer ties).
// It runs in zero GPU time and is safe for any lossless speculative verification engine.
func PromptLookupDraft(history []int, maxDraft int) []int {
	return PromptLookupDraftMin(history, maxDraft, 2)
}

// PromptLookupDraftMin is like PromptLookupDraft but requires at least minN matching tokens.
func PromptLookupDraftMin(history []int, maxDraft, minN int) []int {
	if maxDraft <= 0 || len(history) < 3 {
		return nil
	}
	if minN < 2 {
		minN = 2
	}
	for n := 4; n >= minN; n-- {
		if len(history) < n+1 {
			continue
		}
		needle := history[len(history)-n:]
		limit := len(history) - n - 1
		for i := limit; i >= 0; i-- {
			match := true
			for j := 0; j < n; j++ {
				if history[i+j] != needle[j] {
					match = false
					break
				}
			}
			if !match {
				continue
			}
			start := i + n
			end := start + maxDraft
			if end > len(history) {
				end = len(history)
			}
			// Never include the tail itself (start < len(history) guaranteed by limit).
			if end <= start {
				continue
			}
			out := make([]int, end-start)
			copy(out, history[start:end])
			return out
		}
	}
	return nil
}
