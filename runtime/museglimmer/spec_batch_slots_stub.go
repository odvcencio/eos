//go:build !linux || (!amd64 && !arm64)

package museglimmer

// PromptLookupDraft returns up to maxDraft continuation tokens from the latest
// 2/3/4-gram match inside history (preferring longer matches and newer ties).
func PromptLookupDraft(history []int, maxDraft int) []int {
	return lookupDraft(history, maxDraft)
}

func (e *SM120Engine) StepSpecBatchSlots(slots, positions, tokenIDs []int) ([]int, error) {
	return nil, ErrCUDAUnavailable
}

func (e *SM120Engine) SetSlotSeqLen(slot, seqLen int) {}
