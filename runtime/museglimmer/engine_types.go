package museglimmer

// SM120Options configures CUDA SM 12.0 engine VRAM, KV precision, prefill, and batching.
type SM120Options struct {
	VRAMCapGiB    float64
	SlotPrefill   bool   // CUDA serving only. Use the batched prefill kernels within each slot.
	PinSpillMiB   uint64 // CUDA only. Zero leaves host-staged weights pageable.
	FullKVBits    int    // 4 (default, 32K+ context in ~117 MiB) or 16 (FP16)
	MaxFullSlots  int    // 0 = auto (32768 for Q4 KV, 2048 for FP16 KV)
	PrefillBatch  int    // 0 = auto (64, up to 128)
	MaxBatchSlots int    // 0 = auto (4, up to 8 concurrent serve slots)
	TQ3Fit        bool   // CUDA only. Compress minimum middle-layer MLPs to TQ3 Hadamard to fit 52L zero-spill.
}

// TokenConstraint enforces grammar-constrained greedy token selection on full
// vocabulary logits (e.g. JSON schema / JSON object response_format).
type TokenConstraint interface {
	Pick(logits []float32) (tokenID int, complete bool, err error)
	Complete() bool
}

// TokenDrafter produces speculative draft tokens given the anchor token embedding,
// captured target layer hidden-state taps (indexed by layer position in TargetLayerIDs),
// and the full committed token history.
type TokenDrafter interface {
	TargetLayerIDs() []int
	Propose(anchorEmbed []float32, taps [][]float32, history []int, maxDraft int) []int
}

// BatchEngine is optionally implemented by GPU engines that support multi-user
// continuous batching across disjoint KV slot partitions.
type BatchEngine interface {
	MaxBatchSlots() int
	SlotContextCap() int
	ResetSlot(slot int)
	PrefillSlot(slot int, promptIDs []int, overrides map[int][]float32) (firstToken int, err error)
	StepBatchSlots(slots []int, tokenIDs []int) (nextTokens []int, err error)
}

// MixedBatchEngine is optionally implemented by GPU engines that can evaluate
// 1..MaxMixedBatchTokens() arbitrary (slot, pos, tokenID) rows in one GPU pass
// (interleaving chunked prefill and decode) and compute greedy argmax only for
// the row indices in logitRows (len(logitRows) <= 16). It does not mutate
// slotSeqLens; callers commit each slot's length via SetSlotSeqLen.
type MixedBatchEngine interface {
	MaxMixedBatchTokens() int
	StepMixedBatchSlots(slots, positions, tokenIDs, logitRows []int) ([]int, error)
}

// SlotPrefixCopier is optionally implemented by GPU engines that can GPU-copy
// KV state for [0..prefixLen) from srcSlot to dstSlot and set slotSeqLens[dstSlot] = prefixLen.
type SlotPrefixCopier interface {
	CopySlotPrefix(dstSlot, srcSlot, prefixLen int) error
}

// MultiSlotDrafterEngine is optionally implemented by GPU engines whose attached
// GPU drafter can generate speculative drafts for multiple active serving slots
// in a single batched pass and commit accepted tap rows after verification.
type MultiSlotDrafterEngine interface {
	MultiSlotDFlashReady() bool
	DraftMultiSlot(slots, anchorToks []int, maxDraft int) ([][]int, error)
	CommitMultiSlotDraft(slot, newSeqLen int)
}

// DraftTruncater lets a stateful TokenDrafter discard an uncommitted suffix.
// After a partial match, accepted is the number of tokens to keep from the
// most recent proposal. It excludes the target's anchor and correction.
type DraftTruncater interface {
	TruncateDraft(accepted int)
}

func truncateDraft(d TokenDrafter, proposed, accepted int) {
	if accepted < proposed {
		if state, ok := d.(DraftTruncater); ok {
			state.TruncateDraft(accepted)
		}
	}
}
