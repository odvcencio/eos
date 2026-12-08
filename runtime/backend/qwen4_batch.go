package backend

const (
	// Qwen4BatchMaxTopK is the maximum compact Top-K returned directly by the
	// GPU vocabulary reduction kernel without downloading full-vocab logits.
	Qwen4BatchMaxTopK = 64
	// Qwen4BatchMaxSelectedLogits is the maximum number of explicit token IDs
	// gathered compactly per slot on the GPU (e.g. Yes/No verification rows).
	Qwen4BatchMaxSelectedLogits = 64
)

// Qwen4BatchStepItem describes one active resident sequence participating in a
// lockstep batched decode step.
type Qwen4BatchStepItem struct {
	Session        DeltaNetDecodeSession
	Input          []float32   // token embedding, len == hidden
	Rotary         []float32   // rotary sin/cos for this sequence's current position
	Embeddings     [][]float32 // one per PLE layer
	NeedLogits     bool        // when true, full []float32 logits are returned
	SkipReadout    bool        // when true for every slot, skip final ResidualMix + vocab head + readout
	TopK           int         // when in [1..64] and !NeedLogits, return GPU Top-K + exact (LogitMax, LogZ, Entropy)
	SelectedLogits []int32     // optional subset of vocab IDs returned compactly in SelectedValues
}

// Qwen4BatchStepResult holds one sequence's output from StepResidentBatch.
type Qwen4BatchStepResult struct {
	GreedyToken    int32
	Logits         []float32 // populated only when NeedLogits is true
	TopKIDs        []int32   // descending-logit top-K token IDs when TopK > 0
	TopKLogits     []float32 // corresponding raw logits when TopK > 0
	LogitMax       float32   // exact max logit across entire vocabulary (populated when TopK > 0)
	LogZ           float32   // exact log(sum_v exp(z_v)) across entire vocabulary (log_prob(t) = z_t - LogZ)
	Entropy        float32   // exact Shannon entropy across entire vocabulary
	SelectedValues []float32 // raw logits corresponding to item.SelectedLogits
}

// Qwen4BatchExecutor steps multiple independent resident Qwen4 sessions through
// all decoder layers and vocabulary readout in a single CUDA-graphed forward pass.
type Qwen4BatchExecutor interface {
	MaxResidentBatch() int
	StepResidentBatch(items []Qwen4BatchStepItem) ([]Qwen4BatchStepResult, error)
}

// Qwen4CompactReadoutExecutor is optionally implemented by batch executors that
// support SkipReadout, on-GPU Top-K + exact online-softmax (LogitMax, LogZ,
// Entropy), and compact SelectedLogits gathers without full-vocab downloads.
type Qwen4CompactReadoutExecutor interface {
	SupportsCompactReadout() bool
}

// Qwen4CloneableSession lets a resident decode session fork its entire
// on-device state (DeltaNet conv+recurrent, IndexedAttention KV cache, and PLE
// history) via GPU-to-GPU copy with zero host round-trips and zero duplicate
// prompt prefill.
type Qwen4CloneableSession interface {
	Clone() (DeltaNetDecodeSession, error)
	CopyFrom(src DeltaNetDecodeSession) error
}
