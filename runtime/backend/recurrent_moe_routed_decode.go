package backend

// RecurrentMoEDecodePLEWeights contains the device operators for per-layer
// embeddings. Embedding rows are still gathered from the checkpoint by Go.
type RecurrentMoEDecodePLEWeights struct {
	Key, Value                         Q4Projection
	KeyNorm, QueryNorm, ConvNorm, Conv []float32
	NGram, Kernel                      int
	Epsilon                            float32
}

type RecurrentMoEDecodePLEBoundary struct {
	Layer   int
	History []float32
}

type RecurrentMoERoutedDecodeExecutor interface {
	LoadDecodePLE(layer int, weights RecurrentMoEDecodePLEWeights) error
}

// RecurrentMoERoutedDecodeSession extends the recurrent decode session with a full
// device layer stack. PLE inputs use the layer order given at setup.
type RecurrentMoERoutedDecodeSession interface {
	StartRoutedDecode(ple []RecurrentMoEDecodePLEBoundary, normalizeTopK bool) (bool, error)
	ForwardRoutedDecodeToken(streams, rotary []float32, embeddings [][]float32) error
}

type RecurrentMoEGreedyReadoutExecutor interface {
	LoadGreedyReadout(weights ResidualMixWeights) error
}

// RecurrentMoEGreedyReadoutSession selects the next token before returning from the
// routed device stack. The uploaded residuals are not replaced on the host.
type RecurrentMoEGreedyReadoutSession interface {
	ForwardRoutedDecodeGreedy(streams, rotary []float32, embeddings [][]float32) (int32, error)
}

// RecurrentMoEResidentPrefillSession builds the prompt directly in the device state
// that decode will consume. Inputs and PLE embeddings are token-major.
type RecurrentMoEResidentPrefillSession interface {
	StartResidentPrefill() (bool, error)
	ForwardResidentPrefill(lastStreams, input, rotary []float32, embeddings [][]float32) error
}

// RecurrentMoEResidentContinuationSession advances an existing resident sequence by a
// block of known output tokens, optionally returning the last residual streams.
type RecurrentMoEResidentContinuationSession interface {
	ForwardResidentContinuation(lastStreams, input, rotary []float32, embeddings [][]float32) error
}

const RecurrentMoEMaxDraftTokens = 7

// RecurrentMoEDraftSession checks speculative candidates using the resident model.
// The input contains the last emitted token followed by the draft. The result
// contains the accepted draft prefix and the target's next token. The device
// state consumes one input position for each returned token.
type RecurrentMoEDraftSession interface {
	VerifyResidentDraft(input, rotary []float32, embeddings [][]float32, draft []int32) (tokens []int32, err error)
}

// RecurrentMoEDraftTree represents a canonical speculative draft tree rooted at anchor node 0.
// Canonical 1-fork layout places stem+BranchA at [0..bStart-1] (Parents[i]=i-1)
// and optional BranchB at [bStart..N-1] with Parents[bStart]=forkPos < bStart-1.
type RecurrentMoEDraftTree struct {
	Tokens  []int32
	Parents []int32
	Depths  []int32
}

// RecurrentMoEDraftTreeSession verifies a canonical 1-fork speculative draft tree in a single
// forward pass without mutating committed recurrent state until the winning path is chosen.
type RecurrentMoEDraftTreeSession interface {
	VerifyResidentDraftTree(input, rotary []float32, embeddings [][]float32, tree RecurrentMoEDraftTree) (tokens []int32, err error)
}

// RecurrentMoEDraftBatchItem describes one session's draft verification request
// inside a multi-sequence batched target verification pass.
type RecurrentMoEDraftBatchItem struct {
	Session    DeltaNetDecodeSession
	Input      []float32
	Rotary     []float32
	Embeddings [][]float32
	Draft      []int32
}

// RecurrentMoEDraftBatchExecutor verifies multiple independent sessions' draft
// sequences concurrently in a single resident forward pass.
type RecurrentMoEDraftBatchExecutor interface {
	MaxDraftBatchTokens() int
	VerifyResidentDraftBatch(items []RecurrentMoEDraftBatchItem) ([][]int32, error)
}
