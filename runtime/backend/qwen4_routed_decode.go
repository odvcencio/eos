package backend

// Qwen4DecodePLEWeights contains the device operators for per-layer
// embeddings. Embedding rows are still gathered from the checkpoint by Go.
type Qwen4DecodePLEWeights struct {
	Key, Value                         Q4Projection
	KeyNorm, QueryNorm, ConvNorm, Conv []float32
	NGram, Kernel                      int
	Epsilon                            float32
}

type Qwen4DecodePLEBoundary struct {
	Layer   int
	History []float32
}

type Qwen4RoutedDecodeExecutor interface {
	LoadDecodePLE(layer int, weights Qwen4DecodePLEWeights) error
}

// Qwen4RoutedDecodeSession extends the recurrent decode session with a full
// device layer stack. PLE inputs use the layer order given at setup.
type Qwen4RoutedDecodeSession interface {
	StartRoutedDecode(ple []Qwen4DecodePLEBoundary, normalizeTopK bool) (bool, error)
	ForwardRoutedDecodeToken(streams, rotary []float32, embeddings [][]float32) error
}

type Qwen4GreedyReadoutExecutor interface {
	LoadGreedyReadout(weights ResidualMixWeights) error
}

// Qwen4GreedyReadoutSession selects the next token before returning from the
// routed device stack. The uploaded residuals are not replaced on the host.
type Qwen4GreedyReadoutSession interface {
	ForwardRoutedDecodeGreedy(streams, rotary []float32, embeddings [][]float32) (int32, error)
}

// Qwen4ResidentPrefillSession builds the prompt directly in the device state
// that decode will consume. Inputs and PLE embeddings are token-major.
type Qwen4ResidentPrefillSession interface {
	StartResidentPrefill() (bool, error)
	ForwardResidentPrefill(lastStreams, input, rotary []float32, embeddings [][]float32) error
}

const Qwen4MaxDraftTokens = 7

// Qwen4DraftSession checks speculative candidates using the resident model.
// The input contains the last emitted token followed by the draft. The result
// contains the accepted draft prefix and the target's next token. The device
// state consumes one input position for each returned token.
type Qwen4DraftSession interface {
	VerifyResidentDraft(input, rotary []float32, embeddings [][]float32, draft []int32) (tokens []int32, err error)
}

// Qwen4DraftTree represents a canonical speculative draft tree rooted at anchor node 0.
// Canonical 1-fork layout places stem+BranchA at [0..bStart-1] (Parents[i]=i-1)
// and optional BranchB at [bStart..N-1] with Parents[bStart]=forkPos < bStart-1.
type Qwen4DraftTree struct {
	Tokens  []int32
	Parents []int32
	Depths  []int32
}

// Qwen4DraftTreeSession verifies a canonical 1-fork speculative draft tree in a single
// forward pass without mutating committed recurrent state until the winning path is chosen.
type Qwen4DraftTreeSession interface {
	VerifyResidentDraftTree(input, rotary []float32, embeddings [][]float32, tree Qwen4DraftTree) (tokens []int32, err error)
}
