package backend

// RecurrentMoEMTPWeights describes the single prediction layer attached to the
// resident decoder. Its output mixer feeds the target's vocabulary head.
type RecurrentMoEMTPWeights struct {
	Hidden, Embedding                  Q4Projection
	HiddenNorm, EmbeddingNorm          []float32
	Attention                          IndexedAttentionWeights
	AttentionMix, ExpertMix, OutputMix ResidualMixWeights
	Shared                             SharedExpertBF16Weights
	Router                             []byte
	NormalizeTopK                      bool
}

type RecurrentMoEMTPExecutor interface {
	LoadRecurrentMoEMTP(weights RecurrentMoEMTPWeights, experts ExpertBankReader) error
}

// RecurrentMoEMTPSession retains a separate draft KV history alongside the
// authoritative target state. Only the target session commits output tokens.
type RecurrentMoEMTPSession interface {
	StartResidentMTP(capacity int) (bool, error)
	DraftResidentMTP(embedding, rotary []float32, first bool) (token int32, ok bool, err error)
}
