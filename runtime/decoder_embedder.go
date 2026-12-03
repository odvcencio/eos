package eosruntime

import (
	"context"
	"fmt"
	"strings"
	"sync"
)

const (
	// EmbedderKindDecoder identifies a last-token causal decoder embedder.
	EmbedderKindDecoder       = "decoder_mll"
	qwen3RetrievalInstruction = "Given a web search query, retrieve relevant passages that answer the query"
)

// DecoderEmbedder pools the last token of a causal decoder and L2-normalizes it.
type DecoderEmbedder struct {
	mu       sync.RWMutex
	model    *DecoderModel
	identity EmbedderIdentity
}

var _ Embedder = (*DecoderEmbedder)(nil)

// NewDecoderEmbedder takes ownership of a decoder with an attached tokenizer.
// It enables CUDA when the backend is available.
// A Qwen3 decoder uses the default retrieval instruction when queryInstruction
// is empty. The raw and document roles always encode the text as supplied.
// Use OpenDecoderEmbedder for an identity bound to a package digest.
func NewDecoderEmbedder(model *DecoderModel, queryInstruction string) (*DecoderEmbedder, error) {
	if model == nil || model.Tokenizer == nil {
		return nil, fmt.Errorf("decoder embedder requires a model with an attached tokenizer")
	}
	cfg := model.Config
	queryInstruction = strings.TrimSpace(queryInstruction)
	if queryInstruction == "" && strings.EqualFold(cfg.ModelType, "qwen3") {
		queryInstruction = qwen3RetrievalInstruction
	}
	var queryPrefix string
	if queryInstruction != "" {
		queryPrefix = "Instruct: " + queryInstruction + "\nQuery: "
	}
	model.TryEnableCUDA()
	return &DecoderEmbedder{
		model: model,
		identity: EmbedderIdentity{
			Kind:          EmbedderKindDecoder,
			ModelName:     cfg.ModelType,
			Dim:           cfg.HiddenSize,
			MaxLength:     cfg.MaxPositionEmbeddings,
			Pooling:       "last_token",
			Normalization: "l2",
			QueryPrefix:   queryPrefix,
		},
	}, nil
}

// OpenDecoderEmbedder opens a sealed causal LM package as a text embedder.
func OpenDecoderEmbedder(path string, queryInstruction string) (*DecoderEmbedder, error) {
	pkg, err := LoadPretrainedLMPackage(path)
	if err != nil {
		return nil, err
	}
	e, err := NewDecoderEmbedder(pkg.Model, queryInstruction)
	if err != nil {
		return nil, err
	}
	e.identity.ModelName = pkg.ModelName
	e.identity.PackageSHA256 = pkg.PackageSHA256
	e.identity.EmbeddingSpaceID = computeEmbedderSpaceID(e.identity, nil)
	return e, nil
}

func (e *DecoderEmbedder) Dim() int { return e.identity.Dim }

func (e *DecoderEmbedder) Identity() EmbedderIdentity { return e.identity }

func (e *DecoderEmbedder) Close() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.model != nil {
		e.model.Close()
		e.model = nil
	}
	return nil
}

func (e *DecoderEmbedder) Embed(ctx context.Context, role, text string) ([]float32, error) {
	return e.EmbedWithDim(ctx, role, text, 0)
}

// EmbedWithDim L2-normalizes the first dim hidden coordinates. A zero dim
// selects the model's full output width.
func (e *DecoderEmbedder) EmbedWithDim(ctx context.Context, role, text string, dim int) ([]float32, error) {
	rows, err := e.embedBatch(ctx, role, []string{text}, dim)
	if err != nil {
		return nil, err
	}
	return rows[0], nil
}

func (e *DecoderEmbedder) EmbedBatch(ctx context.Context, role string, texts []string) ([][]float32, error) {
	return e.embedBatch(ctx, role, texts, 0)
}

func (e *DecoderEmbedder) embedBatch(ctx context.Context, role string, texts []string, dim int) ([][]float32, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	role, err := normalizeEmbedderRole(role)
	if err != nil {
		return nil, err
	}
	if dim < 0 || dim > e.Dim() {
		return nil, fmt.Errorf("decoder embedding dimension %d outside [0, %d]", dim, e.Dim())
	}
	if dim == 0 {
		dim = e.Dim()
	}
	var prefix string
	if role == EmbeddingRoleQuery {
		prefix = e.identity.QueryPrefix
	}

	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.model == nil {
		return nil, fmt.Errorf("decoder embedder is closed")
	}
	if len(texts) == 0 {
		return nil, nil
	}
	rows := make([][]float32, len(texts))
	for i, text := range texts {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		ids := e.model.Tokenizer.Encode(prefix + text)
		tokens := make([]int, min(len(ids), e.identity.MaxLength))
		for j := range tokens {
			tokens[j] = int(ids[j])
		}
		hidden, err := e.model.ForwardLastHidden(tokens)
		if err != nil {
			return nil, fmt.Errorf("embed text %d: %w", i, err)
		}
		vec := hidden[:dim:dim]
		l2NormalizeInPlace(vec)
		rows[i] = vec
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return rows, nil
}
