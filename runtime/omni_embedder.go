package eosruntime

import (
	"context"
	"fmt"
	"path/filepath"
	"strings"

	"m31labs.dev/eos/runtime/omni"
)

// EmbedderKindOmni is a low-bit static text encoder in a portable data archive.
const EmbedderKindOmni = "omni_packed"

// StaticTextEncoder exposes the CPU operations shared by sealed static
// packages and packed Omni tables. The width is fixed at load time.
type StaticTextEncoder interface {
	Tokenize(string) []int32
	EmbedText(string) ([]float32, error)
	EmbedBatch([]string) ([][]float32, error)
	Config() StaticEmbedderConfig
	OutputDim() int
}

type omniStatic struct{ *omni.Model }

func (m omniStatic) OutputDim() int { return m.Dim() }

func (m omniStatic) Tokenize(text string) []int32 {
	ids := m.Model.Tokenize(text)
	out := make([]int32, len(ids))
	for i, id := range ids {
		out[i] = int32(id)
	}
	return out
}

func (m omniStatic) Config() StaticEmbedderConfig {
	return StaticEmbedderConfig{
		Version: EmbedderKindOmni, ModelName: "EOS Omni", VocabSize: m.VocabSize(),
		TokenDim: m.Dim(), OutputDim: m.Dim(), Pooling: m.Pooling(), WeightDType: fmt.Sprintf("q%d", m.Bits()),
	}
}

func (m omniStatic) EmbedText(text string) ([]float32, error) { return m.Embed(text), nil }

func isPackedOmni(path string) bool {
	ext := filepath.Ext(path)
	return strings.EqualFold(ext, ".pyz") || strings.EqualFold(ext, ".omni")
}

// LoadStaticTextEncoder opens an MLL static package or a packed Omni
// model. Rotated tables require all coordinates. Zero selects the default.
func LoadStaticTextEncoder(path string, dim int) (StaticTextEncoder, error) {
	if dim < 0 {
		return nil, fmt.Errorf("output_dim must be non-negative, got %d", dim)
	}
	if isPackedOmni(path) {
		model, err := omni.Load(path)
		if err != nil {
			return nil, err
		}
		if dim != 0 && dim != model.Dim() {
			return nil, fmt.Errorf("rotated omni encoder requires the full %d dimensions", model.Dim())
		}
		return omniStatic{model}, nil
	}
	se, err := LoadStaticEmbedder(path)
	if err != nil {
		return nil, err
	}
	if dim > 0 {
		se, err = se.WithOutputDim(dim)
		if err != nil {
			return nil, err
		}
	}
	return se, nil
}

// EvaluateStaticArtifactRetrieval evaluates either CPU format with the
// same BEIR loaders, normalization and ranking metrics.
func EvaluateStaticArtifactRetrieval(ctx context.Context, path string, cfg StaticRetrievalEvalConfig) (StaticRetrievalEvalReport, error) {
	se, err := LoadStaticTextEncoder(path, cfg.OutputDim)
	if err != nil {
		return StaticRetrievalEvalReport{}, err
	}
	return evaluateStaticTextRetrieval(ctx, se, cfg)
}

func openOmniAdapter(data []byte, cfg openEmbedderConfig, batchSize int) (Embedder, error) {
	if cfg.maxLength != 0 || len(cfg.loraPaths) != 0 {
		return nil, fmt.Errorf("omni encoders use the complete text and do not accept adapters")
	}
	model, err := omni.Decode(data)
	if err != nil {
		return nil, fmt.Errorf("load omni: %w", err)
	}
	if cfg.outputDim != 0 && cfg.outputDim != model.Dim() {
		return nil, fmt.Errorf("rotated omni encoder requires the full %d dimensions", model.Dim())
	}
	id := EmbedderIdentity{
		Kind: EmbedderKindOmni, ModelName: "EOS Omni", PackageSHA256: sha256BytesHex(data),
		Dim: model.Dim(), Pooling: model.Pooling(), Normalization: "l2",
	}
	id.EmbeddingSpaceID = computeEmbedderSpaceID(id, map[string]any{
		"bits": model.Bits(), "vocab_size": model.VocabSize(),
	})
	return &staticEmbedderAdapter{identity: id, se: model, batchSize: batchSize}, nil
}
