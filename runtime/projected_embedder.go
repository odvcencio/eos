package eosruntime

import (
	"context"
	"fmt"
)

// projectedEmbedder owns a verified, immutable head. Each request owns its
// scratch so concurrent callers never share partial sums.
type projectedEmbedder struct {
	Embedder
	head PretrainedBERTProjectionHead
	id   EmbedderIdentity
}

func newProjectedEmbedder(base Embedder, head PretrainedBERTProjectionHead, cfg openEmbedderConfig) (*projectedEmbedder, error) {
	id := base.Identity()
	if hash := head.Provenance["model_sha256"]; hash == "" || hash != id.PackageSHA256 {
		return nil, fmt.Errorf("projection head provenance.model_sha256 %q must match model %q", hash, id.PackageSHA256)
	}
	space := head.Provenance["embedding_space_id"]
	if space != "" && space != id.EmbeddingSpaceID {
		return nil, fmt.Errorf("projection head embedding_space_id does not match the input space")
	}
	if space == "" && (cfg.maxLength != 0 || len(cfg.loraPaths) > 0) {
		return nil, fmt.Errorf("projection head requires provenance.embedding_space_id for a length override or LoRA")
	}
	if head.InputDim != base.Dim() {
		return nil, fmt.Errorf("projection head requires %d dimensions, model produces %d", head.InputDim, base.Dim())
	}
	id.ProjectionSHA256 = head.IdentityHash()
	id.Dim = head.OutputDim
	id.Normalization = "l2"
	id.EmbeddingSpaceID = computeEmbedderSpaceID(id, map[string]any{
		"base_space_id": id.EmbeddingSpaceID, "projection_sha256": id.ProjectionSHA256,
	})
	return &projectedEmbedder{Embedder: base, head: head, id: id}, nil
}

func (e *projectedEmbedder) Identity() EmbedderIdentity { return e.id }
func (e *projectedEmbedder) Dim() int                   { return e.id.Dim }

func (e *projectedEmbedder) RuntimeInfo() EmbedderRuntimeInfo {
	var info EmbedderRuntimeInfo
	if provider, ok := e.Embedder.(EmbedderRuntimeInfoProvider); ok {
		info = provider.RuntimeInfo()
	}
	if info.ExecutionMode != "" {
		info.ExecutionMode += "+"
	}
	info.ExecutionMode += "projection_cpu"
	info.FullDeviceExecution = false
	return info
}

func (e *projectedEmbedder) Embed(ctx context.Context, role, text string) ([]float32, error) {
	v, err := e.Embedder.Embed(ctx, role, text)
	if err != nil {
		return nil, err
	}
	return e.head.applyValidated(v, make([]float64, e.Dim()))
}

func (e *projectedEmbedder) EmbedBatch(ctx context.Context, role string, texts []string) ([][]float32, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	rows, err := e.Embedder.EmbedBatch(ctx, role, texts)
	if err != nil {
		return nil, err
	}
	sums := make([]float64, e.Dim())
	for i, row := range rows {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		rows[i], err = e.head.applyValidated(row, sums)
		if err != nil {
			return nil, err
		}
	}
	return rows, nil
}
