package eosruntime

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strings"
	"sync"
	"time"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
	mll "m31labs.dev/mll"
)

const (
	// EmbedderKindStatic identifies a sealed StaticEmbedder (.mll with XSTE section).
	EmbedderKindStatic = "static_mll"
	// EmbedderKindPretrainedBERT identifies a sealed PretrainedBERTPackage (.mll with XPBT section).
	EmbedderKindPretrainedBERT = "pretrained_bert_mll"
	// EmbedderKindLegacyEmbedding identifies a legacy sealed EmbeddingModel (.mll with XMTA embedding_manifest).
	EmbedderKindLegacyEmbedding = "legacy_embedding_mll"

	defaultEmbedderBatchSize     = 64
	embedderSpaceIDDomainVersion = "eos.embedder.space_id.v1"
)

// EmbedderIdentity identifies the exact embedding vector space produced by an
// opened Embedder so callers (such as CorkScrewDB) can detect incompatible
// model, tokenizer, pooling, normalization, or Matryoshka dimension changes.
type EmbedderIdentity struct {
	EmbeddingSpaceID string `json:"embedding_space_id"`
	Kind             string `json:"kind"`
	ModelName        string `json:"model_name,omitempty"`
	PackageSHA256    string `json:"package_sha256"`
	ProjectionSHA256 string `json:"projection_sha256,omitempty"`
	Dim              int    `json:"dim"`
	MaxLength        int    `json:"max_length,omitempty"`
	Pooling          string `json:"pooling,omitempty"`
	Normalization    string `json:"normalization,omitempty"`
	QueryPrefix      string `json:"query_prefix,omitempty"`
	DocumentPrefix   string `json:"document_prefix,omitempty"`
}

// Embedder is the unified production Go interface for text embedding models in Eos.
// Implementations are safe for concurrent use by multiple goroutines.
type Embedder interface {
	Embed(ctx context.Context, role string, text string) ([]float32, error)
	EmbedBatch(ctx context.Context, role string, texts []string) ([][]float32, error)
	Dim() int
	Identity() EmbedderIdentity
	Close() error
}

// EmbedderRuntimeInfo describes the active execution backend and provenance of an Embedder.
type EmbedderRuntimeInfo struct {
	BERTMemory          *backend.BERTMemoryStats `json:"bert_memory,omitempty"`
	ActiveBackend       string                   `json:"active_backend"`
	ExecutionMode       string                   `json:"execution_mode,omitempty"`
	FullDeviceExecution bool                     `json:"full_device_execution,omitempty"`
}

// EmbedderRuntimeInfoProvider is optionally implemented by Embedder adapters to
// expose active hardware backend and device execution status.
type EmbedderRuntimeInfoProvider interface {
	RuntimeInfo() EmbedderRuntimeInfo
}

// OpenEmbedderOption configures OpenEmbedder behavior.
type OpenEmbedderOption func(*openEmbedderConfig)

type openEmbedderConfig struct {
	runtime        *Runtime
	outputDim      int
	maxLength      int
	batchSize      int
	hostOnly       bool
	loraPaths      []string
	projectionPath string
}

// WithProjectionHead applies a sealed, model-bound projection to the full
// embedding, then L2 normalizes it. The head determines the output dimension.
func WithProjectionHead(path string) OpenEmbedderOption {
	return func(cfg *openEmbedderConfig) { cfg.projectionPath = path }
}

// WithRuntime supplies an explicit Runtime for BERT or legacy MLL embedders.
// When omitted, OpenEmbedder auto-detects registered native backends (such as
// CUDA or Metal) and falls back to host execution on CPU-only environments.
func WithRuntime(rt *Runtime) OpenEmbedderOption {
	return func(cfg *openEmbedderConfig) {
		cfg.runtime = rt
	}
}

// WithHostOnly forces pure-Go host-fallback execution even when native GPU
// backends are linked and available.
func WithHostOnly() OpenEmbedderOption {
	return func(cfg *openEmbedderConfig) {
		cfg.hostOnly = true
	}
}

// WithOutputDim requests Matryoshka prefix truncation (and L2 re-normalization)
// to dim dimensions.
func WithOutputDim(dim int) OpenEmbedderOption {
	return func(cfg *openEmbedderConfig) {
		cfg.outputDim = dim
	}
}

// WithMaxLength overrides the maximum sequence length for tokenized embedders.
func WithMaxLength(maxLength int) OpenEmbedderOption {
	return func(cfg *openEmbedderConfig) {
		cfg.maxLength = maxLength
	}
}

// WithBatchSize sets the internal batch chunk size used by EmbedBatch.
func WithBatchSize(batchSize int) OpenEmbedderOption {
	return func(cfg *openEmbedderConfig) {
		cfg.batchSize = batchSize
	}
}

// WithLoRAAdapters attaches one or more sealed .needle LoRA adapters when opening a decoder embedder.
func WithLoRAAdapters(paths ...string) OpenEmbedderOption {
	return func(cfg *openEmbedderConfig) {
		for _, p := range paths {
			if tr := strings.TrimSpace(p); tr != "" {
				cfg.loraPaths = append(cfg.loraPaths, tr)
			}
		}
	}
}

// OpenEmbedder inspects a sealed .mll file, verifies its MLL section digests,
// auto-detects its package type (StaticEmbedder XSTE, PretrainedBERT XPBT,
// causal decoder LM XPLM, or legacy sealed EmbeddingModel), and returns a
// concurrency-safe Embedder.
// It also reads compact Omni .omni and .pyz archives without executing Python.
// OpenEmbedder never falls back silently to hash embeddings on corrupt or unknown files.
func OpenEmbedder(ctx context.Context, path string, opts ...OpenEmbedderOption) (Embedder, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if strings.TrimSpace(path) == "" {
		return nil, fmt.Errorf("embedder path is required")
	}

	var cfg openEmbedderConfig
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	if cfg.outputDim < 0 {
		return nil, fmt.Errorf("embedder output_dim must be non-negative, got %d", cfg.outputDim)
	}
	if cfg.maxLength < 0 {
		return nil, fmt.Errorf("embedder max_length must be non-negative, got %d", cfg.maxLength)
	}
	if cfg.batchSize < 0 {
		return nil, fmt.Errorf("embedder batch_size must be non-negative, got %d", cfg.batchSize)
	}
	batchSize := cfg.batchSize
	if batchSize == 0 {
		batchSize = defaultEmbedderBatchSize
	}
	if cfg.projectionPath != "" {
		if cfg.outputDim != 0 {
			return nil, fmt.Errorf("projection head sets the output dimension, omit --dim")
		}
		head, err := ReadPretrainedBERTProjectionHeadFile(cfg.projectionPath)
		if err != nil {
			return nil, err
		}
		base, err := openBaseEmbedder(ctx, path, cfg, batchSize)
		if err != nil {
			return nil, err
		}
		projected, err := newProjectedEmbedder(base, head, cfg)
		if err != nil {
			_ = base.Close()
			return nil, err
		}
		return projected, nil
	}
	return openBaseEmbedder(ctx, path, cfg, batchSize)
}

func openBaseEmbedder(ctx context.Context, path string, cfg openEmbedderConfig, batchSize int) (Embedder, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if !eosartifact.IsMLLBytes(data) {
		if isPackedOmni(path) {
			return openOmniAdapter(data, cfg, batchSize)
		}
		return nil, fmt.Errorf("embedder %q is not an MLL file", path)
	}
	reader, err := mll.ReadBytes(data, mll.WithDigestVerification())
	if err != nil {
		return nil, fmt.Errorf("verify MLL %q: %w", path, err)
	}
	pkgSHA := sha256BytesHex(data)

	if _, hasXSTE := reader.Section(tagXSTE); hasXSTE {
		return openStaticEmbedderAdapter(data, pkgSHA, cfg.outputDim, batchSize)
	}
	if _, hasXPBT := reader.Section(tagXPBT); hasXPBT {
		rt := cfg.runtime
		if rt == nil {
			rt = defaultEmbedderRuntime(cfg.hostOnly)
		}
		return openPretrainedBERTAdapter(ctx, path, pkgSHA, rt, cfg.outputDim, cfg.maxLength, batchSize)
	}
	if _, hasXPLM := reader.Section(tagXPLM); hasXPLM {
		pkg, err := loadPretrainedLMPackageFromReader(path, pkgSHA, reader)
		if err != nil {
			return nil, err
		}
		return newDecoderEmbedderFromPackage(pkg, DecoderEmbedderOptions{
			OutputDim: cfg.outputDim,
			MaxLength: cfg.maxLength,
			HostOnly:  cfg.hostOnly,
			LoRAPaths: cfg.loraPaths,
		})
	}
	if len(cfg.loraPaths) > 0 {
		return nil, fmt.Errorf("LoRA adapters are only supported on decoder embedders (XPLM), not %q", path)
	}

	// Legacy sealed EmbeddingModel (XMTA with embedding_manifest) or sibling embedding bundle.
	if reader.Profile() == mll.ProfileSealed {
		body, hasXMTA := reader.Section(eosartifact.MLLTagXMTA)
		if !hasXMTA {
			return nil, fmt.Errorf("MLL file %q is not a supported embedder package (missing XSTE, XPBT, XPLM, or XMTA)", path)
		}
		meta, err := eosartifact.DecodeMLLMetadata(body)
		if err != nil {
			return nil, fmt.Errorf("decode XMTA metadata in %q: %w", path, err)
		}
		if _, hasManifest := meta.JSONFiles["embedding_manifest"]; !hasManifest {
			return nil, fmt.Errorf("MLL file %q is not a supported embedder package (missing XSTE, XPBT, and embedding_manifest)", path)
		}
		rt := cfg.runtime
		if rt == nil {
			rt = defaultEmbedderRuntime(cfg.hostOnly)
		}
		model, err := rt.LoadSealedEmbeddingPackage(ctx, path)
		if err != nil {
			return nil, err
		}
		return newLegacyEmbeddingAdapter(ctx, path, pkgSHA, model, cfg.outputDim, cfg.maxLength, batchSize)
	}

	if _, statErr := os.Stat(ResolveEmbeddingManifestPath(path)); statErr == nil {
		rt := cfg.runtime
		if rt == nil {
			rt = defaultEmbedderRuntime(cfg.hostOnly)
		}
		model, err := rt.LoadEmbeddingPackage(ctx, path)
		if err != nil {
			return nil, err
		}
		return newLegacyEmbeddingAdapter(ctx, path, pkgSHA, model, cfg.outputDim, cfg.maxLength, batchSize)
	}

	return nil, fmt.Errorf("MLL file %q is not a supported embedder package (missing XSTE, XPBT, or embedding_manifest)", path)
}

func openStaticEmbedderAdapter(data []byte, pkgSHA string, outputDim, batchSize int) (Embedder, error) {
	se, err := DecodeStaticEmbedderMLL(data)
	if err != nil {
		return nil, err
	}
	if outputDim > 0 {
		se, err = se.WithOutputDim(outputDim)
		if err != nil {
			return nil, err
		}
	}
	cfg := se.Config()
	norm := "l2"
	if cfg.DisableNormalize {
		norm = "none"
	}
	identity := EmbedderIdentity{
		Kind:          EmbedderKindStatic,
		ModelName:     cfg.ModelName,
		PackageSHA256: pkgSHA,
		Dim:           se.OutputDim(),
		Pooling:       cfg.Pooling,
		Normalization: norm,
	}
	identity.EmbeddingSpaceID = computeEmbedderSpaceID(identity, map[string]any{
		"weight_dtype": cfg.WeightDType,
		"vocab_size":   cfg.VocabSize,
		"token_dim":    cfg.TokenDim,
		"proj_dim":     cfg.ProjDim,
	})
	return &staticEmbedderAdapter{
		se:        se,
		batchSize: batchSize,
		identity:  identity,
	}, nil
}

func openPretrainedBERTAdapter(ctx context.Context, path, pkgSHA string, rt *Runtime, outputDim, maxLength, batchSize int) (Embedder, error) {
	bert, err := LoadPretrainedBERTTextEmbedder(ctx, PretrainedBERTTextEmbedderConfig{
		PackagePath: path,
		MaxLength:   maxLength,
		Runtime:     rt,
	})
	if err != nil {
		return nil, err
	}
	nativeDim := bert.NativeDim()
	dim := nativeDim
	if outputDim > 0 {
		if outputDim > nativeDim {
			_ = closeBERTExecutor(bert)
			return nil, fmt.Errorf("pretrained BERT output_dim %d exceeds native dimension %d", outputDim, nativeDim)
		}
		dim = outputDim
	}
	norm := bert.Normalization()
	if outputDim > 0 && outputDim < nativeDim {
		norm = "l2"
	}
	var queryPrefix, docPrefix string
	if contract := bert.RetrievalRoleContract(); contract != nil {
		queryPrefix = contract.QueryPrefix
		docPrefix = contract.DocumentPrefix
	}
	identity := EmbedderIdentity{
		Kind:           EmbedderKindPretrainedBERT,
		ModelName:      bert.ModelName(),
		PackageSHA256:  pkgSHA,
		Dim:            dim,
		MaxLength:      bert.MaxLength(),
		Pooling:        bert.Pooling(),
		Normalization:  norm,
		QueryPrefix:    queryPrefix,
		DocumentPrefix: docPrefix,
	}
	identity.EmbeddingSpaceID = computeEmbedderSpaceID(identity, map[string]any{
		"package_identity_sha256": bert.PackageIdentitySHA256(),
	})
	return &pretrainedBERTAdapter{
		bert:      bert,
		dim:       dim,
		nativeDim: nativeDim,
		batchSize: batchSize,
		identity:  identity,
	}, nil
}

func newLegacyEmbeddingAdapter(ctx context.Context, path, pkgSHA string, model *EmbeddingModel, outputDim, maxLength, batchSize int) (Embedder, error) {
	if model == nil {
		return nil, fmt.Errorf("legacy embedding model is nil")
	}
	if !model.HasTokenizer() {
		return nil, fmt.Errorf("legacy embedding package %q does not include a tokenizer", path)
	}
	if maxLength > 0 {
		var err error
		model, err = model.WithTokenizerMaxSequenceOverride(maxLength)
		if err != nil {
			return nil, err
		}
	}
	manifest := model.Manifest()
	nativeDim := manifest.OutputDim
	if nativeDim <= 0 {
		nativeDim = manifest.ModelDim
	}
	if nativeDim <= 0 {
		probe, err := model.Embed(ctx, []int32{manifest.Tokenizer.PadID})
		if err != nil {
			return nil, fmt.Errorf("infer legacy embedding output dim: %w", err)
		}
		if probe.Embeddings != nil && len(probe.Embeddings.Shape) > 0 {
			nativeDim = probe.Embeddings.Shape[len(probe.Embeddings.Shape)-1]
		}
	}
	if nativeDim <= 0 {
		return nil, fmt.Errorf("legacy embedding package %q has unknown output dimension", path)
	}
	dim := nativeDim
	if outputDim > 0 {
		if nativeDim > 0 && outputDim > nativeDim {
			return nil, fmt.Errorf("legacy embedding output_dim %d exceeds native dimension %d", outputDim, nativeDim)
		}
		dim = outputDim
	}
	var modNorm string
	if prog := model.Program(); prog != nil && prog.module != nil && prog.module.Metadata != nil {
		if v, ok := prog.module.Metadata["normalization"].(string); ok {
			modNorm = v
		}
	}
	norm := modNorm
	if outputDim > 0 && nativeDim > 0 && outputDim < nativeDim {
		norm = "l2"
	}
	identity := EmbedderIdentity{
		Kind:          EmbedderKindLegacyEmbedding,
		ModelName:     manifest.Name,
		PackageSHA256: pkgSHA,
		Dim:           dim,
		MaxLength:     manifest.Tokenizer.MaxSequence,
		Pooling:       manifest.PooledEntry,
		Normalization: norm,
	}
	identity.EmbeddingSpaceID = computeEmbedderSpaceID(identity, map[string]any{
		"architecture_version": manifest.ArchitectureVersion,
		"role_conditioning":    manifest.RoleConditioning,
		"post_pool_transform":  manifest.PostPoolTransform,
	})
	return &legacyEmbeddingAdapter{
		model:     model,
		dim:       dim,
		nativeDim: nativeDim,
		batchSize: batchSize,
		identity:  identity,
	}, nil
}

func computeEmbedderSpaceID(id EmbedderIdentity, extra map[string]any) string {
	payload := struct {
		Domain         string         `json:"domain"`
		Kind           string         `json:"kind"`
		ModelName      string         `json:"model_name,omitempty"`
		PackageSHA256  string         `json:"package_sha256"`
		Dim            int            `json:"dim"`
		MaxLength      int            `json:"max_length,omitempty"`
		Pooling        string         `json:"pooling,omitempty"`
		Normalization  string         `json:"normalization,omitempty"`
		QueryPrefix    string         `json:"query_prefix,omitempty"`
		DocumentPrefix string         `json:"document_prefix,omitempty"`
		Extra          map[string]any `json:"extra,omitempty"`
	}{
		Domain:         embedderSpaceIDDomainVersion,
		Kind:           id.Kind,
		ModelName:      id.ModelName,
		PackageSHA256:  id.PackageSHA256,
		Dim:            id.Dim,
		MaxLength:      id.MaxLength,
		Pooling:        id.Pooling,
		Normalization:  id.Normalization,
		QueryPrefix:    id.QueryPrefix,
		DocumentPrefix: id.DocumentPrefix,
		Extra:          extra,
	}
	raw, _ := json.Marshal(payload)
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}

func normalizeEmbedderRole(role string) (string, error) {
	norm := strings.TrimSpace(strings.ToLower(role))
	if norm == "" {
		return EmbeddingRoleRaw, nil
	}
	switch norm {
	case EmbeddingRoleRaw, EmbeddingRoleQuery, EmbeddingRoleDocument:
		return norm, nil
	default:
		return "", fmt.Errorf("unsupported embedding role %q; want raw, query, or document", role)
	}
}

type staticBatchEmbedder interface {
	EmbedBatch([]string) ([][]float32, error)
}

type staticEmbedderAdapter struct {
	mu        sync.RWMutex
	closed    bool
	se        staticBatchEmbedder
	batchSize int
	identity  EmbedderIdentity
}

func (a *staticEmbedderAdapter) Dim() int {
	return a.identity.Dim
}

func (a *staticEmbedderAdapter) Identity() EmbedderIdentity {
	return a.identity
}

func (a *staticEmbedderAdapter) RuntimeInfo() EmbedderRuntimeInfo {
	if a.identity.Kind == EmbedderKindOmni {
		return EmbedderRuntimeInfo{ActiveBackend: "cpu_static", ExecutionMode: "omni_packed_cpu"}
	}
	return EmbedderRuntimeInfo{
		ActiveBackend:       "cpu_static",
		ExecutionMode:       "static_mll_cpu",
		FullDeviceExecution: false,
	}
}

func (a *staticEmbedderAdapter) Close() error {
	a.mu.Lock()
	a.closed = true
	a.mu.Unlock()
	return nil
}

func (a *staticEmbedderAdapter) Embed(ctx context.Context, role string, text string) ([]float32, error) {
	rows, err := a.EmbedBatch(ctx, role, []string{text})
	if err != nil {
		return nil, err
	}
	return rows[0], nil
}

func (a *staticEmbedderAdapter) EmbedBatch(ctx context.Context, role string, texts []string) ([][]float32, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if _, err := normalizeEmbedderRole(role); err != nil {
		return nil, err
	}

	a.mu.RLock()
	defer a.mu.RUnlock()
	if a.closed || a.se == nil {
		return nil, fmt.Errorf("embedder is closed")
	}
	if len(texts) == 0 {
		return nil, nil
	}

	out := make([][]float32, len(texts))
	for start := 0; start < len(texts); start += a.batchSize {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		end := start + a.batchSize
		if end > len(texts) {
			end = len(texts)
		}
		chunk, err := a.se.EmbedBatch(texts[start:end])
		if err != nil {
			return nil, err
		}
		copy(out[start:end], chunk)
	}
	return out, nil
}

type pretrainedBERTAdapter struct {
	mu        sync.Mutex
	closed    bool
	bert      *PretrainedBERTTextEmbedder
	dim       int
	nativeDim int
	batchSize int
	identity  EmbedderIdentity
}

func (a *pretrainedBERTAdapter) Dim() int {
	return a.dim
}

func (a *pretrainedBERTAdapter) Identity() EmbedderIdentity {
	return a.identity
}

func (a *pretrainedBERTAdapter) RuntimeInfo() EmbedderRuntimeInfo {
	if a == nil {
		return EmbedderRuntimeInfo{ActiveBackend: "unknown"}
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.bert == nil {
		return EmbedderRuntimeInfo{ActiveBackend: "unknown"}
	}
	prov := a.bert.EncoderExecutionProvenance()
	active := prov.SelectedBackend
	if prov.FullDeviceExecution && prov.SelectedBackend != "" {
		active = prov.SelectedBackend
	} else if !a.bert.hasRecordedExecution() {
		if a.bert.program != nil && a.bert.program.executor != nil {
			active = string(a.bert.program.executor.Backend())
		}
	} else if prov.HostReference {
		active = "cpu_host"
	}
	if active == "" {
		active = "cpu_host"
	}
	return EmbedderRuntimeInfo{
		ActiveBackend:       active,
		BERTMemory:          prov.BERTMemory,
		ExecutionMode:       prov.ExecutionMode,
		FullDeviceExecution: prov.FullDeviceExecution,
	}
}

func (a *pretrainedBERTAdapter) Close() error {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.closed = true
	bert := a.bert
	a.bert = nil
	return closeBERTExecutor(bert)
}

func closeBERTExecutor(bert *PretrainedBERTTextEmbedder) error {
	if bert != nil && bert.program != nil {
		if closer, ok := bert.program.executor.(io.Closer); ok {
			return closer.Close()
		}
	}
	return nil
}

func (a *pretrainedBERTAdapter) Embed(ctx context.Context, role string, text string) ([]float32, error) {
	rows, err := a.EmbedBatch(ctx, role, []string{text})
	if err != nil {
		return nil, err
	}
	return rows[0], nil
}

func (a *pretrainedBERTAdapter) EmbedBatch(ctx context.Context, role string, texts []string) ([][]float32, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	normRole, err := normalizeEmbedderRole(role)
	if err != nil {
		return nil, err
	}
	if len(texts) == 0 {
		a.mu.Lock()
		closed := a.closed || a.bert == nil
		a.mu.Unlock()
		if closed {
			return nil, fmt.Errorf("embedder is closed")
		}
		return nil, nil
	}

	a.mu.Lock()
	if a.closed || a.bert == nil {
		a.mu.Unlock()
		return nil, fmt.Errorf("embedder is closed")
	}
	prefix, err := a.bert.PrefixForRole(normRole)
	if err != nil {
		a.mu.Unlock()
		return nil, err
	}
	rows, err := a.bert.EmbedTextBatchBucketed(ctx, texts, prefix, a.batchSize)
	a.mu.Unlock()
	if err != nil {
		return nil, err
	}
	out := make([][]float32, len(rows))
	for i, vec := range rows {
		if a.dim > 0 && a.dim < len(vec) {
			projected, err := transformRetrievalExportVector(vec, a.dim)
			if err != nil {
				return nil, err
			}
			out[i] = projected
		} else {
			out[i] = append([]float32(nil), vec...)
		}
	}
	return out, nil
}

type legacyEmbeddingAdapter struct {
	mu        sync.Mutex
	closed    bool
	model     *EmbeddingModel
	dim       int
	nativeDim int
	batchSize int
	identity  EmbedderIdentity
}

func (a *legacyEmbeddingAdapter) Dim() int {
	return a.dim
}

func (a *legacyEmbeddingAdapter) Identity() EmbedderIdentity {
	return a.identity
}

func (a *legacyEmbeddingAdapter) RuntimeInfo() EmbedderRuntimeInfo {
	active := "cpu_host"
	if a != nil && a.model != nil && a.model.Program() != nil && a.model.Program().executor != nil {
		active = string(a.model.Program().executor.Backend())
	}
	return EmbedderRuntimeInfo{
		ActiveBackend: active,
		ExecutionMode: "legacy_embedding_mll",
	}
}

func (a *legacyEmbeddingAdapter) Close() error {
	a.mu.Lock()
	a.closed = true
	a.mu.Unlock()
	return nil
}

func (a *legacyEmbeddingAdapter) Embed(ctx context.Context, role string, text string) ([]float32, error) {
	rows, err := a.EmbedBatch(ctx, role, []string{text})
	if err != nil {
		return nil, err
	}
	return rows[0], nil
}

func (a *legacyEmbeddingAdapter) EmbedBatch(ctx context.Context, role string, texts []string) ([][]float32, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	normRole, err := normalizeEmbedderRole(role)
	if err != nil {
		return nil, err
	}
	if len(texts) == 0 {
		a.mu.Lock()
		closed := a.closed || a.model == nil
		a.mu.Unlock()
		if closed {
			return nil, fmt.Errorf("embedder is closed")
		}
		return nil, nil
	}

	out := make([][]float32, len(texts))
	for start := 0; start < len(texts); start += a.batchSize {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		end := start + a.batchSize
		if end > len(texts) {
			end = len(texts)
		}
		chunkTexts := texts[start:end]

		a.mu.Lock()
		if a.closed || a.model == nil {
			a.mu.Unlock()
			return nil, fmt.Errorf("embedder is closed")
		}
		res, err := a.model.EmbedTextBatchWithRole(ctx, chunkTexts, normRole)
		a.mu.Unlock()
		if err != nil {
			return nil, err
		}
		rows, err := embeddingRowViews(res.Embeddings, len(chunkTexts))
		if err != nil {
			return nil, err
		}
		for i, vec := range rows {
			if a.dim > 0 && a.dim < len(vec) {
				projected, err := transformRetrievalExportVector(vec, a.dim)
				if err != nil {
					return nil, err
				}
				out[start+i] = projected
			} else {
				out[start+i] = append([]float32(nil), vec...)
			}
		}
	}
	return out, nil
}

// defaultEmbedderRuntime constructs a Runtime using registered native backends
// (such as CUDA or Metal) when available unless hostOnly is true, falling back
// cleanly to runtime/backend's pure-Go symbolic executor per backend kind.
func defaultEmbedderRuntime(hostOnly bool) *Runtime {
	kinds := []eosartifact.BackendKind{
		eosartifact.BackendCUDA,
		eosartifact.BackendMetal,
		eosartifact.BackendVulkan,
		eosartifact.BackendDirectML,
		eosartifact.BackendWebGPU,
	}
	var nativeBackends, hostBackends []backend.Backend
	for _, kind := range kinds {
		if !hostOnly {
			if native := backend.DefaultBackend(kind); native != nil {
				nativeBackends = append(nativeBackends, native)
				continue
			}
		}
		hostBackends = append(hostBackends, embedderHostBackend{kind: kind})
	}
	return New(append(nativeBackends, hostBackends...)...)
}

type embedderHostBackend struct {
	kind eosartifact.BackendKind
}

func (b embedderHostBackend) Kind() eosartifact.BackendKind {
	return b.kind
}

func (b embedderHostBackend) Capabilities() []string {
	return []string{
		eosartifact.CapabilityCandidatePack,
		eosartifact.CapabilityKVCache,
		eosartifact.CapabilityMaskedMeanPool,
		eosartifact.CapabilityHostFallback,
		eosartifact.CapabilityImageOps,
		eosartifact.CapabilityTrainingLosses,
		eosartifact.CapabilityTurboQuant,
		eosartifact.CapabilitySparseAttention,
	}
}

func (b embedderHostBackend) CanLoad(mod *eosartifact.Module) bool {
	return mod != nil && mod.SupportsBackend(b.kind)
}

func (b embedderHostBackend) Load(_ context.Context, mod *eosartifact.Module, weights map[string]backend.WeightBinding) (backend.Executor, error) {
	compiled, err := backend.CompileVariants(mod, b.kind)
	if err != nil {
		return nil, err
	}
	native := make(map[string]backend.NativeKernelProgram, len(mod.Kernels))
	for _, kernel := range mod.Kernels {
		prog, err := backend.CompileNativeKernelProgram(b.kind, kernel, compiled[kernel.Name])
		if err != nil {
			return nil, err
		}
		native[kernel.Name] = prog
	}
	return embedderHostExecutor{
		kind:     b.kind,
		module:   mod,
		weights:  weights,
		compiled: compiled,
		native:   native,
	}, nil
}

type embedderHostExecutor struct {
	kind     eosartifact.BackendKind
	module   *eosartifact.Module
	weights  map[string]backend.WeightBinding
	compiled map[string]backend.CompiledKernel
	native   map[string]backend.NativeKernelProgram
}

func (e embedderHostExecutor) Backend() eosartifact.BackendKind {
	return e.kind
}

func (e embedderHostExecutor) Run(ctx context.Context, req backend.Request) (backend.Result, error) {
	return backend.ExecuteSymbolic(ctx, e.module, e.weights, e.compiled, e.dispatchKernel, e.dispatchStep, e.kind, req)
}

func (e embedderHostExecutor) dispatchKernel(_ context.Context, kernel eosartifact.Kernel, inputs []*backend.Tensor) (backend.KernelDispatchResult, error) {
	prog, ok := e.native[kernel.Name]
	if !ok {
		return backend.KernelDispatchResult{}, fmt.Errorf("host embedder kernel %q is not compiled", kernel.Name)
	}
	out, err := prog.Fallback(inputs)
	if err != nil {
		return backend.KernelDispatchResult{}, err
	}
	return backend.KernelDispatchResult{
		Outputs:      out,
		VariantEntry: prog.Compiled.Entry,
		SourceHash:   prog.Compiled.SourceHash,
	}, nil
}

func (e embedderHostExecutor) dispatchStep(context.Context, eosartifact.Step, eosartifact.ValueType, []*backend.Tensor) (backend.StepDispatchResult, bool, error) {
	return backend.StepDispatchResult{}, false, nil
}

// StaticRetrievalEvalSchema identifies the JSON output schema for static retrieval evaluation.
const StaticRetrievalEvalSchema = "manta.static_retrieval_eval.v1"

// StaticRetrievalEvalConfig configures BEIR retrieval evaluation on a StaticEmbedder.
type StaticRetrievalEvalConfig struct {
	DatasetName    string
	DatasetDir     string
	CorpusPath     string
	QueriesPath    string
	QrelsPath      string
	Split          string
	OutputDim      int
	BatchSize      int
	TopK           int
	MaxDocs        int
	MaxQueries     int
	TurboQuantBits int
	Hybrid         bool
	HybridAlpha    float64
	QuantizerSeed  int64
}

// StaticRetrievalEvalReport holds dense, optional TurboQuant IP, and optional
// BM25 minmax hybrid retrieval metrics and throughput for a StaticEmbedder.
type StaticRetrievalEvalReport struct {
	Schema              string                         `json:"schema"`
	Dataset             string                         `json:"dataset"`
	ModelName           string                         `json:"model_name,omitempty"`
	WeightDType         string                         `json:"weight_dtype,omitempty"`
	Pooling             string                         `json:"pooling,omitempty"`
	OutputDim           int                            `json:"output_dim"`
	CorpusPath          string                         `json:"corpus_path"`
	QueriesPath         string                         `json:"queries_path"`
	QrelsPath           string                         `json:"qrels_path"`
	QrelsSHA256         string                         `json:"qrels_sha256"`
	Documents           int                            `json:"documents"`
	Queries             int                            `json:"queries"`
	RelevantPairs       int                            `json:"relevant_pairs"`
	IngestSeconds       float64                        `json:"ingest_seconds"`
	IngestDocsPerSecond float64                        `json:"ingest_docs_per_second"`
	QueryEmbedSeconds   float64                        `json:"query_embed_seconds"`
	QueryEmbedMeanMS    float64                        `json:"query_embed_mean_ms"`
	QueriesPerSecond    float64                        `json:"queries_per_second"`
	Dense               RetrievalEvalQualityMetrics    `json:"dense"`
	DenseScoreLatencyMS RetrievalEvalLatencyMetrics    `json:"dense_score_latency_ms"`
	TurboQuant          *TurboQuantRetrievalBitMetrics `json:"turboquant,omitempty"`
	Hybrid              *RetrievalEvalQualityMetrics   `json:"hybrid,omitempty"`
	HybridConfig        *RetrievalEvalHybridMetrics    `json:"hybrid_config,omitempty"`
	HybridScoreSeconds  float64                        `json:"hybrid_score_seconds,omitempty"`
	SkippedCounts       RetrievalEvalSkippedCounts     `json:"skipped_counts,omitempty"`
}

// EvaluateStaticEmbedderRetrieval embeds a BEIR dataset directly with StaticEmbedder
// and evaluates dense retrieval plus optional TurboQuant IP and BM25 minmax hybrid
// scoring using Eos's standard BEIR loaders and scorers.
func EvaluateStaticEmbedderRetrieval(ctx context.Context, se *StaticEmbedder, cfg StaticRetrievalEvalConfig) (StaticRetrievalEvalReport, error) {
	if se == nil {
		return StaticRetrievalEvalReport{}, fmt.Errorf("static embedder is nil")
	}
	if cfg.OutputDim < 0 {
		return StaticRetrievalEvalReport{}, fmt.Errorf("output_dim must be non-negative, got %d", cfg.OutputDim)
	}
	if cfg.OutputDim > 0 {
		var err error
		se, err = se.WithOutputDim(cfg.OutputDim)
		if err != nil {
			return StaticRetrievalEvalReport{}, err
		}
	}
	return evaluateStaticTextRetrieval(ctx, se, cfg)
}

func evaluateStaticTextRetrieval(ctx context.Context, se StaticTextEncoder, cfg StaticRetrievalEvalConfig) (StaticRetrievalEvalReport, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if cfg.TurboQuantBits != 0 {
		if err := validateTurboQuantRetrievalBits([]int{cfg.TurboQuantBits}); err != nil {
			return StaticRetrievalEvalReport{}, err
		}
	}

	split := cfg.Split
	if split == "" {
		split = "test"
	}
	corpusPath, queriesPath, qrelsPath := cfg.CorpusPath, cfg.QueriesPath, cfg.QrelsPath
	if corpusPath == "" || queriesPath == "" || qrelsPath == "" {
		if cfg.DatasetDir == "" {
			return StaticRetrievalEvalReport{}, fmt.Errorf("dataset dir or explicit corpus/queries/qrels paths are required")
		}
		defCorpus, defQueries, defQrels := BEIRRetrievalPaths(cfg.DatasetDir, split)
		if corpusPath == "" {
			corpusPath = defCorpus
		}
		if queriesPath == "" {
			queriesPath = defQueries
		}
		if qrelsPath == "" {
			qrelsPath = defQrels
		}
	}

	batchSize := cfg.BatchSize
	if batchSize <= 0 {
		batchSize = 256
	}
	topK := cfg.TopK
	if topK < 100 {
		topK = 100
	}
	datasetName := cfg.DatasetName
	if datasetName == "" {
		datasetName = "retrieval"
	}

	var hybridCfg RetrievalEvalHybridConfig
	if cfg.Hybrid {
		var err error
		hybridCfg, err = normalizeRetrievalEvalHybridConfig(RetrievalEvalHybridConfig{
			Method:   "minmax",
			Alpha:    cfg.HybridAlpha,
			AlphaSet: true,
		})
		if err != nil {
			return StaticRetrievalEvalReport{}, err
		}
	}

	qrels, qrelsSHA256, err := readBEIRQrelsWithSHA256(qrelsPath)
	if err != nil {
		return StaticRetrievalEvalReport{}, err
	}
	corpus, err := readBEIRCorpusWithRelevant(corpusPath, cfg.MaxDocs, qrels)
	if err != nil {
		return StaticRetrievalEvalReport{}, err
	}
	queries, skippedQueries, err := readBEIRQueries(queriesPath, qrels, cfg.MaxQueries)
	if err != nil {
		return StaticRetrievalEvalReport{}, err
	}
	if len(corpus) == 0 {
		return StaticRetrievalEvalReport{}, fmt.Errorf("corpus is empty")
	}
	if len(queries) == 0 {
		return StaticRetrievalEvalReport{}, fmt.Errorf("no qrels queries found in queries file")
	}

	ingestStart := time.Now()
	docVectors, err := embedStaticRetrievalRecords(ctx, se, corpus, batchSize)
	if err != nil {
		return StaticRetrievalEvalReport{}, fmt.Errorf("embed corpus: %w", err)
	}
	ingestDuration := time.Since(ingestStart)

	queryStart := time.Now()
	queryVectors, err := embedStaticRetrievalRecords(ctx, se, queries, batchSize)
	if err != nil {
		return StaticRetrievalEvalReport{}, fmt.Errorf("embed queries: %w", err)
	}
	queryDuration := time.Since(queryStart)

	denseQuality, evaluatedQueries, relevantPairs, skippedRelevantDocs, skippedNoRelevant, denseLatency := computeDenseRetrievalQualityWithLatency(queryVectors, docVectors, qrels, topK)
	if evaluatedQueries == 0 {
		return StaticRetrievalEvalReport{}, fmt.Errorf("no queries had relevant documents in the evaluated corpus")
	}

	seCfg := se.Config()
	report := StaticRetrievalEvalReport{
		Schema:              StaticRetrievalEvalSchema,
		Dataset:             datasetName,
		ModelName:           seCfg.ModelName,
		WeightDType:         seCfg.WeightDType,
		Pooling:             seCfg.Pooling,
		OutputDim:           se.OutputDim(),
		CorpusPath:          corpusPath,
		QueriesPath:         queriesPath,
		QrelsPath:           qrelsPath,
		QrelsSHA256:         qrelsSHA256,
		Documents:           len(docVectors),
		Queries:             evaluatedQueries,
		RelevantPairs:       relevantPairs,
		IngestSeconds:       ingestDuration.Seconds(),
		IngestDocsPerSecond: ratePerSecond(float64(len(docVectors)), ingestDuration),
		QueryEmbedSeconds:   queryDuration.Seconds(),
		QueryEmbedMeanMS:    float64(queryDuration.Nanoseconds()) / 1e6 / float64(len(queryVectors)),
		QueriesPerSecond:    ratePerSecond(float64(len(queryVectors)), queryDuration),
		Dense:               denseQuality,
		DenseScoreLatencyMS: denseLatency,
		SkippedCounts: RetrievalEvalSkippedCounts{
			QueriesWithoutText:         skippedQueries,
			RelevantDocsWithoutText:    skippedRelevantDocs,
			QueriesWithoutRelevantDocs: skippedNoRelevant,
		},
	}

	if cfg.TurboQuantBits > 0 {
		evalCfg := RetrievalEvalConfig{
			DatasetName:   datasetName,
			CorpusPath:    corpusPath,
			QueriesPath:   queriesPath,
			QrelsPath:     qrelsPath,
			BatchSize:     batchSize,
			TopK:          topK,
			MaxDocs:       cfg.MaxDocs,
			MaxQueries:    cfg.MaxQueries,
			QuantizerSeed: cfg.QuantizerSeed,
		}
		tqMetrics, err := evaluateTurboQuantVectorRetrieval(ctx, evalCfg, []int{cfg.TurboQuantBits}, docVectors, queryVectors, qrels)
		if err != nil {
			return StaticRetrievalEvalReport{}, fmt.Errorf("turboquant retrieval eval: %w", err)
		}
		if len(tqMetrics.Rows) > 0 {
			row := tqMetrics.Rows[0]
			report.TurboQuant = &row
		}
	}

	if cfg.Hybrid {
		index, err := buildBM25Index(ctx, corpus)
		if err != nil {
			return StaticRetrievalEvalReport{}, fmt.Errorf("build BM25 index: %w", err)
		}
		tokenizedQueries, err := tokenizeBM25Queries(ctx, queries)
		if err != nil {
			return StaticRetrievalEvalReport{}, fmt.Errorf("tokenize BM25 queries: %w", err)
		}
		hybridStart := time.Now()
		hybridQuality, _, _, _, _, err := computeHybridRetrievalQuality(
			ctx,
			queryVectors,
			docVectors,
			tokenizedQueriesByID(tokenizedQueries),
			index,
			qrels,
			topK,
			datasetName,
			"",
			hybridCfg,
		)
		if err != nil {
			return StaticRetrievalEvalReport{}, fmt.Errorf("hybrid retrieval eval: %w", err)
		}
		report.HybridScoreSeconds = time.Since(hybridStart).Seconds()
		report.Hybrid = &hybridQuality
		report.HybridConfig = retrievalEvalHybridMetrics(hybridCfg)
	}

	return report, nil
}

func embedStaticRetrievalRecords(ctx context.Context, se StaticTextEncoder, records []retrievalTextRecord, batchSize int) ([]retrievalVectorRecord, error) {
	out := make([]retrievalVectorRecord, len(records))
	needNorm := se.Config().DisableNormalize
	for start := 0; start < len(records); start += batchSize {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		end := start + batchSize
		if end > len(records) {
			end = len(records)
		}
		texts := make([]string, end-start)
		for i := range texts {
			texts[i] = records[start+i].Text
		}
		vecs, err := se.EmbedBatch(texts)
		if err != nil {
			return nil, err
		}
		for i, vec := range vecs {
			if needNorm {
				vec = normalizeRetrievalVector(vec)
			}
			out[start+i] = retrievalVectorRecord{
				ID:     records[start+i].ID,
				Vector: vec,
			}
		}
	}
	return out, nil
}
