package eosruntime

import (
	"context"
	"fmt"
	"os"
	"sort"
	"strings"
	"sync"

	eosartifact "m31labs.dev/eos/artifact/eos"
)

const (
	// EmbedderKindDecoder identifies a last-token causal decoder embedder.
	EmbedderKindDecoder       = "decoder_mll"
	qwen3RetrievalInstruction = "Given a web search query, retrieve relevant passages that answer the query"
)

// DecoderEmbedderOptions configures opening or wrapping a causal decoder as an Embedder.
type DecoderEmbedderOptions struct {
	QueryInstruction string
	OutputDim        int
	MaxLength        int
	HostOnly         bool
	LoRAPaths        []string
}

// DecoderEmbedder pools the last token of a causal decoder and L2-normalizes it.
type DecoderEmbedder struct {
	mu               sync.RWMutex
	model            *DecoderModel
	identity         EmbedderIdentity
	trailingTokenIDs []int32
}

var _ Embedder = (*DecoderEmbedder)(nil)
var _ EmbedderRuntimeInfoProvider = (*DecoderEmbedder)(nil)

// NewDecoderEmbedder takes ownership of a decoder with an attached tokenizer.
// It respects EOS_REQUIRE_BACKEND and otherwise tries CUDA when available.
// A Qwen3 decoder uses the default retrieval instruction when queryInstruction
// is empty. The raw and document roles always encode the text as supplied.
// Use OpenDecoderEmbedder for an identity bound to a package digest.
func NewDecoderEmbedder(model *DecoderModel, queryInstruction string) (*DecoderEmbedder, error) {
	return NewDecoderEmbedderWithOptions(model, DecoderEmbedderOptions{
		QueryInstruction: queryInstruction,
	})
}

// NewDecoderEmbedderWithOptions takes ownership of a decoder with an attached tokenizer
// and applies explicit output dimension, max sequence length, and backend options.
func NewDecoderEmbedderWithOptions(model *DecoderModel, opts DecoderEmbedderOptions) (*DecoderEmbedder, error) {
	if model == nil || model.Tokenizer == nil {
		return nil, fmt.Errorf("decoder embedder requires a model with an attached tokenizer")
	}
	cfg := model.Config
	dim := cfg.HiddenSize
	if opts.OutputDim < 0 || (opts.OutputDim > 0 && opts.OutputDim > cfg.HiddenSize) {
		return nil, fmt.Errorf("decoder output_dim %d outside [0, %d]", opts.OutputDim, cfg.HiddenSize)
	}
	if opts.OutputDim > 0 {
		dim = opts.OutputDim
	}
	maxLength := cfg.MaxPositionEmbeddings
	if opts.MaxLength < 0 {
		return nil, fmt.Errorf("decoder max_length must be non-negative, got %d", opts.MaxLength)
	}
	if opts.MaxLength > 0 {
		if cfg.MaxPositionEmbeddings > 0 && opts.MaxLength > cfg.MaxPositionEmbeddings {
			return nil, fmt.Errorf("decoder max_length %d exceeds max_position_embeddings %d", opts.MaxLength, cfg.MaxPositionEmbeddings)
		}
		maxLength = opts.MaxLength
	}

	queryInstruction := strings.TrimSpace(opts.QueryInstruction)
	if queryInstruction == "" && strings.EqualFold(cfg.ModelType, "qwen3") {
		queryInstruction = qwen3RetrievalInstruction
	}
	var queryPrefix string
	if queryInstruction != "" {
		queryPrefix = "Instruct: " + queryInstruction + "\nQuery: "
	}
	requested := strings.ToLower(strings.TrimSpace(os.Getenv(EnvRequireBackend)))
	if opts.HostOnly {
		requested = "cpu"
	}
	switch requested {
	case "":
		model.TryEnableCUDA()
	case "cpu":
		if model.BackendName() != "cpu" {
			return nil, fmt.Errorf("decoder already uses %s, expected cpu", model.BackendName())
		}
	default:
		if err := model.EnableBackend(eosartifact.BackendKind(requested)); err != nil {
			return nil, err
		}
	}
	return &DecoderEmbedder{
		model: model,
		identity: EmbedderIdentity{
			Kind:          EmbedderKindDecoder,
			ModelName:     cfg.ModelType,
			Dim:           dim,
			MaxLength:     maxLength,
			Pooling:       "last_token",
			Normalization: "l2",
			QueryPrefix:   queryPrefix,
		},
		trailingTokenIDs: model.Tokenizer.TrailingSpecialTokenIDs(),
	}, nil
}

// OpenDecoderEmbedder opens a sealed causal LM package as a text embedder.
func OpenDecoderEmbedder(path string, queryInstruction string) (*DecoderEmbedder, error) {
	return OpenDecoderEmbedderWithOptions(path, DecoderEmbedderOptions{
		QueryInstruction: queryInstruction,
	})
}

// OpenDecoderEmbedderWithOptions opens a sealed causal LM package with explicit embedder options.
func OpenDecoderEmbedderWithOptions(path string, opts DecoderEmbedderOptions) (*DecoderEmbedder, error) {
	pkg, err := LoadPretrainedLMPackage(path)
	if err != nil {
		return nil, err
	}
	return newDecoderEmbedderFromPackage(pkg, opts)
}

func newDecoderEmbedderFromPackage(pkg *PretrainedLMPackage, opts DecoderEmbedderOptions) (*DecoderEmbedder, error) {
	if pkg == nil || pkg.Model == nil {
		return nil, fmt.Errorf("pretrained LM package has no model")
	}
	var adapterMeta []string
	if len(opts.LoRAPaths) > 0 {
		adapters := make([]DecoderLoRAAdapter, 0, len(opts.LoRAPaths))
		adapterMeta = make([]string, 0, len(opts.LoRAPaths))
		for _, lp := range opts.LoRAPaths {
			lp = strings.TrimSpace(lp)
			if lp == "" {
				continue
			}
			needlePkg, err := LoadNeedleFile(lp)
			if err != nil {
				pkg.Model.Close()
				return nil, fmt.Errorf("load LoRA needle %q: %w", lp, err)
			}
			adapter, err := needlePkg.ToDecoderLoRA(pkg.Model.Config, 1.0)
			if err != nil {
				pkg.Model.Close()
				return nil, fmt.Errorf("convert LoRA needle %q: %w", lp, err)
			}
			fileSHA, err := sha256FileHex(lp)
			if err != nil {
				fileSHA = needlePkg.Spec.ID
			}
			adapters = append(adapters, adapter)
			adapterMeta = append(adapterMeta, needlePkg.Spec.ID+":"+fileSHA)
		}
		if len(adapters) > 0 {
			if err := pkg.Model.SetLoRA(adapters); err != nil {
				pkg.Model.Close()
				return nil, fmt.Errorf("attach LoRA adapters: %w", err)
			}
			sort.Strings(adapterMeta)
		}
	}
	e, err := NewDecoderEmbedderWithOptions(pkg.Model, opts)
	if err != nil {
		pkg.Model.Close()
		return nil, err
	}
	e.identity.ModelName = pkg.ModelName
	e.identity.PackageSHA256 = pkg.PackageSHA256
	var extra map[string]any
	if len(adapterMeta) > 0 {
		extra = map[string]any{"lora_adapters": adapterMeta}
	}
	e.identity.EmbeddingSpaceID = computeEmbedderSpaceID(e.identity, extra)
	return e, nil
}

func (e *DecoderEmbedder) Dim() int { return e.identity.Dim }

func (e *DecoderEmbedder) Identity() EmbedderIdentity { return e.identity }

// RuntimeInfo reports the active execution backend and whether inference runs on device.
func (e *DecoderEmbedder) RuntimeInfo() EmbedderRuntimeInfo {
	if e == nil {
		return EmbedderRuntimeInfo{ActiveBackend: "unknown"}
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.model == nil {
		return EmbedderRuntimeInfo{ActiveBackend: "unknown"}
	}
	backendName := e.model.BackendName()
	fullDevice := backendName != "" && backendName != "cpu"
	active := backendName
	if active == "" || active == "cpu" {
		active = "cpu_host"
	}
	mode := "cpu_host"
	if fullDevice {
		mode = "device_" + backendName
	}
	return EmbedderRuntimeInfo{
		ActiveBackend:       active,
		ExecutionMode:       mode,
		FullDeviceExecution: fullDevice,
	}
}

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
		trailing := e.trailingTokenIDs
		maxBody := e.identity.MaxLength
		if len(trailing) > 0 {
			if maxBody > len(trailing) {
				maxBody -= len(trailing)
			} else {
				maxBody = 0
			}
		}
		if len(ids) > maxBody {
			ids = ids[:maxBody]
		}
		tokens := make([]int, len(ids)+len(trailing))
		for j, id := range ids {
			tokens[j] = int(id)
		}
		for j, tid := range trailing {
			tokens[len(ids)+j] = int(tid)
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
