package eosruntime

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"
)

const (
	defaultEmbedServerMaxBatchSize = 64
	defaultEmbedServerMaxBodyBytes = 32 << 20 // 32 MiB
)

// EmbedServerConfig configures an HTTP/Unix inference server wrapping one or more
// opened Eos Embedder instances and/or sealed causal LM packages.
type EmbedServerConfig struct {
	Models              map[string]Embedder
	LMs                 map[string]*PretrainedLMPackage
	RecurrentMoELMs     map[string]RecurrentMoEServerModel
	LoopedMoELMs        map[string]LoopedMoEServerModel
	UpstreamLMs         map[string]string // Alias to loopback OpenAI-compatible HTTP origin.
	Delegate            *DelegateEngine
	Factory             *FactoryGateway
	DefaultModel        string
	MaxBatchSize        int
	MaxBatchWait        time.Duration
	EmbeddingCacheBytes int64 // Shared across model aliases. Zero disables result reuse.
	Warmup              bool
}

type embedBatchWorkItem struct {
	ctx   context.Context
	role  string
	dim   int
	texts []string
	resp  chan embedBatchWorkResult
}

type embedBatchWorkResult struct {
	vectors [][]float32
	err     error
}

type embedServerModelSlot struct {
	alias    string
	emb      Embedder
	identity EmbedderIdentity
	rtInfo   EmbedderRuntimeInfo
	isStatic bool
	cache    *embeddingResultCache

	maxBatchSize int
	maxBatchWait time.Duration

	reqCh   chan embedBatchWorkItem
	stopCh  chan struct{}
	stopped chan struct{}

	requests   atomic.Int64
	vectors    atomic.Int64
	errors     atomic.Int64
	totalNanos atomic.Int64
}

// Aliases of the same decoder share its lock and device cache. Keep
// tokenizers, request counts and other alias-specific data on the slot.
type embedServerDecoder struct {
	mu      sync.RWMutex
	decode  *decodeQueue
	closed  bool
	tqCache *DecoderKVCache
}

type embedServerLMSlot struct {
	*embedServerDecoder
	alias             string
	pkg               *PretrainedLMPackage
	cachedBackendName string
	requests          atomic.Int64
	tokensOut         atomic.Int64
	errors            atomic.Int64
	totalNanos        atomic.Int64
}

// EmbedServer exposes OpenAI-compatible (/v1/embeddings, /v1/completions,
// /v1/chat/completions, /v1/models) and Ollama-compatible (/api/embed) HTTP
// endpoints over Eos Embedder and causal LM instances.
type EmbedServer struct {
	defaultAlias         string
	models               map[string]*embedServerModelSlot
	ordered              []string
	lms                  map[string]*embedServerLMSlot
	lmOrdered            []string
	recurrentMoELMs      map[string]*recurrentMoELMSlot
	recurrentMoEProfiles map[string]recurrentMoEProfileBinding
	loopedMoELMs         map[string]*loopedMoELMSlot
	loopedMoEOrdered     []string
	upstreamLMs          map[string]*upstreamLMSlot
	lmNames              []string
	delegate             *DelegateEngine
	factory              *FactoryGateway
	reqSeq               atomic.Int64
	closeOnce            sync.Once
	closed               atomic.Bool
}

// NewEmbedServer constructs an EmbedServer from already-opened Embedders and/or LMs.
// Callers transfer ownership of the Embedders and LM models to EmbedServer.Close().
func NewEmbedServer(ctx context.Context, cfg EmbedServerConfig) (*EmbedServer, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if len(cfg.Models) == 0 && len(cfg.LMs) == 0 && len(cfg.RecurrentMoELMs) == 0 && len(cfg.LoopedMoELMs) == 0 && len(cfg.UpstreamLMs) == 0 && cfg.Delegate == nil && cfg.Factory == nil {
		return nil, fmt.Errorf("at least one embedder model, LM, delegate engine, or factory gateway is required")
	}
	if cfg.EmbeddingCacheBytes < 0 {
		return nil, fmt.Errorf("embedding cache budget must be non-negative")
	}
	cache := newEmbeddingResultCache(cfg.EmbeddingCacheBytes)
	maxBatchSize := cfg.MaxBatchSize
	if maxBatchSize <= 0 {
		maxBatchSize = defaultEmbedServerMaxBatchSize
	}
	aliases := make([]string, 0, len(cfg.Models))
	for alias := range cfg.Models {
		aliases = append(aliases, alias)
	}
	sort.Strings(aliases)

	lmAliases := make([]string, 0, len(cfg.LMs))
	for alias := range cfg.LMs {
		if _, dup := cfg.Models[alias]; dup {
			return nil, fmt.Errorf("duplicate model alias %q across Models and LMs", alias)
		}
		lmAliases = append(lmAliases, alias)
	}
	sort.Strings(lmAliases)
	lmNames := append([]string{}, lmAliases...)
	upstreams := make(map[string]*upstreamLMSlot, len(cfg.UpstreamLMs))
	for alias, address := range cfg.UpstreamLMs {
		if strings.TrimSpace(alias) == "" {
			return nil, fmt.Errorf("upstream LM alias is required")
		}
		if _, dup := cfg.Models[alias]; dup {
			return nil, fmt.Errorf("duplicate model alias %q across Models and UpstreamLMs", alias)
		}
		if _, dup := cfg.LMs[alias]; dup {
			return nil, fmt.Errorf("duplicate model alias %q across LMs and UpstreamLMs", alias)
		}
		slot, err := newUpstreamLMSlot(address)
		if err != nil {
			return nil, fmt.Errorf("configure upstream LM %q: %w", alias, err)
		}
		upstreams[alias] = slot
		lmNames = append(lmNames, alias)
	}
	recurrentMoESlots, err := openRecurrentMoELMSlots(cfg.RecurrentMoELMs)
	if err != nil {
		return nil, err
	}
	recurrentMoEProfiles := make(map[string]recurrentMoEProfileBinding)
	for alias, slot := range recurrentMoESlots {
		_, inModels := cfg.Models[alias]
		_, inLMs := cfg.LMs[alias]
		if inModels || inLMs || upstreams[alias] != nil {
			return nil, fmt.Errorf("duplicate model alias %q for native RecurrentMoE", alias)
		}
		lmNames = append(lmNames, alias)
		if !slot.model.DisableProfiles {
			if batchExec := slot.model.Decoder.batchExecutor(); batchExec != nil {
				maxB := batchExec.MaxResidentBatch()
				if slot.model.MaxBatch > 0 {
					maxB = min(maxB, slot.model.MaxBatch)
				}
				for _, prof := range DefaultRecurrentMoEVirtualProfiles(maxB, slot.model.AdaptiveEntropyThreshold) {
					vAlias := alias + prof.Suffix
					if _, clashM := cfg.Models[vAlias]; clashM {
						continue
					}
					if _, clashL := cfg.LMs[vAlias]; clashL {
						continue
					}
					if upstreams[vAlias] != nil || recurrentMoESlots[vAlias] != nil {
						continue
					}
					recurrentMoEProfiles[vAlias] = recurrentMoEProfileBinding{slot: slot, baseAlias: alias, profile: prof}
				}
			}
		}
	}
	loopedMoESlots, err := openLoopedMoELMSlots(cfg.LoopedMoELMs)
	if err != nil {
		return nil, err
	}
	loopedMoEAliases := make([]string, 0, len(loopedMoESlots))
	for alias := range loopedMoESlots {
		loopedMoEAliases = append(loopedMoEAliases, alias)
	}
	sort.Strings(loopedMoEAliases)
	for _, alias := range loopedMoEAliases {
		_, inModels := cfg.Models[alias]
		_, inLMs := cfg.LMs[alias]
		_, inProfile := recurrentMoEProfiles[alias]
		if inModels || inLMs || inProfile || upstreams[alias] != nil || recurrentMoESlots[alias] != nil {
			return nil, fmt.Errorf("duplicate model alias %q for looped MoE", alias)
		}
		lmNames = append(lmNames, alias)
	}
	sort.Strings(lmNames)

	defaultAlias := strings.TrimSpace(cfg.DefaultModel)
	if defaultAlias == "" {
		if len(aliases) > 0 {
			defaultAlias = aliases[0]
		} else if len(lmAliases) > 0 {
			defaultAlias = lmAliases[0]
		} else if len(lmNames) > 0 {
			defaultAlias = lmNames[0]
		}
	}
	for vAlias := range recurrentMoEProfiles {
		lmNames = append(lmNames, vAlias)
	}
	sort.Strings(lmNames)
	if len(aliases) > 0 || len(lmNames) > 0 {
		_, inModels := cfg.Models[defaultAlias]
		_, inLMs := cfg.LMs[defaultAlias]
		_, inProfile := recurrentMoEProfiles[defaultAlias]
		if !inModels && !inLMs && !inProfile && upstreams[defaultAlias] == nil && recurrentMoESlots[defaultAlias] == nil && loopedMoESlots[defaultAlias] == nil {
			return nil, fmt.Errorf("default model %q is not among configured models %v or LMs %v", defaultAlias, aliases, lmNames)
		}
	}

	slots := make(map[string]*embedServerModelSlot, len(aliases))
	for _, alias := range aliases {
		emb := cfg.Models[alias]
		if emb == nil {
			return nil, fmt.Errorf("model %q embedder is nil", alias)
		}
		id := emb.Identity()
		rtInfo := EmbedderRuntimeInfo{ActiveBackend: "cpu_host"}
		if prov, ok := emb.(EmbedderRuntimeInfoProvider); ok {
			rtInfo = prov.RuntimeInfo()
		}
		slot := &embedServerModelSlot{
			alias:        alias,
			emb:          emb,
			identity:     id,
			rtInfo:       rtInfo,
			isStatic:     id.Kind == EmbedderKindStatic || id.Kind == EmbedderKindOmni,
			cache:        cache,
			maxBatchSize: maxBatchSize,
			maxBatchWait: cfg.MaxBatchWait,
		}
		if !slot.isStatic {
			slot.reqCh = make(chan embedBatchWorkItem, 256)
			slot.stopCh = make(chan struct{})
			slot.stopped = make(chan struct{})
			go slot.runBatchWorker()
		}
		slots[alias] = slot
	}

	lmSlots := make(map[string]*embedServerLMSlot, len(lmAliases))
	decoders := make(map[*DecoderModel]*embedServerDecoder, len(lmAliases))
	for _, alias := range lmAliases {
		pkg := cfg.LMs[alias]
		if pkg == nil {
			return nil, fmt.Errorf("LM %q package is nil", alias)
		}
		if pkg.Model == nil {
			return nil, fmt.Errorf("LM %q decoder model is nil", alias)
		}
		if pkg.Tokenizer == nil {
			return nil, fmt.Errorf("LM %q tokenizer is nil", alias)
		}
		if decoders[pkg.Model] == nil {
			decoders[pkg.Model] = &embedServerDecoder{decode: newDecodeQueue(pkg.Model, maxBatchSize, cfg.MaxBatchWait)}
		}
		lmSlots[alias] = &embedServerLMSlot{
			embedServerDecoder: decoders[pkg.Model],
			alias:              alias,
			pkg:                pkg,
			cachedBackendName:  pkg.Model.BackendName(),
		}
	}

	factoryGW := cfg.Factory
	if factoryGW == nil {
		var routeEmb Embedder
		if slot, ok := slots[defaultAlias]; ok {
			routeEmb = slot.emb
		} else if len(aliases) > 0 {
			routeEmb = slots[aliases[0]].emb
		}
		var tok *HFBPETokenizer
		if slot, ok := lmSlots[defaultAlias]; ok {
			tok = slot.pkg.Tokenizer
		} else if slot := recurrentMoESlots[defaultAlias]; slot != nil {
			tok = slot.model.Tokenizer
		} else if slot := loopedMoESlots[defaultAlias]; slot != nil {
			tok = slot.model.Tokenizer
		} else if len(lmAliases) > 0 {
			tok = lmSlots[lmAliases[0]].pkg.Tokenizer
		} else if len(loopedMoEAliases) > 0 {
			tok = loopedMoESlots[loopedMoEAliases[0]].model.Tokenizer
		}
		var gwErr error
		factoryGW, gwErr = NewFactoryGateway(FactoryGatewayConfig{
			Delegate:  cfg.Delegate,
			Embedder:  routeEmb,
			Tokenizer: tok,
		})
		if gwErr != nil {
			return nil, fmt.Errorf("init factory gateway: %w", gwErr)
		}
	}

	srv := &EmbedServer{
		defaultAlias:         defaultAlias,
		models:               slots,
		ordered:              aliases,
		lms:                  lmSlots,
		lmOrdered:            lmAliases,
		recurrentMoELMs:      recurrentMoESlots,
		recurrentMoEProfiles: recurrentMoEProfiles,
		loopedMoELMs:         loopedMoESlots,
		loopedMoEOrdered:     loopedMoEAliases,
		upstreamLMs:          upstreams,
		lmNames:              lmNames,
		delegate:             cfg.Delegate,
		factory:              factoryGW,
	}
	if cfg.Warmup {
		if err := srv.Warmup(ctx); err != nil {
			_ = srv.Close()
			return nil, err
		}
	}
	return srv, nil
}

// Warmup runs a single dummy forward pass across each configured embedder and LM
// so kernels, cuBLASLt heuristics, and resident device weights are hot before serving traffic.
func (s *EmbedServer) Warmup(ctx context.Context) error {
	if ctx == nil {
		ctx = context.Background()
	}
	for _, alias := range s.ordered {
		slot := s.models[alias]
		if _, err := slot.embedTexts(ctx, EmbeddingRoleRaw, 0, []string{"warmup"}); err != nil {
			return fmt.Errorf("warmup model %q: %w", alias, err)
		}
		if prov, ok := slot.emb.(EmbedderRuntimeInfoProvider); ok {
			slot.rtInfo = prov.RuntimeInfo()
		}
		// Reset request counters after warmup.
		slot.requests.Store(0)
		slot.vectors.Store(0)
		slot.errors.Store(0)
		slot.totalNanos.Store(0)
	}
	for _, alias := range s.lmOrdered {
		slot := s.lms[alias]
		var promptID int32
		if bos, ok := slot.pkg.Tokenizer.BOSTokenID(); ok {
			promptID = bos
		}
		if _, _, err := slot.generate(ctx, []int32{promptID}, GenerateOptions{
			MaxNewTokens: 1,
			Temperature:  0,
			Tokenizer:    slot.pkg.Tokenizer,
		}); err != nil {
			return fmt.Errorf("warmup lm %q: %w", alias, err)
		}
		slot.requests.Store(0)
		slot.tokensOut.Store(0)
		slot.errors.Store(0)
		slot.totalNanos.Store(0)
	}
	return nil
}

// Close stops background batch workers and closes all underlying Embedders and LMs.
func (s *EmbedServer) Close() error {
	if s == nil {
		return nil
	}
	var firstErr error
	s.closeOnce.Do(func() {
		s.closed.Store(true)
		for _, alias := range s.ordered {
			slot := s.models[alias]
			if slot.stopCh != nil {
				close(slot.stopCh)
				<-slot.stopped
			}
			if err := slot.emb.Close(); err != nil && firstErr == nil {
				firstErr = err
			}
		}
		for _, alias := range s.lmOrdered {
			slot := s.lms[alias]
			slot.mu.Lock()
			if !slot.closed {
				slot.closed = true
				slot.dropTurboQuantCache()
				slot.pkg.Model.Close()
			}
			slot.mu.Unlock()
		}
		for _, slot := range s.upstreamLMs {
			slot.transport.CloseIdleConnections()
		}
		for _, slot := range s.recurrentMoELMs {
			if err := slot.close(); err != nil && firstErr == nil {
				firstErr = err
			}
		}
		for _, alias := range s.loopedMoEAliases() {
			slot := s.loopedMoELMs[alias]
			if err := slot.close(); err != nil && firstErr == nil {
				firstErr = err
			}
		}
	})
	return firstErr
}

func (slot *embedServerModelSlot) runBatchWorker() {
	defer close(slot.stopped)
	for {
		var first embedBatchWorkItem
		select {
		case <-slot.stopCh:
			slot.drainStopped()
			return
		case first = <-slot.reqCh:
		}

		batch := []embedBatchWorkItem{first}
		totalTexts := len(first.texts)

		if slot.maxBatchWait > 0 && totalTexts < slot.maxBatchSize {
			timer := time.NewTimer(slot.maxBatchWait)
		coalesceWait:
			for totalTexts < slot.maxBatchSize {
				select {
				case <-slot.stopCh:
					timer.Stop()
					for _, item := range batch {
						item.resp <- embedBatchWorkResult{err: fmt.Errorf("embed server stopped")}
					}
					slot.drainStopped()
					return
				case item := <-slot.reqCh:
					batch = append(batch, item)
					totalTexts += len(item.texts)
				case <-timer.C:
					break coalesceWait
				}
			}
			timer.Stop()
		}

	drainImmediate:
		for totalTexts < slot.maxBatchSize {
			select {
			case item := <-slot.reqCh:
				batch = append(batch, item)
				totalTexts += len(item.texts)
			default:
				break drainImmediate
			}
		}

		slot.executeCoalesced(batch)
	}
}

func (slot *embedServerModelSlot) drainStopped() {
	for {
		select {
		case item := <-slot.reqCh:
			item.resp <- embedBatchWorkResult{err: fmt.Errorf("embed server stopped")}
		default:
			return
		}
	}
}

func (slot *embedServerModelSlot) executeCoalesced(batch []embedBatchWorkItem) {
	type roleGroupKey struct {
		role string
	}
	groups := map[roleGroupKey][]embedBatchWorkItem{}
	var order []roleGroupKey
	for _, item := range batch {
		if err := item.ctx.Err(); err != nil {
			item.resp <- embedBatchWorkResult{err: err}
			continue
		}
		k := roleGroupKey{role: item.role}
		if _, ok := groups[k]; !ok {
			order = append(order, k)
		}
		groups[k] = append(groups[k], item)
	}

	for _, k := range order {
		items := groups[k]
		totalTexts := 0
		for _, item := range items {
			totalTexts += len(item.texts)
		}
		flat := make([]string, 0, totalTexts)
		for _, item := range items {
			flat = append(flat, item.texts...)
		}
		vecs, err := slot.embedNative(context.Background(), k.role, flat)
		if err != nil {
			for _, item := range items {
				item.resp <- embedBatchWorkResult{err: err}
			}
			continue
		}
		offset := 0
		for _, item := range items {
			n := len(item.texts)
			sub := vecs[offset : offset+n]
			offset += n
			projected, projErr := applyRequestedOutputDim(sub, item.dim, slot.identity.Dim)
			if projErr != nil {
				item.resp <- embedBatchWorkResult{err: projErr}
				continue
			}
			item.resp <- embedBatchWorkResult{vectors: projected}
		}
	}
}

func applyRequestedOutputDim(vecs [][]float32, reqDim, modelDim int) ([][]float32, error) {
	if reqDim < 0 {
		return nil, fmt.Errorf("dimensions must be non-negative, got %d", reqDim)
	}
	if reqDim == 0 || reqDim == modelDim {
		return vecs, nil
	}
	if reqDim > modelDim {
		return nil, fmt.Errorf("requested dimensions %d exceeds model native dimension %d", reqDim, modelDim)
	}
	out := make([][]float32, len(vecs))
	for i, vec := range vecs {
		p, err := transformRetrievalExportVector(vec, reqDim)
		if err != nil {
			return nil, err
		}
		out[i] = p
	}
	return out, nil
}

func (slot *embedServerModelSlot) embedTexts(ctx context.Context, role string, dim int, texts []string) ([][]float32, error) {
	start := time.Now()
	slot.requests.Add(1)
	if len(texts) == 0 {
		return nil, fmt.Errorf("input must not be empty")
	}

	var vecs [][]float32
	var err error
	if slot.isStatic {
		vecs, err = slot.embedNative(ctx, role, texts)
		if err == nil {
			vecs, err = applyRequestedOutputDim(vecs, dim, slot.identity.Dim)
		}
	} else {
		respCh := make(chan embedBatchWorkResult, 1)
		item := embedBatchWorkItem{
			ctx:   ctx,
			role:  role,
			dim:   dim,
			texts: texts,
			resp:  respCh,
		}
		select {
		case <-slot.stopCh:
			err = fmt.Errorf("embed server stopped")
		case slot.reqCh <- item:
			select {
			case <-slot.stopCh:
				err = fmt.Errorf("embed server stopped")
			case <-ctx.Done():
				err = ctx.Err()
			case res := <-respCh:
				vecs, err = res.vectors, res.err
			}
		case <-ctx.Done():
			err = ctx.Err()
		}
	}

	slot.totalNanos.Add(time.Since(start).Nanoseconds())
	if err != nil {
		slot.errors.Add(1)
		return nil, err
	}
	slot.vectors.Add(int64(len(vecs)))
	return vecs, nil
}

func (slot *embedServerLMSlot) backendName() string {
	return slot.cachedBackendName
}

func (slot *embedServerLMSlot) generate(ctx context.Context, promptIDs []int32, opts GenerateOptions) (GenerateResult, time.Duration, error) {
	if err := ctx.Err(); err != nil {
		return GenerateResult{}, 0, err
	}
	start := time.Now()
	slot.requests.Add(1)

	res, err := slot.runGeneration(ctx, promptIDs, opts)
	elapsed := time.Since(start)
	slot.totalNanos.Add(elapsed.Nanoseconds())
	if err != nil {
		slot.errors.Add(1)
		return GenerateResult{}, elapsed, err
	}
	slot.tokensOut.Add(int64(len(res.GeneratedTokens)))
	return res, elapsed, nil
}

func (slot *embedServerLMSlot) runGeneration(ctx context.Context, promptIDs []int32, opts GenerateOptions) (GenerateResult, error) {
	if q := slot.decode; q != nil && opts.KVCache == nil && (opts.KVCacheMode == "" || opts.KVCacheMode == KVCacheModeDense) && (opts.UseCUDA == nil || !*opts.UseCUDA) {
		select {
		case q.slots <- struct{}{}:
			defer func() { <-q.slots }()
		case <-ctx.Done():
			return GenerateResult{}, ctx.Err()
		}
		slot.mu.RLock()
		defer slot.mu.RUnlock()
		if slot.closed {
			return GenerateResult{}, fmt.Errorf("embed server stopped")
		}
		if err := ctx.Err(); err != nil {
			return GenerateResult{}, err
		}
		return slot.pkg.Model.generateWithStep(promptIDs, opts, func(token int32, cache *DecoderKVCache) ([]float32, error) {
			return q.step(ctx, token, cache)
		})
	}
	slot.mu.Lock()
	defer slot.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return GenerateResult{}, err
	}
	return slot.generateLocked(promptIDs, opts)
}

func (slot *embedServerLMSlot) dropTurboQuantCache() {
	slot.tqCache.Close()
	slot.tqCache = nil
}

// The decoder lock serializes all aliases. Reuse quantization tables and
// device buffers, clearing all sequence lengths before releasing the lock.
// An incompatible request frees the old allocation before reserving a new one.
func (slot *embedServerLMSlot) generateLocked(promptIDs []int32, opts GenerateOptions) (GenerateResult, error) {
	if slot.closed {
		return GenerateResult{}, fmt.Errorf("embed server stopped")
	}
	model := slot.pkg.Model
	if slot.cachedBackendName != "cuda" || opts.KVCacheMode != KVCacheModeTurboQuant ||
		opts.KVCache != nil || (opts.UseCUDA != nil && !*opts.UseCUDA) || len(promptIDs) == 0 {
		slot.dropTurboQuantCache()
		return model.Generate(promptIDs, opts)
	}

	bits := opts.TurboQuantBits
	if bits == 0 {
		bits = 4
	}
	need := len(promptIDs) + opts.maxNewTokens()
	if need <= 0 {
		return GenerateResult{}, fmt.Errorf("TurboQuant request length overflow")
	}
	if c := slot.tqCache; c == nil || c.TurboQuantBits() != bits || c.MaxSeqLen() < need {
		slot.dropTurboQuantCache()
		cache, err := model.NewKVCache(KVCacheModeTurboQuant, bits, need)
		if err != nil {
			return GenerateResult{}, err
		}
		slot.tqCache = cache
	}
	opts.KVCache = slot.tqCache
	result, err := model.Generate(promptIDs, opts)
	// Bound idle packed K/V per model. Tables are fixed by the model geometry.
	const maxIdlePackedBytes = 64 << 20
	if err != nil || slot.tqCache.StorageBytes() > maxIdlePackedBytes {
		slot.dropTurboQuantCache()
	} else {
		slot.tqCache.Reset()
	}
	return result, err
}

// Handler returns the HTTP handler exposing OpenAI, Ollama, info, and health endpoints.
func (s *EmbedServer) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", s.handleHealthz)
	mux.HandleFunc("/v1/models", s.handleOpenAIModels)
	mux.HandleFunc("/v1/info", s.handleInfo)
	mux.HandleFunc("/v1/embeddings", s.handleOpenAIEmbeddings)
	mux.HandleFunc("/v1/completions", s.routeLoopedLMRequest(s.handleOpenAICompletions))
	mux.HandleFunc("/v1/chat/completions", s.routeLoopedLMRequest(s.handleOpenAIChatCompletions))
	if len(s.recurrentMoELMs) != 0 {
		mux.HandleFunc("/v1/score", s.handleRecurrentMoEScore)
		mux.HandleFunc("/v1/reason", s.handleRecurrentMoEReason)
	}
	mux.HandleFunc("/v1/delegate", s.handleDelegate)
	mux.HandleFunc("/v1/factory/decide", s.handleFactoryDecide)
	mux.HandleFunc("/v1/needles", s.handleNeedles)
	mux.HandleFunc("/api/embed", s.handleOllamaEmbed)
	return mux
}

func (s *EmbedServer) resolveSlot(modelName string) (*embedServerModelSlot, error) {
	name := strings.TrimSpace(modelName)
	if name == "" {
		if slot, ok := s.models[s.defaultAlias]; ok {
			return slot, nil
		}
		if len(s.ordered) > 0 {
			return s.models[s.ordered[0]], nil
		}
		return nil, fmt.Errorf("no embedder models loaded")
	}
	if slot, ok := s.models[name]; ok {
		return slot, nil
	}
	// Allow matching by full Hugging Face ModelName or trimmed .mll suffix.
	trimmedExt := strings.TrimSuffix(name, ".mll")
	if slot, ok := s.models[trimmedExt]; ok {
		return slot, nil
	}
	for _, alias := range s.ordered {
		slot := s.models[alias]
		if strings.EqualFold(slot.identity.ModelName, name) {
			return slot, nil
		}
	}
	return nil, fmt.Errorf("unknown model %q; loaded models: %v", name, s.ordered)
}

func (s *EmbedServer) resolveLMSlot(modelName string) (*embedServerLMSlot, error) {
	name := strings.TrimSpace(modelName)
	if name == "" {
		if slot, ok := s.lms[s.defaultAlias]; ok {
			return slot, nil
		}
		if len(s.lmOrdered) > 0 {
			return s.lms[s.lmOrdered[0]], nil
		}
		return nil, fmt.Errorf("no LM models loaded")
	}
	if slot, ok := s.lms[name]; ok {
		return slot, nil
	}
	trimmedExt := strings.TrimSuffix(name, ".mll")
	if slot, ok := s.lms[trimmedExt]; ok {
		return slot, nil
	}
	for _, alias := range s.lmOrdered {
		slot := s.lms[alias]
		if slot.pkg.ModelName != "" && strings.EqualFold(slot.pkg.ModelName, name) {
			return slot, nil
		}
	}
	return nil, fmt.Errorf("unknown LM %q; loaded LMs: %v", name, s.lmNames)
}

func (s *EmbedServer) handleHealthz(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	writeJSONResponse(w, http.StatusOK, map[string]any{
		"status":        "ok",
		"default_model": s.defaultAlias,
		"models":        s.ordered,
		"lms":           s.lmNames,
	})
}

func (s *EmbedServer) handleOpenAIModels(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	type openAIModelObj struct {
		ID      string `json:"id"`
		Object  string `json:"object"`
		Created int64  `json:"created"`
		OwnedBy string `json:"owned_by"`
		Kind    string `json:"kind,omitempty"`
	}
	now := time.Now().Unix()
	data := make([]openAIModelObj, 0, len(s.ordered)+len(s.lmNames))
	for _, alias := range s.ordered {
		data = append(data, openAIModelObj{
			ID:      alias,
			Object:  "model",
			Created: now,
			OwnedBy: "eos",
			Kind:    "embedder",
		})
	}
	lmList := make([]string, 0, len(s.lmNames))
	seenLM := make(map[string]struct{}, len(s.lmNames))
	for _, alias := range s.lmNames {
		if _, dup := seenLM[alias]; dup {
			continue
		}
		seenLM[alias] = struct{}{}
		lmList = append(lmList, alias)
		data = append(data, openAIModelObj{
			ID:      alias,
			Object:  "model",
			Created: now,
			OwnedBy: "eos",
			Kind:    "lm",
		})
	}
	for _, alias := range s.loopedMoEAliases() {
		if _, dup := seenLM[alias]; dup {
			continue
		}
		seenLM[alias] = struct{}{}
		lmList = append(lmList, alias)
		data = append(data, openAIModelObj{
			ID:      alias,
			Object:  "model",
			Created: now,
			OwnedBy: "eos",
			Kind:    "lm",
		})
	}
	writeJSONResponse(w, http.StatusOK, map[string]any{
		"object": "list",
		"data":   data,
		"models": s.ordered,
		"lms":    lmList,
	})
}

func (slot *embedServerModelSlot) currentRuntimeInfo() EmbedderRuntimeInfo {
	if prov, ok := slot.emb.(EmbedderRuntimeInfoProvider); ok {
		return prov.RuntimeInfo()
	}
	return slot.rtInfo
}

func (s *EmbedServer) handleInfo(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	type modelInfoPayload struct {
		Alias         string              `json:"alias"`
		Identity      EmbedderIdentity    `json:"identity"`
		Runtime       EmbedderRuntimeInfo `json:"runtime"`
		Requests      int64               `json:"requests"`
		Vectors       int64               `json:"vectors"`
		Errors        int64               `json:"errors"`
		MeanLatencyMS float64             `json:"mean_latency_ms"`
	}
	type lmInfoPayload struct {
		Alias             string            `json:"alias"`
		ModelName         string            `json:"model_name,omitempty"`
		Architecture      string            `json:"architecture,omitempty"`
		ModelType         string            `json:"model_type,omitempty"`
		WeightFormat      WeightQuantFormat `json:"weight_format,omitempty"`
		VocabSize         int               `json:"vocab_size"`
		HiddenSize        int               `json:"hidden_size"`
		NumHiddenLayers   int               `json:"num_hidden_layers"`
		LogicalLayers     int               `json:"logical_layers"`
		LoopPasses        int               `json:"loop_passes"`
		SlidingWindowSize int               `json:"sliding_window_size"`
		ActiveBackend     string            `json:"active_backend"`
		Requests          int64             `json:"requests"`
		GeneratedTokens   int64             `json:"generated_tokens"`
		Errors            int64             `json:"errors"`
		MeanLatencyMS     float64           `json:"mean_latency_ms"`
		ExpertStorage     string            `json:"expert_storage,omitempty"`
		DecodeBatches     uint64            `json:"decode_batches,omitempty"`
		DecodeRows        uint64            `json:"decode_rows,omitempty"`
		ExpertStats       any               `json:"expert_stats,omitempty"`
	}
	out := make([]modelInfoPayload, 0, len(s.ordered))
	for _, alias := range s.ordered {
		slot := s.models[alias]
		rtInfo := slot.currentRuntimeInfo()
		reqs := slot.requests.Load()
		var meanMS float64
		if reqs > 0 {
			meanMS = float64(slot.totalNanos.Load()) / float64(reqs) / 1e6
		}
		out = append(out, modelInfoPayload{
			Alias:         alias,
			Identity:      slot.identity,
			Runtime:       rtInfo,
			Requests:      reqs,
			Vectors:       slot.vectors.Load(),
			Errors:        slot.errors.Load(),
			MeanLatencyMS: meanMS,
		})
	}
	lmOut := make([]lmInfoPayload, 0, len(s.lmNames))
	for _, alias := range s.lmNames {
		if slot := s.loopedMoELMs[alias]; slot != nil {
			var cfg LoopedMoEConfig
			if slot.model.Decoder != nil {
				cfg = slot.model.Decoder.Config()
			}
			reqs := slot.requests.Load()
			var meanMS float64
			if reqs > 0 {
				meanMS = float64(slot.totalNanos.Load()) / float64(reqs) / 1e6
			}
			info := lmInfoPayload{
				Alias:             alias,
				ModelName:         slot.model.Name,
				Architecture:      string(InferenceClassLoopedHybridMoE),
				ModelType:         cfg.ModelType,
				WeightFormat:      WeightQuantFormat(slot.model.ExpertFormat),
				VocabSize:         cfg.VocabSize,
				HiddenSize:        cfg.HiddenSize,
				NumHiddenLayers:   cfg.numLayers(),
				LogicalLayers:     cfg.TotalLogicalLayers(),
				LoopPasses:        loopedLoopPasses(cfg),
				SlidingWindowSize: cfg.SlidingWindowSize,
				ActiveBackend:     slot.backendName(),
				Requests:          reqs,
				GeneratedTokens:   slot.tokensOut.Load(),
				Errors:            slot.errors.Load(),
				MeanLatencyMS:     meanMS,
				ExpertStorage:     slot.model.ExpertFormat,
			}
			if slot.model.ExpertStats != nil {
				info.ExpertStats = slot.model.ExpertStats()
			}
			lmOut = append(lmOut, info)
			continue
		}
		if binding, ok := s.recurrentMoEProfiles[alias]; ok {
			m := binding.slot.model
			cfg := m.Decoder.cfg
			lmOut = append(lmOut, lmInfoPayload{
				Alias:           alias,
				ModelName:       m.Name,
				Architecture:    string(InferenceClassRecurrentSparseMoE),
				ModelType:       fmt.Sprintf("%s (ttc:%s,samples=%d)", cfg.ModelType, binding.profile.Mode, binding.profile.Samples),
				WeightFormat:    WeightQuantFormat(m.Packing),
				VocabSize:       cfg.VocabSize,
				HiddenSize:      cfg.HiddenSize,
				NumHiddenLayers: cfg.NumLayers,
				LogicalLayers:   cfg.NumLayers,
				ActiveBackend:   m.ActiveBackend,
				ExpertStorage:   m.Storage,
			})
			continue
		}
		if slot := s.recurrentMoELMs[alias]; slot != nil {
			m := slot.model
			cfg := m.Decoder.cfg
			reqs := slot.requests.Load()
			var meanMS float64
			if reqs > 0 {
				meanMS = float64(slot.totalNanos.Load()) / float64(reqs) / 1e6
			}
			info := lmInfoPayload{Alias: alias, ModelName: m.Name, Architecture: string(InferenceClassRecurrentSparseMoE), ModelType: cfg.ModelType,
				WeightFormat: WeightQuantFormat(m.Packing), VocabSize: cfg.VocabSize, HiddenSize: cfg.HiddenSize,
				NumHiddenLayers: cfg.NumLayers, LogicalLayers: cfg.NumLayers, ActiveBackend: m.ActiveBackend,
				Requests: reqs, GeneratedTokens: slot.tokens.Load(), Errors: slot.errors.Load(), MeanLatencyMS: meanMS, ExpertStorage: m.Storage}
			if m.ExpertStats != nil {
				info.ExpertStats = m.ExpertStats()
			}
			lmOut = append(lmOut, info)
			continue
		}
		if slot := s.upstreamLMs[alias]; slot != nil {
			reqs := slot.requests.Load()
			var meanMS float64
			if reqs > 0 {
				meanMS = float64(slot.totalNanos.Load()) / float64(reqs) / 1e6
			}
			lmOut = append(lmOut, lmInfoPayload{Alias: alias, ActiveBackend: upstreamOpenAIBackend,
				Requests: reqs, Errors: slot.errors.Load(), MeanLatencyMS: meanMS})
			continue
		}
		slot := s.lms[alias]
		cfg := slot.pkg.Config
		reqs := slot.requests.Load()
		var meanMS float64
		if reqs > 0 {
			meanMS = float64(slot.totalNanos.Load()) / float64(reqs) / 1e6
		}
		info := lmInfoPayload{
			Alias:             alias,
			ModelName:         slot.pkg.ModelName,
			Architecture:      slot.pkg.Architecture,
			ModelType:         cfg.ModelType,
			WeightFormat:      slot.pkg.WeightFormat,
			VocabSize:         cfg.VocabSize,
			HiddenSize:        cfg.HiddenSize,
			NumHiddenLayers:   cfg.NumHiddenLayers,
			LogicalLayers:     cfg.LogicalLayers(),
			LoopPasses:        cfg.LoopPasses,
			SlidingWindowSize: cfg.SlidingWindowSize,
			ActiveBackend:     slot.backendName(),
			Requests:          reqs,
			GeneratedTokens:   slot.tokensOut.Load(),
			Errors:            slot.errors.Load(),
			MeanLatencyMS:     meanMS,
		}
		if q := slot.decode; q != nil {
			info.DecodeBatches = q.batches.Load()
			info.DecodeRows = q.rows.Load()
		}
		lmOut = append(lmOut, info)
	}
	writeJSONResponse(w, http.StatusOK, map[string]any{
		"schema":        "eos.embed_server_info.v1",
		"default_model": s.defaultAlias,
		"models":        out,
		"lms":           lmOut,
	})
}

func parseEmbedInputJSON(raw json.RawMessage) ([]string, error) {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" {
		return nil, fmt.Errorf("input is required")
	}
	var single string
	if err := json.Unmarshal(raw, &single); err == nil {
		return []string{single}, nil
	}
	var multi []string
	if err := json.Unmarshal(raw, &multi); err == nil {
		if len(multi) == 0 {
			return nil, fmt.Errorf("input array must not be empty")
		}
		return multi, nil
	}
	return nil, fmt.Errorf("input must be a string or array of strings")
}

func normalizeHTTPInputRole(role, inputType string) (string, error) {
	raw := strings.TrimSpace(role)
	if raw == "" {
		raw = strings.TrimSpace(inputType)
	}
	if raw == "" {
		return EmbeddingRoleRaw, nil
	}
	switch strings.ToLower(raw) {
	case "raw":
		return EmbeddingRoleRaw, nil
	case "query", "search_query":
		return EmbeddingRoleQuery, nil
	case "document", "search_document", "passage":
		return EmbeddingRoleDocument, nil
	default:
		return "", fmt.Errorf("unsupported role/input_type %q; want raw, query, or document", raw)
	}
}

func encodeFloat32Base64(vec []float32) string {
	buf := make([]byte, len(vec)*4)
	for i, v := range vec {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
	}
	return base64.StdEncoding.EncodeToString(buf)
}

func estimateTokenCount(texts []string) int {
	total := 0
	for _, t := range texts {
		words := len(strings.Fields(t))
		if words == 0 && len(t) > 0 {
			words = 1
		}
		total += words + 2
	}
	return total
}

func (s *EmbedServer) handleOpenAIEmbeddings(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	if s.closed.Load() {
		writeJSONError(w, http.StatusServiceUnavailable, "server is shutting down")
		return
	}
	var req struct {
		Model          string          `json:"model"`
		Input          json.RawMessage `json:"input"`
		Dimensions     int             `json:"dimensions,omitempty"`
		EncodingFormat string          `json:"encoding_format,omitempty"`
		Role           string          `json:"role,omitempty"`
		InputType      string          `json:"input_type,omitempty"`
	}
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, defaultEmbedServerMaxBodyBytes))
	if err := dec.Decode(&req); err != nil {
		writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("invalid JSON body: %v", err))
		return
	}
	texts, err := parseEmbedInputJSON(req.Input)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	role, err := normalizeHTTPInputRole(req.Role, req.InputType)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	encFmt := strings.ToLower(strings.TrimSpace(req.EncodingFormat))
	if encFmt == "" {
		encFmt = "float"
	}
	if encFmt != "float" && encFmt != "base64" {
		writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("unsupported encoding_format %q; want float or base64", req.EncodingFormat))
		return
	}
	slot, err := s.resolveSlot(req.Model)
	if err != nil {
		writeJSONError(w, http.StatusNotFound, err.Error())
		return
	}

	start := time.Now()
	vecs, err := slot.embedTexts(r.Context(), role, req.Dimensions, texts)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	elapsed := time.Since(start)
	rtInfo := slot.currentRuntimeInfo()

	type datum struct {
		Object    string `json:"object"`
		Index     int    `json:"index"`
		Embedding any    `json:"embedding"`
	}
	data := make([]datum, len(vecs))
	for i, vec := range vecs {
		var val any = vec
		if encFmt == "base64" {
			val = encodeFloat32Base64(vec)
		}
		data[i] = datum{
			Object:    "embedding",
			Index:     i,
			Embedding: val,
		}
	}
	tokens := estimateTokenCount(texts)

	w.Header().Set("X-Eos-Embedding-Space-ID", slot.identity.EmbeddingSpaceID)
	w.Header().Set("X-Eos-Model-Kind", slot.identity.Kind)
	w.Header().Set("X-Eos-Backend", rtInfo.ActiveBackend)
	w.Header().Set("X-Eos-Latency-Ms", strconv.FormatFloat(float64(elapsed.Microseconds())/1000.0, 'f', 3, 64))
	writeJSONResponse(w, http.StatusOK, map[string]any{
		"object": "list",
		"data":   data,
		"model":  slot.alias,
		"usage": map[string]int{
			"prompt_tokens": tokens,
			"total_tokens":  tokens,
		},
	})
}

func (s *EmbedServer) handleOllamaEmbed(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	if s.closed.Load() {
		writeJSONError(w, http.StatusServiceUnavailable, "server is shutting down")
		return
	}
	var req struct {
		Model      string          `json:"model"`
		Input      json.RawMessage `json:"input"`
		Dimensions int             `json:"dimensions,omitempty"`
		Truncate   *bool           `json:"truncate,omitempty"`
		Role       string          `json:"role,omitempty"`
		InputType  string          `json:"input_type,omitempty"`
	}
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, defaultEmbedServerMaxBodyBytes))
	if err := dec.Decode(&req); err != nil {
		writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("invalid JSON body: %v", err))
		return
	}
	texts, err := parseEmbedInputJSON(req.Input)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	role, err := normalizeHTTPInputRole(req.Role, req.InputType)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	slot, err := s.resolveSlot(req.Model)
	if err != nil {
		writeJSONError(w, http.StatusNotFound, err.Error())
		return
	}

	start := time.Now()
	vecs, err := slot.embedTexts(r.Context(), role, req.Dimensions, texts)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	elapsed := time.Since(start)
	rtInfo := slot.currentRuntimeInfo()

	w.Header().Set("X-Eos-Embedding-Space-ID", slot.identity.EmbeddingSpaceID)
	w.Header().Set("X-Eos-Model-Kind", slot.identity.Kind)
	w.Header().Set("X-Eos-Backend", rtInfo.ActiveBackend)
	writeJSONResponse(w, http.StatusOK, map[string]any{
		"model":             slot.alias,
		"embeddings":        vecs,
		"total_duration":    elapsed.Nanoseconds(),
		"load_duration":     int64(0),
		"prompt_eval_count": estimateTokenCount(texts),
	})
}

func parseStopStringsJSON(raw json.RawMessage) ([]string, error) {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" {
		return nil, nil
	}
	var single string
	if err := json.Unmarshal(raw, &single); err == nil {
		if single == "" {
			return nil, nil
		}
		return []string{single}, nil
	}
	var multi []string
	if err := json.Unmarshal(raw, &multi); err == nil {
		return multi, nil
	}
	return nil, fmt.Errorf("stop must be a string or array of strings")
}

type chatCompletionMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

func formatChatPrompt(messages []chatCompletionMessage) string {
	var b strings.Builder
	for _, m := range messages {
		role := strings.TrimSpace(m.Role)
		if role == "" {
			role = "user"
		}
		b.WriteString("<|im_start|>")
		b.WriteString(role)
		b.WriteByte('\n')
		b.WriteString(m.Content)
		b.WriteString("<|im_end|>\n")
	}
	b.WriteString("<|im_start|>assistant\n")
	return b.String()
}

func completionPromptText(tok *HFBPETokenizer, prompt, suffix string) (string, bool) {
	if suffix != "" && !strings.Contains(prompt, "<|fim_middle|>") {
		_, hasPrefix := tok.TokenID("<|fim_prefix|>")
		_, hasSuffix := tok.TokenID("<|fim_suffix|>")
		_, hasMiddle := tok.TokenID("<|fim_middle|>")
		if hasPrefix && hasSuffix && hasMiddle {
			return "<|fim_prefix|>" + prompt + "<|fim_suffix|>" + suffix + "<|fim_middle|>", true
		}
	}
	return prompt, false
}

func encodeCompletionPrompt(tok *HFBPETokenizer, prompt, suffix string) []int32 {
	text, _ := completionPromptText(tok, prompt, suffix)
	return tok.Encode(text)
}

func openAIFinishReason(stopReason string) string {
	switch stopReason {
	case "max_tokens", "max_seq_len":
		return "length"
	default:
		return "stop"
	}
}

func setLMResponseHeaders(w http.ResponseWriter, backend string, elapsed time.Duration, genTokens int) {
	w.Header().Set("X-Eos-Model-Kind", ModelKindPretrainedLM)
	w.Header().Set("X-Eos-Backend", backend)
	w.Header().Set("X-Eos-Latency-Ms", strconv.FormatFloat(float64(elapsed.Microseconds())/1000.0, 'f', 3, 64))
	var tokPerSec float64
	if secs := elapsed.Seconds(); secs > 0 && genTokens > 0 {
		tokPerSec = float64(genTokens) / secs
	}
	w.Header().Set("X-Eos-Tokens-Per-Sec", strconv.FormatFloat(tokPerSec, 'f', 2, 64))
}

func (s *EmbedServer) handleOpenAICompletions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	if s.closed.Load() {
		writeJSONError(w, http.StatusServiceUnavailable, "server is shutting down")
		return
	}
	var req struct {
		Model             string          `json:"model"`
		Prompt            string          `json:"prompt"`
		Suffix            string          `json:"suffix,omitempty"`
		MaxTokens         int             `json:"max_tokens,omitempty"`
		Temperature       float64         `json:"temperature,omitempty"`
		TopK              int             `json:"top_k,omitempty"`
		TopP              float64         `json:"top_p,omitempty"`
		Seed              int64           `json:"seed,omitempty"`
		Stop              json.RawMessage `json:"stop,omitempty"`
		Lang              string          `json:"lang,omitempty"`
		ASTLookahead      int             `json:"ast_lookahead,omitempty"`
		StopOnValidMiddle bool            `json:"stop_on_valid_middle,omitempty"`
		KVMode            string          `json:"kv_mode,omitempty"`
		KVBits            int             `json:"kv_bits,omitempty"`
	}
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, defaultEmbedServerMaxBodyBytes))
	if err := dec.Decode(&req); err != nil {
		writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("invalid JSON body: %v", err))
		return
	}
	if req.Prompt == "" {
		writeJSONError(w, http.StatusBadRequest, "prompt is required")
		return
	}
	kvMode, err := ParseKVCacheMode(req.KVMode)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	stops, err := parseStopStringsJSON(req.Stop)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	if lslot := s.resolveLoopedMoESlot(req.Model); lslot != nil {
		s.writeLoopedMoECompletion(w, r, lslot.alias, lslot, loopedCompletionParams{
			Chat:        false,
			PromptIDs:   encodeCompletionPrompt(lslot.model.Tokenizer, req.Prompt, req.Suffix),
			MaxTokens:   req.MaxTokens,
			Temperature: req.Temperature,
			TopK:        req.TopK,
			TopP:        req.TopP,
			Seed:        req.Seed,
			StopStrings: stops,
		})
		return
	}
	slot, err := s.resolveLMSlot(req.Model)
	if err != nil {
		writeJSONError(w, http.StatusNotFound, err.Error())
		return
	}

	promptIDs := encodeCompletionPrompt(slot.pkg.Tokenizer, req.Prompt, req.Suffix)
	if len(promptIDs) == 0 {
		writeJSONError(w, http.StatusBadRequest, "encoded prompt produced zero tokens")
		return
	}

	var astDec *ASTGuidedDecoder
	var astHook ASTDecodeHook
	if strings.TrimSpace(req.Lang) != "" {
		astDec, err = NewASTGuidedDecoder(ASTGuidedDecoderConfig{
			Language:          req.Lang,
			Prefix:            req.Prompt,
			Suffix:            req.Suffix,
			StopOnValidMiddle: req.StopOnValidMiddle,
		})
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		defer astDec.Close()
		astHook = astDec
	}

	res, elapsed, err := slot.generate(r.Context(), promptIDs, GenerateOptions{
		MaxNewTokens:     req.MaxTokens,
		Temperature:      req.Temperature,
		TopK:             req.TopK,
		TopP:             req.TopP,
		Seed:             req.Seed,
		StopStrings:      stops,
		Tokenizer:        slot.pkg.Tokenizer,
		KVCacheMode:      kvMode,
		TurboQuantBits:   req.KVBits,
		ASTHook:          astHook,
		ASTLookaheadTopK: req.ASTLookahead,
	})
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}

	setLMResponseHeaders(w, slot.backendName(), elapsed, len(res.GeneratedTokens))
	if astDec != nil {
		astValid := false
		if res.ASTDecision != nil {
			astValid = res.ASTDecision.SyntaxValid
		} else {
			astValid = astDec.Observe(res.GeneratedTokens, res.GeneratedText).SyntaxValid
		}
		w.Header().Set("X-Eos-Ast-Valid", strconv.FormatBool(astValid))
	}

	promptTokens := len(res.PromptTokens)
	completionTokens := len(res.GeneratedTokens)
	writeJSONResponse(w, http.StatusOK, map[string]any{
		"id":      fmt.Sprintf("cmpl-%d", s.reqSeq.Add(1)),
		"object":  "text_completion",
		"created": time.Now().Unix(),
		"model":   slot.alias,
		"choices": []map[string]any{
			{
				"text":          res.GeneratedText,
				"index":         0,
				"logprobs":      nil,
				"finish_reason": openAIFinishReason(res.StopReason),
			},
		},
		"usage": map[string]int{
			"prompt_tokens":     promptTokens,
			"completion_tokens": completionTokens,
			"total_tokens":      promptTokens + completionTokens,
		},
		"stop_reason":  res.StopReason,
		"ast_decision": res.ASTDecision,
	})
}

func (s *EmbedServer) handleOpenAIChatCompletions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	if s.closed.Load() {
		writeJSONError(w, http.StatusServiceUnavailable, "server is shutting down")
		return
	}
	var req struct {
		Model       string                  `json:"model"`
		Messages    []chatCompletionMessage `json:"messages"`
		MaxTokens   int                     `json:"max_tokens,omitempty"`
		Temperature float64                 `json:"temperature,omitempty"`
		TopK        int                     `json:"top_k,omitempty"`
		TopP        float64                 `json:"top_p,omitempty"`
		Seed        int64                   `json:"seed,omitempty"`
		Stop        json.RawMessage         `json:"stop,omitempty"`
		Stream      bool                    `json:"stream,omitempty"`
		KVMode      string                  `json:"kv_mode,omitempty"`
		KVBits      int                     `json:"kv_bits,omitempty"`
	}
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, defaultEmbedServerMaxBodyBytes))
	if err := dec.Decode(&req); err != nil {
		writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("invalid JSON body: %v", err))
		return
	}
	if len(req.Messages) == 0 {
		writeJSONError(w, http.StatusBadRequest, "messages must not be empty")
		return
	}
	kvMode, err := ParseKVCacheMode(req.KVMode)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	stops, err := parseStopStringsJSON(req.Stop)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	stops = append(stops, "<|im_end|>")
	if lslot := s.resolveLoopedMoESlot(req.Model); lslot != nil {
		s.writeLoopedMoECompletion(w, r, lslot.alias, lslot, loopedCompletionParams{
			Chat:        true,
			PromptIDs:   lslot.model.Tokenizer.Encode(formatChatPrompt(req.Messages)),
			MaxTokens:   req.MaxTokens,
			Temperature: req.Temperature,
			TopK:        req.TopK,
			TopP:        req.TopP,
			Seed:        req.Seed,
			StopStrings: stops,
			Stream:      req.Stream,
		})
		return
	}
	slot, err := s.resolveLMSlot(req.Model)
	if err != nil {
		writeJSONError(w, http.StatusNotFound, err.Error())
		return
	}

	promptText := formatChatPrompt(req.Messages)
	promptIDs := slot.pkg.Tokenizer.Encode(promptText)
	if len(promptIDs) == 0 {
		writeJSONError(w, http.StatusBadRequest, "encoded chat messages produced zero tokens")
		return
	}

	res, elapsed, err := slot.generate(r.Context(), promptIDs, GenerateOptions{
		MaxNewTokens:   req.MaxTokens,
		Temperature:    req.Temperature,
		TopK:           req.TopK,
		TopP:           req.TopP,
		Seed:           req.Seed,
		StopStrings:    stops,
		Tokenizer:      slot.pkg.Tokenizer,
		KVCacheMode:    kvMode,
		TurboQuantBits: req.KVBits,
	})
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}

	setLMResponseHeaders(w, slot.backendName(), elapsed, len(res.GeneratedTokens))
	chatID := fmt.Sprintf("chatcmpl-%d", s.reqSeq.Add(1))
	created := time.Now().Unix()
	finishReason := openAIFinishReason(res.StopReason)
	promptTokens := len(res.PromptTokens)
	completionTokens := len(res.GeneratedTokens)

	if !req.Stream {
		writeJSONResponse(w, http.StatusOK, map[string]any{
			"id":      chatID,
			"object":  "chat.completion",
			"created": created,
			"model":   slot.alias,
			"choices": []map[string]any{
				{
					"index": 0,
					"message": map[string]string{
						"role":    "assistant",
						"content": res.GeneratedText,
					},
					"finish_reason": finishReason,
				},
			},
			"usage": map[string]int{
				"prompt_tokens":     promptTokens,
				"completion_tokens": completionTokens,
				"total_tokens":      promptTokens + completionTokens,
			},
		})
		return
	}

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)

	flusher, _ := w.(http.Flusher)
	buf := new(bytes.Buffer)
	writeSSEChatChunk(w, flusher, buf, chatID, created, slot.alias, sseChatDelta{Role: "assistant", Content: ""}, nil, nil)
	emitted := ""
	pendingStart := 0
	for i := range res.GeneratedTokens {
		decoded := slot.pkg.Tokenizer.Decode(res.GeneratedTokens[pendingStart : i+1])
		if len(decoded) > len(res.GeneratedText) && strings.HasPrefix(decoded, res.GeneratedText) {
			decoded = res.GeneratedText
		}
		if !utf8.ValidString(decoded) {
			continue
		}
		pendingStart = i + 1
		if decoded == "" || len(decoded) < len(emitted) || !strings.HasPrefix(decoded, emitted) {
			continue
		}
		delta := decoded[len(emitted):]
		if delta == "" {
			continue
		}
		emitted = decoded
		writeSSEChatChunk(w, flusher, buf, chatID, created, slot.alias, sseChatDelta{Content: delta}, nil, nil)
	}
	if len(res.GeneratedText) > len(emitted) && strings.HasPrefix(res.GeneratedText, emitted) {
		writeSSEChatChunk(w, flusher, buf, chatID, created, slot.alias, sseChatDelta{Content: res.GeneratedText[len(emitted):]}, nil, nil)
	}
	usage := &sseChatUsage{PromptTokens: promptTokens, CompletionTokens: completionTokens, TotalTokens: promptTokens + completionTokens}
	writeSSEChatChunk(w, flusher, buf, chatID, created, slot.alias, sseChatDelta{}, &finishReason, usage)
	_, _ = io.WriteString(w, "data: [DONE]\n\n")
	if flusher != nil {
		flusher.Flush()
	}
}

func (s *EmbedServer) handleDelegate(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	if s.closed.Load() {
		writeJSONError(w, http.StatusServiceUnavailable, "server is shutting down")
		return
	}
	if s.delegate == nil {
		writeJSONError(w, http.StatusNotImplemented, "delegate engine is not configured")
		return
	}
	var req DelegateRequest
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, defaultEmbedServerMaxBodyBytes))
	if err := dec.Decode(&req); err != nil {
		writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("invalid JSON body: %v", err))
		return
	}
	resp, err := s.delegate.Delegate(r.Context(), req)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	w.Header().Set("X-Eos-Delegate-Status", resp.Status)
	w.Header().Set("X-Eos-Latency-Ms", strconv.FormatFloat(resp.LatencyMs, 'f', 3, 64))
	writeJSONResponse(w, http.StatusOK, resp)
}

func (s *EmbedServer) handleFactoryDecide(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	if s.closed.Load() {
		writeJSONError(w, http.StatusServiceUnavailable, "server is shutting down")
		return
	}
	if s.factory == nil {
		writeJSONError(w, http.StatusNotImplemented, "factory gateway is not configured")
		return
	}
	var req FactoryDecideRequest
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, defaultEmbedServerMaxBodyBytes))
	if err := dec.Decode(&req); err != nil {
		writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("invalid JSON body: %v", err))
		return
	}
	resp, err := s.factory.Decide(r.Context(), req)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	w.Header().Set("X-Arbiter-Action", resp.Action)
	if resp.Rule != "" {
		w.Header().Set("X-Arbiter-Rule", resp.Rule)
	}
	w.Header().Set("X-Eos-Latency-Ms", strconv.FormatFloat(resp.LatencyMs, 'f', 3, 64))
	writeJSONResponse(w, http.StatusOK, resp)
}

func (s *EmbedServer) handleNeedles(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	if s.closed.Load() {
		writeJSONError(w, http.StatusServiceUnavailable, "server is shutting down")
		return
	}
	entries := []NeedleIndexEntry{}
	if s.delegate != nil && s.delegate.Registry() != nil {
		reg := s.delegate.Registry()
		reg.mu.RLock()
		if len(reg.Entries) > 0 {
			entries = make([]NeedleIndexEntry, len(reg.Entries))
			copy(entries, reg.Entries)
		}
		reg.mu.RUnlock()
	}
	writeJSONResponse(w, http.StatusOK, map[string]any{
		"count":   len(entries),
		"entries": entries,
	})
}

func writeJSONResponse(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}

func writeJSONError(w http.ResponseWriter, status int, message string) {
	writeJSONResponse(w, status, map[string]any{
		"error": map[string]any{
			"message": message,
			"type":    "invalid_request_error",
			"code":    status,
		},
	})
}
