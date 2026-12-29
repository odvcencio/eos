package eosruntime

import (
	"errors"
	"fmt"
	"io/fs"
	"slices"
	"strings"
	"sync"
	"sync/atomic"

	"m31labs.dev/eos/runtime/backend"
)

type RecurrentMoETextOptions struct {
	MoE              RecurrentMoEMoEOptions
	TensorPrefix     string
	DenseFormat      WeightQuantFormat
	LayerLoaded      func(layer int)
	VocabHead        RecurrentMoEVocabHead
	PrefillBlockSize int
	DeltaNetPrefill  backend.DeltaNetPrefillExecutor
	ResidualPrefill  backend.ResidualMixExecutor
	IndexedPrefill   backend.IndexedAttentionExecutor
	DenseDecode      backend.DeltaNetDecodeExecutor
	RoutedDecode     backend.RecurrentMoERoutedDecodeExecutor
	ResidentPrefill  bool
	DeviceReadout    bool
	// PrefetchPLE can stage independent embedding reads before prompt or decode work.
	PrefetchPLE func([]RecurrentMoETensorRow) error
	// PreparedPLERead reads local embedding rows concurrently when the tables
	// are already prepared. A cache miss falls back to the regular reader.
	PreparedPLERead RecurrentMoETensorReader
	// PreparedPLEBatchRead reads multiple prepared local embedding rows in one
	// batched asynchronous I/O pass (e.g. Linux io_uring).
	PreparedPLEBatchRead RecurrentMoETensorBatchReader
	// EmbeddingCacheBytes bounds the host cache of immutable token and PLE rows.
	EmbeddingCacheBytes int
	// DraftRead enables speculation with a local-only embedding reader.
	DraftRead      RecurrentMoETensorReader
	MTPDraftTokens int
	// ResidentMaxContext optionally extends dense GPU-resident attention capacity
	// beyond IndexerBudget (up to 12288 tokens) so long agentic tool-calling prompts
	// stay on the GPU resident path without falling back to CPU prefill.
	ResidentMaxContext int
}

// RecurrentMoEVocabHead is an optional device projection with caller-owned lifetime.
type RecurrentMoEVocabHead interface {
	LoadQ4VocabHead(rows, cols int, codes []byte, scales []float32) error
	ForwardVocabHead(logits, input []float32) error
}

type recurrentMoEGreedyVocabHead interface {
	ForwardGreedyVocabHead(input []float32) (int32, error)
}

type recurrentMoETextLayer struct {
	linear          *RecurrentMoELinearLayer
	attention       *recurrentMoEAttention
	ple             *recurrentMoEPLE
	attnMix, moeMix recurrentMoEResidual
	moe             *RecurrentMoEMoE
}

type recurrentMoETextLayerState struct {
	linear    *RecurrentMoELinearState
	attention recurrentMoEAttentionState
	ple       recurrentMoEPLEState
}

// RecurrentMoETextModel is the text decoder and language head. Mutating sequence
// state is independent of the shared dense weights and routed expert pages.
type RecurrentMoETextModel struct {
	cfg                RecurrentMoETextConfig
	read               RecurrentMoETensorReader
	tensorPrefix       string
	hasPrefix          bool
	layers             []recurrentMoETextLayer
	mixer              recurrentMoEResidual
	head               *LinearWeight
	vocabHead          RecurrentMoEVocabHead
	evidence           *recurrentMoEEvidenceAdapter
	prefillBlockSize   int
	deltaNetPrefill    backend.DeltaNetPrefillExecutor
	residualPrefill    backend.ResidualMixExecutor
	indexedPrefill     backend.IndexedAttentionExecutor
	denseDecode        backend.DeltaNetDecodeExecutor
	routedDecode       backend.RecurrentMoERoutedDecodeExecutor
	residentPrefill    bool
	deviceReadout      bool
	prefetchPLE        func([]RecurrentMoETensorRow) error
	preparedPLERead    RecurrentMoETensorReader
	preparedPLEBatch   RecurrentMoETensorBatchReader
	draftRead          RecurrentMoETensorReader
	mtpDraftTokens     int
	dflashSelector     *RecurrentMoEDFlashSelector
	dflashBlockSize    int
	dflashMaskTokenID  int32
	dflashAdaptive     bool
	dflashPromptLookup bool
	dflashTree         string
	batchDFlash        bool
	dflashMaskOnce     sync.Once
	dflashMaskEmb      []float32
	dflashMaskErr      error
	residentMaxContext int
	pagedBatchLimit    atomic.Int32 // server budget for both scheduled and directly forked states
	batch              *recurrentMoEBatchScheduler
}

// SetDFlash attaches a loaded DFlash2 candidate selector and block configuration
// to the model so greedy resident decode uses DFlash2 block speculation.
func (m *RecurrentMoETextModel) SetDFlash(sel *RecurrentMoEDFlashSelector, blockSize int, maskTokenID int32) {
	if m == nil {
		return
	}
	m.dflashSelector = sel
	m.dflashBlockSize = blockSize
	m.dflashMaskTokenID = maskTokenID
	m.dflashPromptLookup = true
}

// SetDFlashAdaptive enables or disables online EMA block-width adaptation and
// selector confidence early-trimming during DFlash2 generation.
func (m *RecurrentMoETextModel) SetDFlashAdaptive(enabled bool) {
	if m == nil {
		return
	}
	m.dflashAdaptive = enabled
}

// SetDFlashPromptLookup enables or disables hybrid prompt-lookup bypass (>= 4 tokens)
// ahead of DFlash2 drafting.
func (m *RecurrentMoETextModel) SetDFlashPromptLookup(enabled bool) {
	if m == nil {
		return
	}
	m.dflashPromptLookup = enabled
}

// SetDFlashTree configures speculative tree verification mode ("off", "auto", or "1fork").
func (m *RecurrentMoETextModel) SetDFlashTree(mode string) {
	if m == nil {
		return
	}
	m.dflashTree = strings.ToLower(strings.TrimSpace(mode))
}

// SetBatchDFlash enables or disables DFlash2 speculation across concurrent scheduler requests.
func (m *RecurrentMoETextModel) SetBatchDFlash(enabled bool) {
	if m == nil {
		return
	}
	m.batchDFlash = enabled
}

func (m *RecurrentMoETextModel) supportsGPUSparseIndexer() bool {
	if s, ok := m.indexedPrefill.(backend.RecurrentMoESparseIndexerExecutor); ok && s.SupportsSparseIndexer() {
		return true
	}
	if s, ok := m.routedDecode.(backend.RecurrentMoESparseIndexerExecutor); ok && s.SupportsSparseIndexer() {
		return true
	}
	return false
}

func (m *RecurrentMoETextModel) gpuKVFormat() backend.RecurrentMoEKVFormat {
	if f, ok := m.indexedPrefill.(backend.RecurrentMoEKVFormatExecutor); ok {
		if kv := f.KVFormat(); kv != "" {
			return kv
		}
	}
	if f, ok := m.routedDecode.(backend.RecurrentMoEKVFormatExecutor); ok {
		if kv := f.KVFormat(); kv != "" {
			return kv
		}
	}
	return backend.RecurrentMoEKVFP16
}

func (m *RecurrentMoETextModel) residentAttentionLimit(a *recurrentMoEAttention) int {
	base := a.budget + a.block - 1
	if m.residentMaxContext > base {
		capLimit := 12288
		if m.supportsGPUSparseIndexer() {
			capLimit = m.cfg.MaxPositions
		}
		return min(m.residentMaxContext, capLimit)
	}
	return base
}

func (m *RecurrentMoETextModel) residentMaxVisibleLimit() int {
	limit := m.cfg.IndexerBudget
	if m.residentMaxContext > limit {
		capLimit := 12288
		if m.supportsGPUSparseIndexer() {
			capLimit = m.cfg.MaxPositions
		}
		limit = min(m.residentMaxContext, capLimit)
	}
	return limit
}

func (m *RecurrentMoETextModel) batchExecutor() backend.RecurrentMoEBatchExecutor {
	if !m.residentPrefill || !m.deviceReadout {
		return nil
	}
	if exec, ok := m.routedDecode.(backend.RecurrentMoEBatchExecutor); ok {
		return exec
	}
	if exec, ok := m.denseDecode.(backend.RecurrentMoEBatchExecutor); ok {
		return exec
	}
	return nil
}

// Parallel reasoning and delegate requests can bypass the serving scheduler.
// Apply the same paged state budget before allocating any branches.
func (m *RecurrentMoETextModel) parallelBatchLimit(exec backend.RecurrentMoEBatchExecutor) int {
	if exec == nil {
		return 1
	}
	limit := exec.MaxResidentBatch()
	if budget := int(m.pagedBatchLimit.Load()); budget > 0 {
		limit = min(limit, budget)
	}
	return limit
}

type recurrentMoEFP16StateSetter interface {
	SetFP16State(kv, delta bool)
}

// SetFP16State configures IEEE FP16 storage for KV caches and/or DeltaNet
// recurrent states on the underlying resident GPU backend, when supported.
func (m *RecurrentMoETextModel) SetFP16State(kv, delta bool) {
	if m == nil {
		return
	}
	if s, ok := m.routedDecode.(recurrentMoEFP16StateSetter); ok {
		s.SetFP16State(kv, delta)
		return
	}
	if s, ok := m.denseDecode.(recurrentMoEFP16StateSetter); ok {
		s.SetFP16State(kv, delta)
	}
}

// SetKVFormat selects the KV cache storage format (fp32, fp16, q8, or q4) on
// the underlying resident GPU backend, when supported.
func (m *RecurrentMoETextModel) SetKVFormat(format backend.RecurrentMoEKVFormat) error {
	if m == nil {
		return nil
	}
	if s, ok := m.routedDecode.(backend.RecurrentMoEKVFormatExecutor); ok {
		return s.SetKVFormat(format)
	}
	if s, ok := m.indexedPrefill.(backend.RecurrentMoEKVFormatExecutor); ok {
		return s.SetKVFormat(format)
	}
	return fmt.Errorf("active RecurrentMoE backend does not support configurable KV format %q", format)
}

// KVFormat returns the active GPU KV cache format.
func (m *RecurrentMoETextModel) KVFormat() backend.RecurrentMoEKVFormat {
	if m == nil {
		return backend.RecurrentMoEKVFP32
	}
	return m.gpuKVFormat()
}

// SupportsSparseIndexer reports whether the active GPU backend executes RecurrentMoE's
// learned block-sparse indexer natively on device.
func (m *RecurrentMoETextModel) SupportsSparseIndexer() bool {
	if m == nil {
		return false
	}
	return m.supportsGPUSparseIndexer()
}

// MaxResidentContext returns the maximum context length supported by the active
// resident GPU attention path.
func (m *RecurrentMoETextModel) MaxResidentContext() int {
	if m == nil {
		return 0
	}
	return m.residentMaxAttnLimit()
}

type RecurrentMoETextState struct {
	model     *RecurrentMoETextModel
	layers    []recurrentMoETextLayerState
	position  int
	failed    bool
	draftPre  *recurrentMoEDraftPrefetch
	streams   []float32
	mixed     []float32
	update    []float32
	injection []float32
	rotary    []float32
	pleRows   []RecurrentMoETensorRow
}

func NewRecurrentMoETextModel(cfg RecurrentMoETextConfig, read RecurrentMoETensorReader, opts RecurrentMoETextOptions) (*RecurrentMoETextModel, error) {
	if read == nil || cfg.HiddenSize <= 0 || cfg.ResidualStreams <= 0 || cfg.ResidualRank <= 0 || cfg.RMSNormEpsilon <= 0 ||
		cfg.NumLayers <= 0 || len(cfg.LayerTypes) != cfg.NumLayers || cfg.VocabSize <= 0 || cfg.EndToken < 0 || cfg.EndToken >= cfg.VocabSize || cfg.MaxPositions <= 0 {
		return nil, fmt.Errorf("invalid RecurrentMoE text model geometry")
	}
	for _, layer := range cfg.PLELayers {
		if layer < 1 || layer > cfg.NumLayers || cfg.LayerTypes[layer-1] != "linear_attention" {
			return nil, fmt.Errorf("invalid RecurrentMoE PLE layer %d", layer)
		}
	}
	dense, err := ParseWeightQuantFormat(string(opts.DenseFormat))
	if err != nil {
		return nil, err
	}
	if opts.PrefillBlockSize < 0 || opts.PrefillBlockSize > backend.MaxResidentExpertPrefillBlock {
		return nil, fmt.Errorf("invalid RecurrentMoE prefill block size %d", opts.PrefillBlockSize)
	}
	if opts.EmbeddingCacheBytes < 0 {
		return nil, fmt.Errorf("invalid RecurrentMoE embedding cache size")
	}
	if opts.ResidentPrefill && opts.EmbeddingCacheBytes == 0 {
		opts.EmbeddingCacheBytes = 64 << 20
	}
	if opts.EmbeddingCacheBytes > 0 {
		store := newRecurrentMoEEmbeddingCacheStore(opts.EmbeddingCacheBytes)
		read = store.wrap(read)
		opts.PrefetchPLE = store.wrapPrefetch(opts.PrefetchPLE)
		opts.DraftRead = store.wrap(opts.DraftRead)
		opts.PreparedPLERead = store.wrap(opts.PreparedPLERead)
		opts.PreparedPLEBatchRead = store.wrapBatch(opts.PreparedPLEBatchRead)
	}
	if opts.PrefillBlockSize > 1 {
		if _, ok := opts.MoE.Resident.(backend.ResidentExpertBlockExecutor); !ok {
			return nil, fmt.Errorf("RecurrentMoE block prefill requires a resident expert block executor")
		}
	}
	if (opts.DeltaNetPrefill != nil || opts.ResidualPrefill != nil || opts.IndexedPrefill != nil) &&
		(opts.PrefillBlockSize < 2 || dense != WeightFormatQ4) {
		return nil, fmt.Errorf("device dense prefill requires block prefill and Q4 dense weights")
	}
	if opts.DenseDecode != nil && (opts.DeltaNetPrefill == nil || opts.ResidualPrefill == nil || opts.IndexedPrefill == nil) {
		return nil, fmt.Errorf("device dense decode requires all device dense prefill stages")
	}
	if opts.RoutedDecode != nil {
		if opts.DenseDecode == nil || (!opts.MoE.SharedBF16 && opts.MoE.SharedFormat == "") {
			return nil, fmt.Errorf("resident routed decode requires device dense decode and resident BF16 shared experts")
		}
		opts.MoE.routerDecodeBF16 = true
	}
	if opts.ResidentPrefill && opts.RoutedDecode == nil {
		return nil, fmt.Errorf("resident prefill requires resident routed decode")
	}
	if opts.DeviceReadout && (opts.RoutedDecode == nil || opts.VocabHead == nil) {
		return nil, fmt.Errorf("device greedy readout requires resident routed decode and vocabulary weights")
	}
	if opts.MTPDraftTokens < 0 || opts.MTPDraftTokens > backend.RecurrentMoEMaxDraftTokens ||
		(opts.MTPDraftTokens > 0 && (!opts.ResidentPrefill || !opts.DeviceReadout || opts.DraftRead == nil)) {
		return nil, fmt.Errorf("MTP requires resident prefill, greedy device readout, and a local draft reader")
	}
	tensorPrefix := ResolveRecurrentMoETensorPrefix(read, opts.TensorPrefix)
	opts.MoE.TensorPrefix = tensorPrefix
	m := &RecurrentMoETextModel{cfg: cfg, read: read, tensorPrefix: tensorPrefix, hasPrefix: true, layers: make([]recurrentMoETextLayer, cfg.NumLayers),
		prefillBlockSize: opts.PrefillBlockSize, deltaNetPrefill: opts.DeltaNetPrefill, residualPrefill: opts.ResidualPrefill,
		indexedPrefill: opts.IndexedPrefill, denseDecode: opts.DenseDecode, routedDecode: opts.RoutedDecode,
		residentPrefill: opts.ResidentPrefill, prefetchPLE: opts.PrefetchPLE, preparedPLERead: opts.PreparedPLERead,
		preparedPLEBatch: opts.PreparedPLEBatchRead, draftRead: opts.DraftRead, mtpDraftTokens: opts.MTPDraftTokens,
		residentMaxContext: opts.ResidentMaxContext}
	for i, kind := range cfg.LayerTypes {
		layer := &m.layers[i]
		prefix := fmt.Sprintf("%slayers.%d.", tensorPrefix, i)
		switch kind {
		case "linear_attention":
			layer.linear, err = newRecurrentMoELinearLayer(cfg, i, read, opts.MoE, dense)
		case "full_attention", "indexed_attention":
			layer.attention, err = newRecurrentMoEAttention(cfg, read, prefix+"self_attn.", dense)
			if err == nil {
				layer.attnMix, err = newRecurrentMoEResidual(cfg, read, prefix+"attn_hyper_connection.", true, dense)
			}
			if err == nil {
				layer.moeMix, err = newRecurrentMoEResidual(cfg, read, prefix+"mlp_hyper_connection.", true, dense)
			}
			if err == nil {
				layer.moe, err = NewRecurrentMoEMoE(cfg, i, read, opts.MoE)
			}
		default:
			err = fmt.Errorf("unsupported RecurrentMoE layer type %q", kind)
		}
		if err != nil {
			return nil, fmt.Errorf("initialize RecurrentMoE layer %d: %w", i, err)
		}
		if layer.linear != nil && m.deltaNetPrefill != nil {
			if err := layer.linear.attention.loadPrefill(m.deltaNetPrefill, i); err != nil {
				return nil, fmt.Errorf("initialize RecurrentMoE DeltaNet prefill layer %d: %w", i, err)
			}
		}
		if m.residualPrefill != nil {
			attnMix, mlpMix := layer.attnMix, layer.moeMix
			if layer.linear != nil {
				attnMix, mlpMix = layer.linear.attnMix, layer.linear.moeMix
			}
			if err := attnMix.loadPrefill(m.residualPrefill, i, false); err != nil {
				return nil, fmt.Errorf("initialize RecurrentMoE attention residual mixer %d: %w", i, err)
			}
			if err := mlpMix.loadPrefill(m.residualPrefill, i, true); err != nil {
				return nil, fmt.Errorf("initialize RecurrentMoE MLP residual mixer %d: %w", i, err)
			}
		}
		if layer.attention != nil && m.indexedPrefill != nil {
			if err := layer.attention.loadPrefillWithMaxVisible(m.indexedPrefill, i, m.residentAttentionLimit(layer.attention)); err != nil {
				return nil, fmt.Errorf("initialize RecurrentMoE indexed attention prefill layer %d: %w", i, err)
			}
		}
		if slices.Contains(cfg.PLELayers, i+1) {
			layer.ple, err = newRecurrentMoEPLE(cfg, read, prefix+"ple.", dense)
			if err != nil {
				return nil, fmt.Errorf("initialize RecurrentMoE layer %d PLE: %w", i, err)
			}
			if m.routedDecode != nil {
				if err := layer.ple.loadDecode(m.routedDecode, i); err != nil {
					return nil, fmt.Errorf("initialize RecurrentMoE layer %d device PLE: %w", i, err)
				}
			}
		}
		if opts.LayerLoaded != nil {
			opts.LayerLoaded(i)
		}
	}
	m.mixer, err = newRecurrentMoEResidual(cfg, read, tensorPrefix+"hyper_connection_mixer.", false, dense)
	if err != nil {
		return nil, err
	}
	head := "lm_head.weight"
	if cfg.TieEmbeddings {
		head = tensorPrefix + "embed_tokens.weight"
	}
	weight, err := recurrentMoEMatrixFormat(read, head, nil, cfg.VocabSize, cfg.HiddenSize, dense)
	if err != nil {
		return m, err
	}
	if opts.VocabHead == nil {
		m.head = weight
		return m, nil
	}
	if weight.Format != WeightFormatQ4 || weight.GroupSize != RecurrentMoEQ4GroupSize {
		return nil, fmt.Errorf("device vocabulary projection requires a group-64 Q4 head")
	}
	if err := opts.VocabHead.LoadQ4VocabHead(weight.Rows, weight.Cols, weight.Q4, weight.Scales); err != nil {
		return nil, fmt.Errorf("load RecurrentMoE vocabulary projection: %w", err)
	}
	m.vocabHead = opts.VocabHead
	if opts.DeviceReadout {
		readout, ok := opts.RoutedDecode.(backend.RecurrentMoEGreedyReadoutExecutor)
		if !ok {
			return nil, fmt.Errorf("RecurrentMoE routed backend does not support device greedy readout")
		}
		down, err := recurrentMoEQ4Projection(m.mixer.mixDown)
		if err != nil {
			return nil, err
		}
		up, err := recurrentMoEQ4Projection(m.mixer.mixUp)
		if err != nil {
			return nil, err
		}
		if err := readout.LoadGreedyReadout(backend.ResidualMixWeights{Down: down, Up: up, Norm: m.mixer.norm,
			Streams: m.mixer.streams, Epsilon: m.mixer.eps}); err != nil {
			return nil, fmt.Errorf("load RecurrentMoE greedy readout: %w", err)
		}
		m.deviceReadout = true
	}
	return m, nil
}

// Embedding tensor path.
func (m *RecurrentMoETextModel) embedTensorName() string {
	if m == nil {
		return "model.language_model.embed_tokens.weight"
	}
	if m.hasPrefix || m.tensorPrefix != "" {
		return m.tensorPrefix + "embed_tokens.weight"
	}
	return "model.language_model.embed_tokens.weight"
}

func (m *RecurrentMoETextModel) NewState() *RecurrentMoETextState {
	return m.newTextState(false)
}

func (m *RecurrentMoETextModel) newTextState(deviceState bool) *RecurrentMoETextState {
	state := &RecurrentMoETextState{model: m, layers: make([]recurrentMoETextLayerState, len(m.layers))}
	for i, layer := range m.layers {
		if layer.linear != nil {
			if deviceState {
				state.layers[i].linear = &RecurrentMoELinearState{layer: layer.linear}
			} else {
				state.layers[i].linear = layer.linear.NewState()
			}
		} else if !deviceState {
			state.layers[i].attention.indexSum = make([]float32, layer.attention.indexWidth)
		}
		if layer.ple != nil {
			state.layers[i].ple.conv = make([]float32, m.cfg.HiddenSize*m.cfg.ResidualStreams*layer.ple.history)
		}
	}
	return state
}

func (s *RecurrentMoETextState) Position() int { return s.position }

// ForwardToken advances the 40-layer text path. Pass nil for a prefill token
// that does not need vocabulary logits. A failed step invalidates its sequence.
func (m *RecurrentMoETextModel) ForwardToken(token int, state *RecurrentMoETextState, logits []float32) error {
	return m.forwardToken(token, state, logits, nil, nil)
}

func (m *RecurrentMoETextModel) forwardToken(token int, state *RecurrentMoETextState, logits []float32, device *recurrentMoEDeviceDecode, greedy *int32) error {
	if state == nil || state.model != m || state.failed {
		return fmt.Errorf("RecurrentMoE requires an active sequence from this model")
	}
	if token < 0 || token >= m.cfg.VocabSize || state.position >= m.cfg.MaxPositions || (logits != nil && len(logits) != m.cfg.VocabSize) {
		return fmt.Errorf("invalid RecurrentMoE token, position, or logits buffer")
	}
	if cap(state.streams) < m.cfg.HiddenSize*m.cfg.ResidualStreams {
		state.streams = make([]float32, m.cfg.HiddenSize*m.cfg.ResidualStreams)
	}
	streams := state.streams[:m.cfg.HiddenSize*m.cfg.ResidualStreams]
	clear(streams)
	if err := m.loadResiduals(streams, token); err != nil {
		return err
	}
	if m.prefetchPLE != nil {
		if err := m.stagePLE(token, state); err != nil {
			return fmt.Errorf("prefetch RecurrentMoE n-gram rows: %w", err)
		}
	}
	if cap(state.mixed) < m.cfg.HiddenSize {
		state.mixed = make([]float32, m.cfg.HiddenSize)
	}
	mixed := state.mixed[:m.cfg.HiddenSize]
	if cap(state.update) < m.cfg.HiddenSize {
		state.update = make([]float32, m.cfg.HiddenSize)
	}
	update := state.update[:m.cfg.HiddenSize]
	if cap(state.injection) < m.cfg.ResidualStreams {
		state.injection = make([]float32, m.cfg.ResidualStreams)
	}
	injection := state.injection[:m.cfg.ResidualStreams]
	clear(mixed)
	clear(update)
	clear(injection)
	state.failed = true
	var deviceChoice *int32
	if device != nil && device.routed != nil {
		if device.greedyReadout != nil {
			deviceChoice = greedy
		}
		if err := m.forwardRoutedLayers(token, state, streams, device, deviceChoice); err != nil {
			return err
		}
	} else if err := m.forwardLayers(token, state, streams, mixed, update, injection, device); err != nil {
		return err
	}
	if deviceChoice == nil {
		if greedy != nil {
			m.mixer.mix(streams, mixed, nil)
			choice, err := m.vocabHead.(recurrentMoEGreedyVocabHead).ForwardGreedyVocabHead(mixed)
			if err != nil {
				return fmt.Errorf("select RecurrentMoE vocabulary token: %w", err)
			}
			*greedy = choice
		} else if err := m.projectLogits(logits, streams, mixed); err != nil {
			return err
		} else if device != nil && device.captureMixed {
			if logits == nil {
				m.mixer.mix(streams, mixed, nil)
			}
			device.lastMixed = mixed
		}
	}
	state.position++
	state.failed = false
	return nil
}

func (m *RecurrentMoETextModel) stagePLE(token int, state *RecurrentMoETextState) error {
	request := state.pleRows[:0]
	for i, layer := range m.layers {
		if layer.ple == nil {
			continue
		}
		for _, row := range layer.ple.rows(token, state.layers[i].ple.tokens) {
			request = append(request, layer.ple.embeddingRow(row))
		}
	}
	state.pleRows = request
	return m.prefetchPLE(request)
}

func (m *RecurrentMoETextModel) forwardLayers(token int, state *RecurrentMoETextState, streams, mixed, update, injection []float32,
	device *recurrentMoEDeviceDecode) error {
	for i, layer := range m.layers {
		s := &state.layers[i]
		if layer.ple != nil {
			if err := layer.ple.step(streams, token, &s.ple); err != nil {
				return fmt.Errorf("RecurrentMoE layer %d PLE: %w", i, err)
			}
		}
		if device != nil {
			if err := m.forwardDeviceLayer(i, &layer, s, streams, mixed, update, injection, device); err != nil {
				return fmt.Errorf("RecurrentMoE layer %d: %w", i, err)
			}
			continue
		}
		if layer.linear != nil {
			if _, err := layer.linear.ForwardToken(streams, streams, s.linear); err != nil {
				return fmt.Errorf("RecurrentMoE layer %d: %w", i, err)
			}
			continue
		}
		layer.prepareFullAttentionMoE(streams, mixed, update, injection, s)
		if _, err := layer.moe.Forward(update, mixed); err != nil {
			return fmt.Errorf("RecurrentMoE layer %d: %w", i, err)
		}
		recurrentMoEInject(streams, update, injection)
	}
	return nil
}

func (m *RecurrentMoETextModel) forwardRoutedLayers(token int, state *RecurrentMoETextState, streams []float32, device *recurrentMoEDeviceDecode, choice *int32) error {
	rotary := state.rotary[:0]
	if device.rotary != nil {
		sine, cosine := device.rotary.rotary(state.position)
		need := len(sine) + len(cosine)
		if cap(rotary) < need {
			rotary = make([]float32, need)
		}
		rotary = rotary[:need]
		copy(rotary, sine)
		copy(rotary[len(sine):], cosine)
	}
	state.rotary = rotary
	if len(device.pleLayers) != 0 {
		const maxWorkers = 4
		workers := min(maxWorkers, len(device.pleLayers))
		var failures [maxWorkers]error
		var wg sync.WaitGroup
		for worker := range workers {
			wg.Go(func() {
				for i := worker; i < len(device.pleLayers); i += workers {
					layer := device.pleLayers[i]
					p, previous := m.layers[layer].ple, state.layers[layer].ple.tokens
					if m.preparedPLEBatch != nil {
						err := p.readEmbeddingsBatch(m.preparedPLEBatch, device.pleInputs[i], token, previous)
						if err == nil {
							continue
						}
						if !errors.Is(err, fs.ErrNotExist) {
							failures[worker] = fmt.Errorf("RecurrentMoE layer %d PLE: %w", layer, err)
							return
						}
					}
					if m.preparedPLERead != nil {
						err := p.readEmbeddingsParallel(m.preparedPLERead, device.pleInputs[i], token, previous)
						if err == nil {
							continue
						}
						if !errors.Is(err, fs.ErrNotExist) {
							failures[worker] = fmt.Errorf("RecurrentMoE layer %d PLE: %w", layer, err)
							return
						}
					}
					if err := p.readEmbeddingsParallel(p.read, device.pleInputs[i], token, previous); err != nil {
						failures[worker] = fmt.Errorf("RecurrentMoE layer %d PLE: %w", layer, err)
						return
					}
				}
			})
		}
		wg.Wait()
		for _, err := range failures {
			if err != nil {
				return err
			}
		}
	}
	if choice != nil {
		id, err := device.greedyReadout.ForwardRoutedDecodeGreedy(streams, rotary, device.pleInputs)
		if err != nil {
			return err
		}
		*choice = id
	} else if err := device.routed.ForwardRoutedDecodeToken(streams, rotary, device.pleInputs); err != nil {
		return err
	}
	m.advanceRoutedTextState(state, device, []int32{int32(token)})
	return nil
}

func (m *RecurrentMoETextModel) advanceRoutedTextState(state *RecurrentMoETextState, device *recurrentMoEDeviceDecode, tokens []int32) {
	for i, layer := range state.layers {
		if layer.linear != nil {
			layer.linear.position += len(tokens)
		} else {
			state.layers[i].attention.position += len(tokens)
		}
	}
	for _, layer := range device.pleLayers {
		for _, token := range tokens {
			m.layers[layer].ple.recordToken(&state.layers[layer].ple, int(token))
		}
	}
}

func (m *RecurrentMoETextModel) forwardDeviceLayer(i int, layer *recurrentMoETextLayer, state *recurrentMoETextLayerState,
	streams, mixed, update, injection []float32, device *recurrentMoEDeviceDecode) error {
	moe := layer.moe
	prepared := false
	if state.linear != nil {
		moe = layer.linear.moe
		if device.linear != nil {
			var err error
			prepared, err = device.linear.PrepareDeltaNetMoE(i, streams, mixed, injection)
			if err != nil {
				return fmt.Errorf("queued DeltaNet layer: %w", err)
			}
		}
	}
	if !prepared {
		if err := m.prepareDeviceMoE(i, layer, state, streams, mixed, update, injection, device); err != nil {
			return err
		}
	}
	if state.linear != nil {
		state.linear.position++
	}
	if _, err := moe.Forward(update, mixed); err != nil {
		return fmt.Errorf("MoE: %w", err)
	}
	recurrentMoEInject(streams, update, injection)
	return nil
}

func (m *RecurrentMoETextModel) prepareDeviceMoE(i int, layer *recurrentMoETextLayer, state *recurrentMoETextLayerState,
	streams, mixed, update, injection []float32, device *recurrentMoEDeviceDecode) error {
	if err := m.residualPrefill.ForwardResidualMix(i, false, mixed, injection, streams); err != nil {
		return fmt.Errorf("attention residual mixer: %w", err)
	}
	if state.linear != nil {
		if err := device.delta.ForwardDeltaNetToken(i, update, mixed); err != nil {
			return fmt.Errorf("DeltaNet: %w", err)
		}
	} else if device.indexed != nil {
		sine, cosine := layer.attention.rotary(state.attention.position)
		if err := device.indexed.ForwardIndexedAttentionToken(i, update, mixed, append(sine, cosine...)); err != nil {
			return fmt.Errorf("indexed attention: %w", err)
		}
		state.attention.position++
	} else if err := layer.attention.prefillDevice(m.indexedPrefill, i, update, mixed, &state.attention); err != nil {
		return fmt.Errorf("indexed attention: %w", err)
	}
	recurrentMoEInject(streams, update, injection)
	if err := m.residualPrefill.ForwardResidualMix(i, true, mixed, injection, streams); err != nil {
		return fmt.Errorf("MLP residual mixer: %w", err)
	}
	return nil
}

func (m *RecurrentMoETextModel) loadResiduals(streams []float32, token int) error {
	row := int64(token)
	embedding, err := recurrentMoETensor(m.read, m.tensorPrefix+"embed_tokens.weight", &row, int64(m.cfg.HiddenSize))
	if err != nil {
		return err
	}
	for i := range m.cfg.ResidualStreams {
		copy(streams[i*m.cfg.HiddenSize:], embedding)
	}
	return nil
}

func (layer *recurrentMoETextLayer) prepareFullAttentionMoE(streams, mixed, update, injection []float32, s *recurrentMoETextLayerState) {
	layer.attnMix.mix(streams, mixed, injection)
	layer.attention.step(update, mixed, &s.attention)
	recurrentMoEInject(streams, update, injection)
	layer.moeMix.mix(streams, mixed, injection)
}

func (m *RecurrentMoETextModel) projectLogits(logits, streams, mixed []float32) error {
	if logits == nil {
		return nil
	}
	m.mixer.mix(streams, mixed, nil)
	return m.projectMixed(logits, mixed)
}

func (m *RecurrentMoETextModel) projectMixed(logits, mixed []float32) error {
	if m.vocabHead == nil {
		m.head.MatVec(logits, mixed, nil)
	} else if err := m.vocabHead.ForwardVocabHead(logits, mixed); err != nil {
		return fmt.Errorf("project RecurrentMoE vocabulary: %w", err)
	}
	return nil
}
