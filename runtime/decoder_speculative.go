package eosruntime

import (
	"fmt"
	"math"
	"math/rand"
	"strings"
	"time"
)

const (
	// SpeculativeDraftPromptLookup drafts continuations by matching recent n-grams in prompt/output history.
	SpeculativeDraftPromptLookup = "prompt_lookup"
	// SpeculativeDraftLoopEarlyExit drafts continuations using early-exit pass(es) of a looped decoder backbone.
	SpeculativeDraftLoopEarlyExit = "loop_early_exit"
	// SpeculativeDraftHybrid tries prompt lookup first and falls back to looped early-exit drafting.
	SpeculativeDraftHybrid = "hybrid"
)

// SpeculativeConfig configures lossless speculative decoding on a DecoderModel.
type SpeculativeConfig struct {
	DraftMode       string      // "prompt_lookup", "loop_early_exit", or "hybrid" (default)
	MaxDraftTokens  int         // Maximum speculative draft tokens per verify step (default 4)
	LookupNGram     int         // Suffix n-gram length for prompt lookup drafting (default 3)
	DraftLoopPasses int         // Looped backbone passes for early-exit drafting (default 1)
	MaxNewTokens    int         // Maximum new tokens to generate (default 64)
	Temperature     float32     // <= 0 for exact greedy parity; > 0 for lossless rejection sampling
	Seed            int64       // Optional RNG seed when Temperature > 0 (default 1)
	KVMode          KVCacheMode // KVCacheModeDense (default) or KVCacheModeTurboQuant
	KVBits          int         // 4 or 8 when KVMode == KVCacheModeTurboQuant (default 4)
	StopTokenIDs    []int32     // Additional stop token IDs
}

// SpeculativeStats reports acceptance, drafter attribution, and throughput metrics.
type SpeculativeStats struct {
	GeneratedTokens int     `json:"generated_tokens"`
	DraftProposed   int     `json:"draft_proposed"`
	DraftAccepted   int     `json:"draft_accepted"`
	AcceptanceRate  float64 `json:"acceptance_rate"`
	VerifySteps     int     `json:"verify_steps"`
	LookupHits      int     `json:"lookup_hits"`
	LoopDraftHits   int     `json:"loop_draft_hits"`
	TokensPerSec    float64 `json:"tokens_per_sec"`
	ElapsedSeconds  float64 `json:"elapsed_seconds"`
}

type speculativeScratch struct {
	xs          [][]float32
	logitsBatch [][]float32
	xNorm       []float32
	q           []float32
	k           []float32
	v           []float32
	attnOut     []float32
	oOut        []float32
	gate        []float32
	up          []float32
	down        []float32
	draftX      []float32
	draftLogits []float32
}

func newSpeculativeScratch(cfg DecoderConfig, maxBatch int) *speculativeScratch {
	if maxBatch < 1 {
		maxBatch = 1
	}
	hidden := cfg.HiddenSize
	inter := cfg.IntermediateSize
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	vocab := cfg.VocabSize

	xs := make([][]float32, maxBatch)
	logitsBatch := make([][]float32, maxBatch)
	for i := 0; i < maxBatch; i++ {
		xs[i] = make([]float32, hidden)
		logitsBatch[i] = make([]float32, vocab)
	}
	return &speculativeScratch{
		xs:          xs,
		logitsBatch: logitsBatch,
		xNorm:       make([]float32, hidden),
		q:           make([]float32, qDim),
		k:           make([]float32, kvDim),
		v:           make([]float32, kvDim),
		attnOut:     make([]float32, qDim),
		oOut:        make([]float32, hidden),
		gate:        make([]float32, inter),
		up:          make([]float32, inter),
		down:        make([]float32, hidden),
		draftX:      make([]float32, hidden),
		draftLogits: make([]float32, vocab),
	}
}

func (s *speculativeScratch) ensureBatch(batchSize, hidden, vocab int) {
	for len(s.xs) < batchSize {
		s.xs = append(s.xs, make([]float32, hidden))
		s.logitsBatch = append(s.logitsBatch, make([]float32, vocab))
	}
}

func normalizeSpeculativeConfig(cfg SpeculativeConfig) (SpeculativeConfig, error) {
	mode := strings.ToLower(strings.TrimSpace(cfg.DraftMode))
	if mode == "" {
		mode = SpeculativeDraftHybrid
	}
	switch mode {
	case SpeculativeDraftPromptLookup, SpeculativeDraftLoopEarlyExit, SpeculativeDraftHybrid:
		cfg.DraftMode = mode
	default:
		return SpeculativeConfig{}, fmt.Errorf("unsupported speculative draft mode %q (want %q, %q, or %q)",
			cfg.DraftMode, SpeculativeDraftPromptLookup, SpeculativeDraftLoopEarlyExit, SpeculativeDraftHybrid)
	}
	if cfg.MaxDraftTokens <= 0 {
		cfg.MaxDraftTokens = 4
	}
	if cfg.LookupNGram <= 0 {
		cfg.LookupNGram = 3
	}
	if cfg.DraftLoopPasses <= 0 {
		cfg.DraftLoopPasses = 1
	}
	if cfg.MaxNewTokens <= 0 {
		cfg.MaxNewTokens = 64
	}
	if cfg.KVMode == "" {
		cfg.KVMode = KVCacheModeDense
	}
	if cfg.KVMode == KVCacheModeTurboQuant && cfg.KVBits == 0 {
		cfg.KVBits = 4
	}
	if cfg.Seed == 0 {
		cfg.Seed = 1
	}
	return cfg, nil
}

// speculativeDraftLayers selects the logical layer indices executed during a
// zero-extra-RAM early-exit draft pass on a looped (or standard) decoder.
func speculativeDraftLayers(cfg DecoderConfig, draftLoopPasses int) []int {
	total := cfg.LogicalLayers()
	if cfg.LoopPasses >= 2 && cfg.LoopEnd > cfg.LoopStart && cfg.LoopStart >= 0 && cfg.LoopEnd <= cfg.NumHiddenLayers {
		passes := draftLoopPasses
		if passes <= 0 {
			passes = 1
		}
		if passes >= cfg.LoopPasses {
			passes = cfg.LoopPasses - 1
		}
		loopLen := cfg.LoopEnd - cfg.LoopStart
		draftLoopCount := loopLen * passes
		fullLoopEnd := cfg.LoopStart + loopLen*cfg.LoopPasses
		suffixCount := total - fullLoopEnd

		layers := make([]int, 0, cfg.LoopStart+draftLoopCount+suffixCount)
		for l := 0; l < cfg.LoopStart; l++ {
			layers = append(layers, l)
		}
		for l := cfg.LoopStart; l < cfg.LoopStart+draftLoopCount; l++ {
			layers = append(layers, l)
		}
		for l := fullLoopEnd; l < total; l++ {
			layers = append(layers, l)
		}
		return layers
	}

	// Non-looped fallback: exit at half depth (at least 1 layer).
	n := total / 2
	if n < 1 {
		n = 1
	}
	layers := make([]int, n)
	for i := 0; i < n; i++ {
		layers[i] = i
	}
	return layers
}

// lookupPromptDraft searches backwards through ctx for the most recent occurrence
// of the trailing n-gram and returns up to maxDraft continuation tokens.
func lookupPromptDraft(ctx []int32, ngram, maxDraft int) []int32 {
	if ngram <= 0 || maxDraft <= 0 || len(ctx) <= ngram {
		return nil
	}
	suffixStart := len(ctx) - ngram
	suffix := ctx[suffixStart:]
	for i := suffixStart - 1; i >= 0; i-- {
		matched := true
		for j := 0; j < ngram; j++ {
			if ctx[i+j] != suffix[j] {
				matched = false
				break
			}
		}
		if !matched {
			continue
		}
		start := i + ngram
		avail := len(ctx) - start
		if avail <= 0 {
			continue
		}
		// For overlapping periodic suffixes (e.g. A B C A B C), continue the
		// matched period up to maxDraft; otherwise copy directly from ctx.
		isPeriodicOverlap := start > suffixStart
		n := maxDraft
		if !isPeriodicOverlap && n > avail {
			n = avail
		}
		out := make([]int32, n)
		for k := 0; k < n; k++ {
			if k < avail {
				out[k] = ctx[start+k]
			} else {
				out[k] = out[k-avail]
			}
		}
		return out
	}
	return nil
}

// GenerateSpeculative runs lossless speculative decoding using prompt n-gram
// lookup, looped-transformer early-exit drafting, or hybrid fallback.
//
// When cfg.Temperature <= 0, GenerateSpeculative guarantees bit-exact greedy
// token parity with (*DecoderModel).Generate across dense and TurboQuant KV caches.
// When cfg.Temperature > 0, it applies exact speculative rejection sampling.
func (m *DecoderModel) GenerateSpeculative(prompt []int32, cfg SpeculativeConfig) (tokens []int32, stats SpeculativeStats, err error) {
	if m == nil {
		return nil, SpeculativeStats{}, fmt.Errorf("nil decoder model")
	}
	if len(prompt) == 0 {
		return nil, SpeculativeStats{}, fmt.Errorf("GenerateSpeculative requires non-empty prompt")
	}
	cfg, err = normalizeSpeculativeConfig(cfg)
	if err != nil {
		return nil, SpeculativeStats{}, err
	}

	startTime := time.Now()

	cache, err := m.NewKVCache(cfg.KVMode, cfg.KVBits, len(prompt)+cfg.MaxNewTokens)
	if err != nil {
		return nil, SpeculativeStats{}, err
	}
	defer cache.Close()

	stopSet := m.buildSpeculativeStopSet(cfg.StopTokenIDs)
	rng := rand.New(rand.NewSource(cfg.Seed))

	// Prefill prompt on CPU so KV cache Truncate is cleanly supported for both
	// dense and TurboQuant (4-bit/8-bit) modes.
	prefillLogits, err := m.prefillCPU(prompt, cache)
	if err != nil {
		return nil, SpeculativeStats{}, err
	}

	var firstTok int32
	if cfg.Temperature <= 0 {
		firstTok = greedyArgmax(prefillLogits)
	} else {
		firstTok = sampleFromProbs(softmaxWithTemperature(prefillLogits, float64(cfg.Temperature)), rng)
	}
	if _, isStop := stopSet[firstTok]; isStop {
		return nil, finalizeSpeculativeStats(stats, startTime), nil
	}

	generated := make([]int32, 0, cfg.MaxNewTokens)
	generated = append(generated, firstTok)
	ctx := make([]int32, 0, len(prompt)+cfg.MaxNewTokens)
	ctx = append(ctx, prompt...)
	ctx = append(ctx, firstTok)
	lastToken := firstTok

	draftLayers := speculativeDraftLayers(m.Config, cfg.DraftLoopPasses)
	scratch := newSpeculativeScratch(m.Config, cfg.MaxDraftTokens+1)
	verifyTokens := make([]int32, 0, cfg.MaxDraftTokens+1)

	for len(generated) < cfg.MaxNewTokens {
		remaining := cfg.MaxNewTokens - len(generated)
		baseSeqLen := cache.SeqLen(0)
		if cache.MaxSeqLen() > 0 && baseSeqLen >= cache.MaxSeqLen() {
			break
		}

		// Bound draft length by remaining budget, cache capacity, and SWA rollback window.
		kMax := cfg.MaxDraftTokens
		if remaining <= 1 {
			kMax = 0
		} else if kMax > remaining {
			kMax = remaining
		}
		if kMax > 0 && cache.MaxSeqLen() > 0 {
			avail := cache.MaxSeqLen() - baseSeqLen
			if avail <= 1 {
				kMax = 0
			} else if kMax > avail {
				kMax = avail
			}
			// If we also need a bonus slot (kMax < remaining), ensure kMax+1 <= avail.
			if kMax > 0 && kMax < remaining && kMax+1 > avail {
				kMax = avail - 1
			}
		}
		if kMax > 0 {
			if safe := cache.maxSafeRollback(); kMax > safe {
				kMax = safe
			}
		}

		var draftTokens []int32
		var draftProbs [][]float64
		draftSource := ""

		if kMax > 0 {
			if cfg.DraftMode == SpeculativeDraftPromptLookup || cfg.DraftMode == SpeculativeDraftHybrid {
				if cand := lookupPromptDraft(ctx, cfg.LookupNGram, kMax); len(cand) > 0 {
					draftTokens = cand
					draftSource = SpeculativeDraftPromptLookup
				}
			}
			if len(draftTokens) == 0 && (cfg.DraftMode == SpeculativeDraftLoopEarlyExit || cfg.DraftMode == SpeculativeDraftHybrid) {
				draftTokens, draftProbs, err = m.draftLoopEarlyExit(
					lastToken, kMax, cache, baseSeqLen, draftLayers, cfg.Temperature, rng, stopSet, scratch,
				)
				if err != nil {
					return nil, SpeculativeStats{}, err
				}
				if len(draftTokens) > 0 {
					draftSource = SpeculativeDraftLoopEarlyExit
				}
			}
		}

		stats.DraftProposed += len(draftTokens)

		// Build verification batch: [lastToken, draftTokens[0], ..., draftTokens[verifyLen-2]]
		verifyLen := len(draftTokens) + 1
		if verifyLen > remaining {
			verifyLen = remaining
		}
		verifyTokens = verifyTokens[:0]
		verifyTokens = append(verifyTokens, lastToken)
		if verifyLen > 1 {
			verifyTokens = append(verifyTokens, draftTokens[:verifyLen-1]...)
		}

		logitsBatch, err := m.forwardTokensBatch(verifyTokens, cache, scratch)
		if err != nil {
			return nil, SpeculativeStats{}, err
		}
		stats.VerifySteps++

		rejected := false
		stopped := false
		for i := 0; i < len(draftTokens); i++ {
			var qProbs []float64
			if i < len(draftProbs) {
				qProbs = draftProbs[i]
			}
			accepted, emittedTok := verifySpeculativeToken(
				logitsBatch[i], draftTokens[i], qProbs, cfg.Temperature, rng,
			)
			if accepted {
				stats.DraftAccepted++
				if draftSource == SpeculativeDraftPromptLookup {
					stats.LookupHits++
				} else if draftSource == SpeculativeDraftLoopEarlyExit {
					stats.LoopDraftHits++
				}
				if _, isStop := stopSet[emittedTok]; isStop {
					_ = cache.Truncate(baseSeqLen + i + 1)
					stopped = true
					break
				}
				generated = append(generated, emittedTok)
				ctx = append(ctx, emittedTok)
				lastToken = emittedTok
				if len(generated) >= cfg.MaxNewTokens {
					stopped = true
					break
				}
				continue
			}

			// Partial rejection at draft index i: roll back KV cache to keep
			// verified prefix [0 .. baseSeqLen+i] and emit target correction.
			rejected = true
			if err := cache.Truncate(baseSeqLen + i + 1); err != nil {
				return nil, SpeculativeStats{}, fmt.Errorf("speculative KV rollback to %d: %w", baseSeqLen+i+1, err)
			}
			if _, isStop := stopSet[emittedTok]; isStop {
				stopped = true
				break
			}
			generated = append(generated, emittedTok)
			ctx = append(ctx, emittedTok)
			lastToken = emittedTok
			break
		}

		if stopped {
			break
		}

		// All drafted tokens were accepted and we still have budget: consume bonus token.
		if !rejected && len(generated) < cfg.MaxNewTokens {
			bonusLogits := logitsBatch[len(draftTokens)]
			var bonusTok int32
			if cfg.Temperature <= 0 {
				bonusTok = greedyArgmax(bonusLogits)
			} else {
				bonusTok = sampleFromProbs(softmaxWithTemperature(bonusLogits, float64(cfg.Temperature)), rng)
			}
			if _, isStop := stopSet[bonusTok]; isStop {
				break
			}
			generated = append(generated, bonusTok)
			ctx = append(ctx, bonusTok)
			lastToken = bonusTok
		}
	}

	stats.GeneratedTokens = len(generated)
	return generated, finalizeSpeculativeStats(stats, startTime), nil
}

func (m *DecoderModel) buildSpeculativeStopSet(extra []int32) map[int32]struct{} {
	stopSet := make(map[int32]struct{})
	if m.Config.EOSTokenID != nil {
		stopSet[*m.Config.EOSTokenID] = struct{}{}
	}
	for _, id := range m.Config.EOSTokenIDs {
		stopSet[id] = struct{}{}
	}
	for _, id := range extra {
		stopSet[id] = struct{}{}
	}
	if m.Tokenizer != nil {
		if eos, ok := m.Tokenizer.EOSTokenID(); ok && len(stopSet) == 0 {
			stopSet[eos] = struct{}{}
		}
	}
	return stopSet
}

func finalizeSpeculativeStats(stats SpeculativeStats, start time.Time) SpeculativeStats {
	elapsed := time.Since(start).Seconds()
	if elapsed <= 0 {
		elapsed = 1e-9
	}
	stats.ElapsedSeconds = elapsed
	if stats.DraftProposed > 0 {
		stats.AcceptanceRate = float64(stats.DraftAccepted) / float64(stats.DraftProposed)
	}
	if stats.GeneratedTokens > 0 {
		stats.TokensPerSec = float64(stats.GeneratedTokens) / elapsed
	}
	return stats
}

// draftLoopEarlyExit runs up to maxDraft autoregressive steps through draftLayers
// using the existing KV cache, then rolls the cache back cleanly to baseSeqLen.
func (m *DecoderModel) draftLoopEarlyExit(
	startTok int32,
	maxDraft int,
	cache *DecoderKVCache,
	baseSeqLen int,
	draftLayers []int,
	temperature float32,
	rng *rand.Rand,
	stopSet map[int32]struct{},
	scratch *speculativeScratch,
) ([]int32, [][]float64, error) {
	if maxDraft <= 0 || len(draftLayers) == 0 {
		return nil, nil, nil
	}

	draft := make([]int32, 0, maxDraft)
	var probs [][]float64
	if temperature > 0 {
		probs = make([][]float64, 0, maxDraft)
	}

	curTok := startTok
	for step := 0; step < maxDraft; step++ {
		logits, err := m.forwardTokenLayersScratch(curTok, cache, draftLayers, scratch)
		if err != nil {
			_ = cache.Truncate(baseSeqLen)
			return nil, nil, err
		}
		var nextTok int32
		if temperature <= 0 {
			nextTok = greedyArgmax(logits)
		} else {
			p := softmaxWithTemperature(logits, float64(temperature))
			nextTok = sampleFromProbs(p, rng)
			probs = append(probs, p)
		}
		draft = append(draft, nextTok)
		if _, isStop := stopSet[nextTok]; isStop {
			break
		}
		curTok = nextTok
	}

	if err := cache.Truncate(baseSeqLen); err != nil {
		return nil, nil, fmt.Errorf("loop early-exit draft KV rollback to %d: %w", baseSeqLen, err)
	}
	return draft, probs, nil
}

// forwardTokenLayersScratch runs a single-token partial-depth forward pass over
// layerIndices using reusable scratch buffers (zero per-step slice allocations).
func (m *DecoderModel) forwardTokenLayersScratch(
	token int32,
	cache *DecoderKVCache,
	layerIndices []int,
	scratch *speculativeScratch,
) ([]float32, error) {
	if token < 0 || int(token) >= m.Config.VocabSize {
		return nil, fmt.Errorf("token ID %d out of vocab range [0, %d)", token, m.Config.VocabSize)
	}

	hidden := m.Config.HiddenSize
	inter := m.Config.IntermediateSize
	headsPerKV := m.Config.NumAttentionHeads / m.Config.NumKeyValueHeads
	eps := float32(m.Config.RMSNormEps)
	attnScale := float32(1.0 / math.Sqrt(float64(m.Config.HeadDim)))

	x := scratch.draftX
	if err := m.EmbedTokens.LookupRow(int(token), x); err != nil {
		return nil, err
	}

	m.loraMu.RLock()
	loras := m.activeLoRAs
	m.loraMu.RUnlock()

	for _, l := range layerIndices {
		if err := m.runDecoderLayerSingle(l, x, cache, loras, headsPerKV, eps, attnScale, hidden, inter, scratch); err != nil {
			return nil, err
		}
	}

	rmsNormInto(scratch.xNorm, x, m.Norm, eps)
	logits := scratch.draftLogits
	m.LMHead.MatVec(logits, scratch.xNorm, nil)
	if m.Config.FinalLogitSoftcap > 0 {
		capVal := m.Config.FinalLogitSoftcap
		for i, v := range logits {
			logits[i] = float32(capVal * math.Tanh(float64(v)/capVal))
		}
	}
	return logits, nil
}

// forwardTokensBatch evaluates a batch of causal tokens layer-by-layer across
// all logical layers, improving weight cache locality across the verification
// block while preserving exact bit-identical floating-point parity with forwardToken.
func (m *DecoderModel) forwardTokensBatch(
	tokens []int32,
	cache *DecoderKVCache,
	scratch *speculativeScratch,
) ([][]float32, error) {
	batchSize := len(tokens)
	if batchSize == 0 {
		return nil, nil
	}
	hidden := m.Config.HiddenSize
	inter := m.Config.IntermediateSize
	headsPerKV := m.Config.NumAttentionHeads / m.Config.NumKeyValueHeads
	eps := float32(m.Config.RMSNormEps)
	attnScale := float32(1.0 / math.Sqrt(float64(m.Config.HeadDim)))
	logicalLayers := m.Config.LogicalLayers()

	scratch.ensureBatch(batchSize, hidden, m.Config.VocabSize)

	for b, tok := range tokens {
		if tok < 0 || int(tok) >= m.Config.VocabSize {
			return nil, fmt.Errorf("token ID %d out of vocab range [0, %d)", tok, m.Config.VocabSize)
		}
		if err := m.EmbedTokens.LookupRow(int(tok), scratch.xs[b]); err != nil {
			return nil, err
		}
	}

	m.loraMu.RLock()
	loras := m.activeLoRAs
	m.loraMu.RUnlock()

	for l := 0; l < logicalLayers; l++ {
		for b := 0; b < batchSize; b++ {
			if err := m.runDecoderLayerSingle(l, scratch.xs[b], cache, loras, headsPerKV, eps, attnScale, hidden, inter, scratch); err != nil {
				return nil, err
			}
		}
	}

	for b := 0; b < batchSize; b++ {
		rmsNormInto(scratch.xNorm, scratch.xs[b], m.Norm, eps)
		logits := scratch.logitsBatch[b]
		m.LMHead.MatVec(logits, scratch.xNorm, nil)
		if m.Config.FinalLogitSoftcap > 0 {
			capVal := m.Config.FinalLogitSoftcap
			for i, v := range logits {
				logits[i] = float32(capVal * math.Tanh(float64(v)/capVal))
			}
		}
	}

	return scratch.logitsBatch[:batchSize], nil
}

func (m *DecoderModel) runDecoderLayerSingle(
	l int,
	x []float32,
	cache *DecoderKVCache,
	loras []DecoderLoRAAdapter,
	headsPerKV int,
	eps float32,
	attnScale float32,
	hidden int,
	inter int,
	scratch *speculativeScratch,
) error {
	physIdx := m.Config.LogicalPhysicalLayer(l)
	layer := &m.Layers[physIdx]
	pos := cache.SeqLen(l)
	window := m.Config.WindowForLayer(l)

	xNorm := scratch.xNorm
	q := scratch.q
	k := scratch.k
	v := scratch.v
	attnOut := scratch.attnOut
	oOut := scratch.oOut
	gate := scratch.gate
	up := scratch.up
	down := scratch.down

	// Attention block
	rmsNormInto(xNorm, x, layer.InputLayernorm, eps)
	layer.QProj.MatVec(q, xNorm, layer.QBias)
	for i := range loras {
		applyLoRACPU(q, xNorm, loras[i].Layers[physIdx].QProj, loras[i].Scale)
	}
	layer.KProj.MatVec(k, xNorm, layer.KBias)
	for i := range loras {
		applyLoRACPU(k, xNorm, loras[i].Layers[physIdx].KProj, loras[i].Scale)
	}
	layer.VProj.MatVec(v, xNorm, layer.VBias)
	for i := range loras {
		applyLoRACPU(v, xNorm, loras[i].Layers[physIdx].VProj, loras[i].Scale)
	}

	if len(layer.QNorm) > 0 {
		for h := 0; h < m.Config.NumAttentionHeads; h++ {
			head := q[h*m.Config.HeadDim : (h+1)*m.Config.HeadDim]
			rmsNormInto(head, head, layer.QNorm, eps)
		}
	}
	if len(layer.KNorm) > 0 {
		for h := 0; h < m.Config.NumKeyValueHeads; h++ {
			head := k[h*m.Config.HeadDim : (h+1)*m.Config.HeadDim]
			rmsNormInto(head, head, layer.KNorm, eps)
		}
	}

	m.applyRoPE(q, m.Config.NumAttentionHeads, pos)
	m.applyRoPE(k, m.Config.NumKeyValueHeads, pos)

	if err := cache.Append(l, k, v); err != nil {
		return err
	}

	for qh := 0; qh < m.Config.NumAttentionHeads; qh++ {
		kvh := qh / headsPerKV
		qHead := q[qh*m.Config.HeadDim : (qh+1)*m.Config.HeadDim]
		dstHead := attnOut[qh*m.Config.HeadDim : (qh+1)*m.Config.HeadDim]
		if err := cache.AttendIntoWindow(dstHead, l, kvh, qHead, attnScale, window); err != nil {
			return err
		}
	}

	layer.OProj.MatVec(oOut, attnOut, layer.OBias)
	for i := range loras {
		applyLoRACPU(oOut, attnOut, loras[i].Layers[physIdx].OProj, loras[i].Scale)
	}
	for i := 0; i < hidden; i++ {
		x[i] += oOut[i]
	}

	// SwiGLU MLP block
	rmsNormInto(xNorm, x, layer.PostAttentionLayernorm, eps)
	layer.GateProj.MatVec(gate, xNorm, nil)
	for i := range loras {
		applyLoRACPU(gate, xNorm, loras[i].Layers[physIdx].GateProj, loras[i].Scale)
	}
	layer.UpProj.MatVec(up, xNorm, nil)
	for i := range loras {
		applyLoRACPU(up, xNorm, loras[i].Layers[physIdx].UpProj, loras[i].Scale)
	}
	for i := 0; i < inter; i++ {
		g := gate[i]
		silu := g / (1.0 + float32(math.Exp(float64(-g))))
		gate[i] = silu * up[i]
	}
	layer.DownProj.MatVec(down, gate, nil)
	for i := range loras {
		applyLoRACPU(down, gate, loras[i].Layers[physIdx].DownProj, loras[i].Scale)
	}
	for i := 0; i < hidden; i++ {
		x[i] += down[i]
	}
	return nil
}

func greedyArgmax(logits []float32) int32 {
	if len(logits) == 0 {
		return 0
	}
	bestID := 0
	bestVal := logits[0]
	for i := 1; i < len(logits); i++ {
		if logits[i] > bestVal {
			bestVal = logits[i]
			bestID = i
		}
	}
	return int32(bestID)
}

func softmaxWithTemperature(logits []float32, temperature float64) []float64 {
	probs := make([]float64, len(logits))
	if len(logits) == 0 {
		return probs
	}
	invTemp := 1.0 / temperature
	maxVal := float64(logits[0]) * invTemp
	for i := 1; i < len(logits); i++ {
		v := float64(logits[i]) * invTemp
		if v > maxVal {
			maxVal = v
		}
	}
	var sum float64
	for i, l := range logits {
		p := math.Exp(float64(l)*invTemp - maxVal)
		probs[i] = p
		sum += p
	}
	invSum := 1.0 / sum
	for i := range probs {
		probs[i] *= invSum
	}
	return probs
}

func sampleFromProbs(probs []float64, rng *rand.Rand) int32 {
	if len(probs) == 0 {
		return 0
	}
	r := rng.Float64()
	var cum float64
	for i, p := range probs {
		cum += p
		if r <= cum {
			return int32(i)
		}
	}
	return int32(len(probs) - 1)
}

// verifySpeculativeToken checks draftTok against targetLogits.
// For Temperature <= 0, this is exact greedy equality.
// For Temperature > 0, this implements Leviathan et al. lossless rejection sampling:
// accept with probability min(1, p(x)/q(x)), otherwise sample from norm(max(0, p - q)).
func verifySpeculativeToken(
	targetLogits []float32,
	draftTok int32,
	draftProbs []float64,
	temperature float32,
	rng *rand.Rand,
) (accepted bool, emittedTok int32) {
	if temperature <= 0 {
		targetTok := greedyArgmax(targetLogits)
		if targetTok == draftTok {
			return true, draftTok
		}
		return false, targetTok
	}

	p := softmaxWithTemperature(targetLogits, float64(temperature))
	idx := int(draftTok)
	if idx < 0 || idx >= len(p) {
		return false, sampleFromProbs(p, rng)
	}

	var qx float64
	if len(draftProbs) == len(p) {
		qx = draftProbs[idx]
	} else {
		// Point-mass proposal (prompt lookup): q(draftTok) = 1, q(other) = 0.
		qx = 1.0
	}

	acceptProb := 1.0
	if qx > 0 {
		ratio := p[idx] / qx
		if ratio < acceptProb {
			acceptProb = ratio
		}
	} else {
		acceptProb = 0.0
	}

	if rng.Float64() < acceptProb {
		return true, draftTok
	}

	// Sample correction from residual distribution norm(max(0, p - q)).
	residual := make([]float64, len(p))
	var sum float64
	for i, pi := range p {
		var qi float64
		if len(draftProbs) == len(p) {
			qi = draftProbs[i]
		} else if i == idx {
			qi = 1.0
		}
		diff := pi - qi
		if diff > 0 {
			residual[i] = diff
			sum += diff
		}
	}
	if sum <= 0 {
		return false, sampleFromProbs(p, rng)
	}
	invSum := 1.0 / sum
	for i := range residual {
		residual[i] *= invSum
	}
	return false, sampleFromProbs(residual, rng)
}
