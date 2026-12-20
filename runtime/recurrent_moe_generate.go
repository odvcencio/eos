package eosruntime

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"os"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"

	"m31labs.dev/eos/runtime/backend"
)

// Generate runs an independent RecurrentMoE sequence and emits decoded chunks as
// soon as they can be delivered without revealing a stop string or partial rune.
func (m *RecurrentMoETextModel) Generate(ctx context.Context, prompt []int32, opts GenerateOptions, emit func(string) error) (GenerateResult, error) {
	return m.generate(ctx, prompt, opts, emit, nil, nil)
}

func (m *RecurrentMoETextModel) generate(ctx context.Context, prompt []int32, opts GenerateOptions, emit func(string) error,
	cache *recurrentMoEPromptCache, snapshot *recurrentMoEPromptSnapshot) (result GenerateResult, runErr error) {
	if len(prompt) == 0 || opts.Tokenizer == nil {
		return GenerateResult{}, fmt.Errorf("RecurrentMoE generation requires prompt tokens and tokenizer")
	}
	limit := opts.MaxNewTokens
	if limit <= 0 {
		limit = 64
	}
	if len(prompt) > m.cfg.MaxPositions || limit > m.cfg.MaxPositions-len(prompt) {
		return GenerateResult{}, fmt.Errorf("RecurrentMoE request exceeds the model context")
	}
	mtpWidth := m.mtpDraftTokens
	if opts.recurrentMoEGrammar != nil {
		mtpWidth = 0
	}
	if m.batch != nil && snapshot == nil && (cache == nil || !cache.moveOnly) {
		return m.batch.submit(ctx, prompt, opts, limit, mtpWidth, emit, nil)
	}
	return m.generateSerial(ctx, prompt, opts, limit, mtpWidth, emit, cache, snapshot)
}

func (m *RecurrentMoETextModel) generateSerial(ctx context.Context, prompt []int32, opts GenerateOptions, limit, mtpWidth int,
	emit func(string) error, cache *recurrentMoEPromptCache, snapshot *recurrentMoEPromptSnapshot) (result GenerateResult, runErr error) {
	var device *recurrentMoEDeviceDecode
	var shared *recurrentMoESharedPrefix
	if cache != nil {
		shared = cache.shared
	}
	defer func() {
		if shared != nil && shared.root.device == device {
			// The serving slot owns this device across turns, even on cancellation.
			if runErr != nil && shared.suspended == 0 && ctx.Err() == nil {
				shared.root.close()
				shared.semantic = nil
			}
			return
		}
		if device != nil {
			if err := device.delta.Close(); err != nil {
				runErr = errors.Join(runErr, fmt.Errorf("close RecurrentMoE CUDA decode: %w", err))
			}
		}
	}()
	var state *RecurrentMoETextState
	var logits []float32
	var err error
	var deviceCap int
	if shared != nil && snapshot == nil && emit == nil && m.evidence != nil && len(m.evidence.DraftFirst) > 0 {
		jointResult, jointOK, jointErr := m.jointSemanticAnswer(ctx, prompt, opts, limit, cache)
		if jointErr != nil {
			device = shared.root.device
			return GenerateResult{}, jointErr
		}
		if jointOK {
			return jointResult, nil
		}
	}
	penalties := hasLogitPenalties(opts)
	var nextGreedy int32
	var greedy *int32
	if _, ok := m.vocabHead.(recurrentMoEGreedyVocabHead); ok && opts.Temperature <= 0 && !penalties && opts.recurrentMoEGrammar == nil {
		greedy = &nextGreedy
	}
	greedyPrompt := false
	if m.residentPrefill && snapshot == nil {
		enableMTP := mtpWidth > 0 && opts.Temperature <= 0 && !penalties && limit >= 3 && (cache == nil || cache.limit <= 0)
		var first *int32
		if !enableMTP && m.dflashSelector == nil && shared == nil && (cache == nil || cache.limit <= 0 || cache.moveOnly) {
			first = greedy
		}
		state, logits, device, deviceCap, err = m.prepareResidentReadout(ctx, prompt, len(prompt)+limit-1, enableMTP, cache, nil, first)
		greedyPrompt = first != nil && device != nil
		if err != nil {
			return GenerateResult{}, err
		}
		if shared != nil && device != nil && device.promptRestore != nil && shared.root.device == nil {
			boundary := device.promptBoundary
			shared.root = recurrentMoEResidentSnapshot{tokens: slices.Clone(prompt[:boundary.position]), state: boundary, device: device, capacity: deviceCap}
		}
		if device != nil && cache != nil && cache.limit > 0 && !enableMTP && !cache.moveOnly {
			cache.rememberResident(m, prompt, state, logits, device, deviceCap, m.residentSessionBytes(deviceCap), true)
		}
	}
	if logits == nil && !greedyPrompt {
		state, logits, err = m.preparePrompt(ctx, prompt, cache, snapshot)
		if err != nil {
			return GenerateResult{}, err
		}
	}
	var evidence *recurrentMoENumberReadout
	var semantic *recurrentMoESemanticReadout
	var evidenceHidden []float32
	if m.evidence != nil && opts.recurrentMoEGrammar != nil {
		if device == nil || opts.Temperature > 0 {
			return result, fmt.Errorf("evidence adapter requires resident greedy decoding")
		}
		device.captureMixed = true
		if m.evidence.Version == 2 {
			semantic = &recurrentMoESemanticReadout{adapter: m.evidence, tokenizer: opts.Tokenizer, read: m.read,
				memory: semanticRequest(opts.Tokenizer, prompt, shared), promptMixed: device.promptMixed}
			if err := m.prepareIntentProbe(ctx, semantic, state, device, deviceCap); err != nil {
				return result, err
			}
		} else {
			evidence = &recurrentMoENumberReadout{adapter: m.evidence}
			if len(m.evidence.W) > 0 {
				evidence.memory = recurrentMoENumberKeys(prompt, opts.Tokenizer)
			}
		}
	}
	result = GenerateResult{PromptTokens: prompt, GeneratedTokens: make([]int32, 0, limit), StopReason: "max_tokens"}
	rng := rand.New(rand.NewSource(opts.Seed))
	var rawText strings.Builder
	var cursor recurrentMoEStreamCursor
	var verifier backend.RecurrentMoEDraftSession
	var dflashCtrl *recurrentMoEDFlashController
	var history, pending []int32
	if m.draftRead != nil && opts.recurrentMoEGrammar != nil && opts.Temperature <= 0 && device != nil &&
		device.greedyReadout != nil && device.dflash == nil && device.mtp == nil && m.mtpDraftTokens == 0 && (cache == nil || cache.limit == 0) {
		if _, ok := device.delta.(recurrentMoEPromptCheckpointer); ok {
			verifier, _ = device.delta.(backend.RecurrentMoEDraftSession)
			if verifier != nil {
				history = append(make([]int32, 0, len(prompt)+limit), prompt...)
			}
		}
	} else if m.draftRead != nil && greedy != nil && device != nil && device.greedyReadout != nil &&
		(device.dflash != nil || m.mtpDraftTokens == 0 || device.mtp != nil) {
		verifier, _ = device.delta.(backend.RecurrentMoEDraftSession)
		if verifier != nil && (device.dflash == nil || m.dflashPromptLookup) && device.mtp == nil {
			history = append(make([]int32, 0, len(prompt)+limit), prompt...)
		}
		if verifier != nil && device.dflash != nil && m.dflashAdaptive {
			dflashCtrl = newRecurrentMoEDFlashController(m.dflashBlockSize)
		}
	}
	var emitCh chan string
	var emitFailCh chan error
	var emitDone chan struct{}
	if emit != nil {
		ch := make(chan string, 64)
		failCh := make(chan error, 1)
		done := make(chan struct{})
		emitCh = ch
		emitFailCh = failCh
		emitDone = done
		go func() {
			defer close(done)
			var firstErr error
			for chunk := range ch {
				if firstErr != nil {
					continue
				}
				if err := emit(chunk); err != nil {
					firstErr = err
					failCh <- err
				}
			}
		}()
	}
	finishEmit := func() error {
		if emitCh != nil {
			close(emitCh)
			emitCh = nil
		}
		if emitDone != nil {
			<-emitDone
			emitDone = nil
		}
		if emitFailCh != nil {
			select {
			case err := <-emitFailCh:
				return err
			default:
			}
		}
		return nil
	}
	defer func() {
		if err := finishEmit(); err != nil && runErr == nil {
			runErr = err
		}
	}()
	// Small prefill kernels can round differently from scalar decode. Keep
	// batching opt-in, restricted to resident greedy semantic readout.
	var continuation backend.RecurrentMoEResidentContinuationSession
	var block int
	if semantic != nil && m.residentPrefill && snapshot == nil && verifier == nil && device.mtp == nil && device.dflash == nil && len(opts.StopStrings) == 0 && !opts.KeepSpecialTokens {
		if n, err := strconv.Atoi(os.Getenv("EOS_RECURRENT_MOE_SEMANTIC_BLOCK")); err == nil && n >= 2 && n <= 32 {
			continuation, _ = device.routed.(backend.RecurrentMoEResidentContinuationSession)
			block = min(n, m.prefillBlockSize)
		}
	}
	tryTail := continuation != nil && emit == nil && shared != nil && len(m.evidence.Draft) > 0 &&
		os.Getenv("EOS_RECURRENT_MOE_SEMANTIC_DRAFT") == "1"
	verifiedTail := false
	if tryTail && len(m.evidence.DraftFirst) != 0 && os.Getenv("EOS_RECURRENT_MOE_SEMANTIC_ANSWER") == "1" {
		tokens, err := m.verifySemanticAnswer(ctx, semantic, opts.recurrentMoEGrammar, limit, len(logits), int32(m.cfg.EndToken), opts.StopTokenIDs, state, device, continuation, shared)
		if err != nil {
			return result, err
		}
		if len(tokens) > 0 {
			pending = tokens
			verifiedTail, tryTail = true, false
		}
	}
	lastYield := 0
	for i := range limit {
		if err := ctx.Err(); err != nil {
			return result, err
		}
		if emitFailCh != nil {
			select {
			case err := <-emitFailCh:
				return result, err
			default:
			}
		}
		if !verifiedTail && shared != nil && shared.root.device != nil &&
			recurrentMoESharedYieldDue(i-lastYield, len(pending), continuation != nil && emit == nil) {
			if err := shared.yield(ctx); err != nil {
				return result, err
			}
			lastYield = i
		}
		token := nextGreedy
		if len(pending) > 0 {
			token, pending = pending[0], pending[1:]
			if g := opts.recurrentMoEGrammar; g != nil {
				if valid, _ := g.advance(opts.Tokenizer.DecodeWithOptions([]int32{token}, true), true); !valid {
					return result, fmt.Errorf("invalid verified grammar token")
				}
			}
		} else if g := opts.recurrentMoEGrammar; g != nil {
			if semantic != nil {
				if err := semantic.apply(evidenceHidden, logits, rawText.String(), result.GeneratedTokens, g); err != nil {
					return result, err
				}
			}
			if evidence != nil {
				if err := evidence.apply(evidenceHidden, logits, result.GeneratedTokens, g); err != nil {
					return result, err
				}
			}
			token, err = g.pick(logits, opts.Tokenizer, int32(m.cfg.EndToken), opts.StopTokenIDs)
			if err != nil {
				return result, err
			}
		} else if (i == 0 && !greedyPrompt) || greedy == nil {
			for id, value := range logits {
				if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
					return result, fmt.Errorf("RecurrentMoE vocabulary logit %d is non-finite", id)
				}
			}
			sampleLogitBuf := logits
			if penalties && len(result.GeneratedTokens) > 0 {
				if i == 0 && state == nil {
					sampleLogitBuf = slices.Clone(logits)
				}
				applyLogitPenalties(sampleLogitBuf, result.GeneratedTokens, opts.PresencePenalty, opts.FrequencyPenalty, opts.RepetitionPenalty)
			}
			token = sampleLogits(sampleLogitBuf, opts.Temperature, opts.TopK, opts.TopP, rng)
		}
		result.GeneratedTokens = append(result.GeneratedTokens, token)
		if history != nil {
			history = append(history, token)
		}
		var matched bool
		previous := rawText.Len()
		stop := token == int32(m.cfg.EndToken) || slices.Contains(opts.StopTokenIDs, token)
		if !stop || !opts.KeepSpecialTokens {
			rawText.WriteString(opts.Tokenizer.DecodeWithOptions(result.GeneratedTokens[len(result.GeneratedTokens)-1:], !opts.KeepSpecialTokens))
		}
		result.GeneratedText, matched = trimRecurrentMoEStopString(rawText.String(), previous, opts.StopStrings)
		stop = stop || (opts.recurrentMoEGrammar != nil && opts.recurrentMoEGrammar.complete)
		final := i+1 == limit || stop || matched
		if emitCh != nil {
			if delta := cursor.next(result.GeneratedText, opts.StopStrings, final); delta != "" {
				emitCh <- delta
			}
		}
		if final {
			result.GeneratedText = strings.ToValidUTF8(result.GeneratedText, "\uFFFD")
			if stop {
				result.StopReason = "eos"
			} else if matched {
				result.StopReason = "stop_string"
			}
			if err := finishEmit(); err != nil {
				return result, err
			}
			if shared == nil && cache != nil && cache.limit > 0 && device != nil && deviceCap > 0 && state != nil && !state.failed &&
				len(pending) == 0 && (cache.moveOnly || len(result.GeneratedTokens) > 1) &&
				state.position == len(prompt)+len(result.GeneratedTokens)-1 {
				cachedTokens := prompt
				promptEnd := false
				if _, ok := device.delta.(recurrentMoEPromptCheckpointer); cache.moveOnly && ok {
					if device.promptRestore == nil {
						return result, nil
					}
					if err := device.promptRestore(); err != nil {
						return result, fmt.Errorf("rewind RecurrentMoE prompt: %w", err)
					}
					state = device.promptBoundary
					cachedTokens = prompt[:state.position]
					promptEnd = state.position == len(prompt)
					device.promptBoundary = nil
					if !promptEnd || device.retryBytes <= 0 {
						device.dropPromptRestore()
					}
				} else {
					cachedTokens = append(slices.Clone(prompt), result.GeneratedTokens[:len(result.GeneratedTokens)-1]...)
				}
				if cache.rememberResident(m, cachedTokens, state, nil, device, deviceCap, m.residentSessionBytes(deviceCap), false) {
					if promptEnd {
						cache.resFull.promptEnd = true
						cache.resFull.exactOnly = len(prompt)%m.prefillBlockSize != 0
					}
					device = nil
				}
			}
			return result, nil
		}
		if len(pending) > 0 {
			continue
		}
		if state == nil {
			// On a full hit the first token can stream from cached logits.
			// Copy the state and allocate writable logits before advancing it.
			state = snapshot.state.clonePromptState()
			logits = make([]float32, m.cfg.VocabSize)
		}
		if i == 0 && m.denseDecode != nil && device == nil {
			device, err = m.startDeviceDecode(state, len(prompt)+limit-1, nil)
			if err != nil {
				return result, fmt.Errorf("start RecurrentMoE CUDA decode: %w", err)
			}
		}
		if draftLimit := min(backend.RecurrentMoEMaxDraftTokens, m.prefillBlockSize-1, limit-i-2); verifier != nil && draftLimit > 0 {
			var draft []int32
			var draftTree backend.RecurrentMoEDraftTree
			usedDFlash := false
			if device.dflash != nil {
				if m.dflashPromptLookup && history != nil {
					if pl := recurrentMoEPromptDraft(history, draftLimit); len(pl) >= 4 {
						draft = pl
					}
				}
				if len(draft) == 0 {
					dfLimit := draftLimit
					if dflashCtrl != nil {
						dfLimit = dflashCtrl.NextDraftCount(draftLimit)
					}
					if treeVerifier, ok := verifier.(backend.RecurrentMoEDraftTreeSession); ok && (m.dflashTree == "1fork" || m.dflashTree == "auto") && dfLimit >= 3 {
						draftTree, err = m.proposeDFlashTree(token, dfLimit, state, device, opts.StopTokenIDs)
						if err != nil {
							return result, fmt.Errorf("propose DFlash2 tree after token %d: %w", i+1, err)
						}
						if len(draftTree.Tokens) >= 2 {
							pending, err = m.verifyPromptDraftTree(draftTree, state, device, treeVerifier)
							if err != nil {
								return result, fmt.Errorf("verify draft tree after token %d: %w", i+1, err)
							}
							if len(pending) > 0 {
								if dflashCtrl != nil {
									dflashCtrl.Observe(dfLimit, len(pending)-1)
								}
								continue
							}
						}
					} else {
						draft, err = m.proposeDFlash(token, dfLimit, state, device, opts.StopTokenIDs)
						if err != nil {
							return result, fmt.Errorf("propose DFlash2 draft after token %d: %w", i+1, err)
						}
						usedDFlash = true
					}
				}
			} else if device.mtp != nil {
				draft, err = m.proposeMTP(token, min(draftLimit, mtpWidth), state, device, opts.StopTokenIDs)
				if err != nil {
					return result, fmt.Errorf("propose MTP draft after token %d: %w", i+1, err)
				}
			} else {
				draft = recurrentMoEPromptDraft(history, draftLimit)
			}
			if len(draft) > 0 {
				if g := opts.recurrentMoEGrammar; g != nil {
					// Greedy verification consumes the accepted prefix and returns
					// one unconsumed bonus token. A masked bonus needs scalar logits
					// at the original boundary, so roll back both state machines.
					if g.validDraft(draft[:1], opts.Tokenizer, int32(m.cfg.EndToken), opts.StopTokenIDs) {
						restore, saveErr := device.delta.(recurrentMoEPromptCheckpointer).CheckpointResidentPrompt()
						if saveErr != nil {
							return result, saveErr
						}
						before := state.clonePromptState()
						pending, err = m.verifyPromptDraft(token, draft, state, device, verifier)
						if err == nil && len(pending) > 0 && !g.validDraft(pending, opts.Tokenizer, int32(m.cfg.EndToken), opts.StopTokenIDs) {
							pending, state = nil, before
							if err = restore(); err != nil {
								return result, fmt.Errorf("restore masked RecurrentMoE draft: %w", err)
							}
						}
					}
				} else {
					pending, err = m.verifyPromptDraft(token, draft, state, device, verifier)
				}
				if err != nil {
					return result, fmt.Errorf("verify draft after token %d: %w", i+1, err)
				}
				if len(pending) > 0 {
					if usedDFlash && dflashCtrl != nil {
						dflashCtrl.Observe(len(draft), len(pending)-1)
					}
					continue
				}
			}
			if device.mtp != nil || device.dflash != nil {
				// The scalar fallback advances beyond the draft boundary.
				verifier = nil
			}
		}
		if tryTail && semantic.root != nil && len(result.GeneratedTokens) == semantic.start+1 {
			tryTail = false
			pending, err = m.verifySemanticTail(ctx, semantic, opts.recurrentMoEGrammar, rawText.String(), result.GeneratedTokens,
				limit-i-1, len(logits), int32(m.cfg.EndToken), opts.StopTokenIDs, state, device, continuation, shared)
			if err != nil {
				return result, fmt.Errorf("verify semantic draft: %w", err)
			}
			if len(pending) > 0 {
				// The remaining work is emission only. No turn checkpoint is needed.
				verifiedTail = true
				continue
			}
		}
		if n := min(block, limit-i-1); continuation != nil && n >= 2 {
			pending, err = m.semanticContinuation(ctx, semantic, opts.recurrentMoEGrammar, rawText.String(),
				result.GeneratedTokens, n, int32(m.cfg.EndToken), opts.StopTokenIDs, logits, state, device, continuation, shared)
			if err != nil {
				return result, fmt.Errorf("decode continuation at %d: %w", i+1, err)
			}
			if len(pending) > 0 {
				continue
			}
		}
		nextLogits := logits
		if semantic != nil {
			if id, ok := semantic.forced(rawText.String(), result.GeneratedTokens, opts.recurrentMoEGrammar, len(logits), int32(m.cfg.EndToken), opts.StopTokenIDs); ok {
				// The normal pending-token path commits the grammar exactly
				// once. Still run every layer and update the resident state.
				pending = append(pending, id)
				nextLogits = nil
			}
		}
		if err := m.forwardToken(int(token), state, nextLogits, device, greedy); err != nil {
			return result, fmt.Errorf("decode token %d: %w", i+1, err)
		}
		if evidence != nil || semantic != nil {
			// forwardToken allocates a fresh mixed vector. Keep this turn's
			// reference across shared.yield, which can run another decoder.
			evidenceHidden = device.lastMixed
		}
	}
	return result, nil
}

type recurrentMoEPromptCheckpointer interface {
	CheckpointResidentPrompt() (func() error, error)
}

// A retry checkpoint can rewind the same session repeatedly while its
// immutable prompt and allocations remain intact. Ordinary prompt
// checkpoints are single use, including those used by draft verification.
type recurrentMoERetryCheckpointer interface {
	CheckpointResidentRetry(position int) (restore func() error, hostBytes int, err error)
}

func (d *recurrentMoEDeviceDecode) dropPromptRestore() {
	d.promptRestore = nil
	d.retryBytes = 0
}

type recurrentMoEDeviceDecode struct {
	captureMixed     bool
	lastMixed        []float32
	promptMixed      []float32
	promptRestore    func() error
	retryBytes       int
	promptBoundary   *RecurrentMoETextState
	delta            backend.DeltaNetDecodeSession
	linear           backend.DeltaNetLayerDecodeSession
	indexed          backend.IndexedAttentionDecodeSession
	routed           backend.RecurrentMoERoutedDecodeSession
	greedyReadout    backend.RecurrentMoEGreedyReadoutSession
	mtp              backend.RecurrentMoEMTPSession
	dflash           backend.RecurrentMoEDFlashSession
	rotary           *recurrentMoEAttention
	pleLayers        []int
	pleInputs        [][]float32
	verifyRotary     []float32
	verifyPLE        [][]float32
	verifyPLEFlat    []float32
	dflashCtxScratch []float32
}

func (m *RecurrentMoETextModel) startDeviceDecode(state *RecurrentMoETextState, capacity int, zero backend.DeltaNetZeroDecodeExecutor) (*recurrentMoEDeviceDecode, error) {
	var delta []backend.DeltaNetBoundary
	var layers []int
	for layer, s := range state.layers {
		if s.linear != nil {
			if zero != nil {
				layers = append(layers, layer)
				continue
			}
			delta = append(delta, backend.DeltaNetBoundary{Layer: layer, Convolution: s.linear.conv, Recurrent: s.linear.recurrent})
		}
	}
	var session backend.DeltaNetDecodeSession
	var err error
	if zero != nil {
		session, err = zero.StartZeroDeltaNetDecode(layers)
	} else {
		session, err = m.denseDecode.StartDeltaNetDecode(delta)
	}
	if err != nil {
		return nil, err
	}
	device := &recurrentMoEDeviceDecode{delta: session}
	device.linear, _ = session.(backend.DeltaNetLayerDecodeSession)
	indexed, ok := session.(backend.IndexedAttentionDecodeSession)
	if !ok {
		return device, nil
	}
	var kv []backend.IndexedAttentionBoundary
	for i, layer := range m.layers {
		if layer.attention == nil {
			continue
		}
		a := layer.attention
		if capacity > m.residentAttentionLimit(a) {
			return device, nil
		}
		cache := &state.layers[i].attention
		kv = append(kv, backend.IndexedAttentionBoundary{Layer: i, Keys: cache.keys, Values: cache.values})
	}
	if len(kv) != 0 {
		ready, err := indexed.LoadIndexedAttentionContext(kv, capacity)
		if err != nil {
			return nil, errors.Join(err, session.Close())
		}
		if ready {
			device.indexed = indexed
		}
	}
	if m.routedDecode != nil {
		if err := m.startRoutedDecode(device, state); err != nil {
			return nil, errors.Join(err, session.Close())
		}
	}
	return device, nil
}

func (m *RecurrentMoETextModel) startRoutedDecode(device *recurrentMoEDeviceDecode, state *RecurrentMoETextState) error {
	routed, ok := device.delta.(backend.RecurrentMoERoutedDecodeSession)
	if !ok {
		return fmt.Errorf("RecurrentMoE decode backend does not support resident routed layers")
	}
	var boundaries []backend.RecurrentMoEDecodePLEBoundary
	for i, layer := range m.layers {
		if layer.attention != nil {
			device.rotary = layer.attention
		}
		if layer.ple != nil {
			boundaries = append(boundaries, backend.RecurrentMoEDecodePLEBoundary{Layer: i, History: state.layers[i].ple.conv})
		}
	}
	ready, err := routed.StartRoutedDecode(boundaries, m.cfg.NormalizeTopK == nil || *m.cfg.NormalizeTopK)
	if err != nil || !ready {
		return err
	}
	device.routed = routed
	if m.deviceReadout {
		device.greedyReadout, _ = routed.(backend.RecurrentMoEGreedyReadoutSession)
	}
	for _, boundary := range boundaries {
		device.pleLayers = append(device.pleLayers, boundary.Layer)
		device.pleInputs = append(device.pleInputs, make([]float32, m.layers[boundary.Layer].ple.embedWidth))
	}
	return nil
}

func (m *RecurrentMoETextModel) preparePrompt(ctx context.Context, prompt []int32, cache *recurrentMoEPromptCache,
	snapshot *recurrentMoEPromptSnapshot) (*RecurrentMoETextState, []float32, error) {
	if snapshot != nil && len(snapshot.tokens) == len(prompt) {
		return nil, snapshot.logits, nil
	}
	logits := make([]float32, m.cfg.VocabSize)
	var state *RecurrentMoETextState
	if snapshot == nil {
		state = m.NewState()
	} else {
		state = snapshot.state.clonePromptState()
	}
	blockSize := max(1, m.prefillBlockSize)
	for i := state.position; i < len(prompt); {
		if err := ctx.Err(); err != nil {
			return nil, nil, err
		}
		end := min(i+blockSize, len(prompt))
		var out []float32
		if end == len(prompt) {
			out = logits
		}
		if err := m.prefillBlock(ctx, prompt[i:end], state, out); err != nil {
			return nil, nil, fmt.Errorf("prefill token %d: %w", i, err)
		}
		if end < len(prompt) && len(prompt)-end <= blockSize {
			cache.remember(prompt[:end], state, nil)
		}
		i = end
	}
	cache.remember(prompt, state, logits)
	return state, logits, nil
}

// Before this append there was no stop. Include enough of the prior
// suffix to find any stop spanning the boundary.
func trimRecurrentMoEStopString(text string, previous int, stops []string) (string, bool) {
	maxStop := 0
	for _, stop := range stops {
		maxStop = max(maxStop, len(stop))
	}
	if maxStop == 0 {
		return text, false
	}
	start := max(0, previous-maxStop+1)
	trimmed, found := trimStopString(text[start:], stops)
	if !found {
		return text, false
	}
	return text[:start+len(trimmed)], true
}

// recurrentMoEStreamPrefix holds back incomplete runes and possible stop
// prefixes. Until UTF-8 repair changes the bytes, sent is a raw prefix.
type recurrentMoEStreamCursor struct {
	sent     string
	repaired bool
}

func (c *recurrentMoEStreamCursor) next(text string, stops []string, final bool) string {
	if !c.repaired && len(text) >= len(c.sent) {
		suffix := text[len(c.sent):]
		cand := recurrentMoEStreamPrefix(suffix, stops, final)
		if strings.HasPrefix(suffix, cand) {
			c.sent = text[:len(c.sent)+len(cand)]
			return cand
		}
	}

	// Invalid byte runs can span chunks. Preserve the original replacement
	// and emission rules once byte offsets no longer match.
	c.repaired = true
	full := recurrentMoEStreamPrefix(text, stops, final)
	if !strings.HasPrefix(full, c.sent) {
		return ""
	}
	delta := full[len(c.sent):]
	c.sent = full
	return delta
}

func recurrentMoEStreamPrefix(text string, stops []string, final bool) string {
	if final {
		return strings.ToValidUTF8(text, "\uFFFD")
	}
	hold := 0
	for _, stop := range stops {
		for n := min(len(stop)-1, len(text)); n > hold; n-- {
			if strings.HasSuffix(text, stop[:n]) {
				hold = n
				break
			}
		}
	}
	text = text[:len(text)-hold]
	if utf8.ValidString(text) {
		return text
	}
	for offset := 0; offset < len(text); {
		if !utf8.FullRuneInString(text[offset:]) {
			return strings.ToValidUTF8(text[:offset], "\uFFFD")
		}
		_, size := utf8.DecodeRuneInString(text[offset:])
		offset += size
	}
	return strings.ToValidUTF8(text, "\uFFFD")
}
