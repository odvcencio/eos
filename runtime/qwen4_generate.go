package eosruntime

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"slices"
	"strings"
	"unicode/utf8"

	"m31labs.dev/eos/runtime/backend"
)

// Generate runs an independent Qwen4 sequence and emits decoded chunks as
// soon as they can be delivered without revealing a stop string or partial rune.
func (m *Qwen4TextModel) Generate(ctx context.Context, prompt []int32, opts GenerateOptions, emit func(string) error) (GenerateResult, error) {
	return m.generate(ctx, prompt, opts, emit, nil, nil)
}

func (m *Qwen4TextModel) generate(ctx context.Context, prompt []int32, opts GenerateOptions, emit func(string) error,
	cache *qwen4PromptCache, snapshot *qwen4PromptSnapshot) (result GenerateResult, runErr error) {
	if len(prompt) == 0 || opts.Tokenizer == nil {
		return GenerateResult{}, fmt.Errorf("Qwen4 generation requires prompt tokens and tokenizer")
	}
	limit := opts.MaxNewTokens
	if limit <= 0 {
		limit = 64
	}
	if len(prompt) > m.cfg.MaxPositions || limit > m.cfg.MaxPositions-len(prompt) {
		return GenerateResult{}, fmt.Errorf("Qwen4 request exceeds the model context")
	}
	mtpWidth := m.mtpDraftTokens
	if m.batch != nil && snapshot == nil && (cache == nil || cache.limit <= 0) {
		return m.batch.submit(ctx, prompt, opts, limit, mtpWidth, emit)
	}
	return m.generateSerial(ctx, prompt, opts, limit, mtpWidth, emit, cache, snapshot)
}

func (m *Qwen4TextModel) generateSerial(ctx context.Context, prompt []int32, opts GenerateOptions, limit, mtpWidth int,
	emit func(string) error, cache *qwen4PromptCache, snapshot *qwen4PromptSnapshot) (result GenerateResult, runErr error) {
	var device *qwen4DeviceDecode
	defer func() {
		if device != nil {
			if err := device.delta.Close(); err != nil {
				runErr = errors.Join(runErr, fmt.Errorf("close Qwen4 CUDA decode: %w", err))
			}
		}
	}()
	var state *Qwen4TextState
	var logits []float32
	var err error
	var deviceCap int
	if m.residentPrefill && snapshot == nil {
		enableMTP := mtpWidth > 0 && opts.Temperature <= 0 && limit >= 3 && (cache == nil || cache.limit <= 0)
		state, logits, device, deviceCap, err = m.prepareResidentPromptWithCache(ctx, prompt, len(prompt)+limit-1, enableMTP, cache)
		if err != nil {
			return GenerateResult{}, err
		}
		if device != nil && cache != nil && cache.limit > 0 && !enableMTP {
			cache.rememberResident(m, prompt, state, logits, device, deviceCap, m.residentSessionBytes(deviceCap), true)
		}
	}
	if logits == nil {
		state, logits, err = m.preparePrompt(ctx, prompt, cache, snapshot)
		if err != nil {
			return GenerateResult{}, err
		}
	}
	result = GenerateResult{PromptTokens: prompt, GeneratedTokens: make([]int32, 0, limit), StopReason: "max_tokens"}
	rng := rand.New(rand.NewSource(opts.Seed))
	var rawText strings.Builder
	emitted := ""
	var nextGreedy int32
	var greedy *int32
	if _, ok := m.vocabHead.(qwen4GreedyVocabHead); ok && opts.Temperature <= 0 {
		greedy = &nextGreedy
	}
	var verifier backend.Qwen4DraftSession
	var dflashCtrl *qwen4DFlashController
	var history, pending []int32
	if m.draftRead != nil && greedy != nil && device != nil && device.greedyReadout != nil &&
		(device.dflash != nil || m.mtpDraftTokens == 0 || device.mtp != nil) {
		verifier, _ = device.delta.(backend.Qwen4DraftSession)
		if verifier != nil && (device.dflash == nil || m.dflashPromptLookup) && device.mtp == nil {
			history = append(make([]int32, 0, len(prompt)+limit), prompt...)
		}
		if verifier != nil && device.dflash != nil && m.dflashAdaptive {
			dflashCtrl = newQwen4DFlashController(m.dflashBlockSize)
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
		token := nextGreedy
		if len(pending) > 0 {
			token, pending = pending[0], pending[1:]
		} else if i == 0 || greedy == nil {
			for id, value := range logits {
				if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
					return result, fmt.Errorf("Qwen4 vocabulary logit %d is non-finite", id)
				}
			}
			token = sampleLogits(logits, opts.Temperature, opts.TopK, opts.TopP, rng)
		}
		result.GeneratedTokens = append(result.GeneratedTokens, token)
		if history != nil {
			history = append(history, token)
		}
		var matched bool
		stop := token == int32(m.cfg.EndToken) || slices.Contains(opts.StopTokenIDs, token)
		if !stop || !opts.KeepSpecialTokens {
			rawText.WriteString(opts.Tokenizer.DecodeWithOptions(result.GeneratedTokens[len(result.GeneratedTokens)-1:], !opts.KeepSpecialTokens))
		}
		result.GeneratedText, matched = trimStopString(rawText.String(), opts.StopStrings)
		final := i+1 == limit || stop || matched
		if emitCh != nil {
			visible := qwen4StreamPrefix(result.GeneratedText, opts.StopStrings, final)
			if len(visible) > len(emitted) && strings.HasPrefix(visible, emitted) {
				emitCh <- visible[len(emitted):]
				emitted = visible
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
			if cache != nil && cache.limit > 0 && device != nil && deviceCap > 0 && state != nil && !state.failed &&
				len(pending) == 0 && len(result.GeneratedTokens) > 1 &&
				state.position == len(prompt)+len(result.GeneratedTokens)-1 {
				cachedTokens := make([]int32, 0, state.position)
				cachedTokens = append(cachedTokens, prompt...)
				cachedTokens = append(cachedTokens, result.GeneratedTokens[:len(result.GeneratedTokens)-1]...)
				if cache.rememberResident(m, cachedTokens, state, nil, device, deviceCap, m.residentSessionBytes(deviceCap), false) {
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
				return result, fmt.Errorf("start Qwen4 CUDA decode: %w", err)
			}
		}
		if draftLimit := min(backend.Qwen4MaxDraftTokens, m.prefillBlockSize-1, limit-i-2); verifier != nil && draftLimit > 0 {
			var draft []int32
			var draftTree backend.Qwen4DraftTree
			usedDFlash := false
			if device.dflash != nil {
				if m.dflashPromptLookup && history != nil {
					if pl := qwen4PromptDraft(history, draftLimit); len(pl) >= 4 {
						draft = pl
					}
				}
				if len(draft) == 0 {
					dfLimit := draftLimit
					if dflashCtrl != nil {
						dfLimit = dflashCtrl.NextDraftCount(draftLimit)
					}
					if treeVerifier, ok := verifier.(backend.Qwen4DraftTreeSession); ok && (m.dflashTree == "1fork" || m.dflashTree == "auto") && dfLimit >= 3 {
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
				draft = qwen4PromptDraft(history, draftLimit)
			}
			if len(draft) > 0 {
				pending, err = m.verifyPromptDraft(token, draft, state, device, verifier)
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
		if err := m.forwardToken(int(token), state, logits, device, greedy); err != nil {
			return result, fmt.Errorf("decode token %d: %w", i+1, err)
		}
	}
	return result, nil
}

type qwen4DeviceDecode struct {
	delta            backend.DeltaNetDecodeSession
	linear           backend.DeltaNetLayerDecodeSession
	indexed          backend.IndexedAttentionDecodeSession
	routed           backend.Qwen4RoutedDecodeSession
	greedyReadout    backend.Qwen4GreedyReadoutSession
	mtp              backend.Qwen4MTPSession
	dflash           backend.Qwen4DFlashSession
	rotary           *qwen4Attention
	pleLayers        []int
	pleInputs        [][]float32
	verifyRotary     []float32
	verifyPLE        [][]float32
	verifyPLEFlat    []float32
	dflashCtxScratch []float32
}

func (m *Qwen4TextModel) startDeviceDecode(state *Qwen4TextState, capacity int, zero backend.DeltaNetZeroDecodeExecutor) (*qwen4DeviceDecode, error) {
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
	device := &qwen4DeviceDecode{delta: session}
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

func (m *Qwen4TextModel) startRoutedDecode(device *qwen4DeviceDecode, state *Qwen4TextState) error {
	routed, ok := device.delta.(backend.Qwen4RoutedDecodeSession)
	if !ok {
		return fmt.Errorf("Qwen4 decode backend does not support resident routed layers")
	}
	var boundaries []backend.Qwen4DecodePLEBoundary
	for i, layer := range m.layers {
		if layer.attention != nil {
			device.rotary = layer.attention
		}
		if layer.ple != nil {
			boundaries = append(boundaries, backend.Qwen4DecodePLEBoundary{Layer: i, History: state.layers[i].ple.conv})
		}
	}
	ready, err := routed.StartRoutedDecode(boundaries, m.cfg.NormalizeTopK == nil || *m.cfg.NormalizeTopK)
	if err != nil || !ready {
		return err
	}
	device.routed = routed
	if m.deviceReadout {
		device.greedyReadout, _ = routed.(backend.Qwen4GreedyReadoutSession)
	}
	for _, boundary := range boundaries {
		device.pleLayers = append(device.pleLayers, boundary.Layer)
		device.pleInputs = append(device.pleInputs, make([]float32, m.layers[boundary.Layer].ple.embedWidth))
	}
	return nil
}

func (m *Qwen4TextModel) preparePrompt(ctx context.Context, prompt []int32, cache *qwen4PromptCache,
	snapshot *qwen4PromptSnapshot) (*Qwen4TextState, []float32, error) {
	if snapshot != nil && len(snapshot.tokens) == len(prompt) {
		return nil, snapshot.logits, nil
	}
	logits := make([]float32, m.cfg.VocabSize)
	var state *Qwen4TextState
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

func qwen4StreamPrefix(text string, stops []string, final bool) string {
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
