package qwen3tts

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"strings"
	"time"
)

// SynthesizeBatchResult holds the generated PCM audio, discrete RVQ codes,
// and timing diagnostics for one utterance in a SynthesizeBatch call.
type SynthesizeBatchResult struct {
	PCM   []int16
	Codes []int32
	Stats SynthesisStats
}

type batchUttState struct {
	origIdx        int
	req            SynthesisRequest
	prompt         *BuiltPrompt
	negPrompt      *BuiltPrompt
	useCFG         bool
	cfgScale       float64
	doSample       bool
	temperature    float64
	topK           int
	topP           float64
	minP           float64
	repPenalty     float64
	subDoSample    bool
	subTemperature float64
	subTopK        int
	subTopP        float64
	subMinP        float64
	maxNew         int
	minNew         int
	firstChunk     int
	chunkFrames    int
	leftCtx        int
	xfadeMax       int
	seed           uint64
	rng            *rand.Rand
	cachedTokens   int

	posSlot      int
	negSlot      int
	step         int
	done         bool
	reachedEOS   bool
	logits       []float32
	negLogits    []float32
	pastHidden   []float32
	nextEmbed    []float32
	nextEmbedNeg []float32
	allCodes     []int32
	seenEpoch    []uint32
	seenList     []int32
}

// SynthesizeBatch synthesizes multiple utterances concurrently, packing up to
// MaxBatchSlots() Talker KV streams (2 slots per CFG utterance, 1 slot per
// non-CFG utterance) through a single ForwardEmbeddingsBatch call per audio
// frame. Utterances retire immediately upon EOS or MaxNewTokens.
//
// Falls back cleanly to sequential Synthesize when EOS_Q3T_NO_BATCH=1,
// len(reqs) <= 1, or the Talker backend does not implement MultiBatchStepper.
func (e *Engine) SynthesizeBatch(ctx context.Context, reqs []SynthesisRequest) ([]SynthesizeBatchResult, error) {
	if len(reqs) == 0 {
		return nil, nil
	}
	results := make([]SynthesizeBatchResult, len(reqs))

	runSequential := func() ([]SynthesizeBatchResult, error) {
		for i, req := range reqs {
			pcm, codes, stats, err := e.Synthesize(ctx, req)
			if err != nil {
				return nil, fmt.Errorf("batch item %d: %w", i, err)
			}
			results[i] = SynthesizeBatchResult{PCM: pcm, Codes: codes, Stats: stats}
		}
		return results, nil
	}

	if len(reqs) == 1 || os.Getenv("EOS_Q3T_NO_BATCH") == "1" {
		return runSequential()
	}

	e.mu.Lock()
	mb, hasMB := e.talker.(MultiBatchStepper)
	maxSlots := 0
	if hasMB {
		maxSlots = mb.MaxBatchSlots()
	}
	e.mu.Unlock()
	if !hasMB || maxSlots < 2 {
		return runSequential()
	}

	// Pre-resolve ref audio features outside e.mu, matching Synthesize.
	resolvedReqs := make([]SynthesisRequest, len(reqs))
	for i, req := range reqs {
		if req.FirstChunkFrames == 0 && req.ChunkFrames == 0 {
			req.FirstChunkFrames = DefaultBatchChunkFrames
			req.ChunkFrames = DefaultBatchChunkFrames
		}
		if strings.TrimSpace(req.RefAudio) != "" {
			if len(req.RefSpeakerEmbedding) == 0 {
				emb, err := e.ExtractSpeakerEmbeddingFromWAV(req.RefAudio)
				if err != nil {
					return nil, fmt.Errorf("batch item %d ref speaker: %w", i, err)
				}
				req.RefSpeakerEmbedding = emb
			}
			if req.RefText != "" && !req.XVectorOnly && len(req.RefCode) == 0 && e.HasCodecEncoder() {
				codes, frames, err := e.ExtractRefCodesFromWAV(req.RefAudio)
				if err != nil {
					return nil, fmt.Errorf("batch item %d ref codes: %w", i, err)
				}
				req.RefCode = codes
				req.RefFrames = frames
			} else if len(req.RefCode) == 0 {
				req.XVectorOnly = true
			}
		}
		resolvedReqs[i] = req
	}

	// Build prompts and determine slot needs per utterance.
	states := make([]*batchUttState, len(resolvedReqs))
	cfg := e.cfg
	tc := &cfg.Talker
	gc := &cfg.Generation
	H := tc.HiddenSize
	numGroups := tc.NumCodeGroups

	for i, req := range resolvedReqs {
		nonStreaming := true
		if cfg.TTSModelType == "base" {
			nonStreaming = false
		}
		if req.NonStreamingMode != nil {
			nonStreaming = *req.NonStreamingMode
		}
		prompt, err := BuildPrompt(cfg, &e.weights.Talker, e.tokenizer, PromptRequest{
			Text:                req.Text,
			Language:            req.Language,
			Speaker:             req.Speaker,
			Instruct:            req.Instruct,
			NonStreamingMode:    nonStreaming,
			RefText:             req.RefText,
			RefCode:             req.RefCode,
			RefFrames:           req.RefFrames,
			RefSpeakerEmbedding: req.RefSpeakerEmbedding,
			XVectorOnly:         req.XVectorOnly,
		})
		if err != nil {
			return nil, fmt.Errorf("batch item %d prompt: %w", i, err)
		}

		cfgScale := pickFloat(req.CFGScale, nil, 1.0)
		useCFG := cfgScale > 1.0 && cfg.SupportsInstruct() && (req.Instruct != "" || req.NegInstruct != "")
		var negPrompt *BuiltPrompt
		if useCFG {
			negPrompt, err = BuildPrompt(cfg, &e.weights.Talker, e.tokenizer, PromptRequest{
				Text:                req.Text,
				Language:            req.Language,
				Speaker:             req.Speaker,
				Instruct:            req.NegInstruct,
				NonStreamingMode:    nonStreaming,
				RefText:             req.RefText,
				RefCode:             req.RefCode,
				RefFrames:           req.RefFrames,
				RefSpeakerEmbedding: req.RefSpeakerEmbedding,
				XVectorOnly:         req.XVectorOnly,
			})
			if err != nil {
				return nil, fmt.Errorf("batch item %d CFG negative prompt: %w", i, err)
			}
		}

		maxNew := req.MaxNewTokens
		if maxNew <= 0 {
			if gc.MaxNewTokens != nil && *gc.MaxNewTokens > 0 {
				maxNew = *gc.MaxNewTokens
			} else {
				maxNew = DefaultMaxNewTokens
			}
		}
		minNew := req.MinNewTokens
		if minNew <= 0 {
			minNew = DefaultMinNewTokens
		}
		firstChunk := req.FirstChunkFrames
		if firstChunk <= 0 {
			firstChunk = DefaultFirstChunkFrames
		}
		chunkFrames := req.ChunkFrames
		if chunkFrames <= 0 {
			chunkFrames = DefaultChunkFrames
		}
		leftCtx := req.LeftContextFrames
		if leftCtx < 0 {
			leftCtx = 0
		} else if leftCtx == 0 && req.FirstChunkFrames == 0 && req.ChunkFrames == 0 {
			leftCtx = DefaultLeftContext
		}
		xfadeMax := req.CrossfadeSamples
		if xfadeMax == 0 {
			xfadeMax = DefaultCrossfadeSamples
		} else if xfadeMax < 0 {
			xfadeMax = 0
		}
		seed := req.Seed
		if seed == 0 {
			seed = 42
		}
		initFrames := maxNew
		if initFrames > 512 {
			initFrames = 512
		}

		st := &batchUttState{
			origIdx:        i,
			req:            req,
			prompt:         prompt,
			negPrompt:      negPrompt,
			useCFG:         useCFG,
			cfgScale:       cfgScale,
			doSample:       pickBool(req.DoSample, gc.DoSample, true),
			temperature:    pickFloat(req.Temperature, gc.Temperature, 0.9),
			topK:           pickInt(req.TopK, gc.TopK, 50),
			topP:           pickFloat(req.TopP, gc.TopP, 1.0),
			minP:           pickFloat(req.MinP, nil, 0.0),
			repPenalty:     pickFloat(req.RepetitionPenalty, gc.RepetitionPenalty, 1.05),
			subDoSample:    pickBool(req.SubtalkerDoSample, gc.SubtalkerDoSample, true),
			subTemperature: pickFloat(req.SubtalkerTemperature, gc.SubtalkerTemperature, 0.9),
			subTopK:        pickInt(req.SubtalkerTopK, gc.SubtalkerTopK, 50),
			subTopP:        pickFloat(req.SubtalkerTopP, gc.SubtalkerTopP, 1.0),
			subMinP:        pickFloat(req.SubtalkerMinP, nil, 0.0),
			maxNew:         maxNew,
			minNew:         minNew,
			firstChunk:     firstChunk,
			chunkFrames:    chunkFrames,
			leftCtx:        leftCtx,
			xfadeMax:       xfadeMax,
			seed:           seed,
			rng:            rand.New(rand.NewPCG(seed, 0x9e3779b97f4a7c15)),
			posSlot:        -1,
			negSlot:        -1,
			nextEmbed:      make([]float32, H),
			allCodes:       make([]int32, 0, initFrames*numGroups),
			seenEpoch:      make([]uint32, tc.VocabSize),
		}
		if useCFG {
			st.nextEmbedNeg = make([]float32, H)
		}
		states[i] = st
	}

	// Partition requests into waves fitting within maxSlots.
	idx := 0
	for idx < len(states) {
		waveStart := idx
		slotsUsed := 0
		for idx < len(states) {
			need := 1
			if states[idx].useCFG {
				need = 2
			}
			if slotsUsed > 0 && slotsUsed+need > maxSlots {
				break
			}
			if need > maxSlots {
				// Impossible unless maxSlots < 2, already handled.
				break
			}
			states[idx].posSlot = slotsUsed
			slotsUsed++
			if states[idx].useCFG {
				states[idx].negSlot = slotsUsed
				slotsUsed++
			}
			idx++
		}
		wave := states[waveStart:idx]
		if len(wave) == 1 {
			r := resolvedReqs[wave[0].origIdx]
			pcm, codes, stats, err := e.Synthesize(ctx, r)
			if err != nil {
				return nil, fmt.Errorf("batch item %d: %w", wave[0].origIdx, err)
			}
			results[wave[0].origIdx] = SynthesizeBatchResult{PCM: pcm, Codes: codes, Stats: stats}
			continue
		}
		if err := e.runBatchWave(ctx, mb, wave, slotsUsed, results); err != nil {
			return nil, err
		}
	}
	return results, nil
}

func (e *Engine) runBatchWave(
	ctx context.Context,
	mb MultiBatchStepper,
	wave []*batchUttState,
	totalSlots int,
	results []SynthesizeBatchResult,
) error {
	e.mu.Lock()
	defer e.mu.Unlock()

	waveStart := time.Now()
	cfg := e.cfg
	tc := &cfg.Talker
	H := tc.HiddenSize
	numGroups := tc.NumCodeGroups
	vocabSize := tc.VocabSize
	supStart := vocabSize - 1024
	if supStart < 0 {
		supStart = 0
	}
	negInf := float32(math.Inf(-1))
	sampleRate := cfg.SpeechTok.OutputSampleRate
	if sampleRate <= 0 {
		sampleRate = DefaultSampleRate
	}
	totalUpsample := cfg.SpeechTok.DecodeUpsampleRate
	if totalUpsample <= 0 {
		totalUpsample = cfg.SpeechTok.DecoderConfig.TotalUpsample()
	}

	if err := mb.EnsureBatchSlots(totalSlots); err != nil {
		return fmt.Errorf("ensure batch slots (%d): %w", totalSlots, err)
	}
	defer func() {
		_ = mb.SetActiveCache(0)
	}()

	// 1. Prefill each utterance's positive prompt (and negative CFG prompt if enabled).
	for _, u := range wave {
		if err := ctx.Err(); err != nil {
			return err
		}
		cacheKey := prefixCacheKey{
			Speaker:  u.prompt.PrefixKey.Speaker,
			Language: u.prompt.PrefixKey.Language,
			Instruct: u.prompt.PrefixKey.Instruct,
		}
		if len(u.req.RefSpeakerEmbedding) > 0 {
			cacheKey.RefSpkSHA = hashFloat32Slice(u.req.RefSpeakerEmbedding)
		}
		if err := mb.SetActiveCache(u.posSlot); err != nil {
			return err
		}
		if entry, ok := e.prefixCache[cacheKey]; ok {
			if err := e.talker.Restore(entry.snap); err == nil {
				u.cachedTokens = entry.tokens
			} else {
				mb.ResetCache(u.posSlot)
			}
		} else {
			mb.ResetCache(u.posSlot)
			if u.prompt.PrefixTokens > 0 {
				if _, _, err := e.talker.ForwardEmbeddings(u.prompt.PrefixEmbeds, false); err != nil {
					return fmt.Errorf("batch item %d prefix prefill: %w", u.origIdx, err)
				}
				if snap, err := e.talker.Snapshot(); err == nil {
					e.storePrefixSnapshot(cacheKey, snap, u.prompt.PrefixTokens)
				}
			}
		}
		logits, hidden, err := e.talker.ForwardEmbeddings(u.prompt.SuffixEmbeds, true)
		if err != nil {
			return fmt.Errorf("batch item %d suffix prefill: %w", u.origIdx, err)
		}
		u.logits = logits
		u.pastHidden = hidden

		if u.useCFG {
			if err := mb.SetActiveCache(u.negSlot); err != nil {
				return err
			}
			mb.ResetCache(u.negSlot)
			if u.negPrompt.PrefixTokens > 0 {
				if _, _, err := e.talker.ForwardEmbeddings(u.negPrompt.PrefixEmbeds, false); err != nil {
					return fmt.Errorf("batch item %d cfg negative prefix prefill: %w", u.origIdx, err)
				}
			}
			negLogits, _, err := e.talker.ForwardEmbeddings(u.negPrompt.SuffixEmbeds, true)
			if err != nil {
				return fmt.Errorf("batch item %d cfg negative suffix prefill: %w", u.origIdx, err)
			}
			u.negLogits = negLogits
		}
	}

	// Reusable per-step buffers.
	if cap(e.frameCodesBuf) < numGroups {
		e.frameCodesBuf = make([]int32, numGroups)
	}
	frameCodes := e.frameCodesBuf[:numGroups]
	activeSlots := make([]int, 0, totalSlots)
	batchEmbeds := make([]float32, 0, totalSlots*H)
	activeUtts := make([]*batchUttState, 0, len(wave))
	activeIsNeg := make([]bool, 0, totalSlots)

	// 2. Batched autoregressive decode loop with immediate EOS retirement.
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		activeSlots = activeSlots[:0]
		batchEmbeds = batchEmbeds[:0]
		activeUtts = activeUtts[:0]
		activeIsNeg = activeIsNeg[:0]

		for _, u := range wave {
			if u.done {
				continue
			}
			logits := u.logits
			if u.useCFG && len(u.negLogits) == len(logits) {
				var eosLogit float32
				eosID := int(tc.CodecEOSTokenID)
				hasEOS := eosID >= 0 && eosID < len(logits)
				if hasEOS {
					eosLogit = logits[eosID]
				}
				scale := float32(u.cfgScale)
				for i := range logits {
					logits[i] = u.negLogits[i] + scale*(logits[i]-u.negLogits[i])
				}
				if hasEOS {
					logits[eosID] = eosLogit
				}
			}
			if u.repPenalty != 1.0 && u.repPenalty > 0 {
				p := float32(u.repPenalty)
				for _, tokID := range u.seenList {
					if int(tokID) < len(logits) {
						if logits[tokID] < 0 {
							logits[tokID] *= p
						} else {
							logits[tokID] /= p
						}
					}
				}
			}
			supEnd := len(logits)
			if vocabSize < supEnd {
				supEnd = vocabSize
			}
			for id := supStart; id < supEnd; id++ {
				if int32(id) != tc.CodecEOSTokenID {
					logits[id] = negInf
				}
			}
			if u.step < u.minNew && int(tc.CodecEOSTokenID) < len(logits) {
				logits[tc.CodecEOSTokenID] = negInf
			}

			var code0 int32
			code0, e.sampleCands, e.sampleProbs = sampleLogitsWithMinPInto(logits, u.doSample, u.temperature, u.topK, u.topP, u.minP, u.rng, e.sampleCands, e.sampleProbs)
			if code0 == tc.CodecEOSTokenID {
				u.reachedEOS = true
				u.done = true
				continue
			}
			if code0 >= 0 && int(code0) < len(u.seenEpoch) && u.seenEpoch[code0] == 0 {
				u.seenEpoch[code0] = 1
				u.seenList = append(u.seenList, code0)
			}
			frameCodes[0] = code0

			usedFastSum := false
			if e.cpFast != nil {
				var subSeed uint64
				if u.subDoSample {
					subSeed = u.rng.Uint64()
				}
				var sumDst []float32
				if u.step+1 < u.maxNew {
					sumDst = u.nextEmbed
					usedFastSum = true
				}
				if err := e.cpFast.PredictFrame(u.pastHidden, code0, frameCodes[1:], sumDst, u.subDoSample, u.subTemperature, u.subTopK, u.subTopP, subSeed); err != nil {
					return fmt.Errorf("batch item %d code predictor: %w", u.origIdx, err)
				}
			} else {
				if err := e.predictSubCodes(u.pastHidden, code0, frameCodes[1:], u.subDoSample, u.subTemperature, u.subTopK, u.subTopP, u.subMinP, u.rng); err != nil {
					return fmt.Errorf("batch item %d code predictor: %w", u.origIdx, err)
				}
			}

			u.allCodes = append(u.allCodes, frameCodes...)
			if u.step+1 >= u.maxNew {
				u.done = true
				continue
			}

			if !usedFastSum {
				clear(u.nextEmbed)
				if err := e.weights.Talker.CodecEmbedding.AddInto(u.nextEmbed, code0); err != nil {
					return err
				}
				for g := 1; g < numGroups; g++ {
					if err := e.weights.Talker.CodePredictor.CodecEmbedding[g-1].AddInto(u.nextEmbed, frameCodes[g]); err != nil {
						return err
					}
				}
			}
			if u.useCFG {
				copy(u.nextEmbedNeg, u.nextEmbed)
			}
			if u.step < u.prompt.TrailingLen {
				tRow := u.prompt.TrailingText[u.step*H : (u.step+1)*H]
				for d := 0; d < H; d++ {
					u.nextEmbed[d] += tRow[d]
				}
			} else {
				for d := 0; d < H; d++ {
					u.nextEmbed[d] += u.prompt.TTSPadEmbed[d]
				}
			}
			if u.useCFG {
				if u.step < u.negPrompt.TrailingLen {
					tRow := u.negPrompt.TrailingText[u.step*H : (u.step+1)*H]
					for d := 0; d < H; d++ {
						u.nextEmbedNeg[d] += tRow[d]
					}
				} else {
					for d := 0; d < H; d++ {
						u.nextEmbedNeg[d] += u.negPrompt.TTSPadEmbed[d]
					}
				}
			}
			u.step++

			activeSlots = append(activeSlots, u.posSlot)
			batchEmbeds = append(batchEmbeds, u.nextEmbed...)
			activeUtts = append(activeUtts, u)
			activeIsNeg = append(activeIsNeg, false)
			if u.useCFG {
				activeSlots = append(activeSlots, u.negSlot)
				batchEmbeds = append(batchEmbeds, u.nextEmbedNeg...)
				activeUtts = append(activeUtts, u)
				activeIsNeg = append(activeIsNeg, true)
			}
		}

		if len(activeSlots) == 0 {
			break
		}

		var outLogits, outHiddens []float32
		var err error
		if len(activeSlots) == 1 {
			if err := mb.SetActiveCache(activeSlots[0]); err != nil {
				return err
			}
			outLogits, outHiddens, err = e.talker.ForwardEmbeddings(batchEmbeds, true)
			if err != nil {
				return fmt.Errorf("batch single tail step: %w", err)
			}
		} else {
			outLogits, outHiddens, err = mb.ForwardEmbeddingsBatch(activeSlots, batchEmbeds, true)
			if err != nil {
				return fmt.Errorf("batch step (n=%d): %w", len(activeSlots), err)
			}
		}
		outV := len(outLogits) / len(activeSlots)
		for i, u := range activeUtts {
			lCopy := make([]float32, outV)
			copy(lCopy, outLogits[i*outV:(i+1)*outV])
			if activeIsNeg[i] {
				u.negLogits = lCopy
			} else {
				u.logits = lCopy
				hCopy := make([]float32, H)
				copy(hCopy, outHiddens[i*H:(i+1)*H])
				u.pastHidden = hCopy
			}
		}
	}

	// 3. Decode audio waveforms via Codec12HzDecoder matching talker.go chunking/crossfade.
	for _, u := range wave {
		pcm, err := e.decodeCodesOffline(u.req, u.allCodes, numGroups, totalUpsample, u.firstChunk, u.chunkFrames, u.leftCtx, u.xfadeMax)
		if err != nil {
			return fmt.Errorf("batch item %d codec decode: %w", u.origIdx, err)
		}
		totalDur := time.Since(waveStart)
		audioDur := float64(len(pcm)) / float64(sampleRate)
		var rtf float64
		if audioDur > 0 {
			rtf = totalDur.Seconds() / audioDur
		}
		results[u.origIdx] = SynthesizeBatchResult{
			PCM:   pcm,
			Codes: u.allCodes,
			Stats: SynthesisStats{
				Frames:             len(u.allCodes) / numGroups,
				Samples:            len(pcm),
				SampleRate:         sampleRate,
				ReachedEOS:         u.reachedEOS,
				TTFA:               totalDur,
				TTFAMs:             float64(totalDur.Microseconds()) / 1000.0,
				TotalDuration:      totalDur,
				DurationSeconds:    audioDur,
				RTF:                rtf,
				CachedPrefixTokens: u.cachedTokens,
				Backend:            e.backendName,
				Seed:               u.seed,
			},
		}
	}
	return nil
}

// decodeCodesOffline mirrors the chunking, ICL ref-tail warm-up, and raised-cosine
// overlap-add crossfade in talker.go's async codec worker.
func (e *Engine) decodeCodesOffline(
	req SynthesisRequest,
	allCodes []int32,
	numGroups int,
	totalUpsample int,
	firstChunk int,
	chunkFrames int,
	leftCtx int,
	xfadeMax int,
) ([]int16, error) {
	totalFrames := len(allCodes) / numGroups
	if totalFrames == 0 {
		return nil, nil
	}
	iclMode := len(req.RefCode) > 0 && req.RefFrames > 0 && !req.XVectorOnly && len(req.RefCode) == req.RefFrames*numGroups
	refCtxFrames := 0
	var refTail []int32
	if iclMode {
		refCtxFrames = req.RefFrames
		if refCtxFrames > DefaultICLRefCtxFrames {
			refCtxFrames = DefaultICLRefCtxFrames
		}
		refTail = req.RefCode[(req.RefFrames-refCtxFrames)*numGroups : req.RefFrames*numGroups]
	}

	var (
		pcm                 []int16
		prevTail            []float32
		submittedFrames     int
		firstChunkSubmitted bool
	)
	emit := func(samples []float32) {
		if len(samples) == 0 {
			return
		}
		pcm = append(pcm, float32ToPCM16(samples)...)
	}

	for submittedFrames < totalFrames {
		pending := totalFrames - submittedFrames
		target := chunkFrames
		if !firstChunkSubmitted {
			target = firstChunk
		}
		endFrame := submittedFrames + target
		if endFrame > totalFrames || pending < target {
			endFrame = totalFrames
		}
		var (
			buf         []int32
			sliceFrames int
			ctxFrames   int
		)
		if submittedFrames == 0 && refCtxFrames > 0 {
			src := allCodes[:endFrame*numGroups]
			buf = make([]int32, len(refTail)+len(src))
			copy(buf, refTail)
			copy(buf[len(refTail):], src)
			sliceFrames = refCtxFrames + endFrame
			ctxFrames = refCtxFrames
		} else {
			ctxFrames = leftCtx
			if submittedFrames < ctxFrames {
				ctxFrames = submittedFrames
			}
			sliceStart := submittedFrames - ctxFrames
			sliceFrames = endFrame - sliceStart
			buf = allCodes[sliceStart*numGroups : endFrame*numGroups]
		}
		submittedFrames = endFrame
		firstChunkSubmitted = true

		wav, err := e.codec.Decode(buf, sliceFrames)
		if err != nil {
			return nil, err
		}
		trimSamples := ctxFrames * totalUpsample
		if trimSamples > len(wav) {
			trimSamples = len(wav)
		}
		newWav := wav[trimSamples:]
		if len(newWav) == 0 {
			continue
		}
		if xfadeMax <= 0 {
			emit(newWav)
			continue
		}
		if len(prevTail) > 0 && trimSamples > 0 {
			xf := len(prevTail)
			if trimSamples < xf {
				xf = trimSamples
			}
			overlap := wav[trimSamples-xf : trimSamples]
			blended := make([]float32, xf)
			for i := 0; i < xf; i++ {
				w := float32(0.5 * (1.0 - math.Cos(math.Pi*(float64(i)+0.5)/float64(xf))))
				blended[i] = prevTail[len(prevTail)-xf+i]*(1-w) + overlap[i]*w
			}
			if xf < len(prevTail) {
				emit(prevTail[:len(prevTail)-xf])
			}
			emit(blended)
			prevTail = prevTail[:0]
		}
		tailLen := xfadeMax
		if tailLen > len(newWav)/2 {
			tailLen = len(newWav) / 2
		}
		if tailLen > 0 {
			emit(newWav[:len(newWav)-tailLen])
			prevTail = append(prevTail[:0], newWav[len(newWav)-tailLen:]...)
		} else {
			emit(newWav)
		}
	}
	if len(prevTail) > 0 {
		emit(prevTail)
	}
	return pcm, nil
}
