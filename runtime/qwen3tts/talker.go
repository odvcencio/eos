package qwen3tts

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"math/rand/v2"
	"sort"
	"strings"
	"sync"
	"time"

	eosruntime "m31labs.dev/eos/runtime"
)

const (
	DefaultFirstChunkFrames = 4
	DefaultChunkFrames      = 16
	DefaultLeftContext      = 25
	DefaultMaxNewTokens     = 2048
	DefaultMinNewTokens     = 2
	DefaultMaxPrefixEntries = 32
)

// SynthesisRequest configures a single TTS generation call.
type SynthesisRequest struct {
	Text                 string
	Language             string
	Speaker              string
	Instruct             string
	NonStreamingMode     *bool // nil uses model default (true for voice_design/custom_voice, false for base)
	RefText              string
	RefCode              []int32
	RefFrames            int
	RefSpeakerEmbedding  []float32
	XVectorOnly          bool
	MaxNewTokens         int
	MinNewTokens         int
	DoSample             *bool
	Temperature          *float64
	TopK                 *int
	TopP                 *float64
	RepetitionPenalty    *float64
	SubtalkerDoSample    *bool
	SubtalkerTemperature *float64
	SubtalkerTopK        *int
	SubtalkerTopP        *float64
	Seed                 uint64
	FirstChunkFrames     int
	ChunkFrames          int
	LeftContextFrames    int
}

// SynthesisStats reports latency, throughput, and cache diagnostics.
type SynthesisStats struct {
	Frames             int           `json:"frames"`
	Samples            int           `json:"samples"`
	SampleRate         int           `json:"sample_rate"`
	ReachedEOS         bool          `json:"reached_eos"`
	TTFA               time.Duration `json:"-"`
	TTFAMs             float64       `json:"ttfa_ms"`
	TotalDuration      time.Duration `json:"-"`
	DurationSeconds    float64       `json:"audio_duration_s"`
	RTF                float64       `json:"rtf"`
	CachedPrefixTokens int           `json:"cached_prefix_tokens"`
	Backend            string        `json:"backend"`
	Seed               uint64        `json:"seed"`
}

type prefixCacheKey struct {
	Speaker   string
	Language  string
	Instruct  string
	RefSpkSHA string
}

type cachedPrefixEntry struct {
	snap   any
	tokens int
}

// Engine executes Qwen3-TTS 12Hz generation using pluggable Talker, CodePredictor,
// and Codec12Hz backends (pure-Go CPU by default; CUDA/Metal backends drop straight in).
type Engine struct {
	mu            sync.Mutex
	cfg           *Config
	weights       *ModelWeights
	tokenizer     Tokenizer
	talker        DecoderStepper
	codePredictor DecoderStepper
	codec         Codec12HzDecoder
	backendName   string

	prefixCache     map[prefixCacheKey]cachedPrefixEntry
	prefixOrder     []prefixCacheKey
	maxPrefixCached int
}

// LoadEngine loads config, tokenizer (tokenizer.json or vocab.json+merges.txt fallback),
// weights (with optional quantization), and constructs CPU backends.
func LoadEngine(dir string, quant QuantMode) (*Engine, error) {
	cfg, err := LoadConfig(dir)
	if err != nil {
		return nil, err
	}
	tok, err := eosruntime.LoadHFBPETokenizerFromDir(dir)
	if err != nil {
		return nil, fmt.Errorf("load tokenizer: %w", err)
	}
	weights, err := LoadModelWeights(dir, cfg, quant)
	if err != nil {
		return nil, err
	}
	return NewEngineFromParts(cfg, weights, tok)
}

// NewEngineFromParts builds an Engine with pure-Go CPU defaults for Talker,
// CodePredictor, and Codec12Hz. Backends can be replaced via Set*Backend.
func NewEngineFromParts(cfg *Config, weights *ModelWeights, tok Tokenizer) (*Engine, error) {
	if cfg == nil || weights == nil || tok == nil {
		return nil, fmt.Errorf("config, weights, and tokenizer are required")
	}
	talkerStepper, err := newCPUQwen3Stepper(Qwen3StepperSpec{
		HiddenSize:        cfg.Talker.HiddenSize,
		IntermediateSize:  cfg.Talker.IntermediateSize,
		NumLayers:         cfg.Talker.NumHiddenLayers,
		NumAttentionHeads: cfg.Talker.NumAttentionHeads,
		NumKeyValueHeads:  cfg.Talker.NumKeyValueHeads,
		HeadDim:           cfg.Talker.HeadDim,
		RMSNormEps:        cfg.Talker.RMSNormEps,
		RopeTheta:         cfg.Talker.RopeTheta,
		HasQKNorm:         true,
		Layers:            weights.Talker.Layers,
		FinalNorm:         weights.Talker.FinalNorm,
		LMHead:            &weights.Talker.CodecHead,
	})
	if err != nil {
		return nil, fmt.Errorf("init talker stepper: %w", err)
	}
	cpCfg := cfg.Talker.CodePredictorConfig
	cpStepper, err := newCPUQwen3Stepper(Qwen3StepperSpec{
		HiddenSize:        cpCfg.HiddenSize,
		IntermediateSize:  cpCfg.IntermediateSize,
		NumLayers:         cpCfg.NumHiddenLayers,
		NumAttentionHeads: cpCfg.NumAttentionHeads,
		NumKeyValueHeads:  cpCfg.NumKeyValueHeads,
		HeadDim:           cpCfg.HeadDim,
		RMSNormEps:        cpCfg.RMSNormEps,
		RopeTheta:         cpCfg.RopeTheta,
		HasQKNorm:         true,
		Layers:            weights.Talker.CodePredictor.Layers,
		FinalNorm:         weights.Talker.CodePredictor.FinalNorm,
	})
	if err != nil {
		return nil, fmt.Errorf("init code_predictor stepper: %w", err)
	}
	codec, err := NewCPUCodec12HzDecoder(&weights.Codec)
	if err != nil {
		return nil, err
	}
	return &Engine{
		cfg:             cfg,
		weights:         weights,
		tokenizer:       tok,
		talker:          talkerStepper,
		codePredictor:   cpStepper,
		codec:           codec,
		backendName:     "cpu",
		prefixCache:     make(map[prefixCacheKey]cachedPrefixEntry),
		maxPrefixCached: DefaultMaxPrefixEntries,
	}, nil
}

// Config returns the loaded Qwen3-TTS configuration.
func (e *Engine) Config() *Config { return e.cfg }

// Weights returns the loaded model weights (for GPU backend initialization).
func (e *Engine) Weights() *ModelWeights { return e.weights }

// BackendName returns the active backend name (e.g. "cpu", "cuda", "metal").
func (e *Engine) BackendName() string {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.backendName
}

// CachedPrefixEntries returns the number of cached prompt prefix KV snapshots.
func (e *Engine) CachedPrefixEntries() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return len(e.prefixCache)
}

// ClearPrefixCache drops all cached prompt prefix KV snapshots.
func (e *Engine) ClearPrefixCache() {
	e.mu.Lock()
	defer e.mu.Unlock()
	clear(e.prefixCache)
	e.prefixOrder = e.prefixOrder[:0]
}

// SetTalkerBackend replaces the Talker DecoderStepper and clears cached KV snapshots.
func (e *Engine) SetTalkerBackend(b DecoderStepper, name string) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.talker != nil {
		_ = e.talker.Close()
	}
	e.talker = b
	if strings.TrimSpace(name) != "" {
		e.backendName = name
	}
	clear(e.prefixCache)
	e.prefixOrder = e.prefixOrder[:0]
}

// SetCodePredictorBackend replaces the CodePredictor DecoderStepper.
func (e *Engine) SetCodePredictorBackend(b DecoderStepper) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.codePredictor != nil {
		_ = e.codePredictor.Close()
	}
	e.codePredictor = b
}

// SetCodecBackend replaces the Codec12HzDecoder.
func (e *Engine) SetCodecBackend(c Codec12HzDecoder) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.codec != nil {
		_ = e.codec.Close()
	}
	e.codec = c
}

// Close releases all backend resources.
func (e *Engine) Close() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	var firstErr error
	for _, closer := range []func() error{
		func() error {
			if e.talker != nil {
				return e.talker.Close()
			}
			return nil
		},
		func() error {
			if e.codePredictor != nil {
				return e.codePredictor.Close()
			}
			return nil
		},
		func() error {
			if e.codec != nil {
				return e.codec.Close()
			}
			return nil
		},
	} {
		if err := closer(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

// Synthesize runs full synthesis and returns mono 24 kHz int16 PCM, generated codes, and stats.
func (e *Engine) Synthesize(ctx context.Context, req SynthesisRequest) ([]int16, []int32, SynthesisStats, error) {
	var pcm []int16
	codes, stats, err := e.synthesizeStreamWithCodes(ctx, req, func(chunk []int16) error {
		pcm = append(pcm, chunk...)
		return nil
	})
	return pcm, codes, stats, err
}

// SynthesizeStream generates audio incrementally, invoking onPCM as each chunk decodes.
func (e *Engine) SynthesizeStream(ctx context.Context, req SynthesisRequest, onPCM func([]int16) error) (SynthesisStats, error) {
	_, stats, err := e.synthesizeStreamWithCodes(ctx, req, onPCM)
	return stats, err
}

func (e *Engine) synthesizeStreamWithCodes(ctx context.Context, req SynthesisRequest, onPCM func([]int16) error) ([]int32, SynthesisStats, error) {
	e.mu.Lock()
	defer e.mu.Unlock()

	startTime := time.Now()
	cfg := e.cfg
	tc := &cfg.Talker
	gc := &cfg.Generation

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
		return nil, SynthesisStats{}, err
	}

	// Resolve sampling defaults: request -> generation_config.json -> hard defaults.
	doSample := pickBool(req.DoSample, gc.DoSample, true)
	temperature := pickFloat(req.Temperature, gc.Temperature, 0.9)
	topK := pickInt(req.TopK, gc.TopK, 50)
	topP := pickFloat(req.TopP, gc.TopP, 1.0)
	repPenalty := pickFloat(req.RepetitionPenalty, gc.RepetitionPenalty, 1.05)

	subDoSample := pickBool(req.SubtalkerDoSample, gc.SubtalkerDoSample, true)
	subTemperature := pickFloat(req.SubtalkerTemperature, gc.SubtalkerTemperature, 0.9)
	subTopK := pickInt(req.SubtalkerTopK, gc.SubtalkerTopK, 50)
	subTopP := pickFloat(req.SubtalkerTopP, gc.SubtalkerTopP, 1.0)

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

	seed := req.Seed
	if seed == 0 {
		seed = 42
	}
	rng := rand.New(rand.NewPCG(seed, 0x9e3779b97f4a7c15))

	// Prefix KV cache lookup / population.
	cacheKey := prefixCacheKey{
		Speaker:  prompt.PrefixKey.Speaker,
		Language: prompt.PrefixKey.Language,
		Instruct: prompt.PrefixKey.Instruct,
	}
	if len(req.RefSpeakerEmbedding) > 0 {
		cacheKey.RefSpkSHA = hashFloat32Slice(req.RefSpeakerEmbedding)
	}

	cachedTokens := 0
	if entry, ok := e.prefixCache[cacheKey]; ok {
		if err := e.talker.Restore(entry.snap); err == nil {
			cachedTokens = entry.tokens
		} else {
			e.talker.Reset()
		}
	} else {
		e.talker.Reset()
		if prompt.PrefixTokens > 0 {
			if _, _, err := e.talker.ForwardEmbeddings(prompt.PrefixEmbeds, false); err != nil {
				return nil, SynthesisStats{}, fmt.Errorf("talker prefix prefill: %w", err)
			}
			if snap, err := e.talker.Snapshot(); err == nil {
				e.storePrefixSnapshot(cacheKey, snap, prompt.PrefixTokens)
			}
		}
	}

	// Prefill utterance-specific suffix.
	logits, pastHidden, err := e.talker.ForwardEmbeddings(prompt.SuffixEmbeds, true)
	if err != nil {
		return nil, SynthesisStats{}, fmt.Errorf("talker suffix prefill: %w", err)
	}

	numGroups := tc.NumCodeGroups
	H := tc.HiddenSize
	totalUpsample := cfg.SpeechTok.DecodeUpsampleRate
	if totalUpsample <= 0 {
		totalUpsample = cfg.SpeechTok.DecoderConfig.TotalUpsample()
	}

	// Build suppress mask: [vocab-1024 .. vocab-1] \ {codec_eos_token_id}
	suppressed := make([]bool, tc.VocabSize)
	supStart := tc.VocabSize - 1024
	if supStart < 0 {
		supStart = 0
	}
	for id := supStart; id < tc.VocabSize; id++ {
		if int32(id) != tc.CodecEOSTokenID {
			suppressed[id] = true
		}
	}

	var allCodes []int32
	seenCode0 := make(map[int32]struct{}, 128)
	frameCodes := make([]int32, numGroups)
	nextEmbed := make([]float32, H)
	emittedFrames := 0
	totalSamples := 0
	reachedEOS := false
	var ttfa time.Duration
	firstChunkSent := false

	sampleRate := cfg.SpeechTok.OutputSampleRate
	if sampleRate <= 0 {
		sampleRate = DefaultSampleRate
	}

	emitChunk := func(force bool) error {
		totalFrames := len(allCodes) / numGroups
		pending := totalFrames - emittedFrames
		if pending <= 0 {
			return nil
		}
		target := chunkFrames
		if !firstChunkSent {
			target = firstChunk
		}
		if !force && pending < target {
			return nil
		}
		ctxFrames := leftCtx
		if emittedFrames < ctxFrames {
			ctxFrames = emittedFrames
		}
		sliceStart := emittedFrames - ctxFrames
		sliceFrames := totalFrames - sliceStart
		wav, err := e.codec.Decode(allCodes[sliceStart*numGroups:totalFrames*numGroups], sliceFrames)
		if err != nil {
			return fmt.Errorf("codec decode: %w", err)
		}
		trimSamples := ctxFrames * totalUpsample
		if trimSamples > len(wav) {
			trimSamples = len(wav)
		}
		newWav := wav[trimSamples:]
		if len(newWav) > 0 {
			pcm := float32ToPCM16(newWav)
			if !firstChunkSent {
				ttfa = time.Since(startTime)
				firstChunkSent = true
			}
			totalSamples += len(pcm)
			if onPCM != nil {
				if err := onPCM(pcm); err != nil {
					return err
				}
			}
		}
		emittedFrames = totalFrames
		return nil
	}

	for step := 0; step < maxNew; step++ {
		if err := ctx.Err(); err != nil {
			return allCodes, SynthesisStats{}, err
		}

		// Apply repetition penalty + suppress mask + min_new_tokens guard.
		if repPenalty != 1.0 && repPenalty > 0 {
			p := float32(repPenalty)
			for tokID := range seenCode0 {
				if int(tokID) >= 0 && int(tokID) < len(logits) {
					if logits[tokID] < 0 {
						logits[tokID] *= p
					} else {
						logits[tokID] /= p
					}
				}
			}
		}
		negInf := float32(math.Inf(-1))
		for id := supStart; id < len(logits) && id < len(suppressed); id++ {
			if suppressed[id] {
				logits[id] = negInf
			}
		}
		if step < minNew && int(tc.CodecEOSTokenID) < len(logits) {
			logits[tc.CodecEOSTokenID] = negInf
		}

		code0 := sampleLogits(logits, doSample, temperature, topK, topP, rng)
		if code0 == tc.CodecEOSTokenID {
			reachedEOS = true
			break
		}
		seenCode0[code0] = struct{}{}
		frameCodes[0] = code0

		// Run 5L CodePredictor to produce code_1..code_{G-1}.
		if err := e.predictSubCodes(pastHidden, code0, frameCodes[1:], subDoSample, subTemperature, subTopK, subTopP, rng); err != nil {
			return allCodes, SynthesisStats{}, err
		}

		allCodes = append(allCodes, frameCodes...)
		if err := emitChunk(false); err != nil {
			return allCodes, SynthesisStats{}, err
		}

		if step+1 >= maxNew {
			break
		}

		// Build next Talker input embedding:
		// talker_codec_embed(code_0) + sum_{g=1..G-1} cp_codec_embed[g-1](code_g) + next_text_or_pad_embed
		clear(nextEmbed)
		if err := e.weights.Talker.CodecEmbedding.AddInto(nextEmbed, code0); err != nil {
			return allCodes, SynthesisStats{}, err
		}
		for g := 1; g < numGroups; g++ {
			if err := e.weights.Talker.CodePredictor.CodecEmbedding[g-1].AddInto(nextEmbed, frameCodes[g]); err != nil {
				return allCodes, SynthesisStats{}, err
			}
		}
		if step < prompt.TrailingLen {
			tRow := prompt.TrailingText[step*H : (step+1)*H]
			for d := 0; d < H; d++ {
				nextEmbed[d] += tRow[d]
			}
		} else {
			for d := 0; d < H; d++ {
				nextEmbed[d] += prompt.TTSPadEmbed[d]
			}
		}

		logits, pastHidden, err = e.talker.ForwardEmbeddings(nextEmbed, true)
		if err != nil {
			return allCodes, SynthesisStats{}, fmt.Errorf("talker step %d: %w", step, err)
		}
	}

	if err := emitChunk(true); err != nil {
		return allCodes, SynthesisStats{}, err
	}

	totalDur := time.Since(startTime)
	audioDur := float64(totalSamples) / float64(sampleRate)
	var rtf float64
	if audioDur > 0 {
		rtf = totalDur.Seconds() / audioDur
	}
	stats := SynthesisStats{
		Frames:             len(allCodes) / numGroups,
		Samples:            totalSamples,
		SampleRate:         sampleRate,
		ReachedEOS:         reachedEOS,
		TTFA:               ttfa,
		TTFAMs:             float64(ttfa.Microseconds()) / 1000.0,
		TotalDuration:      totalDur,
		DurationSeconds:    audioDur,
		RTF:                rtf,
		CachedPrefixTokens: cachedTokens,
		Backend:            e.backendName,
		Seed:               seed,
	}
	return allCodes, stats, nil
}

// predictSubCodes mirrors Qwen3TTSTalkerCodePredictorModelForConditionalGeneration.generate:
// prefill [past_hidden, talker_codec_embed(code_0)] -> lm_head[0] -> code_1,
// then 14 single-token steps feeding cp_codec_embed[g-1](code_g) -> lm_head[g].
func (e *Engine) predictSubCodes(
	pastHidden []float32,
	code0 int32,
	outSub []int32,
	doSample bool,
	temperature float64,
	topK int,
	topP float64,
	rng *rand.Rand,
) error {
	tw := &e.weights.Talker
	cp := &tw.CodePredictor
	nSub := len(outSub)
	talkerH := tw.TalkerHiddenDim
	cpH := e.cfg.Talker.CodePredictorConfig.HiddenSize

	e.codePredictor.Reset()

	lastIDHidden := make([]float32, talkerH)
	if err := tw.CodecEmbedding.LookupInto(lastIDHidden, code0); err != nil {
		return err
	}

	// Prefill 2 tokens: [past_hidden, last_id_hidden] (projected if talkerH != cpH).
	prefill := make([]float32, 2*cpH)
	projectMTP(cp.SmallToMTPProj, prefill[:cpH], pastHidden)
	projectMTP(cp.SmallToMTPProj, prefill[cpH:], lastIDHidden)

	_, hidden, err := e.codePredictor.ForwardEmbeddings(prefill, false)
	if err != nil {
		return fmt.Errorf("code_predictor prefill: %w", err)
	}

	logits := make([]float32, cp.LMHead[0].Rows)
	cp.LMHead[0].MatVec(logits, hidden)
	outSub[0] = sampleLogits(logits, doSample, temperature, topK, topP, rng)

	stepRaw := make([]float32, talkerH)
	stepProj := make([]float32, cpH)
	for g := 1; g < nSub; g++ {
		if err := cp.CodecEmbedding[g-1].LookupInto(stepRaw, outSub[g-1]); err != nil {
			return err
		}
		projectMTP(cp.SmallToMTPProj, stepProj, stepRaw)
		_, hidden, err = e.codePredictor.ForwardEmbeddings(stepProj, false)
		if err != nil {
			return fmt.Errorf("code_predictor step %d: %w", g, err)
		}
		if cap(logits) < cp.LMHead[g].Rows {
			logits = make([]float32, cp.LMHead[g].Rows)
		} else {
			logits = logits[:cp.LMHead[g].Rows]
		}
		cp.LMHead[g].MatVec(logits, hidden)
		outSub[g] = sampleLogits(logits, doSample, temperature, topK, topP, rng)
	}
	return nil
}

func projectMTP(proj *LinearWeight, dst, src []float32) {
	if proj == nil {
		copy(dst, src)
		return
	}
	proj.MatVec(dst, src)
}

func (e *Engine) storePrefixSnapshot(key prefixCacheKey, snap any, tokens int) {
	if e.maxPrefixCached <= 0 {
		return
	}
	if _, exists := e.prefixCache[key]; !exists {
		if len(e.prefixOrder) >= e.maxPrefixCached {
			oldest := e.prefixOrder[0]
			e.prefixOrder = e.prefixOrder[1:]
			delete(e.prefixCache, oldest)
		}
		e.prefixOrder = append(e.prefixOrder, key)
	}
	e.prefixCache[key] = cachedPrefixEntry{snap: snap, tokens: tokens}
}

type logitCand struct {
	id    int32
	logit float32
}

func sampleLogits(logits []float32, doSample bool, temperature float64, topK int, topP float64, rng *rand.Rand) int32 {
	if !doSample || temperature <= 0 {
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

	invT := float32(1.0 / temperature)
	cands := make([]logitCand, 0, len(logits))
	for i, v := range logits {
		if math.IsInf(float64(v), -1) || math.IsNaN(float64(v)) {
			continue
		}
		cands = append(cands, logitCand{id: int32(i), logit: v * invT})
	}
	if len(cands) == 0 {
		return 0
	}
	if len(cands) == 1 {
		return cands[0].id
	}

	sort.Slice(cands, func(i, j int) bool {
		if cands[i].logit != cands[j].logit {
			return cands[i].logit > cands[j].logit
		}
		return cands[i].id < cands[j].id
	})
	if topK > 0 && topK < len(cands) {
		cands = cands[:topK]
	}

	maxL := float64(cands[0].logit)
	probs := make([]float64, len(cands))
	var sum float64
	for i, c := range cands {
		p := math.Exp(float64(c.logit) - maxL)
		probs[i] = p
		sum += p
	}
	invSum := 1.0 / sum
	for i := range probs {
		probs[i] *= invSum
	}

	if topP > 0 && topP < 1.0 {
		var cum float64
		cutoff := len(probs)
		for i, p := range probs {
			cum += p
			if cum >= topP {
				cutoff = i + 1
				break
			}
		}
		if cutoff < 1 {
			cutoff = 1
		}
		cands = cands[:cutoff]
		probs = probs[:cutoff]
		var kept float64
		for _, p := range probs {
			kept += p
		}
		invKept := 1.0 / kept
		for i := range probs {
			probs[i] *= invKept
		}
	}

	u := rng.Float64()
	var cum float64
	for i, p := range probs {
		cum += p
		if u <= cum {
			return cands[i].id
		}
	}
	return cands[len(cands)-1].id
}

func float32ToPCM16(samples []float32) []int16 {
	out := make([]int16, len(samples))
	for i, s := range samples {
		if s > 1 {
			s = 1
		} else if s < -1 {
			s = -1
		}
		out[i] = int16(math.Round(float64(s) * 32767.0))
	}
	return out
}

func hashFloat32Slice(v []float32) string {
	h := sha256.New()
	var buf [4]byte
	for _, x := range v {
		binary.LittleEndian.PutUint32(buf[:], math.Float32bits(x))
		h.Write(buf[:])
	}
	return hex.EncodeToString(h.Sum(nil)[:8])
}

func pickBool(user, cfg *bool, def bool) bool {
	if user != nil {
		return *user
	}
	if cfg != nil {
		return *cfg
	}
	return def
}

func pickInt(user, cfg *int, def int) int {
	if user != nil {
		return *user
	}
	if cfg != nil {
		return *cfg
	}
	return def
}

func pickFloat(user, cfg *float64, def float64) float64 {
	if user != nil {
		return *user
	}
	if cfg != nil {
		return *cfg
	}
	return def
}
