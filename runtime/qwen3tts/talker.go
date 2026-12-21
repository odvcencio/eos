package qwen3tts

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	eosruntime "m31labs.dev/eos/runtime"
)

const (
	DefaultFirstChunkFrames = 4
	DefaultChunkFrames      = 16
	DefaultBatchChunkFrames = 300
	DefaultLeftContext      = 25
	DefaultMaxNewTokens     = 2048
	DefaultMinNewTokens     = 2
	DefaultMaxPrefixEntries = 32
	DefaultCrossfadeSamples = 240 // 10 ms Hann overlap-add at 24 kHz
	DefaultICLRefCtxFrames  = 72  // PreTransformer sliding window for acoustic continuity
)

// SynthesisRequest configures a single TTS generation call.
type SynthesisRequest struct {
	Text                 string
	Language             string
	Speaker              string
	Instruct             string
	NegInstruct          string // optional negative style prompt for contrastive CFG (requires CFGScale > 1)
	NonStreamingMode     *bool  // nil uses model default (true for voice_design/custom_voice, false for base)
	RefText              string
	RefAudio             string // optional WAV path to extract x-vector (+ 12Hz ICL codes if RefText is set)
	RefCode              []int32
	RefFrames            int
	RefSpeakerEmbedding  []float32
	XVectorOnly          bool
	TargetGender         string // "", "auto", "male", "female", or "none"
	ExpressiveScore      bool   // reward lively F0 contour & dynamic range in Best-of-N selection
	MaxNewTokens         int
	MinNewTokens         int
	DoSample             *bool
	Temperature          *float64
	TopK                 *int
	TopP                 *float64
	MinP                 *float64
	RepetitionPenalty    *float64
	CFGScale             *float64
	SubtalkerDoSample    *bool
	SubtalkerTemperature *float64
	SubtalkerTopK        *int
	SubtalkerTopP        *float64
	SubtalkerMinP        *float64
	Seed                 uint64
	FirstChunkFrames     int
	ChunkFrames          int
	LeftContextFrames    int
	CrossfadeSamples     int // 0 = DefaultCrossfadeSamples (240); < 0 disables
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

type refSpkCacheEntry struct {
	size    int64
	modUnix int64
	embed   []float32
}

type refCodeCacheEntry struct {
	size    int64
	modUnix int64
	codes   []int32
	frames  int
}

func closePrefixSnapshot(snap any) {
	if snap == nil {
		return
	}
	if c, ok := snap.(interface{ Close() error }); ok {
		_ = c.Close()
	}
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
	cpFast        CodePredictorFastPath
	codec         Codec12HzDecoder
	backendName   string

	prefixCache     map[prefixCacheKey]cachedPrefixEntry
	prefixOrder     []prefixCacheKey
	maxPrefixCached int
	refSpkCache     map[string]refSpkCacheEntry
	refCodeCache    map[string]refCodeCacheEntry

	// Reusable scratch buffers (guarded by mu) to avoid per-frame allocations.
	cpLastIDHidden []float32
	cpPrefill      []float32
	cpLogits       []float32
	cpStepRaw      []float32
	cpStepProj     []float32
	sampleCands    []logitCand
	sampleProbs    []float64
	seenCode0Epoch []uint32
	seenCode0Gen   uint32
	seenCode0List  []int32
	frameCodesBuf  []int32
	nextEmbedBuf   []float32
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
		refSpkCache:     make(map[string]refSpkCacheEntry),
		refCodeCache:    make(map[string]refCodeCacheEntry),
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
	for _, entry := range e.prefixCache {
		closePrefixSnapshot(entry.snap)
	}
	clear(e.prefixCache)
	e.prefixOrder = e.prefixOrder[:0]
}

// HasSpeakerEncoder reports whether the loaded model includes ECAPA-TDNN speaker_encoder weights.
func (e *Engine) HasSpeakerEncoder() bool {
	return e != nil && e.weights != nil && e.weights.SpeakerEncoder != nil
}

// HasCodecEncoder reports whether the loaded model includes the 12Hz Mimi speech_tokenizer encoder.
func (e *Engine) HasCodecEncoder() bool {
	return e != nil && e.weights != nil && e.weights.CodecEncoder != nil
}

// ExtractRefCodesFromWAV loads a reference WAV file, resamples to 24 kHz mono,
// and encodes (with path+mtime+size caching) its discrete 12Hz RVQ codes for full ICL cloning.
func (e *Engine) ExtractRefCodesFromWAV(wavPath string) ([]int32, int, error) {
	if e == nil || e.weights == nil || e.weights.CodecEncoder == nil {
		return nil, 0, fmt.Errorf("loaded model does not include speech_tokenizer encoder weights")
	}
	absPath, err := filepath.Abs(wavPath)
	if err != nil {
		absPath = wavPath
	}
	st, err := os.Stat(absPath)
	if err != nil {
		return nil, 0, fmt.Errorf("stat ref audio %s: %w", wavPath, err)
	}
	e.mu.Lock()
	if cached, ok := e.refCodeCache[absPath]; ok && cached.size == st.Size() && cached.modUnix == st.ModTime().UnixNano() {
		out := make([]int32, len(cached.codes))
		copy(out, cached.codes)
		frames := cached.frames
		e.mu.Unlock()
		return out, frames, nil
	}
	e.mu.Unlock()

	samples, sr, err := ReadWAVMonoF32(absPath)
	if err != nil {
		return nil, 0, err
	}
	targetSR := e.cfg.SpeechTok.InputSampleRate
	if targetSR <= 0 {
		targetSR = DefaultSampleRate
	}
	if sr != targetSR {
		samples = ResampleLinear(samples, sr, targetSR)
	}
	codes, frames, err := e.weights.CodecEncoder.Encode(samples)
	if err != nil {
		return nil, 0, err
	}
	e.mu.Lock()
	if e.refCodeCache == nil {
		e.refCodeCache = make(map[string]refCodeCacheEntry)
	}
	stored := make([]int32, len(codes))
	copy(stored, codes)
	e.refCodeCache[absPath] = refCodeCacheEntry{
		size:    st.Size(),
		modUnix: st.ModTime().UnixNano(),
		codes:   stored,
		frames:  frames,
	}
	e.mu.Unlock()
	return codes, frames, nil
}

// ExtractSpeakerEmbeddingFromWAV loads a reference WAV file, resamples to 24 kHz mono,
// and computes (with path+mtime+size caching) its ECAPA-TDNN speaker embedding.
func (e *Engine) ExtractSpeakerEmbeddingFromWAV(wavPath string) ([]float32, error) {
	if e == nil || e.weights == nil || e.weights.SpeakerEncoder == nil {
		return nil, fmt.Errorf("loaded model does not include speaker_encoder weights (use a *-Base checkpoint for --ref-audio voice cloning)")
	}
	absPath, err := filepath.Abs(wavPath)
	if err != nil {
		absPath = wavPath
	}
	st, err := os.Stat(absPath)
	if err != nil {
		return nil, fmt.Errorf("stat ref audio %s: %w", wavPath, err)
	}
	e.mu.Lock()
	if cached, ok := e.refSpkCache[absPath]; ok && cached.size == st.Size() && cached.modUnix == st.ModTime().UnixNano() {
		out := make([]float32, len(cached.embed))
		copy(out, cached.embed)
		e.mu.Unlock()
		return out, nil
	}
	e.mu.Unlock()

	samples, sr, err := ReadWAVMonoF32(absPath)
	if err != nil {
		return nil, err
	}
	targetSR := e.cfg.SpeakerEncoder.SampleRate
	if targetSR <= 0 {
		targetSR = DefaultSampleRate
	}
	if sr != targetSR {
		samples = ResampleLinear(samples, sr, targetSR)
	}
	embed, err := e.weights.SpeakerEncoder.ExtractSpeakerEmbedding(samples)
	if err != nil {
		return nil, err
	}

	e.mu.Lock()
	if e.refSpkCache == nil {
		e.refSpkCache = make(map[string]refSpkCacheEntry)
	}
	stored := make([]float32, len(embed))
	copy(stored, embed)
	e.refSpkCache[absPath] = refSpkCacheEntry{
		size:    st.Size(),
		modUnix: st.ModTime().UnixNano(),
		embed:   stored,
	}
	e.mu.Unlock()
	return embed, nil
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
	for _, entry := range e.prefixCache {
		closePrefixSnapshot(entry.snap)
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

// SetCodePredictorFastPath registers an optional fused CodePredictor fast path.
// Passing nil clears it and falls back to codePredictor.
func (e *Engine) SetCodePredictorFastPath(fp CodePredictorFastPath) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.cpFast != nil && e.cpFast != fp {
		_ = e.cpFast.Close()
	}
	e.cpFast = fp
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
	for _, entry := range e.prefixCache {
		closePrefixSnapshot(entry.snap)
	}
	clear(e.prefixCache)
	e.prefixOrder = e.prefixOrder[:0]
	var firstErr error
	for _, closer := range []func() error{
		func() error {
			if e.talker != nil {
				return e.talker.Close()
			}
			return nil
		},
		func() error {
			if e.cpFast != nil {
				return e.cpFast.Close()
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
// When FirstChunkFrames and ChunkFrames are unset (0), offline synthesis defaults to single-pass
// chunk_size=300 matching official Qwen3TTSTokenizerV2Decoder.chunked_decode.
func (e *Engine) Synthesize(ctx context.Context, req SynthesisRequest) ([]int16, []int32, SynthesisStats, error) {
	if req.FirstChunkFrames == 0 && req.ChunkFrames == 0 {
		req.FirstChunkFrames = DefaultBatchChunkFrames
		req.ChunkFrames = DefaultBatchChunkFrames
	}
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

// SynthesizeBestOf generates n candidate takes (seeds seed..seed+n-1), optionally
// applies mastering, and returns the highest-scoring take using F0 gender + ECAPA speaker-cosine gating.
func (e *Engine) SynthesizeBestOf(ctx context.Context, req SynthesisRequest, n int, master MasterOptions) ([]int16, []int32, SynthesisStats, AudioMetrics, error) {
	if n < 1 {
		n = 1
	}
	baseSeed := req.Seed
	if baseSeed == 0 {
		baseSeed = 42
	}
	targetGender := strings.ToLower(strings.TrimSpace(req.TargetGender))
	if targetGender == "none" {
		targetGender = ""
	} else if targetGender == "" || targetGender == "auto" {
		targetGender = InferTargetGender(req.Instruct)
	}

	// Pre-extract target speaker embedding once when speaker-cosine scoring is available.
	var targetSpk []float32
	if len(req.RefSpeakerEmbedding) > 0 {
		targetSpk = req.RefSpeakerEmbedding
	} else if n > 1 && strings.TrimSpace(req.RefAudio) != "" && e.HasSpeakerEncoder() {
		if emb, err := e.ExtractSpeakerEmbeddingFromWAV(req.RefAudio); err == nil {
			targetSpk = emb
			req.RefSpeakerEmbedding = emb
		}
	}

	var (
		bestPCM     []int16
		bestCodes   []int32
		bestStats   SynthesisStats
		bestMetrics AudioMetrics
		bestScore   float64
	)
	for i := 0; i < n; i++ {
		candReq := req
		candReq.Seed = baseSeed + uint64(i)
		pcm, codes, stats, err := e.Synthesize(ctx, candReq)
		if err != nil {
			return nil, nil, SynthesisStats{}, AudioMetrics{}, err
		}
		var metrics AudioMetrics
		if master.Enabled {
			pcm, metrics = MasterPCM16(pcm, stats.SampleRate, master)
			stats.Samples = len(pcm)
			if stats.SampleRate > 0 {
				stats.DurationSeconds = float64(len(pcm)) / float64(stats.SampleRate)
			}
		} else {
			metrics = MeasureAudio(pcm, stats.SampleRate)
		}
		if stats.DurationSeconds > 0 {
			metrics.CharsPerSec = float64(len([]rune(req.Text))) / stats.DurationSeconds
		}
		var candSpk []float32
		if n > 1 && len(targetSpk) > 0 && e.HasSpeakerEncoder() && len(pcm) >= 1024 {
			f32 := make([]float32, len(pcm))
			for j, s := range pcm {
				f32[j] = float32(s) / 32768.0
			}
			if stats.SampleRate > 0 && stats.SampleRate != e.cfg.SpeakerEncoder.SampleRate {
				f32 = ResampleLinear(f32, stats.SampleRate, e.cfg.SpeakerEncoder.SampleRate)
			}
			if emb, err := e.weights.SpeakerEncoder.ExtractSpeakerEmbedding(f32); err == nil {
				candSpk = emb
			}
		}
		score := ScoreTakeWithOptions(req.Text, stats, &metrics, TakeScoreOptions{
			TargetGender:          targetGender,
			Expressive:            req.ExpressiveScore,
			TargetSpeakerEmbed:    targetSpk,
			CandidateSpeakerEmbed: candSpk,
		})
		if i == 0 || score > bestScore {
			bestPCM, bestCodes, bestStats, bestMetrics, bestScore = pcm, codes, stats, metrics, score
		}
	}
	return bestPCM, bestCodes, bestStats, bestMetrics, nil
}

func (e *Engine) synthesizeStreamWithCodes(ctx context.Context, req SynthesisRequest, onPCM func([]int16) error) ([]int32, SynthesisStats, error) {
	if strings.TrimSpace(req.RefAudio) != "" {
		if len(req.RefSpeakerEmbedding) == 0 {
			emb, err := e.ExtractSpeakerEmbeddingFromWAV(req.RefAudio)
			if err != nil {
				return nil, SynthesisStats{}, err
			}
			req.RefSpeakerEmbedding = emb
		}
		if req.RefText != "" && !req.XVectorOnly && len(req.RefCode) == 0 && e.HasCodecEncoder() {
			codes, frames, err := e.ExtractRefCodesFromWAV(req.RefAudio)
			if err != nil {
				return nil, SynthesisStats{}, err
			}
			req.RefCode = codes
			req.RefFrames = frames
		} else if len(req.RefCode) == 0 {
			req.XVectorOnly = true
		}
	}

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
	minP := pickFloat(req.MinP, nil, 0.0)
	repPenalty := pickFloat(req.RepetitionPenalty, gc.RepetitionPenalty, 1.05)
	cfgScale := pickFloat(req.CFGScale, nil, 1.0)

	subDoSample := pickBool(req.SubtalkerDoSample, gc.SubtalkerDoSample, true)
	subTemperature := pickFloat(req.SubtalkerTemperature, gc.SubtalkerTemperature, 0.9)
	subTopK := pickInt(req.SubtalkerTopK, gc.SubtalkerTopK, 50)
	subTopP := pickFloat(req.SubtalkerTopP, gc.SubtalkerTopP, 1.0)
	subMinP := pickFloat(req.SubtalkerMinP, nil, 0.0)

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
	rng := rand.New(rand.NewPCG(seed, 0x9e3779b97f4a7c15))

	// Optional dual-branch Contrastive / Classifier-Free Instruct Guidance (Talker Code-0 logits).
	// Keeps raw CodecEOSTokenID logit strictly from positive branch 0 so utterance length stays stable.
	useCFG := cfgScale > 1.0 && cfg.SupportsInstruct() && (req.Instruct != "" || req.NegInstruct != "")
	var (
		negPrompt    *BuiltPrompt
		negLogits    []float32
		nextEmbedNeg []float32
		dualStepper      DualCacheStepper
		hasDual          bool
		dualBatchStepper DualBatchStepper
		hasDualBatch     bool
		posSnap          any
		negSnap          any
	)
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
			return nil, SynthesisStats{}, fmt.Errorf("build CFG negative prompt: %w", err)
		}
		dualStepper, hasDual = e.talker.(DualCacheStepper)
		if hasDual {
			if os.Getenv("EOS_Q3T_NO_DUAL_CFG") != "1" {
				dualBatchStepper, hasDualBatch = e.talker.(DualBatchStepper)
			}
			defer func() {
				_ = dualStepper.SetActiveCache(0)
			}()
		}
	}

	// Prefix KV cache lookup / population (positive branch on slot 0).
	cacheKey := prefixCacheKey{
		Speaker:  prompt.PrefixKey.Speaker,
		Language: prompt.PrefixKey.Language,
		Instruct: prompt.PrefixKey.Instruct,
	}
	if len(req.RefSpeakerEmbedding) > 0 {
		cacheKey.RefSpkSHA = hashFloat32Slice(req.RefSpeakerEmbedding)
	}

	cachedTokens := 0
	if hasDual {
		if err := dualStepper.SetActiveCache(0); err != nil {
			return nil, SynthesisStats{}, err
		}
	}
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

	// Prefill utterance-specific suffix on positive branch 0.
	logits, pastHidden, err := e.talker.ForwardEmbeddings(prompt.SuffixEmbeds, true)
	if err != nil {
		return nil, SynthesisStats{}, fmt.Errorf("talker suffix prefill: %w", err)
	}

	if useCFG {
		if hasDual {
			if err := dualStepper.SetActiveCache(1); err != nil {
				return nil, SynthesisStats{}, err
			}
			dualStepper.ResetCache(1)
		} else {
			posSnap, err = e.talker.Snapshot()
			if err != nil {
				return nil, SynthesisStats{}, fmt.Errorf("cfg snapshot positive: %w", err)
			}
			defer func() {
				closePrefixSnapshot(posSnap)
				closePrefixSnapshot(negSnap)
			}()
			e.talker.Reset()
		}
		if negPrompt.PrefixTokens > 0 {
			if _, _, err := e.talker.ForwardEmbeddings(negPrompt.PrefixEmbeds, false); err != nil {
				return nil, SynthesisStats{}, fmt.Errorf("talker cfg negative prefix prefill: %w", err)
			}
		}
		negLogits, _, err = e.talker.ForwardEmbeddings(negPrompt.SuffixEmbeds, true)
		if err != nil {
			return nil, SynthesisStats{}, fmt.Errorf("talker cfg negative suffix prefill: %w", err)
		}
		if hasDual {
			if err := dualStepper.SetActiveCache(0); err != nil {
				return nil, SynthesisStats{}, err
			}
		} else {
			negSnap, err = e.talker.Snapshot()
			if err != nil {
				return nil, SynthesisStats{}, fmt.Errorf("cfg snapshot negative: %w", err)
			}
			if err := e.talker.Restore(posSnap); err != nil {
				return nil, SynthesisStats{}, fmt.Errorf("cfg restore positive: %w", err)
			}
		}
	}

	numGroups := tc.NumCodeGroups
	H := tc.HiddenSize
	totalUpsample := cfg.SpeechTok.DecodeUpsampleRate
	if totalUpsample <= 0 {
		totalUpsample = cfg.SpeechTok.DecoderConfig.TotalUpsample()
	}

	// ICL acoustic context warm-up: prepend tail of ref_code (up to PreTransformer window = 72 frames)
	// before generated codes on the first decode chunk so breath/formant/room tone stays continuous.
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

	if useCFG {
		nextEmbedNeg = make([]float32, H)
	}

	// Suppress mask range: [vocab-1024 .. vocab-1] \ {codec_eos_token_id}
	supStart := tc.VocabSize - 1024
	if supStart < 0 {
		supStart = 0
	}

	initFrames := maxNew
	if initFrames > 512 {
		initFrames = 512
	}
	allCodes := make([]int32, 0, initFrames*numGroups)
	if len(e.seenCode0Epoch) < tc.VocabSize {
		e.seenCode0Epoch = make([]uint32, tc.VocabSize)
		e.seenCode0Gen = 1
	} else {
		e.seenCode0Gen++
		if e.seenCode0Gen == 0 {
			clear(e.seenCode0Epoch)
			e.seenCode0Gen = 1
		}
	}
	seenEpoch := e.seenCode0Epoch
	seenGen := e.seenCode0Gen
	seenList := e.seenCode0List[:0]
	if cap(e.frameCodesBuf) < numGroups {
		e.frameCodesBuf = make([]int32, numGroups)
	}
	frameCodes := e.frameCodesBuf[:numGroups]
	e.nextEmbedBuf = growF32(e.nextEmbedBuf, H)
	nextEmbed := e.nextEmbedBuf
	submittedFrames := 0
	firstChunkSubmitted := false
	reachedEOS := false

	sampleRate := cfg.SpeechTok.OutputSampleRate
	if sampleRate <= 0 {
		sampleRate = DefaultSampleRate
	}

	// 1-deep ordered async codec worker: overlaps Codec12Hz.Decode with Talker
	// generation while running e.codec.Decode strictly sequentially on one goroutine.
	type codecJob struct {
		codes     []int32
		frames    int
		ctxFrames int
	}
	workerCtx, cancelWorker := context.WithCancel(ctx)
	jobs := make(chan codecJob, 1)
	done := make(chan struct{})
	var workerFailed atomic.Bool
	var workerErr error
	var ttfa time.Duration
	var totalSamples int
	firstChunkSent := false
	emitPCM := func(samples []float32) error {
		if len(samples) == 0 {
			return nil
		}
		pcm := float32ToPCM16(samples)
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
		return nil
	}

	go func() {
		defer close(done)
		var prevTail []float32
		for job := range jobs {
			if err := workerCtx.Err(); err != nil {
				workerErr = err
				workerFailed.Store(true)
				return
			}
			wav, err := e.codec.Decode(job.codes, job.frames)
			if err != nil {
				workerErr = fmt.Errorf("codec decode: %w", err)
				workerFailed.Store(true)
				return
			}
			trimSamples := job.ctxFrames * totalUpsample
			if trimSamples > len(wav) {
				trimSamples = len(wav)
			}
			newWav := wav[trimSamples:]
			if len(newWav) == 0 {
				continue
			}
			if xfadeMax <= 0 {
				if err := emitPCM(newWav); err != nil {
					workerErr = err
					workerFailed.Store(true)
					return
				}
				continue
			}
			// Raised-cosine overlap-add crossfade using left-context tail from the new chunk.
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
					if err := emitPCM(prevTail[:len(prevTail)-xf]); err != nil {
						workerErr = err
						workerFailed.Store(true)
						return
					}
				}
				if err := emitPCM(blended); err != nil {
					workerErr = err
					workerFailed.Store(true)
					return
				}
				prevTail = prevTail[:0]
			}
			tailLen := xfadeMax
			if tailLen > len(newWav)/2 {
				tailLen = len(newWav) / 2
			}
			if tailLen > 0 {
				if err := emitPCM(newWav[:len(newWav)-tailLen]); err != nil {
					workerErr = err
					workerFailed.Store(true)
					return
				}
				prevTail = append(prevTail[:0], newWav[len(newWav)-tailLen:]...)
			} else {
				if err := emitPCM(newWav); err != nil {
					workerErr = err
					workerFailed.Store(true)
					return
				}
			}
		}
		if len(prevTail) > 0 && !workerFailed.Load() {
			if err := emitPCM(prevTail); err != nil {
				workerErr = err
				workerFailed.Store(true)
			}
		}
	}()

	workerClosed := false
	finishWorker := func(cancel bool) error {
		if cancel {
			cancelWorker()
		}
		if !workerClosed {
			workerClosed = true
			close(jobs)
		}
		<-done
		cancelWorker()
		return workerErr
	}
	defer func() {
		_ = finishWorker(true)
	}()

	submitChunk := func(force bool) error {
		if workerFailed.Load() {
			<-done
			return workerErr
		}
		totalFrames := len(allCodes) / numGroups
		pending := totalFrames - submittedFrames
		if pending <= 0 {
			return nil
		}
		target := chunkFrames
		if !firstChunkSubmitted {
			target = firstChunk
		}
		if !force && pending < target {
			return nil
		}
		var (
			buf         []int32
			sliceFrames int
			ctxFrames   int
		)
		if submittedFrames == 0 && refCtxFrames > 0 {
			src := allCodes[:totalFrames*numGroups]
			buf = make([]int32, len(refTail)+len(src))
			copy(buf, refTail)
			copy(buf[len(refTail):], src)
			sliceFrames = refCtxFrames + totalFrames
			ctxFrames = refCtxFrames
		} else {
			ctxFrames = leftCtx
			if submittedFrames < ctxFrames {
				ctxFrames = submittedFrames
			}
			sliceStart := submittedFrames - ctxFrames
			sliceFrames = totalFrames - sliceStart
			src := allCodes[sliceStart*numGroups : totalFrames*numGroups]
			buf = make([]int32, len(src))
			copy(buf, src)
		}
		job := codecJob{
			codes:     buf,
			frames:    sliceFrames,
			ctxFrames: ctxFrames,
		}
		select {
		case jobs <- job:
			submittedFrames = totalFrames
			firstChunkSubmitted = true
			return nil
		case <-ctx.Done():
			return ctx.Err()
		case <-done:
			if workerErr != nil {
				return workerErr
			}
			return ctx.Err()
		}
	}

	for step := 0; step < maxNew; step++ {
		if err := ctx.Err(); err != nil {
			_ = finishWorker(true)
			return allCodes, SynthesisStats{}, err
		}
		if workerFailed.Load() {
			err := finishWorker(false)
			return allCodes, SynthesisStats{}, err
		}

		// Apply Contrastive / Classifier-Free Instruct Guidance before repetition penalty / mask.
		// Preserve raw EOS logit from branch 0 so CFG never causes early cutoffs or rambling.
		if useCFG && len(negLogits) == len(logits) {
			var eosLogit float32
			eosID := int(tc.CodecEOSTokenID)
			hasEOS := eosID >= 0 && eosID < len(logits)
			if hasEOS {
				eosLogit = logits[eosID]
			}
			scale := float32(cfgScale)
			for i := range logits {
				logits[i] = negLogits[i] + scale*(logits[i]-negLogits[i])
			}
			if hasEOS {
				logits[eosID] = eosLogit
			}
		}

		// Apply repetition penalty + suppress mask + min_new_tokens guard.
		if repPenalty != 1.0 && repPenalty > 0 {
			p := float32(repPenalty)
			for _, tokID := range seenList {
				if int(tokID) < len(logits) {
					if logits[tokID] < 0 {
						logits[tokID] *= p
					} else {
						logits[tokID] /= p
					}
				}
			}
		}
		negInf := float32(math.Inf(-1))
		supEnd := len(logits)
		if tc.VocabSize < supEnd {
			supEnd = tc.VocabSize
		}
		for id := supStart; id < supEnd; id++ {
			if int32(id) != tc.CodecEOSTokenID {
				logits[id] = negInf
			}
		}
		if step < minNew && int(tc.CodecEOSTokenID) < len(logits) {
			logits[tc.CodecEOSTokenID] = negInf
		}

		var code0 int32
		code0, e.sampleCands, e.sampleProbs = sampleLogitsWithMinPInto(logits, doSample, temperature, topK, topP, minP, rng, e.sampleCands, e.sampleProbs)
		if code0 == tc.CodecEOSTokenID {
			reachedEOS = true
			break
		}
		if code0 >= 0 && int(code0) < len(seenEpoch) && seenEpoch[code0] != seenGen {
			seenEpoch[code0] = seenGen
			seenList = append(seenList, code0)
		}
		frameCodes[0] = code0

		// Run 5L CodePredictor (fused fast path or CPU fallback) to produce code_1..code_{G-1}.
		usedFastSum := false
		if e.cpFast != nil {
			var subSeed uint64
			if subDoSample {
				subSeed = rng.Uint64()
			}
			var sumDst []float32
			if step+1 < maxNew {
				sumDst = nextEmbed
				usedFastSum = true
			}
			if err := e.cpFast.PredictFrame(pastHidden, code0, frameCodes[1:], sumDst, subDoSample, subTemperature, subTopK, subTopP, subSeed); err != nil {
				_ = finishWorker(true)
				return allCodes, SynthesisStats{}, err
			}
		} else {
			if err := e.predictSubCodes(pastHidden, code0, frameCodes[1:], subDoSample, subTemperature, subTopK, subTopP, subMinP, rng); err != nil {
				_ = finishWorker(true)
				return allCodes, SynthesisStats{}, err
			}
		}

		allCodes = append(allCodes, frameCodes...)
		if err := submitChunk(false); err != nil {
			_ = finishWorker(true)
			return allCodes, SynthesisStats{}, err
		}

		if step+1 >= maxNew {
			break
		}

		// Build next Talker input embedding:
		// talker_codec_embed(code_0) + sum_{g=1..G-1} cp_codec_embed[g-1](code_g) + next_text_or_pad_embed
		if !usedFastSum {
			clear(nextEmbed)
			if err := e.weights.Talker.CodecEmbedding.AddInto(nextEmbed, code0); err != nil {
				_ = finishWorker(true)
				return allCodes, SynthesisStats{}, err
			}
			for g := 1; g < numGroups; g++ {
				if err := e.weights.Talker.CodePredictor.CodecEmbedding[g-1].AddInto(nextEmbed, frameCodes[g]); err != nil {
					_ = finishWorker(true)
					return allCodes, SynthesisStats{}, err
				}
			}
		}
		if useCFG {
			// Save pure codec sum before adding branch-0 trailing text embedding.
			copy(nextEmbedNeg, nextEmbed)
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

		if useCFG {
			if step < negPrompt.TrailingLen {
				tRow := negPrompt.TrailingText[step*H : (step+1)*H]
				for d := 0; d < H; d++ {
					nextEmbedNeg[d] += tRow[d]
				}
			} else {
				for d := 0; d < H; d++ {
					nextEmbedNeg[d] += negPrompt.TTSPadEmbed[d]
				}
			}
		}

		if useCFG && hasDualBatch {
			logits, pastHidden, negLogits, _, err = dualBatchStepper.ForwardEmbeddingsDual(nextEmbed, nextEmbedNeg, true)
			if err != nil {
				_ = finishWorker(true)
				return allCodes, SynthesisStats{}, fmt.Errorf("talker dual cfg step %d: %w", step, err)
			}
		} else {
			logits, pastHidden, err = e.talker.ForwardEmbeddings(nextEmbed, true)
			if err != nil {
				_ = finishWorker(true)
				return allCodes, SynthesisStats{}, fmt.Errorf("talker step %d: %w", step, err)
			}
			if useCFG {
				if hasDual {
					if err := dualStepper.SetActiveCache(1); err != nil {
						_ = finishWorker(true)
						return allCodes, SynthesisStats{}, err
					}
					negLogits, _, err = e.talker.ForwardEmbeddings(nextEmbedNeg, true)
					if err != nil {
						_ = finishWorker(true)
						return allCodes, SynthesisStats{}, fmt.Errorf("talker cfg negative step %d: %w", step, err)
					}
					if err := dualStepper.SetActiveCache(0); err != nil {
						_ = finishWorker(true)
						return allCodes, SynthesisStats{}, err
					}
				} else {
					closePrefixSnapshot(posSnap)
					posSnap, err = e.talker.Snapshot()
					if err != nil {
						_ = finishWorker(true)
						return allCodes, SynthesisStats{}, err
					}
					if err := e.talker.Restore(negSnap); err != nil {
						_ = finishWorker(true)
						return allCodes, SynthesisStats{}, err
					}
					negLogits, _, err = e.talker.ForwardEmbeddings(nextEmbedNeg, true)
					if err != nil {
						_ = finishWorker(true)
						return allCodes, SynthesisStats{}, fmt.Errorf("talker cfg negative step %d: %w", step, err)
					}
					closePrefixSnapshot(negSnap)
					negSnap, err = e.talker.Snapshot()
					if err != nil {
						_ = finishWorker(true)
						return allCodes, SynthesisStats{}, err
					}
					if err := e.talker.Restore(posSnap); err != nil {
						_ = finishWorker(true)
						return allCodes, SynthesisStats{}, err
					}
				}
			}
		}
	}
	e.seenCode0List = seenList

	if err := submitChunk(true); err != nil {
		_ = finishWorker(true)
		return allCodes, SynthesisStats{}, err
	}
	if err := finishWorker(false); err != nil {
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
	minP float64,
	rng *rand.Rand,
) error {
	tw := &e.weights.Talker
	cp := &tw.CodePredictor
	nSub := len(outSub)
	talkerH := tw.TalkerHiddenDim
	cpH := e.cfg.Talker.CodePredictorConfig.HiddenSize

	e.codePredictor.Reset()

	e.cpLastIDHidden = growF32(e.cpLastIDHidden, talkerH)
	lastIDHidden := e.cpLastIDHidden
	if err := tw.CodecEmbedding.LookupInto(lastIDHidden, code0); err != nil {
		return err
	}

	// Prefill 2 tokens: [past_hidden, last_id_hidden] (projected if talkerH != cpH).
	e.cpPrefill = growF32(e.cpPrefill, 2*cpH)
	prefill := e.cpPrefill
	projectMTP(cp.SmallToMTPProj, prefill[:cpH], pastHidden)
	projectMTP(cp.SmallToMTPProj, prefill[cpH:], lastIDHidden)

	_, hidden, err := e.codePredictor.ForwardEmbeddings(prefill, false)
	if err != nil {
		return fmt.Errorf("code_predictor prefill: %w", err)
	}

	e.cpLogits = growF32(e.cpLogits, cp.LMHead[0].Rows)
	cp.LMHead[0].MatVec(e.cpLogits, hidden)
	outSub[0], e.sampleCands, e.sampleProbs = sampleLogitsWithMinPInto(e.cpLogits, doSample, temperature, topK, topP, minP, rng, e.sampleCands, e.sampleProbs)

	e.cpStepRaw = growF32(e.cpStepRaw, talkerH)
	e.cpStepProj = growF32(e.cpStepProj, cpH)
	stepRaw := e.cpStepRaw
	stepProj := e.cpStepProj
	for g := 1; g < nSub; g++ {
		if err := cp.CodecEmbedding[g-1].LookupInto(stepRaw, outSub[g-1]); err != nil {
			return err
		}
		projectMTP(cp.SmallToMTPProj, stepProj, stepRaw)
		_, hidden, err = e.codePredictor.ForwardEmbeddings(stepProj, false)
		if err != nil {
			return fmt.Errorf("code_predictor step %d: %w", g, err)
		}
		e.cpLogits = growF32(e.cpLogits, cp.LMHead[g].Rows)
		cp.LMHead[g].MatVec(e.cpLogits, hidden)
		outSub[g], e.sampleCands, e.sampleProbs = sampleLogitsWithMinPInto(e.cpLogits, doSample, temperature, topK, topP, minP, rng, e.sampleCands, e.sampleProbs)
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
		closePrefixSnapshot(snap)
		return
	}
	if old, exists := e.prefixCache[key]; exists {
		closePrefixSnapshot(old.snap)
	} else {
		if len(e.prefixOrder) >= e.maxPrefixCached {
			oldest := e.prefixOrder[0]
			e.prefixOrder = e.prefixOrder[1:]
			if evicted, ok := e.prefixCache[oldest]; ok {
				closePrefixSnapshot(evicted.snap)
				delete(e.prefixCache, oldest)
			}
		}
		e.prefixOrder = append(e.prefixOrder, key)
	}
	e.prefixCache[key] = cachedPrefixEntry{snap: snap, tokens: tokens}
}

type logitCand struct {
	id    int32
	logit float32
}

// candBetter orders candidates descending by logit, breaking ties by smaller id.
func candBetter(a, b logitCand) bool {
	if a.logit != b.logit {
		return a.logit > b.logit
	}
	return a.id < b.id
}

// siftUpMin maintains a min-heap where index 0 is the worst candidate.
func siftUpMin(h []logitCand, i int) {
	for i > 0 {
		p := (i - 1) >> 1
		if candBetter(h[p], h[i]) {
			h[p], h[i] = h[i], h[p]
			i = p
		} else {
			break
		}
	}
}

// siftDownMin maintains a min-heap where index 0 is the worst candidate.
func siftDownMin(h []logitCand, i int) {
	n := len(h)
	for {
		worst := i
		l := i*2 + 1
		if l < n && candBetter(h[worst], h[l]) {
			worst = l
		}
		r := l + 1
		if r < n && candBetter(h[worst], h[r]) {
			worst = r
		}
		if worst == i {
			break
		}
		h[i], h[worst] = h[worst], h[i]
		i = worst
	}
}

// sortMinHeapDesc converts a min-heap (worst at 0) into descending order (best at 0) in place.
func sortMinHeapDesc(h []logitCand) {
	for end := len(h) - 1; end > 0; end-- {
		h[0], h[end] = h[end], h[0]
		siftDownMin(h[:end], 0)
	}
}

func sampleLogits(logits []float32, doSample bool, temperature float64, topK int, topP float64, rng *rand.Rand) int32 {
	id, _, _ := sampleLogitsInto(logits, doSample, temperature, topK, topP, rng, nil, nil)
	return id
}

func sampleLogitsInto(
	logits []float32,
	doSample bool,
	temperature float64,
	topK int,
	topP float64,
	rng *rand.Rand,
	candBuf []logitCand,
	probBuf []float64,
) (int32, []logitCand, []float64) {
	return sampleLogitsWithMinPInto(logits, doSample, temperature, topK, topP, 0, rng, candBuf, probBuf)
}

func sampleLogitsWithMinPInto(
	logits []float32,
	doSample bool,
	temperature float64,
	topK int,
	topP float64,
	minP float64,
	rng *rand.Rand,
	candBuf []logitCand,
	probBuf []float64,
) (int32, []logitCand, []float64) {
	if !doSample || temperature <= 0 {
		bestID := 0
		bestVal := logits[0]
		for i := 1; i < len(logits); i++ {
			if logits[i] > bestVal {
				bestVal = logits[i]
				bestID = i
			}
		}
		return int32(bestID), candBuf, probBuf
	}

	invT := float32(1.0 / temperature)
	cands := candBuf[:0]
	usePartialTopK := topK > 0 && topK < len(logits)
	if usePartialTopK {
		if cap(cands) < topK {
			cands = make([]logitCand, 0, topK)
		}
		for i, v := range logits {
			if math.IsInf(float64(v), -1) || math.IsNaN(float64(v)) {
				continue
			}
			cand := logitCand{id: int32(i), logit: v * invT}
			if len(cands) < topK {
				cands = append(cands, cand)
				siftUpMin(cands, len(cands)-1)
			} else if candBetter(cand, cands[0]) {
				cands[0] = cand
				siftDownMin(cands, 0)
			}
		}
	} else {
		if cap(cands) < len(logits) {
			cands = make([]logitCand, 0, len(logits))
		}
		for i, v := range logits {
			if math.IsInf(float64(v), -1) || math.IsNaN(float64(v)) {
				continue
			}
			cands = append(cands, logitCand{id: int32(i), logit: v * invT})
		}
	}
	if len(cands) == 0 {
		return 0, cands, probBuf
	}
	if len(cands) == 1 {
		return cands[0].id, cands, probBuf
	}

	if !usePartialTopK {
		// Build min-heap in O(N) then sort descending in-place with zero allocations.
		for i := len(cands)/2 - 1; i >= 0; i-- {
			siftDownMin(cands, i)
		}
	}
	sortMinHeapDesc(cands)

	maxL := float64(cands[0].logit)
	if cap(probBuf) < len(cands) {
		probBuf = make([]float64, len(cands))
	} else {
		probBuf = probBuf[:len(cands)]
	}
	probs := probBuf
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

	if minP > 0 && minP < 1.0 && len(probs) > 1 {
		thresh := probs[0] * minP
		cutoff := 1
		for i := 1; i < len(probs); i++ {
			if probs[i] >= thresh {
				cutoff = i + 1
			} else {
				break
			}
		}
		if cutoff < len(probs) {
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
			return cands[i].id, cands, probBuf
		}
	}
	return cands[len(cands)-1].id, cands, probBuf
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
