// Package neutts implements the CPU NeuTTS Air speech-token and audio pipeline.
package neutts

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"sort"
	"strconv"
	"strings"

	eosruntime "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backend"
)

const (
	maxContext      = 2048
	speechTopK      = 50
	speechMinTokens = 50
)

var ErrUnknownLine = errors.New("unknown speech line")

// DefaultFirstChunkFrames is the regular NeuCodec step measured in 20 ms frames.
const DefaultFirstChunkFrames = chunkFrames

// DefaultSpeechSeed preserves the pilot's deterministic speech sampling.
const DefaultSpeechSeed uint64 = 42

// VoicePack binds precompiled prompt IDs to a specific tokenizer. Compiling
// the pronunciation and reference codes offline keeps the pilot self-contained.
type VoicePack struct {
	Version         int      `json:"version"`
	Voice           string   `json:"voice"`
	Reference       string   `json:"reference"`
	TokenizerSHA256 string   `json:"tokenizer_sha256"`
	ReferenceCodes  []uint16 `json:"reference_codes"`
	Lines           []Line   `json:"lines"`
}

type Line struct {
	ID            string  `json:"id"`
	Text          string  `json:"text"`
	Prompt        []int32 `json:"prompt_tokens"`
	pickup, short bool
	pickupPrompt  []int32
}

type Air struct {
	model           *eosruntime.DecoderModel
	tokenizer       *eosruntime.HFBPETokenizer
	codec           Codec
	voice           VoicePack
	lines           map[string]Line
	speech          map[int32]uint16
	end             int32
	logitRowStart   int
	logitRowCount   int
	maxTokens       int
	admission       chan struct{}
	prefillIdentity [sha256.Size]byte
	prefill         *airPrefill
	firstFrames     int
	openText        bool
	openTemplate    *openTextTemplate
	g2p             func(context.Context, string) (string, error)
}

type Synthesis struct {
	PromptTokens       int  `json:"prompt_tokens"`
	CachedPromptTokens int  `json:"cached_prompt_tokens"`
	SpeechFrames       int  `json:"speech_frames"`
	GeneratedTokens    int  `json:"generated_tokens"`
	SampleCount        int  `json:"sample_count"`
	ReachedEnd         bool `json:"reached_end"`
}

// OpenAir loads a resident CPU Eos LM and a fixed-voice pilot pack.
func OpenAir(modelPath, voicePath string, codec Codec, maxTokens int) (*Air, error) {
	return OpenAirWithAdapter(modelPath, voicePath, codec, maxTokens, "")
}

// OpenAirWithAdapter loads an optional Needle or PEFT LoRA before building cue caches.
func OpenAirWithAdapter(modelPath, voicePath string, codec Codec, maxTokens int, adapterPath string) (*Air, error) {
	if codec == nil || maxTokens < 1 || maxTokens >= maxContext {
		return nil, fmt.Errorf("a codec and a generation limit between 1 and %d are required", maxContext-1)
	}
	data, err := os.ReadFile(voicePath)
	if err != nil {
		return nil, fmt.Errorf("read NeuTTS voice pack: %w", err)
	}
	var voice VoicePack
	if err := json.Unmarshal(data, &voice); err != nil {
		return nil, fmt.Errorf("decode NeuTTS voice pack: %w", err)
	}
	if voice.Version != 1 || voice.Voice == "" || voice.Reference == "" ||
		len(voice.ReferenceCodes) == 0 || len(voice.ReferenceCodes) >= maxContext || len(voice.Lines) == 0 {
		return nil, fmt.Errorf("invalid NeuTTS voice pack")
	}
	pkg, err := eosruntime.LoadPretrainedLMPackage(modelPath)
	if err != nil {
		return nil, fmt.Errorf("load NeuTTS Air backbone: %w", err)
	}
	if pkg.Config.ModelType != "qwen2" {
		return nil, fmt.Errorf("NeuTTS Air requires a Qwen2 backbone")
	}
	tokenizerDigest := sha256.Sum256(pkg.TokenizerJSON)
	if voice.TokenizerSHA256 != hex.EncodeToString(tokenizerDigest[:]) {
		return nil, fmt.Errorf("voice pack was compiled for a different tokenizer")
	}
	end, ok := pkg.Tokenizer.TokenID("<|SPEECH_GENERATION_END|>")
	if !ok || end < 0 || int(end) >= pkg.Config.VocabSize {
		return nil, fmt.Errorf("NeuTTS tokenizer is missing its speech end token")
	}
	start, ok := pkg.Tokenizer.TokenID("<|SPEECH_GENERATION_START|>")
	if !ok || start < 0 || int(start) >= pkg.Config.VocabSize || start == end {
		return nil, fmt.Errorf("NeuTTS tokenizer is missing its speech start token")
	}
	speech := make(map[int32]uint16, 1<<16)
	minSpeechID, maxSpeechID := end, end
	for code := range 1 << 16 {
		id, found := pkg.Tokenizer.TokenID("<|speech_" + strconv.Itoa(code) + "|>")
		if !found || id < 0 || int(id) >= pkg.Config.VocabSize || id == start || id == end {
			return nil, fmt.Errorf("NeuTTS tokenizer is missing speech code %d", code)
		}
		if _, exists := speech[id]; exists {
			return nil, fmt.Errorf("duplicate token ID for speech code %d", code)
		}
		speech[id] = uint16(code)
		if id < minSpeechID {
			minSpeechID = id
		}
		if id > maxSpeechID {
			maxSpeechID = id
		}
	}
	var logitRowStart, logitRowCount int
	if span := int(maxSpeechID) - int(minSpeechID) + 1; span == (1<<16)+1 && span < pkg.Config.VocabSize {
		logitRowStart = int(minSpeechID)
		logitRowCount = span
	}
	lines := make(map[string]Line, 2*len(voice.Lines))
	lineIDs := make(map[string]struct{}, len(voice.Lines))
	for _, line := range voice.Lines {
		if line.ID == "" || line.Text == "" || len(line.Prompt) <= len(voice.ReferenceCodes) ||
			len(line.Prompt) >= maxContext || len(line.Prompt) >= pkg.Config.MaxPositionEmbeddings {
			return nil, fmt.Errorf("invalid NeuTTS prompt for %q", line.ID)
		}
		if _, exists := lineIDs[line.ID]; exists {
			return nil, fmt.Errorf("duplicate NeuTTS cue ID %q", line.ID)
		}
		lineIDs[line.ID] = struct{}{}
		for _, id := range line.Prompt {
			if id < 0 || int(id) >= pkg.Config.VocabSize {
				return nil, fmt.Errorf("out-of-range token in NeuTTS prompt %q", line.ID)
			}
		}
		referenceStart := len(line.Prompt) - len(voice.ReferenceCodes)
		if line.Prompt[referenceStart-1] != start {
			return nil, fmt.Errorf("missing NeuTTS speech start token in prompt %q", line.ID)
		}
		for i, id := range line.Prompt[referenceStart:] {
			if code, present := speech[id]; !present || code != voice.ReferenceCodes[i] {
				return nil, fmt.Errorf("voice reference differs from NeuTTS prompt %q", line.ID)
			}
		}
		for _, key := range []string{line.ID, line.Text} {
			if known, exists := lines[key]; exists && known.ID != line.ID {
				return nil, fmt.Errorf("duplicate NeuTTS line %q", key)
			}
			lines[key] = line
		}
	}
	identity := sha256.Sum256(fmt.Appendf(nil, "%s\n%x\n%s", pkg.PackageSHA256, sha256.Sum256(data), backend.SIMDAccelerationInfo()))
	if adapterPath != "" {
		digest, err := loadSpeechAdapter(pkg.Model, adapterPath)
		if err != nil {
			return nil, fmt.Errorf("load NeuTTS adapter %q: %w", adapterPath, err)
		}
		identity = sha256.Sum256(append(identity[:], digest[:]...))
	}
	return &Air{model: pkg.Model, tokenizer: pkg.Tokenizer, codec: codec, voice: voice, lines: lines,
		speech: speech, end: end, logitRowStart: logitRowStart, logitRowCount: logitRowCount,
		maxTokens: maxTokens, admission: make(chan struct{}, 1),
		prefillIdentity: identity}, nil
}

func loadSpeechAdapter(model *eosruntime.DecoderModel, path string) ([sha256.Size]byte, error) {
	info, err := os.Stat(path)
	if err != nil {
		return [sha256.Size]byte{}, err
	}
	var needle *eosruntime.NeedlePackage
	if info.IsDir() {
		needle, err = eosruntime.ImportNeedleFromPEFT(path, eosruntime.WeightFormatF32)
	} else {
		needle, err = eosruntime.LoadNeedleFile(path)
	}
	if err != nil {
		return [sha256.Size]byte{}, err
	}
	adapter, err := needle.ToDecoderLoRA(model.Config, 1)
	if err != nil {
		return [sha256.Size]byte{}, err
	}
	// Include the effective scale, tensor shapes and contents in the cache identity.
	key, err := json.Marshal(adapter)
	if err != nil {
		return [sha256.Size]byte{}, err
	}
	if err := model.SetLoRA([]eosruntime.DecoderLoRAAdapter{adapter}); err != nil {
		return [sha256.Size]byte{}, err
	}
	return sha256.Sum256(key), nil
}

func (a *Air) Voice() string { return a.voice.Voice }

// EnableCUDA moves both the Qwen2 speech backbone (plus any loaded LoRA) and
// the NeuCodec waveform decoder onto CUDA device 0.
func (a *Air) EnableCUDA() error {
	if a == nil || a.model == nil {
		return fmt.Errorf("nil NeuTTS Air engine")
	}
	if err := a.model.EnableCUDA(); err != nil {
		return fmt.Errorf("enable CUDA on NeuTTS Air backbone: %w", err)
	}
	if a.logitRowCount > 0 {
		if err := a.model.SetLogitRowRange(a.logitRowStart, a.logitRowCount); err != nil {
			a.model.Close()
			return fmt.Errorf("configure NeuTTS speech logit slice: %w", err)
		}
	}
	if gpuCodec, ok := a.codec.(interface{ EnableCUDA() error }); ok {
		if err := gpuCodec.EnableCUDA(); err != nil {
			a.model.Close()
			return fmt.Errorf("enable CUDA on NeuCodec: %w", err)
		}
	}
	return nil
}

// BackendName reports the active execution backend ("cuda" or "cpu").
func (a *Air) BackendName() string {
	if a != nil && a.model != nil && a.model.BackendName() == "cuda" {
		return "cuda"
	}
	return "cpu"
}

// Close releases device memory held by the backbone and codec.
func (a *Air) Close() error {
	if a == nil {
		return nil
	}
	var err error
	if a.model != nil {
		a.model.Close()
	}
	if closer, ok := a.codec.(interface{ Close() error }); ok {
		err = errors.Join(err, closer.Close())
	}
	return err
}

// WithFirstChunkFrames enables a short first codec window for each request.
func (a *Air) WithFirstChunkFrames(frames int) (*Air, error) {
	if frames < 1 || frames > chunkFrames {
		return nil, fmt.Errorf("first chunk must contain 1 to %d frames", chunkFrames)
	}
	ready := *a
	ready.firstFrames = 0
	if frames < chunkFrames {
		ready.firstFrames = frames
	}
	return &ready, nil
}

// WithOpenText enables or disables runtime G2P synthesis for arbitrary English
// text via espeak-ng. Known voice-pack cue IDs and exact texts still use their
// precompiled prompts. Open-text is disabled by default.
func (a *Air) WithOpenText(enabled bool) (*Air, error) {
	if a == nil {
		return nil, fmt.Errorf("nil NeuTTS Air engine")
	}
	ready := *a
	if !enabled {
		ready.openText = false
		return &ready, nil
	}
	g2pFn := a.g2p
	if g2pFn == nil {
		g2pFn = EspeakPhonemize
	}
	tmpl := a.openTemplate
	if tmpl == nil {
		var err error
		tmpl, err = buildOpenTextTemplate(context.Background(), a.tokenizer, a.voice.ReferenceCodes, a.voice.Reference, g2pFn)
		if err != nil {
			return nil, fmt.Errorf("enable NeuTTS open-text: %w", err)
		}
	}
	ready.openText = true
	ready.openTemplate = tmpl
	ready.g2p = g2pFn
	return &ready, nil
}

// OpenTextEnabled reports whether arbitrary open-text synthesis is enabled.
func (a *Air) OpenTextEnabled() bool {
	return a != nil && a.openText
}

func (a *Air) HasLine(input string) bool {
	trimmed := strings.TrimSpace(input)
	if _, ok := a.lines[trimmed]; ok {
		return true
	}
	return a.openText && trimmed != ""
}

// Stream synthesizes a fixed pilot line, feeding PCM chunks to emit as soon as
// their codec context is available. A request owns the decode loop until it
// finishes or its context is canceled.
func (a *Air) Stream(ctx context.Context, input string, emit func([]float32) error) (Synthesis, error) {
	return a.stream(ctx, input, DefaultSpeechSeed, emit)
}

func (a *Air) compileOpenTextLine(ctx context.Context, text string) (Line, error) {
	if a.openTemplate == nil || a.tokenizer == nil || a.g2p == nil {
		return Line{}, fmt.Errorf("open-text synthesis is not initialized")
	}
	phones, err := a.g2p(ctx, text)
	if err != nil {
		return Line{}, fmt.Errorf("phonemize open-text input: %w", err)
	}
	return a.compilePhones(text, phones)
}

func (a *Air) compilePhones(text, phones string) (Line, error) {
	prompt, err := a.openTemplate.assemblePrompt(a.tokenizer, phones)
	if err != nil {
		return Line{}, err
	}
	maxPos := min(maxContext, a.model.Config.MaxPositionEmbeddings)
	if len(prompt) >= maxPos {
		return Line{}, fmt.Errorf("open-text prompt (%d tokens) exceeds NeuTTS context limit (%d)", len(prompt), maxPos)
	}
	for _, id := range prompt {
		if id < 0 || int(id) >= a.model.Config.VocabSize {
			return Line{}, fmt.Errorf("open-text prompt contains out-of-range token %d", id)
		}
	}
	return Line{ID: "", Text: text, Prompt: prompt}, nil
}

func (a *Air) stream(ctx context.Context, input string, seed uint64, emit func([]float32) error) (Synthesis, error) {
	trimmed := strings.TrimSpace(input)
	line, ok := a.lines[trimmed]
	if !ok {
		if !a.openText || trimmed == "" {
			return Synthesis{}, ErrUnknownLine
		}
		var err error
		line, err = a.compileOpenTextLine(ctx, trimmed)
		if err != nil {
			return Synthesis{}, err
		}
	}
	return a.streamLine(ctx, line, seed, emit, nil)
}

func (a *Air) streamLine(ctx context.Context, line Line, seed uint64, emit func([]float32) error, take *performance) (Synthesis, error) {
	reference := a.voice.ReferenceCodes
	if line.pickup {
		var err error
		line, reference, err = a.withPickup(line, take)
		if err != nil {
			return Synthesis{}, err
		}
	}
	if take != nil {
		*take = performance{}
	}
	select {
	case <-ctx.Done():
		return Synthesis{}, ctx.Err()
	case a.admission <- struct{}{}:
	}
	defer func() { <-a.admission }()
	if err := ctx.Err(); err != nil {
		return Synthesis{}, err
	}
	limit := a.generationLimit(line)
	cache, logits, cached, err := a.requestPrefill(line, limit)
	if err != nil {
		return Synthesis{}, err
	}
	stats := Synthesis{PromptTokens: len(line.Prompt)}
	if cached {
		stats.CachedPromptTokens = len(line.Prompt)
	} else {
		defer cache.Close()
	}
	stream := newAudioStream(a.codec, reference)
	stream.firstFrames = a.firstFrames
	write := func(samples []float32) error {
		if err := emit(samples); err != nil {
			return err
		}
		stats.SampleCount += len(samples)
		return nil
	}
	var decodeBuf []float32
	for i := range limit {
		if err := ctx.Err(); err != nil {
			return stats, err
		}
		logitBase := int32(0)
		if a.logitRowCount > 0 && len(logits) == a.logitRowCount {
			logitBase = int32(a.logitRowStart)
		}
		token, err := sampleWithMinimum(logits, logitBase, a.end, i, seed, line.minimum())
		if err != nil {
			return stats, err
		}
		if token == a.end {
			stats.ReachedEnd = true
			break
		}
		stats.GeneratedTokens++
		if code, present := a.speech[token]; present {
			stats.SpeechFrames++
			if take != nil {
				take.tokens = append(take.tokens, token)
			}
			if err := stream.push(ctx, code, write); err != nil {
				return stats, err
			}
		}
		if i+1 < limit {
			decodeBuf, err = a.model.DecodeStepInto(token, cache, decodeBuf)
			if err != nil {
				return stats, err
			}
			logits = decodeBuf
		}
	}
	if stats.SpeechFrames == 0 {
		return stats, fmt.Errorf("NeuTTS generated no speech codes")
	}
	err = stream.finish(ctx, write)
	if take != nil {
		take.complete = stats.ReachedEnd && err == nil
	}
	return stats, err
}

func (a *Air) generationLimit(line Line) int {
	return min(a.maxTokens, min(maxContext, a.model.Config.MaxPositionEmbeddings)-len(line.Prompt))
}

func (a *Air) requestPrefill(line Line, limit int) (*eosruntime.DecoderKVCache, []float32, bool, error) {
	if a.prefill != nil && !line.pickup && line.ID != "" {
		if snapshot, ok := a.prefill.cues[line.ID]; ok {
			if err := a.prefill.scratch.CopyDensePrefixFrom(snapshot.kv); err != nil {
				return nil, nil, false, err
			}
			return a.prefill.scratch, snapshot.logits, true, nil
		}
	}
	cache, err := a.model.NewKVCache(eosruntime.KVCacheModeDense, 0, len(line.Prompt)+limit)
	if err != nil {
		return nil, nil, false, err
	}
	logits, err := a.model.Prefill(line.Prompt, cache)
	if err != nil {
		cache.Close()
		return nil, nil, false, err
	}
	return cache, logits, false, nil
}

type speechCandidate struct {
	id    int32
	score float32
}

func sampleSpeechToken(logits []float32, stop int32, step int, seed uint64) (int32, error) {
	return sampleSpeechTokenOffset(logits, 0, stop, step, seed)
}

func sampleSpeechTokenOffset(logits []float32, baseID, stop int32, step int, seed uint64) (int32, error) {
	return sampleWithMinimum(logits, baseID, stop, step, seed, speechMinTokens)
}

func sampleWithMinimum(logits []float32, baseID, stop int32, step int, seed uint64, minimum int) (int32, error) {
	if len(logits) == 0 {
		return 0, fmt.Errorf("NeuTTS decoder returned no logits")
	}
	var top [speechTopK]speechCandidate
	count := 0
	for i, score := range logits {
		id := baseID + int32(i)
		if math.IsNaN(float64(score)) || math.IsInf(float64(score), 1) {
			return 0, fmt.Errorf("NeuTTS decoder returned a non-finite logit")
		}
		if math.IsInf(float64(score), -1) || id == stop && step < minimum {
			continue
		}
		if count == len(top) && score <= top[count-1].score {
			continue
		}
		pos := sort.Search(count, func(j int) bool { return top[j].score < score })
		count = min(count+1, len(top))
		copy(top[pos+1:count], top[pos:count-1])
		top[pos] = speechCandidate{id: id, score: score}
	}
	if count == 0 {
		return 0, fmt.Errorf("NeuTTS decoder masked every token")
	}
	// The upstream Air policy uses temperature 1, top 50 and a minimum
	// length of 50 tokens. The seed makes each take reproducible.
	var masses [speechTopK]float64
	var total float64
	for i := range count {
		total += math.Exp(float64(top[i].score) - float64(top[0].score))
		masses[i] = total
	}
	draw := speechDraw(step, seed) * total
	i := sort.Search(count, func(i int) bool { return masses[i] > draw })
	return top[min(i, count-1)].id, nil
}

func speechDraw(step int, seed uint64) float64 {
	x := seed + uint64(step+1)*0x9e3779b97f4a7c15
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	return float64((x^(x>>31))>>11) / (1 << 53)
}
