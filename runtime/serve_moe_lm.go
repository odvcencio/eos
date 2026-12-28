package eosruntime

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/rand"
	"net/http"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"m31labs.dev/eos/runtime/backend"
)

func sampleLoopedTopK(res backend.LoopedTopKResult, temp float64, topK int, topP float64, rng *rand.Rand) int32 {
	tok, _, _ := sampleTopKWithMetrics(res.IDs, res.Logits, res.LogZ, 0, temp <= 0, temp, topK, topP, rng)
	return tok
}

// Serves one Class 2 text decoder.
type LoopedMoEServerModel struct {
	Name             string
	Decoder          *LoopedMoEDecoder
	Tokenizer        *HFBPETokenizer
	ActiveBackend    string
	ExpertFormat     string
	KVFormat         LoopedKVFormat
	MaxContext       int
	Needle           *MoENeedleV3
	NeedleInfillOnly bool
	PrefixCache      bool
	Speculative      LoopedSpeculativeConfig
	ExpertStats      func() any // Optional snapshot for /v1/info, safe during decoding.
	CloseDevice      func() error
}

type loopedMoELMSlot struct {
	alias      string
	model      LoopedMoEServerModel
	mu         sync.Mutex
	closed     bool
	cache      loopedPromptCache
	requests   atomic.Int64
	tokensOut  atomic.Int64
	errors     atomic.Int64
	totalNanos atomic.Int64
}

type loopedGenerationOptions struct {
	emit           func(string) error
	cache          *loopedPromptCache
	cacheHit       func(int)
	grammar        *recurrentMoEGrammar
	Infill         bool
	MaxNewTokens   int
	Temperature    float64
	TopK           int
	TopP           float64
	Seed           int64
	StopStrings    []string
	Speculative    LoopedSpeculativeConfig
	UseSpeculative bool
	BestOf         int
	TTCMode        string
	Verifier       string
	PromptText     string
	// VerifierFunc scores one generated candidate against the prompt.
	VerifierFunc func(ctx context.Context, prompt, candidate string) (score float64, passed bool, detail string, err error)
	// VerifierFuncBatch scores all BestOf candidates in one call (e.g. CodeT
	// behavioral consensus) and must return one score per candidate, in order.
	VerifierFuncBatch func(ctx context.Context, prompt string, candidates []string) ([]RecurrentMoETTCBatchScore, error)
}

type loopedGenerationResult struct {
	TokenIDs     []int32
	Text         string
	PromptTokens int
	StopReason   string
	FirstToken   time.Duration
	Elapsed      time.Duration
}

type loopedCompletionParams struct {
	grammar     *recurrentMoEGrammar
	Chat        bool
	PromptIDs   []int32
	MaxTokens   int
	Temperature float64
	TopK        int
	TopP        float64
	Seed        int64
	StopStrings []string
	Stream      bool
	BestOf      int
	TTCMode     string
	Verifier    string
	PromptText  string
}

func openLoopedMoELMSlots(models map[string]LoopedMoEServerModel) (map[string]*loopedMoELMSlot, error) {
	slots := make(map[string]*loopedMoELMSlot, len(models))
	for alias, model := range models {
		if strings.TrimSpace(alias) == "" || model.Decoder == nil || model.Tokenizer == nil {
			return nil, fmt.Errorf("invalid looped MoE LM configuration for %q", alias)
		}
		if model.MaxContext <= 0 {
			model.MaxContext = DefaultLoopedContextLen
		}
		if strings.TrimSpace(model.ActiveBackend) == "" {
			model.ActiveBackend = "cpu"
		}
		if model.NeedleInfillOnly && model.Needle == nil {
			return nil, fmt.Errorf("infill-only routing requires a needle for looped MoE LM %q", alias)
		}
		if model.PrefixCache && !model.Decoder.supportsPromptCache() {
			return nil, fmt.Errorf("Mini prefix caching requires a CPU or CUDA decoder for %q", alias)
		}
		if model.Needle != nil {
			if err := model.Decoder.AttachNeedle(model.Needle); err != nil {
				return nil, fmt.Errorf("attach needle for looped MoE LM %q: %w", alias, err)
			}
		}
		slots[alias] = &loopedMoELMSlot{alias: alias, model: model}
	}
	return slots, nil
}

func (s *EmbedServer) loopedMoEAliases() []string {
	if len(s.loopedMoEOrdered) > 0 {
		out := make([]string, len(s.loopedMoEOrdered))
		copy(out, s.loopedMoEOrdered)
		return out
	}
	out := make([]string, 0, len(s.loopedMoELMs))
	for alias := range s.loopedMoELMs {
		out = append(out, alias)
	}
	sort.Strings(out)
	return out
}

func (s *EmbedServer) resolveLoopedMoESlot(modelName string) *loopedMoELMSlot {
	if s == nil || len(s.loopedMoELMs) == 0 {
		return nil
	}
	name := strings.TrimSpace(modelName)
	if name == "" {
		if slot, ok := s.loopedMoELMs[s.defaultAlias]; ok {
			return slot
		}
		return nil
	}
	if slot, ok := s.loopedMoELMs[name]; ok {
		return slot
	}
	if slot, ok := s.loopedMoELMs[strings.TrimSuffix(name, ".mll")]; ok {
		return slot
	}
	for _, alias := range s.loopedMoEAliases() {
		slot := s.loopedMoELMs[alias]
		if slot != nil && slot.model.Name != "" && strings.EqualFold(slot.model.Name, name) {
			return slot
		}
	}
	return nil
}

func (slot *loopedMoELMSlot) backendName() string {
	if slot != nil && strings.TrimSpace(slot.model.ActiveBackend) != "" {
		return slot.model.ActiveBackend
	}
	return "cpu"
}

func (slot *loopedMoELMSlot) close() error {
	if slot == nil {
		return nil
	}
	slot.mu.Lock()
	defer slot.mu.Unlock()
	if slot.closed {
		return nil
	}
	slot.closed = true
	slot.cache = loopedPromptCache{}
	if slot.model.CloseDevice != nil {
		return slot.model.CloseDevice()
	}
	return nil
}

func loopedLoopPasses(cfg LoopedMoEConfig) int {
	return cfg.loopPasses()
}

func loopedSpeculativeEnabled(cfg LoopedSpeculativeConfig) bool {
	return cfg.EnablePromptLookup || cfg.EnableLoopEarlyExit || cfg.DraftTokens > 0 || cfg.DraftPasses > 0
}

func sanitizeLoopedPromptIDs(ids []int32, dec *LoopedMoEDecoder) []int {
	if dec == nil {
		out := make([]int, len(ids))
		for i, id := range ids {
			v := int(id)
			if v < 0 {
				v = 0
			}
			out[i] = v
		}
		return out
	}
	mod := dec.VocabSize()
	if mod <= 0 {
		mod = dec.Config().VocabSize
	}
	out := make([]int, len(ids))
	for i, id := range ids {
		v := int(id)
		if v < 0 {
			v = 0
		}
		if mod > 0 && v >= mod {
			v %= mod
		}
		out[i] = v
	}
	return out
}

func loopedEOSInts(dec *LoopedMoEDecoder, tok *HFBPETokenizer) []int {
	seen := make(map[int]struct{})
	var out []int
	add := func(v int) {
		if v < 0 {
			return
		}
		if _, ok := seen[v]; ok {
			return
		}
		seen[v] = struct{}{}
		out = append(out, v)
	}
	if dec != nil {
		cfg := dec.Config()
		add(cfg.EndToken)
		add(cfg.EosTokenID)
		add(cfg.EOSTokenID)
	}
	if tok != nil {
		if eos, ok := tok.EOSTokenID(); ok {
			add(int(eos))
		}
	}
	return out
}

func loopedCandidatePassesSyntax(promptText, completion string) bool {
	if strings.HasPrefix(strings.TrimSpace(completion), "{") {
		if json.Valid([]byte(completion)) || json.Valid([]byte("{"+completion)) {
			return true
		}
	}
	if promptText != "" {
		if json.Valid([]byte(promptText + completion)) {
			return true
		}
		if ok, _ := verifyCandidateSyntax(promptText + completion); ok {
			return true
		}
		if ok, _ := verifyCandidateSyntax(completion); ok {
			return true
		}
		return false
	}
	ok, _ := verifyCandidateSyntax(completion)
	return ok
}

func loopedVerifierPrompt(tok *HFBPETokenizer, promptIDs []int32, opts loopedGenerationOptions) string {
	if opts.PromptText != "" {
		return opts.PromptText
	}
	if tok != nil && len(promptIDs) > 0 {
		return tok.Decode(promptIDs)
	}
	return ""
}

// verifyLoopedSingleCandidate runs the configured per-candidate (or single-
// candidate batch) verifier for a BestOf==1 generation. The candidate itself
// is returned unchanged; only a verifier error is propagated.
func verifyLoopedSingleCandidate(ctx context.Context, prompt, text string, opts loopedGenerationOptions) error {
	if opts.VerifierFunc != nil {
		if _, _, _, err := opts.VerifierFunc(ctx, prompt, text); err != nil {
			return fmt.Errorf("looped MoE verifier: %w", err)
		}
		return nil
	}
	if opts.VerifierFuncBatch != nil {
		if ctx == nil {
			ctx = context.Background()
		}
		scores, err := opts.VerifierFuncBatch(ctx, prompt, []string{text})
		if err != nil {
			return fmt.Errorf("looped MoE batch verifier: %w", err)
		}
		if len(scores) != 1 {
			return fmt.Errorf("looped MoE batch verifier returned %d scores for 1 candidate", len(scores))
		}
	}
	return nil
}

// selectLoopedCandidateByVerifier scores every candidate with the batch hook
// (preferred) or the per-candidate hook and returns the index of the
// highest-scoring passing candidate, breaking ties by consensus vote (count
// of identical trimmed candidate texts) and then by candidate index. It
// returns (-1, nil) when no candidate passes.
func selectLoopedCandidateByVerifier(ctx context.Context, prompt string, candidates []loopedGenerationResult, opts loopedGenerationOptions) (int, error) {
	if len(candidates) == 0 {
		return -1, nil
	}
	if ctx == nil {
		ctx = context.Background()
	}
	texts := make([]string, len(candidates))
	for i, cand := range candidates {
		texts[i] = cand.Text
	}
	var scores []RecurrentMoETTCBatchScore
	if opts.VerifierFuncBatch != nil {
		batchScores, err := opts.VerifierFuncBatch(ctx, prompt, texts)
		if err != nil {
			return -1, fmt.Errorf("looped MoE batch verifier: %w", err)
		}
		if len(batchScores) != len(candidates) {
			return -1, fmt.Errorf("looped MoE batch verifier returned %d scores for %d candidates", len(batchScores), len(candidates))
		}
		scores = batchScores
	} else if opts.VerifierFunc != nil {
		scores = make([]RecurrentMoETTCBatchScore, len(candidates))
		for i, text := range texts {
			score, passed, detail, err := opts.VerifierFunc(ctx, prompt, text)
			if err != nil {
				return -1, fmt.Errorf("looped MoE verifier candidate %d: %w", i, err)
			}
			scores[i] = RecurrentMoETTCBatchScore{Score: score, Passed: passed, Detail: detail}
		}
	} else {
		return -1, nil
	}
	counts := make(map[string]int, len(texts))
	for _, text := range texts {
		counts[strings.TrimSpace(text)]++
	}
	bestIdx := -1
	bestScore := 0.0
	bestCount := -1
	for i := range candidates {
		if !scores[i].Passed {
			continue
		}
		cnt := counts[strings.TrimSpace(texts[i])]
		if bestIdx < 0 || scores[i].Score > bestScore || (scores[i].Score == bestScore && cnt > bestCount) {
			bestIdx = i
			bestScore = scores[i].Score
			bestCount = cnt
		}
	}
	return bestIdx, nil
}

func loopedGenerateTokens(ctx context.Context, dec *LoopedMoEDecoder, tok *HFBPETokenizer, promptIDs []int32, opts loopedGenerationOptions) (loopedGenerationResult, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return loopedGenerationResult{}, err
	}
	if dec == nil {
		return loopedGenerationResult{}, fmt.Errorf("nil looped MoE decoder")
	}
	if len(promptIDs) == 0 {
		return loopedGenerationResult{}, fmt.Errorf("empty prompt")
	}
	maxNew := opts.MaxNewTokens
	if maxNew <= 0 {
		maxNew = 64
	}
	fullPromptInts := sanitizeLoopedPromptIDs(promptIDs, dec)
	promptInts := fullPromptInts
	start := time.Now()
	var state *LoopedMoEState
	if opts.cache != nil {
		var err error
		var hit int
		cacheBudget := maxNew
		if opts.Temperature <= 0 && opts.grammar == nil && (opts.UseSpeculative || loopedSpeculativeEnabled(opts.Speculative)) {
			draftPad := opts.Speculative.DraftTokens
			if draftPad <= 0 {
				draftPad = 4
			}
			cacheBudget += draftPad
		}
		state, promptInts, hit, err = opts.cache.prepare(dec, promptInts, cacheBudget)
		if err != nil {
			return loopedGenerationResult{}, err
		}
		if opts.cacheHit != nil {
			opts.cacheHit(hit)
		}
	} else {
		var err error
		state, err = dec.newStateChecked()
		if err != nil {
			return loopedGenerationResult{}, err
		}
	}
	eosInts := loopedEOSInts(dec, tok)
	eosSet := make(map[int]struct{}, len(eosInts))
	for _, v := range eosInts {
		eosSet[v] = struct{}{}
	}

	bestOf := opts.BestOf
	if bestOf > 16 {
		bestOf = 16
	}
	if bestOf > 1 && !opts.UseSpeculative && !loopedSpeculativeEnabled(opts.Speculative) {
		useTopK := dec.SupportsTopKGPU()
		var prefillLogits []float32
		var savedLogits []float32
		var savedTopK backend.LoopedTopKResult
		var nextTok int
		if useTopK {
			res, err := dec.PrefillTopK(state, promptInts)
			if err != nil {
				return loopedGenerationResult{}, err
			}
			savedTopK = res
			nextTok = int(sampleLoopedTopK(res, 0, 0, 0, nil))
		} else {
			prefillLogits = make([]float32, dec.VocabSize())
			if len(prefillLogits) == 0 {
				return loopedGenerationResult{}, fmt.Errorf("looped MoE decoder has empty vocabulary")
			}
			if err := dec.Prefill(state, promptInts, prefillLogits); err != nil {
				return loopedGenerationResult{}, err
			}
			savedLogits = append([]float32(nil), prefillLogits...)
			nextTok = loopedArgmax(prefillLogits)
		}
		snap, err := snapshotLoopedState(dec, state, maxNew-1)
		if err != nil {
			return loopedGenerationResult{}, err
		}

		var cand0Tokens []int32
		cand0Text := ""
		cand0Stop := "max_tokens"
		var cand0First time.Duration
		for step := 0; step < maxNew; step++ {
			if err := ctx.Err(); err != nil {
				return loopedGenerationResult{}, err
			}
			if step == 0 {
				cand0First = time.Since(start)
			}
			if _, isEOS := eosSet[nextTok]; isEOS {
				cand0Stop = "eos_token"
				break
			}
			cand0Tokens = append(cand0Tokens, int32(nextTok))
			if tok != nil && len(opts.StopStrings) > 0 {
				cand0Text = tok.Decode(cand0Tokens)
				if trimmed, hit := trimStopString(cand0Text, opts.StopStrings); hit {
					cand0Text = trimmed
					cand0Stop = "stop_string"
					break
				}
			}
			if step == maxNew-1 {
				break
			}
			var genErr error
			nextTok, genErr = dec.DecodeStepGreedy(state, nextTok)
			if genErr != nil {
				return loopedGenerationResult{}, genErr
			}
		}
		if tok != nil && cand0Stop != "stop_string" {
			cand0Text = tok.Decode(cand0Tokens)
		}
		if cand0First == 0 {
			cand0First = time.Since(start)
		}
		cand0 := loopedGenerationResult{
			TokenIDs:     cand0Tokens,
			Text:         cand0Text,
			PromptTokens: len(promptIDs),
			StopReason:   cand0Stop,
			FirstToken:   cand0First,
			Elapsed:      time.Since(start),
		}
		candidates := []loopedGenerationResult{cand0}
		if strings.EqualFold(strings.TrimSpace(opts.Verifier), "syntax") && opts.VerifierFunc == nil && opts.VerifierFuncBatch == nil && strings.TrimSpace(cand0.Text) != "" && cand0.StopReason != "max_tokens" && loopedCandidatePassesSyntax(opts.PromptText, cand0.Text) {
			cand0.Elapsed = time.Since(start)
			if cand0.FirstToken == 0 {
				cand0.FirstToken = cand0.Elapsed
			}
			return cand0, nil
		}
		baseSeed := opts.Seed
		if baseSeed == 0 {
			baseSeed = 1
		}
		for ci := 1; ci < bestOf; ci++ {
			if err := restoreLoopedState(state, snap); err != nil {
				return loopedGenerationResult{}, err
			}
			candTemp := opts.Temperature
			if candTemp <= 0 {
				candTemp = 0.55
			}
			rng := rand.New(rand.NewSource(baseSeed + int64(ci)*10007))
			var logits []float32
			var curTopK backend.LoopedTopKResult
			if useTopK {
				curTopK = savedTopK
			} else {
				logits = append([]float32(nil), savedLogits...)
			}
			var candTokens []int32
			candText := ""
			candStop := "max_tokens"
			candStopped := false
			var candFirst time.Duration
			for step := 0; step < maxNew; step++ {
				if err := ctx.Err(); err != nil {
					return loopedGenerationResult{}, err
				}
				var next int32
				if useTopK {
					next = sampleLoopedTopK(curTopK, candTemp, opts.TopK, opts.TopP, rng)
				} else {
					next = sampleLogits(logits, candTemp, opts.TopK, opts.TopP, rng)
				}
				if step == 0 {
					candFirst = time.Since(start)
				}
				if _, isEOS := eosSet[int(next)]; isEOS {
					candStop = "eos_token"
					break
				}
				candTokens = append(candTokens, next)
				if tok != nil && len(opts.StopStrings) > 0 {
					candText = tok.Decode(candTokens)
					if trimmed, hit := trimStopString(candText, opts.StopStrings); hit {
						candText = trimmed
						candStop = "stop_string"
						candStopped = true
						break
					}
				}
				if step == maxNew-1 {
					break
				}
				if useTopK {
					var terr error
					curTopK, terr = dec.DecodeStepTopK(state, int(next))
					if terr != nil {
						return loopedGenerationResult{}, terr
					}
				} else {
					if err := dec.DecodeStep(state, int(next), logits); err != nil {
						return loopedGenerationResult{}, err
					}
				}
			}
			if tok != nil && !candStopped {
				candText = tok.Decode(candTokens)
			}
			if candFirst == 0 {
				candFirst = time.Since(start)
			}
			candidates = append(candidates, loopedGenerationResult{
				TokenIDs:     candTokens,
				Text:         candText,
				PromptTokens: len(promptIDs),
				StopReason:   candStop,
				FirstToken:   candFirst,
				Elapsed:      time.Since(start),
			})
		}
		if opts.VerifierFuncBatch != nil || opts.VerifierFunc != nil {
			promptForVerifier := loopedVerifierPrompt(tok, promptIDs, opts)
			selIdx, selErr := selectLoopedCandidateByVerifier(ctx, promptForVerifier, candidates, opts)
			if selErr != nil {
				return loopedGenerationResult{}, selErr
			}
			if selIdx >= 0 {
				selected := candidates[selIdx]
				selected.Elapsed = time.Since(start)
				if selected.FirstToken == 0 {
					selected.FirstToken = selected.Elapsed
				}
				return selected, nil
			}
		}
		counts := make(map[string]int)
		for _, cand := range candidates {
			key := strings.TrimSpace(cand.Text)
			if key != "" && loopedCandidatePassesSyntax(opts.PromptText, cand.Text) {
				counts[key]++
			}
		}
		bestIdx := -1
		bestCount := 0
		for i, cand := range candidates {
			key := strings.TrimSpace(cand.Text)
			if key == "" || counts[key] == 0 {
				continue
			}
			if counts[key] > bestCount {
				bestCount = counts[key]
				bestIdx = i
			}
		}
		if bestIdx < 0 {
			cand0.Elapsed = time.Since(start)
			if cand0.FirstToken == 0 {
				cand0.FirstToken = cand0.Elapsed
			}
			return cand0, nil
		}
		selected := candidates[bestIdx]
		selected.Elapsed = time.Since(start)
		if selected.FirstToken == 0 {
			selected.FirstToken = selected.Elapsed
		}
		return selected, nil
	}

	result := loopedGenerationResult{PromptTokens: len(promptIDs), StopReason: "max_tokens"}
	var raw strings.Builder
	var cursor recurrentMoEStreamCursor
	consume := func(next int) (bool, error) {
		if err := ctx.Err(); err != nil {
			return true, err
		}
		if len(result.TokenIDs) == 0 {
			result.FirstToken = time.Since(start)
		}
		if _, eos := eosSet[next]; eos {
			result.StopReason = "eos_token"
		} else {
			result.TokenIDs = append(result.TokenIDs, int32(next))
			previous := raw.Len()
			if tok != nil {
				raw.WriteString(tok.DecodeWithOptions(result.TokenIDs[len(result.TokenIDs)-1:], opts.grammar != nil))
			}
			var matched bool
			result.Text, matched = trimRecurrentMoEStopString(raw.String(), previous, opts.StopStrings)
			if matched {
				result.StopReason = "stop_string"
			} else if opts.grammar != nil && opts.grammar.complete {
				result.StopReason = "schema"
			}
		}
		final := result.StopReason != "max_tokens" || len(result.TokenIDs) == maxNew
		if opts.emit != nil {
			if delta := cursor.next(result.Text, opts.StopStrings, final); delta != "" {
				if err := opts.emit(delta); err != nil {
					return true, err
				}
			}
		}
		return final, ctx.Err()
	}
	if opts.Temperature <= 0 && opts.grammar == nil && (opts.UseSpeculative || loopedSpeculativeEnabled(opts.Speculative)) {
		var historyPrefix []int
		if len(fullPromptInts) > len(promptInts) {
			historyPrefix = fullPromptInts[:len(fullPromptInts)-len(promptInts)]
		}
		if _, _, err := dec.generateSpeculativeWithHistory(state, promptInts, historyPrefix, maxNew, eosInts, opts.Speculative, consume); err != nil {
			return loopedGenerationResult{}, err
		}
	} else {
		if err := decodeLoopedSingle(ctx, dec, tok, state, promptInts, eosInts, opts, consume); err != nil {
			return loopedGenerationResult{}, err
		}
	}
	result.Text = strings.ToValidUTF8(result.Text, "\uFFFD")
	result.Elapsed = time.Since(start)
	if opts.VerifierFunc != nil || opts.VerifierFuncBatch != nil {
		if err := verifyLoopedSingleCandidate(ctx, loopedVerifierPrompt(tok, promptIDs, opts), result.Text, opts); err != nil {
			return loopedGenerationResult{}, err
		}
	}
	return result, nil
}

// Only a verified, single candidate may be streamed before generation ends.
// A constrained readout needs the full vocabulary, even on top-k devices.
func decodeLoopedSingle(ctx context.Context, dec *LoopedMoEDecoder, tok *HFBPETokenizer, state *LoopedMoEState, prompt, eos []int, opts loopedGenerationOptions, consume func(int) (bool, error)) error {
	var logits []float32
	var top backend.LoopedTopKResult
	var rng *rand.Rand
	var stops []int32
	if opts.Temperature > 0 {
		seed := opts.Seed
		if seed == 0 {
			seed = 1
		}
		rng = rand.New(rand.NewSource(seed))
	}
	if opts.grammar != nil {
		for _, v := range eos {
			stops = append(stops, int32(v))
		}
	}
	greedy := rng == nil && opts.grammar == nil
	useTopK := rng != nil && dec.SupportsTopKGPU()
	if !greedy && !useTopK {
		logits = make([]float32, dec.VocabSize())
		if len(logits) == 0 {
			return fmt.Errorf("looped MoE decoder has empty vocabulary")
		}
	}
	var next int
	for first := true; ; first = false {
		if err := ctx.Err(); err != nil {
			return err
		}
		var err error
		switch {
		case greedy:
			if first {
				next, err = dec.PrefillGreedy(state, prompt)
			} else {
				next, err = dec.DecodeStepGreedy(state, next)
			}
		case useTopK:
			if first {
				top, err = dec.PrefillTopK(state, prompt)
			} else {
				top, err = dec.DecodeStepTopK(state, next)
			}
			if err == nil {
				next = int(sampleLoopedTopK(top, opts.Temperature, opts.TopK, opts.TopP, rng))
			}
		default:
			if first {
				err = dec.Prefill(state, prompt, logits)
			} else {
				err = dec.DecodeStep(state, next, logits)
			}
			if err != nil {
				return err
			}
			if opts.grammar != nil {
				var id int32
				id, err = opts.grammar.pick(logits, tok, int32(dec.cfg.EndToken), stops)
				next = int(id)
			} else {
				next = int(sampleLogits(logits, opts.Temperature, opts.TopK, opts.TopP, rng))
			}
		}
		if err != nil {
			return err
		}
		if stop, err := consume(next); stop || err != nil {
			return err
		}
	}
}

// Only an actual prefix/suffix/middle token sequence ending in the FIM
// marker is an infill request. Quoted markers in chat are never routed.
func moeInfillSuffix(tok *HFBPETokenizer, ids []int32) ([]int32, bool) {
	if tok == nil || len(ids) < 3 {
		return nil, false
	}
	middle, ok := tok.TokenID("<|fim_middle|>")
	if !ok || ids[len(ids)-1] != middle {
		return nil, false
	}
	prefix, hasPrefix := tok.TokenID("<|fim_prefix|>")
	suffix, hasSuffix := tok.TokenID("<|fim_suffix|>")
	if !hasPrefix || !hasSuffix {
		return nil, false
	}
	seenPrefix := false
	for i, id := range ids[:len(ids)-1] {
		if id == prefix {
			seenPrefix = true
		}
		if id == suffix && seenPrefix {
			return ids[i+1 : len(ids)-1], true
		}
	}
	return nil, false
}

func (slot *loopedMoELMSlot) generate(ctx context.Context, promptIDs []int32, opts loopedGenerationOptions) (loopedGenerationResult, time.Duration, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return loopedGenerationResult{}, 0, err
	}
	start := time.Now()
	slot.requests.Add(1)
	slot.mu.Lock()
	if slot.closed {
		slot.mu.Unlock()
		slot.totalNanos.Add(time.Since(start).Nanoseconds())
		slot.errors.Add(1)
		return loopedGenerationResult{}, 0, fmt.Errorf("looped MoE server is shutting down")
	}
	if opts.grammar == nil && !opts.UseSpeculative && loopedSpeculativeEnabled(slot.model.Speculative) {
		opts.Speculative = slot.model.Speculative
		opts.UseSpeculative = true
	}
	var res loopedGenerationResult
	err := ctx.Err()
	if err == nil && slot.model.NeedleInfillOnly {
		err = slot.model.Decoder.setNeedleActive(opts.Infill)
	}
	if err == nil {
		if slot.model.PrefixCache && opts.BestOf <= 1 {
			opts.cache = &slot.cache
		} else {
			slot.cache = loopedPromptCache{}
		}
		res, err = loopedGenerateTokens(ctx, slot.model.Decoder, slot.model.Tokenizer, promptIDs, opts)
	}
	if err != nil || ctx.Err() != nil || (opts.grammar != nil && (!opts.grammar.complete || !json.Valid([]byte(res.Text)))) {
		slot.cache = loopedPromptCache{}
	} else if opts.cache != nil {
		opts.cache.rememberReply(res.TokenIDs)
	}
	slot.mu.Unlock()
	elapsed := time.Since(start)
	slot.totalNanos.Add(elapsed.Nanoseconds())
	if err != nil {
		slot.errors.Add(1)
		return loopedGenerationResult{}, elapsed, err
	}
	slot.tokensOut.Add(int64(len(res.TokenIDs)))
	res.Elapsed = elapsed
	return res, elapsed, nil
}

type loopedCompletionRequest struct {
	ResponseFormat      json.RawMessage     `json:"response_format,omitempty"`
	Tools               []json.RawMessage   `json:"tools,omitempty"`
	ToolChoice          json.RawMessage     `json:"tool_choice,omitempty"`
	Model               string              `json:"model"`
	Prompt              json.RawMessage     `json:"prompt,omitempty"`
	Messages            []openAIChatMessage `json:"messages,omitempty"`
	Suffix              string              `json:"suffix,omitempty"`
	MaxTokens           int                 `json:"max_tokens,omitempty"`
	MaxCompletionTokens int                 `json:"max_completion_tokens,omitempty"`
	Temperature         float64             `json:"temperature,omitempty"`
	TopK                int                 `json:"top_k,omitempty"`
	TopP                float64             `json:"top_p,omitempty"`
	Seed                int64               `json:"seed,omitempty"`
	Stop                json.RawMessage     `json:"stop,omitempty"`
	Stream              bool                `json:"stream,omitempty"`
	BestOf              int                 `json:"best_of,omitempty"`
	TTCMode             string              `json:"ttc_mode,omitempty"`
	Verifier            string              `json:"verifier,omitempty"`
}

func parseLoopedPromptRaw(raw json.RawMessage) (string, []int32, error) {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" {
		return "", nil, nil
	}
	var single string
	if err := json.Unmarshal(raw, &single); err == nil {
		return single, nil, nil
	}
	var multi []string
	if err := json.Unmarshal(raw, &multi); err == nil {
		return strings.Join(multi, "\n"), nil, nil
	}
	var ids []int32
	if err := json.Unmarshal(raw, &ids); err == nil && len(ids) > 0 {
		return "", ids, nil
	}
	return "", nil, fmt.Errorf("prompt must be a string, string array, or token ID array")
}

func (s *EmbedServer) handleLoopedMoECompletion(w http.ResponseWriter, r *http.Request, alias string, slot *loopedMoELMSlot, body []byte) {
	var req loopedCompletionRequest
	if err := json.Unmarshal(body, &req); err != nil {
		writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("invalid JSON body: %v", err))
		return
	}
	stops, err := parseStopStringsJSON(req.Stop)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	chat := r.URL.Path == "/v1/chat/completions"
	format := recurrentMoECompletionRequest{ResponseFormat: req.ResponseFormat, Temperature: req.Temperature, Tools: req.Tools, ToolChoice: req.ToolChoice}
	if len(req.ResponseFormat) > 0 {
		if err := format.validateOutputOptions(); err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		if format.forcedTool || (format.grammar != nil && (len(stops) > 0 || req.Suffix != "" || req.BestOf > 1 || req.TTCMode != "")) {
			writeJSONError(w, http.StatusBadRequest, "Mini schema decoding requires one candidate without tools, stops or suffix")
			return
		}
	}
	if chat && req.Suffix != "" {
		writeJSONError(w, http.StatusBadRequest, "suffix requires a text completion")
		return
	}
	maxTokens := req.MaxTokens
	if maxTokens == 0 {
		maxTokens = req.MaxCompletionTokens
	}
	var promptIDs []int32
	var verifierPrompt string
	if chat {
		if len(req.Messages) == 0 {
			writeJSONError(w, http.StatusBadRequest, "messages must not be empty")
			return
		}
		converted := make([]chatCompletionMessage, len(req.Messages))
		for i, m := range req.Messages {
			converted[i] = chatCompletionMessage{Role: m.Role, Content: m.Content}
		}
		if format.grammar != nil {
			converted = append([]chatCompletionMessage{{Role: "system", Content: moeSchemaInstruction(req.ResponseFormat)}}, converted...)
		} else {
			stops = append(stops, "<|im_end|>")
		}
		promptText := formatChatPrompt(converted)
		promptIDs = slot.model.Tokenizer.Encode(promptText)
	} else {
		promptText, tokenIDs, perr := parseLoopedPromptRaw(req.Prompt)
		if perr != nil {
			writeJSONError(w, http.StatusBadRequest, perr.Error())
			return
		}
		verifierPrompt = promptText
		if len(tokenIDs) > 0 {
			if req.Suffix != "" {
				writeJSONError(w, http.StatusBadRequest, "suffix requires a plain text prefix")
				return
			}
			promptIDs = tokenIDs
		} else {
			if promptText == "" {
				writeJSONError(w, http.StatusBadRequest, "prompt is required")
				return
			}
			formatted, ok := completionPromptText(slot.model.Tokenizer, promptText, req.Suffix)
			if req.Suffix != "" && !ok {
				writeJSONError(w, http.StatusBadRequest, "suffix requires a plain prefix and a tokenizer with fill-in-the-middle tokens")
				return
			}
			promptIDs = slot.model.Tokenizer.Encode(formatted)
		}
	}
	if len(promptIDs) == 0 {
		writeJSONError(w, http.StatusBadRequest, "encoded prompt produced zero tokens")
		return
	}
	s.writeLoopedMoECompletion(w, r, alias, slot, loopedCompletionParams{
		grammar:     format.grammar,
		Chat:        chat,
		PromptIDs:   promptIDs,
		MaxTokens:   maxTokens,
		Temperature: req.Temperature,
		TopK:        req.TopK,
		TopP:        req.TopP,
		Seed:        req.Seed,
		StopStrings: stops,
		Stream:      req.Stream,
		BestOf:      req.BestOf,
		TTCMode:     req.TTCMode,
		Verifier:    req.Verifier,
		PromptText:  verifierPrompt,
	})
}

func (s *EmbedServer) writeLoopedMoECompletion(w http.ResponseWriter, r *http.Request, alias string, slot *loopedMoELMSlot, params loopedCompletionParams) {
	if slot == nil {
		writeJSONError(w, http.StatusNotFound, "unknown looped MoE model")
		return
	}
	if s.closed.Load() {
		writeJSONError(w, http.StatusServiceUnavailable, "server is shutting down")
		return
	}
	promptIDs := params.PromptIDs
	if len(promptIDs) == 0 {
		writeJSONError(w, http.StatusBadRequest, "encoded prompt produced zero tokens")
		return
	}
	promptTokenCount := len(promptIDs)
	maxNew := params.MaxTokens
	if maxNew <= 0 {
		maxNew = 64
	}
	if slot.model.MaxContext > 0 {
		if len(promptIDs) >= slot.model.MaxContext {
			promptIDs = promptIDs[len(promptIDs)-slot.model.MaxContext+1:]
		}
		if avail := slot.model.MaxContext - len(promptIDs); avail <= 0 {
			writeJSONError(w, http.StatusBadRequest, "prompt exceeds maximum context")
			return
		} else if maxNew > avail {
			maxNew = avail
		}
	}
	var infill bool
	if !params.Chat {
		_, infill = moeInfillSuffix(slot.model.Tokenizer, promptIDs)
		if infill {
			if params.grammar != nil {
				writeJSONError(w, http.StatusBadRequest, "Mini schema decoding cannot use an infill prompt")
				return
			}
			params.StopStrings = append(params.StopStrings, moeInfillStops(slot.model.Tokenizer, promptIDs)...)
		}
	}
	w.Header().Set("X-Eos-Backend", slot.backendName())
	w.Header().Set("X-Eos-Model-Kind", string(InferenceClassLoopedHybridMoE))
	if slot.model.Needle != nil {
		w.Header().Set("X-Eos-Needle-Active", strconv.FormatBool(!slot.model.NeedleInfillOnly || infill))
	}
	if slot.model.PrefixCache {
		w.Header().Set("X-Eos-Cached-Prompt-Tokens", "0")
	}
	opts := loopedGenerationOptions{
		grammar:      params.grammar,
		Infill:       infill,
		MaxNewTokens: maxNew,
		Temperature:  params.Temperature,
		TopK:         params.TopK,
		TopP:         params.TopP,
		Seed:         params.Seed,
		StopStrings:  params.StopStrings,
		BestOf:       params.BestOf,
		TTCMode:      params.TTCMode,
		Verifier:     params.Verifier,
		PromptText:   params.PromptText,
		cacheHit:     func(n int) { w.Header().Set("X-Eos-Cached-Prompt-Tokens", strconv.Itoa(n)) },
	}
	var stream loopedCompletionStream
	if params.Stream {
		stream = newLoopedCompletionStream(w, s.reqSeq.Add(1), alias, params.Chat)
		if params.BestOf <= 1 && params.grammar == nil {
			opts.emit = stream.emit
		}
	}
	res, elapsed, err := slot.generate(r.Context(), promptIDs, opts)
	if err != nil {
		if r.Context().Err() != nil {
			return
		}
		if stream.started {
			_ = writeRecurrentMoEEvent(w, map[string]any{"error": map[string]string{"message": err.Error(), "type": "server_error"}})
		} else {
			writeJSONError(w, http.StatusBadRequest, err.Error())
		}
		return
	}
	if params.grammar != nil && (!params.grammar.complete || !json.Valid([]byte(res.Text))) {
		w.Header().Set("X-Eos-Prompt-Tokens", strconv.Itoa(len(promptIDs)))
		w.Header().Set("X-Eos-Completion-Tokens", strconv.Itoa(len(res.TokenIDs)))
		writeJSONError(w, http.StatusUnprocessableEntity, "incomplete constrained output, increase max_tokens")
		return
	}
	w.Header().Set("X-Eos-Latency-Ms", strconv.FormatFloat(float64(elapsed.Microseconds())/1000.0, 'f', 3, 64))
	var tokPerSec float64
	if secs := elapsed.Seconds(); secs > 0 && len(res.TokenIDs) > 0 {
		tokPerSec = float64(len(res.TokenIDs)) / secs
	}
	w.Header().Set("X-Eos-Tokens-Per-Sec", strconv.FormatFloat(tokPerSec, 'f', 2, 64))

	finishReason := openAIFinishReason(res.StopReason)
	usage := map[string]int{
		"prompt_tokens":     promptTokenCount,
		"completion_tokens": len(res.TokenIDs),
		"total_tokens":      promptTokenCount + len(res.TokenIDs),
	}

	if !params.Stream {
		if params.Chat {
			writeJSONResponse(w, http.StatusOK, map[string]any{
				"id":      fmt.Sprintf("chatcmpl-%d", s.reqSeq.Add(1)),
				"object":  "chat.completion",
				"created": time.Now().Unix(),
				"model":   alias,
				"choices": []map[string]any{
					{
						"index": 0,
						"message": map[string]string{
							"role":    "assistant",
							"content": res.Text,
						},
						"finish_reason": finishReason,
					},
				},
				"usage": usage,
			})
			return
		}
		writeJSONResponse(w, http.StatusOK, map[string]any{
			"id":      fmt.Sprintf("cmpl-%d", s.reqSeq.Add(1)),
			"object":  "text_completion",
			"created": time.Now().Unix(),
			"model":   alias,
			"choices": []map[string]any{
				{
					"text":          res.Text,
					"index":         0,
					"logprobs":      nil,
					"finish_reason": finishReason,
				},
			},
			"usage":       usage,
			"stop_reason": res.StopReason,
		})
		return
	}

	if opts.emit == nil && res.Text != "" {
		if err := stream.emit(res.Text); err != nil {
			return
		}
	}
	if err := stream.start(); err != nil {
		return
	}
	if err := stream.chunk("", "", &finishReason, usage); err != nil {
		return
	}
	_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	_ = http.NewResponseController(w).Flush()
}

type loopedCompletionStream struct {
	w                 http.ResponseWriter
	chat, started     bool
	id, object, alias string
	created           int64
}

func newLoopedCompletionStream(w http.ResponseWriter, seq int64, alias string, chat bool) loopedCompletionStream {
	s := loopedCompletionStream{w: w, alias: alias, chat: chat, created: time.Now().Unix(), id: fmt.Sprintf("cmpl-%d", seq), object: "text_completion.chunk"}
	if chat {
		s.id = "chat" + s.id
		s.object = "chat.completion.chunk"
	}
	return s
}

func (s *loopedCompletionStream) start() error {
	if s.started {
		return nil
	}
	s.started = true
	h := s.w.Header()
	h.Set("Content-Type", "text/event-stream")
	h.Set("Cache-Control", "no-cache")
	if h.Get("X-Eos-Latency-Ms") == "" {
		h.Add("Trailer", "X-Eos-Latency-Ms, X-Eos-Tokens-Per-Sec")
	}
	s.w.WriteHeader(http.StatusOK)
	if s.chat {
		return s.chunk("", "assistant", nil, nil)
	}
	return nil
}

func (s *loopedCompletionStream) emit(text string) error {
	if err := s.start(); err != nil {
		return err
	}
	return s.chunk(text, "", nil, nil)
}

func (s *loopedCompletionStream) chunk(text, role string, finish *string, usage map[string]int) error {
	choice := recurrentMoECompletionChoice(s.chat, true, text, finish)
	if role != "" {
		choice["delta"] = map[string]string{"role": role, "content": text}
	}
	if !s.chat {
		choice["logprobs"] = nil
	}
	payload := map[string]any{"id": s.id, "object": s.object, "created": s.created, "model": s.alias, "choices": []map[string]any{choice}}
	if usage != nil {
		payload["usage"] = usage
	}
	return writeRecurrentMoEEvent(s.w, payload)
}

func (s *EmbedServer) routeLoopedLMRequest(native http.HandlerFunc) http.HandlerFunc {
	routed := s.routeLMRequest(native)
	if s == nil || len(s.loopedMoELMs) == 0 {
		return routed
	}
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || s.closed.Load() {
			routed(w, r)
			return
		}
		body := http.MaxBytesReader(w, r.Body, defaultEmbedServerMaxBodyBytes)
		defer body.Close()
		data, err := io.ReadAll(body)
		if err != nil {
			var limit *http.MaxBytesError
			if errors.As(err, &limit) {
				writeJSONError(w, http.StatusRequestEntityTooLarge, "completion request is too large")
			} else {
				writeJSONError(w, http.StatusBadRequest, "could not read completion request")
			}
			return
		}
		var fields map[string]json.RawMessage
		if err := json.Unmarshal(data, &fields); err != nil || fields == nil {
			writeJSONError(w, http.StatusBadRequest, "completion request must be a JSON object")
			return
		}
		var requested string
		if raw, ok := fields["model"]; ok {
			if err := json.Unmarshal(raw, &requested); err != nil {
				writeJSONError(w, http.StatusBadRequest, "model must be a string")
				return
			}
		}
		alias := strings.TrimSpace(requested)
		if alias == "" {
			alias = s.defaultAlias
			if s.loopedMoELMs[alias] == nil && s.upstreamLMs[alias] == nil && s.recurrentMoELMs[alias] == nil {
				if _, isProf := s.recurrentMoEProfiles[alias]; !isProf && len(s.lmOrdered) == 0 && len(s.lmNames) > 0 {
					alias = s.lmNames[0]
				}
			}
		}
		if slot := s.loopedMoELMs[alias]; slot != nil {
			s.handleLoopedMoECompletion(w, r, alias, slot, data)
			return
		}
		if slot := s.resolveLoopedMoESlot(alias); slot != nil {
			s.handleLoopedMoECompletion(w, r, slot.alias, slot, data)
			return
		}
		r.Body = io.NopCloser(bytes.NewReader(data))
		r.ContentLength = int64(len(data))
		routed(w, r)
	}
}
