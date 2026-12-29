package eosruntime

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"time"
)

type recurrentMoEReasonRequest struct {
	Model               string                  `json:"model"`
	Prompt              string                  `json:"prompt,omitempty"`
	Messages            []chatCompletionMessage `json:"messages,omitempty"`
	Mode                string                  `json:"mode,omitempty"`
	Verifier            string                  `json:"verifier,omitempty"`
	StepVerifier        string                  `json:"step_verifier,omitempty"`
	Samples             int                     `json:"samples,omitempty"`
	BestOf              int                     `json:"best_of,omitempty"`
	N                   int                     `json:"n,omitempty"`
	Survivors           int                     `json:"survivors,omitempty"`
	StepTokens          int                     `json:"step_tokens,omitempty"`
	MaxPruneRounds      int                     `json:"max_prune_rounds,omitempty"`
	MaxTokens           int                     `json:"max_tokens,omitempty"`
	Temperature         float64                 `json:"temperature,omitempty"`
	TopK                int                     `json:"top_k,omitempty"`
	TopP                float64                 `json:"top_p,omitempty"`
	Seed                int64                   `json:"seed,omitempty"`
	IncludeGreedyAnchor *bool                   `json:"include_greedy_anchor,omitempty"`
	Stop                json.RawMessage         `json:"stop,omitempty"`
	VerifyPrompt             string                  `json:"verify_prompt,omitempty"`
	StepVerifyPrompt         string                  `json:"step_verify_prompt,omitempty"`
	ReturnCandidates         *bool                   `json:"return_candidates,omitempty"`
	AdaptiveEntropyThreshold float64                 `json:"adaptive_entropy_threshold,omitempty"`
	Needles                  []string                `json:"needles,omitempty"`
	AutoNeedles              bool                    `json:"auto_needles,omitempty"`
}

func (s *EmbedServer) handleRecurrentMoEReason(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	body := http.MaxBytesReader(w, r.Body, defaultEmbedServerMaxBodyBytes)
	defer body.Close()
	var req recurrentMoEReasonRequest
	if err := json.NewDecoder(body).Decode(&req); err != nil {
		var tooLarge *http.MaxBytesError
		if errors.As(err, &tooLarge) {
			writeJSONError(w, http.StatusRequestEntityTooLarge, "reason request is too large")
			return
		}
		writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("invalid reason request: %v", err))
		return
	}
	alias := strings.TrimSpace(req.Model)
	if alias == "" {
		alias = s.defaultAlias
		if alias == "" && len(s.lmNames) == 1 {
			alias = s.lmNames[0]
		}
	}
	slot := s.recurrentMoELMs[alias]
	var profile *RecurrentMoETTCProfile
	if slot == nil {
		if b, ok := s.recurrentMoEProfiles[alias]; ok {
			slot = b.slot
			p := b.profile
			profile = &p
		}
	}
	if slot == nil {
		writeJSONError(w, http.StatusNotFound, "RecurrentMoE model not found")
		return
	}
	chat := len(req.Messages) > 0
	prompt := req.Prompt
	if chat {
		prompt = formatChatPrompt(req.Messages)
	}
	if prompt == "" || req.MaxTokens < 0 || req.Temperature < 0 || req.TopP < 0 || req.TopP > 1 || req.TopK < 0 {
		writeJSONError(w, http.StatusBadRequest, "prompt and sampling options are invalid")
		return
	}
	samples := req.Samples
	if samples == 0 {
		samples = req.BestOf
	}
	if samples == 0 {
		samples = req.N
	}
	limit := req.MaxTokens
	if limit == 0 {
		limit = 256
	}
	model := slot.model
	input := model.Tokenizer.Encode(prompt)
	if len(input) == 0 || limit > model.MaxContext-len(input) {
		writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("prompt and completion exceed %d tokens or prompt is empty", model.MaxContext))
		return
	}
	stops, err := parseStopStringsJSON(req.Stop)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	var stopIDs []int32
	if chat {
		if id, ok := model.Tokenizer.TokenID("<|im_end|>"); ok {
			stopIDs = append(stopIDs, id)
		}
	}
	includeGreedy := true
	if req.IncludeGreedyAnchor != nil {
		includeGreedy = *req.IncludeGreedyAnchor
	}
	returnCandidates := true
	if req.ReturnCandidates != nil {
		returnCandidates = *req.ReturnCandidates
	}

	opts := RecurrentMoETTCOptions{
		Mode:                     RecurrentMoETTCMode(strings.ToLower(strings.TrimSpace(req.Mode))),
		Verifier:                 RecurrentMoETTCVerifier(strings.ToLower(strings.TrimSpace(req.Verifier))),
		StepVerifier:             RecurrentMoETTCVerifier(strings.ToLower(strings.TrimSpace(req.StepVerifier))),
		Samples:                  samples,
		Survivors:                req.Survivors,
		StepTokens:               req.StepTokens,
		MaxPruneRounds:           req.MaxPruneRounds,
		MaxNewTokens:             limit,
		Temperature:              req.Temperature,
		TopK:                     req.TopK,
		TopP:                     req.TopP,
		Seed:                     req.Seed,
		IncludeGreedyAnchor:      includeGreedy,
		StopTokenIDs:             stopIDs,
		StopStrings:              stops,
		Tokenizer:                model.Tokenizer,
		VerifyPrompt:             req.VerifyPrompt,
		StepVerifyPrompt:         req.StepVerifyPrompt,
		AdaptiveEntropyThreshold: req.AdaptiveEntropyThreshold,
	}
	applyRecurrentMoETTCProfileDefaults(&opts, profile, req.IncludeGreedyAnchor != nil)
	var routedNeedles []string
	if len(req.Needles) > 0 || req.AutoNeedles {
		effSamples := opts.Samples
		if effSamples <= 0 {
			effSamples = 4
		}
		if adapters, ids := s.resolveRecurrentMoETTCBranchAdapters(r.Context(), prompt, req.Needles, req.AutoNeedles, effSamples); len(adapters) > 0 {
			opts.BranchAdapters = adapters
			opts.PreserveAdapterQuotas = true
			routedNeedles = ids
		}
	}
	s.executeRecurrentMoETTC(w, r, alias, slot, chat, input, opts, returnCandidates, false, false, routedNeedles)
}

func applyRecurrentMoETTCProfileDefaults(opts *RecurrentMoETTCOptions, profile *RecurrentMoETTCProfile, hasGreedyOverride bool) {
	if profile == nil {
		return
	}
	if opts.Mode == "" {
		opts.Mode = profile.Mode
	}
	if opts.Samples == 0 {
		opts.Samples = profile.Samples
	}
	if opts.Survivors == 0 {
		opts.Survivors = profile.Survivors
	}
	if opts.StepTokens == 0 {
		opts.StepTokens = profile.StepTokens
	}
	if opts.Verifier == "" {
		opts.Verifier = profile.Verifier
	}
	if opts.StepVerifier == "" {
		opts.StepVerifier = profile.StepVerifier
	}
	if opts.AdaptiveEntropyThreshold <= 0 {
		opts.AdaptiveEntropyThreshold = profile.AdaptiveEntropyThreshold
	}
	if !hasGreedyOverride {
		opts.IncludeGreedyAnchor = profile.IncludeGreedyAnchor
	}
}

func (s *EmbedServer) resolveRecurrentMoETTCBranchAdapters(ctx context.Context, promptText string, needleIDs []string, autoRoute bool, samples int) ([]RecurrentMoEBranchAdapter, []string) {
	if s.delegate == nil {
		return nil, nil
	}
	return s.delegate.BuildRecurrentMoETTCBranchAdapters(ctx, promptText, needleIDs, autoRoute, samples)
}

func (s *EmbedServer) handleRecurrentMoECompletionTTC(w http.ResponseWriter, r *http.Request, alias string, slot *recurrentMoELMSlot,
	chat bool, input []int32, req recurrentMoECompletionRequest, limit int, stopIDs []int32, stops []string) {
	s.handleRecurrentMoECompletionTTCWithProfile(w, r, alias, slot, nil, chat, "", input, req, limit, stopIDs, stops)
}

func (s *EmbedServer) handleRecurrentMoECompletionTTCWithProfile(w http.ResponseWriter, r *http.Request, alias string, slot *recurrentMoELMSlot,
	profile *RecurrentMoETTCProfile, chat bool, promptText string, input []int32, req recurrentMoECompletionRequest, limit int, stopIDs []int32, stops []string) {
	samples := req.BestOf
	if samples == 0 {
		samples = req.Samples
	}
	includeGreedy := true
	if req.IncludeGreedyAnchor != nil {
		includeGreedy = *req.IncludeGreedyAnchor
	}
	opts := RecurrentMoETTCOptions{
		Mode:                     RecurrentMoETTCMode(strings.ToLower(strings.TrimSpace(req.TTCMode))),
		Verifier:                 RecurrentMoETTCVerifier(strings.ToLower(strings.TrimSpace(req.Verifier))),
		StepVerifier:             RecurrentMoETTCVerifier(strings.ToLower(strings.TrimSpace(req.StepVerifier))),
		Samples:                  samples,
		Survivors:                req.Survivors,
		StepTokens:               req.StepTokens,
		MaxNewTokens:             limit,
		Temperature:              req.Temperature,
		TopK:                     req.TopK,
		TopP:                     req.TopP,
		Seed:                     req.Seed,
		IncludeGreedyAnchor:      includeGreedy,
		StopTokenIDs:             stopIDs,
		StopStrings:              stops,
		Tokenizer:                slot.model.Tokenizer,
		AdaptiveEntropyThreshold: req.AdaptiveEntropyThreshold,
	}
	applyRecurrentMoETTCProfileDefaults(&opts, profile, req.IncludeGreedyAnchor != nil)
	if batchExec := slot.model.Decoder.batchExecutor(); batchExec != nil {
		maxB := slot.model.Decoder.parallelBatchLimit(batchExec)
		if opts.Samples > maxB && maxB >= 2 {
			opts.Samples = maxB
		}
	}
	var routedNeedles []string
	if len(req.Needles) > 0 || req.AutoNeedles {
		effSamples := opts.Samples
		if effSamples <= 0 {
			effSamples = 4
		}
		if adapters, ids := s.resolveRecurrentMoETTCBranchAdapters(r.Context(), promptText, req.Needles, req.AutoNeedles, effSamples); len(adapters) > 0 {
			opts.BranchAdapters = adapters
			opts.PreserveAdapterQuotas = true
			routedNeedles = ids
		}
	}
	s.executeRecurrentMoETTC(w, r, alias, slot, chat, input, opts, false, true, req.Stream, routedNeedles)
}

func (s *EmbedServer) executeRecurrentMoETTC(w http.ResponseWriter, r *http.Request, alias string, slot *recurrentMoELMSlot,
	chat bool, input []int32, opts RecurrentMoETTCOptions, returnCandidates, openAIFormat, stream bool, routedNeedles []string) {
	model := slot.model
	if slot.batch == nil {
		if err := slot.acquire(r.Context()); err != nil {
			writeJSONError(w, http.StatusServiceUnavailable, err.Error())
			return
		}
		defer func() { <-slot.active }()
	}
	if s.closed.Load() || slot.closed.Load() {
		writeJSONError(w, http.StatusServiceUnavailable, "server is shutting down")
		return
	}

	w.Header().Set("X-Eos-Backend", model.ActiveBackend)
	w.Header().Set("X-Eos-Expert-Packing", string(model.Packing))
	w.Header().Set("X-Eos-Expert-Storage", model.Storage)
	if slot.batch != nil {
		w.Header().Set("X-Eos-Max-Batch", strconv.Itoa(slot.batch.maxBatch))
	}

	start := time.Now()
	slot.requests.Add(1)
	defer func() { slot.totalNanos.Add(time.Since(start).Nanoseconds()) }()

	res, err := model.Decoder.GenerateTTC(r.Context(), input, opts)
	if err != nil {
		slot.errors.Add(1)
		if r.Context().Err() != nil {
			return
		}
		status := http.StatusInternalServerError
		msg := err.Error()
		if strings.Contains(msg, "requires a resident batch executor") || strings.Contains(msg, "paged tree self-verification requires") ||
			strings.Contains(msg, "unsupported RecurrentMoE TTC") || strings.Contains(msg, "must be in") || strings.Contains(msg, "exceeds max context") {
			status = http.StatusBadRequest
		}
		writeJSONError(w, status, msg)
		return
	}

	slot.tokens.Add(int64(res.Stats.TotalGeneratedTokens))
	w.Header().Set("X-Eos-TTC-Mode", string(res.Stats.Mode))
	w.Header().Set("X-Eos-TTC-Samples", strconv.Itoa(res.Stats.Samples))
	w.Header().Set("X-Eos-TTC-Prefills-Saved", strconv.Itoa(res.Stats.PrefillsSaved))
	if res.Stats.Mode == RecurrentMoETTCAdaptive {
		w.Header().Set("X-Eos-TTC-Escalated", strconv.FormatBool(res.Stats.AdaptiveEscalated))
		if res.Stats.AdaptiveEscalated {
			w.Header().Set("X-Eos-TTC-Trigger-Step", strconv.Itoa(res.Stats.AdaptiveTriggerStep))
			w.Header().Set("X-Eos-TTC-Trigger-Entropy", strconv.FormatFloat(res.Stats.AdaptiveTriggerEntropy, 'f', 4, 64))
		}
	}
	if len(routedNeedles) > 0 {
		w.Header().Set("X-Eos-TTC-Needles", strings.Join(routedNeedles, ","))
	}
	if res.Winner.AdapterID != "" {
		w.Header().Set("X-Eos-Winning-Adapter", res.Winner.AdapterID)
	}
	setLMResponseHeaders(w, model.ActiveBackend, time.Since(start), res.Stats.TotalGeneratedTokens)

	finish := openAIFinishReason(res.Winner.StopReason)
	object, id := "reasoning.completion", fmt.Sprintf("rsn-%d", s.reqSeq.Add(1))
	if openAIFormat {
		object, id = "text_completion", fmt.Sprintf("cmpl-%d", s.reqSeq.Add(1))
		if chat {
			object, id = "chat.completion", "chat"+id
		}
	}
	if stream && openAIFormat {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.WriteHeader(http.StatusOK)
		chunk := map[string]any{"id": id, "model": alias, "created": start.Unix(), "object": object}
		if chat {
			chunk["object"] = "chat.completion.chunk"
			chunk["choices"] = []any{map[string]any{"index": 0, "delta": map[string]string{"role": "assistant"}, "finish_reason": nil}}
			if writeRecurrentMoEEvent(w, chunk) != nil {
				return
			}
		}
		if res.Winner.Text != "" {
			chunk["choices"] = []any{recurrentMoECompletionChoice(chat, true, res.Winner.Text, nil)}
			if writeRecurrentMoEEvent(w, chunk) != nil {
				return
			}
		}
		chunk["choices"] = []any{recurrentMoECompletionChoice(chat, true, "", finish)}
		chunk["usage"] = map[string]int{
			"prompt_tokens":           len(input),
			"completion_tokens":       len(res.Winner.Tokens),
			"total_completion_tokens": res.Stats.TotalGeneratedTokens,
			"total_tokens":            len(input) + res.Stats.TotalGeneratedTokens,
		}
		if writeRecurrentMoEEvent(w, chunk) == nil {
			_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
			_ = http.NewResponseController(w).Flush()
		}
		return
	}
	response := map[string]any{
		"id":      id,
		"object":  object,
		"created": start.Unix(),
		"model":   alias,
		"choices": []any{recurrentMoECompletionChoice(chat, false, res.Winner.Text, finish)},
		"usage": map[string]int{
			"prompt_tokens":            len(input),
			"completion_tokens":        len(res.Winner.Tokens),
			"total_completion_tokens":  res.Stats.TotalGeneratedTokens,
			"total_tokens":             len(input) + res.Stats.TotalGeneratedTokens,
		},
		"ttc": map[string]any{
			"winner_index": res.WinnerIndex,
			"winner":       res.Winner,
			"stats":        res.Stats,
		},
	}
	if returnCandidates {
		response["ttc"].(map[string]any)["candidates"] = res.Candidates
	}
	writeJSONResponse(w, http.StatusOK, response)
}
