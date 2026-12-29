package eosruntime

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"m31labs.dev/eos/runtime/backend"
)

// RecurrentMoEServerModel passes one loaded decoder and its expert workspace to Eos.
type RecurrentMoEServerModel struct {
	Decoder       *RecurrentMoETextModel
	Tokenizer     *HFBPETokenizer
	Name          string
	Packing       backend.ExpertPacking
	Storage       string
	ActiveBackend string
	MaxContext    int
	// PromptCacheBytes bounds the cached prompt and prefix state payloads.
	PromptCacheBytes int
	// ContinuationCache transfers the most recent session instead of cloning it.
	ContinuationCache bool
	// SharedPrefix keeps a single persistent CUDA root for two cooperative decoders.
	SharedPrefix bool
	ExpertStats  func() any
	CloseDevice  func() error
	// MaxBatch bounds concurrent resident decode sequences. Zero selects
	// serial for paged CUDA and auto otherwise. One always selects serial.
	MaxBatch int
	// InterleavePrefill enables running decode steps between prefill blocks (default off).
	InterleavePrefill bool
	// DefaultTTC configures an optional default test-time compute profile on the
	// base model alias (e.g. "auto", "think", "max", "best_of_n:4:majority_verify").
	DefaultTTC string
	// AdaptiveEntropyThreshold overrides the nats threshold for adaptive TTC (default 1.15).
	AdaptiveEntropyThreshold float64
	// DisableProfiles suppresses virtual "<alias>-auto/-think/-max" aliases in /v1/models.
	DisableProfiles bool
}

type recurrentMoELMSlot struct {
	model       RecurrentMoEServerModel
	defaultTTC  *RecurrentMoETTCProfile
	active      chan struct{}
	batch       *recurrentMoEBatchScheduler
	promptCache recurrentMoEPromptCache
	shared      *recurrentMoESharedPrefix
	encoded     atomic.Pointer[recurrentMoEEncodedArchive]
	closed      atomic.Bool
	requests    atomic.Int64
	tokens      atomic.Int64
	errors      atomic.Int64
	totalNanos  atomic.Int64
}

func (s *recurrentMoELMSlot) acquire(ctx context.Context) error {
	select {
	case <-ctx.Done():
		return ctx.Err()
	case s.active <- struct{}{}:
		if s.closed.Load() || ctx.Err() != nil {
			<-s.active
			return fmt.Errorf("RecurrentMoE request canceled or server closed")
		}
		return nil
	}
}

func (s *recurrentMoELMSlot) close() error {
	s.closed.Store(true)
	if s.batch != nil {
		s.batch.close()
		if s.model.Decoder != nil && s.model.Decoder.batch == s.batch {
			s.model.Decoder.batch = nil
		}
	}
	// A suspended agent still owns its branch. Drain admission before
	// taking the device lock so it can finish or observe cancellation.
	if s.shared != nil {
		for range cap(s.shared.members) {
			s.shared.members <- struct{}{}
		}
		defer func() {
			for range cap(s.shared.members) {
				<-s.shared.members
			}
		}()
	}
	s.active <- struct{}{}
	defer func() { <-s.active }()
	if s.shared != nil {
		s.shared.root.close()
		s.shared.semantic = nil
		s.encoded.Store(nil)
	}
	s.promptCache.close()
	if s.model.ActiveBackend == "cuda_paged" && s.model.Decoder != nil {
		s.model.Decoder.pagedBatchLimit.Store(0)
	}
	if s.model.CloseDevice != nil {
		return s.model.CloseDevice()
	}
	return nil
}

type recurrentMoEStreamOptions struct {
	IncludeUsage bool `json:"include_usage,omitempty"`
}

type recurrentMoECompletionRequest struct {
	grammar                  *recurrentMoEGrammar
	forcedTool               bool
	ResponseFormat           json.RawMessage `json:"response_format,omitempty"`
	disableToolCalls         bool
	Prompt                   string                       `json:"prompt"`
	Suffix                   string                       `json:"suffix,omitempty"`
	Messages                 []recurrentMoEChatMessage    `json:"messages"`
	MaxTokens                int                          `json:"max_tokens,omitempty"`
	MaxCompletionTokens      int                          `json:"max_completion_tokens,omitempty"`
	Temperature              float64                      `json:"temperature,omitempty"`
	TopK                     int                          `json:"top_k,omitempty"`
	TopP                     float64                      `json:"top_p,omitempty"`
	PresencePenalty          float64                      `json:"presence_penalty,omitempty"`
	FrequencyPenalty         float64                      `json:"frequency_penalty,omitempty"`
	RepetitionPenalty        float64                      `json:"repetition_penalty,omitempty"`
	Seed                     int64                        `json:"seed,omitempty"`
	Stop                     json.RawMessage              `json:"stop,omitempty"`
	Stream                   bool                         `json:"stream,omitempty"`
	StreamOptions            *recurrentMoEStreamOptions   `json:"stream_options,omitempty"`
	Tools                    []json.RawMessage  `json:"tools,omitempty"`
	ToolChoice               json.RawMessage    `json:"tool_choice,omitempty"`
	ReasoningEffort          string             `json:"reasoning_effort,omitempty"`
	EnableThinking           *bool              `json:"enable_thinking,omitempty"`
	BestOf                   int                `json:"best_of,omitempty"`
	Samples                  int                `json:"samples,omitempty"`
	TTCMode                  string             `json:"ttc_mode,omitempty"`
	Verifier                 string             `json:"verifier,omitempty"`
	StepVerifier             string             `json:"step_verifier,omitempty"`
	Survivors                int                `json:"survivors,omitempty"`
	StepTokens               int                `json:"step_tokens,omitempty"`
	IncludeGreedyAnchor      *bool              `json:"include_greedy_anchor,omitempty"`
	AdaptiveEntropyThreshold float64            `json:"adaptive_entropy_threshold,omitempty"`
	Needles                  []string           `json:"needles,omitempty"`
	AutoNeedles              bool               `json:"auto_needles,omitempty"`
}

// Some code tokenizers label file separators as ordinary vocabulary.
// Stop strings also hide the separator in streaming and batched output.
func moeInfillStops(tok *HFBPETokenizer, prompt []int32) []string {
	suffix, ok := moeInfillSuffix(tok, prompt)
	if !ok {
		return nil
	}
	var stops []string
	for _, marker := range []string{"<|file_sep|>", "<|file_separator|>", "<|fim_pad|>", "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<|repo_name|>"} {
		if _, ok := tok.TokenID(marker); ok {
			stops = append(stops, marker)
		}
	}
	// A model may copy the existing suffix and continue into unrelated
	// code. Match a complete, nontrivial suffix exactly. Single delimiters,
	// partial lines and long file tails make unreliable streaming stops.
	if len(suffix) > 0 && len(suffix) <= 128 {
		text := tok.DecodeWithOptions(suffix, false)
		if strings.HasSuffix(text, "\n") && len(strings.Fields(text)) >= 2 {
			stops = append(stops, text)
		}
	}
	return stops
}

func (s *EmbedServer) handleRecurrentMoECompletion(w http.ResponseWriter, r *http.Request, alias string, slot *recurrentMoELMSlot, body []byte) {
	s.handleRecurrentMoECompletionWithProfile(w, r, alias, slot, slot.defaultTTC, body)
}

func (s *EmbedServer) handleRecurrentMoECompletionWithProfile(w http.ResponseWriter, r *http.Request, alias string, slot *recurrentMoELMSlot, profile *RecurrentMoETTCProfile, body []byte) {
	var req recurrentMoECompletionRequest
	if err := json.Unmarshal(body, &req); err != nil {
		writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("invalid completion request: %v", err))
		return
	}
	if err := req.validateOutputOptions(); err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	chat := r.URL.Path == "/v1/chat/completions"
	if req.forcedTool && !chat {
		writeJSONError(w, http.StatusBadRequest, "tool_choice requires chat completions")
		return
	}
	prompt := req.Prompt
	if req.Suffix != "" {
		if chat || req.grammar != nil {
			writeJSONError(w, http.StatusBadRequest, "suffix requires an unconstrained text completion")
			return
		}
		var ok bool
		prompt, ok = completionPromptText(slot.model.Tokenizer, prompt, req.Suffix)
		if !ok {
			writeJSONError(w, http.StatusBadRequest, "suffix requires a plain prefix and a tokenizer with fill-in-the-middle tokens")
			return
		}
	}
	prefilledThink := false
	if chat {
		if len(req.Messages) == 0 {
			writeJSONError(w, http.StatusBadRequest, "messages must not be empty")
			return
		}
		if req.grammar != nil {
			req.constrainChat()
		}
		prompt, prefilledThink = formatRecurrentMoEChatPrompt(req)
	}
	if prompt == "" || req.MaxTokens < 0 || req.MaxCompletionTokens < 0 || req.Temperature < 0 || req.TopP < 0 || req.TopP > 1 || req.TopK < 0 ||
		req.PresencePenalty < -2 || req.PresencePenalty > 2 || req.FrequencyPenalty < -2 || req.FrequencyPenalty > 2 || req.RepetitionPenalty < 0 {
		writeJSONError(w, http.StatusBadRequest, "prompt and sampling options are invalid")
		return
	}
	limit := req.MaxTokens
	if limit == 0 {
		limit = req.MaxCompletionTokens
	}
	model := slot.model
	input, archiveTokens := slot.encodePrompt(prompt)
	if len(input) == 0 || len(input) >= model.MaxContext {
		writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("prompt and completion exceed %d tokens or prompt is empty", model.MaxContext))
		return
	}
	avail := model.MaxContext - len(input)
	if limit == 0 {
		if chat && (len(req.Tools) > 0 || req.Stream) {
			residentCap := avail
			if maxVis := model.Decoder.residentMaxVisibleLimit(); model.Decoder.residentPrefill && maxVis > 0 && len(input) < maxVis {
				residentCap = min(residentCap, maxVis-len(input))
			}
			limit = min(2048, residentCap)
		} else {
			limit = min(64, avail)
		}
	} else if limit > avail {
		if chat && len(req.Tools) > 0 {
			limit = avail
		} else {
			writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("prompt and completion exceed %d tokens or prompt is empty", model.MaxContext))
			return
		}
	}
	stops, err := parseStopStringsJSON(req.Stop)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	if req.grammar != nil && len(stops) > 0 {
		writeJSONError(w, http.StatusBadRequest, "constrained output cannot use stop strings")
		return
	}
	var stopIDs []int32
	if chat {
		if id, ok := model.Tokenizer.TokenID("<|im_end|>"); ok {
			stopIDs = append(stopIDs, id)
		}
	} else if req.grammar == nil {
		stops = append(stops, moeInfillStops(model.Tokenizer, input)...)
	}
	if profile != nil || req.BestOf > 1 || req.Samples > 1 || strings.TrimSpace(req.TTCMode) != "" || len(req.Needles) > 0 || req.AutoNeedles {
		if req.grammar != nil {
			writeJSONError(w, http.StatusBadRequest, "constrained output does not support test-time compute")
			return
		}
		s.handleRecurrentMoECompletionTTCWithProfile(w, r, alias, slot, profile, chat, prompt, input, req, limit, stopIDs, stops)
		return
	}
	w.Header().Set("X-Eos-Backend", model.ActiveBackend)
	w.Header().Set("X-Eos-Expert-Packing", string(model.Packing))
	w.Header().Set("X-Eos-Expert-Storage", model.Storage)
	cache := &slot.promptCache
	if slot.shared != nil {
		select {
		case slot.shared.members <- struct{}{}:
			defer func() { <-slot.shared.members }()
		case <-r.Context().Done():
			return
		}
		// Streaming callbacks may read the hit count during a sibling's turn.
		cache = &recurrentMoEPromptCache{limit: model.PromptCacheBytes, moveOnly: true, shared: slot.shared}
		if archiveTokens > 0 && req.grammar != nil && model.Decoder.evidence != nil &&
			model.Decoder.evidence.Version == 2 && os.Getenv("EOS_RECURRENT_MOE_ARCHIVE_CUT") == "1" {
			cache.archiveTokens = archiveTokens
		}
	}
	if slot.batch != nil {
		w.Header().Set("X-Eos-Max-Batch", strconv.Itoa(slot.batch.maxBatch))
	} else {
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
	var snapshot *recurrentMoEPromptSnapshot
	if slot.batch == nil {
		cache.resumed = 0
		snapshot = cache.match(input, max(1, model.Decoder.prefillBlockSize))
		if snapshot != nil {
			w.Header().Set("X-Eos-Cached-Prompt-Tokens", strconv.Itoa(len(snapshot.tokens)))
		}
	}
	start := time.Now()
	slot.requests.Add(1)
	defer func() { slot.totalNanos.Add(time.Since(start).Nanoseconds()) }()
	object, id := "text_completion", fmt.Sprintf("cmpl-%d", s.reqSeq.Add(1))
	if chat {
		object, id = "chat.completion", "chat"+id
	}
	response := map[string]any{"id": id, "model": alias, "created": start.Unix(), "object": object}
	var batchCached int
	setContinuationHeader := func() {
		if slot.batch != nil {
			if batchCached > 0 {
				w.Header().Set("X-Eos-Cached-Prompt-Tokens", strconv.Itoa(batchCached))
			}
			return
		}
		if cache.moveOnly {
			w.Header().Set("X-Eos-Cached-Prompt-Tokens", strconv.Itoa(cache.resumed))
		}
	}
	started := false
	startStream := func() error {
		if started {
			return nil
		}
		started = true
		setContinuationHeader()
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.WriteHeader(http.StatusOK)
		if chat {
			response["object"] = "chat.completion.chunk"
			response["choices"] = []any{map[string]any{"index": 0, "delta": map[string]string{"role": "assistant"}, "finish_reason": nil}}
			return writeRecurrentMoEEvent(w, response)
		}
		return nil
	}
	toolSchemas := parseRecurrentMoEToolSchemas(req.Tools)
	richChat := req.grammar == nil && chat && (prefilledThink || len(req.Tools) > 0)
	var streamParser *recurrentMoEStreamParser
	var emit func(string) error
	if req.Stream && req.grammar == nil {
		if richChat {
			streamParser = newRecurrentMoEStreamParser(prefilledThink, toolSchemas, id,
				func(reasoning string) error {
					if err := startStream(); err != nil {
						return err
					}
					response["choices"] = []any{map[string]any{"index": 0, "delta": map[string]any{"reasoning_content": reasoning}, "finish_reason": nil}}
					return writeRecurrentMoEEvent(w, response)
				},
				func(text string) error {
					if err := startStream(); err != nil {
						return err
					}
					response["choices"] = []any{recurrentMoECompletionChoice(chat, true, text, nil)}
					return writeRecurrentMoEEvent(w, response)
				},
				func(tc recurrentMoEToolCall) error {
					if err := startStream(); err != nil {
						return err
					}
					response["choices"] = []any{map[string]any{"index": 0, "delta": map[string]any{"tool_calls": []recurrentMoEToolCall{tc}}, "finish_reason": nil}}
					return writeRecurrentMoEEvent(w, response)
				},
			)
			streamParser.disableToolCalls = req.disableToolCalls
			emit = streamParser.Feed
		} else {
			emit = func(text string) error {
				if err := startStream(); err != nil {
					return err
				}
				response["choices"] = []any{recurrentMoECompletionChoice(chat, true, text, nil)}
				return writeRecurrentMoEEvent(w, response)
			}
		}
	}
	genOpts := GenerateOptions{MaxNewTokens: limit, Temperature: req.Temperature,
		TopK: req.TopK, TopP: req.TopP, PresencePenalty: req.PresencePenalty, FrequencyPenalty: req.FrequencyPenalty,
		RepetitionPenalty: req.RepetitionPenalty, Seed: req.Seed, StopTokenIDs: stopIDs, StopStrings: stops, Tokenizer: model.Tokenizer,
		KeepSpecialTokens: richChat, recurrentMoEGrammar: req.grammar}
	var res GenerateResult
	if slot.batch != nil && snapshot == nil && (cache == nil || !cache.moveOnly) {
		mtpWidth := model.Decoder.mtpDraftTokens
		if genOpts.recurrentMoEGrammar != nil {
			mtpWidth = 0
		}
		res, err = slot.batch.submit(r.Context(), input, genOpts, limit, mtpWidth, emit, func(cached int) {
			batchCached = cached
		})
	} else {
		res, err = model.Decoder.generate(r.Context(), input, genOpts, emit, cache, snapshot)
	}
	if err != nil {
		slot.errors.Add(1)
		if r.Context().Err() != nil {
			return
		}
		if errors.Is(err, errRecurrentMoEPrefixBusy) {
			writeJSONError(w, http.StatusConflict, err.Error())
			return
		}
		if started {
			_ = writeRecurrentMoEEvent(w, map[string]any{"error": map[string]string{"message": err.Error(), "type": "server_error"}})
			return
		}
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	slot.tokens.Add(int64(len(res.GeneratedTokens)))
	finish := openAIFinishReason(res.StopReason)
	var forced *recurrentMoEToolCall
	if req.grammar != nil {
		// Buffer until the root object closes. Even SSE clients must never
		// receive a partial object or a truncated tool invocation as success.
		if !req.grammar.complete || !json.Valid([]byte(res.GeneratedText)) {
			// Account for completed GPU work without returning partial JSON.
			setContinuationHeader()
			w.Header().Set("X-Eos-Prompt-Tokens", strconv.Itoa(len(input)))
			w.Header().Set("X-Eos-Completion-Tokens", strconv.Itoa(len(res.GeneratedTokens)))
			writeJSONError(w, http.StatusUnprocessableEntity, "incomplete constrained output, increase max_tokens")
			return
		}
		if req.forcedTool {
			call, err := recurrentMoEForcedCall(res.GeneratedText, id)
			if err != nil {
				writeJSONError(w, http.StatusInternalServerError, "invalid tool output")
				return
			}
			forced = &call
			finish = "tool_calls"
		}
	}
	cachedTokens := 0
	if slot.batch != nil {
		cachedTokens = batchCached
	} else if cache != nil && cache.moveOnly {
		cachedTokens = cache.resumed
	} else if snapshot != nil {
		cachedTokens = len(snapshot.tokens)
	}
	usage := buildRecurrentMoEUsage(len(input), len(res.GeneratedTokens), cachedTokens)
	if req.Stream {
		if streamParser != nil {
			if err := streamParser.Flush(); err != nil {
				return
			}
			if len(streamParser.toolCalls) > 0 {
				finish = "tool_calls"
			}
		}
		if err := startStream(); err != nil {
			return
		}
		if req.grammar != nil {
			if forced != nil {
				index := 0
				forced.Index = &index
				response["choices"] = []any{map[string]any{"index": 0, "delta": map[string]any{"tool_calls": []recurrentMoEToolCall{*forced}}, "finish_reason": nil}}
			} else {
				response["choices"] = []any{recurrentMoECompletionChoice(chat, true, res.GeneratedText, nil)}
			}
			if writeRecurrentMoEEvent(w, response) != nil {
				return
			}
		}
		if richChat || forced != nil {
			response["choices"] = []any{map[string]any{"index": 0, "delta": map[string]any{}, "finish_reason": finish}}
		} else {
			response["choices"] = []any{recurrentMoECompletionChoice(chat, true, "", finish)}
		}
		if writeRecurrentMoEEvent(w, response) == nil {
			if req.StreamOptions != nil && req.StreamOptions.IncludeUsage {
				usageEvent := map[string]any{
					"id":      id,
					"model":   alias,
					"created": start.Unix(),
					"object":  response["object"],
					"choices": []any{},
					"usage":   usage,
				}
				if writeRecurrentMoEEvent(w, usageEvent) != nil {
					return
				}
			}
			_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
			_ = http.NewResponseController(w).Flush()
		}
		return
	}
	response["usage"] = usage
	setContinuationHeader()
	setLMResponseHeaders(w, model.ActiveBackend, time.Since(start), len(res.GeneratedTokens))
	if forced != nil {
		response["choices"] = []any{map[string]any{"index": 0, "message": map[string]any{"role": "assistant", "content": nil, "tool_calls": []recurrentMoEToolCall{*forced}}, "finish_reason": finish}}
	} else if richChat {
		parsed := parseRecurrentMoEAssistantOutputWithOptions(res.GeneratedText, prefilledThink, toolSchemas, id, req.disableToolCalls)
		msg := map[string]any{"role": "assistant", "content": parsed.Content}
		if parsed.Reasoning != "" {
			msg["reasoning_content"] = parsed.Reasoning
		}
		if len(parsed.ToolCalls) > 0 {
			msg["tool_calls"] = parsed.ToolCalls
			finish = "tool_calls"
		}
		response["choices"] = []any{map[string]any{"index": 0, "message": msg, "finish_reason": finish}}
	} else {
		response["choices"] = []any{recurrentMoECompletionChoice(chat, false, res.GeneratedText, finish)}
	}
	writeJSONResponse(w, http.StatusOK, response)
}

func buildRecurrentMoEUsage(promptTokens, completionTokens, cachedTokens int) map[string]any {
	usage := map[string]any{
		"prompt_tokens":     promptTokens,
		"completion_tokens": completionTokens,
		"total_tokens":      promptTokens + completionTokens,
	}
	if cachedTokens > 0 {
		if cachedTokens > promptTokens {
			cachedTokens = promptTokens
		}
		usage["prompt_tokens_details"] = map[string]int{"cached_tokens": cachedTokens}
	}
	return usage
}

func recurrentMoECompletionChoice(chat, stream bool, content string, finish any) map[string]any {
	choice := map[string]any{"index": 0, "finish_reason": finish}
	switch {
	case !chat:
		choice["text"] = content
	case stream:
		choice["delta"] = map[string]string{"content": content}
	default:
		choice["message"] = map[string]string{"role": "assistant", "content": content}
	}
	return choice
}

func writeRecurrentMoEEvent(w http.ResponseWriter, event any) error {
	data, err := json.Marshal(event)
	if err != nil {
		return err
	}
	if _, err := fmt.Fprintf(w, "data: %s\n\n", data); err != nil {
		return err
	}
	return http.NewResponseController(w).Flush()
}

func openRecurrentMoELMSlots(models map[string]RecurrentMoEServerModel) (map[string]*recurrentMoELMSlot, error) {
	slots := make(map[string]*recurrentMoELMSlot, len(models))
	var start []func()
	backends := make(map[*RecurrentMoETextModel]string)
	for alias, model := range models {
		if strings.TrimSpace(alias) == "" || model.Decoder == nil || model.Tokenizer == nil || model.ActiveBackend == "" || model.PromptCacheBytes < 0 {
			return nil, fmt.Errorf("invalid native RecurrentMoE LM configuration for %q", alias)
		}
		// Each slot owns a scheduler and prompt cache. Independent slots
		// cannot share a paged decoder's budget, even with equal limits.
		if prev, seen := backends[model.Decoder]; seen && (prev == "cuda_paged" || model.ActiveBackend == "cuda_paged") {
			return nil, fmt.Errorf("paged CUDA decoder for %q cannot be shared across model slots", alias)
		}
		backends[model.Decoder] = model.ActiveBackend
		if model.ActiveBackend == "cuda_paged" {
			model.MaxBatch = max(1, model.MaxBatch)
		}
		if model.MaxContext <= 0 {
			model.MaxContext = 4096
		}
		model.MaxContext = min(model.MaxContext, model.Decoder.cfg.MaxPositions)
		defaultProf, err := ParseRecurrentMoEDefaultTTC(model.DefaultTTC, model.AdaptiveEntropyThreshold)
		if err != nil {
			return nil, fmt.Errorf("invalid default TTC for %q: %w", alias, err)
		}
		if model.SharedPrefix && !model.ContinuationCache {
			return nil, fmt.Errorf("RecurrentMoE shared prefix requires continuation cache for %q", alias)
		}
		if model.ContinuationCache && (model.PromptCacheBytes <= 0 || model.MaxBatch > 1 || !model.Decoder.residentPrefill || model.Decoder.mtpDraftTokens > 0) {
			return nil, fmt.Errorf("invalid serial RecurrentMoE continuation cache configuration for %q", alias)
		}
		slot := &recurrentMoELMSlot{model: model, defaultTTC: defaultProf, active: make(chan struct{}, 1), promptCache: recurrentMoEPromptCache{limit: model.PromptCacheBytes, moveOnly: model.ContinuationCache}}
		if model.SharedPrefix {
			slot.shared = &recurrentMoESharedPrefix{active: slot.active, members: make(chan struct{}, 2)}
		}
		if !model.ContinuationCache && !model.SharedPrefix && model.MaxBatch != 1 {
			batchExec := model.Decoder.batchExecutor()
			maxBatch := 1
			if batchExec != nil {
				maxBatch = batchExec.MaxResidentBatch()
			}
			if model.ActiveBackend == "cuda_paged" && model.MaxBatch > 1 && model.MaxBatch > maxBatch {
				return nil, fmt.Errorf("paged CUDA decode for %q requested batch %d, mapped backend supports %d", alias, model.MaxBatch, maxBatch)
			}
			if model.MaxBatch > 0 {
				maxBatch = min(maxBatch, model.MaxBatch)
			}
			if maxBatch > 1 {
				start = append(start, func() {
					sched := newRecurrentMoEBatchScheduler(model.Decoder, batchExec, maxBatch, model.InterleavePrefill, &slot.promptCache)
					slot.batch = sched
					model.Decoder.batch = sched
				})
			}
		}
		slots[alias] = slot
	}
	// Validate every alias before changing a decoder or starting a worker.
	for _, slot := range slots {
		if model := slot.model; model.ActiveBackend == "cuda_paged" {
			model.Decoder.pagedBatchLimit.Store(int32(model.MaxBatch))
		}
	}
	for _, launch := range start {
		launch()
	}
	return slots, nil
}
