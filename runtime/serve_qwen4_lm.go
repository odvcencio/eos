package eosruntime

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"m31labs.dev/eos/runtime/backend"
)

// Qwen4ServerModel passes one loaded decoder and its expert workspace to Eos.
type Qwen4ServerModel struct {
	Decoder       *Qwen4TextModel
	Tokenizer     *HFBPETokenizer
	Name          string
	Packing       backend.ExpertPacking
	Storage       string
	ActiveBackend string
	MaxContext    int
	// PromptCacheBytes bounds the cached prompt and prefix state payloads.
	PromptCacheBytes int
	ExpertStats      func() any
	CloseDevice      func() error
	// MaxBatch bounds concurrent resident decode sequences (0 = auto, 1 = serial).
	MaxBatch int
	// DefaultTTC configures an optional default test-time compute profile on the
	// base model alias (e.g. "auto", "think", "max", "best_of_n:4:majority_verify").
	DefaultTTC string
	// AdaptiveEntropyThreshold overrides the nats threshold for adaptive TTC (default 1.15).
	AdaptiveEntropyThreshold float64
	// DisableProfiles suppresses virtual "<alias>-auto/-think/-max" aliases in /v1/models.
	DisableProfiles bool
}

type qwen4LMSlot struct {
	model       Qwen4ServerModel
	defaultTTC  *Qwen4TTCProfile
	active      chan struct{}
	batch       *qwen4BatchScheduler
	promptCache qwen4PromptCache
	closed      atomic.Bool
	requests    atomic.Int64
	tokens      atomic.Int64
	errors      atomic.Int64
	totalNanos  atomic.Int64
}

func (s *qwen4LMSlot) acquire(ctx context.Context) error {
	select {
	case <-ctx.Done():
		return ctx.Err()
	case s.active <- struct{}{}:
		if s.closed.Load() || ctx.Err() != nil {
			<-s.active
			return fmt.Errorf("Qwen4 request canceled or server closed")
		}
		return nil
	}
}

func (s *qwen4LMSlot) close() error {
	s.closed.Store(true)
	if s.batch != nil {
		s.batch.close()
		if s.model.Decoder != nil && s.model.Decoder.batch == s.batch {
			s.model.Decoder.batch = nil
		}
	}
	s.active <- struct{}{}
	defer func() { <-s.active }()
	s.promptCache.close()
	if s.model.CloseDevice != nil {
		return s.model.CloseDevice()
	}
	return nil
}

type qwen4CompletionRequest struct {
	Prompt                   string             `json:"prompt"`
	Messages                 []qwen4ChatMessage `json:"messages"`
	MaxTokens                int                `json:"max_tokens,omitempty"`
	MaxCompletionTokens      int                `json:"max_completion_tokens,omitempty"`
	Temperature              float64            `json:"temperature,omitempty"`
	TopK                     int                `json:"top_k,omitempty"`
	TopP                     float64            `json:"top_p,omitempty"`
	Seed                     int64              `json:"seed,omitempty"`
	Stop                     json.RawMessage    `json:"stop,omitempty"`
	Stream                   bool               `json:"stream,omitempty"`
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

func (s *EmbedServer) handleQwen4Completion(w http.ResponseWriter, r *http.Request, alias string, slot *qwen4LMSlot, body []byte) {
	s.handleQwen4CompletionWithProfile(w, r, alias, slot, slot.defaultTTC, body)
}

func (s *EmbedServer) handleQwen4CompletionWithProfile(w http.ResponseWriter, r *http.Request, alias string, slot *qwen4LMSlot, profile *Qwen4TTCProfile, body []byte) {
	var req qwen4CompletionRequest
	if err := json.Unmarshal(body, &req); err != nil {
		writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("invalid completion request: %v", err))
		return
	}
	chat := r.URL.Path == "/v1/chat/completions"
	prompt := req.Prompt
	prefilledThink := false
	if chat {
		if len(req.Messages) == 0 {
			writeJSONError(w, http.StatusBadRequest, "messages must not be empty")
			return
		}
		prompt, prefilledThink = formatQwen4ChatPrompt(req)
	}
	if prompt == "" || req.MaxTokens < 0 || req.MaxCompletionTokens < 0 || req.Temperature < 0 || req.TopP < 0 || req.TopP > 1 || req.TopK < 0 {
		writeJSONError(w, http.StatusBadRequest, "prompt and sampling options are invalid")
		return
	}
	limit := req.MaxTokens
	if limit == 0 {
		limit = req.MaxCompletionTokens
	}
	model := slot.model
	input := model.Tokenizer.Encode(prompt)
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
	var stopIDs []int32
	if chat {
		if id, ok := model.Tokenizer.TokenID("<|im_end|>"); ok {
			stopIDs = append(stopIDs, id)
		}
	}
	if profile != nil || req.BestOf > 1 || req.Samples > 1 || strings.TrimSpace(req.TTCMode) != "" || len(req.Needles) > 0 || req.AutoNeedles {
		s.handleQwen4CompletionTTCWithProfile(w, r, alias, slot, profile, chat, prompt, input, req, limit, stopIDs, stops)
		return
	}
	w.Header().Set("X-Eos-Backend", model.ActiveBackend)
	w.Header().Set("X-Eos-Expert-Packing", string(model.Packing))
	w.Header().Set("X-Eos-Expert-Storage", model.Storage)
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
	var snapshot *qwen4PromptSnapshot
	if slot.batch == nil {
		snapshot = slot.promptCache.match(input, max(1, model.Decoder.prefillBlockSize))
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
	started := false
	startStream := func() error {
		if started {
			return nil
		}
		started = true
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.WriteHeader(http.StatusOK)
		if chat {
			response["object"] = "chat.completion.chunk"
			response["choices"] = []any{map[string]any{"index": 0, "delta": map[string]string{"role": "assistant"}, "finish_reason": nil}}
			return writeQwen4Event(w, response)
		}
		return nil
	}
	toolSchemas := parseQwen4ToolSchemas(req.Tools)
	richChat := chat && (prefilledThink || len(req.Tools) > 0)
	var streamParser *qwen4StreamParser
	var emit func(string) error
	if req.Stream {
		if richChat {
			streamParser = newQwen4StreamParser(prefilledThink, toolSchemas, id,
				func(reasoning string) error {
					if err := startStream(); err != nil {
						return err
					}
					response["choices"] = []any{map[string]any{"index": 0, "delta": map[string]any{"reasoning_content": reasoning}, "finish_reason": nil}}
					return writeQwen4Event(w, response)
				},
				func(text string) error {
					if err := startStream(); err != nil {
						return err
					}
					response["choices"] = []any{qwen4CompletionChoice(chat, true, text, nil)}
					return writeQwen4Event(w, response)
				},
				func(tc qwen4ToolCall) error {
					if err := startStream(); err != nil {
						return err
					}
					response["choices"] = []any{map[string]any{"index": 0, "delta": map[string]any{"tool_calls": []qwen4ToolCall{tc}}, "finish_reason": nil}}
					return writeQwen4Event(w, response)
				},
			)
			emit = streamParser.Feed
		} else {
			emit = func(text string) error {
				if err := startStream(); err != nil {
					return err
				}
				response["choices"] = []any{qwen4CompletionChoice(chat, true, text, nil)}
				return writeQwen4Event(w, response)
			}
		}
	}
	res, err := model.Decoder.generate(r.Context(), input, GenerateOptions{MaxNewTokens: limit, Temperature: req.Temperature,
		TopK: req.TopK, TopP: req.TopP, Seed: req.Seed, StopTokenIDs: stopIDs, StopStrings: stops, Tokenizer: model.Tokenizer,
		KeepSpecialTokens: richChat}, emit,
		&slot.promptCache, snapshot)
	if err != nil {
		slot.errors.Add(1)
		if r.Context().Err() != nil {
			return
		}
		if started {
			_ = writeQwen4Event(w, map[string]any{"error": map[string]string{"message": err.Error(), "type": "server_error"}})
			return
		}
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	slot.tokens.Add(int64(len(res.GeneratedTokens)))
	finish := openAIFinishReason(res.StopReason)
	response["usage"] = map[string]int{"prompt_tokens": len(input), "completion_tokens": len(res.GeneratedTokens),
		"total_tokens": len(input) + len(res.GeneratedTokens)}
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
		if richChat {
			response["choices"] = []any{map[string]any{"index": 0, "delta": map[string]any{}, "finish_reason": finish}}
		} else {
			response["choices"] = []any{qwen4CompletionChoice(chat, true, "", finish)}
		}
		if writeQwen4Event(w, response) == nil {
			_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
			_ = http.NewResponseController(w).Flush()
		}
		return
	}
	setLMResponseHeaders(w, model.ActiveBackend, time.Since(start), len(res.GeneratedTokens))
	if richChat {
		parsed := parseQwen4AssistantOutput(res.GeneratedText, prefilledThink, toolSchemas, id)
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
		response["choices"] = []any{qwen4CompletionChoice(chat, false, res.GeneratedText, finish)}
	}
	writeJSONResponse(w, http.StatusOK, response)
}

func qwen4CompletionChoice(chat, stream bool, content string, finish any) map[string]any {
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

func writeQwen4Event(w http.ResponseWriter, event any) error {
	data, err := json.Marshal(event)
	if err != nil {
		return err
	}
	if _, err := fmt.Fprintf(w, "data: %s\n\n", data); err != nil {
		return err
	}
	return http.NewResponseController(w).Flush()
}

func openQwen4LMSlots(models map[string]Qwen4ServerModel) (map[string]*qwen4LMSlot, error) {
	slots := make(map[string]*qwen4LMSlot, len(models))
	for alias, model := range models {
		if strings.TrimSpace(alias) == "" || model.Decoder == nil || model.Tokenizer == nil || model.ActiveBackend == "" || model.PromptCacheBytes < 0 {
			return nil, fmt.Errorf("invalid native Qwen4 LM configuration for %q", alias)
		}
		if model.MaxContext <= 0 {
			model.MaxContext = 4096
		}
		model.MaxContext = min(model.MaxContext, model.Decoder.cfg.MaxPositions)
		defaultProf, err := ParseQwen4DefaultTTC(model.DefaultTTC, model.AdaptiveEntropyThreshold)
		if err != nil {
			return nil, fmt.Errorf("invalid default TTC for %q: %w", alias, err)
		}
		slot := &qwen4LMSlot{model: model, defaultTTC: defaultProf, active: make(chan struct{}, 1), promptCache: qwen4PromptCache{limit: model.PromptCacheBytes}}
		if model.PromptCacheBytes == 0 && model.MaxBatch != 1 {
			if batchExec := model.Decoder.batchExecutor(); batchExec != nil {
				maxBatch := batchExec.MaxResidentBatch()
				if model.MaxBatch > 0 {
					maxBatch = min(maxBatch, model.MaxBatch)
				}
				if maxBatch > 1 {
					sched := newQwen4BatchScheduler(model.Decoder, batchExec, maxBatch)
					slot.batch = sched
					model.Decoder.batch = sched
				}
			}
		}
		slots[alias] = slot
	}
	return slots, nil
}
