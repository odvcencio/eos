package eosserve

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"sync/atomic"
	"time"
)

// NewHandler creates the unified OpenAI-compatible HTTP handler for any eosserve.Engine.
func NewHandler(eng Engine) http.Handler {
	if hp, ok := eng.(HTTPHandlerProvider); ok {
		return hp.HTTPHandler()
	}
	var reqCount atomic.Uint64
	var lastStats atomic.Pointer[GenerationStats]

	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		info := eng.Info()
		resp := map[string]any{
			"ok":             true,
			"status":         "ok",
			"model":          info.ModelID,
			"family":         info.Family,
			"backend":        info.Backend,
			"residency_mode": info.Residency,
			"max_ctx":        info.MaxCtx,
			"kv_bits":        info.KVBits,
			"memory_used_mib": info.MemoryUsedMiB,
		}
		if info.Quant != "" {
			resp["quant"] = info.Quant
		}
		if info.StateCodec != "" {
			resp["state_codec"] = info.StateCodec
		}
		if info.Plan != nil {
			resp["plan"] = info.Plan
		}
		for k, v := range info.Extra {
			resp[k] = v
		}
		if sp, ok := eng.(StatsProvider); ok {
			for k, v := range sp.Stats() {
				resp[k] = v
			}
		}
		writeJSON(w, http.StatusOK, resp)
	})

	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			writeError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		info := eng.Info()
		writeJSON(w, http.StatusOK, map[string]any{
			"object": "list",
			"data": []map[string]any{{
				"id":       info.ModelID,
				"object":   "model",
				"owned_by": "eos",
			}},
		})
	})

	mux.HandleFunc("/v1/stats", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			writeError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		info := eng.Info()
		out := map[string]any{
			"model":          info.ModelID,
			"family":         info.Family,
			"backend":        info.Backend,
			"residency_mode": info.Residency,
			"requests":       reqCount.Load(),
		}
		if sp, ok := eng.(StatsProvider); ok {
			for k, v := range sp.Stats() {
				out[k] = v
			}
		}
		if ls := lastStats.Load(); ls != nil {
			out["last_request"] = ls
		}
		writeJSON(w, http.StatusOK, out)
	})

	if dp, ok := eng.(DisaggPrefillHandler); ok {
		mux.HandleFunc("/v1/internal/prefill_kv", dp.HandlePrefillKV)
	}

	handleGen := func(w http.ResponseWriter, r *http.Request, isChat bool) {
		if r.Method != http.MethodPost {
			writeError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		var req struct {
			Model              string        `json:"model"`
			Prompt             any           `json:"prompt"`
			Messages           []ChatMessage `json:"messages"`
			MaxTokens          int           `json:"max_tokens"`
			Temperature        *float64      `json:"temperature"`
			Stream             bool          `json:"stream"`
			Stop               []string      `json:"stop"`
			EnableThinking     *bool         `json:"enable_thinking"`
			ReasoningEffort    string        `json:"reasoning_effort"`
			ChatTemplateKwargs struct {
				EnableThinking *bool `json:"enable_thinking"`
			} `json:"chat_template_kwargs"`
		}
		if err := json.NewDecoder(io.LimitReader(r.Body, 16<<20)).Decode(&req); err != nil {
			writeError(w, http.StatusBadRequest, fmt.Sprintf("invalid json: %v", err))
			return
		}
		greq := GenerateRequest{
			Messages: req.Messages,
			IsChat:   isChat,
			MaxTokens: req.MaxTokens,
			Stop:     req.Stop,
		}
		if !isChat {
			switch p := req.Prompt.(type) {
			case string:
				greq.Prompt = p
			case []any:
				var b strings.Builder
				for _, v := range p {
					if s, ok := v.(string); ok {
						b.WriteString(s)
					}
				}
				greq.Prompt = b.String()
			}
			if strings.TrimSpace(greq.Prompt) == "" {
				writeError(w, http.StatusBadRequest, "prompt must not be empty")
				return
			}
		} else if len(req.Messages) == 0 {
			writeError(w, http.StatusBadRequest, "messages must not be empty")
			return
		}
		if greq.MaxTokens <= 0 {
			greq.MaxTokens = 256
		}
		if req.Temperature != nil {
			greq.Temperature = *req.Temperature
		}
		if req.EnableThinking != nil {
			greq.EnableThinking = req.EnableThinking
		} else if req.ChatTemplateKwargs.EnableThinking != nil {
			greq.EnableThinking = req.ChatTemplateKwargs.EnableThinking
		} else if strings.EqualFold(req.ReasoningEffort, "none") || strings.EqualFold(req.ReasoningEffort, "off") {
			f := false
			greq.EnableThinking = &f
		} else if req.ReasoningEffort != "" {
			t := true
			greq.EnableThinking = &t
		}

		info := eng.Info()
		modelID := req.Model
		if modelID == "" {
			modelID = info.ModelID
		}
		reqCount.Add(1)
		created := time.Now().Unix()

		if req.Stream {
			w.Header().Set("Content-Type", "text/event-stream")
			w.Header().Set("Cache-Control", "no-cache")
			w.Header().Set("Connection", "keep-alive")
			w.WriteHeader(http.StatusOK)
			flusher, _ := w.(http.Flusher)

			emit := func(d StreamDelta) {
				if d.Reasoning == "" && d.Content == "" {
					return
				}
				var choice map[string]any
				if isChat {
					delta := map[string]string{}
					if d.Reasoning != "" {
						delta["reasoning_content"] = d.Reasoning
					}
					if d.Content != "" {
						delta["content"] = d.Content
					}
					choice = map[string]any{"index": 0, "delta": delta, "finish_reason": nil}
				} else {
					choice = map[string]any{"index": 0, "text": d.Content, "finish_reason": nil}
				}
				obj := "text_completion"
				id := "cmpl-eos"
				if isChat {
					obj = "chat.completion.chunk"
					id = "chatcmpl-eos"
				}
				b, _ := json.Marshal(map[string]any{
					"id":      id,
					"object":  obj,
					"created": created,
					"model":   modelID,
					"choices": []any{choice},
				})
				fmt.Fprintf(w, "data: %s\n\n", b)
				if flusher != nil {
					flusher.Flush()
				}
			}

			res, err := eng.Generate(r.Context(), greq, emit)
			if err == nil {
				st := res.Stats
				lastStats.Store(&st)
				reason := res.FinishReason
				if reason == "" {
					reason = "stop"
				}
				obj := "text_completion"
				id := "cmpl-eos"
				var choice map[string]any
				if isChat {
					obj = "chat.completion.chunk"
					id = "chatcmpl-eos"
					choice = map[string]any{"index": 0, "delta": map[string]string{}, "finish_reason": reason}
				} else {
					choice = map[string]any{"index": 0, "text": "", "finish_reason": reason}
				}
				b, _ := json.Marshal(map[string]any{
					"id":        id,
					"object":    obj,
					"created":   created,
					"model":     modelID,
					"choices":   []any{choice},
					"eos_stats": st,
				})
				fmt.Fprintf(w, "data: %s\n\n", b)
			}
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
			if flusher != nil {
				flusher.Flush()
			}
			return
		}

		res, err := eng.Generate(r.Context(), greq, nil)
		if err != nil {
			writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		st := res.Stats
		lastStats.Store(&st)
		reason := res.FinishReason
		if reason == "" {
			reason = "stop"
		}
		usage := map[string]int{
			"prompt_tokens":     st.PromptTokens,
			"completion_tokens": st.GeneratedTokens,
			"total_tokens":      st.PromptTokens + st.GeneratedTokens,
		}
		if isChat {
			msg := map[string]string{
				"role":    "assistant",
				"content": res.Content,
			}
			if res.Reasoning != "" {
				msg["reasoning_content"] = res.Reasoning
			}
			writeJSON(w, http.StatusOK, map[string]any{
				"id":        "chatcmpl-eos",
				"object":    "chat.completion",
				"created":   created,
				"model":     modelID,
				"choices":   []any{map[string]any{"index": 0, "message": msg, "finish_reason": reason}},
				"usage":     usage,
				"eos_stats": st,
			})
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"id":        "cmpl-eos",
			"object":    "text_completion",
			"created":   created,
			"model":     modelID,
			"choices":   []any{map[string]any{"index": 0, "text": res.Content, "finish_reason": reason}},
			"usage":     usage,
			"eos_stats": st,
		})
	}

	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		handleGen(w, r, true)
	})
	mux.HandleFunc("/v1/completions", func(w http.ResponseWriter, r *http.Request) {
		handleGen(w, r, false)
	})
	return mux
}

// Serve runs the unified HTTP server until ctx is cancelled.
func Serve(ctx context.Context, addr string, eng Engine, stderr io.Writer) error {
	if addr == "" {
		addr = "127.0.0.1:8080"
	}
	if stderr == nil {
		stderr = os.Stderr
	}
	info := eng.Info()
	fmt.Fprintf(stderr, "eos serve: %s (%s) on http://%s [backend=%s residency=%s quant=%s kv=Q%d ctx=%d mem=%.1fMiB]\n",
		info.ModelID, info.Family, addr, info.Backend, info.Residency, info.Quant, info.KVBits, info.MaxCtx, info.MemoryUsedMiB)

	srv := &http.Server{
		Addr:              addr,
		Handler:           NewHandler(eng),
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       120 * time.Second,
	}
	errCh := make(chan error, 1)
	go func() {
		if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			errCh <- err
		}
		close(errCh)
	}()
	select {
	case <-ctx.Done():
		shutCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		return srv.Shutdown(shutCtx)
	case err := <-errCh:
		return err
	}
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]any{
		"error": map[string]string{
			"message": msg,
			"type":    "invalid_request_error",
		},
	})
}
