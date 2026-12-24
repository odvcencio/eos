package eosserve

import (
	"context"
	"net/http"
)

// EngineInfo describes a loaded model serving backend for /healthz, /v1/models, and /v1/stats.
type EngineInfo struct {
	ModelID      string            `json:"model"`
	Family       string            `json:"family"`
	Backend      string            `json:"backend"`
	Residency    string            `json:"residency_mode"`
	Quant        string            `json:"quant,omitempty"`
	MaxCtx       int               `json:"max_ctx"`
	KVBits       int               `json:"kv_bits"`
	MemoryUsedMiB float64          `json:"memory_used_mib,omitempty"`
	StateCodec   string            `json:"state_codec,omitempty"`
	Plan         *ServingPlan      `json:"plan,omitempty"`
	Extra        map[string]any    `json:"extra,omitempty"`
}

// GenerateRequest is a normalized generation request from OpenAI HTTP endpoints.
type GenerateRequest struct {
	Prompt         string
	Messages       []ChatMessage
	IsChat         bool
	MaxTokens      int
	Temperature    float64
	EnableThinking *bool
	Stop           []string
}

// StreamDelta emits incremental text chunks during streaming generation.
type StreamDelta struct {
	Reasoning string
	Content   string
}

// GenerationStats captures exact timing, prefix-reuse, and speculative metrics.
type GenerationStats struct {
	PrefillMS           float64 `json:"prefill_ms"`
	PrefillTPS          float64 `json:"prefill_tok_per_sec"`
	DecodeMS            float64 `json:"decode_ms"`
	DecodeTPS           float64 `json:"decode_tok_per_sec"`
	PromptTokens        int     `json:"prompt_tokens"`
	PrefixCachedTokens  int     `json:"prefix_cached_tokens,omitempty"`
	GeneratedTokens     int     `json:"generated_tokens"`
	SpecRounds          int     `json:"spec_rounds,omitempty"`
	SpecProposed        int     `json:"spec_proposed,omitempty"`
	SpecAccepted        int     `json:"spec_accepted,omitempty"`
	MeanCommitsPerRound float64 `json:"mean_commits_per_round,omitempty"`
	Backend             string  `json:"backend,omitempty"`
	Quant               string  `json:"quant,omitempty"`
	Residency           string  `json:"residency_mode,omitempty"`
	MemoryUsedMiB       float64 `json:"memory_used_mib,omitempty"`
}

// GenerateResult returns the completed output text and telemetry.
type GenerateResult struct {
	Reasoning    string
	Content      string
	FinishReason string
	Stats        GenerationStats
}

// Engine is the unified serving interface implemented by all Eos model family adapters.
type Engine interface {
	Info() EngineInfo
	Generate(ctx context.Context, req GenerateRequest, onDelta func(StreamDelta)) (GenerateResult, error)
	Close() error
}

// DisaggPrefillHandler is optionally implemented by engines supporting remote prefill KV export.
type DisaggPrefillHandler interface {
	HandlePrefillKV(w http.ResponseWriter, r *http.Request)
}

// StatsProvider is optionally implemented by engines with live cache/runtime counters.
type StatsProvider interface {
	Stats() map[string]any
}

// HTTPHandlerProvider allows an adapter (like Glimmer's multi-slot batcher) to provide
// its specialized OpenAI-compatible mux directly.
type HTTPHandlerProvider interface {
	HTTPHandler() http.Handler
}
