package neutts

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"log"
	"net/http"
	"strconv"
)

type speechSource interface {
	Voice() string
	HasLine(string) bool
	Stream(context.Context, string, func([]float32) error) (Synthesis, error)
}

// HTTPHandler streams raw signed 16-bit little-endian PCM for pilot lines.
func HTTPHandler(air speechSource) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) {
		if reporter, ok := air.(interface{ PrefillCacheStats() PrefillCacheStats }); ok {
			stats := reporter.PrefillCacheStats()
			w.Header().Set("X-Eos-Prefill-Entries", strconv.Itoa(stats.Entries))
			w.Header().Set("X-Eos-Prefill-Bytes", strconv.FormatInt(stats.Bytes, 10))
			w.Header().Set("X-Eos-Prefill-Source", stats.Source)
		}
		if reporter, ok := air.(interface{ OpenTextEnabled() bool }); ok && reporter.OpenTextEnabled() {
			w.Header().Set("X-Eos-Open-Text", "1")
		}
		w.WriteHeader(http.StatusNoContent)
	})
	mux.HandleFunc("POST /v1/audio/speech", func(w http.ResponseWriter, r *http.Request) {
		var query struct {
			Input          string `json:"input"`
			Voice          string `json:"voice"`
			ResponseFormat string `json:"response_format"`
		}
		dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, 4096))
		dec.DisallowUnknownFields()
		if err := dec.Decode(&query); err != nil || dec.Decode(new(any)) != io.EOF {
			http.Error(w, "invalid speech request", http.StatusBadRequest)
			return
		}
		if query.Voice != "" && query.Voice != air.Voice() {
			http.Error(w, "unknown speech voice", http.StatusBadRequest)
			return
		}
		if query.ResponseFormat != "" && query.ResponseFormat != "pcm" {
			http.Error(w, "response_format must be pcm", http.StatusBadRequest)
			return
		}
		if !air.HasLine(query.Input) {
			http.Error(w, ErrUnknownLine.Error(), http.StatusBadRequest)
			return
		}
		wrote := false
		stream := http.NewResponseController(w)
		const statusHeader = "X-Eos-Speech-Status"
		const cacheHeader = "X-Eos-Cached-Prompt-Tokens"
		stats, err := air.Stream(r.Context(), query.Input, func(samples []float32) error {
			if !wrote {
				h := w.Header()
				h.Set("Content-Type", "application/octet-stream")
				h.Set("X-Audio-Format", "pcm_s16le")
				h.Set("X-Audio-Sample-Rate", strconv.Itoa(SampleRate))
				h.Set("X-Audio-Channels", "1")
				h.Add("Trailer", statusHeader)
				h.Add("Trailer", cacheHeader)
				wrote = true
			}
			payload := PCM16LE(samples)
			if _, err := w.Write(payload); err != nil {
				return err
			}
			return stream.Flush()
		})
		if err != nil {
			if !errors.Is(err, context.Canceled) {
				log.Printf("NeuTTS Air synthesis failed: %v", err)
			}
			if wrote {
				w.Header().Set(statusHeader, "failed")
			} else {
				http.Error(w, "speech synthesis failed", http.StatusInternalServerError)
			}
			return
		}
		status := "end"
		if !stats.ReachedEnd {
			status = "limit"
		}
		w.Header().Set(statusHeader, status)
		w.Header().Set(cacheHeader, strconv.Itoa(stats.CachedPromptTokens))
	})
	return mux
}
