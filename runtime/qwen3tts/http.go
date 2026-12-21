package qwen3tts

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"strconv"
	"strings"
)

// SpeechHTTPRequest is the JSON request body for POST /v1/audio/speech.
type SpeechHTTPRequest struct {
	Input                string   `json:"input"`
	Voice                string   `json:"voice,omitempty"`
	Speaker              string   `json:"speaker,omitempty"`
	Language             string   `json:"language,omitempty"`
	Instruct             string   `json:"instruct,omitempty"`
	NegInstruct          string   `json:"neg_instruct,omitempty"`
	RefText              string   `json:"ref_text,omitempty"`
	XVectorOnly          bool     `json:"x_vector_only,omitempty"`
	ResponseFormat       string   `json:"response_format,omitempty"`
	Seed                 uint64   `json:"seed,omitempty"`
	Temperature          *float64 `json:"temperature,omitempty"`
	TopK                 *int     `json:"top_k,omitempty"`
	TopP                 *float64 `json:"top_p,omitempty"`
	MinP                 *float64 `json:"min_p,omitempty"`
	CFGScale             *float64 `json:"cfg_scale,omitempty"`
	SubtalkerTemperature *float64 `json:"subtalker_temperature,omitempty"`
	SubtalkerMinP        *float64 `json:"subtalker_min_p,omitempty"`
	RepetitionPenalty    *float64 `json:"repetition_penalty,omitempty"`
	MaxTokens            int      `json:"max_tokens,omitempty"`
	NonStreamingMode     *bool    `json:"non_streaming_mode,omitempty"`
	FirstChunkFrames     int      `json:"first_chunk_frames,omitempty"`
	ChunkFrames          int      `json:"chunk_frames,omitempty"`
	Master               bool     `json:"master,omitempty"`
	TargetLUFS           *float64 `json:"target_lufs,omitempty"`
}

// HTTPHandler serves GET /healthz and POST /v1/audio/speech for Qwen3-TTS 12Hz.
// Supports streaming pcm_s16le (default) and buffered wav responses with
// X-Eos-TTFA-Ms, X-Eos-RTF, X-Eos-Backend, and X-Eos-Cached-Prefix-Tokens headers.
func HTTPHandler(engine *Engine) http.Handler {
	mux := http.NewServeMux()

	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) {
		backend := engine.BackendName()
		cached := engine.CachedPrefixEntries()
		cfg := engine.Config()
		sr := cfg.SpeechTok.OutputSampleRate
		if sr <= 0 {
			sr = DefaultSampleRate
		}
		h := w.Header()
		h.Set("Content-Type", "application/json")
		h.Set("X-Eos-Backend", backend)
		h.Set("X-Eos-Cached-Prefix-Entries", strconv.Itoa(cached))
		_ = json.NewEncoder(w).Encode(map[string]any{
			"status":               "ok",
			"backend":              backend,
			"sample_rate":          sr,
			"model_type":           cfg.TTSModelType,
			"model_size":           cfg.TTSModelSize,
			"cached_prefix_tokens": cached,
		})
	})

	mux.HandleFunc("POST /v1/audio/speech", func(w http.ResponseWriter, r *http.Request) {
		var body SpeechHTTPRequest
		dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20))
		dec.DisallowUnknownFields()
		if err := dec.Decode(&body); err != nil || dec.Decode(new(any)) != io.EOF {
			http.Error(w, "invalid speech request JSON", http.StatusBadRequest)
			return
		}
		if strings.TrimSpace(body.Input) == "" {
			http.Error(w, "input text is required", http.StatusBadRequest)
			return
		}
		format := strings.ToLower(strings.TrimSpace(body.ResponseFormat))
		if format == "" {
			format = "pcm_s16le"
		}
		if format != "pcm" && format != "pcm_s16le" && format != "wav" {
			http.Error(w, "response_format must be pcm, pcm_s16le, or wav", http.StatusBadRequest)
			return
		}

		speaker := firstNonEmpty(body.Speaker, body.Voice)
		req := SynthesisRequest{
			Text:                 body.Input,
			Language:             body.Language,
			Speaker:              speaker,
			Instruct:             body.Instruct,
			NegInstruct:          body.NegInstruct,
			RefText:              body.RefText,
			XVectorOnly:          body.XVectorOnly,
			NonStreamingMode:     body.NonStreamingMode,
			Seed:                 body.Seed,
			Temperature:          body.Temperature,
			TopK:                 body.TopK,
			TopP:                 body.TopP,
			MinP:                 body.MinP,
			CFGScale:             body.CFGScale,
			SubtalkerTemperature: body.SubtalkerTemperature,
			SubtalkerMinP:        body.SubtalkerMinP,
			RepetitionPenalty:    body.RepetitionPenalty,
			MaxNewTokens:         body.MaxTokens,
			FirstChunkFrames:     body.FirstChunkFrames,
			ChunkFrames:          body.ChunkFrames,
		}

		if format == "wav" {
			pcm, _, stats, err := engine.Synthesize(r.Context(), req)
			if err != nil {
				if !errors.Is(err, context.Canceled) {
					log.Printf("qwen3tts synthesis failed: %v", err)
				}
				http.Error(w, fmt.Sprintf("speech synthesis failed: %v", err), http.StatusInternalServerError)
				return
			}
			if body.Master {
				mo := DefaultMasterOptions()
				if body.TargetLUFS != nil {
					mo.TargetLUFS = *body.TargetLUFS
				}
				pcm, _ = MasterPCM16(pcm, stats.SampleRate, mo)
			}
			wav := EncodeWAVPCM16(pcm, stats.SampleRate)
			h := w.Header()
			h.Set("Content-Type", "audio/wav")
			h.Set("Content-Length", strconv.Itoa(len(wav)))
			h.Set("X-Audio-Sample-Rate", strconv.Itoa(stats.SampleRate))
			h.Set("X-Audio-Channels", "1")
			h.Set("X-Eos-Backend", stats.Backend)
			h.Set("X-Eos-TTFA-Ms", fmt.Sprintf("%.3f", stats.TTFAMs))
			h.Set("X-Eos-RTF", fmt.Sprintf("%.4f", stats.RTF))
			h.Set("X-Eos-Cached-Prefix-Tokens", strconv.Itoa(stats.CachedPrefixTokens))
			_, _ = w.Write(wav)
			return
		}

		// Streaming raw pcm_s16le with HTTP trailers for completion metrics.
		const (
			hdrStatus = "X-Eos-Speech-Status"
			hdrTTFA   = "X-Eos-TTFA-Ms"
			hdrRTF    = "X-Eos-RTF"
			hdrCached = "X-Eos-Cached-Prefix-Tokens"
		)
		wrote := false
		backendName := engine.BackendName()
		sampleRate := engine.Config().SpeechTok.OutputSampleRate
		if sampleRate <= 0 {
			sampleRate = DefaultSampleRate
		}
		rc := http.NewResponseController(w)
		stats, err := engine.SynthesizeStream(r.Context(), req, func(chunk []int16) error {
			if !wrote {
				h := w.Header()
				h.Set("Content-Type", "application/octet-stream")
				h.Set("X-Audio-Format", "pcm_s16le")
				h.Set("X-Audio-Sample-Rate", strconv.Itoa(sampleRate))
				h.Set("X-Audio-Channels", "1")
				h.Set("X-Eos-Backend", backendName)
				h.Add("Trailer", hdrStatus)
				h.Add("Trailer", hdrTTFA)
				h.Add("Trailer", hdrRTF)
				h.Add("Trailer", hdrCached)
				wrote = true
			}
			if _, err := w.Write(PCM16ToLEBytes(chunk)); err != nil {
				return err
			}
			return rc.Flush()
		})
		if err != nil {
			if !errors.Is(err, context.Canceled) {
				log.Printf("qwen3tts stream synthesis failed: %v", err)
			}
			if wrote {
				w.Header().Set(hdrStatus, "failed")
			} else {
				http.Error(w, fmt.Sprintf("speech synthesis failed: %v", err), http.StatusInternalServerError)
			}
			return
		}
		if !wrote {
			h := w.Header()
			h.Set("Content-Type", "application/octet-stream")
			h.Set("X-Audio-Format", "pcm_s16le")
			h.Set("X-Audio-Sample-Rate", strconv.Itoa(stats.SampleRate))
			h.Set("X-Audio-Channels", "1")
			h.Set("X-Eos-Backend", stats.Backend)
			h.Set(hdrTTFA, fmt.Sprintf("%.3f", stats.TTFAMs))
			h.Set(hdrRTF, fmt.Sprintf("%.4f", stats.RTF))
			h.Set(hdrCached, strconv.Itoa(stats.CachedPrefixTokens))
			h.Set(hdrStatus, speechStatus(stats.ReachedEOS))
			w.WriteHeader(http.StatusOK)
			return
		}
		w.Header().Set(hdrStatus, speechStatus(stats.ReachedEOS))
		w.Header().Set(hdrTTFA, fmt.Sprintf("%.3f", stats.TTFAMs))
		w.Header().Set(hdrRTF, fmt.Sprintf("%.4f", stats.RTF))
		w.Header().Set(hdrCached, strconv.Itoa(stats.CachedPrefixTokens))
	})

	return mux
}

func speechStatus(reachedEOS bool) string {
	if reachedEOS {
		return "end"
	}
	return "limit"
}
