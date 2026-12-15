package eosruntime

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"slices"
	"strings"
	"time"
)

// A request with continuations scores next-token alternatives after one
// prefill. Without continuations, it scores every input token after the first.
type recurrentMoEScoreRequest struct {
	Model         string   `json:"model"`
	Input         string   `json:"input"`
	ScoreMode     string   `json:"score_mode,omitempty"`
	Continuations []string `json:"continuations,omitempty"`
}

func (s *EmbedServer) handleRecurrentMoEScore(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	body := http.MaxBytesReader(w, r.Body, defaultEmbedServerMaxBodyBytes)
	defer body.Close()
	var req recurrentMoEScoreRequest
	if err := json.NewDecoder(body).Decode(&req); err != nil {
		var tooLarge *http.MaxBytesError
		if errors.As(err, &tooLarge) {
			writeJSONError(w, http.StatusRequestEntityTooLarge, "score request is too large")
			return
		}
		writeJSONError(w, http.StatusBadRequest, "invalid score request")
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
	if slot == nil {
		writeJSONError(w, http.StatusNotFound, "RecurrentMoE model not found")
		return
	}
	model := slot.model
	score := model.Decoder.score
	switch req.ScoreMode {
	case "", "reference":
	case "resident":
		if len(req.Continuations) == 0 {
			writeJSONError(w, http.StatusBadRequest, "score_mode \"resident\" requires continuations")
			return
		}
		if !model.Decoder.residentPrefill || model.Decoder.prefillBlockSize <= 0 {
			writeJSONError(w, http.StatusBadRequest, "score_mode \"resident\" is not available for this model: resident prefill is not configured")
			return
		}
		score = model.Decoder.scoreResident
	default:
		writeJSONError(w, http.StatusBadRequest, "score_mode must be reference or resident")
		return
	}
	input := model.Tokenizer.Encode(req.Input)
	if len(input) == 0 || len(input) > model.MaxContext || (len(req.Continuations) == 0 && len(input) < 2) || len(req.Continuations) > 32 {
		writeJSONError(w, http.StatusBadRequest, "score request has invalid input length or continuation count")
		return
	}
	var targets []int32
	for _, choice := range req.Continuations {
		tokens := model.Tokenizer.Encode(req.Input + choice)
		if len(tokens) != len(input)+1 || !slices.Equal(tokens[:len(input)], input) || slices.Contains(targets, tokens[len(input)]) {
			writeJSONError(w, http.StatusBadRequest, "continuations must each append a distinct single token")
			return
		}
		targets = append(targets, tokens[len(input)])
	}
	if err := slot.acquire(r.Context()); err != nil {
		writeJSONError(w, http.StatusServiceUnavailable, err.Error())
		return
	}
	defer func() { <-slot.active }()
	if s.closed.Load() {
		writeJSONError(w, http.StatusServiceUnavailable, "server is shutting down")
		return
	}
	start := time.Now()
	slot.requests.Add(1)
	defer func() { slot.totalNanos.Add(time.Since(start).Nanoseconds()) }()
	var values []float64
	var err error
	if slot.batch != nil {
		err = slot.batch.runExclusive(r.Context(), func() error {
			var scoreErr error
			values, scoreErr = score(r.Context(), input, targets)
			return scoreErr
		})
	} else {
		values, err = score(r.Context(), input, targets)
	}
	if err != nil {
		slot.errors.Add(1)
		if r.Context().Err() == nil {
			writeJSONError(w, http.StatusInternalServerError, err.Error())
		}
		return
	}
	w.Header().Set("X-Eos-Backend", model.ActiveBackend)
	writeJSONResponse(w, http.StatusOK, map[string]any{
		"model": alias, "input_tokens": len(input), "logprobs": values,
	})
}

func (m *RecurrentMoETextModel) score(ctx context.Context, input, targets []int32) ([]float64, error) {
	state := m.NewState()
	logits := make([]float32, m.cfg.VocabSize)
	if len(targets) > 0 {
		for i, token := range input {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			var out []float32
			if i == len(input)-1 {
				out = logits
			}
			if err := m.ForwardToken(int(token), state, out); err != nil {
				return nil, err
			}
		}
		values := make([]float64, len(targets))
		return values, recurrentMoELogProbs(values, logits, targets)
	}
	values := make([]float64, len(input)-1)
	for i := range values {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if err := m.ForwardToken(int(input[i]), state, logits); err != nil {
			return nil, err
		}
		if err := recurrentMoELogProbs(values[i:i+1], logits, input[i+1:i+2]); err != nil {
			return nil, err
		}
	}
	return values, nil
}

// scoreResident is opt-in because quantized prefill can change the ranking
// of close alternatives. Keep the scalar path for reference evaluations.
func (m *RecurrentMoETextModel) scoreResident(ctx context.Context, input, targets []int32) ([]float64, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	_, logits, device, err := m.prepareResidentPrompt(ctx, input, len(input), false)
	var closeErr error
	if device != nil && device.delta != nil {
		closeErr = device.delta.Close()
	}
	if err := errors.Join(ctx.Err(), err, closeErr); err != nil {
		return nil, err
	}
	if logits == nil {
		return nil, fmt.Errorf("RecurrentMoE resident prefill did not produce logits")
	}
	values := make([]float64, len(targets))
	return values, recurrentMoELogProbs(values, logits, targets)
}

func recurrentMoELogProbs(values []float64, logits []float32, targets []int32) error {
	maxLogit := math.Inf(-1)
	for _, logit := range logits {
		value := float64(logit)
		if math.IsNaN(value) || math.IsInf(value, 0) {
			return fmt.Errorf("RecurrentMoE score requires finite vocabulary logits")
		}
		maxLogit = max(maxLogit, value)
	}
	var sum float64
	for _, logit := range logits {
		sum += math.Exp(float64(logit) - maxLogit)
	}
	logSum := math.Log(sum)
	for i, target := range targets {
		if target < 0 || int(target) >= len(logits) {
			return fmt.Errorf("RecurrentMoE scoring token %d is outside the vocabulary", target)
		}
		values[i] = float64(logits[target]) - maxLogit - logSum
	}
	return nil
}
