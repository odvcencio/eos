package eosruntime

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestRecurrentMoEScoreResidentPrefillMultiBlock(t *testing.T) {
	fb := &fakeRecurrentMoEBatchBackend{maxBatch: 2, vocabSize: 6, eosToken: 5}
	model, _ := newFakeRecurrentMoEBatchTestModel(t, fb)
	if !model.residentPrefill || model.prefillBlockSize <= 0 {
		t.Fatalf("resident prefill = %v, block size = %d", model.residentPrefill, model.prefillBlockSize)
	}
	input := make([]int32, 40)
	for i := range input {
		input[i] = int32(i % 5)
	}
	targets := []int32{0, 2, 4}
	values, err := model.scoreResident(context.Background(), input, targets)
	if err != nil {
		t.Fatal(err)
	}
	if len(values) != len(targets) {
		t.Fatalf("values = %v, want %d values", values, len(targets))
	}
	fb.mu.Lock()
	pos := fb.lastPos
	fb.mu.Unlock()
	if pos != len(input) {
		t.Fatalf("fake prefill pos = %d, want %d", pos, len(input))
	}
	acc := 0
	for _, token := range input {
		acc = (acc*7 + int(token) + 1) % 97
	}
	_, src := fb.nextLogits(acc, len(input))
	maxLogit := math.Inf(-1)
	for _, logit := range src {
		maxLogit = max(maxLogit, float64(logit))
	}
	var sum float64
	for _, logit := range src {
		sum += math.Exp(float64(logit) - maxLogit)
	}
	logSum := math.Log(sum)
	for i, target := range targets {
		want := float64(src[target]) - maxLogit - logSum
		if math.Abs(values[i]-want) > 1e-12 {
			t.Errorf("target %d: got %v, want %v", target, values[i], want)
		}
	}
	if open := fakeRecurrentMoEBatchOpenSessions(fb); open != 0 {
		t.Fatalf("open sessions after score = %d, want 0", open)
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := model.scoreResident(ctx, input, targets); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled score err = %v, want context.Canceled", err)
	}
	if open := fakeRecurrentMoEBatchOpenSessions(fb); open != 0 {
		t.Fatalf("open sessions after cancelled score = %d, want 0", open)
	}

	if _, err := model.scoreResident(context.Background(), input, []int32{99}); err == nil {
		t.Fatal("out-of-vocabulary target score err = nil, want error")
	}
	if open := fakeRecurrentMoEBatchOpenSessions(fb); open != 0 {
		t.Fatalf("open sessions after error score = %d, want 0", open)
	}

}

func fakeRecurrentMoEBatchOpenSessions(fb *fakeRecurrentMoEBatchBackend) int {
	fb.mu.Lock()
	defer fb.mu.Unlock()
	return fb.openSessions
}

func TestRecurrentMoEScoreResidentOptIn(t *testing.T) {
	fb := &fakeRecurrentMoEBatchBackend{maxBatch: 4}
	dec, tok := newFakeRecurrentMoEBatchTestModel(t, fb)
	srv, err := NewEmbedServer(context.Background(), EmbedServerConfig{RecurrentMoELMs: map[string]RecurrentMoEServerModel{
		"recurrentMoE": {Decoder: dec, Tokenizer: tok, ActiveBackend: "test_cuda_resident", MaxBatch: 4},
	}})
	if err != nil {
		t.Fatal(err)
	}
	defer srv.Close()
	handler := srv.Handler()

	type scoreResponse struct {
		Logprobs []float64 `json:"logprobs"`
	}

	tests := []struct {
		name        string
		body        string
		wantStatus  int
		wantLastPos int

		wantLogprobs int
	}{
		{
			name:        "omitted mode uses reference",
			body:        `{"model":"recurrentMoE","input":"ab","continuations":["c","d"]}`,
			wantStatus:  http.StatusOK,
			wantLastPos: 0,

			wantLogprobs: 2,
		},
		{
			name:        "reference mode",
			body:        `{"model":"recurrentMoE","input":"ab","continuations":["c","d"],"score_mode":"reference"}`,
			wantStatus:  http.StatusOK,
			wantLastPos: 0,

			wantLogprobs: 2,
		},
		{
			name:        "resident mode",
			body:        `{"model":"recurrentMoE","input":"ab","continuations":["c","d"],"score_mode":"resident"}`,
			wantStatus:  http.StatusOK,
			wantLastPos: 2,

			wantLogprobs: 2,
		},
		{
			name:       "invalid mode",
			body:       `{"model":"recurrentMoE","input":"ab","continuations":["c","d"],"score_mode":"bogus"}`,
			wantStatus: http.StatusBadRequest,
		},
		{
			name:       "resident without continuations",
			body:       `{"model":"recurrentMoE","input":"ab","score_mode":"resident"}`,
			wantStatus: http.StatusBadRequest,
		},
		{
			name:       "duplicate choice",
			body:       `{"model":"recurrentMoE","input":"ab","continuations":["c","c"],"score_mode":"resident"}`,
			wantStatus: http.StatusBadRequest,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			fb.mu.Lock()
			fb.lastPos = 0
			fb.mu.Unlock()

			req := httptest.NewRequest(http.MethodPost, "/v1/score", strings.NewReader(tt.body))
			rec := httptest.NewRecorder()
			handler.ServeHTTP(rec, req)

			if rec.Code != tt.wantStatus {
				t.Fatalf("status = %d, want %d; body=%s", rec.Code, tt.wantStatus, rec.Body.String())
			}

			if tt.wantStatus == http.StatusOK {
				var resp scoreResponse
				if err := json.NewDecoder(rec.Body).Decode(&resp); err != nil {
					t.Fatalf("decode response: %v", err)
				}
				if len(resp.Logprobs) != tt.wantLogprobs {
					t.Fatalf("logprobs count = %d, want %d; logprobs=%v", len(resp.Logprobs), tt.wantLogprobs, resp.Logprobs)
				}
				for i, lp := range resp.Logprobs {
					if math.IsNaN(lp) || math.IsInf(lp, 0) {
						t.Fatalf("logprobs[%d] = %v, want finite", i, lp)
					}
				}
			}

			fb.mu.Lock()
			gotPos := fb.lastPos
			fb.mu.Unlock()
			if gotPos != tt.wantLastPos {
				t.Fatalf("lastPos = %d, want %d", gotPos, tt.wantLastPos)
			}

			if got := fakeRecurrentMoEBatchOpenSessions(fb); got != 0 {
				t.Fatalf("open sessions = %d, want 0 (leak)", got)
			}
		})
	}
}
