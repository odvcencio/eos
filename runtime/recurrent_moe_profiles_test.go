package eosruntime

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
)

func TestParseRecurrentMoEDefaultTTC(t *testing.T) {
	if p, err := ParseRecurrentMoEDefaultTTC("", 0); err != nil || p != nil {
		t.Fatalf("empty spec = %+v, err=%v", p, err)
	}
	if p, err := ParseRecurrentMoEDefaultTTC("off", 0); err != nil || p != nil {
		t.Fatalf("off spec = %+v, err=%v", p, err)
	}
	p, err := ParseRecurrentMoEDefaultTTC("auto", 0.95)
	if err != nil || p == nil || p.Mode != RecurrentMoETTCAdaptive || p.AdaptiveEntropyThreshold != 0.95 {
		t.Fatalf("auto spec = %+v, err=%v", p, err)
	}
	p, err = ParseRecurrentMoEDefaultTTC("think", 0)
	if err != nil || p == nil || p.Mode != RecurrentMoETTCBestOfN || p.Samples != 4 {
		t.Fatalf("think spec = %+v, err=%v", p, err)
	}
	p, err = ParseRecurrentMoEDefaultTTC("max", 0)
	if err != nil || p == nil || p.Mode != RecurrentMoETTCTreeSearch || p.Samples != 8 || p.Survivors != 4 {
		t.Fatalf("max spec = %+v, err=%v", p, err)
	}
	p, err = ParseRecurrentMoEDefaultTTC("best_of_n:6:majority", 0)
	if err != nil || p == nil || p.Mode != RecurrentMoETTCBestOfN || p.Samples != 6 || p.Verifier != RecurrentMoETTCVerifyMajority {
		t.Fatalf("best_of_n spec = %+v, err=%v", p, err)
	}
	p, err = ParseRecurrentMoEDefaultTTC("adaptive:5:1.35", 0)
	if err != nil || p == nil || p.Mode != RecurrentMoETTCAdaptive || p.Samples != 5 || p.AdaptiveEntropyThreshold != 1.35 {
		t.Fatalf("adaptive spec = %+v, err=%v", p, err)
	}
	if _, err := ParseRecurrentMoEDefaultTTC("bogus:4", 0); err == nil {
		t.Fatalf("expected error for bogus mode")
	}
}

func TestRecurrentMoETTCAdaptiveFastPathAndMidStreamEscalation(t *testing.T) {
	t.Run("low_entropy_stays_B1_zero_clones", func(t *testing.T) {
		fb := &fakeTTCBatchBackend{maxBatch: 8, spikeAtPos: 100}
		model, tok := newFakeTTCTestModel(t, fb)
		res, err := model.GenerateTTC(context.Background(), []int32{0, 1}, RecurrentMoETTCOptions{
			Mode:                     RecurrentMoETTCAdaptive,
			Verifier:                 RecurrentMoETTCVerifyMajoritySelf,
			Samples:                  4,
			MaxNewTokens:             6,
			AdaptiveEntropyThreshold: 1.0,
			IncludeGreedyAnchor:      true,
			Tokenizer:                tok,
		})
		if err != nil {
			t.Fatalf("GenerateTTC adaptive low-entropy: %v", err)
		}
		if res.Stats.AdaptiveEscalated {
			t.Fatalf("expected zero escalation on low-entropy prompt, got stats=%+v", res.Stats)
		}
		if res.Stats.D2DClones != 0 || fb.cloneCalls != 0 {
			t.Fatalf("expected 0 D2D clones on fast path, got stats=%d backend=%d", res.Stats.D2DClones, fb.cloneCalls)
		}
		if res.Stats.Samples != 1 || fb.maxObservedBatch != 1 {
			t.Fatalf("expected B=1 execution on fast path, got samples=%d maxBatch=%d", res.Stats.Samples, fb.maxObservedBatch)
		}
		if len(res.Winner.Tokens) != 6 {
			t.Fatalf("expected 6 generated tokens, got %d", len(res.Winner.Tokens))
		}
		if fb.openSessions != 0 {
			t.Fatalf("leaked sessions: %d", fb.openSessions)
		}
	})

	t.Run("midstream_entropy_spike_clones_live_state", func(t *testing.T) {
		// Prompt has len=2 (pos becomes 2 after prefill).
		// Tokens at pos 2, 3, 4 are low-entropy (B=1); pos 5 spikes -> escalates at step 3!
		fb := &fakeTTCBatchBackend{maxBatch: 8, spikeAtPos: 5}
		model, tok := newFakeTTCTestModel(t, fb)
		res, err := model.GenerateTTC(context.Background(), []int32{0, 1}, RecurrentMoETTCOptions{
			Mode:                     RecurrentMoETTCAdaptive,
			Verifier:                 RecurrentMoETTCVerifyMajoritySelf,
			Samples:                  4,
			MaxNewTokens:             10,
			AdaptiveEntropyThreshold: 0.8,
			IncludeGreedyAnchor:      true,
			Tokenizer:                tok,
			VerifyPrompt:             "?",
		})
		if err != nil {
			t.Fatalf("GenerateTTC adaptive spike: %v", err)
		}
		if !res.Stats.AdaptiveEscalated {
			t.Fatalf("expected mid-stream escalation, got stats=%+v", res.Stats)
		}
		if res.Stats.AdaptiveTriggerStep <= 0 {
			t.Fatalf("expected mid-stream trigger step > 0, got %d", res.Stats.AdaptiveTriggerStep)
		}
		if res.Stats.D2DClones != 3 || fb.cloneCalls != 3 {
			t.Fatalf("expected 3 D2D clones at mid-stream fork, got stats=%d backend=%d", res.Stats.D2DClones, fb.cloneCalls)
		}
		if res.Stats.Samples != 4 || len(res.Candidates) != 4 {
			t.Fatalf("expected 4 candidates after escalation, got samples=%d len=%d", res.Stats.Samples, len(res.Candidates))
		}
		// Every sibling must share the exact pre-escalation prefix tokens!
		prefixLen := res.Stats.AdaptiveTriggerStep
		refPrefix := res.Candidates[0].Tokens[:prefixLen]
		for i, c := range res.Candidates {
			if len(c.Tokens) != 10 {
				t.Fatalf("candidate %d len=%d, want 10", i, len(c.Tokens))
			}
			if !slices.Equal(c.Tokens[:prefixLen], refPrefix) {
				t.Fatalf("candidate %d prefix %v != shared prefix %v", i, c.Tokens[:prefixLen], refPrefix)
			}
		}
		if fb.prefillCalls != 1 {
			t.Fatalf("expected exactly 1 prompt prefill (zero re-prefill), got %d", fb.prefillCalls)
		}
		if fb.openSessions != 0 {
			t.Fatalf("leaked sessions: %d", fb.openSessions)
		}
	})
}

func TestRecurrentMoEVirtualModelProfilesAndSSEStreaming(t *testing.T) {
	fb := &fakeTTCBatchBackend{maxBatch: 8, spikeAtPos: 4}
	model, tok := newFakeTTCTestModel(t, fb)

	srv, err := NewEmbedServer(context.Background(), EmbedServerConfig{
		RecurrentMoELMs: map[string]RecurrentMoEServerModel{
			"recurrentMoE": {
				Decoder:                  model,
				Tokenizer:                tok,
				ActiveBackend:            "test_gpu_resident",
				MaxContext:               256,
				AdaptiveEntropyThreshold: 0.8,
			},
		},
	})
	if err != nil {
		t.Fatalf("NewEmbedServer: %v", err)
	}
	defer srv.Close()
	h := srv.Handler()

	// 1. /v1/models must expose base + -auto + -think + -max virtual profiles!
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	if w.Code != http.StatusOK {
		t.Fatalf("/v1/models HTTP %d: %s", w.Code, w.Body.String())
	}
	var modelsResp struct {
		LMs []string `json:"lms"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &modelsResp); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"recurrentMoE", "recurrentMoE-auto", "recurrentMoE-think", "recurrentMoE-max"} {
		if !slices.Contains(modelsResp.LMs, want) {
			t.Fatalf("/v1/models missing %q: %v", want, modelsResp.LMs)
		}
	}

	// 2. /v1/info must handle virtual profiles cleanly without panic.
	w = httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/v1/info", nil))
	if w.Code != http.StatusOK {
		t.Fatalf("/v1/info HTTP %d: %s", w.Code, w.Body.String())
	}

	// 3. Standard OpenAI chat completion to recurrentMoE-auto with stream=true (SSE)!
	w = httptest.NewRecorder()
	reqBody := `{"model":"recurrentMoE-auto","messages":[{"role":"user","content":"ab"}],"max_tokens":8,"stream":true,"verifier":"logprob"}`
	h.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(reqBody)))
	if w.Code != http.StatusOK {
		t.Fatalf("recurrentMoE-auto SSE HTTP %d: %s", w.Code, w.Body.String())
	}
	if got := w.Header().Get("X-Eos-TTC-Mode"); got != "adaptive" {
		t.Fatalf("X-Eos-TTC-Mode = %q, want adaptive", got)
	}
	if got := w.Header().Get("X-Eos-TTC-Escalated"); got != "true" {
		t.Fatalf("X-Eos-TTC-Escalated = %q, want true", got)
	}
	body := w.Body.String()
	if !strings.Contains(body, `"object":"chat.completion.chunk"`) || !strings.Contains(body, "data: [DONE]") {
		t.Fatalf("unexpected SSE payload: %s", body)
	}

	// 4. Standard OpenAI completion to recurrentMoE-think (non-streaming, zero custom TTC fields in JSON).
	w = httptest.NewRecorder()
	reqBody = `{"model":"recurrentMoE-think","prompt":"ab","max_tokens":6,"verifier":"majority"}`
	h.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(reqBody)))
	if w.Code != http.StatusOK {
		t.Fatalf("recurrentMoE-think HTTP %d: %s", w.Code, w.Body.String())
	}
	if got := w.Header().Get("X-Eos-TTC-Mode"); got != "best_of_n" {
		t.Fatalf("X-Eos-TTC-Mode = %q, want best_of_n", got)
	}
	if got := w.Header().Get("X-Eos-TTC-Samples"); got != "4" {
		t.Fatalf("X-Eos-TTC-Samples = %q, want 4", got)
	}
}
