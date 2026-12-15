package eosruntime

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

// Synthetic decode vocab:
// 0:a (prompt), 1:{, 2:}, 3:other, 4:b, 5:EOS (unchanged).
func applySyntheticJSONVocab(tok *HFBPETokenizer) {
	if tok.idToToken == nil {
		tok.idToToken = make(map[int32]string)
	}
	tok.idToToken[0] = "a"
	tok.idToToken[1] = "{"
	tok.idToToken[2] = "}"
	tok.idToToken[3] = "other"
	tok.idToToken[4] = "b"
	// Keep 5 as the tokenizer's EOS entry.
}

func constrainedJSONHandler(t *testing.T, maxBatch int) http.Handler {
	t.Helper()

	fb := &fakeRecurrentMoEBatchBackend{maxBatch: maxBatch, vocabSize: 6, eosToken: 5}
	dec, tok := newFakeRecurrentMoEBatchTestModel(t, fb)
	applySyntheticJSONVocab(tok)

	srv, err := NewEmbedServer(context.Background(), EmbedServerConfig{
		RecurrentMoELMs: map[string]RecurrentMoEServerModel{
			"recurrentMoE": {
				Decoder:       dec,
				Tokenizer:     tok,
				ActiveBackend: "test_cuda_resident",
				MaxBatch:      maxBatch,
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { srv.Close() })
	return srv.Handler()
}

func postConstrainedCompletion(
	t *testing.T,
	handler http.Handler,
	maxTokens int,
	stream bool,
) (int, []byte) {
	t.Helper()

	payload, err := json.Marshal(map[string]any{
		"model":           "recurrentMoE",
		"prompt":          "a",
		"temperature":     0,
		"max_tokens":      maxTokens,
		"stream":          stream,
		"response_format": json.RawMessage(`{"type":"json_schema","json_schema":{"name":"test","strict":true,"schema":{"type":"object","properties":{},"required":[],"additionalProperties":false}}}`),
	})
	if err != nil {
		t.Fatal(err)
	}

	req := httptest.NewRequest(http.MethodPost, "/v1/completions", bytes.NewReader(payload))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code == http.StatusUnprocessableEntity {
		if rec.Header().Get("X-Eos-Prompt-Tokens") != "1" || rec.Header().Get("X-Eos-Completion-Tokens") != "1" {
			t.Fatalf("missing token counts for incomplete response: %v", rec.Header())
		}
	}
	return rec.Code, rec.Body.Bytes()
}

func TestRecurrentMoEConstrainedJSONSchemaSerialAndBatched(t *testing.T) {
	for _, maxBatch := range []int{1, 4} {
		maxBatch := maxBatch
		t.Run(http.StatusText(http.StatusOK)+"/maxBatch="+string(rune('0'+maxBatch)), func(t *testing.T) {
			handler := constrainedJSONHandler(t, maxBatch)

			t.Run("exactly_empty_object_stop", func(t *testing.T) {
				code, body := postConstrainedCompletion(t, handler, 10, false)
				if code != http.StatusOK {
					t.Fatalf("status = %d, want 200; body=%s", code, body)
				}

				var resp struct {
					Choices []struct {
						Text         string `json:"text"`
						FinishReason string `json:"finish_reason"`
					} `json:"choices"`
				}
				if err := json.Unmarshal(body, &resp); err != nil {
					t.Fatalf("decode response: %v; body=%s", err, body)
				}
				if len(resp.Choices) != 1 {
					t.Fatalf("choices = %d, want 1; body=%s", len(resp.Choices), body)
				}
				if got := resp.Choices[0].Text; got != "{}" {
					t.Fatalf("text = %q, want %q", got, "{}")
				}
				if got := resp.Choices[0].FinishReason; got != "stop" {
					t.Fatalf("finish_reason = %q, want %q", got, "stop")
				}
			})

			t.Run("max_tokens_1_rejected_422", func(t *testing.T) {
				code, body := postConstrainedCompletion(t, handler, 1, false)
				if code != http.StatusUnprocessableEntity {
					t.Fatalf("status = %d, want 422; body=%s", code, body)
				}
			})

			t.Run("stream_max_tokens_1_rejected_422_no_partial", func(t *testing.T) {
				code, body := postConstrainedCompletion(t, handler, 1, true)
				if code != http.StatusUnprocessableEntity {
					t.Fatalf("status = %d, want 422; body=%s", code, body)
				}
				if bytes.Contains(body, []byte("data:")) ||
					bytes.Contains(body, []byte(`"text":"{"`)) ||
					bytes.Contains(body, []byte(`"text":"{}"`)) {
					t.Fatalf("stream leaked partial output: %s", body)
				}
			})
		})
	}
}
