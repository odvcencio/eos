package eosruntime

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func recurrentMoEIngressTestHandler(t *testing.T) http.Handler {
	t.Helper()

	fb := &fakeRecurrentMoEBatchBackend{maxBatch: 8}
	dec, tok := newFakeRecurrentMoEBatchTestModel(t, fb)
	dec.cfg.MaxPositions = 512
	srv, err := NewEmbedServer(context.Background(), EmbedServerConfig{RecurrentMoELMs: map[string]RecurrentMoEServerModel{
		"recurrentMoE": {Decoder: dec, Tokenizer: tok, ActiveBackend: "test_cuda_resident", MaxBatch: 8, DisableProfiles: true},
	}})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = srv.Close() })
	return srv.Handler()
}

func recurrentMoEIngressTestTTCHandler(t *testing.T) http.Handler {
	t.Helper()

	fb := &fakeTTCBatchBackend{maxBatch: 8}
	dec, tok := newFakeTTCTestModel(t, fb)
	srv, err := NewEmbedServer(context.Background(), EmbedServerConfig{RecurrentMoELMs: map[string]RecurrentMoEServerModel{
		"recurrentMoE": {Decoder: dec, Tokenizer: tok, ActiveBackend: "test_cuda_resident", MaxBatch: 8, DisableProfiles: true},
	}})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = srv.Close() })
	return srv.Handler()
}

func TestRecurrentMoEIngressValidatesN(t *testing.T) {
	handler := recurrentMoEIngressTestHandler(t)

	for _, tc := range []struct {
		name string
		path string
		body string
	}{
		{name: "completion n greater than one", path: "/v1/completions", body: `{"prompt":"ab","max_tokens":1,"n":2}`},
		{name: "chat n greater than one", path: "/v1/chat/completions", body: `{"messages":[{"role":"user","content":"a"}],"max_tokens":1,"n":2}`},
		{name: "completion invalid n", path: "/v1/completions", body: `{"prompt":"ab","n":0}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			w := httptest.NewRecorder()
			handler.ServeHTTP(w, httptest.NewRequest(http.MethodPost, tc.path, strings.NewReader(tc.body)))
			if w.Code != http.StatusBadRequest {
				t.Fatalf("HTTP %d, want %d: %s", w.Code, http.StatusBadRequest, w.Body)
			}
			var response struct {
				Error struct {
					Type    string `json:"type"`
					Message string `json:"message"`
				} `json:"error"`
			}
			if err := json.Unmarshal(w.Body.Bytes(), &response); err != nil {
				t.Fatalf("decode error response: %v; body=%s", err, w.Body)
			}
			if response.Error.Type != "invalid_request_error" {
				t.Fatalf("error type = %q, want invalid_request_error", response.Error.Type)
			}
			if !strings.Contains(response.Error.Message, "samples") || !strings.Contains(response.Error.Message, "best_of") {
				t.Fatalf("error message = %q, want TTC samples and best_of alternatives", response.Error.Message)
			}
		})
	}

	for _, tc := range []struct {
		name string
		path string
		body string
	}{
		{name: "completion n absent", path: "/v1/completions", body: `{"prompt":"ab","max_tokens":1}`},
		{name: "completion n one", path: "/v1/completions", body: `{"prompt":"ab","max_tokens":1,"n":1}`},
		{name: "chat n absent", path: "/v1/chat/completions", body: `{"messages":[{"role":"user","content":"a"}],"max_tokens":1}`},
		{name: "chat n one", path: "/v1/chat/completions", body: `{"messages":[{"role":"user","content":"a"}],"max_tokens":1,"n":1}`},
		{name: "chat n null", path: "/v1/chat/completions", body: `{"messages":[{"role":"user","content":"a"}],"max_tokens":1,"n":null}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			w := httptest.NewRecorder()
			handler.ServeHTTP(w, httptest.NewRequest(http.MethodPost, tc.path, strings.NewReader(tc.body)))
			if w.Code != http.StatusOK {
				t.Fatalf("HTTP %d, want %d: %s", w.Code, http.StatusOK, w.Body)
			}
			var response struct {
				Choices []json.RawMessage `json:"choices"`
			}
			if err := json.Unmarshal(w.Body.Bytes(), &response); err != nil {
				t.Fatalf("decode completion response: %v; body=%s", err, w.Body)
			}
			if len(response.Choices) != 1 {
				t.Fatalf("choices = %d, want 1", len(response.Choices))
			}
		})
	}
}

func TestRecurrentMoEIngressValidatesToolsAtIngress(t *testing.T) {
	for _, tc := range []struct {
		name  string
		tools []json.RawMessage
	}{
		{name: "no tools"},
		{name: "one-character name", tools: []json.RawMessage{json.RawMessage(`{"type":"function","function":{"name":"x"}}`)}},
		{name: "punctuated name and 64 characters", tools: []json.RawMessage{json.RawMessage(`{"type":"function","function":{"name":"tool_9-` + strings.Repeat("a", 57) + `"}}`)}},
		{name: "parameters absent", tools: []json.RawMessage{json.RawMessage(`{"type":"function","function":{"name":"lookup"}}`)}},
		{name: "parameters object", tools: []json.RawMessage{json.RawMessage(`{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}`)}},
		{name: "parameters null", tools: []json.RawMessage{json.RawMessage(`{"type":"function","function":{"name":"lookup","parameters":null}}`)}},
		{name: "dotted name", tools: []json.RawMessage{json.RawMessage(`{"type":"function","function":{"name":"math.factorial","parameters":{"type":"object"}}}`)}},
		{name: "flat shape", tools: []json.RawMessage{json.RawMessage(`{"name":"math.hypot","description":"d","parameters":{"type":"object","properties":{"x":{"type":"number"}}}}`)}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if err := recurrentMoEIngressValidateTools(tc.tools); err != nil {
				t.Fatalf("recurrentMoEIngressValidateTools() error = %v", err)
			}
		})
	}

	for _, tc := range []struct {
		name string
		path string
		body string
	}{
		{name: "non-function type", path: "/v1/chat/completions", body: `{"messages":[{"role":"user","content":"a"}],"tools":[{"type":"custom","function":{"name":"lookup"}}]}`},
		{name: "missing function name", path: "/v1/chat/completions", body: `{"messages":[{"role":"user","content":"a"}],"tools":[{"type":"function","function":{}}]}`},
		{name: "flat shape without name", path: "/v1/chat/completions", body: `{"messages":[{"role":"user","content":"a"}],"tools":[{"parameters":{"type":"object"}}]}`},
		{name: "duplicate function names", path: "/v1/completions", body: `{"prompt":"a","tools":[{"type":"function","function":{"name":"lookup"}},{"type":"function","function":{"name":"lookup"}}]}`},
		{name: "parameters array", path: "/v1/chat/completions", body: `{"messages":[{"role":"user","content":"a"}],"tools":[{"type":"function","function":{"name":"lookup","parameters":[]}}]}`},
		{name: "parameters string", path: "/v1/completions", body: `{"prompt":"a","tools":[{"type":"function","function":{"name":"lookup","parameters":"object"}}]}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			handler := recurrentMoEIngressTestHandler(t)
			w := httptest.NewRecorder()
			handler.ServeHTTP(w, httptest.NewRequest(http.MethodPost, tc.path, strings.NewReader(tc.body)))
			if w.Code != http.StatusBadRequest {
				t.Fatalf("HTTP %d, want %d: %s", w.Code, http.StatusBadRequest, w.Body)
			}
			var response struct {
				Error struct {
					Type string `json:"type"`
				} `json:"error"`
			}
			if err := json.Unmarshal(w.Body.Bytes(), &response); err != nil {
				t.Fatalf("decode error response: %v; body=%s", err, w.Body)
			}
			if response.Error.Type != "invalid_request_error" {
				t.Fatalf("error type = %q, want invalid_request_error", response.Error.Type)
			}
		})
	}
}

func recurrentMoEIngressTestUsage(t *testing.T, body []byte, stream bool) map[string]int {
	t.Helper()
	if !stream {
		var response struct {
			Usage map[string]int `json:"usage"`
		}
		if err := json.Unmarshal(body, &response); err != nil {
			t.Fatalf("decode response: %v; body=%s", err, body)
		}
		return response.Usage
	}
	for _, line := range strings.Split(string(body), "\n") {
		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		payload := strings.TrimPrefix(line, "data: ")
		if payload == "[DONE]" {
			continue
		}
		var event struct {
			Usage map[string]int `json:"usage"`
		}
		if err := json.Unmarshal([]byte(payload), &event); err != nil {
			t.Fatalf("decode stream event %q: %v", payload, err)
		}
		if event.Usage != nil {
			return event.Usage
		}
	}
	t.Fatal("stream response has no usage event")
	return nil
}

func TestRecurrentMoEIngressTTCUsageTotals(t *testing.T) {
	handler := recurrentMoEIngressTestTTCHandler(t)
	for _, stream := range []bool{false, true} {
		t.Run(map[bool]string{false: "non-streaming", true: "streaming"}[stream], func(t *testing.T) {
			body, err := json.Marshal(map[string]any{
				"prompt":      "abc",
				"max_tokens":  8,
				"best_of":     4,
				"temperature": 0.8,
				"verifier":    "logprob",
				"stream":      stream,
			})
			if err != nil {
				t.Fatal(err)
			}
			w := httptest.NewRecorder()
			handler.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(string(body))))
			if w.Code != http.StatusOK {
				t.Fatalf("HTTP %d, want %d: %s", w.Code, http.StatusOK, w.Body)
			}
			usage := recurrentMoEIngressTestUsage(t, w.Body.Bytes(), stream)
			if got, want := usage["total_tokens"], usage["prompt_tokens"]+usage["completion_tokens"]; got != want {
				t.Fatalf("total_tokens = %d, want prompt_tokens + completion_tokens = %d (usage: %v)", got, want, usage)
			}
			if usage["total_completion_tokens"] <= usage["completion_tokens"] {
				t.Fatalf("total_completion_tokens = %d, want aggregate TTC token count greater than winner completion_tokens %d", usage["total_completion_tokens"], usage["completion_tokens"])
			}
			if !stream {
				var response struct {
					TTC struct {
						Stats RecurrentMoETTCStats `json:"stats"`
					} `json:"ttc"`
				}
				if err := json.Unmarshal(w.Body.Bytes(), &response); err != nil {
					t.Fatalf("decode TTC stats: %v; body=%s", err, w.Body)
				}
				if got, want := usage["total_completion_tokens"], response.TTC.Stats.TotalGeneratedTokens; got != want {
					t.Fatalf("total_completion_tokens = %d, want TTC aggregate %d", got, want)
				}
			}
		})
	}
}
