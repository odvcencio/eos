package eosruntime

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestEmbedServerLoopbackLM(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "" || r.Header.Get("Cookie") != "" {
			t.Error("client credentials were forwarded")
		}
		var body struct {
			Model  string          `json:"model"`
			Tools  json.RawMessage `json:"tools"`
			Stream bool            `json:"stream"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil || body.Model != "recurrentMoE" {
			t.Errorf("upstream request %+v: %v", body, err)
		}
		switch r.URL.Path {
		case "/v1/chat/completions":
			if len(body.Tools) == 0 || !body.Stream {
				t.Error("chat options lost on upstream request")
			}
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"Paris\"}}]}\n\ndata: [DONE]\n\n")
		case "/v1/completions":
			writeJSONResponse(w, http.StatusTooManyRequests, map[string]any{"error": "busy"})
		default:
			t.Errorf("unexpected upstream path %q", r.URL.Path)
			http.NotFound(w, r)
		}
	}))
	srv, err := NewEmbedServer(context.Background(), EmbedServerConfig{UpstreamLMs: map[string]string{"recurrentMoE": upstream.URL}})
	if err != nil {
		t.Fatal(err)
	}
	defer srv.Close()
	t.Cleanup(upstream.Close)
	handler := srv.Handler()
	request := func(method, path, body string) *httptest.ResponseRecorder {
		t.Helper()
		req := httptest.NewRequest(method, path, strings.NewReader(body))
		req.Header.Set("Authorization", "Bearer client-token")
		req.Header.Set("Cookie", "session=client-token")
		out := httptest.NewRecorder()
		handler.ServeHTTP(out, req)
		return out
	}
	stream := request(http.MethodPost, "/v1/chat/completions", `{"messages":[{"role":"user","content":"Capital of France?"}],"tools":[],"stream":true}`)
	if stream.Code != http.StatusOK || stream.Header().Get("X-Eos-Backend") != upstreamOpenAIBackend || !strings.Contains(stream.Body.String(), "[DONE]") {
		t.Fatalf("stream response %d %v %s", stream.Code, stream.Header(), stream.Body)
	}
	busy := request(http.MethodPost, "/v1/completions", `{"model":"recurrentMoE","prompt":"The capital of France is"}`)
	if busy.Code != http.StatusTooManyRequests || !strings.Contains(busy.Body.String(), "busy") {
		t.Fatalf("upstream error %d %s", busy.Code, busy.Body)
	}
	info := request(http.MethodGet, "/v1/info", "")
	for _, expected := range []string{`"alias":"recurrentMoE"`, `"active_backend":"upstream_openai"`, `"requests":2`, `"errors":1`} {
		if !strings.Contains(info.Body.String(), expected) {
			t.Fatalf("info lacks %q: %s", expected, info.Body)
		}
	}
	models := request(http.MethodGet, "/v1/models", "")
	if !strings.Contains(models.Body.String(), `"id":"recurrentMoE"`) {
		t.Fatalf("model list %s", models.Body)
	}
	upstream.Close()
	closed := request(http.MethodPost, "/v1/completions", `{"model":"recurrentMoE","prompt":"hello"}`)
	if closed.Code != http.StatusBadGateway {
		t.Fatalf("connection failure %d %s", closed.Code, closed.Body)
	}
}

func TestEmbedServerRejectsNonloopbackLM(t *testing.T) {
	for _, endpoint := range []string{"https://example.com", "http://example.com:8081", "http://127.0.0.1:8081/proxy", "http://user@127.0.0.1:8081"} {
		if srv, err := NewEmbedServer(context.Background(), EmbedServerConfig{UpstreamLMs: map[string]string{"recurrentMoE": endpoint}}); err == nil {
			_ = srv.Close()
			t.Fatalf("accepted unsupported upstream %s", endpoint)
		}
	}
}
