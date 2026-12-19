package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
)

func TestEvalCodeEndpointURL(t *testing.T) {
	for _, tc := range []struct {
		raw, api, want string
	}{
		{"http://127.0.0.1:8080", "completions", "http://127.0.0.1:8080/v1/completions"},
		{"http://127.0.0.1:8080/", "chat", "http://127.0.0.1:8080/v1/chat/completions"},
		{"http://127.0.0.1:8080/v1", "completions", "http://127.0.0.1:8080/v1/completions"},
		{"https://example.test/api/v1/chat/completions", "chat", "https://example.test/api/v1/chat/completions"},
	} {
		got, err := evalCodeEndpointURL(tc.raw, tc.api)
		if err != nil {
			t.Fatalf("evalCodeEndpointURL(%q, %q): %v", tc.raw, tc.api, err)
		}
		if got.String() != tc.want {
			t.Fatalf("evalCodeEndpointURL(%q, %q) = %q, want %q", tc.raw, tc.api, got, tc.want)
		}
	}
	for _, tc := range []struct{ raw, api string }{
		{"127.0.0.1:8080", "completions"},
		{"ftp://example.test", "completions"},
		{"http://example.test/v1/chat/completions", "completions"},
	} {
		if _, err := evalCodeEndpointURL(tc.raw, tc.api); err == nil {
			t.Fatalf("evalCodeEndpointURL(%q, %q) succeeded, want an error", tc.raw, tc.api)
		}
	}
}

func TestEvalCodeEndpointGenerateSendsGreedyRequest(t *testing.T) {
	var got map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/completions" {
			t.Errorf("path = %q, want /v1/completions", r.URL.Path)
		}
		if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
			t.Errorf("decode request: %v", err)
		}
		_, _ = w.Write([]byte(`{"choices":[{"text":"    return a + b\n"}]}`))
	}))
	defer srv.Close()
	u, err := evalCodeEndpointURL(srv.URL, "completions")
	if err != nil {
		t.Fatal(err)
	}
	c := &evalCodeEndpointClient{client: srv.Client(), url: u, model: "qwen4-35b-a3b", api: "completions"}
	text, err := c.generate(context.Background(), "def add(a, b):\n", 48)
	if err != nil {
		t.Fatalf("generate: %v", err)
	}
	if text != "    return a + b\n" {
		t.Fatalf("text = %q", text)
	}
	if got["model"] != "qwen4-35b-a3b" || got["prompt"] != "def add(a, b):\n" || got["temperature"] != float64(0) || got["max_tokens"] != float64(48) {
		t.Fatalf("request = %v", got)
	}
}

func TestEvalCodeEndpointGenerateReportsHTTPError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, `{"error":{"message":"model not loaded"}}`, http.StatusServiceUnavailable)
	}))
	defer srv.Close()
	u, err := url.Parse(srv.URL + "/v1/chat/completions")
	if err != nil {
		t.Fatal(err)
	}
	c := &evalCodeEndpointClient{client: srv.Client(), url: u, model: "m", api: "chat"}
	_, err = c.generate(context.Background(), "x", 8)
	if err == nil || !strings.Contains(err.Error(), "HTTP 503") || !strings.Contains(err.Error(), "model not loaded") {
		t.Fatalf("error = %v, want HTTP 503 with the server message", err)
	}
}

func TestEvalCodeEndpointTrimStopUsesEarliestStop(t *testing.T) {
	got := evalCodeEndpointTrimStop("body<|fim_pad|>tail<|file_sep|>", []string{"<|file_sep|>", "<|fim_pad|>", ""})
	if got != "body" {
		t.Fatalf("trim = %q, want %q", got, "body")
	}
	if got := evalCodeEndpointTrimStop("no stops here", nil); got != "no stops here" {
		t.Fatalf("trim without stops = %q", got)
	}
}
