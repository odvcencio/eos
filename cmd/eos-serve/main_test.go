package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
)

func TestRunValidation(t *testing.T) {
	for _, tc := range [][]string{{"--listen", "", "--unix", ""}, {"--batch-size", "0"}, {"--lm-upstream", "bad"}, {"--model", "x"}, {"--lm", "x"}, {"--bundle", "x"}, {"--lm-upstream", "x=http://localhost", "--default-model", "y"}} {
		if err := run(tc); err == nil {
			t.Errorf("run(%v) expected error", tc)
		}
	}
}

func TestUsage(t *testing.T) {
	if err := run([]string{"unexpected"}); err == nil || !strings.Contains(err.Error(), "usage") {
		t.Fatalf("usage error = %v", err)
	}
}

func TestProxyEndpoints(t *testing.T) {
	var gotPath, gotBatch string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath, gotBatch = r.URL.Path, r.Header.Get("X-Eos-Max-Batch-Size")
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("X-Upstream", "yes")
		_, _ = w.Write([]byte("data: hello\n\n"))
	}))
	defer upstream.Close()
	target, _ := url.Parse(upstream.URL)
	h := newProxyHandler("alias", target, 7)
	for _, path := range []string{"/healthz", "/v1/models"} {
		r := httptest.NewRecorder()
		h.ServeHTTP(r, httptest.NewRequest("GET", path, nil))
		if r.Code != 200 {
			t.Fatalf("%s status %d", path, r.Code)
		}
		var body map[string]any
		if err := json.Unmarshal(r.Body.Bytes(), &body); err != nil {
			t.Fatal(err)
		}
		if path == "/healthz" && body["status"] != "ok" {
			t.Fatalf("health = %v", body)
		}
		if path == "/v1/models" && !strings.Contains(r.Body.String(), "alias") {
			t.Fatalf("models = %s", r.Body)
		}
	}
	r := httptest.NewRecorder()
	h.ServeHTTP(r, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{}`)))
	if gotPath != "/v1/chat/completions" || gotBatch != "7" {
		t.Fatalf("forwarding path=%q batch=%q", gotPath, gotBatch)
	}
	if r.Header().Get("X-Upstream") != "yes" || r.Header().Get("Content-Type") != "text/event-stream" || !strings.Contains(r.Body.String(), "data: hello") {
		t.Fatalf("upstream response not forwarded: %#v %s", r.Header(), r.Body)
	}
}
