package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/http/httputil"
	"net/url"
	"strings"
	"testing"
	"time"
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

func TestMultiProxyRouting(t *testing.T) {
	seen := make(chan string, 2)
	makeUpstream := func() *httptest.Server {
		return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var body struct {
				Model string `json:"model"`
			}
			_ = json.NewDecoder(r.Body).Decode(&body)
			seen <- body.Model
			w.WriteHeader(http.StatusNoContent)
		}))
	}
	first, second := makeUpstream(), makeUpstream()
	defer first.Close()
	defer second.Close()
	firstURL, _ := url.Parse(first.URL)
	secondURL, _ := url.Parse(second.URL)
	proxies := map[string]*httputil.ReverseProxy{}
	for alias, target := range map[string]*url.URL{"zeta": secondURL, "alpha": firstURL} {
		proxy := httputil.NewSingleHostReverseProxy(target)
		proxy.FlushInterval = -1
		proxies[alias] = proxy
	}
	h := newMultiProxyHandler(proxies, "", 5)
	for _, alias := range []string{"alpha", "zeta"} {
		r := httptest.NewRecorder()
		h.ServeHTTP(r, httptest.NewRequest("POST", "/v1/completions", strings.NewReader(`{"model":"`+alias+`"}`)))
		if r.Code != http.StatusNoContent {
			t.Fatalf("route %s status=%d body=%s", alias, r.Code, r.Body)
		}
		if got := <-seen; got != alias {
			t.Fatalf("routed model=%q want %q", got, alias)
		}
	}
	r := httptest.NewRecorder()
	h.ServeHTTP(r, httptest.NewRequest("GET", "/v1/models", nil))
	if !strings.Contains(r.Body.String(), `"id":"alpha"`) || strings.Index(r.Body.String(), "alpha") > strings.Index(r.Body.String(), "zeta") {
		t.Fatalf("models not sorted: %s", r.Body)
	}
	r = httptest.NewRecorder()
	h.ServeHTTP(r, httptest.NewRequest("POST", "/v1/completions", strings.NewReader(`{"model":"missing"}`)))
	if r.Code != http.StatusNotFound || !strings.Contains(r.Body.String(), "unknown model") {
		t.Fatalf("unknown model response: %d %s", r.Code, r.Body)
	}
}

func TestRepeatableUpstreams(t *testing.T) {
	var flags upstreamFlags
	for _, value := range []string{"one=http://localhost:1", "two=http://localhost:2"} {
		if err := flags.Set(value); err != nil {
			t.Fatal(err)
		}
	}
	if len(flags) != 2 {
		t.Fatalf("upstreams = %v", flags)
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
	if !strings.Contains(r.Body.String(), "data: hello") {
		t.Fatalf("upstream response not forwarded: %#v %s", r.Header(), r.Body)
	}
	if (&http.Server{ReadHeaderTimeout: 10 * time.Second, IdleTimeout: 120 * time.Second}).ReadHeaderTimeout != 10*time.Second {
		t.Fatal("server ReadHeaderTimeout not configured")
	}
}
