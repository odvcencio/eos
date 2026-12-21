package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"m31labs.dev/eos/runtime/nemotronh"
)

func TestServeEndpointsAndEOSKV2Prefill(t *testing.T) {
	cfg := nemotronh.DefaultCascade3Config()
	mux := newServeMux(cfg, nil)

	// /healthz
	rr := httptest.NewRecorder()
	mux.ServeHTTP(rr, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	if rr.Code != http.StatusOK {
		t.Fatalf("/healthz status=%d", rr.Code)
	}
	var hz map[string]any
	if err := json.Unmarshal(rr.Body.Bytes(), &hz); err != nil {
		t.Fatal(err)
	}
	if hz["state_codec"] != "EOSKV2" {
		t.Fatalf("unexpected healthz: %v", hz)
	}

	// /v1/internal/prefill_kv -> valid EOSKV2 binary stream
	body := []byte(`{"prompt_ids":[1,42,99,7,13],"q4_kv":true,"mamba_fp16":true}`)
	rr = httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/v1/internal/prefill_kv", bytes.NewReader(body))
	mux.ServeHTTP(rr, req)
	if rr.Code != http.StatusOK {
		t.Fatalf("/v1/internal/prefill_kv status=%d body=%s", rr.Code, rr.Body.String())
	}
	if rr.Header().Get("X-Eos-Format") != "EOSKV2" {
		t.Fatalf("missing X-Eos-Format header")
	}
	snap, err := nemotronh.DecodeHybridState(bytes.NewReader(rr.Body.Bytes()))
	if err != nil {
		t.Fatalf("DecodeHybridState failed: %v", err)
	}
	if len(snap.MambaLayers) != 23 || len(snap.AttnLayers) != 6 || snap.SeqLen != 5 {
		t.Fatalf("unexpected EOSKV2 snapshot: %dM %dA seq=%d", len(snap.MambaLayers), len(snap.AttnLayers), snap.SeqLen)
	}

	// /v1/chat/completions
	chatReq := []byte(`{"model":"cascade-3","messages":[{"role":"user","content":"hello"}]}`)
	rr = httptest.NewRecorder()
	mux.ServeHTTP(rr, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(chatReq)))
	if rr.Code != http.StatusOK {
		t.Fatalf("/v1/chat/completions status=%d", rr.Code)
	}
	var chatResp map[string]any
	if err := json.Unmarshal(rr.Body.Bytes(), &chatResp); err != nil {
		t.Fatal(err)
	}
	if chatResp["object"] != "chat.completion" {
		t.Fatalf("unexpected chat response: %v", chatResp)
	}

	// /v1/chat/completions streaming
	streamReq := []byte(`{"model":"cascade-3","stream":true,"messages":[{"role":"user","content":"hi"}]}`)
	rr = httptest.NewRecorder()
	mux.ServeHTTP(rr, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(streamReq)))
	if rr.Code != http.StatusOK || !bytes.Contains(rr.Body.Bytes(), []byte("[DONE]")) {
		t.Fatalf("stream response invalid: status=%d body=%s", rr.Code, rr.Body.String())
	}
}
