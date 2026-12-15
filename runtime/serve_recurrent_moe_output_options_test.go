package eosruntime

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestRecurrentMoEValidateOutputOptionsValid(t *testing.T) {
	tests := []struct {
		name           string
		responseFormat string
		toolChoice     string
		withTools      bool
		wantTools      bool
	}{
		{name: "absent"},
		{name: "null", responseFormat: "null", toolChoice: "null"},
		{name: "text", responseFormat: `{"type":"text"}`},
		{name: "auto", toolChoice: `"auto"`, withTools: true, wantTools: true},
		{name: "none", toolChoice: `"none"`, withTools: true},
		{name: "none without tools", toolChoice: `"none"`},
		{name: "text and auto", responseFormat: `{"type":"text"}`, toolChoice: `"auto"`, withTools: true, wantTools: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			req := &recurrentMoECompletionRequest{
				ResponseFormat: json.RawMessage(tc.responseFormat),
				ToolChoice:     json.RawMessage(tc.toolChoice),
			}
			if tc.withTools {
				req.Tools = []json.RawMessage{json.RawMessage(`{"type":"function"}`)}
			}
			if err := req.validateOutputOptions(); err != nil {
				t.Fatalf("validateOutputOptions() error = %v", err)
			}
			if req.disableToolCalls != (tc.toolChoice == `"none"`) {
				t.Fatal("unexpected tool parser mode")
			}
			if tc.wantTools && len(req.Tools) != 1 {
				t.Fatalf("len(Tools) = %d, want 1", len(req.Tools))
			}
			if !tc.wantTools && len(req.Tools) != 0 {
				t.Fatalf("len(Tools) = %d, want 0", len(req.Tools))
			}
		})
	}
}

func TestRecurrentMoEOutputOptionsRejectBeforeInference(t *testing.T) {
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

	tests := []struct {
		name    string
		path    string
		body    string
		wantErr string
	}{
		{
			name: "strict schema", path: "/v1/chat/completions", body: `{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{}}}`, wantErr: "response_format",
		},
		{
			name:    "chat json_object",
			path:    "/v1/chat/completions",
			body:    `{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_object"}}`,
			wantErr: "response_format",
		},
		{
			name:    "completion schema",
			path:    "/v1/completions",
			body:    `{"prompt":"hi","response_format":{"type":"text","schema":{"type":"object"}}}`,
			wantErr: "response_format",
		},
		{
			name:    "chat tool_choice required",
			path:    "/v1/chat/completions",
			body:    `{"messages":[{"role":"user","content":"hi"}],"tool_choice":"required"}`,
			wantErr: "tool_choice",
		},
		{
			name:    "completion named tool_choice",
			path:    "/v1/completions",
			body:    `{"prompt":"hi","tools":[{"type":"function","function":{"name":"lookup"}}],"tool_choice":{"type":"function","function":{"name":"lookup"}}}`,
			wantErr: "tool_choice",
		},
		{
			name:    "streaming invalid tool_choice",
			path:    "/v1/chat/completions",
			body:    `{"messages":[{"role":"user","content":"hi"}],"stream":true,"tool_choice":"required"}`,
			wantErr: "tool_choice",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			w := httptest.NewRecorder()
			handler.ServeHTTP(w, httptest.NewRequest(http.MethodPost, tc.path, strings.NewReader(tc.body)))
			if w.Code != http.StatusBadRequest {
				t.Fatalf("HTTP %d, want %d: %s", w.Code, http.StatusBadRequest, w.Body)
			}
			if !strings.Contains(w.Body.String(), tc.wantErr) {
				t.Fatalf("body = %q, want substring %q", w.Body.String(), tc.wantErr)
			}
			if strings.Contains(w.Body.String(), "data:") {
				t.Fatalf("invalid streaming request produced stream data: %q", w.Body.String())
			}
			if ct := w.Header().Get("Content-Type"); strings.Contains(ct, "text/event-stream") {
				t.Fatalf("invalid request set streaming Content-Type %q", ct)
			}
		})
	}
}

func TestRecurrentMoEToolChoiceNonePreservesContent(t *testing.T) {
	toolJSON := json.RawMessage(`{"type":"function","function":{"name":"write_file","description":"write a file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}`)
	schemas := parseRecurrentMoEToolSchemas([]json.RawMessage{toolJSON})
	raw := "plan it</think>calling\n<tool_call>\n<function=write_file>\n<parameter=path>\nx.txt\n</parameter>\n</function>\n</tool_call>"

	// Stream with prefilled think and split tags: "<tool_call>" stays literal.
	var rBuf, cBuf strings.Builder
	var streamedCalls []recurrentMoEToolCall
	parser := newRecurrentMoEStreamParser(true, schemas, "req-none",
		func(s string) error { rBuf.WriteString(s); return nil },
		func(s string) error { cBuf.WriteString(s); return nil },
		func(tc recurrentMoEToolCall) error { streamedCalls = append(streamedCalls, tc); return nil },
	)
	parser.disableToolCalls = true
	for i := 0; i < len(raw); i += 3 {
		end := min(i+3, len(raw))
		if err := parser.Feed(raw[i:end]); err != nil {
			t.Fatal(err)
		}
	}
	if err := parser.Flush(); err != nil {
		t.Fatal(err)
	}
	if strings.TrimSpace(rBuf.String()) != "plan it" {
		t.Fatalf("stream reasoning = %q", rBuf.String())
	}
	if got := strings.TrimSpace(cBuf.String()); !strings.HasPrefix(got, "calling") || !strings.Contains(got, "<tool_call>") || !strings.Contains(got, "<function=write_file>") || !strings.Contains(got, "</tool_call>") {
		t.Fatalf("stream content did not preserve literal tool XML: %q", got)
	}
	if len(streamedCalls) != 0 || len(parser.toolCalls) != 0 {
		t.Fatalf("stream tool calls = %+v / %+v, want none", streamedCalls, parser.toolCalls)
	}

	// Non-stream / raw path with disableToolCalls=true.
	parsed := parseRecurrentMoEAssistantOutputWithOptions(raw, true, schemas, "req-none", true)
	if parsed.Reasoning != "plan it" {
		t.Fatalf("parsed reasoning = %q", parsed.Reasoning)
	}
	if !strings.HasPrefix(parsed.Content, "calling") || !strings.Contains(parsed.Content, "<tool_call>") || !strings.Contains(parsed.Content, "<function=write_file>") || !strings.Contains(parsed.Content, "</tool_call>") {
		t.Fatalf("parsed content did not preserve literal tool XML: %q", parsed.Content)
	}
	if len(parsed.ToolCalls) != 0 {
		t.Fatalf("parsed tool calls = %+v, want none", parsed.ToolCalls)
	}

	// Default behavior unchanged: wrapper defaults disableToolCalls=false and parses the call.
	defaultParser := newRecurrentMoEStreamParser(true, schemas, "req-default", nil, nil, nil)
	if defaultParser.disableToolCalls {
		t.Fatal("default disableToolCalls = true, want false")
	}
	def := parseRecurrentMoEAssistantOutput(raw, true, schemas, "req-default")
	if len(def.ToolCalls) != 1 || def.ToolCalls[0].Function.Name != "write_file" {
		t.Fatalf("default tool calls = %+v, want one write_file call", def.ToolCalls)
	}
	if strings.Contains(def.Content, "<tool_call>") {
		t.Fatalf("default content unexpectedly preserved tool XML: %q", def.Content)
	}
}
