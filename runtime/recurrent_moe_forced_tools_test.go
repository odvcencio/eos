package eosruntime

import (
	"encoding/json"
	"testing"
)

// TestRecurrentMoEForcedTools covers forced-tool validation and grammar acceptance.
func TestRecurrentMoEForcedTools(t *testing.T) {
	fooTool := json.RawMessage(`{"type":"function","function":{"name":"foo","description":"demo","parameters":{"type":"object","properties":{"id":{"type":"integer"}},"required":["id"],"additionalProperties":false}}}`)
	barTool := json.RawMessage(`{"type":"function","function":{"name":"bar","parameters":{"type":"object","properties":{"id":{"type":"integer"}},"required":["id"],"additionalProperties":false}}}`)
	unnamedTool := json.RawMessage(`{"type":"function","function":{"parameters":{"type":"object","properties":{"id":{"type":"integer"}},"required":["id"],"additionalProperties":false}}}`)
	patternTool := json.RawMessage(`{"type":"function","function":{"name":"foo","parameters":{"type":"object","properties":{"id":{"type":"integer"}},"required":["id"],"additionalProperties":false,"patternProperties":{"^x":{"type":"string"}}}}}`)
	anyOfTool := json.RawMessage(`{"type":"function","function":{"name":"foo","parameters":{"type":"object","properties":{"id":{"anyOf":[{"type":"integer"}]}},"required":["id"],"additionalProperties":false}}}`)
	extraRequiredTool := json.RawMessage(`{"type":"function","function":{"name":"foo","parameters":{"type":"object","properties":{"id":{"type":"integer"},"x":{"type":"string"}},"required":["id"],"additionalProperties":false}}}`)
	extraAllowedTool := json.RawMessage(`{"type":"function","function":{"name":"foo","parameters":{"type":"object","properties":{"id":{"type":"integer"}},"required":["id"],"additionalProperties":true}}}`)
	extraMissingTool := json.RawMessage(`{"type":"function","function":{"name":"foo","parameters":{"type":"object","properties":{"id":{"type":"integer"}},"required":["id"]}}}`)

	type testcase struct {
		name           string
		tools          []json.RawMessage
		toolChoice     string
		responseFormat string
		wantErr        bool
	}

	newReq := func(tc testcase) recurrentMoECompletionRequest {
		req := recurrentMoECompletionRequest{
			Prompt: "go",
			Tools:  append([]json.RawMessage(nil), tc.tools...),
		}
		if tc.toolChoice != "" {
			req.ToolChoice = json.RawMessage(tc.toolChoice)
		}
		if tc.responseFormat != "" {
			req.ResponseFormat = json.RawMessage(tc.responseFormat)
		}
		return req
	}
	mustForced := func(t *testing.T, tc testcase) recurrentMoECompletionRequest {
		t.Helper()
		req := newReq(tc)
		if err := req.validateOutputOptions(); err != nil {
			t.Fatalf("validateOutputOptions() error = %v, want nil", err)
		}
		if !req.forcedTool {
			t.Fatal("forcedTool = false, want true")
		}
		if req.grammar == nil {
			t.Fatal("grammar = nil, want forced-tool grammar")
		}
		return req
	}

	tests := []testcase{
		{name: "required valid", tools: []json.RawMessage{fooTool}, toolChoice: `"required"`},
		{name: "named valid", tools: []json.RawMessage{fooTool}, toolChoice: `{"type":"function","function":{"name":"foo"}}`},
		{name: "named missing name", tools: []json.RawMessage{fooTool}, toolChoice: `{"type":"function","function":{}}`, wantErr: true},
		{name: "tool missing name", tools: []json.RawMessage{unnamedTool}, toolChoice: `"required"`, wantErr: true},
		{name: "named undeclared", tools: []json.RawMessage{fooTool}, toolChoice: `{"type":"function","function":{"name":"bar"}}`, wantErr: true},
		{name: "duplicate names", tools: []json.RawMessage{fooTool, fooTool}, toolChoice: `"required"`, wantErr: true},
		{name: "unsupported patternProperties", tools: []json.RawMessage{patternTool}, toolChoice: `"required"`, wantErr: true},
		{name: "unsupported anyOf", tools: []json.RawMessage{anyOfTool}, toolChoice: `"required"`, wantErr: true},
		{name: "property not all required", tools: []json.RawMessage{extraRequiredTool}, toolChoice: `"required"`, wantErr: true},
		{name: "additionalProperties true", tools: []json.RawMessage{extraAllowedTool}, toolChoice: `"required"`, wantErr: true},
		{name: "additionalProperties missing", tools: []json.RawMessage{extraMissingTool}, toolChoice: `"required"`, wantErr: true},
		{name: "response_format json_object incompatible", tools: []json.RawMessage{fooTool}, toolChoice: `"required"`, responseFormat: `{"type":"json_object"}`, wantErr: true},
		{name: "response_format json_schema incompatible", tools: []json.RawMessage{fooTool}, toolChoice: `{"type":"function","function":{"name":"foo"}}`, responseFormat: `{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"object"}}}`, wantErr: true},
		{name: "no tools", toolChoice: `"required"`, wantErr: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			req := newReq(tc)
			err := req.validateOutputOptions()
			if tc.wantErr {
				if err == nil {
					t.Fatal("validateOutputOptions() error = nil, want error")
				}
				return
			}
			if err != nil {
				t.Fatalf("validateOutputOptions() error = %v, want nil", err)
			}
			if !req.forcedTool {
				t.Fatal("forcedTool = false, want true")
			}
			if req.grammar == nil {
				t.Fatal("grammar = nil, want forced-tool grammar")
			}
		})
	}

	// Grammar accepts only the declared name with schema-valid arguments.
	valid := testcase{name: "required valid", tools: []json.RawMessage{fooTool, barTool}, toolChoice: `"required"`}
	acceptTests := []struct {
		name         string
		input        string
		wantValid    bool
		wantComplete bool
	}{
		{name: "accept envelope", input: `{"name":"foo","arguments":{"id":12}}`, wantValid: true, wantComplete: true},
		{name: "reject undeclared name", input: `{"name":"baz","arguments":{"id":12}}`},
		{name: "reject wrong argument type", input: `{"name":"foo","arguments":{"id":"12"}}`},
		{name: "reject missing argument", input: `{"name":"foo","arguments":{}}`},
		{name: "reject extra argument", input: `{"name":"foo","arguments":{"id":12,"x":1}}`},
	}
	for _, tc := range acceptTests {
		t.Run(tc.name, func(t *testing.T) {
			req := mustForced(t, valid)
			validGot, complete := req.grammar.advance(tc.input, false)
			if validGot != tc.wantValid || complete != tc.wantComplete {
				t.Fatalf("advance(%q,false) = (%v,%v), want (%v,%v)", tc.input, validGot, complete, tc.wantValid, tc.wantComplete)
			}
		})
	}
}
