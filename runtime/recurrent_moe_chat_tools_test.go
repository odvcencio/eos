package eosruntime

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestFormatRecurrentMoEChatPromptAndParseToolCalls(t *testing.T) {
	toolJSON := json.RawMessage(`{"type":"function","function":{"name":"write_file","description":"write a file","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"},"overwrite":{"type":"boolean"},"lines":{"type":"integer"}}}}}`)
	req := recurrentMoECompletionRequest{
		Tools: []json.RawMessage{toolJSON},
		Messages: []recurrentMoEChatMessage{
			{Role: "system", Content: json.RawMessage(`"You are Buckley."`)},
			{Role: "user", Content: json.RawMessage(`[{"type":"text","text":"Create aurora.sel"}]`)},
		},
	}
	prompt, prefilledThink := formatRecurrentMoEChatPrompt(req)
	if prefilledThink {
		t.Fatal("expected prefilledThink=false when tools are provided without explicit reasoning_effort")
	}
	if !strings.Contains(prompt, "Reasoning effort is set to off.") ||
		!strings.Contains(prompt, "<tools>") ||
		!strings.Contains(prompt, "<function={function-name}>") ||
		!strings.HasSuffix(prompt, "<|im_start|>assistant\n<think></think>") {
		t.Fatalf("unexpected RecurrentMoE tool prompt:\n%s", prompt)
	}
	reqLow := req
	reqLow.ReasoningEffort = "low"
	promptLow, prefilledLow := formatRecurrentMoEChatPrompt(reqLow)
	if !prefilledLow || !strings.HasSuffix(promptLow, "<|im_start|>assistant\n<think>") {
		t.Fatalf("expected reasoning_effort=low to prefill open <think>, got prefilled=%v", prefilledLow)
	}

	rawOut := "I should write aurora.sel first.</think>\nWriting the shader now.\n<tool_call>\n<function=write_file>\n<parameter=path>\nshaders/aurora.sel\n</parameter>\n<parameter=content>\nmaterial Aurora {\n  surface(geo) -> color { return rgb(0.1, 0.8, 0.9) }\n}\n</parameter>\n<parameter=overwrite>\ntrue\n</parameter>\n<parameter=lines>\n3\n</parameter>\n</function>\n</tool_call>"
	schemas := parseRecurrentMoEToolSchemas(req.Tools)

	// Test streaming character-by-character to verify partial-tag buffering.
	var rBuf, cBuf strings.Builder
	var streamedCalls []recurrentMoEToolCall
	parser := newRecurrentMoEStreamParser(true, schemas, "req1",
		func(s string) error { rBuf.WriteString(s); return nil },
		func(s string) error { cBuf.WriteString(s); return nil },
		func(tc recurrentMoEToolCall) error { streamedCalls = append(streamedCalls, tc); return nil },
	)
	for i := 0; i < len(rawOut); i += 3 {
		end := min(i+3, len(rawOut))
		if err := parser.Feed(rawOut[i:end]); err != nil {
			t.Fatal(err)
		}
	}
	if err := parser.Flush(); err != nil {
		t.Fatal(err)
	}
	if strings.TrimSpace(rBuf.String()) != "I should write aurora.sel first." {
		t.Fatalf("reasoning = %q", rBuf.String())
	}
	if strings.TrimSpace(cBuf.String()) != "Writing the shader now." {
		t.Fatalf("content = %q", cBuf.String())
	}
	if len(streamedCalls) != 1 || streamedCalls[0].Function.Name != "write_file" {
		t.Fatalf("tool calls = %+v", streamedCalls)
	}
	var args map[string]any
	if err := json.Unmarshal([]byte(streamedCalls[0].Function.Arguments), &args); err != nil {
		t.Fatalf("unmarshal tool args %q: %v", streamedCalls[0].Function.Arguments, err)
	}
	if args["path"] != "shaders/aurora.sel" || args["overwrite"] != true || args["lines"] != float64(3) {
		t.Fatalf("unexpected coerced args: %#v", args)
	}
	if !strings.Contains(args["content"].(string), "material Aurora") {
		t.Fatalf("unexpected content arg: %q", args["content"])
	}
}
