package eosruntime

import (
	"bytes"
	"encoding/json"
	"fmt"
	"regexp"
	"strings"
)

// Only accept the supported subset. Do not silently discard constraints.
func recurrentMoEDecodeOptions(raw json.RawMessage, dst any) error {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	return dec.Decode(dst)
}

// recurrentMoEIngressValidateN accepts an absent or null n and n == 1. The
// RecurrentMoE handlers return one choice per request, so a larger n would
// otherwise be ignored without notice.
func recurrentMoEIngressValidateN(raw json.RawMessage) error {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" {
		return nil
	}
	var n int
	if err := json.Unmarshal(raw, &n); err != nil || n != 1 {
		return fmt.Errorf("n must be 1 for RecurrentMoE completions; use the TTC samples or best_of options to request multiple candidates")
	}
	return nil
}

// recurrentMoEIngressValidateTools rejects tool definitions that the chat
// formatter would show the model but parseRecurrentMoEToolSchemas would skip:
// every tool needs a name, names must be unique, and parameters, when given,
// must be a JSON object. Like that parser, it accepts the OpenAI shape
// ({"type":"function","function":{...}}) and the flat shape ({"name":...}),
// and it does not restrict name characters, so dotted names such as
// math.factorial keep working. Forced tool calls still apply the stricter
// OpenAI name rule in recurrentMoEToolPattern.
func recurrentMoEIngressValidateTools(tools []json.RawMessage) error {
	seen := make(map[string]struct{}, len(tools))
	for i, raw := range tools {
		var tool struct {
			Type     string `json:"type"`
			Function struct {
				Name       string          `json:"name"`
				Parameters json.RawMessage `json:"parameters"`
			} `json:"function"`
			Name       string          `json:"name"`
			Parameters json.RawMessage `json:"parameters"`
		}
		if err := json.Unmarshal(raw, &tool); err != nil {
			return fmt.Errorf("tool %d must be a JSON object: %w", i, err)
		}
		if tool.Type != "" && tool.Type != "function" {
			return fmt.Errorf("tool %d has type %q; only function tools are supported", i, tool.Type)
		}
		name, parameters := tool.Function.Name, tool.Function.Parameters
		if name == "" {
			name, parameters = tool.Name, tool.Parameters
		}
		if strings.TrimSpace(name) == "" {
			return fmt.Errorf("tool %d has no function name", i)
		}
		if _, exists := seen[name]; exists {
			return fmt.Errorf("duplicate function name %q", name)
		}
		seen[name] = struct{}{}
		if p := strings.TrimSpace(string(parameters)); p != "" && p != "null" {
			var object map[string]json.RawMessage
			if err := json.Unmarshal(parameters, &object); err != nil || object == nil {
				return fmt.Errorf("tool %q parameters must be a JSON object", name)
			}
		}
	}
	return nil
}

func (req *recurrentMoECompletionRequest) validateOutputOptions() error {
	var pattern string
	if len(req.ResponseFormat) > 0 && string(req.ResponseFormat) != "null" {
		var format struct {
			Type   string          `json:"type"`
			Schema json.RawMessage `json:"json_schema"`
		}
		if err := recurrentMoEDecodeOptions(req.ResponseFormat, &format); err != nil {
			return fmt.Errorf("invalid response_format: %w", err)
		}
		switch format.Type {
		case "text":
			if len(format.Schema) > 0 {
				return fmt.Errorf("unexpected json_schema in text response_format")
			}
		case "json_schema":
			var def struct {
				Name        string          `json:"name"`
				Description string          `json:"description"`
				Strict      bool            `json:"strict"`
				Schema      json.RawMessage `json:"schema"`
			}
			if err := recurrentMoEDecodeOptions(format.Schema, &def); err != nil || !def.Strict || strings.TrimSpace(def.Name) == "" {
				return fmt.Errorf("response_format requires a named strict json_schema")
			}
			var err error
			pattern, err = recurrentMoESchemaPattern(def.Schema)
			if err != nil {
				return fmt.Errorf("invalid response_format: %w", err)
			}
		default:
			return fmt.Errorf("unsupported response_format type %q", format.Type)
		}
	}
	if len(req.ToolChoice) > 0 && string(req.ToolChoice) != "null" {
		var choice string
		if req.ToolChoice[0] != '{' {
			if err := json.Unmarshal(req.ToolChoice, &choice); err != nil {
				return fmt.Errorf("invalid tool_choice: %w", err)
			}
		}
		switch choice {
		case "none":
			req.Tools = nil
			req.disableToolCalls = true
		case "auto":
		default:
			if pattern != "" {
				return fmt.Errorf("cannot combine tool_choice with a constrained response_format")
			}
			var err error
			pattern, err = req.forcedToolPattern(choice)
			if err != nil {
				return fmt.Errorf("invalid tool_choice: %w", err)
			}
			req.forcedTool = true
		}
	}
	if pattern == "" {
		return nil
	}
	if !req.forcedTool && len(req.Tools) > 0 {
		return fmt.Errorf("constrained response_format is incompatible with tools")
	}
	if req.Temperature != 0 || (req.EnableThinking != nil && *req.EnableThinking) {
		return fmt.Errorf("constrained output requires greedy decoding and thinking off")
	}
	if effort, _ := resolveRecurrentMoEReasoningEffort(*req, len(req.Tools) > 0); effort != "" && effort != "off" {
		return fmt.Errorf("constrained output requires thinking off")
	}
	var err error
	req.grammar, err = newRecurrentMoEGrammar(pattern)
	return err
}

var recurrentMoEFunctionName = regexp.MustCompile(`^[a-zA-Z0-9_-]{1,64}$`)

func (req *recurrentMoECompletionRequest) forcedToolPattern(choice string) (string, error) {
	var named string
	if choice != "required" {
		var tc struct {
			Type     string `json:"type"`
			Function struct {
				Name string `json:"name"`
			} `json:"function"`
		}
		if err := recurrentMoEDecodeOptions(req.ToolChoice, &tc); err != nil || tc.Type != "function" || tc.Function.Name == "" {
			return "", fmt.Errorf("expected required or a named function")
		}
		named = tc.Function.Name
	}
	if len(req.Tools) == 0 || len(req.Tools) > 32 {
		return "", fmt.Errorf("expected 1 to 32 tools")
	}
	seen := make(map[string]bool)
	var patterns []string
	total := 0
	for _, raw := range req.Tools {
		var tool struct {
			Type     string `json:"type"`
			Function struct {
				Name        string          `json:"name"`
				Description string          `json:"description"`
				Strict      bool            `json:"strict"`
				Parameters  json.RawMessage `json:"parameters"`
			} `json:"function"`
		}
		if err := recurrentMoEDecodeOptions(raw, &tool); err != nil {
			return "", err
		}
		name := tool.Function.Name
		if tool.Type != "function" || !recurrentMoEFunctionName.MatchString(name) || seen[name] {
			return "", fmt.Errorf("invalid or duplicate function %q", name)
		}
		seen[name] = true
		args, err := recurrentMoESchemaPattern(tool.Function.Parameters)
		if err != nil {
			return "", err
		}
		if named != "" && name != named {
			continue
		}
		part := regexp.QuoteMeta(`{"name":"`+name+`","arguments":`) + args + `[}]`
		total += len(part) + 1
		if total > maxRecurrentMoEPatternBytes {
			return "", fmt.Errorf("tool grammar too large")
		}
		patterns = append(patterns, part)
	}
	if len(patterns) == 0 {
		return "", fmt.Errorf("undeclared tool %q", named)
	}
	return strings.Join(patterns, "|"), nil
}

func moeSchemaInstruction(format json.RawMessage) string {
	return "Return only compact JSON matching this response format. Use sorted property names. " + string(format)
}

// Keep structured output out of the free-text reasoning and XML parsers.
func (req *recurrentMoECompletionRequest) constrainChat() {
	directive := moeSchemaInstruction(req.ResponseFormat)
	if req.forcedTool {
		tools, _ := json.Marshal(req.Tools)
		directive = `Select exactly one function and output only {"name":"FUNCTION","arguments":{...}} with sorted argument keys. Tool choice: ` + string(req.ToolChoice) + " Functions: " + string(tools)
		req.Tools = nil
	}
	text, _ := json.Marshal(directive)
	req.Messages = append([]recurrentMoEChatMessage{{Role: "system", Content: text}}, req.Messages...)
	req.ReasoningEffort = "off"
}

func recurrentMoEForcedCall(text, id string) (recurrentMoEToolCall, error) {
	var value struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	}
	if err := json.Unmarshal([]byte(text), &value); err != nil {
		return recurrentMoEToolCall{}, err
	}
	return recurrentMoEToolCall{ID: "call_" + id, Type: "function", Function: recurrentMoEToolCallFunction{Name: value.Name, Arguments: string(value.Arguments)}}, nil
}
