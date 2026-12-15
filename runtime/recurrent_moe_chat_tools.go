package eosruntime

import (
	"encoding/json"
	"fmt"
	"sort"
	"strconv"
	"strings"
)

// recurrentMoEChatMessage supports standard OpenAI chat messages including string or
// multimodal content arrays, assistant tool_calls, reasoning_content, and tool
// result messages.
type recurrentMoEChatMessage struct {
	Role             string          `json:"role"`
	Content          json.RawMessage `json:"content,omitempty"`
	ReasoningContent string          `json:"reasoning_content,omitempty"`
	Reasoning        string          `json:"reasoning,omitempty"`
	Name             string          `json:"name,omitempty"`
	ToolCallID       string          `json:"tool_call_id,omitempty"`
	ToolCalls        []recurrentMoEToolCall `json:"tool_calls,omitempty"`
}

type recurrentMoEToolCall struct {
	Index    *int                  `json:"index,omitempty"`
	ID       string                `json:"id,omitempty"`
	Type     string                `json:"type,omitempty"`
	Function recurrentMoEToolCallFunction `json:"function"`
}

type recurrentMoEToolCallFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type recurrentMoEToolSchema map[string]map[string]string // funcName -> paramName -> json schema type

func extractRecurrentMoEMessageText(raw json.RawMessage) string {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" {
		return ""
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s
	}
	var parts []json.RawMessage
	if err := json.Unmarshal(raw, &parts); err == nil {
		var b strings.Builder
		for _, part := range parts {
			var ps string
			if err := json.Unmarshal(part, &ps); err == nil {
				b.WriteString(ps)
				continue
			}
			var obj struct {
				Type string `json:"type"`
				Text string `json:"text"`
			}
			if err := json.Unmarshal(part, &obj); err == nil && (obj.Type == "" || obj.Type == "text") {
				b.WriteString(obj.Text)
			}
		}
		return b.String()
	}
	return trimmed
}

func parseRecurrentMoEToolSchemas(tools []json.RawMessage) recurrentMoEToolSchema {
	if len(tools) == 0 {
		return nil
	}
	out := make(recurrentMoEToolSchema, len(tools))
	for _, raw := range tools {
		var wrapper struct {
			Type     string `json:"type"`
			Function struct {
				Name       string `json:"name"`
				Parameters struct {
					Properties map[string]struct {
						Type string `json:"type"`
					} `json:"properties"`
				} `json:"parameters"`
			} `json:"function"`
			Name       string `json:"name"`
			Parameters struct {
				Properties map[string]struct {
					Type string `json:"type"`
				} `json:"properties"`
			} `json:"parameters"`
		}
		if err := json.Unmarshal(raw, &wrapper); err != nil {
			continue
		}
		name := wrapper.Function.Name
		props := wrapper.Function.Parameters.Properties
		if name == "" {
			name = wrapper.Name
			props = wrapper.Parameters.Properties
		}
		if name == "" {
			continue
		}
		pm := make(map[string]string, len(props))
		for k, v := range props {
			pm[k] = strings.ToLower(strings.TrimSpace(v.Type))
		}
		out[name] = pm
	}
	return out
}

func normalizeRecurrentMoEToolJSON(raw json.RawMessage) string {
	var obj map[string]any
	if err := json.Unmarshal(raw, &obj); err != nil {
		return strings.TrimSpace(string(raw))
	}
	if _, hasFn := obj["function"]; !hasFn {
		obj = map[string]any{"type": "function", "function": obj}
	} else if t, _ := obj["type"].(string); t != "function" {
		obj = map[string]any{"type": "function", "function": obj["function"]}
	}
	b, err := json.Marshal(obj)
	if err != nil {
		return strings.TrimSpace(string(raw))
	}
	return string(b)
}

func resolveRecurrentMoEReasoningEffort(req recurrentMoECompletionRequest, hasTools bool) (effort string, useRichTemplate bool) {
	hasRichMsg := false
	for _, m := range req.Messages {
		if m.Role == "tool" || len(m.ToolCalls) > 0 || m.ReasoningContent != "" || m.Reasoning != "" {
			hasRichMsg = true
			break
		}
	}
	eff := strings.ToLower(strings.TrimSpace(req.ReasoningEffort))
	switch eff {
	case "xhigh", "high", "low", "off":
		return eff, true
	case "none", "minimal":
		return "off", true
	case "medium":
		return "high", true
	}
	if req.EnableThinking != nil {
		if !*req.EnableThinking {
			return "off", true
		}
		return "high", true
	}
	if hasTools || hasRichMsg {
		return "off", true
	}
	return "", false
}

// formatRecurrentMoEChatPrompt formats chat messages using RecurrentMoE's native chat template
// (including <tools>, <tool_call><function=...><parameter=...>, <|im_start|>tool,
// and <think> prefill when tools or reasoning_effort are active).
func formatRecurrentMoEChatPrompt(req recurrentMoECompletionRequest) (prompt string, prefilledThink bool) {
	effort, rich := resolveRecurrentMoEReasoningEffort(req, len(req.Tools) > 0)
	if !rich {
		legacy := make([]chatCompletionMessage, len(req.Messages))
		for i, m := range req.Messages {
			legacy[i] = chatCompletionMessage{Role: m.Role, Content: extractRecurrentMoEMessageText(m.Content)}
		}
		return formatChatPrompt(legacy), false
	}

	var b strings.Builder
	b.WriteString("<|im_start|>system\nReasoning effort is set to ")
	b.WriteString(effort)
	b.WriteByte('.')
	if len(req.Tools) > 0 {
		b.WriteString("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
		for _, tool := range req.Tools {
			b.WriteString(normalizeRecurrentMoEToolJSON(tool))
			b.WriteByte('\n')
		}
		b.WriteString("</tools>\n\nIf you choose to call a function, use exactly this format:\n")
		b.WriteString("<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>")
	}
	b.WriteString("<|im_end|>\n")

	for _, m := range req.Messages {
		role := strings.TrimSpace(m.Role)
		if role == "" {
			role = "user"
		}
		if role == "developer" {
			role = "system"
		}
		text := extractRecurrentMoEMessageText(m.Content)
		switch role {
		case "system", "user":
			b.WriteString("<|im_start|>")
			b.WriteString(role)
			b.WriteByte('\n')
			b.WriteString(text)
			b.WriteString("<|im_end|>\n")
		case "assistant":
			reasoning := strings.TrimSpace(m.ReasoningContent)
			if reasoning == "" {
				reasoning = strings.TrimSpace(m.Reasoning)
			}
			b.WriteString("<|im_start|>assistant\n<think>")
			if effort != "off" || reasoning != "" {
				b.WriteString(reasoning)
			}
			b.WriteString("</think>")
			b.WriteString(strings.TrimSpace(text))
			for _, tc := range m.ToolCalls {
				renderRecurrentMoEToolCallXML(&b, tc)
			}
			b.WriteString("<|im_end|>\n")
		case "tool":
			b.WriteString("<|im_start|>tool\n")
			b.WriteString(text)
			b.WriteString("\n<|im_end|>\n")
		default:
			b.WriteString("<|im_start|>")
			b.WriteString(role)
			b.WriteByte('\n')
			b.WriteString(text)
			b.WriteString("<|im_end|>\n")
		}
	}

	b.WriteString("<|im_start|>assistant\n<think>")
	if effort == "off" {
		b.WriteString("</think>")
		return b.String(), false
	}
	return b.String(), true
}

func renderRecurrentMoEToolCallXML(b *strings.Builder, tc recurrentMoEToolCall) {
	b.WriteString("<tool_call>\n<function=")
	b.WriteString(tc.Function.Name)
	b.WriteString(">\n")
	var args map[string]any
	if err := json.Unmarshal([]byte(tc.Function.Arguments), &args); err == nil && len(args) > 0 {
		keys := make([]string, 0, len(args))
		for k := range args {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			b.WriteString("<parameter=")
			b.WriteString(k)
			b.WriteString(">\n")
			switch v := args[k].(type) {
			case string:
				b.WriteString(v)
			default:
				if encoded, err := json.Marshal(v); err == nil {
					b.Write(encoded)
				} else {
					b.WriteString(fmt.Sprint(v))
				}
			}
			b.WriteString("\n</parameter>\n")
		}
	}
	b.WriteString("</function>\n</tool_call>")
}

func coerceRecurrentMoEParamValue(val, schemaType string) any {
	trimmed := strings.TrimSpace(val)
	switch schemaType {
	case "string":
		return val
	case "integer":
		if n, err := strconv.ParseInt(trimmed, 10, 64); err == nil {
			return n
		}
	case "number":
		if f, err := strconv.ParseFloat(trimmed, 64); err == nil {
			return f
		}
	case "boolean":
		if b, err := strconv.ParseBool(trimmed); err == nil {
			return b
		}
	case "array", "object":
		var parsed any
		if err := json.Unmarshal([]byte(trimmed), &parsed); err == nil {
			return parsed
		}
	default:
		if trimmed == "true" || trimmed == "false" {
			return trimmed == "true"
		}
		if (strings.HasPrefix(trimmed, "{") && strings.HasSuffix(trimmed, "}")) ||
			(strings.HasPrefix(trimmed, "[") && strings.HasSuffix(trimmed, "]")) {
			var parsed any
			if err := json.Unmarshal([]byte(trimmed), &parsed); err == nil {
				return parsed
			}
		}
	}
	return val
}

// parseRecurrentMoEToolCallBlock parses the inner text of <tool_call>...</tool_call>
// (supporting both RecurrentMoE's native <function=NAME><parameter=K>V</parameter></function>
// XML format and JSON fallback).
func parseRecurrentMoEToolCallBlock(block string, schemas recurrentMoEToolSchema, callIndex int, idPrefix string) (recurrentMoEToolCall, bool) {
	body := strings.TrimSpace(block)
	if body == "" {
		return recurrentMoEToolCall{}, false
	}
	idx := callIndex
	callID := fmt.Sprintf("call_%s_%d", idPrefix, callIndex)

	// 1. Native RecurrentMoE XML: <function=name> ... <parameter=k>v</parameter> ... </function>
	if fnStart := strings.Index(body, "<function="); fnStart >= 0 {
		rest := body[fnStart+len("<function="):]
		fnEnd := strings.IndexByte(rest, '>')
		if fnEnd <= 0 {
			return recurrentMoEToolCall{}, false
		}
		fnName := strings.TrimSpace(rest[:fnEnd])
		paramArea := rest[fnEnd+1:]
		if closeIdx := strings.LastIndex(paramArea, "</function>"); closeIdx >= 0 {
			paramArea = paramArea[:closeIdx]
		}
		args := make(map[string]any)
		paramTypes := schemas[fnName]
		for {
			pStart := strings.Index(paramArea, "<parameter=")
			if pStart < 0 {
				break
			}
			pRest := paramArea[pStart+len("<parameter="):]
			pNameEnd := strings.IndexByte(pRest, '>')
			if pNameEnd <= 0 {
				break
			}
			pName := strings.TrimSpace(pRest[:pNameEnd])
			vRest := pRest[pNameEnd+1:]
			pClose := strings.Index(vRest, "</parameter>")
			var rawVal string
			if pClose >= 0 {
				rawVal = vRest[:pClose]
				paramArea = vRest[pClose+len("</parameter>"):]
			} else {
				rawVal = vRest
				paramArea = ""
			}
			// Trim exactly one leading and one trailing newline added by the template format.
			rawVal = strings.TrimPrefix(rawVal, "\r\n")
			rawVal = strings.TrimPrefix(rawVal, "\n")
			rawVal = strings.TrimSuffix(rawVal, "\r\n")
			rawVal = strings.TrimSuffix(rawVal, "\n")
			args[pName] = coerceRecurrentMoEParamValue(rawVal, paramTypes[pName])
		}
		encoded, err := json.Marshal(args)
		if err != nil {
			encoded = []byte("{}")
		}
		return recurrentMoEToolCall{
			Index:    &idx,
			ID:       callID,
			Type:     "function",
			Function: recurrentMoEToolCallFunction{Name: fnName, Arguments: string(encoded)},
		}, true
	}

	// 2. JSON fallback: {"name": "...", "arguments": {...}}
	var jcall struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	}
	if err := json.Unmarshal([]byte(body), &jcall); err == nil && strings.TrimSpace(jcall.Name) != "" {
		argStr := strings.TrimSpace(string(jcall.Arguments))
		if argStr == "" || argStr == "null" {
			argStr = "{}"
		} else {
			var asStr string
			if err := json.Unmarshal(jcall.Arguments, &asStr); err == nil {
				argStr = asStr
			}
		}
		return recurrentMoEToolCall{
			Index:    &idx,
			ID:       callID,
			Type:     "function",
			Function: recurrentMoEToolCallFunction{Name: strings.TrimSpace(jcall.Name), Arguments: argStr},
		}, true
	}
	return recurrentMoEToolCall{}, false
}

// recurrentMoEStreamParser incrementally splits RecurrentMoE's raw generated text into
// OpenAI reasoning_content, visible content, and structured tool_calls.
type recurrentMoEStreamParser struct {
	disableToolCalls bool
	schemas          recurrentMoEToolSchema
	idPrefix         string
	inThink          bool
	inToolCall       bool
	buf              string
	toolBuf          strings.Builder
	toolCalls        []recurrentMoEToolCall
	trimmedLead      bool
	onReasoning      func(string) error
	onContent        func(string) error
	onToolCall       func(recurrentMoEToolCall) error
}

func newRecurrentMoEStreamParser(prefilledThink bool, schemas recurrentMoEToolSchema, idPrefix string,
	onReasoning, onContent func(string) error, onToolCall func(recurrentMoEToolCall) error) *recurrentMoEStreamParser {
	return &recurrentMoEStreamParser{
		schemas:     schemas,
		idPrefix:    idPrefix,
		inThink:     prefilledThink,
		onReasoning: onReasoning,
		onContent:   onContent,
		onToolCall:  onToolCall,
	}
}

func partialTagSuffixLen(s string, tags ...string) int {
	maxHold := 0
	for _, tag := range tags {
		limit := min(len(s), len(tag)-1)
		for k := limit; k >= 1; k-- {
			if strings.HasSuffix(s, tag[:k]) {
				if k > maxHold {
					maxHold = k
				}
				break
			}
		}
	}
	return maxHold
}

func (p *recurrentMoEStreamParser) Feed(chunk string) error {
	p.buf += chunk
	return p.drain(false)
}

func (p *recurrentMoEStreamParser) Flush() error {
	return p.drain(true)
}

func (p *recurrentMoEStreamParser) drain(eof bool) error {
	for len(p.buf) > 0 {
		if p.inThink {
			if idx := strings.Index(p.buf, "</think>"); idx >= 0 {
				if idx > 0 && p.onReasoning != nil {
					if err := p.onReasoning(p.buf[:idx]); err != nil {
						return err
					}
				}
				p.buf = p.buf[idx+len("</think>"):]
				p.inThink = false
				continue
			}
			hold := 0
			if !eof {
				hold = partialTagSuffixLen(p.buf, "</think>")
			}
			emitLen := len(p.buf) - hold
			if emitLen <= 0 {
				return nil
			}
			if p.onReasoning != nil {
				if err := p.onReasoning(p.buf[:emitLen]); err != nil {
					return err
				}
			}
			p.buf = p.buf[emitLen:]
			continue
		}

		if p.inToolCall {
			if idx := strings.Index(p.buf, "</tool_call>"); idx >= 0 {
				p.toolBuf.WriteString(p.buf[:idx])
				p.buf = p.buf[idx+len("</tool_call>"):]
				p.inToolCall = false
				block := p.toolBuf.String()
				p.toolBuf.Reset()
				if tc, ok := parseRecurrentMoEToolCallBlock(block, p.schemas, len(p.toolCalls), p.idPrefix); ok {
					p.toolCalls = append(p.toolCalls, tc)
					if p.onToolCall != nil {
						if err := p.onToolCall(tc); err != nil {
							return err
						}
					}
				}
				continue
			}
			hold := 0
			if !eof {
				hold = partialTagSuffixLen(p.buf, "</tool_call>")
			}
			emitLen := len(p.buf) - hold
			if emitLen <= 0 {
				return nil
			}
			p.toolBuf.WriteString(p.buf[:emitLen])
			p.buf = p.buf[emitLen:]
			continue
		}

		// Normal content state: watch for <think> or <tool_call>.
		idxThink := strings.Index(p.buf, "<think>")
		idxTool := -1
		if !p.disableToolCalls {
			idxTool = strings.Index(p.buf, "<tool_call>")
		}
		nextIdx := -1
		nextKind := 0
		if idxThink >= 0 {
			nextIdx, nextKind = idxThink, 1
		}
		if idxTool >= 0 && (nextIdx < 0 || idxTool < nextIdx) {
			nextIdx, nextKind = idxTool, 2
		}
		if nextIdx >= 0 {
			if nextIdx > 0 {
				if err := p.emitContent(p.buf[:nextIdx]); err != nil {
					return err
				}
			}
			if nextKind == 1 {
				p.buf = p.buf[nextIdx+len("<think>"):]
				p.inThink = true
			} else {
				p.buf = p.buf[nextIdx+len("<tool_call>"):]
				p.inToolCall = true
			}
			continue
		}
		hold := 0
		if !eof {
			if p.disableToolCalls {
				hold = partialTagSuffixLen(p.buf, "<think>")
			} else {
				hold = partialTagSuffixLen(p.buf, "<think>", "<tool_call>")
			}
		}
		emitLen := len(p.buf) - hold
		if emitLen <= 0 {
			return nil
		}
		if err := p.emitContent(p.buf[:emitLen]); err != nil {
			return err
		}
		p.buf = p.buf[emitLen:]
	}
	if eof && p.inToolCall && p.toolBuf.Len() > 0 {
		block := p.toolBuf.String()
		p.toolBuf.Reset()
		p.inToolCall = false
		if tc, ok := parseRecurrentMoEToolCallBlock(block, p.schemas, len(p.toolCalls), p.idPrefix); ok {
			p.toolCalls = append(p.toolCalls, tc)
			if p.onToolCall != nil {
				if err := p.onToolCall(tc); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

func (p *recurrentMoEStreamParser) emitContent(s string) error {
	if !p.trimmedLead {
		s = strings.TrimLeft(s, "\r\n")
		if s == "" {
			return nil
		}
		p.trimmedLead = true
	}
	if p.onContent != nil {
		return p.onContent(s)
	}
	return nil
}

type recurrentMoEParsedAssistant struct {
	Reasoning string
	Content   string
	ToolCalls []recurrentMoEToolCall
}

func parseRecurrentMoEAssistantOutput(raw string, prefilledThink bool, schemas recurrentMoEToolSchema, idPrefix string) recurrentMoEParsedAssistant {
	return parseRecurrentMoEAssistantOutputWithOptions(raw, prefilledThink, schemas, idPrefix, false)
}

func parseRecurrentMoEAssistantOutputWithOptions(raw string, prefilledThink bool, schemas recurrentMoEToolSchema, idPrefix string, disableToolCalls bool) recurrentMoEParsedAssistant {
	var rBuf, cBuf strings.Builder
	p := newRecurrentMoEStreamParser(prefilledThink, schemas, idPrefix,
		func(s string) error { rBuf.WriteString(s); return nil },
		func(s string) error { cBuf.WriteString(s); return nil },
		nil,
	)
	p.disableToolCalls = disableToolCalls
	_ = p.Feed(raw)
	_ = p.Flush()
	return recurrentMoEParsedAssistant{
		Reasoning: strings.TrimSpace(rBuf.String()),
		Content:   strings.TrimSpace(cBuf.String()),
		ToolCalls: p.toolCalls,
	}
}
