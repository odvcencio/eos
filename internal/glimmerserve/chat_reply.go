package glimmerserve

import (
	"bytes"
	"encoding/json"
	"fmt"
	"html"
	"regexp"
	"sort"
	"strings"
	"unicode/utf8"
)

const (
	glimmerStart   = 200022
	glimmerMessage = 200023
)

// Direct chat starts inside an assistant-to-user message. A message boundary
// ends the answer, even if the model would go on to address another recipient.
var directStops = []int{glimmerEOS, glimmerEOT, glimmerEOM, glimmerStart, glimmerMessage}

// With reasoning enabled, the prompt ends just after "assistant". Only
// publish body tokens after a complete header addressed to the user. Keep
// this decision identical for buffered responses and streaming callbacks.
type chatReply struct {
	raw, routed, visible bool
	inHeader             bool
	prefix               string
	header               []int32
	decode               func([]int32) string
}

// NewChatReply constructs a streaming/buffered recipient filter for Muse Glimmer CLI output.
func NewChatReply(chat bool, effort string, decode func([]int32) string) ChatReply {
	return newChatReply(chat, effort, decode)
}

// ChatReply is the exported alias of chatReply for CLI callers.
type ChatReply = chatReply

func (r ChatReply) Stops() []int              { return r.stops() }
func (r *ChatReply) Accept(id int) bool       { return r.accept(id) }
func (r ChatReply) Content(ids []int) []int32 { return r.content(ids) }
func (r ChatReply) Routed() bool              { return r.routed }

func newChatReply(chat bool, effort string, decode func([]int32) string) chatReply {
	_, routed := reasoningStrength(effort)
	routed = chat && routed
	return chatReply{raw: !chat, routed: routed, visible: !routed, inHeader: routed, prefix: "assistant", decode: decode}
}

func (r chatReply) stops() []int {
	if r.routed || r.raw {
		return glimmerStopIDs
	}
	return directStops
}

func (r *chatReply) accept(id int) bool {
	if id == glimmerEOS || id == glimmerEOT {
		r.visible, r.inHeader = false, false
		return false
	}
	if r.raw {
		return r.visible
	}
	switch id {
	case glimmerStart:
		r.visible, r.inHeader = false, r.routed
		r.prefix, r.header = "", nil
	case glimmerEOM:
		r.visible, r.inHeader = false, false
	case glimmerMessage:
		r.visible = r.inHeader && strings.TrimSpace(r.prefix+r.decode(r.header)) == "assistant to=user"
		r.inHeader = false
	default:
		if r.inHeader {
			if len(r.header) >= 32 {
				r.inHeader = false
			} else {
				r.header = append(r.header, int32(id))
			}
		}
		return r.visible
	}
	return false
}

func (r chatReply) content(ids []int) []int32 {
	var out []int32
	for _, id := range ids {
		if r.accept(id) {
			out = append(out, int32(id))
		}
	}
	return out
}

// Mirror the checkpoint template's escaping of caller-supplied content.
var chatEscape = strings.NewReplacer("<|", "< |", "<image>", "< image>", "<video>", "< video>")
var roleEscape = strings.NewReplacer("\r", " ", "\n", " ")
var attrEscape = strings.NewReplacer(
	"&", "&amp;",
	"\"", "&quot;",
	"'", "&#39;",
	"<", "&lt;",
	">", "&gt;",
)
var effortToStrength = strings.NewReplacer(
	"Reasoning effort", "Reasoning strength",
	"Reasoning Effort", "Reasoning Strength",
	"reasoning effort", "reasoning strength",
	"REASONING EFFORT", "REASONING STRENGTH",
)

func escAttr(v string) string {
	return attrEscape.Replace(roleEscape.Replace(chatEscape.Replace(v)))
}

// OpenAI tool/schema wire types.
type openAIToolFunction struct {
	Name         string          `json:"name"`
	Description  string          `json:"description,omitempty"`
	Parameters   json.RawMessage `json:"parameters,omitempty"`
	DeferLoading *bool           `json:"defer_loading,omitempty"`
}

type openAITool struct {
	Type         string             `json:"type,omitempty"`
	Name         string             `json:"name,omitempty"`
	Description  string             `json:"description,omitempty"`
	DeferLoading *bool              `json:"defer_loading,omitempty"`
	Function     openAIToolFunction `json:"function,omitempty"`
	Tools        []openAITool       `json:"tools,omitempty"`
}

type openAIToolCall struct {
	Index    *int                   `json:"index,omitempty"`
	ID       string                 `json:"id"`
	Type     string                 `json:"type"`
	Function openAIToolCallFunction `json:"function"`
}

type openAIToolCallFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type openAIResponseFormat struct {
	Type       string `json:"type"`
	JSONSchema *struct {
		Name   string          `json:"name,omitempty"`
		Schema json.RawMessage `json:"schema,omitempty"`
	} `json:"json_schema,omitempty"`
}

func (t openAITool) resolvedFunction() openAIToolFunction {
	if t.Function.Name != "" {
		return t.Function
	}
	return openAIToolFunction{Name: t.Name, Description: t.Description, DeferLoading: t.DeferLoading}
}

// toolSchemas maps tool name -> parameter name -> JSON schema type string (e.g. "string", "array", "boolean", "integer", "number", "object").
type toolSchemas map[string]map[string]string

func buildToolSchemas(tools []openAITool) toolSchemas {
	out := make(toolSchemas)
	addFn := func(name string, rawParams json.RawMessage) {
		if name == "" || len(rawParams) == 0 {
			return
		}
		var schema struct {
			Properties map[string]struct {
				Type json.RawMessage `json:"type"`
			} `json:"properties"`
		}
		if err := json.Unmarshal(rawParams, &schema); err != nil {
			return
		}
		props := make(map[string]string, len(schema.Properties))
		for k, v := range schema.Properties {
			props[k] = firstJSONSchemaType(v.Type)
		}
		out[name] = props
	}
	for _, tool := range tools {
		if tool.Type == "namespace" && tool.Name != "" {
			for _, m := range tool.Tools {
				mfn := m.resolvedFunction()
				addFn(tool.Name+"."+mfn.Name, mfn.Parameters)
			}
			continue
		}
		fn := tool.resolvedFunction()
		addFn(fn.Name, fn.Parameters)
	}
	return out
}

func firstJSONSchemaType(raw json.RawMessage) string {
	if len(raw) == 0 {
		return ""
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s
	}
	var arr []string
	if err := json.Unmarshal(raw, &arr); err == nil {
		for _, t := range arr {
			if t != "null" && t != "" {
				return t
			}
		}
	}
	return ""
}

// renderJSONCompactNoEscape encodes v without escaping <, >, & (matching Python json.dumps default for templates).
func renderJSONCompactNoEscape(v any) string {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(v)
	return strings.TrimSuffix(buf.String(), "\n")
}

func formatSchemaForTemplate(raw json.RawMessage) string {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) || bytes.Equal(trimmed, []byte("{}")) {
		return `{"type": "object", "properties": {}, "additionalProperties": false}`
	}
	var m map[string]any
	if err := json.Unmarshal(trimmed, &m); err != nil {
		return string(trimmed)
	}
	if len(m) == 0 {
		return `{"type": "object", "properties": {}, "additionalProperties": false}`
	}
	if _, has := m["additionalProperties"]; !has {
		m["additionalProperties"] = false
	}
	return renderJSONCompactNoEscape(m)
}

func renderToolDefs(tools []openAITool) string {
	var b strings.Builder
	b.WriteString("In this environment you have access to a set of tools you can use to answer the user's question.\n\n")
	b.WriteString("You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n")
	b.WriteString("<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n")
	b.WriteString("String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n")
	b.WriteString("Here are the functions available in JSONSchema format:\n")

	var meta, fns strings.Builder
	loose := false
	writeFnLine := func(name string, fn openAIToolFunction, deferred bool) {
		desc := fn.Description
		if deferred {
			desc = strings.TrimSpace(desc) + " [deferred: use tool_search to load full schema]"
			fns.WriteString("\n{\"name\": ")
			fns.WriteString(chatEscape.Replace(renderJSONCompactNoEscape(name)))
			fns.WriteString(", \"description\": ")
			fns.WriteString(chatEscape.Replace(renderJSONCompactNoEscape(desc)))
			fns.WriteString(", \"defer_loading\": true}")
			return
		}
		p := formatSchemaForTemplate(fn.Parameters)
		fns.WriteString("\n{\"name\": ")
		fns.WriteString(chatEscape.Replace(renderJSONCompactNoEscape(name)))
		fns.WriteString(", \"description\": ")
		fns.WriteString(chatEscape.Replace(renderJSONCompactNoEscape(desc)))
		fns.WriteString(", \"parameters\": ")
		fns.WriteString(chatEscape.Replace(p))
		fns.WriteString("}")
	}

	for _, tool := range tools {
		if tool.Type == "namespace" && tool.Name != "" {
			nsDeferred := tool.DeferLoading != nil && *tool.DeferLoading
			nsDesc := tool.Description
			if nsDeferred {
				if nsDesc != "" {
					nsDesc += " "
				}
				nsDesc += "[deferred: use tool_search to discover functions]"
			}
			meta.WriteString("\n{\"name\": ")
			meta.WriteString(chatEscape.Replace(renderJSONCompactNoEscape(tool.Name)))
			meta.WriteString(", \"description\": ")
			meta.WriteString(chatEscape.Replace(renderJSONCompactNoEscape(nsDesc)))
			if nsDeferred {
				meta.WriteString(", \"has_deferred_functions\": true}")
			} else {
				meta.WriteString("}")
			}
			flagsT, flagsF := false, false
			for _, m := range tool.Tools {
				mfn := m.resolvedFunction()
				isFalse := mfn.DeferLoading != nil && !*mfn.DeferLoading
				flagsT = flagsT || !isFalse
				flagsF = flagsF || isFalse
			}
			for _, m := range tool.Tools {
				mfn := m.resolvedFunction()
				isFalse := mfn.DeferLoading != nil && !*mfn.DeferLoading
				isTrue := mfn.DeferLoading != nil && *mfn.DeferLoading
				eager := flagsT && flagsF && isFalse
				if !nsDeferred || eager {
					def := isTrue
					if nsDeferred {
						def = !eager
					}
					writeFnLine(tool.Name+"."+mfn.Name, mfn, def)
				}
			}
			continue
		}
		fn := tool.resolvedFunction()
		if !loose {
			meta.WriteString("\n{\"name\": \"\", \"description\": \"\"}")
			loose = true
		}
		writeFnLine(fn.Name, fn, fn.DeferLoading != nil && *fn.DeferLoading)
	}

	b.WriteString("// Tool metadata")
	b.WriteString(meta.String())
	b.WriteString("\n// Function schemas")
	b.WriteString(fns.String())
	b.WriteString("\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n")
	b.WriteString("(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n")
	b.WriteString("to=example_tool_name_1.example_function_name_1\n\n")
	b.WriteString("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n")
	b.WriteString("<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n")
	b.WriteString("</atem:invoke>\n</atem:function_calls>\n\n")
	b.WriteString("to=example_tool_name_2.example_function_name_2\n\n")
	b.WriteString("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n")
	b.WriteString("<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n")
	b.WriteString("<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n")
	b.WriteString("</atem:invoke>\n</atem:function_calls>\n\n")
	b.WriteString("Tool Use Constraints:\n")
	b.WriteString("You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.")
	return b.String()
}

func renderValidRecipients(tools []openAITool) string {
	var b strings.Builder
	recipients := []string{`"self"`, `"commentary"`}
	b.WriteString("Use the appropriate recipient for each message:\n\n")
	b.WriteString("- \"self\": private reasoning and tool planning.\n")
	b.WriteString("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n")
	if len(tools) > 0 {
		var first string
		seen := map[string]bool{}
		var names []string
		for _, tool := range tools {
			if tool.Type == "namespace" && tool.Name != "" {
				n := tool.Name + ".*"
				if !seen[n] {
					seen[n] = true
					names = append(names, n)
				}
			} else if first == "" {
				fn := tool.resolvedFunction()
				if fn.Name != "" {
					first = fn.Name
					n := "[func_name] (e.g., " + first + ")"
					if !seen[n] {
						seen[n] = true
						names = append(names, n)
					}
				}
			}
		}
		sort.Strings(names)
		for _, n := range names {
			recipients = append(recipients, `"`+roleEscape.Replace(chatEscape.Replace(n))+`"`)
		}
		b.WriteString("- \"tool\" or \"[tool name]\": the name of the tool to call.\n")
	}
	recipients = append(recipients, `"user"`)
	b.WriteString("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n")
	b.WriteString("\n# Valid recipients: ")
	b.WriteString(strings.Join(recipients, ", "))
	b.WriteString(".")
	return b.String()
}

func renderATEMToolCall(tc openAIToolCall) string {
	var args map[string]any
	if err := json.Unmarshal([]byte(tc.Function.Arguments), &args); err != nil {
		args = nil
	}
	var b strings.Builder
	b.WriteString("<atem:function_calls>\n<atem:invoke name=\"")
	b.WriteString(escAttr(tc.Function.Name))
	b.WriteString("\">\n")
	if len(args) > 0 {
		keys := make([]string, 0, len(args))
		for k := range args {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			v := args[k]
			b.WriteString("<atem:parameter name=\"")
			b.WriteString(escAttr(k))
			b.WriteString("\">")
			switch tv := v.(type) {
			case nil:
				b.WriteString("null")
			case bool:
				if tv {
					b.WriteString("true")
				} else {
					b.WriteString("false")
				}
			case string:
				b.WriteString(chatEscape.Replace(tv))
			case map[string]any, []any:
				b.WriteString(chatEscape.Replace(renderJSONCompactNoEscape(tv)))
			default:
				b.WriteString(chatEscape.Replace(renderJSONCompactNoEscape(tv)))
			}
			b.WriteString("</atem:parameter>\n")
		}
	}
	b.WriteString("</atem:invoke>\n</atem:function_calls>")
	return b.String()
}

// toolChoiceSpec summarizes OpenAI's tool_choice parameter.
type toolChoiceSpec struct {
	mode       string // "", "auto", "none", "required", "function"
	forcedName string
}

func parseToolChoice(raw json.RawMessage, tools []openAITool) (toolChoiceSpec, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return toolChoiceSpec{mode: "auto"}, nil
	}
	var s string
	if err := json.Unmarshal(trimmed, &s); err == nil {
		s = strings.ToLower(strings.TrimSpace(s))
		switch s {
		case "", "auto":
			return toolChoiceSpec{mode: "auto"}, nil
		case "none":
			return toolChoiceSpec{mode: "none"}, nil
		case "required":
			if len(tools) == 1 && tools[0].Type != "namespace" {
				if fn := tools[0].resolvedFunction(); fn.Name != "" {
					return toolChoiceSpec{mode: "function", forcedName: fn.Name}, nil
				}
			}
			return toolChoiceSpec{mode: "required"}, nil
		default:
			return toolChoiceSpec{}, fmt.Errorf("unsupported tool_choice %q", s)
		}
	}
	var obj struct {
		Type     string `json:"type"`
		Function struct {
			Name string `json:"name"`
		} `json:"function"`
		Name string `json:"name"`
	}
	if err := json.Unmarshal(trimmed, &obj); err != nil {
		return toolChoiceSpec{}, fmt.Errorf("invalid tool_choice: %w", err)
	}
	name := strings.TrimSpace(obj.Function.Name)
	if name == "" {
		name = strings.TrimSpace(obj.Name)
	}
	if name == "" {
		return toolChoiceSpec{}, fmt.Errorf("tool_choice function object missing name")
	}
	return toolChoiceSpec{mode: "function", forcedName: name}, nil
}

// chatChannel identifies which Glimmer message recipient is currently active.
type chatChannel int

const (
	channelNone chatChannel = iota
	channelSelf
	channelCommentary
	channelUser
	channelTool
)

// streamEvent is a single OpenAI delta emitted by glimmerStreamRouter.
type streamEvent struct {
	reasoning string
	content   string
	toolCall  *openAIToolCall
}

// glimmerStreamRouter routes Glimmer special-token message streams into OpenAI
// reasoning_content, content, and <atem:function_calls> tool_calls with
// incremental rune-safe UTF-8 decoding and stop-sequence truncation.
type glimmerStreamRouter struct {
	raw            bool
	routed         bool
	quietReasoning bool
	hasTools       bool
	schemas       toolSchemas
	decode        func([]int32) string
	stopStrings   []string
	maxStopLen    int
	stopTriggered bool

	inHeader      bool
	headerPrefix  string
	headerIDs     []int32
	channel       chatChannel
	toolRecipient string

	segIDs     []int32
	segEmitted int
	toolBuf    strings.Builder

	// Pending visible content tail held back briefly for stop-sequence or
	// fallback <atem:function_calls> detection during streaming.
	pendingContent string

	reasoningAll strings.Builder
	contentAll   strings.Builder
	toolCalls    []openAIToolCall
}

func newGlimmerStreamRouter(chat bool, effort string, tools []openAITool, tc toolChoiceSpec, decode func([]int32) string, stopStrings []string) *glimmerStreamRouter {
	_, allowReasoning := reasoningStrength(effort)
	hasTools := len(tools) > 0 && tc.mode != "none"
	routed := chat && allowReasoning

	var filteredStops []string
	maxStop := 0
	for _, s := range stopStrings {
		if s == "" {
			continue
		}
		filteredStops = append(filteredStops, s)
		if len(s) > maxStop {
			maxStop = len(s)
		}
	}

	r := &glimmerStreamRouter{
		raw:         !chat,
		routed:      routed,
		hasTools:    hasTools,
		schemas:     buildToolSchemas(tools),
		decode:      decode,
		stopStrings: filteredStops,
		maxStopLen:  maxStop,
	}
	if !chat {
		r.channel = channelUser
		return r
	}
	if allowReasoning {
		r.inHeader = true
		r.headerPrefix = "assistant"
		return r
	}
	if hasTools && tc.forcedName != "" {
		r.channel = channelTool
		r.toolRecipient = tc.forcedName
		r.toolBuf.WriteString("<atem:function_calls>\n<atem:invoke name=\"")
		r.toolBuf.WriteString(escAttr(tc.forcedName))
		r.toolBuf.WriteString("\">\n")
		return r
	}
	if hasTools {
		r.inHeader = true
		r.headerPrefix = "assistant to="
		return r
	}
	r.channel = channelUser
	return r
}

func (r *glimmerStreamRouter) stops() []int {
	if r.raw || r.routed || r.hasTools {
		return glimmerStopIDs
	}
	return directStops
}

func (r *glimmerStreamRouter) generationPrefix(tc toolChoiceSpec) string {
	if r.routed {
		return "<|start|>assistant"
	}
	if r.hasTools && tc.forcedName != "" {
		return "<|start|>assistant to=self<|message|><|eom|><|start|>assistant to=" +
			roleEscape.Replace(chatEscape.Replace(tc.forcedName)) +
			"<|message|><atem:function_calls>\n<atem:invoke name=\"" +
			escAttr(tc.forcedName) + "\">\n"
	}
	if r.hasTools {
		return "<|start|>assistant to=self<|message|><|eom|><|start|>assistant to="
	}
	return "<|start|>assistant to=self<|message|><|eom|><|start|>assistant to=user<|message|>"
}

// accept feeds one generated token ID and returns any newly ready stream events.
func (r *glimmerStreamRouter) accept(id int) []streamEvent {
	if r.stopTriggered {
		return nil
	}
	if id == glimmerEOS || id == glimmerEOT {
		return r.closeSegment()
	}
	if r.raw {
		return r.pushContentToken(int32(id))
	}
	switch id {
	case glimmerStart:
		ev := r.closeSegment()
		r.inHeader = r.routed || r.hasTools
		r.headerPrefix = ""
		r.headerIDs = r.headerIDs[:0]
		r.channel = channelNone
		r.toolRecipient = ""
		return ev
	case glimmerEOM:
		ev := r.closeSegment()
		r.inHeader = false
		r.headerIDs = r.headerIDs[:0]
		r.channel = channelNone
		r.toolRecipient = ""
		return ev
	case glimmerMessage:
		if !r.inHeader {
			return nil
		}
		hdr := strings.TrimSpace(r.headerPrefix + r.decode(r.headerIDs))
		r.inHeader = false
		r.headerIDs = r.headerIDs[:0]
		r.resetSegment()
		r.channel, r.toolRecipient = classifyRecipient(hdr, r.hasTools)
		return nil
	default:
		if r.inHeader {
			if len(r.headerIDs) >= 64 {
				r.inHeader = false
			} else {
				r.headerIDs = append(r.headerIDs, int32(id))
			}
			return nil
		}
		switch r.channel {
		case channelSelf:
			return r.pushReasoningToken(int32(id))
		case channelUser, channelCommentary:
			return r.pushContentToken(int32(id))
		case channelTool:
			r.segIDs = append(r.segIDs, int32(id))
			return nil
		default:
			return nil
		}
	}
}

func (r *glimmerStreamRouter) flush() []streamEvent {
	return r.closeSegment()
}

func (r *glimmerStreamRouter) resetSegment() {
	r.segIDs = r.segIDs[:0]
	r.segEmitted = 0
	r.toolBuf.Reset()
	r.pendingContent = ""
}

func classifyRecipient(hdr string, hasTools bool) (chatChannel, string) {
	hdr = strings.TrimSpace(hdr)
	idx := strings.Index(hdr, "to=")
	if idx < 0 {
		return channelNone, ""
	}
	target := strings.TrimSpace(hdr[idx+3:])
	if sp := strings.IndexAny(target, " \t\r\n"); sp >= 0 {
		target = target[:sp]
	}
	switch target {
	case "self":
		return channelSelf, ""
	case "commentary":
		return channelCommentary, ""
	case "user":
		return channelUser, ""
	case "":
		return channelNone, ""
	default:
		if hasTools {
			return channelTool, target
		}
		return channelNone, ""
	}
}

// safeUTF8PrefixLen trims trailing incomplete/invalid UTF-8 bytes or U+FFFD replacement runes.
func safeUTF8PrefixLen(s string) int {
	n := len(s)
	for n > 0 {
		rn, size := utf8.DecodeLastRuneInString(s[:n])
		if rn == utf8.RuneError && (size == 1 || size == 3) {
			n -= size
			continue
		}
		break
	}
	return n
}

func (r *glimmerStreamRouter) pushReasoningToken(id int32) []streamEvent {
	r.segIDs = append(r.segIDs, id)
	if r.quietReasoning {
		return nil
	}
	full := r.decode(r.segIDs)
	safe := safeUTF8PrefixLen(full)
	if safe <= r.segEmitted {
		return nil
	}
	piece := full[r.segEmitted:safe]
	r.segEmitted = safe
	r.reasoningAll.WriteString(piece)
	return []streamEvent{{reasoning: piece}}
}

func (r *glimmerStreamRouter) pushContentToken(id int32) []streamEvent {
	r.segIDs = append(r.segIDs, id)
	full := r.decode(r.segIDs)
	safe := safeUTF8PrefixLen(full)
	if safe <= r.segEmitted {
		return nil
	}
	piece := full[r.segEmitted:safe]
	r.segEmitted = safe
	return r.emitContentPiece(piece, false)
}

func (r *glimmerStreamRouter) emitContentPiece(piece string, flush bool) []streamEvent {
	if piece == "" && !flush {
		return nil
	}
	r.pendingContent += piece

	// Check for user stop sequences first.
	if len(r.stopStrings) > 0 {
		earliest := -1
		for _, s := range r.stopStrings {
			if idx := strings.Index(r.pendingContent, s); idx >= 0 {
				if earliest < 0 || idx < earliest {
					earliest = idx
				}
			}
		}
		if earliest >= 0 {
			out := r.pendingContent[:earliest]
			r.pendingContent = ""
			r.stopTriggered = true
			if out != "" {
				r.contentAll.WriteString(out)
				return []streamEvent{{content: out}}
			}
			return nil
		}
	}

	// If tools are active and the model accidentally emitted <atem:function_calls>
	// inside user/commentary text, hold back from the tag start until close.
	if r.hasTools && strings.Contains(r.pendingContent, "<atem:") {
		if !flush {
			if idx := strings.Index(r.pendingContent, "<atem:"); idx > 0 {
				out := r.pendingContent[:idx]
				r.pendingContent = r.pendingContent[idx:]
				r.contentAll.WriteString(out)
				return []streamEvent{{content: out}}
			}
			return nil
		}
		cleaned, calls := extractATEMFromText(r.pendingContent, r.schemas, len(r.toolCalls))
		r.pendingContent = ""
		var evs []streamEvent
		if cleaned != "" {
			r.contentAll.WriteString(cleaned)
			evs = append(evs, streamEvent{content: cleaned})
		}
		for i := range calls {
			c := calls[i]
			idx := len(r.toolCalls)
			c.Index = &idx
			r.toolCalls = append(r.toolCalls, c)
			evs = append(evs, streamEvent{toolCall: &c})
		}
		return evs
	}

	if flush {
		out := r.pendingContent
		r.pendingContent = ""
		if out != "" {
			r.contentAll.WriteString(out)
			return []streamEvent{{content: out}}
		}
		return nil
	}

	hold := 0
	if r.maxStopLen > 1 && r.maxStopLen-1 > hold {
		hold = r.maxStopLen - 1
	}
	if r.hasTools {
		const tag = "<atem:"
		for k := min(len(tag)-1, len(r.pendingContent)); k > 0; k-- {
			if strings.HasSuffix(r.pendingContent, tag[:k]) {
				if k > hold {
					hold = k
				}
				break
			}
		}
	}
	if len(r.pendingContent) <= hold {
		return nil
	}
	cut := len(r.pendingContent) - hold
	// Never split a multi-byte UTF-8 rune when holding back trailing bytes.
	if cut < len(r.pendingContent) {
		for cut > 0 && !utf8.RuneStart(r.pendingContent[cut]) {
			cut--
		}
	}
	if cut <= 0 {
		return nil
	}
	out := r.pendingContent[:cut]
	r.pendingContent = r.pendingContent[cut:]
	r.contentAll.WriteString(out)
	return []streamEvent{{content: out}}
}

func (r *glimmerStreamRouter) closeSegment() []streamEvent {
	var evs []streamEvent
	switch r.channel {
	case channelSelf:
		if !r.quietReasoning && len(r.segIDs) > 0 {
			full := r.decode(r.segIDs)
			if len(full) > r.segEmitted {
				piece := full[r.segEmitted:]
				r.segEmitted = len(full)
				r.reasoningAll.WriteString(piece)
				evs = append(evs, streamEvent{reasoning: piece})
			}
		}
	case channelUser, channelCommentary:
		if len(r.segIDs) > 0 {
			full := r.decode(r.segIDs)
			if len(full) > r.segEmitted {
				piece := full[r.segEmitted:]
				r.segEmitted = len(full)
				evs = append(evs, r.emitContentPiece(piece, true)...)
			} else if r.pendingContent != "" {
				evs = append(evs, r.emitContentPiece("", true)...)
			}
		} else if r.pendingContent != "" {
			evs = append(evs, r.emitContentPiece("", true)...)
		}
	case channelTool:
		raw := r.toolBuf.String() + r.decode(r.segIDs)
		calls := parseATEMToolCalls(raw, r.toolRecipient, r.schemas, len(r.toolCalls))
		for i := range calls {
			c := calls[i]
			idx := len(r.toolCalls)
			c.Index = &idx
			r.toolCalls = append(r.toolCalls, c)
			evs = append(evs, streamEvent{toolCall: &c})
		}
	}
	r.resetSegment()
	r.channel = channelNone
	r.toolRecipient = ""
	return evs
}

var (
	reATEMBlock      = regexp.MustCompile(`(?s)<atem:function_calls>.*?</atem:function_calls>`)
	reATEMInvoke     = regexp.MustCompile(`(?s)<atem:invoke\s+name="([^"]*)"[^>]*>(.*?)(?:</atem:invoke>|$)`)
	reATEMParamOpen  = regexp.MustCompile(`(?s)<atem:parameter\s+name="([^"]*)"[^>]*>`)
	reATEMParamClose = regexp.MustCompile(`</atem:parameter>`)
)

func extractATEMParams(body, toolName string, schema map[string]string) [][2]string {
	opens := reATEMParamOpen.FindAllStringSubmatchIndex(body, -1)
	closes := reATEMParamClose.FindAllStringIndex(body, -1)
	if len(opens) == 0 || len(closes) == 0 {
		return nil
	}
	excess := len(opens) - len(closes)
	ci := 0
	var out [][2]string
	for i := 0; i < len(opens); i++ {
		for ci < len(closes) && closes[ci][0] < opens[i][1] {
			ci++
		}
		if ci >= len(closes) {
			break
		}
		pName := html.UnescapeString(body[opens[i][2]:opens[i][3]])
		if excess > 0 && i+1 < len(opens) && opens[i+1][0] < closes[ci][0] {
			_, inSchema := schema[pName]
			nextName := html.UnescapeString(body[opens[i+1][2]:opens[i+1][3]])
			_, nextInSchema := schema[nextName]
			isWrapper := pName == toolName || (len(schema) > 0 && !inSchema && nextInSchema) || (len(schema) == 0 && i == 0)
			if isWrapper {
				excess--
				continue
			}
		}
		pVal := body[opens[i][1]:closes[ci][0]]
		out = append(out, [2]string{pName, pVal})
		ci++
	}
	return out
}

func extractATEMFromText(text string, schemas toolSchemas, startIdx int) (string, []openAIToolCall) {
	var calls []openAIToolCall
	blocks := reATEMBlock.FindAllString(text, -1)
	for _, blk := range blocks {
		parsed := parseATEMToolCalls(blk, "", schemas, startIdx+len(calls))
		calls = append(calls, parsed...)
	}
	if len(calls) == 0 {
		// Also handle unclosed trailing <atem:function_calls>, missing wrapper <atem:invoke>,
		// or malformed <atem:parameter> blocks closed by </atem:invoke> / </atem:function_calls>.
		idx := strings.Index(text, "<atem:function_calls>")
		if idx < 0 {
			idx = strings.Index(text, "<atem:invoke")
		}
		if idx < 0 && (strings.Contains(text, "</atem:invoke>") || strings.Contains(text, "</atem:function_calls>")) {
			idx = strings.Index(text, "<atem:parameter")
		}
		if idx >= 0 {
			parsed := parseATEMToolCalls(text[idx:], "", schemas, startIdx)
			if len(parsed) > 0 {
				return strings.TrimSpace(text[:idx]), parsed
			}
		}
		return text, nil
	}
	cleaned := strings.TrimSpace(reATEMBlock.ReplaceAllString(text, ""))
	return cleaned, calls
}

func stripMarkdownJSONFence(s string) string {
	trimmed := strings.TrimSpace(s)
	if !strings.HasPrefix(trimmed, "```") {
		return trimmed
	}
	nl := strings.IndexByte(trimmed, '\n')
	if nl < 0 {
		return trimmed
	}
	body := trimmed[nl+1:]
	if end := strings.LastIndex(body, "```"); end >= 0 {
		body = body[:end]
	}
	return strings.TrimSpace(body)
}

func parseATEMToolCalls(raw, defaultName string, schemas toolSchemas, startIdx int) []openAIToolCall {
	buildCall := func(name string, params [][2]string, idx int) openAIToolCall {
		args := make(map[string]json.RawMessage, len(params))
		fnSchema := schemas[name]
		for _, p := range params {
			args[p[0]] = coerceParamJSON(p[1], fnSchema[p[0]])
		}
		return openAIToolCall{
			Index: &idx,
			ID:    fmt.Sprintf("call_eos_%d", idx),
			Type:  "function",
			Function: openAIToolCallFunction{
				Name:      name,
				Arguments: string(encodeOrderedRawMap(args)),
			},
		}
	}

	var calls []openAIToolCall
	matches := reATEMInvoke.FindAllStringSubmatch(raw, -1)
	for _, m := range matches {
		name := strings.TrimSpace(html.UnescapeString(m[1]))
		if name == "" {
			name = defaultName
		}
		if name == "" {
			continue
		}
		calls = append(calls, buildCall(name, extractATEMParams(m[2], name, schemas[name]), startIdx+len(calls)))
	}
	// Fallback 1: model skipped <atem:invoke> (e.g. opened with an unclosed <atem:parameter name="tool_name">).
	if len(calls) == 0 && strings.Contains(raw, "<atem:parameter") {
		name := strings.TrimSpace(defaultName)
		if name == "" || name == "tool" {
			opens := reATEMParamOpen.FindAllStringSubmatchIndex(raw, -1)
			closes := reATEMParamClose.FindAllStringIndex(raw, -1)
			if len(opens) > 0 {
				first := strings.TrimSpace(html.UnescapeString(raw[opens[0][2]:opens[0][3]]))
				if first != "" {
					if _, ok := schemas[first]; ok || len(opens) > len(closes) {
						name = first
					}
				}
			}
		}
		if name != "" {
			params := extractATEMParams(raw, name, schemas[name])
			if len(params) > 0 || strings.Contains(raw, "</atem:invoke>") || strings.Contains(raw, "</atem:function_calls>") {
				calls = append(calls, buildCall(name, params, startIdx+len(calls)))
			}
		}
	}
	// Fallback 2: raw JSON object inside an explicit to=<tool_name> channel.
	if len(calls) == 0 && defaultName != "" && defaultName != "tool" {
		trimmed := stripMarkdownJSONFence(raw)
		if strings.HasPrefix(trimmed, "{") && json.Valid([]byte(trimmed)) {
			idx := startIdx
			calls = append(calls, openAIToolCall{
				Index: &idx,
				ID:    fmt.Sprintf("call_eos_%d", idx),
				Type:  "function",
				Function: openAIToolCallFunction{
					Name:      defaultName,
					Arguments: trimmed,
				},
			})
		}
	}
	return calls
}

func encodeOrderedRawMap(m map[string]json.RawMessage) []byte {
	if len(m) == 0 {
		return []byte("{}")
	}
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var buf bytes.Buffer
	buf.WriteByte('{')
	for i, k := range keys {
		if i > 0 {
			buf.WriteByte(',')
		}
		kb, _ := json.Marshal(k)
		buf.Write(kb)
		buf.WriteByte(':')
		buf.Write(m[k])
	}
	buf.WriteByte('}')
	return buf.Bytes()
}

func coerceParamJSON(val, schemaType string) json.RawMessage {
	trimmed := strings.TrimSpace(val)
	switch schemaType {
	case "string":
		return marshalNoEscape(val)
	case "boolean":
		switch strings.ToLower(trimmed) {
		case "true":
			return json.RawMessage("true")
		case "false":
			return json.RawMessage("false")
		}
		return marshalNoEscape(trimmed)
	case "integer", "number":
		if isValidJSONNumber(trimmed) {
			return json.RawMessage(trimmed)
		}
		return marshalNoEscape(trimmed)
	case "array":
		if strings.HasPrefix(trimmed, "[") && json.Valid([]byte(trimmed)) {
			return json.RawMessage(trimmed)
		}
		var items []string
		for _, line := range strings.Split(trimmed, "\n") {
			l := strings.TrimSpace(line)
			if strings.HasPrefix(l, "- ") {
				l = strings.TrimSpace(l[2:])
			} else if strings.HasPrefix(l, "* ") {
				l = strings.TrimSpace(l[2:])
			}
			if l != "" {
				items = append(items, l)
			}
		}
		if items == nil {
			items = []string{}
		}
		return marshalNoEscape(items)
	case "object":
		if strings.HasPrefix(trimmed, "{") && json.Valid([]byte(trimmed)) {
			return json.RawMessage(trimmed)
		}
		return marshalNoEscape(val)
	default:
		switch strings.ToLower(trimmed) {
		case "true":
			return json.RawMessage("true")
		case "false":
			return json.RawMessage("false")
		case "null":
			return json.RawMessage("null")
		}
		if isValidJSONNumber(trimmed) {
			return json.RawMessage(trimmed)
		}
		if (strings.HasPrefix(trimmed, "{") || strings.HasPrefix(trimmed, "[")) && json.Valid([]byte(trimmed)) {
			return json.RawMessage(trimmed)
		}
		return marshalNoEscape(val)
	}
}

func isValidJSONNumber(s string) bool {
	if s == "" {
		return false
	}
	var n json.Number
	if err := json.Unmarshal([]byte(s), &n); err != nil {
		return false
	}
	return string(n) == s
}

func marshalNoEscape(v any) json.RawMessage {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(v)
	return json.RawMessage(bytes.TrimSuffix(buf.Bytes(), []byte("\n")))
}
