package eosserve

import "strings"

// ChatMessage represents a single OpenAI-compatible chat turn.
type ChatMessage struct {
	Role             string `json:"role"`
	Content          string `json:"content"`
	ReasoningContent string `json:"reasoning_content,omitempty"`
}

// ChatTemplate selects prompt formatting for a model family.
type ChatTemplate int

const (
	TemplateChatML ChatTemplate = iota
	TemplateMistral
	TemplateRaw
)

// FormatChat formats chat messages into a model prompt string.
func FormatChat(tmpl ChatTemplate, messages []ChatMessage, enableThinking bool) string {
	switch tmpl {
	case TemplateChatML:
		return formatChatML(messages, enableThinking)
	case TemplateMistral:
		return formatMistral(messages)
	default:
		var b strings.Builder
		for _, m := range messages {
			b.WriteString(m.Role)
			b.WriteString(": ")
			b.WriteString(m.Content)
			b.WriteByte('\n')
		}
		return b.String()
	}
}

func formatChatML(messages []ChatMessage, enableThinking bool) string {
	var b strings.Builder
	loop := messages
	sysMsg := ""
	if len(messages) > 0 && messages[0].Role == "system" {
		sysMsg = messages[0].Content
		loop = messages[1:]
	}
	b.WriteString("<|im_start|>system\n")
	b.WriteString(sysMsg)
	b.WriteString("<|im_end|>\n")
	for _, m := range loop {
		switch m.Role {
		case "assistant":
			content := m.Content
			if strings.TrimSpace(m.ReasoningContent) != "" {
				content = "<think>" + strings.TrimSpace(m.ReasoningContent) + "</think>" + strings.TrimSpace(m.Content)
			} else if !strings.Contains(content, "<think>") && !strings.Contains(content, "</think>") {
				content = "<think></think>" + content
			}
			b.WriteString("<|im_start|>assistant\n")
			b.WriteString(strings.TrimSpace(content))
			b.WriteString("<|im_end|>\n")
		default:
			b.WriteString("<|im_start|>")
			b.WriteString(m.Role)
			b.WriteByte('\n')
			b.WriteString(m.Content)
			b.WriteString("<|im_end|>\n")
		}
	}
	if enableThinking {
		b.WriteString("<|im_start|>assistant\n<think>")
	} else {
		b.WriteString("<|im_start|>assistant\n<think></think>")
	}
	return b.String()
}

func formatMistral(messages []ChatMessage) string {
	var b strings.Builder
	b.WriteString("[INST] ")
	for i, m := range messages {
		if i > 0 && m.Role == "user" {
			b.WriteString("[INST] ")
		}
		switch m.Role {
		case "system":
			b.WriteString(m.Content)
			b.WriteString("\n\n")
		case "user":
			b.WriteString(m.Content)
			b.WriteString(" [/INST]")
		case "assistant":
			b.WriteString(" ")
			b.WriteString(strings.TrimSpace(m.Content))
			b.WriteString("</s>")
		default:
			b.WriteString(m.Content)
		}
	}
	return b.String()
}

// SplitThinkContent separates an optional <think>...</think> block from the final answer.
func SplitThinkContent(raw string, startedInThink bool) (reasoning, content string) {
	if startedInThink {
		raw = "<think>" + raw
	}
	if idx := strings.Index(raw, "</think>"); idx >= 0 {
		left := strings.TrimPrefix(raw[:idx], "<think>")
		return strings.TrimSpace(left), strings.TrimSpace(raw[idx+len("</think>"):])
	}
	if strings.HasPrefix(raw, "<think>") {
		return strings.TrimSpace(strings.TrimPrefix(raw, "<think>")), ""
	}
	return "", raw
}

// ThinkStreamSplitter incrementally splits streamed text across <think> and </think>
// boundaries even when tags are split arbitrarily across token chunks.
type ThinkStreamSplitter struct {
	inThink bool
	pending string
}

// NewThinkStreamSplitter constructs a streaming splitter.
func NewThinkStreamSplitter(startedInThink bool) *ThinkStreamSplitter {
	return &ThinkStreamSplitter{inThink: startedInThink}
}

// Push consumes the next streamed text chunk and emits ready (reasoning, content) deltas.
func (s *ThinkStreamSplitter) Push(chunk string) (reasoning, content string) {
	s.pending += chunk
	var rBuf, cBuf strings.Builder
	for len(s.pending) > 0 {
		if s.inThink {
			const endTag = "</think>"
			if idx := strings.Index(s.pending, endTag); idx >= 0 {
				rBuf.WriteString(s.pending[:idx])
				s.pending = s.pending[idx+len(endTag):]
				s.inThink = false
				continue
			}
			keep := partialSuffixLen(s.pending, endTag)
			emit := len(s.pending) - keep
			if emit > 0 {
				rBuf.WriteString(s.pending[:emit])
				s.pending = s.pending[emit:]
			}
			break
		}
		const startTag = "<think>"
		if idx := strings.Index(s.pending, startTag); idx >= 0 {
			cBuf.WriteString(s.pending[:idx])
			s.pending = s.pending[idx+len(startTag):]
			s.inThink = true
			continue
		}
		keep := partialSuffixLen(s.pending, startTag)
		emit := len(s.pending) - keep
		if emit > 0 {
			cBuf.WriteString(s.pending[:emit])
			s.pending = s.pending[emit:]
		}
		break
	}
	return rBuf.String(), cBuf.String()
}

// Flush emits any trailing buffered characters when generation finishes.
func (s *ThinkStreamSplitter) Flush() (reasoning, content string) {
	rem := s.pending
	s.pending = ""
	if s.inThink {
		return rem, ""
	}
	return "", rem
}

func partialSuffixLen(s, tag string) int {
	maxK := len(tag) - 1
	if len(s) < maxK {
		maxK = len(s)
	}
	for k := maxK; k > 0; k-- {
		if strings.HasPrefix(tag, s[len(s)-k:]) {
			return k
		}
	}
	return 0
}
