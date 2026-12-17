package eosruntime

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
)

type sseChatChunk struct {
	ID      string          `json:"id"`
	Object  string          `json:"object"`
	Created int64           `json:"created"`
	Model   string          `json:"model"`
	Choices []sseChatChoice `json:"choices"`
	Usage   *sseChatUsage   `json:"usage,omitempty"`
}

type sseChatChoice struct {
	Index        int          `json:"index"`
	Delta        sseChatDelta `json:"delta"`
	FinishReason *string      `json:"finish_reason"`
}

type sseChatDelta struct {
	Role    string `json:"role,omitempty"`
	Content string `json:"content,omitempty"`
}

type sseChatUsage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

func writeSSEChatChunk(w http.ResponseWriter, flusher http.Flusher, buf *bytes.Buffer, id string, created int64, model string, delta sseChatDelta, finish *string, usage *sseChatUsage) {
	payload := sseChatChunk{
		ID: id, Object: "chat.completion.chunk", Created: created, Model: model,
		Choices: []sseChatChoice{{Index: 0, Delta: delta, FinishReason: finish}},
		Usage:   usage,
	}
	buf.Reset()
	if err := json.NewEncoder(buf).Encode(payload); err != nil {
		return
	}
	_, _ = io.WriteString(w, "data: ")
	_, _ = w.Write(bytes.TrimSuffix(buf.Bytes(), []byte{'\n'}))
	_, _ = io.WriteString(w, "\n\n")
	if flusher != nil {
		flusher.Flush()
	}
}
