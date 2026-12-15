package eosruntime

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
)

func TestRecurrentMoEInfillFileBoundary(t *testing.T) {
	tok, err := LoadHFBPETokenizerFromBytes([]byte(`{
		"model":{"type":"BPE","vocab":{"a":0,"b":1,"<|file_sep|>":2,"<|fim_prefix|>":3,"<|fim_suffix|>":4,"<|fim_middle|>":5},"merges":[]},
		"added_tokens":[{"id":2,"content":"<|file_sep|>","special":false},{"id":3,"content":"<|fim_prefix|>","special":false},{"id":4,"content":"<|fim_suffix|>","special":false},{"id":5,"content":"<|fim_middle|>","special":false}]
	}`))
	if err != nil {
		t.Fatal(err)
	}
	linear := func(v ...float32) *LinearWeight {
		return &LinearWeight{Rows: len(v), Cols: 1, Format: WeightFormatF32, F32: v}
	}
	// Give the file separator the highest logit. It is a normal token in
	// this vocabulary, so skipping special tokens cannot hide it.
	decoder := &RecurrentMoETextModel{cfg: RecurrentMoETextConfig{HiddenSize: 1, ResidualStreams: 1, EndToken: 6, VocabSize: 7, MaxPositions: 16},
		mixer: recurrentMoEResidual{norm: []float32{1}, mixDown: linear(0), mixUp: linear(0), streams: 1, eps: 1e-6},
		head:  linear(0, 0, 1, 0, 0, 0, 0),
		read: func(_ string, _ *int64) (SafeTensorData, error) {
			return SafeTensorData{Shape: []int64{1}, DType: "F32", Bytes: binary.LittleEndian.AppendUint32(nil, math.Float32bits(1))}, nil
		},
	}
	s, err := NewEmbedServer(t.Context(), EmbedServerConfig{RecurrentMoELMs: map[string]RecurrentMoEServerModel{"max": {Decoder: decoder, Tokenizer: tok, ActiveBackend: "test_native"}}})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	const raw = "<|fim_prefix|>a<|fim_suffix|>b<|fim_middle|>"
	if ids := encodeCompletionPrompt(tok, "a", "b"); !slices.Equal(ids, tok.Encode(raw)) || !slices.Equal(ids, []int32{3, 0, 4, 1, 5}) {
		t.Fatal(ids)
	}
	post := func(path, body string, status int) string {
		t.Helper()
		rec := httptest.NewRecorder()
		s.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodPost, path, strings.NewReader(body)))
		if rec.Code != status {
			t.Fatalf("%s: HTTP %d: %s", body, rec.Code, rec.Body)
		}
		return rec.Body.String()
	}
	for _, body := range []string{`{"prompt":"a","suffix":"b","max_tokens":2}`, `{"prompt":"` + raw + `","max_tokens":2}`} {
		out := post("/v1/completions", body, 200)
		var resp struct {
			Choices []struct {
				Text   string
				Finish string `json:"finish_reason"`
			}
			Usage map[string]int
		}
		if json.Unmarshal([]byte(out), &resp) != nil || len(resp.Choices) != 1 || resp.Choices[0].Text != "" || resp.Choices[0].Finish != "stop" || resp.Usage["prompt_tokens"] != 5 || resp.Usage["completion_tokens"] != 1 {
			t.Fatal(out)
		}
	}
	stream := post("/v1/completions", `{"prompt":"a","suffix":"b","max_tokens":2,"stream":true}`, 200)
	if strings.Contains(stream, "file_sep") || !strings.Contains(stream, "[DONE]") {
		t.Fatal(stream)
	}
	plain := post("/v1/completions", `{"prompt":"a","max_tokens":2}`, 200)
	if !strings.Contains(plain, "file_sep") {
		t.Fatal(plain)
	}
	post("/v1/chat/completions", `{"messages":[{"role":"user","content":"a"}],"suffix":"b"}`, 400)
	post("/v1/completions", `{"prompt":"`+raw+`","suffix":"b"}`, 400)
}

func TestRecurrentMoEInfillSuffixEcho(t *testing.T) {
	tok := buildLoopedServeTestTokenizer(t)
	const prefix = "func compute() {\n"
	const suffix = "    return value\n"
	prompt := encodeCompletionPrompt(tok, prefix, suffix)
	stops := recurrentInfillStops(tok, prompt)
	if !slices.Contains(stops, suffix) {
		t.Fatalf("missing supplied suffix: %q", stops)
	}
	const body = "    value := 10\n"
	first := body + "    ret"
	var cursor recurrentMoEStreamCursor
	if got := cursor.next(first, stops, false); got != body {
		t.Fatalf("partial suffix leaked into stream: %q", got)
	}
	got, found := trimRecurrentMoEStopString(first+"urn value\nmore", len(first), stops)
	if !found || got != body || cursor.next(got, stops, true) != "" {
		t.Fatalf("suffix leaked: %q, found=%t", got, found)
	}
	for _, s := range []string{"\n", "}\n", "    return value", "    return\n", strings.Repeat("a b\n", 150)} {
		if slices.Contains(recurrentInfillStops(tok, encodeCompletionPrompt(tok, prefix, s)), s) {
			t.Errorf("overbroad suffix stop %q", s)
		}
	}
	if stops := recurrentInfillStops(tok, tok.Encode(prefix+suffix)); len(stops) > 0 {
		t.Fatalf("plain prompt got stops: %q", stops)
	}
}
