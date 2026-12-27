package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"

	"m31labs.dev/eos/internal/moecheckpoint"
	eos "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backend"
)

// Compare the actual streaming and buffered handlers against a cold CUDA
// decoder. The prefix changes twice and the completion budget grows and shrinks.
func TestMoEKudaCUDAServing(t *testing.T) {
	dir, _ := moeKudaFixture(t)
	src, err := moecheckpoint.OpenLocal(t.Context(), dir)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := loadMoETokenizer(src)
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		tail   string
		budget int
		stream bool
		hit    int
	}{
		{"8,9", 8, false, 0},
		{"8,9", 8, true, 8},
		{"8,9", 3, false, 8},
		{"8,9", 13, true, 8},
		{"10,11", 3, false, 0},
		{"12,13", 8, true, 7},
		{"10,11", 8, false, 7},
		{"10,11", 9, true, 7},
		{"10,11", 9, false, 8},
	}
	cold := make([]string, len(cases))
	for _, mode := range []string{"0", "1", "all"} {
		t.Setenv("EOS_KUDA", mode)
		cached := mode != "0"
		dec, dev, _, err := openLoopedMoEDecoderFromSource(t.Context(), src, "cuda", 0, backend.ExpertQ4, eos.WeightFormatQ4, eos.LoopedKVQ4, 1, 0, 128, false)
		if err != nil {
			t.Fatal(err)
		}
		if dev.gpu == nil || dev.ActiveBackend != "cuda" {
			_ = dev.Close()
			t.Fatalf("expected CUDA, got %s", dev.ActiveBackend)
		}
		srv, err := eos.NewEmbedServer(t.Context(), eos.EmbedServerConfig{
			LoopedMoELMs: map[string]eos.LoopedMoEServerModel{
				"mini": {
					Name: "mini", Decoder: dec, Tokenizer: tok, ActiveBackend: dev.ActiveBackend,
					ExpertFormat: "q4", KVFormat: eos.LoopedKVQ4, MaxContext: 128,
					PrefixCache: cached, CloseDevice: dev.Close,
				},
			},
			DefaultModel: "mini",
		})
		if err != nil {
			_ = dev.Close()
			t.Fatal(err)
		}
		func() {
			defer srv.Close()
			handler := srv.Handler()
			for i, c := range cases {
				body := fmt.Sprintf(`{"model":"mini","prompt":[1,2,3,4,5,6,7,%s],"temperature":0,"max_tokens":%d,"stream":%t}`, c.tail, c.budget, c.stream)
				w := httptest.NewRecorder()
				handler.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(body)))
				headers := w.Result().Header
				if w.Code != 200 || headers.Get("X-Eos-Backend") != "cuda" {
					t.Fatalf("mode=%s request=%d status=%d: %s", mode, i, w.Code, w.Body)
				}
				if hit := headers.Get("X-Eos-Cached-Prompt-Tokens"); cached && hit != strconv.Itoa(c.hit) {
					t.Fatalf("mode=%s request=%d hit=%s want=%d", mode, i, hit, c.hit)
				}
				got := kudaCompletionText(t, w.Body.String(), c.stream)
				if !cached {
					cold[i] = got
				} else if got != cold[i] {
					t.Fatalf("mode=%s request=%d text=%q want=%q", mode, i, got, cold[i])
				}
			}
			stats := dev.gpu.Stats()
			if stats.KudaCheckpoint != cached || stats.KudaCounters != cached {
				t.Fatalf("mode=%s checkpoint=%t counters=%t", mode, stats.KudaCheckpoint, stats.KudaCounters)
			}
		}()
	}
}

func kudaCompletionText(t *testing.T, body string, stream bool) string {
	t.Helper()
	chunks := []string{body}
	if stream {
		chunks = strings.Split(strings.TrimSpace(body), "\n\n")
		if chunks[len(chunks)-1] != "data: [DONE]" {
			t.Fatalf("truncated stream: %s", body)
		}
		chunks = chunks[:len(chunks)-1]
	}
	var text strings.Builder
	finished := false
	for _, chunk := range chunks {
		var response struct {
			Choices []struct {
				Text   string
				Reason string `json:"finish_reason"`
			}
		}
		if err := json.Unmarshal([]byte(strings.TrimPrefix(chunk, "data: ")), &response); err != nil || len(response.Choices) != 1 || finished {
			t.Fatalf("invalid completion: %s", chunk)
		}
		choice := response.Choices[0]
		text.WriteString(choice.Text)
		finished = choice.Reason == "length"
	}
	if !finished || text.Len() == 0 {
		t.Fatalf("incomplete response: %s", body)
	}
	return text.String()
}
