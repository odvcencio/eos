package eosruntime

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"slices"
	"strconv"
	"strings"
	"testing"
)

func TestLoopedPromptCacheEditsAndTurns(t *testing.T) {
	dec := buildLoopedServeTestDecoder(t)
	cold := buildLoopedServeTestDecoder(t)
	tok := buildLoopedServeTestTokenizer(t)
	slot := &loopedMoELMSlot{model: LoopedMoEServerModel{Decoder: dec, Tokenizer: tok, PrefixCache: true}}
	defer slot.close()
	for _, tc := range []struct {
		prompt []int32
		want   int
		temp   float64
	}{
		{[]int32{1, 2, 3, 4, 5, 6}, 0, 0},
		{[]int32{1, 2, 3, 4, 5, 6}, 5, 0.8},
		{[]int32{1, 2, 3, 4, 5, 6, 7, 8}, 5, 0},
		{[]int32{1, 2, 3, 7, 6, 5}, 0, 0},
		{[]int32{1, 2, 3, 8, 9}, 3, 0.6},
		{[]int32{1, 2, 3}, 0, 0},
		{[]int32{8, 7, 6, 5, 4}, 0, 0},
		{[]int32{8}, 0, 0},
		{[]int32{4, 1, 3, 2}, 0, 0},
		{[]int32{4, 6, 7, 8, 9, 2, 3, 4}, 0, 0},
		{[]int32{4, 6, 7, 8, 9, 2, 3, 4, 5}, 7, 0},
	} {
		hit := -1
		opts := loopedGenerationOptions{MaxNewTokens: 7, Seed: 12, Temperature: tc.temp, cacheHit: func(n int) { hit = n }}
		got, _, err := slot.generate(context.Background(), tc.prompt, opts)
		if err != nil || hit != tc.want {
			t.Fatalf("prompt %v hit %d, want %d, err %v", tc.prompt, hit, tc.want, err)
		}
		want, err := loopedGenerateTokens(context.Background(), cold, tok, tc.prompt, opts)
		if err != nil || !slices.Equal(got.TokenIDs, want.TokenIDs) || got.Text != want.Text || got.PromptTokens != len(tc.prompt) {
			t.Fatalf("warm %+v cold %+v err %v", got, want, err)
		}
	}
	prompt := []int32{2, 3, 4, 5}
	var hit int
	opts := loopedGenerationOptions{MaxNewTokens: 2, cacheHit: func(n int) { hit = n }}
	if _, _, err := slot.generate(context.Background(), prompt, opts); err != nil {
		t.Fatal(err)
	}
	dec.needlePaused = !dec.needlePaused
	if _, _, err := slot.generate(context.Background(), prompt, opts); err != nil || hit != 0 {
		t.Fatalf("adapter changed, hit %d err %v", hit, err)
	}
	opts.UseSpeculative = true
	gotSpec, _, err := slot.generate(context.Background(), prompt, opts)
	if err != nil || slot.cache.state == nil {
		t.Fatalf("speculative cache reuse failed: state=%v err=%v", slot.cache.state != nil, err)
	}
	wantSpec, err := loopedGenerateTokens(context.Background(), cold, tok, prompt, loopedGenerationOptions{MaxNewTokens: opts.MaxNewTokens})
	if err != nil || !slices.Equal(gotSpec.TokenIDs, wantSpec.TokenIDs) {
		t.Fatalf("speculative cached %+v cold %+v err %v", gotSpec.TokenIDs, wantSpec.TokenIDs, err)
	}
}

func TestLoopedPromptCacheReusesRestoredCheckpoint(t *testing.T) {
	dec, cold := buildLoopedServeTestDecoder(t), buildLoopedServeTestDecoder(t)
	for _, m := range []*LoopedMoEDecoder{dec, cold} {
		m.cfg.EndToken, m.cfg.EosTokenID, m.cfg.EOSTokenID = -1, -1, -1
	}
	tok := buildLoopedServeTestTokenizer(t)
	slot := &loopedMoELMSlot{model: LoopedMoEServerModel{Decoder: dec, Tokenizer: tok, PrefixCache: true}}
	defer slot.close()
	prompt := []int32{1, 2, 3, 4, 5, 6}
	edit := []int32{1, 2, 3, 4, 5, 7}
	for i, tc := range []struct {
		ids    []int32
		budget int
		reuse  bool
	}{
		{prompt, 9, false},
		{prompt, 9, true},
		{edit, 9, true}, // Same boundary, new final token.
		{prompt, 3, false},
		{prompt, 3, true},
		{edit, 12, false},
		{edit, 12, true},
		{[]int32{1, 2, 3, 4, 8, 9}, 11, false}, // Same write count, new boundary.
		{[]int32{1, 2, 3, 4, 7, 8}, 11, true},
		{[]int32{1, 2, 3, 4, 7, 8}, 12, false}, // Restore four tokens, advance one, keep the write count.
	} {
		before := slot.cache.saved
		opts := loopedGenerationOptions{MaxNewTokens: tc.budget, Temperature: 0.7, Seed: int64(i + 1)}
		got, _, err := slot.generate(t.Context(), tc.ids, opts)
		if err != nil {
			t.Fatalf("request %d: %v", i, err)
		}
		if after := slot.cache.saved; after == nil || (before == after) != tc.reuse {
			t.Fatalf("request %d: reused %t, want %t", i, before == after, tc.reuse)
		}
		want, err := loopedGenerateTokens(t.Context(), cold, tok, tc.ids, opts)
		if err != nil || !slices.Equal(got.TokenIDs, want.TokenIDs) {
			t.Fatalf("request %d: warm %v cold %v err %v", i, got.TokenIDs, want.TokenIDs, err)
		}
	}
}

func TestLoopedPromptCacheLiveReplyParity(t *testing.T) {
	tok := buildLoopedServeTestTokenizer(t)
	for _, mode := range []string{"continue", "edit", "shorten", "adapter"} {
		t.Run(mode, func(t *testing.T) {
			dec, cold := buildLoopedServeTestDecoder(t), buildLoopedServeTestDecoder(t)
			// Exercise enough steps to wrap the fixture's sliding window.
			for _, m := range []*LoopedMoEDecoder{dec, cold} {
				m.cfg.EndToken, m.cfg.EosTokenID, m.cfg.EOSTokenID = -1, -1, -1
			}
			slot := &loopedMoELMSlot{model: LoopedMoEServerModel{Decoder: dec, Tokenizer: tok, PrefixCache: true}}
			defer slot.close()
			prompt := []int32{4, 1, 3, 2}
			first, _, err := slot.generate(context.Background(), prompt, loopedGenerationOptions{MaxNewTokens: 9, Temperature: .7, Seed: 42})
			if err != nil || len(first.TokenIDs) != 9 {
				t.Fatalf("first reply %+v, err %v", first, err)
			}
			next := append(slices.Clone(prompt), first.TokenIDs...)
			wantHit := len(next) - 1
			next = append(next, 3, 6)
			switch mode {
			case "edit":
				next[len(prompt)] ^= 1
				wantHit = len(prompt) - 1
			case "shorten":
				next = next[:wantHit]
				wantHit = len(prompt) - 1
			case "adapter":
				if err := dec.AttachNeedle(&MoENeedleV3{}); err != nil {
					t.Fatal(err)
				}
				wantHit = 0
			}
			first.TokenIDs[0] ^= 1 // A caller owns its result.
			hit := -1
			opts := loopedGenerationOptions{MaxNewTokens: 4, cacheHit: func(n int) { hit = n }}
			got, _, err := slot.generate(context.Background(), next, opts)
			if err != nil || hit != wantHit {
				t.Fatalf("hit %d, want %d, err %v", hit, wantHit, err)
			}
			want, err := loopedGenerateTokens(context.Background(), cold, tok, next, opts)
			if err != nil || !slices.Equal(got.TokenIDs, want.TokenIDs) || got.PromptTokens != len(next) {
				t.Fatalf("warm %+v, cold %+v, err %v", got, want, err)
			}
		})
	}
}

func TestServeLoopedLiveChatContinuation(t *testing.T) {
	for _, stop := range []string{"length", "eos", "marker"} {
		t.Run(stop, func(t *testing.T) {
			mock := &loopedMoEFastMockExecutor{}
			dec, tok, eos := buildLoopedMoEFastTestFixture(t, mock)
			slot := &loopedMoELMSlot{model: LoopedMoEServerModel{Decoder: dec, Tokenizer: tok, PrefixCache: true}}
			defer slot.close()
			const answer = "blue"
			messages := []chatCompletionMessage{{Role: "user", Content: "Which team?"}}
			ask := func(ids []int32, wantHit int) string {
				t.Helper()
				mock.greedySeq, mock.greedyIdx = ids, 0
				body, err := json.Marshal(map[string]any{"messages": messages, "max_tokens": len(ids)})
				if err != nil {
					t.Fatal(err)
				}
				w := httptest.NewRecorder()
				r := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
				(&EmbedServer{}).handleLoopedMoECompletion(w, r, "mini", slot, body)
				if w.Code != http.StatusOK || w.Header().Get("X-Eos-Cached-Prompt-Tokens") != strconv.Itoa(wantHit) {
					t.Fatalf("want hit %d, got %d %v %s", wantHit, w.Code, w.Header(), w.Body)
				}
				return w.Body.String()
			}
			first := tok.Encode(answer)
			switch stop {
			case "eos":
				first = append(first, int32(eos))
			case "marker":
				first = append(first, tok.Encode("<|im_end|>")...)
			}
			if body := ask(first, 0); !strings.Contains(body, `"content":"blue"`) {
				t.Fatal(body)
			}
			wantHit := len(tok.Encode(formatChatPrompt(messages))) + len(first) - 1
			messages = append(messages, chatCompletionMessage{Role: "assistant", Content: answer}, chatCompletionMessage{Role: "user", Content: "Again?"})
			if body := ask(tok.Encode("ok"), wantHit); !strings.Contains(body, `"content":"ok"`) || mock.restoreCalls != 0 || mock.resetCalls != 1 {
				t.Fatalf("unexpected replay: restores %d, resets %d, %s", mock.restoreCalls, mock.resetCalls, body)
			}
		})
	}
}

func TestLoopedPromptCacheDiscardFailedReply(t *testing.T) {
	mock := &loopedMoEFastMockExecutor{}
	dec, tok, _ := buildLoopedMoEFastTestFixture(t, mock)
	slot := &loopedMoELMSlot{model: LoopedMoEServerModel{Decoder: dec, Tokenizer: tok, PrefixCache: true}}
	defer slot.close()
	mock.greedySeq = tok.Encode("answer")
	_, _, err := slot.generate(context.Background(), tok.Encode("question"), loopedGenerationOptions{
		MaxNewTokens: 8, emit: func(string) error { return context.Canceled },
	})
	if !errors.Is(err, context.Canceled) || slot.cache.state != nil {
		t.Fatalf("failed stream retained state, err %v", err)
	}
	mock.goodToks = tok.Encode("{}")
	r := httptest.NewRequest(http.MethodPost, "/v1/completions", nil)
	w := httptest.NewRecorder()
	(&EmbedServer{}).handleLoopedMoECompletion(w, r, "mini", slot, []byte(`{"prompt":"question","response_format":{"type":"json_schema","json_schema":{"name":"empty","strict":true,"schema":{"type":"object","properties":{},"additionalProperties":false,"required":[]}}},"max_tokens":1}`))
	if w.Code != http.StatusUnprocessableEntity || slot.cache.state != nil {
		t.Fatalf("incomplete schema retained state, status %d %s", w.Code, w.Body)
	}
}

type loopedFlushRecorder struct {
	*httptest.ResponseRecorder
	atFlush func()
}

func (w *loopedFlushRecorder) Flush() { w.atFlush(); w.ResponseRecorder.Flush() }

func TestServeLoopedLiveStream(t *testing.T) {
	for _, spec := range []bool{false, true} {
		mock := &loopedMoEFastMockExecutor{}
		dec, tok, _ := buildLoopedMoEFastTestFixture(t, mock)
		mock.greedySeq = tok.Encode("A🌍STOPextra")
		slot := &loopedMoELMSlot{model: LoopedMoEServerModel{Decoder: dec, Tokenizer: tok, Speculative: LoopedSpeculativeConfig{EnablePromptLookup: spec}}}
		var first int
		w := &loopedFlushRecorder{ResponseRecorder: httptest.NewRecorder(), atFlush: func() {
			if first == 0 {
				first = mock.decodeGreedyCalls
			}
		}}
		r := httptest.NewRequest("POST", "/v1/completions", nil)
		(&EmbedServer{}).handleLoopedMoECompletion(w, r, "mini", slot, []byte(`{"prompt":"a","stream":true,"max_tokens":24,"stop":["STOP"]}`))
		if first != 1 || mock.decodeGreedyCalls != len(tok.Encode("A🌍STOP")) {
			t.Fatalf("spec %v first flush after %d steps, total %d, body %s", spec, first, mock.decodeGreedyCalls, w.Body)
		}
		text := ""
		for _, line := range strings.Split(w.Body.String(), "\n") {
			if !strings.HasPrefix(line, "data: {") {
				continue
			}
			var event struct {
				Choices []struct {
					Text string `json:"text"`
				} `json:"choices"`
			}
			if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &event); err != nil || len(event.Choices) != 1 {
				t.Fatal(line, err)
			}
			text += event.Choices[0].Text
		}
		if text != "A🌍" || !strings.HasSuffix(w.Body.String(), "data: [DONE]\n\n") {
			t.Fatalf("text %q stream %s", text, w.Body)
		}
		if w.Result().Trailer.Get("X-Eos-Latency-Ms") == "" {
			t.Fatal("missing stream timing trailer")
		}
	}
}

func TestLoopedStreamWriteFailure(t *testing.T) {
	for _, spec := range []bool{false, true} {
		mock := &loopedMoEFastMockExecutor{}
		dec, tok, _ := buildLoopedMoEFastTestFixture(t, mock)
		mock.greedySeq = tok.Encode("never finish")
		_, err := loopedGenerateTokens(context.Background(), dec, tok, []int32{1}, loopedGenerationOptions{
			MaxNewTokens: 10, Speculative: LoopedSpeculativeConfig{EnablePromptLookup: spec}, emit: func(string) error { return context.Canceled },
		})
		if !errors.Is(err, context.Canceled) || mock.decodeGreedyCalls != 1 {
			t.Fatalf("steps %d err %v", mock.decodeGreedyCalls, err)
		}
	}
}

func TestLoopedInfillEchoAcrossServingAndEvaluation(t *testing.T) {
	mock := &loopedMoEFastMockExecutor{}
	dec, tok, _ := buildLoopedMoEFastTestFixture(t, mock)
	const body = "work()\n"
	const suffix = "return value\n"
	mock.greedySeq = tok.Encode(body + suffix + "extra")
	for _, spec := range []bool{false, true} {
		prompt := encodeCompletionPrompt(tok, "func f() {\n", suffix)
		cfg := LoopedSpeculativeConfig{EnablePromptLookup: spec}
		gen, err := loopedBenchGenerate(context.Background(), dec, tok, prompt, 48, 0, 0, 0, 0, spec, cfg)
		if err != nil || gen.Text != body || gen.FirstToken <= 0 || gen.FirstToken > gen.Elapsed {
			t.Fatalf("evaluation: %+v err=%v", gen, err)
		}
		slot := &loopedMoELMSlot{model: LoopedMoEServerModel{Decoder: dec, Tokenizer: tok, Speculative: cfg}}
		r := httptest.NewRequest(http.MethodPost, "/v1/completions", nil)
		w := httptest.NewRecorder()
		(&EmbedServer{}).handleLoopedMoECompletion(w, r, "mini", slot, []byte(`{"prompt":"func f() {\n","suffix":"return value\n","max_tokens":48}`))
		if w.Code != 200 || !strings.Contains(w.Body.String(), `"text":"work()\n"`) || !strings.Contains(w.Body.String(), `"stop_reason":"stop_string"`) {
			t.Fatalf("response: %d %s", w.Code, w.Body)
		}
	}
}

type failingLoopedReset struct{ *loopedMoEFastMockExecutor }

func (f failingLoopedReset) ResetLoopedStateGPU() error { return errors.New("reset failed") }

func TestLoopedFailedResetNeverReadsPreviousState(t *testing.T) {
	mock := &loopedMoEFastMockExecutor{}
	dec, tok, _ := buildLoopedMoEFastTestFixture(t, mock)
	dec.deviceExec = failingLoopedReset{mock}
	for _, c := range []*loopedPromptCache{nil, {}} {
		if _, err := loopedGenerateTokens(context.Background(), dec, tok, []int32{1, 2, 3}, loopedGenerationOptions{cache: c}); err == nil || mock.decodeGreedyCalls != 0 || mock.prefillCalls != 0 {
			t.Fatalf("reset failure was ignored: %v, %+v", err, mock)
		}
	}
}

func TestServeLoopedSchema(t *testing.T) {
	mock := &loopedMoEFastMockExecutor{}
	dec, tok, _ := buildLoopedMoEFastTestFixture(t, mock)
	mock.goodToks = tok.Encode("{}")
	slot := &loopedMoELMSlot{model: LoopedMoEServerModel{Decoder: dec, Tokenizer: tok, Speculative: LoopedSpeculativeConfig{EnablePromptLookup: true}}}
	for _, tc := range []struct {
		extra  string
		status int
	}{
		{`"max_tokens":2`, 200}, {`"max_tokens":2,"stream":true`, 200},
		{`"max_tokens":1,"stream":true`, 422}, {`"max_tokens":1`, 422},
		{`"temperature":0.8`, 400}, {`"stop":["}"]`, 400}, {`"best_of":3`, 400}, {`"suffix":"foo"`, 400},
	} {
		r := httptest.NewRequest(http.MethodPost, "/v1/completions", nil)
		w := httptest.NewRecorder()
		body := `{"prompt":"a","response_format":{"type":"json_schema","json_schema":{"name":"empty","strict":true,"schema":{"type":"object","properties":{},"additionalProperties":false,"required":[]}}},` + tc.extra + "}"
		(&EmbedServer{}).handleLoopedMoECompletion(w, r, "mini", slot, []byte(body))
		if w.Code != tc.status || (w.Code == 200 && !strings.Contains(w.Body.String(), `"text":"{}"`)) || (w.Code != 200 && strings.Contains(w.Body.String(), "data: ")) {
			t.Fatalf("%s: %d %s", tc.extra, w.Code, w.Body)
		}
	}
}
