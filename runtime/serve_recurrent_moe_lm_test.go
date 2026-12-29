package eosruntime

import (
	"bufio"
	"context"
	"encoding/binary"
	"encoding/json"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestRecurrentMoEServePagedBatchCapacity(t *testing.T) {
	fb := &fakeRecurrentMoEBatchBackend{maxBatch: 4, vocabSize: 6, eosToken: 5}
	decoder, tok := newFakeRecurrentMoEBatchTestModel(t, fb)
	open := func(n int) (map[string]*recurrentMoELMSlot, error) {
		return openRecurrentMoELMSlots(map[string]RecurrentMoEServerModel{
			"max": {Decoder: decoder, Tokenizer: tok, ActiveBackend: "cuda_paged", MaxBatch: n},
		})
	}
	auto, err := open(0)
	if err != nil {
		t.Fatal(err)
	}
	if sched := auto["max"].batch; sched != nil {
		sched.close()
		t.Fatal("paged CUDA must default to serial serving")
	}
	if _, err := open(5); err == nil || !strings.Contains(err.Error(), "mapped backend supports 4") {
		t.Fatalf("batch above mapped capacity: %v", err)
	}
	decoder.deviceReadout = false
	if _, err := open(2); err == nil || !strings.Contains(err.Error(), "mapped backend supports 1") {
		t.Fatalf("missing batch executor: %v", err)
	}
	decoder.deviceReadout = true
	slots, err := open(2)
	if err != nil {
		t.Fatal(err)
	}
	sched := slots["max"].batch
	if sched == nil {
		t.Fatal("expected an active batch scheduler")
	}
	defer sched.close()
	if decoder.batch != sched || sched.maxBatch != 2 {
		t.Fatalf("decoder scheduler attached=%t, limit=%d", decoder.batch == sched, sched.maxBatch)
	}
}

func TestRecurrentMoEServePagedForkLimit(t *testing.T) {
	for _, tc := range []struct {
		name                                string
		maxBatch, samples, status, branches int
		completion                          bool
	}{
		{"serial-default", 0, 0, 400, 0, false},
		{"serial-explicit", 1, 4, 400, 0, true},
		{"reason-default", 2, 0, 200, 2, false},
		{"reason-excess", 2, 4, 400, 0, false},
		{"completion-default", 2, 0, 200, 2, true},
		{"completion-clamp", 2, 4, 200, 2, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			fb := &fakeTTCBatchBackend{maxBatch: 8}
			decoder, tok := newFakeTTCTestModel(t, fb)
			slots, err := openRecurrentMoELMSlots(map[string]RecurrentMoEServerModel{
				"max": {Decoder: decoder, Tokenizer: tok, ActiveBackend: "cuda_paged", MaxBatch: tc.maxBatch},
			})
			if err != nil {
				t.Fatal(err)
			}
			slot := slots["max"]
			defer slot.close()
			server := &EmbedServer{recurrentMoELMs: slots, defaultAlias: "max"}
			rec := httptest.NewRecorder()
			body, _ := json.Marshal(map[string]any{"model": "max", "prompt": "abc", "max_tokens": 4, "samples": tc.samples, "verifier": "logprob"})
			req := httptest.NewRequest("POST", "/v1/reason", strings.NewReader(string(body)))
			if tc.completion {
				server.handleRecurrentMoECompletionTTC(rec, req, "max", slot, false, tok.Encode("abc"), recurrentMoECompletionRequest{Samples: tc.samples, Verifier: "logprob"}, 4, nil, nil)
			} else {
				server.handleRecurrentMoEReason(rec, req)
			}
			if rec.Code != tc.status {
				t.Fatalf("status=%d want %d, body %s", rec.Code, tc.status, rec.Body.String())
			}
			fb.mu.Lock()
			defer fb.mu.Unlock()
			if fb.cloneCalls != max(0, tc.branches-1) || fb.maxObservedBatch > tc.branches || (tc.branches == 0 && fb.prefillCalls != 0) {
				t.Fatalf("clones=%d observed=%d prefills=%d, expected %d branches", fb.cloneCalls, fb.maxObservedBatch, fb.prefillCalls, tc.branches)
			}
		})
	}
}

func TestRecurrentMoEServePagedProbeBudget(t *testing.T) {
	fb := &fakeTTCBatchBackend{maxBatch: 8}
	decoder, tok := newFakeTTCTestModel(t, fb)
	decoder.pagedBatchLimit.Store(2)
	opts := RecurrentMoETTCOptions{Tokenizer: tok, Mode: RecurrentMoETTCTreeSearch, MaxNewTokens: 24, StepTokens: 8, StepVerifier: RecurrentMoETTCVerifySelf}
	if _, err := decoder.GenerateTTC(context.Background(), tok.Encode("abc"), opts); err == nil || !strings.Contains(err.Error(), "at least 3") || fb.prefillCalls != 0 {
		t.Fatalf("probe exceeded paged capacity, err=%v prefills=%d", err, fb.prefillCalls)
	}
	decoder.pagedBatchLimit.Store(3)
	result, err := decoder.GenerateTTC(context.Background(), tok.Encode("abc"), opts)
	if err != nil || result.Stats.Samples != 2 || fb.cloneCalls > 2 {
		t.Fatalf("expected two candidates and at most one probe, err=%v samples=%d clones=%d", err, result.Stats.Samples, fb.cloneCalls)
	}
}

func TestRecurrentMoEServePagedDuplicateDecoder(t *testing.T) {
	for _, tc := range []struct {
		backend string
		limit   int
	}{
		{"cuda_paged", 2},
		{"cuda_paged", 1},
		{"cuda", 2},
	} {
		d, tok := newFakeTTCTestModel(t, &fakeTTCBatchBackend{maxBatch: 4})
		slots, err := openRecurrentMoELMSlots(map[string]RecurrentMoEServerModel{
			"max":   {Decoder: d, Tokenizer: tok, ActiveBackend: "cuda_paged", MaxBatch: 2},
			"alias": {Decoder: d, Tokenizer: tok, ActiveBackend: tc.backend, MaxBatch: tc.limit},
		})
		for _, slot := range slots {
			slot.close()
		}
		if err == nil || !strings.Contains(err.Error(), "cannot be shared") || d.batch != nil || d.pagedBatchLimit.Load() != 0 {
			t.Fatalf("duplicate %s alias with limit %d changed the decoder or was accepted: %v", tc.backend, tc.limit, err)
		}
	}
}

func TestRecurrentMoEServePagedStartupAtomic(t *testing.T) {
	d, tok := newFakeTTCTestModel(t, &fakeTTCBatchBackend{maxBatch: 4})
	other, _ := newFakeTTCTestModel(t, &fakeTTCBatchBackend{maxBatch: 1})
	_, err := openRecurrentMoELMSlots(map[string]RecurrentMoEServerModel{
		"valid":   {Decoder: d, Tokenizer: tok, ActiveBackend: "cuda_paged", MaxBatch: 2},
		"invalid": {Decoder: other, Tokenizer: tok, ActiveBackend: "cuda_paged", MaxBatch: 2},
	})
	if err == nil || d.batch != nil || d.pagedBatchLimit.Load() != 0 || other.batch != nil || other.pagedBatchLimit.Load() != 0 {
		t.Fatalf("partial server startup changed a decoder, err=%v", err)
	}
}

func TestRecurrentMoEServeFlushesBeforeNextToken(t *testing.T) {
	tok, err := LoadHFBPETokenizerFromBytes([]byte(`{"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}}`))
	if err != nil {
		t.Fatal(err)
	}
	allowDecode := make(chan struct{})
	var release sync.Once
	defer release.Do(func() { close(allowDecode) })
	linear := func(rows int, values ...float32) *LinearWeight {
		return &LinearWeight{Rows: rows, Cols: 1, Format: WeightFormatF32, F32: values}
	}
	decoder := &RecurrentMoETextModel{cfg: RecurrentMoETextConfig{HiddenSize: 1, ResidualStreams: 1, EndToken: 2, VocabSize: 3, MaxPositions: 8},
		mixer: recurrentMoEResidual{norm: []float32{1}, mixDown: linear(1, 0), mixUp: linear(1, 0), streams: 1, eps: 1e-6},
		head:  linear(3, 0, 1, 0),
		read: func(_ string, index *int64) (SafeTensorData, error) {
			if *index == 1 {
				select {
				case <-allowDecode:
				case <-time.After(3 * time.Second):
					return SafeTensorData{}, context.DeadlineExceeded
				}
			}
			return SafeTensorData{Shape: []int64{1}, DType: "F32", Bytes: binary.LittleEndian.AppendUint32(nil, math.Float32bits(1))}, nil
		},
	}
	s, err := NewEmbedServer(context.Background(), EmbedServerConfig{RecurrentMoELMs: map[string]RecurrentMoEServerModel{
		"recurrentMoE": {Decoder: decoder, Tokenizer: tok, ActiveBackend: "test_native"},
	}})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	ts := httptest.NewServer(s.Handler())
	defer ts.Close()
	client := &http.Client{Timeout: 6 * time.Second}
	resp, err := client.Post(ts.URL+"/v1/completions", "application/json", strings.NewReader(`{"prompt":"a","max_tokens":2,"stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	reader := bufio.NewReader(resp.Body)
	line, err := reader.ReadString('\n')
	if err != nil || resp.StatusCode != http.StatusOK || !strings.Contains(line, `"text":"b"`) {
		t.Fatalf("first completion event = %q, status %d, err %v", line, resp.StatusCode, err)
	}
	release.Do(func() { close(allowDecode) })
	rest, err := io.ReadAll(reader)
	if err != nil || !strings.Contains(string(rest), `"finish_reason":"length"`) || !strings.Contains(string(rest), "data: [DONE]") {
		t.Fatalf("final completion events = %q, err %v", rest, err)
	}
}

func TestRecurrentMoEServeScoresVocabularyAndSequence(t *testing.T) {
	tok, err := LoadHFBPETokenizerFromBytes([]byte(`{"model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2},"merges":[]}}`))
	if err != nil {
		t.Fatal(err)
	}
	linear := func(rows int, values ...float32) *LinearWeight {
		return &LinearWeight{Rows: rows, Cols: 1, Format: WeightFormatF32, F32: values}
	}
	decoder := &RecurrentMoETextModel{cfg: RecurrentMoETextConfig{HiddenSize: 1, ResidualStreams: 1, VocabSize: 3, MaxPositions: 8},
		mixer: recurrentMoEResidual{norm: []float32{1}, mixDown: linear(1, 0), mixUp: linear(1, 0), streams: 1, eps: 1e-6},
		head:  linear(3, 0, 1, -1),
		read: func(_ string, _ *int64) (SafeTensorData, error) {
			return SafeTensorData{Shape: []int64{1}, DType: "F32", Bytes: binary.LittleEndian.AppendUint32(nil, math.Float32bits(1))}, nil
		},
	}
	s, err := NewEmbedServer(context.Background(), EmbedServerConfig{RecurrentMoELMs: map[string]RecurrentMoEServerModel{
		"recurrentMoE": {Decoder: decoder, Tokenizer: tok, ActiveBackend: "test_native"},
	}})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	handler := s.Handler()
	type response struct {
		Tokens   int       `json:"input_tokens"`
		LogProbs []float64 `json:"logprobs"`
	}
	score := func(body string, status int) (result response) {
		t.Helper()
		w := httptest.NewRecorder()
		handler.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/score", strings.NewReader(body)))
		if w.Code != status {
			t.Fatalf("score %s returned HTTP %d: %s", body, w.Code, w.Body)
		}
		if status == http.StatusOK {
			if err := json.Unmarshal(w.Body.Bytes(), &result); err != nil {
				t.Fatal(err)
			}
		}
		return result
	}
	choices := score(`{"input":"a","continuations":["a","b","c"]}`, http.StatusOK)
	if choices.Tokens != 1 || len(choices.LogProbs) != 3 {
		t.Fatalf("next-token scores = %+v", choices)
	}
	a, b, c := choices.LogProbs[0], choices.LogProbs[1], choices.LogProbs[2]
	if b <= a || a <= c || math.Abs(math.Exp(a)+math.Exp(b)+math.Exp(c)-1) > 1e-12 {
		t.Fatalf("next-token log probabilities = %v", choices.LogProbs)
	}
	sequence := score(`{"model":"recurrentMoE","input":"abc"}`, http.StatusOK)
	if sequence.Tokens != 3 || len(sequence.LogProbs) != 2 || sequence.LogProbs[0] != b || sequence.LogProbs[1] != c {
		t.Fatalf("teacher-forced scores = %+v", sequence)
	}
	score(`{"input":"a","continuations":["ab"]}`, http.StatusBadRequest)
	score(`{"model":"other","input":"ab"}`, http.StatusNotFound)
}

func TestRecurrentMoEServeReusesPromptState(t *testing.T) {
	tok, err := LoadHFBPETokenizerFromBytes([]byte(`{"model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2},"merges":[]}}`))
	if err != nil {
		t.Fatal(err)
	}
	linear := func(rows int, values ...float32) *LinearWeight {
		return &LinearWeight{Rows: rows, Cols: 1, Format: WeightFormatF32, F32: values}
	}
	reads := 0
	decoder := &RecurrentMoETextModel{cfg: RecurrentMoETextConfig{HiddenSize: 1, ResidualStreams: 1, VocabSize: 3, EndToken: 2, MaxPositions: 8},
		mixer: recurrentMoEResidual{norm: []float32{1}, mixDown: linear(1, 0), mixUp: linear(1, 0), streams: 1, eps: 1e-6},
		head:  linear(3, 0, 1, 0),
		read: func(_ string, _ *int64) (SafeTensorData, error) {
			reads++
			return SafeTensorData{Shape: []int64{1}, DType: "F32", Bytes: binary.LittleEndian.AppendUint32(nil, math.Float32bits(1))}, nil
		},
	}
	s, err := NewEmbedServer(context.Background(), EmbedServerConfig{RecurrentMoELMs: map[string]RecurrentMoEServerModel{
		"recurrentMoE": {Decoder: decoder, Tokenizer: tok, ActiveBackend: "test_native", PromptCacheBytes: 1024},
	}})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	handler := s.Handler()
	for _, tc := range []struct {
		prompt, cached string
		reads          int
	}{
		{"aaaab", "", 6},
		{"aaaab", "5", 1},
		{"aaaac", "4", 2},
		{"aaaaca", "5", 2},
		{"baaaa", "", 6},
	} {
		reads = 0
		w := httptest.NewRecorder()
		body, err := json.Marshal(recurrentMoECompletionRequest{Prompt: tc.prompt, MaxTokens: 2})
		if err != nil {
			t.Fatal(err)
		}
		handler.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(string(body))))
		if w.Code != http.StatusOK || !strings.Contains(w.Body.String(), `"text":"bb"`) ||
			w.Header().Get("X-Eos-Cached-Prompt-Tokens") != tc.cached || reads != tc.reads {
			t.Fatalf("prompt %q returned HTTP %d, cache hits %q, reads %d, body %s", tc.prompt, w.Code,
				w.Header().Get("X-Eos-Cached-Prompt-Tokens"), reads, w.Body.String())
		}
	}
}
