package eosruntime

import (
	"bufio"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"m31labs.dev/eos/runtime/backend"
)

type fakeRecurrentMoEBatchBackend struct {
	onResidentPrefill func(pos, stepCalls int)
	maxBatch          int
	oomAtActive       int
	stepDelay         time.Duration
	vocabSize         int
	eosToken          int32
	forceArgmax       int32
	hasForceArgmax    bool
	mu                sync.Mutex
	openSessions      int
	maxObservedBatch  int
	stepCalls         int
	needLogitsSeen    int
	lastAcc           int
	lastPos           int
}

type fakeRecurrentMoEBatchSession struct {
	parent *fakeRecurrentMoEBatchBackend
	acc    int
	pos    int
	closed bool
}

func (b *fakeRecurrentMoEBatchBackend) MaxResidentBatch() int { return b.maxBatch }

func (b *fakeRecurrentMoEBatchBackend) StartDeltaNetDecode(_ []backend.DeltaNetBoundary) (backend.DeltaNetDecodeSession, error) {
	return b.openSession()
}

func (b *fakeRecurrentMoEBatchBackend) StartZeroDeltaNetDecode(_ []int) (backend.DeltaNetDecodeSession, error) {
	return b.openSession()
}

func (b *fakeRecurrentMoEBatchBackend) openSession() (backend.DeltaNetDecodeSession, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.oomAtActive > 0 && b.openSessions >= b.oomAtActive {
		return nil, fmt.Errorf("CUDA error 2: out of memory allocating session")
	}
	b.openSessions++
	return &fakeRecurrentMoEBatchSession{parent: b}, nil
}

func (b *fakeRecurrentMoEBatchBackend) LoadDecodePLE(_ int, _ backend.RecurrentMoEDecodePLEWeights) error {
	return nil
}

func (b *fakeRecurrentMoEBatchBackend) nextLogits(acc, pos int) (int32, []float32) {
	logits := make([]float32, b.vocabSize)
	// Deterministic non-EOS cycle over tokens 0..vocabSize-2, with a deterministic EOS trigger on pos == 20.
	var best int32
	if b.hasForceArgmax {
		best = b.forceArgmax
		for i := range logits {
			logits[i] = 1.0 - 0.1*float32(i)
		}
		logits[best] = 1.5
		return best, logits
	}
	if pos == 20 {
		best = b.eosToken
	} else {
		best = int32((acc + pos*3 + 1) % (b.vocabSize - 1))
	}
	for i := range logits {
		logits[i] = -2.0 + 0.1*float32((i+pos)%5)
	}
	logits[best] = 10.0
	return best, logits
}

func (b *fakeRecurrentMoEBatchBackend) StepResidentBatch(items []backend.RecurrentMoEBatchStepItem) ([]backend.RecurrentMoEBatchStepResult, error) {
	if b.stepDelay > 0 {
		time.Sleep(b.stepDelay)
	}
	b.mu.Lock()
	b.stepCalls++
	if len(items) > b.maxObservedBatch {
		b.maxObservedBatch = len(items)
	}
	b.mu.Unlock()

	results := make([]backend.RecurrentMoEBatchStepResult, len(items))
	for i, item := range items {
		s, ok := item.Session.(*fakeRecurrentMoEBatchSession)
		if !ok || s == nil || s.closed {
			return nil, fmt.Errorf("invalid fake session at slot %d", i)
		}
		tokVal := int(math.Round(float64(item.Input[0])))
		s.acc = (s.acc*7 + tokVal + 1) % 97
		s.pos++
		best, logits := b.nextLogits(s.acc, s.pos)
		results[i].GreedyToken = best
		if item.NeedLogits {
			b.mu.Lock()
			b.needLogitsSeen++
			b.mu.Unlock()
			results[i].Logits = logits
		}
	}
	return results, nil
}

func (s *fakeRecurrentMoEBatchSession) ForwardDeltaNetToken(_ int, _, _ []float32) error { return nil }

func (s *fakeRecurrentMoEBatchSession) Close() error {
	s.parent.mu.Lock()
	defer s.parent.mu.Unlock()
	if !s.closed {
		s.closed = true
		s.parent.openSessions--
	}
	return nil
}

func (s *fakeRecurrentMoEBatchSession) LoadIndexedAttentionContext(_ []backend.IndexedAttentionBoundary, _ int) (bool, error) {
	return true, nil
}

func (s *fakeRecurrentMoEBatchSession) ForwardIndexedAttentionToken(_ int, _, _, _ []float32) error {
	return nil
}

func (s *fakeRecurrentMoEBatchSession) StartRoutedDecode(_ []backend.RecurrentMoEDecodePLEBoundary, _ bool) (bool, error) {
	return true, nil
}

func (s *fakeRecurrentMoEBatchSession) ForwardRoutedDecodeToken(streams, _ []float32, _ [][]float32) error {
	tokVal := int(math.Round(float64(streams[0])))
	s.acc = (s.acc*7 + tokVal + 1) % 97
	s.pos++
	s.parent.mu.Lock()
	s.parent.lastAcc = s.acc
	s.parent.lastPos = s.pos
	s.parent.mu.Unlock()
	streams[0] = 1
	return nil
}

func (s *fakeRecurrentMoEBatchSession) ForwardRoutedDecodeGreedy(streams, _ []float32, _ [][]float32) (int32, error) {
	tokVal := int(math.Round(float64(streams[0])))
	s.acc = (s.acc*7 + tokVal + 1) % 97
	s.pos++
	best, _ := s.parent.nextLogits(s.acc, s.pos)
	return best, nil
}

func (s *fakeRecurrentMoEBatchSession) StartResidentPrefill() (bool, error) { return true, nil }

func (s *fakeRecurrentMoEBatchSession) ForwardResidentPrefill(lastStreams, input, _ []float32, _ [][]float32) error {
	for _, v := range input {
		s.acc = (s.acc*7 + int(math.Round(float64(v))) + 1) % 97
		s.pos++
	}
	s.parent.mu.Lock()
	s.parent.lastAcc = s.acc
	s.parent.lastPos = s.pos
	stepCalls := s.parent.stepCalls
	hook := s.parent.onResidentPrefill
	s.parent.mu.Unlock()
	if len(lastStreams) > 0 {
		lastStreams[0] = 1
	}
	if hook != nil {
		hook(s.pos, stepCalls)
	}
	return nil
}

type fakeRecurrentMoEBatchVocabHead struct {
	backend *fakeRecurrentMoEBatchBackend
}

func (h *fakeRecurrentMoEBatchVocabHead) LoadQ4VocabHead(_, _ int, _ []byte, _ []float32) error { return nil }

func (h *fakeRecurrentMoEBatchVocabHead) ForwardVocabHead(logits, _ []float32) error {
	h.backend.mu.Lock()
	acc, pos := h.backend.lastAcc, h.backend.lastPos
	h.backend.mu.Unlock()
	_, src := h.backend.nextLogits(acc, pos)
	copy(logits, src)
	return nil
}

func (h *fakeRecurrentMoEBatchVocabHead) ForwardGreedyVocabHead(_ []float32) (int32, error) {
	h.backend.mu.Lock()
	acc, pos := h.backend.lastAcc, h.backend.lastPos
	h.backend.mu.Unlock()
	best, _ := h.backend.nextLogits(acc, pos)
	return best, nil
}

func newFakeRecurrentMoEBatchTestModel(t *testing.T, fb *fakeRecurrentMoEBatchBackend) (*RecurrentMoETextModel, *HFBPETokenizer) {
	t.Helper()
	tok, err := LoadHFBPETokenizerFromBytes([]byte(`{"model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"d":3,"e":4,"<|im_end|>":5},"merges":[]}}`))
	if err != nil {
		t.Fatal(err)
	}
	linear := func(rows int, values ...float32) *LinearWeight {
		return &LinearWeight{Rows: rows, Cols: 1, Format: WeightFormatF32, F32: values}
	}
	fb.vocabSize = 6
	fb.eosToken = 5
	// Identity mixer: norm=[1], mixDown=0, mixUp=0 -> rmsNorm scales single value to sign(x),
	// wait: we want mixed[0] = streams[0] for ForwardVocabHead! Actually rmsNorm normalizes to 1.0,
	// so use head-friendly encoding OR keep streams[0] in mixer? Look at recurrentMoEResidual.mix:
	// Wait: recurrentMoEResidual.mix outputs sum(weight * stream) where weight = mixUp(mixDown(rmsNorm(streams)))!
	// Even simpler: use streams=1 with norm=[1], mixDown=[0], mixUp=[0] -> wait: what does mix output?
	// Check recurrentMoE_residual.go: if mixDown=0, mixUp=0, then softmax/sigmoid of 0 gives constant weight c,
	// so mixed = c * streams! Let's use norm=[1] and inspect or just use a tiny scale-preserving vocab head.
	// Wait: let's check what TestRecurrentMoEServeFlushesBeforeNextToken uses:
	// mixer: recurrentMoEResidual{norm: []float32{1}, mixDown: linear(1, 0), mixUp: linear(1, 0), streams: 1, eps: 1e-6}
	// When streams=[x], mix outputs x * sigmoid(0) = 0.5*x (or 1.0*x)! Let's read back the exact ratio once.
	decoder := &RecurrentMoETextModel{
		cfg: RecurrentMoETextConfig{
			HiddenSize:      1,
			ResidualStreams: 1,
			EndToken:        5,
			VocabSize:       6,
			MaxPositions:    64,
		},
		mixer:            recurrentMoEResidual{norm: []float32{1}, mixDown: linear(1, 0), mixUp: linear(1, 0), streams: 1, eps: 1e-6},
		vocabHead:        &fakeRecurrentMoEBatchVocabHead{backend: fb},
		prefillBlockSize: 32,
		denseDecode:      fb,
		routedDecode:     fb,
		residentPrefill:  true,
		deviceReadout:    true,
		read: func(_ string, index *int64) (SafeTensorData, error) {
			val := float32(0)
			if index != nil {
				val = float32(*index)
			}
			return SafeTensorData{
				Shape: []int64{1},
				DType: "F32",
				Bytes: binary.LittleEndian.AppendUint32(nil, math.Float32bits(val)),
			}, nil
		},
	}
	return decoder, tok
}

func readSSECompletion(t *testing.T, resp *http.Response) (string, string) {
	t.Helper()
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("unexpected HTTP status %d", resp.StatusCode)
	}
	var text strings.Builder
	var finish string
	sawDone := false
	scanner := bufio.NewScanner(resp.Body)
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		payload := strings.TrimPrefix(line, "data: ")
		if payload == "[DONE]" {
			sawDone = true
			continue
		}
		var ev struct {
			Choices []struct {
				Text         string `json:"text"`
				FinishReason string `json:"finish_reason"`
				Delta        struct {
					Content string `json:"content"`
				} `json:"delta"`
			} `json:"choices"`
		}
		if err := json.Unmarshal([]byte(payload), &ev); err != nil {
			t.Fatalf("unmarshal SSE chunk %q: %v", payload, err)
		}
		for _, ch := range ev.Choices {
			text.WriteString(ch.Text)
			text.WriteString(ch.Delta.Content)
			if ch.FinishReason != "" {
				finish = ch.FinishReason
			}
		}
	}
	if err := scanner.Err(); err != nil {
		t.Fatalf("scan SSE: %v", err)
	}
	if !sawDone {
		t.Fatalf("missing [DONE] marker in SSE stream")
	}
	return text.String(), finish
}

func TestRecurrentMoEBatchSchedulerConcurrentStreamingParity(t *testing.T) {
	type testReq struct {
		prompt    string
		maxTokens int
		temp      float64
		stop      string
	}
	reqs := []testReq{
		{prompt: "a", maxTokens: 1},
		{prompt: "ab", maxTokens: 6},
		{prompt: "abc", maxTokens: 10},
		{prompt: "bcda", maxTokens: 12},
		{prompt: "deab", maxTokens: 8, stop: "bc"},
		{prompt: "cde", maxTokens: 10, temp: 0.7},
	}

	// 1. Collect serial reference outputs (MaxBatch: 1).
	refFB := &fakeRecurrentMoEBatchBackend{maxBatch: 8}
	refDec, tok := newFakeRecurrentMoEBatchTestModel(t, refFB)
	refSrv, err := NewEmbedServer(context.Background(), EmbedServerConfig{RecurrentMoELMs: map[string]RecurrentMoEServerModel{
		"recurrentMoE": {Decoder: refDec, Tokenizer: tok, ActiveBackend: "test_cuda_resident", MaxBatch: 1},
	}})
	if err != nil {
		t.Fatal(err)
	}
	defer refSrv.Close()
	refTS := httptest.NewServer(refSrv.Handler())
	defer refTS.Close()

	refText := make([]string, len(reqs))
	refFinish := make([]string, len(reqs))
	client := &http.Client{Timeout: 10 * time.Second}
	for i, r := range reqs {
		payload := map[string]any{"prompt": r.prompt, "max_tokens": r.maxTokens, "temperature": r.temp, "seed": 42, "stream": true}
		if r.stop != "" {
			payload["stop"] = r.stop
		}
		body, _ := json.Marshal(payload)
		resp, err := client.Post(refTS.URL+"/v1/completions", "application/json", strings.NewReader(string(body)))
		if err != nil {
			t.Fatal(err)
		}
		refText[i], refFinish[i] = readSSECompletion(t, resp)
	}

	// 2. Run all 6 requests concurrently through the continuous batching scheduler (MaxBatch: 8).
	batchFB := &fakeRecurrentMoEBatchBackend{maxBatch: 8, stepDelay: 8 * time.Millisecond}
	batchDec, tok2 := newFakeRecurrentMoEBatchTestModel(t, batchFB)
	batchSrv, err := NewEmbedServer(context.Background(), EmbedServerConfig{RecurrentMoELMs: map[string]RecurrentMoEServerModel{
		"recurrentMoE": {Decoder: batchDec, Tokenizer: tok2, ActiveBackend: "test_cuda_resident", MaxBatch: 8},
	}})
	if err != nil {
		t.Fatal(err)
	}
	defer batchSrv.Close()
	batchTS := httptest.NewServer(batchSrv.Handler())
	defer batchTS.Close()

	gotText := make([]string, len(reqs))
	gotFinish := make([]string, len(reqs))
	gotHeader := make([]string, len(reqs))
	var wg sync.WaitGroup
	for i, r := range reqs {
		wg.Add(1)
		go func() {
			defer wg.Done()
			payload := map[string]any{"prompt": r.prompt, "max_tokens": r.maxTokens, "temperature": r.temp, "seed": 42, "stream": true}
			if r.stop != "" {
				payload["stop"] = r.stop
			}
			body, _ := json.Marshal(payload)
			resp, err := client.Post(batchTS.URL+"/v1/completions", "application/json", strings.NewReader(string(body)))
			if err != nil {
				t.Errorf("req %d failed: %v", i, err)
				return
			}
			gotHeader[i] = resp.Header.Get("X-Eos-Max-Batch")
			gotText[i], gotFinish[i] = readSSECompletion(t, resp)
		}()
	}
	wg.Wait()

	for i := range reqs {
		if gotHeader[i] != "8" {
			t.Fatalf("req %d X-Eos-Max-Batch = %q, want 8", i, gotHeader[i])
		}
		if gotText[i] != refText[i] || gotFinish[i] != refFinish[i] {
			t.Fatalf("req %d parity mismatch: batched=(%q,%q) serial=(%q,%q)", i, gotText[i], gotFinish[i], refText[i], refFinish[i])
		}
	}
	if batchFB.maxObservedBatch < 2 {
		t.Fatalf("expected concurrent lockstep batching (>=2), observed max batch = %d", batchFB.maxObservedBatch)
	}
	if batchFB.openSessions != 0 {
		t.Fatalf("leaked %d device sessions", batchFB.openSessions)
	}
}

func TestRecurrentMoEBatchSchedulerOOMBackpressure(t *testing.T) {
	fb := &fakeRecurrentMoEBatchBackend{maxBatch: 4, oomAtActive: 2, stepDelay: 6 * time.Millisecond}
	dec, tok := newFakeRecurrentMoEBatchTestModel(t, fb)
	srv, err := NewEmbedServer(context.Background(), EmbedServerConfig{RecurrentMoELMs: map[string]RecurrentMoEServerModel{
		"recurrentMoE": {Decoder: dec, Tokenizer: tok, ActiveBackend: "test_cuda_resident", MaxBatch: 4},
	}})
	if err != nil {
		t.Fatal(err)
	}
	defer srv.Close()
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	client := &http.Client{Timeout: 10 * time.Second}
	var wg sync.WaitGroup
	var failed atomic.Int32
	for i := range 5 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			body := fmt.Sprintf(`{"prompt":"%s","max_tokens":5,"stream":true}`, strings.Repeat("a", i+1))
			resp, err := client.Post(ts.URL+"/v1/completions", "application/json", strings.NewReader(body))
			if err != nil {
				t.Errorf("req %d post error: %v", i, err)
				failed.Add(1)
				return
			}
			text, finish := readSSECompletion(t, resp)
			if len(text) != 5 || finish != "length" {
				t.Errorf("req %d got (%q, %q)", i, text, finish)
				failed.Add(1)
			}
		}()
	}
	wg.Wait()
	if failed.Load() != 0 {
		t.Fatalf("%d requests failed under OOM backpressure", failed.Load())
	}
	if fb.maxObservedBatch != 2 {
		t.Fatalf("expected OOM throttle cap at 2 active sessions, got max batch %d", fb.maxObservedBatch)
	}
	if fb.openSessions != 0 {
		t.Fatalf("leaked %d sessions after OOM backpressure", fb.openSessions)
	}
}

func TestRecurrentMoEBatchSchedulerCancelAndScore(t *testing.T) {
	fb := &fakeRecurrentMoEBatchBackend{maxBatch: 4, stepDelay: 12 * time.Millisecond}
	dec, tok := newFakeRecurrentMoEBatchTestModel(t, fb)
	srv, err := NewEmbedServer(context.Background(), EmbedServerConfig{RecurrentMoELMs: map[string]RecurrentMoEServerModel{
		"recurrentMoE": {Decoder: dec, Tokenizer: tok, ActiveBackend: "test_cuda_resident", MaxBatch: 4},
	}})
	if err != nil {
		t.Fatal(err)
	}
	defer srv.Close()
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	client := &http.Client{Timeout: 10 * time.Second}
	var wg sync.WaitGroup

	// 1. Client that cancels mid-stream after reading its first SSE event.
	wg.Add(1)
	go func() {
		defer wg.Done()
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		req, _ := http.NewRequestWithContext(ctx, http.MethodPost, ts.URL+"/v1/completions",
			strings.NewReader(`{"prompt":"ab","max_tokens":15,"stream":true}`))
		req.Header.Set("Content-Type", "application/json")
		resp, err := client.Do(req)
		if err != nil {
			t.Errorf("cancel client failed: %v", err)
			return
		}
		defer resp.Body.Close()
		rd := bufio.NewReader(resp.Body)
		if _, err := rd.ReadString('\n'); err != nil {
			t.Errorf("cancel client first chunk: %v", err)
		}
		cancel()
	}()

	// 2. Sibling completion clients that must finish completely unaffected.
	for i := range 2 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			resp, err := client.Post(ts.URL+"/v1/completions", "application/json",
				strings.NewReader(fmt.Sprintf(`{"prompt":"%s","max_tokens":8,"stream":true}`, strings.Repeat("b", i+1))))
			if err != nil {
				t.Errorf("sibling %d failed: %v", i, err)
				return
			}
			text, finish := readSSECompletion(t, resp)
			if len(text) != 8 || finish != "length" {
				t.Errorf("sibling %d got (%q,%q)", i, text, finish)
			}
		}()
	}

	// 3. Concurrent /v1/score call while batched decoding is active.
	wg.Add(1)
	go func() {
		defer wg.Done()
		time.Sleep(15 * time.Millisecond)
		resp, err := client.Post(ts.URL+"/v1/score", "application/json",
			strings.NewReader(`{"input":"a","continuations":["a","b","c"]}`))
		if err != nil {
			t.Errorf("score failed: %v", err)
			return
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Errorf("score status %d", resp.StatusCode)
		}
	}()

	wg.Wait()
	if err := srv.Close(); err != nil {
		t.Fatalf("close server: %v", err)
	}
	if fb.openSessions != 0 {
		t.Fatalf("leaked %d sessions after cancel + score + close", fb.openSessions)
	}
}

type fakeRecurrentMoEDFlashBatchSession struct {
	*fakeRecurrentMoEBatchSession
	verifyCalls int
	dflashOpen  bool
}

func (s *fakeRecurrentMoEDFlashBatchSession) StartResidentDFlash() (bool, error) {
	s.dflashOpen = true
	return true, nil
}

func (s *fakeRecurrentMoEDFlashBatchSession) CommitDFlashPrefillTaps(_, _ int) error { return nil }

func (s *fakeRecurrentMoEDFlashBatchSession) DraftResidentDFlash(_, _ []float32, count int) ([]int32, []float32, []float32, error) {
	// Propose tokens predicting sequential fakeRecurrentMoEBatchBackend progression from (s.acc, s.pos).
	candIDs := make([]int32, count)
	candLogits := make([]float32, count)
	predHid := make([]float32, count)
	acc, pos := s.acc, s.pos
	best, _ := s.parent.nextLogits(acc, pos)
	for slot := range count {
		acc = (acc*7 + int(best) + 1) % 97
		pos++
		nextTok, _ := s.parent.nextLogits(acc, pos)
		candIDs[slot] = nextTok
		candLogits[slot] = 5.0
		best = nextTok
	}
	return candIDs, candLogits, predHid, nil
}

func (s *fakeRecurrentMoEDFlashBatchSession) VerifyResidentDraft(input, _ []float32, _ [][]float32, draft []int32) ([]int32, error) {
	s.verifyCalls++
	n := len(draft) + 1
	accepted := make([]int32, 0, n)
	for i := range n {
		tokVal := int(math.Round(float64(input[i])))
		s.acc = (s.acc*7 + tokVal + 1) % 97
		s.pos++
		pred, _ := s.parent.nextLogits(s.acc, s.pos)
		accepted = append(accepted, pred)
		if i == len(draft) || pred != draft[i] {
			break
		}
	}
	return accepted, nil
}

type fakeRecurrentMoEDFlashBatchBackend struct {
	*fakeRecurrentMoEBatchBackend
	sessionsMu sync.Mutex
	sessions   []*fakeRecurrentMoEDFlashBatchSession
}

func (b *fakeRecurrentMoEDFlashBatchBackend) StartZeroDeltaNetDecode(layers []int) (backend.DeltaNetDecodeSession, error) {
	raw, err := b.fakeRecurrentMoEBatchBackend.StartZeroDeltaNetDecode(layers)
	if err != nil {
		return nil, err
	}
	s := &fakeRecurrentMoEDFlashBatchSession{fakeRecurrentMoEBatchSession: raw.(*fakeRecurrentMoEBatchSession)}
	b.sessionsMu.Lock()
	b.sessions = append(b.sessions, s)
	b.sessionsMu.Unlock()
	return s, nil
}

func (b *fakeRecurrentMoEDFlashBatchBackend) StartDeltaNetDecode(boundaries []backend.DeltaNetBoundary) (backend.DeltaNetDecodeSession, error) {
	return b.StartZeroDeltaNetDecode(make([]int, len(boundaries)))
}

func TestRecurrentMoEBatchSchedulerDFlashMultiReq(t *testing.T) {
	fb := &fakeRecurrentMoEDFlashBatchBackend{fakeRecurrentMoEBatchBackend: &fakeRecurrentMoEBatchBackend{maxBatch: 4, stepDelay: 5 * time.Millisecond}}
	dec, tok := newFakeRecurrentMoEBatchTestModel(t, fb.fakeRecurrentMoEBatchBackend)
	dec.denseDecode = fb
	dec.routedDecode = fb
	dec.draftRead = dec.read
	sel := &RecurrentMoEDFlashSelector{
		VocabSize: 6, Rank: 1, TopK: 1, OutputMult: 1.0,
		HiddenProj: []float32{0}, PredCodebook: make([]byte, 12), SuccCodebook: make([]byte, 12),
	}
	dec.SetDFlash(sel, 4, 1)
	dec.SetBatchDFlash(true)

	srv, err := NewEmbedServer(context.Background(), EmbedServerConfig{RecurrentMoELMs: map[string]RecurrentMoEServerModel{
		"recurrentMoE": {Decoder: dec, Tokenizer: tok, ActiveBackend: "test_cuda_resident", MaxBatch: 4},
	}})
	if err != nil {
		t.Fatal(err)
	}
	defer srv.Close()
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()
	client := &http.Client{Timeout: 10 * time.Second}

	runPrompt := func(prompt string) (string, string) {
		resp, err := client.Post(ts.URL+"/v1/completions", "application/json",
			strings.NewReader(fmt.Sprintf(`{"prompt":%q,"max_tokens":16,"stream":true,"temperature":0}`, prompt)))
		if err != nil {
			t.Fatal(err)
		}
		return readSSECompletion(t, resp)
	}
	wantA, wantFinA := runPrompt("ab")
	wantB, wantFinB := runPrompt("cd")

	// Launch both concurrently so len(active) > 1 engages batchDFlash round-robin drafting.
	var gotA, finA, gotB, finB string
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		gotA, finA = runPrompt("ab")
	}()
	go func() {
		defer wg.Done()
		gotB, finB = runPrompt("cd")
	}()
	wg.Wait()

	if gotA != wantA || finA != wantFinA {
		t.Fatalf("concurrent req A mismatch: got=(%q,%q) want=(%q,%q)", gotA, finA, wantA, wantFinA)
	}
	if gotB != wantB || finB != wantFinB {
		t.Fatalf("concurrent req B mismatch: got=(%q,%q) want=(%q,%q)", gotB, finB, wantB, wantFinB)
	}
	totalVerify := 0
	for _, s := range fb.sessions {
		totalVerify += s.verifyCalls
	}
	if totalVerify == 0 {
		t.Fatalf("expected concurrent DFlash2 VerifyResidentDraft calls, got 0")
	}
	if err := srv.Close(); err != nil {
		t.Fatalf("close server: %v", err)
	}
	if fb.openSessions != 0 {
		t.Fatalf("leaked %d sessions after batch DFlash test", fb.openSessions)
	}
}

func TestRecurrentMoEBatchSchedulerInterleavesPrefill(t *testing.T) {
	tests := []struct {
		name              string
		interleavePrefill bool
		wantSteps         []int
	}{
		{name: "default", interleavePrefill: false, wantSteps: []int{0, 0, 0}},
		{name: "enabled", interleavePrefill: true, wantSteps: []int{0, 1, 2}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			fb := &fakeRecurrentMoEBatchBackend{maxBatch: 2, vocabSize: 6, eosToken: 5}
			var steps []int
			fb.onResidentPrefill = func(pos, stepCalls int) {
				if pos > 1 {
					steps = append(steps, stepCalls)
				}
			}
			m, tok := newFakeRecurrentMoEBatchTestModel(t, fb)
			m.prefillBlockSize = 2
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			opts := GenerateOptions{Tokenizer: tok}
			req1 := &recurrentMoEBatchReq{ctx: ctx, prompt: []int32{1}, opts: opts, limit: 3, pipe: newRecurrentMoEBatchChunkPipe(false)}
			req2 := &recurrentMoEBatchReq{ctx: ctx, prompt: []int32{1, 2, 3, 4, 1, 2}, opts: opts, limit: 1, pipe: newRecurrentMoEBatchChunkPipe(false)}
			s := &recurrentMoEBatchScheduler{model: m, exec: fb, maxBatch: 2, wake: make(chan struct{}, 1), workerDone: make(chan struct{}), interleavePrefill: tc.interleavePrefill}
			s.pending = []*recurrentMoEBatchReq{req1, req2}
			go s.run()
			defer s.close()
			res1, err := req1.pipe.drain(ctx, nil, nil)
			if err != nil {
				t.Fatalf("first request: %v", err)
			}
			if len(res1.GeneratedTokens) != 3 {
				t.Fatalf("first request generated %d tokens, want 3", len(res1.GeneratedTokens))
			}
			res2, err := req2.pipe.drain(ctx, nil, nil)
			if err != nil {
				t.Fatalf("second request: %v", err)
			}
			if len(res2.GeneratedTokens) != 1 {
				t.Fatalf("second request generated %d tokens, want 1", len(res2.GeneratedTokens))
			}
			// Both schedules must follow the same deterministic fake decoder trace.
			if !slices.Equal(res1.GeneratedTokens, []int32{1, 3, 4}) || !slices.Equal(res2.GeneratedTokens, []int32{1}) {
				t.Fatalf("unexpected tokens: first %v, second %v", res1.GeneratedTokens, res2.GeneratedTokens)
			}
			if !slices.Equal(steps, tc.wantSteps) {
				t.Fatalf("decode steps at prefill blocks = %v, want %v", steps, tc.wantSteps)
			}
			fb.mu.Lock()
			open := fb.openSessions
			fb.mu.Unlock()
			if open != 0 {
				t.Fatalf("leaked sessions: open=%d, want 0", open)
			}
		})
	}
}

func (s *fakeRecurrentMoEBatchSession) Clone() (backend.DeltaNetDecodeSession, error) {
	s.parent.mu.Lock()
	s.parent.openSessions++
	s.parent.mu.Unlock()
	return &fakeRecurrentMoEBatchSession{
		parent: s.parent,
		acc:    s.acc,
		pos:    s.pos,
	}, nil
}

func (s *fakeRecurrentMoEBatchSession) CopyFrom(raw backend.DeltaNetDecodeSession) error {
	src, ok := raw.(*fakeRecurrentMoEBatchSession)
	if !ok {
		return fmt.Errorf("unexpected session type %T", raw)
	}
	s.acc = src.acc
	s.pos = src.pos
	return nil
}

func TestRecurrentMoEBatchSchedulerWithPrefixCache(t *testing.T) {
	fb := &fakeRecurrentMoEBatchBackend{maxBatch: 4, vocabSize: 6, eosToken: 5, stepDelay: 20 * time.Millisecond}
	m, tok := newFakeRecurrentMoEBatchTestModel(t, fb)
	m.prefillBlockSize = 2

	srv, err := NewEmbedServer(context.Background(), EmbedServerConfig{
		RecurrentMoELMs: map[string]RecurrentMoEServerModel{
			"qwen": {
				Decoder:          m,
				Tokenizer:        tok,
				ActiveBackend:    "fake_batch_cache",
				MaxContext:       16,
				MaxBatch:         4,
				PromptCacheBytes: 1 << 20,
			},
		},
	})
	if err != nil {
		t.Fatalf("NewEmbedServer: %v", err)
	}
	slot := srv.recurrentMoELMs["qwen"]
	if slot.batch == nil {
		t.Fatal("expected slot.batch != nil when PromptCacheBytes > 0 and !ContinuationCache")
	}

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	post := func(prompt string, maxTokens int) (int, string, string) {
		body := fmt.Sprintf(`{"model":"qwen","prompt":%q,"max_tokens":%d,"temperature":0}`, prompt, maxTokens)
		resp, err := http.Post(ts.URL+"/v1/completions", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatalf("POST %q: %v", prompt, err)
		}
		defer resp.Body.Close()
		var out struct {
			Choices []struct {
				Text string `json:"text"`
			} `json:"choices"`
		}
		if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
			t.Fatalf("decode %q: %v", prompt, err)
		}
		text := ""
		if len(out.Choices) > 0 {
			text = out.Choices[0].Text
		}
		return resp.StatusCode, resp.Header.Get("X-Eos-Cached-Prompt-Tokens"), text
	}

	// Fire 2 concurrent requests to prove batching stays active alongside prefix caching.
	var wg sync.WaitGroup
	errs := make([]string, 2)
	prompts := []string{"ab", "cd"}
	for i, p := range prompts {
		wg.Add(1)
		go func(idx int, prompt string) {
			defer wg.Done()
			code, _, _ := post(prompt, 4)
			if code != http.StatusOK {
				errs[idx] = fmt.Sprintf("status=%d", code)
			}
		}(i, p)
	}
	wg.Wait()
	for i, e := range errs {
		if e != "" {
			t.Fatalf("round 1 req %d failed: %s", i, e)
		}
	}
	fb.mu.Lock()
	maxObs := fb.maxObservedBatch
	fb.mu.Unlock()
	if maxObs < 2 {
		t.Fatalf("maxObservedBatch = %d, want >= 2", maxObs)
	}

	// Follow-up extending prompt "ab" must hit cached resident prefix tokens > 0.
	code, cached, _ := post("aba", 2)
	if code != http.StatusOK {
		t.Fatalf("round 2 status = %d, want 200", code)
	}
	if cached == "" || cached == "0" {
		t.Fatalf("expected X-Eos-Cached-Prompt-Tokens > 0 on follow-up turn, got %q", cached)
	}

	if err := srv.Close(); err != nil {
		t.Fatalf("close server: %v", err)
	}
	fb.mu.Lock()
	open := fb.openSessions
	fb.mu.Unlock()
	if open != 0 {
		t.Fatalf("leaked %d sessions after close", open)
	}
}

func TestRecurrentMoEBatchSchedulerLogitPenalties(t *testing.T) {
	fb := &fakeRecurrentMoEBatchBackend{maxBatch: 4, vocabSize: 6, eosToken: 5, hasForceArgmax: true, forceArgmax: 0}
	m, tok := newFakeRecurrentMoEBatchTestModel(t, fb)
	srv, err := NewEmbedServer(context.Background(), EmbedServerConfig{
		RecurrentMoELMs: map[string]RecurrentMoEServerModel{
			"qwen": {
				Decoder:       m,
				Tokenizer:     tok,
				ActiveBackend: "fake_batch_penalty",
				MaxContext:    16,
				MaxBatch:      4,
			},
		},
	})
	if err != nil {
		t.Fatalf("NewEmbedServer: %v", err)
	}
	defer srv.Close()
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	post := func(payload string) (int, string) {
		resp, err := http.Post(ts.URL+"/v1/completions", "application/json", strings.NewReader(payload))
		if err != nil {
			t.Fatalf("POST: %v", err)
		}
		defer resp.Body.Close()
		var out struct {
			Choices []struct {
				Text string `json:"text"`
			} `json:"choices"`
		}
		if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
			return resp.StatusCode, ""
		}
		if len(out.Choices) == 0 {
			return resp.StatusCode, ""
		}
		return resp.StatusCode, out.Choices[0].Text
	}

	// Zero-penalty greedy stays on fast path (NeedLogits=false) and repeats token 0 ("a").
	code, txt := post(`{"model":"qwen","prompt":"b","max_tokens":4,"temperature":0}`)
	if code != http.StatusOK || txt != "aaaa" {
		t.Fatalf("greedy baseline: code=%d text=%q, want 200 \"aaaa\"", code, txt)
	}
	fb.mu.Lock()
	if fb.needLogitsSeen != 0 {
		fb.mu.Unlock()
		t.Fatalf("expected greedy zero-penalty to skip full logits, got needLogitsSeen=%d", fb.needLogitsSeen)
	}
	fb.mu.Unlock()

	// Presence penalty even at temperature=0 requests full logits and breaks repetition.
	code, txt = post(`{"model":"qwen","prompt":"b","max_tokens":4,"temperature":0,"presence_penalty":1.5}`)
	if code != http.StatusOK {
		t.Fatalf("presence_penalty status = %d, want 200", code)
	}
	if txt == "aaaa" || len(txt) != 4 {
		t.Fatalf("presence_penalty failed to break repetition: got %q", txt)
	}
	fb.mu.Lock()
	if fb.needLogitsSeen == 0 {
		fb.mu.Unlock()
		t.Fatalf("expected presence_penalty to request full logits")
	}
	fb.mu.Unlock()

	// Out-of-range penalties must be rejected with HTTP 400.
	if code, _ := post(`{"model":"qwen","prompt":"b","max_tokens":2,"presence_penalty":2.5}`); code != http.StatusBadRequest {
		t.Fatalf("invalid presence_penalty status = %d, want 400", code)
	}
	if code, _ := post(`{"model":"qwen","prompt":"b","max_tokens":2,"repetition_penalty":-1}`); code != http.StatusBadRequest {
		t.Fatalf("invalid repetition_penalty status = %d, want 400", code)
	}
}
