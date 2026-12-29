package glimmerserve

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	eosruntime "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/museglimmer"
)

type mockBatchEngine struct {
	mu       sync.Mutex
	maxSlots int
	maxBatch int
	stepCall int
	genCall  int
	lastOpts museglimmer.GenerateOptions
	tokIDs   map[int]int
}

func (m *mockBatchEngine) Config() museglimmer.Config { return museglimmer.DefaultGlimmer15Config() }
func (m *mockBatchEngine) Stats() museglimmer.GenerateStats {
	return museglimmer.GenerateStats{DeviceName: "mock-batch", GPULayers: 52, MaxBatchSlots: m.maxSlots}
}
func (m *mockBatchEngine) Reset()                              {}
func (m *mockBatchEngine) ForwardToken(int) ([]float32, error) { return nil, nil }
func (m *mockBatchEngine) ForwardTokenGreedy(int) (int, error) { return 1, nil }
func (m *mockBatchEngine) Close() error                        { return nil }
func (m *mockBatchEngine) Generate(_ []int, opts museglimmer.GenerateOptions) ([]int, museglimmer.GenerateStats, error) {
	m.mu.Lock()
	m.genCall++
	m.lastOpts = opts
	m.mu.Unlock()
	st := m.Stats()
	if opts.Drafter != nil && opts.SpeculateLookup {
		st.SpecRounds = 2
		st.MeanCommitsPerRound = 6.5
	}
	return []int{glimmerEOT}, st, nil
}
func (m *mockBatchEngine) MaxBatchSlots() int  { return m.maxSlots }
func (m *mockBatchEngine) SlotContextCap() int { return 8192 }
func (m *mockBatchEngine) ResetSlot(slot int) {
	m.mu.Lock()
	delete(m.tokIDs, slot)
	m.mu.Unlock()
}
func (m *mockBatchEngine) PrefillSlot(slot int, promptIDs []int, overrides map[int][]float32) (int, error) {
	m.mu.Lock()
	if m.tokIDs == nil {
		m.tokIDs = map[int]int{}
	}
	m.tokIDs[slot] = 1
	m.mu.Unlock()
	time.Sleep(5 * time.Millisecond)
	return 100 + slot, nil
}
func (m *mockBatchEngine) StepBatchSlots(slots []int, tokenIDs []int) ([]int, error) {
	m.mu.Lock()
	m.stepCall++
	if len(slots) > m.maxBatch {
		m.maxBatch = len(slots)
	}
	out := make([]int, len(slots))
	for i, s := range slots {
		m.tokIDs[s]++
		if m.tokIDs[s] >= 4 {
			out[i] = glimmerEOT
		} else {
			out[i] = 100 + s
		}
	}
	m.mu.Unlock()
	time.Sleep(2 * time.Millisecond)
	return out, nil
}

func TestChatMessageMultimodalUnmarshal(t *testing.T) {
	raw := `{"role":"user","content":[{"type":"text","text":"Describe this"},{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}]}`
	var m chatMessage
	if err := json.Unmarshal([]byte(raw), &m); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if m.Content != "Describe this" || len(m.ImageURLs) != 1 {
		t.Fatalf("unexpected message: %+v", m)
	}
}

func TestFormatChatMessagesFullPlacesImageTokensInUserTurn(t *testing.T) {
	msgs := []chatMessage{
		{Role: "system", Content: "Be concise."},
		{Role: "user", Content: "What is this?", ImageURLs: []string{"data:image/png;base64,AA==", "data:image/png;base64,BB=="}},
	}
	rendered := formatChatMessagesFull(msgs, "off", nil, toolChoiceSpec{mode: "none"}, nil)
	want := "<|start|>user<|message|><|image_start|><|patch|><|image_end|><|image_start|><|patch|><|image_end|>What is this?<|eot|>"
	if !strings.Contains(rendered, want) {
		t.Fatalf("rendered prompt missing image wrapper:\nwant substring: %s\ngot: %s", want, rendered)
	}
	if strings.Index(rendered, "Be concise.") > strings.Index(rendered, "<|image_start|>") {
		t.Fatalf("system prefix must precede image tokens: %s", rendered)
	}
}

func TestBatcherSkipsSingleSpecWhenOverridesPresent(t *testing.T) {
	eng := &mockBatchEngine{maxSlots: 2}
	b := newServeBatcherWithDrafter(eng, 2, mockDrafter{})
	defer b.close()
	res := b.submit(&batchRequest{
		promptIDs:   []int{1, 200092, 2},
		overrides:   map[int][]float32{1: {0.1, 0.2}},
		maxTokens:   2,
		temperature: 0,
	})
	if res.err != nil {
		t.Fatalf("submit failed: %v", res.err)
	}
	if len(res.tokens) == 0 {
		t.Fatalf("expected generated tokens")
	}
	eng.mu.Lock()
	defer eng.mu.Unlock()
	if eng.genCall != 0 || eng.stepCall == 0 {
		t.Fatalf("expected multimodal request with overrides to bypass single-spec Generate; got genCall=%d stepCall=%d", eng.genCall, eng.stepCall)
	}
}

func TestServeContinuousBatchingConcurrent(t *testing.T) {
	eng := &mockBatchEngine{maxSlots: 4}
	// Minimal mock tokenizer built via test helper or empty vocab? Load real dir if present else skip.
	const modelDir = "/home/draco/work/eos/datasets/muse-glimmer-1.5-30b-nvfp4"
	tok, err := eosruntime.LoadHFBPETokenizerFromDir(modelDir)
	if err != nil {
		t.Skipf("tokenizer unavailable: %v", err)
	}
	mux := newServeMuxWithOptions("muse-glimmer-test", eng, tok, 4, "")
	srv := httptest.NewServer(mux)
	defer srv.Close()

	var wg sync.WaitGroup
	errs := make(chan error, 4)
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			body := `{"model":"muse-glimmer-test","messages":[{"role":"user","content":"hi"}],"max_tokens":6,"stream":` +
				func() string {
					if idx%2 == 0 {
						return "true"
					}
					return "false"
				}() + `}`
			resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
			if err != nil {
				errs <- err
				return
			}
			defer resp.Body.Close()
			if resp.StatusCode != 200 {
				var b bytes.Buffer
				_, _ = b.ReadFrom(resp.Body)
				errs <- http.ErrAbortHandler
				t.Errorf("req %d status %d: %s", idx, resp.StatusCode, b.String())
			}
		}(i)
	}
	wg.Wait()
	close(errs)
	for e := range errs {
		t.Fatalf("concurrent request failed: %v", e)
	}
	eng.mu.Lock()
	steps, maxB := eng.stepCall, eng.maxBatch
	eng.mu.Unlock()
	t.Logf("continuous batching: total_steps=%d max_concurrent_batch=%d", steps, maxB)
	if steps == 0 {
		t.Fatalf("expected StepBatchSlots to be called")
	}
	for _, stream := range []bool{true, false} {
		for limit, want := range map[int]string{1: "length", 3: "length", 4: "stop", 5: "stop"} {
			body, err := json.Marshal(map[string]any{
				"messages":   []map[string]string{{"role": "user", "content": "hi"}},
				"max_tokens": limit, "stream": stream,
			})
			if err != nil {
				t.Fatal(err)
			}
			w := httptest.NewRecorder()
			mux.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body)))
			if w.Code != http.StatusOK || !strings.Contains(w.Body.String(), `"finish_reason":"`+want+`"`) {
				t.Fatalf("stream %v limit %d: got %s, want %s", stream, limit, w.Body, want)
			}
		}
	}
}

func TestFinishReason(t *testing.T) {
	for _, tc := range []struct {
		ids  []int
		want string
	}{
		{[]int{1, 2}, "length"},
		{[]int{1, glimmerEOT}, "stop"},
		{[]int{1, glimmerEOM}, "stop"},
		{[]int{1, glimmerEOS}, "stop"},
		{[]int{1}, "stop"},
		{nil, "stop"},
	} {
		if got := (batchResult{tokens: tc.ids}).finishReason(2, directStops); got != tc.want {
			t.Fatalf("%v: got %s, want %s", tc.ids, got, tc.want)
		}
	}
}

func TestSlotStatsChargeFirstTokenToPrefill(t *testing.T) {
	start := time.Unix(0, 0)
	a := activeSlotState{req: &batchRequest{promptIDs: make([]int, 12)}, gen: []int{1}, start: start, first: start.Add(500 * time.Millisecond)}
	base := museglimmer.GenerateStats{GeneratedTokens: 10, DecodeMS: 30, DecodeTokPerSec: 8}
	first := a.stats(base, a.first)
	if first.PromptTokens != 12 || first.GeneratedTokens != 1 || first.PrefillMS != 500 || first.PrefillTokPerSec != 24 || first.DecodeMS != 0 || first.DecodeTokPerSec != 0 {
		t.Fatalf("first token %+v", first)
	}
	a.gen = append(a.gen, 2, 3, 4)
	full := a.stats(base, a.first.Add(250*time.Millisecond))
	if full.GeneratedTokens != 4 || full.DecodeMS != 250 || full.DecodeTokPerSec != 12 {
		t.Fatalf("full reply %+v", full)
	}
}

type mockDrafter struct{}

func (mockDrafter) TargetLayerIDs() []int { return []int{1, 13, 25, 37, 49} }
func (mockDrafter) Propose([]float32, [][]float32, []int, int) []int {
	return []int{7}
}

func TestServeSingleGreedyUsesDrafterAndConcurrentBatches(t *testing.T) {
	eng := &mockBatchEngine{maxSlots: 4}
	const modelDir = "/home/draco/work/eos/datasets/muse-glimmer-1.5-30b-nvfp4"
	tok, err := eosruntime.LoadHFBPETokenizerFromDir(modelDir)
	if err != nil {
		t.Skipf("tokenizer unavailable: %v", err)
	}
	mux := newServeMuxWithDrafter("muse-glimmer-test", eng, tok, 4, "", mockDrafter{})

	// 1. Single greedy request routes through speculative Generate.
	body := `{"model":"muse-glimmer-test","messages":[{"role":"user","content":"hi"}],"max_tokens":6,"temperature":0}`
	w := httptest.NewRecorder()
	mux.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)))
	if w.Code != http.StatusOK {
		t.Fatalf("single greedy status %d: %s", w.Code, w.Body.String())
	}
	if !strings.Contains(w.Body.String(), `"spec_rounds":2`) {
		t.Fatalf("expected spec_rounds in eos_stats, got %s", w.Body.String())
	}
	eng.mu.Lock()
	if eng.genCall != 1 || !eng.lastOpts.SpeculateLookup || !eng.lastOpts.ReusePrefix || eng.lastOpts.Drafter == nil || eng.stepCall != 0 {
		t.Fatalf("expected 1 speculative+reuse Generate and 0 StepBatchSlots, got gen=%d spec=%v reuse=%v drafter=%v steps=%d",
			eng.genCall, eng.lastOpts.SpeculateLookup, eng.lastOpts.ReusePrefix, eng.lastOpts.Drafter != nil, eng.stepCall)
	}
	eng.mu.Unlock()

	// 2. targetVRAMCapForDFlash reserves ~0.08 GiB for shared-staging auto on <17.5 GiB.
	if got := targetVRAMCapForDFlash(12.0, "auto", true); got < 11.9 || got > 11.93 {
		t.Fatalf("targetVRAMCapForDFlash(12, auto) = %.3f, want ~11.92", got)
	}
	if got := targetVRAMCapForDFlash(24.0, "auto", true); got < 22.2 || got > 22.25 {
		t.Fatalf("targetVRAMCapForDFlash(24, auto) = %.3f, want ~22.24", got)
	}
}

type mockReuseBatchEngine struct {
	mockBatchEngine
	lastReuse int
	lastSlot  int
	reuseCall int
	resetCall int
}

func (m *mockReuseBatchEngine) SlotSlidingCap() int { return 2048 }
func (m *mockReuseBatchEngine) ResetSlot(slot int) {
	m.mu.Lock()
	m.resetCall++
	m.mu.Unlock()
	m.mockBatchEngine.ResetSlot(slot)
}
func (m *mockReuseBatchEngine) PrefillSlotReuse(slot int, promptIDs []int, reuse int, overrides map[int][]float32) (int, error) {
	m.mu.Lock()
	m.reuseCall++
	m.lastReuse = reuse
	m.lastSlot = slot
	if m.tokIDs == nil {
		m.tokIDs = map[int]int{}
	}
	m.tokIDs[slot] = 1
	m.mu.Unlock()
	return 100 + slot, nil
}

func TestServeBatcherSlotPrefixReuseAndInvalidation(t *testing.T) {
	eng := &mockReuseBatchEngine{mockBatchEngine: mockBatchEngine{maxSlots: 2}}
	sb := newServeBatcherWithDrafter(eng, 2, mockDrafter{})
	defer sb.close()

	// Turn 1 (temperature > 0 routes through multi-slot batcher, populating slot affinity).
	r1 := sb.submit(&batchRequest{promptIDs: []int{10, 20, 30, 40}, maxTokens: 3, temperature: 0.7})
	if r1.err != nil {
		t.Fatalf("turn 1: %v", r1.err)
	}
	if r1.stats.PrefixCachedTokens != 0 {
		t.Fatalf("turn 1 expected 0 cached, got %d", r1.stats.PrefixCachedTokens)
	}

	// Turn 2 shares prompt [10,20,30,40] + 2 generated KV tokens.
	t2Prompt := append(append([]int(nil), 10, 20, 30, 40), r1.tokens[0], r1.tokens[1], 55)
	r2 := sb.submit(&batchRequest{promptIDs: t2Prompt, maxTokens: 2, temperature: 0.7})
	if r2.err != nil {
		t.Fatalf("turn 2: %v", r2.err)
	}
	if r2.stats.PrefixCachedTokens != 6 {
		t.Fatalf("turn 2 expected 6 cached tokens (4 prompt + 2 gen KV), got %d", r2.stats.PrefixCachedTokens)
	}
	eng.mu.Lock()
	if eng.reuseCall != 1 || eng.lastReuse != 6 || eng.resetCall != 0 {
		t.Fatalf("unexpected reuse state: reuseCall=%d lastReuse=%d resetCall=%d", eng.reuseCall, eng.lastReuse, eng.resetCall)
	}
	eng.mu.Unlock()

	// Single greedy DFlash-2 request clears slot prefix table so shared KV cannot go stale.
	r3 := sb.submit(&batchRequest{promptIDs: []int{10, 20, 30, 40}, maxTokens: 2, temperature: 0})
	if r3.err != nil {
		t.Fatalf("single greedy: %v", r3.err)
	}
	eng.mu.Lock()
	if !eng.lastOpts.ReusePrefix {
		t.Fatalf("expected ReusePrefix=true on single greedy DFlash-2")
	}
	eng.mu.Unlock()

	// Turn 4 after single greedy must NOT reuse cleared slot prefixes.
	r4 := sb.submit(&batchRequest{promptIDs: []int{10, 20, 30, 40, 55}, maxTokens: 2, temperature: 0.7})
	if r4.err != nil {
		t.Fatalf("turn 4: %v", r4.err)
	}
	if r4.stats.PrefixCachedTokens != 0 {
		t.Fatalf("turn 4 expected 0 cached after single-user invalidation, got %d", r4.stats.PrefixCachedTokens)
	}
}

// mockSpecBatchEngine simulates exact per-slot KV storage and position semantics.
// Predictions are computed deterministically from the exact KV prefix [0..pos]
// so any off-by-one position, stale KV entry, or wrong SetSlotSeqLen immediately
// diverges from serial StepBatchSlots.
type mockSpecBatchEngine struct {
	mu           sync.Mutex
	maxSlots     int
	capFull      int
	capSlide     int
	kv           map[int][]int
	seqLens      map[int]int
	stepCalls    int
	specCalls    int
	maxSpecRows  int
	lastSetLen   map[int]int
	setLenHist   map[int][]int
	oracle       func(prefix []int) int
	slotRowsSeen map[int][]int
	slotMarker   map[int]int
	slotDelay    time.Duration
	reuseCall    int
	lastReuse    int
}

func newMockSpecBatchEngine(maxSlots, capFull, capSlide int, oracle func([]int) int) *mockSpecBatchEngine {
	return &mockSpecBatchEngine{
		maxSlots:     maxSlots,
		capFull:      capFull,
		capSlide:     capSlide,
		kv:           map[int][]int{},
		seqLens:      map[int]int{},
		lastSetLen:   map[int]int{},
		setLenHist:   map[int][]int{},
		slotRowsSeen: map[int][]int{},
		slotMarker:   map[int]int{},
		oracle:       oracle,
	}
}

func (m *mockSpecBatchEngine) Config() museglimmer.Config {
	return museglimmer.DefaultGlimmer15Config()
}
func (m *mockSpecBatchEngine) Stats() museglimmer.GenerateStats {
	return museglimmer.GenerateStats{DeviceName: "mock-spec", GPULayers: 52, MaxBatchSlots: m.maxSlots}
}
func (m *mockSpecBatchEngine) Reset()                              {}
func (m *mockSpecBatchEngine) ForwardToken(int) ([]float32, error) { return nil, nil }
func (m *mockSpecBatchEngine) ForwardTokenGreedy(int) (int, error) { return 1, nil }
func (m *mockSpecBatchEngine) Close() error                        { return nil }
func (m *mockSpecBatchEngine) Generate(_ []int, _ museglimmer.GenerateOptions) ([]int, museglimmer.GenerateStats, error) {
	return []int{glimmerEOT}, m.Stats(), nil
}
func (m *mockSpecBatchEngine) MaxBatchSlots() int  { return m.maxSlots }
func (m *mockSpecBatchEngine) SlotContextCap() int { return m.capFull }
func (m *mockSpecBatchEngine) SlotSlidingCap() int { return m.capSlide }
func (m *mockSpecBatchEngine) ResetSlot(slot int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	delete(m.kv, slot)
	delete(m.seqLens, slot)
}
func (m *mockSpecBatchEngine) ensureSlot(slot int) {
	if len(m.kv[slot]) < m.capFull {
		buf := make([]int, m.capFull)
		copy(buf, m.kv[slot])
		m.kv[slot] = buf
	}
}
func (m *mockSpecBatchEngine) PrefillSlot(slot int, promptIDs []int, _ map[int][]float32) (int, error) {
	return m.PrefillSlotReuse(slot, promptIDs, 0, nil)
}
func (m *mockSpecBatchEngine) PrefillSlotReuse(slot int, promptIDs []int, reuse int, _ map[int][]float32) (int, error) {
	m.mu.Lock()
	delay := m.slotDelay
	m.ensureSlot(slot)
	if reuse > 0 {
		m.reuseCall++
		m.lastReuse = reuse
	}
	copy(m.kv[slot][reuse:], promptIDs[reuse:])
	m.seqLens[slot] = len(promptIDs)
	if len(promptIDs) > 8 {
		m.slotMarker[slot] = promptIDs[8]
	}
	tok := m.oracle(slices.Clone(m.kv[slot][:len(promptIDs)]))
	m.mu.Unlock()
	if delay > 0 {
		time.Sleep(delay)
	}
	return tok, nil
}
func (m *mockSpecBatchEngine) StepBatchSlots(slots, tokenIDs []int) ([]int, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.stepCalls++
	out := make([]int, len(slots))
	for i, s := range slots {
		pos := m.seqLens[s]
		m.kv[s][pos] = tokenIDs[i]
		m.seqLens[s] = pos + 1
		out[i] = m.oracle(slices.Clone(m.kv[s][:pos+1]))
	}
	return out, nil
}
func (m *mockSpecBatchEngine) StepSpecBatchSlots(slots, positions, tokenIDs []int) ([]int, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.specCalls++
	if len(slots) > m.maxSpecRows {
		m.maxSpecRows = len(slots)
	}
	counts := map[int]int{}
	lastPos := map[int]int{}
	for i, s := range slots {
		p := positions[i]
		if prev, ok := lastPos[s]; ok && p != prev+1 {
			return nil, http.ErrAbortHandler
		}
		lastPos[s] = p
		counts[s]++
		m.kv[s][p] = tokenIDs[i]
	}
	for s, c := range counts {
		m.slotRowsSeen[s] = append(m.slotRowsSeen[s], c)
	}
	out := make([]int, len(slots))
	for i, s := range slots {
		p := positions[i]
		out[i] = m.oracle(slices.Clone(m.kv[s][:p+1]))
	}
	// Intentionally do NOT advance m.seqLens[s] — caller must call SetSlotSeqLen.
	return out, nil
}
func (m *mockSpecBatchEngine) SetSlotSeqLen(slot, seqLen int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.seqLens[slot] = seqLen
	m.lastSetLen[slot] = seqLen
	m.setLenHist[slot] = append(m.setLenHist[slot], seqLen)
}

func TestSpecBatchParityVsSerial(t *testing.T) {
	// Oracle repeats a deterministic cycle once the prompt ends with the anchor
	// 4-gram [1,2,3,4], then diverges at step 7 so we exercise full accept,
	// partial accept, and immediate mismatch in the same run.
	oracle := func(prefix []int) int {
		n := len(prefix)
		if n < 4 {
			return 50
		}
		last := prefix[n-1]
		switch {
		case last == 4:
			return 5
		case last == 5:
			return 6
		case last == 6:
			return 7
		case last == 7:
			return 99 // mismatch vs prompt continuation 8
		case last == 99:
			return 1
		case last == 1:
			return 2
		case last == 2:
			return 3
		case last == 3:
			return 4
		default:
			return (last + 13) % 97
		}
	}

	p0 := []int{1, 2, 3, 4, 5, 6, 7, 8, 20, 21, 1, 2, 3, 4}
	p1 := []int{1, 2, 3, 4, 5, 6, 7, 8, 30, 31, 1, 2, 3, 4}

	runMode := func(env string) (r0, r1 batchResult, s0, s1 []int, eng *mockSpecBatchEngine) {
		t.Setenv("EOS_MULTISLOT_SPEC", env)
		eng = newMockSpecBatchEngine(2, 128, 128, oracle)
		eng.slotDelay = 5 * time.Millisecond
		sb := newServeBatcher(eng, 2)
		defer sb.close()
		var wg sync.WaitGroup
		wg.Add(2)
		go func() {
			defer wg.Done()
			r0 = sb.submit(&batchRequest{promptIDs: p0, maxTokens: 12, temperature: 0, onToken: func(id int) { s0 = append(s0, id) }})
		}()
		go func() {
			defer wg.Done()
			r1 = sb.submit(&batchRequest{promptIDs: p1, maxTokens: 12, temperature: 0, onToken: func(id int) { s1 = append(s1, id) }})
		}()
		wg.Wait()
		if r0.err != nil || r1.err != nil {
			t.Fatalf("mode %s errors: %v / %v", env, r0.err, r1.err)
		}
		return
	}

	ser0, ser1, serStream0, serStream1, serEng := runMode("0")
	spec0, spec1, specStream0, specStream1, specEng := runMode("1")

	if !slices.Equal(spec0.tokens, ser0.tokens) || !slices.Equal(spec1.tokens, ser1.tokens) {
		t.Fatalf("token mismatch vs serial:\n  spec0=%v ser0=%v\n  spec1=%v ser1=%v",
			spec0.tokens, ser0.tokens, spec1.tokens, ser1.tokens)
	}
	if !slices.Equal(specStream0, serStream0) || !slices.Equal(specStream1, serStream1) {
		t.Fatalf("stream callback mismatch vs serial")
	}
	if serEng.specCalls != 0 {
		t.Fatalf("EOS_MULTISLOT_SPEC=0 called StepSpecBatchSlots %d times", serEng.specCalls)
	}
	if specEng.specCalls == 0 {
		t.Fatalf("expected StepSpecBatchSlots to be called when EOS_MULTISLOT_SPEC=1")
	}
	serSteps := serEng.stepCalls + serEng.specCalls
	specSteps := specEng.stepCalls + specEng.specCalls
	if specSteps >= serSteps {
		t.Fatalf("expected fewer steps with speculation: spec=%d serial=%d", specSteps, serSteps)
	}
	for slot, wantLen := range map[int]int{0: len(p0) + len(spec0.tokens) - 1, 1: len(p1) + len(spec1.tokens) - 1} {
		// Slots may be assigned in either order; verify exact KV length matches prompt+gen-1.
		gotLen := specEng.lastSetLen[slot]
		if gotLen != wantLen {
			t.Fatalf("slot %d final SetSlotSeqLen=%d, want %d", slot, gotLen, wantLen)
		}
	}
	t.Logf("spec batch parity ok: steps %d -> %d (specCalls=%d maxSpecRows=%d)",
		serSteps, specSteps, specEng.specCalls, specEng.maxSpecRows)
}

func TestSpecBatchMidDraftStopAndPrefixRecord(t *testing.T) {
	t.Setenv("EOS_MULTISLOT_SPEC", "1")
	const customStop = 777
	// Prompt contains [1,2,3,4,5,customStop,99] and ends with [1,2,3,4].
	// Lookup drafts [5, customStop, 99]. Oracle agrees with 5 and customStop!
	oracle := func(prefix []int) int {
		switch prefix[len(prefix)-1] {
		case 4:
			return 5
		case 5:
			return customStop
		default:
			return 999
		}
	}
	prompt := []int{1, 2, 3, 4, 5, customStop, 99, 40, 41, 1, 2, 3, 4}
	eng := newMockSpecBatchEngine(2, 128, 128, oracle)
	sb := newServeBatcher(eng, 2)
	defer sb.close()

	var streamed []int
	r1 := sb.submit(&batchRequest{
		promptIDs:   prompt,
		maxTokens:   10,
		temperature: 0,
		stopIDs:     []int{customStop},
		onToken:     func(id int) { streamed = append(streamed, id) },
	})
	if r1.err != nil {
		t.Fatalf("r1 err: %v", r1.err)
	}
	want := []int{5, customStop}
	if !slices.Equal(r1.tokens, want) || !slices.Equal(streamed, want) {
		t.Fatalf("mid-draft stop tokens=%v streamed=%v, want %v", r1.tokens, streamed, want)
	}
	wantKVLen := len(prompt) + len(want) - 1 // prompt + [5]; customStop is NOT in KV
	if got := eng.lastSetLen[1]; got != wantKVLen {
		// freeSlots pops from end so first slot is slot 1.
		if got0 := eng.lastSetLen[0]; got0 != wantKVLen {
			t.Fatalf("expected committed KV len %d, got slot0=%d slot1=%d", wantKVLen, got0, got)
		}
	}

	// Follow-up turn extending prompt + [5] must reuse exact committed KV length.
	t2Prompt := append(append([]int(nil), prompt...), 5, 42)
	r2 := sb.submit(&batchRequest{promptIDs: t2Prompt, maxTokens: 1, temperature: 0})
	if r2.err != nil {
		t.Fatalf("r2 err: %v", r2.err)
	}
	if r2.stats.PrefixCachedTokens != wantKVLen {
		t.Fatalf("follow-up PrefixCachedTokens=%d, want %d", r2.stats.PrefixCachedTokens, wantKVLen)
	}
}

func TestSpecBatchMixedGreedyAndSampled(t *testing.T) {
	oracle := func(prefix []int) int {
		switch prefix[len(prefix)-1] {
		case 4:
			return 5
		case 5:
			return 6
		case 6:
			return 7
		case 7:
			return 8
		default:
			return 4
		}
	}
	promptGreedy := []int{1, 2, 3, 4, 5, 6, 7, 8, 50, 1, 2, 3, 4}
	promptSampled := []int{1, 2, 3, 4, 5, 6, 7, 8, 60, 1, 2, 3, 4}

	run := func(env string) (batchResult, batchResult, *mockSpecBatchEngine) {
		t.Setenv("EOS_MULTISLOT_SPEC", env)
		eng := newMockSpecBatchEngine(2, 128, 128, oracle)
		eng.slotDelay = 5 * time.Millisecond
		sb := newServeBatcher(eng, 2)
		defer sb.close()
		var greedyRes, sampledRes batchResult
		var wg sync.WaitGroup
		wg.Add(2)
		go func() {
			defer wg.Done()
			greedyRes = sb.submit(&batchRequest{promptIDs: promptGreedy, maxTokens: 8, temperature: 0})
		}()
		go func() {
			defer wg.Done()
			sampledRes = sb.submit(&batchRequest{promptIDs: promptSampled, maxTokens: 8, temperature: 0.7})
		}()
		wg.Wait()
		if greedyRes.err != nil || sampledRes.err != nil {
			t.Fatalf("env=%s errs: %v / %v", env, greedyRes.err, sampledRes.err)
		}
		return greedyRes, sampledRes, eng
	}

	sg, ss, _ := run("0")
	mg, ms, eng := run("1")
	if !slices.Equal(mg.tokens, sg.tokens) || !slices.Equal(ms.tokens, ss.tokens) {
		t.Fatalf("mixed parity mismatch: greedy %v vs %v, sampled %v vs %v", mg.tokens, sg.tokens, ms.tokens, ss.tokens)
	}
	if eng.specCalls == 0 {
		t.Fatalf("expected speculation for greedy slot in mixed batch")
	}
	// Verify greedy slot drafted >1 rows and sampled slot NEVER drafted >1 rows.
	sawGreedyMulti := false
	for slot, hist := range eng.slotRowsSeen {
		marker := eng.slotMarker[slot]
		for _, c := range hist {
			if marker == 60 && c > 1 {
				t.Fatalf("sampled slot %d speculated with %d rows (hist=%v)", slot, c, hist)
			}
			if marker == 50 && c > 1 {
				sawGreedyMulti = true
			}
		}
	}
	if !sawGreedyMulti {
		t.Fatalf("expected greedy slot to draft >1 rows, got %v (markers=%v)", eng.slotRowsSeen, eng.slotMarker)
	}
}

func TestSpecBatchSlidingHeadroomGuard(t *testing.T) {
	t.Setenv("EOS_MULTISLOT_SPEC", "1")
	oracle := func(prefix []int) int {
		switch prefix[len(prefix)-1] {
		case 4:
			return 5
		case 5:
			return 6
		default:
			return 4
		}
	}
	// Prompt len 13, slideCap 15 -> seqLen+4 = 17 > 15 -> must NOT speculate!
	prompt := []int{1, 2, 3, 4, 5, 6, 7, 8, 50, 1, 2, 3, 4}
	eng := newMockSpecBatchEngine(2, 128, 15, oracle)
	sb := newServeBatcher(eng, 2)
	defer sb.close()
	res := sb.submit(&batchRequest{promptIDs: prompt, maxTokens: 4, temperature: 0})
	if res.err != nil {
		t.Fatalf("err: %v", res.err)
	}
	if eng.specCalls != 0 || eng.stepCalls == 0 {
		t.Fatalf("expected sliding headroom guard to skip spec: spec=%d step=%d", eng.specCalls, eng.stepCalls)
	}
}

type mockMixedBatchEngine struct {
	*mockSpecBatchEngine
	slideWin        int
	maxMixed        int
	mixedCalls      int
	copyCalls       int
	copyPairs       [][3]int
	interleavedHits int
	emptyLogitHits  int
	maxRowsSeen     int
	lastLogitCount  int
	copyErr         error
	mixedDelay      time.Duration
}

func newMockMixedBatchEngine(maxSlots, capFull, capSlide, slideWin, maxMixed int, oracle func([]int) int) *mockMixedBatchEngine {
	return &mockMixedBatchEngine{
		mockSpecBatchEngine: newMockSpecBatchEngine(maxSlots, capFull, capSlide, oracle),
		slideWin:            slideWin,
		maxMixed:            maxMixed,
	}
}

func (m *mockMixedBatchEngine) SlotSlidingWindow() int   { return m.slideWin }
func (m *mockMixedBatchEngine) MaxMixedBatchTokens() int { return m.maxMixed }

func (m *mockMixedBatchEngine) CopySlotPrefix(dstSlot, srcSlot, prefixLen int) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.copyErr != nil {
		return m.copyErr
	}
	srcLen := m.seqLens[srcSlot]
	if okReuse, ok := museglimmer.ComputeLongPrefixReuse(srcLen, m.capSlide, m.slideWin, m.capFull, prefixLen, 0, 0, false); !ok || okReuse != prefixLen {
		return http.ErrAbortHandler
	}
	m.ensureSlot(dstSlot)
	copy(m.kv[dstSlot][:prefixLen], m.kv[srcSlot][:prefixLen])
	m.seqLens[dstSlot] = prefixLen
	m.copyCalls++
	m.copyPairs = append(m.copyPairs, [3]int{dstSlot, srcSlot, prefixLen})
	return nil
}

func (m *mockMixedBatchEngine) StepMixedBatchSlots(slots, positions, tokenIDs, logitRows []int) ([]int, error) {
	m.mu.Lock()
	n := len(slots)
	if n == 0 || n > m.maxMixed || len(positions) != n || len(tokenIDs) != n || len(logitRows) > 16 {
		m.mu.Unlock()
		return nil, http.ErrAbortHandler
	}
	m.mixedCalls++
	if n > m.maxRowsSeen {
		m.maxRowsSeen = n
	}
	m.lastLogitCount = len(logitRows)
	if len(logitRows) == 0 {
		m.emptyLogitHits++
	}
	minPos := map[int]int{}
	maxPos := map[int]int{}
	perSlot := map[int]int{}
	for i := 0; i < n; i++ {
		s, p := slots[i], positions[i]
		m.ensureSlot(s)
		if cur, ok := minPos[s]; !ok || p < cur {
			minPos[s] = p
		}
		if cur, ok := maxPos[s]; !ok || p > cur {
			maxPos[s] = p
		}
		perSlot[s]++
		m.kv[s][p] = tokenIDs[i]
	}
	// Verify wrapped sliding window safety invariant matching real engines.
	if m.capSlide > 0 && m.slideWin > 0 {
		for s, mx := range maxPos {
			span := mx - minPos[s] + 1
			if mx >= m.slideWin {
				safeSpan := max(1, m.capSlide-m.slideWin+1)
				if span > safeSpan {
					m.mu.Unlock()
					return nil, http.ErrAbortHandler
				}
			}
		}
	}
	// Interleaved hit: at least one slot has 1 row (decode) and another has >= 2 rows (prefill).
	hasDecode, hasPrefill := false, false
	for _, c := range perSlot {
		if c == 1 {
			hasDecode = true
		} else if c >= 2 {
			hasPrefill = true
		}
	}
	if hasDecode && hasPrefill {
		m.interleavedHits++
	}
	out := make([]int, len(logitRows))
	for i, r := range logitRows {
		s, p := slots[r], positions[r]
		out[i] = m.oracle(slices.Clone(m.kv[s][:p+1]))
	}
	delay := m.mixedDelay
	m.mu.Unlock()
	if delay > 0 {
		time.Sleep(delay)
	}
	return out, nil
}

func makePrompt(seed, length int) []int {
	p := make([]int, length)
	for i := range p {
		p[i] = (seed*17 + i*7 + 3) % 900
	}
	return p
}

func mixedOracle(prefix []int) int {
	h := 17
	for _, t := range prefix {
		h = (h*31 + t + 1) % 997
	}
	return 10 + (h % 500)
}

func TestMixedBatchInterleavingAndParity(t *testing.T) {
	pDecode := makePrompt(1, 20)
	pLong := makePrompt(2, 50)

	run := func(chunked string) (batchResult, batchResult, *mockMixedBatchEngine) {
		t.Setenv("EOS_CHUNKED_PREFILL", chunked)
		t.Setenv("EOS_MULTISLOT_SPEC", "0")
		t.Setenv("EOS_PREFILL_CHUNK", "16")
		eng := newMockMixedBatchEngine(4, 256, 256, 256, 64, mixedOracle)
		eng.mixedDelay = 3 * time.Millisecond
		sb := newServeBatcher(eng, 4)
		defer sb.close()

		aStarted := make(chan struct{})
		var onceA sync.Once
		var rA, rB batchResult
		var wg sync.WaitGroup
		wg.Add(2)
		go func() {
			defer wg.Done()
			rA = sb.submit(&batchRequest{
				promptIDs:   pDecode,
				maxTokens:   20,
				temperature: 0,
				onToken: func(int) {
					onceA.Do(func() { close(aStarted) })
					time.Sleep(2 * time.Millisecond)
				},
			})
		}()
		<-aStarted
		go func() {
			defer wg.Done()
			rB = sb.submit(&batchRequest{promptIDs: pLong, maxTokens: 6, temperature: 0})
		}()
		wg.Wait()
		if rA.err != nil || rB.err != nil {
			t.Fatalf("chunked=%s errors: %v / %v", chunked, rA.err, rB.err)
		}
		if n := sb.stats()["interleaved_steps"].(int64); (n > 0) != (chunked == "1") {
			t.Fatalf("chunked=%s interleaved steps=%d", chunked, n)
		}
		return rA, rB, eng
	}

	sA, sB, serEng := run("0")
	mA, mB, mixEng := run("1")
	if !slices.Equal(mA.tokens, sA.tokens) || !slices.Equal(mB.tokens, sB.tokens) {
		t.Fatalf("token mismatch:\n  mA=%v sA=%v\n  mB=%v sB=%v", mA.tokens, sA.tokens, mB.tokens, sB.tokens)
	}
	if serEng.mixedCalls != 0 {
		t.Fatalf("EOS_CHUNKED_PREFILL=0 called StepMixedBatchSlots %d times", serEng.mixedCalls)
	}
	if mixEng.mixedCalls == 0 || mixEng.emptyLogitHits == 0 || mixEng.interleavedHits == 0 {
		t.Fatalf("expected mixed+emptyLogit+interleaved, got mixed=%d empty=%d interleaved=%d",
			mixEng.mixedCalls, mixEng.emptyLogitHits, mixEng.interleavedHits)
	}
	if mixEng.maxRowsSeen > 16 {
		t.Fatalf("EOS_PREFILL_CHUNK=16 exceeded: maxRowsSeen=%d", mixEng.maxRowsSeen)
	}
}

func TestMixedBatchCrossSlotPrefixBlit(t *testing.T) {
	shared := makePrompt(5, 60)
	pA := append(append([]int(nil), shared...), 701, 702, 703)
	pB := append(append([]int(nil), shared...), 801, 802, 803)

	// Reference cold parity.
	t.Setenv("EOS_CHUNKED_PREFILL", "0")
	t.Setenv("EOS_PREFIX_BLIT", "0")
	t.Setenv("EOS_MULTISLOT_SPEC", "0")
	refEng := newMockMixedBatchEngine(4, 256, 256, 256, 64, mixedOracle)
	refSB := newServeBatcher(refEng, 4)
	refB := refSB.submit(&batchRequest{promptIDs: pB, maxTokens: 5, temperature: 0})
	refSB.close()
	if refB.err != nil {
		t.Fatalf("refB: %v", refB.err)
	}

	// Active donor blit enabled.
	t.Setenv("EOS_CHUNKED_PREFILL", "1")
	t.Setenv("EOS_PREFIX_BLIT", "1")
	t.Setenv("EOS_PREFILL_CHUNK", "64")
	eng := newMockMixedBatchEngine(4, 256, 256, 256, 64, mixedOracle)
	eng.mixedDelay = 4 * time.Millisecond
	sb := newServeBatcher(eng, 4)
	defer sb.close()

	// Wait until A has finished prefill and is actively decoding (use a hook/channel via onToken).
	aStartedDecode := make(chan struct{})
	var onceA sync.Once
	var rA, rB batchResult
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		rA = sb.submit(&batchRequest{
			promptIDs:   pA,
			maxTokens:   40,
			temperature: 0,
			onToken: func(int) {
				onceA.Do(func() { close(aStartedDecode) })
				time.Sleep(3 * time.Millisecond)
			},
		})
	}()
	<-aStartedDecode
	go func() {
		defer wg.Done()
		rB = sb.submit(&batchRequest{promptIDs: pB, maxTokens: 5, temperature: 0})
	}()
	wg.Wait()
	if rA.err != nil || rB.err != nil {
		t.Fatalf("errors: %v / %v", rA.err, rB.err)
	}
	if !slices.Equal(rB.tokens, refB.tokens) {
		t.Fatalf("blit parity mismatch: got %v want %v", rB.tokens, refB.tokens)
	}
	if rB.stats.PrefixCachedTokens != len(shared) || eng.copyCalls == 0 {
		t.Fatalf("expected active-donor blit of %d tokens, got cached=%d copyCalls=%d",
			len(shared), rB.stats.PrefixCachedTokens, eng.copyCalls)
	}

	// Kill-switch EOS_PREFIX_BLIT=0 disables CopySlotPrefix.
	t.Setenv("EOS_PREFIX_BLIT", "0")
	engNoBlit := newMockMixedBatchEngine(4, 256, 256, 256, 64, mixedOracle)
	engNoBlit.mixedDelay = 4 * time.Millisecond
	sbNoBlit := newServeBatcher(engNoBlit, 4)
	defer sbNoBlit.close()
	aStarted2 := make(chan struct{})
	var onceA2 sync.Once
	var wg2 sync.WaitGroup
	wg2.Add(2)
	go func() {
		defer wg2.Done()
		rA = sbNoBlit.submit(&batchRequest{
			promptIDs:   pA,
			maxTokens:   40,
			temperature: 0,
			onToken: func(int) {
				onceA2.Do(func() { close(aStarted2) })
				time.Sleep(3 * time.Millisecond)
			},
		})
	}()
	<-aStarted2
	go func() {
		defer wg2.Done()
		rB = sbNoBlit.submit(&batchRequest{promptIDs: pB, maxTokens: 5, temperature: 0})
	}()
	wg2.Wait()
	if engNoBlit.copyCalls != 0 {
		t.Fatalf("EOS_PREFIX_BLIT=0 called CopySlotPrefix %d times", engNoBlit.copyCalls)
	}
}

func TestMixedBatchBurstSharedPrefixDedupAndCancelFallback(t *testing.T) {
	shared := makePrompt(9, 80)
	p0 := append(append([]int(nil), shared...), 11, 12, 13, 14)
	p1 := append(append([]int(nil), shared...), 21, 22, 23, 24)
	p2 := append(append([]int(nil), shared...), 31, 32, 33, 34)

	// Reference cold outputs.
	t.Setenv("EOS_CHUNKED_PREFILL", "0")
	t.Setenv("EOS_PREFIX_BLIT", "0")
	t.Setenv("EOS_MULTISLOT_SPEC", "0")
	refEng := newMockMixedBatchEngine(4, 256, 256, 256, 128, mixedOracle)
	refSB := newServeBatcher(refEng, 4)
	ref0 := refSB.submit(&batchRequest{promptIDs: p0, maxTokens: 4, temperature: 0})
	ref1 := refSB.submit(&batchRequest{promptIDs: p1, maxTokens: 4, temperature: 0})
	ref2 := refSB.submit(&batchRequest{promptIDs: p2, maxTokens: 4, temperature: 0})
	refSB.close()

	// Submit all 3 simultaneously into empty batcher queue via single-threaded burst.
	t.Setenv("EOS_CHUNKED_PREFILL", "1")
	t.Setenv("EOS_PREFIX_BLIT", "1")
	t.Setenv("EOS_PREFILL_CHUNK", "128")
	eng := newMockMixedBatchEngine(4, 256, 256, 256, 128, mixedOracle)
	sb := newServeBatcher(eng, 4)
	defer sb.close()

	reqs := []*batchRequest{
		{promptIDs: p0, maxTokens: 4, temperature: 0, done: make(chan batchResult, 1)},
		{promptIDs: p1, maxTokens: 4, temperature: 0, done: make(chan batchResult, 1)},
		{promptIDs: p2, maxTokens: 4, temperature: 0, done: make(chan batchResult, 1)},
	}
	for _, r := range reqs {
		sb.queuedReqs.Add(1)
		sb.reqCh <- r
	}
	r0, r1, r2 := <-reqs[0].done, <-reqs[1].done, <-reqs[2].done
	if r0.err != nil || r1.err != nil || r2.err != nil {
		t.Fatalf("burst errors: %v / %v / %v", r0.err, r1.err, r2.err)
	}
	if !slices.Equal(r0.tokens, ref0.tokens) || !slices.Equal(r1.tokens, ref1.tokens) || !slices.Equal(r2.tokens, ref2.tokens) {
		t.Fatalf("burst parity mismatch")
	}
	if eng.copyCalls != 2 {
		t.Fatalf("expected 2 CopySlotPrefix calls for 2 siblings, got %d (%v)", eng.copyCalls, eng.copyPairs)
	}
	cachedSum := r0.stats.PrefixCachedTokens + r1.stats.PrefixCachedTokens + r2.stats.PrefixCachedTokens
	if cachedSum != 2*len(shared) {
		t.Fatalf("expected total cached=%d, got %d (%d, %d, %d)",
			2*len(shared), cachedSum, r0.stats.PrefixCachedTokens, r1.stats.PrefixCachedTokens, r2.stats.PrefixCachedTokens)
	}

	// Cancel donor immediately before reaching shared prefix: sibling must fall back to 0 and finish accurately.
	t.Setenv("EOS_PREFILL_CHUNK", "16")
	eng2 := newMockMixedBatchEngine(4, 256, 256, 256, 128, mixedOracle)
	eng2.mixedDelay = 5 * time.Millisecond
	sb2 := newServeBatcher(eng2, 4)
	defer sb2.close()

	cancelDonor := make(chan struct{})
	dr := &batchRequest{promptIDs: p0, maxTokens: 4, temperature: 0, cancel: cancelDonor, done: make(chan batchResult, 1)}
	sr := &batchRequest{promptIDs: p1, maxTokens: 4, temperature: 0, done: make(chan batchResult, 1)}
	sb2.queuedReqs.Add(2)
	sb2.reqCh <- dr
	sb2.reqCh <- sr
	time.Sleep(2 * time.Millisecond)
	close(cancelDonor)
	<-dr.done
	sRes := <-sr.done
	if sRes.err != nil {
		t.Fatalf("sibling after donor cancel err: %v", sRes.err)
	}
	if !slices.Equal(sRes.tokens, ref1.tokens) {
		t.Fatalf("sibling after donor cancel mismatch: got %v want %v", sRes.tokens, ref1.tokens)
	}
	if sRes.stats.PrefixCachedTokens != 0 {
		t.Fatalf("expected fallback PrefixCachedTokens=0, got %d", sRes.stats.PrefixCachedTokens)
	}
}

func TestMixedBatchSlidingWindowSafeChunk(t *testing.T) {
	p := makePrompt(3, 24)
	t.Setenv("EOS_MULTISLOT_SPEC", "0")
	t.Setenv("EOS_PREFIX_BLIT", "0")

	t.Setenv("EOS_CHUNKED_PREFILL", "0")
	refEng := newMockMixedBatchEngine(2, 64, 10, 8, 64, mixedOracle)
	refSB := newServeBatcher(refEng, 2)
	ref := refSB.submit(&batchRequest{promptIDs: p, maxTokens: 6, temperature: 0})
	refSB.close()
	if ref.err != nil {
		t.Fatalf("ref err: %v", ref.err)
	}

	t.Setenv("EOS_CHUNKED_PREFILL", "1")
	t.Setenv("EOS_PREFILL_CHUNK", "64")
	eng := newMockMixedBatchEngine(2, 64, 10, 8, 64, mixedOracle)
	sb := newServeBatcher(eng, 2)
	defer sb.close()
	got := sb.submit(&batchRequest{promptIDs: p, maxTokens: 6, temperature: 0})
	if got.err != nil {
		t.Fatalf("mixed sliding err: %v", got.err)
	}
	if !slices.Equal(got.tokens, ref.tokens) {
		t.Fatalf("sliding parity mismatch: got %v want %v", got.tokens, ref.tokens)
	}
}

type mockMultiSlotDFlashEngine struct {
	*mockMixedBatchEngine
	ready       bool
	draftCalls  int
	commitCalls int
	draftSeq    []int
}

func (m *mockMultiSlotDFlashEngine) MultiSlotDFlashReady() bool { return m.ready }

func (m *mockMultiSlotDFlashEngine) DraftMultiSlot(slots, anchorToks []int, maxDraft int) ([][]int, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.draftCalls++
	out := make([][]int, len(slots))
	for i, s := range slots {
		prefix := append([]int(nil), m.kv[s]...)
		prefix = append(prefix, anchorToks[i])
		d := make([]int, 0, maxDraft)
		for k := 0; k < maxDraft; k++ {
			next := m.oracle(prefix)
			d = append(d, next)
			prefix = append(prefix, next)
		}
		out[i] = d
	}
	return out, nil
}

func (m *mockMultiSlotDFlashEngine) CommitMultiSlotDraft(slot, newSeqLen int) {
	m.mu.Lock()
	m.commitCalls++
	m.mu.Unlock()
}

func TestMultiSlotDFlashIntegrationAndKillSwitch(t *testing.T) {
	t.Setenv("EOS_CHUNKED_PREFILL", "0")
	t.Setenv("EOS_PREFIX_BLIT", "0")
	t.Setenv("EOS_MULTISLOT_SPEC", "1")
	t.Setenv("EOS_MULTISLOT_DFLASH", "1")

	oracle := func(prefix []int) int {
		if len(prefix) == 0 {
			return 11
		}
		return (len(prefix)*7 + prefix[len(prefix)-1]*3 + 11) % 200
	}
	ref := &mockMultiSlotDFlashEngine{mockMixedBatchEngine: newMockMixedBatchEngine(4, 64, 64, 64, 128, oracle), ready: false}
	t.Setenv("EOS_MULTISLOT_SPEC", "0")
	sbRef := newServeBatcher(ref, 4)
	r1 := sbRef.submit(&batchRequest{promptIDs: []int{1, 2, 3, 4}, maxTokens: 10, temperature: 0})
	sbRef.close()
	if r1.err != nil {
		t.Fatalf("ref err: %v", r1.err)
	}

	t.Setenv("EOS_MULTISLOT_SPEC", "1")
	eng := &mockMultiSlotDFlashEngine{mockMixedBatchEngine: newMockMixedBatchEngine(4, 64, 64, 64, 128, oracle), ready: true}
	sb := newServeBatcher(eng, 4)
	var wg sync.WaitGroup
	res := make([]batchResult, 2)
	for i := 0; i < 2; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			res[idx] = sb.submit(&batchRequest{promptIDs: []int{1, 2, 3, 4}, maxTokens: 10, temperature: 0})
		}(i)
	}
	wg.Wait()
	sb.close()
	for i, r := range res {
		if r.err != nil {
			t.Fatalf("slot %d err: %v", i, r.err)
		}
		if !slices.Equal(r.tokens, r1.tokens) {
			t.Fatalf("slot %d mismatch: got %v want %v", i, r.tokens, r1.tokens)
		}
	}
	if eng.draftCalls == 0 || eng.commitCalls == 0 {
		t.Fatalf("expected multi-slot DFlash calls, got draft=%d commit=%d", eng.draftCalls, eng.commitCalls)
	}

	t.Setenv("EOS_MULTISLOT_DFLASH", "0")
	engOff := &mockMultiSlotDFlashEngine{mockMixedBatchEngine: newMockMixedBatchEngine(4, 64, 64, 64, 128, oracle), ready: true}
	sbOff := newServeBatcher(engOff, 4)
	_ = sbOff.submit(&batchRequest{promptIDs: []int{5, 6, 7, 8}, maxTokens: 6, temperature: 0})
	sbOff.close()
	if engOff.draftCalls != 0 {
		t.Fatalf("expected EOS_MULTISLOT_DFLASH=0 to disable DraftMultiSlot, got %d", engOff.draftCalls)
	}
}

func TestWarmSlotPreservedOverUseSingleSpec(t *testing.T) {
	t.Setenv("EOS_CHUNKED_PREFILL", "1")
	t.Setenv("EOS_PREFIX_BLIT", "1")
	t.Setenv("EOS_MULTISLOT_SPEC", "1")
	t.Setenv("EOS_MULTISLOT_DFLASH", "1")

	oracle := func(prefix []int) int {
		if len(prefix) == 0 {
			return 7
		}
		return (prefix[len(prefix)-1]*3 + len(prefix)) % 200
	}
	eng := &mockMultiSlotDFlashEngine{mockMixedBatchEngine: newMockMixedBatchEngine(4, 256, 256, 256, 128, oracle), ready: true}
	sb := newServeBatcherWithDrafter(eng, 4, nil)
	defer sb.close()

	shared := make([]int, 96)
	for i := range shared {
		shared[i] = i + 1
	}
	p1 := append(append([]int(nil), shared...), 101, 102)
	p2 := append(append([]int(nil), shared...), 201, 202)
	// Seed slot 0 via batcher (simulate 2 concurrent warm requests first).
	var wg sync.WaitGroup
	for i := 0; i < 2; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			p := p1
			if idx == 1 {
				p = p2
			}
			_ = sb.submit(&batchRequest{promptIDs: p, maxTokens: 4, temperature: 0})
		}(i)
	}
	wg.Wait()

	// Now send a single request matching shared prefix with a drafter installed via mock.
	sb.drafter = &mockSimpleDrafter{}
	r3 := sb.submit(&batchRequest{promptIDs: append(append([]int(nil), shared...), 301, 302), maxTokens: 4, temperature: 0})
	if r3.err != nil {
		t.Fatalf("r3 err: %v", r3.err)
	}
	if r3.stats.PrefixCachedTokens < 96 {
		t.Fatalf("expected warm slot prefix reuse >= 96 (preserving warm slots over useSingleSpec), got %d", r3.stats.PrefixCachedTokens)
	}
}

type mockSimpleDrafter struct{}

func (mockSimpleDrafter) TargetLayerIDs() []int                                       { return nil }
func (mockSimpleDrafter) Propose(_ []float32, _ [][]float32, _ []int, _ int) []int { return nil }

func TestLateArrivingSiblingAttachesToInFlightDonor(t *testing.T) {
	t.Setenv("EOS_CHUNKED_PREFILL", "1")
	t.Setenv("EOS_PREFIX_BLIT", "1")
	t.Setenv("EOS_MULTISLOT_SPEC", "0")
	t.Setenv("EOS_PREFILL_CHUNK", "32")

	oracle := func(prefix []int) int {
		if len(prefix) == 0 {
			return 13
		}
		return (prefix[len(prefix)-1]*5 + len(prefix)*3) % 250
	}
	eng := newMockMixedBatchEngine(4, 256, 256, 256, 128, oracle)
	eng.mixedDelay = 15 * time.Millisecond
	sb := newServeBatcher(eng, 4)
	defer sb.close()

	shared := make([]int, 100)
	for i := range shared {
		shared[i] = i + 10
	}
	p1 := append(append([]int(nil), shared...), 501, 502, 503)
	p2 := append(append([]int(nil), shared...), 601, 602, 603)

	var wg sync.WaitGroup
	var r1, r2 batchResult
	wg.Add(1)
	go func() {
		defer wg.Done()
		r1 = sb.submit(&batchRequest{promptIDs: p1, maxTokens: 4, temperature: 0})
	}()
	// Wait until donor has started prefilling in-flight, then submit sibling!
	time.Sleep(20 * time.Millisecond)
	wg.Add(1)
	go func() {
		defer wg.Done()
		r2 = sb.submit(&batchRequest{promptIDs: p2, maxTokens: 4, temperature: 0})
	}()
	wg.Wait()
	if r1.err != nil || r2.err != nil {
		t.Fatalf("errs: r1=%v r2=%v", r1.err, r2.err)
	}
	if r2.stats.PrefixCachedTokens < 100 {
		t.Fatalf("expected late-arriving sibling to attach to in-flight donor and reuse >= 100 tokens, got %d", r2.stats.PrefixCachedTokens)
	}
}

func TestMultiSlotSpecWorksPastSlidingRingCap(t *testing.T) {
	t.Setenv("EOS_CHUNKED_PREFILL", "1")
	t.Setenv("EOS_PREFIX_BLIT", "0")
	t.Setenv("EOS_MULTISLOT_SPEC", "1")
	t.Setenv("EOS_MULTISLOT_DFLASH", "1")

	oracle := func(prefix []int) int {
		if len(prefix) == 0 {
			return 19
		}
		return (prefix[len(prefix)-1]*7 + len(prefix)) % 200
	}
	// slideCap=40, slideWin=32 -> slack=9 >= 4, prompt length 50 > slideCap!
	eng := &mockMultiSlotDFlashEngine{mockMixedBatchEngine: newMockMixedBatchEngine(2, 128, 40, 32, 128, oracle), ready: true}
	sb := newServeBatcher(eng, 2)
	defer sb.close()

	p := make([]int, 50)
	for i := range p {
		p[i] = (i % 20) + 1
	}
	r := sb.submit(&batchRequest{promptIDs: p, maxTokens: 8, temperature: 0})
	if r.err != nil {
		t.Fatalf("err: %v", r.err)
	}
	if eng.draftCalls == 0 {
		t.Fatalf("expected multi-slot DFlash speculation to stay active past slideCap when ring slack >= 4")
	}
}

type fullCacheEngine struct{ *mockBatchEngine }

func (*fullCacheEngine) SlotContextCap() int     { return 1360 }
func (*fullCacheEngine) GenerateSlidingCap() int { return 4092 }

func TestBatcherUsesFullCacheForOversizeMetalRequests(t *testing.T) {
	eng := &fullCacheEngine{&mockBatchEngine{maxSlots: 3}}
	b := newServeBatcher(eng, 3)
	defer b.close()
	for _, tc := range []struct{ prompt, tokens, calls int }{
		{1360, 1, 0}, // final prediction requires no additional KV position
		{1358, 3, 0},
		{1358, 4, 1},
		{1361, 1, 2},
		{2, 4, 2}, // resume batched serving
	} {
		res := b.submit(&batchRequest{promptIDs: make([]int, tc.prompt), maxTokens: tc.tokens, temperature: 0.4, topP: 0.85})
		if res.err != nil {
			t.Fatal(res.err)
		}
		if eng.genCall != tc.calls {
			t.Fatalf("prompt=%d tokens=%d got %d full-cache calls, want %d", tc.prompt, tc.tokens, eng.genCall, tc.calls)
		}
		if tc.calls > 0 && (eng.lastOpts.Temperature != 0.4 || eng.lastOpts.TopP != 0.85) {
			t.Fatal("full-cache generation lost sampling options")
		}
	}
}
