package main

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

func TestPinSpillFlagOrder(t *testing.T) {
	for _, args := range [][]string{
		{"generate", "--pin-spill-mib", "3000", "--speculate", "--json"},
		{"serve", "--pin-spill-mib", "3000", "--slot-prefill", "--max-batch", "2"},
	} {
		var stdout, stderr bytes.Buffer
		code := run(args, &stdout, &stderr)
		if code != 2 || !strings.Contains(stderr.String(), "usage: eos-glimmer "+args[0]) {
			t.Fatalf("flags %v: %d %s", args, code, stderr.String())
		}
	}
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
