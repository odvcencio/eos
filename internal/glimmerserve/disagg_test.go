package glimmerserve

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"m31labs.dev/eos/runtime/museglimmer"
)

type mockDisaggEngine struct {
	mu           sync.Mutex
	maxSlots     int
	kvBits       int
	slotTokens   [][]int
	activeCount  atomic.Int32
	maxActive    atomic.Int32
	prefillDelay time.Duration
}

func newMockDisaggEngine(maxSlots, kvBits int) *mockDisaggEngine {
	return &mockDisaggEngine{
		maxSlots:   maxSlots,
		kvBits:     kvBits,
		slotTokens: make([][]int, maxSlots),
	}
}

func (m *mockDisaggEngine) Config() museglimmer.Config {
	return museglimmer.Config{
		TextConfig: museglimmer.TextConfig{
			NumHiddenLayers:  2,
			NumKeyValueHeads: 1,
			HeadDim:          128,
			SlidingWindow:    4,
		},
	}
}
func (m *mockDisaggEngine) Stats() museglimmer.GenerateStats {
	return museglimmer.GenerateStats{FullKVBits: m.kvBits, MaxBatchSlots: m.maxSlots}
}
func (m *mockDisaggEngine) Reset()                                {}
func (m *mockDisaggEngine) ForwardToken(int) ([]float32, error)   { return nil, nil }
func (m *mockDisaggEngine) ForwardTokenGreedy(int) (int, error)   { return 0, nil }
func (m *mockDisaggEngine) Close() error                          { return nil }
func (m *mockDisaggEngine) MaxBatchSlots() int                    { return m.maxSlots }
func (m *mockDisaggEngine) SlotContextCap() int                   { return 256 }
func (m *mockDisaggEngine) Generate(prompt []int, opts museglimmer.GenerateOptions) ([]int, museglimmer.GenerateStats, error) {
	return nil, museglimmer.GenerateStats{}, nil
}

func (m *mockDisaggEngine) ResetSlot(slot int) {
	m.mu.Lock()
	m.slotTokens[slot] = nil
	m.mu.Unlock()
}

func (m *mockDisaggEngine) nextTokenLocked(hist []int) int {
	sum := 0
	for i, t := range hist {
		sum += t * (i + 3)
	}
	return 100 + (sum % 97)
}

func (m *mockDisaggEngine) PrefillSlot(slot int, promptIDs []int, overrides map[int][]float32) (int, error) {
	cur := m.activeCount.Add(1)
	defer m.activeCount.Add(-1)
	for {
		prev := m.maxActive.Load()
		if cur <= prev || m.maxActive.CompareAndSwap(prev, cur) {
			break
		}
	}
	if m.prefillDelay > 0 {
		time.Sleep(m.prefillDelay)
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.slotTokens[slot] = append([]int(nil), promptIDs...)
	return m.nextTokenLocked(m.slotTokens[slot]), nil
}

func (m *mockDisaggEngine) StepBatchSlots(slots, tokenIDs []int) ([]int, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make([]int, len(slots))
	for i, s := range slots {
		m.slotTokens[s] = append(m.slotTokens[s], tokenIDs[i])
		out[i] = m.nextTokenLocked(m.slotTokens[s])
	}
	return out, nil
}

func (m *mockDisaggEngine) ExportSlotKV(slot, firstTok int) (*museglimmer.SlotKVSnapshot, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	toks := append([]int(nil), m.slotTokens[slot]...)
	seqLen := len(toks)
	sw := 4
	slideRows := museglimmer.SlidingTailCount(seqLen, sw)
	encodeToks := func(n, stride int, tag byte) []byte {
		b := make([]byte, n*stride)
		start := seqLen - n
		for i := 0; i < n; i++ {
			binary.LittleEndian.PutUint32(b[i*stride:i*stride+4], uint32(toks[start+i]))
			b[i*stride+4] = tag
		}
		return b
	}
	fullLayer := museglimmer.LayerKVSnapshot{}
	if m.kvBits == 4 {
		fullLayer.IsQ4KV = true
		fullLayer.KCodes = encodeToks(seqLen, 64, 1)
		fullLayer.KScales = make([]byte, seqLen*16)
		fullLayer.VCodes = encodeToks(seqLen, 64, 2)
		fullLayer.VScales = make([]byte, seqLen*16)
	} else {
		fullLayer.KCache = encodeToks(seqLen, 256, 3)
		fullLayer.VCache = encodeToks(seqLen, 256, 4)
	}
	return &museglimmer.SlotKVSnapshot{
		NumLayers:     2,
		SeqLen:        seqLen,
		FirstToken:    firstTok,
		FullKVBits:    m.kvBits,
		NKV:           1,
		HeadDim:       128,
		SlidingWindow: sw,
		Layers: []museglimmer.LayerKVSnapshot{
			{
				IsSliding: true,
				KCache:    encodeToks(slideRows, 256, 5),
				VCache:    encodeToks(slideRows, 256, 6),
			},
			fullLayer,
		},
	}, nil
}

func (m *mockDisaggEngine) ImportSlotKV(slot int, snap *museglimmer.SlotKVSnapshot) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if snap.FullKVBits != m.kvBits {
		return http.ErrNotSupported
	}
	var toks []int
	full := snap.Layers[1]
	stride := 256
	src := full.KCache
	if full.IsQ4KV {
		stride = 64
		src = full.KCodes
	}
	for i := 0; i < snap.SeqLen; i++ {
		toks = append(toks, int(binary.LittleEndian.Uint32(src[i*stride:i*stride+4])))
	}
	m.slotTokens[slot] = toks
	return nil
}

func TestDisaggPrefillEndToEndAndConcurrency(t *testing.T) {
	prefillEng := newMockDisaggEngine(4, 4)
	prefillEng.prefillDelay = 15 * time.Millisecond
	decodeEng := newMockDisaggEngine(2, 4)

	prefillMux := http.NewServeMux()
	RegisterDisaggPrefillHandler(prefillMux, prefillEng)
	prefillSrv := httptest.NewServer(prefillMux)
	defer prefillSrv.Close()

	// Reference local prefill + 6 decode steps on decodeEng slot 0.
	prompt := []int{1, 2, 3, 4, 5, 6, 7}
	refFirst, err := decodeEng.PrefillSlot(0, prompt, nil)
	if err != nil {
		t.Fatal(err)
	}
	refSeq := []int{refFirst}
	tok := refFirst
	for i := 0; i < 6; i++ {
		next, err := decodeEng.StepBatchSlots([]int{0}, []int{tok})
		if err != nil {
			t.Fatal(err)
		}
		tok = next[0]
		refSeq = append(refSeq, tok)
	}

	// Disaggregated remote prefill -> EOSKV1 -> ImportSlotKV into decodeEng slot 1 -> decode 6 steps.
	client := NewRemotePrefillClient(prefillSrv.URL, nil)
	res, err := client.PrefillIntoSlot(context.Background(), 1, decodeEng, prompt, 4)
	if err != nil {
		t.Fatalf("PrefillIntoSlot: %v", err)
	}
	if res.FirstToken != refFirst || res.SeqLen != len(prompt) || res.Bytes <= 0 {
		t.Fatalf("unexpected RemotePrefillResult: %+v (want firstTok=%d seqLen=%d)", res, refFirst, len(prompt))
	}
	gotSeq := []int{res.FirstToken}
	tok = res.FirstToken
	for i := 0; i < 6; i++ {
		next, err := decodeEng.StepBatchSlots([]int{1}, []int{tok})
		if err != nil {
			t.Fatal(err)
		}
		tok = next[0]
		gotSeq = append(gotSeq, tok)
	}
	if !slices.Equal(gotSeq, refSeq) {
		t.Fatalf("disagg decode mismatch: got %v, want %v", gotSeq, refSeq)
	}

	// Concurrent prefill requests must execute across distinct slots without stomping slot 0.
	const nConc = 4
	var wg sync.WaitGroup
	errs := make(chan error, nConc)
	for i := 0; i < nConc; i++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			p := []int{10 + id, 20 + id, 30 + id, 40 + id, 50 + id}
			snap, r, err := client.Prefill(context.Background(), p, 4)
			if err != nil {
				errs <- err
				return
			}
			if r.SeqLen != len(p) || snap.SeqLen != len(p) {
				t.Errorf("req %d seqLen mismatch: r=%d snap=%d want=%d", id, r.SeqLen, snap.SeqLen, len(p))
				return
			}
			// Verify the exported full Q4 KCodes carry this exact request's tokens.
			for j, wantTok := range p {
				gotTok := int(binary.LittleEndian.Uint32(snap.Layers[1].KCodes[j*64 : j*64+4]))
				if gotTok != wantTok {
					t.Errorf("req %d pos %d: got token %d want %d (slot stomp!)", id, j, gotTok, wantTok)
				}
			}
		}(i)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatalf("concurrent prefill error: %v", err)
	}
	if gotMax := prefillEng.maxActive.Load(); gotMax < 2 {
		t.Fatalf("expected concurrent slot execution (maxActive >= 2), got %d", gotMax)
	}

	// Unreachable prefill server returns a clean error for graceful fallback.
	deadURL := prefillSrv.URL
	prefillSrv.Close()
	deadClient := NewRemotePrefillClient(deadURL, &http.Client{Timeout: 2 * time.Second})
	if _, err := deadClient.PrefillIntoSlot(context.Background(), 1, decodeEng, prompt, 4); err == nil {
		t.Fatal("expected error when prefill server is unreachable")
	}

	// Error status checks on a fresh mux.
	checkMux := http.NewServeMux()
	RegisterDisaggPrefillHandler(checkMux, prefillEng)
	badSrv := httptest.NewServer(checkMux)
	defer badSrv.Close()

	respGet, err := http.Get(badSrv.URL + DisaggPrefillPath)
	if err != nil {
		t.Fatal(err)
	}
	respGet.Body.Close()
	if respGet.StatusCode != http.StatusMethodNotAllowed {
		t.Fatalf("GET status=%d, want 405", respGet.StatusCode)
	}

	bodyEmpty, _ := json.Marshal(DisaggPrefillRequest{PromptIDs: nil})
	respEmpty, err := http.Post(badSrv.URL+DisaggPrefillPath, "application/json", bytes.NewReader(bodyEmpty))
	if err != nil {
		t.Fatal(err)
	}
	respEmpty.Body.Close()
	if respEmpty.StatusCode != http.StatusBadRequest {
		t.Fatalf("empty prompt status=%d, want 400", respEmpty.StatusCode)
	}

	// Engine without SlotKVExporter returns 501.
	type plainEngine struct{ GlimmerEngine }
	noExpMux := http.NewServeMux()
	RegisterDisaggPrefillHandler(noExpMux, plainEngine{GlimmerEngine: newMockDisaggEngine(1, 4)})
	noExpSrv := httptest.NewServer(noExpMux)
	defer noExpSrv.Close()
	bodyOK, _ := json.Marshal(DisaggPrefillRequest{PromptIDs: []int{1, 2}})
	respNoExp, err := http.Post(noExpSrv.URL+DisaggPrefillPath, "application/json", bytes.NewReader(bodyOK))
	if err != nil {
		t.Fatal(err)
	}
	respNoExp.Body.Close()
	if respNoExp.StatusCode != http.StatusNotImplemented {
		t.Fatalf("non-exporter status=%d, want 501", respNoExp.StatusCode)
	}
}

type mockDisaggServeEngine struct {
	*mockDisaggEngine
	prefillCalls   atomic.Int64
	reuseCalls     atomic.Int64
	importCalls    atomic.Int64
	stepCalls      atomic.Int64
	mixedCalls     atomic.Int64
	slotSeqLen     []int
	enableMixed    bool
	enableReuse    bool
	importFailNext atomic.Bool
}

func newMockDisaggServeEngine(maxSlots, kvBits int, enableMixed, enableReuse bool) *mockDisaggServeEngine {
	return &mockDisaggServeEngine{
		mockDisaggEngine: newMockDisaggEngine(maxSlots, kvBits),
		slotSeqLen:       make([]int, maxSlots),
		enableMixed:      enableMixed,
		enableReuse:      enableReuse,
	}
}

func (m *mockDisaggServeEngine) SetSlotSeqLen(slot, seqLen int) {
	m.mu.Lock()
	m.slotSeqLen[slot] = seqLen
	m.mu.Unlock()
}

func (m *mockDisaggServeEngine) PrefillSlot(slot int, promptIDs []int, overrides map[int][]float32) (int, error) {
	m.prefillCalls.Add(1)
	ft, err := m.mockDisaggEngine.PrefillSlot(slot, promptIDs, overrides)
	m.SetSlotSeqLen(slot, len(promptIDs))
	return ft, err
}

func (m *mockDisaggServeEngine) PrefillSlotReuse(slot int, promptIDs []int, reuse int, overrides map[int][]float32) (int, error) {
	m.reuseCalls.Add(1)
	ft, err := m.mockDisaggEngine.PrefillSlot(slot, promptIDs, overrides)
	m.SetSlotSeqLen(slot, len(promptIDs))
	return ft, err
}

func (m *mockDisaggServeEngine) ImportSlotKV(slot int, snap *museglimmer.SlotKVSnapshot) error {
	m.importCalls.Add(1)
	if m.importFailNext.CompareAndSwap(true, false) {
		return http.ErrNotSupported
	}
	if err := m.mockDisaggEngine.ImportSlotKV(slot, snap); err != nil {
		return err
	}
	m.SetSlotSeqLen(slot, snap.SeqLen)
	return nil
}

func (m *mockDisaggServeEngine) StepBatchSlots(slots, tokenIDs []int) ([]int, error) {
	m.stepCalls.Add(1)
	out, err := m.mockDisaggEngine.StepBatchSlots(slots, tokenIDs)
	if err == nil {
		m.mu.Lock()
		for _, s := range slots {
			m.slotSeqLen[s] = len(m.slotTokens[s])
		}
		m.mu.Unlock()
	}
	return out, err
}

type mockDisaggMixedEngine struct {
	*mockDisaggServeEngine
}

func (m *mockDisaggMixedEngine) MaxMixedBatchTokens() int { return 64 }

func (m *mockDisaggMixedEngine) StepMixedBatchSlots(slots, positions, tokenIDs, logitRows []int) ([]int, error) {
	m.mixedCalls.Add(1)
	m.mu.Lock()
	defer m.mu.Unlock()
	logitSet := make(map[int]int, len(logitRows))
	for i, r := range logitRows {
		logitSet[r] = i
	}
	preds := make([]int, len(logitRows))
	for i, s := range slots {
		pos := positions[i]
		if pos < len(m.slotTokens[s]) {
			m.slotTokens[s] = m.slotTokens[s][:pos]
		}
		m.slotTokens[s] = append(m.slotTokens[s], tokenIDs[i])
		m.slotSeqLen[s] = len(m.slotTokens[s])
		if li, ok := logitSet[i]; ok {
			preds[li] = m.nextTokenLocked(m.slotTokens[s])
		}
	}
	return preds, nil
}

func makeDisaggPrompt(n, seed int) []int {
	p := make([]int, n)
	for i := range p {
		p[i] = 1 + ((i*7 + seed*13) % 500)
	}
	return p
}

func readJSONStats(t *testing.T, mux *http.ServeMux, path string) map[string]any {
	t.Helper()
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, path, nil)
	mux.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET %s status=%d body=%s", path, rec.Code, rec.Body.String())
	}
	var out map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
		t.Fatalf("GET %s invalid json: %v", path, err)
	}
	return out
}

func TestServeBatcherDisaggOffload(t *testing.T) {
	t.Setenv("EOS_DISAGG_MIN_TOKENS", "32")
	t.Setenv("EOS_MULTISLOT_SPEC", "0")

	for _, tc := range []struct {
		name  string
		mixed bool
	}{
		{name: "admit", mixed: false},
		{name: "admitMixed", mixed: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			prefillEng := newMockDisaggEngine(4, 4)
			prefillMux := http.NewServeMux()
			RegisterDisaggPrefillHandler(prefillMux, prefillEng)
			prefillSrv := httptest.NewServer(prefillMux)
			defer prefillSrv.Close()

			baseEng := newMockDisaggServeEngine(2, 4, tc.mixed, true)
			var eng GlimmerEngine = baseEng
			if tc.mixed {
				eng = &mockDisaggMixedEngine{mockDisaggServeEngine: baseEng}
			}

			// Compute reference greedy continuation locally.
			prompt := makeDisaggPrompt(48, 3)
			refFirst, err := baseEng.mockDisaggEngine.PrefillSlot(0, prompt, nil)
			if err != nil {
				t.Fatal(err)
			}
			want := []int{refFirst}
			cur := refFirst
			for i := 0; i < 4; i++ {
				nxt, err := baseEng.mockDisaggEngine.StepBatchSlots([]int{0}, []int{cur})
				if err != nil {
					t.Fatal(err)
				}
				cur = nxt[0]
				want = append(want, cur)
			}
			baseEng.ResetSlot(0)

			mux, batcher := newServeMuxAndBatcher("test-model", eng, nil, 2, "", nil)
			defer batcher.close()
			batcher.setRemotePrefill(NewRemotePrefillClient(prefillSrv.URL, nil))

			// (a) End-to-end remote prefill -> ImportSlotKV -> local batched decode continuation.
			res := batcher.submit(&batchRequest{promptIDs: prompt, maxTokens: 5})
			if res.err != nil {
				t.Fatalf("remote offload submit err: %v", res.err)
			}
			if !slices.Equal(res.tokens, want) {
				t.Fatalf("tokens mismatch: got %v want %v", res.tokens, want)
			}
			if got := baseEng.importCalls.Load(); got != 1 {
				t.Fatalf("importCalls=%d, want 1", got)
			}
			if got := baseEng.prefillCalls.Load(); got != 0 {
				t.Fatalf("prefillCalls=%d, want 0", got)
			}
			if got := baseEng.mixedCalls.Load(); got != 0 {
				t.Fatalf("mixedCalls=%d, want 0", got)
			}
			if got := baseEng.stepCalls.Load(); got < 4 {
				t.Fatalf("expected >=4 batched decode steps after remote prefill, got %d", got)
			}

			// (c) Bypass when local prefix cache already covers >= 50% of prompt.
			warmPrompt := append([]int(nil), prompt...)
			warmPrompt = append(warmPrompt, 991, 992, 993, 994)
			resWarm := batcher.submit(&batchRequest{promptIDs: warmPrompt, maxTokens: 3})
			if resWarm.err != nil {
				t.Fatalf("warm prefix submit err: %v", resWarm.err)
			}
			if resWarm.stats.PrefixCachedTokens < len(warmPrompt)/2 {
				t.Fatalf("expected prefix reuse >= %d, got %d", len(warmPrompt)/2, resWarm.stats.PrefixCachedTokens)
			}
			if got := baseEng.importCalls.Load(); got != 1 {
				t.Fatalf("expected remote prefill bypassed on warm prefix; importCalls=%d want 1", got)
			}
			if tc.mixed {
				if got := baseEng.mixedCalls.Load(); got == 0 {
					t.Fatalf("expected local mixed chunked prefill for warm prefix bypass")
				}
			} else {
				if got := baseEng.reuseCalls.Load(); got != 1 {
					t.Fatalf("expected local reuseCalls=1 for warm prefix bypass, got %d", got)
				}
			}

			// (b) Graceful fallback when remote prefill server fails / unreachable.
			coldPrompt := makeDisaggPrompt(40, 99)
			baseEng.importFailNext.Store(true)
			resImpFail := batcher.submit(&batchRequest{promptIDs: coldPrompt, maxTokens: 3})
			if resImpFail.err != nil {
				t.Fatalf("import failure fallback err: %v", resImpFail.err)
			}

			prefillSrv.Close()
			coldPrompt2 := makeDisaggPrompt(40, 123)
			resDead := batcher.submit(&batchRequest{promptIDs: coldPrompt2, maxTokens: 3})
			if resDead.err != nil {
				t.Fatalf("unreachable fallback err: %v", resDead.err)
			}
			if !tc.mixed && baseEng.prefillCalls.Load() < 2 {
				t.Fatalf("expected >=2 local fallback prefills, got %d", baseEng.prefillCalls.Load())
			}

			// (d) /healthz & /v1/stats report disagg_* counters accurately.
			for _, ep := range []string{"/healthz", "/v1/stats"} {
				st := readJSONStats(t, mux, ep)
				if got, _ := st["disagg_prefill_node"].(string); got != prefillSrv.URL {
					t.Fatalf("%s disagg_prefill_node=%q, want %q", ep, got, prefillSrv.URL)
				}
				if got, _ := st["disagg_prefills_ok"].(float64); int(got) != 1 {
					t.Fatalf("%s disagg_prefills_ok=%v, want 1", ep, st["disagg_prefills_ok"])
				}
				if got, _ := st["disagg_prefills_fallback"].(float64); int(got) != 2 {
					t.Fatalf("%s disagg_prefills_fallback=%v, want 2", ep, st["disagg_prefills_fallback"])
				}
				if got, _ := st["disagg_bytes_rx"].(float64); got <= 0 {
					t.Fatalf("%s disagg_bytes_rx=%v, want > 0", ep, st["disagg_bytes_rx"])
				}
			}
		})
	}
}
