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
