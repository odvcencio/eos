package eosruntime

import (
	"testing"

	"m31labs.dev/eos/runtime/backend"
)

func TestRecurrentMoEPromptCacheSnapshotsIsolateRecurrentState(t *testing.T) {
	state := &RecurrentMoETextState{position: 2, layers: []recurrentMoETextLayerState{
		{linear: &RecurrentMoELinearState{position: 2, conv: []float32{1}, recurrent: []float32{2}}, ple: recurrentMoEPLEState{tokens: []int{3}, conv: []float32{4}}},
		{attention: recurrentMoEAttentionState{position: 2, keys: []float32{5}, values: []float32{6}, indexKeys: []float32{7}, indexSum: []float32{8}}},
	}}
	cache := recurrentMoEPromptCache{limit: 1024}
	cache.remember([]int32{1, 2}, state, []float32{0.25})
	snapshot := cache.match([]int32{1, 2, 3}, 2)
	if snapshot == nil {
		t.Fatal("expected a block-aligned cache hit")
	}
	if snapshot.state.layers[0].linear == state.layers[0].linear {
		t.Fatal("cached DeltaNet state aliases the request")
	}
	fields := func(s *RecurrentMoETextState) []*float32 {
		l, p, a := s.layers[0].linear, &s.layers[0].ple, &s.layers[1].attention
		return []*float32{&l.conv[0], &l.recurrent[0], &p.conv[0], &a.keys[0], &a.values[0], &a.indexKeys[0], &a.indexSum[0]}
	}
	restored := snapshot.state.clonePromptState()
	for _, mutable := range []*RecurrentMoETextState{state, restored} {
		for _, value := range fields(mutable) {
			*value = -1
		}
		mutable.layers[0].ple.tokens[0] = -1
	}
	for _, value := range fields(snapshot.state) {
		if *value == -1 {
			t.Fatal("mutating a request changed its cached prompt state")
		}
	}
	if snapshot.state.layers[0].ple.tokens[0] != 3 {
		t.Fatal("mutating request token history changed its cached PLE history")
	}
	if cache.match([]int32{1, 2, 3}, 4) != nil || cache.match([]int32{1, 3, 3}, 2) != nil {
		t.Fatal("cache reused an unaligned or different prefix")
	}
}

type fakeResidentCloneSession struct {
	closed bool
	clones int
}

func (f *fakeResidentCloneSession) ForwardDeltaNetToken(int, []float32, []float32) error { return nil }
func (f *fakeResidentCloneSession) Close() error                                         { f.closed = true; return nil }
func (f *fakeResidentCloneSession) CopyFrom(backend.DeltaNetDecodeSession) error         { return nil }
func (f *fakeResidentCloneSession) Clone() (backend.DeltaNetDecodeSession, error) {
	f.clones++
	return &fakeResidentCloneSession{}, nil
}

func TestRecurrentMoEResidentPrefixCacheLifecycle(t *testing.T) {
	state1 := &RecurrentMoETextState{position: 3, layers: []recurrentMoETextLayerState{
		{linear: &RecurrentMoELinearState{position: 3}, ple: recurrentMoEPLEState{tokens: []int{1, 2, 3}}},
	}}
	state2 := &RecurrentMoETextState{position: 5, layers: []recurrentMoETextLayerState{
		{linear: &RecurrentMoELinearState{position: 5}, ple: recurrentMoEPLEState{tokens: []int{1, 2, 3, 4, 5}}},
	}}
	sess1 := &fakeResidentCloneSession{}
	sess2 := &fakeResidentCloneSession{}
	cache := recurrentMoEPromptCache{limit: 1024}

	// Post-prompt snapshot (cloned) -> resPrefix
	if took := cache.rememberResident(nil, []int32{1, 2, 3}, state1, []float32{0.5}, &recurrentMoEDeviceDecode{delta: sess1}, 16, 256, true); took {
		t.Fatal("cloneDevice=true should not take ownership of caller device")
	}
	if sess1.clones != 1 {
		t.Fatalf("expected 1 clone on rememberResident, got %d", sess1.clones)
	}
	// End-of-turn snapshot (moved) -> resFull
	if took := cache.rememberResident(nil, []int32{1, 2, 3, 4, 5}, state2, nil, &recurrentMoEDeviceDecode{delta: sess2}, 16, 256, false); !took {
		t.Fatal("cloneDevice=false should take ownership of caller device")
	}

	// Longest matching prefix wins (5 tokens > 3 tokens).
	if hit := cache.matchResident([]int32{1, 2, 3, 4, 5, 6}, 12, false); hit == nil || len(hit.tokens) != 5 {
		t.Fatalf("expected 5-token resident hit, got %+v", hit)
	}
	// Divergent suffix after token 3 falls back cleanly to 3-token resPrefix.
	if hit := cache.matchResident([]int32{1, 2, 3, 9, 9}, 12, false); hit == nil || len(hit.tokens) != 3 {
		t.Fatalf("expected 3-token resident hit, got %+v", hit)
	}
	// Capacity overflow must miss when session is not growable.
	if hit := cache.matchResident([]int32{1, 2, 3, 4, 5, 6}, 32, true); hit != nil {
		t.Fatalf("expected miss when reqCap exceeds non-growable snapshot capacity, got %+v", hit)
	}
	// Exact length match without logits must miss; with logits hits.
	if hit := cache.matchResident([]int32{1, 2, 3, 4, 5}, 10, false); hit == nil || len(hit.tokens) != 3 {
		t.Fatalf("expected fallback to 3-token prefix when 5-token entry has no logits, got %+v", hit)
	}
	if hit := cache.matchResident([]int32{1, 2, 3}, 10, false); hit == nil || len(hit.tokens) != 3 || len(hit.logits) != 1 {
		t.Fatalf("expected exact 3-token hit with logits, got %+v", hit)
	}

	// Closing the cache closes held resident sessions cleanly.
	cache.close()
	if !sess2.closed {
		t.Fatal("expected cache.close() to close transferred resident session")
	}
}

func TestRecurrentMoEResidentPrefixCacheMultiUserLRU(t *testing.T) {
	makeState := func(pos int) *RecurrentMoETextState {
		return &RecurrentMoETextState{position: pos, layers: []recurrentMoETextLayerState{
			{linear: &RecurrentMoELinearState{position: pos}, ple: recurrentMoEPLEState{tokens: make([]int, pos)}},
		}}
	}
	cache := recurrentMoEPromptCache{limit: 4096}
	defer cache.close()

	// Insert 4 distinct user prefixes; all 4 must stay resident without evicting each other.
	sessions := make([]*fakeResidentCloneSession, 4)
	for i := range 4 {
		sess := &fakeResidentCloneSession{}
		sessions[i] = sess
		tokens := []int32{int32(100 + i), 1, 2}
		if took := cache.rememberResident(nil, tokens, makeState(3), nil, &recurrentMoEDeviceDecode{delta: sess}, 16, 256, false); !took {
			t.Fatalf("user %d snapshot not taken", i)
		}
	}
	for i := range 4 {
		hit := cache.matchResident([]int32{int32(100 + i), 1, 2, 3}, 12, false)
		if hit == nil || len(hit.tokens) != 3 || hit.tokens[0] != int32(100+i) {
			t.Fatalf("expected user %d prefix hit, got %+v", i, hit)
		}
	}
	if len(cache.resEntries) != 4 {
		t.Fatalf("len(resEntries) = %d, want 4", len(cache.resEntries))
	}

	// Touch user 0 via matchResident so user 1 becomes the LRU victim when exceeding maxResidentPrefixEntries.
	if hit := cache.matchResident([]int32{100, 1, 2, 9}, 12, false); hit == nil {
		t.Fatal("expected user 0 hit")
	}
	extraCount := maxResidentPrefixEntries - 4 + 1
	extra := make([]*fakeResidentCloneSession, extraCount)
	for i := range extraCount {
		sess := &fakeResidentCloneSession{}
		extra[i] = sess
		tokens := []int32{int32(200 + i), 1, 2}
		if took := cache.rememberResident(nil, tokens, makeState(3), nil, &recurrentMoEDeviceDecode{delta: sess}, 16, 256, false); !took {
			t.Fatalf("extra %d snapshot not taken", i)
		}
	}
	if len(cache.resEntries) != maxResidentPrefixEntries {
		t.Fatalf("len(resEntries) = %d, want %d", len(cache.resEntries), maxResidentPrefixEntries)
	}
	if sessions[0].closed {
		t.Fatal("MRU user 0 should still be resident")
	}
	if !sessions[1].closed {
		t.Fatal("LRU user 1 should have been evicted and closed")
	}

	// Over-budget insert evicts oldest entries until total bytes <= limit.
	big := &fakeResidentCloneSession{}
	if took := cache.rememberResident(nil, []int32{900, 1}, makeState(2), nil, &recurrentMoEDeviceDecode{delta: big}, 16, 4000, false); !took {
		t.Fatal("big snapshot not taken")
	}
	if len(cache.resEntries) != 1 || cache.totalResidentBytes() != 4000 {
		t.Fatalf("after budget eviction: entries=%d bytes=%d", len(cache.resEntries), cache.totalResidentBytes())
	}
	if !sessions[0].closed {
		t.Fatal("expected user 0 to be evicted by budget")
	}
}
