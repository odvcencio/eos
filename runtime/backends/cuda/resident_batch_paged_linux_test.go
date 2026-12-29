//go:build linux && (amd64 || arm64)

package cuda

import (
	"context"
	"slices"
	"testing"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

func TestKudaQ4PagedBatchParity(t *testing.T) {
	t.Setenv("EOS_KUDA", "all")
	testRecurrentMoECUDABatchParity(t, true)
}

func newPagedBatchTestExperts(t *testing.T, hidden, width, topK, layers, experts, maxBatch int) *ResidentExperts {
	t.Helper()
	// Keep the fixture small while exercising distinct page data and LRU eviction.
	packing := backend.ExpertQ4
	slots := topK * maxBatch
	bank := hotTestReader(packing, hidden, width, slots)
	gates, _ := bank(0, false)
	downs, _ := bank(0, true)
	gate := packing.MatrixBytes(2*width, hidden)
	down := packing.MatrixBytes(hidden, width)
	read := func(layer, id int) (backend.Q4ExpertPage, error) {
		i := (id + 17*layer) % slots
		return backend.Q4ExpertPage{GateUp: gates[i*gate : (i+1)*gate], Down: downs[i*down : (i+1)*down]}, nil
	}
	m, err := NewPagedQ4Experts(context.Background(), 0, hidden, width, topK, layers, experts, read, int64(slots*(gate+down)), 64)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = m.Close() })
	if m.r.smMajor*10+m.r.smMinor < 75 {
		t.Skip("requires SM75")
	}
	ok, err := m.EnablePagedQ4Decode(func(layer, id int, a, b []byte) error {
		page, _ := read(layer, id)
		copy(a, page.GateUp)
		copy(b, page.Down)
		return nil
	})
	if err != nil || !ok {
		t.Fatalf("enable mapped paging: %v, %v", ok, err)
	}
	m.SetFP16State(false, true)
	if err := m.SetKVFormat(backend.RecurrentMoEKVQ4); err != nil {
		t.Fatal(err)
	}
	return m
}

func checkPagedBatchStats(t *testing.T, before, after RoutedQ4Stats, batch, steps, layers int) {
	t.Helper()
	work := uint64(batch * steps * layers)
	// The first step rebuilds the directory without replaying a captured reset.
	if got := after.RoutedDecodeGraphReplays - before.RoutedDecodeGraphReplays; got != uint64(steps-1) {
		t.Fatalf("B=%d graph replays=%d, want %d", batch, got, steps-1)
	}
	if got := after.KudaQ4GroupPlans - before.KudaQ4GroupPlans; got != uint64(steps*layers) {
		t.Fatalf("B=%d group plans=%d, want %d", batch, got, steps*layers)
	}
	if got := after.KudaRouterBF16Tokens - before.KudaRouterBF16Tokens; got != work {
		t.Fatalf("B=%d router tokens=%d, want %d", batch, got, work)
	}
	if got := after.KudaTop8Tokens - before.KudaTop8Tokens; got != work {
		t.Fatalf("B=%d top-8 tokens=%d, want %d", batch, got, work)
	}
	if batch == 1 {
		steps, work = 0, 0
	}
	if got := after.KudaQ4BatchTokens - before.KudaQ4BatchTokens; got != work {
		t.Fatalf("B=%d batched projections=%d, want %d", batch, got, work)
	}
	if got := after.KudaQ4BatchDecodeSteps - before.KudaQ4BatchDecodeSteps; got != uint64(steps) {
		t.Fatalf("B=%d decode steps=%d, want %d", batch, got, steps)
	}
	if got := after.KudaQ4BatchDecodeTokens - before.KudaQ4BatchDecodeTokens; got != uint64(steps*batch) {
		t.Fatalf("B=%d decoded tokens=%d, want %d", batch, got, steps*batch)
	}
}

func TestKudaQ4PagedBatchSharedDispatch(t *testing.T) {
	r := &RoutedQ4{hidden: 2048, smMajor: 8}
	s := &residentSharedExpert{
		layers: []sharedExpertLayer{{format: sharedFormatQ4}}, width: 512, tokens: 2, qTokens: 2, out: 1, qCodes: 1,
		scoreFn: 1, quantizeQ4: 2, gateUpQ4One: 3, downQ4One: 4, gateUpQ4TC8: 5, downQ4TC8: 6,
	}
	var calls []uintptr
	r.d.launch = func(kernel uintptr, _, _, _, _, _, _, _ uint32, _ uintptr, _, _ unsafe.Pointer) int32 {
		calls = append(calls, kernel)
		return 0
	}
	if err := s.forwardPagedBatch(r, 0, 2, 16, 32); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(calls, []uintptr{1, 2, 3, 3, 2, 4, 4}) {
		t.Fatalf("paged shared decode kernels=%v", calls)
	}
	calls = nil
	if err := s.forward(r, 0, 2, 16, 32); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(calls, []uintptr{1, 2, 5, 2, 6}) {
		t.Fatalf("shared prefill kernels=%v", calls)
	}
}

// Exercise a cached graph with two independent KV cursors and no CUDA driver.
// The pager must stay live through the readback, including on launch failure.
func TestKudaQ4PagedBatchReplay(t *testing.T) {
	if !backend.Q4MatVecQuantizesInput(4096, backend.RoutedQ4GroupSize) {
		t.Skip("batched CUDA attention requires quantized Q4 input")
	}
	m, p := testQ4Pager(t)
	r := m.r
	r.lib = 1
	m.banks = m.banks[:1]
	d := m.paged.device
	d.capacity, d.maxTokens = 16, 2
	m.prefill = &residentPrefill{tokens: 8, router: &residentPrefillRouter{}}
	m.delta = &residentDeltaNet{tokens: 8}
	m.residual = &residentResidualMix{tokens: 8}
	m.indexed = &residentIndexedAttention{
		tokens: 8, shape: indexedAttentionShape{heads: 16, width: 256, maxVisible: 16},
		intermediateWords: 8 * 16 * indexedAttentionDecodeSplits * (256 + 2),
	}
	m.shared = &residentSharedExpert{}
	m.prefillStack = &residentPrefillStack{}
	m.routedDecode = &residentRoutedDecode{}
	m.greedyReadout.down, m.vocabWeights = 1, 1
	if got := m.MaxResidentBatch(); got != 2 {
		t.Fatalf("imperative limit=%d, want 2", got)
	}
	r.upSoftcap = 1
	if got := m.MaxResidentBatch(); got != 1 {
		t.Fatalf("softcap limit=%d, want 1", got)
	}
	r.upSoftcap = 0
	if _, err := m.StepResidentBatch(make([]backend.RecurrentMoEBatchStepItem, 3)); err == nil || err.Error() != "CUDA resident batch decode is unavailable" {
		t.Fatalf("batch beyond page capacity: %v", err)
	}
	items := make([]backend.RecurrentMoEBatchStepItem, 2)
	sessions := make([]*deltaNetDecodeSession, 2)
	for i := range items {
		sessions[i] = &deltaNetDecodeSession{
			model: m, allocation: uint64(i + 1), state: []uint64{0}, routed: &residentRoutedDecodeState{},
			indexed: &residentIndexedDecode{capacity: 16, kvFormat: backend.RecurrentMoEKVQ4,
				layers: []residentIndexedKV{{keys: uint64(2*i + 1), values: uint64(2*i + 2), position: 3 * i}}},
		}
		items[i] = backend.RecurrentMoEBatchStepItem{Session: sessions[i], Input: make([]float32, r.hidden), SkipReadout: true}
	}
	r.d.push = func(uintptr) int32 { return 0 }
	r.d.pop = func(*uintptr) int32 { return 0 }
	r.d.alloc = func(addr *uint64, size uintptr) int32 { *addr = 256; return 0 }
	r.d.upload = func(uint64, unsafe.Pointer, uintptr) int32 { return 0 }
	st, err := m.ensureBatchState(sessions[0])
	if err != nil {
		t.Fatal(err)
	}
	st.graphs[0][batchModeAdvance][2] = 9
	st.graphCounts[0][batchModeAdvance][2] = residentBatchKudaCounts{bf16: 2, top8: 2, q4: 2}
	var launches, downloads, drains int
	r.decodeGraphs = &routedDecodeGraphs{stream: 7, launch: func(exec, stream uintptr) int32 {
		launches++
		if !p.active || p.groupTokens != 2 || exec != 9 || stream != 7 {
			t.Errorf("unexpected batch launch: active=%t group=%d exec=%d stream=%d", p.active, p.groupTokens, exec, stream)
		}
		if launches == 2 {
			return 1
		}
		return 0
	}}
	r.d.download = func(dst unsafe.Pointer, src uint64, bytes uintptr) int32 {
		downloads++
		if !p.active || bytes != 8 {
			t.Errorf("unexpected readback: active=%t bytes=%d", p.active, bytes)
		}
		*(*int32)(dst) = decodeRouterOK
		return 0
	}
	r.d.streamSync = func(uintptr) int32 {
		drains++
		if !p.active {
			t.Error("pager stopped before draining the stream")
		}
		return 0
	}
	if got, err := m.StepResidentBatch(items); err != nil || len(got) != 2 || p.active || drains != 0 {
		t.Fatalf("first batch: results=%d err=%v active=%t drains=%d", len(got), err, p.active, drains)
	}
	if _, err := m.StepResidentBatch(items); err == nil || p.active || d.populated != 0 {
		t.Fatalf("failed replay: err=%v active=%t populated=%d", err, p.active, d.populated)
	}
	if launches != 2 || downloads != 1 || drains != 1 {
		t.Fatalf("launches=%d downloads=%d drains=%d", launches, downloads, drains)
	}
	for i, s := range sessions {
		if !s.failed || s.indexed.layers[0].position != 3*i+1 {
			t.Errorf("slot %d failed=%t position=%d", i, s.failed, s.indexed.layers[0].position)
		}
	}
	stats := r.stats
	if stats.KudaQ4BatchDecodeSteps != 1 || stats.KudaQ4BatchDecodeTokens != 2 || stats.KudaQ4GroupPlans != 1 ||
		stats.RoutedDecodeGraphReplays != 1 || stats.KudaQ4BatchTokens != 2 || stats.KudaTop8Tokens != 2 || stats.KudaRouterBF16Tokens != 2 {
		t.Fatalf("failed launch changed successful replay counts: %+v", stats)
	}
}
