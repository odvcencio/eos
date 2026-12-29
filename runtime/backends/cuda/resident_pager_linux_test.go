//go:build linux && (amd64 || arm64)

package cuda

import (
	"bytes"
	"errors"
	"fmt"
	"runtime"
	"sync/atomic"
	"testing"
	"time"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

func testQ4Pager(t *testing.T) (*ResidentExperts, *q4DecodePager) {
	t.Helper()
	r := &RoutedQ4{topK: 8, hidden: 128, width: 128, gateBytes: 32, downBytes: 16, cache: &routedQ4Cache{}}
	p := &q4DecodePager{
		plan: 1, scatter: 2, addr: 256, control: new([32]uint32),
		stage: make([]byte, 8*(r.gateBytes+r.downBytes)), done: make(chan error, 1),
	}
	t.Cleanup(func() { p.stop.Store(true) })
	d := &deviceQ4Cache{decode: p, capacity: 8, populated: 8}
	m := &ResidentExperts{r: r, numExperts: 256, banks: make([][2]uint64, 8), paged: &pagedQ4{device: d}}
	return m, p
}

// Simulate the GPU's request and reply handshake. The mailbox is reused
// only after the worker has published the matching acknowledgement.
func publishQ4(p *q4DecodePager, word, want uint32) error {
	atomic.StoreUint32(&p.control[0], word)
	until := time.Now().Add(2 * time.Second)
	for atomic.LoadUint32(&p.control[16]) != want {
		if time.Now().After(until) {
			return fmt.Errorf("request %#x got reply %#x, want %#x", word, atomic.LoadUint32(&p.control[16]), want)
		}
		runtime.Gosched()
	}
	return nil
}

func finishQ4Pager(t *testing.T, p *q4DecodePager, m *ResidentExperts, submitErr error) error {
	t.Helper()
	result := make(chan error, 1)
	go func() { result <- p.finish(m, submitErr) }()
	select {
	case err := <-result:
		if p.active || !p.stop.Load() {
			t.Fatal("pager still active after finish")
		}
		return err
	case <-time.After(4 * time.Second):
		t.Fatal("pager worker did not finish")
		return nil
	}
}

func TestKudaQ4PagerPublications(t *testing.T) {
	m, p := testQ4Pager(t)
	var reads atomic.Int32
	p.read = func(layer, expert int, gate, down []byte) error {
		if len(gate) != 32 || cap(gate) != 32 || len(down) != 16 || cap(down) != 16 {
			return errors.New("unexpected staging bounds")
		}
		reads.Add(1)
		for i := range gate {
			gate[i] = byte(layer + 1)
		}
		for i := range down {
			down[i] = byte(expert)
		}
		return nil
	}
	p.start(m)
	for layer := range m.banks {
		n := layer + 1
		for i := range n {
			p.control[2+i] = uint32((7-i)<<16 | (255 - i))
		}
		word := uint32(n<<16 | (layer + 1))
		if err := publishQ4(p, word, word); err != nil {
			t.Fatal(err)
		}
		for i := range n {
			slot := p.stage[i*48 : (i+1)*48]
			if !bytes.Equal(slot[:32], bytes.Repeat([]byte{byte(layer + 1)}, 32)) ||
				!bytes.Equal(slot[32:], bytes.Repeat([]byte{byte(255 - i)}, 16)) {
				t.Fatalf("layer %d page %d has wrong layout or order", layer, i)
			}
		}
	}
	if err := finishQ4Pager(t, p, m, nil); err != nil {
		t.Fatal(err)
	}
	s := m.r.stats
	if reads.Load() != 36 || s.CacheMisses != 36 || s.CacheHits != 28 || s.CacheEvictions != 36 ||
		s.KudaQ4DecodePlans != 8 || s.KudaQ4DecodeFills != 8 || s.ExpertBytesUploaded != 36*48 {
		t.Fatalf("reads=%d misses=%d hits=%d evictions=%d plans=%d fills=%d bytes=%d", reads.Load(),
			s.CacheMisses, s.CacheHits, s.CacheEvictions, s.KudaQ4DecodePlans, s.KudaQ4DecodeFills, s.ExpertBytesUploaded)
	}
}

func TestKudaQ4PagerBounds(t *testing.T) {
	for _, tc := range []struct {
		name         string
		word, second uint32
	}{
		{"zero-layer-tag", 1 << 16, 0},
		{"past-last-layer", 1<<16 | 9, 0},
		{"empty", 1, 0},
		{"too-many", 9<<16 | 1, 0},
		{"bad-slot", 2<<16 | 1, 8 << 16},
		{"bad-expert", 2<<16 | 1, 256},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m, p := testQ4Pager(t)
			var reads atomic.Int32
			p.read = func(int, int, []byte, []byte) error { reads.Add(1); return nil }
			p.start(m)
			p.control[3] = tc.second
			if err := publishQ4(p, tc.word, ^uint32(0)); err != nil {
				t.Fatal(err)
			}
			if err := finishQ4Pager(t, p, m, nil); err == nil || reads.Load() != 0 || m.paged.device.populated != 0 {
				t.Fatalf("error=%v reads=%d populated=%d", err, reads.Load(), m.paged.device.populated)
			}
		})
	}
}

func TestKudaQ4PagerReadRetry(t *testing.T) {
	m, p := testQ4Pager(t)
	failure := errors.New("missing page")
	p.read = func(int, int, []byte, []byte) error { return failure }
	p.start(m)
	const word = 1<<16 | 3
	if err := publishQ4(p, word, ^uint32(0)); err != nil {
		t.Fatal(err)
	}
	if err := finishQ4Pager(t, p, m, nil); !errors.Is(err, failure) || m.paged.device.populated != 0 {
		t.Fatalf("failed read left populated=%d, error=%v", m.paged.device.populated, err)
	}
	p.read = func(int, int, []byte, []byte) error { return nil }
	p.start(m)
	if err := publishQ4(p, word, word); err != nil {
		t.Fatal(err)
	}
	if err := finishQ4Pager(t, p, m, nil); err != nil {
		t.Fatal(err)
	}
	if d, s := m.paged.device, m.r.stats; d.populated != 1 || s.CacheMisses != 1 || s.CacheEvictions != 0 || s.KudaQ4PlanRoutes != 64 {
		t.Fatalf("retry populated=%d misses=%d evictions=%d routes=%d", d.populated, s.CacheMisses, s.CacheEvictions, s.KudaQ4PlanRoutes)
	}
}

func TestKudaQ4PagerHits(t *testing.T) {
	m, p := testQ4Pager(t)
	r := m.r
	var plans, copies, downloads, drains int
	r.d.download = func(unsafe.Pointer, uint64, uintptr) int32 { downloads++; return 0 }
	r.d.streamSync = func(uintptr) int32 { drains++; return 0 }
	r.d.launch = func(fn uintptr, _, _, _, _, _, _, _ uint32, _ uintptr, args, _ unsafe.Pointer) int32 {
		switch fn {
		case p.plan:
			plans++
		case p.scatter:
			copies++
			ptrs := unsafe.Slice((*unsafe.Pointer)(args), 7)
			if *(*uint64)(ptrs[1]) != p.addr+128 {
				t.Error("scatter read from the control area")
			}
		}
		return 0
	}
	p.start(m)
	for layer := range m.banks {
		if err := m.enqueueRouted(layer, 16, 8); err != nil {
			t.Fatal(err)
		}
	}
	if err := finishQ4Pager(t, p, m, nil); err != nil {
		t.Fatal(err)
	}
	if plans != 8 || copies != 8 || downloads != 0 || drains != 0 ||
		r.stats.CacheHits != 64 || r.stats.KudaQ4DecodeFills != 0 || r.stats.KudaQ4Plans != 8 {
		t.Fatalf("plans=%d copies=%d downloads=%d drains=%d hits=%d fills=%d", plans, copies, downloads, drains, r.stats.CacheHits, r.stats.KudaQ4DecodeFills)
	}
}

func TestKudaQ4PagerEarlyDrain(t *testing.T) {
	m, p := testQ4Pager(t)
	submitErr := errors.New("projection failed")
	p.read = func(int, int, []byte, []byte) error { return nil }
	var drained bool
	m.r.d.streamSync = func(stream uintptr) int32 {
		// Simulate a previously queued kernel publishing during the drain.
		const word = 1<<16 | 1
		drained = stream == 0 && publishQ4(p, word, word) == nil
		return 0
	}
	p.start(m)
	if err := finishQ4Pager(t, p, m, submitErr); !errors.Is(err, submitErr) || !drained || m.paged.device.populated != 0 || m.r.stats.CacheMisses != 0 {
		t.Fatalf("error=%v drained=%v populated=%d misses=%d", err, drained, m.paged.device.populated, m.r.stats.CacheMisses)
	}
}

func TestKudaQ4PagerRejectsStaleLayer(t *testing.T) {
	m, p := testQ4Pager(t)
	p.read = func(int, int, []byte, []byte) error { return nil }
	p.start(m)
	const word = 1<<16 | 4
	if err := publishQ4(p, word, word); err != nil {
		t.Fatal(err)
	}
	// Changing only the count for a layer must not reopen its page window.
	if err := publishQ4(p, 2<<16|4, ^uint32(0)); err != nil {
		t.Fatal(err)
	}
	if err := finishQ4Pager(t, p, m, nil); err == nil || m.paged.device.populated != 0 || m.r.stats.CacheMisses != 0 {
		t.Fatalf("error=%v populated=%d misses=%d", err, m.paged.device.populated, m.r.stats.CacheMisses)
	}
}

func TestKudaQ4PagerDeviceFailure(t *testing.T) {
	m, p := testQ4Pager(t)
	p.start(m)
	atomic.StoreUint32(&p.control[1], 1)
	if err := finishQ4Pager(t, p, m, nil); err == nil || m.paged.device.populated != 0 || m.r.stats.CacheHits != 0 {
		t.Fatalf("error=%v populated=%d hits=%d", err, m.paged.device.populated, m.r.stats.CacheHits)
	}
	p.start(m)
	if err := finishQ4Pager(t, p, m, nil); err != nil {
		t.Fatalf("stale device error on retry: %v", err)
	}
}

func TestKudaQ4PagerSerialGraphs(t *testing.T) {
	m, _ := testQ4Pager(t)
	m.r.lib = 1
	m.r.decodeGraphs = &routedDecodeGraphs{stream: 1}
	m.prefill = &residentPrefill{tokens: 8, router: &residentPrefillRouter{}}
	m.delta = &residentDeltaNet{tokens: 8}
	m.residual = &residentResidualMix{tokens: 8}
	m.indexed = &residentIndexedAttention{
		tokens: 8, shape: indexedAttentionShape{heads: 1, width: 256},
		intermediateWords: 8 * indexedAttentionDecodeSplits * (256 + 2),
	}
	m.shared = &residentSharedExpert{}
	m.prefillStack = &residentPrefillStack{}
	m.routedDecode = &residentRoutedDecode{}
	m.greedyReadout.down, m.vocabWeights = 1, 1
	if got := m.MaxResidentBatch(); got != 1 {
		t.Fatalf("paged batch limit = %d, want 1", got)
	}
	if got := m.MaxDraftBatchTokens(); got != 0 {
		t.Fatalf("paged draft capacity = %d, want 0", got)
	}
	if _, err := m.StepResidentBatch(make([]backend.RecurrentMoEBatchStepItem, 2)); err == nil || err.Error() != "CUDA resident batch decode is unavailable" {
		t.Fatalf("paged batch should decline before checking inputs, got %v", err)
	}
	s := &deltaNetDecodeSession{model: m, routed: &residentRoutedDecodeState{}}
	if got, err := s.VerifyResidentDraft(nil, nil, nil, []int32{1}); err != nil || got != nil {
		t.Fatalf("paged draft = %v, %v, want fallback", got, err)
	}
	tree := backend.RecurrentMoEDraftTree{
		Tokens: []int32{0, 1, 2}, Parents: []int32{-1, 0, 0}, Depths: []int32{0, 1, 1},
	}
	if got, err := s.VerifyResidentDraftTree(nil, nil, nil, tree); err != nil || got != nil {
		t.Fatalf("paged tree = %v, %v, want fallback", got, err)
	}
	m.paged = nil
	if batch, draft := m.MaxResidentBatch(), m.MaxDraftBatchTokens(); batch != 8 || draft != 8 {
		t.Fatalf("resident limits = %d, %d, want 8, 8", batch, draft)
	}
}

func TestKudaQ4PagerConcurrentWindow(t *testing.T) {
	m, p := testQ4Pager(t)
	for i := range 8 {
		p.control[2+i] = uint32(i<<16 | i)
	}
	ready := make(chan struct{})
	var started, finished atomic.Int32
	first := errors.New("first page failed")
	p.read = func(layer, id int, gate, down []byte) error {
		if started.Add(1) == 8 {
			close(ready)
		}
		select {
		case <-ready:
		case <-time.After(3 * time.Second):
			return errors.New("window did not overlap")
		}
		defer finished.Add(1)
		if id == 0 {
			return first
		}
		if id == 7 {
			return errors.New("last page failed")
		}
		return nil
	}
	if err := p.fill(m, 0, 0, 8); !errors.Is(err, first) || finished.Load() != 8 {
		t.Fatalf("expected all readers joined and first route error, got %v after %d reads", err, finished.Load())
	}
}
