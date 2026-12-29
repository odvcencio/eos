//go:build linux && (amd64 || arm64)

package cuda

import (
	"errors"
	"os"
	"slices"
	"sync/atomic"
	"testing"
	"time"

	"m31labs.dev/eos/runtime/backend"
)

func stagedTestPager(t *testing.T) (*ResidentExperts, *q4DecodePager) {
	t.Helper()
	m, p := testQ4GroupPager(t, 8)
	p.pipeline, p.split = 7, 8
	p.stage = make([]byte, 24*48)
	p.preview = make([]uint32, 64*len(m.banks))
	for i := range p.preview {
		p.preview[i] = uint32(i%64) * 65537
	}
	return m, p
}

func stagedPublish(t *testing.T, p *q4DecodePager, window, remaining int, reject bool) {
	t.Helper()
	n := min(8, remaining)
	p.control[10] = uint32(remaining)
	for i := range n {
		p.control[2+i] = uint32(window*8+i) * 65537
	}
	word := q4GroupWord(0, window, n)
	want := word
	if reject {
		want = ^uint32(0)
	}
	if err := publishQ4(p, word, want); err != nil {
		t.Fatal(err)
	}
}

func TestKudaQ4GroupPagerStagePriority(t *testing.T) {
	m, p := stagedTestPager(t)
	started := make(chan int, 24)
	var release [24]chan struct{}
	for i := range release {
		release[i] = make(chan struct{}, 1)
	}
	var active atomic.Int32
	p.read = func(_, id int, _, _ []byte) error {
		n := active.Add(1)
		defer active.Add(-1)
		if n > 8 {
			t.Errorf("started %d reads with current bank still blocked", n)
		}
		started <- id
		<-release[id]
		return nil
	}
	p.startWorker(m, 8, true)
	defer func() {
		for _, gate := range release {
			close(gate)
		}
		if err := finishQ4Pager(t, p, m, nil); err != nil {
			t.Error(err)
		}
	}()
	next := func() int {
		t.Helper()
		select {
		case id := <-started:
			return id
		case <-time.After(2 * time.Second):
			t.Fatal("no reader took a queued page")
		}
		return -1
	}
	for w := range 2 {
		// Hold every reader in the current bank and queue the next one.
		p.control[10] = uint32(24 - 8*w)
		copy(p.control[2:10], p.preview[8*w:8*w+8])
		word := q4GroupWord(0, w, 8)
		ack := make(chan error, 1)
		go func() { ack <- publishQ4(p, word, word) }()
		if w == 0 {
			var seen uint32
			for range 8 {
				seen |= 1 << next()
			}
			if seen != 255 {
				t.Fatalf("first eight readers took experts %#x", seen)
			}
		}
		// One free reader must pick up the next bank, even as the
		// other seven still block completion of the current window.
		release[w*8] <- struct{}{}
		if id := next(); id != 8*(w+1) {
			t.Fatalf("next expert %d after window %d", id, w)
		}
		for i := 1; i < 8; i++ {
			release[w*8+i] <- struct{}{}
		}
		if err := <-ack; err != nil {
			t.Fatal(err)
		}
		for range 7 {
			next()
		}
	}
	for i := range 8 {
		release[16+i] <- struct{}{}
	}
	stagedPublish(t, p, 2, 8, false)
}

func TestKudaQ4GroupPagerStagePrediction(t *testing.T) {
	m, p := stagedTestPager(t)
	p.stage = make([]byte, 32*48)
	q := &q4Predictor{}
	p.predictor = q
	q.history[0] = q4Block{tokens: 8, layers: make([][]uint8, len(m.banks))}
	q.history[0].layers[0] = []uint8{0, 1}
	q.history[0].layers[1] = []uint8{10, 11, 12, 13}
	q.next = 1
	free := make(chan struct{})
	var reads [256]atomic.Int32
	p.read = func(layer, id int, gate, down []byte) error {
		first := reads[id].Add(1) == 1
		if id == 10 {
			// This predicted page cannot complete until demand for a
			// disjoint page in the same bank has started.
			select {
			case <-free:
			case <-time.After(2 * time.Second):
				return errors.New("demand waited for predictions")
			}
		}
		if id == 14 {
			close(free)
		}
		if id == 12 && first {
			return errors.New("failed prediction")
		}
		gate[0], down[0] = byte(layer), byte(id)
		return nil
	}
	p.startWorker(m, 8, true)
	stagedPublish(t, p, 0, 2, false)
	ids := []int{10, 42, 12, 13, 14, 15, 16, 17}
	p.control[10] = 8
	for i, id := range ids {
		p.control[2+i] = uint32(i<<16 | id)
	}
	word := q4GroupWord(1, 0, 8)
	if err := publishQ4(p, word, word); err != nil {
		t.Fatal(err)
	}
	if err := finishQ4Pager(t, p, m, nil); err != nil {
		t.Fatal(err)
	}
	if q.reads != 4 || q.used != 2 || q.hasInflight() || reads[10].Load() != 1 || reads[12].Load() != 2 || reads[42].Load() != 1 {
		t.Fatalf("guesses %d used %d inflight %v, reads %d/%d/%d", q.reads, q.used, q.hasInflight(), reads[10].Load(), reads[12].Load(), reads[42].Load())
	}
	for i, id := range ids {
		off := (3*8 + i) * 48
		if p.stage[off] != 1 || p.stage[off+32] != byte(id) {
			t.Fatalf("stale prediction in position %d", i)
		}
	}
}

func TestKudaQ4GroupPagerStageUnusedPrediction(t *testing.T) {
	m, p := stagedTestPager(t)
	p.stage = make([]byte, 32*48)
	q := &q4Predictor{}
	p.predictor = q
	q.history[0] = q4Block{tokens: 8, layers: make([][]uint8, len(m.banks))}
	q.history[0].layers[0] = []uint8{0, 1}
	q.history[0].layers[1] = []uint8{2}
	started, release, done := make(chan struct{}), make(chan struct{}), make(chan struct{})
	p.read = func(layer, id int, _, _ []byte) error {
		if layer == 1 {
			close(started)
			<-release
			close(done)
		}
		return nil
	}
	p.startWorker(m, 8, true)
	stagedPublish(t, p, 0, 2, false)
	// The rest of the group hits on device, so no more demand arrives.
	select {
	case <-started:
	case <-time.After(2 * time.Second):
		close(release)
		t.Fatal("prediction did not start")
	}
	p.stop.Store(true)
	close(release)
	if err := finishQ4Pager(t, p, m, nil); err != nil {
		t.Fatal(err)
	}
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("prediction did not complete after release")
	}
	q.drainCompleted()
	if q.hasInflight() || q.used != 0 || q.reads != 1 || m.r.stats.CacheMisses != 2 {
		t.Fatalf("prediction reads=%d used=%d inflight=%v misses=%d", q.reads, q.used, q.hasInflight(), m.r.stats.CacheMisses)
	}
}

func TestKudaQ4GroupPagerStageOverlap(t *testing.T) {
	m, p := stagedTestPager(t)
	var reads atomic.Int32
	early := make(chan struct{})
	p.read = func(layer, id int, gate, down []byte) error {
		reads.Add(1)
		if id == 8 {
			close(early)
		}
		if id == 0 {
			select {
			case <-early:
			case <-time.After(time.Second):
				return errors.New("next window did not start during current read")
			}
		}
		gate[0] = byte(id + 1)
		return nil
	}
	p.startWorker(m, 8, true)
	for w := 0; w < 6; w++ {
		left := 43 - 8*w
		stagedPublish(t, p, w, left, false)
		// The current bank and its predecessor must still be intact.
		// An in-flight read owns only the third bank.
		for j := max(0, w-1); j <= w; j++ {
			for i := range min(8, 43-8*j) {
				if got := p.stage[((j%3)*8+i)*48]; got != byte(j*8+i+1) {
					t.Fatalf("window %d page %d got %d", j, i, got)
				}
			}
		}
	}
	if err := finishQ4Pager(t, p, m, nil); err != nil {
		t.Fatal(err)
	}
	s := m.r.stats
	if reads.Load() != 43 || s.CacheMisses != 43 || s.KudaQ4EarlyReads != 35 || s.KudaQ4StagePlans != 8 || p.pending != nil {
		t.Fatalf("reads=%d demand=%d early=%d plans=%d", reads.Load(), s.CacheMisses, s.KudaQ4EarlyReads, s.KudaQ4StagePlans)
	}
}

func TestKudaQ4GroupPagerStageInvalidSlot(t *testing.T) {
	m, p := stagedTestPager(t)
	// The preview and demand agree. Only the slot bounds check can
	// prevent the reader from starting on this otherwise valid ID.
	p.preview[8] = uint32(m.paged.device.capacity)<<16 | 8
	var invalidRead atomic.Bool
	p.read = func(_, id int, _, _ []byte) error {
		if id == 8 {
			invalidRead.Store(true)
		}
		return nil
	}
	p.startWorker(m, 8, true)
	stagedPublish(t, p, 0, 9, false)
	p.control[10], p.control[2] = 1, p.preview[8]
	if err := publishQ4(p, q4GroupWord(0, 1, 1), ^uint32(0)); err != nil {
		t.Error(err)
	}
	if err := finishQ4Pager(t, p, m, nil); err == nil || invalidRead.Load() || p.pending != nil ||
		m.paged.device.populated != 0 || m.r.stats.CacheMisses != 0 {
		t.Fatalf("invalid slot cleanup: err=%v read=%v", err, invalidRead.Load())
	}
}

func TestKudaQ4GroupPagerStageRejects(t *testing.T) {
	for _, kind := range []string{"mismatch", "read-error", "bad-length"} {
		t.Run(kind, func(t *testing.T) {
			m, p := stagedTestPager(t)
			fail := errors.New("read ahead failed")
			var invalid atomic.Bool
			p.read = func(_, id int, a, b []byte) error {
				if id >= m.numExperts {
					invalid.Store(true)
				}
				if kind == "read-error" && id == 9 {
					return fail
				}
				return nil
			}
			if kind == "mismatch" {
				p.preview[8]++
			}
			p.startWorker(m, 8, true)
			if kind == "bad-length" {
				stagedPublish(t, p, 0, 65, true)
			} else {
				stagedPublish(t, p, 0, 10, false)
				stagedPublish(t, p, 1, 2, true)
			}
			err := finishQ4Pager(t, p, m, nil)
			if err == nil || (kind == "read-error" && !errors.Is(err, fail)) || p.pending != nil || invalid.Load() || m.paged.device.populated != 0 || m.r.stats.CacheMisses != 0 {
				t.Fatalf("bad failure cleanup %v", err)
			}
		})
	}
}

func TestKudaQ4GroupPagerStageDrain(t *testing.T) {
	m, p := stagedTestPager(t)
	started, release, done := make(chan struct{}), make(chan struct{}), make(chan struct{})
	p.read = func(_, id int, a, b []byte) error {
		if id == 8 {
			close(started)
			<-release
			close(done)
		}
		if id == 0 {
			return errors.New("first read failed")
		}
		return nil
	}
	p.startWorker(m, 8, true)
	stagedPublish(t, p, 0, 16, true)
	select {
	case <-started:
	case <-time.After(time.Second):
		t.Fatal("no pending read")
	}
	select {
	case <-p.done:
		t.Fatal("worker returned before outstanding reader")
	default:
	}
	close(release)
	if err := finishQ4Pager(t, p, m, nil); err == nil {
		t.Fatal("failure lost")
	}
	select {
	case <-done:
	default:
		t.Fatal("reader outlived worker")
	}
}

func TestKudaQ4GroupPagerStageCUDA(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("requires CUDA")
	}
	const hidden, width, tokens, top = 256, 128, 16, 8
	t.Setenv("EOS_KUDA", "all")
	t.Setenv("EOS_KUDA_Q4_PIPELINE", "1")
	t.Setenv("EOS_KUDA_Q4_STAGE", "1")
	t.Setenv("EOS_KUDA_Q4_PREDICT", "1")
	t.Setenv("EOS_RECURRENT_MOE_GRAPH_FORK", "1")
	control := newPagedBatchTestExperts(t, hidden, width, top, 1, 128, tokens)
	m := newPagedBatchTestExperts(t, hidden, width, top, 1, 128, tokens)
	if err := m.EnableRoutedDecodeGraph(); err != nil {
		t.Fatal(err)
	}
	p := m.paged.device.decode
	in := kudaValues(tokens*hidden, 131)
	want, got := make([]float32, len(in)), make([]float32, len(in))
	routes := make([]backend.ExpertRoute, tokens*top)
	// Warm 64 slots, then request 64 new ones. The second half mixes
	// resident routes with duplicates from both sides of the cutoff.
	for pass := range 3 {
		for i := range routes {
			id := i % 64
			if pass != 0 {
				if i < 64 {
					id = i + 64
				} else if i%8 >= 4 {
					id += 64
				}
			}
			routes[i] = backend.ExpertRoute{Expert: id, Weight: float32(i%8+1) / 36}
		}
		if err := control.ForwardResidentBlock(0, want, in, routes); err != nil {
			t.Fatal(err)
		}
		p.startWorker(m, tokens, true)
		if err := p.finish(m, m.ForwardResidentBlock(0, got, in, routes)); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, want) {
			t.Fatalf("route split changed pass %d", pass)
		}
	}
	s := m.Stats()
	if s.KudaQ4PrefixForks != 3 || s.KudaQ4StagePlans != 3 || s.KudaQ4EarlyReads != 112 || s.KudaQ4BatchTokens != 48 || s.CacheMisses != 128 {
		t.Fatalf("forks=%d plans=%d early=%d tokens=%d demand=%d", s.KudaQ4PrefixForks, s.KudaQ4StagePlans, s.KudaQ4EarlyReads, s.KudaQ4BatchTokens, s.CacheMisses)
	}
}
