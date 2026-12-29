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
