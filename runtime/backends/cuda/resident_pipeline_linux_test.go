//go:build linux && (amd64 || arm64)

package cuda

import (
	"errors"
	"os"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

func TestKudaQ4GroupPagerPrediction(t *testing.T) {
	m, p := testQ4GroupPager(t, 3)
	p.pipeline = 7
	p.stage = make([]byte, 24*48)
	q := &q4Predictor{}
	p.predictor = q
	prev := q4Block{tokens: 3, layers: make([][]uint8, len(m.banks))}
	prev.layers[0] = []uint8{7, 8, 9}
	prev.layers[1] = []uint8{10, 11, 12, 13, 14, 15}
	q.history[0] = prev
	q.next = 1
	var reads [256]atomic.Int32
	p.read = func(layer, id int, gate, down []byte) error {
		gate[0], down[0] = byte(layer), byte(id)
		if reads[id].Add(1) == 1 && id == 12 {
			down[0] = 255
			return errors.New("failed prediction")
		}
		return nil
	}
	p.startWorker(m, 3, true)
	defer func() {
		if p.active {
			_ = finishQ4Pager(t, p, m, nil)
		}
	}()
	publish := func(layer, window, left int, ids ...int) {
		t.Helper()
		p.control[10] = uint32(left)
		for i, id := range ids {
			p.control[2+i] = uint32((window*8+i)<<16 | id)
		}
		word := q4GroupWord(layer, window, len(ids))
		if err := publishQ4(p, word, word); err != nil {
			t.Fatal(err)
		}
	}
	publish(0, 0, 3, 7, 8, 9)
	// Only 10 and 13 are usable. The second ID changed, and a failed
	// guess for 12 must be fetched again even though the ID matched.
	publish(1, 0, 9, 10, 42, 12, 13, 14, 15, 16, 17)
	publish(1, 1, 1, 18)
	if err := finishQ4Pager(t, p, m, nil); err != nil {
		t.Fatal(err)
	}
	for bank, ids := range [][]int{{7, 8, 9}, {18}, {10, 42, 12, 13, 14, 15, 16, 17}} {
		for i, id := range ids {
			if got := p.stage[(bank*8+i)*48+32]; got != byte(id) {
				t.Fatalf("bank %d page %d holds %d, want %d", bank, i, got, id)
			}
		}
	}
	s := m.r.stats
	if s.KudaQ4PrefetchReads != 4 || s.KudaQ4PrefetchUsed != 2 || s.CacheMisses != 12 || s.ExpertBytesUploaded != 12*48 || reads[12].Load() != 2 || reads[10].Load() != 1 || reads[14].Load() != 1 {
		t.Fatalf("predictions=%d used=%d misses=%d bytes=%d", s.KudaQ4PrefetchReads, s.KudaQ4PrefetchUsed, s.CacheMisses, s.ExpertBytesUploaded)
	}
	// Batch decode must neither learn a prefill pattern nor reuse its pages.
	p.startGroup(m, 3)
	publish(0, 0, 3, 7, 8, 9)
	if err := finishQ4Pager(t, p, m, nil); err != nil {
		t.Fatal(err)
	}
	if q.next != 2 || q.reads != 0 || q.used != 0 {
		t.Fatal("batch polluted prediction history")
	}
}

func TestKudaQ4GroupPagerBlockedPrediction(t *testing.T) {
	m, p := testQ4GroupPager(t, 3)
	p.pipeline = 7
	p.stage = make([]byte, 24*48)
	q := &q4Predictor{}
	p.predictor = q
	prev := q4Block{tokens: 3, layers: make([][]uint8, len(m.banks))}
	prev.layers[0] = []uint8{7, 8, 9}
	prev.layers[1] = []uint8{10, 11}
	q.history[0] = prev
	q.next = 1
	release := make(chan struct{})
	defer close(release)
	var blocked atomic.Int32
	p.read = func(layer, id int, gate, down []byte) error {
		if layer == 1 && id == 11 && blocked.Add(1) == 1 {
			<-release
		}
		gate[0], down[0] = byte(layer), byte(id)
		return nil
	}
	p.startWorker(m, 3, true)
	defer func() {
		if p.active {
			_ = finishQ4Pager(t, p, m, nil)
		}
	}()
	publish := func(layer, window, left int, ids ...int) {
		t.Helper()
		p.control[10] = uint32(left)
		for i, id := range ids {
			p.control[2+i] = uint32((window*8+i)<<16 | id)
		}
		word := q4GroupWord(layer, window, len(ids))
		if err := publishQ4(p, word, word); err != nil {
			t.Fatal(err)
		}
	}
	// Triggers async prefetch for layer 1 experts 10 and 11 (11 blocks).
	publish(0, 0, 3, 7, 8, 9)
	start := time.Now()
	// Demand layer 1 expert 42 (misprediction) and 11 (matching blocked read).
	// Neither should hang past the fallback budget, and finish must return
	// immediately while the stalled speculative goroutine is still blocked.
	publish(1, 0, 2, 42, 11)
	if elapsed := time.Since(start); elapsed > 400*time.Millisecond {
		t.Fatalf("blocked prediction stalled demand for %v", elapsed)
	}
	if err := finishQ4Pager(t, p, m, nil); err != nil {
		t.Fatal(err)
	}
	if got := p.stage[2*8*48+32]; got != 42 {
		t.Fatalf("mispredicted slot 0 holds %d, want 42", got)
	}
	if got := p.stage[(2*8+1)*48+32]; got != 11 {
		t.Fatalf("fallback slot 1 holds %d, want 11", got)
	}
	if !q.inflight[1] {
		t.Fatal("stalled speculative buffer slot was prematurely marked idle")
	}
}

func TestKudaQ4GroupPagerPredictorFilters(t *testing.T) {
	m, _ := testQ4GroupPager(t, 4)
	q := new(q4Predictor)
	q.begin(m, 3)
	q.observe(0, 0, []uint32{1, 2 | 1<<16, 3 | 2<<16})
	q.observe(1, 0, []uint32{4 | 3<<16, 5 | 4<<16})
	q.commit()
	q.begin(m, 4)
	q.observe(0, 0, []uint32{1, 2 | 1<<16})
	if len(q.predict(1)) != 0 {
		t.Fatal("matched a different block width")
	}
	q.begin(m, 3)
	q.observe(0, 0, []uint32{1, 6 | 1<<16})
	if len(q.predict(1)) != 0 {
		t.Fatal("predicted on a single match")
	}
	q.begin(m, 3)
	q.observe(0, 0, []uint32{1, 2 | 1<<16, 8 | 2<<16, 9 | 3<<16, 10 | 4<<16})
	if len(q.predict(1)) != 0 {
		t.Fatal("predicted below 50 percent confidence")
	}
	if q.resident[q4Key(1, 4)] || q.resident[q4Key(1, 5)] {
		t.Fatal("evicted pages still filter predictions")
	}
}

func TestKudaQ4GroupPagerPipelineCUDA(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("requires CUDA")
	}
	const hidden, width, tokens, top = 256, 128, 8, 8
	t.Setenv("EOS_KUDA", "all")
	t.Setenv("EOS_KUDA_Q4_PIPELINE", "0")
	control := newPagedBatchTestExperts(t, hidden, width, top, 2, 128, tokens)
	t.Setenv("EOS_KUDA_Q4_PIPELINE", "1")
	t.Setenv("EOS_KUDA_Q4_PREDICT", "1")
	t.Setenv("EOS_RECURRENT_MOE_GRAPH_FORK", "1")
	m := newPagedBatchTestExperts(t, hidden, width, top, 2, 128, tokens)
	if err := m.EnableRoutedDecodeGraph(); err != nil {
		t.Fatal(err)
	}
	p := m.paged.device.decode
	routes := make([]backend.ExpertRoute, tokens*top)
	for i := range routes {
		routes[i] = backend.ExpertRoute{Expert: i, Weight: .125}
	}
	input := kudaValues(tokens*hidden, 33)
	got, want := make([]float32, len(input)), make([]float32, len(input))
	read := p.read
	failed := errors.New("failed after prefix fork")
	for pass := range 4 {
		p.read = read
		if pass == 2 {
			p.read = func(layer, id int, gate, down []byte) error {
				if layer == 0 && id == 44 {
					return failed
				}
				return read(layer, id, gate, down)
			}
		}
		p.startWorker(m, tokens, true)
		var submitErr error
		failedLayer := false
		for layer := range 2 {
			if err := m.ForwardResidentBlock(layer, got, input, routes); err != nil {
				submitErr = err
				failedLayer = true
				break
			}
			if pass == 2 {
				break
			}
			if err := control.ForwardResidentBlock(layer, want, input, routes); err != nil {
				submitErr = p.finish(m, err)
				t.Fatalf("control layer %d: %v", layer, submitErr)
			}
			if !slices.Equal(got, want) {
				_ = p.finish(m, nil)
				t.Fatalf("pass %d layer %d differs from synchronous Q4", pass, layer)
			}
		}
		err := p.finish(m, submitErr)
		if failedLayer {
			t.Fatal(err)
		}
		if pass == 2 {
			if !errors.Is(err, failed) || m.paged.device.populated != 0 {
				t.Fatalf("failure did not reset directory: %v", err)
			}
		} else if err != nil {
			t.Fatal(err)
		}
	}
	s := m.Stats()
	if s.KudaQ4PrefixForks != 6 || s.KudaQ4PipelinePlans != 6 || s.KudaQ4PrefetchUsed < 4 || s.CacheMisses != 6*64 {
		t.Fatalf("forks=%d plans=%d reused=%d misses=%d", s.KudaQ4PrefixForks, s.KudaQ4PipelinePlans, s.KudaQ4PrefetchUsed, s.CacheMisses)
	}
}

// Covers mixed cache hits, partial final windows, hit-only layers, and
// nonuniform route weights on the pipelined group pager.
func TestKudaQ4GroupPagerPipelineBoundariesCUDA(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("requires CUDA")
	}
	const hidden, width, tokens, top = 256, 128, 8, 8
	t.Setenv("EOS_KUDA", "all")
	t.Setenv("EOS_KUDA_Q4_PIPELINE", "0")
	control := newPagedBatchTestExperts(t, hidden, width, top, 3, 128, tokens)
	t.Setenv("EOS_KUDA_Q4_PIPELINE", "1")
	t.Setenv("EOS_KUDA_Q4_PREDICT", "1")
	t.Setenv("EOS_RECURRENT_MOE_GRAPH_FORK", "1")
	m := newPagedBatchTestExperts(t, hidden, width, top, 3, 128, tokens)
	if err := m.EnableRoutedDecodeGraph(); err != nil {
		t.Fatal(err)
	}
	p := m.paged.device.decode
	input := kudaValues(tokens*hidden, 41)
	got, want := make([]float32, len(input)), make([]float32, len(input))
	makeRoutes := func(experts []int) []backend.ExpertRoute {
		routes := make([]backend.ExpertRoute, tokens*top)
		for i := range routes {
			routes[i] = backend.ExpertRoute{
				Expert: experts[i%len(experts)],
				Weight: 0.05 + 0.01*float32((i%7)+1),
			}
		}
		return routes
	}
	// Warm layer 1 completely so pass 1 hits a hit-only layer.
	warm := make([]int, 8)
	for i := range warm {
		warm[i] = i
	}
	// Mix cached experts (0..7) with 11 new experts for a partial final window.
	mixed := make([]int, 19)
	for i := range mixed {
		mixed[i] = i
	}
	allLayers := [][]backend.ExpertRoute{
		makeRoutes(mixed),
		makeRoutes(warm),
		makeRoutes(mixed[:13]),
	}
	// Warm layer 1 after starting at layer 0 so the cold directory reset runs.
	for pass := range 2 {
		p.startWorker(m, tokens, true)
		for layer, routes := range allLayers {
			if err := m.ForwardResidentBlock(layer, got, input, routes); err != nil {
				t.Fatal(p.finish(m, err))
			}
			if err := control.ForwardResidentBlock(layer, want, input, routes); err != nil {
				_ = p.finish(m, err)
				t.Fatalf("control pass %d layer %d: %v", pass, layer, err)
			}
			if !slices.Equal(got, want) {
				_ = p.finish(m, nil)
				t.Fatalf("pass %d layer %d boundary output mismatch (got[0]=%v want[0]=%v)", pass, layer, got[0], want[0])
			}
		}
		if err := p.finish(m, nil); err != nil {
			t.Fatal(err)
		}
	}
}

func TestKudaQ4GroupPagerFillWindowBound(t *testing.T) {
	for _, tc := range []struct{ tokens, experts, want int }{
		{64, 256, 32}, {64, 129, 17}, {64, 8, 1}, {17, 256, 17},
	} {
		for _, pipeline := range []bool{false, true} {
			m, p := testQ4GroupPager(t, tc.tokens)
			m.numExperts = tc.experts
			steps, copies := 0, 0
			wantSteps := tc.want
			if pipeline {
				p.pipeline = 7
				wantSteps++ // Step zero publishes without copying.
			}
			d := m.paged.device
			m.r.d.launch = func(fn uintptr, _, _, _, _, _, _, _ uint32, _ uintptr, args, _ unsafe.Pointer) int32 {
				switch fn {
				case d.plan:
					ptrs := unsafe.Slice((*unsafe.Pointer)(args), 10)
					if *(*uint32)(ptrs[7]) != uint32(tc.tokens*8) {
						t.Fatal("truncated routes")
					}
				case p.pipeline, p.request:
					ptrs := unsafe.Slice((*unsafe.Pointer)(args), 6)
					if *(*uint32)(ptrs[4]) != uint32(tc.tokens*8) || *(*uint32)(ptrs[5]) != uint32(steps) {
						t.Fatal("wrong route count or step")
					}
					steps++
				case p.scatter:
					copies++
				}
				return 0
			}
			p.startGroup(m, tc.tokens)
			err := m.enqueueDeviceQ4Block(0, tc.tokens, 16, 32, false)
			if err = finishQ4Pager(t, p, m, err); err != nil {
				t.Fatal(err)
			}
			if steps != wantSteps || copies != tc.want {
				t.Fatalf("tokens=%d experts=%d pipeline=%v got %d steps, %d copies", tc.tokens, tc.experts, pipeline, steps, copies)
			}
		}
	}
}

func TestKudaQ4GroupPagerFillWindowCUDA(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("requires CUDA")
	}
	const hidden, width, top, tokens, layers = 256, 128, 8, 16, 4
	t.Setenv("EOS_KUDA", "all")
	t.Setenv("EOS_KUDA_Q4_PIPELINE", "1")
	t.Setenv("EOS_KUDA_Q4_STAGE", "1")
	t.Setenv("EOS_RECURRENT_MOE_GRAPH_FORK", "1")
	for _, experts := range []int{32, 33} {
		// Reach the maximum distinct count, including a one-page tail
		// just beyond the prefix, then reuse those slots across tokens.
		m := newPagedBatchTestExperts(t, hidden, width, top, layers, experts, tokens)
		control := newPagedBatchTestExperts(t, hidden, width, top, layers, experts, tokens)
		if err := m.EnableRoutedDecodeGraph(); err != nil {
			t.Fatal(err)
		}
		p := m.paged.device.decode
		in := kudaValues(tokens*hidden, 33)
		got, want := make([]float32, len(in)), make([]float32, len(in))
		routes := make([]backend.ExpertRoute, top*tokens)
		for i := range routes {
			routes[i] = backend.ExpertRoute{Expert: i % experts, Weight: .125}
		}
		if err := control.ForwardResidentBlock(0, want, in, routes); err != nil {
			t.Fatal(err)
		}
		p.startWorker(m, tokens, true)
		if err := p.finish(m, m.ForwardResidentBlock(0, got, in, routes)); err != nil {
			t.Fatal(err)
		}
		stats := m.Stats()
		if !slices.Equal(got, want) || stats.CacheMisses != uint64(experts) || stats.KudaQ4GroupFills != uint64((experts+7)/8) || stats.KudaQ4PrefixForks != uint64(experts-32) {
			t.Fatalf("experts=%d misses=%d fills=%d forks=%d", experts, stats.CacheMisses, stats.KudaQ4GroupFills, stats.KudaQ4PrefixForks)
		}
	}
}

func TestKudaQ4GroupPagerPipelineSubmissionError(t *testing.T) {
	m, p := testQ4GroupPager(t, 8)
	r, d := m.r, m.paged.device
	p.pipeline = 7
	g := &routedDecodeGraphs{
		stream: 1, auxStream: 2, pagedAux: true,
		recordEvent: func(uintptr, uintptr) int32 { return 0 },
		waitEvent:   func(uintptr, uintptr, uint32) int32 { return 0 },
	}
	r.decodeGraphs = g
	if g.canForkPrefill(r) {
		t.Fatal("paged stream available to shared expert")
	}
	var copies, steps, projections int
	r.d.launch = func(fn uintptr, _, _, _, _, _, _, _ uint32, stream uintptr, args, _ unsafe.Pointer) int32 {
		switch fn {
		case p.pipeline:
			steps++
		case p.scatter:
			if steps != copies+2 {
				t.Fatal("copy did not follow retirement")
			}
			ptrs := unsafe.Slice((*unsafe.Pointer)(args), 7)
			if got := *(*uint64)(ptrs[1]); got != p.addr+128+uint64((copies&1)*8*48) {
				t.Fatalf("wrong staging address %d", got)
			}
			copies++
		case d.project:
			if stream != g.auxStream || copies != 4 {
				t.Fatalf("prefix stream=%d after %d copies", stream, copies)
			}
			projections++
			if projections == 2 {
				return 1
			}
		}
		return 0
	}
	var drained []uintptr
	r.d.streamSync = func(stream uintptr) int32 { drained = append(drained, stream); return 0 }
	p.startWorker(m, 8, true)
	err := m.enqueueDeviceQ4Block(0, 8, 16, 32, false)
	if err = finishQ4Pager(t, p, m, err); err == nil || r.launchStream != 0 || d.populated != 0 || !slices.Equal(drained, []uintptr{0, g.auxStream}) {
		t.Fatalf("err=%v stream=%d populated=%d drained=%v", err, r.launchStream, d.populated, drained)
	}
}

func TestKudaQ4GroupPagerPipelineSetupRollback(t *testing.T) {
	m, p := testQ4GroupPager(t, 8)
	p.pipeline = 7
	t.Setenv("EOS_RECURRENT_MOE_GRAPH_FORK", "1")
	var next uintptr
	var closed []uintptr
	g := &routedDecodeGraphs{
		createStream: func(handle *uintptr, flags uint32) int32 {
			next++
			*handle = next
			return 0
		},
		createEvent: func(handle *uintptr, flags uint32) int32 {
			next++
			if next == 4 {
				return 2
			}
			*handle = next
			return 0
		},
		destroyEvent: func(handle uintptr) int32 {
			closed = append(closed, handle)
			return 3
		},
		destroyStream: func(handle uintptr) int32 {
			closed = append(closed, handle)
			return 0
		},
	}
	err := g.open(m)
	if err == nil || !strings.Contains(err.Error(), "create routed decode join event") || !strings.Contains(err.Error(), "destroy routed decode fork event") || !slices.Equal(closed, []uintptr{3, 2, 1}) {
		t.Fatalf("partial setup error=%v closed=%v", err, closed)
	}
}

func TestKudaQ4GroupPagerPipelineColdBatch(t *testing.T) {
	m, p := testQ4GroupPager(t, 8)
	p.pipeline = 7
	r, d := m.r, m.paged.device
	d.populated = 0
	r.decodeGraphs = &routedDecodeGraphs{pagedAux: true, stream: 1, auxStream: 2,
		recordEvent: func(uintptr, uintptr) int32 { t.Fatal("cold decode used the prefill stream"); return 1 },
	}
	var projects int
	r.d.launch = func(fn uintptr, _, _, _, _, _, _, _ uint32, stream uintptr, _, _ unsafe.Pointer) int32 {
		if stream != 0 {
			t.Fatal("cold batch changed streams")
		}
		if fn == d.project {
			projects++
		}
		return 0
	}
	p.startGroup(m, 8)
	err := m.enqueueDeviceQ4Block(0, 8, 16, 32, false)
	if err = finishQ4Pager(t, p, m, err); err != nil || projects != 2 || r.stats.KudaQ4PrefixForks != 0 {
		t.Fatalf("err=%v projections=%d forks=%d", err, projects, r.stats.KudaQ4PrefixForks)
	}
}
