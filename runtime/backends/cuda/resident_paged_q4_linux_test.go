//go:build linux && (amd64 || arm64)

package cuda

import (
	"container/list"
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
	"sync/atomic"
	"testing"
	"time"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

func TestKudaQ4PagedBackwardGuard(t *testing.T) {
	for _, m := range []*ResidentExperts{nil, {}, {r: &RoutedQ4{}, paged: &pagedQ4{}}} {
		if err := m.BackwardResident(0, nil, nil, nil, nil, nil); err == nil {
			t.Fatal("accepted backward on an uninitialized or paged executor")
		}
	}
}

func TestKudaQ4PagedMissAndRetry(t *testing.T) {
	cache := &routedQ4Cache{entries: make(map[expertKey]*list.Element), free: []int32{1, 0}, ids: 24}
	r := &RoutedQ4{cache: cache, gateBytes: 2, downBytes: 1, gateUp: 8, down: 16}
	var slots []int32
	failUpload := false
	r.d.upload = func(dst uint64, src unsafe.Pointer, n uintptr) int32 {
		if dst == cache.ids {
			slots = slices.Clone(unsafe.Slice((*int32)(src), n/4))
		}
		if failUpload && dst >= r.down && dst < cache.ids {
			return 1
		}
		return 0
	}
	var reads []expertKey
	failure := errors.New("unavailable")
	read := func(l, e int) (backend.Q4ExpertPage, error) {
		reads = append(reads, expertKey{l, e})
		switch e {
		case 2:
			return backend.Q4ExpertPage{}, failure
		case 3:
			return backend.Q4ExpertPage{GateUp: []byte{1}}, nil
		}
		return backend.Q4ExpertPage{GateUp: []byte{1, 2}, Down: []byte{3}}, nil
	}
	page := func(l, e int) backend.Q4ExpertPage { return backend.Q4ExpertPage{Layer: l, Expert: e} }
	prepare := func(a, b backend.Q4ExpertPage, x, y int32) {
		t.Helper()
		if err := r.preparePages([]backend.Q4ExpertPage{a, b}, read); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(slots, []int32{x, y}) {
			t.Fatalf("slots %v, want [%d %d]", slots, x, y)
		}
	}
	a, b, c := page(0, 0), page(0, 1), page(1, 0)
	prepare(a, a, 0, 0)
	prepare(a, b, 0, 1)
	// A is least recent. Protect its slot before loading C.
	prepare(c, a, 1, 0)
	if !slices.Equal(reads, []expertKey{{0, 0}, {0, 1}, {1, 0}}) || r.stats.CacheHits != 3 || r.stats.CacheEvictions != 1 {
		t.Fatalf("unexpected cache state: reads %v hits %d evictions %d", reads, r.stats.CacheHits, r.stats.CacheEvictions)
	}
	if err := r.preparePages([]backend.Q4ExpertPage{page(0, 2)}, read); !errors.Is(err, failure) {
		t.Fatalf("read error: %v", err)
	}
	if err := r.preparePages([]backend.Q4ExpertPage{page(0, 3)}, read); err == nil {
		t.Fatal("accepted a truncated page")
	}
	prepare(a, c, 0, 1)
	if len(reads) != 5 {
		t.Fatal("a failed read evicted a valid page")
	}
	failUpload = true
	if err := r.preparePages([]backend.Q4ExpertPage{b}, read); err == nil {
		t.Fatal("lost upload error")
	}
	failUpload = false
	prepare(b, c, 0, 1)
	if len(reads) != 7 {
		t.Fatal("a partial upload remained visible")
	}
}

func TestKudaQ4PagedCUDA(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("requires CUDA")
	}
	const hidden, width, top, layers, experts = 320, 192, 2, 2, 4
	packing := backend.ExpertQ4
	gate, down := packing.MatrixBytes(width*2, hidden), packing.MatrixBytes(hidden, width)
	banks := hotTestReader(packing, hidden, width, experts)
	read := func(layer, id int) (backend.Q4ExpertPage, error) {
		g, _ := banks(layer, false)
		d, _ := banks(layer, true)
		return backend.Q4ExpertPage{GateUp: g[id*gate : (id+1)*gate], Down: d[id*down : (id+1)*down]}, nil
	}
	t.Setenv("EOS_KUDA", "0")
	control, err := NewResidentExperts(context.Background(), 0, hidden, width, top, layers, experts, packing, turboquant.QuantizerSpec{}, banks, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer control.Close()
	if control.r.smMajor*10+control.r.smMinor < 75 {
		t.Skip("requires SM75")
	}
	for _, mode := range []string{"0", "all"} {
		for _, slots := range []int{top, experts + 1} {
			t.Run(fmt.Sprintf("mode=%s/slots=%d", mode, slots), func(t *testing.T) {
				t.Setenv("EOS_KUDA", mode)
				m, err := NewPagedQ4Experts(context.Background(), 0, hidden, width, top, layers, experts, read, int64(slots*(gate+down)+1), 3)
				if err != nil {
					t.Fatal(err)
				}
				defer m.Close()
				m.EnablePagedQ4ReadAhead()
				if err := m.EnableRoutedDecodeGraph(); err == nil {
					t.Fatal("paged route capture succeeded")
				}
				for i, layer := range []int{0, 1, 0, 1} {
					n := 3
					if i%2 != 0 {
						n = 1
					}
					in := kudaValues(n*hidden, 99+i)
					want, got := make([]float32, len(in)), make([]float32, len(in))
					var routes []backend.ExpertRoute
					for j := range n {
						a := (i + j) % experts
						pair := []backend.ExpertRoute{{Expert: a, Weight: .7}, {Expert: (a + 1) % experts, Weight: .3}}
						routes = append(routes, pair...)
						if err := control.ForwardResident(layer, want[j*hidden:(j+1)*hidden], in[j*hidden:(j+1)*hidden], pair); err != nil {
							t.Fatal(err)
						}
					}
					if n == 1 {
						err = m.ForwardResident(layer, got, in, routes)
					} else {
						err = m.ForwardResidentBlock(layer, got, in, routes)
					}
					if err != nil {
						t.Fatal(err)
					}
					for j, v := range got {
						if !isFiniteKudaExpert(v) || math.Float32bits(v) != math.Float32bits(want[j]) {
							t.Fatalf("step %d output %d: got %g want %g", i, j, v, want[j])
						}
					}
				}
				s := m.Stats()
				if s.CacheSlots != slots || s.CacheHits == 0 || s.CacheEvictions == 0 || s.CacheMisses*uint64(gate+down) != s.ExpertBytesUploaded || s.KudaQ4Paged != (mode == "all") {
					t.Fatalf("paged=%v slots=%d hits=%d misses=%d evictions=%d bytes=%d", s.KudaQ4Paged, s.CacheSlots, s.CacheHits, s.CacheMisses, s.CacheEvictions, s.ExpertBytesUploaded)
				}
			})
		}
	}
}

func TestKudaQ4PagedReadWindow(t *testing.T) {
	cache := &routedQ4Cache{entries: make(map[expertKey]*list.Element), free: []int32{5, 4, 3, 2, 1, 0}, ids: 100}
	r := &RoutedQ4{cache: cache, gateBytes: 2, downBytes: 1, gateUp: 8, down: 28}
	m := &ResidentExperts{r: r, paged: &pagedQ4{}}
	m.EnablePagedQ4ReadAhead()
	defer func() {
		r.cache = nil
		m.EnablePagedQ4ReadAhead() // already closed
	}()
	var uploads []byte
	var slots []int32
	r.d.upload = func(dst uint64, src unsafe.Pointer, n uintptr) int32 {
		if dst == cache.ids {
			slots = slices.Clone(unsafe.Slice((*int32)(src), n/4))
		} else if dst < r.down {
			uploads = append(uploads, *(*byte)(src))
		}
		return 0
	}
	var reads [6]atomic.Int32
	first := errors.New("first reader failed")
	fail := true
	secondDone := make(chan struct{})
	read := func(layer, id int) (backend.Q4ExpertPage, error) {
		reads[id].Add(1)
		if fail {
			switch id {
			case 3:
				select {
				case <-secondDone:
					return backend.Q4ExpertPage{}, first
				case <-time.After(5 * time.Second):
					return backend.Q4ExpertPage{}, errors.New("reads did not overlap")
				}
			case 1:
				close(secondDone)
				return backend.Q4ExpertPage{}, errors.New("second reader failed")
			}
		}
		return backend.Q4ExpertPage{GateUp: []byte{byte(id), 0}, Down: []byte{0}}, nil
	}
	prepare := func() error {
		pages := []backend.Q4ExpertPage{{Expert: 3}, {Expert: 1}, {Expert: 3}, {Expert: 0}, {Expert: 2}, {Expert: 5}, {Expert: 4}}
		return r.preparePages(pages, read)
	}
	if err := prepare(); !errors.Is(err, first) {
		t.Fatalf("want first route error, got %v", err)
	}
	if len(uploads) != 0 || len(cache.entries) != 0 || reads[5].Load() != 0 || reads[4].Load() != 0 {
		t.Fatal("failed window published weights or read past its limit")
	}
	fail = false
	for range 2 {
		if err := prepare(); err != nil {
			t.Fatal(err)
		}
	}
	if !slices.Equal(uploads, []byte{3, 1, 0, 2, 5, 4}) || !slices.Equal(slots, []int32{0, 1, 0, 2, 3, 4, 5}) {
		t.Fatalf("uploads %v slots %v", uploads, slots)
	}
	for i := range reads {
		want := int32(1)
		if i < 4 {
			want++
		}
		if got := reads[i].Load(); got != want {
			t.Fatalf("expert %d read %d times, want %d", i, got, want)
		}
	}
}
