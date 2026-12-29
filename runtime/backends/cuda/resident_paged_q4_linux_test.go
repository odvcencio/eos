//go:build linux && (amd64 || arm64)

package cuda

import (
	"container/list"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
	"strings"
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
				if mode == "all" {
					// The five-slot cache plans two tokens at a time, with a one-token tail.
					plans, batch := uint64(8), uint64(0)
					if slots > top {
						plans, batch = 6, 4
					}
					if s.KudaQ4Plans != plans || s.KudaQ4PlanRoutes != 16 || s.KudaQ4BatchTokens != batch {
						t.Fatalf("plans=%d routes=%d batched=%d", s.KudaQ4Plans, s.KudaQ4PlanRoutes, s.KudaQ4BatchTokens)
					}
				} else if s.KudaQ4Plans != 0 || s.KudaQ4BatchTokens != 0 {
					t.Fatal("CUDA control used Kuda planner")
				}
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

func TestKudaQ4PagedRetryCUDA(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("requires CUDA")
	}
	t.Setenv("EOS_KUDA", "all")
	const h = 128
	const w = 128
	packing := backend.ExpertQ4
	gate, down := packing.MatrixBytes(w*2, h), packing.MatrixBytes(h, w)
	banks := hotTestReader(packing, h, w, 4)
	g, _ := banks(0, false)
	d, _ := banks(0, true)
	var fetched []int
	read := func(layer, id int) (backend.Q4ExpertPage, error) {
		fetched = append(fetched, id)
		return backend.Q4ExpertPage{GateUp: g[id*gate : (id+1)*gate], Down: d[id*down : (id+1)*down]}, nil
	}
	m, err := NewPagedQ4Experts(context.Background(), 0, h, w, 2, 1, 4, read, int64(2*(gate+down)), 4)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if m.r.smMajor*10+m.r.smMinor < 75 {
		t.Skip("requires SM75")
	}
	x := kudaValues(h, 19)
	got := make([]float32, h)
	run := func(a, b int) error {
		return m.ForwardResident(0, got, x, []backend.ExpertRoute{{Expert: a, Weight: .25}, {Expert: b, Weight: .75}})
	}
	if err := run(1, 1); err != nil {
		t.Fatal(err)
	}
	if err := run(0, 1); err != nil {
		t.Fatal(err)
	}
	want := slices.Clone(got)
	if err := run(0, 1); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(fetched, []int{1, 0}) {
		t.Fatalf("unexpected duplicate or hit reads %v", fetched)
	}
	// Fail the down upload after replacing the victim's gate rows.
	upload := m.r.d.upload
	m.r.d.upload = func(addr uint64, src unsafe.Pointer, n uintptr) int32 {
		if addr >= m.r.down && addr < m.r.down+uint64(2*down) {
			return 1
		}
		return upload(addr, src, n)
	}
	err = run(2, 1)
	m.r.d.upload = upload
	if err == nil {
		t.Fatal("expected failed down upload")
	}
	fetched = nil
	if err := run(0, 1); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(fetched, []int{0, 1}) || !slices.Equal(got, want) {
		t.Fatalf("reused invalid cache after partial fill, reads %v", fetched)
	}
	s := m.Stats()
	if s.KudaQ4Plans != 4 || s.KudaQ4PlanRoutes != 8 || s.CacheHits != 4 || s.CacheMisses != 4 {
		t.Fatalf("plans=%d routes=%d hits=%d misses=%d", s.KudaQ4Plans, s.KudaQ4PlanRoutes, s.CacheHits, s.CacheMisses)
	}
}

func TestKudaQ4PagedRouterDispatch(t *testing.T) {
	const split, warp, tensor, gemm = 1, 2, 3, 4
	for _, tc := range []struct {
		tokens, hidden  int
		input           uint64
		tensor, want    uintptr
		gx, gy, threads uint32
	}{
		{16, 2048, 16, tensor, split, 256, 16, 128},
		{31, 2048, 16, tensor, warp, 256, 8, 128},
		{32, 2048, 16, tensor, tensor, 16, 4, 32},
		{65, 2048, 16, tensor, tensor, 16, 9, 32},
		{65, 2048, 16, 0, gemm, 4, 2, 256},
		{65, 2048, 20, tensor, gemm, 4, 2, 256},
		{65, 1024, 16, tensor, gemm, 4, 2, 256},
	} {
		r := &RoutedQ4{hidden: tc.hidden, cache: &routedQ4Cache{router2048: split, routerWarp2048: warp, routerTensor: tc.tensor}}
		q := residentPrefillRouter{projectGEMM: gemm}
		calls := 0
		r.d.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, shared uint32, stream uintptr, args, extra unsafe.Pointer) int32 {
			calls++
			if fn != tc.want || gx != tc.gx || gy != tc.gy || bx != tc.threads {
				t.Fatalf("router %+v launched kernel %d, grid (%d,%d), threads %d", tc, fn, gx, gy, bx)
			}
			return 0
		}
		if err := q.enqueueWeights(r, 32, tc.tokens, 256, tc.input); err != nil {
			t.Fatal(err)
		}
		want := uint64(tc.tokens)
		if tc.want == gemm {
			want = 0
		}
		if calls != 1 || r.stats.KudaRouterBF16Tokens != want {
			t.Fatalf("router %+v launched %d times and counted %d Kuda tokens", tc, calls, r.stats.KudaRouterBF16Tokens)
		}
	}
}

func TestKudaQ4PagedRouterCUDA(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("requires CUDA")
	}
	const h, w, experts, top = 2048, 128, 37, 4
	const block = 129
	gate := backend.ExpertQ4.MatrixBytes(2*w, h)
	down := backend.ExpertQ4.MatrixBytes(h, w)
	read := func(int, int) (backend.Q4ExpertPage, error) {
		return backend.Q4ExpertPage{}, errors.New("unexpected expert read")
	}
	t.Setenv("EOS_KUDA", "all")
	m, err := NewPagedQ4Experts(context.Background(), 0, h, w, top, 1, experts, read, int64(8*(gate+down)), block)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	r := m.r
	if r.smMajor*10+r.smMinor < 75 {
		t.Skip("requires SM75")
	}
	weights := make([]byte, 2*h*experts)
	for i, v := range kudaValues(h*experts, 53) {
		binary.LittleEndian.PutUint16(weights[2*i:], uint16(math.Float32bits(v)>>16))
	}
	if err := m.LoadPrefillRouterBF16(0, weights); err != nil {
		t.Fatal(err)
	}
	input := kudaValues(block*h, 17)
	q := m.prefill.router
	err = r.withContext(func() error {
		if err := routedCUDAError("router inputs", r.d.upload(m.prefill.input, unsafe.Pointer(&input[0]), uintptr(len(input)*4))); err != nil {
			return err
		}
		split, warp := r.cache.router2048, r.cache.routerWarp2048
		if (r.cache.routerTensor != 0) != r.densePrefillSM80 {
			return fmt.Errorf("unexpected tensor router for SM80 prefill %t", r.densePrefillSM80)
		}
		for n := 1; n <= block; n++ {
			r.cache.router2048, r.cache.routerWarp2048 = 0, 0
			scores, err := q.forward(r, 0, n, experts, m.prefill.input)
			if err != nil {
				return err
			}
			want := slices.Clone(scores)
			// Poison the shared output so a skipped tail cannot pass by
			// returning the previous CUDA score.
			for i := range scores {
				scores[i] = float32(math.NaN())
			}
			if err := routedCUDAError("poison router output", r.d.upload(q.output, unsafe.Pointer(&scores[0]), uintptr(len(scores)*4))); err != nil {
				return err
			}
			r.cache.router2048, r.cache.routerWarp2048 = split, warp
			got, err := q.forward(r, 0, n, experts, m.prefill.input)
			if err != nil {
				return err
			}
			for i, v := range got {
				if !isFiniteKudaExpert(v) || math.Float32bits(v) != math.Float32bits(want[i]) {
					return fmt.Errorf("tokens=%d score=%d got %g want %g", n, i, v, want[i])
				}
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	limit := 31
	if r.densePrefillSM80 {
		limit = block
	}
	wantTokens := uint64(limit * (limit + 1) / 2)
	if n := m.Stats().KudaRouterBF16Tokens; n != wantTokens {
		t.Fatalf("Kuda router tokens %d, want %d", n, wantTokens)
	}
}

// Drive the same planner and projection sequence used inside a decode token.
// The reader deliberately fails after a partial fill. The next token must
// reload even the previously cached pages.
func TestKudaQ4PagerMappedCUDA(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("requires CUDA")
	}
	const hidden, width, top, experts = 256, 128, 8, 16
	packing := backend.ExpertQ4
	gate, down := packing.MatrixBytes(2*width, hidden), packing.MatrixBytes(hidden, width)
	bank := hotTestReader(packing, hidden, width, experts)
	g, _ := bank(0, false)
	d, _ := bank(0, true)
	read := func(layer, id int) (backend.Q4ExpertPage, error) {
		return backend.Q4ExpertPage{GateUp: g[id*gate : (id+1)*gate], Down: d[id*down : (id+1)*down]}, nil
	}
	t.Setenv("EOS_KUDA", "0")
	control, err := NewResidentExperts(context.Background(), 0, hidden, width, top, 1, experts, packing, turboquant.QuantizerSpec{}, bank, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer control.Close()
	if control.r.smMajor*10+control.r.smMinor < 75 {
		t.Skip("requires SM75")
	}
	t.Setenv("EOS_KUDA", "all")
	m, err := NewPagedQ4Experts(context.Background(), 0, hidden, width, top, 1, experts, read, int64(top*(gate+down)), 8)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	var reads atomic.Int32
	injected := errors.New("injected read failure")
	fail := false
	ok, err := m.EnablePagedQ4Decode(func(layer, id int, a, b []byte) error {
		reads.Add(1)
		page, _ := read(layer, id)
		copy(a, page.GateUp)
		if fail && id == 9 {
			return injected
		}
		copy(b, page.Down)
		return nil
	})
	if err != nil || !ok {
		t.Fatalf("enable staging: %v %v", ok, err)
	}
	r, p := m.r, m.paged.device.decode
	original := r.d.download
	downloads := 0
	r.d.download = func(ptr unsafe.Pointer, src uint64, n uintptr) int32 {
		downloads++
		return original(ptr, src, n)
	}
	defer func() { r.d.download = original }()
	x := kudaValues(hidden, 23)
	got, want := make([]float32, hidden), make([]float32, hidden)
	routes := make([]backend.ExpertRoute, top)
	for i, start := range []int{0, 0, 8, 0, 8, 8, 4} {
		fail = i == 2
		reads.Store(0)
		downloads = 0
		for j := range routes {
			routes[j] = backend.ExpertRoute{Expert: start + j, Weight: .125}
		}
		if err := control.ForwardResident(0, want, x, routes); err != nil {
			t.Fatal(err)
		}
		p.start(m)
		err := m.ForwardResident(0, got, x, routes)
		if err != nil {
			t.Fatal(p.finish(m, err))
		}
		err = p.finish(m, nil)
		if downloads != 1 {
			t.Fatalf("step %d: got %d downloads, want output only", i, downloads)
		}
		if fail {
			if !errors.Is(err, injected) || m.paged.device.populated != 0 {
				t.Fatalf("invalid retry state: %v", err)
			}
			continue
		}
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, want) {
			t.Fatalf("step %d: wrong expert output", i)
		}
		if n := reads.Load(); n != []int32{8, 0, 0, 8, 8, 0, 4}[i] {
			t.Fatalf("step %d: %d reads", i, n)
		}
	}
	s := m.Stats()
	if s.KudaQ4DecodePlans != 6 || s.KudaQ4DecodeFills != 4 || s.CacheMisses != 28 || s.CacheHits != 20 || s.CacheEvictions != 12 || s.ExpertBytesUploaded != 28*uint64(gate+down) {
		t.Fatalf("plans=%d fills=%d hits=%d misses=%d evictions=%d", s.KudaQ4DecodePlans, s.KudaQ4DecodeFills, s.CacheHits, s.CacheMisses, s.CacheEvictions)
	}
}

func TestKudaQ4PagedPolicy(t *testing.T) {
	if _, err := NewPagedQ4ExpertsWithPolicy(context.Background(), 0, 128, 128, 8, 1, 256, nil, 1024, 8, "bogus"); err == nil || !strings.Contains(err.Error(), "unknown Q4 cache policy") {
		t.Fatalf("invalid policy: %v", err)
	}
	noopRead := func(_, _ int) (backend.Q4ExpertPage, error) { return backend.Q4ExpertPage{}, nil }
	for _, tc := range []struct {
		name            string
		layers, experts int
	}{
		{"huge-layers", math.MaxInt, 256},
		{"too-many-layers", 65536, 256},
		{"too-many-experts", 1, 257},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := NewPagedQ4ExpertsWithPolicy(context.Background(), 0, 128, 128, 8, tc.layers, tc.experts, noopRead, 1<<20, 8, "segmented"); err == nil {
				t.Fatalf("accepted invalid segmented geometry %+v", tc)
			}
		})
	}
	for _, tc := range []struct {
		module uintptr
		slots  int
	}{
		{0, 1024}, {1, 512}, {1, 8193},
	} {
		r := &RoutedQ4{kudaSumModule: tc.module}
		r.stats.CacheSlots = tc.slots
		m := &ResidentExperts{r: r, paged: &pagedQ4{segmented: true}}
		if err := m.initDeviceQ4Cache(); err == nil || m.paged.device != nil || r.stats.KudaQ4Segmented {
			t.Fatalf("unsupported directory accepted: %+v, %v", tc, err)
		}
	}
}

// A 520-slot cache protects exactly eight reused pages. Scan enough other
// experts to evict all eight under LRU, then promote a second set and
// verify the old protected set can be reclaimed. Uses distinct weights per
// layer and verifies both synchronous and mapped segmented planning (including
// failure and retry).
func TestKudaQ4PagedSegmentedCUDA(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("requires CUDA")
	}
	t.Setenv("EOS_KUDA", "all")
	const h, w, top, experts, layers = 128, 128, 8, 256, 4
	pack := backend.ExpertQ4
	g, d := pack.MatrixBytes(w*2, h), pack.MatrixBytes(h, w)
	var gates, downs [layers][]byte
	for l := range layers {
		bank := hotTestReader(pack, h, w, experts)
		a, _ := bank(l, false)
		b, _ := bank(l, true)
		gates[l], downs[l] = a, b
	}
	read := func(layer, id int) (backend.Q4ExpertPage, error) {
		return backend.Q4ExpertPage{GateUp: gates[layer][id*g : (id+1)*g], Down: downs[layer][id*d : (id+1)*d]}, nil
	}
	m, err := NewPagedQ4ExpertsWithPolicy(context.Background(), 0, h, w, top, layers, experts, read, int64(520*(g+d)), 32, "segmented")
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if !m.Stats().KudaQ4Segmented {
		t.Fatal("segmented directory is inactive")
	}
	run := func(layer, start, count, want int) []float32 {
		t.Helper()
		routes := make([]backend.ExpertRoute, count*top)
		for i := range routes {
			routes[i] = backend.ExpertRoute{Expert: start + i, Weight: .125}
		}
		dst := make([]float32, count*h)
		x := kudaValues(len(dst), 19)
		before := m.Stats().CacheMisses
		var err error
		if count == 1 {
			err = m.ForwardResident(layer, dst, x, routes)
		} else {
			err = m.ForwardResidentBlock(layer, dst, x, routes)
		}
		if err != nil {
			t.Fatal(err)
		}
		if got := m.Stats().CacheMisses - before; got != uint64(want) {
			t.Fatalf("layer %d first %d got %d misses, want %d", layer, start, got, want)
		}
		return dst
	}
	first := run(0, 0, 1, 8)
	run(0, 0, 1, 0)
	run(1, 0, 32, 256)
	run(2, 0, 32, 256)
	run(3, 0, 1, 8)
	if !slices.Equal(first, run(0, 0, 1, 0)) {
		t.Fatal("protected output changed")
	}
	run(3, 0, 1, 0)
	run(1, 0, 32, 256)
	run(2, 0, 32, 256)
	run(3, 0, 1, 0)
	if !slices.Equal(first, run(0, 0, 1, 8)) {
		t.Fatal("reloaded output changed")
	}
	var failNext atomic.Bool
	injected := errors.New("injected mapped read failure")
	mapped, err := m.EnablePagedQ4Decode(func(layer, id int, gate, down []byte) error {
		if failNext.Swap(false) {
			return injected
		}
		copy(gate, gates[layer][id*g:(id+1)*g])
		copy(down, downs[layer][id*d:(id+1)*d])
		return nil
	})
	if err != nil || !mapped {
		t.Fatalf("EnablePagedQ4Decode = %v, %v", mapped, err)
	}
	p := m.paged.device.decode
	runMapped := func(layer, start int, want int) ([]float32, error) {
		t.Helper()
		routes := make([]backend.ExpertRoute, top)
		for i := range routes {
			routes[i] = backend.ExpertRoute{Expert: start + i, Weight: .125}
		}
		dst := make([]float32, h)
		x := kudaValues(h, 19)
		before := m.Stats().CacheMisses
		p.start(m)
		err := m.ForwardResident(layer, dst, x, routes)
		err = p.finish(m, err)
		if err == nil {
			if got := m.Stats().CacheMisses - before; got != uint64(want) {
				t.Fatalf("mapped layer %d first %d got %d misses, want %d", layer, start, got, want)
			}
		}
		return dst, err
	}
	layer3 := run(3, 0, 1, 0)
	// First verify mapped hit parity with distinct layer weights.
	gotLayer3, err := runMapped(3, 0, 0)
	if err != nil || !slices.Equal(layer3, gotLayer3) {
		t.Fatalf("mapped layer 3 hit mismatch: err=%v", err)
	}
	// Trigger a miss failure on layer 1 and verify retry recovers cleanly.
	failNext.Store(true)
	if _, err := runMapped(1, 0, 8); !errors.Is(err, injected) || m.paged.device.populated != 0 {
		t.Fatalf("injected mapped read error = %v, populated = %d", err, m.paged.device.populated)
	}
	got0, err := runMapped(0, 0, 8)
	if err != nil || !slices.Equal(first, got0) {
		t.Fatalf("mapped retry layer 0 mismatch: err=%v", err)
	}
	got3, err := runMapped(3, 0, 8)
	if err != nil || !slices.Equal(layer3, got3) {
		t.Fatalf("mapped retry layer 3 mismatch: err=%v", err)
	}
}
