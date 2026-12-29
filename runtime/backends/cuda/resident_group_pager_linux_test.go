//go:build linux && (amd64 || arm64)

package cuda

import (
	"errors"
	"slices"
	"sync/atomic"
	"testing"
	"unsafe"
)

func testQ4GroupPager(t *testing.T, tokens int) (*ResidentExperts, *q4DecodePager) {
	t.Helper()
	m, p := testQ4Pager(t)
	m.prefill = &residentPrefill{tokens: tokens}
	d := m.paged.device
	d.maxTokens, d.capacity, d.populated = tokens, tokens*8, tokens*8
	d.fills = make([]uint32, d.capacity)
	d.plan, d.project, d.sum, p.request = 3, 4, 5, 6
	d.requests, d.slots, p.window = 512, 768, 1024
	return m, p
}

func q4GroupWord(layer, window, count int) uint32 {
	return uint32(window<<20 | count<<16 | (layer + 1))
}

func TestKudaQ4GroupPagerWindows(t *testing.T) {
	m, p := testQ4GroupPager(t, 3)
	var reads atomic.Int32
	p.read = func(layer, expert int, gate, down []byte) error {
		reads.Add(1)
		gate[0], down[0] = byte(layer), byte(expert)
		return nil
	}
	p.startGroup(m, 3)
	// Hit-only layers between groups never publish a word. The next group
	// starts again at window zero, reusing the same eight staging pages.
	for _, layer := range []int{1, 6} {
		for window, n := range []int{8, 8, 3} {
			for i := range n {
				slot := 8*window + i
				p.control[2+i] = uint32(slot<<16 | (255 - slot))
			}
			word := q4GroupWord(layer, window, n)
			if err := publishQ4(p, word, word); err != nil {
				t.Fatal(err)
			}
			for i := range n {
				if p.stage[i*48] != byte(layer) || p.stage[i*48+32] != byte(255-8*window-i) {
					t.Fatalf("wrong page at layer %d window %d index %d", layer, window, i)
				}
			}
		}
	}
	if err := finishQ4Pager(t, p, m, nil); err != nil {
		t.Fatal(err)
	}
	s := m.r.stats
	if reads.Load() != 38 || s.CacheMisses != 38 || s.CacheHits != 192-38 || s.CacheEvictions != 38 ||
		s.ExpertBytesUploaded != 38*48 || s.KudaQ4Plans != 8 || s.KudaQ4PlanRoutes != 192 ||
		s.KudaQ4GroupPlans != 8 || s.KudaQ4GroupFills != 6 || s.KudaQ4DecodePlans != 0 || s.KudaQ4DecodeFills != 0 {
		t.Fatalf("reads=%d misses=%d hits=%d evictions=%d routes=%d group plans=%d fills=%d", reads.Load(),
			s.CacheMisses, s.CacheHits, s.CacheEvictions, s.KudaQ4PlanRoutes, s.KudaQ4GroupPlans, s.KudaQ4GroupFills)
	}
}

func TestKudaQ4GroupPagerRejectsBadWindows(t *testing.T) {
	first, second := q4GroupWord(2, 0, 8), q4GroupWord(2, 1, 8)
	for _, tc := range []struct {
		name     string
		accepted []uint32
		bad      uint32
	}{
		{"empty", nil, q4GroupWord(2, 0, 0)},
		{"too-many", nil, q4GroupWord(2, 0, 9)},
		{"missing-first", nil, second},
		{"skipped-window", []uint32{first}, q4GroupWord(2, 2, 1)},
		{"after-partial", []uint32{q4GroupWord(2, 0, 7)}, second},
		// An identical word is an idle mailbox. Change the count to publish
		// a distinct request with the same window number.
		{"repeated", []uint32{first, second}, q4GroupWord(2, 1, 7)},
		{"reopened", []uint32{first, second}, first},
		{"earlier-layer", []uint32{first}, q4GroupWord(1, 0, 8)},
		{"wrong-layer", []uint32{first}, q4GroupWord(3, 1, 1)},
		{"overflow", []uint32{first, second, q4GroupWord(2, 2, 8)}, q4GroupWord(2, 3, 1)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m, p := testQ4GroupPager(t, 3)
			var reads atomic.Int32
			p.read = func(int, int, []byte, []byte) error { reads.Add(1); return nil }
			p.startGroup(m, 3)
			for _, word := range tc.accepted {
				if err := publishQ4(p, word, word); err != nil {
					t.Fatal(err)
				}
			}
			before := reads.Load()
			if err := publishQ4(p, tc.bad, ^uint32(0)); err != nil {
				t.Fatal(err)
			}
			err := finishQ4Pager(t, p, m, nil)
			if err == nil || reads.Load() != before || m.paged.device.populated != 0 || m.r.stats.KudaQ4GroupPlans != 0 {
				t.Fatalf("error=%v extra reads=%d populated=%d plans=%d", err, reads.Load()-before, m.paged.device.populated, m.r.stats.KudaQ4GroupPlans)
			}
		})
	}
}

func TestKudaQ4GroupPagerHits(t *testing.T) {
	m, p := testQ4GroupPager(t, 3)
	r, d := m.r, m.paged.device
	if m.mappedGroupPager(3) != p {
		t.Fatal("group at capacity should use the mapped pager")
	}
	var launches []uintptr
	var layer, window uint32
	r.d.download = func(unsafe.Pointer, uint64, uintptr) int32 { t.Fatal("unexpected download"); return 1 }
	r.d.streamSync = func(uintptr) int32 { t.Error("unexpected stream sync"); return 1 }
	r.d.launch = func(fn uintptr, _, _, _, _, _, _, _ uint32, _ uintptr, args, _ unsafe.Pointer) int32 {
		launches = append(launches, fn)
		switch fn {
		case d.plan:
			ptrs := unsafe.Slice((*unsafe.Pointer)(args), 10)
			if *(*uint64)(ptrs[2]) != d.slots || *(*uint64)(ptrs[3]) != d.requests || *(*uint32)(ptrs[7]) != 24 {
				t.Fatal("group plan must cover all 24 routes")
			}
			window = 0
		case p.request:
			ptrs := unsafe.Slice((*unsafe.Pointer)(args), 6)
			if *(*uint64)(ptrs[0]) != d.requests || *(*uint64)(ptrs[1]) != p.window || *(*uint64)(ptrs[2]) != p.addr ||
				*(*uint32)(ptrs[3]) != layer || *(*uint32)(ptrs[4]) != 24 || *(*uint32)(ptrs[5]) != window {
				t.Fatalf("bad group request at layer %d window %d", layer, window)
			}
			// The GPU finds no misses, so the mailbox remains idle.
			window++
		case p.scatter:
			ptrs := unsafe.Slice((*unsafe.Pointer)(args), 7)
			if *(*uint64)(ptrs[0]) != p.window || *(*uint64)(ptrs[1]) != p.addr+128 {
				t.Fatal("copy must read the window and staged pages")
			}
		}
		return 0
	}
	p.startGroup(m, 3)
	want := []uintptr{d.plan, p.request, p.scatter, p.request, p.scatter, p.request, p.scatter, d.project, d.project, d.sum}
	for i := range m.banks {
		layer = uint32(i)
		launches = launches[:0]
		if err := m.enqueueDeviceQ4Block(i, 3, 16, 32, false); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(launches, want) {
			t.Fatalf("layer %d launches %v, want %v", i, launches, want)
		}
	}
	if err := finishQ4Pager(t, p, m, nil); err != nil {
		t.Fatal(err)
	}
	if s := r.stats; s.CacheHits != 192 || s.CacheMisses != 0 || s.KudaQ4GroupFills != 0 || s.KudaQ4GroupPlans != 8 {
		t.Fatalf("hits=%d misses=%d fills=%d plans=%d", s.CacheHits, s.CacheMisses, s.KudaQ4GroupFills, s.KudaQ4GroupPlans)
	}
}

func TestKudaQ4GroupPagerTinyCache(t *testing.T) {
	m, p := testQ4GroupPager(t, 1)
	m.prefill.tokens = 3
	if m.mappedGroupPager(3) != nil || m.mappedGroupPager(0) != nil || m.mappedGroupPager(1) != p {
		t.Fatal("eight slots can only protect a single token")
	}
	r, d := m.r, m.paged.device
	var downloads int
	r.d.download = func(dst unsafe.Pointer, src uint64, n uintptr) int32 {
		if src != d.requests || n != 4 {
			t.Fatal("expected one fill count per token")
		}
		*(*uint32)(dst) = 0
		downloads++
		return 0
	}
	r.d.launch = func(fn uintptr, _, _, _, _, _, _, _ uint32, _ uintptr, _, _ unsafe.Pointer) int32 {
		if fn == p.request || fn == p.scatter {
			t.Fatal("oversized group used the mapped pager")
		}
		return 0
	}
	if err := m.enqueueDeviceQ4Block(0, 3, 16, 32, false); err != nil {
		t.Fatal(err)
	}
	if s := r.stats; downloads != 3 || s.KudaQ4Plans != 3 || s.KudaQ4PlanRoutes != 24 || s.KudaQ4GroupPlans != 0 {
		t.Fatalf("downloads=%d plans=%d routes=%d group plans=%d", downloads, s.KudaQ4Plans, s.KudaQ4PlanRoutes, s.KudaQ4GroupPlans)
	}
}

func TestKudaQ4GroupPagerReadRetry(t *testing.T) {
	m, p := testQ4GroupPager(t, 2)
	failure := errors.New("missing page in second window")
	p.read = func(layer, expert int, gate, down []byte) error {
		if expert == 8 {
			return failure
		}
		return nil
	}
	for attempt := range 2 {
		p.startGroup(m, 2)
		for i := range 8 {
			p.control[2+i] = uint32(i<<16 | i)
		}
		first, second := q4GroupWord(0, 0, 8), q4GroupWord(0, 1, 1)
		if err := publishQ4(p, first, first); err != nil {
			t.Fatal(err)
		}
		p.control[2] = 8<<16 | 8
		want := second
		if attempt == 0 {
			want = ^uint32(0)
		}
		if err := publishQ4(p, second, want); err != nil {
			t.Fatal(err)
		}
		err := finishQ4Pager(t, p, m, nil)
		d, s := m.paged.device, m.r.stats
		if attempt == 0 {
			if !errors.Is(err, failure) || d.populated != 0 || s.CacheMisses != 0 || s.KudaQ4GroupFills != 0 {
				t.Fatalf("failed read left error=%v populated=%d misses=%d fills=%d", err, d.populated, s.CacheMisses, s.KudaQ4GroupFills)
			}
			p.read = func(int, int, []byte, []byte) error { return nil }
		} else if err != nil || d.populated != 9 || s.CacheMisses != 9 || s.KudaQ4GroupFills != 2 || s.CacheEvictions != 0 {
			t.Fatalf("retry error=%v populated=%d misses=%d fills=%d evictions=%d", err, d.populated, s.CacheMisses, s.KudaQ4GroupFills, s.CacheEvictions)
		}
	}
}
