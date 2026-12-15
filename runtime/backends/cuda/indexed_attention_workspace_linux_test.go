//go:build linux && (amd64 || arm64)

package cuda

import (
	"fmt"
	"testing"
)

func TestBorrowIndexScores(t *testing.T) {
	const (
		partialAddr  uint64 = 0x3000_0000
		queryAddr    uint64 = 0x4000_0000
		borrowedAddr uint64 = partialAddr
		ownedAddr    uint64 = 0x1000_0000
		newAddr      uint64 = 0x2000_0000
		scoreBytes          = 4 * 128 * 131072 // 64 MiB
	)

	newParts := func() (*residentIndexedAttention, *residentPrefill, *residentResidualMix) {
		a := &residentIndexedAttention{
			tokens:        1024,
			shape:         indexedAttentionShape{hidden: 2048, heads: 16, kvHeads: 2, width: 256, rotaryHalf: 64, maxVisible: 131072},
			sparseIndexer: true,
			idxWidth:      128,
			idxHeads:      4,
			idxBlock:      4,
			query:         partialAddr,
			intermediate:  partialAddr + 32<<20,
		}
		b := &residentPrefill{tokens: 1024, scratchWords: 128 * 131072, partial: partialAddr}
		mix := &residentResidualMix{tokens: 1024, hidden: 2048, streams: 4, input: queryAddr}
		return a, b, mix
	}

	t.Run("valid disjoint live query", func(t *testing.T) {
		a, b, mix := newParts()
		if !a.borrowIndexScores(b, mix) {
			t.Fatal("borrowIndexScores() = false, want true")
		}
		if a.query != mix.input || a.query == partialAddr {
			t.Fatalf("query = %#x, want mix.input %#x disjoint from scores", a.query, mix.input)
		}
		if a.idxScores != partialAddr || a.idxScoreCap != 131072 || a.idxScoreRows != 128 || !a.idxScoresBorrowed {
			t.Fatalf("scores=%#x cap=%d rows=%d borrowed=%v, want partial/131072/128/true",
				a.idxScores, a.idxScoreCap, a.idxScoreRows, a.idxScoresBorrowed)
		}
		if a.intermediate != partialAddr+(32<<20) {
			t.Fatalf("intermediate = %#x, want %#x", a.intermediate, partialAddr+(32<<20))
		}
	})

	invalid := []struct {
		name   string
		mutate func(a *residentIndexedAttention, b *residentPrefill, mix *residentResidualMix)
	}{
		{"not sparse", func(a *residentIndexedAttention, b *residentPrefill, m *residentResidualMix) { a.sparseIndexer = false }},
		{"tokens", func(a *residentIndexedAttention, b *residentPrefill, m *residentResidualMix) { a.tokens = 512 }},
		{"idxWidth", func(a *residentIndexedAttention, b *residentPrefill, m *residentResidualMix) { a.idxWidth = 64 }},
		{"idxHeads", func(a *residentIndexedAttention, b *residentPrefill, m *residentResidualMix) { a.idxHeads = 8 }},
		{"idxBlock", func(a *residentIndexedAttention, b *residentPrefill, m *residentResidualMix) { a.idxBlock = 8 }},
		{"scratchWords", func(a *residentIndexedAttention, b *residentPrefill, m *residentResidualMix) {
			b.scratchWords = 128*131072 - 1
		}},
		{"mix input zero", func(a *residentIndexedAttention, b *residentPrefill, m *residentResidualMix) { m.input = 0 }},
		{"mix tokens", func(a *residentIndexedAttention, b *residentPrefill, m *residentResidualMix) { m.tokens = 512 }},
		{"mix width", func(a *residentIndexedAttention, b *residentPrefill, m *residentResidualMix) { m.streams = 3 }},
		{"query not partial", func(a *residentIndexedAttention, b *residentPrefill, m *residentResidualMix) {
			a.query = partialAddr + 4096
		}},
		{"intermediate offset", func(a *residentIndexedAttention, b *residentPrefill, m *residentResidualMix) {
			a.intermediate = partialAddr + (16 << 20)
		}},
	}
	for _, tc := range invalid {
		t.Run("invalid/"+tc.name, func(t *testing.T) {
			a, b, mix := newParts()
			tc.mutate(a, b, mix)
			if a.borrowIndexScores(b, mix) {
				t.Fatal("borrowIndexScores() = true, want false")
			}
			if a.idxScoresBorrowed || a.idxScores != 0 {
				t.Fatalf("borrowed state changed on failure: scores=%#x borrowed=%v", a.idxScores, a.idxScoresBorrowed)
			}
		})
	}
	t.Run("invalid/nil mix", func(t *testing.T) {
		a, b, _ := newParts()
		if a.borrowIndexScores(b, nil) {
			t.Fatal("borrowIndexScores(nil mix) = true, want false")
		}
	})
	t.Run("invalid/nil prefill", func(t *testing.T) {
		a, _, mix := newParts()
		if a.borrowIndexScores(nil, mix) {
			t.Fatal("borrowIndexScores(nil prefill) = true, want false")
		}
	})

	newMock := func(free *uintptr) (*RoutedQ4, *[]string, *[]uint64, *string) {
		events := &[]string{}
		freed := &[]uint64{}
		fakeErr := ""
		r := &RoutedQ4{
			smMajor: 12,
			d: routedQ4Driver{
				alloc: func(ptr *uint64, size uintptr) int32 {
					*events = append(*events, fmt.Sprintf("alloc:%d", size))
					if size > *free {
						fakeErr = fmt.Sprintf("alloc %d exceeds free %d", size, *free)
						return 2
					}
					*free -= size
					*ptr = newAddr
					return 0
				},
				free: func(ptr uint64) int32 {
					*events = append(*events, "free")
					*freed = append(*freed, ptr)
					return 0
				},
				memInfo: func(freeBytes, total *uintptr) int32 {
					*freeBytes = *free
					*total = 1 << 30
					return 0
				},
			},
		}
		return r, events, freed, &fakeErr
	}

	t.Run("within capacity no realloc", func(t *testing.T) {
		a, b, mix := newParts()
		if !a.borrowIndexScores(b, mix) {
			t.Fatal("borrow failed")
		}
		free := uintptr(256 << 20)
		r, events, freed, fakeErr := newMock(&free)
		if err := a.ensureIdxScoresForPrefill(r, 131072, 1024); err != nil {
			t.Fatal(err)
		}
		if *fakeErr != "" || len(*events) != 0 || len(*freed) != 0 {
			t.Fatalf("unexpected driver activity events=%v freed=%v err=%q", *events, *freed, *fakeErr)
		}
		if a.idxScores != partialAddr || !a.idxScoresBorrowed || a.idxScoreCap != 131072 || a.idxScoreRows != 128 {
			t.Fatalf("scores=%#x cap=%d rows=%d borrowed=%v", a.idxScores, a.idxScoreCap, a.idxScoreRows, a.idxScoresBorrowed)
		}
	})

	t.Run("borrowed growth never frees borrowed", func(t *testing.T) {
		a, b, mix := newParts()
		if !a.borrowIndexScores(b, mix) {
			t.Fatal("borrow failed")
		}
		free := uintptr(256 << 20)
		r, events, freed, fakeErr := newMock(&free)
		if err := a.ensureIdxScoresForPrefill(r, 131073, 1024); err != nil {
			t.Fatal(err)
		}
		if *fakeErr != "" {
			t.Fatal(*fakeErr)
		}
		for _, p := range *freed {
			if p == borrowedAddr {
				t.Fatalf("freed borrowed scores; events=%v freed=%v", *events, *freed)
			}
		}
		if a.idxScores != newAddr || a.idxScoresBorrowed || a.idxScoreCap != 262144 {
			t.Fatalf("scores=%#x cap=%d borrowed=%v, want owned %#x/262144/false", a.idxScores, a.idxScoreCap, a.idxScoresBorrowed, newAddr)
		}
		want := fmt.Sprintf("alloc:%d", 4*128*262144)
		if len(*events) != 1 || (*events)[0] != want {
			t.Fatalf("events=%v, want [%s]", *events, want)
		}
	})

	t.Run("owned growth frees old before alloc", func(t *testing.T) {
		a, _, _ := newParts()
		a.idxScores = ownedAddr
		a.idxScoreCap = 131072
		a.idxScoreRows = 128
		free := uintptr(256 << 20)
		r, events, freed, fakeErr := newMock(&free)
		r.allocations = []uint64{ownedAddr}
		r.stats.TotalDeviceBufferBytes = scoreBytes
		if err := a.ensureIdxScoresForPrefill(r, 131073, 1024); err != nil {
			t.Fatal(err)
		}
		if *fakeErr != "" {
			t.Fatal(*fakeErr)
		}
		if len(*freed) != 1 || (*freed)[0] != ownedAddr {
			t.Fatalf("freed=%v, want [%#x]", *freed, ownedAddr)
		}
		want := fmt.Sprintf("alloc:%d", 4*128*262144)
		if len(*events) != 2 || (*events)[0] != "free" || (*events)[1] != want {
			t.Fatalf("events=%v, want [free %s]", *events, want)
		}
		if a.idxScores != newAddr || a.idxScoresBorrowed || a.idxScoreCap != 262144 || a.idxScoreRows != 128 {
			t.Fatalf("scores=%#x cap=%d rows=%d borrowed=%v", a.idxScores, a.idxScoreCap, a.idxScoreRows, a.idxScoresBorrowed)
		}
	})
}
