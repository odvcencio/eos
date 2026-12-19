package museglimmer

import (
	"math"
	"math/rand/v2"
	"reflect"
	"slices"
	"testing"
)

func TestLookupDraft(t *testing.T) {
	// Prompt contains "10 20 30 40 50 60 70 80", trailing tokens repeat "10 20 30".
	hist := []int{10, 20, 30, 40, 50, 60, 70, 80, 99, 10, 20, 30}
	got := lookupDraft(hist, 7)
	want := []int{40, 50, 60, 70, 80, 99, 10}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("lookupDraft(3-gram) = %v, want %v", got, want)
	}
	// Fallback to 2-gram match.
	hist2 := []int{5, 6, 7, 8, 9, 1, 6, 7}
	got2 := lookupDraft(hist2, 3)
	want2 := []int{8, 9, 1}
	if !reflect.DeepEqual(got2, want2) {
		t.Fatalf("lookupDraft(2-gram) = %v, want %v", got2, want2)
	}
	// No match returns nil.
	if miss := lookupDraft([]int{1, 2, 3, 4, 5}, 4); miss != nil {
		t.Fatalf("expected nil on miss, got %v", miss)
	}
}

func TestLookupDraftMatchesSuffixScan(t *testing.T) {
	rng := rand.New(rand.NewPCG(45, 88))
	for n := 0; n < 800; n++ {
		h := make([]int, n)
		for i := range h {
			h[i] = rng.IntN(4) + 65536*rng.IntN(2)
		}
		var want []int
		for k := 4; k >= 2 && want == nil; k-- {
			for j := n - 1; j >= k; j-- {
				if slices.Equal(h[j-k:j], h[n-k:]) {
					want = h[j:min(n, j+9)]
					break
				}
			}
		}
		if got := lookupDraft(h, 9); !slices.Equal(got, want) {
			t.Fatalf("n=%d got %v, want %v", n, got, want)
		}
	}
}

func TestRollingLookupContinuation(t *testing.T) {
	idx := NewRollingLookupIndex([]int{1, 2, 3, 4, 91, 65537, 2, 3, 4, 92})
	h := []int{1, 2, 3, 4}
	// Two valid vocabulary IDs can have the same low 16 bits.
	if got := idx.Draft(h, 1); !slices.Equal(got, []int{91}) {
		t.Fatal(got)
	}
	idx.Extend(h)
	got := idx.Draft(h, math.MaxInt)
	if len(got) != 10 || got[0] != 91 {
		t.Fatal(got)
	}
	got[0] = 90
	if idx.Draft(h, 1)[0] != 91 {
		t.Fatal("draft aliases index")
	}
	idx.Extend([]int{97})
	if got := idx.Draft(h, 4); !slices.Equal(got, []int{97}) {
		t.Fatal(got)
	}
}

func BenchmarkLookupDraft32K(b *testing.B) {
	h := make([]int, 32768)
	for i := range h {
		h[i] = i + 70000
	}
	copy(h[len(h)-4:], h[10:14])
	b.ReportAllocs()
	for b.Loop() {
		if got := lookupDraft(h, 8); len(got) != 8 || got[0] != h[14] {
			b.Fatal(got)
		}
	}
}
