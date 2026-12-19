package mistral

import (
	"math/rand"
	"sort"
	"testing"
)

func TestSelectPositionsSortOracle(t *testing.T) {
	rng := rand.New(rand.NewSource(91))
	for trial := 0; trial < 100; trial++ {
		topK := 1 + rng.Intn(24)
		n := topK + rng.Intn(150) + 1
		a := &nanoMQA{topK: topK, length: n - 1, indexDim: 1 + rng.Intn(17), indexHeads: 1 + trial%13}
		iq := make([]float32, a.indexDim*a.indexHeads)
		keys := make([]float32, n*a.indexDim)
		iw := make([]float32, a.indexHeads)
		for i := range iq {
			iq[i] = float32(rng.Intn(5) - 2)
		}
		for i := range keys {
			keys[i] = float32(rng.Intn(5) - 2)
		}
		for i := range iw {
			iw[i] = float32(rng.Intn(5) - 2)
		}
		got := append([]int(nil), a.selectPositions(iq, keys, iw)...)
		type scored struct {
			pos   int
			score float64
		}
		all := make([]scored, n)
		for pos := range all {
			var score float64
			for h, weight := range iw {
				dot := nanoDot(iq[h*a.indexDim:(h+1)*a.indexDim], keys[pos*a.indexDim:(pos+1)*a.indexDim])
				if dot > 0 {
					score += float64(weight) * dot
				}
			}
			all[pos] = scored{pos, score}
		}
		sort.Slice(all, func(i, j int) bool {
			if all[i].score != all[j].score {
				return all[i].score > all[j].score
			}
			return all[i].pos < all[j].pos
		})
		want := make([]int, topK)
		for i := range want {
			want[i] = all[i].pos
		}
		sort.Ints(want)
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("trial %d position %d: got %v want %v", trial, i, got, want)
			}
		}
	}
}

func TestSelectPositionsCutoffAndReset(t *testing.T) {
	const cutoff = 2048
	a := &nanoMQA{topK: cutoff, length: cutoff, indexDim: 1, indexHeads: 1, attend: func(_, _, _ []float32, _ []int) ([]float32, error) { return nil, nil }}
	iq, iw := []float32{1}, []float32{1}
	keys := make([]float32, cutoff+1)
	assertSelection := func(skip int) {
		t.Helper()
		got := a.selectPositions(iq, keys, iw)
		if len(got) != cutoff {
			t.Fatalf("got %d selections", len(got))
		}
		for i, pos := range got {
			want := i
			if i >= skip {
				want++
			}
			if pos != want {
				t.Fatalf("index %d got %d want %d", i, pos, want)
			}
		}
	}
	// Ties keep earlier positions. Replace the last equal candidate,
	// then rewind to an all-equal prefix and reuse the same scratch.
	assertSelection(cutoff)
	keys[cutoff] = 1
	assertSelection(cutoff - 1)
	if err := a.truncate(cutoff - 1); err != nil {
		t.Fatal(err)
	}
	assertSelection(cutoff)
	if err := a.truncate(0); err != nil {
		t.Fatal(err)
	}
	a.length = cutoff
	keys[cutoff] = 0
	assertSelection(cutoff)
}

func BenchmarkSelectPositions(b *testing.B) {
	const n, k, dim, heads = 8192, 2048, 128, 4
	a := &nanoMQA{topK: k, length: n - 1, indexDim: dim, indexHeads: heads}
	iq := make([]float32, dim*heads)
	keys := make([]float32, n*dim)
	iw := make([]float32, heads)
	for i := range iq {
		iq[i] = float32(i%7 - 3)
	}
	for i := range keys {
		keys[i] = float32(i%11 - 5)
	}
	for i := range iw {
		iw[i] = 1
	}
	a.selectPositions(iq, keys, iw)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		a.selectPositions(iq, keys, iw)
	}
}
