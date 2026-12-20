package museglimmer

import "testing"

func TestSparsePageAttnRetentionAndRecall(t *testing.T) {
	idx, err := newSparsePageIndex(64, 2)
	if err != nil { t.Fatal(err) }
	for pos := 0; pos < 32768; pos++ {
		k := []float32{0, 0}
		if pos == 64*200+7 { k[0] = 10; k[1] = 10 }
		if err := idx.AppendKey(pos, k); err != nil { t.Fatal(err) }
	}
	got := idx.SelectPages([]float32{1, 1}, 8, 2)
	contains := func(p int) bool { for _, x := range got { if x == p { return true } }; return false }
	for _, p := range []int{0, 200, idx.NumPages()-1, idx.NumPages()-2} { if !contains(p) { t.Errorf("missing required/relevant page %d in %v", p, got) } }
}

func TestSparsePageAttnKVFraction(t *testing.T) {
	idx, err := newSparsePageIndex(16, 1)
	if err != nil { t.Fatal(err) }
	for p := 0; p < 512; p++ { for i:=0;i<16;i++ { if err := idx.AppendKey(p*16+i, []float32{float32(p)}); err != nil { t.Fatal(err) } } }
	fraction := idx.SelectedKVFraction(32, 0)
	if fraction > 0.25 { t.Fatalf("selected KV fraction %.3f, want <= 0.25", fraction) }
}

func TestSparsePageAttnValidation(t *testing.T) {
	if _, err := newSparsePageIndex(0, 4); err == nil { t.Fatal("expected invalid page size error") }
	idx, _ := newSparsePageIndex(4, 2)
	if err := idx.AppendKey(0, []float32{1}); err == nil { t.Fatal("expected dimension error") }
}
