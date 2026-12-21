package mistral

import (
	"math"
	"reflect"
	"testing"
)

func TestBatchExpertUnion(t *testing.T) {
	ids, m := BatchExpertUnion([][]int{{4, 1, 4}, {2, 1}})
	if !reflect.DeepEqual(ids, []int{1, 2, 4}) || !reflect.DeepEqual(m, [][]int{{2, 0, 2}, {1, 0}}) {
		t.Fatalf("%v %v", ids, m)
	}
}

func TestPrefillBatchTiles(t *testing.T) {
	calls := 0
	out, e := PrefillPromptTokens(func(tok int) ([]float32, error) {
		calls++
		return []float32{float32(tok)}, nil
	}, []int{1, 2, 3, 4, 5}, 2)
	if e != nil || calls != 5 || out[0] != 5 {
		t.Fatalf("%v %v %d", out, e, calls)
	}
	if _, e = PrefillPromptTokens(nil, []int{1}, 1); e == nil {
		t.Fatal("expected invalid arguments")
	}
}

func TestPrefillBatchedLinearAndMoEEquivalence(t *testing.T) {
	// 1. Batched linear fast-path vs scalar fallback.
	dev := &fastTestDevice{matOut: []float32{1, 2, 3, 4, 5, 6}}
	w := &gpuWeight{id: 1, format: 3, gain: 1}
	x := []float32{1, 2, 3, 4, 5, 6}
	got, used, err := PrefillBatchedLinear(dev, w, 2, 3, 2, x, nil)
	if err != nil || !used || !reflect.DeepEqual(got, dev.matOut) {
		t.Fatalf("fast batched linear: got=%v used=%v err=%v", got, used, err)
	}
	gotFallback, usedFallback, err := PrefillBatchedLinear(nil, w, 2, 3, 2, x, func(rx []float32) ([]float32, error) {
		return []float32{rx[0] + rx[1], rx[1] + rx[2]}, nil
	})
	if err != nil || usedFallback || !reflect.DeepEqual(gotFallback, []float32{3, 5, 9, 11}) {
		t.Fatalf("scalar fallback linear: got=%v used=%v err=%v", gotFallback, usedFallback, err)
	}

	// 2. Batched MoE via BatchExpertUnion: each unique expert called strictly ONCE per tile.
	dim := 3
	routes := [][]int{{2, 0}, {1, 2}, {0, 2}, {1, 0}}
	weights := [][]float32{{0.7, 0.3}, {0.4, 0.6}, {0.5, 0.5}, {0.2, 0.8}}
	tx := []float32{
		1, 0.5, -0.25,
		-0.5, 2, 1.5,
		0.25, -1, 3,
		2, 0.75, -1.5,
	}
	expertVec := func(id int, v []float32) []float32 {
		out := make([]float32, len(v))
		scale := float32(id + 1)
		for i, a := range v {
			out[i] = a*scale + float32(i)*0.1*float32(id)
		}
		return out
	}

	// Token-by-token reference.
	ref := make([]float32, len(routes)*dim)
	for b, r := range routes {
		for j, id := range r {
			ev := expertVec(id, tx[b*dim:(b+1)*dim])
			for d := 0; d < dim; d++ {
				ref[b*dim+d] += ev[d] * weights[b][j]
			}
		}
	}

	calls := map[int]int{}
	gotMoE, unique, err := PrefillBatchedMoE(routes, weights, tx, dim, func(id int, bx []float32, count int) ([]float32, error) {
		calls[id]++
		out := make([]float32, count*dim)
		for i := 0; i < count; i++ {
			copy(out[i*dim:(i+1)*dim], expertVec(id, bx[i*dim:(i+1)*dim]))
		}
		return out, nil
	})
	if err != nil {
		t.Fatalf("PrefillBatchedMoE: %v", err)
	}
	if unique != 3 || len(calls) != 3 {
		t.Fatalf("expected 3 unique experts, got unique=%d calls=%v", unique, calls)
	}
	for id, c := range calls {
		if c != 1 {
			t.Fatalf("expert %d invoked %d times in one tile, want 1", id, c)
		}
	}
	for i := range ref {
		if d := math.Abs(float64(gotMoE[i] - ref[i])); d > 1e-6 {
			t.Fatalf("MoE mismatch at %d: got=%g want=%g diff=%g", i, gotMoE[i], ref[i], d)
		}
	}

	// 3. PrefillTileBatch & PrefillBatched equivalence vs PrefillPromptTokens.
	tokens := []int{10, 20, 30, 40, 50}
	step := func(tok int) ([]float32, error) { return []float32{float32(tok), float32(tok * 2)}, nil }
	wantTile, err := PrefillPromptTokens(step, tokens, 2)
	if err != nil {
		t.Fatal(err)
	}
	var tiles [][]int
	gotTile, err := PrefillBatched(tokens, 2, func(tile []int) ([]float32, error) {
		tiles = append(tiles, append([]int(nil), tile...))
		return step(tile[len(tile)-1])
	}, step)
	if err != nil || !reflect.DeepEqual(gotTile, wantTile) || len(tiles) != 3 {
		t.Fatalf("PrefillBatched: got=%v want=%v tiles=%v err=%v", gotTile, wantTile, tiles, err)
	}
	gotFallbackTile, err := PrefillBatched(tokens, 2, nil, step)
	if err != nil || !reflect.DeepEqual(gotFallbackTile, wantTile) {
		t.Fatalf("PrefillBatched fallback: got=%v want=%v err=%v", gotFallbackTile, wantTile, err)
	}
}

func TestMistralPromptLookup(t *testing.T) {
	got := MistralPromptLookupDraft([]int{1, 2, 3, 8, 1, 2, 3, 9}, 2)
	if !reflect.DeepEqual(got, []int{8, 1}) {
		t.Fatalf("draft %v", got)
	}
	if MistralPromptLookupDraft([]int{1, 2}, 3) != nil {
		t.Fatal("unexpected draft")
	}
}
