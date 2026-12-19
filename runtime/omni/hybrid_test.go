package omni

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestHybridCodes(t *testing.T) {
	rng := rand.New(rand.NewPCG(98, 17))
	row := make([]byte, 256)
	x := make([]float32, 512)
	q := make([]float32, 512)
	for n := range 64 {
		for i := range x {
			if n > 0 {
				x[i] = float32(rng.NormFloat64())
			}
			q[i] = float32(rng.NormFloat64() / 23)
		}
		quantize3(row[:vectorBytes], x)
		if !validHybrid(row) {
			t.Fatal("rejected valid record")
		}
		scale := clipScale(x, 3)
		var dot, norm float64
		for i, v := range x {
			j := 3 * i / 8
			code := uint16(row[j]) | uint16(row[j+1])<<8
			got := int(int8(code>>(3*i%8)<<5) >> 5)
			want := 0
			if scale != 0 {
				want = int(min(3., max(-3., math.RoundToEven(float64(v)/scale))))
			}
			if got != want {
				t.Fatalf("coord %d = %d, want %d", i, got, want)
			}
			dot += float64(q[i]) * float64(want)
			norm += float64(want * want)
		}
		expected := 0.
		if norm > 0 {
			expected = dot / math.Sqrt(norm)
		}
		if diff := math.Abs(score3(q, row) - expected); diff > 1e-13 {
			t.Fatal(diff)
		}
	}
	for i := range 512 {
		clear(row)
		bit := i*3 + 2
		row[bit/8] |= 1 << (bit % 8)
		if validHybrid(row) {
			t.Fatalf("accepted reserved code at %d", i)
		}
	}
}

func TestTermBoundaries(t *testing.T) {
	b := termBuilder{weights: make(map[uint16]float64)}
	for range 2 {
		b.add(11, false, 3, 0)
		b.add(12, true, 4, 0)
	}
	b.add(11, false, 5, 0)
	b.add(5, false, 0, 1)
	terms := b.finish()
	if len(terms) != 2 || math.Abs(terms[0].weight+terms[1].weight-1) > 1e-14 {
		t.Fatal(terms)
	}
	if math.Abs(max(terms[0].weight, terms[1].weight)-2./3) > 1e-14 {
		t.Fatal(terms)
	}
	var buf [64]byte
	for i, v := range terms {
		binary.LittleEndian.PutUint16(buf[2*i:], v.hash)
	}
	if overlap(terms, buf[:]) != 1 || overlap(nil, buf[:]) != 0 {
		t.Fatal("bad lexical score")
	}
}

func TestHybridIndex(t *testing.T) {
	m, err := Decode(focusArchive(t, nil))
	if err != nil {
		t.Fatal(err)
	}
	var dst bytes.Buffer
	docs := func(yield func(string, error) bool) {
		for i := range 523 {
			if !yield([]string{"", "a", "a b", "b a", "1 b", "b"}[i%6], nil) {
				return
			}
		}
	}
	legacy, _ := syntheticOrder(t, 1)
	if _, err := legacy.WriteHybridIndex(&dst, docs); err == nil {
		t.Fatal("accepted missing frequency rows")
	}
	n, err := m.WriteHybridIndex(&dst, docs)
	if err != nil || n != 523 || dst.Len() != 523*256+76 {
		t.Fatal(n, err, dst.Len())
	}
	idx, err := m.OpenIndex(bytes.NewReader(dst.Bytes()), int64(dst.Len()))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := idx.Search("a", 101); err == nil {
		t.Fatal("unbounded shortlist")
	}
	for _, q := range []string{"", "a b", "b", "1 b", "a 1"} {
		x, terms := m.hybridEmbedding(q)
		if !slices.Equal(x, m.Embed(q)) {
			t.Fatal("embedding changed")
		}
		var all hits
		var scores []float64
		for i, row := 0, dst.Bytes()[indexHeaderSize:]; i < 523; i, row = i+1, row[256:] {
			all = append(all, Hit{int64(i), score3(x, row[:vectorBytes])})
			scores = append(scores, overlap(terms, row[vectorBytes:256]))
		}
		slices.SortFunc(all, rankHit)
		full := slices.Clone(all)
		for i, h := range full {
			full[i].Score += bonus * scores[h.Row]
		}
		slices.SortFunc(full, rankHit)
		for _, k := range []int{1, 10, 101, 550} {
			got, err := idx.SearchExact(q, k)
			if err != nil || !slices.Equal(got, full[:min(k, len(full))]) {
				t.Fatalf("full score mismatch for %q k=%d: %v", q, k, err)
			}
		}
		all = all[:shortlist]
		for i, h := range all {
			all[i].Score += .2 * scores[h.Row]
		}
		slices.SortFunc(all, rankHit)
		for _, k := range []int{1, 10, 100} {
			got, err := idx.Search(q, k)
			if err != nil || !slices.Equal(got, all[:k]) {
				t.Fatalf("%q k %d: %v", q, k, err)
			}
		}
	}
	for _, off := range []int{0, vectorBytes, vectorBytes + 2} {
		corrupt := slices.Clone(dst.Bytes())
		r := corrupt[indexHeaderSize:][:256]
		if off == 0 {
			r[0] = 4
		} else {
			binary.LittleEndian.PutUint16(r[off:], 2)
			binary.LittleEndian.PutUint16(r[off+2:], 1)
		}
		sum := sha256.Sum256(corrupt[:len(corrupt)-32])
		copy(corrupt[len(corrupt)-32:], sum[:])
		if _, err := m.OpenIndex(bytes.NewReader(corrupt), int64(len(corrupt))); err == nil {
			t.Fatal("accepted invalid row")
		}
	}
}

func TestHybridExactBeyondShortlist(t *testing.T) {
	m, err := Decode(focusArchive(t, nil))
	if err != nil {
		t.Fatal(err)
	}
	// All rows have identical vector codes. Only the last has a query tag.
	data := make([]byte, indexHeaderSize+257*256)
	m.hybridRow(data[len(data)-256:], "a")
	clear(data[len(data)-256 : len(data)-64])
	idx := &Index{model: m, src: bytes.NewReader(data), count: 257, hybrid: true}
	fast, err := idx.Search("a", 1)
	if err != nil || len(fast) != 1 || fast[0].Row != 0 {
		t.Fatal(fast, err)
	}
	full, err := idx.SearchExact("a", 1)
	if err != nil || len(full) != 1 || full[0].Row != 256 || full[0].Score != bonus {
		t.Fatal(full, err)
	}
	idx.src = bytes.NewReader(data[:len(data)-1])
	if _, err := idx.SearchExact("a", 1); err == nil {
		t.Fatal("accepted a truncated final row")
	}
}
