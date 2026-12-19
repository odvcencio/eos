package omni

import (
	"bytes"
	"crypto/sha256"
	"errors"
	"io"
	"math"
	"slices"
	"testing"
)

func TestQ4Row(t *testing.T) {
	dst := bytes.Repeat([]byte{255}, 4)
	quantize4(dst, make([]float32, 8))
	if !bytes.Equal(dst, make([]byte, 4)) || score4(make([]float32, 8), dst) != 0 {
		t.Fatal(dst)
	}
	x := []float32{-7, 7, 1, -2, -3.5, 4.5, -1.5, 0}
	quantize4(dst, x)
	if !bytes.Equal(dst, []byte{0x79, 0xe1, 0x4c, 0x0e}) {
		t.Fatalf("packed %x", dst)
	}
	if got := score4([]float32{1, 0, 0, 0, 0, 0, 0, 0}, dst); math.Abs(got+7/math.Sqrt(139)) > 1e-12 {
		t.Fatal(got)
	}
	// One large coordinate makes max-absolute scaling round the rest to zero.
	uneven := make([]float32, 512)
	uneven[0] = 1
	uneven[1] = .05
	packed := make([]byte, 256)
	quantize4(packed, uneven)
	if packed[0] != 0x37 {
		t.Fatalf("clipped %x", packed[0])
	}
}

func TestIndexSearch(t *testing.T) {
	m, _ := syntheticOrder(t, 1)
	var dst bytes.Buffer
	const count = 607
	n, err := m.WriteIndex(&dst, func(yield func(string, error) bool) {
		for i := 0; i < count; i++ {
			if !yield([]string{"", "a", "as", "b a", "a b", "a b"}[i%6], nil) {
				return
			}
		}
	})
	if err != nil || n != count || dst.Len() != count*256+76 {
		t.Fatal(n, dst.Len(), err)
	}
	idx, err := m.OpenIndex(bytes.NewReader(dst.Bytes()), int64(dst.Len()))
	if err != nil {
		t.Fatal(err)
	}
	all, err := idx.Search("a b", count+1)
	if err != nil || len(all) != count || all[0].Row != 4 || all[1].Row != 5 || all[0].Score < .97 || !slices.IsSortedFunc(all, rankHit) {
		t.Fatal(err, all[:min(2, len(all))])
	}
	for _, k := range []int{1, 2, 5, 201, 255, 310, count} {
		top, err := idx.Search("a b", k)
		if err != nil || !slices.Equal(top, all[:k]) {
			t.Fatal(k, err)
		}
	}
	if zero, err := idx.Search("", 4); err != nil || !slices.Equal(zero, []Hit{{0, 0}, {1, 0}, {2, 0}, {3, 0}}) {
		t.Fatal(zero, err)
	}
	if _, err := idx.Search("", 0); err == nil {
		t.Fatal("accepted k=0")
	}
}

func TestIndexIntegrity(t *testing.T) {
	m, _ := syntheticOrder(t, 0)
	var dst bytes.Buffer
	write := func(yield func(string, error) bool) { yield("a", nil) }
	if _, err := m.WriteIndex(&dst, write); err != nil {
		t.Fatal(err)
	}
	src := dst.Bytes()
	reject := func(b []byte, size int64) {
		t.Helper()
		if _, err := m.OpenIndex(bytes.NewReader(b), size); err == nil {
			t.Fatal("accepted damaged index")
		}
	}
	size := int64(len(src))
	reject(src, size-1)
	reject(src, -1)
	reject(src[:len(src)-1], size)
	m.fingerprint[0]++
	reject(src, size)
	m.fingerprint[0]--
	for _, pos := range []int{0, 8, indexHeaderSize, len(src) - 1} {
		b := bytes.Clone(src)
		b[pos] ^= 1
		reject(b, size)
	}
	for _, c := range []byte{0x08, 0x80} {
		b := bytes.Clone(src)
		b[indexHeaderSize] = c
		sum := sha256.Sum256(b[:len(b)-32])
		copy(b[len(b)-32:], sum[:])
		reject(b, size)
	}
	if _, err := m.WriteIndex(io.Discard, func(yield func(string, error) bool) { yield("", io.ErrUnexpectedEOF) }); !errors.Is(err, io.ErrUnexpectedEOF) {
		t.Fatal(err)
	}
	if _, err := m.WriteIndex(io.Discard, nil); err == nil {
		t.Fatal("accepted nil input")
	}
	dst.Reset()
	if _, err := m.WriteIndex(&dst, func(func(string, error) bool) {}); err != nil {
		t.Fatal(err)
	}
	idx, err := m.OpenIndex(bytes.NewReader(dst.Bytes()), int64(dst.Len()))
	if err != nil {
		t.Fatal(err)
	}
	rows, err := idx.Search("a", 1)
	if err != nil || len(rows) != 0 || rows == nil {
		t.Fatal(rows, err)
	}
}

func BenchmarkIndexScanQ4(b *testing.B) {
	m := &Model{width: 512, bits: 1, vocab: map[string]int{"a": 5}, scales: make([]float32, 8192), packed: make([]byte, 8192*64)}
	m.scales[5] = 1
	data := make([]byte, indexHeaderSize+4096*256)
	for i := range data {
		data[i] = byte(i*79+i/17) & 0x77
	}
	idx := &Index{model: m, src: bytes.NewReader(data), count: 4096}
	b.ReportAllocs()
	for b.Loop() {
		if hits, err := idx.Search("a", 10); err != nil || len(hits) != 10 {
			b.Fatal(err)
		}
	}
}
