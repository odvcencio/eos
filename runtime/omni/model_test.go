package omni

import (
	"math"
	"slices"
	"strings"
	"testing"
)

func TestWordPieceProfile(t *testing.T) {
	m := &Model{vocab: map[string]int{"cafe": 5, "run": 6, "##s": 7, "!": 8, "東": 9, "#": 10}}
	cases := []struct {
		text string
		want []int
	}{
		{"", nil}, {"\n CAFÉ Cafe\u0301 runs!", []int{5, 5, 6, 7, 8}},
		{"東RUn東", []int{9, 6, 9}}, {"runsx", []int{1}},
		{"[PAD][UNK][CLS]Cafe[SEP][MASK]", []int{0, 1, 2, 5, 3, 4}},
		{"ru\x00n#cafe", []int{6, 10, 5}}, {"run" + strings.Repeat("s", 98), []int{1}},
	}
	for _, tc := range cases {
		if got := m.Tokenize(tc.text); !slices.Equal(got, tc.want) {
			t.Errorf("Tokenize(%q)=%v want %v", tc.text, got, tc.want)
		}
	}
}

func TestBitPlanes(t *testing.T) {
	for bits := 1; bits <= 3; bits++ {
		// Codes 0..7 truncated to bits. Each byte is a separate bit plane.
		packed := make([]byte, 7*bits*2)
		for k, b := range []byte{0xaa, 0xcc, 0xf0}[:bits] {
			packed[5*bits*2+k*2] = b
			packed[5*bits*2+k*2+1] = ^b
		}
		model := &Model{width: 16, bits: bits, vocab: map[string]int{"a": 5, "b": 6}, scales: []float32{0, 0, 0, 0, 0, .5, 1}, packed: packed}
		got := model.Embed("a a b")
		expected := make([]float64, 16)
		maxLevel := (1 << bits) - 1
		norm := 0.
		for i := range expected {
			x := i % 8
			if i >= 8 {
				x = 7 - x
			}
			expected[i] = float64(2*(x&maxLevel) - 2*maxLevel)
			norm += expected[i] * expected[i]
		}
		for i, v := range got {
			if math.Abs(float64(v)-expected[i]/math.Sqrt(norm)) > 1e-6 {
				t.Fatalf("bits %d column %d got %v", bits, i, got)
			}
		}
		for _, text := range []string{"", "unknown"} {
			if !slices.Equal(model.Embed(text), make([]float32, 16)) {
				t.Errorf("expected zeros for %q", text)
			}
		}
	}
}
