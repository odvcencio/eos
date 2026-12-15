package cuda

import (
	"math"
	"testing"
)

func bertTokenGrid(rows, hidden, bits int) []float32 {
	out := make([]float32, rows*hidden)
	levels := (1 << (bits - 1)) - 1
	for r := 1; r < rows; r++ {
		scale := float32(r) / 1131
		for i := 0; i < hidden; i++ {
			q := (i*37+r*7)%(2*levels+1) - levels
			if i == 0 {
				q = levels
			}
			out[r*hidden+i] = float32(q) * scale
		}
	}
	return out
}

func TestBERTTokenTableExact(t *testing.T) {
	for _, bits := range []int{4, 8} {
		const rows, hidden = 513, 384
		input := bertTokenGrid(rows, hidden, bits)
		words, gotBits := packBERTTokenTable(input, hidden)
		codes := len(input) * bits / 32
		if gotBits != bits || len(words) != codes+rows {
			t.Fatalf("Q%d: got %d bits, %d words", bits, gotBits, len(words))
		}
		for i, want := range input {
			scale := math.Float32frombits(uint32(words[codes+i/hidden]))
			// Sign extend from the low-to-high packed representation.
			shift := 32 - bits - i*bits%32
			code := (words[i*bits/32] << shift) >> (32 - bits)
			got := float32(code) * scale
			if math.Float32bits(got) != math.Float32bits(want) {
				t.Fatalf("Q%d element %d: got %v, want %v", bits, i, got, want)
			}
		}
	}
}

func TestBERTTokenTableRejectsInexact(t *testing.T) {
	for _, value := range []float32{math.Nextafter32(1, 0), float32(math.NaN()), float32(math.Inf(1)), math.Float32frombits(1 << 31)} {
		input := bertTokenGrid(5, 16, 8)
		input[len(input)-1] = value
		if words, bits := packBERTTokenTable(input, 16); words != nil || bits != 32 {
			t.Fatalf("accepted off-grid value %x as %d bits", math.Float32bits(value), bits)
		}
	}
	for _, hidden := range []int{-1, 0, 7, 16} {
		if words, bits := packBERTTokenTable(make([]float32, 23), hidden); words != nil || bits != 32 {
			t.Fatalf("accepted width %d", hidden)
		}
	}
}
