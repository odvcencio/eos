package transpose

import (
	"slices"
	"testing"
)

func TestQ4Transpose(t *testing.T) {
	// Include words and scale groups that straddle the output boundary.
	// Small binary fractions keep every partial sum exactly representable.
	for _, n := range []int{0, 1, 7, 8, 31, 63, 64, 65, 128, 255, 256, 264} {
		for _, k := range []int{0, 1, 8, 9, 63, 129, 1025} {
			words := make([]uint32, (n*k+7)/8)
			scales := make([]float32, (n*k+63)/64)
			var state uint32 = 37
			for i := range words {
				state = 1664525*state + 1013904223
				words[i] = state
			}
			for i := range scales {
				scales[i] = float32(i%7+1) / 16
			}
			x := make([]float32, k)
			want := make([]float32, n+1)
			got := make([]float32, n+1)
			for i := range got {
				got[i] = 123
			}
			want[n] = 123
			for j := range x {
				x[j] = float32((j*13+3)%17-8) / 32
				for i := range n {
					idx := j*n + i
					q := int(words[idx/8]>>uint(4*(idx%8))&15) - 8
					want[i] += float32(q) * scales[idx/64] * x[j]
				}
			}
			EosQ4Transpose(words, scales, x, got[:n])
			if !slices.Equal(got, want) {
				t.Fatalf("incorrect Q4 transpose for %d by %d", n, k)
			}
		}
	}
}
