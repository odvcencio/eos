package affine8

import (
	"math"
	"math/rand"
	"testing"
)

func TestApply(t *testing.T) {
	rng := rand.New(rand.NewSource(73))
	vec := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = rng.Float32()*2 - 1
		}
		return v
	}
	for _, rows := range []int{0, 1, 3, 4, 5, 32, 97, 384} {
		for _, cols := range []int{0, 1, 7, 21, 32, 48, 96, 128, 384} {
			w, b, x, y := vec(rows*cols), vec(rows), vec(8*cols), vec(rows*8)
			Apply(y, w, b, x)
			for r := range rows {
				for lane := range 8 {
					want := b[r]
					for k := range cols {
						want += w[r*cols+k] * x[k*8+lane]
					}
					if math.Float32bits(y[r*8+lane]) != math.Float32bits(want) {
						t.Fatalf("%dx%d row %d lane %d got %v, want %v", rows, cols, r, lane, y[r*8+lane], want)
					}
				}
			}
		}
	}
}

func TestApplyReLU(t *testing.T) {
	bias := []float32{float32(math.NaN()), math.Float32frombits(1 << 31), -1, 1, 0}
	weights := []float32{0, 0, 1, 2, -1}
	x := []float32{1, 0, -4, 3, 4, -5, 7, -1}
	got := make([]float32, 8*len(bias))
	ApplyReLU(got, weights, bias, x)
	for i, v := range got {
		want := bias[i/8] + weights[i/8]*x[i%8]
		if !(want > 0) {
			want = 0
		}
		if math.Float32bits(want) != math.Float32bits(v) {
			t.Fatalf("got %v want %v at %d", v, want, i)
		}
	}
}
