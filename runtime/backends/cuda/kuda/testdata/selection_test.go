package selection

import (
	"math"
	"slices"
	"testing"
)

func TestFirstMaximum(t *testing.T) {
	for _, r := range []int{0, 1, 3, 8, 255} {
		for _, c := range []int{0, 1, 2, 3, 19, 255, 256, 257, 1025, 4201} {
			x := make([]float32, r*c)
			got := make([]uint32, r)
			want := make([]uint32, r)
			for i := range r {
				v := x[i*c : (i+1)*c]
				got[i] = 99
				for j := range v {
					v[j] = -float32((i+j*3)%11 + 1)
				}
				if c > 0 {
					switch i % 7 {
					case 1:
						for j := range v {
							v[j] = float32(math.Inf(-1))
						}
					case 2:
						v[c-1] = float32(math.Inf(1))
						v[0] = float32(math.NaN())
					case 3:
						v[c/2] = float32(math.NaN())
					case 4:
						v[c-1] = float32(math.Inf(1))
						v[c/3] = float32(math.Inf(1))
					case 5:
						v[c-1] = math.Float32frombits(1)
					case 6:
						v[c-1] = 0
						v[c/3] = math.Float32frombits(0x80000000)
					}
					for j, y := range v {
						if y > v[want[i]] {
							want[i] = uint32(j)
						}
					}
				}
			}
			EosArgmaxRows(x, got)
			if !slices.Equal(got, want) {
				t.Fatalf("rows %d cols %d got %v want %v", r, c, got, want)
			}
		}
	}
}
