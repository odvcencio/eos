package routes

import (
	"math"
	"math/rand/v2"
	"testing"
)

// Compare both Go entry points with a scalar scan, including ties,
// unordered keys, changing biases and out-of-range launch dimensions.
func TestRanked(t *testing.T) {
	rng := rand.New(rand.NewPCG(39, 711))
	count := 0
	for _, soft := range []bool{false, true} {
		fn, pure := EosRouteSigmoid, PureGoEosRouteSigmoid
		if soft {
			fn, pure = EosRouteSoftmax, PureGoEosRouteSoftmax
		}
		for _, n := range []int{0, 1, 2, 3, 7, 15, 31, 32, 33, 63, 64, 65, 96, 127, 128, 129, 201, 255, 256, 257} {
			for _, k := range []int{0, 1, 2, 3, 4, 8, 16, 31, 32, 33} {
				x, bias := make([]float32, n), make([]float32, n)
				for c := 0; c < 8; c++ {
					scale := []float32{0, 1, -1, 1.337}[c%4]
					mx := float32(math.Inf(-1))
					for i := range n {
						x[i] = float32(rng.IntN(33)-16) / 8
						bias[i] = float32(rng.IntN(9)-4) / 8
						switch c {
						case 1:
							x[i], bias[i] = 0, 0
						case 2:
							if i < 32 {
								bias[i] = -9
							}
						case 3:
							if i%11 == 0 {
								bias[i] = float32(math.NaN())
							}
						case 4:
							x[i] = float32(math.Inf(-1))
							bias[i] = 0
						case 5:
							if i == 1 {
								x[i] = float32(math.Inf(1))
							}
						case 6:
							if i%5 == 0 {
								x[i] = float32(math.NaN())
							}
						case 7:
							bias[i] = 0
						}
						if x[i] > mx {
							mx = x[i]
						}
					}
					ids, w := make([]uint32, k+1), make([]float32, k+1)
					for i := range ids {
						ids[i] = ^uint32(0)
						w[i] = -77
					}
					if n <= 256 && k <= 32 && k <= n {
						keys, scores := make([]float32, n), make([]float32, n)
						for i, x := range x {
							if soft {
								scores[i] = float32(math.Exp(float64(x - mx)))
							} else {
								scores[i] = 1 / (1 + float32(math.Exp(-float64(x))))
							}
							keys[i] = scores[i] + bias[i]
						}
						seen := make([]bool, n)
						var sum float32
						for j := range k {
							best := -1
							for i, v := range keys {
								if !seen[i] && (best < 0 || v > keys[best]) {
									best = i
								}
							}
							seen[best] = true
							ids[j], w[j] = uint32(best), scores[best]
							sum += w[j]
						}
						for i := range k {
							w[i] = w[i] / (sum + 1e-20) * scale
						}
					}
					for _, run := range []func([]float32, []float32, []uint32, []float32, float32){fn, pure} {
						got, v := make([]uint32, k+1), make([]float32, k+1)
						for i := range got {
							got[i] = ^uint32(0)
							v[i] = -77
						}
						run(x, bias, got[:k], v[:k], scale)
						for i, id := range got {
							a, b := float64(v[i]), float64(w[i])
							if id != ids[i] || math.IsNaN(a) != math.IsNaN(b) || math.Abs(a-b) > 1e-6 {
								t.Fatalf("n%d k%d c%d soft=%t at %d got %d/%v want %d/%v", n, k, c, soft, i, id, a, ids[i], b)
							}
						}
					}
					count++
				}
			}
		}
	}
	t.Log("cases", count)
}
