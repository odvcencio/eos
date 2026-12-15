package eosruntime

import (
	"cmp"
	"math"
	"math/rand"
	"slices"
	"testing"

	"m31labs.dev/eos/runtime/backend"
)

func TestTopLogitsMatchesFullSort(t *testing.T) {
	rng := rand.New(rand.NewSource(31))
	for _, n := range []int{1, 8, 65, 512, 151936} {
		logits := make([]float32, n)
		ids := make([]int, n)
		for i := range logits {
			logits[i] = float32(rng.Intn(64) - 32)
			ids[i] = i
		}
		if n > 8 {
			logits[0] = float32(math.Inf(-1))
		}
		slices.SortStableFunc(ids, func(a, b int) int {
			if logits[a] > logits[b] {
				return -1
			}
			if logits[a] < logits[b] {
				return 1
			}
			return 0
		})
		hi := float64(logits[ids[0]])
		var sum float64
		for _, v := range logits {
			if d := float64(v) - hi; d > -24 {
				sum += math.Exp(d)
			}
		}
		for _, k := range []int{1, 3, 8, 40, 64, n + 1} {
			got := extractLoopedTopKFromLogits(logits, k)
			if len(got.IDs) != min(k, n) || got.MaxLogit != float32(hi) || got.LogZ != float32(hi+math.Log(sum)) {
				t.Fatalf("n=%d k=%d: wrong shape or normalization", n, k)
			}
			for i, id := range got.IDs {
				if int(id) != ids[i] || got.Logits[i] != logits[id] {
					t.Fatalf("n=%d k=%d rank=%d got %d want %d", n, k, i, id, ids[i])
				}
			}
		}
	}
}

func TestRecurrentIndexMatchesFullSort(t *testing.T) {
	const heads, width, block = 4, 16, 4
	rng := rand.New(rand.NewSource(26))
	for _, n := range []int{3, 17, 513, 16384} {
		q, k := make([]float32, heads*width), make([]float32, n*width)
		for _, x := range [][]float32{q, k} {
			for i := range x {
				x[i] = float32(rng.Intn(5) - 2)
			}
		}
		ids := make([]int, n)
		scores := make([]float32, n)
		for i := range ids {
			ids[i] = i
			for j := range heads {
				scores[i] += max(0, backend.DotF32(q[j*width:][:width], k[i*width:][:width]))
			}
		}
		slices.SortStableFunc(ids, func(a, b int) int { return int(scores[b] - scores[a]) })
		for _, top := range []int{1, min(n, 512)} {
			for tail := range block {
				want := make([]int, 0, top*block+tail)
				for _, id := range ids[:top] {
					for j := range block {
						want = append(want, id*block+j)
					}
				}
				for j := range tail {
					want = append(want, n*block+j)
				}
				slices.Sort(want)
				got := recurrentMoESelectBlocks(q, k, heads, width, block, top, n*block+tail)
				if !slices.Equal(got, want) {
					t.Fatalf("%d blocks, top=%d tail=%d: wrong positions", n, top, tail)
				}
			}
		}
	}
}

func TestBiasedRouterMatchesFullSort(t *testing.T) {
	rng := rand.New(rand.NewSource(17))
	for _, size := range []int{8, 256, 257} {
		logits := make([]float32, size)
		bias := make([]float32, size)
		for i := range logits {
			logits[i] = float32(rng.Intn(8) - 4)
			bias[i] = float32(rng.Intn(5)-2) / 4
		}
		for _, mode := range []string{"sigmoid", "softmax"} {
			scores := make([]float64, size)
			ids := make([]int, size)
			hi := slices.Max(logits)
			for i, x := range logits {
				ids[i] = i
				if mode == "softmax" {
					scores[i] = math.Exp(float64(x - hi))
				} else {
					scores[i] = float64(sigmoid32(x))
				}
			}
			slices.SortStableFunc(ids, func(i, j int) int {
				return cmp.Compare(scores[j]+float64(bias[j]), scores[i]+float64(bias[i]))
			})
			for _, k := range []int{1, 8, size} {
				got, err := biasedTopKRoute(logits, bias, k, mode, 1.5)
				if err != nil || len(got) != k {
					t.Fatalf("router returned %d routes, want %d: %v", len(got), k, err)
				}
				var total float64
				for _, id := range ids[:k] {
					total += scores[id]
				}
				for i, id := range ids[:k] {
					want := float32(scores[id] / (total + 1e-20) * 1.5)
					if got[i].Expert != id || got[i].Weight != want {
						t.Fatalf("%s n=%d k=%d rank=%d got %+v want expert %d weight %g", mode, size, k, i, got[i], id, want)
					}
				}
			}
		}
	}
}
