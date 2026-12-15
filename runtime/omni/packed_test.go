package omni

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

// Scalar definitions from the first release, retained for bitwise checks.
func scalarWeightedRow(dst *[512]float64, row, prev, prev2 *signRow, weight, phase, role, near, skip float64) {
	for k, current := range row {
		j, h := (k+7)&7, (k+6)&7
		half := row[(k+4)&7]
		rot := row[j]<<33 | row[h]>>31
		a := ^(current ^ (prev[j]<<49 | prev[h]>>15))
		b := ^(current ^ (prev2[j]<<49 | prev2[h]>>15))
		q := phase
		if k < 4 {
			q = -q
		}
		out := dst[k*64:][:64]
		for d := range out {
			out[d] += weight*sign(current) + q*sign(half) + role*sign(rot) + near*sign(a) + skip*sign(b)
			current >>= 1
			half >>= 1
			rot >>= 1
			a >>= 1
			b >>= 1
		}
	}
}

func scalarScore4(q []float32, row []byte) float64 {
	var dot float64
	var norm int
	for i, v := range row {
		a, b := int(int8(v<<4)>>4), int(int8(v)>>4)
		dot += float64(q[2*i])*float64(a) + float64(q[2*i+1])*float64(b)
		norm += a*a + b*b
	}
	if norm == 0 {
		return 0
	}
	return max(-1, min(1, dot/math.Sqrt(float64(norm))))
}

func TestPackedEquivalence(t *testing.T) {
	rng := rand.New(rand.NewPCG(9123, 1441))
	var got, want [512]float64
	var rows [3]signRow
	for n := range 257 {
		for r := range rows {
			for i := range rows[r] {
				rows[r][i] = rng.Uint64()
			}
		}
		a, b, c, d, e := rng.NormFloat64(), rng.NormFloat64(), rng.NormFloat64(), rng.NormFloat64(), rng.NormFloat64()
		if n%7 == 0 {
			b, c, d, e = 0, 0, 0, 0
		}
		weightedRow(&got, &rows[0], &rows[1], &rows[2], a, b, c, d, e)
		scalarWeightedRow(&want, &rows[0], &rows[1], &rows[2], a, b, c, d, e)
		for k := range want {
			if math.Float64bits(got[k]) != math.Float64bits(want[k]) {
				t.Fatalf("step %d dim %d: %v != %v", n, k, got[k], want[k])
			}
		}
	}
	for _, width := range []int{8, 128, 256, 512, 768, 2048} {
		q, row := make([]float32, width), make([]byte, width/2)
		for n := range 257 {
			for i := range q {
				q[i] = float32(rng.NormFloat64()) / float32(width)
			}
			for i := range row {
				row[i] = byte(n + i)
			}
			if score4(q, row) != scalarScore4(q, row) {
				t.Fatalf("width %d offset %d", width, n)
			}
		}
	}
}

func TestCoherencePaths(t *testing.T) {
	rng := rand.New(rand.NewPCG(55, 34))
	m, _ := syntheticOrder(t, .75)
	for i := range m.packed {
		m.packed[i] = byte(rng.Uint64())
	}
	for i := range m.scales {
		m.scales[i] = float32(rng.IntN(2048)) / 8192
	}
	for _, size := range []int{2, 5, 12, 45, pairLimit - 1, pairLimit, pairLimit + 1, 317} {
		freq := map[int]int{}
		for i := range size {
			freq[i] = 1 + rng.IntN(9)
		}
		for _, copies := range []int{1, 550, 60000} {
			freq[1] = copies
			got, want := m.coherence(freq), map[int]float64{}
			m.denseCoherence(freq, want)
			for i := range freq {
				if math.Float64bits(got[i]) != math.Float64bits(want[i]) {
					t.Fatalf("size %d copies %d token %d: %g != %g", size, copies, i, got[i], want[i])
				}
			}
		}
	}
}

func BenchmarkWeightedRow(b *testing.B) {
	rng := rand.New(rand.NewPCG(12, 10))
	var rows [3]signRow
	for r := range rows {
		for k := range rows[r] {
			rows[r][k] = rng.Uint64()
		}
	}
	for _, which := range []string{"scalar", "packed"} {
		fn := weightedRow
		if which == "scalar" {
			fn = scalarWeightedRow
		}
		b.Run(which, func(b *testing.B) {
			var dst [512]float64
			for b.Loop() {
				fn(&dst, &rows[0], &rows[1], &rows[2], .94, .062, .712, .27, .837)
			}
		})
	}
}

func BenchmarkCoherence(b *testing.B) {
	rng := rand.New(rand.NewPCG(34, 11))
	m := &Model{packed: make([]byte, pairLimit*64), scales: make([]float32, pairLimit)}
	for i := range m.packed {
		m.packed[i] = byte(rng.Uint64())
	}
	for i := range m.scales {
		m.scales[i] = float32(1+rng.IntN(2000)) / 8192
	}
	for _, size := range []int{8, 32, 64, 96, pairLimit} {
		freq := map[int]int{}
		for i := range size {
			freq[i] = 1 + i%3
		}
		for _, method := range []string{"dense", "pair"} {
			b.Run(fmt.Sprintf("%d/%s", size, method), func(b *testing.B) {
				out := make(map[int]float64, size)
				for b.Loop() {
					if method == "dense" {
						m.denseCoherence(freq, out)
					} else if !m.pairCoherence(freq, out) {
						b.Fatal("unexpected fallback")
					}
				}
			})
		}
	}
}

func BenchmarkPackedScore(b *testing.B) {
	rng := rand.New(rand.NewPCG(34, 11))
	q := make([]float32, 512)
	for i := range q {
		q[i] = float32(rng.NormFloat64() / 23)
	}
	rows := make([][256]byte, 1024)
	for i := range rows {
		for j := range rows[i] {
			rows[i][j] = byte(rng.Uint64())
		}
	}
	for _, method := range []string{"scalar", "table"} {
		fn := score4
		if method == "scalar" {
			fn = scalarScore4
		}
		b.Run(method, func(b *testing.B) {
			pos := 0
			for b.Loop() {
				fn(q, rows[pos&1023][:])
				pos++
			}
		})
	}
}
