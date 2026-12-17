package eosruntime

import (
	"math"
	"testing"
)

func TestLoopedKVAttendFormatParity(t *testing.T) {
	for _, format := range []LoopedKVFormat{LoopedKVFP32, LoopedKVQ8, LoopedKVQ4} {
		t.Run(string(format), func(t *testing.T) {
			r := newLoopedKVRing(format, 4, 2, 1, 4)
			r.appendKV(0, []float32{1, -2, 3, 4}, []float32{4, 2, -1, 3})
			r.appendKV(1, []float32{-2, 1, 2, -3}, []float32{1, -4, 2, 1})
			q := []float32{.5, -1, 2, .25, 1, .5, -1, 2}
			sinks := []float32{-.2, .1}
			got := make([]float32, 8)
			r.attendRingKV(q, nil, sinks, 1, 0, nil, 0, 0, got)
			want := make([]float32, 8)
			group := r.heads / r.kvHeads
			for h := 0; h < r.heads; h++ {
				kh := h / group
				max := float64(sinks[h])
				scores := make([]float64, r.count)
				for ci := 0; ci < r.count; ci++ {
					idx := ci
					for j := 0; j < r.headDim; j++ {
						scores[ci] += float64(q[h*r.headDim+j]) * float64(r.kValue(idx, kh*r.headDim+j))
					}
					scores[ci] *= 1 / math.Sqrt(float64(r.headDim))
					if scores[ci] > max {
						max = scores[ci]
					}
				}
				denom := math.Exp(float64(sinks[h]) - max)
				for _, score := range scores {
					denom += math.Exp(score - max)
				}
				for ci, score := range scores {
					w := math.Exp(score-max) / denom
					for j := 0; j < r.headDim; j++ {
						want[h*r.headDim+j] += float32(w) * r.vValue(ci, kh*r.headDim+j)
					}
				}
			}
			for i := range got {
				if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
					t.Fatalf("index %d got %g want %g", i, got[i], want[i])
				}
			}
		})
	}
}
