//go:build darwin && cgo

package metal

import (
	"math"
	"os"
	"testing"
)

func TestMistralCacheRows(t *testing.T) {
	for _, tc := range []struct{ rows, need, capacity, want int }{
		{0, 1, 4, 4},
		{0, 1, 262144, 128},
		{128, 128, 262144, 128},
		{128, 129, 262144, 192},
		{192, 193, 205, 205},
		{205, 1, 205, 205},
	} {
		if got := mistralCacheRows(tc.rows, tc.need, tc.capacity); got != tc.want {
			t.Errorf("mistralCacheRows(%d, %d, %d) = %d, want %d", tc.rows, tc.need, tc.capacity, got, tc.want)
		}
	}
}

func TestMistralCacheGrowthGPUOptIn(t *testing.T) {
	if os.Getenv("EOS_MISTRAL_GPU_TEST") != "1" {
		t.Skip("set EOS_MISTRAL_GPU_TEST=1 to run Metal cache growth tests")
	}
	p, err := NewMistralProjector(0)
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()

	const capacity = 205
	for layer, name := range []string{"MQA", "MLA"} {
		t.Run(name, func(t *testing.T) {
			extra := layer
			// The first key scores one and the rest score zero. This detects
			// missing keys as well as missing values after a resize.
			call := func(pos int, value float32, selected []int) ([]float32, error) {
				score := float32(0)
				if pos == 0 {
					score = 1
				}
				q, k, v := []float32{1, 0}, []float32{score, 0}, []float32{value, -value}
				if extra != 0 {
					q, k, v = []float32{0, 0, 1}, []float32{value, -value, score}, nil
				}
				return p.Attention(layer, pos, capacity, 1, 2, extra, 1, q, k, v, selected)
			}
			check := func(pos int, value float32, selected []int, want float64) {
				t.Helper()
				got, err := call(pos, value, selected)
				if err != nil {
					t.Fatalf("position %d: %v", pos, err)
				}
				if len(got) != 2 || math.Abs(float64(got[0])-want) > 2e-4 || math.Abs(float64(got[1])+want) > 2e-4 {
					t.Fatalf("position %d: got %v, want [%g %g]", pos, got, want, -want)
				}
			}
			for pos := 0; pos < capacity; pos++ {
				if pos == 128 {
					if _, err := call(pos+1, 0, nil); err == nil {
						t.Fatal("accepted a gap at the resize boundary")
					}
					check(pos, 129, []int{0, 127, 128}, (math.E+128+129)/(math.E+2))
				} else {
					sum := float64((pos+1)*(pos+2)/2) - 1 + math.E
					check(pos, float32(pos+1), nil, sum/(float64(pos)+math.E))
				}
				wantRows := 128
				if pos >= 192 {
					wantRows = capacity
				} else if pos >= 128 {
					wantRows = 192
				}
				if rows := p.state.layers[layer].cacheRows; rows != wantRows {
					t.Fatalf("position %d: allocated %d rows, want %d", pos, rows, wantRows)
				}
			}
			if _, err := call(capacity, 0, nil); err == nil {
				t.Fatal("accepted a position beyond the cache capacity")
			}
			check(2, 10, nil, (math.E+2+10)/(math.E+2))
			if _, err := call(4, 0, nil); err == nil {
				t.Fatal("accepted a stale prefix after rewind")
			}
			check(3, 20, nil, (math.E+2+10+20)/(math.E+3))
			check(0, 42, nil, 42)
			check(1, 5, nil, (42*math.E+5)/(math.E+1))
		})
	}
}
