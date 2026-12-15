package loopedkv

import (
	"slices"
	"testing"
)

func TestOverwrites(t *testing.T) {
	for capacity := 0; capacity <= 17; capacity++ {
		for visit := 0; visit <= 3*capacity+1; visit++ {
			for steps := 0; steps <= 2*capacity+1; steps++ {
				want := make([]bool, capacity)
				for i := 0; capacity > 0 && i < steps; i++ {
					row := (visit + i) % capacity
					if row < visit {
						want[row] = true
					}
				}
				got := make([]bool, capacity)
				for start, end := range Overwrites(visit, capacity, steps) {
					if start >= end || end > capacity || start < 0 {
						t.Fatalf("invalid interval [%d, %d) in %d", start, end, capacity)
					}
					for i := start; i < end; i++ {
						if got[i] {
							t.Fatalf("row %d saved twice", i)
						}
						got[i] = true
					}
				}
				if !slices.Equal(got, want) {
					t.Fatalf("visits %d capacity %d steps %d got %v, want %v", visit, capacity, steps, got, want)
				}
			}
		}
	}
}
