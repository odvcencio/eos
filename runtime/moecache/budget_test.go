package moecache

import (
	"math"
	"testing"
)

func TestUniformSlots(t *testing.T) {
	// One down-only spill, a resident layer, and one full spill.
	layers := []uint64{32, 0, 96}
	for _, tc := range []struct {
		budget uint64
		want   int
	}{
		{39, 0}, {40 + 2*144 - 1, 0}, {40 + 2*144, 2}, {40 + 4*144 - 1, 3}, {math.MaxUint64, 5},
	} {
		n, err := UniformSlots(tc.budget, 40, 8, layers, 2, 5)
		if n != tc.want || (err != nil) != (tc.want == 0) {
			t.Errorf("budget %d: got %d, %v; want %d", tc.budget, n, err, tc.want)
		}
	}
	for _, bad := range [][]uint64{nil, {0}, {math.MaxUint64}, {math.MaxUint64 - 8, 1}} {
		if _, err := UniformSlots(math.MaxUint64, 0, 8, bad, 1, 5); err == nil {
			t.Errorf("accepted %v", bad)
		}
	}
	if _, err := UniformSlots(1000, 0, 8, layers, 0, 4); err == nil {
		t.Fatal("accepted zero minimum")
	}
	if _, err := UniformSlots(1000, 0, 8, layers, 5, 4); err == nil {
		t.Fatal("accepted reversed range")
	}
}
