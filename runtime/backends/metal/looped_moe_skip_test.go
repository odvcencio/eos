package metal

import "testing"

func TestLoopedMetalSkipContract(t *testing.T) {
	// The mask contract reserves one bit for each physical layer below 64.
	mask := uint64(0)
	for _, layer := range []int{0, 3, 63, -1, 64} {
		if layer >= 0 && layer < 64 {
			mask |= uint64(1) << uint(layer)
		}
	}
	if want := uint64(1) | uint64(1)<<3 | uint64(1)<<63; mask != want {
		t.Fatalf("mask %#x, want %#x", mask, want)
	}
}
