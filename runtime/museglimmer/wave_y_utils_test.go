package museglimmer

import (
	"math"
	"testing"
)

func TestDecodeUE4M3Subnormals(t *testing.T) {
	// IEEE/NVIDIA FP8 E4M3FN subnormals (e=0, m=1..7) must equal m * 2^-9 = m / 512.
	for m := 1; m <= 7; m++ {
		got := DecodeUE4M3(byte(m))
		want := float32(m) / 512.0
		if math.Abs(float64(got-want)) > 1e-9 {
			t.Fatalf("DecodeUE4M3(0x%02x)=%g want %g", m, got, want)
		}
		// Match DecodeFP8E4M3 bit-for-bit on positive subnormals.
		if got != DecodeFP8E4M3(byte(m)) {
			t.Fatalf("DecodeUE4M3(0x%02x)=%g != DecodeFP8E4M3=%g", m, got, DecodeFP8E4M3(byte(m)))
		}
	}
}

func TestRollingLookupIndex(t *testing.T) {
	seed := []int{10, 20, 30, 40, 50, 60, 70, 80, 90, 100}
	idx := NewRollingLookupIndex(seed)
	hist := []int{1, 2, 10, 20, 30, 40}
	got := idx.Draft(hist, 4)
	if len(got) != 4 || got[0] != 50 || got[1] != 60 || got[2] != 70 || got[3] != 80 {
		t.Fatalf("unexpected rolling lookup draft: %v", got)
	}
	// Long history path (>256) via lookupDraft.
	long := make([]int, 300)
	for i := range long {
		long[i] = i + 1000
	}
	copy(long[296:], long[50:54])
	d := lookupDraft(long, 3)
	if len(d) != 3 || d[0] != long[54] || d[1] != long[55] || d[2] != long[56] {
		t.Fatalf("unexpected long lookup draft: %v", d)
	}
}
