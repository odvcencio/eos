//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"slices"
	"testing"
	"unsafe"
)

func TestLoopedRestoreShortTail(t *testing.T) {
	r := &RoutedQ4{lib: 1}
	m := &ResidentExperts{r: r}
	ld := &residentLoopedDevice{model: m, hidden: 4, pos: 20, slots: []loopedSlotDev{{
		maxLen: 2, visit: 9, kvDim: 1, ringPos: []int32{19, 17}, posCache: 1024, kCache: 2048, vCache: 4096,
	}}}
	setLoopedDevice(m, ld)
	t.Cleanup(func() { setLoopedDevice(m, nil) })
	r.d.push = func(uintptr) int32 { return 0 }
	r.d.pop = func(*uintptr) int32 { return 0 }
	r.d.download = func(unsafe.Pointer, uint64, uintptr) int32 { return 0 }
	r.d.upload = func(uint64, unsafe.Pointer, uintptr) int32 { return 0 }
	// Visits 7 and 8 cross the wrap boundary. Saving a two-row ring
	// gives the same short tail as truncating to the last two rows.
	snap, err := m.SnapshotLoopedStateGPU()
	if err != nil {
		t.Fatal(err)
	}
	s := &ld.slots[0]
	s.maxLen = 4
	s.ringPos = []int32{40, 41, 42, 43}
	device := slices.Clone(s.ringPos)
	r.d.memset32 = func(ptr uint64, bits uint32, n uintptr) int32 {
		if ptr >= s.posCache && ptr < s.posCache+uint64(4*s.maxLen) {
			start := int(ptr-s.posCache) / 4
			for i := range int(n) {
				device[start+i] = int32(bits)
			}
		}
		return 0
	}
	if err := m.RestoreLoopedStateGPU(snap); err != nil {
		t.Fatal(err)
	}
	want := []int32{19, -1, -1, 17}
	if !slices.Equal(s.ringPos, want) || !slices.Equal(device, want) {
		t.Fatalf("restored positions host %v device %v, want %v", s.ringPos, device, want)
	}
}

func TestLoopedCUDARestoreShortTail(t *testing.T) {
	for _, format := range []string{"fp32", "q4"} {
		t.Run(format, func(t *testing.T) {
			small := newLoopedTestGPU(t, format, 3, 2)
			large := newLoopedTestGPU(t, format, 19, 2)
			for i := range 21 {
				for _, m := range []*ResidentExperts{small, large} {
					if _, err := m.DecodeGreedyLoopedTokenGPU(kudaValues(64, 20+i), 2); err != nil {
						t.Fatal(err)
					}
				}
			}
			snap, err := small.SnapshotLoopedStateGPU()
			if err != nil {
				t.Fatal(err)
			}
			if err := large.RestoreLoopedStateGPU(snap); err != nil {
				t.Fatal(err)
			}
			checkLoopedDevicePositions(t, large)
			for i, s := range large.loopedDevice().slots {
				valid := 0
				for _, p := range s.ringPos {
					if p >= 0 {
						valid++
					}
				}
				if valid != 3 {
					t.Fatalf("slot %d has %d positions after restoring a three-row tail", i, valid)
				}
			}
		})
	}
}
