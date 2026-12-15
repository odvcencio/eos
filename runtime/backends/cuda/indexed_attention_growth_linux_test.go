//go:build linux && (amd64 || arm64)

package cuda

import (
	"fmt"
	"testing"
)

func TestEnsureIdxScoresForPrefillGrowthReclaimsOldScratch(t *testing.T) {
	const (
		oldAddr       uint64 = 0x1000_0000
		newAddr       uint64 = 0x2000_0000
		oldBytes             = 4 * 128 * 65536 // 32 MiB
		wantCapBlocks        = 131072
	)

	tests := []struct {
		name           string
		initialFreeMiB uintptr
		wantRows       int
		wantAllocMiB   uintptr
	}{
		{
			name:           "reclaimed scratch preserves fast width",
			initialFreeMiB: 34,
			wantRows:       128,
			wantAllocMiB:   64,
		},
		{
			name:           "reclaimed scratch still insufficient for fast width",
			initialFreeMiB: 20,
			wantRows:       96,
			wantAllocMiB:   48,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			freeBytes := tc.initialFreeMiB << 20
			var events []string
			var fakeErr string

			r := &RoutedQ4{
				smMajor: 12,
				allocations: []uint64{
					oldAddr,
				},
				stats: RoutedQ4Stats{
					TotalDeviceBufferBytes: oldBytes,
				},
				d: routedQ4Driver{
					alloc: func(ptr *uint64, size uintptr) int32 {
						if len(events) == 0 || events[0] != "free" {
							fakeErr = "allocated before freeing old scratch"
						}
						events = append(events, fmt.Sprintf("alloc:%d", size))
						if size > freeBytes {
							fakeErr = fmt.Sprintf("allocation of %d bytes exceeds simulated free VRAM %d bytes", size, freeBytes)
							return 2 // CUDA_ERROR_OUT_OF_MEMORY
						}
						freeBytes -= size
						*ptr = newAddr
						return 0
					},
					free: func(addr uint64) int32 {
						events = append(events, "free")
						if addr != oldAddr {
							fakeErr = fmt.Sprintf("free called with %#x, want old scratch %#x", addr, oldAddr)
							return 1
						}
						freeBytes += oldBytes
						return 0
					},
					memInfo: func(free, total *uintptr) int32 {
						*free = freeBytes
						*total = 1 << 30
						return 0
					},
				},
			}

			a := &residentIndexedAttention{
				tokens:        1024,
				sparseIndexer: true,
				idxHeads:      4,
				idxWidth:      128,
				idxScores:     oldAddr,
				idxScoreRows:  128,
				idxScoreCap:   65536,
			}

			if err := a.ensureIdxScoresForPrefill(r, 65537, 1024); err != nil {
				t.Fatalf("ensureIdxScoresForPrefill returned error: %v (fake error: %q, events: %v)", err, fakeErr, events)
			}
			if fakeErr != "" {
				t.Fatalf("fake driver error: %s (events: %v)", fakeErr, events)
			}

			wantAllocBytes := tc.wantAllocMiB << 20
			wantEvents := []string{"free", fmt.Sprintf("alloc:%d", wantAllocBytes)}
			if len(events) != len(wantEvents) {
				t.Fatalf("driver events = %v, want %v", events, wantEvents)
			}
			for i := range wantEvents {
				if events[i] != wantEvents[i] {
					t.Fatalf("driver events = %v, want %v", events, wantEvents)
				}
			}

			if a.idxScores != newAddr {
				t.Errorf("idxScores = %#x, want new scratch %#x", a.idxScores, newAddr)
			}
			if a.idxScoreRows != tc.wantRows {
				t.Errorf("idxScoreRows = %d, want %d", a.idxScoreRows, tc.wantRows)
			}
			if a.idxScoreCap != wantCapBlocks {
				t.Errorf("idxScoreCap = %d, want %d", a.idxScoreCap, wantCapBlocks)
			}
			if len(r.allocations) != 1 || r.allocations[0] != newAddr {
				t.Errorf("allocations = %v, want only new scratch %#x", r.allocations, newAddr)
			}
			if got := uintptr(r.stats.TotalDeviceBufferBytes); got != wantAllocBytes {
				t.Errorf("TotalDeviceBufferBytes = %d, want %d", got, wantAllocBytes)
			}
		})
	}
}
