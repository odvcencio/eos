//go:build linux && (amd64 || arm64)

package cuda

import (
	"slices"
	"testing"
	"unsafe"
)

// Simulate only the driver operations needed by the real checkpoint and
// close paths. Addresses are indices, never host pointer conversions.
func turnTestSession(t *testing.T, free uintptr) (*deltaNetDecodeSession, []byte) {
	t.Helper()
	mem := make([]byte, 256)
	next := uint64(128)
	r := &RoutedQ4{lib: 1, allocations: []uint64{8, 24, 40, 88}}
	r.stats.TotalDeviceBufferBytes = 16 + 8 + 48 + 16
	r.d = routedQ4Driver{
		push:    func(uintptr) int32 { return 0 },
		pop:     func(*uintptr) int32 { return 0 },
		memInfo: func(p, q *uintptr) int32 { *p, *q = free, 1<<30; return 0 },
		alloc:   func(p *uint64, n uintptr) int32 { *p = next; next += uint64(n); return 0 },
		free:    func(uint64) int32 { return 0 },
		upload: func(dst uint64, src unsafe.Pointer, n uintptr) int32 {
			copy(mem[dst:], unsafe.Slice((*byte)(src), n))
			return 0
		},
		download: func(dst unsafe.Pointer, src uint64, n uintptr) int32 {
			copy(unsafe.Slice((*byte)(dst), n), mem[src:])
			return 0
		},
		copy: func(dst, src uint64, n uintptr) int32 {
			copy(mem[dst:], mem[src:src+uint64(n)])
			return 0
		},
	}
	m := &ResidentExperts{r: r, indexed: &residentIndexedAttention{idxBlock: 2, idxWidth: 1}}
	s := &deltaNetDecodeSession{
		model: m, allocation: 8, bytes: 16,
		routed: &residentRoutedDecodeState{allocation: 24, bytes: 8},
		indexed: &residentIndexedDecode{
			allocation: 40, bytes: 48, idxAlloc: 88, idxBytes: 16,
			kvRowBytes: 4, capacity: 6, idxSumBytes: 4,
			layers: []residentIndexedKV{{keys: 40, values: 64, idxKeys: 88, idxSum: 100, position: 4}},
		},
	}
	return s, mem
}

func TestRecurrentMoEResidentTurnIsolation(t *testing.T) {
	for _, tc := range []struct {
		name, option string
		free         uintptr
		device       bool
	}{
		{"host", "0", 1 << 30, false}, {"little headroom", "1", 256 << 20, false}, {"device", "1", 1 << 30, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("EOS_RECURRENT_MOE_DEVICE_TURNS", tc.option)
			s, mem := turnTestSession(t, tc.free)
			r := s.model.r
			fill := func(v byte) {
				for i := 8; i < 104; i++ {
					mem[i] = v
				}
				s.indexed.layers[0].position = 4
			}
			save := func(v byte) (func() error, func()) {
				t.Helper()
				fill(v)
				restore, release, err := s.CheckpointResidentTurn(2)
				if err != nil {
					t.Fatal(err)
				}
				return restore, release
			}
			check := func(restore func() error, v byte) {
				t.Helper()
				fill(99)
				s.indexed.layers[0].position = 3
				if err := restore(); err != nil {
					t.Fatal(err)
				}
				if s.indexed.layers[0].position != 4 {
					t.Fatal("lost indexed position")
				}
				for i := 8; i < 104; i++ {
					want := byte(99)
					if i < 32 || (i >= 48 && i < 56) || (i >= 72 && i < 80) || (i >= 90 && i < 92) || i >= 100 {
						want = v
					}
					if mem[i] != want {
						t.Fatalf("byte %d=%d want %d", i, mem[i], want)
					}
				}
			}
			fill(1)
			root, err := s.CheckpointResidentBranch(2)
			if err != nil {
				t.Fatal(err)
			}
			first, done := save(2)
			second, release := save(3)
			third, extra := save(4)
			check(second, 3)
			if second() == nil {
				t.Fatal("turn restored twice")
			}
			release()
			check(third, 4)
			extra()
			done()
			next, finish := save(5)
			done()
			if first() == nil {
				t.Fatal("released turn aliased next owner")
			}
			check(next, 5)
			finish()
			check(root, 1)
			check(root, 1)
			deviceBytes := uint64(0)
			if tc.device {
				deviceBytes = 5 * 16
			}
			if r.stats.ResidentTurnDeviceBytes != deviceBytes || r.stats.ResidentTurnHostBytes != 7*16-deviceBytes {
				t.Fatalf("turn device=%d host=%d", r.stats.ResidentTurnDeviceBytes, r.stats.ResidentTurnHostBytes)
			}
			if tc.device && !slices.Equal(r.allocations, []uint64{8, 24, 40, 88, 128, 144}) {
				t.Fatal(r.allocations)
			}
			if err := s.Close(); err != nil {
				t.Fatal(err)
			}
			if len(r.allocations) != 0 || r.stats.TotalDeviceBufferBytes != 0 || root() == nil {
				t.Fatal("stale allocation after close")
			}
		})
	}
}

func TestRecurrentMoEResidentTurnCopyFailure(t *testing.T) {
	t.Setenv("EOS_RECURRENT_MOE_DEVICE_TURNS", "1")
	s, _ := turnTestSession(t, 1<<30)
	r := s.model.r
	orig := r.d.copy
	failure := func(uint64, uint64, uintptr) int32 { return 1 }
	r.d.copy = failure
	if _, _, err := s.CheckpointResidentTurn(2); err == nil || s.turnSlots[0].busy {
		t.Fatal("capture failure lost or slot leaked")
	}
	r.d.copy = orig
	restore, release, err := s.CheckpointResidentTurn(2)
	if err != nil {
		t.Fatal(err)
	}
	r.d.copy = failure
	if err := restore(); err == nil || !s.failed {
		t.Fatal("partial restore did not poison session")
	}
	release()
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestRecurrentMoEResidentRetryRewind(t *testing.T) {
	s, mem := turnTestSession(t, 0)
	r := s.model.r
	download := r.d.download
	copied := 0
	r.d.download = func(dst unsafe.Pointer, src uint64, n uintptr) int32 {
		copied += int(n)
		return download(dst, src, n)
	}
	mem[8], mem[24], mem[100] = 1, 2, 3
	restore, size, err := s.CheckpointResidentRetry(4)
	if err != nil {
		t.Fatal(err)
	}
	// DeltaNet, routed PLE and index sum. The immutable KV rows stay on GPU.
	if size != 16+8+4 || copied != size {
		t.Fatalf("retained=%d copied=%d", size, copied)
	}
	for i := 0; i < 3; i++ {
		mem[8], mem[24], mem[100] = 9, 9, 9
		s.indexed.layers[0].position = 6
		if err := restore(); err != nil {
			t.Fatal(err)
		}
		if copied != size || s.indexed.layers[0].position != 4 || mem[8] != 1 || mem[24] != 2 || mem[100] != 3 {
			t.Fatalf("retry %d recopied or failed to restore the prompt", i)
		}
	}
	once, err := s.CheckpointResidentPrompt()
	if err != nil {
		t.Fatal(err)
	}
	if once() != nil || once() == nil {
		t.Fatal("ordinary prompt checkpoint must remain single-use")
	}
	old := s.indexed.allocation
	s.indexed.allocation = 128
	mem[8] = 7
	if restore() == nil || mem[8] != 7 {
		t.Fatal("stale restore wrote into a reallocated session")
	}
	s.indexed.allocation = old
	if err := s.Close(); err != nil || restore() == nil {
		t.Fatalf("retry restore survived session close: %v", err)
	}
}
