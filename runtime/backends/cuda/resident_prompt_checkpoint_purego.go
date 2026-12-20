//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"os"
	"slices"
	"unsafe"
)

// One slot per member of a shared root. Only the recurring DeltaNet
// allocation is large enough to keep. KV tails vary with each question.
type residentTurnSlot struct {
	busy   bool
	host   []byte
	device uint64
}

// Each turn owns a fresh lease. Releasing it invalidates every saved
// restore function even if the next turn reuses the very same slot.
type residentTurn struct{ slot *residentTurnSlot }

// Called with r.mu held and the session's CUDA context current.
func (s *deltaNetDecodeSession) acquireTurn() (*residentTurnSlot, error) {
	r := s.model.r
	for i := range s.turnSlots {
		v := &s.turnSlots[i]
		if v.busy {
			continue
		}
		if v.device == 0 && v.host == nil {
			if os.Getenv("EOS_RECURRENT_MOE_DEVICE_TURNS") == "1" && r.d.memInfo != nil {
				var free, total uintptr
				if err := routedCUDAError("query turn headroom", r.d.memInfo(&free, &total)); err != nil {
					return nil, err
				}
				if free >= uintptr(s.bytes)+(256<<20) {
					var ptr uint64
					if err := r.allocate(&ptr, s.bytes, true); err != nil {
						return nil, err
					}
					v.device = ptr
				}
			}
			if v.device == 0 {
				v.host = make([]byte, s.bytes)
			}
		}
		v.busy = true
		return v, nil
	}
	// Additional users cannot alias either suspended member.
	return &residentTurnSlot{busy: true, host: make([]byte, s.bytes)}, nil
}

// CheckpointResidentTurn saves one suspended turn. The caller must
// release the lease on both restoration and cancellation.
func (s *deltaNetDecodeSession) CheckpointResidentTurn(prefix int) (func() error, func(), error) {
	turn := &residentTurn{}
	restore, _, err := s.checkpointResident(prefix, true, turn)
	release := func() {
		r := s.model.r
		r.mu.Lock()
		defer r.mu.Unlock()
		if turn.slot != nil {
			turn.slot.busy = false
			turn.slot = nil
		}
	}
	if err != nil {
		release()
		return nil, nil, err
	}
	return restore, release, nil
}

// CheckpointResidentBranch saves mutable state and rows appended after
// the immutable prefix. The same session can restore a branch repeatedly.
func (s *deltaNetDecodeSession) CheckpointResidentBranch(prefix int) (func() error, error) {
	restore, _, err := s.checkpointResident(prefix, true, nil)
	return restore, err
}

// CheckpointResidentRetry saves a reusable branch rooted at the end of the
// prompt. The immutable KV prefix stays on device. Report the size of the
// host buffers so the serial cache can decide whether to retain the restore.
func (s *deltaNetDecodeSession) CheckpointResidentRetry(position int) (func() error, int, error) {
	return s.checkpointResident(position, true, nil)
}

// CheckpointResidentPrompt captures the mutable state of one exclusive
// session. The caller may only append to it until restore. Completed KV
// rows and index blocks stay in place, while the partial block sum, PLE
// history and DeltaNet state are saved on the host independently of context length.
func (s *deltaNetDecodeSession) CheckpointResidentPrompt() (func() error, error) {
	restore, _, err := s.checkpointResident(-1, false, nil)
	return restore, err
}

func (s *deltaNetDecodeSession) checkpointResident(prefix int, reusable bool, turn *residentTurn) (func() error, int, error) {
	r := s.model.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 || s.failed || s.allocation == 0 || s.indexed == nil || s.routed == nil || s.mtp != nil {
		return nil, 0, fmt.Errorf("cannot checkpoint inactive or MTP RecurrentMoE CUDA session")
	}
	if reusable && prefix < 0 {
		return nil, 0, fmt.Errorf("invalid CUDA branch checkpoint prefix %d", prefix)
	}
	type region struct {
		addr uint64
		buf  []byte
	}
	var regions []region
	hostBytes := 0
	add := func(addr uint64, n int) {
		if n > 0 && addr != 0 {
			regions = append(regions, region{addr, make([]byte, n)})
			hostBytes += n
		}
	}
	idx, route := s.indexed, s.routed
	alloc, ple, kv, keys := s.allocation, route.allocation, idx.allocation, idx.idxAlloc
	adapter := s.adapter
	df := s.dflash
	var dfPos, dfPendingStart, dfPendingCount int
	if df != nil {
		dfPos, dfPendingStart, dfPendingCount = df.pos, df.pendingStart, df.pendingCount
	}
	layers := slices.Clone(idx.layers)

	if reusable {
		a := s.model.indexed
		rowBytes := idx.kvRowBytes
		for _, l := range layers {
			if l.keys == 0 {
				continue
			} // DeltaNet layers have no KV plane.
			if prefix > l.position || l.position > idx.capacity || rowBytes <= 0 || l.values == 0 {
				return nil, 0, fmt.Errorf("invalid CUDA branch KV range [%d,%d) of %d", prefix, l.position, idx.capacity)
			}
			offset, size := uint64(prefix*rowBytes), (l.position-prefix)*rowBytes
			add(l.keys+offset, size)
			add(l.values+offset, size)
			if l.idxKeys != 0 {
				if a == nil || a.idxBlock <= 0 || a.idxWidth <= 0 {
					return nil, 0, fmt.Errorf("invalid CUDA branch index geometry")
				}
				start, end := prefix/a.idxBlock, l.position/a.idxBlock
				// Index keys use FP16. A partial shared block is completed
				// independently by each branch, so include it in the tail.
				add(l.idxKeys+uint64(start*a.idxWidth*2), (end-start)*a.idxWidth*2)
			}
		}
	}

	if turn == nil {
		add(alloc, s.bytes)
	}
	add(ple, route.bytes)
	if df != nil {
		add(df.kvBuf, df.totalBytes)
	}
	for _, l := range layers {
		add(l.idxSum, idx.idxSumBytes)
	}
	transfer := func(restore bool) error {
		return r.withContext(func() error {
			if err := s.syncPingPongToPrimary(); err != nil {
				return err
			}
			if turn != nil {
				if !restore {
					slot, err := s.acquireTurn()
					if err != nil {
						return err
					}
					turn.slot = slot
					if slot.device == 0 {
						regions = append(regions, region{alloc, slot.host})
					}
				}
				if ptr := turn.slot.device; ptr != 0 {
					dst, src := ptr, alloc
					if restore {
						dst, src = src, dst
					}
					if err := routedCUDAError("copy turn DeltaNet state", r.d.copy(dst, src, uintptr(s.bytes))); err != nil {
						return err
					}
					r.stats.ResidentTurnDeviceBytes += uint64(s.bytes)
				}
			}
			for _, v := range regions {
				ptr, n := unsafe.Pointer(unsafe.SliceData(v.buf)), uintptr(len(v.buf))
				if restore {
					if err := routedCUDAError("restore prompt H2D", r.d.upload(v.addr, ptr, n)); err != nil {
						return err
					}
				} else if err := routedCUDAError("checkpoint prompt D2H", r.d.download(ptr, v.addr, n)); err != nil {
					return err
				}
				if turn != nil && v.addr == alloc {
					r.stats.ResidentTurnHostBytes += uint64(n)
				}
			}
			return nil
		})
	}
	if err := transfer(false); err != nil {
		return nil, 0, err
	}
	restored := false
	return func() error {
		r.mu.Lock()
		defer r.mu.Unlock()
		if (turn != nil && (turn.slot == nil || restored)) || (!reusable && restored) ||
			r.lib == 0 || s.failed || s.allocation != alloc || s.routed != route || s.indexed != idx || len(idx.layers) != len(layers) || route.allocation != ple || idx.allocation != kv || idx.idxAlloc != keys || s.adapter != adapter || s.dflash != df || s.mtp != nil {
			return fmt.Errorf("stale CUDA prompt checkpoint")
		}
		restored = true
		if err := transfer(true); err != nil {
			s.failed = true
			return err
		}
		if df != nil {
			df.pos, df.pendingStart, df.pendingCount = dfPos, dfPendingStart, dfPendingCount
		}
		for i, l := range layers {
			idx.layers[i].position = l.position
		}
		return nil
	}, hostBytes, nil
}
