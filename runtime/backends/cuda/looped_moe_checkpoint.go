//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"slices"
	"unsafe"

	"m31labs.dev/eos/internal/loopedkv"
)

type loopedBranchBuffer struct {
	address uint64
	size    int
}

type loopedBranchPositions struct {
	slot, first int
	values      []int32
}

// CheckpointLoopedStateGPU backs up a bounded branch in the same workspace.
// KV rows outside the write set stay on the device. Eligible Kuda jobs
// pack all affected ranges into a single transfer.
func (m *ResidentExperts) CheckpointLoopedStateGPU(steps int) (func() error, error) {
	if m == nil || m.r == nil || steps < 0 {
		return nil, fmt.Errorf("invalid looped CUDA checkpoint")
	}
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	return m.checkpointLoopedStateLocked(steps, false)
}

// Ordinary checkpoints may outlive several branches. For a verifier block
// there is only one outstanding rewind, so its backup can stay in reusable
// device memory without a host transfer per convolution or KV tensor.
func (m *ResidentExperts) checkpointLoopedStateLocked(steps int, draft bool) (func() error, error) {
	r := m.r
	ld := m.loopedDevice()
	if ld == nil || r.lib == 0 {
		return nil, fmt.Errorf("looped CUDA device is not initialized")
	}
	pos := ld.pos
	visits := make([]int, len(ld.slots))
	var positions []loopedBranchPositions
	bufs := make([]loopedBranchBuffer, 0, 4*len(ld.slots))
	total := 0
	add := func(ptr uint64, n int) {
		if n > 0 {
			bufs = append(bufs, loopedBranchBuffer{ptr, n})
			total += n
		}
	}
	for i := range ld.slots {
		s := &ld.slots[i]
		visits[i] = s.visit
		add(s.kConv, s.kvDim*s.histS*4)
		add(s.vConv, s.kvDim*s.histS*4)
		add(s.postAttnConv, ld.hidden*s.histC*4)
		add(s.postMLPConv, ld.hidden*s.histC*4)
		for first, end := range loopedkv.Overwrites(s.visit, s.maxLen, steps) {
			positions = append(positions, loopedBranchPositions{i, first, slices.Clone(s.ringPos[first:end])})
			rowBytes := 4 * s.kvDim
			if ld.kvFormat == 1 {
				rowBytes = s.kvDim / 2
				scales := 4 * s.kvHeads
				add(s.kScales+uint64(first*scales), (end-first)*scales)
				add(s.vScales+uint64(first*scales), (end-first)*scales)
			}
			add(s.kCache+uint64(first*rowBytes), (end-first)*rowBytes)
			add(s.vCache+uint64(first*rowBytes), (end-first)*rowBytes)
		}
	}
	var data []byte
	var epoch uint64
	var restorePacked func() error
	active := ld.active
	if draft {
		ld.verify.epoch++
		epoch = ld.verify.epoch
	}
	if err := r.withContext(func() error {
		if draft {
			if err := ld.reserveVerifierLocked(); err != nil {
				return err
			}
			if total > ld.verify.backupBytes {
				return fmt.Errorf("looped verifier checkpoint exceeds device workspace")
			}
		}
		var err error
		restorePacked, err = ld.packLoopedBranch(bufs, total, positions, draft)
		if err != nil || restorePacked != nil {
			return err
		}
		if !draft {
			data = make([]byte, total)
		}
		off := 0
		for _, b := range bufs {
			if draft {
				if err := ld.copyBytes(ld.verify.backup+uint64(off), b.address, b.size); err != nil {
					return err
				}
			} else if err := routedCUDAError("save looped branch", r.d.download(unsafe.Pointer(&data[off]), b.address, uintptr(b.size))); err != nil {
				return err
			}
			off += b.size
		}
		return nil
	}); err != nil {
		return nil, err
	}

	return func() error {
		r.mu.Lock()
		defer r.mu.Unlock()
		if r.lib == 0 || m.loopedDevice() != ld {
			return fmt.Errorf("looped CUDA checkpoint belongs to a closed workspace")
		}
		if draft && (epoch != ld.verify.epoch || ld.active != active || ld.pos != pos+steps) {
			return fmt.Errorf("stale looped CUDA verifier checkpoint")
		}
		if ld.pos < pos || ld.pos-pos > steps {
			return fmt.Errorf("looped CUDA branch exceeded its %d-token checkpoint", steps)
		}
		if err := r.withContext(func() error {
			if restorePacked != nil {
				if err := restorePacked(); err != nil {
					return err
				}
			} else {
				off := 0
				for _, b := range bufs {
					if draft {
						if err := ld.copyBytes(b.address, ld.verify.backup+uint64(off), b.size); err != nil {
							return err
						}
					} else if err := ld.uploadBytes(b.address, data[off:off+b.size]); err != nil {
						return err
					}
					off += b.size
				}
			}
			// Unused rows need no backup. Invalidate their positions for
			// host-counter attention as well as the traced training path.
			for i, before := range visits {
				s := &ld.slots[i]
				end := min(s.visit, s.maxLen)
				if before < end {
					if err := ld.fillWords(s.posCache+uint64(before*4), 0xffffffff, end-before); err != nil {
						return err
					}
					for j := before; j < end; j++ {
						s.ringPos[j] = -1
					}
				}
				s.visit = before
			}
			for _, rows := range positions {
				s := &ld.slots[rows.slot]
				if restorePacked == nil {
					if err := routedCUDAError("restore looped positions", r.d.upload(s.posCache+uint64(rows.first*4), unsafe.Pointer(&rows.values[0]), uintptr(4*len(rows.values)))); err != nil {
						return err
					}
				}
				copy(s.ringPos[rows.first:], rows.values)
			}
			return nil
		}); err != nil {
			return err
		}
		return ld.restoreLoopedCounters(pos)
	}, nil
}
