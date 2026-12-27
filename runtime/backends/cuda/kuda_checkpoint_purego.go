//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import "unsafe"

// A bounded checkpoint may outlive several other checkpoints. Keep a host
// copy for each one, plus a single device copy for the most recent save or
// restore. The verifier has its own storage and may interrupt that branch.
type kudaCheckpointWorkspace struct {
	ptr      uint64
	capacity int
	epoch    uint64
}

const maxKudaCheckpointBytes = 8 << 20

type kudaCopyJob struct {
	src, dst uint64
	words    uint32
	_        uint32
}

// Return a device restore operation, or nil when the existing transfer
// path is a better fit. The caller holds the workspace lock and context.
// The host and the GPU track the same ring positions. Pack them with the
// device rows to avoid one upload per overwritten range on every restore.
func (ld *residentLoopedDevice) packLoopedBranch(bufs []loopedBranchBuffer, total int, positions []loopedBranchPositions, draft bool) (func() error, error) {
	if ld.model.r.kuda.copyGroup == 0 {
		return nil, nil
	}
	for _, rows := range positions {
		ptr := ld.slots[rows.slot].posCache + uint64(rows.first*4)
		size := len(rows.values) * 4
		bufs = append(bufs, loopedBranchBuffer{ptr, size})
		total += size
	}
	if !ld.canPackCheckpoint(bufs, total) {
		return nil, nil
	}
	if draft {
		if total > ld.verify.backupBytes {
			return nil, nil
		}
		if err := ld.copyKudaCheckpoint(bufs, ld.verify.backup, false); err != nil {
			return nil, err
		}
		return func() error { return ld.copyKudaCheckpoint(bufs, ld.verify.backup, true) }, nil
	}
	ok, err := ld.reserveKudaCheckpoint(total)
	if !ok || err != nil {
		return nil, err
	}
	data := make([]byte, total)
	epoch, err := ld.saveKudaCheckpoint(bufs, data)
	if err != nil {
		return nil, err
	}
	return func() error { return ld.restoreKudaCheckpoint(bufs, data, &epoch) }, nil
}

func (ld *residentLoopedDevice) canPackCheckpoint(bufs []loopedBranchBuffer, total int) bool {
	if ld.model.r.kuda.copyGroup == 0 || len(bufs) < 2 || total <= 0 || total > maxKudaCheckpointBytes {
		return false
	}
	for _, b := range bufs {
		if b.address == 0 || b.address%4 != 0 || b.size <= 0 || b.size%4 != 0 {
			return false
		}
	}
	return true
}

// Reserve once per workspace. Larger writes and allocation pressure retain
// the host checkpoint path. Only an out-of-memory error is optional.
func (ld *residentLoopedDevice) reserveKudaCheckpoint(size int) (bool, error) {
	w, r := &ld.checkpoint, ld.model.r
	if w.ptr != 0 {
		return size <= w.capacity, nil
	}
	capacity := min(maxKudaCheckpointBytes, max(64<<10, 2*size))
	var ptr uint64
	code := r.d.alloc(&ptr, uintptr(capacity))
	if code == 2 { // CUDA_ERROR_OUT_OF_MEMORY
		return false, nil
	}
	if err := routedCUDAError("allocate Kuda checkpoint", code); err != nil {
		return false, err
	}
	r.allocations = append(r.allocations, ptr)
	r.stats.TotalDeviceBufferBytes += uint64(capacity)
	w.ptr, w.capacity = ptr, capacity
	return true, nil
}

// The packed ranges and device tensors are disjoint by construction. Each
// descriptor owns one slice and the last group may have fewer than five jobs.
func (ld *residentLoopedDevice) copyKudaCheckpoint(bufs []loopedBranchBuffer, packed uint64, restore bool) error {
	r := ld.model.r
	for len(bufs) > 0 {
		var jobs [5]kudaCopyJob
		n, width := min(len(bufs), len(jobs)), 0
		for i, b := range bufs[:n] {
			from, to := b.address, packed
			if restore {
				from, to = to, from
			}
			jobs[i] = kudaCopyJob{src: from, dst: to, words: uint32(b.size / 4)}
			width = max(width, b.size/4)
			packed += uint64(b.size)
		}
		if err := r.gpuLaunch(r.kuda.copyGroup, (width+255)/256, n, 256, unsafe.Pointer(&jobs)); err != nil {
			return err
		}
		bufs = bufs[n:]
	}
	r.stats.KudaCheckpoint = true
	return nil
}

func (ld *residentLoopedDevice) saveKudaCheckpoint(bufs []loopedBranchBuffer, data []byte) (uint64, error) {
	w := &ld.checkpoint
	w.epoch++ // An interrupted write must also invalidate the previous copy.
	if err := ld.copyKudaCheckpoint(bufs, w.ptr, false); err != nil {
		return 0, err
	}
	err := routedCUDAError("save Kuda checkpoint", ld.model.r.d.download(unsafe.Pointer(&data[0]), w.ptr, uintptr(len(data))))
	return w.epoch, err
}

func (ld *residentLoopedDevice) restoreKudaCheckpoint(bufs []loopedBranchBuffer, data []byte, epoch *uint64) error {
	w := &ld.checkpoint
	if w.epoch != *epoch {
		w.epoch++
		if err := ld.uploadBytes(w.ptr, data); err != nil {
			return err
		}
		*epoch = w.epoch
	}
	return ld.copyKudaCheckpoint(bufs, w.ptr, true)
}

// Send the token position and visit counts by value. A captured token
// can reuse the device visit counts until a trace or restore moves them.
type kudaFillJob struct {
	dst         uint64
	bits, words uint32
}

func (ld *residentLoopedDevice) restoreKudaCounters() error {
	r := ld.model.r
	var jobs [5]kudaFillJob
	jobs[0] = kudaFillJob{ld.posDev, uint32(ld.pos), 1}
	n := 1
	flush := func() error {
		if err := r.gpuLaunch(r.kuda.fillGroup, 1, n, 32, unsafe.Pointer(&jobs)); err != nil {
			return err
		}
		clear(jobs[:])
		n = 0
		return nil
	}
	for i := range ld.slots {
		s := &ld.slots[i]
		if s.visitDev == 0 {
			continue
		}
		jobs[n] = kudaFillJob{s.visitDev, uint32(s.visit), 1}
		n++
		if n == len(jobs) {
			if err := flush(); err != nil {
				return err
			}
		}
	}
	if n != 0 {
		if err := flush(); err != nil {
			return err
		}
	}
	r.stats.KudaCounters = true
	return nil
}
