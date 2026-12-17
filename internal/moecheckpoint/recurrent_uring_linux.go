//go:build linux && (amd64 || arm64)

package moecheckpoint

import (
	"fmt"
	"os"
	"runtime"
	"sync"
	"sync/atomic"
	"syscall"
	"unsafe"

	eos "m31labs.dev/eos/runtime"
)

const (
	sysIoUringSetup = 425
	sysIoUringEnter = 426

	ioringOpRead         = 22
	ioringEnterGetEvents = 1
	ioringFeatSingleMmap = 1

	ioringOffSQRing = 0
	ioringOffCQRing = 0x8000000
	ioringOffSQEs   = 0x10000000

	uringQueueDepth = 128
)

type ioSQRingOffsets struct {
	head        uint32
	tail        uint32
	ringMask    uint32
	ringEntries uint32
	flags       uint32
	dropped     uint32
	array       uint32
	resv1       uint32
	userAddr    uint64
}

type ioCQRingOffsets struct {
	head        uint32
	tail        uint32
	ringMask    uint32
	ringEntries uint32
	overflow    uint32
	cqes        uint32
	flags       uint32
	resv1       uint32
	userAddr    uint64
}

type ioUringParams struct {
	sqEntries    uint32
	cqEntries    uint32
	flags        uint32
	sqThreadCPU  uint32
	sqThreadIdle uint32
	features     uint32
	wqFD         uint32
	resv         [3]uint32
	sqOff        ioSQRingOffsets
	cqOff        ioCQRingOffsets
}

type ioUringSQE struct {
	opcode   uint8
	flags    uint8
	ioprio   uint16
	fd       int32
	off      uint64
	addr     uint64
	len      uint32
	opFlags  uint32
	userData uint64
	pad      [3]uint64
}

type ioUringCQE struct {
	userData uint64
	res      int32
	flags    uint32
}

type uringReader struct {
	fd      int
	sqRing  []byte
	cqRing  []byte
	sqesMem []byte
	sqTail  *uint32
	sqMask  uint32
	sqArray []uint32
	sqes    []ioUringSQE
	cqHead  *uint32
	cqTail  *uint32
	cqMask  uint32
	cqes    []ioUringCQE
	slab    []byte
}

func newUringReader(entries uint32) (*uringReader, error) {
	var p ioUringParams
	r1, _, errno := syscall.Syscall6(sysIoUringSetup, uintptr(entries), uintptr(unsafe.Pointer(&p)), 0, 0, 0, 0)
	if errno != 0 {
		return nil, errno
	}
	fd := int(r1)
	sqSize := int(p.sqOff.array) + int(p.sqEntries)*4
	cqSize := int(p.cqOff.cqes) + int(p.cqEntries)*int(unsafe.Sizeof(ioUringCQE{}))
	single := (p.features & ioringFeatSingleMmap) != 0
	if single {
		if cqSize > sqSize {
			sqSize = cqSize
		}
		cqSize = sqSize
	}
	sqRing, err := syscall.Mmap(fd, ioringOffSQRing, sqSize, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_SHARED)
	if err != nil {
		_ = syscall.Close(fd)
		return nil, err
	}
	var cqRing []byte
	if single {
		cqRing = sqRing
	} else {
		cqRing, err = syscall.Mmap(fd, ioringOffCQRing, cqSize, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_SHARED)
		if err != nil {
			_ = syscall.Munmap(sqRing)
			_ = syscall.Close(fd)
			return nil, err
		}
	}
	sqesSize := int(p.sqEntries) * int(unsafe.Sizeof(ioUringSQE{}))
	sqesMem, err := syscall.Mmap(fd, ioringOffSQEs, sqesSize, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_SHARED)
	if err != nil {
		if !single {
			_ = syscall.Munmap(cqRing)
		}
		_ = syscall.Munmap(sqRing)
		_ = syscall.Close(fd)
		return nil, err
	}
	u := &uringReader{
		fd:      fd,
		sqRing:  sqRing,
		cqRing:  cqRing,
		sqesMem: sqesMem,
		sqTail:  (*uint32)(unsafe.Pointer(&sqRing[p.sqOff.tail])),
		sqMask:  *(*uint32)(unsafe.Pointer(&sqRing[p.sqOff.ringMask])),
		sqArray: unsafe.Slice((*uint32)(unsafe.Pointer(&sqRing[p.sqOff.array])), p.sqEntries),
		sqes:    unsafe.Slice((*ioUringSQE)(unsafe.Pointer(&sqesMem[0])), p.sqEntries),
		cqHead:  (*uint32)(unsafe.Pointer(&cqRing[p.cqOff.head])),
		cqTail:  (*uint32)(unsafe.Pointer(&cqRing[p.cqOff.tail])),
		cqMask:  *(*uint32)(unsafe.Pointer(&cqRing[p.cqOff.ringMask])),
		cqes:    unsafe.Slice((*ioUringCQE)(unsafe.Pointer(&cqRing[p.cqOff.cqes])), p.cqEntries),
	}
	runtime.SetFinalizer(u, (*uringReader).close)
	return u, nil
}

func (u *uringReader) close() {
	if u.fd < 0 {
		return
	}
	same := len(u.sqRing) > 0 && len(u.cqRing) > 0 && &u.sqRing[0] == &u.cqRing[0]
	if u.sqesMem != nil {
		_ = syscall.Munmap(u.sqesMem)
		u.sqesMem = nil
	}
	if !same && u.cqRing != nil {
		_ = syscall.Munmap(u.cqRing)
	}
	u.cqRing = nil
	if u.sqRing != nil {
		_ = syscall.Munmap(u.sqRing)
		u.sqRing = nil
	}
	_ = syscall.Close(u.fd)
	u.fd = -1
}

type uringReadReq struct {
	file   *os.File
	offset int64
	size   int64
	dstOff int
}

func (u *uringReader) readBatch(reqs []uringReadReq, totalBytes int) ([]byte, error) {
	if cap(u.slab) < totalBytes {
		u.slab = make([]byte, totalBytes)
	}
	slab := u.slab[:totalBytes]
	submitted, completed, inflight := 0, 0, 0
	n := len(reqs)
	for completed < n {
		batch := 0
		tail := atomic.LoadUint32(u.sqTail)
		for submitted < n && inflight < uringQueueDepth {
			req := reqs[submitted]
			idx := tail & u.sqMask
			sqe := &u.sqes[idx]
			*sqe = ioUringSQE{
				opcode:   ioringOpRead,
				fd:       int32(req.file.Fd()),
				off:      uint64(req.offset),
				addr:     uint64(uintptr(unsafe.Pointer(&slab[req.dstOff]))),
				len:      uint32(req.size),
				userData: uint64(submitted),
			}
			u.sqArray[idx] = idx
			tail++
			submitted++
			inflight++
			batch++
		}
		atomic.StoreUint32(u.sqTail, tail)
		minComplete := uint32(1)
		if submitted == n {
			minComplete = uint32(inflight)
		}
		for {
			_, _, errno := syscall.Syscall6(sysIoUringEnter, uintptr(u.fd), uintptr(batch), uintptr(minComplete), ioringEnterGetEvents, 0, 0)
			if errno == 0 {
				break
			}
			if errno == syscall.EINTR {
				batch = 0
				continue
			}
			runtime.KeepAlive(slab)
			runtime.KeepAlive(reqs)
			return nil, fmt.Errorf("io_uring_enter: %w", errno)
		}
		head := atomic.LoadUint32(u.cqHead)
		ctail := atomic.LoadUint32(u.cqTail)
		for head != ctail {
			cqe := u.cqes[head&u.cqMask]
			reqIdx := int(cqe.userData)
			res := cqe.res
			head++
			completed++
			inflight--
			if res < 0 {
				atomic.StoreUint32(u.cqHead, head)
				runtime.KeepAlive(slab)
				runtime.KeepAlive(reqs)
				return nil, fmt.Errorf("io_uring read: %w", syscall.Errno(-res))
			}
			req := reqs[reqIdx]
			if int64(res) < req.size {
				got := int64(res)
				if _, err := req.file.ReadAt(slab[req.dstOff+int(got):req.dstOff+int(req.size)], req.offset+got); err != nil {
					atomic.StoreUint32(u.cqHead, head)
					runtime.KeepAlive(slab)
					runtime.KeepAlive(reqs)
					return nil, err
				}
			}
		}
		atomic.StoreUint32(u.cqHead, head)
	}
	runtime.KeepAlive(slab)
	runtime.KeepAlive(reqs)
	return slab, nil
}

var (
	uringDisabled atomic.Bool
	uringPool     sync.Pool
	batchMetaPool sync.Pool
)

type uringBatchMeta struct {
	reqs     []uringReadReq
	entries  []*indexedTensorFile
	outSizes []int64
}

func acquireBatchMeta(n int) *uringBatchMeta {
	var m *uringBatchMeta
	if v := batchMetaPool.Get(); v != nil {
		m = v.(*uringBatchMeta)
	} else {
		m = &uringBatchMeta{}
	}
	if cap(m.reqs) < n {
		m.reqs = make([]uringReadReq, n)
	} else {
		m.reqs = m.reqs[:n]
	}
	if cap(m.entries) < n {
		m.entries = make([]*indexedTensorFile, n)
	} else {
		m.entries = m.entries[:n]
	}
	if cap(m.outSizes) < n {
		m.outSizes = make([]int64, n)
	} else {
		m.outSizes = m.outSizes[:n]
	}
	return m
}

func releaseBatchMeta(m *uringBatchMeta) {
	clear(m.reqs)
	clear(m.entries)
	clear(m.outSizes)
	batchMetaPool.Put(m)
}

func acquireUringReader() *uringReader {
	if uringDisabled.Load() {
		return nil
	}
	if v := uringPool.Get(); v != nil {
		return v.(*uringReader)
	}
	u, err := newUringReader(uringQueueDepth * 2)
	if err != nil {
		uringDisabled.Store(true)
		return nil
	}
	return u
}

// ReadLocalBatch reads multiple prepared leading-axis tensor rows in one
// asynchronous io_uring batch (QD=128), falling back to parallel ReadAt if
// io_uring is unavailable or any requested tensor is not locally prepared.
func (s *RecurrentSource) ReadLocalBatch(rows []eos.RecurrentMoETensorRow) ([]eos.SafeTensorData, error) {
	if len(rows) == 0 {
		return nil, nil
	}
	u := acquireUringReader()
	if u == nil {
		return s.readLocalBatchFallback(rows)
	}
	defer uringPool.Put(u)

	meta := acquireBatchMeta(len(rows))
	defer releaseBatchMeta(meta)
	reqs, entries, outSizes := meta.reqs, meta.entries, meta.outSizes
	totalBytes := 0
	for i, row := range rows {
		entry, err := s.openIndexedTensor(row.Tensor, true)
		if err != nil {
			return nil, err
		}
		if entry == nil {
			return nil, os.ErrNotExist
		}
		fileOff, fileSize, outSize, err := entry.rowSlice(row.Index)
		if err != nil {
			return nil, err
		}
		entries[i] = entry
		outSizes[i] = outSize
		reqs[i] = uringReadReq{
			file:   entry.file,
			offset: fileOff,
			size:   fileSize,
			dstOff: totalBytes,
		}
		totalBytes += int(fileSize)
	}
	slab, err := u.readBatch(reqs, totalBytes)
	if err != nil {
		return nil, err
	}
	out := make([]eos.SafeTensorData, len(rows))
	// Sub-allocate returned row slices from 64 KiB chunks (256x fewer heap allocs
	// than one make([]byte, 256) per row while bounding cache-retention granularity).
	const chunkSize = 64 << 10
	var chunk []byte
	chunkOff := 0
	for i, row := range rows {
		req := reqs[i]
		outSz := int(outSizes[i])
		var raw []byte
		if outSz > chunkSize {
			raw = make([]byte, outSz)
		} else {
			if len(chunk)-chunkOff < outSz {
				chunk = make([]byte, chunkSize)
				chunkOff = 0
			}
			raw = chunk[chunkOff : chunkOff+outSz : chunkOff+outSz]
			chunkOff += outSz
		}
		srcSlice := slab[req.dstOff : req.dstOff+int(req.size)]
		if entries[i].q4RowBytes > 0 {
			unpackQ4RowToBF16(raw, srcSlice)
		} else {
			copy(raw, srcSlice)
		}
		t := entries[i].span
		out[i] = eos.SafeTensorData{
			Name:       row.Tensor,
			SourceFile: t.shard,
			DType:      t.dtype,
			Shape:      t.shape[1:],
			ByteLength: outSizes[i],
			Bytes:      raw,
		}
	}
	return out, nil
}

func (s *RecurrentSource) readLocalBatchFallback(rows []eos.RecurrentMoETensorRow) ([]eos.SafeTensorData, error) {
	out := make([]eos.SafeTensorData, len(rows))
	const maxWorkers = 16
	workers := min(maxWorkers, len(rows))
	var failures [maxWorkers]error
	var wg sync.WaitGroup
	for w := range workers {
		wg.Go(func() {
			for i := w; i < len(rows); i += workers {
				idx := rows[i].Index
				data, err := s.ReadLocal(rows[i].Tensor, &idx)
				if err != nil {
					failures[w] = err
					return
				}
				out[i] = data
			}
		})
	}
	wg.Wait()
	for _, err := range failures {
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}
