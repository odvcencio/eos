//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"fmt"
	"unsafe"
)

func (l *hostLayer) matrices() [8]*hostNVFP4 {
	return [8]*hostNVFP4{&l.q, &l.k, &l.v, &l.gate, &l.o, &l.mlpGate, &l.mlpUp, &l.mlpDown}
}

func (l *devLayer) matrices() [8]*devNVFP4 {
	return [8]*devNVFP4{&l.q, &l.k, &l.v, &l.gate, &l.o, &l.mlpGate, &l.mlpUp, &l.mlpDown}
}

// Keep the same alignment as separate cuMemAlloc calls for vector loads.
func spillStride(n int) int { return (n + 255) &^ 255 }

func (l *hostLayer) spillSize() int {
	n := 0
	for _, m := range l.matrices() {
		n += spillStride(len(m.codes)) + spillStride(len(m.scales))
	}
	return n
}

// All nonresident layers use the same device slot. Only their matrix offsets
// alias. Scales, normalization weights, rotary parameters and KV are per layer.
func (e *SM120Engine) bindSpill(h *hostLayer, d *devLayer, limitMiB uint64) error {
	size := h.spillSize()
	if size == 0 || size > e.spillCapacity || e.spillBase == 0 {
		return fmt.Errorf("glimmer: layer needs %d bytes in a %d-byte spill slot", size, e.spillCapacity)
	}
	h.spillBytes = size
	e.spillBytes += uint64(size)
	// Round the total up before comparing to avoid overflowing a user-supplied MiB limit.
	if e.d.hasPinned && (e.pinnedBytes+uint64(size)+(1<<20)-1)>>20 <= limitMiB {
		var ptr unsafe.Pointer
		if e.d.hostAlloc(&ptr, uintptr(size), cuHostAllocPortable) == 0 && ptr != nil {
			h.pinned = ptr
			e.pinnedBytes += uint64(size)
		}
	}
	offset := 0
	bind := func(src *[]byte) uint64 {
		addr := e.spillBase + uint64(offset)
		if h.pinned != nil {
			buf := unsafe.Slice((*byte)(unsafe.Add(h.pinned, offset)), spillStride(len(*src)))
			copy(buf, *src)
			clear(buf[len(*src):])
		}
		offset += spillStride(len(*src))
		if h.pinned != nil {
			*src = nil
		}
		return addr
	}
	dst := d.matrices()
	for i, m := range h.matrices() {
		*dst[i] = devNVFP4{codes: bind(&m.codes), scales: bind(&m.scales), scale2: m.scale2, rows: m.rows, cols: m.cols}
	}
	return nil
}

func (e *SM120Engine) stageSpillWeights(h *hostLayer, d *devLayer) (*devLayer, error) {
	if h.pinned != nil {
		// All staged kernels use stream zero. Ordering the next copy there also
		// protects the preceding layer's reads without a host synchronization.
		if e.d.htoDAsync != nil {
			return d, cudaErr("stage pinned layer", e.d.htoDAsync(e.spillBase, h.pinned, uintptr(h.spillBytes), 0))
		}
		return d, cudaErr("stage pinned layer", e.d.htoD(e.spillBase, h.pinned, uintptr(h.spillBytes)))
	}
	dst := d.matrices()
	for i, m := range h.matrices() {
		if err := cudaErr("stage codes", e.d.htoD(dst[i].codes, unsafe.Pointer(&m.codes[0]), uintptr(len(m.codes)))); err != nil {
			return nil, err
		}
		if err := cudaErr("stage scales", e.d.htoD(dst[i].scales, unsafe.Pointer(&m.scales[0]), uintptr(len(m.scales)))); err != nil {
			return nil, err
		}
	}
	return d, nil
}

func (e *SM120Engine) releaseSpill() {
	if e.pinnedBytes != 0 {
		// A failed forward can leave copies outstanding.
		_ = e.d.sync()
		for i := range e.layers {
			h := &e.layers[i]
			if h.pinned != nil {
				_ = e.d.hostFree(h.pinned)
				h.pinned = nil
			}
		}
		e.pinnedBytes = 0
	}
	if e.spillBase != 0 {
		_ = e.d.free(e.spillBase)
		e.spillBase = 0
	}
}
