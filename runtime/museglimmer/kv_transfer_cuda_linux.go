//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"fmt"
	"runtime"
	"unsafe"
)

var (
	_ SlotKVExporter = (*SM120Engine)(nil)
	_ SlotKVImporter = (*SM120Engine)(nil)
)

// ExportSlotKV copies the resident KV cache for `slot` across all layers into a
// portable EOSKV1 SlotKVSnapshot. Sliding-window layers are linearized in logical
// token order [seqLen-count .. seqLen), independent of slotCapSlide.
func (e *SM120Engine) ExportSlotKV(slot int, firstTok int) (*SlotKVSnapshot, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return nil, fmt.Errorf("ExportSlotKV: SM120Engine is closed")
	}
	if slot < 0 || slot >= e.maxBatchSlots {
		return nil, fmt.Errorf("ExportSlotKV: slot %d out of range [0,%d)", slot, e.maxBatchSlots)
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := cudaErr("cuCtxPushCurrent", e.d.push(e.ctx)); err != nil {
		return nil, err
	}
	defer func() { var p uintptr; _ = e.d.pop(&p) }()

	if err := e.ensureMultiSlotState(); err != nil {
		return nil, err
	}
	if e.stream != 0 {
		if err := cudaErr("cuStreamSynchronize", e.d.streamSync(e.stream)); err != nil {
			return nil, err
		}
	}
	if err := cudaErr("cuCtxSynchronize", e.d.sync()); err != nil {
		return nil, err
	}

	seqLen := e.slotSeqLens[slot]
	if seqLen < 0 || seqLen > e.slotCapFull {
		return nil, fmt.Errorf("ExportSlotKV: invalid slot %d seqLen=%d (cap=%d)", slot, seqLen, e.slotCapFull)
	}

	snap := &SlotKVSnapshot{
		NumLayers:     len(e.layers),
		SeqLen:        seqLen,
		FirstToken:    firstTok,
		FullKVBits:    e.fullKVBits,
		NKV:           e.nKV,
		HeadDim:       e.headDim,
		SlidingWindow: e.slidingWindow,
		Layers:        make([]LayerKVSnapshot, len(e.layers)),
	}

	fp16RowBytes := e.kvDim * 2
	q4CodeRowBytes := e.nKV * 64
	q4ScaleRowBytes := e.nKV * 8 * 2

	dtoHSlice := func(dst []byte, src uint64) error {
		if len(dst) == 0 {
			return nil
		}
		err := cudaErr("ExportSlotKV dtoH", e.d.dtoH(unsafe.Pointer(&dst[0]), src, uintptr(len(dst))))
		runtime.KeepAlive(dst)
		return err
	}

	for li := range e.layers {
		dl := e.slotLayer(li, slot)
		ls := LayerKVSnapshot{
			IsSliding: dl.isSliding,
			IsQ4KV:    dl.isQ4KV,
		}
		if seqLen > 0 {
			if dl.isSliding {
				count := SlidingTailCount(seqLen, e.slidingWindow)
				if count > e.slotCapSlide {
					return nil, fmt.Errorf("ExportSlotKV: layer %d active sliding rows %d exceed slotCapSlide %d", li, count, e.slotCapSlide)
				}
				startPos := seqLen - count
				ls.KCache = make([]byte, count*fp16RowBytes)
				ls.VCache = make([]byte, count*fp16RowBytes)
				starts, lens, nSeg := RingSegments(e.slotCapSlide, startPos, count)
				off := 0
				for si := 0; si < nSeg; si++ {
					sOff := uint64(starts[si] * fp16RowBytes)
					nBytes := lens[si] * fp16RowBytes
					if err := dtoHSlice(ls.KCache[off:off+nBytes], dl.kCache+sOff); err != nil {
						return nil, err
					}
					if err := dtoHSlice(ls.VCache[off:off+nBytes], dl.vCache+sOff); err != nil {
						return nil, err
					}
					off += nBytes
				}
			} else if dl.isQ4KV {
				cBytes := seqLen * q4CodeRowBytes
				sBytes := seqLen * q4ScaleRowBytes
				ls.KCodes = make([]byte, cBytes)
				ls.KScales = make([]byte, sBytes)
				ls.VCodes = make([]byte, cBytes)
				ls.VScales = make([]byte, sBytes)
				if err := dtoHSlice(ls.KCodes, dl.kCodes); err != nil {
					return nil, err
				}
				if err := dtoHSlice(ls.KScales, dl.kScales); err != nil {
					return nil, err
				}
				if err := dtoHSlice(ls.VCodes, dl.vCodes); err != nil {
					return nil, err
				}
				if err := dtoHSlice(ls.VScales, dl.vScales); err != nil {
					return nil, err
				}
			} else {
				bLen := seqLen * fp16RowBytes
				ls.KCache = make([]byte, bLen)
				ls.VCache = make([]byte, bLen)
				if err := dtoHSlice(ls.KCache, dl.kCache); err != nil {
					return nil, err
				}
				if err := dtoHSlice(ls.VCache, dl.vCache); err != nil {
					return nil, err
				}
			}
		}
		snap.Layers[li] = ls
	}
	return snap, nil
}

// ImportSlotKV writes a portable EOSKV1 SlotKVSnapshot into `slot` and sets
// slotSeqLens[slot] = snap.SeqLen. Sliding-window rows are scattered directly to
// (startPos + i) % slotCapSlide so source and destination ring capacities may differ.
func (e *SM120Engine) ImportSlotKV(slot int, snap *SlotKVSnapshot) error {
	if err := snap.Validate(); err != nil {
		return fmt.Errorf("ImportSlotKV: %w", err)
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return fmt.Errorf("ImportSlotKV: SM120Engine is closed")
	}
	if slot < 0 || slot >= e.maxBatchSlots {
		return fmt.Errorf("ImportSlotKV: slot %d out of range [0,%d)", slot, e.maxBatchSlots)
	}
	if snap.NumLayers != len(e.layers) || snap.NKV != e.nKV || snap.HeadDim != e.headDim || snap.FullKVBits != e.fullKVBits {
		return fmt.Errorf("ImportSlotKV: incompatible snapshot geometry (layers=%d/%d nKV=%d/%d hd=%d/%d kvBits=%d/%d)",
			snap.NumLayers, len(e.layers), snap.NKV, e.nKV, snap.HeadDim, e.headDim, snap.FullKVBits, e.fullKVBits)
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := cudaErr("cuCtxPushCurrent", e.d.push(e.ctx)); err != nil {
		return err
	}
	defer func() { var p uintptr; _ = e.d.pop(&p) }()

	if err := e.ensureMultiSlotState(); err != nil {
		return err
	}
	if snap.SeqLen > e.slotCapFull {
		return fmt.Errorf("ImportSlotKV: snap.SeqLen=%d exceeds slotCapFull=%d", snap.SeqLen, e.slotCapFull)
	}

	fp16RowBytes := e.kvDim * 2
	htoDSlice := func(dst uint64, src []byte) error {
		if len(src) == 0 {
			return nil
		}
		err := cudaErr("ImportSlotKV htoD", e.d.htoD(dst, unsafe.Pointer(&src[0]), uintptr(len(src))))
		runtime.KeepAlive(src)
		return err
	}

	for li := range e.layers {
		dl := e.slotLayer(li, slot)
		ls := snap.Layers[li]
		if ls.IsSliding != dl.isSliding || ls.IsQ4KV != dl.isQ4KV {
			return fmt.Errorf("ImportSlotKV: layer %d type mismatch (slide=%v/%v q4=%v/%v)",
				li, ls.IsSliding, dl.isSliding, ls.IsQ4KV, dl.isQ4KV)
		}
		if snap.SeqLen == 0 {
			continue
		}
		if dl.isSliding {
			count := SlidingTailCount(snap.SeqLen, snap.SlidingWindow)
			if count > e.slotCapSlide {
				return fmt.Errorf("ImportSlotKV: layer %d active sliding rows %d exceed dst slotCapSlide %d", li, count, e.slotCapSlide)
			}
			startPos := snap.SeqLen - count
			starts, lens, nSeg := RingSegments(e.slotCapSlide, startPos, count)
			off := 0
			for si := 0; si < nSeg; si++ {
				dOff := uint64(starts[si] * fp16RowBytes)
				nBytes := lens[si] * fp16RowBytes
				if err := htoDSlice(dl.kCache+dOff, ls.KCache[off:off+nBytes]); err != nil {
					return err
				}
				if err := htoDSlice(dl.vCache+dOff, ls.VCache[off:off+nBytes]); err != nil {
					return err
				}
				off += nBytes
			}
		} else if dl.isQ4KV {
			if err := htoDSlice(dl.kCodes, ls.KCodes); err != nil {
				return err
			}
			if err := htoDSlice(dl.kScales, ls.KScales); err != nil {
				return err
			}
			if err := htoDSlice(dl.vCodes, ls.VCodes); err != nil {
				return err
			}
			if err := htoDSlice(dl.vScales, ls.VScales); err != nil {
				return err
			}
		} else {
			if err := htoDSlice(dl.kCache, ls.KCache); err != nil {
				return err
			}
			if err := htoDSlice(dl.vCache, ls.VCache); err != nil {
				return err
			}
		}
	}

	e.slotSeqLens[slot] = snap.SeqLen
	e.lastSeqTokens = nil
	e.lastKVLen = 0
	return nil
}
