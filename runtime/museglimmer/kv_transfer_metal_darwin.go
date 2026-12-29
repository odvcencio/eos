//go:build darwin && cgo

package museglimmer

/*
#cgo CFLAGS: -x objective-c -fobjc-arc
#cgo LDFLAGS: -framework Foundation -framework Metal
#import <Metal/Metal.h>

static void* gm_kv_buf_contents(void *mtlBuf) {
    if (!mtlBuf) return NULL;
    return [(__bridge id<MTLBuffer>)mtlBuf contents];
}
*/
import "C"

import (
	"fmt"
	"unsafe"
)

var (
	_ SlotKVExporter = (*MetalEngine)(nil)
	_ SlotKVImporter = (*MetalEngine)(nil)
)

// ExportSlotKV reads the shared-memory Metal KV buffers for `slot` across all layers
// into a portable EOSKV1 SlotKVSnapshot. Because Metal uses MTLResourceStorageModeShared
// and all prior command buffers waitUntilCompleted before releasing e.mu, no staging
// blit is required. Sliding-window layers are linearized as [seqLen-count .. seqLen).
func (e *MetalEngine) ExportSlotKV(slot int, firstTok int) (*SlotKVSnapshot, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed || e.eng == nil {
		return nil, fmt.Errorf("ExportSlotKV: MetalEngine is closed")
	}
	maxSlots := int(e.eng.maxBatchSlots)
	if slot < 0 || slot >= maxSlots {
		return nil, fmt.Errorf("ExportSlotKV: slot %d out of range [0,%d)", slot, maxSlots)
	}
	slotCapFull := e.SlotContextCap()
	slotCapSlide := int(e.eng.slotCapSlide)
	sw := int(e.eng.slidingWindow)
	nLayers := int(e.eng.numLayers)
	nKV := int(e.eng.nKV)
	headDim := int(e.eng.headDim)
	kvDim := nKV * headDim
	fullKVBits := int(e.eng.fullKVBits)

	seqLen := e.slotSeqLens[slot]
	if seqLen < 0 || seqLen > slotCapFull {
		return nil, fmt.Errorf("ExportSlotKV: invalid slot %d seqLen=%d (cap=%d)", slot, seqLen, slotCapFull)
	}

	snap := &SlotKVSnapshot{
		NumLayers:     nLayers,
		SeqLen:        seqLen,
		FirstToken:    firstTok,
		FullKVBits:    fullKVBits,
		NKV:           nKV,
		HeadDim:       headDim,
		SlidingWindow: sw,
		Layers:        make([]LayerKVSnapshot, nLayers),
	}

	fp16RowBytes := kvDim * 2
	q4CodeRowBytes := nKV * 64
	q4ScaleRowBytes := nKV * 8 * 2
	layers := unsafe.Slice(e.eng.layers, nLayers)

	readBytes := func(mtlBuf unsafe.Pointer, byteOff, n int) ([]byte, error) {
		if n == 0 {
			return nil, nil
		}
		p := C.gm_kv_buf_contents(mtlBuf)
		if p == nil {
			return nil, fmt.Errorf("ExportSlotKV: nil Metal buffer contents")
		}
		src := unsafe.Slice((*byte)(p), byteOff+n)
		out := make([]byte, n)
		copy(out, src[byteOff:byteOff+n])
		return out, nil
	}

	for li := 0; li < nLayers; li++ {
		l := &layers[li]
		isSliding := l.isSliding != 0
		isQ4 := l.isQ4KV != 0
		ls := LayerKVSnapshot{
			IsSliding: isSliding,
			IsQ4KV:    isQ4,
		}
		if seqLen > 0 {
			if isSliding {
				count := SlidingTailCount(seqLen, sw)
				if count > slotCapSlide {
					return nil, fmt.Errorf("ExportSlotKV: layer %d active sliding rows %d exceed slotCapSlide %d", li, count, slotCapSlide)
				}
				kPtr := C.gm_kv_buf_contents(unsafe.Pointer(l.kCache))
				vPtr := C.gm_kv_buf_contents(unsafe.Pointer(l.vCache))
				if kPtr == nil || vPtr == nil {
					return nil, fmt.Errorf("ExportSlotKV: layer %d nil sliding KV buffer", li)
				}
				baseOff := slot * slotCapSlide * fp16RowBytes
				slotBytes := slotCapSlide * fp16RowBytes
				kSlot := unsafe.Slice((*byte)(kPtr), baseOff+slotBytes)[baseOff : baseOff+slotBytes]
				vSlot := unsafe.Slice((*byte)(vPtr), baseOff+slotBytes)[baseOff : baseOff+slotBytes]
				var err error
				if ls.KCache, err = LinearizeSlidingRows(kSlot, slotCapSlide, seqLen, sw, fp16RowBytes); err != nil {
					return nil, err
				}
				if ls.VCache, err = LinearizeSlidingRows(vSlot, slotCapSlide, seqLen, sw, fp16RowBytes); err != nil {
					return nil, err
				}
			} else if isQ4 {
				if e.radixKV != nil {
					nBlk := (seqLen + PagedKVBlockSize - 1) / PagedKVBlockSize
					ls.KCodes = make([]byte, seqLen*q4CodeRowBytes)
					ls.KScales = make([]byte, seqLen*q4ScaleRowBytes)
					ls.VCodes = make([]byte, seqLen*q4CodeRowBytes)
					ls.VScales = make([]byte, seqLen*q4ScaleRowBytes)
					for lb := 0; lb < nBlk; lb++ {
						pb, ok := e.radixKV.SlotBlock(slot, lb)
						if !ok {
							return nil, fmt.Errorf("ExportSlotKV: slot %d missing paged block %d", slot, lb)
						}
						rowStart := lb * PagedKVBlockSize
						rows := min(PagedKVBlockSize, seqLen-rowStart)
						physRow := int(pb) * PagedKVBlockSize
						cOff := physRow * q4CodeRowBytes
						sOff := physRow * q4ScaleRowBytes
						cLen := rows * q4CodeRowBytes
						sLen := rows * q4ScaleRowBytes
						kc, err := readBytes(unsafe.Pointer(l.kCodes), cOff, cLen)
						if err != nil {
							return nil, err
						}
						ks, err := readBytes(unsafe.Pointer(l.kScales), sOff, sLen)
						if err != nil {
							return nil, err
						}
						vc, err := readBytes(unsafe.Pointer(l.vCodes), cOff, cLen)
						if err != nil {
							return nil, err
						}
						vs, err := readBytes(unsafe.Pointer(l.vScales), sOff, sLen)
						if err != nil {
							return nil, err
						}
						copy(ls.KCodes[rowStart*q4CodeRowBytes:], kc)
						copy(ls.KScales[rowStart*q4ScaleRowBytes:], ks)
						copy(ls.VCodes[rowStart*q4CodeRowBytes:], vc)
						copy(ls.VScales[rowStart*q4ScaleRowBytes:], vs)
					}
				} else {
					cBase := slot * slotCapFull * q4CodeRowBytes
					sBase := slot * slotCapFull * q4ScaleRowBytes
					cLen := seqLen * q4CodeRowBytes
					sLen := seqLen * q4ScaleRowBytes
					var err error
					if ls.KCodes, err = readBytes(unsafe.Pointer(l.kCodes), cBase, cLen); err != nil {
						return nil, err
					}
					if ls.KScales, err = readBytes(unsafe.Pointer(l.kScales), sBase, sLen); err != nil {
						return nil, err
					}
					if ls.VCodes, err = readBytes(unsafe.Pointer(l.vCodes), cBase, cLen); err != nil {
						return nil, err
					}
					if ls.VScales, err = readBytes(unsafe.Pointer(l.vScales), sBase, sLen); err != nil {
						return nil, err
					}
				}
			} else {
				if e.radixKV != nil {
					nBlk := (seqLen + PagedKVBlockSize - 1) / PagedKVBlockSize
					ls.KCache = make([]byte, seqLen*fp16RowBytes)
					ls.VCache = make([]byte, seqLen*fp16RowBytes)
					for lb := 0; lb < nBlk; lb++ {
						pb, ok := e.radixKV.SlotBlock(slot, lb)
						if !ok {
							return nil, fmt.Errorf("ExportSlotKV: slot %d missing paged block %d", slot, lb)
						}
						rowStart := lb * PagedKVBlockSize
						rows := min(PagedKVBlockSize, seqLen-rowStart)
						physRow := int(pb) * PagedKVBlockSize
						bOff := physRow * fp16RowBytes
						bLen := rows * fp16RowBytes
						kc, err := readBytes(unsafe.Pointer(l.kCache), bOff, bLen)
						if err != nil {
							return nil, err
						}
						vc, err := readBytes(unsafe.Pointer(l.vCache), bOff, bLen)
						if err != nil {
							return nil, err
						}
						copy(ls.KCache[rowStart*fp16RowBytes:], kc)
						copy(ls.VCache[rowStart*fp16RowBytes:], vc)
					}
				} else {
					base := slot * slotCapFull * fp16RowBytes
					bLen := seqLen * fp16RowBytes
					var err error
					if ls.KCache, err = readBytes(unsafe.Pointer(l.kCache), base, bLen); err != nil {
						return nil, err
					}
					if ls.VCache, err = readBytes(unsafe.Pointer(l.vCache), base, bLen); err != nil {
						return nil, err
					}
				}
			}
		}
		snap.Layers[li] = ls
	}
	return snap, nil
}

// ImportSlotKV writes a portable EOSKV1 SlotKVSnapshot directly into Metal shared-memory
// KV buffers for `slot` and updates slotSeqLens[slot] = snap.SeqLen. Sliding-window rows
// are scattered to (startPos + i) % slotCapSlide so source/destination ring capacities may differ.
func (e *MetalEngine) ImportSlotKV(slot int, snap *SlotKVSnapshot) error {
	if err := snap.Validate(); err != nil {
		return fmt.Errorf("ImportSlotKV: %w", err)
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed || e.eng == nil {
		return fmt.Errorf("ImportSlotKV: MetalEngine is closed")
	}
	maxSlots := int(e.eng.maxBatchSlots)
	if slot < 0 || slot >= maxSlots {
		return fmt.Errorf("ImportSlotKV: slot %d out of range [0,%d)", slot, maxSlots)
	}
	slotCapFull := e.SlotContextCap()
	slotCapSlide := int(e.eng.slotCapSlide)
	nLayers := int(e.eng.numLayers)
	nKV := int(e.eng.nKV)
	headDim := int(e.eng.headDim)
	kvDim := nKV * headDim
	fullKVBits := int(e.eng.fullKVBits)

	if snap.NumLayers != nLayers || snap.NKV != nKV || snap.HeadDim != headDim || snap.FullKVBits != fullKVBits {
		return fmt.Errorf("ImportSlotKV: incompatible snapshot geometry (layers=%d/%d nKV=%d/%d hd=%d/%d kvBits=%d/%d)",
			snap.NumLayers, nLayers, snap.NKV, nKV, snap.HeadDim, headDim, snap.FullKVBits, fullKVBits)
	}
	if snap.SeqLen > slotCapFull {
		return fmt.Errorf("ImportSlotKV: snap.SeqLen=%d exceeds slotCapFull=%d", snap.SeqLen, slotCapFull)
	}

	fp16RowBytes := kvDim * 2
	q4CodeRowBytes := nKV * 64
	q4ScaleRowBytes := nKV * 8 * 2
	layers := unsafe.Slice(e.eng.layers, nLayers)

	writeBytes := func(mtlBuf unsafe.Pointer, byteOff int, src []byte) error {
		if len(src) == 0 {
			return nil
		}
		p := C.gm_kv_buf_contents(mtlBuf)
		if p == nil {
			return fmt.Errorf("ImportSlotKV: nil Metal buffer contents")
		}
		dst := unsafe.Slice((*byte)(p), byteOff+len(src))
		copy(dst[byteOff:byteOff+len(src)], src)
		return nil
	}

	// Reject incompatible layouts before releasing any existing pages.
	for li, ls := range snap.Layers {
		isSliding, isQ4 := layers[li].isSliding != 0, layers[li].isQ4KV != 0
		if ls.IsSliding != isSliding || ls.IsQ4KV != isQ4 {
			return fmt.Errorf("ImportSlotKV: layer %d type mismatch (slide=%v/%v q4=%v/%v)",
				li, ls.IsSliding, isSliding, ls.IsQ4KV, isQ4)
		}
		if isSliding && SlidingTailCount(snap.SeqLen, snap.SlidingWindow) != SlidingTailCount(snap.SeqLen, int(e.eng.slidingWindow)) {
			return fmt.Errorf("ImportSlotKV: layer %d sliding tail length mismatch", li)
		}
	}

	if e.radixKV != nil {
		e.radixKV.ReleaseSlot(slot)
		if snap.SeqLen > 0 {
			if _, err := e.radixKV.EnsureBlocksForWrite(slot, snap.SeqLen); err != nil {
				e.uploadBlockTableLocked()
				return fmt.Errorf("ImportSlotKV: alloc paged blocks: %w", err)
			}
		}
		e.uploadBlockTableLocked()
	}

	for li := 0; li < nLayers; li++ {
		l := &layers[li]
		ls := snap.Layers[li]
		isSliding := l.isSliding != 0
		isQ4 := l.isQ4KV != 0
		if snap.SeqLen == 0 {
			continue
		}
		if isSliding {
			kPtr := C.gm_kv_buf_contents(unsafe.Pointer(l.kCache))
			vPtr := C.gm_kv_buf_contents(unsafe.Pointer(l.vCache))
			if kPtr == nil || vPtr == nil {
				return fmt.Errorf("ImportSlotKV: layer %d nil sliding KV buffer", li)
			}
			baseOff := slot * slotCapSlide * fp16RowBytes
			slotBytes := slotCapSlide * fp16RowBytes
			kSlot := unsafe.Slice((*byte)(kPtr), baseOff+slotBytes)[baseOff : baseOff+slotBytes]
			vSlot := unsafe.Slice((*byte)(vPtr), baseOff+slotBytes)[baseOff : baseOff+slotBytes]
			if err := ScatterSlidingRows(kSlot, ls.KCache, slotCapSlide, snap.SeqLen, snap.SlidingWindow, fp16RowBytes); err != nil {
				return err
			}
			if err := ScatterSlidingRows(vSlot, ls.VCache, slotCapSlide, snap.SeqLen, snap.SlidingWindow, fp16RowBytes); err != nil {
				return err
			}
		} else if isQ4 {
			if e.radixKV != nil {
				nBlk := (snap.SeqLen + PagedKVBlockSize - 1) / PagedKVBlockSize
				for lb := 0; lb < nBlk; lb++ {
					pb, ok := e.radixKV.SlotBlock(slot, lb)
					if !ok {
						return fmt.Errorf("ImportSlotKV: slot %d missing paged block %d", slot, lb)
					}
					rowStart := lb * PagedKVBlockSize
					rows := min(PagedKVBlockSize, snap.SeqLen-rowStart)
					physRow := int(pb) * PagedKVBlockSize
					cOff := physRow * q4CodeRowBytes
					sOff := physRow * q4ScaleRowBytes
					cLen := rows * q4CodeRowBytes
					sLen := rows * q4ScaleRowBytes
					if err := writeBytes(unsafe.Pointer(l.kCodes), cOff, ls.KCodes[rowStart*q4CodeRowBytes:rowStart*q4CodeRowBytes+cLen]); err != nil {
						return err
					}
					if err := writeBytes(unsafe.Pointer(l.kScales), sOff, ls.KScales[rowStart*q4ScaleRowBytes:rowStart*q4ScaleRowBytes+sLen]); err != nil {
						return err
					}
					if err := writeBytes(unsafe.Pointer(l.vCodes), cOff, ls.VCodes[rowStart*q4CodeRowBytes:rowStart*q4CodeRowBytes+cLen]); err != nil {
						return err
					}
					if err := writeBytes(unsafe.Pointer(l.vScales), sOff, ls.VScales[rowStart*q4ScaleRowBytes:rowStart*q4ScaleRowBytes+sLen]); err != nil {
						return err
					}
				}
			} else {
				cBase := slot * slotCapFull * q4CodeRowBytes
				sBase := slot * slotCapFull * q4ScaleRowBytes
				if err := writeBytes(unsafe.Pointer(l.kCodes), cBase, ls.KCodes); err != nil {
					return err
				}
				if err := writeBytes(unsafe.Pointer(l.kScales), sBase, ls.KScales); err != nil {
					return err
				}
				if err := writeBytes(unsafe.Pointer(l.vCodes), cBase, ls.VCodes); err != nil {
					return err
				}
				if err := writeBytes(unsafe.Pointer(l.vScales), sBase, ls.VScales); err != nil {
					return err
				}
			}
		} else {
			if e.radixKV != nil {
				nBlk := (snap.SeqLen + PagedKVBlockSize - 1) / PagedKVBlockSize
				for lb := 0; lb < nBlk; lb++ {
					pb, ok := e.radixKV.SlotBlock(slot, lb)
					if !ok {
						return fmt.Errorf("ImportSlotKV: slot %d missing paged block %d", slot, lb)
					}
					rowStart := lb * PagedKVBlockSize
					rows := min(PagedKVBlockSize, snap.SeqLen-rowStart)
					physRow := int(pb) * PagedKVBlockSize
					bOff := physRow * fp16RowBytes
					bLen := rows * fp16RowBytes
					if err := writeBytes(unsafe.Pointer(l.kCache), bOff, ls.KCache[rowStart*fp16RowBytes:rowStart*fp16RowBytes+bLen]); err != nil {
						return err
					}
					if err := writeBytes(unsafe.Pointer(l.vCache), bOff, ls.VCache[rowStart*fp16RowBytes:rowStart*fp16RowBytes+bLen]); err != nil {
						return err
					}
				}
			} else {
				base := slot * slotCapFull * fp16RowBytes
				if err := writeBytes(unsafe.Pointer(l.kCache), base, ls.KCache); err != nil {
					return err
				}
				if err := writeBytes(unsafe.Pointer(l.vCache), base, ls.VCache); err != nil {
					return err
				}
			}
		}
	}

	e.clearSingleLocked()
	e.slotSeqLens[slot] = snap.SeqLen
	if e.radixKV != nil {
		e.radixKV.SetSlotLen(slot, snap.SeqLen)
		e.uploadBlockTableLocked()
	}
	if e.msDFlashEnabledLocked() && slot < e.dflashGPU.MaxSlots() {
		e.dflashGPU.ResetSlotContext(slot)
	}
	return nil
}
