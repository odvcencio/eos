package museglimmer

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"hash/crc32"
	"io"
)

// EOSKV1 Q4 Layout Verification (CUDA vs Metal):
//
// Byte-for-byte inspection of:
//   - CUDA:  runtime/museglimmer/glimmer_gpu_ops_linux.go
//            (glimmer_q4_pack4 / glimmer_q4_unpack4 / glimmer_q4_write_kv_warp /
//             glimmer_qk_norm_rope_kv_append_q4_multislot)
//   - Metal: runtime/backends/metal/muse_glimmer.metal
//            (glimmer_metal_q4_pack4 / glimmer_metal_q4_unpack4 /
//             glimmer_append_q4_head / glimmer_metal_qk_norm_rope_kv_append_q4_slots)
//
// Finding: BOTH backends use a 100% BYTE-FOR-BYTE IDENTICAL symmetric Q4 KV layout:
//   - Group size: 16 elements (8 groups per 128-element head).
//   - No min/zero-point array (symmetric around 0 with +8 nibble bias).
//   - Scale: IEEE 754 binary16 little-endian uint16 (`m / 7.0`), stored at
//     `slot * (nKV * 8) + head * 8 + grp` (16 bytes per head per token row).
//   - Codes: 4-bit unsigned nibbles `q + 8` (`q in [-7..+7]`), packed 2 per byte
//     (low nibble = even element, high nibble = odd element), stored at
//     `slot * (nKV * 64) + head * 64 + (lane << 1)` (64 bytes per head per token row).
//   - Therefore EOSKV1 carries canonical Q4 bytes directly with ZERO transcoding
//     required between CUDA (x86_64 LE) and Metal (arm64 LE).

const (
	eosKV1HeaderSize = 48
	eosKV1FlagSlide  = 1 << 0
	eosKV1FlagQ4     = 1 << 1
	// Max EOSKV1 payload safety cap (16 GiB).
	eosKV1MaxPayloadBytes = 16 << 30
)

// EOSKV1Magic is the 8-byte wire magic header for cross-vendor KV snapshots.
var EOSKV1Magic = [8]byte{'E', 'O', 'S', 'K', 'V', '1', 0, 0}

// SlotKVExporter captures the resident KV cache for a serving slot into a portable snapshot.
type SlotKVExporter interface {
	ExportSlotKV(slot int, firstTok int) (*SlotKVSnapshot, error)
}

// SlotKVImporter loads a portable KV snapshot into a destination serving slot.
type SlotKVImporter interface {
	ImportSlotKV(slot int, snap *SlotKVSnapshot) error
}

// LayerKVSnapshot holds one layer's serialized KV state.
//
// For full-attention Q4 layers (IsQ4KV=true):
//   - KCodes, VCodes: [SeqLen * NKV * 64] bytes
//   - KScales, VScales: [SeqLen * NKV * 8 * 2] bytes
//
// For full-attention FP16 layers (IsSliding=false, IsQ4KV=false):
//   - KCache, VCache: [SeqLen * NKV * HeadDim * 2] bytes
//
// For sliding-window FP16 layers (IsSliding=true):
//   - KCache, VCache: linearized active tail [count * NKV * HeadDim * 2] bytes,
//     where count = min(SeqLen, SlidingWindow) and row i represents logical position
//     startPos + i (startPos = SeqLen - count). Importers scatter row i to
//     (startPos + i) % dstSlotCapSlide, independent of ring slack.
type LayerKVSnapshot struct {
	IsSliding bool
	IsQ4KV    bool
	KCodes    []byte
	KScales   []byte
	VCodes    []byte
	VScales   []byte
	KCache    []byte
	VCache    []byte
}

// SlotKVSnapshot is a backend-independent snapshot of one slot's full + sliding KV state.
type SlotKVSnapshot struct {
	NumLayers     int
	SeqLen        int
	FirstToken    int
	FullKVBits    int // 4 or 16
	NKV           int
	HeadDim       int
	SlidingWindow int
	Layers        []LayerKVSnapshot
}

// SlidingTailCount returns the number of linearized active rows for a sliding-window layer.
func SlidingTailCount(seqLen, slidingWindow int) int {
	if seqLen <= 0 {
		return 0
	}
	if slidingWindow > 0 && seqLen > slidingWindow {
		return slidingWindow
	}
	return seqLen
}

// RingSegments returns up to 2 contiguous [startRow, rowCount) segments in a ring buffer
// of capacity ringCap covering logical positions [startPos, startPos+count).
func RingSegments(ringCap, startPos, count int) (starts [2]int, lens [2]int, n int) {
	if count <= 0 || ringCap <= 0 {
		return starts, lens, 0
	}
	startRing := startPos % ringCap
	if startRing < 0 {
		startRing += ringCap
	}
	first := ringCap - startRing
	if first > count {
		first = count
	}
	second := count - first
	starts[0] = startRing
	lens[0] = first
	n = 1
	if second > 0 {
		starts[1] = 0
		lens[1] = second
		n = 2
	}
	return starts, lens, n
}

// LinearizeSlidingRows extracts the active tail [seqLen-count .. seqLen) from a circular
// sliding-window buffer into a flat slice of count * rowBytes bytes.
func LinearizeSlidingRows(src []byte, srcCap, seqLen, window, rowBytes int) ([]byte, error) {
	count := SlidingTailCount(seqLen, window)
	if count == 0 {
		return nil, nil
	}
	if rowBytes <= 0 || srcCap < count {
		return nil, fmt.Errorf("LinearizeSlidingRows: srcCap=%d < active count=%d (rowBytes=%d)", srcCap, count, rowBytes)
	}
	if len(src) < srcCap*rowBytes {
		return nil, fmt.Errorf("LinearizeSlidingRows: src len %d < %d", len(src), srcCap*rowBytes)
	}
	startPos := seqLen - count
	dst := make([]byte, count*rowBytes)
	starts, lens, nSeg := RingSegments(srcCap, startPos, count)
	off := 0
	for i := 0; i < nSeg; i++ {
		sByte := starts[i] * rowBytes
		nByte := lens[i] * rowBytes
		copy(dst[off:off+nByte], src[sByte:sByte+nByte])
		off += nByte
	}
	return dst, nil
}

// ScatterSlidingRows writes linearized active tail rows [seqLen-count .. seqLen) into
// a circular destination buffer of capacity dstCap at (startPos + i) % dstCap.
func ScatterSlidingRows(dst, src []byte, dstCap, seqLen, window, rowBytes int) error {
	count := SlidingTailCount(seqLen, window)
	if count == 0 {
		return nil
	}
	if rowBytes <= 0 || dstCap < count {
		return fmt.Errorf("ScatterSlidingRows: dstCap=%d < active count=%d (rowBytes=%d)", dstCap, count, rowBytes)
	}
	if len(src) != count*rowBytes {
		return fmt.Errorf("ScatterSlidingRows: src len %d != %d", len(src), count*rowBytes)
	}
	if len(dst) < dstCap*rowBytes {
		return fmt.Errorf("ScatterSlidingRows: dst len %d < %d", len(dst), dstCap*rowBytes)
	}
	startPos := seqLen - count
	starts, lens, nSeg := RingSegments(dstCap, startPos, count)
	off := 0
	for i := 0; i < nSeg; i++ {
		dByte := starts[i] * rowBytes
		nByte := lens[i] * rowBytes
		copy(dst[dByte:dByte+nByte], src[off:off+nByte])
		off += nByte
	}
	return nil
}

func (s *SlotKVSnapshot) layerRowCount(l LayerKVSnapshot) int {
	if l.IsSliding {
		return SlidingTailCount(s.SeqLen, s.SlidingWindow)
	}
	return s.SeqLen
}

// Validate checks header fields and exact per-layer buffer lengths.
func (s *SlotKVSnapshot) Validate() error {
	if s == nil {
		return fmt.Errorf("eoskv1: nil snapshot")
	}
	if s.NumLayers <= 0 {
		return fmt.Errorf("eoskv1: invalid NumLayers=%d", s.NumLayers)
	}
	if s.SeqLen < 0 {
		return fmt.Errorf("eoskv1: invalid SeqLen=%d", s.SeqLen)
	}
	if s.FullKVBits != 4 && s.FullKVBits != 16 {
		return fmt.Errorf("eoskv1: invalid FullKVBits=%d (want 4 or 16)", s.FullKVBits)
	}
	if s.NKV <= 0 || s.HeadDim <= 0 {
		return fmt.Errorf("eoskv1: invalid NKV=%d HeadDim=%d", s.NKV, s.HeadDim)
	}
	if s.SlidingWindow < 0 {
		return fmt.Errorf("eoskv1: invalid SlidingWindow=%d", s.SlidingWindow)
	}
	if len(s.Layers) != s.NumLayers {
		return fmt.Errorf("eoskv1: len(Layers)=%d != NumLayers=%d", len(s.Layers), s.NumLayers)
	}
	kvRowBytes := s.NKV * s.HeadDim * 2
	q4CodeRowBytes := s.NKV * 64
	q4ScaleRowBytes := s.NKV * 8 * 2
	for i, l := range s.Layers {
		rows := s.layerRowCount(l)
		if l.IsQ4KV {
			if l.IsSliding {
				return fmt.Errorf("eoskv1: layer %d cannot be both sliding and Q4 KV", i)
			}
			if s.FullKVBits != 4 {
				return fmt.Errorf("eoskv1: layer %d is Q4 KV but FullKVBits=%d", i, s.FullKVBits)
			}
			if s.HeadDim != 128 {
				return fmt.Errorf("eoskv1: layer %d Q4 KV requires headDim=128, got %d", i, s.HeadDim)
			}
			wantC := rows * q4CodeRowBytes
			wantS := rows * q4ScaleRowBytes
			if len(l.KCodes) != wantC || len(l.VCodes) != wantC || len(l.KScales) != wantS || len(l.VScales) != wantS {
				return fmt.Errorf("eoskv1: layer %d Q4 buffer len mismatch (codes=%d/%d want %d, scales=%d/%d want %d)",
					i, len(l.KCodes), len(l.VCodes), wantC, len(l.KScales), len(l.VScales), wantS)
			}
		} else {
			want := rows * kvRowBytes
			if len(l.KCache) != want || len(l.VCache) != want {
				return fmt.Errorf("eoskv1: layer %d FP16 buffer len mismatch (k=%d v=%d want %d)",
					i, len(l.KCache), len(l.VCache), want)
			}
		}
	}
	return nil
}

// EncodedSize returns the exact byte length produced by EncodeSlotKV for s.
func (s *SlotKVSnapshot) EncodedSize() (int64, error) {
	if err := s.Validate(); err != nil {
		return 0, err
	}
	var payload uint64
	for _, l := range s.Layers {
		payload += 5 // flags (1) + rowCount (4)
		if l.IsQ4KV {
			payload += uint64(len(l.KCodes) + len(l.KScales) + len(l.VCodes) + len(l.VScales))
		} else {
			payload += uint64(len(l.KCache) + len(l.VCache))
		}
	}
	return int64(eosKV1HeaderSize) + int64(payload), nil
}

// EncodeSlotKV serializes snap in the EOSKV1 binary wire format with IEEE CRC32 integrity.
// CRC32 covers header bytes [0..44] followed by all payload bytes.
func EncodeSlotKV(w io.Writer, snap *SlotKVSnapshot) error {
	if err := snap.Validate(); err != nil {
		return err
	}
	var payloadLen uint64
	for _, l := range snap.Layers {
		payloadLen += 5
		if l.IsQ4KV {
			payloadLen += uint64(len(l.KCodes) + len(l.KScales) + len(l.VCodes) + len(l.VScales))
		} else {
			payloadLen += uint64(len(l.KCache) + len(l.VCache))
		}
	}
	if payloadLen > eosKV1MaxPayloadBytes {
		return fmt.Errorf("eoskv1: payload %d exceeds max %d", payloadLen, uint64(eosKV1MaxPayloadBytes))
	}

	var hdr [eosKV1HeaderSize]byte
	copy(hdr[0:8], EOSKV1Magic[:])
	binary.LittleEndian.PutUint32(hdr[8:12], uint32(snap.NumLayers))
	binary.LittleEndian.PutUint32(hdr[12:16], uint32(snap.SeqLen))
	binary.LittleEndian.PutUint32(hdr[16:20], uint32(int32(snap.FirstToken)))
	binary.LittleEndian.PutUint32(hdr[20:24], uint32(snap.FullKVBits))
	binary.LittleEndian.PutUint32(hdr[24:28], uint32(snap.NKV))
	binary.LittleEndian.PutUint32(hdr[28:32], uint32(snap.HeadDim))
	binary.LittleEndian.PutUint32(hdr[32:36], uint32(snap.SlidingWindow))
	binary.LittleEndian.PutUint64(hdr[36:44], payloadLen)

	h := crc32.NewIEEE()
	_, _ = h.Write(hdr[0:44])

	var layerHdr [5]byte
	for _, l := range snap.Layers {
		var flags byte
		if l.IsSliding {
			flags |= eosKV1FlagSlide
		}
		if l.IsQ4KV {
			flags |= eosKV1FlagQ4
		}
		layerHdr[0] = flags
		binary.LittleEndian.PutUint32(layerHdr[1:5], uint32(snap.layerRowCount(l)))
		_, _ = h.Write(layerHdr[:])
		if l.IsQ4KV {
			_, _ = h.Write(l.KCodes)
			_, _ = h.Write(l.KScales)
			_, _ = h.Write(l.VCodes)
			_, _ = h.Write(l.VScales)
		} else {
			_, _ = h.Write(l.KCache)
			_, _ = h.Write(l.VCache)
		}
	}
	binary.LittleEndian.PutUint32(hdr[44:48], h.Sum32())

	if _, err := w.Write(hdr[:]); err != nil {
		return fmt.Errorf("eoskv1: write header: %w", err)
	}
	for i, l := range snap.Layers {
		var flags byte
		if l.IsSliding {
			flags |= eosKV1FlagSlide
		}
		if l.IsQ4KV {
			flags |= eosKV1FlagQ4
		}
		layerHdr[0] = flags
		binary.LittleEndian.PutUint32(layerHdr[1:5], uint32(snap.layerRowCount(l)))
		if _, err := w.Write(layerHdr[:]); err != nil {
			return fmt.Errorf("eoskv1: write layer %d header: %w", i, err)
		}
		var chunks [][]byte
		if l.IsQ4KV {
			chunks = [][]byte{l.KCodes, l.KScales, l.VCodes, l.VScales}
		} else {
			chunks = [][]byte{l.KCache, l.VCache}
		}
		for _, ch := range chunks {
			if len(ch) == 0 {
				continue
			}
			if _, err := w.Write(ch); err != nil {
				return fmt.Errorf("eoskv1: write layer %d payload: %w", i, err)
			}
		}
	}
	return nil
}

// DecodeSlotKV reads and validates an EOSKV1 binary stream, verifying magic, sizes, and CRC32.
func DecodeSlotKV(r io.Reader) (*SlotKVSnapshot, error) {
	var hdr [eosKV1HeaderSize]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		return nil, fmt.Errorf("eoskv1: read header: %w", err)
	}
	if !bytes.Equal(hdr[0:8], EOSKV1Magic[:]) {
		return nil, fmt.Errorf("eoskv1: bad magic %q", hdr[0:8])
	}
	numLayers := int(binary.LittleEndian.Uint32(hdr[8:12]))
	seqLen := int(binary.LittleEndian.Uint32(hdr[12:16]))
	firstTok := int(int32(binary.LittleEndian.Uint32(hdr[16:20])))
	fullKVBits := int(binary.LittleEndian.Uint32(hdr[20:24]))
	nKV := int(binary.LittleEndian.Uint32(hdr[24:28]))
	headDim := int(binary.LittleEndian.Uint32(hdr[28:32]))
	slidingWindow := int(binary.LittleEndian.Uint32(hdr[32:36]))
	payloadLen := binary.LittleEndian.Uint64(hdr[36:44])
	wantCRC := binary.LittleEndian.Uint32(hdr[44:48])

	if numLayers <= 0 || seqLen < 0 || (fullKVBits != 4 && fullKVBits != 16) || nKV <= 0 || headDim <= 0 || slidingWindow < 0 {
		return nil, fmt.Errorf("eoskv1: invalid header fields (layers=%d seq=%d bits=%d nKV=%d headDim=%d sw=%d)",
			numLayers, seqLen, fullKVBits, nKV, headDim, slidingWindow)
	}
	if payloadLen > eosKV1MaxPayloadBytes {
		return nil, fmt.Errorf("eoskv1: payload %d exceeds max %d", payloadLen, uint64(eosKV1MaxPayloadBytes))
	}

	h := crc32.NewIEEE()
	_, _ = h.Write(hdr[0:44])
	tr := io.TeeReader(io.LimitReader(r, int64(payloadLen)), h)

	snap := &SlotKVSnapshot{
		NumLayers:     numLayers,
		SeqLen:        seqLen,
		FirstToken:    firstTok,
		FullKVBits:    fullKVBits,
		NKV:           nKV,
		HeadDim:       headDim,
		SlidingWindow: slidingWindow,
		Layers:        make([]LayerKVSnapshot, numLayers),
	}

	kvRowBytes := nKV * headDim * 2
	q4CodeRowBytes := nKV * 64
	q4ScaleRowBytes := nKV * 8 * 2
	var readBytes uint64
	var layerHdr [5]byte
	for i := 0; i < numLayers; i++ {
		if _, err := io.ReadFull(tr, layerHdr[:]); err != nil {
			return nil, fmt.Errorf("eoskv1: read layer %d header: %w", i, err)
		}
		readBytes += 5
		flags := layerHdr[0]
		rowCount := int(binary.LittleEndian.Uint32(layerHdr[1:5]))
		l := LayerKVSnapshot{
			IsSliding: (flags & eosKV1FlagSlide) != 0,
			IsQ4KV:    (flags & eosKV1FlagQ4) != 0,
		}
		wantRows := snap.layerRowCount(l)
		if rowCount != wantRows {
			return nil, fmt.Errorf("eoskv1: layer %d rowCount=%d, want %d", i, rowCount, wantRows)
		}
		if l.IsQ4KV {
			if l.IsSliding || fullKVBits != 4 || headDim != 128 {
				return nil, fmt.Errorf("eoskv1: layer %d invalid Q4 flags (slide=%v bits=%d headDim=%d)", i, l.IsSliding, fullKVBits, headDim)
			}
			cLen := rowCount * q4CodeRowBytes
			sLen := rowCount * q4ScaleRowBytes
			need := uint64(2*cLen + 2*sLen)
			if readBytes+need > payloadLen {
				return nil, fmt.Errorf("eoskv1: layer %d Q4 truncated (need %d, remaining %d)", i, need, payloadLen-readBytes)
			}
			var err error
			if l.KCodes, err = readExactBytes(tr, cLen); err != nil {
				return nil, fmt.Errorf("eoskv1: layer %d kCodes: %w", i, err)
			}
			if l.KScales, err = readExactBytes(tr, sLen); err != nil {
				return nil, fmt.Errorf("eoskv1: layer %d kScales: %w", i, err)
			}
			if l.VCodes, err = readExactBytes(tr, cLen); err != nil {
				return nil, fmt.Errorf("eoskv1: layer %d vCodes: %w", i, err)
			}
			if l.VScales, err = readExactBytes(tr, sLen); err != nil {
				return nil, fmt.Errorf("eoskv1: layer %d vScales: %w", i, err)
			}
			readBytes += need
		} else {
			bLen := rowCount * kvRowBytes
			need := uint64(2 * bLen)
			if readBytes+need > payloadLen {
				return nil, fmt.Errorf("eoskv1: layer %d FP16 truncated (need %d, remaining %d)", i, need, payloadLen-readBytes)
			}
			var err error
			if l.KCache, err = readExactBytes(tr, bLen); err != nil {
				return nil, fmt.Errorf("eoskv1: layer %d kCache: %w", i, err)
			}
			if l.VCache, err = readExactBytes(tr, bLen); err != nil {
				return nil, fmt.Errorf("eoskv1: layer %d vCache: %w", i, err)
			}
			readBytes += need
		}
		snap.Layers[i] = l
	}
	if readBytes != payloadLen {
		return nil, fmt.Errorf("eoskv1: payload length mismatch read=%d header=%d", readBytes, payloadLen)
	}
	if gotCRC := h.Sum32(); gotCRC != wantCRC {
		return nil, fmt.Errorf("eoskv1: CRC32 mismatch got=0x%08x want=0x%08x", gotCRC, wantCRC)
	}
	if err := snap.Validate(); err != nil {
		return nil, err
	}
	return snap, nil
}

func readExactBytes(r io.Reader, n int) ([]byte, error) {
	if n == 0 {
		return nil, nil
	}
	buf := make([]byte, n)
	if _, err := io.ReadFull(r, buf); err != nil {
		return nil, err
	}
	return buf, nil
}
