package museglimmer

import (
	"bytes"
	"encoding/binary"
	"testing"
)

func TestEOSKV1RoundTripQ4AndFP16(t *testing.T) {
	makePattern := func(n int, seed byte) []byte {
		b := make([]byte, n)
		for i := range b {
			b[i] = byte((i*31 + int(seed)*17) & 0xff)
		}
		return b
	}

	t.Run("KV4_WrappedSliding", func(t *testing.T) {
		const (
			seqLen = 10
			sw     = 4
			nKV    = 2
			hd     = 128
		)
		slideRows := SlidingTailCount(seqLen, sw) // 4
		snap := &SlotKVSnapshot{
			NumLayers:     2,
			SeqLen:        seqLen,
			FirstToken:    42,
			FullKVBits:    4,
			NKV:           nKV,
			HeadDim:       hd,
			SlidingWindow: sw,
			Layers: []LayerKVSnapshot{
				{
					IsSliding: true,
					KCache:    makePattern(slideRows*nKV*hd*2, 1),
					VCache:    makePattern(slideRows*nKV*hd*2, 2),
				},
				{
					IsQ4KV:  true,
					KCodes:  makePattern(seqLen*nKV*64, 3),
					KScales: makePattern(seqLen*nKV*8*2, 4),
					VCodes:  makePattern(seqLen*nKV*64, 5),
					VScales: makePattern(seqLen*nKV*8*2, 6),
				},
			},
		}
		var buf bytes.Buffer
		if err := EncodeSlotKV(&buf, snap); err != nil {
			t.Fatalf("EncodeSlotKV: %v", err)
		}
		wantSize, err := snap.EncodedSize()
		if err != nil {
			t.Fatal(err)
		}
		if int64(buf.Len()) != wantSize {
			t.Fatalf("encoded len %d != %d", buf.Len(), wantSize)
		}
		if !bytes.Equal(buf.Bytes()[:8], []byte("EOSKV1\x00\x00")) {
			t.Fatalf("bad magic: %q", buf.Bytes()[:8])
		}
		got, err := DecodeSlotKV(&buf)
		if err != nil {
			t.Fatalf("DecodeSlotKV: %v", err)
		}
		if got.NumLayers != snap.NumLayers || got.SeqLen != snap.SeqLen || got.FirstToken != snap.FirstToken ||
			got.FullKVBits != snap.FullKVBits || got.NKV != snap.NKV || got.HeadDim != snap.HeadDim || got.SlidingWindow != snap.SlidingWindow {
			t.Fatalf("header mismatch: got %+v", got)
		}
		if !bytes.Equal(got.Layers[0].KCache, snap.Layers[0].KCache) || !bytes.Equal(got.Layers[0].VCache, snap.Layers[0].VCache) {
			t.Fatal("sliding layer mismatch")
		}
		if !bytes.Equal(got.Layers[1].KCodes, snap.Layers[1].KCodes) ||
			!bytes.Equal(got.Layers[1].KScales, snap.Layers[1].KScales) ||
			!bytes.Equal(got.Layers[1].VCodes, snap.Layers[1].VCodes) ||
			!bytes.Equal(got.Layers[1].VScales, snap.Layers[1].VScales) {
			t.Fatal("Q4 full layer mismatch")
		}
	})

	t.Run("KV16_AndCorruptionDetection", func(t *testing.T) {
		const (
			seqLen = 5
			sw     = 8
			nKV    = 2
			hd     = 128
		)
		snap := &SlotKVSnapshot{
			NumLayers:     2,
			SeqLen:        seqLen,
			FirstToken:    -1,
			FullKVBits:    16,
			NKV:           nKV,
			HeadDim:       hd,
			SlidingWindow: sw,
			Layers: []LayerKVSnapshot{
				{IsSliding: true, KCache: makePattern(seqLen*nKV*hd*2, 10), VCache: makePattern(seqLen*nKV*hd*2, 11)},
				{IsSliding: false, KCache: makePattern(seqLen*nKV*hd*2, 12), VCache: makePattern(seqLen*nKV*hd*2, 13)},
			},
		}
		var buf bytes.Buffer
		if err := EncodeSlotKV(&buf, snap); err != nil {
			t.Fatalf("EncodeSlotKV: %v", err)
		}
		raw := append([]byte(nil), buf.Bytes()...)
		got, err := DecodeSlotKV(bytes.NewReader(raw))
		if err != nil {
			t.Fatalf("DecodeSlotKV: %v", err)
		}
		if got.FirstToken != -1 {
			t.Fatalf("FirstToken=%d, want -1", got.FirstToken)
		}
		if !bytes.Equal(got.Layers[1].KCache, snap.Layers[1].KCache) {
			t.Fatal("FP16 full K mismatch")
		}

		// Flip a payload byte -> CRC32 must fail.
		badPayload := append([]byte(nil), raw...)
		badPayload[len(badPayload)-1] ^= 0x01
		if _, err := DecodeSlotKV(bytes.NewReader(badPayload)); err == nil {
			t.Fatal("expected CRC32 failure on corrupted payload")
		}

		// Flip header FirstToken -> CRC32 must fail.
		badHdr := append([]byte(nil), raw...)
		binary.LittleEndian.PutUint32(badHdr[16:20], 999)
		if _, err := DecodeSlotKV(bytes.NewReader(badHdr)); err == nil {
			t.Fatal("expected CRC32 failure on corrupted header")
		}

		// Flip magic -> magic error.
		badMagic := append([]byte(nil), raw...)
		badMagic[0] = 'X'
		if _, err := DecodeSlotKV(bytes.NewReader(badMagic)); err == nil {
			t.Fatal("expected magic error")
		}
	})
}

func TestLinearizeAndScatterSlidingDifferentCaps(t *testing.T) {
	// Source ring cap=6, destination ring cap=10, slidingWindow=4, seqLen=11.
	// Active positions are [7, 8, 9, 10].
	const (
		srcCap   = 6
		dstCap   = 10
		window   = 4
		seqLen   = 11
		rowBytes = 8
	)
	srcRing := make([]byte, srcCap*rowBytes)
	for pos := seqLen - window; pos < seqLen; pos++ {
		slot := pos % srcCap
		for j := 0; j < rowBytes; j++ {
			srcRing[slot*rowBytes+j] = byte(pos*10 + j)
		}
	}
	lin, err := LinearizeSlidingRows(srcRing, srcCap, seqLen, window, rowBytes)
	if err != nil {
		t.Fatalf("LinearizeSlidingRows: %v", err)
	}
	if len(lin) != window*rowBytes {
		t.Fatalf("lin len=%d, want %d", len(lin), window*rowBytes)
	}
	dstRing := make([]byte, dstCap*rowBytes)
	if err := ScatterSlidingRows(dstRing, lin, dstCap, seqLen, window, rowBytes); err != nil {
		t.Fatalf("ScatterSlidingRows: %v", err)
	}
	for pos := seqLen - window; pos < seqLen; pos++ {
		dSlot := pos % dstCap
		for j := 0; j < rowBytes; j++ {
			want := byte(pos*10 + j)
			got := dstRing[dSlot*rowBytes+j]
			if got != want {
				t.Fatalf("pos=%d dstSlot=%d byte=%d: got=%d want=%d", pos, dSlot, j, got, want)
			}
		}
	}
}
