package museglimmer

import "encoding/binary"

// TransposeNVFP4Scales converts row-major NVFP4 scales [rows, cols/16]
// (viewed as [rows, cols/64] uint32 words, 4 UE4M3 group scales per uint32)
// into [cols/64, rows] uint32 words so warps fetch 128 contiguous bytes of
// scale data per K-step in a single coalesced cache line.
func TransposeNVFP4Scales(scales []byte, rows, cols int) []byte {
	if rows <= 0 || cols <= 0 || cols%64 != 0 || len(scales) != rows*(cols/16) {
		return nil
	}
	kBlocks := cols / 64
	out := make([]byte, len(scales))
	for r := 0; r < rows; r++ {
		for kb := 0; kb < kBlocks; kb++ {
			src := (r*kBlocks + kb) * 4
			dst := (kb*rows + r) * 4
			w := binary.LittleEndian.Uint32(scales[src : src+4])
			binary.LittleEndian.PutUint32(out[dst:dst+4], w)
		}
	}
	return out
}
