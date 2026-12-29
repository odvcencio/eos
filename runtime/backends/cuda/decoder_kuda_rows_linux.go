//go:build linux && cgo

package cuda

import (
	_ "embed"
	"fmt"
	"math"
	"strings"
)

//go:embed kuda_q4.ptx.gz
var kudaQ4PTX []byte

//go:embed kuda_rows.ptx.gz
var kudaRowsPTX []byte

const (
	kdQ4Base       = kdTQBase + kdTQCount
	kdQ4Multi      = kdMV + 1
	kdQ4Narrow     = kdQ4Multi + 1
	kdRowsBase     = kdQ4Base + kdQ4Narrow + 1
	kdRowsQ4       = 0
	kdRowsQ8       = 3
	kdRowsF32      = 6
	kdRowsExpandQ8 = 9
	kdRowsBias     = 10
	kdRowsExpandQ4 = 11
)

// Match CUDA's choice of 8 or 32 columns per lane before quantizing KV.
func (d *FastDecoderCUDA) canKudaQ4Wide(w fastDecoderWeightGPU, x, bias, out uint64) bool {
	return w.rows >= 1024 && d.canKudaQ4FP32(w, x, bias, out)
}

func (d *FastDecoderCUDA) canKudaQ4FP32(w fastDecoderWeightGPU, x, bias, out uint64) bool {
	return d.kudaQ4 != nil && w.kudaQ4Weight() &&
		x != 0 && out != 0 && (x|w.dataPtr)&15 == 0 && (bias|out)&3 == 0
}

type kudaWideOutput struct {
	w         *fastDecoderWeightGPU
	rows      int
	bias, out uint64
}

// Project one normalized input to Q/K/V or gate/up. Validate the entire
// group before launching so an ineligible projection can fall back safely.
func (d *FastDecoderCUDA) projectKudaQ4Group(stream uintptr, tokens int, projections ...kudaWideOutput) (bool, error) {
	if d.kudaQ4 == nil || tokens != 1 || len(d.activeLoRAs) != 0 || len(projections) < 2 || len(projections) > 3 {
		return false, nil
	}
	total := 0
	for _, p := range projections {
		if p.w.rows != p.rows || p.w.cols != d.cfg.HiddenSize || !d.canKudaQ4Wide(*p.w, d.dXNorm, p.bias, p.out) || p.rows > math.MaxInt32-total {
			return false, nil
		}
		total += p.rows
	}
	a, b := projections[0], projections[1]
	var c kudaWideOutput
	var w, s uint64
	if len(projections) == 3 {
		c = projections[2]
		w, s = c.w.dataPtr, c.w.scalesPtr
	}
	return true, d.launchKuda(stream, d.kudaQ4, kdQ4Multi, uint32((total+3)/4), 128, []fastTypedArg{
		fastPtrArg(a.w.dataPtr), fastPtrArg(a.w.scalesPtr), fastPtrArg(d.dXNorm), fastPtrArg(a.bias),
		fastPtrArg(a.out), fastIntArg(a.rows), fastIntArg(d.cfg.HiddenSize),
		fastPtrArg(b.w.dataPtr), fastPtrArg(b.w.scalesPtr), fastPtrArg(b.bias), fastPtrArg(b.out), fastIntArg(b.rows),
		fastPtrArg(w), fastPtrArg(s), fastPtrArg(c.bias), fastPtrArg(c.out), fastIntArg(c.rows),
	})
}

// Both paths consume even and odd byte lanes, activation scales and
// the FP32 half-group correction. Kuda uses one output row per warp.
func (d *FastDecoderCUDA) launchQ4(stream uintptr, native decInferKernelKind, grid, threads uint32, args []fastTypedArg) error {
	if d.kudaQ4 == nil {
		return d.mod.LaunchTyped1D(stream, int(native), grid, threads, args)
	}
	var entry int
	switch native {
	case dikQuantXQ464:
		entry = kdQuant
	case dikAddRMSNormQ4F32:
		entry = kdNormQuant
	case dikGemvQ4DP4A:
		entry = kdDot
	case dikGemvQKVQ4DP4A:
		entry, grid = kdQKVDot, grid*2
	case dikGemvGateUpSwiGLUQ4DP4A:
		entry, grid = kdGateDot, grid*2
	default:
		return fmt.Errorf("unknown Q4 projection kernel %d", native)
	}
	return d.launchKuda(stream, d.kudaQ4, entry, grid, threads, args)
}

// One warp owns a row of one token tile. Vector lanes may neither
// cross a scale group nor overread a packed row. Scalar lanes work for
// arbitrary widths, including the unused high nibble of an odd Q4 row.
func (w fastDecoderWeightGPU) kudaRowTile(x, bias, out uint64, tokens int) (entry int, grid uint32) {
	if tokens <= 0 || tokens > math.MaxInt32 || w.rows <= 0 || w.rows > math.MaxInt32 || w.cols <= 0 || w.cols > math.MaxInt32 ||
		x == 0 || out == 0 || w.dataPtr == 0 || (x|bias|out)&3 != 0 {
		return 0, 0
	}
	vector := x&15 == 0
	switch w.format {
	case "f32":
		if w.dataPtr&3 != 0 {
			return 0, 0
		}
		entry = kdRowsF32
		vector = vector && w.cols%4 == 0 && w.dataPtr&15 == 0
	case "q4", "q8":
		if w.scalesPtr == 0 || w.scalesPtr&3 != 0 || w.groupSize <= 0 || w.groupSize > math.MaxInt32 {
			return 0, 0
		}
		width := 8
		entry = kdRowsQ4
		if w.format == "q8" {
			width, entry = 4, kdRowsQ8
		}
		vector = vector && w.cols%width == 0 && w.groupSize%width == 0 && w.dataPtr&3 == 0
	default:
		return 0, 0
	}
	tile := 1
	if vector {
		tile = 2
		entry++
		if tokens > 2 {
			tile = 4
			entry++
		}
	}
	warps := ((int64(tokens) + int64(tile) - 1) / int64(tile)) * int64(w.rows)
	if warps > math.MaxInt32 {
		return 0, 0
	}
	return entry, uint32((warps + 3) / 4)
}

func (d *FastDecoderCUDA) kudaProject(stream uintptr, x uint64, w fastDecoderWeightGPU, bias, out uint64, tokens int) error {
	entry, grid := w.kudaRowTile(x, bias, out, tokens)
	if grid == 0 {
		return fmt.Errorf("invalid Kuda %s projection [%d,%d] for %d tokens", w.format, w.rows, w.cols, tokens)
	}
	group := w.groupSize
	if w.format == "f32" {
		group = 1
	}
	return d.launchKuda(stream, d.kudaRows, entry, grid, 128, []fastTypedArg{
		fastPtrArg(x), fastPtrArg(w.dataPtr), fastPtrArg(w.scalesPtr), fastPtrArg(bias), fastPtrArg(out),
		fastIntArg(tokens), fastIntArg(w.rows), fastIntArg(w.cols), fastIntArg(group),
	})
}

// A small difference in the prefill reduction can cross a quantization
// threshold on the first DP4A decode step. Match CUDA's pedantic FP32 GEMM
// for these prompts. For mixed weights, amortize unpacking over at least
// 64 tokens. Tensor Core, independent batch and single-token paths stay packed.
func (d *FastDecoderCUDA) canExpandPrefill(w fastDecoderWeightGPU, tokens int) bool {
	precision := d.q8DP4AWeights && w.format == "q8"
	mixed := d.mixedPrefill && tokens >= 64 && (w.format == "q4" || w.format == "q8")
	return (precision || mixed) && !d.prefillTQEnabled && len(d.activeLoRAs) == 0 && tokens > 1 &&
		w.groupSize == 64 && w.cols > 0 && w.cols%64 == 0 &&
		w.rows > 0 && w.rows <= math.MaxInt32/w.cols && w.rows <= math.MaxInt32/tokens &&
		w.dataPtr != 0 && w.scalesPtr != 0 && (w.dataPtr|w.scalesPtr)&3 == 0
}

func isCUDAOutOfMemory(err error) bool {
	return err != nil && strings.HasPrefix(err.Error(), "cuMemAlloc: CUDA_ERROR_OUT_OF_MEMORY")
}

func (d *FastDecoderCUDA) projectExpandedPrefill(stream uintptr, x uint64, w fastDecoderWeightGPU, bias, out uint64, tokens int) error {
	elems := w.rows * w.cols
	if err := d.ensureDWScratch(max(elems, d.maxQuantLayerElems)); err != nil {
		if d.mixedPrefill && isCUDAOutOfMemory(err) {
			// If there is no room for an extra FP32 matrix, keep using
			// packed rows for this decoder without retrying every layer.
			d.mixedPrefill = false
			return d.kudaProject(stream, x, w, bias, out, tokens)
		}
		return err
	}
	// Expansion counts packed words. The optional bias counts FP32 elements.
	entry, words := kdRowsExpandQ8, elems/4
	if w.format == "q4" {
		entry, words = kdRowsExpandQ4, elems/8
	}
	if err := d.launchKuda(stream, d.kudaRows, entry, uint32((words+255)/256), 256, []fastTypedArg{
		fastPtrArg(w.dataPtr), fastPtrArg(w.scalesPtr), fastPtrArg(d.dWScratch), fastIntArg(words),
	}); err != nil {
		return err
	}
	if err := d.lt.MatMulF32Pedantic(stream, x, d.dWScratch, out, tokens, w.rows, w.cols, false, true, 1, 0); err != nil {
		return err
	}
	if bias == 0 {
		return nil
	}
	n := tokens * w.rows
	return d.launchKuda(stream, d.kudaRows, kdRowsBias, uint32((n+255)/256), 256, []fastTypedArg{
		fastPtrArg(out), fastPtrArg(bias), fastIntArg(n), fastIntArg(w.rows),
	})
}

func (d *FastDecoderCUDA) canKudaQ8(w fastDecoderWeightGPU, x uint64) bool {
	return d.kudaQ8 != nil && w.format == "q8" && w.groupSize == 64 && w.cols%64 == 0 && (x|w.dataPtr)&15 == 0
}

// launchDualDot records one Kuda node per guidance branch. Shared
// weights and independent activation buffers follow the dual CUDA ABI.
// Keep DP4A active for both branches when single-token decoding uses it.
func (d *FastDecoderCUDA) launchDualDot(st *decB2TCState, stream uintptr, kind decB2TCKernelKind, grid, threads uint32, args []fastTypedArg) error {
	if d.kudaRows == nil {
		return st.mod.LaunchTyped1D(stream, int(kind), grid, threads, args)
	}
	// Q8 uses signed bytes and scales. Q4 adds a second byte lane and
	// the half-group correction. Both modules use the same entry order.
	m, lanes := d.kudaQ8, 2
	switch kind {
	case db2QuantXQ464, db2AddRMSNormQ4F32, db2GemvQKVQ4DP4A, db2GemvGateUpQ4DP4A, db2GemvQ4DP4A:
		m, lanes = d.kudaQ4, 4
	}
	if m == nil {
		return fmt.Errorf("missing Kuda dual projection module for %d", kind)
	}
	for branch := 0; branch < 2; branch++ {
		var buf [20]fastTypedArg
		a := buf[:0]
		activations := func(start int) []fastTypedArg {
			i := start + branch*lanes
			return args[i : i+lanes]
		}
		var entry int
		blocks := grid * 2 // one row per warp, instead of two
		switch kind {
		case db2QuantXQ464, db2QuantXQ864:
			entry = kdQuant
			cols := args[len(args)-1]
			blocks = (uint32(cols.ival) + 255) / 256
			a = append(a, args[branch])
			a = append(a, activations(2)...)
			a = append(a, cols)
		case db2AddRMSNormQ4F32, db2AddRMSNormQ8F32:
			entry, blocks = kdNormQuant, 1
			a = append(a, args[2*branch], args[2*branch+1], args[4], args[5+branch])
			a = append(a, activations(7)...)
			a = append(a, args[len(args)-2:]...)
		case db2GemvQKVQ4DP4A, db2GemvQKVQ8DP4A:
			entry = kdQKVDot
			a = append(a, args[:9]...) // three weight, scale, bias triples
			a = append(a, activations(9)...)
			start := 9 + 2*lanes + 3*branch
			a = append(a, args[start:start+3]...)
			a = append(a, args[len(args)-3:]...)
		case db2GemvGateUpQ4DP4A, db2GemvGateUpQ8DP4A:
			entry = kdGateDot
			a = append(a, args[:4]...)
			a = append(a, activations(4)...)
			a = append(a, args[4+2*lanes+branch])
			a = append(a, args[len(args)-2:]...)
		case db2GemvQ4DP4A, db2GemvQ8DP4A:
			entry = kdDot
			a = append(a, args[:2]...)
			a = append(a, activations(2)...)
			bias := 2 + 2*lanes
			a = append(a, args[bias], args[bias+1+branch])
			a = append(a, args[len(args)-2:]...)
		default:
			return fmt.Errorf("unknown dual projection kernel %d", kind)
		}
		if err := d.launchKuda(stream, m, entry, blocks, threads, a); err != nil {
			return err
		}
	}
	return nil
}
