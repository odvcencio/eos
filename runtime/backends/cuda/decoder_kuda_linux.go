//go:build linux && cgo

package cuda

import (
	_ "embed"
	"fmt"
	"math"
	"os"
	"strconv"
)

//go:embed kuda_attention.ptx.gz
var kudaAttentionPTX []byte

//go:embed kuda_projection.ptx.gz
var kudaProjectionPTX []byte

//go:embed kuda_q8.ptx.gz
var kudaQ8PTX []byte

// Entry indices in the modules. Keep the vectors in loadKudaDecoder
// in the same order. Modules are resolved before any graph recording.
const (
	kdMatvec = iota
	kdGate
	kdNorm
	kdAddNorm
	kdOpsCount
)
const (
	kdCache = iota
	kdAttention
	kdPrefill
	kdAppend
	kdAttentionQ8
	kdAttnCount
)

func (c FastDecoderConfig) kudaHeads() bool {
	nq, nk := c.NumAttentionHeads, c.NumKeyValueHeads
	return (c.HeadDim == 64 || c.HeadDim == 128) &&
		nq > 0 && nk > 0 && nq%nk == 0 && nq <= math.MaxInt32-nk &&
		nk <= math.MaxUint32/(4*c.HeadDim)
}

func (d *FastDecoderCUDA) loadKudaDecoder() error {
	mode := os.Getenv("EOS_KUDA")
	d.kudaTQEnabled = mode == "all" || mode == "turboquant"
	// A decoder's loaded module must agree with every cache it owns.
	mse := os.Getenv("EOS_KUDA_TQ_MSE")
	d.kudaTQMixed4 = d.kudaTQEnabled && mse == "mixed4"
	d.kudaTQBalanced = d.kudaTQEnabled && (mse == "balanced" || d.kudaTQMixed4)
	d.kudaTQMSE = d.kudaTQEnabled && (mse == "1" || d.kudaTQBalanced)
	if mode != "all" {
		return nil
	}
	load := func(dst **fastCustomModule, packed []byte, label string, names ...string) error {
		ptx, err := decompressPTX(packed)
		if err != nil {
			return err
		}
		m, err := newFastCustomModule(d.rt, ptx, names, true)
		if err != nil {
			return fmt.Errorf("load Kuda %s kernels: %w", label, err)
		}
		*dst = m
		return nil
	}
	if err := load(&d.kudaOps, kudaLoopedPTX, "decoder", "eos_q4_matvec", "eos_q4_gate", "eos_rms4", "eos_add_rms4"); err != nil {
		return err
	}
	if d.rt.ptr.major >= 8 {
		if err := load(&d.kudaTC, kudaProjectionPTX, "projection",
			"kd_tc_q4_32", "kd_tc_q8_32", "kd_tc_f32_32",
			"kd_tc_q4_64", "kd_tc_q8_64", "kd_tc_f32_64"); err != nil {
			return err
		}
	}
	if err := load(&d.kudaRows, kudaRowsPTX, "row projection",
		"kd_rows_q4_1", "kd_rows_q4_2", "kd_rows_q4_4",
		"kd_rows_q8_1", "kd_rows_q8_2", "kd_rows_q8_4",
		"kd_rows_f32_1", "kd_rows_f32_2", "kd_rows_f32_4",
		"kd_rows_expand_q8_64", "kd_rows_add_bias", "kd_rows_expand_q4_64"); err != nil {
		return err
	}
	if d.hasWeightFormat("q4") {
		if err := load(&d.kudaQ4, kudaQ4PTX, "Q4",
			"kd_q4_quant", "kd_q4_add_norm", "kd_q4_dp4a", "kd_q4_qkv_dp4a", "kd_q4_gate_dp4a", "kd_q4_mv32", "kd_q4_multi32", "kd_q4_mv8"); err != nil {
			return err
		}
	}
	if d.hasWeightFormat("q8") {
		if err := load(&d.kudaQ8, kudaQ8PTX, "Q8",
			"kd_q8_quant", "kd_q8_add_norm", "kd_q8_dp4a", "kd_q8_qkv_dp4a", "kd_q8_gate_dp4a",
			"kd_q8_mv", "kd_q8_mv4", "kd_q8_qkv", "kd_q8_gate"); err != nil {
			return err
		}
	}
	if d.cfg.kudaHeads() {
		width := strconv.Itoa(d.cfg.HeadDim)
		names := []string{"kd_rope_cache_" + width, "kd_attention_" + width, "kd_prefill_" + width, "kd_append_" + width}
		if d.cfg.HeadDim == 128 {
			names = append(names, "kd_attention_q8_128")
		}
		return load(&d.kudaAttn, kudaAttentionPTX, "attention", names...)
	}
	return nil
}

// Track direct launches and graph construction, never device replay.
// This lets parity tests distinguish actual kernels from CUDA fallbacks.
func (d *FastDecoderCUDA) launchKuda(stream uintptr, m *fastCustomModule, entry int, grid, threads uint32, args []fastTypedArg) error {
	if err := m.LaunchTyped1D(stream, entry, grid, threads, args); err != nil {
		return err
	}
	switch m {
	case d.kudaAttn:
		entry += kdOpsCount
	case d.kudaTC:
		entry += kdTCBase
	case d.kudaQ8:
		entry += kdQ8Base
	case d.kudaQ4:
		entry += kdQ4Base
	case d.kudaRows:
		entry += kdRowsBase
	case d.kudaTQ:
		entry += kdTQBase
	}
	d.kudaSubmitted |= 1 << entry
	return nil
}

func (d *FastDecoderCUDA) decodeNorm(stream uintptr, delta, weight, out uint64) error {
	n, eps := d.cfg.HiddenSize, d.cfg.RMSNormEps
	if d.kudaOps != nil && n > 0 && n <= math.MaxInt32 && n%4 == 0 && (d.dX|delta|weight|out)&15 == 0 && eps > 0 {
		if delta == 0 {
			return d.launchKuda(stream, d.kudaOps, kdNorm, 1, 256, []fastTypedArg{
				fastPtrArg(d.dX), fastPtrArg(weight), fastPtrArg(out),
				fastFloatArg(float32(n)), fastFloatArg(eps), fastIntArg(n / 4),
			})
		}
		return d.launchKuda(stream, d.kudaOps, kdAddNorm, 1, 256, []fastTypedArg{
			fastPtrArg(d.dX), fastPtrArg(delta), fastPtrArg(weight), fastPtrArg(out),
			fastFloatArg(float32(n)), fastFloatArg(eps), fastIntArg(n / 4),
		})
	}
	if delta == 0 {
		return d.kernels.RMSNormFwd(stream, d.dX, weight, out, 0, 1, n, eps, false)
	}
	return d.mod.LaunchTyped1D(stream, int(dikAddRMSNormF32), 1, 256, []fastTypedArg{
		fastPtrArg(d.dX), fastPtrArg(delta), fastPtrArg(weight), fastPtrArg(out),
		fastIntArg(n), fastFloatArg(eps),
	})
}

// Both launches read the same device position. Pass the logical layer's
// cache addresses even when multiple layers share the same projections.
func (d *FastDecoderCUDA) kudaAppend(stream uintptr, layer *fastDecoderLayerGPU, k, v uint64, capacity int) error {
	return d.kudaAppendAt(stream, layer, d.dQ, d.dK, d.dV, d.dPos, k, v, capacity)
}

func (d *FastDecoderCUDA) kudaAppendAt(stream uintptr, layer *fastDecoderLayerGPU, q, key, value, pos, k, v uint64, capacity int) error {
	nq, nk := d.cfg.NumAttentionHeads, d.cfg.NumKeyValueHeads
	return d.launchKuda(stream, d.kudaAttn, kdCache, uint32((nq+nk+3)/4), 128, []fastTypedArg{
		fastPtrArg(q), fastPtrArg(key), fastPtrArg(value), fastPtrArg(k), fastPtrArg(v),
		fastPtrArg(layer.qNorm), fastPtrArg(layer.kNorm), fastPtrArg(d.cosTable), fastPtrArg(d.sinTable),
		fastPtrArg(pos), fastIntArg(nq), fastIntArg(nk), fastIntArg(capacity), fastFloatArg(d.cfg.RMSNormEps),
	})
}

func (d *FastDecoderCUDA) kudaAttend(stream uintptr, k, v uint64, capacity, window int, scale float32) error {
	return d.kudaAttendAt(stream, d.dQ, d.dAttnOut, d.dPos, k, v, capacity, window, scale)
}

// The fused Q8 entry writes both the float result and groups of 64
// signed bytes with FP32 scales. Its position comes from the replayed graph.
func (d *FastDecoderCUDA) kudaAttendQ8(stream uintptr, k, v uint64, capacity, window int, scale float32) error {
	nq, nk := d.cfg.NumAttentionHeads, d.cfg.NumKeyValueHeads
	return d.launchKuda(stream, d.kudaAttn, kdAttentionQ8, uint32(nq), 256, []fastTypedArg{
		fastPtrArg(d.dQX8), fastPtrArg(d.dQXS),
		fastPtrArg(d.dQ), fastPtrArg(k), fastPtrArg(v), fastPtrArg(d.dAttnOut), fastPtrArg(d.dPos),
		fastIntArg(nq / nk), fastIntArg(nk), fastIntArg(capacity), fastFloatArg(scale), fastIntArg(min(window, capacity)),
	})
}

func (d *FastDecoderCUDA) kudaAttendAt(stream uintptr, q, out, pos, k, v uint64, capacity, window int, scale float32) error {
	nq, nk := d.cfg.NumAttentionHeads, d.cfg.NumKeyValueHeads
	return d.launchKuda(stream, d.kudaAttn, kdAttention, uint32(nq), 256, []fastTypedArg{
		fastPtrArg(q), fastPtrArg(k), fastPtrArg(v), fastPtrArg(out), fastPtrArg(pos),
		fastIntArg(nq / nk), fastIntArg(nk), fastIntArg(capacity), fastFloatArg(scale), fastIntArg(min(window, capacity)),
	})
}

// A block reads one KV head for four adjacent queries of the same
// head. PTX uses 32-bit byte strides and 64-bit row addresses.
func (c FastDecoderConfig) kudaPrefillGrid(start, count, capacity int) uint32 {
	if !c.kudaHeads() || count < 2 || start < 0 || capacity > math.MaxInt32 || count > capacity || start > capacity-count ||
		c.NumAttentionHeads > math.MaxUint32/(4*c.HeadDim) {
		return 0
	}
	blocks := ((int64(count) + 3) / 4) * int64(c.NumAttentionHeads)
	appendBlocks := int64(count) * ((int64(c.NumAttentionHeads) + int64(c.NumKeyValueHeads) + 3) / 4)
	if blocks > math.MaxInt32 || appendBlocks > math.MaxInt32 {
		return 0
	}
	return uint32(blocks)
}

func (d *FastDecoderCUDA) kudaPrefill(stream uintptr, grid uint32, k, v uint64, start, count, capacity, window int, scale float32) error {
	return d.launchKuda(stream, d.kudaAttn, kdPrefill, grid, 128, []fastTypedArg{
		fastPtrArg(d.dQ), fastPtrArg(k), fastPtrArg(v), fastPtrArg(d.dAttnOut),
		fastIntArg(start), fastIntArg(count), fastIntArg(d.cfg.NumAttentionHeads), fastIntArg(d.cfg.NumKeyValueHeads),
		fastIntArg(capacity), fastFloatArg(scale), fastIntArg(min(window, capacity)),
	})
}

func (w fastDecoderWeightGPU) kudaQ4Weight() bool {
	return w.format == "q4" && w.groupSize == 64 && w.rows > 0 && w.rows <= math.MaxInt32 &&
		w.cols > 0 && w.cols <= math.MaxInt32 && w.cols%64 == 0 &&
		w.dataPtr != 0 && w.scalesPtr != 0 && (w.dataPtr|w.scalesPtr)&3 == 0
}

func (d *FastDecoderCUDA) canKudaQ4(w fastDecoderWeightGPU, x, bias, out uint64) bool {
	return d.kudaOps != nil && bias == 0 && x != 0 && x&15 == 0 && out != 0 && out&3 == 0 && w.kudaQ4Weight()
}

// Kuda takes the width in words of eight packed Q4 codes, one scale
// per eight words and one warp per row. Both kernels read FP32 inputs.
func (d *FastDecoderCUDA) kudaMatvec(stream uintptr, w fastDecoderWeightGPU, x, out uint64) error {
	return d.launchKuda(stream, d.kudaOps, kdMatvec, uint32((w.rows+3)/4), 128, []fastTypedArg{
		fastPtrArg(w.dataPtr), fastPtrArg(w.scalesPtr), fastPtrArg(x), fastPtrArg(out),
		fastIntArg(w.rows), fastIntArg(w.cols / 8),
	})
}

func (d *FastDecoderCUDA) kudaSwiGLU(stream uintptr, gate, up fastDecoderWeightGPU) error {
	return d.launchKuda(stream, d.kudaOps, kdGate, uint32((gate.rows+3)/4), 128, []fastTypedArg{
		fastPtrArg(gate.dataPtr), fastPtrArg(gate.scalesPtr),
		fastPtrArg(up.dataPtr), fastPtrArg(up.scalesPtr),
		fastPtrArg(d.dXNorm), fastPtrArg(d.dGate), fastIntArg(gate.rows), fastIntArg(gate.cols / 8),
	})
}

// Tensor Core projection uses two output tile sizes. The larger tile
// amortizes conversion of activations and packed weights on long prompts.
const (
	kdTCQ4 = iota
	kdTCQ8
	kdTCF32
	kdTCLarge
	kdTCCount = 2 * kdTCLarge
	kdTCBase  = kdOpsCount + kdAttnCount
	kdQ8Base  = kdTCBase + kdTCCount
)

const (
	kdQuant = iota
	kdNormQuant
	kdDot
	kdQKVDot
	kdGateDot
	kdMV
	kdMV4
	kdQKV
	kdGateFP
)

// Calibration can promote individual matrices, including the first query.
func (d *FastDecoderCUDA) hasWeightFormat(format string) bool {
	if d.lmHead.format == format || d.embedTokens.format == format {
		return true
	}
	for i := range d.layers {
		l := &d.layers[i]
		if l.wq.format == format || l.wk.format == format || l.wv.format == format ||
			l.wo.format == format || l.wGate.format == format || l.wUp.format == format || l.wDown.format == format {
			return true
		}
	}
	return false
}

func (w fastDecoderWeightGPU) kudaTile(x, bias, out uint64, t int) (entry int, grid, threads uint32) {
	if t < 16 || t > math.MaxInt32 || w.rows <= 0 || w.rows > math.MaxInt32 || w.rows%16 != 0 ||
		w.cols <= 0 || w.cols > math.MaxInt32 || w.cols%64 != 0 ||
		x == 0 || out == 0 || w.dataPtr == 0 || x&15 != 0 || (bias|out)&7 != 0 {
		return 0, 0, 0
	}
	switch w.format {
	case "f32":
		if w.dataPtr&15 != 0 {
			return 0, 0, 0
		}
		entry = kdTCF32
	case "q4", "q8":
		if w.groupSize != 64 || w.scalesPtr == 0 || (w.dataPtr|w.scalesPtr)&3 != 0 {
			return 0, 0, 0
		}
		entry = kdTCQ4
		if w.format == "q8" {
			if w.dataPtr&7 != 0 {
				return 0, 0, 0
			}
			entry = kdTCQ8
		}
	default:
		return 0, 0, 0
	}
	tile := int64(32)
	if t >= 128 && int64(t)*int64(w.rows) >= 384*1024 {
		tile = 64
		entry += kdTCLarge
	}
	blocks := ((int64(t) + tile - 1) / tile) * ((int64(w.rows) + tile - 1) / tile)
	if blocks > math.MaxInt32 {
		return 0, 0, 0
	}
	return entry, uint32(blocks), uint32(4 * tile)
}

// The Q8 kernels mirror the corresponding CUDA parameter lists. Kuda
// assigns one row per warp, so a two-row CUDA grid needs twice the blocks.
// The kernel guards the final partial block before dereferencing a row.
func (d *FastDecoderCUDA) launchQ8(stream uintptr, native decInferKernelKind, grid, threads uint32, eligible bool, args []fastTypedArg) error {
	if d.kudaQ8 == nil || !eligible {
		return d.mod.LaunchTyped1D(stream, int(native), grid, threads, args)
	}
	var entry int
	switch native {
	case dikQuantXQ864:
		entry = kdQuant
	case dikAddRMSNormQ8F32:
		entry = kdNormQuant
	case dikGemvQ8DP4A:
		entry = kdDot
	case dikGemvQKVQ8DP4A:
		entry, grid = kdQKVDot, grid*2
	case dikGemvGateUpSwiGLUQ8DP4A:
		entry, grid = kdGateDot, grid*2
	case dikGemvQ8:
		entry = kdMV
	case dikGemvQ8TwoRow:
		entry, grid = kdMV4, grid*2
	case dikGemvQKVQ8TwoRow:
		entry, grid = kdQKV, grid*2
	case dikGemvGateUpSwiGLUQ8TwoRow:
		entry, grid = kdGateFP, grid*2
	default:
		return fmt.Errorf("unknown Q8 projection kernel %d", native)
	}
	return d.launchKuda(stream, d.kudaQ8, entry, grid, threads, args)
}

func (d *FastDecoderCUDA) kudaAppendPrompt(stream uintptr, layer *fastDecoderLayerGPU, k, v uint64, start, count, capacity int) error {
	nq, nk := d.cfg.NumAttentionHeads, d.cfg.NumKeyValueHeads
	grid := uint32(count * ((nq + nk + 3) / 4))
	return d.launchKuda(stream, d.kudaAttn, kdAppend, grid, 128, []fastTypedArg{
		fastPtrArg(d.dQ), fastPtrArg(d.dK), fastPtrArg(d.dV), fastPtrArg(k), fastPtrArg(v),
		fastPtrArg(layer.qNorm), fastPtrArg(layer.kNorm), fastPtrArg(d.cosTable), fastPtrArg(d.sinTable),
		fastIntArg(start), fastIntArg(count), fastIntArg(nq), fastIntArg(nk), fastIntArg(capacity), fastFloatArg(d.cfg.RMSNormEps),
	})
}
