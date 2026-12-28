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

// Entry indices in the two modules. Keep the vectors in loadKudaDecode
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
	kdAttnCount
)

func (c FastDecoderConfig) kudaHeads() bool {
	nq, nk := c.NumAttentionHeads, c.NumKeyValueHeads
	return (c.HeadDim == 64 || c.HeadDim == 128) &&
		nq > 0 && nk > 0 && nq%nk == 0 && nq <= math.MaxInt32-nk &&
		nk <= math.MaxUint32/(4*c.HeadDim)
}

func (d *FastDecoderCUDA) loadKudaDecode() error {
	if os.Getenv("EOS_KUDA") != "all" {
		return nil
	}
	ptx, err := decompressPTX(kudaLoopedPTX)
	if err != nil {
		return err
	}
	d.kudaOps, err = newFastCustomModule(d.rt, ptx, []string{
		"eos_q4_matvec", "eos_q4_gate", "eos_rms4", "eos_add_rms4",
	}, true)
	if err != nil {
		return fmt.Errorf("load Kuda decoder kernels: %w", err)
	}
	if !d.cfg.kudaHeads() {
		return nil
	}
	ptx, err = decompressPTX(kudaAttentionPTX)
	if err != nil {
		return err
	}
	width := strconv.Itoa(d.cfg.HeadDim)
	d.kudaAttn, err = newFastCustomModule(d.rt, ptx, []string{
		"kd_rope_cache_" + width, "kd_attention_" + width, "kd_prefill_" + width,
	}, true)
	if err != nil {
		return fmt.Errorf("load Kuda attention kernels: %w", err)
	}
	return nil
}

// Track direct launches and graph construction, never device replay.
// This lets parity tests distinguish actual kernels from CUDA fallbacks.
func (d *FastDecoderCUDA) launchKuda(stream uintptr, m *fastCustomModule, entry int, grid, threads uint32, args []fastTypedArg) error {
	if err := m.LaunchTyped1D(stream, entry, grid, threads, args); err != nil {
		return err
	}
	if m == d.kudaAttn {
		d.kudaSubmitted |= 1 << (entry + kdOpsCount)
	} else {
		d.kudaSubmitted |= 1 << entry
	}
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
	nq, nk := d.cfg.NumAttentionHeads, d.cfg.NumKeyValueHeads
	return d.launchKuda(stream, d.kudaAttn, kdCache, uint32((nq+nk+3)/4), 128, []fastTypedArg{
		fastPtrArg(d.dQ), fastPtrArg(d.dK), fastPtrArg(d.dV), fastPtrArg(k), fastPtrArg(v),
		fastPtrArg(layer.qNorm), fastPtrArg(layer.kNorm), fastPtrArg(d.cosTable), fastPtrArg(d.sinTable),
		fastPtrArg(d.dPos), fastIntArg(nq), fastIntArg(nk), fastIntArg(capacity), fastFloatArg(d.cfg.RMSNormEps),
	})
}

func (d *FastDecoderCUDA) kudaAttend(stream uintptr, k, v uint64, capacity, window int, scale float32) error {
	nq, nk := d.cfg.NumAttentionHeads, d.cfg.NumKeyValueHeads
	return d.launchKuda(stream, d.kudaAttn, kdAttention, uint32(nq), 256, []fastTypedArg{
		fastPtrArg(d.dQ), fastPtrArg(k), fastPtrArg(v), fastPtrArg(d.dAttnOut), fastPtrArg(d.dPos),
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
	if blocks > math.MaxInt32 {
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
