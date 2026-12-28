//go:build linux && cgo

package cuda

import (
	_ "embed"
	"fmt"
	"math"
)

//go:embed kuda_turboquant.ptx.gz
var kudaTurboQuantPTX []byte

//go:embed kuda_turboquant_mse.ptx.gz
var kudaTurboQuantMSEPTX []byte

const (
	kdTQAppend = iota
	kdTQQuery
	kdTQAttention
	kdTQCombined
	kdTQCount
	kdTQBase = kdQ8Base + kdGateFP + 1
)

// The projection matrix and slot addresses in these kernels use 32-bit
// element indices. Choose the layout once per cache, before any upload.
func (c FastDecoderConfig) kudaTurboQuant(capacity int) bool {
	if !c.kudaHeads() || capacity <= 0 || capacity > math.MaxInt32 {
		return false
	}
	return c.NumKeyValueHeads <= math.MaxUint32/c.HeadDim/c.HeadDim &&
		capacity <= math.MaxUint32/c.NumAttentionHeads/c.HeadDim
}

func (d *FastDecoderCUDA) loadKudaTurboQuant() error {
	if d.kudaTQ != nil {
		return nil
	}
	packed, prefix := kudaTurboQuantPTX, "kd_tq_"
	if d.kudaTQMSE {
		packed, prefix = kudaTurboQuantMSEPTX, "kd_tq_mse_"
	}
	ptx, err := decompressPTX(packed)
	if err != nil {
		return err
	}
	entries := []string{prefix + "kv_append", prefix + "prepare_q", prefix + "attention"}
	if d.kudaTQMSE {
		entries = append(entries, "kd_tq_mse_prepare")
	}
	m, err := newFastCustomModule(d.rt, ptx, entries, true)
	if err != nil {
		return fmt.Errorf("load Kuda TurboQuant kernels: %w", err)
	}
	d.kudaTQ = m
	return nil
}

// TurboQuantMSEKeys reports the layout of this allocated cache, including
// when an unsupported head width fell back to the CUDA sign correction.
func (c *FastDecoderKVCache) TurboQuantMSEKeys() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.tqKMSE != 0 && c.tqKuda && c.kSignStride == 0
}

// MSE caches omit all three correction buffers. Keep their kernel
// arguments null even for nonzero layers and imported prefix chunks.
func (c *FastDecoderKVCache) tqCorrection(layer int) (signs, residual, matrix uint64) {
	if c.kSignStride == 0 {
		return 0, 0, 0
	}
	heads := uint64(layer) * uint64(c.numKVHeads)
	slots := heads * uint64(c.maxSeqLen)
	return c.tqKSigns + slots*uint64(c.kSignStride), c.tqKResNorms + slots*4,
		c.tqSTilde + heads*uint64(c.headDim*c.headDim)*4
}

func (c *FastDecoderKVCache) launchTQ(stream uintptr, native decInferKernelKind, grid, threads uint32, args []fastTypedArg) error {
	d := c.parent
	if !c.tqKuda {
		return d.mod.LaunchTyped1D(stream, int(native), grid, threads, args)
	}
	var entry int
	switch native {
	case dikTQKVAppend:
		entry, threads = kdTQAppend, uint32(c.headDim)
	case dikTQPrepareQ:
		entry, threads = kdTQQuery, uint32(c.headDim)
	case dikAttnPrefillTQ:
		entry = kdTQAttention
	default:
		return fmt.Errorf("unknown TurboQuant kernel %d", native)
	}
	return d.launchKuda(stream, d.kudaTQ, entry, grid, threads, args)
}
