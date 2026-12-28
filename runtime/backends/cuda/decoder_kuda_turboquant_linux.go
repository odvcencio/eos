//go:build linux && cgo

package cuda

import (
	_ "embed"
	"fmt"
	"math"
)

//go:embed kuda_turboquant.ptx.gz
var kudaTurboQuantPTX []byte

const (
	kdTQAppend = iota
	kdTQQuery
	kdTQAttention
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
	ptx, err := decompressPTX(kudaTurboQuantPTX)
	if err != nil {
		return err
	}
	m, err := newFastCustomModule(d.rt, ptx, []string{"kd_tq_kv_append", "kd_tq_prepare_q", "kd_tq_attention"}, true)
	if err != nil {
		return fmt.Errorf("load Kuda TurboQuant kernels: %w", err)
	}
	d.kudaTQ = m
	return nil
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
