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

//go:embed kuda_turboquant_mixed4.ptx.gz
var kudaTurboQuantMixedPTX []byte

const (
	tqPrefixTokens = 4
	tqRecentTokens = 32
)

// The first four positions have fixed slots. Later positions use
// (position - 4) modulo 32, so short caches need no unused slots.
func (c *FastDecoderKVCache) tqSideBytes() int {
	return min(c.maxSeqLen, tqPrefixTokens+tqRecentTokens) * c.headDim * 2
}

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

// One block processes a query head. Only the mixed4 module reserves
// enough partial softmax and value storage for more than eight warps.
func (c *FastDecoderKVCache) tqDecodeThreads(length, window int) uint32 {
	if c.tqPrefixK == 0 {
		return 256
	}
	if window > 0 {
		length = min(length, window)
	}
	switch {
	case length >= 512:
		return 1024
	case length >= 256:
		return 512
	default:
		return 256
	}
}

func (d *FastDecoderCUDA) loadKudaTurboQuant() error {
	if d.kudaTQ != nil {
		return nil
	}
	packed, prefix := kudaTurboQuantPTX, "kd_tq_"
	if d.kudaTQMSE {
		packed, prefix = kudaTurboQuantMSEPTX, "kd_tq_mse_"
		if d.kudaTQMixed4 {
			packed = kudaTurboQuantMixedPTX
		}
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

// TurboQuantPrefixTokens reports the persistent FP16 prefix capacity.
func (c *FastDecoderKVCache) TurboQuantPrefixTokens() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.tqPrefixK == 0 {
		return 0
	}
	return min(tqPrefixTokens, c.maxSeqLen)
}

// TurboQuantRecentTokens reports the width of the FP16 tail. It may
// overlap the prefix until the cache holds 36 positions.
func (c *FastDecoderKVCache) TurboQuantRecentTokens() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.tqPrefixK == 0 {
		return 0
	}
	return min(c.maxSeqLen, tqRecentTokens)
}

// tqPairGains balances the RMSNorm scales of each half-split RoPE pair.
// Multiplying K by sqrt(q/k) and Q by its reciprocal gives the two
// channels the same expected magnitude without changing their dot product.
// Bound the gain for unusually small or large learned scales.
func tqPairGains(q, k []float32, dim int) []float32 {
	if dim <= 0 || dim%2 != 0 || len(q) < dim || len(k) < dim {
		return nil
	}
	g := make([]float32, dim)
	half := dim / 2
	for i := 0; i < half; i++ {
		u := math.Hypot(float64(q[i]), float64(q[i+half]))
		v := math.Hypot(float64(k[i]), float64(k[i+half]))
		if math.IsNaN(u+v) || math.IsInf(u+v, 0) {
			return nil
		}
		scale := math.Sqrt(max(u, 0.1) / max(v, 0.1))
		g[i] = float32(min(32, max(1.0/32, scale)))
		g[i+half] = g[i]
	}
	return g
}

// Reuse the unused matrix argument for optional MSE gains. Both the
// import and forward paths must use the same physical layer's table.
func (c *FastDecoderKVCache) tqCorrection(layer int) (signs, residual, matrix uint64) {
	if c.kSignStride == 0 {
		if c.tqBits == 4 && c.parent.kudaTQBalanced {
			physical := c.parent.cfg.LogicalPhysicalLayer(layer)
			gain := c.parent.layers[physical].tqGain
			// Mixed4 uses the otherwise empty sign and residual arguments.
			// Repeated physical layers share gains, never cached tokens.
			if c.tqPrefixK != 0 {
				off := uint64(layer * c.numKVHeads * c.tqSideBytes())
				return c.tqPrefixK + off, c.tqPrefixV + off, gain
			}
			return 0, 0, gain
		}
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
