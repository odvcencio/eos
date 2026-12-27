//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"math"
	"unsafe"
)

type kudaKVKernels struct {
	dynamic1, dynamic2, dynamic4, static2, static4 uintptr
}

// Each of the two jobs operates on all heads. Keep the trailing counts
// and eight-byte alignment in sync with the Kuda row entry ABI.
type kudaKVParams struct {
	scale, mode, width, eps, clip float32
	heads, dim                    uint32
	_                             uint32
}

type kudaKVStatic struct {
	input, weights, history, output uint64
	kudaKVParams
}

type kudaKVDynamic1 struct {
	input, weights, control, output uint64
	kudaKVParams
}

type kudaKVDynamic2 struct {
	input, w0, w1, control, history, output uint64
	kudaKVParams
}

type kudaKVDynamic4 struct {
	input, w0, w1, w2, w3, control, history, output uint64
	kudaKVParams
}

// The two dynamic projections must have independent output buffers.
// Sliding attention uses per-channel weights and needs no control table.
func (ld *residentLoopedDevice) kudaKV(layer *loopedLayerDev, slot *loopedSlotDev, controls bool) (bool, error) {
	r := ld.model.r
	kernels := r.kuda.kv
	heads, dim, taps := layer.kvHeads, layer.headDim, layer.sconvKernel
	if kernels == (kudaKVKernels{}) || heads <= 0 || heads > math.MaxInt32 || dim <= 0 || dim > math.MaxInt32/heads ||
		slot.kvHeads != heads || slot.headDim != dim || slot.kvDim != heads*dim || slot.histS != taps-1 || (taps != 1 && taps != 2 && taps != 4) {
		return false, nil
	}
	var fn uintptr
	wK, wV := layer.kStaticW, layer.vStaticW
	norm := 2*taps + 1
	if layer.sliding {
		wK, wV = layer.ksconv, layer.vsconv
		norm = taps + 1
		switch taps {
		case 2:
			fn = kernels.static2
		case 4:
			fn = kernels.static4
		}
	} else {
		if !controls || ld.dynBuf == 0 || ld.dynV == 0 || ld.dynBuf == ld.dynV || (ld.dynBuf|ld.dynV)%4 != 0 ||
			heads*taps > ld.maxDyn || layer.kWeightProj.rows != heads*taps || layer.vWeightProj.rows != heads*taps {
			return false, nil
		}
		switch taps {
		case 1:
			fn = kernels.dynamic1
		case 2:
			fn = kernels.dynamic2
		case 4:
			fn = kernels.dynamic4
		}
	}
	if fn == 0 || wK == 0 || wV == 0 || ld.kProj == 0 || ld.vProj == 0 || ld.kBuf == 0 || ld.vBuf == 0 ||
		(wK|wV|ld.kProj|ld.vProj|ld.kBuf|ld.vBuf)%4 != 0 || (taps > 1 && (slot.kConv == 0 || slot.vConv == 0 || (slot.kConv|slot.vConv)%4 != 0)) {
		return false, nil
	}

	key := kudaKVParams{scale: 1 / float32(math.Sqrt(float64(norm))), width: float32(dim), eps: ld.eps, clip: layer.qkClip, heads: uint32(heads), dim: uint32(dim)}
	value := key
	value.mode = 1
	stride := uint64(slot.kvDim) * 4
	var jobs unsafe.Pointer
	switch {
	case layer.sliding:
		jobs = unsafe.Pointer(&[5]kudaKVStatic{
			{ld.kProj, wK, slot.kConv, ld.kBuf, key},
			{ld.vProj, wV, slot.vConv, ld.vBuf, value},
		})
	case taps == 1:
		jobs = unsafe.Pointer(&[5]kudaKVDynamic1{
			{ld.kProj, wK, ld.dynBuf, ld.kBuf, key},
			{ld.vProj, wV, ld.dynV, ld.vBuf, value},
		})
	case taps == 2:
		jobs = unsafe.Pointer(&[5]kudaKVDynamic2{
			{ld.kProj, wK, wK + stride, ld.dynBuf, slot.kConv, ld.kBuf, key},
			{ld.vProj, wV, wV + stride, ld.dynV, slot.vConv, ld.vBuf, value},
		})
	case taps == 4:
		jobs = unsafe.Pointer(&[5]kudaKVDynamic4{
			{ld.kProj, wK, wK + stride, wK + 2*stride, wK + 3*stride, ld.dynBuf, slot.kConv, ld.kBuf, key},
			{ld.vProj, wV, wV + stride, wV + 2*stride, wV + 3*stride, ld.dynV, slot.vConv, ld.vBuf, value},
		})
	}
	if err := r.gpuLaunch(fn, heads, 2, 256, jobs); err != nil {
		return false, err
	}
	r.stats.KudaKV = true
	return true, nil
}
