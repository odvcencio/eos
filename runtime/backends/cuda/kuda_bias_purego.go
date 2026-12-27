//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

// Both the CPU fallback and the grouped kernel apply contributions in file
// order. A shared delta and a layer delta can round differently if swapped.
func (h *loopedLoRAHandleImpl) routerDeltas(layer, width int, dst []*loopedLoRAProjDev) []*loopedLoRAProjDev {
	if h == nil || h.released {
		return dst
	}
	for i := range h.projs {
		p := &h.projs[i]
		if p.target == backend.MoETargetRouterBias && p.hasBias && (p.layer == layer || p.layer < 0) && len(p.biasHost) == width {
			dst = append(dst, p)
		}
	}
	return dst
}

func effectiveRouterBias(base []float32, deltas []*loopedLoRAProjDev) []float32 {
	if len(deltas) == 0 {
		return base
	}
	eff := append([]float32(nil), base...)
	for _, p := range deltas {
		for i, v := range p.biasHost {
			eff[i] += v
		}
	}
	return eff
}

type kudaBiasJob struct {
	base, first, second, out uint64
	count                    float32
	width                    uint32
}

const maxKudaRouterBiasBytes = 1 << 20

// Keep a read-only base for each layer. Allocate only when an adapter
// changes the router. Dense layers may load after the first activation.
func (ld *residentLoopedDevice) reserveKudaBias() error {
	r := ld.model.r
	if !r.kuda.enabled || r.kuda.biasGroup == 0 || ld.routerBases != 0 || ld.active == nil {
		return nil
	}
	if ld.numExperts <= 0 || len(ld.layers) == 0 || len(ld.layers) > maxKudaRouterBiasBytes/4/ld.numExperts {
		return nil
	}
	hasBias := false
	for i := range ld.layers {
		if ld.layers[i].routerBiasEff != 0 {
			hasBias = true
			break
		}
	}
	if !hasBias {
		return nil
	}
	size := len(ld.layers) * ld.numExperts * 4
	var ptr uint64
	code := r.d.alloc(&ptr, uintptr(size))
	if code == 2 {
		return nil
	} // CUDA_ERROR_OUT_OF_MEMORY: keep the host path.
	if err := routedCUDAError("allocate Kuda router bias", code); err != nil {
		return err
	}
	ld.routerBases = ptr
	r.allocations = append(r.allocations, ptr)
	r.stats.TotalDeviceBufferBytes += uint64(size)
	return nil
}

func (ld *residentLoopedDevice) refreshRouterBiasLocked() error {
	r := ld.model.r
	if r.lib == 0 {
		return nil
	}
	return r.withContext(func() error {
		if err := ld.reserveKudaBias(); err != nil {
			return err
		}
		var jobs [5]kudaBiasJob
		n := 0
		flush := func() error {
			if n == 0 {
				return nil
			}
			if err := r.gpuLaunch(r.kuda.biasGroup, (ld.numExperts+255)/256, n, 256, unsafe.Pointer(&jobs)); err != nil {
				return err
			}
			r.stats.KudaRouterBias = true
			n = 0
			return nil
		}
		var scratch [2]*loopedLoRAProjDev
		for li := range ld.layers {
			l := &ld.layers[li]
			if l.routerBiasEff == 0 || len(l.routerBiasHost) == 0 {
				continue
			}
			deltas := ld.active.routerDeltas(li, len(l.routerBiasHost), scratch[:0])
			if !r.kuda.enabled || ld.routerBases == 0 || len(l.routerBiasHost) != ld.numExperts || len(deltas) > 2 {
				if err := ld.uploadF32(l.routerBiasEff, effectiveRouterBias(l.routerBiasHost, deltas)); err != nil {
					return err
				}
				continue
			}
			base := ld.routerBases + uint64(li*ld.numExperts*4)
			if !l.routerBiasCached {
				if err := ld.uploadF32(base, l.routerBiasHost); err != nil {
					return err
				}
				l.routerBiasCached = true
			}
			job := kudaBiasJob{base: base, first: base, second: base, out: l.routerBiasEff, count: float32(len(deltas)), width: uint32(ld.numExperts)}
			if len(deltas) > 0 {
				job.first = deltas[0].biasPtr
			}
			if len(deltas) > 1 {
				job.second = deltas[1].biasPtr
			}
			jobs[n] = job
			n++
			if n == len(jobs) {
				if err := flush(); err != nil {
					return err
				}
			}
		}
		return flush()
	})
}
