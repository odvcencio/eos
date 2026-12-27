//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"math"
	"unsafe"
)

// The grouped ABI includes the trailing four bytes of padding. The scalar
// channel count sets the denominator. The loop bound counts float4 records.
type kudaRMSJob struct {
	x, weight, output uint64
	channels, eps     float32
	records           uint32
	_                 uint32
}

func kudaRMSArgs(x, w, dst uint64, n int, eps float32) (kudaRMSJob, bool) {
	if n <= 0 || n > math.MaxInt32 || n%4 != 0 || x == 0 || w == 0 || dst == 0 || (x|w|dst)%16 != 0 || x == dst || w == dst {
		return kudaRMSJob{}, false
	}
	return kudaRMSJob{x: x, weight: w, output: dst, channels: float32(n), eps: eps, records: uint32(n / 4)}, true
}

// All three destinations are independent workspace buffers. Shared
// read-only activations and weights need no copies. Fall back together
// when a layer omits a weight or uses an unsupported width.
func (ld *residentLoopedDevice) rmsAttentionInputs(raw, norms, dst [3]uint64) error {
	r := ld.model.r
	if fn := r.kuda.rms4Group; fn != 0 {
		var jobs [5]kudaRMSJob
		ok := true
		for i := range dst {
			jobs[i], ok = kudaRMSArgs(raw[i], norms[i], dst[i], ld.hidden, ld.eps)
			if !ok {
				break
			}
		}
		if ok {
			if err := r.gpuLaunch(fn, 1, len(dst), 256, unsafe.Pointer(&jobs)); err != nil {
				return err
			}
			r.stats.KudaGroupedRMS = true
			return nil
		}
	}
	for i, out := range dst {
		if err := ld.rmsWeighted(raw[i], norms[i], out, ld.hidden); err != nil {
			return err
		}
	}
	return nil
}

func (r *RoutedQ4) kudaRMS(a kudaRMSJob) error {
	if err := r.gpuLaunch(r.kuda.rms4, 1, 1, 256,
		unsafe.Pointer(&a.x), unsafe.Pointer(&a.weight), unsafe.Pointer(&a.output),
		unsafe.Pointer(&a.channels), unsafe.Pointer(&a.eps), unsafe.Pointer(&a.records)); err != nil {
		return err
	}
	r.stats.KudaRMS = true
	return nil
}
