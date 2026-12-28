//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"errors"
	"math"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

// The routed projections leave one row per expert in r.partial. An MLP
// adapter consumes the weighted sum before convolution, so it still needs
// the separate reduction. Otherwise the sum can stay in a register.
func (ld *residentLoopedDevice) finishLoopedExperts(li int, layer *loopedLayerDev, slot *loopedSlotDev, residual uint64) error {
	r := ld.model.r
	var fn uintptr
	switch layer.convKernel {
	case 2:
		fn = r.kuda.mix2
	case 4:
		fn = r.kuda.mix4
	}
	// Direct launches save a driver call. During graph replay the separate
	// kernels were faster on the serving fixture, so only try fusion in all mode.
	if fn != 0 && (!ld.capturing || r.kuda.standalone) && layer.mlpSconv != 0 && ld.findLoRA(li, backend.MoETargetMLPParallel) == nil {
		if r.partial == 0 || r.coef == 0 || slot.postMLPConv == 0 || residual == 0 || ld.hNext == 0 {
			return errors.New("Kuda expert mix needs outputs, coefficients, history, residual and destination buffers")
		}
		n, k := uint32(ld.hidden), uint32(ld.topK)
		scale := float32(1) / float32(math.Sqrt(float64(layer.convKernel+1)))
		err := r.gpuLaunch(fn, (ld.hidden+127)/128, 1, 128,
			unsafe.Pointer(&r.partial), unsafe.Pointer(&r.coef), unsafe.Pointer(&layer.mlpSconv),
			unsafe.Pointer(&slot.postMLPConv), unsafe.Pointer(&residual), unsafe.Pointer(&ld.hNext),
			unsafe.Pointer(&scale), unsafe.Pointer(&n), unsafe.Pointer(&k))
		if err == nil {
			r.stats.KudaExpertMix = true
		}
		return err
	}
	if err := r.reduceExperts(ld.topK); err != nil {
		return err
	}
	if err := ld.applyLoRA(li, backend.MoETargetMLPParallel, ld.mlpNormed, r.out, ld.hidden, ld.hidden); err != nil {
		return err
	}
	return ld.launchSConvAdd(r.out, layer.mlpSconv, slot.postMLPConv, residual, ld.postMLP, ld.hNext, ld.hidden, layer.convKernel, false)
}
