//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

var _ backend.PackedAdamWAccelerator = (*ResidentExperts)(nil)

// Four float32 spans share at most 1 MiB of device scratch. Reuse the
// ordinary parameter allocation for every group, even across steps.
const kudaAdamWLimit = 64 << 10

func (m *ResidentExperts) AdamWPackLimit() int {
	if m == nil || m.r == nil {
		return 0
	}
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if !r.kuda.enabled || r.lib == 0 {
		return 0
	}
	return kudaAdamWLimit
}

// AdamWUpdatePacked uses the ordinary AdamW kernel with four offsets into
// one allocation. Gradients are the last span so the download omits them.
func (m *ResidentExperts) AdamWUpdatePacked(state []float32, lr, beta1, beta2, eps, weightDecay float32, step int) error {
	if len(state) == 0 {
		return nil
	}
	if len(state)%4 != 0 || len(state) > 4*kudaAdamWLimit {
		return fmt.Errorf("invalid packed AdamW length %d, want four equal spans of at most %d elements", len(state), kudaAdamWLimit)
	}
	n := len(state) / 4
	if m == nil || m.r == nil {
		return m.AdamWUpdate(state[:n], state[3*n:], state[n:2*n], state[2*n:3*n], lr, beta1, beta2, eps, weightDecay, step)
	}
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	bc1, bc2 := loopedAdamWBiasCorrections(beta1, beta2, max(1, step))
	if r.lib == 0 || !r.kuda.enabled {
		loopedAdamWStep(state[:n], state[3*n:], state[n:2*n], state[2*n:3*n], lr, beta1, beta2, eps, weightDecay, bc1, bc2)
		return nil
	}
	return r.withContext(func() error {
		td, kernel, err := m.adamWKernelLocked()
		if err != nil {
			return err
		}
		if err := td.ensureBuf(r, &td.paramBuf, &td.capParam, 4*kudaAdamWLimit); err != nil {
			return err
		}
		base, stride := td.paramBuf, uint64(4*n)
		if err := uploadLoopedTrainF32(r, base, state); err != nil {
			return err
		}
		if err := r.launchLoopedAdamW(kernel, base, base+3*stride, base+stride, base+2*stride, n, lr, beta1, beta2, eps, weightDecay, bc1, bc2); err != nil {
			return err
		}
		r.stats.KudaAdamWPacks++
		return downloadLoopedTrainF32(r, state[:3*n], base)
	})
}

func (r *RoutedQ4) launchLoopedAdamW(kernel uintptr, pp, gp, mp, vp uint64, n int, lr, beta1, beta2, eps, weightDecay, bc1, bc2 float32) error {
	n32 := int32(n)
	if err := r.gpuLaunch(kernel, (n+loopedTrainThreads-1)/loopedTrainThreads, 1, loopedTrainThreads,
		unsafe.Pointer(&pp), unsafe.Pointer(&gp), unsafe.Pointer(&mp), unsafe.Pointer(&vp),
		unsafe.Pointer(&lr), unsafe.Pointer(&beta1), unsafe.Pointer(&beta2), unsafe.Pointer(&eps),
		unsafe.Pointer(&weightDecay), unsafe.Pointer(&bc1), unsafe.Pointer(&bc2), unsafe.Pointer(&n32)); err != nil {
		return err
	}
	if r.kuda.enabled {
		r.stats.KudaAdamW = true
	}
	return nil
}
