//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import "errors"

// CUDA may recycle module and context handles after a workspace closes.
// Keep live handles and scratch with their owner, under the workspace lock.
type loopedTCState struct {
	decode loopedTCKernels
	train  loopedTrainTCKernels
	xh     uint64
	xhCap  int
}

type loopedTCKernels struct {
	mod       uintptr
	convert   uintptr // eos_looped_f32_to_f16
	gemm32x8  uintptr // eos_looped_q4_gemm_tc_m32_n8
	gemm32x16 uintptr // eos_looped_q4_gemm_tc_m32_n16
	gemm64x32 uintptr // eos_looped_q4_gemm_tc_m64_n32
	failed    bool
}

type loopedTrainTCKernels struct {
	mod       uintptr
	nt, tn    uintptr
	nn        uintptr
	nt64      uintptr
	tn64      uintptr
	nn64      uintptr
	q4TGemmNN uintptr
	failed    bool
}

// The workspace owns the scratch allocation through r.allocations.
// Unload even a partially resolved module while its context is current.
func (r *RoutedQ4) releaseLoopedTCLocked() error {
	var err error
	if mod := r.tc.decode.mod; mod != 0 {
		err = routedCUDAError("unload looped Tensor Core module", r.d.unload(mod))
	}
	if mod := r.tc.train.mod; mod != 0 {
		err = errors.Join(err, routedCUDAError("unload looped training Tensor Core module", r.d.unload(mod)))
	}
	r.tc = loopedTCState{}
	return err
}
