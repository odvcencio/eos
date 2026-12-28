//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	_ "embed"
	"errors"
	"fmt"
	"math"
	"unsafe"
)

//go:embed kuda_transpose.ptx.gz
var kudaTransposePTX []byte

// This module is needed only for training. The workspace owns a single
// partial buffer shared by the vocabulary head and all dense projections.
type kudaTranspose struct {
	module, warp, short, packed, finish uintptr
	partials                            uint64
}

const kudaTransposeFloats = 512 << 10 // 2 MiB, allocated on the first split.

// Callers hold r.mu with the CUDA context current. A failed lookup must
// not publish an incomplete module to later training steps.
func (r *RoutedQ4) loadKudaTranspose() error {
	if r.transpose.module != 0 {
		return nil
	}
	var k kudaTranspose
	if err := routedCUDAError("load Kuda transpose PTX", loadPTXGZ(r.d.load, &k.module, kudaTransposePTX)); err != nil {
		return err
	}
	for _, entry := range []struct {
		name string
		fn   *uintptr
	}{
		{"eos_q4_transpose", &k.warp},
		{"eos_q4_transpose_tile4", &k.short},
		{"eos_q4_transpose_parts8", &k.packed},
		{"eos_q4_transpose_finish", &k.finish},
	} {
		if err := routedCUDAError(entry.name, r.d.function(entry.fn, k.module, entry.name)); err != nil {
			return errors.Join(err, routedCUDAError("unload partial Kuda transpose module", r.d.unload(k.module)))
		}
	}
	r.transpose = k
	return nil
}

// The native single-block reduction walks columns in four interleaved
// sums. Preserve this order through 256 inputs so small training runs
// can resume with identical gradients. Larger products can split over
// several blocks. Bound the partial buffer independently of vocabulary.
func (k *kudaTranspose) plan(inputs, outputs int) (fn uintptr, blocks, parts, threads int) {
	if inputs <= 256 {
		return k.short, outputs / 32, 1, 128
	}
	if inputs <= 1024 && outputs <= 1024 {
		return k.warp, outputs / 4, 1, 128
	}
	parts = 1
	if inputs > 512 {
		limit := min(128, kudaTransposeFloats/outputs)
		for 2*parts <= limit && parts*128 < inputs {
			parts *= 2
		}
	}
	return k.packed, (outputs + 255) / 256, parts, 256
}

func (m *ResidentExperts) transposeTrainLocked() (*loopedTrainDevice, error) {
	if m.r.kuda.enabled {
		return m.loopedTrainBuffersLocked(), nil
	}
	return m.ensureLoopedTrainLocked()
}

// The stored Q4 matrix has inputs rows of outputs weights. Kuda sees
// its transpose as a column-major matrix, so its dimension arguments
// are reversed. Both layouts store one scale per 64 weights.
func (r *RoutedQ4) launchLoopedTranspose(td *loopedTrainDevice, weight, x, dst uint64, inputs, outputs int) error {
	if inputs <= 0 || inputs > math.MaxInt32 || outputs <= 0 || outputs > math.MaxInt32 || outputs%64 != 0 || weight == 0 || x == 0 || dst == 0 {
		return fmt.Errorf("invalid looped Q4 transpose: %d inputs, %d outputs", inputs, outputs)
	}
	rows, cols := uint32(inputs), uint32(outputs)
	if !r.kuda.enabled {
		if err := routedCUDAError("zero looped Q4 transpose", r.d.memset32(dst, 0, uintptr(outputs))); err != nil {
			return err
		}
		return r.gpuLaunch(td.kQ4TMatvec, outputs/64, min(64, (inputs+255)/256), 128,
			unsafe.Pointer(&weight), unsafe.Pointer(&x), unsafe.Pointer(&dst), unsafe.Pointer(&rows), unsafe.Pointer(&cols))
	}
	if err := r.loadKudaTranspose(); err != nil {
		return err
	}
	k := &r.transpose
	fn, blocks, parts, threads := k.plan(inputs, outputs)
	out := dst
	if parts > 1 {
		if k.partials == 0 {
			var buf uint64
			if err := r.allocate(&buf, 4*kudaTransposeFloats, true); err != nil {
				return err
			}
			k.partials = buf
		}
		out = k.partials
	}
	scales := weight + uint64(inputs)*uint64(outputs)/2
	if err := r.gpuLaunch(fn, blocks, parts, threads, unsafe.Pointer(&weight), unsafe.Pointer(&scales),
		unsafe.Pointer(&x), unsafe.Pointer(&out), unsafe.Pointer(&cols), unsafe.Pointer(&rows)); err != nil {
		return err
	}
	if parts > 1 {
		count := uint32(parts)
		if err := r.gpuLaunch(k.finish, (outputs+127)/128, 1, 128, unsafe.Pointer(&out), unsafe.Pointer(&dst),
			unsafe.Pointer(&cols), unsafe.Pointer(&count)); err != nil {
			return err
		}
	}
	r.stats.KudaQ4Transpose = true
	return nil
}
