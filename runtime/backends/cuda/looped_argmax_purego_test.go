//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"math"
	"testing"
	"unsafe"
)

func TestLoopedCUDAArgmaxPartialBlock(t *testing.T) {
	// Check the original CUDA path even when Kuda is enabled by the caller.
	t.Setenv("EOS_KUDA", "0")
	m := newLoopedTestVocab(t, "q4", 8, 1, 8)
	r, ld := m.r, m.loopedDevice()
	if err := r.withContext(func() error {
		if err := ld.ensureScratchLocked(); err != nil {
			return err
		}
		for _, n := range []int{1, 2, 3, 8, 31, 32, 33, 127, 128, 129, 255, 256, 257, 511, 1024, 1025, 8193} {
			for _, peak := range []float32{-1, 0, 1, float32(math.Inf(-1))} {
				v := make([]float32, n)
				for i := range v {
					v[i] = -10
					if math.IsInf(float64(peak), -1) {
						v[i] = peak
					}
				}
				v[n-1], v[n/2] = peak, peak
				ptr, err := ld.uploadF32Slice(v)
				if err != nil {
					return err
				}
				if err := ld.launchArgmax(ptr, n); err != nil {
					return err
				}
				var got int32
				if err := routedCUDAError("read token", r.d.download(unsafe.Pointer(&got), ld.argmaxOut, 4)); err != nil {
					return err
				}
				if want := loopedHostArgmax(v); got != want {
					return fmt.Errorf("n=%d max=%g got token %d, want %d", n, peak, got, want)
				}
			}
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}

// Only token zero starts as the incumbent on the host. A NaN at token
// one must not suppress token three when their reduction branches meet.
func TestLoopedCUDAArgmaxNaN(t *testing.T) {
	t.Setenv("EOS_KUDA", "0")
	m := newLoopedTestVocab(t, "q4", 8, 1, 8)
	r, ld := m.r, m.loopedDevice()
	if err := r.withContext(func() error {
		if err := ld.ensureScratchLocked(); err != nil {
			return err
		}
		ptr, err := ld.allocFloats(65537)
		if err != nil {
			return err
		}
		for _, n := range []int{4, 256, 257, 1024, 1025, 2049, 65537} {
			v := make([]float32, n)
			v[1], v[2], v[3] = float32(math.NaN()), 1, 3
			for _, first := range []bool{false, true} {
				if first {
					v[0] = float32(math.NaN())
				}
				if err := ld.uploadF32(ptr, v); err != nil {
					return err
				}
				if err := ld.launchArgmax(ptr, n); err != nil {
					return err
				}
				var got int32
				if err := routedCUDAError("read token", r.d.download(unsafe.Pointer(&got), ld.argmaxOut, 4)); err != nil {
					return err
				}
				if want := loopedHostArgmax(v); got != want {
					return fmt.Errorf("n=%d NaN at zero=%t got %d, want %d", n, first, got, want)
				}
			}
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}
