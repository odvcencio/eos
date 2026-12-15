//go:build linux && (amd64 || arm64)

package cuda

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"os"
	"testing"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

func TestRecurrentMoECUDAResidualWarp4Bits(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	const width = 128
	packing := backend.ExpertTQ3
	spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 42).Spec()
	m, err := NewResidentExperts(context.Background(), 0, width, width, 1, 1, 1, packing, spec,
		func(_ int, down bool) ([]byte, error) {
			if down {
				return make([]byte, packing.MatrixBytes(width, width)), nil
			}
			return make([]byte, packing.MatrixBytes(2*width, width)), nil
		}, 1)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = m.Close() })
	r := m.r
	if r.smMajor < 12 {
		t.Skipf("warp4 residual kernel requires sm_12x, got sm_%d", r.smMajor)
	}

	const (
		rows, cols, toks, outCols, groups = 8192, 256, 1024, 2048, 4
		packedWeights                     = rows*cols/2 + rows*groups*4
	)
	rng := rand.New(rand.NewSource(407))
	pw := make([]byte, packedWeights)
	for i := range pw {
		pw[i] = byte(rng.Intn(256))
	}
	for i := 0; i < rows*groups; i++ {
		scale := float32(1e-4 + rng.Float64()*(0.015-1e-4))
		bits := math.Float32bits(scale)
		binary.LittleEndian.PutUint32(pw[rows*cols/2+i*4:], bits)
	}
	x := make([]int8, toks*cols)
	for i := range x {
		x[i] = int8(rng.Intn(255) - 127)
	}
	clear(x[:cols])
	xs := make([]uint32, toks*groups)
	for i := range xs {
		scale := float32(1e-5 + rng.Float64()*(0.02-1e-5))
		if (i/groups)%23 == 0 && i%3 == 0 {
			scale = 0
		}
		if t := i / groups; t >= 1 && t < 18 {
			scale *= 500
		}
		xs[i] = math.Float32bits(scale)
	}
	norm := make([]float32, toks*groups*outCols)
	for i := range norm {
		norm[i] = float32(rng.NormFloat64())
	}
	clear(norm[groups*outCols : 4*groups*outCols])

	got := make([]uint32, toks*outCols)
	want := make([]uint32, toks*outCols)
	err = r.withContext(func() error {
		var wide, combine, warp4 uintptr
		if err := r.loadPrefillKernels(
			prefillKernel{"eos_delta_q4_project_wide", &wide},
			prefillKernel{"eos_rmoe_residual_combine", &combine},
			prefillKernel{"eos_rmoe_residual_warp4", &warp4},
		); err != nil {
			return err
		}
		var pwDev, pxDev, psDev, pnDev, pgDev, poDev uint64
		if err := r.allocatePrefillBuffers(
			prefillBuffer{&pwDev, len(pw) / 4},
			prefillBuffer{&pxDev, len(x) / 4},
			prefillBuffer{&psDev, len(xs)},
			prefillBuffer{&pnDev, len(norm)},
			prefillBuffer{&pgDev, toks * rows},
			prefillBuffer{&poDev, toks * outCols},
		); err != nil {
			return err
		}
		uploads := []struct {
			name string
			dst  uint64
			src  unsafe.Pointer
			n    uintptr
		}{
			{"packed q4 weights", pwDev, unsafe.Pointer(&pw[0]), uintptr(len(pw))},
			{"residual activations", pxDev, unsafe.Pointer(&x[0]), uintptr(len(x))},
			{"activation scales", psDev, unsafe.Pointer(&xs[0]), uintptr(4 * len(xs))},
			{"residual norm", pnDev, unsafe.Pointer(&norm[0]), uintptr(4 * len(norm))},
		}
		for _, u := range uploads {
			if err := routedCUDAError("upload "+u.name, r.d.upload(u.dst, u.src, u.n)); err != nil {
				return err
			}
		}
		rows32, cols32, toks32, out32, groups32 := int32(rows), int32(cols), int32(toks), int32(outCols), int32(groups)
		quarter := float32(0.25)
		check := func(dst []uint32) error {
			for i, bits := range dst {
				if bits&0x7f800000 == 0x7f800000 {
					return fmt.Errorf("nonfinite residual output at token %d, element %d: %#08x", i/outCols, i%outCols, bits)
				}
			}
			return nil
		}
		runWarp4 := func() error {
			if err := routedCUDAError("poison warp4 output", r.d.memset32(poDev, 0x7fc00001, uintptr(toks*outCols))); err != nil {
				return err
			}

			if err := r.gpuLaunch(warp4, 128, 16, 256,
				unsafe.Pointer(&pwDev), unsafe.Pointer(&pxDev), unsafe.Pointer(&psDev),
				unsafe.Pointer(&pnDev), unsafe.Pointer(&poDev)); err != nil {
				return err
			}
			if err := routedCUDAError("download warp4 output", r.d.download(unsafe.Pointer(&got[0]), poDev, uintptr(4*len(got)))); err != nil {
				return err
			}
			return check(got)
		}
		runCurrent := func() error {
			if err := routedCUDAError("poison wide output", r.d.memset32(pgDev, 0x7fc00001, uintptr(toks*rows))); err != nil {
				return err
			}
			if err := routedCUDAError("poison combine output", r.d.memset32(poDev, 0x7fc00001, uintptr(toks*outCols))); err != nil {
				return err
			}
			if err := r.gpuLaunch(wide, 128, 16, 256,
				unsafe.Pointer(&pwDev), unsafe.Pointer(&pxDev), unsafe.Pointer(&psDev),
				unsafe.Pointer(&pgDev), unsafe.Pointer(&rows32), unsafe.Pointer(&cols32), unsafe.Pointer(&toks32)); err != nil {
				return err
			}
			if err := r.gpuLaunch(combine, 16, 1024, 128,
				unsafe.Pointer(&pnDev), unsafe.Pointer(&pgDev), unsafe.Pointer(&poDev),
				unsafe.Pointer(&out32), unsafe.Pointer(&groups32), unsafe.Pointer(&quarter)); err != nil {
				return err
			}
			if err := routedCUDAError("download current output", r.d.download(unsafe.Pointer(&want[0]), poDev, uintptr(4*len(want)))); err != nil {
				return err
			}
			return check(want)
		}
		if err := runWarp4(); err != nil {
			return err
		}
		return runCurrent()
	})
	if err != nil {
		t.Fatal(err)
	}
	for i := range got {
		if got[i] != want[i] {
			t.Fatalf("residual warp4 mismatch at token %d, element %d: warp4=%#08x current=%#08x", i/outCols, i%outCols, got[i], want[i])
		}
	}
}
