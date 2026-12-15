//go:build linux && (amd64 || arm64)

package cuda

import (
	"context"
	"fmt"
	"math/rand"
	"os"
	"testing"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

func TestRecurrentMoECUDAIndexerProjectBatchParity(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	const width, hidden, outRows, tokens = 128, 2048, 67, 65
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

	rng := rand.New(rand.NewSource(407))
	weights := make([]uint16, outRows*hidden)
	for i := range weights {
		weights[i] = float32ToFloat16(float32(0.05 * rng.NormFloat64()))
	}
	input := make([]float32, tokens*hidden)
	for i := range input {
		input[i] = float32(rng.NormFloat64() + 0.01*float64(i/hidden))
	}
	got := make([]uint32, 64*outRows)
	want := make([]uint32, 64*outRows)
	err = r.withContext(func() error {
		var kernel uintptr
		if err := r.loadPrefillKernels(prefillKernel{"eos_rmoe_indexer_project", &kernel}); err != nil {
			return err
		}
		var weightsDev, inputDev, outputDev uint64
		if err := r.allocatePrefillBuffers(
			prefillBuffer{&weightsDev, len(weights) / 2},
			prefillBuffer{&inputDev, len(input)},
			prefillBuffer{&outputDev, tokens * outRows},
		); err != nil {
			return err
		}
		if err := routedCUDAError("upload indexer projection weights",
			r.d.upload(weightsDev, unsafe.Pointer(&weights[0]), uintptr(2*len(weights)))); err != nil {
			return err
		}
		if err := routedCUDAError("upload indexer projection input",
			r.d.upload(inputDev, unsafe.Pointer(&input[0]), uintptr(4*len(input)))); err != nil {
			return err
		}
		rows32, hidden32 := int32(outRows), int32(hidden)
		launch := func(n int, dst []uint32) error {
			if err := routedCUDAError("poison indexer projection output",
				r.d.memset32(outputDev, 0x7fc00001, uintptr(tokens*outRows))); err != nil {
				return err
			}
			if err := r.gpuLaunch(kernel, (outRows+3)/4, n, 128,
				unsafe.Pointer(&weightsDev), unsafe.Pointer(&inputDev), unsafe.Pointer(&outputDev),
				unsafe.Pointer(&rows32), unsafe.Pointer(&hidden32)); err != nil {
				return err
			}
			if err := routedCUDAError("download indexer projection output",
				r.d.download(unsafe.Pointer(&dst[0]), outputDev, uintptr(4*len(dst)))); err != nil {
				return err
			}
			for i, bits := range dst {
				if bits&0x7f800000 == 0x7f800000 {
					return fmt.Errorf("nonfinite indexer projection output at token %d, element %d: %#08x", i/outRows, i%outRows, bits)
				}
			}
			return nil
		}
		// The 65-token launch uses the original path for the same first 64 tokens.
		if err := launch(64, got); err != nil {
			return err
		}
		if err := launch(65, want); err != nil {
			return err
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	for i := range got {
		if got[i] != want[i] {
			t.Fatalf("indexer projection mismatch at token %d, element %d: batch=%#08x scalar=%#08x", i/outRows, i%outRows, got[i], want[i])
		}
	}
}
