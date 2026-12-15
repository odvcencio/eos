//go:build linux && (amd64 || arm64)

package cuda

import (
	"context"
	"math/rand"
	"os"
	"slices"
	"testing"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

func TestRecurrentMoECUDAResidualAddNormMatchesSeparate(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	const hidden, streams, rank, expertWidth = 2048, 4, 256, 128
	const width = hidden * streams
	rng := rand.New(rand.NewSource(71))
	values := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = rng.Float32() - 0.5
		}
		return out
	}
	projection := func(rows, cols int) backend.Q4Projection {
		codes := make([]byte, rows*cols/2)
		_, _ = rng.Read(codes)
		scales := values(rows * cols / backend.RoutedQ4GroupSize)
		for i := range scales {
			scales[i] = (scales[i] + 1) / 4096
		}
		return backend.Q4Projection{Rows: rows, Cols: cols, Codes: codes, Scales: scales}
	}
	packing := backend.ExpertTQ3
	spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 42).Spec()
	m, err := NewResidentExperts(context.Background(), 0, hidden, expertWidth, 1, 1, 1, packing, spec,
		func(_ int, down bool) ([]byte, error) {
			if down {
				return make([]byte, packing.MatrixBytes(hidden, expertWidth)), nil
			}
			return make([]byte, packing.MatrixBytes(2*expertWidth, hidden)), nil
		}, 1)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = m.Close() })
	if err := m.EnableTQ3Prefill(3); err != nil {
		t.Fatal(err)
	}
	if err := m.LoadResidualMix(0, true, backend.ResidualMixWeights{
		Down: projection(rank, width), Up: projection(width, rank), Norm: values(width),
		Injection: values(width * streams), Streams: streams, Epsilon: 1e-6,
	}); err != nil {
		t.Fatal(err)
	}
	s, r := m.residual, m.r
	if !s.hasShortKernels(3) {
		t.Skip("short Q4 residual kernels unavailable")
	}
	var source, update uint64
	weight := s.layers[0][1]
	if err := r.withContext(func() error {
		if err := r.allocatePrefillBuffers(prefillBuffer{&source, 3 * width}, prefillBuffer{&update, 3 * hidden}); err != nil {
			return err
		}
		const tokens = 3
		input, delta, gates := values(tokens*width), values(tokens*hidden), values(tokens*streams)
		var want [][]float32
		for _, fused := range []bool{false, true} {
			if err := r.uploadPrefillVectors(prefillVector{&source, input}, prefillVector{&update, delta},
				prefillVector{&s.injection, gates}); err != nil {
				return err
			}
			if fused {
				if err := s.injectBeforeMix(r, weight, source, update, tokens); err != nil {
					return err
				}
			} else {
				if err := s.injectBlock(r, source, update, s.injection, tokens); err != nil {
					return err
				}
				if err := s.forward(r, weight, tokens, source); err != nil {
					return err
				}
			}
			got := [][]float32{make([]float32, len(input)), make([]float32, len(input)), make([]float32, len(delta)), make([]float32, len(gates))}
			if err := r.readPrefillVectors(prefillVector{&source, got[0]}, prefillVector{&s.input, got[1]},
				prefillVector{&s.mixed, got[2]}, prefillVector{&s.injection, got[3]}); err != nil {
				return err
			}
			if !fused {
				want = got
				continue
			}
			for i, name := range []string{"updated streams", "normalized streams", "mixed output", "injection gates"} {
				if !slices.Equal(got[i], want[i]) {
					t.Errorf("%d tokens: fused %s differs", tokens, name)
				}
			}
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}
