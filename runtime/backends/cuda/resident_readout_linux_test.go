//go:build linux && (amd64 || arm64)

package cuda

import (
	"context"
	"math"
	"os"
	"testing"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

func TestRecurrentMoECUDAResidentGreedyReadout(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	const hidden, streams, rank, rows = 384, 4, 64, 173
	if !backend.Q4MatVecQuantizesInput(hidden, backend.RoutedQ4GroupSize) {
		t.Skip("resident routed decode requires the AVX2 Q4 activation path")
	}
	const width = hidden * streams
	packing := backend.ExpertTQ3
	spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 42).Spec()
	m, err := NewResidentExperts(context.Background(), 0, hidden, hidden, 1, 1, 1, packing, spec,
		func(_ int, down bool) ([]byte, error) {
			if down {
				return make([]byte, packing.MatrixBytes(hidden, hidden)), nil
			}
			return make([]byte, packing.MatrixBytes(2*hidden, hidden)), nil
		}, 1)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = m.Close() })
	if err := m.EnableTQ3Prefill(2); err != nil {
		t.Fatal(err)
	}
	projection := func(rows, cols int) backend.Q4Projection {
		weight := backend.Q4Projection{Rows: rows, Cols: cols, Codes: make([]byte, rows*cols/2), Scales: make([]float32, rows*cols/64)}
		for i := range weight.Codes {
			weight.Codes[i] = byte(i*13 + i/7*31)
		}
		for i := range weight.Scales {
			weight.Scales[i] = float32(i%13+1) / 2140
		}
		return weight
	}
	norm := make([]float32, width)
	for i := range norm {
		norm[i] = 1 + float32(i%9)/100
	}
	weights := backend.ResidualMixWeights{Down: projection(rank, width), Up: projection(width, rank),
		Norm: norm, Streams: streams, Epsilon: 1e-6, Injection: make([]float32, width*streams)}
	if err := m.LoadResidualMix(0, false, weights); err != nil {
		t.Fatal(err)
	}
	head := projection(rows, hidden)
	if err := m.LoadQ4VocabHead(rows, hidden, head.Codes, head.Scales); err != nil {
		t.Fatal(err)
	}
	weights.Injection = nil
	if err := m.LoadGreedyReadout(weights); err != nil {
		t.Fatal(err)
	}
	if err := m.EnableRoutedDecodeGraph(); err != nil {
		t.Fatal(err)
	}
	r := m.r
	var input, output uint64
	var graph uintptr
	if err := r.withContext(func() error {
		if err := r.allocatePrefillBuffers(prefillBuffer{&input, width}, prefillBuffer{&output, 2}); err != nil {
			return err
		}
		var err error
		graph, err = r.decodeGraphs.capture(r, func() error { return m.enqueueGreedyReadout(input, output) })
		return err
	}); err != nil {
		t.Fatal(err)
	}
	tokens := make(map[int32]bool)
	for seed := range 5 {
		residuals, mixed := make([]float32, width), make([]float32, hidden)
		for i := range residuals {
			residuals[i] = float32(i*(17+seed)%157-78) / 83
		}
		if err := m.ForwardResidualMix(0, false, mixed, make([]float32, streams), residuals); err != nil {
			t.Fatal(err)
		}
		want, err := m.ForwardGreedyVocabHead(mixed)
		if err != nil {
			t.Fatal(err)
		}
		var result [2]int32
		if err := r.withContext(func() error {
			if err := r.uploadPrefillVectors(prefillVector{&input, residuals}); err != nil {
				return err
			}
			if err := routedCUDAError("replay fused vocabulary choice", r.decodeGraphs.launch(graph, r.decodeGraphs.stream)); err != nil {
				return err
			}
			return routedCUDAError("read fused vocabulary choice", r.d.download(unsafe.Pointer(&result[0]), output, 8))
		}); err != nil {
			t.Fatal(err)
		}
		if result != [2]int32{want, math.MaxInt32} {
			t.Fatalf("input %d: got %v, want token %d with no invalid rows", seed, result, want)
		}
		tokens[want] = true
	}
	if len(tokens) < 2 {
		t.Fatal("test inputs must select more than one vocabulary token")
	}
	t.Run("short block logits", func(t *testing.T) {
		const n = backend.RecurrentMoEMaxDraftTokens + 1
		rounded := make([]float32, n*hidden)
		got, want := make([]float32, n*rows), make([]float32, n*rows)
		for tkn := range n {
			raw := make([]float32, hidden)
			for i := range raw {
				raw[i] = float32(i*(17+tkn)%173-86) / 93
			}
			if err := m.ForwardVocabHead(want[tkn*rows:(tkn+1)*rows], raw); err != nil {
				t.Fatal(err)
			}
			backend.CopyQ4MatVecInput(rounded[tkn*hidden:(tkn+1)*hidden], raw, backend.RoutedQ4GroupSize)
		}
		if err := r.withContext(func() error {
			var input, output uint64
			if err := r.allocatePrefillBuffers(prefillBuffer{&input, len(rounded)}, prefillBuffer{&output, len(got)}); err != nil {
				return err
			}
			if err := r.uploadPrefillVectors(prefillVector{&input, rounded}); err != nil {
				return err
			}
			rows, cols, count := int32(rows), int32(hidden), int32(n)
			if err := r.gpuLaunch(m.vocabShort, (int(rows)+3)/4, 1, 128, unsafe.Pointer(&m.vocabWeights),
				unsafe.Pointer(&input), unsafe.Pointer(&output), unsafe.Pointer(&rows), unsafe.Pointer(&cols), unsafe.Pointer(&count)); err != nil {
				return err
			}
			return r.readPrefillVectors(prefillVector{&output, got})
		}); err != nil {
			t.Fatal(err)
		}
		for i, value := range got {
			if math.Float32bits(value) != math.Float32bits(want[i]) {
				t.Fatalf("logit %d differs: got %.9g want %.9g", i, value, want[i])
			}
		}
	})
}
