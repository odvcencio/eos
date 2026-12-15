//go:build linux && (amd64 || arm64)

package eosruntime

import (
	"context"
	"math"
	"math/rand"
	"os"
	"slices"
	"testing"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/backends/cuda"
)

func TestRecurrentMoECUDADensePrefill(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	const hidden, expertWidth, streams = 256, 128, 4
	pack := backend.ExpertTQ3
	gpu, err := cuda.NewResidentExperts(context.Background(), 0, hidden, expertWidth, 1, 1, 1, pack, RecurrentMoETQ3Spec(),
		func(_ int, down bool) ([]byte, error) {
			if down {
				return make([]byte, pack.MatrixBytes(hidden, expertWidth)), nil
			}
			return make([]byte, pack.MatrixBytes(2*expertWidth, hidden)), nil
		}, 1)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := gpu.Close(); err != nil {
			t.Error(err)
		}
	})
	if err := gpu.EnableTQ3Prefill(backend.MaxResidentExpertPrefillBlock); err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewSource(583))
	vector := func(n int, amplitude float32) []float32 {
		data := make([]float32, n)
		for i := range data {
			data[i] = (rng.Float32()*2 - 1) * amplitude
		}
		return data
	}
	norm := func(n int) []float32 {
		data := vector(n, 0.25)
		for i := range data {
			data[i]++
		}
		return data
	}
	weight := func(t *testing.T, rows, cols int, format WeightQuantFormat) *LinearWeight {
		t.Helper()
		w, err := QuantizeLinearWeight(rows, cols, vector(rows*cols, 0.07), format, 64)
		if err != nil {
			t.Fatal(err)
		}
		return w
	}
	compare := func(t *testing.T, label string, got, want []float32) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("%s lengths %d and %d", label, len(got), len(want))
		}
		var largest float64
		for i := range want {
			d := math.Abs(float64(got[i]) - float64(want[i]))
			if math.IsNaN(d) || d > 1e-5 {
				t.Fatalf("%s at %d differs by %g, got %g want %g", label, i, d, got[i], want[i])
			}
			largest = max(largest, d)
		}
		t.Logf("%s max absolute difference %.8g", label, largest)
	}
	t.Run("residual mixing", func(t *testing.T) {
		const width, rank = streams * hidden, 64
		mix := recurrentMoEResidual{streams: streams, eps: 1e-6, norm: norm(width),
			mixDown: weight(t, rank, width, WeightFormatQ4), mixUp: weight(t, width, rank, WeightFormatQ4),
			inject: weight(t, streams, width, WeightFormatF32)}
		if err := mix.loadPrefill(gpu, 0, false); err != nil {
			t.Fatal(err)
		}
		for _, n := range []int{1, 5, 17, 512} {
			input := vector(n*width, 0.8)
			actual, expected := make([]float32, n*hidden), make([]float32, n*hidden)
			gotGates, wantGates := make([]float32, n*streams), make([]float32, n*streams)
			mix.mixBlock(input, expected, wantGates)
			if err := gpu.ForwardResidualMix(0, false, actual, gotGates, input); err != nil {
				t.Fatal(err)
			}
			compare(t, "mixed residuals", actual, expected)
			compare(t, "injection gates", gotGates, wantGates)
		}
	})
	t.Run("indexed attention budget crossover", func(t *testing.T) {
		const heads, kv, width, idxHeads, idxWidth, block, budget = 4, 2, 64, 2, 32, 4, 2048
		a := &recurrentMoEAttention{heads: heads, kvHeads: kv, headWidth: width, stride: kv * width, indexHeads: idxHeads,
			indexWidth: idxWidth, block: block, budget: budget, eps: 1e-6, invFrequency: []float64{1, 0.09, 0.01, 0.001},
			qNorm: norm(width), kNorm: norm(width), indexQNorm: norm(idxWidth), indexKNorm: norm(idxWidth),
			q: weight(t, 2*heads*width, hidden, WeightFormatQ4), k: weight(t, kv*width, hidden, WeightFormatQ4),
			v: weight(t, kv*width, hidden, WeightFormatQ4), out: weight(t, hidden, heads*width, WeightFormatQ4),
			index: &LinearWeight{Rows: idxWidth * (idxHeads + 1), Cols: hidden, Format: WeightFormatF32,
				F32: make([]float32, idxWidth*(idxHeads+1)*hidden)}}
		if err := a.loadPrefill(gpu, 0); err != nil {
			t.Fatal(err)
		}
		for _, tc := range []struct{ past, tokens int }{{0, 17}, {2050, 3}} {
			wantState := recurrentMoEAttentionState{keys: vector(tc.past*a.stride, 0.4), values: vector(tc.past*a.stride, 0.2),
				indexKeys: make([]float32, tc.past/a.block*a.indexWidth), indexSum: make([]float32, a.indexWidth), position: tc.past}
			gotState := wantState
			gotState.keys, gotState.values = slices.Clone(wantState.keys), slices.Clone(wantState.values)
			gotState.indexKeys, gotState.indexSum = slices.Clone(wantState.indexKeys), slices.Clone(wantState.indexSum)
			input := vector(tc.tokens*hidden, 0.9)
			actual, expected := make([]float32, len(input)), make([]float32, len(input))
			a.prefill(expected, input, &wantState)
			if err := a.prefillDevice(gpu, 0, actual, input, &gotState); err != nil {
				t.Fatal(err)
			}
			if gotState.position != wantState.position {
				t.Fatalf("positions differ: got %d want %d", gotState.position, wantState.position)
			}
			compare(t, "attention output", actual, expected)
			compare(t, "cached keys", gotState.keys, wantState.keys)
			compare(t, "cached values", gotState.values, wantState.values)
			compare(t, "index cache", gotState.indexKeys, wantState.indexKeys)
			compare(t, "index tail", gotState.indexSum, wantState.indexSum)
			next := vector(hidden, 0.9)
			a.step(actual[:hidden], next, &gotState)
			a.step(expected[:hidden], next, &wantState)
			compare(t, "CPU continuation", actual[:hidden], expected[:hidden])
		}
	})

	t.Run("max_residual_block_matches_split", func(t *testing.T) {
		const length = backend.MaxResidentExpertPrefillBlock
		const width = streams * hidden
		input := vector(length*width, 0.8)
		want, got := make([]float32, length*hidden), make([]float32, length*hidden)
		wantGates, gotGates := make([]float32, length*streams), make([]float32, length*streams)
		for start := 0; start < length; start += 512 {
			end := min(start+512, length)
			window := input[start*width : end*width]
			if err := gpu.ForwardResidualMix(0, false, want[start*hidden:end*hidden], wantGates[start*streams:end*streams], window); err != nil {
				t.Fatal(err)
			}
		}
		if err := gpu.ForwardResidualMix(0, false, got, gotGates, input); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, want) || !slices.Equal(gotGates, wantGates) {
			t.Fatal("maximum-size residual block differs from split execution")
		}
	})
}
