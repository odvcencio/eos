//go:build linux && (amd64 || arm64)

package cuda

import (
	"context"
	"math/rand"
	"os"
	"slices"
	"testing"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

func TestRecurrentMoECUDAIndexedAttentionDevicePosition(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	const hidden, heads, kvHeads, width, half, past, capacity = 128, 2, 1, 256, 32, 7, 12
	rng := rand.New(rand.NewSource(59))
	vector := func(n int) []float32 {
		result := make([]float32, n)
		for i := range result {
			result[i] = rng.Float32() - 0.5
		}
		return result
	}
	projection := func(rows, cols int) backend.Q4Projection {
		codes := make([]byte, rows*cols/2)
		_, _ = rng.Read(codes)
		scales := vector(rows * cols / backend.RoutedQ4GroupSize)
		for i := range scales {
			scales[i] = 0.01 * (scales[i] + 1)
		}
		return backend.Q4Projection{Rows: rows, Cols: cols, Codes: codes, Scales: scales}
	}
	packing := backend.ExpertTQ3
	spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 42).Spec()
	m, err := NewResidentExperts(context.Background(), 0, hidden, 128, 1, 1, 1, packing, spec,
		func(_ int, down bool) ([]byte, error) {
			if down {
				return make([]byte, packing.MatrixBytes(hidden, 128)), nil
			}
			return make([]byte, packing.MatrixBytes(256, hidden)), nil
		}, 1)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = m.Close() })
	if err := m.EnableTQ3Prefill(8); err != nil {
		t.Fatal(err)
	}
	if err := m.LoadIndexedAttention(0, backend.IndexedAttentionWeights{
		Heads: heads, KVHeads: kvHeads, Width: width, RotaryHalf: half, MaxVisible: capacity, Epsilon: 1e-6,
		Q: projection(2*heads*width, hidden), K: projection(kvHeads*width, hidden), V: projection(kvHeads*width, hidden),
		Output: projection(hidden, heads*width), QueryNorm: vector(width), KeyNorm: vector(width),
	}); err != nil {
		t.Fatal(err)
	}
	r, a := m.r, m.indexed
	if err := r.withContext(func() error {
		if err := a.reserveKV(r, capacity*kvHeads*width); err != nil {
			return err
		}
		var position uint64
		if err := r.allocate(&position, 4, true); err != nil {
			return err
		}
		index := int32(past)
		if err := routedCUDAError("upload indexed test position", r.d.upload(position, unsafe.Pointer(&index), 4)); err != nil {
			return err
		}
		keys, values := vector(a.kvElements), vector(a.kvElements)
		for _, tokens := range []int{1, 2, 3} {
			input, rotary := vector(tokens*hidden), vector(tokens*2*half)
			var want [][]float32
			for _, devicePosition := range []uint64{0, position} {
				if err := r.uploadPrefillVectors(prefillVector{&a.input, input}, prefillVector{&a.rotary, rotary},
					prefillVector{&a.kv, keys}, prefillVector{&a.values, values}); err != nil {
					return err
				}
				if err := a.forward(r, a.layers[0], a.input, a.rotary, a.kv, a.values, 0, devicePosition, past, tokens); err != nil {
					return err
				}
				got := [][]float32{make([]float32, len(input)), make([]float32, len(keys)), make([]float32, len(values))}
				if err := r.readPrefillVectors(prefillVector{&a.output, got[0]}, prefillVector{&a.kv, got[1]}, prefillVector{&a.values, got[2]}); err != nil {
					return err
				}
				if devicePosition == 0 {
					want = got
					continue
				}
				for i, label := range []string{"output", "key cache", "value cache"} {
					if !slices.Equal(got[i], want[i]) {
						t.Errorf("%d tokens: device %s differs from host-position %s", tokens, label, label)
					}
				}
			}
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	t.Run("splitk_parity", func(t *testing.T) {
		const spPast, spCap = 135, 144
		m2, err := NewResidentExperts(context.Background(), 0, hidden, 128, 1, 1, 1, packing, spec,
			func(_ int, down bool) ([]byte, error) {
				if down {
					return make([]byte, packing.MatrixBytes(hidden, 128)), nil
				}
				return make([]byte, packing.MatrixBytes(256, hidden)), nil
			}, 1)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = m2.Close() })
		if err := m2.EnableTQ3Prefill(32); err != nil {
			t.Fatal(err)
		}
		if err := m2.LoadIndexedAttention(0, backend.IndexedAttentionWeights{
			Heads: heads, KVHeads: kvHeads, Width: width, RotaryHalf: half, MaxVisible: spCap, Epsilon: 1e-6,
			Q: projection(2*heads*width, hidden), K: projection(kvHeads*width, hidden), V: projection(kvHeads*width, hidden),
			Output: projection(hidden, heads*width), QueryNorm: vector(width), KeyNorm: vector(width),
		}); err != nil {
			t.Fatal(err)
		}
		r2, a2 := m2.r, m2.indexed
		if err := r2.withContext(func() error {
			if err := a2.reserveKV(r2, spCap*kvHeads*width); err != nil {
				return err
			}
			var pos uint64
			if err := r2.allocate(&pos, 4, true); err != nil {
				return err
			}
			idx := int32(spPast)
			if err := routedCUDAError("upload splitk test position", r2.d.upload(pos, unsafe.Pointer(&idx), 4)); err != nil {
				return err
			}
			keys, values := vector(a2.kvElements), vector(a2.kvElements)
			for _, tokens := range []int{1, 2, 3} {
				input, rotary := vector(tokens*hidden), vector(tokens*2*half)
				var want [][]float32
				for _, devPos := range []uint64{0, pos} {
					if err := r2.uploadPrefillVectors(prefillVector{&a2.input, input}, prefillVector{&a2.rotary, rotary},
						prefillVector{&a2.kv, keys}, prefillVector{&a2.values, values}); err != nil {
						return err
					}
					if err := a2.forward(r2, a2.layers[0], a2.input, a2.rotary, a2.kv, a2.values, 0, devPos, spPast, tokens); err != nil {
						return err
					}
					got := [][]float32{make([]float32, len(input)), make([]float32, len(keys)), make([]float32, len(values))}
					if err := r2.readPrefillVectors(prefillVector{&a2.output, got[0]}, prefillVector{&a2.kv, got[1]}, prefillVector{&a2.values, got[2]}); err != nil {
						return err
					}
					if devPos == 0 {
						want = got
						continue
					}
					for i, label := range []string{"output", "key cache", "value cache"} {
						if !slices.Equal(got[i], want[i]) {
							t.Errorf("splitk %d tokens: device %s differs from host-position %s", tokens, label, label)
						}
					}
				}
			}
			return nil
		}); err != nil {
			t.Fatal(err)
		}
	})
}
