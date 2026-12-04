//go:build linux && (amd64 || arm64)

package eosruntime

import (
	"context"
	"encoding/binary"
	"math"
	"os"
	"testing"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/backends/cuda"
	"m31labs.dev/turboquant"
)

func qwen4TestQ4Matrix(t *testing.T, rows, cols, salt int) []byte {
	t.Helper()
	raw := make([]byte, rows*cols*4)
	for i := 0; i < rows*cols; i++ {
		value := float32((i*13+salt)%37-18) / 128
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(value))
	}
	packed, err := PackQwen4ExpertMatrix(SafeTensorData{DType: "F32", Shape: []int64{int64(rows), int64(cols)}, Bytes: raw}, rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	return packed
}

func TestQwen4CUDASelectedExpertPages(t *testing.T) {
	if os.Getenv("EOS_TEST_QWEN4_CUDA") != "1" {
		t.Skip("set EOS_TEST_QWEN4_CUDA=1 on a CUDA device")
	}
	old := backend.SetGEMVScalarOverride(true) // The CUDA kernel multiplies Q4 weights by FP32 inputs.
	t.Cleanup(func() { backend.SetGEMVScalarOverride(old) })
	const hidden, width, topK = 128, 64, 2
	pages := []backend.Q4ExpertPage{
		{GateUp: qwen4TestQ4Matrix(t, 2*width, hidden, 0), Down: qwen4TestQ4Matrix(t, hidden, width, 7)},
		{GateUp: qwen4TestQ4Matrix(t, 2*width, hidden, 13), Down: qwen4TestQ4Matrix(t, hidden, width, 3)},
	}
	x := make([]float32, hidden)
	for i := range x {
		x[i] = float32(i%23-11) / 23
	}
	routes := []Qwen4Route{{Expert: 0, Weight: 0.7}, {Expert: 1, Weight: 0.3}}
	model := Qwen4MoE{width: width, hidden: hidden, packed: func(_, id int) (backend.Q4ExpertPage, error) { return pages[id], nil }}
	want, got := make([]float32, hidden), make([]float32, hidden)
	if err := model.forwardPacked(want, x, routes); err != nil {
		t.Fatal(err)
	}
	gpu, err := cuda.NewRoutedQ4(0, hidden, width, topK)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := gpu.Close(); err != nil {
			t.Error(err)
		}
	})
	model.accelerator = gpu
	if err := model.forwardPacked(got, x, routes); err != nil {
		t.Fatal(err)
	}
	var maxError float64
	for i, actual := range got {
		delta := math.Abs(float64(actual - want[i]))
		if math.IsNaN(delta) || delta > 2e-6 {
			t.Fatalf("CUDA output %d = %g, CPU = %g", i, actual, want[i])
		}
		maxError = max(maxError, delta)
	}
	stats := gpu.Stats()
	if stats.ExpertBatches != 1 || stats.ExpertEvaluations != topK || stats.ExpertBytesUploaded != stats.ExpertBufferBytes {
		t.Fatalf("unexpected CUDA transfer counters: %+v", stats)
	}
	t.Logf("%s expert parity max absolute delta %.9g, %d bytes uploaded", stats.Device, maxError, stats.ExpertBytesUploaded)
}

func TestQwen4CUDAExpertCache(t *testing.T) {
	if os.Getenv("EOS_TEST_QWEN4_CUDA") != "1" {
		t.Skip("set EOS_TEST_QWEN4_CUDA=1 on a CUDA device")
	}
	const hidden, width, topK = 128, 64, 2
	var experts [4]backend.Q4ExpertPage
	for i := range experts {
		experts[i] = backend.Q4ExpertPage{Layer: i / 2, Expert: i % 2,
			GateUp: qwen4TestQ4Matrix(t, 2*width, hidden, 3*i), Down: qwen4TestQ4Matrix(t, hidden, width, 7*i)}
	}
	pageBytes := uint64(len(experts[0].GateUp) + len(experts[0].Down))
	open := func(budget int64) *cuda.RoutedQ4 {
		t.Helper()
		gpu, err := cuda.NewRoutedQ4WithCache(0, hidden, width, topK, budget)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := gpu.Close(); err != nil {
				t.Error(err)
			}
		})
		return gpu
	}
	staged := open(0)
	fallback := open(int64(topK*pageBytes) - 1)
	cached := open(int64(3*pageBytes) + 1)
	if s := cached.Stats(); s.CacheSlots != 3 || s.CacheBytes != 3*pageBytes || s.ExpertBufferBytes != s.CacheBytes {
		t.Fatalf("unexpected cache allocation: %+v", s)
	}
	x, want, got := make([]float32, hidden), make([]float32, hidden), make([]float32, hidden)
	weights := []float32{0.7, 0.3}
	for step, batch := range []struct {
		ids                     [2]int
		hits, misses, evictions uint64
	}{
		{[2]int{0, 1}, 0, 2, 0},
		{[2]int{0, 1}, 2, 0, 0},
		{[2]int{1, 0}, 2, 0, 0},
		{[2]int{2, 0}, 1, 1, 0}, // Same expert number in two layers.
		{[2]int{3, 1}, 1, 1, 1}, // 1 is LRU but is needed after the miss. Evict 2.
		{[2]int{2, 3}, 1, 1, 1}, // Reload 2 and evict 0.
		{[2]int{3, 1}, 2, 0, 0},
		{[2]int{0, 0}, 1, 1, 1}, // A repeated key shares the newly loaded slot.
	} {
		pages := []backend.Q4ExpertPage{experts[batch.ids[0]], experts[batch.ids[1]]}
		for i := range x {
			x[i] = float32((i+step)%23-11) / 23
		}
		if err := staged.Forward(want, x, weights, pages); err != nil {
			t.Fatal(err)
		}
		before := cached.Stats()
		if err := cached.Forward(got, x, weights, pages); err != nil {
			t.Fatal(err)
		}
		for i := range got {
			if delta := math.Abs(float64(got[i] - want[i])); math.IsNaN(delta) || delta > 1e-6 {
				t.Fatalf("batch %v output[%d] = %g, staging = %g", batch.ids, i, got[i], want[i])
			}
		}
		after := cached.Stats()
		if after.CacheHits-before.CacheHits != batch.hits || after.CacheMisses-before.CacheMisses != batch.misses ||
			after.CacheEvictions-before.CacheEvictions != batch.evictions || after.ExpertBytesUploaded-before.ExpertBytesUploaded != batch.misses*pageBytes ||
			after.ExpertBatches-before.ExpertBatches != 1 || after.ExpertEvaluations-before.ExpertEvaluations != topK {
			t.Fatalf("batch %v: before %+v, after %+v", batch.ids, before, after)
		}
	}
	for range 2 {
		if err := fallback.Forward(got, x, weights, experts[:topK]); err != nil {
			t.Fatal(err)
		}
	}
	if s := fallback.Stats(); s.CacheSlots != 0 || s.CacheBytes != 0 || s.CacheHits+s.CacheMisses+s.CacheEvictions != 0 ||
		s.ExpertBufferBytes != topK*pageBytes || s.ExpertBytesUploaded != 2*topK*pageBytes {
		t.Fatalf("undersized cache should use staging: %+v", s)
	}
}

func TestQwen4CUDAResidentExperts(t *testing.T) {
	if os.Getenv("EOS_TEST_QWEN4_CUDA") != "1" {
		t.Skip("set EOS_TEST_QWEN4_CUDA=1 on a CUDA device")
	}
	old := backend.SetGEMVScalarOverride(true)
	t.Cleanup(func() { backend.SetGEMVScalarOverride(old) })
	const hidden, width, topK, layers, experts = 256, 128, 2, 2, 3
	for _, packing := range []backend.ExpertPacking{backend.ExpertQ4, backend.ExpertTQ3} {
		t.Run(string(packing), func(t *testing.T) {
			var banks [layers][2][]byte
			var refs [layers][experts][2]*LinearWeight
			for layer := range layers {
				for id := range experts {
					for side, dims := range [][2]int{{2 * width, hidden}, {hidden, width}} {
						rows, cols := dims[0], dims[1]
						raw := make([]byte, rows*cols*4)
						for i := range rows * cols {
							value := float32((i*13+layer*9+id*7+side*3)%37-18) / 128
							binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(value))
						}
						data := SafeTensorData{DType: "F32", Shape: []int64{int64(rows), int64(cols)}, Bytes: raw}
						page, err := PackQwen4ExpertWeights(data, rows, cols, packing)
						if err != nil {
							t.Fatal(err)
						}
						banks[layer][side] = append(banks[layer][side], page...)
						if packing == backend.ExpertQ4 {
							refs[layer][id][side], err = qwen4PackedMatrix(page, rows, cols)
							if err != nil {
								t.Fatal(err)
							}
							continue
						}
						values := make([]float32, rows*cols)
						group := packing.GroupSize()
						blockBytes := turboquant.PackedSize(group, 3)
						codes := rows * cols * 3 / 8
						for i := range len(values) / group {
							block := values[i*group : (i+1)*group]
							qwen4TQ3Quantizer.DequantizeTo(block, page[i*blockBytes:(i+1)*blockBytes])
							norm := math.Float32frombits(binary.LittleEndian.Uint32(page[codes+i*4:]))
							for j := range block {
								block[j] *= norm
							}
						}
						refs[layer][id][side] = &LinearWeight{Rows: rows, Cols: cols, Format: WeightFormatF32, F32: values}
					}
				}
			}
			gpu, err := cuda.NewResidentExperts(context.Background(), 0, hidden, width, topK, layers, experts, packing, Qwen4TQ3Spec(),
				func(layer int, down bool) ([]byte, error) {
					if down {
						return banks[layer][1], nil
					}
					return banks[layer][0], nil
				})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = gpu.Close() })
			x := make([]float32, hidden)
			for i := range x {
				x[i] = float32(i%23-11) / 23
			}
			routes := []Qwen4Route{{Expert: 2, Weight: 0.7}, {Expert: 0, Weight: 0.3}}
			var maxError float64
			for layer := range layers {
				want, got, partial, gu := make([]float32, hidden), make([]float32, hidden), make([]float32, hidden), make([]float32, width*2)
				for _, route := range routes {
					weights := refs[layer][route.Expert]
					weights[0].MatVec(gu, x, nil)
					for i, val := range gu[:width] {
						gu[i] = val * qwen4Sigmoid(val) * gu[width+i]
					}
					weights[1].MatVec(partial, gu[:width], nil)
					for i, val := range partial {
						want[i] += val * route.Weight
					}
				}
				if err := gpu.ForwardResident(layer, got, x, routes); err != nil {
					t.Fatal(err)
				}
				for i, val := range got {
					delta := math.Abs(float64(val - want[i]))
					if math.IsNaN(delta) || delta > 2e-6 {
						t.Fatalf("resident output %d at layer %d = %g, want %g", i, layer, val, want[i])
					}
					maxError = max(maxError, delta)
				}
			}
			stats := gpu.Stats()
			bankBytes := uint64(layers * experts * (packing.MatrixBytes(2*width, hidden) + packing.MatrixBytes(hidden, width)))
			if stats.ExpertBatches != layers || stats.ExpertEvaluations != layers*topK || stats.ExpertBytesUploaded != 0 ||
				stats.ExpertBufferBytes != 0 || stats.ResidentExpertBytes != bankBytes || stats.StartupExpertBytes != bankBytes {
				t.Fatalf("unexpected resident CUDA transfer counters: %+v", stats)
			}
			t.Logf("%s resident %s parity max |delta| %.9g, %d start bytes, %d hot bytes", stats.Device, packing, maxError, stats.StartupExpertBytes, stats.ExpertBytesUploaded)
		})
	}
}
