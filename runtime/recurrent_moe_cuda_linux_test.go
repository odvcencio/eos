//go:build linux && (amd64 || arm64)

package eosruntime

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"testing"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/backends/cuda"
	"m31labs.dev/turboquant"
)

func recurrentMoETestQ4Matrix(t *testing.T, rows, cols, salt int) []byte {
	t.Helper()
	raw := make([]byte, rows*cols*4)
	for i := 0; i < rows*cols; i++ {
		value := float32((i*13+salt)%37-18) / 128
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(value))
	}
	packed, err := PackRecurrentMoEExpertMatrix(SafeTensorData{DType: "F32", Shape: []int64{int64(rows), int64(cols)}, Bytes: raw}, rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	return packed
}

func TestRecurrentMoECUDASelectedExpertPages(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	old := backend.SetGEMVScalarOverride(true) // The CUDA kernel multiplies Q4 weights by FP32 inputs.
	t.Cleanup(func() { backend.SetGEMVScalarOverride(old) })
	const hidden, width, topK = 128, 64, 2
	pages := []backend.Q4ExpertPage{
		{GateUp: recurrentMoETestQ4Matrix(t, 2*width, hidden, 0), Down: recurrentMoETestQ4Matrix(t, hidden, width, 7)},
		{GateUp: recurrentMoETestQ4Matrix(t, 2*width, hidden, 13), Down: recurrentMoETestQ4Matrix(t, hidden, width, 3)},
	}
	x := make([]float32, hidden)
	for i := range x {
		x[i] = float32(i%23-11) / 23
	}
	routes := []RecurrentMoERoute{{Expert: 0, Weight: 0.7}, {Expert: 1, Weight: 0.3}}
	model := RecurrentMoEMoE{width: width, hidden: hidden, packed: func(_, id int) (backend.Q4ExpertPage, error) { return pages[id], nil }}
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

func TestRecurrentMoECUDAExpertCache(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	const hidden, width, topK = 128, 64, 2
	var experts [4]backend.Q4ExpertPage
	for i := range experts {
		experts[i] = backend.Q4ExpertPage{Layer: i / 2, Expert: i % 2,
			GateUp: recurrentMoETestQ4Matrix(t, 2*width, hidden, 3*i), Down: recurrentMoETestQ4Matrix(t, hidden, width, 7*i)}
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

func TestRecurrentMoECUDAResidentExperts(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	old := backend.SetGEMVScalarOverride(true)
	t.Cleanup(func() { backend.SetGEMVScalarOverride(old) })
	const hidden, width, topK, layers, experts = 256, 128, 2, 2, 3
	for _, tc := range []struct {
		name      string
		packing   backend.ExpertPacking
		normBytes int
		tile      int
	}{
		{"q4", backend.ExpertQ4, 0, 4},
		{"tq3", backend.ExpertTQ3, 4, 4},
		{"tq3-8-bit-norms", backend.ExpertTQ3, 1, 4},
		{"tq3-8-bit-norms-wide-tile", backend.ExpertTQ3, 1, 8},
		{"tq3-8-bit-norms-tile-16", backend.ExpertTQ3, 1, 16},
	} {
		t.Run(tc.name, func(t *testing.T) {
			packing := tc.packing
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
						page, err := PackRecurrentMoEExpertWeights(data, rows, cols, packing)
						if err != nil {
							t.Fatal(err)
						}
						banks[layer][side] = append(banks[layer][side], page...)
						if packing == backend.ExpertQ4 {
							refs[layer][id][side], err = recurrentMoEPackedMatrix(page, rows, cols)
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
							recurrentMoETQ3Quantizer.DequantizeTo(block, page[i*blockBytes:(i+1)*blockBytes])
							norm := math.Float32frombits(binary.LittleEndian.Uint32(page[codes+i*4:]))
							if tc.normBytes == 1 && norm > 0 {
								norm = float32(math.Exp2(math.Round(math.Log2(float64(norm))*8) / 8))
							}
							for j := range block {
								block[j] *= norm
							}
						}
						refs[layer][id][side] = &LinearWeight{Rows: rows, Cols: cols, Format: WeightFormatF32, F32: values}
					}
				}
			}
			gpu, err := cuda.NewResidentExperts(context.Background(), 0, hidden, width, topK, layers, experts, packing, RecurrentMoETQ3Spec(),
				func(layer int, down bool) ([]byte, error) {
					if down {
						return banks[layer][1], nil
					}
					return banks[layer][0], nil
				}, tc.normBytes)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = gpu.Close() })
			x := make([]float32, hidden)
			for i := range x {
				x[i] = float32(i%23-11) / 23
			}
			routes := []RecurrentMoERoute{{Expert: 2, Weight: 0.7}, {Expert: 0, Weight: 0.3}}
			var maxError float64
			for layer := range layers {
				want, got, partial, gu := make([]float32, hidden), make([]float32, hidden), make([]float32, hidden), make([]float32, width*2)
				for _, route := range routes {
					weights := refs[layer][route.Expert]
					weights[0].MatVec(gu, x, nil)
					for i, val := range gu[:width] {
						gu[i] = val * recurrentMoESigmoid(val) * gu[width+i]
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
			if tc.normBytes == 1 {
				bankBytes -= uint64(layers * experts * 9 * hidden * width / backend.RoutedTQ3GroupSize)
			}
			if stats.ExpertBatches != layers || stats.ExpertEvaluations != layers*topK || stats.ExpertBytesUploaded != 0 ||
				stats.ExpertBufferBytes != 0 || stats.ResidentExpertBytes != bankBytes || stats.StartupExpertBytes != bankBytes {
				t.Fatalf("unexpected resident CUDA transfer counters: %+v", stats)
			}
			t.Logf("%s resident %s parity max |delta| %.9g, %d start bytes, %d hot bytes", stats.Device, packing, maxError, stats.StartupExpertBytes, stats.ExpertBytesUploaded)
			if packing != backend.ExpertTQ3 {
				return
			}
			const tokens = 19
			if err := gpu.EnableTQ3PrefillWithTile(tokens, tc.tile); err != nil {
				t.Fatal(err)
			}
			block := make([]float32, tokens*hidden)
			for i := range block {
				block[i] = float32((i+i/hidden*9)%31-15) / 31
			}
			var blockRoutes []RecurrentMoERoute
			for i := range tokens {
				blockRoutes = append(blockRoutes, RecurrentMoERoute{Expert: 2, Weight: 0.6}, RecurrentMoERoute{Expert: i % 2, Weight: 0.4})
			}
			want, got := make([]float32, len(block)), make([]float32, len(block))
			for i := range tokens {
				start, end := i*hidden, (i+1)*hidden
				if err := gpu.ForwardResident(1, want[start:end], block[start:end], blockRoutes[i*topK:(i+1)*topK]); err != nil {
					t.Fatal(err)
				}
			}
			if err := gpu.ForwardResidentBlock(1, got, block, blockRoutes); err != nil {
				t.Fatal(err)
			}
			for i, expected := range want {
				delta := math.Abs(float64(got[i] - expected))
				if math.IsNaN(delta) || delta > 2e-6 {
					t.Fatalf("resident prefill output %d = %g, want %g", i, got[i], expected)
				}
			}
			stats = gpu.Stats()
			if stats.PrefillExpertBlocks != 1 || stats.PrefillExpertTokens != tokens || stats.ExpertBatches != layers+2*tokens ||
				stats.ExpertEvaluations != (layers+2*tokens)*topK || stats.ExpertBytesUploaded != 0 || stats.ResidentExpertBytes != bankBytes {
				t.Fatalf("unexpected resident prefill counters: %+v", stats)
			}
		})
	}
}

func TestRecurrentMoECUDAResidentSharedExpertBF16(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	const hidden, width, sharedWidth, experts, topK, tokens = 256, 128, 133, 3, 2, 9
	packed := backend.ExpertTQ3
	weights := func(rows, cols, salt int) SafeTensorData {
		raw := make([]byte, rows*cols*2)
		for i := range rows * cols {
			v := float32((i*13+i/cols*7+salt)%101-50) / 547
			binary.LittleEndian.PutUint16(raw[2*i:], uint16(math.Float32bits(v)>>16))
		}
		return SafeTensorData{DType: "BF16", Shape: []int64{int64(rows), int64(cols)}, Bytes: raw}
	}
	var banks [2][]byte
	for side, shape := range [][2]int{{2 * width, hidden}, {hidden, width}} {
		for expert := range experts {
			page, err := PackRecurrentMoEExpertWeights(weights(shape[0], shape[1], expert*13+side), shape[0], shape[1], packed)
			if err != nil {
				t.Fatal(err)
			}
			banks[side] = append(banks[side], page...)
		}
	}
	gpu, err := cuda.NewResidentExperts(context.Background(), 0, hidden, width, topK, 1, experts, packed, RecurrentMoETQ3Spec(),
		func(_ int, down bool) ([]byte, error) {
			if down {
				return banks[1], nil
			}
			return banks[0], nil
		}, 1)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = gpu.Close() })
	if err := gpu.EnableTQ3Prefill(tokens); err != nil {
		t.Fatal(err)
	}
	prefix := "model.language_model." + "layers.0.mlp."
	tensors := map[string]SafeTensorData{
		prefix + "gate.weight":                    weights(experts, hidden, 11),
		prefix + "shared_expert_gate.weight":      weights(1, hidden, 7),
		prefix + "shared_expert.gate_proj.weight": weights(sharedWidth, hidden, 12),
		prefix + "shared_expert.up_proj.weight":   weights(sharedWidth, hidden, 3),
		prefix + "shared_expert.down_proj.weight": weights(hidden, sharedWidth, 121),
	}
	read := func(name string, _ *int64) (SafeTensorData, error) {
		data, ok := tensors[name]
		if !ok {
			return SafeTensorData{}, fmt.Errorf("missing fixture tensor %s", name)
		}
		return data, nil
	}
	cfg := RecurrentMoETextConfig{HiddenSize: hidden, NumLayers: 1, NumExperts: experts, ExpertWidth: width,
		SharedExpertWidth: sharedWidth, ExpertsPerToken: topK, Activation: "silu"}
	oracle, err := NewRecurrentMoEMoE(cfg, 0, read, RecurrentMoEMoEOptions{Resident: gpu})
	if err != nil {
		t.Fatal(err)
	}
	input := make([]float32, tokens*hidden)
	for i := range input {
		input[i] = float32((i*19+i/hidden*9)%173-86) / 223
	}
	wantToken, wantBlock := make([]float32, hidden), make([]float32, len(input))
	if _, err := oracle.Forward(wantToken, input[:hidden]); err != nil {
		t.Fatal(err)
	}
	if err := oracle.forwardResidentBlock(wantBlock, input); err != nil {
		t.Fatal(err)
	}
	baseline := gpu.Stats()
	model, err := NewRecurrentMoEMoE(cfg, 0, read, RecurrentMoEMoEOptions{Resident: gpu, SharedBF16: true, RouterPrefillBF16: true})
	if err != nil {
		t.Fatal(err)
	}
	gotToken, gotBlock := append([]float32(nil), input[:hidden]...), append([]float32(nil), input...)
	if _, err := model.Forward(gotToken, gotToken); err != nil {
		t.Fatal(err)
	}
	if err := model.forwardResidentBlock(gotBlock, gotBlock); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name      string
		got, want []float32
	}{{"token", gotToken, wantToken}, {"block", gotBlock, wantBlock}} {
		var largest float64
		for i, want := range tc.want {
			delta := math.Abs(float64(tc.got[i] - want))
			if math.IsNaN(delta) || delta > 1e-6 {
				t.Fatalf("BF16 shared %s output %d = %g, want %g", tc.name, i, tc.got[i], want)
			}
			largest = max(largest, delta)
		}
		t.Logf("BF16 shared %s parity max |delta| %.9g", tc.name, largest)
	}
	stats := gpu.Stats()
	if stats.ResidentSharedExpertBF16Bytes != 2*hidden*(3*sharedWidth+1) || stats.SharedExpertTokens != tokens+1 ||
		stats.SharedExpertPrefillTokens != tokens || stats.ExpertBytesUploaded != 0 || stats.ResidentExpertBytes != baseline.ResidentExpertBytes ||
		stats.ResidentRouterBF16Bytes != 2*experts*hidden || stats.RouterPrefillTokens != tokens ||
		stats.ExpertEvaluations-baseline.ExpertEvaluations != topK*(tokens+1) {
		t.Fatalf("unexpected fused shared and routed expert counters: %+v", stats)
	}
}

func TestRecurrentMoECUDAResidentVocabHead(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	const hidden, width, rows = 128, 128, 260
	packing := backend.ExpertTQ3
	gpu, err := cuda.NewResidentExperts(context.Background(), 0, hidden, width, 1, 1, 1, packing, RecurrentMoETQ3Spec(),
		func(_ int, down bool) ([]byte, error) {
			if down {
				return make([]byte, packing.MatrixBytes(hidden, width)), nil
			}
			return make([]byte, packing.MatrixBytes(2*width, hidden)), nil
		}, 1)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = gpu.Close() })
	before := gpu.Stats()
	values := make([]float32, rows*hidden)
	for i := range values {
		paired := (i/(2*hidden))*hidden + i%hidden
		values[i] = float32(paired*7%97-48) / 100
	}
	weight, err := QuantizeLinearWeight(rows, hidden, values, WeightFormatQ4, RecurrentMoEQ4GroupSize)
	if err != nil {
		t.Fatal(err)
	}
	if err := gpu.LoadQ4VocabHead(rows, hidden, weight.Q4, weight.Scales); err != nil {
		t.Fatal(err)
	}
	x := make([]float32, hidden)
	for i := range x {
		x[i] = float32(i*13%101-50) * 0.01321
	}
	want, got := make([]float32, rows), make([]float32, rows)
	var maxDelta float64
	for _, scalar := range []bool{false, true} {
		previous := backend.SetGEMVScalarOverride(scalar)
		weight.MatVec(want, x, nil)
		err := gpu.ForwardVocabHead(got, x)
		backend.SetGEMVScalarOverride(previous)
		if err != nil {
			t.Fatal(err)
		}
		for i, score := range got {
			delta := math.Abs(float64(score - want[i]))
			if math.IsNaN(delta) || delta > 1e-4 {
				t.Fatalf("vocabulary row %d, scalar=%t: got %g, want %g", i, scalar, score, want[i])
			}
			maxDelta = max(maxDelta, delta)
		}
	}
	previous := backend.SetGEMVScalarOverride(true)
	choice, err := gpu.ForwardGreedyVocabHead(x)
	backend.SetGEMVScalarOverride(previous)
	if err != nil {
		t.Fatal(err)
	}
	wantID := int32(0)
	for i, score := range got {
		if score > got[wantID] {
			wantID = int32(i)
		}
	}
	if choice != wantID || wantID%2 != 0 || got[wantID+1] != got[wantID] {
		t.Fatalf("greedy vocabulary row %d, want first tied row %d", choice, wantID)
	}
	after := gpu.Stats()
	if after.VocabHeadEvaluations != 3 || after.VocabHeadGreedyEvaluations != 1 || after.ResidentVocabHeadBytes != uint64(len(weight.Q4)+4*len(weight.Scales)) ||
		after.ResidentExpertBytes != before.ResidentExpertBytes || after.ExpertBytesUploaded != 0 {
		t.Fatalf("unexpected counters after vocabulary projection: %+v", after)
	}
	t.Logf("%s resident vocabulary parity max |delta| %.9g", after.Device, maxDelta)
}
