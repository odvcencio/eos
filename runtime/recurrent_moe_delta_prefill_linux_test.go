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

func TestRecurrentMoECUDADeltaNetPrefill(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	const hidden, keyHeads, valueHeads, headWidth = 256, 1, 2, 128
	const valueDim, qkvRows = valueHeads * headWidth, (2*keyHeads + valueHeads) * headWidth
	rng := rand.New(rand.NewSource(57))
	vector := func(n int, amplitude float32) []float32 {
		data := make([]float32, n)
		for i := range data {
			data[i] = amplitude * (rng.Float32()*2 - 1)
		}
		return data
	}
	projection := func(rows, cols int) *LinearWeight {
		t.Helper()
		weight, err := QuantizeLinearWeight(rows, cols, vector(rows*cols, 0.063), WeightFormatQ4, 64)
		if err != nil {
			t.Fatal(err)
		}
		return weight
	}
	weights := recurrentMoEDeltaNet{
		qkv: projection(qkvRows, hidden), z: projection(valueDim, hidden), a: projection(valueHeads, hidden),
		b: projection(valueHeads, hidden), out: projection(hidden, valueDim), conv: vector(qkvRows*4, 0.9),
		aLog: []float32{-3.2, -1.1}, dtBias: []float32{-0.9, 0.2}, norm: vector(headWidth, 0.22),
		keyHeads: keyHeads, valueHeads: valueHeads, keyW: headWidth, valueW: headWidth, keyDim: keyHeads * headWidth,
		valueDim: valueDim, convWidth: 4, eps: 1e-6, outputGate: "sigmoid",
	}
	for i := range weights.norm {
		weights.norm[i]++
	}
	packing := backend.ExpertTQ3
	gpu, err := cuda.NewResidentExperts(context.Background(), 0, hidden, 128, 1, 2, 1, packing, RecurrentMoETQ3Spec(),
		func(_ int, down bool) ([]byte, error) {
			if down {
				return make([]byte, packing.MatrixBytes(hidden, 128)), nil
			}
			return make([]byte, packing.MatrixBytes(256, hidden)), nil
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
	var models [2]recurrentMoEDeltaNet
	var original, cloned [2]RecurrentMoELinearState
	for i, activation := range []string{"sigmoid", "silu"} {
		models[i] = weights
		models[i].outputGate = activation
		if err := models[i].loadPrefill(gpu, i); err != nil {
			t.Fatal(err)
		}
		original[i] = RecurrentMoELinearState{conv: vector(qkvRows*3, 0.23), recurrent: vector(valueHeads*headWidth*headWidth, 0.05)}
		cloned[i] = RecurrentMoELinearState{conv: slices.Clone(original[i].conv), recurrent: slices.Clone(original[i].recurrent)}
	}
	assertNear := func(label string, layer, length int, actual, want []float32, tolerance float64) {
		t.Helper()
		var maxError float64
		for i := range want {
			difference := math.Abs(float64(actual[i]) - float64(want[i]))
			if math.IsNaN(difference) || difference > tolerance {
				t.Fatalf("%s layer %d block %d value %d differs by %g, got %g want %g", label, layer, length, i, difference, actual[i], want[i])
			}
			maxError = max(maxError, difference)
		}
		t.Logf("%s layer %d block %d max absolute difference %.8g", label, layer, length, maxError)
	}
	var blocks, tokens uint64
	for _, length := range []int{2, 17, 128, 3, 512} {
		for layer := range models {
			input := vector(length*hidden, 0.9)
			// Include a zero group and signed half steps with an exact 1/8 scale.
			clear(input[:64])
			input[64], input[65], input[66] = 127.0/8, 2.5/8, -2.5/8
			want, got := make([]float32, len(input)), make([]float32, len(input))
			models[layer].prefill(want, input, &original[layer])
			if err := gpu.ForwardDeltaNetPrefill(layer, got, input, cloned[layer].conv, cloned[layer].recurrent); err != nil {
				t.Fatal(err)
			}
			assertNear("output", layer, length, got, want, 1e-5)
			assertNear("convolution boundary", layer, length, cloned[layer].conv, original[layer].conv, 5e-6)
			assertNear("recurrent boundary", layer, length, cloned[layer].recurrent, original[layer].recurrent, 5e-6)
			blocks++
			tokens += uint64(length)
		}
	}
	for layer := range models {
		input := vector(hidden, 0.9)
		want, got := make([]float32, hidden), make([]float32, hidden)
		models[layer].prepare(want, input, &original[layer])
		models[layer].prepare(got, input, &cloned[layer])
		assertNear("CPU continuation", layer, 1, got, want, 1e-5)
	}
	stats := gpu.Stats()
	wantTransfers := 8 * (tokens*hidden + blocks*(qkvRows*3+valueHeads*headWidth*headWidth))
	if stats.DeltaNetPrefillBlocks != blocks || stats.DeltaNetPrefillTokens != tokens || stats.DeltaNetPrefillTransferBytes != wantTransfers ||
		stats.ExpertBytesUploaded != 0 || stats.ResidentDeltaNetBytes == 0 || stats.DeltaNetPrefillNanos == 0 {
		t.Fatalf("unexpected DeltaNet prefill counters %+v", stats)
	}
	boundary := make([]backend.DeltaNetBoundary, len(cloned))
	for i, s := range cloned {
		boundary[i] = backend.DeltaNetBoundary{Layer: i, Convolution: s.conv, Recurrent: s.recurrent}
	}
	decode, err := gpu.StartDeltaNetDecode(boundary)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = decode.Close() })
	const decodeTokens = 5
	for range decodeTokens {
		for layer := range models {
			input := vector(hidden, 0.9)
			clear(input[:64])
			input[64], input[65], input[66] = 127.0/8, 2.5/8, -2.5/8
			want, got := make([]float32, hidden), make([]float32, hidden)
			step := models[layer].prepare(want, input, &original[layer])
			models[layer].commit(&original[layer], step)
			if err := decode.ForwardDeltaNetToken(layer, got, input); err != nil {
				t.Fatal(err)
			}
			assertNear("device continuation", layer, 1, got, want, 1e-5)
		}
	}
	bytes := uint64(4 * len(cloned) * (qkvRows*3 + valueHeads*headWidth*headWidth))
	decoded := gpu.Stats()
	if decoded.DeltaNetDecodeCalls != decodeTokens*uint64(len(cloned)) || decoded.DeltaNetDecodeStateBytesUploaded != bytes ||
		decoded.TotalDeviceBufferBytes != stats.TotalDeviceBufferBytes+bytes {
		t.Fatalf("unexpected DeltaNet decode counters %+v", decoded)
	}
	const streams, streamWidth, rank = 4, 4 * hidden, 64
	mix := recurrentMoEResidual{streams: streams, eps: 1e-6, norm: vector(streamWidth, 0.2),
		mixDown: projection(rank, streamWidth), mixUp: projection(streamWidth, rank),
		inject: &LinearWeight{Rows: streams, Cols: streamWidth, Format: WeightFormatF32, F32: vector(streams*streamWidth, 0.03)}}
	for i := range mix.norm {
		mix.norm[i]++
	}
	for _, mlp := range []bool{false, true} {
		if err := mix.loadPrefill(gpu, 0, mlp); err != nil {
			t.Fatal(err)
		}
	}
	queued := decode.(backend.DeltaNetLayerDecodeSession)
	useQueued := backend.SIMDAccelerationInfo() == "avx2+fma"
	for range decodeTokens {
		raw := vector(streamWidth, 0.8)
		got, want := slices.Clone(raw), slices.Clone(raw)
		wantInput, gotInput, update := make([]float32, hidden), make([]float32, hidden), make([]float32, hidden)
		wantGates, gotGates := make([]float32, streams), make([]float32, streams)
		handled, err := queued.PrepareDeltaNetMoE(0, got, gotInput, gotGates)
		if err != nil || handled != useQueued {
			t.Fatalf("queued DeltaNet layer handled=%t, error=%v", handled, err)
		}
		if !handled {
			assertNear("fallback leaves residuals intact", 0, 1, got, raw, 0)
			continue
		}
		mix.mix(want, wantInput, wantGates)
		step := models[0].prepare(update, wantInput, &original[0])
		models[0].commit(&original[0], step)
		recurrentMoEInject(want, update, wantGates)
		mix.mix(want, wantInput, wantGates)
		assertNear("queued DeltaNet residuals", 0, 1, got, want, 1e-5)
		assertNear("queued DeltaNet MoE input", 0, 1, gotInput, wantInput, 1e-5)
		assertNear("queued DeltaNet MoE gates", 0, 1, gotGates, wantGates, 1e-5)
	}
	if useQueued && gpu.Stats().QueuedDeltaNetLayers != decodeTokens {
		t.Fatal("queued DeltaNet layers were not counted")
	}
	const heads, kvHeads, width, block, prompt = 4, 2, 64, 4, 17
	attention := &recurrentMoEAttention{heads: heads, kvHeads: kvHeads, headWidth: width, stride: kvHeads * width,
		indexHeads: 1, indexWidth: 32, block: block, budget: 32, eps: 1e-6, invFrequency: []float64{1, 0.09, 0.01},
		qNorm: make([]float32, width), kNorm: make([]float32, width), indexQNorm: make([]float32, 32), indexKNorm: make([]float32, 32),
		q: projection(2*heads*width, hidden), k: projection(kvHeads*width, hidden), v: projection(kvHeads*width, hidden),
		out: projection(hidden, heads*width), index: &LinearWeight{Rows: 64, Cols: hidden, Format: WeightFormatF32, F32: make([]float32, 64*hidden)}}
	for i := range width {
		attention.qNorm[i], attention.kNorm[i] = 1.1, 0.9
	}
	if err := attention.loadPrefill(gpu, 0); err != nil {
		t.Fatal(err)
	}
	attnState := recurrentMoEAttentionState{indexSum: make([]float32, attention.indexWidth)}
	attention.prefill(make([]float32, prompt*hidden), vector(prompt*hidden, 0.9), &attnState)
	indexed := decode.(backend.IndexedAttentionDecodeSession)
	beforeIndexed := gpu.Stats()
	kv := []backend.IndexedAttentionBoundary{{Layer: 0, Keys: attnState.keys, Values: attnState.values}}
	ready, err := indexed.LoadIndexedAttentionContext(kv, prompt+decodeTokens)
	if err != nil || !ready {
		t.Fatalf("load indexed decode context: ready=%t, error=%v", ready, err)
	}
	for range decodeTokens {
		sine, cosine := attention.rotary(attnState.position)
		input := vector(hidden, 0.9)
		want, got := make([]float32, hidden), make([]float32, hidden)
		attention.step(want, input, &attnState)
		if err := indexed.ForwardIndexedAttentionToken(0, got, input, append(sine, cosine...)); err != nil {
			t.Fatal(err)
		}
		assertNear("indexed device continuation", 0, 1, got, want, 1e-5)
	}
	beforeClose := gpu.Stats()
	kvBytes := uint64(8 * (prompt + decodeTokens) * attention.stride)
	if beforeClose.IndexedDecodeKVCalls != decodeTokens || beforeClose.IndexedDecodeKVBytesUploaded != uint64(8*prompt*attention.stride) ||
		beforeClose.TotalDeviceBufferBytes < beforeIndexed.TotalDeviceBufferBytes+kvBytes {
		t.Fatalf("unexpected indexed decode counters %+v", beforeClose)
	}
	if err := decode.Close(); err != nil {
		t.Fatal(err)
	}
	if afterClose := gpu.Stats().TotalDeviceBufferBytes; afterClose != beforeIndexed.TotalDeviceBufferBytes-bytes {
		t.Fatalf("CUDA decode retained sequence state after close: got %d bytes, want %d", afterClose, beforeIndexed.TotalDeviceBufferBytes-bytes)
	}

	t.Run("max_block_matches_split", func(t *testing.T) {
		const length = backend.MaxResidentExpertPrefillBlock
		for layer := range models {
			input := vector(length*hidden, 0.9)
			want, got := make([]float32, len(input)), make([]float32, len(input))
			splitConv := slices.Clone(original[layer].conv)
			splitRecurrent := slices.Clone(original[layer].recurrent)
			fullConv := slices.Clone(splitConv)
			fullRecurrent := slices.Clone(splitRecurrent)
			for start := 0; start < length; start += 512 {
				end := min(start+512, length)
				window := input[start*hidden : end*hidden]
				if err := gpu.ForwardDeltaNetPrefill(layer, want[start*hidden:end*hidden], window, splitConv, splitRecurrent); err != nil {
					t.Fatal(err)
				}
			}
			if err := gpu.ForwardDeltaNetPrefill(layer, got, input, fullConv, fullRecurrent); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(got, want) || !slices.Equal(fullConv, splitConv) || !slices.Equal(fullRecurrent, splitRecurrent) {
				t.Fatalf("maximum-size DeltaNet block differs from split execution at layer %d", layer)
			}
		}
	})
}
