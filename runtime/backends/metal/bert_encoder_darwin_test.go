//go:build darwin && cgo

package metal

import (
	"math"
	"math/rand"
	"strconv"
	"testing"
	"time"

	"m31labs.dev/eos/runtime/backend"
)

func buildSyntheticBERTInputs(seed int64, layers, hidden, heads, inter, vocab, maxPos, typeVocab, batch, tokens int) []*backend.Tensor {
	rng := rand.New(rand.NewSource(seed))
	rf := func(n int, scale float32) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = (rng.Float32()*2 - 1) * scale
		}
		return v
	}
	ones := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = 1.0 + (rng.Float32()-0.5)*0.05
		}
		return v
	}
	inputIDs := make([]int32, batch*tokens)
	mask := make([]int32, batch*tokens)
	typeIDs := make([]int32, batch*tokens)
	for b := range batch {
		active := tokens
		if batch > 1 && b%2 == 1 {
			active = max(1, tokens*3/4)
		}
		for t := range tokens {
			inputIDs[b*tokens+t] = int32(rng.Intn(vocab))
			if t < active {
				mask[b*tokens+t] = 1
			}
			typeIDs[b*tokens+t] = int32(rng.Intn(typeVocab))
		}
	}
	inputs := make([]*backend.Tensor, 0, 8+layers*16)
	inputs = append(inputs,
		backend.NewTensorI32([]int{batch, tokens}, inputIDs),
		backend.NewTensorI32([]int{batch, tokens}, mask),
		backend.NewTensorI32([]int{batch, tokens}, typeIDs),
		backend.NewTensorF32([]int{vocab, hidden}, rf(vocab*hidden, 0.1)),
		backend.NewTensorF32([]int{maxPos, hidden}, rf(maxPos*hidden, 0.05)),
		backend.NewTensorF32([]int{typeVocab, hidden}, rf(typeVocab*hidden, 0.05)),
		backend.NewTensorF32([]int{hidden}, ones(hidden)),
		backend.NewTensorF32([]int{hidden}, rf(hidden, 0.02)),
	)
	for range layers {
		inputs = append(inputs,
			backend.NewTensorF32([]int{hidden, hidden}, rf(hidden*hidden, 0.05)),
			backend.NewTensorF32([]int{hidden}, rf(hidden, 0.02)),
			backend.NewTensorF32([]int{hidden, hidden}, rf(hidden*hidden, 0.05)),
			backend.NewTensorF32([]int{hidden}, rf(hidden, 0.02)),
			backend.NewTensorF32([]int{hidden, hidden}, rf(hidden*hidden, 0.05)),
			backend.NewTensorF32([]int{hidden}, rf(hidden, 0.02)),
			backend.NewTensorF32([]int{hidden, hidden}, rf(hidden*hidden, 0.05)),
			backend.NewTensorF32([]int{hidden}, rf(hidden, 0.02)),
			backend.NewTensorF32([]int{hidden}, ones(hidden)),
			backend.NewTensorF32([]int{hidden}, rf(hidden, 0.02)),
			backend.NewTensorF32([]int{inter, hidden}, rf(inter*hidden, 0.05)),
			backend.NewTensorF32([]int{inter}, rf(inter, 0.02)),
			backend.NewTensorF32([]int{hidden, inter}, rf(hidden*inter, 0.05)),
			backend.NewTensorF32([]int{hidden}, rf(hidden, 0.02)),
			backend.NewTensorF32([]int{hidden}, ones(hidden)),
			backend.NewTensorF32([]int{hidden}, rf(hidden, 0.02)),
		)
	}
	return inputs
}

func TestMetalFastBERTParityAndBench(t *testing.T) {
	// 1. Parity check vs BERTEncoderLayerReference / BERTEmbedderReference across CLS & masked_mean.
	for _, pooling := range []string{"masked_mean", "cls"} {
		t.Run("parity_"+pooling, func(t *testing.T) {
			const (
				layers    = 2
				hidden    = 384
				heads     = 6 // headDim = 64
				inter     = 1536
				vocab     = 512
				maxPos    = 128
				typeVocab = 2
				batch     = 2
				tokens    = 37 // non-multiple of 16/32 to verify edge masking!
				eps       = 1e-12
			)
			inputs := buildSyntheticBERTInputs(1234, layers, hidden, heads, inter, vocab, maxPos, typeVocab, batch, tokens)
			attrs := map[string]string{
				"num_hidden_layers":   strconv.Itoa(layers),
				"num_attention_heads": strconv.Itoa(heads),
				"epsilon":             "1e-12",
				"hidden_act":          "gelu",
				"pooling":             pooling,
			}
			want, err := backend.BERTEmbedderReferenceWithOptions(
				inputs[0], inputs[1], inputs[2],
				inputs[3], inputs[4], inputs[5], inputs[6], inputs[7],
				inputs[8:], layers, heads, eps, "gelu", pooling,
				backend.BERTEmbedderDFlashOptions{},
			)
			if err != nil {
				t.Fatalf("BERTEmbedderReferenceWithOptions: %v", err)
			}
			got, gpuMs, handled, err := runFastBERTMetalDirect(attrs, "parity_"+pooling, inputs)
			if err != nil || !handled {
				t.Fatalf("runFastBERTMetalDirect: handled=%v err=%v", handled, err)
			}
			var maxAbs, dot, nA, nB float64
			for i := range want.F32 {
				a := float64(want.F32[i])
				b := float64(got.F32[i])
				if d := math.Abs(a - b); d > maxAbs {
					maxAbs = d
				}
				dot += a * b
				nA += a * a
				nB += b * b
			}
			cos := dot / (math.Sqrt(nA) * math.Sqrt(nB))
			t.Logf("MetalFastBERT %s (2L H=%d T=%d B=%d): gpu=%.3fms max_abs=%.4e cosine=%.7f", pooling, hidden, tokens, batch, gpuMs, maxAbs, cos)
			if maxAbs > 1e-2 || cos < 0.9999 || math.IsNaN(cos) {
				t.Fatalf("MetalFastBERT %s parity failed: max_abs=%.4e (>1e-2) cosine=%.7f (<0.9999)", pooling, maxAbs, cos)
			}
		})
	}

	// 2. Also verify single-layer parity directly against BERTEncoderLayerReference.
	t.Run("parity_layer_ref", func(t *testing.T) {
		const (
			hidden = 128
			heads  = 4 // headDim = 32
			inter  = 512
			batch  = 2
			tokens = 16
		)
		inputs := buildSyntheticBERTInputs(42, 1, hidden, heads, inter, 256, 64, 2, batch, tokens)
		attrs := map[string]string{
			"num_hidden_layers":   "1",
			"num_attention_heads": strconv.Itoa(heads),
			"epsilon":             "1e-12",
			"hidden_act":          "gelu",
			"pooling":             "cls",
		}
		// Compute embedded hidden states via reference + 1 layer BERTEncoderLayerReference + CLS L2.
		refOut, err := backend.BERTEmbedderReferenceWithOptions(
			inputs[0], inputs[1], inputs[2],
			inputs[3], inputs[4], inputs[5], inputs[6], inputs[7],
			inputs[8:], 1, heads, 1e-12, "gelu", "cls",
			backend.BERTEmbedderDFlashOptions{},
		)
		if err != nil {
			t.Fatalf("ref: %v", err)
		}
		// Check BERTEncoderLayerReference directly on a dummy unit tensor too to ensure link/contract alignment.
		dummy := backend.NewTensorF32([]int{batch, tokens, hidden}, make([]float32, batch*tokens*hidden))
		if _, err := backend.BERTEncoderLayerReference(
			dummy, inputs[1],
			inputs[8], inputs[9], inputs[10], inputs[11], inputs[12], inputs[13],
			inputs[14], inputs[15], inputs[16], inputs[17],
			inputs[18], inputs[19], inputs[20], inputs[21],
			inputs[22], inputs[23], heads, 1e-12, "gelu",
		); err != nil {
			t.Fatalf("BERTEncoderLayerReference: %v", err)
		}
		got, _, handled, err := runFastBERTMetalDirect(attrs, "parity_layer_ref", inputs)
		if err != nil || !handled {
			t.Fatalf("runFastBERTMetalDirect: handled=%v err=%v", handled, err)
		}
		var maxAbs, dot, nA, nB float64
		maxIdx := 0
		for i := range refOut.F32 {
			a, b := float64(refOut.F32[i]), float64(got.F32[i])
			if d := math.Abs(a - b); d > maxAbs {
				maxAbs = d
				maxIdx = i
			}
			dot += a * b
			nA += a * a
			nB += b * b
		}
		cos := dot / (math.Sqrt(nA) * math.Sqrt(nB))
		t.Logf("MetalFastBERT 1L (H=128): max_abs=%.4e (idx=%d want=%.6f got=%.6f) cosine=%.7f", maxAbs, maxIdx, refOut.F32[maxIdx], got.F32[maxIdx], cos)
		if maxAbs > 1e-2 || cos < 0.9999 {
			t.Fatalf("1L parity failed: max_abs=%.4e cosine=%.7f", maxAbs, cos)
		}
	})

	// 3. Benchmark BERT-base (12L, H=768, 12 heads, I=3072) for batch=1,16 and seqLen=128,512 on M4 Pro!
	t.Run("bench_bert_base_12L", func(t *testing.T) {
		const (
			layers    = 12
			hidden    = 768
			heads     = 12
			inter     = 3072
			vocab     = 30522
			maxPos    = 512
			typeVocab = 2
		)
		baseInputs := buildSyntheticBERTInputs(777, layers, hidden, heads, inter, vocab, maxPos, typeVocab, 1, 128)
		attrs := map[string]string{
			"num_hidden_layers":   strconv.Itoa(layers),
			"num_attention_heads": strconv.Itoa(heads),
			"epsilon":             "1e-12",
			"hidden_act":          "gelu",
			"pooling":             "cls",
		}
		for _, tc := range []struct {
			batch  int
			seqLen int
		}{
			{1, 128},
			{1, 512},
			{16, 128},
			{16, 512},
		} {
			inp := append([]*backend.Tensor(nil), baseInputs...)
			ids := make([]int32, tc.batch*tc.seqLen)
			mask := make([]int32, tc.batch*tc.seqLen)
			typ := make([]int32, tc.batch*tc.seqLen)
			for i := range ids {
				ids[i] = int32(i % vocab)
				mask[i] = 1
			}
			inp[0] = backend.NewTensorI32([]int{tc.batch, tc.seqLen}, ids)
			inp[1] = backend.NewTensorI32([]int{tc.batch, tc.seqLen}, mask)
			inp[2] = backend.NewTensorI32([]int{tc.batch, tc.seqLen}, typ)

			// Warmup (also binds resident weights once!)
			for range 2 {
				if _, _, handled, err := runFastBERTMetalDirect(attrs, "bench_bert_base_12L", inp); err != nil || !handled {
					t.Fatalf("warmup b=%d s=%d: handled=%v err=%v", tc.batch, tc.seqLen, handled, err)
				}
			}
			const iters = 10
			var gpuSum, wallSum float64
			for range iters {
				t0 := time.Now()
				_, gMs, _, err := runFastBERTMetalDirect(attrs, "bench_bert_base_12L", inp)
				wallSum += float64(time.Since(t0).Microseconds()) / 1000.0
				if err != nil {
					t.Fatalf("bench b=%d s=%d: %v", tc.batch, tc.seqLen, err)
				}
				gpuSum += gMs
			}
			avgGPU := gpuSum / iters
			avgWall := wallSum / iters
			seqsPerSec := float64(tc.batch) / (avgWall / 1000.0)
			t.Logf("BENCH BERT-base 12L B=%2d S=%3d: gpu=%.3f ms  wall=%.3f ms  throughput=%.1f seq/s",
				tc.batch, tc.seqLen, avgGPU, avgWall, seqsPerSec)
		}
	})
}
