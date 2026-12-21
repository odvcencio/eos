//go:build linux && cgo

package cuda

import (
	"fmt"
	"math/rand"
	"testing"
	"time"
)

func TestDecoderBatchSlotsParityAndBench(t *testing.T) {
	// 1. Parity across formats (f32, q8, q4) and batch sizes (B=2, 3, 4, 8, 16) with asymmetric seqLens,
	//    plus exact 0.0 parity between CUDA Graph and non-graph execution.
	for _, fm := range []string{"f32", "q8", "q4"} {
		for _, B := range []int{2, 3, 4, 8, 16} {
			name := fmt.Sprintf("parity_%s_B%d", fm, B)
			t.Run(name, func(t *testing.T) {
				cfg := FastDecoderConfig{
					VocabSize:             1024,
					HiddenSize:            512,
					IntermediateSize:      1536,
					NumHiddenLayers:       2,
					NumAttentionHeads:     8,
					NumKeyValueHeads:      4,
					HeadDim:               64,
					MaxPositionEmbeddings: 256,
					RMSNormEps:            1e-6,
					RopeTheta:             1e6,
				}
				dec := makeSyntheticDecoder(t, cfg, fm, 64, 42)
				defer dec.Close()
				defer dec.CloseBatchSlots()

				rng := rand.New(rand.NewSource(int64(100 + B)))
				refCaches := make([]*FastDecoderKVCache, B)
				batCaches := make([]*FastDecoderKVCache, B)
				noGraphCaches := make([]*FastDecoderKVCache, B)
				for i := 0; i < B; i++ {
					var err error
					if refCaches[i], err = dec.NewKVCache(256); err != nil {
						t.Fatal(err)
					}
					defer refCaches[i].Close()
					if batCaches[i], err = dec.NewKVCache(256); err != nil {
						t.Fatal(err)
					}
					defer batCaches[i].Close()
					if noGraphCaches[i], err = dec.NewKVCache(256); err != nil {
						t.Fatal(err)
					}
					defer noGraphCaches[i].Close()

					// Asymmetric prefix length per slot.
					pLen := 5 + (i*7)%19
					pref := make([]float32, pLen*cfg.HiddenSize)
					for j := range pref {
						pref[j] = float32(rng.NormFloat64()) * 0.1
					}
					if _, _, err := dec.ForwardEmbeddings(pref, refCaches[i], false); err != nil {
						t.Fatal(err)
					}
					if _, _, err := dec.ForwardEmbeddings(pref, batCaches[i], false); err != nil {
						t.Fatal(err)
					}
					if _, _, err := dec.ForwardEmbeddings(pref, noGraphCaches[i], false); err != nil {
						t.Fatal(err)
					}
				}

				embeds := make([]float32, B*cfg.HiddenSize)
				for j := range embeds {
					embeds[j] = float32(rng.NormFloat64()) * 0.1
				}

				// Sequential reference.
				refLogits := make([]float32, B*cfg.VocabSize)
				refHiddens := make([]float32, B*cfg.HiddenSize)
				for i := 0; i < B; i++ {
					l, h, err := dec.ForwardEmbeddings(embeds[i*cfg.HiddenSize:(i+1)*cfg.HiddenSize], refCaches[i], true)
					if err != nil {
						t.Fatal(err)
					}
					copy(refLogits[i*cfg.VocabSize:(i+1)*cfg.VocabSize], l)
					copy(refHiddens[i*cfg.HiddenSize:(i+1)*cfg.HiddenSize], h)
				}

				// Batched with CUDA Graph (default).
				gLogits, gHiddens, err := dec.forwardEmbeddingsBatchOpts(embeds, batCaches, true, true)
				if err != nil {
					t.Fatal(err)
				}
				// Batched without CUDA Graph.
				ngLogits, ngHiddens, err := dec.forwardEmbeddingsBatchOpts(embeds, noGraphCaches, true, false)
				if err != nil {
					t.Fatal(err)
				}

				dL := maxAbsDiff(refLogits, gLogits)
				dH := maxAbsDiff(refHiddens, gHiddens)
				dGL := maxAbsDiff(gLogits, ngLogits)
				dGH := maxAbsDiff(gHiddens, ngHiddens)
				t.Logf("CUDA BatchSlots [%s B=%d]: vs_seq max_abs logits=%.3e hidden=%.3e | graph_vs_nograph logits=%.3e hidden=%.3e",
					fm, B, dL, dH, dGL, dGH)
				if dL > 1e-4 || dH > 1e-4 {
					t.Fatalf("parity vs sequential exceeded 1e-4: logits=%.3e hidden=%.3e", dL, dH)
				}
				if dGL != 0.0 || dGH != 0.0 {
					t.Fatalf("graph vs non-graph mismatch (want 0.0): logits=%.3e hidden=%.3e", dGL, dGH)
				}

				// Step 2 check (validates KV append correctness across all slots).
				embeds2 := make([]float32, B*cfg.HiddenSize)
				for j := range embeds2 {
					embeds2[j] = float32(rng.NormFloat64()) * 0.1
				}
				for i := 0; i < B; i++ {
					l, h, err := dec.ForwardEmbeddings(embeds2[i*cfg.HiddenSize:(i+1)*cfg.HiddenSize], refCaches[i], true)
					if err != nil {
						t.Fatal(err)
					}
					copy(refLogits[i*cfg.VocabSize:(i+1)*cfg.VocabSize], l)
					copy(refHiddens[i*cfg.HiddenSize:(i+1)*cfg.HiddenSize], h)
				}
				gLogits2, gHiddens2, err := dec.forwardEmbeddingsBatchOpts(embeds2, batCaches, true, true)
				if err != nil {
					t.Fatal(err)
				}
				dL2 := maxAbsDiff(refLogits, gLogits2)
				dH2 := maxAbsDiff(refHiddens, gHiddens2)
				if dL2 > 1e-4 || dH2 > 1e-4 {
					t.Fatalf("step2 parity vs sequential exceeded 1e-4: logits=%.3e hidden=%.3e", dL2, dH2)
				}
			})
		}
	}

	// 2. Benchmark 28L Qwen3-TTS Talker shape at B=4, 8 across q4, q8, f32.
	for _, fm := range []string{"q4", "q8", "f32"} {
		t.Run("bench28L_"+fm, func(t *testing.T) {
			cfg := FastDecoderConfig{
				VocabSize:             3072,
				HiddenSize:            1024,
				IntermediateSize:      3072,
				NumHiddenLayers:       28,
				NumAttentionHeads:     16,
				NumKeyValueHeads:      8,
				HeadDim:               128,
				MaxPositionEmbeddings: 512,
				RMSNormEps:            1e-6,
				RopeTheta:             1e6,
			}
			dec := makeSyntheticDecoder(t, cfg, fm, 64, 99)
			defer dec.Close()
			defer dec.CloseBatchSlots()

			caches := make([]*FastDecoderKVCache, 8)
			for i := range caches {
				var err error
				caches[i], err = dec.NewKVCache(512)
				if err != nil {
					t.Fatal(err)
				}
				defer caches[i].Close()
			}
			rng := rand.New(rand.NewSource(11))
			pref := make([]float32, 32*cfg.HiddenSize)
			for i := range pref {
				pref[i] = float32(rng.NormFloat64()) * 0.1
			}
			for i := range caches {
				if _, _, err := dec.ForwardEmbeddings(pref, caches[i], false); err != nil {
					t.Fatal(err)
				}
			}
			resetLens := func(n int) {
				for i := 0; i < n; i++ {
					for l := range caches[i].seqLens {
						caches[i].seqLens[l] = 32
					}
				}
			}

			for _, B := range []int{4, 8} {
				embeds := make([]float32, B*cfg.HiddenSize)
				for i := range embeds {
					embeds[i] = float32(rng.NormFloat64()) * 0.1
				}
				// Warmup.
				for w := 0; w < 5; w++ {
					resetLens(B)
					for i := 0; i < B; i++ {
						if _, _, err := dec.ForwardEmbeddings(embeds[i*cfg.HiddenSize:(i+1)*cfg.HiddenSize], caches[i], true); err != nil {
							t.Fatal(err)
						}
					}
					resetLens(B)
					if _, _, err := dec.ForwardEmbeddingsBatch(embeds, caches[:B], true); err != nil {
						t.Fatal(err)
					}
				}

				const iters = 25
				t0 := time.Now()
				for it := 0; it < iters; it++ {
					resetLens(B)
					for i := 0; i < B; i++ {
						_, _, _ = dec.ForwardEmbeddings(embeds[i*cfg.HiddenSize:(i+1)*cfg.HiddenSize], caches[i], true)
					}
				}
				seqMs := float64(time.Since(t0).Microseconds()) / 1000.0 / float64(iters)

				t1 := time.Now()
				for it := 0; it < iters; it++ {
					resetLens(B)
					_, _, _ = dec.ForwardEmbeddingsBatch(embeds, caches[:B], true)
				}
				batMs := float64(time.Since(t1).Microseconds()) / 1000.0 / float64(iters)

				fmt.Printf("[CUDA 28L B=%d] %s: seq=%.3f ms, batch=%.3f ms, speedup=%.2fx (per_utt=%.3f ms)\n",
					B, fm, seqMs, batMs, seqMs/batMs, batMs/float64(B))
				t.Logf("[CUDA 28L B=%d] %s: seq=%.3f ms, batch=%.3f ms, speedup=%.2fx (per_utt=%.3f ms)",
					B, fm, seqMs, batMs, seqMs/batMs, batMs/float64(B))
			}
		})
	}
}
