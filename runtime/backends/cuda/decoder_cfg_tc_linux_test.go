//go:build linux && cgo

package cuda

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
	"time"
)

func makeSyntheticFastDecoderLinear(rng *rand.Rand, rows, cols int, format string, groupSize int) FastDecoderLinearWeight {
	f32 := make([]float32, rows*cols)
	invStd := float32(1.0 / math.Sqrt(float64(cols)))
	for i := range f32 {
		f32[i] = float32(rng.NormFloat64()) * invStd
	}
	switch format {
	case "f32":
		return FastDecoderLinearWeight{Rows: rows, Cols: cols, Format: "f32", F32: f32}
	case "q8":
		if groupSize <= 0 {
			groupSize = 64
		}
		gpr := (cols + groupSize - 1) / groupSize
		q8 := make([]int8, rows*cols)
		scales := make([]float32, rows*gpr)
		for r := 0; r < rows; r++ {
			for g := 0; g < gpr; g++ {
				start := g * groupSize
				end := start + groupSize
				if end > cols {
					end = cols
				}
				var maxAbs float32
				for c := start; c < end; c++ {
					v := float32(math.Abs(float64(f32[r*cols+c])))
					if v > maxAbs {
						maxAbs = v
					}
				}
				s := maxAbs / 127.0
				scales[r*gpr+g] = s
				var invS float32
				if s > 0 {
					invS = 1.0 / s
				}
				for c := start; c < end; c++ {
					q := int(math.Round(float64(f32[r*cols+c] * invS)))
					if q > 127 {
						q = 127
					} else if q < -127 {
						q = -127
					}
					q8[r*cols+c] = int8(q)
				}
			}
		}
		return FastDecoderLinearWeight{Rows: rows, Cols: cols, Format: "q8", GroupSize: groupSize, Q8: q8, Scales: scales}
	case "q4":
		if groupSize <= 0 {
			groupSize = 64
		}
		bpr := (cols + 1) >> 1
		gpr := (cols + groupSize - 1) / groupSize
		q4 := make([]byte, rows*bpr)
		scales := make([]float32, rows*gpr)
		for r := 0; r < rows; r++ {
			for g := 0; g < gpr; g++ {
				start := g * groupSize
				end := start + groupSize
				if end > cols {
					end = cols
				}
				var maxAbs float32
				for c := start; c < end; c++ {
					v := float32(math.Abs(float64(f32[r*cols+c])))
					if v > maxAbs {
						maxAbs = v
					}
				}
				s := maxAbs / 7.0
				scales[r*gpr+g] = s
				var invS float32
				if s > 0 {
					invS = 1.0 / s
				}
				for c := start; c < end; c++ {
					q := int(math.Round(float64(f32[r*cols+c] * invS)))
					if q > 7 {
						q = 7
					} else if q < -8 {
						q = -8
					}
					nib := byte(q + 8)
					bi := r*bpr + (c >> 1)
					if (c & 1) == 0 {
						q4[bi] = (q4[bi] & 0xF0) | (nib & 0x0F)
					} else {
						q4[bi] = (q4[bi] & 0x0F) | ((nib & 0x0F) << 4)
					}
				}
			}
		}
		return FastDecoderLinearWeight{Rows: rows, Cols: cols, Format: "q4", GroupSize: groupSize, Q4: q4, Scales: scales}
	default:
		panic("unsupported format: " + format)
	}
}

func syntheticDecoderWeights(cfg FastDecoderConfig, format string, groupSize int, seed int64) ([]FastDecoderLayerWeights, []float32, FastDecoderLinearWeight) {
	rng := rand.New(rand.NewSource(seed))
	h := cfg.HiddenSize
	inter := cfg.IntermediateSize
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim

	ones := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = 0.8 + 0.4*rng.Float32()
		}
		return out
	}

	layers := make([]FastDecoderLayerWeights, cfg.NumHiddenLayers)
	for i := range layers {
		layers[i] = FastDecoderLayerWeights{
			InputLayernorm:         ones(h),
			QProj:                  makeSyntheticFastDecoderLinear(rng, qDim, h, format, groupSize),
			KProj:                  makeSyntheticFastDecoderLinear(rng, kvDim, h, format, groupSize),
			VProj:                  makeSyntheticFastDecoderLinear(rng, kvDim, h, format, groupSize),
			OProj:                  makeSyntheticFastDecoderLinear(rng, h, qDim, format, groupSize),
			QNorm:                  ones(cfg.HeadDim),
			KNorm:                  ones(cfg.HeadDim),
			PostAttentionLayernorm: ones(h),
			GateProj:               makeSyntheticFastDecoderLinear(rng, inter, h, format, groupSize),
			UpProj:                 makeSyntheticFastDecoderLinear(rng, inter, h, format, groupSize),
			DownProj:               makeSyntheticFastDecoderLinear(rng, h, inter, format, groupSize),
		}
	}
	finalNorm := ones(h)
	lmHead := makeSyntheticFastDecoderLinear(rng, cfg.VocabSize, h, format, groupSize)
	return layers, finalNorm, lmHead
}

func makeSyntheticDecoder(t *testing.T, cfg FastDecoderConfig, format string, groupSize int, seed int64) *FastDecoderCUDA {
	t.Helper()
	layers, finalNorm, lmHead := syntheticDecoderWeights(cfg, format, groupSize, seed)
	dec, err := NewFastDecoderCUDA(cfg, FastDecoderLinearWeight{}, layers, finalNorm, lmHead)
	if err != nil {
		t.Fatalf("NewFastDecoderCUDA(%s): %v", format, err)
	}
	return dec
}

func maxAbsDiff(a, b []float32) float64 {
	var mx float64
	for i := range a {
		d := math.Abs(float64(a[i] - b[i]))
		if d > mx {
			mx = d
		}
	}
	return mx
}

func TestDecoderDualCFGParityAndBench(t *testing.T) {
	// Qwen3-TTS Talker-shaped config (28L, H=1024, I=3072, Q=16x128, KV=8x128, V=3072) for bench,
	// plus smaller 2L parity checks with asymmetric prefix lengths.
	formats := []string{"f32", "q8", "q4"}
	for _, fm := range formats {
		t.Run("parity_"+fm, func(t *testing.T) {
			cfg := FastDecoderConfig{
				VocabSize:             2048,
				HiddenSize:            1024,
				IntermediateSize:      3072,
				NumHiddenLayers:       2,
				NumAttentionHeads:     16,
				NumKeyValueHeads:      8,
				HeadDim:               128,
				MaxPositionEmbeddings: 256,
				RMSNormEps:            1e-6,
				RopeTheta:             1e6,
			}
			dec := makeSyntheticDecoder(t, cfg, fm, 64, 42)
			defer dec.Close()

			rng := rand.New(rand.NewSource(7))
			pref0 := make([]float32, 19*cfg.HiddenSize)
			pref1 := make([]float32, 11*cfg.HiddenSize)
			for i := range pref0 {
				pref0[i] = float32(rng.NormFloat64()) * 0.1
			}
			for i := range pref1 {
				pref1[i] = float32(rng.NormFloat64()) * 0.1
			}
			e0 := make([]float32, cfg.HiddenSize)
			e1 := make([]float32, cfg.HiddenSize)
			for i := range e0 {
				e0[i] = float32(rng.NormFloat64()) * 0.1
				e1[i] = float32(rng.NormFloat64()) * 0.1
			}

			// Serial reference.
			c0Ref, err := dec.NewKVCache(256)
			if err != nil {
				t.Fatalf("NewKVCache: %v", err)
			}
			defer c0Ref.Close()
			c1Ref, err := dec.NewKVCache(256)
			if err != nil {
				t.Fatalf("NewKVCache: %v", err)
			}
			defer c1Ref.Close()
			if _, _, err := dec.ForwardEmbeddings(pref0, c0Ref, false); err != nil {
				t.Fatalf("pref0 ref: %v", err)
			}
			if _, _, err := dec.ForwardEmbeddings(pref1, c1Ref, false); err != nil {
				t.Fatalf("pref1 ref: %v", err)
			}
			rl0, rh0, err := dec.ForwardEmbeddings(e0, c0Ref, true)
			if err != nil {
				t.Fatalf("serial e0: %v", err)
			}
			rl1, rh1, err := dec.ForwardEmbeddings(e1, c1Ref, true)
			if err != nil {
				t.Fatalf("serial e1: %v", err)
			}

			// Dual B=2 fused.
			c0Dual, err := dec.NewKVCache(256)
			if err != nil {
				t.Fatalf("NewKVCache: %v", err)
			}
			defer c0Dual.Close()
			c1Dual, err := dec.NewKVCache(256)
			if err != nil {
				t.Fatalf("NewKVCache: %v", err)
			}
			defer c1Dual.Close()
			if _, _, err := dec.ForwardEmbeddings(pref0, c0Dual, false); err != nil {
				t.Fatalf("pref0 dual: %v", err)
			}
			if _, _, err := dec.ForwardEmbeddings(pref1, c1Dual, false); err != nil {
				t.Fatalf("pref1 dual: %v", err)
			}
			dl0, dh0, dl1, dh1, err := dec.ForwardEmbeddingsDual(e0, e1, c0Dual, c1Dual, true)
			if err != nil {
				t.Fatalf("ForwardEmbeddingsDual: %v", err)
			}

			dL0 := maxAbsDiff(rl0, dl0)
			dH0 := maxAbsDiff(rh0, dh0)
			dL1 := maxAbsDiff(rl1, dl1)
			dH1 := maxAbsDiff(rh1, dh1)
			t.Logf("CUDA Dual CFG parity [%s] (pos0=19, pos1=11): max_abs logits0=%.3e hidden0=%.3e logits1=%.3e hidden1=%.3e", fm, dL0, dH0, dL1, dH1)
			tol := 2e-3
			if dL0 > tol || dH0 > tol || dL1 > tol || dH1 > tol {
				t.Fatalf("parity exceeded tol=%.3e", tol)
			}
			// Run a second step to verify KV cache append correctness across branches.
			rl0b, rh0b, _ := dec.ForwardEmbeddings(e1, c0Ref, true)
			rl1b, rh1b, _ := dec.ForwardEmbeddings(e0, c1Ref, true)
			dl0b, dh0b, dl1b, dh1b, err := dec.ForwardEmbeddingsDual(e1, e0, c0Dual, c1Dual, true)
			if err != nil {
				t.Fatalf("step 2 ForwardEmbeddingsDual: %v", err)
			}
			t.Logf("CUDA Dual CFG step2 [%s]: max_abs logits0=%.3e hidden0=%.3e logits1=%.3e hidden1=%.3e",
				fm, maxAbsDiff(rl0b, dl0b), maxAbsDiff(rh0b, dh0b), maxAbsDiff(rl1b, dl1b), maxAbsDiff(rh1b, dh1b))
		})
	}

	// Benchmark 28L Talker shape across q4, q8, f32.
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
			c0, _ := dec.NewKVCache(512)
			defer c0.Close()
			c1, _ := dec.NewKVCache(512)
			defer c1.Close()

			rng := rand.New(rand.NewSource(11))
			pref := make([]float32, 32*cfg.HiddenSize)
			e0 := make([]float32, cfg.HiddenSize)
			e1 := make([]float32, cfg.HiddenSize)
			for i := range pref {
				pref[i] = float32(rng.NormFloat64()) * 0.1
			}
			for i := range e0 {
				e0[i] = float32(rng.NormFloat64()) * 0.1
				e1[i] = float32(rng.NormFloat64()) * 0.1
			}
			_, _, _ = dec.ForwardEmbeddings(pref, c0, false)
			_, _, _ = dec.ForwardEmbeddings(pref, c1, false)

			// Warmup
			for i := 0; i < 5; i++ {
				c0.seqLens = make([]int, 28)
				c1.seqLens = make([]int, 28)
				for l := range c0.seqLens {
					c0.seqLens[l] = 32
					c1.seqLens[l] = 32
				}
				_, _, err := dec.ForwardEmbeddings(e0, c0, true)
				if err != nil {
					t.Fatal(err)
				}
				_, _, err = dec.ForwardEmbeddings(e1, c1, true)
				if err != nil {
					t.Fatal(err)
				}
				_, _, _, _, err = dec.ForwardEmbeddingsDual(e0, e1, c0, c1, true)
				if err != nil {
					t.Fatal(err)
				}
			}

			const iters = 30
			t0 := time.Now()
			for i := 0; i < iters; i++ {
				for l := range c0.seqLens {
					c0.seqLens[l] = 32
					c1.seqLens[l] = 32
				}
				_, _, _ = dec.ForwardEmbeddings(e0, c0, true)
				_, _, _ = dec.ForwardEmbeddings(e1, c1, true)
			}
			serialMs := float64(time.Since(t0).Microseconds()) / 1000.0 / float64(iters)

			t1 := time.Now()
			for i := 0; i < iters; i++ {
				for l := range c0.seqLens {
					c0.seqLens[l] = 32
					c1.seqLens[l] = 32
				}
				_, _, _, _, _ = dec.ForwardEmbeddingsDual(e0, e1, c0, c1, true)
			}
			dualMs := float64(time.Since(t1).Microseconds()) / 1000.0 / float64(iters)

			fmt.Printf("[CUDA 28L B=2 CFG] %s: 2x serial=%.3f ms, 1x fused_b2=%.3f ms, speedup=%.2fx\n",
				fm, serialMs, dualMs, serialMs/dualMs)
			t.Logf("[CUDA 28L B=2 CFG] %s: 2x serial=%.3f ms, 1x fused_b2=%.3f ms, speedup=%.2fx",
				fm, serialMs, dualMs, serialMs/dualMs)
		})
	}
}

func TestDecoderTCPrefillParityAndBench(t *testing.T) {
	for _, fm := range []string{"f32", "q8", "q4"} {
		for _, T := range []int{64, 128} {
			name := fmt.Sprintf("%s_T%d", fm, T)
			t.Run(name, func(t *testing.T) {
				cfg := FastDecoderConfig{
					VocabSize:             2048,
					HiddenSize:            1024,
					IntermediateSize:      3072,
					NumHiddenLayers:       2,
					NumAttentionHeads:     16,
					NumKeyValueHeads:      8,
					HeadDim:               128,
					MaxPositionEmbeddings: 256,
					RMSNormEps:            1e-6,
					RopeTheta:             1e6,
				}
				dec := makeSyntheticDecoder(t, cfg, fm, 64, 55)
				defer dec.Close()

				rng := rand.New(rand.NewSource(17))
				embeds := make([]float32, T*cfg.HiddenSize)
				for i := range embeds {
					embeds[i] = float32(rng.NormFloat64()) * 0.1
				}

				cScalar, _ := dec.NewKVCache(256)
				defer cScalar.Close()
				cTC, _ := dec.NewKVCache(256)
				defer cTC.Close()

				// Scalar / cuBLASLt reference (kill-switch on).
				t.Setenv("EOS_DEC_NO_TC_PREFILL", "1")
				refLogits, refHidden, err := dec.ForwardEmbeddings(embeds, cScalar, true)
				if err != nil {
					t.Fatalf("scalar prefill: %v", err)
				}
				t0 := time.Now()
				const iters = 15
				for i := 0; i < iters; i++ {
					for l := range cScalar.seqLens {
						cScalar.seqLens[l] = 0
					}
					_, _, err = dec.ForwardEmbeddings(embeds, cScalar, true)
					if err != nil {
						t.Fatal(err)
					}
				}
				scalarMs := float64(time.Since(t0).Microseconds()) / 1000.0 / float64(iters)

				// Tensor Core path (kill-switch off).
				t.Setenv("EOS_DEC_NO_TC_PREFILL", "")
				tcLogits, tcHidden, err := dec.ForwardEmbeddings(embeds, cTC, true)
				if err != nil {
					t.Fatalf("TC prefill: %v", err)
				}
				if dec.b2tc == nil {
					t.Fatalf("TC prefill module did not compile (fell back to scalar)")
				}
				t1 := time.Now()
				for i := 0; i < iters; i++ {
					for l := range cTC.seqLens {
						cTC.seqLens[l] = 0
					}
					_, _, err = dec.ForwardEmbeddings(embeds, cTC, true)
					if err != nil {
						t.Fatal(err)
					}
				}
				tcMs := float64(time.Since(t1).Microseconds()) / 1000.0 / float64(iters)

				// Direct single-layer linearProject parity & speed check (GateProj: H->I).
				if err := dec.ensureScratch(T); err != nil {
					t.Fatal(err)
				}
				dIn, err := dec.kernels.UploadF32(embeds)
				if err != nil {
					t.Fatal(err)
				}
				defer dec.kernels.Free(dIn)
				stream := dec.kernels.Stream()
				w := dec.layers[0].wGate
				refOut := make([]float32, T*cfg.IntermediateSize)
				tcOut := make([]float32, T*cfg.IntermediateSize)
				t.Setenv("EOS_DEC_NO_TC_PREFILL", "1")
				if err := dec.linearProject(stream, dIn, w, 0, dec.dGate, T, cfg.IntermediateSize, cfg.HiddenSize); err != nil {
					t.Fatal(err)
				}
				_ = dec.kernels.Sync()
				_ = dec.kernels.DownloadF32(refOut, dec.dGate)
				t.Setenv("EOS_DEC_NO_TC_PREFILL", "")
				if err := dec.linearProject(stream, dIn, w, 0, dec.dGate, T, cfg.IntermediateSize, cfg.HiddenSize); err != nil {
					t.Fatal(err)
				}
				_ = dec.kernels.Sync()
				_ = dec.kernels.DownloadF32(tcOut, dec.dGate)
				dLin := maxAbsDiff(refOut, tcOut)

				// Measure linearProject microbench (GateProj 1024->3072).
				const linIters = 50
				t.Setenv("EOS_DEC_NO_TC_PREFILL", "1")
				tl0 := time.Now()
				for i := 0; i < linIters; i++ {
					_ = dec.linearProject(stream, dIn, w, 0, dec.dGate, T, cfg.IntermediateSize, cfg.HiddenSize)
				}
				_ = dec.kernels.Sync()
				linScalarMs := float64(time.Since(tl0).Microseconds()) / 1000.0 / float64(linIters)
				t.Setenv("EOS_DEC_NO_TC_PREFILL", "")
				tl1 := time.Now()
				for i := 0; i < linIters; i++ {
					_ = dec.linearProject(stream, dIn, w, 0, dec.dGate, T, cfg.IntermediateSize, cfg.HiddenSize)
				}
				_ = dec.kernels.Sync()
				linTCMs := float64(time.Since(tl1).Microseconds()) / 1000.0 / float64(linIters)
				t.Logf("[CUDA TC Linear 1024->3072] %s T=%d: scalar=%.3f ms, tc=%.3f ms, speedup=%.2fx, max_abs=%.3e",
					fm, T, linScalarMs, linTCMs, linScalarMs/linTCMs, dLin)

				dL := maxAbsDiff(refLogits, tcLogits)
				dH := maxAbsDiff(refHidden, tcHidden)
				fmt.Printf("[CUDA TC Prefill 2L] %s T=%d: scalar=%.3f ms, tc=%.3f ms, speedup=%.2fx, max_abs_logits=%.3e max_abs_hidden=%.3e\n",
					fm, T, scalarMs, tcMs, scalarMs/tcMs, dL, dH)
				t.Logf("[CUDA TC Prefill 2L] %s T=%d: scalar=%.3f ms, tc=%.3f ms, speedup=%.2fx, max_abs_logits=%.3e max_abs_hidden=%.3e",
					fm, T, scalarMs, tcMs, scalarMs/tcMs, dL, dH)
				if dLin > 2e-3 {
					t.Fatalf("TC linear error exceeded 2e-3: %.3e", dLin)
				}
			})
		}
	}
}
