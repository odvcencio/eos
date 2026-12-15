package eosruntime

import (
	"fmt"
	"math/rand"
	"strings"
	"testing"
	"time"
)

func buildLoopedSWADecoderModel(t *testing.T, format WeightQuantFormat, seed int64, vocabSize, swaWindow int) *DecoderModel {
	t.Helper()
	cfg := DecoderConfig{
		ModelType:             "qwen3",
		VocabSize:             vocabSize,
		HiddenSize:            64,
		IntermediateSize:      128,
		NumHiddenLayers:       4,
		NumAttentionHeads:     4,
		NumKeyValueHeads:      2,
		HeadDim:               16,
		MaxPositionEmbeddings: 256,
		RMSNormEps:            1e-6,
		RopeTheta:             1000000,
		UseQKNorm:             true,
		UseQKVBiases:          true,
		LoopStart:             1,
		LoopEnd:               3,
		LoopPasses:            3, // logical = 1 + 2*3 + 1 = 8 layers
		SlidingWindowSize:     swaWindow,
		GlobalLayerStride:     4, // logical 3 and 7 global; others SWA
		FinalLogitSoftcap:     25.0,
	}
	return buildSyntheticDecoderModel(t, cfg, seed, format)
}

func TestDecoderKVCacheTruncate_DenseAndTurboQuant(t *testing.T) {
	model := buildLoopedSWADecoderModel(t, WeightFormatQ4, 2029, 48, 6)

	modes := []struct {
		name string
		mode KVCacheMode
		bits int
	}{
		{name: "dense", mode: KVCacheModeDense, bits: 0},
		{name: "turboquant_4bit", mode: KVCacheModeTurboQuant, bits: 4},
		{name: "turboquant_8bit", mode: KVCacheModeTurboQuant, bits: 8},
	}

	// Test both pre-wrap (len < window=6) and post-wrap (len > window=6) truncation.
	cases := []struct {
		name    string
		prefix  []int32
		discard []int32
		follow  []int32
	}{
		{
			name:    "before_swa_wrap",
			prefix:  []int32{1, 5, 9, 13},
			discard: []int32{22, 31, 40},
			follow:  []int32{7, 18, 25},
		},
		{
			name:    "after_swa_wrap",
			prefix:  []int32{2, 6, 10, 14, 18, 22, 26, 30, 34},
			discard: []int32{41, 42, 43, 44},
			follow:  []int32{3, 11, 19, 27},
		},
	}

	for _, mCfg := range modes {
		for _, tc := range cases {
			t.Run(fmt.Sprintf("%s/%s", mCfg.name, tc.name), func(t *testing.T) {
				// Clean reference path: prefix -> follow
				refCache, err := model.NewKVCache(mCfg.mode, mCfg.bits, 64)
				if err != nil {
					t.Fatalf("ref NewKVCache: %v", err)
				}
				defer refCache.Close()

				if _, err := model.Prefill(tc.prefix, refCache); err != nil {
					t.Fatalf("ref Prefill: %v", err)
				}
				var refLogits []float32
				for _, tok := range tc.follow {
					refLogits, err = model.DecodeStep(tok, refCache)
					if err != nil {
						t.Fatalf("ref DecodeStep(%d): %v", tok, err)
					}
				}

				// Rollback path: prefix -> discard -> Truncate(len(prefix)) -> follow
				truncCache, err := model.NewKVCache(mCfg.mode, mCfg.bits, 64)
				if err != nil {
					t.Fatalf("trunc NewKVCache: %v", err)
				}
				defer truncCache.Close()

				if _, err := model.Prefill(tc.prefix, truncCache); err != nil {
					t.Fatalf("trunc Prefill: %v", err)
				}
				for _, tok := range tc.discard {
					if _, err := model.DecodeStep(tok, truncCache); err != nil {
						t.Fatalf("trunc discard DecodeStep(%d): %v", tok, err)
					}
				}
				if err := truncCache.Truncate(len(tc.prefix)); err != nil {
					t.Fatalf("Truncate(%d): %v", len(tc.prefix), err)
				}
				for l := 0; l < truncCache.NumLayers(); l++ {
					if got := truncCache.SeqLen(l); got != len(tc.prefix) {
						t.Fatalf("layer %d seqLen after Truncate = %d, want %d", l, got, len(tc.prefix))
					}
				}

				var gotLogits []float32
				for _, tok := range tc.follow {
					gotLogits, err = model.DecodeStep(tok, truncCache)
					if err != nil {
						t.Fatalf("trunc follow DecodeStep(%d): %v", tok, err)
					}
				}

				if diff := maxAbsDiffF32(gotLogits, refLogits); diff != 0 {
					t.Fatalf("%s %s logit parity after truncate+reappend: maxAbsDiff=%g, want 0", mCfg.name, tc.name, diff)
				}

				// Partial-layer rollback via ForwardTokenMaxLayers -> Truncate -> DecodeStep.
				baseLen := truncCache.SeqLen(0)
				if _, err := model.ForwardTokenMaxLayers(12, truncCache, 3); err != nil {
					t.Fatalf("ForwardTokenMaxLayers: %v", err)
				}
				if truncCache.SeqLen(0) != baseLen+1 || truncCache.SeqLen(7) != baseLen {
					t.Fatalf("unexpected partial layer seqLens: l0=%d l7=%d base=%d",
						truncCache.SeqLen(0), truncCache.SeqLen(7), baseLen)
				}
				if err := truncCache.Truncate(baseLen); err != nil {
					t.Fatalf("Truncate partial layers: %v", err)
				}
				nextGot, err := model.DecodeStep(21, truncCache)
				if err != nil {
					t.Fatalf("trunc post-partial DecodeStep: %v", err)
				}
				nextRef, err := model.DecodeStep(21, refCache)
				if err != nil {
					t.Fatalf("ref post-partial DecodeStep: %v", err)
				}
				if diff := maxAbsDiffF32(nextGot, nextRef); diff != 0 {
					t.Fatalf("post-partial-layer truncate maxAbsDiff=%g, want 0", diff)
				}
			})
		}
	}

	// Verify SWA ring-buffer boundary safety on TurboQuant 4-bit and 8-bit.
	for _, bits := range []int{4, 8} {
		t.Run(fmt.Sprintf("swa_boundary_tq%d", bits), func(t *testing.T) {
			const (
				window   = 4
				headDim  = 16
				numHeads = 2
			)
			rng := rand.New(rand.NewSource(909 + int64(bits)))
			randVec := func() []float32 {
				v := make([]float32, numHeads*headDim)
				for i := range v {
					v[i] = float32(rng.NormFloat64())
				}
				return v
			}

			cache, err := NewDecoderKVCache(DecoderKVCacheConfig{
				NumLayers:      2,
				NumKVHeads:     numHeads,
				HeadDim:        headDim,
				MaxSeqLen:      32,
				Mode:           KVCacheModeTurboQuant,
				TurboQuantBits: bits,
				Seed:           515,
				LayerWindows:   []int{window, 0},
			})
			if err != nil {
				t.Fatalf("NewDecoderKVCache: %v", err)
			}

			refCache, err := NewDecoderKVCache(DecoderKVCacheConfig{
				NumLayers:      2,
				NumKVHeads:     numHeads,
				HeadDim:        headDim,
				MaxSeqLen:      32,
				Mode:           KVCacheModeTurboQuant,
				TurboQuantBits: bits,
				Seed:           515,
				LayerWindows:   []int{window, 0},
			})
			if err != nil {
				t.Fatalf("ref NewDecoderKVCache: %v", err)
			}

			// Append 10 entries: with window=4 and undoCap=4, positions 0..1 are permanently evicted;
			// positions 2..5 are in undo log and 6..9 are in the ring -> minimum safe newSeqLen = 6.
			for pos := 0; pos < 10; pos++ {
				for l := 0; l < 2; l++ {
					k, v := randVec(), randVec()
					if err := cache.Append(l, k, v); err != nil {
						t.Fatalf("cache.Append(%d,%d): %v", l, pos, err)
					}
					if pos < 6 {
						if err := refCache.Append(l, k, v); err != nil {
							t.Fatalf("ref.Append(%d,%d): %v", l, pos, err)
						}
					}
				}
			}

			if err := cache.Truncate(-1); err == nil {
				t.Fatalf("expected error for negative newSeqLen")
			}
			if err := cache.Truncate(11); err == nil {
				t.Fatalf("expected error for newSeqLen > seqLen")
			}
			// Rolling back past evicted entries must fail atomically with a clear error.
			if err := cache.Truncate(5); err == nil || !strings.Contains(err.Error(), "evicted") {
				t.Fatalf("expected evicted-entry error for Truncate(5), got %v", err)
			}
			if cache.SeqLen(0) != 10 || cache.SeqLen(1) != 10 {
				t.Fatalf("failed Truncate mutated cache seqLens: l0=%d l1=%d", cache.SeqLen(0), cache.SeqLen(1))
			}
			if err := cache.Truncate(1); err == nil || !strings.Contains(err.Error(), "evicted") {
				t.Fatalf("expected evicted-entry error for Truncate(1), got %v", err)
			}

			// Rolling back to exact boundary newSeqLen=6 must succeed and match refCache bit-for-bit.
			if err := cache.Truncate(6); err != nil {
				t.Fatalf("Truncate(6) within retained rollback window failed: %v", err)
			}
			q := make([]float32, headDim)
			for i := range q {
				q[i] = float32(rng.NormFloat64())
			}
			for l := 0; l < 2; l++ {
				win := 0
				if l == 0 {
					win = window
				}
				gotOut := make([]float32, headDim)
				refOut := make([]float32, headDim)
				if err := cache.AttendIntoWindow(gotOut, l, 0, q, 0.25, win); err != nil {
					t.Fatalf("cache AttendIntoWindow layer %d: %v", l, err)
				}
				if err := refCache.AttendIntoWindow(refOut, l, 0, q, 0.25, win); err != nil {
					t.Fatalf("ref AttendIntoWindow layer %d: %v", l, err)
				}
				if diff := maxAbsDiffF32(gotOut, refOut); diff != 0 {
					t.Fatalf("layer %d attention mismatch after SWA rollback to 6: diff=%g", l, diff)
				}
			}

			// Now undo buffer is empty, so rolling back to 5 must still fail cleanly.
			if err := cache.Truncate(5); err == nil {
				t.Fatalf("expected error for Truncate(5) after rollback exhausted undo history")
			}

			// Truncate(0) clears cache cleanly.
			if err := cache.Truncate(0); err != nil {
				t.Fatalf("Truncate(0): %v", err)
			}
			if cache.SeqLen(0) != 0 || cache.SeqLen(1) != 0 {
				t.Fatalf("expected seqLen=0 after Truncate(0), got l0=%d l1=%d", cache.SeqLen(0), cache.SeqLen(1))
			}
		})
	}
}

func TestGenerateSpeculative_ExactGreedyParity(t *testing.T) {
	model := buildLoopedSWADecoderModel(t, WeightFormatQ4, 4040, 24, 8)
	// Keep residual layers mildly scaled so pass-1 early exit strongly correlates
	// with pass-3 full looped depth, as in a converged looped transformer.
	for i := range model.Layers {
		for j := range model.Layers[i].OProj.Scales {
			model.Layers[i].OProj.Scales[j] *= 0.30
		}
		for j := range model.Layers[i].DownProj.Scales {
			model.Layers[i].DownProj.Scales[j] *= 0.30
		}
	}

	// Build a prompt per KV mode containing repeated 3-gram spans from the model's
	// greedy trajectory so prompt_lookup, loop_early_exit, and hybrid all experience
	// both accepted draft tokens AND partial rejections with KV rollback.
	seedPrompt := []int32{2, 5, 9, 13, 17, 21, 3, 8, 12, 16}

	const maxNew = 32

	kvConfigs := []struct {
		name   string
		kvMode KVCacheMode
		kvBits int
	}{
		{name: "dense", kvMode: KVCacheModeDense, kvBits: 0},
		{name: "tq4", kvMode: KVCacheModeTurboQuant, kvBits: 4},
	}

	draftModes := []string{
		SpeculativeDraftPromptLookup,
		SpeculativeDraftLoopEarlyExit,
		SpeculativeDraftHybrid,
	}

	var defaultPrompt []int32
	for _, kv := range kvConfigs {
		probeRes, err := model.Generate(seedPrompt, GenerateOptions{
			MaxNewTokens:   24,
			Temperature:    0,
			KVCacheMode:    kv.kvMode,
			TurboQuantBits: kv.kvBits,
		})
		if err != nil {
			t.Fatalf("probe Generate (%s): %v", kv.name, err)
		}
		prompt := make([]int32, 0, len(seedPrompt)+len(probeRes.GeneratedTokens)+2)
		prompt = append(prompt, probeRes.GeneratedTokens...)
		prompt = append(prompt, 1, 4)
		prompt = append(prompt, seedPrompt...)
		if defaultPrompt == nil {
			defaultPrompt = prompt
		}

		refRes, err := model.Generate(prompt, GenerateOptions{
			MaxNewTokens:   maxNew,
			Temperature:    0,
			KVCacheMode:    kv.kvMode,
			TurboQuantBits: kv.kvBits,
		})
		if err != nil {
			t.Fatalf("baseline Generate (%s): %v", kv.name, err)
		}
		if len(refRes.GeneratedTokens) != maxNew {
			t.Fatalf("baseline Generate (%s) produced %d tokens, want %d", kv.name, len(refRes.GeneratedTokens), maxNew)
		}

		for _, mode := range draftModes {
			t.Run(fmt.Sprintf("%s/%s", kv.name, mode), func(t *testing.T) {
				gotTokens, stats, err := model.GenerateSpeculative(prompt, SpeculativeConfig{
					DraftMode:       mode,
					MaxDraftTokens:  4,
					LookupNGram:     3,
					DraftLoopPasses: 1,
					MaxNewTokens:    maxNew,
					Temperature:     0,
					KVMode:          kv.kvMode,
					KVBits:          kv.kvBits,
				})
				if err != nil {
					t.Fatalf("GenerateSpeculative(%s, %s): %v", kv.name, mode, err)
				}

				if len(gotTokens) != len(refRes.GeneratedTokens) {
					t.Fatalf("token len mismatch: got %d, want %d\ngot:  %v\nwant: %v",
						len(gotTokens), len(refRes.GeneratedTokens), gotTokens, refRes.GeneratedTokens)
				}
				for i := range refRes.GeneratedTokens {
					if gotTokens[i] != refRes.GeneratedTokens[i] {
						t.Fatalf("greedy parity mismatch at token[%d]: got %d, want %d\ngot:  %v\nwant: %v",
							i, gotTokens[i], refRes.GeneratedTokens[i], gotTokens, refRes.GeneratedTokens)
					}
				}

				if stats.GeneratedTokens != maxNew {
					t.Fatalf("stats.GeneratedTokens = %d, want %d", stats.GeneratedTokens, maxNew)
				}
				if stats.DraftProposed <= 0 {
					t.Fatalf("expected DraftProposed > 0, got %d", stats.DraftProposed)
				}
				if stats.DraftAccepted <= 0 || stats.AcceptanceRate <= 0 {
					t.Fatalf("expected non-zero acceptance rate, got proposed=%d accepted=%d rate=%.4f",
						stats.DraftProposed, stats.DraftAccepted, stats.AcceptanceRate)
				}
				if stats.VerifySteps <= 0 || stats.VerifySteps >= stats.GeneratedTokens {
					t.Fatalf("expected 0 < VerifySteps < GeneratedTokens, got verify=%d gen=%d",
						stats.VerifySteps, stats.GeneratedTokens)
				}
				if stats.LookupHits+stats.LoopDraftHits != stats.DraftAccepted {
					t.Fatalf("drafter hit accounting mismatch: lookup=%d + loop=%d != accepted=%d",
						stats.LookupHits, stats.LoopDraftHits, stats.DraftAccepted)
				}
				if stats.TokensPerSec <= 0 || stats.ElapsedSeconds <= 0 {
					t.Fatalf("expected positive timing stats, got tok/s=%.2f elapsed=%.6fs",
						stats.TokensPerSec, stats.ElapsedSeconds)
				}
				if mode == SpeculativeDraftPromptLookup && stats.LookupHits <= 0 {
					t.Fatalf("expected LookupHits > 0 in prompt_lookup mode")
				}
				if mode == SpeculativeDraftLoopEarlyExit && stats.LoopDraftHits <= 0 {
					t.Fatalf("expected LoopDraftHits > 0 in loop_early_exit mode")
				}

				t.Logf("[%s/%s] gen=%d verifySteps=%d proposed=%d accepted=%d acceptRate=%.1f%% lookupHits=%d loopHits=%d tok/s=%.1f",
					kv.name, mode, stats.GeneratedTokens, stats.VerifySteps, stats.DraftProposed,
					stats.DraftAccepted, stats.AcceptanceRate*100.0, stats.LookupHits, stats.LoopDraftHits, stats.TokensPerSec)
			})
		}
	}

	// Verify StopTokenIDs parity with standard Generate.
	t.Run("stop_token_parity", func(t *testing.T) {
		prompt := defaultPrompt
		refFull, err := model.Generate(prompt, GenerateOptions{MaxNewTokens: 16, Temperature: 0})
		if err != nil {
			t.Fatalf("refFull: %v", err)
		}
		stopTok := refFull.GeneratedTokens[7]
		refStop, err := model.Generate(prompt, GenerateOptions{
			MaxNewTokens: 16,
			Temperature:  0,
			StopTokenIDs: []int32{stopTok},
		})
		if err != nil {
			t.Fatalf("refStop: %v", err)
		}
		for _, mode := range draftModes {
			gotStop, _, err := model.GenerateSpeculative(prompt, SpeculativeConfig{
				DraftMode:       mode,
				MaxDraftTokens:  4,
				LookupNGram:     2,
				DraftLoopPasses: 1,
				MaxNewTokens:    16,
				Temperature:     0,
				KVMode:          KVCacheModeTurboQuant,
				KVBits:          4,
				StopTokenIDs:    []int32{stopTok},
			})
			if err != nil {
				t.Fatalf("GenerateSpeculative stop (%s): %v", mode, err)
			}
			refStopTQ, err := model.Generate(prompt, GenerateOptions{
				MaxNewTokens:   16,
				Temperature:    0,
				KVCacheMode:    KVCacheModeTurboQuant,
				TurboQuantBits: 4,
				StopTokenIDs:   []int32{stopTok},
			})
			if err != nil {
				t.Fatalf("refStopTQ: %v", err)
			}
			if len(gotStop) != len(refStopTQ.GeneratedTokens) {
				t.Fatalf("mode %s stop len=%d, want %d", mode, len(gotStop), len(refStopTQ.GeneratedTokens))
			}
			for i := range gotStop {
				if gotStop[i] != refStopTQ.GeneratedTokens[i] {
					t.Fatalf("mode %s stop mismatch at %d: got %d want %d", mode, i, gotStop[i], refStopTQ.GeneratedTokens[i])
				}
			}
			_ = refStop
		}
	})

	// Verify lossless rejection sampling path with Temperature > 0.
	t.Run("sampled_temperature_smoke", func(t *testing.T) {
		prompt := defaultPrompt
		for _, mode := range draftModes {
			got, stats, err := model.GenerateSpeculative(prompt, SpeculativeConfig{
				DraftMode:       mode,
				MaxDraftTokens:  4,
				LookupNGram:     2,
				DraftLoopPasses: 1,
				MaxNewTokens:    16,
				Temperature:     0.7,
				Seed:            77,
				KVMode:          KVCacheModeTurboQuant,
				KVBits:          4,
			})
			if err != nil {
				t.Fatalf("sampled %s: %v", mode, err)
			}
			if len(got) != 16 || stats.GeneratedTokens != 16 || stats.VerifySteps <= 0 {
				t.Fatalf("sampled %s unexpected result: len=%d stats=%+v", mode, len(got), stats)
			}
		}
	})
}

// buildCyclicCopyLoopedQ4Model builds a looped (LoopPasses=3, SWA) Q4 decoder
// whose greedy continuation deterministically emits a repeating token sequence
// `pattern`, modeling repetitive code-edit / FIM completions where output tokens
// match spans already present in the prompt context.
func buildCyclicCopyLoopedQ4Model(t *testing.T, vocabSize int, pattern []int32) *DecoderModel {
	t.Helper()
	cfg := DecoderConfig{
		ModelType:             "qwen3",
		VocabSize:             vocabSize,
		HiddenSize:            64,
		IntermediateSize:      128,
		NumHiddenLayers:       4,
		NumAttentionHeads:     4,
		NumKeyValueHeads:      2,
		HeadDim:               16,
		MaxPositionEmbeddings: 512,
		RMSNormEps:            1e-6,
		RopeTheta:             1000000,
		UseQKNorm:             true,
		LoopStart:             1,
		LoopEnd:               3,
		LoopPasses:            3, // 8 logical layers
		SlidingWindowSize:     16,
		GlobalLayerStride:     4,
		FinalLogitSoftcap:     30.0,
	}

	// Build deterministic orthonormal-ish embeddings and an LM head that maps
	// token pattern[i] -> strongly prefer pattern[(i+1)%len(pattern)].
	// With tiny residual layer weights, hidden states preserve the token identity
	// across both 1-pass and 3-pass looped paths while still exercising full Q4
	// attention, RoPE, QK-norm, SwiGLU, and KV cache.
	hidden := cfg.HiddenSize
	rng := rand.New(rand.NewSource(8888))
	embedData := make([]float32, vocabSize*hidden)
	lmHeadData := make([]float32, vocabSize*hidden)
	for tok := 0; tok < vocabSize; tok++ {
		for d := 0; d < hidden; d++ {
			embedData[tok*hidden+d] = float32(rng.NormFloat64() * 0.05)
		}
		// Place a clean signature block per token modulo hidden.
		sig := (tok * 3) % hidden
		embedData[tok*hidden+sig] = 2.0
		embedData[tok*hidden+(sig+1)%hidden] = -1.5
		embedData[tok*hidden+(sig+2)%hidden] = 1.5
	}
	for i, srcTok := range pattern {
		dstTok := pattern[(i+1)%len(pattern)]
		copy(lmHeadData[int(dstTok)*hidden:(int(dstTok)+1)*hidden], embedData[int(srcTok)*hidden:(int(srcTok)+1)*hidden])
	}

	embed, err := QuantizeLinearWeight(vocabSize, hidden, embedData, WeightFormatQ4, 64)
	if err != nil {
		t.Fatalf("quantize embed: %v", err)
	}
	lmHead, err := QuantizeLinearWeight(vocabSize, hidden, lmHeadData, WeightFormatQ4, 64)
	if err != nil {
		t.Fatalf("quantize lmHead: %v", err)
	}

	smallLinear := func(rows, cols int) *LinearWeight {
		data := make([]float32, rows*cols)
		for i := range data {
			data[i] = float32(rng.NormFloat64() * 0.005)
		}
		w, err := QuantizeLinearWeight(rows, cols, data, WeightFormatQ4, 64)
		if err != nil {
			t.Fatalf("quantize linear [%d,%d]: %v", rows, cols, err)
		}
		return w
	}
	ones := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = 1.0
		}
		return out
	}

	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	layers := make([]DecoderLayerWeights, cfg.NumHiddenLayers)
	for i := range layers {
		layers[i] = DecoderLayerWeights{
			InputLayernorm:         ones(hidden),
			QProj:                  smallLinear(qDim, hidden),
			KProj:                  smallLinear(kvDim, hidden),
			VProj:                  smallLinear(kvDim, hidden),
			OProj:                  smallLinear(hidden, qDim),
			QNorm:                  ones(cfg.HeadDim),
			KNorm:                  ones(cfg.HeadDim),
			PostAttentionLayernorm: ones(hidden),
			GateProj:               smallLinear(cfg.IntermediateSize, hidden),
			UpProj:                 smallLinear(cfg.IntermediateSize, hidden),
			DownProj:               smallLinear(hidden, cfg.IntermediateSize),
		}
	}

	model, err := NewDecoderModel(cfg, embed, layers, ones(hidden), lmHead)
	if err != nil {
		t.Fatalf("NewDecoderModel: %v", err)
	}
	return model
}

func TestGenerateSpeculative_RepetitiveCodePromptSpeedup(t *testing.T) {
	// Representative FIM / code-edit token pattern (12 unique tokens forming a
	// repeated Go function edit span).
	codeEditSpan := []int32{4, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47}
	model := buildCyclicCopyLoopedQ4Model(t, 64, codeEditSpan)

	// Build a repetitive code-edit prompt: original function body + edit prefix
	// ending with the first 4 tokens of the edited function.
	prompt := make([]int32, 0, len(codeEditSpan)*3+4)
	prompt = append(prompt, 1, 2, 3)
	prompt = append(prompt, codeEditSpan...)
	prompt = append(prompt, 50, 51)
	prompt = append(prompt, codeEditSpan...)
	prompt = append(prompt, 52, 53)
	prompt = append(prompt, codeEditSpan[:4]...)

	const maxNew = 48

	baseStart := time.Now()
	refRes, err := model.Generate(prompt, GenerateOptions{
		MaxNewTokens:   maxNew,
		Temperature:    0,
		KVCacheMode:    KVCacheModeTurboQuant,
		TurboQuantBits: 4,
	})
	baseElapsed := time.Since(baseStart).Seconds()
	if err != nil {
		t.Fatalf("baseline Generate: %v", err)
	}
	baseTokPerSec := float64(len(refRes.GeneratedTokens)) / baseElapsed

	for _, mode := range []string{SpeculativeDraftPromptLookup, SpeculativeDraftHybrid} {
		t.Run(mode, func(t *testing.T) {
			gotTokens, stats, err := model.GenerateSpeculative(prompt, SpeculativeConfig{
				DraftMode:       mode,
				MaxDraftTokens:  6,
				LookupNGram:     3,
				DraftLoopPasses: 1,
				MaxNewTokens:    maxNew,
				Temperature:     0,
				KVMode:          KVCacheModeTurboQuant,
				KVBits:          4,
			})
			if err != nil {
				t.Fatalf("GenerateSpeculative(%s): %v", mode, err)
			}

			// Exact bit-identical greedy parity.
			if len(gotTokens) != len(refRes.GeneratedTokens) {
				t.Fatalf("len mismatch: got %d, want %d", len(gotTokens), len(refRes.GeneratedTokens))
			}
			for i := range refRes.GeneratedTokens {
				if gotTokens[i] != refRes.GeneratedTokens[i] {
					t.Fatalf("parity mismatch at %d: got %d, want %d", i, gotTokens[i], refRes.GeneratedTokens[i])
				}
			}

			if stats.AcceptanceRate < 0.85 {
				t.Fatalf("expected high prompt-lookup acceptance rate >= 85%% on repetitive code prompt, got %.2f%% (proposed=%d accepted=%d)",
					stats.AcceptanceRate*100.0, stats.DraftProposed, stats.DraftAccepted)
			}
			if stats.LookupHits < maxNew/2 {
				t.Fatalf("expected LookupHits >= %d, got %d", maxNew/2, stats.LookupHits)
			}
			// With MaxDraftTokens=6 and high acceptance, each verify step produces up to 7 tokens!
			if stats.VerifySteps > maxNew/4 {
				t.Fatalf("expected VerifySteps <= %d on repetitive code prompt, got %d", maxNew/4, stats.VerifySteps)
			}

			verifyCompression := float64(stats.GeneratedTokens) / float64(stats.VerifySteps)
			t.Logf("[%s/tq4] gen=%d verifySteps=%d (%.2fx tok/verify) acceptRate=%.1f%% lookupHits=%d specTok/s=%.1f vs baseTok/s=%.1f",
				mode, stats.GeneratedTokens, stats.VerifySteps, verifyCompression,
				stats.AcceptanceRate*100.0, stats.LookupHits, stats.TokensPerSec, baseTokPerSec)
		})
	}
}

func BenchmarkGenerateSpeculative(b *testing.B) {
	codeEditSpan := []int32{4, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47}
	model := buildCyclicCopyLoopedQ4Model(&testing.T{}, 64, codeEditSpan)
	prompt := append(append([]int32{1, 2, 3}, codeEditSpan...), codeEditSpan[:4]...)

	b.Run("baseline_generate_tq4", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			if _, err := model.Generate(prompt, GenerateOptions{
				MaxNewTokens:   32,
				Temperature:    0,
				KVCacheMode:    KVCacheModeTurboQuant,
				TurboQuantBits: 4,
			}); err != nil {
				b.Fatal(err)
			}
		}
	})

	for _, mode := range []string{SpeculativeDraftPromptLookup, SpeculativeDraftLoopEarlyExit, SpeculativeDraftHybrid} {
		b.Run("spec_"+mode+"_tq4", func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				if _, _, err := model.GenerateSpeculative(prompt, SpeculativeConfig{
					DraftMode:       mode,
					MaxDraftTokens:  4,
					LookupNGram:     3,
					DraftLoopPasses: 1,
					MaxNewTokens:    32,
					Temperature:     0,
					KVMode:          KVCacheModeTurboQuant,
					KVBits:          4,
				}); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
