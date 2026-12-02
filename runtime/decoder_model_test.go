package eosruntime

import (
	"math"
	"math/rand"
	"testing"
)

func buildSyntheticDecoderModel(t *testing.T, cfg DecoderConfig, seed int64, format WeightQuantFormat) *DecoderModel {
	t.Helper()
	if err := cfg.NormalizeAndValidate(); err != nil {
		t.Fatalf("NormalizeAndValidate: %v", err)
	}
	rng := rand.New(rand.NewSource(seed))
	randF32 := func(n int, scale float64) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(rng.NormFloat64() * scale)
		}
		return out
	}
	ones := func(n int, base float64) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(base + rng.NormFloat64()*0.05)
		}
		return out
	}
	makeLinear := func(rows, cols int, scale float64) *LinearWeight {
		w, err := QuantizeLinearWeight(rows, cols, randF32(rows*cols, scale), format, 16)
		if err != nil {
			t.Fatalf("QuantizeLinearWeight [%d,%d]: %v", rows, cols, err)
		}
		return w
	}

	embed := makeLinear(cfg.VocabSize, cfg.HiddenSize, 0.25)
	var lmHead *LinearWeight
	if !cfg.TieWordEmbeddings {
		lmHead = makeLinear(cfg.VocabSize, cfg.HiddenSize, 0.25)
	}
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim

	layers := make([]DecoderLayerWeights, cfg.NumHiddenLayers)
	for i := range layers {
		lw := DecoderLayerWeights{
			InputLayernorm:         ones(cfg.HiddenSize, 1.0),
			QProj:                  makeLinear(qDim, cfg.HiddenSize, 0.12),
			KProj:                  makeLinear(kvDim, cfg.HiddenSize, 0.12),
			VProj:                  makeLinear(kvDim, cfg.HiddenSize, 0.12),
			OProj:                  makeLinear(cfg.HiddenSize, qDim, 0.12),
			PostAttentionLayernorm: ones(cfg.HiddenSize, 1.0),
			GateProj:               makeLinear(cfg.IntermediateSize, cfg.HiddenSize, 0.12),
			UpProj:                 makeLinear(cfg.IntermediateSize, cfg.HiddenSize, 0.12),
			DownProj:               makeLinear(cfg.HiddenSize, cfg.IntermediateSize, 0.12),
		}
		if cfg.UseQKVBiases {
			lw.QBias = randF32(qDim, 0.08)
			lw.KBias = randF32(kvDim, 0.08)
			lw.VBias = randF32(kvDim, 0.08)
		}
		if cfg.UseQKNorm {
			lw.QNorm = ones(cfg.HeadDim, 1.0)
			lw.KNorm = ones(cfg.HeadDim, 1.0)
		}
		layers[i] = lw
	}

	norm := ones(cfg.HiddenSize, 1.0)
	model, err := NewDecoderModel(cfg, embed, layers, norm, lmHead)
	if err != nil {
		t.Fatalf("NewDecoderModel: %v", err)
	}
	return model
}

func maxAbsDiffF32(a, b []float32) float64 {
	var best float64
	for i := range a {
		d := math.Abs(float64(a[i] - b[i]))
		if d > best {
			best = d
		}
	}
	return best
}

func TestDecoderModel_PrefillVsTokenByTokenParityAcrossVariants(t *testing.T) {
	variants := []struct {
		name string
		cfg  DecoderConfig
	}{
		{
			name: "llama_gqa_q4_kv2",
			cfg: DecoderConfig{
				ModelType:             "llama",
				VocabSize:             64,
				HiddenSize:            64,
				IntermediateSize:      128,
				NumHiddenLayers:       2,
				NumAttentionHeads:     4,
				NumKeyValueHeads:      2,
				HeadDim:               16,
				MaxPositionEmbeddings: 128,
				RMSNormEps:            1e-6,
				RopeTheta:             500000,
			},
		},
		{
			name: "qwen2_gqa_qkv_biases",
			cfg: DecoderConfig{
				ModelType:             "qwen2",
				VocabSize:             64,
				HiddenSize:            64,
				IntermediateSize:      128,
				NumHiddenLayers:       2,
				NumAttentionHeads:     4,
				NumKeyValueHeads:      2,
				HeadDim:               16,
				MaxPositionEmbeddings: 128,
				RMSNormEps:            1e-6,
				RopeTheta:             1000000,
				UseQKVBiases:          true,
				TieWordEmbeddings:     true,
			},
		},
		{
			name: "qwen3_gqa_qk_norm_explicit_headdim",
			cfg: DecoderConfig{
				ModelType:             "qwen3",
				VocabSize:             64,
				HiddenSize:            48,
				IntermediateSize:      96,
				NumHiddenLayers:       2,
				NumAttentionHeads:     4,
				NumKeyValueHeads:      2,
				HeadDim:               16, // explicit head_dim != hidden/heads
				MaxPositionEmbeddings: 128,
				RMSNormEps:            1e-6,
				RopeTheta:             1000000,
				UseQKNorm:             true,
			},
		},
	}

	tokens := []int32{3, 17, 42, 8, 29, 11}
	followUp := int32(55)

	for _, tc := range variants {
		t.Run(tc.name, func(t *testing.T) {
			model := buildSyntheticDecoderModel(t, tc.cfg, 777, WeightFormatF32)

			cachePrefill, err := model.NewKVCache(KVCacheModeDense, 0, 64)
			if err != nil {
				t.Fatalf("NewKVCache prefill: %v", err)
			}
			logitsPrefill, err := model.Prefill(tokens, cachePrefill)
			if err != nil {
				t.Fatalf("Prefill: %v", err)
			}

			cacheStep, err := model.NewKVCache(KVCacheModeDense, 0, 64)
			if err != nil {
				t.Fatalf("NewKVCache step: %v", err)
			}
			var logitsStep []float32
			for _, tok := range tokens {
				logitsStep, err = model.DecodeStep(tok, cacheStep)
				if err != nil {
					t.Fatalf("DecodeStep(%d): %v", tok, err)
				}
			}

			diff := maxAbsDiffF32(logitsPrefill, logitsStep)
			if diff >= 1e-5 {
				t.Fatalf("prefill vs token-by-token max_abs_diff = %g, want < 1e-5", diff)
			}

			// Verify subsequent DecodeStep after Prefill also matches step-by-step DecodeStep.
			nextPrefill, err := model.DecodeStep(followUp, cachePrefill)
			if err != nil {
				t.Fatalf("DecodeStep followUp after prefill: %v", err)
			}
			nextStep, err := model.DecodeStep(followUp, cacheStep)
			if err != nil {
				t.Fatalf("DecodeStep followUp after steps: %v", err)
			}
			if diffNext := maxAbsDiffF32(nextPrefill, nextStep); diffNext >= 1e-5 {
				t.Fatalf("follow-up DecodeStep max_abs_diff = %g, want < 1e-5", diffNext)
			}
		})
	}
}

func TestDecoderModel_QuantizedMatVecAndTurboQuantKVCacheParity(t *testing.T) {
	cfg := DecoderConfig{
		ModelType:             "qwen2",
		VocabSize:             48,
		HiddenSize:            64,
		IntermediateSize:      128,
		NumHiddenLayers:       2,
		NumAttentionHeads:     4,
		NumKeyValueHeads:      2,
		HeadDim:               16,
		MaxPositionEmbeddings: 64,
		RMSNormEps:            1e-6,
		RopeTheta:             1000000,
		UseQKVBiases:          true,
		UseQKNorm:             true,
	}

	f32Model := buildSyntheticDecoderModel(t, cfg, 999, WeightFormatF32)
	q8Model := buildSyntheticDecoderModel(t, cfg, 999, WeightFormatQ8)
	q4Model := buildSyntheticDecoderModel(t, cfg, 999, WeightFormatQ4)

	if q8Model.Layers[0].QProj.MemoryBytes() >= f32Model.Layers[0].QProj.MemoryBytes()/2 {
		t.Fatalf("expected q8 weight memory < 50%% of f32")
	}
	if q4Model.Layers[0].QProj.MemoryBytes() >= f32Model.Layers[0].QProj.MemoryBytes()/4 {
		t.Fatalf("expected q4 weight memory < 25%% of f32")
	}

	prompt := []int32{1, 5, 9, 13, 21, 33, 7, 19}

	denseCache, _ := f32Model.NewKVCache(KVCacheModeDense, 0, 64)
	refLogits, err := f32Model.Prefill(prompt, denseCache)
	if err != nil {
		t.Fatalf("f32 prefill: %v", err)
	}

	q8Cache, _ := q8Model.NewKVCache(KVCacheModeDense, 0, 64)
	q8Logits, err := q8Model.Prefill(prompt, q8Cache)
	if err != nil {
		t.Fatalf("q8 prefill: %v", err)
	}
	if cos := cosineSimF32(q8Logits, refLogits); cos < 0.999 {
		t.Fatalf("q8 logits cosine vs f32 = %.5f, want >= 0.999", cos)
	}

	q4Cache, _ := q4Model.NewKVCache(KVCacheModeDense, 0, 64)
	q4Logits, err := q4Model.Prefill(prompt, q4Cache)
	if err != nil {
		t.Fatalf("q4 prefill: %v", err)
	}
	if cos := cosineSimF32(q4Logits, refLogits); cos < 0.94 {
		t.Fatalf("q4 logits cosine vs f32 = %.5f, want >= 0.94", cos)
	}

	// TurboQuant KV cache (q8 and q4) decoding parity against dense KV cache on the f32 model.
	tq8Cache, err := f32Model.NewKVCache(KVCacheModeTurboQuant, 8, 64)
	if err != nil {
		t.Fatalf("NewKVCache tq8: %v", err)
	}
	tq8Logits, err := f32Model.Prefill(prompt, tq8Cache)
	if err != nil {
		t.Fatalf("tq8 prefill: %v", err)
	}
	if cos := cosineSimF32(tq8Logits, refLogits); cos < 0.998 {
		t.Fatalf("TurboQuant-q8 KV logits cosine = %.5f, want >= 0.998", cos)
	}

	tq4Cache, err := f32Model.NewKVCache(KVCacheModeTurboQuant, 4, 64)
	if err != nil {
		t.Fatalf("NewKVCache tq4: %v", err)
	}
	tq4Logits, err := f32Model.Prefill(prompt, tq4Cache)
	if err != nil {
		t.Fatalf("tq4 prefill: %v", err)
	}
	if cos := cosineSimF32(tq4Logits, refLogits); cos < 0.97 {
		t.Fatalf("TurboQuant-q4 KV logits cosine = %.5f, want >= 0.97", cos)
	}
}

type mockASTStopHook struct {
	stopAfterStep int
}

func (h *mockASTStopHook) Observe(tokens []int32, _ string) ASTDecodeDecision {
	if len(tokens) >= h.stopAfterStep {
		return ASTDecodeDecision{
			Stop:        true,
			Reason:      "ast_complete",
			SyntaxValid: true,
			Score:       1.0,
		}
	}
	return ASTDecodeDecision{SyntaxValid: false, Score: 0.5}
}

func TestDecoderModel_GenerateSamplingEOSAndASTHook(t *testing.T) {
	eosID := int32(2)
	cfg := DecoderConfig{
		ModelType:             "llama",
		VocabSize:             32,
		HiddenSize:            32,
		IntermediateSize:      64,
		NumHiddenLayers:       1,
		NumAttentionHeads:     4,
		NumKeyValueHeads:      2,
		HeadDim:               8,
		MaxPositionEmbeddings: 64,
		EOSTokenID:            &eosID,
	}
	model := buildSyntheticDecoderModel(t, cfg, 555, WeightFormatF32)

	// Greedy determinism
	res1, err := model.Generate([]int32{1, 4, 7}, GenerateOptions{MaxNewTokens: 8, Temperature: 0})
	if err != nil {
		t.Fatalf("Generate greedy 1: %v", err)
	}
	res2, err := model.Generate([]int32{1, 4, 7}, GenerateOptions{MaxNewTokens: 8, Temperature: 0})
	if err != nil {
		t.Fatalf("Generate greedy 2: %v", err)
	}
	if len(res1.GeneratedTokens) == 0 {
		t.Fatalf("expected generated tokens")
	}
	for i := range res1.GeneratedTokens {
		if res1.GeneratedTokens[i] != res2.GeneratedTokens[i] {
			t.Fatalf("greedy generation not deterministic at step %d", i)
		}
	}

	// Temperature + TopK + TopP sampling
	resSample, err := model.Generate([]int32{1, 4, 7}, GenerateOptions{
		MaxNewTokens:   6,
		Temperature:    0.8,
		TopK:           8,
		TopP:           0.9,
		Seed:           42,
		KVCacheMode:    KVCacheModeTurboQuant,
		TurboQuantBits: 4,
	})
	if err != nil {
		t.Fatalf("Generate sampled: %v", err)
	}
	if len(resSample.GeneratedTokens) == 0 || resSample.KVCompression <= 1.0 {
		t.Fatalf("expected sampled tokens and KV compression > 1, got len=%d ratio=%.2f",
			len(resSample.GeneratedTokens), resSample.KVCompression)
	}

	// AST hook stop
	resHook, err := model.Generate([]int32{1, 4, 7}, GenerateOptions{
		MaxNewTokens: 10,
		StopTokenIDs: []int32{999}, // disable eos stop
		ASTHook:      &mockASTStopHook{stopAfterStep: 3},
	})
	if err != nil {
		t.Fatalf("Generate ASTHook: %v", err)
	}
	if len(resHook.GeneratedTokens) != 3 || resHook.StopReason != "ast_complete" {
		t.Fatalf("ASTHook stop failed: tokens=%v reason=%q", resHook.GeneratedTokens, resHook.StopReason)
	}
}

func TestDecoderModel_LoopedSWAAndSoftcapParity(t *testing.T) {
	cfg := DecoderConfig{
		ModelType:             "qwen3",
		VocabSize:             48,
		HiddenSize:            64,
		IntermediateSize:      128,
		NumHiddenLayers:       4,
		NumAttentionHeads:     4,
		NumKeyValueHeads:      2,
		HeadDim:               16,
		MaxPositionEmbeddings: 64,
		RMSNormEps:            1e-6,
		RopeTheta:             1000000,
		UseQKNorm:             true,
		UseQKVBiases:          true,
		LoopStart:             1,
		LoopEnd:               3,
		LoopPasses:            3, // logical = 1 + 2*3 + 1 = 8
		SlidingWindowSize:     3,
		GlobalLayerStride:     4, // logical 3 and 7 are global, others use window=3
		FinalLogitSoftcap:     15.0,
	}
	if got := cfg.LogicalLayers(); got != 8 {
		t.Fatalf("LogicalLayers() = %d, want 8", got)
	}
	wantPhys := []int{0, 1, 2, 1, 2, 1, 2, 3}
	for l, want := range wantPhys {
		if got := cfg.LogicalPhysicalLayer(l); got != want {
			t.Fatalf("LogicalPhysicalLayer(%d) = %d, want %d", l, got, want)
		}
		wantWin := 3
		if (l+1)%4 == 0 {
			wantWin = 0
		}
		if gotWin := cfg.WindowForLayer(l); gotWin != wantWin {
			t.Fatalf("WindowForLayer(%d) = %d, want %d", l, gotWin, wantWin)
		}
	}

	model := buildSyntheticDecoderModel(t, cfg, 2027, WeightFormatF32)
	// Boost LMHead scale so pre-softcap logits exceed cap=15 and verify softcap bounds output.
	for i := range model.LMHead.F32 {
		model.LMHead.F32[i] *= 50.0
	}

	tokens := []int32{2, 9, 14, 21, 5, 31, 12}
	cachePrefill, err := model.NewKVCache(KVCacheModeDense, 0, 64)
	if err != nil {
		t.Fatalf("NewKVCache prefill: %v", err)
	}
	if cachePrefill.NumLayers() != 8 {
		t.Fatalf("cache.NumLayers() = %d, want 8", cachePrefill.NumLayers())
	}
	logitsPrefill, err := model.Prefill(tokens, cachePrefill)
	if err != nil {
		t.Fatalf("Prefill: %v", err)
	}

	for i, v := range logitsPrefill {
		if math.Abs(float64(v)) >= cfg.FinalLogitSoftcap+1e-4 {
			t.Fatalf("logit[%d] = %v exceeds softcap %v", i, v, cfg.FinalLogitSoftcap)
		}
	}

	cacheStep, err := model.NewKVCache(KVCacheModeDense, 0, 64)
	if err != nil {
		t.Fatalf("NewKVCache step: %v", err)
	}
	var logitsStep []float32
	for _, tok := range tokens {
		logitsStep, err = model.DecodeStep(tok, cacheStep)
		if err != nil {
			t.Fatalf("DecodeStep(%d): %v", tok, err)
		}
	}
	if diff := maxAbsDiffF32(logitsPrefill, logitsStep); diff >= 1e-5 {
		t.Fatalf("looped+SWA prefill vs step max_abs_diff = %g, want < 1e-5", diff)
	}

	nextPrefill, err := model.DecodeStep(19, cachePrefill)
	if err != nil {
		t.Fatalf("followUp prefill: %v", err)
	}
	nextStep, err := model.DecodeStep(19, cacheStep)
	if err != nil {
		t.Fatalf("followUp step: %v", err)
	}
	if diff := maxAbsDiffF32(nextPrefill, nextStep); diff >= 1e-5 {
		t.Fatalf("looped+SWA followUp max_abs_diff = %g, want < 1e-5", diff)
	}

	// Verify pure-SWA model ignores prefix tokens older than SlidingWindowSize.
	swaOnlyCfg := cfg
	swaOnlyCfg.GlobalLayerStride = 0
	swaOnlyCfg.LoopStart = 0
	swaOnlyCfg.LoopEnd = 0
	swaOnlyCfg.LoopPasses = 1
	swaOnlyCfg.NumHiddenLayers = 1
	swaOnlyCfg.SlidingWindowSize = 2
	swaModel := buildSyntheticDecoderModel(t, swaOnlyCfg, 3030, WeightFormatF32)

	cA, _ := swaModel.NewKVCache(KVCacheModeDense, 0, 16)
	cB, _ := swaModel.NewKVCache(KVCacheModeDense, 0, 16)
	// First token differs (1 vs 17), last 2 tokens are identical (4, 8), window=2:
	// At token 1 (pos 1): window=2 sees [pos0, pos1], so pos1 residual/V differs at pos1 -> cache[1] differs.
	// Wait: with 1 layer, at pos 2 (last token), window=2 attends ONLY over [pos1, pos2] (where pos1 used pos0).
	// Wait: at pos 1, pos 1 attended to pos 0, so K/V at pos 1 is unchanged in layer 0 (because K/V at pos 1 only depends on token 1!),
	// so at pos 2 in a 1-layer model, K/V at pos 1 and pos 2 are IDENTICAL regardless of token 0!
	lA, err := swaModel.Prefill([]int32{1, 4, 8}, cA)
	if err != nil {
		t.Fatalf("swaModel prefill A: %v", err)
	}
	lB, err := swaModel.Prefill([]int32{17, 4, 8}, cB)
	if err != nil {
		t.Fatalf("swaModel prefill B: %v", err)
	}
	if diff := maxAbsDiffF32(lA, lB); diff >= 1e-6 {
		t.Fatalf("1-layer SWA(w=2) should ignore pos 0 at pos 2, got diff = %g", diff)
	}
}

type mockASTScorerHook struct {
	brokenSubstr string
	validBonus   float64
	calls        int
	lastCandLen  int
}

func (h *mockASTScorerHook) Observe(_ []int32, _ string) ASTDecodeDecision {
	return ASTDecodeDecision{SyntaxValid: true, Score: 1.0}
}

func (h *mockASTScorerHook) ScoreCandidates(_ string, candidateTexts []string) []float64 {
	h.calls++
	h.lastCandLen = len(candidateTexts)
	scores := make([]float64, len(candidateTexts))
	for i, text := range candidateTexts {
		if h.brokenSubstr != "" && containsSubstr(text, h.brokenSubstr) {
			scores[i] = 0.0
		} else {
			scores[i] = h.validBonus
		}
	}
	return scores
}

func containsSubstr(s, sub string) bool {
	for i := 0; i+len(sub) <= len(s); i++ {
		if s[i:i+len(sub)] == sub {
			return true
		}
	}
	return false
}

func TestDecoderModel_ASTCandidateScorerLookahead(t *testing.T) {
	rawTok := buildTestByteLevelTokenizerJSON(t, false)
	tok, err := LoadHFBPETokenizerFromBytes(rawTok)
	if err != nil {
		t.Fatalf("LoadHFBPETokenizerFromBytes: %v", err)
	}
	badID, ok := tok.TokenID("{")
	if !ok {
		t.Fatalf("expected '{' token in test vocab")
	}
	goodID, ok := tok.TokenID("}")
	if !ok {
		t.Fatalf("expected '}' token in test vocab")
	}

	cfg := DecoderConfig{
		ModelType:             "qwen2",
		VocabSize:             tok.VocabSize(),
		HiddenSize:            32,
		IntermediateSize:      64,
		NumHiddenLayers:       1,
		NumAttentionHeads:     4,
		NumKeyValueHeads:      2,
		HeadDim:               8,
		MaxPositionEmbeddings: 64,
	}
	model := buildSyntheticDecoderModel(t, cfg, 4242, WeightFormatF32)
	model.Tokenizer = tok
	for i := range model.Norm {
		model.Norm[i] = 1.0
	}
	for i := range model.EmbedTokens.F32 {
		model.EmbedTokens.F32[i] = 1.0
	}
	// Make '{' highest raw logit and '}' second highest raw logit.
	for c := 0; c < model.LMHead.Cols; c++ {
		model.LMHead.F32[int(badID)*model.LMHead.Cols+c] = 100.0
		model.LMHead.F32[int(goodID)*model.LMHead.Cols+c] = 95.0
	}

	prompt := tok.Encode("func f() { return 1 ")

	// Without lookahead (ASTLookaheadTopK <= 1): raw top-1 '{' is selected.
	resNoLook, err := model.Generate(prompt, GenerateOptions{
		MaxNewTokens:     1,
		Temperature:      0,
		Tokenizer:        tok,
		ASTHook:          &mockASTScorerHook{brokenSubstr: "{", validBonus: 1.0},
		ASTLookaheadTopK: 1,
	})
	if err != nil {
		t.Fatalf("Generate no lookahead: %v", err)
	}
	if resNoLook.GeneratedText != "{" {
		t.Fatalf("without lookahead got %q, want \"{\"", resNoLook.GeneratedText)
	}

	// With lookahead (ASTLookaheadTopK = 4): '{' scores 0, '}' scores 1.0 -> '}' wins.
	hook := &mockASTScorerHook{brokenSubstr: "{", validBonus: 1.0}
	resLook, err := model.Generate(prompt, GenerateOptions{
		MaxNewTokens:     1,
		Temperature:      0,
		Tokenizer:        tok,
		ASTHook:          hook,
		ASTLookaheadTopK: 4,
	})
	if err != nil {
		t.Fatalf("Generate with lookahead: %v", err)
	}
	if resLook.GeneratedText != "}" {
		t.Fatalf("with lookahead got %q, want \"}\"", resLook.GeneratedText)
	}
	if hook.calls != 1 || hook.lastCandLen != 4 {
		t.Fatalf("unexpected scorer calls=%d candLen=%d", hook.calls, hook.lastCandLen)
	}

	// When all top-K candidates break syntax (score==0), raw top-1 '{' is still preserved.
	hookAllBad := &mockASTScorerHook{brokenSubstr: "", validBonus: 0.0}
	resAllBad, err := model.Generate(prompt, GenerateOptions{
		MaxNewTokens:     1,
		Temperature:      0,
		Tokenizer:        tok,
		ASTHook:          hookAllBad,
		ASTLookaheadTopK: 4,
	})
	if err != nil {
		t.Fatalf("Generate all broken: %v", err)
	}
	if resAllBad.GeneratedText != "{" {
		t.Fatalf("when all candidates break syntax got %q, want \"{\"", resAllBad.GeneratedText)
	}

	// Also verify integration with real gotreesitter ASTGuidedDecoder implementing ASTCandidateScorer.
	realHook, err := NewASTGuidedDecoder(ASTGuidedDecoderConfig{
		Language: "go",
		Prefix:   "package main\n\nfunc f() int {\n\treturn 1\n",
		Suffix:   "",
	})
	if err != nil {
		t.Fatalf("NewASTGuidedDecoder: %v", err)
	}
	defer realHook.Close()
	if _, ok := ASTDecodeHook(realHook).(ASTCandidateScorer); !ok {
		t.Fatalf("*ASTGuidedDecoder must implement ASTCandidateScorer")
	}
	resReal, err := model.Generate(tok.Encode("package main\n\nfunc f() int {\n\treturn 1\n"), GenerateOptions{
		MaxNewTokens:     4,
		Temperature:      0,
		Tokenizer:        tok,
		ASTHook:          realHook,
		ASTLookaheadTopK: 4,
	})
	if err != nil {
		t.Fatalf("Generate with real ASTGuidedDecoder lookahead: %v", err)
	}
	if resReal.GeneratedText != "}" || resReal.StopReason != "ast_block_complete" {
		t.Fatalf("real AST lookahead got text=%q reason=%q, want text=\"}\" reason=ast_block_complete",
			resReal.GeneratedText, resReal.StopReason)
	}
}
