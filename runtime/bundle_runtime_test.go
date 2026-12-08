package eosruntime

import (
	"context"
	"encoding/json"
	"math"
	"math/rand"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func buildTestLoopedModelWeights(t *testing.T, seed int64, tieEmbeddings bool, biasTokenID int32) ([]byte, *HFBPETokenizer, DecoderConfig, map[string][]float32) {
	t.Helper()

	tokJSON, tok, err := TrainByteBPETokenizer(ByteBPETrainConfig{
		Texts: []string{
			"package main\nfunc add(a, b int) int { return a + b }\n",
			"func sub(a, b int) int { return a - b }\n",
			"// sum helper function for adding values\n",
		},
		VocabSize:     320,
		MinFreq:       1,
		SpecialTokens: DefaultCodeSpecialTokens(),
		Workers:       2,
	})
	if err != nil {
		t.Fatalf("TrainByteBPETokenizer: %v", err)
	}
	eosID, _ := tok.EOSTokenID()
	cfg := DecoderConfig{
		ModelType:             "eos_loop",
		VocabSize:             tok.VocabSize(),
		HiddenSize:            64,
		IntermediateSize:      128,
		NumHiddenLayers:       4,
		NumAttentionHeads:     4,
		NumKeyValueHeads:      2,
		HeadDim:               16,
		MaxPositionEmbeddings: 256,
		RMSNormEps:            1e-6,
		RopeTheta:             1e6,
		TieWordEmbeddings:     tieEmbeddings,
		UseQKNorm:             true,
		LoopStart:             1,
		LoopEnd:               3,
		LoopPasses:            2,
		SlidingWindowSize:     32,
		GlobalLayerStride:     2,
		FinalLogitSoftcap:     30.0,
		EOSTokenID:            &eosID,
		EOSTokenIDs:           []int32{eosID},
	}

	rng := rand.New(rand.NewSource(seed))
	randF32 := func(n int, std float64) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(rng.NormFloat64() * std)
		}
		return out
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
	embed := randF32(cfg.VocabSize*cfg.HiddenSize, 0.08)
	finalNorm := ones(cfg.HiddenSize)

	weights := map[string][]float32{
		"tok_embed":    embed,
		"final_norm_w": finalNorm,
	}
	if tieEmbeddings {
		weights["lm_head"] = embed
	} else {
		lmHead := randF32(cfg.VocabSize*cfg.HiddenSize, 0.02)
		if biasTokenID >= 0 && int(biasTokenID) < cfg.VocabSize {
			// Make finalNorm positive on dim 0 and embed positive on dim 0,
			// with lm_head[biasTokenID, 0] strongly positive so greedy decode deterministically picks biasTokenID.
			for v := 0; v < cfg.VocabSize; v++ {
				embed[v*cfg.HiddenSize] = 2.0
				lmHead[v*cfg.HiddenSize] = -0.5
			}
			lmHead[int(biasTokenID)*cfg.HiddenSize] = 4.0
		}
		weights["lm_head"] = lmHead
	}

	for l := 0; l < cfg.NumHiddenLayers; l++ {
		p := "layer." + string(rune('0'+l)) + "."
		weights[p+"norm1_w"] = ones(cfg.HiddenSize)
		weights[p+"norm2_w"] = ones(cfg.HiddenSize)
		weights[p+"q_norm"] = ones(cfg.HeadDim)
		weights[p+"k_norm"] = ones(cfg.HeadDim)
		weights[p+"wq"] = randF32(qDim*cfg.HiddenSize, 0.05)
		weights[p+"wk"] = randF32(kvDim*cfg.HiddenSize, 0.05)
		weights[p+"wv"] = randF32(kvDim*cfg.HiddenSize, 0.05)
		weights[p+"wo"] = randF32(cfg.HiddenSize*qDim, 0.05)
		weights[p+"wgate_up"] = randF32(2*cfg.IntermediateSize*cfg.HiddenSize, 0.05)
		weights[p+"wdown"] = randF32(cfg.HiddenSize*cfg.IntermediateSize, 0.05)
	}

	return tokJSON, tok, cfg, weights
}

func bundleCosineSimF32(a, b []float32) float64 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}
	var dot, na, nb float64
	for i := range a {
		x, y := float64(a[i]), float64(b[i])
		dot += x * y
		na += x * x
		nb += y * y
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

func TestRequantizePretrainedLM_F32ToQ8ToQ4Roundtrip(t *testing.T) {
	tmp := t.TempDir()
	tokJSON, _, cfg, weights := buildTestLoopedModelWeights(t, 101, true, -1)

	f32Path := filepath.Join(tmp, "loop-f32.mll")
	q8Path := filepath.Join(tmp, "loop-q8.mll")
	q4Path := filepath.Join(tmp, "loop-q4.mll")

	if _, err := ExportDecoderModelToMLL(ExportDecoderMLLOptions{
		OutPath:       f32Path,
		ModelName:     "loop-requant-test",
		Config:        cfg,
		Weights:       weights,
		TokenizerJSON: tokJSON,
		WeightFormat:  WeightFormatF32,
		GroupSize:     64,
	}); err != nil {
		t.Fatalf("ExportDecoderModelToMLL f32: %v", err)
	}

	repQ8, err := RequantizePretrainedLM(RequantizePretrainedLMOptions{
		InPath:       f32Path,
		OutPath:      q8Path,
		WeightFormat: WeightFormatQ8,
		GroupSize:    64,
	})
	if err != nil {
		t.Fatalf("RequantizePretrainedLM F32->Q8: %v", err)
	}
	if repQ8.SourceFormat != WeightFormatF32 || repQ8.TargetFormat != WeightFormatQ8 {
		t.Fatalf("unexpected Q8 formats: src=%s dst=%s", repQ8.SourceFormat, repQ8.TargetFormat)
	}
	if repQ8.OutputBytes >= repQ8.SourceBytes {
		t.Fatalf("expected Q8 (%d B) < F32 (%d B)", repQ8.OutputBytes, repQ8.SourceBytes)
	}

	repQ4, err := RequantizePretrainedLM(RequantizePretrainedLMOptions{
		InPath:       q8Path,
		OutPath:      q4Path,
		WeightFormat: WeightFormatQ4,
		GroupSize:    32,
	})
	if err != nil {
		t.Fatalf("RequantizePretrainedLM Q8->Q4: %v", err)
	}
	if repQ4.SourceFormat != WeightFormatQ8 || repQ4.TargetFormat != WeightFormatQ4 || repQ4.TargetGroupSize != 32 {
		t.Fatalf("unexpected Q4 report: %+v", repQ4)
	}
	if repQ4.OutputBytes >= repQ4.SourceBytes {
		t.Fatalf("expected Q4 (%d B) < Q8 (%d B)", repQ4.OutputBytes, repQ4.SourceBytes)
	}
	totalShrink := float64(repQ8.SourceBytes) / float64(repQ4.OutputBytes)
	if totalShrink < 2.5 {
		t.Fatalf("expected substantial F32->Q4 size shrink >= 2.5x, got %.2fx (f32=%d, q8=%d, q4=%d)",
			totalShrink, repQ8.SourceBytes, repQ8.OutputBytes, repQ4.OutputBytes)
	}

	pkgF32, err := LoadPretrainedLMPackage(f32Path)
	if err != nil {
		t.Fatalf("LoadPretrainedLMPackage f32: %v", err)
	}
	defer pkgF32.Model.Close()

	pkgQ8, err := LoadPretrainedLMPackage(q8Path)
	if err != nil {
		t.Fatalf("LoadPretrainedLMPackage q8: %v", err)
	}
	defer pkgQ8.Model.Close()

	pkgQ4, err := LoadPretrainedLMPackage(q4Path)
	if err != nil {
		t.Fatalf("LoadPretrainedLMPackage q4: %v", err)
	}
	defer pkgQ4.Model.Close()

	for name, p := range map[string]*PretrainedLMPackage{"q8": pkgQ8, "q4": pkgQ4} {
		if !p.Config.UseQKNorm {
			t.Fatalf("%s lost UseQKNorm", name)
		}
		if p.Config.FinalLogitSoftcap != cfg.FinalLogitSoftcap {
			t.Fatalf("%s FinalLogitSoftcap = %v, want %v", name, p.Config.FinalLogitSoftcap, cfg.FinalLogitSoftcap)
		}
		if p.Config.LoopPasses != cfg.LoopPasses || p.Config.LoopStart != cfg.LoopStart || p.Config.LoopEnd != cfg.LoopEnd {
			t.Fatalf("%s lost loop params: %+v", name, p.Config)
		}
		if p.Config.SlidingWindowSize != cfg.SlidingWindowSize || p.Config.GlobalLayerStride != cfg.GlobalLayerStride {
			t.Fatalf("%s lost SWA params: %+v", name, p.Config)
		}
		if DecoderConfigGeometryHash(p.Config) != DecoderConfigGeometryHash(cfg) {
			t.Fatalf("%s geometry hash mismatch", name)
		}
	}

	prompt := pkgF32.Tokenizer.Encode("package main\nfunc add(a, b int) int { return a + b }\n")
	if len(prompt) == 0 {
		t.Fatalf("encoded prompt is empty")
	}

	runLogits := func(m *DecoderModel) []float32 {
		kv, err := m.NewKVCache(KVCacheModeDense, 0, len(prompt)+4)
		if err != nil {
			t.Fatalf("NewKVCache: %v", err)
		}
		defer kv.Close()
		logits, err := m.Prefill(prompt, kv)
		if err != nil {
			t.Fatalf("Prefill: %v", err)
		}
		for i, v := range logits {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("non-finite logit[%d] = %v", i, v)
			}
		}
		return logits
	}

	logitsF32 := runLogits(pkgF32.Model)
	logitsQ8 := runLogits(pkgQ8.Model)
	logitsQ4 := runLogits(pkgQ4.Model)

	cosQ8 := bundleCosineSimF32(logitsF32, logitsQ8)
	cosQ4 := bundleCosineSimF32(logitsF32, logitsQ4)
	t.Logf("F32(%dB) -> Q8(%dB, cos=%.5f) -> Q4(%dB, cos=%.5f, shrink=%.2fx)",
		repQ8.SourceBytes, repQ8.OutputBytes, cosQ8, repQ4.OutputBytes, cosQ4, totalShrink)

	if cosQ8 < 0.99 {
		t.Fatalf("expected F32 vs Q8 logit cosine >= 0.99, got %.5f", cosQ8)
	}
	if cosQ4 < 0.85 {
		t.Fatalf("expected F32 vs Q4 logit cosine >= 0.85, got %.5f", cosQ4)
	}
}

func TestBenchmarkConsumerBundle_LiveSmoke(t *testing.T) {
	tmp := t.TempDir()
	tokJSON, _, cfg, weights := buildTestLoopedModelWeights(t, 202, true, -1)

	baseMLL := filepath.Join(tmp, "tiny-loop-q4.mll")
	if _, err := ExportDecoderModelToMLL(ExportDecoderMLLOptions{
		OutPath:       baseMLL,
		ModelName:     "tiny-loop-q4",
		Config:        cfg,
		Weights:       weights,
		TokenizerJSON: tokJSON,
		WeightFormat:  WeightFormatQ4,
		GroupSize:     64,
	}); err != nil {
		t.Fatalf("ExportDecoderModelToMLL: %v", err)
	}

	bundleDir := filepath.Join(tmp, "bundle-edge")
	if _, err := PackConsumerBundle(PackConsumerBundleOptions{
		ProfileName:   "edge-cpu-512mb",
		BaseModelPath: baseMLL,
		OutDir:        bundleDir,
	}); err != nil {
		t.Fatalf("PackConsumerBundle: %v", err)
	}

	rep, err := BenchmarkConsumerBundle(BenchmarkConsumerBundleOptions{
		BundlePath:   bundleDir,
		PromptTokens: 48,
		GenTokens:    16,
		HostOnly:     true,
	})
	if err != nil {
		t.Fatalf("BenchmarkConsumerBundle: %v", err)
	}
	t.Logf("Bench report: load=%.2fms prefill=%.1f tok/s decode=%.1f tok/s kv_live=%dB kv_comp=%.2fx heap=%.2fMiB budget_pass=%v",
		rep.LoadMs, rep.PrefillTokPerSec, rep.DecodeTokPerSec, rep.KVLiveBytes, rep.KVCompressionRatio, rep.MemAllocMiB, rep.BudgetPassed)

	if rep.Status != "ok" || !rep.Verified {
		t.Fatalf("unexpected bench status/verified: %+v", rep)
	}
	if rep.PrefillTokPerSec <= 0 || rep.DecodeTokPerSec <= 0 {
		t.Fatalf("expected positive throughput, got prefill=%.2f decode=%.2f", rep.PrefillTokPerSec, rep.DecodeTokPerSec)
	}
	if rep.KVMode != KVCacheModeTurboQuant || rep.KVLiveBytes == 0 {
		t.Fatalf("expected live TurboQuant KV cache bytes > 0, got mode=%s bytes=%d", rep.KVMode, rep.KVLiveBytes)
	}
	if rep.KVCompressionRatio <= 1.0 {
		t.Fatalf("expected KV compression ratio > 1.0, got %.2f (live=%d dense=%d)",
			rep.KVCompressionRatio, rep.KVLiveBytes, rep.KVDenseEquivBytes)
	}
	if !rep.BudgetPassed {
		t.Fatalf("expected BudgetPassed == true, got false (warnings=%v)", rep.Warnings)
	}

	// Verify fail-closed behavior if the bundled model file is tampered with.
	if err := os.WriteFile(filepath.Join(bundleDir, "model", "tiny-loop-q4.mll"), []byte("tampered"), 0o644); err != nil {
		t.Fatalf("tamper model: %v", err)
	}
	if _, err := BenchmarkConsumerBundle(BenchmarkConsumerBundleOptions{
		BundlePath: bundleDir,
		HostOnly:   true,
	}); err == nil {
		t.Fatalf("expected BenchmarkConsumerBundle to fail on tampered bundle")
	}
}

func TestEscalatingDelegateEngine_LocalFastPathAndHTTPEscalation(t *testing.T) {
	tmp := t.TempDir()

	// Train tokenizer first so we can choose a clean single identifier token ID for deterministic valid Go AST.
	_, baseTok, _, _ := buildTestLoopedModelWeights(t, 303, false, -1)
	sumTokens := baseTok.Encode("sum")
	if len(sumTokens) == 0 {
		t.Fatalf("failed to encode deterministic Go token")
	}
	biasTokID := sumTokens[0]

	tokJSON, _, cfg, weights := buildTestLoopedModelWeights(t, 303, false, biasTokID)
	baseMLL := filepath.Join(tmp, "local-surgical-q4.mll")
	if _, err := ExportDecoderModelToMLL(ExportDecoderMLLOptions{
		OutPath:       baseMLL,
		ModelName:     "local-surgical-q4",
		Config:        cfg,
		Weights:       weights,
		TokenizerJSON: tokJSON,
		WeightFormat:  WeightFormatQ4,
		GroupSize:     64,
	}); err != nil {
		t.Fatalf("ExportDecoderModelToMLL: %v", err)
	}

	var httpHits atomic.Int32
	var sawAuthHeader atomic.Bool
	var sawFailureReason atomic.Bool

	mockServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		httpHits.Add(1)
		if r.URL.Path != "/v1/chat/completions" {
			http.Error(w, "unexpected path "+r.URL.Path, http.StatusNotFound)
			return
		}
		if r.Header.Get("Authorization") == "Bearer test-secret-key" {
			sawAuthHeader.Store(true)
		}
		var reqBody openAIChatRequest
		if err := json.NewDecoder(r.Body).Decode(&reqBody); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		for _, m := range reqBody.Messages {
			if strings.Contains(m.Content, "Local verifier failure:") {
				sawFailureReason.Store(true)
			}
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id": "chatcmpl-mock-1",
			"choices": []map[string]any{
				{
					"index": 0,
					"message": map[string]any{
						"role":    "assistant",
						"content": "```go\nreturn a + b\n```",
					},
				},
			},
		})
	}))
	defer mockServer.Close()

	bundleDir := filepath.Join(tmp, "escalating-bundle")
	if _, err := PackConsumerBundle(PackConsumerBundleOptions{
		ProfileName:   "edge-cpu-512mb",
		BaseModelPath: baseMLL,
		OutDir:        bundleDir,
		Escalation: &BundleEscalationSpec{
			Kind:          "openai-upstream",
			ModelRef:      "mock-frontier-coder",
			Endpoint:      mockServer.URL,
			TriggerPolicy: "on_verifier_fail",
		},
	}); err != nil {
		t.Fatalf("PackConsumerBundle: %v", err)
	}

	ctx := context.Background()
	eng, err := OpenEscalatingDelegateEngine(ctx, bundleDir, EscalatingDelegateOptions{
		OpenBundleDelegateOptions: OpenBundleDelegateOptions{
			HostOnly: true,
		},
		EscalationTimeout: 5 * time.Second,
		APIKey:            "test-secret-key",
	})
	if err != nil {
		t.Fatalf("OpenEscalatingDelegateEngine: %v", err)
	}
	defer eng.Close()

	// 1. Local fast path: valid Go comment completion passes AST + verifier with ZERO HTTP calls.
	t.Run("local_fast_path", func(t *testing.T) {
		res, err := eng.Delegate(ctx, DelegateRequest{
			Task:          "Add brief inline comment",
			Language:      "go",
			Prefix:        "package main\nfunc add(a, b int) int {\n\t// ",
			Suffix:        "\n\treturn a + b\n}\n",
			Candidates:    1,
			MaxNewTokens:  4,
			ASTLookaheadK: 2,
		})
		if err != nil {
			t.Fatalf("Delegate local fast path: %v", err)
		}
		if res.Tier != "local" || res.Escalated {
			t.Fatalf("expected Tier=local Escalated=false, got tier=%q escalated=%v local=%+v",
				res.Tier, res.Escalated, res.LocalResult)
		}
		if res.LocalResult.Status != "verified" || !res.LocalResult.ASTValid || !res.LocalResult.VerifierPassed {
			t.Fatalf("expected verified local result, got %+v", res.LocalResult)
		}
		if got := httpHits.Load(); got != 0 {
			t.Fatalf("expected 0 HTTP escalation calls on local fast path, got %d", got)
		}
	})

	// 2. HTTP escalation path: when local verifier fails, automatically escalates to mock OpenAI server.
	t.Run("http_escalation_on_verifier_fail", func(t *testing.T) {
		res, err := eng.Delegate(ctx, DelegateRequest{
			Task:          "Implement add return statement",
			Language:      "go",
			Prefix:        "package main\nfunc add(a, b int) int {\n\t// ",
			Suffix:        "\n\treturn a + b\n}\n",
			Candidates:    1,
			MaxNewTokens:  4,
			ASTLookaheadK: 2,
			VerifyCommand: "false",
		})
		if err != nil {
			t.Fatalf("Delegate HTTP escalation: %v", err)
		}
		if got := httpHits.Load(); got != 1 {
			t.Fatalf("expected 1 HTTP escalation call, got %d", got)
		}
		if res.Tier != "openai-upstream" || !res.Escalated {
			t.Fatalf("expected Tier=openai-upstream Escalated=true, got tier=%q escalated=%v", res.Tier, res.Escalated)
		}
		if res.LocalResult.Status != "escalate" || res.LocalResult.VerifierPassed {
			t.Fatalf("expected failed local verification prior to escalation, got %+v", res.LocalResult)
		}
		if strings.TrimSpace(res.Patch) != "return a + b" {
			t.Fatalf("expected fence-stripped escalated patch %q, got %q", "return a + b", res.Patch)
		}
		if res.EscalationOutput == "" || res.EscalationLatencyMs < 0 {
			t.Fatalf("expected populated escalation output and latency, got %+v", res)
		}
		if !sawAuthHeader.Load() {
			t.Fatalf("expected Bearer auth header on escalation HTTP request")
		}
		if !sawFailureReason.Load() {
			t.Fatalf("expected local verifier failure diagnostics in escalation prompt")
		}
	})

	// 3. Local-MLL fallback tier: lazily loads a second local .mll when local verification fails.
	t.Run("local_mll_escalation", func(t *testing.T) {
		localEng, err := NewEscalatingDelegateEngine(eng.LocalEngine(), eng.Bundle(), EscalatingDelegateOptions{
			OpenBundleDelegateOptions: OpenBundleDelegateOptions{HostOnly: true},
			EscalationOverride: &BundleEscalationSpec{
				Kind:          "local-mll",
				ModelRef:      baseMLL,
				TriggerPolicy: "on_verifier_fail",
			},
		})
		if err != nil {
			t.Fatalf("NewEscalatingDelegateEngine local-mll: %v", err)
		}
		defer localEng.Close()

		res, err := localEng.Delegate(ctx, DelegateRequest{
			Task:          "Fallback local-mll completion",
			Language:      "go",
			Prefix:        "package main\nfunc add(a, b int) int {\n\t// ",
			Suffix:        "\n\treturn a + b\n}\n",
			Candidates:    1,
			MaxNewTokens:  4,
			ASTLookaheadK: 2,
			VerifyCommand: "false",
		})
		if err != nil {
			t.Fatalf("Delegate local-mll escalation: %v", err)
		}
		if res.Tier != "local-mll" || !res.Escalated {
			t.Fatalf("expected Tier=local-mll Escalated=true, got tier=%q escalated=%v", res.Tier, res.Escalated)
		}
		if res.EscalationOutput == "" {
			t.Fatalf("expected non-empty local-mll escalation output")
		}
	})
}
