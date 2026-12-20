package qwen3tts

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"math"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	eosruntime "m31labs.dev/eos/runtime"
)

// mockTokenizer mimics Qwen3's added-token chat template:
// "<|im_start|>" -> 1, "assistant" -> 2, "user" -> 3, "\n" -> 4, "<|im_end|>" -> 5,
// ordinary chars -> 10 + byte%40.
type mockTokenizer struct{}

func (mockTokenizer) Encode(text string) []int32 {
	var ids []int32
	for len(text) > 0 {
		switch {
		case strings.HasPrefix(text, "<|im_start|>"):
			ids = append(ids, 1)
			text = text[len("<|im_start|>"):]
		case strings.HasPrefix(text, "<|im_end|>"):
			ids = append(ids, 5)
			text = text[len("<|im_end|>"):]
		case strings.HasPrefix(text, "assistant"):
			ids = append(ids, 2)
			text = text[len("assistant"):]
		case strings.HasPrefix(text, "user"):
			ids = append(ids, 3)
			text = text[len("user"):]
		case text[0] == '\n':
			ids = append(ids, 4)
			text = text[1:]
		default:
			ids = append(ids, 10+int32(text[0])%40)
			text = text[1:]
		}
	}
	return ids
}

func makeSyntheticFixture(t *testing.T, talkerH, cpH, numGroups, cbSize int, modelType, modelSize string) (*Config, *ModelWeights) {
	t.Helper()
	rng := rand.New(rand.NewPCG(12345, 67890))
	randF32 := func(n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32((rng.Float64()*2 - 1) * float64(scale))
		}
		return out
	}
	ones := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = 1
		}
		return out
	}

	talkerInter := talkerH * 2
	cpInter := cpH * 2
	headDim := 8
	qHeads := 2
	kvHeads := 1
	textH := 16
	textVocab := 128
	codecVocab := 64

	cfg := &Config{
		ModelType:      "qwen3_tts",
		TTSModelType:   modelType,
		TTSModelSize:   modelSize,
		TTSPadTokenID:  60,
		TTSBOSTokenID:  61,
		TTSEOSTokenID:  62,
		IMStartTokenID: 1,
		IMEndTokenID:   5,
		Talker: TalkerConfig{
			HiddenSize:        talkerH,
			IntermediateSize:  talkerInter,
			NumHiddenLayers:   2,
			NumAttentionHeads: qHeads,
			NumKeyValueHeads:  kvHeads,
			HeadDim:           headDim,
			RMSNormEps:        1e-6,
			RopeTheta:         1e6,
			VocabSize:         codecVocab,
			TextVocabSize:     textVocab,
			TextHiddenSize:    textH,
			NumCodeGroups:     numGroups,
			CodecPadID:        50,
			CodecBOSID:        51,
			CodecEOSTokenID:   52,
			CodecThinkID:      53,
			CodecNoThinkID:    54,
			CodecThinkBOSID:   55,
			CodecThinkEOSID:   56,
			CodecLanguageID: map[string]int32{
				"english":    40,
				"spanish":    41,
				"chinese":    42,
				"japanese":   43,
				"korean":     44,
				"german":     45,
				"french":     46,
				"russian":    47,
				"portuguese": 48,
				"italian":    49,
				"sichuan":    39,
			},
			SpkID: map[string]int32{
				"serena": 30,
				"eric":   31,
			},
			SpkIsDialect: map[string]DialectValue{
				"serena": "",
				"eric":   "sichuan",
			},
			CodePredictorConfig: CodePredictorConfig{
				HiddenSize:        cpH,
				IntermediateSize:  cpInter,
				NumHiddenLayers:   2,
				NumAttentionHeads: qHeads,
				NumKeyValueHeads:  kvHeads,
				HeadDim:           headDim,
				RMSNormEps:        1e-6,
				RopeTheta:         1e6,
				VocabSize:         cbSize,
				NumCodeGroups:     numGroups,
			},
		},
		SpeechTok: SpeechTokenizerConfig{
			OutputSampleRate:   DefaultSampleRate,
			DecodeUpsampleRate: 2 * 2 * 2, // 8 samples per frame for fast unit tests
			DecoderConfig: SpeechTokenizerDecoderConfig{
				CodebookDim:            8,
				CodebookSize:           cbSize,
				NumQuantizers:          numGroups,
				LatentDim:              8,
				HiddenSize:             8,
				IntermediateSize:       16,
				NumHiddenLayers:        2,
				NumAttentionHeads:      2,
				NumKeyValueHeads:       2,
				HeadDim:                4,
				RMSNormEps:             1e-5,
				RopeTheta:              10000,
				SlidingWindow:          4,
				LayerScaleInitialScale: 0.1,
				DecoderDim:             16,
				UpsamplingRatios:       []int{2},
				UpsampleRates:          []int{2, 2},
			},
		},
	}

	makeLayer := func(H, inter, qh, kvh, hd int, withQKNorm, withLS bool) DecoderLayerWeights {
		lw := DecoderLayerWeights{
			InputNorm: ones(H),
			PostNorm:  ones(H),
			QProj:     NewLinearWeightF32(qh*hd, H, randF32(qh*hd*H, 0.1), nil),
			KProj:     NewLinearWeightF32(kvh*hd, H, randF32(kvh*hd*H, 0.1), nil),
			VProj:     NewLinearWeightF32(kvh*hd, H, randF32(kvh*hd*H, 0.1), nil),
			OProj:     NewLinearWeightF32(H, qh*hd, randF32(H*qh*hd, 0.1), nil),
			GateProj:  NewLinearWeightF32(inter, H, randF32(inter*H, 0.1), nil),
			UpProj:    NewLinearWeightF32(inter, H, randF32(inter*H, 0.1), nil),
			DownProj:  NewLinearWeightF32(H, inter, randF32(H*inter, 0.1), nil),
		}
		if withQKNorm {
			lw.QNorm = ones(hd)
			lw.KNorm = ones(hd)
		}
		if withLS {
			lw.AttnLayerScale = randF32(H, 0.2)
			lw.MLPLayerScale = randF32(H, 0.2)
		}
		return lw
	}

	tw := TalkerWeights{
		TextEmbedding:   NewEmbeddingWeightF32(textVocab, textH, randF32(textVocab*textH, 0.1)),
		CodecEmbedding:  NewEmbeddingWeightF32(codecVocab, talkerH, randF32(codecVocab*talkerH, 0.1)),
		TextProjFC1:     NewLinearWeightF32(textH, textH, randF32(textH*textH, 0.1), randF32(textH, 0.05)),
		TextProjFC2:     NewLinearWeightF32(talkerH, textH, randF32(talkerH*textH, 0.1), randF32(talkerH, 0.05)),
		Layers:          make([]DecoderLayerWeights, cfg.Talker.NumHiddenLayers),
		FinalNorm:       ones(talkerH),
		CodecHead:       NewLinearWeightF32(codecVocab, talkerH, randF32(codecVocab*talkerH, 0.1), nil),
		TextHiddenSize:  textH,
		TalkerHiddenDim: talkerH,
	}
	for i := range tw.Layers {
		tw.Layers[i] = makeLayer(talkerH, talkerInter, qHeads, kvHeads, headDim, true, false)
	}

	cp := &tw.CodePredictor
	if talkerH != cpH {
		p := NewLinearWeightF32(cpH, talkerH, randF32(cpH*talkerH, 0.1), randF32(cpH, 0.02))
		cp.SmallToMTPProj = &p
	}
	nSub := numGroups - 1
	cp.CodecEmbedding = make([]EmbeddingWeight, nSub)
	cp.LMHead = make([]LinearWeight, nSub)
	for g := 0; g < nSub; g++ {
		cp.CodecEmbedding[g] = NewEmbeddingWeightF32(cbSize, talkerH, randF32(cbSize*talkerH, 0.1))
		cp.LMHead[g] = NewLinearWeightF32(cbSize, cpH, randF32(cbSize*cpH, 0.1), nil)
	}
	cp.Layers = make([]DecoderLayerWeights, cfg.Talker.CodePredictorConfig.NumHiddenLayers)
	for i := range cp.Layers {
		cp.Layers[i] = makeLayer(cpH, cpInter, qHeads, kvHeads, headDim, true, false)
	}
	cp.FinalNorm = ones(cpH)

	// Tiny Codec12Hz decoder weights.
	dc := cfg.SpeechTok.DecoderConfig
	cbDim := dc.CodebookDim / 2
	cw := Codec12HzWeights{
		Config:           dc,
		RVQFirstCodebook: randF32(cbSize*cbDim, 0.2),
		RVQFirstOutProj:  randF32(dc.CodebookDim*cbDim, 0.1),
		RVQRestCodebooks: make([][]float32, nSub),
		RVQRestOutProj:   randF32(dc.CodebookDim*cbDim, 0.1),
		RVQCodebookDim:   cbDim,
		RVQOutputDim:     dc.CodebookDim,
		RVQCodebookSize:  cbSize,
		PreConv: Conv1dWeight{
			OutCh: dc.LatentDim, InCh: dc.CodebookDim, Kernel: 3, Groups: 1, Dilation: 1,
			Weight: randF32(dc.LatentDim*dc.CodebookDim*3, 0.1), Bias: randF32(dc.LatentDim, 0.02),
		},
		PreTransformerInputProj:  NewLinearWeightF32(dc.HiddenSize, dc.LatentDim, randF32(dc.HiddenSize*dc.LatentDim, 0.1), randF32(dc.HiddenSize, 0.02)),
		PreTransformerLayers:     make([]DecoderLayerWeights, dc.NumHiddenLayers),
		PreTransformerNorm:       ones(dc.HiddenSize),
		PreTransformerOutputProj: NewLinearWeightF32(dc.LatentDim, dc.HiddenSize, randF32(dc.LatentDim*dc.HiddenSize, 0.1), randF32(dc.LatentDim, 0.02)),
		DecoderInitConv: Conv1dWeight{
			OutCh: dc.DecoderDim, InCh: dc.LatentDim, Kernel: 7, Groups: 1, Dilation: 1,
			Weight: randF32(dc.DecoderDim*dc.LatentDim*7, 0.05), Bias: randF32(dc.DecoderDim, 0.01),
		},
		DecoderBlocks: make([]CodecDecoderBlockWeights, len(dc.UpsampleRates)),
	}
	for j := 0; j < nSub; j++ {
		cw.RVQRestCodebooks[j] = randF32(cbSize*cbDim, 0.1)
	}
	for i := range cw.PreTransformerLayers {
		cw.PreTransformerLayers[i] = makeLayer(dc.HiddenSize, dc.IntermediateSize, dc.NumAttentionHeads, dc.NumKeyValueHeads, dc.HeadDim, false, true)
	}
	for _, f := range dc.UpsamplingRatios {
		cw.UpsampleStages = append(cw.UpsampleStages, CodecUpsampleStageWeights{
			ConvT: ConvTranspose1dWeight{
				InCh: dc.LatentDim, OutCh: dc.LatentDim, Kernel: f, Stride: f,
				Weight: randF32(dc.LatentDim*dc.LatentDim*f, 0.1), Bias: randF32(dc.LatentDim, 0.01),
			},
			ConvNeXt: ConvNeXtBlockWeights{
				DWConv: Conv1dWeight{
					OutCh: dc.LatentDim, InCh: dc.LatentDim, Kernel: 7, Groups: dc.LatentDim, Dilation: 1,
					Weight: randF32(dc.LatentDim*7, 0.1), Bias: randF32(dc.LatentDim, 0.01),
				},
				NormWeight: ones(dc.LatentDim),
				NormBias:   make([]float32, dc.LatentDim),
				PWConv1:    NewLinearWeightF32(dc.LatentDim*4, dc.LatentDim, randF32(dc.LatentDim*4*dc.LatentDim, 0.1), randF32(dc.LatentDim*4, 0.01)),
				PWConv2:    NewLinearWeightF32(dc.LatentDim, dc.LatentDim*4, randF32(dc.LatentDim*dc.LatentDim*4, 0.1), randF32(dc.LatentDim, 0.01)),
				Gamma:      randF32(dc.LatentDim, 0.1),
			},
		})
	}
	makeSnake := func(dim int) SnakeBetaParams {
		return SnakeBetaParams{Alpha: randF32(dim, 0.2), Beta: randF32(dim, 0.2)}
	}
	dilations := [3]int{1, 3, 9}
	for b, r := range dc.UpsampleRates {
		inD := dc.DecoderDim >> b
		outD := dc.DecoderDim >> (b + 1)
		blk := &cw.DecoderBlocks[b]
		blk.Act = makeSnake(inD)
		blk.ConvT = ConvTranspose1dWeight{
			InCh: inD, OutCh: outD, Kernel: 2 * r, Stride: r,
			Weight: randF32(inD*outD*2*r, 0.1), Bias: randF32(outD, 0.01),
		}
		for u, dil := range dilations {
			blk.Units[u] = CodecResidualUnitWeights{
				Act1:  makeSnake(outD),
				Conv1: Conv1dWeight{OutCh: outD, InCh: outD, Kernel: 7, Groups: 1, Dilation: dil, Weight: randF32(outD*outD*7, 0.05), Bias: randF32(outD, 0.01)},
				Act2:  makeSnake(outD),
				Conv2: Conv1dWeight{OutCh: outD, InCh: outD, Kernel: 1, Groups: 1, Dilation: 1, Weight: randF32(outD*outD, 0.05), Bias: randF32(outD, 0.01)},
			}
		}
	}
	finalDim := dc.DecoderDim >> len(dc.UpsampleRates)
	cw.DecoderFinalAct = makeSnake(finalDim)
	cw.DecoderFinalConv = Conv1dWeight{
		OutCh: 1, InCh: finalDim, Kernel: 7, Groups: 1, Dilation: 1,
		Weight: randF32(finalDim*7, 0.1), Bias: randF32(1, 0.01),
	}

	return cfg, &ModelWeights{Quant: QuantF32, Talker: tw, Codec: cw}
}

func TestConfigLoadAndDialectMapping(t *testing.T) {
	dir := t.TempDir()
	cfgJSON := `{
		"model_type": "qwen3_tts",
		"tts_model_type": "custom_voice",
		"tts_model_size": "1b7",
		"talker_config": {
			"hidden_size": 2048,
			"intermediate_size": 6144,
			"codec_language_id": {"spanish": 2054, "chinese": 2055, "sichuan_dialect": 2062},
			"spk_id": {"serena": 3066, "eric": 2875},
			"spk_is_dialect": {"serena": false, "eric": "sichuan_dialect"}
		}
	}`
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfgJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err := LoadConfig(dir)
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if cfg.Talker.HiddenSize != 2048 || cfg.Talker.IntermediateSize != 6144 {
		t.Fatalf("unexpected 1.7B dims: %d/%d", cfg.Talker.HiddenSize, cfg.Talker.IntermediateSize)
	}
	if id, ok, err := cfg.ResolveLanguageID("spanish", ""); err != nil || !ok || id != 2054 {
		t.Fatalf("spanish ResolveLanguageID = (%d, %v, %v), want (2054, true, nil)", id, ok, err)
	}
	if id, ok, err := cfg.ResolveLanguageID("auto", "eric"); err != nil || !ok || id != 2062 {
		t.Fatalf("dialect ResolveLanguageID = (%d, %v, %v), want (2062, true, nil)", id, ok, err)
	}
	if _, ok, err := cfg.ResolveLanguageID("auto", "serena"); err != nil || ok {
		t.Fatalf("auto+non-dialect = (%v, %v), want (false, nil)", ok, err)
	}
	if id, ok, err := cfg.ResolveSpeakerID("Serena"); err != nil || !ok || id != 3066 {
		t.Fatalf("ResolveSpeakerID(Serena) = (%d, %v, %v), want (3066, true, nil)", id, ok, err)
	}
	if langs := cfg.SupportedLanguages(); !slices.Contains(langs, "auto") || !slices.Contains(langs, "spanish") || slices.Contains(langs, "sichuan_dialect") {
		t.Fatalf("unexpected SupportedLanguages: %v", langs)
	}
}

func TestPromptBuilderModesAndPrefixInvariance(t *testing.T) {
	cfg, weights := makeSyntheticFixture(t, 16, 16, 4, 16, "custom_voice", "1b7")
	tok := mockTokenizer{}

	p1, err := BuildPrompt(cfg, &weights.Talker, tok, PromptRequest{
		Text:             "¡Hola!",
		Language:         "spanish",
		Speaker:          "serena",
		Instruct:         "calm",
		NonStreamingMode: true,
	})
	if err != nil {
		t.Fatalf("BuildPrompt p1: %v", err)
	}
	p2, err := BuildPrompt(cfg, &weights.Talker, tok, PromptRequest{
		Text:             "¿Qué locura, señor?",
		Language:         "spanish",
		Speaker:          "serena",
		Instruct:         "calm",
		NonStreamingMode: true,
	})
	if err != nil {
		t.Fatalf("BuildPrompt p2: %v", err)
	}
	// Prefix embeddings must be bit-identical for same (speaker, language, instruct).
	if p1.PrefixTokens != p2.PrefixTokens || !slices.Equal(p1.PrefixEmbeds, p2.PrefixEmbeds) {
		t.Fatalf("expected identical prefixes for same cast member (%d vs %d)", p1.PrefixTokens, p2.PrefixTokens)
	}
	// Non-streaming mode puts all text + eos + codec_bos in suffix and only tts_pad in trailing.
	if p1.TrailingLen != 1 {
		t.Fatalf("non-streaming trailing len = %d, want 1", p1.TrailingLen)
	}
	// Streaming mode puts only 1 token (first text + codec_bos) in suffix.
	ps, err := BuildPrompt(cfg, &weights.Talker, tok, PromptRequest{
		Text:             "Hola",
		Language:         "auto",
		NonStreamingMode: false,
	})
	if err != nil {
		t.Fatalf("BuildPrompt streaming: %v", err)
	}
	if ps.SuffixTokens != 1 || ps.TrailingLen != 4 { // "ola" (3) + tts_eos (1)
		t.Fatalf("streaming suffix=%d trailing=%d, want 1, 4", ps.SuffixTokens, ps.TrailingLen)
	}
	// Verify auto has 1 fewer prefill codec token than explicit language.
	if ps.PrefixTokens >= p1.PrefixTokens {
		t.Fatalf("expected auto no-instruct no-speaker prefix (%d) < spanish+serena+instruct (%d)", ps.PrefixTokens, p1.PrefixTokens)
	}

	// Base ICL mode
	refSpk := make([]float32, 16)
	for i := range refSpk {
		refSpk[i] = 0.05 * float32(i)
	}
	refCode := make([]int32, 3*4)
	for i := range refCode {
		refCode[i] = int32(i % 16)
	}
	pICL, err := BuildPrompt(cfg, &weights.Talker, tok, PromptRequest{
		Text:                "Test",
		Language:            "english",
		RefText:             "Ref",
		RefCode:             refCode,
		RefFrames:           3,
		RefSpeakerEmbedding: refSpk,
		NonStreamingMode:    true,
	})
	if err != nil {
		t.Fatalf("BuildPrompt ICL: %v", err)
	}
	// Non-streaming ICL suffix = (ref(3) + text(4) + eos(1)) + (bos(1) + ref_frames(3)) = 12 tokens.
	if pICL.SuffixTokens != 12 {
		t.Fatalf("ICL non-streaming suffix tokens = %d, want 12", pICL.SuffixTokens)
	}
}

func TestLinearQuantizationQ8AndBF16(t *testing.T) {
	rows, cols := 16, 32
	rng := rand.New(rand.NewPCG(7, 9))
	w := make([]float32, rows*cols)
	b := make([]float32, rows)
	x := make([]float32, cols)
	for i := range w {
		w[i] = float32(rng.Float64()*2 - 1)
	}
	for i := range b {
		b[i] = float32(rng.Float64()*0.2 - 0.1)
	}
	for i := range x {
		x[i] = float32(rng.Float64()*2 - 1)
	}
	refW := NewLinearWeightF32(rows, cols, w, b)
	q8W := QuantizeLinearF32(rows, cols, w, b, QuantQ8)
	bfW := QuantizeLinearF32(rows, cols, w, b, QuantBF16)

	refOut := make([]float32, rows)
	q8Out := make([]float32, rows)
	bfOut := make([]float32, rows)
	refW.MatVec(refOut, x)
	q8W.MatVec(q8Out, x)
	bfW.MatVec(bfOut, x)

	for r := 0; r < rows; r++ {
		if d := math.Abs(float64(refOut[r] - q8Out[r])); d > 0.08 {
			t.Fatalf("Q8 row %d error %.5f exceeds tolerance", r, d)
		}
		if d := math.Abs(float64(refOut[r] - bfOut[r])); d > 0.05 {
			t.Fatalf("BF16 row %d error %.5f exceeds tolerance", r, d)
		}
	}
}

func TestCodec12HzCausalityDeterminismAndShape(t *testing.T) {
	cfg, weights := makeSyntheticFixture(t, 16, 16, 4, 16, "voice_design", "0b6")
	codec, err := NewCPUCodec12HzDecoder(&weights.Codec)
	if err != nil {
		t.Fatalf("NewCPUCodec12HzDecoder: %v", err)
	}
	numQ := cfg.SpeechTok.DecoderConfig.NumQuantizers
	upsample := cfg.SpeechTok.DecoderConfig.TotalUpsample()
	frames := 4
	codesA := make([]int32, frames*numQ)
	codesB := make([]int32, frames*numQ)
	for i := range codesA {
		codesA[i] = int32(i % 16)
		codesB[i] = codesA[i]
	}
	// Mutate future frame t=2 in codesB.
	for g := 0; g < numQ; g++ {
		codesB[2*numQ+g] = int32((codesB[2*numQ+g] + 5) % 16)
	}

	wavA, err := codec.Decode(codesA, frames)
	if err != nil {
		t.Fatalf("Decode A: %v", err)
	}
	wavA2, err := codec.Decode(codesA, frames)
	if err != nil {
		t.Fatalf("Decode A2: %v", err)
	}
	wavB, err := codec.Decode(codesB, frames)
	if err != nil {
		t.Fatalf("Decode B: %v", err)
	}

	if len(wavA) != frames*upsample {
		t.Fatalf("wav length = %d, want %d", len(wavA), frames*upsample)
	}
	if !slices.Equal(wavA, wavA2) {
		t.Fatalf("codec decode is not deterministic")
	}
	for i, s := range wavA {
		if s < -1 || s > 1 || math.IsNaN(float64(s)) {
			t.Fatalf("wav[%d] = %v out of [-1, 1]", i, s)
		}
	}
	// Causality: frames 0..1 (samples [0 : 2*upsample]) must be identical despite changing frame 2!
	for i := 0; i < 2*upsample; i++ {
		if math.Abs(float64(wavA[i]-wavB[i])) > 1e-6 {
			t.Fatalf("causality violation at sample %d: %v vs %v", i, wavA[i], wavB[i])
		}
	}
	// Future frame t=2 should differ somewhere in [2*upsample:].
	differs := false
	for i := 2 * upsample; i < len(wavA); i++ {
		if math.Abs(float64(wavA[i]-wavB[i])) > 1e-6 {
			differs = true
			break
		}
	}
	if !differs {
		t.Fatalf("expected frame 2 mutation to affect samples >= %d", 2*upsample)
	}
}

func TestEngineTalkerCodePredictorProjectionAndPrefixCache(t *testing.T) {
	// Exercise small_to_mtp_projection by setting talkerH=24 != cpH=16.
	cfg, weights := makeSyntheticFixture(t, 24, 16, 4, 16, "custom_voice", "1b7")
	engine, err := NewEngineFromParts(cfg, weights, mockTokenizer{})
	if err != nil {
		t.Fatalf("NewEngineFromParts: %v", err)
	}
	defer engine.Close()

	req1 := SynthesisRequest{
		Text:             "¡Hola!",
		Language:         "spanish",
		Speaker:          "serena",
		Instruct:         "warm",
		Seed:             77,
		MaxNewTokens:     6,
		FirstChunkFrames: 2,
		ChunkFrames:      2,
	}
	pcm1, codes1, stats1, err := engine.Synthesize(context.Background(), req1)
	if err != nil {
		t.Fatalf("Synthesize 1: %v", err)
	}
	if stats1.CachedPrefixTokens != 0 {
		t.Fatalf("first call CachedPrefixTokens = %d, want 0", stats1.CachedPrefixTokens)
	}
	if stats1.Frames == 0 || len(codes1) != stats1.Frames*cfg.Talker.NumCodeGroups || len(pcm1) == 0 {
		t.Fatalf("unexpected output: frames=%d codes=%d pcm=%d", stats1.Frames, len(codes1), len(pcm1))
	}

	// Second call with SAME (speaker, language, instruct, text, seed) must hit prefix KV cache
	// and produce bit-identical codes and PCM!
	pcm2, codes2, stats2, err := engine.Synthesize(context.Background(), req1)
	if err != nil {
		t.Fatalf("Synthesize 2: %v", err)
	}
	if stats2.CachedPrefixTokens == 0 {
		t.Fatalf("expected prefix KV cache hit on second call")
	}
	if !slices.Equal(codes1, codes2) || !slices.Equal(pcm1, pcm2) {
		t.Fatalf("prefix-cached synthesis diverged from uncached synthesis")
	}
}

func TestScriptRenderAndHTTPEndpoints(t *testing.T) {
	cfg, weights := makeSyntheticFixture(t, 16, 16, 4, 16, "custom_voice", "0b6")
	engine, err := NewEngineFromParts(cfg, weights, mockTokenizer{})
	if err != nil {
		t.Fatalf("NewEngineFromParts: %v", err)
	}
	defer engine.Close()

	// Test Script JSON parsing & rendering
	scriptJSON := `{
		"cast": {
			"hero": {"speaker": "serena", "language": "spanish"}
		},
		"lines": [
			{"id": "line_01", "character": "hero", "text": "¡Hola!", "takes": 2},
			{"id": "line_02", "character": "hero", "text": "Adiós", "seed": 99}
		]
	}`
	script, err := ReadScript(strings.NewReader(scriptJSON))
	if err != nil {
		t.Fatalf("ReadScript: %v", err)
	}
	outDir := t.TempDir()
	manifest, err := RenderScript(context.Background(), engine, script, outDir, RenderOptions{
		BaseSeed:          42,
		MaxNewTokens:      4,
		FirstChunkFrames:  2,
		ChunkFrames:       2,
		LeftContextFrames: 1,
	})
	if err != nil {
		t.Fatalf("RenderScript: %v", err)
	}
	if manifest.TotalTakes != 3 || len(manifest.Entries) != 3 {
		t.Fatalf("manifest TotalTakes = %d, want 3", manifest.TotalTakes)
	}
	if manifest.Entries[1].CachedPrefixTokens == 0 || manifest.Entries[2].CachedPrefixTokens == 0 {
		t.Fatalf("expected prefix cache hits across character lines: %+v", manifest.Entries)
	}
	wavBytes, err := os.ReadFile(filepath.Join(outDir, "line_01_take01.wav"))
	if err != nil {
		t.Fatalf("read rendered wav: %v", err)
	}
	if string(wavBytes[:4]) != "RIFF" || string(wavBytes[8:12]) != "WAVE" {
		t.Fatalf("invalid RIFF WAVE header")
	}
	if sr := binary.LittleEndian.Uint32(wavBytes[24:28]); sr != DefaultSampleRate {
		t.Fatalf("WAV sample rate = %d, want %d", sr, DefaultSampleRate)
	}
	if _, err := os.Stat(filepath.Join(outDir, "manifest.json")); err != nil {
		t.Fatalf("missing manifest.json: %v", err)
	}

	// Test HTTP /healthz and /v1/audio/speech (both wav and streaming pcm_s16le).
	srv := httptest.NewServer(HTTPHandler(engine))
	defer srv.Close()

	resp, err := http.Get(srv.URL + "/healthz")
	if err != nil {
		t.Fatalf("GET /healthz: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK || resp.Header.Get("X-Eos-Backend") != "cpu" {
		t.Fatalf("/healthz unexpected status=%d backend=%q", resp.StatusCode, resp.Header.Get("X-Eos-Backend"))
	}

	reqBody, _ := json.Marshal(map[string]any{
		"input":           "¡Qué locura!",
		"speaker":         "serena",
		"language":        "spanish",
		"response_format": "wav",
		"max_tokens":      4,
		"seed":            42,
	})
	resp, err = http.Post(srv.URL+"/v1/audio/speech", "application/json", bytes.NewReader(reqBody))
	if err != nil {
		t.Fatalf("POST /v1/audio/speech wav: %v", err)
	}
	var wavBuf bytes.Buffer
	_, _ = wavBuf.ReadFrom(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK || resp.Header.Get("Content-Type") != "audio/wav" {
		t.Fatalf("wav response status=%d type=%q", resp.StatusCode, resp.Header.Get("Content-Type"))
	}
	if resp.Header.Get("X-Eos-Backend") != "cpu" || resp.Header.Get("X-Eos-TTFA-Ms") == "" || resp.Header.Get("X-Eos-RTF") == "" || resp.Header.Get("X-Eos-Cached-Prefix-Tokens") == "" {
		t.Fatalf("missing expected X-Eos-* headers: %v", resp.Header)
	}
	if !bytes.HasPrefix(wavBuf.Bytes(), []byte("RIFF")) {
		t.Fatalf("HTTP wav response missing RIFF header")
	}

	// Streaming PCM
	reqBody, _ = json.Marshal(map[string]any{
		"input":              "Hola",
		"speaker":            "serena",
		"language":           "spanish",
		"response_format":    "pcm_s16le",
		"max_tokens":         4,
		"first_chunk_frames": 2,
		"chunk_frames":       2,
		"seed":               42,
	})
	resp, err = http.Post(srv.URL+"/v1/audio/speech", "application/json", bytes.NewReader(reqBody))
	if err != nil {
		t.Fatalf("POST /v1/audio/speech pcm: %v", err)
	}
	var pcmBuf bytes.Buffer
	_, _ = pcmBuf.ReadFrom(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK || resp.Header.Get("X-Audio-Format") != "pcm_s16le" {
		t.Fatalf("pcm response status=%d format=%q", resp.StatusCode, resp.Header.Get("X-Audio-Format"))
	}
	if pcmBuf.Len() == 0 || pcmBuf.Len()%2 != 0 {
		t.Fatalf("unexpected pcm byte length %d", pcmBuf.Len())
	}
	if resp.Trailer.Get("X-Eos-TTFA-Ms") == "" || resp.Trailer.Get("X-Eos-RTF") == "" || resp.Trailer.Get("X-Eos-Cached-Prefix-Tokens") == "" {
		t.Fatalf("missing expected streaming trailers: %v", resp.Trailer)
	}
}

func TestQuantQ4AndGroupedQ8ParityAndRawLoader(t *testing.T) {
	// ParseQuantMode checks.
	if m, err := ParseQuantMode("q4"); err != nil || m != QuantQ4 {
		t.Fatalf("ParseQuantMode(q4) = (%q, %v), want (%q, nil)", m, err, QuantQ4)
	}
	if m, err := ParseQuantMode("int4"); err != nil || m != QuantQ4 {
		t.Fatalf("ParseQuantMode(int4) = (%q, %v), want (%q, nil)", m, err, QuantQ4)
	}
	if _, err := ParseQuantMode("badmode"); err == nil || !strings.Contains(err.Error(), "q4, q8, bf16, or f32") {
		t.Fatalf("unexpected ParseQuantMode error: %v", err)
	}

	rng := rand.New(rand.NewPCG(101, 202))
	// Test both multi-group with odd tail (135) and cols < 64 with odd tail (31).
	for _, tc := range []struct {
		rows, cols int
		wantGS     int
		wantGPR    int
	}{
		{rows: 8, cols: 135, wantGS: DefaultQuantGroupSize, wantGPR: 3},
		{rows: 6, cols: 31, wantGS: 31, wantGPR: 1},
		{rows: 4, cols: 64, wantGS: 64, wantGPR: 1},
	} {
		w := make([]float32, tc.rows*tc.cols)
		b := make([]float32, tc.rows)
		seqLen := 3
		x := make([]float32, seqLen*tc.cols)
		for i := range w {
			w[i] = float32(rng.Float64()*2 - 1)
		}
		// Force an all-zero group in row 0 when cols >= 64.
		if tc.cols >= 64 {
			clear(w[0:64])
		}
		for i := range b {
			b[i] = float32(rng.Float64()*0.2 - 0.1)
		}
		for i := range x {
			x[i] = float32(rng.Float64()*2 - 1)
		}

		ref := NewLinearWeightF32(tc.rows, tc.cols, w, b)
		q8 := QuantizeLinearF32(tc.rows, tc.cols, w, b, QuantQ8)
		q4 := QuantizeLinearF32(tc.rows, tc.cols, w, b, QuantQ4)

		if q8.GroupSize != tc.wantGS || len(q8.Q8Scale) != tc.rows*tc.wantGPR {
			t.Fatalf("cols=%d Q8 groupSize=%d scales=%d, want %d / %d", tc.cols, q8.GroupSize, len(q8.Q8Scale), tc.wantGS, tc.rows*tc.wantGPR)
		}
		wantBPR := (tc.cols + 1) >> 1
		if q4.GroupSize != tc.wantGS || len(q4.Q4Scale) != tc.rows*tc.wantGPR || len(q4.Q4) != tc.rows*wantBPR {
			t.Fatalf("cols=%d Q4 groupSize=%d scales=%d bytes=%d, want %d / %d / %d",
				tc.cols, q4.GroupSize, len(q4.Q4Scale), len(q4.Q4), tc.wantGS, tc.rows*tc.wantGPR, tc.rows*wantBPR)
		}

		// MatVec vs MatMul vs ToFloat32 parity for Q8 and Q4.
		refMM := make([]float32, seqLen*tc.rows)
		q8MM := make([]float32, seqLen*tc.rows)
		q4MM := make([]float32, seqLen*tc.rows)
		q8F32MM := make([]float32, seqLen*tc.rows)
		q4F32MM := make([]float32, seqLen*tc.rows)
		ref.MatMul(refMM, x, seqLen)
		q8.MatMul(q8MM, x, seqLen)
		q4.MatMul(q4MM, x, seqLen)
		q8Dec := NewLinearWeightF32(tc.rows, tc.cols, q8.ToFloat32(), b)
		q4Dec := NewLinearWeightF32(tc.rows, tc.cols, q4.ToFloat32(), b)
		q8Dec.MatMul(q8F32MM, x, seqLen)
		q4Dec.MatMul(q4F32MM, x, seqLen)

		// All-zero group decodes to exact 0.
		if tc.cols >= 64 {
			q8f := q8.ToFloat32()
			q4f := q4.ToFloat32()
			for c := 0; c < 64; c++ {
				if q8f[c] != 0 || q4f[c] != 0 {
					t.Fatalf("zero group decoded non-zero at c=%d: q8=%v q4=%v", c, q8f[c], q4f[c])
				}
			}
		}

		q8MV := make([]float32, tc.rows)
		q4MV := make([]float32, tc.rows)
		q8.MatVec(q8MV, x[:tc.cols])
		q4.MatVec(q4MV, x[:tc.cols])
		for r := 0; r < tc.rows; r++ {
			if d := math.Abs(float64(q8MV[r] - q8MM[r])); d > 1e-4 {
				t.Fatalf("Q8 MatVec/MatMul mismatch cols=%d r=%d: %v vs %v", tc.cols, r, q8MV[r], q8MM[r])
			}
			if d := math.Abs(float64(q4MV[r] - q4MM[r])); d > 1e-4 {
				t.Fatalf("Q4 MatVec/MatMul mismatch cols=%d r=%d: %v vs %v", tc.cols, r, q4MV[r], q4MM[r])
			}
		}
		for i := range refMM {
			if d := math.Abs(float64(q8MM[i] - q8F32MM[i])); d > 1e-3 {
				t.Fatalf("Q8 MatMul vs ToFloat32 mismatch at %d: %v vs %v", i, q8MM[i], q8F32MM[i])
			}
			if d := math.Abs(float64(q4MM[i] - q4F32MM[i])); d > 1e-3 {
				t.Fatalf("Q4 MatMul vs ToFloat32 mismatch at %d: %v vs %v", i, q4MM[i], q4F32MM[i])
			}
			if d := math.Abs(float64(refMM[i] - q8MM[i])); d > 0.15 {
				t.Fatalf("Q8 error too high cols=%d idx=%d: %.5f", tc.cols, i, d)
			}
			if d := math.Abs(float64(refMM[i] - q4MM[i])); d > 1.8 {
				t.Fatalf("Q4 error too high cols=%d idx=%d: %.5f", tc.cols, i, d)
			}
		}

		// Legacy per-row Q8 (GroupSize == 0, len(Q8Scale) == rows) compatibility.
		legQ := make([]int8, tc.rows*tc.cols)
		legS := make([]float32, tc.rows)
		for r := 0; r < tc.rows; r++ {
			legS[r] = quantizeGroupQ8(w[r*tc.cols:(r+1)*tc.cols], legQ[r*tc.cols:(r+1)*tc.cols])
		}
		legW := LinearWeight{Rows: tc.rows, Cols: tc.cols, Quant: QuantQ8, Q8: legQ, Q8Scale: legS, Bias: b}
		legMV := make([]float32, tc.rows)
		legMM := make([]float32, seqLen*tc.rows)
		legF32 := NewLinearWeightF32(tc.rows, tc.cols, legW.ToFloat32(), b)
		legF32MM := make([]float32, seqLen*tc.rows)
		legW.MatVec(legMV, x[:tc.cols])
		legW.MatMul(legMM, x, seqLen)
		legF32.MatMul(legF32MM, x, seqLen)
		for r := 0; r < tc.rows; r++ {
			if d := math.Abs(float64(legMV[r] - legMM[r])); d > 1e-4 {
				t.Fatalf("legacy Q8 MatVec/MatMul mismatch r=%d: %v vs %v", r, legMV[r], legMM[r])
			}
		}
		for i := range legMM {
			if d := math.Abs(float64(legMM[i] - legF32MM[i])); d > 1e-3 {
				t.Fatalf("legacy Q8 MatMul/ToFloat32 mismatch idx=%d: %v vs %v", i, legMM[i], legF32MM[i])
			}
		}

		// Direct BF16 -> Q8/Q4 loader parity vs decodeTensorToF32 + QuantizeLinearF32.
		bfRaw := make([]byte, tc.rows*tc.cols*2)
		for i, v := range w {
			binary.LittleEndian.PutUint16(bfRaw[i*2:], float32ToBF16(v))
		}
		td := eosruntime.SafeTensorData{
			Name:  "test.weight",
			DType: "BF16",
			Shape: []int64{int64(tc.rows), int64(tc.cols)},
			Bytes: bfRaw,
		}
		f32Ref, err := decodeTensorToF32(td)
		if err != nil {
			t.Fatalf("decodeTensorToF32: %v", err)
		}
		for _, mode := range []QuantMode{QuantQ8, QuantQ4} {
			expected := QuantizeLinearF32(tc.rows, tc.cols, f32Ref, b, mode)
			got, err := quantizeRawTensor(tc.rows, tc.cols, td, b, mode)
			if err != nil {
				t.Fatalf("quantizeRawTensor(%s): %v", mode, err)
			}
			if got.GroupSize != expected.GroupSize ||
				!slices.Equal(got.Q8, expected.Q8) ||
				!slices.Equal(got.Q8Scale, expected.Q8Scale) ||
				!slices.Equal(got.Q4, expected.Q4) ||
				!slices.Equal(got.Q4Scale, expected.Q4Scale) {
				t.Fatalf("direct BF16->%s mismatch vs decode+quantize for cols=%d", mode, tc.cols)
			}
		}
	}
}

func referenceSampleLogits(logits []float32, doSample bool, temperature float64, topK int, topP float64, rng *rand.Rand) int32 {
	if !doSample || temperature <= 0 {
		bestID := 0
		bestVal := logits[0]
		for i := 1; i < len(logits); i++ {
			if logits[i] > bestVal {
				bestVal = logits[i]
				bestID = i
			}
		}
		return int32(bestID)
	}
	invT := float32(1.0 / temperature)
	cands := make([]logitCand, 0, len(logits))
	for i, v := range logits {
		if math.IsInf(float64(v), -1) || math.IsNaN(float64(v)) {
			continue
		}
		cands = append(cands, logitCand{id: int32(i), logit: v * invT})
	}
	if len(cands) == 0 {
		return 0
	}
	if len(cands) == 1 {
		return cands[0].id
	}
	sort.Slice(cands, func(i, j int) bool {
		if cands[i].logit != cands[j].logit {
			return cands[i].logit > cands[j].logit
		}
		return cands[i].id < cands[j].id
	})
	if topK > 0 && topK < len(cands) {
		cands = cands[:topK]
	}
	maxL := float64(cands[0].logit)
	probs := make([]float64, len(cands))
	var sum float64
	for i, c := range cands {
		p := math.Exp(float64(c.logit) - maxL)
		probs[i] = p
		sum += p
	}
	invSum := 1.0 / sum
	for i := range probs {
		probs[i] *= invSum
	}
	if topP > 0 && topP < 1.0 {
		var cum float64
		cutoff := len(probs)
		for i, p := range probs {
			cum += p
			if cum >= topP {
				cutoff = i + 1
				break
			}
		}
		if cutoff < 1 {
			cutoff = 1
		}
		cands = cands[:cutoff]
		probs = probs[:cutoff]
		var kept float64
		for _, p := range probs {
			kept += p
		}
		invKept := 1.0 / kept
		for i := range probs {
			probs[i] *= invKept
		}
	}
	u := rng.Float64()
	var cum float64
	for i, p := range probs {
		cum += p
		if u <= cum {
			return cands[i].id
		}
	}
	return cands[len(cands)-1].id
}

func TestSampleLogitsPartialTopKParityAndZeroAlloc(t *testing.T) {
	rngData := rand.New(rand.NewPCG(55, 66))
	logits := make([]float32, 2048)
	for i := range logits {
		logits[i] = float32(rngData.Float64()*8 - 4)
	}
	// Add exact ties, -Inf, and NaN.
	logits[10] = 3.5
	logits[200] = 3.5
	logits[1999] = 3.5
	logits[5] = float32(math.Inf(-1))
	logits[42] = float32(math.NaN())

	var candBuf []logitCand
	var probBuf []float64
	cases := []struct {
		name     string
		doSample bool
		temp     float64
		topK     int
		topP     float64
	}{
		{"greedy", false, 0.9, 50, 0.95},
		{"temp0", true, 0.0, 50, 0.95},
		{"topK50_topP09", true, 0.9, 50, 0.9},
		{"topK1", true, 0.9, 1, 1.0},
		{"topK5_ties", true, 0.8, 5, 0.95},
		{"full_sort_topP085", true, 1.1, 0, 0.85},
		{"topK_gt_V", true, 0.7, 5000, 1.0},
	}
	for _, tc := range cases {
		for seed := uint64(1); seed <= 10; seed++ {
			rngRef := rand.New(rand.NewPCG(seed, 0x1234))
			rngGot := rand.New(rand.NewPCG(seed, 0x1234))
			want := referenceSampleLogits(logits, tc.doSample, tc.temp, tc.topK, tc.topP, rngRef)
			var got int32
			got, candBuf, probBuf = sampleLogitsInto(logits, tc.doSample, tc.temp, tc.topK, tc.topP, rngGot, candBuf, probBuf)
			if got != want {
				t.Fatalf("%s seed=%d: got=%d want=%d", tc.name, seed, got, want)
			}
		}
	}

	// Warm buffers for topK=50 and verify zero allocations per call.
	rng := rand.New(rand.NewPCG(99, 100))
	_, candBuf, probBuf = sampleLogitsInto(logits, true, 0.9, 50, 0.9, rng, candBuf, probBuf)
	allocs := testing.AllocsPerRun(50, func() {
		_, candBuf, probBuf = sampleLogitsInto(logits, true, 0.9, 50, 0.9, rng, candBuf, probBuf)
	})
	if allocs != 0 {
		t.Fatalf("sampleLogitsInto topK=50 allocated %.2f times per call, want 0", allocs)
	}
}

type mockCPFastPath struct {
	calls      int
	sumNonNil  int
	sumNil     int
	closed     bool
	fillOffset int32
	embedVal   float32
	useCustom  bool
	weights    *TalkerWeights
}

func (m *mockCPFastPath) PredictFrame(
	pastHidden []float32,
	code0 int32,
	outSub []int32,
	sumEmbed []float32,
	doSample bool,
	temperature float64,
	topK int,
	topP float64,
	seed uint64,
) error {
	m.calls++
	for g := range outSub {
		outSub[g] = int32((g + 1 + int(m.fillOffset)) % 16)
	}
	if sumEmbed != nil {
		m.sumNonNil++
		if m.useCustom {
			for i := range sumEmbed {
				sumEmbed[i] = m.embedVal
			}
		} else {
			clear(sumEmbed)
			if err := m.weights.CodecEmbedding.AddInto(sumEmbed, code0); err != nil {
				return err
			}
			for g := range outSub {
				if err := m.weights.CodePredictor.CodecEmbedding[g].AddInto(sumEmbed, outSub[g]); err != nil {
					return err
				}
			}
		}
	} else {
		m.sumNil++
	}
	return nil
}

func (m *mockCPFastPath) Close() error {
	m.closed = true
	return nil
}

func TestCodePredictorFastPathHookAndSumEmbed(t *testing.T) {
	cfg, weights := makeSyntheticFixture(t, 16, 16, 4, 16, "custom_voice", "0b6")
	engine, err := NewEngineFromParts(cfg, weights, mockTokenizer{})
	if err != nil {
		t.Fatalf("NewEngineFromParts: %v", err)
	}

	// Poison cp.CodecEmbedding so if Engine erroneously runs CPU AddInto instead of
	// trusting sumEmbed returned by PredictFrame, it will produce NaN/divergent codes!
	origCP0 := make([]float32, len(weights.Talker.CodePredictor.CodecEmbedding[0].F32))
	copy(origCP0, weights.Talker.CodePredictor.CodecEmbedding[0].F32)
	for i := range weights.Talker.CodePredictor.CodecEmbedding[0].F32 {
		weights.Talker.CodePredictor.CodecEmbedding[0].F32[i] = float32(math.NaN())
	}

	fp := &mockCPFastPath{
		useCustom: true,
		embedVal:  0.123,
		weights:   &weights.Talker,
	}
	engine.SetCodePredictorFastPath(fp)

	req := SynthesisRequest{
		Text:             "Hola",
		Language:         "spanish",
		Speaker:          "serena",
		Seed:             42,
		MaxNewTokens:     5,
		FirstChunkFrames: 2,
		ChunkFrames:      2,
	}
	_, codes, stats, err := engine.Synthesize(context.Background(), req)
	if err != nil {
		t.Fatalf("Synthesize with fast path: %v", err)
	}
	if fp.calls != stats.Frames {
		t.Fatalf("fast path calls = %d, want %d", fp.calls, stats.Frames)
	}
	if fp.sumNonNil == 0 {
		t.Fatalf("expected sumEmbed to be requested on non-final frames")
	}
	if !stats.ReachedEOS && fp.sumNil != 1 {
		t.Fatalf("expected sumEmbed=nil on final maxNew frame, got sumNil=%d", fp.sumNil)
	}
	numQ := cfg.Talker.NumCodeGroups
	for f := 0; f < stats.Frames; f++ {
		for g := 1; g < numQ; g++ {
			if codes[f*numQ+g] != int32(g) {
				t.Fatalf("frame %d group %d = %d, want %d", f, g, codes[f*numQ+g], g)
			}
		}
	}

	if err := engine.Close(); err != nil {
		t.Fatalf("engine.Close: %v", err)
	}
	if !fp.closed {
		t.Fatalf("expected CodePredictorFastPath.Close to be called")
	}
	// Restore (hygiene).
	copy(weights.Talker.CodePredictor.CodecEmbedding[0].F32, origCP0)
}

type mockAsyncCodec struct {
	base       Codec12HzDecoder
	calls      atomic.Int32
	inFlight   atomic.Int32
	maxConc    atomic.Int32
	delay      time.Duration
	failOnCall int32
	failErr    error
	lastFrames atomic.Int32
}

func (c *mockAsyncCodec) Decode(codes []int32, frames int) ([]float32, error) {
	n := c.calls.Add(1)
	c.lastFrames.Store(int32(frames))
	cur := c.inFlight.Add(1)
	for {
		prev := c.maxConc.Load()
		if cur <= prev || c.maxConc.CompareAndSwap(prev, cur) {
			break
		}
	}
	defer c.inFlight.Add(-1)
	if c.delay > 0 {
		time.Sleep(c.delay)
	}
	if c.failOnCall > 0 && n == c.failOnCall {
		return nil, c.failErr
	}
	return c.base.Decode(codes, frames)
}

func (c *mockAsyncCodec) Close() error { return c.base.Close() }

func TestAsyncCodecOrderingErrorsTTFAAndBatchDefault(t *testing.T) {
	cfg, weights := makeSyntheticFixture(t, 16, 16, 4, 16, "custom_voice", "0b6")
	tok := mockTokenizer{}

	// Reference synchronous PCM from base codec.
	baseEngine, err := NewEngineFromParts(cfg, weights, tok)
	if err != nil {
		t.Fatalf("NewEngineFromParts base: %v", err)
	}
	defer baseEngine.Close()

	req := SynthesisRequest{
		Text:             "Hola mundo",
		Language:         "spanish",
		Speaker:          "serena",
		Seed:             17,
		MaxNewTokens:     8,
		FirstChunkFrames: 2,
		ChunkFrames:      2,
		LeftContextFrames: 1,
	}
	refPCM, refCodes, refStats, err := baseEngine.Synthesize(context.Background(), req)
	if err != nil {
		t.Fatalf("ref Synthesize: %v", err)
	}

	// Verify TTFA reflects delayed first codec decode and never runs Decode concurrently.
	delay := 25 * time.Millisecond
	baseCodec, err := NewCPUCodec12HzDecoder(&weights.Codec)
	if err != nil {
		t.Fatalf("NewCPUCodec12HzDecoder: %v", err)
	}
	asyncCodec := &mockAsyncCodec{base: baseCodec, delay: delay}
	engine, err := NewEngineFromParts(cfg, weights, tok)
	if err != nil {
		t.Fatalf("NewEngineFromParts: %v", err)
	}
	defer engine.Close()
	engine.SetCodecBackend(asyncCodec)

	var gotPCM []int16
	stats, err := engine.SynthesizeStream(context.Background(), req, func(chunk []int16) error {
		gotPCM = append(gotPCM, chunk...)
		return nil
	})
	if err != nil {
		t.Fatalf("SynthesizeStream: %v", err)
	}
	if !slices.Equal(gotPCM, refPCM) {
		t.Fatalf("async PCM diverged from reference (got %d samples, want %d)", len(gotPCM), len(refPCM))
	}
	if stats.Frames != refStats.Frames || len(refCodes) == 0 {
		t.Fatalf("frame count mismatch: %d vs %d", stats.Frames, refStats.Frames)
	}
	if asyncCodec.maxConc.Load() > 1 {
		t.Fatalf("codec.Decode ran concurrently: maxConc=%d", asyncCodec.maxConc.Load())
	}
	if stats.TTFA < delay {
		t.Fatalf("TTFA=%v shorter than first codec decode delay=%v", stats.TTFA, delay)
	}

	// Verify codec.Decode error propagation.
	wantCodecErr := context.DeadlineExceeded
	asyncCodec.calls.Store(0)
	asyncCodec.delay = 0
	asyncCodec.failOnCall = 1
	asyncCodec.failErr = wantCodecErr
	if _, err := engine.SynthesizeStream(context.Background(), req, nil); err == nil || !strings.Contains(err.Error(), wantCodecErr.Error()) {
		t.Fatalf("expected codec error containing %v, got %v", wantCodecErr, err)
	}

	// Verify onPCM callback error propagation.
	asyncCodec.calls.Store(0)
	asyncCodec.failOnCall = 0
	cbErr := http.ErrAbortHandler
	if _, err := engine.SynthesizeStream(context.Background(), req, func(chunk []int16) error {
		return cbErr
	}); err != cbErr {
		t.Fatalf("expected callback error %v, got %v", cbErr, err)
	}

	// Verify RenderScript default ChunkFrames == 0 uses single-pass decode (1 codec call).
	asyncCodec.calls.Store(0)
	script, err := ReadScript(strings.NewReader(`{"cast":{"hero":{"speaker":"serena","language":"spanish"}},"lines":[{"id":"l1","character":"hero","text":"Hola"}]}`))
	if err != nil {
		t.Fatalf("ReadScript: %v", err)
	}
	if _, err := RenderScript(context.Background(), engine, script, t.TempDir(), RenderOptions{
		BaseSeed:     17,
		MaxNewTokens: 8,
	}); err != nil {
		t.Fatalf("RenderScript default chunk: %v", err)
	}
	if gotCalls := asyncCodec.calls.Load(); gotCalls != 1 {
		t.Fatalf("RenderScript with ChunkFrames=0 made %d codec Decode calls, want 1 (single-pass)", gotCalls)
	}
}

func writeTestSafeTensorsFile(t *testing.T, path string, tensors []struct {
	name  string
	dtype string
	shape []int64
	raw   []byte
}) {
	t.Helper()
	header := make(map[string]map[string]any, len(tensors))
	var payload []byte
	for _, ts := range tensors {
		start := int64(len(payload))
		payload = append(payload, ts.raw...)
		end := int64(len(payload))
		header[ts.name] = map[string]any{
			"dtype":        ts.dtype,
			"shape":        ts.shape,
			"data_offsets": [2]int64{start, end},
		}
	}
	hdrBytes, err := json.Marshal(header)
	if err != nil {
		t.Fatalf("marshal header: %v", err)
	}
	var buf bytes.Buffer
	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(hdrBytes)))
	buf.Write(lenBuf[:])
	buf.Write(hdrBytes)
	buf.Write(payload)
	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

func TestSafetensorsStoreBitIdenticalAndParallelDecode(t *testing.T) {
	dir := t.TempDir()
	rng := rand.New(rand.NewPCG(31415, 92653))

	// Make one large tensor (> 65536 elements) to exercise parallel decodeTensorToF32.
	largeN := 70000
	largeF32 := make([]float32, largeN)
	largeF32Raw := make([]byte, largeN*4)
	for i := range largeF32 {
		v := float32(rng.Float64()*2 - 1)
		largeF32[i] = v
		binary.LittleEndian.PutUint32(largeF32Raw[i*4:], math.Float32bits(v))
	}

	rows, cols := 32, 128
	bfRaw := make([]byte, rows*cols*2)
	for i := 0; i < rows*cols; i++ {
		v := float32(rng.Float64()*2 - 1)
		binary.LittleEndian.PutUint16(bfRaw[i*2:], float32ToBF16(v))
	}

	biasRaw := make([]byte, rows*4)
	for i := 0; i < rows; i++ {
		v := float32(rng.Float64()*0.2 - 0.1)
		binary.LittleEndian.PutUint32(biasRaw[i*4:], math.Float32bits(v))
	}

	writeTestSafeTensorsFile(t, filepath.Join(dir, "model-00001-of-00002.safetensors"), []struct {
		name  string
		dtype string
		shape []int64
		raw   []byte
	}{
		{name: "large.f32", dtype: "F32", shape: []int64{int64(largeN)}, raw: largeF32Raw},
	})
	writeTestSafeTensorsFile(t, filepath.Join(dir, "model-00002-of-00002.safetensors"), []struct {
		name  string
		dtype string
		shape []int64
		raw   []byte
	}{
		{name: "proj.weight", dtype: "BF16", shape: []int64{int64(rows), int64(cols)}, raw: bfRaw},
		{name: "proj.bias", dtype: "F32", shape: []int64{int64(rows)}, raw: biasRaw},
	})
	indexJSON := `{
		"weight_map": {
			"large.f32": "model-00001-of-00002.safetensors",
			"proj.weight": "model-00002-of-00002.safetensors",
			"proj.bias": "model-00002-of-00002.safetensors"
		}
	}`
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), []byte(indexJSON), 0o644); err != nil {
		t.Fatal(err)
	}

	col, err := eosruntime.ReadSafeTensorsCollectionFromDir(dir)
	if err != nil {
		t.Fatalf("ReadSafeTensorsCollectionFromDir: %v", err)
	}
	store, err := newSafetensorsStore(dir, col)
	if err != nil {
		t.Fatalf("newSafetensorsStore: %v", err)
	}
	defer store.Close()

	names := []string{"large.f32", "proj.weight", "proj.bias"}
	refMap, err := eosruntime.LoadSafeTensorData(col, dir, names)
	if err != nil {
		t.Fatalf("LoadSafeTensorData: %v", err)
	}
	for _, name := range names {
		got, err := store.tensorRaw(name)
		if err != nil {
			t.Fatalf("store.tensorRaw(%s): %v", name, err)
		}
		want := refMap[name]
		if got.DType != want.DType || !slices.Equal(got.Shape, want.Shape) ||
			got.ByteOffset != want.ByteOffset || got.ByteLength != want.ByteLength ||
			!bytes.Equal(got.Bytes, want.Bytes) {
			t.Fatalf("safetensorsStore mismatch on %s", name)
		}
	}

	// Verify parallel decodeTensorToF32 is bit-identical to original F32 values.
	gotLarge, err := loadTensorF32(store, "large.f32")
	if err != nil {
		t.Fatalf("loadTensorF32(large.f32): %v", err)
	}
	if len(gotLarge) != len(largeF32) {
		t.Fatalf("large.f32 len=%d want %d", len(gotLarge), len(largeF32))
	}
	for i := range largeF32 {
		if math.Float32bits(gotLarge[i]) != math.Float32bits(largeF32[i]) {
			t.Fatalf("large.f32[%d] bits differ", i)
		}
	}

	// Verify loadLinear via store matches LoadSafeTensorData + QuantizeLinearF32 bit-for-bit.
	for _, mode := range []QuantMode{QuantF32, QuantBF16, QuantQ8, QuantQ4} {
		gotW, err := loadLinear(store, "proj", mode, true)
		if err != nil {
			t.Fatalf("loadLinear(%s): %v", mode, err)
		}
		refWData, err := decodeTensorToF32(refMap["proj.weight"])
		if err != nil {
			t.Fatalf("decode ref weight: %v", err)
		}
		refBData, err := decodeTensorToF32(refMap["proj.bias"])
		if err != nil {
			t.Fatalf("decode ref bias: %v", err)
		}
		wantW := QuantizeLinearF32(rows, cols, refWData, refBData, mode)
		if gotW.Quant != wantW.Quant || gotW.GroupSize != wantW.GroupSize ||
			!slices.Equal(gotW.F32, wantW.F32) ||
			!slices.Equal(gotW.BF16, wantW.BF16) ||
			!slices.Equal(gotW.Q8, wantW.Q8) ||
			!slices.Equal(gotW.Q8Scale, wantW.Q8Scale) ||
			!slices.Equal(gotW.Q4, wantW.Q4) ||
			!slices.Equal(gotW.Q4Scale, wantW.Q4Scale) ||
			!slices.Equal(gotW.Bias, wantW.Bias) {
			t.Fatalf("loadLinear(%s) via safetensorsStore diverged from reference", mode)
		}
	}
}

func TestRepetitionPenaltyEpochDeterminismAndWraparound(t *testing.T) {
	cfg, weights := makeSyntheticFixture(t, 16, 16, 4, 16, "custom_voice", "0b6")
	engine, err := NewEngineFromParts(cfg, weights, mockTokenizer{})
	if err != nil {
		t.Fatalf("NewEngineFromParts: %v", err)
	}
	defer engine.Close()

	rep := 1.25
	doSample := false
	req := SynthesisRequest{
		Text:              "Hola mundo",
		Language:          "spanish",
		Speaker:           "serena",
		Seed:              123,
		MaxNewTokens:      12,
		DoSample:          &doSample,
		RepetitionPenalty: &rep,
	}
	pcm1, codes1, stats1, err := engine.Synthesize(context.Background(), req)
	if err != nil {
		t.Fatalf("Synthesize 1: %v", err)
	}
	// Repeat immediately: seenCode0Gen advances and must not leak state from run 1.
	pcm2, codes2, stats2, err := engine.Synthesize(context.Background(), req)
	if err != nil {
		t.Fatalf("Synthesize 2: %v", err)
	}
	if stats1.Frames != stats2.Frames || !slices.Equal(codes1, codes2) || !slices.Equal(pcm1, pcm2) {
		t.Fatalf("epoch repetition penalty leaked state between calls")
	}
	// Force uint32 generation counter wraparound on the next call.
	engine.seenCode0Gen = ^uint32(0)
	pcm3, codes3, stats3, err := engine.Synthesize(context.Background(), req)
	if err != nil {
		t.Fatalf("Synthesize wraparound: %v", err)
	}
	if stats1.Frames != stats3.Frames || !slices.Equal(codes1, codes3) || !slices.Equal(pcm1, pcm3) {
		t.Fatalf("epoch repetition penalty wraparound diverged")
	}
	if engine.seenCode0Gen != 1 {
		t.Fatalf("seenCode0Gen after wraparound = %d, want 1", engine.seenCode0Gen)
	}
	// Verify uniqueness of seenCode0List.
	seen := make(map[int32]bool, len(engine.seenCode0List))
	for _, id := range engine.seenCode0List {
		if seen[id] {
			t.Fatalf("duplicate token %d in seenCode0List", id)
		}
		seen[id] = true
	}
}
