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
	"strings"
	"testing"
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
