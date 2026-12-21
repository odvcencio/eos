package qwen3tts

import (
	"context"
	"math"
	"math/rand/v2"
	"sync"
	"testing"
)

func TestSampleLogitsWithMinP(t *testing.T) {
	// Logits with one dominant token (0 -> logit 5.0), one plausible runner-up (1 -> logit 3.0, exp(-2) ~ 0.135x max),
	// and a tail of weak noise tokens (2..19 -> logit 0.0, exp(-5) ~ 0.0067x max).
	logits := make([]float32, 20)
	logits[0] = 5.0
	logits[1] = 3.0
	for i := 2; i < len(logits); i++ {
		logits[i] = 0.0
	}

	rng := rand.New(rand.NewPCG(1234, 5678))
	var cands []logitCand
	var probs []float64
	seen := make(map[int32]int)
	for i := 0; i < 400; i++ {
		var id int32
		id, cands, probs = sampleLogitsWithMinPInto(logits, true, 1.0, 20, 1.0, 0.05, rng, cands, probs)
		seen[id]++
	}
	if seen[0] == 0 {
		t.Fatalf("expected dominant token 0 to be sampled")
	}
	if seen[1] == 0 {
		t.Fatalf("expected runner-up token 1 (13.5%% of max >= min_p 5%%) to remain eligible")
	}
	for id := int32(2); id < 20; id++ {
		if seen[id] != 0 {
			t.Fatalf("expected weak tail token %d (0.67%% of max < min_p 5%%) to be pruned, got %d samples", id, seen[id])
		}
	}

	// Extreme minP=0.99 must always keep at least the single top token.
	id, _, _ := sampleLogitsWithMinPInto(logits, true, 1.0, 20, 1.0, 0.99, rng, cands, probs)
	if id != 0 {
		t.Fatalf("minP=0.99 got token %d, want top token 0", id)
	}
}

type recordingCodecDecoder struct {
	mu          sync.Mutex
	calls       int
	framesArg   []int
	codesLens   []int
	firstPrefix []int32
}

func (c *recordingCodecDecoder) Decode(codes []int32, frames int) ([]float32, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.calls++
	c.framesArg = append(c.framesArg, frames)
	c.codesLens = append(c.codesLens, len(codes))
	if len(c.firstPrefix) == 0 && len(codes) >= 4 {
		c.firstPrefix = append([]int32(nil), codes[:4]...)
	}
	// Deterministic 1920 samples per frame (matches 12Hz upsample).
	return make([]float32, frames*1920), nil
}

func (c *recordingCodecDecoder) Close() error { return nil }

func makeTinyTestEngine(t *testing.T, modelType string, vocabSize int, numGroups int) (*Engine, *recordingCodecDecoder) {
	t.Helper()
	H := 8
	inter := 16
	nHeads := 2
	nKV := 1
	headDim := 4
	cpH := 8
	cpVocab := 16
	textVocab := 32

	cfg := &Config{
		ModelType:     "qwen3_tts",
		TTSModelType:  modelType,
		TTSModelSize:  "0b6",
		TTSBOSTokenID: 1,
		TTSEOSTokenID: 2,
		TTSPadTokenID: 3,
		Talker: TalkerConfig{
			HiddenSize:            H,
			IntermediateSize:      inter,
			NumHiddenLayers:       1,
			NumAttentionHeads:     nHeads,
			NumKeyValueHeads:      nKV,
			HeadDim:               headDim,
			RMSNormEps:            1e-6,
			RopeTheta:             10000,
			VocabSize:             vocabSize,
			TextVocabSize:         textVocab,
			TextHiddenSize:        H,
			NumCodeGroups:         numGroups,
			MaxPositionEmbeddings: 128,
			CodecPadID:            int32(vocabSize - 4),
			CodecBOSID:            int32(vocabSize - 3),
			CodecEOSTokenID:       int32(vocabSize - 2),
			CodecThinkID:          int32(vocabSize - 5),
			CodecNoThinkID:        int32(vocabSize - 6),
			CodecThinkBOSID:       int32(vocabSize - 7),
			CodecThinkEOSID:       int32(vocabSize - 8),
			CodecLanguageID:       map[string]int32{"english": 10},
			CodePredictorConfig: CodePredictorConfig{
				HiddenSize:            cpH,
				IntermediateSize:      inter,
				NumHiddenLayers:       1,
				NumAttentionHeads:     nHeads,
				NumKeyValueHeads:      nKV,
				HeadDim:               headDim,
				RMSNormEps:            1e-6,
				RopeTheta:             10000,
				VocabSize:             cpVocab,
				NumCodeGroups:         numGroups,
				MaxPositionEmbeddings: 32,
			},
		},
		SpeechTok: SpeechTokenizerConfig{
			OutputSampleRate:   24000,
			DecodeUpsampleRate: 1920,
			DecoderConfig: SpeechTokenizerDecoderConfig{
				NumQuantizers:    numGroups,
				UpsampleRates:    []int{8, 5, 4, 3},
				UpsamplingRatios: []int{2, 2},
			},
		},
	}

	lin := func(rows, cols int, val float32) LinearWeight {
		w := make([]float32, rows*cols)
		for i := 0; i < rows && i < cols; i++ {
			w[i*cols+i] = val
		}
		return NewLinearWeightF32(rows, cols, w, nil)
	}
	ones := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = 1
		}
		return v
	}
	emb := func(vocab, dim int) EmbeddingWeight {
		data := make([]float32, vocab*dim)
		for i := range data {
			data[i] = 0.01 * float32((i%7)-3)
		}
		return EmbeddingWeight{Vocab: vocab, Dim: dim, F32: data}
	}

	cpEmbeds := make([]EmbeddingWeight, numGroups-1)
	cpHeads := make([]LinearWeight, numGroups-1)
	for g := 0; g < numGroups-1; g++ {
		cpEmbeds[g] = emb(cpVocab, H)
		cpHeads[g] = lin(cpVocab, cpH, 0.1)
	}

	weights := &ModelWeights{
		Talker: TalkerWeights{
			TextHiddenSize:  H,
			TalkerHiddenDim: H,
			TextEmbedding:   emb(textVocab, H),
			TextProjFC1:     lin(H, H, 1),
			TextProjFC2:     lin(H, H, 1),
			CodecEmbedding:  emb(vocabSize, H),
			CodecHead:       lin(vocabSize, H, 0.1),
			FinalNorm:       ones(H),
			Layers: []DecoderLayerWeights{{
				InputNorm: ones(H),
				PostNorm:  ones(H),
				QNorm:     ones(headDim),
				KNorm:     ones(headDim),
				QProj:     lin(nHeads*headDim, H, 0.1),
				KProj:     lin(nKV*headDim, H, 0.1),
				VProj:     lin(nKV*headDim, H, 0.1),
				OProj:     lin(H, nHeads*headDim, 0.1),
				GateProj:  lin(inter, H, 0.1),
				UpProj:    lin(inter, H, 0.1),
				DownProj:  lin(H, inter, 0.1),
			}},
			CodePredictor: CodePredictorWeights{
				CodecEmbedding: cpEmbeds,
				LMHead:         cpHeads,
				FinalNorm:      ones(cpH),
				Layers: []DecoderLayerWeights{{
					InputNorm: ones(cpH),
					PostNorm:  ones(cpH),
					QNorm:     ones(headDim),
					KNorm:     ones(headDim),
					QProj:     lin(nHeads*headDim, cpH, 0.1),
					KProj:     lin(nKV*headDim, cpH, 0.1),
					VProj:     lin(nKV*headDim, cpH, 0.1),
					OProj:     lin(cpH, nHeads*headDim, 0.1),
					GateProj:  lin(inter, cpH, 0.1),
					UpProj:    lin(inter, cpH, 0.1),
					DownProj:  lin(cpH, inter, 0.1),
				}},
			},
		},
	}

	tok := fakeTokenizer{ids: []int32{4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}}
	talker, err := newCPUQwen3Stepper(Qwen3StepperSpec{
		HiddenSize: H, IntermediateSize: inter, NumLayers: 1,
		NumAttentionHeads: nHeads, NumKeyValueHeads: nKV, HeadDim: headDim,
		RMSNormEps: 1e-6, RopeTheta: 10000, HasQKNorm: true,
		Layers: weights.Talker.Layers, FinalNorm: weights.Talker.FinalNorm, LMHead: &weights.Talker.CodecHead,
	})
	if err != nil {
		t.Fatal(err)
	}
	cp, err := newCPUQwen3Stepper(Qwen3StepperSpec{
		HiddenSize: cpH, IntermediateSize: inter, NumLayers: 1,
		NumAttentionHeads: nHeads, NumKeyValueHeads: nKV, HeadDim: headDim,
		RMSNormEps: 1e-6, RopeTheta: 10000, HasQKNorm: true,
		Layers: weights.Talker.CodePredictor.Layers, FinalNorm: weights.Talker.CodePredictor.FinalNorm,
	})
	if err != nil {
		t.Fatal(err)
	}
	rec := &recordingCodecDecoder{}
	eng := &Engine{
		cfg:             cfg,
		weights:         weights,
		tokenizer:       tok,
		talker:          talker,
		codePredictor:   cp,
		codec:           rec,
		backendName:     "cpu-test",
		prefixCache:     make(map[prefixCacheKey]cachedPrefixEntry),
		maxPrefixCached: 8,
	}
	return eng, rec
}

type fakeTokenizer struct{ ids []int32 }

func (f fakeTokenizer) Encode(string) []int32 { return append([]int32(nil), f.ids...) }

func TestSynthesizeSinglePassVsStreamChunking(t *testing.T) {
	eng, rec := makeTinyTestEngine(t, "voice_design", 1200, 4)
	doSample := false
	req := SynthesisRequest{
		Text:         "Hello world",
		Language:     "english",
		MaxNewTokens: 12,
		MinNewTokens: 12,
		DoSample:     &doSample,
	}
	pcm, codes, stats, err := eng.Synthesize(context.Background(), req)
	if err != nil {
		t.Fatalf("Synthesize: %v", err)
	}
	if rec.calls != 1 {
		t.Fatalf("Synthesize should decode in 1 pass, got %d calls (%v)", rec.calls, rec.framesArg)
	}
	if stats.Frames != 12 || len(codes) != 12*4 || len(pcm) != 12*1920 {
		t.Fatalf("unexpected outputs: frames=%d codes=%d pcm=%d", stats.Frames, len(codes), len(pcm))
	}

	// SynthesizeStream must keep low-latency 4/16 chunking.
	rec2 := &recordingCodecDecoder{}
	eng.SetCodecBackend(rec2)
	_, err = eng.SynthesizeStream(context.Background(), req, nil)
	if err != nil {
		t.Fatalf("SynthesizeStream: %v", err)
	}
	if rec2.calls < 2 {
		t.Fatalf("SynthesizeStream should emit multiple low-latency chunks, got %d calls (%v)", rec2.calls, rec2.framesArg)
	}
}

func TestICLRefCodeCodecWarmup(t *testing.T) {
	eng, rec := makeTinyTestEngine(t, "base", 1200, 4)
	numGroups := 4
	refFrames := 80 // exceeds DefaultICLRefCtxFrames (72)
	refCodes := make([]int32, refFrames*numGroups)
	for f := 0; f < refFrames; f++ {
		for g := 0; g < numGroups; g++ {
			refCodes[f*numGroups+g] = int32((f*numGroups + g) % 10)
		}
	}
	doSample := false
	pcm, codes, stats, err := eng.Synthesize(context.Background(), SynthesisRequest{
		Text:         "Clone check",
		Language:     "english",
		RefText:      "Reference words",
		RefCode:      refCodes,
		RefFrames:    refFrames,
		MaxNewTokens: 6,
		MinNewTokens: 6,
		DoSample:     &doSample,
	})
	if err != nil {
		t.Fatalf("Synthesize ICL: %v", err)
	}
	if rec.calls != 1 {
		t.Fatalf("expected 1 codec decode call, got %d", rec.calls)
	}
	if rec.framesArg[0] != DefaultICLRefCtxFrames+6 {
		t.Fatalf("codec decode frames=%d, want %d (72 ref ctx + 6 gen)", rec.framesArg[0], DefaultICLRefCtxFrames+6)
	}
	// First decoded frame must match refCodes frame (80-72 = 8).
	wantStart := (refFrames - DefaultICLRefCtxFrames) * numGroups
	for i := 0; i < 4; i++ {
		if rec.firstPrefix[i] != refCodes[wantStart+i] {
			t.Fatalf("ref tail prefix[%d]=%d, want %d", i, rec.firstPrefix[i], refCodes[wantStart+i])
		}
	}
	// Returned audio & codes must exclude ref_code warm-up frames.
	if stats.Frames != 6 || len(codes) != 6*numGroups || len(pcm) != 6*1920 {
		t.Fatalf("returned outputs included ref context: frames=%d codes=%d pcm=%d", stats.Frames, len(codes), len(pcm))
	}
}

type mockDualCFGStepper struct {
	slot      int
	eosID     int32
	step      int
	posLogit  []float32
	negLogit  []float32
	lastCalls []int
	resetSlot []int
}

func (m *mockDualCFGStepper) SetActiveCache(slot int) error {
	m.slot = slot
	return nil
}
func (m *mockDualCFGStepper) ResetCache(slot int) {
	m.resetSlot = append(m.resetSlot, slot)
	if slot == 0 {
		m.step = 0
	}
}
func (m *mockDualCFGStepper) Reset() { m.ResetCache(m.slot) }
func (m *mockDualCFGStepper) SeqLen() int {
	return m.step
}
func (m *mockDualCFGStepper) Snapshot() (any, error) { return m.slot, nil }
func (m *mockDualCFGStepper) Restore(any) error      { return nil }
func (m *mockDualCFGStepper) Close() error           { return nil }
func (m *mockDualCFGStepper) ForwardEmbeddings(_ []float32, computeLogits bool) ([]float32, []float32, error) {
	m.lastCalls = append(m.lastCalls, m.slot)
	h := make([]float32, 8)
	if !computeLogits {
		return nil, h, nil
	}
	var out []float32
	if m.slot == 0 {
		out = append([]float32(nil), m.posLogit...)
		m.step++
	} else {
		out = append([]float32(nil), m.negLogit...)
	}
	return out, h, nil
}

func TestDualCacheCFGAndEOSPreservation(t *testing.T) {
	vocab := 1200
	eosID := int32(vocab - 2)
	eng, _ := makeTinyTestEngine(t, "voice_design", vocab, 4)

	// Token 5 has pos=1.0, neg=0.0 -> at cfg=2.0: 0 + 2*(1-0) = 2.0
	// Token 6 has pos=1.1, neg=1.1 -> at cfg=2.0: 1.1 + 2*(0) = 1.1
	// So without CFG token 6 wins; with CFG=2.0 token 5 MUST win!
	// Also set EOS logit on pos=-100 (suppressed), neg=+50 -> MUST stay -100 (branch 0 preserved)!
	pos := make([]float32, vocab)
	neg := make([]float32, vocab)
	for i := range pos {
		pos[i] = -10
		neg[i] = -10
	}
	pos[5], neg[5] = 1.0, 0.0
	pos[6], neg[6] = 1.1, 1.1
	pos[eosID], neg[eosID] = -100.0, 50.0

	mock := &mockDualCFGStepper{eosID: eosID, posLogit: pos, negLogit: neg}
	eng.SetTalkerBackend(mock, "mock-dual")

	doSample := false
	cfg1 := 1.0
	_, codesNoCFG, _, err := eng.Synthesize(context.Background(), SynthesisRequest{
		Text: "hi", Language: "english", Instruct: "warm",
		MaxNewTokens: 2, MinNewTokens: 1, DoSample: &doSample, CFGScale: &cfg1,
	})
	if err != nil {
		t.Fatalf("cfg=1.0 failed: %v", err)
	}
	if codesNoCFG[0] != 6 {
		t.Fatalf("cfg=1.0 chose code0=%d, want 6", codesNoCFG[0])
	}

	cfg2 := 2.0
	_, codesCFG, stats, err := eng.Synthesize(context.Background(), SynthesisRequest{
		Text: "hi", Language: "english", Instruct: "warm", NegInstruct: "robotic",
		MaxNewTokens: 2, MinNewTokens: 1, DoSample: &doSample, CFGScale: &cfg2,
	})
	if err != nil {
		t.Fatalf("cfg=2.0 failed: %v", err)
	}
	if codesCFG[0] != 5 {
		t.Fatalf("cfg=2.0 chose code0=%d, want 5", codesCFG[0])
	}
	if stats.ReachedEOS {
		t.Fatalf("EOS logit leaked from negative CFG branch")
	}
	if mock.slot != 0 {
		t.Fatalf("active cache slot left at %d after CFG, want 0", mock.slot)
	}
}

func TestExpressiveMetricsAndScoring(t *testing.T) {
	sr := 24000
	n := sr * 2
	// Flat robotic sine: constant 140 Hz, constant amplitude.
	flat := make([]int16, n)
	var phaseFlat float64
	for i := 0; i < n; i++ {
		phaseFlat += 2 * math.Pi * 140.0 / float64(sr)
		flat[i] = int16(12000 * math.Sin(phaseFlat))
	}
	// Expressive synthetic speech: pitch modulated 115–190 Hz, amplitude modulated with two natural pauses.
	expr := make([]int16, n)
	var phaseExpr float64
	for i := 0; i < n; i++ {
		tm := float64(i) / float64(sr)
		if (tm > 0.60 && tm < 0.85) || (tm > 1.35 && tm < 1.55) {
			expr[i] = 0
			continue
		}
		f0 := 145.0 + 38.0*math.Sin(2*math.Pi*1.3*tm)
		amp := 6000.0 + 13000.0*(0.5+0.5*math.Sin(2*math.Pi*2.4*tm))
		phaseExpr += 2 * math.Pi * f0 / float64(sr)
		expr[i] = int16(amp * math.Sin(phaseExpr))
	}

	mFlat := MeasureAudio(flat, sr)
	mExpr := MeasureAudio(expr, sr)
	if mExpr.F0IQRST <= mFlat.F0IQRST+2.0 {
		t.Fatalf("expected expressive F0 IQR (%.2f st) >> flat (%.2f st)", mExpr.F0IQRST, mFlat.F0IQRST)
	}
	if mExpr.DynamicRangeDB <= mFlat.DynamicRangeDB+3.0 {
		t.Fatalf("expected expressive dynamic range (%.2f dB) >> flat (%.2f dB)", mExpr.DynamicRangeDB, mFlat.DynamicRangeDB)
	}
	if mExpr.NaturalPauses < 2 {
		t.Fatalf("expected >= 2 natural pauses, got %d", mExpr.NaturalPauses)
	}

	stats := SynthesisStats{ReachedEOS: true, SampleRate: sr, Samples: n, DurationSeconds: 2.0}
	sFlat := ScoreTakeWithOptions("Hello there friend.", stats, &mFlat, TakeScoreOptions{Expressive: true})
	sExpr := ScoreTakeWithOptions("Hello there friend.", stats, &mExpr, TakeScoreOptions{Expressive: true})
	if sExpr <= sFlat+20.0 {
		t.Fatalf("expected expressive score (%.1f) >> flat score (%.1f)", sExpr, sFlat)
	}
}
