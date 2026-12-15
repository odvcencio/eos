package eosruntime

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"m31labs.dev/eos/runtime/backend"
	_ "m31labs.dev/eos/runtime/backends/cuda"
)

func TestExportDecoderModelToMLL_LoopedSWAAndFastEngineNamesRoundtrip(t *testing.T) {
	tokJSON, tok, err := TrainByteBPETokenizer(ByteBPETrainConfig{
		Texts: []string{
			"package main\nfunc add(a, b int) int {\n\treturn a + b\n}\n",
			"func sub(a, b int) int {\n\treturn a - b\n}\n",
			"<|repo_ctx|>// file: math.go\n<|fim_prefix|>func mul(a, b int) int {\n<|fim_suffix|>}\n<|fim_middle|>\treturn a * b\n",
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
	vocabSize := tok.VocabSize()

	cfg := DecoderConfig{
		ModelType:             "eos_tlm",
		VocabSize:             vocabSize,
		HiddenSize:            32,
		IntermediateSize:      64,
		NumHiddenLayers:       4,
		NumAttentionHeads:     4,
		NumKeyValueHeads:      2,
		HeadDim:               8,
		MaxPositionEmbeddings: 128,
		RMSNormEps:            1e-6,
		RopeTheta:             1000000,
		TieWordEmbeddings:     true,
		EOSTokenID:            &eosID,
		EOSTokenIDs:           []int32{eosID},
		LoopStart:             1,
		LoopEnd:               3,
		LoopPasses:            3,
		SlidingWindowSize:     8,
		GlobalLayerStride:     2,
		FinalLogitSoftcap:     30.0,
	}

	rng := rand.New(rand.NewSource(1234))
	randF32 := func(n int, scale float64) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(rng.NormFloat64() * scale)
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
	embedData := randF32(cfg.VocabSize*cfg.HiddenSize, 0.2)
	finalNorm := ones(cfg.HiddenSize)

	// Build FastTransformerEngine-named weight map including fused wgate_up and tied lm_head.
	weights := map[string][]float32{
		"tok_embed":    append([]float32(nil), embedData...),
		"lm_head":      append([]float32(nil), embedData...),
		"final_norm_w": append([]float32(nil), finalNorm...),
	}
	refLayers := make([]DecoderLayerWeights, cfg.NumHiddenLayers)
	for l := 0; l < cfg.NumHiddenLayers; l++ {
		p := fmt.Sprintf("layer.%d.", l)
		n1 := ones(cfg.HiddenSize)
		n2 := ones(cfg.HiddenSize)
		wq := randF32(qDim*cfg.HiddenSize, 0.1)
		wk := randF32(kvDim*cfg.HiddenSize, 0.1)
		wv := randF32(kvDim*cfg.HiddenSize, 0.1)
		wo := randF32(cfg.HiddenSize*qDim, 0.1)
		wGateUp := randF32(2*cfg.IntermediateSize*cfg.HiddenSize, 0.1)
		wDown := randF32(cfg.HiddenSize*cfg.IntermediateSize, 0.1)

		weights[p+"norm1_w"] = n1
		weights[p+"norm2_w"] = n2
		weights[p+"wq"] = wq
		weights[p+"wk"] = wk
		weights[p+"wv"] = wv
		weights[p+"wo"] = wo
		weights[p+"wgate_up"] = wGateUp
		weights[p+"wdown"] = wDown

		gateLen := cfg.IntermediateSize * cfg.HiddenSize
		refEmbed, _ := NewLinearWeightF32(cfg.VocabSize, cfg.HiddenSize, embedData)
		_ = refEmbed
		qW, _ := NewLinearWeightF32(qDim, cfg.HiddenSize, wq)
		kW, _ := NewLinearWeightF32(kvDim, cfg.HiddenSize, wk)
		vW, _ := NewLinearWeightF32(kvDim, cfg.HiddenSize, wv)
		oW, _ := NewLinearWeightF32(cfg.HiddenSize, qDim, wo)
		gW, _ := NewLinearWeightF32(cfg.IntermediateSize, cfg.HiddenSize, wGateUp[:gateLen])
		uW, _ := NewLinearWeightF32(cfg.IntermediateSize, cfg.HiddenSize, wGateUp[gateLen:])
		dW, _ := NewLinearWeightF32(cfg.HiddenSize, cfg.IntermediateSize, wDown)
		refLayers[l] = DecoderLayerWeights{
			InputLayernorm:         n1,
			QProj:                  qW,
			KProj:                  kW,
			VProj:                  vW,
			OProj:                  oW,
			PostAttentionLayernorm: n2,
			GateProj:               gW,
			UpProj:                 uW,
			DownProj:               dW,
		}
	}
	refEmbed, _ := NewLinearWeightF32(cfg.VocabSize, cfg.HiddenSize, embedData)
	refModel, err := NewDecoderModel(cfg, refEmbed, refLayers, finalNorm, nil)
	if err != nil {
		t.Fatalf("NewDecoderModel ref: %v", err)
	}

	outDir := t.TempDir()
	f32Path := filepath.Join(outDir, "looped_f32.mll")
	q8Path := filepath.Join(outDir, "looped_q8.mll")

	repF32, err := ExportDecoderModelToMLL(ExportDecoderMLLOptions{
		OutPath:       f32Path,
		ModelName:     "inkling-looped-test",
		Config:        cfg,
		Weights:       weights,
		TokenizerJSON: tokJSON,
		WeightFormat:  WeightFormatF32,
		GroupSize:     16,
	})
	if err != nil {
		t.Fatalf("ExportDecoderModelToMLL f32: %v", err)
	}
	if repF32.Config.LogicalLayers() != 8 {
		t.Fatalf("expected LogicalLayers=8 (1 + 2*3 + 1), got %d", repF32.Config.LogicalLayers())
	}

	if _, err := ExportDecoderModelToMLL(ExportDecoderMLLOptions{
		OutPath:       q8Path,
		ModelName:     "inkling-looped-test-q8",
		Config:        cfg,
		Weights:       weights,
		TokenizerJSON: tokJSON,
		WeightFormat:  WeightFormatQ8,
		GroupSize:     16,
	}); err != nil {
		t.Fatalf("ExportDecoderModelToMLL q8: %v", err)
	}

	pkgF32, err := LoadPretrainedLMPackage(f32Path)
	if err != nil {
		t.Fatalf("LoadPretrainedLMPackage f32: %v", err)
	}
	defer pkgF32.Model.Close()

	// Verify Looped+SWA+Softcap config fields round-tripped cleanly.
	if pkgF32.Config.LoopStart != 1 || pkgF32.Config.LoopEnd != 3 || pkgF32.Config.LoopPasses != 3 ||
		pkgF32.Config.SlidingWindowSize != 8 || pkgF32.Config.GlobalLayerStride != 2 ||
		pkgF32.Config.FinalLogitSoftcap != 30.0 || pkgF32.Config.LogicalLayers() != 8 {
		t.Fatalf("Looped+SWA config mismatch after .mll load: %+v", pkgF32.Config)
	}

	prompt := tok.Encode("func add(a, b int) int {")
	refCache, _ := refModel.NewKVCache(KVCacheModeDense, 0, 64)
	refLogits, err := refModel.Prefill(prompt, refCache)
	if err != nil {
		t.Fatalf("ref prefill: %v", err)
	}
	loadedCache, _ := pkgF32.Model.NewKVCache(KVCacheModeDense, 0, 64)
	loadedLogits, err := pkgF32.Model.Prefill(prompt, loadedCache)
	if err != nil {
		t.Fatalf("loaded prefill: %v", err)
	}
	if diff := maxAbsDiffF32(refLogits, loadedLogits); diff > 1e-5 {
		t.Fatalf("loaded vs ref logits max_abs_diff = %g, want <= 1e-5", diff)
	}

	pkgQ8, err := LoadPretrainedLMPackage(q8Path)
	if err != nil {
		t.Fatalf("LoadPretrainedLMPackage q8: %v", err)
	}
	defer pkgQ8.Model.Close()
	q8Cache, _ := pkgQ8.Model.NewKVCache(KVCacheModeDense, 0, 64)
	q8Logits, err := pkgQ8.Model.Prefill(prompt, q8Cache)
	if err != nil {
		t.Fatalf("q8 prefill: %v", err)
	}
	if cos := cosineSimF32(q8Logits, refLogits); cos < 0.998 {
		t.Fatalf("q8 looped logits cosine = %.5f, want >= 0.998", cos)
	}
}

func TestPackTLMSequencesAndMLMASTMasking(t *testing.T) {
	_, tok, err := TrainByteBPETokenizer(ByteBPETrainConfig{
		Texts: []string{
			"package main\nfunc alpha(x int) int { return x + 1 }\n",
			"<|repo_ctx|>// file: a.go\n<|fim_prefix|>func beta() int {\n<|fim_suffix|>}\n<|fim_middle|>\treturn 42\n",
		},
		VocabSize:     320,
		MinFreq:       1,
		SpecialTokens: DefaultCodeSpecialTokens(),
		Workers:       1,
	})
	if err != nil {
		t.Fatalf("TrainByteBPETokenizer: %v", err)
	}

	fimText := "<|repo_ctx|>// file: a.go\n<|fim_prefix|>func beta() int {\n<|fim_suffix|>}\n<|fim_middle|>\treturn 42\n"
	in, tgt, numSeqs, err := packTLMSequences([]CorpusSample{{Text: fimText}}, tok, 64, true)
	if err != nil {
		t.Fatalf("packTLMSequences: %v", err)
	}
	if numSeqs != 1 || len(in) != 64 || len(tgt) != 64 {
		t.Fatalf("unexpected packed shape: numSeqs=%d in=%d tgt=%d", numSeqs, len(in), len(tgt))
	}
	fimMidID, _ := tok.TokenID("<|fim_middle|>")
	midPos := -1
	for i, id := range in {
		if id == fimMidID {
			midPos = i
			break
		}
	}
	if midPos < 0 {
		t.Fatalf("missing <|fim_middle|> token in packed sequence")
	}
	for i := 0; i < midPos; i++ {
		if tgt[i] != -100 {
			t.Fatalf("expected prompt target[%d] = -100 before <|fim_middle|> (midPos=%d), got %d", i, midPos, tgt[i])
		}
	}
	if tgt[midPos] < 0 {
		t.Fatalf("expected valid target right after <|fim_middle|> at %d, got %d", midPos, tgt[midPos])
	}

	// Verify AST-span masking prioritizes MaskSpans in MLM.
	codeText := "func computeSum(alpha int, beta int) int { return alpha + beta }"
	alphaIdx := strings.Index(codeText, "alpha")
	betaIdx := strings.Index(codeText, "beta")
	sample := CorpusSample{
		Text: codeText,
		MaskSpans: []MaskByteSpan{
			{StartByte: uint32(alphaIdx), EndByte: uint32(alphaIdx + len("alpha")), Kind: "ident"},
			{StartByte: uint32(betaIdx), EndByte: uint32(betaIdx + len("beta")), Kind: "ident"},
		},
	}
	rng := rand.New(rand.NewSource(7))
	nonSpec := collectNonSpecialTokenIDs(tok)
	bTok, bTgt, masked, _ := buildMLMBatch([]CorpusSample{sample}, 0, 1, 64, tok, nonSpec, 0.15, rng)
	if len(bTok) != 64 || len(bTgt) != 64 || masked == 0 {
		t.Fatalf("unexpected MLM batch: masked=%d", masked)
	}
	unmaskedValid := 0
	for _, v := range bTgt {
		if v == -100 {
			unmaskedValid++
		}
	}
	if unmaskedValid != 64-masked {
		t.Fatalf("expected %d positions with target=-100, got %d", 64-masked, unmaskedValid)
	}
}

func TestRunNativeLMTraining_LoopedSWAAndResumeCUDA(t *testing.T) {
	dir := t.TempDir()
	corpusPath := filepath.Join(dir, "corpus.jsonl")
	lines := []string{
		`{"text":"<|repo_ctx|>// go\n<|fim_prefix|>func add(a, b int) int {\n<|fim_suffix|>}\n<|fim_middle|>\treturn a + b\n"}`,
		`{"text":"<|repo_ctx|>// go\n<|fim_prefix|>func mul(a, b int) int {\n<|fim_suffix|>}\n<|fim_middle|>\treturn a * b\n"}`,
		`{"text":"package math\nfunc square(x int) int {\n\treturn x * x\n}\n"}`,
		`{"text":"package math\nfunc double(x int) int {\n\treturn x + x\n}\n"}`,
	}
	if err := os.WriteFile(corpusPath, []byte(strings.Join(lines, "\n")+"\n"), 0o644); err != nil {
		t.Fatalf("write corpus: %v", err)
	}

	outMLL := filepath.Join(dir, "tlm_q8.mll")
	outQ4 := filepath.Join(dir, "tlm_q4.mll")
	ckptPath := filepath.Join(dir, "tlm.ckpt")

	rep, err := RunNativeLMTraining(NativeLMTrainConfig{
		CorpusPaths:       []string{corpusPath},
		OutPath:           outMLL,
		OutQ4Path:         outQ4,
		ModelName:         "test-looped-tlm",
		WeightFormat:      WeightFormatQ8,
		GroupSize:         16,
		VocabSize:         320,
		Steps:             16,
		WarmupSteps:       2,
		BatchSize:         2,
		GradAccumSteps:    1,
		SeqLen:            32,
		ModelDim:          64,
		FFNDim:            128,
		NumLayers:         3,
		NumQHeads:         4,
		NumKVHeads:        2,
		LoopStart:         1,
		LoopEnd:           2,
		LoopPasses:        2,
		SlidingWindowSize: 16,
		GlobalLayerStride: 2,
		LearningRate:      2e-3,
		UseCUDAGraph:      true,
		TieEmbeddings:     true,
		MaskPrompt:        true,
		CheckpointOut:     ckptPath,
	})
	if err != nil {
		if isCUDAUnavailableErr(err) {
			t.Skipf("CUDA unavailable: %v", err)
		}
		t.Fatalf("RunNativeLMTraining: %v", err)
	}
	if rep.FinalLoss >= rep.InitialLoss {
		t.Fatalf("expected TLM loss to decrease: initial=%.4f final=%.4f", rep.InitialLoss, rep.FinalLoss)
	}
	if rep.LogicalLayers != 4 {
		t.Fatalf("expected LogicalLayers=4, got %d", rep.LogicalLayers)
	}

	pkgQ8, err := LoadPretrainedLMPackage(outMLL)
	if err != nil {
		t.Fatalf("LoadPretrainedLMPackage q8: %v", err)
	}
	defer pkgQ8.Model.Close()
	if pkgQ8.Config.LoopPasses != 2 || pkgQ8.Config.SlidingWindowSize != 16 {
		t.Fatalf("expected Looped+SWA metadata in loaded package, got %+v", pkgQ8.Config)
	}
	if _, err := os.Stat(outQ4); err != nil {
		t.Fatalf("expected q4 .mll export at %s: %v", outQ4, err)
	}
	if _, err := os.Stat(ckptPath); err != nil {
		t.Fatalf("expected checkpoint at %s: %v", ckptPath, err)
	}

	// Verify GradAccumSteps=2 + ResumePath works cleanly.
	outResume := filepath.Join(dir, "tlm_resumed.mll")
	rep2, err := RunNativeLMTraining(NativeLMTrainConfig{
		CorpusPaths:       []string{corpusPath},
		OutPath:           outResume,
		WeightFormat:      WeightFormatF32,
		GroupSize:         16,
		VocabSize:         320,
		Steps:             4,
		BatchSize:         2,
		GradAccumSteps:    2,
		SeqLen:            32,
		ModelDim:          64,
		FFNDim:            128,
		NumLayers:         3,
		NumQHeads:         4,
		NumKVHeads:        2,
		LoopStart:         1,
		LoopEnd:           2,
		LoopPasses:        2,
		SlidingWindowSize: 16,
		GlobalLayerStride: 2,
		LearningRate:      1e-3,
		TieEmbeddings:     true,
		ResumePath:        ckptPath,
	})
	if err != nil {
		t.Fatalf("RunNativeLMTraining resume + grad-accum: %v", err)
	}
	if rep2.Steps != 4 {
		t.Fatalf("expected 4 resumed steps, got %d", rep2.Steps)
	}
}

func TestRunNativeMLMAndEmbedFastTransfer_CUDA(t *testing.T) {
	dir := t.TempDir()
	mlmCorpus := filepath.Join(dir, "ast_mlm.jsonl")
	mlmLines := []string{
		`{"repo":"r","file":"a.go","language":"go","text":"func addNums(x int, y int) int { return x + y }","mask_spans":[{"start_byte":5,"end_byte":12,"kind":"decl"},{"start_byte":13,"end_byte":14,"kind":"ident"}]}`,
		`{"repo":"r","file":"b.go","language":"go","text":"func subNums(a int, b int) int { return a - b }","mask_spans":[{"start_byte":5,"end_byte":12,"kind":"decl"},{"start_byte":13,"end_byte":14,"kind":"ident"}]}`,
	}
	if err := os.WriteFile(mlmCorpus, []byte(strings.Join(mlmLines, "\n")+"\n"), 0o644); err != nil {
		t.Fatalf("write mlm corpus: %v", err)
	}

	pairsPath := filepath.Join(dir, "pairs.jsonl")
	pairLines := []string{
		`{"query":"add two integers","positive":"func addNums(x int, y int) int { return x + y }"}`,
		`{"query":"subtract two numbers","positive":"func subNums(a int, b int) int { return a - b }"}`,
		`{"query":"multiply integers","positive":"func mulNums(a int, b int) int { return a * b }"}`,
		`{"query":"divide integers","positive":"func divNums(a int, b int) int { return a / b }"}`,
	}
	if err := os.WriteFile(pairsPath, []byte(strings.Join(pairLines, "\n")+"\n"), 0o644); err != nil {
		t.Fatalf("write pairs: %v", err)
	}

	mlmCkpt := filepath.Join(dir, "mlm.ckpt")
	hfDir := filepath.Join(dir, "mlm_hf")

	mlmRep, err := RunNativeMLMTraining(NativeMLMTrainConfig{
		CorpusPaths:   []string{mlmCorpus},
		OutCheckpoint: mlmCkpt,
		OutHFDir:      hfDir,
		VocabSize:     320,
		Steps:         12,
		WarmupSteps:   2,
		BatchSize:     2,
		SeqLen:        32,
		ModelDim:      64,
		FFNDim:        128,
		NumLayers:     2,
		NumQHeads:     4,
		NumKVHeads:    4,
		MaskProb:      0.20,
		LearningRate:  2e-3,
	})
	if err != nil {
		if isCUDAUnavailableErr(err) {
			t.Skipf("CUDA unavailable: %v", err)
		}
		t.Fatalf("RunNativeMLMTraining: %v", err)
	}
	if mlmRep.ASTSpanSamples != 2 || mlmRep.MaskedTokens == 0 {
		t.Fatalf("expected AST-span MLM stats, got %+v", mlmRep)
	}
	if _, err := os.Stat(filepath.Join(hfDir, "model.safetensors")); err != nil {
		t.Fatalf("expected HF safetensors export: %v", err)
	}

	embedOut := filepath.Join(dir, "embed.weights.json")
	embRep, err := RunNativeEmbedFastTraining(NativeEmbedFastTrainConfig{
		PairPaths:           []string{pairsPath},
		InitMLMPath:         mlmCkpt,
		OutPath:             embedOut,
		Steps:               15,
		BatchSize:           4,
		SeqLen:              32,
		ModelDim:            64,
		FFNDim:              128,
		NumLayers:           2,
		NumHeads:            4,
		NumKVHeads:          4,
		MatryoshkaDims:      []int{32, 64},
		TurboQuantNoiseBits: 4,
		LearningRate:        2e-3,
	})
	if err != nil {
		t.Fatalf("RunNativeEmbedFastTraining: %v", err)
	}
	if embRep.TransferredTensors == 0 {
		t.Fatalf("expected TransferredTensors > 0 from MLM checkpoint")
	}
	if embRep.FinalLoss >= embRep.InitialLoss {
		t.Fatalf("expected contrastive loss to decrease: initial=%.4f final=%.4f", embRep.InitialLoss, embRep.FinalLoss)
	}
	if embRep.CosineSeparation <= 0 {
		t.Fatalf("expected positive cosine separation > 0, got %.4f (pos=%.4f neg=%.4f)",
			embRep.CosineSeparation, embRep.MeanPosCosine, embRep.MeanNegCosine)
	}
	if _, err := os.Stat(embedOut); err != nil {
		t.Fatalf("expected embedder weights output at %s: %v", embedOut, err)
	}
}

func isCUDAUnavailableErr(err error) bool {
	if err == nil {
		return false
	}
	msg := err.Error()
	return strings.Contains(msg, "requires linux && cgo") ||
		strings.Contains(msg, "provider not registered") ||
		strings.Contains(msg, "cuda runtime unavailable")
}

func TestLoadHFSafeTensorsForEngine_GateUpFusionAndUntied(t *testing.T) {
	dir := t.TempDir()
	vocab := 16
	d := 8
	ffn := 12
	qHeads := 2
	kvHeads := 1
	headDim := d / qHeads
	qDim := qHeads * headDim
	kvDim := kvHeads * headDim

	seq := func(n int, start float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = start + float32(i)*0.01
		}
		return out
	}

	gate0 := seq(ffn*d, 1.0)
	up0 := seq(ffn*d, 2.0)
	tensors := map[string]syntheticSafeTensorEntry{
		"model.embed_tokens.weight":           {dtype: "BF16", shape: []int{vocab, d}, data: seq(vocab*d, 0.1)},
		"model.norm.weight":                   {dtype: "F32", shape: []int{d}, data: seq(d, 1.0)},
		"lm_head.weight":                      {dtype: "F32", shape: []int{vocab, d}, data: seq(vocab*d, 0.2)},
		"model.layers.0.input_layernorm.weight":          {dtype: "F32", shape: []int{d}, data: seq(d, 1.0)},
		"model.layers.0.post_attention_layernorm.weight": {dtype: "F32", shape: []int{d}, data: seq(d, 1.0)},
		"model.layers.0.self_attn.q_proj.weight":         {dtype: "F32", shape: []int{qDim, d}, data: seq(qDim*d, 0.3)},
		"model.layers.0.self_attn.k_proj.weight":         {dtype: "F32", shape: []int{kvDim, d}, data: seq(kvDim*d, 0.4)},
		"model.layers.0.self_attn.v_proj.weight":         {dtype: "F32", shape: []int{kvDim, d}, data: seq(kvDim*d, 0.5)},
		"model.layers.0.self_attn.o_proj.weight":         {dtype: "F32", shape: []int{d, qDim}, data: seq(d*qDim, 0.6)},
		"model.layers.0.mlp.gate_proj.weight":            {dtype: "F32", shape: []int{ffn, d}, data: gate0},
		"model.layers.0.mlp.up_proj.weight":              {dtype: "F32", shape: []int{ffn, d}, data: up0},
		"model.layers.0.mlp.down_proj.weight":            {dtype: "F32", shape: []int{d, ffn}, data: seq(d*ffn, 0.7)},
	}
	writeSyntheticSafeTensorsFile(t, filepath.Join(dir, "model.safetensors"), tensors)

	loaded, err := loadHFSafeTensorsForEngine(dir, backend.FastTransformerConfig{
		VocabSize:     vocab,
		ModelDim:      d,
		FFNDim:        ffn,
		NumLayers:     1,
		NumQHeads:     qHeads,
		NumKVHeads:    kvHeads,
		UseRMSNorm:    true,
		UseSwiGLU:     true,
		TieEmbeddings: false,
	})
	if err != nil {
		t.Fatalf("loadHFSafeTensorsForEngine: %v", err)
	}
	wgu := loaded["layer.0.wgate_up"]
	if len(wgu) != 2*ffn*d {
		t.Fatalf("wgate_up len = %d, want %d", len(wgu), 2*ffn*d)
	}
	if diff := maxAbsDiffF32(wgu[:ffn*d], gate0); diff > 1e-6 {
		t.Fatalf("wgate_up gate half mismatch: %g", diff)
	}
	if diff := maxAbsDiffF32(wgu[ffn*d:], up0); diff > 1e-6 {
		t.Fatalf("wgate_up up half mismatch: %g", diff)
	}
	if len(loaded["lm_head"]) != vocab*d {
		t.Fatalf("expected untied lm_head len=%d, got %d", vocab*d, len(loaded["lm_head"]))
	}
}

func TestRunNativeLMTraining_InitHFAndOutHF_CUDA(t *testing.T) {
	dir := t.TempDir()
	corpusPath := filepath.Join(dir, "corpus.jsonl")
	lines := []string{
		`{"text":"<|repo_ctx|>// go\n<|fim_prefix|>func add(a, b int) int {\n<|fim_suffix|>}\n<|fim_middle|>\treturn a + b\n"}`,
		`{"text":"<|repo_ctx|>// go\n<|fim_prefix|>func sub(a, b int) int {\n<|fim_suffix|>}\n<|fim_middle|>\treturn a - b\n"}`,
	}
	if err := os.WriteFile(corpusPath, []byte(strings.Join(lines, "\n")+"\n"), 0o644); err != nil {
		t.Fatalf("write corpus: %v", err)
	}

	tokJSON, tok, err := TrainByteBPETokenizer(ByteBPETrainConfig{
		Texts: []string{
			"func add(a, b int) int {\n\treturn a + b\n}\n",
			"func sub(a, b int) int {\n\treturn a - b\n}\n",
		},
		VocabSize:     320,
		MinFreq:       1,
		SpecialTokens: DefaultCodeSpecialTokens(),
		Workers:       1,
	})
	if err != nil {
		t.Fatalf("TrainByteBPETokenizer: %v", err)
	}
	eosID, _ := tok.EOSTokenID()
	vocabSize := tok.VocabSize()

	seedCfg := DecoderConfig{
		ModelType:             "llama",
		VocabSize:             vocabSize,
		HiddenSize:            64,
		IntermediateSize:      128,
		NumHiddenLayers:       2,
		NumAttentionHeads:     4,
		NumKeyValueHeads:      2,
		HeadDim:               16,
		MaxPositionEmbeddings: 128,
		RMSNormEps:            1e-6,
		RopeTheta:             1000000.0,
		TieWordEmbeddings:     true,
		EOSTokenID:            &eosID,
		EOSTokenIDs:           []int32{eosID},
	}
	seedModel := buildSyntheticDecoderModel(t, seedCfg, 5150, WeightFormatF32)
	seedMLL := filepath.Join(dir, "seed.mll")
	if _, err := ExportDecoderModelToMLL(ExportDecoderMLLOptions{
		OutPath:       seedMLL,
		ModelName:     "seed-llama",
		Config:        seedCfg,
		Weights:       decoderModelToF32Map(seedModel),
		TokenizerJSON: tokJSON,
		WeightFormat:  WeightFormatF32,
		GroupSize:     16,
	}); err != nil {
		t.Fatalf("ExportDecoderModelToMLL seed: %v", err)
	}

	initHFDir := filepath.Join(dir, "init_hf")
	if _, err := ExportMLLToHuggingFace(ExportHFOptions{
		ModelPath: seedMLL,
		OutDir:    initHFDir,
		DType:     "bf16",
	}); err != nil {
		t.Fatalf("ExportMLLToHuggingFace init_hf: %v", err)
	}

	outMLL := filepath.Join(dir, "warm_started.mll")
	outHFDir := filepath.Join(dir, "out_hf")
	rep, err := RunNativeLMTraining(NativeLMTrainConfig{
		CorpusPaths:       []string{corpusPath},
		InitHFDir:         initHFDir,
		OutPath:           outMLL,
		OutHFDir:          outHFDir,
		ModelName:         "warm-started-looped",
		WeightFormat:      WeightFormatQ8,
		GroupSize:         16,
		Steps:             8,
		WarmupSteps:       1,
		BatchSize:         2,
		GradAccumSteps:    1,
		SeqLen:            32,
		ModelDim:          64,
		FFNDim:            128,
		NumLayers:         2,
		NumQHeads:         4,
		NumKVHeads:        2,
		LoopStart:         0,
		LoopEnd:           2,
		LoopPasses:        2,
		SlidingWindowSize: 16,
		GlobalLayerStride: 2,
		LearningRate:      1e-3,
		TieEmbeddings:     true,
	})
	if err != nil {
		if isCUDAUnavailableErr(err) {
			t.Skipf("CUDA unavailable: %v", err)
		}
		t.Fatalf("RunNativeLMTraining with InitHFDir+OutHFDir: %v", err)
	}
	if rep.VocabSize != vocabSize {
		t.Fatalf("expected reused InitHFDir tokenizer vocabSize=%d, got %d", vocabSize, rep.VocabSize)
	}
	if rep.HFExportReport == nil || !rep.HFExportReport.CustomModeling || rep.HFExportDir != outHFDir {
		t.Fatalf("expected custom HF export report in %s, got %+v", outHFDir, rep.HFExportReport)
	}
	for _, f := range []string{"model.safetensors", "config.json", "tokenizer.json", "README.md", "LICENSE", "configuration_eos_loop.py", "modeling_eos_loop.py"} {
		if _, err := os.Stat(filepath.Join(outHFDir, f)); err != nil {
			t.Fatalf("missing OutHFDir file %s: %v", f, err)
		}
	}
}

func TestPackTLMSequences_StringBoundaryMaskingChatMLAndMultiTokenFIM(t *testing.T) {
	_, tok, err := TrainByteBPETokenizer(ByteBPETrainConfig{
		Texts: []string{
			"package main\nfunc helper() int { return 7 }\n",
			"Task: return wrapped error\nreturn nil, err\n",
		},
		VocabSize:     320,
		MinFreq:       1,
		SpecialTokens: []string{"<|endoftext|>", "<|pad|>", "<|im_start|>", "<|im_end|>"},
		Workers:       1,
	})
	if err != nil {
		t.Fatalf("TrainByteBPETokenizer: %v", err)
	}
	eosID, _, _ := resolveSpecialTokenIDs(tok)

	t.Run("chatml_masks_prompt_and_keeps_single_eos", func(t *testing.T) {
		prompt := "<|im_start|>user\nreturn 7\n<|im_end|>\n<|im_start|>assistant\n"
		comp := "return 7"
		text := prompt + comp + "<|endoftext|>"
		promptIDs := tok.Encode(prompt)
		compIDs := tok.Encode(comp)

		in, tgt, numSeqs, err := packTLMSequences([]CorpusSample{{Text: text}}, tok, 64, true)
		if err != nil || numSeqs != 1 || len(in) != 64 {
			t.Fatalf("packTLMSequences err=%v numSeqs=%d len=%d", err, numSeqs, len(in))
		}
		for i := 0; i < len(promptIDs)-1; i++ {
			if tgt[i] != -100 {
				t.Fatalf("expected prompt tgt[%d] == -100, got %d", i, tgt[i])
			}
		}
		if tgt[len(promptIDs)-1] != compIDs[0] {
			t.Fatalf("expected boundary tgt[%d] == %d, got %d", len(promptIDs)-1, compIDs[0], tgt[len(promptIDs)-1])
		}
		eosCount := 0
		for _, id := range in {
			if id == eosID {
				eosCount++
			}
		}
		// Only one EOS token should follow comp (not duplicated).
		if eosCount != 1 {
			t.Fatalf("expected 1 EOS token in packed sequence, got %d (in=%v)", eosCount, in[:len(promptIDs)+len(compIDs)+2])
		}
	})

	t.Run("multi_token_fim_middle_masks_prompt", func(t *testing.T) {
		prompt := "<|fim_prefix|>func f() {\n<|fim_suffix|>}\n<|fim_middle|>"
		comp := "\treturn 7\n"
		promptIDs := tok.Encode(prompt)
		compIDs := tok.Encode(comp)

		_, tgt, numSeqs, err := packTLMSequences([]CorpusSample{{Text: prompt + comp}}, tok, 64, true)
		if err != nil || numSeqs != 1 {
			t.Fatalf("packTLMSequences err=%v numSeqs=%d", err, numSeqs)
		}
		for i := 0; i < len(promptIDs)-1; i++ {
			if tgt[i] != -100 {
				t.Fatalf("expected multi-token FIM prompt tgt[%d] == -100, got %d", i, tgt[i])
			}
		}
		if tgt[len(promptIDs)-1] != compIDs[0] {
			t.Fatalf("expected completion token %d at boundary %d, got %d", compIDs[0], len(promptIDs)-1, tgt[len(promptIDs)-1])
		}
	})
}

func TestScheduledLR_WSDAndCosine(t *testing.T) {
	// step is 0-indexed [0, totalSteps).
	// Cosine: step 9 (10th warmup step) -> peak, step 99 (final) -> minLR.
	if got := scheduledLR("cosine", 1e-3, 1e-4, 9, 10, 100, 0.2); math.Abs(float64(got-1e-3)) > 1e-6 {
		t.Fatalf("cosine warmup end = %g want 1e-3", got)
	}
	if got := scheduledLR("cosine", 1e-3, 1e-4, 99, 10, 100, 0.2); math.Abs(float64(got-1e-4)) > 1e-6 {
		t.Fatalf("cosine end = %g want 1e-4", got)
	}

	// WSD (warmup=10, total=100, decayFrac=0.2 -> decayStart=80):
	// Step 4 (5th of 10) -> 0.5 * peak
	if got := scheduledLR("wsd", 1e-3, 1e-4, 4, 10, 100, 0.2); math.Abs(float64(got-5e-4)) > 1e-6 {
		t.Fatalf("wsd warmup mid = %g want 5e-4", got)
	}
	// Step 50 (plateau) -> exact peak
	if got := scheduledLR("wsd", 1e-3, 1e-4, 50, 10, 100, 0.2); math.Abs(float64(got-1e-3)) > 1e-6 {
		t.Fatalf("wsd plateau = %g want 1e-3", got)
	}
	// Step 79 (last plateau step before decayStart=80) -> exact peak
	if got := scheduledLR("wsd", 1e-3, 1e-4, 79, 10, 100, 0.2); math.Abs(float64(got-1e-3)) > 1e-6 {
		t.Fatalf("wsd pre-decay = %g want 1e-3", got)
	}
	// Step 90 (mid decay) -> strictly between minLR and peak
	if got := scheduledLR("wsd", 1e-3, 1e-4, 90, 10, 100, 0.2); got <= 1e-4 || got >= 1e-3 {
		t.Fatalf("wsd mid decay = %g expected strictly in (1e-4, 1e-3)", got)
	}
	// Step 99 (final) -> minLR
	if got := scheduledLR("wsd", 1e-3, 1e-4, 99, 10, 100, 0.2); math.Abs(float64(got-1e-4)) > 1e-6 {
		t.Fatalf("wsd end = %g want 1e-4", got)
	}
	// WSD with decayFrac <= 0 holds constant peak across entire plateau.
	if got := scheduledLR("wsd", 1e-3, 1e-4, 99, 10, 100, 0.0); math.Abs(float64(got-1e-3)) > 1e-6 {
		t.Fatalf("wsd no-decay plateau end = %g want 1e-3", got)
	}
}

func TestComputeBatchDocIDs(t *testing.T) {
	// 2 sequences of length 6, EOS = 0.
	in := []int32{
		5, 6, 0, 7, 8, 9, // doc 0: [5,6,0], doc 1: [7,8,9]
		0, 2, 0, 3, 0, 4, // doc 0: [0], doc 1: [2,0], doc 2: [3,0], doc 3: [4]
	}
	got := computeBatchDocIDs(in, 2, 6, 0)
	want := []int32{
		0, 0, 0, 1, 1, 1,
		0, 1, 1, 2, 2, 3,
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("docIDs[%d] = %d want %d (got=%v)", i, got[i], want[i], got)
		}
	}
}

func TestRunNativeLMTraining_QKNormSoftcapQATDocMaskWSDAndValEval(t *testing.T) {
	tmp := t.TempDir()
	trainPath := filepath.Join(tmp, "train.jsonl")
	valPath := filepath.Join(tmp, "val.jsonl")
	var sb strings.Builder
	for i := 0; i < 40; i++ {
		sb.WriteString(`{"text":"package main\nfunc add(a, b int) int { return a + b }\n"}` + "\n")
		sb.WriteString(`{"text":"package main\nfunc mul(a, b int) int { return a * b }\n"}` + "\n")
	}
	if err := os.WriteFile(trainPath, []byte(sb.String()), 0o644); err != nil {
		t.Fatalf("write train corpus: %v", err)
	}
	if err := os.WriteFile(valPath, []byte(sb.String()), 0o644); err != nil {
		t.Fatalf("write val corpus: %v", err)
	}

	outQ4 := filepath.Join(tmp, "mini-qat-q4.mll")
	outQ8 := filepath.Join(tmp, "mini-qat-q8.mll")
	rep, err := RunNativeLMTraining(NativeLMTrainConfig{
		CorpusPaths:       []string{trainPath},
		ValCorpusPaths:    []string{valPath},
		OutPath:           outQ8,
		OutQ4Path:         outQ4,
		ModelName:         "mini-qat-test",
		VocabSize:         320,
		ModelDim:          64,
		FFNDim:            128,
		NumLayers:         4,
		LoopStart:         1,
		LoopEnd:           3,
		LoopPasses:        2,
		SlidingWindowSize: 16,
		GlobalLayerStride: 2,
		NumQHeads:         2,
		NumKVHeads:        1,
		TieEmbeddings:     true,
		UseQKNorm:         true,
		FinalLogitSoftcap: 30.0,
		QATBits:           4,
		QATGroupSize:      64,
		UseDocMask:        true,
		UseBF16:           true,
		UseCUDAGraph:      true,
		SeqLen:            32,
		BatchSize:         2,
		GradAccumSteps:    2,
		Steps:             10,
		WarmupSteps:       2,
		LRSchedule:        "wsd",
		WSDDecayFrac:      0.3,
		LearningRate:      5e-3,
		EvalEvery:         5,
		EvalBatches:       2,
		WeightFormat:      WeightFormatQ8,
		GroupSize:         64,
	})
	if err != nil {
		if isCUDAUnavailableErr(err) {
			t.Skipf("CUDA unavailable: %v", err)
		}
		t.Fatalf("RunNativeLMTraining: %v", err)
	}
	if !rep.UseQKNorm || !rep.UseDocMask || rep.QATBits != 4 || rep.LRSchedule != "wsd" {
		t.Fatalf("unexpected report flags: %+v", rep)
	}
	if rep.FinalValLoss <= 0 || rep.BestValLoss <= 0 || rep.FinalValPPL <= 1.0 {
		t.Fatalf("expected valid validation metrics, got valLoss=%.4f bestVal=%.4f ppl=%.4f",
			rep.FinalValLoss, rep.BestValLoss, rep.FinalValPPL)
	}
	if rep.FinalLoss >= rep.InitialLoss {
		t.Fatalf("expected training loss to decrease: init=%.4f final=%.4f", rep.InitialLoss, rep.FinalLoss)
	}

	// Verify exported Q4 .mll loads cleanly, preserves UseQKNorm + FinalLogitSoftcap, and runs TQ4 KV prefill.
	pkg, err := LoadPretrainedLMPackage(outQ4)
	if err != nil {
		t.Fatalf("LoadPretrainedLMPackage(%s): %v", outQ4, err)
	}
	defer pkg.Model.Close()
	if !pkg.Config.UseQKNorm || pkg.Config.FinalLogitSoftcap != 30.0 {
		t.Fatalf("exported Q4 config lost QK-Norm/Softcap: %+v", pkg.Config)
	}
	kv, err := pkg.Model.NewKVCache(KVCacheModeTurboQuant, 4, 64)
	if err != nil {
		t.Fatalf("NewKVCache TQ4: %v", err)
	}
	logits, err := pkg.Model.Prefill([]int32{1, 2, 3, 4}, kv)
	if err != nil {
		t.Fatalf("Prefill: %v", err)
	}
	if len(logits) != pkg.Config.VocabSize {
		t.Fatalf("logits len=%d want %d", len(logits), pkg.Config.VocabSize)
	}
	for i, v := range logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || math.Abs(float64(v)) > 30.01 {
			t.Fatalf("logit[%d]=%g violated softcap(30) or finiteness", i, v)
		}
	}
}
