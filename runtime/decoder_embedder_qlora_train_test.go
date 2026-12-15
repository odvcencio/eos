package eosruntime

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestDecoderEmbedderQLoRATrainAndServe(t *testing.T) {
	srcDir, refModel := createSyntheticHFModelDir(t, "qwen3", false, true, false)

	// Rewrite tokenizer.json with post_processor appending <|endoftext|> and unprefixed Qwen3 safetensors without lm_head.weight.
	tokBytes, err := os.ReadFile(filepath.Join(srcDir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	var tokDoc map[string]any
	if err := json.Unmarshal(tokBytes, &tokDoc); err != nil {
		t.Fatal(err)
	}
	eosID, ok := refModel.Tokenizer.EOSTokenID()
	if !ok {
		t.Fatal("expected EOSTokenID on test tokenizer")
	}
	eosStr, _ := refModel.Tokenizer.TokenString(eosID)
	tokDoc["post_processor"] = map[string]any{
		"type": "Sequence",
		"processors": []any{
			map[string]any{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
			map[string]any{
				"type": "TemplateProcessing",
				"single": []any{
					map[string]any{"Sequence": map[string]any{"id": "A", "type_id": 0}},
					map[string]any{"SpecialToken": map[string]any{"id": eosStr, "type_id": 0}},
				},
				"special_tokens": map[string]any{
					eosStr: map[string]any{"id": eosStr, "ids": []int32{eosID}, "tokens": []string{eosStr}},
				},
			},
		},
	}
	updatedTokBytes, err := json.Marshal(tokDoc)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(srcDir, "tokenizer.json"), updatedTokBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(srcDir, "1_Pooling"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(srcDir, "1_Pooling", "config.json"), []byte(`{"pooling_mode_lasttoken": true}`), 0o644); err != nil {
		t.Fatal(err)
	}
	unprefixed := map[string]syntheticSafeTensorEntry{
		"embed_tokens.weight": {dtype: "F32", shape: []int{refModel.EmbedTokens.Rows, refModel.EmbedTokens.Cols}, data: refModel.EmbedTokens.F32},
		"norm.weight":         {dtype: "F32", shape: []int{len(refModel.Norm)}, data: refModel.Norm},
	}
	for l, lw := range refModel.Layers {
		prefix := "layers." + string(rune('0'+l)) + "."
		unprefixed[prefix+"input_layernorm.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{len(lw.InputLayernorm)}, data: lw.InputLayernorm}
		unprefixed[prefix+"self_attn.q_proj.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{lw.QProj.Rows, lw.QProj.Cols}, data: lw.QProj.F32}
		unprefixed[prefix+"self_attn.k_proj.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{lw.KProj.Rows, lw.KProj.Cols}, data: lw.KProj.F32}
		unprefixed[prefix+"self_attn.v_proj.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{lw.VProj.Rows, lw.VProj.Cols}, data: lw.VProj.F32}
		unprefixed[prefix+"self_attn.o_proj.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{lw.OProj.Rows, lw.OProj.Cols}, data: lw.OProj.F32}
		unprefixed[prefix+"self_attn.q_norm.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{len(lw.QNorm)}, data: lw.QNorm}
		unprefixed[prefix+"self_attn.k_norm.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{len(lw.KNorm)}, data: lw.KNorm}
		unprefixed[prefix+"post_attention_layernorm.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{len(lw.PostAttentionLayernorm)}, data: lw.PostAttentionLayernorm}
		unprefixed[prefix+"mlp.gate_proj.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{lw.GateProj.Rows, lw.GateProj.Cols}, data: lw.GateProj.F32}
		unprefixed[prefix+"mlp.up_proj.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{lw.UpProj.Rows, lw.UpProj.Cols}, data: lw.UpProj.F32}
		unprefixed[prefix+"mlp.down_proj.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{lw.DownProj.Rows, lw.DownProj.Cols}, data: lw.DownProj.F32}
	}
	writeSyntheticSafeTensorsFile(t, filepath.Join(srcDir, "model.safetensors"), unprefixed)

	tmpDir := t.TempDir()
	baseMLL := filepath.Join(tmpDir, "qwen3-q4.mll")
	if _, err := ImportPretrainedLMFromDir(PretrainedLMImportOptions{
		SourceDir:          srcDir,
		OutPath:            baseMLL,
		ModelName:          "synthetic/qwen3-embed",
		WeightFormat:       WeightFormatQ4,
		GroupSize:          64,
		AllowMissingLMHead: true,
	}); err != nil {
		t.Fatalf("ImportPretrainedLMFromDir Q4: %v", err)
	}

	trainPath := filepath.Join(tmpDir, "train.jsonl")
	evalPath := filepath.Join(tmpDir, "eval.jsonl")
	sampleRows := []string{
		`{"query":"how does hnsw graph search work","positive":"hnsw builds hierarchical navigable small world layers for approximate nearest neighbor search","negatives":["cosine distance normalized vectors"]}`,
		`{"query":"what stores mmap pages in database","positive":"disk backed arena mmap stores vector slabs persistently on filesystem","negatives":["hnsw hierarchical graph search"]}`,
		`{"query":"how does turboquant quantize vectors","positive":"block hadamard orthogonal transform quantizes vectors into 4 bit codes","negatives":["disk backed arena mmap"]}`,
		`{"query":"what validates arbiter safety policy","positive":"arbiter rules gate neural actions with bounded policy verification","negatives":["block hadamard transform codes"]}`,
	}
	if err := os.WriteFile(trainPath, []byte(strings.Join(sampleRows, "\n")+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(evalPath, []byte(strings.Join(sampleRows[:3], "\n")+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	needlePath := filepath.Join(tmpDir, "trained.needle")
	ctx := context.Background()
	rep, err := RunDecoderEmbedderQLoRATraining(ctx, DecoderEmbedderQLoRAConfig{
		BaseModelPath:  baseMLL,
		TrainPairsPath: trainPath,
		EvalPairsPath:  evalPath,
		OutNeedlePath:  needlePath,
		NeedleID:       "synthetic-qlora",
		Rank:           4,
		Alpha:          8,
		Targets:        "all",
		LoRAFormat:     WeightFormatF32,
		Steps:          6,
		BatchPairs:     4,
		MicroBatchSeqs: 4,
		MaxHardNegs:    1,
		SeqLen:         32,
		Temperature:    0.05,
		MatryoshkaDims: []int{32, 64},
		LearningRate:   1e-2,
		WarmupSteps:    1,
		Seed:           42,
	})
	if err != nil {
		if strings.Contains(err.Error(), "cuda") || strings.Contains(err.Error(), "unavailable") {
			t.Skipf("CUDA unavailable: %v", err)
		}
		t.Fatalf("RunDecoderEmbedderQLoRATraining: %v", err)
	}
	if rep.FinalLoss >= rep.InitialLoss {
		t.Fatalf("expected QLoRA training loss to decrease: initial=%g final=%g (history=%v)",
			rep.InitialLoss, rep.FinalLoss, rep.LossHistory)
	}
	t.Logf("QLoRA synthetic loss %.4f -> %.4f params=%d slabs(W=%d C=%d S=%d)",
		rep.InitialLoss, rep.FinalLoss, rep.LoRAParams, rep.SlabWeightsBytes, rep.SlabCheckpointsBytes, rep.SlabScratchBytes)

	baseEmb, err := OpenEmbedder(ctx, baseMLL)
	if err != nil {
		t.Fatalf("OpenEmbedder base: %v", err)
	}
	defer func() { _ = baseEmb.Close() }()

	ftEmb, err := OpenEmbedder(ctx, baseMLL, WithLoRAAdapters(needlePath))
	if err != nil {
		t.Fatalf("OpenEmbedder with LoRA: %v", err)
	}
	defer func() { _ = ftEmb.Close() }()

	if baseEmb.Identity().EmbeddingSpaceID == ftEmb.Identity().EmbeddingSpaceID {
		t.Fatalf("expected distinct EmbeddingSpaceID when LoRA is attached (%q)", baseEmb.Identity().EmbeddingSpaceID)
	}

	vBase, err := baseEmb.Embed(ctx, EmbeddingRoleQuery, "how does hnsw graph search work")
	if err != nil {
		t.Fatal(err)
	}
	vFT, err := ftEmb.Embed(ctx, EmbeddingRoleQuery, "how does hnsw graph search work")
	if err != nil {
		t.Fatal(err)
	}
	var maxDiff float64
	for i := range vBase {
		if d := math.Abs(float64(vBase[i] - vFT[i])); d > maxDiff {
			maxDiff = d
		}
	}
	if maxDiff < 1e-4 {
		t.Fatalf("expected fine-tuned LoRA embedding to differ from base embedding, maxDiff=%g", maxDiff)
	}
	fmt.Printf("Verified TestDecoderEmbedderQLoRATrainAndServe: loss %.4f->%.4f maxDiff=%.4f\n", rep.InitialLoss, rep.FinalLoss, maxDiff)
}

func TestDecoderEmbedderQLoRATwoStageInitAndMine(t *testing.T) {
	srcDir, refModel := createSyntheticHFModelDir(t, "qwen3", false, true, false)

	tokBytes, err := os.ReadFile(filepath.Join(srcDir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	var tokDoc map[string]any
	if err := json.Unmarshal(tokBytes, &tokDoc); err != nil {
		t.Fatal(err)
	}
	eosID, ok := refModel.Tokenizer.EOSTokenID()
	if !ok {
		t.Fatal("expected EOSTokenID on test tokenizer")
	}
	eosStr, _ := refModel.Tokenizer.TokenString(eosID)
	tokDoc["post_processor"] = map[string]any{
		"type": "Sequence",
		"processors": []any{
			map[string]any{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
			map[string]any{
				"type": "TemplateProcessing",
				"single": []any{
					map[string]any{"Sequence": map[string]any{"id": "A", "type_id": 0}},
					map[string]any{"SpecialToken": map[string]any{"id": eosStr, "type_id": 0}},
				},
				"special_tokens": map[string]any{
					eosStr: map[string]any{"id": eosStr, "ids": []int32{eosID}, "tokens": []string{eosStr}},
				},
			},
		},
	}
	updatedTokBytes, err := json.Marshal(tokDoc)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(srcDir, "tokenizer.json"), updatedTokBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(srcDir, "1_Pooling"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(srcDir, "1_Pooling", "config.json"), []byte(`{"pooling_mode_lasttoken": true}`), 0o644); err != nil {
		t.Fatal(err)
	}
	unprefixed := map[string]syntheticSafeTensorEntry{
		"embed_tokens.weight": {dtype: "F32", shape: []int{refModel.EmbedTokens.Rows, refModel.EmbedTokens.Cols}, data: refModel.EmbedTokens.F32},
		"norm.weight":         {dtype: "F32", shape: []int{len(refModel.Norm)}, data: refModel.Norm},
	}
	for l, lw := range refModel.Layers {
		prefix := "layers." + string(rune('0'+l)) + "."
		unprefixed[prefix+"input_layernorm.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{len(lw.InputLayernorm)}, data: lw.InputLayernorm}
		unprefixed[prefix+"self_attn.q_proj.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{lw.QProj.Rows, lw.QProj.Cols}, data: lw.QProj.F32}
		unprefixed[prefix+"self_attn.k_proj.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{lw.KProj.Rows, lw.KProj.Cols}, data: lw.KProj.F32}
		unprefixed[prefix+"self_attn.v_proj.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{lw.VProj.Rows, lw.VProj.Cols}, data: lw.VProj.F32}
		unprefixed[prefix+"self_attn.o_proj.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{lw.OProj.Rows, lw.OProj.Cols}, data: lw.OProj.F32}
		unprefixed[prefix+"self_attn.q_norm.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{len(lw.QNorm)}, data: lw.QNorm}
		unprefixed[prefix+"self_attn.k_norm.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{len(lw.KNorm)}, data: lw.KNorm}
		unprefixed[prefix+"post_attention_layernorm.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{len(lw.PostAttentionLayernorm)}, data: lw.PostAttentionLayernorm}
		unprefixed[prefix+"mlp.gate_proj.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{lw.GateProj.Rows, lw.GateProj.Cols}, data: lw.GateProj.F32}
		unprefixed[prefix+"mlp.up_proj.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{lw.UpProj.Rows, lw.UpProj.Cols}, data: lw.UpProj.F32}
		unprefixed[prefix+"mlp.down_proj.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{lw.DownProj.Rows, lw.DownProj.Cols}, data: lw.DownProj.F32}
	}
	writeSyntheticSafeTensorsFile(t, filepath.Join(srcDir, "model.safetensors"), unprefixed)

	tmpDir := t.TempDir()
	baseMLL := filepath.Join(tmpDir, "qwen3-q4.mll")
	if _, err := ImportPretrainedLMFromDir(PretrainedLMImportOptions{
		SourceDir:          srcDir,
		OutPath:            baseMLL,
		ModelName:          "synthetic/qwen3-embed",
		WeightFormat:       WeightFormatQ4,
		GroupSize:          64,
		AllowMissingLMHead: true,
	}); err != nil {
		t.Fatalf("ImportPretrainedLMFromDir Q4: %v", err)
	}

	trainPath := filepath.Join(tmpDir, "train.jsonl")
	evalPath := filepath.Join(tmpDir, "eval.jsonl")
	// Include a duplicate positive inside negatives on row 0 to exercise false-negative protection.
	sampleRows := []string{
		`{"query":"how does hnsw graph search work","positive":"hnsw builds hierarchical navigable small world layers for approximate nearest neighbor search","negatives":["hnsw builds hierarchical navigable small world layers for approximate nearest neighbor search","cosine distance normalized vectors"]}`,
		`{"query":"what stores mmap pages in database","positive":"disk backed arena mmap stores vector slabs persistently on filesystem","negatives":["hnsw hierarchical graph search"]}`,
		`{"query":"how does turboquant quantize vectors","positive":"block hadamard orthogonal transform quantizes vectors into 4 bit codes","negatives":["disk backed arena mmap"]}`,
		`{"query":"what validates arbiter safety policy","positive":"arbiter rules gate neural actions with bounded policy verification","negatives":["block hadamard transform codes"]}`,
	}
	if err := os.WriteFile(trainPath, []byte(strings.Join(sampleRows, "\n")+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(evalPath, []byte(strings.Join(sampleRows[:3], "\n")+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()
	s1Needle := filepath.Join(tmpDir, "stage1.needle")
	minedPath := filepath.Join(tmpDir, "stage2_mined.jsonl")
	rep1, err := RunDecoderEmbedderQLoRATraining(ctx, DecoderEmbedderQLoRAConfig{
		BaseModelPath:       baseMLL,
		TrainPairsPath:      trainPath,
		EvalPairsPath:       evalPath,
		OutNeedlePath:       s1Needle,
		NeedleID:            "synthetic-stage1",
		Rank:                4,
		Alpha:               8,
		Targets:             "slim",
		LoRAFormat:          WeightFormatF32,
		Steps:               3,
		EvalEvery:           1,
		LogEvery:            1,
		BatchPairs:          4,
		MicroBatchSeqs:      4,
		MaxHardNegs:         1,
		SeqLen:              32,
		Temperature:         0.05,
		MatryoshkaDims:      []int{32, 64},
		LearningRate:        1e-2,
		WarmupSteps:         1,
		Seed:                42,
		MineHardNegsOutPath: minedPath,
		MineHardNegsK:       2,
		MineHardNegsMargin:  0.02,
	})
	if err != nil {
		if strings.Contains(err.Error(), "cuda") || strings.Contains(err.Error(), "unavailable") {
			t.Skipf("CUDA unavailable: %v", err)
		}
		t.Fatalf("Stage 1 RunDecoderEmbedderQLoRATraining: %v", err)
	}
	if len(rep1.EvalHistory) < 3 {
		t.Fatalf("expected periodic EvalHistory >= 3 snapshots, got %d", len(rep1.EvalHistory))
	}
	if rep1.MinedPairs != 4 {
		t.Fatalf("expected MinedPairs=4, got %d", rep1.MinedPairs)
	}
	minedPairs, err := loadQLoRAContrastivePairs(minedPath)
	if err != nil {
		t.Fatalf("loadQLoRAContrastivePairs(mined): %v", err)
	}
	for i, mp := range minedPairs {
		if len(mp.Negatives) != 2 {
			t.Fatalf("pair %d mined negatives=%d want 2", i, len(mp.Negatives))
		}
		for _, n := range mp.Negatives {
			if strings.TrimSpace(n) == strings.TrimSpace(mp.Positive) {
				t.Fatalf("pair %d mined negative duplicates positive", i)
			}
		}
	}

	s2Needle := filepath.Join(tmpDir, "stage2.needle")
	rep2, err := RunDecoderEmbedderQLoRATraining(ctx, DecoderEmbedderQLoRAConfig{
		BaseModelPath:  baseMLL,
		TrainPairsPath: minedPath,
		EvalPairsPath:  evalPath,
		OutNeedlePath:  s2Needle,
		InitLoRAPath:   s1Needle,
		NeedleID:       "synthetic-stage2",
		Steps:          3,
		LogEvery:       1,
		BatchPairs:     4,
		MicroBatchSeqs: 4,
		MaxHardNegs:    2,
		SeqLen:         32,
		Temperature:    0.05,
		MatryoshkaDims: []int{32, 64},
		LearningRate:   5e-3,
		WarmupSteps:    1,
		Seed:           43,
	})
	if err != nil {
		t.Fatalf("Stage 2 RunDecoderEmbedderQLoRATraining: %v", err)
	}
	if rep2.Rank != 4 || rep2.InitLoRAPath != s1Needle {
		t.Fatalf("unexpected Stage 2 metadata: rank=%d init=%q", rep2.Rank, rep2.InitLoRAPath)
	}

	evalRep, err := RunDecoderEmbedderQLoRATraining(ctx, DecoderEmbedderQLoRAConfig{
		BaseModelPath:  baseMLL,
		EvalPairsPath:  evalPath,
		InitLoRAPath:   s2Needle,
		EvalOnly:       true,
		MicroBatchSeqs: 4,
		SeqLen:         32,
		MatryoshkaDims: []int{32, 64},
	})
	if err != nil {
		t.Fatalf("EvalOnly: %v", err)
	}
	if !evalRep.EvalOnly || evalRep.AfterEval == nil || len(evalRep.AfterEval.ByDim) != 2 {
		t.Fatalf("unexpected EvalOnly report: %+v", evalRep)
	}

	ftEmb, err := OpenEmbedder(ctx, baseMLL, WithLoRAAdapters(s2Needle))
	if err != nil {
		t.Fatalf("OpenEmbedder Stage 2 LoRA: %v", err)
	}
	defer func() { _ = ftEmb.Close() }()
	vec, err := ftEmb.Embed(ctx, EmbeddingRoleQuery, "how does hnsw graph search work")
	if err != nil || len(vec) != 64 {
		t.Fatalf("Stage 2 Embed failed: len=%d err=%v", len(vec), err)
	}
}
