package eosruntime

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"sort"
	"testing"
)

type syntheticSafeTensorEntry struct {
	dtype string
	shape []int
	data  []float32
}

func writeSyntheticSafeTensorsFile(t *testing.T, path string, tensors map[string]syntheticSafeTensorEntry) {
	t.Helper()
	names := make([]string, 0, len(tensors))
	for name := range tensors {
		names = append(names, name)
	}
	sort.Strings(names)

	var payload bytes.Buffer
	headerMap := make(map[string]map[string]any, len(names))
	for _, name := range names {
		entry := tensors[name]
		start := payload.Len()
		switch entry.dtype {
		case "F32":
			for _, v := range entry.data {
				_ = binary.Write(&payload, binary.LittleEndian, math.Float32bits(v))
			}
		case "BF16":
			for _, v := range entry.data {
				bits := math.Float32bits(v)
				_ = binary.Write(&payload, binary.LittleEndian, uint16(bits>>16))
			}
		default:
			t.Fatalf("unsupported test dtype %q", entry.dtype)
		}
		end := payload.Len()
		headerMap[name] = map[string]any{
			"dtype":        entry.dtype,
			"shape":        entry.shape,
			"data_offsets": []int{start, end},
		}
	}

	headerBytes, err := json.Marshal(headerMap)
	if err != nil {
		t.Fatalf("marshal safetensors header: %v", err)
	}
	var fileBuf bytes.Buffer
	_ = binary.Write(&fileBuf, binary.LittleEndian, uint64(len(headerBytes)))
	fileBuf.Write(headerBytes)
	fileBuf.Write(payload.Bytes())

	if err := os.WriteFile(path, fileBuf.Bytes(), 0o644); err != nil {
		t.Fatalf("write safetensors %s: %v", path, err)
	}
}

func createSyntheticHFModelDir(t *testing.T, modelType string, useBiases, useQKNorm, tieEmbeddings bool) (string, *DecoderModel) {
	t.Helper()
	dir := t.TempDir()

	tokJSON := buildTestByteLevelTokenizerJSON(t, modelType == "qwen2")
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), tokJSON, 0o644); err != nil {
		t.Fatalf("write tokenizer.json: %v", err)
	}
	tok, err := LoadHFBPETokenizerFromBytes(tokJSON)
	if err != nil {
		t.Fatalf("LoadHFBPETokenizerFromBytes: %v", err)
	}
	eosID, _ := tok.EOSTokenID()
	vocabSize := tok.VocabSize()

	cfg := DecoderConfig{
		ModelType:             modelType,
		VocabSize:             vocabSize,
		HiddenSize:            64,
		IntermediateSize:      128,
		NumHiddenLayers:       2,
		NumAttentionHeads:     4,
		NumKeyValueHeads:      2,
		HeadDim:               16,
		MaxPositionEmbeddings: 128,
		RMSNormEps:            1e-6,
		RopeTheta:             1000000,
		TieWordEmbeddings:     tieEmbeddings,
		UseQKVBiases:          useBiases,
		UseQKNorm:             useQKNorm,
		EOSTokenID:            &eosID,
	}
	refModel := buildSyntheticDecoderModel(t, cfg, 2026, WeightFormatF32)
	refModel.Tokenizer = tok

	arch := "Qwen2ForCausalLM"
	if modelType == "qwen3" {
		arch = "Qwen3ForCausalLM"
	} else if modelType == "llama" {
		arch = "LlamaForCausalLM"
	}

	cfgPayload := map[string]any{
		"architectures":           []string{arch},
		"model_type":              modelType,
		"vocab_size":              cfg.VocabSize,
		"hidden_size":             cfg.HiddenSize,
		"intermediate_size":       cfg.IntermediateSize,
		"num_hidden_layers":       cfg.NumHiddenLayers,
		"num_attention_heads":     cfg.NumAttentionHeads,
		"num_key_value_heads":     cfg.NumKeyValueHeads,
		"head_dim":                cfg.HeadDim,
		"max_position_embeddings": cfg.MaxPositionEmbeddings,
		"rms_norm_eps":            cfg.RMSNormEps,
		"rope_theta":              cfg.RopeTheta,
		"tie_word_embeddings":     cfg.TieWordEmbeddings,
		"eos_token_id":            []int32{eosID},
	}
	cfgBytes, err := json.MarshalIndent(cfgPayload, "", "  ")
	if err != nil {
		t.Fatalf("marshal config.json: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfgBytes, 0o644); err != nil {
		t.Fatalf("write config.json: %v", err)
	}

	tensors := map[string]syntheticSafeTensorEntry{
		"model.embed_tokens.weight": {
			dtype: "F32",
			shape: []int{refModel.EmbedTokens.Rows, refModel.EmbedTokens.Cols},
			data:  refModel.EmbedTokens.F32,
		},
		"model.norm.weight": {
			dtype: "F32",
			shape: []int{len(refModel.Norm)},
			data:  refModel.Norm,
		},
	}
	if !tieEmbeddings {
		tensors["lm_head.weight"] = syntheticSafeTensorEntry{
			dtype: "F32",
			shape: []int{refModel.LMHead.Rows, refModel.LMHead.Cols},
			data:  refModel.LMHead.F32,
		}
	}

	for l, lw := range refModel.Layers {
		prefix := "model.layers." + string(rune('0'+l)) + "."
		tensors[prefix+"input_layernorm.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{len(lw.InputLayernorm)}, data: lw.InputLayernorm}
		tensors[prefix+"self_attn.q_proj.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{lw.QProj.Rows, lw.QProj.Cols}, data: lw.QProj.F32}
		tensors[prefix+"self_attn.k_proj.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{lw.KProj.Rows, lw.KProj.Cols}, data: lw.KProj.F32}
		tensors[prefix+"self_attn.v_proj.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{lw.VProj.Rows, lw.VProj.Cols}, data: lw.VProj.F32}
		tensors[prefix+"self_attn.o_proj.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{lw.OProj.Rows, lw.OProj.Cols}, data: lw.OProj.F32}
		if len(lw.QBias) > 0 {
			tensors[prefix+"self_attn.q_proj.bias"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{len(lw.QBias)}, data: lw.QBias}
			tensors[prefix+"self_attn.k_proj.bias"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{len(lw.KBias)}, data: lw.KBias}
			tensors[prefix+"self_attn.v_proj.bias"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{len(lw.VBias)}, data: lw.VBias}
		}
		if len(lw.QNorm) > 0 {
			tensors[prefix+"self_attn.q_norm.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{len(lw.QNorm)}, data: lw.QNorm}
			tensors[prefix+"self_attn.k_norm.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{len(lw.KNorm)}, data: lw.KNorm}
		}
		tensors[prefix+"post_attention_layernorm.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{len(lw.PostAttentionLayernorm)}, data: lw.PostAttentionLayernorm}
		tensors[prefix+"mlp.gate_proj.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{lw.GateProj.Rows, lw.GateProj.Cols}, data: lw.GateProj.F32}
		tensors[prefix+"mlp.up_proj.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{lw.UpProj.Rows, lw.UpProj.Cols}, data: lw.UpProj.F32}
		tensors[prefix+"mlp.down_proj.weight"] = syntheticSafeTensorEntry{dtype: "F32", shape: []int{lw.DownProj.Rows, lw.DownProj.Cols}, data: lw.DownProj.F32}
	}

	writeSyntheticSafeTensorsFile(t, filepath.Join(dir, "model.safetensors"), tensors)
	return dir, refModel
}

func TestPretrainedLMImporter_EndToEndF32Q8Q4AndSourceFreeLoad(t *testing.T) {
	cases := []struct {
		name      string
		modelType string
		useBiases bool
		useQKNorm bool
		tieEmbeds bool
	}{
		{name: "qwen2_tied", modelType: "qwen2", useBiases: true, useQKNorm: false, tieEmbeds: true},
		{name: "qwen3_qknorm", modelType: "qwen3", useBiases: false, useQKNorm: true, tieEmbeds: false},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srcDir, refModel := createSyntheticHFModelDir(t, tc.modelType, tc.useBiases, tc.useQKNorm, tc.tieEmbeds)
			outDir := t.TempDir()

			f32Path := filepath.Join(outDir, "model_f32.mll")
			q8Path := filepath.Join(outDir, "model_q8.mll")
			q4Path := filepath.Join(outDir, "model_q4.mll")

			repF32, err := ImportPretrainedLMFromDir(PretrainedLMImportOptions{
				SourceDir:    srcDir,
				OutPath:      f32Path,
				WeightFormat: WeightFormatF32,
				GroupSize:    16,
			})
			if err != nil {
				t.Fatalf("import f32: %v", err)
			}
			repQ8, err := ImportPretrainedLMFromDir(PretrainedLMImportOptions{
				SourceDir:    srcDir,
				OutPath:      q8Path,
				WeightFormat: WeightFormatQ8,
				GroupSize:    16,
			})
			if err != nil {
				t.Fatalf("import q8: %v", err)
			}
			repQ4, err := ImportPretrainedLMFromDir(PretrainedLMImportOptions{
				SourceDir:    srcDir,
				OutPath:      q4Path,
				WeightFormat: WeightFormatQ4,
				GroupSize:    16,
			})
			if err != nil {
				t.Fatalf("import q4: %v", err)
			}

			if repQ8.PackageBytes >= repF32.PackageBytes {
				t.Fatalf("expected q8 package (%dB) < f32 package (%dB)", repQ8.PackageBytes, repF32.PackageBytes)
			}
			if repQ4.PackageBytes >= repQ8.PackageBytes {
				t.Fatalf("expected q4 package (%dB) < q8 package (%dB)", repQ4.PackageBytes, repQ8.PackageBytes)
			}

			// Remove source directory to prove source-free loading from .mll!
			if err := os.RemoveAll(srcDir); err != nil {
				t.Fatalf("remove source dir: %v", err)
			}

			pkgF32, err := LoadPretrainedLMPackage(f32Path)
			if err != nil {
				t.Fatalf("load f32 package: %v", err)
			}
			pkgQ8, err := LoadPretrainedLMPackage(q8Path)
			if err != nil {
				t.Fatalf("load q8 package: %v", err)
			}
			pkgQ4, err := LoadPretrainedLMPackage(q4Path)
			if err != nil {
				t.Fatalf("load q4 package: %v", err)
			}

			prompt := "func add(x int) int {\n\treturn "
			promptIDs := pkgF32.Tokenizer.Encode(prompt)
			if len(promptIDs) == 0 {
				t.Fatal("encoded prompt empty")
			}

			refCache, _ := refModel.NewKVCache(KVCacheModeDense, 0, 64)
			refLogits, err := refModel.Prefill(promptIDs, refCache)
			if err != nil {
				t.Fatalf("ref prefill: %v", err)
			}

			f32Cache, _ := pkgF32.Model.NewKVCache(KVCacheModeDense, 0, 64)
			f32Logits, err := pkgF32.Model.Prefill(promptIDs, f32Cache)
			if err != nil {
				t.Fatalf("pkg f32 prefill: %v", err)
			}
			if diff := maxAbsDiffF32(f32Logits, refLogits); diff > 1e-6 {
				t.Fatalf("imported f32 package max_abs_diff = %g, want <= 1e-6", diff)
			}

			q8Cache, _ := pkgQ8.Model.NewKVCache(KVCacheModeDense, 0, 64)
			q8Logits, err := pkgQ8.Model.Prefill(promptIDs, q8Cache)
			if err != nil {
				t.Fatalf("pkg q8 prefill: %v", err)
			}
			if cos := cosineSimF32(q8Logits, refLogits); cos < 0.999 {
				t.Fatalf("imported q8 logits cosine = %.5f, want >= 0.999", cos)
			}

			q4Cache, _ := pkgQ4.Model.NewKVCache(KVCacheModeDense, 0, 64)
			q4Logits, err := pkgQ4.Model.Prefill(promptIDs, q4Cache)
			if err != nil {
				t.Fatalf("pkg q4 prefill: %v", err)
			}
			if cos := cosineSimF32(q4Logits, refLogits); cos < 0.94 {
				t.Fatalf("imported q4 logits cosine = %.5f, want >= 0.94", cos)
			}

			// Verify end-to-end Generate from source-free .mll.
			genRes, err := pkgQ8.Model.Generate(promptIDs, GenerateOptions{
				MaxNewTokens:   6,
				Temperature:    0,
				KVCacheMode:    KVCacheModeTurboQuant,
				TurboQuantBits: 4,
			})
			if err != nil {
				t.Fatalf("pkgQ8 Generate: %v", err)
			}
			if len(genRes.GeneratedTokens) == 0 {
				t.Fatalf("expected generated tokens from loaded package")
			}

			// Verify tamper detection on sealed .mll.
			raw, err := os.ReadFile(f32Path)
			if err != nil {
				t.Fatalf("read f32Path: %v", err)
			}
			raw[len(raw)-5] ^= 0xff
			tamperedPath := filepath.Join(outDir, "tampered.mll")
			if err := os.WriteFile(tamperedPath, raw, 0o644); err != nil {
				t.Fatalf("write tampered: %v", err)
			}
			if _, err := LoadPretrainedLMPackage(tamperedPath); err == nil {
				t.Fatalf("expected tamper verification error on modified .mll")
			}
		})
	}
}
