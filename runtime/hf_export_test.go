package eosruntime

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestHFExport_StandardLlamaAndQwenRoundtrip(t *testing.T) {
	tokJSON, tok, err := TrainByteBPETokenizer(ByteBPETrainConfig{
		Texts: []string{
			"package main\nfunc add(a, b int) int {\n\treturn a + b\n}\n",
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

	cases := []struct {
		name         string
		modelType    string
		useBiases    bool
		useQKNorm    bool
		tieEmbeds    bool
		dtype        string
		wantArch     string
		wantType     string
		wantMinCos   float64
		wantMaxDiff  float64
		wantLMHead   bool
		checkMaxDiff bool
	}{
		{
			name:        "llama_f32_tied",
			modelType:   "llama",
			tieEmbeds:   true,
			dtype:       "f32",
			wantArch:    "LlamaForCausalLM",
			wantType:    "llama",
			wantMinCos:  0.99999,
			wantMaxDiff: 1e-5,
			checkMaxDiff: true,
			wantLMHead:  false,
		},
		{
			name:       "llama_bf16_untied",
			modelType:  "llama",
			tieEmbeds:  false,
			dtype:      "bf16",
			wantArch:   "LlamaForCausalLM",
			wantType:   "llama",
			wantMinCos: 0.999,
			wantLMHead: true,
		},
		{
			name:       "qwen2_bf16",
			modelType:  "qwen2",
			useBiases:  true,
			tieEmbeds:  true,
			dtype:      "bf16",
			wantArch:   "Qwen2ForCausalLM",
			wantType:   "qwen2",
			wantMinCos: 0.999,
			wantLMHead: false,
		},
		{
			name:        "qwen3_f32",
			modelType:   "qwen3",
			useQKNorm:   true,
			tieEmbeds:   false,
			dtype:       "f32",
			wantArch:    "Qwen3ForCausalLM",
			wantType:    "qwen3",
			wantMinCos:  0.99999,
			wantMaxDiff: 1e-5,
			checkMaxDiff: true,
			wantLMHead:  true,
		},
	}

	promptIDs := tok.Encode("func add(a, b int) int {")
	if len(promptIDs) == 0 {
		t.Fatal("empty prompt encoding")
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := DecoderConfig{
				ModelType:             tc.modelType,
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
				TieWordEmbeddings:     tc.tieEmbeds,
				UseQKVBiases:          tc.useBiases,
				UseQKNorm:             tc.useQKNorm,
				EOSTokenID:            &eosID,
				EOSTokenIDs:           []int32{eosID},
			}
			refModel := buildSyntheticDecoderModel(t, cfg, 77, WeightFormatF32)
			weights := decoderModelToF32Map(refModel)

			workDir := t.TempDir()
			mllPath := filepath.Join(workDir, "model.mll")
			if _, err := ExportDecoderModelToMLL(ExportDecoderMLLOptions{
				OutPath:       mllPath,
				ModelName:     "eos-std-test",
				Config:        cfg,
				Weights:       weights,
				TokenizerJSON: tokJSON,
				WeightFormat:  WeightFormatF32,
				GroupSize:     16,
			}); err != nil {
				t.Fatalf("ExportDecoderModelToMLL: %v", err)
			}

			hfDir := filepath.Join(workDir, "hf")
			rep, err := ExportMLLToHuggingFace(ExportHFOptions{
				ModelPath: mllPath,
				OutDir:    hfDir,
				DType:     tc.dtype,
				RepoName:  "m31/eos-std-test",
			})
			if err != nil {
				t.Fatalf("ExportMLLToHuggingFace: %v", err)
			}
			if rep.Architecture != tc.wantArch || rep.ModelType != tc.wantType || rep.CustomModeling {
				t.Fatalf("unexpected export report: %+v", rep)
			}

			for _, req := range []string{
				"model.safetensors",
				"config.json",
				"tokenizer.json",
				"tokenizer_config.json",
				"generation_config.json",
				"chat_template.jinja",
				"LICENSE",
				"README.md",
			} {
				if _, err := os.Stat(filepath.Join(hfDir, req)); err != nil {
					t.Fatalf("missing exported file %s: %v", req, err)
				}
			}
			for _, absent := range []string{"configuration_eos_loop.py", "modeling_eos_loop.py"} {
				if _, err := os.Stat(filepath.Join(hfDir, absent)); !os.IsNotExist(err) {
					t.Fatalf("expected standard model not to emit %s", absent)
				}
			}

			stMeta, err := ReadSafeTensorsMetadata(filepath.Join(hfDir, "model.safetensors"))
			if err != nil {
				t.Fatalf("ReadSafeTensorsMetadata: %v", err)
			}
			_, hasLMHead := stMeta.Tensors["lm_head.weight"]
			if hasLMHead != tc.wantLMHead {
				t.Fatalf("lm_head.weight presence = %v, want %v", hasLMHead, tc.wantLMHead)
			}

			cfgBytes, err := os.ReadFile(filepath.Join(hfDir, "config.json"))
			if err != nil {
				t.Fatalf("read config.json: %v", err)
			}
			var parsedCfg map[string]any
			if err := json.Unmarshal(cfgBytes, &parsedCfg); err != nil {
				t.Fatalf("parse config.json: %v", err)
			}
			if parsedCfg["model_type"] != tc.wantType {
				t.Fatalf("config.json model_type = %v, want %s", parsedCfg["model_type"], tc.wantType)
			}

			reMLL := filepath.Join(workDir, "reimported.mll")
			if _, err := ImportPretrainedLMFromDir(PretrainedLMImportOptions{
				SourceDir:    hfDir,
				OutPath:      reMLL,
				WeightFormat: WeightFormatF32,
				GroupSize:    16,
			}); err != nil {
				t.Fatalf("ImportPretrainedLMFromDir: %v", err)
			}

			origPkg, err := LoadPretrainedLMPackage(mllPath)
			if err != nil {
				t.Fatalf("LoadPretrainedLMPackage orig: %v", err)
			}
			defer origPkg.Model.Close()
			rePkg, err := LoadPretrainedLMPackage(reMLL)
			if err != nil {
				t.Fatalf("LoadPretrainedLMPackage reimported: %v", err)
			}
			defer rePkg.Model.Close()

			origCache, _ := origPkg.Model.NewKVCache(KVCacheModeDense, 0, 64)
			origLogits, err := origPkg.Model.Prefill(promptIDs, origCache)
			if err != nil {
				t.Fatalf("orig prefill: %v", err)
			}
			reCache, _ := rePkg.Model.NewKVCache(KVCacheModeDense, 0, 64)
			reLogits, err := rePkg.Model.Prefill(promptIDs, reCache)
			if err != nil {
				t.Fatalf("reimported prefill: %v", err)
			}

			cos := cosineSimF32(origLogits, reLogits)
			if cos < tc.wantMinCos {
				t.Fatalf("logits cosine = %.6f, want >= %.6f", cos, tc.wantMinCos)
			}
			if tc.checkMaxDiff {
				if diff := maxAbsDiffF32(origLogits, reLogits); diff > tc.wantMaxDiff {
					t.Fatalf("logits max_abs_diff = %g, want <= %g", diff, tc.wantMaxDiff)
				}
			}
		})
	}
}

func TestHFExport_LoopedSWASoftcapCustomModelingAndRoundtrip(t *testing.T) {
	tokJSON, tok, err := TrainByteBPETokenizer(ByteBPETrainConfig{
		Texts: []string{
			"package main\nfunc mul(a, b int) int {\n\treturn a * b\n}\n",
			"<|repo_ctx|>// file: m.go\n<|fim_prefix|>func sq(x int) int {\n<|fim_suffix|>}\n<|fim_middle|>\treturn x * x\n",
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

	cfg := DecoderConfig{
		ModelType:             "eos_tlm",
		VocabSize:             vocabSize,
		HiddenSize:            64,
		IntermediateSize:      128,
		NumHiddenLayers:       4,
		NumAttentionHeads:     4,
		NumKeyValueHeads:      2,
		HeadDim:               16,
		MaxPositionEmbeddings: 256,
		RMSNormEps:            1e-6,
		RopeTheta:             1000000.0,
		TieWordEmbeddings:     true,
		EOSTokenID:            &eosID,
		EOSTokenIDs:           []int32{eosID},
		LoopStart:             1,
		LoopEnd:               3,
		LoopPasses:            3,
		SlidingWindowSize:     16,
		GlobalLayerStride:     2,
		FinalLogitSoftcap:     30.0,
	}

	refModel := buildSyntheticDecoderModel(t, cfg, 9001, WeightFormatF32)
	weights := decoderModelToF32Map(refModel)

	workDir := t.TempDir()
	mllPath := filepath.Join(workDir, "inkling_looped.mll")
	if _, err := ExportDecoderModelToMLL(ExportDecoderMLLOptions{
		OutPath:       mllPath,
		ModelName:     "eos-inkling-mini",
		Config:        cfg,
		Weights:       weights,
		TokenizerJSON: tokJSON,
		WeightFormat:  WeightFormatF32,
		GroupSize:     16,
	}); err != nil {
		t.Fatalf("ExportDecoderModelToMLL: %v", err)
	}

	evalPath := filepath.Join(workDir, "eval.json")
	evalBytes, _ := json.MarshalIndent(EvalLMReport{
		Status:               "ok",
		ModelName:            "eos-inkling-mini",
		Backend:              "cpu",
		SamplesEvaluated:     16,
		TokensEvaluated:      1024,
		MeanCrossEntropy:     1.82,
		Perplexity:           6.17,
		TurboQuantBits:       4,
		DenseVsTQCosine:      0.996,
		DenseVsTQAgreement:   0.985,
		CPUTokensPerSec:      42.5,
		FIMEvaluated:         12,
		ASTValidRateBaseline: 0.917,
	}, "", "  ")
	if err := os.WriteFile(evalPath, evalBytes, 0o644); err != nil {
		t.Fatalf("write eval.json: %v", err)
	}

	for _, tc := range []struct {
		dtype      string
		wantMinCos float64
		maxDiff    float64
	}{
		{dtype: "bf16", wantMinCos: 0.999},
		{dtype: "f32", wantMinCos: 0.99999, maxDiff: 1e-5},
	} {
		t.Run(tc.dtype, func(t *testing.T) {
			hfDir := filepath.Join(workDir, "hf_"+tc.dtype)
			rep, err := ExportMLLToHuggingFace(ExportHFOptions{
				ModelPath:      mllPath,
				OutDir:         hfDir,
				DType:          tc.dtype,
				RepoName:       "m31/eos-inkling-mini",
				TeacherModel:   "thinkingmachines/Inkling-2-Mini",
				License:        "apache-2.0",
				EvalReportPath: evalPath,
			})
			if err != nil {
				t.Fatalf("ExportMLLToHuggingFace(%s): %v", tc.dtype, err)
			}
			if !rep.CustomModeling || rep.Architecture != "EosLoopForCausalLM" || rep.ModelType != "eos_loop" {
				t.Fatalf("expected EosLoopForCausalLM custom modeling report, got %+v", rep)
			}

			for _, req := range []string{
				"model.safetensors",
				"config.json",
				"tokenizer.json",
				"tokenizer_config.json",
				"generation_config.json",
				"chat_template.jinja",
				"LICENSE",
				"README.md",
				"configuration_eos_loop.py",
				"modeling_eos_loop.py",
			} {
				if _, err := os.Stat(filepath.Join(hfDir, req)); err != nil {
					t.Fatalf("missing %s: %v", req, err)
				}
			}

			cfgBytes, err := os.ReadFile(filepath.Join(hfDir, "config.json"))
			if err != nil {
				t.Fatalf("read config.json: %v", err)
			}
			var parsedCfg map[string]any
			if err := json.Unmarshal(cfgBytes, &parsedCfg); err != nil {
				t.Fatalf("unmarshal config.json: %v", err)
			}
			autoMap, ok := parsedCfg["auto_map"].(map[string]any)
			if !ok || autoMap["AutoConfig"] != "configuration_eos_loop.EosLoopConfig" ||
				autoMap["AutoModelForCausalLM"] != "modeling_eos_loop.EosLoopForCausalLM" {
				t.Fatalf("unexpected auto_map in config.json: %#v", parsedCfg["auto_map"])
			}

			readmeBytes, err := os.ReadFile(filepath.Join(hfDir, "README.md"))
			if err != nil {
				t.Fatalf("read README.md: %v", err)
			}
			readme := string(readmeBytes)
			for _, want := range []string{
				"license: apache-2.0",
				"library_name: transformers",
				"base_model: thinkingmachines/Inkling-2-Mini",
				"Perplexity",
				"6.1700",
				"trust_remote_code=True",
			} {
				if !strings.Contains(readme, want) {
					t.Fatalf("README.md missing %q", want)
				}
			}

			licenseBytes, err := os.ReadFile(filepath.Join(hfDir, "LICENSE"))
			if err != nil {
				t.Fatalf("read LICENSE: %v", err)
			}
			if !strings.Contains(string(licenseBytes), "Apache License") {
				t.Fatalf("LICENSE missing Apache License text")
			}

			if py, err := exec.LookPath("python3"); err == nil {
				cmd := exec.Command(py, "-m", "py_compile",
					filepath.Join(hfDir, "configuration_eos_loop.py"),
					filepath.Join(hfDir, "modeling_eos_loop.py"),
				)
				if out, err := cmd.CombinedOutput(); err != nil {
					t.Fatalf("python3 py_compile failed: %v\n%s", err, string(out))
				}
			}

			// Re-import exported HF dir into .mll and compare logits against original .mll.
			reMLL := filepath.Join(workDir, "re_"+tc.dtype+".mll")
			if _, err := ImportPretrainedLMFromDir(PretrainedLMImportOptions{
				SourceDir:    hfDir,
				OutPath:      reMLL,
				WeightFormat: WeightFormatF32,
				GroupSize:    16,
			}); err != nil {
				t.Fatalf("ImportPretrainedLMFromDir: %v", err)
			}

			origPkg, err := LoadPretrainedLMPackage(mllPath)
			if err != nil {
				t.Fatalf("LoadPretrainedLMPackage orig: %v", err)
			}
			defer origPkg.Model.Close()
			rePkg, err := LoadPretrainedLMPackage(reMLL)
			if err != nil {
				t.Fatalf("LoadPretrainedLMPackage reimported: %v", err)
			}
			defer rePkg.Model.Close()

			if rePkg.Config.LoopPasses != cfg.LoopPasses ||
				rePkg.Config.SlidingWindowSize != cfg.SlidingWindowSize ||
				rePkg.Config.FinalLogitSoftcap != cfg.FinalLogitSoftcap ||
				rePkg.Config.LogicalLayers() != cfg.LogicalLayers() {
				t.Fatalf("reimported looped config mismatch: %+v", rePkg.Config)
			}

			promptIDs := tok.Encode("func mul(a, b int) int {")
			origCache, _ := origPkg.Model.NewKVCache(KVCacheModeDense, 0, 64)
			origLogits, err := origPkg.Model.Prefill(promptIDs, origCache)
			if err != nil {
				t.Fatalf("orig prefill: %v", err)
			}
			reCache, _ := rePkg.Model.NewKVCache(KVCacheModeDense, 0, 64)
			reLogits, err := rePkg.Model.Prefill(promptIDs, reCache)
			if err != nil {
				t.Fatalf("reimported prefill: %v", err)
			}

			cos := cosineSimF32(origLogits, reLogits)
			if cos < tc.wantMinCos {
				t.Fatalf("looped %s logits cosine = %.6f, want >= %.6f", tc.dtype, cos, tc.wantMinCos)
			}
			if tc.maxDiff > 0 {
				if diff := maxAbsDiffF32(origLogits, reLogits); diff > tc.maxDiff {
					t.Fatalf("looped %s logits max_abs_diff = %g, want <= %g", tc.dtype, diff, tc.maxDiff)
				}
			}
		})
	}
}

func decoderModelToF32Map(m *DecoderModel) map[string][]float32 {
	out := map[string][]float32{
		"model.embed_tokens.weight": append([]float32(nil), m.EmbedTokens.F32...),
		"model.norm.weight":         append([]float32(nil), m.Norm...),
	}
	if !m.Config.TieWordEmbeddings && m.LMHead != nil {
		out["lm_head.weight"] = append([]float32(nil), m.LMHead.F32...)
	}
	for l, lw := range m.Layers {
		p := "model.layers." + string(rune('0'+l)) + "."
		out[p+"input_layernorm.weight"] = append([]float32(nil), lw.InputLayernorm...)
		out[p+"self_attn.q_proj.weight"] = append([]float32(nil), lw.QProj.F32...)
		out[p+"self_attn.k_proj.weight"] = append([]float32(nil), lw.KProj.F32...)
		out[p+"self_attn.v_proj.weight"] = append([]float32(nil), lw.VProj.F32...)
		out[p+"self_attn.o_proj.weight"] = append([]float32(nil), lw.OProj.F32...)
		if len(lw.QBias) > 0 {
			out[p+"self_attn.q_proj.bias"] = append([]float32(nil), lw.QBias...)
			out[p+"self_attn.k_proj.bias"] = append([]float32(nil), lw.KBias...)
			out[p+"self_attn.v_proj.bias"] = append([]float32(nil), lw.VBias...)
		}
		if len(lw.QNorm) > 0 {
			out[p+"self_attn.q_norm.weight"] = append([]float32(nil), lw.QNorm...)
			out[p+"self_attn.k_norm.weight"] = append([]float32(nil), lw.KNorm...)
		}
		out[p+"post_attention_layernorm.weight"] = append([]float32(nil), lw.PostAttentionLayernorm...)
		out[p+"mlp.gate_proj.weight"] = append([]float32(nil), lw.GateProj.F32...)
		out[p+"mlp.up_proj.weight"] = append([]float32(nil), lw.UpProj.F32...)
		out[p+"mlp.down_proj.weight"] = append([]float32(nil), lw.DownProj.F32...)
	}
	return out
}
