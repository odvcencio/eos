package eosruntime

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// ExportHFOptions configures exporting a sealed XPLM .mll causal LM package
// into a standard or custom-modeling Hugging Face model directory.
type ExportHFOptions struct {
	ModelPath      string
	Package        *PretrainedLMPackage
	OutDir         string
	DType          string // "bf16" (default) or "f32"
	RepoName       string
	TeacherModel   string
	License        string // default "apache-2.0"
	EvalReportPath string
	EvalReport     *EvalLMReport
}

// ExportHFReport summarizes the generated Hugging Face model directory.
type ExportHFReport struct {
	Status           string        `json:"status"`
	ModelPath        string        `json:"model_path,omitempty"`
	OutDir           string        `json:"out_dir"`
	ModelName        string        `json:"model_name,omitempty"`
	Architecture     string        `json:"architecture"`
	ModelType        string        `json:"model_type"`
	DType            string        `json:"dtype"`
	CustomModeling   bool          `json:"custom_modeling"`
	TensorCount      int           `json:"tensor_count"`
	SafeTensorsBytes int64         `json:"safetensors_bytes"`
	Files            []string      `json:"files"`
	Config           DecoderConfig `json:"config"`
}

type hfExportTensor struct {
	name  string
	shape []int
	data  []float32
}

// ExportMLLToHuggingFace exports a sealed XPLM .mll package (or already-loaded PretrainedLMPackage)
// to a Hugging Face compatible directory containing model.safetensors, config.json, tokenizer files,
// LICENSE, README.md, and (when Looped/SWA/Softcap features are enabled) custom AutoModel Python files.
func ExportMLLToHuggingFace(opts ExportHFOptions) (ExportHFReport, error) {
	if strings.TrimSpace(opts.OutDir) == "" {
		return ExportHFReport{}, fmt.Errorf("output directory is required")
	}
	if opts.Package == nil && strings.TrimSpace(opts.ModelPath) == "" {
		return ExportHFReport{}, fmt.Errorf("ModelPath or Package is required")
	}

	dtypeLower, safetensorsDType, torchDType, err := normalizeExportDType(opts.DType)
	if err != nil {
		return ExportHFReport{}, err
	}
	license := strings.TrimSpace(opts.License)
	if license == "" {
		license = "apache-2.0"
	}

	evalReport := opts.EvalReport
	if evalReport == nil && strings.TrimSpace(opts.EvalReportPath) != "" {
		rawEval, err := os.ReadFile(opts.EvalReportPath)
		if err != nil {
			return ExportHFReport{}, fmt.Errorf("read eval report %q: %w", opts.EvalReportPath, err)
		}
		var parsed EvalLMReport
		if err := json.Unmarshal(rawEval, &parsed); err != nil {
			return ExportHFReport{}, fmt.Errorf("parse eval report %q: %w", opts.EvalReportPath, err)
		}
		evalReport = &parsed
	}

	pkg := opts.Package
	ownsPkg := false
	if pkg == nil {
		pkg, err = LoadPretrainedLMPackage(opts.ModelPath)
		if err != nil {
			return ExportHFReport{}, err
		}
		ownsPkg = true
	}
	if ownsPkg && pkg.Model != nil {
		defer pkg.Model.Close()
	}
	if pkg.Model == nil {
		return ExportHFReport{}, fmt.Errorf("PretrainedLMPackage has nil Model")
	}
	if len(bytes.TrimSpace(pkg.TokenizerJSON)) == 0 {
		return ExportHFReport{}, fmt.Errorf("PretrainedLMPackage has empty TokenizerJSON")
	}

	cfg := pkg.Config
	if err := cfg.NormalizeAndValidate(); err != nil {
		return ExportHFReport{}, err
	}
	if err := os.MkdirAll(opts.OutDir, 0o755); err != nil {
		return ExportHFReport{}, fmt.Errorf("create output directory %q: %w", opts.OutDir, err)
	}

	tensors, err := collectHFExportTensors(pkg.Model, cfg)
	if err != nil {
		return ExportHFReport{}, err
	}
	stPath := filepath.Join(opts.OutDir, "model.safetensors")
	stBytes, err := writeHFSafeTensorsFile(stPath, safetensorsDType, tensors)
	if err != nil {
		return ExportHFReport{}, err
	}

	arch, modelType, customModeling := resolveHFArchitectureAndType(cfg)
	bosID, eosID, eosIDs, padID := resolveHFSpecialIDs(cfg, pkg.Tokenizer)

	configBytes, err := buildExportHFConfigJSON(cfg, arch, modelType, torchDType, customModeling, bosID, eosID, eosIDs, padID)
	if err != nil {
		return ExportHFReport{}, err
	}
	if err := os.WriteFile(filepath.Join(opts.OutDir, "config.json"), configBytes, 0o644); err != nil {
		return ExportHFReport{}, err
	}

	if err := os.WriteFile(filepath.Join(opts.OutDir, "tokenizer.json"), pkg.TokenizerJSON, 0o644); err != nil {
		return ExportHFReport{}, err
	}

	tokConfigBytes, err := buildHFTokenizerConfigJSON(cfg, pkg.Tokenizer, bosID, eosID, padID)
	if err != nil {
		return ExportHFReport{}, err
	}
	if err := os.WriteFile(filepath.Join(opts.OutDir, "tokenizer_config.json"), tokConfigBytes, 0o644); err != nil {
		return ExportHFReport{}, err
	}

	genConfigBytes, err := buildHFGenerationConfigJSON(bosID, eosID, eosIDs, padID)
	if err != nil {
		return ExportHFReport{}, err
	}
	if err := os.WriteFile(filepath.Join(opts.OutDir, "generation_config.json"), genConfigBytes, 0o644); err != nil {
		return ExportHFReport{}, err
	}

	chatTemplate := buildHFChatTemplateJinja(pkg.Tokenizer, eosID)
	if err := os.WriteFile(filepath.Join(opts.OutDir, "chat_template.jinja"), []byte(chatTemplate), 0o644); err != nil {
		return ExportHFReport{}, err
	}

	licenseText := buildHFLicenseText(license)
	if err := os.WriteFile(filepath.Join(opts.OutDir, "LICENSE"), []byte(licenseText), 0o644); err != nil {
		return ExportHFReport{}, err
	}

	files := []string{
		"LICENSE",
		"README.md",
		"chat_template.jinja",
		"config.json",
		"generation_config.json",
		"model.safetensors",
		"tokenizer.json",
		"tokenizer_config.json",
	}

	if customModeling {
		if err := os.WriteFile(filepath.Join(opts.OutDir, "configuration_eos_loop.py"), []byte(eosLoopConfigurationPython), 0o644); err != nil {
			return ExportHFReport{}, err
		}
		if err := os.WriteFile(filepath.Join(opts.OutDir, "modeling_eos_loop.py"), []byte(eosLoopModelingPython), 0o644); err != nil {
			return ExportHFReport{}, err
		}
		files = append(files, "configuration_eos_loop.py", "modeling_eos_loop.py")
	}

	readme := buildHFModelCardMarkdown(opts, pkg, arch, modelType, dtypeLower, license, customModeling, evalReport)
	if err := os.WriteFile(filepath.Join(opts.OutDir, "README.md"), []byte(readme), 0o644); err != nil {
		return ExportHFReport{}, err
	}

	sort.Strings(files)
	return ExportHFReport{
		Status:           "ok",
		ModelPath:        opts.ModelPath,
		OutDir:           opts.OutDir,
		ModelName:        pkg.ModelName,
		Architecture:     arch,
		ModelType:        modelType,
		DType:            dtypeLower,
		CustomModeling:   customModeling,
		TensorCount:      len(tensors),
		SafeTensorsBytes: stBytes,
		Files:            files,
		Config:           cfg,
	}, nil
}

func normalizeExportDType(raw string) (lower, safetensorsDType, torchDType string, err error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", "bf16", "bfloat16":
		return "bf16", "BF16", "bfloat16", nil
	case "f32", "fp32", "float32":
		return "f32", "F32", "float32", nil
	default:
		return "", "", "", fmt.Errorf("unsupported export dtype %q (want bf16 or f32)", raw)
	}
}

func resolveHFArchitectureAndType(cfg DecoderConfig) (arch, modelType string, customModeling bool) {
	if cfg.LoopPasses > 1 || cfg.SlidingWindowSize > 0 || cfg.FinalLogitSoftcap > 0 {
		return "EosLoopForCausalLM", "eos_loop", true
	}
	if cfg.UseQKNorm {
		return "Qwen3ForCausalLM", "qwen3", false
	}
	if cfg.UseQKVBiases {
		return "Qwen2ForCausalLM", "qwen2", false
	}
	return "LlamaForCausalLM", "llama", false
}

func dequantizeLinearWeightF32(w *LinearWeight) ([]float32, error) {
	if w == nil {
		return nil, fmt.Errorf("nil linear weight")
	}
	if w.Format == WeightFormatF32 && len(w.F32) == w.Rows*w.Cols {
		return w.F32, nil
	}
	out := make([]float32, w.Rows*w.Cols)
	for r := 0; r < w.Rows; r++ {
		if err := w.LookupRow(r, out[r*w.Cols:(r+1)*w.Cols]); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func collectHFExportTensors(model *DecoderModel, cfg DecoderConfig) ([]hfExportTensor, error) {
	var tensors []hfExportTensor
	add2D := func(name string, w *LinearWeight) error {
		vals, err := dequantizeLinearWeightF32(w)
		if err != nil {
			return fmt.Errorf("dequantize %q: %w", name, err)
		}
		tensors = append(tensors, hfExportTensor{
			name:  name,
			shape: []int{w.Rows, w.Cols},
			data:  vals,
		})
		return nil
	}
	add1D := func(name string, vals []float32) {
		tensors = append(tensors, hfExportTensor{
			name:  name,
			shape: []int{len(vals)},
			data:  vals,
		})
	}

	if err := add2D("model.embed_tokens.weight", model.EmbedTokens); err != nil {
		return nil, err
	}

	for l := 0; l < cfg.NumHiddenLayers; l++ {
		lw := model.Layers[l]
		prefix := fmt.Sprintf("model.layers.%d.", l)

		add1D(prefix+"input_layernorm.weight", lw.InputLayernorm)
		if err := add2D(prefix+"self_attn.q_proj.weight", lw.QProj); err != nil {
			return nil, err
		}
		if err := add2D(prefix+"self_attn.k_proj.weight", lw.KProj); err != nil {
			return nil, err
		}
		if err := add2D(prefix+"self_attn.v_proj.weight", lw.VProj); err != nil {
			return nil, err
		}
		if err := add2D(prefix+"self_attn.o_proj.weight", lw.OProj); err != nil {
			return nil, err
		}
		if len(lw.QBias) > 0 {
			add1D(prefix+"self_attn.q_proj.bias", lw.QBias)
		}
		if len(lw.KBias) > 0 {
			add1D(prefix+"self_attn.k_proj.bias", lw.KBias)
		}
		if len(lw.VBias) > 0 {
			add1D(prefix+"self_attn.v_proj.bias", lw.VBias)
		}
		if len(lw.OBias) > 0 {
			add1D(prefix+"self_attn.o_proj.bias", lw.OBias)
		}
		if len(lw.QNorm) > 0 {
			add1D(prefix+"self_attn.q_norm.weight", lw.QNorm)
		}
		if len(lw.KNorm) > 0 {
			add1D(prefix+"self_attn.k_norm.weight", lw.KNorm)
		}
		add1D(prefix+"post_attention_layernorm.weight", lw.PostAttentionLayernorm)
		if err := add2D(prefix+"mlp.gate_proj.weight", lw.GateProj); err != nil {
			return nil, err
		}
		if err := add2D(prefix+"mlp.up_proj.weight", lw.UpProj); err != nil {
			return nil, err
		}
		if err := add2D(prefix+"mlp.down_proj.weight", lw.DownProj); err != nil {
			return nil, err
		}
	}

	add1D("model.norm.weight", model.Norm)
	if !cfg.TieWordEmbeddings {
		if err := add2D("lm_head.weight", model.LMHead); err != nil {
			return nil, err
		}
	}

	sort.Slice(tensors, func(i, j int) bool { return tensors[i].name < tensors[j].name })
	return tensors, nil
}

func float32ToBF16Bits(f float32) uint16 {
	bits := math.Float32bits(f)
	if math.IsNaN(float64(f)) {
		return uint16(bits>>16) | 0x0040
	}
	roundingBias := uint32(0x7FFF) + ((bits >> 16) & 1)
	return uint16((bits + roundingBias) >> 16)
}

func writeHFSafeTensorsFile(path, stDType string, tensors []hfExportTensor) (int64, error) {
	sorted := append([]hfExportTensor(nil), tensors...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].name < sorted[j].name })

	var elemSize int64
	switch stDType {
	case "F32":
		elemSize = 4
	case "BF16":
		elemSize = 2
	default:
		return 0, fmt.Errorf("unsupported safetensors dtype %q", stDType)
	}

	var totalPayloadBytes int64
	for _, t := range sorted {
		totalPayloadBytes += int64(len(t.data)) * elemSize
	}

	headerMap := make(map[string]any, len(sorted)+1)
	headerMap["__metadata__"] = map[string]string{"format": "pt"}

	payload := make([]byte, totalPayloadBytes)
	var offset int64
	for _, t := range sorted {
		span := int64(len(t.data)) * elemSize
		start := offset
		end := start + span
		if stDType == "F32" {
			for i, v := range t.data {
				binary.LittleEndian.PutUint32(payload[start+int64(i)*4:], math.Float32bits(v))
			}
		} else {
			for i, v := range t.data {
				binary.LittleEndian.PutUint16(payload[start+int64(i)*2:], float32ToBF16Bits(v))
			}
		}
		headerMap[t.name] = map[string]any{
			"dtype":        stDType,
			"shape":        t.shape,
			"data_offsets": []int64{start, end},
		}
		offset = end
	}

	headerBytes, err := json.Marshal(headerMap)
	if err != nil {
		return 0, fmt.Errorf("marshal safetensors header: %w", err)
	}
	if rem := len(headerBytes) % 8; rem != 0 {
		headerBytes = append(headerBytes, bytes.Repeat([]byte{' '}, 8-rem)...)
	}

	f, err := os.Create(path)
	if err != nil {
		return 0, err
	}
	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(headerBytes)))
	if _, err := f.Write(lenBuf[:]); err != nil {
		_ = f.Close()
		return 0, err
	}
	if _, err := f.Write(headerBytes); err != nil {
		_ = f.Close()
		return 0, err
	}
	if _, err := f.Write(payload); err != nil {
		_ = f.Close()
		return 0, err
	}
	if err := f.Close(); err != nil {
		return 0, err
	}
	return int64(8 + len(headerBytes) + len(payload)), nil
}

func resolveHFSpecialIDs(cfg DecoderConfig, tok *HFBPETokenizer) (bosID, eosID *int32, eosIDs []int32, padID *int32) {
	if cfg.BOSTokenID != nil {
		v := *cfg.BOSTokenID
		bosID = &v
	} else if tok != nil {
		if id, ok := tok.BOSTokenID(); ok {
			bosID = &id
		}
	}

	if len(cfg.EOSTokenIDs) > 0 {
		eosIDs = append([]int32(nil), cfg.EOSTokenIDs...)
		v := eosIDs[0]
		eosID = &v
	} else if cfg.EOSTokenID != nil {
		v := *cfg.EOSTokenID
		eosID = &v
		eosIDs = []int32{v}
	} else if tok != nil {
		if id, ok := tok.EOSTokenID(); ok {
			eosID = &id
			eosIDs = []int32{id}
		}
	}

	if tok != nil {
		for _, cand := range []string{"<|pad|>", "<pad>", "[PAD]"} {
			if id, ok := tok.TokenID(cand); ok {
				padID = &id
				break
			}
		}
	}
	if padID == nil && eosID != nil {
		v := *eosID
		padID = &v
	}
	return bosID, eosID, eosIDs, padID
}

func buildExportHFConfigJSON(
	cfg DecoderConfig,
	arch, modelType, torchDType string,
	customModeling bool,
	bosID, eosID *int32,
	eosIDs []int32,
	padID *int32,
) ([]byte, error) {
	payload := map[string]any{
		"architectures":           []string{arch},
		"model_type":              modelType,
		"vocab_size":              cfg.VocabSize,
		"hidden_size":             cfg.HiddenSize,
		"intermediate_size":       cfg.IntermediateSize,
		"num_hidden_layers":       cfg.NumHiddenLayers,
		"num_attention_heads":     cfg.NumAttentionHeads,
		"num_key_value_heads":     cfg.NumKeyValueHeads,
		"head_dim":                cfg.HeadDim,
		"hidden_act":              "silu",
		"max_position_embeddings": cfg.MaxPositionEmbeddings,
		"initializer_range":       0.02,
		"rms_norm_eps":            cfg.RMSNormEps,
		"rope_theta":              cfg.RopeTheta,
		"tie_word_embeddings":     cfg.TieWordEmbeddings,
		"attention_bias":          cfg.UseQKVBiases,
		"use_cache":               true,
		"torch_dtype":             torchDType,
	}
	if bosID != nil {
		payload["bos_token_id"] = *bosID
	}
	if len(eosIDs) > 1 {
		payload["eos_token_id"] = eosIDs
	} else if eosID != nil {
		payload["eos_token_id"] = *eosID
	}
	if padID != nil {
		payload["pad_token_id"] = *padID
	}

	if customModeling {
		payload["auto_map"] = map[string]string{
			"AutoConfig":           "configuration_eos_loop.EosLoopConfig",
			"AutoModelForCausalLM": "modeling_eos_loop.EosLoopForCausalLM",
		}
		payload["use_qk_norm"] = cfg.UseQKNorm
		payload["loop_start"] = cfg.LoopStart
		payload["loop_end"] = cfg.LoopEnd
		payload["loop_passes"] = cfg.LoopPasses
		payload["sliding_window_size"] = cfg.SlidingWindowSize
		payload["global_layer_stride"] = cfg.GlobalLayerStride
		payload["final_logit_softcap"] = cfg.FinalLogitSoftcap
	}

	data, err := json.MarshalIndent(payload, "", "  ")
	if err != nil {
		return nil, err
	}
	return append(data, '\n'), nil
}

func buildHFTokenizerConfigJSON(cfg DecoderConfig, tok *HFBPETokenizer, bosID, eosID, padID *int32) ([]byte, error) {
	tokenFor := func(id *int32) string {
		if id == nil || tok == nil {
			return ""
		}
		if s, ok := tok.TokenString(*id); ok {
			return s
		}
		return ""
	}

	payload := map[string]any{
		"tokenizer_class":              "PreTrainedTokenizerFast",
		"model_max_length":             cfg.MaxPositionEmbeddings,
		"clean_up_tokenization_spaces": false,
		"add_bos_token":                false,
		"add_eos_token":                false,
	}
	if s := tokenFor(bosID); s != "" {
		payload["bos_token"] = s
	}
	if s := tokenFor(eosID); s != "" {
		payload["eos_token"] = s
	}
	if s := tokenFor(padID); s != "" {
		payload["pad_token"] = s
	}
	if tok != nil {
		for _, cand := range []string{"<|unk|>", "<unk>", "[UNK]"} {
			if _, ok := tok.TokenID(cand); ok {
				payload["unk_token"] = cand
				break
			}
		}
	}

	data, err := json.MarshalIndent(payload, "", "  ")
	if err != nil {
		return nil, err
	}
	return append(data, '\n'), nil
}

func buildHFGenerationConfigJSON(bosID, eosID *int32, eosIDs []int32, padID *int32) ([]byte, error) {
	payload := map[string]any{
		"do_sample":      true,
		"temperature":    0.2,
		"top_p":          0.95,
		"max_new_tokens": 512,
	}
	if bosID != nil {
		payload["bos_token_id"] = *bosID
	}
	if len(eosIDs) > 1 {
		payload["eos_token_id"] = eosIDs
	} else if eosID != nil {
		payload["eos_token_id"] = *eosID
	}
	if padID != nil {
		payload["pad_token_id"] = *padID
	}
	data, err := json.MarshalIndent(payload, "", "  ")
	if err != nil {
		return nil, err
	}
	return append(data, '\n'), nil
}

func buildHFChatTemplateJinja(tok *HFBPETokenizer, eosID *int32) string {
	eosStr := "<|endoftext|>"
	if tok != nil && eosID != nil {
		if s, ok := tok.TokenString(*eosID); ok && s != "" {
			eosStr = s
		}
	}
	if tok != nil {
		if _, ok := tok.TokenID("<|im_start|>"); ok {
			if _, okEnd := tok.TokenID("<|im_end|>"); okEnd {
				return `{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}` + "\n"
			}
		}
	}
	return fmt.Sprintf(`{%% for message in messages %%}{{'<|' + message['role'] + '|>\n' + message['content'] + %q + '\n'}}{%% endfor %%}{%% if add_generation_prompt %%}{{ '<|assistant|>\n' }}{%% endif %%}`+"\n", eosStr)
}

func buildHFLicenseText(license string) string {
	if !strings.EqualFold(strings.TrimSpace(license), "apache-2.0") {
		return fmt.Sprintf("License: %s\n", license)
	}
	return `                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the NOTICE file contained
          within the Work, except with respect to those notices that do
          not pertain to any part of the Derivative Works, in at least
          one of the following places: within a NOTICE text file distributed
          as part of the Work; within the Source form or documentation,
          if provided along with the Work; or, within a display generated
          by the Derivative Works, if and wherever such third-party notices
          normally appear. The contents of the NOTICE file are for
          informational purposes only and do not modify the License. You
          may add Your own attribution notices within Derivative Works
          that You distribute, alongside or as an addendum to the NOTICE
          file from the Work, provided that such additional attribution
          notices cannot be construed as modifying the License.

      You may add Your own copyright notice to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, or distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, software distributed under the License is
      distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF
      ANY KIND, either express or implied. See the License for the specific
      language governing permissions and limitations under the License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate or grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.
`
}

func buildHFModelCardMarkdown(
	opts ExportHFOptions,
	pkg *PretrainedLMPackage,
	arch, modelType, dtypeLower, license string,
	customModeling bool,
	eval *EvalLMReport,
) string {
	cfg := pkg.Config
	title := strings.TrimSpace(opts.RepoName)
	if title == "" {
		title = strings.TrimSpace(pkg.ModelName)
	}
	if title == "" {
		title = "Eos Causal Language Model"
	}

	var b strings.Builder
	b.WriteString("---\n")
	b.WriteString(fmt.Sprintf("license: %s\n", license))
	b.WriteString("library_name: transformers\n")
	b.WriteString("tags:\n")
	b.WriteString("  - eos\n")
	b.WriteString("  - code\n")
	b.WriteString("  - looped-transformer\n")
	b.WriteString("  - text-generation\n")
	if strings.TrimSpace(opts.TeacherModel) != "" {
		b.WriteString(fmt.Sprintf("base_model: %s\n", strings.TrimSpace(opts.TeacherModel)))
	}
	b.WriteString("---\n\n")

	b.WriteString(fmt.Sprintf("# %s\n\n", title))
	if strings.TrimSpace(opts.TeacherModel) != "" {
		b.WriteString(fmt.Sprintf("Exported from an Eos sealed `.mll` (`XPLM`) package with teacher/base attribution to `%s`.\n\n", strings.TrimSpace(opts.TeacherModel)))
	} else {
		b.WriteString("Exported from an Eos sealed `.mll` (`XPLM`) causal language model package.\n\n")
	}

	b.WriteString("## Architecture Specifications\n\n")
	b.WriteString("| Parameter | Value |\n")
	b.WriteString("| --- | --- |\n")
	b.WriteString(fmt.Sprintf("| Architecture | `%s` (`%s`) |\n", arch, modelType))
	b.WriteString(fmt.Sprintf("| Export Weight DType | `%s` |\n", dtypeLower))
	b.WriteString(fmt.Sprintf("| Vocab Size | `%d` |\n", cfg.VocabSize))
	b.WriteString(fmt.Sprintf("| Hidden Size | `%d` |\n", cfg.HiddenSize))
	b.WriteString(fmt.Sprintf("| Intermediate Size | `%d` |\n", cfg.IntermediateSize))
	b.WriteString(fmt.Sprintf("| Physical Layers | `%d` |\n", cfg.NumHiddenLayers))
	b.WriteString(fmt.Sprintf("| Logical Depth | `%d` |\n", cfg.LogicalLayers()))
	b.WriteString(fmt.Sprintf("| Attention Heads (Q / KV) | `%d` / `%d` (head_dim=`%d`) |\n", cfg.NumAttentionHeads, cfg.NumKeyValueHeads, cfg.HeadDim))
	b.WriteString(fmt.Sprintf("| Max Position Embeddings | `%d` |\n", cfg.MaxPositionEmbeddings))
	b.WriteString(fmt.Sprintf("| RoPE Theta | `%.1f` |\n", cfg.RopeTheta))
	b.WriteString(fmt.Sprintf("| Tie Word Embeddings | `%t` |\n", cfg.TieWordEmbeddings))
	if cfg.LoopPasses > 1 && cfg.LoopEnd > cfg.LoopStart {
		b.WriteString(fmt.Sprintf("| Looped Core | layers `[%d, %d)` × `%d` passes |\n", cfg.LoopStart, cfg.LoopEnd, cfg.LoopPasses))
	}
	if cfg.SlidingWindowSize > 0 {
		b.WriteString(fmt.Sprintf("| Sliding Window Attention | window=`%d`, global_layer_stride=`%d` |\n", cfg.SlidingWindowSize, cfg.GlobalLayerStride))
	}
	if cfg.FinalLogitSoftcap > 0 {
		b.WriteString(fmt.Sprintf("| Final Logit Softcap | `%g` |\n", cfg.FinalLogitSoftcap))
	}
	b.WriteString("\n")

	if eval != nil {
		b.WriteString("## Evaluation Metrics\n\n")
		b.WriteString("| Metric | Value |\n")
		b.WriteString("| --- | --- |\n")
		b.WriteString(fmt.Sprintf("| Backend | `%s` |\n", eval.Backend))
		b.WriteString(fmt.Sprintf("| Samples / Tokens | `%d` / `%d` |\n", eval.SamplesEvaluated, eval.TokensEvaluated))
		b.WriteString(fmt.Sprintf("| Perplexity | `%.4f` |\n", eval.Perplexity))
		b.WriteString(fmt.Sprintf("| Mean Cross-Entropy | `%.4f` |\n", eval.MeanCrossEntropy))
		if eval.TurboQuantBits > 0 {
			b.WriteString(fmt.Sprintf("| TurboQuant-%dB Cosine / Agreement | `%.4f` / `%.3f` |\n", eval.TurboQuantBits, eval.DenseVsTQCosine, eval.DenseVsTQAgreement))
		}
		if eval.CPUTokensPerSec > 0 {
			b.WriteString(fmt.Sprintf("| CPU Decode Throughput | `%.2f tok/s` |\n", eval.CPUTokensPerSec))
		}
		if eval.CUDATokensPerSec > 0 {
			b.WriteString(fmt.Sprintf("| CUDA Decode Throughput | `%.2f tok/s` |\n", eval.CUDATokensPerSec))
		}
		if eval.FIMEvaluated > 0 {
			b.WriteString(fmt.Sprintf("| AST-Valid FIM Rate (Baseline) | `%.3f` (%d samples) |\n", eval.ASTValidRateBaseline, eval.FIMEvaluated))
			if eval.ASTLookaheadK > 1 {
				b.WriteString(fmt.Sprintf("| AST-Valid FIM Rate (Lookahead K=%d) | `%.3f` |\n", eval.ASTLookaheadK, eval.ASTValidRateLookahead))
			}
		}
		b.WriteString("\n")
	}

	repoRef := strings.TrimSpace(opts.RepoName)
	if repoRef == "" {
		repoRef = "./" + filepath.Base(filepath.Clean(opts.OutDir))
	}
	b.WriteString("## Usage\n\n")
	b.WriteString("```python\n")
	b.WriteString("import torch\n")
	b.WriteString("from transformers import AutoModelForCausalLM, AutoTokenizer\n\n")
	b.WriteString(fmt.Sprintf("model_id = %q\n", repoRef))
	b.WriteString("tokenizer = AutoTokenizer.from_pretrained(model_id)\n")
	if customModeling {
		b.WriteString("model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, trust_remote_code=True)\n")
	} else {
		b.WriteString("model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16)\n")
	}
	b.WriteString("inputs = tokenizer(\"func add(a, b int) int {\\n\", return_tensors=\"pt\")\n")
	b.WriteString("out = model.generate(**inputs, max_new_tokens=64)\n")
	b.WriteString("print(tokenizer.decode(out[0], skip_special_tokens=True))\n")
	b.WriteString("```\n")

	return b.String()
}

const eosLoopConfigurationPython = `"""EosLoop model configuration."""

from typing import List, Optional
from transformers import PretrainedConfig


class EosLoopConfig(PretrainedConfig):
    """Configuration class for EosLoopForCausalLM (Looped + Sliding Window Attention + Logit Softcap)."""

    model_type = "eos_loop"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 32000,
        hidden_size: int = 512,
        intermediate_size: int = 1536,
        num_hidden_layers: int = 8,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 4,
        head_dim: Optional[int] = None,
        hidden_act: str = "silu",
        max_position_embeddings: int = 2048,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-6,
        use_cache: bool = True,
        tie_word_embeddings: bool = True,
        rope_theta: float = 1000000.0,
        attention_bias: bool = False,
        use_qk_norm: bool = False,
        loop_start: int = 0,
        loop_end: int = 0,
        loop_passes: int = 1,
        sliding_window_size: int = 0,
        global_layer_stride: int = 0,
        final_logit_softcap: float = 0.0,
        bos_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads if num_key_value_heads is not None else num_attention_heads
        self.head_dim = head_dim if head_dim is not None else (hidden_size // num_attention_heads)
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.attention_bias = attention_bias
        self.use_qk_norm = use_qk_norm
        self.loop_start = loop_start
        self.loop_end = loop_end
        self.loop_passes = loop_passes
        self.sliding_window_size = sliding_window_size
        self.global_layer_stride = global_layer_stride
        self.final_logit_softcap = final_logit_softcap

        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    def logical_layers(self) -> int:
        if (
            self.loop_passes <= 1
            or self.loop_end <= self.loop_start
            or self.loop_start < 0
            or self.loop_end > self.num_hidden_layers
        ):
            return self.num_hidden_layers
        return (
            self.loop_start
            + (self.loop_end - self.loop_start) * self.loop_passes
            + (self.num_hidden_layers - self.loop_end)
        )

    def logical_layer_schedule(self) -> List[int]:
        if (
            self.loop_passes <= 1
            or self.loop_end <= self.loop_start
            or self.loop_start < 0
            or self.loop_end > self.num_hidden_layers
        ):
            return list(range(self.num_hidden_layers))
        schedule: List[int] = list(range(0, self.loop_start))
        for _ in range(self.loop_passes):
            schedule.extend(range(self.loop_start, self.loop_end))
        schedule.extend(range(self.loop_end, self.num_hidden_layers))
        return schedule

    def window_for_layer(self, logical_idx: int) -> int:
        if self.sliding_window_size <= 0:
            return 0
        if self.global_layer_stride > 0 and (logical_idx + 1) % self.global_layer_stride == 0:
            return 0
        return self.sliding_window_size


__all__ = ["EosLoopConfig"]
`

const eosLoopModelingPython = `"""PyTorch EosLoopForCausalLM model (Looped Layers + Sliding Window Attention + Logit Softcap)."""

import math
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

try:
    from transformers import GenerationMixin
except ImportError:
    from transformers.generation import GenerationMixin

from .configuration_eos_loop import EosLoopConfig


def LogicalLayerSchedule(config: EosLoopConfig) -> List[int]:
    """Return physical layer indices executed across all logical depth steps."""
    return config.logical_layer_schedule()


class EosRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class EosLoopRotaryEmbedding(nn.Module):
    def __init__(self, config: EosLoopConfig, device=None):
        super().__init__()
        self.head_dim = config.head_dim
        self.rope_theta = float(config.rope_theta)
        inv_freq = 1.0 / (
            self.rope_theta
            ** (torch.arange(0, self.head_dim, 2, dtype=torch.int64, device=device).float() / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()
        freqs = (inv_freq_expanded @ position_ids_expanded).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Split-half rotation matching Eos decoder_model.go applyRoPE."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def _build_causal_swa_mask(
    q_len: int,
    kv_len: int,
    sliding_window: int,
    attention_mask: Optional[torch.Tensor],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    past_len = kv_len - q_len
    q_pos = torch.arange(past_len, past_len + q_len, device=device).unsqueeze(1)
    k_pos = torch.arange(0, kv_len, device=device).unsqueeze(0)
    allow = k_pos <= q_pos
    if sliding_window > 0:
        allow = allow & ((q_pos - k_pos) < sliding_window)
    allow = allow.unsqueeze(0).unsqueeze(0)
    if attention_mask is not None:
        if attention_mask.ndim == 2:
            if attention_mask.shape[-1] == kv_len:
                allow = allow & attention_mask[:, None, None, :].to(torch.bool)
        elif attention_mask.ndim == 4 and attention_mask.shape[-2:] == (q_len, kv_len):
            allow = allow & (attention_mask == 0)
    min_val = torch.finfo(dtype).min
    mask = torch.zeros(allow.shape, dtype=dtype, device=device)
    return mask.masked_fill(~allow, min_val)


class EosLoopAttention(nn.Module):
    def __init__(self, config: EosLoopConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.scaling = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=config.attention_bias)

        if config.use_qk_norm:
            self.q_norm = EosRMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm = EosRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logical_layer_idx: int = 0,
        sliding_window: int = 0,
        output_attentions: bool = False,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, q_len, _ = hidden_states.shape

        query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)

        if self.q_norm is not None:
            query_states = self.q_norm(query_states)
        if self.k_norm is not None:
            key_states = self.k_norm(key_states)

        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(
                key_states, value_states, logical_layer_idx, cache_kwargs
            )

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        kv_len = key_states.shape[-2]
        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) * self.scaling
        causal_mask = _build_causal_swa_mask(
            q_len=q_len,
            kv_len=kv_len,
            sliding_window=sliding_window,
            attention_mask=attention_mask,
            dtype=attn_weights.dtype,
            device=attn_weights.device,
        )
        attn_weights = attn_weights + causal_mask
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)

        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, q_len, self.num_heads * self.head_dim)
        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None
        return attn_output, attn_weights


class EosLoopMLP(nn.Module):
    def __init__(self, config: EosLoopConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class EosLoopDecoderLayer(nn.Module):
    def __init__(self, config: EosLoopConfig, layer_idx: int):
        super().__init__()
        self.self_attn = EosLoopAttention(config=config, layer_idx=layer_idx)
        self.mlp = EosLoopMLP(config=config)
        self.input_layernorm = EosRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = EosRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logical_layer_idx: int = 0,
        sliding_window: int = 0,
        output_attentions: bool = False,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        attn_out, attn_weights = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            cache_position=cache_position,
            logical_layer_idx=logical_layer_idx,
            sliding_window=sliding_window,
            output_attentions=output_attentions,
        )
        hidden_states = residual + attn_out

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + self.mlp(hidden_states)
        return hidden_states, attn_weights


class EosLoopPreTrainedModel(PreTrainedModel):
    config_class = EosLoopConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["EosLoopDecoderLayer"]
    _supports_cache_class = True

    def _init_weights(self, module: nn.Module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()


class EosLoopModel(EosLoopPreTrainedModel):
    def __init__(self, config: EosLoopConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [EosLoopDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = EosRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = EosLoopRotaryEmbedding(config=config)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Module):
        self.embed_tokens = value

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds.")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()

        seq_length = inputs_embeds.shape[1]
        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + seq_length, device=inputs_embeds.device
            )
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None

        schedule = LogicalLayerSchedule(self.config)
        for logical_idx, phys_idx in enumerate(schedule):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            layer = self.layers[phys_idx]
            window = self.config.window_for_layer(logical_idx)
            hidden_states, attn_weights = layer(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_value=past_key_values,
                cache_position=cache_position,
                logical_layer_idx=logical_idx,
                sliding_window=window,
                output_attentions=output_attentions,
            )
            if output_attentions:
                all_self_attns += (attn_weights,)

        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        if not return_dict:
            return tuple(
                v for v in [hidden_states, past_key_values, all_hidden_states, all_self_attns] if v is not None
            )
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )


class EosLoopForCausalLM(EosLoopPreTrainedModel, GenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: EosLoopConfig):
        super().__init__(config)
        self.model = EosLoopModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Module):
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder: EosLoopModel):
        self.model = decoder

    def get_decoder(self) -> EosLoopModel:
        return self.model

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)
        if self.config.final_logit_softcap and self.config.final_logit_softcap > 0:
            cap = float(self.config.final_logit_softcap)
            logits = cap * torch.tanh(logits / cap)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(shift_logits.view(-1, self.config.vocab_size), shift_labels.view(-1))

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        past_key_values: Optional[Cache] = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        use_cache: bool = True,
        **kwargs,
    ):
        if past_key_values is not None:
            if cache_position is not None:
                input_ids = input_ids[:, cache_position]
            elif input_ids.shape[1] > 1:
                past_len = past_key_values.get_seq_length()
                input_ids = input_ids[:, past_len:]

        if attention_mask is not None and position_ids is None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values is not None:
                position_ids = position_ids[:, -input_ids.shape[1] :]

        model_inputs = {
            "input_ids": input_ids,
            "position_ids": position_ids,
            "cache_position": cache_position,
            "past_key_values": past_key_values,
            "use_cache": use_cache,
            "attention_mask": attention_mask,
        }
        if inputs_embeds is not None and past_key_values is None:
            model_inputs["inputs_embeds"] = inputs_embeds
            model_inputs.pop("input_ids", None)
        return model_inputs


__all__ = [
    "EosLoopConfig",
    "EosLoopPreTrainedModel",
    "EosLoopModel",
    "EosLoopForCausalLM",
    "LogicalLayerSchedule",
]
`
