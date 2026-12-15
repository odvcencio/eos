package eosruntime

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func boolPtr(v bool) *bool { return &v }

func TestPretrainedBERTDFlashConfigValidation(t *testing.T) {
	base := PretrainedBERTConfig{
		Architectures:         []string{"BertModel"},
		ModelType:             "bert",
		VocabSize:             64,
		HiddenSize:            32,
		NumHiddenLayers:       2,
		NumAttentionHeads:     4,
		IntermediateSize:      64,
		MaxPositionEmbeddings: 32,
		TypeVocabSize:         2,
		HiddenAct:             "gelu",
	}

	valid := base
	valid.DFlashConvKernelSize = 3
	valid.DFlashConvGroupSize = 8
	valid.DFlashTapLayerIDs = []int{0, 1}
	if err := valid.Validate(); err != nil {
		t.Fatalf("valid DFlash config rejected: %v", err)
	}

	cases := []struct {
		name   string
		mutate func(*PretrainedBERTConfig)
	}{
		{"negative_kernel", func(c *PretrainedBERTConfig) { c.DFlashConvKernelSize = -1 }},
		{"zero_group_size", func(c *PretrainedBERTConfig) { c.DFlashConvKernelSize = 3; c.DFlashConvGroupSize = 0 }},
		{"non_divisible_group", func(c *PretrainedBERTConfig) { c.DFlashConvKernelSize = 3; c.DFlashConvGroupSize = 12 }},
		{"even_bidirectional_kernel", func(c *PretrainedBERTConfig) { c.DFlashConvKernelSize = 4; c.DFlashConvGroupSize = 8 }},
		{"tap_out_of_range", func(c *PretrainedBERTConfig) { c.DFlashTapLayerIDs = []int{0, 2} }},
		{"tap_not_strictly_increasing", func(c *PretrainedBERTConfig) { c.DFlashTapLayerIDs = []int{1, 1} }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := base
			tc.mutate(&cfg)
			if err := cfg.Validate(); err == nil {
				t.Fatalf("expected validation error for %s, got nil", tc.name)
			}
		})
	}
}

func writeSyntheticDFlashBERTDir(
	t *testing.T,
	vocab, hidden, layers, heads, intermediate, maxPos int,
	kernelSize, groupSize int,
	bidirectional bool,
	tapLayerIDs []int,
	identityOnly bool,
) string {
	t.Helper()
	dir := t.TempDir()
	cfg := PretrainedBERTConfig{
		Architectures:           []string{"BertModel"},
		ModelType:               "bert",
		VocabSize:               vocab,
		HiddenSize:              hidden,
		NumHiddenLayers:         layers,
		NumAttentionHeads:       heads,
		IntermediateSize:        intermediate,
		MaxPositionEmbeddings:   maxPos,
		TypeVocabSize:           2,
		LayerNormEps:            1e-12,
		HiddenAct:               "gelu",
		DFlashConvKernelSize:    kernelSize,
		DFlashConvGroupSize:     groupSize,
		DFlashConvBidirectional: boolPtr(bidirectional),
		DFlashTapLayerIDs:       append([]int(nil), tapLayerIDs...),
	}
	cfgBytes, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		t.Fatalf("marshal config: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfgBytes, 0o644); err != nil {
		t.Fatalf("write config.json: %v", err)
	}
	tokens := []string{"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "alpha", "beta", "gamma", "delta"}
	var vb strings.Builder
	for i := 0; i < vocab; i++ {
		if i < len(tokens) {
			vb.WriteString(tokens[i])
		} else {
			vb.WriteString(fmt.Sprintf("tok%d", i))
		}
		vb.WriteByte('\n')
	}
	if err := os.WriteFile(filepath.Join(dir, "vocab.txt"), []byte(vb.String()), 0o644); err != nil {
		t.Fatalf("write vocab.txt: %v", err)
	}

	plan, err := PlanPretrainedBERTImport(cfg, "synthetic/dflash-bert")
	if err != nil {
		t.Fatalf("PlanPretrainedBERTImport: %v", err)
	}
	header := safeTensorsHeaderForBERTPlan(plan)
	payloadSize := renumberSafeTensorFixtureOffsets(header)
	payload := make([]byte, payloadSize)

	center := kernelSize - 1
	if bidirectional {
		center = kernelSize / 2
	}

	for ti, tensor := range plan.Tensors {
		if !tensor.Required {
			continue
		}
		elems := 1
		for _, dim := range tensor.Shape {
			elems *= dim
		}
		vals := make([]float32, elems)
		switch {
		case strings.HasSuffix(tensor.Role, "conv_base_kernel"):
			for side := 0; side < 2; side++ {
				for k := 0; k < kernelSize; k++ {
					for d := 0; d < hidden; d++ {
						idx := (side*kernelSize+k)*hidden + d
						if k == center {
							if identityOnly {
								vals[idx] = 1.0
							} else {
								vals[idx] = 0.85 + 0.05*float32(math.Cos(float64(d+side)))
							}
						} else if !identityOnly {
							vals[idx] = 0.06 * float32(math.Sin(float64(d*3+k+side)))
						}
					}
				}
			}
		case strings.HasSuffix(tensor.Role, "conv_kernel_proj_weight"):
			if !identityOnly {
				for i := range vals {
					vals[i] = 0.04 * float32(math.Sin(float64(i*11+ti*5)))
				}
			}
		case tensor.Role == "dflash_tap_fusion_gate":
			if !identityOnly {
				for i := range vals {
					vals[i] = 0.35 + 0.1*float32(math.Sin(float64(i*5)))
				}
			}
		case isPretrainedBERTDFlashRole(tensor.Role):
			if len(tensor.Shape) == 1 {
				base := float32(0)
				if strings.HasSuffix(tensor.Role, "norm_weight") {
					base = 1
				}
				for i := range vals {
					vals[i] = base + 0.03*float32(math.Sin(float64(i*7+ti)))
				}
			} else {
				for i := range vals {
					vals[i] = 0.05 * float32(math.Sin(float64(i*13+ti*7)))
				}
			}
		case len(tensor.Shape) == 1:
			base := float32(0)
			if strings.HasSuffix(tensor.Role, "weight") {
				base = 1.0
			}
			for i := range vals {
				vals[i] = base + 0.02*float32(math.Sin(float64(i*7+ti*13)))
			}
		default:
			scale := float32(0.08)
			if strings.Contains(tensor.Role, "embeddings") {
				scale = 0.25
			}
			for i := range vals {
				vals[i] = scale * float32(math.Sin(float64(i*17+ti*31)))
			}
		}
		putF32Payload(t, header, payload, tensor.Name, vals)
	}
	if err := writeSafeTensorsFixture(filepath.Join(dir, "model.safetensors"), header, payload); err != nil {
		t.Fatalf("write safetensors: %v", err)
	}
	return dir
}

func TestPretrainedBERTDFlashIdentityInitParity(t *testing.T) {
	const vocab, hidden, layers, heads, inter, maxPos = 64, 32, 2, 4, 64, 32
	plainDir := writeSyntheticDFlashBERTDir(t, vocab, hidden, layers, heads, inter, maxPos, 0, 0, true, nil, true)
	dflashDir := writeSyntheticDFlashBERTDir(t, vocab, hidden, layers, heads, inter, maxPos, 3, 8, true, []int{0, 1}, true)

	// Make non-DFlash backbone weights identical between plain and DFlash dirs by
	// copying plain weights into DFlash tensors? Even simpler: DFlash helper uses
	// deterministic index ti which shifts after layer 0 conv tensors; verify via
	// backend reference or shared random weights. Here we copy matching backbone
	// tensors explicitly by overwriting from plain into a combined safetensors.
	plainPlan, err := PlanPretrainedBERTImportFromDir(plainDir, "synthetic/plain")
	if err != nil {
		t.Fatalf("PlanPretrainedBERTImportFromDir(plain): %v", err)
	}
	dflashPlan, err := PlanPretrainedBERTImportFromDir(dflashDir, "synthetic/dflash")
	if err != nil {
		t.Fatalf("PlanPretrainedBERTImportFromDir(dflash): %v", err)
	}
	plainDecoded, _, err := LoadPretrainedBERTDecodedWeightsFromDir(plainDir, plainPlan)
	if err != nil {
		t.Fatalf("LoadPretrainedBERTDecodedWeightsFromDir(plain): %v", err)
	}
	byName := make(map[string][]float32, len(plainDecoded.Tensors))
	for _, dt := range plainDecoded.Tensors {
		byName[dt.Name] = dt.Values
	}

	header := safeTensorsHeaderForBERTPlan(dflashPlan)
	payloadSize := renumberSafeTensorFixtureOffsets(header)
	payload := make([]byte, payloadSize)
	for _, tensor := range dflashPlan.Tensors {
		if !tensor.Required {
			continue
		}
		if vals, ok := byName[tensor.Name]; ok {
			putF32Payload(t, header, payload, tensor.Name, vals)
			continue
		}
		elems := 1
		for _, dim := range tensor.Shape {
			elems *= dim
		}
		vals := make([]float32, elems)
		if strings.HasSuffix(tensor.Role, "conv_base_kernel") {
			for side := 0; side < 2; side++ {
				for d := 0; d < hidden; d++ {
					vals[(side*3+1)*hidden+d] = 1.0
				}
			}
		} else if strings.HasSuffix(tensor.Role, "norm_weight") {
			for i := range vals {
				vals[i] = 1.0
			}
		}
		putF32Payload(t, header, payload, tensor.Name, vals)
	}
	if err := writeSafeTensorsFixture(filepath.Join(dflashDir, "model.safetensors"), header, payload); err != nil {
		t.Fatalf("write aligned safetensors: %v", err)
	}

	outDir := t.TempDir()
	plainPkg := filepath.Join(outDir, "plain.mll")
	dflashPkg := filepath.Join(outDir, "dflash.mll")
	if _, err := ExportPretrainedBERTPackageFromDirWithOptions(plainDir, plainPlan, plainPkg, PretrainedBERTPackageExportOptions{WeightDType: "f32"}); err != nil {
		t.Fatalf("export plain: %v", err)
	}
	if _, err := ExportPretrainedBERTPackageFromDirWithOptions(dflashDir, dflashPlan, dflashPkg, PretrainedBERTPackageExportOptions{WeightDType: "f32"}); err != nil {
		t.Fatalf("export dflash: %v", err)
	}

	ctx := context.Background()
	embPlain, err := OpenEmbedder(ctx, plainPkg, WithHostOnly())
	if err != nil {
		t.Fatalf("OpenEmbedder(plain): %v", err)
	}
	defer embPlain.Close()
	embDFlash, err := OpenEmbedder(ctx, dflashPkg, WithHostOnly())
	if err != nil {
		t.Fatalf("OpenEmbedder(dflash): %v", err)
	}
	defer embDFlash.Close()

	texts := []string{"hello world", "alpha beta gamma delta"}
	vPlain, err := embPlain.EmbedBatch(ctx, "", texts)
	if err != nil {
		t.Fatalf("EmbedBatch(plain): %v", err)
	}
	vDFlash, err := embDFlash.EmbedBatch(ctx, "", texts)
	if err != nil {
		t.Fatalf("EmbedBatch(dflash): %v", err)
	}
	for row := range vPlain {
		var maxDiff float64
		for i := range vPlain[row] {
			d := math.Abs(float64(vPlain[row][i] - vDFlash[row][i]))
			if d > maxDiff {
				maxDiff = d
			}
		}
		if maxDiff > 1e-6 {
			t.Fatalf("identity DFlash2 parity row %d maxDiff = %g > 1e-6", row, maxDiff)
		}
	}
}

func TestPretrainedBERTDFlashRoundTripQ8AndMatryoshka(t *testing.T) {
	for _, bidi := range []bool{true, false} {
		modeName := "bidi"
		if !bidi {
			modeName = "causal"
		}
		t.Run(modeName, func(t *testing.T) {
			srcDir := writeSyntheticDFlashBERTDir(t, 64, 32, 2, 4, 64, 32, 3, 8, bidi, []int{0, 1}, false)
			plan, err := PlanPretrainedBERTImportFromDir(srcDir, "M31-Labs/eos-embed-omni-v2-base-6l-q8")
			if err != nil {
				t.Fatalf("PlanPretrainedBERTImportFromDir: %v", err)
			}
			outDir := t.TempDir()
			f32Path := filepath.Join(outDir, "dflash.f32.mll")
			q8Path := filepath.Join(outDir, "dflash.q8.mll")
			if _, err := ExportPretrainedBERTPackageFromDirWithOptions(srcDir, plan, f32Path, PretrainedBERTPackageExportOptions{WeightDType: "f32"}); err != nil {
				t.Fatalf("export f32: %v", err)
			}
			if _, err := ExportPretrainedBERTPackageFromDirWithOptions(srcDir, plan, q8Path, PretrainedBERTPackageExportOptions{WeightDType: "q8"}); err != nil {
				t.Fatalf("export q8: %v", err)
			}

			// Verify q8 package kept DFlash control weights in f32 while quantizing BERT 2D matrices.
			q8Pkg, err := ReadPretrainedBERTPackageFile(q8Path)
			if err != nil {
				t.Fatalf("ReadPretrainedBERTPackageFile: %v", err)
			}
			rawWeights, err := q8Pkg.RawWeights()
			if err != nil {
				t.Fatalf("RawWeights: %v", err)
			}
			if got := rawWeights.Weights["encoder_layer_0_attention_conv_base_kernel"].DType; got != "f32" {
				t.Fatalf("dflash base_kernel dtype = %q, want f32", got)
			}
			if got := rawWeights.Weights["encoder_layer_0_attention_conv_kernel_proj_weight"].DType; got != "f32" {
				t.Fatalf("dflash kernel_proj dtype = %q, want f32", got)
			}
			if got := rawWeights.Weights["dflash_tap_fusion_fc_weight"].DType; got != "f32" {
				t.Fatalf("dflash_tap_fusion_fc_weight dtype = %q, want f32", got)
			}
			if got := rawWeights.Weights["token_embeddings"].DType; got != "q8" {
				t.Fatalf("token_embeddings dtype = %q, want q8", got)
			}

			ctx := context.Background()
			embF32, err := OpenEmbedder(ctx, f32Path, WithOutputDim(16))
			if err != nil {
				t.Fatalf("OpenEmbedder(f32): %v", err)
			}
			defer embF32.Close()
			if embF32.Dim() != 16 {
				t.Fatalf("WithOutputDim(16) Dim() = %d, want 16", embF32.Dim())
			}

			embQ8, err := OpenEmbedder(ctx, q8Path, WithHostOnly(), WithOutputDim(16))
			if err != nil {
				t.Fatalf("OpenEmbedder(q8): %v", err)
			}
			defer embQ8.Close()

			// Ragged batch padding must not corrupt shorter sequences (masked conv invariance).
			shortVec, err := embF32.Embed(ctx, "query", "hello")
			if err != nil {
				t.Fatalf("Embed(short): %v", err)
			}
			batchVecs, err := embF32.EmbedBatch(ctx, "query", []string{"hello", "alpha beta gamma delta world"})
			if err != nil {
				t.Fatalf("EmbedBatch: %v", err)
			}
			var maxPadDiff float64
			for i := range shortVec {
				d := math.Abs(float64(shortVec[i] - batchVecs[0][i]))
				if d > maxPadDiff {
					maxPadDiff = d
				}
			}
			if maxPadDiff > 1e-6 {
				t.Fatalf("single vs padded batch max diff = %g > 1e-6", maxPadDiff)
			}

			// q8 must stay close to f32.
			q8Vecs, err := embQ8.EmbedBatch(ctx, "query", []string{"hello", "alpha beta gamma delta world"})
			if err != nil {
				t.Fatalf("EmbedBatch(q8): %v", err)
			}
			for r := range q8Vecs {
				var dot float64
				for i := range q8Vecs[r] {
					dot += float64(q8Vecs[r][i] * batchVecs[r][i])
				}
				if dot < 0.99 {
					t.Fatalf("q8 vs f32 cosine row %d = %g < 0.99", r, dot)
				}
			}
		})
	}
}

func TestPretrainedBERTDFlashPyTorchParity(t *testing.T) {
	pyBin := os.Getenv("EOS_PYTORCH_PYTHON")
	if pyBin == "" {
		pyBin = "python3"
		if err := exec.Command(pyBin, "-c", "import torch, transformers, safetensors").Run(); err != nil {
			t.Skip("set EOS_PYTORCH_PYTHON to a Python with torch, transformers and safetensors installed")
		}
	}
	trainerPath, err := filepath.Abs(filepath.Join("..", "scripts", "colab", "distill_eos_embed_v2.py"))
	if err != nil {
		t.Fatalf("resolve trainer path: %v", err)
	}

	for _, tc := range []struct {
		name    string
		pooling string
		causal  bool
	}{
		{name: "bidi_cls", pooling: "cls", causal: false},
		{name: "causal_mean", pooling: "masked_mean", causal: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			work := t.TempDir()
			exportDir := filepath.Join(work, "pt_export")
			pyScript := `
import importlib.util, json, pathlib, sys
import torch
from transformers import BertConfig, BertModel

trainer_path, export_dir, pooling, causal_flag = sys.argv[1:5]
causal = causal_flag == "1"
spec = importlib.util.spec_from_file_location("distill_eos_embed_v2", trainer_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

torch.manual_seed(1234)
cfg = BertConfig(
    vocab_size=64, hidden_size=32, num_hidden_layers=2,
    num_attention_heads=4, intermediate_size=64, max_position_embeddings=32,
    type_vocab_size=2, layer_norm_eps=1e-12, hidden_act="gelu",
    hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
)
bert = BertModel(cfg)
model = mod.DFlashBertModel(bert, conv_kernel_size=3, conv_group_size=8, conv_bidirectional=not causal, tap_layer_ids=[0, 1])
with torch.no_grad():
    for p in model.parameters():
        p.normal_(mean=0.0, std=0.15)
    for l in range(2):
        layer = model.bert.encoder.layer[l]
        layer.attention.output.LayerNorm.weight.fill_(1.0).add_(0.05 * torch.randn(32))
        layer.output.LayerNorm.weight.fill_(1.0).add_(0.05 * torch.randn(32))
    model.dflash_tap_fusion.norm.weight.fill_(1.0)
    model.dflash_tap_fusion.gate.fill_(0.4)
model.eval()

out = pathlib.Path(export_dir)
out.mkdir(parents=True, exist_ok=True)
mod.save_eos_bert_model(model, out)
(out / "1_Pooling").mkdir(exist_ok=True)
(out / "1_Pooling" / "config.json").write_text(json.dumps({
    "word_embedding_dimension": 32,
    "pooling_mode_cls_token": pooling == "cls",
    "pooling_mode_mean_tokens": pooling == "masked_mean",
}))
vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "alpha", "beta", "gamma"]
vocab += [f"tok{i}" for i in range(len(vocab), 64)]
(out / "vocab.txt").write_text("\n".join(vocab) + "\n")

tok2id = {t: i for i, t in enumerate(vocab)}
seqs = [["[CLS]", "hello", "world", "[SEP]"], ["[CLS]", "alpha", "beta", "gamma", "hello", "[SEP]"]]
max_t = max(len(s) for s in seqs)
input_ids = torch.zeros((2, max_t), dtype=torch.long)
attn_mask = torch.zeros((2, max_t), dtype=torch.long)
for r, s in enumerate(seqs):
    for c, tok in enumerate(s):
        input_ids[r, c] = tok2id[tok]
        attn_mask[r, c] = 1
with torch.no_grad():
    embs = mod.encode_embeddings(model, {"input_ids": input_ids, "attention_mask": attn_mask}, pooling)
(out / "pt_ref.json").write_text(json.dumps(embs.cpu().tolist()))
`
			causalArg := "0"
			if tc.causal {
				causalArg = "1"
			}
			cmd := exec.Command(pyBin, "-c", pyScript, trainerPath, exportDir, tc.pooling, causalArg)
			if out, err := cmd.CombinedOutput(); err != nil {
				t.Fatalf("python parity script failed: %v\n%s", err, string(out))
			}

			var ptRef [][]float32
			refBytes, err := os.ReadFile(filepath.Join(exportDir, "pt_ref.json"))
			if err != nil {
				t.Fatalf("read pt_ref.json: %v", err)
			}
			if err := json.Unmarshal(refBytes, &ptRef); err != nil {
				t.Fatalf("unmarshal pt_ref.json: %v", err)
			}

			plan, err := PlanPretrainedBERTImportFromDir(exportDir, "synthetic/pt-parity")
			if err != nil {
				t.Fatalf("PlanPretrainedBERTImportFromDir: %v", err)
			}
			pkgPath := filepath.Join(work, "parity.f32.mll")
			if _, err := ExportPretrainedBERTPackageFromDirWithOptions(exportDir, plan, pkgPath, PretrainedBERTPackageExportOptions{WeightDType: "f32"}); err != nil {
				t.Fatalf("ExportPretrainedBERTPackageFromDirWithOptions: %v", err)
			}

			ctx := context.Background()
			// Test both default auto-backend (exercises CUDA bypass when GPU is present) and host-only.
			for _, hostOnly := range []bool{false, true} {
				var opts []OpenEmbedderOption
				if hostOnly {
					opts = append(opts, WithHostOnly())
				}
				emb, err := OpenEmbedder(ctx, pkgPath, opts...)
				if err != nil {
					t.Fatalf("OpenEmbedder(hostOnly=%v): %v", hostOnly, err)
				}
				goVecs, err := emb.EmbedBatch(ctx, "", []string{"hello world", "alpha beta gamma hello"})
				_ = emb.Close()
				if err != nil {
					t.Fatalf("EmbedBatch(hostOnly=%v): %v", hostOnly, err)
				}
				if len(goVecs) != len(ptRef) {
					t.Fatalf("row count mismatch: got %d want %d", len(goVecs), len(ptRef))
				}
				var maxAbs float64
				for r := range ptRef {
					for i := range ptRef[r] {
						d := math.Abs(float64(ptRef[r][i] - goVecs[r][i]))
						if d > maxAbs {
							maxAbs = d
						}
					}
				}
				t.Logf("%s (hostOnly=%v) PyTorch <-> Go max abs diff = %g", tc.name, hostOnly, maxAbs)
				if maxAbs > 1e-4 {
					t.Fatalf("%s (hostOnly=%v) PyTorch <-> Go max abs diff = %g > 1e-4", tc.name, hostOnly, maxAbs)
				}
			}
		})
	}
}

func TestEmbedderCatalogV2DFlashEntries(t *testing.T) {
	expected := map[string]struct {
		dim   int
		dtype string
		file  string
	}{
		"eos-embed-omni-v2-large-24l-q8": {dim: 1024, dtype: "q8", file: "eos-embed-omni-v2-large-24l-q8.mll"},
		"eos-embed-omni-v2-large-24l-q4": {dim: 1024, dtype: "q4", file: "eos-embed-omni-v2-large-24l-q4.mll"},
		"eos-embed-omni-v2-pro-12l-q8":   {dim: 768, dtype: "q8", file: "eos-embed-omni-v2-pro-12l-q8.mll"},
		"eos-embed-omni-v2-pro-12l-q4":   {dim: 768, dtype: "q4", file: "eos-embed-omni-v2-pro-12l-q4.mll"},
		"eos-embed-omni-v2-base-6l-q8":   {dim: 384, dtype: "q8", file: "eos-embed-omni-v2-base-6l-q8.mll"},
	}
	for alias, want := range expected {
		entry, ok := LookupCatalogEntry(alias)
		if !ok {
			t.Fatalf("missing catalog entry %q", alias)
		}
		if entry.RepoID != "M31-Labs/eos-embed-omni" || entry.Kind != "bert" || entry.Dim != want.dim || entry.WeightDType != want.dtype || entry.MLLFile != want.file {
			t.Fatalf("unexpected catalog entry for %q: %+v", alias, entry)
		}
	}
}
