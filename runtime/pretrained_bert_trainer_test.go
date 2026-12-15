package eosruntime

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestPretrainedBERTTrainerForwardParity(t *testing.T) {
	ctx := context.Background()
	texts := []string{"hello world", "alpha beta gamma delta"}
	for _, tc := range []struct {
		name    string
		kernel  int
		group   int
		bidi    bool
		taps    []int
		pooling string
	}{
		{"plain_cls", 0, 0, true, nil, "cls"},
		{"plain_mean", 0, 0, true, nil, "masked_mean"},
		{"dflash_bidi_cls", 3, 8, true, []int{0, 1}, "cls"},
		{"dflash_causal_mean", 3, 8, false, []int{0, 1}, "masked_mean"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srcDir := writeSyntheticDFlashBERTDir(t, 64, 32, 2, 4, 64, 32, tc.kernel, tc.group, tc.bidi, tc.taps, false)
			// Configure SentenceTransformers pooling file.
			poolDir := filepath.Join(srcDir, "1_Pooling")
			if err := os.MkdirAll(poolDir, 0o755); err != nil {
				t.Fatalf("mkdir 1_Pooling: %v", err)
			}
			poolDoc := map[string]any{
				"word_embedding_dimension":     32,
				"pooling_mode_cls_token":       tc.pooling == "cls",
				"pooling_mode_mean_tokens":     tc.pooling == "masked_mean",
				"pooling_mode_max_tokens":      false,
				"pooling_mode_mean_sqrt_len_tokens": false,
			}
			pb, _ := json.Marshal(poolDoc)
			if err := os.WriteFile(filepath.Join(poolDir, "config.json"), pb, 0o644); err != nil {
				t.Fatalf("write pooling config: %v", err)
			}

			plan, err := PlanPretrainedBERTImportFromDir(srcDir, "synthetic/"+tc.name)
			if err != nil {
				t.Fatalf("PlanPretrainedBERTImportFromDir: %v", err)
			}
			pkgPath := filepath.Join(t.TempDir(), "ref.f32.mll")
			if _, err := ExportPretrainedBERTPackageFromDirWithOptions(srcDir, plan, pkgPath, PretrainedBERTPackageExportOptions{WeightDType: "f32"}); err != nil {
				t.Fatalf("ExportPretrainedBERTPackageFromDirWithOptions: %v", err)
			}
			emb, err := OpenEmbedder(ctx, pkgPath, WithHostOnly())
			if err != nil {
				t.Fatalf("OpenEmbedder: %v", err)
			}
			defer emb.Close()
			wantVecs, err := emb.EmbedBatch(ctx, "", texts)
			if err != nil {
				t.Fatalf("EmbedBatch: %v", err)
			}

			tr, err := NewPretrainedBERTTrainer(PretrainedBERTTrainConfig{
				SourceDir: srcDir,
				ModelName: "synthetic/" + tc.name,
				Pooling:   tc.pooling,
				MaxLength: 32,
				HostOnly:  true,
			})
			if err != nil {
				t.Fatalf("NewPretrainedBERTTrainer: %v", err)
			}
			defer tr.Close()

			ids, mask, tt, tokens, err := tokenizeBERTBatch(tr.tokenizer, texts, 32)
			if err != nil {
				t.Fatalf("tokenizeBERTBatch: %v", err)
			}
			got, _, err := tr.forward(ids, mask, tt, len(texts), tokens, false)
			if err != nil {
				t.Fatalf("tr.forward: %v", err)
			}
			H := tr.bertCfg.HiddenSize
			var maxDiff float64
			for i := range texts {
				for d := 0; d < H; d++ {
					diff := math.Abs(float64(got[i*H+d] - wantVecs[i][d]))
					if diff > maxDiff {
						maxDiff = diff
					}
				}
			}
			if maxDiff > 1e-5 {
				t.Fatalf("%s max abs diff = %g (> 1e-5)", tc.name, maxDiff)
			}
		})
	}
}

func TestPretrainedBERTTrainerGradCheck(t *testing.T) {
	texts := []string{"hello world", "alpha beta gamma"}
	for _, tc := range []struct {
		name     string
		loraRank int
		bidi     bool
		pooling  string
	}{
		{"lora_dflash_bidi_cls", 2, true, "cls"},
		{"full_dflash_causal_mean", 0, false, "masked_mean"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srcDir := writeSyntheticDFlashBERTDir(t, 32, 16, 2, 2, 32, 16, 3, 4, tc.bidi, []int{0, 1}, false)
			tr, err := NewPretrainedBERTTrainer(PretrainedBERTTrainConfig{
				SourceDir: srcDir,
				ModelName: "synthetic/" + tc.name,
				Pooling:   tc.pooling,
				MaxLength: 16,
				LoRARank:  tc.loraRank,
				LoRAAlpha: 8,
				HostOnly:  true,
			})
			if err != nil {
				t.Fatalf("NewPretrainedBERTTrainer: %v", err)
			}
			defer tr.Close()

			// Give loraB small nonzero values so loraA and upstream paths have rich non-zero grads.
			if tc.loraRank > 0 {
				for _, p := range tr.trainableParams() {
					if strings.HasSuffix(p.name, ".lora_b") {
						for i := range p.data {
							p.data[i] = 0.05 * float32(math.Sin(float64(i*7+1)))
						}
					}
				}
			}

			ids, mask, tt, tokens, err := tokenizeBERTBatch(tr.tokenizer, texts, 16)
			if err != nil {
				t.Fatalf("tokenizeBERTBatch: %v", err)
			}
			H := tr.bertCfg.HiddenSize
			target := make([]float32, len(texts)*H)
			for i := range target {
				target[i] = float32(math.Cos(float64(i*3 + 1)))
			}

			computeLoss := func() (float64, []float32, *bertTrainSeqCache) {
				out, cache, fwdErr := tr.forward(ids, mask, tt, len(texts), tokens, true)
				if fwdErr != nil {
					t.Fatalf("forward: %v", fwdErr)
				}
				var loss float64
				g := make([]float32, len(out))
				for i := range out {
					loss += float64(out[i] * target[i])
					g[i] = target[i]
				}
				return loss, g, cache
			}

			_, gOut, cache := computeLoss()
			tr.zeroGrads()
			tr.backward(gOut, cache)

			// Verify every trainable parameter group matches central finite differences.
			const eps = float32(1e-3)
			checkedGroups := 0
			for _, p := range tr.trainableParams() {
				// Pick representative indices inside each tensor to keep runtime fast while covering all params.
				indices := []int{0}
				if len(p.data) > 5 {
					indices = append(indices, len(p.data)/3, len(p.data)-1)
				}
				for _, idx := range indices {
					orig := p.data[idx]
					p.data[idx] = orig + eps
					lPlus, _, _ := computeLoss()
					p.data[idx] = orig - eps
					lMinus, _, _ := computeLoss()
					p.data[idx] = orig

					fd := (lPlus - lMinus) / (2.0 * float64(eps))
					ana := float64(p.grad[idx])
					diff := math.Abs(fd - ana)
					scale := math.Max(1.0, math.Abs(fd)+math.Abs(ana))
					if diff/scale > 2e-3 {
						t.Fatalf("%s param=%s[%d]: analytic=%g fd=%g rel_err=%g", tc.name, p.name, idx, ana, fd, diff/scale)
					}
				}
				checkedGroups++
			}
			if checkedGroups == 0 {
				t.Fatal("no trainable params checked")
			}
		})
	}
}

func TestPretrainedBERTTrainerTrainResumeSealAndOpenEmbedder(t *testing.T) {
	const hidden = 32
	srcDir := writeSyntheticDFlashBERTDir(t, 64, hidden, 2, 4, 64, 32, 0, 0, true, nil, false)
	outDir := t.TempDir()
	shardPath := filepath.Join(t.TempDir(), "teacher_cache_shard_00000.jsonl")

	rows := []BERTDistillRow{
		{
			Query:             "hello world",
			Positive:          "hello alpha",
			Negatives:         []string{"gamma delta"},
			RerankerPosLogit:  3.5,
			RerankerNegLogits: []float64{-2.5},
		},
		{
			Query:             "beta gamma",
			Positive:          "beta delta",
			Negatives:         []string{"hello world"},
			RerankerPosLogit:  3.0,
			RerankerNegLogits: []float64{-3.0},
		},
		{
			Query:             "alpha delta",
			Positive:          "alpha world",
			Negatives:         []string{"beta gamma"},
			RerankerPosLogit:  2.8,
			RerankerNegLogits: []float64{-1.8},
		},
		{
			Query:             "world gamma",
			Positive:          "world delta",
			Negatives:         []string{"hello alpha"},
			RerankerPosLogit:  3.2,
			RerankerNegLogits: []float64{-2.2},
		},
	}
	var sb strings.Builder
	for _, r := range rows {
		b, err := json.Marshal(r)
		if err != nil {
			t.Fatalf("marshal row: %v", err)
		}
		sb.Write(b)
		sb.WriteByte('\n')
	}
	if err := os.WriteFile(shardPath, []byte(sb.String()), 0o644); err != nil {
		t.Fatalf("write shard: %v", err)
	}

	baseCfg := PretrainedBERTTrainConfig{
		SourceDir:            srcDir,
		ModelName:            "M31-Labs/eos-embed-omni-v2-synth",
		TeacherCachePath:     shardPath,
		OutputDir:            outDir,
		WeightDTypes:         []string{"f32", "q8"},
		Pooling:              "cls",
		MaxLength:            24,
		Steps:                2,
		BatchSize:            4,
		LoRARank:             4,
		LoRAAlpha:            16,
		AnchorWeight:         0.01,
		DFlashConvKernelSize: 3,
		DFlashConvGroupSize:  8,
		DFlashTapLayerIDs:    []int{0, 1},
		LR:                   2e-3,
		TQBits:               4,
		TQBlockDims:          []int{16, 16},
		TQBandBits:           []int{4, 4},
		TQFwhtRounds:         2,
		QATStartFraction:     0.0,
		Seed:                 99,
		SaveEverySteps:       2,
		HostOnly:             true,
	}

	rep1, err := RunPretrainedBERTTraining(baseCfg)
	if err != nil {
		t.Fatalf("RunPretrainedBERTTraining step 1..2: %v", err)
	}
	if rep1.StepsCompleted != 2 {
		t.Fatalf("StepsCompleted = %d, want 2", rep1.StepsCompleted)
	}
	ckptPath := filepath.Join(outDir, "checkpoint_pretrained_bert.safetensors")
	if _, err := os.Stat(ckptPath); err != nil {
		t.Fatalf("expected checkpoint %s: %v", ckptPath, err)
	}

	// Resume for 2 more steps (total steps = 4).
	resumeCfg := baseCfg
	resumeCfg.Steps = 4
	resumeCfg.Resume = true
	rep2, err := RunPretrainedBERTTraining(resumeCfg)
	if err != nil {
		t.Fatalf("RunPretrainedBERTTraining resume 3..4: %v", err)
	}
	if rep2.StepsCompleted != 4 {
		t.Fatalf("resumed StepsCompleted = %d, want 4", rep2.StepsCompleted)
	}
	if rep2.FinalLoss >= rep1.InitialLoss {
		t.Fatalf("expected loss to decrease across 4 steps: initial=%g final=%g", rep1.InitialLoss, rep2.FinalLoss)
	}

	f32Pkg := rep2.SealedPackages["f32"]
	q8Pkg := rep2.SealedPackages["q8"]
	if f32Pkg == "" || q8Pkg == "" {
		t.Fatalf("missing sealed packages: %+v", rep2.SealedPackages)
	}

	// Check DFlash weights stay f32 inside q8 .mll.
	pkgQ8File, err := ReadPretrainedBERTPackageFile(q8Pkg)
	if err != nil {
		t.Fatalf("ReadPretrainedBERTPackageFile: %v", err)
	}
	rawW, err := pkgQ8File.RawWeights()
	if err != nil {
		t.Fatalf("RawWeights: %v", err)
	}
	if got := rawW.Weights["encoder_layer_0_attention_conv_base_kernel"].DType; got != "f32" {
		t.Fatalf("dflash conv dtype = %q, want f32", got)
	}
	if got := rawW.Weights["dflash_tap_fusion_fc_weight"].DType; got != "f32" {
		t.Fatalf("tap fusion dtype = %q, want f32", got)
	}

	// Verify OpenEmbedder runs both packages and matches merged trainer export.
	ctx := context.Background()
	embF32, err := OpenEmbedder(ctx, f32Pkg, WithHostOnly())
	if err != nil {
		t.Fatalf("OpenEmbedder(f32): %v", err)
	}
	defer embF32.Close()
	embQ8, err := OpenEmbedder(ctx, q8Pkg, WithHostOnly())
	if err != nil {
		t.Fatalf("OpenEmbedder(q8): %v", err)
	}
	defer embQ8.Close()

	probe := []string{"hello world", "beta gamma"}
	vF32, err := embF32.EmbedBatch(ctx, "", probe)
	if err != nil {
		t.Fatalf("EmbedBatch(f32): %v", err)
	}
	vQ8, err := embQ8.EmbedBatch(ctx, "", probe)
	if err != nil {
		t.Fatalf("EmbedBatch(q8): %v", err)
	}

	exportTr, err := NewPretrainedBERTTrainer(PretrainedBERTTrainConfig{
		SourceDir: rep2.ExportDir,
		Pooling:   "cls",
		MaxLength: 24,
		HostOnly:  true,
	})
	if err != nil {
		t.Fatalf("NewPretrainedBERTTrainer(exportDir): %v", err)
	}
	defer exportTr.Close()
	ids, mask, tt, tokens, err := tokenizeBERTBatch(exportTr.tokenizer, probe, 24)
	if err != nil {
		t.Fatalf("tokenizeBERTBatch: %v", err)
	}
	trOut, _, err := exportTr.forward(ids, mask, tt, len(probe), tokens, false)
	if err != nil {
		t.Fatalf("exportTr.forward: %v", err)
	}

	var maxExportDiff float64
	var minQ8Cos float64 = 1.0
	for i := range probe {
		var dot float64
		for d := 0; d < hidden; d++ {
			diff := math.Abs(float64(vF32[i][d] - trOut[i*hidden+d]))
			if diff > maxExportDiff {
				maxExportDiff = diff
			}
			dot += float64(vF32[i][d]) * float64(vQ8[i][d])
		}
		if dot < minQ8Cos {
			minQ8Cos = dot
		}
	}
	if maxExportDiff > 1e-5 {
		t.Fatalf("sealed f32 vs exported trainer max diff = %g (> 1e-5)", maxExportDiff)
	}
	if minQ8Cos < 0.99 {
		t.Fatalf("sealed q8 vs f32 min cosine = %g (< 0.99)", minQ8Cos)
	}
}
