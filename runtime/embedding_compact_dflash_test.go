package eosruntime

import (
	"math"
	"math/rand"
	"path/filepath"
	"testing"

	"m31labs.dev/eos/runtime/backend"
)

func buildCompactDFlashTestTrainer(t *testing.T, kernelSize, groupSize int, bidi bool, tapLayerIDs []int, identity bool) (*EmbeddingTrainer, EmbeddingTrainCheckpoint) {
	t.Helper()
	ckpt := compactTrainStateTestCheckpoint(3)
	ckpt.Manifest.DFlashConvKernelSize = kernelSize
	ckpt.Manifest.DFlashConvGroupSize = groupSize
	ckpt.Manifest.DFlashConvBidirectional = &bidi
	ckpt.Manifest.DFlashTapLayerIDs = append([]int(nil), tapLayerIDs...)
	mod := compactTrainStateTestModule(ckpt)

	if err := InitializeCompactDFlashWeights(ckpt.Manifest, ckpt.Tensors, 77); err != nil {
		t.Fatalf("InitializeCompactDFlashWeights: %v", err)
	}
	if !identity {
		rng := rand.New(rand.NewSource(909))
		for name, tensor := range ckpt.Tensors {
			if len(tensor.Shape) == 0 {
				continue
			}
			if name == "dflash_tap_fusion_gate" {
				for i := range tensor.F32 {
					tensor.F32[i] = float32(0.35 + 0.1*rng.NormFloat64())
				}
			} else if len(tensor.F32) > 0 && (name == "dflash_tap_fusion_fc_bias" || name == "dflash_tap_fusion_norm_bias") {
				for i := range tensor.F32 {
					tensor.F32[i] = float32(0.05 * rng.NormFloat64())
				}
			} else if len(tensor.F32) > 0 && name != "token_embedding" && name != "role_embedding" && name != "output_projection" {
				if isCompactDFlashTensorName(name) {
					for i := range tensor.F32 {
						tensor.F32[i] += float32(0.04 * rng.NormFloat64())
					}
				}
			}
		}
	}

	state, err := LoadCompactEmbeddingTrainStateFromCheckpoint(ckpt, ckpt.Manifest)
	if err != nil {
		t.Fatalf("LoadCompactEmbeddingTrainStateFromCheckpoint: %v", err)
	}
	trainer, err := newCompactEmbeddingTrainerFromTrainState(mod, state)
	if err != nil {
		t.Fatalf("newCompactEmbeddingTrainerFromTrainState: %v", err)
	}
	trainer.config.LearningRate = 1e-2
	trainer.config.ContrastiveLoss = "grouped_infonce"
	trainer.config.Temperature = 0.1
	return trainer, ckpt
}

func isCompactDFlashTensorName(name string) bool {
	return name == "dflash_tap_fusion_fc_weight" ||
		name == "dflash_tap_fusion_fc_bias" ||
		name == "dflash_tap_fusion_norm_weight" ||
		name == "dflash_tap_fusion_norm_bias" ||
		name == "dflash_tap_fusion_gate" ||
		(len(name) > 6 && (compactLayerTensorNameRE.MatchString(name) && name[len(name)-1] == 'l' || compactLayerTensorNameRE.MatchString(name) && len(name) > 11 && name[len(name)-11:] == "kernel_proj"))
}

func TestCompactEmbeddingDFlashIdentityInitParity(t *testing.T) {
	plainCkpt := compactTrainStateTestCheckpoint(3)
	plainMod := compactTrainStateTestModule(plainCkpt)
	plainState, err := LoadCompactEmbeddingTrainStateFromCheckpoint(plainCkpt, plainCkpt.Manifest)
	if err != nil {
		t.Fatalf("plain state: %v", err)
	}
	plainTrainer, err := newCompactEmbeddingTrainerFromTrainState(plainMod, plainState)
	if err != nil {
		t.Fatalf("plain trainer: %v", err)
	}
	defer plainTrainer.Close()

	dflashTrainer, _ := buildCompactDFlashTestTrainer(t, 3, 2, true, []int{0, 1}, true)
	defer dflashTrainer.Close()

	tokens := []int32{1, 2, 3, 0}
	mask := []int32{1, 1, 1, 0}
	seqPlain, err := plainTrainer.encodeCompactSequence(tokens, mask, 0, plainTrainer.prepareCompactForwardWeights())
	if err != nil {
		t.Fatalf("encode plain: %v", err)
	}
	seqDFlash, err := dflashTrainer.encodeCompactSequence(tokens, mask, 0, dflashTrainer.prepareCompactForwardWeights())
	if err != nil {
		t.Fatalf("encode dflash: %v", err)
	}
	var maxDiff float64
	for i := range seqPlain.pooled {
		if d := math.Abs(float64(seqPlain.pooled[i] - seqDFlash.pooled[i])); d > maxDiff {
			maxDiff = d
		}
	}
	if maxDiff > 1e-6 {
		t.Fatalf("compact DFlash identity parity maxDiff = %g > 1e-6", maxDiff)
	}
}

func TestCompactEmbeddingDFlashGradCheck(t *testing.T) {
	trainer, _ := buildCompactDFlashTestTrainer(t, 3, 2, true, []int{0, 1}, false)
	defer trainer.Close()

	tokens := []int32{1, 2, 3, 4}
	mask := []int32{1, 1, 1, 0}
	gradPooled := []float32{0.6, -0.4, 0.3}

	forward := trainer.prepareCompactForwardWeights()
	seq, err := trainer.encodeCompactSequence(tokens, mask, 1, forward)
	if err != nil {
		t.Fatalf("encodeCompactSequence: %v", err)
	}
	grads := newCompactEmbeddingGradState(trainer.compactState)
	if err := trainer.backpropCompactEncodedSequence(seq, gradPooled, forward, grads); err != nil {
		t.Fatalf("backpropCompactEncodedSequence: %v", err)
	}

	lossFn := func() float64 {
		f := trainer.prepareCompactForwardWeights()
		s, err := trainer.encodeCompactSequence(tokens, mask, 1, f)
		if err != nil {
			t.Fatalf("forward: %v", err)
		}
		var total float64
		for i := range s.pooled {
			total += float64(s.pooled[i]) * float64(gradPooled[i])
		}
		return total
	}

	const eps = 1e-3
	checkParam := func(name string, param *backend.Tensor, grad []float32) {
		t.Helper()
		var maxErr float64
		limit := len(param.F32)
		if limit > 32 {
			limit = 32
		}
		for i := 0; i < limit; i++ {
			orig := param.F32[i]
			param.F32[i] = orig + eps
			trainer.forwardDirty = true
			lPos := lossFn()
			param.F32[i] = orig - eps
			trainer.forwardDirty = true
			lNeg := lossFn()
			param.F32[i] = orig
			trainer.forwardDirty = true
			num := (lPos - lNeg) / (2 * eps)
			if d := math.Abs(num - float64(grad[i])); d > maxErr {
				maxErr = d
			}
		}
		if maxErr > 1e-3 {
			t.Fatalf("compact DFlash %s max grad err = %g > 1e-3", name, maxErr)
		}
	}

	checkParam("token_embedding", trainer.compactState.TokenEmbedding.Tensor, grads.token)
	checkParam("role_embedding", trainer.compactState.RoleEmbedding.Tensor, grads.role)
	checkParam("output_projection", trainer.compactState.OutputProjection.Tensor, grads.outputProjection)
	for i := range trainer.compactState.Layers {
		l := &trainer.compactState.Layers[i]
		g := &grads.layers[i]
		checkParam("attn_q", l.AttentionQuery.Tensor, g.attnQ)
		checkParam("attn_o", l.AttentionOutput.Tensor, g.attnO)
		checkParam("ffn_up", l.FFNUp.Tensor, g.ffnUp)
		checkParam("ffn_down", l.FFNDown.Tensor, g.ffnDown)
		checkParam("attn_conv_base", l.AttentionConvBaseKernel.Tensor, g.attnConvBaseKernel)
		checkParam("attn_conv_proj", l.AttentionConvKernelProj.Tensor, g.attnConvKernelProj)
		checkParam("mlp_conv_base", l.MLPConvBaseKernel.Tensor, g.mlpConvBaseKernel)
		checkParam("mlp_conv_proj", l.MLPConvKernelProj.Tensor, g.mlpConvKernelProj)
	}
	checkParam("tap_fc_w", trainer.compactState.TapFusionFCWeight.Tensor, grads.tapFCWeight)
	checkParam("tap_fc_b", trainer.compactState.TapFusionFCBias.Tensor, grads.tapFCBias)
	checkParam("tap_norm_w", trainer.compactState.TapFusionNormWeight.Tensor, grads.tapNormWeight)
	checkParam("tap_norm_b", trainer.compactState.TapFusionNormBias.Tensor, grads.tapNormBias)
	checkParam("tap_gate", trainer.compactState.TapFusionGate.Tensor, grads.tapGate)
}

func TestCompactEmbeddingDFlashTrainCheckpointAndExport(t *testing.T) {
	trainer, ckpt := buildCompactDFlashTestTrainer(t, 3, 2, true, []int{0, 1}, true)
	defer trainer.Close()
	mod := compactTrainStateTestModule(ckpt)

	batch := compactHardNegativeBatchForTest()
	initialGate := append([]float32(nil), trainer.compactState.TapFusionGate.Tensor.F32...)
	var losses []float32
	for step := 0; step < 6; step++ {
		m, err := trainer.TrainHardNegativeContrastiveStep(batch)
		if err != nil {
			t.Fatalf("step %d: %v", step, err)
		}
		losses = append(losses, m.Loss)
	}
	if !(losses[len(losses)-1] < losses[0]) {
		t.Fatalf("expected loss reduction across DFlash compact steps, got %v", losses)
	}
	gateMoved := false
	for i := range initialGate {
		if math.Abs(float64(trainer.compactState.TapFusionGate.Tensor.F32[i]-initialGate[i])) > 1e-6 {
			gateMoved = true
			break
		}
	}
	if !gateMoved {
		t.Fatal("expected DFlash tap gate to update from 0 during training")
	}

	// Verify manifest serialization, checkpoint save/restore, and ExportInferenceWeights.
	saved, err := trainer.Checkpoint()
	if err != nil {
		t.Fatalf("Checkpoint: %v", err)
	}
	ckptPath := filepath.Join(t.TempDir(), "compact_dflash.ckpt.mll")
	if err := saved.WriteFile(ckptPath); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	reloaded, err := ReadEmbeddingTrainCheckpointFile(ckptPath)
	if err != nil {
		t.Fatalf("ReadEmbeddingTrainCheckpointFile: %v", err)
	}
	restored, err := NewEmbeddingTrainerFromCheckpoint(mod, reloaded)
	if err != nil {
		t.Fatalf("NewEmbeddingTrainerFromCheckpoint: %v", err)
	}
	defer restored.Close()

	weights, err := restored.ExportInferenceWeights()
	if err != nil {
		t.Fatalf("ExportInferenceWeights: %v", err)
	}
	for _, want := range []string{
		"layer0_attention_conv_base_kernel",
		"layer0_attention_conv_kernel_proj",
		"layer1_mlp_conv_kernel_proj",
		"dflash_tap_fusion_fc_weight",
		"dflash_tap_fusion_gate",
	} {
		if weights[want] == nil {
			t.Fatalf("missing exported DFlash weight %q", want)
		}
	}
}
