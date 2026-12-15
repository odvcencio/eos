//go:build linux && cgo

package cuda

import (
	"context"
	"fmt"
	"math"
	"strconv"
	"strings"
	"testing"
	"time"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
)

func buildSyntheticDFlashBERTInputsForCUDATest(
	layers, hidden, heads, intermediate, vocab, maxPos, typeVocab int,
	kernelSize, groupSize int,
	bidirectional bool,
	tapLayerIDs []int,
	pooling string,
	batch, tokens int,
) (eosartifact.Step, []*backend.Tensor) {
	inputIDsData := make([]int32, batch*tokens)
	maskData := make([]int32, batch*tokens)
	typeIDsData := make([]int32, batch*tokens)
	for b := 0; b < batch; b++ {
		active := tokens - (b % 3)
		if active < 2 {
			active = tokens
		}
		for t := 0; t < tokens; t++ {
			idx := b*tokens + t
			inputIDsData[idx] = int32((idx*7 + 3) % vocab)
			if t < active {
				maskData[idx] = 1
			}
			typeIDsData[idx] = int32((b + t) % typeVocab)
		}
	}
	gen := func(n int, bias, amp float32, seed int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = bias + amp*float32(math.Sin(float64((i+1)*13+seed*29)))
		}
		return out
	}

	inputs := []*backend.Tensor{
		backend.NewTensorI32([]int{batch, tokens}, inputIDsData),
		backend.NewTensorI32([]int{batch, tokens}, maskData),
		backend.NewTensorI32([]int{batch, tokens}, typeIDsData),
		backend.NewTensorF32([]int{vocab, hidden}, gen(vocab*hidden, 0, 0.18, 1)),
		backend.NewTensorF32([]int{maxPos, hidden}, gen(maxPos*hidden, 0, 0.05, 2)),
		backend.NewTensorF32([]int{typeVocab, hidden}, gen(typeVocab*hidden, 0, 0.04, 3)),
		backend.NewTensorF32([]int{hidden}, gen(hidden, 1.0, 0.08, 4)),
		backend.NewTensorF32([]int{hidden}, gen(hidden, 0.0, 0.03, 5)),
	}
	stepInputs := []string{
		"input_ids",
		"attention_mask",
		"token_type_ids",
		"token_embeddings",
		"position_embeddings",
		"token_type_embeddings",
		"embedding_layernorm_weight",
		"embedding_layernorm_bias",
	}

	for l := 0; l < layers; l++ {
		sBase := 100 + l*20
		p := fmt.Sprintf("encoder_layer_%d_", l)
		inputs = append(inputs,
			backend.NewTensorF32([]int{hidden, hidden}, gen(hidden*hidden, 0, 0.08, sBase+0)),
			backend.NewTensorF32([]int{hidden}, gen(hidden, 0, 0.02, sBase+1)),
			backend.NewTensorF32([]int{hidden, hidden}, gen(hidden*hidden, 0, 0.08, sBase+2)),
			backend.NewTensorF32([]int{hidden}, gen(hidden, 0, 0.02, sBase+3)),
			backend.NewTensorF32([]int{hidden, hidden}, gen(hidden*hidden, 0, 0.08, sBase+4)),
			backend.NewTensorF32([]int{hidden}, gen(hidden, 0, 0.02, sBase+5)),
			backend.NewTensorF32([]int{hidden, hidden}, gen(hidden*hidden, 0, 0.08, sBase+6)),
			backend.NewTensorF32([]int{hidden}, gen(hidden, 0, 0.02, sBase+7)),
			backend.NewTensorF32([]int{hidden}, gen(hidden, 1.0, 0.05, sBase+8)),
			backend.NewTensorF32([]int{hidden}, gen(hidden, 0, 0.02, sBase+9)),
			backend.NewTensorF32([]int{intermediate, hidden}, gen(intermediate*hidden, 0, 0.07, sBase+10)),
			backend.NewTensorF32([]int{intermediate}, gen(intermediate, 0, 0.02, sBase+11)),
			backend.NewTensorF32([]int{hidden, intermediate}, gen(hidden*intermediate, 0, 0.07, sBase+12)),
			backend.NewTensorF32([]int{hidden}, gen(hidden, 0, 0.02, sBase+13)),
			backend.NewTensorF32([]int{hidden}, gen(hidden, 1.0, 0.05, sBase+14)),
			backend.NewTensorF32([]int{hidden}, gen(hidden, 0, 0.02, sBase+15)),
		)
		stepInputs = append(stepInputs,
			p+"attention_query_weight", p+"attention_query_bias",
			p+"attention_key_weight", p+"attention_key_bias",
			p+"attention_value_weight", p+"attention_value_bias",
			p+"attention_output_weight", p+"attention_output_bias",
			p+"attention_layernorm_weight", p+"attention_layernorm_bias",
			p+"intermediate_weight", p+"intermediate_bias",
			p+"output_weight", p+"output_bias",
			p+"output_layernorm_weight", p+"output_layernorm_bias",
		)
		if kernelSize > 0 {
			numGroups := hidden / groupSize
			projRows := 2 * kernelSize * numGroups
			inputs = append(inputs,
				backend.NewTensorF32([]int{2, kernelSize, hidden}, gen(2*kernelSize*hidden, 0.4, 0.15, sBase+16)),
				backend.NewTensorF32([]int{projRows, hidden}, gen(projRows*hidden, 0, 0.05, sBase+17)),
				backend.NewTensorF32([]int{2, kernelSize, hidden}, gen(2*kernelSize*hidden, 0.4, 0.15, sBase+18)),
				backend.NewTensorF32([]int{projRows, hidden}, gen(projRows*hidden, 0, 0.05, sBase+19)),
			)
			stepInputs = append(stepInputs,
				p+"attention_conv_base_kernel",
				p+"attention_conv_kernel_proj_weight",
				p+"mlp_conv_base_kernel",
				p+"mlp_conv_kernel_proj_weight",
			)
		}
	}
	if len(tapLayerIDs) > 0 {
		tapInDim := len(tapLayerIDs) * hidden
		inputs = append(inputs,
			backend.NewTensorF32([]int{hidden, tapInDim}, gen(hidden*tapInDim, 0, 0.05, 900)),
			backend.NewTensorF32([]int{hidden}, gen(hidden, 0, 0.02, 901)),
			backend.NewTensorF32([]int{hidden}, gen(hidden, 1.0, 0.05, 902)),
			backend.NewTensorF32([]int{hidden}, gen(hidden, 0, 0.02, 903)),
			backend.NewTensorF32([]int{hidden}, gen(hidden, 0.35, 0.1, 904)),
		)
		stepInputs = append(stepInputs,
			"dflash_tap_fusion_fc_weight",
			"dflash_tap_fusion_fc_bias",
			"dflash_tap_fusion_norm_weight",
			"dflash_tap_fusion_norm_bias",
			"dflash_tap_fusion_gate",
		)
	}

	attrs := map[string]string{
		"num_hidden_layers":   strconv.Itoa(layers),
		"num_attention_heads": strconv.Itoa(heads),
		"epsilon":             "1e-12",
		"hidden_act":          "gelu",
		"pooling":             pooling,
		"normalization":       "l2",
	}
	if kernelSize > 0 {
		attrs["dflash_conv_kernel_size"] = strconv.Itoa(kernelSize)
		attrs["dflash_conv_group_size"] = strconv.Itoa(groupSize)
		attrs["dflash_conv_bidirectional"] = strconv.FormatBool(bidirectional)
	}
	if len(tapLayerIDs) > 0 {
		parts := make([]string, len(tapLayerIDs))
		for i, id := range tapLayerIDs {
			parts[i] = strconv.Itoa(id)
		}
		attrs["dflash_tap_layer_ids"] = strings.Join(parts, ",")
	}
	step := eosartifact.Step{
		Entry:      "bert_embed",
		Kind:       eosartifact.StepBERTEmbedder,
		Name:       "bert_embed_dflash_cuda_test",
		Inputs:     stepInputs,
		Outputs:    []string{"embeddings"},
		Attributes: attrs,
	}
	return step, inputs
}

func TestBERTCUDADFlashParity(t *testing.T) {
	ctx := context.Background()
	rt, err := newDeviceRuntime()
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer rt.close()

	for _, tc := range []struct {
		name    string
		layers  int
		hidden  int
		heads   int
		inter   int
		kernel  int
		group   int
		bidi    bool
		taps    []int
		pooling string
	}{
		{"bidi_cls_conv_and_taps", 3, 64, 4, 128, 3, 16, true, []int{0, 2}, "cls"},
		{"causal_mean_conv_and_taps", 3, 64, 4, 128, 3, 16, false, []int{1, 2}, "masked_mean"},
		{"conv_only", 2, 64, 4, 128, 5, 32, true, nil, "cls"},
		{"taps_only", 2, 64, 4, 128, 0, 0, true, []int{0, 1}, "masked_mean"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			step, inputs := buildSyntheticDFlashBERTInputsForCUDATest(
				tc.layers, tc.hidden, tc.heads, tc.inter, 128, 32, 2,
				tc.kernel, tc.group, tc.bidi, tc.taps, tc.pooling, 4, 12,
			)
			mod := &eosartifact.Module{
				Metadata: map[string]any{
					"pretrained_bert_package_weight_set_generation": "test_" + tc.name,
				},
			}
			exec := &executor{device: rt, module: mod}
			outType := eosartifact.ValueType{
				Kind: eosartifact.ValueTensor,
				Tensor: &eosartifact.TensorType{
					DType: "f32",
					Shape: []string{"B", strconv.Itoa(tc.hidden)},
				},
			}
			res, handled, err := exec.dispatchStep(ctx, step, outType, inputs)
			if err != nil {
				t.Fatalf("CUDA dispatchStep: %v", err)
			}
			if !handled || len(res.Outputs) != 1 {
				t.Fatalf("expected CUDA step to handle DFlash BERT embedder, handled=%v", handled)
			}
			cudaVecs := res.Outputs[0].F32

			layerEnd := 8 + tc.layers*16
			if tc.kernel > 0 {
				layerEnd = 8 + tc.layers*20
			}
			refTensor, err := backend.BERTEmbedderReferenceWithOptions(
				inputs[0], inputs[1], inputs[2],
				inputs[3], inputs[4], inputs[5], inputs[6], inputs[7],
				inputs[8:layerEnd],
				tc.layers, tc.heads, 1e-12, "gelu", tc.pooling,
				backend.BERTEmbedderDFlashOptions{
					ConvKernelSize:    tc.kernel,
					ConvGroupSize:     tc.group,
					ConvBidirectional: tc.bidi,
					TapLayerIDs:       tc.taps,
					TapWeights:        inputs[layerEnd:],
				},
				outType,
			)
			if err != nil {
				t.Fatalf("host reference: %v", err)
			}
			var maxDiff float64
			for i := range cudaVecs {
				diff := math.Abs(float64(cudaVecs[i] - refTensor.F32[i]))
				if diff > maxDiff {
					maxDiff = diff
				}
			}
			t.Logf("%s CUDA vs Host max abs diff = %g", tc.name, maxDiff)
			if maxDiff > 1e-5 {
				t.Fatalf("%s CUDA vs Host max abs diff = %g (> 1e-5)", tc.name, maxDiff)
			}
		})
	}
}

func TestBERTCUDADFlashLatencyComparison(t *testing.T) {
	ctx := context.Background()
	rt, err := newDeviceRuntime()
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer rt.close()

	const (
		layers = 6
		hidden = 384
		heads  = 12
		inter  = 1536
		batch  = 16
		tokens = 128
	)
	step, inputs := buildSyntheticDFlashBERTInputsForCUDATest(
		layers, hidden, heads, inter, 256, 512, 2,
		3, 32, true, []int{2, 5}, "cls", batch, tokens,
	)
	mod := &eosartifact.Module{
		Metadata: map[string]any{"pretrained_bert_package_weight_set_generation": "bench_6l_dflash"},
	}
	exec := &executor{device: rt, module: mod}
	outType := eosartifact.ValueType{
		Kind:   eosartifact.ValueTensor,
		Tensor: &eosartifact.TensorType{DType: "f32", Shape: []string{"B", "384"}},
	}

	if _, _, err := exec.dispatchStep(ctx, step, outType, inputs); err != nil {
		t.Fatalf("warmup: %v", err)
	}
	const iters = 3
	t0 := time.Now()
	for i := 0; i < iters; i++ {
		if _, _, err := exec.dispatchStep(ctx, step, outType, inputs); err != nil {
			t.Fatalf("cuda iter %d: %v", i, err)
		}
	}
	cudaMS := float64(time.Since(t0).Microseconds()) / (1000.0 * float64(iters))

	layerEnd := 8 + layers*20
	t1 := time.Now()
	if _, err := backend.BERTEmbedderReferenceWithOptions(
		inputs[0], inputs[1], inputs[2],
		inputs[3], inputs[4], inputs[5], inputs[6], inputs[7],
		inputs[8:layerEnd],
		layers, heads, 1e-12, "gelu", "cls",
		backend.BERTEmbedderDFlashOptions{
			ConvKernelSize:    3,
			ConvGroupSize:     32,
			ConvBidirectional: true,
			TapLayerIDs:       []int{2, 5},
			TapWeights:        inputs[layerEnd:],
		},
		outType,
	); err != nil {
		t.Fatalf("host: %v", err)
	}
	hostMS := float64(time.Since(t1).Microseconds()) / 1000.0
	t.Logf("6L-384d DFlash2 (B=%d, T=%d): CUDA=%.2fms vs Host=%.2fms (speedup=%.1fx)", batch, tokens, cudaMS, hostMS, hostMS/cudaMS)
}
