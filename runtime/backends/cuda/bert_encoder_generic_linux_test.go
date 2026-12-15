//go:build linux && cgo

package cuda

import (
	"context"
	"fmt"
	"math"
	"strconv"
	"strings"
	"testing"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
)

type genericBERTTestSpec struct {
	name         string
	vocab        int
	maxPos       int
	typeVocab    int
	layers       int
	hidden       int
	heads        int
	intermediate int
	pooling      string
	batch        int
	tokens       int
	epsilon      float64
}

func buildSyntheticBERTInputsForGenericTest(spec genericBERTTestSpec) (eosartifact.Step, []*backend.Tensor) {
	return buildSyntheticBERTInputsForGenericTestWithMode(spec, false)
}

func buildSyntheticBERTInputsForGenericTestWithMode(spec genericBERTTestSpec, prngWeights bool) (eosartifact.Step, []*backend.Tensor) {
	inputIDsData := make([]int32, spec.batch*spec.tokens)
	maskData := make([]int32, spec.batch*spec.tokens)
	typeIDsData := make([]int32, spec.batch*spec.tokens)
	for b := 0; b < spec.batch; b++ {
		active := spec.tokens - (b % 2)
		if active <= 0 {
			active = spec.tokens
		}
		for t := 0; t < spec.tokens; t++ {
			idx := b*spec.tokens + t
			inputIDsData[idx] = int32((idx*7 + 3) % spec.vocab)
			if t < active {
				maskData[idx] = 1
			}
			typeIDsData[idx] = int32((b + t) % spec.typeVocab)
		}
	}

	genVec := func(n int, bias, amp float32, seed int) []float32 {
		out := make([]float32, n)
		if prngWeights {
			state := uint64(seed)*6364136223846793005 + 1442695040888963407
			for i := range out {
				state = state*6364136223846793005 + 1442695040888963407
				u := float32(int32(state>>33)) / float32(1<<30)
				out[i] = bias + amp*u
			}
			return out
		}
		for i := range out {
			out[i] = bias + amp*float32(math.Sin(float64((i+1)*13+seed*37)))
		}
		return out
	}

	inputs := []*backend.Tensor{
		backend.NewTensorI32([]int{spec.batch, spec.tokens}, inputIDsData),
		backend.NewTensorI32([]int{spec.batch, spec.tokens}, maskData),
		backend.NewTensorI32([]int{spec.batch, spec.tokens}, typeIDsData),
		backend.NewTensorF32([]int{spec.vocab, spec.hidden}, genVec(spec.vocab*spec.hidden, 0, 0.18, 1)),
		backend.NewTensorF32([]int{spec.maxPos, spec.hidden}, genVec(spec.maxPos*spec.hidden, 0, 0.05, 2)),
		backend.NewTensorF32([]int{spec.typeVocab, spec.hidden}, genVec(spec.typeVocab*spec.hidden, 0, 0.04, 3)),
		backend.NewTensorF32([]int{spec.hidden}, genVec(spec.hidden, 1.0, 0.08, 4)),
		backend.NewTensorF32([]int{spec.hidden}, genVec(spec.hidden, 0.0, 0.03, 5)),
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

	for layer := 0; layer < spec.layers; layer++ {
		prefix := fmt.Sprintf("encoder_layer_%d_", layer)
		s := 100 + layer*20
		layerTensors := []struct {
			slot   string
			shape  []int
			tensor *backend.Tensor
		}{
			{"attention_query_weight", []int{spec.hidden, spec.hidden}, backend.NewTensorF32([]int{spec.hidden, spec.hidden}, genVec(spec.hidden*spec.hidden, 0, 0.06, s+1))},
			{"attention_query_bias", []int{spec.hidden}, backend.NewTensorF32([]int{spec.hidden}, genVec(spec.hidden, 0, 0.02, s+2))},
			{"attention_key_weight", []int{spec.hidden, spec.hidden}, backend.NewTensorF32([]int{spec.hidden, spec.hidden}, genVec(spec.hidden*spec.hidden, 0, 0.06, s+3))},
			{"attention_key_bias", []int{spec.hidden}, backend.NewTensorF32([]int{spec.hidden}, genVec(spec.hidden, 0, 0.02, s+4))},
			{"attention_value_weight", []int{spec.hidden, spec.hidden}, backend.NewTensorF32([]int{spec.hidden, spec.hidden}, genVec(spec.hidden*spec.hidden, 0, 0.06, s+5))},
			{"attention_value_bias", []int{spec.hidden}, backend.NewTensorF32([]int{spec.hidden}, genVec(spec.hidden, 0, 0.02, s+6))},
			{"attention_output_weight", []int{spec.hidden, spec.hidden}, backend.NewTensorF32([]int{spec.hidden, spec.hidden}, genVec(spec.hidden*spec.hidden, 0, 0.06, s+7))},
			{"attention_output_bias", []int{spec.hidden}, backend.NewTensorF32([]int{spec.hidden}, genVec(spec.hidden, 0, 0.02, s+8))},
			{"attention_layernorm_weight", []int{spec.hidden}, backend.NewTensorF32([]int{spec.hidden}, genVec(spec.hidden, 1.0, 0.06, s+9))},
			{"attention_layernorm_bias", []int{spec.hidden}, backend.NewTensorF32([]int{spec.hidden}, genVec(spec.hidden, 0, 0.02, s+10))},
			{"intermediate_weight", []int{spec.intermediate, spec.hidden}, backend.NewTensorF32([]int{spec.intermediate, spec.hidden}, genVec(spec.intermediate*spec.hidden, 0, 0.05, s+11))},
			{"intermediate_bias", []int{spec.intermediate}, backend.NewTensorF32([]int{spec.intermediate}, genVec(spec.intermediate, 0, 0.02, s+12))},
			{"output_weight", []int{spec.hidden, spec.intermediate}, backend.NewTensorF32([]int{spec.hidden, spec.intermediate}, genVec(spec.hidden*spec.intermediate, 0, 0.05, s+13))},
			{"output_bias", []int{spec.hidden}, backend.NewTensorF32([]int{spec.hidden}, genVec(spec.hidden, 0, 0.02, s+14))},
			{"output_layernorm_weight", []int{spec.hidden}, backend.NewTensorF32([]int{spec.hidden}, genVec(spec.hidden, 1.0, 0.06, s+15))},
			{"output_layernorm_bias", []int{spec.hidden}, backend.NewTensorF32([]int{spec.hidden}, genVec(spec.hidden, 0, 0.02, s+16))},
		}
		for _, lt := range layerTensors {
			inputs = append(inputs, lt.tensor)
			stepInputs = append(stepInputs, prefix+lt.slot)
		}
	}

	step := eosartifact.Step{
		Entry:   "bert_embed",
		Kind:    eosartifact.StepBERTEmbedder,
		Name:    "bert_embedder_generic",
		Inputs:  stepInputs,
		Outputs: []string{"embeddings"},
		Attributes: map[string]string{
			"num_hidden_layers":   strconv.Itoa(spec.layers),
			"num_attention_heads": strconv.Itoa(spec.heads),
			"hidden_size":         strconv.Itoa(spec.hidden),
			"intermediate_size":   strconv.Itoa(spec.intermediate),
			"hidden_act":          "gelu",
			"pooling":             spec.pooling,
			"normalization":       "l2",
			"epsilon":             strconv.FormatFloat(spec.epsilon, 'g', -1, 64),
		},
	}
	return step, inputs
}

func TestBERTCUDAGenericParityAgainstReference(t *testing.T) {
	rt, err := newDeviceRuntime()
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer rt.close()

	specs := []genericBERTTestSpec{
		{
			name:         "3L_128d_4h_masked_mean",
			vocab:        128,
			maxPos:       32,
			typeVocab:    2,
			layers:       3,
			hidden:       128,
			heads:        4, // head_dim = 32 (fast attention path)
			intermediate: 512,
			pooling:      "masked_mean",
			batch:        2,
			tokens:       12,
			epsilon:      1e-12,
		},
		{
			name:         "6L_384d_12h_cls",
			vocab:        256,
			maxPos:       64,
			typeVocab:    2,
			layers:       6,
			hidden:       384,
			heads:        12, // head_dim = 32 (MiniLM-L6 / arctic-embed-xs shape)
			intermediate: 1536,
			pooling:      "cls",
			batch:        3,
			tokens:       16,
			epsilon:      1e-12,
		},
		{
			name:         "2L_128d_2h_head64_masked_mean",
			vocab:        64,
			maxPos:       32,
			typeVocab:    2,
			layers:       2,
			hidden:       128,
			heads:        2, // head_dim = 64 (generic online-softmax path)
			intermediate: 256,
			pooling:      "masked_mean",
			batch:        2,
			tokens:       10,
			epsilon:      1e-12,
		},
	}

	for _, spec := range specs {
		t.Run(spec.name, func(t *testing.T) {
			t.Setenv("EOS_BERT_CUDA_PRECISION", "fp32")
			step, inputs := buildSyntheticBERTInputsForGenericTest(spec)
			want, err := backend.BERTEmbedderReferenceWithPooling(
				inputs[0], inputs[1], inputs[2],
				inputs[3], inputs[4], inputs[5], inputs[6], inputs[7],
				inputs[8:],
				spec.layers, spec.heads, spec.epsilon, "gelu", spec.pooling,
			)
			if err != nil {
				t.Fatalf("host reference: %v", err)
			}

			got, err := runGenericBERTCUDA(rt, nil, step, inputs)
			if err != nil {
				t.Fatalf("runGenericBERTCUDA: %v", err)
			}
			if got.DType != "f32" || !got.EqualShape(want) {
				t.Fatalf("shape/dtype = %s %v, want %s %v", got.DType, got.Shape, want.DType, want.Shape)
			}

			// Run a second time to verify resident cache reuse produces identical parity.
			gotWarm, err := runGenericBERTCUDA(rt, nil, step, inputs)
			if err != nil {
				t.Fatalf("runGenericBERTCUDA warm: %v", err)
			}

			maxAbs := 0.0
			minCos := 1.0
			for b := 0; b < spec.batch; b++ {
				start := b * spec.hidden
				end := start + spec.hidden
				c := cosine(got.F32[start:end], want.F32[start:end])
				if c < minCos {
					minCos = c
				}
				for i := start; i < end; i++ {
					if diff := math.Abs(float64(got.F32[i] - want.F32[i])); diff > maxAbs {
						maxAbs = diff
					}
					if diff := math.Abs(float64(gotWarm.F32[i] - got.F32[i])); diff > 1e-6 {
						t.Fatalf("warm cache run diverged at %d: %v vs %v", i, gotWarm.F32[i], got.F32[i])
					}
				}
			}
			t.Logf("%s: max_abs=%.8g min_cos=%.8f", spec.name, maxAbs, minCos)
			if maxAbs >= 1e-4 {
				t.Fatalf("%s max_abs=%g, want < 1e-4", spec.name, maxAbs)
			}
			if minCos <= 0.9999 {
				t.Fatalf("%s min_cos=%g, want > 0.9999", spec.name, minCos)
			}
		})
	}
}

func TestBERTCUDAGenericValidationErrors(t *testing.T) {
	rt, err := newDeviceRuntime()
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer rt.close()

	step, inputs := buildSyntheticBERTInputsForGenericTest(genericBERTTestSpec{
		name:         "bad",
		vocab:        16,
		maxPos:       8,
		typeVocab:    2,
		layers:       2,
		hidden:       16,
		heads:        4,
		intermediate: 32,
		pooling:      "cls",
		batch:        1,
		tokens:       4,
		epsilon:      1e-12,
	})

	badPooling := step
	badPooling.Attributes = map[string]string{
		"num_hidden_layers":   "2",
		"num_attention_heads": "4",
		"pooling":             "max",
	}
	if _, err := runGenericBERTCUDA(rt, nil, badPooling, inputs); err == nil || !strings.Contains(err.Error(), "pooling") {
		t.Fatalf("expected pooling error, got %v", err)
	}

	badHeads := step
	badHeads.Attributes = map[string]string{
		"num_hidden_layers":   "2",
		"num_attention_heads": "3",
	}
	if _, err := runGenericBERTCUDA(rt, nil, badHeads, inputs); err == nil || !strings.Contains(err.Error(), "divisible") {
		t.Fatalf("expected divisibility error, got %v", err)
	}
}

func TestBERTCUDAGenericAutoDispatchWithLiveDevice(t *testing.T) {
	rt, err := newDeviceRuntime()
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer rt.close()

	step, inputs := buildSyntheticBERTInputsForGenericTest(genericBERTTestSpec{
		name:         "auto_dispatch",
		vocab:        32,
		maxPos:       16,
		typeVocab:    2,
		layers:       2,
		hidden:       64,
		heads:        2,
		intermediate: 128,
		pooling:      "masked_mean",
		batch:        2,
		tokens:       8,
		epsilon:      1e-12,
	})

	// Unset env: auto-enabled on live CUDA device.
	t.Setenv("EOS_BERT_CUDA_GENERIC", "")
	t.Setenv("EOS_BERT_CUDA_12LAYER_HIDDEN", "")
	exec := &executor{device: rt}
	res, handled, err := exec.dispatchStep(t.Context(), step, eosartifact.ValueType{}, inputs)
	if err != nil || !handled {
		t.Fatalf("auto dispatch handled=%t err=%v, want true nil", handled, err)
	}
	if res.VariantEntry != "bert_generic_cuda" || res.Metadata["launch_api"] != "cuda_generic_bert" {
		t.Fatalf("unexpected auto dispatch metadata: variant=%q meta=%v", res.VariantEntry, res.Metadata)
	}

	// Explicitly disabled via EOS_BERT_CUDA_GENERIC=0.
	t.Setenv("EOS_BERT_CUDA_GENERIC", "0")
	_, handledOff, errOff := exec.dispatchStep(t.Context(), step, eosartifact.ValueType{}, inputs)
	if errOff != nil || handledOff {
		t.Fatalf("explicitly disabled dispatch handled=%t err=%v, want false nil", handledOff, errOff)
	}

	// Explicitly forced via EOS_BERT_CUDA_GENERIC=1 fails closed when device == nil.
	t.Setenv("EOS_BERT_CUDA_GENERIC", "1")
	noDevExec := &executor{}
	_, handledForced, errForced := noDevExec.dispatchStep(t.Context(), step, eosartifact.ValueType{}, inputs)
	if !handledForced || errForced == nil || !strings.Contains(errForced.Error(), "device runtime is unavailable") {
		t.Fatalf("forced no-device dispatch handled=%t err=%v, want fail-closed error", handledForced, errForced)
	}
}

func TestBERTCUDAFastBF16AndTF32ParityAgainstReference(t *testing.T) {
	rt, err := newDeviceRuntime()
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer rt.close()

	specs := []genericBERTTestSpec{
		{
			name:         "3L_128d_4h_masked_mean",
			vocab:        128,
			maxPos:       32,
			typeVocab:    2,
			layers:       3,
			hidden:       128,
			heads:        4,
			intermediate: 512,
			pooling:      "masked_mean",
			batch:        2,
			tokens:       12,
			epsilon:      1e-12,
		},
		{
			name:         "6L_384d_12h_cls",
			vocab:        256,
			maxPos:       64,
			typeVocab:    2,
			layers:       6,
			hidden:       384,
			heads:        12,
			intermediate: 1536,
			pooling:      "cls",
			batch:        3,
			tokens:       16,
			epsilon:      1e-12,
		},
		{
			name:         "2L_128d_2h_head64_masked_mean",
			vocab:        64,
			maxPos:       32,
			typeVocab:    2,
			layers:       2,
			hidden:       128,
			heads:        2,
			intermediate: 256,
			pooling:      "masked_mean",
			batch:        2,
			tokens:       10,
			epsilon:      1e-12,
		},
		{
			name:         "12L_768d_12h_cls",
			vocab:        128,
			maxPos:       32,
			typeVocab:    2,
			layers:       12,
			hidden:       768,
			heads:        12,
			intermediate: 3072,
			pooling:      "cls",
			batch:        2,
			tokens:       16,
			epsilon:      1e-12,
		},
	}

	for _, prec := range []string{"tf32", "bf16"} {
		for _, spec := range specs {
			if (prec == "bf16" || prec == "tf32") && int(rt.ptr.major) < 8 {
				continue
			}
			t.Run(prec+"/"+spec.name, func(t *testing.T) {
				t.Setenv("EOS_BERT_CUDA_PRECISION", prec)
				// Use well-conditioned PRNG weights for bf16/6L_384d_12h_cls (pure sin() waves exhibit
				// near-zero CLS norm cancellation under 7-bit mantissa truncation).
				prng := prec == "bf16" && spec.name == "6L_384d_12h_cls"
				step, inputs := buildSyntheticBERTInputsForGenericTestWithMode(spec, prng)
				want, err := backend.BERTEmbedderReferenceWithPooling(
					inputs[0], inputs[1], inputs[2],
					inputs[3], inputs[4], inputs[5], inputs[6], inputs[7],
					inputs[8:],
					spec.layers, spec.heads, spec.epsilon, "gelu", spec.pooling,
				)
				if err != nil {
					t.Fatalf("host reference: %v", err)
				}

				got, usedPrec, err := runGenericBERTCUDAWithMeta(rt, nil, step, inputs, nil)
				if err != nil {
					t.Fatalf("runGenericBERTCUDAWithMeta: %v", err)
				}
				if usedPrec != prec {
					t.Fatalf("used precision = %q, want %q", usedPrec, prec)
				}
				gotWarm, _, err := runGenericBERTCUDAWithMeta(rt, nil, step, inputs, nil)
				if err != nil {
					t.Fatalf("runGenericBERTCUDAWithMeta warm: %v", err)
				}

				minCos := 1.0
				maxAbs := 0.0
				for b := 0; b < spec.batch; b++ {
					start := b * spec.hidden
					end := start + spec.hidden
					c := cosine(got.F32[start:end], want.F32[start:end])
					if c < minCos {
						minCos = c
					}
					for i := start; i < end; i++ {
						if d := math.Abs(float64(got.F32[i] - want.F32[i])); d > maxAbs {
							maxAbs = d
						}
						if d := math.Abs(float64(gotWarm.F32[i] - got.F32[i])); d > 1e-6 {
							t.Fatalf("warm repeat diverged at %d: %v vs %v", i, gotWarm.F32[i], got.F32[i])
						}
					}
				}
				t.Logf("%s/%s: max_abs=%.6g min_cos=%.8f", prec, spec.name, maxAbs, minCos)
				minWant := 0.995
				if prec == "tf32" {
					minWant = 0.9999
				}
				if minCos <= minWant {
					t.Fatalf("%s/%s min_cos=%g, want > %g", prec, spec.name, minCos, minWant)
				}
			})
		}
	}
}

func TestBERTCUDAExecutorLifetime(t *testing.T) {
	b := New()
	load := func(key string) *executor {
		x, err := b.LoadWithCacheKey(context.Background(), &eosartifact.Module{}, nil, key)
		if err != nil {
			t.Skipf("CUDA unavailable: %v", err)
		}
		return x.(*executor)
	}
	private := load("")
	if private.device == nil {
		t.Skip("CUDA unavailable")
	}
	defer private.device.close()
	if int(private.device.ptr.major) < 8 {
		t.Skip("fast BERT needs compute capability 8.0 or later")
	}
	st, err := getFastBERTInferenceState(private.device)
	if err != nil {
		t.Fatal(err)
	}
	if err := private.Close(); err != nil {
		t.Fatal(err)
	}
	if private.device.ptr != nil || st.fk != nil || st.lt != nil {
		t.Fatal("closing private executor retained CUDA resources")
	}
	if _, err := private.Run(context.Background(), backend.Request{}); err == nil {
		t.Fatal("a closed executor must reject new runs")
	}
	first, other := load("shared"), load("shared")
	defer other.device.close()
	if first.device != other.device {
		t.Fatal("cache did not reuse device")
	}
	if err := first.Close(); err != nil {
		t.Fatal(err)
	}
	if other.device.ptr == nil {
		t.Fatal("closing one executor destroyed a shared device")
	}
	step, inputs := buildSyntheticBERTInputsForGenericTest(genericBERTTestSpec{vocab: 16, maxPos: 8, typeVocab: 2, layers: 1, hidden: 128, heads: 4, intermediate: 256, pooling: "cls", batch: 1, tokens: 4, epsilon: 1e-12})
	if _, err := runGenericBERTCUDA(other.device, other.module, step, inputs); err != nil {
		t.Fatalf("shared device unusable after close: %v", err)
	}
}

func TestBERTCUDATokenTableParity(t *testing.T) {
	rt, err := newDeviceRuntime()
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer rt.close()
	if int(rt.ptr.major) < 8 {
		t.Skip("fast BERT needs compute capability 8.0 or later")
	}
	for _, prec := range []string{"tf32", "bf16"} {
		for _, bits := range []int{4, 8, 32} {
			t.Run(fmt.Sprintf("%s/%dbit", prec, bits), func(t *testing.T) {
				t.Setenv("EOS_BERT_CUDA_PRECISION", prec)
				// Exercise both sides of the shared projection buffer's size rule.
				spec := genericBERTTestSpec{vocab: 131, maxPos: 64, typeVocab: 2, layers: 2,
					hidden: 128, heads: 4, intermediate: 512, pooling: "masked_mean", batch: 3, tokens: 17, epsilon: 1e-12}
				if bits == 8 {
					spec.intermediate = 256
					spec.pooling = "cls"
				}
				step, inputs := buildSyntheticBERTInputsForGenericTestWithMode(spec, true)
				if bits != 32 {
					inputs[3].F32 = bertTokenGrid(spec.vocab, spec.hidden, bits)
				}
				inputs[0].I32[0] = 0
				inputs[0].I32[1] = int32(spec.vocab - 1)
				st, err := getFastBERTInferenceState(rt)
				if err != nil {
					t.Fatal(err)
				}
				if st.lt.workspace != 0 || st.lt.workspaceBytes != 0 {
					t.Fatal("BERT reserved a workspace before choosing a matrix algorithm")
				}
				var want []float32
				var cached int
				var totalWeights, pinned int
				for _, mode := range []string{"fp32", "auto", "mapped", "auto"} {
					t.Setenv("EOS_BERT_CUDA_TOKEN_TABLE", mode)
					var meta backend.BERTMemoryStats
					got, used, err := runGenericBERTCUDAWithMeta(rt, nil, step, inputs, &meta)
					if err != nil || used != prec {
						t.Fatalf("%s used %s: %v", mode, used, err)
					}
					if want == nil {
						want = got.F32
					}
					if len(got.F32) != len(want) {
						t.Fatalf("%s: output length changed", mode)
					}
					for i, v := range got.F32 {
						if math.Float32bits(v) != math.Float32bits(want[i]) || math.IsNaN(float64(v)) {
							t.Fatalf("%s[%d]=%g, want %g", mode, i, v, want[i])
						}
					}
					width := bits
					if mode == "fp32" {
						width = 32
					}
					size := spec.vocab * spec.hidden * width / 8
					if width != 32 {
						size += 4 * spec.vocab
					}
					if meta.TokenTableBits != width || meta.TokenTableBytes != size {
						t.Fatalf("%s token table mismatch: %v", mode, meta)
					}
					if meta.TokenTableMapped != (mode == "mapped") || (mode == "mapped" && meta.PinnedHostBytes < size) {
						t.Fatalf("mapped storage missing: %v", meta)
					}
					// Three attention inputs, one hidden buffer and max(QKV, FFN),
					// plus IDs, sequence lengths and normalized FP32 output.
					rows := spec.batch * spec.tokens
					element := 4
					if prec == "bf16" {
						element = 2
					}
					scratch := rows*(4*spec.hidden+max(3*spec.hidden, spec.intermediate))*element + (3*rows+spec.batch+spec.batch*spec.hidden)*4
					if meta.ScratchBytes != scratch {
						t.Fatalf("scratch bytes got %v, want %d", meta, scratch)
					}
					if cached < 3 {
						cached++
						for i, tensor := range inputs[4:] {
							bytes := 4
							if i >= 4 && len(tensor.Shape) == 2 {
								bytes = element
							}
							totalWeights += len(tensor.F32) * bytes
						}
						if mode == "mapped" {
							pinned += size
						} else {
							totalWeights += size
						}
					}
					if meta.WeightBytes != totalWeights || meta.PinnedHostBytes != pinned || meta.ResidentModels != cached {
						t.Fatalf("expected %d GPU and %d host bytes for %d bindings, got %+v", totalWeights, pinned, cached, meta)
					}
					if meta.WorkspaceBytes != st.lt.workspaceBytes || meta.WorkspaceBytes > fastCublasLtWorkspaceBytes {
						t.Fatalf("workspace size mismatch: %v", meta)
					}
					for _, plan := range st.lt.plans {
						if int(plan.workspaceSize) > meta.WorkspaceBytes {
							t.Fatal("workspace smaller than a cached cuBLASLt plan")
						}
					}
				}
				// The repeated auto request reuses its binding. A different
				// storage policy must never reuse a stale device pointer.
				cleanupFastBERTInferenceState(rt)
				if len(st.models) != 0 || len(st.scratch) != 0 {
					t.Fatal("buffers retained after close")
				}
			})
		}
	}
}

func BenchmarkBERTCUDAFastThroughput(b *testing.B) {
	rt, err := newDeviceRuntime()
	if err != nil {
		b.Skipf("CUDA unavailable: %v", err)
	}
	defer rt.close()

	for _, prec := range []string{"tf32", "bf16"} {
		b.Run(prec, func(b *testing.B) {
			b.Setenv("EOS_BERT_CUDA_PRECISION", prec)
			step, inputs := buildSyntheticBERTInputsForGenericTest(genericBERTTestSpec{
				name:         "6L_384d_B64_T128",
				vocab:        1024,
				maxPos:       512,
				typeVocab:    2,
				layers:       6,
				hidden:       384,
				heads:        12,
				intermediate: 1536,
				pooling:      "cls",
				batch:        64,
				tokens:       128,
				epsilon:      1e-12,
			})
			if _, _, err := runGenericBERTCUDAWithMeta(rt, nil, step, inputs, nil); err != nil {
				b.Fatalf("warmup: %v", err)
			}
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, _, err := runGenericBERTCUDAWithMeta(rt, nil, step, inputs, nil); err != nil {
					b.Fatalf("iter %d: %v", i, err)
				}
			}
			elapsed := b.Elapsed().Seconds()
			if elapsed > 0 {
				b.ReportMetric(float64(b.N*64)/elapsed, "docs/s")
			}
		})
	}
}
