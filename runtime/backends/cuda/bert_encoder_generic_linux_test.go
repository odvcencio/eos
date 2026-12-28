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
	"m31labs.dev/eos/compiler"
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

func TestKudaBERTMaskedMean(t *testing.T) {
	rt, err := newDeviceRuntime()
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer rt.close()
	if int(rt.ptr.major) < 8 {
		t.Skip("fast BERT needs compute capability 8.0 or later")
	}
	t.Setenv("EOS_KUDA", "all")
	for _, pooling := range []string{"masked_mean", "cls"} {
		spec := genericBERTTestSpec{vocab: 131, maxPos: 24, typeVocab: 2, layers: 1, hidden: 128, heads: 4, intermediate: 256, pooling: pooling, batch: 3, tokens: 17, epsilon: 1e-12}
		step, inputs := buildSyntheticBERTInputsForGenericTest(spec)
		for _, prec := range []string{"tf32", "bf16", "fp32"} {
			t.Setenv("EOS_BERT_CUDA_PRECISION", prec)
			for range 2 {
				var meta backend.BERTMemoryStats
				_, used, err := runGenericBERTCUDAWithMeta(rt, nil, step, inputs, &meta)
				if err != nil || used != prec {
					t.Fatalf("%s %s used %s: %v", pooling, prec, used, err)
				}
				if meta.KudaMaskedMean != (prec != "bf16" && pooling == "masked_mean") {
					t.Fatalf("%s %s Kuda pooling %t", pooling, prec, meta.KudaMaskedMean)
				}
			}
		}
	}
	// This private runtime exercised both the fast path and the FP32
	// kernel cache. Neither cache may keep it alive after Close.
	rt.close()
	bertGenericCacheMu.Lock()
	_, kernels := bertGenericKernelCache[rt]
	_, bindings := bertGenericBindingCache[rt]
	bertGenericCacheMu.Unlock()
	if kernels || bindings {
		t.Fatal("generic BERT retained a closed runtime")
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

func TestBERTCUDAFastGraphParityAndBench(t *testing.T) {
	rt, err := newDeviceRuntime()
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer rt.close()
	if int(rt.ptr.major) < 8 {
		t.Skip("fast BERT needs compute capability 8.0 or later")
	}

	// 1. Parity: bit-exact (max_abs == 0.0) across capture, replay with fresh inputs, and kill-switch.
	for _, prec := range []string{"tf32", "bf16"} {
		t.Run("parity/"+prec, func(t *testing.T) {
			cleanupFastBERTInferenceState(rt)
			defer cleanupFastBERTInferenceState(rt)
			t.Setenv("EOS_BERT_CUDA_PRECISION", prec)

			spec := genericBERTTestSpec{
				name:         "6L_384d_12h",
				vocab:        1024,
				maxPos:       512,
				typeVocab:    2,
				layers:       6,
				hidden:       384,
				heads:        12,
				intermediate: 1536,
				pooling:      "masked_mean",
				batch:        4,
				tokens:       128,
				epsilon:      1e-12,
			}
			step, inputsA := buildSyntheticBERTInputsForGenericTestWithMode(spec, true)
			// Build second distinct input batch (different token IDs and right-padded mask).
			inputsB := make([]*backend.Tensor, len(inputsA))
			copy(inputsB, inputsA)
			idsB := make([]int32, spec.batch*spec.tokens)
			maskB := make([]int32, spec.batch*spec.tokens)
			typeB := make([]int32, spec.batch*spec.tokens)
			for b := 0; b < spec.batch; b++ {
				active := spec.tokens - b*7
				if active < 16 {
					active = 16
				}
				for tok := 0; tok < spec.tokens; tok++ {
					idx := b*spec.tokens + tok
					idsB[idx] = int32((idx*13 + 17) % spec.vocab)
					if tok < active {
						maskB[idx] = 1
					}
					typeB[idx] = int32((b + tok + 1) % spec.typeVocab)
				}
			}
			inputsB[0] = backend.NewTensorI32([]int{spec.batch, spec.tokens}, idsB)
			inputsB[1] = backend.NewTensorI32([]int{spec.batch, spec.tokens}, maskB)
			inputsB[2] = backend.NewTensorI32([]int{spec.batch, spec.tokens}, typeB)

			// Eager reference runs (kill-switch on).
			t.Setenv("EOS_CUDA_BERT_NO_GRAPH", "1")
			refA, used, err := runGenericBERTCUDAWithMeta(rt, nil, step, inputsA, nil)
			if err != nil || used != prec {
				t.Fatalf("eager A (%s): used=%s err=%v", prec, used, err)
			}
			refB, _, err := runGenericBERTCUDAWithMeta(rt, nil, step, inputsB, nil)
			if err != nil {
				t.Fatalf("eager B (%s): %v", prec, err)
			}
			st, err := getFastBERTInferenceState(rt)
			if err != nil {
				t.Fatal(err)
			}
			if len(st.graphs) != 0 {
				t.Fatalf("kill-switch EOS_CUDA_BERT_NO_GRAPH=1 captured %d graphs", len(st.graphs))
			}

			// Graph-enabled runs: capture on A, replay on B, replay on A again.
			t.Setenv("EOS_CUDA_BERT_NO_GRAPH", "0")
			gotACap, _, err := runGenericBERTCUDAWithMeta(rt, nil, step, inputsA, nil)
			if err != nil {
				t.Fatalf("graph capture A (%s): %v", prec, err)
			}
			if len(st.graphs) != 1 {
				t.Fatalf("expected 1 captured graph after A, got %d", len(st.graphs))
			}
			gotBReplay, _, err := runGenericBERTCUDAWithMeta(rt, nil, step, inputsB, nil)
			if err != nil {
				t.Fatalf("graph replay B (%s): %v", prec, err)
			}
			gotAReplay, _, err := runGenericBERTCUDAWithMeta(rt, nil, step, inputsA, nil)
			if err != nil {
				t.Fatalf("graph replay A (%s): %v", prec, err)
			}

			for _, pair := range []struct {
				label    string
				ref, got []float32
			}{
				{"captureA", refA.F32, gotACap.F32},
				{"replayB", refB.F32, gotBReplay.F32},
				{"replayA", refA.F32, gotAReplay.F32},
			} {
				maxAbs := 0.0
				for i := range pair.ref {
					d := math.Abs(float64(pair.got[i] - pair.ref[i]))
					if d > maxAbs {
						maxAbs = d
					}
					if math.Float32bits(pair.got[i]) != math.Float32bits(pair.ref[i]) {
						t.Fatalf("%s/%s[%d]: graph=%g (%08x) != eager=%g (%08x)",
							prec, pair.label, i, pair.got[i], math.Float32bits(pair.got[i]), pair.ref[i], math.Float32bits(pair.ref[i]))
					}
				}
				t.Logf("BERT graph parity %s/%s: max_abs=%.1f (bit-exact)", prec, pair.label, maxAbs)
			}

			// Verify LRU cap of 8 graphs across distinct seqLen buckets.
			for s := 1; s <= fastBERTMaxGraphs+3; s++ {
				maskL := make([]int32, spec.batch*spec.tokens)
				active := 8 + s
				for b := 0; b < spec.batch; b++ {
					for tok := 0; tok < active; tok++ {
						maskL[b*spec.tokens+tok] = 1
					}
				}
				inputsL := make([]*backend.Tensor, len(inputsA))
				copy(inputsL, inputsA)
				inputsL[1] = backend.NewTensorI32([]int{spec.batch, spec.tokens}, maskL)
				if _, _, err := runGenericBERTCUDAWithMeta(rt, nil, step, inputsL, nil); err != nil {
					t.Fatalf("LRU bucket %d: %v", s, err)
				}
				if len(st.graphs) > fastBERTMaxGraphs {
					t.Fatalf("graph cache exceeded cap: got %d > %d", len(st.graphs), fastBERTMaxGraphs)
				}
			}
			t.Logf("BERT graph LRU cap verified: %d/%d entries", len(st.graphs), fastBERTMaxGraphs)
		})
	}

	// 2. Benchmark RTX 5070 Ti latency: eager vs CUDA Graph for (B=1,S=128), (B=1,S=512), (B=16,S=128).
	for _, prec := range []string{"tf32", "bf16"} {
		for _, tc := range []struct{ batch, tokens int }{{1, 128}, {1, 512}, {16, 128}} {
			t.Run(fmt.Sprintf("bench/%s_B%d_S%d", prec, tc.batch, tc.tokens), func(t *testing.T) {
				cleanupFastBERTInferenceState(rt)
				defer cleanupFastBERTInferenceState(rt)
				t.Setenv("EOS_BERT_CUDA_PRECISION", prec)

				spec := genericBERTTestSpec{
					name:         fmt.Sprintf("6L_384d_B%d_S%d", tc.batch, tc.tokens),
					vocab:        1024,
					maxPos:       512,
					typeVocab:    2,
					layers:       6,
					hidden:       384,
					heads:        12,
					intermediate: 1536,
					pooling:      "cls",
					batch:        tc.batch,
					tokens:       tc.tokens,
					epsilon:      1e-12,
				}
				step, inputs := buildSyntheticBERTInputsForGenericTestWithMode(spec, true)

				timeMode := func(noGraph string, iters int) float64 {
					t.Setenv("EOS_CUDA_BERT_NO_GRAPH", noGraph)
					for i := 0; i < 20; i++ {
						if _, _, err := runGenericBERTCUDAWithMeta(rt, nil, step, inputs, nil); err != nil {
							t.Fatalf("warmup noGraph=%s: %v", noGraph, err)
						}
					}
					t0 := time.Now()
					for i := 0; i < iters; i++ {
						if _, _, err := runGenericBERTCUDAWithMeta(rt, nil, step, inputs, nil); err != nil {
							t.Fatalf("iter %d noGraph=%s: %v", i, noGraph, err)
						}
					}
					return float64(time.Since(t0).Nanoseconds()) / float64(iters) / 1e6
				}

				iters := 200
				if tc.batch >= 16 {
					iters = 100
				}
				var eagerSamples, graphSamples []float64
				for r := 0; r < 3; r++ {
					eagerSamples = append(eagerSamples, timeMode("1", iters))
					graphSamples = append(graphSamples, timeMode("0", iters))
				}
				bestOf := func(xs []float64) float64 {
					best := xs[0]
					for _, x := range xs[1:] {
						if x < best {
							best = x
						}
					}
					return best
				}
				eagerMS := bestOf(eagerSamples)
				graphMS := bestOf(graphSamples)
				t.Logf("BERT Fast %s B=%d S=%d: eager=%.4f ms | graph=%.4f ms | speedup=%.2fx",
					prec, tc.batch, tc.tokens, eagerMS, graphMS, eagerMS/graphMS)
			})
		}
	}
}

func TestCompilerWarpPerRowCUDAParityAndBench(t *testing.T) {
	rt, err := newDeviceRuntime()
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer rt.close()

	src := []byte(`
kernel k_norm(x: f32[T, D]) -> f32[T, D] {
    return normalize(x)
}
kernel k_rms(x: f32[T, D]) -> f32[T, D] {
    return rmsnorm(x)
}
kernel k_ln(x: f32[T, D]) -> f32[T, D] {
    return layernorm(x)
}
kernel k_sm(x: f32[T, D]) -> f32[T, D] {
    return softmax(x)
}
kernel k_rope(x: f32[T, D]) -> f32[T, D] {
    return rope(x)
}
kernel k_dot(q: f32[D], d: f32[N, D]) -> f32[N] {
    return dot(q, d)
}
kernel k_cos(q: f32[D], d: f32[N, D]) -> f32[N] {
    return cosine(q, d)
}
kernel k_l2(q: f32[D], d: f32[N, D]) -> f32[N] {
    return l2_distance(q, d)
}
pipeline p(x: f32[T, D], q: f32[D], d: f32[N, D]) -> f32[N] {
    let a = k_norm(x)
    let b = k_rms(a)
    let c = k_ln(b)
    let e = k_sm(c)
    let r = k_rope(e)
    let s1 = k_dot(q, d)
    let s2 = k_cos(q, d)
    return k_l2(q, d)
}
`)
	bundle, err := compiler.Build(src, compiler.Options{ModuleName: "cuda_warp_bench"})
	if err != nil {
		t.Fatalf("compiler.Build: %v", err)
	}

	legacySources := map[string]string{
		"k_norm": `extern "C" __global__ void k_norm_cuda(const float* in0, float* out0, int rows, int cols) {
    int row = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= rows) return;
    int base = row * cols;
    float sum = 0.0f;
    for (int c = 0; c < cols; ++c) { float v = in0[base + c]; sum += v * v; }
    float norm = sqrtf(sum);
    if (norm == 0.0f) norm = 1.0f;
    for (int c = 0; c < cols; ++c) { out0[base + c] = in0[base + c] / norm; }
}`,
		"k_rms": `extern "C" __global__ void k_rms_cuda(const float* in0, float* out0, int rows, int cols) {
    int row = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= rows) return;
    int base = row * cols;
    float sum = 0.0f;
    for (int c = 0; c < cols; ++c) { float v = in0[base + c]; sum += v * v; }
    float norm = sqrtf(sum);
    if (norm == 0.0f) norm = 1.0f;
    for (int c = 0; c < cols; ++c) { out0[base + c] = in0[base + c] / norm; }
}`,
		"k_ln": `extern "C" __global__ void k_ln_cuda(const float* in0, float* out0, int rows, int cols) {
    int row = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= rows) return;
    int base = row * cols;
    float mean = 0.0f;
    for (int c = 0; c < cols; ++c) { mean += in0[base + c]; }
    mean = mean / (float)cols;
    float variance = 0.0f;
    for (int c = 0; c < cols; ++c) { float d = in0[base + c] - mean; variance += d * d; }
    float inv_std = rsqrtf(variance / (float)cols + 1.0e-5f);
    for (int c = 0; c < cols; ++c) { out0[base + c] = (in0[base + c] - mean) * inv_std; }
}`,
		"k_sm": `extern "C" __global__ void k_sm_cuda(const float* in0, float* out0, int rows, int cols) {
    int row = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= rows) return;
    int base = row * cols;
    float max_v = in0[base];
    for (int c = 1; c < cols; ++c) { float v = in0[base + c]; if (v > max_v) max_v = v; }
    float sum = 0.0f;
    for (int c = 0; c < cols; ++c) { float v = expf(in0[base + c] - max_v); out0[base + c] = v; sum += v; }
    if (sum == 0.0f) sum = 1.0f;
    for (int c = 0; c < cols; ++c) { out0[base + c] = out0[base + c] / sum; }
}`,
		"k_dot": `extern "C" __global__ void k_dot_cuda(const float* query, const float* docs, float* out0, int rows, int cols) {
    int row = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= rows) return;
    int base = row * cols;
    float dot = 0.0f;
    for (int c = 0; c < cols; ++c) { dot += query[c] * docs[base + c]; }
    out0[row] = dot;
}`,
		"k_cos": `extern "C" __global__ void k_cos_cuda(const float* query, const float* docs, float* out0, int rows, int cols) {
    int row = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= rows) return;
    int base = row * cols;
    float dot = 0.0f, qn = 0.0f, dn = 0.0f;
    for (int c = 0; c < cols; ++c) { float q = query[c], d = docs[base + c]; dot += q * d; qn += q * q; dn += d * d; }
    float denom = sqrtf(qn) * sqrtf(dn);
    out0[row] = denom == 0.0f ? 0.0f : dot / denom;
}`,
		"k_l2": `extern "C" __global__ void k_l2_cuda(const float* query, const float* docs, float* out0, int rows, int cols) {
    int row = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= rows) return;
    int base = row * cols;
    float dist = 0.0f;
    for (int c = 0; c < cols; ++c) { float d = query[c] - docs[base + c]; dist += d * d; }
    out0[row] = sqrtf(dist);
}`,
	}

	makeProg := func(entry, source string) *backend.NativeKernelProgram {
		return &backend.NativeKernelProgram{
			Compiled: backend.CompiledKernel{
				Backend: eosartifact.BackendCUDA,
				Entry:   entry,
				Source:  source,
			},
			LaunchConfig: map[string]any{"launch_block_size": 128},
		}
	}

	const rows, cols = 512, 4096
	inData := make([]float32, rows*cols)
	qData := make([]float32, cols)
	for i := range inData {
		inData[i] = float32(math.Sin(float64(i)*0.013)) * 1.5
	}
	for i := range qData {
		qData[i] = float32(math.Cos(float64(i)*0.021)) * 0.8
	}
	inT := backend.NewTensorF32([]int{rows, cols}, inData)
	qT := backend.NewTensorF32([]int{cols}, qData)

	// Parity on both aligned (512x4096) and unaligned scalar-tail (13x131) shapes + rank-3 rope.
	tailRows, tailCols := 13, 131
	tailIn := backend.NewTensorF32([]int{tailRows, tailCols}, inData[:tailRows*tailCols])
	tailQ := backend.NewTensorF32([]int{tailCols}, qData[:tailCols])

	for _, k := range bundle.Artifact.Kernels {
		var cudaVar eosartifact.KernelVariant
		for _, v := range k.Variants {
			if v.Backend == eosartifact.BackendCUDA {
				cudaVar = v
				break
			}
		}
		if cudaVar.Source == "" {
			t.Fatalf("missing CUDA variant for %s", k.Name)
		}
		if k.Name == "k_rope" {
			// Verify rank-3 rope keeps position modulo seq_len.
			const b, seq, d = 2, 5, 16
			rIn := make([]float32, b*seq*d)
			for i := 0; i < seq*d; i++ {
				v := float32(math.Sin(float64(i)*0.11 + 0.3))
				rIn[i] = v
				rIn[seq*d+i] = v
			}
			prog := makeProg(cudaVar.Entry, cudaVar.Source)
			if err := rt.attachDeviceExecution(prog, k); err != nil {
				t.Fatalf("attach %s: %v", k.Name, err)
			}
			outs, err := prog.Run([]*backend.Tensor{backend.NewTensorF32([]int{b, seq, d}, rIn)})
			if err != nil {
				t.Fatalf("run %s: %v", k.Name, err)
			}
			out := outs[0].F32
			for i := 0; i < seq*d; i++ {
				if out[i] != out[seq*d+i] {
					t.Fatalf("rope batch row leak at %d: %g vs %g", i, out[i], out[seq*d+i])
				}
			}
			t.Logf("CUDA k_rope rank-3 invariance passed (max_abs=0.0)")
			continue
		}

		legSrc := legacySources[k.Name]
		warpProg := makeProg(cudaVar.Entry, cudaVar.Source)
		legProg := makeProg(cudaVar.Entry, legSrc)
		if err := rt.attachDeviceExecution(warpProg, k); err != nil {
			t.Fatalf("attach warp %s: %v", k.Name, err)
		}
		if err := rt.attachDeviceExecution(legProg, k); err != nil {
			t.Fatalf("attach legacy %s: %v", k.Name, err)
		}

		isScore := k.Name == "k_dot" || k.Name == "k_cos" || k.Name == "k_l2"
		for _, sh := range []struct {
			label string
			ins   []*backend.Tensor
		}{
			{"512x4096", func() []*backend.Tensor {
				if isScore {
					return []*backend.Tensor{qT, inT}
				}
				return []*backend.Tensor{inT}
			}()},
			{"13x131_tail", func() []*backend.Tensor {
				if isScore {
					return []*backend.Tensor{tailQ, tailIn}
				}
				return []*backend.Tensor{tailIn}
			}()},
		} {
			refOut, err := legProg.Run(sh.ins)
			if err != nil {
				t.Fatalf("legacy %s %s: %v", k.Name, sh.label, err)
			}
			gotOut, err := warpProg.Run(sh.ins)
			if err != nil {
				t.Fatalf("warp %s %s: %v", k.Name, sh.label, err)
			}
			maxAbs := 0.0
			maxRel := 0.0
			for i := range refOut[0].F32 {
				d := math.Abs(float64(gotOut[0].F32[i] - refOut[0].F32[i]))
				if d > maxAbs {
					maxAbs = d
				}
				denom := math.Max(1.0, math.Abs(float64(refOut[0].F32[i])))
				if r := d / denom; r > maxRel {
					maxRel = r
				}
			}
			tol := 1e-5
			if k.Name == "k_dot" && sh.label == "512x4096" {
				var maxAbs64Leg, maxAbs64Warp float64
				for r := 0; r < rows; r++ {
					var s64 float64
					for c := 0; c < cols; c++ {
						s64 += float64(qData[c]) * float64(inData[r*cols+c])
					}
					if dl := math.Abs(float64(refOut[0].F32[r]) - s64); dl > maxAbs64Leg {
						maxAbs64Leg = dl
					}
					if dw := math.Abs(float64(gotOut[0].F32[r]) - s64); dw > maxAbs64Warp {
						maxAbs64Warp = dw
					}
				}
				t.Logf("CUDA k_dot FP64 check: legacy_err=%.3e warp_err=%.3e", maxAbs64Leg, maxAbs64Warp)
				if maxAbs64Warp > 1e-4 {
					t.Fatalf("k_dot warp FP64 error too high: %g", maxAbs64Warp)
				}
				tol = 5e-4
			}
			if maxRel > tol {
				t.Fatalf("%s %s parity failed: max_abs=%g max_rel=%g", k.Name, sh.label, maxAbs, maxRel)
			}
			if sh.label == "13x131_tail" {
				t.Logf("CUDA %s %s parity: max_abs=%.3e max_rel=%.3e", k.Name, sh.label, maxAbs, maxRel)
				continue
			}

			// Benchmark pure GPU kernel execution time via fastCustomModule (no HtoD/DtoH per iteration).
			legMod, err := compileFastCustomModule(rt, legSrc, []string{cudaVar.Entry})
			if err != nil {
				t.Fatal(err)
			}
			defer legMod.Close()
			warpMod, err := compileFastCustomModule(rt, cudaVar.Source, []string{cudaVar.Entry})
			if err != nil {
				t.Fatal(err)
			}
			defer warpMod.Close()
			fk, err := NewFastKernels(rt)
			if err != nil {
				t.Fatal(err)
			}
			defer fk.Close()
			inBuf, err := fk.UploadF32(inData)
			if err != nil {
				t.Fatal(err)
			}
			defer fk.Free(inBuf)
			qBuf, err := fk.UploadF32(qData)
			if err != nil {
				t.Fatal(err)
			}
			defer fk.Free(qBuf)
			outN := rows * cols
			if isScore {
				outN = rows
			}
			outBuf, err := fk.AllocF32(outN)
			if err != nil {
				t.Fatal(err)
			}
			defer fk.Free(outBuf)
			stream := fk.Stream()
			syncWord := make([]float32, 1)
			timeKernel := func(mod *fastCustomModule, warp bool, iters int) float64 {
				threads := rows
				if warp {
					threads = rows * 32
				}
				grid := uint32((threads + 127) / 128)
				launch := func() error {
					if isScore {
						return mod.LaunchTyped1D(stream, 0, grid, 128, []fastTypedArg{
							fastPtrArg(qBuf), fastPtrArg(inBuf),
							fastPtrArg(outBuf), fastIntArg(rows), fastIntArg(cols),
						})
					}
					return mod.LaunchTyped1D(stream, 0, grid, 128, []fastTypedArg{
						fastPtrArg(inBuf), fastPtrArg(outBuf),
						fastIntArg(rows), fastIntArg(cols),
					})
				}
				for i := 0; i < 20; i++ {
					if err := launch(); err != nil {
						t.Fatal(err)
					}
				}
				_ = fk.DownloadF32(syncWord, outBuf)
				t0 := time.Now()
				for i := 0; i < iters; i++ {
					if err := launch(); err != nil {
						t.Fatal(err)
					}
				}
				_ = fk.DownloadF32(syncWord, outBuf)
				return float64(time.Since(t0).Nanoseconds()) / float64(iters) / 1e3 // microseconds
			}
			legUS := timeKernel(legMod, false, 100)
			warpUS := timeKernel(warpMod, true, 500)
			t.Logf("CUDA %s (512x4096): max_abs=%.3e max_rel=%.3e | legacy=%.1f us | warp=%.1f us | speedup=%.2fx",
				k.Name, maxAbs, maxRel, legUS, warpUS, legUS/warpUS)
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
