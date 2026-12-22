package compiler

import (
	"context"
	"fmt"
	"math"
	"os"
	"strings"
	"testing"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/ir/hir"
	"m31labs.dev/eos/ir/lir"
	"m31labs.dev/eos/ir/mir"
	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/syntax"
)

func TestLowerLIRRejectsNilAndMismatchedModules(t *testing.T) {
	file, diags := syntax.Parse("mod", []byte("pipeline run() -> f32[1] { return 1.0 }"))
	if len(diags) != 0 {
		t.Fatalf("parse: %v", diags)
	}
	h := &hir.Module{Name: "mod"}
	m := &mir.Module{Name: "mod"}
	for _, tc := range []struct {
		name string
		hir  *hir.Module
		mir  *mir.Module
	}{
		{"nil HIR", nil, m}, {"nil MIR", h, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := lowerLIR(file, tc.hir, tc.mir); err == nil {
				t.Fatal("expected error")
			}
		})
	}
	m.Name = "other"
	if _, err := lowerLIR(file, h, m); err == nil {
		t.Fatal("expected module-name mismatch error")
	}
}

func TestVerifyMIRToLIRMismatchAndPass(t *testing.T) {
	if err := verifyMIRToLIR(nil, &lir.Plan{}); err == nil {
		t.Fatal("expected nil-module error")
	}
	m := &mir.Module{Ops: []mir.Op{{Name: "missing", Kind: mir.OpKind("unexpected")}}}
	if err := verifyMIRToLIR(m, &lir.Plan{}); err == nil {
		t.Fatal("expected missing lowering error")
	}
	m.Ops = nil
	if err := verifyMIRToLIR(m, &lir.Plan{}); err != nil {
		t.Fatalf("empty MIR/LIR should verify: %v", err)
	}
}

func TestDetectFusedKernelPattern(t *testing.T) {
	kernel := eosartifact.Kernel{
		Inputs:  []eosartifact.ValueBinding{{Name: "x"}, {Name: "y"}},
		Outputs: []eosartifact.ValueBinding{{Name: "out"}},
		Body: []eosartifact.KernelOp{
			{Op: "binary_add", Inputs: []string{"x", "y"}, Outputs: []string{"sum"}},
			{Op: "rmsnorm", Inputs: []string{"sum"}, Outputs: []string{"out"}},
			{Op: "return", Kind: eosartifact.KernelOpReturn, Outputs: []string{"out"}},
		},
	}
	if got := detectFusedKernelPattern(kernel); got != "residual_rmsnorm" {
		t.Fatalf("got %q", got)
	}
}

func TestBuildTinyEmbedSource(t *testing.T) {
	src := []byte(sourceForPreset(PresetTinyEmbed))

	bundle, err := Build(src, Options{ModuleName: "tiny_embed"})
	if err != nil {
		t.Fatalf("build: %v", err)
	}

	if got := len(bundle.Artifact.Params); got != 2 {
		t.Fatalf("param count = %d, want 2", got)
	}
	if got := bundle.Artifact.EntryPoints[0].Name; got != "embed" {
		t.Fatalf("entrypoint name = %q, want embed", got)
	}
	if got := len(bundle.Artifact.Steps); got != 4 {
		t.Fatalf("step count = %d, want 4", got)
	}
	if bundle.Artifact.Steps[0].Kind != "gather" {
		t.Fatalf("first step kind = %q, want gather", bundle.Artifact.Steps[0].Kind)
	}
	for _, step := range bundle.Artifact.Steps {
		if step.Entry != "embed" {
			t.Fatalf("step entry = %q, want embed: %+v", step.Entry, step)
		}
	}
	if got := len(bundle.Artifact.Kernels); got != 1 {
		t.Fatalf("kernel count = %d, want 1", got)
	}
	kernel := bundle.Artifact.Kernels[0]
	if kernel.Name != "l2_normalize" {
		t.Fatalf("kernel name = %q, want l2_normalize", kernel.Name)
	}
	if got := len(kernel.Body); got != 2 {
		t.Fatalf("kernel body len = %d, want 2", got)
	}
	if kernel.Body[0].Op != "normalize" || kernel.Body[1].Op != "return" {
		t.Fatalf("unexpected kernel body: %+v", kernel.Body)
	}
	if kernel.Hints.Memory != "workgroup_local" || !kernel.Hints.Subgroup {
		t.Fatalf("unexpected kernel hints: %+v", kernel.Hints)
	}
	if got := len(kernel.Variants); got != len(kernelBackendEmitters) {
		t.Fatalf("variant count = %d, want backend emitter count %d", got, len(kernelBackendEmitters))
	}
	assertAllKernelVariantSources(t, kernel)
}

func TestKernelVariantsFollowBackendEmitterTable(t *testing.T) {
	bundle, err := Build([]byte(sourceForPreset(PresetTinyEmbed)), Options{ModuleName: "tiny_embed"})
	if err != nil {
		t.Fatalf("build: %v", err)
	}
	kernel := bundle.Artifact.Kernels[0]
	if got := len(kernel.Variants); got != len(kernelBackendEmitters) {
		t.Fatalf("variant count = %d, want backend emitter count %d", got, len(kernelBackendEmitters))
	}
	byBackend := map[eosartifact.BackendKind]eosartifact.KernelVariant{}
	for _, variant := range kernel.Variants {
		byBackend[variant.Backend] = variant
	}
	for _, emitter := range kernelBackendEmitters {
		variant, ok := byBackend[emitter.backend]
		if !ok {
			t.Fatalf("missing variant for backend %q", emitter.backend)
		}
		if want := kernel.Name + "_" + emitter.suffix; variant.Entry != want {
			t.Fatalf("entry for backend %q = %q, want %q", emitter.backend, variant.Entry, want)
		}
		if variant.Source == "" {
			t.Fatalf("source for backend %q is empty", emitter.backend)
		}
	}
}

func TestBuildBatchEmbedSource(t *testing.T) {
	src := []byte(`
param token_embedding: f16[V, D] @weight("weights/token_embedding")
param projection: f16[D, E] @weight("weights/projection")

kernel l2_normalize(x: f16[B, T, E]) -> f16[B, T, E] {
    return normalize(x)
}

pipeline embed_batch(tokens: i32[B, T]) -> f16[B, T, E] {
    let hidden = gather(token_embedding, tokens)
    let projected = @matmul(hidden, projection)
    return l2_normalize(projected)
}
`)

	bundle, err := Build(src, Options{ModuleName: "batch_embed"})
	if err != nil {
		t.Fatalf("build: %v", err)
	}

	if got := bundle.Artifact.EntryPoints[0].Name; got != "embed_batch" {
		t.Fatalf("entrypoint name = %q, want embed_batch", got)
	}
	if got := strings.Join(bundle.Artifact.EntryPoints[0].Outputs[0].Type.Tensor.Shape, ","); got != "B,T,E" {
		t.Fatalf("output shape = %q, want B,T,E", got)
	}
	if got := len(bundle.Artifact.Steps); got != 4 {
		t.Fatalf("step count = %d, want 4", got)
	}
	if bundle.Artifact.Steps[0].Kind != "gather" {
		t.Fatalf("first step kind = %q, want gather", bundle.Artifact.Steps[0].Kind)
	}
	if bundle.Artifact.Steps[1].Kind != "matmul" {
		t.Fatalf("second step kind = %q, want matmul", bundle.Artifact.Steps[1].Kind)
	}
	foundHidden := false
	for _, buf := range bundle.Artifact.Buffers {
		if buf.Name != "hidden" {
			continue
		}
		foundHidden = true
		if got := strings.Join(buf.Shape, ","); got != "B,T,D" {
			t.Fatalf("hidden buffer shape = %q, want B,T,D", got)
		}
	}
	if !foundHidden {
		t.Fatal("missing hidden buffer")
	}
}

func TestBuildTinyEmbedPooledSource(t *testing.T) {
	src := []byte(sourceForPreset(PresetTinyEmbedPooled))

	bundle, err := Build(src, Options{ModuleName: "tiny_embed_pooled"})
	if err != nil {
		t.Fatalf("build: %v", err)
	}

	if got := len(bundle.Artifact.EntryPoints); got != 2 {
		t.Fatalf("entrypoint count = %d, want 2", got)
	}
	if got := bundle.Artifact.EntryPoints[0].Name; got != "embed_pooled" {
		t.Fatalf("entrypoint[0] = %q, want embed_pooled", got)
	}
	if got := strings.Join(bundle.Artifact.EntryPoints[0].Outputs[0].Type.Tensor.Shape, ","); got != "E" {
		t.Fatalf("embed_pooled output shape = %q, want E", got)
	}
	if got := bundle.Artifact.EntryPoints[1].Name; got != "embed_pooled_batch" {
		t.Fatalf("entrypoint[1] = %q, want embed_pooled_batch", got)
	}
	if got := strings.Join(bundle.Artifact.EntryPoints[1].Outputs[0].Type.Tensor.Shape, ","); got != "B,E" {
		t.Fatalf("embed_pooled_batch output shape = %q, want B,E", got)
	}
	foundMeanPool := false
	for _, kernel := range bundle.Artifact.Kernels {
		if kernel.Name != "mean_pool" {
			continue
		}
		foundMeanPool = true
		if len(kernel.Body) != 2 || kernel.Body[0].Op != "mean_pool" {
			t.Fatalf("unexpected mean_pool body: %+v", kernel.Body)
		}
	}
	if !foundMeanPool {
		t.Fatal("missing mean_pool kernel")
	}
}

func TestBuildTrainableQuantizedEmbedSource(t *testing.T) {
	src := []byte(`
param token_embedding: q8[V, D] @weight("weights/token_embedding") @trainable
param projection: q8[D, E] @weight("weights/projection") @trainable

pipeline embed_pooled(tokens: i32[T], attention_mask: i32[T]) -> f16[E] {
    let hidden_q = gather(token_embedding, tokens)
    let hidden = dequant(hidden_q)
    let projection_f = dequant(projection)
    let projected = @matmul(hidden, projection_f)
    let normalized = normalize(projected)
    return mean_pool(normalized, attention_mask)
}

pipeline embed_pooled_batch(tokens: i32[B, T], attention_mask: i32[B, T]) -> f16[B, E] {
    let hidden_q = gather(token_embedding, tokens)
    let hidden = dequant(hidden_q)
    let projection_f = dequant(projection)
    let projected = @matmul(hidden, projection_f)
    let normalized = normalize(projected)
    return mean_pool(normalized, attention_mask)
}
`)

	bundle, err := Build(src, Options{ModuleName: "tiny_train_embed_q8"})
	if err != nil {
		t.Fatalf("build: %v", err)
	}

	if got := bundle.Artifact.Params[0].Type.Tensor.DType; got != "q8" {
		t.Fatalf("token_embedding dtype = %q, want q8", got)
	}
	if !bundle.Artifact.Params[0].Trainable || !bundle.Artifact.Params[1].Trainable {
		t.Fatalf("expected trainable params, got %+v", bundle.Artifact.Params)
	}
	foundDequant := false
	for _, step := range bundle.Artifact.Steps {
		if step.Kind == "dequant" {
			foundDequant = true
			break
		}
	}
	if !foundDequant {
		t.Fatal("expected dequant step in quantized embed artifact")
	}
}

func TestBuildTinyEmbedMaskedPooledSource(t *testing.T) {
	src := []byte(sourceForPreset(PresetTinyEmbedMaskedPooled))

	bundle, err := Build(src, Options{ModuleName: "tiny_embed_masked_pooled"})
	if err != nil {
		t.Fatalf("build: %v", err)
	}

	if got := len(bundle.Artifact.EntryPoints); got != 2 {
		t.Fatalf("entrypoint count = %d, want 2", got)
	}
	if got := len(bundle.Artifact.EntryPoints[0].Inputs); got != 2 {
		t.Fatalf("embed_pooled input count = %d, want 2", got)
	}
	if got := bundle.Artifact.EntryPoints[0].Inputs[1].Name; got != "attention_mask" {
		t.Fatalf("embed_pooled input[1] = %q, want attention_mask", got)
	}
	foundMeanPool := false
	for _, kernel := range bundle.Artifact.Kernels {
		if kernel.Name != "mean_pool" {
			continue
		}
		foundMeanPool = true
		if len(kernel.Inputs) != 2 {
			t.Fatalf("mean_pool input count = %d, want 2", len(kernel.Inputs))
		}
		if len(kernel.Body) != 2 || len(kernel.Body[0].Inputs) != 2 {
			t.Fatalf("unexpected masked mean_pool body: %+v", kernel.Body)
		}
	}
	if !foundMeanPool {
		t.Fatal("missing mean_pool kernel")
	}
}

func TestBuildEncoderTrainableQ8x2Preset(t *testing.T) {
	bundle, err := Build(nil, Options{ModuleName: "encoder_trainable_q8x2", Preset: PresetEncoderTrainableQ8x2})
	if err != nil {
		t.Fatalf("build: %v", err)
	}
	assertEncoderTrainablePresetParams(t, bundle.Artifact.Params, "q8")
	if got := len(bundle.Artifact.EntryPoints); got != 2 {
		t.Fatalf("entrypoint count = %d, want 2", got)
	}
	if got := bundle.Artifact.EntryPoints[0].Name; got != "embed_pooled" {
		t.Fatalf("entrypoint[0] = %q, want embed_pooled", got)
	}
	assertValueBinding(t, bundle.Artifact.EntryPoints[0].Inputs, "role_ids", "i32", "T")
	if got := strings.Join(bundle.Artifact.EntryPoints[0].Outputs[0].Type.Tensor.Shape, ","); got != "D" {
		t.Fatalf("embed_pooled output shape = %q, want D", got)
	}
	assertValueBinding(t, bundle.Artifact.EntryPoints[1].Inputs, "role_ids", "i32", "B,T")
	if got := strings.Join(bundle.Artifact.EntryPoints[1].Outputs[0].Type.Tensor.Shape, ","); got != "B,D" {
		t.Fatalf("embed_pooled_batch output shape = %q, want B,D", got)
	}
	foundGELU := false
	foundRoPE := false
	foundMaskedSoftmax := false
	foundMaskedMeanPool := false
	scaledScoreMatMuls := 0
	for _, kernel := range bundle.Artifact.Kernels {
		for _, op := range kernel.Body {
			if op.Op == "gelu" {
				foundGELU = true
			}
			if op.Op == "rope" {
				foundRoPE = true
			}
			if op.Op == "masked_softmax" && len(op.Inputs) == 2 {
				foundMaskedSoftmax = true
			}
			if op.Op == "mean_pool" && len(op.Inputs) == 2 {
				foundMaskedMeanPool = true
			}
		}
	}
	for _, step := range bundle.Artifact.Steps {
		if step.Kind == eosartifact.StepMatMul && len(step.Outputs) == 1 && strings.HasPrefix(step.Outputs[0], "scores") && step.Attributes["scale"] == "rsqrt_rhs_rows" {
			scaledScoreMatMuls++
		}
	}
	if !foundGELU {
		t.Fatal("expected GELU op in default encoder preset")
	}
	if !foundRoPE {
		t.Fatal("expected RoPE op in default encoder preset")
	}
	if !hasStep(bundle.Artifact.Steps, eosartifact.StepGather, "role_embedding,role_ids") {
		t.Fatal("expected role_embedding gather in default encoder preset")
	}
	if !foundMaskedSoftmax {
		t.Fatal("expected masked_softmax op in default encoder preset")
	}
	if !foundMaskedMeanPool {
		t.Fatal("expected masked mean_pool op in default encoder preset")
	}
	if scaledScoreMatMuls != 4 {
		t.Fatalf("scaled score matmul count = %d, want 4", scaledScoreMatMuls)
	}
}

func TestBuildCompactMultiheadAttentionBuiltin(t *testing.T) {
	src := []byte(`
param q: f16[T, D] @weight("weights/q")
param k: f16[T, D] @weight("weights/k")
param v: f16[T, D] @weight("weights/v")

pipeline compact_attention(attention_mask: i32[T]) -> f16[T, D] {
    return compact_multihead_attention_h2(q, k, v, attention_mask)
}
`)
	bundle, err := Build(src, Options{ModuleName: "compact_attention"})
	if err != nil {
		t.Fatalf("build: %v", err)
	}
	for _, kernel := range bundle.Artifact.Kernels {
		for _, op := range kernel.Body {
			if op.Op == "compact_multihead_attention" {
				if got := op.Attributes["num_attention_heads"]; got != "2" {
					t.Fatalf("num_attention_heads = %q, want 2", got)
				}
				return
			}
		}
	}
	t.Fatal("compiled artifact missing compact_multihead_attention op")
}

func TestBuildEncoderTrainableQ4x2Preset(t *testing.T) {
	bundle, err := Build(nil, Options{ModuleName: "encoder_trainable_q4x2", Preset: PresetEncoderTrainableQ4x2})
	if err != nil {
		t.Fatalf("build: %v", err)
	}
	assertEncoderTrainablePresetParams(t, bundle.Artifact.Params, "q4")
	if got := len(bundle.Artifact.EntryPoints); got != 2 {
		t.Fatalf("entrypoint count = %d, want 2", got)
	}
	if got := bundle.Artifact.EntryPoints[0].Name; got != "embed_pooled" {
		t.Fatalf("entrypoint[0] = %q, want embed_pooled", got)
	}
	assertValueBinding(t, bundle.Artifact.EntryPoints[0].Inputs, "role_ids", "i32", "T")
	if got := strings.Join(bundle.Artifact.EntryPoints[0].Outputs[0].Type.Tensor.Shape, ","); got != "D" {
		t.Fatalf("embed_pooled output shape = %q, want D", got)
	}
	assertValueBinding(t, bundle.Artifact.EntryPoints[1].Inputs, "role_ids", "i32", "B,T")
	if got := strings.Join(bundle.Artifact.EntryPoints[1].Outputs[0].Type.Tensor.Shape, ","); got != "B,D" {
		t.Fatalf("embed_pooled_batch output shape = %q, want B,D", got)
	}
}

func assertEncoderTrainablePresetParams(t *testing.T, params []eosartifact.Param, dtype string) {
	t.Helper()
	want := []struct {
		name    string
		shape   string
		binding string
	}{
		{"token_embedding", "V,D", "weights/token_embedding"},
		{"role_embedding", "3,D", "weights/role_embedding"},
		{"attn_q", "D,D", "weights/attn_q"},
		{"attn_k", "D,D", "weights/attn_k"},
		{"attn_v", "D,D", "weights/attn_v"},
		{"attn_o", "D,D", "weights/attn_o"},
		{"ffn_up", "D,H", "weights/ffn_up"},
		{"projection", "H,D", "weights/projection"},
	}
	if got := len(params); got != len(want) {
		t.Fatalf("param count = %d, want %d", got, len(want))
	}
	for i, wantParam := range want {
		param := params[i]
		if param.Name != wantParam.name {
			t.Fatalf("param[%d] name = %q, want %q", i, param.Name, wantParam.name)
		}
		if !param.Trainable {
			t.Fatalf("param %q is not trainable", param.Name)
		}
		if param.Binding != wantParam.binding {
			t.Fatalf("param %q binding = %q, want %q", param.Name, param.Binding, wantParam.binding)
		}
		if param.Type.Tensor == nil {
			t.Fatalf("param %q type = %+v, want tensor", param.Name, param.Type)
		}
		if param.Type.Tensor.DType != dtype {
			t.Fatalf("param %q dtype = %q, want %s", param.Name, param.Type.Tensor.DType, dtype)
		}
		if got := strings.Join(param.Type.Tensor.Shape, ","); got != wantParam.shape {
			t.Fatalf("param %q shape = %q, want %q", param.Name, got, wantParam.shape)
		}
	}
}

func assertValueBinding(t *testing.T, bindings []eosartifact.ValueBinding, name, dtype, shape string) {
	t.Helper()
	for _, binding := range bindings {
		if binding.Name != name {
			continue
		}
		if binding.Type.Tensor == nil {
			t.Fatalf("binding %q type = %+v, want tensor", name, binding.Type)
		}
		if binding.Type.Tensor.DType != dtype {
			t.Fatalf("binding %q dtype = %q, want %q", name, binding.Type.Tensor.DType, dtype)
		}
		if got := strings.Join(binding.Type.Tensor.Shape, ","); got != shape {
			t.Fatalf("binding %q shape = %q, want %q", name, got, shape)
		}
		return
	}
	t.Fatalf("missing binding %q in %+v", name, bindings)
}

func hasStep(steps []eosartifact.Step, kind eosartifact.StepKind, inputs string) bool {
	for _, step := range steps {
		if step.Kind == kind && strings.Join(step.Inputs, ",") == inputs {
			return true
		}
	}
	return false
}

func TestBuildTinyAttentionEmbedSource(t *testing.T) {
	src := []byte(`
param token_embedding: q8[V, D] @weight("weights/token_embedding") @trainable
param attn_q: q8[D, D] @weight("weights/attn_q") @trainable
param attn_k: q8[D, D] @weight("weights/attn_k") @trainable
param attn_v: q8[D, D] @weight("weights/attn_v") @trainable
param attn_o: q8[D, D] @weight("weights/attn_o") @trainable
param projection: q8[D, E] @weight("weights/projection") @trainable

pipeline embed_pooled(tokens: i32[T], attention_mask: i32[T]) -> f16[E] {
    let hidden_q = gather(token_embedding, tokens)
    let hidden = dequant(hidden_q)
    let wq_f = dequant(attn_q)
    let wk_f = dequant(attn_k)
    let wv_f = dequant(attn_v)
    let wo_f = dequant(attn_o)
    let projection_f = dequant(projection)
    let q = @matmul(hidden, wq_f)
    let k = @matmul(hidden, wk_f)
    let v = @matmul(hidden, wv_f)
    let kt = transpose(k)
    let scores = @matmul(q, kt)
    let probs = softmax(scores)
    let mixed = @matmul(probs, v)
    let attended = @matmul(mixed, wo_f)
    let projected = @matmul(attended, projection_f)
    let normalized = normalize(projected)
    return mean_pool(normalized, attention_mask)
}

pipeline embed_pooled_batch(tokens: i32[B, T], attention_mask: i32[B, T]) -> f16[B, E] {
    let hidden_q = gather(token_embedding, tokens)
    let hidden = dequant(hidden_q)
    let wq_f = dequant(attn_q)
    let wk_f = dequant(attn_k)
    let wv_f = dequant(attn_v)
    let wo_f = dequant(attn_o)
    let projection_f = dequant(projection)
    let q = @matmul(hidden, wq_f)
    let k = @matmul(hidden, wk_f)
    let v = @matmul(hidden, wv_f)
    let kt = transpose(k)
    let scores = @matmul(q, kt)
    let probs = softmax(scores)
    let mixed = @matmul(probs, v)
    let attended = @matmul(mixed, wo_f)
    let projected = @matmul(attended, projection_f)
    let normalized = normalize(projected)
    return mean_pool(normalized, attention_mask)
}
`)

	bundle, err := Build(src, Options{ModuleName: "tiny_attention_embed_q8"})
	if err != nil {
		t.Fatalf("build: %v", err)
	}
	if got := len(bundle.Artifact.Params); got != 6 {
		t.Fatalf("param count = %d, want 6", got)
	}
	foundTranspose := false
	foundBatchedScores := false
	for _, step := range bundle.Artifact.Steps {
		if step.Kind == "transpose" {
			foundTranspose = true
		}
		if step.Name == "matmul" && len(step.Outputs) == 1 && step.Outputs[0] == "scores" {
			foundBatchedScores = true
		}
	}
	if !foundTranspose {
		t.Fatal("expected transpose step in attention artifact")
	}
	if !foundBatchedScores {
		t.Fatal("expected scores matmul step in attention artifact")
	}
	if got := strings.Join(bundle.Artifact.EntryPoints[1].Outputs[0].Type.Tensor.Shape, ","); got != "B,E" {
		t.Fatalf("embed_pooled_batch output shape = %q, want B,E", got)
	}
}

func TestBuildSparseAttentionStep(t *testing.T) {
	src := []byte(`
pipeline attend(q: f16[Q, D], k: f16[T, D], v: f16[T, V]) -> f16[Q, V] {
    return sparse_attention(q, k, v, 2)
}
`)

	bundle, err := Build(src, Options{ModuleName: "sparse_attention"})
	if err != nil {
		t.Fatalf("build: %v", err)
	}
	found := false
	for _, step := range bundle.Artifact.Steps {
		if step.Kind == eosartifact.StepSparseAttention {
			found = true
			if got := step.Attributes["top_k"]; got != "2" {
				t.Fatalf("sparse top_k = %q, want 2", got)
			}
		}
	}
	if !found {
		t.Fatal("expected sparse_attention step")
	}
	if !containsString(bundle.Artifact.Requirements.Capabilities, eosartifact.CapabilitySparseAttention) {
		t.Fatalf("capabilities = %v, want sparse_attention", bundle.Artifact.Requirements.Capabilities)
	}
}

func TestBuildTurboSparseAttentionStep(t *testing.T) {
	src := []byte(`
pipeline attend(q: f16[B, Q, D], kc: q4[B, D, T, 1], kn: q_norm[B, T, 1], vc: q4[B, V, T, 1], vn: q_norm[B, T, 1]) -> f16[B, Q, V] {
    return turbo_sparse_attention(q, kc, kn, vc, vn, 3)
}
`)

	bundle, err := Build(src, Options{ModuleName: "turbo_sparse_attention"})
	if err != nil {
		t.Fatalf("build: %v", err)
	}
	found := false
	for _, step := range bundle.Artifact.Steps {
		if step.Kind == eosartifact.StepTurboSparseAttention {
			found = true
			if got := step.Attributes["top_k"]; got != "3" {
				t.Fatalf("turbo sparse top_k = %q, want 3", got)
			}
		}
	}
	if !found {
		t.Fatal("expected turbo_sparse_attention step")
	}
	if !containsString(bundle.Artifact.Requirements.Capabilities, eosartifact.CapabilitySparseAttention) {
		t.Fatalf("capabilities = %v, want sparse_attention", bundle.Artifact.Requirements.Capabilities)
	}
	if !containsString(bundle.Artifact.Requirements.Capabilities, eosartifact.CapabilityTurboQuant) {
		t.Fatalf("capabilities = %v, want turboquant", bundle.Artifact.Requirements.Capabilities)
	}
}

func TestBuildRoutedTurboSparseAttentionStep(t *testing.T) {
	src := []byte(`
pipeline attend(q: f16[B, Q, D], kc: q4[B, D, T, 1], kn: q_norm[B, T, 1], vc: q4[B, V, T, 1], vn: q_norm[B, T, 1]) -> f16[B, Q, V] {
    return turbo_sparse_attention(q, kc, kn, vc, vn, 3, 16, 4)
}
`)

	bundle, err := Build(src, Options{ModuleName: "routed_turbo_sparse_attention"})
	if err != nil {
		t.Fatalf("build: %v", err)
	}
	for _, step := range bundle.Artifact.Steps {
		if step.Kind == eosartifact.StepTurboSparseAttention {
			if got := step.Attributes["top_k"]; got != "3" {
				t.Fatalf("turbo sparse top_k = %q, want 3", got)
			}
			if got := step.Attributes["route_block_size"]; got != "16" {
				t.Fatalf("route_block_size = %q, want 16", got)
			}
			if got := step.Attributes["route_top_blocks"]; got != "4" {
				t.Fatalf("route_top_blocks = %q, want 4", got)
			}
			return
		}
	}
	t.Fatal("expected turbo_sparse_attention step")
}

func TestBuildTinyDecodeSource(t *testing.T) {
	src := []byte(sourceForPreset(PresetTinyDecode))

	bundle, err := Build(src, Options{ModuleName: "tiny_decode"})
	if err != nil {
		t.Fatalf("build: %v", err)
	}

	if got := bundle.Artifact.EntryPoints[0].Name; got != "decode_step" {
		t.Fatalf("entrypoint name = %q, want decode_step", got)
	}
	if got := bundle.Artifact.EntryPoints[0].Inputs[1].Type.Kind; got != "kv_cache" {
		t.Fatalf("cache input kind = %q, want kv_cache", got)
	}
	if got := len(bundle.Artifact.Kernels); got != 3 {
		t.Fatalf("kernel count = %d, want 3", got)
	}
	foundKVRead := false
	foundKVWrite := false
	foundBinaryAdd := false
	foundRoPE := false
	foundSoftmax := false
	for _, step := range bundle.Artifact.Steps {
		if step.Entry != "decode_step" {
			t.Fatalf("step entry = %q, want decode_step: %+v", step.Entry, step)
		}
		if step.Kind == "kv_read" {
			foundKVRead = true
		}
		if step.Kind == "kv_write" {
			foundKVWrite = true
		}
	}
	for _, kernel := range bundle.Artifact.Kernels {
		switch kernel.Name {
		case "binary_add":
			foundBinaryAdd = true
		case "rope":
			foundRoPE = true
		case "softmax":
			foundSoftmax = true
			if len(kernel.Body) != 2 || kernel.Body[0].Op != "softmax" {
				t.Fatalf("unexpected softmax kernel body: %+v", kernel.Body)
			}
			if kernel.Hints.Memory != "workgroup_local" || !kernel.Hints.Subgroup {
				t.Fatalf("unexpected softmax hints: %+v", kernel.Hints)
			}
			assertAllKernelVariantSources(t, kernel)
		}
	}
	if !foundKVRead || !foundKVWrite {
		t.Fatalf("expected kv steps, got %+v", bundle.Artifact.Steps)
	}
	if !foundBinaryAdd || !foundRoPE || !foundSoftmax {
		t.Fatalf("expected binary_add/rope/softmax kernels, got %+v", bundle.Artifact.Kernels)
	}
}

// TestRoPEKernelCUDAVariantCarriesABIMarkerAndSeqLenParam guards two halves
// of the CUDA rope stale-artifact fix together: (1) emitKernelVariants tags
// the CUDA "rope" kernel variant's Meta with "rope_abi": "v2" (see
// ropeKernelABIVersion) so tooling can see at a glance which ABI generation
// a kernel was emitted with, and (2) the actual emitted CUDA source (what
// runtime/backends/cuda's validateRoPEKernelABI re-derives ABI compatibility
// from, since that's what nvrtc compiles and the GPU executes) declares the
// `seq_len` parameter the 5-argument runRoPEKernel/launchRoPE launcher
// passes. It also checks a sibling non-rope kernel (softmax) is NOT tagged
// with rope_abi, so the marker doesn't leak onto unrelated kernels.
func TestRoPEKernelCUDAVariantCarriesABIMarkerAndSeqLenParam(t *testing.T) {
	src := []byte(sourceForPreset(PresetTinyDecode))

	bundle, err := Build(src, Options{ModuleName: "tiny_decode"})
	if err != nil {
		t.Fatalf("build: %v", err)
	}

	foundRoPE := false
	foundSoftmax := false
	for _, kernel := range bundle.Artifact.Kernels {
		var cudaVariant *eosartifact.KernelVariant
		var metalVariant *eosartifact.KernelVariant
		for i := range kernel.Variants {
			if kernel.Variants[i].Backend == eosartifact.BackendCUDA {
				cudaVariant = &kernel.Variants[i]
			}
			if kernel.Variants[i].Backend == eosartifact.BackendMetal {
				metalVariant = &kernel.Variants[i]
			}
		}
		if cudaVariant == nil || metalVariant == nil {
			t.Fatalf("kernel %q missing CUDA or Metal variant", kernel.Name)
		}
		switch kernel.Name {
		case "rope":
			foundRoPE = true
			if got := cudaVariant.Meta["rope_abi"]; got != ropeKernelABIVersion {
				t.Fatalf("rope CUDA variant Meta[rope_abi] = %q, want %q", got, ropeKernelABIVersion)
			}
			if !strings.Contains(cudaVariant.Entry, "rope") {
				t.Fatalf("rope CUDA variant entry = %q, want it to mention rope", cudaVariant.Entry)
			}
			if !strings.Contains(cudaVariant.Source, "int seq_len") {
				t.Fatalf("rope CUDA source missing seq_len parameter:\n%s", cudaVariant.Source)
			}
			if !strings.Contains(metalVariant.Source, "seq_len") {
				t.Fatalf("rope Metal source missing seq_len parameter:\n%s", metalVariant.Source)
			}
		case "softmax":
			foundSoftmax = true
			if _, ok := cudaVariant.Meta["rope_abi"]; ok {
				t.Fatalf("softmax CUDA variant should not carry a rope_abi tag, got Meta=%+v", cudaVariant.Meta)
			}
		}
	}
	if !foundRoPE || !foundSoftmax {
		t.Fatalf("expected rope and softmax kernels in tiny_decode preset, got %+v", bundle.Artifact.Kernels)
	}
}

func TestCompilerWarpPerRowCodegen(t *testing.T) {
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
	bundle, err := Build(src, Options{ModuleName: "warp_per_row_test"})
	if err != nil {
		t.Fatalf("build: %v", err)
	}
	wantWarp := map[string]bool{
		"k_norm": true, "k_rms": true, "k_ln": true, "k_sm": true,
		"k_rope": false,
		"k_dot":  true, "k_cos": true, "k_l2": true,
	}
	seen := 0
	for _, kernel := range bundle.Artifact.Kernels {
		expect, ok := wantWarp[kernel.Name]
		if !ok {
			continue
		}
		seen++
		var cudaSrc, metalSrc string
		for _, v := range kernel.Variants {
			switch v.Backend {
			case eosartifact.BackendCUDA:
				cudaSrc = v.Source
			case eosartifact.BackendMetal:
				metalSrc = v.Source
			}
		}
		if cudaSrc == "" || metalSrc == "" {
			t.Fatalf("kernel %q missing CUDA or Metal source", kernel.Name)
		}
		if got := strings.Contains(cudaSrc, "/* eos:warp_per_row */"); got != expect {
			t.Fatalf("kernel %q CUDA warp_per_row marker = %v, want %v", kernel.Name, got, expect)
		}
		if got := strings.Contains(metalSrc, "/* eos:warp_per_row */"); got != expect {
			t.Fatalf("kernel %q Metal warp_per_row marker = %v, want %v", kernel.Name, got, expect)
		}
		if expect {
			if !strings.Contains(cudaSrc, "__shfl_xor_sync") || !strings.Contains(cudaSrc, "float4") {
				t.Fatalf("kernel %q CUDA missing warp shuffle or float4 path", kernel.Name)
			}
			if strings.Contains(cudaSrc, "__shared__") {
				t.Fatalf("kernel %q CUDA must not use shared memory", kernel.Name)
			}
			if (!strings.Contains(metalSrc, "simd_sum") && !strings.Contains(metalSrc, "simd_max")) || !strings.Contains(metalSrc, "float4") {
				t.Fatalf("kernel %q Metal missing simd reduction or float4 path", kernel.Name)
			}
			if strings.Contains(metalSrc, "threadgroup ") {
				t.Fatalf("kernel %q Metal must not use threadgroup shared memory", kernel.Name)
			}
		} else {
			if !strings.Contains(cudaSrc, "row % seq_len") || !strings.Contains(metalSrc, "seq_len") {
				t.Fatalf("kernel %q must preserve seq_len modulo for rope", kernel.Name)
			}
		}
	}
	if seen != len(wantWarp) {
		t.Fatalf("saw %d kernels, want %d", seen, len(wantWarp))
	}
}

func TestBuildTinyScoreSource(t *testing.T) {
	src := []byte(sourceForPreset(PresetTinyScore))

	bundle, err := Build(src, Options{ModuleName: "tiny_score"})
	if err != nil {
		t.Fatalf("build: %v", err)
	}

	if got := bundle.Artifact.EntryPoints[0].Name; got != "score" {
		t.Fatalf("entrypoint name = %q, want score", got)
	}
	if got := len(bundle.Artifact.Params); got != 1 {
		t.Fatalf("param count = %d, want 1", got)
	}
	if got := len(bundle.Artifact.Steps); got != 2 {
		t.Fatalf("step count = %d, want 2", got)
	}
	if bundle.Artifact.Steps[0].Kind != "launch_kernel" || bundle.Artifact.Steps[0].Kernel != "cosine" {
		t.Fatalf("unexpected score launch step: %+v", bundle.Artifact.Steps[0])
	}
	if got := bundle.Artifact.EntryPoints[0].Outputs[0].Type.Tensor.DType; got != "f32" {
		t.Fatalf("output dtype = %q, want f32", got)
	}
	if got := len(bundle.Artifact.Kernels); got != 1 {
		t.Fatalf("kernel count = %d, want 1", got)
	}
	kernel := bundle.Artifact.Kernels[0]
	if kernel.Name != "cosine" {
		t.Fatalf("kernel name = %q, want cosine", kernel.Name)
	}
	if len(kernel.Body) != 2 || kernel.Body[0].Op != "cosine" {
		t.Fatalf("unexpected cosine kernel body: %+v", kernel.Body)
	}
	if kernel.Hints.Memory != "workgroup_local" || !kernel.Hints.Subgroup {
		t.Fatalf("unexpected cosine score hints: %+v", kernel.Hints)
	}
	if got := len(kernel.Variants); got != len(kernelBackendEmitters) {
		t.Fatalf("variant count = %d, want backend emitter count %d", got, len(kernelBackendEmitters))
	}
	cudaVariant := kernelVariantByBackend(t, kernel, eosartifact.BackendCUDA)
	metalVariant := kernelVariantByBackend(t, kernel, eosartifact.BackendMetal)
	if !strings.Contains(cudaVariant.Source, "const float* query") || !strings.Contains(metalVariant.Source, "const device float* query") {
		t.Fatalf("expected emitted score kernel sources, got %+v", kernel.Variants)
	}
}

func TestBuildTinyGELUSource(t *testing.T) {
	src := []byte(`
pipeline ffn(x: f16[T, D], w: f16[D, E]) -> f16[T, E] {
    let projected = @matmul(x, w)
    return gelu(projected)
}
`)

	bundle, err := Build(src, Options{ModuleName: "tiny_gelu"})
	if err != nil {
		t.Fatalf("build: %v", err)
	}

	if got := bundle.Artifact.EntryPoints[0].Name; got != "ffn" {
		t.Fatalf("entrypoint name = %q, want ffn", got)
	}
	if got := len(bundle.Artifact.Steps); got != 3 {
		t.Fatalf("step count = %d, want 3", got)
	}
	if got := bundle.Artifact.Steps[0].Kind; got != "matmul" {
		t.Fatalf("step[0] kind = %q, want matmul", got)
	}
	if got := bundle.Artifact.Steps[1].Kind; got != "launch_kernel" {
		t.Fatalf("step[1] kind = %q, want launch_kernel", got)
	}
	if got := bundle.Artifact.Steps[1].Kernel; got != "gelu" {
		t.Fatalf("step[1] kernel = %q, want gelu", got)
	}
	if got := bundle.Artifact.Steps[2].Kind; got != "return" {
		t.Fatalf("step[2] kind = %q, want return", got)
	}
	if got := len(bundle.Artifact.Kernels); got != 1 {
		t.Fatalf("kernel count = %d, want 1", got)
	}
	kernel := bundle.Artifact.Kernels[0]
	if kernel.Name != "gelu" {
		t.Fatalf("kernel name = %q, want gelu", kernel.Name)
	}
	if len(kernel.Body) != 2 || kernel.Body[0].Op != "gelu" || kernel.Body[1].Op != "return" {
		t.Fatalf("unexpected gelu kernel body: %+v", kernel.Body)
	}
	if kernel.Hints.Memory != "device_local" || kernel.Hints.VectorWidth != 4 {
		t.Fatalf("unexpected gelu hints: %+v", kernel.Hints)
	}
	if got := len(kernel.Variants); got != len(kernelBackendEmitters) {
		t.Fatalf("variant count = %d, want backend emitter count %d", got, len(kernelBackendEmitters))
	}
	cudaVariant := kernelVariantByBackend(t, kernel, eosartifact.BackendCUDA)
	metalVariant := kernelVariantByBackend(t, kernel, eosartifact.BackendMetal)
	if !strings.Contains(cudaVariant.Source, "tanhf") || !strings.Contains(metalVariant.Source, "tanh(") {
		t.Fatalf("expected emitted gelu backend sources, got %+v", kernel.Variants)
	}
	if got := bundle.Artifact.EntryPoints[0].Outputs[0].Type.Tensor.Shape[1]; got != "E" {
		t.Fatalf("output dim[1] = %q, want E", got)
	}
}

func TestBuildTinyLayerNormSource(t *testing.T) {
	src := []byte(`
pipeline encoder_block(x: f16[T, D], w: f16[D, D]) -> f16[T, D] {
    let projected = @matmul(x, w)
    let residual = projected + x
    return layernorm(residual)
}
`)

	bundle, err := Build(src, Options{ModuleName: "tiny_layernorm"})
	if err != nil {
		t.Fatalf("build: %v", err)
	}

	foundLayerNorm := false
	for _, kernel := range bundle.Artifact.Kernels {
		if kernel.Name != "layernorm" {
			continue
		}
		foundLayerNorm = true
		if len(kernel.Body) != 2 || kernel.Body[0].Op != "layernorm" {
			t.Fatalf("unexpected layernorm kernel body: %+v", kernel.Body)
		}
		if kernel.Hints.Memory != "workgroup_local" || !kernel.Hints.Subgroup {
			t.Fatalf("unexpected layernorm hints: %+v", kernel.Hints)
		}
		assertAllKernelVariantSources(t, kernel)
	}
	if !foundLayerNorm {
		t.Fatal("missing layernorm kernel")
	}
}

func TestBuildTinyRerankSource(t *testing.T) {
	src := []byte(sourceForPreset(PresetTinyRerank))

	bundle, err := Build(src, Options{ModuleName: "tiny_rerank"})
	if err != nil {
		t.Fatalf("build: %v", err)
	}

	if got := bundle.Artifact.EntryPoints[0].Name; got != "rerank" {
		t.Fatalf("entrypoint name = %q, want rerank", got)
	}
	if got := len(bundle.Artifact.Steps); got != 4 {
		t.Fatalf("step count = %d, want 4", got)
	}
	if bundle.Artifact.Steps[0].Kind != "launch_kernel" || bundle.Artifact.Steps[0].Kernel != "cosine" {
		t.Fatalf("unexpected rerank score step: %+v", bundle.Artifact.Steps[0])
	}
	if bundle.Artifact.Steps[1].Kind != "topk" || bundle.Artifact.Steps[1].Attributes["k"] != "2" {
		t.Fatalf("unexpected rerank topk step: %+v", bundle.Artifact.Steps[1])
	}
	if bundle.Artifact.Steps[2].Kind != "gather" {
		t.Fatalf("unexpected rerank gather step: %+v", bundle.Artifact.Steps[2])
	}
	if got := len(bundle.Artifact.EntryPoints[0].Outputs); got != 2 {
		t.Fatalf("output count = %d, want 2", got)
	}
	if got := bundle.Artifact.EntryPoints[0].Outputs[0].Name; got != "top_ids" {
		t.Fatalf("output[0].name = %q, want top_ids", got)
	}
	if got := bundle.Artifact.EntryPoints[0].Outputs[1].Name; got != "top_scores" {
		t.Fatalf("output[1].name = %q, want top_scores", got)
	}
	if got := bundle.Artifact.EntryPoints[0].Outputs[0].Type.Tensor.DType; got != "i32" {
		t.Fatalf("output[0] dtype = %q, want i32", got)
	}
	if got := strings.Join(bundle.Artifact.EntryPoints[0].Outputs[0].Type.Tensor.Shape, ","); got != "2" {
		t.Fatalf("output[0] shape = %q, want 2", got)
	}
	if got := bundle.Artifact.EntryPoints[0].Outputs[1].Type.Tensor.DType; got != "f32" {
		t.Fatalf("output[1] dtype = %q, want f32", got)
	}
	if got := strings.Join(bundle.Artifact.EntryPoints[0].Outputs[1].Type.Tensor.Shape, ","); got != "2" {
		t.Fatalf("output[1] shape = %q, want 2", got)
	}
	returnStep := bundle.Artifact.Steps[3]
	if returnStep.Kind != "return" {
		t.Fatalf("return step kind = %q, want return", returnStep.Kind)
	}
	if got := strings.Join(returnStep.Outputs, ","); got != "top_ids,top_scores" {
		t.Fatalf("return outputs = %q, want top_ids,top_scores", got)
	}
}

func TestBuildRejectsReturnValueCountMismatch(t *testing.T) {
	src := []byte(`
pipeline rerank(query: f16[D], docs: q4[N, D]) -> (top_ids: i32[2], top_scores: f32[2]) {
    let scores = cosine(query, docs)
    return topk(scores, 2)
}
`)

	_, err := Build(src, Options{ModuleName: "bad_return_count"})
	if err == nil {
		t.Fatal("expected diagnostic error")
	}
	if !strings.Contains(err.Error(), "return value count mismatch: got 1, want 2") {
		t.Fatalf("unexpected diagnostic:\n%v", err)
	}
}

func TestBuildTinySelectSource(t *testing.T) {
	src := []byte(sourceForPreset(PresetTinySelect))

	bundle, err := Build(src, Options{ModuleName: "tiny_select"})
	if err != nil {
		t.Fatalf("build: %v", err)
	}

	if got := bundle.Artifact.EntryPoints[0].Name; got != "select_scores" {
		t.Fatalf("entrypoint name = %q, want select_scores", got)
	}
	if got := len(bundle.Artifact.Steps); got != 4 {
		t.Fatalf("step count = %d, want 4", got)
	}
	if bundle.Artifact.Steps[0].Kind != "launch_kernel" || bundle.Artifact.Steps[0].Kernel != "cosine" {
		t.Fatalf("unexpected select score step: %+v", bundle.Artifact.Steps[0])
	}
	if bundle.Artifact.Steps[1].Kind != "topk" || bundle.Artifact.Steps[1].Attributes["k"] != "2" {
		t.Fatalf("unexpected select topk step: %+v", bundle.Artifact.Steps[1])
	}
	if bundle.Artifact.Steps[2].Kind != "gather" {
		t.Fatalf("unexpected select gather step: %+v", bundle.Artifact.Steps[2])
	}
	if got := bundle.Artifact.EntryPoints[0].Outputs[0].Type.Tensor.DType; got != "f32" {
		t.Fatalf("output dtype = %q, want f32", got)
	}
	if got := strings.Join(bundle.Artifact.EntryPoints[0].Outputs[0].Type.Tensor.Shape, ","); got != "2" {
		t.Fatalf("output shape = %q, want 2", got)
	}
}

func TestBuildTinyRetrieveSource(t *testing.T) {
	src := []byte(sourceForPreset(PresetTinyRetrieve))

	bundle, err := Build(src, Options{ModuleName: "tiny_retrieve"})
	if err != nil {
		t.Fatalf("build: %v", err)
	}

	if got := bundle.Artifact.EntryPoints[0].Name; got != "retrieve" {
		t.Fatalf("entrypoint name = %q, want retrieve", got)
	}
	if got := len(bundle.Artifact.Steps); got != 5 {
		t.Fatalf("step count = %d, want 5", got)
	}
	if bundle.Artifact.Steps[0].Kind != "launch_kernel" || bundle.Artifact.Steps[0].Kernel != "cosine" {
		t.Fatalf("unexpected retrieve score step: %+v", bundle.Artifact.Steps[0])
	}
	if bundle.Artifact.Steps[1].Kind != "topk" || bundle.Artifact.Steps[1].Attributes["k"] != "2" {
		t.Fatalf("unexpected retrieve topk step: %+v", bundle.Artifact.Steps[1])
	}
	if bundle.Artifact.Steps[2].Kind != "gather" || bundle.Artifact.Steps[3].Kind != "gather" {
		t.Fatalf("unexpected retrieve gather steps: %+v %+v", bundle.Artifact.Steps[2], bundle.Artifact.Steps[3])
	}
	if got := len(bundle.Artifact.EntryPoints[0].Outputs); got != 3 {
		t.Fatalf("output count = %d, want 3", got)
	}
	if got := bundle.Artifact.EntryPoints[0].Outputs[2].Name; got != "top_docs" {
		t.Fatalf("output[2].name = %q, want top_docs", got)
	}
	if got := bundle.Artifact.EntryPoints[0].Outputs[2].Type.Tensor.DType; got != "q4" {
		t.Fatalf("output[2] dtype = %q, want q4", got)
	}
	if got := strings.Join(bundle.Artifact.EntryPoints[0].Outputs[2].Type.Tensor.Shape, ","); got != "2,D" {
		t.Fatalf("output[2] shape = %q, want 2,D", got)
	}
	if got := strings.Join(bundle.Artifact.Steps[4].Outputs, ","); got != "top_ids,top_scores,top_docs" {
		t.Fatalf("return outputs = %q, want top_ids,top_scores,top_docs", got)
	}
}

func TestBuildTinyCandidatesSource(t *testing.T) {
	src := []byte(sourceForPreset(PresetTinyCandidates))

	bundle, err := Build(src, Options{ModuleName: "tiny_candidates"})
	if err != nil {
		t.Fatalf("build: %v", err)
	}

	if got := bundle.Artifact.EntryPoints[0].Name; got != "rerank_candidates" {
		t.Fatalf("entrypoint name = %q, want rerank_candidates", got)
	}
	if got := len(bundle.Artifact.Params); got != 0 {
		t.Fatalf("param count = %d, want 0", got)
	}
	if got := len(bundle.Artifact.EntryPoints[0].Inputs); got != 3 {
		t.Fatalf("input count = %d, want 3", got)
	}
	if got := len(bundle.Artifact.EntryPoints[0].Outputs); got != 3 {
		t.Fatalf("output count = %d, want 3", got)
	}
	if got := len(bundle.Artifact.Steps); got != 6 {
		t.Fatalf("step count = %d, want 6", got)
	}
	if bundle.Artifact.Steps[0].Kind != "launch_kernel" || bundle.Artifact.Steps[0].Kernel != "cosine" {
		t.Fatalf("unexpected candidate score step: %+v", bundle.Artifact.Steps[0])
	}
	if bundle.Artifact.Steps[1].Kind != "topk" || bundle.Artifact.Steps[1].Attributes["k"] != "2" {
		t.Fatalf("unexpected candidate topk step: %+v", bundle.Artifact.Steps[1])
	}
	if bundle.Artifact.Steps[2].Kind != "gather" || bundle.Artifact.Steps[3].Kind != "gather" || bundle.Artifact.Steps[4].Kind != "gather" {
		t.Fatalf("unexpected candidate gather steps: %+v", bundle.Artifact.Steps)
	}
	if got := bundle.Artifact.EntryPoints[0].Outputs[0].Name; got != "top_candidate_ids" {
		t.Fatalf("output[0].name = %q, want top_candidate_ids", got)
	}
	if got := bundle.Artifact.EntryPoints[0].Outputs[0].Type.Tensor.DType; got != "i64" {
		t.Fatalf("output[0] dtype = %q, want i64", got)
	}
	if got := bundle.Artifact.EntryPoints[0].Outputs[2].Type.Tensor.DType; got != "q4" {
		t.Fatalf("output[2] dtype = %q, want q4", got)
	}
	if got := strings.Join(bundle.Artifact.Steps[len(bundle.Artifact.Steps)-1].Outputs, ","); got != "top_candidate_ids,top_scores,top_docs" {
		t.Fatalf("return outputs = %q, want top_candidate_ids,top_scores,top_docs", got)
	}
}

func TestBuildTinyBatchCandidatesSource(t *testing.T) {
	src := []byte(sourceForPreset(PresetTinyBatchCandidates))

	bundle, err := Build(src, Options{ModuleName: "tiny_batch_candidates"})
	if err != nil {
		t.Fatalf("build: %v", err)
	}

	if got := bundle.Artifact.EntryPoints[0].Name; got != "rerank_candidates_batch" {
		t.Fatalf("entrypoint name = %q, want rerank_candidates_batch", got)
	}
	if got := len(bundle.Artifact.EntryPoints[0].Inputs); got != 3 {
		t.Fatalf("input count = %d, want 3", got)
	}
	if got := len(bundle.Artifact.EntryPoints[0].Outputs); got != 3 {
		t.Fatalf("output count = %d, want 3", got)
	}
	if got := len(bundle.Artifact.Steps); got != 6 {
		t.Fatalf("step count = %d, want 6", got)
	}
	if got := bundle.Artifact.EntryPoints[0].Outputs[0].Type.Tensor.DType; got != "i64" {
		t.Fatalf("output[0] dtype = %q, want i64", got)
	}
	if got := strings.Join(bundle.Artifact.EntryPoints[0].Outputs[0].Type.Tensor.Shape, ","); got != "Q,2" {
		t.Fatalf("output[0] shape = %q, want Q,2", got)
	}
	if got := bundle.Artifact.EntryPoints[0].Outputs[1].Type.Tensor.DType; got != "f32" {
		t.Fatalf("output[1] dtype = %q, want f32", got)
	}
	if got := strings.Join(bundle.Artifact.EntryPoints[0].Outputs[1].Type.Tensor.Shape, ","); got != "Q,2" {
		t.Fatalf("output[1] shape = %q, want Q,2", got)
	}
	if got := bundle.Artifact.EntryPoints[0].Outputs[2].Type.Tensor.DType; got != "q4" {
		t.Fatalf("output[2] dtype = %q, want q4", got)
	}
	if got := strings.Join(bundle.Artifact.EntryPoints[0].Outputs[2].Type.Tensor.Shape, ","); got != "Q,2,D" {
		t.Fatalf("output[2] shape = %q, want Q,2,D", got)
	}
}

func TestBuildTinyPackedCandidatesSource(t *testing.T) {
	src := []byte(sourceForPreset(PresetTinyPackedCandidates))

	bundle, err := Build(src, Options{ModuleName: "tiny_packed_candidates"})
	if err != nil {
		t.Fatalf("build: %v", err)
	}

	if got := bundle.Artifact.EntryPoints[0].Name; got != "rerank_candidates_packed" {
		t.Fatalf("entrypoint name = %q, want rerank_candidates_packed", got)
	}
	if got := len(bundle.Artifact.Steps); got != 7 {
		t.Fatalf("step count = %d, want 7", got)
	}
	if got := bundle.Artifact.Steps[5].Kind; got != "pack_candidates" {
		t.Fatalf("pack step kind = %q, want pack_candidates", got)
	}
	if got := bundle.Artifact.EntryPoints[0].Outputs[0].Type.Kind; got != "candidate_pack" {
		t.Fatalf("output kind = %q, want candidate_pack", got)
	}
	if got := strings.Join(bundle.Artifact.EntryPoints[0].Outputs[0].Type.CandidatePack.Shape, ","); got != "2,D" {
		t.Fatalf("output shape = %q, want 2,D", got)
	}
}

func TestBuildBatchedPackedCandidatesSource(t *testing.T) {
	src := []byte(`
pipeline rerank_candidates_packed_batch(queries: f16[Q, D], docs: q4[Q, N, D], candidate_ids: i64[Q, N]) -> candidate_pack[Q, 2, D] {
    let scores = cosine(queries, docs)
    let top_indices = topk(scores, 2)
    let top_candidate_ids = gather(candidate_ids, top_indices)
    let top_scores = gather(scores, top_indices)
    let top_docs = gather(docs, top_indices)
    return pack_candidates(top_candidate_ids, top_scores, top_docs)
}
`)

	bundle, err := Build(src, Options{ModuleName: "packed_batch"})
	if err != nil {
		t.Fatalf("build: %v", err)
	}

	if got := bundle.Artifact.EntryPoints[0].Name; got != "rerank_candidates_packed_batch" {
		t.Fatalf("entrypoint name = %q, want rerank_candidates_packed_batch", got)
	}
	if got := bundle.Artifact.EntryPoints[0].Outputs[0].Type.Kind; got != "candidate_pack" {
		t.Fatalf("output kind = %q, want candidate_pack", got)
	}
	if got := strings.Join(bundle.Artifact.EntryPoints[0].Outputs[0].Type.CandidatePack.Shape, ","); got != "Q,2,D" {
		t.Fatalf("output shape = %q, want Q,2,D", got)
	}
}

func TestBuildDirectQuantizedDotSource(t *testing.T) {
	src := []byte(`
pipeline score(query: f16[D], docs: q4[N, D]) -> f32[N] {
    return dot(query, docs)
}
`)

	bundle, err := Build(src, Options{ModuleName: "dot_score"})
	if err != nil {
		t.Fatalf("build: %v", err)
	}
	if got := len(bundle.Artifact.Kernels); got != 1 {
		t.Fatalf("kernel count = %d, want 1", got)
	}
	kernel := bundle.Artifact.Kernels[0]
	if kernel.Name != "dot" {
		t.Fatalf("kernel name = %q, want dot", kernel.Name)
	}
	if kernel.Inputs[1].Type.Tensor == nil || kernel.Inputs[1].Type.Tensor.DType != "q4" {
		t.Fatalf("docs input dtype = %+v, want q4", kernel.Inputs[1].Type)
	}
}

func TestBuildRejectsUnknownCallableWithSpan(t *testing.T) {
	src := []byte(`
pipeline bad(x: f16[T, D]) -> f16[T, D] {
    return nope(x)
}
`)

	_, err := Build(src, Options{ModuleName: "bad"})
	if err == nil {
		t.Fatal("expected diagnostic error")
	}
	if !strings.Contains(err.Error(), `error:3:12: unknown callable "nope"`) {
		t.Fatalf("unexpected diagnostic:\n%v", err)
	}
}

func TestBuildRejectsPipelineCalls(t *testing.T) {
	src := []byte(`
pipeline inner(x: f16[T, D]) -> f16[T, D] {
    return x
}

pipeline outer(x: f16[T, D]) -> f16[T, D] {
    return inner(x)
}
`)

	_, err := Build(src, Options{ModuleName: "bad"})
	if err == nil {
		t.Fatal("expected diagnostic error")
	}
	if !strings.Contains(err.Error(), "pipeline calls are not supported yet: inner") {
		t.Fatalf("unexpected diagnostic:\n%v", err)
	}
}

func TestBuildRejectsMatmulShapeMismatch(t *testing.T) {
	src := []byte(`
param w: f16[E, E] @weight("weights/w")

pipeline bad(x: f16[T, D]) -> f16[T, E] {
    return @matmul(x, w)
}
`)

	_, err := Build(src, Options{ModuleName: "bad"})
	if err == nil {
		t.Fatal("expected diagnostic error")
	}
	if !strings.Contains(err.Error(), "@matmul inner dimensions mismatch: D vs E") {
		t.Fatalf("unexpected diagnostic:\n%v", err)
	}
}

func TestBuildNumericLiteralScalarBinary(t *testing.T) {
	src := []byte(`
pipeline shifted(x: f16[T, D]) -> f16[T, D] {
    return x + 1
}
`)

	bundle, err := Build(src, Options{ModuleName: "shifted"})
	if err != nil {
		t.Fatalf("build: %v", err)
	}
	found := false
	for _, kernel := range bundle.Artifact.Kernels {
		for _, op := range kernel.Body {
			if op.Op == "scalar_binary" && op.Attributes["op"] == "+" && op.Attributes["scalar"] == "1" && op.Attributes["side"] == "rhs" {
				found = true
			}
		}
	}
	if !found {
		t.Fatalf("expected scalar_binary kernel op for x + 1, kernels: %+v", bundle.Artifact.Kernels)
	}
}

func TestBuildEmitsPromotedDequantKernelVariants(t *testing.T) {
	src := []byte(`
kernel qdequant(x: q4[T, D]) -> f16[T, D] {
    return dequant(x)
}

pipeline deq(x: q4[T, D]) -> f16[T, D] {
    return qdequant(x)
}
`)

	bundle, err := Build(src, Options{ModuleName: "deq"})
	if err != nil {
		t.Fatalf("build: %v", err)
	}
	if got := len(bundle.Artifact.Kernels); got != 1 {
		t.Fatalf("kernel count = %d, want 1", got)
	}
	kernel := bundle.Artifact.Kernels[0]
	if kernel.Name != "qdequant" {
		t.Fatalf("kernel name = %q, want qdequant", kernel.Name)
	}
	if got := len(kernel.Variants); got != len(kernelBackendEmitters) {
		t.Fatalf("variant count = %d, want backend emitter count %d", got, len(kernelBackendEmitters))
	}
	cudaVariant := kernelVariantByBackend(t, kernel, eosartifact.BackendCUDA)
	metalVariant := kernelVariantByBackend(t, kernel, eosartifact.BackendMetal)
	if !strings.Contains(cudaVariant.Source, "_cuda(") || !strings.Contains(metalVariant.Source, "_metal(") {
		t.Fatalf("expected emitted CUDA and Metal dequant sources, got %+v", kernel.Variants)
	}
}

func TestBuildOmniRetrievalDistillExample(t *testing.T) {
	src, err := os.ReadFile("../examples/omni_retrieval_distill.eos")
	if err != nil {
		t.Fatalf("read example: %v", err)
	}
	bundle, err := Build(src, Options{ModuleName: "omni_retrieval_distill"})
	if err != nil {
		t.Fatalf("build omni example: %v", err)
	}
	params := map[string]eosartifact.Param{}
	for _, param := range bundle.Artifact.Params {
		params[param.Name] = param
	}
	tokenEmbedding, ok := params["token_embedding"]
	if !ok {
		t.Fatalf("missing token_embedding param in %+v", bundle.Artifact.Params)
	}
	if tokenEmbedding.Type.Tensor == nil || tokenEmbedding.Type.Tensor.DType != "q1" {
		t.Fatalf("token_embedding dtype = %+v, want q1", tokenEmbedding.Type)
	}
	if !tokenEmbedding.Trainable {
		t.Fatalf("token_embedding should be trainable")
	}
	if anchor, ok := params["teacher_anchor"]; !ok || anchor.Trainable {
		t.Fatalf("teacher_anchor should exist and be frozen (not trainable): %+v", anchor)
	}
	entries := map[string]bool{}
	for _, entry := range bundle.Artifact.EntryPoints {
		entries[entry.Name] = true
	}
	for _, want := range []string{"encode_student", "maxsim_score", "maxsim_batch", "distill"} {
		if !entries[want] {
			t.Fatalf("missing entrypoint %q in %v", want, entries)
		}
	}
	ops := map[string]bool{}
	scalarAttrs := []map[string]string{}
	for _, kernel := range bundle.Artifact.Kernels {
		for _, op := range kernel.Body {
			ops[op.Op] = true
			if op.Op == "scalar_binary" {
				scalarAttrs = append(scalarAttrs, op.Attributes)
			}
		}
	}
	for _, want := range []string{"tanh", "sign_ste", "token_interact", "maxsim", "retention_loss", "scalar_binary"} {
		if !ops[want] {
			t.Fatalf("missing kernel op %q, got %v", want, ops)
		}
	}
	foundLHS := false
	foundConstRHS := false
	for _, attrs := range scalarAttrs {
		if attrs["op"] == "*" && attrs["scalar"] == "0.35" && attrs["side"] == "lhs" {
			foundLHS = true
		}
		if attrs["op"] == "*" && attrs["scalar"] == "0.35" && attrs["side"] == "rhs" {
			foundConstRHS = true
		}
	}
	if !foundLHS {
		t.Fatalf("expected scalar_binary lhs const attrs, got %v", scalarAttrs)
	}
	if !foundConstRHS {
		t.Fatalf("expected scalar_binary rhs const attrs, got %v", scalarAttrs)
	}
	foundTemp := false
	for _, op := range bundle.MIR.Ops {
		if op.Callee == "scalar_binary" && len(op.Inputs) == 2 && strings.Contains(op.Inputs[0], "_lhs_") {
			foundTemp = true
		}
	}
	if !foundTemp {
		t.Fatalf("expected MIR scalar_binary op with materialized lhs temp, ops: %+v", bundle.MIR.Ops)
	}
}

func TestBuildConstDiagnostics(t *testing.T) {
	badType := []byte("const bad_w: i32 = 0.5\npipeline p(x: f32[T, D]) -> f32[T, D] { return x }\n")
	_, err := Build(badType, Options{ModuleName: "bad_const_type"})
	if err == nil {
		t.Fatal("expected diagnostic for non-scalar const type")
	}
	if !strings.Contains(err.Error(), "bad_w") || !strings.Contains(err.Error(), "f16 or f32") {
		t.Fatalf("unexpected const type diagnostic:\n%v", err)
	}
	for _, srcText := range []string{
		"const bad_w = 1e999\npipeline p(x: f32[T, D]) -> f32[T, D] { return x }\n",
		"const bad_w = inf\npipeline p(x: f32[T, D]) -> f32[T, D] { return x }\n",
	} {
		if _, err := Build([]byte(srcText), Options{ModuleName: "bad_const_value"}); err == nil {
			t.Fatalf("expected diagnostic for non-finite const value in %q", srcText)
		}
	}
}

func TestBuildRejectsFractionalDimension(t *testing.T) {
	src := []byte(`
pipeline bad(x: f32[1.5]) -> f32[1.5] {
    return x
}
`)
	_, err := Build(src, Options{ModuleName: "bad_dim"})
	if err == nil {
		t.Fatal("expected diagnostic for fractional dimension f32[1.5]")
	}
	if !strings.Contains(err.Error(), "1.5") && !strings.Contains(err.Error(), "dimension") {
		t.Fatalf("unexpected fractional dimension diagnostic:\n%v", err)
	}
}

func TestBuildRejectsInvalidRetrievalOps(t *testing.T) {
	cases := []struct {
		name string
		src  string
		want string
	}{
		{"token_rank", "pipeline bad(x: f32[T]) -> f32[T] { return token_interact(x) }", "token_interact"},
		{"maxsim_dim", "pipeline bad(q: f32[Tq, D], d: f32[Td, E]) -> f32[1] { return maxsim(q, d) }", "maxsim"},
		{"retention_shape", "pipeline bad(s: f32[T, D], a: f32[T, E]) -> f32[1] { return retention_loss(s, a) }", "retention_loss"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Build([]byte(tc.src), Options{ModuleName: "bad_" + tc.name})
			if err == nil {
				t.Fatal("expected diagnostic")
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("diagnostic does not mention %q:\n%v", tc.want, err)
			}
		})
	}
}

func TestBuildScalarAndNestedBinaryExpressions(t *testing.T) {
	builds := []string{
		"pipeline p(x: f32[T, D]) -> f32[T, D] { return x * 0.5 }",
		"pipeline p(x: f32[T, D]) -> f32[T, D] { return 0.5 * x }",
		"pipeline p(x: f32[T, D]) -> f32[T, D] { return x + 0.5 }",
		"pipeline p(x: f32[T, D]) -> f32[T, D] { return x - 0.5 }",
		"pipeline p(x: f32[T, D]) -> f32[T, D] { return x / 0.5 }",
		"const w: f32 = 0.25\npipeline p(x: f32[T, D]) -> f32[T, D] { return w * x }",
		"const w = 0.25\npipeline p(x: f32[T, D]) -> f32[T, D] { return x * w }",
		"pipeline p(pos: f32[T, D], neg: f32[T, D]) -> f32[T, D] { return (pos - neg) * 0.5 }",
		"const hybrid_w: f32 = 0.35\npipeline p(s_lex: f32[T, D], s_sem: f32[T, D]) -> f32[T, D] { return s_lex + hybrid_w * s_sem }",
		"const w: f32 = 0.5\nkernel scaled(x: f32[T, D]) -> f32[T, D] { return x * w }\npipeline p(x: f32[T, D]) -> f32[T, D] { return scaled(x) }",
	}
	for i, srcText := range builds {
		if _, err := Build([]byte(srcText), Options{ModuleName: "scalar_build"}); err != nil {
			t.Fatalf("build %d %q: %v", i, srcText, err)
		}
	}
}

func TestRuntimeScalarAndNestedBinaryExpressions(t *testing.T) {
	nested := []byte(`
pipeline blend(pos: f32[T, D], neg: f32[T, D]) -> f32[T, D] {
    return (pos - neg) * 0.5
}
`)
	bundle, err := Build(nested, Options{ModuleName: "nested_blend"})
	if err != nil {
		t.Fatalf("build nested: %v", err)
	}
	result := executePipeline(t, bundle, "blend", nil, map[string]any{
		"pos": backend.NewTensorF32([]int{1, 2}, []float32{2, 4}),
		"neg": backend.NewTensorF32([]int{1, 2}, []float32{1, 1}),
	})
	assertResultTensorClose(t, result, []int{1, 2}, []float32{0.5, 1.5})

	fusedSrc := []byte(`
const hybrid_w: f32 = 0.35
pipeline fused(s_lex: f32[T, D], s_sem: f32[T, D]) -> f32[T, D] {
    return s_lex + hybrid_w * s_sem
}
`)
	bundle, err = Build(fusedSrc, Options{ModuleName: "nested_fused"})
	if err != nil {
		t.Fatalf("build fused: %v", err)
	}
	result = executePipeline(t, bundle, "fused", nil, map[string]any{
		"s_lex": backend.NewTensorF32([]int{1, 2}, []float32{1, 1}),
		"s_sem": backend.NewTensorF32([]int{1, 2}, []float32{10, 20}),
	})
	assertResultTensorClose(t, result, []int{1, 2}, []float32{4.5, 8})
}

func TestRuntimeTanhSignSteTokenInteract(t *testing.T) {
	tanhSrc := []byte(`
pipeline act(x: f32[T, D]) -> f32[T, D] { return tanh(x) }
`)
	bundle, err := Build(tanhSrc, Options{ModuleName: "tanh_act"})
	if err != nil {
		t.Fatalf("build tanh: %v", err)
	}
	result := executePipeline(t, bundle, "act", nil, map[string]any{
		"x": backend.NewTensorF32([]int{1, 3}, []float32{0, 1, -1}),
	})
	assertResultTensorClose(t, result, []int{1, 3}, []float32{0, float32(math.Tanh(1)), float32(math.Tanh(-1))})

	signSrc := []byte(`
pipeline sgn(x: f32[D]) -> f32[D] { return sign_ste(x) }
`)
	bundle, err = Build(signSrc, Options{ModuleName: "sign_act"})
	if err != nil {
		t.Fatalf("build sign_ste: %v", err)
	}
	result = executePipeline(t, bundle, "sgn", nil, map[string]any{
		"x": backend.NewTensorF32([]int{3}, []float32{-2, 0, 3}),
	})
	assertResultTensorClose(t, result, []int{3}, []float32{-1, 1, 1})

	interactSrc := []byte(`
pipeline interact(x: f32[T, D]) -> f32[T, D] { return token_interact(x) }
`)
	bundle, err = Build(interactSrc, Options{ModuleName: "interact"})
	if err != nil {
		t.Fatalf("build token_interact: %v", err)
	}
	result = executePipeline(t, bundle, "interact", nil, map[string]any{
		"x": backend.NewTensorF32([]int{2, 3}, []float32{1, 2, 3, 4, 5, 6}),
	})
	assertResultTensorClose(t, result, []int{2, 3}, []float32{0, 0, 0, 8, 15, 6})

	interactBatchSrc := []byte(`
pipeline interact_batch(x: f32[B, T, D]) -> f32[B, T, D] { return token_interact(x) }
`)
	bundle, err = Build(interactBatchSrc, Options{ModuleName: "interact_batch"})
	if err != nil {
		t.Fatalf("build token_interact batch: %v", err)
	}
	result = executePipeline(t, bundle, "interact_batch", nil, map[string]any{
		"x": backend.NewTensorF32([]int{1, 2, 2}, []float32{1, 2, 3, 4}),
	})
	assertResultTensorClose(t, result, []int{1, 2, 2}, []float32{0, 0, 6, 4})
}

func TestRuntimeMaxsimAndRetentionLoss(t *testing.T) {
	maxsimSrc := []byte(`
pipeline sim(q_tok: f32[Tq, D], d_tok: f32[Td, D]) -> f32[1] { return maxsim(q_tok, d_tok) }
`)
	bundle, err := Build(maxsimSrc, Options{ModuleName: "maxsim_score"})
	if err != nil {
		t.Fatalf("build maxsim: %v", err)
	}
	result := executePipeline(t, bundle, "sim", nil, map[string]any{
		"q_tok": backend.NewTensorF32([]int{2, 2}, []float32{1, 0, 0, 1}),
		"d_tok": backend.NewTensorF32([]int{3, 2}, []float32{1, 0, 0, 2, 1, 1}),
	})
	assertResultTensorClose(t, result, []int{1}, []float32{1.5})

	maxsimBatchSrc := []byte(`
pipeline sim_batch(queries: f32[Q, Tq, D], docs: f32[N, Td, D]) -> f32[Q, N] { return maxsim(queries, docs) }
`)
	bundle, err = Build(maxsimBatchSrc, Options{ModuleName: "maxsim_batch"})
	if err != nil {
		t.Fatalf("build maxsim batch: %v", err)
	}
	result = executePipeline(t, bundle, "sim_batch", nil, map[string]any{
		"queries": backend.NewTensorF32([]int{2, 1, 2}, []float32{1, 0, 0, 1}),
		"docs":    backend.NewTensorF32([]int{2, 2, 2}, []float32{1, 0, 0, 1, 2, 0, 0, 0}),
	})
	assertResultTensorClose(t, result, []int{2, 2}, []float32{1, 2, 1, 0})

	retentionSrc := []byte(`
pipeline retain(student: f32[T, D], anchor: f32[T, D]) -> f32[1] { return retention_loss(student, anchor) }
`)
	bundle, err = Build(retentionSrc, Options{ModuleName: "retain"})
	if err != nil {
		t.Fatalf("build retention_loss: %v", err)
	}
	result = executePipeline(t, bundle, "retain", nil, map[string]any{
		"student": backend.NewTensorF32([]int{2, 2}, []float32{1, 2, 3, 4}),
		"anchor":  backend.NewTensorF32([]int{2, 2}, []float32{0, 2, 1, 0}),
	})
	assertResultTensorClose(t, result, []int{1}, []float32{10.5})
}

func TestRuntimeQ1GatherDequant(t *testing.T) {
	src := []byte(`
pipeline q1_deq(table: q1[V, D], tokens: i32[T]) -> f16[T, D] {
    let gathered = gather(table, tokens)
    return dequant(gathered)
}
`)
	bundle, err := Build(src, Options{ModuleName: "q1_deq"})
	if err != nil {
		t.Fatalf("build q1 gather/dequant: %v", err)
	}
	if got := bundle.Artifact.EntryPoints[0].Outputs[0].Type.Tensor.DType; got != "f16" {
		t.Fatalf("q1 dequant output dtype = %q, want f16", got)
	}
	result := executePipeline(t, bundle, "q1_deq", nil, map[string]any{
		"table":  &backend.Tensor{DType: "q1", Shape: []int{3, 2}, F32: []float32{1, 2, 3, 4, 5, 6}},
		"tokens": backend.NewTensorI32([]int{2}, []int32{2, 0}),
	})
	assertResultTensorClose(t, result, []int{2, 2}, []float32{5, 6, 1, 2})
}

func executePipeline(t *testing.T, bundle *Bundle, entry string, weights map[string]backend.WeightBinding, inputs map[string]any) backend.Result {
	t.Helper()
	kind := eosartifact.BackendMetal
	compiled, err := backend.CompileVariants(bundle.Artifact, kind)
	if err != nil {
		t.Fatalf("compile variants: %v", err)
	}
	dispatch := func(_ context.Context, kernel eosartifact.Kernel, args []*backend.Tensor) (backend.KernelDispatchResult, error) {
		ck, ok := compiled[kernel.Name]
		if !ok {
			return backend.KernelDispatchResult{}, fmt.Errorf("kernel %q is not compiled", kernel.Name)
		}
		prog, err := backend.CompileNativeKernelProgram(kind, kernel, ck)
		if err != nil {
			return backend.KernelDispatchResult{}, err
		}
		out, err := prog.Run(args)
		if err != nil {
			return backend.KernelDispatchResult{}, err
		}
		return backend.KernelDispatchResult{Outputs: out, VariantEntry: ck.Entry, SourceHash: ck.SourceHash}, nil
	}
	result, err := backend.ExecuteSymbolic(context.Background(), bundle.Artifact, weights, compiled, dispatch, nil, kind, backend.Request{Entry: entry, Inputs: inputs})
	if err != nil {
		t.Fatalf("execute %q: %v", entry, err)
	}
	return result
}

func assertResultTensorClose(t *testing.T, result backend.Result, wantShape []int, want []float32) {
	t.Helper()
	value, ok := result.Outputs["result"]
	if !ok {
		t.Fatalf("missing result output, outputs: %+v", result.Outputs)
	}
	tensor, ok := value.Data.(*backend.Tensor)
	if !ok {
		t.Fatalf("result type = %T, want *backend.Tensor", value.Data)
	}
	if len(tensor.Shape) != len(wantShape) {
		t.Fatalf("result shape = %v, want %v", tensor.Shape, wantShape)
	}
	for i := range wantShape {
		if tensor.Shape[i] != wantShape[i] {
			t.Fatalf("result shape = %v, want %v", tensor.Shape, wantShape)
		}
	}
	if len(tensor.F32) != len(want) {
		t.Fatalf("result values = %v, want %v", tensor.F32, want)
	}
	for i, w := range want {
		if math.Abs(float64(tensor.F32[i]-w)) > 1e-5 {
			t.Fatalf("result[%d] = %v, want %v (all: %v)", i, tensor.F32[i], w, tensor.F32)
		}
	}
}

func kernelVariantByBackend(t *testing.T, kernel eosartifact.Kernel, kind eosartifact.BackendKind) eosartifact.KernelVariant {
	t.Helper()
	for _, variant := range kernel.Variants {
		if variant.Backend == kind {
			return variant
		}
	}
	t.Fatalf("missing variant for backend %q in %+v", kind, kernel.Variants)
	return eosartifact.KernelVariant{}
}

func assertAllKernelVariantSources(t *testing.T, kernel eosartifact.Kernel) {
	t.Helper()
	if len(kernel.Variants) != len(kernelBackendEmitters) {
		t.Fatalf("variant count = %d, want backend emitter count %d", len(kernel.Variants), len(kernelBackendEmitters))
	}
	for _, variant := range kernel.Variants {
		if variant.Source == "" {
			t.Fatalf("source for backend %q is empty in %+v", variant.Backend, kernel.Variants)
		}
	}
}

func containsString(items []string, want string) bool {
	for _, item := range items {
		if item == want {
			return true
		}
	}
	return false
}

func TestBuildRejectsScoreShapeMismatch(t *testing.T) {
	src := []byte(`
pipeline bad(query: f16[D], docs: f16[N, E]) -> f32[N] {
    return cosine(query, docs)
}
`)

	_, err := Build(src, Options{ModuleName: "bad_score"})
	if err == nil {
		t.Fatal("expected diagnostic error")
	}
	if !strings.Contains(err.Error(), "cosine dimension mismatch: query D vs docs E") {
		t.Fatalf("unexpected diagnostic:\n%v", err)
	}
}

func TestBuildRejectsTopKNonLiteralLimit(t *testing.T) {
	src := []byte(`
pipeline rerank(scores: f32[N], k: i32[1]) -> i32[2] {
    return topk(scores, k)
}
`)

	_, err := Build(src, Options{ModuleName: "bad_topk"})
	if err == nil {
		t.Fatal("expected diagnostic error")
	}
	if !strings.Contains(err.Error(), "topk requires a positive integer literal limit") {
		t.Fatalf("unexpected diagnostic:\n%v", err)
	}
}

func TestBuildMoECodingLoRAExample(t *testing.T) {
	src, err := os.ReadFile("../examples/moe_coding_lora.eos")
	if err != nil {
		t.Fatalf("read example: %v", err)
	}
	bundle, err := Build(src, Options{ModuleName: "moe_coding_lora"})
	if err != nil {
		t.Fatalf("build moe coding lora example: %v", err)
	}
	params := map[string]eosartifact.Param{}
	for _, param := range bundle.Artifact.Params {
		params[param.Name] = param
	}
	class1Base, ok := params["class1_base"]
	if !ok || class1Base.Type.Tensor == nil || class1Base.Type.Tensor.DType != "tq3" || class1Base.Trainable {
		t.Fatalf("class1_base should be frozen tq3: %+v", class1Base)
	}
	class2Base, ok := params["class2_base"]
	if !ok || class2Base.Type.Tensor == nil || class2Base.Type.Tensor.DType != "q4" || class2Base.Trainable {
		t.Fatalf("class2_base should be frozen q4: %+v", class2Base)
	}
	if adapter, ok := params["class1_lora_a"]; !ok || !adapter.Trainable {
		t.Fatalf("class1_lora_a should exist and be trainable: %+v", adapter)
	}
	sourceParams := map[string]*syntax.ParamDecl{}
	for _, decl := range bundle.Source.Decls {
		if param, ok := decl.(*syntax.ParamDecl); ok {
			sourceParams[param.Name] = param
		}
	}
	if param := sourceParams["class1_base"]; param == nil || param.QuantScheme != "tq3" || !param.Frozen {
		t.Fatalf("class1_base source param should be frozen tq3: %+v", param)
	}
	if param := sourceParams["class2_base"]; param == nil || param.QuantScheme != "q4" || !param.Frozen {
		t.Fatalf("class2_base source param should be frozen q4: %+v", param)
	}
	if param := sourceParams["class1_lora_a"]; param == nil || !param.HasLoRA || param.LoRARank != 16 || param.LoRAAlpha != 32 {
		t.Fatalf("class1_lora_a source param should carry lora(16, 32): %+v", param)
	}
	entries := map[string]bool{}
	for _, entry := range bundle.Artifact.EntryPoints {
		entries[entry.Name] = true
	}
	for _, want := range []string{"adapt_class1", "adapt_class2", "adapt_quant_ste", "coding_expert", "route_experts", "kl_retention"} {
		if !entries[want] {
			t.Fatalf("missing entrypoint %q in %v", want, entries)
		}
	}
	kernelKinds := map[string]string{}
	for _, kernel := range bundle.Artifact.Kernels {
		for _, op := range kernel.Body {
			kernelKinds[op.Op] = string(op.Kind)
		}
	}
	for opName, wantKind := range map[string]string{
		"softcap_swiglu":    "pointwise",
		"lora_linear":       "builtin",
		"routed_topk":       "reduce",
		"kl_retention_loss": "reduce",
	} {
		if got := kernelKinds[opName]; got != wantKind {
			t.Fatalf("kernel op %q kind = %q, want %q (ops: %v)", opName, got, wantKind, kernelKinds)
		}
	}
	mirKinds := map[string]string{}
	for _, op := range bundle.MIR.Ops {
		mirKinds[op.Callee] = string(op.Kind)
	}
	for callee, wantKind := range map[string]string{
		"softcap_swiglu":    "pointwise",
		"lora_linear":       "matmul",
		"routed_topk":       "reduce",
		"kl_retention_loss": "reduce",
	} {
		if got := mirKinds[callee]; got != wantKind {
			t.Fatalf("MIR op %q kind = %q, want %q (ops: %v)", callee, got, wantKind, mirKinds)
		}
	}
}

func TestBuildMoELoRAQuantNumericLiterals(t *testing.T) {
	builds := []string{
		"pipeline p(gate: f32[T, W], up: f32[T, W]) -> f32[T, W] { return softcap_swiglu(gate, up, 50.0, 50.0) }",
		"pipeline p(x: f32[T, D], base_w: q4[Out, D], lora_a: f16[16, D], lora_b: f16[Out, 16]) -> f32[T, Out] { return lora_linear(x, base_w, lora_a, lora_b, 2.0) }",
		"pipeline p(logits: f32[T, E], bias: f32[E]) -> f32[T, 2] { return routed_topk(logits, bias, 2, 1.0) }",
		"const experts_k = 2\npipeline p(logits: f32[T, E], bias: f32[E]) -> f32[T, 2] { return routed_topk(logits, bias, experts_k, 1.0) }",
		"pipeline p(student: f32[T, V], anchor: f32[T, V]) -> f32[1] { return kl_retention_loss(student, anchor, 2.0) }",
		"kernel k(gate: f32[T, W], up: f32[T, W]) -> f32[T, W] { return softcap_swiglu(gate, up, 50.0, 50.0) }\npipeline p(gate: f32[T, W], up: f32[T, W]) -> f32[T, W] { return k(gate, up) }",
	}
	for i, srcText := range builds {
		if _, err := Build([]byte(srcText), Options{ModuleName: "moe_numeric"}); err != nil {
			t.Fatalf("build %d %q: %v", i, srcText, err)
		}
	}
}

func TestBuildRejectsMoELoRAQuantMismatches(t *testing.T) {
	cases := []struct {
		name string
		src  string
		want string
	}{
		{"softcap_shape", "pipeline bad(gate: f32[T, W], up: f32[T, V]) -> f32[T, W] { return softcap_swiglu(gate, up, 50.0, 50.0) }", "softcap_swiglu"},
		{"softcap_dtype", "pipeline bad(gate: f32[T, W], up: f16[T, W]) -> f32[T, W] { return softcap_swiglu(gate, up, 50.0, 50.0) }", "softcap_swiglu"},
		{"softcap_cap_tensor", "pipeline bad(gate: f32[T, W], up: f32[T, W], cap: f32[T, W]) -> f32[T, W] { return softcap_swiglu(gate, up, cap, 50.0) }", "softcap_swiglu"},
		{"lora_base_dtype", "pipeline bad(x: f32[T, D], base_w: i32[Out, D], lora_a: f16[16, D], lora_b: f16[Out, 16]) -> f32[T, Out] { return lora_linear(x, base_w, lora_a, lora_b, 1.0) }", "lora_linear"},
		{"lora_base_inner", "pipeline bad(x: f32[T, D], base_w: q4[Out, E], lora_a: f16[16, D], lora_b: f16[Out, 16]) -> f32[T, Out] { return lora_linear(x, base_w, lora_a, lora_b, 1.0) }", "lora_linear"},
		{"lora_a_inner", "pipeline bad(x: f32[T, D], base_w: q4[Out, D], lora_a: f16[16, E], lora_b: f16[Out, 16]) -> f32[T, Out] { return lora_linear(x, base_w, lora_a, lora_b, 1.0) }", "lora_linear"},
		{"lora_rank", "pipeline bad(x: f32[T, D], base_w: tq3[Out, D], lora_a: f16[16, D], lora_b: f16[Out, 8]) -> f32[T, Out] { return lora_linear(x, base_w, lora_a, lora_b, 1.0) }", "lora_linear"},
		{"lora_output", "pipeline bad(x: f32[T, D], base_w: q4[Out, D], lora_a: f16[16, D], lora_b: f16[Other, 16]) -> f32[T, Out] { return lora_linear(x, base_w, lora_a, lora_b, 1.0) }", "lora_linear"},
		{"lora_scale_tensor", "pipeline bad(x: f32[T, D], base_w: q4[Out, D], lora_a: f16[16, D], lora_b: f16[Out, 16], scale: f32[T, D]) -> f32[T, Out] { return lora_linear(x, base_w, lora_a, lora_b, scale) }", "lora_linear"},
		{"routed_bias_dim", "pipeline bad(logits: f32[T, E], bias: f32[X]) -> f32[T, 2] { return routed_topk(logits, bias, 2, 1.0) }", "routed_topk"},
		{"routed_k_too_large", "pipeline bad(logits: f32[T, 4], bias: f32[4]) -> f32[T, 8] { return routed_topk(logits, bias, 8, 1.0) }", "routed_topk"},
		{"routed_k_zero", "pipeline bad(logits: f32[T, E], bias: f32[E]) -> f32[T, 1] { return routed_topk(logits, bias, 0, 1.0) }", "routed_topk"},
		{"routed_scale_tensor", "pipeline bad(logits: f32[T, E], bias: f32[E], scale: f32[T, E]) -> f32[T, 2] { return routed_topk(logits, bias, 2, scale) }", "routed_topk"},
		{"kl_shape", "pipeline bad(student: f32[T, V], anchor: f32[T, W]) -> f32[1] { return kl_retention_loss(student, anchor, 2.0) }", "kl_retention_loss"},
		{"kl_temperature_zero", "pipeline bad(student: f32[T, V], anchor: f32[T, V]) -> f32[1] { return kl_retention_loss(student, anchor, 0.0) }", "kl_retention_loss"},
		{"kl_temperature_negative", "pipeline bad(student: f32[T, V], anchor: f32[T, V]) -> f32[1] { return kl_retention_loss(student, anchor, -1.0) }", "kl_retention_loss"},
		{"routed_k_negative", "pipeline bad(logits: f32[T, E], bias: f32[E]) -> f32[T, 1] { return routed_topk(logits, bias, -1, 1.0) }", "routed_topk"},
		{"kl_temperature_tensor", "pipeline bad(student: f32[T, V], anchor: f32[T, V], temperature: f32[T, V]) -> f32[1] { return kl_retention_loss(student, anchor, temperature) }", "kl_retention_loss"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Build([]byte(tc.src), Options{ModuleName: "bad_" + tc.name})
			if err == nil {
				t.Fatal("expected diagnostic")
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("diagnostic does not mention %q:\n%v", tc.want, err)
			}
		})
	}
}

func TestBuildRejectsModelForms(t *testing.T) {
	body := func(stmts string) string {
		return "pipeline p(x: f32[4]) -> f32[4] {\n" + stmts + "\n}"
	}
	tests := []struct{ src, want string }{
		{`config cfg { H: int = "hidden_size" }`, "`config`"},
		{`block f(x: f32[4]) -> f32[4] { return x }`, "`block`"},
		{`state s: cell f32[4]`, "`state`"},
		{`param w[i in 0..2]: f16[4] @weight("w.{i}")`, "indexed `param`"},
		{`param w: f16[cfg.H] @weight("w")`, "a shape expression"},
		{`kernel k(x: f32[2 * 2]) -> f32[4] { return x }`, "a shape expression"},
		{`kernel k(x: f32[4]) -> f32[cfg.H] { return x }`, "a shape expression"},
		{`const c = 2 * 3`, "a const expression"},
		{`const c = [1, 2]`, "a const expression"},
		{`const c = 1e-5`, "an exponent number"},
		{`const c = inf`, "`inf`"},
		{body("var y = x\nreturn y"), "`var`"},
		{body("x = x\nreturn x"), "assignment"},
		{body("for i in 0..2 { f(x) }\nreturn x"), "`for`"},
		{body("return match k { M => x }"), "`match`"},
		{body("return if x { x } else { x }"), "`if`"},
		{body("return sum (e, w) in zip(x, x) { w }"), "an expert `sum`"},
		{body("return x.y"), "field access"},
		{body("return x[0]"), "indexing"},
		{body("return reshape(x, [4])"), "a list literal"},
		{body("return sum(x, axis = 1)"), "a named argument"},
		{body("return x == x"), "`==`"},
		{body("return x && x"), "`&&`"},
		{body("return x + inf"), "`inf`"},
		{body("let y = -(x.y)\nreturn @f(y)"), "field access"},
	}
	for _, tc := range tests {
		_, err := Build([]byte(tc.src), Options{ModuleName: "m"})
		want := tc.want + " needs the model compiler"
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("Build(%q) error = %v, want %q", tc.src, err, want)
		}
	}
}
