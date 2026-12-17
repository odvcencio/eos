package syntax

import (
	"strings"
	"sync"
	"testing"
)

func TestParseTinyEmbedModule(t *testing.T) {
	src := []byte(`
param token_embedding: f16[V, D] @weight("weights/token_embedding")
param projection: f16[D, E] @weight("weights/projection")

kernel l2_normalize(x: f16[T, E]) -> f16[T, E] {
    return normalize(x)
}

pipeline embed(tokens: i32[T]) -> f16[T, E] {
    let hidden = gather(token_embedding, tokens)
    let projected = @matmul(hidden, projection)
    return l2_normalize(projected)
}
`)

	file, diags := Parse("tiny_embed", src)
	if len(diags) > 0 {
		t.Fatalf("unexpected diagnostics:\n%s", DebugString(diags))
	}
	if got := len(file.Decls); got != 4 {
		t.Fatalf("decl count = %d, want 4", got)
	}
	param0, ok := file.Decls[0].(*ParamDecl)
	if !ok || param0.Name != "token_embedding" {
		t.Fatalf("unexpected first decl: %#v", file.Decls[0])
	}
	pipe, ok := file.Decls[3].(*CallableDecl)
	if !ok || pipe.Kind != CallablePipeline || pipe.Name != "embed" {
		t.Fatalf("unexpected pipeline decl: %#v", file.Decls[3])
	}
	if got := len(pipe.Body); got != 3 {
		t.Fatalf("pipeline body length = %d, want 3", got)
	}
}

func TestParseTreeExposesEosCST(t *testing.T) {
	src := []byte(`
pipeline embed(tokens: i32[T]) -> f16[T, E] {
    let hidden = gather(token_embedding, tokens)
    return normalize(hidden)
}
`)

	tree, lang, err := ParseTree(src)
	if err != nil {
		t.Fatalf("ParseTree: %v", err)
	}
	root := tree.RootNode()
	if root.HasError() {
		t.Fatalf("unexpected parse error:\n%s", root.SExpr(lang))
	}
	sexpr := root.SExpr(lang)
	for _, want := range []string{"pipeline_declaration", "parameter_list", "let_statement", "call_expression"} {
		if !strings.Contains(sexpr, want) {
			t.Fatalf("parse tree missing %q:\n%s", want, sexpr)
		}
	}
}

func TestParseTreeConcurrent(t *testing.T) {
	src := []byte("pipeline p(x: f32) -> f32 { return x }\n")
	const workers = 16
	var wg sync.WaitGroup
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			tree, lang, err := ParseTree(src)
			if err != nil {
				t.Errorf("ParseTree: %v", err)
				return
			}
			defer tree.Release()
			if tree.RootNode().HasError() {
				t.Error("unexpected parse error: " + tree.RootNode().SExpr(lang))
			}
		}()
	}
	wg.Wait()
}

func TestParseBatchEmbedModule(t *testing.T) {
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

	file, diags := Parse("batch_embed", src)
	if len(diags) > 0 {
		t.Fatalf("unexpected diagnostics:\n%s", DebugString(diags))
	}
	if got := len(file.Decls); got != 4 {
		t.Fatalf("decl count = %d, want 4", got)
	}
	pipe, ok := file.Decls[3].(*CallableDecl)
	if !ok || pipe.Kind != CallablePipeline || pipe.Name != "embed_batch" {
		t.Fatalf("unexpected pipeline decl: %#v", file.Decls[3])
	}
	if got := len(pipe.Params[0].Type.Shape); got != 2 {
		t.Fatalf("tokens rank = %d, want 2", got)
	}
	if got := len(pipe.Result.Shape); got != 3 {
		t.Fatalf("result rank = %d, want 3", got)
	}
}

func TestParsePooledEmbedModule(t *testing.T) {
	src := []byte(`
param token_embedding: f16[V, D] @weight("weights/token_embedding")
param projection: f16[D, E] @weight("weights/projection")

pipeline embed_pooled(tokens: i32[T]) -> f16[E] {
    let hidden = gather(token_embedding, tokens)
    let projected = @matmul(hidden, projection)
    let normalized = normalize(projected)
    return mean_pool(normalized)
}

pipeline embed_pooled_batch(tokens: i32[B, T]) -> f16[B, E] {
    let hidden = gather(token_embedding, tokens)
    let projected = @matmul(hidden, projection)
    let normalized = normalize(projected)
    return mean_pool(normalized)
}
`)

	file, diags := Parse("pooled_embed", src)
	if len(diags) > 0 {
		t.Fatalf("unexpected diagnostics:\n%s", DebugString(diags))
	}
	if got := len(file.Decls); got != 4 {
		t.Fatalf("decl count = %d, want 4", got)
	}
	pipe0 := file.Decls[2].(*CallableDecl)
	pipe1 := file.Decls[3].(*CallableDecl)
	if got := pipe0.Name; got != "embed_pooled" {
		t.Fatalf("first pooled pipeline name = %q, want embed_pooled", got)
	}
	if got := len(pipe0.Result.Shape); got != 1 {
		t.Fatalf("embed_pooled rank = %d, want 1", got)
	}
	if got := pipe1.Name; got != "embed_pooled_batch" {
		t.Fatalf("second pooled pipeline name = %q, want embed_pooled_batch", got)
	}
	if got := len(pipe1.Result.Shape); got != 2 {
		t.Fatalf("embed_pooled_batch rank = %d, want 2", got)
	}
}

func TestParseTrainableParamAnnotation(t *testing.T) {
	src := []byte(`
param token_embedding: q8[V, D] @weight("weights/token_embedding") @trainable

pipeline embed_pooled(tokens: i32[T], attention_mask: i32[T]) -> f16[E] {
    let hidden_q = gather(token_embedding, tokens)
    let hidden = dequant(hidden_q)
    return mean_pool(hidden, attention_mask)
}

pipeline embed_pooled_batch(tokens: i32[B, T], attention_mask: i32[B, T]) -> f16[B, E] {
    let hidden_q = gather(token_embedding, tokens)
    let hidden = dequant(hidden_q)
    return mean_pool(hidden, attention_mask)
}
`)

	file, diags := Parse("trainable_embed", src)
	if len(diags) > 0 {
		t.Fatalf("unexpected diagnostics:\n%s", DebugString(diags))
	}
	param0, ok := file.Decls[0].(*ParamDecl)
	if !ok {
		t.Fatalf("first decl = %#v, want *ParamDecl", file.Decls[0])
	}
	if !param0.Trainable {
		t.Fatal("expected token_embedding param to be trainable")
	}
}

func TestParseMaskedPooledEmbedModule(t *testing.T) {
	src := []byte(`
param token_embedding: f16[V, D] @weight("weights/token_embedding")
param projection: f16[D, E] @weight("weights/projection")

pipeline embed_pooled(tokens: i32[T], attention_mask: i32[T]) -> f16[E] {
    let hidden = gather(token_embedding, tokens)
    let projected = @matmul(hidden, projection)
    let normalized = normalize(projected)
    return mean_pool(normalized, attention_mask)
}

pipeline embed_pooled_batch(tokens: i32[B, T], attention_mask: i32[B, T]) -> f16[B, E] {
    let batch_hidden = gather(token_embedding, tokens)
    let batch_projected = @matmul(batch_hidden, projection)
    let batch_normalized = normalize(batch_projected)
    return mean_pool(batch_normalized, attention_mask)
}
`)

	file, diags := Parse("masked_pooled_embed", src)
	if len(diags) > 0 {
		t.Fatalf("unexpected diagnostics:\n%s", DebugString(diags))
	}
	if got := len(file.Decls); got != 4 {
		t.Fatalf("decl count = %d, want 4", got)
	}
	pipe0 := file.Decls[2].(*CallableDecl)
	pipe1 := file.Decls[3].(*CallableDecl)
	if got := len(pipe0.Params); got != 2 {
		t.Fatalf("embed_pooled param count = %d, want 2", got)
	}
	if got := pipe0.Params[1].Name; got != "attention_mask" {
		t.Fatalf("embed_pooled mask param = %q, want attention_mask", got)
	}
	if got := len(pipe1.Params[1].Type.Shape); got != 2 {
		t.Fatalf("embed_pooled_batch mask rank = %d, want 2", got)
	}
}

func TestParseKVCachePipeline(t *testing.T) {
	src := []byte(`
param wq: f16[D, D] @weight("weights/wq")

pipeline decode_step(x: f16[T, D], cache: kv_cache) -> f16[T, D] {
    let q = @matmul(x, wq)
    let q2 = rope(q)
    let past = kv_read(cache)
    kv_write(cache, q2)
    return softmax(q2 + past)
}
`)

	file, diags := Parse("decode_step", src)
	if len(diags) > 0 {
		t.Fatalf("unexpected diagnostics:\n%s", DebugString(diags))
	}
	pipe := file.Decls[1].(*CallableDecl)
	if got := pipe.Params[1].Type.Name; got != "kv_cache" {
		t.Fatalf("cache param type = %q, want kv_cache", got)
	}
}

func TestParseRerankTopKPipeline(t *testing.T) {
	src := []byte(`
param docs: q4[N, D] @weight("weights/docs")

pipeline rerank(query: f16[D]) -> (top_ids: i32[2], top_scores: f32[2]) {
    let scores = cosine(query, docs)
    let top_ids = topk(scores, 2)
    let top_scores = gather(scores, top_ids)
    return top_ids, top_scores
}
`)

	file, diags := Parse("rerank", src)
	if len(diags) > 0 {
		t.Fatalf("unexpected diagnostics:\n%s", DebugString(diags))
	}
	pipe := file.Decls[1].(*CallableDecl)
	if got := pipe.Name; got != "rerank" {
		t.Fatalf("pipeline name = %q, want rerank", got)
	}
	if got := len(pipe.Results); got != 2 {
		t.Fatalf("pipeline result count = %d, want 2", got)
	}
	if got := pipe.Results[0].Name; got != "top_ids" {
		t.Fatalf("first result name = %q, want top_ids", got)
	}
	if got := pipe.Results[1].Name; got != "top_scores" {
		t.Fatalf("second result name = %q, want top_scores", got)
	}
	ret, ok := pipe.Body[3].(*ReturnStmt)
	if !ok {
		t.Fatalf("return stmt = %#v, want *ReturnStmt", pipe.Body[3])
	}
	if got := len(ret.Exprs); got != 2 {
		t.Fatalf("return expr count = %d, want 2", got)
	}
	id0, ok := ret.Exprs[0].(*IdentExpr)
	if !ok || id0.Name != "top_ids" {
		t.Fatalf("return expr[0] = %#v, want top_ids ident", ret.Exprs[0])
	}
	id1, ok := ret.Exprs[1].(*IdentExpr)
	if !ok || id1.Name != "top_scores" {
		t.Fatalf("return expr[1] = %#v, want top_scores ident", ret.Exprs[1])
	}
}

func TestParseBatchCandidatesPipeline(t *testing.T) {
	src := []byte(`
pipeline rerank_candidates_batch(queries: f16[Q, D], docs: q4[Q, N, D], candidate_ids: i64[Q, N]) -> (top_candidate_ids: i64[Q, 2], top_scores: f32[Q, 2], top_docs: q4[Q, 2, D]) {
    let scores = cosine(queries, docs)
    let top_indices = topk(scores, 2)
    let top_candidate_ids = gather(candidate_ids, top_indices)
    let top_scores = gather(scores, top_indices)
    let top_docs = gather(docs, top_indices)
    return top_candidate_ids, top_scores, top_docs
}
`)

	file, diags := Parse("rerank_candidates_batch", src)
	if len(diags) > 0 {
		t.Fatalf("unexpected diagnostics:\n%s", DebugString(diags))
	}
	pipe := file.Decls[0].(*CallableDecl)
	if got := pipe.Name; got != "rerank_candidates_batch" {
		t.Fatalf("pipeline name = %q, want rerank_candidates_batch", got)
	}
	if got := len(pipe.Params); got != 3 {
		t.Fatalf("pipeline param count = %d, want 3", got)
	}
	if got := len(pipe.Results); got != 3 {
		t.Fatalf("pipeline result count = %d, want 3", got)
	}
	if got := pipe.Results[2].Type.Name; got != "q4" {
		t.Fatalf("third result dtype = %q, want q4", got)
	}
}

func TestParsePackedCandidatesPipeline(t *testing.T) {
	src := []byte(`
pipeline rerank_candidates_packed(query: f16[D], docs: q4[N, D], candidate_ids: i64[N]) -> candidate_pack[2, D] {
    let scores = cosine(query, docs)
    let top_indices = topk(scores, 2)
    let top_candidate_ids = gather(candidate_ids, top_indices)
    let top_scores = gather(scores, top_indices)
    let top_docs = gather(docs, top_indices)
    return pack_candidates(top_candidate_ids, top_scores, top_docs)
}
`)

	file, diags := Parse("rerank_candidates_packed", src)
	if len(diags) > 0 {
		t.Fatalf("unexpected diagnostics:\n%s", DebugString(diags))
	}
	pipe := file.Decls[0].(*CallableDecl)
	if got := pipe.Result.Name; got != "candidate_pack" {
		t.Fatalf("pipeline result type = %q, want candidate_pack", got)
	}
	if got := len(pipe.Result.Shape); got != 2 {
		t.Fatalf("pipeline result rank = %d, want 2", got)
	}
}

func TestParseRejectsInvalidWeightEscape(t *testing.T) {
	src := []byte("param p: f32 @weight(\"a\\qb\")\n")

	file, diags := Parse("invalid_weight_escape", src)
	requireInvalidStringDiagnostic(t, src, diags, "\"a\\qb\"")
	if got := len(file.Decls); got != 0 {
		t.Fatalf("declarations = %#v, want malformed param omitted", file.Decls)
	}
}

func TestParseRejectsInvalidExpressionEscape(t *testing.T) {
	src := []byte("pipeline invalid() -> f32 {\n" +
		"    \"a\\q\"\n" +
		"    return 0\n" +
		"}\n")

	file, diags := Parse("invalid_expression_escape", src)
	requireInvalidStringDiagnostic(t, src, diags, "\"a\\q\"")
	if got := len(file.Decls); got != 1 {
		t.Fatalf("declarations = %#v, want one pipeline", file.Decls)
	}
	callable, ok := file.Decls[0].(*CallableDecl)
	if !ok {
		t.Fatalf("declaration = %#v, want *CallableDecl", file.Decls[0])
	}
	if got := len(callable.Body); got != 1 {
		t.Fatalf("body = %#v, want only the valid return statement", callable.Body)
	}
	if _, ok := callable.Body[0].(*ReturnStmt); !ok {
		t.Fatalf("body[0] = %#v, want *ReturnStmt", callable.Body[0])
	}
}

func TestParseDecodesValidStringEscapes(t *testing.T) {
	src := []byte("param p: f32 @weight(\"a\\\"b\\\\c\")\n" +
		"pipeline valid() -> f32 {\n" +
		"    \"a\\\"b\\\\c\"\n" +
		"    return 0\n" +
		"}\n")

	file, diags := Parse("valid_string_escapes", src)
	if len(diags) != 0 {
		t.Fatalf("unexpected diagnostics:\n%s", DebugString(diags))
	}
	if got := len(file.Decls); got != 2 {
		t.Fatalf("declarations = %#v, want param and pipeline", file.Decls)
	}
	param, ok := file.Decls[0].(*ParamDecl)
	if !ok {
		t.Fatalf("declaration[0] = %#v, want *ParamDecl", file.Decls[0])
	}
	if got, want := param.Binding, "a\"b\\c"; got != want {
		t.Fatalf("binding = %q, want %q", got, want)
	}
	callable, ok := file.Decls[1].(*CallableDecl)
	if !ok {
		t.Fatalf("declaration[1] = %#v, want *CallableDecl", file.Decls[1])
	}
	if got := len(callable.Body); got != 2 {
		t.Fatalf("body = %#v, want expression and return statements", callable.Body)
	}
	exprStmt, ok := callable.Body[0].(*ExprStmt)
	if !ok {
		t.Fatalf("body[0] = %#v, want *ExprStmt", callable.Body[0])
	}
	stringExpr, ok := exprStmt.Expr.(*StringExpr)
	if !ok {
		t.Fatalf("expression = %#v, want *StringExpr", exprStmt.Expr)
	}
	if got, want := stringExpr.Value, "a\"b\\c"; got != want {
		t.Fatalf("string value = %q, want %q", got, want)
	}
}

func requireInvalidStringDiagnostic(t *testing.T, src []byte, diags []Diagnostic, literal string) {
	t.Helper()
	start := strings.Index(string(src), literal)
	if start < 0 {
		t.Fatalf("literal %q not found in source", literal)
	}
	for _, diag := range diags {
		if diag.Severity != SeverityError || !strings.Contains(diag.Message, "invalid Eos string literal") {
			continue
		}
		if diag.Span.Start != start || diag.Span.End != start+len(literal) {
			t.Fatalf("diagnostic span = %+v, want exact literal bytes [%d,%d)", diag.Span, start, start+len(literal))
		}
		return
	}
	t.Fatalf("missing invalid string diagnostic:\n%s", DebugString(diags))
}

func TestParseMultilineDelimitedListsWithTrailingCommas(t *testing.T) {
	src := []byte(`pipeline example(
    x: f32,
) -> (
    value: f32,
) {
    return identity(
        // Keep this argument aligned with the parameter above.
        x, // Preserve comments in the syntax tree.
    )
}
`)
	file, diags := Parse("trailing_commas", src)
	if len(diags) != 0 || len(file.Decls) != 1 {
		t.Fatalf("parse: %s, declarations=%d", DebugString(diags), len(file.Decls))
	}
	callable := file.Decls[0].(*CallableDecl)
	if len(callable.Params) != 1 || callable.Params[0].Name != "x" ||
		len(callable.Results) != 1 || callable.Results[0].Name != "value" || len(callable.Body) != 1 {
		t.Fatalf("pipeline = %+v", callable)
	}
	stmt := callable.Body[0].(*ReturnStmt)
	call := stmt.Expr.(*CallExpr)
	if len(call.Args) != 1 {
		t.Fatalf("call arguments = %#v, want one expression", call.Args)
	}
	if arg, ok := call.Args[0].(*IdentExpr); !ok || arg.Name != "x" {
		t.Fatalf("argument = %#v, want x", call.Args[0])
	}
}

func TestParseConstDeclarations(t *testing.T) {
	src := []byte(`
const k = 4
const alpha = 0.25
const lr: f32 = 0.002
const eps: f32 = -0.5
`)

	file, diags := Parse("consts", src)
	if len(diags) > 0 {
		t.Fatalf("unexpected diagnostics:\n%s", DebugString(diags))
	}
	if got := len(file.Decls); got != 4 {
		t.Fatalf("decl count = %d, want 4: %#v", got, file.Decls)
	}
	want := []struct {
		name     string
		hasType  bool
		typeName string
		value    string
	}{
		{name: "k", hasType: false, typeName: "", value: "4"},
		{name: "alpha", hasType: false, typeName: "", value: "0.25"},
		{name: "lr", hasType: true, typeName: "f32", value: "0.002"},
		{name: "eps", hasType: true, typeName: "f32", value: "-0.5"},
	}
	for i, w := range want {
		decl, ok := file.Decls[i].(*ConstDecl)
		if !ok {
			t.Fatalf("decl[%d] = %#v, want *ConstDecl", i, file.Decls[i])
		}
		if got := decl.Name; got != w.name {
			t.Fatalf("decl[%d].Name = %q, want %q", i, got, w.name)
		}
		if got := decl.HasType; got != w.hasType {
			t.Fatalf("decl[%d] (%s).HasType = %v, want %v", i, w.name, got, w.hasType)
		}
		if got := decl.Type.Name; got != w.typeName {
			t.Fatalf("decl[%d] (%s).Type.Name = %q, want %q", i, w.name, got, w.typeName)
		}
		if got := decl.Value; got != w.value {
			t.Fatalf("decl[%d] (%s).Value = %q, want %q", i, w.name, got, w.value)
		}
	}
}

func TestParseParamTrainableSTEModifiers(t *testing.T) {
	src := []byte(`
param quantized: q8[V, D] @weight("weights/quantized") @trainable @ste
`)

	file, diags := Parse("trainable_ste_param", src)
	if len(diags) > 0 {
		t.Fatalf("unexpected diagnostics:\n%s", DebugString(diags))
	}
	if got := len(file.Decls); got != 1 {
		t.Fatalf("decl count = %d, want 1: %#v", got, file.Decls)
	}
	param, ok := file.Decls[0].(*ParamDecl)
	if !ok {
		t.Fatalf("decl[0] = %#v, want *ParamDecl", file.Decls[0])
	}
	if got := param.Name; got != "quantized" {
		t.Fatalf("param name = %q, want quantized", got)
	}
	if !param.Trainable || !param.STE || param.Frozen {
		t.Fatalf("modifiers = trainable:%v ste:%v frozen:%v, want trainable+ste only: %#v",
			param.Trainable, param.STE, param.Frozen, param)
	}
}

func TestParseParamFrozenModifier(t *testing.T) {
	src := []byte(`
param backbone: f32[D] @weight("weights/backbone") @frozen
`)

	file, diags := Parse("frozen_param", src)
	if len(diags) > 0 {
		t.Fatalf("unexpected diagnostics:\n%s", DebugString(diags))
	}
	if got := len(file.Decls); got != 1 {
		t.Fatalf("decl count = %d, want 1: %#v", got, file.Decls)
	}
	param, ok := file.Decls[0].(*ParamDecl)
	if !ok {
		t.Fatalf("decl[0] = %#v, want *ParamDecl", file.Decls[0])
	}
	if got := param.Name; got != "backbone" {
		t.Fatalf("param name = %q, want backbone", got)
	}
	if !param.Frozen {
		t.Fatalf("expected backbone param to be frozen: %#v", param)
	}
	if param.Trainable || param.STE {
		t.Fatalf("modifiers = trainable:%v ste:%v frozen:%v, want frozen only: %#v",
			param.Trainable, param.STE, param.Frozen, param)
	}
}

func TestParseParamLoRAAndQuant(t *testing.T) {
	src := []byte(`
param adapter: f32[D, E] @weight("weights/adapter") @lora(rank=8, alpha=16) @quant("q8")
param backbone: f32[D] @weight("weights/backbone") @lora()
param head: f32[D, E] @weight("weights/head") @lora(rank=32) @quant("int4")
param scaler: f32[D] @weight("weights/scaler") @lora(alpha=2.5)
`)

	file, diags := Parse("lora_quant_params", src)
	if len(diags) > 0 {
		t.Fatalf("unexpected diagnostics:\n%s", DebugString(diags))
	}
	if got := len(file.Decls); got != 4 {
		t.Fatalf("decl count = %d, want 4: %#v", got, file.Decls)
	}
	wants := []struct {
		name  string
		rank  int
		alpha float64
		quant string
	}{
		{name: "adapter", rank: 8, alpha: 16, quant: "q8"},
		{name: "backbone", rank: 16, alpha: 16},
		{name: "head", rank: 32, alpha: 32, quant: "int4"},
		{name: "scaler", rank: 16, alpha: 2.5},
	}
	for i, want := range wants {
		param, ok := file.Decls[i].(*ParamDecl)
		if !ok {
			t.Fatalf("decl[%d] = %#v, want *ParamDecl", i, file.Decls[i])
		}
		if param.Name != want.name || !param.HasLoRA || param.LoRARank != want.rank || param.LoRAAlpha != want.alpha || param.QuantScheme != want.quant {
			t.Fatalf("decl[%d] = name:%q lora:%v rank:%d alpha:%v quant:%q, want name:%q rank:%d alpha:%v quant:%q: %#v",
				i, param.Name, param.HasLoRA, param.LoRARank, param.LoRAAlpha, param.QuantScheme, want.name, want.rank, want.alpha, want.quant, param)
		}
	}
}

func TestParseRejectsInvalidLoRAArguments(t *testing.T) {
	tests := []struct {
		name string
		src  string
		want string
	}{
		{name: "unknown", src: "param p: f32 @weight(\"weights/p\") @lora(dropout=1)\n", want: "@lora unknown argument"},
		{name: "duplicate_rank", src: "param p: f32 @weight(\"weights/p\") @lora(rank=8, rank=16)\n", want: "duplicate @lora rank"},
		{name: "duplicate_alpha", src: "param p: f32 @weight(\"weights/p\") @lora(alpha=8, alpha=16)\n", want: "duplicate @lora alpha"},
		{name: "rank_zero", src: "param p: f32 @weight(\"weights/p\") @lora(rank=0)\n", want: "@lora rank must be a positive integer"},
		{name: "rank_fractional", src: "param p: f32 @weight(\"weights/p\") @lora(rank=1.5)\n", want: "@lora rank must be a positive integer"},
		{name: "alpha_zero", src: "param p: f32 @weight(\"weights/p\") @lora(alpha=0)\n", want: "@lora alpha must be a positive number"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			file, diags := Parse("invalid_lora_argument", []byte(tt.src))
			if got := len(file.Decls); got != 1 {
				t.Fatalf("decl count = %d, want 1 (param retained despite invalid @lora argument): %#v", got, file.Decls)
			}
			for _, diag := range diags {
				if diag.Severity == SeverityError && strings.Contains(diag.Message, tt.want) {
					return
				}
			}
			t.Fatalf("missing %q diagnostic:\n%s", tt.want, DebugString(diags))
		})
	}
}

func TestParseRejectsEmptyQuantScheme(t *testing.T) {
	src := []byte("param p: f32 @weight(\"weights/p\") @quant(\"\")\n")

	file, diags := Parse("empty_quant_scheme", src)
	if got := len(file.Decls); got != 1 {
		t.Fatalf("decl count = %d, want 1 (param retained despite empty @quant scheme): %#v", got, file.Decls)
	}
	for _, diag := range diags {
		if diag.Severity == SeverityError && strings.Contains(diag.Message, "@quant scheme must not be empty") {
			return
		}
	}
	t.Fatalf("missing empty @quant scheme diagnostic:\n%s", DebugString(diags))
}

func TestParseRejectsDuplicateParamModifiers(t *testing.T) {
	tests := []struct {
		name string
		src  string
		want string
	}{
		{name: "trainable", src: "param p: f32 @weight(\"weights/p\") @trainable @trainable\n", want: "duplicate @trainable"},
		{name: "ste", src: "param p: f32 @weight(\"weights/p\") @ste @ste\n", want: "duplicate @ste"},
		{name: "frozen", src: "param p: f32 @weight(\"weights/p\") @frozen @frozen\n", want: "duplicate @frozen"},
		{name: "lora", src: "param p: f32 @weight(\"weights/p\") @lora(rank=8) @lora(rank=16)\n", want: "duplicate @lora"},
		{name: "quant", src: "param p: f32 @weight(\"weights/p\") @quant(\"q8\") @quant(\"q4\")\n", want: "duplicate @quant"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			file, diags := Parse("duplicate_param_modifier", []byte(tt.src))
			if got := len(file.Decls); got != 1 {
				t.Fatalf("decl count = %d, want 1 (param retained despite duplicate modifier): %#v", got, file.Decls)
			}
			for _, diag := range diags {
				if diag.Severity == SeverityError && strings.Contains(diag.Message, tt.want) {
					return
				}
			}
			t.Fatalf("missing %q diagnostic:\n%s", tt.want, DebugString(diags))
		})
	}
}

func TestParseRejectsFractionalTensorDimension(t *testing.T) {
	src := []byte(`pipeline bad(x: f32[1.5]) -> f32[1.5] { return x }`)

	file, diags := Parse("fractional_dimension", src)
	if len(diags) == 0 {
		t.Fatalf("expected parse error diagnostics for fractional dimension, got none: %#v", file)
	}
	foundError := false
	for _, diag := range diags {
		if diag.Severity == SeverityError {
			foundError = true
			break
		}
	}
	if !foundError {
		t.Fatalf("expected error diagnostic for fractional dimension:\n%s", DebugString(diags))
	}
	if got := len(file.Decls); got != 0 {
		t.Fatalf("decl count = %d, want 0 (malformed pipeline omitted): %#v", got, file.Decls)
	}
}
