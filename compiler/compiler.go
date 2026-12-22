package compiler

import (
	"fmt"
	"strconv"
	"strings"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/ir/hir"
	"m31labs.dev/eos/ir/lir"
	"m31labs.dev/eos/ir/mir"
	"m31labs.dev/eos/syntax"
)

// Options configures compilation.
type Options struct {
	ModuleName string
	Preset     Preset
}

// Preset selects a built-in bootstrap module shape.
type Preset string

const (
	PresetTinyEmbed             Preset = "tiny_embed"
	PresetTinyEmbedPooled       Preset = "tiny_embed_pooled"
	PresetTinyEmbedMaskedPooled Preset = "tiny_embed_masked_pooled"
	PresetEncoderTrainableQ8x2  Preset = "encoder_trainable_q8x2"
	PresetEncoderTrainableQ4x2  Preset = "encoder_trainable_q4x2"
	PresetTinyDecode            Preset = "tiny_decode"
	PresetTinyScore             Preset = "tiny_score"
	PresetTinyRerank            Preset = "tiny_rerank"
	PresetTinySelect            Preset = "tiny_select"
	PresetTinyRetrieve          Preset = "tiny_retrieve"
	PresetTinyCandidates        Preset = "tiny_candidates"
	PresetTinyBatchCandidates   Preset = "tiny_batch_candidates"
	PresetTinyPackedCandidates  Preset = "tiny_packed_candidates"
)

// Bundle captures the compiler pipeline outputs.
type Bundle struct {
	Source   *syntax.File
	HIR      *hir.Module
	MIR      *mir.Module
	LIR      *lir.Plan
	Artifact *eosartifact.Module
}

// Build runs the current stub pipeline and produces a minimal executable artifact.
func Build(src []byte, opts Options) (*Bundle, error) {
	name := opts.ModuleName
	if name == "" {
		name = "tiny_embed"
	}
	preset := opts.Preset
	if preset == "" {
		preset = PresetTinyEmbed
	}
	if len(src) == 0 {
		src = []byte(sourceForPreset(preset))
	}

	file, diags := syntax.Parse(name, src)
	if len(diags) > 0 {
		return nil, &DiagnosticsError{Diagnostics: diags}
	}
	if diags := modelFormDiagnostics(file); len(diags) > 0 {
		return nil, &DiagnosticsError{Diagnostics: diags}
	}
	env := newModuleTypeEnv(file)
	if sema := semanticDiagnosticsWithEnv(file, env); len(sema) > 0 {
		return nil, &DiagnosticsError{Diagnostics: sema}
	}

	h := lowerHIR(file)
	m := lowerMIRWithEnv(file, env)
	l, err := lowerLIRWithEnv(file, h, m, env)
	if err != nil {
		return nil, err
	}
	a, err := lowerArtifact(file, h, l)
	if err != nil {
		return nil, err
	}

	if err := a.Validate(); err != nil {
		return nil, err
	}

	return &Bundle{
		Source:   file,
		HIR:      h,
		MIR:      m,
		LIR:      l,
		Artifact: a,
	}, nil
}

// modelFormDiagnostics rejects the syntax that only the model compiler gives a
// meaning, so that this compiler never ignores it.
func modelFormDiagnostics(file *syntax.File) []syntax.Diagnostic {
	var c modelFormChecker
	for _, decl := range file.Decls {
		c.decl(decl)
	}
	return c.diags
}

type modelFormChecker struct{ diags []syntax.Diagnostic }

func (c *modelFormChecker) reject(form string, span syntax.Span) {
	c.diags = append(c.diags, syntax.Diagnostic{
		Severity: syntax.SeverityError,
		Message:  form + " needs the model compiler",
		Span:     span,
	})
}

func (c *modelFormChecker) decl(decl syntax.Decl) {
	switch d := decl.(type) {
	case *syntax.ConfigDecl:
		c.reject("`config`", d.Span)
	case *syntax.BlockDecl:
		c.reject("`block`", d.Span)
	case *syntax.StateDecl:
		c.reject("`state`", d.Span)
	case *syntax.ParamDecl:
		if d.Index != nil {
			c.reject("indexed `param`", d.Span)
		}
		c.typeRef(d.Type)
	case *syntax.ConstDecl:
		c.typeRef(d.Type)
		switch {
		case d.Expr == nil:
			c.number(d.Value, d.Span)
		default:
			if n, ok := d.Expr.(*syntax.NumberExpr); ok {
				c.number(n.Text, n.Span)
			} else {
				c.reject("a const expression", d.Span)
			}
		}
	case *syntax.CallableDecl:
		for _, field := range append(append([]syntax.Field{}, d.Params...), d.Results...) {
			c.typeRef(field.Type)
		}
		c.typeRef(d.Result)
		for _, stmt := range d.Body {
			c.stmt(stmt)
		}
	}
}

func (c *modelFormChecker) typeRef(t syntax.TypeRef) {
	for _, dim := range t.Shape {
		if dim.Expr != nil {
			c.reject("a shape expression", dim.Span)
		}
	}
}

func (c *modelFormChecker) stmt(stmt syntax.Stmt) {
	switch s := stmt.(type) {
	case *syntax.VarStmt:
		c.reject("`var`", s.Span)
	case *syntax.AssignStmt:
		c.reject("assignment", s.Span)
	case *syntax.ForStmt:
		c.reject("`for`", s.Span)
	case *syntax.LetStmt:
		c.expr(s.Expr)
	case *syntax.ExprStmt:
		c.expr(s.Expr)
	case *syntax.ReturnStmt:
		c.expr(s.Expr)
		for _, e := range s.Exprs {
			c.expr(e)
		}
	}
}

// expr reports the outermost model form on each path through e.
func (c *modelFormChecker) expr(expr syntax.Expr) {
	switch e := expr.(type) {
	case *syntax.NumberExpr:
		c.number(e.Text, e.Span)
	case *syntax.CallExpr:
		for _, arg := range e.Args {
			c.expr(arg)
		}
		if len(e.Named) > 0 {
			c.reject("a named argument", e.Named[0].Span)
		}
	case *syntax.BinaryExpr:
		switch e.Op {
		case "+", "-", "*", "/":
			c.expr(e.Left)
			c.expr(e.Right)
		default:
			c.reject("`"+e.Op+"`", e.Span)
		}
	case *syntax.FieldExpr:
		c.reject("field access", e.Span)
	case *syntax.IndexExpr:
		c.reject("indexing", e.Span)
	case *syntax.ListExpr:
		c.reject("a list literal", e.Span)
	case *syntax.IfExpr:
		c.reject("`if`", e.Span)
	case *syntax.MatchExpr:
		c.reject("`match`", e.Span)
	case *syntax.SumExpr:
		c.reject("an expert `sum`", e.Span)
	}
}

func (c *modelFormChecker) number(text string, span syntax.Span) {
	switch {
	case strings.HasSuffix(text, "inf"):
		c.reject("`inf`", span)
	case strings.ContainsAny(text, "eE"):
		c.reject("an exponent number", span)
	}
}

func lowerHIR(file *syntax.File) *hir.Module {
	mod := &hir.Module{Name: file.ModuleName}
	for _, decl := range file.Decls {
		switch d := decl.(type) {
		case *syntax.ParamDecl:
			mod.Params = append(mod.Params, hir.Param{
				Name:      d.Name,
				Binding:   d.Binding,
				Type:      lowerTensorType(d.Type),
				Trainable: d.Trainable,
			})
		case *syntax.CallableDecl:
			entry := hir.EntryPoint{
				Name: d.Name,
				Kind: lowerEntryKind(d.Kind),
			}
			for _, param := range d.Params {
				entry.Inputs = append(entry.Inputs, hir.Value{Name: param.Name, Type: lowerType(param.Type)})
			}
			for _, result := range callableResultFields(d) {
				entry.Outputs = append(entry.Outputs, hir.Value{Name: result.Name, Type: lowerType(result.Type)})
			}
			mod.EntryPoints = append(mod.EntryPoints, entry)
		}
	}
	return mod
}

func lowerMIR(file *syntax.File) *mir.Module {
	return lowerMIRWithEnv(file, newModuleTypeEnv(file))
}

func lowerMIRWithEnv(file *syntax.File, env moduleTypeEnv) *mir.Module {
	mod := &mir.Module{Name: file.ModuleName}
	kernels := callableNameSet(file, syntax.CallableKernel)
	for _, decl := range file.Decls {
		callable, ok := decl.(*syntax.CallableDecl)
		if !ok {
			continue
		}
		var callableOps []mir.Op
		for _, stmt := range callable.Body {
			callableOps = append(callableOps, collectOpsFromStmt(callable, stmt, kernels, env.consts)...)
		}
		results := callableResultFields(callable)
		roots := make([]string, 0, len(results))
		for _, r := range results {
			if r.Name != "" {
				roots = append(roots, r.Name)
			}
		}
		mod.Ops = append(mod.Ops, eliminateDeadMIROpsWithRoots(callableOps, roots)...)
	}
	return mod
}

func lowerLIR(file *syntax.File, h *hir.Module, m *mir.Module) (*lir.Plan, error) {
	return lowerLIRWithEnv(file, h, m, newModuleTypeEnv(file))
}

func lowerLIRWithEnv(file *syntax.File, h *hir.Module, m *mir.Module, env moduleTypeEnv) (*lir.Plan, error) {
	if h == nil || m == nil {
		return nil, fmt.Errorf("lowerLIR requires non-nil HIR and MIR modules")
	}
	if m.Name != file.ModuleName {
		return nil, fmt.Errorf("MIR module name %q does not match source module %q", m.Name, file.ModuleName)
	}
	plan := &lir.Plan{Name: m.Name}
	for _, param := range h.Params {
		plan.Params = append(plan.Params, lir.Param{
			Name:      param.Name,
			Binding:   param.Binding,
			DType:     param.Type.DType,
			Shape:     dimTexts(param.Type.Shape),
			Trainable: param.Trainable,
		})
	}
	kernelNames := callableNameSet(file, syntax.CallableKernel)
	kernelSeen := map[string]bool{}
	for _, decl := range file.Decls {
		callable, ok := decl.(*syntax.CallableDecl)
		if !ok || callable.Kind != syntax.CallableKernel {
			continue
		}
		kernel, err := lowerKernelCallable(callable, kernelNames, env.consts)
		if err != nil {
			return nil, err
		}
		plan.Kernels = append(plan.Kernels, kernel)
		kernelSeen[kernel.Name] = true
	}
	for _, decl := range file.Decls {
		callable, ok := decl.(*syntax.CallableDecl)
		if !ok || callable.Kind != syntax.CallablePipeline {
			continue
		}
		local := env.forCallable(callable)
		for _, param := range callable.Params {
			plan.Buffers = appendIfMissingBuffer(plan.Buffers, bufferForValue(param.Name, lowerType(param.Type), true))
		}
		for _, stmt := range callable.Body {
			steps, buffers, newKernels, err := lowerStmtToPlan(stmt, callable, local, kernelNames, env.consts)
			if err != nil {
				return nil, err
			}
			plan.Steps = append(plan.Steps, steps...)
			for _, buf := range buffers {
				plan.Buffers = appendIfMissingBuffer(plan.Buffers, buf)
			}
			for _, kernel := range newKernels {
				if !kernelSeen[kernel.Name] {
					plan.Kernels = append(plan.Kernels, kernel)
					kernelSeen[kernel.Name] = true
				}
			}
		}
	}
	if err := verifyMIRToLIR(m, plan); err != nil {
		return nil, err
	}
	return plan, nil
}

func verifyMIRToLIR(m *mir.Module, plan *lir.Plan) error {
	if m == nil || plan == nil {
		return fmt.Errorf("MIR-to-LIR verification requires non-nil modules")
	}
	counts := map[string]int{}
	for _, step := range plan.Steps {
		counts[string(step.Kind)]++
	}
	for _, kernel := range plan.Kernels {
		for _, op := range kernel.Body {
			counts[op.Op]++
		}
	}
	for _, op := range m.Ops {
		kind := string(op.Kind)
		if kind == string(mir.OpPointwise) || kind == string(mir.OpKernel) || kind == string(mir.OpReduce) || kind == string(mir.OpSoftmax) || kind == string(mir.OpScore) || kind == string(mir.OpMatMul) || kind == string(mir.OpGather) || kind == string(mir.OpTopK) || kind == string(mir.OpRoPE) || kind == string(mir.OpDequant) || kind == string(mir.OpKVRead) || kind == string(mir.OpKVWrite) {
			continue
		}
		if counts[kind] == 0 {
			return fmt.Errorf("MIR operation %q (%s) was not lowered to LIR", op.Name, kind)
		}
		counts[kind]--
	}
	return nil
}

func lowerArtifact(file *syntax.File, h *hir.Module, plan *lir.Plan) (*eosartifact.Module, error) {
	mod := eosartifact.NewModule(plan.Name)
	for _, param := range plan.Params {
		mod.Params = append(mod.Params, eosartifact.Param{
			Name:      param.Name,
			Binding:   param.Binding,
			Trainable: param.Trainable,
			Type: eosartifact.ValueType{
				Kind:   eosartifact.ValueTensor,
				Tensor: &eosartifact.TensorType{DType: param.DType, Shape: param.Shape},
			},
		})
	}
	for _, entry := range h.EntryPoints {
		if entry.Kind != hir.EntryPointPipeline {
			continue
		}
		out := eosartifact.EntryPoint{Name: entry.Name, Kind: eosartifact.EntryPointPipeline}
		for _, input := range entry.Inputs {
			out.Inputs = append(out.Inputs, eosartifact.ValueBinding{Name: input.Name, Type: lowerArtifactValueType(input.Type)})
		}
		for _, output := range entry.Outputs {
			out.Outputs = append(out.Outputs, eosartifact.ValueBinding{Name: output.Name, Type: lowerArtifactValueType(output.Type)})
		}
		mod.EntryPoints = append(mod.EntryPoints, out)
	}
	for _, buf := range plan.Buffers {
		mod.Buffers = append(mod.Buffers, eosartifact.Buffer{
			Name:         buf.Name,
			DType:        buf.DType,
			Shape:        buf.Shape,
			StorageClass: buf.StorageClass,
		})
	}
	fusedPatterns := map[string]string{}
	for _, kernel := range plan.Kernels {
		out := eosartifact.Kernel{
			Name: kernel.Name,
			Hints: eosartifact.ScheduleHints{
				Tile:        append([]int(nil), kernel.Hints.Tile...),
				Tile2D:      append([]int(nil), kernel.Hints.Tile2D...),
				VectorWidth: kernel.Hints.VectorWidth,
				Subgroup:    kernel.Hints.Subgroup,
				Subgroup2D:  append([]int(nil), kernel.Hints.Subgroup2D...),
				Halo:        append([]int(nil), kernel.Hints.Halo...),
				Memory:      kernel.Hints.Memory,
			},
		}
		for _, input := range kernel.Inputs {
			out.Inputs = append(out.Inputs, lowerArtifactKernelValue(input))
		}
		for _, output := range kernel.Outputs {
			out.Outputs = append(out.Outputs, lowerArtifactKernelValue(output))
		}
		for _, op := range kernel.Body {
			out.Body = append(out.Body, lowerArtifactKernelOp(op))
		}
		if pattern := detectFusedKernelPattern(out); pattern != "" {
			fusedPatterns[out.Name] = pattern
		}
		variants, err := emitKernelVariants(kernel, out.DirectKernelOp())
		if err != nil {
			return nil, fmt.Errorf("kernel %q: %w", kernel.Name, err)
		}
		out.Variants = variants
		mod.Kernels = append(mod.Kernels, out)
	}
	mod.Steps = append(mod.Steps, plan.Steps...)
	mod.Requirements.Capabilities = inferModuleCapabilities(mod)
	mod.Metadata = map[string]any{
		"source_decls": len(file.Decls),
	}
	if len(fusedPatterns) > 0 {
		mod.Metadata["fused_kernel_patterns"] = fusedPatterns
	}
	return mod, nil
}

func detectFusedKernelPattern(kernel eosartifact.Kernel) string {
	return kernel.FusedKernelPattern()
}

func inferModuleCapabilities(mod *eosartifact.Module) []string {
	if mod == nil {
		return nil
	}
	seen := map[string]bool{}
	var out []string
	add := func(capability string) {
		if capability == "" || seen[capability] {
			return
		}
		seen[capability] = true
		out = append(out, capability)
	}

	for _, param := range mod.Params {
		addCapabilitiesFromValueType(add, param.Type)
	}
	for _, entry := range mod.EntryPoints {
		for _, input := range entry.Inputs {
			addCapabilitiesFromValueType(add, input.Type)
		}
		for _, output := range entry.Outputs {
			addCapabilitiesFromValueType(add, output.Type)
		}
	}
	for _, buf := range mod.Buffers {
		switch buf.DType {
		case "kv_cache":
			add(eosartifact.CapabilityKVCache)
		case "candidate_pack":
			add(eosartifact.CapabilityCandidatePack)
		}
	}
	for _, kernel := range mod.Kernels {
		for _, op := range kernel.Body {
			if op.Op == "mean_pool" && len(op.Inputs) > 1 {
				add(eosartifact.CapabilityMaskedMeanPool)
			}
			addCapabilitiesFromOp(add, op.Op)
		}
	}
	for _, step := range mod.Steps {
		switch step.Kind {
		case eosartifact.StepKVRead, eosartifact.StepKVWrite:
			add(eosartifact.CapabilityKVCache)
		case eosartifact.StepPack:
			add(eosartifact.CapabilityCandidatePack)
		case eosartifact.StepConv2D, eosartifact.StepConv2DTrans, eosartifact.StepGDN, eosartifact.StepIGDN:
			add(eosartifact.CapabilityImageOps)
		case eosartifact.StepTurboQEncode, eosartifact.StepTurboQDecode:
			add(eosartifact.CapabilityTurboQuant)
		case eosartifact.StepSparseAttention:
			add(eosartifact.CapabilitySparseAttention)
		case eosartifact.StepTurboSparseAttention:
			add(eosartifact.CapabilitySparseAttention)
			add(eosartifact.CapabilityTurboQuant)
		case eosartifact.StepCrossEntropy, eosartifact.StepMSELoss, eosartifact.StepMSSSIMLoss:
			add(eosartifact.CapabilityTrainingLosses)
		}
	}
	return out
}

func addCapabilitiesFromOp(add func(string), op string) {
	switch op {
	case "conv2d", "conv2d_transpose", "gdn", "igdn":
		add(eosartifact.CapabilityImageOps)
	case "turboquant_encode", "turboquant_decode":
		add(eosartifact.CapabilityTurboQuant)
	case "sparse_attention":
		add(eosartifact.CapabilitySparseAttention)
	case "turbo_sparse_attention":
		add(eosartifact.CapabilitySparseAttention)
		add(eosartifact.CapabilityTurboQuant)
	case "cross_entropy_factorized", "mse_loss", "ms_ssim_loss":
		add(eosartifact.CapabilityTrainingLosses)
	}
}

func addCapabilitiesFromValueType(add func(string), v eosartifact.ValueType) {
	switch v.Kind {
	case eosartifact.ValueKVCache:
		add(eosartifact.CapabilityKVCache)
	case eosartifact.ValueCandidatePack:
		add(eosartifact.CapabilityCandidatePack)
	}
}

func sourceForPreset(preset Preset) string {
	switch preset {
	case PresetTinyEmbed:
		return `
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
`
	case PresetTinyEmbedPooled:
		return `
param token_embedding: f16[V, D] @weight("weights/token_embedding")
param projection: f16[D, E] @weight("weights/projection")

pipeline embed_pooled(tokens: i32[T]) -> f16[E] {
    let hidden = gather(token_embedding, tokens)
    let projected = @matmul(hidden, projection)
    let normalized = normalize(projected)
    return mean_pool(normalized)
}

pipeline embed_pooled_batch(tokens: i32[B, T]) -> f16[B, E] {
    let batch_hidden = gather(token_embedding, tokens)
    let batch_projected = @matmul(batch_hidden, projection)
    let batch_normalized = normalize(batch_projected)
    return mean_pool(batch_normalized)
}
`
	case PresetTinyEmbedMaskedPooled:
		return `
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
`
	case PresetEncoderTrainableQ8x2:
		return encoderTrainableSource("q8")
	case PresetEncoderTrainableQ4x2:
		return encoderTrainableSource("q4")
	case PresetTinyDecode:
		return `
param wq: f16[D, D] @weight("weights/wq")

pipeline decode_step(x: f16[T, D], cache: kv_cache) -> f16[T, D] {
    let q = @matmul(x, wq)
    let q2 = rope(q)
    let past = kv_read(cache)
    kv_write(cache, q2)
    return softmax(q2 + past)
}
`
	case PresetTinyScore:
		return `
param docs: q4[N, D] @weight("weights/docs")

pipeline score(query: f16[D]) -> f32[N] {
    return cosine(query, docs)
}
`
	case PresetTinyRerank:
		return `
param docs: q4[N, D] @weight("weights/docs")

pipeline rerank(query: f16[D]) -> (top_ids: i32[2], top_scores: f32[2]) {
    let scores = cosine(query, docs)
    let top_ids = topk(scores, 2)
    let top_scores = gather(scores, top_ids)
    return top_ids, top_scores
}
`
	case PresetTinySelect:
		return `
param docs: q4[N, D] @weight("weights/docs")

pipeline select_scores(query: f16[D]) -> f32[2] {
    let scores = cosine(query, docs)
    let ids = topk(scores, 2)
    return gather(scores, ids)
}
`
	case PresetTinyRetrieve:
		return `
param docs: q4[N, D] @weight("weights/docs")

pipeline retrieve(query: f16[D]) -> (top_ids: i32[2], top_scores: f32[2], top_docs: q4[2, D]) {
    let scores = cosine(query, docs)
    let top_ids = topk(scores, 2)
    let top_scores = gather(scores, top_ids)
    let top_docs = gather(docs, top_ids)
    return top_ids, top_scores, top_docs
}
`
	case PresetTinyCandidates:
		return `
pipeline rerank_candidates(query: f16[D], docs: q4[N, D], candidate_ids: i64[N]) -> (top_candidate_ids: i64[2], top_scores: f32[2], top_docs: q4[2, D]) {
    let scores = cosine(query, docs)
    let top_indices = topk(scores, 2)
    let top_candidate_ids = gather(candidate_ids, top_indices)
    let top_scores = gather(scores, top_indices)
    let top_docs = gather(docs, top_indices)
    return top_candidate_ids, top_scores, top_docs
}
`
	case PresetTinyBatchCandidates:
		return `
pipeline rerank_candidates_batch(queries: f16[Q, D], docs: q4[Q, N, D], candidate_ids: i64[Q, N]) -> (top_candidate_ids: i64[Q, 2], top_scores: f32[Q, 2], top_docs: q4[Q, 2, D]) {
    let scores = cosine(queries, docs)
    let top_indices = topk(scores, 2)
    let top_candidate_ids = gather(candidate_ids, top_indices)
    let top_scores = gather(scores, top_indices)
    let top_docs = gather(docs, top_indices)
    return top_candidate_ids, top_scores, top_docs
}
`
	case PresetTinyPackedCandidates:
		return `
pipeline rerank_candidates_packed(query: f16[D], docs: q4[N, D], candidate_ids: i64[N]) -> candidate_pack[2, D] {
    let scores = cosine(query, docs)
    let top_indices = topk(scores, 2)
    let top_candidate_ids = gather(candidate_ids, top_indices)
    let top_scores = gather(scores, top_indices)
    let top_docs = gather(docs, top_indices)
    return pack_candidates(top_candidate_ids, top_scores, top_docs)
}
`
	default:
		return ""
	}
}

// encoderTrainableSource renders the default two-layer tied-weight encoder
// module with every trainable param declared at the given quantized dtype.
func encoderTrainableSource(weightDType string) string {
	return fmt.Sprintf(`
param token_embedding: %[1]s[V, D] @weight("weights/token_embedding") @trainable
param role_embedding: %[1]s[3, D] @weight("weights/role_embedding") @trainable
param attn_q: %[1]s[D, D] @weight("weights/attn_q") @trainable
param attn_k: %[1]s[D, D] @weight("weights/attn_k") @trainable
param attn_v: %[1]s[D, D] @weight("weights/attn_v") @trainable
param attn_o: %[1]s[D, D] @weight("weights/attn_o") @trainable
param ffn_up: %[1]s[D, H] @weight("weights/ffn_up") @trainable
param projection: %[1]s[H, D] @weight("weights/projection") @trainable

pipeline embed_pooled(tokens: i32[T], attention_mask: i32[T], role_ids: i32[T]) -> f16[D] {
    let hidden_q = gather(token_embedding, tokens)
    let role_hidden_q = gather(role_embedding, role_ids)
    let hidden_f = dequant(hidden_q)
    let role_hidden_f = dequant(role_hidden_q)
    let hidden = rope(hidden_f + role_hidden_f)
    let wq_f = dequant(attn_q)
    let wk_f = dequant(attn_k)
    let wv_f = dequant(attn_v)
    let wo_f = dequant(attn_o)
    let ffn_up_f = dequant(ffn_up)
    let projection_f = dequant(projection)

    let q1 = @matmul(hidden, wq_f)
    let k1 = @matmul(hidden, wk_f)
    let v1 = @matmul(hidden, wv_f)
    let kt1 = transpose(k1)
    let scores1 = @scaled_attention_scores(q1, kt1)
    let probs1 = masked_softmax(scores1, attention_mask)
    let mixed1 = @matmul(probs1, v1)
    let attended1 = @matmul(mixed1, wo_f)
    let attn_hidden1 = layernorm(attended1 + hidden)
    let ffn_hidden1 = @matmul(attn_hidden1, ffn_up_f)
    let activated1 = gelu(ffn_hidden1)
    let projected1 = @matmul(activated1, projection_f)
    let encoded1 = layernorm(projected1 + attn_hidden1)

    let q2 = @matmul(encoded1, wq_f)
    let k2 = @matmul(encoded1, wk_f)
    let v2 = @matmul(encoded1, wv_f)
    let kt2 = transpose(k2)
    let scores2 = @scaled_attention_scores(q2, kt2)
    let probs2 = masked_softmax(scores2, attention_mask)
    let mixed2 = @matmul(probs2, v2)
    let attended2 = @matmul(mixed2, wo_f)
    let attn_hidden2 = layernorm(attended2 + encoded1)
    let ffn_hidden2 = @matmul(attn_hidden2, ffn_up_f)
    let activated2 = gelu(ffn_hidden2)
    let projected2 = @matmul(activated2, projection_f)
    let encoded2 = layernorm(projected2 + attn_hidden2)

    let normalized = normalize(encoded2)
    return mean_pool(normalized, attention_mask)
}

pipeline embed_pooled_batch(tokens: i32[B, T], attention_mask: i32[B, T], role_ids: i32[B, T]) -> f16[B, D] {
    let hidden_q = gather(token_embedding, tokens)
    let role_hidden_q = gather(role_embedding, role_ids)
    let hidden_f = dequant(hidden_q)
    let role_hidden_f = dequant(role_hidden_q)
    let hidden = rope(hidden_f + role_hidden_f)
    let wq_f = dequant(attn_q)
    let wk_f = dequant(attn_k)
    let wv_f = dequant(attn_v)
    let wo_f = dequant(attn_o)
    let ffn_up_f = dequant(ffn_up)
    let projection_f = dequant(projection)

    let q1 = @matmul(hidden, wq_f)
    let k1 = @matmul(hidden, wk_f)
    let v1 = @matmul(hidden, wv_f)
    let kt1 = transpose(k1)
    let scores1 = @scaled_attention_scores(q1, kt1)
    let probs1 = masked_softmax(scores1, attention_mask)
    let mixed1 = @matmul(probs1, v1)
    let attended1 = @matmul(mixed1, wo_f)
    let attn_hidden1 = layernorm(attended1 + hidden)
    let ffn_hidden1 = @matmul(attn_hidden1, ffn_up_f)
    let activated1 = gelu(ffn_hidden1)
    let projected1 = @matmul(activated1, projection_f)
    let encoded1 = layernorm(projected1 + attn_hidden1)

    let q2 = @matmul(encoded1, wq_f)
    let k2 = @matmul(encoded1, wk_f)
    let v2 = @matmul(encoded1, wv_f)
    let kt2 = transpose(k2)
    let scores2 = @scaled_attention_scores(q2, kt2)
    let probs2 = masked_softmax(scores2, attention_mask)
    let mixed2 = @matmul(probs2, v2)
    let attended2 = @matmul(mixed2, wo_f)
    let attn_hidden2 = layernorm(attended2 + encoded1)
    let ffn_hidden2 = @matmul(attn_hidden2, ffn_up_f)
    let activated2 = gelu(ffn_hidden2)
    let projected2 = @matmul(activated2, projection_f)
    let encoded2 = layernorm(projected2 + attn_hidden2)

    let normalized = normalize(encoded2)
    return mean_pool(normalized, attention_mask)
}
`, weightDType)
}

func lowerTensorType(t syntax.TypeRef) hir.TensorType {
	return hir.TensorType{DType: t.Name, Shape: lowerDims(t.Shape)}
}

func lowerDims(in []syntax.DimExpr) []hir.DimExpr {
	out := make([]hir.DimExpr, 0, len(in))
	for _, dim := range in {
		out = append(out, hir.DimExpr{Name: dim.Text})
	}
	return out
}

func lowerEntryKind(kind syntax.CallableKind) hir.EntryPointKind {
	if kind == syntax.CallableKernel {
		return hir.EntryPointKernel
	}
	return hir.EntryPointPipeline
}

func lowerType(t syntax.TypeRef) hir.Type {
	if t.Name == "kv_cache" {
		return hir.Type{Kind: hir.TypeKVCache}
	}
	if t.Name == "candidate_pack" {
		return hir.Type{Kind: hir.TypeCandidatePack, CandidatePack: &hir.CandidatePackType{Shape: lowerDims(t.Shape)}}
	}
	return hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: t.Name, Shape: lowerDims(t.Shape)}}
}

func lowerArtifactValueType(t hir.Type) eosartifact.ValueType {
	switch t.Kind {
	case hir.TypeKVCache:
		return eosartifact.ValueType{Kind: eosartifact.ValueKVCache}
	case hir.TypeCandidatePack:
		return eosartifact.ValueType{
			Kind:          eosartifact.ValueCandidatePack,
			CandidatePack: &eosartifact.CandidatePackType{Shape: dimTexts(t.CandidatePack.Shape)},
		}
	default:
		return eosartifact.ValueType{
			Kind:   eosartifact.ValueTensor,
			Tensor: &eosartifact.TensorType{DType: t.Tensor.DType, Shape: dimTexts(t.Tensor.Shape)},
		}
	}
}

func lowerArtifactKernelValue(v lir.Value) eosartifact.ValueBinding {
	switch v.Kind {
	case lir.ValueKVCache:
		return eosartifact.ValueBinding{Name: v.Name, Type: eosartifact.ValueType{Kind: eosartifact.ValueKVCache}}
	default:
		return eosartifact.ValueBinding{
			Name: v.Name,
			Type: eosartifact.ValueType{
				Kind:   eosartifact.ValueTensor,
				Tensor: &eosartifact.TensorType{DType: v.DType, Shape: append([]string(nil), v.Shape...)},
			},
		}
	}
}

func lowerArtifactKernelOp(op lir.KernelOp) eosartifact.KernelOp {
	kind := eosartifact.KernelOpKind(op.Kind)
	return eosartifact.KernelOp{
		Kind:       kind,
		Name:       op.Name,
		Op:         op.Op,
		Inputs:     append([]string(nil), op.Inputs...),
		Outputs:    append([]string(nil), op.Outputs...),
		Attributes: cloneStringMap(op.Attributes),
	}
}

type kernelBackendEmitter struct {
	backend         eosartifact.BackendKind
	suffix          string
	prelude         string
	signaturePrefix string
	params          func(lir.Kernel) []string
	native          nativeKernelEmitter
}

type nativeKernelEmitter struct {
	rowKernel     func(lir.Kernel, string) string
	ropeKernel    func(lir.Kernel, string) string
	scoreKernel   func(lir.Kernel, string) string
	geluKernel    func(lir.Kernel) string
	binaryKernel  func(lir.Kernel, string) string
	dequantKernel func(lir.Kernel) string
	binaryExpr    func(string) string
	normalizeBody string
	layerNormBody string
	softmaxBody   string
	ropeBody      string
	scoreBodies   map[string]string
}

func (emitter kernelBackendEmitter) entry(kernel lir.Kernel) string {
	return kernel.Name + "_" + emitter.suffix
}

func (emitter kernelBackendEmitter) source(kernel lir.Kernel, directOp string) string {
	if src, ok := emitNativeKernelSourceWithEmitter(emitter.native, kernel, directOp); ok {
		return src
	}
	return emitGenericKernelSource(emitter, kernel)
}

var kernelBackendEmitters = []kernelBackendEmitter{
	{
		backend:         eosartifact.BackendCUDA,
		suffix:          "cuda",
		prelude:         "#include <cuda_fp16.h>\n\n",
		signaturePrefix: "extern \"C\" __global__ void ",
		params:          cudaKernelParams,
		native:          cudaNativeEmitter,
	},
	{
		backend:         eosartifact.BackendMetal,
		suffix:          "metal",
		prelude:         "#include <metal_stdlib>\nusing namespace metal;\n\n",
		signaturePrefix: "kernel void ",
		params:          metalKernelParams,
		native:          metalNativeEmitter,
	},
	{
		backend:         eosartifact.BackendVulkan,
		suffix:          "vulkan",
		prelude:         "#version 450\n",
		signaturePrefix: "void ",
		params:          noKernelParams,
		native:          vulkanNativeEmitter,
	},
	{
		backend:         eosartifact.BackendDirectML,
		suffix:          "directml",
		prelude:         "eos_directml_module v0\n",
		signaturePrefix: "eos_directml_graph ",
		params:          noKernelParams,
	},
	{
		backend:         eosartifact.BackendWebGPU,
		suffix:          "webgpu",
		prelude:         "/* wgsl */\n",
		signaturePrefix: "@compute @workgroup_size(1)\nfn ",
		params:          noKernelParams,
		native:          webgpuNativeEmitter,
	},
}

var cudaNativeEmitter = nativeKernelEmitter{
	rowKernel:     emitCUDARowKernel,
	ropeKernel:    emitCUDARoPEKernel,
	scoreKernel:   emitCUDAScoreKernel,
	geluKernel:    emitCUDAGELUKernel,
	binaryKernel:  emitCUDAElementwiseBinaryKernel,
	dequantKernel: emitCUDADequantKernel,
	binaryExpr:    cudaBinaryExpr,
	normalizeBody: `
    /* eos:warp_per_row */
    int row = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    int lane = (int)(threadIdx.x & 31);
    if (row >= rows || cols <= 0) return;
    int base = row * cols;
    const float* row_in = in0 + base;
    float* row_out = out0 + base;
    bool vec4 = ((cols & 3) == 0) && ((((unsigned long long)row_in) | ((unsigned long long)row_out)) & 15ull) == 0ull;
    int vcols = cols >> 2;
    float sum = 0.0f;
    if (vec4) {
        const float4* in4 = reinterpret_cast<const float4*>(row_in);
        for (int c = lane; c < vcols; c += 32) {
            float4 v = in4[c];
            sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            float v = row_in[c];
            sum += v * v;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    float norm = sqrtf(sum);
    if (norm == 0.0f) norm = 1.0f;
    float inv_norm = 1.0f / norm;
    if (vec4) {
        const float4* in4 = reinterpret_cast<const float4*>(row_in);
        float4* out4 = reinterpret_cast<float4*>(row_out);
        for (int c = lane; c < vcols; c += 32) {
            float4 v = in4[c];
            v.x *= inv_norm;
            v.y *= inv_norm;
            v.z *= inv_norm;
            v.w *= inv_norm;
            out4[c] = v;
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            row_out[c] = row_in[c] * inv_norm;
        }
    }
`,
	layerNormBody: `
    /* eos:warp_per_row */
    int row = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    int lane = (int)(threadIdx.x & 31);
    if (row >= rows || cols <= 0) return;
    int base = row * cols;
    const float* row_in = in0 + base;
    float* row_out = out0 + base;
    bool vec4 = ((cols & 3) == 0) && ((((unsigned long long)row_in) | ((unsigned long long)row_out)) & 15ull) == 0ull;
    int vcols = cols >> 2;
    float mean = 0.0f;
    if (vec4) {
        const float4* in4 = reinterpret_cast<const float4*>(row_in);
        for (int c = lane; c < vcols; c += 32) {
            float4 v = in4[c];
            mean += v.x + v.y + v.z + v.w;
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            mean += row_in[c];
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mean += __shfl_xor_sync(0xffffffffu, mean, off);
    }
    mean = mean / (float)cols;
    float variance = 0.0f;
    if (vec4) {
        const float4* in4 = reinterpret_cast<const float4*>(row_in);
        for (int c = lane; c < vcols; c += 32) {
            float4 v = in4[c];
            float d0 = v.x - mean;
            float d1 = v.y - mean;
            float d2 = v.z - mean;
            float d3 = v.w - mean;
            variance += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            float centered = row_in[c] - mean;
            variance += centered * centered;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        variance += __shfl_xor_sync(0xffffffffu, variance, off);
    }
    variance = variance / (float)cols;
    float inv_std = rsqrtf(variance + 1.0e-5f);
    if (vec4) {
        const float4* in4 = reinterpret_cast<const float4*>(row_in);
        float4* out4 = reinterpret_cast<float4*>(row_out);
        for (int c = lane; c < vcols; c += 32) {
            float4 v = in4[c];
            v.x = (v.x - mean) * inv_std;
            v.y = (v.y - mean) * inv_std;
            v.z = (v.z - mean) * inv_std;
            v.w = (v.w - mean) * inv_std;
            out4[c] = v;
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            row_out[c] = (row_in[c] - mean) * inv_std;
        }
    }
`,
	softmaxBody: `
    /* eos:warp_per_row */
    int row = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    int lane = (int)(threadIdx.x & 31);
    if (row >= rows || cols <= 0) return;
    int base = row * cols;
    const float* row_in = in0 + base;
    float* row_out = out0 + base;
    bool vec4 = ((cols & 3) == 0) && ((((unsigned long long)row_in) | ((unsigned long long)row_out)) & 15ull) == 0ull;
    int vcols = cols >> 2;
    float max_v = __int_as_float(0xff800000);
    if (vec4) {
        const float4* in4 = reinterpret_cast<const float4*>(row_in);
        for (int c = lane; c < vcols; c += 32) {
            float4 v = in4[c];
            if (v.x > max_v) max_v = v.x;
            if (v.y > max_v) max_v = v.y;
            if (v.z > max_v) max_v = v.z;
            if (v.w > max_v) max_v = v.w;
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            float v = row_in[c];
            if (v > max_v) max_v = v;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float other = __shfl_xor_sync(0xffffffffu, max_v, off);
        if (other > max_v) max_v = other;
    }
    float sum = 0.0f;
    if (vec4) {
        const float4* in4 = reinterpret_cast<const float4*>(row_in);
        float4* out4 = reinterpret_cast<float4*>(row_out);
        for (int c = lane; c < vcols; c += 32) {
            float4 v = in4[c];
            float4 e;
            e.x = expf(v.x - max_v);
            e.y = expf(v.y - max_v);
            e.z = expf(v.z - max_v);
            e.w = expf(v.w - max_v);
            out4[c] = e;
            sum += e.x + e.y + e.z + e.w;
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            float v = expf(row_in[c] - max_v);
            row_out[c] = v;
            sum += v;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    if (sum == 0.0f) sum = 1.0f;
    float inv_sum = 1.0f / sum;
    if (vec4) {
        float4* out4 = reinterpret_cast<float4*>(row_out);
        for (int c = lane; c < vcols; c += 32) {
            float4 e = out4[c];
            e.x *= inv_sum;
            e.y *= inv_sum;
            e.z *= inv_sum;
            e.w *= inv_sum;
            out4[c] = e;
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            row_out[c] *= inv_sum;
        }
    }
`,
	ropeBody: `
    int row = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= rows) return;
    int pos = (seq_len > 0) ? (row % seq_len) : row;
    int base = row * cols;
    for (int c = 0; c + 1 < cols; c += 2) {
        float theta = ((float)pos) / powf(10000.0f, ((float)c) / (float)cols);
        float cos_theta = cosf(theta);
        float sin_theta = sinf(theta);
        float x0 = in0[base + c];
        float x1 = in0[base + c + 1];
        out0[base + c] = x0 * cos_theta - x1 * sin_theta;
        out0[base + c + 1] = x0 * sin_theta + x1 * cos_theta;
    }
    if ((cols & 1) != 0) {
        out0[base + cols - 1] = in0[base + cols - 1];
    }
`,
	scoreBodies: map[string]string{
		"dot": `
    /* eos:warp_per_row */
    int row = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    int lane = (int)(threadIdx.x & 31);
    if (row >= rows) return;
    int base = row * cols;
    const float* row_d = docs + base;
    bool vec4 = ((cols & 3) == 0) && ((((unsigned long long)query) | ((unsigned long long)row_d)) & 15ull) == 0ull;
    float dot = 0.0f;
    if (vec4) {
        int vcols = cols >> 2;
        const float4* q4 = reinterpret_cast<const float4*>(query);
        const float4* d4 = reinterpret_cast<const float4*>(row_d);
        for (int c = lane; c < vcols; c += 32) {
            float4 q = q4[c];
            float4 d = d4[c];
            dot += q.x * d.x + q.y * d.y + q.z * d.z + q.w * d.w;
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            dot += query[c] * row_d[c];
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_xor_sync(0xffffffffu, dot, off);
    }
    if (lane == 0) {
        out0[row] = dot;
    }
`,
		"cosine": `
    /* eos:warp_per_row */
    int row = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    int lane = (int)(threadIdx.x & 31);
    if (row >= rows) return;
    int base = row * cols;
    const float* row_d = docs + base;
    bool vec4 = ((cols & 3) == 0) && ((((unsigned long long)query) | ((unsigned long long)row_d)) & 15ull) == 0ull;
    float dot = 0.0f;
    float query_norm = 0.0f;
    float doc_norm = 0.0f;
    if (vec4) {
        int vcols = cols >> 2;
        const float4* q4 = reinterpret_cast<const float4*>(query);
        const float4* d4 = reinterpret_cast<const float4*>(row_d);
        for (int c = lane; c < vcols; c += 32) {
            float4 q = q4[c];
            float4 d = d4[c];
            dot += q.x * d.x + q.y * d.y + q.z * d.z + q.w * d.w;
            query_norm += q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
            doc_norm += d.x * d.x + d.y * d.y + d.z * d.z + d.w * d.w;
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            float q = query[c];
            float d = row_d[c];
            dot += q * d;
            query_norm += q * q;
            doc_norm += d * d;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_xor_sync(0xffffffffu, dot, off);
        query_norm += __shfl_xor_sync(0xffffffffu, query_norm, off);
        doc_norm += __shfl_xor_sync(0xffffffffu, doc_norm, off);
    }
    if (lane == 0) {
        float denom = sqrtf(query_norm) * sqrtf(doc_norm);
        out0[row] = denom == 0.0f ? 0.0f : dot / denom;
    }
`,
		"l2_distance": `
    /* eos:warp_per_row */
    int row = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    int lane = (int)(threadIdx.x & 31);
    if (row >= rows) return;
    int base = row * cols;
    const float* row_d = docs + base;
    bool vec4 = ((cols & 3) == 0) && ((((unsigned long long)query) | ((unsigned long long)row_d)) & 15ull) == 0ull;
    float dist = 0.0f;
    if (vec4) {
        int vcols = cols >> 2;
        const float4* q4 = reinterpret_cast<const float4*>(query);
        const float4* d4 = reinterpret_cast<const float4*>(row_d);
        for (int c = lane; c < vcols; c += 32) {
            float4 q = q4[c];
            float4 d = d4[c];
            float x = q.x - d.x;
            float y = q.y - d.y;
            float z = q.z - d.z;
            float w = q.w - d.w;
            dist += x * x + y * y + z * z + w * w;
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            float diff = query[c] - row_d[c];
            dist += diff * diff;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        dist += __shfl_xor_sync(0xffffffffu, dist, off);
    }
    if (lane == 0) {
        out0[row] = sqrtf(dist);
    }
`,
	},
}

var metalNativeEmitter = nativeKernelEmitter{
	rowKernel:     emitMetalRowKernel,
	ropeKernel:    emitMetalRoPEKernel,
	scoreKernel:   emitMetalScoreKernel,
	geluKernel:    emitMetalGELUKernel,
	binaryKernel:  emitMetalElementwiseBinaryKernel,
	dequantKernel: emitMetalDequantKernel,
	binaryExpr:    metalBinaryExpr,
	normalizeBody: `
    /* eos:warp_per_row */
    int row = (int)(gid >> 5);
    int lane = (int)(gid & 31);
    if (row >= rows || cols <= 0) return;
    int base = row * cols;
    const device float* row_in = in0 + base;
    device float* row_out = out0 + base;
    bool vec4 = ((cols & 3) == 0) && ((((ulong)row_in) | ((ulong)row_out)) & 15ul) == 0ul;
    int vcols = cols >> 2;
    float sum = 0.0f;
    if (vec4) {
        const device float4* in4 = (const device float4*)row_in;
        for (int c = lane; c < vcols; c += 32) {
            float4 v = in4[c];
            sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            float v = row_in[c];
            sum += v * v;
        }
    }
    sum = simd_sum(sum);
    float norm = sqrt(sum);
    if (norm == 0.0f) norm = 1.0f;
    float inv_norm = 1.0f / norm;
    if (vec4) {
        const device float4* in4 = (const device float4*)row_in;
        device float4* out4 = (device float4*)row_out;
        for (int c = lane; c < vcols; c += 32) {
            out4[c] = in4[c] * inv_norm;
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            row_out[c] = row_in[c] * inv_norm;
        }
    }
`,
	layerNormBody: `
    /* eos:warp_per_row */
    int row = (int)(gid >> 5);
    int lane = (int)(gid & 31);
    if (row >= rows || cols <= 0) return;
    int base = row * cols;
    const device float* row_in = in0 + base;
    device float* row_out = out0 + base;
    bool vec4 = ((cols & 3) == 0) && ((((ulong)row_in) | ((ulong)row_out)) & 15ul) == 0ul;
    int vcols = cols >> 2;
    float mean = 0.0f;
    if (vec4) {
        const device float4* in4 = (const device float4*)row_in;
        for (int c = lane; c < vcols; c += 32) {
            float4 v = in4[c];
            mean += v.x + v.y + v.z + v.w;
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            mean += row_in[c];
        }
    }
    mean = simd_sum(mean) / (float)cols;
    float variance = 0.0f;
    if (vec4) {
        const device float4* in4 = (const device float4*)row_in;
        for (int c = lane; c < vcols; c += 32) {
            float4 d = in4[c] - mean;
            variance += d.x * d.x + d.y * d.y + d.z * d.z + d.w * d.w;
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            float centered = row_in[c] - mean;
            variance += centered * centered;
        }
    }
    variance = simd_sum(variance) / (float)cols;
    float inv_std = rsqrt(variance + 1.0e-5f);
    if (vec4) {
        const device float4* in4 = (const device float4*)row_in;
        device float4* out4 = (device float4*)row_out;
        for (int c = lane; c < vcols; c += 32) {
            out4[c] = (in4[c] - mean) * inv_std;
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            row_out[c] = (row_in[c] - mean) * inv_std;
        }
    }
`,
	softmaxBody: `
    /* eos:warp_per_row */
    int row = (int)(gid >> 5);
    int lane = (int)(gid & 31);
    if (row >= rows || cols <= 0) return;
    int base = row * cols;
    const device float* row_in = in0 + base;
    device float* row_out = out0 + base;
    bool vec4 = ((cols & 3) == 0) && ((((ulong)row_in) | ((ulong)row_out)) & 15ul) == 0ul;
    int vcols = cols >> 2;
    float max_v = -INFINITY;
    if (vec4) {
        const device float4* in4 = (const device float4*)row_in;
        for (int c = lane; c < vcols; c += 32) {
            float4 v = in4[c];
            max_v = max(max_v, max(max(v.x, v.y), max(v.z, v.w)));
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            max_v = max(max_v, row_in[c]);
        }
    }
    max_v = simd_max(max_v);
    float sum = 0.0f;
    if (vec4) {
        const device float4* in4 = (const device float4*)row_in;
        device float4* out4 = (device float4*)row_out;
        for (int c = lane; c < vcols; c += 32) {
            float4 e = exp(in4[c] - max_v);
            out4[c] = e;
            sum += e.x + e.y + e.z + e.w;
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            float v = exp(row_in[c] - max_v);
            row_out[c] = v;
            sum += v;
        }
    }
    sum = simd_sum(sum);
    if (sum == 0.0f) sum = 1.0f;
    float inv_sum = 1.0f / sum;
    if (vec4) {
        device float4* out4 = (device float4*)row_out;
        for (int c = lane; c < vcols; c += 32) {
            out4[c] *= inv_sum;
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            row_out[c] *= inv_sum;
        }
    }
`,
	ropeBody: `
    if ((int)gid >= rows) return;
    int pos = (seq_len > 0) ? ((int)gid % seq_len) : (int)gid;
    int base = ((int)gid) * cols;
    for (int c = 0; c + 1 < cols; c += 2) {
        float theta = ((float)pos) / pow(10000.0f, ((float)c) / (float)cols);
        float cos_theta = cos(theta);
        float sin_theta = sin(theta);
        float x0 = in0[base + c];
        float x1 = in0[base + c + 1];
        out0[base + c] = x0 * cos_theta - x1 * sin_theta;
        out0[base + c + 1] = x0 * sin_theta + x1 * cos_theta;
    }
    if ((cols & 1) != 0) {
        out0[base + cols - 1] = in0[base + cols - 1];
    }
`,
	scoreBodies: map[string]string{
		"dot": `
    /* eos:warp_per_row */
    int row = (int)(gid >> 5);
    int lane = (int)(gid & 31);
    if (row >= rows) return;
    int base = row * cols;
    const device float* row_d = docs + base;
    bool vec4 = ((cols & 3) == 0) && ((((ulong)query) | ((ulong)row_d)) & 15ul) == 0ul;
    float dot = 0.0f;
    if (vec4) {
        int vcols = cols >> 2;
        const device float4* q4 = (const device float4*)query;
        const device float4* d4 = (const device float4*)row_d;
        for (int c = lane; c < vcols; c += 32) {
            float4 q = q4[c];
            float4 d = d4[c];
            dot += q.x * d.x + q.y * d.y + q.z * d.z + q.w * d.w;
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            dot += query[c] * row_d[c];
        }
    }
    dot = simd_sum(dot);
    if (lane == 0) {
        out0[row] = dot;
    }
`,
		"cosine": `
    /* eos:warp_per_row */
    int row = (int)(gid >> 5);
    int lane = (int)(gid & 31);
    if (row >= rows) return;
    int base = row * cols;
    const device float* row_d = docs + base;
    bool vec4 = ((cols & 3) == 0) && ((((ulong)query) | ((ulong)row_d)) & 15ul) == 0ul;
    float dot = 0.0f;
    float query_norm = 0.0f;
    float doc_norm = 0.0f;
    if (vec4) {
        int vcols = cols >> 2;
        const device float4* q4 = (const device float4*)query;
        const device float4* d4 = (const device float4*)row_d;
        for (int c = lane; c < vcols; c += 32) {
            float4 q = q4[c];
            float4 d = d4[c];
            dot += q.x * d.x + q.y * d.y + q.z * d.z + q.w * d.w;
            query_norm += q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
            doc_norm += d.x * d.x + d.y * d.y + d.z * d.z + d.w * d.w;
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            float q = query[c];
            float d = row_d[c];
            dot += q * d;
            query_norm += q * q;
            doc_norm += d * d;
        }
    }
    dot = simd_sum(dot);
    query_norm = simd_sum(query_norm);
    doc_norm = simd_sum(doc_norm);
    if (lane == 0) {
        float denom = sqrt(query_norm) * sqrt(doc_norm);
        out0[row] = denom == 0.0f ? 0.0f : dot / denom;
    }
`,
		"l2_distance": `
    /* eos:warp_per_row */
    int row = (int)(gid >> 5);
    int lane = (int)(gid & 31);
    if (row >= rows) return;
    int base = row * cols;
    const device float* row_d = docs + base;
    bool vec4 = ((cols & 3) == 0) && ((((ulong)query) | ((ulong)row_d)) & 15ul) == 0ul;
    float dist = 0.0f;
    if (vec4) {
        int vcols = cols >> 2;
        const device float4* q4 = (const device float4*)query;
        const device float4* d4 = (const device float4*)row_d;
        for (int c = lane; c < vcols; c += 32) {
            float4 diff = q4[c] - d4[c];
            dist += diff.x * diff.x + diff.y * diff.y + diff.z * diff.z + diff.w * diff.w;
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            float diff = query[c] - row_d[c];
            dist += diff * diff;
        }
    }
    dist = simd_sum(dist);
    if (lane == 0) {
        out0[row] = sqrt(dist);
    }
`,
	},
}

// ropeKernelABIVersion tags "rope" kernel variants emitted by the current
// compiler (5-arg in0/out0/rows/cols/seq_len CUDA signature, see
// emitCUDARoPEKernel) as opposed to the pre-fix 4-arg signature that computed
// the rotary position from the flattened batch row instead of the
// intra-sequence position. It is a provenance marker only: the CUDA
// backend's stale-ABI guard (runtime/backends/cuda/native_linux.go's
// validateRoPEKernelABI) does not trust this tag by itself and re-derives
// ABI compatibility from the compiled Source text, which is what actually
// gets JIT-compiled and executed and therefore can't drift out of sync with
// reality the way a metadata tag could.
const ropeKernelABIVersion = "v2"

func emitKernelVariants(kernel lir.Kernel, directOp string) ([]eosartifact.KernelVariant, error) {
	meta := map[string]string{
		"tile":         scheduleTileString(kernel.Hints.Tile),
		"tile_2d":      scheduleTileString(kernel.Hints.Tile2D),
		"vector_width": strconv.Itoa(kernel.Hints.VectorWidth),
		"subgroup":     strconv.FormatBool(kernel.Hints.Subgroup),
		"subgroup_2d":  scheduleTileString(kernel.Hints.Subgroup2D),
		"halo":         scheduleTileString(kernel.Hints.Halo),
		"memory":       kernel.Hints.Memory,
	}
	if directOp == "rope" {
		meta["rope_abi"] = ropeKernelABIVersion
	}
	variants := make([]eosartifact.KernelVariant, 0, len(kernelBackendEmitters))
	for _, emitter := range kernelBackendEmitters {
		entry := emitter.entry(kernel)
		source := emitter.source(kernel, directOp)
		abi, err := extractKernelABI(emitter.backend, entry, source)
		if err != nil {
			return nil, fmt.Errorf("%s variant: %w", emitter.backend, err)
		}
		variants = append(variants, eosartifact.KernelVariant{
			Backend: emitter.backend,
			Entry:   entry,
			Source:  source,
			Meta:    cloneStringMap(meta),
			ABI:     abi,
		})
	}
	return variants, nil
}

// signature returns the kernel signature prefix. For WebGPU the
// @workgroup_size is derived from the kernel's schedule hints (subgroup / tile),
// so generated compute kernels launch a full workgroup instead of a single
// thread; other backends use their static prefix.
func (e kernelBackendEmitter) signature(kernel lir.Kernel) string {
	if e.backend == eosartifact.BackendWebGPU {
		return "@compute @workgroup_size(" + webgpuWorkgroupSize(kernel.Hints) + ")\nfn "
	}
	return e.signaturePrefix
}

// webgpuWorkgroupSize derives a WGSL workgroup size from schedule hints,
// preferring an explicit subgroup/tile shape and otherwise falling back to a
// throughput-friendly 1D default (64) rather than a single thread.
func webgpuWorkgroupSize(h lir.ScheduleHints) string {
	dims := h.Subgroup2D
	if len(dims) == 0 {
		dims = h.Tile2D
	}
	if len(dims) == 0 {
		dims = h.Tile
	}
	switch len(dims) {
	case 0:
		return "64"
	case 1:
		return strconv.Itoa(atLeastOne(dims[0]))
	case 2:
		return fmt.Sprintf("%d, %d", atLeastOne(dims[0]), atLeastOne(dims[1]))
	default:
		return fmt.Sprintf("%d, %d, %d", atLeastOne(dims[0]), atLeastOne(dims[1]), atLeastOne(dims[2]))
	}
}

func atLeastOne(n int) int {
	if n < 1 {
		return 1
	}
	return n
}

func emitGenericKernelSource(emitter kernelBackendEmitter, kernel lir.Kernel) string {
	var b strings.Builder
	b.WriteString(emitter.prelude)
	b.WriteString(emitter.signature(kernel))
	b.WriteString(emitter.entry(kernel))
	b.WriteString("(")
	b.WriteString(strings.Join(emitter.params(kernel), ", "))
	b.WriteString(") {\n")
	b.WriteString("  // tile=")
	b.WriteString(scheduleTileString(kernel.Hints.Tile))
	b.WriteString(" tile_2d=")
	b.WriteString(scheduleTileString(kernel.Hints.Tile2D))
	b.WriteString(" vector_width=")
	b.WriteString(strconv.Itoa(kernel.Hints.VectorWidth))
	b.WriteString(" subgroup=")
	b.WriteString(strconv.FormatBool(kernel.Hints.Subgroup))
	b.WriteString(" subgroup_2d=")
	b.WriteString(scheduleTileString(kernel.Hints.Subgroup2D))
	b.WriteString(" halo=")
	b.WriteString(scheduleTileString(kernel.Hints.Halo))
	b.WriteString(" memory=")
	b.WriteString(kernel.Hints.Memory)
	b.WriteString("\n")
	for _, op := range kernel.Body {
		b.WriteString("  ")
		b.WriteString(renderKernelOpComment(op))
		b.WriteString("\n")
	}
	b.WriteString("}\n")
	return b.String()
}

func emitNativeKernelSourceWithEmitter(emitter nativeKernelEmitter, kernel lir.Kernel, directOp string) (string, bool) {
	switch directOp {
	case "normalize", "rmsnorm":
		if len(kernel.Inputs) != 1 || len(kernel.Outputs) != 1 {
			return "", false
		}
		if emitter.rowKernel == nil {
			return "", false
		}
		return emitter.rowKernel(kernel, emitter.normalizeBody), true
	case "layernorm":
		if len(kernel.Inputs) != 1 || len(kernel.Outputs) != 1 {
			return "", false
		}
		if emitter.rowKernel == nil {
			return "", false
		}
		return emitter.rowKernel(kernel, emitter.layerNormBody), true
	case "softmax":
		if len(kernel.Inputs) != 1 || len(kernel.Outputs) != 1 {
			return "", false
		}
		if emitter.rowKernel == nil {
			return "", false
		}
		return emitter.rowKernel(kernel, emitter.softmaxBody), true
	case "gelu":
		if len(kernel.Inputs) != 1 || len(kernel.Outputs) != 1 {
			return "", false
		}
		if emitter.geluKernel == nil {
			return "", false
		}
		return emitter.geluKernel(kernel), true
	case "rope":
		if len(kernel.Inputs) != 1 || len(kernel.Outputs) != 1 {
			return "", false
		}
		if emitter.ropeKernel != nil {
			return emitter.ropeKernel(kernel, emitter.ropeBody), true
		}
		if emitter.rowKernel == nil {
			return "", false
		}
		return emitter.rowKernel(kernel, emitter.ropeBody), true
	case "binary_add", "binary_sub", "binary_mul", "binary_div":
		if len(kernel.Inputs) != 2 || len(kernel.Outputs) != 1 {
			return "", false
		}
		if emitter.binaryKernel == nil || emitter.binaryExpr == nil {
			return "", false
		}
		return emitter.binaryKernel(kernel, emitter.binaryExpr(directOp)), true
	case "dequant":
		if len(kernel.Inputs) != 1 || len(kernel.Outputs) != 1 {
			return "", false
		}
		if emitter.dequantKernel == nil {
			return "", false
		}
		return emitter.dequantKernel(kernel), true
	case "dot", "cosine", "l2_distance":
		if len(kernel.Inputs) != 2 || len(kernel.Outputs) != 1 {
			return "", false
		}
		if emitter.scoreKernel == nil {
			return "", false
		}
		body, ok := emitter.scoreBodies[directOp]
		if !ok {
			return "", false
		}
		return emitter.scoreKernel(kernel, body), true
	default:
		return "", false
	}
}

func emitCUDARowKernel(kernel lir.Kernel, body string) string {
	var b strings.Builder
	b.WriteString("extern \"C\" __global__ void ")
	b.WriteString(kernel.Name)
	b.WriteString("_cuda(const float* in0, float* out0, int rows, int cols) {\n")
	b.WriteString(body)
	b.WriteString("}\n")
	return b.String()
}

// emitCUDARoPEKernel is like emitCUDARowKernel but takes an extra seq_len
// parameter. RoPE's rotation angle depends on a token's position *within its
// own sequence*, not on its flattened row index across a batched [B, T, D]
// launch (row = b*T + t). Passing seq_len lets the kernel body recover the
// true intra-sequence position via `row % seq_len`, keeping the embedding for
// a given token content independent of which batch row it lands in.
func emitCUDARoPEKernel(kernel lir.Kernel, body string) string {
	var b strings.Builder
	b.WriteString("extern \"C\" __global__ void ")
	b.WriteString(kernel.Name)
	b.WriteString("_cuda(const float* in0, float* out0, int rows, int cols, int seq_len) {\n")
	b.WriteString(body)
	b.WriteString("}\n")
	return b.String()
}

func emitCUDAScoreKernel(kernel lir.Kernel, body string) string {
	var b strings.Builder
	b.WriteString("extern \"C\" __global__ void ")
	b.WriteString(kernel.Name)
	b.WriteString("_cuda(const float* query, const float* docs, float* out0, int rows, int cols) {\n")
	b.WriteString(body)
	b.WriteString("}\n")
	return b.String()
}

func emitCUDAGELUKernel(kernel lir.Kernel) string {
	var b strings.Builder
	b.WriteString("extern \"C\" __global__ void ")
	b.WriteString(kernel.Name)
	b.WriteString("_cuda(const float* in0, float* out0, int elements) {\n")
	b.WriteString("    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);\n")
	b.WriteString("    if (idx >= elements) return;\n")
	b.WriteString("    float x = in0[idx];\n")
	b.WriteString("    float cubic = x * x * x;\n")
	b.WriteString("    float inner = 0.7978845608f * (x + 0.044715f * cubic);\n")
	b.WriteString("    out0[idx] = 0.5f * x * (1.0f + tanhf(inner));\n")
	b.WriteString("}\n")
	return b.String()
}

func emitCUDAElementwiseBinaryKernel(kernel lir.Kernel, expr string) string {
	var b strings.Builder
	b.WriteString("extern \"C\" __global__ void ")
	b.WriteString(kernel.Name)
	b.WriteString("_cuda(const float* lhs, const float* rhs, float* out0, int elements) {\n")
	b.WriteString("    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);\n")
	b.WriteString("    if (idx >= elements) return;\n")
	b.WriteString("    out0[idx] = ")
	b.WriteString(expr)
	b.WriteString(";\n")
	b.WriteString("}\n")
	return b.String()
}

func emitCUDADequantKernel(kernel lir.Kernel) string {
	var b strings.Builder
	b.WriteString("extern \"C\" __global__ void ")
	b.WriteString(kernel.Name)
	b.WriteString("_cuda(const float* in0, float* out0, int elements) {\n")
	b.WriteString("    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);\n")
	b.WriteString("    if (idx >= elements) return;\n")
	b.WriteString("    out0[idx] = in0[idx];\n")
	b.WriteString("}\n")
	return b.String()
}

func cudaBinaryExpr(op string) string {
	switch op {
	case "binary_sub":
		return "lhs[idx] - rhs[idx]"
	case "binary_mul":
		return "lhs[idx] * rhs[idx]"
	case "binary_div":
		return "lhs[idx] / rhs[idx]"
	default:
		return "lhs[idx] + rhs[idx]"
	}
}

func emitMetalRowKernel(kernel lir.Kernel, body string) string {
	var b strings.Builder
	b.WriteString("#include <metal_stdlib>\nusing namespace metal;\n\n")
	b.WriteString("kernel void ")
	b.WriteString(kernel.Name)
	b.WriteString("_metal(")
	b.WriteString("const device float* in0 [[buffer(0)]], ")
	b.WriteString("device float* out0 [[buffer(1)]], ")
	b.WriteString("constant int& rows [[buffer(2)]], ")
	b.WriteString("constant int& cols [[buffer(3)]], ")
	b.WriteString("uint gid [[thread_position_in_grid]]) {\n")
	b.WriteString(body)
	b.WriteString("}\n")
	return b.String()
}

func emitMetalRoPEKernel(kernel lir.Kernel, body string) string {
	var b strings.Builder
	b.WriteString("#include <metal_stdlib>\nusing namespace metal;\n\n")
	b.WriteString("kernel void ")
	b.WriteString(kernel.Name)
	b.WriteString("_metal(")
	b.WriteString("const device float* in0 [[buffer(0)]], ")
	b.WriteString("device float* out0 [[buffer(1)]], ")
	b.WriteString("constant int& rows [[buffer(2)]], ")
	b.WriteString("constant int& cols [[buffer(3)]], ")
	b.WriteString("constant int& seq_len [[buffer(4)]], ")
	b.WriteString("uint gid [[thread_position_in_grid]]) {\n")
	b.WriteString(body)
	b.WriteString("}\n")
	return b.String()
}

func emitMetalScoreKernel(kernel lir.Kernel, body string) string {
	var b strings.Builder
	b.WriteString("#include <metal_stdlib>\nusing namespace metal;\n\n")
	b.WriteString("kernel void ")
	b.WriteString(kernel.Name)
	b.WriteString("_metal(")
	b.WriteString("const device float* query [[buffer(0)]], ")
	b.WriteString("const device float* docs [[buffer(1)]], ")
	b.WriteString("device float* out0 [[buffer(2)]], ")
	b.WriteString("constant int& rows [[buffer(3)]], ")
	b.WriteString("constant int& cols [[buffer(4)]], ")
	b.WriteString("uint gid [[thread_position_in_grid]]) {\n")
	b.WriteString(body)
	b.WriteString("}\n")
	return b.String()
}

func emitMetalGELUKernel(kernel lir.Kernel) string {
	var b strings.Builder
	b.WriteString("#include <metal_stdlib>\nusing namespace metal;\n\n")
	b.WriteString("kernel void ")
	b.WriteString(kernel.Name)
	b.WriteString("_metal(")
	b.WriteString("const device float* in0 [[buffer(0)]], ")
	b.WriteString("device float* out0 [[buffer(1)]], ")
	b.WriteString("constant int& elements [[buffer(2)]], ")
	b.WriteString("uint gid [[thread_position_in_grid]]) {\n")
	b.WriteString("    if ((int)gid >= elements) return;\n")
	b.WriteString("    float x = in0[gid];\n")
	b.WriteString("    float cubic = x * x * x;\n")
	b.WriteString("    float inner = 0.7978845608f * (x + 0.044715f * cubic);\n")
	b.WriteString("    out0[gid] = 0.5f * x * (1.0f + tanh(inner));\n")
	b.WriteString("}\n")
	return b.String()
}

func emitMetalElementwiseBinaryKernel(kernel lir.Kernel, expr string) string {
	var b strings.Builder
	b.WriteString("#include <metal_stdlib>\nusing namespace metal;\n\n")
	b.WriteString("kernel void ")
	b.WriteString(kernel.Name)
	b.WriteString("_metal(")
	b.WriteString("const device float* lhs [[buffer(0)]], ")
	b.WriteString("const device float* rhs [[buffer(1)]], ")
	b.WriteString("device float* out0 [[buffer(2)]], ")
	b.WriteString("constant int& elements [[buffer(3)]], ")
	b.WriteString("uint gid [[thread_position_in_grid]]) {\n")
	b.WriteString("    if ((int)gid >= elements) return;\n")
	b.WriteString("    out0[gid] = ")
	b.WriteString(expr)
	b.WriteString(";\n")
	b.WriteString("}\n")
	return b.String()
}

func emitMetalDequantKernel(kernel lir.Kernel) string {
	var b strings.Builder
	b.WriteString("#include <metal_stdlib>\nusing namespace metal;\n\n")
	b.WriteString("kernel void ")
	b.WriteString(kernel.Name)
	b.WriteString("_metal(")
	b.WriteString("const device float* in0 [[buffer(0)]], ")
	b.WriteString("device float* out0 [[buffer(1)]], ")
	b.WriteString("constant int& elements [[buffer(2)]], ")
	b.WriteString("uint gid [[thread_position_in_grid]]) {\n")
	b.WriteString("    if ((int)gid >= elements) return;\n")
	b.WriteString("    out0[gid] = in0[gid];\n")
	b.WriteString("}\n")
	return b.String()
}

func metalBinaryExpr(op string) string {
	switch op {
	case "binary_sub":
		return "lhs[gid] - rhs[gid]"
	case "binary_mul":
		return "lhs[gid] * rhs[gid]"
	case "binary_div":
		return "lhs[gid] / rhs[gid]"
	default:
		return "lhs[gid] + rhs[gid]"
	}
}

func cudaKernelParams(kernel lir.Kernel) []string {
	params := make([]string, 0, len(kernel.Inputs)+len(kernel.Outputs))
	for _, input := range kernel.Inputs {
		params = append(params, "const "+cudaType(input)+"* "+input.Name)
	}
	for _, output := range kernel.Outputs {
		params = append(params, cudaType(output)+"* "+output.Name)
	}
	params = append(params, "int gid")
	return params
}

func metalKernelParams(kernel lir.Kernel) []string {
	params := make([]string, 0, len(kernel.Inputs)+len(kernel.Outputs)+1)
	for i, input := range kernel.Inputs {
		params = append(params, "const device "+metalType(input)+"* "+input.Name+" [[buffer("+strconv.Itoa(i)+")]]")
	}
	base := len(kernel.Inputs)
	for i, output := range kernel.Outputs {
		params = append(params, "device "+metalType(output)+"* "+output.Name+" [[buffer("+strconv.Itoa(base+i)+")]]")
	}
	params = append(params, "uint gid [[thread_position_in_grid]]")
	return params
}

func noKernelParams(kernel lir.Kernel) []string {
	return nil
}

func cudaType(v lir.Value) string {
	switch v.DType {
	case "f16":
		return "half"
	case "f32":
		return "float"
	case "i32":
		return "int"
	default:
		return "float"
	}
}

func metalType(v lir.Value) string {
	switch v.DType {
	case "f16":
		return "half"
	case "f32":
		return "float"
	case "i32":
		return "int"
	default:
		return "float"
	}
}

func renderKernelOpComment(op lir.KernelOp) string {
	var b strings.Builder
	b.WriteString("// ")
	b.WriteString(string(op.Kind))
	b.WriteString(" ")
	b.WriteString(op.Op)
	if len(op.Inputs) > 0 {
		b.WriteString(" in=")
		b.WriteString(strings.Join(op.Inputs, ","))
	}
	if len(op.Outputs) > 0 {
		b.WriteString(" out=")
		b.WriteString(strings.Join(op.Outputs, ","))
	}
	return b.String()
}

func scheduleTileString(tile []int) string {
	if len(tile) == 0 {
		return "[]"
	}
	parts := make([]string, 0, len(tile))
	for _, n := range tile {
		parts = append(parts, strconv.Itoa(n))
	}
	return "[" + strings.Join(parts, ",") + "]"
}

func dimTexts(dims []hir.DimExpr) []string {
	out := make([]string, 0, len(dims))
	for _, dim := range dims {
		out = append(out, dim.Name)
	}
	return out
}

func resultNameForCallable(d *syntax.CallableDecl) string {
	if d.Kind == syntax.CallablePipeline && len(d.Results) > 0 {
		return d.Results[0].Name
	}
	if d.Kind == syntax.CallableKernel {
		return "result"
	}
	switch d.Name {
	case "embed":
		return "embeddings"
	case "decode_step":
		return "logits"
	case "score":
		return "scores"
	case "rerank":
		return "top_ids"
	case "rerank_candidates_packed":
		return "candidates"
	case "select_scores":
		return "top_scores"
	default:
		return "result"
	}
}

func callableNameSet(file *syntax.File, kind syntax.CallableKind) map[string]bool {
	out := map[string]bool{}
	for _, decl := range file.Decls {
		callable, ok := decl.(*syntax.CallableDecl)
		if ok && callable.Kind == kind {
			out[callable.Name] = true
		}
	}
	return out
}

func collectOpsFromStmt(callable *syntax.CallableDecl, stmt syntax.Stmt, kernels map[string]bool, consts map[string]string) []mir.Op {
	switch s := stmt.(type) {
	case *syntax.LetStmt:
		return collectOpsFromExpr(callable.Name+"."+s.Name, s.Expr, []string{s.Name}, kernels, consts)
	case *syntax.ReturnStmt:
		exprs := returnStmtExprs(s)
		results := callableResultFields(callable)
		out := []mir.Op{}
		for i := 0; i < len(exprs) && i < len(results); i++ {
			out = append(out, collectOpsFromExpr(callable.Name+".return."+results[i].Name, exprs[i], []string{results[i].Name}, kernels, consts)...)
		}
		return out
	case *syntax.ExprStmt:
		return collectOpsFromExpr(callable.Name+".expr", s.Expr, nil, kernels, consts)
	default:
		return nil
	}
}

func collectOpsFromExpr(name string, expr syntax.Expr, outputs []string, kernels map[string]bool, consts map[string]string) []mir.Op {
	switch e := expr.(type) {
	case *syntax.CallExpr:
		ops := []mir.Op{}
		inputs := make([]string, 0, len(e.Args))
		for i, arg := range e.Args {
			switch arg.(type) {
			case *syntax.IdentExpr, *syntax.NumberExpr, *syntax.StringExpr:
				inputs = append(inputs, exprName(arg))
			default:
				temp := mirTempName(name, i, arg)
				ops = append(ops, collectOpsFromExpr(name+".arg"+strconv.Itoa(i), arg, []string{temp}, kernels, consts)...)
				inputs = append(inputs, temp)
			}
		}
		ops = append(ops, mir.Op{
			Name:    name,
			Kind:    lowerOpKind(e, kernels),
			Callee:  e.Callee,
			Inputs:  inputs,
			Outputs: append([]string(nil), outputs...),
		})
		return ops
	case *syntax.BinaryExpr:
		_, leftIsScalar := scalarExprValue(e.Left, consts)
		_, rightIsScalar := scalarExprValue(e.Right, consts)
		ops := []mir.Op{}
		leftName := mirOperandName(name, "lhs", e.Left, &ops, kernels, consts)
		rightName := mirOperandName(name, "rhs", e.Right, &ops, kernels, consts)
		callee := binaryKernelName(e.Op)
		if leftIsScalar || rightIsScalar {
			callee = "scalar_binary"
		}
		ops = append(ops, mir.Op{
			Name:    name,
			Kind:    mir.OpPointwise,
			Callee:  callee,
			Inputs:  []string{leftName, rightName},
			Outputs: append([]string(nil), outputs...),
		})
		return ops
	default:
		return nil
	}
}

func mirOperandName(name, side string, expr syntax.Expr, ops *[]mir.Op, kernels map[string]bool, consts map[string]string) string {
	switch expr.(type) {
	case *syntax.IdentExpr, *syntax.NumberExpr, *syntax.StringExpr:
		return exprName(expr)
	default:
		temp := sanitizeTempName(name + "_" + side + "_" + exprName(expr))
		*ops = append(*ops, collectOpsFromExpr(name+"."+side, expr, []string{temp}, kernels, consts)...)
		return temp
	}
}

func mirTempName(name string, index int, expr syntax.Expr) string {
	return sanitizeTempName(fmt.Sprintf("%s_arg%d_%s", name, index, exprName(expr)))
}

func sanitizeTempName(name string) string {
	var b strings.Builder
	for _, r := range name {
		switch {
		case r >= 'A' && r <= 'Z', r >= 'a' && r <= 'z', r >= '0' && r <= '9', r == '_':
			b.WriteRune(r)
		default:
			b.WriteRune('_')
		}
	}
	out := b.String()
	if out == "" {
		return "temp"
	}
	if out[0] >= '0' && out[0] <= '9' {
		out = "temp_" + out
	}
	return out
}

func lowerOpKind(call *syntax.CallExpr, kernels map[string]bool) mir.OpKind {
	if call.Intrinsic && (call.Callee == "matmul" || call.Callee == "scaled_attention_scores") {
		return mir.OpMatMul
	}
	switch call.Callee {
	case "gather":
		return mir.OpGather
	case "dequant":
		return mir.OpDequant
	case "topk":
		return mir.OpTopK
	case "softmax":
		return mir.OpSoftmax
	case "masked_softmax":
		return mir.OpSoftmax
	case "rope":
		return mir.OpRoPE
	case "mean_pool":
		return mir.OpReduce
	case "kv_read":
		return mir.OpKVRead
	case "kv_write":
		return mir.OpKVWrite
	case "dot", "cosine", "l2_distance", "maxsim":
		return mir.OpScore
	case "retention_loss":
		return mir.OpReduce
	case "softcap_swiglu":
		return mir.OpPointwise
	case "lora_linear":
		return mir.OpMatMul
	case "routed_topk", "kl_retention_loss":
		return mir.OpReduce
	case "tanh", "sign_ste", "token_interact":
		return mir.OpPointwise
	case "sparse_attention":
		return mir.OpSparseAttention
	case "turbo_sparse_attention":
		return mir.OpTurboSparseAttention
	case "rmsnorm", "normalize", "layernorm", "gelu":
		return mir.OpPointwise
	default:
		if kernels[call.Callee] {
			return mir.OpKernel
		}
		return mir.OpPointwise
	}
}

func exprArgNames(args []syntax.Expr) []string {
	out := make([]string, 0, len(args))
	for _, arg := range args {
		out = append(out, exprName(arg))
	}
	return out
}

func exprName(expr syntax.Expr) string {
	switch e := expr.(type) {
	case *syntax.IdentExpr:
		return e.Name
	case *syntax.NumberExpr:
		return e.Text
	case *syntax.StringExpr:
		return strconvSafeName(e.Value)
	case *syntax.CallExpr:
		return e.Callee
	case *syntax.BinaryExpr:
		return exprName(e.Left) + "_" + sanitizeOp(e.Op) + "_" + exprName(e.Right)
	default:
		return "value"
	}
}

func sanitizeOp(op string) string {
	switch op {
	case "+":
		return "add"
	case "-":
		return "sub"
	case "*":
		return "mul"
	case "/":
		return "div"
	default:
		return "op"
	}
}

func strconvSafeName(in string) string {
	if in == "" {
		return "string"
	}
	return strings.ReplaceAll(in, " ", "_")
}

type moduleTypeEnv struct {
	params    map[string]hir.Type
	callables map[string]*syntax.CallableDecl
	consts    map[string]string
}

func newModuleTypeEnv(file *syntax.File) moduleTypeEnv {
	env := moduleTypeEnv{
		params:    map[string]hir.Type{},
		callables: map[string]*syntax.CallableDecl{},
		consts:    map[string]string{},
	}
	if file == nil {
		return env
	}
	for _, decl := range file.Decls {
		switch d := decl.(type) {
		case *syntax.ParamDecl:
			env.params[d.Name] = lowerType(d.Type)
		case *syntax.ConstDecl:
			env.consts[d.Name] = strings.TrimSpace(d.Value)
		case *syntax.CallableDecl:
			env.callables[d.Name] = d
		}
	}
	return env
}

func (e moduleTypeEnv) forCallable(callable *syntax.CallableDecl) map[string]hir.Type {
	out := map[string]hir.Type{}
	for name, typ := range e.params {
		out[name] = typ
	}
	for _, param := range callable.Params {
		out[param.Name] = lowerType(param.Type)
	}
	return out
}

func lowerStmtToPlan(stmt syntax.Stmt, callable *syntax.CallableDecl, env map[string]hir.Type, kernels map[string]bool, consts map[string]string) ([]eosartifact.Step, []lir.Buffer, []lir.Kernel, error) {
	switch s := stmt.(type) {
	case *syntax.LetStmt:
		typ, steps, buffers, kernelsAdded, err := inferExprPlan(s.Expr, s.Name, callable, env, kernels, consts)
		if err != nil {
			return nil, nil, nil, err
		}
		env[s.Name] = typ
		buffers = appendIfMissingBuffer(buffers, bufferForValue(s.Name, typ, false))
		return withStepEntry(steps, callable.Name), buffers, kernelsAdded, nil
	case *syntax.ReturnStmt:
		exprs := returnStmtExprs(s)
		results := callableResultFields(callable)
		steps := []eosartifact.Step{}
		buffers := []lir.Buffer{}
		kernelsAdded := []lir.Kernel{}
		outputs := make([]string, 0, len(results))
		for i := 0; i < len(exprs) && i < len(results); i++ {
			name := results[i].Name
			typ, exprSteps, exprBuffers, exprKernels, err := inferExprPlan(exprs[i], name, callable, env, kernels, consts)
			if err != nil {
				return nil, nil, nil, err
			}
			env[name] = typ
			steps = append(steps, exprSteps...)
			for _, buf := range exprBuffers {
				buffers = appendIfMissingBuffer(buffers, buf)
			}
			buffers = appendIfMissingBuffer(buffers, bufferForValue(name, typ, false))
			kernelsAdded = appendKernelsIfMissing(kernelsAdded, exprKernels...)
			outputs = append(outputs, name)
		}
		steps = append(steps, eosartifact.Step{Kind: eosartifact.StepReturn, Outputs: outputs})
		return withStepEntry(steps, callable.Name), buffers, kernelsAdded, nil
	case *syntax.ExprStmt:
		_, steps, buffers, kernelsAdded, err := inferExprPlan(s.Expr, "", callable, env, kernels, consts)
		if err != nil {
			return nil, nil, nil, err
		}
		return withStepEntry(steps, callable.Name), buffers, kernelsAdded, nil
	default:
		return nil, nil, nil, nil
	}
}

func inferExprPlan(expr syntax.Expr, output string, callable *syntax.CallableDecl, env map[string]hir.Type, kernels map[string]bool, consts map[string]string) (hir.Type, []eosartifact.Step, []lir.Buffer, []lir.Kernel, error) {
	switch e := expr.(type) {
	case *syntax.IdentExpr:
		typ, ok := env[e.Name]
		if !ok {
			if _, isConst := consts[e.Name]; isConst {
				return scalarHIRType(), nil, nil, nil, nil
			}
			scope := "expression"
			if callable != nil {
				scope = callable.Name
			}
			return hir.Type{}, nil, nil, nil, fmt.Errorf("unknown identifier %q in %s", e.Name, scope)
		}
		if output != "" && output != e.Name {
			return typ,
				[]eosartifact.Step{{Kind: eosartifact.StepAlias, Name: output, Inputs: []string{e.Name}, Outputs: []string{output}}},
				[]lir.Buffer{bufferForValue(output, typ, false)},
				nil,
				nil
		}
		return typ, nil, nil, nil, nil
	case *syntax.BinaryExpr:
		return inferBinaryExprPlan(e, output, callable, env, kernels, consts)
	case *syntax.CallExpr:
		return inferCallPlan(e, output, env, kernels, consts)
	default:
		return hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: "f32"}}, nil, nil, nil, nil
	}
}

func inferBinaryExprPlan(e *syntax.BinaryExpr, output string, callable *syntax.CallableDecl, env map[string]hir.Type, kernels map[string]bool, consts map[string]string) (hir.Type, []eosartifact.Step, []lir.Buffer, []lir.Kernel, error) {
	leftScalar, leftIsScalar := scalarExprValue(e.Left, consts)
	rightScalar, rightIsScalar := scalarExprValue(e.Right, consts)
	if leftIsScalar && rightIsScalar {
		return hir.Type{}, nil, nil, nil, fmt.Errorf("binary operator %q requires a tensor operand", e.Op)
	}
	if leftIsScalar || rightIsScalar {
		scalar := rightScalar
		side := "rhs"
		tensorExpr := e.Left
		tensorSide := "lhs"
		if leftIsScalar {
			scalar = leftScalar
			side = "lhs"
			tensorExpr = e.Right
			tensorSide = "rhs"
		}
		tensorType, tensorName, steps, buffers, newKernels, err := materializeBinaryOperand(tensorExpr, output, tensorSide, env, kernels, consts)
		if err != nil {
			return hir.Type{}, nil, nil, nil, err
		}
		if output == "" {
			return tensorType, steps, buffers, newKernels, nil
		}
		kernelName := scalarBinaryKernelName(e.Op, side, scalar)
		attrs := map[string]string{"op": e.Op, "scalar": scalar, "side": side}
		steps = append(steps, eosartifact.Step{Kind: eosartifact.StepLaunchKernel, Name: kernelName, Kernel: kernelName, Inputs: []string{tensorName}, Outputs: []string{output}, Attributes: attrs})
		buffers = appendIfMissingBuffer(buffers, bufferForValue(output, tensorType, false))
		newKernels = appendKernelsIfMissing(newKernels, synthesizeScalarBinaryKernel(e, tensorType, scalar, side))
		return tensorType, steps, buffers, newKernels, nil
	}
	leftType, leftName, steps, buffers, newKernels, err := materializeBinaryOperand(e.Left, output, "lhs", env, kernels, consts)
	if err != nil {
		return hir.Type{}, nil, nil, nil, err
	}
	rightType, rightName, rightSteps, rightBuffers, rightKernels, err := materializeBinaryOperand(e.Right, output, "rhs", env, kernels, consts)
	if err != nil {
		return hir.Type{}, nil, nil, nil, err
	}
	_ = rightType
	steps = append(steps, rightSteps...)
	for _, buf := range rightBuffers {
		buffers = appendIfMissingBuffer(buffers, buf)
	}
	newKernels = appendKernelsIfMissing(newKernels, rightKernels...)
	if output == "" {
		return leftType, steps, buffers, newKernels, nil
	}
	name := binaryKernelName(e.Op)
	steps = append(steps, eosartifact.Step{Kind: eosartifact.StepLaunchKernel, Name: name, Kernel: name, Inputs: []string{leftName, rightName}, Outputs: []string{output}})
	buffers = appendIfMissingBuffer(buffers, bufferForValue(output, leftType, false))
	newKernels = appendKernelsIfMissing(newKernels, synthesizeBinaryKernel(e, leftType, env, consts))
	return leftType, steps, buffers, newKernels, nil
}

func materializeBinaryOperand(expr syntax.Expr, output, side string, env map[string]hir.Type, kernels map[string]bool, consts map[string]string) (hir.Type, string, []eosartifact.Step, []lir.Buffer, []lir.Kernel, error) {
	if ident, ok := expr.(*syntax.IdentExpr); ok {
		typ, found := env[ident.Name]
		if !found {
			if _, isConst := consts[ident.Name]; isConst {
				return scalarHIRType(), ident.Name, nil, nil, nil, nil
			}
			return hir.Type{}, "", nil, nil, nil, fmt.Errorf("unknown identifier %q", ident.Name)
		}
		return typ, ident.Name, nil, nil, nil, nil
	}
	base := output
	if base == "" {
		base = "value"
	}
	temp := sanitizeTempName(fmt.Sprintf("%s_%s_%s", base, side, exprName(expr)))
	typ, steps, buffers, newKernels, err := inferExprPlan(expr, temp, nil, env, kernels, consts)
	if err != nil {
		return hir.Type{}, "", nil, nil, nil, err
	}
	return typ, temp, steps, buffers, newKernels, nil
}

func scalarExprValue(expr syntax.Expr, consts map[string]string) (string, bool) {
	switch e := expr.(type) {
	case *syntax.NumberExpr:
		text := strings.TrimSpace(e.Text)
		if _, err := strconv.ParseFloat(text, 64); err != nil {
			return "", false
		}
		return text, true
	case *syntax.IdentExpr:
		if text, ok := consts[e.Name]; ok {
			text = strings.TrimSpace(text)
			if _, err := strconv.ParseFloat(text, 64); err != nil {
				return "", false
			}
			return text, true
		}
	}
	return "", false
}

func scalarBinaryKernelName(op, side, scalar string) string {
	suffix := sanitizeTempName(strings.ReplaceAll(scalar, ".", "_"))
	suffix = strings.ReplaceAll(suffix, "-", "m")
	return sanitizeTempName(fmt.Sprintf("scalar_binary_%s_%s_%s", sanitizeOp(op), side, suffix))
}

func inferCallPlan(call *syntax.CallExpr, output string, env map[string]hir.Type, kernels map[string]bool, consts map[string]string) (hir.Type, []eosartifact.Step, []lir.Buffer, []lir.Kernel, error) {
	if !call.Intrinsic && call.Callee == "topk" {
		if len(call.Args) != 2 {
			return hir.Type{}, nil, nil, nil, fmt.Errorf("topk expects 2 args")
		}
		scoreType, scoreName, steps, buffers, newKernels, err := materializeCallArg(call.Args[0], output, call.Callee, 0, env, kernels, consts)
		if err != nil {
			return hir.Type{}, nil, nil, nil, err
		}
		k, ok := topKLiteralExpr(call.Args[1])
		if !ok {
			return hir.Type{}, nil, nil, nil, fmt.Errorf("topk requires a positive integer literal limit")
		}
		out := hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: "i32"}}
		switch {
		case isRank1HIRTensor(scoreType):
			out.Tensor.Shape = []hir.DimExpr{{Name: fmt.Sprintf("%d", k)}}
		case isRank2HIRTensor(scoreType):
			out.Tensor.Shape = []hir.DimExpr{
				{Name: scoreType.Tensor.Shape[0].Name},
				{Name: fmt.Sprintf("%d", k)},
			}
		default:
			return hir.Type{}, nil, nil, nil, fmt.Errorf("topk expects rank-1 or rank-2 score input")
		}
		steps = append(steps, eosartifact.Step{
			Kind:       eosartifact.StepTopK,
			Name:       call.Callee,
			Inputs:     []string{scoreName},
			Outputs:    maybeOutput(output),
			Attributes: map[string]string{"k": fmt.Sprintf("%d", k)},
		})
		buffers = appendOutputBuffer(buffers, output, out)
		return out, steps, buffers, newKernels, nil
	}
	if !call.Intrinsic && call.Callee == "sparse_attention" {
		return inferSparseAttentionCallPlan(call, output, env, kernels, consts)
	}
	if !call.Intrinsic && call.Callee == "turbo_sparse_attention" {
		return inferTurboSparseAttentionCallPlan(call, output, env, kernels, consts)
	}

	inputs := make([]string, 0, len(call.Args))
	argTypes := make([]hir.Type, 0, len(call.Args))
	steps := []eosartifact.Step{}
	buffers := []lir.Buffer{}
	newKernels := []lir.Kernel{}
	for _, arg := range call.Args {
		typ, err := inferExprType(arg, env, consts)
		if err != nil {
			return hir.Type{}, nil, nil, nil, err
		}
		argTypes = append(argTypes, typ)
	}
	for i, arg := range call.Args {
		_, name, argSteps, argBuffers, argKernels, err := materializeCallArg(arg, output, call.Callee, i, env, kernels, consts)
		if err != nil {
			return hir.Type{}, nil, nil, nil, err
		}
		steps = append(steps, argSteps...)
		for _, buf := range argBuffers {
			buffers = appendIfMissingBuffer(buffers, buf)
		}
		newKernels = appendKernelsIfMissing(newKernels, argKernels...)
		inputs = append(inputs, name)
	}
	switch {
	case call.Intrinsic && (call.Callee == "matmul" || call.Callee == "scaled_attention_scores"):
		if len(call.Args) != 2 {
			return hir.Type{}, nil, nil, nil, fmt.Errorf("@%s expects 2 args", call.Callee)
		}
		lhs := argTypes[0]
		rhs := argTypes[1]
		out := hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: lhs.Tensor.DType}}
		if lhs.Tensor != nil && rhs.Tensor != nil && len(lhs.Tensor.Shape) == 2 && len(rhs.Tensor.Shape) == 2 {
			out.Tensor.Shape = []hir.DimExpr{{Name: lhs.Tensor.Shape[0].Name}, {Name: rhs.Tensor.Shape[1].Name}}
		}
		if lhs.Tensor != nil && rhs.Tensor != nil && len(lhs.Tensor.Shape) == 3 && len(rhs.Tensor.Shape) == 2 {
			out.Tensor.Shape = []hir.DimExpr{{Name: lhs.Tensor.Shape[0].Name}, {Name: lhs.Tensor.Shape[1].Name}, {Name: rhs.Tensor.Shape[1].Name}}
		}
		if lhs.Tensor != nil && rhs.Tensor != nil && len(lhs.Tensor.Shape) == 3 && len(rhs.Tensor.Shape) == 3 {
			out.Tensor.Shape = []hir.DimExpr{{Name: lhs.Tensor.Shape[0].Name}, {Name: lhs.Tensor.Shape[1].Name}, {Name: rhs.Tensor.Shape[2].Name}}
		}
		var attrs map[string]string
		if call.Callee == "scaled_attention_scores" {
			attrs = map[string]string{"scale": "rsqrt_rhs_rows"}
		}
		steps = append(steps, eosartifact.Step{Kind: eosartifact.StepMatMul, Name: call.Callee, Inputs: inputs, Outputs: maybeOutput(output), Attributes: attrs})
		buffers = appendOutputBuffer(buffers, output, out)
		return out, steps, buffers, newKernels, nil
	case call.Callee == "transpose":
		if len(call.Args) != 1 {
			return hir.Type{}, nil, nil, nil, fmt.Errorf("transpose expects 1 arg")
		}
		in := argTypes[0]
		out := hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: in.Tensor.DType}}
		if isRank2HIRTensor(in) {
			out.Tensor.Shape = []hir.DimExpr{{Name: in.Tensor.Shape[1].Name}, {Name: in.Tensor.Shape[0].Name}}
		}
		if isRank3HIRTensor(in) {
			out.Tensor.Shape = []hir.DimExpr{{Name: in.Tensor.Shape[0].Name}, {Name: in.Tensor.Shape[2].Name}, {Name: in.Tensor.Shape[1].Name}}
		}
		steps = append(steps, eosartifact.Step{Kind: eosartifact.StepTranspose, Name: call.Callee, Inputs: inputs, Outputs: maybeOutput(output)})
		buffers = appendOutputBuffer(buffers, output, out)
		return out, steps, buffers, newKernels, nil
	case call.Callee == "gather":
		if len(call.Args) != 2 {
			return hir.Type{}, nil, nil, nil, fmt.Errorf("gather expects 2 args")
		}
		table := argTypes[0]
		index := argTypes[1]
		out := hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: table.Tensor.DType}}
		if table.Tensor != nil && index.Tensor != nil && len(table.Tensor.Shape) == 1 && len(index.Tensor.Shape) == 1 {
			out.Tensor.Shape = []hir.DimExpr{{Name: index.Tensor.Shape[0].Name}}
		}
		if table.Tensor != nil && index.Tensor != nil && len(table.Tensor.Shape) == 2 && len(index.Tensor.Shape) == 1 {
			out.Tensor.Shape = []hir.DimExpr{{Name: index.Tensor.Shape[0].Name}, {Name: table.Tensor.Shape[1].Name}}
		}
		gatherMode := ""
		if table.Tensor != nil && index.Tensor != nil && len(table.Tensor.Shape) == 2 && len(index.Tensor.Shape) == 2 {
			if sameSymbolicDim(table.Tensor.Shape[0].Name, index.Tensor.Shape[0].Name) {
				out.Tensor.Shape = []hir.DimExpr{{Name: index.Tensor.Shape[0].Name}, {Name: index.Tensor.Shape[1].Name}}
				gatherMode = "batched"
			} else {
				out.Tensor.Shape = []hir.DimExpr{{Name: index.Tensor.Shape[0].Name}, {Name: index.Tensor.Shape[1].Name}, {Name: table.Tensor.Shape[1].Name}}
				gatherMode = "shared"
			}
		}
		if table.Tensor != nil && index.Tensor != nil && len(table.Tensor.Shape) == 3 && len(index.Tensor.Shape) == 2 {
			out.Tensor.Shape = []hir.DimExpr{{Name: index.Tensor.Shape[0].Name}, {Name: index.Tensor.Shape[1].Name}, {Name: table.Tensor.Shape[2].Name}}
			gatherMode = "batched"
		}
		attrs := map[string]string(nil)
		if gatherMode != "" {
			attrs = map[string]string{"mode": gatherMode}
		}
		steps = append(steps, eosartifact.Step{Kind: eosartifact.StepGather, Name: call.Callee, Inputs: inputs, Outputs: maybeOutput(output), Attributes: attrs})
		buffers = appendOutputBuffer(buffers, output, out)
		return out, steps, buffers, newKernels, nil
	case call.Callee == "pack_candidates":
		if len(call.Args) != 3 {
			return hir.Type{}, nil, nil, nil, fmt.Errorf("pack_candidates expects 3 args")
		}
		ids := argTypes[0]
		scores := argTypes[1]
		docs := argTypes[2]
		out := hir.Type{Kind: hir.TypeCandidatePack, CandidatePack: &hir.CandidatePackType{}}
		if isRank1HIRTensor(ids) && isRank1HIRTensor(scores) && isRank2HIRTensor(docs) {
			out.CandidatePack.Shape = []hir.DimExpr{{Name: docs.Tensor.Shape[0].Name}, {Name: docs.Tensor.Shape[1].Name}}
		}
		if isRank2HIRTensor(ids) && isRank2HIRTensor(scores) && isRank3HIRTensor(docs) {
			out.CandidatePack.Shape = []hir.DimExpr{{Name: docs.Tensor.Shape[0].Name}, {Name: docs.Tensor.Shape[1].Name}, {Name: docs.Tensor.Shape[2].Name}}
		}
		steps = append(steps, eosartifact.Step{Kind: eosartifact.StepPack, Name: call.Callee, Inputs: inputs, Outputs: maybeOutput(output)})
		buffers = appendOutputBuffer(buffers, output, out)
		return out, steps, buffers, newKernels, nil
	case call.Callee == "kv_read":
		out := hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: "f16", Shape: []hir.DimExpr{{Name: "T"}, {Name: "D"}}}}
		steps = append(steps, eosartifact.Step{Kind: eosartifact.StepKVRead, Name: call.Callee, Inputs: inputs, Outputs: maybeOutput(output)})
		buffers = appendOutputBuffer(buffers, output, out)
		return out, steps, buffers, newKernels, nil
	case call.Callee == "kv_write":
		steps = append(steps, eosartifact.Step{Kind: eosartifact.StepKVWrite, Name: call.Callee, Inputs: inputs})
		return hir.Type{Kind: hir.TypeKVCache}, steps, buffers, newKernels, nil
	case call.Callee == "dequant":
		in := argTypes[0]
		out := hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: "f16", Shape: dimClone(in.Tensor.Shape)}}
		steps = append(steps, eosartifact.Step{Kind: eosartifact.StepDequant, Name: call.Callee, Inputs: inputs, Outputs: maybeOutput(output)})
		buffers = appendOutputBuffer(buffers, output, out)
		return out, steps, buffers, newKernels, nil
	case call.Callee == "mean_pool":
		in := argTypes[0]
		out := hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: in.Tensor.DType}}
		if isRank2HIRTensor(in) {
			out.Tensor.Shape = []hir.DimExpr{{Name: in.Tensor.Shape[1].Name}}
		}
		if isRank3HIRTensor(in) {
			out.Tensor.Shape = []hir.DimExpr{{Name: in.Tensor.Shape[0].Name}, {Name: in.Tensor.Shape[2].Name}}
		}
		steps = append(steps, eosartifact.Step{Kind: eosartifact.StepLaunchKernel, Name: call.Callee, Kernel: call.Callee, Inputs: inputs, Outputs: maybeOutput(output)})
		buffers = appendOutputBuffer(buffers, output, out)
		newKernels = appendKernelsIfMissing(newKernels, synthesizeBuiltinKernel(call, argTypes, out))
		return out, steps, buffers, newKernels, nil
	case call.Callee == "dot" || call.Callee == "cosine" || call.Callee == "l2_distance":
		out := hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: "f32"}}
		if len(argTypes) == 2 && isRank2HIRTensor(argTypes[1]) {
			out.Tensor.Shape = []hir.DimExpr{{Name: argTypes[1].Tensor.Shape[0].Name}}
		}
		if len(argTypes) == 2 && isRank2HIRTensor(argTypes[0]) && isRank3HIRTensor(argTypes[1]) {
			out.Tensor.Shape = []hir.DimExpr{{Name: argTypes[0].Tensor.Shape[0].Name}, {Name: argTypes[1].Tensor.Shape[1].Name}}
		}
		steps = append(steps, eosartifact.Step{Kind: eosartifact.StepLaunchKernel, Name: call.Callee, Kernel: call.Callee, Inputs: inputs, Outputs: maybeOutput(output)})
		buffers = appendOutputBuffer(buffers, output, out)
		newKernels = appendKernelsIfMissing(newKernels, synthesizeBuiltinKernel(call, argTypes, out))
		return out, steps, buffers, newKernels, nil
	case call.Callee == "maxsim":
		out := hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: "f32"}}
		if len(argTypes) == 2 && isRank3HIRTensor(argTypes[0]) && isRank3HIRTensor(argTypes[1]) {
			out.Tensor.Shape = []hir.DimExpr{{Name: argTypes[0].Tensor.Shape[0].Name}, {Name: argTypes[1].Tensor.Shape[0].Name}}
		} else {
			out.Tensor.Shape = []hir.DimExpr{{Name: "1"}}
		}
		steps = append(steps, eosartifact.Step{Kind: eosartifact.StepLaunchKernel, Name: call.Callee, Kernel: call.Callee, Inputs: inputs, Outputs: maybeOutput(output)})
		buffers = appendOutputBuffer(buffers, output, out)
		newKernels = appendKernelsIfMissing(newKernels, synthesizeBuiltinKernel(call, argTypes, out))
		return out, steps, buffers, newKernels, nil
	case call.Callee == "retention_loss":
		out := hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: "f32", Shape: []hir.DimExpr{{Name: "1"}}}}
		steps = append(steps, eosartifact.Step{Kind: eosartifact.StepLaunchKernel, Name: call.Callee, Kernel: call.Callee, Inputs: inputs, Outputs: maybeOutput(output)})
		buffers = appendOutputBuffer(buffers, output, out)
		newKernels = appendKernelsIfMissing(newKernels, synthesizeBuiltinKernel(call, argTypes, out))
		return out, steps, buffers, newKernels, nil
	case call.Callee == "softcap_swiglu":
		var out hir.Type
		if len(argTypes) > 0 {
			out = argTypes[0]
		}
		tensorInputs := append([]string(nil), inputs[:prefixLen(2, len(inputs))]...)
		attrs := scalarArgAttrs(call, []string{"gate_cap", "up_cap"})
		steps = append(steps, eosartifact.Step{Kind: eosartifact.StepLaunchKernel, Name: call.Callee, Kernel: call.Callee, Inputs: tensorInputs, Outputs: maybeOutput(output), Attributes: attrs})
		buffers = appendOutputBuffer(buffers, output, out)
		newKernels = appendKernelsIfMissing(newKernels, synthesizeTensorPrefixBuiltinKernel(call, argTypes, out, tensorInputs, attrs))
		return out, steps, buffers, newKernels, nil
	case call.Callee == "lora_linear":
		out := hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: "f32", Shape: []hir.DimExpr{{Name: "1"}}}}
		if len(argTypes) >= 2 && isRank2HIRTensor(argTypes[0]) && isRank2HIRTensor(argTypes[1]) {
			out.Tensor.Shape = []hir.DimExpr{{Name: argTypes[0].Tensor.Shape[0].Name}, {Name: argTypes[1].Tensor.Shape[0].Name}}
		}
		tensorInputs := append([]string(nil), inputs[:prefixLen(4, len(inputs))]...)
		attrs := scalarArgAttrs(call, []string{"scale"})
		steps = append(steps, eosartifact.Step{Kind: eosartifact.StepLaunchKernel, Name: call.Callee, Kernel: call.Callee, Inputs: tensorInputs, Outputs: maybeOutput(output), Attributes: attrs})
		buffers = appendOutputBuffer(buffers, output, out)
		newKernels = appendKernelsIfMissing(newKernels, synthesizeTensorPrefixBuiltinKernel(call, argTypes, out, tensorInputs, attrs))
		return out, steps, buffers, newKernels, nil
	case call.Callee == "routed_topk":
		out := hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: "f32", Shape: []hir.DimExpr{{Name: "1"}, {Name: "k"}}}}
		attrs := map[string]string{}
		if len(call.Args) > 2 {
			attrs["k"] = routedTopKDimExpr(call.Args[2], consts)
		}
		if len(call.Args) > 3 {
			attrs["scale"] = exprName(call.Args[3])
		}
		if len(argTypes) > 0 && isRank2HIRTensor(argTypes[0]) {
			kDim := "k"
			if len(call.Args) > 2 {
				kDim = routedTopKDimExpr(call.Args[2], consts)
			}
			out.Tensor.Shape = []hir.DimExpr{{Name: argTypes[0].Tensor.Shape[0].Name}, {Name: kDim}}
		}
		tensorInputs := append([]string(nil), inputs[:prefixLen(2, len(inputs))]...)
		steps = append(steps, eosartifact.Step{Kind: eosartifact.StepLaunchKernel, Name: call.Callee, Kernel: call.Callee, Inputs: tensorInputs, Outputs: maybeOutput(output), Attributes: attrs})
		buffers = appendOutputBuffer(buffers, output, out)
		newKernels = appendKernelsIfMissing(newKernels, synthesizeTensorPrefixBuiltinKernel(call, argTypes, out, tensorInputs, attrs))
		return out, steps, buffers, newKernels, nil
	case call.Callee == "kl_retention_loss":
		out := hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: "f32", Shape: []hir.DimExpr{{Name: "1"}}}}
		tensorInputs := append([]string(nil), inputs[:prefixLen(2, len(inputs))]...)
		attrs := scalarArgAttrs(call, []string{"temperature"})
		steps = append(steps, eosartifact.Step{Kind: eosartifact.StepLaunchKernel, Name: call.Callee, Kernel: call.Callee, Inputs: tensorInputs, Outputs: maybeOutput(output), Attributes: attrs})
		buffers = appendOutputBuffer(buffers, output, out)
		newKernels = appendKernelsIfMissing(newKernels, synthesizeTensorPrefixBuiltinKernel(call, argTypes, out, tensorInputs, attrs))
		return out, steps, buffers, newKernels, nil
	case call.Callee == "tanh" || call.Callee == "sign_ste" || call.Callee == "token_interact":
		var out hir.Type
		if len(argTypes) > 0 {
			out = argTypes[0]
		}
		steps = append(steps, eosartifact.Step{Kind: eosartifact.StepLaunchKernel, Name: call.Callee, Kernel: call.Callee, Inputs: inputs, Outputs: maybeOutput(output)})
		buffers = appendOutputBuffer(buffers, output, out)
		newKernels = appendKernelsIfMissing(newKernels, synthesizeBuiltinKernel(call, argTypes, out))
		return out, steps, buffers, newKernels, nil
	default:
		var out hir.Type
		if len(argTypes) > 0 {
			out = argTypes[0]
		}
		if kernels[call.Callee] {
			steps = append(steps, eosartifact.Step{Kind: eosartifact.StepLaunchKernel, Name: call.Callee, Kernel: call.Callee, Inputs: inputs, Outputs: maybeOutput(output)})
			buffers = appendOutputBuffer(buffers, output, out)
			return out, steps, buffers, newKernels, nil
		}
		steps = append(steps, eosartifact.Step{Kind: eosartifact.StepLaunchKernel, Name: call.Callee, Kernel: call.Callee, Inputs: inputs, Outputs: maybeOutput(output)})
		buffers = appendOutputBuffer(buffers, output, out)
		newKernels = appendKernelsIfMissing(newKernels, synthesizeBuiltinKernel(call, argTypes, out))
		return out, steps, buffers, newKernels, nil
	}
}

func inferSparseAttentionCallPlan(call *syntax.CallExpr, output string, env map[string]hir.Type, kernels map[string]bool, consts map[string]string) (hir.Type, []eosartifact.Step, []lir.Buffer, []lir.Kernel, error) {
	if len(call.Args) != 3 && len(call.Args) != 4 {
		return hir.Type{}, nil, nil, nil, fmt.Errorf("sparse_attention expects query, key, value, and optional top_k literal")
	}
	attrs, err := sparseAttentionAttrs(call.Args, 3, call.Callee)
	if err != nil {
		return hir.Type{}, nil, nil, nil, err
	}
	argTypes, inputs, steps, buffers, newKernels, err := materializeTensorArgs(call.Args[:3], output, call.Callee, env, kernels, consts)
	if err != nil {
		return hir.Type{}, nil, nil, nil, err
	}
	out, err := sparseAttentionOutputType(argTypes)
	if err != nil {
		return hir.Type{}, nil, nil, nil, err
	}
	steps = append(steps, eosartifact.Step{
		Kind:       eosartifact.StepSparseAttention,
		Name:       call.Callee,
		Inputs:     inputs,
		Outputs:    maybeOutput(output),
		Attributes: attrs,
	})
	buffers = appendOutputBuffer(buffers, output, out)
	return out, steps, buffers, newKernels, nil
}

func inferTurboSparseAttentionCallPlan(call *syntax.CallExpr, output string, env map[string]hir.Type, kernels map[string]bool, consts map[string]string) (hir.Type, []eosartifact.Step, []lir.Buffer, []lir.Kernel, error) {
	if len(call.Args) != 5 && len(call.Args) != 6 && len(call.Args) != 8 {
		return hir.Type{}, nil, nil, nil, fmt.Errorf("turbo_sparse_attention expects query, key coords, key norms, value coords, value norms, optional top_k literal, and optional route_block_size/route_top_blocks literals")
	}
	attrs, err := turboSparseAttentionAttrs(call.Args, call.Callee)
	if err != nil {
		return hir.Type{}, nil, nil, nil, err
	}
	argTypes, inputs, steps, buffers, newKernels, err := materializeTensorArgs(call.Args[:5], output, call.Callee, env, kernels, consts)
	if err != nil {
		return hir.Type{}, nil, nil, nil, err
	}
	out, err := turboSparseAttentionOutputType(argTypes)
	if err != nil {
		return hir.Type{}, nil, nil, nil, err
	}
	steps = append(steps, eosartifact.Step{
		Kind:       eosartifact.StepTurboSparseAttention,
		Name:       call.Callee,
		Inputs:     inputs,
		Outputs:    maybeOutput(output),
		Attributes: attrs,
	})
	buffers = appendOutputBuffer(buffers, output, out)
	return out, steps, buffers, newKernels, nil
}

func sparseAttentionAttrs(args []syntax.Expr, tensorArgCount int, callee string) (map[string]string, error) {
	if len(args) == tensorArgCount {
		return nil, nil
	}
	k, ok := topKLiteralExpr(args[tensorArgCount])
	if !ok {
		return nil, fmt.Errorf("%s top_k must be a positive integer literal", callee)
	}
	return map[string]string{"top_k": fmt.Sprintf("%d", k)}, nil
}

func turboSparseAttentionAttrs(args []syntax.Expr, callee string) (map[string]string, error) {
	switch len(args) {
	case 5:
		return nil, nil
	case 6, 8:
		k, ok := topKLiteralExpr(args[5])
		if !ok {
			return nil, fmt.Errorf("%s top_k must be a positive integer literal", callee)
		}
		attrs := map[string]string{"top_k": fmt.Sprintf("%d", k)}
		if len(args) == 8 {
			blockSize, ok := topKLiteralExpr(args[6])
			if !ok {
				return nil, fmt.Errorf("%s route_block_size must be a positive integer literal", callee)
			}
			topBlocks, ok := topKLiteralExpr(args[7])
			if !ok {
				return nil, fmt.Errorf("%s route_top_blocks must be a positive integer literal", callee)
			}
			attrs["route_block_size"] = fmt.Sprintf("%d", blockSize)
			attrs["route_top_blocks"] = fmt.Sprintf("%d", topBlocks)
		}
		return attrs, nil
	default:
		return nil, fmt.Errorf("%s expects 5, 6, or 8 arguments", callee)
	}
}

func materializeTensorArgs(args []syntax.Expr, output, callee string, env map[string]hir.Type, kernels map[string]bool, consts map[string]string) ([]hir.Type, []string, []eosartifact.Step, []lir.Buffer, []lir.Kernel, error) {
	argTypes := make([]hir.Type, 0, len(args))
	inputs := make([]string, 0, len(args))
	steps := []eosartifact.Step{}
	buffers := []lir.Buffer{}
	newKernels := []lir.Kernel{}
	for _, arg := range args {
		typ, err := inferExprType(arg, env, consts)
		if err != nil {
			return nil, nil, nil, nil, nil, err
		}
		argTypes = append(argTypes, typ)
	}
	for i, arg := range args {
		_, name, argSteps, argBuffers, argKernels, err := materializeCallArg(arg, output, callee, i, env, kernels, consts)
		if err != nil {
			return nil, nil, nil, nil, nil, err
		}
		steps = append(steps, argSteps...)
		for _, buf := range argBuffers {
			buffers = appendIfMissingBuffer(buffers, buf)
		}
		newKernels = appendKernelsIfMissing(newKernels, argKernels...)
		inputs = append(inputs, name)
	}
	return argTypes, inputs, steps, buffers, newKernels, nil
}

func inferSparseAttentionExprType(call *syntax.CallExpr, env map[string]hir.Type, consts map[string]string) (hir.Type, error) {
	if len(call.Args) != 3 && len(call.Args) != 4 {
		return hir.Type{}, fmt.Errorf("sparse_attention expects query, key, value, and optional top_k literal")
	}
	if _, err := sparseAttentionAttrs(call.Args, 3, call.Callee); err != nil {
		return hir.Type{}, err
	}
	argTypes := make([]hir.Type, 0, 3)
	for _, arg := range call.Args[:3] {
		typ, err := inferExprType(arg, env, consts)
		if err != nil {
			return hir.Type{}, err
		}
		argTypes = append(argTypes, typ)
	}
	return sparseAttentionOutputType(argTypes)
}

func inferTurboSparseAttentionExprType(call *syntax.CallExpr, env map[string]hir.Type, consts map[string]string) (hir.Type, error) {
	if len(call.Args) != 5 && len(call.Args) != 6 && len(call.Args) != 8 {
		return hir.Type{}, fmt.Errorf("turbo_sparse_attention expects query, key coords, key norms, value coords, value norms, optional top_k literal, and optional route_block_size/route_top_blocks literals")
	}
	if _, err := turboSparseAttentionAttrs(call.Args, call.Callee); err != nil {
		return hir.Type{}, err
	}
	argTypes := make([]hir.Type, 0, 5)
	for _, arg := range call.Args[:5] {
		typ, err := inferExprType(arg, env, consts)
		if err != nil {
			return hir.Type{}, err
		}
		argTypes = append(argTypes, typ)
	}
	return turboSparseAttentionOutputType(argTypes)
}

func sparseAttentionOutputType(argTypes []hir.Type) (hir.Type, error) {
	if len(argTypes) != 3 {
		return hir.Type{}, fmt.Errorf("sparse_attention expects 3 tensor arguments")
	}
	if isRank2HIRTensor(argTypes[0]) && isRank2HIRTensor(argTypes[1]) && isRank2HIRTensor(argTypes[2]) {
		return hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{
			DType: argTypes[2].Tensor.DType,
			Shape: []hir.DimExpr{{Name: argTypes[0].Tensor.Shape[0].Name}, {Name: argTypes[2].Tensor.Shape[1].Name}},
		}}, nil
	}
	if isRank3HIRTensor(argTypes[0]) && isRank3HIRTensor(argTypes[1]) && isRank3HIRTensor(argTypes[2]) {
		return hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{
			DType: argTypes[2].Tensor.DType,
			Shape: []hir.DimExpr{{Name: argTypes[0].Tensor.Shape[0].Name}, {Name: argTypes[0].Tensor.Shape[1].Name}, {Name: argTypes[2].Tensor.Shape[2].Name}},
		}}, nil
	}
	return hir.Type{}, fmt.Errorf("sparse_attention expects rank-2 Q/K/V or rank-3 batched Q/K/V tensors")
}

func turboSparseAttentionOutputType(argTypes []hir.Type) (hir.Type, error) {
	if len(argTypes) != 5 {
		return hir.Type{}, fmt.Errorf("turbo_sparse_attention expects 5 tensor arguments")
	}
	query, valueCoords := argTypes[0], argTypes[3]
	if !isRank4HIRTensor(valueCoords) {
		return hir.Type{}, fmt.Errorf("turbo_sparse_attention value coords must be q*[B, D, T, 1]")
	}
	if isRank2HIRTensor(query) {
		return hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{
			DType: "f16",
			Shape: []hir.DimExpr{{Name: query.Tensor.Shape[0].Name}, {Name: valueCoords.Tensor.Shape[1].Name}},
		}}, nil
	}
	if isRank3HIRTensor(query) {
		return hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{
			DType: "f16",
			Shape: []hir.DimExpr{{Name: query.Tensor.Shape[0].Name}, {Name: query.Tensor.Shape[1].Name}, {Name: valueCoords.Tensor.Shape[1].Name}},
		}}, nil
	}
	return hir.Type{}, fmt.Errorf("turbo_sparse_attention query must be f*[Q, D] or f*[B, Q, D]")
}

func inferExprType(expr syntax.Expr, env map[string]hir.Type, consts map[string]string) (hir.Type, error) {
	switch e := expr.(type) {
	case *syntax.IdentExpr:
		typ, ok := env[e.Name]
		if !ok {
			if _, isConst := consts[e.Name]; isConst {
				return scalarHIRType(), nil
			}
			return hir.Type{}, fmt.Errorf("unknown identifier %q", e.Name)
		}
		return typ, nil
	case *syntax.BinaryExpr:
		if _, leftIsScalar := scalarExprValue(e.Left, consts); leftIsScalar {
			if _, rightIsScalar := scalarExprValue(e.Right, consts); rightIsScalar {
				return scalarHIRType(), nil
			}
			return inferExprType(e.Right, env, consts)
		}
		if _, rightIsScalar := scalarExprValue(e.Right, consts); rightIsScalar {
			return inferExprType(e.Left, env, consts)
		}
		leftType, err := inferExprType(e.Left, env, consts)
		if err != nil {
			return hir.Type{}, err
		}
		if isScalarHIRType(leftType) {
			return inferExprType(e.Right, env, consts)
		}
		return leftType, nil
	case *syntax.CallExpr:
		if !e.Intrinsic && e.Callee == "topk" {
			if len(e.Args) != 2 {
				return hir.Type{}, fmt.Errorf("topk expects 2 args")
			}
			scoreType, err := inferExprType(e.Args[0], env, consts)
			if err != nil {
				return hir.Type{}, err
			}
			k, ok := topKLiteralExpr(e.Args[1])
			if !ok {
				return hir.Type{}, fmt.Errorf("topk requires a positive integer literal limit")
			}
			switch {
			case isRank1HIRTensor(scoreType):
				return hir.Type{
					Kind: hir.TypeTensor,
					Tensor: &hir.TensorType{
						DType: "i32",
						Shape: []hir.DimExpr{{Name: fmt.Sprintf("%d", k)}},
					},
				}, nil
			case isRank2HIRTensor(scoreType):
				return hir.Type{
					Kind: hir.TypeTensor,
					Tensor: &hir.TensorType{
						DType: "i32",
						Shape: []hir.DimExpr{
							{Name: scoreType.Tensor.Shape[0].Name},
							{Name: fmt.Sprintf("%d", k)},
						},
					},
				}, nil
			default:
				return hir.Type{}, fmt.Errorf("topk expects rank-1 or rank-2 score input")
			}
		}
		if !e.Intrinsic && e.Callee == "sparse_attention" {
			return inferSparseAttentionExprType(e, env, consts)
		}
		if !e.Intrinsic && e.Callee == "turbo_sparse_attention" {
			return inferTurboSparseAttentionExprType(e, env, consts)
		}
		argTypes := make([]hir.Type, 0, len(e.Args))
		for _, arg := range e.Args {
			typ, err := inferExprType(arg, env, consts)
			if err != nil {
				return hir.Type{}, err
			}
			argTypes = append(argTypes, typ)
		}
		if !e.Intrinsic {
			if _, ok := compactMultiheadAttentionHeads(e.Callee); ok {
				if len(argTypes) != 4 {
					return hir.Type{}, fmt.Errorf("%s expects q, k, v, and attention_mask arguments", e.Callee)
				}
				if !isRank2HIRTensor(argTypes[0]) && !isRank3HIRTensor(argTypes[0]) {
					return hir.Type{}, fmt.Errorf("%s q must be rank-2 or rank-3", e.Callee)
				}
				return argTypes[0], nil
			}
		}
		if e.Intrinsic && (e.Callee == "matmul" || e.Callee == "scaled_attention_scores") && len(argTypes) == 2 {
			intrinsic := "@" + e.Callee
			if isRank2HIRTensor(argTypes[0]) {
				if !isRank2HIRTensor(argTypes[1]) {
					return hir.Type{}, fmt.Errorf("%s rank-2 lhs requires rank-2 rhs", intrinsic)
				}
				return hir.Type{
					Kind: hir.TypeTensor,
					Tensor: &hir.TensorType{
						DType: argTypes[0].Tensor.DType,
						Shape: []hir.DimExpr{{Name: argTypes[0].Tensor.Shape[0].Name}, {Name: argTypes[1].Tensor.Shape[1].Name}},
					},
				}, nil
			}
			if isRank3HIRTensor(argTypes[0]) {
				if isRank3HIRTensor(argTypes[1]) {
					return hir.Type{
						Kind: hir.TypeTensor,
						Tensor: &hir.TensorType{
							DType: argTypes[0].Tensor.DType,
							Shape: []hir.DimExpr{{Name: argTypes[0].Tensor.Shape[0].Name}, {Name: argTypes[0].Tensor.Shape[1].Name}, {Name: argTypes[1].Tensor.Shape[2].Name}},
						},
					}, nil
				}
				if !isRank2HIRTensor(argTypes[1]) {
					return hir.Type{}, fmt.Errorf("%s rank-3 lhs requires rank-2 or rank-3 rhs", intrinsic)
				}
				return hir.Type{
					Kind: hir.TypeTensor,
					Tensor: &hir.TensorType{
						DType: argTypes[0].Tensor.DType,
						Shape: []hir.DimExpr{{Name: argTypes[0].Tensor.Shape[0].Name}, {Name: argTypes[0].Tensor.Shape[1].Name}, {Name: argTypes[1].Tensor.Shape[1].Name}},
					},
				}, nil
			}
		}
		switch e.Callee {
		case "gather":
			if len(argTypes) == 2 && isRank1HIRTensor(argTypes[0]) && isRank1HIRTensor(argTypes[1]) {
				return hir.Type{
					Kind: hir.TypeTensor,
					Tensor: &hir.TensorType{
						DType: argTypes[0].Tensor.DType,
						Shape: []hir.DimExpr{{Name: argTypes[1].Tensor.Shape[0].Name}},
					},
				}, nil
			}
			if len(argTypes) == 2 && isRank2HIRTensor(argTypes[0]) && isRank1HIRTensor(argTypes[1]) {
				return hir.Type{
					Kind: hir.TypeTensor,
					Tensor: &hir.TensorType{
						DType: argTypes[0].Tensor.DType,
						Shape: []hir.DimExpr{{Name: argTypes[1].Tensor.Shape[0].Name}, {Name: argTypes[0].Tensor.Shape[1].Name}},
					},
				}, nil
			}
			if len(argTypes) == 2 && isRank2HIRTensor(argTypes[0]) && isRank2HIRTensor(argTypes[1]) {
				if sameSymbolicDim(argTypes[0].Tensor.Shape[0].Name, argTypes[1].Tensor.Shape[0].Name) {
					return hir.Type{
						Kind: hir.TypeTensor,
						Tensor: &hir.TensorType{
							DType: argTypes[0].Tensor.DType,
							Shape: []hir.DimExpr{{Name: argTypes[1].Tensor.Shape[0].Name}, {Name: argTypes[1].Tensor.Shape[1].Name}},
						},
					}, nil
				}
				return hir.Type{
					Kind: hir.TypeTensor,
					Tensor: &hir.TensorType{
						DType: argTypes[0].Tensor.DType,
						Shape: []hir.DimExpr{{Name: argTypes[1].Tensor.Shape[0].Name}, {Name: argTypes[1].Tensor.Shape[1].Name}, {Name: argTypes[0].Tensor.Shape[1].Name}},
					},
				}, nil
			}
			if len(argTypes) == 2 && isRank3HIRTensor(argTypes[0]) && isRank2HIRTensor(argTypes[1]) {
				return hir.Type{
					Kind: hir.TypeTensor,
					Tensor: &hir.TensorType{
						DType: argTypes[0].Tensor.DType,
						Shape: []hir.DimExpr{{Name: argTypes[1].Tensor.Shape[0].Name}, {Name: argTypes[1].Tensor.Shape[1].Name}, {Name: argTypes[0].Tensor.Shape[2].Name}},
					},
				}, nil
			}
		case "pack_candidates":
			if len(argTypes) == 3 && isRank1HIRTensor(argTypes[0]) && isRank1HIRTensor(argTypes[1]) && isRank2HIRTensor(argTypes[2]) {
				return hir.Type{
					Kind: hir.TypeCandidatePack,
					CandidatePack: &hir.CandidatePackType{
						Shape: []hir.DimExpr{{Name: argTypes[2].Tensor.Shape[0].Name}, {Name: argTypes[2].Tensor.Shape[1].Name}},
					},
				}, nil
			}
			if len(argTypes) == 3 && isRank2HIRTensor(argTypes[0]) && isRank2HIRTensor(argTypes[1]) && isRank3HIRTensor(argTypes[2]) {
				return hir.Type{
					Kind: hir.TypeCandidatePack,
					CandidatePack: &hir.CandidatePackType{
						Shape: []hir.DimExpr{{Name: argTypes[2].Tensor.Shape[0].Name}, {Name: argTypes[2].Tensor.Shape[1].Name}, {Name: argTypes[2].Tensor.Shape[2].Name}},
					},
				}, nil
			}
		case "dequant":
			if len(argTypes) == 1 && argTypes[0].Tensor != nil {
				return hir.Type{
					Kind: hir.TypeTensor,
					Tensor: &hir.TensorType{
						DType: "f16",
						Shape: dimClone(argTypes[0].Tensor.Shape),
					},
				}, nil
			}
		case "mean_pool":
			if len(argTypes) >= 1 && len(argTypes) <= 2 && isRank2HIRTensor(argTypes[0]) {
				return hir.Type{
					Kind: hir.TypeTensor,
					Tensor: &hir.TensorType{
						DType: argTypes[0].Tensor.DType,
						Shape: []hir.DimExpr{{Name: argTypes[0].Tensor.Shape[1].Name}},
					},
				}, nil
			}
			if len(argTypes) >= 1 && len(argTypes) <= 2 && isRank3HIRTensor(argTypes[0]) {
				return hir.Type{
					Kind: hir.TypeTensor,
					Tensor: &hir.TensorType{
						DType: argTypes[0].Tensor.DType,
						Shape: []hir.DimExpr{{Name: argTypes[0].Tensor.Shape[0].Name}, {Name: argTypes[0].Tensor.Shape[2].Name}},
					},
				}, nil
			}
		case "transpose":
			if len(argTypes) == 1 && isRank2HIRTensor(argTypes[0]) {
				return hir.Type{
					Kind: hir.TypeTensor,
					Tensor: &hir.TensorType{
						DType: argTypes[0].Tensor.DType,
						Shape: []hir.DimExpr{{Name: argTypes[0].Tensor.Shape[1].Name}, {Name: argTypes[0].Tensor.Shape[0].Name}},
					},
				}, nil
			}
			if len(argTypes) == 1 && isRank3HIRTensor(argTypes[0]) {
				return hir.Type{
					Kind: hir.TypeTensor,
					Tensor: &hir.TensorType{
						DType: argTypes[0].Tensor.DType,
						Shape: []hir.DimExpr{{Name: argTypes[0].Tensor.Shape[0].Name}, {Name: argTypes[0].Tensor.Shape[2].Name}, {Name: argTypes[0].Tensor.Shape[1].Name}},
					},
				}, nil
			}
		case "tanh", "sign_ste", "token_interact":
			if len(argTypes) == 1 {
				return argTypes[0], nil
			}
		case "maxsim":
			if len(argTypes) == 2 && isRank3HIRTensor(argTypes[0]) && isRank3HIRTensor(argTypes[1]) {
				return hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: "f32", Shape: []hir.DimExpr{{Name: argTypes[0].Tensor.Shape[0].Name}, {Name: argTypes[1].Tensor.Shape[0].Name}}}}, nil
			}
			if len(argTypes) == 2 {
				return hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: "f32", Shape: []hir.DimExpr{{Name: "1"}}}}, nil
			}
		case "retention_loss":
			if len(argTypes) == 2 {
				return hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: "f32", Shape: []hir.DimExpr{{Name: "1"}}}}, nil
			}
		case "softcap_swiglu":
			if len(argTypes) == 4 {
				return argTypes[0], nil
			}
		case "lora_linear":
			if len(argTypes) == 5 && isRank2HIRTensor(argTypes[0]) && isRank2HIRTensor(argTypes[1]) {
				return hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: "f32", Shape: []hir.DimExpr{{Name: argTypes[0].Tensor.Shape[0].Name}, {Name: argTypes[1].Tensor.Shape[0].Name}}}}, nil
			}
			if len(argTypes) == 5 {
				return hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: "f32", Shape: []hir.DimExpr{{Name: "1"}}}}, nil
			}
		case "routed_topk":
			if len(argTypes) == 4 && isRank2HIRTensor(argTypes[0]) {
				kDim := routedTopKDimExpr(e.Args[2], consts)
				return hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: "f32", Shape: []hir.DimExpr{{Name: argTypes[0].Tensor.Shape[0].Name}, {Name: kDim}}}}, nil
			}
			if len(argTypes) == 4 {
				return hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: "f32", Shape: []hir.DimExpr{{Name: "1"}, {Name: "k"}}}}, nil
			}
		case "kl_retention_loss":
			if len(argTypes) == 3 {
				return hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: "f32", Shape: []hir.DimExpr{{Name: "1"}}}}, nil
			}
		case "softmax", "masked_softmax", "rope", "normalize", "rmsnorm", "layernorm", "gelu":
			if len(argTypes) == 1 {
				return argTypes[0], nil
			}
			if e.Callee == "masked_softmax" && len(argTypes) == 2 {
				return argTypes[0], nil
			}
		case "kv_read":
			return hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: "f16", Shape: []hir.DimExpr{{Name: "T"}, {Name: "D"}}}}, nil
		case "kv_write":
			return hir.Type{Kind: hir.TypeKVCache}, nil
		case "dot", "cosine", "l2_distance":
			if len(argTypes) == 2 && isRank1HIRTensor(argTypes[0]) && isRank2HIRTensor(argTypes[1]) {
				return hir.Type{
					Kind: hir.TypeTensor,
					Tensor: &hir.TensorType{
						DType: "f32",
						Shape: []hir.DimExpr{{Name: argTypes[1].Tensor.Shape[0].Name}},
					},
				}, nil
			}
			if len(argTypes) == 2 && isRank2HIRTensor(argTypes[0]) && isRank3HIRTensor(argTypes[1]) {
				return hir.Type{
					Kind: hir.TypeTensor,
					Tensor: &hir.TensorType{
						DType: "f32",
						Shape: []hir.DimExpr{{Name: argTypes[0].Tensor.Shape[0].Name}, {Name: argTypes[1].Tensor.Shape[1].Name}},
					},
				}, nil
			}
		}
		if len(argTypes) > 0 {
			return argTypes[0], nil
		}
		return hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: "f32"}}, nil
	case *syntax.NumberExpr:
		return hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: "f32"}}, nil
	default:
		return hir.Type{}, fmt.Errorf("unsupported expr type %T", expr)
	}
}

func maybeOutput(name string) []string {
	if name == "" {
		return nil
	}
	return []string{name}
}

func materializeCallArg(arg syntax.Expr, output, callee string, index int, env map[string]hir.Type, kernels map[string]bool, consts map[string]string) (hir.Type, string, []eosartifact.Step, []lir.Buffer, []lir.Kernel, error) {
	switch arg.(type) {
	case *syntax.IdentExpr, *syntax.NumberExpr, *syntax.StringExpr:
		typ, err := inferExprType(arg, env, consts)
		if err != nil {
			return hir.Type{}, "", nil, nil, nil, err
		}
		return typ, exprName(arg), nil, nil, nil, nil
	default:
		name := tempValueName(output, callee, index, arg)
		typ, steps, buffers, newKernels, err := inferExprPlan(arg, name, nil, env, kernels, consts)
		if err != nil {
			return hir.Type{}, "", nil, nil, nil, err
		}
		return typ, name, steps, buffers, newKernels, nil
	}
}

func tempValueName(output, callee string, index int, expr syntax.Expr) string {
	base := callee
	if output != "" {
		base = output
	}
	return fmt.Sprintf("%s_arg%d_%s", base, index, exprName(expr))
}

func bufferForValue(name string, typ hir.Type, input bool) lir.Buffer {
	storage := "device_local"
	if input {
		storage = "host_visible"
	}
	if typ.Kind == hir.TypeKVCache {
		return lir.Buffer{Name: name, DType: "kv_cache", StorageClass: "unified"}
	}
	if typ.Kind == hir.TypeCandidatePack {
		shape := []string{}
		if typ.CandidatePack != nil {
			shape = dimTexts(typ.CandidatePack.Shape)
		}
		return lir.Buffer{Name: name, DType: "candidate_pack", Shape: shape, StorageClass: "host_visible"}
	}
	shape := []string{}
	if typ.Tensor != nil {
		shape = dimTexts(typ.Tensor.Shape)
	}
	return lir.Buffer{Name: name, DType: typ.Tensor.DType, Shape: shape, StorageClass: storage}
}

func containsBuffer(buffers []lir.Buffer, name string) bool {
	for _, buf := range buffers {
		if buf.Name == name {
			return true
		}
	}
	return false
}

func appendIfMissingBuffer(buffers []lir.Buffer, buf lir.Buffer) []lir.Buffer {
	if containsBuffer(buffers, buf.Name) {
		return buffers
	}
	return append(buffers, buf)
}

func appendOutputBuffer(buffers []lir.Buffer, name string, typ hir.Type) []lir.Buffer {
	if name == "" {
		return buffers
	}
	return appendIfMissingBuffer(buffers, bufferForValue(name, typ, false))
}

func withStepEntry(steps []eosartifact.Step, entry string) []eosartifact.Step {
	for i := range steps {
		steps[i].Entry = entry
	}
	return steps
}

func appendKernelsIfMissing(existing []lir.Kernel, additions ...lir.Kernel) []lir.Kernel {
	for _, kernel := range additions {
		if kernel.Name == "" || containsKernel(existing, kernel.Name) {
			continue
		}
		existing = append(existing, kernel)
	}
	return existing
}

func containsKernel(kernels []lir.Kernel, name string) bool {
	for _, kernel := range kernels {
		if kernel.Name == name {
			return true
		}
	}
	return false
}

func lowerLIRValue(name string, typ hir.Type) lir.Value {
	if typ.Kind == hir.TypeKVCache {
		return lir.Value{Name: name, Kind: lir.ValueKVCache}
	}
	shape := []string{}
	dtype := ""
	if typ.Tensor != nil {
		shape = dimTexts(typ.Tensor.Shape)
		dtype = typ.Tensor.DType
	}
	return lir.Value{Name: name, Kind: lir.ValueTensor, DType: dtype, Shape: shape}
}

func lowerKernelCallable(callable *syntax.CallableDecl, kernels map[string]bool, consts map[string]string) (lir.Kernel, error) {
	kernel := lir.Kernel{Name: callable.Name}
	for _, param := range callable.Params {
		kernel.Inputs = append(kernel.Inputs, lowerLIRValue(param.Name, lowerType(param.Type)))
	}
	resultName := resultNameForCallable(callable)
	kernel.Outputs = append(kernel.Outputs, lowerLIRValue(resultName, lowerType(callable.Result)))
	body, err := lowerKernelBody(callable, resultName, kernels, consts)
	if err != nil {
		return lir.Kernel{}, err
	}
	kernel.Body = body
	kernel.Hints = scheduleHintsForKernel(callable.Name, body)
	return kernel, nil
}

func lowerKernelBody(callable *syntax.CallableDecl, resultName string, kernels map[string]bool, consts map[string]string) ([]lir.KernelOp, error) {
	ops := []lir.KernelOp{}
	for _, stmt := range callable.Body {
		switch s := stmt.(type) {
		case *syntax.LetStmt:
			exprOps, err := lowerKernelExpr(s.Expr, s.Name, kernels, consts)
			if err != nil {
				return nil, err
			}
			ops = append(ops, exprOps...)
		case *syntax.ReturnStmt:
			if ident, ok := s.Expr.(*syntax.IdentExpr); ok {
				ops = append(ops, lir.KernelOp{Kind: lir.KernelOpReturn, Op: "return", Outputs: []string{ident.Name}})
				continue
			}
			exprOps, err := lowerKernelExpr(s.Expr, resultName, kernels, consts)
			if err != nil {
				return nil, err
			}
			ops = append(ops, exprOps...)
			ops = append(ops, lir.KernelOp{Kind: lir.KernelOpReturn, Op: "return", Outputs: []string{resultName}})
		case *syntax.ExprStmt:
			exprOps, err := lowerKernelExpr(s.Expr, "", kernels, consts)
			if err != nil {
				return nil, err
			}
			ops = append(ops, exprOps...)
		}
	}
	return ops, nil
}

func lowerKernelExpr(expr syntax.Expr, output string, kernels map[string]bool, consts map[string]string) ([]lir.KernelOp, error) {
	switch e := expr.(type) {
	case *syntax.IdentExpr:
		return nil, nil
	case *syntax.BinaryExpr:
		leftScalar, leftIsScalar := scalarExprValue(e.Left, consts)
		rightScalar, rightIsScalar := scalarExprValue(e.Right, consts)
		if leftIsScalar || rightIsScalar {
			scalar := rightScalar
			side := "rhs"
			tensorExpr := e.Left
			if leftIsScalar {
				scalar = leftScalar
				side = "lhs"
				tensorExpr = e.Right
			}
			return []lir.KernelOp{{
				Kind:    lir.KernelOpBuiltin,
				Name:    output,
				Op:      "scalar_binary",
				Inputs:  []string{exprName(tensorExpr)},
				Outputs: maybeOutput(output),
				Attributes: map[string]string{
					"op":     e.Op,
					"scalar": scalar,
					"side":   side,
				},
			}}, nil
		}
		return []lir.KernelOp{{
			Kind:    lir.KernelOpPointwise,
			Name:    output,
			Op:      binaryKernelName(e.Op),
			Inputs:  []string{exprName(e.Left), exprName(e.Right)},
			Outputs: maybeOutput(output),
			Attributes: map[string]string{
				"operator": e.Op,
			},
		}}, nil
	case *syntax.CallExpr:
		return []lir.KernelOp{kernelOpForCall(e, output, kernels)}, nil
	default:
		return nil, fmt.Errorf("unsupported kernel expression %T", expr)
	}
}

func kernelOpForCall(call *syntax.CallExpr, output string, kernels map[string]bool) lir.KernelOp {
	kind := lir.KernelOpPointwise
	opName := call.Callee
	attrs := map[string]string{}
	if heads, ok := compactMultiheadAttentionHeads(call.Callee); ok {
		kind = lir.KernelOpReduce
		opName = "compact_multihead_attention"
		attrs["num_attention_heads"] = fmt.Sprintf("%d", heads)
	}
	switch call.Callee {
	case "normalize", "rmsnorm", "layernorm", "softmax", "masked_softmax", "dot", "cosine", "l2_distance", "mean_pool", "maxsim", "retention_loss", "routed_topk", "kl_retention_loss":
		kind = lir.KernelOpReduce
	case "softcap_swiglu":
		kind = lir.KernelOpPointwise
	case "lora_linear":
		kind = lir.KernelOpBuiltin
	case "rope", "dequant", "gather", "kv_read", "kv_write":
		kind = lir.KernelOpBuiltin
	default:
		if call.Intrinsic || kernels[call.Callee] {
			kind = lir.KernelOpBuiltin
		}
	}
	if call.Intrinsic {
		attrs["intrinsic"] = "true"
	}
	if call.Callee == "softmax" || call.Callee == "masked_softmax" {
		attrs["axis"] = "-1"
	}
	inputs := exprArgNames(call.Args)
	switch call.Callee {
	case "softcap_swiglu":
		if len(call.Args) > 2 {
			inputs = exprArgNames(call.Args[:2])
			for key, value := range scalarArgAttrs(call, []string{"gate_cap", "up_cap"}) {
				attrs[key] = value
			}
		}
	case "lora_linear":
		if len(call.Args) > 4 {
			inputs = exprArgNames(call.Args[:4])
			for key, value := range scalarArgAttrs(call, []string{"scale"}) {
				attrs[key] = value
			}
		}
	case "routed_topk":
		if len(call.Args) > 2 {
			inputs = exprArgNames(call.Args[:2])
			attrs["k"] = exprName(call.Args[2])
			if len(call.Args) > 3 {
				attrs["scale"] = exprName(call.Args[3])
			}
		}
	case "kl_retention_loss":
		if len(call.Args) > 2 {
			inputs = exprArgNames(call.Args[:2])
			for key, value := range scalarArgAttrs(call, []string{"temperature"}) {
				attrs[key] = value
			}
		}
	}
	return lir.KernelOp{
		Kind:       kind,
		Name:       output,
		Op:         opName,
		Inputs:     inputs,
		Outputs:    maybeOutput(output),
		Attributes: attrs,
	}
}

func prefixLen(count, total int) int {
	if count < total {
		return count
	}
	return total
}

func scalarArgAttrs(call *syntax.CallExpr, names []string) map[string]string {
	attrs := map[string]string{}
	for i, name := range names {
		idx := len(call.Args) - len(names) + i
		if idx >= 0 && idx < len(call.Args) {
			attrs[name] = exprName(call.Args[idx])
		}
	}
	return attrs
}

func synthesizeTensorPrefixBuiltinKernel(call *syntax.CallExpr, argTypes []hir.Type, out hir.Type, tensorInputs []string, attrs map[string]string) lir.Kernel {
	tensorCount := len(tensorInputs)
	if tensorCount > len(argTypes) {
		tensorCount = len(argTypes)
	}
	inputs := make([]lir.Value, 0, tensorCount)
	tensorNames := make([]string, 0, tensorCount)
	seen := map[string]bool{}
	for i := 0; i < tensorCount; i++ {
		name := sanitizeTempName(tensorInputs[i])
		if seen[name] {
			name = fmt.Sprintf("input%d", i)
			for seen[name] {
				name += "_"
			}
		}
		seen[name] = true
		tensorNames = append(tensorNames, name)
		inputs = append(inputs, lowerLIRValue(name, argTypes[i]))
	}
	resultName := "result"
	bodyOp := kernelOpForCall(call, resultName, nil)
	bodyOp.Inputs = tensorNames
	if bodyOp.Attributes == nil {
		bodyOp.Attributes = map[string]string{}
	}
	for key, value := range attrs {
		bodyOp.Attributes[key] = value
	}
	body := []lir.KernelOp{
		bodyOp,
		{Kind: lir.KernelOpReturn, Op: "return", Outputs: []string{resultName}},
	}
	return lir.Kernel{
		Name:    call.Callee,
		Inputs:  inputs,
		Outputs: []lir.Value{lowerLIRValue(resultName, out)},
		Hints:   scheduleHintsForKernel(call.Callee, body),
		Body:    body,
	}
}

func synthesizeBuiltinKernel(call *syntax.CallExpr, argTypes []hir.Type, out hir.Type) lir.Kernel {
	inputs := make([]lir.Value, 0, len(argTypes))
	names := exprArgNames(call.Args)
	for i, typ := range argTypes {
		name := fmt.Sprintf("input%d", i)
		if i < len(names) && names[i] != "" {
			name = names[i]
		}
		inputs = append(inputs, lowerLIRValue(name, typ))
	}
	resultName := "result"
	body := []lir.KernelOp{
		kernelOpForCall(call, resultName, nil),
		{Kind: lir.KernelOpReturn, Op: "return", Outputs: []string{resultName}},
	}
	return lir.Kernel{
		Name:    call.Callee,
		Inputs:  inputs,
		Outputs: []lir.Value{lowerLIRValue(resultName, out)},
		Hints:   scheduleHintsForKernel(call.Callee, body),
		Body:    body,
	}
}

func synthesizeBinaryKernel(expr *syntax.BinaryExpr, out hir.Type, env map[string]hir.Type, consts map[string]string) lir.Kernel {
	leftType, leftErr := inferExprType(expr.Left, env, consts)
	rightType, rightErr := inferExprType(expr.Right, env, consts)
	inputs := []lir.Value{}
	if leftErr == nil {
		inputs = append(inputs, lowerLIRValue("lhs", leftType))
	}
	if rightErr == nil {
		inputs = append(inputs, lowerLIRValue("rhs", rightType))
	}
	name := binaryKernelName(expr.Op)
	body := []lir.KernelOp{
		{
			Kind:    lir.KernelOpPointwise,
			Name:    "result",
			Op:      name,
			Inputs:  []string{"lhs", "rhs"},
			Outputs: []string{"result"},
			Attributes: map[string]string{
				"operator": expr.Op,
			},
		},
		{Kind: lir.KernelOpReturn, Op: "return", Outputs: []string{"result"}},
	}
	return lir.Kernel{
		Name:    name,
		Inputs:  inputs,
		Outputs: []lir.Value{lowerLIRValue("result", out)},
		Hints:   scheduleHintsForKernel(name, body),
		Body:    body,
	}
}

func synthesizeScalarBinaryKernel(expr *syntax.BinaryExpr, out hir.Type, scalar, side string) lir.Kernel {
	name := scalarBinaryKernelName(expr.Op, side, scalar)
	body := []lir.KernelOp{
		{
			Kind:    lir.KernelOpBuiltin,
			Name:    "result",
			Op:      "scalar_binary",
			Inputs:  []string{"input"},
			Outputs: []string{"result"},
			Attributes: map[string]string{
				"op":     expr.Op,
				"scalar": scalar,
				"side":   side,
			},
		},
		{Kind: lir.KernelOpReturn, Op: "return", Outputs: []string{"result"}},
	}
	return lir.Kernel{
		Name:    name,
		Inputs:  []lir.Value{lowerLIRValue("input", out)},
		Outputs: []lir.Value{lowerLIRValue("result", out)},
		Hints:   scheduleHintsForKernel(name, body),
		Body:    body,
	}
}

func binaryKernelName(op string) string {
	return "binary_" + sanitizeOp(op)
}

func scheduleHintsForKernel(name string, ops []lir.KernelOp) lir.ScheduleHints {
	hints := lir.ScheduleHints{
		Tile:        []int{128},
		VectorWidth: 4,
		Memory:      "device_local",
	}
	for _, op := range ops {
		switch op.Op {
		case "softmax", "masked_softmax", "compact_multihead_attention":
			hints.Tile = []int{64}
			hints.VectorWidth = 1
			hints.Subgroup = true
			hints.Memory = "workgroup_local"
		case "normalize", "rmsnorm", "layernorm":
			hints.Tile = []int{128}
			hints.VectorWidth = 4
			hints.Subgroup = true
			hints.Memory = "workgroup_local"
		case "rope":
			hints.Tile = []int{128}
			hints.VectorWidth = 2
			hints.Subgroup = true
		case "dot", "cosine", "l2_distance":
			hints.Tile = []int{128}
			hints.VectorWidth = 4
			hints.Subgroup = true
			hints.Memory = "workgroup_local"
		case "mean_pool":
			hints.Tile = []int{64}
			hints.VectorWidth = 1
			hints.Subgroup = true
			hints.Memory = "workgroup_local"
		case "binary_add", "binary_mul", "binary_sub", "binary_div":
			hints.Tile = []int{128}
			hints.VectorWidth = 4
		case "conv2d", "conv2d_transpose", "gdn", "igdn", "turboquant_encode", "turboquant_decode":
			hints.Tile = []int{16}
			hints.Tile2D = []int{8, 8}
			hints.Subgroup = true
			hints.Subgroup2D = []int{8, 4}
			hints.Halo = []int{1, 1}
			hints.Memory = "workgroup_local"
		}
	}
	if strings.Contains(name, "norm") {
		hints.Subgroup = true
	}
	return hints
}

func cloneStringMap(in map[string]string) map[string]string {
	if len(in) == 0 {
		return nil
	}
	out := make(map[string]string, len(in))
	for k, v := range in {
		out[k] = v
	}
	return out
}

func dimClone(in []hir.DimExpr) []hir.DimExpr {
	out := make([]hir.DimExpr, 0, len(in))
	out = append(out, in...)
	return out
}

func topKLiteralExpr(expr syntax.Expr) (int, bool) {
	num, ok := expr.(*syntax.NumberExpr)
	if !ok {
		return 0, false
	}
	value, err := strconv.Atoi(strings.TrimSpace(num.Text))
	if err != nil || value <= 0 {
		return 0, false
	}
	return value, true
}

func routedTopKDimExpr(expr syntax.Expr, consts map[string]string) string {
	if text, ok := scalarExprValue(expr, consts); ok {
		value, err := strconv.ParseFloat(strings.TrimSpace(text), 64)
		if err == nil && value > 0 && value == float64(int(value)) {
			return fmt.Sprintf("%d", int(value))
		}
		return "k"
	}
	if ident, ok := expr.(*syntax.IdentExpr); ok {
		return ident.Name
	}
	return "k"
}

func compactMultiheadAttentionHeads(callee string) (int, bool) {
	const prefix = "compact_multihead_attention_h"
	if !strings.HasPrefix(callee, prefix) {
		return 0, false
	}
	heads, err := strconv.Atoi(strings.TrimPrefix(callee, prefix))
	if err != nil || heads <= 0 {
		return 0, false
	}
	return heads, true
}

func isRank1HIRTensor(typ hir.Type) bool {
	return typ.Kind == hir.TypeTensor && typ.Tensor != nil && len(typ.Tensor.Shape) == 1
}

func isRank2HIRTensor(typ hir.Type) bool {
	return typ.Kind == hir.TypeTensor && typ.Tensor != nil && len(typ.Tensor.Shape) == 2
}

func isRank3HIRTensor(typ hir.Type) bool {
	return typ.Kind == hir.TypeTensor && typ.Tensor != nil && len(typ.Tensor.Shape) == 3
}

func isRank4HIRTensor(typ hir.Type) bool {
	return typ.Kind == hir.TypeTensor && typ.Tensor != nil && len(typ.Tensor.Shape) == 4
}
