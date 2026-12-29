package compiler

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"m31labs.dev/eos/ir/hir"
	"m31labs.dev/eos/syntax"
)

// DiagnosticsError reports one or more source-tied compiler diagnostics.
type DiagnosticsError struct {
	Diagnostics []syntax.Diagnostic
}

func (e *DiagnosticsError) Error() string {
	if e == nil {
		return ""
	}
	return syntax.DebugString(e.Diagnostics)
}

func semanticDiagnostics(file *syntax.File) []syntax.Diagnostic {
	if file == nil {
		return nil
	}
	return semanticDiagnosticsWithEnv(file, newModuleTypeEnv(file))
}

func semanticDiagnosticsWithEnv(file *syntax.File, env moduleTypeEnv) []syntax.Diagnostic {
	if file == nil {
		return nil
	}

	diags := []syntax.Diagnostic{}
	decls := map[string]syntax.Span{}
	for _, decl := range file.Decls {
		name := declName(decl)
		if name == "" {
			continue
		}
		if prev, ok := decls[name]; ok {
			diags = append(diags, diagnosticError(decl.DeclSpan(), "duplicate declaration %q; first declared at %d:%d", name, prev.Line, prev.Column))
			continue
		}
		decls[name] = decl.DeclSpan()
	}

	for _, decl := range file.Decls {
		switch d := decl.(type) {
		case *syntax.ConstDecl:
			diags = append(diags, validateConstDecl(d)...)
		case *syntax.ParamDecl:
			diags = append(diags, validateTypeRefDims(d.Type)...)
		case *syntax.CallableDecl:
			for _, param := range d.Params {
				diags = append(diags, validateTypeRefDims(param.Type)...)
			}
			if d.Result.Name != "" {
				diags = append(diags, validateTypeRefDims(d.Result)...)
			}
			for _, result := range d.Results {
				diags = append(diags, validateTypeRefDims(result.Type)...)
			}
		}
	}

	for _, decl := range file.Decls {
		callable, ok := decl.(*syntax.CallableDecl)
		if !ok {
			continue
		}
		diags = append(diags, validateCallable(callable, env)...)
	}
	return diags
}

func validateConstDecl(d *syntax.ConstDecl) []syntax.Diagnostic {
	diags := []syntax.Diagnostic{}
	valueText := strings.TrimSpace(d.Value)
	value, err := strconv.ParseFloat(valueText, 64)
	if err != nil || math.IsNaN(value) || math.IsInf(value, 0) {
		diags = append(diags, diagnosticError(d.Span, "const %q must have a finite numeric value, got %q", d.Name, d.Value))
	}
	if d.HasType {
		if d.Type.Name != "f16" && d.Type.Name != "f32" {
			diags = append(diags, diagnosticError(d.Span, "const %q scalar type must be f16 or f32, got %q", d.Name, d.Type.Name))
		}
		if len(d.Type.Shape) > 0 {
			diags = append(diags, diagnosticError(d.Span, "const %q scalar type %q must not declare a shape", d.Name, d.Type.Name))
		}
		diags = append(diags, validateTypeRefDims(d.Type)...)
	}
	return diags
}

func validateTypeRefDims(t syntax.TypeRef) []syntax.Diagnostic {
	diags := []syntax.Diagnostic{}
	for _, dim := range t.Shape {
		if !isValidDimText(dim.Text) {
			diags = append(diags, diagnosticError(dim.Span, "invalid dimension %q: dimensions must be positive integers or symbolic names", dim.Text))
		}
	}
	return diags
}

func isValidDimText(dim string) bool {
	dim = strings.TrimSpace(dim)
	if dim == "" {
		return false
	}
	allDigits := true
	for _, r := range dim {
		if r < '0' || r > '9' {
			allDigits = false
			break
		}
	}
	if allDigits {
		n, err := strconv.Atoi(dim)
		return err == nil && n > 0
	}
	for i, r := range dim {
		if r == '_' || (r >= 'A' && r <= 'Z') || (r >= 'a' && r <= 'z') {
			continue
		}
		if i > 0 && r >= '0' && r <= '9' {
			continue
		}
		return false
	}
	return true
}

func scalarHIRType() hir.Type {
	return hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: "f32"}}
}

func isScalarHIRType(t hir.Type) bool {
	return t.Kind == hir.TypeTensor && t.Tensor != nil && len(t.Tensor.Shape) == 0
}

func semanticScalarValue(expr syntax.Expr, env moduleTypeEnv) (string, bool) {
	switch e := expr.(type) {
	case *syntax.NumberExpr:
		text := strings.TrimSpace(e.Text)
		value, err := strconv.ParseFloat(text, 64)
		if err != nil || math.IsNaN(value) || math.IsInf(value, 0) {
			return "", false
		}
		return text, true
	case *syntax.IdentExpr:
		if text, ok := env.consts[e.Name]; ok {
			return strings.TrimSpace(text), true
		}
	}
	return "", false
}

func semanticScalarFloatValue(expr syntax.Expr, env moduleTypeEnv) (float64, bool) {
	switch e := expr.(type) {
	case *syntax.BinaryExpr:
		left, leftOK := semanticScalarFloatValue(e.Left, env)
		right, rightOK := semanticScalarFloatValue(e.Right, env)
		if !leftOK || !rightOK {
			return 0, false
		}
		switch e.Op {
		case "+":
			return left + right, true
		case "-":
			return left - right, true
		case "*":
			return left * right, true
		case "/":
			if right == 0 {
				return 0, false
			}
			return left / right, true
		}
		return 0, false
	default:
		text, ok := semanticScalarValue(expr, env)
		if !ok {
			return 0, false
		}
		value, err := strconv.ParseFloat(strings.TrimSpace(text), 64)
		if err != nil || math.IsNaN(value) || math.IsInf(value, 0) {
			return 0, false
		}
		return value, true
	}
}

func isFloatDType(dtype string) bool {
	return strings.HasPrefix(dtype, "f")
}

func isScalarFloatHIRType(t hir.Type) bool {
	return isScalarHIRType(t) && (t.Tensor.DType == "f32" || t.Tensor.DType == "f16")
}

func isScalarFloatSemanticArg(expr syntax.Expr, typ hir.Type, env moduleTypeEnv) bool {
	if _, ok := semanticScalarFloatValue(expr, env); ok {
		return true
	}
	return isScalarFloatHIRType(typ)
}

func semanticPositiveIntArg(expr syntax.Expr, typ hir.Type, env moduleTypeEnv) (string, int, bool, bool) {
	if value, ok := semanticScalarFloatValue(expr, env); ok {
		if value <= 0 || math.Trunc(value) != value {
			return "", 0, false, false
		}
		return fmt.Sprintf("%d", int(value)), int(value), true, true
	}
	if isScalarHIRType(typ) {
		dim := "k"
		if ident, ok := expr.(*syntax.IdentExpr); ok {
			dim = ident.Name
		}
		return dim, 0, false, true
	}
	return "", 0, false, false
}

func concreteDimInt(dim string) (int, bool) {
	if !isConcreteDim(dim) {
		return 0, false
	}
	value, err := strconv.Atoi(dim)
	if err != nil || value <= 0 {
		return 0, false
	}
	return value, true
}

func validateCallable(callable *syntax.CallableDecl, env moduleTypeEnv) []syntax.Diagnostic {
	diags := []syntax.Diagnostic{}
	locals := env.forCallable(callable)
	localDecls := map[string]syntax.Span{}
	for _, param := range callable.Params {
		if prev, ok := localDecls[param.Name]; ok {
			diags = append(diags, diagnosticError(param.Span, "duplicate parameter %q; first declared at %d:%d", param.Name, prev.Line, prev.Column))
			continue
		}
		localDecls[param.Name] = param.Span
	}

	resultFields := callableResultFields(callable)
	hasReturn := false
	for _, stmt := range callable.Body {
		if hasReturn {
			diags = append(diags, diagnosticError(stmt.StmtSpan(), "statement after return is unreachable"))
		}
		switch s := stmt.(type) {
		case *syntax.LetStmt:
			if prev, ok := localDecls[s.Name]; ok {
				diags = append(diags, diagnosticError(s.Span, "duplicate local %q; first declared at %d:%d", s.Name, prev.Line, prev.Column))
				continue
			}
			localDecls[s.Name] = s.Span
			typ, stmtDiags := inferSemanticExprType(s.Expr, callable, locals, env)
			diags = append(diags, stmtDiags...)
			if typ.Kind != "" {
				locals[s.Name] = typ
			}
		case *syntax.ReturnStmt:
			hasReturn = true
			exprs := returnStmtExprs(s)
			if len(exprs) != len(resultFields) {
				diags = append(diags, diagnosticError(s.Span, "return value count mismatch: got %d, want %d", len(exprs), len(resultFields)))
				continue
			}
			for i, expr := range exprs {
				typ, stmtDiags := inferSemanticExprType(expr, callable, locals, env)
				diags = append(diags, stmtDiags...)
				want := lowerType(resultFields[i].Type)
				if typ.Kind != "" && !sameType(typ, want) {
					diags = append(diags, diagnosticError(expr.ExprSpan(), "return value %d type mismatch: got %s, want %s", i+1, typeString(typ), typeString(want)))
				}
			}
		case *syntax.ExprStmt:
			_, stmtDiags := inferSemanticExprType(s.Expr, callable, locals, env)
			diags = append(diags, stmtDiags...)
			if !exprHasEffect(s.Expr) {
				diags = append(diags, diagnosticError(s.Span, "expression statement has no effect"))
			}
		}
	}
	if !hasReturn {
		diags = append(diags, diagnosticError(callable.Span, "%s %q must end with a return statement", callable.Kind, callable.Name))
	}
	return diags
}

func callableResultFields(callable *syntax.CallableDecl) []syntax.Field {
	if callable.Kind == syntax.CallablePipeline && len(callable.Results) > 0 {
		out := make([]syntax.Field, len(callable.Results))
		copy(out, callable.Results)
		return out
	}
	return []syntax.Field{{
		Name: resultNameForCallable(callable),
		Type: callable.Result,
		Span: callable.Span,
	}}
}

func returnStmtExprs(stmt *syntax.ReturnStmt) []syntax.Expr {
	if stmt == nil {
		return nil
	}
	if len(stmt.Exprs) > 0 {
		out := make([]syntax.Expr, len(stmt.Exprs))
		copy(out, stmt.Exprs)
		return out
	}
	if stmt.Expr == nil {
		return nil
	}
	return []syntax.Expr{stmt.Expr}
}

func inferSemanticExprType(expr syntax.Expr, callable *syntax.CallableDecl, locals map[string]hir.Type, env moduleTypeEnv) (hir.Type, []syntax.Diagnostic) {
	switch e := expr.(type) {
	case *syntax.IdentExpr:
		typ, ok := locals[e.Name]
		if !ok {
			if _, isConst := env.consts[e.Name]; isConst {
				return scalarHIRType(), nil
			}
			return hir.Type{}, []syntax.Diagnostic{diagnosticError(e.Span, "unknown identifier %q", e.Name)}
		}
		return typ, nil
	case *syntax.NumberExpr:
		if _, ok := semanticScalarValue(e, env); !ok {
			return hir.Type{}, []syntax.Diagnostic{diagnosticError(e.Span, "numeric literal %q must be a finite number", e.Text)}
		}
		return scalarHIRType(), nil
	case *syntax.StringExpr:
		return hir.Type{}, []syntax.Diagnostic{diagnosticError(e.Span, "string literals are not supported in expressions")}
	case *syntax.BinaryExpr:
		left, leftDiags := inferSemanticExprType(e.Left, callable, locals, env)
		right, rightDiags := inferSemanticExprType(e.Right, callable, locals, env)
		diags := append(leftDiags, rightDiags...)
		if left.Kind == "" || right.Kind == "" {
			return left, diags
		}
		_, leftIsScalar := semanticScalarValue(e.Left, env)
		_, rightIsScalar := semanticScalarValue(e.Right, env)
		if leftIsScalar && rightIsScalar {
			diags = append(diags, diagnosticError(e.Span, "binary operator %q requires a tensor operand", e.Op))
			return left, diags
		}
		if leftIsScalar || rightIsScalar {
			tensorType := right
			if rightIsScalar {
				tensorType = left
			}
			if tensorType.Kind != hir.TypeTensor || isScalarHIRType(tensorType) {
				diags = append(diags, diagnosticError(e.Span, "binary operator %q requires a tensor operand", e.Op))
				return tensorType, diags
			}
			return tensorType, diags
		}
		if left.Kind != hir.TypeTensor || right.Kind != hir.TypeTensor {
			diags = append(diags, diagnosticError(e.Span, "binary operator %q requires tensor operands", e.Op))
			return left, diags
		}
		if !sameTensorShape(left.Tensor, right.Tensor) {
			diags = append(diags, diagnosticError(e.Span, "binary operator %q requires equal tensor shapes; got %s and %s", e.Op, typeString(left), typeString(right)))
		}
		// Check every use before lowering coalesces arithmetic kernels by
		// operator. An integer use can otherwise inherit a float image from
		// another pipeline that uses the same operator.
		if env.kudaPTX && left.Tensor != nil && !kudaMapDType(left.Tensor.DType) {
			diags = append(diags, diagnosticError(e.Span, "Kuda PTX requires f16 or f32 tensor arithmetic, got %s", left.Tensor.DType))
		}
		if left.Tensor != nil && right.Tensor != nil && left.Tensor.DType != right.Tensor.DType {
			diags = append(diags, diagnosticError(e.Span, "binary operator %q requires matching dtypes; got %s and %s", e.Op, left.Tensor.DType, right.Tensor.DType))
		}
		return left, diags
	case *syntax.CallExpr:
		return inferSemanticCallType(e, callable, locals, env)
	default:
		return hir.Type{}, []syntax.Diagnostic{diagnosticError(expr.ExprSpan(), "unsupported expression %T", expr)}
	}
}

func inferSemanticCallType(call *syntax.CallExpr, callable *syntax.CallableDecl, locals map[string]hir.Type, env moduleTypeEnv) (hir.Type, []syntax.Diagnostic) {
	if !call.Intrinsic && call.Callee == "topk" {
		return inferSemanticTopKCallType(call, callable, locals, env)
	}
	if !call.Intrinsic && call.Callee == "sparse_attention" {
		return inferSemanticSparseAttentionCallType(call, callable, locals, env)
	}
	if !call.Intrinsic && call.Callee == "turbo_sparse_attention" {
		return inferSemanticTurboSparseAttentionCallType(call, callable, locals, env)
	}
	if !call.Intrinsic {
		if heads, ok := compactMultiheadAttentionHeads(call.Callee); ok {
			return inferSemanticCompactMultiheadAttentionCallType(call, callable, locals, env, heads)
		}
	}

	diags := []syntax.Diagnostic{}
	args := make([]hir.Type, 0, len(call.Args))
	for _, arg := range call.Args {
		typ, argDiags := inferSemanticExprType(arg, callable, locals, env)
		diags = append(diags, argDiags...)
		args = append(args, typ)
	}

	if call.Intrinsic {
		if call.Callee != "matmul" && call.Callee != "scaled_attention_scores" {
			diags = append(diags, diagnosticError(call.Span, "unknown intrinsic @%s", call.Callee))
			return hir.Type{}, diags
		}
		intrinsic := "@" + call.Callee
		if callable.Kind == syntax.CallableKernel {
			diags = append(diags, diagnosticError(call.Span, "%s is not supported inside kernel bodies", intrinsic))
		}
		if len(args) != 2 {
			diags = append(diags, diagnosticError(call.Span, "%s expects 2 arguments, got %d", intrinsic, len(args)))
			return hir.Type{}, diags
		}
		if !((isRank2Tensor(args[0]) || isRank3Tensor(args[0])) && (isRank2Tensor(args[1]) || isRank3Tensor(args[1]))) {
			diags = append(diags, diagnosticError(call.Span, "%s expects rank-2 or rank-3 tensor inputs", intrinsic))
			return hir.Type{}, diags
		}
		lhs := args[0].Tensor
		rhs := args[1].Tensor
		if len(lhs.Shape) != len(rhs.Shape) && !(len(lhs.Shape) == 2 && len(rhs.Shape) == 2) && !(len(lhs.Shape) == 3 && len(rhs.Shape) == 2) {
			diags = append(diags, diagnosticError(call.Span, "%s expects rank-2 x rank-2, rank-3 x rank-2, or rank-3 x rank-3 inputs", intrinsic))
			return hir.Type{}, diags
		}
		if len(lhs.Shape) == 2 && len(rhs.Shape) != 2 {
			diags = append(diags, diagnosticError(call.Span, "%s rank-2 lhs requires rank-2 rhs", intrinsic))
			return hir.Type{}, diags
		}
		lhsInner := lhs.Shape[len(lhs.Shape)-1].Name
		rhsInner := rhs.Shape[len(rhs.Shape)-2].Name
		if lhsInner != rhsInner {
			diags = append(diags, diagnosticError(call.Span, "%s inner dimensions mismatch: %s vs %s", intrinsic, lhsInner, rhsInner))
		}
		shape := []hir.DimExpr{{Name: lhs.Shape[0].Name}, {Name: rhs.Shape[1].Name}}
		if len(lhs.Shape) == 3 {
			if len(rhs.Shape) == 3 {
				if lhs.Shape[0].Name != rhs.Shape[0].Name {
					diags = append(diags, diagnosticError(call.Span, "%s batch dimensions mismatch: %s vs %s", intrinsic, lhs.Shape[0].Name, rhs.Shape[0].Name))
				}
				shape = []hir.DimExpr{{Name: lhs.Shape[0].Name}, {Name: lhs.Shape[1].Name}, {Name: rhs.Shape[2].Name}}
			} else {
				shape = []hir.DimExpr{{Name: lhs.Shape[0].Name}, {Name: lhs.Shape[1].Name}, {Name: rhs.Shape[1].Name}}
			}
		}
		return hir.Type{
			Kind: hir.TypeTensor,
			Tensor: &hir.TensorType{
				DType: lhs.DType,
				Shape: shape,
			},
		}, diags
	}

	switch call.Callee {
	case "gather":
		if callable.Kind == syntax.CallableKernel {
			diags = append(diags, diagnosticError(call.Span, "gather is only supported in pipeline bodies"))
		}
		if len(args) != 2 {
			diags = append(diags, diagnosticError(call.Span, "gather expects 2 arguments, got %d", len(args)))
			return hir.Type{}, diags
		}
		if !((isRank1Tensor(args[1]) || isRank2Tensor(args[1])) && args[1].Tensor.DType == "i32") {
			diags = append(diags, diagnosticError(call.Span, "gather indices must be i32[T] or i32[Q, T]"))
			return hir.Type{}, diags
		}
		if !isRank1Tensor(args[0]) && !isRank2Tensor(args[0]) && !isRank3Tensor(args[0]) {
			diags = append(diags, diagnosticError(call.Span, "gather table must be a rank-1, rank-2, or rank-3 tensor"))
			return hir.Type{}, diags
		}
		if isRank1Tensor(args[0]) && isRank1Tensor(args[1]) {
			return hir.Type{
				Kind: hir.TypeTensor,
				Tensor: &hir.TensorType{
					DType: args[0].Tensor.DType,
					Shape: []hir.DimExpr{{Name: args[1].Tensor.Shape[0].Name}},
				},
			}, diags
		}
		if isRank2Tensor(args[0]) && isRank1Tensor(args[1]) {
			return hir.Type{
				Kind: hir.TypeTensor,
				Tensor: &hir.TensorType{
					DType: args[0].Tensor.DType,
					Shape: []hir.DimExpr{{Name: args[1].Tensor.Shape[0].Name}, {Name: args[0].Tensor.Shape[1].Name}},
				},
			}, diags
		}
		if isRank2Tensor(args[0]) && isRank2Tensor(args[1]) {
			if sameSymbolicDim(args[0].Tensor.Shape[0].Name, args[1].Tensor.Shape[0].Name) {
				return hir.Type{
					Kind: hir.TypeTensor,
					Tensor: &hir.TensorType{
						DType: args[0].Tensor.DType,
						Shape: []hir.DimExpr{{Name: args[1].Tensor.Shape[0].Name}, {Name: args[1].Tensor.Shape[1].Name}},
					},
				}, diags
			}
			return hir.Type{
				Kind: hir.TypeTensor,
				Tensor: &hir.TensorType{
					DType: args[0].Tensor.DType,
					Shape: []hir.DimExpr{{Name: args[1].Tensor.Shape[0].Name}, {Name: args[1].Tensor.Shape[1].Name}, {Name: args[0].Tensor.Shape[1].Name}},
				},
			}, diags
		}
		if isRank3Tensor(args[0]) && isRank2Tensor(args[1]) {
			if args[0].Tensor.Shape[0].Name != args[1].Tensor.Shape[0].Name {
				diags = append(diags, diagnosticError(call.Span, "batched gather requires matching leading dimensions; got %s and %s", args[0].Tensor.Shape[0].Name, args[1].Tensor.Shape[0].Name))
			}
			return hir.Type{
				Kind: hir.TypeTensor,
				Tensor: &hir.TensorType{
					DType: args[0].Tensor.DType,
					Shape: []hir.DimExpr{{Name: args[1].Tensor.Shape[0].Name}, {Name: args[1].Tensor.Shape[1].Name}, {Name: args[0].Tensor.Shape[2].Name}},
				},
			}, diags
		}
		diags = append(diags, diagnosticError(call.Span, "unsupported gather rank combination"))
		return hir.Type{}, diags
	case "dequant":
		if len(args) != 1 {
			diags = append(diags, diagnosticError(call.Span, "dequant expects 1 argument, got %d", len(args)))
			return hir.Type{}, diags
		}
		if args[0].Kind != hir.TypeTensor {
			diags = append(diags, diagnosticError(call.Span, "dequant requires a tensor input"))
			return hir.Type{}, diags
		}
		return hir.Type{
			Kind: hir.TypeTensor,
			Tensor: &hir.TensorType{
				DType: "f16",
				Shape: cloneDims(args[0].Tensor.Shape),
			},
		}, diags
	case "mean_pool":
		if callable.Kind == syntax.CallableKernel {
			diags = append(diags, diagnosticError(call.Span, "mean_pool is only supported in pipeline bodies"))
		}
		if len(args) != 1 && len(args) != 2 {
			diags = append(diags, diagnosticError(call.Span, "mean_pool expects 1 or 2 arguments, got %d", len(args)))
			return hir.Type{}, diags
		}
		if len(args) == 2 {
			if args[1].Kind != hir.TypeTensor || args[1].Tensor == nil || args[1].Tensor.DType != "i32" {
				diags = append(diags, diagnosticError(call.Args[1].ExprSpan(), "mean_pool mask must be i32[T] or i32[B, T]"))
				return hir.Type{}, diags
			}
		}
		if isRank2Tensor(args[0]) {
			if len(args) == 2 {
				if !isRank1Tensor(args[1]) {
					diags = append(diags, diagnosticError(call.Args[1].ExprSpan(), "mean_pool mask rank must be 1 for f*[T, D] input"))
				} else if args[0].Tensor.Shape[0].Name != args[1].Tensor.Shape[0].Name {
					diags = append(diags, diagnosticError(call.Span, "mean_pool sequence dimension mismatch: input %s vs mask %s", args[0].Tensor.Shape[0].Name, args[1].Tensor.Shape[0].Name))
				}
			}
			return hir.Type{
				Kind: hir.TypeTensor,
				Tensor: &hir.TensorType{
					DType: args[0].Tensor.DType,
					Shape: []hir.DimExpr{{Name: args[0].Tensor.Shape[1].Name}},
				},
			}, diags
		}
		if isRank3Tensor(args[0]) {
			if len(args) == 2 {
				if !isRank2Tensor(args[1]) {
					diags = append(diags, diagnosticError(call.Args[1].ExprSpan(), "mean_pool mask rank must be 2 for f*[B, T, D] input"))
				} else {
					if args[0].Tensor.Shape[0].Name != args[1].Tensor.Shape[0].Name {
						diags = append(diags, diagnosticError(call.Span, "mean_pool batch dimension mismatch: input %s vs mask %s", args[0].Tensor.Shape[0].Name, args[1].Tensor.Shape[0].Name))
					}
					if args[0].Tensor.Shape[1].Name != args[1].Tensor.Shape[1].Name {
						diags = append(diags, diagnosticError(call.Span, "mean_pool sequence dimension mismatch: input %s vs mask %s", args[0].Tensor.Shape[1].Name, args[1].Tensor.Shape[1].Name))
					}
				}
			}
			return hir.Type{
				Kind: hir.TypeTensor,
				Tensor: &hir.TensorType{
					DType: args[0].Tensor.DType,
					Shape: []hir.DimExpr{{Name: args[0].Tensor.Shape[0].Name}, {Name: args[0].Tensor.Shape[2].Name}},
				},
			}, diags
		}
		diags = append(diags, diagnosticError(call.Span, "mean_pool expects f*[T, D] or f*[B, T, D]"))
		return hir.Type{}, diags
	case "transpose":
		if callable.Kind == syntax.CallableKernel {
			diags = append(diags, diagnosticError(call.Span, "transpose is only supported in pipeline bodies"))
		}
		if len(args) != 1 {
			diags = append(diags, diagnosticError(call.Span, "transpose expects 1 argument, got %d", len(args)))
			return hir.Type{}, diags
		}
		if isRank2Tensor(args[0]) {
			return hir.Type{
				Kind: hir.TypeTensor,
				Tensor: &hir.TensorType{
					DType: args[0].Tensor.DType,
					Shape: []hir.DimExpr{{Name: args[0].Tensor.Shape[1].Name}, {Name: args[0].Tensor.Shape[0].Name}},
				},
			}, diags
		}
		if isRank3Tensor(args[0]) {
			return hir.Type{
				Kind: hir.TypeTensor,
				Tensor: &hir.TensorType{
					DType: args[0].Tensor.DType,
					Shape: []hir.DimExpr{{Name: args[0].Tensor.Shape[0].Name}, {Name: args[0].Tensor.Shape[2].Name}, {Name: args[0].Tensor.Shape[1].Name}},
				},
			}, diags
		}
		diags = append(diags, diagnosticError(call.Span, "transpose expects f*[M, N] or f*[B, M, N]"))
		return hir.Type{}, diags
	case "masked_softmax":
		if len(args) != 2 {
			diags = append(diags, diagnosticError(call.Span, "masked_softmax expects 2 arguments, got %d", len(args)))
			return hir.Type{}, diags
		}
		if args[0].Kind != hir.TypeTensor || args[0].Tensor == nil {
			diags = append(diags, diagnosticError(call.Args[0].ExprSpan(), "masked_softmax scores must be a tensor"))
			return hir.Type{}, diags
		}
		if args[1].Kind != hir.TypeTensor || args[1].Tensor == nil || args[1].Tensor.DType != "i32" {
			diags = append(diags, diagnosticError(call.Args[1].ExprSpan(), "masked_softmax mask must be i32[T] or i32[B, T]"))
			return hir.Type{}, diags
		}
		if isRank2Tensor(args[0]) {
			if !isRank1Tensor(args[1]) {
				diags = append(diags, diagnosticError(call.Args[1].ExprSpan(), "masked_softmax mask rank must be 1 for rank-2 scores"))
			} else if args[0].Tensor.Shape[1].Name != args[1].Tensor.Shape[0].Name {
				diags = append(diags, diagnosticError(call.Span, "masked_softmax key dimension mismatch: scores %s vs mask %s", args[0].Tensor.Shape[1].Name, args[1].Tensor.Shape[0].Name))
			}
			return args[0], diags
		}
		if isRank3Tensor(args[0]) {
			if !isRank2Tensor(args[1]) {
				diags = append(diags, diagnosticError(call.Args[1].ExprSpan(), "masked_softmax mask rank must be 2 for rank-3 scores"))
			} else {
				if args[0].Tensor.Shape[0].Name != args[1].Tensor.Shape[0].Name {
					diags = append(diags, diagnosticError(call.Span, "masked_softmax batch dimension mismatch: scores %s vs mask %s", args[0].Tensor.Shape[0].Name, args[1].Tensor.Shape[0].Name))
				}
				if args[0].Tensor.Shape[2].Name != args[1].Tensor.Shape[1].Name {
					diags = append(diags, diagnosticError(call.Span, "masked_softmax key dimension mismatch: scores %s vs mask %s", args[0].Tensor.Shape[2].Name, args[1].Tensor.Shape[1].Name))
				}
			}
			return args[0], diags
		}
		diags = append(diags, diagnosticError(call.Span, "masked_softmax expects rank-2 or rank-3 score tensor"))
		return hir.Type{}, diags
	case "tanh", "sign_ste":
		if len(args) != 1 {
			diags = append(diags, diagnosticError(call.Span, "%s expects 1 argument, got %d", call.Callee, len(args)))
			return hir.Type{}, diags
		}
		if args[0].Kind != hir.TypeTensor || args[0].Tensor == nil || isScalarHIRType(args[0]) {
			diags = append(diags, diagnosticError(call.Span, "%s requires a tensor input", call.Callee))
			return hir.Type{}, diags
		}
		return args[0], diags
	case "token_interact":
		if len(args) != 1 {
			diags = append(diags, diagnosticError(call.Span, "token_interact expects 1 argument, got %d", len(args)))
			return hir.Type{}, diags
		}
		if !isRank2Tensor(args[0]) && !isRank3Tensor(args[0]) {
			diags = append(diags, diagnosticError(call.Span, "token_interact expects f*[T, D] or f*[B, T, D]"))
			return hir.Type{}, diags
		}
		if !isFloatDType(args[0].Tensor.DType) {
			diags = append(diags, diagnosticError(call.Span, "token_interact expects a floating-point tensor, got %s", args[0].Tensor.DType))
			return hir.Type{}, diags
		}
		return args[0], diags
	case "maxsim":
		if len(args) != 2 {
			diags = append(diags, diagnosticError(call.Span, "maxsim expects 2 arguments, got %d", len(args)))
			return hir.Type{}, diags
		}
		if isRank2Tensor(args[0]) && isRank2Tensor(args[1]) {
			if !isFloatDType(args[0].Tensor.DType) || !isFloatDType(args[1].Tensor.DType) {
				diags = append(diags, diagnosticError(call.Span, "maxsim expects floating-point tensors"))
				return hir.Type{}, diags
			}
			if args[0].Tensor.Shape[1].Name != args[1].Tensor.Shape[1].Name {
				diags = append(diags, diagnosticError(call.Span, "maxsim feature dimension mismatch: %s vs %s", args[0].Tensor.Shape[1].Name, args[1].Tensor.Shape[1].Name))
			}
			return hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: "f32", Shape: []hir.DimExpr{{Name: "1"}}}}, diags
		}
		if isRank3Tensor(args[0]) && isRank3Tensor(args[1]) {
			if !isFloatDType(args[0].Tensor.DType) || !isFloatDType(args[1].Tensor.DType) {
				diags = append(diags, diagnosticError(call.Span, "maxsim expects floating-point tensors"))
				return hir.Type{}, diags
			}
			if args[0].Tensor.Shape[2].Name != args[1].Tensor.Shape[2].Name {
				diags = append(diags, diagnosticError(call.Span, "maxsim feature dimension mismatch: %s vs %s", args[0].Tensor.Shape[2].Name, args[1].Tensor.Shape[2].Name))
			}
			return hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: "f32", Shape: []hir.DimExpr{{Name: args[0].Tensor.Shape[0].Name}, {Name: args[1].Tensor.Shape[0].Name}}}}, diags
		}
		diags = append(diags, diagnosticError(call.Span, "maxsim expects f*[Tq, D] x f*[Td, D] or f*[Q, Tq, D] x f*[N, Td, D]"))
		return hir.Type{}, diags
	case "retention_loss":
		if len(args) != 2 {
			diags = append(diags, diagnosticError(call.Span, "retention_loss expects 2 arguments, got %d", len(args)))
			return hir.Type{}, diags
		}
		if !isRank2Tensor(args[0]) || !isRank2Tensor(args[1]) {
			diags = append(diags, diagnosticError(call.Span, "retention_loss expects f*[T, D] student and anchor tensors"))
			return hir.Type{}, diags
		}
		if !isFloatDType(args[0].Tensor.DType) || !isFloatDType(args[1].Tensor.DType) {
			diags = append(diags, diagnosticError(call.Span, "retention_loss expects floating-point tensors"))
			return hir.Type{}, diags
		}
		if !sameTensorShape(args[0].Tensor, args[1].Tensor) {
			diags = append(diags, diagnosticError(call.Span, "retention_loss student and anchor shapes must match; got %s and %s", typeString(args[0]), typeString(args[1])))
		}
		return hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: "f32", Shape: []hir.DimExpr{{Name: "1"}}}}, diags
	case "softcap_swiglu":
		if len(args) != 4 {
			diags = append(diags, diagnosticError(call.Span, "softcap_swiglu expects 4 arguments, got %d", len(args)))
			return hir.Type{}, diags
		}
		if !isRank2Tensor(args[0]) || !isRank2Tensor(args[1]) {
			diags = append(diags, diagnosticError(call.Span, "softcap_swiglu expects f*[T, W] gate and up tensors"))
			return hir.Type{}, diags
		}
		if !isFloatDType(args[0].Tensor.DType) || !isFloatDType(args[1].Tensor.DType) {
			diags = append(diags, diagnosticError(call.Span, "softcap_swiglu expects floating-point gate and up tensors"))
			return hir.Type{}, diags
		}
		if !sameTensorShape(args[0].Tensor, args[1].Tensor) {
			diags = append(diags, diagnosticError(call.Span, "softcap_swiglu gate and up shapes must match; got %s and %s", typeString(args[0]), typeString(args[1])))
		}
		if args[0].Tensor.DType != args[1].Tensor.DType {
			diags = append(diags, diagnosticError(call.Span, "softcap_swiglu gate and up dtypes must match; got %s and %s", args[0].Tensor.DType, args[1].Tensor.DType))
		}
		for i, name := range []string{"gate_cap", "up_cap"} {
			if !isScalarFloatSemanticArg(call.Args[i+2], args[i+2], env) {
				diags = append(diags, diagnosticError(call.Args[i+2].ExprSpan(), "softcap_swiglu %s must be a numeric literal or scalar f32/f16", name))
			}
		}
		return args[0], diags
	case "lora_linear":
		if len(args) != 5 {
			diags = append(diags, diagnosticError(call.Span, "lora_linear expects 5 arguments, got %d", len(args)))
			return hir.Type{}, diags
		}
		if !isRank2Tensor(args[0]) || !isFloatDType(args[0].Tensor.DType) {
			diags = append(diags, diagnosticError(call.Span, "lora_linear expects x as f*[T, In]"))
			return hir.Type{}, diags
		}
		if !isRank2Tensor(args[1]) {
			diags = append(diags, diagnosticError(call.Span, "lora_linear expects base_w as [Out, In]"))
			return hir.Type{}, diags
		}
		if args[1].Tensor.DType != "q4" && args[1].Tensor.DType != "tq3" && args[1].Tensor.DType != "f16" && args[1].Tensor.DType != "f32" {
			diags = append(diags, diagnosticError(call.Span, "lora_linear base_w must be q4, tq3, f16, or f32, got %s", args[1].Tensor.DType))
			return hir.Type{}, diags
		}
		if !isRank2Tensor(args[2]) || !isFloatDType(args[2].Tensor.DType) {
			diags = append(diags, diagnosticError(call.Span, "lora_linear expects lora_a as f*[R, In]"))
			return hir.Type{}, diags
		}
		if !isRank2Tensor(args[3]) || !isFloatDType(args[3].Tensor.DType) {
			diags = append(diags, diagnosticError(call.Span, "lora_linear expects lora_b as f*[Out, R]"))
			return hir.Type{}, diags
		}
		if args[1].Tensor.Shape[1].Name != args[0].Tensor.Shape[1].Name {
			diags = append(diags, diagnosticError(call.Span, "lora_linear base_w inner dimension must match x: %s vs %s", args[1].Tensor.Shape[1].Name, args[0].Tensor.Shape[1].Name))
		}
		if args[2].Tensor.Shape[1].Name != args[0].Tensor.Shape[1].Name {
			diags = append(diags, diagnosticError(call.Span, "lora_linear lora_a inner dimension must match x: %s vs %s", args[2].Tensor.Shape[1].Name, args[0].Tensor.Shape[1].Name))
		}
		if args[3].Tensor.Shape[1].Name != args[2].Tensor.Shape[0].Name {
			diags = append(diags, diagnosticError(call.Span, "lora_linear lora_b rank dimension must match lora_a: %s vs %s", args[3].Tensor.Shape[1].Name, args[2].Tensor.Shape[0].Name))
		}
		if args[3].Tensor.Shape[0].Name != args[1].Tensor.Shape[0].Name {
			diags = append(diags, diagnosticError(call.Span, "lora_linear lora_b output dimension must match base_w: %s vs %s", args[3].Tensor.Shape[0].Name, args[1].Tensor.Shape[0].Name))
		}
		if !isScalarFloatSemanticArg(call.Args[4], args[4], env) {
			diags = append(diags, diagnosticError(call.Args[4].ExprSpan(), "lora_linear scale must be a numeric literal or scalar f32/f16"))
		}
		return hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: "f32", Shape: []hir.DimExpr{{Name: args[0].Tensor.Shape[0].Name}, {Name: args[1].Tensor.Shape[0].Name}}}}, diags
	case "routed_topk":
		if len(args) != 4 {
			diags = append(diags, diagnosticError(call.Span, "routed_topk expects 4 arguments, got %d", len(args)))
			return hir.Type{}, diags
		}
		if !isRank2Tensor(args[0]) || !isFloatDType(args[0].Tensor.DType) {
			diags = append(diags, diagnosticError(call.Span, "routed_topk expects logits as f*[T, E]"))
			return hir.Type{}, diags
		}
		if !isRank1Tensor(args[1]) || !isFloatDType(args[1].Tensor.DType) {
			diags = append(diags, diagnosticError(call.Span, "routed_topk expects bias as f*[E]"))
			return hir.Type{}, diags
		}
		if args[1].Tensor.Shape[0].Name != args[0].Tensor.Shape[1].Name {
			diags = append(diags, diagnosticError(call.Span, "routed_topk bias dimension must match logits experts: %s vs %s", args[1].Tensor.Shape[0].Name, args[0].Tensor.Shape[1].Name))
		}
		kDim, kValue, kKnown, kOK := semanticPositiveIntArg(call.Args[2], args[2], env)
		if !kOK {
			diags = append(diags, diagnosticError(call.Args[2].ExprSpan(), "routed_topk k must be a positive integer or scalar constant"))
			return hir.Type{}, diags
		}
		if kKnown {
			if experts, ok := concreteDimInt(args[0].Tensor.Shape[1].Name); ok && (kValue < 1 || kValue > experts) {
				diags = append(diags, diagnosticError(call.Args[2].ExprSpan(), "routed_topk k must satisfy 1 <= k <= %s, got %d", args[0].Tensor.Shape[1].Name, kValue))
			}
		}
		if !isScalarFloatSemanticArg(call.Args[3], args[3], env) {
			diags = append(diags, diagnosticError(call.Args[3].ExprSpan(), "routed_topk scale must be a numeric literal or scalar f32/f16"))
		}
		return hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: "f32", Shape: []hir.DimExpr{{Name: args[0].Tensor.Shape[0].Name}, {Name: kDim}}}}, diags
	case "kl_retention_loss":
		if len(args) != 3 {
			diags = append(diags, diagnosticError(call.Span, "kl_retention_loss expects 3 arguments, got %d", len(args)))
			return hir.Type{}, diags
		}
		if !isRank2Tensor(args[0]) || !isRank2Tensor(args[1]) {
			diags = append(diags, diagnosticError(call.Span, "kl_retention_loss expects f*[T, V] student and anchor tensors"))
			return hir.Type{}, diags
		}
		if !isFloatDType(args[0].Tensor.DType) || !isFloatDType(args[1].Tensor.DType) {
			diags = append(diags, diagnosticError(call.Span, "kl_retention_loss expects floating-point tensors"))
			return hir.Type{}, diags
		}
		if !sameTensorShape(args[0].Tensor, args[1].Tensor) {
			diags = append(diags, diagnosticError(call.Span, "kl_retention_loss student and anchor shapes must match; got %s and %s", typeString(args[0]), typeString(args[1])))
		}
		if !isScalarFloatSemanticArg(call.Args[2], args[2], env) {
			diags = append(diags, diagnosticError(call.Args[2].ExprSpan(), "kl_retention_loss temperature must be a numeric literal or scalar f32/f16"))
		} else if value, ok := semanticScalarFloatValue(call.Args[2], env); ok && value <= 0 {
			diags = append(diags, diagnosticError(call.Args[2].ExprSpan(), "kl_retention_loss temperature must be > 0"))
		}
		return hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: "f32", Shape: []hir.DimExpr{{Name: "1"}}}}, diags
	case "softmax", "rope", "normalize", "rmsnorm", "layernorm", "gelu":
		if len(args) != 1 {
			diags = append(diags, diagnosticError(call.Span, "%s expects 1 argument, got %d", call.Callee, len(args)))
			return hir.Type{}, diags
		}
		if args[0].Kind != hir.TypeTensor {
			diags = append(diags, diagnosticError(call.Span, "%s requires a tensor input", call.Callee))
			return hir.Type{}, diags
		}
		if env.kudaPTX && call.Callee == "gelu" && args[0].Tensor != nil && !kudaMapDType(args[0].Tensor.DType) {
			diags = append(diags, diagnosticError(call.Span, "Kuda PTX requires f16 or f32 tensor gelu, got %s", args[0].Tensor.DType))
		}
		if env.kudaPTX && (call.Callee == "normalize" || call.Callee == "rmsnorm" || call.Callee == "layernorm") && args[0].Tensor != nil {
			// Entries of different ranks can share one generated kernel.
			// Validate each call before deduplication.
			if !kudaMapDType(args[0].Tensor.DType) {
				diags = append(diags, diagnosticError(call.Span, "Kuda PTX requires f16 or f32 tensor normalization, got %s", args[0].Tensor.DType))
			}
			if !isRank2Tensor(args[0]) && !isRank3Tensor(args[0]) {
				diags = append(diags, diagnosticError(call.Span, "Kuda PTX normalization requires a rank-2 or rank-3 tensor, got rank %d", len(args[0].Tensor.Shape)))
			}
		}
		return args[0], diags
	case "dot", "cosine", "l2_distance":
		if len(args) != 2 {
			diags = append(diags, diagnosticError(call.Span, "%s expects 2 arguments, got %d", call.Callee, len(args)))
			return hir.Type{}, diags
		}
		if isRank1Tensor(args[0]) && isRank2Tensor(args[1]) {
			query := args[0].Tensor
			docs := args[1].Tensor
			if query.Shape[0].Name != docs.Shape[1].Name {
				diags = append(diags, diagnosticError(call.Span, "%s dimension mismatch: query %s vs docs %s", call.Callee, query.Shape[0].Name, docs.Shape[1].Name))
			}
			return hir.Type{
				Kind: hir.TypeTensor,
				Tensor: &hir.TensorType{
					DType: "f32",
					Shape: []hir.DimExpr{{Name: docs.Shape[0].Name}},
				},
			}, diags
		}
		if isRank2Tensor(args[0]) && isRank3Tensor(args[1]) {
			query := args[0].Tensor
			docs := args[1].Tensor
			if query.Shape[0].Name != docs.Shape[0].Name {
				diags = append(diags, diagnosticError(call.Span, "%s batch dimension mismatch: queries %s vs docs %s", call.Callee, query.Shape[0].Name, docs.Shape[0].Name))
			}
			if query.Shape[1].Name != docs.Shape[2].Name {
				diags = append(diags, diagnosticError(call.Span, "%s feature dimension mismatch: queries %s vs docs %s", call.Callee, query.Shape[1].Name, docs.Shape[2].Name))
			}
			return hir.Type{
				Kind: hir.TypeTensor,
				Tensor: &hir.TensorType{
					DType: "f32",
					Shape: []hir.DimExpr{{Name: docs.Shape[0].Name}, {Name: docs.Shape[1].Name}},
				},
			}, diags
		}
		diags = append(diags, diagnosticError(call.Span, "%s expects query/docs shapes f*[D] x f*[N,D] or f*[Q,D] x f*[Q,N,D]", call.Callee))
		return hir.Type{}, diags
	case "pack_candidates":
		if callable.Kind == syntax.CallableKernel {
			diags = append(diags, diagnosticError(call.Span, "pack_candidates is only supported in pipeline bodies"))
		}
		if len(args) != 3 {
			diags = append(diags, diagnosticError(call.Span, "pack_candidates expects 3 arguments, got %d", len(args)))
			return hir.Type{}, diags
		}
		if isRank1Tensor(args[0]) && isRank1Tensor(args[1]) && isRank2Tensor(args[2]) {
			if args[0].Tensor.DType != "i64" {
				diags = append(diags, diagnosticError(call.Span, "pack_candidates ids must be i64[K]"))
			}
			if args[1].Tensor.DType != "f32" {
				diags = append(diags, diagnosticError(call.Span, "pack_candidates scores must be f32[K]"))
			}
			if args[2].Tensor.DType != "q4" {
				diags = append(diags, diagnosticError(call.Span, "pack_candidates docs must be q4[K, D]"))
			}
			if args[0].Tensor.Shape[0].Name != args[1].Tensor.Shape[0].Name || args[0].Tensor.Shape[0].Name != args[2].Tensor.Shape[0].Name {
				diags = append(diags, diagnosticError(call.Span, "pack_candidates leading dimensions must match"))
			}
			return hir.Type{
				Kind: hir.TypeCandidatePack,
				CandidatePack: &hir.CandidatePackType{
					Shape: []hir.DimExpr{{Name: args[2].Tensor.Shape[0].Name}, {Name: args[2].Tensor.Shape[1].Name}},
				},
			}, diags
		}
		if isRank2Tensor(args[0]) && isRank2Tensor(args[1]) && isRank3Tensor(args[2]) {
			if args[0].Tensor.DType != "i64" {
				diags = append(diags, diagnosticError(call.Span, "pack_candidates ids must be i64[Q, K]"))
			}
			if args[1].Tensor.DType != "f32" {
				diags = append(diags, diagnosticError(call.Span, "pack_candidates scores must be f32[Q, K]"))
			}
			if args[2].Tensor.DType != "q4" {
				diags = append(diags, diagnosticError(call.Span, "pack_candidates docs must be q4[Q, K, D]"))
			}
			if args[0].Tensor.Shape[0].Name != args[1].Tensor.Shape[0].Name || args[0].Tensor.Shape[0].Name != args[2].Tensor.Shape[0].Name {
				diags = append(diags, diagnosticError(call.Span, "pack_candidates batch dimensions must match"))
			}
			if args[0].Tensor.Shape[1].Name != args[1].Tensor.Shape[1].Name || args[0].Tensor.Shape[1].Name != args[2].Tensor.Shape[1].Name {
				diags = append(diags, diagnosticError(call.Span, "pack_candidates candidate dimensions must match"))
			}
			return hir.Type{
				Kind: hir.TypeCandidatePack,
				CandidatePack: &hir.CandidatePackType{
					Shape: []hir.DimExpr{{Name: args[2].Tensor.Shape[0].Name}, {Name: args[2].Tensor.Shape[1].Name}, {Name: args[2].Tensor.Shape[2].Name}},
				},
			}, diags
		}
		diags = append(diags, diagnosticError(call.Span, "pack_candidates expects ids/scores/docs as i64[K] x f32[K] x q4[K,D] or i64[Q,K] x f32[Q,K] x q4[Q,K,D]"))
		return hir.Type{}, diags
	case "kv_read":
		if callable.Kind == syntax.CallableKernel {
			diags = append(diags, diagnosticError(call.Span, "kv_read is only supported in pipeline bodies"))
		}
		if len(args) != 1 {
			diags = append(diags, diagnosticError(call.Span, "kv_read expects 1 argument, got %d", len(args)))
			return hir.Type{}, diags
		}
		if args[0].Kind != hir.TypeKVCache {
			diags = append(diags, diagnosticError(call.Span, "kv_read requires a kv_cache input"))
			return hir.Type{}, diags
		}
		return hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{DType: "f16", Shape: []hir.DimExpr{{Name: "T"}, {Name: "D"}}}}, diags
	case "kv_write":
		if callable.Kind == syntax.CallableKernel {
			diags = append(diags, diagnosticError(call.Span, "kv_write is only supported in pipeline bodies"))
		}
		if len(args) != 2 {
			diags = append(diags, diagnosticError(call.Span, "kv_write expects 2 arguments, got %d", len(args)))
			return hir.Type{}, diags
		}
		if args[0].Kind != hir.TypeKVCache {
			diags = append(diags, diagnosticError(call.Span, "kv_write first argument must be kv_cache"))
		}
		if args[1].Kind != hir.TypeTensor {
			diags = append(diags, diagnosticError(call.Span, "kv_write second argument must be a tensor"))
		}
		return hir.Type{Kind: hir.TypeKVCache}, diags
	}

	target, ok := env.callables[call.Callee]
	if !ok {
		diags = append(diags, diagnosticError(call.Span, "unknown callable %q", call.Callee))
		return hir.Type{}, diags
	}
	if target.Kind == syntax.CallablePipeline {
		diags = append(diags, diagnosticError(call.Span, "pipeline calls are not supported yet: %s", call.Callee))
		return primaryCallableResultType(target), diags
	}
	if callable.Kind == syntax.CallableKernel {
		diags = append(diags, diagnosticError(call.Span, "kernel bodies cannot call named kernels yet: %s", call.Callee))
		return primaryCallableResultType(target), diags
	}
	if len(call.Args) != len(target.Params) {
		diags = append(diags, diagnosticError(call.Span, "call to %s expects %d arguments, got %d", call.Callee, len(target.Params), len(call.Args)))
		return primaryCallableResultType(target), diags
	}
	for i, param := range target.Params {
		want := lowerType(param.Type)
		got := args[i]
		if got.Kind != "" && !sameType(got, want) {
			diags = append(diags, diagnosticError(call.Args[i].ExprSpan(), "argument %d to %s has type %s, want %s", i+1, call.Callee, typeString(got), typeString(want)))
		}
	}
	return primaryCallableResultType(target), diags
}

func inferSemanticCompactMultiheadAttentionCallType(call *syntax.CallExpr, callable *syntax.CallableDecl, locals map[string]hir.Type, env moduleTypeEnv, heads int) (hir.Type, []syntax.Diagnostic) {
	diags := []syntax.Diagnostic{}
	args := make([]hir.Type, 0, len(call.Args))
	for _, arg := range call.Args {
		typ, argDiags := inferSemanticExprType(arg, callable, locals, env)
		diags = append(diags, argDiags...)
		args = append(args, typ)
	}
	if callable.Kind == syntax.CallableKernel {
		diags = append(diags, diagnosticError(call.Span, "%s is only supported in pipeline bodies", call.Callee))
	}
	if heads <= 0 {
		diags = append(diags, diagnosticError(call.Span, "%s num_attention_heads must be positive", call.Callee))
		return hir.Type{}, diags
	}
	if len(args) != 4 {
		diags = append(diags, diagnosticError(call.Span, "%s expects q, k, v, and attention_mask arguments, got %d", call.Callee, len(args)))
		return hir.Type{}, diags
	}
	for i, name := range []string{"q", "k", "v"} {
		if args[i].Kind != hir.TypeTensor || args[i].Tensor == nil {
			diags = append(diags, diagnosticError(call.Args[i].ExprSpan(), "%s %s must be a tensor", call.Callee, name))
			return hir.Type{}, diags
		}
		if !isRank2Tensor(args[i]) && !isRank3Tensor(args[i]) {
			diags = append(diags, diagnosticError(call.Args[i].ExprSpan(), "%s %s must be f*[T, D] or f*[B, T, D]", call.Callee, name))
			return hir.Type{}, diags
		}
	}
	q, k, v := args[0].Tensor, args[1].Tensor, args[2].Tensor
	if !sameTensorShape(args[0].Tensor, args[1].Tensor) || !sameTensorShape(args[0].Tensor, args[2].Tensor) {
		diags = append(diags, diagnosticError(call.Span, "%s q, k, and v must have identical shapes", call.Callee))
	}
	if q.DType != k.DType || q.DType != v.DType {
		diags = append(diags, diagnosticError(call.Span, "%s q, k, and v dtypes must match", call.Callee))
	}
	if args[3].Kind != hir.TypeTensor || args[3].Tensor == nil || args[3].Tensor.DType != "i32" {
		diags = append(diags, diagnosticError(call.Args[3].ExprSpan(), "%s attention_mask must be i32[T] or i32[B, T]", call.Callee))
		return hir.Type{}, diags
	}
	if isRank2Tensor(args[0]) {
		if !isRank1Tensor(args[3]) {
			diags = append(diags, diagnosticError(call.Args[3].ExprSpan(), "%s attention_mask rank must be 1 for rank-2 q/k/v", call.Callee))
		} else if q.Shape[0].Name != args[3].Tensor.Shape[0].Name {
			diags = append(diags, diagnosticError(call.Span, "%s token dimension mismatch: q %s vs mask %s", call.Callee, q.Shape[0].Name, args[3].Tensor.Shape[0].Name))
		}
		return args[0], diags
	}
	if !isRank2Tensor(args[3]) {
		diags = append(diags, diagnosticError(call.Args[3].ExprSpan(), "%s attention_mask rank must be 2 for rank-3 q/k/v", call.Callee))
		return args[0], diags
	}
	if q.Shape[0].Name != args[3].Tensor.Shape[0].Name {
		diags = append(diags, diagnosticError(call.Span, "%s batch dimension mismatch: q %s vs mask %s", call.Callee, q.Shape[0].Name, args[3].Tensor.Shape[0].Name))
	}
	if q.Shape[1].Name != args[3].Tensor.Shape[1].Name {
		diags = append(diags, diagnosticError(call.Span, "%s token dimension mismatch: q %s vs mask %s", call.Callee, q.Shape[1].Name, args[3].Tensor.Shape[1].Name))
	}
	return args[0], diags
}

func exprHasEffect(expr syntax.Expr) bool {
	call, ok := expr.(*syntax.CallExpr)
	if !ok {
		return false
	}
	return call.Callee == "kv_write"
}

func inferSemanticSparseAttentionCallType(call *syntax.CallExpr, callable *syntax.CallableDecl, locals map[string]hir.Type, env moduleTypeEnv) (hir.Type, []syntax.Diagnostic) {
	diags := []syntax.Diagnostic{}
	if callable.Kind == syntax.CallableKernel {
		diags = append(diags, diagnosticError(call.Span, "sparse_attention is only supported in pipeline bodies"))
	}
	if len(call.Args) != 3 && len(call.Args) != 4 {
		diags = append(diags, diagnosticError(call.Span, "sparse_attention expects query, key, value, and optional top_k literal"))
		return hir.Type{}, diags
	}
	if len(call.Args) == 4 {
		if _, ok := topKLiteral(call.Args[3]); !ok {
			diags = append(diags, diagnosticError(call.Args[3].ExprSpan(), "sparse_attention top_k must be a positive integer literal"))
		}
	}
	args := make([]hir.Type, 0, 3)
	for _, arg := range call.Args[:3] {
		typ, argDiags := inferSemanticExprType(arg, callable, locals, env)
		diags = append(diags, argDiags...)
		args = append(args, typ)
	}
	return inferSparseAttentionType(call, args, "sparse_attention", diags)
}

func inferSemanticTurboSparseAttentionCallType(call *syntax.CallExpr, callable *syntax.CallableDecl, locals map[string]hir.Type, env moduleTypeEnv) (hir.Type, []syntax.Diagnostic) {
	diags := []syntax.Diagnostic{}
	if callable.Kind == syntax.CallableKernel {
		diags = append(diags, diagnosticError(call.Span, "turbo_sparse_attention is only supported in pipeline bodies"))
	}
	if len(call.Args) != 5 && len(call.Args) != 6 && len(call.Args) != 8 {
		diags = append(diags, diagnosticError(call.Span, "turbo_sparse_attention expects query, key coords, key norms, value coords, value norms, optional top_k literal, and optional route_block_size/route_top_blocks literals"))
		return hir.Type{}, diags
	}
	if len(call.Args) == 6 || len(call.Args) == 8 {
		if _, ok := topKLiteral(call.Args[5]); !ok {
			diags = append(diags, diagnosticError(call.Args[5].ExprSpan(), "turbo_sparse_attention top_k must be a positive integer literal"))
		}
	}
	if len(call.Args) == 8 {
		if _, ok := topKLiteral(call.Args[6]); !ok {
			diags = append(diags, diagnosticError(call.Args[6].ExprSpan(), "turbo_sparse_attention route_block_size must be a positive integer literal"))
		}
		if _, ok := topKLiteral(call.Args[7]); !ok {
			diags = append(diags, diagnosticError(call.Args[7].ExprSpan(), "turbo_sparse_attention route_top_blocks must be a positive integer literal"))
		}
	}
	args := make([]hir.Type, 0, 5)
	for _, arg := range call.Args[:5] {
		typ, argDiags := inferSemanticExprType(arg, callable, locals, env)
		diags = append(diags, argDiags...)
		args = append(args, typ)
	}
	return inferTurboSparseAttentionType(call, args, diags)
}

func inferSparseAttentionType(call *syntax.CallExpr, args []hir.Type, name string, diags []syntax.Diagnostic) (hir.Type, []syntax.Diagnostic) {
	if len(args) != 3 {
		return hir.Type{}, diags
	}
	if isRank2Tensor(args[0]) && isRank2Tensor(args[1]) && isRank2Tensor(args[2]) {
		query, key, value := args[0].Tensor, args[1].Tensor, args[2].Tensor
		if query.Shape[1].Name != key.Shape[1].Name {
			diags = append(diags, diagnosticError(call.Span, "%s query/key feature dimension mismatch: %s vs %s", name, query.Shape[1].Name, key.Shape[1].Name))
		}
		if key.Shape[0].Name != value.Shape[0].Name {
			diags = append(diags, diagnosticError(call.Span, "%s key/value sequence dimension mismatch: %s vs %s", name, key.Shape[0].Name, value.Shape[0].Name))
		}
		return hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{
			DType: value.DType,
			Shape: []hir.DimExpr{{Name: query.Shape[0].Name}, {Name: value.Shape[1].Name}},
		}}, diags
	}
	if isRank3Tensor(args[0]) && isRank3Tensor(args[1]) && isRank3Tensor(args[2]) {
		query, key, value := args[0].Tensor, args[1].Tensor, args[2].Tensor
		if query.Shape[0].Name != key.Shape[0].Name || query.Shape[0].Name != value.Shape[0].Name {
			diags = append(diags, diagnosticError(call.Span, "%s batch dimensions must match", name))
		}
		if query.Shape[2].Name != key.Shape[2].Name {
			diags = append(diags, diagnosticError(call.Span, "%s query/key feature dimension mismatch: %s vs %s", name, query.Shape[2].Name, key.Shape[2].Name))
		}
		if key.Shape[1].Name != value.Shape[1].Name {
			diags = append(diags, diagnosticError(call.Span, "%s key/value sequence dimension mismatch: %s vs %s", name, key.Shape[1].Name, value.Shape[1].Name))
		}
		return hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{
			DType: value.DType,
			Shape: []hir.DimExpr{{Name: query.Shape[0].Name}, {Name: query.Shape[1].Name}, {Name: value.Shape[2].Name}},
		}}, diags
	}
	diags = append(diags, diagnosticError(call.Span, "%s expects rank-2 Q/K/V or rank-3 batched Q/K/V tensors", name))
	return hir.Type{}, diags
}

func inferTurboSparseAttentionType(call *syntax.CallExpr, args []hir.Type, diags []syntax.Diagnostic) (hir.Type, []syntax.Diagnostic) {
	if len(args) != 5 {
		return hir.Type{}, diags
	}
	query, keyCoords, keyNorms, valueCoords, valueNorms := args[0], args[1], args[2], args[3], args[4]
	if !isRank2Tensor(query) && !isRank3Tensor(query) {
		diags = append(diags, diagnosticError(call.Span, "turbo_sparse_attention query must be f*[Q, D] or f*[B, Q, D]"))
		return hir.Type{}, diags
	}
	if !isRank4Tensor(keyCoords) || !isRank4Tensor(valueCoords) || !isRank3Tensor(keyNorms) || !isRank3Tensor(valueNorms) {
		diags = append(diags, diagnosticError(call.Span, "turbo_sparse_attention expects coords as q*[B, D, T, 1] and norms as q_norm[B, T, 1]"))
		return hir.Type{}, diags
	}
	if !isQTensorDType(keyCoords.Tensor.DType) || !isQTensorDType(valueCoords.Tensor.DType) {
		diags = append(diags, diagnosticError(call.Span, "turbo_sparse_attention coords must be q1, q2, q4, or q8 tensors"))
	}
	if keyNorms.Tensor.DType != "q_norm" || valueNorms.Tensor.DType != "q_norm" {
		diags = append(diags, diagnosticError(call.Span, "turbo_sparse_attention norms must be q_norm tensors"))
	}
	keyShape := keyCoords.Tensor.Shape
	valueShape := valueCoords.Tensor.Shape
	if keyShape[0].Name != valueShape[0].Name {
		diags = append(diags, diagnosticError(call.Span, "turbo_sparse_attention key/value batch dimensions must match"))
	}
	if keyShape[2].Name != valueShape[2].Name {
		diags = append(diags, diagnosticError(call.Span, "turbo_sparse_attention key/value sequence dimensions must match"))
	}
	if keyShape[3].Name != "1" || valueShape[3].Name != "1" {
		diags = append(diags, diagnosticError(call.Span, "turbo_sparse_attention compressed coords must use width dimension 1"))
	}
	if !sameDimShape(keyNorms.Tensor.Shape, []hir.DimExpr{{Name: keyShape[0].Name}, {Name: keyShape[2].Name}, {Name: keyShape[3].Name}}) {
		diags = append(diags, diagnosticError(call.Span, "turbo_sparse_attention key norms must have shape [%s, %s, %s]", keyShape[0].Name, keyShape[2].Name, keyShape[3].Name))
	}
	if !sameDimShape(valueNorms.Tensor.Shape, []hir.DimExpr{{Name: valueShape[0].Name}, {Name: valueShape[2].Name}, {Name: valueShape[3].Name}}) {
		diags = append(diags, diagnosticError(call.Span, "turbo_sparse_attention value norms must have shape [%s, %s, %s]", valueShape[0].Name, valueShape[2].Name, valueShape[3].Name))
	}
	if isRank2Tensor(query) {
		if keyShape[0].Name != "1" {
			diags = append(diags, diagnosticError(call.Span, "turbo_sparse_attention rank-2 query expects compressed batch dimension 1"))
		}
		if query.Tensor.Shape[1].Name != keyShape[1].Name {
			diags = append(diags, diagnosticError(call.Span, "turbo_sparse_attention query/key feature dimension mismatch: %s vs %s", query.Tensor.Shape[1].Name, keyShape[1].Name))
		}
		return hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{
			DType: "f16",
			Shape: []hir.DimExpr{{Name: query.Tensor.Shape[0].Name}, {Name: valueShape[1].Name}},
		}}, diags
	}
	if query.Tensor.Shape[0].Name != keyShape[0].Name {
		diags = append(diags, diagnosticError(call.Span, "turbo_sparse_attention query/key batch dimension mismatch: %s vs %s", query.Tensor.Shape[0].Name, keyShape[0].Name))
	}
	if query.Tensor.Shape[2].Name != keyShape[1].Name {
		diags = append(diags, diagnosticError(call.Span, "turbo_sparse_attention query/key feature dimension mismatch: %s vs %s", query.Tensor.Shape[2].Name, keyShape[1].Name))
	}
	return hir.Type{Kind: hir.TypeTensor, Tensor: &hir.TensorType{
		DType: "f16",
		Shape: []hir.DimExpr{{Name: query.Tensor.Shape[0].Name}, {Name: query.Tensor.Shape[1].Name}, {Name: valueShape[1].Name}},
	}}, diags
}

func inferSemanticTopKCallType(call *syntax.CallExpr, callable *syntax.CallableDecl, locals map[string]hir.Type, env moduleTypeEnv) (hir.Type, []syntax.Diagnostic) {
	diags := []syntax.Diagnostic{}
	if callable.Kind == syntax.CallableKernel {
		diags = append(diags, diagnosticError(call.Span, "topk is only supported in pipeline bodies"))
	}
	if len(call.Args) != 2 {
		diags = append(diags, diagnosticError(call.Span, "topk expects 2 arguments, got %d", len(call.Args)))
		return hir.Type{}, diags
	}
	scoreType, scoreDiags := inferSemanticExprType(call.Args[0], callable, locals, env)
	diags = append(diags, scoreDiags...)
	if !isRank1Tensor(scoreType) && !isRank2Tensor(scoreType) {
		diags = append(diags, diagnosticError(call.Args[0].ExprSpan(), "topk scores input must be a rank-1 or rank-2 tensor"))
		return hir.Type{}, diags
	}
	k, ok := topKLiteral(call.Args[1])
	if !ok {
		diags = append(diags, diagnosticError(call.Args[1].ExprSpan(), "topk requires a positive integer literal limit"))
		return hir.Type{}, diags
	}
	out := hir.Type{
		Kind: hir.TypeTensor,
		Tensor: &hir.TensorType{
			DType: "i32",
			Shape: []hir.DimExpr{{Name: fmt.Sprintf("%d", k)}},
		},
	}
	if isRank2Tensor(scoreType) {
		out.Tensor.Shape = []hir.DimExpr{{Name: scoreType.Tensor.Shape[0].Name}, {Name: fmt.Sprintf("%d", k)}}
	}
	return out, diags
}

func declName(decl syntax.Decl) string {
	switch d := decl.(type) {
	case *syntax.ParamDecl:
		return d.Name
	case *syntax.ConstDecl:
		return d.Name
	case *syntax.CallableDecl:
		return d.Name
	default:
		return ""
	}
}

func sameType(a, b hir.Type) bool {
	if a.Kind != b.Kind {
		return false
	}
	if a.Kind == hir.TypeKVCache {
		return true
	}
	if a.Kind == hir.TypeCandidatePack {
		if a.CandidatePack == nil || b.CandidatePack == nil {
			return a.CandidatePack == b.CandidatePack
		}
		return sameDimShape(a.CandidatePack.Shape, b.CandidatePack.Shape)
	}
	if a.Tensor == nil || b.Tensor == nil {
		return a.Tensor == b.Tensor
	}
	if a.Tensor.DType != b.Tensor.DType {
		return false
	}
	return sameTensorShape(a.Tensor, b.Tensor)
}

func sameTensorShape(a, b *hir.TensorType) bool {
	if a == nil || b == nil {
		return a == b
	}
	if len(a.Shape) != len(b.Shape) {
		return false
	}
	for i := range a.Shape {
		if a.Shape[i].Name != b.Shape[i].Name {
			return false
		}
	}
	return true
}

func sameDimShape(a, b []hir.DimExpr) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i].Name != b[i].Name {
			return false
		}
	}
	return true
}

func sameSymbolicDim(a, b string) bool {
	if a != b {
		return false
	}
	return !isConcreteDim(a)
}

func isConcreteDim(dim string) bool {
	dim = strings.TrimSpace(dim)
	if dim == "" {
		return false
	}
	for _, r := range dim {
		if r < '0' || r > '9' {
			return false
		}
	}
	return true
}

func isRank1Tensor(t hir.Type) bool {
	return t.Kind == hir.TypeTensor && t.Tensor != nil && len(t.Tensor.Shape) == 1
}

func isRank2Tensor(t hir.Type) bool {
	return t.Kind == hir.TypeTensor && t.Tensor != nil && len(t.Tensor.Shape) == 2
}

func isRank3Tensor(t hir.Type) bool {
	return t.Kind == hir.TypeTensor && t.Tensor != nil && len(t.Tensor.Shape) == 3
}

func isRank4Tensor(t hir.Type) bool {
	return t.Kind == hir.TypeTensor && t.Tensor != nil && len(t.Tensor.Shape) == 4
}

func isQTensorDType(dtype string) bool {
	return dtype == "q1" || dtype == "q2" || dtype == "q4" || dtype == "q8"
}

func topKLiteral(expr syntax.Expr) (int, bool) {
	num, ok := expr.(*syntax.NumberExpr)
	if !ok {
		return 0, false
	}
	value := strings.TrimSpace(num.Text)
	if value == "" {
		return 0, false
	}
	n := 0
	for _, r := range value {
		if r < '0' || r > '9' {
			return 0, false
		}
		n = n*10 + int(r-'0')
	}
	return n, n > 0
}

func cloneDims(in []hir.DimExpr) []hir.DimExpr {
	if len(in) == 0 {
		return nil
	}
	out := make([]hir.DimExpr, len(in))
	copy(out, in)
	return out
}

func primaryCallableResultType(callable *syntax.CallableDecl) hir.Type {
	fields := callableResultFields(callable)
	if len(fields) == 0 {
		return hir.Type{}
	}
	return lowerType(fields[0].Type)
}

func typeString(t hir.Type) string {
	switch t.Kind {
	case hir.TypeKVCache:
		return "kv_cache"
	case hir.TypeTensor:
		if t.Tensor == nil {
			return "tensor<?>"
		}
		if len(t.Tensor.Shape) == 0 {
			return t.Tensor.DType
		}
		dims := make([]string, 0, len(t.Tensor.Shape))
		for _, dim := range t.Tensor.Shape {
			dims = append(dims, dim.Name)
		}
		return fmt.Sprintf("%s[%s]", t.Tensor.DType, strings.Join(dims, ", "))
	case hir.TypeCandidatePack:
		if t.CandidatePack == nil {
			return "candidate_pack<?>"
		}
		dims := make([]string, 0, len(t.CandidatePack.Shape))
		for _, dim := range t.CandidatePack.Shape {
			dims = append(dims, dim.Name)
		}
		return fmt.Sprintf("candidate_pack[%s]", strings.Join(dims, ", "))
	default:
		return "<invalid>"
	}
}

func diagnosticError(span syntax.Span, format string, args ...any) syntax.Diagnostic {
	return syntax.Diagnostic{
		Severity: syntax.SeverityError,
		Message:  fmt.Sprintf(format, args...),
		Span:     span,
	}
}
