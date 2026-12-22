package syntax

import (
	"fmt"
	"strconv"
	"strings"

	gotreesitter "github.com/odvcencio/gotreesitter"
	walk "github.com/odvcencio/gotreesitter/taproot/walk"
)

type cstLowerer struct {
	*walk.Walker
	diags []Diagnostic
}

func parseWithTreeSitter(moduleName string, src []byte) (*File, []Diagnostic) {
	tree, lang, err := ParseTree(src)
	defer tree.Release()
	file := &File{
		ModuleName: moduleName,
		Source:     append([]byte(nil), src...),
	}
	if err != nil {
		file.Diagnostics = []Diagnostic{{
			Severity: SeverityError,
			Message:  err.Error(),
			Span:     Span{Start: 0, End: 0, Line: 1, Column: 1},
		}}
		return file, file.Diagnostics
	}

	root := tree.RootNode()
	if root == nil || tree.ParseStoppedEarly() {
		file.Diagnostics = []Diagnostic{{
			Severity: SeverityError,
			Message:  "parser stopped before reading the complete Eos source",
			Span:     spanOf(root),
		}}
		return file, file.Diagnostics
	}
	l := &cstLowerer{Walker: walk.NewWalker(lang, file.Source)}
	if root.HasErrorOrMissing() {
		if !l.collectParseErrors(root) {
			l.diags = append(l.diags, Diagnostic{
				Severity: SeverityError,
				Message:  "invalid Eos syntax",
				Span:     spanOf(root),
			})
		}
		file.Diagnostics = append(file.Diagnostics, l.diags...)
		return file, file.Diagnostics
	}

	l.checkReserved(root)
	for i := 0; i < root.NamedChildCount(); i++ {
		decl := l.lowerDecl(root.NamedChild(i))
		if decl != nil {
			file.Decls = append(file.Decls, decl)
		}
	}
	file.Diagnostics = append(file.Diagnostics, l.diags...)
	return file, file.Diagnostics
}

func (l *cstLowerer) lowerDecl(n *gotreesitter.Node) Decl {
	switch l.Type(n) {
	case "const_declaration":
		return l.lowerConstDecl(n)
	case "param_declaration":
		return l.lowerParamDecl(n)
	case "kernel_declaration":
		return l.lowerCallableDecl(n, CallableKernel)
	case "pipeline_declaration":
		return l.lowerCallableDecl(n, CallablePipeline)
	case "config_declaration":
		return l.lowerConfigDecl(n)
	case "block_declaration":
		return l.lowerBlockDecl(n)
	case "state_declaration":
		return l.lowerStateDecl(n)
	case "comment":
		return nil
	default:
		l.errorf(n, "expected declaration, found %q", l.Type(n))
		return nil
	}
}

func (l *cstLowerer) lowerParamDecl(n *gotreesitter.Node) Decl {
	nameNode := l.Field(n, "name")
	typeNode := l.Field(n, "type")
	bindingNode := l.Field(n, "binding")
	if nameNode == nil || typeNode == nil || bindingNode == nil {
		l.errorf(n, "malformed param declaration")
		return nil
	}
	typ, ok := l.lowerType(typeNode)
	if !ok {
		return nil
	}
	weight := firstNamedChildOfType(l.Walker, bindingNode, "string_literal")
	if weight == nil {
		l.errorf(bindingNode, "expected @weight annotation")
		return nil
	}
	binding, ok := l.unquoteEosString(weight)
	if !ok {
		return nil
	}
	decl := &ParamDecl{
		Name:    l.Text(nameNode),
		Type:    typ,
		Binding: binding,
		Span:    spanOf(n),
	}
	if index := l.Field(n, "index"); index != nil {
		if decl.Index = l.lowerIndexBinding(index); decl.Index == nil {
			return nil
		}
	}
	l.lowerParamModifiers(n, decl)
	return decl
}

// Populates param modifier flags and annotation values.
func (l *cstLowerer) lowerParamModifiers(n *gotreesitter.Node, decl *ParamDecl) {
	for i := 0; i < n.NamedChildCount(); i++ {
		child := n.NamedChild(i)
		if child.IsExtra() {
			continue
		}
		var candidates []*gotreesitter.Node
		switch l.Type(child) {
		case "param_modifier":
			for j := 0; j < child.NamedChildCount(); j++ {
				candidates = append(candidates, child.NamedChild(j))
			}
			if len(candidates) == 0 {
				candidates = append(candidates, child)
			}
		case "trainable_annotation", "ste_annotation", "frozen_annotation", "lora_annotation", "quant_annotation":
			candidates = append(candidates, child)
		default:
			continue
		}
		for _, cand := range candidates {
			l.applyParamModifier(decl, cand)
		}
	}
	// Fallback for grammars/csts that expose the modifier only via the
	// legacy trainable field rather than as a named child above.
	if !decl.Trainable {
		if trainableNode := l.Field(n, "trainable"); trainableNode != nil {
			decl.Trainable = true
		}
	}
}

func (l *cstLowerer) applyParamModifier(decl *ParamDecl, cand *gotreesitter.Node) {
	switch l.paramModifierKind(cand) {
	case "trainable":
		if decl.Trainable {
			l.errorf(cand, "duplicate @trainable modifier on param %q", decl.Name)
			return
		}
		decl.Trainable = true
	case "ste":
		if decl.STE {
			l.errorf(cand, "duplicate @ste modifier on param %q", decl.Name)
			return
		}
		decl.STE = true
	case "frozen":
		if decl.Frozen {
			l.errorf(cand, "duplicate @frozen modifier on param %q", decl.Name)
			return
		}
		decl.Frozen = true
	case "lora":
		l.applyLoRAAnnotation(decl, cand)
	case "quant":
		l.applyQuantAnnotation(decl, cand)
	}
}

// Applies a @lora annotation.
func (l *cstLowerer) applyLoRAAnnotation(decl *ParamDecl, cand *gotreesitter.Node) {
	if decl.HasLoRA {
		l.errorf(cand, "duplicate @lora modifier on param %q", decl.Name)
		return
	}
	decl.HasLoRA = true
	decl.LoRARank = 16
	seenRank, seenAlpha, alphaSet := false, false, false
	applyArg := func(node *gotreesitter.Node, key, raw string) {
		switch key {
		case "rank":
			if seenRank {
				l.errorf(node, "duplicate @lora rank argument on param %q", decl.Name)
				return
			}
			seenRank = true
			rank, err := strconv.Atoi(raw)
			if err != nil || rank <= 0 {
				l.errorf(node, "@lora rank must be a positive integer, got %q on param %q", raw, decl.Name)
				return
			}
			decl.LoRARank = rank
		case "alpha":
			if seenAlpha {
				l.errorf(node, "duplicate @lora alpha argument on param %q", decl.Name)
				return
			}
			seenAlpha = true
			alpha, err := strconv.ParseFloat(raw, 64)
			if err != nil || alpha <= 0 {
				l.errorf(node, "@lora alpha must be a positive number, got %q on param %q", raw, decl.Name)
				return
			}
			decl.LoRAAlpha = alpha
			alphaSet = true
		default:
			l.errorf(node, "@lora unknown argument %q on param %q (want rank or alpha)", key, decl.Name)
		}
	}
	foundArg := false
	for i := 0; i < cand.NamedChildCount(); i++ {
		arg := cand.NamedChild(i)
		if arg.IsExtra() || l.Type(arg) != "lora_arg" {
			continue
		}
		foundArg = true
		keyNode := l.Field(arg, "key")
		if keyNode == nil {
			keyNode = firstNamedChildOfType(l.Walker, arg, "identifier")
		}
		valueNode := l.Field(arg, "value")
		if valueNode == nil {
			valueNode = firstNamedChildOfType(l.Walker, arg, "number")
		}
		if keyNode == nil || valueNode == nil {
			l.errorf(arg, "malformed @lora argument on param %q", decl.Name)
			continue
		}
		applyArg(arg, strings.TrimSpace(l.Text(keyNode)), strings.TrimSpace(l.Text(valueNode)))
	}
	if !foundArg {
		text := strings.TrimSpace(l.Text(cand))
		open := strings.Index(text, "(")
		closeIdx := strings.LastIndex(text, ")")
		if open >= 0 && closeIdx > open {
			inner := strings.TrimSpace(text[open+1 : closeIdx])
			for _, part := range strings.Split(inner, ",") {
				part = strings.TrimSpace(part)
				if part == "" {
					continue
				}
				kv := strings.SplitN(part, "=", 2)
				if len(kv) != 2 {
					l.errorf(cand, "malformed @lora argument %q on param %q", part, decl.Name)
					continue
				}
				applyArg(cand, strings.TrimSpace(kv[0]), strings.TrimSpace(kv[1]))
			}
		}
	}
	if !alphaSet {
		decl.LoRAAlpha = float64(decl.LoRARank)
	}
}

// Applies a @quant annotation.
func (l *cstLowerer) applyQuantAnnotation(decl *ParamDecl, cand *gotreesitter.Node) {
	if decl.QuantScheme != "" {
		l.errorf(cand, "duplicate @quant modifier on param %q", decl.Name)
		return
	}
	var scheme string
	schemeNode := l.Field(cand, "scheme")
	if schemeNode == nil {
		schemeNode = firstNamedChildOfType(l.Walker, cand, "string_literal")
	}
	if schemeNode != nil {
		value, ok := l.unquoteEosString(schemeNode)
		if !ok {
			return
		}
		scheme = value
	} else {
		text := strings.TrimSpace(l.Text(cand))
		start := strings.Index(text, "\"")
		end := strings.LastIndex(text, "\"")
		if start < 0 || end <= start {
			l.errorf(cand, "@quant scheme must be a string literal on param %q", decl.Name)
			return
		}
		value, err := strconv.Unquote(text[start : end+1])
		if err != nil {
			l.errorf(cand, "@quant scheme must be a string literal on param %q", decl.Name)
			return
		}
		scheme = value
	}
	if strings.TrimSpace(scheme) == "" {
		l.errorf(cand, "@quant scheme must not be empty on param %q", decl.Name)
		return
	}
	decl.QuantScheme = scheme
}

// Classifies a modifier annotation node.
func (l *cstLowerer) paramModifierKind(cand *gotreesitter.Node) string {
	switch l.Type(cand) {
	case "trainable_annotation":
		return "trainable"
	case "ste_annotation":
		return "ste"
	case "frozen_annotation":
		return "frozen"
	case "lora_annotation":
		return "lora"
	case "quant_annotation":
		return "quant"
	}
	if l.Type(cand) == "param_modifier" {
		for j := 0; j < cand.NamedChildCount(); j++ {
			if kind := l.paramModifierKind(cand.NamedChild(j)); kind != "" {
				return kind
			}
		}
		text := strings.TrimSpace(l.Text(cand))
		switch {
		case strings.HasPrefix(text, "@lora"):
			return "lora"
		case strings.HasPrefix(text, "@quant"):
			return "quant"
		case strings.Contains(text, "trainable"):
			return "trainable"
		case strings.Contains(text, "ste"):
			return "ste"
		case strings.Contains(text, "frozen"):
			return "frozen"
		}
	}
	return ""
}

func (l *cstLowerer) lowerConstDecl(n *gotreesitter.Node) Decl {
	nameNode := l.Field(n, "name")
	valueNode := l.Field(n, "value")
	if nameNode == nil || valueNode == nil {
		l.errorf(n, "malformed const declaration")
		return nil
	}
	decl := &ConstDecl{
		Name: l.Text(nameNode),
		Span: spanOf(n),
	}
	if typeNode := l.Field(n, "type"); typeNode != nil {
		typ, ok := l.lowerType(typeNode)
		if !ok {
			return nil
		}
		decl.Type = typ
		decl.HasType = true
	}
	if value, ok := l.numberText(valueNode); ok {
		decl.Value = value
	} else if decl.Expr = l.lowerExpr(valueNode); decl.Expr == nil {
		return nil
	}
	return decl
}

// numberText flattens a plain or negated number.
func (l *cstLowerer) numberText(n *gotreesitter.Node) (string, bool) {
	switch l.Type(n) {
	case "number", "integer", "float_literal":
		return l.Text(n), true
	case "unary_expression":
		operand, ok := l.numberText(l.Field(n, "operand"))
		return "-" + operand, ok
	}
	return "", false
}

func (l *cstLowerer) lowerCallableDecl(n *gotreesitter.Node, kind CallableKind) Decl {
	nameNode := l.Field(n, "name")
	paramsNode := l.Field(n, "parameters")
	resultNode := l.Field(n, "result")
	bodyNode := l.Field(n, "body")
	if nameNode == nil || paramsNode == nil || resultNode == nil || bodyNode == nil {
		l.errorf(n, "malformed %s declaration", kind)
		return nil
	}

	decl := &CallableDecl{
		Kind:   kind,
		Name:   l.Text(nameNode),
		Params: l.lowerFields(paramsNode),
		Span:   spanOf(n),
	}
	if l.Type(resultNode) == "result_list" {
		if kind != CallablePipeline {
			l.errorf(resultNode, "kernel result must be a single type")
			return nil
		}
		decl.Results = l.lowerFields(resultNode)
	} else {
		result, ok := l.lowerType(resultNode)
		if !ok {
			return nil
		}
		decl.Result = result
	}

	decl.Body = l.lowerBody(bodyNode)
	return decl
}

func (l *cstLowerer) lowerFields(parent *gotreesitter.Node) []Field {
	fields := []Field{}
	for i := 0; i < parent.NamedChildCount(); i++ {
		child := parent.NamedChild(i)
		if l.Type(child) != "field" {
			continue
		}
		field, ok := l.lowerField(child)
		if ok {
			fields = append(fields, field)
		}
	}
	return fields
}

func (l *cstLowerer) lowerField(n *gotreesitter.Node) (Field, bool) {
	nameNode := l.Field(n, "name")
	typeNode := l.Field(n, "type")
	if nameNode == nil || typeNode == nil {
		l.errorf(n, "malformed field")
		return Field{}, false
	}
	typ, ok := l.lowerType(typeNode)
	if !ok {
		return Field{}, false
	}
	return Field{Name: l.Text(nameNode), Type: typ, Span: spanOf(n)}, true
}

func (l *cstLowerer) lowerType(n *gotreesitter.Node) (TypeRef, bool) {
	nameNode := l.Field(n, "name")
	if nameNode == nil {
		l.errorf(n, "malformed type reference")
		return TypeRef{}, false
	}
	typ := TypeRef{Name: l.Text(nameNode), Span: spanOf(n)}
	if shapeNode := l.Field(n, "shape"); shapeNode != nil {
		for i := 0; i < shapeNode.NamedChildCount(); i++ {
			dimNode := shapeNode.NamedChild(i)
			if l.Type(dimNode) != "dimension" {
				continue
			}
			dim, ok := l.lowerDim(dimNode)
			if !ok {
				return TypeRef{}, false
			}
			typ.Shape = append(typ.Shape, dim)
		}
	}
	return typ, true
}

func (l *cstLowerer) lowerDim(n *gotreesitter.Node) (DimExpr, bool) {
	dim := DimExpr{Text: l.Text(n), Span: spanOf(n)}
	value := l.firstNode(n)
	if l.Type(value) == "identifier" && dim.Text != "inf" {
		return dim, true
	}
	switch expr := l.lowerExpr(value).(type) {
	case nil:
		return DimExpr{}, false
	case *NumberExpr:
		if _, err := strconv.ParseUint(expr.Text, 10, 64); err == nil {
			dim.Text = expr.Text // drops any parentheses
			return dim, true
		}
	case *StringExpr:
	default:
		dim.Expr = expr
		return dim, true
	}
	l.errorf(n, "dimension %q is not an integer", dim.Text)
	return DimExpr{}, false
}

// firstNode returns the first named child of n that is not a comment.
func (l *cstLowerer) firstNode(n *gotreesitter.Node) *gotreesitter.Node {
	for i := 0; i < n.NamedChildCount(); i++ {
		if child := n.NamedChild(i); !child.IsExtra() {
			return child
		}
	}
	return nil
}

func (l *cstLowerer) lowerBody(n *gotreesitter.Node) []Stmt {
	var body []Stmt
	for i := 0; i < n.NamedChildCount(); i++ {
		if stmt := l.lowerStmt(n.NamedChild(i)); stmt != nil {
			body = append(body, stmt)
		}
	}
	return body
}

func (l *cstLowerer) lowerStmt(n *gotreesitter.Node) Stmt {
	switch l.Type(n) {
	case "let_statement":
		nameNode := l.Field(n, "name")
		valueNode := l.Field(n, "value")
		if nameNode == nil || valueNode == nil {
			l.errorf(n, "malformed let statement")
			return nil
		}
		expr := l.lowerExpr(valueNode)
		if expr == nil {
			return nil
		}
		return &LetStmt{Name: l.Text(nameNode), Expr: expr, Span: spanOf(n)}
	case "return_statement":
		valuesNode := l.Field(n, "values")
		if valuesNode == nil {
			l.errorf(n, "malformed return statement")
			return nil
		}
		exprs := l.lowerExprList(valuesNode)
		if len(exprs) == 0 {
			return nil
		}
		stmt := &ReturnStmt{Span: spanOf(n)}
		if len(exprs) == 1 {
			stmt.Expr = exprs[0]
		} else {
			stmt.Exprs = exprs
		}
		return stmt
	case "expression_statement":
		exprNode := l.Field(n, "expression")
		if exprNode == nil {
			l.errorf(n, "malformed expression statement")
			return nil
		}
		expr := l.lowerExpr(exprNode)
		if expr == nil {
			return nil
		}
		return &ExprStmt{Expr: expr, Span: spanOf(n)}
	case "var_statement":
		nameNode := l.Field(n, "name")
		expr := l.lowerExpr(l.Field(n, "value"))
		if nameNode == nil || expr == nil {
			return nil
		}
		return &VarStmt{Name: l.Text(nameNode), Expr: expr, Span: spanOf(n)}
	case "assignment_statement":
		target := l.lowerExpr(l.Field(n, "target"))
		value := l.lowerExpr(l.Field(n, "value"))
		if target == nil || value == nil {
			return nil
		}
		if !assignable(target) {
			l.errorf(n, "can only assign to a name or to an indexed name")
			return nil
		}
		return &AssignStmt{Target: target, Value: value, Span: spanOf(n)}
	case "for_statement":
		nameNode := l.Field(n, "variable")
		body := l.Field(n, "body")
		bounds, ok := l.lowerRange(l.Field(n, "range"))
		if nameNode == nil || body == nil || !ok {
			return nil
		}
		return &ForStmt{Var: l.Text(nameNode), Range: bounds, Body: l.lowerBody(body), Span: spanOf(n)}
	case "comment":
		return nil
	default:
		l.errorf(n, "expected statement, found %q", l.Type(n))
		return nil
	}
}

func (l *cstLowerer) lowerExprList(n *gotreesitter.Node) []Expr {
	var exprs []Expr
	for i := 0; i < n.NamedChildCount(); i++ {
		child := n.NamedChild(i)
		if child.IsExtra() {
			continue
		}
		expr := l.lowerExpr(child)
		if expr != nil {
			exprs = append(exprs, expr)
		}
	}
	return exprs
}

func (l *cstLowerer) lowerExpr(n *gotreesitter.Node) Expr {
	if n == nil {
		return nil
	}
	switch l.Type(n) {
	case "identifier":
		if l.Text(n) == "inf" {
			return &NumberExpr{Text: "inf", Span: spanOf(n)}
		}
		return &IdentExpr{Name: l.Text(n), Span: spanOf(n)}
	case "field_expression":
		operand := l.lowerExpr(l.Field(n, "operand"))
		name := l.Field(n, "name")
		if operand == nil || name == nil {
			return nil
		}
		return &FieldExpr{X: operand, Name: l.Text(name), Span: spanOf(n)}
	case "index_expression":
		return l.lowerIndexExpr(n)
	case "if_expression":
		cond := l.lowerExpr(l.Field(n, "condition"))
		then := l.lowerExpr(l.Field(n, "consequence"))
		other := l.lowerExpr(l.Field(n, "alternative"))
		if cond == nil || then == nil || other == nil {
			return nil
		}
		return &IfExpr{Cond: cond, Then: then, Else: other, Span: spanOf(n)}
	case "match_expression":
		return l.lowerMatchExpr(n)
	case "sum_expression":
		return l.lowerSumExpr(n)
	case "list_literal":
		list := &ListExpr{Span: spanOf(n)}
		for i := 0; i < n.NamedChildCount(); i++ {
			if child := n.NamedChild(i); !child.IsExtra() {
				elem := l.lowerExpr(child)
				if elem == nil {
					return nil
				}
				list.Elems = append(list.Elems, elem)
			}
		}
		return list
	case "number":
		return &NumberExpr{Text: l.Text(n), Span: spanOf(n)}
	case "string_literal":
		value, ok := l.unquoteEosString(n)
		if !ok {
			return nil
		}
		return &StringExpr{Value: value, Span: spanOf(n)}
	case "call_expression":
		return l.lowerCallExpr(n, false)
	case "intrinsic_call_expression":
		return l.lowerCallExpr(n, true)
	case "binary_expression":
		left := l.lowerExpr(l.Field(n, "left"))
		right := l.lowerExpr(l.Field(n, "right"))
		op := l.Text(l.Field(n, "operator"))
		if left == nil || right == nil || op == "" {
			l.errorf(n, "malformed binary expression")
			return nil
		}
		if isComparison(op) && (l.isBareComparison(l.Field(n, "left")) || l.isBareComparison(l.Field(n, "right"))) {
			l.errorf(n, "comparisons do not chain; add parentheses")
			return nil
		}
		return &BinaryExpr{Op: op, Left: left, Right: right, Span: spanOf(n)}
	case "unary_expression":
		operand := l.lowerExpr(l.Field(n, "operand"))
		op := l.Text(l.Field(n, "operator"))
		if operand == nil || op != "-" {
			l.errorf(n, "malformed unary expression")
			return nil
		}
		zero := &NumberExpr{Text: "0", Span: spanOf(n)}
		return &BinaryExpr{Op: "-", Left: zero, Right: operand, Span: spanOf(n)}
	case "parenthesized_expression":
		return l.lowerExpr(l.Field(n, "expression"))
	default:
		l.errorf(n, "expected expression, found %q", l.Type(n))
		return nil
	}
}

func (l *cstLowerer) lowerCallExpr(n *gotreesitter.Node, intrinsic bool) Expr {
	calleeNode := l.Field(n, "callee")
	argsNode := l.Field(n, "arguments")
	if calleeNode == nil || argsNode == nil {
		l.errorf(n, "malformed call expression")
		return nil
	}
	call := &CallExpr{Callee: l.Text(calleeNode), Intrinsic: intrinsic, Span: spanOf(n)}
	seen := map[string]bool{}
	for i := 0; i < argsNode.NamedChildCount(); i++ {
		child := argsNode.NamedChild(i)
		if child.IsExtra() {
			continue
		}
		if l.Type(child) != "named_argument" {
			if len(call.Named) > 0 {
				l.errorf(child, "positional argument after a named argument")
			}
			if arg := l.lowerExpr(child); arg != nil {
				call.Args = append(call.Args, arg)
			}
			continue
		}
		name := l.Text(l.Field(child, "name"))
		if seen[name] {
			l.errorf(child, "duplicate argument %q", name)
		}
		seen[name] = true
		if value := l.lowerExpr(l.Field(child, "value")); value != nil {
			call.Named = append(call.Named, NamedArg{Name: name, Value: value, Span: spanOf(child)})
		}
	}
	return call
}

func (l *cstLowerer) lowerIndexExpr(n *gotreesitter.Node) Expr {
	operandNode := l.Field(n, "operand")
	operand := l.lowerExpr(operandNode)
	if operand == nil {
		return nil
	}
	index := &IndexExpr{X: operand, Span: spanOf(n)}
	skippedOperand := false
	for i := 0; i < n.NamedChildCount(); i++ {
		child := n.NamedChild(i)
		if child.IsExtra() {
			continue
		}
		if !skippedOperand {
			skippedOperand = true
			continue
		}
		var item Expr
		if l.Type(child) == "slice" {
			slice := &SliceExpr{Span: spanOf(child)}
			if low := l.Field(child, "low"); low != nil {
				if slice.Low = l.lowerExpr(low); slice.Low == nil {
					return nil
				}
			}
			if high := l.Field(child, "high"); high != nil {
				if slice.High = l.lowerExpr(high); slice.High == nil {
					return nil
				}
			}
			item = slice
		} else if item = l.lowerExpr(child); item == nil {
			return nil
		}
		index.Indices = append(index.Indices, item)
	}
	return index
}

func (l *cstLowerer) lowerMatchExpr(n *gotreesitter.Node) Expr {
	subject := l.lowerExpr(l.Field(n, "subject"))
	if subject == nil {
		return nil
	}
	match := &MatchExpr{Subject: subject, Span: spanOf(n)}
	for i := 0; i < n.NamedChildCount(); i++ {
		arm := n.NamedChild(i)
		if l.Type(arm) != "match_arm" {
			continue
		}
		pattern := l.Field(arm, "pattern")
		value := l.lowerExpr(l.Field(arm, "value"))
		if pattern == nil || value == nil {
			return nil
		}
		match.Arms = append(match.Arms, MatchArm{Pattern: l.Text(pattern), Value: value, Span: spanOf(arm)})
	}
	return match
}

func (l *cstLowerer) lowerSumExpr(n *gotreesitter.Node) Expr {
	callee := l.Field(n, "callee")
	element := l.Field(n, "element")
	weight := l.Field(n, "weight")
	sourceNode := l.Field(n, "source")
	if callee == nil || element == nil || weight == nil || sourceNode == nil {
		l.errorf(n, "malformed expert sum")
		return nil
	}
	if l.Text(callee) != "sum" {
		l.errorf(callee, "only sum can bind (element, weight) pairs, found %q", l.Text(callee))
		return nil
	}
	source, _ := l.lowerExpr(sourceNode).(*CallExpr)
	if source == nil || source.Callee != "zip" || len(source.Args) != 2 || len(source.Named) != 0 {
		l.errorf(sourceNode, "expert sum needs zip(elements, weights)")
		return nil
	}
	body := l.lowerExpr(l.Field(n, "body"))
	if body == nil {
		return nil
	}
	return &SumExpr{
		Element:  l.Text(element),
		Weight:   l.Text(weight),
		Elements: source.Args[0],
		Weights:  source.Args[1],
		Body:     body,
		Span:     spanOf(n),
	}
}

func isComparison(op string) bool {
	switch op {
	case "==", "!=", "<", "<=", ">", ">=":
		return true
	}
	return false
}

// isBareComparison reports whether n is a comparison without parentheses.
func (l *cstLowerer) isBareComparison(n *gotreesitter.Node) bool {
	return l.Type(n) == "binary_expression" && isComparison(l.Text(l.Field(n, "operator")))
}

// declaredNames lists, per node type, the fields that introduce a name.
var declaredNames = map[string][]string{
	"let_statement":        {"name"},
	"var_statement":        {"name"},
	"for_statement":        {"variable"},
	"sum_expression":       {"element", "weight"},
	"index_binding":        {"variable"},
	"field":                {"name"},
	"const_declaration":    {"name"},
	"param_declaration":    {"name"},
	"state_declaration":    {"name"},
	"block_declaration":    {"name"},
	"kernel_declaration":   {"name"},
	"pipeline_declaration": {"name"},
	"config_declaration":   {"name"},
	"config_field":         {"name"},
	"pattern_letter":       {"name"},
}

// assignable reports whether e is a name or an indexed name without slices.
func assignable(e Expr) bool {
	switch e := e.(type) {
	case *IdentExpr:
		return true
	case *IndexExpr:
		for _, index := range e.Indices {
			if _, slice := index.(*SliceExpr); slice {
				return false
			}
		}
		_, ok := e.X.(*IdentExpr)
		return ok
	}
	return false
}

// checkReserved rejects reserved words used as names, and "inf" as a declared
// name because every read of it means the constant. The lexer treats a word
// as a keyword only where the grammar expects one, so it cannot do this.
func (l *cstLowerer) checkReserved(n *gotreesitter.Node) {
	if l.Type(n) == "identifier" {
		switch word := l.Text(n); word {
		case "if", "else", "match", "for", "var":
			l.errorf(n, "%q is a reserved word", word)
		}
		return
	}
	for _, field := range declaredNames[l.Type(n)] {
		if name := l.Field(n, field); name != nil && l.Text(name) == "inf" {
			l.errorf(name, `"inf" is a constant and cannot be declared`)
		}
	}
	for i := 0; i < n.NamedChildCount(); i++ {
		l.checkReserved(n.NamedChild(i))
	}
}

func (l *cstLowerer) collectParseErrors(n *gotreesitter.Node) bool {
	if n == nil {
		return false
	}
	if n.IsError() || n.IsMissing() {
		l.diags = append(l.diags, Diagnostic{
			Severity: SeverityError,
			Message:  fmt.Sprintf("invalid Eos syntax near %q", strings.TrimSpace(l.Text(n))),
			Span:     spanOf(n),
		})
		return true
	}
	found := false
	for i := 0; i < n.ChildCount(); i++ {
		if l.collectParseErrors(n.Child(i)) {
			found = true
		}
	}
	return found
}

func (l *cstLowerer) errorf(n *gotreesitter.Node, format string, args ...any) {
	l.diags = append(l.diags, Diagnostic{
		Severity: SeverityError,
		Message:  fmt.Sprintf(format, args...),
		Span:     spanOf(n),
	})
}

// firstNamedChildOfType walks the immediate named children of n and returns
// the first whose type matches typ.
func firstNamedChildOfType(w *walk.Walker, n *gotreesitter.Node, typ string) *gotreesitter.Node {
	if n == nil {
		return nil
	}
	for i := 0; i < n.NamedChildCount(); i++ {
		child := n.NamedChild(i)
		if w.Type(child) == typ {
			return child
		}
	}
	return nil
}

func spanOf(n *gotreesitter.Node) Span {
	if n == nil {
		return Span{Line: 1, Column: 1}
	}
	start := n.StartPoint()
	return Span{
		Start:  int(n.StartByte()),
		End:    int(n.EndByte()),
		Line:   int(start.Row) + 1,
		Column: int(start.Column) + 1,
	}
}

func (l *cstLowerer) unquoteEosString(n *gotreesitter.Node) (string, bool) {
	raw := l.Text(n)
	value, err := strconv.Unquote(raw)
	if err == nil {
		return value, true
	}
	l.errorf(n, "invalid Eos string literal %s: %v", raw, err)
	return "", false
}
