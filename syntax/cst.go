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
	value, ok := l.constValueText(valueNode)
	if !ok {
		return nil
	}
	decl.Value = value
	return decl
}

// Flattens a const value node.
func (l *cstLowerer) constValueText(n *gotreesitter.Node) (string, bool) {
	if n == nil {
		return "", false
	}
	switch l.Type(n) {
	case "number", "integer", "float_literal":
		return l.Text(n), true
	case "unary_expression":
		opNode := l.Field(n, "operator")
		operandNode := l.Field(n, "operand")
		if opNode == nil || l.Text(opNode) != "-" || operandNode == nil {
			l.errorf(n, "unsupported const value %q", l.Text(n))
			return "", false
		}
		operand, ok := l.constValueText(operandNode)
		if !ok {
			return "", false
		}
		return "-" + operand, true
	default:
		l.errorf(n, "unsupported const value %q", l.Text(n))
		return "", false
	}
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

	for i := 0; i < bodyNode.NamedChildCount(); i++ {
		stmt := l.lowerStmt(bodyNode.NamedChild(i))
		if stmt != nil {
			decl.Body = append(decl.Body, stmt)
		}
	}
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
			typ.Shape = append(typ.Shape, DimExpr{Text: l.Text(dimNode), Span: spanOf(dimNode)})
		}
	}
	return typ, true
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
	switch l.Type(n) {
	case "identifier":
		return &IdentExpr{Name: l.Text(n), Span: spanOf(n)}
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
		if n == nil {
			return nil
		}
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
	return &CallExpr{
		Callee:    l.Text(calleeNode),
		Intrinsic: intrinsic,
		Args:      l.lowerExprList(argsNode),
		Span:      spanOf(n),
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
