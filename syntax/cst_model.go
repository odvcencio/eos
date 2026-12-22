package syntax

import gotreesitter "github.com/odvcencio/gotreesitter"

func (l *cstLowerer) lowerRange(n *gotreesitter.Node) (Range, bool) {
	if n == nil {
		return Range{}, false
	}
	start := l.lowerExpr(l.Field(n, "start"))
	end := l.lowerExpr(l.Field(n, "end"))
	return Range{Start: start, End: end, Span: spanOf(n)}, start != nil && end != nil
}

func (l *cstLowerer) lowerIndexBinding(n *gotreesitter.Node) *IndexBinding {
	variable := l.Field(n, "variable")
	bounds, ok := l.lowerRange(l.Field(n, "range"))
	if variable == nil || !ok {
		return nil
	}
	binding := &IndexBinding{Var: l.Text(variable), Range: bounds, Span: spanOf(n)}
	if filter := l.Field(n, "filter"); filter != nil {
		if binding.Filter = l.lowerExpr(filter); binding.Filter == nil {
			return nil
		}
	}
	return binding
}

func (l *cstLowerer) lowerStateDecl(n *gotreesitter.Node) Decl {
	name := l.Field(n, "name")
	mode := l.Field(n, "mode")
	typeNode := l.Field(n, "type")
	if name == nil || mode == nil || typeNode == nil {
		l.errorf(n, "malformed state declaration")
		return nil
	}
	typ, ok := l.lowerType(typeNode)
	if !ok {
		return nil
	}
	decl := &StateDecl{Name: l.Text(name), Mode: StateMode(l.Text(mode)), Type: typ, Span: spanOf(n)}
	if index := l.Field(n, "index"); index != nil {
		if decl.Index = l.lowerIndexBinding(index); decl.Index == nil {
			return nil
		}
	}
	return decl
}

func (l *cstLowerer) lowerBlockDecl(n *gotreesitter.Node) Decl {
	name := l.Field(n, "name")
	params := l.Field(n, "parameters")
	result := l.Field(n, "result")
	body := l.Field(n, "body")
	if name == nil || params == nil || result == nil || body == nil {
		l.errorf(n, "malformed block declaration")
		return nil
	}
	typ, ok := l.lowerType(result)
	if !ok {
		return nil
	}
	return &BlockDecl{Name: l.Text(name), Params: l.lowerFields(params), Result: typ, Body: l.lowerBody(body), Span: spanOf(n)}
}

func (l *cstLowerer) lowerConfigDecl(n *gotreesitter.Node) Decl {
	name := l.Field(n, "name")
	if name == nil {
		l.errorf(n, "malformed config declaration")
		return nil
	}
	decl := &ConfigDecl{Name: l.Text(name), Span: spanOf(n)}
	for i := 0; i < n.NamedChildCount(); i++ {
		if child := n.NamedChild(i); l.Type(child) == "config_field" {
			if field, ok := l.lowerConfigField(child); ok {
				decl.Fields = append(decl.Fields, field)
			}
		}
	}
	return decl
}

func (l *cstLowerer) lowerConfigField(n *gotreesitter.Node) (ConfigField, bool) {
	name := l.Field(n, "name")
	typeNode := l.Field(n, "type")
	keyNode := l.Field(n, "key")
	if name == nil || typeNode == nil || keyNode == nil {
		l.errorf(n, "malformed config field")
		return ConfigField{}, false
	}
	field := ConfigField{Name: l.Text(name), Span: spanOf(n)}
	key, ok := l.unquoteEosString(keyNode)
	if !ok {
		return ConfigField{}, false
	}
	field.Key = key
	if l.Type(typeNode) == "pattern_type" {
		if field.Pattern = l.lowerPatternType(typeNode); field.Pattern == nil {
			return ConfigField{}, false
		}
	} else if field.Type, ok = l.lowerType(typeNode); !ok {
		return ConfigField{}, false
	}
	if value := l.Field(n, "default"); value != nil {
		if field.Default = l.lowerLiteral(value); field.Default == nil {
			return ConfigField{}, false
		}
	}
	return field, true
}

func (l *cstLowerer) lowerPatternType(n *gotreesitter.Node) *PatternType {
	pattern := &PatternType{Span: spanOf(n)}
	for i := 0; i < n.NamedChildCount(); i++ {
		child := n.NamedChild(i)
		if l.Type(child) != "pattern_letter" {
			continue
		}
		name := l.Field(child, "name")
		if name == nil {
			return nil
		}
		letter := PatternLetter{Name: l.Text(name), Letter: l.Text(name), Span: spanOf(child)}
		if text := l.Field(child, "letter"); text != nil {
			value, ok := l.unquoteEosString(text)
			if !ok {
				return nil
			}
			letter.Letter = value
		}
		pattern.Letters = append(pattern.Letters, letter)
	}
	return pattern
}

// lowerLiteral lowers a config default, which must be a literal.
func (l *cstLowerer) lowerLiteral(n *gotreesitter.Node) Expr {
	if text, ok := l.numberText(n); ok {
		return &NumberExpr{Text: text, Span: spanOf(n)}
	}
	switch l.Type(n) {
	case "string_literal":
		return l.lowerExpr(n)
	case "identifier":
		switch text := l.Text(n); text {
		case "inf":
			return &NumberExpr{Text: text, Span: spanOf(n)}
		case "true", "false":
			return &BoolExpr{Value: text == "true", Span: spanOf(n)}
		}
	case "unary_expression":
		if operand := l.Field(n, "operand"); l.Text(operand) == "inf" {
			return &NumberExpr{Text: "-inf", Span: spanOf(n)}
		}
	case "list_literal":
		list := &ListExpr{Span: spanOf(n)}
		for i := 0; i < n.NamedChildCount(); i++ {
			if child := n.NamedChild(i); !child.IsExtra() {
				elem := l.lowerLiteral(child)
				if elem == nil {
					return nil
				}
				list.Elems = append(list.Elems, elem)
			}
		}
		return list
	}
	l.errorf(n, "default %q is not a literal", l.Text(n))
	return nil
}
