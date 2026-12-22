package model

import (
	"errors"
	"slices"
	"strings"

	"m31labs.dev/eos/ir/graph"
	"m31labs.dev/eos/syntax"
)

// scope holds local names. A block starts a new chain, so it sees only its
// parameters and the top-level declarations.
type scope struct {
	parent *scope
	vars   map[string]*local
}

type local struct {
	value   value
	mutable bool
}

func newScope(parent *scope) *scope { return &scope{parent: parent, vars: map[string]*local{}} }

func (s *scope) declare(name string, v value, mutable bool) {
	s.vars[name] = &local{value: v, mutable: mutable}
}

func (s *scope) lookup(name string) *local {
	for ; s != nil; s = s.parent {
		if l := s.vars[name]; l != nil {
			return l
		}
	}
	return nil
}

// add appends a graph node. A node belongs to the innermost expert sum whose
// values it depends on, so a value that does not depend on the expert is
// computed once.
func (c *compiler) add(span syntax.Span, op graph.Op, attr graph.Attr, in ...graph.NodeID) (value, error) {
	level, deps := 0, uint64(0)
	if op == graph.OpRegionInput {
		level = len(c.regions)
	}
	for _, m := range in {
		level = max(level, c.level[m])
		deps |= 1 << c.level[m]
	}
	return c.place(span, op, attr, level, deps, in...)
}

func (c *compiler) place(span syntax.Span, op graph.Op, attr graph.Attr, level int, deps uint64, in ...graph.NodeID) (value, error) {
	id, err := c.g.Add(op, attr, span, in...)
	if err != nil {
		// Add puts the position in front; the diagnostic has its own.
		if inner := errors.Unwrap(err); inner != nil {
			err = inner
		}
		return value{}, c.errorf(span, "%v", err)
	}
	if rank := len(c.g.Nodes[id].Type.Shape); rank > maxRank {
		return value{}, c.errorf(span, "%v gives a tensor with %d axes; a tensor has at most %d", op, rank, maxRank)
	}
	c.level = append(c.level, level)
	if level > 0 {
		r := c.regions[level-1]
		r.body = append(r.body, id)
		r.deps |= deps & (1<<level - 1)
	}
	return value{kind: kindTensor, node: id}, nil
}

// tensor makes v a graph node. A compile-time number becomes a scalar
// constant: f32, or i32 for an integer where ids are wanted.
func (c *compiler) tensor(v value, want graph.DType, span syntax.Span) (graph.NodeID, error) {
	if v.kind == kindTensor {
		return v.node, nil
	}
	if !v.number() {
		return 0, c.errorf(span, "want a tensor or a number, got %s", v.describe())
	}
	constant := &graph.Const{DType: graph.F32}
	if want == graph.I32 && v.kind == kindInt && int64(int32(v.i)) == v.i {
		constant.DType, constant.Ints = graph.I32, []int32{int32(v.i)}
	} else {
		f, err := toFloat32(v)
		if err != nil {
			return 0, c.at(span, err)
		}
		constant.Floats = []float32{f}
	}
	out, err := c.add(span, graph.OpConst, graph.Attr{Const: constant})
	return out.node, err
}

// static evaluates an expression that must be known at compile time.
func (c *compiler) static(sc *scope, expr syntax.Expr, what string) (value, error) {
	v, err := c.eval(sc, expr)
	if err == nil && v.kind == kindTensor {
		err = c.errorf(expr.ExprSpan(), "%s must be known at compile time, but it is a tensor", what)
	}
	return v, err
}

func (c *compiler) integer(sc *scope, expr syntax.Expr, what string) (int64, error) {
	v, err := c.static(sc, expr, what)
	if err == nil && v.kind != kindInt {
		err = c.errorf(expr.ExprSpan(), "%s must be an integer, got %s", what, v.describe())
	}
	return v.i, err
}

func (c *compiler) condition(sc *scope, expr syntax.Expr) (bool, error) {
	v, err := c.static(sc, expr, "the condition")
	if err == nil && v.kind != kindBool {
		err = c.errorf(expr.ExprSpan(), "the condition must be true or false, got %s", v.describe())
	}
	return v.b, err
}

func (c *compiler) eval(sc *scope, expr syntax.Expr) (value, error) {
	if err := c.charge(expr.ExprSpan()); err != nil {
		return value{}, err
	}
	if err := c.enter(expr.ExprSpan()); err != nil {
		return value{}, err
	}
	defer func() { c.nesting-- }()
	switch e := expr.(type) {
	case *syntax.NumberExpr:
		v, err := numberValue(e.Text)
		return v, c.at(e.Span, err)
	case *syntax.StringExpr:
		return value{kind: kindString, s: e.Value}, nil
	case *syntax.IdentExpr:
		return c.name(sc, e)
	case *syntax.FieldExpr:
		return c.field(sc, e)
	case *syntax.ListExpr:
		list := value{kind: kindList, list: make([]value, len(e.Elems))}
		for i, elem := range e.Elems {
			v, err := c.static(sc, elem, "a list element")
			if err == nil && v.kind == kindList {
				// Lists of lists could double in size with each const.
				err = c.errorf(elem.ExprSpan(), "a list inside a list is not supported")
			}
			if err != nil {
				return value{}, err
			}
			list.list[i] = v
		}
		return list, nil
	case *syntax.BinaryExpr:
		return c.binary(sc, e)
	case *syntax.IfExpr:
		// Only the chosen branch is lowered.
		cond, err := c.condition(sc, e.Cond)
		if err != nil {
			return value{}, err
		}
		if cond {
			return c.eval(sc, e.Then)
		}
		return c.eval(sc, e.Else)
	case *syntax.MatchExpr:
		return c.match(sc, e)
	case *syntax.IndexExpr:
		return c.index(sc, e)
	case *syntax.CallExpr:
		return c.call(sc, e)
	case *syntax.SumExpr:
		return c.expertSum(sc, e)
	}
	return value{}, c.errorf(expr.ExprSpan(), "this expression is not supported")
}

func (c *compiler) name(sc *scope, e *syntax.IdentExpr) (value, error) {
	if l := sc.lookup(e.Name); l != nil {
		return l.value, nil
	}
	switch d := c.globals[e.Name].(type) {
	case *syntax.ConstDecl:
		return c.constantValue(d, e.Span)
	case *syntax.ParamDecl:
		if c.declaring {
			return value{}, c.errorf(e.Span, "param %s cannot be used in a declaration", e.Name)
		}
		at, err := c.entry(sc, c.params[e.Name], e.Name, nil, e.Span)
		if err != nil {
			return value{}, err
		}
		return c.param(at, e.Span)
	case *syntax.StateDecl:
		if c.declaring {
			return value{}, c.errorf(e.Span, "state %s cannot be used in a declaration", e.Name)
		}
		at, err := c.entry(sc, c.states[e.Name], e.Name, nil, e.Span)
		if err != nil {
			return value{}, err
		}
		return c.read(at, e.Span)
	case *syntax.BlockDecl:
		return value{}, c.errorf(e.Span, "%s is a block; call it with arguments", e.Name)
	}
	switch {
	case e.Name == c.configName:
		return value{}, c.errorf(e.Span, "%s is the config; name a field, as in %s.field", e.Name, e.Name)
	case c.letters[e.Name]:
		return value{kind: kindLetter, s: e.Name}, nil
	case e.Name == "true" || e.Name == "false":
		return value{}, c.errorf(e.Span, "%q is not declared; it is a literal only as a config default", e.Name)
	}
	return value{}, c.errorf(e.Span, "%q is not declared", e.Name)
}

// constantValue evaluates a const when first used.
func (c *compiler) constantValue(d *syntax.ConstDecl, use syntax.Span) (value, error) {
	k := c.consts[d.Name]
	if k == nil {
		k = &constant{}
		c.consts[d.Name] = k
	}
	if k.done {
		return k.value, nil
	}
	if k.busy {
		return value{}, c.errorf(use, "const %s is defined in terms of itself", d.Name)
	}
	k.busy = true
	var v value
	var err error
	if d.Expr == nil {
		v, err = numberValue(d.Value)
		err = c.at(d.Span, err)
	} else {
		v, err = c.static(newScope(nil), d.Expr, "const "+d.Name)
	}
	if err == nil && d.HasType {
		if err = c.constantLength(d, v); err == nil {
			v, err = c.constantType(d, v)
		}
	}
	if err != nil {
		return value{}, err
	}
	k.value, k.done = v, true
	return v, nil
}

// constantLength checks a declared list length. A type without a shape says
// nothing about it.
func (c *compiler) constantLength(d *syntax.ConstDecl, v value) error {
	shape := d.Type.Shape
	if len(shape) == 0 {
		return nil
	}
	if len(shape) != 1 {
		return c.errorf(d.Type.Span, "const %s: a list has one length, as in int[3]", d.Name)
	}
	n, err := c.integer(newScope(nil), dimExpr(shape[0]), "the length of const "+d.Name)
	if err != nil {
		return err
	}
	if v.kind != kindList || int64(len(v.list)) != n {
		return c.errorf(d.Span, "const %s is declared as a list of %d, but it is %s", d.Name, n, v.describe())
	}
	return nil
}

// constantType checks a const against its declared type; for a list, the type
// is that of the elements.
func (c *compiler) constantType(d *syntax.ConstDecl, v value) (value, error) {
	if v.kind == kindList {
		out := value{kind: kindList, list: make([]value, len(v.list))}
		for i, elem := range v.list {
			converted, err := c.constantType(d, elem)
			if err != nil {
				return value{}, err
			}
			out.list[i] = converted
		}
		return out, nil
	}
	switch t := d.Type.Name; {
	case (t == "int" || t == "i32") && v.kind == kindInt, t == "bool" && v.kind == kindBool:
		return v, nil
	case (t == "float" || t == "f32") && v.number():
		return value{kind: kindFloat, f: v.float()}, nil
	}
	return value{}, c.errorf(d.Span, "const %s is declared %s, but it is %s", d.Name, d.Type.Name, v.describe())
}

func (c *compiler) param(at int, span syntax.Span) (value, error) {
	if c.paramNodes[at] < 0 {
		v, err := c.add(span, graph.OpParam, graph.Attr{Index: at})
		if err != nil {
			return value{}, err
		}
		c.paramNodes[at] = v.node
	}
	return value{kind: kindTensor, node: c.paramNodes[at]}, nil
}

func (c *compiler) field(sc *scope, e *syntax.FieldExpr) (value, error) {
	ident, ok := e.X.(*syntax.IdentExpr)
	if !ok || ident.Name != c.configName || sc.lookup(ident.Name) != nil {
		return value{}, c.errorf(e.Span, "only the config has fields; cannot read .%s here", e.Name)
	}
	v, ok := c.config[e.Name]
	if !ok {
		return value{}, c.errorf(e.Span, "the config has no field %s", e.Name)
	}
	return v, nil
}

func (c *compiler) binary(sc *scope, e *syntax.BinaryExpr) (value, error) {
	if e.Op == "&&" || e.Op == "||" {
		// The right side is not evaluated when the left decides, so that it
		// can be a bounds guard.
		left, err := c.condition(sc, e.Left)
		if err != nil || left == (e.Op == "||") {
			return value{kind: kindBool, b: left}, err
		}
		right, err := c.condition(sc, e.Right)
		return value{kind: kindBool, b: right}, err
	}
	// The parser writes -x as 0 - x, with the zero spanning the whole
	// expression.
	if zero, ok := e.Left.(*syntax.NumberExpr); ok && e.Op == "-" && zero.Text == "0" && zero.Span == e.Span {
		x, err := c.eval(sc, e.Right)
		if err != nil {
			return value{}, err
		}
		if x.kind != kindTensor {
			x, err = negate(x)
			return x, c.at(e.Span, err)
		}
		minus, err := c.tensor(value{kind: kindFloat, f: -1}, graph.F32, e.Span)
		if err != nil {
			return value{}, err
		}
		return c.add(e.Span, graph.OpMul, graph.Attr{}, minus, x.node)
	}
	x, err := c.eval(sc, e.Left)
	if err != nil {
		return value{}, err
	}
	y, err := c.eval(sc, e.Right)
	if err != nil {
		return value{}, err
	}
	if x.kind != kindTensor && y.kind != kindTensor {
		v, err := constBinary(e.Op, x, y)
		return v, c.at(e.Span, err)
	}
	ops := map[string]graph.Op{"+": graph.OpAdd, "-": graph.OpSub, "*": graph.OpMul, "/": graph.OpDiv}
	op, ok := ops[e.Op]
	if !ok {
		return value{}, c.errorf(e.Span, "%q works on compile-time values only, not on tensors", e.Op)
	}
	if op == graph.OpDiv && y.number() && y.float() == 0 {
		return value{}, c.errorf(e.Span, "division by zero")
	}
	a, err := c.tensor(x, graph.F32, e.Left.ExprSpan())
	if err != nil {
		return value{}, err
	}
	b, err := c.tensor(y, graph.F32, e.Right.ExprSpan())
	if err != nil {
		return value{}, err
	}
	return c.add(e.Span, op, graph.Attr{}, a, b)
}

// match lowers the arm for the subject's letter. The arms must name every
// letter of its pattern, once each.
func (c *compiler) match(sc *scope, e *syntax.MatchExpr) (value, error) {
	subject, err := c.static(sc, e.Subject, "the subject of match")
	if err != nil {
		return value{}, err
	}
	if subject.kind != kindLetter || subject.letters == nil {
		return value{}, c.errorf(e.Subject.ExprSpan(), "match needs a letter of a config pattern, got %s", subject.describe())
	}
	var chosen syntax.Expr
	var covered []string
	for _, arm := range e.Arms {
		if !slices.Contains(subject.letters, arm.Pattern) {
			return value{}, c.errorf(arm.Span, "%s is not a letter of the pattern { %s }", arm.Pattern, strings.Join(subject.letters, ", "))
		}
		if slices.Contains(covered, arm.Pattern) {
			return value{}, c.errorf(arm.Span, "match names %s twice", arm.Pattern)
		}
		covered = append(covered, arm.Pattern)
		if arm.Pattern == subject.s {
			chosen = arm.Value
		}
	}
	for _, letter := range subject.letters {
		if !slices.Contains(covered, letter) {
			return value{}, c.errorf(e.Span, "match does not cover the letter %s", letter)
		}
	}
	return c.eval(sc, chosen)
}

// index is an entry of an indexed param or state, an element of a compile-time
// list, or a slice of a tensor.
func (c *compiler) index(sc *scope, e *syntax.IndexExpr) (value, error) {
	if ident, ok := e.X.(*syntax.IdentExpr); ok && !c.declaring && sc.lookup(ident.Name) == nil {
		entities := c.params
		if _, state := c.globals[ident.Name].(*syntax.StateDecl); state {
			entities = c.states
		}
		if entity := entities[ident.Name]; entity != nil && entity.indexed {
			if len(e.Indices) != 1 {
				return value{}, c.errorf(e.Span, "%s takes one index; slice the entry with a second pair of brackets", ident.Name)
			}
			at, err := c.entry(sc, entity, ident.Name, e.Indices[0], e.Span)
			if err != nil {
				return value{}, err
			}
			if _, state := c.globals[ident.Name].(*syntax.StateDecl); state {
				return c.read(at, e.Span)
			}
			return c.param(at, e.Span)
		}
	}
	x, err := c.eval(sc, e.X)
	if err != nil {
		return value{}, err
	}
	switch x.kind {
	case kindList:
		if len(e.Indices) != 1 {
			return value{}, c.errorf(e.Span, "a list takes one index")
		}
		i, err := c.integer(sc, e.Indices[0], "a list index")
		if err != nil {
			return value{}, err
		}
		if i < 0 || i >= int64(len(x.list)) {
			return value{}, c.errorf(e.Span, "index %d is outside the list of %d values", i, len(x.list))
		}
		if x.read != nil {
			x.read[i] = true
		}
		return x.list[i], nil
	case kindTensor:
		return c.slice(sc, x.node, e)
	}
	return value{}, c.errorf(e.Span, "cannot index %s", x.describe())
}

func (c *compiler) slice(sc *scope, x graph.NodeID, e *syntax.IndexExpr) (value, error) {
	t := c.g.Nodes[x].Type
	if len(e.Indices) != len(t.Shape) {
		return value{}, c.errorf(e.Span, "%v has %d axes and needs a slice for each, got %d", t, len(t.Shape), len(e.Indices))
	}
	bounds := make([]graph.Bound, len(t.Shape))
	for a, index := range e.Indices {
		s, ok := index.(*syntax.SliceExpr)
		if !ok {
			return value{}, c.errorf(index.ExprSpan(), "index each axis of %v with a slice such as a:b; use gather to select by id", t)
		}
		lo, hi := int64(0), int64(t.Shape[a].Size)
		var err error
		if s.Low != nil {
			if lo, err = c.integer(sc, s.Low, "a slice bound"); err != nil {
				return value{}, err
			}
		}
		if s.High != nil {
			if hi, err = c.integer(sc, s.High, "a slice bound"); err != nil {
				return value{}, err
			}
		}
		if lo < 0 || lo > hi || hi > int64(t.Shape[a].Size) {
			return value{}, c.errorf(s.Span, "slice %d:%d is outside axis %d of %v", lo, hi, a, t)
		}
		bounds[a] = graph.Bound{Start: int(lo), End: int(hi)}
	}
	return c.add(e.Span, graph.OpSlice, graph.Attr{Bounds: bounds}, x)
}

// expertSum lowers the body once, into a region that runs per expert.
func (c *compiler) expertSum(sc *scope, e *syntax.SumExpr) (value, error) {
	if e.Element == e.Weight {
		return value{}, c.errorf(e.Span, "the expert sum binds %s twice", e.Element)
	}
	for _, name := range []string{e.Element, e.Weight} {
		if err := c.unhidden(sc, name, e.Span); err != nil {
			return value{}, err
		}
	}
	if len(c.regions) >= maxRegions {
		return value{}, c.errorf(e.Span, "expert sums are nested too deeply")
	}
	operand := func(expr syntax.Expr, want graph.DType) (graph.NodeID, error) {
		v, err := c.eval(sc, expr)
		if err != nil {
			return 0, err
		}
		return c.tensor(v, want, expr.ExprSpan())
	}
	ids, err := operand(e.Elements, graph.I32)
	if err != nil {
		return value{}, err
	}
	weights, err := operand(e.Weights, graph.F32)
	if err != nil {
		return value{}, err
	}

	r := &region{}
	c.regions = append(c.regions, r)
	depth := len(c.regions)
	inner := newScope(sc)
	var inputs []graph.NodeID
	for i, name := range []string{e.Element, e.Weight} {
		v, err := c.add(e.Span, graph.OpRegionInput, graph.Attr{Index: i})
		if err != nil {
			return value{}, err
		}
		inputs = append(inputs, v.node)
		inner.declare(name, v, false)
	}
	body, err := c.eval(inner, e.Body)
	if err != nil {
		return value{}, err
	}
	result, err := c.tensor(body, graph.F32, e.Body.ExprSpan())
	if err != nil {
		return value{}, err
	}
	c.regions = c.regions[:depth-1]

	// The sum sits at the deepest level that it or its body depends on.
	deps := r.deps | 1<<c.level[ids] | 1<<c.level[weights]
	if c.level[result] < depth {
		deps |= 1 << c.level[result]
	}
	level := 0
	for l := range depth {
		if deps&(1<<l) != 0 {
			level = l
		}
	}
	c.g.Regions = append(c.g.Regions, graph.Region{Inputs: inputs, Body: r.body, Result: result})
	return c.place(e.Span, graph.OpExpertSum, graph.Attr{Index: len(c.g.Regions) - 1}, level, deps, ids, weights)
}
