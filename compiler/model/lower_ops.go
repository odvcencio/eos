package model

import (
	"slices"
	"strings"

	"m31labs.dev/eos/ir/graph"
	"m31labs.dev/eos/syntax"
)

// builtin is the signature of a built-in operator. A parameter written
// "name?" may be left out.
type builtin struct {
	op     graph.Op // OpInvalid for the compile-time functions
	params []string
}

var builtins = map[string]builtin{
	"exp":       {graph.OpExp, []string{"x"}},
	"sigmoid":   {graph.OpSigmoid, []string{"x"}},
	"silu":      {graph.OpSiLU, []string{"x"}},
	"softplus":  {graph.OpSoftplus, []string{"x"}},
	"relu":      {graph.OpReLU, []string{"x"}},
	"square":    {graph.OpSquare, []string{"x"}},
	"clamp":     {graph.OpClamp, []string{"x", "lo", "hi"}},
	"matmul":    {graph.OpMatMul, []string{"a", "b"}},
	"outer":     {graph.OpOuter, []string{"a", "b"}},
	"reshape":   {graph.OpReshape, []string{"x", "shape"}},
	"transpose": {graph.OpTranspose, []string{"x", "axes"}},
	"concat":    {graph.OpConcat, []string{"a", "b", "axis"}},
	"repeat":    {graph.OpRepeat, []string{"x", "n", "axis"}},
	"gather":    {graph.OpGather, []string{"x", "ids"}},
	"take":      {graph.OpTake, []string{"x", "ids"}},
	"top_k":     {graph.OpTopK, []string{"x", "k"}},
	"mask_of":   {graph.OpMaskOf, []string{"ids", "n"}},
	"where":     {graph.OpWhere, []string{"mask", "a", "b"}},
	"sum":       {graph.OpSum, []string{"x", "axis"}},
	"softmax":   {graph.OpSoftmax, []string{"x", "axis"}},
	"rms_norm":  {graph.OpRMSNorm, []string{"x", "w", "eps", "groups?"}},
	"append":    {graph.OpAppend, []string{"state", "row"}},
	"min":       {graph.OpInvalid, []string{"a", "b"}},
	"max":       {graph.OpInvalid, []string{"a", "b"}},
	"sqrt":      {graph.OpInvalid, []string{"x"}},
}

// arguments puts a call's arguments in parameter order; one left out is nil.
// order lists the parameters that are given, as the source writes them.
func (c *compiler) arguments(e *syntax.CallExpr, params []string) (out []syntax.Expr, order []int, err error) {
	names := make([]string, len(params))
	for i, p := range params {
		names[i] = strings.TrimSuffix(p, "?")
	}
	signature := e.Callee + "(" + strings.Join(names, ", ") + ")"
	if len(e.Args) > len(params) {
		return nil, nil, c.errorf(e.Span, "%s takes %d arguments, got %d", signature, len(params), len(e.Args)+len(e.Named))
	}
	out = make([]syntax.Expr, len(params))
	for i := range e.Args {
		out[i] = e.Args[i]
		order = append(order, i)
	}
	for _, a := range e.Named {
		i := slices.Index(names, a.Name)
		if i < 0 {
			return nil, nil, c.errorf(a.Span, "%s has no argument %s", signature, a.Name)
		}
		if out[i] != nil {
			return nil, nil, c.errorf(a.Span, "%s: argument %s is given twice", signature, a.Name)
		}
		out[i] = a.Value
		order = append(order, i)
	}
	for i, p := range params {
		if out[i] == nil && !strings.HasSuffix(p, "?") {
			return nil, nil, c.errorf(e.Span, "%s: argument %s is missing", signature, names[i])
		}
	}
	return out, order, nil
}

func (c *compiler) call(sc *scope, e *syntax.CallExpr) (value, error) {
	if e.Intrinsic {
		return value{}, c.errorf(e.Span, "@%s is not supported; call a built-in operator or a block by name", e.Callee)
	}
	if block, ok := c.globals[e.Callee].(*syntax.BlockDecl); ok {
		return c.expand(sc, block, e)
	}
	b, ok := builtins[e.Callee]
	if !ok {
		return value{}, c.errorf(e.Span, "%q is not a block or a built-in operator", e.Callee)
	}
	exprs, order, err := c.arguments(e, b.params)
	if err != nil {
		return value{}, err
	}
	args := make([]value, len(exprs))
	for _, i := range order {
		if args[i], err = c.eval(sc, exprs[i]); err != nil {
			return value{}, err
		}
	}

	// Each helper reports against the argument it reads.
	name := func(i int) string { return "argument " + strings.TrimSuffix(b.params[i], "?") + " of " + e.Callee }
	node := func(i int, want graph.DType) (graph.NodeID, error) {
		return c.tensor(args[i], want, exprs[i].ExprSpan())
	}
	integer := func(i int) (int, error) {
		if args[i].kind != kindInt || int64(int(args[i].i)) != args[i].i {
			return 0, c.errorf(exprs[i].ExprSpan(), "%s must be a compile-time integer, got %s", name(i), args[i].describe())
		}
		return int(args[i].i), nil
	}
	integers := func(i int) ([]int, error) {
		if args[i].kind != kindList {
			return nil, c.errorf(exprs[i].ExprSpan(), "%s must be a list such as [2, 3], got %s", name(i), args[i].describe())
		}
		out := make([]int, len(args[i].list))
		for j, v := range args[i].list {
			if v.kind != kindInt || int64(int(v.i)) != v.i {
				return nil, c.errorf(exprs[i].ExprSpan(), "%s must hold integers, got %s", name(i), v.describe())
			}
			out[j] = int(v.i)
		}
		return out, nil
	}
	emit := func(attr graph.Attr, want graph.DType, operands ...int) (value, error) {
		in := make([]graph.NodeID, len(operands))
		for j, i := range operands {
			t := want
			// The second operand of gather and take, and the first of
			// mask_of, are ids.
			if (j == 1 && (b.op == graph.OpGather || b.op == graph.OpTake)) || b.op == graph.OpMaskOf {
				t = graph.I32
			}
			var err error
			if in[j], err = node(i, t); err != nil {
				return value{}, err
			}
		}
		return c.add(e.Span, b.op, attr, in...)
	}

	var attr graph.Attr
	switch e.Callee {
	case "min", "max":
		v, err := minMax(e.Callee, args[0], args[1])
		return v, c.at(e.Span, err)
	case "sqrt":
		v, err := squareRoot(args[0])
		return v, c.at(e.Span, err)
	case "exp", "sigmoid", "silu", "softplus", "relu", "square":
		return emit(attr, graph.F32, 0)
	case "clamp":
		return emit(attr, graph.F32, 0, 1, 2)
	case "matmul", "outer", "gather", "take":
		return emit(attr, graph.F32, 0, 1)
	case "reshape":
		if attr.Shape, err = integers(1); err != nil {
			return value{}, err
		}
		return emit(attr, graph.F32, 0)
	case "transpose":
		if attr.Axes, err = integers(1); err != nil {
			return value{}, err
		}
		return emit(attr, graph.F32, 0)
	case "concat":
		if attr.Axis, err = integer(2); err != nil {
			return value{}, err
		}
		return emit(attr, graph.F32, 0, 1)
	case "repeat":
		if attr.N, err = integer(1); err != nil {
			return value{}, err
		}
		if attr.Axis, err = integer(2); err != nil {
			return value{}, err
		}
		return emit(attr, graph.F32, 0)
	case "top_k":
		if attr.K, err = integer(1); err != nil {
			return value{}, err
		}
		return emit(attr, graph.F32, 0)
	case "mask_of":
		if attr.N, err = integer(1); err != nil {
			return value{}, err
		}
		return emit(attr, graph.I32, 0)
	case "sum", "softmax":
		if attr.Axis, err = integer(1); err != nil {
			return value{}, err
		}
		return emit(attr, graph.F32, 0)
	case "where":
		// A number takes the type of the other branch.
		want := graph.F32
		for _, v := range args[1:] {
			if v.kind == kindTensor && c.g.Nodes[v.node].Type.DType == graph.I32 {
				want = graph.I32
			}
		}
		return emit(attr, want, 0, 1, 2)
	case "rms_norm":
		if !args[2].number() {
			return value{}, c.errorf(exprs[2].ExprSpan(), "%s must be a compile-time number, got %s", name(2), args[2].describe())
		}
		if attr.Eps, err = toFloat32(args[2]); err != nil {
			return value{}, c.at(exprs[2].ExprSpan(), err)
		}
		attr.Groups = 1
		if exprs[3] != nil {
			if attr.Groups, err = integer(3); err != nil {
				return value{}, err
			}
		}
		return emit(attr, graph.F32, 0, 1)
	case "append":
		history, err := node(0, graph.F32)
		if err != nil {
			return value{}, err
		}
		if len(c.regions) > 0 {
			return value{}, c.errorf(e.Span, "cannot append to a state inside an expert sum")
		}
		if n := c.g.Nodes[history]; n.Op == graph.OpAppend {
			state := c.g.States[c.g.Nodes[n.In[0]].Attr.Index].Name
			return value{}, c.errorf(e.Span, "state %s was already appended to in this step", state)
		}
		return emit(attr, graph.F32, 0, 1)
	}
	return value{}, c.errorf(e.Span, "%s is not supported", e.Callee)
}

// expand lowers a block's body in place of the call.
func (c *compiler) expand(sc *scope, block *syntax.BlockDecl, e *syntax.CallExpr) (value, error) {
	if slices.Contains(c.calls, block.Name) {
		return value{}, c.errorf(e.Span, "blocks may not recurse: %s -> %s", strings.Join(c.calls, " -> "), block.Name)
	}
	params := make([]string, len(block.Params))
	for i, p := range block.Params {
		params[i] = p.Name
	}
	exprs, order, err := c.arguments(e, params)
	if err != nil {
		return value{}, err
	}
	args := make([]value, len(exprs))
	for _, i := range order {
		if args[i], err = c.eval(sc, exprs[i]); err != nil {
			return value{}, err
		}
	}

	c.calls = append(c.calls, block.Name)
	c.where = append(c.where, "block "+block.Name)
	defer func() {
		c.calls = c.calls[:len(c.calls)-1]
		c.where = c.where[:len(c.where)-1]
	}()
	inner := newScope(nil)
	for i, p := range block.Params {
		if err := c.unhidden(inner, p.Name, p.Span); err != nil {
			return value{}, err
		}
		t, err := c.declaredType(inner, p.Type, "argument "+p.Name)
		if err != nil {
			return value{}, err
		}
		v, err := c.coerce(args[i], t, exprs[i].ExprSpan(), "argument "+p.Name)
		if err != nil {
			return value{}, err
		}
		inner.declare(p.Name, v, false)
	}
	// Before the body, so that the result's shape sees only the parameters.
	result, err := c.declaredType(inner, block.Result, "the result")
	if err != nil {
		return value{}, err
	}
	out, err := c.body(inner, block.Body)
	if err != nil {
		return value{}, err
	}
	return c.coerce(out, result, block.Body[len(block.Body)-1].StmtSpan(), "the result")
}

// declaredType is a parameter or result type with its shape evaluated. int,
// float and bool without a shape are compile-time values; the rest are tensors.
type declaredType struct {
	static string // "int", "float" or "bool"; empty for a tensor
	tensor graph.Type
}

func (c *compiler) declaredType(sc *scope, t syntax.TypeRef, what string) (declaredType, error) {
	if len(t.Shape) == 0 && (t.Name == "int" || t.Name == "float" || t.Name == "bool") {
		return declaredType{static: t.Name}, nil
	}
	types := map[string]graph.DType{"f32": graph.F32, "tensor": graph.F32, "i32": graph.I32, "bool": graph.Bool}
	dtype, ok := types[t.Name]
	if !ok {
		return declaredType{}, c.errorf(t.Span, "%s: unsupported type %s", what, t.Name)
	}
	shape, err := c.shape(sc, t, 0, what)
	return declaredType{tensor: graph.Type{DType: dtype, Shape: shape}}, err
}

// coerce checks a value against a declared type.
func (c *compiler) coerce(v value, t declaredType, span syntax.Span, what string) (value, error) {
	if t.static != "" {
		switch {
		case t.static == "int" && v.kind == kindInt, t.static == "bool" && v.kind == kindBool:
			return v, nil
		case t.static == "float" && v.number():
			return value{kind: kindFloat, f: v.float()}, nil
		}
		return value{}, c.errorf(span, "%s must be a compile-time %s, got %s", what, t.static, v.describe())
	}
	node, err := c.tensor(v, t.tensor.DType, span)
	if err != nil {
		return value{}, err
	}
	if have := c.g.Nodes[node].Type; !have.Equal(t.tensor) {
		return value{}, c.errorf(span, "%s must be %v, got %v", what, t.tensor, have)
	}
	return value{kind: kindTensor, node: node}, nil
}
