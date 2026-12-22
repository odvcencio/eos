package model

// Lowering expands a model for one config and writes a typed graph. This file
// holds the entry point, the declarations and the statements; lower_expr.go
// holds expressions and lower_ops.go the built-in operators.

import (
	"errors"
	"fmt"
	"slices"
	"strings"

	"m31labs.dev/eos/ir/graph"
	"m31labs.dev/eos/syntax"
)

// Options holds what a config does not say.
type Options struct {
	// Context is the largest number of tokens an append state holds. A model
	// with an append state needs at least 1.
	Context int
}

// Limits keep a wrong config or source from running the compiler out of memory
// or time. Cascade-3 uses a few thousand of each.
const (
	maxSteps   = 1 << 22 // expressions and loop iterations
	maxNodes   = 1 << 20
	maxEntries = 1 << 16 // instances of one indexed declaration, and params
	maxRegions = 32      // nesting depth of expert sums
	maxRank    = 8       // axes of a tensor
	maxNesting = 1000    // expressions and loops inside one another
)

// Compile turns model source and its JSON config into one graph: a step of the
// model, from a token to logits. The graph passes Validate. On failure it
// returns no graph; lowering stops at its first error.
func Compile(src []byte, config []byte, opts Options) (g *graph.Graph, diags []syntax.Diagnostic) {
	defer func() {
		if p := recover(); p != nil {
			g, diags = nil, []syntax.Diagnostic{{
				Severity: syntax.SeverityError,
				Message:  fmt.Sprintf("internal compiler error: %v", p),
				Span:     syntax.Span{Line: 1, Column: 1},
			}}
		}
	}()
	file, diags := syntax.Parse("model", src)
	if len(diags) > 0 {
		return nil, diags
	}
	c := &compiler{
		g:       &graph.Graph{},
		context: opts.Context,
		globals: map[string]syntax.Decl{},
		consts:  map[string]*constant{},
		params:  map[string]*entity{},
		states:  map[string]*entity{},
		letters: map[string]bool{},
		config:  map[string]value{},
		tensors: map[string][]graph.Dim{},
	}
	diags, err := c.compile(file, config)
	var failed *compileError
	switch {
	case len(diags) > 0:
		return nil, diags
	case errors.As(err, &failed):
		return nil, []syntax.Diagnostic{{Severity: syntax.SeverityError, Message: failed.message, Span: failed.span}}
	case err != nil:
		return nil, []syntax.Diagnostic{{Severity: syntax.SeverityError, Message: err.Error(), Span: syntax.Span{Line: 1, Column: 1}}}
	}
	return c.g, nil
}

type compiler struct {
	g       *graph.Graph
	context int

	globals    map[string]syntax.Decl // const, param, state and block
	configName string
	config     map[string]value
	letters    map[string]bool // every letter name of every pattern
	consts     map[string]*constant
	params     map[string]*entity
	states     map[string]*entity

	declaring  bool                   // lowering a declaration, which cannot read params or states
	tensors    map[string][]graph.Dim // the shape of each checkpoint tensor named
	paramNodes []graph.NodeID         // by param index; -1 until read
	slots      []slot                 // by state index
	patterns   []patternUse

	level   []int     // by node: how many expert sums enclose it
	regions []*region // the expert sums being lowered, outermost first
	calls   []string  // the blocks being expanded
	where   []string  // the loops and blocks being expanded, for messages
	steps   int
	nesting int // expressions and loops inside one another
}

type constant struct {
	value      value
	done, busy bool
}

// entity is a declared param or state: one, or one per index.
type entity struct {
	indexed  bool
	variable string        // the index's name
	single   int           // graph index when not indexed
	entries  map[int64]int // graph index by index value
	lo, hi   int64
}

// patternUse records which letters of a config pattern the model has read.
type patternUse struct {
	field syntax.ConfigField
	read  []bool
}

// slot tracks one state through the step.
type slot struct {
	read, written graph.NodeID // -1 until then
}

type region struct {
	body []graph.NodeID
	deps uint64 // bit L: a node here uses a value of level L
}

type compileError struct {
	message string
	span    syntax.Span
}

func (e *compileError) Error() string { return e.message }

// enter counts one more level of nesting, so that the compiler's own recursion
// stays bounded. The caller leaves with c.nesting--.
func (c *compiler) enter(span syntax.Span) error {
	if c.nesting >= maxNesting {
		// Without errorf: the frames would make a message as long as the nesting.
		return &compileError{message: fmt.Sprintf("expressions, blocks and loops are nested more than %d deep", maxNesting), span: span}
	}
	c.nesting++
	return nil
}

// errorf reports a problem at span, inside the loops and blocks being expanded.
func (c *compiler) errorf(span syntax.Span, format string, args ...any) error {
	message := fmt.Sprintf(format, args...)
	if len(c.where) > 0 {
		message = strings.Join(c.where, ", ") + ": " + message
	}
	return &compileError{message: message, span: span}
}

// at gives an error without a position the one at span.
func (c *compiler) at(span syntax.Span, err error) error {
	var positioned *compileError
	if err == nil || errors.As(err, &positioned) {
		return err
	}
	return c.errorf(span, "%v", err)
}

func (c *compiler) charge(span syntax.Span) error {
	c.steps++
	if c.steps > maxSteps || len(c.g.Nodes) > maxNodes {
		return c.errorf(span, "the model is too large to expand; check its loop bounds and block calls")
	}
	return nil
}

func (c *compiler) compile(file *syntax.File, raw []byte) ([]syntax.Diagnostic, error) {
	pipeline, configDecl, err := c.collect(file)
	if err != nil {
		return nil, err
	}
	if configDecl != nil {
		values, diags := BindConfig(configDecl, raw)
		if len(diags) > 0 {
			return diags, nil
		}
		for _, field := range configDecl.Fields {
			var letters []string
			if field.Pattern != nil {
				for _, l := range field.Pattern.Letters {
					letters = append(letters, l.Name)
					c.letters[l.Name] = true
				}
			}
			v := configValue(values[field.Name], letters)
			if field.Pattern != nil {
				v.read = make([]bool, len(v.list))
				c.patterns = append(c.patterns, patternUse{field: field, read: v.read})
			}
			c.config[field.Name] = v
		}
	}
	c.declaring = true
	for _, decl := range file.Decls {
		switch d := decl.(type) {
		case *syntax.ParamDecl:
			err = c.declareParam(d)
		case *syntax.StateDecl:
			err = c.declareState(d)
		}
		if err != nil {
			return nil, err
		}
	}
	c.declaring = false
	return nil, c.lowerStep(pipeline)
}

// collect records the declarations by name and checks the shape of every body,
// including blocks that nothing calls.
func (c *compiler) collect(file *syntax.File) (*syntax.CallableDecl, *syntax.ConfigDecl, error) {
	var pipeline *syntax.CallableDecl
	var config *syntax.ConfigDecl
	seen := map[string]bool{}
	for _, decl := range file.Decls {
		var name string
		switch d := decl.(type) {
		case *syntax.ConfigDecl:
			if config != nil {
				return nil, nil, c.errorf(d.Span, "a model has one config declaration; %s is the second", d.Name)
			}
			config, name, c.configName = d, d.Name, d.Name
		case *syntax.ConstDecl:
			name, c.globals[d.Name] = d.Name, d
		case *syntax.ParamDecl:
			name, c.globals[d.Name] = d.Name, d
		case *syntax.StateDecl:
			name, c.globals[d.Name] = d.Name, d
		case *syntax.BlockDecl:
			name, c.globals[d.Name] = d.Name, d
			if _, ok := builtins[d.Name]; ok {
				return nil, nil, c.errorf(d.Span, "block %s has the name of a built-in operator", d.Name)
			}
			params := map[string]bool{}
			for _, p := range d.Params {
				if params[p.Name] {
					return nil, nil, c.errorf(p.Span, "block %s declares parameter %s twice", d.Name, p.Name)
				}
				params[p.Name] = true
			}
			if err := c.checkBody(d.Span, "block "+d.Name, d.Body, true); err != nil {
				return nil, nil, err
			}
		case *syntax.CallableDecl:
			if d.Kind != syntax.CallablePipeline || d.Name != "step" {
				return nil, nil, c.errorf(d.Span, "%s %s: the model compiler takes one pipeline named step, and no kernels", d.Kind, d.Name)
			}
			name, pipeline = d.Name, d
			if err := c.checkBody(d.Span, "pipeline step", d.Body, true); err != nil {
				return nil, nil, err
			}
		}
		if seen[name] {
			return nil, nil, c.errorf(decl.DeclSpan(), "%s is declared twice", name)
		}
		seen[name] = true
	}
	if pipeline == nil {
		return nil, nil, c.errorf(syntax.Span{Line: 1, Column: 1}, "the model has no pipeline named step")
	}
	return pipeline, config, nil
}

// checkBody rejects expression statements and misplaced returns. outer is true
// for the body of a block or pipeline, false for the body of a loop.
func (c *compiler) checkBody(span syntax.Span, owner string, body []syntax.Stmt, outer bool) error {
	returned := false
	for _, stmt := range body {
		if s, ok := stmt.(*syntax.ExprStmt); ok {
			return c.errorf(s.Span, "%s: the value of this expression is discarded, so it cannot be a statement; "+
				"note that name[i](x) reads as name[i] followed by (x)", owner)
		}
		if returned {
			return c.errorf(stmt.StmtSpan(), "%s: no statement may come after return", owner)
		}
		switch s := stmt.(type) {
		case *syntax.ReturnStmt:
			if !outer {
				return c.errorf(s.Span, "%s: return cannot be inside a loop", owner)
			}
			if s.Expr == nil {
				return c.errorf(s.Span, "%s: return takes one value", owner)
			}
			returned = true
		case *syntax.ForStmt:
			if err := c.checkBody(s.Span, owner, s.Body, false); err != nil {
				return err
			}
		}
	}
	if outer && !returned {
		return c.errorf(span, "%s does not end with return", owner)
	}
	return nil
}

// instances calls declare once, or once for each index that passes the filter.
// The scope it passes holds the index variable.
func (c *compiler) instances(name string, binding *syntax.IndexBinding, e *entity, declare func(*scope, *int64) (int, error)) error {
	if binding == nil {
		at, err := declare(newScope(nil), nil)
		e.single = at
		return err
	}
	e.indexed, e.variable, e.entries = true, binding.Var, map[int64]int{}
	var err error
	if e.lo, e.hi, err = c.bounds(newScope(nil), binding.Range); err != nil {
		return err
	}
	if e.lo < 0 || (e.hi > e.lo && e.hi-e.lo > maxEntries) {
		return c.errorf(binding.Span, "%s: the index range %d..%d must start at 0 or more and hold at most %d entries", name, e.lo, e.hi, maxEntries)
	}
	if err := c.unhidden(newScope(nil), binding.Var, binding.Span); err != nil {
		return err
	}
	for i := e.lo; i < e.hi; i++ {
		if err := c.charge(binding.Span); err != nil {
			return err
		}
		sc := newScope(nil)
		sc.declare(binding.Var, value{kind: kindInt, i: i}, false)
		c.where = append(c.where, fmt.Sprintf("%s, %s = %d", name, binding.Var, i))
		keep := true
		if binding.Filter != nil {
			keep, err = c.condition(sc, binding.Filter)
		}
		if err == nil && keep {
			e.entries[i], err = declare(sc, &i)
		}
		c.where = c.where[:len(c.where)-1]
		if err != nil {
			return err
		}
	}
	return nil
}

func (c *compiler) declareParam(d *syntax.ParamDecl) error {
	var dtype graph.DType
	switch d.Type.Name {
	case "tensor", "f32":
		dtype = graph.F32
	case "f16":
		dtype = graph.F16
	default:
		return c.errorf(d.Type.Span, "param %s: a param is tensor, f32 or f16, not %s", d.Name, d.Type.Name)
	}
	if d.HasLoRA || d.QuantScheme != "" {
		return c.errorf(d.Span, "param %s: @lora and @quant are not supported; the checkpoint decides the storage format", d.Name)
	}
	variable := ""
	if d.Index != nil {
		variable = d.Index.Var
	}
	e := &entity{}
	c.params[d.Name] = e
	return c.instances("param "+d.Name, d.Index, e, func(sc *scope, index *int64) (int, error) {
		shape, err := c.shape(sc, d.Type, 1, "param "+d.Name)
		if err != nil {
			return 0, err
		}
		name, err := c.tensorName(d, variable, index, shape)
		if err != nil {
			return 0, err
		}
		if len(c.g.Params) >= maxEntries {
			return 0, c.errorf(d.Span, "param %s: the model has more than %d params", d.Name, maxEntries)
		}
		c.g.Params = append(c.g.Params, graph.Param{Name: name, Type: graph.Type{DType: dtype, Shape: shape}})
		c.paramNodes = append(c.paramNodes, -1)
		return len(c.g.Params) - 1, nil
	})
}

// tensorName fills "{i}" in a checkpoint name. An indexed param must use it,
// or every instance would silently share one tensor.
func (c *compiler) tensorName(d *syntax.ParamDecl, variable string, index *int64, shape []graph.Dim) (string, error) {
	name := d.Binding
	rest := name
	if index != nil {
		placeholder := "{" + variable + "}"
		if !strings.Contains(name, placeholder) {
			return "", c.errorf(d.Span, "param %s: the weight name %q must contain %s, so that each index has its own tensor", d.Name, d.Binding, placeholder)
		}
		rest = strings.ReplaceAll(name, placeholder, "")
		name = strings.ReplaceAll(name, placeholder, fmt.Sprint(*index))
	}
	if at := strings.IndexAny(rest, "{}"); at >= 0 {
		return "", c.errorf(d.Span, "param %s: the weight name %q has a placeholder %q that is not the index variable", d.Name, d.Binding, rest[at:])
	}
	if name == "" {
		return "", c.errorf(d.Span, "param %s: the weight name is empty", d.Name)
	}
	// Two params may name one tensor, as tied weights do, but must agree.
	if other, ok := c.tensors[name]; ok && !slices.Equal(other, shape) {
		return "", c.errorf(d.Span, "param %s: tensor %q is already declared as %v, and here as %v",
			d.Name, name, graph.Type{DType: graph.F32, Shape: other}, graph.Type{DType: graph.F32, Shape: shape})
	}
	c.tensors[name] = shape
	return name, nil
}

func (c *compiler) declareState(d *syntax.StateDecl) error {
	var dtype graph.DType
	switch d.Type.Name {
	case "f32":
		dtype = graph.F32
	case "f16":
		dtype = graph.F16
	default:
		return c.errorf(d.Type.Span, "state %s: a state stores f32 or f16, not %s", d.Name, d.Type.Name)
	}
	isAppend := d.Mode == syntax.StateAppend
	if isAppend && c.context < 1 {
		return c.errorf(d.Span, "state %s grows with the context, so Options.Context must be at least 1, not %d", d.Name, c.context)
	}
	e := &entity{}
	c.states[d.Name] = e
	return c.instances("state "+d.Name, d.Index, e, func(sc *scope, index *int64) (int, error) {
		shape, err := c.shape(sc, d.Type, 1, "state "+d.Name)
		if err != nil {
			return 0, err
		}
		if isAppend {
			if len(shape) >= maxRank {
				return 0, c.errorf(d.Span, "state %s: with its context axis it has %d axes; a tensor has at most %d", d.Name, len(shape)+1, maxRank)
			}
			shape = append([]graph.Dim{{Size: c.context, Bounded: true}}, shape...)
		}
		name := d.Name
		if index != nil {
			name = fmt.Sprintf("%s[%d]", name, *index)
		}
		t := graph.Type{DType: dtype, Shape: shape}
		if !countable(shape) {
			return 0, c.errorf(d.Span, "state %s: %v has too many elements", name, t)
		}
		c.g.States = append(c.g.States, graph.StateDecl{Name: name, Append: isAppend, Type: t})
		c.slots = append(c.slots, slot{read: -1, written: -1})
		return len(c.g.States) - 1, nil
	})
}

func countable(shape []graph.Dim) bool {
	n := int64(1)
	for _, d := range shape {
		if d.Size > 0 && n > (1<<62)/int64(d.Size) {
			return false
		}
		n *= int64(max(d.Size, 1))
	}
	return true
}

// visible reports whether name already means something in sc.
func (c *compiler) visible(sc *scope, name string) bool {
	_, global := c.globals[name]
	return sc.lookup(name) != nil || global || name == c.configName || c.letters[name]
}

// unhidden rejects a new name that would hide a visible one. A typo there
// would silently drop an update.
func (c *compiler) unhidden(sc *scope, name string, span syntax.Span) error {
	if c.visible(sc, name) {
		return c.errorf(span, "%s would hide an earlier %s; choose another name, or assign to a var without let", name, name)
	}
	return nil
}

// dimExpr gives the expression of a dimension, which the parser leaves out for
// a bare name or number.
func dimExpr(d syntax.DimExpr) syntax.Expr {
	switch {
	case d.Expr != nil:
		return d.Expr
	case d.Text != "" && d.Text[0] >= '0' && d.Text[0] <= '9':
		return &syntax.NumberExpr{Text: d.Text, Span: d.Span}
	}
	return &syntax.IdentExpr{Name: d.Text, Span: d.Span}
}

// shape evaluates the dimensions of a type. least is the smallest size allowed.
func (c *compiler) shape(sc *scope, t syntax.TypeRef, least int64, what string) ([]graph.Dim, error) {
	if len(t.Shape) > maxRank {
		return nil, c.errorf(t.Span, "%s has %d axes; a tensor has at most %d", what, len(t.Shape), maxRank)
	}
	shape := make([]graph.Dim, len(t.Shape))
	for i, d := range t.Shape {
		n, err := c.integer(sc, dimExpr(d), what+": dimension "+d.Text)
		if err != nil {
			return nil, err
		}
		if n < least || int64(int(n)) != n {
			return nil, c.errorf(d.Span, "%s: dimension %s is %d; it must be at least %d", what, d.Text, n, least)
		}
		shape[i] = graph.Dim{Size: int(n)}
	}
	if !countable(shape) {
		return nil, c.errorf(t.Span, "%s has too many elements", what)
	}
	return shape, nil
}

func (c *compiler) lowerStep(d *syntax.CallableDecl) error {
	if len(d.Params) != 1 || d.Params[0].Type.Name != "i32" || len(d.Params[0].Type.Shape) != 0 {
		return c.errorf(d.Span, "pipeline step takes one parameter, the token, of type i32")
	}
	if len(d.Results) > 0 || d.Result.Name != "f32" {
		return c.errorf(d.Span, "pipeline step returns one f32 tensor, the logits")
	}
	sc := newScope(nil)
	token, err := c.add(d.Params[0].Span, graph.OpToken, graph.Attr{})
	if err != nil {
		return err
	}
	if err := c.unhidden(sc, d.Params[0].Name, d.Params[0].Span); err != nil {
		return err
	}
	sc.declare(d.Params[0].Name, token, false)
	out, err := c.body(sc, d.Body)
	if err != nil {
		return err
	}
	span := d.Body[len(d.Body)-1].StmtSpan()
	result, err := c.declaredType(newScope(nil), d.Result, "the result of step")
	if err != nil {
		return err
	}
	if out, err = c.coerce(out, result, span, "the result of step"); err != nil {
		return err
	}
	if out.kind != kindTensor {
		return c.errorf(span, "step must return a tensor, not %s", out.describe())
	}
	c.g.Output = out.node

	stored := map[graph.NodeID]bool{}
	for _, w := range c.g.Writes {
		stored[w.Node] = true
	}
	for i, n := range c.g.Nodes {
		if n.Op == graph.OpAppend && !stored[graph.NodeID(i)] {
			name := c.g.States[c.g.Nodes[n.In[0]].Attr.Index].Name
			return c.errorf(n.Pos, "the result of append(%s, ...) is never assigned back to %s", name, name)
		}
	}
	for i, s := range c.slots {
		if s.read >= 0 && s.written < 0 {
			return c.errorf(c.g.Nodes[s.read].Pos, "state %s is read but never written, so it would stay zero", c.g.States[i].Name)
		}
	}
	// A config that says more layers than the model builds is wrong.
	for _, p := range c.patterns {
		n := 0
		for _, read := range p.read {
			if read {
				n++
			}
		}
		if n > 0 && n < len(p.read) {
			return c.errorf(p.field.Span, "config field %s: the pattern has %d letters, but the model reads only %d of them; "+
				"check the layer count against the pattern", p.field.Name, len(p.read), n)
		}
	}
	if err := c.g.Validate(); err != nil {
		return c.errorf(d.Span, "invalid graph: %v", err)
	}
	return nil
}

// body runs the statements of a block, pipeline or loop, and returns the value
// of its return statement. checkBody has placed the returns.
func (c *compiler) body(sc *scope, stmts []syntax.Stmt) (value, error) {
	for _, stmt := range stmts {
		if err := c.charge(stmt.StmtSpan()); err != nil {
			return value{}, err
		}
		var err error
		switch s := stmt.(type) {
		case *syntax.LetStmt:
			err = c.define(sc, s.Name, s.Expr, false, s.Span)
		case *syntax.VarStmt:
			err = c.define(sc, s.Name, s.Expr, true, s.Span)
		case *syntax.AssignStmt:
			err = c.assign(sc, s)
		case *syntax.ForStmt:
			err = c.loop(sc, s)
		case *syntax.ReturnStmt:
			return c.eval(sc, s.Expr)
		default:
			err = c.errorf(stmt.StmtSpan(), "this statement is not supported")
		}
		if err != nil {
			return value{}, err
		}
	}
	return value{}, nil
}

func (c *compiler) define(sc *scope, name string, expr syntax.Expr, mutable bool, span syntax.Span) error {
	if _, ok := sc.vars[name]; ok {
		return c.errorf(span, "%s is already declared in this scope; use var and assign to change it", name)
	}
	if err := c.unhidden(sc, name, span); err != nil {
		return err
	}
	v, err := c.eval(sc, expr)
	if err != nil {
		return err
	}
	sc.declare(name, v, mutable)
	return nil
}

func (c *compiler) assign(sc *scope, s *syntax.AssignStmt) error {
	var name string
	var index syntax.Expr
	switch target := s.Target.(type) {
	case *syntax.IdentExpr:
		name = target.Name
	case *syntax.IndexExpr:
		ident, ok := target.X.(*syntax.IdentExpr)
		if !ok || len(target.Indices) != 1 {
			return c.errorf(s.Span, "can only assign to a var or a state")
		}
		name, index = ident.Name, target.Indices[0]
	}
	if local := sc.lookup(name); local != nil {
		if index != nil {
			return c.errorf(s.Span, "cannot assign to an element of %s; only a whole var or a state entry", name)
		}
		if !local.mutable {
			return c.errorf(s.Span, "cannot assign to %s; declare it with var to rebind it", name)
		}
		v, err := c.eval(sc, s.Value)
		if err != nil {
			return err
		}
		local.value = v
		return nil
	}
	switch c.globals[name].(type) {
	case *syntax.StateDecl:
	case *syntax.ParamDecl:
		return c.errorf(s.Span, "cannot assign to %s: it is a parameter", name)
	case nil:
		return c.errorf(s.Span, "%q is not declared; introduce it with let or var", name)
	default:
		return c.errorf(s.Span, "cannot assign to %s", name)
	}
	state, err := c.entry(sc, c.states[name], name, index, s.Span)
	if err != nil {
		return err
	}
	v, err := c.eval(sc, s.Value)
	if err != nil {
		return err
	}
	return c.write(state, v, s.Span)
}

func (c *compiler) loop(sc *scope, s *syntax.ForStmt) error {
	lo, hi, err := c.bounds(sc, s.Range)
	if err != nil {
		return err
	}
	if err := c.unhidden(sc, s.Var, s.Span); err != nil {
		return err
	}
	if err := c.enter(s.Span); err != nil {
		return err
	}
	defer func() { c.nesting-- }()
	for i := lo; i < hi; i++ {
		if err := c.charge(s.Span); err != nil {
			return err
		}
		inner := newScope(sc)
		inner.declare(s.Var, value{kind: kindInt, i: i}, false)
		c.where = append(c.where, fmt.Sprintf("%s = %d", s.Var, i))
		_, err := c.body(inner, s.Body)
		c.where = c.where[:len(c.where)-1]
		if err != nil {
			return err
		}
	}
	return nil
}

func (c *compiler) bounds(sc *scope, r syntax.Range) (lo, hi int64, err error) {
	if lo, err = c.integer(sc, r.Start, "the start of the range"); err == nil {
		hi, err = c.integer(sc, r.End, "the end of the range")
	}
	return lo, hi, err
}

// entry finds the graph index of a param or state from its name and index.
func (c *compiler) entry(sc *scope, e *entity, name string, index syntax.Expr, span syntax.Span) (int, error) {
	if !e.indexed {
		if index != nil {
			return 0, c.errorf(span, "%s is not indexed", name)
		}
		return e.single, nil
	}
	if index == nil {
		return 0, c.errorf(span, "%s has one entry per index; write %s[i] with an index", name, name)
	}
	i, err := c.integer(sc, index, "the index of "+name)
	if err != nil {
		return 0, err
	}
	at, ok := e.entries[i]
	switch {
	case ok:
		return at, nil
	case i < e.lo || i >= e.hi:
		return 0, c.errorf(span, "%s has no entry for %s = %d: its range is %d..%d", name, e.variable, i, e.lo, e.hi)
	}
	return 0, c.errorf(span, "%s has no entry for %s = %d: its filter excludes it", name, e.variable, i)
}

// read gives a state's value: what this step has written, or the old value.
func (c *compiler) read(state int, span syntax.Span) (value, error) {
	s, decl := &c.slots[state], c.g.States[state]
	if s.written >= 0 {
		if !decl.Append && decl.Type.DType == graph.F16 {
			return value{}, c.errorf(span, "state %s is stored as f16 and was written in this step; "+
				"a read here would see the value before it is rounded, so read it before the write", decl.Name)
		}
		return value{kind: kindTensor, node: s.written}, nil
	}
	if s.read < 0 {
		v, err := c.add(span, graph.OpState, graph.Attr{Index: state})
		if err != nil {
			return value{}, err
		}
		s.read = v.node
	}
	return value{kind: kindTensor, node: s.read}, nil
}

func (c *compiler) write(state int, v value, span syntax.Span) error {
	s, decl := &c.slots[state], c.g.States[state]
	if len(c.regions) > 0 {
		return c.errorf(span, "cannot write state %s inside an expert sum", decl.Name)
	}
	if s.written >= 0 {
		return c.errorf(span, "state %s is written twice in one step", decl.Name)
	}
	node, err := c.tensor(v, graph.F32, span)
	if err != nil {
		return err
	}
	n := c.g.Nodes[node]
	own := n.Op == graph.OpAppend && c.g.Nodes[n.In[0]].Attr.Index == state
	if (decl.Append || n.Op == graph.OpAppend) && !own {
		if decl.Append {
			return c.errorf(span, "state %s grows by one row a step: assign it append(%s, row)", decl.Name, decl.Name)
		}
		return c.errorf(span, "state %s cannot take the result of an append to another state", decl.Name)
	}
	if want := (graph.Type{DType: graph.F32, Shape: decl.Type.Shape}); !n.Type.Equal(want) {
		return c.errorf(span, "state %s holds %v, so it cannot store %v", decl.Name, decl.Type, n.Type)
	}
	s.written = node
	c.g.Writes = append(c.g.Writes, graph.Write{State: state, Node: node})
	return nil
}
