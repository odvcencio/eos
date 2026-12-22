// Package grapheval runs a typed graph (ir/graph) on the CPU, one token at a
// time. It is a reference evaluator: clarity comes before speed. Its float32
// rounding follows the Go reference in runtime/nemotronh.
package grapheval

import (
	"errors"
	"fmt"
	"math"
	"slices"

	"m31labs.dev/eos/ir/graph"
	"m31labs.dev/eos/syntax"
)

// WeightSource supplies checkpoint tensors as row-major float32 values. The
// evaluator does not modify the slice Load returns, but the Program keeps it,
// so a source must not reuse or change it afterwards.
type WeightSource interface {
	Load(name string, shape []int) ([]float32, error)
}

// Program is a graph with its weights loaded. It does not change after New, so
// several goroutines may step it, each with its own State.
type Program struct {
	g        *graph.Graph
	params   []tensor
	inRegion []bool // nodes that only an expert sum evaluates
}

// New validates g and loads each of its parameters once. The caller must not
// change g afterwards.
func New(g *graph.Graph, w WeightSource) (*Program, error) {
	if g == nil || w == nil {
		return nil, errors.New("grapheval: need a graph and a weight source")
	}
	if err := g.Validate(); err != nil {
		return nil, fmt.Errorf("grapheval: %w", err)
	}
	p := &Program{g: g, params: make([]tensor, len(g.Params)), inRegion: make([]bool, len(g.Nodes))}
	for _, r := range g.Regions {
		for _, id := range r.Body {
			p.inRegion[id] = true
		}
	}

	pos := make([]syntax.Span, len(g.Params)) // where each parameter is first read
	for i := len(g.Nodes) - 1; i >= 0; i-- {
		if n := g.Nodes[i]; n.Op == graph.OpParam {
			pos[n.Attr.Index] = n.Pos
		}
	}
	loaded := map[string]tensor{}
	for i, param := range g.Params {
		shape := sizes(param.Type.Shape)
		t, ok := loaded[param.Name]
		if !ok {
			data, err := w.Load(param.Name, slices.Clone(shape))
			if err != nil {
				return nil, fmt.Errorf("grapheval: %d:%d: param %q: %w", pos[i].Line, pos[i].Column, param.Name, err)
			}
			t = tensor{shape: shape, f: data}
			loaded[param.Name] = t
		}
		if !slices.Equal(t.shape, shape) || len(t.f) != count(shape) {
			return nil, fmt.Errorf("grapheval: %d:%d: param %q: got %d values of shape %v, want shape %v",
				pos[i].Line, pos[i].Column, param.Name, len(t.f), t.shape, shape)
		}
		if param.Type.DType == graph.F16 {
			// The declared type holds whatever precision the checkpoint has.
			t = t.clone()
			roundF16(t.f)
		}
		p.params[i] = t
	}
	return p, nil
}

// Step runs the graph on one token and returns a copy of its output. The state
// changes only if the whole step succeeds.
func (p *Program) Step(s *State, token int) ([]float32, error) {
	if s == nil || s.p != p {
		return nil, errors.New("grapheval: the state does not belong to this program")
	}
	vals, err := p.run(s, token)
	if err != nil {
		return nil, err
	}
	out := slices.Clone(vals[p.g.Output].f)
	s.commit(vals)
	return out, nil
}

// frame holds what one step needs.
type frame struct {
	p     *Program
	s     *State
	token int32
	vals  []tensor // by NodeID
}

// run evaluates every node and leaves the state unchanged.
func (p *Program) run(s *State, token int) ([]tensor, error) {
	if token < math.MinInt32 || token > math.MaxInt32 {
		return nil, fmt.Errorf("grapheval: token %d does not fit in i32", token)
	}
	f := &frame{p: p, s: s, token: int32(token), vals: make([]tensor, len(p.g.Nodes))}
	for id := range p.g.Nodes {
		if !p.inRegion[id] {
			if err := f.eval(graph.NodeID(id)); err != nil {
				return nil, err
			}
		}
	}
	return f.vals, nil
}

func (f *frame) eval(id graph.NodeID) error {
	n := &f.p.g.Nodes[id]
	var (
		v   tensor
		err error
	)
	switch n.Op {
	case graph.OpConst:
		c := n.Attr.Const
		v = tensor{shape: c.Shape, f: c.Floats, i: c.Ints, b: c.Bools}
	case graph.OpParam:
		v = f.p.params[n.Attr.Index]
	case graph.OpState:
		v = f.s.slots[n.Attr.Index]
	case graph.OpToken:
		v = tensor{i: []int32{f.token}}
	case graph.OpRegionInput:
		return nil // expertSum has set it
	case graph.OpExpertSum:
		return f.expertSum(id) // errors from the body carry their own position
	default:
		v, err = f.apply(n)
	}
	if err != nil {
		return nodeError(n, err)
	}
	f.vals[id] = v
	return nil
}

func nodeError(n *graph.Node, err error) error {
	return fmt.Errorf("grapheval: %d:%d: %v: %w", n.Pos.Line, n.Pos.Column, n.Op, err)
}

// expertSum runs the region body once per expert, in list order, and adds the
// results. Nodes outside the region keep the values they already have.
func (f *frame) expertSum(id graph.NodeID) error {
	n := &f.p.g.Nodes[id]
	region := f.p.g.Regions[n.Attr.Index]
	ids, weights := f.vals[n.In[0]], f.vals[n.In[1]]
	if len(ids.i) != len(weights.f) {
		return nodeError(n, fmt.Errorf("%d ids and %d weights", len(ids.i), len(weights.f)))
	}
	shape := sizes(n.Type.Shape)
	sum := make([]float32, count(shape))
	for e, expert := range ids.i {
		f.vals[region.Inputs[0]] = tensor{i: []int32{expert}}
		f.vals[region.Inputs[1]] = tensor{f: []float32{weights.f[e]}}
		for _, m := range region.Body {
			if err := f.eval(m); err != nil {
				return err
			}
		}
		for j, x := range f.vals[region.Result].f {
			sum[j] += x
		}
	}
	f.vals[id] = tensor{shape: shape, f: sum}
	return nil
}
