package grapheval

import (
	"fmt"
	"math"
	"math/rand"
	"slices"
	"strings"
	"testing"

	"m31labs.dev/eos/ir/graph"
	"m31labs.dev/eos/syntax"
)

type source struct {
	values map[string][]float32
	loads  map[string]int
}

func (s *source) Load(name string, shape []int) ([]float32, error) {
	s.loads[name]++
	v, ok := s.values[name]
	if !ok {
		return nil, fmt.Errorf("no tensor %q", name)
	}
	return v, nil
}

// builder makes graphs by hand. Each node is on its own source line.
type builder struct {
	t *testing.T
	g graph.Graph
	w source
}

func newBuilder(t *testing.T) *builder {
	return &builder{t: t, w: source{values: map[string][]float32{}, loads: map[string]int{}}}
}

func (b *builder) add(op graph.Op, attr graph.Attr, in ...graph.NodeID) graph.NodeID {
	b.t.Helper()
	id, err := b.g.Add(op, attr, syntax.Span{Line: len(b.g.Nodes) + 1, Column: 3}, in...)
	if err != nil {
		b.t.Fatal(err)
	}
	return id
}

func (b *builder) op(op graph.Op, in ...graph.NodeID) graph.NodeID {
	b.t.Helper()
	return b.add(op, graph.Attr{}, in...)
}

func (b *builder) floats(shape []int, v ...float32) graph.NodeID {
	b.t.Helper()
	return b.add(graph.OpConst, graph.Attr{Const: &graph.Const{DType: graph.F32, Shape: shape, Floats: v}})
}

func (b *builder) ints(shape []int, v ...int32) graph.NodeID {
	b.t.Helper()
	return b.add(graph.OpConst, graph.Attr{Const: &graph.Const{DType: graph.I32, Shape: shape, Ints: v}})
}

func dims(shape ...int) []graph.Dim {
	out := make([]graph.Dim, len(shape))
	for i, n := range shape {
		out[i] = graph.Dim{Size: n}
	}
	return out
}

func (b *builder) param(name string, v []float32, shape ...int) graph.NodeID {
	b.t.Helper()
	b.w.values[name] = v
	b.g.Params = append(b.g.Params, graph.Param{Name: name, Type: graph.Type{DType: graph.F32, Shape: dims(shape...)}})
	return b.add(graph.OpParam, graph.Attr{Index: len(b.g.Params) - 1})
}

// state declares a state and returns its index. An append state has the bounded
// axis first: shape[0] is its maximum length.
func (b *builder) state(dtype graph.DType, isAppend bool, shape ...int) int {
	d := dims(shape...)
	if isAppend {
		d[0].Bounded = true
	}
	b.g.States = append(b.g.States, graph.StateDecl{Name: fmt.Sprint("s", len(b.g.States)), Append: isAppend, Type: graph.Type{DType: dtype, Shape: d}})
	return len(b.g.States) - 1
}

func (b *builder) read(state int) graph.NodeID {
	b.t.Helper()
	return b.add(graph.OpState, graph.Attr{Index: state})
}

// appendTo appends row to the state and writes it back.
func (b *builder) appendTo(state int, row graph.NodeID) graph.NodeID {
	b.t.Helper()
	h := b.op(graph.OpAppend, b.read(state), row)
	b.g.Writes = append(b.g.Writes, graph.Write{State: state, Node: h})
	return h
}

// program builds the graph. A negative output means "none that matters".
func (b *builder) program(output graph.NodeID) *Program {
	b.t.Helper()
	if output < 0 {
		output = b.floats(nil, 0)
	}
	b.g.Output = output
	p, err := New(&b.g, &b.w)
	if err != nil {
		b.t.Fatal(err)
	}
	return p
}

// run evaluates one step of a new state and returns every node's value.
func (b *builder) run() []tensor {
	b.t.Helper()
	p := b.program(-1)
	vals, err := p.run(p.NewState(), 0)
	if err != nil {
		b.t.Fatal(err)
	}
	return vals
}

func step(t *testing.T, p *Program, s *State, token int) []float32 {
	t.Helper()
	out, err := p.Step(s, token)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func stepError(t *testing.T, p *Program, s *State, token int, substrings ...string) {
	t.Helper()
	_, err := p.Step(s, token)
	if err == nil {
		t.Fatalf("token %d: want an error", token)
	}
	for _, sub := range substrings {
		if !strings.Contains(err.Error(), sub) {
			t.Errorf("error %q does not contain %q", err, sub)
		}
	}
}

func wantF(t *testing.T, what string, got tensor, shape []int, want ...float32) {
	t.Helper()
	same := func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }
	if !slices.Equal(got.shape, shape) || !slices.EqualFunc(got.f, want, same) {
		t.Errorf("%s = %v %v, want %v %v", what, got.shape, got.f, shape, want)
	}
}

func wantI(t *testing.T, what string, got tensor, shape []int, want ...int32) {
	t.Helper()
	if !slices.Equal(got.shape, shape) || !slices.Equal(got.i, want) {
		t.Errorf("%s = %v %v, want %v %v", what, got.shape, got.i, shape, want)
	}
}

func random(rng *rand.Rand, n int, scale float32) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(rng.NormFloat64()) * scale
	}
	return v
}

type shape = []int
