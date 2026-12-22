package grapheval

import (
	"math"
	"slices"
	"testing"

	"m31labs.dev/eos/ir/graph"
	"m31labs.dev/eos/runtime/nemotronh"
)

// counter keeps a running sum in a cell state and a history of the sums, and
// looks the token up last, so a bad token fails after both writes are computed.
func counter(t *testing.T) *Program {
	b := newBuilder(t)
	cell := b.state(graph.F32, false, 1)
	hist := b.state(graph.F32, true, 3, 1)
	next := b.op(graph.OpAdd, b.read(cell), b.floats(shape{1}, 1))
	b.g.Writes = append(b.g.Writes, graph.Write{State: cell, Node: next})
	h := b.appendTo(hist, next)
	sum := b.add(graph.OpSum, graph.Attr{Axis: 0}, h)
	table := b.op(graph.OpGather, b.floats(shape{2}, 0, 100), b.op(graph.OpToken))
	return b.program(b.op(graph.OpAdd, sum, table))
}

func want(t *testing.T, p *Program, s *State, token int, out float32) {
	t.Helper()
	if got := step(t, p, s, token); !slices.Equal(got, []float32{out}) {
		t.Errorf("output %v, want %v", got, out)
	}
}

func TestFailedStepKeepsState(t *testing.T) {
	p := counter(t)
	s := p.NewState()
	want(t, p, s, 0, 1)
	stepError(t, p, s, 2, "gather")
	want(t, p, s, 0, 3)
}

func TestCloneAndReset(t *testing.T) {
	p := counter(t)
	s := p.NewState()
	want(t, p, s, 0, 1)
	c := s.Clone()
	want(t, p, s, 0, 3)
	want(t, p, s, 1, 106)
	want(t, p, c, 0, 3)
	s.Reset()
	want(t, p, s, 0, 1)
	want(t, p, c, 0, 6)
}

// Each state appends its own value after the clone. Three entries leave spare
// capacity, so a shared history would be overwritten.
func TestCloneHasItsOwnHistory(t *testing.T) {
	b := newBuilder(t)
	hist := b.state(graph.F32, true, 8, 1)
	table := b.floats(shape{5, 1}, 0, 1, 2, 30, 400)
	h := b.appendTo(hist, b.op(graph.OpGather, table, b.op(graph.OpToken)))
	p := b.program(b.add(graph.OpSum, graph.Attr{Axis: 0}, h))
	s := p.NewState()
	for range 3 {
		step(t, p, s, 1)
	}
	c := s.Clone()
	want(t, p, s, 2, 5)
	want(t, p, c, 3, 33)
	want(t, p, s, 0, 5)
	want(t, p, c, 0, 33)
}

func TestF16Param(t *testing.T) {
	values := []float32{0.1}
	b := newBuilder(t)
	b.w.values["w"] = values
	b.g.Params = []graph.Param{{Name: "w", Type: graph.Type{DType: graph.F16, Shape: dims(1)}}}
	p := b.program(b.add(graph.OpParam, graph.Attr{Index: 0}))
	want(t, p, p.NewState(), 0, 0.0999755859375) // prints as 0.09997559
	if values[0] != 0.1 {
		t.Errorf("New changed the source's slice to %v", values[0])
	}
}

func TestContextIsAnError(t *testing.T) {
	p := counter(t)
	s := p.NewState()
	for range 3 {
		step(t, p, s, 0)
	}
	stepError(t, p, s, 0, "append", "full at 3")
	stepError(t, p, s, 0, "full at 3")
}

func TestForeignState(t *testing.T) {
	p, q := counter(t), counter(t)
	stepError(t, p, q.NewState(), 0, "does not belong")
	stepError(t, p, nil, 0, "does not belong")
}

func TestF16Rounding(t *testing.T) {
	// A tie, a subnormal, an overflow and ordinary values.
	values := []float32{1 + 1.0/2048, 1e-7, 1e6, 0.1, -3.14159, 65519}
	round := make([]float32, len(values))
	for i, v := range values {
		round[i] = nemotronh.HalfToFloat32(nemotronh.Float32ToHalf(v))
	}
	b := newBuilder(t)
	hist := b.state(graph.F16, true, 4, len(values))
	cell := b.state(graph.F16, false, len(values))
	x := b.floats(shape{len(values)}, values...)
	b.g.Writes = append(b.g.Writes, graph.Write{State: cell, Node: x})
	h := b.appendTo(hist, x)
	before := b.read(cell)
	sameStep := b.add(graph.OpSum, graph.Attr{Axis: 0}, h)
	p := b.program(b.add(graph.OpConcat, graph.Attr{Axis: 0}, sameStep, before))
	s := p.NewState()

	first := step(t, p, s, 0)
	wantF(t, "same step", tensor{shape: shape{len(values)}, f: first[:len(values)]}, shape{len(values)}, round...)
	wantF(t, "history", s.slots[hist], shape{1, len(values)}, round...)
	wantF(t, "cell", s.slots[cell], shape{len(values)}, round...)
	second := step(t, p, s, 0)
	wantF(t, "cell read", tensor{shape: shape{len(values)}, f: second[len(values):]}, shape{len(values)}, round...)
	if x := p.g.Nodes[x].Attr.Const.Floats; !slices.Equal(x, values) {
		t.Errorf("rounding changed the constant: %v", x)
	}
	if !math.IsInf(float64(round[2]), 1) {
		t.Fatal("the test values should include an overflow")
	}
}

func TestIntegerCellState(t *testing.T) {
	b := newBuilder(t)
	last := b.state(graph.I32, false)
	table := b.floats(shape{3}, 10, 20, 30)
	prev := b.op(graph.OpGather, table, b.read(last))
	b.g.Writes = append(b.g.Writes, graph.Write{State: last, Node: b.op(graph.OpToken)})
	p := b.program(prev)
	s := p.NewState()
	want(t, p, s, 2, 10)
	want(t, p, s, 1, 30)
	want(t, p, s, 0, 20)
}
