package graph

import (
	"strings"
	"testing"

	"m31labs.dev/eos/syntax"
)

// sample is a small graph that uses every kind of source node, both kinds of
// state and an expert sum whose body reads a value computed outside it.
type sample struct {
	g                                             *Graph
	token, emb, x, hist, next, cell, ids, weights NodeID
	id, weight, row, body, total, out             NodeID
}

func newSample(t *testing.T) *sample {
	t.Helper()
	s := &sample{g: &Graph{
		Params: []Param{{Name: "embed", Type: f32(7, 4)}, {Name: "fc", Type: f16(3, 4)}},
		States: []StateDecl{
			{Name: "kv", Append: true, Type: f16(-8, 4)},
			{Name: "ssm", Type: f32(4)},
		},
	}}
	add := func(op Op, attr Attr, in ...NodeID) NodeID {
		t.Helper()
		id, err := s.g.Add(op, attr, syntax.Span{Line: len(s.g.Nodes) + 1, Column: 1}, in...)
		if err != nil {
			t.Fatal(err)
		}
		return id
	}
	s.token = add(OpToken, Attr{})
	s.emb = add(OpParam, Attr{Index: 0})
	s.x = add(OpGather, Attr{}, s.emb, s.token)
	s.hist = add(OpState, Attr{Index: 0})
	s.next = add(OpAppend, Attr{}, s.hist, s.x)
	s.cell = add(OpState, Attr{Index: 1})
	s.ids = add(OpTopK, Attr{K: 2}, s.x)
	s.weights = add(OpTake, Attr{}, s.x, s.ids)
	start := len(s.g.Nodes)
	s.id = add(OpRegionInput, Attr{Index: 0})
	s.weight = add(OpRegionInput, Attr{Index: 1})
	fc := add(OpParam, Attr{Index: 1})
	s.row = add(OpGather, Attr{}, fc, s.id)
	scaled := add(OpMul, Attr{}, s.weight, s.row)
	s.body = add(OpAdd, Attr{}, scaled, s.cell) // s.cell is outside the region
	region := Region{Inputs: []NodeID{s.id, s.weight}, Result: s.body}
	for i := start; i < len(s.g.Nodes); i++ {
		region.Body = append(region.Body, NodeID(i))
	}
	s.g.Regions = []Region{region}
	s.total = add(OpExpertSum, Attr{Index: 0}, s.ids, s.weights)
	s.out = add(OpSum, Attr{Axis: 0}, s.next)
	s.out = add(OpAdd, Attr{}, s.out, s.total)
	s.g.Writes = []Write{{State: 0, Node: s.next}, {State: 1, Node: s.total}}
	s.g.Output = s.out
	return s
}

func TestAddSetsReadTypes(t *testing.T) {
	s := newSample(t)
	for _, c := range []struct {
		id   NodeID
		want Type
	}{
		{s.hist, f32(-8, 4)}, {s.next, f32(-8, 4)}, {s.row, f32(4)}, {s.total, f32(4)}, {s.out, f32(4)},
	} {
		if got := s.g.Nodes[c.id].Type; !got.Equal(c.want) {
			t.Errorf("node %d type = %v, want %v", c.id, got, c.want)
		}
	}
	if got := s.g.States[0].Type.DType; got != F16 {
		t.Errorf("state storage type = %v, want f16", got)
	}
	if err := s.g.Validate(); err != nil {
		t.Fatal(err)
	}
}

func TestAddRejects(t *testing.T) {
	s := newSample(t)
	n := len(s.g.Nodes)
	for name, c := range map[string]struct {
		op   Op
		attr Attr
		in   []NodeID
		want string
	}{
		"later node":    {OpExp, Attr{}, []NodeID{NodeID(n)}, "earlier"},
		"negative node": {OpExp, Attr{}, []NodeID{-1}, "earlier"},
		"param index":   {OpParam, Attr{Index: 9}, nil, "parameter 9"},
		"state index":   {OpState, Attr{Index: -1}, nil, "state -1"},
		"region index":  {OpExpertSum, Attr{Index: 3}, []NodeID{s.ids, s.weights}, "region 3"},
		"shapes":        {OpAdd, Attr{}, []NodeID{s.x, s.ids}, "i32[2]"},
	} {
		_, err := s.g.Add(c.op, c.attr, syntax.Span{Line: 40, Column: 2}, c.in...)
		if err == nil || !strings.Contains(err.Error(), c.want) || !strings.Contains(err.Error(), "40:2") {
			t.Errorf("%s: error = %v, want %q at 40:2", name, err, c.want)
		}
	}
	if len(s.g.Nodes) != n {
		t.Errorf("failed Add appended a node")
	}
}

func TestValidateRejects(t *testing.T) {
	for _, c := range []struct {
		name  string
		wreck func(s *sample)
		want  string
	}{
		// Inputs refer to earlier nodes.
		{"input is itself", func(s *sample) { s.g.Nodes[s.x].In[1] = s.x }, "earlier"},
		{"input is later", func(s *sample) { s.g.Nodes[s.x].In[1] = s.out }, "earlier"},
		{"input is negative", func(s *sample) { s.g.Nodes[s.x].In[1] = -1 }, "earlier"},

		// Operand types fit each operator.
		{"operand shapes", func(s *sample) { s.g.Nodes[s.out].In[1] = s.ids }, "add(f32[4], i32[2])"},
		{"recorded type", func(s *sample) { s.g.Nodes[s.x].Type = f32(5) }, "f32[5]"},
		{"unknown operator", func(s *sample) { s.g.Nodes[s.x].Op = OpInvalid }, "unknown operator"},
		{"append not to a state read", func(s *sample) { s.g.Nodes[s.next].In[0] = s.emb; s.g.Nodes[s.next].Type = f32(7, 4) }, "append"},
		{"param dtype", func(s *sample) { s.g.Params[0].Type = i32(7, 4) }, "embed"},
		{"bounded param", func(s *sample) { s.g.Params[0].Type = f32(-7, 4) }, "embed"},
		{"append state without bound", func(s *sample) { s.g.States[0].Type = f16(8, 4) }, "kv"},
		{"cell state with bound", func(s *sample) { s.g.States[1].Type = f32(-4) }, "ssm"},
		{"duplicate state name", func(s *sample) { s.g.States[1].Name = "kv" }, "kv"},
		{"empty param axis", func(s *sample) { s.g.Params[0].Type = f32(0, 4) }, "embed"},
		{"empty cell state axis", func(s *sample) { s.g.States[1].Type = f32(0) }, "ssm"},
		{"param element overflow", func(s *sample) { s.g.Params[0].Type = f32(1<<32, 1<<32) }, "embed"},
		{"cell element overflow", func(s *sample) { s.g.States[1].Type = f32(1<<32, 1<<32) }, "ssm"},
		{"append element overflow", func(s *sample) { s.g.States[0].Type = f16(-(1 << 32), 1<<32) }, "kv"},
		{"output out of range", func(s *sample) { s.g.Output = 99 }, "output"},
		{"output type", func(s *sample) { s.g.Output = s.ids }, "output"},

		// Each state is written at most once per step.
		{"written twice", func(s *sample) { s.g.Writes = append(s.g.Writes, Write{State: 1, Node: s.total}) }, "written twice"},
		{"write state index", func(s *sample) { s.g.Writes[1].State = 2 }, "state 2"},
		{"write node index", func(s *sample) { s.g.Writes[1].Node = 99 }, "node 99"},
		{"write shape", func(s *sample) { s.g.Writes[1].Node = s.ids }, "i32[2]"},
		{"append written elsewhere", func(s *sample) { s.g.Writes[0] = Write{State: 1, Node: s.next} }, "ssm"},
		{"append state written without append", func(s *sample) { s.g.Writes[0].Node = s.hist }, "kv"},
		{"append never written", func(s *sample) { s.g.Writes = s.g.Writes[1:] }, "never written"},

		// Region inputs are declared.
		{"undeclared region input", func(s *sample) { s.g.Regions[0].Inputs = s.g.Regions[0].Inputs[:1] }, "2 inputs"},
		{"inputs swapped", func(s *sample) { s.g.Regions[0].Inputs = []NodeID{s.weight, s.id} }, "input 0"},
		{"input not a region input", func(s *sample) { s.g.Regions[0].Inputs[0] = s.row }, "input 0"},
		{"input outside body", func(s *sample) { s.g.Regions[0].Body = s.g.Regions[0].Body[1:] }, "region input"},
		{"region input used outside", func(s *sample) { s.g.Nodes[s.out].In[1] = s.row }, "inside region 0"},
		{"region value written", func(s *sample) { s.g.Writes[1].Node = s.body }, "inside region 0"},
		{"region value output", func(s *sample) { s.g.Output = s.body }, "inside region 0"},
		{"body out of order", func(s *sample) { b := s.g.Regions[0].Body; b[2], b[3] = b[3], b[2] }, "order"},
		{"body after sum", func(s *sample) { s.g.Regions[0].Body = append(s.g.Regions[0].Body, s.out) }, "before"},
		{"body out of range", func(s *sample) { s.g.Regions[0].Body = append(s.g.Regions[0].Body, 99) }, "node 99"},
		{"result out of range", func(s *sample) { s.g.Regions[0].Result = 99 }, "node 99"},
		{"result shape", func(s *sample) { s.g.Regions[0].Result = s.weight }, "f32[]"},
		{"unused region", func(s *sample) { s.g.Regions = append(s.g.Regions, s.g.Regions[0]) }, "region"},
	} {
		s := newSample(t)
		c.wreck(s)
		err := s.g.Validate()
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: error = %v, want it to contain %q", c.name, err, c.want)
		}
	}
}

// A region may contain another expert sum, whose body sees the outer region.
func TestValidateNestedRegions(t *testing.T) {
	g := &Graph{}
	add := func(op Op, attr Attr, in ...NodeID) NodeID {
		t.Helper()
		id, err := g.Add(op, attr, syntax.Span{}, in...)
		if err != nil {
			t.Fatal(err)
		}
		return id
	}
	ids := add(OpConst, Attr{Const: &Const{DType: I32, Shape: []int{1}, Ints: []int32{0}}})
	ws := add(OpConst, Attr{Const: &Const{DType: F32, Shape: []int{1}, Floats: []float32{1}}})
	outerID := add(OpRegionInput, Attr{Index: 0})
	outerW := add(OpRegionInput, Attr{Index: 1})
	innerID := add(OpRegionInput, Attr{Index: 0})
	innerW := add(OpRegionInput, Attr{Index: 1})
	product := add(OpMul, Attr{}, outerW, innerW)
	g.Regions = []Region{{Inputs: []NodeID{innerID, innerW}, Body: []NodeID{innerID, innerW, product}, Result: product}}
	inner := add(OpExpertSum, Attr{Index: 0}, ids, ws)
	g.Regions = append(g.Regions, Region{Inputs: []NodeID{outerID, outerW}, Body: []NodeID{outerID, outerW, inner}, Result: inner})
	g.Output = add(OpExpertSum, Attr{Index: 1}, ids, ws)
	if err := g.Validate(); err != nil {
		t.Fatal(err)
	}
}

// conv[:, 1:K] has no columns when K is 1.
func TestValidateAllowsEmptySlices(t *testing.T) {
	g := &Graph{States: []StateDecl{{Name: "conv", Type: f32(2, 1)}}}
	add := func(op Op, attr Attr, in ...NodeID) NodeID {
		t.Helper()
		id, err := g.Add(op, attr, syntax.Span{}, in...)
		if err != nil {
			t.Fatal(err)
		}
		return id
	}
	conv := add(OpState, Attr{})
	tail := add(OpSlice, Attr{Bounds: []Bound{{0, 2}, {1, 1}}}, conv)
	raw := add(OpConst, Attr{Const: &Const{DType: F32, Shape: []int{2, 1}, Floats: []float32{1, 2}}})
	g.Output = add(OpConcat, Attr{Axis: 1}, tail, raw)
	g.Writes = []Write{{State: 0, Node: g.Output}}
	if err := g.Validate(); err != nil {
		t.Fatal(err)
	}
}

func TestAddCopiesOperands(t *testing.T) {
	g := &Graph{}
	c, err := g.Add(OpConst, Attr{Const: &Const{DType: F32, Floats: []float32{1}}}, syntax.Span{})
	if err != nil {
		t.Fatal(err)
	}
	operands := []NodeID{c, c}
	sum, err := g.Add(OpAdd, Attr{}, syntax.Span{}, operands...)
	if err != nil {
		t.Fatal(err)
	}
	operands[0] = sum
	if got := g.Nodes[sum].In[0]; got != c {
		t.Errorf("operand changed to %d after the caller reused its slice", got)
	}
}
