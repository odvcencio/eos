// Package graph is the typed graph between the model compiler, which writes it,
// and the graph evaluator, which runs it one token at a time.
//
// Nodes are stored in evaluation order: every operand of a node has a smaller
// NodeID. The body of an expert sum is a Region, a set of nodes in the same
// list that are skipped in the main pass and run once per expert.
//
// Tensors are row-major. A bounded dimension records its maximum size; its
// current length is known only at run time. Two bounded dimensions with the
// same maximum have the same type, so the evaluator must check that their
// current lengths agree.
//
// The graph has no unary minus. Lower -x as OpMul with a constant -1.
package graph

import (
	"fmt"
	"slices"
	"strconv"
	"strings"

	"m31labs.dev/eos/syntax"
)

// DType is an element type.
type DType uint8

const (
	DTypeInvalid DType = iota
	F32
	F16 // storage only: reading a parameter or state of this type yields F32
	I32
	Bool
)

var dtypeNames = [...]string{"invalid", "f32", "f16", "i32", "bool"}

func (d DType) String() string {
	if int(d) < len(dtypeNames) {
		return dtypeNames[d]
	}
	return "dtype(" + strconv.Itoa(int(d)) + ")"
}

// Dim is one axis of a shape. If Bounded, Size is the maximum length.
type Dim struct {
	Size    int
	Bounded bool
}

// Type is an element type and a shape. A scalar has an empty shape.
type Type struct {
	DType DType
	Shape []Dim
}

// Equal reports whether two types have the same element type and shape.
func (t Type) Equal(u Type) bool { return t.DType == u.DType && slices.Equal(t.Shape, u.Shape) }

// String formats a type as, for example, f32[3, <=4].
func (t Type) String() string {
	parts := make([]string, len(t.Shape))
	for i, d := range t.Shape {
		parts[i] = strconv.Itoa(d.Size)
		if d.Bounded {
			parts[i] = "<=" + parts[i]
		}
	}
	return t.DType.String() + "[" + strings.Join(parts, ", ") + "]"
}

// Op is a graph operator.
type Op uint8

// In lists Node.In for each operator.
const (
	OpInvalid Op = iota

	// Sources. In is empty.
	OpConst       // Attr.Const
	OpParam       // Attr.Index into Graph.Params
	OpState       // Attr.Index into Graph.States: the value before this step's write
	OpToken       // the input token, a scalar i32
	OpRegionInput // Attr.Index: 0 is the expert id (i32), 1 its weight (f32)

	// Elementwise.
	OpAdd // In: a, b
	OpSub // In: a, b
	OpMul // In: a, b
	OpDiv // In: a, b
	OpExp
	OpSigmoid
	OpSiLU
	OpSoftplus
	OpReLU
	OpSquare
	OpClamp // In: x, lo, hi

	OpMatMul    // In: a, b
	OpOuter     // In: a, b
	OpReshape   // Attr.Shape
	OpTranspose // Attr.Axes: the source axis of each result axis
	OpConcat    // In: a, b; Attr.Axis
	OpRepeat    // Attr.Axis, Attr.N: each entry repeats consecutively
	OpSlice     // Attr.Bounds, one per axis
	OpGather    // In: x, ids
	OpTake      // In: x, ids
	OpTopK      // Attr.K
	OpMaskOf    // In: ids; Attr.N
	OpWhere     // In: mask, a, b
	OpSum       // Attr.Axis
	OpSoftmax   // Attr.Axis
	OpRMSNorm   // In: x, w; Attr.Eps, Attr.Groups (1 when ungrouped)
	// OpAppend takes history (an OpState read) and row, and yields the history
	// with the row added. The new row is rounded to the state's storage type
	// before any read in the same step.
	OpAppend
	OpExpertSum // In: ids, weights; Attr.Index into Graph.Regions

	opCount
)

var opNames = [...]string{
	"invalid", "const", "param", "state", "token", "region_input",
	"add", "sub", "mul", "div", "exp", "sigmoid", "silu", "softplus", "relu", "square", "clamp",
	"matmul", "outer", "reshape", "transpose", "concat", "repeat", "slice", "gather", "take",
	"top_k", "mask_of", "where", "sum", "softmax", "rms_norm", "append", "expert_sum",
}

func (o Op) String() string {
	if int(o) < len(opNames) {
		return opNames[o]
	}
	return "op(" + strconv.Itoa(int(o)) + ")"
}

// Const is a compile-time value. Exactly one of Floats, Ints and Bools is set,
// matching DType (F32, I32 or Bool), with one value per element.
type Const struct {
	DType  DType
	Shape  []int
	Floats []float32
	Ints   []int32
	Bools  []bool
}

// Bound is the half-open range Start:End of one sliced axis. The compiler
// writes a whole axis as 0:size.
type Bound struct{ Start, End int }

// Attr holds an operator's compile-time arguments. Each Op documents the fields
// it reads; the others are zero. The graph keeps the slices and the Const without
// copying them, so callers must not reuse or change them after Add.
type Attr struct {
	Axis   int
	Axes   []int
	Shape  []int
	Bounds []Bound
	Groups int
	K      int
	N      int
	Eps    float32
	Index  int
	Const  *Const
}

// NodeID is an index into Graph.Nodes.
type NodeID int

// Node is one value.
type Node struct {
	Op   Op
	In   []NodeID
	Type Type
	Attr Attr
	Pos  syntax.Span
}

// Param is a checkpoint tensor. Type is its logical type, F32 or F16.
type Param struct {
	Name string
	Type Type
}

// StateDecl is a value kept between steps. Type holds the storage type. An
// append state has one bounded axis, the first; a cell state has none.
type StateDecl struct {
	Name   string
	Append bool
	Type   Type
}

// Write stores a node into a state after the whole step succeeds. An F16 state
// rounds the value when it stores it.
type Write struct {
	State int
	Node  NodeID
}

// Region is the body of one expert sum.
type Region struct {
	Inputs []NodeID // the two OpRegionInput nodes: id, then weight
	Body   []NodeID // every node run per expert, Inputs included, ascending, excluding nested regions' bodies
	Result NodeID   // the value summed over the experts
}

// Graph is one step of a model: a token goes in, Output comes out.
type Graph struct {
	Nodes   []Node
	Params  []Param
	States  []StateDecl
	Writes  []Write
	Regions []Region
	Output  NodeID
}

// Add appends a node, computing its type with ResultType. It leaves the graph
// unchanged on error. To build an expert sum, add the two region inputs and the
// body nodes, append the Region to Regions, then add the OpExpertSum node.
func (g *Graph) Add(op Op, attr Attr, pos syntax.Span, in ...NodeID) (NodeID, error) {
	n := Node{Op: op, In: slices.Clone(in), Attr: attr, Pos: pos}
	t, err := g.nodeType(NodeID(len(g.Nodes)), n)
	if err != nil {
		return 0, fmt.Errorf("%d:%d: %w", pos.Line, pos.Column, err)
	}
	n.Type = t
	g.Nodes = append(g.Nodes, n)
	return NodeID(len(g.Nodes) - 1), nil
}

// nodeType gathers the operand types of node id and passes them to ResultType.
// Add and Validate both use it.
func (g *Graph) nodeType(id NodeID, n Node) (Type, error) {
	in := make([]Type, 0, len(n.In)+1)
	for _, m := range n.In {
		if m < 0 || m >= id {
			return Type{}, fmt.Errorf("%v: operand %d is not an earlier node than %d", n.Op, m, id)
		}
		in = append(in, g.Nodes[m].Type)
	}
	switch n.Op {
	case OpParam, OpState:
		if len(n.In) != 0 {
			return Type{}, fmt.Errorf("%v: takes 0 operands, got %d", n.Op, len(n.In))
		}
		i := n.Attr.Index
		if n.Op == OpParam {
			if i < 0 || i >= len(g.Params) {
				return Type{}, fmt.Errorf("param: parameter %d is not declared", i)
			}
			in = append(in, g.Params[i].Type)
		} else {
			if i < 0 || i >= len(g.States) {
				return Type{}, fmt.Errorf("state: state %d is not declared", i)
			}
			in = append(in, g.States[i].Type)
		}
	case OpAppend:
		if len(n.In) == 2 {
			h := g.Nodes[n.In[0]]
			if h.Op != OpState || h.Attr.Index < 0 || h.Attr.Index >= len(g.States) || !g.States[h.Attr.Index].Append {
				return Type{}, fmt.Errorf("append: the first operand must read an append state, got %v of type %v", h.Op, h.Type)
			}
		}
	case OpExpertSum:
		r := n.Attr.Index
		if r < 0 || r >= len(g.Regions) {
			return Type{}, fmt.Errorf("expert_sum: region %d is not declared", r)
		}
		res := g.Regions[r].Result
		if res < 0 || res >= id {
			return Type{}, fmt.Errorf("expert_sum: region %d result is node %d, which is not an earlier node than %d", r, res, id)
		}
		if len(n.In) != 2 {
			return Type{}, fmt.Errorf("expert_sum: takes 2 operands, got %d", len(n.In))
		}
		in = append(in, g.Nodes[res].Type)
	}
	return ResultType(n.Op, in, n.Attr)
}
