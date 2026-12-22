package graph

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
)

// ResultType returns the type an operator produces. It is the only type rule in
// the graph: Add and Validate both reach it.
//
// in holds the operand types in Node.In order, with these additions:
//   - OpParam and OpState have no operands; pass the declared (storage) type.
//   - OpExpertSum takes three: ids, weights and the type of the region result.
//
// The error names the operator and every type in in.
func ResultType(op Op, in []Type, attr Attr) (Type, error) {
	t, err := resultType(op, in, attr)
	if err == nil {
		_, err = elements(t.Shape)
	}
	if err != nil {
		names := make([]string, len(in))
		for i := range in {
			names[i] = in[i].String()
		}
		return Type{}, fmt.Errorf("%v(%s): %w", op, strings.Join(names, ", "), err)
	}
	return t, nil
}

func arity(op Op) int {
	switch op {
	case OpConst, OpToken, OpRegionInput:
		return 0
	case OpAdd, OpSub, OpMul, OpDiv, OpMatMul, OpOuter, OpConcat, OpGather, OpTake, OpRMSNorm, OpAppend:
		return 2
	case OpClamp, OpWhere, OpExpertSum:
		return 3
	}
	return 1
}

func resultType(op Op, in []Type, attr Attr) (Type, error) {
	if op == OpInvalid || op >= opCount {
		return Type{}, errors.New("unknown operator")
	}
	if n := arity(op); len(in) != n {
		noun := "operands"
		if n == 1 {
			noun = "operand"
		}
		return Type{}, fmt.Errorf("takes %d %s, got %d", n, noun, len(in))
	}
	var x Type
	if len(in) > 0 {
		x = in[0]
	}
	rank := len(x.Shape)

	switch op {
	case OpConst:
		return constType(attr.Const)
	case OpParam, OpState:
		switch {
		case x.DType == F16:
			return Type{F32, slices.Clone(x.Shape)}, nil
		case x.DType == F32, op == OpState && (x.DType == I32 || x.DType == Bool):
			return x, nil
		}
		return Type{}, fmt.Errorf("cannot read element type %v", x.DType)
	case OpToken:
		return Type{DType: I32}, nil
	case OpRegionInput:
		switch attr.Index {
		case 0:
			return Type{DType: I32}, nil
		case 1:
			return Type{DType: F32}, nil
		}
		return Type{}, fmt.Errorf("a region has no input %d", attr.Index)

	case OpAdd, OpSub, OpMul, OpDiv:
		if err := want(F32, in...); err != nil {
			return Type{}, err
		}
		shape, err := broadcast(in[0].Shape, in[1].Shape)
		return Type{F32, shape}, err
	case OpExp, OpSigmoid, OpSiLU, OpSoftplus, OpReLU, OpSquare:
		return x, want(F32, x)
	case OpClamp:
		if err := want(F32, in...); err != nil {
			return Type{}, err
		}
		for _, limit := range in[1:] {
			shape, err := broadcast(x.Shape, limit.Shape)
			if err != nil || !slices.Equal(shape, x.Shape) {
				return Type{}, fmt.Errorf("limit %v does not broadcast to %v", limit, x)
			}
		}
		return x, nil

	case OpMatMul:
		return matMulType(x, in[1])
	case OpOuter:
		y := in[1]
		if err := want(F32, x, y); err != nil {
			return Type{}, err
		}
		if err := fixed(x, y); err != nil {
			return Type{}, err
		}
		if rank == 0 || len(y.Shape) != rank || !slices.Equal(x.Shape[:rank-1], y.Shape[:rank-1]) {
			return Type{}, fmt.Errorf("batch axes of %v and %v do not match", x, y)
		}
		return Type{F32, append(slices.Clone(x.Shape), y.Shape[rank-1])}, nil

	case OpReshape:
		if err := fixed(x); err != nil {
			return Type{}, err
		}
		shape := make([]Dim, len(attr.Shape))
		for i, n := range attr.Shape {
			if n < 0 {
				return Type{}, fmt.Errorf("shape %v has a negative size", attr.Shape)
			}
			shape[i] = Dim{Size: n}
		}
		have, err := elements(x.Shape)
		if err != nil {
			return Type{}, err
		}
		size, err := elements(shape)
		if err != nil {
			return Type{}, err
		}
		if size != have {
			return Type{}, fmt.Errorf("cannot reshape %v (%d elements) to %v (%d elements)", x, have, attr.Shape, size)
		}
		return Type{x.DType, shape}, nil
	case OpTranspose:
		if len(attr.Axes) != rank {
			return Type{}, fmt.Errorf("axes %v do not permute %v", attr.Axes, x)
		}
		seen := make([]bool, rank)
		shape := make([]Dim, rank)
		for i, a := range attr.Axes {
			if a < 0 || a >= rank || seen[a] {
				return Type{}, fmt.Errorf("axes %v do not permute %v", attr.Axes, x)
			}
			seen[a] = true
			shape[i] = x.Shape[a]
		}
		return Type{x.DType, shape}, nil
	case OpConcat:
		y := in[1]
		if err := want(x.DType, x, y); err != nil {
			return Type{}, err
		}
		if err := fixed(x, y); err != nil {
			return Type{}, err
		}
		if err := axis(attr.Axis, x); err != nil {
			return Type{}, err
		}
		if len(y.Shape) != rank {
			return Type{}, fmt.Errorf("cannot join %v and %v: ranks differ", x, y)
		}
		shape := slices.Clone(x.Shape)
		for i := range shape {
			if i != attr.Axis && shape[i] != y.Shape[i] {
				return Type{}, fmt.Errorf("cannot join %v and %v on axis %d", x, y, attr.Axis)
			}
		}
		if y.Shape[attr.Axis].Size > math.MaxInt-shape[attr.Axis].Size {
			return Type{}, fmt.Errorf("axis %d size would overflow", attr.Axis)
		}
		shape[attr.Axis].Size += y.Shape[attr.Axis].Size
		return Type{x.DType, shape}, nil
	case OpRepeat:
		if err := fixed(x); err != nil {
			return Type{}, err
		}
		if err := axis(attr.Axis, x); err != nil {
			return Type{}, err
		}
		if attr.N < 1 {
			return Type{}, fmt.Errorf("repeat count %d is not positive", attr.N)
		}
		shape := slices.Clone(x.Shape)
		if size := shape[attr.Axis].Size; size > 0 && attr.N > math.MaxInt/size {
			return Type{}, fmt.Errorf("axis %d size would overflow", attr.Axis)
		}
		shape[attr.Axis].Size *= attr.N
		return Type{x.DType, shape}, nil
	case OpSlice:
		if err := fixed(x); err != nil {
			return Type{}, err
		}
		if len(attr.Bounds) != rank {
			return Type{}, fmt.Errorf("%d bounds for %v, which has %d axes", len(attr.Bounds), x, rank)
		}
		shape := make([]Dim, rank)
		for i, b := range attr.Bounds {
			if b.Start < 0 || b.Start > b.End || b.End > x.Shape[i].Size {
				return Type{}, fmt.Errorf("slice %d:%d is outside axis %d of %v", b.Start, b.End, i, x)
			}
			shape[i] = Dim{Size: b.End - b.Start}
		}
		return Type{x.DType, shape}, nil

	case OpGather:
		ids := in[1]
		if err := want(I32, ids); err != nil {
			return Type{}, err
		}
		if err := fixed(x, ids); err != nil {
			return Type{}, err
		}
		if rank == 0 {
			return Type{}, fmt.Errorf("cannot gather from the scalar %v with %v", x, ids)
		}
		return Type{x.DType, append(slices.Clone(ids.Shape), x.Shape[1:]...)}, nil
	case OpTake:
		ids := in[1]
		if err := want(I32, ids); err != nil {
			return Type{}, err
		}
		if err := fixed(x, ids); err != nil {
			return Type{}, err
		}
		if rank == 0 || len(ids.Shape) != rank || !slices.Equal(x.Shape[:rank-1], ids.Shape[:rank-1]) {
			return Type{}, fmt.Errorf("batch axes of %v and %v do not match", x, ids)
		}
		return Type{x.DType, slices.Clone(ids.Shape)}, nil
	case OpTopK:
		if err := want(F32, x); err != nil {
			return Type{}, err
		}
		if err := fixed(x); err != nil {
			return Type{}, err
		}
		if rank == 0 || attr.K < 1 || attr.K > x.Shape[rank-1].Size {
			return Type{}, fmt.Errorf("k = %d does not fit the last axis of %v", attr.K, x)
		}
		shape := slices.Clone(x.Shape)
		shape[rank-1].Size = attr.K
		return Type{I32, shape}, nil
	case OpMaskOf:
		if err := want(I32, x); err != nil {
			return Type{}, err
		}
		if err := fixed(x); err != nil {
			return Type{}, err
		}
		if rank != 1 || attr.N < 1 {
			return Type{}, fmt.Errorf("needs ids of rank 1 and a positive n, got %v and n = %d", x, attr.N)
		}
		return Type{Bool, []Dim{{Size: attr.N}}}, nil
	case OpWhere:
		a, b := in[1], in[2]
		if x.DType != Bool {
			return Type{}, fmt.Errorf("the mask must be bool, got %v", x)
		}
		if err := want(a.DType, a, b); err != nil {
			return Type{}, err
		}
		if err := fixed(in...); err != nil {
			return Type{}, err
		}
		shape, err := broadcast(a.Shape, b.Shape)
		if err != nil {
			return Type{}, err
		}
		shape, err = broadcast(x.Shape, shape)
		return Type{a.DType, shape}, err

	case OpSum, OpSoftmax:
		if err := want(F32, x); err != nil {
			return Type{}, err
		}
		if err := axis(attr.Axis, x); err != nil {
			return Type{}, err
		}
		if op == OpSoftmax {
			return x, nil
		}
		return Type{F32, slices.Delete(slices.Clone(x.Shape), attr.Axis, attr.Axis+1)}, nil
	case OpRMSNorm:
		w := in[1]
		if err := want(F32, x, w); err != nil {
			return Type{}, err
		}
		if err := fixed(x, w); err != nil {
			return Type{}, err
		}
		if rank == 0 || len(w.Shape) != 1 || w.Shape[0] != x.Shape[rank-1] {
			return Type{}, fmt.Errorf("weight %v must be a vector as long as the last axis of %v", w, x)
		}
		if attr.Groups < 1 || w.Shape[0].Size%attr.Groups != 0 {
			return Type{}, fmt.Errorf("cannot split the last axis of %v into %d groups", x, attr.Groups)
		}
		return x, nil
	case OpAppend:
		row := in[1]
		if err := want(F32, x, row); err != nil {
			return Type{}, err
		}
		if err := fixed(row); err != nil {
			return Type{}, err
		}
		if rank == 0 || !x.Shape[0].Bounded || !slices.Equal(x.Shape[1:], row.Shape) {
			return Type{}, fmt.Errorf("row %v does not fit history %v", row, x)
		}
		return x, nil
	case OpExpertSum:
		ids, ws, body := in[0], in[1], in[2]
		if err := want(I32, ids); err != nil {
			return Type{}, err
		}
		if err := want(F32, ws, body); err != nil {
			return Type{}, err
		}
		if err := fixed(in...); err != nil {
			return Type{}, err
		}
		if len(ids.Shape) != 1 || !slices.Equal(ids.Shape, ws.Shape) {
			return Type{}, fmt.Errorf("ids %v and weights %v must be vectors of one length", ids, ws)
		}
		return body, nil
	}
	return Type{}, errors.New("operator has no type rule")
}

func constType(c *Const) (Type, error) {
	if c == nil {
		return Type{}, errors.New("constant has no value")
	}
	t := Type{DType: c.DType, Shape: make([]Dim, len(c.Shape))}
	for i, n := range c.Shape {
		if n < 0 {
			return Type{}, fmt.Errorf("shape %v has a negative size", c.Shape)
		}
		t.Shape[i] = Dim{Size: n}
	}
	size, err := elements(t.Shape)
	if err != nil {
		return Type{}, err
	}
	var have, others int
	switch c.DType {
	case F32:
		have, others = len(c.Floats), len(c.Ints)+len(c.Bools)
	case I32:
		have, others = len(c.Ints), len(c.Floats)+len(c.Bools)
	case Bool:
		have, others = len(c.Bools), len(c.Floats)+len(c.Ints)
	default:
		return Type{}, fmt.Errorf("a constant cannot have element type %v", c.DType)
	}
	if have != size || others != 0 {
		return Type{}, fmt.Errorf("%v needs %d values of its element type, got %d value(s) and %d of other types", t, size, have, others)
	}
	return t, nil
}

func matMulType(a, b Type) (Type, error) {
	if err := want(F32, a, b); err != nil {
		return Type{}, err
	}
	ra, rb := len(a.Shape), len(b.Shape)
	switch {
	case rb == 1 && ra == 2 && a.Shape[1] == b.Shape[0]:
		return Type{F32, []Dim{a.Shape[0]}}, nil
	case rb >= 2 && ra == rb && slices.Equal(a.Shape[:ra-2], b.Shape[:rb-2]) && a.Shape[ra-1] == b.Shape[rb-2]:
		return Type{F32, append(slices.Clone(a.Shape[:ra-1]), b.Shape[rb-1])}, nil
	}
	return Type{}, fmt.Errorf("shapes %v and %v cannot be multiplied", a, b)
}

// broadcast combines two shapes. A scalar fits any shape. Otherwise the ranks
// match and each pair of axes is equal or has a fixed size of 1.
func broadcast(a, b []Dim) ([]Dim, error) {
	switch {
	case len(a) == 0:
		return slices.Clone(b), nil
	case len(b) == 0:
		return slices.Clone(a), nil
	}
	one := Dim{Size: 1}
	if len(a) == len(b) {
		out := slices.Clone(a)
		for i := range out {
			switch {
			case a[i] == b[i] || b[i] == one:
			case a[i] == one:
				out[i] = b[i]
			default:
				return nil, errors.New("shapes do not broadcast")
			}
		}
		return out, nil
	}
	return nil, errors.New("shapes do not broadcast")
}

// elements counts the elements of a shape, taking bounded axes at their maximum.
// It fails if the product of the nonzero sizes overflows an int, so that strides
// cannot wrap even when another axis is empty.
func elements(shape []Dim) (int, error) {
	n, empty := 1, false
	for _, d := range shape {
		switch {
		case d.Size == 0:
			empty = true
		case d.Size > math.MaxInt/n:
			return 0, errors.New("element count would overflow")
		default:
			n *= d.Size
		}
	}
	if empty {
		return 0, nil
	}
	return n, nil
}

// want requires every operand to have element type d.
func want(d DType, in ...Type) error {
	for _, t := range in {
		if t.DType != d {
			return fmt.Errorf("needs %v operands, got %v", d, t)
		}
	}
	return nil
}

// fixed rejects bounded axes.
func fixed(in ...Type) error {
	for _, t := range in {
		for _, d := range t.Shape {
			if d.Bounded {
				return fmt.Errorf("%v has a bounded axis, which this operand does not allow", t)
			}
		}
	}
	return nil
}

func axis(a int, t Type) error {
	if a < 0 || a >= len(t.Shape) {
		return fmt.Errorf("axis %d is outside %v", a, t)
	}
	return nil
}
