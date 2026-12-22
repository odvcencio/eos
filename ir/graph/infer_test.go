package graph

import (
	"math"
	"strings"
	"testing"
)

// dims builds a shape; a negative number n means a bounded axis of at most -n.
func dims(sizes ...int) []Dim {
	out := make([]Dim, len(sizes))
	for i, n := range sizes {
		if n < 0 {
			out[i] = Dim{Size: -n, Bounded: true}
		} else {
			out[i] = Dim{Size: n}
		}
	}
	return out
}

func f32(sizes ...int) Type   { return Type{DType: F32, Shape: dims(sizes...)} }
func f16(sizes ...int) Type   { return Type{DType: F16, Shape: dims(sizes...)} }
func i32(sizes ...int) Type   { return Type{DType: I32, Shape: dims(sizes...)} }
func boolT(sizes ...int) Type { return Type{DType: Bool, Shape: dims(sizes...)} }

type inferCase struct {
	op   Op
	in   []Type
	attr Attr
	want Type     // valid cases
	err  []string // invalid cases: substrings of the message
}

func types(t ...Type) []Type { return t }

var inferCases = func() []inferCase {
	cases := []inferCase{
		{op: OpConst, attr: Attr{Const: &Const{DType: F32, Floats: []float32{1}}}, want: f32()},
		{op: OpConst, attr: Attr{Const: &Const{DType: I32, Shape: []int{2}, Ints: []int32{1, 2}}}, want: i32(2)},
		{op: OpConst, attr: Attr{Const: &Const{DType: Bool, Shape: []int{1}, Bools: []bool{true}}}, want: boolT(1)},
		{op: OpConst, attr: Attr{Const: &Const{DType: F32, Shape: []int{3}, Floats: []float32{1}}}, err: []string{"f32[3]", "1 value"}},
		{op: OpConst, err: []string{"no value"}},
		{op: OpParam, in: types(f16(2, 3)), want: f32(2, 3)},
		{op: OpParam, in: types(i32(2)), err: []string{"i32[2]"}},
		{op: OpState, in: types(f16(-8, 4)), want: f32(-8, 4)},
		{op: OpState, err: []string{"1 operand"}},
		{op: OpToken, want: i32()},
		{op: OpToken, in: types(i32()), err: []string{"0 operands"}},
		{op: OpRegionInput, attr: Attr{Index: 0}, want: i32()},
		{op: OpRegionInput, attr: Attr{Index: 1}, want: f32()},
		{op: OpRegionInput, attr: Attr{Index: 2}, err: []string{"input 2"}},

		{op: OpClamp, in: types(f32(3), f32(), f32()), want: f32(3)},
		{op: OpClamp, in: types(f32(-3), f32(), f32()), want: f32(-3)},
		{op: OpClamp, in: types(f32(3), f32(2), f32()), err: []string{"f32[3]", "f32[2]"}},
		{op: OpClamp, in: types(f32(1), f32(2), f32()), err: []string{"f32[1]", "f32[2]"}},

		{op: OpMatMul, in: types(f32(2, 3), f32(3, 4)), want: f32(2, 4)},
		{op: OpMatMul, in: types(f32(2, 3), f32(3)), want: f32(2)},
		{op: OpMatMul, in: types(f32(5, 2, 3), f32(5, 3, -9)), want: f32(5, 2, -9)},
		{op: OpMatMul, in: types(f32(5, 2, -9), f32(5, -9, 4)), want: f32(5, 2, 4)},
		{op: OpMatMul, in: types(f32(-9, 3), f32(3)), want: f32(-9)},
		{op: OpMatMul, in: types(f32(2, 3), f32(4, 5)), err: []string{"f32[2, 3]", "f32[4, 5]"}},
		{op: OpMatMul, in: types(f32(2, -3), f32(3, 4)), err: []string{"f32[2, <=3]", "f32[3, 4]"}},
		{op: OpMatMul, in: types(f32(2, 2, 3), f32(5, 3, 4)), err: []string{"f32[2, 2, 3]", "f32[5, 3, 4]"}},
		{op: OpMatMul, in: types(f32(2, 2, 3), f32(3)), err: []string{"f32[2, 2, 3]", "f32[3]"}},

		{op: OpOuter, in: types(f32(2, 3), f32(2, 4)), want: f32(2, 3, 4)},
		{op: OpOuter, in: types(f32(3), f32(4)), want: f32(3, 4)},
		{op: OpOuter, in: types(f32(2, 3), f32(5, 4)), err: []string{"f32[2, 3]", "f32[5, 4]"}},
		{op: OpOuter, in: types(f32(-3), f32(4)), err: []string{"f32[<=3]", "f32[4]"}},

		{op: OpReshape, in: types(f32(2, 3)), attr: Attr{Shape: []int{6, 1}}, want: f32(6, 1)},
		{op: OpReshape, in: types(f32(1)), want: f32()},
		{op: OpReshape, in: types(f32(2, 3)), attr: Attr{Shape: []int{4}}, err: []string{"f32[2, 3]", "[4]"}},
		{op: OpReshape, in: types(f32(-6)), attr: Attr{Shape: []int{6}}, err: []string{"f32[<=6]"}},

		{op: OpTranspose, in: types(f32(-9, 2, 3)), attr: Attr{Axes: []int{1, 2, 0}}, want: f32(2, 3, -9)},
		{op: OpTranspose, in: types(f32(2, 3)), attr: Attr{Axes: []int{0, 0}}, err: []string{"f32[2, 3]", "[0 0]"}},

		{op: OpConcat, in: types(f32(2, 3), f32(2, 1)), attr: Attr{Axis: 1}, want: f32(2, 4)},
		{op: OpConcat, in: types(f32(2, 3), f32(3, 1)), attr: Attr{Axis: 1}, err: []string{"f32[2, 3]", "f32[3, 1]"}},
		{op: OpConcat, in: types(f32(-2), f32(-2)), attr: Attr{Axis: 0}, err: []string{"f32[<=2]"}},

		{op: OpRepeat, in: types(f32(2, 3)), attr: Attr{Axis: 0, N: 4}, want: f32(8, 3)},
		{op: OpRepeat, in: types(f32(2, 3)), attr: Attr{Axis: 2, N: 4}, err: []string{"f32[2, 3]", "axis 2"}},

		{op: OpSlice, in: types(f32(2, 5)), attr: Attr{Bounds: []Bound{{0, 2}, {1, 5}}}, want: f32(2, 4)},
		{op: OpSlice, in: types(f32(5)), attr: Attr{Bounds: []Bound{{5, 5}}}, want: f32(0)},
		{op: OpSlice, in: types(f32(2, 5)), attr: Attr{Bounds: []Bound{{0, 2}, {1, 6}}}, err: []string{"f32[2, 5]", "1:6"}},
		{op: OpSlice, in: types(f32(2, 5)), attr: Attr{Bounds: []Bound{{0, 2}}}, err: []string{"f32[2, 5]"}},
		{op: OpSlice, in: types(f32(-5)), attr: Attr{Bounds: []Bound{{0, 2}}}, err: []string{"f32[<=5]"}},

		{op: OpGather, in: types(f32(7, 4), i32()), want: f32(4)},
		{op: OpGather, in: types(f32(7, 4), i32(2, 3)), want: f32(2, 3, 4)},
		{op: OpGather, in: types(f32(7, 4), f32()), err: []string{"f32[7, 4]", "f32[]"}},
		{op: OpGather, in: types(f32(), i32()), err: []string{"f32[]", "i32[]"}},

		{op: OpTake, in: types(f32(2, 5), i32(2, 3)), want: f32(2, 3)},
		{op: OpTake, in: types(f32(5), i32(2)), want: f32(2)},
		{op: OpTake, in: types(f32(2, 5), i32(3, 3)), err: []string{"f32[2, 5]", "i32[3, 3]"}},

		{op: OpTopK, in: types(f32(2, 5)), attr: Attr{K: 5}, want: i32(2, 5)},
		{op: OpTopK, in: types(f32(5)), attr: Attr{K: 2}, want: i32(2)},
		{op: OpTopK, in: types(f32(5)), attr: Attr{K: 6}, err: []string{"f32[5]", "k = 6"}},

		{op: OpMaskOf, in: types(i32(2)), attr: Attr{N: 4}, want: boolT(4)},
		{op: OpMaskOf, in: types(i32(2, 2)), attr: Attr{N: 4}, err: []string{"i32[2, 2]"}},

		{op: OpWhere, in: types(boolT(2, 1), f32(2, 3), f32()), want: f32(2, 3)},
		{op: OpWhere, in: types(boolT(2), f32(3), f32()), err: []string{"bool[2]", "f32[3]"}},
		{op: OpWhere, in: types(f32(3), f32(3), f32()), err: []string{"f32[3]", "bool"}},
		{op: OpWhere, in: types(boolT(), f32(), i32()), err: []string{"f32[]", "i32[]"}},

		{op: OpSum, in: types(f32(2, -9, 3)), attr: Attr{Axis: 1}, want: f32(2, 3)},
		{op: OpSum, in: types(f32(-9, 3)), attr: Attr{Axis: 1}, want: f32(-9)},
		{op: OpSum, in: types(f32(3)), attr: Attr{Axis: 1}, err: []string{"f32[3]", "axis 1"}},

		{op: OpSoftmax, in: types(f32(2, -9)), attr: Attr{Axis: 1}, want: f32(2, -9)},
		{op: OpSoftmax, in: types(i32(3)), err: []string{"i32[3]"}},

		{op: OpRMSNorm, in: types(f32(2, 6), f32(6)), attr: Attr{Groups: 3, Eps: 1e-5}, want: f32(2, 6)},
		{op: OpRMSNorm, in: types(f32(6), f32(6)), attr: Attr{Groups: 1}, want: f32(6)},
		{op: OpRMSNorm, in: types(f32(6), f32(3)), attr: Attr{Groups: 1}, err: []string{"f32[6]", "f32[3]"}},
		{op: OpRMSNorm, in: types(f32(6), f32(6)), attr: Attr{Groups: 4}, err: []string{"f32[6]", "4 groups"}},
		{op: OpRMSNorm, in: types(f32(6), f32(6)), err: []string{"0 groups"}},

		{op: OpAppend, in: types(f32(-8, 2, 4), f32(2, 4)), want: f32(-8, 2, 4)},
		{op: OpAppend, in: types(f32(-8, 2, 4), f32(4, 2)), err: []string{"f32[<=8, 2, 4]", "f32[4, 2]"}},
		{op: OpAppend, in: types(f32(8, 4), f32(4)), err: []string{"f32[8, 4]", "f32[4]"}},

		{op: OpExpertSum, in: types(i32(3), f32(3), f32(4)), want: f32(4)},
		{op: OpExpertSum, in: types(i32(3), f32(2), f32(4)), err: []string{"i32[3]", "f32[2]"}},
		{op: OpExpertSum, in: types(i32(3), f32(3), f32(-4)), err: []string{"f32[<=4]"}},

		// Sizes that would wrap an int.
		{op: OpRepeat, in: types(f32(2, 3)), attr: Attr{Axis: 0, N: 1 << 62}, err: []string{"f32[2, 3]", "overflow"}},
		{op: OpRepeat, in: types(f32(1, 3)), attr: Attr{Axis: 0, N: 1 << 62}, err: []string{"f32[1, 3]", "overflow"}},
		{op: OpConst, attr: Attr{Const: &Const{DType: F32, Shape: []int{1 << 32, 1 << 32}}}, err: []string{"overflow"}},
		{op: OpReshape, in: types(f32(0)), attr: Attr{Shape: []int{1 << 32, 1 << 32}}, err: []string{"f32[0]", "overflow"}},
		{op: OpConcat, in: types(f32(math.MaxInt), f32(1)), err: []string{"overflow"}},
		{op: OpOuter, in: types(f32(1<<32), f32(1<<32)), err: []string{"overflow"}},
	}
	for _, op := range []Op{OpAdd, OpSub, OpMul, OpDiv} {
		cases = append(cases,
			inferCase{op: op, in: types(f32(2, 3), f32(2, 3)), want: f32(2, 3)},
			inferCase{op: op, in: types(f32(2, 1), f32(1, 3)), want: f32(2, 3)},
			inferCase{op: op, in: types(f32(), f32(-4, 3)), want: f32(-4, 3)},
			inferCase{op: op, in: types(f32(1, 3), f32(-4, 3)), want: f32(-4, 3)},
			inferCase{op: op, in: types(f32(-4), f32(-4)), want: f32(-4)},
			inferCase{op: op, in: types(f32(2, 3), f32(3)), err: []string{"f32[2, 3]", "f32[3]"}},
			inferCase{op: op, in: types(f32(4), f32(-4)), err: []string{"f32[4]", "f32[<=4]"}},
			inferCase{op: op, in: types(f32(3), i32(3)), err: []string{"f32[3]", "i32[3]"}},
		)
	}
	for _, op := range []Op{OpExp, OpSigmoid, OpSiLU, OpSoftplus, OpReLU, OpSquare} {
		cases = append(cases,
			inferCase{op: op, in: types(f32(2, -3)), want: f32(2, -3)},
			inferCase{op: op, in: types(i32(2)), err: []string{"i32[2]"}},
		)
	}
	return cases
}()

func TestResultType(t *testing.T) {
	valid, invalid := map[Op]bool{}, map[Op]bool{}
	for i, c := range inferCases {
		got, err := ResultType(c.op, c.in, c.attr)
		if c.err == nil {
			valid[c.op] = true
			if err != nil {
				t.Errorf("case %d %v%v: %v", i, c.op, c.in, err)
			} else if !got.Equal(c.want) {
				t.Errorf("case %d %v%v = %v, want %v", i, c.op, c.in, got, c.want)
			}
			continue
		}
		invalid[c.op] = true
		if err == nil {
			t.Errorf("case %d %v%v = %v, want an error", i, c.op, c.in, got)
			continue
		}
		for _, s := range c.err {
			if !strings.Contains(err.Error(), s) {
				t.Errorf("case %d %v: error %q does not contain %q", i, c.op, err, s)
			}
		}
	}
	for op := Op(1); op < opCount; op++ {
		if !valid[op] || !invalid[op] {
			t.Errorf("%v: valid case %v, invalid case %v; want both", op, valid[op], invalid[op])
		}
	}
	if _, err := ResultType(OpInvalid, nil, Attr{}); err == nil {
		t.Error("OpInvalid: want an error")
	}
}
