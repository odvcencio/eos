package grapheval

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"sort"

	"m31labs.dev/eos/ir/graph"
	"m31labs.dev/eos/runtime/nemotronh"
)

// tensor is a row-major value with its current shape. One of f, i and b holds
// the elements. Operators never modify their operands, so values may share
// memory.
type tensor struct {
	shape []int
	f     []float32
	i     []int32
	b     []bool
}

func count(shape []int) int {
	n := 1
	for _, d := range shape {
		n *= d
	}
	return n
}

// sizes is the shape of a type; a bounded axis gives its maximum.
func sizes(dims []graph.Dim) []int {
	shape := make([]int, len(dims))
	for i, d := range dims {
		shape[i] = d.Size
	}
	return shape
}

// split views shape around axis: the product before it, its length, and the
// product after it.
func split(shape []int, axis int) (outer, n, inner int) {
	return count(shape[:axis]), shape[axis], count(shape[axis+1:])
}

// apply evaluates an operator from the values of its operands.
func (f *frame) apply(n *graph.Node) (tensor, error) {
	in := make([]tensor, len(n.In))
	for j, m := range n.In {
		in[j] = f.vals[m]
	}
	var x tensor
	if len(in) > 0 {
		x = in[0]
	}

	switch n.Op {
	case graph.OpAdd, graph.OpSub, graph.OpMul, graph.OpDiv, graph.OpClamp, graph.OpWhere:
		return f.broadcast(n, in)
	case graph.OpExp:
		return unary(x, func(v float32) float32 { return float32(math.Exp(float64(v))) }), nil
	case graph.OpSigmoid:
		return unary(x, nemotronh.Sigmoid), nil
	case graph.OpSiLU:
		return unary(x, nemotronh.SiLU), nil
	case graph.OpSoftplus:
		return unary(x, nemotronh.Softplus), nil
	case graph.OpReLU:
		return unary(x, func(v float32) float32 {
			if v <= 0 {
				return 0
			}
			return v
		}), nil
	case graph.OpSquare:
		return unary(x, func(v float32) float32 { return v * v }), nil

	case graph.OpMatMul:
		return matmul(x, in[1])
	case graph.OpOuter:
		return outer(x, in[1]), nil
	case graph.OpReshape:
		x.shape = n.Attr.Shape
		return x, nil
	case graph.OpTranspose:
		return transpose(x, n.Attr.Axes), nil
	case graph.OpConcat:
		return concat(x, in[1], n.Attr.Axis), nil
	case graph.OpRepeat:
		return repeat(x, n.Attr.N, n.Attr.Axis), nil
	case graph.OpSlice:
		return slice(x, n.Attr.Bounds), nil
	case graph.OpGather:
		return gather(x, in[1])
	case graph.OpTake:
		return take(x, in[1])
	case graph.OpTopK:
		return topK(x, n.Attr.K), nil
	case graph.OpMaskOf:
		return maskOf(x, n.Attr.N)
	case graph.OpSum:
		return sum(x, n.Attr.Axis), nil
	case graph.OpSoftmax:
		return softmax(x, n.Attr.Axis), nil
	case graph.OpRMSNorm:
		return rmsNorm(x, in[1], n.Attr.Eps, n.Attr.Groups), nil
	case graph.OpAppend:
		decl := f.p.g.States[f.p.g.Nodes[n.In[0]].Attr.Index]
		return appendRow(x, in[1], decl.Type)
	}
	return tensor{}, errors.New("operator is not supported")
}

// broadcast evaluates the operators whose operands broadcast. An axis repeats
// only if its type says it has the fixed size 1. Every other axis must have the
// same current length in all operands: two bounded axes can have equal types
// and different lengths.
func (f *frame) broadcast(n *graph.Node, in []tensor) (tensor, error) {
	dims := make([][]graph.Dim, len(in))
	for j, m := range n.In {
		dims[j] = f.p.g.Nodes[m].Type.Shape
	}
	one := graph.Dim{Size: 1}
	shape := make([]int, len(n.Type.Shape))
	for a := range shape {
		shape[a] = 1
		set := false
		for j := range in {
			if len(dims[j]) == 0 || dims[j][a] == one {
				continue
			}
			if set && in[j].shape[a] != shape[a] {
				return tensor{}, fmt.Errorf("axis %d has lengths %d and %d", a, shape[a], in[j].shape[a])
			}
			shape[a], set = in[j].shape[a], true
		}
	}
	for j := range in {
		in[j] = expand(in[j], shape)
	}

	size := count(shape)
	out := tensor{shape: shape}
	if n.Op == graph.OpWhere {
		mask, a, b := in[0], in[1], in[2]
		switch {
		case a.f != nil:
			out.f = choose(mask.b, a.f, b.f)
		case a.i != nil:
			out.i = choose(mask.b, a.i, b.i)
		default:
			out.b = choose(mask.b, a.b, b.b)
		}
		return out, nil
	}
	out.f = make([]float32, size)
	x, y := in[0].f, in[1].f
	for j := range out.f {
		switch n.Op {
		case graph.OpAdd:
			out.f[j] = x[j] + y[j]
		case graph.OpSub:
			out.f[j] = x[j] - y[j]
		case graph.OpMul:
			out.f[j] = x[j] * y[j]
		case graph.OpDiv:
			out.f[j] = x[j] / y[j]
		case graph.OpClamp:
			switch hi := in[2].f[j]; {
			case x[j] < y[j]:
				out.f[j] = y[j]
			case x[j] > hi:
				out.f[j] = hi
			default:
				out.f[j] = x[j]
			}
		}
	}
	return out, nil
}

func choose[T any](mask []bool, a, b []T) []T {
	out := make([]T, len(mask))
	for j, m := range mask {
		if m {
			out[j] = a[j]
		} else {
			out[j] = b[j]
		}
	}
	return out
}

// expand repeats a scalar, and axes of length 1, to fill shape. The caller has
// checked that every other axis already matches.
func expand(t tensor, shape []int) tensor {
	if slices.Equal(t.shape, shape) {
		return t
	}
	strides := make([]int, len(shape))
	if len(t.shape) > 0 {
		step := 1
		for a := len(shape) - 1; a >= 0; a-- {
			if t.shape[a] == shape[a] {
				strides[a] = step
			}
			step *= t.shape[a]
		}
	}
	return pick(t, shape, 0, strides)
}

// pick builds a tensor of the given shape; its element at index (i0, i1, ...)
// is element base + i0*strides[0] + i1*strides[1] + ... of t.
func pick(t tensor, shape []int, base int, strides []int) tensor {
	from := make([]int, count(shape))
	index := make([]int, len(shape))
	at := base
	for j := range from {
		from[j] = at
		for a := len(shape) - 1; a >= 0; a-- {
			index[a]++
			at += strides[a]
			if index[a] < shape[a] {
				break
			}
			at -= index[a] * strides[a]
			index[a] = 0
		}
	}
	return tensor{shape: shape, f: pickElems(t.f, from), i: pickElems(t.i, from), b: pickElems(t.b, from)}
}

// pickElems returns x[from[0]], x[from[1]], ..., or nil if x is nil.
func pickElems[T any](x []T, from []int) []T {
	if x == nil {
		return nil
	}
	out := make([]T, len(from))
	for j, i := range from {
		out[j] = x[i]
	}
	return out
}

func strides(shape []int) []int {
	out := make([]int, len(shape))
	step := 1
	for a := len(shape) - 1; a >= 0; a-- {
		out[a] = step
		step *= shape[a]
	}
	return out
}

func unary(x tensor, fn func(float32) float32) tensor {
	out := make([]float32, len(x.f))
	for j, v := range x.f {
		out[j] = fn(v)
	}
	return tensor{shape: x.shape, f: out}
}

// matmul multiplies a[..., m, k] by b[..., k, n], or a[m, k] by the vector
// b[k]. The sum is written as in nemotronh.LinearF32 so that it rounds the same
// way. The float32 around the product stops arm64 from fusing it with the add,
// which would round differently from amd64.
func matmul(a, b tensor) (tensor, error) {
	r := len(a.shape)
	m, k := a.shape[r-2], a.shape[r-1]
	batch := a.shape[:r-2]
	var n, bk int
	var shape []int
	if len(b.shape) == 1 {
		bk, n, shape = b.shape[0], 1, []int{m}
	} else {
		if !slices.Equal(batch, b.shape[:r-2]) {
			return tensor{}, fmt.Errorf("batch axes of %v and %v differ", a.shape, b.shape)
		}
		bk, n = b.shape[r-2], b.shape[r-1]
		shape = append(slices.Clone(a.shape[:r-1]), n)
	}
	if bk != k {
		return tensor{}, fmt.Errorf("inner lengths of %v and %v differ", a.shape, b.shape)
	}
	out := make([]float32, count(shape))
	for t := range count(batch) {
		x, y, o := a.f[t*m*k:], b.f[t*k*n:], out[t*m*n:]
		for i := range m {
			row := x[i*k : (i+1)*k]
			for j := range n {
				var acc float32
				for p := range row {
					acc += float32(row[p] * y[p*n+j])
				}
				o[i*n+j] = acc
			}
		}
	}
	return tensor{shape: shape, f: out}, nil
}

func outer(a, b tensor) tensor {
	r := len(a.shape)
	m, n := a.shape[r-1], b.shape[r-1]
	shape := append(slices.Clone(a.shape), n)
	out := make([]float32, 0, count(shape))
	for t := range count(a.shape[:r-1]) {
		for _, x := range a.f[t*m : (t+1)*m] {
			for _, y := range b.f[t*n : (t+1)*n] {
				out = append(out, x*y)
			}
		}
	}
	return tensor{shape: shape, f: out}
}

func transpose(x tensor, axes []int) tensor {
	from := strides(x.shape)
	shape, step := make([]int, len(axes)), make([]int, len(axes))
	for i, a := range axes {
		shape[i], step[i] = x.shape[a], from[a]
	}
	return pick(x, shape, 0, step)
}

func slice(x tensor, bounds []graph.Bound) tensor {
	step := strides(x.shape)
	shape, base := make([]int, len(bounds)), 0
	for a, b := range bounds {
		shape[a] = b.End - b.Start
		base += b.Start * step[a]
	}
	return pick(x, shape, base, step)
}

func concat(a, b tensor, axis int) tensor {
	shape := slices.Clone(a.shape)
	shape[axis] += b.shape[axis]
	outer, n, inner := split(a.shape, axis)
	na, nb := n*inner, b.shape[axis]*inner
	return tensor{shape: shape, f: interleave(a.f, b.f, outer, na, nb), i: interleave(a.i, b.i, outer, na, nb), b: interleave(a.b, b.b, outer, na, nb)}
}

// interleave joins blocks of na elements of a with blocks of nb elements of b.
func interleave[T any](a, b []T, blocks, na, nb int) []T {
	// Both are nil for the two unused element types. An empty operand alone may
	// be nil.
	if a == nil && b == nil {
		return nil
	}
	out := make([]T, 0, len(a)+len(b))
	for o := range blocks {
		out = append(out, a[o*na:(o+1)*na]...)
		out = append(out, b[o*nb:(o+1)*nb]...)
	}
	return out
}

// repeat copies each entry along axis n times in a row: a a b b.
func repeat(x tensor, n, axis int) tensor {
	shape := slices.Clone(x.shape)
	shape[axis] *= n
	blocks, size := count(x.shape[:axis+1]), count(x.shape[axis+1:])
	return tensor{shape: shape, f: repeatBlocks(x.f, blocks, size, n), i: repeatBlocks(x.i, blocks, size, n), b: repeatBlocks(x.b, blocks, size, n)}
}

func repeatBlocks[T any](x []T, blocks, size, n int) []T {
	if x == nil {
		return nil
	}
	out := make([]T, 0, len(x)*n)
	for o := range blocks {
		for range n {
			out = append(out, x[o*size:(o+1)*size]...)
		}
	}
	return out
}

// gather selects rows of x along axis 0. A scalar id gives a view of one row,
// so picking an expert's matrix copies nothing.
func gather(x, ids tensor) (tensor, error) {
	rows, size := x.shape[0], count(x.shape[1:])
	for _, id := range ids.i {
		if id < 0 || int(id) >= rows {
			return tensor{}, fmt.Errorf("id %d is outside the %d rows", id, rows)
		}
	}
	out := tensor{shape: append(slices.Clone(ids.shape), x.shape[1:]...)}
	if len(ids.shape) == 0 {
		lo := int(ids.i[0]) * size
		out.f, out.i, out.b = view(x.f, lo, size), view(x.i, lo, size), view(x.b, lo, size)
		return out, nil
	}
	from := make([]int, 0, len(ids.i)*size)
	for _, id := range ids.i {
		for j := range size {
			from = append(from, int(id)*size+j)
		}
	}
	out.f, out.i, out.b = pickElems(x.f, from), pickElems(x.i, from), pickElems(x.b, from)
	return out, nil
}

// view returns x[lo:lo+n] with no spare capacity, or nil if x is nil.
func view[T any](x []T, lo, n int) []T {
	if x == nil {
		return nil
	}
	return x[lo : lo+n : lo+n]
}

// take selects along the last axis of x, row by row.
func take(x, ids tensor) (tensor, error) {
	r := len(x.shape)
	n, k := x.shape[r-1], ids.shape[r-1]
	from := make([]int, len(ids.i))
	for j, id := range ids.i {
		if id < 0 || int(id) >= n {
			return tensor{}, fmt.Errorf("id %d is outside the last axis of length %d", id, n)
		}
		from[j] = j/k*n + int(id)
	}
	return tensor{shape: ids.shape, f: pickElems(x.f, from), i: pickElems(x.i, from), b: pickElems(x.b, from)}, nil
}

// topK returns the positions of the k largest values of each row, highest
// first. The earlier position wins a tie, as in the reference.
func topK(x tensor, k int) tensor {
	r := len(x.shape)
	n := x.shape[r-1]
	shape := slices.Clone(x.shape)
	shape[r-1] = k
	out := make([]int32, 0, count(shape))
	order := make([]int32, n)
	for t := range count(x.shape[:r-1]) {
		row := x.f[t*n : (t+1)*n]
		for j := range order {
			order[j] = int32(j)
		}
		sort.SliceStable(order, func(i, j int) bool { return row[order[i]] > row[order[j]] })
		out = append(out, order[:k]...)
	}
	return tensor{shape: shape, i: out}
}

func maskOf(ids tensor, n int) (tensor, error) {
	out := make([]bool, n)
	for _, id := range ids.i {
		if id < 0 || int(id) >= n {
			return tensor{}, fmt.Errorf("id %d is outside a mask of length %d", id, n)
		}
		out[id] = true
	}
	return tensor{shape: []int{n}, b: out}, nil
}

func sum(x tensor, axis int) tensor {
	blocks, n, inner := split(x.shape, axis)
	out := make([]float32, blocks*inner)
	for o := range blocks {
		for i := range inner {
			var acc float32
			for j := range n {
				acc += x.f[(o*n+j)*inner+i]
			}
			out[o*inner+i] = acc
		}
	}
	return tensor{shape: slices.Delete(slices.Clone(x.shape), axis, axis+1), f: out}
}

// softmax subtracts the maximum, exponentiates, and multiplies by 1/sum, in
// the order of the reference attention.
func softmax(x tensor, axis int) tensor {
	blocks, n, inner := split(x.shape, axis)
	out := make([]float32, len(x.f))
	for o := range blocks {
		for i := range inner {
			high := float32(-math.MaxFloat32)
			for j := range n {
				if v := x.f[(o*n+j)*inner+i]; v > high {
					high = v
				}
			}
			var total float32
			for j := range n {
				at := (o*n+j)*inner + i
				e := float32(math.Exp(float64(x.f[at] - high)))
				out[at] = e
				total += e
			}
			inverse := float32(1.0) / total
			for j := range n {
				out[(o*n+j)*inner+i] *= inverse
			}
		}
	}
	return tensor{shape: x.shape, f: out}
}

// rmsNorm normalizes each group of the last axis with the reference
// RMSNormF32. MambaRMSNormGatedF32 without a gate is the same per group.
func rmsNorm(x, w tensor, eps float32, groups int) tensor {
	out := make([]float32, len(x.f))
	if size := w.shape[0] / groups; size > 0 {
		for at := 0; at < len(x.f); at += size {
			wAt := at % w.shape[0]
			nemotronh.RMSNormF32(x.f[at:at+size], w.f[wAt:wAt+size], out[at:at+size], 1, size, eps)
		}
	}
	return tensor{shape: x.shape, f: out}
}

// appendRow adds row to the history, rounded to the storage type first. It
// writes only past the history's length, so the state does not change until
// the step commits the result.
func appendRow(history, row tensor, storage graph.Type) (tensor, error) {
	n, max := history.shape[0], storage.Shape[0].Size
	if n >= max {
		return tensor{}, fmt.Errorf("the history is full at %d entries", max)
	}
	data := append(history.f, row.f...)
	if storage.DType == graph.F16 {
		roundF16(data[len(history.f):])
	}
	shape := slices.Clone(history.shape)
	shape[0] = n + 1
	return tensor{shape: shape, f: data}, nil
}
