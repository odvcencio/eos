package grapheval

import (
	"math"
	"math/rand"
	"slices"
	"testing"

	"m31labs.dev/eos/ir/graph"
	"m31labs.dev/eos/runtime/nemotronh"
)

func TestElementwise(t *testing.T) {
	b := newBuilder(t)
	x := b.floats(shape{2, 2}, -2, 0, 1, 3)
	row := b.floats(shape{1, 2}, 2, 4)
	two := b.floats(nil, 2)
	add := b.op(graph.OpAdd, x, row)
	sub := b.op(graph.OpSub, two, x)
	mul := b.op(graph.OpMul, x, b.floats(shape{2, 1}, 10, 100))
	div := b.op(graph.OpDiv, x, two)
	exp := b.op(graph.OpExp, x)
	relu := b.op(graph.OpReLU, x)
	sq := b.op(graph.OpSquare, x)
	clamp := b.op(graph.OpClamp, x, b.floats(nil, -1), two)
	mask := b.add(graph.OpConst, graph.Attr{Const: &graph.Const{DType: graph.Bool, Shape: []int{2, 1}, Bools: []bool{true, false}}})
	where := b.op(graph.OpWhere, mask, x, b.floats(nil, 7))
	whereInt := b.op(graph.OpWhere, mask, b.ints(shape{1, 2}, 1, 2), b.ints(nil, 9))
	v := b.run()

	wantF(t, "add", v[add], shape{2, 2}, 0, 4, 3, 7)
	wantF(t, "sub", v[sub], shape{2, 2}, 4, 2, 1, -1)
	wantF(t, "mul", v[mul], shape{2, 2}, -20, 0, 100, 300)
	wantF(t, "div", v[div], shape{2, 2}, -1, 0, 0.5, 1.5)
	e := func(x float64) float32 { return float32(math.Exp(x)) }
	wantF(t, "exp", v[exp], shape{2, 2}, e(-2), 1, e(1), e(3))
	wantF(t, "relu", v[relu], shape{2, 2}, 0, 0, 1, 3)
	wantF(t, "square", v[sq], shape{2, 2}, 4, 0, 1, 9)
	wantF(t, "clamp", v[clamp], shape{2, 2}, -1, 0, 1, 2)
	wantF(t, "where", v[where], shape{2, 2}, -2, 0, 7, 7)
	wantI(t, "where i32", v[whereInt], shape{2, 2}, 1, 2, 9, 9)
}

// mamba2 scales [heads, D, S] by [heads, 1, 1] and by [heads, 1, S].
func TestBroadcastMiddleAxis(t *testing.T) {
	b := newBuilder(t)
	x := b.floats(shape{2, 2, 3}, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
	y := b.floats(shape{2, 1, 3}, 1, 10, 100, 2, 20, 200)
	right := b.op(graph.OpMul, x, y)
	left := b.op(graph.OpMul, y, x)
	heads := b.op(graph.OpMul, x, b.floats(shape{2, 1, 1}, 1, -1))
	v := b.run()
	want := []float32{1, 20, 300, 4, 50, 600, 14, 160, 1800, 20, 220, 2400}
	wantF(t, "x * y", v[right], shape{2, 2, 3}, want...)
	wantF(t, "y * x", v[left], shape{2, 2, 3}, want...)
	wantF(t, "per head", v[heads], shape{2, 2, 3}, 1, 2, 3, 4, 5, 6, -7, -8, -9, -10, -11, -12)
}

func TestShapeOperators(t *testing.T) {
	b := newBuilder(t)
	x := b.floats(shape{2, 3}, 1, 2, 3, 4, 5, 6)
	re := b.add(graph.OpReshape, graph.Attr{Shape: []int{3, 2}}, x)
	tr := b.add(graph.OpTranspose, graph.Attr{Axes: []int{1, 0}}, x)
	cube := b.floats(shape{2, 2, 2}, 0, 1, 2, 3, 4, 5, 6, 7)
	rot := b.add(graph.OpTranspose, graph.Attr{Axes: []int{1, 2, 0}}, cube)
	cat0 := b.add(graph.OpConcat, graph.Attr{Axis: 0}, x, b.floats(shape{1, 3}, 7, 8, 9))
	cat1 := b.add(graph.OpConcat, graph.Attr{Axis: 1}, x, b.floats(shape{2, 1}, 7, 8))
	rep0 := b.add(graph.OpRepeat, graph.Attr{Axis: 0, N: 2}, x)
	rep1 := b.add(graph.OpRepeat, graph.Attr{Axis: 1, N: 2}, x)
	sl := b.add(graph.OpSlice, graph.Attr{Bounds: []graph.Bound{{Start: 1, End: 2}, {Start: 1, End: 3}}}, x)
	one := b.op(graph.OpGather, x, b.ints(nil, 1))
	many := b.op(graph.OpGather, x, b.ints(shape{3}, 1, 0, 1))
	// Two batch rows: each selects from its own row of x.
	tk := b.op(graph.OpTake, x, b.ints(shape{2, 2}, 2, 0, 1, 1))
	out := b.op(graph.OpOuter, x, b.floats(shape{2, 2}, 1, 10, 100, 1000))
	mm := b.op(graph.OpMatMul, x, b.floats(shape{3, 2}, 1, 0, 0, 1, 1, 1))
	mv := b.op(graph.OpMatMul, x, b.floats(shape{3}, 1, 10, 100))
	batched := b.op(graph.OpMatMul, b.floats(shape{2, 1, 2}, 1, 2, 3, 4), b.floats(shape{2, 2, 1}, 5, 6, 7, 8))
	sum0 := b.add(graph.OpSum, graph.Attr{Axis: 0}, x)
	sum1 := b.add(graph.OpSum, graph.Attr{Axis: 1}, x)
	// Index order matters: (1e8 + 1) - 1e8 is 0 in float32.
	order := b.add(graph.OpSum, graph.Attr{Axis: 0}, b.floats(shape{3}, 1e8, 1, -1e8))
	v := b.run()

	wantF(t, "reshape", v[re], shape{3, 2}, 1, 2, 3, 4, 5, 6)
	wantF(t, "transpose", v[tr], shape{3, 2}, 1, 4, 2, 5, 3, 6)
	wantF(t, "transpose 3", v[rot], shape{2, 2, 2}, 0, 4, 1, 5, 2, 6, 3, 7)
	wantF(t, "concat 0", v[cat0], shape{3, 3}, 1, 2, 3, 4, 5, 6, 7, 8, 9)
	wantF(t, "concat 1", v[cat1], shape{2, 4}, 1, 2, 3, 7, 4, 5, 6, 8)
	wantF(t, "repeat 0", v[rep0], shape{4, 3}, 1, 2, 3, 1, 2, 3, 4, 5, 6, 4, 5, 6)
	wantF(t, "repeat 1", v[rep1], shape{2, 6}, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6)
	wantF(t, "slice", v[sl], shape{1, 2}, 5, 6)
	wantF(t, "gather scalar", v[one], shape{3}, 4, 5, 6)
	wantF(t, "gather", v[many], shape{3, 3}, 4, 5, 6, 1, 2, 3, 4, 5, 6)
	wantF(t, "take", v[tk], shape{2, 2}, 3, 1, 5, 5)
	wantF(t, "outer", v[out], shape{2, 3, 2}, 1, 10, 2, 20, 3, 30, 400, 4000, 500, 5000, 600, 6000)
	wantF(t, "matmul", v[mm], shape{2, 2}, 4, 5, 10, 11)
	wantF(t, "matmul vector", v[mv], shape{2}, 321, 654)
	wantF(t, "matmul batch", v[batched], shape{2, 1, 1}, 17, 53)
	wantF(t, "sum 0", v[sum0], shape{3}, 5, 7, 9)
	wantF(t, "sum 1", v[sum1], shape{2}, 6, 15)
	wantF(t, "sum order", v[order], shape{}, 0)

	if &v[one].f[0] != &v[x].f[3] {
		t.Error("gather with a scalar id copied the row")
	}
}

func TestTopKAndMask(t *testing.T) {
	b := newBuilder(t)
	x := b.floats(shape{2, 4}, 1, 3, 3, 2, 5, 5, 5, 5)
	top := b.add(graph.OpTopK, graph.Attr{K: 3}, x)
	ids := b.add(graph.OpTopK, graph.Attr{K: 2}, b.floats(shape{4}, 0, 9, 1, 9))
	mask := b.add(graph.OpMaskOf, graph.Attr{N: 5}, ids)
	v := b.run()
	wantI(t, "top_k ties", v[top], shape{2, 3}, 1, 2, 3, 0, 1, 2)
	wantI(t, "top_k", v[ids], shape{2}, 1, 3)
	if want := []bool{false, true, false, true, false}; !slices.Equal(v[mask].b, want) {
		t.Errorf("mask_of = %v, want %v", v[mask].b, want)
	}
}

func TestSoftmax(t *testing.T) {
	b := newBuilder(t)
	x := b.floats(shape{2, 3}, 1, 2, 3, 100, 100, 100)
	rows := b.add(graph.OpSoftmax, graph.Attr{Axis: 1}, x)
	cols := b.add(graph.OpSoftmax, graph.Attr{Axis: 0}, x)
	v := b.run()

	softmax := func(in ...float32) []float32 {
		high := slices.Max(in)
		out := make([]float32, len(in))
		var sum float32
		for i, x := range in {
			out[i] = float32(math.Exp(float64(x - high)))
			sum += out[i]
		}
		inv := float32(1) / sum
		for i := range out {
			out[i] *= inv
		}
		return out
	}
	wantF(t, "softmax 1", v[rows], shape{2, 3}, append(softmax(1, 2, 3), softmax(100, 100, 100)...)...)
	a, c, d := softmax(1, 100), softmax(2, 100), softmax(3, 100)
	wantF(t, "softmax 0", v[cols], shape{2, 3}, a[0], c[0], d[0], a[1], c[1], d[1])
}

// The operators with a named counterpart in nemotronh must give the same bits
// on random input.
func TestAgainstReference(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	const rows, n, m, groups = 3, 48, 20, 4
	for trial := range 20 {
		x := random(rng, rows*n, []float32{0.1, 1, 30}[trial%3])
		w := random(rng, n, 1)
		weight := random(rng, m*n, 1)

		b := newBuilder(t)
		px := b.param("x", x, rows, n)
		pw := b.param("w", w, n)
		pm := b.param("m", weight, m, n)
		silu := b.op(graph.OpSiLU, px)
		soft := b.op(graph.OpSoftplus, px)
		sig := b.op(graph.OpSigmoid, px)
		rms := b.add(graph.OpRMSNorm, graph.Attr{Eps: 1e-5, Groups: 1}, px, pw)
		grouped := b.add(graph.OpRMSNorm, graph.Attr{Eps: 1e-5, Groups: groups}, px, pw)
		// LinearF32 is x[t, k] * weight[o, k], one matmul per row here.
		var linear []graph.NodeID
		for r := range rows {
			linear = append(linear, b.op(graph.OpMatMul, pm, b.op(graph.OpGather, px, b.ints(nil, int32(r)))))
		}
		full := b.op(graph.OpMatMul, px, b.add(graph.OpTranspose, graph.Attr{Axes: []int{1, 0}}, pm))
		v := b.run()

		apply := func(fn func(float32) float32) []float32 {
			out := make([]float32, len(x))
			for i, e := range x {
				out[i] = fn(e)
			}
			return out
		}
		wantF(t, "silu", v[silu], shape{rows, n}, apply(nemotronh.SiLU)...)
		wantF(t, "softplus", v[soft], shape{rows, n}, apply(nemotronh.Softplus)...)
		wantF(t, "sigmoid", v[sig], shape{rows, n}, apply(nemotronh.Sigmoid)...)
		want := make([]float32, rows*n)
		nemotronh.RMSNormF32(x, w, want, rows, n, 1e-5)
		wantF(t, "rms_norm", v[rms], shape{rows, n}, want...)
		nemotronh.MambaRMSNormGatedF32(x, nil, w, want, rows, n, n/groups, 1e-5)
		wantF(t, "rms_norm grouped", v[grouped], shape{rows, n}, want...)
		out := make([]float32, rows*m)
		nemotronh.LinearF32(x, weight, nil, rows, n, m, out)
		for r, id := range linear {
			wantF(t, "matmul vector", v[id], shape{m}, out[r*m:(r+1)*m]...)
		}
		wantF(t, "matmul", v[full], shape{rows, m}, out...)
		if t.Failed() {
			t.Fatalf("trial %d", trial)
		}
	}
}

// Softmax, matmul, transpose, sum and elementwise operators over a history of
// length 1 and 3.
func TestBoundedAxis(t *testing.T) {
	b := newBuilder(t)
	s := b.state(graph.F32, true, 5, 2)
	row := b.op(graph.OpGather, b.param("rows", []float32{1, 2, 3, 4, 5, 6}, 3, 2), b.op(graph.OpToken))
	h := b.appendTo(s, row)
	tr := b.add(graph.OpTranspose, graph.Attr{Axes: []int{1, 0}}, h)
	score := b.op(graph.OpMatMul, h, b.floats(shape{2}, 1, 0))
	prob := b.add(graph.OpSoftmax, graph.Attr{Axis: 0}, score)
	mixed := b.op(graph.OpMatMul, tr, prob)
	gram := b.op(graph.OpMatMul, tr, h)
	doubled := b.add(graph.OpSum, graph.Attr{Axis: 0}, b.op(graph.OpMul, h, b.floats(nil, 2)))
	out := b.add(graph.OpConcat, graph.Attr{Axis: 0}, mixed,
		b.add(graph.OpConcat, graph.Attr{Axis: 0}, doubled, b.add(graph.OpReshape, graph.Attr{Shape: []int{4}}, gram)))
	p := b.program(out)
	state := p.NewState()

	// Length 1: the only probability is 1, so mixed is the row itself.
	if got, want := step(t, p, state, 0), []float32{1, 2, 2, 4, 1, 2, 2, 4}; !slices.Equal(got, want) {
		t.Errorf("length 1: %v, want %v", got, want)
	}
	step(t, p, state, 1)
	got := step(t, p, state, 2)
	// Scores 1, 3, 5.
	e := []float32{float32(math.Exp(-4)), float32(math.Exp(-2)), 1}
	inv := float32(1) / (e[0] + e[1] + e[2])
	var a, c float32
	for i, x := range []float32{1, 3, 5} {
		a += x * (e[i] * inv)
		c += (x + 1) * (e[i] * inv)
	}
	want := []float32{a, c, 18, 24, 35, 44, 44, 56}
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-6 {
			t.Fatalf("length 3: %v, want %v", got, want)
		}
	}
}

func TestBoundedLengthsMustAgree(t *testing.T) {
	for _, op := range []graph.Op{graph.OpAdd, graph.OpMatMul} {
		b := newBuilder(t)
		s := b.state(graph.F32, true, 4, 1)
		before := b.read(s)
		after := b.appendTo(s, b.floats(shape{1}, 1))
		if op == graph.OpAdd {
			b.add(op, graph.Attr{}, before, after)
		} else {
			b.op(op, b.add(graph.OpTranspose, graph.Attr{Axes: []int{1, 0}}, before), after)
		}
		p := b.program(-1)
		state := p.NewState()
		// The history before append has length 0, then the one after has 1: a
		// fixed axis of length 1 would broadcast, a bounded one must not.
		stepError(t, p, state, 0, ":3: "+op.String())
		if state.slots[s].shape[0] != 0 {
			t.Error("the failed step changed the state")
		}
	}
}

func TestRuntimeIDErrors(t *testing.T) {
	cases := map[string]func(b *builder){
		"gather": func(b *builder) { b.op(graph.OpGather, b.floats(shape{2}, 1, 2), b.op(graph.OpToken)) },
		"take":   func(b *builder) { b.op(graph.OpTake, b.floats(shape{2}, 1, 2), b.ints(shape{1}, 2)) },
		"mask_of": func(b *builder) {
			b.add(graph.OpMaskOf, graph.Attr{N: 2}, b.ints(shape{1}, -1))
		},
	}
	for name, build := range cases {
		b := newBuilder(t)
		build(b)
		p := b.program(-1)
		stepError(t, p, p.NewState(), 2, "grapheval: ", ":3: "+name)
	}
}

// expertGraph sums w * (fc[e] matmul (x + 1)) over the experts, with the order
// of ids and weights as given.
func expertGraph(b *builder, ids []int32, weights []float32) graph.NodeID {
	b.t.Helper()
	fc := b.param("fc", []float32{1, 0, 0, 1, 2, 0, 0, 2, 3, 0, 0, 3}, 3, 2, 2)
	x := b.floats(shape{2}, 4, 5)
	outside := b.op(graph.OpAdd, x, b.floats(nil, 1))
	list := b.ints(shape{len(ids)}, ids...)
	ws := b.floats(shape{len(weights)}, weights...)
	e := b.add(graph.OpRegionInput, graph.Attr{Index: 0})
	w := b.add(graph.OpRegionInput, graph.Attr{Index: 1})
	m := b.op(graph.OpGather, fc, e)
	y := b.op(graph.OpMul, w, b.op(graph.OpMatMul, m, outside))
	b.g.Regions = append(b.g.Regions, graph.Region{Inputs: []graph.NodeID{e, w}, Body: []graph.NodeID{e, w, m, y - 1, y}, Result: y})
	return b.add(graph.OpExpertSum, graph.Attr{Index: len(b.g.Regions) - 1}, list, ws)
}

func TestExpertSum(t *testing.T) {
	b := newBuilder(t)
	out := expertGraph(b, []int32{2, 0}, []float32{10, 1})
	p := b.program(out)
	if got, want := step(t, p, p.NewState(), 0), []float32{155, 186}; !slices.Equal(got, want) {
		t.Errorf("expert sum = %v, want %v", got, want)
	}

	// List order: 1e8 + 1 - 1e8 in float32 depends on it.
	for _, c := range []struct {
		weights []float32
		want    float32
	}{{[]float32{1e8, 1, -1e8}, 0}, {[]float32{1e8, -1e8, 1}, 5}} {
		b := newBuilder(t)
		p := b.program(expertGraph(b, []int32{0, 0, 0}, c.weights))
		if got := step(t, p, p.NewState(), 0); got[0] != c.want {
			t.Errorf("weights %v: %v, want %v first", c.weights, got, c.want)
		}
	}

	b = newBuilder(t)
	p = b.program(expertGraph(b, []int32{0, 3}, []float32{1, 1}))
	stepError(t, p, p.NewState(), 0, "9:3: gather", "id 3")
}

// The inner body reads the outer expert id, directly and through a node of the
// outer body.
func TestNestedExpertSum(t *testing.T) {
	b := newBuilder(t)
	table := b.floats(shape{3}, 1, 2, 3)
	outerIDs, outerWeights := b.ints(shape{2}, 1, 2), b.floats(shape{2}, 100, 1000)
	innerIDs, innerWeights := b.ints(shape{2}, 0, 1), b.floats(shape{2}, 1, 10)

	e := b.add(graph.OpRegionInput, graph.Attr{Index: 0})
	w := b.add(graph.OpRegionInput, graph.Attr{Index: 1})
	mine := b.op(graph.OpGather, table, e)
	ie := b.add(graph.OpRegionInput, graph.Attr{Index: 0})
	iw := b.add(graph.OpRegionInput, graph.Attr{Index: 1})
	theirs := b.op(graph.OpGather, table, ie)
	both := b.op(graph.OpAdd, theirs, mine)
	again := b.op(graph.OpGather, table, e)
	weighted := b.op(graph.OpMul, iw, b.op(graph.OpSub, b.op(graph.OpAdd, both, again), mine))
	b.g.Regions = append(b.g.Regions, graph.Region{Inputs: []graph.NodeID{ie, iw}, Body: []graph.NodeID{ie, iw, theirs, both, again, weighted - 2, weighted - 1, weighted}, Result: weighted})
	inner := b.add(graph.OpExpertSum, graph.Attr{Index: 0}, innerIDs, innerWeights)
	out := b.op(graph.OpMul, w, inner)
	b.g.Regions = append(b.g.Regions, graph.Region{Inputs: []graph.NodeID{e, w}, Body: []graph.NodeID{e, w, mine, inner, out}, Result: out})
	p := b.program(b.add(graph.OpExpertSum, graph.Attr{Index: 1}, outerIDs, outerWeights))

	// Expert 1: 1*(1+2) + 10*(2+2) = 43. Expert 2: 1*(1+3) + 10*(2+3) = 54.
	if got := step(t, p, p.NewState(), 0); !slices.Equal(got, []float32{100*43 + 1000*54}) {
		t.Errorf("nested sum = %v, want 58300", got)
	}
}

func TestLoadsEachWeightOnce(t *testing.T) {
	b := newBuilder(t)
	x := b.param("w", []float32{1, 2}, 2)
	y := b.add(graph.OpParam, graph.Attr{Index: 0})
	b.g.Params = append(b.g.Params, b.g.Params[0])
	z := b.add(graph.OpParam, graph.Attr{Index: 1})
	p := b.program(b.op(graph.OpAdd, x, b.op(graph.OpAdd, y, z)))
	s := p.NewState()
	step(t, p, s, 0)
	if got := step(t, p, s, 0); !slices.Equal(got, []float32{3, 6}) || b.w.loads["w"] != 1 {
		t.Errorf("output %v after %d loads", got, b.w.loads["w"])
	}
}

func TestNewErrors(t *testing.T) {
	for name, edit := range map[string]func(*builder){
		"missing": func(b *builder) { delete(b.w.values, "w") },
		"short":   func(b *builder) { b.w.values["w"] = []float32{1} },
		"invalid": func(b *builder) { b.g.Output = 9 },
	} {
		b := newBuilder(t)
		b.g.Output = b.param("w", []float32{1, 2}, 2)
		edit(b)
		if _, err := New(&b.g, &b.w); err == nil {
			t.Errorf("%s: want an error", name)
		}
	}
	if _, err := New(nil, nil); err == nil {
		t.Error("nil graph: want an error")
	}
}

// The window of a convolution with a kernel of 1 is an empty slice joined to
// the new column.
func TestZeroLengthAxis(t *testing.T) {
	b := newBuilder(t)
	x := b.floats(shape{2, 1}, 1, 2)
	empty := b.add(graph.OpSlice, graph.Attr{Bounds: []graph.Bound{{Start: 0, End: 2}, {Start: 1, End: 1}}}, x)
	nilConst := b.floats(shape{2, 0})
	window := b.add(graph.OpConcat, graph.Attr{Axis: 1}, empty, x)
	fromNil := b.add(graph.OpConcat, graph.Attr{Axis: 1}, nilConst, x)
	doubled := b.op(graph.OpMul, empty, b.floats(nil, 2))
	total := b.add(graph.OpSum, graph.Attr{Axis: 1}, doubled)
	product := b.op(graph.OpMatMul, empty, b.floats(shape{0}))
	prob := b.add(graph.OpSoftmax, graph.Attr{Axis: 1}, empty)
	norm := b.add(graph.OpRMSNorm, graph.Attr{Groups: 1}, b.floats(shape{0, 1}), b.floats(shape{1}, 1))
	v := b.run()
	wantF(t, "concat", v[window], shape{2, 1}, 1, 2)
	wantF(t, "concat nil", v[fromNil], shape{2, 1}, 1, 2)
	wantF(t, "mul", v[doubled], shape{2, 0})
	wantF(t, "sum", v[total], shape{2}, 0, 0)
	wantF(t, "matmul", v[product], shape{2}, 0, 0)
	wantF(t, "softmax", v[prob], shape{2, 0})
	wantF(t, "rms_norm", v[norm], shape{0, 1})
}
