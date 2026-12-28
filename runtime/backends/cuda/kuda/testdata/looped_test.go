// The generator runs these examples against the pure Go package built
// from looped.kd. Use exact inputs so reduction order cannot hide errors.
package looped

import (
	"math"
	"slices"
	"testing"
)

func TestConvolutionHistory(t *testing.T) {
	for _, n := range []int{0, 1, 3, 4, 17, 257} {
		out := make([]float32, n+1)
		out[n] = 1234567
		x, residual, history := make([]float32, n), make([]float32, n), make([]float32, n)
		h := make([]History3, n)
		t2, t4 := make([]Taps2, n), make([]Taps4, n)
		for i := range x {
			x[i] = float32(i + 1)
			residual[i] = float32(i - 5)
			history[i] = 4
			t2[i] = Taps2{2, -3}
			t4[i] = Taps4{2, 1, -1, 3}
			h[i] = History3{1, 2, 3}
		}
		EosSconv2Add(x, t2, history, residual, out[:n], 0.5)
		for i, v := range x {
			if out[i] != residual[i]+0.5*(8-2*v) || history[i] != v {
				t.Fatalf("two taps length %d row %d", n, i)
			}
		}
		EosSconv4Add(x, t4, h, residual, out[:n], 0.25)
		for i, v := range x {
			if out[i] != residual[i]+0.25*(1+4*v) || h[i] != (History3{2, 3, v}) {
				t.Fatalf("four taps length %d row %d", n, i)
			}
		}
		if out[n] != 1234567 {
			t.Fatal("wrote past the convolution output")
		}
	}
}

func TestAdamW(t *testing.T) {
	p := []float32{4, 4, 4}
	m, v := make([]float32, 3), make([]float32, 3)
	// At the first step, bias correction gives an adaptive term
	// of -1, 0 or 1. Zero denominator leaves just the weight decay.
	EosAdamw(p, []float32{-2, 0, 2}, m, v, 0.125, 0.5, 0.25, 0, 0.5, 0.5, 0.75)
	if !slices.Equal(p, []float32{3.875, 3.75, 3.625}) || !slices.Equal(m, []float32{-1, 0, 1}) || !slices.Equal(v, []float32{3, 0, 3}) {
		t.Fatalf("parameters %v first moment %v second moment %v", p, m, v)
	}
}

func TestProjections(t *testing.T) {
	const rows, cols = 17, 40
	out := make([]float32, rows+1)
	out[rows] = 42
	w4, x4 := make([]Vec4, rows*cols), make([]Vec4, cols)
	codes, x8 := make([]uint32, rows*cols), make([]Vec8, cols)
	scales := make([]float32, rows*cols/8)
	for j := range x4 {
		x4[j] = Vec4{1, 2, 3, 4}
		x8[j] = Vec8{1, 2, 3, 4, 5, 6, 7, 8}
	}
	for j := range w4 {
		w4[j] = Vec4{float32(j / cols), 4, 3, 2}
		if j/cols%2 == 0 {
			codes[j] = 0xfedcba98
		} else {
			codes[j] = 0x01234567
		}
		scales[j/8] = float32(j/8 + 1)
	}
	EosF32Matvec(w4, x4, out[:rows])
	for i := range rows {
		if out[i] != cols*float32(i+25) {
			t.Fatalf("float row %d got %g", i, out[i])
		}
	}
	EosQ4Matvec(codes, scales, x8, out[:rows])
	for i := range rows {
		// Five scales per row. The decoded weights are 0..7 or -1..-8.
		dot := float32(168)
		if i%2 != 0 {
			dot = -204
		}
		if out[i] != dot*cols*float32(i*5+3) {
			t.Fatalf("packed row %d got %g", i, out[i])
		}
	}
	if out[rows] != 42 {
		t.Fatal("wrote past the projection output")
	}
}

func TestExpertGate(t *testing.T) {
	const rows, cols = 17, 40
	gate, up := make([]uint32, rows*cols), make([]uint32, rows*cols)
	gs, us := make([]float32, len(gate)/8), make([]float32, len(up)/8)
	x := make([]Vec8, cols)
	for j := range x {
		x[j] = Vec8{1, -2, 3, -4, -5, 6, -7, 8}
	}
	for i := range gate {
		gate[i] = uint32(i+3) * 2654435761
		up[i] = uint32(i+5) * 0x37a26717
		gs[i/8], us[i/8] = float32(i/8%5+1)/512, float32(i/8%7+1)/128
	}
	a, b, y := make([]float32, rows), make([]float32, rows), make([]float32, rows+1)
	y[rows] = 123
	EosQ4Matvec(gate, gs, x, a)
	EosQ4Matvec(up, us, x, b)
	EosQ4Gate(gate, gs, up, us, x, y[:rows])
	for i, g := range a {
		want := float64(b[i]) * float64(g) / (1 + math.Exp(-float64(g)))
		if diff := math.Abs(float64(y[i]) - want); math.IsNaN(diff) || diff > 2e-6*math.Max(1, math.Abs(want)) {
			t.Fatalf("row %d: got %g want %g", i, y[i], want)
		}
	}
	if y[rows] != 123 {
		t.Fatal("wrote past expert activation")
	}
}

func TestNormalization(t *testing.T) {
	for _, n := range []int{1, 3, 255, 256, 257, 896} {
		x, w, y := make([]Vec4, n), make([]Vec4, n), make([]Vec4, n)
		for i := range x {
			x[i] = Vec4{1, -1, -1, 1}
			w[i] = Vec4{1, 2, 3, 4}
		}
		EosRms4(x, w, y, float32(n*4), 3)
		for i, v := range y {
			if v != (Vec4{0.5, -1, -1.5, 2}) {
				t.Fatalf("length %d row %d got %v", n, i, v)
			}
		}
		delta := make([]Vec4, n)
		for i := range delta {
			delta[i] = Vec4{-3, -1, 3, 1}
		}
		EosAddRms4(x, delta, w, y, float32(n*4), 12)
		for i, v := range y {
			if x[i] != (Vec4{-2, -2, 2, 2}) || v != (Vec4{-0.5, -1, 1.5, 2}) {
				t.Fatalf("residual length %d row %d got %v, normalized %v", n, i, x[i], v)
			}
		}
		clear(x)
		EosRms4(x, w, y, float32(n*4), 0)
		for i, v := range y {
			if v != (Vec4{}) {
				t.Fatalf("zero input length %d row %d got %v", n, i, v)
			}
		}
	}
}

func TestWords(t *testing.T) {
	src := []uint32{0, 0x80000000, 0x7fc00001, 0xdeadbeef, 0xffffffff}
	dst := make([]uint32, len(src)+1)
	dst[len(src)] = 123
	EosCopyWords(src, dst[:len(src)])
	if !slices.Equal(src, dst[:len(src)]) {
		t.Fatalf("copy changed bits %x", dst)
	}
	EosFillWords(dst[:len(src)], 0xffffffff)
	for i, v := range dst[:len(src)] {
		if v != 0xffffffff {
			t.Fatalf("word %d got %#x", i, v)
		}
	}
	if dst[len(src)] != 123 {
		t.Fatal("wrote past the last word")
	}
}

func TestKVHeads(t *testing.T) {
	x := []float32{3, 4}
	ones, twos := []float32{1, 1}, []float32{2, 2}
	out := []float32{0, 0, 999}
	check := func(name string, a, b float32) {
		t.Helper()
		if !slices.Equal(out, []float32{a, b, 999}) {
			t.Fatalf("%s: got %v, want [%g %g 999]", name, out, a, b)
		}
		clear(out[:2])
	}
	EosKvDynamic1(x, ones, []float32{0}, out[:2], 0.5, 0, 2, 0, 2.5)
	clip := float32(2.5) / (float32(5) + float32(1e-6))
	check("dynamic1 clip", 3*clip, 4*clip)
	for _, static := range []bool{false, true} {
		state := []float32{1, -2}
		if static {
			EosKvStatic2(x, []Taps2{{1, 2}, {1, 2}}, state, out[:2], 1, 1, 2, 0, 0)
		} else {
			EosKvDynamic2(x, ones, twos, []Lag2{{1, -1}}, state, out[:2], 1, 1, 2, 0, 0)
		}
		check("two-tap RMS", 1, 1)
		if !slices.Equal(state, x) {
			t.Fatalf("static=%t: two-tap history %v", static, state)
		}

		h := []History3{{1, 2, 3}, {-2, 0, 7}}
		if static {
			EosKvStatic4(x, []Taps4{{3, 2, 1, 2}, {3, 2, 1, 2}}, h, out[:2], 0.5, 0, 2, 0, 0)
		} else {
			EosKvDynamic4(x, ones, twos, ones, ones, []Lag4{{1, -1, 1, 2}}, h, out[:2], 0.5, 0, 2, 0, 0)
		}
		check("four-tap residual", 9.5, 6.5)
		if !slices.Equal(h, []History3{{2, 3, 3}, {0, 7, 4}}) {
			t.Fatalf("static=%t: four-tap history %v", static, h)
		}
	}
}

func TestAdvance(t *testing.T) {
	counter := []uint32{0, 1, 0x7fffffff, 0xfffffffe, 0xffffffff, 0x12345678}
	EosAdvance(counter[:0])
	EosAdvance(counter[:5])
	if !slices.Equal(counter, []uint32{1, 2, 0x80000000, 0xffffffff, 0, 0x12345678}) {
		t.Fatalf("incremented words %x", counter)
	}
}

func TestRouterBias(t *testing.T) {
	base := []float32{1 << 24, math.Float32frombits(1 << 31)}
	first := []float32{-1 << 24, 0}
	second := []float32{1, -1}
	for n, want := range [][]float32{base, {0, 0}, {1, -1}} {
		out := []float32{99, 99, 99}
		EosRouterBias(base, first, second, out[:2], float32(n))
		if math.Float32bits(out[0]) != math.Float32bits(want[0]) || math.Float32bits(out[1]) != math.Float32bits(want[1]) || out[2] != 99 {
			t.Fatalf("count=%d got %v want %v", n, out, want)
		}
	}
}

func TestLowRankProjection(t *testing.T) {
	tmp := []float32{0, 0, 31}
	EosLoraInput([]float32{1, 2, 3, 4, 5, 6}, []float32{1, -1, 2}, tmp[:2])
	if !slices.Equal(tmp, []float32{5, 11, 31}) {
		t.Fatalf("input product %v", tmp)
	}
	out := []float32{1, 2, 3, 33}
	EosLoraOutput([]float32{1, 1, -1, 1, 1, -1}, tmp[:2], out[:3], 0.5)
	if !slices.Equal(out, []float32{9, 5, 0, 33}) {
		t.Fatalf("output product %v", out)
	}
	EosLoraOutput([]float32{1 << 25, -1 << 25, 1}, []float32{1, 1, 1}, out[:1], 1)
	if out[0] != 10 {
		t.Fatalf("rank order: %v", out)
	}
}

func TestQ4LowRankProjection(t *testing.T) {
	a := make([]uint32, 32)
	a[0], a[8], a[16], a[24] = 9, 15, 0, 9
	x := make([]float32, 128)
	x[0], x[64] = 0.5, 2
	tmp := make([]float32, 8)
	EosLoraInputQ4(a, []float32{1, 2, 3, 4}, x, tmp[:2])
	if tmp[0] != 28.5 || tmp[1] != -4 || tmp[2] != 0 {
		t.Fatalf("rank buffer %v", tmp)
	}
	out := []float32{1, 2, 42}
	EosLoraOutputQ4([]uint32{0x79, 0xa8}, []float32{2, 3}, tmp, out[:2], 0.5)
	if out[0] != 33.5 || out[1] != -10 || out[2] != 42 {
		t.Fatalf("output %v", out)
	}
}

func TestBF16LowRankProjection(t *testing.T) {
	tmp := []float32{0, 0, 31}
	EosLoraInputBf16([]uint16{0x3f80, 0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0}, []float32{1, -1, 2}, tmp[:2])
	if !slices.Equal(tmp, []float32{5, 11, 31}) {
		t.Fatalf("input product %v", tmp)
	}
	out := []float32{1, 2, 3, 33}
	EosLoraOutputBf16([]uint16{0x3f80, 0x3f80, 0xbf80, 0x3f80, 0x3f80, 0xbf80}, tmp[:2], out[:3], 0.5)
	if !slices.Equal(out, []float32{9, 5, 0, 33}) {
		t.Fatalf("output product %v", out)
	}
	for _, w := range []uint16{1, 0x8001, 0x3f81, 0xbf81} {
		EosLoraInputBf16([]uint16{w}, []float32{1}, tmp[:1])
		if math.Float32bits(tmp[0]) != uint32(w)<<16 {
			t.Fatalf("%04x expanded to %08x", w, math.Float32bits(tmp[0]))
		}
	}
}

// A rounded multiply followed by add gives zero here. The routed CUDA
// kernel keeps the exact product until the addition.
func TestExpertMix(t *testing.T) {
	experts := []float32{-1, 2, 1 + 0x1p-23, 0}
	coeff := []float32{1, 1 - 0x1p-23}
	residual := []float32{0, 1}
	state := []float32{0, 4, 31}
	out := []float32{0, 0, 33}
	EosMoeSconv2Add(experts, coeff, []Taps2{{1, 1}, {1, 1}}, state[:2], residual, out[:2], 0.5)
	if !slices.Equal(state, []float32{-0x1p-46, 2, 31}) || !slices.Equal(out, []float32{-0x1p-46, 5, 33}) {
		t.Fatalf("two taps: state=%v outputs=%v", state, out)
	}
	h := []History3{{1, 2, 3}, {2, 3, 4}}
	EosMoeSconv4Add(experts, coeff, []Taps4{{1, 1, 1, 1}, {1, 1, 1, 1}}, h, residual, out[:2], 0.5)
	if !slices.Equal(h, []History3{{2, 3, -0x1p-46}, {3, 4, 2}}) || !slices.Equal(out, []float32{3, 7.5, 33}) {
		t.Fatalf("four taps: state=%v outputs=%v", h, out)
	}
}
