package mistral

import (
	"errors"
	"math"
	"testing"
)

func checkGDP(t *testing.T, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("got %d values, want %d", len(got), len(want))
	}
	for i, x := range got {
		if !finite(x) || math.Abs(float64(x-want[i])) > 2e-5 {
			t.Fatalf("element %d of %v, want %v", i, got, want)
		}
	}
}

func gdpVector(n, seed int) []float32 {
	x := make([]float32, n)
	for i := range x {
		x[i] = float32((i*7+seed*5)%17-8) / 8
	}
	return x
}

func gdpToken(g *nanoGDP, token int) ([]float32, error) {
	return g.step(gdpVector(6, token), gdpVector(18, token+1), gdpVector(12, token+2),
		gdpVector(6, token+3), gdpVector(2, token+4), gdpVector(4, token+5),
		gdpVector(24, 10), gdpVector(72, 11), gdpVector(48, 12),
		gdpVector(2, 20), gdpVector(2, 21), gdpVector(4, 22), 1e-5)
}

func TestNanoGDPMultistep(t *testing.T) {
	g, err := newNanoGDP(2, 3, 2, 3, 4)
	if err != nil {
		t.Fatal(err)
	}
	// Scalar float64 reference, convolving the full token prefix for each
	// channel and applying S += beta*k*(v-k^T*S) separately for each step.
	// Six tokens cover both zero padding and eviction from the four-tap window.
	want := [][]float32{
		{0, 1.135281149, -0.1863265875, -0.6431866338},
		{0, -0.9393095075, 0.02125164716, 0.6852199136},
		{0, 0, -0.5280358346, -0.06335410535},
		{0, 0.7852785128, -0.4468385125, -0.3739614614},
		{0, -1.228492686, 0, 0.7036389732},
		{0, 0.07752568388, 0.4840722068, 0.2840622032},
	}
	for token, expected := range want {
		got, err := gdpToken(g, token)
		if err != nil {
			t.Fatal(err)
		}
		checkGDP(t, got, expected)
	}
	checkGDP(t, g.state, []float32{
		0.008874865533, -0.05377458816, 0.02340865249, 0.01913177642, 0.2269369492, -0.1395967499,
		-0.547697191, -0.08667346965, 0.1201204128, -0.4485491191, -0.3025821109, -0.06002286099,
	})
	g.reset()
	for _, x := range [][]float32{g.qHist, g.kHist, g.vHist, g.state} {
		checkGDP(t, x, make([]float32, len(x)))
	}
	got, err := gdpToken(g, 0)
	if err != nil {
		t.Fatal(err)
	}
	checkGDP(t, got, want[0])
}

func TestNanoGDPDeviceHandoff(t *testing.T) {
	g, err := newNanoGDP(2, 3, 2, 3, 4)
	if err != nil {
		t.Fatal(err)
	}
	called := false
	g.recur = func(q, k, v, beta, decay []float32) ([]float32, error) {
		called = true
		checkGDP(t, q, []float32{0.994028247, -0.1090957466, 0, 0.8409498627, 0.4951403214, 0.2182316968})
		checkGDP(t, k, []float32{
			0, -0.6461349895, -0.763211427, -0.02934618963, -0.9746320548, -0.2218486554,
			-0.1730236208, 0.9778366617, 0.1178665351, 0.8830932364, -0.2328379518, 0.4073291494,
			0.5795533376, 0.7865433567, -0.2131911644, 0, 0.9999973219, 0,
		})
		checkGDP(t, v, []float32{
			0.08421612823, 0.06640117167, 0.05767524474, 0.222249975, 0.06640117167, -0.152750025,
			-0.1373849234, 0, 0.6175618994, -0.04467934229, -0.1094558748, -0.2241635153,
		})
		checkGDP(t, beta, []float32{0.7057850278, 0.4073334, 0.6224593312, 0.3208213008, 0.5312093734, 0.7310585786})
		checkGDP(t, decay, []float32{0.5464314307, 0.5119784893})
		return []float32{0.08083629, 0.016698733, -0.046383243, -0.05893657}, nil
	}
	got, err := gdpToken(g, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !called || g.state != nil {
		t.Fatal("expected device recurrence without CPU state")
	}
	checkGDP(t, got, []float32{0, 1.135281149, -0.1863265875, -0.6431866338})
	failure := errors.New("device error")
	g.recur = func(q, k, v, beta, decay []float32) ([]float32, error) { return nil, failure }
	if _, err := gdpToken(g, 1); !errors.Is(err, failure) {
		t.Fatalf("got %v, want device error", err)
	}
	g.reset()
	g.recur = func(q, k, v, beta, decay []float32) ([]float32, error) { return []float32{1}, nil }
	if _, err := gdpToken(g, 0); err == nil {
		t.Fatal("accepted short device output")
	}
}

func TestNanoGDPRejectsBadInputs(t *testing.T) {
	for _, dims := range [][5]int{{1, 1, 1, 0, 1}, {1, math.MaxInt, 2, 1, 1}, {1, 1, 1, math.MaxInt, 4}} {
		if _, err := newNanoGDP(dims[0], dims[1], dims[2], dims[3], dims[4]); err == nil {
			t.Fatalf("accepted dimensions %v", dims)
		}
	}
	g, err := newNanoGDP(1, 2, 1, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	call := func(q, wk, wv, decay []float32, eps float64) error {
		_, err := g.step(q, []float32{1, 0, 0, 1}, []float32{1, 2}, []float32{0, 0}, decay, []float32{1},
			[]float32{1, 1}, wk, wv, []float32{0}, []float32{0}, []float32{1}, eps)
		return err
	}
	q, wk, wv, decay := []float32{1, 1}, []float32{1, 1, 1, 1}, []float32{1, 1}, []float32{0}
	if call(q, wk[:2], wv, decay, 1e-6) == nil || call(q, wk, wv[:1], decay, 1e-6) == nil || call(q, wk, wv, []float32{0, 1}, 1e-6) == nil {
		t.Fatal("accepted shared step filters or per-step decay")
	}
	if call([]float32{float32(math.NaN()), 1}, wk, wv, decay, 1e-6) == nil || call(q, wk, wv, decay, 0) == nil {
		t.Fatal("accepted nonfinite input or invalid epsilon")
	}
	if err := call(q, wk, wv, decay, 1e-6); err != nil {
		t.Fatal(err)
	}
	if allocs := testing.AllocsPerRun(100, func() {
		if err := call(q, wk, wv, decay, 1e-6); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("warm step allocated %.1f times", allocs)
	}
}

func BenchmarkNanoGDP(b *testing.B) {
	g, err := newNanoGDP(24, 128, 64, 3, 4)
	if err != nil {
		b.Fatal(err)
	}
	q, k, v := gdpVector(3072, 0), gdpVector(9216, 1), gdpVector(4608, 2)
	beta, decay, gate := gdpVector(72, 3), gdpVector(24, 4), gdpVector(1536, 5)
	wq, wk, wv := gdpVector(3072*4, 10), gdpVector(9216*4, 11), gdpVector(4608*4, 12)
	aLog, dtBias, norm := gdpVector(24, 20), gdpVector(24, 21), gdpVector(1536, 22)
	run := func() {
		if _, err := g.step(q, k, v, beta, decay, gate, wq, wk, wv, aLog, dtBias, norm, 1e-5); err != nil {
			b.Fatal(err)
		}
	}
	run()
	b.ReportAllocs()
	for b.Loop() {
		run()
	}
}
