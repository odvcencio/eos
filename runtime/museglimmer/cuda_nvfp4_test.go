package museglimmer

import (
	"math"
	"math/rand"
	"testing"
)

func TestNVFP4QuantizeRoundTrip(t *testing.T) {
	x := make([]float32, 32)
	for i := range x {
		x[i] = float32(i-16) / 4
	}
	c, s, g, e := QuantizeNVFP4CPU(x, 2, 16)
	if e != nil {
		t.Fatal(e)
	}
	y, e := DequantNVFP4(c, s, g, 2, 16)
	if e != nil {
		t.Fatal(e)
	}
	for i := range x {
		if math.Abs(float64(x[i]-y[i])) > 1.6 {
			t.Fatalf("element %d: %v vs %v", i, x[i], y[i])
		}
	}
}

func TestCUDANVFP4SM120Parity(t *testing.T) {
	info, e := QueryCUDAHardware(0)
	if e != nil || !info.Available || info.SMMajor < 12 {
		t.Skipf("SM120 CUDA unavailable: %v (%+v)", e, info)
	}
	runner, e := NewCUDANVFP4Runner(0)
	if e != nil {
		t.Fatal(e)
	}
	defer runner.Close()

	const rows, cols, tokens = 64, 128, 4
	rng := rand.New(rand.NewSource(42))
	wF32 := make([]float32, rows*cols)
	xF32 := make([]float32, tokens*cols)
	for i := range wF32 {
		wF32[i] = float32(rng.NormFloat64() * 0.3)
	}
	for i := range xF32 {
		xF32[i] = float32(rng.NormFloat64() * 0.5)
	}
	wc, ws, wg, e := QuantizeNVFP4CPU(wF32, rows, cols)
	if e != nil {
		t.Fatal(e)
	}
	got, e := runner.MatMul(wc, ws, wg, xF32, rows, cols, tokens)
	if e != nil {
		t.Fatal(e)
	}
	wDeq, e := DequantNVFP4(wc, ws, wg, rows, cols)
	if e != nil {
		t.Fatal(e)
	}
	want := make([]float32, tokens*rows)
	for tk := 0; tk < tokens; tk++ {
		for r := 0; r < rows; r++ {
			acc := 0.0
			for c := 0; c < cols; c++ {
				acc += float64(wDeq[r*cols+c]) * float64(xF32[tk*cols+c])
			}
			want[tk*rows+r] = float32(acc)
		}
	}
	var dot, ng, nw float64
	for i := range want {
		dot += float64(got[i]) * float64(want[i])
		ng += float64(got[i]) * float64(got[i])
		nw += float64(want[i]) * float64(want[i])
	}
	cos := dot / (math.Sqrt(ng) * math.Sqrt(nw))
	if cos < 0.98 {
		t.Fatalf("SM120 NVFP4 MatMul cosine = %.6f, want >= 0.98", cos)
	}
	t.Logf("device=%s sm_%d%d cosine=%.6f free=%.2fGiB/%.2fGiB",
		info.DeviceName, info.SMMajor, info.SMMinor, cos,
		float64(info.FreeVRAMBytes)/(1<<30), float64(info.TotalVRAMBytes)/(1<<30))

	if _, e = runner.BenchmarkGlimmerLayer(256, 512, 1, 3); e != nil {
		t.Fatal(e)
	}
}
