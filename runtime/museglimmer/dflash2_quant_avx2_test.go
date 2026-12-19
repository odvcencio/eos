package museglimmer

import (
	"math"
	"math/rand"
	"testing"
	"time"
)

func TestDFlash2AVX2Int8ParityAndBench(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	// 1) Odd-length parity vs scalar reference.
	for _, n := range []int{0, 1, 3, 7, 8, 9, 15, 16, 31, 32, 33, 63, 64, 137, 2048, 6656} {
		q := make([]int8, n)
		x := make([]float32, n)
		for i := 0; i < n; i++ {
			q[i] = int8(rng.Intn(255) - 127)
			x[i] = float32(rng.NormFloat64() * 0.5)
		}
		ref := dotInt8F32Scalar(q, x)
		got := dotInt8F32(q, x)
		diff := math.Abs(float64(ref - got))
		tol := 1e-4 * (1.0 + math.Abs(float64(ref)))
		if diff > tol {
			t.Fatalf("n=%d ref=%.6f got=%.6f diff=%.6e > tol=%.6e", n, ref, got, diff, tol)
		}
	}

	// 2) Multi-core DFlash-2 shape benchmark (AVX2+FMA vs scalar).
	shapes := []struct {
		name       string
		rows, cols int
	}{
		{"qkv_2048x2048", 2048, 2048},
		{"tap_2048x6656", 2048, 6656},
		{"mlp_6144x2048", 6144, 2048},
		{"mlp_2048x6144", 2048, 6144},
	}
	for _, sh := range shapes {
		w := make([]float32, sh.rows*sh.cols)
		x := make([]float32, sh.cols)
		for i := range w {
			w[i] = float32(rng.NormFloat64() * 0.02)
		}
		for i := range x {
			x[i] = float32(rng.NormFloat64() * 0.5)
		}
		ql, err := QuantizeLinearCPU(w, nil, sh.rows, sh.cols, 8)
		if err != nil {
			t.Fatalf("quantize %s: %v", sh.name, err)
		}
		outScalar := make([]float32, sh.rows)
		outFast := make([]float32, sh.rows)
		for r := 0; r < sh.rows; r++ {
			outScalar[r] = dotInt8F32Scalar(ql.Q8[r*sh.cols:(r+1)*sh.cols], x) * ql.Scales[r]
		}
		ql.MatVec(x, outFast)
		var dot, n1, n2 float64
		for r := 0; r < sh.rows; r++ {
			dot += float64(outScalar[r]) * float64(outFast[r])
			n1 += float64(outScalar[r]) * float64(outScalar[r])
			n2 += float64(outFast[r]) * float64(outFast[r])
		}
		cos := dot / (math.Sqrt(n1) * math.Sqrt(n2))
		if cos < 0.999999 {
			t.Fatalf("%s cos=%.8f < 0.999999", sh.name, cos)
		}

		// Warmup + timed 40 iters.
		for i := 0; i < 5; i++ {
			ql.MatVec(x, outFast)
		}
		const iters = 40
		t0 := time.Now()
		for i := 0; i < iters; i++ {
			ql.MatVec(x, outFast)
		}
		ms := float64(time.Since(t0)) / float64(time.Millisecond) / iters
		bw := float64(ql.ByteSize()) / (ms * 1e6)
		t.Logf("%-15s INT8 AVX2: %.3f ms/matvec (%.1f GB/s, %.2f MiB, cos=%.8f)",
			sh.name, ms, bw, float64(ql.ByteSize())/(1024*1024), cos)
	}
}
