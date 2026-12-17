package portable

import (
	"math"
	"testing"
)

func TestExecuteTiledMatMulParity(t *testing.T) {
	const m, n, k = 3, 5, 4
	a, b := make([]float32, m*k), make([]float32, k*n)
	for i := range a {
		a[i] = float32(i+1) / 7
	}
	for i := range b {
		b[i] = float32(i-2) / 9
	}
	got := make([]float32, m*n)
	ExecuteTiledMatMul(got, a, b, m, n, k)
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			want := float32(0)
			for q := 0; q < k; q++ {
				want += a[i*k+q] * b[q*n+j]
			}
			if math.Abs(float64(got[i*n+j]-want)) > 1e-6 {
				t.Fatalf("[%d,%d]: got %g want %g", i, j, got[i*n+j], want)
			}
		}
	}
}

func TestExecuteRMSNormParity(t *testing.T) {
	x := []float32{1, -2, 3, 4, 0, -1}
	w := []float32{.5, 2, -1}
	got := make([]float32, len(x))
	ExecuteRMSNorm(got, x, w, 2, 3, 1e-5)
	for r := 0; r < 2; r++ {
		sum := float32(0)
		for c := 0; c < 3; c++ {
			v := x[r*3+c]
			sum += v * v
		}
		inv := float32(1) / float32(math.Sqrt(float64(sum/3+1e-5)))
		for c := 0; c < 3; c++ {
			want := x[r*3+c] * inv * w[c]
			if math.Abs(float64(got[r*3+c]-want)) > 1e-6 {
				t.Fatalf("[%d,%d]: got %g want %g", r, c, got[r*3+c], want)
			}
		}
	}
}

func TestScheduleTiledMatMul(t *testing.T) {
	d := ScheduleTiledMatMul(2, 3, 4, 5, 7, 9, 4)
	if len(d) != 1 || d[0].X != 2 || d[0].Y != 2 || d[0].Set != 2 {
		t.Fatalf("unexpected dispatch: %#v", d)
	}
	if d[0].Params.Src != 3 || d[0].Params.Dst != 4 || d[0].Params.Width != 7 || d[0].Params.A != 5 || d[0].Params.B != 9 || d[0].Params.C != 4 {
		t.Fatalf("unexpected params: %#v", d[0].Params)
	}
	if ScheduleTiledMatMul(0, 0, 0, 1, 1, 1, 0) != nil {
		t.Fatal("accepted zero tile")
	}
}
func TestScheduleRMSNorm(t *testing.T) {
	d := ScheduleRMSNorm(1, 2, 3, 64, 8, 9, 1e-5)
	if len(d) != 1 || d[0].X != 8 || d[0].Y != 1 || d[0].Set != 1 {
		t.Fatalf("unexpected dispatch: %#v", d)
	}
	if d[0].Params.Src != 2 || d[0].Params.Dst != 3 || d[0].Params.Width != 64 || d[0].Params.Weights != 9 || d[0].Params.C != math.Float32bits(1e-5) {
		t.Fatalf("unexpected params: %#v", d[0].Params)
	}
	if ScheduleRMSNorm(0, 0, 0, 0, 1, 0, 0) != nil {
		t.Fatal("accepted zero width")
	}
}
