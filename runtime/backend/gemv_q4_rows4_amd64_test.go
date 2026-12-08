//go:build amd64

package backend

import (
	"math"
	"math/rand"
	"testing"
)

func TestQ4FourRowsMatchTwoRows(t *testing.T) {
	if !simdAVX2FMA {
		t.Skip("requires AVX2 and FMA")
	}
	const rows = 11
	const cols = 2048
	const groups = cols / 64
	rng := rand.New(rand.NewSource(42))
	codes, scales, input := make([]byte, rows*cols/2), make([]float32, rows*groups), make([]float32, cols)
	bias := make([]float32, rows)
	_, _ = rng.Read(codes)
	for i := range scales {
		scales[i] = rng.Float32() * 0.125
	}
	for i := range input {
		input[i] = 2*rng.Float32() - 1
	}
	clear(input[64:128])
	for i := range bias {
		bias[i] = rng.Float32() - 0.5
	}
	var activation q4QuantScratch
	quantizeXForQ4(input, 64, &activation)
	got := make([]float32, rows)
	matVecQ4SIMDRange(got, codes, scales, activation.xEven, activation.xOdd, activation.xScales, activation.xSums, bias, 0, rows, cols, 64)
	for row := range rows {
		w, s := &codes[row*cols/2], &scales[row*groups]
		var pair [2]float32
		q4GroupDotRows2AVX2(w, w, s, s, &activation.xEven[0], &activation.xOdd[0], &activation.xScales[0], &activation.xSums[0], groups, &pair[0])
		want := pair[0] + bias[row]
		if math.Float32bits(got[row]) != math.Float32bits(want) {
			t.Fatalf("row %d: got %g (%08x), want %g (%08x)", row, got[row], math.Float32bits(got[row]), want, math.Float32bits(want))
		}
	}
}
