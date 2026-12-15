package eosruntime

import (
	"encoding/binary"
	"math"
	"testing"

	"m31labs.dev/eos/runtime/backend"
)

func TestRecurrentMoEHostTQ3PreparedProjection(t *testing.T) {
	const group = backend.RoutedTQ3GroupSize
	const rows, cols = 3, 2 * group
	const groupBytes = group * 3 / 8
	input := make([]float32, cols)
	for i := range input {
		input[i] = float32(i%29-14) / 29
	}
	queries := allocRecurrentMoETQ3Queries(cols / group)
	prepareRecurrentMoETQ3Queries(queries, input)
	packed := make([]byte, backend.ExpertTQ3.MatrixBytes(rows, cols))
	norms := packed[rows*cols*3/8:]
	for i := range rows * cols / group {
		weights := make([]float32, group)
		for j := range weights {
			weights[j] = float32((j*(i+3))%31-15) / float32(47+i)
		}
		norm := recurrentMoETQ3Quantizer.QuantizeTo(packed[i*groupBytes:(i+1)*groupBytes], weights)
		binary.LittleEndian.PutUint32(norms[i*4:], math.Float32bits(norm))
	}
	for _, normBytes := range []int{1, 4} {
		executor, err := NewRecurrentMoEHostTQ3(RecurrentMoETextConfig{NumLayers: 1, NumExperts: 1, ExpertsPerToken: 1,
			HiddenSize: cols, ExpertWidth: group}, func(int, int) (backend.Q4ExpertPage, error) { return backend.Q4ExpertPage{}, nil }, normBytes)
		if err != nil {
			t.Fatal(err)
		}
		var got [rows]float32
		executor.(*recurrentMoEHostTQ3).matVec(got[:], packed, queries)
		for row := range rows {
			var want float32
			for col := range cols / group {
				i := row*(cols/group) + col
				norm := math.Float32frombits(binary.LittleEndian.Uint32(norms[i*4:]))
				if normBytes == 1 {
					norm = float32(math.Exp2(math.Round(math.Log2(float64(norm))*8) / 8))
				}
				want += recurrentMoETQ3Quantizer.InnerProduct(packed[i*groupBytes:(i+1)*groupBytes], norm, input[col*group:(col+1)*group])
			}
			if math.Abs(float64(got[row]-want)) > 1e-5 || math.IsNaN(float64(got[row])) {
				t.Fatalf("norm bytes %d, row %d: got %g, want %g", normBytes, row, got[row], want)
			}
		}
	}
}
