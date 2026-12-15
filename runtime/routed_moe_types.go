package eosruntime

import (
	"encoding/binary"
	"math"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

// Default Q4 group size.
const DefaultQ4GroupSize = RecurrentMoEQ4GroupSize

// Generic tensor slice reader.
type TensorSliceReader = RecurrentMoETensorReader

// Generic packed expert reader.
type PackedExpertReader = RecurrentMoEPackedExpertReader

// Generic vocab head executor.
type VocabHeadExecutor = RecurrentMoEVocabHead

// Default TQ3 specification.
func DefaultTQ3Spec() turboquant.QuantizerSpec { return RecurrentMoETQ3Spec() }

// Packs routed expert weights.
func PackRoutedExpertWeights(t SafeTensorData, rows, cols int, packing backend.ExpertPacking) ([]byte, error) {
	return PackRecurrentMoEExpertWeights(t, rows, cols, packing)
}

// Reads one tensor slice.
func readTensorSlice(read TensorSliceReader, name string, row *int64, dims ...int64) ([]float32, error) {
	return recurrentMoETensor(read, name, row, dims...)
}

// Decodes float tensor values.
func decodeFloatValues(t SafeTensorData) ([]float32, error) { return decodeSafeTensorFloat32Values(t) }

// Generic TQ3 quantizer handle.
var routedTQ3Quantizer = recurrentMoETQ3Dot

// Computes one routed TQ3 dot.
func routedTQ3Dot(input []turboquant.PreparedQuery, packed []byte, scale float32, rows, cols int, logNorms []float32, compact bool) float32 {
	const groupBytes = backend.RoutedTQ3GroupSize * 3 / 8
	groups := len(input)
	if groups == 0 || len(packed) == 0 {
		return 0
	}
	codesPerRow := groups * groupBytes
	normsPerRow := groups * 4
	if len(packed) < codesPerRow+normsPerRow {
		return 0
	}
	codes := packed[:codesPerRow]
	normOffset := codesPerRow
	if rows > 1 && len(packed) >= rows*codesPerRow+rows*normsPerRow {
		normOffset = rows * codesPerRow
	}
	norms := packed[normOffset : normOffset+normsPerRow]
	var sum float32
	for group, query := range input {
		norm := math.Float32frombits(binary.LittleEndian.Uint32(norms[group*4:]))
		if norm == 0 {
			continue
		}
		if compact {
			index := int(math.Round(math.Log2(float64(norm))*8)) + 129
			if index < 1 || index >= len(logNorms) {
				norm = float32(math.NaN())
			} else {
				norm = logNorms[index]
			}
		}
		value := turboquant.IPQuantized{MSE: codes[group*groupBytes : (group+1)*groupBytes], Norm: norm}
		sum += routedTQ3Quantizer.InnerProductPreparedTrusted(value, query)
	}
	if scale != 0 {
		sum *= scale
	}
	return sum
}
