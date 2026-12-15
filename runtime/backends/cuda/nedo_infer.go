package cuda

import (
	"fmt"
	"math"

	"m31labs.dev/eos/runtime/nedo"
)

// Keep device-side indexing in range, including the wide 4*H projection.
func checkNeDOMesh(cfg nedo.Config, rowPtr, colIdx []uint32) error {
	n := len(rowPtr) - 1
	if n < 1 || n > math.MaxInt32/max(cfg.InputDim, 4*cfg.LatentDim) || len(colIdx) > math.MaxInt32-n-1 {
		return fmt.Errorf("cuda nedo: unsupported mesh dimensions")
	}
	if rowPtr[0] != 0 || int(rowPtr[n]) != len(colIdx) {
		return fmt.Errorf("cuda nedo: invalid CSR endpoints")
	}
	for i := range n {
		if rowPtr[i] > rowPtr[i+1] {
			return fmt.Errorf("cuda nedo: invalid CSR row %d", i)
		}
	}
	for i, j := range colIdx {
		if uint64(j) >= uint64(n) {
			return fmt.Errorf("cuda nedo: invalid CSR neighbor %d at %d", j, i)
		}
	}
	return nil
}
