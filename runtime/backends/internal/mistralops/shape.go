// Package mistralops checks the shared Mistral matvec ABI before GPU dispatch.
package mistralops

import (
	"fmt"
	"math"
)

// Validate bounds device indices and requires an exact allocation match. FP4
// payloads have all groups of codes followed by all groups of scale bytes.
func Validate(size, format, rows, cols, groups int, gain float32, n int) error {
	if size <= 0 || size > math.MaxInt32 || groups < 1 || groups > 65535 ||
		rows < 1 || rows > 1<<20/groups || cols < 1 || cols > 1<<20/groups || n != groups*cols {
		return fmt.Errorf("invalid Mistral projection size, geometry or input")
	}
	var stride int
	switch format {
	case 0:
		stride = cols * 4
	case 1, 2:
		stride = cols * 2
	case 3:
		if !(gain > 0) || math.IsInf(float64(gain), 0) {
			return fmt.Errorf("invalid NVFP4 multiplier")
		}
		stride = (cols+1)/2 + (cols+15)/16
	case 4:
		stride = (cols+1)/2 + (cols+31)/32
	default:
		return fmt.Errorf("unknown Mistral format %d", format)
	}
	if int64(stride)*int64(rows*groups) != int64(size) {
		return fmt.Errorf("Mistral weight buffer size mismatch")
	}
	return nil
}

func Check(out []float32) error {
	for _, v := range out {
		if !(v >= -math.MaxFloat32 && v <= math.MaxFloat32) {
			return fmt.Errorf("Mistral projection has invalid scales or nonfinite output")
		}
	}
	return nil
}
