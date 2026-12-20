//go:build darwin && cgo

package metal

import "fmt"

// DecodeGreedyLoopedTokenSkipGPU is not available on Metal while the fused
// looped dispatch cannot omit individual physical layers safely.
func (m *RecurrentMoEResident) DecodeGreedyLoopedTokenSkipGPU(embedRow []float32, maxPass int, skipLayers []int) (int32, error) {
	if len(skipLayers) != 0 {
		return 0, fmt.Errorf("Metal looped decode does not support skipping physical layers")
	}
	return 0, fmt.Errorf("Metal looped greedy decode is unavailable")
}

func buildLoopedSkipMask(skipLayers []int) uint64 {
	var mask uint64
	for _, layer := range skipLayers {
		if layer >= 0 && layer < 64 {
			mask |= uint64(1) << uint(layer)
		}
	}
	return mask
}
