//go:build darwin && cgo

package metal

import "fmt"

// DecodeGreedyLoopedTokenSkipGPU forwards zero-skip calls directly to
// ForwardLoopedTokenGPU while returning an unsupported error for nonempty skip lists.
func (m *RecurrentMoEResident) DecodeGreedyLoopedTokenSkipGPU(embedRow []float32, maxPass int, skipLayers []int) (int32, error) {
	if len(skipLayers) != 0 {
		return 0, fmt.Errorf("Metal looped decode does not support skipping physical layers")
	}
	return m.ForwardLoopedTokenGPU(embedRow, false, nil, maxPass)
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
