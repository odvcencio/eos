package moecache

import (
	"fmt"
	"math"
)

// UniformSlots sizes a fixed-address cache with the same number of slots in
// every spilled layer. Each nonzero entry contains the bytes of one expert's
// spilled projections in that layer. Fully resident layers use no slot tags.
// Set minSlots == maxSlots to check a requested slot count without shrinking it.
func UniformSlots(budgetBytes, fixedBytes, tagBytes uint64, layerBytes []uint64, minSlots, maxSlots int) (int, error) {
	if minSlots < 1 || maxSlots < minSlots {
		return 0, fmt.Errorf("moecache: invalid uniform slot range [%d, %d]", minSlots, maxSlots)
	}
	var stride uint64
	for _, n := range layerBytes {
		if n == 0 {
			continue
		}
		if n > math.MaxUint64-tagBytes || stride > math.MaxUint64-(n+tagBytes) {
			return 0, fmt.Errorf("moecache: uniform slot size overflows")
		}
		stride += n + tagBytes
	}
	if stride == 0 {
		return 0, fmt.Errorf("moecache: no spilled layers")
	}
	if budgetBytes < fixedBytes || (budgetBytes-fixedBytes)/stride < uint64(minSlots) {
		return 0, fmt.Errorf("moecache: %d bytes cannot fit %d slots at %d bytes each plus %d fixed bytes", budgetBytes, minSlots, stride, fixedBytes)
	}
	return int(min(uint64(maxSlots), (budgetBytes-fixedBytes)/stride)), nil
}
