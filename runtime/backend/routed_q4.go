package backend

// RoutedQ4GroupSize is the group size of the host-resident expert pages.
const RoutedQ4GroupSize = 64

// Q4ExpertPage contains two row-major matrices. In each matrix the packed
// Eos Q4 nibbles precede the little-endian FP32 scales, one per 64 columns.
type Q4ExpertPage struct {
	GateUp []byte
	Down   []byte
	// Layer and Expert identify immutable weights when device caching is enabled.
	Layer  int
	Expert int
}

func Q4PageMatrixBytes(rows, cols int) int {
	return rows * (cols/2 + 4*(cols/RoutedQ4GroupSize))
}

// RoutedQ4Executor evaluates only the expert pages supplied by the router.
// It writes the weighted sum of the routed experts, before the shared expert.
type RoutedQ4Executor interface {
	Forward(dst, input, weights []float32, pages []Q4ExpertPage) error
}
