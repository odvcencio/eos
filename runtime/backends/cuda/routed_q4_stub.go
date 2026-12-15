//go:build !((linux && (amd64 || arm64)) || (windows && amd64))

package cuda

import (
	"fmt"

	"m31labs.dev/eos/runtime/backend"
)

type RoutedQ4 struct{}

func NewRoutedQ4(device, hidden, width, topK int) (*RoutedQ4, error) {
	return NewRoutedQ4WithCache(device, hidden, width, topK, 0)
}

func NewRoutedQ4WithCache(device, hidden, width, topK int, cacheBytes int64) (*RoutedQ4, error) {
	return nil, fmt.Errorf("CUDA expert paging requires Linux on amd64 or arm64")
}

func (*RoutedQ4) Forward(dst, input, weights []float32, pages []backend.Q4ExpertPage) error {
	return fmt.Errorf("CUDA expert paging is unavailable")
}

func (*RoutedQ4) SetSoftcaps(float32, float32) error {
	return fmt.Errorf("CUDA expert paging is unavailable")
}

func (*RoutedQ4) Stats() RoutedQ4Stats { return RoutedQ4Stats{} }
func (*RoutedQ4) Close() error         { return nil }
