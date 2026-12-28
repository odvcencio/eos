//go:build !linux || !cgo

package eosruntime

import "fmt"

type cudaDecoderState struct{}

type cudaKVCacheState struct{}

func (*cudaKVCacheState) mseKeys() bool     { return false }
func (*cudaKVCacheState) prefixTokens() int { return 0 }
func (*cudaKVCacheState) recentTokens() int { return 0 }

// EnableCUDA returns an error when built without linux && cgo CUDA support.
func (m *DecoderModel) EnableCUDA() error {
	return fmt.Errorf("CUDA decoder backend requires linux && cgo")
}

// TryEnableCUDA returns false when built without linux && cgo CUDA support.
func (m *DecoderModel) TryEnableCUDA() bool {
	return false
}

func (m *DecoderModel) closeCUDALocked()                  {}
func (m *DecoderModel) cudaWeightVRAMBytesLocked() uint64 { return 0 }

// LoRAVRAMBytes returns 0 on builds without CUDA support.
func (m *DecoderModel) LoRAVRAMBytes() uint64 {
	return 0
}

func (m *DecoderModel) syncLoRACUDALocked(_ []DecoderLoRAAdapter) error {
	return nil
}

func (m *DecoderModel) clearLoRACUDALocked() {}

func (m *DecoderModel) setLogitRowRangeCUDALocked(_, _ int) error { return nil }

func (m *DecoderModel) shouldUseCUDA(_ *bool, _ *DecoderKVCache) bool {
	return false
}

func (m *DecoderModel) prefillCUDA(tokens []int32, cache *DecoderKVCache) ([]float32, error) {
	return m.prefillCPU(tokens, cache)
}

func (m *DecoderModel) prefillCUDAInto(tokens []int32, cache *DecoderKVCache, dst []float32) ([]float32, error) {
	return m.prefillCPUInto(tokens, cache, dst)
}

func (m *DecoderModel) tryForwardLastHiddenCUDA(_ []int) ([]float32, bool, error) {
	return nil, false, nil
}

func (c *DecoderKVCache) resetCUDA()               {}
func (c *DecoderKVCache) closeCUDA()               {}
func (c *DecoderKVCache) cudaStorageBytes() uint64 { return 0 }
