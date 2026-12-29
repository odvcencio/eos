//go:build !((linux && (amd64 || arm64)) || (windows && amd64))

package cuda

import (
	"context"
	"crypto/sha256"
	"fmt"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

type ResidentExperts struct{}

func (*ResidentExperts) EnablePagedQ4ReadAhead() {}

func (*ResidentExperts) EnablePagedQ4Decode(func(int, int, []byte, []byte) error) (bool, error) {
	return false, nil
}

func NewPagedQ4Experts(context.Context, int, int, int, int, int, int,
	func(int, int) (backend.Q4ExpertPage, error), int64, int) (*ResidentExperts, error) {
	return nil, fmt.Errorf("paged Q4 requires a supported CUDA driver backend")
}

func NewPagedQ4ExpertsWithPolicy(context.Context, int, int, int, int, int, int,
	func(int, int) (backend.Q4ExpertPage, error), int64, int, string) (*ResidentExperts, error) {
	return nil, fmt.Errorf("paged Q4 requires a supported CUDA driver backend")
}

type ResidentExpertBankPool struct{}

func NewResidentExpertBankPool(int, [][2][sha256.Size]byte) (*ResidentExpertBankPool, error) {
	return nil, fmt.Errorf("resident CUDA expert sharing requires Linux on amd64 or arm64")
}

func (*ResidentExpertBankPool) Load(context.Context, int, int, int, int, int, int,
	turboquant.QuantizerSpec, backend.ExpertBankReader) (*ResidentExperts, error) {
	return nil, fmt.Errorf("resident CUDA expert sharing requires Linux on amd64 or arm64")
}

func (*ResidentExpertBankPool) Close() error { return nil }

func (*ResidentExperts) EnableRoutedDecodeGraph() error {
	return fmt.Errorf("resident CUDA decode graphs require Linux on amd64 or arm64")
}

func NewResidentExperts(context.Context, int, int, int, int, int, int,
	backend.ExpertPacking, turboquant.QuantizerSpec, backend.ExpertBankReader, int) (*ResidentExperts, error) {
	return nil, fmt.Errorf("resident CUDA experts require Linux on amd64 or arm64")
}

func NewResidentExpertsWithUVALayers(context.Context, int, int, int, int, int, int,
	backend.ExpertPacking, turboquant.QuantizerSpec, backend.ExpertBankReader, int, int) (*ResidentExperts, error) {
	return nil, fmt.Errorf("resident CUDA experts require Linux on amd64 or arm64")
}

func NewResidentExpertsWithUVABanks(context.Context, int, int, int, int, int, int,
	backend.ExpertPacking, turboquant.QuantizerSpec, backend.ExpertBankReader, int, int, int) (*ResidentExperts, error) {
	return nil, fmt.Errorf("resident CUDA experts require Linux on amd64 or arm64")
}

func (*ResidentExperts) ForwardResident(int, []float32, []float32, []backend.ExpertRoute) error {
	return fmt.Errorf("resident CUDA experts are unavailable")
}

func (*ResidentExperts) EnableTQ3Prefill(int) error {
	return fmt.Errorf("resident CUDA expert prefill is unavailable")
}

func (*ResidentExperts) EnableTQ3PrefillWithTile(int, int) error {
	return fmt.Errorf("resident CUDA expert prefill is unavailable")
}

func (*ResidentExperts) ForwardResidentBlock(int, []float32, []float32, []backend.ExpertRoute) error {
	return fmt.Errorf("resident CUDA expert prefill is unavailable")
}

func (*ResidentExperts) LoadSharedExpertBF16(int, backend.SharedExpertBF16Weights) error {
	return fmt.Errorf("resident CUDA BF16 shared experts are unavailable")
}

func (*ResidentExperts) LoadSharedExpertQ4(int, backend.SharedExpertQ4Weights) error {
	return fmt.Errorf("resident CUDA Q4 shared experts are unavailable")
}

func (*ResidentExperts) LoadSharedExpertNVFP4(int, backend.SharedExpertNVFP4Weights) error {
	return fmt.Errorf("resident CUDA NVFP4 shared experts are unavailable")
}

func (*ResidentExperts) LoadPrefillRouterBF16(int, []byte) error {
	return fmt.Errorf("CUDA BF16 prefill router is unavailable")
}

func (*ResidentExperts) LoadDecodePLE(int, backend.RecurrentMoEDecodePLEWeights) error {
	return fmt.Errorf("CUDA routed decode PLE is unavailable")
}

func (*ResidentExperts) ForwardResidentBlockWithRouter(int, []float32, []float32, func([]float32) ([]backend.ExpertRoute, error)) error {
	return fmt.Errorf("CUDA BF16 prefill router is unavailable")
}

func (*ResidentExperts) LoadDeltaNetPrefillLayer(int, backend.DeltaNetPrefillWeights) error {
	return fmt.Errorf("CUDA DeltaNet prefill is unavailable")
}

func (*ResidentExperts) ForwardDeltaNetPrefill(int, []float32, []float32, []float32, []float32) error {
	return fmt.Errorf("CUDA DeltaNet prefill is unavailable")
}

func (*ResidentExperts) StartDeltaNetDecode([]backend.DeltaNetBoundary) (backend.DeltaNetDecodeSession, error) {
	return nil, fmt.Errorf("CUDA DeltaNet decode is unavailable")
}

func (*ResidentExperts) LoadResidualMix(int, bool, backend.ResidualMixWeights) error {
	return fmt.Errorf("CUDA residual mixing is unavailable")
}

func (*ResidentExperts) ForwardResidualMix(int, bool, []float32, []float32, []float32) error {
	return fmt.Errorf("CUDA residual mixing is unavailable")
}

func (*ResidentExperts) LoadIndexedAttention(int, backend.IndexedAttentionWeights) error {
	return fmt.Errorf("CUDA indexed attention is unavailable")
}

func (*ResidentExperts) ForwardIndexedAttention(int, []float32, []float32, []float32, []float32, []float32, []int32, []int32) error {
	return fmt.Errorf("CUDA indexed attention is unavailable")
}

func (*ResidentExperts) LoadQ4VocabHead(int, int, []byte, []float32) error {
	return fmt.Errorf("resident CUDA vocabulary projection is unavailable")
}

func (*ResidentExperts) ForwardVocabHead([]float32, []float32) error {
	return fmt.Errorf("resident CUDA vocabulary projection is unavailable")
}

func (*ResidentExperts) EnableDFlashShortVocab([]int32) error {
	return fmt.Errorf("CUDA DFlash2 short-vocab head is unavailable")
}

func (*ResidentExperts) LoadRecurrentMoEDFlashSelectorCodebooks(int, int, int, float32, []byte, []byte) error {
	return fmt.Errorf("CUDA DFlash2 GPU selector is unavailable")
}

func (*ResidentExperts) SetSoftcaps(float32, float32) error {
	return fmt.Errorf("resident CUDA experts are unavailable")
}

func (*ResidentExperts) SetFP16State(bool, bool) {}

func (*ResidentExperts) Stats() RoutedQ4Stats { return RoutedQ4Stats{} }
func (*ResidentExperts) Close() error         { return nil }
