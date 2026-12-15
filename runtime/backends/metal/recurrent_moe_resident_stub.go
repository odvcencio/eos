//go:build !darwin || !cgo

package metal

import (
	"context"
	"fmt"
	"sync"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

// RecurrentMoEMetalStats reports residency and execution telemetry for the Metal 4 RecurrentMoE backend.
type RecurrentMoEMetalStats struct {
	Device                     string `json:"device"`
	ResidentExpertBytes        uint64 `json:"resident_expert_bytes"`
	StartupExpertBytes         uint64 `json:"startup_expert_bytes"`
	ReusedExpertBytes          uint64 `json:"reused_expert_bytes"`
	ResidentVocabHeadBytes     uint64 `json:"resident_vocab_head_bytes"`
	TotalDeviceBufferBytes     uint64 `json:"total_device_buffer_bytes"`
	DeviceAllocatedBytes       uint64 `json:"device_allocated_bytes"`
	RecommendedWorkingSetBytes uint64 `json:"recommended_working_set_bytes"`
	TQ3NormBytes               int    `json:"tq3_norm_bytes"`
	RoutedDecodeTokens         uint64 `json:"routed_decode_tokens"`
	RoutedDecodeNanos          uint64 `json:"routed_decode_nanos"`
	ExpertEvaluations          uint64 `json:"expert_evaluations"`
	VocabHeadEvaluations       uint64 `json:"vocab_head_evaluations"`
	FP16KV                     bool   `json:"fp16_kv"`
	FP16Delta                  bool   `json:"fp16_delta"`
	KVFormat                   string `json:"kv_format"`
	SparseIndexer              bool   `json:"sparse_indexer"`
}

// RecurrentMoEResident is unavailable on non-darwin builds.
type RecurrentMoEResident struct {
	mu          sync.Mutex
	gateSoftcap float32
	upSoftcap   float32
	looped      *mtlLoopedStubState
}

var _ backend.ResidentSoftcapExecutor = (*RecurrentMoEResident)(nil)

// SetSoftcaps sets SwiGLU softcap values.
func (m *RecurrentMoEResident) SetSoftcaps(gateSoftcap, upSoftcap float32) error {
	if gateSoftcap < 0 || upSoftcap < 0 {
		return fmt.Errorf("Metal SwiGLU softcaps must be non-negative")
	}
	if m == nil {
		return fmt.Errorf("Metal RecurrentMoE resident is unavailable")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.gateSoftcap = gateSoftcap
	m.upSoftcap = upSoftcap
	return nil
}

func NewRecurrentMoEResident(_ context.Context, _, _, _, _, _ int, _ backend.ExpertPacking,
	_ turboquant.QuantizerSpec, _ backend.ExpertBankReader, _ int) (*RecurrentMoEResident, error) {
	return nil, fmt.Errorf("Metal RecurrentMoE resident backend requires macOS with cgo")
}
