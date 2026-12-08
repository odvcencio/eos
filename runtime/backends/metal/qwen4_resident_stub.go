//go:build !darwin || !cgo

package metal

import (
	"context"
	"fmt"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

// Qwen4MetalStats reports residency and execution telemetry for the Metal 4 Qwen4 backend.
type Qwen4MetalStats struct {
	Device                 string `json:"device"`
	ResidentExpertBytes    uint64 `json:"resident_expert_bytes"`
	StartupExpertBytes     uint64 `json:"startup_expert_bytes"`
	ReusedExpertBytes      uint64 `json:"reused_expert_bytes"`
	ResidentVocabHeadBytes uint64 `json:"resident_vocab_head_bytes"`
	TotalDeviceBufferBytes uint64 `json:"total_device_buffer_bytes"`
	TQ3NormBytes           int    `json:"tq3_norm_bytes"`
	RoutedDecodeTokens     uint64 `json:"routed_decode_tokens"`
	RoutedDecodeNanos      uint64 `json:"routed_decode_nanos"`
	ExpertEvaluations      uint64 `json:"expert_evaluations"`
	VocabHeadEvaluations   uint64 `json:"vocab_head_evaluations"`
	FP16KV                 bool   `json:"fp16_kv"`
	FP16Delta              bool   `json:"fp16_delta"`
	KVFormat               string `json:"kv_format"`
	SparseIndexer          bool   `json:"sparse_indexer"`
}

// Qwen4Resident is unavailable on non-darwin builds.
type Qwen4Resident struct{}

func NewQwen4Resident(_ context.Context, _, _, _, _, _ int, _ backend.ExpertPacking,
	_ turboquant.QuantizerSpec, _ backend.ExpertBankReader, _ int) (*Qwen4Resident, error) {
	return nil, fmt.Errorf("Metal Qwen4 resident backend requires macOS with cgo")
}
