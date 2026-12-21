//go:build !linux || (!amd64 && !arm64)

package nemotronh

import "fmt"

// ResidentCUDAOptions configures the zero-CGo Cascade-3 CUDA engine for <= 16 GB consumer GPUs.
type ResidentCUDAOptions struct {
	Device        int
	VRAMCapGiB    float64
	HostRAMCapGiB float64 // max host RAM for cold-expert LRU cache (default 4.0; 0 streams from disk if > budget)
	MaxCtx        int
	KVBits        int    // 4 (default, Q4 group=16) or 16 (FP16)
	ExpertQuant   string // "mlx4" (exact 4-bit + hot-expert LRU cache) or "tq3" (100% resident 3-bit Hadamard)
	TQ3Cache      string // optional path to cache/reload packed TQ3 experts
	SlotsCap      int    // optional override for LRU expert slots per layer (used in tests)
}

// ResidentCUDAStats summarizes memory usage and expert-cache behavior.
type ResidentCUDAStats struct {
	DeviceName         string  `json:"device_name"`
	VRAMUsedMiB        float64 `json:"vram_used_mib"`
	VRAMBudgetMiB      float64 `json:"vram_budget_mib"`
	ExpertQuant        string  `json:"expert_quant"`
	KVBits             int     `json:"kv_bits"`
	MaxCtx             int     `json:"max_ctx"`
	SlotsPerLayer      int     `json:"slots_per_layer"`
	TotalExperts       int     `json:"total_experts"`
	ExpertsAllResident bool    `json:"experts_all_resident"`
	DiskBackedLRU      bool    `json:"disk_backed_lru,omitempty"`
	ExpertCacheHits    int64   `json:"expert_cache_hits"`
	ExpertCacheMisses  int64   `json:"expert_cache_misses"`
	ExpertHitRate      float64 `json:"expert_hit_rate"`
	LoadMS             float64 `json:"load_ms"`
}

// ResidentCUDAModel is a stub on non-Linux builds.
type ResidentCUDAModel struct{}

// OpenResidentMLX4CUDA returns an unsupported error off Linux amd64/arm64.
func OpenResidentMLX4CUDA(_ string, _ ResidentCUDAOptions) (*ResidentCUDAModel, error) {
	return nil, fmt.Errorf("nemotronh: ResidentCUDAModel requires linux amd64/arm64")
}
func (m *ResidentCUDAModel) Close() error                                        { return nil }
func (m *ResidentCUDAModel) Reset()                                              {}
func (m *ResidentCUDAModel) Config() NemotronHConfig                             { return NemotronHConfig{} }
func (m *ResidentCUDAModel) SeqLen() int                                         { return 0 }
func (m *ResidentCUDAModel) UsedBytes() uint64                                   { return 0 }
func (m *ResidentCUDAModel) Stats() ResidentCUDAStats                            { return ResidentCUDAStats{} }
func (m *ResidentCUDAModel) StepToken(_ int, _ bool) (int, []float32, error)     { return 0, nil, fmt.Errorf("unsupported") }
func (m *ResidentCUDAModel) PrefillTokens(_ []int, _ bool) (int, []float32, error) { return 0, nil, fmt.Errorf("unsupported") }
