package cuda

// RoutedQ4Stats counts expert transfers over the lifetime of the executor.
// CacheBytes is the portion of ExpertBufferBytes used for cached weights.
type RoutedQ4Stats struct {
	Device                 string `json:"device"`
	ExpertBatches          uint64 `json:"expert_batches"`
	ExpertEvaluations      uint64 `json:"expert_evaluations"`
	ExpertBytesUploaded    uint64 `json:"expert_bytes_uploaded"`
	ExpertBufferBytes      uint64 `json:"expert_buffer_bytes"`
	TotalDeviceBufferBytes uint64 `json:"total_device_buffer_bytes"`
	ResidentExpertBytes    uint64 `json:"resident_expert_bytes,omitempty"`
	StartupExpertBytes     uint64 `json:"startup_expert_bytes_uploaded,omitempty"`
	CacheSlots             int    `json:"cache_slots,omitempty"`
	CacheBytes             uint64 `json:"cache_bytes,omitempty"`
	CacheHits              uint64 `json:"cache_hits,omitempty"`
	CacheMisses            uint64 `json:"cache_misses,omitempty"`
	CacheEvictions         uint64 `json:"cache_evictions,omitempty"`
}
