package cuda

// RoutedQ4Stats reports residency, transfers, and work over the executor's lifetime.
// CacheBytes is the portion of ExpertBufferBytes used for cached weights.
type RoutedQ4Stats struct {
	// These flags record successful Kuda kernel submissions, including
	// submissions during graph capture. Replay requires no host launch.
	KudaAdvance     bool   `json:"kuda_advance,omitempty"`
	KudaQ4LoRA      bool   `json:"kuda_q4_lora,omitempty"`
	KudaLoRA        bool   `json:"kuda_lora,omitempty"`
	KudaGroupedLoRA bool   `json:"kuda_grouped_lora,omitempty"`
	KudaRouterBias  bool   `json:"kuda_router_bias,omitempty"`
	KudaKV          bool   `json:"kuda_kv_conv_norm,omitempty"`
	KudaReset       bool   `json:"kuda_reset,omitempty"`
	KudaCounters    bool   `json:"kuda_counters,omitempty"`
	KudaCheckpoint  bool   `json:"kuda_checkpoint,omitempty"`
	KudaSConv       bool   `json:"kuda_sconv,omitempty"`
	KudaExpertSum   bool   `json:"kuda_expert_sum,omitempty"`
	KudaExpertMix   bool   `json:"kuda_expert_mix,omitempty"`
	KudaAdamW       bool   `json:"kuda_adamw,omitempty"`
	KudaAdamWPacks  uint64 `json:"kuda_adamw_packs,omitempty"`
	KudaGroupedRMS  bool   `json:"kuda_grouped_rms,omitempty"`
	KudaRMS         bool   `json:"kuda_rms,omitempty"`
	KudaGroupedF32  bool   `json:"kuda_grouped_f32,omitempty"`
	KudaGroupedQ4   bool   `json:"kuda_grouped_q4,omitempty"`
	KudaQ4Matvec    bool   `json:"kuda_q4_matvec,omitempty"`
	KudaF32Matvec   bool   `json:"kuda_f32_matvec,omitempty"`

	// KudaRouter records device top-k selection and weight normalization.
	KudaRouter bool `json:"kuda_router,omitempty"`

	// Cache flags distinguish device LRU planning, page fills and projections.
	KudaHotPlan          bool   `json:"kuda_hot_plan,omitempty"`
	KudaHotFill          bool   `json:"kuda_hot_fill,omitempty"`
	KudaQ4Cached         bool   `json:"kuda_q4_cached,omitempty"`
	KudaQ4Paged          bool   `json:"kuda_q4_paged,omitempty"`
	KudaTop8Tokens       uint64 `json:"kuda_top8_tokens,omitempty"`
	KudaQ4DecodePlans    uint64 `json:"kuda_q4_decode_plans,omitempty"`
	KudaQ4GroupPlans     uint64 `json:"kuda_q4_group_plans,omitempty"`
	KudaQ4PrefetchReads  uint64 `json:"kuda_q4_prefetch_reads,omitempty"`
	KudaQ4PrefetchUsed   uint64 `json:"kuda_q4_prefetch_used,omitempty"`
	KudaQ4StagePlans     uint64 `json:"kuda_q4_stage_plans,omitempty"`
	KudaQ4EarlyReads     uint64 `json:"kuda_q4_early_reads,omitempty"`
	KudaQ4PipelinePlans  uint64 `json:"kuda_q4_pipeline_plans,omitempty"`
	KudaQ4PrefixForks    uint64 `json:"kuda_q4_prefix_forks,omitempty"`
	KudaQ4GroupFills     uint64 `json:"kuda_q4_group_fills,omitempty"`
	KudaQ4DecodeFills    uint64 `json:"kuda_q4_decode_fills,omitempty"`
	KudaQ4Segmented      bool   `json:"kuda_q4_segmented,omitempty"`
	KudaQ4Plans          uint64 `json:"kuda_q4_plans,omitempty"`
	KudaQ4PlanRoutes     uint64 `json:"kuda_q4_plan_routes,omitempty"`
	KudaQ4BatchTokens    uint64 `json:"kuda_q4_batch_tokens,omitempty"`
	KudaRouterBF16Tokens uint64 `json:"kuda_router_bf16_tokens,omitempty"`
	KudaQ4Mapped         bool   `json:"kuda_q4_mapped,omitempty"`
	KudaTQ3Cached        bool   `json:"kuda_tq3_cached,omitempty"`

	// Only successful mapped Q4 decode steps with multiple sequences count here.
	KudaQ4BatchDecodeSteps  uint64 `json:"kuda_q4_batch_decode_steps,omitempty"`
	KudaQ4BatchDecodeTokens uint64 `json:"kuda_q4_batch_decode_tokens,omitempty"`

	// TQ3 tracks the rotated gate/up and down matvecs independently.
	KudaTQ3Staged       bool `json:"kuda_tq3_staged,omitempty"`
	KudaTQ3Gate         bool `json:"kuda_tq3_gate,omitempty"`
	KudaTQ3Down         bool `json:"kuda_tq3_down,omitempty"`
	KudaTQ3Rotate       bool `json:"kuda_tq3_rotate,omitempty"`
	KudaTQ3SwiGLU       bool `json:"kuda_tq3_swiglu_rotate,omitempty"`
	KudaTQ3Grouped      bool `json:"kuda_tq3_grouped,omitempty"`
	KudaTQ3Reduce       bool `json:"kuda_tq3_reduce,omitempty"`
	KudaTQ3TensorGate   bool `json:"kuda_tq3_tensor_gate,omitempty"`
	KudaTQ3TensorDown   bool `json:"kuda_tq3_tensor_down,omitempty"`
	KudaTQ3TensorStaged bool `json:"kuda_tq3_tensor_staged,omitempty"`

	// KudaExpertGate includes SwiGLU. The down projection can run separately.
	KudaExpertGate bool `json:"kuda_expert_gate,omitempty"`
	KudaExpertDown bool `json:"kuda_expert_down,omitempty"`

	// KudaQ4Transpose records a vocabulary or projection gradient.
	KudaQ4Transpose bool `json:"kuda_q4_transpose,omitempty"`

	// Greedy decoding and batched speculative verification are independent.
	KudaArgmax       bool `json:"kuda_argmax,omitempty"`
	KudaVerifyQ4     bool `json:"kuda_verify_q4,omitempty"`
	KudaVerifyArgmax bool `json:"kuda_verify_argmax,omitempty"`

	// KudaLoRAPacks counts host-to-device copies combining multiple tensors.
	KudaLoRAPacks uint64 `json:"kuda_lora_packs,omitempty"`

	Device                           string `json:"device"`
	ExpertBatches                    uint64 `json:"expert_batches"`
	ExpertEvaluations                uint64 `json:"expert_evaluations"`
	ExpertBytesUploaded              uint64 `json:"expert_bytes_uploaded"`
	ExpertBufferBytes                uint64 `json:"expert_buffer_bytes"`
	TotalDeviceBufferBytes           uint64 `json:"total_device_buffer_bytes"`
	ResidentExpertBytes              uint64 `json:"resident_expert_bytes,omitempty"`
	ResidentExpertUVABytes           uint64 `json:"resident_expert_uva_bytes,omitempty"`
	ResidentExpertUVALayers          int    `json:"resident_expert_uva_layers,omitempty"`
	ResidentExpertUVABanks           int    `json:"resident_expert_uva_banks,omitempty"`
	StartupExpertBytes               uint64 `json:"startup_expert_bytes_uploaded,omitempty"`
	ReusedExpertBytes                uint64 `json:"reused_expert_bytes,omitempty"`
	ReusedExpertBanks                int    `json:"reused_expert_banks,omitempty"`
	ResidentSharedExpertBF16Bytes    uint64 `json:"resident_shared_expert_bf16_bytes,omitempty"`
	SharedExpertTokens               uint64 `json:"shared_expert_tokens,omitempty"`
	SharedExpertPrefillTokens        uint64 `json:"shared_expert_prefill_tokens,omitempty"`
	ResidentRouterBF16Bytes          uint64 `json:"resident_router_bf16_bytes,omitempty"`
	RouterPrefillTokens              uint64 `json:"router_prefill_tokens,omitempty"`
	ResidentLoopedKVBytes            uint64 `json:"resident_looped_kv_bytes,omitempty"`
	ResidentVocabHeadBytes           uint64 `json:"resident_vocab_head_bytes,omitempty"`
	VocabHeadEvaluations             uint64 `json:"vocab_head_evaluations,omitempty"`
	VocabHeadGreedyEvaluations       uint64 `json:"vocab_head_greedy_evaluations,omitempty"`
	PrefillExpertBlocks              uint64 `json:"prefill_expert_blocks,omitempty"`
	PrefillUVASharedDownBanks        uint64 `json:"prefill_uva_shared_down_banks,omitempty"`
	PrefillUVAStagedDownBanks        uint64 `json:"prefill_uva_staged_down_banks,omitempty"`
	PrefillExpertTokens              uint64 `json:"prefill_expert_tokens,omitempty"`
	ResidentDeltaNetBytes            uint64 `json:"resident_delta_net_bytes,omitempty"`
	DeltaNetPrefillBlocks            uint64 `json:"delta_net_prefill_blocks,omitempty"`
	DeltaNetPrefillTokens            uint64 `json:"delta_net_prefill_tokens,omitempty"`
	DeltaNetPrefillTransferBytes     uint64 `json:"delta_net_prefill_transfer_bytes,omitempty"`
	DeltaNetPrefillNanos             uint64 `json:"delta_net_prefill_nanos,omitempty"`
	DeltaNetDecodeCalls              uint64 `json:"delta_net_decode_calls,omitempty"`
	DeltaNetDecodeNanos              uint64 `json:"delta_net_decode_nanos,omitempty"`
	DeltaNetDecodeStateBytesUploaded uint64 `json:"delta_net_decode_state_bytes_uploaded,omitempty"`
	DeltaNetDecodeStateBytesZeroed   uint64 `json:"delta_net_decode_state_bytes_zeroed,omitempty"`
	QueuedDeltaNetLayers             uint64 `json:"queued_delta_net_layers,omitempty"`
	QueuedDeltaNetNanos              uint64 `json:"queued_delta_net_nanos,omitempty"`
	ResidentDecodePLEBytes           uint64 `json:"resident_decode_ple_bytes,omitempty"`
	RoutedDecodeTokens               uint64 `json:"routed_decode_tokens,omitempty"`
	RoutedDecodeLayers               uint64 `json:"routed_decode_layers,omitempty"`
	RoutedDecodePLECalls             uint64 `json:"routed_decode_ple_calls,omitempty"`
	RoutedDecodeReadoutTokens        uint64 `json:"routed_decode_readout_tokens,omitempty"`
	RoutedDecodeNanos                uint64 `json:"routed_decode_nanos,omitempty"`
	RoutedDecodeGraphCaptures        uint64 `json:"routed_decode_graph_captures,omitempty"`
	RoutedDecodeGraphReplays         uint64 `json:"routed_decode_graph_replays,omitempty"`
	RoutedDecodeGraphCaptureNanos    uint64 `json:"routed_decode_graph_capture_nanos,omitempty"`
	DraftBlocks                      uint64 `json:"draft_blocks,omitempty"`
	DraftInputTokens                 uint64 `json:"draft_input_tokens,omitempty"`
	DraftAcceptedTokens              uint64 `json:"draft_accepted_tokens,omitempty"`
	DraftRollbacks                   uint64 `json:"draft_rollbacks,omitempty"`
	DraftStateRollbacks              uint64 `json:"draft_state_rollbacks,omitempty"`
	DraftNanos                       uint64 `json:"draft_nanos,omitempty"`
	DraftFiveBlocks                  uint64 `json:"draft_five_blocks,omitempty"`
	DraftFiveNanos                   uint64 `json:"draft_five_nanos,omitempty"`
	ResidentMTPBytes                 uint64 `json:"resident_mtp_bytes,omitempty"`
	MTPResidentExpertBytes           uint64 `json:"mtp_resident_expert_bytes,omitempty"`
	MTPDraftTokens                   uint64 `json:"mtp_draft_tokens,omitempty"`
	MTPDraftNanos                    uint64 `json:"mtp_draft_nanos,omitempty"`
	MTPPrimeTokens                   uint64 `json:"mtp_prime_tokens,omitempty"`
	ResidentPrefillWorkspaceBytes    uint64 `json:"resident_prefill_workspace_bytes,omitempty"`
	ResidentPrefillBlocks            uint64 `json:"resident_prefill_blocks,omitempty"`
	ResidentPrefillTokens            uint64 `json:"resident_prefill_tokens,omitempty"`
	ResidentPrefillNanos             uint64 `json:"resident_prefill_nanos,omitempty"`
	ResidentPrefillPLECalls          uint64 `json:"resident_prefill_ple_calls,omitempty"`
	ResidentContinuationBlocks       uint64 `json:"resident_continuation_blocks,omitempty"`
	ResidentContinuationTokens       uint64 `json:"resident_continuation_tokens,omitempty"`
	ResidentContinuationNanos        uint64 `json:"resident_continuation_nanos,omitempty"`
	// Joint blocks are physical measurements. The prefill and continuation
	// token counters include their logical rows once the proposal is resolved.
	ResidentJointBlocks           uint64 `json:"resident_joint_blocks,omitempty"`
	ResidentJointTokens           uint64 `json:"resident_joint_tokens,omitempty"`
	ResidentJointNanos            uint64 `json:"resident_joint_nanos,omitempty"`
	ResidentJointAccepted         uint64 `json:"resident_joint_accepted,omitempty"`
	ResidentJointRejected         uint64 `json:"resident_joint_rejected,omitempty"`
	ResidentTurnHostBytes         uint64 `json:"resident_turn_delta_host_bytes,omitempty"`
	ResidentTurnDeviceBytes       uint64 `json:"resident_turn_delta_device_bytes,omitempty"`
	ResidentResidualMixBytes      uint64 `json:"resident_residual_mix_bytes,omitempty"`
	ResidualMixBlocks             uint64 `json:"residual_mix_blocks,omitempty"`
	ResidualMixTokens             uint64 `json:"residual_mix_tokens,omitempty"`
	ResidualMixNanos              uint64 `json:"residual_mix_nanos,omitempty"`
	ResidentIndexedAttentionBytes uint64 `json:"resident_indexed_attention_bytes,omitempty"`
	IndexedAttentionBlocks        uint64 `json:"indexed_attention_blocks,omitempty"`
	IndexedAttentionTokens        uint64 `json:"indexed_attention_tokens,omitempty"`
	IndexedAttentionNanos         uint64 `json:"indexed_attention_nanos,omitempty"`
	IndexedDecodeKVBytesUploaded  uint64 `json:"indexed_decode_kv_bytes_uploaded,omitempty"`
	IndexedDecodeKVCalls          uint64 `json:"indexed_decode_kv_calls,omitempty"`
	TQ3NormBytes                  int    `json:"tq3_norm_bytes,omitempty"`
	CacheSlots                    int    `json:"cache_slots,omitempty"`
	CacheBytes                    uint64 `json:"cache_bytes,omitempty"`
	CacheHits                     uint64 `json:"cache_hits,omitempty"`
	CacheMisses                   uint64 `json:"cache_misses,omitempty"`
	CacheEvictions                uint64 `json:"cache_evictions,omitempty"`
}
