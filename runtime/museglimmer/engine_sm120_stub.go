//go:build !(linux && (amd64 || arm64))

package museglimmer

// GenerateOptions configures real SM 12.0 NVFP4 token generation.
type GenerateOptions struct {
	MaxTokens          int
	Temperature        float64
	TopP               float64
	VRAMCapGiB         float64
	FullKVBits         int
	StopIDs            []int
	SpeculateLookup    bool
	ReusePrefix        bool
	EmbeddingOverrides map[int][]float32
	Drafter            TokenDrafter
	Constraint         TokenConstraint
	OnToken            func(tokenID int)
	Cancel             <-chan struct{}
}

// GenerateStats summarizes VRAM placement and throughput for a generation run.
type GenerateStats struct {
	KudaNormPair        bool    `json:"kuda_norm_pair,omitempty"`
	KudaNVFP4           bool    `json:"kuda_nvfp4,omitempty"`
	KudaMMA             bool    `json:"kuda_mma,omitempty"`
	KudaFlashPrefill    bool    `json:"kuda_flash_prefill,omitempty"`
	KudaMixedFlash      bool    `json:"kuda_mixed_flash,omitempty"`
	KudaMixedFlashRows  uint64  `json:"kuda_mixed_flash_rows,omitempty"`
	KudaAttention       bool    `json:"kuda_attention,omitempty"`
	KudaVocab           bool    `json:"kuda_vocab,omitempty"`
	KudaSplitMerge      bool    `json:"kuda_split_merge,omitempty"`
	KudaKVAppend        bool    `json:"kuda_kv_append,omitempty"`
	DeviceName          string  `json:"device_name"`
	GPULayers           int     `json:"gpu_layers"`
	TQ3Layers           int     `json:"tq3_layers,omitempty"`
	CPULayers           int     `json:"cpu_layers"`
	SpillMiB            float64 `json:"spill_mib,omitempty"`
	PinnedSpillMiB      float64 `json:"pinned_spill_mib,omitempty"`
	AsyncSpill          bool    `json:"async_spill,omitempty"`
	DFlashMode          string  `json:"dflash_mode,omitempty"`
	LoadMS              float64 `json:"load_ms"`
	PrefillMS           float64 `json:"prefill_ms"`
	DecodeMS            float64 `json:"decode_ms"`
	PromptTokens        int     `json:"prompt_tokens"`
	PrefixCachedTokens  int     `json:"prefix_cached_tokens,omitempty"`
	GeneratedTokens     int     `json:"generated_tokens"`
	PrefillTokPerSec    float64 `json:"prefill_tok_per_sec"`
	DecodeTokPerSec     float64 `json:"decode_tok_per_sec"`
	GPUUsedMiB          float64 `json:"gpu_used_mib"`
	LMHeadOnGPU         bool    `json:"lm_head_on_gpu"`
	GraphCaptured       bool    `json:"graph_captured"`
	FullKVBits          int     `json:"full_kv_bits,omitempty"`
	MaxFullSlots        int     `json:"max_full_slots,omitempty"`
	PrefillBatch        int     `json:"prefill_batch,omitempty"`
	MaxBatchSlots       int     `json:"max_batch_slots,omitempty"`
	SpecRounds          int     `json:"spec_rounds,omitempty"`
	SpecProposed        int     `json:"spec_proposed,omitempty"`
	SpecAccepted        int     `json:"spec_accepted,omitempty"`
	MeanCommitsPerRound float64 `json:"mean_commits_per_round,omitempty"`
	AttnMSPerTok        float64 `json:"attn_ms_per_tok,omitempty"`
	FFNMSPerTok         float64 `json:"ffn_ms_per_tok,omitempty"`
	LMHeadMSPerTok      float64 `json:"lm_head_ms_per_tok,omitempty"`
}

// SM120Engine runs real 52-layer Muse Glimmer 1.5 NVFP4 weights on Blackwell SM 12.0 GPUs.
type SM120Engine struct{}

func OpenSM120Engine(modelDir string, vramCapGiB float64, fullKVBits int) (*SM120Engine, error) {
	return nil, ErrCUDAUnavailable
}
func OpenSM120EngineWithOptions(modelDir string, opts SM120Options) (*SM120Engine, error) {
	return nil, ErrCUDAUnavailable
}
func (e *SM120Engine) Config() Config                      { return Config{} }
func (e *SM120Engine) Stats() GenerateStats                { return GenerateStats{} }
func (e *SM120Engine) Reset()                              {}
func (e *SM120Engine) ForwardToken(int) ([]float32, error) { return nil, ErrCUDAUnavailable }
func (e *SM120Engine) ForwardTokenGreedy(int) (int, error) { return 0, ErrCUDAUnavailable }
func (e *SM120Engine) Generate([]int, GenerateOptions) ([]int, GenerateStats, error) {
	return nil, GenerateStats{}, ErrCUDAUnavailable
}
func (e *SM120Engine) Close() error { return nil }
func (e *SM120Engine) AttachDFlash2GPU(*RealDFlash2Drafter, string) error {
	return ErrCUDAUnavailable
}
