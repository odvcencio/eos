package webgpu

import (
	"context"
	"encoding/binary"
	"fmt"

	"m31labs.dev/eos/runtime/backend"
)

// RecurrentMoEMaxBatch is the maximum concurrent resident batch supported by the WebGPU RecurrentMoE pipeline.
const RecurrentMoEMaxBatch uint32 = 16

// RecurrentMoEConfig captures RecurrentMoE geometry for dispatch planning.
type RecurrentMoEConfig struct {
	Hidden      uint32
	ExpertWidth uint32
	SharedWidth uint32
	NumExperts  uint32
	TopK        uint32
	NumLayers   uint32
	Streams     uint32
	ResRank     uint32
	KeyHeads    uint32
	ValueHeads  uint32
	DeltaWidth  uint32
	AttnHeads   uint32
	KVHeads     uint32
	AttnWidth   uint32
	RotaryHalf  uint32
	MaxVisible  uint32
	VocabRows   uint32
	FP16State   bool
}

// ReferenceRecurrentMoEConfig returns reference geometry.
func ReferenceRecurrentMoEConfig() RecurrentMoEConfig {
	return RecurrentMoEConfig{
		Hidden: 2048, ExpertWidth: 512, SharedWidth: 512, NumExperts: 256, TopK: 8, NumLayers: 40,
		Streams: 4, ResRank: 256, KeyHeads: 16, ValueHeads: 32, DeltaWidth: 128,
		AttnHeads: 16, KVHeads: 2, AttnWidth: 256, RotaryHalf: 32, MaxVisible: 4096,
		VocabRows: 248320, FP16State: true,
	}
}

// DefaultRecurrentMoE35BConfig returns reference geometry.
func DefaultRecurrentMoE35BConfig() RecurrentMoEConfig {
	return ReferenceRecurrentMoEConfig()
}

// Validate checks that RecurrentMoEConfig satisfies WGSL alignment & baseline WebGPU constraints.
func (c RecurrentMoEConfig) Validate() error {
	if c.Hidden == 0 || c.Hidden%128 != 0 {
		return fmt.Errorf("webgpu recurrentMoE: hidden %d must be a positive multiple of 128", c.Hidden)
	}
	if c.ExpertWidth == 0 || c.ExpertWidth%128 != 0 {
		return fmt.Errorf("webgpu recurrentMoE: expertWidth %d must be a positive multiple of 128", c.ExpertWidth)
	}
	if c.Streams == 0 || c.ResRank == 0 || c.ResRank%64 != 0 {
		return fmt.Errorf("webgpu recurrentMoE: streams=%d resRank=%d invalid", c.Streams, c.ResRank)
	}
	if c.NumLayers == 0 || c.NumExperts == 0 || c.TopK == 0 || c.TopK > c.NumExperts {
		return fmt.Errorf("webgpu recurrentMoE: layers=%d experts=%d topK=%d invalid", c.NumLayers, c.NumExperts, c.TopK)
	}
	if c.AttnWidth != 256 || c.DeltaWidth != 128 {
		return fmt.Errorf("webgpu recurrentMoE: deltaWidth=%d attnWidth=%d must be (128, 256)", c.DeltaWidth, c.AttnWidth)
	}
	return nil
}

// RecurrentMoEUniforms mirrors WGSL struct RecurrentMoEUniforms (64 bytes, 16-byte aligned).
type RecurrentMoEUniforms struct {
	Words [16]uint32
}

// Encode writes the 64-byte little-endian uniform payload into dst.
func (u RecurrentMoEUniforms) Encode(dst []byte) error {
	if len(dst) < RecurrentMoEUniformBytes {
		return fmt.Errorf("webgpu recurrentMoE: uniform buffer too small (%d < %d)", len(dst), RecurrentMoEUniformBytes)
	}
	for i, w := range u.Words {
		binary.LittleEndian.PutUint32(dst[4*i:], w)
	}
	return nil
}

// RecurrentMoEDispatchEntry describes one WebGPU compute dispatch in a RecurrentMoE decode step.
type RecurrentMoEDispatchEntry struct {
	Entry      string
	Workgroups [3]uint32
}

// RecurrentMoEStepOptions configures optional readout and Multi-LoRA dispatches in a planned step.
type RecurrentMoEStepOptions struct {
	SkipReadout    bool
	TopK           uint32
	SelectedLogits bool
	LoRAActive     bool
}

// RecurrentMoEDispatchPlan captures the ordered WebGPU dispatches for a single decode step.
type RecurrentMoEDispatchPlan struct {
	Batch      uint32
	Dispatches []RecurrentMoEDispatchEntry
}

// RecurrentMoEScratchLayout reports exact GPU buffer memory sizing for a RecurrentMoE WebGPU resident session.
type RecurrentMoEScratchLayout struct {
	SharedScratchBytes  uint64
	PerSessionDeltaByte uint64
	PerSessionKVBytes   uint64
	PathALoRABytes      uint64 // 40-layer rank-8 Path A BF16 Multi-LoRA footprint (~5.31 MiB)
}

// ComputeRecurrentMoEScratchLayout computes exact buffer sizes for cfg and maxBatch.
func ComputeRecurrentMoEScratchLayout(cfg RecurrentMoEConfig, maxBatch uint32) (RecurrentMoEScratchLayout, error) {
	if err := cfg.Validate(); err != nil {
		return RecurrentMoEScratchLayout{}, err
	}
	if maxBatch == 0 || maxBatch > RecurrentMoEMaxBatch {
		return RecurrentMoEScratchLayout{}, fmt.Errorf("webgpu recurrentMoE: maxBatch %d out of [1, %d]", maxBatch, RecurrentMoEMaxBatch)
	}
	elemBytes := uint64(4)
	if cfg.FP16State {
		elemBytes = 2
	}
	deltaLayers := uint64(cfg.NumLayers - cfg.NumLayers/4)
	attnLayers := uint64(cfg.NumLayers / 4)
	qkvRows := uint64(2*cfg.KeyHeads+cfg.ValueHeads) * uint64(cfg.DeltaWidth)
	perDelta := deltaLayers * (qkvRows*3*4 + uint64(cfg.ValueHeads)*128*128*elemBytes)
	perKV := attnLayers * 2 * uint64(cfg.MaxVisible) * uint64(cfg.KVHeads*cfg.AttnWidth) * elemBytes
	width := uint64(cfg.Streams) * uint64(cfg.Hidden)
	scratch := uint64(maxBatch) * 4 * (3*width + 4*uint64(cfg.Hidden) + 2*qkvRows +
		uint64(cfg.TopK)*3*uint64(cfg.ExpertWidth) + uint64(cfg.VocabRows))
	// Path A rank-8 BF16 Multi-LoRA: AttnOut (4096->2048) + SharedDown (512->2048) across NumLayers
	attnIn := uint64(cfg.ValueHeads * cfg.DeltaWidth)
	rank := uint64(8)
	loraPerLayer := 2 * (rank*(attnIn+uint64(cfg.Hidden)) + rank*(uint64(cfg.SharedWidth)+uint64(cfg.Hidden)))
	return RecurrentMoEScratchLayout{
		SharedScratchBytes:  scratch,
		PerSessionDeltaByte: perDelta,
		PerSessionKVBytes:   perKV,
		PathALoRABytes:      uint64(cfg.NumLayers)*loraPerLayer + uint64(cfg.NumLayers*backend.RecurrentMoELoRATargetCount*16),
	}, nil
}

// ComputeRecurrentMoEDecodeDispatchPlan builds the exact WebGPU dispatch plan for one batched step.
func ComputeRecurrentMoEDecodeDispatchPlan(cfg RecurrentMoEConfig, batch uint32, opts RecurrentMoEStepOptions) (RecurrentMoEDispatchPlan, error) {
	if err := cfg.Validate(); err != nil {
		return RecurrentMoEDispatchPlan{}, err
	}
	if batch == 0 || batch > RecurrentMoEMaxBatch {
		return RecurrentMoEDispatchPlan{}, fmt.Errorf("webgpu recurrentMoE: batch %d out of [1, %d]", batch, RecurrentMoEMaxBatch)
	}
	ceilDiv := func(n, d uint32) uint32 { return (n + d - 1) / d }
	width := cfg.Streams * cfg.Hidden
	qkvRows := (2*cfg.KeyHeads + cfg.ValueHeads) * cfg.DeltaWidth
	valDim := cfg.ValueHeads * cfg.DeltaWidth
	attnOut := cfg.AttnHeads * cfg.AttnWidth
	kvDim := cfg.KVHeads * cfg.AttnWidth
	routes := batch * cfg.TopK

	plan := RecurrentMoEDispatchPlan{Batch: batch}
	add := func(entry string, gx, gy uint32) {
		plan.Dispatches = append(plan.Dispatches, RecurrentMoEDispatchEntry{Entry: entry, Workgroups: [3]uint32{gx, gy, 1}})
	}
	addResMix := func(hasInj bool) {
		add("recurrentMoE_residual_add_norm", cfg.Streams, batch)
		add("recurrentMoE_q4_matvec", ceilDiv(cfg.ResRank, 4), ceilDiv(batch, 4))
		if hasInj {
			add("recurrentMoE_residual_inj_gate", cfg.Streams, batch)
		}
		add("recurrentMoE_q4_matvec", ceilDiv(width, 4), ceilDiv(batch, 4))
		add("recurrentMoE_residual_combine", ceilDiv(cfg.Hidden, 128), batch)
	}

	add("recurrentMoE_seed_streams", ceilDiv(width, 128), batch)
	for l := uint32(0); l < cfg.NumLayers; l++ {
		addResMix(true)
		if (l+1)%4 != 0 {
			add("recurrentMoE_q4_matvec", ceilDiv(qkvRows, 4), ceilDiv(batch, 4))
			add("recurrentMoE_q4_matvec", ceilDiv(valDim, 4), ceilDiv(batch, 4))
			add("recurrentMoE_q4_matvec", ceilDiv(cfg.ValueHeads, 4), ceilDiv(batch, 4))
			add("recurrentMoE_q4_matvec", ceilDiv(cfg.ValueHeads, 4), ceilDiv(batch, 4))
			add("recurrentMoE_delta_conv_qk_gates", cfg.KeyHeads+cfg.ValueHeads, batch)
			add("recurrentMoE_delta_recurrent", cfg.ValueHeads, batch)
			add("recurrentMoE_delta_output_gate", cfg.ValueHeads, batch)
			add("recurrentMoE_q4_matvec", ceilDiv(cfg.Hidden, 4), ceilDiv(batch, 4))
		} else {
			add("recurrentMoE_q4_matvec", ceilDiv(2*attnOut, 4), ceilDiv(batch, 4))
			add("recurrentMoE_q4_matvec", ceilDiv(kvDim, 4), ceilDiv(batch, 4))
			add("recurrentMoE_q4_matvec", ceilDiv(kvDim, 4), ceilDiv(batch, 4))
			add("recurrentMoE_indexed_prep", cfg.AttnHeads+cfg.KVHeads, batch)
			add("recurrentMoE_indexed_attend", cfg.AttnHeads, batch)
			add("recurrentMoE_q4_matvec", ceilDiv(cfg.Hidden, 4), ceilDiv(batch, 4))
		}
		if opts.LoRAActive {
			add("recurrent_moe_lora_down_up_bf16", backend.RecurrentMoELoRAMaxRank, batch)
			add("recurrent_moe_lora_down_up_bf16", ceilDiv(cfg.Hidden, 128), batch)
		}
		addResMix(true)
		add("recurrentMoE_shared_gate_up_bf16", ceilDiv(cfg.SharedWidth+1, 4), ceilDiv(batch, 4))
		add("recurrent_moe_router_bf16", ceilDiv(cfg.NumExperts, 4), ceilDiv(batch, 4))
		add("recurrentMoE_tq3_rotate", cfg.Hidden/128, batch)
		add("recurrentMoE_shared_down_bf16", ceilDiv(cfg.Hidden, 4), ceilDiv(batch, 4))
		add("recurrentMoE_route_select", batch, 1)
		if opts.LoRAActive {
			add("recurrent_moe_lora_down_up_bf16", backend.RecurrentMoELoRAMaxRank, batch)
			add("recurrent_moe_lora_down_up_bf16", ceilDiv(cfg.Hidden, 128), batch)
		}
		add("recurrentMoE_tq3_expert_matvec", ceilDiv(2*cfg.ExpertWidth, 4), routes)
		add("recurrentMoE_swiglu_rotate", cfg.ExpertWidth/128, routes)
		add("recurrentMoE_tq3_expert_matvec", ceilDiv(cfg.Hidden, 4), routes)
		add("recurrentMoE_expert_reduce", ceilDiv(cfg.Hidden, 128), batch)
	}
	if !opts.SkipReadout {
		addResMix(false)
		add("recurrentMoE_q4_matvec", ceilDiv(cfg.VocabRows, 4), ceilDiv(batch, 4))
		if opts.SelectedLogits {
			add("recurrentMoE_vocab_gather_selected", batch, 1)
		}
		blocks := min(uint32(32), max(uint32(1), ceilDiv(cfg.VocabRows, 128)))
		add("recurrentMoE_vocab_topk_partial", blocks, batch)
		add("recurrentMoE_vocab_topk_final", 1, batch)
	}
	return plan, nil
}

// RecurrentMoEResidentSession manages compiled WebGPU pipelines & resident scratch buffers for RecurrentMoE-35B-A3B.
type RecurrentMoEResidentSession struct {
	cfg           RecurrentMoEConfig
	maxBatch      uint32
	scratchLayout RecurrentMoEScratchLayout
	gpu           recurrentMoEGPUResources
	closed        bool
}

// NewRecurrentMoEResidentSession validates cfg and initializes WebGPU pipelines (on js/wasm) or host planning state.
func NewRecurrentMoEResidentSession(ctx context.Context, cfg RecurrentMoEConfig, maxBatch uint32, externalDevice any) (*RecurrentMoEResidentSession, error) {
	layout, err := ComputeRecurrentMoEScratchLayout(cfg, maxBatch)
	if err != nil {
		return nil, err
	}
	s := &RecurrentMoEResidentSession{cfg: cfg, maxBatch: maxBatch, scratchLayout: layout}
	if err := s.initGPU(ctx, externalDevice); err != nil {
		return nil, err
	}
	return s, nil
}

// ScratchLayout returns the exact GPU buffer footprint of this session.
func (s *RecurrentMoEResidentSession) ScratchLayout() RecurrentMoEScratchLayout { return s.scratchLayout }
