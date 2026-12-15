package webgpu

import (
	"encoding/binary"
	"fmt"
	"math"
	"strings"
)

// LoopedMoEMaxBatch bounds resident batch size.
const LoopedMoEMaxBatch uint32 = 16

// LoopedMoEMaxTotalBytes bounds planned memory.
const LoopedMoEMaxTotalBytes uint64 = 2 << 30

// LoopedMoEMaxBufferBytes bounds single planned buffer.
const LoopedMoEMaxBufferBytes uint64 = 256 << 20

// LoopedMoEConfig describes looped model geometry.
type LoopedMoEConfig struct {
	Hidden      uint32
	ExpertWidth uint32
	NumExperts  uint32
	TopK        uint32
	NumBlocks   uint32
	LoopRounds  uint32
	AttnHeads   uint32
	KVHeads     uint32
	HeadDim     uint32
	ConvKernel  uint32
	RingSlots   uint32
	VocabRows   uint32
	LoRARank    uint32
	Softcap     float32
}

// ReferenceLoopedMoEConfig returns reference geometry.
func ReferenceLoopedMoEConfig() LoopedMoEConfig {
	return LoopedMoEConfig{
		Hidden: 2048, ExpertWidth: 1024, NumExperts: 64, TopK: 8,
		NumBlocks: 8, LoopRounds: 4, AttnHeads: 16, KVHeads: 4,
		HeadDim: 128, ConvKernel: 4, RingSlots: 8192, VocabRows: 128256,
		LoRARank: 16, Softcap: 50,
	}
}

// Validate checks configuration invariants.
func (c LoopedMoEConfig) Validate() error {
	if c.Hidden == 0 || c.Hidden%128 != 0 || c.Hidden > 1<<16 {
		return fmt.Errorf("webgpu loopedMoE: hidden %d invalid", c.Hidden)
	}
	if c.ExpertWidth == 0 || c.ExpertWidth%128 != 0 || c.ExpertWidth > 1<<16 {
		return fmt.Errorf("webgpu loopedMoE: expertWidth %d invalid", c.ExpertWidth)
	}
	if c.NumBlocks == 0 || c.LoopRounds == 0 ||
		uint64(c.NumBlocks)*uint64(c.LoopRounds) > 256 {
		return fmt.Errorf("webgpu loopedMoE: blocks=%d loops=%d invalid", c.NumBlocks, c.LoopRounds)
	}
	if c.NumExperts == 0 || c.NumExperts > 8192 || c.TopK == 0 || c.TopK > c.NumExperts {
		return fmt.Errorf("webgpu loopedMoE: experts=%d topK=%d invalid", c.NumExperts, c.TopK)
	}
	if c.AttnHeads == 0 || c.AttnHeads > 1024 || c.KVHeads == 0 ||
		c.KVHeads > c.AttnHeads || c.AttnHeads%c.KVHeads != 0 {
		return fmt.Errorf("webgpu loopedMoE: heads=%d kvHeads=%d invalid", c.AttnHeads, c.KVHeads)
	}
	if c.HeadDim == 0 || c.HeadDim%32 != 0 || c.HeadDim > 128 {
		return fmt.Errorf("webgpu loopedMoE: headDim %d invalid", c.HeadDim)
	}
	if c.ConvKernel < 2 || c.ConvKernel > 8 {
		return fmt.Errorf("webgpu loopedMoE: convKernel %d invalid", c.ConvKernel)
	}
	if c.RingSlots == 0 || c.RingSlots > 1<<24 {
		return fmt.Errorf("webgpu loopedMoE: ringSlots %d invalid", c.RingSlots)
	}
	if c.VocabRows == 0 || c.VocabRows > 1<<20 {
		return fmt.Errorf("webgpu loopedMoE: vocabRows %d invalid", c.VocabRows)
	}
	if c.LoRARank > 256 {
		return fmt.Errorf("webgpu loopedMoE: loraRank %d invalid", c.LoRARank)
	}
	if c.Softcap < 0 || math.IsNaN(float64(c.Softcap)) || math.IsInf(float64(c.Softcap), 0) {
		return fmt.Errorf("webgpu loopedMoE: softcap %v invalid", c.Softcap)
	}
	return nil
}

// LoopedMoEUniforms holds packed uniform words.
type LoopedMoEUniforms struct {
	Words [24]uint32
}

// Encode writes uniform payload.
func (u LoopedMoEUniforms) Encode(dst []byte) error {
	if len(dst) < LoopedMoEUniformBytes {
		return fmt.Errorf("webgpu loopedMoE: uniform buffer too small (%d < %d)", len(dst), LoopedMoEUniformBytes)
	}
	for i, w := range u.Words {
		binary.LittleEndian.PutUint32(dst[4*i:], w)
	}
	return nil
}

// LoopedMoEUniformsFor packs config uniforms.
func LoopedMoEUniformsFor(cfg LoopedMoEConfig, batch, pos, seqLen uint32) (LoopedMoEUniforms, error) {
	if err := cfg.Validate(); err != nil {
		return LoopedMoEUniforms{}, err
	}
	return LoopedMoEUniforms{Words: [24]uint32{
		cfg.Hidden, cfg.ExpertWidth, cfg.AttnHeads, cfg.KVHeads,
		cfg.HeadDim, cfg.TopK, cfg.ConvKernel, cfg.RingSlots,
		pos, batch, seqLen, cfg.NumBlocks,
		cfg.Hidden, cfg.Hidden, 0, cfg.LoRARank,
		1, 0, math.Float32bits(cfg.Softcap), math.Float32bits(1e-6),
		math.Float32bits(1e-3), math.Float32bits(0.01),
		math.Float32bits(0.9), math.Float32bits(0.999),
	}}, nil
}

// LoopedMoEMemoryPlan reports planned buffer sizes.
type LoopedMoEMemoryPlan struct {
	KVFormat           string
	ContextLen         int
	RetainedContextLen int
	KVBytesPerLayer    uint64
	KVBytes            uint64
	ActivationBytes    uint64
	LoRABytes          uint64
	UniformBytes       uint64
	TotalBytes         uint64
}

type loopedKVLayout struct {
	bytesPerElem uint64
	packed       bool
}

func loopedKVFormat(format string) (string, loopedKVLayout, error) {
	name := strings.ToLower(strings.TrimSpace(format))
	switch name {
	case "f32", "fp32", "float32":
		return name, loopedKVLayout{bytesPerElem: 4}, nil
	case "f16", "fp16", "float16", "bf16", "bfloat16":
		return name, loopedKVLayout{bytesPerElem: 2}, nil
	case "q8", "i8", "int8", "u8":
		return name, loopedKVLayout{bytesPerElem: 1}, nil
	case "q4", "i4", "int4":
		return name, loopedKVLayout{packed: true}, nil
	default:
		return "", loopedKVLayout{}, fmt.Errorf("webgpu loopedMoE: unsupported kvFormat %q", format)
	}
}

// PlanLoopedMoEWebGPUMemory plans browser buffers.
func PlanLoopedMoEWebGPUMemory(cfg LoopedMoEConfig, kvFormat string, contextLen int) (LoopedMoEMemoryPlan, error) {
	if err := cfg.Validate(); err != nil {
		return LoopedMoEMemoryPlan{}, err
	}
	if contextLen <= 0 {
		return LoopedMoEMemoryPlan{}, fmt.Errorf("webgpu loopedMoE: contextLen %d invalid", contextLen)
	}
	name, layout, err := loopedKVFormat(kvFormat)
	if err != nil {
		return LoopedMoEMemoryPlan{}, err
	}
	retained := uint64(contextLen)
	if ring := uint64(cfg.RingSlots); retained > ring {
		retained = ring
	}
	elems := uint64(2) * retained * uint64(cfg.KVHeads) * uint64(cfg.HeadDim)
	kvPerLayer := elems * layout.bytesPerElem
	if layout.packed {
		kvPerLayer = (elems + 1) / 2
	}
	if kvPerLayer > LoopedMoEMaxBufferBytes {
		return LoopedMoEMemoryPlan{}, fmt.Errorf("webgpu loopedMoE: kv buffer %d exceeds browser budget", kvPerLayer)
	}
	// Looped blocks share one ring cache per distinct block.
	kvBytes := kvPerLayer * uint64(cfg.NumBlocks)
	activationElems := uint64(6)*uint64(cfg.Hidden) +
		uint64(3)*uint64(cfg.TopK)*uint64(cfg.ExpertWidth) +
		uint64(cfg.AttnHeads)*uint64(cfg.HeadDim)
	activationBytes := activationElems * 4
	var loraBytes uint64
	if cfg.LoRARank > 0 {
		// Four square projections per block, BF16 adapter elements.
		loraBytes = uint64(cfg.NumBlocks) * 4 * uint64(cfg.LoRARank) *
			uint64(2*cfg.Hidden) * 2
	}
	uniformBytes := uint64(LoopedMoEUniformBytes)
	total := kvBytes + activationBytes + loraBytes + uniformBytes
	if total > LoopedMoEMaxTotalBytes {
		return LoopedMoEMemoryPlan{}, fmt.Errorf("webgpu loopedMoE: planned %d exceeds browser budget", total)
	}
	return LoopedMoEMemoryPlan{
		KVFormat: name, ContextLen: contextLen, RetainedContextLen: int(retained),
		KVBytesPerLayer: kvPerLayer, KVBytes: kvBytes,
		ActivationBytes: activationBytes, LoRABytes: loraBytes,
		UniformBytes: uniformBytes, TotalBytes: total,
	}, nil
}

// LoopedMoEDispatchEntry describes one dispatch.
type LoopedMoEDispatchEntry struct {
	Entry      string
	Workgroups [3]uint32
}

// LoopedMoEDispatchPlan holds ordered dispatches.
type LoopedMoEDispatchPlan struct {
	Batch      uint32
	Dispatches []LoopedMoEDispatchEntry
}

// LoopedMoEStepOptions selects optional dispatches.
type LoopedMoEStepOptions struct {
	LoRAActive     bool
	SeqLen         uint32
	AdamWElements  uint32
}

// ComputeLoopedMoEDispatchPlan builds dispatch order.
func ComputeLoopedMoEDispatchPlan(cfg LoopedMoEConfig, batch uint32, opts LoopedMoEStepOptions) (LoopedMoEDispatchPlan, error) {
	if err := cfg.Validate(); err != nil {
		return LoopedMoEDispatchPlan{}, err
	}
	if batch == 0 || batch > LoopedMoEMaxBatch {
		return LoopedMoEDispatchPlan{}, fmt.Errorf("webgpu loopedMoE: batch %d invalid", batch)
	}
	seqLen := opts.SeqLen
	if seqLen == 0 {
		seqLen = 1
	}
	if uint64(batch)*uint64(seqLen) > 65535 {
		return LoopedMoEDispatchPlan{}, fmt.Errorf("webgpu loopedMoE: seqLen %d exceeds dispatch grid", seqLen)
	}
	ceilDiv := func(n, d uint32) uint32 { return (n + d - 1) / d }
	plan := LoopedMoEDispatchPlan{Batch: batch}
	add := func(entry string, gx, gy uint32) {
		plan.Dispatches = append(plan.Dispatches, LoopedMoEDispatchEntry{Entry: entry, Workgroups: [3]uint32{gx, gy, 1}})
	}
	routes := batch * cfg.TopK
	for block := uint32(0); block < cfg.NumBlocks; block++ {
		for range cfg.LoopRounds {
			add("loopedMoE_rmsnorm", batch, 1)
			add("loopedMoE_block_attnres", ceilDiv(cfg.Hidden, 128), batch)
			add("loopedMoE_short_conv", ceilDiv(cfg.Hidden, 128), batch*seqLen)
			add("loopedMoE_ring_kv_attention", batch*cfg.AttnHeads, 1)
			add("loopedMoE_q4_matvec_add", ceilDiv(cfg.Hidden, 128), batch)
			add("loopedMoE_rmsnorm", batch, 1)
			add("loopedMoE_softcap_swiglu", ceilDiv(cfg.ExpertWidth, 128), routes)
			add("loopedMoE_q4_matvec_add", ceilDiv(cfg.Hidden, 128), routes)
			if opts.LoRAActive && cfg.LoRARank > 0 {
				add("loopedMoE_lora_apply", ceilDiv(cfg.Hidden, 128), batch)
			}
		}
	}
	add("loopedMoE_rmsnorm", batch, 1)
	if opts.AdamWElements > 0 {
		add("loopedMoE_adamw_update", ceilDiv(opts.AdamWElements, 128), 1)
	}
	for _, d := range plan.Dispatches {
		if d.Workgroups[0] > 65535 || d.Workgroups[1] > 65535 {
			return LoopedMoEDispatchPlan{}, fmt.Errorf("webgpu loopedMoE: dispatch %s grid exceeds browser limit", d.Entry)
		}
	}
	return plan, nil
}

// PlanLoopedMoEDispatch builds default order.
func PlanLoopedMoEDispatch(cfg LoopedMoEConfig, batch uint32) (LoopedMoEDispatchPlan, error) {
	return ComputeLoopedMoEDispatchPlan(cfg, batch, LoopedMoEStepOptions{})
}
