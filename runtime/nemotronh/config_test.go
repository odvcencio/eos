package nemotronh

import (
	"math"
	"testing"
)

func TestDefaultCascade3Config(t *testing.T) {
	cfg := DefaultCascade3Config()
	if err := cfg.Validate(); err != nil {
		t.Fatalf("DefaultCascade3Config.Validate() failed: %v", err)
	}
	pc, err := cfg.CountLayers()
	if err != nil {
		t.Fatalf("CountLayers() failed: %v", err)
	}
	if pc.Mamba != 23 || pc.MoE != 23 || pc.Attention != 6 || pc.MLP != 0 {
		t.Fatalf("unexpected layer counts: got %+v, want 23M/23E/6*/0-", pc)
	}
	if cfg.NumHiddenLayers != 52 || len(cfg.LayersBlockType) != 52 {
		t.Fatalf("expected 52 layers, got %d / %d", cfg.NumHiddenLayers, len(cfg.LayersBlockType))
	}
	if cfg.MambaIntermediateSize() != 4096 {
		t.Fatalf("mamba intermediate_size=%d, want 4096", cfg.MambaIntermediateSize())
	}
	if cfg.MambaGroupSize() != 512 {
		t.Fatalf("mamba group_size=%d, want 512", cfg.MambaGroupSize())
	}
	if cfg.MambaConvDim() != 6144 {
		t.Fatalf("mamba conv_dim=%d, want 6144", cfg.MambaConvDim())
	}
	if cfg.MambaInProjDim() != 10304 {
		t.Fatalf("mamba in_proj_dim=%d, want 10304", cfg.MambaInProjDim())
	}

	mem := cfg.EstimateStateMemory()
	// 23 * 64 * 64 * 128 * 4 = 48,234,496 bytes = 46.0 MiB SSM state (FP32)
	wantSSM := int64(23 * 64 * 64 * 128 * 4)
	if mem.MambaSSMBytesFP32 != wantSSM {
		t.Fatalf("MambaSSMBytesFP32=%d, want %d", mem.MambaSSMBytesFP32, wantSSM)
	}
	if math.Abs(float64(mem.MambaSSMBytesFP32)/(1<<20)-46.0) > 1e-9 {
		t.Fatalf("Mamba SSM FP32 MiB=%.4f, want 46.0", float64(mem.MambaSSMBytesFP32)/(1<<20))
	}
	// 6 attn layers * 2 (K+V) * 2 kv_heads * (64 codes + 16 scale bytes) = 1920 B/tok (960 B/tok for K, 960 B/tok for V)
	if mem.KVBytesPerTokQ4 != 1920 {
		t.Fatalf("KVBytesPerTokQ4=%d, want 1920", mem.KVBytesPerTokQ4)
	}
	t.Logf("Cascade-3 state memory: SSM_FP32=%.2f MiB, Conv_FP32=%.2f MiB, TotalMamba_FP32=%.2f MiB, TotalMamba_FP16=%.2f MiB, KV_Q4=%d B/tok (K=960, V=960), KV_FP16=%d B/tok, 1M_Q4=%.2f MiB, 1M_FP16=%.2f MiB",
		float64(mem.MambaSSMBytesFP32)/(1<<20),
		float64(mem.MambaConvBytesFP32)/(1<<20),
		float64(mem.MambaTotalBytesFP32)/(1<<20),
		float64(mem.MambaTotalBytesFP16)/(1<<20),
		mem.KVBytesPerTokQ4,
		mem.KVBytesPerTokFP16,
		mem.Q4Total1MiBTokMiB,
		mem.FP16Total1MiBTokMiB,
	)
}

func TestParseHybridPatternInvalid(t *testing.T) {
	if _, err := ParseHybridPattern(""); err == nil {
		t.Fatal("expected error for empty pattern")
	}
	if _, err := ParseHybridPattern("ME*X"); err == nil {
		t.Fatal("expected error for invalid char X")
	}
	types, err := ParseHybridPattern("ME*-")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	want := []LayerType{LayerMamba, LayerMoE, LayerAttention, LayerMLP}
	for i := range want {
		if types[i] != want[i] {
			t.Fatalf("index %d: got %s want %s", i, types[i], want[i])
		}
	}
}

func TestParseConfigJSON(t *testing.T) {
	raw := []byte(`{
		"hidden_size": 2688,
		"num_hidden_layers": 52,
		"hybrid_override_pattern": "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
		"time_step_limit": [0.0, "inf"],
		"mamba_num_heads": 64,
		"mamba_head_dim": 64,
		"ssm_state_size": 128,
		"n_groups": 8,
		"conv_kernel": 4,
		"chunk_size": 128,
		"n_routed_experts": 128,
		"num_experts_per_tok": 6,
		"moe_intermediate_size": 1856,
		"moe_shared_expert_intermediate_size": 3712,
		"num_attention_heads": 32,
		"num_key_value_heads": 2,
		"head_dim": 128
	}`)
	cfg, err := ParseConfigJSON(raw)
	if err != nil {
		t.Fatalf("ParseConfigJSON failed: %v", err)
	}
	lo, hi := cfg.EffectiveTimeStepLimit()
	if lo != 0 || !math.IsInf(float64(hi), 1) {
		t.Fatalf("unexpected time_step_limit: (%v, %v)", lo, hi)
	}
}
