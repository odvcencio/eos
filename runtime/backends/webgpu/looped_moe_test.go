package webgpu

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestLoopedMoEWGSLShadersAndNagaValidation(t *testing.T) {
	shaders := LoopedMoEWGSLShaders()
	wantStages := []string{"rmsnorm", "block_attnres", "q4_matvec_add", "softcap_swiglu",
		"short_conv", "ring_kv_attention", "lora_apply", "adamw_update"}
	wantSnippets := map[string]string{
		"rmsnorm": "inverseSqrt", "block_attnres": "block_weights",
		"q4_matvec_add": "scales", "softcap_swiglu": "apply_softcap",
		"short_conv": "conv_w", "ring_kv_attention": "k_cache",
		"lora_apply": "b_buf", "adamw_update": "pow(b1",
	}
	if len(shaders) != len(wantStages) {
		t.Fatalf("expected %d shaders, got %d", len(wantStages), len(shaders))
	}
	nagaPath, nagaErr := exec.LookPath("naga")
	tmpDir := t.TempDir()
	seen := map[string]bool{}
	for i, s := range shaders {
		if s.Stage != wantStages[i] {
			t.Fatalf("shader[%d] stage %q, want %q", i, s.Stage, wantStages[i])
		}
		if seen[s.Entry] {
			t.Fatalf("duplicate entry %q", s.Entry)
		}
		seen[s.Entry] = true
		got, ok := LoopedMoEWGSLShaderByEntry(s.Entry)
		if !ok || got.SourceHash() != s.SourceHash() || len(s.SourceHash()) != 64 {
			t.Fatalf("lookup %q mismatch", s.Entry)
		}
		wg := s.WorkgroupSize[0] * s.WorkgroupSize[1] * s.WorkgroupSize[2]
		if wg == 0 || wg > 256 {
			t.Fatalf("%s workgroup %v exceeds baseline limit", s.Entry, s.WorkgroupSize)
		}
		if !strings.Contains(s.Source, "@compute") || !strings.Contains(s.Source, "fn "+s.Entry+"(") {
			t.Fatalf("%s missing @compute entry %q", s.Entry, s.Entry)
		}
		if !strings.Contains(s.Source, wantSnippets[s.Stage]) {
			t.Fatalf("%s missing %q", s.Entry, wantSnippets[s.Stage])
		}
		storage := 0
		for idx, b := range s.Bindings {
			if b.Binding != uint32(idx) {
				t.Fatalf("%s binding[%d]=%d", s.Entry, idx, b.Binding)
			}
			if !strings.Contains(s.Source, fmt.Sprintf("@group(0) @binding(%d)", b.Binding)) {
				t.Fatalf("%s missing binding %d", s.Entry, b.Binding)
			}
			if !strings.Contains(s.Source, b.Name+":") {
				t.Fatalf("%s missing variable %q", s.Entry, b.Name)
			}
			if b.Kind != "uniform" {
				storage++
			}
		}
		if storage == 0 || storage > 8 {
			t.Fatalf("%s storage %d out of baseline range", s.Entry, storage)
		}
		if nagaErr == nil {
			path := filepath.Join(tmpDir, s.Entry+".wgsl")
			if err := os.WriteFile(path, []byte(s.Source), 0o644); err != nil {
				t.Fatal(err)
			}
			out, err := exec.Command(nagaPath, "--capabilities", "none", "--compact", path).CombinedOutput()
			if err != nil {
				t.Fatalf("naga %s: %v\n%s", s.Entry, err, out)
			}
		}
	}
}

func TestLoopedMoEConfigValidation(t *testing.T) {
	cfg := ReferenceLoopedMoEConfig()
	if err := cfg.Validate(); err != nil {
		t.Fatalf("reference invalid: %v", err)
	}
	if LoopedMoEUniformBytes != 24*4 {
		t.Fatalf("uniform bytes %d, want %d", LoopedMoEUniformBytes, 24*4)
	}
	cases := map[string]func(*LoopedMoEConfig){
		"hidden zero":    func(c *LoopedMoEConfig) { c.Hidden = 0 },
		"hidden odd":     func(c *LoopedMoEConfig) { c.Hidden = 192 },
		"expert zero":    func(c *LoopedMoEConfig) { c.ExpertWidth = 0 },
		"blocks zero":    func(c *LoopedMoEConfig) { c.NumBlocks = 0 },
		"loops zero":     func(c *LoopedMoEConfig) { c.LoopRounds = 0 },
		"topk zero":      func(c *LoopedMoEConfig) { c.TopK = 0 },
		"topk too big":   func(c *LoopedMoEConfig) { c.TopK = c.NumExperts + 1 },
		"kv not divide":  func(c *LoopedMoEConfig) { c.KVHeads = 3 },
		"kv above attn":  func(c *LoopedMoEConfig) { c.KVHeads = c.AttnHeads + 1 },
		"headDim odd":    func(c *LoopedMoEConfig) { c.HeadDim = 100 },
		"headDim big":    func(c *LoopedMoEConfig) { c.HeadDim = 256 },
		"conv too small": func(c *LoopedMoEConfig) { c.ConvKernel = 1 },
		"ring zero":      func(c *LoopedMoEConfig) { c.RingSlots = 0 },
		"vocab zero":     func(c *LoopedMoEConfig) { c.VocabRows = 0 },
		"lora too big":   func(c *LoopedMoEConfig) { c.LoRARank = 257 },
		"softcap neg":    func(c *LoopedMoEConfig) { c.Softcap = -1 },
		"softcap nan":    func(c *LoopedMoEConfig) { c.Softcap = float32(math.NaN()) },
	}
	for name, mutate := range cases {
		bad := cfg
		mutate(&bad)
		if err := bad.Validate(); err == nil {
			t.Fatalf("%s: expected validation error", name)
		}
	}
}

func TestLoopedMoEWebGPUMemoryBudgets(t *testing.T) {
	cfg := ReferenceLoopedMoEConfig()
	plan, err := PlanLoopedMoEWebGPUMemory(cfg, "f16", 4096)
	if err != nil {
		t.Fatalf("plan: %v", err)
	}
	// 2 * 4096 tokens * 4 KV heads * 128 dims * 2 bytes.
	if plan.KVBytesPerLayer != 8_388_608 {
		t.Fatalf("kv/layer %d", plan.KVBytesPerLayer)
	}
	// Distinct blocks only; loop rounds share each ring cache.
	if plan.KVBytes != 8*plan.KVBytesPerLayer {
		t.Fatalf("kv %d", plan.KVBytes)
	}
	if plan.ActivationBytes != 155_648 || plan.LoRABytes != 4_194_304 {
		t.Fatalf("activation %d lora %d", plan.ActivationBytes, plan.LoRABytes)
	}
	wantTotal := plan.KVBytes + plan.ActivationBytes + plan.LoRABytes + plan.UniformBytes
	if plan.TotalBytes != wantTotal || plan.RetainedContextLen != 4096 {
		t.Fatalf("total %d want %d retained %d", plan.TotalBytes, wantTotal, plan.RetainedContextLen)
	}
	f32Plan, err := PlanLoopedMoEWebGPUMemory(cfg, "FP32", 4096)
	if err != nil || f32Plan.KVBytes != 2*plan.KVBytes {
		t.Fatalf("f32 plan %+v err %v", f32Plan, err)
	}
	q4Plan, err := PlanLoopedMoEWebGPUMemory(cfg, "q4", 4096)
	if err != nil || q4Plan.KVBytes != plan.KVBytes/4 {
		t.Fatalf("q4 plan %+v err %v", q4Plan, err)
	}
	capped, err := PlanLoopedMoEWebGPUMemory(cfg, "f16", 16384)
	if err != nil || capped.RetainedContextLen != int(cfg.RingSlots) {
		t.Fatalf("capped %+v err %v", capped, err)
	}
	small, err := PlanLoopedMoEWebGPUMemory(cfg, "f16", 1024)
	if err != nil || small.TotalBytes >= plan.TotalBytes {
		t.Fatalf("monotonic small %+v err %v", small, err)
	}
	for _, tc := range []struct {
		format string
		ctx    int
	}{
		{"", 128}, {"f64", 128}, {"f16", 0}, {"f16", -1},
	} {
		if _, err := PlanLoopedMoEWebGPUMemory(cfg, tc.format, tc.ctx); err == nil {
			t.Fatalf("format %q ctx %d: expected error", tc.format, tc.ctx)
		}
	}
	big := cfg
	big.AttnHeads = 16
	big.KVHeads = 16
	big.RingSlots = 1 << 24
	if _, err := PlanLoopedMoEWebGPUMemory(big, "f32", 1<<24); err == nil {
		t.Fatal("expected per-buffer budget error")
	}
}

func TestLoopedMoEDispatchPlanAndUniforms(t *testing.T) {
	cfg := ReferenceLoopedMoEConfig()
	full, err := ComputeLoopedMoEDispatchPlan(cfg, 2, LoopedMoEStepOptions{
		LoRAActive: true, SeqLen: 16, AdamWElements: 4096,
	})
	if err != nil {
		t.Fatalf("full plan: %v", err)
	}
	def, err := PlanLoopedMoEDispatch(cfg, 2)
	if err != nil {
		t.Fatalf("default plan: %v", err)
	}
	// Per invocation: 8 base dispatches, 9 with LoRA; 8*4 invocations.
	if len(full.Dispatches) != 290 || len(def.Dispatches) != 257 {
		t.Fatalf("full %d default %d dispatches", len(full.Dispatches), len(def.Dispatches))
	}
	if len(full.Dispatches) <= len(def.Dispatches) {
		t.Fatal("full plan should exceed default plan")
	}
	for _, d := range full.Dispatches {
		if _, ok := LoopedMoEWGSLShaderByEntry(d.Entry); !ok {
			t.Fatalf("unknown entry %q", d.Entry)
		}
		if d.Workgroups[0] == 0 || d.Workgroups[0] > 65535 || d.Workgroups[1] > 65535 {
			t.Fatalf("dispatch %s grid %v invalid", d.Entry, d.Workgroups)
		}
	}
	if _, err := ComputeLoopedMoEDispatchPlan(cfg, 0, LoopedMoEStepOptions{}); err == nil {
		t.Fatal("batch zero: expected error")
	}
	if _, err := ComputeLoopedMoEDispatchPlan(cfg, LoopedMoEMaxBatch+1, LoopedMoEStepOptions{}); err == nil {
		t.Fatal("batch too big: expected error")
	}
	if _, err := ComputeLoopedMoEDispatchPlan(cfg, 2, LoopedMoEStepOptions{SeqLen: 40000}); err == nil {
		t.Fatal("seq grid: expected error")
	}
	u, err := LoopedMoEUniformsFor(cfg, 2, 3, 4)
	if err != nil {
		t.Fatalf("uniforms: %v", err)
	}
	if u.Words[0] != cfg.Hidden || u.Words[8] != 3 || u.Words[10] != 4 ||
		u.Words[18] != math.Float32bits(cfg.Softcap) {
		t.Fatalf("uniform words %v", u.Words)
	}
	buf := make([]byte, LoopedMoEUniformBytes)
	if err := u.Encode(buf); err != nil {
		t.Fatalf("encode: %v", err)
	}
	if got := binary.LittleEndian.Uint32(buf); got != cfg.Hidden {
		t.Fatalf("encoded hidden %d", got)
	}
	if err := u.Encode(buf[:8]); err == nil {
		t.Fatal("short encode: expected error")
	}
}
