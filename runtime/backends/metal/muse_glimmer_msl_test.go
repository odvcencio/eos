package metal

import (
	"regexp"
	"strconv"
	"strings"
	"testing"
)

func TestMuseGlimmerMetalSource(t *testing.T) {
	source := MuseGlimmerMetalSource()
	if strings.TrimSpace(source) == "" {
		t.Fatal("empty source")
	}
	depth := 0
	for _, r := range source {
		switch r {
		case '{':
			depth++
		case '}':
			depth--
			if depth < 0 {
				t.Fatal("unbalanced braces")
			}
		}
	}
	if depth != 0 {
		t.Fatal("unbalanced braces")
	}
	for _, token := range []string{"__syncthreads", "__shfl_xor_sync", "__ldg", "__restrict__", "make_float2", "__expf", "rsqrtf"} {
		if strings.Contains(source, token) {
			t.Errorf("forbidden token %q", token)
		}
	}
	kernels := MuseGlimmerMetalKernels()
	if len(kernels) != 44 {
		t.Fatalf("got %d kernels, want 44", len(kernels))
	}
	seen := make(map[string]bool)
	for _, spec := range kernels {
		if seen[spec.Name] || spec.Name != spec.Entry || strings.Count(source, "kernel void "+spec.Name+"(") != 1 {
			t.Errorf("missing, mismatched or duplicate kernel %s", spec.Name)
		}
		seen[spec.Name] = true
		h := spec.SourceHash()
		if len(h) != 64 || h != spec.SourceHash() {
			t.Errorf("invalid or non-deterministic hash for %s", spec.Name)
		}
	}
}

// The command encoder binds by index. Check the full binding order, including
// the two extra Q4 scale buffers that shift the remaining arguments.
func TestMuseGlimmerMetalBatchBindings(t *testing.T) {
	binding := regexp.MustCompile(`(\w+)\s*\[\[buffer\((\d+)\)\]\]`)
	for name, args := range map[string]string{
		"nvfp4_gemm_b64_mma":                  "wCodes wScales wGlobalScale x out rows cols B lut256",
		"nvfp4_qkv_gate_b64_mma":              "qC qS qScale kC kS kScale vC vS vScale gC gS gScale x outQ outK outV outGate qDim kvDim cols B lut256",
		"nvfp4_gate_up_swiglu_b64_mma":        "gC gS gScale uC uS uScale x out inter cols B lut256 outH writeH",
		"qk_norm_rope_kv_append_q4_batch_dev": "q k v kCodes kScales vCodes vScales ropeTable maxRoPEPos nQ nKV headDim dVerifyState maxSlots ropeTheta qkScale eps",
		"gqa_prefill_gate_q4_batch_dev":       "q gate kCodes kScales vCodes vScales out nQ nKV headDim dVerifyState maxSlots attnScale outH writeH",
		"qk_norm_rope_kv_append_slots":        "q k v kCache vCache ropeTable maxRoPEPos nQ nKV headDim dSlotMeta slotCap ropeTheta qkScale eps",
		"gqa_decode_gate_slots":               "q gate kCache vCache out nQ nKV headDim dSlotMeta slotCap isSliding slidingWindow attnScale outH writeH",
		"qk_norm_rope_kv_append_q4_slots":     "q k v kCodes kScales vCodes vScales ropeTable maxRoPEPos nQ nKV headDim dSlotMeta slotCap ropeTheta qkScale eps",
		"gqa_decode_gate_q4_slots":            "q gate kCodes kScales vCodes vScales out nQ nKV headDim dSlotMeta slotCap attnScale outH writeH",
		"nvfp4_lmhead_argmax_b8_mma":          "wCodes wScales wGlobalScale x vocab cols B blockBestVal blockBestIdx lut256",
		"gqa_prefill_fa2_batch_dev":           "q gate kCache vCache out nQ nKV headDim dVerifyState maxSlots isSliding slidingWindow attnScale outH writeH",
		"gqa_prefill_fa2_q4_batch_dev":        "q gate kCodes kScales vCodes vScales out nQ nKV headDim dVerifyState maxSlots attnScale outH writeH",
	} {
		t.Run(name, func(t *testing.T) {
			spec, ok := LookupMuseGlimmerMetalKernel("glimmer_metal_" + name)
			if !ok {
				t.Fatal("missing kernel registration")
			}
			_, rest, _ := strings.Cut(spec.Source, "kernel void "+spec.Entry+"(")
			signature, _, _ := strings.Cut(rest, "{")
			got := binding.FindAllStringSubmatch(signature, -1)
			want := strings.Fields(args)
			if len(got) != len(want) {
				t.Fatalf("got %d bindings, want %d", len(got), len(want))
			}
			for i, arg := range want {
				if got[i][1] != arg || got[i][2] != strconv.Itoa(i) {
					t.Errorf("got %s, want %s at buffer %d", got[i][0], arg, i)
				}
			}
		})
	}
}

func TestKudaGlimmerMetalModule(t *testing.T) {
	stock, kd := MuseGlimmerMetalSource(), KudaGlimmerMetalSource()
	for _, def := range []string{"kernel void kd_glimmer_flash_slots(", "kernel void kd_glimmer_flash_q4_slots(", "#define KD_GLIMMER_CACHE", "#define KD_GLIMMER_VOCAB", "#define KD_GLIMMER_MMA", "#define KD_GLIMMER_FLASH", "#define KD_GLIMMER_NVFP4", "#define KD_GLIMMER_ATTENTION", "kernel void kd_glimmer_norm_pair("} {
		if strings.Contains(stock, def) || strings.Count(kd, def) != 1 {
			t.Errorf("unexpected module selection for %s", def)
		}
	}
	for _, name := range []string{"kd_glimmer_project", "kd_glimmer_swiglu", "kd_glimmer_attend", "kd_glimmer_mma", "kd_glimmer_panel", "kd_glimmer_flash", "kd_vocab_project"} {
		def, use := strings.Index(kd, "void "+name+"("), strings.Index(kd, name+"<")
		if def < 0 || use < def {
			t.Errorf("missing or misplaced implementation for %s", name)
		}
	}
	for call, want := range map[string]int{
		"kd_glimmer_append(": 6, // Four FP16 routes and two shared Q4 helpers.
		"kd_glimmer_merge(":  2,
		"kd_glimmer_vocab<":  3,
		"kd_vocab_project<":  3,
	} {
		if got := strings.Count(stock, call); got != want {
			t.Errorf("%s has %d call sites, want %d", call, got, want)
		}
	}
}
