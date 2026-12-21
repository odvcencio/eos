package vulkan

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestVulkanComputeShaderSources(t *testing.T) {
	for _, name := range []string{"nedo_infer.comp", "recurrent_moe_linear_subgroup.comp"} {
		name := name
		t.Run(name, func(t *testing.T) {
			src, err := os.ReadFile(name)
			if err != nil {
				t.Fatalf("read shader: %v", err)
			}
			text := string(src)
			if !strings.Contains(text, "#version 450") {
				t.Error("missing GLSL 450 version")
			}
			for i := 0; i < 8; i++ {
				if !strings.Contains(text, "binding="+string(rune('0'+i))) && !strings.Contains(text, "binding = "+string(rune('0'+i))) {
					t.Errorf("missing SSBO binding %d", i)
				}
			}
			if !strings.Contains(text, "layout(push_constant)") {
				t.Error("missing push-constant block")
			}
		})
	}
}

func TestVulkanComputeShadersCompile(t *testing.T) {
	glslang, err := exec.LookPath("glslangValidator")
	if err != nil {
		t.Skip("glslangValidator not installed")
	}
	spirvVal, err := exec.LookPath("spirv-val")
	if err != nil {
		t.Skip("spirv-val not installed")
	}
	for _, source := range []string{"nedo_infer.comp", "recurrent_moe_linear_subgroup.comp"} {
		t.Run(source, func(t *testing.T) {
			spv := filepath.Join(t.TempDir(), "shader.spv")
			cmd := exec.Command(glslang, "-V", "--target-env", "vulkan1.1", "-o", spv, source)
			if out, err := cmd.CombinedOutput(); err != nil {
				t.Fatalf("glslangValidator: %v\n%s", err, out)
			}
			cmd = exec.Command(spirvVal, "--target-env", "vulkan1.1", spv)
			if out, err := cmd.CombinedOutput(); err != nil {
				t.Fatalf("spirv-val: %v\n%s", err, out)
			}
		})
	}
}

func TestVulkanAllShadersCompileVulkan11(t *testing.T) {
	glslang, err := exec.LookPath("glslangValidator")
	if err != nil {
		t.Skip("glslangValidator not installed")
	}
	for _, source := range []string{
		"matmul.comp",
		"matmul_tiled.comp",
		"decoder.comp",
		"decoder_subgroup.comp",
		"looped_moe.comp",
		"looped_moe_subgroup.comp",
		"nedo_infer.comp",
		"nedo_infer_subgroup.comp",
		"recurrent_moe_linear.comp",
		"recurrent_moe_linear_subgroup.comp",
		"recurrent_moe_moe_tq3.comp",
		"recurrent_moe_moe_tq3_subgroup.comp",
		"recurrent_moe_state_vocab.comp",
		"glimmer_nvfp4.comp",
		"glimmer_nvfp4_subgroup.comp",
	} {
		t.Run(source, func(t *testing.T) {
			spv := filepath.Join(t.TempDir(), source+".spv")
			cmd := exec.Command(glslang, "-V", "--target-env", "vulkan1.1", "-Os", "-o", spv, source)
			if out, err := cmd.CombinedOutput(); err != nil {
				t.Fatalf("glslangValidator %s: %v\n%s", source, err, out)
			}
		})
	}
}

func TestVulkanShaderRegistry(t *testing.T) {
	sources := VulkanComputeShaderSources()
	if len(sources) != 2 {
		t.Fatalf("got %d shader specs, want 2", len(sources))
	}
	for _, name := range []string{"nedo_infer", "recurrent_moe_linear_subgroup"} {
		spec, ok := VulkanComputeShaderSpec(name)
		if !ok || spec.Source == "" {
			t.Fatalf("missing registered shader %q", name)
		}
		if src, ok := VulkanComputeShaderSource(name); !ok || src != spec.Source {
			t.Fatalf("source mismatch for %q", name)
		}
	}
}
