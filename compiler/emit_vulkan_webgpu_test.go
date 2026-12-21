package compiler

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/ir/lir"
)

func TestEmitVulkanAndWebGPUAllDirectOpsValidate(t *testing.T) {
	glslang := "/usr/bin/glslangValidator"
	if _, err := os.Stat(glslang); err != nil {
		if p, lookErr := exec.LookPath("glslangValidator"); lookErr == nil {
			glslang = p
		} else {
			t.Skip("glslangValidator not installed")
		}
	}
	naga := "/home/draco/.cargo/bin/naga"
	if _, err := os.Stat(naga); err != nil {
		if p, lookErr := exec.LookPath("naga"); lookErr == nil {
			naga = p
		} else {
			t.Skip("naga not installed")
		}
	}

	type opSpec struct {
		op           string
		inputs       int
		outputs      int
		wantVulkan   []string
		wantWebGPU   []string
		wantVulkanAB []string
		wantWebGPUAB []string
	}
	specs := []opSpec{
		{
			op: "normalize", inputs: 1, outputs: 1,
			wantVulkan:   []string{"#version 450", "layout(std430, binding = 0)", "layout(push_constant)", "barrier()"},
			wantWebGPU:   []string{"@group(0) @binding(0)", "@workgroup_size(64)", "workgroupBarrier()"},
			wantVulkanAB: []string{"in0", "out0", "rows", "cols"},
			wantWebGPUAB: []string{"in0", "out0", "params", "wgid", "lid"},
		},
		{
			op: "rmsnorm", inputs: 1, outputs: 1,
			wantVulkan:   []string{"#version 450", "layout(std430, binding = 0)", "barrier()"},
			wantWebGPU:   []string{"@group(0) @binding(0)", "@workgroup_size(64)", "workgroupBarrier()"},
			wantVulkanAB: []string{"in0", "out0", "rows", "cols"},
			wantWebGPUAB: []string{"in0", "out0", "params", "wgid", "lid"},
		},
		{
			op: "layernorm", inputs: 1, outputs: 1,
			wantVulkan:   []string{"#version 450", "inversesqrt", "barrier()"},
			wantWebGPU:   []string{"inverseSqrt", "@workgroup_size(64)", "workgroupBarrier()"},
			wantVulkanAB: []string{"in0", "out0", "rows", "cols"},
			wantWebGPUAB: []string{"in0", "out0", "params", "wgid", "lid"},
		},
		{
			op: "softmax", inputs: 1, outputs: 1,
			wantVulkan:   []string{"#version 450", "exp(", "barrier()"},
			wantWebGPU:   []string{"exp(", "@workgroup_size(64)", "workgroupBarrier()"},
			wantVulkanAB: []string{"in0", "out0", "rows", "cols"},
			wantWebGPUAB: []string{"in0", "out0", "params", "wgid", "lid"},
		},
		{
			op: "gelu", inputs: 1, outputs: 1,
			wantVulkan:   []string{"#version 450", "tanh(", "0.044715"},
			wantWebGPU:   []string{"tanh(", "0.044715", "@workgroup_size(64)"},
			wantVulkanAB: []string{"in0", "out0", "elements"},
			wantWebGPUAB: []string{"in0", "out0", "params", "gid"},
		},
		{
			op: "rope", inputs: 1, outputs: 1,
			wantVulkan:   []string{"#version 450", "seq_len", "cos(", "sin("},
			wantWebGPU:   []string{"seq_len", "cos(", "sin(", "@workgroup_size(64)"},
			wantVulkanAB: []string{"in0", "out0", "rows", "cols", "seq_len"},
			wantWebGPUAB: []string{"in0", "out0", "params", "gid"},
		},
		{
			op: "binary_add", inputs: 2, outputs: 1,
			wantVulkan:   []string{"#version 450", "lhs[idx] + rhs[idx]"},
			wantWebGPU:   []string{"lhs[idx] + rhs[idx]", "@workgroup_size(64)"},
			wantVulkanAB: []string{"lhs", "rhs", "out0", "elements"},
			wantWebGPUAB: []string{"lhs", "rhs", "out0", "params", "gid"},
		},
		{
			op: "binary_sub", inputs: 2, outputs: 1,
			wantVulkan:   []string{"#version 450", "lhs[idx] - rhs[idx]"},
			wantWebGPU:   []string{"lhs[idx] - rhs[idx]", "@workgroup_size(64)"},
			wantVulkanAB: []string{"lhs", "rhs", "out0", "elements"},
			wantWebGPUAB: []string{"lhs", "rhs", "out0", "params", "gid"},
		},
		{
			op: "binary_mul", inputs: 2, outputs: 1,
			wantVulkan:   []string{"#version 450", "lhs[idx] * rhs[idx]"},
			wantWebGPU:   []string{"lhs[idx] * rhs[idx]", "@workgroup_size(64)"},
			wantVulkanAB: []string{"lhs", "rhs", "out0", "elements"},
			wantWebGPUAB: []string{"lhs", "rhs", "out0", "params", "gid"},
		},
		{
			op: "binary_div", inputs: 2, outputs: 1,
			wantVulkan:   []string{"#version 450", "lhs[idx] / rhs[idx]"},
			wantWebGPU:   []string{"lhs[idx] / rhs[idx]", "@workgroup_size(64)"},
			wantVulkanAB: []string{"lhs", "rhs", "out0", "elements"},
			wantWebGPUAB: []string{"lhs", "rhs", "out0", "params", "gid"},
		},
		{
			op: "dequant", inputs: 1, outputs: 1,
			wantVulkan:   []string{"#version 450", "out0[idx] = in0[idx]"},
			wantWebGPU:   []string{"out0[idx] = in0[idx]", "@workgroup_size(64)"},
			wantVulkanAB: []string{"in0", "out0", "elements"},
			wantWebGPUAB: []string{"in0", "out0", "params", "gid"},
		},
		{
			op: "dot", inputs: 2, outputs: 1,
			wantVulkan:   []string{"#version 450", "query[c] * docs[base + c]", "barrier()"},
			wantWebGPU:   []string{"query[c] * docs[base + c]", "workgroupBarrier()"},
			wantVulkanAB: []string{"query", "docs", "out0", "rows", "cols"},
			wantWebGPUAB: []string{"query", "docs", "out0", "params", "wgid", "lid"},
		},
		{
			op: "cosine", inputs: 2, outputs: 1,
			wantVulkan:   []string{"#version 450", "sdata_q", "sdata_d", "barrier()"},
			wantWebGPU:   []string{"sdata_q", "sdata_d", "workgroupBarrier()"},
			wantVulkanAB: []string{"query", "docs", "out0", "rows", "cols"},
			wantWebGPUAB: []string{"query", "docs", "out0", "params", "wgid", "lid"},
		},
		{
			op: "l2_distance", inputs: 2, outputs: 1,
			wantVulkan:   []string{"#version 450", "sqrt(sdata[0])", "barrier()"},
			wantWebGPU:   []string{"sqrt(sdata[0])", "workgroupBarrier()"},
			wantVulkanAB: []string{"query", "docs", "out0", "rows", "cols"},
			wantWebGPUAB: []string{"query", "docs", "out0", "params", "wgid", "lid"},
		},
	}

	tmpDir := t.TempDir()
	vulkanCount, webgpuCount := 0, 0
	for _, spec := range specs {
		t.Run(spec.op, func(t *testing.T) {
			inBindings := make([]lir.Value, spec.inputs)
			outBindings := make([]lir.Value, spec.outputs)
			kernel := lir.Kernel{
				Name:    "test_" + spec.op,
				Inputs:  inBindings,
				Outputs: outBindings,
			}
			variants, err := emitKernelVariants(kernel, spec.op)
			if err != nil {
				t.Fatalf("emitKernelVariants(%s): %v", spec.op, err)
			}
			byBackend := map[eosartifact.BackendKind]eosartifact.KernelVariant{}
			for _, v := range variants {
				byBackend[v.Backend] = v
			}

			// Verify KernelABI for all 4 native backends.
			for _, backend := range []eosartifact.BackendKind{
				eosartifact.BackendCUDA,
				eosartifact.BackendMetal,
				eosartifact.BackendVulkan,
				eosartifact.BackendWebGPU,
			} {
				v, ok := byBackend[backend]
				if !ok {
					t.Fatalf("missing %s variant", backend)
				}
				if v.ABI == nil {
					t.Fatalf("%s variant has nil ABI", backend)
				}
				if err := eosartifact.ValidateKernelVariant(kernel.Name, v); err != nil {
					t.Fatalf("ValidateKernelVariant(%s, %s): %v", kernel.Name, backend, err)
				}
				if len(v.ABI.Args) == 0 {
					t.Fatalf("%s variant has empty ABI args", backend)
				}
			}

			// Validate Vulkan GLSL 450 with glslangValidator.
			vk := byBackend[eosartifact.BackendVulkan]
			for _, want := range spec.wantVulkan {
				if !strings.Contains(vk.Source, want) {
					t.Fatalf("vulkan %s missing %q in:\n%s", spec.op, want, vk.Source)
				}
			}
			if got := abiArgNames(vk.ABI); !equalStrings(got, spec.wantVulkanAB) {
				t.Fatalf("vulkan %s ABI args = %v, want %v", spec.op, got, spec.wantVulkanAB)
			}
			vkPath := filepath.Join(tmpDir, kernel.Name+".comp")
			if err := os.WriteFile(vkPath, []byte(vk.Source), 0o644); err != nil {
				t.Fatal(err)
			}
			spvPath := filepath.Join(tmpDir, kernel.Name+".spv")
			if out, err := exec.Command(glslang, "-V", "-S", "comp", vkPath, "-o", spvPath).CombinedOutput(); err != nil {
				t.Fatalf("glslangValidator failed for %s: %v\n%s\n%s", spec.op, err, out, vk.Source)
			}
			vulkanCount++

			// Validate WebGPU WGSL with naga --capabilities none --compact.
			wg := byBackend[eosartifact.BackendWebGPU]
			for _, want := range spec.wantWebGPU {
				if !strings.Contains(wg.Source, want) {
					t.Fatalf("webgpu %s missing %q in:\n%s", spec.op, want, wg.Source)
				}
			}
			if got := abiArgNames(wg.ABI); !equalStrings(got, spec.wantWebGPUAB) {
				t.Fatalf("webgpu %s ABI args = %v, want %v", spec.op, got, spec.wantWebGPUAB)
			}
			wgPath := filepath.Join(tmpDir, kernel.Name+".wgsl")
			if err := os.WriteFile(wgPath, []byte(wg.Source), 0o644); err != nil {
				t.Fatal(err)
			}
			if out, err := exec.Command(naga, "--capabilities", "none", "--compact", wgPath).CombinedOutput(); err != nil {
				t.Fatalf("naga failed for %s: %v\n%s\n%s", spec.op, err, out, wg.Source)
			}
			webgpuCount++

			// Also verify workgroup_size(128) variant validates cleanly with naga.
			kernel128 := kernel
			kernel128.Hints = lir.ScheduleHints{Tile: []int{128}}
			src128, ok := emitNativeKernelSourceWithEmitter(webgpuNativeEmitter, kernel128, spec.op)
			if !ok {
				t.Fatalf("webgpu %s workgroup_size(128) failed to emit", spec.op)
			}
			if !strings.Contains(src128, "@workgroup_size(128)") {
				t.Fatalf("webgpu %s missing @workgroup_size(128)", spec.op)
			}
			wg128Path := filepath.Join(tmpDir, kernel.Name+"_128.wgsl")
			if err := os.WriteFile(wg128Path, []byte(src128), 0o644); err != nil {
				t.Fatal(err)
			}
			if out, err := exec.Command(naga, "--capabilities", "none", "--compact", wg128Path).CombinedOutput(); err != nil {
				t.Fatalf("naga 128 failed for %s: %v\n%s\n%s", spec.op, err, out, src128)
			}
			webgpuCount++
		})
	}
	t.Logf("validated %d Vulkan GLSL 450 shaders (glslangValidator) and %d WebGPU WGSL shaders (naga --capabilities none --compact): 0 errors", vulkanCount, webgpuCount)
}

func TestExtractKernelABIVulkanAndWebGPURejectMissingEntry(t *testing.T) {
	if _, err := extractKernelABI(eosartifact.BackendVulkan, "missing_vulkan", "#version 450\nlayout(local_size_x = 1) in;\n"); err == nil {
		t.Fatal("expected vulkan missing entry error")
	}
	if _, err := extractKernelABI(eosartifact.BackendWebGPU, "missing_webgpu", "@compute @workgroup_size(64)\nfn other_webgpu() {}\n"); err == nil {
		t.Fatal("expected webgpu missing entry error")
	}
}

func TestExtractKernelABIVulkanAndWebGPUDetails(t *testing.T) {
	kernel := lir.Kernel{
		Name:    "score",
		Inputs:  make([]lir.Value, 2),
		Outputs: make([]lir.Value, 1),
	}
	vkSrc, ok := emitNativeKernelSourceWithEmitter(vulkanNativeEmitter, kernel, "cosine")
	if !ok {
		t.Fatal("failed to emit vulkan cosine")
	}
	vkABI, err := extractKernelABI(eosartifact.BackendVulkan, "score_vulkan", vkSrc)
	if err != nil {
		t.Fatal(err)
	}
	if vkABI.Parser != kernelABIParserVulkan {
		t.Fatalf("vulkan parser = %q, want %q", vkABI.Parser, kernelABIParserVulkan)
	}
	if vkABI.Args[0].Location != "binding:0" || vkABI.Args[0].Access != "read" || vkABI.Args[0].AddressSpace != "storage" {
		t.Fatalf("unexpected vulkan arg 0: %+v", vkABI.Args[0])
	}
	if vkABI.Args[2].Location != "binding:2" || vkABI.Args[2].Access != "read_write" {
		t.Fatalf("unexpected vulkan arg 2: %+v", vkABI.Args[2])
	}
	if vkABI.Args[3].Location != "push_constant" || vkABI.Args[3].Kind != "value" {
		t.Fatalf("unexpected vulkan arg 3: %+v", vkABI.Args[3])
	}

	wgSrc, ok := emitNativeKernelSourceWithEmitter(webgpuNativeEmitter, kernel, "cosine")
	if !ok {
		t.Fatal("failed to emit webgpu cosine")
	}
	wgABI, err := extractKernelABI(eosartifact.BackendWebGPU, "score_webgpu", wgSrc)
	if err != nil {
		t.Fatal(err)
	}
	if wgABI.Parser != kernelABIParserWebGPU {
		t.Fatalf("webgpu parser = %q, want %q", wgABI.Parser, kernelABIParserWebGPU)
	}
	if wgABI.Args[0].Location != "group:0,binding:0" || wgABI.Args[0].Access != "read" || wgABI.Args[0].AddressSpace != "storage" {
		t.Fatalf("unexpected webgpu arg 0: %+v", wgABI.Args[0])
	}
	if wgABI.Args[2].Location != "group:0,binding:2" || wgABI.Args[2].Access != "read_write" {
		t.Fatalf("unexpected webgpu arg 2: %+v", wgABI.Args[2])
	}
	if wgABI.Args[3].Location != "group:0,binding:3" || wgABI.Args[3].AddressSpace != "uniform" {
		t.Fatalf("unexpected webgpu arg 3: %+v", wgABI.Args[3])
	}
}

func abiArgNames(abi *eosartifact.KernelABI) []string {
	out := make([]string, len(abi.Args))
	for i, a := range abi.Args {
		out[i] = a.Name
	}
	return out
}

func equalStrings(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
