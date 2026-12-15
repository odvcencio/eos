package webgpu

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestRecurrentMoEWGSLKernelsAndNagaValidation(t *testing.T) {
	kernels := RecurrentMoEWGSLKernels()
	if len(kernels) != 25 {
		t.Fatalf("expected 25 RecurrentMoE WGSL kernels, got %d", len(kernels))
	}
	nagaPath, nagaErr := exec.LookPath("naga")
	tmpDir := t.TempDir()

	for _, k := range kernels {
		got, ok := RecurrentMoEWGSLKernelByEntry(k.Entry)
		if !ok || got.SourceHash() != k.SourceHash() {
			t.Fatalf("RecurrentMoEWGSLKernelByEntry(%q) mismatch", k.Entry)
		}
		wg := k.WorkgroupSize[0] * k.WorkgroupSize[1] * k.WorkgroupSize[2]
		if wg == 0 || wg > 256 {
			t.Fatalf("%s workgroup size %v exceeds baseline WebGPU limit 256", k.Entry, k.WorkgroupSize)
		}
		if !strings.Contains(k.Source, "@compute") || !strings.Contains(k.Source, "fn "+k.Entry+"(") {
			t.Fatalf("%s missing @compute or entry signature", k.Entry)
		}
		storageCount := 0
		for idx, b := range k.Bindings {
			if b.Binding != uint32(idx) {
				t.Fatalf("%s binding[%d] has index %d", k.Entry, idx, b.Binding)
			}
			decl := fmt.Sprintf("@group(0) @binding(%d)", b.Binding)
			if !strings.Contains(k.Source, decl) {
				t.Fatalf("%s missing %s", k.Entry, decl)
			}
			if b.Kind != "uniform" {
				storageCount++
			}
		}
		if storageCount > 8 {
			t.Fatalf("%s uses %d storage buffers > baseline WebGPU limit 8", k.Entry, storageCount)
		}
		if nagaErr == nil {
			wgslPath := filepath.Join(tmpDir, k.Entry+".wgsl")
			if err := os.WriteFile(wgslPath, []byte(k.Source), 0o644); err != nil {
				t.Fatalf("write %s: %v", wgslPath, err)
			}
			out, err := exec.Command(nagaPath, "--capabilities", "none", "--compact", wgslPath).CombinedOutput()
			if err != nil {
				t.Fatalf("naga validation failed for %s: %v\n%s", k.Entry, err, string(out))
			}
		}
	}
	if nagaErr == nil {
		t.Logf("naga (%s) strictly validated all %d RecurrentMoE WGSL compute shaders with --capabilities none --compact (0 errors)", nagaPath, len(kernels))
	}
}

func TestRecurrentMoEWebGPUDispatchPlanAndSessionContract(t *testing.T) {
	cfg := DefaultRecurrentMoE35BConfig()
	layout, err := ComputeRecurrentMoEScratchLayout(cfg, 8)
	if err != nil {
		t.Fatalf("ComputeRecurrentMoEScratchLayout: %v", err)
	}
	// Verify Path A rank-8 BF16 Multi-LoRA footprint is ~5.31 MiB (5,571,840 bytes)!
	if layout.PathALoRABytes < 5_500_000 || layout.PathALoRABytes > 5_700_000 {
		t.Fatalf("unexpected Path A Multi-LoRA footprint: %d bytes", layout.PathALoRABytes)
	}
	planFull, err := ComputeRecurrentMoEDecodeDispatchPlan(cfg, 8, RecurrentMoEStepOptions{TopK: 64, SelectedLogits: true, LoRAActive: true})
	if err != nil {
		t.Fatalf("ComputeRecurrentMoEDecodeDispatchPlan(full): %v", err)
	}
	planSkip, err := ComputeRecurrentMoEDecodeDispatchPlan(cfg, 8, RecurrentMoEStepOptions{SkipReadout: true})
	if err != nil {
		t.Fatalf("ComputeRecurrentMoEDecodeDispatchPlan(skip): %v", err)
	}
	if len(planSkip.Dispatches) >= len(planFull.Dispatches) {
		t.Fatalf("SkipReadout plan (%d) should have fewer dispatches than full+LoRA (%d)", len(planSkip.Dispatches), len(planFull.Dispatches))
	}
	for _, d := range planFull.Dispatches {
		if _, ok := RecurrentMoEWGSLKernelByEntry(d.Entry); !ok {
			t.Fatalf("plan references unknown WGSL entry %q", d.Entry)
		}
		if d.Workgroups[0] > 65535 || d.Workgroups[1] > 65535 {
			t.Fatalf("dispatch %s grid %v exceeds WebGPU 65535 workgroup limit", d.Entry, d.Workgroups)
		}
	}
	sess, err := NewRecurrentMoEResidentSession(context.Background(), cfg, 8, nil)
	if err != nil {
		t.Fatalf("NewRecurrentMoEResidentSession: %v", err)
	}
	defer sess.Close()
	if sess.HasDevice() {
		t.Fatalf("expected HasDevice()==false on host build")
	}
	if err := sess.RecordDispatch("mock-encoder", "recurrentMoE_tq3_expert_matvec", [3]uint32{16, 8, 1}, RecurrentMoEUniforms{}, nil); !errors.Is(err, ErrWebGPUDeviceUnavailable) {
		t.Fatalf("expected ErrWebGPUDeviceUnavailable, got %v", err)
	}
	t.Logf("RecurrentMoE WebGPU plan verified: %d dispatches (full+Top64+Selected+LoRA), %d (SkipReadout), PathA-LoRA=%.2f MiB",
		len(planFull.Dispatches), len(planSkip.Dispatches), float64(layout.PathALoRABytes)/(1024*1024))
}
