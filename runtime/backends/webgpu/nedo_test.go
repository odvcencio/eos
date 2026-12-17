package webgpu

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"m31labs.dev/eos/runtime/nedo"
)

func TestNeDOWGSLKernelsContractAndNagaValidation(t *testing.T) {
	kernels := NeDOWGSLKernels()
	wantEntries := []string{
		"nedo_rms_reduce_part",
		"nedo_rms_finalize",
		"nedo_encode_mlp",
		"nedo_csr_agg_ffn",
		"nedo_dir_head",
		"nedo_scale_pool_part",
		"nedo_scale_finalize",
		"nedo_apply_scale",
	}
	if len(kernels) != len(wantEntries) {
		t.Fatalf("NeDOWGSLKernels count = %d, want %d", len(kernels), len(wantEntries))
	}

	nagaPath, nagaErr := exec.LookPath("naga")
	tmpDir := t.TempDir()

	for i, k := range kernels {
		if k.Entry != wantEntries[i] {
			t.Fatalf("kernel[%d].Entry = %q, want %q", i, k.Entry, wantEntries[i])
		}
		got, ok := NeDOWGSLKernelByEntry(k.Entry)
		if !ok || got.SourceHash() != k.SourceHash() {
			t.Fatalf("NeDOWGSLKernelByEntry(%q) mismatch", k.Entry)
		}
		wgTotal := k.WorkgroupSize[0] * k.WorkgroupSize[1] * k.WorkgroupSize[2]
		if wgTotal == 0 || wgTotal > 256 {
			t.Fatalf("%s workgroup size %v exceeds baseline WebGPU limit 256", k.Entry, k.WorkgroupSize)
		}
		if !strings.Contains(k.Source, "@compute") || !strings.Contains(k.Source, "fn "+k.Entry+"(") {
			t.Fatalf("%s source missing @compute or entry signature", k.Entry)
		}
		if strings.Contains(strings.ToLower(k.Source), "todo") {
			t.Fatalf("%s source contains TODO marker", k.Entry)
		}

		// Verify binding specs match WGSL declarations and stay within WebGPU baseline limit (<= 8 storage buffers).
		storageCount := 0
		for idx, b := range k.Bindings {
			if b.Binding != uint32(idx) {
				t.Fatalf("%s binding[%d] has index %d", k.Entry, idx, b.Binding)
			}
			decl := fmt.Sprintf("@group(0) @binding(%d)", b.Binding)
			if !strings.Contains(k.Source, decl) {
				t.Fatalf("%s source missing %s", k.Entry, decl)
			}
			switch b.Kind {
			case "uniform":
				if !strings.Contains(k.Source, decl+" var<uniform> "+b.Name+":") {
					t.Fatalf("%s binding %d (%s) missing uniform decl", k.Entry, b.Binding, b.Name)
				}
			case "storage_read":
				storageCount++
				if !strings.Contains(k.Source, decl+" var<storage, read> "+b.Name+":") {
					t.Fatalf("%s binding %d (%s) missing storage read decl", k.Entry, b.Binding, b.Name)
				}
			case "storage_read_write":
				storageCount++
				if !strings.Contains(k.Source, decl+" var<storage, read_write> "+b.Name+":") {
					t.Fatalf("%s binding %d (%s) missing storage read_write decl", k.Entry, b.Binding, b.Name)
				}
			default:
				t.Fatalf("%s unknown binding kind %q", k.Entry, b.Kind)
			}
		}
		if storageCount > 8 {
			t.Fatalf("%s uses %d storage buffers, exceeds baseline WebGPU limit 8", k.Entry, storageCount)
		}

		// Run real naga WGSL validator under strict baseline WebGPU capabilities when present on PATH.
		if nagaErr == nil {
			wgslPath := filepath.Join(tmpDir, k.Entry+".wgsl")
			if err := os.WriteFile(wgslPath, []byte(k.Source), 0o644); err != nil {
				t.Fatalf("write %s: %v", wgslPath, err)
			}
			cmd := exec.Command(nagaPath, "--capabilities", "none", "--compact", wgslPath)
			out, err := cmd.CombinedOutput()
			if err != nil {
				t.Fatalf("naga validation failed for %s: %v\n%s", k.Entry, err, string(out))
			}
		}
	}
	if nagaErr != nil {
		t.Logf("naga not found on PATH (%v); skipped external WGSL validation", nagaErr)
	} else {
		t.Logf("naga (%s) validated all %d NeDO WGSL shaders with --capabilities none --compact", nagaPath, len(kernels))
	}
}

func TestNeDOFastWGSLSelectionAndNagaValidation(t *testing.T) {
	baseline := SelectNeDOFastWGSLKernels(WebGPUFeatureFlags{})
	f16 := SelectNeDOFastWGSLKernels(WebGPUFeatureFlags{F16: true})
	if len(baseline) == 0 || len(f16) <= len(baseline) {
		t.Fatalf("baseline/f16 kernel selections must be non-empty and f16 must add a kernel: %d/%d", len(baseline), len(f16))
	}
	for _, kernels := range [][]NeDOKernel{baseline, f16} {
		for _, k := range kernels {
			if !strings.Contains(k.Source, "@compute") || !strings.Contains(k.Source, "fn "+k.Entry+"(") {
				t.Fatalf("%s source missing compute entry", k.Entry)
			}
		}
	}
	withSubgroups := SelectNeDOFastWGSLKernels(WebGPUFeatureFlags{Subgroups: true})
	if len(withSubgroups) != len(baseline)+len(NeDOFastSubgroupWGSLKernels()) {
		t.Fatalf("subgroup selection count = %d", len(withSubgroups))
	}
	if got := withSubgroups[len(withSubgroups)-1]; got.Entry != "nedo_fast_subgroup_rms" || !strings.Contains(got.Source, "enable subgroups;") {
		t.Fatalf("subgroup selection missing subgroup kernel/source: %q", got.Entry)
	}
	if resident := SelectNeDOResidentFastKernels(WebGPUFeatureFlags{}); len(resident) == 0 {
		t.Fatal("resident fast-kernel selection is empty")
	}

	naga, err := exec.LookPath("naga")
	if err != nil {
		t.Logf("naga not found on PATH (%v); skipped external WGSL validation", err)
		return
	}
	for _, kernels := range [][]NeDOKernel{baseline, f16} {
		for _, k := range kernels {
			path := filepath.Join(t.TempDir(), k.Entry+".wgsl")
			if err := os.WriteFile(path, []byte(k.Source), 0o644); err != nil {
				t.Fatal(err)
			}
			args := []string{"--capabilities", "none", "--compact", path}
			if k.Stage == "f16" {
				args = []string{"--capabilities", "all", "--compact", path}
			}
			out, err := exec.Command(naga, args...).CombinedOutput()
			if err != nil {
				t.Fatalf("naga validation failed for %s: %v\\n%s", k.Entry, err, out)
			}
		}
	}
}

func TestNeDOUniformPackingAndDispatchPlan(t *testing.T) {
	if NeDOUniformBytes != 144 || NeDOUniformBytes%16 != 0 {
		t.Fatalf("NeDOUniformBytes = %d, want 144 (16-byte aligned)", NeDOUniformBytes)
	}

	for _, latentDim := range []int{32, 96} {
		cfg := nedo.DefaultConfig(latentDim)
		w, err := nedo.NewDeterministicWeights(cfg, uint64(latentDim))
		if err != nil {
			t.Fatal(err)
		}
		_, offs, err := w.PackFlatWeights()
		if err != nil {
			t.Fatal(err)
		}

		for _, numVerts := range []uint32{1, 17, 256, 4096, 200000} {
			plan, err := ComputeNeDODispatchPlan(cfg, numVerts)
			if err != nil {
				t.Fatalf("H=%d N=%d ComputeNeDODispatchPlan: %v", latentDim, numVerts, err)
			}
			if plan.RMSNumGroups < 1 || plan.RMSNumGroups > NeDORMSMaxWorkgroups {
				t.Fatalf("H=%d N=%d RMSNumGroups=%d out of [1, %d]", latentDim, numVerts, plan.RMSNumGroups, NeDORMSMaxWorkgroups)
			}
			if plan.PoolNumGroups < 1 || plan.PoolNumGroups > NeDOPoolMaxWorkgroups {
				t.Fatalf("H=%d N=%d PoolNumGroups=%d out of [1, %d]", latentDim, numVerts, plan.PoolNumGroups, NeDOPoolMaxWorkgroups)
			}
			for _, d := range plan.Dispatches {
				for axis, wg := range d.Workgroups {
					if wg == 0 || wg > 65535 {
						t.Fatalf("H=%d N=%d %s axis %d workgroups=%d out of [1, 65535]", latentDim, numVerts, d.Entry, axis, wg)
					}
				}
			}
			if plan.Dispatches[5].Workgroups[1] != uint32(latentDim) {
				t.Fatalf("H=%d scale_pool_part Y=%d want %d", latentDim, plan.Dispatches[5].Workgroups[1], latentDim)
			}

			u, err := BuildNeDOUniforms(cfg, offs, numVerts)
			if err != nil {
				t.Fatal(err)
			}
			raw := u.PackBytes()
			getU32 := func(slot int) uint32 {
				return binary.LittleEndian.Uint32(raw[slot*4:])
			}
			getF32 := func(slot int) float32 {
				return math.Float32frombits(getU32(slot))
			}
			if getU32(0) != numVerts || getU32(1) != uint32(latentDim) || getU32(2) != 3 || getU32(3) != 21 {
				t.Fatalf("uniform header mismatch: %d %d %d %d", getU32(0), getU32(1), getU32(2), getU32(3))
			}
			if getU32(4) != plan.RMSNumGroups || getU32(5) != plan.PoolNumGroups {
				t.Fatalf("uniform group counts mismatch: %d %d", getU32(4), getU32(5))
			}
			if getF32(6) != cfg.RMSEps || getF32(7) != cfg.LayerNormEps || getF32(8) != cfg.MaxLogScaleDelta {
				t.Fatalf("uniform float hyperparams mismatch: %v %v %v", getF32(6), getF32(7), getF32(8))
			}
			if getF32(9) != nedo.DefaultScaleMin || getF32(10) != nedo.DefaultScaleMax {
				t.Fatalf("uniform scale bounds mismatch: %v %v", getF32(9), getF32(10))
			}
			if getU32(12) != offs.EncW1 || getU32(18) != offs.AggW1 || getU32(24) != offs.DirW1 || getU32(33) != offs.ScaleB2 {
				t.Fatalf("uniform weight offset mismatch")
			}
		}
	}

	// Verify WriteBytes is strictly zero-allocation.
	cfg := nedo.DefaultConfig(96)
	w, _ := nedo.NewDeterministicWeights(cfg, 1)
	_, offs, _ := w.PackFlatWeights()
	u, _ := BuildNeDOUniforms(cfg, offs, 256)
	var scratch [NeDOUniformBytes]byte
	allocs := testing.AllocsPerRun(100, func() {
		u.WriteBytes(scratch[:])
	})
	if allocs != 0 {
		t.Fatalf("NeDOUniforms.WriteBytes allocated %.1f times, want 0", allocs)
	}
}

func TestNeDOResidentSessionHostContract(t *testing.T) {
	b := New()
	for _, latentDim := range []int{32, 96} {
		cfg := nedo.DefaultConfig(latentDim)
		w, err := nedo.NewDeterministicWeights(cfg, uint64(50+latentDim))
		if err != nil {
			t.Fatal(err)
		}
		const maxVerts uint32 = 1024
		sess, err := b.NewNeDOResidentSession(context.Background(), w, maxVerts)
		if err != nil {
			t.Fatalf("NewNeDOResidentSession(H=%d): %v", latentDim, err)
		}
		if sess.Config().LatentDim != latentDim || sess.MaxVerts() != maxVerts {
			t.Fatalf("session metadata mismatch: cfg=%+v maxVerts=%d", sess.Config(), sess.MaxVerts())
		}
		if sess.HasDevice() {
			t.Fatalf("expected HasDevice() == false on host build")
		}
		layout := sess.ScratchLayout()
		if layout.WeightsBytes != uint64(cfg.ParamCount())*4 {
			t.Fatalf("WeightsBytes = %d, want %d", layout.WeightsBytes, uint64(cfg.ParamCount())*4)
		}
		if layout.TotalBytes() == 0 {
			t.Fatalf("TotalBytes should be positive")
		}

		// Incomplete buffers must be rejected.
		if err := sess.Bind(NeDOResidentBuffers{GradCurr: "buf"}); err == nil {
			t.Fatalf("expected error for incomplete NeDOResidentBuffers")
		}

		bufs := NeDOResidentBuffers{
			GradCurr:   "grad_curr",
			GradHist:   "grad_hist",
			DXHist:     "dx_hist",
			CSRRowPtr:  "csr_row_ptr",
			CSRColIdx:  "csr_col_idx",
			ScaleState: "scale_state",
			DXPred:     "dx_pred",
		}
		if err := sess.Bind(bufs); err != nil {
			t.Fatalf("Bind valid buffers failed: %v", err)
		}

		// Validation checks on RecordOnto before device check.
		if err := sess.RecordOnto(nil, bufs, 256); err == nil || errors.Is(err, ErrWebGPUDeviceUnavailable) {
			t.Fatalf("expected nil-encoder validation error, got %v", err)
		}
		if err := sess.RecordOnto("encoder", bufs, 0); err == nil || errors.Is(err, ErrWebGPUDeviceUnavailable) {
			t.Fatalf("expected numVerts=0 validation error, got %v", err)
		}
		if err := sess.RecordOnto("encoder", bufs, maxVerts+1); err == nil || errors.Is(err, ErrWebGPUDeviceUnavailable) {
			t.Fatalf("expected numVerts>maxVerts validation error, got %v", err)
		}

		// Valid args on host build must return ErrWebGPUDeviceUnavailable cleanly.
		if err := sess.RecordOnto("encoder", bufs, 256); !errors.Is(err, ErrWebGPUDeviceUnavailable) {
			t.Fatalf("RecordOnto on host = %v, want ErrWebGPUDeviceUnavailable", err)
		}

		sess.Close()
		if err := sess.RecordOnto("encoder", bufs, 256); err == nil || errors.Is(err, ErrWebGPUDeviceUnavailable) {
			t.Fatalf("expected closed-session error, got %v", err)
		}
	}
}

func TestNeDOV2WGSLKernelsAndPlan(t *testing.T) {
	kernels := NeDOV2WGSLKernels()
	wantEntries := []string{
		"nedo_csr_agg_lap_ffn",
		"nedo_dir_local_scale_head",
		"nedo_apply_local_scale",
	}
	if len(kernels) != len(wantEntries) {
		t.Fatalf("NeDOV2WGSLKernels count = %d, want %d", len(kernels), len(wantEntries))
	}

	// Entry points must be unique within v2 and disjoint from the v1 set, and
	// the named WGSL source variables must back each descriptor.
	seen := make(map[string]bool)
	for _, k := range NeDOWGSLKernels() {
		seen[k.Entry] = true
	}
	wantSources := map[string]string{
		"nedo_csr_agg_lap_ffn":      nedoCSRAggLapFFNWGSL,
		"nedo_dir_local_scale_head": nedoDirLocalScaleHeadWGSL,
		"nedo_apply_local_scale":    nedoApplyLocalScaleWGSL,
	}
	for i, k := range kernels {
		if k.Entry != wantEntries[i] {
			t.Fatalf("v2 kernel[%d].Entry = %q, want %q", i, k.Entry, wantEntries[i])
		}
		if seen[k.Entry] {
			t.Fatalf("v2 kernel entry %q duplicates an existing entry", k.Entry)
		}
		seen[k.Entry] = true
		if k.Source != wantSources[k.Entry] {
			t.Fatalf("%s source does not match its named WGSL variable", k.Entry)
		}
		got, ok := NeDOV2WGSLKernelByEntry(k.Entry)
		if !ok || got.SourceHash() != k.SourceHash() || got.Entry != k.Entry {
			t.Fatalf("NeDOV2WGSLKernelByEntry(%q) mismatch", k.Entry)
		}
	}
	if _, ok := NeDOV2WGSLKernelByEntry("nedo_no_such_kernel"); ok {
		t.Fatalf("NeDOV2WGSLKernelByEntry accepted unknown entry")
	}

	nagaPath, nagaErr := exec.LookPath("naga")
	tmpDir := t.TempDir()
	for _, k := range kernels {
		wgTotal := k.WorkgroupSize[0] * k.WorkgroupSize[1] * k.WorkgroupSize[2]
		if wgTotal == 0 || wgTotal > 256 {
			t.Fatalf("%s workgroup size %v exceeds baseline WebGPU limit 256", k.Entry, k.WorkgroupSize)
		}
		if !strings.Contains(k.Source, "@compute") || !strings.Contains(k.Source, "fn "+k.Entry+"(") {
			t.Fatalf("%s source missing @compute or entry signature", k.Entry)
		}
		wgDecl := fmt.Sprintf("@workgroup_size(%d, %d, %d)", k.WorkgroupSize[0], k.WorkgroupSize[1], k.WorkgroupSize[2])
		if !strings.Contains(k.Source, wgDecl) {
			t.Fatalf("%s source missing %s", k.Entry, wgDecl)
		}
		if strings.Contains(strings.ToLower(k.Source), "todo") {
			t.Fatalf("%s source contains TODO marker", k.Entry)
		}

		storageCount := 0
		for idx, b := range k.Bindings {
			if b.Binding != uint32(idx) {
				t.Fatalf("%s binding[%d] has index %d", k.Entry, idx, b.Binding)
			}
			decl := fmt.Sprintf("@group(0) @binding(%d)", b.Binding)
			if !strings.Contains(k.Source, decl) {
				t.Fatalf("%s source missing %s", k.Entry, decl)
			}
			switch b.Kind {
			case "uniform":
				if !strings.Contains(k.Source, decl+" var<uniform> "+b.Name+":") {
					t.Fatalf("%s binding %d (%s) missing uniform decl", k.Entry, b.Binding, b.Name)
				}
			case "storage_read":
				storageCount++
				if !strings.Contains(k.Source, decl+" var<storage, read> "+b.Name+":") {
					t.Fatalf("%s binding %d (%s) missing storage read decl", k.Entry, b.Binding, b.Name)
				}
			case "storage_read_write":
				storageCount++
				if !strings.Contains(k.Source, decl+" var<storage, read_write> "+b.Name+":") {
					t.Fatalf("%s binding %d (%s) missing storage read_write decl", k.Entry, b.Binding, b.Name)
				}
			default:
				t.Fatalf("%s unknown binding kind %q", k.Entry, b.Kind)
			}
		}
		if storageCount > 8 {
			t.Fatalf("%s uses %d storage buffers, exceeds baseline WebGPU limit 8", k.Entry, storageCount)
		}

		if nagaErr == nil {
			wgslPath := filepath.Join(tmpDir, k.Entry+".wgsl")
			if err := os.WriteFile(wgslPath, []byte(k.Source), 0o644); err != nil {
				t.Fatalf("write %s: %v", wgslPath, err)
			}
			cmd := exec.Command(nagaPath, "--capabilities", "none", "--compact", wgslPath)
			out, err := cmd.CombinedOutput()
			if err != nil {
				t.Fatalf("naga validation failed for %s: %v\n%s", k.Entry, err, string(out))
			}
		}
	}
	if nagaErr != nil {
		t.Logf("naga not found on PATH (%v); skipped external WGSL validation", nagaErr)
	} else {
		t.Logf("naga (%s) validated all %d NeDO v2 WGSL shaders", nagaPath, len(kernels))
	}

	// Laplacian stage: [mean, v - mean] LayerNorm over 2*h <= 256 channels.
	agg := kernels[0].Source
	for _, want := range []string{"2u * h", "agg_in", "laplacian_agg", "array<f32, 256>", "[mean, v - mean]", "off_agg_ln_w", "off_agg_w1"} {
		if !strings.Contains(agg, want) {
			t.Fatalf("nedo_csr_agg_lap_ffn source missing %q", want)
		}
	}
	// Local-scale stages: the 4-channel head stores d3 clamped by the
	// uniform local_scale_max (slot 11) with the historical 2.0 fallback
	// via select(2.0, u.local_scale_max, ...); the apply stage exponentiates
	// the same bound. For nedo_v2 the uniform carries 2.0, so the numeric
	// clamp is unchanged from the former hardcoded clamp(d3, -2.0, 2.0).
	for _, want := range []string{"clamp(d3, -local_scale_max, local_scale_max)", "select(2.0, u.local_scale_max, u.local_scale_max > 0.0)", "local_scale_max: f32", "local_scale", "i * 4u", "off_dir_w2 + 3u * h"} {
		if !strings.Contains(kernels[1].Source, want) {
			t.Fatalf("nedo_dir_local_scale_head source missing %q", want)
		}
	}
	for _, want := range []string{"exp(clamp(d3, -local_scale_max, local_scale_max))", "select(2.0, u.local_scale_max, u.local_scale_max > 0.0)", "local_scale", "select(3u, 4u"} {
		if !strings.Contains(kernels[2].Source, want) {
			t.Fatalf("nedo_apply_local_scale source missing %q", want)
		}
	}

	// DefaultConfigV2(96) layout: 2 agg layers, LaplacianAgg, LocalScale.
	cfg := nedo.DefaultConfigV2(96)
	if cfg.Arch != nedo.ArchV2 || !cfg.IsV2() {
		t.Fatalf("DefaultConfigV2 arch = %q, want %q", cfg.Arch, nedo.ArchV2)
	}
	if cfg.LatentDim != 96 || cfg.EffectiveAggLayers() != 2 || !cfg.LaplacianAgg || !cfg.LocalScale {
		t.Fatalf("DefaultConfigV2(96) = %+v, want H=96 layers=2 laplacian+local", cfg)
	}
	if cfg.AggInputDim() != 192 || 2*cfg.LatentDim > 256 {
		t.Fatalf("AggInputDim = %d, want 192 (=2*96 <= 256)", cfg.AggInputDim())
	}
	if cfg.DirOutDim() != 4 {
		t.Fatalf("DirOutDim = %d, want 4", cfg.DirOutDim())
	}

	const maxVerts uint32 = 1024
	layout, err := ComputeNeDOV2ScratchLayout(cfg, maxVerts)
	if err != nil {
		t.Fatalf("ComputeNeDOV2ScratchLayout(v2): %v", err)
	}
	if layout.WeightsBytes != uint64(cfg.ParamCount())*4 {
		t.Fatalf("v2 WeightsBytes = %d, want %d", layout.WeightsBytes, uint64(cfg.ParamCount())*4)
	}
	if layout.UniformBytes != NeDOV2UniformBytes || NeDOV2UniformBytes != NeDOUniformBytes || NeDOUniformBytes != 144 {
		t.Fatalf("v2 UniformBytes = %d, want shared 144", layout.UniformBytes)
	}
	if layout.V0Bytes != uint64(maxVerts)*96*4 || layout.V1Bytes != layout.V0Bytes {
		t.Fatalf("v2 V0/V1 bytes = %d/%d, want %d", layout.V0Bytes, layout.V1Bytes, uint64(maxVerts)*96*4)
	}
	if layout.DirOutBytes != uint64(maxVerts)*4*4 {
		t.Fatalf("v2 DirOutBytes = %d, want 4 channels * %d verts * 4", layout.DirOutBytes, maxVerts)
	}
	if layout.PoolPartialsBytes != 96*uint64(NeDOPoolMaxWorkgroups)*4 {
		t.Fatalf("v2 PoolPartialsBytes = %d", layout.PoolPartialsBytes)
	}
	if layout.AggLayers != 2 || layout.NumAggLayers != 2 || layout.AggInputDim != 192 || layout.DirOutDim != 4 {
		t.Fatalf("v2 layout dims layers=%d aggIn=%d dirOut=%d, want 2/192/4", layout.AggLayers, layout.AggInputDim, layout.DirOutDim)
	}
	sum := layout.WeightsBytes + layout.UniformBytes + layout.RMSPartialsBytes + layout.V0Bytes + layout.V1Bytes + layout.DirOutBytes + layout.PoolPartialsBytes
	if layout.TotalBytes() != sum || sum == 0 {
		t.Fatalf("v2 TotalBytes = %d, want %d", layout.TotalBytes(), sum)
	}

	// The v1 layout helper must stay valid for v2 configs and agree on the
	// size-bearing fields (including the 4-channel DirOutBytes).
	v1Layout, err := ComputeNeDOScratchLayout(cfg, maxVerts)
	if err != nil {
		t.Fatalf("ComputeNeDOScratchLayout(v2 cfg): %v", err)
	}
	if v1Layout.WeightsBytes != layout.WeightsBytes || v1Layout.DirOutBytes != layout.DirOutBytes || v1Layout.UniformBytes != layout.UniformBytes {
		t.Fatalf("v1/v2 layout mismatch: v1=%+v v2=%+v", v1Layout, layout)
	}

	w, err := nedo.NewDeterministicWeights(cfg, 96)
	if err != nil {
		t.Fatal(err)
	}
	_, offs, err := w.PackFlatWeights()
	if err != nil {
		t.Fatal(err)
	}
	if len(offs.ExtraAgg) != 1 {
		t.Fatalf("v2 ExtraAgg offsets = %d, want 1 extra layer", len(offs.ExtraAgg))
	}

	for _, numVerts := range []uint32{1, 17, 256, 4096} {
		plan, err := ComputeNeDOV2DispatchPlan(cfg, numVerts)
		if err != nil {
			t.Fatalf("ComputeNeDOV2DispatchPlan(v2, N=%d): %v", numVerts, err)
		}
		if plan.NumVerts != numVerts || plan.AggLayers != 2 || plan.NumAggLayers != 2 || plan.AggInputDim != 192 || plan.DirOutDim != 4 || !plan.LaplacianAgg || !plan.LocalScale {
			t.Fatalf("v2 plan metadata mismatch for N=%d: %+v", numVerts, plan)
		}
		if len(plan.Dispatches) != 9 {
			t.Fatalf("v2 plan dispatches = %d, want 9 (7 + 2 agg layers)", len(plan.Dispatches))
		}
		wantPlanEntries := []string{
			"nedo_rms_reduce_part", "nedo_rms_finalize", "nedo_encode_mlp",
			"nedo_csr_agg_lap_ffn", "nedo_csr_agg_lap_ffn",
			"nedo_dir_local_scale_head", "nedo_scale_pool_part",
			"nedo_scale_finalize", "nedo_apply_local_scale",
		}
		for idx, d := range plan.Dispatches {
			if d.Entry != wantPlanEntries[idx] {
				t.Fatalf("v2 plan dispatch[%d] = %q, want %q", idx, d.Entry, wantPlanEntries[idx])
			}
			for axis, wg := range d.Workgroups {
				if wg == 0 || wg > 65535 {
					t.Fatalf("N=%d %s axis %d workgroups=%d out of [1, 65535]", numVerts, d.Entry, axis, wg)
				}
			}
		}
		if plan.Dispatches[6].Workgroups[1] != 96 {
			t.Fatalf("v2 scale_pool_part Y = %d, want 96", plan.Dispatches[6].Workgroups[1])
		}

		// v1 plan helper must also accept the v2 config.
		if _, err := ComputeNeDODispatchPlan(cfg, numVerts); err != nil {
			t.Fatalf("ComputeNeDODispatchPlan(v2 cfg, N=%d): %v", numVerts, err)
		}

		// Uniform flags live in slots 34/35 of the shared 144-byte layout.
		u, err := BuildNeDOV2Uniforms(cfg, offs, numVerts)
		if err != nil {
			t.Fatal(err)
		}
		if u.LaplacianAgg != 1 || u.LocalScale != 1 {
			t.Fatalf("v2 uniform flags = %d/%d, want 1/1", u.LaplacianAgg, u.LocalScale)
		}
		raw := u.PackBytes()
		if got := binary.LittleEndian.Uint32(raw[34*4:]); got != 1 {
			t.Fatalf("v2 uniform slot34 = %d, want laplacian_agg=1", got)
		}
		if got := binary.LittleEndian.Uint32(raw[35*4:]); got != 1 {
			t.Fatalf("v2 uniform slot35 = %d, want local_scale=1", got)
		}
		if got := binary.LittleEndian.Uint32(raw[1*4:]); got != 96 {
			t.Fatalf("v2 uniform latent slot = %d, want 96", got)
		}
		// Slot 11 carries f32 local_scale_max bits (2.0 for nedo_v2) while
		// keeping the shared 144-byte layout; slot 34 stays plain 1 without
		// GlobalContext.
		if got := math.Float32frombits(binary.LittleEndian.Uint32(raw[11*4:])); got != 2.0 {
			t.Fatalf("v2 uniform slot11 local_scale_max = %v, want 2.0", got)
		}
		if u.Pad0 != math.Float32bits(2.0) {
			t.Fatalf("v2 uniform Pad0 bits = %#x, want f32 bits of 2.0", u.Pad0)
		}
		// Per-layer uniforms point off_agg_* at that layer's tensors.
		u0, err := BuildNeDOV2UniformsForAggLayer(cfg, offs, numVerts, 0)
		if err != nil {
			t.Fatal(err)
		}
		if u0.Offsets.AggW1 != offs.AggW1 {
			t.Fatalf("layer0 AggW1 offset = %d, want %d", u0.Offsets.AggW1, offs.AggW1)
		}
		u1, err := BuildNeDOV2UniformsForAggLayer(cfg, offs, numVerts, 1)
		if err != nil {
			t.Fatal(err)
		}
		if u1.Offsets.AggW1 != offs.ExtraAgg[0].W1 || u1.Offsets.AggLNWeight != offs.ExtraAgg[0].LNWeight {
			t.Fatalf("layer1 agg offsets = %d/%d, want %d/%d", u1.Offsets.AggW1, u1.Offsets.AggLNWeight, offs.ExtraAgg[0].W1, offs.ExtraAgg[0].LNWeight)
		}
		if _, err := BuildNeDOV2UniformsForAggLayer(cfg, offs, numVerts, 2); err == nil {
			t.Fatalf("expected error for agg layer 2 of 2")
		}
	}

	for _, bad := range []uint32{0, NeDOMaxVerts + 1} {
		if _, err := ComputeNeDOV2DispatchPlan(cfg, bad); err == nil {
			t.Fatalf("expected error for v2 plan numVerts=%d", bad)
		}
		if _, err := ComputeNeDOV2ScratchLayout(cfg, bad); err == nil {
			t.Fatalf("expected error for v2 layout maxVerts=%d", bad)
		}
	}

	// v1 configs keep zero flags and the 3-channel direction stride.
	v1cfg := nedo.DefaultConfig(96)
	v1u, err := BuildNeDOUniforms(v1cfg, offs, 16)
	if err != nil {
		t.Fatal(err)
	}
	if v1u.LaplacianAgg != 0 || v1u.LocalScale != 0 {
		t.Fatalf("v1 uniform flags = %d/%d, want 0/0", v1u.LaplacianAgg, v1u.LocalScale)
	}
	if v1u.Pad0 != 0 {
		t.Fatalf("v1 uniform Pad0 = %#x, want 0 (no local_scale_max without LocalScale)", v1u.Pad0)
	}
	v1Plan, err := ComputeNeDOV2DispatchPlan(v1cfg, 16)
	if err != nil {
		t.Fatalf("ComputeNeDOV2DispatchPlan(v1 cfg): %v", err)
	}
	if v1Plan.AggLayers != 1 || v1Plan.DirOutDim != 3 || len(v1Plan.Dispatches) != 8 {
		t.Fatalf("v1-through-v2 plan = %+v dispatches=%d, want 1 layer/3ch/8", v1Plan, len(v1Plan.Dispatches))
	}
}

func TestNeDOV3WGSLValidatesAndPlans(t *testing.T) {
	kernels := NeDOV3WGSLKernels()
	wantEntries := []string{
		"nedo_global_mean",
		"nedo_csr_agg_lap_glob_ffn",
		"nedo_dir_local_scale_head",
		"nedo_apply_local_scale",
	}
	if len(kernels) != len(wantEntries) {
		t.Fatalf("NeDOV3WGSLKernels count = %d, want %d", len(kernels), len(wantEntries))
	}
	wantSources := map[string]string{
		"nedo_global_mean":          nedoGlobalMeanWGSL,
		"nedo_csr_agg_lap_glob_ffn": nedoCSRAggLapGlobFFNWGSL,
		"nedo_dir_local_scale_head": nedoDirLocalScaleHeadWGSL,
		"nedo_apply_local_scale":    nedoApplyLocalScaleWGSL,
	}
	for i, k := range kernels {
		if k.Entry != wantEntries[i] {
			t.Fatalf("v3 kernel[%d].Entry = %q, want %q", i, k.Entry, wantEntries[i])
		}
		if k.Source != wantSources[k.Entry] {
			t.Fatalf("%s source does not match its named WGSL variable", k.Entry)
		}
		got, ok := NeDOV3WGSLKernelByEntry(k.Entry)
		if !ok || got.SourceHash() != k.SourceHash() || got.Entry != k.Entry {
			t.Fatalf("NeDOV3WGSLKernelByEntry(%q) mismatch", k.Entry)
		}
	}
	if _, ok := NeDOV3WGSLKernelByEntry("nedo_no_such_kernel"); ok {
		t.Fatalf("NeDOV3WGSLKernelByEntry accepted unknown entry")
	}
	// The v2 list (and in particular the csr_agg_lap_ffn binding list) is
	// untouched by the v3 additions; global context lives only in v3.
	if v2 := NeDOV2WGSLKernels(); len(v2) != 3 || v2[0].Entry != "nedo_csr_agg_lap_ffn" || len(v2[0].Bindings) != 6 {
		t.Fatalf("v2 kernels changed by v3: %+v", v2)
	}

	nagaPath, nagaErr := exec.LookPath("naga")
	tmpDir := t.TempDir()
	for _, k := range kernels {
		wgTotal := k.WorkgroupSize[0] * k.WorkgroupSize[1] * k.WorkgroupSize[2]
		if wgTotal == 0 || wgTotal > 256 {
			t.Fatalf("%s workgroup size %v exceeds baseline WebGPU limit 256", k.Entry, k.WorkgroupSize)
		}
		if !strings.Contains(k.Source, "@compute") || !strings.Contains(k.Source, "fn "+k.Entry+"(") {
			t.Fatalf("%s source missing @compute or entry signature", k.Entry)
		}
		wgDecl := fmt.Sprintf("@workgroup_size(%d, %d, %d)", k.WorkgroupSize[0], k.WorkgroupSize[1], k.WorkgroupSize[2])
		if !strings.Contains(k.Source, wgDecl) {
			t.Fatalf("%s source missing %s", k.Entry, wgDecl)
		}
		if strings.Contains(strings.ToLower(k.Source), "todo") {
			t.Fatalf("%s source contains TODO marker", k.Entry)
		}

		storageCount := 0
		for idx, b := range k.Bindings {
			if b.Binding != uint32(idx) {
				t.Fatalf("%s binding[%d] has index %d", k.Entry, idx, b.Binding)
			}
			decl := fmt.Sprintf("@group(0) @binding(%d)", b.Binding)
			if !strings.Contains(k.Source, decl) {
				t.Fatalf("%s source missing %s", k.Entry, decl)
			}
			switch b.Kind {
			case "uniform":
				if !strings.Contains(k.Source, decl+" var<uniform> "+b.Name+":") {
					t.Fatalf("%s binding %d (%s) missing uniform decl", k.Entry, b.Binding, b.Name)
				}
			case "storage_read":
				storageCount++
				if !strings.Contains(k.Source, decl+" var<storage, read> "+b.Name+":") {
					t.Fatalf("%s binding %d (%s) missing storage read decl", k.Entry, b.Binding, b.Name)
				}
			case "storage_read_write":
				storageCount++
				if !strings.Contains(k.Source, decl+" var<storage, read_write> "+b.Name+":") {
					t.Fatalf("%s binding %d (%s) missing storage read_write decl", k.Entry, b.Binding, b.Name)
				}
			default:
				t.Fatalf("%s unknown binding kind %q", k.Entry, b.Kind)
			}
		}
		if storageCount > 8 {
			t.Fatalf("%s uses %d storage buffers, exceeds baseline WebGPU limit 8", k.Entry, storageCount)
		}

		if nagaErr == nil {
			wgslPath := filepath.Join(tmpDir, k.Entry+".wgsl")
			if err := os.WriteFile(wgslPath, []byte(k.Source), 0o644); err != nil {
				t.Fatalf("write %s: %v", wgslPath, err)
			}
			cmd := exec.Command(nagaPath, "--capabilities", "none", "--compact", wgslPath)
			out, err := cmd.CombinedOutput()
			if err != nil {
				t.Fatalf("naga validation failed for %s: %v\n%s", k.Entry, err, string(out))
			}
		}
	}
	if nagaErr != nil {
		t.Logf("naga not found on PATH (%v); skipped external WGSL validation", nagaErr)
	} else {
		t.Logf("naga (%s) validated all %d NeDO v3 WGSL shaders", nagaPath, len(kernels))
	}

	// Global-mean stage: per-channel mean over all vertices.
	for _, want := range []string{"g_mean", "v_in", "f32(u.num_verts)"} {
		if !strings.Contains(kernels[0].Source, want) {
			t.Fatalf("nedo_global_mean source missing %q", want)
		}
	}
	// Glob aggregation stage: [neighbor_mean, v - mean, g_mean] LayerNorm
	// over up to 3*128 = 384 channels, decoded from the slot-34 bitmask.
	agg := kernels[1].Source
	for _, want := range []string{"array<f32, 384>", "384u", "u.laplacian_agg & 1u", "u.laplacian_agg & 2u", "g_mean", "glob_off", "neighbor mean", "off_agg_ln_w", "off_agg_w1"} {
		if !strings.Contains(agg, want) {
			t.Fatalf("nedo_csr_agg_lap_glob_ffn source missing %q", want)
		}
	}
	// Heads shared with v2 clamp by the uniform local_scale_max bound.
	for idx, k := range kernels[2:] {
		for _, want := range []string{"local_scale_max: f32", "select(2.0, u.local_scale_max, u.local_scale_max > 0.0)", "clamp(d3, -local_scale_max, local_scale_max)"} {
			if !strings.Contains(k.Source, want) {
				t.Fatalf("v3 kernel[%d] %s source missing %q", idx+2, k.Entry, want)
			}
		}
	}

	// DefaultConfigV3(128): AggInputDim = 384 (= 3*128), 3 agg layers.
	cfg := nedo.DefaultConfigV3(128)
	if cfg.Arch != nedo.ArchV3 || !cfg.IsV3() {
		t.Fatalf("DefaultConfigV3 arch = %q, want %q", cfg.Arch, nedo.ArchV3)
	}
	if cfg.LatentDim != 128 || cfg.EffectiveAggLayers() != 3 || !cfg.LaplacianAgg || !cfg.GlobalContext || !cfg.LocalScale {
		t.Fatalf("DefaultConfigV3(128) = %+v, want H=128 layers=3 laplacian+global+local", cfg)
	}
	if cfg.AggInputDim() != 384 || 3*cfg.LatentDim > NeDOV3MaxAggInputDim {
		t.Fatalf("AggInputDim = %d, want 384 (=3*128 <= %d)", cfg.AggInputDim(), NeDOV3MaxAggInputDim)
	}
	if cfg.DirOutDim() != 4 || cfg.EffectiveLocalScaleMax() != 4.0 {
		t.Fatalf("DefaultConfigV3 dirOut/localScaleMax = %d/%v, want 4/4.0", cfg.DirOutDim(), cfg.EffectiveLocalScaleMax())
	}

	w, err := nedo.NewDeterministicWeights(cfg, 128)
	if err != nil {
		t.Fatal(err)
	}
	_, offs, err := w.PackFlatWeights()
	if err != nil {
		t.Fatal(err)
	}
	if len(offs.ExtraAgg) != 2 {
		t.Fatalf("v3 ExtraAgg offsets = %d, want 2 extra layers", len(offs.ExtraAgg))
	}

	wantPlanEntries := []string{
		"nedo_rms_reduce_part", "nedo_rms_finalize", "nedo_encode_mlp",
		"nedo_global_mean", "nedo_csr_agg_lap_glob_ffn",
		"nedo_global_mean", "nedo_csr_agg_lap_glob_ffn",
		"nedo_global_mean", "nedo_csr_agg_lap_glob_ffn",
		"nedo_dir_local_scale_head", "nedo_scale_pool_part",
		"nedo_scale_finalize", "nedo_apply_local_scale",
	}
	for _, numVerts := range []uint32{1, 17, 256, 4096} {
		plan, err := ComputeNeDOV3DispatchPlan(cfg, numVerts)
		if err != nil {
			t.Fatalf("ComputeNeDOV3DispatchPlan(v3, N=%d): %v", numVerts, err)
		}
		// The v2 planner must agree with the v3 planner on a v3 config.
		v2Plan, err := ComputeNeDOV2DispatchPlan(cfg, numVerts)
		if err != nil {
			t.Fatalf("ComputeNeDOV2DispatchPlan(v3 cfg, N=%d): %v", numVerts, err)
		}
		if len(v2Plan.Dispatches) != len(plan.Dispatches) {
			t.Fatalf("v2/v3 plan dispatch counts differ for N=%d: %d vs %d", numVerts, len(v2Plan.Dispatches), len(plan.Dispatches))
		}
		for i := range plan.Dispatches {
			if v2Plan.Dispatches[i] != plan.Dispatches[i] {
				t.Fatalf("v2/v3 plan dispatch[%d] mismatch for N=%d: %+v vs %+v", i, numVerts, v2Plan.Dispatches[i], plan.Dispatches[i])
			}
		}
		if plan.NumVerts != numVerts || plan.AggLayers != 3 || plan.NumAggLayers != 3 || plan.AggInputDim != 384 || plan.DirOutDim != 4 || !plan.LaplacianAgg || !plan.GlobalContext || !plan.LocalScale || plan.LocalScaleMax != 4.0 {
			t.Fatalf("v3 plan metadata mismatch for N=%d: %+v", numVerts, plan)
		}
		if len(plan.Dispatches) != len(wantPlanEntries) {
			t.Fatalf("v3 plan dispatches = %d, want %d (3 + 2*3 agg + 4)", len(plan.Dispatches), len(wantPlanEntries))
		}
		for idx, d := range plan.Dispatches {
			if d.Entry != wantPlanEntries[idx] {
				t.Fatalf("v3 plan dispatch[%d] = %q, want %q", idx, d.Entry, wantPlanEntries[idx])
			}
			for axis, wg := range d.Workgroups {
				if wg == 0 || wg > 65535 {
					t.Fatalf("N=%d %s axis %d workgroups=%d out of [1, 65535]", numVerts, d.Entry, axis, wg)
				}
			}
		}
		gm := plan.Dispatches[3].Workgroups
		if gm[0] != 1 || gm[1] != 1 || gm[2] != 1 {
			t.Fatalf("v3 global_mean workgroups = %v, want [1 1 1]", gm)
		}
		if plan.Dispatches[10].Workgroups[1] != 128 {
			t.Fatalf("v3 scale_pool_part Y = %d, want 128", plan.Dispatches[10].Workgroups[1])
		}

		// Uniforms: slot 34 = laplacian|global bitmask (3), slot 11 = f32
		// bits of local_scale_max (4.0), slot 35 = local_scale (1).
		u, err := BuildNeDOV3Uniforms(cfg, offs, numVerts)
		if err != nil {
			t.Fatal(err)
		}
		if u.LaplacianAgg != 3 || u.LocalScale != 1 {
			t.Fatalf("v3 uniform flags = %d/%d, want 3/1 (laplacian|global bitmask)", u.LaplacianAgg, u.LocalScale)
		}
		if got := math.Float32frombits(u.Pad0); got != 4.0 {
			t.Fatalf("v3 uniform Pad0 (local_scale_max) = %v, want 4.0", got)
		}
		raw := u.PackBytes()
		if got := binary.LittleEndian.Uint32(raw[34*4:]); got != 3 {
			t.Fatalf("v3 uniform slot34 = %d, want laplacian_agg bitmask=3", got)
		}
		if got := binary.LittleEndian.Uint32(raw[35*4:]); got != 1 {
			t.Fatalf("v3 uniform slot35 = %d, want local_scale=1", got)
		}
		if got := binary.LittleEndian.Uint32(raw[11*4:]); got != math.Float32bits(4.0) {
			t.Fatalf("v3 uniform slot11 bits = %#x, want f32 bits of 4.0", got)
		}
		if got := binary.LittleEndian.Uint32(raw[1*4:]); got != 128 {
			t.Fatalf("v3 uniform latent slot = %d, want 128", got)
		}
		shared, err := BuildNeDOUniforms(cfg, offs, numVerts)
		if err != nil {
			t.Fatal(err)
		}
		if shared.PackBytes() != u.PackBytes() {
			t.Fatalf("shared/v3 packed uniforms differ for N=%d", numVerts)
		}

		// Per-layer uniforms point off_agg_* at that layer's tensors.
		u2, err := BuildNeDOV3UniformsForAggLayer(cfg, offs, numVerts, 2)
		if err != nil {
			t.Fatal(err)
		}
		if u2.Offsets.AggW1 != offs.ExtraAgg[1].W1 || u2.Offsets.AggLNWeight != offs.ExtraAgg[1].LNWeight {
			t.Fatalf("layer2 agg offsets = %d/%d, want %d/%d", u2.Offsets.AggW1, u2.Offsets.AggLNWeight, offs.ExtraAgg[1].W1, offs.ExtraAgg[1].LNWeight)
		}
		if u2.LaplacianAgg != 3 || math.Float32frombits(u2.Pad0) != 4.0 {
			t.Fatalf("layer2 uniform flags/pad0 = %d/%v, want 3/4.0", u2.LaplacianAgg, math.Float32frombits(u2.Pad0))
		}
		if _, err := BuildNeDOV3UniformsForAggLayer(cfg, offs, numVerts, 3); err == nil {
			t.Fatalf("expected error for agg layer 3 of 3")
		}
	}

	for _, bad := range []uint32{0, NeDOMaxVerts + 1} {
		if _, err := ComputeNeDOV3DispatchPlan(cfg, bad); err == nil {
			t.Fatalf("expected error for v3 plan numVerts=%d", bad)
		}
		if _, err := ComputeNeDOV2DispatchPlan(cfg, bad); err == nil {
			t.Fatalf("expected error for v2 plan (v3 cfg) numVerts=%d", bad)
		}
		if _, err := ComputeNeDOV3ScratchLayout(cfg, bad); err == nil {
			t.Fatalf("expected error for v3 layout maxVerts=%d", bad)
		}
		if _, err := ComputeNeDOV2ScratchLayout(cfg, bad); err == nil {
			t.Fatalf("expected error for v2 layout (v3 cfg) maxVerts=%d", bad)
		}
	}

	const maxVerts uint32 = 1024
	layout, err := ComputeNeDOV3ScratchLayout(cfg, maxVerts)
	if err != nil {
		t.Fatalf("ComputeNeDOV3ScratchLayout(v3): %v", err)
	}
	v2Layout, err := ComputeNeDOV2ScratchLayout(cfg, maxVerts)
	if err != nil {
		t.Fatalf("ComputeNeDOV2ScratchLayout(v3 cfg): %v", err)
	}
	if layout.WeightsBytes != v2Layout.WeightsBytes || layout.GlobalMeanBytes != v2Layout.GlobalMeanBytes || layout.TotalBytes() != v2Layout.TotalBytes() {
		t.Fatalf("v2/v3 layouts differ for v3 cfg: v3=%+v v2=%+v", layout, v2Layout)
	}
	if layout.WeightsBytes != uint64(cfg.ParamCount())*4 {
		t.Fatalf("v3 WeightsBytes = %d, want %d", layout.WeightsBytes, uint64(cfg.ParamCount())*4)
	}
	if layout.UniformBytes != NeDOV3UniformBytes || NeDOV3UniformBytes != NeDOUniformBytes || NeDOUniformBytes != 144 {
		t.Fatalf("v3 UniformBytes = %d, want shared 144", layout.UniformBytes)
	}
	if layout.GlobalMeanBytes != 128*4 {
		t.Fatalf("v3 GlobalMeanBytes = %d, want %d (128 channels * 4)", layout.GlobalMeanBytes, 128*4)
	}
	if layout.V0Bytes != uint64(maxVerts)*128*4 || layout.V1Bytes != layout.V0Bytes {
		t.Fatalf("v3 V0/V1 bytes = %d/%d, want %d", layout.V0Bytes, layout.V1Bytes, uint64(maxVerts)*128*4)
	}
	if layout.DirOutBytes != uint64(maxVerts)*4*4 {
		t.Fatalf("v3 DirOutBytes = %d, want 4 channels * %d verts * 4", layout.DirOutBytes, maxVerts)
	}
	if layout.AggLayers != 3 || layout.NumAggLayers != 3 || layout.AggInputDim != 384 || layout.DirOutDim != 4 || !layout.GlobalContext || layout.LocalScaleMax != 4.0 {
		t.Fatalf("v3 layout dims layers=%d aggIn=%d dirOut=%d, want 3/384/4 global lsm=4.0: %+v", layout.AggLayers, layout.AggInputDim, layout.DirOutDim, layout)
	}
	sum := layout.WeightsBytes + layout.UniformBytes + layout.RMSPartialsBytes + layout.V0Bytes + layout.V1Bytes + layout.DirOutBytes + layout.PoolPartialsBytes + layout.GlobalMeanBytes
	if layout.TotalBytes() != sum || sum == 0 {
		t.Fatalf("v3 TotalBytes = %d, want %d", layout.TotalBytes(), sum)
	}

	// Bitmask spot check: GlobalContext without LaplacianAgg encodes 2 and
	// still plans the glob aggregation kernel (AggInputDim = 2*h).
	globOnly := nedo.DefaultConfigV2(96)
	globOnly.GlobalContext = true
	globOnly.LaplacianAgg = false
	if err := globOnly.Validate(); err != nil {
		t.Fatal(err)
	}
	gu, err := BuildNeDOUniforms(globOnly, offs, 16)
	if err != nil {
		t.Fatal(err)
	}
	if gu.LaplacianAgg != 2 {
		t.Fatalf("global-only uniform agg flags = %d, want 2 (global bit only)", gu.LaplacianAgg)
	}
	gPlan, err := ComputeNeDOV3DispatchPlan(globOnly, 16)
	if err != nil {
		t.Fatal(err)
	}
	if gPlan.AggInputDim != 192 || !gPlan.GlobalContext || gPlan.LaplacianAgg {
		t.Fatalf("global-only plan metadata = %+v, want aggIn=192 global-only", gPlan)
	}
	foundGlob := false
	for _, d := range gPlan.Dispatches {
		if d.Entry == "nedo_csr_agg_lap_glob_ffn" {
			foundGlob = true
		}
	}
	if !foundGlob {
		t.Fatalf("global-only plan missing nedo_csr_agg_lap_glob_ffn: %+v", gPlan.Dispatches)
	}
}

func TestNeDOV4WGSLValidatesAndPlans(t *testing.T) {
	kernels := NeDOV4WGSLKernels()
	wantEntries := []string{
		"nedo_v4_stats_part",
		"nedo_v4_stats_finalize",
		"nedo_v4_encode_mlp",
		"nedo_global_mean",
		"nedo_v4_csr_agg_lap_glob_ffn",
		"nedo_v4_dir_newton_head",
		"nedo_scale_pool_part",
		"nedo_scale_finalize",
		"nedo_v4_apply_newton_skip",
	}
	if len(kernels) != len(wantEntries) {
		t.Fatalf("NeDOV4WGSLKernels count = %d, want %d", len(kernels), len(wantEntries))
	}
	wantSources := map[string]string{
		"nedo_v4_stats_part":           nedoV4StatsPartWGSL,
		"nedo_v4_stats_finalize":       nedoV4StatsFinalizeWGSL,
		"nedo_v4_encode_mlp":           nedoV4EncodeMLPWGSL,
		"nedo_global_mean":             nedoGlobalMeanWGSL,
		"nedo_v4_csr_agg_lap_glob_ffn": nedoV4CSRAggLapGlobFFNWGSL,
		"nedo_v4_dir_newton_head":      nedoV4DirNewtonHeadWGSL,
		"nedo_scale_pool_part":         nedoScalePoolPartWGSL,
		"nedo_scale_finalize":          nedoScaleFinalizeWGSL,
		"nedo_v4_apply_newton_skip":    nedoV4ApplyNewtonSkipWGSL,
	}
	for i, k := range kernels {
		if k.Entry != wantEntries[i] {
			t.Fatalf("v4 kernel[%d].Entry = %q, want %q", i, k.Entry, wantEntries[i])
		}
		if k.Source != wantSources[k.Entry] {
			t.Fatalf("%s source does not match its named WGSL variable", k.Entry)
		}
		got, ok := NeDOV4WGSLKernelByEntry(k.Entry)
		if !ok || got.SourceHash() != k.SourceHash() || got.Entry != k.Entry {
			t.Fatalf("NeDOV4WGSLKernelByEntry(%q) mismatch", k.Entry)
		}
	}
	if _, ok := NeDOV4WGSLKernelByEntry("nedo_no_such_kernel"); ok {
		t.Fatalf("NeDOV4WGSLKernelByEntry accepted unknown entry")
	}
	// The v2/v3 kernel lists are untouched by the v4 additions.
	if v2 := NeDOV2WGSLKernels(); len(v2) != 3 || v2[0].Entry != "nedo_csr_agg_lap_ffn" {
		t.Fatalf("v2 kernels changed by v4: %+v", v2)
	}
	if v3 := NeDOV3WGSLKernels(); len(v3) != 4 || v3[1].Entry != "nedo_csr_agg_lap_glob_ffn" {
		t.Fatalf("v3 kernels changed by v4: %+v", v3)
	}

	nagaPath, nagaErr := exec.LookPath("naga")
	tmpDir := t.TempDir()
	for _, k := range kernels {
		wgTotal := k.WorkgroupSize[0] * k.WorkgroupSize[1] * k.WorkgroupSize[2]
		if wgTotal == 0 || wgTotal > 256 {
			t.Fatalf("%s workgroup size %v exceeds baseline WebGPU limit 256", k.Entry, k.WorkgroupSize)
		}
		if !strings.Contains(k.Source, "@compute") || !strings.Contains(k.Source, "fn "+k.Entry+"(") {
			t.Fatalf("%s source missing @compute or entry signature", k.Entry)
		}
		wgDecl := fmt.Sprintf("@workgroup_size(%d, %d, %d)", k.WorkgroupSize[0], k.WorkgroupSize[1], k.WorkgroupSize[2])
		if !strings.Contains(k.Source, wgDecl) {
			t.Fatalf("%s source missing %s", k.Entry, wgDecl)
		}
		if strings.Contains(strings.ToLower(k.Source), "todo") {
			t.Fatalf("%s source contains TODO marker", k.Entry)
		}

		storageCount := 0
		for idx, b := range k.Bindings {
			if b.Binding != uint32(idx) {
				t.Fatalf("%s binding[%d] has index %d", k.Entry, idx, b.Binding)
			}
			decl := fmt.Sprintf("@group(0) @binding(%d)", b.Binding)
			if !strings.Contains(k.Source, decl) {
				t.Fatalf("%s source missing %s", k.Entry, decl)
			}
			switch b.Kind {
			case "uniform":
				if !strings.Contains(k.Source, decl+" var<uniform> "+b.Name+":") {
					t.Fatalf("%s binding %d (%s) missing uniform decl", k.Entry, b.Binding, b.Name)
				}
			case "storage_read":
				storageCount++
				if !strings.Contains(k.Source, decl+" var<storage, read> "+b.Name+":") {
					t.Fatalf("%s binding %d (%s) missing storage read decl", k.Entry, b.Binding, b.Name)
				}
			case "storage_read_write":
				storageCount++
				if !strings.Contains(k.Source, decl+" var<storage, read_write> "+b.Name+":") {
					t.Fatalf("%s binding %d (%s) missing storage read_write decl", k.Entry, b.Binding, b.Name)
				}
			default:
				t.Fatalf("%s unknown binding kind %q", k.Entry, b.Kind)
			}
		}
		if storageCount > 8 {
			t.Fatalf("%s uses %d storage buffers, exceeds baseline WebGPU limit 8", k.Entry, storageCount)
		}

		if nagaErr == nil {
			wgslPath := filepath.Join(tmpDir, k.Entry+".wgsl")
			if err := os.WriteFile(wgslPath, []byte(k.Source), 0o644); err != nil {
				t.Fatalf("write %s: %v", wgslPath, err)
			}
			cmd := exec.Command(nagaPath, "--capabilities", "none", "--compact", wgslPath)
			out, err := cmd.CombinedOutput()
			if err != nil {
				t.Fatalf("naga validation failed for %s: %v\n%s", k.Entry, err, string(out))
			}
		}
	}
	if nagaErr != nil {
		t.Logf("naga not found on PATH (%v); skipped external WGSL validation", nagaErr)
	} else {
		t.Logf("naga (%s) validated all %d NeDO v4 WGSL shaders", nagaPath, len(kernels))
	}

	// Stats stages: global rms_g / rms_p / mean_log_h from diag_h + grad_curr.
	for _, want := range []string{"diag_h", "grad_curr", "max(diag_h[i], 1e-8)", "p_curr[base3 + 0u] = p0", "sqrt_diag[i] = sqrt(hi)", "log(hi)", "rms_partials", "precond_stats"} {
		if !strings.Contains(kernels[0].Source, want) {
			t.Fatalf("nedo_v4_stats_part source missing %q", want)
		}
	}
	for _, want := range []string{"rms_g", "rms_p", "mean_log_h", "scale_state[1] = rms_g", "scale_state[4] = rms_p", "scale_state[5] = mean_log_h"} {
		if !strings.Contains(kernels[1].Source, want) {
			t.Fatalf("nedo_v4_stats_finalize source missing %q", want)
		}
	}
	// Encode stage: 31 preconditioned features + p_curr/sqrt_diag writes.
	for _, want := range []string{"InputDim=31", "diag_h[i]", "p_curr[base3 + 0u] = p0", "sqrt_diag[i] = sqrt(hi)", "clamp(log(hi) - mean_log_h, -8.0, 8.0) / 4.0", "scale_prev_norm", "rms_p", "mean_log_h"} {
		if !strings.Contains(kernels[2].Source, want) {
			t.Fatalf("nedo_v4_encode_mlp source missing %q", want)
		}
	}
	// Edge-weighted aggregation: w_j from diag_h, v0[i] fallback.
	for _, want := range []string{"array<f32, 384>", "u.laplacian_agg & 4u", "sqrt(max(diag_h[j], 1e-8))", "let w_j = sqrt_diag[j];", "deg == 0u", "w_sum <= 0.0", "g_mean"} {
		if !strings.Contains(kernels[4].Source, want) {
			t.Fatalf("nedo_v4_csr_agg_lap_glob_ffn source missing %q", want)
		}
	}
	// Newton head writes 5 channels; reused stages keep their v3/v1 entries.
	for _, want := range []string{"dir_out[out_base + 4u] = d4", "local_scale_max"} {
		if !strings.Contains(kernels[5].Source, want) {
			t.Fatalf("nedo_v4_dir_newton_head source missing %q", want)
		}
	}
	if kernels[3].Entry != "nedo_global_mean" || kernels[6].Entry != "nedo_scale_pool_part" || kernels[7].Entry != "nedo_scale_finalize" {
		t.Fatalf("v4 reused stages out of order: %q %q %q", kernels[3].Entry, kernels[6].Entry, kernels[7].Entry)
	}
	// Newton-skip apply: the exact CPU ResidualSkip formula.
	for _, want := range []string{"exp(clamp(r3, -local_scale_max, local_scale_max))", "clamp(r4, -12.0, 12.0)", "0.5 / (1.0 + exp(-clamp(r4", "rms_p * r0 - alpha * p_curr[base3 + 0u]", "u_i * rms_p * r0"} {
		if !strings.Contains(kernels[8].Source, want) {
			t.Fatalf("nedo_v4_apply_newton_skip source missing %q", want)
		}
	}

	// DefaultConfigV4(128): InputDim=31, AggInputDim=384, 4 agg layers, DirOutDim=5.
	cfg := nedo.DefaultConfigV4(128)
	if cfg.Arch != nedo.ArchV4 || !cfg.IsV4() {
		t.Fatalf("DefaultConfigV4 arch = %q, want %q", cfg.Arch, nedo.ArchV4)
	}
	if cfg.LatentDim != 128 || cfg.KHis != 4 || cfg.InputDim != 31 {
		t.Fatalf("DefaultConfigV4(128) latent/kHis/input = %d/%d/%d, want 128/4/31", cfg.LatentDim, cfg.KHis, cfg.InputDim)
	}
	if !cfg.CurvaturePrecond || !cfg.EdgeWeightAgg || !cfg.ResidualSkip || !cfg.LaplacianAgg || !cfg.GlobalContext || !cfg.LocalScale {
		t.Fatalf("DefaultConfigV4(128) = %+v, want curvature+edge+residual+laplacian+global+local", cfg)
	}
	if cfg.EffectiveAggLayers() != 4 || cfg.AggInputDim() != 384 || cfg.DirOutDim() != 5 || cfg.EffectiveLocalScaleMax() != 4.0 {
		t.Fatalf("DefaultConfigV4 layers/aggIn/dirOut/lsm = %d/%d/%d/%v, want 4/384/5/4.0", cfg.EffectiveAggLayers(), cfg.AggInputDim(), cfg.DirOutDim(), cfg.EffectiveLocalScaleMax())
	}

	w, err := nedo.NewDeterministicWeights(cfg, 128)
	if err != nil {
		t.Fatal(err)
	}
	_, offs, err := w.PackFlatWeights()
	if err != nil {
		t.Fatal(err)
	}
	if len(offs.ExtraAgg) != 3 {
		t.Fatalf("v4 ExtraAgg offsets = %d, want 3 extra layers", len(offs.ExtraAgg))
	}

	wantPlanEntries := []string{
		"nedo_v4_stats_part", "nedo_v4_stats_finalize", "nedo_v4_encode_mlp",
		"nedo_global_mean", "nedo_v4_csr_agg_lap_glob_ffn",
		"nedo_global_mean", "nedo_v4_csr_agg_lap_glob_ffn",
		"nedo_global_mean", "nedo_v4_csr_agg_lap_glob_ffn",
		"nedo_global_mean", "nedo_v4_csr_agg_lap_glob_ffn",
		"nedo_v4_dir_newton_head", "nedo_scale_pool_part",
		"nedo_scale_finalize", "nedo_v4_apply_newton_skip",
	}
	for _, numVerts := range []uint32{1, 17, 256, 4096} {
		plan, err := ComputeNeDOV4DispatchPlan(cfg, numVerts)
		if err != nil {
			t.Fatalf("ComputeNeDOV4DispatchPlan(v4, N=%d): %v", numVerts, err)
		}
		// The v2 planner must agree with the v4 planner on a v4 config.
		v2Plan, err := ComputeNeDOV2DispatchPlan(cfg, numVerts)
		if err != nil {
			t.Fatalf("ComputeNeDOV2DispatchPlan(v4 cfg, N=%d): %v", numVerts, err)
		}
		if len(v2Plan.Dispatches) != len(plan.Dispatches) {
			t.Fatalf("v2/v4 plan dispatch counts differ for N=%d: %d vs %d", numVerts, len(v2Plan.Dispatches), len(plan.Dispatches))
		}
		for i := range plan.Dispatches {
			if v2Plan.Dispatches[i] != plan.Dispatches[i] {
				t.Fatalf("v2/v4 plan dispatch[%d] mismatch for N=%d: %+v vs %+v", i, numVerts, v2Plan.Dispatches[i], plan.Dispatches[i])
			}
		}
		if plan.NumVerts != numVerts || plan.AggLayers != 4 || plan.NumAggLayers != 4 || plan.AggInputDim != 384 || plan.DirOutDim != 5 || plan.InputDim != 31 || !plan.LaplacianAgg || !plan.GlobalContext || !plan.LocalScale || !plan.EdgeWeightAgg || !plan.CurvaturePrecond || !plan.ResidualSkip || plan.LocalScaleMax != 4.0 {
			t.Fatalf("v4 plan metadata mismatch for N=%d: %+v", numVerts, plan)
		}
		if len(plan.Dispatches) != len(wantPlanEntries) {
			t.Fatalf("v4 plan dispatches = %d, want %d (3 + 2*4 agg + 4)", len(plan.Dispatches), len(wantPlanEntries))
		}
		vert64 := (numVerts + 63) / 64
		rmsGroups := (3*numVerts + 255) / 256
		if rmsGroups > NeDORMSMaxWorkgroups {
			rmsGroups = NeDORMSMaxWorkgroups
		}
		poolGroups := (numVerts + 255) / 256
		if poolGroups > NeDOPoolMaxWorkgroups {
			poolGroups = NeDOPoolMaxWorkgroups
		}
		if plan.RMSNumGroups != rmsGroups || plan.PoolNumGroups != poolGroups {
			t.Fatalf("N=%d rms/pool groups = %d/%d, want %d/%d", numVerts, plan.RMSNumGroups, plan.PoolNumGroups, rmsGroups, poolGroups)
		}
		for idx, d := range plan.Dispatches {
			if d.Entry != wantPlanEntries[idx] {
				t.Fatalf("v4 plan dispatch[%d] = %q, want %q", idx, d.Entry, wantPlanEntries[idx])
			}
			for axis, wg := range d.Workgroups {
				if wg == 0 || wg > 65535 {
					t.Fatalf("N=%d %s axis %d workgroups=%d out of [1, 65535]", numVerts, d.Entry, axis, wg)
				}
			}
		}
		if got := plan.Dispatches[0].Workgroups; got != [3]uint32{rmsGroups, 1, 1} {
			t.Fatalf("N=%d stats_part workgroups = %v, want [%d 1 1]", numVerts, got, rmsGroups)
		}
		if got := plan.Dispatches[2].Workgroups; got != [3]uint32{vert64, 1, 1} {
			t.Fatalf("N=%d encode workgroups = %v, want [%d 1 1]", numVerts, got, vert64)
		}
		if got := plan.Dispatches[12].Workgroups; got != [3]uint32{poolGroups, 128, 1} {
			t.Fatalf("N=%d scale_pool workgroups = %v, want [%d 128 1]", numVerts, got, poolGroups)
		}
		if got := plan.Dispatches[14].Entry; got != "nedo_v4_apply_newton_skip" {
			t.Fatalf("N=%d last dispatch = %q, want nedo_v4_apply_newton_skip", numVerts, got)
		}
	}

	for _, bad := range []uint32{0, NeDOMaxVerts + 1} {
		if _, err := ComputeNeDOV4DispatchPlan(cfg, bad); err == nil {
			t.Fatalf("expected error for v4 plan numVerts=%d", bad)
		}
		if _, err := ComputeNeDOV2DispatchPlan(cfg, bad); err == nil {
			t.Fatalf("expected error for v2 plan (v4 cfg) numVerts=%d", bad)
		}
		if _, err := ComputeNeDOV4ScratchLayout(cfg, bad); err == nil {
			t.Fatalf("expected error for v4 layout maxVerts=%d", bad)
		}
		if _, err := ComputeNeDOV2ScratchLayout(cfg, bad); err == nil {
			t.Fatalf("expected error for v2 layout (v4 cfg) maxVerts=%d", bad)
		}
	}

	// Uniform packing: 144-byte layout, slot 11 = local_scale_max (4.0),
	// slot 34 agg bitmask = 7 (laplacian|global|edge-weight), slot 35
	// output bitmask = 7 (local-scale|residual-skip|curvature-precond).
	const numVerts uint32 = 17
	u, err := BuildNeDOV4Uniforms(cfg, offs, numVerts)
	if err != nil {
		t.Fatal(err)
	}
	if u.NumVerts != numVerts || u.LatentDim != 128 || u.KHis != 4 || u.InputDim != 31 {
		t.Fatalf("v4 uniform dims = %d/%d/%d/%d, want 17/128/4/31", u.NumVerts, u.LatentDim, u.KHis, u.InputDim)
	}
	if u.LaplacianAgg != 7 || u.LocalScale != 7 {
		t.Fatalf("v4 uniform slot34/slot35 = %d/%d, want agg bitmask 7 / output bitmask 7", u.LaplacianAgg, u.LocalScale)
	}
	if got := math.Float32frombits(u.Pad0); got != 4.0 {
		t.Fatalf("v4 uniform Pad0 (local_scale_max) = %v, want 4.0", got)
	}
	raw := u.PackBytes()
	if got := binary.LittleEndian.Uint32(raw[34*4:]); got != 7 {
		t.Fatalf("v4 uniform slot34 = %d, want 7", got)
	}
	if got := binary.LittleEndian.Uint32(raw[35*4:]); got != 7 {
		t.Fatalf("v4 uniform slot35 = %d, want 7", got)
	}
	if got := binary.LittleEndian.Uint32(raw[11*4:]); got != math.Float32bits(4.0) {
		t.Fatalf("v4 uniform slot11 bits = %#x, want f32 bits of 4.0", got)
	}
	if got := binary.LittleEndian.Uint32(raw[3*4:]); got != 31 {
		t.Fatalf("v4 uniform slot3 (input_dim) = %d, want 31", got)
	}
	shared, err := BuildNeDOUniforms(cfg, offs, numVerts)
	if err != nil {
		t.Fatal(err)
	}
	if shared.PackBytes() != u.PackBytes() {
		t.Fatalf("shared/v4 packed uniforms differ for N=%d", numVerts)
	}
	v2u, err := BuildNeDOV2Uniforms(cfg, offs, numVerts)
	if err != nil {
		t.Fatal(err)
	}
	if v2u.PackBytes() != u.PackBytes() {
		t.Fatalf("v2/v4 packed uniforms differ for N=%d", numVerts)
	}
	// v3 flags are unchanged by the v4 bit extensions (slot35 stays 1).
	cfgV3 := nedo.DefaultConfigV3(128)
	v3u, err := BuildNeDOV3Uniforms(cfgV3, offs, numVerts)
	if err != nil {
		t.Fatal(err)
	}
	if v3u.LaplacianAgg != 3 || v3u.LocalScale != 1 {
		t.Fatalf("v3 uniform flags regressed: slot34/slot35 = %d/%d, want 3/1", v3u.LaplacianAgg, v3u.LocalScale)
	}

	// Per-layer uniforms point off_agg_* at that layer's tensors.
	u2, err := BuildNeDOV4UniformsForAggLayer(cfg, offs, numVerts, 2)
	if err != nil {
		t.Fatal(err)
	}
	if u2.Offsets.AggW1 != offs.ExtraAgg[1].W1 || u2.Offsets.AggLNWeight != offs.ExtraAgg[1].LNWeight {
		t.Fatalf("v4 layer2 agg offsets = %d/%d, want %d/%d", u2.Offsets.AggW1, u2.Offsets.AggLNWeight, offs.ExtraAgg[1].W1, offs.ExtraAgg[1].LNWeight)
	}
	if u2.LaplacianAgg != 7 || u2.LocalScale != 7 || math.Float32frombits(u2.Pad0) != 4.0 {
		t.Fatalf("v4 layer2 uniform flags/pad0 = %d/%d/%v, want 7/7/4.0", u2.LaplacianAgg, u2.LocalScale, math.Float32frombits(u2.Pad0))
	}
	if _, err := BuildNeDOV4UniformsForAggLayer(cfg, offs, numVerts, 4); err == nil {
		t.Fatalf("expected error for agg layer 4 of 4")
	}
	if _, err := BuildNeDOV4UniformsForAggLayer(cfg, offs, numVerts, -1); err == nil {
		t.Fatalf("expected error for agg layer -1")
	}

	const maxVerts uint32 = 1024
	layout, err := ComputeNeDOV4ScratchLayout(cfg, maxVerts)
	if err != nil {
		t.Fatalf("ComputeNeDOV4ScratchLayout(v4): %v", err)
	}
	v2Layout, err := ComputeNeDOV2ScratchLayout(cfg, maxVerts)
	if err != nil {
		t.Fatalf("ComputeNeDOV2ScratchLayout(v4 cfg): %v", err)
	}
	if layout != v2Layout {
		t.Fatalf("v2/v4 layouts differ for v4 cfg: v4=%+v v2=%+v", layout, v2Layout)
	}
	if layout.WeightsBytes != uint64(cfg.ParamCount())*4 {
		t.Fatalf("v4 WeightsBytes = %d, want %d", layout.WeightsBytes, uint64(cfg.ParamCount())*4)
	}
	if layout.UniformBytes != NeDOV4UniformBytes || NeDOV4UniformBytes != NeDOUniformBytes || NeDOUniformBytes != 144 {
		t.Fatalf("v4 UniformBytes = %d, want shared 144", layout.UniformBytes)
	}
	if layout.RMSPartialsBytes != uint64(NeDORMSMaxWorkgroups)*4 {
		t.Fatalf("v4 RMSPartialsBytes = %d, want %d", layout.RMSPartialsBytes, uint64(NeDORMSMaxWorkgroups)*4)
	}
	if layout.GlobalMeanBytes != 128*4 {
		t.Fatalf("v4 GlobalMeanBytes = %d, want %d (128 channels * 4)", layout.GlobalMeanBytes, 128*4)
	}
	if layout.V0Bytes != uint64(maxVerts)*128*4 || layout.V1Bytes != layout.V0Bytes {
		t.Fatalf("v4 V0/V1 bytes = %d/%d, want %d", layout.V0Bytes, layout.V1Bytes, uint64(maxVerts)*128*4)
	}
	if layout.DirOutBytes != uint64(maxVerts)*5*4 {
		t.Fatalf("v4 DirOutBytes = %d, want 5 channels * %d verts * 4", layout.DirOutBytes, maxVerts)
	}
	if layout.DiagHBytes != uint64(maxVerts)*4 {
		t.Fatalf("v4 DiagHBytes = %d, want %d", layout.DiagHBytes, uint64(maxVerts)*4)
	}
	if layout.PCurrBytes != uint64(maxVerts)*3*4 {
		t.Fatalf("v4 PCurrBytes = %d, want %d", layout.PCurrBytes, uint64(maxVerts)*3*4)
	}
	if layout.SqrtDiagBytes != uint64(maxVerts)*4 {
		t.Fatalf("v4 SqrtDiagBytes = %d, want %d", layout.SqrtDiagBytes, uint64(maxVerts)*4)
	}
	if layout.PrecondStatsBytes != uint64(NeDORMSMaxWorkgroups)*2*4 {
		t.Fatalf("v4 PrecondStatsBytes = %d, want %d (groups * (sum_p2,sum_log) * 4)", layout.PrecondStatsBytes, uint64(NeDORMSMaxWorkgroups)*2*4)
	}
	if layout.AggLayers != 4 || layout.NumAggLayers != 4 || layout.AggInputDim != 384 || layout.DirOutDim != 5 || layout.InputDim != 31 || !layout.GlobalContext || !layout.LaplacianAgg || !layout.LocalScale || !layout.EdgeWeightAgg || !layout.CurvaturePrecond || !layout.ResidualSkip || layout.LocalScaleMax != 4.0 {
		t.Fatalf("v4 layout dims/flags mismatch: %+v", layout)
	}
	sum := layout.WeightsBytes + layout.UniformBytes + layout.RMSPartialsBytes + layout.V0Bytes + layout.V1Bytes + layout.DirOutBytes + layout.PoolPartialsBytes + layout.GlobalMeanBytes + layout.DiagHBytes + layout.PCurrBytes + layout.SqrtDiagBytes + layout.PrecondStatsBytes
	if layout.TotalBytes() != sum || sum == 0 {
		t.Fatalf("v4 TotalBytes = %d, want %d", layout.TotalBytes(), sum)
	}
	if NeDOV4ScaleStateFloats != 6 {
		t.Fatalf("NeDOV4ScaleStateFloats = %d, want 6", NeDOV4ScaleStateFloats)
	}
}
