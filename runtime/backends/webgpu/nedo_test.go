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
