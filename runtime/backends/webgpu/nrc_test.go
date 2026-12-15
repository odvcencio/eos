package webgpu

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"m31labs.dev/eos/runtime/nrc"
)

func TestNRCWGSLKernelsAndNagaValidation(t *testing.T) {
	kernels := NRCWGSLKernels()
	wantEntries := []string{
		"nrc_query_radiance",
		"nrc_train_forward_backward",
		"nrc_train_adam_update",
	}
	if len(kernels) != len(wantEntries) {
		t.Fatalf("NRCWGSLKernels count = %d, want %d", len(kernels), len(wantEntries))
	}

	nagaPath, nagaErr := resolveNagaPath()
	if nagaErr != nil {
		t.Fatalf("naga validator required for NRC WGSL verification: %v", nagaErr)
	}
	tmpDir := t.TempDir()
	validated := 0

	for i, k := range kernels {
		if k.Entry != wantEntries[i] {
			t.Fatalf("kernel[%d].Entry = %q, want %q", i, k.Entry, wantEntries[i])
		}
		got, ok := NRCWGSLKernelByEntry(k.Entry)
		if !ok || got.SourceHash() != k.SourceHash() {
			t.Fatalf("NRCWGSLKernelByEntry(%q) mismatch", k.Entry)
		}
		if k.WorkgroupSize != [3]int{64, 1, 1} {
			t.Fatalf("%s WorkgroupSize = %v, want [64 1 1]", k.Entry, k.WorkgroupSize)
		}
		if !strings.Contains(k.Source, "@workgroup_size(64, 1, 1)") || !strings.Contains(k.Source, "fn "+k.Entry+"(") {
			t.Fatalf("%s missing @workgroup_size(64, 1, 1) or entry signature", k.Entry)
		}
		storageCount := strings.Count(k.Source, "var<storage,")
		if storageCount == 0 || storageCount > 8 {
			t.Fatalf("%s uses %d storage buffers, must be in [1, 8]", k.Entry, storageCount)
		}

		wgslPath := filepath.Join(tmpDir, k.Entry+".wgsl")
		if err := os.WriteFile(wgslPath, []byte(k.Source), 0o644); err != nil {
			t.Fatalf("write %s: %v", wgslPath, err)
		}
		cmd := exec.Command(nagaPath, "--capabilities", "none", "--compact", wgslPath)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("naga validation failed for %s: %v\n%s", k.Entry, err, string(out))
		}
		validated++
	}
	if validated != 3 {
		t.Fatalf("validated %d NRC shaders, want 3", validated)
	}
	t.Logf("naga (%s) validated %d/3 NRC WGSL kernels with --capabilities none --compact (0 errors)", nagaPath, validated)
}

func TestNRCUniformPackingZeroAllocAndSessionContract(t *testing.T) {
	if NRCUniformBytes != 128 || NRCUniformBytes%16 != 0 {
		t.Fatalf("NRCUniformBytes = %d, want 128 (16-byte aligned)", NRCUniformBytes)
	}

	cfg := nrc.DefaultConfig()
	w, err := nrc.NewDeterministicWeights(cfg, 2026)
	if err != nil {
		t.Fatalf("NewDeterministicWeights: %v", err)
	}
	_, offs, err := w.PackFlatWeights()
	if err != nil {
		t.Fatalf("PackFlatWeights: %v", err)
	}

	u := BuildNRCUniforms(cfg, offs, 65536, 1024, 4, cfg.LearningRate, 5)
	raw := u.PackBytes()
	getU := func(slot int) uint32 { return binary.LittleEndian.Uint32(raw[slot*4:]) }
	getF := func(slot int) float32 { return math.Float32frombits(getU(slot)) }

	if getU(0) != 65536 || getU(1) != 1024 || getU(2) != 64 || getU(3) != 4 || getU(4) != 6 || getU(5) != 48 {
		t.Fatalf("NRC uniform header mismatch: %d %d %d %d %d %d", getU(0), getU(1), getU(2), getU(3), getU(4), getU(5))
	}
	if getU(10) != offs.TotalElements || getU(20) != offs.HiddenW[0] || getU(28) != offs.OutW || getU(29) != offs.OutB {
		t.Fatalf("NRC uniform offsets mismatch")
	}
	if getF(12) != cfg.LearningRate || getF(13) != cfg.EffectiveGradClip() {
		t.Fatalf("NRC uniform lr/clip mismatch: %g %g", getF(12), getF(13))
	}

	var scratch [NRCUniformBytes]byte
	allocs := testing.AllocsPerRun(100, func() {
		u.WriteBytes(scratch[:])
	})
	if allocs != 0 {
		t.Fatalf("NRCUniforms.WriteBytes allocated %.1f times, want 0", allocs)
	}

	// Verify PackNRCQueryRecords layout.
	packedQ := PackNRCQueryRecords([]NRCQueryRecord{{
		Pos:       [3]float32{1, 2, 3},
		Roughness: 0.4,
		ViewDir:   [3]float32{0, 0, 1},
		Valid:     true,
		Normal:    [3]float32{0, 1, 0},
		Albedo:    [3]float32{0.8, 0.2, 0.1},
	}})
	if len(packedQ) != int(NRCQueryStrideFloats) || packedQ[7] != 1.0 || packedQ[12] != 0.8 {
		t.Fatalf("unexpected PackNRCQueryRecords layout: %v", packedQ)
	}

	// Session host contract + dispatch bounds.
	b := New()
	b.SetExternalDevice("fake-gosx-device")
	sess, err := b.NewNRCResidentSession(context.Background(), w, 262144, 2048)
	if err != nil {
		t.Fatalf("NewNRCResidentSession: %v", err)
	}
	defer sess.Close()

	if sess.HasDevice() {
		t.Fatalf("expected HasDevice() == false on host build")
	}
	layout := sess.ScratchLayout()
	if layout.WeightsBytes != uint64(cfg.ParamCount())*4 || layout.TotalBytes() == 0 {
		t.Fatalf("unexpected NRCScratchLayout: %+v", layout)
	}

	qPlan, err := sess.QueryDispatchPlan(1920 * 1080 / 8)
	if err != nil {
		t.Fatalf("QueryDispatchPlan: %v", err)
	}
	if len(qPlan.Dispatches) != 1 || qPlan.Dispatches[0].Workgroups[0] == 0 || qPlan.Dispatches[0].Workgroups[0] > 65535 {
		t.Fatalf("unexpected query dispatch plan: %+v", qPlan)
	}
	tPlan, err := sess.TrainDispatchPlan(1024)
	if err != nil {
		t.Fatalf("TrainDispatchPlan: %v", err)
	}
	if len(tPlan.Dispatches) != 2 {
		t.Fatalf("TrainDispatchPlan len = %d, want 2", len(tPlan.Dispatches))
	}
	for _, d := range tPlan.Dispatches {
		if _, ok := NRCWGSLKernelByEntry(d.Entry); !ok {
			t.Fatalf("unknown NRC entry %q", d.Entry)
		}
		if d.Workgroups[0] == 0 || d.Workgroups[0] > 65535 {
			t.Fatalf("%s workgroups %v out of bounds", d.Entry, d.Workgroups)
		}
	}

	qBind := NRCQueryBindings{Queries: "q", OutRadiance: "out", OutStride: 4}
	tBind := NRCTrainBindings{TrainQueries: "tq", TrainTargets: "tt"}
	if err := sess.BindQuery(qBind); err != nil {
		t.Fatalf("BindQuery: %v", err)
	}
	if err := sess.BindTrain(tBind); err != nil {
		t.Fatalf("BindTrain: %v", err)
	}
	if err := sess.RecordQueryOnto(nil, qBind, 64); err == nil || errors.Is(err, ErrWebGPUDeviceUnavailable) {
		t.Fatalf("expected nil-encoder error on RecordQueryOnto, got %v", err)
	}
	if err := sess.RecordQueryOnto("enc", qBind, 262145); err == nil || errors.Is(err, ErrWebGPUDeviceUnavailable) {
		t.Fatalf("expected overflow error on RecordQueryOnto, got %v", err)
	}
	if err := sess.RecordQueryOnto("enc", qBind, 1024); !errors.Is(err, ErrWebGPUDeviceUnavailable) {
		t.Fatalf("RecordQueryOnto on host = %v, want ErrWebGPUDeviceUnavailable", err)
	}
	if err := sess.RecordTrainStepOnto("enc", tBind, 256, 1e-2); !errors.Is(err, ErrWebGPUDeviceUnavailable) {
		t.Fatalf("RecordTrainStepOnto on host = %v, want ErrWebGPUDeviceUnavailable", err)
	}
}
