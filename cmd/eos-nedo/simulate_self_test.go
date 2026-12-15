package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"m31labs.dev/eos/runtime/nedo"
)

func writeSelfContactTestModel(t *testing.T) string {
	t.Helper()
	w, err := nedo.NewDeterministicWeights(nedo.DefaultConfig(32), 99)
	if err != nil {
		t.Fatal(err)
	}
	model := filepath.Join(t.TempDir(), "model.safetensors")
	if err := w.SaveSafetensors(model, "F32"); err != nil {
		t.Fatal(err)
	}
	return model
}

func runSelfContactSimulate(t *testing.T, model string, args ...string) (string, simulationReport) {
	t.Helper()
	var stdout, stderr bytes.Buffer
	full := append([]string{"simulate", "--model", model, "--device", "cpu"}, args...)
	if err := run(full, &stdout, &stderr); err != nil {
		t.Fatalf("simulate %v: %v: %s", args, err, stderr.String())
	}
	var r simulationReport
	if err := json.Unmarshal(stdout.Bytes(), &r); err != nil {
		t.Fatal(err)
	}
	if r.Device != "cpu" {
		t.Fatalf("expected cpu report, got %+v", r)
	}
	return stdout.String(), r
}

func assertNoCPUSelfContactCUDACounters(t *testing.T, raw string) {
	t.Helper()
	for _, key := range []string{`"mesh_cuda_substeps"`, `"mesh_fallback_substeps"`} {
		if strings.Contains(raw, key) {
			t.Fatalf("CPU report must omit CUDA-only counter %s: %s", key, raw)
		}
	}
}

func TestCLISimulateSelfContactCPUCloth(t *testing.T) {
	model := writeSelfContactTestModel(t)

	withoutRaw, _ := runSelfContactSimulate(t, model, "--side", "5", "--steps", "2", "--warmup", "0")
	assertNoCPUSelfContactCUDACounters(t, withoutRaw)
	if strings.Contains(withoutRaw, `"self_contact"`) {
		t.Fatalf("self_contact must be omitted without --self-contact: %s", withoutRaw)
	}

	withRaw, report := runSelfContactSimulate(t, model, "--side", "5", "--steps", "2", "--warmup", "0", "--self-contact")
	assertNoCPUSelfContactCUDACounters(t, withRaw)
	if !report.SelfContact {
		t.Fatalf("expected self_contact=true with --self-contact, got %s", withRaw)
	}
}

func TestCLISimulateSelfContactRejectsTet(t *testing.T) {
	model := writeSelfContactTestModel(t)
	mesh := filepath.Join(filepath.Dir(model), "tet.json")
	data := `{"positions":[0,0,0,1,0,0,0,1,0,0,0,1],"tets":[0,1,2,3],"pinned":[true,false,false,false]}`
	if err := os.WriteFile(mesh, []byte(data), 0600); err != nil {
		t.Fatal(err)
	}

	// Control: the same tet mesh is accepted without the flag.
	runSelfContactSimulate(t, model, "--mesh", mesh, "--steps", "1")

	var stdout, stderr bytes.Buffer
	err := run([]string{"simulate", "--model", model, "--device", "cpu", "--mesh", mesh, "--steps", "1", "--self-contact"}, &stdout, &stderr)
	if err == nil {
		t.Fatalf("expected --self-contact to reject tet mesh, report=%s stderr=%s", stdout.String(), stderr.String())
	}
	if stdout.Len() != 0 {
		t.Fatalf("rejected tet self-contact must not emit a report, got %s", stdout.String())
	}
	combined := strings.ToLower(err.Error() + " " + stderr.String())
	if !strings.Contains(combined, "self-contact") && !strings.Contains(combined, "self_contact") {
		t.Fatalf("tet rejection must explicitly mention self-contact, error=%v stderr=%s", err, stderr.String())
	}
}
