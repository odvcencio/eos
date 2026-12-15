package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"m31labs.dev/eos/runtime/nedo"
)

func TestCLISimulate(t *testing.T) {
	dir := t.TempDir()
	w, err := nedo.NewDeterministicWeights(nedo.DefaultConfig(32), 99)
	if err != nil {
		t.Fatal(err)
	}
	model := filepath.Join(dir, "model.safetensors")
	if err := w.SaveSafetensors(model, "F32"); err != nil {
		t.Fatal(err)
	}
	mesh := filepath.Join(dir, "mesh.json")
	simulate := func(args ...string) simulationReport {
		t.Helper()
		var stdout, stderr bytes.Buffer
		if err := run(append([]string{"simulate", "--model", model, "--device", "cpu"}, args...), &stdout, &stderr); err != nil {
			t.Fatalf("%v: %s", err, stderr.String())
		}
		var r simulationReport
		if err := json.Unmarshal(stdout.Bytes(), &r); err != nil {
			t.Fatal(err)
		}
		if len(r.PositionDigest) != 64 || r.Device != "cpu" || r.LatentDim != 32 || r.MeanStepMS <= 0 {
			t.Fatal(r)
		}
		return r
	}
	withWarm := simulate("--side", "5", "--warmup", "1", "--steps", "2", "--positions")
	cold := simulate("--side", "5", "--warmup", "0", "--steps", "3")
	if withWarm.Vertices != 25 || withWarm.Warmup != 1 || withWarm.Steps != 2 || withWarm.Last.Iterations != 4 ||
		len(withWarm.Positions) != 75 || !slices.Equal(withWarm.Positions[:3], []float32{-.5, 1.2, 0}) || withWarm.PositionDigest != cold.PositionDigest || cold.Positions != nil {
		t.Fatalf("bad cloth report %+v, %+v", withWarm, cold)
	}
	colliderPath := filepath.Join(dir, "colliders.json")
	if err := os.WriteFile(colliderPath, []byte(`[{"kind":"plane","normal":[0,0,1],"offset":0.05,"stiffness":1000}]`), 0600); err != nil {
		t.Fatal(err)
	}
	withColliders := simulate("--side", "5", "--steps", "3", "--warmup", "0", "--colliders", colliderPath)
	if withColliders.Steps != 3 || withColliders.Last.MaxPenetration <= 0 || withColliders.PositionDigest == cold.PositionDigest {
		t.Fatalf("collider had no effect: collided=%+v cold=%+v", withColliders, cold)
	}
	invalidColliderPath := filepath.Join(dir, "invalid-colliders.json")
	if err := os.WriteFile(invalidColliderPath, []byte(`[{"kind":"plane","normal":[0,0,1],"offset":0.05}]`), 0600); err != nil {
		t.Fatal(err)
	}
	for _, p := range []string{filepath.Join(dir, "missing-colliders.json"), invalidColliderPath} {
		var stdout, stderr bytes.Buffer
		if runErr := run([]string{"simulate", "--model", model, "--device", "cpu", "--side", "5", "--steps", "3", "--colliders", p}, &stdout, &stderr); runErr == nil {
			t.Fatalf("expected CLI error for colliders %q, report=%s stderr=%s", p, stdout.String(), stderr.String())
		}
	}

	for _, data := range []string{
		`{"positions":[0,0,0,1,0,0,0,1,0],"triangles":[0,1,2],"pinned":[true,false,false]}`,
		`{"positions":[0,0,0,1,0,0,0,1,0,0,0,1],"tets":[0,1,2,3],"pinned":[true,false,false,false]}`,
	} {
		if err := os.WriteFile(mesh, []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
		r := simulate("--mesh", mesh, "--steps", "1", "--substeps", "2", "--iterations", "3", "--positions")
		if r.Last.Substeps != 2 || r.Last.Iterations != 3 || len(r.Positions) != 3*r.Vertices || r.Positions[1] != 0 || r.Positions[4] >= 0 {
			t.Fatal(r)
		}
	}
}

func TestSimulateRejectsInvalidOptions(t *testing.T) {
	for _, args := range [][]string{{"--device", "auto"}, {"--dt", "NaN"}, {"--steps", "0"}, {"--side", "1"}, {"--mesh", "a", "--side", "3"}, {"--dt", "1e-45"}, {"--warmup", "-1"}} {
		var out bytes.Buffer
		if err := run(append([]string{"simulate", "--model", "unused"}, args...), &out, &out); err == nil || os.IsNotExist(err) {
			t.Fatalf("expected flag rejection for %v, got %v", args, err)
		}
	}
	file := filepath.Join(t.TempDir(), "mesh.json")
	for _, s := range []string{`{}`, `{"triangles":[0,1,2],"tets":[0,1,2,3]}`, `{"triangles":[0,1,2]}{}`, `{"tets":[0],"pin":[] }`} {
		if err := os.WriteFile(file, []byte(s), 0600); err != nil {
			t.Fatal(err)
		}
		if _, err := loadSimulationMesh(file, 0); err == nil {
			t.Fatalf("accepted %q", s)
		}
	}
}

func TestRunEvalInvalidDevice(t *testing.T) {
	var stdout, stderr bytes.Buffer
	err := run([]string{"eval", "--model", "unused.mll", "--device", "bogus"}, &stdout, &stderr)
	if err == nil || !bytes.Contains([]byte(err.Error()), []byte("invalid --device")) || stdout.Len() != 0 {
		t.Fatalf("invalid eval device: output %q, error %v", stdout.String(), err)
	}
}
