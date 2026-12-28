//go:build !wasm

package main

import (
	"bytes"
	"encoding/json"
	"os"
	"testing"
)

// A requested GPU simulation must never report CPU steps as CUDA work.
func TestSimulateCUDARejectsInvalidSimulation(t *testing.T) {
	if _, _, _, err := openCUDASimSolver(nil, 1.0/60, 1, 2, nil); err == nil {
		t.Fatal("expected the CUDA solver constructor to reject a nil simulation")
	}
}

func TestSimulateKudaSelfContact(t *testing.T) {
	if os.Getenv("EOS_TEST_NEDO_CUDA") != "1" {
		t.Skip("set EOS_TEST_NEDO_CUDA=1")
	}
	model := writeSelfContactTestModel(t)
	var digest string
	for _, mode := range []string{"0", "all"} {
		t.Setenv("EOS_KUDA", mode)
		var stdout, stderr bytes.Buffer
		args := []string{"simulate", "--model", model, "--device", "cuda", "--side", "5", "--steps", "2", "--warmup", "1", "--self-contact"}
		if err := run(args, &stdout, &stderr); err != nil {
			t.Fatalf("%s: %v %s", mode, err, stderr.String())
		}
		var r simulationReport
		if err := json.Unmarshal(stdout.Bytes(), &r); err != nil {
			t.Fatal(err)
		}
		if r.Device != "cuda" || r.MeshCUDASubsteps+r.MeshFallbackSubsteps != 2 || r.PositionDigest == "" {
			t.Fatalf("missing solver measurements: %+v", r)
		}
		if mode == "all" && r.PositionDigest != digest {
			t.Fatal("final positions differ from CUDA")
		}
		digest = r.PositionDigest
	}
}
