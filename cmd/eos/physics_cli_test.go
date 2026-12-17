//go:build !noscience

package main

import (
	"encoding/json"
	"io"
	"os"
	"testing"
)

func TestVerifyPhysicsCLI(t *testing.T) {
	oldStdout := os.Stdout
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	os.Stdout = w

	runErr := runVerifyPhysics([]string{"--json"})

	if err := w.Close(); err != nil {
		os.Stdout = oldStdout
		t.Fatal(err)
	}
	os.Stdout = oldStdout
	out, err := io.ReadAll(r)
	if err != nil {
		t.Fatal(err)
	}
	if err := r.Close(); err != nil {
		t.Fatal(err)
	}
	if runErr != nil {
		t.Fatalf("runVerifyPhysics(--json) error = %v, output:\n%s", runErr, out)
	}

	var report verifyPhysicsReport
	if err := json.Unmarshal(out, &report); err != nil {
		t.Fatalf("parse JSON output: %v\n%s", err, out)
	}
	if !report.Passed {
		t.Fatalf("report.Passed = false, want true: %+v", report)
	}
	want := []string{
		"jacobi_counterexample",
		"pnp_scharfetter_gummel",
		"pb_implicit_adjoint",
		"ro_spacer_sec_opt",
		"ocean_lake_at_rest",
		"electrochem_li_conservation",
	}
	if len(report.Gates) != len(want) {
		t.Fatalf("len(gates) = %d, want %d (%d gates)", len(report.Gates), len(want), len(want))
	}
	passed := make(map[string]bool, len(report.Gates))
	for _, gate := range report.Gates {
		passed[gate.Name] = gate.Passed
		if !gate.Passed {
			t.Errorf("gate %q failed: %s", gate.Name, gate.Detail)
		}
	}
	for _, name := range want {
		isPassed, ok := passed[name]
		if !ok {
			t.Errorf("missing gate %q", name)
		} else if !isPassed {
			t.Errorf("gate %q passed = false, want true", name)
		}
	}
	if !report.OceanLakeAtRest.Passed {
		t.Errorf("ocean_lake_at_rest report passed = false, want true")
	}
	if !report.ElectrochemLiConservation.Passed {
		t.Errorf("electrochem_li_conservation report passed = false, want true")
	}
}
