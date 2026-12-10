package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"m31labs.dev/eos/runtime/nedo"
)

func TestCLIImportVerifyInspect(t *testing.T) {
	dir := t.TempDir()
	cfg := nedo.DefaultConfig(32)
	w, err := nedo.NewDeterministicWeights(cfg, 99)
	if err != nil {
		t.Fatal(err)
	}

	cfgPath := filepath.Join(dir, "config.json")
	cfgBytes, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(cfgPath, cfgBytes, 0o644); err != nil {
		t.Fatal(err)
	}

	stPath := filepath.Join(dir, "nedo_h32.safetensors")
	if err := w.SaveSafetensors(stPath, "F32"); err != nil {
		t.Fatal(err)
	}

	// Build a 4-vertex ring graph golden fixture.
	rowPtr := []uint32{0, 2, 4, 6, 8}
	colIdx := []uint32{1, 3, 0, 2, 1, 3, 2, 0}
	gradCurr := []float32{
		0.2, -0.3, 0.1,
		-0.4, 0.5, -0.2,
		0.3, 0.1, -0.5,
		-0.1, -0.2, 0.4,
	}
	gradHist := make([]float32, cfg.KHis*len(gradCurr))
	dxHist := make([]float32, cfg.KHis*len(gradCurr))
	for i := range gradHist {
		gradHist[i] = float32(i%7-3) * 0.05
		dxHist[i] = float32(i%5-2) * 1e-5
	}
	golden, err := w.BuildGoldenVector(gradCurr, gradHist, dxHist, cfg.ScaleInit, rowPtr, colIdx)
	if err != nil {
		t.Fatal(err)
	}
	goldenPath := filepath.Join(dir, "golden.json")
	if err := nedo.SaveGoldenVector(goldenPath, golden); err != nil {
		t.Fatal(err)
	}

	// Test import across fp32, fp16, q8.
	for _, dtype := range []string{"fp32", "fp16", "q8"} {
		outPath := filepath.Join(dir, "out", "nedo_"+dtype+".mll")
		var stdout, stderr bytes.Buffer
		args := []string{
			"import",
			"--safetensors", stPath,
			"--config", cfgPath,
			"--out", outPath,
			"--dtype", dtype,
			"--golden", goldenPath,
			"--json",
		}
		if err := run(args, &stdout, &stderr); err != nil {
			t.Fatalf("import (%s) failed: %v (stderr=%s)", dtype, err, stderr.String())
		}
		var rep importReport
		if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
			t.Fatalf("parse import (%s) JSON: %v\n%s", dtype, err, stdout.String())
		}
		if rep.DType != dtype || rep.ParamCount != 12548 || rep.OutputBytes <= 0 {
			t.Fatalf("unexpected import (%s) report: %+v", dtype, rep)
		}
		if rep.SourceGolden == nil || !rep.SourceGolden.Passed || rep.MLLGolden == nil || !rep.MLLGolden.Passed {
			t.Fatalf("import (%s) golden verification did not pass: %+v", dtype, rep)
		}
	}

	// Test default-subcommand invocation (flags directly without "import").
	defaultOut := filepath.Join(dir, "default.mll")
	var stdout, stderr bytes.Buffer
	if err := run([]string{"--safetensors", stPath, "--out", defaultOut, "--dtype", "fp32"}, &stdout, &stderr); err != nil {
		t.Fatalf("default flag import failed: %v", err)
	}

	// Test verify subcommand on .mll.
	stdout.Reset()
	stderr.Reset()
	if err := run([]string{"verify", "--model", defaultOut, "--golden", goldenPath, "--tol", "1e-6", "--json"}, &stdout, &stderr); err != nil {
		t.Fatalf("verify failed: %v", err)
	}
	var vrep verifyReport
	if err := json.Unmarshal(stdout.Bytes(), &vrep); err != nil {
		t.Fatalf("parse verify JSON: %v", err)
	}
	if !vrep.Report.Passed || vrep.ParamCount != 12548 {
		t.Fatalf("unexpected verify report: %+v", vrep)
	}

	// Test verify fails on tampered golden expected_dx_pred.
	badGolden := golden
	badGolden.ExpectedDXPred = append([]float32(nil), golden.ExpectedDXPred...)
	badGolden.ExpectedDXPred[0] += 1.0
	badGoldenPath := filepath.Join(dir, "bad_golden.json")
	if err := nedo.SaveGoldenVector(badGoldenPath, badGolden); err != nil {
		t.Fatal(err)
	}
	if err := run([]string{"verify", "--model", defaultOut, "--golden", badGoldenPath, "--tol", "1e-4"}, &stdout, &stderr); err == nil {
		t.Fatal("expected verify to fail on tampered golden vector")
	}

	// Test inspect subcommand on q8 .mll.
	stdout.Reset()
	stderr.Reset()
	q8Path := filepath.Join(dir, "out", "nedo_q8.mll")
	if err := run([]string{"inspect", "--model", q8Path, "--json"}, &stdout, &stderr); err != nil {
		t.Fatalf("inspect failed: %v", err)
	}
	var irep inspectReport
	if err := json.Unmarshal(stdout.Bytes(), &irep); err != nil {
		t.Fatalf("parse inspect JSON: %v", err)
	}
	if irep.Format != "mll" || irep.ParamCount != 12548 || irep.DTypes["agg.w1"] != "q8" || irep.DTypes["agg.b1"] != "f32" {
		t.Fatalf("unexpected inspect report: %+v", irep)
	}
}
