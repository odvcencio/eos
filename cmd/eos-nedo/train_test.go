//go:build !notrain && !wasm

package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestRunTrainSmoke trains with the CLI, then verifies and seals the bundle
// with the other subcommands: the full Eos path of the Colab notebook.
func TestRunTrainSmoke(t *testing.T) {
	dir := t.TempDir()
	var stdout, stderr bytes.Buffer
	if err := run([]string{"train", "--smoke", "--latent-dim", "32", "--output-dir", dir}, &stdout, &stderr); err != nil {
		t.Fatalf("train: %v\n%s", err, stderr.String())
	}
	out := stdout.String()
	for _, want := range []string{"[step     20/20]", "=== NeDO-32 Summary", "Hanging sheet (30 iters, N=64)", "nedo-32-report.json"} {
		if !strings.Contains(out, want) {
			t.Errorf("train output has no %q:\n%s", want, out)
		}
	}
	st := filepath.Join(dir, "nedo-32-fp32.safetensors")
	cfg := filepath.Join(dir, "nedo-32.config.json")
	golden := filepath.Join(dir, "nedo-32-golden.json")

	stdout.Reset()
	if err := run([]string{"verify", "--model", st, "--config", cfg, "--golden", golden, "--tol", "1e-9", "--json"}, &stdout, &stderr); err != nil {
		t.Fatalf("verify: %v\n%s", err, stderr.String())
	}
	var rep verifyReport
	if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
		t.Fatal(err)
	}
	if !rep.Report.Passed || rep.Config.LatentDim != 32 {
		t.Fatalf("verify report: %+v", rep)
	}

	for _, dtype := range []string{"fp16", "q8"} {
		mll := filepath.Join(dir, "nedo-32-"+dtype+".mll")
		stdout.Reset()
		if err := run([]string{"import", "--safetensors", st, "--config", cfg, "--dtype", dtype, "--golden", golden, "--out", mll, "--json"}, &stdout, &stderr); err != nil {
			t.Fatalf("import %s: %v\n%s", dtype, err, stderr.String())
		}
		if info, err := os.Stat(mll); err != nil || info.Size() == 0 {
			t.Fatalf("import %s wrote no file: %v", dtype, err)
		}
	}

	stdout.Reset()
	if err := run([]string{"eval", "--model", filepath.Join(dir, "nedo-32-q8.mll"), "--smoke", "--contact-rollouts"}, &stdout, &stderr); err != nil {
		t.Fatal(err)
	}
	var evaluated struct {
		ContactRollouts []json.RawMessage `json:"contact_rollouts"`
		Smoke           bool
		Benchmarks      struct {
			HangingSheet struct{ Iters int } `json:"hanging_sheet"`
		}
	}
	if err := json.Unmarshal(stdout.Bytes(), &evaluated); err != nil || !evaluated.Smoke || evaluated.Benchmarks.HangingSheet.Iters != 30 || len(evaluated.ContactRollouts) != 4 {
		t.Fatalf("eval report: %+v, %v", evaluated, err)
	}

	stdout.Reset()
	finetune := t.TempDir()
	q8 := filepath.Join(dir, "nedo-32-q8.mll")
	if err := run([]string{"train", "--init-model", q8, "--smoke", "--device", "cpu", "--output-dir", finetune}, &stdout, &stderr); err != nil {
		t.Fatal(err)
	}
	w, err := loadModelAuto(filepath.Join(finetune, "nedo-32-fp32.safetensors"), "")
	if err != nil || w.Config.LatentDim != 32 {
		t.Fatalf("fine-tune export: %v", err)
	}

	// Unknown flags and stray arguments are errors.
	if err := run([]string{"train", "--no-such-flag"}, &stdout, &stderr); err == nil {
		t.Error("train accepted an unknown flag")
	}
	if err := run([]string{"train", "--smoke", "stray"}, &stdout, &stderr); err == nil {
		t.Error("train accepted a stray argument")
	}
}
