package nedotrain

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"m31labs.dev/eos/runtime/nedo"
)

func smokeOptions(t *testing.T, dir string) Options {
	t.Helper()
	opt := DefaultOptions()
	opt.LatentDim = 16
	opt.ApplySmoke()
	opt.OutputDir = dir
	return opt
}

func flattenWeights(w *nedo.Weights) []float32 {
	var out []float32
	for _, ref := range tensorRefs(w) {
		out = append(out, *ref.Data...)
	}
	return out
}

// TestTrainSmokeDeterministic checks that a run is reproducible from its seed
// and does not depend on the number of parallel workers.
func TestTrainSmokeDeterministic(t *testing.T) {
	var ref []float32
	for _, workers := range []int{1, 3, 4} {
		opt := smokeOptions(t, t.TempDir())
		opt.Workers = workers
		var log bytes.Buffer
		opt.Log = &log
		w, stats, err := Train(context.Background(), opt)
		if err != nil {
			t.Fatalf("workers=%d: %v", workers, err)
		}
		if stats.StepsCompleted != 20 || stats.ParamCount != w.Config.ParamCount() || len(stats.LossLog) == 0 {
			t.Fatalf("workers=%d: stats %+v", workers, stats)
		}
		if !strings.Contains(log.String(), "[step     20/20]") {
			t.Fatalf("workers=%d: log has no final step line:\n%s", workers, log.String())
		}
		flat := flattenWeights(w)
		for i, v := range flat {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("workers=%d: weight %d is %v", workers, i, v)
			}
		}
		if ref == nil {
			ref = flat
			continue
		}
		for i := range flat {
			if flat[i] != ref[i] {
				t.Fatalf("workers=%d: weight %d = %g differs from the 1-worker run (%g)", workers, i, flat[i], ref[i])
			}
		}
	}

	// A different seed must give different weights.
	opt := smokeOptions(t, t.TempDir())
	opt.Seed = 7
	w, _, err := Train(context.Background(), opt)
	if err != nil {
		t.Fatal(err)
	}
	same := true
	for i, v := range flattenWeights(w) {
		if v != ref[i] {
			same = false
			break
		}
	}
	if same {
		t.Fatal("seed 7 gave the same weights as seed 42")
	}
}

// TestTrainMovesWeightsAndLowersEnergy checks that training changes the
// weights from their init and that the network's steps lower the energy.
func TestTrainMovesWeightsAndLowersEnergy(t *testing.T) {
	// H=32, 300 steps: measured hanging-sheet residual 0.009 to 0.028 over
	// seeds (untrained: about 1.0), so 0.3 leaves a wide margin.
	opt := smokeOptions(t, t.TempDir())
	opt.LatentDim = 32
	opt.Steps = 300
	opt.PoolSize, opt.BatchSize = 12, 8
	opt.MinVerts, opt.MaxVerts = 150, 300
	opt.CurriculumInterval = 150
	opt.LRMax = 2e-3
	opt.LRMin = 1e-4
	opt.CheckpointEvery = 0
	w, stats, err := Train(context.Background(), opt)
	if err != nil {
		t.Fatal(err)
	}
	init, err := NewInitWeights(w.Config, NewRNG(opt.Seed))
	if err != nil {
		t.Fatal(err)
	}
	var moved float64
	a, b := flattenWeights(w), flattenWeights(init)
	for i := range a {
		moved = math.Max(moved, math.Abs(float64(a[i]-b[i])))
	}
	if moved < 1e-3 {
		t.Fatalf("weights moved by at most %g from init", moved)
	}
	if _, err := os.Stat(CheckpointPath(opt.OutputDir, 32)); !os.IsNotExist(err) {
		t.Fatalf("checkpoint written with CheckpointEvery=0 (err=%v)", err)
	}
	bench, err := RunBenchmarks(w, true)
	if err != nil {
		t.Fatal(err)
	}
	benchInit, err := RunBenchmarks(init, true)
	if err != nil {
		t.Fatal(err)
	}
	last := func(v []float64) float64 { return v[len(v)-1] }
	trained, untrained := last(bench.HangingSheet.NeDO.RelResidual), last(benchInit.HangingSheet.NeDO.RelResidual)
	t.Logf("hanging sheet NeDO rel_residual: untrained %.4f, trained %.4f; G ratio %.4f -> %.4f",
		untrained, trained, stats.InitialEnergyRatioMean, stats.FinalEnergyRatioMean)
	if !(trained < 0.3*untrained) {
		t.Fatalf("300 training steps did not improve the hanging sheet: untrained %.4f, trained %.4f", untrained, trained)
	}
}

// TestTrainResume checks the checkpoint round trip: a run stopped at step 10
// and resumed to 20 restores weights, optimizer state and the log.
func TestTrainResume(t *testing.T) {
	dir := t.TempDir()
	opt := smokeOptions(t, dir)
	opt.Steps = 10
	opt.CheckpointEvery = 5
	first, _, err := Train(context.Background(), opt)
	if err != nil {
		t.Fatal(err)
	}

	// The checkpoint restores exactly what the first run ended with.
	w := NewZeroWeights(first.Config)
	o := NewOptimizer(first.Config, 0)
	ck, err := loadCheckpoint(CheckpointPath(dir, 16), w, o)
	if err != nil {
		t.Fatal(err)
	}
	if ck.Step != 10 || len(ck.LossLog) == 0 {
		t.Fatalf("checkpoint step %d, %d log records", ck.Step, len(ck.LossLog))
	}
	a, b := flattenWeights(first), flattenWeights(w)
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("checkpoint weight %d = %g, want %g", i, b[i], a[i])
		}
	}
	var momentum float64
	for _, buf := range o.MuonBuf {
		for _, v := range buf {
			momentum += math.Abs(float64(v))
		}
	}
	if momentum == 0 || o.AdamStep[1] == 0 {
		t.Fatalf("optimizer state not restored (momentum %g, adam step %d)", momentum, o.AdamStep[1])
	}

	opt.Steps = 20
	opt.Resume = true
	var log bytes.Buffer
	opt.Log = &log
	resumed, stats, err := Train(context.Background(), opt)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(log.String(), "Resumed from") || !strings.Contains(log.String(), "at step 10/20") {
		t.Fatalf("no resume line in log:\n%s", log.String())
	}
	if stats.LossLog[0].Step > 10 || stats.LossLog[len(stats.LossLog)-1].Step != 20 {
		t.Fatalf("resumed loss log spans steps %d..%d, want it to keep the first run and end at 20",
			stats.LossLog[0].Step, stats.LossLog[len(stats.LossLog)-1].Step)
	}
	changed := false
	for i, v := range flattenWeights(resumed) {
		if v != a[i] {
			changed = true
			break
		}
	}
	if !changed {
		t.Fatal("resumed run did not train")
	}

	// Resuming a finished run trains no further.
	again, _, err := Train(context.Background(), opt)
	if err != nil {
		t.Fatal(err)
	}
	c, d := flattenWeights(again), flattenWeights(resumed)
	for i := range c {
		if c[i] != d[i] {
			t.Fatalf("resuming a finished run changed weight %d", i)
		}
	}

	// A checkpoint of another model size is refused.
	opt.LatentDim = 32
	if err := os.Rename(CheckpointPath(dir, 16), CheckpointPath(dir, 32)); err != nil {
		t.Fatal(err)
	}
	if _, _, err := Train(context.Background(), opt); err == nil || !strings.Contains(err.Error(), "does not match") {
		t.Fatalf("resume with the wrong latent dim: err = %v", err)
	}
}

func TestTrainCancel(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	opt := smokeOptions(t, t.TempDir())
	if _, _, err := Train(ctx, opt); err != context.Canceled {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
	if _, err := os.Stat(CheckpointPath(opt.OutputDir, 16)); err != nil {
		t.Fatalf("no checkpoint after cancel: %v", err)
	}
}

// TestExportArtifacts checks the exported bundle: the inference runtime
// reproduces the golden fixture from the FP32 and FP16 files, a wrong model
// fails it, and the report has the layout the notebook reads.
func TestExportArtifacts(t *testing.T) {
	dir := t.TempDir()
	opt := smokeOptions(t, dir)
	w, stats, err := Train(context.Background(), opt)
	if err != nil {
		t.Fatal(err)
	}
	bench, err := RunBenchmarks(w, true)
	if err != nil {
		t.Fatal(err)
	}
	arts, err := ExportArtifacts(w, dir, stats, bench)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"nedo-16-fp32.safetensors", "nedo-16-fp16.safetensors", "nedo-16.config.json", "nedo-16-golden.json", "nedo-16-report.json"}
	if len(arts) != len(want) {
		t.Fatalf("%d artifacts, want %d", len(arts), len(want))
	}
	for i, a := range arts {
		st, err := os.Stat(filepath.Join(dir, a.Name))
		if err != nil || a.Name != want[i] || a.Bytes != st.Size() || len(a.SHA256) != 64 {
			t.Fatalf("artifact %d = %+v (stat err %v), want name %s", i, a, err, want[i])
		}
	}

	golden, err := nedo.LoadGoldenVector(filepath.Join(dir, "nedo-16-golden.json"))
	if err != nil {
		t.Fatal(err)
	}
	var maxDX float64
	for _, v := range golden.ExpectedDXPred {
		maxDX = math.Max(maxDX, math.Abs(float64(v)))
	}
	if maxDX == 0 {
		t.Fatal("golden expected_dx_pred is all zero")
	}
	// Relative gates: the inference runtime against the training forward pass.
	for name, relTol := range map[string]float64{"nedo-16-fp32.safetensors": 1e-4, "nedo-16-fp16.safetensors": 1e-2} {
		loaded, err := nedo.LoadSafetensors(filepath.Join(dir, name), nil)
		if err != nil {
			t.Fatal(err)
		}
		rep, _ := loaded.VerifyGoldenVector(golden, 1)
		if rel := float64(rep.MaxAbsDiffDX) / maxDX; rel > relTol {
			t.Errorf("%s: golden dx differs by %.3e of max|dx|, limit %.0e", name, rel, relTol)
		}
	}
	other, err := NewInitWeights(w.Config, NewRNG(99))
	if err != nil {
		t.Fatal(err)
	}
	rep, _ := other.VerifyGoldenVector(golden, 1)
	if rel := float64(rep.MaxAbsDiffDX) / maxDX; rel < 0.05 {
		t.Errorf("a different model matches the golden to %.3e of max|dx|; the fixture does not discriminate", rel)
	}

	raw, err := os.ReadFile(filepath.Join(dir, "nedo-16-report.json"))
	if err != nil {
		t.Fatal(err)
	}
	var report map[string]json.RawMessage
	if err := json.Unmarshal(raw, &report); err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{"arch", "config", "train", "benchmarks", "fp16_parity", "artifacts"} {
		if _, ok := report[key]; !ok {
			t.Errorf("report has no %q", key)
		}
	}
	var typed struct {
		Train struct {
			LossLog []map[string]float64 `json:"loss_log"`
		} `json:"train"`
		Benchmarks map[string]json.RawMessage `json:"benchmarks"`
		FP16       map[string]float64         `json:"fp16_parity"`
		Artifacts  map[string]map[string]any  `json:"artifacts"`
		Golden     struct{}                   `json:"-"`
	}
	if err := json.Unmarshal(raw, &typed); err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{"step", "lr", "energy_ratio", "mean_energy", "horizon_max", "steps_per_sec", "resets"} {
		if _, ok := typed.Train.LossLog[0][key]; !ok {
			t.Errorf("loss_log record has no %q", key)
		}
	}
	for _, key := range []string{"hanging_sheet", "stiffness_generalization", "mass_generalization", "volumetric_tet_twist_zero_shot"} {
		if _, ok := typed.Benchmarks[key]; !ok {
			t.Errorf("benchmarks has no %q", key)
		}
	}
	if _, ok := typed.FP16["max_abs_dx_diff"]; !ok || len(typed.Artifacts) != 4 {
		t.Errorf("fp16_parity %v, %d artifacts in report (want 4)", typed.FP16, len(typed.Artifacts))
	}

	var fx struct {
		MultiStep []GoldenStep `json:"multi_step"`
	}
	graw, _ := os.ReadFile(filepath.Join(dir, "nedo-16-golden.json"))
	if err := json.Unmarshal(graw, &fx); err != nil || len(fx.MultiStep) != 3 {
		t.Fatalf("golden multi_step: %d steps, err %v", len(fx.MultiStep), err)
	}
	if fx.MultiStep[1].SPrev != fx.MultiStep[0].SNew {
		t.Errorf("rollout does not chain the scale: step 1 s_prev %g, step 0 s_new %g", fx.MultiStep[1].SPrev, fx.MultiStep[0].SNew)
	}
}

// TestTrainObjDir checks the custom .obj directory: garments are loaded from
// it, a bad file is skipped, and a missing directory is not an error.
func TestTrainObjDir(t *testing.T) {
	objDir := filepath.Join(t.TempDir(), "odd [name]*")
	if err := os.MkdirAll(objDir, 0o755); err != nil {
		t.Fatal(err)
	}
	var obj strings.Builder
	const side = 6
	for iy := 0; iy < side; iy++ {
		for ix := 0; ix < side; ix++ {
			obj.WriteString("v " + strings.Join([]string{
				strconvF(float64(ix) * 0.1), strconvF(1.5 - float64(iy)*0.1), "0",
			}, " ") + "\n")
		}
	}
	for iy := 0; iy < side-1; iy++ {
		for ix := 0; ix < side-1; ix++ {
			a := iy*side + ix + 1
			obj.WriteString("f " + strings.Join([]string{itoa(a), itoa(a + 1), itoa(a + side + 1), itoa(a + side)}, " ") + "\n")
		}
	}
	if err := os.WriteFile(filepath.Join(objDir, "cloth.obj"), []byte(obj.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(objDir, "broken.obj"), []byte("v 0 0 0\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct{ dir, want string }{
		{objDir, "Loaded 1 custom .obj garments"},
		{filepath.Join(objDir, "missing"), ""},
	} {
		opt := smokeOptions(t, t.TempDir())
		opt.ObjDir = tc.dir
		var log bytes.Buffer
		opt.Log = &log
		if _, _, err := Train(context.Background(), opt); err != nil {
			t.Fatalf("obj dir %q: %v", tc.dir, err)
		}
		if tc.want != "" && (!strings.Contains(log.String(), tc.want) || !strings.Contains(log.String(), "Skipped")) {
			t.Errorf("obj dir %q: log lacks %q or a Skipped line:\n%s", tc.dir, tc.want, log.String())
		}
		if tc.want == "" && strings.Contains(log.String(), "custom .obj") {
			t.Errorf("missing obj dir was reported:\n%s", log.String())
		}
	}
}

func strconvF(v float64) string { return strconv.FormatFloat(v, 'f', 4, 64) }
func itoa(v int) string         { return strconv.Itoa(v) }

func TestExplicitCheckpointHandoff(t *testing.T) {
	src := smokeOptions(t, t.TempDir())
	src.Steps = 2
	if _, _, err := Train(context.Background(), src); err != nil {
		t.Fatal(err)
	}
	path := CheckpointPath(src.OutputDir, src.LatentDim)
	before, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	dst := src
	dst.OutputDir = t.TempDir()
	dst.ResumeFrom = path
	dst.Steps = 1
	if _, _, err := Train(context.Background(), dst); err == nil {
		t.Fatal("accepted a checkpoint beyond the requested target")
	}
	dst.Steps = 4
	dst.ContactTruncation = true
	if _, _, err := Train(context.Background(), dst); err == nil || !strings.Contains(err.Error(), "checkpoint contact truncation") {
		t.Fatalf("mismatched checkpoint contact setting: %v", err)
	}
	dst.ContactTruncation = false
	var log bytes.Buffer
	dst.Log = &log
	if _, stats, err := Train(context.Background(), dst); err != nil || stats.StepsCompleted != 4 || !strings.Contains(log.String(), "at step 2/4") {
		t.Fatalf("resume: %v, %s", err, &log)
	}
	if _, _, err := Train(context.Background(), dst); err == nil {
		t.Fatal("overwrote an existing destination")
	}
	after, err := os.ReadFile(path)
	if err != nil || !bytes.Equal(before, after) {
		t.Fatal("source changed", err)
	}
	dst.OutputDir = t.TempDir()
	dst.ResumeFrom = filepath.Join(dst.OutputDir, "missing")
	if _, _, err := Train(context.Background(), dst); !os.IsNotExist(err) {
		t.Fatalf("missing checkpoint: %v", err)
	}
}

func TestFineTuneStartsFromSuppliedWeights(t *testing.T) {
	opt := smokeOptions(t, t.TempDir())
	base, err := NewInitWeights(nedo.DefaultConfig(opt.LatentDim), NewRNG(opt.Seed+1))
	if err != nil {
		t.Fatal(err)
	}
	opt.InitWeights = base
	initial := flattenWeights(base)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, _, err := Train(ctx, opt); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	restored := NewZeroWeights(base.Config)
	optimizer := NewOptimizer(base.Config, 0)
	ck, err := loadCheckpoint(CheckpointPath(opt.OutputDir, opt.LatentDim), restored, optimizer)
	if err != nil {
		t.Fatal(err)
	}
	if ck.Step != 0 || !slices.Equal(initial, flattenWeights(restored)) {
		t.Fatal("step zero did not match the supplied model")
	}
	opt.OutputDir = t.TempDir()
	opt.Steps = 4
	fitted, _, err := Train(context.Background(), opt)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(initial, flattenWeights(base)) || slices.Equal(initial, flattenWeights(fitted)) {
		t.Fatal("fine-tuning should update only the new model")
	}
}
