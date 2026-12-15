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

// TestTrainExpandedMultiPhysicsSmoke exercises expanded physics options.
func TestTrainExpandedMultiPhysicsSmoke(t *testing.T) {
	opt := smokeOptions(t, t.TempDir())
	opt.Steps = 10
	opt.LatentDim = 16
	opt.StiffnessScaleMax = 100
	opt.MassGradientMax = 100
	opt.TetFraction = 0.5
	opt.ContactTruncation = true
	opt.ContactPenalty = 0.25
	opt.SelfContact = true
	w, stats, err := Train(context.Background(), opt)
	if err != nil {
		t.Fatal(err)
	}
	if stats.StepsCompleted != 10 || len(stats.LossLog) == 0 {
		t.Fatalf("stats %+v", stats)
	}
	for _, rec := range stats.LossLog {
		if !isFinite(rec.EnergyRatio) || !isFinite(rec.MeanEnergy) {
			t.Fatalf("non-finite loss record %+v", rec)
		}
	}
	for i, v := range flattenWeights(w) {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("weight %d is %v", i, v)
		}
	}
}

// TestModelV2BackwardMatchesFiniteDiff checks every nedo_v2 tensor gradient
// against central finite differences of <upstream, dx>.
func TestModelV2BackwardMatchesFiniteDiff(t *testing.T) {
	cfg := nedo.DefaultConfigV2(16)
	w, err := NewInitWeights(cfg, NewRNG(20261210))
	if err != nil {
		t.Fatal(err)
	}
	for i := 3 * cfg.LatentDim; i < 4*cfg.LatentDim; i++ {
		if w.DirW2[i] != 0 {
			t.Fatalf("dir.w2 local-scale row[%d] = %v, want 0 at init", i, w.DirW2[i])
		}
	}
	model, err := NewModel(w)
	if err != nil {
		t.Fatal(err)
	}
	const n = 12
	rowPtr, colIdx := BuildCSR(n, goldenTris, 3)
	rng := NewRNG(777001)
	randVec := func(m int, scale float64) []float32 {
		out := make([]float32, m)
		for i := range out {
			out[i] = float32(scale * rng.Normal())
		}
		return out
	}
	in := StepInput{
		GradCurr: randVec(3*n, 0.5), GradHist: randVec(cfg.KHis*3*n, 0.4), DXHist: randVec(cfg.KHis*3*n, 1e-4),
		ScalePrev: cfg.ScaleInit, RowPtr: rowPtr, ColIdx: colIdx,
	}
	upstream := randVec(3*n, 1.0)
	grads := NewZeroWeights(cfg)
	var ws Workspace
	if _, _, err := model.Forward(&ws, in); err != nil {
		t.Fatal(err)
	}
	if err := model.Backward(&ws, in, upstream, grads); err != nil {
		t.Fatal(err)
	}

	var wsFD Workspace
	evalLoss := func() float64 {
		dx, _, err := model.Forward(&wsFD, in)
		if err != nil {
			t.Fatal(err)
		}
		var loss float64
		for i := range dx {
			loss += float64(upstream[i]) * float64(dx[i])
		}
		return loss
	}

	const eps = 1e-3
	const absTol = 1e-6
	maxRelErr := 0.0
	maxViolation := 0.0
	worst := ""
	refs, grefs := tensorRefs(w), tensorRefs(grads)
	if len(refs) != len(grefs) {
		t.Fatalf("tensor count %d vs grads %d", len(refs), len(grefs))
	}
	for ti := range refs {
		data, gdata := refs[ti].Data, grefs[ti].Data
		if len(*data) != len(*gdata) {
			t.Fatalf("tensor %s length %d vs grads %d", refs[ti].Name, len(*data), len(*gdata))
		}
		for j := range *data {
			orig := (*data)[j]
			(*data)[j] = orig + eps
			model.Sync()
			lp := evalLoss()
			(*data)[j] = orig - eps
			model.Sync()
			lm := evalLoss()
			(*data)[j] = orig
			numeric := (lp - lm) / (2 * eps)
			analytic := float64((*gdata)[j])
			diff := math.Abs(analytic - numeric)
			denom := math.Max(math.Abs(analytic), math.Abs(numeric))
			if diff > absTol && denom > 0 {
				if rel := diff / denom; rel > maxRelErr {
					maxRelErr = rel
				}
			}
			if violation := diff / (5e-3*denom + absTol); violation > maxViolation {
				maxViolation = violation
				worst = refs[ti].Name + "[" + itoa(j) + "] analytic=" + strconv.FormatFloat(analytic, 'g', -1, 64) + " numeric=" + strconv.FormatFloat(numeric, 'g', -1, 64)
			}
		}
	}
	model.Sync()
	t.Logf("v2 finite differences: maxRelErr=%.3e maxViolation=%.3g worst=%s", maxRelErr, maxViolation, worst)
	if maxRelErr >= 5e-3 {
		t.Fatalf("maxRelErr %.3e >= 5e-3 (worst: %s)", maxRelErr, worst)
	}
	if maxViolation >= 1 {
		t.Fatalf("finite-difference violation %.3g >= 1 (worst: %s)", maxViolation, worst)
	}
}

// TestTrainV2SmokeWithEMA trains nedo_v2 briefly with EMA selection, checks
// golden parity against nedo.ForwardCPU, and runs the frontier stress suite.
func TestTrainV2SmokeWithEMA(t *testing.T) {
	opt := smokeOptions(t, t.TempDir())
	opt.Arch = nedo.ArchV2
	opt.Steps = 15
	opt.EMADecay = 0.99
	opt.StiffnessScaleMax = 100
	opt.MassGradientMax = 100
	opt.TetFraction = 0.25
	opt.ContactTruncation = true
	opt.ContactPenalty = 0.35
	opt.SelfContact = true
	w, stats, err := Train(context.Background(), opt)
	if err != nil {
		t.Fatal(err)
	}
	if w.Config.Arch != nedo.ArchV2 || w.Config.KHis != nedo.MaxKHis || w.Config.EffectiveAggLayers() != 2 || !w.Config.LaplacianAgg || !w.Config.LocalScale {
		t.Fatalf("unexpected v2 config %+v", w.Config)
	}
	if stats.StepsCompleted != 15 || len(stats.LossLog) == 0 {
		t.Fatalf("stats %+v", stats)
	}
	for _, rec := range stats.LossLog {
		if !isFinite(rec.EnergyRatio) || !isFinite(rec.MeanEnergy) {
			t.Fatalf("non-finite loss record %+v", rec)
		}
	}
	for i, v := range flattenWeights(w) {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("weight %d is %v", i, v)
		}
	}

	// Golden parity: trainer forward (via the fixture) vs nedo.ForwardCPU.
	fx, err := BuildGoldenFixture(w)
	if err != nil {
		t.Fatal(err)
	}
	res, err := w.ForwardCPU(fx.GradCurr, fx.GradHist, fx.DXHist, fx.ScalePrev, fx.CSRRowPtr, fx.CSRColIdx)
	if err != nil {
		t.Fatal(err)
	}
	var maxDX, maxDiff float64
	for i := range res.DXPred {
		maxDX = math.Max(maxDX, math.Abs(float64(fx.ExpectedDXPred[i])))
		maxDiff = math.Max(maxDiff, math.Abs(float64(res.DXPred[i])-float64(fx.ExpectedDXPred[i])))
	}
	if maxDX == 0 {
		t.Fatal("golden expected_dx_pred is all zero")
	}
	if rel := maxDiff / maxDX; rel > 1e-4 {
		t.Fatalf("golden parity vs ForwardCPU: max diff %.3e is %.3e of max|dx|", maxDiff, rel)
	}
	if diff := math.Abs(float64(res.ScaleNew) - float64(fx.ExpectedScale)); diff > 1e-6*math.Max(1, math.Abs(float64(fx.ExpectedScale))) {
		t.Fatalf("golden parity scale diff %v", diff)
	}

	fs, err := RunFrontierStressWithStep(w, true, (*nedo.Weights).StepCPU)
	if err != nil {
		t.Fatal(err)
	}
	if fs.Stiffness1000x.Mu != 15000 || fs.Stiffness1000x.Lam != 30000 {
		t.Fatalf("stiffness1000x mu/lam = %v/%v", fs.Stiffness1000x.Mu, fs.Stiffness1000x.Lam)
	}
	if fs.Anisotropic20x.Mu == 0 || fs.Anisotropic20x.Lam != 20*fs.Anisotropic20x.Mu {
		t.Fatalf("anisotropic20x mu/lam = %v/%v", fs.Anisotropic20x.Mu, fs.Anisotropic20x.Lam)
	}
	if len(fs.LargeDT30Hz.Energy) != 31 || len(fs.TetBar192.NeDO.Energy) != 31 {
		t.Fatalf("frontier curve lengths largeDT=%d tet=%d, want 31", len(fs.LargeDT30Hz.Energy), len(fs.TetBar192.NeDO.Energy))
	}
	if fs.TetBar192.NumVertices != 192 {
		t.Fatalf("tetBar192 vertices = %d, want 192", fs.TetBar192.NumVertices)
	}
	for _, e := range fs.LargeDT30Hz.Energy {
		if !isFinite(e) {
			t.Fatalf("non-finite large-dt energy %v", e)
		}
	}
	if len(fs.HardContactRollouts) == 0 {
		t.Fatal("no hard contact rollouts")
	}
	for _, r := range fs.HardContactRollouts {
		if !isFinite(r.MeanRelativeResidual) || !isFinite(r.MaxPenetration) {
			t.Fatalf("non-finite contact rollout %+v", r)
		}
	}
}

// TestModelV3BackwardMatchesFiniteDiff checks every nedo_v3 tensor gradient
// against central finite differences of <upstream, dx>.
func TestModelV3BackwardMatchesFiniteDiff(t *testing.T) {
	cfg := nedo.DefaultConfigV3(8)
	cfg.GlobalContext = true
	cfg.LaplacianAgg = true
	cfg.LocalScale = true
	cfg.LocalScaleMax = 4.0
	w, err := NewInitWeights(cfg, NewRNG(20261211))
	if err != nil {
		t.Fatal(err)
	}
	for i := 3 * cfg.LatentDim; i < 4*cfg.LatentDim; i++ {
		if w.DirW2[i] != 0 {
			t.Fatalf("dir.w2 local-scale row[%d] = %v, want 0 at init", i, w.DirW2[i])
		}
	}
	model, err := NewModel(w)
	if err != nil {
		t.Fatal(err)
	}
	const n = 12
	rowPtr, colIdx := BuildCSR(n, goldenTris, 3)
	rng := NewRNG(777002)
	randVec := func(m int, scale float64) []float32 {
		out := make([]float32, m)
		for i := range out {
			out[i] = float32(scale * rng.Normal())
		}
		return out
	}
	in := StepInput{
		GradCurr: randVec(3*n, 0.5), GradHist: randVec(cfg.KHis*3*n, 0.4), DXHist: randVec(cfg.KHis*3*n, 1e-4),
		ScalePrev: cfg.ScaleInit, RowPtr: rowPtr, ColIdx: colIdx,
	}
	upstream := randVec(3*n, 1.0)
	grads := NewZeroWeights(cfg)
	var ws Workspace
	if _, _, err := model.Forward(&ws, in); err != nil {
		t.Fatal(err)
	}
	if err := model.Backward(&ws, in, upstream, grads); err != nil {
		t.Fatal(err)
	}

	var wsFD Workspace
	evalLoss := func() float64 {
		dx, _, err := model.Forward(&wsFD, in)
		if err != nil {
			t.Fatal(err)
		}
		var loss float64
		for i := range dx {
			loss += float64(upstream[i]) * float64(dx[i])
		}
		return loss
	}

	const eps = 1e-3
	const absTol = 1e-6
	maxRelErr := 0.0
	maxViolation := 0.0
	worst := ""
	refs, grefs := tensorRefs(w), tensorRefs(grads)
	if len(refs) != len(grefs) {
		t.Fatalf("tensor count %d vs grads %d", len(refs), len(grefs))
	}
	for ti := range refs {
		data, gdata := refs[ti].Data, grefs[ti].Data
		if len(*data) != len(*gdata) {
			t.Fatalf("tensor %s length %d vs grads %d", refs[ti].Name, len(*data), len(*gdata))
		}
		for j := range *data {
			orig := (*data)[j]
			(*data)[j] = orig + eps
			model.Sync()
			lp := evalLoss()
			(*data)[j] = orig - eps
			model.Sync()
			lm := evalLoss()
			(*data)[j] = orig
			numeric := (lp - lm) / (2 * eps)
			analytic := float64((*gdata)[j])
			diff := math.Abs(analytic - numeric)
			denom := math.Max(math.Abs(analytic), math.Abs(numeric))
			if diff > absTol && denom > 0 {
				if rel := diff / denom; rel > maxRelErr {
					maxRelErr = rel
				}
			}
			if violation := diff / (5e-3*denom + absTol); violation > maxViolation {
				maxViolation = violation
				worst = refs[ti].Name + "[" + itoa(j) + "] analytic=" + strconv.FormatFloat(analytic, 'g', -1, 64) + " numeric=" + strconv.FormatFloat(numeric, 'g', -1, 64)
			}
		}
	}
	model.Sync()
	t.Logf("v3 finite differences: maxRelErr=%.3e maxViolation=%.3g worst=%s", maxRelErr, maxViolation, worst)
	if maxRelErr >= 5e-3 {
		t.Fatalf("maxRelErr %.3e >= 5e-3 (worst: %s)", maxRelErr, worst)
	}
	if maxViolation >= 1 {
		t.Fatalf("finite-difference violation %.3g >= 1 (worst: %s)", maxViolation, worst)
	}
}

// Checks v4 tensor gradients against central finite differences.
func TestModelV4BackwardMatchesFiniteDiff(t *testing.T) {
	cfg := nedo.DefaultConfigV4(8)
	w, err := NewInitWeights(cfg, NewRNG(20261212))
	if err != nil {
		t.Fatal(err)
	}
	model, err := NewModel(w)
	if err != nil {
		t.Fatal(err)
	}
	const n = 12
	rowPtr, colIdx := BuildCSR(n, goldenTris, 3)
	rng := NewRNG(777003)
	randVec := func(m int, scale float64) []float32 {
		out := make([]float32, m)
		for i := range out {
			out[i] = float32(scale * rng.Normal())
		}
		return out
	}
	diagH := make([]float32, n)
	for i := range diagH {
		diagH[i] = float32(rng.Uniform(1, 100))
	}
	in := StepInput{
		GradCurr: randVec(3*n, 0.5), GradHist: randVec(cfg.KHis*3*n, 0.4), DXHist: randVec(cfg.KHis*3*n, 1e-4),
		ScalePrev: cfg.ScaleInit, DiagH: diagH, RowPtr: rowPtr, ColIdx: colIdx,
	}
	upstream := randVec(3*n, 1.0)
	grads := NewZeroWeights(cfg)
	var ws Workspace
	if _, _, err := model.Forward(&ws, in); err != nil {
		t.Fatal(err)
	}
	if err := model.Backward(&ws, in, upstream, grads); err != nil {
		t.Fatal(err)
	}
	var wsFD Workspace
	evalLoss := func() float64 {
		dx, _, err := model.Forward(&wsFD, in)
		if err != nil {
			t.Fatal(err)
		}
		var loss float64
		for i := range dx {
			loss += float64(upstream[i]) * float64(dx[i])
		}
		return loss
	}
	const eps = 3e-3
	const absTol = 3e-5
	maxRelErr := 0.0
	maxViolation := 0.0
	worst := ""
	refs, grefs := tensorRefs(w), tensorRefs(grads)
	if len(refs) != len(grefs) {
		t.Fatalf("tensor count %d vs grads %d", len(refs), len(grefs))
	}
	for ti := range refs {
		data, gdata := refs[ti].Data, grefs[ti].Data
		if len(*data) != len(*gdata) {
			t.Fatalf("tensor %s length %d vs grads %d", refs[ti].Name, len(*data), len(*gdata))
		}
		for j := range *data {
			orig := (*data)[j]
			(*data)[j] = orig + eps
			model.Sync()
			lp := evalLoss()
			(*data)[j] = orig - eps
			model.Sync()
			lm := evalLoss()
			(*data)[j] = orig
			numeric := (lp - lm) / (2 * eps)
			analytic := float64((*gdata)[j])
			diff := math.Abs(analytic - numeric)
			denom := math.Max(math.Abs(analytic), math.Abs(numeric))
			if diff > absTol && denom > 0 {
				if rel := diff / denom; rel > maxRelErr {
					maxRelErr = rel
				}
			}
			if violation := diff / (5e-3*denom + absTol); violation > maxViolation {
				maxViolation = violation
				worst = refs[ti].Name + "[" + itoa(j) + "] analytic=" + strconv.FormatFloat(analytic, 'g', -1, 64) + " numeric=" + strconv.FormatFloat(numeric, 'g', -1, 64)
			}
		}
	}
	model.Sync()
	t.Logf("v4 finite differences: maxRelErr=%.3e maxViolation=%.3g worst=%s", maxRelErr, maxViolation, worst)
	if maxRelErr >= 5e-3 {
		t.Fatalf("maxRelErr %.3e >= 5e-3 (worst: %s)", maxRelErr, worst)
	}
	if maxViolation >= 1 {
		t.Fatalf("finite-difference violation %.3g >= 1 (worst: %s)", maxViolation, worst)
	}
}

// Checks curvature diagonal positivity and fixed handling.
func TestComputeDiagHPositive(t *testing.T) {
	sp, err := makeHangingSheet(6, 6, 15, 30, 1e-4, 0.5, 0.5, benchH)
	if err != nil {
		t.Fatal(err)
	}
	dst := make([]float32, sp.mesh.N)
	out := ComputeDiagH(sp.xInit, sp.mesh, sp.mat, sp.masses, benchH, nil, dst)
	if len(out) != sp.mesh.N || &out[0] != &dst[0] {
		t.Fatalf("diag reuse failed: len=%d", len(out))
	}
	meanDiag := func(d []float32) float64 {
		var s float64
		c := 0
		for i, v := range d {
			if sp.mesh.Fixed[i] {
				if v != 1.0 {
					t.Fatalf("fixed vertex %d diag=%v, want 1", i, v)
				}
				continue
			}
			if !(v > 0) || math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("diag[%d]=%v not positive finite", i, v)
			}
			s += float64(v)
			c++
		}
		return s / float64(c)
	}
	base := meanDiag(out)
	sp2, err := makeHangingSheet(6, 6, 1500, 3000, 1e-2, 0.5, 0.5, benchH)
	if err != nil {
		t.Fatal(err)
	}
	out2 := ComputeDiagH(sp2.xInit, sp2.mesh, sp2.mat, sp2.masses, benchH, nil, nil)
	if stiff := meanDiag(out2); !(stiff > base) {
		t.Fatalf("stiffer sheet mean diag %v <= base %v", stiff, base)
	}
	tm, err := buildTetBar(3, 3, 4)
	if err != nil {
		t.Fatal(err)
	}
	fixedTet := make([]bool, tm.N)
	for i := range fixedTet {
		fixedTet[i] = tm.Rest[3*i+2] <= 1e-9
	}
	td := ComputeTetDiagH(tm.Rest, tm, 5e3, 1e4, benchH, fixedTet, nil)
	if len(td) != tm.N {
		t.Fatalf("tet diag len=%d", len(td))
	}
	for i, v := range td {
		if fixedTet[i] && v != 1.0 {
			t.Fatalf("fixed tet vertex %d diag=%v, want 1", i, v)
		}
		if !(v > 0) || math.IsNaN(float64(v)) {
			t.Fatalf("tet diag[%d]=%v not positive", i, v)
		}
	}
}

// Checks hybrid NeDO-PCG energy reduction on a hanging sheet.
func TestNeDOPCGHybridConverges(t *testing.T) {
	cfg := nedo.DefaultConfigV4(16)
	w, err := NewInitWeights(cfg, NewRNG(4242))
	if err != nil {
		t.Fatal(err)
	}
	sp, err := makeHangingSheet(8, 8, 15, 30, 1e-4, 0.5, 0.5, benchH)
	if err != nil {
		t.Fatal(err)
	}
	curve, err := runNeDOPCGHybridSolver(w, sp.xInit, sp.energy(benchH), sp.mesh.RowPtr, sp.mesh.ColIdx, sp.mesh.Fixed, sp.masses, benchH, 30, (*nedo.Weights).StepCPU, sheetDiagProvider(sp, benchH))
	if err != nil {
		t.Fatal(err)
	}
	if len(curve.Energy) != 31 || len(curve.GradNorm) != 31 {
		t.Fatalf("curve lengths %d/%d, want 31", len(curve.Energy), len(curve.GradNorm))
	}
	for i, e := range curve.Energy {
		if !isFinite(e) {
			t.Fatalf("energy[%d]=%v not finite", i, e)
		}
	}
	initE, finalE, _, finalRel := sweepPoint(curve)
	if !(finalE < 0.9*initE) {
		t.Fatalf("hybrid final energy %v not below 0.9*initial %v", finalE, initE)
	}
	if !(finalRel < 0.9) {
		t.Fatalf("hybrid final rel residual %v >= 0.9", finalRel)
	}
}

// Checks brief v4 training and golden-fixture parity.
func TestTrainV4Smoke(t *testing.T) {
	opt := smokeOptions(t, t.TempDir())
	opt.Arch = nedo.ArchV4
	opt.Steps = 5
	opt.Workers = 2
	opt.ContactTruncation = true
	opt.ContactPenalty = 0.35
	opt.SelfContact = true
	opt.TetFraction = 0.25
	w, stats, err := Train(context.Background(), opt)
	if err != nil {
		t.Fatal(err)
	}
	if !w.Config.CurvaturePrecond || !w.Config.EdgeWeightAgg || !w.Config.ResidualSkip || w.Config.InputDim != 31 {
		t.Fatalf("unexpected v4 config %+v", w.Config)
	}
	if stats.StepsCompleted != 5 {
		t.Fatalf("stats %+v", stats)
	}
	for i, v := range flattenWeights(w) {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("weight %d is %v", i, v)
		}
	}
	fx, err := BuildGoldenFixture(w)
	if err != nil {
		t.Fatal(err)
	}
	if len(fx.DiagH) != 12 {
		t.Fatalf("golden diag_h len=%d", len(fx.DiagH))
	}
	res, err := w.ForwardCPUWithDiagH(fx.GradCurr, fx.GradHist, fx.DXHist, fx.ScalePrev, fx.CSRRowPtr, fx.CSRColIdx, fx.DiagH)
	if err != nil {
		t.Fatal(err)
	}
	var maxDX, maxDiff float64
	for i := range res.DXPred {
		maxDX = math.Max(maxDX, math.Abs(float64(fx.ExpectedDXPred[i])))
		maxDiff = math.Max(maxDiff, math.Abs(float64(res.DXPred[i])-float64(fx.ExpectedDXPred[i])))
	}
	if maxDX == 0 {
		t.Fatal("golden dx all zero")
	}
	if rel := maxDiff / maxDX; rel > 1e-4 {
		t.Fatalf("v4 golden parity rel diff %v", rel)
	}
}

type fakeTrunkEngine struct {
	diag []float32
	fwd  int
}

func (f *fakeTrunkEngine) Name() string { return "fake" }
func (f *fakeTrunkEngine) SetWeights([][]float32) error { return nil }
func (f *fakeTrunkEngine) Forward(feat []float32, segStart, rowPtr, colIdx []int32, d, vSum []float32) error {
	f.fwd++
	clear(d)
	for i := range vSum {
		vSum[i] = 0.1
	}
	return nil
}
func (f *fakeTrunkEngine) Backward(gd, dVBar, grads []float32) error {
	clear(grads)
	return nil
}
func (f *fakeTrunkEngine) Close() error { return nil }
func (f *fakeTrunkEngine) SetDiagH(d []float32) error {
	f.diag = append(f.diag[:0], d...)
	return nil
}

func TestTrainV4TrunkUnroll(t *testing.T) {
	fake := &fakeTrunkEngine{}
	opt := smokeOptions(t, t.TempDir())
	opt.Arch = nedo.ArchV4
	opt.UnrollSteps = 2
	opt.Steps = 3
	opt.Workers = 2
	opt.Trunk = fake
	if _, _, err := Train(context.Background(), opt); err != nil {
		t.Fatal(err)
	}
	if fake.fwd != 6 {
		t.Fatalf("trunk forwards=%d, want 6 (3 steps x 2 unroll)", fake.fwd)
	}
	if len(fake.diag) == 0 {
		t.Fatal("diag setter not called")
	}
	for i, v := range fake.diag {
		if !(v > 0) {
			t.Fatalf("diag[%d]=%v", i, v)
		}
	}
}

// Checks v4 init benchmarks.
func TestV4InitRunBenchmarksAndFrontierStress(t *testing.T) {
	w, err := NewInitWeights(nedo.DefaultConfigV4(16), NewRNG(1))
	if err != nil {
		t.Fatal(err)
	}
	b, err := RunBenchmarks(w, true)
	if err != nil {
		t.Fatal(err)
	}
	fs, err := RunFrontierStress(w, true)
	if err != nil {
		t.Fatal(err)
	}
	checkCurve := func(name string, c SolverCurve) {
		if len(c.Energy) == 0 || len(c.RelResidual) == 0 {
			t.Fatalf("%s: empty curve", name)
		}
		for i, e := range c.Energy {
			if !isFinite(e) {
				t.Fatalf("%s energy[%d]=%v not finite", name, i, e)
			}
		}
		for i, r := range c.RelResidual {
			if !isFinite(r) {
				t.Fatalf("%s rel residual[%d]=%v not finite", name, i, r)
			}
		}
	}
	checkPoint := func(name string, p StiffnessPoint) {
		if !isFinite(p.EnergyInit) || !isFinite(p.EnergyFinal) || !isFinite(p.EnergyRatio) || !isFinite(p.FinalRelResidual) {
			t.Fatalf("%s not finite %+v", name, p)
		}
	}
	checkCurve("hanging_sheet", b.HangingSheet.NeDO)
	checkCurve("tet_twist", b.TetTwist.NeDO)
	checkCurve("large_dt_15hz", fs.LargeDT15Hz)
	checkPoint("stiffness_1000x", fs.Stiffness1000x)
	checkPoint("stiffness_10000x", fs.Stiffness10000x)
	checkPoint("anisotropic_100x", fs.Anisotropic100x)
	_, _, _, finalRel := sweepPoint(b.HangingSheet.NeDO)
	if !(finalRel < 0.9) {
		t.Fatalf("hanging_sheet final rel residual %v >= 0.9", finalRel)
	}
}

func TestSampleSpawnScaleBracketsInit(t *testing.T) {
	rng := NewRNG(42)
	for i := 0; i < 64; i++ {
		v := sampleSpawnScale(rng, 1e-4)
		if v < 1e-5 || v > 2e-3 {
			t.Fatalf("sampleSpawnScale(rng, 1e-4) = %v outside [1e-5, 2e-3]", v)
		}
	}
	below, above := false, false
	for i := 0; i < 64; i++ {
		v := sampleSpawnScale(rng, 0.25)
		if v < 0.024 || v > 0.80 {
			t.Fatalf("sampleSpawnScale(rng, 0.25) = %v outside [0.024, 0.80]", v)
		}
		below = below || v < 0.25
		above = above || v > 0.25
	}
	if !below || !above {
		t.Fatalf("sampleSpawnScale(rng, 0.25) below=%v above=%v, want both", below, above)
	}
}
