package nedotrain

import (
	"context"
	"encoding/gob"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"m31labs.dev/eos/runtime/nedo"
)

// Options configures a training run. The fields mirror the flags of the
// Python reference trainer (scripts/colab/train_nedo.py).
type Options struct {
	LatentDim          int     // H: 96 hero, 32 mobile
	Steps              int     // total training steps
	PoolSize           int     // simulation pool size P
	BatchSize          int     // instances sampled per step B
	DT                 float64 // base simulation timestep h
	MinVerts, MaxVerts int     // procedural garment size range
	CurriculumInterval int     // steps per rollout-horizon unlock
	LRMax, LRMin       float64 // cosine learning-rate range
	WeightDecay        float64
	ContactTruncation  bool    // train on the update after floor and capsule clipping
	ContactPenalty     float64 // weight on mass-scaled displacement removed by contact
	SelfContact        bool    // sampled self-contact penalty
	ObjDir             string  // optional directory of custom .obj garments
	OutputDir          string  // checkpoints and artifacts
	CheckpointEvery    int     // steps between checkpoints (0 disables)
	LogEvery           int
	Resume             bool
	InitWeights        *nedo.Weights // weights-only initialization for fine-tuning
	ResumeFrom         string        // required input checkpoint, independent of OutputDir
	Seed               uint64
	Smoke              bool // small 20-step end-to-end run
	Workers            int  // parallel instances per step (0 = min(BatchSize, CPUs))
	// Trunk, when set, runs the network trunk of every batch on an
	// accelerator (the Eos CUDA backend). Nil trains on the Eos CPU kernels.
	// Train does not close it.
	Trunk TrunkEngine
	Log   io.Writer // progress lines (nil discards them)
}

// DefaultOptions returns the defaults of the Python reference trainer.
func DefaultOptions() Options {
	return Options{
		LatentDim: 96, Steps: 500000, PoolSize: 12, BatchSize: 8, DT: 1.0 / 300.0,
		MinVerts: 400, MaxVerts: 4000, CurriculumInterval: 5000,
		LRMax: 1e-4, LRMin: 1e-7, OutputDir: "./nedo_out",
		CheckpointEvery: 2500, LogEvery: 200, Seed: 42,
	}
}

// ApplySmoke switches the options to the fast end-to-end smoke settings.
func (o *Options) ApplySmoke() {
	o.Smoke = true
	o.Steps = 20
	o.PoolSize = 6
	o.BatchSize = 4
	o.MinVerts = 80
	o.MaxVerts = 160
	o.CurriculumInterval = 10
	o.LogEvery = 5
	o.CheckpointEvery = 20
	if o.LRMax == 1e-4 {
		o.LRMax = 1e-3 // a lively rate, so 20 steps show a clear loss drop
	}
}

func (o *Options) validate() error {
	switch {
	case o.LatentDim < 16 || o.LatentDim > nedo.MaxLatentDim:
		return fmt.Errorf("nedotrain: latent dim %d out of range [16, %d]", o.LatentDim, nedo.MaxLatentDim)
	case o.InitWeights != nil && (o.Resume || o.ResumeFrom != ""):
		return errors.New("nedotrain: choose either model initialization or checkpoint resume")
	case o.Resume && o.ResumeFrom != "":
		return errors.New("nedotrain: choose either --resume or --resume-from")
	case !isFinite(o.ContactPenalty) || o.ContactPenalty < 0:
		return fmt.Errorf("nedotrain: contact penalty must be finite and nonnegative")
	case o.ContactPenalty > 0 && !o.ContactTruncation:
		return errors.New("nedotrain: --contact-penalty requires --contact-truncation")
	case o.Steps < 1:
		return fmt.Errorf("nedotrain: steps must be >= 1, got %d", o.Steps)
	case o.PoolSize < 1 || o.BatchSize < 1:
		return fmt.Errorf("nedotrain: pool size %d and batch size %d must be >= 1", o.PoolSize, o.BatchSize)
	case !(o.DT > 0):
		return fmt.Errorf("nedotrain: dt must be > 0, got %g", o.DT)
	case o.MinVerts < 16 || o.MaxVerts < o.MinVerts:
		return fmt.Errorf("nedotrain: vertex range [%d, %d] is invalid", o.MinVerts, o.MaxVerts)
	case !(o.LRMax > 0) || o.LRMin < 0 || o.LRMin > o.LRMax:
		return fmt.Errorf("nedotrain: learning-rate range [%g, %g] is invalid", o.LRMin, o.LRMax)
	case o.LogEvery < 1:
		return fmt.Errorf("nedotrain: log-every must be >= 1, got %d", o.LogEvery)
	case o.OutputDir == "":
		return errors.New("nedotrain: output dir is empty")
	}
	return nil
}

// LogRecord is one entry of the training log (report key train.loss_log).
type LogRecord struct {
	Step        int     `json:"step"`
	LR          float64 `json:"lr"`
	EnergyRatio float64 `json:"energy_ratio"`
	MeanEnergy  float64 `json:"mean_energy"`
	HorizonMax  int     `json:"horizon_max"`
	StepsPerSec float64 `json:"steps_per_sec"`
	Resets      int     `json:"resets"`
}

// TrainStats summarizes a run (report key train).
type TrainStats struct {
	StepsCompleted         int         `json:"steps_completed"`
	ElapsedSec             float64     `json:"elapsed_sec"`
	StepsPerSec            float64     `json:"steps_per_sec"`
	ParamCount             int         `json:"param_count"`
	Resets                 int         `json:"resets"`
	InitialEnergyRatioMean float64     `json:"initial_energy_ratio_mean"`
	FinalEnergyRatioMean   float64     `json:"final_energy_ratio_mean"`
	InitialEnergyMean      float64     `json:"initial_energy_mean"`
	FinalEnergyMean        float64     `json:"final_energy_mean"`
	ContactPenalty         float64     `json:"contact_penalty,omitempty"`
	ContactTruncation      bool        `json:"contact_truncation,omitempty"`
	Device                 string      `json:"device"`
	LossLog                []LogRecord `json:"loss_log"`
}

const checkpointVersion = 1

// checkpoint is the on-disk training state. It is a Go-native format; it is
// not interchangeable with the PyTorch trainer's .pt checkpoints.
type checkpoint struct {
	Version           int
	Step              int
	Config            nedo.Config
	Tensors           [][]float32 // canonical tensor order
	Opt               Optimizer
	LossLog           []LogRecord
	Resets            int
	ContactTruncation bool
	ContactPenalty    float64
}

// CheckpointPath returns the checkpoint file of a run in outputDir.
func CheckpointPath(outputDir string, latentDim int) string {
	return filepath.Join(outputDir, fmt.Sprintf("nedo-%d-checkpoint.gob", latentDim))
}

func saveCheckpoint(path string, step int, w *nedo.Weights, opt *Optimizer, lossLog []LogRecord, resets int, contactTruncation bool, contactPenalty float64) error {
	ck := checkpoint{Version: checkpointVersion, Step: step, Config: w.Config, Opt: *opt, LossLog: lossLog, Resets: resets, ContactTruncation: contactTruncation, ContactPenalty: contactPenalty}
	for _, t := range tensorRefs(w) {
		ck.Tensors = append(ck.Tensors, *t.Data)
	}
	tmp := path + ".tmp"
	f, err := os.Create(tmp)
	if err != nil {
		return err
	}
	if err := gob.NewEncoder(f).Encode(&ck); err != nil {
		f.Close()
		os.Remove(tmp)
		return err
	}
	if err := f.Close(); err != nil {
		os.Remove(tmp)
		return err
	}
	return os.Rename(tmp, path)
}

// loadCheckpoint restores weights and optimizer state in place.
func loadCheckpoint(path string, w *nedo.Weights, opt *Optimizer) (*checkpoint, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var ck checkpoint
	if err := gob.NewDecoder(f).Decode(&ck); err != nil {
		return nil, fmt.Errorf("decode checkpoint %s: %w", path, err)
	}
	if ck.Version != checkpointVersion {
		return nil, fmt.Errorf("checkpoint %s: version %d, want %d", path, ck.Version, checkpointVersion)
	}
	if ck.Config.LatentDim != w.Config.LatentDim || ck.Config.KHis != w.Config.KHis {
		return nil, fmt.Errorf("checkpoint %s: latent dim %d / k_his %d does not match this run (%d / %d)",
			path, ck.Config.LatentDim, ck.Config.KHis, w.Config.LatentDim, w.Config.KHis)
	}
	refs := tensorRefs(w)
	if len(ck.Tensors) != len(refs) || len(ck.Opt.MuonBuf) != len(refs) || len(ck.Opt.AdamM) != len(refs) ||
		len(ck.Opt.AdamV) != len(refs) || len(ck.Opt.AdamStep) != len(refs) {
		return nil, fmt.Errorf("checkpoint %s: tensor count does not match", path)
	}
	for i, t := range refs {
		if len(ck.Tensors[i]) != t.elements() {
			return nil, fmt.Errorf("checkpoint %s: tensor %s has %d values, want %d", path, t.Name, len(ck.Tensors[i]), t.elements())
		}
		copy(*t.Data, ck.Tensors[i])
		for _, pair := range []struct {
			dst []float32
			src []float32
		}{{opt.MuonBuf[i], ck.Opt.MuonBuf[i]}, {opt.AdamM[i], ck.Opt.AdamM[i]}, {opt.AdamV[i], ck.Opt.AdamV[i]}} {
			if len(pair.dst) != len(pair.src) {
				return nil, fmt.Errorf("checkpoint %s: optimizer state of %s has the wrong size", path, t.Name)
			}
			copy(pair.dst, pair.src)
		}
		opt.AdamStep[i] = ck.Opt.AdamStep[i]
	}
	return &ck, nil
}

// stepResult is the outcome of one instance's forward, energy and backward pass.
type stepResult struct {
	g32              []float32 // gradient fed to the network
	dx               []float32 // applied displacement
	up               []float32 // gradient with respect to the proposed displacement
	contactFractions []float32
	predicted        []float32
	sNew             float32
	xNext            []float64
	eNext            float64
	gNext            []float64
	grads            *nedo.Weights
	gNorm            float64
	maxX             float64
	err              error
}

// runInstance does the per-instance work of one training step. It only reads
// the model and the instance, so instances run in parallel.
func runInstance(model *Model, ws *Workspace, inst *SimInstance, res *stepResult) {
	n := inst.Mesh.N
	res.g32 = make([]float32, 3*n)
	for i, v := range inst.GCurr {
		res.g32[i] = float32(v)
	}
	in := StepInput{
		GradCurr: res.g32, GradHist: inst.GHist, DXHist: inst.DXHist,
		ScalePrev: inst.SPrev, RowPtr: inst.Mesh.RowPtr, ColIdx: inst.Mesh.ColIdx,
	}
	// 1. Forward. Only this one optimizer iteration is differentiated.
	dx, sNew, err := model.Forward(ws, in)
	if err != nil {
		res.err = err
		return
	}
	res.dx = append(res.dx[:0], dx...)
	res.sNew = sNew
	if err := finishInstanceStep(inst, res, model.W.Config, true); err != nil {
		res.err = err
		return
	}
	zeroWeights(res.grads)
	if err := model.Backward(ws, in, res.up, res.grads); err != nil {
		res.err = err
		return
	}
	res.gNorm = gradNorm(res.grads)
}

func isFinite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }

func median(v []float64) float64 {
	s := append([]float64(nil), v...)
	sort.Float64s(s)
	if n := len(s); n%2 == 1 {
		return s[n/2]
	} else {
		return 0.5 * (s[n/2-1] + s[n/2])
	}
}

func mean(v []float64, empty float64) float64 {
	if len(v) == 0 {
		return empty
	}
	var sum float64
	for _, x := range v {
		sum += x
	}
	return sum / float64(len(v))
}

func formatInts(v []int) string {
	parts := make([]string, len(v))
	for i, x := range v {
		parts[i] = fmt.Sprint(x)
	}
	return "[" + strings.Join(parts, ", ") + "]"
}

// Train runs unsupervised NeDO v1 training on the Eos CPU kernels and returns
// the trained weights with the run statistics. It mirrors train_nedo() of the
// Python reference: a pool of cloth simulations, a batch of them advanced one
// optimizer iteration per step, the single-step surrogate loss
// <sg(dG/dX(X+dX)), dX>, per-instance gradient normalization, and Muon+AdamW.
//
// When ctx is cancelled, Train writes a checkpoint (if enabled) and returns
// ctx's error.
func Train(ctx context.Context, opt Options) (*nedo.Weights, *TrainStats, error) {
	if err := opt.validate(); err != nil {
		return nil, nil, err
	}
	logf := func(format string, args ...any) {
		if opt.Log != nil {
			fmt.Fprintf(opt.Log, format+"\n", args...)
		}
	}
	cfg := nedo.DefaultConfig(opt.LatentDim)
	var weights *nedo.Weights
	var err error
	if opt.InitWeights == nil {
		weights, err = NewInitWeights(cfg, NewRNG(opt.Seed))
		if err != nil {
			return nil, nil, err
		}
	} else {
		if err := opt.InitWeights.Validate(); err != nil {
			return nil, nil, err
		}
		if opt.InitWeights.Config != cfg {
			return nil, nil, fmt.Errorf("initial model config does not match the trainer config for H=%d", cfg.LatentDim)
		}
		weights = opt.InitWeights.Clone()
	}
	optimizer := NewOptimizer(cfg, opt.WeightDecay)

	if err := os.MkdirAll(opt.OutputDir, 0o755); err != nil {
		return nil, nil, err
	}
	if opt.InitWeights != nil || opt.ResumeFrom != "" {
		entries, err := os.ReadDir(opt.OutputDir)
		if err != nil {
			return nil, nil, err
		}
		if len(entries) > 0 {
			return nil, nil, fmt.Errorf("nedotrain: handoff and fine-tuning require an empty output directory: %s", opt.OutputDir)
		}
	}
	ckptPath := CheckpointPath(opt.OutputDir, cfg.LatentDim)
	startStep, resets := 0, 0
	var lossLog []LogRecord
	if opt.Resume || opt.ResumeFrom != "" {
		source := ckptPath
		if opt.ResumeFrom != "" {
			source = opt.ResumeFrom
		}
		ck, err := loadCheckpoint(source, weights, optimizer)
		switch {
		case err == nil:
			if ck.ContactTruncation != opt.ContactTruncation || ck.ContactPenalty != opt.ContactPenalty {
				return nil, nil, fmt.Errorf("checkpoint contact truncation is %t and penalty %g; use the same settings to resume, or --init-model for fine-tuning", ck.ContactTruncation, ck.ContactPenalty)
			}
			if ck.Step < 0 || ck.Step > opt.Steps {
				return nil, nil, fmt.Errorf("checkpoint step %d outside requested range [0, %d]", ck.Step, opt.Steps)
			}
			startStep, lossLog, resets = ck.Step, ck.LossLog, ck.Resets
			logf("[eos-nedo train] Resumed from %s at step %d/%d", source, startStep, opt.Steps)
		case opt.ResumeFrom != "" || !errors.Is(err, os.ErrNotExist):
			return nil, nil, err
		}
	}
	model, err := NewModel(weights)
	if err != nil {
		return nil, nil, err
	}

	// The simulation stream is separate from the init stream. A resumed run
	// draws a new pool (the checkpoint holds no pool state), so the stream
	// also depends on the start step.
	rng := NewRNG(opt.Seed + 0x51ed270b + uint64(startStep)*0x9e3779b97f4a7c15)

	var customObjs []*Mesh
	if opt.ObjDir != "" {
		// A missing directory is not an error, as in the Python trainer.
		if entries, err := os.ReadDir(opt.ObjDir); err == nil {
			for _, e := range entries { // ReadDir sorts by name
				if e.IsDir() || filepath.Ext(e.Name()) != ".obj" {
					continue
				}
				p := filepath.Join(opt.ObjDir, e.Name())
				if m, err := LoadOBJGarment(p); err == nil {
					customObjs = append(customObjs, m)
				} else {
					logf("[eos-nedo train] Skipped %s: %v", p, err)
				}
			}
			logf("[eos-nedo train] Loaded %d custom .obj garments from %s", len(customObjs), opt.ObjDir)
		}
	}

	// A fixed library of garments makes respawns cheap.
	libSize := 48
	if opt.Smoke {
		libSize = 12
	}
	library := make([]*Mesh, libSize)
	for i := range library {
		if library[i], err = SampleGarment(rng, opt.MinVerts, opt.MaxVerts, customObjs); err != nil {
			return nil, nil, fmt.Errorf("build mesh library: %w", err)
		}
	}
	spawn := func(horizons []int) (*SimInstance, error) {
		return SpawnSim(rng, SpawnOptions{
			H: opt.DT, ScaleInit: float64(cfg.ScaleInit), Horizons: horizons,
			Library: library, SelfContact: opt.SelfContact, ContactTruncation: opt.ContactTruncation, ContactPenalty: opt.ContactPenalty,
		})
	}
	pool := make([]*SimInstance, opt.PoolSize)
	for i := range pool {
		if pool[i], err = spawn(ActiveHorizonWindow(startStep, opt.CurriculumInterval, 6)); err != nil {
			return nil, nil, err
		}
	}

	batch := min(opt.BatchSize, len(pool))
	workers := opt.Workers
	if workers <= 0 {
		workers = runtime.GOMAXPROCS(0)
	}
	workers = min(workers, batch)
	workspaces := make([]Workspace, workers)
	results := make([]stepResult, batch)
	for i := range results {
		results[i].grads = NewZeroWeights(cfg)
	}
	accum := NewZeroWeights(cfg)

	device := "eos-cpu"
	var tb *trunkBatch
	insts := make([]*SimInstance, batch)
	if opt.Trunk != nil {
		device = opt.Trunk.Name()
		tb = newTrunkBatch(cfg, batch)
		if err := opt.Trunk.SetWeights(trunkTensors(weights)); err != nil {
			return nil, nil, err
		}
	}

	paramCount := cfg.ParamCount()
	logf("[eos-nedo train] arch=%s H=%d params=%d device=%s workers=%d pool=%d batch=%d steps=%d verts=[%d,%d] mesh_lib=%d self_contact=%v",
		cfg.Arch, cfg.LatentDim, paramCount, device, workers, opt.PoolSize, opt.BatchSize, opt.Steps, opt.MinVerts, opt.MaxVerts, libSize, opt.SelfContact)

	t0 := time.Now()
	var firstRatios, lastRatios, firstEnergies, lastEnergies []float64
	warmup := min(100, max(10, opt.Steps/20))
	win := max(5, min(20, opt.Steps/4))
	save := func(step int) error {
		if opt.CheckpointEvery <= 0 {
			return nil
		}
		return saveCheckpoint(ckptPath, step, weights, optimizer, lossLog, resets, opt.ContactTruncation, opt.ContactPenalty)
	}

	for step := startStep; step < opt.Steps; step++ {
		if err := ctx.Err(); err != nil {
			if serr := save(step); serr != nil {
				return nil, nil, errors.Join(err, serr)
			}
			return nil, nil, err
		}
		lr := CosineLR(step, opt.Steps, opt.LRMax, opt.LRMin, warmup)
		horizons := ActiveHorizonWindow(step, opt.CurriculumInterval, 6)
		batchIdx := rng.Perm(len(pool))[:batch]

		// All forward, energy and backward passes of the batch use the same
		// weights, so they run in parallel. Results are combined below in
		// batch order, which keeps a run reproducible from its seed.
		if opt.Trunk != nil {
			for b := range insts {
				insts[b] = pool[batchIdx[b]]
			}
			if err := runBatchTrunk(model, opt.Trunk, tb, insts, results, workers); err != nil {
				return nil, nil, fmt.Errorf("step %d: %w", step+1, err)
			}
		} else {
			var next atomic.Int64
			var wg sync.WaitGroup
			for wk := 0; wk < workers; wk++ {
				wg.Add(1)
				go func(ws *Workspace) {
					defer wg.Done()
					for {
						b := int(next.Add(1)) - 1
						if b >= batch {
							return
						}
						runInstance(model, ws, pool[batchIdx[b]], &results[b])
					}
				}(&workspaces[wk])
			}
			wg.Wait()
		}

		zeroWeights(accum)
		valid := 0
		var ratios []float64
		var energyAfter float64
		for b := 0; b < batch; b++ {
			res := &results[b]
			if res.err != nil {
				return nil, nil, fmt.Errorf("step %d: %w", step+1, res.err)
			}
			idx := batchIdx[b]
			inst := pool[idx]
			eBefore, eAfter := inst.ECurr, res.eNext
			exploded := !isFinite(eAfter) || !isFinite(res.gNorm) || !isFinite(res.maxX) ||
				eAfter > 1e5 || eAfter > 50*math.Max(math.Abs(eBefore), 1) || res.maxX > 25
			if exploded {
				if pool[idx], err = spawn(horizons); err != nil {
					return nil, nil, err
				}
				resets++
				continue
			}

			// Per-instance gradient normalization: g_param /= ||g_param||.
			if res.gNorm > 1e-12 {
				axpyWeights(accum, res.grads, float32(1/(res.gNorm+1e-12)))
				valid++
			}
			ratios = append(ratios, eAfter/(math.Abs(eBefore)+1e-12))
			energyAfter += eAfter

			// Advance the instance and keep (E, dG/dX) for its next iteration.
			n3 := 3 * inst.Mesh.N
			inst.XCurr, inst.ECurr, inst.GCurr = res.xNext, res.eNext, res.gNext
			copy(inst.GHist[n3:], inst.GHist[:2*n3])
			copy(inst.GHist[:n3], res.g32)
			copy(inst.DXHist[n3:], inst.DXHist[:2*n3])
			copy(inst.DXHist[:n3], res.dx)
			inst.SPrev = res.sNew
			inst.KIter++
			if inst.KIter >= inst.KBudget {
				if inst.TStep+1 >= inst.Horizon {
					if pool[idx], err = spawn(horizons); err != nil {
						return nil, nil, err
					}
				} else {
					inst.Advance(opt.SelfContact, rng)
				}
			}
		}

		if valid > 0 {
			inv := float32(1 / float64(valid))
			for _, t := range tensorRefs(accum) {
				for i := range *t.Data {
					(*t.Data)[i] *= inv
				}
			}
			optimizer.Step(weights, accum, lr)
			model.Sync()
			if opt.Trunk != nil {
				if err := opt.Trunk.SetWeights(trunkTensors(weights)); err != nil {
					return nil, nil, fmt.Errorf("step %d: %w", step+1, err)
				}
			}

			ratio := median(ratios)
			avgE := energyAfter / float64(valid)
			if step-startStep < win {
				firstRatios = append(firstRatios, ratio)
				firstEnergies = append(firstEnergies, avgE)
			}
			if opt.Steps-1-step < win {
				lastRatios = append(lastRatios, ratio)
				lastEnergies = append(lastEnergies, avgE)
			}
			if (step+1)%opt.LogEvery == 0 || step == startStep || step == opt.Steps-1 {
				sps := float64(step-startStep+1) / math.Max(time.Since(t0).Seconds(), 1e-6)
				lossLog = append(lossLog, LogRecord{
					Step: step + 1, LR: lr, EnergyRatio: ratio, MeanEnergy: avgE,
					HorizonMax: horizons[len(horizons)-1], StepsPerSec: sps, Resets: resets,
				})
				logf("[step %6d/%d] lr=%.2e G_after/G_before=%.4f G=%.4e horizons=%s sps=%.1f resets=%d",
					step+1, opt.Steps, lr, ratio, avgE, formatInts(horizons), sps, resets)
			}
		}

		if opt.CheckpointEvery > 0 && (step+1)%opt.CheckpointEvery == 0 {
			if err := save(step + 1); err != nil {
				return nil, nil, fmt.Errorf("save checkpoint: %w", err)
			}
		}
	}

	total := time.Since(t0).Seconds()
	if err := save(opt.Steps); err != nil {
		return nil, nil, fmt.Errorf("save checkpoint: %w", err)
	}
	if lossLog == nil {
		lossLog = []LogRecord{}
	}
	stats := &TrainStats{
		StepsCompleted:         opt.Steps,
		ElapsedSec:             total,
		StepsPerSec:            float64(max(opt.Steps-startStep, 1)) / math.Max(total, 1e-6),
		ParamCount:             paramCount,
		Resets:                 resets,
		InitialEnergyRatioMean: mean(firstRatios, 1),
		FinalEnergyRatioMean:   mean(lastRatios, 1),
		InitialEnergyMean:      mean(firstEnergies, 0),
		FinalEnergyMean:        mean(lastEnergies, 0),
		Device:                 device,
		ContactTruncation:      opt.ContactTruncation,
		ContactPenalty:         opt.ContactPenalty,
		LossLog:                lossLog,
	}
	return weights, stats, nil
}
