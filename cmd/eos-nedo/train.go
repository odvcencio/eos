//go:build !notrain && !wasm

package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"runtime/pprof"
	"syscall"
	"time"

	"m31labs.dev/eos/runtime/backends/cuda"
	"m31labs.dev/eos/runtime/nedo"
	"m31labs.dev/eos/runtime/nedo/nedotrain"
)

// openTrunk returns the accelerator for --device, or nil for the CPU. "auto"
// uses the Eos CUDA backend when this build has it and a device answers, and
// the CPU otherwise. "cuda" fails when CUDA cannot be used. cfg is the
// resolved training configuration (see resolvedTrainConfig).
func openTrunk(device string, cfg nedo.Config, stdout io.Writer) (nedotrain.TrunkEngine, error) {
	switch device {
	case "cpu":
		return nil, nil
	case "cuda", "auto":
	default:
		return nil, fmt.Errorf("eos-nedo train: unknown --device %q (want auto, cuda or cpu)", device)
	}
	eng, err := cuda.NewNeDOTrainEngine(cuda.NeDOTrainConfig{
		LatentDim: cfg.LatentDim, InputDim: cfg.InputDim, LayerNormEps: cfg.LayerNormEps,
		NumAggLayers: cfg.NumAggLayers, LaplacianAgg: cfg.LaplacianAgg, LocalScale: cfg.LocalScale,
		GlobalContext: cfg.GlobalContext, EdgeWeightAgg: cfg.EdgeWeightAgg, ResidualSkip: cfg.ResidualSkip,
		LocalScaleMax: cfg.EffectiveLocalScaleMax(),
	})
	if err == nil {
		return eng, nil
	}
	if device == "cuda" {
		return nil, fmt.Errorf("eos-nedo train: --device cuda: %w", err)
	}
	if cuda.NeDOTrainAvailable() {
		fmt.Fprintf(stdout, "[eos-nedo train] CUDA is not usable (%v); training on the CPU\n", err)
	}
	return nil, nil
}

// resolvedTrainConfig resolves opt into the nedo.Config that Train will
// build, mirroring nedotrain.Train: the arch default (nedo_v2 sets
// KHis=4, 2 aggregation layers, LaplacianAgg and LocalScale; nedo_v3 sets
// KHis=4, 3 aggregation layers, LaplacianAgg, GlobalContext, LocalScale
// and LocalScaleMax=4; nedo_v4 sets KHis=4, 4 aggregation layers,
// LaplacianAgg, GlobalContext, EdgeWeightAgg, CurvaturePrecond,
// ResidualSkip, LocalScale and LocalScaleMax=4), then the explicit
// KHis / NumAggLayers / LaplacianAgg / LocalScale / GlobalContext /
// CurvaturePrecond / EdgeWeightAgg / ResidualSkip / LocalScaleMax overrides.
func resolvedTrainConfig(opt nedotrain.Options) nedo.Config {
	cfg := nedo.DefaultConfig(opt.LatentDim)
	if opt.Arch == nedo.ArchV2 {
		cfg = nedo.DefaultConfigV2(opt.LatentDim)
	}
	if opt.Arch == nedo.ArchV3 {
		cfg = nedo.DefaultConfigV3(opt.LatentDim)
	}
	if opt.Arch == nedo.ArchV4 {
		cfg = nedo.DefaultConfigV4(opt.LatentDim)
	}
	if opt.Arch != "" {
		cfg.Arch = opt.Arch
	}
	if opt.KHis != 0 {
		cfg.KHis = opt.KHis
		cfg.InputDim = 3 + 6*cfg.KHis
	}
	if opt.NumAggLayers != 0 {
		cfg.NumAggLayers = opt.NumAggLayers
	}
	if opt.LaplacianAgg {
		cfg.LaplacianAgg = true
	}
	if opt.LocalScale {
		cfg.LocalScale = true
	}
	if opt.GlobalContext {
		cfg.GlobalContext = true
	}
	if opt.CurvaturePrecond {
		cfg.CurvaturePrecond = true
	}
	if opt.EdgeWeightAgg {
		cfg.EdgeWeightAgg = true
	}
	if opt.ResidualSkip {
		cfg.ResidualSkip = true
	}
	if opt.LocalScaleMax > 0 {
		cfg.LocalScaleMax = float32(opt.LocalScaleMax)
	}
	if cfg.CurvaturePrecond {
		// Mirror Train: curvature preconditioning widens the feature
		// input by 4 (preconditioned current/history slots live in the
		// same layout), so a --k-his override keeps the wider InputDim.
		cfg.InputDim = 3 + 6*cfg.KHis + 4
	}
	return cfg
}

// runTrain trains NeDO v1, v2, v3 or v4 on the Eos CUDA backend or the Eos CPU kernels,
// runs the post-training benchmarks, and exports the Eos bundle. Its flags mirror the Python
// reference trainer (scripts/colab/train_nedo.py).
func runTrain(args []string, stdout, stderr io.Writer) error {
	opt := nedotrain.DefaultOptions()
	fs := flag.NewFlagSet("train", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.IntVar(&opt.LatentDim, "latent-dim", opt.LatentDim, "latent dim H (96 hero, 32 mobile)")
	fs.StringVar(&opt.Arch, "arch", opt.Arch, "architecture: nedo_v1, nedo_v2, nedo_v3 or nedo_v4")
	fs.IntVar(&opt.KHis, "k-his", opt.KHis, "history steps K_his (0 = arch default: 3 for v1, 4 for v2/v3/v4)")
	fs.IntVar(&opt.NumAggLayers, "agg-layers", opt.NumAggLayers, "aggregation layers (0 = arch default: 1 for v1, 2 for v2, 3 for v3, 4 for v4)")
	fs.BoolVar(&opt.LaplacianAgg, "laplacian-agg", opt.LaplacianAgg, "Laplacian (mean + v-mean) aggregation input")
	fs.BoolVar(&opt.LocalScale, "local-scale", opt.LocalScale, "per-vertex local scale output (dirOut = 4)")
	fs.BoolVar(&opt.GlobalContext, "global-context", opt.GlobalContext, "per-segment global mean latent in aggregation input (v3; aggIn grows by H)")
	fs.BoolVar(&opt.CurvaturePrecond, "curvature-precond", opt.CurvaturePrecond, "curvature preconditioning of gradient features (v4)")
	fs.BoolVar(&opt.EdgeWeightAgg, "edge-weight-agg", opt.EdgeWeightAgg, "edge-weighted (sqrt diagH) 1-ring aggregation (v4)")
	fs.BoolVar(&opt.ResidualSkip, "residual-skip", opt.ResidualSkip, "residual-skip direction output (dirOut = 5 with local scale; v4)")
	fs.IntVar(&opt.UnrollSteps, "unroll-steps", opt.UnrollSteps, "unrolled training steps (0 = arch default: 1 for v1-v3, 2 for v4)")
	fs.Float64Var(&opt.LocalScaleMax, "local-scale-max", opt.LocalScaleMax, "max per-vertex local scale exponent (0 = arch default: 2 for v1/v2, 4 for v3/v4)")
	fs.Float64Var(&opt.AnisoRatioMax, "aniso-ratio-max", opt.AnisoRatioMax, "max anisotropy ratio (0 = arch default)")
	fs.Float64Var(&opt.DtScaleMax, "dt-scale-max", opt.DtScaleMax, "max dt scale (0 = arch default)")
	fs.Float64Var(&opt.EMADecay, "ema-decay", opt.EMADecay, "EMA decay for the exported weights (0 = off, e.g. 0.999)")
	fs.IntVar(&opt.Steps, "steps", opt.Steps, "total training steps")
	fs.IntVar(&opt.PoolSize, "pool-size", opt.PoolSize, "simulation pool size P")
	fs.IntVar(&opt.BatchSize, "batch-size", opt.BatchSize, "sampled batch size B per step")
	fs.Float64Var(&opt.DT, "dt", opt.DT, "simulation timestep h in seconds")
	fs.IntVar(&opt.MinVerts, "min-verts", opt.MinVerts, "min procedural garment vertices")
	fs.IntVar(&opt.MaxVerts, "max-verts", opt.MaxVerts, "max procedural garment vertices")
	fs.IntVar(&opt.CurriculumInterval, "curriculum-interval", opt.CurriculumInterval, "steps per rollout horizon unlock")
	fs.Float64Var(&opt.LRMax, "lr-max", opt.LRMax, "initial cosine learning rate")
	fs.Float64Var(&opt.LRMin, "lr-min", opt.LRMin, "final cosine learning rate")
	fs.Float64Var(&opt.WeightDecay, "weight-decay", opt.WeightDecay, "weight decay")
	fs.Float64Var(&opt.ContactPenalty, "contact-penalty", 0, "weight on the mass-scaled correction to clipped proposals")
	fs.BoolVar(&opt.ContactTruncation, "contact-truncation", false, "train with analytical capsule and floor truncation in each rollout")
	fs.BoolVar(&opt.SelfContact, "self-contact", false, "enable the sampled self-contact penalty")
	fs.Float64Var(&opt.StiffnessScaleMax, "stiffness-scale-max", opt.StiffnessScaleMax, "max stiffness scale (<=1 disables)")
	fs.Float64Var(&opt.MassGradientMax, "mass-gradient-max", opt.MassGradientMax, "max mass gradient ratio (<=1 disables)")
	fs.Float64Var(&opt.TetFraction, "tet-fraction", opt.TetFraction, "fraction of volumetric tet instances in [0,1]")
	fs.StringVar(&opt.ObjDir, "obj-dir", "", "optional directory of custom .obj garments")
	fs.StringVar(&opt.OutputDir, "output-dir", opt.OutputDir, "output and checkpoint directory")
	fs.IntVar(&opt.CheckpointEvery, "checkpoint-every", opt.CheckpointEvery, "save a checkpoint every N steps (0 disables)")
	fs.IntVar(&opt.LogEvery, "log-every", opt.LogEvery, "log metrics every N steps")
	fs.BoolVar(&opt.Resume, "resume", false, "resume from the checkpoint in --output-dir if present")
	fs.StringVar(&opt.ResumeFrom, "resume-from", "", "require this checkpoint as input and save progress in --output-dir")
	fs.Uint64Var(&opt.Seed, "seed", opt.Seed, "random seed")
	fs.IntVar(&opt.Workers, "workers", 0, "instances trained in parallel per step (0 = min(batch size, CPUs))")
	initModel := fs.String("init-model", "", "fine-tune a .mll or .safetensors model with a fresh optimizer in an empty output directory")
	initConfig := fs.String("init-config", "", "optional config.json for safetensors initialization")
	device := fs.String("device", "auto", "where the network trunk runs: auto, cuda (Eos CUDA backend) or cpu")
	smoke := fs.Bool("smoke", false, "fast 20-step end-to-end training, benchmark and export check")
	cpuProfile := fs.String("cpuprofile", "", "write a CPU profile of the run to this file")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() > 0 {
		return fmt.Errorf("eos-nedo train: unexpected argument %q", fs.Arg(0))
	}
	if *smoke {
		// Smoke sizes replace the size flags, as in the Python trainer.
		opt.ApplySmoke()
	}
	if *initConfig != "" && *initModel == "" {
		return fmt.Errorf("eos-nedo train: --init-config requires --init-model")
	}
	if *initModel != "" {
		weights, err := loadModelAuto(*initModel, *initConfig)
		if err != nil {
			return err
		}
		explicit := map[string]bool{}
		fs.Visit(func(f *flag.Flag) { explicit[f.Name] = true })
		// Architecture fields the user did not name come from the init
		// model, so fine-tuning a v2 checkpoint needs no matching flags.
		// Explicit flags still win (and a mismatch is rejected by Train).
		if !explicit["latent-dim"] {
			opt.LatentDim = weights.Config.LatentDim
		}
		if !explicit["arch"] {
			opt.Arch = weights.Config.Arch
		}
		if !explicit["k-his"] {
			opt.KHis = weights.Config.KHis
		}
		if !explicit["agg-layers"] {
			opt.NumAggLayers = weights.Config.NumAggLayers
		}
		if !explicit["laplacian-agg"] {
			opt.LaplacianAgg = weights.Config.LaplacianAgg
		}
		if !explicit["local-scale"] {
			opt.LocalScale = weights.Config.LocalScale
		}
		if !explicit["global-context"] {
			opt.GlobalContext = weights.Config.GlobalContext
		}
		if !explicit["curvature-precond"] {
			opt.CurvaturePrecond = weights.Config.CurvaturePrecond
		}
		if !explicit["edge-weight-agg"] {
			opt.EdgeWeightAgg = weights.Config.EdgeWeightAgg
		}
		if !explicit["residual-skip"] {
			opt.ResidualSkip = weights.Config.ResidualSkip
		}
		if !explicit["local-scale-max"] {
			opt.LocalScaleMax = float64(weights.Config.LocalScaleMax)
		}
		opt.InitWeights = weights
	}
	opt.Log = stdout
	trunk, err := openTrunk(*device, resolvedTrainConfig(opt), stdout)
	if err != nil {
		return err
	}
	if trunk != nil {
		opt.Trunk = trunk
		defer trunk.Close()
	}
	if *cpuProfile != "" {
		f, err := os.Create(*cpuProfile)
		if err != nil {
			return fmt.Errorf("eos-nedo train: %w", err)
		}
		defer f.Close()
		if err := pprof.StartCPUProfile(f); err != nil {
			return fmt.Errorf("eos-nedo train: %w", err)
		}
		defer pprof.StopCPUProfile()
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	weights, stats, err := nedotrain.Train(ctx, opt)
	if err != nil {
		return fmt.Errorf("eos-nedo train: %w", err)
	}

	fmt.Fprintln(stdout, "[eos-nedo train] Running post-training benchmarks (hanging sheet, 100x stiffness/mass, 3D tet twist)...")
	tb := time.Now()
	bench, err := nedotrain.RunBenchmarks(weights, opt.Smoke)
	if err != nil {
		return fmt.Errorf("eos-nedo train: benchmarks: %w", err)
	}
	benchSec := time.Since(tb).Seconds()

	artifacts, err := nedotrain.ExportArtifacts(weights, opt.OutputDir, stats, bench)
	if err != nil {
		return fmt.Errorf("eos-nedo train: export: %w", err)
	}

	last := func(v []float64) float64 { return v[len(v)-1] }
	hs, tet := bench.HangingSheet, bench.TetTwist
	fmt.Fprintf(stdout, "\n=== NeDO-%d Summary (bench %.2fs) ===\n", opt.LatentDim, benchSec)
	fmt.Fprintf(stdout, "Training: device=%s steps=%d elapsed=%.2fs (%.1f steps/s) G_ratio: %.4f -> %.4f\n",
		stats.Device, stats.StepsCompleted, stats.ElapsedSec, stats.StepsPerSec, stats.InitialEnergyRatioMean, stats.FinalEnergyRatioMean)
	fmt.Fprintf(stdout, "Hanging sheet (%d iters, N=%d): NeDO rel_res=%.4e (GD=%.4e, Jacobi-PCG=%.4e)\n",
		hs.Iters, hs.NumVertices, last(hs.NeDO.RelResidual), last(hs.GD.RelResidual), last(hs.JacobiPCG.RelResidual))
	fmt.Fprintf(stdout, "Stiffness 100x rel_res=%.4e | Mass 100x rel_res=%.4e\n",
		bench.Stiffness["100x"].FinalRelResidual, bench.Mass["100x"].FinalRelResidual)
	fmt.Fprintf(stdout, "Zero-shot 3D tet twist (N=%d, T=%d): NeDO rel_res=%.4e (GD=%.4e, Jacobi-PCG=%.4e)\n",
		tet.NumVertices, tet.NumTets, last(tet.NeDO.RelResidual), last(tet.GD.RelResidual), last(tet.JacobiPCG.RelResidual))
	fmt.Fprintln(stdout, "Exported artifacts:")
	for _, a := range artifacts {
		fmt.Fprintf(stdout, "  - %s: %d bytes (sha256=%s...)\n", a.Name, a.Bytes, a.SHA256[:16])
	}
	return nil
}
