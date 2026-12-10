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
// the CPU otherwise. "cuda" fails when CUDA cannot be used.
func openTrunk(device string, latentDim int, stdout io.Writer) (nedotrain.TrunkEngine, error) {
	switch device {
	case "cpu":
		return nil, nil
	case "cuda", "auto":
	default:
		return nil, fmt.Errorf("eos-nedo train: unknown --device %q (want auto, cuda or cpu)", device)
	}
	cfg := nedo.DefaultConfig(latentDim)
	eng, err := cuda.NewNeDOTrainEngine(cuda.NeDOTrainConfig{
		LatentDim: cfg.LatentDim, InputDim: cfg.InputDim, LayerNormEps: cfg.LayerNormEps,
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

// runTrain trains NeDO v1 on the Eos CUDA backend or the Eos CPU kernels,
// runs the post-training benchmarks, and exports the Eos bundle. Its flags mirror the Python
// reference trainer (scripts/colab/train_nedo.py).
func runTrain(args []string, stdout, stderr io.Writer) error {
	opt := nedotrain.DefaultOptions()
	fs := flag.NewFlagSet("train", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.IntVar(&opt.LatentDim, "latent-dim", opt.LatentDim, "latent dim H (96 hero, 32 mobile)")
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
		explicitWidth := false
		fs.Visit(func(f *flag.Flag) {
			if f.Name == "latent-dim" {
				explicitWidth = true
			}
		})
		if !explicitWidth {
			opt.LatentDim = weights.Config.LatentDim
		}
		opt.InitWeights = weights
	}
	opt.Log = stdout
	trunk, err := openTrunk(*device, opt.LatentDim, stdout)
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
