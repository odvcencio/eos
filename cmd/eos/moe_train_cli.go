package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"

	"m31labs.dev/eos/internal/moecheckpoint"
	eos "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backend"
)

// Runs capped LoRA training command.
func runMoETrainLoRA(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("moe train-lora", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	cf := addMoECheckpointFlags(fs)
	corpusFlag := fs.String("corpus", "", "training corpus file")
	evalFlag := fs.String("eval", "", "optional eval corpus file")
	outFlag := fs.String("out", "", "output .eosn v3 needle path")
	idFlag := fs.String("id", "", "adapter id recorded in needle")
	rankFlag := fs.Int("rank", 8, "LoRA rank")
	alphaFlag := fs.Float64("alpha", 16, "LoRA alpha")
	targetsFlag := fs.String("targets", "wo,mlp_parallel,router", "comma-separated LoRA targets")
	freezeVocabFlag := fs.Bool("freeze-vocab", false, "exclude vocab_head from LoRA targets")
	layersFlag := fs.String("layers", "", "comma-separated train layers (empty=all)")
	stepsFlag := fs.Int("steps", 100, "training steps")
	batchFlag := fs.Int("batch-size", 2, "batch size per micro-step")
	gradAccumFlag := fs.Int("grad-accum", 4, "gradient accumulation steps")
	seqLenFlag := fs.Int("seq-len", 512, "maximum sequence length")
	lrFlag := fs.Float64("lr", 2e-4, "peak learning rate")
	minLRFlag := fs.Float64("min-lr", 2e-5, "minimum learning rate")
	warmupFlag := fs.Int("warmup", 10, "warmup steps")
	weightDecayFlag := fs.Float64("weight-decay", 0.01, "AdamW weight decay")
	gradClipFlag := fs.Float64("grad-clip", 1.0, "gradient clip norm")
	lambdaKLFlag := fs.Float64("lambda-kl", 0.05, "KL penalty weight")
	quantFlag := fs.String("quant-out", "bf16", "output needle quantization: bf16|q4")
	skipEvalFlag := fs.Bool("skip-eval", false, "skip initial and final eval loss passes")
	var ckptPath string
	fs.StringVar(&ckptPath, "ckpt", "", "trainer checkpoint path to save")
	fs.StringVar(&ckptPath, "checkpoint", "", "alias for --ckpt")
	resumeFlag := fs.String("resume", "", "trainer checkpoint to resume from")
	saveEveryFlag := fs.Int("save-every", 0, "checkpoint save interval (0=final only)")
	backendFlag := fs.String("backend", "auto", "expert backend: auto|cuda|metal|vulkan|cpu")
	deviceFlag := fs.Int("device", 0, "CUDA device ordinal")
	expertFormatFlag := fs.String("expert-format", "tq3", "routed expert packing: tq3|q4")
	denseFormatFlag := fs.String("dense-format", "q4", "dense matrix format: q4|f32")
	seedFlag := fs.Int64("seed", 42, "training random seed")
	shuffleEpochs := fs.Bool("shuffle-epochs", false, "sample every eligible row once per shuffled epoch using --seed (checkpoint v2)")
	shuffleParent := fs.String("shuffle-parent-sha256", "", "SHA-256 of the v1 parent when starting shuffled epochs, also required for its v2 resumes")
	logEveryFlag := fs.Int("log-every", 0, "training log interval in steps (0=default)")
	jsonOut := fs.Bool("json", false, "print the report as JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("eos moe train-lora takes no positional arguments")
	}
	if strings.TrimSpace(*corpusFlag) == "" {
		return fmt.Errorf("--corpus is required")
	}
	requested := strings.ToLower(strings.TrimSpace(*backendFlag))
	if err := validateMoEBackendFlag(requested); err != nil {
		return err
	}
	if *rankFlag < 1 {
		return fmt.Errorf("invalid --rank %d: want at least 1", *rankFlag)
	}
	if *alphaFlag <= 0 {
		return fmt.Errorf("invalid --alpha %v: want positive", *alphaFlag)
	}
	if *stepsFlag < 0 || (*stepsFlag == 0 && strings.TrimSpace(*resumeFlag) == "") {
		return fmt.Errorf("invalid --steps %d: want at least 1", *stepsFlag)
	}
	if *batchFlag < 1 || *gradAccumFlag < 1 || *seqLenFlag < 2 {
		return fmt.Errorf("invalid --batch-size %d, --grad-accum %d, or --seq-len %d", *batchFlag, *gradAccumFlag, *seqLenFlag)
	}
	if *lrFlag <= 0 || *minLRFlag < 0 || *warmupFlag < 0 || *weightDecayFlag < 0 || *gradClipFlag < 0 || *lambdaKLFlag < 0 || *saveEveryFlag < 0 || *logEveryFlag < 0 {
		return fmt.Errorf("invalid optimizer hyperparameters")
	}
	if *deviceFlag < 0 {
		return fmt.Errorf("invalid --device %d", *deviceFlag)
	}
	quantOut, err := normalizeMoEQuantFlag(*quantFlag)
	if err != nil {
		return fmt.Errorf("invalid --quant-out: %w", err)
	}
	targets, err := parseMoELoRATargets(*targetsFlag)
	if err != nil {
		return err
	}
	if *freezeVocabFlag {
		filtered := make([]backend.MoENeedleTarget, 0, len(targets))
		for _, tgt := range targets {
			if tgt != backend.MoETargetVocabHead {
				filtered = append(filtered, tgt)
			}
		}
		if len(filtered) == 0 {
			return fmt.Errorf("--freeze-vocab removes all LoRA targets: --targets must name at least one non-vocab_head target")
		}
		targets = filtered
	}
	layers, err := parseMoETrainLayers(*layersFlag)
	if err != nil {
		return err
	}
	packing, err := parseMoEExpertFormat(*expertFormatFlag)
	if err != nil {
		return err
	}
	denseFmt, err := eos.ParseWeightQuantFormat(*denseFormatFlag)
	if err != nil {
		return err
	}
	class, _, detectErr := detectMoEClass(ctx, cf)
	if err := rejectRecurrentMoE(class, detectErr, "train-lora"); err != nil {
		return err
	}
	source, err := openMoECheckpoint(ctx, cf)
	if err != nil {
		return err
	}
	model, opened, cfg, err := openMoEDecoderPrepared(ctx, source, requested, *deviceFlag, packing, denseFmt, eos.LoopedKVFP32, 1, 0, 0, false)
	if err != nil {
		return err
	}
	if opened.Close != nil {
		defer opened.Close()
	}
	tok, _ := loadMoETokenizer(source)
	id := strings.TrimSpace(*idFlag)
	if id == "" {
		id = "moe-lora"
	}
	outPath := strings.TrimSpace(*outFlag)
	if outPath == "" {
		outPath = filepath.Base(id) + ".eosn"
	}
	baseModel := source.Model
	if baseModel == "" {
		baseModel = source.Dir
	}
	logEvery := 0
	if *logEveryFlag > 0 {
		logEvery = *logEveryFlag
	} else if !*jsonOut {
		logEvery = 1
	}
	trainCfg := eos.MoELoRATrainConfig{
		Rank:           *rankFlag,
		Alpha:          float32(*alphaFlag),
		Steps:          *stepsFlag,
		BatchSize:      *batchFlag,
		GradAccum:      *gradAccumFlag,
		SeqLen:         *seqLenFlag,
		LR:             float32(*lrFlag),
		MinLR:          float32(*minLRFlag),
		WarmupSteps:    *warmupFlag,
		WeightDecay:    float32(*weightDecayFlag),
		GradClip:       float32(*gradClipFlag),
		LambdaKL:       float32(*lambdaKLFlag),
		TrainLayers:    layers,
		Targets:        targets,
		Seed:           *seedFlag,
		QuantOut:       quantOut,
		SkipEval:       *skipEvalFlag,
		CheckpointPath: strings.TrimSpace(ckptPath),
		ResumePath:     strings.TrimSpace(*resumeFlag),
		CorpusPath:     strings.TrimSpace(*corpusFlag),
		EvalPath:       strings.TrimSpace(*evalFlag),
		OutPath:        outPath,
		NeedleID:       id,
		BaseModel:      baseModel,
		SaveEvery:      *saveEveryFlag,
		LogEvery:       logEvery,

		ShuffleEpochs:       *shuffleEpochs,
		ShuffleParentSHA256: strings.TrimSpace(*shuffleParent),
	}
	if acc, ok := any(opened.Experts).(backend.LoopedMoETrainAccelerator); ok && acc != nil {
		trainCfg.Accelerator = acc
	} else if opened.gpu != nil {
		if acc, ok := any(opened.gpu).(backend.LoopedMoETrainAccelerator); ok && acc != nil {
			trainCfg.Accelerator = acc
		}
	}
	trainReport, needle, err := eos.TrainMoELoRA(ctx, model, tok, trainCfg)
	if err != nil {
		return err
	}
	if needle == nil {
		return fmt.Errorf("training produced no needle")
	}
	outNeedle, err := moeConvertNeedleQuant(needle, quantOut)
	if err != nil {
		return err
	}
	if err := eos.SaveMoENeedleV3(outPath, outNeedle); err != nil {
		return err
	}
	info := moeNeedleInfoReport(outNeedle, outPath)
	if inspected, ierr := eos.InspectMoENeedleV3(outPath); ierr == nil && inspected != nil {
		info = moeNeedleInfoReport(inspected, outPath)
	}
	targetNames := make([]string, 0, len(targets))
	for _, tgt := range targets {
		targetNames = append(targetNames, string(tgt))
	}
	report := map[string]any{
		"dir": source.Dir, "model": source.Model, "revision": source.Revision,
		"hidden_size": cfg.HiddenSize, "vocab_size": cfg.VocabSize,
		"backend": opened.ActiveBackend, "requested_backend": requested,
		"expert_format": string(packing), "dense_format": string(denseFmt),
		"steps": trainReport.Steps, "Steps": trainReport.Steps,
		"initial_loss": trainReport.InitialLoss, "InitialLoss": trainReport.InitialLoss,
		"final_loss": trainReport.FinalLoss, "FinalLoss": trainReport.FinalLoss,
		"eval_loss": trainReport.EvalLoss, "EvalLoss": trainReport.EvalLoss,
		"elapsed_seconds": trainReport.ElapsedSeconds, "ElapsedSeconds": trainReport.ElapsedSeconds,
		"tokens_per_sec": trainReport.TokensPerSec, "TokensPerSec": trainReport.TokensPerSec,
		"supervised_tokens":         trainReport.SupervisedTokens,
		"supervised_tokens_per_sec": trainReport.SupervisedTokensPerSec,
		"grad_norm":                 trainReport.GradNorm, "GradNorm": trainReport.GradNorm,
		"output_path": outPath, "out": outPath, "output": outPath, "OutputPath": outPath,
		"checkpoint_path": strings.TrimSpace(ckptPath), "ckpt": strings.TrimSpace(ckptPath),
		"train_output_path": trainReport.OutputPath, "train_checkpoint_path": trainReport.CheckpointPath,
		"resume": strings.TrimSpace(*resumeFlag),
		"corpus": strings.TrimSpace(*corpusFlag), "eval": strings.TrimSpace(*evalFlag),
		"id": id, "needle_id": id,
		"rank": *rankFlag, "alpha": *alphaFlag,
		"targets": targetNames, "layers": layers, "freeze_vocab": *freezeVocabFlag,
		"quant_out": quantOut, "quant_format": info["quant_format"],
		"seed":   *seedFlag,
		"sha256": info["sha256"], "payload_sha256": info["payload_sha256"],
		"geometry_hash": info["geometry_hash"],
		"needle_info":   info,
	}
	if opened.gpu != nil {
		stats := opened.gpu.Stats()
		if stats.KudaRouter {
			report["kuda_router"] = true
		}
		if stats.KudaQ4Transpose {
			report["kuda_q4_transpose"] = true
		}
		if stats.KudaAdamW {
			report["kuda_adamw"] = true
		}
		if stats.KudaQ4LoRA {
			report["kuda_q4_lora"] = true
		}
		if stats.KudaLoRA {
			report["kuda_lora"] = true
		}
		if stats.KudaGroupedLoRA {
			report["kuda_grouped_lora"] = true
		}
		if stats.KudaRouterBias {
			report["kuda_router_bias"] = true
		}
		if stats.KudaLoRAPacks != 0 {
			report["kuda_lora_packs"] = stats.KudaLoRAPacks
		}
		if stats.KudaAdamWPacks != 0 {
			report["kuda_adamw_packs"] = stats.KudaAdamWPacks
		}
	}
	if *shuffleEpochs {
		report["shuffle_epochs"] = true
		report["shuffle_parent_sha256"] = trainCfg.ShuffleParentSHA256
	}
	if *jsonOut {
		return writeMoEJSON(report)
	}
	fmt.Fprintf(os.Stdout, "out: %s\n", outPath)
	fmt.Fprintf(os.Stdout, "output_path: %s\n", outPath)
	fmt.Fprintf(os.Stdout, "id: %s\n", id)
	fmt.Fprintf(os.Stdout, "steps: %d\n", trainReport.Steps)
	fmt.Fprintf(os.Stdout, "initial_loss: %v\n", trainReport.InitialLoss)
	fmt.Fprintf(os.Stdout, "final_loss: %v\n", trainReport.FinalLoss)
	fmt.Fprintf(os.Stdout, "eval_loss: %v\n", trainReport.EvalLoss)
	fmt.Fprintf(os.Stdout, "elapsed_seconds: %v\n", trainReport.ElapsedSeconds)
	fmt.Fprintf(os.Stdout, "tokens_per_sec: %v\n", trainReport.TokensPerSec)
	fmt.Fprintf(os.Stdout, "supervised_tokens_per_sec: %v\n", trainReport.SupervisedTokensPerSec)
	fmt.Fprintf(os.Stdout, "grad_norm: %v\n", trainReport.GradNorm)
	fmt.Fprintf(os.Stdout, "quant_format: %v\n", info["quant_format"])
	fmt.Fprintf(os.Stdout, "sha256: %v\n", info["sha256"])
	fmt.Fprintf(os.Stdout, "geometry_hash: %v\n", info["geometry_hash"])
	return nil
}

// Packs PEFT adapter into needle.
func runMoEPackNeedle(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("moe pack-needle", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	var adapterPath string
	fs.StringVar(&adapterPath, "adapter", "", "PEFT adapter directory")
	fs.StringVar(&adapterPath, "input", "", "alias for --adapter")
	var outPath string
	fs.StringVar(&outPath, "out", "", "output .eosn v3 needle path")
	fs.StringVar(&outPath, "needle", "", "alias for --out")
	fs.StringVar(&outPath, "output", "", "alias for --out")
	idFlag := fs.String("id", "", "adapter id recorded in needle")
	var dirFlag string
	fs.StringVar(&dirFlag, "dir", "", "local checkpoint directory for geometry hash")
	fs.StringVar(&dirFlag, "local-dir", "", "alias for --dir")
	fs.StringVar(&dirFlag, "checkpoint-dir", "", "alias for --dir")
	modelFlag := fs.String("model", "", "base model identifier recorded in needle")
	fs.String("revision", "", "base model revision (accepted for compatibility)")
	baseModelFlag := fs.String("base-model", "", "base model identifier recorded in needle")
	quantFlag := fs.String("quant", "bf16", "needle quantization: bf16|q4")
	jsonOut := fs.Bool("json", false, "print the report as JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() == 1 && strings.TrimSpace(adapterPath) == "" {
		adapterPath = fs.Arg(0)
	} else if fs.NArg() != 0 {
		return fmt.Errorf("eos moe pack-needle takes at most one positional adapter argument")
	}
	adapterPath = strings.TrimSpace(adapterPath)
	if adapterPath == "" {
		return fmt.Errorf("--adapter is required")
	}
	quant, err := normalizeMoEQuantFlag(*quantFlag)
	if err != nil {
		return fmt.Errorf("invalid --quant: %w", err)
	}
	var spec eos.MoENeedleV3Spec
	spec.ID = strings.TrimSpace(*idFlag)
	if spec.ID == "" {
		spec.ID = filepath.Base(filepath.Clean(adapterPath))
	}
	spec.BaseModel = strings.TrimSpace(*baseModelFlag)
	if spec.BaseModel == "" {
		spec.BaseModel = strings.TrimSpace(*modelFlag)
	}
	spec.InferenceClass = eos.InferenceClassLoopedHybridMoE
	spec.QuantFormat = quant
	if dirValue := strings.TrimSpace(dirFlag); dirValue != "" {
		if spec.BaseModel == "" {
			spec.BaseModel = dirValue
		}
		if _, serr := os.Stat(filepath.Join(dirValue, "config.json")); serr == nil {
			if source, oerr := moecheckpoint.OpenLocal(ctx, dirValue); oerr == nil && source != nil {
				cfg := loopedMoEConfigFromSource(source)
				spec.GeometryHash = eos.ComputeLoopedGeometryHash(cfg)
				spec.BaseGeometryHash = spec.GeometryHash
				if source.Model != "" {
					spec.BaseModel = source.Model
					if strings.TrimSpace(*baseModelFlag) != "" {
						spec.BaseModel = strings.TrimSpace(*baseModelFlag)
					}
				}
			}
		}
	}
	needle, err := eos.ImportPEFTToMoENeedleV3(adapterPath, spec)
	if err != nil {
		return err
	}
	if needle == nil {
		return fmt.Errorf("PEFT import produced no needle")
	}
	needle, err = moeConvertNeedleQuant(needle, quant)
	if err != nil {
		return err
	}
	out := strings.TrimSpace(outPath)
	if out == "" {
		out = filepath.Base(filepath.Clean(adapterPath)) + ".eosn"
	}
	if err := eos.SaveMoENeedleV3(out, needle); err != nil {
		return err
	}
	info := moeNeedleInfoReport(needle, out)
	if inspected, ierr := eos.InspectMoENeedleV3(out); ierr == nil && inspected != nil {
		info = moeNeedleInfoReport(inspected, out)
	}
	report := map[string]any{
		"adapter": adapterPath, "adapter_dir": adapterPath,
		"out": out, "output": out, "output_path": out, "needle": out, "path": out,
		"id": info["id"], "adapter_id": info["id"], "name": info["name"],
		"base_model": info["base_model"],
		"rank":       info["rank"], "alpha": info["alpha"],
		"targets": info["targets"],
		"quant":   quant, "quant_format": info["quant_format"], "quantization": info["quant_format"],
		"geometry_hash": info["geometry_hash"], "base_geometry_hash": info["base_geometry_hash"],
		"sha256": info["sha256"], "payload_sha256": info["payload_sha256"], "digest": info["digest"],
		"projection_count": info["projection_count"], "num_projections": info["num_projections"],
		"projections": info["projections"],
		"needle_info": info,
	}
	if *jsonOut {
		return writeMoEJSON(report)
	}
	fmt.Fprintf(os.Stdout, "adapter: %s\n", adapterPath)
	fmt.Fprintf(os.Stdout, "out: %s\n", out)
	fmt.Fprintf(os.Stdout, "output_path: %s\n", out)
	printMoENeedleInfo(info)
	return nil
}

// Inspects v3 needle adapter file.
func runMoEInspectNeedle(args []string) error {
	fs := flag.NewFlagSet("moe inspect-needle", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	var needlePath string
	fs.StringVar(&needlePath, "needle", "", ".eosn v3 needle path")
	fs.StringVar(&needlePath, "path", "", "alias for --needle")
	fs.StringVar(&needlePath, "file", "", "alias for --needle")
	fs.StringVar(&needlePath, "input", "", "alias for --needle")
	jsonOut := fs.Bool("json", false, "print the inspection as JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() == 1 {
		needlePath = fs.Arg(0)
	} else if fs.NArg() > 1 {
		return fmt.Errorf("eos moe inspect-needle takes at most one positional argument")
	}
	needlePath = strings.TrimSpace(needlePath)
	if needlePath == "" {
		return fmt.Errorf("--needle is required")
	}
	needle, err := eos.InspectMoENeedleV3(needlePath)
	if err != nil {
		return err
	}
	report := moeNeedleInfoReport(needle, needlePath)
	if *jsonOut {
		return writeMoEJSON(report)
	}
	printMoENeedleInfo(report)
	return nil
}

// Merges needle into dense cache.
func runMoEMergeNeedle(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("moe merge-needle", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	cf := addMoECheckpointFlags(fs)
	var needlePath string
	fs.StringVar(&needlePath, "needle", "", ".eosn v3 needle path")
	fs.StringVar(&needlePath, "path", "", "alias for --needle")
	fs.StringVar(&needlePath, "file", "", "alias for --needle")
	fs.StringVar(&needlePath, "input", "", "alias for --needle")
	var outPath string
	fs.StringVar(&outPath, "out", "", "merged dense cache directory or JSON report file (empty=verify only)")
	fs.StringVar(&outPath, "output", "", "alias for --out")
	jsonOut := fs.Bool("json", false, "print the report as JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() == 1 && strings.TrimSpace(needlePath) == "" {
		needlePath = fs.Arg(0)
	} else if fs.NArg() != 0 {
		return fmt.Errorf("eos moe merge-needle takes at most one positional argument")
	}
	needlePath = strings.TrimSpace(needlePath)
	if needlePath == "" {
		return fmt.Errorf("--needle is required")
	}
	outPath = strings.TrimSpace(outPath)
	class, _, detectErr := detectMoEClass(ctx, cf)
	if err := rejectRecurrentMoE(class, detectErr, "merge-needle"); err != nil {
		return err
	}
	needle, err := eos.LoadMoENeedleV3(needlePath)
	if err != nil {
		inspected, ierr := eos.InspectMoENeedleV3(needlePath)
		if ierr != nil {
			return err
		}
		needle = inspected
	}
	source, err := openMoECheckpoint(ctx, cf)
	if err != nil {
		return err
	}
	cfg := loopedMoEConfigFromSource(source)
	info := moeNeedleInfoReport(needle, needlePath)
	prefix := source.TensorPrefix()
	issues := []string{}
	verified := 0
	shapeMatched := 0
	mergedByName := map[string]moeMergedDenseEntry{}
	mergedTargets := []string{}
	verifiedTargets := []string{}
	seenMergedTarget := map[string]bool{}
	seenVerifiedTarget := map[string]bool{}
	for _, proj := range needle.Weights.Projections {
		projIssues := moeNeedleProjIssues(cfg, proj)
		entry, merged, matched, seen := moeTryMergeNeedleProj(source, prefix, proj, mergedByName)
		if matched {
			shapeMatched++
		}
		if merged {
			mergedByName[entry.Name] = entry
			if tgt := string(proj.Target); tgt != "" && !seenMergedTarget[tgt] {
				seenMergedTarget[tgt] = true
				mergedTargets = append(mergedTargets, tgt)
			}
		}
		if seen && !matched {
			projIssues = append(projIssues, fmt.Sprintf("projection %s layer %d dims %dx%d match no dense tensor", string(proj.Target), proj.Layer, proj.OutDim, proj.InDim))
		}
		if len(projIssues) > 0 {
			issues = append(issues, projIssues...)
		} else {
			verified++
			if tgt := string(proj.Target); tgt != "" && !seenVerifiedTarget[tgt] {
				seenVerifiedTarget[tgt] = true
				verifiedTargets = append(verifiedTargets, tgt)
			}
		}
	}
	compatible := len(issues) == 0
	computedHash := eos.ComputeLoopedGeometryHash(cfg)
	needleHash := needle.Spec.GeometryHash
	if needleHash == "" {
		needleHash = needle.Spec.BaseGeometryHash
	}
	hashMatches := needleHash == "" || needleHash == computedHash
	mergedCount := len(mergedByName)
	report := map[string]any{
		"dir": source.Dir, "model": source.Model, "revision": source.Revision,
		"needle": needlePath, "path": needlePath,
		"needle_id": info["id"], "id": info["id"],
		"out": outPath, "output": outPath, "output_path": outPath,
		"compatible": compatible, "verified": compatible,
		"verified_projections":        verified,
		"projection_count":            len(needle.Weights.Projections),
		"num_projections":             len(needle.Weights.Projections),
		"projections":                 len(needle.Weights.Projections),
		"incompatible_projections":    issues,
		"issues":                      issues,
		"merged":                      mergedCount > 0,
		"merged_projections":          mergedCount,
		"merged_cache_entries":        mergedCount,
		"merged_entries":              mergedCount,
		"merged_targets":              mergedTargets,
		"merged_target_names":         mergedTargets,
		"verified_targets":            verifiedTargets,
		"tensor_verified_projections": shapeMatched,
		"dense_cache":                 source.HasDenseQ4Cache(),
		"has_dense_cache":             source.HasDenseQ4Cache(),
		"geometry_hash":               needleHash,
		"needle_geometry_hash":        needleHash,
		"computed_geometry_hash":      computedHash,
		"geometry_hash_matches":       hashMatches,
		"geometry_match":              hashMatches,
		"hidden_size":                 cfg.HiddenSize,
		"vocab_size":                  cfg.VocabSize,
		"num_layers":                  moeLayerCount(cfg),
		"layers":                      moeLayerCount(cfg),
		"sha256":                      info["sha256"],
		"payload_sha256":              info["payload_sha256"],
		"targets":                     info["targets"],
		"rank":                        info["rank"],
		"quant_format":                info["quant_format"],
		"needle_info":                 info,
	}
	if outPath != "" {
		if strings.HasSuffix(strings.ToLower(outPath), ".json") {
			if err := writeMoEJSONFile(outPath, report); err != nil {
				return err
			}
		} else {
			entries := make([]moeMergedDenseEntry, 0, len(mergedByName))
			for _, entry := range mergedByName {
				entries = append(entries, entry)
			}
			if err := writeMoEMergedDenseCache(outPath, entries); err != nil {
				return err
			}
			_ = writeMoEJSONFile(filepath.Join(outPath, "merge-report.json"), report)
		}
	}
	if *jsonOut {
		if err := writeMoEJSON(report); err != nil {
			return err
		}
	} else {
		fmt.Fprintf(os.Stdout, "compatible: %v\n", compatible)
		fmt.Fprintf(os.Stdout, "merged_projections: %d\n", mergedCount)
		fmt.Fprintf(os.Stdout, "merged_cache_entries: %d\n", mergedCount)
		fmt.Fprintf(os.Stdout, "verified_projections: %d\n", verified)
		fmt.Fprintf(os.Stdout, "projection_count: %d\n", len(needle.Weights.Projections))
		fmt.Fprintf(os.Stdout, "needle: %s\n", needlePath)
		fmt.Fprintf(os.Stdout, "dir: %s\n", source.Dir)
		fmt.Fprintf(os.Stdout, "out: %s\n", outPath)
		fmt.Fprintf(os.Stdout, "geometry_hash: %v\n", needleHash)
		fmt.Fprintf(os.Stdout, "computed_geometry_hash: %v\n", computedHash)
		fmt.Fprintf(os.Stdout, "geometry_hash_matches: %v\n", hashMatches)
		fmt.Fprintf(os.Stdout, "sha256: %v\n", info["sha256"])
	}
	if !compatible {
		return fmt.Errorf("needle is incompatible with checkpoint: %s", strings.Join(issues, "; "))
	}
	return nil
}

// Benchmarks prepared checkpoint generation paths.
func runMoEBench(ctx context.Context, args []string) error {
	started := time.Now()
	fs := flag.NewFlagSet("moe bench", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	cf := addMoECheckpointFlags(fs)
	backendFlag := fs.String("backend", "auto", "expert backend: auto|cuda|metal|vulkan|cpu")
	deviceFlag := fs.Int("device", 0, "CUDA device ordinal")
	expertFormatFlag := fs.String("expert-format", "tq3", "routed expert packing: tq3|q4")
	kvFormatFlag := fs.String("kv-format", "fp32", "KV cache format: fp32|q8|q4")
	denseFormatFlag := fs.String("dense-format", "q4", "dense matrix format: q4|f32")
	needleFlag := fs.String("needle", "", "optional .eosn v3 needle adapter path")
	speculativeFlag := fs.String("speculative", "off", "speculative decoding: off|prompt|loop|auto")
	normBytesFlag := fs.Int("tq3-norm-bytes", 1, "TQ3 norm width: 0=auto, 1=one-byte log8, 4=four-byte")
	uvaFlag := fs.String("uva-layers", "", "CUDA pinned-host UVA spill: empty=none, auto, or trailing layer count")
	promptFlag := fs.String("prompt", "", "text prompt for benchmark generation")
	tokensFlag := fs.String("tokens", "", "comma-separated prompt token ids (takes precedence over --prompt)")
	maxTokensFlag := fs.Int("max-tokens", 32, "maximum tokens to generate per run")
	runsFlag := fs.Int("runs", 3, "benchmark repetitions")
	jsonOut := fs.Bool("json", false, "print the report as JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("eos moe bench takes no positional arguments")
	}
	requested := strings.ToLower(strings.TrimSpace(*backendFlag))
	if err := validateMoEBackendFlag(requested); err != nil {
		return err
	}
	if *maxTokensFlag < 1 {
		return fmt.Errorf("invalid --max-tokens %d: want at least 1", *maxTokensFlag)
	}
	if *runsFlag < 1 {
		return fmt.Errorf("invalid --runs %d: want at least 1", *runsFlag)
	}
	if *deviceFlag < 0 {
		return fmt.Errorf("invalid --device %d", *deviceFlag)
	}
	normBytes := *normBytesFlag
	if normBytes != 0 && normBytes != 1 && normBytes != 4 {
		return fmt.Errorf("invalid --tq3-norm-bytes %d: want 0 (auto), 1, or 4", normBytes)
	}
	packing, err := parseMoEExpertFormat(*expertFormatFlag)
	if err != nil {
		return err
	}
	denseFmt, err := eos.ParseWeightQuantFormat(*denseFormatFlag)
	if err != nil {
		return err
	}
	uvaLayers, err := parseMoEUVA(*uvaFlag)
	if err != nil {
		return err
	}
	kvFmt, err := parseMoEKVFormat(*kvFormatFlag)
	if err != nil {
		return fmt.Errorf("invalid --kv-format: %w", err)
	}
	specCfg, _, err := parseMoESpeculative(*speculativeFlag)
	if err != nil {
		return fmt.Errorf("invalid --speculative: %w", err)
	}
	class, _, detectErr := detectMoEClass(ctx, cf)
	if err := rejectRecurrentMoE(class, detectErr, "bench"); err != nil {
		return err
	}
	inferenceClass := eos.InferenceClassLoopedHybridMoE
	if detectErr == nil && class != "" {
		inferenceClass = class
	}
	source, err := openMoECheckpoint(ctx, cf)
	if err != nil {
		return err
	}
	tok, _ := loadMoETokenizer(source)
	benchCfg := loopedMoEConfigFromSource(source)
	vocab := benchCfg.UnpaddedVocabSize
	if vocab <= 0 {
		vocab = benchCfg.VocabSize
	}
	var promptIDs []int
	if strings.TrimSpace(*tokensFlag) != "" {
		ids, terr := parseMoETokens(*tokensFlag, vocab)
		if terr != nil {
			return terr
		}
		promptIDs = ids
	} else if strings.TrimSpace(*promptFlag) != "" {
		if tok == nil {
			return fmt.Errorf("load tokenizer for --prompt: tokenizer unavailable")
		}
		for _, id := range tok.Encode(*promptFlag) {
			if int(id) >= 0 && int(id) < vocab {
				promptIDs = append(promptIDs, int(id))
			}
		}
	} else if tok != nil {
		for _, id := range tok.Encode("hello") {
			if int(id) >= 0 && int(id) < vocab {
				promptIDs = append(promptIDs, int(id))
			}
		}
	}
	if len(promptIDs) == 0 {
		for _, id := range []int{1, 2, 3} {
			if id < vocab {
				promptIDs = append(promptIDs, id)
			}
		}
	}
	if len(promptIDs) == 0 && vocab > 0 {
		promptIDs = []int{0}
	}
	if len(promptIDs) == 0 {
		return fmt.Errorf("prompt produced no tokens")
	}
	model, opened, cfg, err := openMoEDecoderPrepared(ctx, source, requested, *deviceFlag, packing, denseFmt, kvFmt, normBytes, uvaLayers, moeRequestContext(len(promptIDs), *maxTokensFlag), false)
	if err != nil {
		return err
	}
	if opened.Close != nil {
		defer opened.Close()
	}
	if err := attachMoENeedle(model, *needleFlag); err != nil {
		return err
	}
	coldLoadSeconds := time.Since(started).Seconds()
	coldLoadMS := moeMillis(time.Since(started))
	fmt.Fprintf(os.Stderr, "loaded %s experts on %s\n", packing, opened.ActiveBackend)
	warmLoadSeconds := coldLoadSeconds
	warmLoadMS := coldLoadMS
	warmLoadErr := ""
	if *runsFlag > 1 {
		warmStart := time.Now()
		if warmSource, werr := openMoECheckpoint(ctx, cf); werr != nil {
			warmLoadErr = werr.Error()
		} else {
			_ = loopedMoEConfigFromSource(warmSource)
			warmElapsed := time.Since(warmStart)
			warmLoadSeconds = warmElapsed.Seconds()
			warmLoadMS = moeMillis(warmElapsed)
		}
	}

	runsRep := make([]map[string]any, 0, *runsFlag)
	var totalPrefillTime, totalDecodeTime time.Duration
	var totalPrefillTokens, totalGenerated int
	var specTotals eos.LoopedSpeculativeStats
	var totalPrefillMS, totalDecodeMS float64
	for run := 0; run < *runsFlag; run++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		result, err := generateMoETimed(ctx, model, cfg, promptIDs, *maxTokensFlag, specCfg)
		if err != nil {
			return err
		}
		generated, runSpec := result.tokens, result.stats
		specTotals.Drafted += runSpec.Drafted
		specTotals.Accepted += runSpec.Accepted
		specTotals.Rollbacks += runSpec.Rollbacks
		specTotals.LoopDraftSteps += runSpec.LoopDraftSteps
		prefillElapsed, decodeElapsed := result.prefill, result.decode
		prefillMS := moeMillis(prefillElapsed)
		var prefillTokS float64
		if prefillElapsed > 0 {
			prefillTokS = float64(len(promptIDs)) / prefillElapsed.Seconds()
		}
		decodeMS := moeMillis(decodeElapsed)
		var decodeTokS float64
		if decodeElapsed.Seconds() > 0 {
			decodeTokS = float64(max(0, len(generated)-1)) / decodeElapsed.Seconds()
		}
		var runAcceptance float64
		if runSpec.Drafted > 0 {
			runAcceptance = float64(runSpec.Accepted) / float64(runSpec.Drafted)
		}
		totalPrefillTime += prefillElapsed
		totalDecodeTime += decodeElapsed
		totalPrefillTokens += len(promptIDs)
		totalGenerated += len(generated)
		totalPrefillMS += prefillMS
		totalDecodeMS += decodeMS
		runLoadMS := warmLoadMS
		if run == 0 {
			runLoadMS = coldLoadMS
		}
		runsRep = append(runsRep, map[string]any{
			"run": run, "index": run, "cold": run == 0, "load_ms": runLoadMS,
			"prefill_ms": prefillMS, "prefill_tok_s": prefillTokS,
			"decode_ms": decodeMS, "decode_tok_s": decodeTokS,
			"generated_tokens": len(generated), "generated_token_ids": generated,
			"prompt_tokens":               len(promptIDs),
			"speculative_acceptance_rate": runAcceptance,
		})
	}
	var prefillTokS, decodeTokS float64
	if totalPrefillTime.Seconds() > 0 {
		prefillTokS = float64(totalPrefillTokens) / totalPrefillTime.Seconds()
	}
	if totalDecodeTime.Seconds() > 0 {
		decodeTokS = float64(max(0, totalGenerated-*runsFlag)) / totalDecodeTime.Seconds()
	}
	var acceptance float64
	if specTotals.Drafted > 0 {
		acceptance = float64(specTotals.Accepted) / float64(specTotals.Drafted)
	}
	avgPrefillMS := totalPrefillMS / float64(*runsFlag)
	avgDecodeMS := totalDecodeMS / float64(*runsFlag)
	heap := moeHeapReport()
	var vramBytes int64
	report := map[string]any{
		"dir": source.Dir, "model": source.Model, "revision": source.Revision,
		"inference_class": inferenceClass,
		"backend":         opened.ActiveBackend, "requested_backend": requested,
		"device":        *deviceFlag,
		"expert_format": string(packing), "dense_format": string(denseFmt), "kv_format": string(kvFmt),
		"speculative":   strings.ToLower(strings.TrimSpace(*speculativeFlag)),
		"expert_bytes":  opened.ExpertBytes,
		"prompt_tokens": len(promptIDs), "prompt_token_ids": promptIDs,
		"max_tokens": *maxTokensFlag,
		"runs":       *runsFlag, "num_runs": *runsFlag, "iterations": *runsFlag,
		"per_run": runsRep, "run_details": runsRep,
		"cold_load_seconds": coldLoadSeconds, "cold_load_s": coldLoadSeconds,
		"load_seconds": coldLoadSeconds, "load_ms": coldLoadMS, "cold_load_ms": coldLoadMS,
		"warm_load_seconds": warmLoadSeconds, "warm_load_ms": warmLoadMS,
		"cached_load_seconds": warmLoadSeconds, "cached_load_ms": warmLoadMS,
		"warm_cached_load_seconds": warmLoadSeconds, "warm_cached_load_ms": warmLoadMS,
		"second_load_ms": warmLoadMS,
		"loads_ms":       []float64{coldLoadMS, warmLoadMS},
		"loads": []map[string]any{
			{"kind": "cold", "cold": true, "run": 0, "load_ms": coldLoadMS, "load_seconds": coldLoadSeconds},
			{"kind": "warm", "cold": false, "run": 1, "load_ms": warmLoadMS, "load_seconds": warmLoadSeconds},
		},
		"warm_prefill_tok_s": prefillTokS, "prefill_tok_s": prefillTokS,
		"prefill_tokens_per_sec": prefillTokS, "warm_prefill_tokens_per_sec": prefillTokS,
		"prefill_ms": avgPrefillMS, "mean_prefill_ms": avgPrefillMS,
		"decode_tok_s": decodeTokS, "decode_tokens_per_sec": decodeTokS,
		"decode_ms": avgDecodeMS, "mean_decode_ms": avgDecodeMS,
		"generated_tokens":            totalGenerated,
		"speculative_acceptance_rate": acceptance, "acceptance_rate": acceptance, "spec_acceptance_rate": acceptance,
		"speculative_stats": map[string]any{
			"drafted": specTotals.Drafted, "accepted": specTotals.Accepted,
			"rollbacks": specTotals.Rollbacks, "loop_draft_steps": specTotals.LoopDraftSteps,
		},
		"heap":             heap,
		"heap_alloc_bytes": heap["heap_alloc_bytes"], "heap_sys_bytes": heap["heap_sys_bytes"],
		"heap_idle_bytes": heap["heap_idle_bytes"], "heap_inuse_bytes": heap["heap_inuse_bytes"],
		"sys_bytes": heap["sys_bytes"], "total_alloc_bytes": heap["total_alloc_bytes"],
		"vram_bytes": vramBytes,
	}
	if warmLoadErr != "" {
		report["warm_load_error"] = warmLoadErr
	}
	if strings.TrimSpace(*needleFlag) != "" {
		report["needle"] = strings.TrimSpace(*needleFlag)
	}
	if opened.gpu != nil {
		stats := opened.gpu.Stats()
		vramBytes = int64(stats.TotalDeviceBufferBytes)
		report["vram_bytes"] = vramBytes
		report["uva_layers"] = uvaLayers
		report["vram_stats"] = map[string]any{
			"device": stats.Device, "device_name": stats.Device,
			"resident_expert_bytes":     stats.ResidentExpertBytes,
			"resident_vocab_head_bytes": stats.ResidentVocabHeadBytes,
			"resident_looped_kv_bytes":  stats.ResidentLoopedKVBytes,
			"total_device_buffer_bytes": stats.TotalDeviceBufferBytes,
			"stats":                     stats,
		}
	}
	if *jsonOut {
		return writeMoEJSON(report)
	}
	fmt.Fprintf(os.Stdout, "backend: %s\n", opened.ActiveBackend)
	fmt.Fprintf(os.Stdout, "cold_load_seconds: %v\n", coldLoadSeconds)
	fmt.Fprintf(os.Stdout, "cold_load_ms: %v\n", coldLoadMS)
	fmt.Fprintf(os.Stdout, "warm_load_seconds: %v\n", warmLoadSeconds)
	fmt.Fprintf(os.Stdout, "warm_load_ms: %v\n", warmLoadMS)
	fmt.Fprintf(os.Stdout, "warm_prefill_tok_s: %v\n", prefillTokS)
	fmt.Fprintf(os.Stdout, "prefill_tok_s: %v\n", prefillTokS)
	fmt.Fprintf(os.Stdout, "prefill_ms: %v\n", avgPrefillMS)
	fmt.Fprintf(os.Stdout, "decode_tok_s: %v\n", decodeTokS)
	fmt.Fprintf(os.Stdout, "decode_tokens_per_sec: %v\n", decodeTokS)
	fmt.Fprintf(os.Stdout, "decode_ms: %v\n", avgDecodeMS)
	fmt.Fprintf(os.Stdout, "speculative_acceptance_rate: %v\n", acceptance)
	fmt.Fprintf(os.Stdout, "acceptance_rate: %v\n", acceptance)
	fmt.Fprintf(os.Stdout, "heap_alloc_bytes: %v\n", heap["heap_alloc_bytes"])
	fmt.Fprintf(os.Stdout, "heap_sys_bytes: %v\n", heap["heap_sys_bytes"])
	fmt.Fprintf(os.Stdout, "expert_bytes: %d\n", opened.ExpertBytes)
	fmt.Fprintf(os.Stdout, "vram_bytes: %v\n", vramBytes)
	fmt.Fprintf(os.Stdout, "runs: %d\n", *runsFlag)
	return nil
}

// Opens decoder preparing experts when needed.
func openMoEDecoderPrepared(ctx context.Context, source *moecheckpoint.Source, backendName string, device int, packing backend.ExpertPacking, denseFmt eos.WeightQuantFormat, kvFmt eos.LoopedKVFormat, normBytes, uvaLayers, maxContext int, hostOnly bool) (*eos.LoopedMoEDecoder, openedMoEDevice, eos.LoopedMoEConfig, error) {
	model, opened, cfg, err := openLoopedMoEDecoderFromSource(ctx, source, backendName, device, packing, denseFmt, kvFmt, normBytes, uvaLayers, maxContext, hostOnly)
	if err == nil {
		return model, opened, cfg, nil
	}
	if perr := source.Prepare(moecheckpoint.PrepareOptions{ExpertFormats: []backend.ExpertPacking{packing}}); perr != nil {
		return nil, openedMoEDevice{}, cfg, fmt.Errorf("%w (prepare experts: %v)", err, perr)
	}
	return openLoopedMoEDecoderFromSource(ctx, source, backendName, device, packing, denseFmt, kvFmt, normBytes, uvaLayers, maxContext, hostOnly)
}

// Normalizes needle quantization flag.
func normalizeMoEQuantFlag(value string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(value)) {
	case "", "bf16":
		return "bf16", nil
	case "q4":
		return "q4", nil
	case "f32", "fp32":
		return "f32", nil
	default:
		return "", fmt.Errorf("invalid quant format %q: want bf16 or q4", value)
	}
}

// Validates requested backend flag.
func validateMoEBackendFlag(requested string) error {
	switch strings.ToLower(strings.TrimSpace(requested)) {
	case "", "auto", "cuda", "metal", "vulkan", "cpu":
	default:
		return fmt.Errorf("invalid --backend %q: want auto, cuda, metal, vulkan, or cpu", requested)
	}
	_, err := resolveMoEBackend(requested, false, runtime.GOOS, nil)
	return err
}

// Rejects recurrent checkpoint for command.
func rejectRecurrentMoE(class eos.InferenceClass, detectErr error, cmd string) error {
	if detectErr == nil && class == eos.InferenceClassRecurrentSparseMoE {
		return fmt.Errorf("eos moe %s does not support %s checkpoints; use eos recurrent-moe commands", cmd, class)
	}
	return nil
}

// Parses LoRA target alias list.
func parseMoELoRATargets(value string) ([]backend.MoENeedleTarget, error) {
	var out []backend.MoENeedleTarget
	seen := map[backend.MoENeedleTarget]bool{}
	for _, part := range strings.FieldsFunc(value, func(r rune) bool { return r == ',' || r == ' ' || r == '\t' || r == ';' }) {
		raw := strings.TrimSpace(part)
		if raw == "" {
			continue
		}
		key := strings.ReplaceAll(strings.ToLower(raw), "-", "_")
		if key == "all" {
			for _, tgt := range []backend.MoENeedleTarget{backend.MoETargetAttnQ, backend.MoETargetAttnK, backend.MoETargetAttnV, backend.MoETargetAttnGate, backend.MoETargetAttnOut, backend.MoETargetMLPParallel, backend.MoETargetRouter, backend.MoETargetRouterBias, backend.MoETargetCtrlAttn, backend.MoETargetCtrlK, backend.MoETargetCtrlV, backend.MoETargetCtrlMLP, backend.MoETargetVocabHead} {
				if !seen[tgt] {
					seen[tgt] = true
					out = append(out, tgt)
				}
			}
			continue
		}
		if key == "m1" || key == "m2" {
			preset := []backend.MoENeedleTarget{backend.MoETargetAttnQ, backend.MoETargetAttnK, backend.MoETargetAttnV, backend.MoETargetAttnOut, backend.MoETargetMLPParallel}
			if key == "m2" {
				preset = append(preset, backend.MoETargetCtrlAttn, backend.MoETargetCtrlK, backend.MoETargetCtrlV, backend.MoETargetCtrlMLP)
			}
			for _, tgt := range preset {
				if !seen[tgt] {
					seen[tgt] = true
					out = append(out, tgt)
				}
			}
			continue
		}
		var tgt backend.MoENeedleTarget
		switch key {
		case "wo", "o", "attn_out", "attn_o", "o_proj", "out_proj", "wo_ud", "out":
			tgt = backend.MoETargetAttnOut
		case "q", "wq", "attn_q", "wq_du", "q_proj":
			tgt = backend.MoETargetAttnQ
		case "k", "wk", "attn_k", "wk_dv", "k_proj":
			tgt = backend.MoETargetAttnK
		case "v", "wv", "attn_v", "wv_dv", "v_proj":
			tgt = backend.MoETargetAttnV
		case "gate", "attn_gate", "gate_attn":
			tgt = backend.MoETargetAttnGate
		case "mlp_parallel", "parallel", "mlp", "w13", "gate_up":
			tgt = backend.MoETargetMLPParallel
		case "router":
			tgt = backend.MoETargetRouter
		case "router_bias", "bias":
			tgt = backend.MoETargetRouterBias
		case "ctrl_attn", "controllers_attn", "ctrl_attention":
			tgt = backend.MoETargetCtrlAttn
		case "ctrl_k", "controllers_k":
			tgt = backend.MoETargetCtrlK
		case "ctrl_v", "controllers_v":
			tgt = backend.MoETargetCtrlV
		case "ctrl_mlp", "controllers_mlp":
			tgt = backend.MoETargetCtrlMLP
		case "vocab_head", "vocabhead", "lm_head", "unembed", "head", "vocab":
			tgt = backend.MoETargetVocabHead
		default:
			cand := backend.MoENeedleTarget(key)
			if backend.ValidMoENeedleTarget(cand) {
				tgt = cand
			} else if backend.ValidMoENeedleTarget(backend.MoENeedleTarget(raw)) {
				tgt = backend.MoENeedleTarget(raw)
			} else {
				return nil, fmt.Errorf("invalid --targets entry %q", part)
			}
		}
		if !seen[tgt] {
			seen[tgt] = true
			out = append(out, tgt)
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("--targets must name at least one target")
	}
	return out, nil
}

// Parses train layer list.
func parseMoETrainLayers(value string) ([]int, error) {
	var out []int
	seen := map[int]bool{}
	for _, part := range strings.FieldsFunc(value, func(r rune) bool { return r == ',' || r == ' ' || r == '\t' || r == ';' }) {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		if strings.EqualFold(part, "all") {
			return nil, nil
		}
		if i := strings.Index(part, "-"); i > 0 {
			lo, err1 := strconv.Atoi(part[:i])
			hi, err2 := strconv.Atoi(part[i+1:])
			if err1 != nil || err2 != nil || hi < lo {
				return nil, fmt.Errorf("invalid --layers entry %q", part)
			}
			for n := lo; n <= hi; n++ {
				if !seen[n] {
					seen[n] = true
					out = append(out, n)
				}
			}
			continue
		}
		n, err := strconv.Atoi(part)
		if err != nil {
			return nil, fmt.Errorf("invalid --layers entry %q: %w", part, err)
		}
		if n < 0 {
			return nil, fmt.Errorf("invalid --layers entry %d: want non-negative", n)
		}
		if !seen[n] {
			seen[n] = true
			out = append(out, n)
		}
	}
	return out, nil
}

// Converts needle to requested quantization.
func moeConvertNeedleQuant(needle *eos.MoENeedleV3, quant string) (*eos.MoENeedleV3, error) {
	if needle == nil {
		return nil, fmt.Errorf("nil needle")
	}
	switch quant {
	case "q4":
		return eos.QuantizeMoENeedleToQ4(needle)
	case "bf16":
		needle.Spec.QuantFormat = "bf16"
		for i := range needle.Weights.Projections {
			if needle.Weights.Projections[i].Rank <= 0 && len(needle.Weights.Projections[i].BiasDelta) > 0 {
				continue
			}
			needle.Weights.Projections[i].DType = "bf16"
		}
		return needle, nil
	case "f32":
		needle.Spec.QuantFormat = "f32"
		for i := range needle.Weights.Projections {
			if needle.Weights.Projections[i].Rank <= 0 && len(needle.Weights.Projections[i].BiasDelta) > 0 {
				continue
			}
			needle.Weights.Projections[i].DType = "f32"
		}
		return needle, nil
	default:
		return nil, fmt.Errorf("unsupported quant format %q", quant)
	}
}

// Returns needle target names.
func moeNeedleTargetNames(needle *eos.MoENeedleV3) []string {
	if needle == nil {
		return []string{}
	}
	if len(needle.Spec.Targets) > 0 {
		return append([]string(nil), needle.Spec.Targets...)
	}
	seen := map[string]bool{}
	var out []string
	for _, proj := range needle.Weights.Projections {
		name := string(proj.Target)
		if name != "" && !seen[name] {
			seen[name] = true
			out = append(out, name)
		}
	}
	if out == nil {
		out = []string{}
	}
	return out
}

// Builds needle inspection report map.
func moeNeedleInfoReport(needle *eos.MoENeedleV3, path string) map[string]any {
	if needle == nil {
		return map[string]any{"needle": path, "path": path, "file": path}
	}
	spec := needle.Spec
	sha := needle.PayloadSHA256
	if sha == "" {
		sha = needle.Weights.Digest
	}
	id := spec.ID
	if id == "" {
		id = needle.Weights.AdapterID
	}
	rank := spec.Rank
	if rank == 0 {
		for _, proj := range needle.Weights.Projections {
			if proj.Rank > 0 {
				rank = proj.Rank
				break
			}
		}
	}
	alpha := spec.Alpha
	if alpha == 0 {
		alpha = spec.NeedleSpec.Alpha
	}
	projections := make([]map[string]any, 0, len(needle.Weights.Projections))
	for _, proj := range needle.Weights.Projections {
		projections = append(projections, map[string]any{
			"layer": proj.Layer, "target": string(proj.Target),
			"in_dim": proj.InDim, "out_dim": proj.OutDim,
			"rank": proj.Rank, "scale": proj.Scale, "dtype": proj.DType,
		})
	}
	return map[string]any{
		"needle": path, "path": path, "file": path,
		"id": id, "adapter_id": id, "name": spec.Name,
		"description":    spec.Description,
		"format_version": spec.FormatVersion, "version": spec.FormatVersion,
		"inference_class": string(spec.InferenceClass),
		"base_model":      spec.BaseModel,
		"geometry_hash":   spec.GeometryHash, "base_geometry_hash": spec.BaseGeometryHash,
		"operator_abi": spec.OperatorABI,
		"quant_format": spec.QuantFormat, "quantization": spec.QuantFormat,
		"rank":    rank,
		"alpha":   alpha,
		"targets": moeNeedleTargetNames(needle),
		"sha256":  sha, "payload_sha256": sha, "digest": sha, "sha": sha,
		"projection_count": len(projections), "num_projections": len(projections),
		"projections": projections,
	}
}

// Prints needle inspection lines.
func printMoENeedleInfo(report map[string]any) {
	fmt.Fprintf(os.Stdout, "needle: %v\n", report["needle"])
	fmt.Fprintf(os.Stdout, "id: %v\n", report["id"])
	fmt.Fprintf(os.Stdout, "name: %v\n", report["name"])
	fmt.Fprintf(os.Stdout, "base_model: %v\n", report["base_model"])
	fmt.Fprintf(os.Stdout, "targets: %v\n", report["targets"])
	fmt.Fprintf(os.Stdout, "rank: %v\n", report["rank"])
	fmt.Fprintf(os.Stdout, "alpha: %v\n", report["alpha"])
	fmt.Fprintf(os.Stdout, "quant_format: %v\n", report["quant_format"])
	fmt.Fprintf(os.Stdout, "geometry_hash: %v\n", report["geometry_hash"])
	fmt.Fprintf(os.Stdout, "sha256: %v\n", report["sha256"])
	fmt.Fprintf(os.Stdout, "payload_sha256: %v\n", report["payload_sha256"])
	fmt.Fprintf(os.Stdout, "format_version: %v\n", report["format_version"])
	fmt.Fprintf(os.Stdout, "projection_count: %v\n", report["projection_count"])
}

// Returns heap telemetry map.
func moeHeapReport() map[string]any {
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	return map[string]any{
		"heap_alloc_bytes":    ms.HeapAlloc,
		"heap_sys_bytes":      ms.HeapSys,
		"heap_idle_bytes":     ms.HeapIdle,
		"heap_inuse_bytes":    ms.HeapInuse,
		"heap_released_bytes": ms.HeapReleased,
		"sys_bytes":           ms.Sys,
		"total_alloc_bytes":   ms.TotalAlloc,
		"next_gc_bytes":       ms.NextGC,
		"num_gc":              ms.NumGC,
		"gccpu_fraction":      ms.GCCPUFraction,
	}
}

// Writes indented JSON file.
func writeMoEJSONFile(path string, v any) error {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	return os.WriteFile(path, data, 0o644)
}

// Holds one merged dense entry.
type moeMergedDenseEntry struct {
	Name   string
	Rows   int
	Cols   int
	Q4     []byte
	Scales []float32
}

// Returns projection compatibility issues.
func moeNeedleProjIssues(cfg eos.LoopedMoEConfig, proj backend.MoELoRAProjection) []string {
	issues := []string{}
	hidden := cfg.HiddenSize
	vocab := cfg.VocabSize
	layers := moeLayerCount(cfg)
	if proj.Layer < 0 && proj.Target != backend.MoETargetVocabHead {
		issues = append(issues, fmt.Sprintf("projection %s layer %d is negative", string(proj.Target), proj.Layer))
	}
	if layers > 0 && proj.Layer >= layers {
		issues = append(issues, fmt.Sprintf("projection %s layer %d out of range [0,%d)", string(proj.Target), proj.Layer, layers))
	}
	if proj.Rank <= 0 {
		if len(proj.BiasDelta) > 0 && proj.OutDim > 0 && len(proj.BiasDelta) != proj.OutDim {
			issues = append(issues, fmt.Sprintf("projection %s layer %d bias len %d, want %d", string(proj.Target), proj.Layer, len(proj.BiasDelta), proj.OutDim))
		}
		return issues
	}
	if proj.InDim <= 0 || proj.OutDim <= 0 {
		issues = append(issues, fmt.Sprintf("projection %s layer %d invalid dims %dx%d", string(proj.Target), proj.Layer, proj.OutDim, proj.InDim))
		return issues
	}
	switch proj.Target {
	case backend.MoETargetVocabHead:
		if hidden > 0 && proj.InDim != hidden {
			issues = append(issues, fmt.Sprintf("projection %s layer %d in_dim %d, want hidden %d", string(proj.Target), proj.Layer, proj.InDim, hidden))
		}
		if vocab > 0 && proj.OutDim != vocab {
			issues = append(issues, fmt.Sprintf("projection %s layer %d out_dim %d, want vocab %d", string(proj.Target), proj.Layer, proj.OutDim, vocab))
		}
	case backend.MoETargetAttnOut:
		if hidden > 0 && proj.OutDim != hidden {
			issues = append(issues, fmt.Sprintf("projection %s layer %d out_dim %d, want hidden %d", string(proj.Target), proj.Layer, proj.OutDim, hidden))
		}
		if hidden > 0 && proj.InDim != hidden {
			issues = append(issues, fmt.Sprintf("projection %s layer %d in_dim %d, want hidden %d", string(proj.Target), proj.Layer, proj.InDim, hidden))
		}
	case backend.MoETargetRouter:
		if hidden > 0 && proj.InDim != hidden {
			issues = append(issues, fmt.Sprintf("projection %s layer %d in_dim %d, want hidden %d", string(proj.Target), proj.Layer, proj.InDim, hidden))
		}
		if numExperts := moeExpertCount(cfg); numExperts > 0 && proj.OutDim != numExperts {
			issues = append(issues, fmt.Sprintf("projection %s layer %d out_dim %d, want experts %d", string(proj.Target), proj.Layer, proj.OutDim, numExperts))
		}
	default:
		if hidden > 0 && proj.InDim != hidden {
			issues = append(issues, fmt.Sprintf("projection %s layer %d in_dim %d, want hidden %d", string(proj.Target), proj.Layer, proj.InDim, hidden))
		}
	}
	return issues
}

// Returns dense tensor candidate names.
func moeNeedleTensorCandidates(prefix string, proj backend.MoELoRAProjection) []string {
	if proj.Target == backend.MoETargetVocabHead {
		return []string{prefix + "unembed.weight", prefix + "lm_head.weight", prefix + "embed.weight", prefix + "embed_tokens.weight"}
	}
	if proj.Layer < 0 {
		return nil
	}
	base := fmt.Sprintf("%slayers.%d.", prefix, proj.Layer)
	var suffixes []string
	switch proj.Target {
	case backend.MoETargetAttnQ:
		suffixes = []string{"attn.wq_du.weight", "attn.q_proj.weight", "self_attn.q_proj.weight", "attn.wq.weight"}
	case backend.MoETargetAttnK:
		suffixes = []string{"attn.wk_dv.weight", "attn.k_proj.weight", "self_attn.k_proj.weight", "attn.wk.weight"}
	case backend.MoETargetAttnV:
		suffixes = []string{"attn.wv_dv.weight", "attn.v_proj.weight", "self_attn.v_proj.weight", "attn.wv.weight"}
	case backend.MoETargetAttnGate:
		suffixes = []string{"attn.gate_attn.weight", "attn.gate_proj.weight", "self_attn.gate_proj.weight"}
	case backend.MoETargetAttnOut:
		suffixes = []string{"attn.wo_ud.weight", "attn.o_proj.weight", "attn.out_proj.weight", "self_attn.o_proj.weight", "attn.wo.weight"}
	case backend.MoETargetMLPParallel:
		suffixes = []string{"mlp.mlp_parallel.weight", "mlp_parallel.weight", "mlp.parallel.weight", "mlp.gate_up.weight", "mlp.w13.weight"}
	case backend.MoETargetRouter, backend.MoETargetRouterBias:
		suffixes = []string{"mlp.gate.weight", "mlp.router.weight", "router.weight", "mlp_gate.weight"}
	case backend.MoETargetCtrlAttn:
		suffixes = []string{"ctrl_attn.weight", "controllers.attn.weight", "ctrl.attn.weight"}
	case backend.MoETargetCtrlK:
		suffixes = []string{"ctrl_k.weight", "controllers.k.weight", "ctrl.k.weight"}
	case backend.MoETargetCtrlV:
		suffixes = []string{"ctrl_v.weight", "controllers.v.weight", "ctrl.v.weight"}
	case backend.MoETargetCtrlMLP:
		suffixes = []string{"ctrl_mlp.weight", "controllers.mlp.weight", "ctrl.mlp.weight"}
	default:
		suffixes = []string{"mlp.gate.weight"}
	}
	out := make([]string, 0, len(suffixes))
	for _, suffix := range suffixes {
		out = append(out, base+suffix)
	}
	return out
}

// Attempts merging one projection densely.
func moeTryMergeNeedleProj(source *moecheckpoint.Source, prefix string, proj backend.MoELoRAProjection, already map[string]moeMergedDenseEntry) (moeMergedDenseEntry, bool, bool, bool) {
	if proj.Rank <= 0 || source == nil {
		return moeMergedDenseEntry{}, false, false, false
	}
	candidates := moeNeedleTensorCandidates(prefix, proj)
	seen := false
	shapeMatched := false
	if source.HasDenseQ4Cache() {
		for _, name := range candidates {
			if _, done := already[name]; done {
				continue
			}
			q4, scales, ok, err := source.DenseQ4Matrix(name, proj.OutDim, proj.InDim)
			if err != nil || !ok {
				continue
			}
			seen = true
			shapeMatched = true
			mergedQ4, mergedScales, merr := eos.MergeMoENeedleIntoDenseQ4(q4, scales, proj.OutDim, proj.InDim, proj)
			if merr != nil {
				continue
			}
			return moeMergedDenseEntry{Name: name, Rows: proj.OutDim, Cols: proj.InDim, Q4: mergedQ4, Scales: mergedScales}, true, shapeMatched, seen
		}
	}
	for _, name := range candidates {
		if _, done := already[name]; done {
			continue
		}
		data, err := source.ReadLocal(name, nil)
		if err != nil {
			continue
		}
		seen = true
		if len(data.Shape) != 2 || int(data.Shape[0]) != proj.OutDim || int(data.Shape[1]) != proj.InDim {
			continue
		}
		shapeMatched = true
		if proj.InDim%eos.DefaultQ4GroupSize != 0 {
			continue
		}
		vals, derr := moeDecodeDenseValues(data)
		if derr != nil || len(vals) != proj.OutDim*proj.InDim {
			continue
		}
		qw, qerr := eos.QuantizeLinearWeight(proj.OutDim, proj.InDim, vals, eos.WeightFormatQ4, eos.DefaultQ4GroupSize)
		if qerr != nil || qw == nil {
			continue
		}
		mergedQ4, mergedScales, merr := eos.MergeMoENeedleIntoDenseQ4(qw.Q4, qw.Scales, proj.OutDim, proj.InDim, proj)
		if merr != nil {
			continue
		}
		return moeMergedDenseEntry{Name: name, Rows: proj.OutDim, Cols: proj.InDim, Q4: mergedQ4, Scales: mergedScales}, true, shapeMatched, seen
	}
	return moeMergedDenseEntry{}, false, shapeMatched, seen
}

// Decodes dense tensor float values.
func moeDecodeDenseValues(data eos.SafeTensorData) ([]float32, error) {
	switch strings.ToUpper(strings.TrimSpace(data.DType)) {
	case "F32", "FP32":
		if len(data.Bytes)%4 != 0 {
			return nil, fmt.Errorf("f32 tensor byte length %d invalid", len(data.Bytes))
		}
		out := make([]float32, len(data.Bytes)/4)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(data.Bytes[i*4:]))
		}
		return out, nil
	case "BF16":
		if len(data.Bytes)%2 != 0 {
			return nil, fmt.Errorf("bf16 tensor byte length %d invalid", len(data.Bytes))
		}
		out := make([]float32, len(data.Bytes)/2)
		for i := range out {
			out[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(data.Bytes[i*2:])) << 16)
		}
		return out, nil
	case "F16", "FP16":
		if len(data.Bytes)%2 != 0 {
			return nil, fmt.Errorf("f16 tensor byte length %d invalid", len(data.Bytes))
		}
		out := make([]float32, len(data.Bytes)/2)
		for i := range out {
			out[i] = moeHalfToF32(binary.LittleEndian.Uint16(data.Bytes[i*2:]))
		}
		return out, nil
	default:
		return nil, fmt.Errorf("dense tensor dtype %q unsupported for merge", data.DType)
	}
}

// Converts half float bits value.
func moeHalfToF32(h uint16) float32 {
	sign := (h >> 15) & 1
	exp := int((h >> 10) & 0x1f)
	frac := float64(h & 0x3ff)
	var f float64
	switch {
	case exp == 0:
		f = math.Ldexp(frac/1024, -14)
	case exp == 31:
		if frac == 0 {
			f = math.Inf(1)
		} else {
			f = math.NaN()
		}
	default:
		f = math.Ldexp(1+frac/1024, exp-15)
	}
	if sign == 1 {
		f = -f
	}
	return float32(f)
}

// Writes merged dense Q4 cache.
func writeMoEMergedDenseCache(outDir string, entries []moeMergedDenseEntry) error {
	sort.Slice(entries, func(i, j int) bool { return entries[i].Name < entries[j].Name })
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return err
	}
	type denseEntry struct {
		Rows       int   `json:"rows"`
		Cols       int   `json:"cols"`
		Offset     int64 `json:"offset"`
		Q4Bytes    int64 `json:"q4_bytes"`
		ScaleBytes int64 `json:"scale_bytes"`
	}
	type denseManifest struct {
		Version     int                   `json:"version"`
		QuantFormat string                `json:"quant_format"`
		GroupSize   int                   `json:"group_size"`
		Entries     map[string]denseEntry `json:"entries"`
	}
	manifest := denseManifest{
		Version:     1,
		QuantFormat: string(eos.WeightFormatQ4),
		GroupSize:   eos.DefaultQ4GroupSize,
		Entries:     map[string]denseEntry{},
	}
	var buf bytes.Buffer
	var scaleBuf [4]byte
	var offset int64
	for _, entry := range entries {
		manifest.Entries[entry.Name] = denseEntry{
			Rows: entry.Rows, Cols: entry.Cols, Offset: offset,
			Q4Bytes: int64(len(entry.Q4)), ScaleBytes: int64(len(entry.Scales)) * 4,
		}
		if _, err := buf.Write(entry.Q4); err != nil {
			return err
		}
		for _, scale := range entry.Scales {
			binary.LittleEndian.PutUint32(scaleBuf[:], math.Float32bits(scale))
			if _, err := buf.Write(scaleBuf[:]); err != nil {
				return err
			}
		}
		offset += int64(len(entry.Q4)) + int64(len(entry.Scales))*4
	}
	if err := os.WriteFile(filepath.Join(outDir, "dense-weights.q4g64"), buf.Bytes(), 0o644); err != nil {
		return err
	}
	raw, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		return err
	}
	raw = append(raw, '\n')
	return os.WriteFile(filepath.Join(outDir, "dense-cache.json"), raw, 0o644)
}
