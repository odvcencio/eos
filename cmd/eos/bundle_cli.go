package main

import (
	"flag"
	"fmt"
	"os"
	"strings"

	eosruntime "m31labs.dev/eos/runtime"
)

func runBundle(args []string) error {
	if len(args) == 0 {
		printBundleUsage()
		return nil
	}
	switch args[0] {
	case "profiles":
		return runBundleProfiles(args[1:])
	case "plan":
		return runBundlePlan(args[1:])
	case "pack":
		return runBundlePack(args[1:])
	case "inspect":
		return runBundleInspect(args[1:])
	case "verify":
		return runBundleVerify(args[1:])
	case "quantize":
		return runBundleQuantize(args[1:])
	case "bench":
		return runBundleBench(args[1:])
	case "-h", "--help", "help":
		printBundleUsage()
		return nil
	default:
		return fmt.Errorf("unknown bundle subcommand %q (want profiles, plan, pack, inspect, verify, quantize, or bench)", args[0])
	}
}

func printBundleUsage() {
	fmt.Println(`Usage: eos bundle <subcommand> [flags]

Subcommands:
  profiles  List built-in consumer & limited-resource hardware profiles
  plan      Calculate exact weight + SWA/TurboQuant KV + working-set budgets for a preset or .mll
  pack      Package a base .mll (+ optional embedder & needle pack) into an attested consumer bundle
  inspect   Display an existing bundle manifest, compression ratios, and runtime commands
  verify    Cryptographically verify every SHA-256 digest, sealed .mll, and needle geometry hash
  quantize  Re-quantize an existing sealed causal LM .mll offline (f32, q8, or q4)
  bench     Verify and run a live load + prefill + decode + KV/memory benchmark on a bundle`)
}

func runBundleProfiles(args []string) error {
	fs := flag.NewFlagSet("bundle profiles", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	jsonOut := fs.Bool("json", false, "write JSON output")
	if err := fs.Parse(args); err != nil {
		return err
	}
	profiles := eosruntime.ListHardwareProfiles()
	if *jsonOut {
		return writeJSON(os.Stdout, map[string]any{"profiles": profiles})
	}
	fmt.Printf("%-20s %8s %8s %8s %7s %-6s %-8s %s\n", "PROFILE", "RAM_MiB", "VRAM_MiB", "DISK_MiB", "CTX", "WEIGHT", "KV", "DESCRIPTION")
	for _, p := range profiles {
		kvStr := string(p.RecommendedKVMode)
		if p.RecommendedKVMode == eosruntime.KVCacheModeTurboQuant {
			kvStr = fmt.Sprintf("tq%d", p.RecommendedKVBits)
		}
		fmt.Printf("%-20s %8d %8d %8d %7d %-6s %-8s %s\n",
			p.Name, p.MaxRAMMiB, p.MaxVRAMMiB, p.MaxDiskMiB, p.DefaultContextLen,
			p.RecommendedWeightFmt, kvStr, p.Description)
	}
	return nil
}

func runBundlePlan(args []string) error {
	fs := flag.NewFlagSet("bundle plan", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	preset := fs.String("preset", "", "named backbone preset (needle-27m, needle-88m, needle-214m, needle-396m, needle-538m)")
	modelPath := fs.String("model", "", "existing sealed .mll causal LM path")
	profile := fs.String("profile", "all", "target hardware profile name or 'all'")
	quant := fs.String("quant", "", "weight format override: f32, q8, q4, or tq3 (defaults to profile or .mll format)")
	groupSize := fs.Int("group-size", 64, "quantization group size")
	contextLen := fs.Int("context-len", 0, "context length override (0 = profile default)")
	kvModeStr := fs.String("kv-mode", "", "KV cache mode override: dense or turboquant")
	kvBits := fs.Int("kv-bits", 0, "TurboQuant KV bits override: 4 or 8")
	extraMiB := fs.Int64("extra-mib", 0, "extra resident MiB budget for embedder + needle pack + escalation")
	jsonOut := fs.Bool("json", false, "write JSON output")
	if err := fs.Parse(args); err != nil {
		return err
	}

	var targetName string
	var cfg eosruntime.DecoderConfig
	wf := strings.TrimSpace(*quant)
	gs := *groupSize

	switch {
	case strings.TrimSpace(*modelPath) != "":
		info, err := eosruntime.InspectPretrainedLMPackage(*modelPath)
		if err != nil {
			return err
		}
		targetName = info.ModelName
		if targetName == "" {
			targetName = *modelPath
		}
		cfg = info.Config
		if wf == "" {
			wf = string(info.WeightFormat)
		}
		if info.GroupSize > 0 {
			gs = info.GroupSize
		}
	case strings.TrimSpace(*preset) != "":
		p, err := eosruntime.ResolveBackbonePreset(*preset)
		if err != nil {
			return err
		}
		targetName = p.Name
		cfg = p.Config
	default:
		return fmt.Errorf("usage: eos bundle plan (--preset needle-538m | --model model.mll) [--profile all|edge-cpu-512mb|laptop-cpu-2gb|gpu-8gb|gpu-16gb-frontier] [--quant q4|q8|f32|tq3] [--context-len 4096] [--kv-mode turboquant|dense] [--kv-bits 4] [--json]")
	}

	var kvMode eosruntime.KVCacheMode
	switch strings.ToLower(strings.TrimSpace(*kvModeStr)) {
	case "":
	case "dense", "f32":
		kvMode = eosruntime.KVCacheModeDense
	case "turboquant", "tq", "tq4":
		kvMode = eosruntime.KVCacheModeTurboQuant
	default:
		return fmt.Errorf("unsupported --kv-mode %q (want dense or turboquant)", *kvModeStr)
	}

	rep, err := eosruntime.PlanConsumerBundle(targetName, cfg, wf, gs, *contextLen, kvMode, *kvBits, *profile, *extraMiB*1024*1024)
	if err != nil {
		return err
	}
	if *jsonOut {
		return writeJSON(os.Stdout, rep)
	}

	fmt.Printf("Model: %s (phys=%d logical=%d layers, hidden=%d, GQA=%d/%d, swa=%d/stride=%d, geom=%s)\n",
		rep.TargetName, rep.Config.NumHiddenLayers, rep.Config.LogicalLayers(),
		rep.Config.HiddenSize, rep.Config.NumAttentionHeads, rep.Config.NumKeyValueHeads,
		rep.Config.SlidingWindowSize, rep.Config.GlobalLayerStride, rep.GeometryHash[:12])
	fmt.Printf("%-18s %-4s %9s %9s %9s %9s %8s %7s %8s\n",
		"PROFILE", "FITS", "WEIGHT_MB", "KV_MB", "WORK_MB", "BUDGET_MB", "HEADROOM", "W_COMP", "KV_COMP")
	for _, r := range rep.Rows {
		fits := "NO"
		if r.Fits {
			fits = "YES"
		}
		fmt.Printf("%-18s %-4s %9.1f %9.1f %9.1f %7d(%s) %+8.1f %6.2fx %7.1fx\n",
			r.Profile, fits, r.WeightMiB, r.KVMiB, r.WorkingMiB,
			r.BudgetMiB, strings.ToUpper(r.BudgetKind[:1]), r.HeadroomMiB,
			r.Footprint.WeightCompressionX, r.Footprint.KVCompressionX)
	}
	return nil
}

func runBundlePack(args []string) error {
	fs := flag.NewFlagSet("bundle pack", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	name := fs.String("name", "", "optional bundle name (defaults to <model>-<profile>)")
	profile := fs.String("profile", "laptop-cpu-2gb", "target consumer hardware profile")
	modelPath := fs.String("model", "", "sealed base causal LM .mll path (required)")
	embedderPath := fs.String("embedder", "", "optional sealed embedder .mll path for dense needle routing")
	needleIndex := fs.String("needle-index", "", "optional needle.idx path (bundles index + all geometry-checked .needle files)")
	outDir := fs.String("out", "", "output bundle directory path (required)")
	contextLen := fs.Int("context-len", 0, "target context length override (0 = profile default)")
	kvModeStr := fs.String("kv-mode", "", "KV cache mode override: dense or turboquant")
	kvBits := fs.Int("kv-bits", 0, "TurboQuant KV bits override: 4 or 8")
	hardlink := fs.Bool("hardlink", false, "hardlink large model files instead of copying when on same filesystem")
	allowOverBudget := fs.Bool("allow-over-budget", false, "emit bundle even if working set or disk exceeds profile budget")
	escKind := fs.String("escalation-kind", "", "optional heavyweight escalation tier kind (recurrent-moe-tq3, openai-upstream, local-mll)")
	escModel := fs.String("escalation-model", "", "optional escalation model ref or cache path")
	escEndpoint := fs.String("escalation-endpoint", "", "optional escalation OpenAI-compatible HTTP endpoint")
	escVRAM := fs.Int64("escalation-vram-mib", 0, "optional estimated escalation VRAM in MiB")
	jsonOut := fs.Bool("json", false, "write JSON manifest")
	if err := fs.Parse(args); err != nil {
		return err
	}

	if strings.TrimSpace(*modelPath) == "" || strings.TrimSpace(*outDir) == "" {
		return fmt.Errorf("usage: eos bundle pack --model <base.mll> --out <bundle_dir> [--profile edge-cpu-512mb|laptop-cpu-2gb|gpu-8gb|gpu-16gb-frontier] [--embedder emb.mll] [--needle-index needle.idx] [--context-len 4096] [--hardlink] [--allow-over-budget] [--json]")
	}

	var kvMode eosruntime.KVCacheMode
	switch strings.ToLower(strings.TrimSpace(*kvModeStr)) {
	case "":
	case "dense", "f32":
		kvMode = eosruntime.KVCacheModeDense
	case "turboquant", "tq", "tq4":
		kvMode = eosruntime.KVCacheModeTurboQuant
	default:
		return fmt.Errorf("unsupported --kv-mode %q (want dense or turboquant)", *kvModeStr)
	}

	var esc *eosruntime.BundleEscalationSpec
	if strings.TrimSpace(*escKind) != "" || strings.TrimSpace(*escEndpoint) != "" || strings.TrimSpace(*escModel) != "" {
		kind := strings.TrimSpace(*escKind)
		if kind == "" {
			kind = "openai-upstream"
		}
		esc = &eosruntime.BundleEscalationSpec{
			Kind:          kind,
			ModelRef:      strings.TrimSpace(*escModel),
			Endpoint:      strings.TrimSpace(*escEndpoint),
			EstimatedVRAM: *escVRAM,
			TriggerPolicy: "on_verifier_fail",
		}
	}

	m, err := eosruntime.PackConsumerBundle(eosruntime.PackConsumerBundleOptions{
		Name:            *name,
		ProfileName:     *profile,
		BaseModelPath:   *modelPath,
		EmbedderPath:    *embedderPath,
		NeedleIndexPath: *needleIndex,
		OutDir:          *outDir,
		ContextLen:      *contextLen,
		KVMode:          kvMode,
		KVBits:          *kvBits,
		Hardlink:        *hardlink,
		AllowOverBudget: *allowOverBudget,
		Escalation:      esc,
	})
	if err != nil {
		return err
	}
	if *jsonOut {
		return writeJSON(os.Stdout, m)
	}
	printBundleSummary(m, *outDir)
	return nil
}

func runBundleInspect(args []string) error {
	fs := flag.NewFlagSet("bundle inspect", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	bundlePath := fs.String("bundle", "", "bundle directory or eos-bundle.json path")
	jsonOut := fs.Bool("json", false, "write JSON manifest")
	if err := fs.Parse(args); err != nil {
		return err
	}
	target := strings.TrimSpace(*bundlePath)
	if target == "" && fs.NArg() > 0 {
		target = fs.Arg(0)
	}
	if target == "" {
		return fmt.Errorf("usage: eos bundle inspect <bundle_dir> [--json]")
	}
	lb, err := eosruntime.LoadConsumerBundle(target)
	if err != nil {
		return err
	}
	if *jsonOut {
		return writeJSON(os.Stdout, lb.Manifest)
	}
	printBundleSummary(lb.Manifest, lb.Dir)
	return nil
}

func runBundleVerify(args []string) error {
	fs := flag.NewFlagSet("bundle verify", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	bundlePath := fs.String("bundle", "", "bundle directory or eos-bundle.json path")
	jsonOut := fs.Bool("json", false, "write JSON report")
	if err := fs.Parse(args); err != nil {
		return err
	}
	target := strings.TrimSpace(*bundlePath)
	if target == "" && fs.NArg() > 0 {
		target = fs.Arg(0)
	}
	if target == "" {
		return fmt.Errorf("usage: eos bundle verify <bundle_dir> [--json]")
	}
	rep, err := eosruntime.VerifyConsumerBundle(target)
	if *jsonOut {
		_ = writeJSON(os.Stdout, rep)
		return err
	}
	if err != nil {
		return err
	}
	fmt.Printf("VERIFIED bundle=%s profile=%s files=%d bytes=%.2f MiB geom=%s fits=%v\n",
		rep.Name, rep.Profile, rep.VerifiedFiles, float64(rep.TotalBytes)/(1024*1024),
		rep.BaseGeometryHash[:12], rep.BudgetFits)
	return nil
}

func runBundleQuantize(args []string) error {
	fs := flag.NewFlagSet("bundle quantize", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	inPath := fs.String("in", "", "input sealed causal LM .mll path (required)")
	outPath := fs.String("out", "", "output sealed causal LM .mll path (required)")
	quant := fs.String("quant", "q4", "target weight quantization format: q4, q8, or f32")
	groupSize := fs.Int("group-size", 64, "quantization group size (e.g., 32, 64, 128)")
	modelName := fs.String("name", "", "optional model name override")
	jsonOut := fs.Bool("json", false, "write JSON report")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if strings.TrimSpace(*inPath) == "" || strings.TrimSpace(*outPath) == "" {
		return fmt.Errorf("usage: eos bundle quantize --in <src.mll> --out <dst.mll> --quant q4|q8|f32 [--group-size 64] [--json]")
	}
	wf, err := eosruntime.ParseWeightQuantFormat(*quant)
	if err != nil {
		return err
	}
	rep, err := eosruntime.RequantizePretrainedLM(eosruntime.RequantizePretrainedLMOptions{
		InPath:       *inPath,
		OutPath:      *outPath,
		ModelName:    *modelName,
		WeightFormat: wf,
		GroupSize:    *groupSize,
	})
	if err != nil {
		return err
	}
	if *jsonOut {
		return writeJSON(os.Stdout, rep)
	}
	fmt.Printf("REQUANTIZED %s -> %s (%s -> %s, group=%d)\n",
		rep.InPath, rep.OutPath, rep.SourceFormat, rep.TargetFormat, rep.TargetGroupSize)
	fmt.Printf("Size:     %.2f MiB -> %.2f MiB (%.2fx)\n",
		float64(rep.SourceBytes)/(1024*1024), float64(rep.OutputBytes)/(1024*1024), rep.CompressionRatio)
	fmt.Printf("Model:    %s (layers=%d/%d, qk_norm=%v, softcap=%.1f, swa=%d, geom=%s)\n",
		rep.ModelName, rep.Config.NumHiddenLayers, rep.Config.LogicalLayers(),
		rep.Config.UseQKNorm, rep.Config.FinalLogitSoftcap, rep.Config.SlidingWindowSize,
		rep.GeometryHash[:12])
	return nil
}

func runBundleBench(args []string) error {
	var positional string
	parseArgs := args
	if len(args) > 0 && !strings.HasPrefix(args[0], "-") {
		positional = args[0]
		parseArgs = args[1:]
	}

	fs := flag.NewFlagSet("bundle bench", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	bundlePath := fs.String("bundle", "", "bundle directory or eos-bundle.json path")
	promptTokens := fs.Int("prompt-tokens", 64, "number of prompt tokens to prefill")
	genTokens := fs.Int("gen-tokens", 24, "number of autoregressive tokens to decode")
	hostOnly := fs.Bool("host-only", false, "force CPU host execution")
	jsonOut := fs.Bool("json", false, "write JSON benchmark report")
	if err := fs.Parse(parseArgs); err != nil {
		return err
	}

	target := strings.TrimSpace(*bundlePath)
	if target == "" {
		target = strings.TrimSpace(positional)
	}
	if target == "" && fs.NArg() > 0 {
		target = fs.Arg(0)
	}
	if target == "" {
		return fmt.Errorf("usage: eos bundle bench <bundle_dir> [--prompt-tokens 64] [--gen-tokens 24] [--host-only] [--json]")
	}

	rep, err := eosruntime.BenchmarkConsumerBundle(eosruntime.BenchmarkConsumerBundleOptions{
		BundlePath:   target,
		PromptTokens: *promptTokens,
		GenTokens:    *genTokens,
		HostOnly:     *hostOnly,
	})
	if err != nil {
		return err
	}
	if *jsonOut {
		return writeJSON(os.Stdout, rep)
	}
	budgetStatus := "FAIL"
	if rep.BudgetPassed {
		budgetStatus = "PASS"
	}
	kvLabel := string(rep.KVMode)
	if rep.KVMode == eosruntime.KVCacheModeTurboQuant {
		kvLabel = fmt.Sprintf("tq%d", rep.KVBits)
	}
	fmt.Printf("Bundle:   %s (profile=%s, backend=%s, format=%s, kv=%s)\n",
		rep.Name, rep.Profile, rep.Backend, rep.WeightFormat, kvLabel)
	fmt.Printf("Load:     %.2f ms (verified=%v, layers=%d/%d)\n",
		rep.LoadMs, rep.Verified, rep.PhysicalLayers, rep.LogicalLayers)
	fmt.Printf("Prefill:  %d tok in %.2f ms (%.2f tok/s)\n",
		rep.PromptTokens, rep.PrefillMs, rep.PrefillTokPerSec)
	fmt.Printf("Decode:   %d tok in %.2f ms (%.2f tok/s)\n",
		rep.GenTokens, rep.DecodeMs, rep.DecodeTokPerSec)
	fmt.Printf("KV Cache: live=%d B (%.2f KiB) | dense=%d B | compression=%.2fx\n",
		rep.KVLiveBytes, float64(rep.KVLiveBytes)/1024.0, rep.KVDenseEquivBytes, rep.KVCompressionRatio)
	fmt.Printf("Memory:   heap=%.2f MiB | sys=%.2f MiB | est_work=%.2f MiB | budget=%d MiB %s [%s]\n",
		rep.MemAllocMiB, rep.MemSysMiB, rep.EstimatedWorkingMiB, rep.BudgetMiB,
		strings.ToUpper(rep.BudgetKind), budgetStatus)
	for _, w := range rep.Warnings {
		fmt.Printf("Warning:  %s\n", w)
	}
	return nil
}

func printBundleSummary(m *eosruntime.BundleManifest, dir string) {
	fmt.Printf("Bundle:    %s (%s)\n", m.Name, dir)
	fmt.Printf("Profile:   %s (budget=%d MiB %s, fits=%v, headroom=%+.1f MiB)\n",
		m.Profile.Name, m.Budget.BudgetMemBytes/(1024*1024), strings.ToUpper(m.Budget.BudgetKind),
		m.Budget.Fits, m.Budget.HeadroomMiB)
	fmt.Printf("Base LM:   %s (%s, %d phys / %d logical layers = %.2fx depth, geom=%s)\n",
		m.BaseModelRelPath, m.BaseWeightFormat, m.Footprint.PhysicalLayers,
		m.Footprint.LogicalLayers, m.Footprint.DepthMultiplier, m.BaseGeometryHash[:12])
	fmt.Printf("Footprint: disk=%.1f MiB | weights=%.1f MiB (%.2fx vs FP32) | KV@%d=%0.1f MiB (%.1fx vs dense FP32) | working=%.1f MiB\n",
		float64(m.Budget.DiskBytes)/(1024*1024),
		float64(m.Footprint.WeightBytes)/(1024*1024), m.Footprint.WeightCompressionX,
		m.Footprint.ContextLen, float64(m.Footprint.KVBytes)/(1024*1024), m.Footprint.KVCompressionX,
		float64(m.Budget.WorkingBytes)/(1024*1024))
	if m.EmbedderRelPath != "" {
		fmt.Printf("Embedder:  %s (%.1f MiB)\n", m.EmbedderRelPath, float64(m.EmbedderBytes)/(1024*1024))
	}
	if m.NeedleIndexPath != "" {
		fmt.Printf("Needles:   %s (%d adapters, %.1f MiB)\n", m.NeedleIndexPath, m.NeedleCount, float64(m.NeedlePackBytes)/(1024*1024))
	}
	if m.Escalation != nil {
		fmt.Printf("Escalate:  kind=%s model=%s endpoint=%s\n", m.Escalation.Kind, m.Escalation.ModelRef, m.Escalation.Endpoint)
	}
	fmt.Printf("Serve:     %s\n", m.Runtime.ServeCommandHint)
	fmt.Printf("Delegate:  %s\n", m.Runtime.DelegateCommandHint)
}
