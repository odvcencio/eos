package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"

	"m31labs.dev/eos/internal/moecheckpoint"
	eos "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backend"
)

// Handles routed model subcommands.
func runMoECLI(args []string) error {
	if len(args) == 0 {
		return fmt.Errorf("usage: eos moe plan|prepare|generate|train-lora|rlvr|pack-needle|inspect-needle|merge-needle|bench [options]")
	}
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt)
	defer cancel()
	switch args[0] {
	case "plan":
		return runMoEPlan(ctx, args[1:])
	case "prepare":
		return runMoEPrepare(ctx, args[1:])
	case "generate":
		return runMoEGenerate(ctx, args[1:])
	case "train-lora":
		return runMoETrainLoRA(ctx, args[1:])
	case "rlvr":
		return runMoERLVR(ctx, args[1:])
	case "pack-needle":
		return runMoEPackNeedle(ctx, args[1:])
	case "inspect-needle":
		return runMoEInspectNeedle(args[1:])
	case "merge-needle":
		return runMoEMergeNeedle(ctx, args[1:])
	case "bench":
		return runMoEBench(ctx, args[1:])
	default:
		return fmt.Errorf("unknown eos moe command %q", args[0])
	}
}

// Holds shared checkpoint flag values.
type moeCheckpointFlags struct {
	model        *string
	revision     *string
	baseURL      *string
	dir          *string
	tensorPrefix *string
	local        *bool
}

// Registers shared checkpoint flags.
func addMoECheckpointFlags(fs *flag.FlagSet) moeCheckpointFlags {
	return moeCheckpointFlags{
		model:        fs.String("model", "", "checkpoint model owner/repo[@revision] or local directory with --local"),
		revision:     fs.String("revision", "", "checkpoint revision when --model has no @revision suffix"),
		baseURL:      fs.String("base-url", "", "base URL for checkpoint files (defaults to the model host)"),
		dir:          fs.String("dir", "", "local checkpoint directory or download cache directory"),
		tensorPrefix: fs.String("tensor-prefix", "", "explicit tensor name prefix override"),
		local:        fs.Bool("local", false, "read the checkpoint from a local directory without downloading"),
	}
}

// Builds checkpoint open options.
func moeOpenOptions(f moeCheckpointFlags) moecheckpoint.OpenOptions {
	opts := moecheckpoint.OpenOptions{}
	if f.model != nil {
		opts.Model = *f.model
	}
	if f.revision != nil {
		opts.Revision = *f.revision
	}
	if f.baseURL != nil {
		opts.BaseURL = *f.baseURL
	}
	if f.dir != nil {
		opts.Dir = *f.dir
	}
	if f.tensorPrefix != nil {
		opts.TensorPrefix = *f.tensorPrefix
	}
	if f.local != nil {
		opts.Local = *f.local
	}
	return opts
}

// Detects checkpoint inference class.
func detectMoEClass(ctx context.Context, f moeCheckpointFlags) (eos.InferenceClass, moecheckpoint.OpenOptions, error) {
	opts := moeOpenOptions(f)
	class, err := moecheckpoint.DetectSourceClass(ctx, opts)
	return class, opts, err
}

// Returns class memory budget.
func moeMemoryBudget(dir string, formats []backend.ExpertPacking) (map[string]any, bool) {
	data, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, false
	}
	packing := backend.ExpertTQ3
	if len(formats) > 0 {
		packing = formats[0]
	}
	budget, err := eos.PlanMoEClassBudget(data, packing, 0, "", 0, 0)
	if err != nil {
		return nil, false
	}
	return map[string]any{
		"Class": budget.Class, "ExpertBytes": budget.ExpertBytes,
		"DenseQ4Bytes": budget.DenseQ4Bytes, "VocabHeadQ4Bytes": budget.VocabHeadQ4Bytes,
		"KVCacheBytes": budget.KVCacheBytes, "AdapterBudgetBytes": budget.AdapterBudgetBytes,
		"TotalVRAMBytes": budget.TotalVRAMBytes, "RecommendedGPUClass": budget.RecommendedGPUClass,
		"PhysicalLayers": budget.PhysicalLayers, "LogicalLayers": budget.LogicalLayers,
		"NumExperts": budget.NumExperts, "ExpertsPerToken": budget.ExpertsPerToken,
		"inference_class": budget.Class, "expert_bytes": budget.ExpertBytes,
		"dense_q4_bytes": budget.DenseQ4Bytes, "vocab_head_q4_bytes": budget.VocabHeadQ4Bytes,
		"kv_cache_bytes": budget.KVCacheBytes, "adapter_budget_bytes": budget.AdapterBudgetBytes,
		"total_vram_bytes": budget.TotalVRAMBytes, "recommended_gpu_class": budget.RecommendedGPUClass,
		"physical_layers": budget.PhysicalLayers, "logical_layers": budget.LogicalLayers,
		"num_experts": budget.NumExperts, "experts_per_token": budget.ExpertsPerToken,
	}, true
}

// Opens a checkpoint source.
func openMoECheckpoint(ctx context.Context, f moeCheckpointFlags) (*moecheckpoint.Source, error) {
	opts := moeOpenOptions(f)
	if opts.Local {
		dir := opts.Dir
		if dir == "" {
			dir = opts.Model
		}
		return moecheckpoint.OpenLocal(ctx, dir)
	}
	return moecheckpoint.Open(ctx, opts)
}

// Writes an indented JSON value.
func writeMoEJSON(v any) error {
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(v)
}

// Parses a packing names list.
func parseMoEExpertFormats(value string) ([]backend.ExpertPacking, error) {
	var out []backend.ExpertPacking
	seen := map[backend.ExpertPacking]bool{}
	for _, part := range strings.Split(value, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		packing, err := backend.ParseExpertPacking(part)
		if err != nil {
			return nil, err
		}
		if !seen[packing] {
			seen[packing] = true
			out = append(out, packing)
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("at least one expert format is required")
	}
	return out, nil
}

// Parses one packing name.
func parseMoEExpertFormat(value string) (backend.ExpertPacking, error) {
	formats, err := parseMoEExpertFormats(value)
	if err != nil {
		return "", err
	}
	if len(formats) != 1 {
		return "", fmt.Errorf("expected exactly one expert format, got %v", formats)
	}
	return formats[0], nil
}

// Reports preparation size estimates.
func runMoEPlan(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("moe plan", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	cf := addMoECheckpointFlags(fs)
	formatsFlag := fs.String("expert-formats", "tq3", "comma-separated expert packings to plan: tq3,q4")
	denseOnly := fs.Bool("dense-only", false, "plan only the non-expert tensors")
	jsonOut := fs.Bool("json", false, "print the plan as JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("eos moe plan takes no positional arguments")
	}
	formats, err := parseMoEExpertFormats(*formatsFlag)
	if err != nil {
		return err
	}
	class, openOpts, detectErr := detectMoEClass(ctx, cf)
	if detectErr == nil && class == eos.InferenceClassRecurrentSparseMoE {
		source, err := moecheckpoint.OpenRecurrent(ctx, openOpts)
		if err != nil {
			return err
		}
		plan, err := source.PlanPrepare(moecheckpoint.RecurrentPrepareOptions{DenseOnly: *denseOnly, ExpertFormats: formats})
		if err != nil {
			return err
		}
		if *jsonOut {
			out := map[string]any{
				"dir": source.Dir, "model": source.Model, "revision": source.Revision,
				"inference_class": eos.InferenceClassRecurrentSparseMoE,
				"download_bytes":  plan.DownloadBytes, "retained_bytes": plan.RetainedBytes,
				"peak_staging_bytes": plan.PeakStagingBytes, "estimated_vram_bytes": int64(0),
				"remaining_ranges": plan.RemainingRanges, "expert_formats": formats,
				"dense_only": *denseOnly, "plan": plan,
			}
			if budget, ok := moeMemoryBudget(source.Dir, formats); ok {
				out["memory_budget"] = budget
				out["class_budget"] = budget
				out["budget"] = budget
				out["estimated_vram_bytes"] = budget["total_vram_bytes"]
			}
			return writeMoEJSON(out)
		}
		fmt.Fprintf(os.Stdout, "dir: %s\n", source.Dir)
		fmt.Fprintf(os.Stdout, "inference_class: %s\n", eos.InferenceClassRecurrentSparseMoE)
		if source.Model != "" {
			fmt.Fprintf(os.Stdout, "model: %s@%s\n", source.Model, source.Revision)
		}
		fmt.Fprintf(os.Stdout, "download_bytes: %d\n", plan.DownloadBytes)
		fmt.Fprintf(os.Stdout, "retained_bytes: %d\n", plan.RetainedBytes)
		fmt.Fprintf(os.Stdout, "peak_staging_bytes: %d\n", plan.PeakStagingBytes)
		fmt.Fprintf(os.Stdout, "remaining_ranges: %d\n", plan.RemainingRanges)
		fmt.Fprintf(os.Stdout, "expert_formats: %v\n", formats)
		return nil
	}
	source, err := openMoECheckpoint(ctx, cf)
	if err != nil {
		return err
	}
	plan, err := source.PlanPrepare(moecheckpoint.PrepareOptions{DenseOnly: *denseOnly, ExpertFormats: formats})
	if err != nil {
		return err
	}
	if *jsonOut {
		out := map[string]any{
			"dir": source.Dir, "model": source.Model, "revision": source.Revision,
			"inference_class": eos.InferenceClassLoopedHybridMoE,
			"download_bytes":  plan.DownloadBytes, "retained_bytes": plan.RetainedBytes,
			"peak_staging_bytes": plan.PeakStagingBytes, "estimated_vram_bytes": plan.EstimatedVRAMBytes,
			"remaining_ranges": plan.RemainingRanges, "expert_formats": formats,
			"dense_only": *denseOnly, "plan": plan,
		}
		if budget, ok := moeMemoryBudget(source.Dir, formats); ok {
			out["memory_budget"] = budget
			out["class_budget"] = budget
			out["budget"] = budget
		}
		return writeMoEJSON(out)
	}
	fmt.Fprintf(os.Stdout, "dir: %s\n", source.Dir)
	fmt.Fprintf(os.Stdout, "inference_class: %s\n", eos.InferenceClassLoopedHybridMoE)
	if source.Model != "" {
		fmt.Fprintf(os.Stdout, "model: %s@%s\n", source.Model, source.Revision)
	}
	fmt.Fprintf(os.Stdout, "download_bytes: %d\n", plan.DownloadBytes)
	fmt.Fprintf(os.Stdout, "retained_bytes: %d\n", plan.RetainedBytes)
	fmt.Fprintf(os.Stdout, "peak_staging_bytes: %d\n", plan.PeakStagingBytes)
	fmt.Fprintf(os.Stdout, "estimated_vram_bytes: %d\n", plan.EstimatedVRAMBytes)
	fmt.Fprintf(os.Stdout, "remaining_ranges: %d\n", plan.RemainingRanges)
	fmt.Fprintf(os.Stdout, "expert_formats: %v\n", formats)
	return nil
}

// Packs checkpoint experts locally.
func runMoEPrepare(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("moe prepare", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	cf := addMoECheckpointFlags(fs)
	formatsFlag := fs.String("expert-formats", "tq3", "comma-separated expert packings to prepare: tq3,q4")
	denseOnly := fs.Bool("dense-only", false, "prepare only the non-expert tensors")
	streamRanges := fs.Bool("stream-ranges", false, "stream tensor ranges without staging raw bytes on disk")
	jsonOut := fs.Bool("json", false, "print the summary as JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("eos moe prepare takes no positional arguments")
	}
	formats, err := parseMoEExpertFormats(*formatsFlag)
	if err != nil {
		return err
	}
	class, openOpts, detectErr := detectMoEClass(ctx, cf)
	if detectErr == nil && class == eos.InferenceClassRecurrentSparseMoE {
		source, err := moecheckpoint.OpenRecurrent(ctx, openOpts)
		if err != nil {
			return err
		}
		if err := source.Prepare(moecheckpoint.RecurrentPrepareOptions{
			Progress:      func(message string) { fmt.Fprintln(os.Stderr, message) },
			DenseOnly:     *denseOnly,
			StreamRanges:  *streamRanges,
			ExpertFormats: formats,
		}); err != nil {
			return err
		}
		summary := map[string]any{
			"dir": source.Dir, "model": source.Model, "revision": source.Revision,
			"inference_class":  eos.InferenceClassRecurrentSparseMoE,
			"downloaded_bytes": source.DownloadedBytes(), "expert_formats": formats,
			"dense_only": *denseOnly, "stream_ranges": *streamRanges,
		}
		if budget, ok := moeMemoryBudget(source.Dir, formats); ok {
			summary["memory_budget"] = budget
			summary["class_budget"] = budget
			summary["budget"] = budget
		}
		if *jsonOut {
			return writeMoEJSON(summary)
		}
		fmt.Fprintf(os.Stdout, "dir: %s\n", source.Dir)
		fmt.Fprintf(os.Stdout, "inference_class: %s\n", eos.InferenceClassRecurrentSparseMoE)
		fmt.Fprintf(os.Stdout, "downloaded_bytes: %d\n", source.DownloadedBytes())
		fmt.Fprintf(os.Stdout, "expert_formats: %v\n", formats)
		return nil
	}
	source, err := openMoECheckpoint(ctx, cf)
	if err != nil {
		return err
	}
	if err := source.Prepare(moecheckpoint.PrepareOptions{
		Progress:      func(message string) { fmt.Fprintln(os.Stderr, message) },
		DenseOnly:     *denseOnly,
		StreamRanges:  *streamRanges,
		ExpertFormats: formats,
	}); err != nil {
		return err
	}
	summary := map[string]any{
		"dir": source.Dir, "model": source.Model, "revision": source.Revision,
		"inference_class":  eos.InferenceClassLoopedHybridMoE,
		"downloaded_bytes": source.DownloadedBytes(), "expert_formats": formats,
		"dense_only": *denseOnly, "stream_ranges": *streamRanges,
	}
	if budget, ok := moeMemoryBudget(source.Dir, formats); ok {
		summary["memory_budget"] = budget
		summary["class_budget"] = budget
		summary["budget"] = budget
	}
	if *jsonOut {
		return writeMoEJSON(summary)
	}
	fmt.Fprintf(os.Stdout, "dir: %s\n", source.Dir)
	fmt.Fprintf(os.Stdout, "inference_class: %s\n", eos.InferenceClassLoopedHybridMoE)
	fmt.Fprintf(os.Stdout, "downloaded_bytes: %d\n", source.DownloadedBytes())
	fmt.Fprintf(os.Stdout, "expert_formats: %v\n", formats)
	return nil
}

// Returns configured layer count.
func moeLayerCount(cfg eos.LoopedMoEConfig) int {
	if cfg.NumLayers != 0 {
		return cfg.NumLayers
	}
	return cfg.NumHiddenLayers
}

// Returns configured expert width.
func moeExpertWidth(cfg eos.LoopedMoEConfig) int {
	if cfg.MoEIntermediate != 0 {
		return cfg.MoEIntermediate
	}
	if cfg.ExpertWidth != 0 {
		return cfg.ExpertWidth
	}
	if cfg.MoEIntermediateSize != 0 {
		return cfg.MoEIntermediateSize
	}
	return cfg.IntermediateSize
}

// Returns configured expert count.
func moeExpertCount(cfg eos.LoopedMoEConfig) int {
	if cfg.NumExperts != 0 {
		return cfg.NumExperts
	}
	return cfg.NumRoutedExperts
}

// Returns configured experts per token.
func moeExpertsPerToken(cfg eos.LoopedMoEConfig) int {
	if cfg.ExpertsPerToken != 0 {
		return cfg.ExpertsPerToken
	}
	return cfg.NumExpertsPerTok
}

// Loads checkpoint text tokenizer.
func loadMoETokenizer(source *moecheckpoint.Source) (*eos.HFBPETokenizer, error) {
	tok, err := source.Tokenizer()
	if err == nil {
		return tok, nil
	}
	data, rerr := os.ReadFile(filepath.Join(source.Dir, "tokenizer.json"))
	if rerr != nil {
		return nil, err
	}
	return eos.LoadHFBPETokenizerFromBytes(data)
}

// Parses comma token identifiers.
func parseMoETokens(value string, vocab int) ([]int, error) {
	var out []int
	for _, part := range strings.Split(value, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			return nil, fmt.Errorf("empty token in %q", value)
		}
		id, err := strconv.ParseInt(part, 10, 32)
		if err != nil {
			return nil, fmt.Errorf("invalid token %q: %w", part, err)
		}
		if id < 0 || (vocab > 0 && id >= int64(vocab)) {
			return nil, fmt.Errorf("token %d out of range [0,%d)", id, vocab)
		}
		out = append(out, int(id))
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("no tokens parsed from %q", value)
	}
	return out, nil
}

// Parses UVA layer setting.
func parseMoEUVA(value string) (int, error) {
	v := strings.TrimSpace(value)
	if v == "" {
		return 0, nil
	}
	if strings.EqualFold(v, "auto") {
		return -1, nil
	}
	if n, err := strconv.Atoi(v); err == nil {
		return n, nil
	}
	parts := strings.Split(v, ",")
	count := 0
	for _, part := range parts {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		if _, err := strconv.Atoi(part); err != nil {
			return 0, fmt.Errorf("invalid --uva-layers value %q: %w", value, err)
		}
		count++
	}
	if count == 0 {
		return 0, fmt.Errorf("invalid --uva-layers value %q", value)
	}
	return count, nil
}

// A single-request decoder never needs more rows than its token budget.
// Zero keeps the normal window when a request is longer than that window.
func moeRequestContext(promptTokens, maxTokens int) int {
	if maxTokens < eos.DefaultLoopedContextLen-promptTokens {
		return promptTokens + maxTokens
	}
	return 0
}

type moeGeneration struct {
	tokens          []int
	prefill, decode time.Duration
	stats           eos.LoopedSpeculativeStats
}

// Generation and benchmarking use the same prefill, stopping rules and
// device reduction. Prefill includes producing the first prediction.
func generateMoETimed(ctx context.Context, model *eos.LoopedMoEDecoder, cfg eos.LoopedMoEConfig, prompt []int, maxTokens int, spec eos.LoopedSpeculativeConfig) (moeGeneration, error) {
	var run moeGeneration
	if err := ctx.Err(); err != nil {
		return run, err
	}
	state := model.NewState()
	start := time.Now()
	if spec.EnablePromptLookup || spec.EnableLoopEarlyExit {
		eosTokens := []int{cfg.EndToken}
		if cfg.EOSTokenID != 0 && cfg.EOSTokenID != cfg.EndToken {
			eosTokens = append(eosTokens, cfg.EOSTokenID)
		}
		var err error
		run.tokens, run.stats, err = model.GenerateSpeculative(state, prompt, maxTokens, eosTokens, spec)
		if err != nil {
			return run, fmt.Errorf("speculative generate: %w", err)
		}
		run.prefill = run.stats.PrefillTime
	} else {
		next, err := model.PrefillGreedy(state, prompt)
		if err != nil {
			return run, fmt.Errorf("prefill: %w", err)
		}
		run.prefill = time.Since(start)
		for len(run.tokens) < maxTokens {
			if err := ctx.Err(); err != nil {
				return run, err
			}
			run.tokens = append(run.tokens, next)
			if next == cfg.EndToken || len(run.tokens) >= maxTokens {
				break
			}
			next, err = model.DecodeStepGreedy(state, next)
			if err != nil {
				return run, fmt.Errorf("decode step: %w", err)
			}
		}
	}
	run.decode = time.Since(start) - run.prefill
	return run, nil
}

// Converts duration to milliseconds.
func moeMillis(d time.Duration) float64 {
	return float64(d) / float64(time.Millisecond)
}

func parseTheseusSkipLayers(raw string) ([]int, error) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return nil, nil
	}
	parts := strings.Split(s, ",")
	out := make([]int, 0, len(parts))
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		v, err := strconv.Atoi(p)
		if err != nil || v < 0 {
			return nil, fmt.Errorf("invalid layer index %q in --theseus-skip-layers", p)
		}
		out = append(out, v)
	}
	return out, nil
}

func isTheseusSpecMode(mode string) bool {
	switch strings.ToLower(strings.TrimSpace(mode)) {
	case "theseus", "theseus2", "quiet9":
		return true
	default:
		return false
	}
}

// Generates text from prepared checkpoint.
func runMoEGenerate(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("moe generate", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	cf := addMoECheckpointFlags(fs)
	backendFlag := fs.String("backend", "auto", "expert backend: auto|cuda|metal|vulkan|cpu")
	deviceFlag := fs.Int("device", 0, "CUDA device ordinal")
	expertFormatFlag := fs.String("expert-format", "tq3", "routed expert packing: tq3|q4")
	kvFormatFlag := fs.String("kv-format", "fp32", "KV cache format: fp32|q8|q4")
	needleFlag := fs.String("needle", "", "optional .eosn v3 needle adapter path")
	speculativeFlag := fs.String("speculative", "off", "speculative decoding: off|prompt|loop|theseus|auto")
	theseusSkipFlag := fs.String("theseus-skip-layers", "", "comma-separated non-boundary layer indices skipped during Theseus 2.0 drafting")
	normBytesFlag := fs.Int("tq3-norm-bytes", 1, "TQ3 norm width: 0=auto, 1=one-byte log8, 4=four-byte")
	denseFormatFlag := fs.String("dense-format", "q4", "dense matrix format: q4|f32")
	uvaFlag := fs.String("uva-layers", "", "CUDA pinned-host UVA spill: empty=none, auto, or trailing layer count")
	promptFlag := fs.String("prompt", "", "text prompt to complete")
	tokensFlag := fs.String("tokens", "", "comma-separated prompt token ids (takes precedence over --prompt)")
	maxTokensFlag := fs.Int("max-tokens", 32, "maximum tokens to generate")
	jsonOut := fs.Bool("json", false, "print the report as JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("eos moe generate takes no positional arguments")
	}
	requested := strings.ToLower(strings.TrimSpace(*backendFlag))
	if requested != "auto" && requested != "cuda" && requested != "metal" && requested != "vulkan" && requested != "cpu" {
		return fmt.Errorf("invalid --backend %q: want auto, cuda, metal, vulkan, or cpu", *backendFlag)
	}
	if _, err := resolveMoEBackend(requested, false, runtime.GOOS, nil); err != nil {
		return err
	}
	if *maxTokensFlag < 1 {
		return fmt.Errorf("invalid --max-tokens %d: want at least 1", *maxTokensFlag)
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
	specCfg, specEnabled, err := parseMoESpeculative(*speculativeFlag)
	if err != nil {
		return fmt.Errorf("invalid --speculative: %w", err)
	}
	if isTheseusSpecMode(*speculativeFlag) {
		specCfg.EnableTheseus = true
		specCfg.EnableLoopEarlyExit = true
		if skip, serr := parseTheseusSkipLayers(*theseusSkipFlag); serr != nil {
			return serr
		} else if len(skip) > 0 {
			specCfg.SkipLayers = skip
		}
	} else if strings.TrimSpace(*theseusSkipFlag) != "" {
		skip, serr := parseTheseusSkipLayers(*theseusSkipFlag)
		if serr != nil {
			return serr
		}
		specCfg.SkipLayers = skip
	}

	class, _, detectErr := detectMoEClass(ctx, cf)
	if detectErr == nil && class == eos.InferenceClassRecurrentSparseMoE {
		return fmt.Errorf("eos moe generate does not support %s checkpoints; use eos recurrent-moe generate", class)
	}
	inferenceClass := eos.InferenceClassLoopedHybridMoE
	if detectErr == nil && class != "" {
		inferenceClass = class
	}
	started := time.Now()
	source, err := openMoECheckpoint(ctx, cf)
	if err != nil {
		return err
	}
	cfg, err := eos.ReadLoopedMoEConfig(filepath.Join(source.Dir, "config.json"))
	if err != nil {
		return err
	}
	srcCfg := source.Config
	if cfg.HiddenSize == 0 {
		cfg.HiddenSize = srcCfg.HiddenSize
	}
	if cfg.VocabSize == 0 {
		cfg.VocabSize = srcCfg.VocabSize
	}
	if moeLayerCount(cfg) == 0 {
		cfg.NumLayers = moeLayerCount(srcCfg)
	}
	if moeExpertWidth(cfg) == 0 {
		cfg.MoEIntermediate = moeExpertWidth(srcCfg)
		cfg.ExpertWidth = cfg.MoEIntermediate
	}
	if moeExpertCount(cfg) == 0 {
		cfg.NumExperts = moeExpertCount(srcCfg)
	}
	if moeExpertsPerToken(cfg) == 0 {
		cfg.ExpertsPerToken = moeExpertsPerToken(srcCfg)
	}
	if cfg.EndToken == 0 {
		cfg.EndToken = srcCfg.EndToken
		if cfg.EndToken == 0 {
			cfg.EndToken = srcCfg.EOSTokenID
		}
	}
	hidden := cfg.HiddenSize
	width := moeExpertWidth(cfg)
	layers := moeLayerCount(cfg)
	numExperts := moeExpertCount(cfg)
	perToken := moeExpertsPerToken(cfg)

	var tok *eos.HFBPETokenizer
	var promptIDs []int
	if *tokensFlag != "" {
		ids, terr := parseMoETokens(*tokensFlag, cfg.VocabSize)
		if terr != nil {
			return terr
		}
		promptIDs = ids
		tok, _ = loadMoETokenizer(source)
	} else if *promptFlag != "" {
		loaded, terr := loadMoETokenizer(source)
		if terr != nil {
			return fmt.Errorf("load tokenizer for --prompt: %w", terr)
		}
		tok = loaded
		for _, id := range tok.Encode(*promptFlag) {
			promptIDs = append(promptIDs, int(id))
		}
	} else {
		return fmt.Errorf("provide --prompt or --tokens")
	}
	if len(promptIDs) == 0 {
		return fmt.Errorf("prompt produced no tokens")
	}

	opened, oerr := openMoEResidentDeviceFromSource(ctx, source, requested, *deviceFlag, hidden, width, perToken, layers, numExperts, packing, normBytes, uvaLayers, false, cfg)
	if oerr != nil {
		return oerr
	}
	if opened.Close != nil {
		defer opened.Close()
	}
	experts := opened.Experts
	expertBytes := opened.ExpertBytes
	actualBackend := opened.ActiveBackend

	var vocabHead eos.VocabHeadExecutor
	if denseFmt == eos.WeightFormatQ4 && opened.VocabHead != nil {
		vocabHead = opened.VocabHead
	} else if denseFmt == eos.WeightFormatQ4 && opened.gpu != nil {
		vocabHead = opened.gpu
	}
	model, err := eos.NewLoopedMoEDecoder(cfg, source.Read, experts, eos.LoopedMoEOptions{
		MaxContextLen: moeRequestContext(len(promptIDs), *maxTokensFlag),
		DenseFormat: denseFmt, VocabHead: vocabHead, TensorPrefix: source.TensorPrefix(), DenseQ4Cache: source, KVFormat: kvFmt, HostOnly: actualBackend == "cpu",
	})
	if err != nil {
		return err
	}
	if err := attachMoENeedle(model, *needleFlag); err != nil {
		return err
	}
	loadedAt := time.Now()
	loadMS := moeMillis(loadedAt.Sub(started))
	fmt.Fprintf(os.Stderr, "loaded %s experts on %s\n", packing, actualBackend)

	run, err := generateMoETimed(ctx, model, cfg, promptIDs, *maxTokensFlag, specCfg)
	if err != nil {
		return err
	}
	generated, specStats := run.tokens, run.stats
	prefillMS, decodeMS := moeMillis(run.prefill), moeMillis(run.decode)
	genSecs := (run.prefill + run.decode).Seconds()
	var tokensPerSec float64
	if genSecs > 0 {
		tokensPerSec = float64(len(generated)) / genSecs
	}

	text := ""
	if tok != nil && len(generated) > 0 {
		ids32 := make([]int32, len(generated))
		for i, id := range generated {
			ids32[i] = int32(id)
		}
		text = tok.DecodeWithOptions(ids32, true)
	}

	report := map[string]any{
		"model": source.Model, "revision": source.Revision, "dir": source.Dir,
		"inference_class": inferenceClass,
		"backend":         actualBackend, "requested_backend": requested,
		"expert_format": string(packing), "dense_format": string(denseFmt), "kv_format": string(kvFmt),
		"speculative": strings.ToLower(strings.TrimSpace(*speculativeFlag)),
		"tq3_norm_bytes": normBytes, "device": *deviceFlag,
		"expert_bytes":  expertBytes,
		"prompt_tokens": len(promptIDs), "generated_tokens": len(generated),
		"prompt_token_ids": promptIDs, "generated_token_ids": generated,
		"text":    text,
		"load_ms": loadMS, "prefill_ms": prefillMS, "decode_ms": decodeMS,
		"tokens_per_sec": tokensPerSec,
	}
	if strings.TrimSpace(*needleFlag) != "" {
		report["needle"] = strings.TrimSpace(*needleFlag)
	}
	if specEnabled {
		statsMap := map[string]any{
			"drafted": specStats.Drafted, "accepted": specStats.Accepted,
			"rollbacks": specStats.Rollbacks, "loop_draft_steps": specStats.LoopDraftSteps,
		}
		if specCfg.EnableTheseus {
			statsMap["theseus"] = true
			statsMap["theseus_skip_layers"] = specCfg.SkipLayers
		}
		report["speculative_stats"] = statsMap
	}
	if opened.gpu != nil {
		report["uva_layers"] = uvaLayers
		stats := opened.gpu.Stats()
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
	if text != "" {
		fmt.Fprint(os.Stdout, text)
		if !strings.HasSuffix(text, "\n") {
			fmt.Fprintln(os.Stdout)
		}
	}
	fmt.Fprintf(os.Stderr, "load=%.2fms prefill=%.2fms decode=%.2fms tokens_per_sec=%.2f prompt_tokens=%d generated_tokens=%d\n",
		loadMS, prefillMS, decodeMS, tokensPerSec, len(promptIDs), len(generated))
	return nil
}
