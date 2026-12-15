package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"m31labs.dev/eos/internal/moecheckpoint"
	eos "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/backends/cuda"
)

func runRecurrentMoE(args []string, legacyQwen bool) error {
	if len(args) == 0 {
		return fmt.Errorf("usage: eos recurrent-moe prepare|prepare-mtp|compact-ngram|generate|gpu-check|share-check [options]")
	}
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt)
	defer cancel()
	if args[0] == "gpu-check" {
		return runRecurrentMoEGPUCheck(args[1:])
	}
	if args[0] == "share-check" {
		return runRecurrentMoEShareCheck(ctx, args[1:], legacyQwen)
	}
	fs := flag.NewFlagSet("recurrent-moe "+args[0], flag.ContinueOnError)
	defaultCache := "eos-rmoe"
	if legacyQwen {
		defaultCache = "eos-qwen4"
	}
	cache := fs.String("dir", filepath.Join(os.TempDir(), defaultCache), "directory for checkpoint weights")
	fs.StringVar(cache, "cache", *cache, "alias for --dir")
	modelFlag := fs.String("model", "", "checkpoint model owner/repo[@rev] for RecurrentMoE")
	revisionFlag := fs.String("revision", "", "checkpoint revision for RecurrentMoE")
	baseURLFlag := fs.String("base-url", "", "optional checkpoint base URL")
	localFlag := fs.Bool("local", false, "use only the local checkpoint cache")
	checkpointFlag := fs.String("checkpoint", "", "deprecated alias label (ignored; use --model/--revision)")
	openSource := func() (*moecheckpoint.RecurrentSource, error) {
		opts := moecheckpoint.OpenOptions{Model: *modelFlag, Revision: *revisionFlag, BaseURL: *baseURLFlag, Dir: *cache, Local: *localFlag}
		if legacyQwen && opts.Model == "" && opts.Revision == "" && opts.BaseURL == "" {
			checkpoint, err := legacyQwenCheckpoint(*checkpointFlag)
			if err != nil {
				return nil, err
			}
			opts.Model, opts.Revision = checkpoint.Model, checkpoint.Revision
			opts.Dir = legacyQwenDir(opts.Dir, checkpoint.Revision)
		}
		return moecheckpoint.OpenRecurrent(ctx, opts)
	}
	switch args[0] {
	case "prepare-mtp":
		if err := fs.Parse(args[1:]); err != nil {
			return err
		}
		if fs.NArg() != 0 {
			return fmt.Errorf("RecurrentMoE MTP preparation requires a checkpoint selected with --model/--revision or a local --dir cache")
		}
		source, err := openSource()
		if err != nil {
			return err
		}
		if err := source.PrepareMTP(func(message string) { fmt.Fprintln(os.Stderr, message) }); err != nil {
			return err
		}
		return json.NewEncoder(os.Stdout).Encode(map[string]any{"model": source.Model, "revision": source.Revision,
			"path": source.Dir, "downloaded_weight_bytes": source.DownloadedBytes()})
	case "prepare":
		onDisk := fs.Bool("ngram-on-disk", false, "prepare the entire n-gram table for network-free generation")
		ngramFormatFlag := fs.String("ngram-format", moecheckpoint.NGramFormatQ4, "on-disk PLE n-gram table format: q4 (10.7 GiB, 3.56x smaller) or bf16 (38.2 GiB)")
		planOnly := fs.Bool("plan", false, "report the weight transfer and disk budget using checkpoint metadata")
		streamRanges := fs.Bool("stream-ranges", false, "pack single-format weight ranges without staging their raw bytes on disk")
		denseOnly := fs.Bool("dense-only", false, "prepare only the non-routed tensors for a checkpoint diagnostic")
		expertFormats := fs.String("expert-formats", "q4", "comma-separated expert layouts to prepare: q4,tq3")
		if err := fs.Parse(args[1:]); err != nil {
			return err
		}
		ngramFormat, err := moecheckpoint.ParseNGramFormat(*ngramFormatFlag)
		if err != nil {
			return err
		}
		var formats []backend.ExpertPacking
		for _, name := range strings.Split(*expertFormats, ",") {
			packing, err := backend.ParseExpertPacking(strings.TrimSpace(name))
			if err != nil {
				return err
			}
			if !slices.Contains(formats, packing) {
				formats = append(formats, packing)
			}
		}
		source, err := openSource()
		if err != nil {
			return err
		}
		opts := moecheckpoint.RecurrentPrepareOptions{NGramOnDisk: *onDisk, NGramFormat: ngramFormat, DenseOnly: *denseOnly, StreamRanges: *streamRanges, ExpertFormats: formats,
			Progress: func(message string) { fmt.Fprintln(os.Stderr, message) }}
		if *planOnly {
			plan, err := source.PlanPrepare(opts)
			if err != nil {
				return err
			}
			return json.NewEncoder(os.Stdout).Encode(map[string]any{"model": source.Model, "revision": source.Revision,
				"path": source.Dir, "plan": plan, "stream_ranges": *streamRanges, "ngram_format": ngramFormat})
		}
		if err := source.Prepare(opts); err != nil {
			return err
		}
		return json.NewEncoder(os.Stdout).Encode(map[string]any{"model": source.Model, "revision": source.Revision, "path": source.Dir,
			"downloaded_weight_bytes": source.DownloadedBytes(), "dense_only": *denseOnly, "ngram_on_disk": *onDisk, "ngram_format": ngramFormat, "expert_formats": formats})
	case "compact-ngram":
		outDir := fs.String("out-dir", "", "optional directory to write compacted .q4row shards without modifying the source cache")
		removeBF16 := fs.Bool("remove-bf16", false, "delete source BF16 .bin n-gram shards after each .q4row shard commits (in-place only)")
		if err := fs.Parse(args[1:]); err != nil {
			return err
		}
		source, err := openSource()
		if err != nil {
			return err
		}
		report, err := source.CompactNGramQ4(*outDir, *removeBF16, func(message string) { fmt.Fprintln(os.Stderr, message) })
		if err != nil {
			return err
		}
		return json.NewEncoder(os.Stdout).Encode(map[string]any{
			"model":    source.Model,
			"revision": source.Revision,
			"path":     source.Dir,
			"out_dir":  *outDir,
			"report":   report,
		})
	case "generate":
		return runRecurrentMoEGenerate(ctx, fs, openSource, args[1:])
	default:
		return fmt.Errorf("unknown eos recurrent-moe command %q", args[0])
	}
}

func recurrentMoEExpertVRAMFlag(fs *flag.FlagSet) *int64 {
	var budget int64
	fs.Func("expert-vram-mb", "CUDA expert cache budget in MiB (default 0 for staging, auto or -1 for 75% of free VRAM up to 16.875 GiB)", func(value string) error {
		if value == "auto" || value == "-1" {
			budget = -1
			return nil
		}
		mb, err := strconv.ParseInt(value, 10, 64)
		if err != nil || mb < 0 || mb > math.MaxInt64>>20 {
			return fmt.Errorf("expected a nonnegative MiB budget, auto, or -1")
		}
		budget = mb << 20
		return nil
	})
	return &budget
}

func runRecurrentMoEGenerate(ctx context.Context, fs *flag.FlagSet, openSource func() (*moecheckpoint.RecurrentSource, error), args []string) error {
	prompt := fs.String("prompt", "", "text to complete")
	promptIDs := fs.String("token-ids", "", "comma-separated prompt token IDs for a checkpoint diagnostic")
	limit := fs.Int("max-tokens", 16, "maximum new tokens to generate")
	backendName := fs.String("backend", "cuda", "route experts to cuda or cpu")
	dense := fs.String("dense-format", "f32", "format of large non-expert matrices: f32, q8, or q4")
	device := fs.Int("device", 0, "CUDA device ordinal")
	expertVRAM := recurrentMoEExpertVRAMFlag(fs)
	expertStorage := fs.String("expert-storage", "host", "store packed experts in host RAM or read selected pages from disk: host|disk")
	partial := fs.Bool("stream-experts", false, "diagnostic mode that packs selected checkpoint ranges as needed")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if (*prompt == "") == (*promptIDs == "") || *limit < 1 || *limit > 4096 || (*backendName != "cuda" && *backendName != "cpu") {
		return fmt.Errorf("provide exactly one prompt and a valid generation limit and backend")
	}
	if (*expertStorage != "host" && *expertStorage != "disk") || (*partial && *expertStorage == "disk") {
		return fmt.Errorf("expert storage must be host or disk; stream-experts uses its own checkpoint reader")
	}
	denseFormat, err := eos.ParseWeightQuantFormat(*dense)
	if err != nil {
		return err
	}
	started := time.Now()
	source, err := openSource()
	if err != nil {
		return err
	}
	cfg := source.Config
	tok, err := source.Tokenizer()
	if err != nil {
		return err
	}
	var ids []int32
	if *promptIDs != "" {
		for _, id := range strings.Split(*promptIDs, ",") {
			token, err := strconv.ParseInt(strings.TrimSpace(id), 10, 32)
			if err != nil || token < 0 || token >= int64(cfg.VocabSize) {
				return fmt.Errorf("invalid RecurrentMoE prompt token %q", id)
			}
			ids = append(ids, int32(token))
		}
	} else {
		ids = tok.Encode(*prompt)
	}
	if len(ids) == 0 || len(ids)+*limit > cfg.MaxPositions {
		return fmt.Errorf("RecurrentMoE prompt and generation exceed model context or prompt is empty")
	}
	var expertGPU *cuda.RoutedQ4
	var accelerator backend.RoutedQ4Executor
	if *backendName == "cuda" {
		expertGPU, err = cuda.NewRoutedQ4WithCache(*device, cfg.HiddenSize, cfg.ExpertWidth, cfg.ExpertsPerToken, *expertVRAM)
		if err != nil {
			return err
		}
		defer expertGPU.Close()
		accelerator = expertGPU
		fmt.Fprintf(os.Stderr, "CUDA expert workspace on %s\n", expertGPU.Stats().Device)
	}
	var hostBytes, diskBytes int64
	packed := eos.RecurrentMoEPackedExpertReader(source.PackSelected)
	switch {
	case *partial:
		*expertStorage = "checkpoint"
	case *expertStorage == "disk":
		packed, diskBytes, err = source.OpenPackedExpertsOnDisk()
		if err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "Opened %d bytes of packed experts on disk for selected page reads\n", diskBytes)
	default:
		fmt.Fprintln(os.Stderr, "Loading packed Q4 expert pages into host memory")
		packed, hostBytes, err = source.LoadPackedExperts()
		if err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "Loaded %d bytes of packed experts into host memory\n", hostBytes)
	}
	m, err := eos.NewRecurrentMoETextModel(cfg, source.Read, eos.RecurrentMoETextOptions{DenseFormat: denseFormat,
		MoE:         eos.RecurrentMoEMoEOptions{ExpertFormat: eos.WeightFormatQ4, Packed: packed, Accelerator: accelerator},
		LayerLoaded: func(layer int) { fmt.Fprintf(os.Stderr, "Loaded decoder layer %d/%d\n", layer+1, cfg.NumLayers) }})
	if err != nil {
		return err
	}
	loaded := time.Now()
	state := m.NewState()
	logits := make([]float32, cfg.VocabSize)
	for i, token := range ids {
		if err := ctx.Err(); err != nil {
			return err
		}
		var out []float32
		if i == len(ids)-1 {
			out = logits
		}
		if err := m.ForwardToken(int(token), state, out); err != nil {
			return fmt.Errorf("prefill token %d: %w", i, err)
		}
		fmt.Fprintf(os.Stderr, "Evaluated prompt token %d/%d\n", i+1, len(ids))
	}
	prefilled := time.Now()
	generated := make([]int32, 0, *limit)
	for range *limit {
		if err := ctx.Err(); err != nil {
			return err
		}
		next, err := recurrentMoEGreedy(logits)
		if err != nil {
			return err
		}
		generated = append(generated, int32(next))
		fmt.Fprintf(os.Stderr, "Generated token %d: %d\n", len(generated), next)
		if next == cfg.EndToken || len(generated) == *limit {
			break
		}
		if err := m.ForwardToken(next, state, logits); err != nil {
			return fmt.Errorf("decode token %d: %w", len(generated), err)
		}
	}
	report := map[string]any{"model": source.Model, "revision": source.Revision,
		"runtime": "eos_go", "expert_backend": *backendName, "expert_format": "q4g64", "dense_format": denseFormat,
		"layers": cfg.NumLayers, "experts_per_layer": cfg.NumExperts, "experts_per_token_per_layer": cfg.ExpertsPerToken,
		"processed_tokens": state.Position(), "prompt_token_ids": ids, "generated_token_ids": generated,
		"text": tok.DecodeWithOptions(generated, true), "packed_host_expert_bytes": hostBytes,
		"expert_storage": *expertStorage, "packed_disk_expert_bytes": diskBytes,
		"downloaded_weight_bytes": source.DownloadedBytes(), "load_seconds": loaded.Sub(started).Seconds(),
		"prefill_seconds": prefilled.Sub(loaded).Seconds(), "decode_seconds": time.Since(prefilled).Seconds(), "stream_expert_diagnostic": *partial}
	if expertGPU != nil {
		stats := expertGPU.Stats()
		wantUpload := stats.ExpertBatches * stats.ExpertBufferBytes
		if stats.CacheSlots > 0 {
			if stats.CacheHits+stats.CacheMisses != stats.ExpertEvaluations {
				return fmt.Errorf("CUDA expert cache lookups do not match completed evaluations: %+v", stats)
			}
			wantUpload = stats.CacheMisses * (stats.CacheBytes / uint64(stats.CacheSlots))
		}
		if stats.ExpertBatches != uint64(state.Position()*cfg.NumLayers) || stats.ExpertEvaluations != stats.ExpertBatches*uint64(cfg.ExpertsPerToken) ||
			stats.ExpertBytesUploaded != wantUpload {
			return fmt.Errorf("CUDA expert transfer counters do not match completed model steps: %+v", stats)
		}
		report["cuda_expert_stats"] = stats
	}
	encoder := json.NewEncoder(os.Stdout)
	encoder.SetIndent("", "  ")
	return encoder.Encode(report)
}

func recurrentMoEGreedy(logits []float32) (int, error) {
	best := 0
	for i, score := range logits {
		if math.IsInf(float64(score), 0) || math.IsNaN(float64(score)) {
			return 0, fmt.Errorf("RecurrentMoE vocabulary logit %d is non-finite", i)
		}
		if score > logits[best] {
			best = i
		}
	}
	return best, nil
}

func runRecurrentMoEGPUCheck(args []string) error {
	fs := flag.NewFlagSet("recurrent-moe gpu-check", flag.ContinueOnError)
	device := fs.Int("device", 0, "CUDA device ordinal")
	expertVRAM := recurrentMoEExpertVRAMFlag(fs)
	if err := fs.Parse(args); err != nil {
		return err
	}
	const hidden, width, topK = 2048, 512, 8
	gpu, err := cuda.NewRoutedQ4WithCache(*device, hidden, width, topK, *expertVRAM)
	if err != nil {
		return err
	}
	defer gpu.Close()
	pages := make([]backend.Q4ExpertPage, topK)
	gateUp := make([]byte, backend.Q4PageMatrixBytes(2*width, hidden))
	down := make([]byte, backend.Q4PageMatrixBytes(hidden, width))
	set := func(matrix []byte, rows, cols, row int, q byte) {
		matrix[row*cols/2] = 0x80 | (q + 8)
		binary.LittleEndian.PutUint32(matrix[rows*cols/2+row*(cols/backend.RoutedQ4GroupSize)*4:], math.Float32bits(1))
	}
	set(gateUp, 2*width, hidden, 0, 1)
	set(gateUp, 2*width, hidden, width, 2)
	set(down, hidden, width, 0, 3)
	coefficients := make([]float32, topK)
	for i := range pages {
		pages[i] = backend.Q4ExpertPage{GateUp: gateUp, Down: down, Expert: i}
		coefficients[i] = 1.0 / topK
	}
	input, output := make([]float32, hidden), make([]float32, hidden)
	input[0] = 1
	if err := gpu.Forward(output, input, coefficients, pages); err != nil {
		return err
	}
	if want := 6 / (1 + math.Exp(-1)); math.IsNaN(float64(output[0])) || math.Abs(float64(output[0])-want) > 2e-6 {
		return fmt.Errorf("CUDA expert check got %g, want %g", output[0], want)
	}
	for _, value := range output[1:] {
		if value != 0 {
			return fmt.Errorf("CUDA expert check produced an unexpected output %g", value)
		}
	}
	return json.NewEncoder(os.Stdout).Encode(gpu.Stats())
}
