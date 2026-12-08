package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"math"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"syscall"
	"time"

	"m31labs.dev/eos/internal/qwen4checkpoint"
	eosruntime "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backend"
)

type repeatableStringFlag []string

func (f *repeatableStringFlag) String() string {
	return strings.Join(*f, ",")
}

func (f *repeatableStringFlag) Set(val string) error {
	trimmed := strings.TrimSpace(val)
	if trimmed != "" {
		*f = append(*f, trimmed)
	}
	return nil
}

func parseServeModelSpec(spec, modelsDir string) (string, string, error) {
	alias := ""
	ref := spec
	if idx := strings.IndexByte(spec, '='); idx > 0 {
		alias = strings.TrimSpace(spec[:idx])
		ref = strings.TrimSpace(spec[idx+1:])
	}
	path, err := eosruntime.ResolveModelPath(ref, modelsDir)
	if err != nil {
		return "", "", err
	}
	if alias == "" {
		if !strings.ContainsRune(ref, os.PathSeparator) && !strings.HasSuffix(strings.ToLower(ref), ".mll") {
			alias = ref
		} else {
			alias = strings.TrimSuffix(filepath.Base(path), filepath.Ext(path))
		}
	}
	return alias, path, nil
}

func runServe(args []string) error {
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	var modelSpecs repeatableStringFlag
	var lmSpecs repeatableStringFlag
	var upstreamSpecs repeatableStringFlag
	fs.Var(&modelSpecs, "model", "embedder model spec: <alias|path.mll> or <name=alias|path.mll> (repeatable)")
	fs.Var(&lmSpecs, "lm", "causal LM spec: <alias|path.mll> or <name=alias|path.mll> (repeatable)")
	fs.Var(&upstreamSpecs, "lm-upstream", "local OpenAI LM as alias=http://127.0.0.1:port (repeatable)")
	modelsDir := fs.String("models-dir", "", "optional directory of .mll models to auto-load when --model and --lm are omitted")
	defaultModel := fs.String("default-model", "", "default model alias when request omits model")
	listenAddr := fs.String("listen", "127.0.0.1:8080", "TCP HTTP listen address (empty to disable TCP when --unix is set)")
	unixSock := fs.String("unix", "", "optional Unix domain socket path")
	batchSize := fs.Int("batch-size", 64, "maximum microbatch size per forward pass")
	maxBatchWait := fs.Duration("max-batch-wait", 0, "optional coalescing wait window after an idle arrival before dispatching")
	maxLength := fs.Int("max-length", 0, "optional max sequence length override")
	needleIndexPath := fs.String("needle-index", "", "optional needle.idx path to enable POST /v1/delegate and GET /v1/needles")
	bundlePath := fs.String("bundle", "", "optional attested consumer bundle directory (loads base LM, embedder, needle index, and hardware defaults)")
	hostOnly := fs.Bool("host-only", false, "force CPU host execution")
	lmBackend := fs.String("lm-backend", "", "require a causal LM backend: auto, cpu, cuda, metal, or vulkan")
	qwen4Cache := fs.String("qwen4-cache", "", "serve the selected Qwen4 checkpoint prepared in this cache")
	qwen4CheckpointName := fs.String("qwen4-checkpoint", "stock", "serve the pinned stock or obliterated Qwen4 checkpoint")
	qwen4Packing := fs.String("qwen4-expert-format", "q4", "prepared Qwen4 expert layout: q4 or tq3")
	qwen4Storage := fs.String("qwen4-expert-storage", "gpu", "Qwen4 expert bank location: gpu, host, or disk")
	qwen4Dense := fs.String("qwen4-dense-format", "q4", "Qwen4 CPU projection precision: f32, q8, or q4")
	qwen4Head := fs.String("qwen4-vocab-head", "cpu", "Qwen4 vocabulary projection backend: cpu, gpu, cuda, metal, or vulkan (resident Q4)")
	qwen4Prefill := fs.Int("qwen4-prefill-block", 1, fmt.Sprintf("Qwen4 prompt tokens per expert batch: 1 to %d (requires resident TQ3 above 1)", backend.MaxResidentExpertPrefillBlock))
	qwen4ExpertTile := fs.Int("qwen4-prefill-expert-tile", 4, "routed tokens that share a TQ3 prefill weight tile: 4, 8, or 16")
	qwen4DeltaPrefill := fs.String("qwen4-delta-prefill", "cpu", "Qwen4 DeltaNet prompt block backend: cpu, gpu, cuda, metal, or vulkan")
	qwen4ResidualPrefill := fs.String("qwen4-residual-prefill", "cpu", "Qwen4 residual mixing prompt backend: cpu, gpu, cuda, metal, or vulkan")
	qwen4IndexedPrefill := fs.String("qwen4-indexed-prefill", "cpu", "Qwen4 indexed attention prompt backend: cpu, gpu, cuda, metal, or vulkan")
	qwen4DenseDecode := fs.String("qwen4-dense-decode", "cpu", "Qwen4 dense decode backend: cpu, gpu, cuda, metal, or vulkan")
	qwen4Shared := fs.String("qwen4-shared-experts", "cpu", "Qwen4 shared expert backend: cpu or resident BF16 gpu/cuda/metal/vulkan")
	qwen4RouterPrefill := fs.String("qwen4-router-prefill", "cpu", "Qwen4 block router projection backend: cpu or resident BF16 gpu/cuda/metal/vulkan")
	qwen4RouterDecode := fs.String("qwen4-router-decode", "cpu", "Qwen4 decode router backend: cpu, gpu, cuda, metal, or vulkan with resident layers")
	qwen4DecodeGraph := fs.Bool("qwen4-decode-graph", false, "replay the resident Qwen4 GPU decode stack as a graph/command buffer")
	qwen4DeviceReadout := fs.Bool("qwen4-device-readout", false, "select greedy/top-K tokens on device inside the resident Qwen4 decode stack")
	qwen4PromptLookup := fs.Bool("qwen4-prompt-lookup", false, "verify request-local token repeats with resident Qwen4 greedy decoding")
	qwen4MTPCache := fs.String("qwen4-mtp-cache", "", "draft greedy completions with the stock Qwen4 MTP layer prepared in this cache")
	qwen4MTPTokens := fs.Int("qwen4-mtp-tokens", 1, "maximum draft tokens per stock Qwen4 MTP verification block")
	qwen4DFlashDir := fs.String("qwen4-dflash-dir", "", "draft greedy completions with a DFlash2 block-diffusion checkpoint directory (config.json + model.safetensors)")
	qwen4DFlashFormat := fs.String("qwen4-dflash-format", "bf16", "DFlash2 backbone weight precision: bf16, q4mlp, q4, nvfp4, nvfp4mlp, or nvfp4q4")
	qwen4DFlashBlock := fs.Int("qwen4-dflash-block", 0, "override DFlash2 verification block size (0 uses checkpoint block_size, e.g. 8)")
	qwen4DFlashAdaptive := fs.String("qwen4-dflash-adaptive", "auto", "adaptive DFlash2 block width + confidence early-trim: auto (on when block=0), true, or false")
	qwen4DFlashVocabLimit := fs.Int("qwen4-dflash-vocab-limit", 0, "shortlist top-N vocab rows for DFlash2 draft head (0 keeps full vocabulary)")
	qwen4DFlashTree := fs.String("qwen4-dflash-tree", "off", "DFlash2 1-fork / 2-branch speculative tree verification: off, auto, or 1fork")
	qwen4DFlashPromptLookup := fs.Bool("qwen4-dflash-prompt-lookup", true, "bypass DFlash2 drafting with 0ms prompt-lookup when >= 4 tokens match")
	qwen4SharedFormat := fs.String("qwen4-shared-format", "bf16", "resident Qwen4 shared expert weight format: bf16, q4, or nvfp4")
	qwen4BatchDFlash := fs.Bool("qwen4-batch-dflash", false, "enable round-robin DFlash2 speculation across concurrent active scheduler requests")
	qwen4PLEWorkers := fs.Int("qwen4-ple-prefetch-workers", 0, "prefetch missing Qwen4 n-gram rows in parallel (0 disables it)")
	qwen4ResidentPrefill := fs.String("qwen4-resident-prefill", "cpu", "Qwen4 fresh prompt prefill: cpu orchestration or gpu/cuda/metal/vulkan resident prompt state")
	qwen4PrefixCache := fs.Int("qwen4-prefix-cache-mib", 0, "host MiB for Qwen4 prompt-state reuse (0 disables it)")
	qwen4MaxBatch := fs.Int("qwen4-max-batch", 0, "maximum concurrent Qwen4 decode sequences (0 = auto up to backend limit, 1 = serial)")
	qwen4FP16State := fs.String("qwen4-fp16-state", "", "FP16 decode state storage: off, kv, delta, or all (empty keeps env/default)")
	qwen4KVFormat := fs.String("qwen4-kv-format", "", "Qwen4 GPU KV cache quantization format: fp32, fp16, q8, or q4 (empty keeps env/default)")
	qwen4EmbeddingCache := fs.Int("qwen4-embedding-cache-mib", 0, "host MiB for immutable Qwen4 token and PLE embedding rows")
	qwen4Device := fs.Int("qwen4-device", 0, "CUDA device ordinal for Qwen4 experts")
	qwen4Norm := fs.Int("qwen4-tq3-norm-bytes", 0, "TQ3 norm storage: 0 chooses by free VRAM, 1 uses 8-bit log norms, 4 uses FP32")
	qwen4ExpertUVALayers := fs.Int("qwen4-expert-uva-layers", -1, "CUDA routed expert layers to place in pinned-host UVA zero-copy memory (-1 = auto when free VRAM headroom < 3.875 GiB, 0 = all VRAM, N = last N layers)")
	qwen4ExpertUVABanks := fs.Int("qwen4-expert-uva-banks", 0, "CUDA routed expert banks (102.8 MiB down / 205.5 MiB gate in TQ3) to spill down-first into pinned-host UVA memory (0 = use --qwen4-expert-uva-layers)")
	qwen4Profile := fs.String("qwen4-profile", "auto", "Qwen4 GPU preset: auto, resident, or conservative")
	qwen4DefaultTTC := fs.String("qwen4-default-ttc", "", "default Qwen4 TTC profile on base alias: off, auto, think, max, best_of_n:N[:verifier], tree_search:N[:verifier], or adaptive:N[:threshold]")
	qwen4AdaptiveEntropy := fs.Float64("qwen4-adaptive-entropy", eosruntime.DefaultQwen4AdaptiveEntropyThreshold, "Shannon entropy threshold (nats) for adaptive TTC mid-stream D2D escalation")
	warmup := fs.Bool("warmup", true, "warm up models before accepting HTTP requests")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("usage: eos serve [--model alias|name=path.mll]... [--lm alias|name=path.mll]... [--models-dir dir] [--default-model alias] [--listen 127.0.0.1:8080] [--unix /tmp/eos.sock]")
	}
	if strings.TrimSpace(*listenAddr) == "" && strings.TrimSpace(*unixSock) == "" {
		return fmt.Errorf("at least one of --listen or --unix must be non-empty")
	}
	if strings.TrimSpace(*bundlePath) != "" {
		lb, err := eosruntime.LoadConsumerBundle(*bundlePath)
		if err != nil {
			return fmt.Errorf("load --bundle: %w", err)
		}
		lmAlias := lb.Manifest.Name
		if lmAlias == "" {
			lmAlias = strings.TrimSuffix(filepath.Base(lb.BaseModelPath), filepath.Ext(lb.BaseModelPath))
		}
		lmSpecs = append(lmSpecs, lmAlias+"="+lb.BaseModelPath)
		if lb.EmbedderPath != "" {
			embAlias := strings.TrimSuffix(filepath.Base(lb.EmbedderPath), filepath.Ext(lb.EmbedderPath))
			modelSpecs = append(modelSpecs, embAlias+"="+lb.EmbedderPath)
		}
		if *needleIndexPath == "" && lb.NeedleIndexPath != "" {
			*needleIndexPath = lb.NeedleIndexPath
		}
		if !*hostOnly && *lmBackend == "" && lb.Manifest.Runtime.HostOnly {
			*hostOnly = true
		}
		if *defaultModel == "" {
			*defaultModel = lmAlias
		}
	}
	qwen4Backend := ""
	qwen4HostOnly := *hostOnly || strings.EqualFold(strings.TrimSpace(*lmBackend), "cpu")
	if *qwen4Cache != "" {
		resolved, err := resolveQwen4Backend(*lmBackend, *hostOnly, runtime.GOOS, nil)
		if err != nil {
			return err
		}
		qwen4Backend = resolved
		qwen4HostOnly = resolved == "cpu"
	}
	var qwen4Checkpoint qwen4checkpoint.Checkpoint
	if *qwen4Cache != "" {
		checkpoint, err := qwen4checkpoint.Resolve(*qwen4CheckpointName)
		if err != nil {
			return err
		}
		qwen4Checkpoint = checkpoint
	} else if *qwen4CheckpointName != "stock" {
		return fmt.Errorf("--qwen4-checkpoint requires --qwen4-cache")
	}
	if *qwen4Cache == "" && *qwen4Head != "cpu" {
		return fmt.Errorf("--qwen4-vocab-head requires --qwen4-cache")
	}
	if *qwen4Cache == "" && *qwen4Prefill != 1 {
		return fmt.Errorf("--qwen4-prefill-block requires --qwen4-cache")
	}
	if *qwen4ExpertTile != 4 && *qwen4ExpertTile != 8 && *qwen4ExpertTile != 16 {
		return fmt.Errorf("--qwen4-prefill-expert-tile must be 4, 8, or 16")
	}
	if *qwen4ExpertTile != 4 && (*qwen4Cache == "" || *qwen4Prefill < 2) {
		return fmt.Errorf("--qwen4-prefill-expert-tile 8 or 16 requires Qwen4 block prefill")
	}
	if *qwen4Cache == "" && (*qwen4DeltaPrefill != "cpu" || *qwen4ResidualPrefill != "cpu" || *qwen4IndexedPrefill != "cpu") {
		return fmt.Errorf("Qwen4 dense prefill flags require --qwen4-cache")
	}
	if *qwen4Cache == "" && *qwen4DenseDecode != "cpu" {
		return fmt.Errorf("--qwen4-dense-decode requires --qwen4-cache")
	}
	if *qwen4Cache == "" && *qwen4Shared != "cpu" {
		return fmt.Errorf("--qwen4-shared-experts requires --qwen4-cache")
	}
	if *qwen4Cache == "" && *qwen4RouterPrefill != "cpu" {
		return fmt.Errorf("--qwen4-router-prefill requires --qwen4-cache")
	}
	if *qwen4Cache == "" && *qwen4RouterDecode != "cpu" {
		return fmt.Errorf("--qwen4-router-decode requires --qwen4-cache")
	}
	if *qwen4DecodeGraph && (*qwen4Cache == "" || !isQwen4GPUStage(*qwen4RouterDecode)) {
		return fmt.Errorf("--qwen4-decode-graph requires --qwen4-cache and --qwen4-router-decode gpu/cuda/metal/vulkan")
	}
	if *qwen4DeviceReadout && (!*qwen4DecodeGraph || !isQwen4GPUStage(*qwen4Head)) {
		return fmt.Errorf("--qwen4-device-readout requires --qwen4-decode-graph and --qwen4-vocab-head gpu/cuda/metal/vulkan")
	}
	profileModeEarly := strings.ToLower(strings.TrimSpace(*qwen4Profile))
	allStagesDefaultEarly := *qwen4Head == "cpu" && *qwen4Shared == "cpu" && *qwen4RouterPrefill == "cpu" &&
		*qwen4DeltaPrefill == "cpu" && *qwen4ResidualPrefill == "cpu" && *qwen4IndexedPrefill == "cpu" &&
		*qwen4DenseDecode == "cpu" && *qwen4RouterDecode == "cpu" && *qwen4ResidentPrefill == "cpu" &&
		*qwen4Prefill <= 1
	willPromoteResident := *qwen4Cache != "" && !qwen4HostOnly && *qwen4Storage == "gpu" &&
		strings.EqualFold(*qwen4Packing, "tq3") && strings.EqualFold(*qwen4Dense, "q4") &&
		profileModeEarly != "conservative" &&
		(profileModeEarly == "resident" || (allStagesDefaultEarly && (profileModeEarly == "auto" || qwen4Backend == "metal" || qwen4Backend == "vulkan")))
	effDeviceReadout := *qwen4DeviceReadout || willPromoteResident
	effResidentPrefill := isQwen4GPUStage(*qwen4ResidentPrefill) || willPromoteResident
	effPrefillBlock := *qwen4Prefill
	if willPromoteResident && effPrefillBlock < 2 {
		effPrefillBlock = 64
	}
	if *qwen4PromptLookup && (!effDeviceReadout || !effResidentPrefill || *qwen4PrefixCache > 0) {
		return fmt.Errorf("--qwen4-prompt-lookup requires GPU resident prefill, device readout, and a disabled prompt-state cache")
	}
	if *qwen4MTPCache != "" {
		if *qwen4PromptLookup || *qwen4DFlashDir != "" || !effDeviceReadout || !effResidentPrefill || *qwen4PrefixCache > 0 ||
			*qwen4MTPTokens < 1 || *qwen4MTPTokens > backend.Qwen4MaxDraftTokens || effPrefillBlock <= *qwen4MTPTokens {
			return fmt.Errorf("stock Qwen4 MTP requires resident greedy readout, disabled prefix caching, prompt lookup, and DFlash2, and a draft width below the prefill block size (1–%d)", backend.Qwen4MaxDraftTokens)
		}
	} else {
		*qwen4MTPTokens = 0
	}
	sharedFmt := strings.ToLower(strings.TrimSpace(*qwen4SharedFormat))
	if sharedFmt != "bf16" && sharedFmt != "q4" && sharedFmt != "nvfp4" {
		return fmt.Errorf("--qwen4-shared-format must be bf16, q4, or nvfp4")
	}
	dfTreeMode := strings.ToLower(strings.TrimSpace(*qwen4DFlashTree))
	if dfTreeMode != "" && dfTreeMode != "off" && dfTreeMode != "auto" && dfTreeMode != "1fork" {
		return fmt.Errorf("--qwen4-dflash-tree must be off, auto, or 1fork")
	}
	if *qwen4DFlashVocabLimit < 0 {
		return fmt.Errorf("--qwen4-dflash-vocab-limit must be >= 0")
	}
	if *qwen4DFlashDir != "" {
		if *qwen4PromptLookup || !effDeviceReadout || !effResidentPrefill {
			return fmt.Errorf("--qwen4-dflash-dir requires GPU resident prefill, device greedy readout, and disabled --qwen4-prompt-lookup")
		}
		if *qwen4DFlashBlock < 0 || *qwen4DFlashBlock > backend.Qwen4MaxDraftTokens+1 || (*qwen4DFlashBlock == 1) {
			return fmt.Errorf("--qwen4-dflash-block must be 0 or between 2 and %d", backend.Qwen4MaxDraftTokens+1)
		}
		dfFmt := strings.ToLower(strings.TrimSpace(*qwen4DFlashFormat))
		if dfFmt != "q4" && dfFmt != "q4mlp" && dfFmt != "bf16" && dfFmt != "nvfp4" && dfFmt != "nvfp4mlp" && dfFmt != "nvfp4q4" {
			return fmt.Errorf("--qwen4-dflash-format must be bf16, q4mlp, q4, nvfp4, nvfp4mlp, or nvfp4q4")
		}
		dfAdapt := strings.ToLower(strings.TrimSpace(*qwen4DFlashAdaptive))
		if dfAdapt != "" && dfAdapt != "auto" && dfAdapt != "true" && dfAdapt != "false" {
			return fmt.Errorf("--qwen4-dflash-adaptive must be auto, true, or false")
		}
	}
	if *qwen4PLEWorkers < 0 || *qwen4PLEWorkers > 8 || (*qwen4Cache == "" && *qwen4PLEWorkers != 0) {
		return fmt.Errorf("--qwen4-ple-prefetch-workers requires --qwen4-cache and a worker count between 0 and 8")
	}
	if *qwen4Cache == "" && *qwen4ResidentPrefill != "cpu" {
		return fmt.Errorf("--qwen4-resident-prefill requires --qwen4-cache")
	}
	if *qwen4PrefixCache < 0 || *qwen4PrefixCache > math.MaxInt>>20 {
		return fmt.Errorf("invalid --qwen4-prefix-cache-mib")
	}
	if *qwen4EmbeddingCache < 0 || *qwen4EmbeddingCache > math.MaxInt>>20 || (*qwen4Cache == "" && *qwen4EmbeddingCache != 0) {
		return fmt.Errorf("--qwen4-embedding-cache-mib requires --qwen4-cache and a valid host MiB budget")
	}
	if *qwen4Cache == "" && *qwen4PrefixCache != 0 {
		return fmt.Errorf("--qwen4-prefix-cache-mib requires --qwen4-cache")
	}
	if *qwen4MaxBatch < 0 || *qwen4MaxBatch > 16 || (*qwen4Cache == "" && *qwen4MaxBatch != 0) {
		return fmt.Errorf("--qwen4-max-batch requires --qwen4-cache and a value between 0 and 16")
	}
	fp16StateMode := strings.ToLower(strings.TrimSpace(*qwen4FP16State))
	if fp16StateMode != "" {
		if *qwen4Cache == "" {
			return fmt.Errorf("--qwen4-fp16-state requires --qwen4-cache")
		}
		switch fp16StateMode {
		case "off", "kv", "delta", "all":
		default:
			return fmt.Errorf("--qwen4-fp16-state must be off, kv, delta, or all")
		}
	}
	var kvFormatMode backend.Qwen4KVFormat
	if rawKV := strings.TrimSpace(*qwen4KVFormat); rawKV != "" {
		if *qwen4Cache == "" {
			return fmt.Errorf("--qwen4-kv-format requires --qwen4-cache")
		}
		parsedKV, err := backend.ParseQwen4KVFormat(rawKV)
		if err != nil {
			return fmt.Errorf("invalid --qwen4-kv-format: %w", err)
		}
		kvFormatMode = parsedKV
	}
	qwen4ProfileMode := strings.ToLower(strings.TrimSpace(*qwen4Profile))
	switch qwen4ProfileMode {
	case "", "auto", "resident", "conservative":
	default:
		return fmt.Errorf("--qwen4-profile must be auto, resident, or conservative")
	}
	if strings.TrimSpace(*qwen4DefaultTTC) != "" {
		if *qwen4Cache == "" {
			return fmt.Errorf("--qwen4-default-ttc requires --qwen4-cache")
		}
		if _, err := eosruntime.ParseQwen4DefaultTTC(*qwen4DefaultTTC, *qwen4AdaptiveEntropy); err != nil {
			return err
		}
	}
	if *qwen4AdaptiveEntropy <= 0 {
		return fmt.Errorf("--qwen4-adaptive-entropy must be > 0")
	}

	dir := *modelsDir
	if dir == "" {
		dir = eosruntime.DefaultModelsDir()
	}

	ctx := context.Background()
	resolvedModels := map[string]string{}
	resolvedLMs := map[string]string{}
	upstreams := make(map[string]string, len(upstreamSpecs))
	for _, spec := range upstreamSpecs {
		alias, address, ok := strings.Cut(spec, "=")
		alias, address = strings.TrimSpace(alias), strings.TrimSpace(address)
		if !ok || alias == "" || address == "" {
			return fmt.Errorf("--lm-upstream expects alias=http://127.0.0.1:port")
		}
		if _, dup := upstreams[alias]; dup {
			return fmt.Errorf("duplicate upstream LM alias %q", alias)
		}
		upstreams[alias] = address
	}
	if len(modelSpecs) == 0 && len(lmSpecs) == 0 && len(upstreams) == 0 && *qwen4Cache == "" {
		installed, err := eosruntime.ListInstalledModels(ctx, dir)
		if err != nil {
			return err
		}
		if len(installed) == 0 {
			return fmt.Errorf("no --model or --lm specified and no installed models found in %s (run `eos pull arctic-xs-q8` first)", dir)
		}
		for _, m := range installed {
			if m.Kind == eosruntime.ModelKindPretrainedLM {
				resolvedLMs[m.Alias] = m.Path
			} else {
				resolvedModels[m.Alias] = m.Path
			}
		}
	} else {
		for _, spec := range modelSpecs {
			alias, path, err := parseServeModelSpec(spec, dir)
			if err != nil {
				return err
			}
			resolvedModels[alias] = path
		}
		for _, spec := range lmSpecs {
			alias, path, err := parseServeModelSpec(spec, dir)
			if err != nil {
				return err
			}
			if _, dup := resolvedModels[alias]; dup {
				return fmt.Errorf("duplicate model alias %q across --model and --lm", alias)
			}
			resolvedLMs[alias] = path
		}
	}

	opened := make(map[string]eosruntime.Embedder, len(resolvedModels))
	openedLMs := make(map[string]*eosruntime.PretrainedLMPackage, len(resolvedLMs))
	openedQwen4 := make(map[string]eosruntime.Qwen4ServerModel)
	closeOpened := func() {
		for _, emb := range opened {
			_ = emb.Close()
		}
		for _, pkg := range openedLMs {
			if pkg != nil && pkg.Model != nil {
				pkg.Model.Close()
			}
		}
		for _, model := range openedQwen4 {
			if model.CloseDevice != nil {
				_ = model.CloseDevice()
			}
		}
	}
	openOpts := []eosruntime.OpenEmbedderOption{
		eosruntime.WithMaxLength(*maxLength),
		eosruntime.WithBatchSize(*batchSize),
	}
	if *hostOnly {
		openOpts = append(openOpts, eosruntime.WithHostOnly())
	}
	for alias, path := range resolvedModels {
		emb, err := eosruntime.OpenEmbedder(ctx, path, openOpts...)
		if err != nil {
			closeOpened()
			return fmt.Errorf("open model %q (%s): %w", alias, path, err)
		}
		opened[alias] = emb
	}
	for alias, path := range resolvedLMs {
		pkg, err := eosruntime.LoadPretrainedLMPackage(path)
		if err != nil {
			closeOpened()
			return fmt.Errorf("open lm %q (%s): %w", alias, path, err)
		}
		if err := selectLMBackend(pkg.Model, *lmBackend, *hostOnly); err != nil {
			pkg.Model.Close()
			closeOpened()
			return fmt.Errorf("enable backend for lm %q: %w", alias, err)
		}
		openedLMs[alias] = pkg
	}

	if *qwen4Cache != "" {
		alias := qwen4Checkpoint.Alias
		if opened[alias] != nil || openedLMs[alias] != nil || upstreams[alias] != "" {
			closeOpened()
			return fmt.Errorf("duplicate Qwen4 alias %q", alias)
		}
		model, err := openQwen4ServeModel(ctx, qwen4Checkpoint, *qwen4Cache, *qwen4Packing, *qwen4Storage, *qwen4Dense, *qwen4Head,
			*qwen4Device, *maxLength, *qwen4Norm, qwen4PrefillConfig{block: *qwen4Prefill, expertTile: *qwen4ExpertTile, delta: *qwen4DeltaPrefill,
				residual: *qwen4ResidualPrefill, indexed: *qwen4IndexedPrefill, decode: *qwen4DenseDecode, shared: *qwen4Shared,
				sharedFormat: sharedFmt,
				router:       *qwen4RouterPrefill, routerDecode: *qwen4RouterDecode, resident: *qwen4ResidentPrefill,
				decodeGraph: *qwen4DecodeGraph, deviceReadout: *qwen4DeviceReadout, promptLookup: *qwen4PromptLookup,
				mtpCache: *qwen4MTPCache, mtpTokens: *qwen4MTPTokens,
				dflashDir: *qwen4DFlashDir, dflashFormat: strings.ToLower(strings.TrimSpace(*qwen4DFlashFormat)),
				dflashBlock: *qwen4DFlashBlock, dflashAdaptive: strings.ToLower(strings.TrimSpace(*qwen4DFlashAdaptive)),
				dflashVocabLimit: *qwen4DFlashVocabLimit, dflashTree: dfTreeMode, dflashPromptLookup: *qwen4DFlashPromptLookup, batchDFlash: *qwen4BatchDFlash,
				hostOnly: qwen4HostOnly, gpuBackend: qwen4Backend, profile: qwen4ProfileMode, pleWorkers: *qwen4PLEWorkers,
				embeddingCacheBytes: *qwen4EmbeddingCache << 20, expertUVALayers: *qwen4ExpertUVALayers, expertUVABanks: *qwen4ExpertUVABanks})
		if err != nil {
			closeOpened()
			return err
		}
		model.PromptCacheBytes = *qwen4PrefixCache << 20
		model.MaxBatch = *qwen4MaxBatch
		model.DefaultTTC = strings.TrimSpace(*qwen4DefaultTTC)
		model.AdaptiveEntropyThreshold = *qwen4AdaptiveEntropy
		effectiveFP16 := fp16StateMode
		if effectiveFP16 == "" && strings.TrimSpace(os.Getenv("EOS_QWEN4_FP16_STATE")) == "" && qwen4ProfileMode == "resident" {
			effectiveFP16 = "all"
		}
		switch effectiveFP16 {
		case "off":
			model.Decoder.SetFP16State(false, false)
		case "kv":
			model.Decoder.SetFP16State(true, false)
		case "delta":
			model.Decoder.SetFP16State(false, true)
		case "all":
			model.Decoder.SetFP16State(true, true)
		}
		if kvFormatMode != "" {
			if err := model.Decoder.SetKVFormat(kvFormatMode); err != nil {
				closeOpened()
				return fmt.Errorf("configure --qwen4-kv-format: %w", err)
			}
		}
		if model.Decoder.SupportsSparseIndexer() {
			kvFmt := model.Decoder.KVFormat()
			kvKiBPerTok := float64(10*2*2*kvFmt.HeadBytes(256)+10*128/4*2) / 1024.0
			fmt.Fprintf(os.Stderr, "Qwen4 resident context: max=%d tokens, kv_format=%s (%.2f KiB/tok), gpu_sparse_indexer=true\n",
				model.Decoder.MaxResidentContext(), kvFmt, kvKiBPerTok)
		}
		openedQwen4[alias] = model
	}

	var delegateEng *eosruntime.DelegateEngine
	if idxPath := strings.TrimSpace(*needleIndexPath); idxPath != "" {
		reg, err := eosruntime.LoadNeedleIndex(idxPath)
		if err != nil {
			closeOpened()
			return fmt.Errorf("load needle index %q: %w", idxPath, err)
		}
		var routeEmb eosruntime.Embedder
		if *defaultModel != "" {
			if emb, ok := opened[*defaultModel]; ok {
				routeEmb = emb
			}
		}
		if routeEmb == nil && len(opened) > 0 {
			aliases := make([]string, 0, len(opened))
			for a := range opened {
				aliases = append(aliases, a)
			}
			sort.Strings(aliases)
			routeEmb = opened[aliases[0]]
		}

		// Prefer Qwen4 resident engine when --qwen4-cache is active (works across CUDA, Metal 4, and Vulkan 1.1)
		// unless --default-model explicitly selects a legacy .mll --lm model.
		var qwen4Target *eosruntime.Qwen4ServerModel
		if len(openedQwen4) > 0 {
			if *defaultModel != "" {
				if qm, ok := openedQwen4[*defaultModel]; ok {
					qwen4Target = &qm
				}
			}
			if qwen4Target == nil && (*defaultModel == "" || openedLMs[*defaultModel] == nil) {
				aliases := make([]string, 0, len(openedQwen4))
				for a := range openedQwen4 {
					aliases = append(aliases, a)
				}
				sort.Strings(aliases)
				qm := openedQwen4[aliases[0]]
				qwen4Target = &qm
			}
		}
		if qwen4Target != nil {
			delegateEng, err = eosruntime.NewDelegateEngine(eosruntime.DelegateEngineConfig{
				Qwen4Model: qwen4Target.Decoder,
				Tokenizer:  qwen4Target.Tokenizer,
				Registry:   reg,
				Embedder:   routeEmb,
			})
			if err != nil {
				closeOpened()
				return fmt.Errorf("init Qwen4 delegate engine: %w", err)
			}
			defer delegateEng.Close()
		} else {
			var basePkg *eosruntime.PretrainedLMPackage
			if *defaultModel != "" {
				if p, ok := openedLMs[*defaultModel]; ok {
					basePkg = p
				}
			}
			if basePkg == nil && len(openedLMs) > 0 {
				aliases := make([]string, 0, len(openedLMs))
				for a := range openedLMs {
					aliases = append(aliases, a)
				}
				sort.Strings(aliases)
				basePkg = openedLMs[aliases[0]]
			}
			if basePkg == nil {
				closeOpened()
				return fmt.Errorf("--needle-index requires at least one --lm or --qwen4-cache model to run surgical delegation")
			}
			if _, portable := basePkg.Model.PortableDecoderStats(); portable {
				closeOpened()
				return fmt.Errorf("--needle-index requires CPU or CUDA for legacy .mll LoRA adapters")
			}
			delegateEng, err = eosruntime.NewDelegateEngine(eosruntime.DelegateEngineConfig{
				Model:     basePkg.Model,
				Tokenizer: basePkg.Tokenizer,
				Registry:  reg,
				Embedder:  routeEmb,
				UseCUDA:   basePkg.Model.BackendName() == "cuda",
			})
			if err != nil {
				closeOpened()
				return fmt.Errorf("init delegate engine: %w", err)
			}
			defer delegateEng.Close()
		}
	}
	embedSrv, err := eosruntime.NewEmbedServer(ctx, eosruntime.EmbedServerConfig{
		Models:       opened,
		LMs:          openedLMs,
		Qwen4LMs:     openedQwen4,
		UpstreamLMs:  upstreams,
		Delegate:     delegateEng,
		DefaultModel: *defaultModel,
		MaxBatchSize: *batchSize,
		MaxBatchWait: *maxBatchWait,
		Warmup:       *warmup,
	})
	if err != nil {
		closeOpened()
		return err
	}
	defer embedSrv.Close()

	modelAliases := make([]string, 0, len(opened))
	for alias := range opened {
		modelAliases = append(modelAliases, alias)
	}
	sort.Strings(modelAliases)
	lmSummary := make([]string, 0, len(openedLMs)+len(upstreams))
	for alias, pkg := range openedLMs {
		lmSummary = append(lmSummary, fmt.Sprintf("%s(%s)", alias, pkg.Model.BackendName()))
	}
	for alias := range upstreams {
		lmSummary = append(lmSummary, alias+"(upstream_openai)")
	}
	for alias, model := range openedQwen4 {
		lmSummary = append(lmSummary, fmt.Sprintf("%s(%s,%s)", alias, model.ActiveBackend, model.Packing))
	}
	sort.Strings(lmSummary)

	httpSrv := &http.Server{
		Handler:           embedSrv.Handler(),
		ReadHeaderTimeout: 10 * time.Second,
	}

	var listeners []net.Listener
	if addr := strings.TrimSpace(*listenAddr); addr != "" {
		ln, err := net.Listen("tcp", addr)
		if err != nil {
			return fmt.Errorf("listen %s: %w", addr, err)
		}
		listeners = append(listeners, ln)
		fmt.Fprintf(os.Stderr, "eos serve HTTP listening on http://%s (models=%d %v lms=%d %v default=%s)\n",
			ln.Addr().String(), len(opened), modelAliases, len(lmSummary), lmSummary, *defaultModel)
	}
	if sock := strings.TrimSpace(*unixSock); sock != "" {
		_ = os.Remove(sock)
		if err := os.MkdirAll(filepath.Dir(sock), 0o755); err != nil {
			return fmt.Errorf("unix socket dir: %w", err)
		}
		ln, err := net.Listen("unix", sock)
		if err != nil {
			return fmt.Errorf("listen unix %s: %w", sock, err)
		}
		defer os.Remove(sock)
		listeners = append(listeners, ln)
		fmt.Fprintf(os.Stderr, "eos serve unix listening on %s\n", sock)
	}

	errCh := make(chan error, len(listeners))
	for _, ln := range listeners {
		l := ln
		go func() {
			if err := httpSrv.Serve(l); err != nil && !errors.Is(err, http.ErrServerClosed) {
				errCh <- err
			} else {
				errCh <- nil
			}
		}()
	}

	sigCh := make(chan os.Signal, 2)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
	select {
	case <-sigCh:
		fmt.Fprintln(os.Stderr, "eos serve shutting down...")
	case serveErr := <-errCh:
		if serveErr != nil {
			return serveErr
		}
	}

	shutCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	return httpSrv.Shutdown(shutCtx)
}
