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

	"m31labs.dev/eos/internal/eosserve"
	"m31labs.dev/eos/internal/moecheckpoint"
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

// reorderServeArgs moves positional targets after flags so both
// `eos serve <dir> --listen ...` and `eos serve --listen ... <dir>` work.
func reorderServeArgs(fs *flag.FlagSet, args []string) []string {
	var flags, pos []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--" {
			pos = append(pos, args[i:]...)
			break
		}
		if strings.HasPrefix(a, "-") && a != "-" {
			flags = append(flags, a)
			name := strings.TrimLeft(a, "-")
			if eq := strings.IndexByte(name, '='); eq >= 0 {
				continue
			}
			f := fs.Lookup(name)
			isBool := false
			if f != nil {
				if bf, ok := f.Value.(interface{ IsBoolFlag() bool }); ok && bf.IsBoolFlag() {
					isBool = true
				}
			}
			if !isBool && i+1 < len(args) {
				i++
				flags = append(flags, args[i])
			}
		} else {
			pos = append(pos, a)
		}
	}
	return append(flags, pos...)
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
	var embedLoraPaths csvStringFlag
	fs.Var(&modelSpecs, "model", "embedder model spec: <alias|path.mll> or <name=alias|path.mll> (repeatable)")
	head := fs.String("projection-head", "", "sealed .mll projection head for a single explicit embedder")
	fs.Var(&embedLoraPaths, "lora", "optional .needle LoRA adapter path for decoder embedders (repeatable or comma-separated)")
	fs.Var(&lmSpecs, "lm", "causal LM spec: <alias|path.mll> or <name=alias|path.mll> (repeatable)")
	fs.Var(&upstreamSpecs, "lm-upstream", "local OpenAI LM as alias=http://127.0.0.1:port (repeatable)")
	modelsDir := fs.String("models-dir", "", "optional directory of .mll models to auto-load when --model and --lm are omitted")
	defaultModel := fs.String("default-model", "", "default model alias when request omits model")
	listenAddr := fs.String("listen", "127.0.0.1:8080", "TCP HTTP listen address (empty to disable TCP when --unix is set)")
	unixSock := fs.String("unix", "", "optional Unix domain socket path")
	batchSize := fs.Int("batch-size", 64, "maximum microbatch size per forward pass")
	embeddingCacheMiB := fs.Int64("embedding-cache-mib", 0, "shared memory budget in MiB for repeated embedding inputs (0 disables caching)")
	maxBatchWait := fs.Duration("max-batch-wait", 0, "optional coalescing wait window after an idle arrival before dispatching")
	maxLength := fs.Int("max-length", 0, "optional max sequence length override")
	needleIndexPath := fs.String("needle-index", "", "optional needle.idx path to enable POST /v1/delegate and GET /v1/needles")
	bundlePath := fs.String("bundle", "", "optional attested consumer bundle directory (loads base LM, embedder, needle index, and hardware defaults)")
	hostOnly := fs.Bool("host-only", false, "force CPU host execution")
	lmBackend := fs.String("lm-backend", "", "require a causal LM backend: auto, cpu, cuda, metal, or vulkan")
	recurrentMoECache := fs.String("recurrent-moe-cache", "", "serve the selected RecurrentMoE checkpoint prepared in this cache")
	recurrentMoECheckpointName := fs.String("recurrent-moe-checkpoint", "", "optional alias label for the served RecurrentMoE checkpoint")
	recurrentMoEModel := fs.String("recurrent-moe-model", "", "optional checkpoint model owner/repo[@rev] for RecurrentMoE")
	recurrentMoERevision := fs.String("recurrent-moe-revision", "", "optional checkpoint revision for RecurrentMoE")
	recurrentMoEPacking := fs.String("recurrent-moe-expert-format", "q4", "prepared RecurrentMoE expert layout: q4 or tq3")
	recurrentMoEStorage := fs.String("recurrent-moe-expert-storage", "gpu", "RecurrentMoE expert bank location: gpu, host, or disk")
	recurrentMoEDense := fs.String("recurrent-moe-dense-format", "q4", "RecurrentMoE CPU projection precision: f32, q8, or q4")
	recurrentMoEHead := fs.String("recurrent-moe-vocab-head", "cpu", "RecurrentMoE vocabulary projection backend: cpu, gpu, cuda, metal, or vulkan (resident Q4)")
	recurrentMoEPrefill := fs.Int("recurrent-moe-prefill-block", 1, fmt.Sprintf("RecurrentMoE prompt tokens per expert batch: 1 to %d (requires resident TQ3 or paged Q4 above 1)", backend.MaxResidentExpertPrefillBlock))
	recurrentMoEExpertTile := fs.Int("recurrent-moe-prefill-expert-tile", 4, "routed tokens that share a CUDA TQ3 prefill weight tile: 4, 8, 16, 32, or 40")
	recurrentMoEDeltaPrefill := fs.String("recurrent-moe-delta-prefill", "cpu", "RecurrentMoE DeltaNet prompt block backend: cpu, gpu, cuda, metal, or vulkan")
	recurrentMoEResidualPrefill := fs.String("recurrent-moe-residual-prefill", "cpu", "RecurrentMoE residual mixing prompt backend: cpu, gpu, cuda, metal, or vulkan")
	recurrentMoEIndexedPrefill := fs.String("recurrent-moe-indexed-prefill", "cpu", "RecurrentMoE indexed attention prompt backend: cpu, gpu, cuda, metal, or vulkan")
	recurrentMoEDenseDecode := fs.String("recurrent-moe-dense-decode", "cpu", "RecurrentMoE dense decode backend: cpu, gpu, cuda, metal, or vulkan")
	recurrentMoEShared := fs.String("recurrent-moe-shared-experts", "cpu", "RecurrentMoE shared expert backend: cpu or resident BF16 gpu/cuda/metal/vulkan")
	recurrentMoERouterPrefill := fs.String("recurrent-moe-router-prefill", "cpu", "RecurrentMoE block router projection backend: cpu or resident BF16 gpu/cuda/metal/vulkan")
	recurrentMoERouterDecode := fs.String("recurrent-moe-router-decode", "cpu", "RecurrentMoE decode router backend: cpu, gpu, cuda, metal, or vulkan with resident layers")
	recurrentMoEDecodeGraph := fs.Bool("recurrent-moe-decode-graph", false, "replay the resident RecurrentMoE GPU decode stack as a graph/command buffer")
	recurrentMoEDeviceReadout := fs.Bool("recurrent-moe-device-readout", false, "select greedy/top-K tokens on device inside the resident RecurrentMoE decode stack")
	recurrentMoEPromptLookup := fs.Bool("recurrent-moe-prompt-lookup", false, "verify request-local token repeats with resident RecurrentMoE greedy decoding")
	recurrentMoEMTPCache := fs.String("recurrent-moe-mtp-cache", "", "draft greedy completions with the stock RecurrentMoE MTP layer prepared in this cache")
	recurrentMoEMTPTokens := fs.Int("recurrent-moe-mtp-tokens", 1, "maximum draft tokens per stock RecurrentMoE MTP verification block")
	recurrentMoEDFlashDir := fs.String("recurrent-moe-dflash-dir", "", "draft greedy completions with a DFlash2 block-diffusion checkpoint directory (config.json + model.safetensors)")
	recurrentMoEDFlashFormat := fs.String("recurrent-moe-dflash-format", "bf16", "DFlash2 backbone weight precision: bf16, q4mlp, q4, nvfp4, nvfp4mlp, or nvfp4q4")
	recurrentMoEDFlashBlock := fs.Int("recurrent-moe-dflash-block", 0, "override DFlash2 verification block size (0 uses checkpoint block_size, e.g. 8)")
	recurrentMoEDFlashAdaptive := fs.String("recurrent-moe-dflash-adaptive", "auto", "adaptive DFlash2 block width + confidence early-trim: auto (on when block=0), true, or false")
	recurrentMoEDFlashVocabLimit := fs.Int("recurrent-moe-dflash-vocab-limit", 0, "shortlist top-N vocab rows for DFlash2 draft head (0 keeps full vocabulary)")
	recurrentMoEDFlashTree := fs.String("recurrent-moe-dflash-tree", "off", "DFlash2 1-fork / 2-branch speculative tree verification: off, auto, or 1fork")
	recurrentMoEDFlashPromptLookup := fs.Bool("recurrent-moe-dflash-prompt-lookup", true, "bypass DFlash2 drafting with 0ms prompt-lookup when >= 4 tokens match")
	recurrentMoESharedFormat := fs.String("recurrent-moe-shared-format", "bf16", "resident RecurrentMoE shared expert weight format: bf16, q4, or nvfp4")
	recurrentMoEBatchDFlash := fs.Bool("recurrent-moe-batch-dflash", false, "enable round-robin DFlash2 speculation across concurrent active scheduler requests")
	recurrentMoEPLEWorkers := fs.Int("recurrent-moe-ple-prefetch-workers", 0, "prefetch missing RecurrentMoE n-gram rows in parallel (0 disables it)")
	recurrentMoEResidentPrefill := fs.String("recurrent-moe-resident-prefill", "cpu", "RecurrentMoE fresh prompt prefill: cpu orchestration or gpu/cuda/metal/vulkan resident prompt state")
	recurrentMoEEvidenceAdapter := fs.String("recurrent-moe-evidence-adapter", "", "trained numeric evidence adapter for serial constrained RecurrentMoE")
	recurrentMoESemanticAdapter := fs.String("recurrent-moe-semantic-adapter", "", "trained string-span copy attention for serial constrained RecurrentMoE")
	recurrentMoETraceIn := fs.String("recurrent-moe-trace-in", "", "offline verified RecurrentMoE teacher trajectories (no server is started)")
	recurrentMoETraceOut := fs.String("recurrent-moe-trace-out", "", "new JSONL file for teacher-forced RecurrentMoE readout states")
	recurrentMoESharedPrefix := fs.Bool("recurrent-moe-shared-prefix", false, "interleave two agents on one persistent resident prefix (requires --recurrent-moe-continuation-cache)")
	recurrentMoEContinuationCache := fs.Bool("recurrent-moe-continuation-cache", false, "move the last resident session to the next matching turn without cloning (serial, requires a positive prefix cache budget)")
	recurrentMoEPrefixCache := fs.Int("recurrent-moe-prefix-cache-mib", 0, "host MiB for RecurrentMoE prompt-state reuse (0 disables it)")
	recurrentMoEMaxBatch := fs.Int("recurrent-moe-max-batch", 0, "maximum concurrent RecurrentMoE decode sequences (0 = auto, serial for paged Q4, 1 = serial)")
	recurrentMoEInterleavePrefill := fs.Bool("recurrent-moe-interleave-prefill", false, "advance active decodes between prompt blocks to shorten stalls at the cost of prompt latency")
	recurrentMoEFP16State := fs.String("recurrent-moe-fp16-state", "", "FP16 decode state storage: off, kv, delta, or all (empty keeps env/default)")
	recurrentMoEKVFormat := fs.String("recurrent-moe-kv-format", "", "RecurrentMoE GPU KV cache quantization format: fp32, fp16, q8, or q4 (empty keeps env/default)")
	recurrentMoEEmbeddingCache := fs.Int("recurrent-moe-embedding-cache-mib", 0, "host MiB for immutable RecurrentMoE token and PLE embedding rows")
	recurrentMoEDevice := fs.Int("recurrent-moe-device", 0, "CUDA device ordinal for RecurrentMoE experts")
	recurrentMoENorm := fs.Int("recurrent-moe-tq3-norm-bytes", 0, "TQ3 norm storage: 0 chooses by free VRAM, 1 uses 8-bit log norms, 4 uses FP32")
	recurrentMoEQ4Policy := fs.String("recurrent-moe-q4-cache-policy", "lru", "Q4 expert eviction: lru or segmented (Kuda, more than 512 slots)")
	recurrentMoEQ4Cache := fs.Int64("recurrent-moe-q4-cache-mib", 0, "CUDA MiB for paging Q4 experts from disk with the resident profile (0 disables paging)")
	recurrentMoEExpertUVALayers := fs.Int("recurrent-moe-expert-uva-layers", -1, "CUDA routed expert layers to place in pinned-host UVA zero-copy memory (-1 = auto when free VRAM headroom < 3.875 GiB, 0 = all VRAM, N = last N layers)")
	recurrentMoEExpertUVABanks := fs.Int("recurrent-moe-expert-uva-banks", 0, "CUDA routed expert banks to spill down-first into pinned-host UVA memory. Compact TQ3 uses 98 MiB per down bank and 196 MiB per gate/up bank. Set 0 to use --recurrent-moe-expert-uva-layers.")
	recurrentMoEProfile := fs.String("recurrent-moe-profile", "auto", "RecurrentMoE GPU preset: auto, resident, or conservative")
	recurrentMoEDefaultTTC := fs.String("recurrent-moe-default-ttc", "", "default RecurrentMoE TTC profile on base alias: off, auto, think, max, best_of_n:N[:verifier], tree_search:N[:verifier], or adaptive:N[:threshold]")
	recurrentMoEAdaptiveEntropy := fs.Float64("recurrent-moe-adaptive-entropy", eosruntime.DefaultRecurrentMoEAdaptiveEntropyThreshold, "Shannon entropy threshold (nats) for adaptive TTC mid-stream D2D escalation")
	moeDirFlag := fs.String("moe-dir", "", "serve a Class 2 LoopedMoE checkpoint directory (config.json + safetensors)")
	moeAliasFlag := fs.String("moe-alias", "", "optional alias label for the --moe-dir checkpoint")
	moeBackendFlag := fs.String("moe-backend", "auto", "LoopedMoE expert backend: auto|cuda|metal|vulkan|cpu")
	moeExpertFormatFlag := fs.String("moe-expert-format", "tq3", "prepared LoopedMoE expert layout: tq3 or q4")
	moeKVFormatFlag := fs.String("moe-kv-format", "fp32", "LoopedMoE KV cache format: fp32, q8, or q4")
	moeNeedleFlag := fs.String("moe-needle", "", "optional .eosn v3 needle adapter for --moe-dir")
	moeNeedleInfillOnly := fs.Bool("moe-needle-infill-only", false, "use --moe-needle only for fill-in-the-middle completions")
	moePrefixCache := fs.Bool("moe-prefix-cache", false, "reuse one Mini prompt prefix across consecutive requests on CPU or CUDA")
	moeSpeculativeFlag := fs.String("moe-speculative", "off", "LoopedMoE speculative decoding: off, prompt, loop, theseus, or auto")
	theseusSkipFlag := fs.String("theseus-skip-layers", "", "comma-separated non-boundary layer indices skipped during Theseus 2.0 drafting")
	dailyPreset := fs.Bool("daily", false, "enable tuned consumer-GPU daily-driver defaults for Aether Mini and/or Aether Max (Q4 KV, TQ3 experts, prefix cache, speculation)")
	vramGB := fs.Float64("vram-gb", 0, "optional VRAM cap in GiB for auto-detected consumer serving (0=auto)")
	hostRAMGB := fs.Float64("host-ram-gb", 0, "optional max host RAM GiB for cold-expert LRU cache (0=auto)")
	kvBits := fs.Int("kv-bits", 0, "attention KV cache bits for unified serving (0=auto, 4, or 16)")
	maxCtx := fs.Int("max-ctx", 0, "maximum context slots for unified serving (0=auto)")
	maxBatch := fs.Int("max-batch", 0, "maximum concurrent continuous batching slots (0=auto)")
	prefillBatch := fs.Int("prefill-batch", 0, "prefill tile batch size for unified serving (0=auto)")
	slotPrefill := fs.Bool("slot-prefill", false, "use batched GPU prompt prefill inside each Glimmer server slot")
	pinSpill := fs.Uint64("pin-spill-mib", 0, "maximum MiB of pinned host RAM for staged layers (0=auto)")
	dflashDir := fs.String("dflash", "", "optional DFlash-2 assistant directory for speculative drafting")
	dflashMode := fs.String("dflash-mode", "auto", "DFlash-2 execution mode: auto|gpu|staged|cpu")
	serveBackend := fs.String("backend", "auto", "preferred backend for unified serving: auto|metal|cuda|cpu")
	expertQuant := fs.String("expert-quant", "", "routed expert quantization for NemotronH/Cascade-3: mlx4 or tq3 (empty=auto)")
	tq3Fit := fs.Bool("tq3-fit", false, "compress minimum middle-layer MLPs to TQ3 Hadamard to fit 52L zero-spill")
	tq3Cache := fs.String("tq3-cache", "", "optional disk path to cache/reload packed TQ3 experts")
	prefixCacheMiB := fs.Int("prefix-cache-mib", 0, "hybrid/KV prefix cache budget in MiB (0=auto, -1=disable)")
	speculative := fs.String("speculative", "auto", "speculative decoding mode: auto|off|prompt|dflash")
	prefillNode := fs.String("prefill-node", os.Getenv("EOS_PREFILL_NODE"), "optional remote prefill node URL for disaggregated serving")
	defaultThinking := fs.Bool("thinking", false, "enable <think> reasoning mode by default for reasoning models")
	includeVision := fs.Bool("include-vision", false, "include vision_tower shards when auto-pulling hf:// repos")
	warmup := fs.Bool("warmup", true, "warm up models before accepting HTTP requests")
	// Preserve existing Qwen4 scripts after generalizing the backend name.
	fs.VisitAll(func(f *flag.Flag) {
		if suffix, ok := strings.CutPrefix(f.Name, "recurrent-moe-"); ok {
			fs.Var(f.Value, "qwen4-"+suffix, "alias for --"+f.Name)
		}
	})
	if err := fs.Parse(reorderServeArgs(fs, args)); err != nil {
		return err
	}
	if *dailyPreset {
		explicit := map[string]bool{}
		fs.Visit(func(f *flag.Flag) {
			explicit[f.Name] = true
			if suffix, ok := strings.CutPrefix(f.Name, "qwen4-"); ok {
				explicit["recurrent-moe-"+suffix] = true
			}
			if suffix, ok := strings.CutPrefix(f.Name, "recurrent-moe-"); ok {
				explicit["qwen4-"+suffix] = true
			}
		})
		if strings.TrimSpace(*moeDirFlag) != "" {
			if !explicit["moe-expert-format"] {
				*moeExpertFormatFlag = "tq3"
			}
			if !explicit["moe-kv-format"] {
				*moeKVFormatFlag = "q4"
			}
			if !explicit["moe-prefix-cache"] {
				*moePrefixCache = true
			}
			if !explicit["moe-speculative"] {
				*moeSpeculativeFlag = "prompt"
			}
		}
		if strings.TrimSpace(*recurrentMoECache) != "" {
			if !explicit["recurrent-moe-expert-format"] {
				*recurrentMoEPacking = "tq3"
			}
			if !explicit["recurrent-moe-expert-storage"] {
				*recurrentMoEStorage = "gpu"
			}
			if !explicit["recurrent-moe-tq3-norm-bytes"] {
				*recurrentMoENorm = 1
			}
			if !explicit["recurrent-moe-profile"] {
				*recurrentMoEProfile = "resident"
			}
			if !explicit["recurrent-moe-kv-format"] {
				*recurrentMoEKVFormat = "q4"
			}
			if !explicit["recurrent-moe-ple-prefetch-workers"] {
				*recurrentMoEPLEWorkers = 4
			}
			if !explicit["recurrent-moe-embedding-cache-mib"] {
				*recurrentMoEEmbeddingCache = 256
			}
			if !explicit["recurrent-moe-prefix-cache-mib"] {
				*recurrentMoEPrefixCache = 2048
			}
			if *recurrentMoEDFlashDir != "" {
				if !explicit["recurrent-moe-dflash-format"] {
					*recurrentMoEDFlashFormat = "nvfp4"
				}
			} else if *recurrentMoEMTPCache == "" && !explicit["recurrent-moe-prompt-lookup"] {
				*recurrentMoEPromptLookup = true
			}
		}
	}
	if *embeddingCacheMiB < 0 || *embeddingCacheMiB > math.MaxInt64>>20 {
		return fmt.Errorf("--embedding-cache-mib must be a non-negative MiB budget that fits in int64 bytes")
	}
	if fs.NArg() > 1 {
		return fmt.Errorf("usage: eos serve [<dir | hf://owner/repo[@rev] | path.mll>] [--model alias|name=path.mll]... [--lm alias|name=path.mll]... [--models-dir dir] [--default-model alias] [--listen 127.0.0.1:8080] [--unix /tmp/eos.sock]")
	}
	var unifiedTarget string
	if fs.NArg() == 1 {
		unifiedTarget = strings.TrimSpace(fs.Arg(0))
	} else if len(modelSpecs) == 1 && len(lmSpecs) == 0 && strings.TrimSpace(*recurrentMoECache) == "" && strings.TrimSpace(*moeDirFlag) == "" && strings.TrimSpace(*bundlePath) == "" {
		cand := strings.TrimSpace(modelSpecs[0])
		if eosruntime.IsHFRef(cand) {
			unifiedTarget = cand
			modelSpecs = nil
		} else if fi, serr := os.Stat(cand); serr == nil && fi.IsDir() {
			unifiedTarget = cand
			modelSpecs = nil
		}
	}
	if unifiedTarget != "" {
		action, info, err := resolveUnifiedServeTarget(context.Background(), unifiedTarget, *modelsDir, *includeVision, os.Stderr)
		if err != nil {
			return err
		}
		switch action {
		case serveRouteGlimmer, serveRouteNemotronH, serveRouteMistral:
			slotPrefillSet := false
			fs.Visit(func(f *flag.Flag) {
				if f.Name == "slot-prefill" {
					slotPrefillSet = true
				}
			})
			opts := eosserve.ServeOptions{
				ListenAddr:      strings.TrimSpace(*listenAddr),
				ModelID:         strings.TrimSpace(*defaultModel),
				Backend:         *serveBackend,
				VRAMCapGiB:      *vramGB,
				HostRAMCapGiB:   *hostRAMGB,
				KVBits:          *kvBits,
				MaxCtx:          *maxCtx,
				PrefillBatch:    *prefillBatch,
				MaxBatch:        *maxBatch,
				ExpertQuant:     *expertQuant,
				TQ3Fit:          *tq3Fit,
				TQ3Cache:        *tq3Cache,
				PrefixCacheMiB:  *prefixCacheMiB,
				Speculative:     *speculative,
				DFlashDir:       *dflashDir,
				DFlashMode:      *dflashMode,
				PrefillNode:     *prefillNode,
				DefaultThinking: *defaultThinking,
				PinSpillMiB:     *pinSpill,
				SlotPrefill:     *slotPrefill,
				SlotPrefillSet:  slotPrefillSet,
			}
			hw := eosserve.DetectHardware(opts.VRAMCapGiB)
			plan := eosserve.PlanConsumerServing(info, hw, opts)
			fmt.Fprintf(os.Stderr, "eos serve: detected %s (%.2f GiB) -> backend=%s residency=%s quant=%s kv=Q%d ctx=%d prefill_b=%d prefix_cache=%dMiB spec=%s\n",
				info.Kind, float64(info.WeightBytes)/(1024.0*1024.0*1024.0),
				plan.Backend, plan.ResidencyMode, plan.ExpertQuant, plan.KVBits, plan.MaxCtx, plan.PrefillBatch, plan.PrefixCacheMiB, plan.Speculative)
			for _, note := range plan.Notes {
				fmt.Fprintf(os.Stderr, "eos serve: auto-tune: %s\n", note)
			}
			ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
			defer stop()
			switch action {
			case serveRouteGlimmer:
				return eosserve.ServeGlimmer(ctx, info, plan, opts, os.Stderr)
			case serveRouteNemotronH:
				eng, oerr := eosserve.OpenNemotronEngine(info.Path, opts.ModelID, plan, opts)
				if oerr != nil {
					return oerr
				}
				defer eng.Close()
				return eosserve.Serve(ctx, opts.ListenAddr, eng, os.Stderr)
			case serveRouteMistral:
				eng, oerr := eosserve.OpenMistralEngine(info.Path, opts.ModelID, plan)
				if oerr != nil {
					return oerr
				}
				defer eng.Close()
				return eosserve.Serve(ctx, opts.ListenAddr, eng, os.Stderr)
			}
		case serveRouteRecurrentMoE:
			*recurrentMoECache = info.Path
			*dailyPreset = true
		case serveRouteLoopedMoE:
			*moeDirFlag = info.Path
			*dailyPreset = true
		case serveRouteMLLLM:
			lmSpecs = append(lmSpecs, info.Path)
		case serveRouteMLLEmbed:
			modelSpecs = append(modelSpecs, info.Path)
		}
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
	// Class 2 LoopedMoE (--moe-dir) pre-detection. Recurrent checkpoints
	// detected here are delegated to the RecurrentMoE serving path below.
	openedLoopedMoE := make(map[string]eosruntime.LoopedMoEServerModel)
	var moeSource *moecheckpoint.Source
	var moeNeedleObj *eosruntime.MoENeedleV3
	var moePacking backend.ExpertPacking
	var moeKVFmt eosruntime.LoopedKVFormat
	var moeSpecCfg eosruntime.LoopedSpeculativeConfig
	moeDirValue := strings.TrimSpace(*moeDirFlag)
	moeAliasValue := strings.TrimSpace(*moeAliasFlag)
	if *moeNeedleInfillOnly && strings.TrimSpace(*moeNeedleFlag) == "" {
		return fmt.Errorf("--moe-needle-infill-only requires --moe-needle")
	}
	moeBackendValue := strings.ToLower(strings.TrimSpace(*moeBackendFlag))
	if *moePrefixCache && moeDirValue == "" {
		return fmt.Errorf("--moe-prefix-cache requires --moe-dir")
	}
	if moeDirValue != "" {
		packing, perr := parseMoEExpertFormat(*moeExpertFormatFlag)
		if perr != nil {
			return fmt.Errorf("invalid --moe-expert-format: %w", perr)
		}
		moePacking = packing
		kvFmt, kerr := parseMoEKVFormat(*moeKVFormatFlag)
		if kerr != nil {
			return fmt.Errorf("invalid --moe-kv-format: %w", kerr)
		}
		moeKVFmt = kvFmt
		specCfg, _, serr := parseMoESpeculative(*moeSpeculativeFlag)
		if serr != nil {
			return fmt.Errorf("invalid --moe-speculative: %w", serr)
		}
		if isTheseusSpecMode(*moeSpeculativeFlag) {
			specCfg.EnableTheseus = true
			specCfg.EnableLoopEarlyExit = true
		}
		if skip, lerr := parseTheseusSkipLayers(*theseusSkipFlag); lerr != nil {
			return lerr
		} else if len(skip) > 0 {
			specCfg.SkipLayers = skip
		}
		moeSpecCfg = specCfg
		if _, rerr := resolveMoEBackend(moeBackendValue, *hostOnly, runtime.GOOS, nil); rerr != nil {
			return rerr
		}
		if moeAliasValue == "" {
			moeAliasValue = filepath.Base(moeDirValue)
		}
		class, derr := moecheckpoint.DetectSourceClass(context.Background(), moecheckpoint.OpenOptions{Dir: moeDirValue})
		if derr != nil {
			return fmt.Errorf("detect --moe-dir %q: %w", moeDirValue, derr)
		}
		if class == eosruntime.InferenceClassRecurrentSparseMoE {
			if *moePrefixCache {
				return fmt.Errorf("--moe-prefix-cache is for Mini, use --recurrent-moe-prefix-cache-mib for Max")
			}
			if strings.TrimSpace(*moeNeedleFlag) != "" {
				return fmt.Errorf("--moe-needle is a LoopedMoE (.eosn v3) adapter; use the RecurrentMoE serving flags for recurrent checkpoints")
			}
			if *recurrentMoECache == "" {
				*recurrentMoECache = moeDirValue
				if strings.TrimSpace(*recurrentMoECheckpointName) == "" {
					*recurrentMoECheckpointName = moeAliasValue
				}
				if strings.TrimSpace(*lmBackend) == "" {
					*lmBackend = moeBackendValue
				}
			} else if strings.TrimSpace(*recurrentMoECache) != moeDirValue {
				return fmt.Errorf("--moe-dir %q detects a RecurrentSparseMoE checkpoint; serve it with --recurrent-moe-cache instead", moeDirValue)
			}
		} else {
			if class != "" && class != eosruntime.InferenceClassLoopedHybridMoE {
				return fmt.Errorf("--moe-dir %q: unsupported inference class %s", moeDirValue, class)
			}
			needle, nerr := loadMoENeedle(*moeNeedleFlag)
			if nerr != nil {
				return nerr
			}
			moeNeedleObj = needle
			source, serr2 := moecheckpoint.OpenLocal(context.Background(), moeDirValue)
			if serr2 != nil {
				return fmt.Errorf("open --moe-dir %q: %w", moeDirValue, serr2)
			}
			moeSource = source
		}
	} else if strings.TrimSpace(*moeNeedleFlag) != "" || moeAliasValue != "" {
		return fmt.Errorf("--moe-needle and --moe-alias require --moe-dir")
	}
	recurrentMoEBackend := ""
	recurrentMoEHostOnly := *hostOnly || strings.EqualFold(strings.TrimSpace(*lmBackend), "cpu")
	if *recurrentMoECache != "" {
		resolved, err := resolveRecurrentMoEBackend(*lmBackend, *hostOnly, runtime.GOOS, nil)
		if err != nil {
			return err
		}
		recurrentMoEBackend = resolved
		recurrentMoEHostOnly = resolved == "cpu"
	}
	recurrentMoEOpenOpts := moecheckpoint.OpenOptions{Model: strings.TrimSpace(*recurrentMoEModel), Revision: strings.TrimSpace(*recurrentMoERevision), Dir: strings.TrimSpace(*recurrentMoECache)}
	if *recurrentMoECache == "" && (*recurrentMoEModel != "" || *recurrentMoERevision != "" || *recurrentMoECheckpointName != "") {
		return fmt.Errorf("--recurrent-moe-model, --recurrent-moe-revision, and --recurrent-moe-checkpoint require --recurrent-moe-cache")
	}
	recurrentMoEAlias := strings.TrimSpace(*recurrentMoECheckpointName)
	if *recurrentMoECache != "" {
		legacyQwen := false
		fs.Visit(func(f *flag.Flag) {
			if f.Name == "qwen4-cache" {
				legacyQwen = true
			}
		})
		if legacyQwen && recurrentMoEOpenOpts.Model == "" && recurrentMoEOpenOpts.Revision == "" {
			cp, err := legacyQwenCheckpoint(recurrentMoEAlias)
			if err != nil {
				return err
			}
			recurrentMoEAlias = cp.Alias
			recurrentMoEOpenOpts.Model, recurrentMoEOpenOpts.Revision = cp.Model, cp.Revision
			recurrentMoEOpenOpts.Dir = legacyQwenDir(recurrentMoEOpenOpts.Dir, cp.Revision)
			if *recurrentMoEMTPCache != "" {
				*recurrentMoEMTPCache = legacyQwenDir(*recurrentMoEMTPCache, cp.Revision)
			}
		}
	}
	if recurrentMoEAlias == "" && strings.TrimSpace(*recurrentMoECache) != "" {
		recurrentMoEAlias = filepath.Base(strings.TrimSpace(*recurrentMoECache))
	}
	if *recurrentMoECache == "" && *recurrentMoEHead != "cpu" {
		return fmt.Errorf("--recurrent-moe-vocab-head requires --recurrent-moe-cache")
	}
	if *recurrentMoECache == "" && *recurrentMoEPrefill != 1 {
		return fmt.Errorf("--recurrent-moe-prefill-block requires --recurrent-moe-cache")
	}
	switch *recurrentMoEExpertTile {
	case 4, 8, 16, 32, 40:
	default:
		return fmt.Errorf("--recurrent-moe-prefill-expert-tile must be 4, 8, 16, 32, or 40")
	}
	if *recurrentMoEExpertTile != 4 && (*recurrentMoECache == "" || *recurrentMoEPrefill < 2) {
		return fmt.Errorf("--recurrent-moe-prefill-expert-tile above 4 requires RecurrentMoE block prefill")
	}
	if *recurrentMoECache == "" && (*recurrentMoEDeltaPrefill != "cpu" || *recurrentMoEResidualPrefill != "cpu" || *recurrentMoEIndexedPrefill != "cpu") {
		return fmt.Errorf("RecurrentMoE dense prefill flags require --recurrent-moe-cache")
	}
	if *recurrentMoECache == "" && *recurrentMoEDenseDecode != "cpu" {
		return fmt.Errorf("--recurrent-moe-dense-decode requires --recurrent-moe-cache")
	}
	if *recurrentMoECache == "" && *recurrentMoEShared != "cpu" {
		return fmt.Errorf("--recurrent-moe-shared-experts requires --recurrent-moe-cache")
	}
	if *recurrentMoECache == "" && *recurrentMoERouterPrefill != "cpu" {
		return fmt.Errorf("--recurrent-moe-router-prefill requires --recurrent-moe-cache")
	}
	if *recurrentMoECache == "" && *recurrentMoERouterDecode != "cpu" {
		return fmt.Errorf("--recurrent-moe-router-decode requires --recurrent-moe-cache")
	}
	if *recurrentMoEDecodeGraph && (*recurrentMoECache == "" || !isRecurrentMoEGPUStage(*recurrentMoERouterDecode)) {
		return fmt.Errorf("--recurrent-moe-decode-graph requires --recurrent-moe-cache and --recurrent-moe-router-decode gpu/cuda/metal/vulkan")
	}
	pagedQ4 := *recurrentMoEQ4Cache > 0
	if *recurrentMoEDeviceReadout && !pagedQ4 && (!*recurrentMoEDecodeGraph || !isRecurrentMoEGPUStage(*recurrentMoEHead)) {
		return fmt.Errorf("--recurrent-moe-device-readout requires --recurrent-moe-decode-graph and --recurrent-moe-vocab-head gpu/cuda/metal/vulkan")
	}
	if *recurrentMoEQ4Cache < 0 || *recurrentMoEQ4Cache > math.MaxInt64>>20 || (*recurrentMoEQ4Cache != 0 && *recurrentMoECache == "") {
		return fmt.Errorf("--recurrent-moe-q4-cache-mib requires a checkpoint and a valid nonnegative MiB budget")
	}
	q4Policy := strings.ToLower(strings.TrimSpace(*recurrentMoEQ4Policy))
	if q4Policy != "lru" && q4Policy != "segmented" {
		return fmt.Errorf("--recurrent-moe-q4-cache-policy must be lru or segmented")
	}
	if q4Policy == "segmented" && !pagedQ4 {
		return fmt.Errorf("segmented eviction requires a positive --recurrent-moe-q4-cache-mib")
	}
	if pagedQ4 && *recurrentMoEMaxBatch == 0 {
		// Concurrent sessions each need private KV and recurrent state.
		*recurrentMoEMaxBatch = 1
	}
	profileModeEarly := strings.ToLower(strings.TrimSpace(*recurrentMoEProfile))
	allStagesDefaultEarly := *recurrentMoEHead == "cpu" && *recurrentMoEShared == "cpu" && *recurrentMoERouterPrefill == "cpu" &&
		*recurrentMoEDeltaPrefill == "cpu" && *recurrentMoEResidualPrefill == "cpu" && *recurrentMoEIndexedPrefill == "cpu" &&
		*recurrentMoEDenseDecode == "cpu" && *recurrentMoERouterDecode == "cpu" && *recurrentMoEResidentPrefill == "cpu" &&
		*recurrentMoEPrefill <= 1
	willPromoteResident := *recurrentMoECache != "" && !recurrentMoEHostOnly && *recurrentMoEStorage == "gpu" &&
		strings.EqualFold(*recurrentMoEPacking, "tq3") && strings.EqualFold(*recurrentMoEDense, "q4") &&
		profileModeEarly != "conservative" &&
		(profileModeEarly == "resident" || (allStagesDefaultEarly && (profileModeEarly == "auto" || recurrentMoEBackend == "metal" || recurrentMoEBackend == "vulkan")))
	effDeviceReadout := *recurrentMoEDeviceReadout || willPromoteResident || pagedQ4
	effResidentPrefill := isRecurrentMoEGPUStage(*recurrentMoEResidentPrefill) || willPromoteResident || pagedQ4
	effPrefillBlock := *recurrentMoEPrefill
	if (willPromoteResident || pagedQ4) && effPrefillBlock < 2 {
		effPrefillBlock = 64
	}
	if *recurrentMoEPromptLookup && (!effDeviceReadout || !effResidentPrefill) {
		return fmt.Errorf("--recurrent-moe-prompt-lookup requires GPU resident prefill and device readout")
	}
	if *recurrentMoEMTPCache != "" {
		if *recurrentMoEPromptLookup || *recurrentMoEDFlashDir != "" || !effDeviceReadout || !effResidentPrefill || *recurrentMoEPrefixCache > 0 ||
			*recurrentMoEMTPTokens < 1 || *recurrentMoEMTPTokens > backend.RecurrentMoEMaxDraftTokens || effPrefillBlock <= *recurrentMoEMTPTokens {
			return fmt.Errorf("stock RecurrentMoE MTP requires resident greedy readout, disabled prefix caching, prompt lookup, and DFlash2, and a draft width below the prefill block size (1–%d)", backend.RecurrentMoEMaxDraftTokens)
		}
	} else {
		*recurrentMoEMTPTokens = 0
	}
	sharedFmt := strings.ToLower(strings.TrimSpace(*recurrentMoESharedFormat))
	if sharedFmt != "bf16" && sharedFmt != "q4" && sharedFmt != "nvfp4" {
		return fmt.Errorf("--recurrent-moe-shared-format must be bf16, q4, or nvfp4")
	}
	dfTreeMode := strings.ToLower(strings.TrimSpace(*recurrentMoEDFlashTree))
	if dfTreeMode != "" && dfTreeMode != "off" && dfTreeMode != "auto" && dfTreeMode != "1fork" {
		return fmt.Errorf("--recurrent-moe-dflash-tree must be off, auto, or 1fork")
	}
	if *recurrentMoEDFlashVocabLimit < 0 {
		return fmt.Errorf("--recurrent-moe-dflash-vocab-limit must be >= 0")
	}
	if *recurrentMoEDFlashDir != "" {
		if *recurrentMoEPromptLookup || !effDeviceReadout || !effResidentPrefill {
			return fmt.Errorf("--recurrent-moe-dflash-dir requires GPU resident prefill, device greedy readout, and disabled --recurrent-moe-prompt-lookup")
		}
		if *recurrentMoEDFlashBlock < 0 || *recurrentMoEDFlashBlock > backend.RecurrentMoEMaxDraftTokens+1 || (*recurrentMoEDFlashBlock == 1) {
			return fmt.Errorf("--recurrent-moe-dflash-block must be 0 or between 2 and %d", backend.RecurrentMoEMaxDraftTokens+1)
		}
		dfFmt := strings.ToLower(strings.TrimSpace(*recurrentMoEDFlashFormat))
		if dfFmt != "q4" && dfFmt != "q4mlp" && dfFmt != "bf16" && dfFmt != "nvfp4" && dfFmt != "nvfp4mlp" && dfFmt != "nvfp4q4" {
			return fmt.Errorf("--recurrent-moe-dflash-format must be bf16, q4mlp, q4, nvfp4, nvfp4mlp, or nvfp4q4")
		}
		dfAdapt := strings.ToLower(strings.TrimSpace(*recurrentMoEDFlashAdaptive))
		if dfAdapt != "" && dfAdapt != "auto" && dfAdapt != "true" && dfAdapt != "false" {
			return fmt.Errorf("--recurrent-moe-dflash-adaptive must be auto, true, or false")
		}
	}
	if *recurrentMoEPLEWorkers < 0 || *recurrentMoEPLEWorkers > 8 || (*recurrentMoECache == "" && *recurrentMoEPLEWorkers != 0) {
		return fmt.Errorf("--recurrent-moe-ple-prefetch-workers requires --recurrent-moe-cache and a worker count between 0 and 8")
	}
	if *recurrentMoECache == "" && *recurrentMoEResidentPrefill != "cpu" {
		return fmt.Errorf("--recurrent-moe-resident-prefill requires --recurrent-moe-cache")
	}
	if *recurrentMoEEvidenceAdapter != "" && (*recurrentMoECache == "" || *recurrentMoETraceIn != "" || *recurrentMoEMaxBatch != 1) {
		return fmt.Errorf("--recurrent-moe-evidence-adapter requires a RecurrentMoE cache and --recurrent-moe-max-batch 1, without tracing")
	}
	if *recurrentMoESemanticAdapter != "" && (*recurrentMoECache == "" || *recurrentMoETraceIn != "" || *recurrentMoEMaxBatch != 1 || *recurrentMoEEvidenceAdapter != "") {
		return fmt.Errorf("--recurrent-moe-semantic-adapter requires a RecurrentMoE cache and --recurrent-moe-max-batch 1, without tracing or a numeric adapter")
	}
	if (*recurrentMoETraceIn == "") != (*recurrentMoETraceOut == "") || (*recurrentMoETraceIn != "" && (!*recurrentMoESharedPrefix || *recurrentMoECache == "")) {
		return fmt.Errorf("--recurrent-moe-trace-in and --recurrent-moe-trace-out require each other and --recurrent-moe-shared-prefix")
	}
	if *recurrentMoESharedPrefix && !*recurrentMoEContinuationCache {
		return fmt.Errorf("--recurrent-moe-shared-prefix requires --recurrent-moe-continuation-cache")
	}
	if *recurrentMoEContinuationCache && (!effResidentPrefill || *recurrentMoEPrefixCache <= 0 || *recurrentMoEMaxBatch > 1) {
		return fmt.Errorf("--recurrent-moe-continuation-cache requires resident prefill, positive --recurrent-moe-prefix-cache-mib, and serial serving (--recurrent-moe-max-batch 1)")
	}
	if *recurrentMoEPrefixCache < 0 || *recurrentMoEPrefixCache > math.MaxInt>>20 {
		return fmt.Errorf("invalid --recurrent-moe-prefix-cache-mib")
	}
	if *recurrentMoEEmbeddingCache < 0 || *recurrentMoEEmbeddingCache > math.MaxInt>>20 || (*recurrentMoECache == "" && *recurrentMoEEmbeddingCache != 0) {
		return fmt.Errorf("--recurrent-moe-embedding-cache-mib requires --recurrent-moe-cache and a valid host MiB budget")
	}
	if *recurrentMoECache == "" && *recurrentMoEPrefixCache != 0 {
		return fmt.Errorf("--recurrent-moe-prefix-cache-mib requires --recurrent-moe-cache")
	}
	if *recurrentMoEMaxBatch < 0 || *recurrentMoEMaxBatch > 16 || (*recurrentMoECache == "" && *recurrentMoEMaxBatch != 0) {
		return fmt.Errorf("--recurrent-moe-max-batch requires --recurrent-moe-cache and a value between 0 and 16")
	}
	fp16StateMode := strings.ToLower(strings.TrimSpace(*recurrentMoEFP16State))
	if fp16StateMode != "" {
		if *recurrentMoECache == "" {
			return fmt.Errorf("--recurrent-moe-fp16-state requires --recurrent-moe-cache")
		}
		switch fp16StateMode {
		case "off", "kv", "delta", "all":
		default:
			return fmt.Errorf("--recurrent-moe-fp16-state must be off, kv, delta, or all")
		}
	}
	var kvFormatMode backend.RecurrentMoEKVFormat
	if rawKV := strings.TrimSpace(*recurrentMoEKVFormat); rawKV != "" {
		if *recurrentMoECache == "" {
			return fmt.Errorf("--recurrent-moe-kv-format requires --recurrent-moe-cache")
		}
		parsedKV, err := backend.ParseRecurrentMoEKVFormat(rawKV)
		if err != nil {
			return fmt.Errorf("invalid --recurrent-moe-kv-format: %w", err)
		}
		kvFormatMode = parsedKV
	}
	recurrentMoEProfileMode := strings.ToLower(strings.TrimSpace(*recurrentMoEProfile))
	switch recurrentMoEProfileMode {
	case "", "auto", "resident", "conservative":
	default:
		return fmt.Errorf("--recurrent-moe-profile must be auto, resident, or conservative")
	}
	if strings.TrimSpace(*recurrentMoEDefaultTTC) != "" {
		if *recurrentMoECache == "" {
			return fmt.Errorf("--recurrent-moe-default-ttc requires --recurrent-moe-cache")
		}
		if _, err := eosruntime.ParseRecurrentMoEDefaultTTC(*recurrentMoEDefaultTTC, *recurrentMoEAdaptiveEntropy); err != nil {
			return err
		}
	}
	if *recurrentMoEAdaptiveEntropy <= 0 {
		return fmt.Errorf("--recurrent-moe-adaptive-entropy must be > 0")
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
	if len(modelSpecs) == 0 && len(lmSpecs) == 0 && len(upstreams) == 0 && *recurrentMoECache == "" && moeSource == nil {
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
	if *head != "" && (len(resolvedModels) != 1 || len(modelSpecs) != 1 || strings.TrimSpace(*bundlePath) != "") {
		return fmt.Errorf("--projection-head requires a single explicit --model without --bundle")
	}
	openedLMs := make(map[string]*eosruntime.PretrainedLMPackage, len(resolvedLMs))
	openedRecurrentMoE := make(map[string]eosruntime.RecurrentMoEServerModel)
	closeOpened := func() {
		for _, emb := range opened {
			_ = emb.Close()
		}
		for _, pkg := range openedLMs {
			if pkg != nil && pkg.Model != nil {
				pkg.Model.Close()
			}
		}
		for _, model := range openedRecurrentMoE {
			if model.CloseDevice != nil {
				_ = model.CloseDevice()
			}
		}
		for _, model := range openedLoopedMoE {
			if model.CloseDevice != nil {
				_ = model.CloseDevice()
			}
		}
	}
	openOpts := []eosruntime.OpenEmbedderOption{
		eosruntime.WithProjectionHead(*head),
		eosruntime.WithMaxLength(*maxLength),
		eosruntime.WithBatchSize(*batchSize),
	}
	if *hostOnly {
		openOpts = append(openOpts, eosruntime.WithHostOnly())
	}
	if len(embedLoraPaths) > 0 {
		openOpts = append(openOpts, eosruntime.WithLoRAAdapters(embedLoraPaths...))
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

	if *recurrentMoECache != "" {
		alias := recurrentMoEAlias
		if opened[alias] != nil || openedLMs[alias] != nil || upstreams[alias] != "" {
			closeOpened()
			return fmt.Errorf("duplicate RecurrentMoE alias %q", alias)
		}
		model, err := openRecurrentMoEServeModel(ctx, recurrentMoEOpenOpts, recurrentMoEAlias, *recurrentMoEPacking, *recurrentMoEStorage, *recurrentMoEDense, *recurrentMoEHead,
			*recurrentMoEDevice, *maxLength, *recurrentMoENorm, recurrentMoEPrefillConfig{block: *recurrentMoEPrefill, expertTile: *recurrentMoEExpertTile, delta: *recurrentMoEDeltaPrefill,
				residual: *recurrentMoEResidualPrefill, indexed: *recurrentMoEIndexedPrefill, decode: *recurrentMoEDenseDecode, shared: *recurrentMoEShared,
				sharedFormat: sharedFmt,
				router:       *recurrentMoERouterPrefill, routerDecode: *recurrentMoERouterDecode, resident: *recurrentMoEResidentPrefill,
				decodeGraph: *recurrentMoEDecodeGraph, deviceReadout: *recurrentMoEDeviceReadout, promptLookup: *recurrentMoEPromptLookup,
				mtpCache: *recurrentMoEMTPCache, mtpTokens: *recurrentMoEMTPTokens,
				dflashDir: *recurrentMoEDFlashDir, dflashFormat: strings.ToLower(strings.TrimSpace(*recurrentMoEDFlashFormat)),
				dflashBlock: *recurrentMoEDFlashBlock, dflashAdaptive: strings.ToLower(strings.TrimSpace(*recurrentMoEDFlashAdaptive)),
				dflashVocabLimit: *recurrentMoEDFlashVocabLimit, dflashTree: dfTreeMode, dflashPromptLookup: *recurrentMoEDFlashPromptLookup, batchDFlash: *recurrentMoEBatchDFlash,
				hostOnly: recurrentMoEHostOnly, gpuBackend: recurrentMoEBackend, profile: recurrentMoEProfileMode, pleWorkers: *recurrentMoEPLEWorkers,
				q4CacheBytes: *recurrentMoEQ4Cache << 20, q4CachePolicy: q4Policy,
				embeddingCacheBytes: *recurrentMoEEmbeddingCache << 20, expertUVALayers: *recurrentMoEExpertUVALayers, expertUVABanks: *recurrentMoEExpertUVABanks})
		if err != nil {
			closeOpened()
			return err
		}
		model.SharedPrefix = *recurrentMoESharedPrefix
		model.ContinuationCache = *recurrentMoEContinuationCache
		model.PromptCacheBytes = *recurrentMoEPrefixCache << 20
		model.MaxBatch = *recurrentMoEMaxBatch
		model.InterleavePrefill = *recurrentMoEInterleavePrefill
		model.DefaultTTC = strings.TrimSpace(*recurrentMoEDefaultTTC)
		model.AdaptiveEntropyThreshold = *recurrentMoEAdaptiveEntropy
		effectiveFP16 := fp16StateMode
		if effectiveFP16 == "" && strings.TrimSpace(os.Getenv("EOS_RECURRENT_MOE_FP16_STATE")) == "" && recurrentMoEProfileMode == "resident" {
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
		openedRecurrentMoE[alias] = model
		if kvFormatMode != "" {
			if err := model.Decoder.SetKVFormat(kvFormatMode); err != nil {
				closeOpened()
				return fmt.Errorf("configure --recurrent-moe-kv-format: %w", err)
			}
		}
		if model.Decoder.SupportsSparseIndexer() {
			kvFmt := model.Decoder.KVFormat()
			kvKiBPerTok := float64(10*2*2*kvFmt.HeadBytes(256)+10*128/4*2) / 1024.0
			fmt.Fprintf(os.Stderr, "RecurrentMoE resident context: max=%d tokens, kv_format=%s (%.2f KiB/tok), gpu_sparse_indexer=true\n",
				model.Decoder.MaxResidentContext(), kvFmt, kvKiBPerTok)
		}
		recurrentMoERevisionValue := recurrentMoEOpenOpts.Revision
		if recurrentMoERevisionValue == "" && (*recurrentMoEEvidenceAdapter != "" || *recurrentMoESemanticAdapter != "" || *recurrentMoETraceIn != "") {
			src, err := moecheckpoint.OpenRecurrent(ctx, recurrentMoEOpenOpts)
			if err != nil {
				closeOpened()
				return err
			}
			recurrentMoERevisionValue = src.Revision
		}
		if *recurrentMoEEvidenceAdapter != "" {
			if err := model.LoadEvidenceAdapter(*recurrentMoEEvidenceAdapter, recurrentMoERevisionValue); err != nil {
				closeOpened()
				return fmt.Errorf("load RecurrentMoE evidence adapter: %w", err)
			}
		}
		if *recurrentMoESemanticAdapter != "" {
			if err := model.LoadSemanticAdapter(*recurrentMoESemanticAdapter, recurrentMoERevisionValue); err != nil {
				closeOpened()
				return fmt.Errorf("load RecurrentMoE semantic adapter: %w", err)
			}
		}
		if *recurrentMoETraceIn != "" {
			defer closeOpened()
			return model.TraceRecurrentMoEEvidence(ctx, recurrentMoERevisionValue, *recurrentMoETraceIn, *recurrentMoETraceOut)
		}
	}

	if moeSource != nil {
		alias := moeAliasValue
		_, dupRecurrent := openedRecurrentMoE[alias]
		if opened[alias] != nil || openedLMs[alias] != nil || dupRecurrent || upstreams[alias] != "" {
			closeOpened()
			return fmt.Errorf("duplicate MoE alias %q", alias)
		}
		dec, openedDev, _, oerr := openLoopedMoEDecoderFromSource(ctx, moeSource, moeBackendValue, 0, moePacking, eosruntime.WeightFormatQ4, moeKVFmt, 1, 0, *maxLength, *hostOnly)
		if oerr != nil {
			closeOpened()
			return fmt.Errorf("open LoopedMoE checkpoint %q: %w", alias, oerr)
		}
		tok, terr := loadMoETokenizer(moeSource)
		if terr != nil {
			if openedDev.Close != nil {
				_ = openedDev.Close()
			}
			closeOpened()
			return fmt.Errorf("load LoopedMoE tokenizer for %q: %w", alias, terr)
		}
		if strings.TrimSpace(*defaultModel) == "" && len(openedLMs) == 0 && len(openedRecurrentMoE) == 0 && len(opened) == 0 && len(upstreams) == 0 {
			*defaultModel = alias
		}
		var expertStats func() any
		if gpu := openedDev.gpu; gpu != nil {
			expertStats = func() any { return gpu.Stats() }
		}
		openedLoopedMoE[alias] = eosruntime.LoopedMoEServerModel{
			ExpertStats:      expertStats,
			Name:             alias,
			Decoder:          dec,
			Tokenizer:        tok,
			ActiveBackend:    openedDev.ActiveBackend,
			ExpertFormat:     string(moePacking),
			KVFormat:         moeKVFmt,
			MaxContext:       *maxLength,
			Needle:           moeNeedleObj,
			NeedleInfillOnly: *moeNeedleInfillOnly,
			PrefixCache:      *moePrefixCache,
			Speculative:      moeSpecCfg,
			CloseDevice:      openedDev.Close,
		}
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

		// Prefer RecurrentMoE resident engine when --recurrent-moe-cache is active (works across CUDA, Metal 4, and Vulkan 1.1)
		// unless --default-model explicitly selects a legacy .mll --lm model.
		var recurrentMoETarget *eosruntime.RecurrentMoEServerModel
		if len(openedRecurrentMoE) > 0 {
			if *defaultModel != "" {
				if qm, ok := openedRecurrentMoE[*defaultModel]; ok {
					recurrentMoETarget = &qm
				}
			}
			if recurrentMoETarget == nil && (*defaultModel == "" || openedLMs[*defaultModel] == nil) {
				aliases := make([]string, 0, len(openedRecurrentMoE))
				for a := range openedRecurrentMoE {
					aliases = append(aliases, a)
				}
				sort.Strings(aliases)
				qm := openedRecurrentMoE[aliases[0]]
				recurrentMoETarget = &qm
			}
		}
		if recurrentMoETarget != nil {
			delegateEng, err = eosruntime.NewDelegateEngine(eosruntime.DelegateEngineConfig{
				RecurrentMoEModel: recurrentMoETarget.Decoder,
				Tokenizer:         recurrentMoETarget.Tokenizer,
				Registry:          reg,
				Embedder:          routeEmb,
			})
			if err != nil {
				closeOpened()
				return fmt.Errorf("init RecurrentMoE delegate engine: %w", err)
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
				return fmt.Errorf("--needle-index requires at least one --lm or --recurrent-moe-cache model to run surgical delegation")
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
		Models:              opened,
		LMs:                 openedLMs,
		RecurrentMoELMs:     openedRecurrentMoE,
		LoopedMoELMs:        openedLoopedMoE,
		UpstreamLMs:         upstreams,
		Delegate:            delegateEng,
		DefaultModel:        *defaultModel,
		MaxBatchSize:        *batchSize,
		MaxBatchWait:        *maxBatchWait,
		EmbeddingCacheBytes: *embeddingCacheMiB << 20,
		Warmup:              *warmup,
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
	for alias, model := range openedRecurrentMoE {
		lmSummary = append(lmSummary, fmt.Sprintf("%s(%s,%s)", alias, model.ActiveBackend, model.Packing))
	}
	for alias, model := range openedLoopedMoE {
		lmSummary = append(lmSummary, fmt.Sprintf("%s(%s,%s)", alias, model.ActiveBackend, model.ExpertFormat))
	}
	sort.Strings(lmSummary)

	httpSrv := &http.Server{
		Handler:           embedSrv.Handler(),
		ReadHeaderTimeout: 10 * time.Second,
	}

	sigCh := make(chan os.Signal, 2)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
	defer signal.Stop(sigCh)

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
