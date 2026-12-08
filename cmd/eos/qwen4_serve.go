package main

import (
	"context"
	"fmt"
	"os"
	"runtime"
	"strings"

	"m31labs.dev/eos/internal/qwen4checkpoint"
	eos "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/backends/cuda"
)

type qwen4PrefillConfig struct {
	block, expertTile                                              int
	delta, residual, indexed, decode, shared, router, routerDecode string
	sharedFormat                                                   string
	resident                                                       string
	decodeGraph                                                    bool
	deviceReadout                                                  bool
	promptLookup                                                   bool
	mtpCache                                                       string
	mtpTokens                                                      int
	dflashDir                                                      string
	dflashFormat                                                   string
	dflashBlock                                                    int
	dflashAdaptive                                                 string
	dflashVocabLimit                                               int
	dflashTree                                                     string
	dflashPromptLookup                                             bool
	batchDFlash                                                    bool
	hostOnly                                                       bool
	gpuBackend                                                     string
	profile                                                        string
	bankPool                                                       *cuda.ResidentExpertBankPool
	pleWorkers                                                     int
	embeddingCacheBytes                                            int
	expertUVALayers                                                int
	expertUVABanks                                                 int
}

func openQwen4ServeModel(ctx context.Context, checkpoint qwen4checkpoint.Checkpoint, cache, format, storage, denseName, head string, device, limit, normBytes int,
	prefill qwen4PrefillConfig) (eos.Qwen4ServerModel, error) {
	packing, err := backend.ParseExpertPacking(format)
	if err != nil {
		return eos.Qwen4ServerModel{}, err
	}
	if storage != "gpu" && storage != "disk" && storage != "host" {
		return eos.Qwen4ServerModel{}, fmt.Errorf("Qwen4 storage must be gpu, host, or disk")
	}
	if prefill.hostOnly && storage == "gpu" {
		return eos.Qwen4ServerModel{}, fmt.Errorf("CPU Qwen4 requires host or disk expert storage")
	}
	if !prefill.hostOnly && storage != "gpu" && packing == backend.ExpertTQ3 {
		return eos.Qwen4ServerModel{}, fmt.Errorf("TQ3 with host or disk expert storage requires CPU execution")
	}
	if normBytes != 0 && (packing != backend.ExpertTQ3 || (normBytes != 1 && normBytes != 4)) {
		return eos.Qwen4ServerModel{}, fmt.Errorf("Qwen4 TQ3 norms must use 0, 1, or 4 bytes")
	}
	dense, err := eos.ParseWeightQuantFormat(denseName)
	if err != nil {
		return eos.Qwen4ServerModel{}, err
	}
	gpuBackend := prefill.gpuBackend
	if !prefill.hostOnly {
		gpuBackend, err = resolveQwen4Backend(gpuBackend, false, runtime.GOOS, nil)
		if err != nil {
			return eos.Qwen4ServerModel{}, err
		}
	}
	// Full resident GPU promotion: when using GPU-resident TQ3 + Q4 dense weights,
	// auto-enable the entire resident GPU stack unless --qwen4-profile=conservative
	// or explicit per-stage flags were provided. This lets a single command launch
	// full resident decode+TTC on CUDA, Metal 4, and Vulkan 1.1 out of the box.
	profileMode := strings.ToLower(strings.TrimSpace(prefill.profile))
	allStagesDefault := head == "cpu" && prefill.shared == "cpu" && prefill.router == "cpu" &&
		prefill.delta == "cpu" && prefill.residual == "cpu" && prefill.indexed == "cpu" &&
		prefill.decode == "cpu" && prefill.routerDecode == "cpu" && prefill.resident == "cpu" &&
		prefill.block <= 1
	shouldPromoteResident := !prefill.hostOnly && storage == "gpu" &&
		packing == backend.ExpertTQ3 && dense == eos.WeightFormatQ4 &&
		profileMode != "conservative" &&
		(profileMode == "resident" || (allStagesDefault && (profileMode == "auto" || gpuBackend == "metal" || gpuBackend == "vulkan")))
	if shouldPromoteResident {
		if prefill.block < 2 {
			prefill.block = 64
		}
		if head == "cpu" {
			head = gpuBackend
		}
		if prefill.shared == "cpu" {
			prefill.shared = gpuBackend
		}
		if prefill.router == "cpu" {
			prefill.router = gpuBackend
		}
		if prefill.delta == "cpu" {
			prefill.delta = gpuBackend
		}
		if prefill.residual == "cpu" {
			prefill.residual = gpuBackend
		}
		if prefill.indexed == "cpu" {
			prefill.indexed = gpuBackend
		}
		if prefill.decode == "cpu" {
			prefill.decode = gpuBackend
		}
		if prefill.routerDecode == "cpu" {
			prefill.routerDecode = gpuBackend
		}
		if prefill.resident == "cpu" {
			prefill.resident = gpuBackend
		}
		prefill.decodeGraph = true
		prefill.deviceReadout = true
		fmt.Fprintf(os.Stderr, "Qwen4 resident profile active on %s (block=%d, decode_graph=true, device_readout=true)\n", gpuBackend, prefill.block)
	}
	if normalizeQwen4Stage(head) == "" {
		return eos.Qwen4ServerModel{}, fmt.Errorf("Qwen4 vocabulary head must be cpu, gpu, cuda, metal, or vulkan")
	}
	headGPU := isQwen4GPUStage(head)
	if headGPU && (storage != "gpu" || dense != eos.WeightFormatQ4) {
		return eos.Qwen4ServerModel{}, fmt.Errorf("Qwen4 GPU vocabulary head requires GPU expert storage and Q4 dense weights")
	}
	if normalizeQwen4Stage(prefill.shared) == "" {
		return eos.Qwen4ServerModel{}, fmt.Errorf("Qwen4 shared expert backend must be cpu, gpu, cuda, metal, or vulkan")
	}
	sharedGPU := isQwen4GPUStage(prefill.shared)
	if sharedGPU && storage != "gpu" {
		return eos.Qwen4ServerModel{}, fmt.Errorf("Qwen4 GPU shared experts require GPU-resident routed experts")
	}
	if prefill.block < 1 || prefill.block > backend.MaxResidentExpertPrefillBlock {
		return eos.Qwen4ServerModel{}, fmt.Errorf("Qwen4 prefill block must be between 1 and %d", backend.MaxResidentExpertPrefillBlock)
	}
	if prefill.block > 1 && (storage != "gpu" || packing != backend.ExpertTQ3) {
		return eos.Qwen4ServerModel{}, fmt.Errorf("Qwen4 block prefill requires GPU-resident TQ3 experts")
	}
	if normalizeQwen4Stage(prefill.router) == "" {
		return eos.Qwen4ServerModel{}, fmt.Errorf("Qwen4 router prefill backend must be cpu, gpu, cuda, metal, or vulkan")
	}
	routerGPU := isQwen4GPUStage(prefill.router)
	if routerGPU && prefill.block < 2 {
		return eos.Qwen4ServerModel{}, fmt.Errorf("Qwen4 GPU router prefill requires block prefill")
	}
	for _, stage := range []struct{ name, backend string }{
		{"DeltaNet", prefill.delta}, {"residual mixing", prefill.residual}, {"indexed attention", prefill.indexed},
	} {
		if normalizeQwen4Stage(stage.backend) == "" {
			return eos.Qwen4ServerModel{}, fmt.Errorf("Qwen4 %s prefill backend must be cpu, gpu, cuda, metal, or vulkan", stage.name)
		}
		if isQwen4GPUStage(stage.backend) && (prefill.block < 2 || dense != eos.WeightFormatQ4) {
			return eos.Qwen4ServerModel{}, fmt.Errorf("Qwen4 GPU %s requires block prefill and Q4 dense weights", stage.name)
		}
	}
	deltaGPU := isQwen4GPUStage(prefill.delta)
	residualGPU := isQwen4GPUStage(prefill.residual)
	indexedGPU := isQwen4GPUStage(prefill.indexed)
	if normalizeQwen4Stage(prefill.decode) == "" {
		return eos.Qwen4ServerModel{}, fmt.Errorf("Qwen4 dense decode backend must be cpu, gpu, cuda, metal, or vulkan")
	}
	decodeGPU := isQwen4GPUStage(prefill.decode)
	if decodeGPU && (!deltaGPU || !residualGPU || !indexedGPU) {
		return eos.Qwen4ServerModel{}, fmt.Errorf("Qwen4 GPU dense decode requires all three GPU prefill stages")
	}
	if normalizeQwen4Stage(prefill.routerDecode) == "" {
		return eos.Qwen4ServerModel{}, fmt.Errorf("Qwen4 decode router backend must be cpu, gpu, cuda, metal, or vulkan")
	}
	routerDecodeGPU := isQwen4GPUStage(prefill.routerDecode)
	if routerDecodeGPU && (!decodeGPU || !sharedGPU) {
		return eos.Qwen4ServerModel{}, fmt.Errorf("Qwen4 GPU decode routing requires GPU dense decode and shared experts")
	}
	if normalizeQwen4Stage(prefill.resident) == "" {
		return eos.Qwen4ServerModel{}, fmt.Errorf("Qwen4 resident prefill must be cpu, gpu, cuda, metal, or vulkan")
	}
	residentGPU := isQwen4GPUStage(prefill.resident)
	if residentGPU && !routerDecodeGPU {
		return eos.Qwen4ServerModel{}, fmt.Errorf("Qwen4 resident prefill requires GPU decode routing")
	}
	fmt.Fprintf(os.Stderr, "Loading Qwen4 checkpoint %s at revision %s\n", checkpoint.Model, checkpoint.Revision)
	source, err := qwen4checkpoint.OpenCheckpoint(ctx, cache, checkpoint)
	if err != nil {
		return eos.Qwen4ServerModel{}, err
	}
	tok, err := source.Tokenizer()
	if err != nil {
		return eos.Qwen4ServerModel{}, err
	}
	cfg := source.Config
	model := eos.Qwen4ServerModel{Tokenizer: tok, Name: checkpoint.Model, Packing: packing, Storage: storage, MaxContext: limit}
	moe := eos.Qwen4MoEOptions{ExpertFormat: eos.WeightFormatQ4, SharedBF16: sharedGPU, RouterPrefillBF16: routerGPU}
	if sharedGPU && prefill.sharedFormat != "" {
		moe.SharedFormat = prefill.sharedFormat
	}
	var vocabHead eos.Qwen4VocabHead
	var deltaNet backend.DeltaNetPrefillExecutor
	var residual backend.ResidualMixExecutor
	var indexed backend.IndexedAttentionExecutor
	var decode backend.DeltaNetDecodeExecutor
	var routedDecode backend.Qwen4RoutedDecodeExecutor
	var prefetchPLE func([]eos.Qwen4TensorRow) error
	var preparedPLERead eos.Qwen4TensorReader
	var preparedPLEBatch eos.Qwen4TensorBatchReader
	if source.NGramTablesPrepared() {
		if residentGPU {
			preparedPLERead = source.ReadLocal
			preparedPLEBatch = source.ReadLocalBatch
		}
		fmt.Fprintf(os.Stderr, "PLE n-gram tables: offline local (%s, zero network calls)\n", source.NGramStorageMode())
	} else {
		fmt.Fprintf(os.Stderr, "PLE n-gram tables: on-demand remote fallback (tip: run `eos qwen4 prepare --cache %s --ngram-on-disk --ngram-format q4 --stream-ranges` for 10.7 GiB offline serving)\n", cache)
		if prefill.pleWorkers > 0 {
			prefetchPLE = func(rows []eos.Qwen4TensorRow) error {
				return source.PrefetchRows(rows, 0, prefill.pleWorkers, nil)
			}
		}
	}
	if storage == "gpu" {
		read, size, err := source.ExpertBanks(packing)
		if err != nil {
			return eos.Qwen4ServerModel{}, err
		}
		fmt.Fprintf(os.Stderr, "Loading %d bytes of prepared %s expert weights on %s\n", size, packing, gpuBackend)
		opened, err := openQwen4ResidentDevice(ctx, gpuBackend, device, cfg, packing, read, normBytes, prefill.expertUVALayers, prefill.expertUVABanks, prefill.bankPool)
		if err != nil {
			return eos.Qwen4ServerModel{}, err
		}
		resident := opened.device
		stats := opened.stats
		residentSize := size
		if stats.TQ3NormBytes == 1 {
			groups := int64(cfg.NumLayers) * int64(cfg.NumExperts) * int64(3*cfg.HiddenSize*cfg.ExpertWidth/backend.RoutedTQ3GroupSize)
			residentSize -= groups * 3
			fmt.Fprintf(os.Stderr, "Using %d bytes for resident TQ3 expert weights with 8-bit norms\n", residentSize)
		}
		if stats.ResidentExpertUVABanks > 0 || stats.ResidentExpertUVALayers > 0 {
			fmt.Fprintf(os.Stderr, "Pinned UVA expert spill active: %d/%d banks across %d/%d layers (%.2f GiB GPU VRAM + %.2f GiB pinned host UVA)\n",
				stats.ResidentExpertUVABanks, 2*cfg.NumLayers,
				stats.ResidentExpertUVALayers, cfg.NumLayers,
				float64(stats.ResidentExpertBytes)/(1<<30), float64(stats.ResidentExpertUVABytes)/(1<<30))
		}
		if stats.ResidentExpertBytes+stats.ResidentExpertUVABytes != uint64(residentSize) ||
			stats.StartupExpertBytes+stats.ReusedExpertBytes+stats.ResidentExpertUVABytes != uint64(residentSize) {
			_ = resident.Close()
			return eos.Qwen4ServerModel{}, fmt.Errorf("resident GPU expert counters disagree with the checkpoint bank")
		}
		moe.Resident = resident
		if prefill.block > 1 {
			tile := prefill.expertTile
			if tile == 0 {
				tile = 4
			}
			if err := resident.EnableTQ3PrefillWithTile(prefill.block, tile); err != nil {
				_ = resident.Close()
				return eos.Qwen4ServerModel{}, err
			}
		}
		if headGPU {
			vocabHead = resident
		}
		if deltaGPU {
			deltaNet = resident
		}
		if residualGPU {
			residual = resident
		}
		if indexedGPU {
			indexed = resident
		}
		if decodeGPU {
			decode = resident
		}
		if routerDecodeGPU {
			routedDecode = resident
		}
		if prefill.decodeGraph {
			if err := resident.EnableRoutedDecodeGraph(); err != nil {
				_ = resident.Close()
				return eos.Qwen4ServerModel{}, err
			}
		}
		model.ActiveBackend, model.CloseDevice = opened.activeBackend, resident.Close
		model.ExpertStats = opened.statsFn
	} else {
		read, size, err := source.ExpertPages(packing, storage == "host")
		if err != nil {
			return eos.Qwen4ServerModel{}, err
		}
		if prefill.hostOnly {
			moe.Packed = read
			if packing == backend.ExpertTQ3 {
				moe.Resident, err = eos.NewQwen4HostTQ3(cfg, read, normBytes)
				if err != nil {
					return eos.Qwen4ServerModel{}, err
				}
				moe.Packed = nil
				if normBytes == 0 {
					normBytes = 4
				}
			}
			model.ActiveBackend = "cpu_packed"
			model.ExpertStats = func() any {
				return struct {
					BankBytes int64 `json:"packed_expert_bytes"`
					NormBytes int   `json:"tq3_norm_bytes,omitempty"`
				}{size, normBytes}
			}
		} else {
			if gpuBackend != "cuda" {
				return eos.Qwen4ServerModel{}, fmt.Errorf("Qwen4 %s backend requires --qwen4-expert-storage gpu", gpuBackend)
			}
			staged, err := cuda.NewRoutedQ4(device, cfg.HiddenSize, cfg.ExpertWidth, cfg.ExpertsPerToken)
			if err != nil {
				return eos.Qwen4ServerModel{}, err
			}
			moe.Packed, moe.Accelerator = read, staged
			model.ActiveBackend, model.CloseDevice = "cuda_paged", staged.Close
			model.ExpertStats = func() any { return staged.Stats() }
		}
	}
	var draftRead eos.Qwen4TensorReader
	if prefill.promptLookup || prefill.mtpCache != "" || prefill.dflashDir != "" {
		draftRead = source.ReadLocal
	}
	residentMaxCtx := 0
	if residentGPU {
		capLimit := 12288
		if sparse, ok := indexed.(backend.Qwen4SparseIndexerExecutor); ok && sparse.SupportsSparseIndexer() {
			capLimit = cfg.MaxPositions
		} else if sparse, ok := routedDecode.(backend.Qwen4SparseIndexerExecutor); ok && sparse.SupportsSparseIndexer() {
			capLimit = cfg.MaxPositions
		}
		residentMaxCtx = min(max(limit, 4096), capLimit)
	}
	model.Decoder, err = eos.NewQwen4TextModel(cfg, source.Read, eos.Qwen4TextOptions{DenseFormat: dense, MoE: moe, VocabHead: vocabHead,
		PrefillBlockSize: prefill.block, DeltaNetPrefill: deltaNet, ResidualPrefill: residual, IndexedPrefill: indexed,
		DenseDecode: decode, RoutedDecode: routedDecode, ResidentPrefill: residentGPU, DeviceReadout: prefill.deviceReadout,
		PrefetchPLE: prefetchPLE, PreparedPLERead: preparedPLERead, PreparedPLEBatchRead: preparedPLEBatch, EmbeddingCacheBytes: prefill.embeddingCacheBytes,
		DraftRead: draftRead, MTPDraftTokens: prefill.mtpTokens, ResidentMaxContext: residentMaxCtx,
		LayerLoaded: func(layer int) { fmt.Fprintf(os.Stderr, "Loaded decoder layer %d/%d\n", layer+1, cfg.NumLayers) }})
	if err == nil && prefill.mtpCache != "" {
		err = loadStockQwen4MTP(ctx, prefill.mtpCache, moe.Resident)
	}
	if err == nil && prefill.dflashDir != "" {
		err = loadQwen4DFlash(prefill.dflashDir, prefill.dflashFormat, prefill.dflashBlock, prefill.dflashAdaptive,
			prefill.dflashVocabLimit, prefill.dflashTree, prefill.dflashPromptLookup, prefill.batchDFlash, moe.Resident, model.Decoder)
	}
	if err != nil {
		if model.CloseDevice != nil {
			_ = model.CloseDevice()
		}
		return eos.Qwen4ServerModel{}, err
	}
	return model, nil
}

func loadStockQwen4MTP(ctx context.Context, cache string, resident any) error {
	device, ok := resident.(backend.Qwen4MTPExecutor)
	if !ok {
		return fmt.Errorf("stock Qwen4 MTP requires a CUDA or Metal resident decoder")
	}
	stock, err := qwen4checkpoint.Open(ctx, cache)
	if err != nil {
		return err
	}
	experts, err := stock.MTPExpertBanks()
	if err != nil {
		return err
	}
	if err := eos.LoadQwen4MTP(stock.Config, stock.ReadLocal, experts, device); err != nil {
		return fmt.Errorf("load stock Qwen4 MTP: %w", err)
	}
	fmt.Fprintf(os.Stderr, "Loaded resident stock Qwen4 MTP from revision %s\n", qwen4checkpoint.Revision)
	return nil
}

func loadQwen4DFlash(dir, format string, blockOverride int, adaptiveMode string, vocabLimit int, treeMode string, promptLookup, batchDFlash bool, resident any, decoder *eos.Qwen4TextModel) error {
	device, ok := resident.(backend.Qwen4DFlashExecutor)
	if !ok {
		return fmt.Errorf("Qwen4 DFlash2 requires a Metal or CUDA resident decoder supporting DFlash2")
	}
	if format == "" {
		format = "bf16"
	}
	bundle, err := eos.LoadQwen4DFlashDirMode(dir, format)
	if err != nil {
		return fmt.Errorf("load Qwen4 DFlash2 from %s: %w", dir, err)
	}
	if blockOverride > 0 {
		if blockOverride > bundle.Weights.Config.BlockSize {
			return fmt.Errorf("DFlash2 --qwen4-dflash-block %d exceeds checkpoint block_size %d", blockOverride, bundle.Weights.Config.BlockSize)
		}
		bundle.Weights.Config.BlockSize = blockOverride
	}
	if err := device.LoadQwen4DFlash(bundle.Weights); err != nil {
		return fmt.Errorf("install resident Qwen4 DFlash2: %w", err)
	}
	if bundle.Selector != nil {
		if gpuSel, ok := resident.(backend.Qwen4DFlashGPUSelectorExecutor); ok {
			if err := gpuSel.LoadQwen4DFlashSelectorCodebooks(bundle.Selector.VocabSize, bundle.Selector.Rank, bundle.Selector.TopK,
				bundle.Selector.OutputMult, bundle.Selector.PredCodebook, bundle.Selector.SuccCodebook); err != nil {
				return fmt.Errorf("install DFlash2 GPU selector codebooks: %w", err)
			}
		}
	}
	if vocabLimit > 0 {
		if sv, ok := resident.(backend.Qwen4DFlashShortVocabExecutor); ok {
			maxVocab := vocabLimit
			if bundle.Selector != nil && bundle.Selector.VocabSize > 0 {
				maxVocab = min(vocabLimit, bundle.Selector.VocabSize)
			}
			ids := make([]int32, maxVocab)
			for i := range ids {
				ids[i] = int32(i)
			}
			if err := sv.EnableDFlashShortVocab(ids); err != nil {
				return fmt.Errorf("enable DFlash2 short-vocab shortlist (%d): %w", maxVocab, err)
			}
		}
	}
	adaptive := false
	switch strings.ToLower(strings.TrimSpace(adaptiveMode)) {
	case "", "auto":
		adaptive = blockOverride == 0
	case "true":
		adaptive = true
	case "false":
		adaptive = false
	default:
		return fmt.Errorf("invalid --qwen4-dflash-adaptive %q", adaptiveMode)
	}
	decoder.SetDFlash(bundle.Selector, bundle.Weights.Config.BlockSize, bundle.Weights.Config.MaskTokenID)
	decoder.SetDFlashAdaptive(adaptive)
	decoder.SetDFlashPromptLookup(promptLookup)
	decoder.SetDFlashTree(treeMode)
	decoder.SetBatchDFlash(batchDFlash)
	fmt.Fprintf(os.Stderr, "Loaded resident Qwen4 DFlash2 (%d layers, block=%d, adaptive=%v, format=%s, tree=%s, lookup=%v, batch=%v, vocab_limit=%d, taps=%v) from %s\n",
		bundle.Weights.Config.NumLayers, bundle.Weights.Config.BlockSize, adaptive, format, treeMode, promptLookup, batchDFlash, vocabLimit, bundle.Weights.Config.TargetLayerIDs, dir)
	return nil
}
