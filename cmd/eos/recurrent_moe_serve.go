package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"m31labs.dev/eos/internal/moecheckpoint"
	eos "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/backends/cuda"
)

type recurrentMoEPrefillConfig struct {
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
	q4CacheBytes                                                   int64
	q4CachePolicy                                                  string
}

func openRecurrentMoEServeModel(ctx context.Context, openOpts moecheckpoint.OpenOptions, alias, format, storage, denseName, head string, device, limit, normBytes int,
	prefill recurrentMoEPrefillConfig) (eos.RecurrentMoEServerModel, error) {
	cache := openOpts.Dir
	packing, err := backend.ParseExpertPacking(format)
	if err != nil {
		return eos.RecurrentMoEServerModel{}, err
	}
	if storage != "gpu" && storage != "disk" && storage != "host" {
		return eos.RecurrentMoEServerModel{}, fmt.Errorf("RecurrentMoE storage must be gpu, host, or disk")
	}
	if prefill.hostOnly && storage == "gpu" {
		return eos.RecurrentMoEServerModel{}, fmt.Errorf("CPU RecurrentMoE requires host or disk expert storage")
	}
	if !prefill.hostOnly && storage != "gpu" && packing == backend.ExpertTQ3 {
		return eos.RecurrentMoEServerModel{}, fmt.Errorf("TQ3 with host or disk expert storage requires CPU execution")
	}
	if normBytes != 0 && (packing != backend.ExpertTQ3 || (normBytes != 1 && normBytes != 4)) {
		return eos.RecurrentMoEServerModel{}, fmt.Errorf("RecurrentMoE TQ3 norms must use 0, 1, or 4 bytes")
	}
	dense, err := eos.ParseWeightQuantFormat(denseName)
	if err != nil {
		return eos.RecurrentMoEServerModel{}, err
	}
	gpuBackend := prefill.gpuBackend
	if !prefill.hostOnly {
		gpuBackend, err = resolveRecurrentMoEBackend(gpuBackend, false, runtime.GOOS, nil)
		if err != nil {
			return eos.RecurrentMoEServerModel{}, err
		}
	}
	// Full resident GPU promotion: when using GPU-resident TQ3 + Q4 dense weights,
	// auto-enable the entire resident GPU stack unless --recurrent-moe-profile=conservative
	// or explicit per-stage flags were provided. This lets a single command launch
	// full resident decode+TTC on CUDA, Metal 4, and Vulkan 1.1 out of the box.
	profileMode := strings.ToLower(strings.TrimSpace(prefill.profile))
	pagedQ4 := prefill.q4CacheBytes > 0
	if pagedQ4 {
		if prefill.hostOnly || gpuBackend != "cuda" || storage != "disk" || packing != backend.ExpertQ4 || dense != eos.WeightFormatQ4 || profileMode != "resident" {
			return eos.RecurrentMoEServerModel{}, fmt.Errorf("paged Q4 requires CUDA, disk storage, Q4 experts, Q4 dense weights and the resident profile")
		}
		if prefill.expertUVALayers > 0 || prefill.expertUVABanks != 0 || prefill.expertTile > 4 || prefill.bankPool != nil ||
			prefill.promptLookup || prefill.mtpCache != "" || prefill.dflashDir != "" {
			return eos.RecurrentMoEServerModel{}, fmt.Errorf("paged Q4 does not support UVA, tiled TQ3, shared banks or speculation")
		}
	}
	allStagesDefault := head == "cpu" && prefill.shared == "cpu" && prefill.router == "cpu" &&
		prefill.delta == "cpu" && prefill.residual == "cpu" && prefill.indexed == "cpu" &&
		prefill.decode == "cpu" && prefill.routerDecode == "cpu" && prefill.resident == "cpu" &&
		prefill.block <= 1
	shouldPromoteResident := !prefill.hostOnly && storage == "gpu" &&
		packing == backend.ExpertTQ3 && dense == eos.WeightFormatQ4 &&
		profileMode != "conservative" &&
		(profileMode == "resident" || (allStagesDefault && (profileMode == "auto" || gpuBackend == "metal" || gpuBackend == "vulkan")))
	if shouldPromoteResident || pagedQ4 {
		if pagedQ4 {
			if prefill.block == 1 {
				prefill.block = 64
			}
		} else if prefill.block < 2 {
			switch gpuBackend {
			case "cuda":
				prefill.block = 256
				if prefill.expertTile == 0 || prefill.expertTile == 4 {
					prefill.expertTile = 16
				}
			case "metal":
				prefill.block = 128
			default:
				prefill.block = 64
			}
		} else if gpuBackend == "cuda" && (prefill.expertTile == 0 || prefill.expertTile == 4) && prefill.block >= 256 {
			prefill.expertTile = 16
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
		prefill.deviceReadout = true
		if !pagedQ4 {
			prefill.decodeGraph = true
			fmt.Fprintf(os.Stderr, "RecurrentMoE resident profile active on %s (block=%d, tile=%d, decode_graph=true, device_readout=true)\n", gpuBackend, prefill.block, max(4, prefill.expertTile))
		}
	}
	if normalizeRecurrentMoEStage(head) == "" {
		return eos.RecurrentMoEServerModel{}, fmt.Errorf("RecurrentMoE vocabulary head must be cpu, gpu, cuda, metal, or vulkan")
	}
	headGPU := isRecurrentMoEGPUStage(head)
	if headGPU && !pagedQ4 && (storage != "gpu" || dense != eos.WeightFormatQ4) {
		return eos.RecurrentMoEServerModel{}, fmt.Errorf("RecurrentMoE GPU vocabulary head requires GPU expert storage and Q4 dense weights")
	}
	if normalizeRecurrentMoEStage(prefill.shared) == "" {
		return eos.RecurrentMoEServerModel{}, fmt.Errorf("RecurrentMoE shared expert backend must be cpu, gpu, cuda, metal, or vulkan")
	}
	sharedGPU := isRecurrentMoEGPUStage(prefill.shared)
	if sharedGPU && !pagedQ4 && storage != "gpu" {
		return eos.RecurrentMoEServerModel{}, fmt.Errorf("RecurrentMoE GPU shared experts require GPU-resident routed experts")
	}
	if prefill.block < 1 || prefill.block > backend.MaxResidentExpertPrefillBlock {
		return eos.RecurrentMoEServerModel{}, fmt.Errorf("RecurrentMoE prefill block must be between 1 and %d", backend.MaxResidentExpertPrefillBlock)
	}
	if prefill.block > 1 && !pagedQ4 && (storage != "gpu" || packing != backend.ExpertTQ3) {
		return eos.RecurrentMoEServerModel{}, fmt.Errorf("RecurrentMoE block prefill requires GPU-resident TQ3 experts")
	}
	if normalizeRecurrentMoEStage(prefill.router) == "" {
		return eos.RecurrentMoEServerModel{}, fmt.Errorf("RecurrentMoE router prefill backend must be cpu, gpu, cuda, metal, or vulkan")
	}
	routerGPU := isRecurrentMoEGPUStage(prefill.router)
	if routerGPU && prefill.block < 2 {
		return eos.RecurrentMoEServerModel{}, fmt.Errorf("RecurrentMoE GPU router prefill requires block prefill")
	}
	for _, stage := range []struct{ name, backend string }{
		{"DeltaNet", prefill.delta}, {"residual mixing", prefill.residual}, {"indexed attention", prefill.indexed},
	} {
		if normalizeRecurrentMoEStage(stage.backend) == "" {
			return eos.RecurrentMoEServerModel{}, fmt.Errorf("RecurrentMoE %s prefill backend must be cpu, gpu, cuda, metal, or vulkan", stage.name)
		}
		if isRecurrentMoEGPUStage(stage.backend) && (prefill.block < 2 || dense != eos.WeightFormatQ4) {
			return eos.RecurrentMoEServerModel{}, fmt.Errorf("RecurrentMoE GPU %s requires block prefill and Q4 dense weights", stage.name)
		}
	}
	deltaGPU := isRecurrentMoEGPUStage(prefill.delta)
	residualGPU := isRecurrentMoEGPUStage(prefill.residual)
	indexedGPU := isRecurrentMoEGPUStage(prefill.indexed)
	if normalizeRecurrentMoEStage(prefill.decode) == "" {
		return eos.RecurrentMoEServerModel{}, fmt.Errorf("RecurrentMoE dense decode backend must be cpu, gpu, cuda, metal, or vulkan")
	}
	decodeGPU := isRecurrentMoEGPUStage(prefill.decode)
	if decodeGPU && (!deltaGPU || !residualGPU || !indexedGPU) {
		return eos.RecurrentMoEServerModel{}, fmt.Errorf("RecurrentMoE GPU dense decode requires all three GPU prefill stages")
	}
	if normalizeRecurrentMoEStage(prefill.routerDecode) == "" {
		return eos.RecurrentMoEServerModel{}, fmt.Errorf("RecurrentMoE decode router backend must be cpu, gpu, cuda, metal, or vulkan")
	}
	routerDecodeGPU := isRecurrentMoEGPUStage(prefill.routerDecode)
	if routerDecodeGPU && (!decodeGPU || !sharedGPU) {
		return eos.RecurrentMoEServerModel{}, fmt.Errorf("RecurrentMoE GPU decode routing requires GPU dense decode and shared experts")
	}
	if normalizeRecurrentMoEStage(prefill.resident) == "" {
		return eos.RecurrentMoEServerModel{}, fmt.Errorf("RecurrentMoE resident prefill must be cpu, gpu, cuda, metal, or vulkan")
	}
	residentGPU := isRecurrentMoEGPUStage(prefill.resident)
	if residentGPU && !routerDecodeGPU {
		return eos.RecurrentMoEServerModel{}, fmt.Errorf("RecurrentMoE resident prefill requires GPU decode routing")
	}
	source, err := moecheckpoint.OpenRecurrent(ctx, openOpts)
	if err != nil {
		return eos.RecurrentMoEServerModel{}, err
	}
	modelName := strings.TrimSpace(alias)
	if modelName == "" {
		modelName = source.Model
	}
	if strings.TrimSpace(modelName) == "" {
		modelName = filepath.Base(source.Dir)
	}
	fmt.Fprintf(os.Stderr, "Loading RecurrentMoE checkpoint %s at revision %s\n", modelName, source.Revision)
	tok, err := source.Tokenizer()
	if err != nil {
		return eos.RecurrentMoEServerModel{}, err
	}
	cfg := source.Config
	model := eos.RecurrentMoEServerModel{Tokenizer: tok, Name: modelName, Packing: packing, Storage: storage, MaxContext: limit}
	moe := eos.RecurrentMoEMoEOptions{ExpertFormat: eos.WeightFormatQ4, SharedBF16: sharedGPU, RouterPrefillBF16: routerGPU}
	if sharedGPU && prefill.sharedFormat != "" {
		moe.SharedFormat = prefill.sharedFormat
	}
	var vocabHead eos.RecurrentMoEVocabHead
	var deltaNet backend.DeltaNetPrefillExecutor
	var residual backend.ResidualMixExecutor
	var indexed backend.IndexedAttentionExecutor
	var decode backend.DeltaNetDecodeExecutor
	var routedDecode backend.RecurrentMoERoutedDecodeExecutor
	var prefetchPLE func([]eos.RecurrentMoETensorRow) error
	var preparedPLERead eos.RecurrentMoETensorReader
	var preparedPLEBatch eos.RecurrentMoETensorBatchReader
	if source.NGramTablesPrepared() {
		if residentGPU {
			preparedPLERead = source.ReadLocal
			preparedPLEBatch = source.ReadLocalBatch
		}
		fmt.Fprintf(os.Stderr, "PLE n-gram tables: offline local (%s, zero network calls)\n", source.NGramStorageMode())
	} else {
		fmt.Fprintf(os.Stderr, "PLE n-gram tables: on-demand remote fallback (tip: run `eos recurrent-moe prepare --dir %s --ngram-on-disk --ngram-format q4 --stream-ranges` for 10.7 GiB offline serving)\n", cache)
		if prefill.pleWorkers > 0 {
			prefetchPLE = func(rows []eos.RecurrentMoETensorRow) error {
				return source.PrefetchRows(rows, 0, prefill.pleWorkers, nil)
			}
		}
	}
	if pagedQ4 {
		read, size, err := source.ExpertPages(packing, false)
		if err != nil {
			return eos.RecurrentMoEServerModel{}, err
		}
		resident, err := cuda.NewPagedQ4ExpertsWithPolicy(ctx, device, cfg.HiddenSize, cfg.ExpertWidth, cfg.ExpertsPerToken, cfg.NumLayers, cfg.NumExperts, read, prefill.q4CacheBytes, prefill.block, prefill.q4CachePolicy)
		if err != nil {
			return eos.RecurrentMoEServerModel{}, err
		}
		resident.EnablePagedQ4ReadAhead()
		// Select the reader during setup, before any pager worker can start.
		readPage := source.ReadQ4ExpertInto
		mapped, stageErr := resident.EnablePagedQ4Decode(func(layer, id int, gate, down []byte) error {
			return readPage(layer, id, gate, down)
		})
		if stageErr != nil {
			fmt.Fprintf(os.Stderr, "Q4 decode using synchronous paging: %v\n", stageErr)
		}
		graph := false
		if mapped || prefill.decodeGraph {
			if err := resident.EnableRoutedDecodeGraph(); err != nil {
				if prefill.decodeGraph {
					_ = resident.Close()
					return eos.RecurrentMoEServerModel{}, fmt.Errorf("enable paged Q4 decode graph: %w", err)
				}
				fmt.Fprintf(os.Stderr, "Q4 decode graph unavailable: %v\n", err)
			} else {
				graph = true
			}
		}
		fmt.Fprintf(os.Stderr, "RecurrentMoE paged Q4 resident profile (block=%d, mapped_decode=%t, decode_graph=%t, device_readout=true)\n", prefill.block, mapped, graph)
		stats := resident.Stats()
		fmt.Fprintf(os.Stderr, "Paging %d bytes of Q4 experts through %d CUDA slots (%d bytes)\n", size, stats.CacheSlots, stats.CacheBytes)
		moe.Resident = resident
		vocabHead, deltaNet, residual = resident, resident, resident
		indexed, decode, routedDecode = resident, resident, resident
		model.ActiveBackend, model.CloseDevice = "cuda_paged", resident.Close
		if mapped {
			files, err := source.OpenQ4ExpertFiles()
			if err != nil {
				return eos.RecurrentMoEServerModel{}, errors.Join(fmt.Errorf("open mapped Q4 expert files: %w", err), resident.Close())
			}
			if files != nil {
				readPage = files.ReadInto
				model.CloseDevice = func() error {
					return errors.Join(resident.Close(), files.Close())
				}
			}
		}
		model.ExpertStats = func() any { return resident.Stats() }
	} else if storage == "gpu" {
		read, size, err := source.ExpertBanks(packing)
		if err != nil {
			return eos.RecurrentMoEServerModel{}, err
		}
		fmt.Fprintf(os.Stderr, "Loading %d bytes of prepared %s expert weights on %s\n", size, packing, gpuBackend)
		opened, err := openRecurrentMoEResidentDevice(ctx, gpuBackend, device, cfg, packing, read, normBytes, prefill.expertUVALayers, prefill.expertUVABanks, prefill.bankPool)
		if err != nil {
			return eos.RecurrentMoEServerModel{}, err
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
			return eos.RecurrentMoEServerModel{}, fmt.Errorf("resident GPU expert counters disagree with the checkpoint bank")
		}
		moe.Resident = resident
		if prefill.block > 1 {
			tile := prefill.expertTile
			if tile == 0 {
				tile = 4
			}
			if err := resident.EnableTQ3PrefillWithTile(prefill.block, tile); err != nil {
				_ = resident.Close()
				return eos.RecurrentMoEServerModel{}, err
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
				return eos.RecurrentMoEServerModel{}, err
			}
		}
		model.ActiveBackend, model.CloseDevice = opened.activeBackend, resident.Close
		model.ExpertStats = opened.statsFn
	} else {
		read, size, err := source.ExpertPages(packing, storage == "host")
		if err != nil {
			return eos.RecurrentMoEServerModel{}, err
		}
		if prefill.hostOnly {
			moe.Packed = read
			if packing == backend.ExpertTQ3 {
				moe.Resident, err = eos.NewRecurrentMoEHostTQ3(cfg, read, normBytes)
				if err != nil {
					return eos.RecurrentMoEServerModel{}, err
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
				return eos.RecurrentMoEServerModel{}, fmt.Errorf("RecurrentMoE %s backend requires --recurrent-moe-expert-storage gpu", gpuBackend)
			}
			staged, err := cuda.NewRoutedQ4(device, cfg.HiddenSize, cfg.ExpertWidth, cfg.ExpertsPerToken)
			if err != nil {
				return eos.RecurrentMoEServerModel{}, err
			}
			moe.Packed, moe.Accelerator = read, staged
			model.ActiveBackend, model.CloseDevice = "cuda_paged", staged.Close
			model.ExpertStats = func() any { return staged.Stats() }
		}
	}
	var draftRead eos.RecurrentMoETensorReader
	if prefill.promptLookup || prefill.mtpCache != "" || prefill.dflashDir != "" {
		draftRead = source.ReadLocal
	}
	residentMaxCtx := 0
	if residentGPU {
		capLimit := 12288
		if sparse, ok := indexed.(backend.RecurrentMoESparseIndexerExecutor); ok && sparse.SupportsSparseIndexer() {
			capLimit = cfg.MaxPositions
		} else if sparse, ok := routedDecode.(backend.RecurrentMoESparseIndexerExecutor); ok && sparse.SupportsSparseIndexer() {
			capLimit = cfg.MaxPositions
		}
		residentMaxCtx = min(max(limit, 4096), capLimit)
	}
	model.Decoder, err = eos.NewRecurrentMoETextModel(cfg, source.Read, eos.RecurrentMoETextOptions{DenseFormat: dense, MoE: moe, VocabHead: vocabHead,
		PrefillBlockSize: prefill.block, DeltaNetPrefill: deltaNet, ResidualPrefill: residual, IndexedPrefill: indexed,
		DenseDecode: decode, RoutedDecode: routedDecode, ResidentPrefill: residentGPU, DeviceReadout: prefill.deviceReadout,
		PrefetchPLE: prefetchPLE, PreparedPLERead: preparedPLERead, PreparedPLEBatchRead: preparedPLEBatch, EmbeddingCacheBytes: prefill.embeddingCacheBytes,
		DraftRead: draftRead, MTPDraftTokens: prefill.mtpTokens, ResidentMaxContext: residentMaxCtx,
		LayerLoaded: func(layer int) { fmt.Fprintf(os.Stderr, "Loaded decoder layer %d/%d\n", layer+1, cfg.NumLayers) }})
	if err == nil && prefill.mtpCache != "" {
		err = loadStockRecurrentMoEMTP(ctx, prefill.mtpCache, moe.Resident)
	}
	if err == nil && prefill.dflashDir != "" {
		err = loadRecurrentMoEDFlash(prefill.dflashDir, prefill.dflashFormat, prefill.dflashBlock, prefill.dflashAdaptive,
			prefill.dflashVocabLimit, prefill.dflashTree, prefill.dflashPromptLookup, prefill.batchDFlash, moe.Resident, model.Decoder)
	}
	if err != nil {
		if model.CloseDevice != nil {
			_ = model.CloseDevice()
		}
		return eos.RecurrentMoEServerModel{}, err
	}
	return model, nil
}

func loadStockRecurrentMoEMTP(ctx context.Context, cache string, resident any) error {
	device, ok := resident.(backend.RecurrentMoEMTPExecutor)
	if !ok {
		return fmt.Errorf("stock RecurrentMoE MTP requires a CUDA or Metal resident decoder")
	}
	stock, err := moecheckpoint.OpenRecurrent(ctx, moecheckpoint.OpenOptions{Dir: cache})
	if err != nil {
		return err
	}
	experts, err := stock.MTPExpertBanks()
	if err != nil {
		return err
	}
	if err := eos.LoadRecurrentMoEMTP(stock.Config, stock.ReadLocal, experts, device); err != nil {
		return fmt.Errorf("load stock RecurrentMoE MTP: %w", err)
	}
	fmt.Fprintf(os.Stderr, "Loaded resident stock RecurrentMoE MTP from revision %s\n", stock.Revision)
	return nil
}

func loadRecurrentMoEDFlash(dir, format string, blockOverride int, adaptiveMode string, vocabLimit int, treeMode string, promptLookup, batchDFlash bool, resident any, decoder *eos.RecurrentMoETextModel) error {
	device, ok := resident.(backend.RecurrentMoEDFlashExecutor)
	if !ok {
		return fmt.Errorf("RecurrentMoE DFlash2 requires a Metal or CUDA resident decoder supporting DFlash2")
	}
	if format == "" {
		format = "bf16"
	}
	bundle, err := eos.LoadRecurrentMoEDFlashDirMode(dir, format)
	if err != nil {
		return fmt.Errorf("load RecurrentMoE DFlash2 from %s: %w", dir, err)
	}
	if blockOverride > 0 {
		if blockOverride > bundle.Weights.Config.BlockSize {
			return fmt.Errorf("DFlash2 --recurrent-moe-dflash-block %d exceeds checkpoint block_size %d", blockOverride, bundle.Weights.Config.BlockSize)
		}
		bundle.Weights.Config.BlockSize = blockOverride
	}
	if err := device.LoadRecurrentMoEDFlash(bundle.Weights); err != nil {
		return fmt.Errorf("install resident RecurrentMoE DFlash2: %w", err)
	}
	if bundle.Selector != nil {
		if gpuSel, ok := resident.(backend.RecurrentMoEDFlashGPUSelectorExecutor); ok {
			if err := gpuSel.LoadRecurrentMoEDFlashSelectorCodebooks(bundle.Selector.VocabSize, bundle.Selector.Rank, bundle.Selector.TopK,
				bundle.Selector.OutputMult, bundle.Selector.PredCodebook, bundle.Selector.SuccCodebook); err != nil {
				return fmt.Errorf("install DFlash2 GPU selector codebooks: %w", err)
			}
		}
	}
	if vocabLimit > 0 {
		if sv, ok := resident.(backend.RecurrentMoEDFlashShortVocabExecutor); ok {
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
		return fmt.Errorf("invalid --recurrent-moe-dflash-adaptive %q", adaptiveMode)
	}
	decoder.SetDFlash(bundle.Selector, bundle.Weights.Config.BlockSize, bundle.Weights.Config.MaskTokenID)
	decoder.SetDFlashAdaptive(adaptive)
	decoder.SetDFlashPromptLookup(promptLookup)
	decoder.SetDFlashTree(treeMode)
	decoder.SetBatchDFlash(batchDFlash)
	fmt.Fprintf(os.Stderr, "Loaded resident RecurrentMoE DFlash2 (%d layers, block=%d, adaptive=%v, format=%s, tree=%s, lookup=%v, batch=%v, vocab_limit=%d, taps=%v) from %s\n",
		bundle.Weights.Config.NumLayers, bundle.Weights.Config.BlockSize, adaptive, format, treeMode, promptLookup, batchDFlash, vocabLimit, bundle.Weights.Config.TargetLayerIDs, dir)
	return nil
}
