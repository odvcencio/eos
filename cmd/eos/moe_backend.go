package main

import (
	"context"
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

// openedMoEDevice holds a resident LoopedMoE expert device (or the CPU
// fallback) together with its optional device vocabulary head.
type openedMoEDevice struct {
	Experts       backend.ResidentExpertExecutor
	VocabHead     eos.VocabHeadExecutor
	ActiveBackend string
	Close         func() error
	ExpertBytes   int64

	gpu *cuda.ResidentExperts
}

func moeDeviceCloseNoop() error { return nil }

// resolveMoEBackend selects the active LoopedMoE execution backend from the
// explicit request, host-only override, host OS, and live capability probes.
//
// Auto resolution is platform ordered: darwin prefers metal then cpu,
// windows and linux prefer cuda, then hardware vulkan, then cpu.
func resolveMoEBackend(requested string, hostOnly bool, hostOS string, reports []eos.BackendCapabilityReport) (string, error) {
	req := strings.ToLower(strings.TrimSpace(requested))
	if hostOnly {
		if req != "" && req != "cpu" && req != "auto" {
			return "", fmt.Errorf("--host-only conflicts with --backend %s", req)
		}
		return "cpu", nil
	}
	switch req {
	case "cpu", "cuda", "metal", "vulkan":
		return req, nil
	case "", "auto":
		if reports == nil {
			reports = eos.ProbeBackendCapabilities()
		}
		avail := func(name string, requireHW bool) bool {
			for _, r := range reports {
				if string(r.Backend) == name {
					return r.Available && (!requireHW || r.HardwareGPU)
				}
			}
			return false
		}
		osName := strings.ToLower(strings.TrimSpace(hostOS))
		if osName == "" {
			osName = runtime.GOOS
		}
		if osName == "darwin" {
			if avail("metal", true) {
				return "metal", nil
			}
			return "cpu", nil
		}
		// windows and linux (and any other host): cuda -> vulkan -> cpu.
		if avail("cuda", false) {
			return "cuda", nil
		}
		if avail("vulkan", true) {
			return "vulkan", nil
		}
		return "cpu", nil
	default:
		return "", fmt.Errorf("the LoopedMoE backend supports auto, cpu, cuda, metal, or vulkan (got %q)", req)
	}
}

func isExplicitMoEGPUBackend(requested string) bool {
	switch strings.ToLower(strings.TrimSpace(requested)) {
	case "cuda", "metal", "vulkan":
		return true
	}
	return false
}

// parseMoEKVFormat parses a LoopedMoE KV cache format: fp32, q8, or q4.
// An empty value means fp32.
func parseMoEKVFormat(value string) (eos.LoopedKVFormat, error) {
	if strings.TrimSpace(value) == "" {
		return eos.LoopedKVFP32, nil
	}
	return eos.ParseLoopedKVFormat(value)
}

// parseMoESpeculative parses a LoopedMoE speculative decoding mode:
// off, prompt (prompt-lookup), loop (early loop exit), theseus (prompt + 1-pass with Quiet-K skip), or auto.
func parseMoESpeculative(value string) (eos.LoopedSpeculativeConfig, bool, error) {
	switch strings.ToLower(strings.TrimSpace(value)) {
	case "", "off", "none", "false", "disabled":
		return eos.LoopedSpeculativeConfig{}, false, nil
	case "prompt", "prompt-lookup", "prompt_lookup", "lookup":
		return eos.LoopedSpeculativeConfig{EnablePromptLookup: true, DraftTokens: 4}, true, nil
	case "loop", "loop-early-exit", "early-exit", "early_exit":
		return eos.LoopedSpeculativeConfig{EnableLoopEarlyExit: true, DraftPasses: 1, DraftTokens: 4}, true, nil
	case "theseus", "theseus2", "quiet9":
		return eos.LoopedSpeculativeConfig{EnablePromptLookup: true, EnableLoopEarlyExit: true, DraftPasses: 1, DraftTokens: 4, SkipLayers: []int{2, 3, 4, 8, 9, 10, 14, 15, 16}}, true, nil
	case "auto", "both":
		return eos.LoopedSpeculativeConfig{EnablePromptLookup: true, EnableLoopEarlyExit: true, DraftPasses: 1, DraftTokens: 4}, true, nil
	default:
		return eos.LoopedSpeculativeConfig{}, false, fmt.Errorf("invalid speculative mode %q: want off, prompt, loop, theseus, or auto", value)
	}
}

// loadMoENeedle loads an optional .eosn v3 needle adapter.
func loadMoENeedle(path string) (*eos.MoENeedleV3, error) {
	if strings.TrimSpace(path) == "" {
		return nil, nil
	}
	needle, err := eos.LoadMoENeedleV3(strings.TrimSpace(path))
	if err != nil {
		return nil, fmt.Errorf("load needle %q: %w", path, err)
	}
	return needle, nil
}

// attachMoENeedle attaches an optional .eosn v3 needle adapter to a decoder.
func attachMoENeedle(model *eos.LoopedMoEDecoder, path string) error {
	needle, err := loadMoENeedle(path)
	if err != nil {
		return err
	}
	if needle == nil {
		return nil
	}
	if err := model.AttachNeedle(needle); err != nil {
		return fmt.Errorf("attach needle %q: %w", path, err)
	}
	return nil
}

// openMoECPUExperts loads host-resident TQ3 expert pages for CPU execution.
func openMoECPUExperts(source *moecheckpoint.Source, cfg eos.LoopedMoEConfig, packing backend.ExpertPacking, normBytes int) (backend.ResidentExpertExecutor, int64, error) {
	if packing != backend.ExpertTQ3 {
		return nil, 0, fmt.Errorf("expert format %s on the CPU backend is not supported yet; use tq3 on CPU or a GPU backend", packing)
	}
	pages, total, perr := source.ExpertPages(packing, false)
	if perr != nil {
		return nil, 0, fmt.Errorf("load expert pages (run eos moe prepare first): %w", perr)
	}
	cpuExperts, cerr := eos.NewHostRoutedTQ3(cfg, pages, normBytes)
	if cerr != nil {
		return nil, 0, cerr
	}
	return cpuExperts, total, nil
}

// openMoEResidentDevice resolves backendName and reports the device that
// would serve resident experts for the given geometry. Without checkpoint
// expert banks it can only materialise the CPU fallback: an auto request
// that resolves to a GPU backend falls back cleanly to cpu, while an
// explicitly requested GPU backend is an error. Checkpoint-backed callers
// should use openMoEResidentDeviceFromSource, which loads the banks.
func openMoEResidentDevice(ctx context.Context, backendName string, device int, hidden, expertWidth, topK, numLayers, numExperts int, packing backend.ExpertPacking, normBytes, uvaLayers int, hostOnly bool) (openedMoEDevice, error) {
	_ = ctx
	_ = device
	_ = hidden
	_ = expertWidth
	_ = topK
	_ = numLayers
	_ = numExperts
	_ = packing
	_ = normBytes
	_ = uvaLayers
	resolved, err := resolveMoEBackend(backendName, hostOnly, runtime.GOOS, nil)
	if err != nil {
		return openedMoEDevice{}, err
	}
	if resolved == "cpu" {
		return openedMoEDevice{ActiveBackend: "cpu", Close: moeDeviceCloseNoop}, nil
	}
	if !isExplicitMoEGPUBackend(backendName) {
		fmt.Fprintf(os.Stderr, "%s resident experts unavailable without checkpoint expert banks; falling back to CPU\n", resolved)
		return openedMoEDevice{ActiveBackend: "cpu", Close: moeDeviceCloseNoop}, nil
	}
	return openedMoEDevice{}, fmt.Errorf("%s resident experts unavailable without checkpoint expert banks; open the checkpoint through openMoEResidentDeviceFromSource", resolved)
}

// openMoEResidentDeviceFromSource opens resident experts for a prepared
// checkpoint. CUDA is supported on Linux and Windows (pure Go), Metal and
// Vulkan delegate to the platform helpers, and any GPU failure falls back
// to CPU unless a GPU backend was requested explicitly.
func openMoEResidentDeviceFromSource(ctx context.Context, source *moecheckpoint.Source, backendName string, device int, hidden, expertWidth, topK, numLayers, numExperts int, packing backend.ExpertPacking, normBytes, uvaLayers int, hostOnly bool, cfg eos.LoopedMoEConfig) (openedMoEDevice, error) {
	if source == nil {
		return openedMoEDevice{}, fmt.Errorf("nil LoopedMoE checkpoint source")
	}
	resolved, err := resolveMoEBackend(backendName, hostOnly, runtime.GOOS, nil)
	if err != nil {
		return openedMoEDevice{}, err
	}
	explicitGPU := isExplicitMoEGPUBackend(backendName)
	openCPU := func() (openedMoEDevice, error) {
		experts, total, cerr := openMoECPUExperts(source, cfg, packing, normBytes)
		if cerr != nil {
			return openedMoEDevice{}, cerr
		}
		return openedMoEDevice{Experts: experts, ActiveBackend: "cpu", ExpertBytes: total, Close: moeDeviceCloseNoop}, nil
	}
	if resolved == "cpu" {
		return openCPU()
	}

	var opened openedMoEDevice
	var gpuErr error
	switch resolved {
	case "cuda":
		var banks backend.ExpertBankReader
		var total int64
		banks, total, gpuErr = source.ExpertBanks(packing)
		if gpuErr == nil {
			var gpu *cuda.ResidentExperts
			gpu, gpuErr = cuda.NewResidentExpertsWithUVALayers(ctx, device, hidden, expertWidth, topK, numLayers, numExperts,
				packing, eos.DefaultTQ3Spec(), banks, normBytes, uvaLayers)
			if gpuErr == nil {
				var vocab eos.VocabHeadExecutor
				if vh, ok := any(gpu).(eos.VocabHeadExecutor); ok {
					vocab = vh
				}
				opened = openedMoEDevice{Experts: gpu, VocabHead: vocab, ActiveBackend: "cuda", ExpertBytes: total, Close: gpu.Close, gpu: gpu}
			}
		}
	case "metal":
		opened, gpuErr = openMoEMetalResident(ctx, source, device, hidden, expertWidth, topK, numLayers, numExperts, packing, normBytes, uvaLayers)
	case "vulkan":
		opened, gpuErr = openMoEVulkanResident(ctx, source, device, hidden, expertWidth, topK, numLayers, numExperts, packing, normBytes, uvaLayers)
	default:
		return openedMoEDevice{}, fmt.Errorf("unsupported LoopedMoE backend %q", resolved)
	}
	if gpuErr == nil {
		if opened.Close == nil {
			opened.Close = moeDeviceCloseNoop
		}
		return opened, nil
	}
	if explicitGPU {
		return openedMoEDevice{}, fmt.Errorf("load %s resident experts (run eos moe prepare first): %w", resolved, gpuErr)
	}
	fmt.Fprintf(os.Stderr, "%s resident experts unavailable (%v); falling back to CPU\n", resolved, gpuErr)
	return openCPU()
}

// loopedMoEConfigFromSource reads config.json and fills any missing fields
// from the checkpoint source config, mirroring runMoEGenerate.
func loopedMoEConfigFromSource(source *moecheckpoint.Source) eos.LoopedMoEConfig {
	cfg, err := eos.ReadLoopedMoEConfig(filepath.Join(source.Dir, "config.json"))
	if err != nil {
		cfg = eos.LoopedMoEConfig{}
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
	return cfg
}

// openLoopedMoEDecoderFromSource opens the resident expert device for a
// checkpoint and builds a LoopedMoEDecoder wired with the dense Q4 cache,
// KV format, and (for Q4 dense weights) the device vocabulary head.
func openLoopedMoEDecoderFromSource(ctx context.Context, source *moecheckpoint.Source, backendName string, device int, packing backend.ExpertPacking, denseFmt eos.WeightQuantFormat, kvFmt eos.LoopedKVFormat, normBytes, uvaLayers, maxContext int, hostOnly bool) (*eos.LoopedMoEDecoder, openedMoEDevice, eos.LoopedMoEConfig, error) {
	cfg := loopedMoEConfigFromSource(source)
	opened, err := openMoEResidentDeviceFromSource(ctx, source, backendName, device,
		cfg.HiddenSize, moeExpertWidth(cfg), moeExpertsPerToken(cfg), moeLayerCount(cfg), moeExpertCount(cfg),
		packing, normBytes, uvaLayers, hostOnly, cfg)
	if err != nil {
		return nil, openedMoEDevice{}, cfg, err
	}
	var vocabHead eos.VocabHeadExecutor
	if denseFmt == eos.WeightFormatQ4 {
		if opened.VocabHead != nil {
			vocabHead = opened.VocabHead
		} else if opened.gpu != nil {
			vocabHead = opened.gpu
		}
	}
	model, err := eos.NewLoopedMoEDecoder(cfg, source.Read, opened.Experts, eos.LoopedMoEOptions{
		DenseFormat:   denseFmt,
		VocabHead:     vocabHead,
		TensorPrefix:  source.TensorPrefix(),
		DenseQ4Cache:  source,
		KVFormat:      kvFmt,
		MaxContextLen: maxContext,
		HostOnly:      opened.ActiveBackend == "cpu",
	})
	if err != nil {
		if opened.Close != nil {
			_ = opened.Close()
		}
		return nil, openedMoEDevice{}, cfg, err
	}
	return model, opened, cfg, nil
}
