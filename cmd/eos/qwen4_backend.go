package main

import (
	"context"
	"fmt"
	"strings"

	eos "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/backends/cuda"
)

type qwen4ResidentStats struct {
	ResidentExpertBytes     uint64
	ResidentExpertUVABytes  uint64
	ResidentExpertUVALayers int
	ResidentExpertUVABanks  int
	StartupExpertBytes      uint64
	ReusedExpertBytes       uint64
	TQ3NormBytes            int
}

type qwen4ResidentDevice interface {
	backend.ResidentExpertExecutor
	backend.DeltaNetPrefillExecutor
	backend.ResidualMixExecutor
	backend.IndexedAttentionExecutor
	backend.DeltaNetDecodeExecutor
	backend.Qwen4RoutedDecodeExecutor
	eos.Qwen4VocabHead
	EnableTQ3PrefillWithTile(block, tile int) error
	EnableRoutedDecodeGraph() error
	Close() error
}

type openedQwen4Resident struct {
	device        qwen4ResidentDevice
	activeBackend string
	stats         qwen4ResidentStats
	statsFn       func() any
}

func normalizeQwen4Stage(val string) string {
	switch strings.ToLower(strings.TrimSpace(val)) {
	case "cpu":
		return "cpu"
	case "gpu", "cuda", "metal", "vulkan":
		return "gpu"
	default:
		return ""
	}
}

func isQwen4GPUStage(val string) bool {
	return normalizeQwen4Stage(val) == "gpu"
}

// resolveQwen4Backend selects the active Qwen4 execution backend from explicit
// CLI flags, host-only override, host OS, and live capability probes.
func resolveQwen4Backend(requested string, hostOnly bool, hostOS string, reports []eos.BackendCapabilityReport) (string, error) {
	req := strings.ToLower(strings.TrimSpace(requested))
	if hostOnly {
		if req != "" && req != "cpu" && req != "auto" {
			return "", fmt.Errorf("--host-only conflicts with --lm-backend %s", req)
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
		if hostOS == "darwin" {
			if avail("metal", true) {
				return "metal", nil
			}
			return "metal", nil
		}
		if avail("cuda", false) {
			return "cuda", nil
		}
		if avail("vulkan", true) {
			return "vulkan", nil
		}
		return "cuda", nil
	default:
		return "", fmt.Errorf("the Qwen4 serving path supports cpu, cuda, metal, or vulkan (got %q)", req)
	}
}

func openQwen4ResidentDevice(ctx context.Context, gpuBackend string, device int, cfg eos.Qwen4TextConfig,
	packing backend.ExpertPacking, read backend.ExpertBankReader, normBytes, uvaLayers, uvaBanks int,
	bankPool *cuda.ResidentExpertBankPool) (openedQwen4Resident, error) {
	switch gpuBackend {
	case "", "cuda":
		var resident *cuda.ResidentExperts
		var err error
		if bankPool != nil {
			resident, err = bankPool.Load(ctx, device, cfg.HiddenSize, cfg.ExpertWidth, cfg.ExpertsPerToken,
				cfg.NumLayers, cfg.NumExperts, eos.Qwen4TQ3Spec(), read)
		} else {
			resident, err = cuda.NewResidentExpertsWithUVABanks(ctx, device, cfg.HiddenSize, cfg.ExpertWidth, cfg.ExpertsPerToken,
				cfg.NumLayers, cfg.NumExperts, packing, eos.Qwen4TQ3Spec(), read, normBytes, uvaLayers, uvaBanks)
		}
		if err != nil {
			return openedQwen4Resident{}, err
		}
		s := resident.Stats()
		return openedQwen4Resident{
			device:        resident,
			activeBackend: "cuda_resident",
			stats: qwen4ResidentStats{
				ResidentExpertBytes:     s.ResidentExpertBytes,
				ResidentExpertUVABytes:  s.ResidentExpertUVABytes,
				ResidentExpertUVALayers: s.ResidentExpertUVALayers,
				ResidentExpertUVABanks:  s.ResidentExpertUVABanks,
				StartupExpertBytes:      s.StartupExpertBytes,
				ReusedExpertBytes:       s.ReusedExpertBytes,
				TQ3NormBytes:            s.TQ3NormBytes,
			},
			statsFn: func() any { return resident.Stats() },
		}, nil
	case "metal":
		return openQwen4MetalResident(ctx, cfg, packing, read, normBytes)
	case "vulkan":
		return openQwen4VulkanResident(ctx, cfg, packing, read, normBytes)
	default:
		return openedQwen4Resident{}, fmt.Errorf("unsupported Qwen4 GPU backend %q", gpuBackend)
	}
}
