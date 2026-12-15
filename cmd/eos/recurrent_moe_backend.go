package main

import (
	"context"
	"fmt"
	"strings"

	eos "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/backends/cuda"
)

type recurrentMoEResidentStats struct {
	ResidentExpertBytes     uint64
	ResidentExpertUVABytes  uint64
	ResidentExpertUVALayers int
	ResidentExpertUVABanks  int
	StartupExpertBytes      uint64
	ReusedExpertBytes       uint64
	TQ3NormBytes            int
}

type recurrentMoEResidentDevice interface {
	backend.ResidentExpertExecutor
	backend.DeltaNetPrefillExecutor
	backend.ResidualMixExecutor
	backend.IndexedAttentionExecutor
	backend.DeltaNetDecodeExecutor
	backend.RecurrentMoERoutedDecodeExecutor
	eos.RecurrentMoEVocabHead
	EnableTQ3PrefillWithTile(block, tile int) error
	EnableRoutedDecodeGraph() error
	Close() error
}

type openedRecurrentMoEResident struct {
	device        recurrentMoEResidentDevice
	activeBackend string
	stats         recurrentMoEResidentStats
	statsFn       func() any
}

func normalizeRecurrentMoEStage(val string) string {
	switch strings.ToLower(strings.TrimSpace(val)) {
	case "cpu":
		return "cpu"
	case "gpu", "cuda", "metal", "vulkan":
		return "gpu"
	default:
		return ""
	}
}

func isRecurrentMoEGPUStage(val string) bool {
	return normalizeRecurrentMoEStage(val) == "gpu"
}

// resolveRecurrentMoEBackend selects the active RecurrentMoE execution backend from explicit
// CLI flags, host-only override, host OS, and live capability probes.
func resolveRecurrentMoEBackend(requested string, hostOnly bool, hostOS string, reports []eos.BackendCapabilityReport) (string, error) {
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
		return "", fmt.Errorf("the RecurrentMoE serving path supports cpu, cuda, metal, or vulkan (got %q)", req)
	}
}

func openRecurrentMoEResidentDevice(ctx context.Context, gpuBackend string, device int, cfg eos.RecurrentMoETextConfig,
	packing backend.ExpertPacking, read backend.ExpertBankReader, normBytes, uvaLayers, uvaBanks int,
	bankPool *cuda.ResidentExpertBankPool) (openedRecurrentMoEResident, error) {
	switch gpuBackend {
	case "", "cuda":
		var resident *cuda.ResidentExperts
		var err error
		if bankPool != nil {
			resident, err = bankPool.Load(ctx, device, cfg.HiddenSize, cfg.ExpertWidth, cfg.ExpertsPerToken,
				cfg.NumLayers, cfg.NumExperts, eos.RecurrentMoETQ3Spec(), read)
		} else {
			resident, err = cuda.NewResidentExpertsWithUVABanks(ctx, device, cfg.HiddenSize, cfg.ExpertWidth, cfg.ExpertsPerToken,
				cfg.NumLayers, cfg.NumExperts, packing, eos.RecurrentMoETQ3Spec(), read, normBytes, uvaLayers, uvaBanks)
		}
		if err != nil {
			return openedRecurrentMoEResident{}, err
		}
		s := resident.Stats()
		return openedRecurrentMoEResident{
			device:        resident,
			activeBackend: "cuda_resident",
			stats: recurrentMoEResidentStats{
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
		return openRecurrentMoEMetalResident(ctx, cfg, packing, read, normBytes)
	case "vulkan":
		return openRecurrentMoEVulkanResident(ctx, cfg, packing, read, normBytes)
	default:
		return openedRecurrentMoEResident{}, fmt.Errorf("unsupported RecurrentMoE GPU backend %q", gpuBackend)
	}
}
