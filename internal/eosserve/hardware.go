package eosserve

import (
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"strconv"
	"strings"

	eosruntime "m31labs.dev/eos/runtime"
)

const giB = uint64(1) << 30
const miB = uint64(1) << 20

// HardwareProfile describes host and accelerator capacity without initializing CUDA.
type HardwareProfile struct {
	OS               string `json:"os"`
	Arch             string `json:"arch"`
	TotalRAMBytes    uint64 `json:"total_ram_bytes"`
	AvailRAMBytes    uint64 `json:"avail_ram_bytes"`
	UnifiedMemory    bool   `json:"unified_memory"`
	GPUVRAMBytes     uint64 `json:"gpu_vram_bytes"`
	PreferredBackend string `json:"preferred_backend"`
}

// ServeOptions holds universal serving flags across all model families.
type ServeOptions struct {
	ListenAddr      string
	ModelID         string
	Backend         string // auto|metal|cuda|cpu
	VRAMCapGiB      float64
	HostRAMCapGiB   float64
	KVBits          int // 0=auto, 4, or 16
	MaxCtx          int // 0=auto
	PrefillBatch    int // 0=auto
	MaxBatch        int // 0=auto
	ExpertQuant     string
	TQ3Fit          bool
	TQ3Cache        string
	PrefixCacheMiB  int // 0=auto, <0=disable
	Speculative     string
	DFlashDir       string
	DFlashMode      string
	PrefillNode     string
	DefaultThinking bool
	PinSpillMiB     uint64
	SlotPrefill     bool
	SlotPrefillSet  bool
}

// ServingPlan is the resolved consumer-hardware execution strategy.
type ServingPlan struct {
	Backend        string   `json:"backend"`
	ResidencyMode  string   `json:"residency_mode"`
	ExpertQuant    string   `json:"expert_quant,omitempty"`
	TQ3Fit         bool     `json:"tq3_fit,omitempty"`
	KVBits         int      `json:"kv_bits"`
	MaxCtx         int      `json:"max_ctx"`
	PrefillBatch   int      `json:"prefill_batch"`
	MaxBatch       int      `json:"max_batch"`
	VRAMCapGiB     float64  `json:"vram_cap_gib,omitempty"`
	HostRAMCapGiB  float64  `json:"host_ram_cap_gib,omitempty"`
	PinSpillMiB    uint64   `json:"pin_spill_mib,omitempty"`
	PrefixCacheMiB int      `json:"prefix_cache_mib"`
	Speculative    string   `json:"speculative"`
	DFlashDir      string   `json:"dflash_dir,omitempty"`
	DFlashMode     string   `json:"dflash_mode,omitempty"`
	SlotPrefill    bool     `json:"slot_prefill,omitempty"`
	Notes          []string `json:"notes,omitempty"`
}

// DetectHardware probes RAM and OS/architecture cleanly with zero GPU initialization.
func DetectHardware(explicitVRAMGiB float64) HardwareProfile {
	hw := HardwareProfile{
		OS:               runtime.GOOS,
		Arch:             runtime.GOARCH,
		PreferredBackend: "cpu",
	}
	if runtime.GOOS == "darwin" && runtime.GOARCH == "arm64" {
		hw.UnifiedMemory = true
		hw.PreferredBackend = "metal"
		if total := darwinMemSize(); total > 0 {
			hw.TotalRAMBytes = total
			hw.AvailRAMBytes = uint64(float64(total) * 0.75)
			hw.GPUVRAMBytes = uint64(float64(total) * 0.75)
		}
	} else if runtime.GOOS == "linux" {
		total, avail := linuxMemInfo()
		hw.TotalRAMBytes = total
		hw.AvailRAMBytes = avail
		hw.PreferredBackend = "cuda"
	}
	if explicitVRAMGiB > 0 {
		hw.GPUVRAMBytes = uint64(explicitVRAMGiB * float64(giB))
	}
	return hw
}

func darwinMemSize() uint64 {
	out, err := exec.Command("sysctl", "-n", "hw.memsize").Output()
	if err != nil {
		return 0
	}
	v, err := strconv.ParseUint(strings.TrimSpace(string(out)), 10, 64)
	if err != nil {
		return 0
	}
	return v
}

func linuxMemInfo() (total, avail uint64) {
	raw, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0, 0
	}
	for _, line := range strings.Split(string(raw), "\n") {
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		kb, err := strconv.ParseUint(fields[1], 10, 64)
		if err != nil {
			continue
		}
		switch fields[0] {
		case "MemTotal:":
			total = kb * 1024
		case "MemAvailable:":
			avail = kb * 1024
		}
	}
	return total, avail
}

// PlanConsumerServing computes the fastest safe serving plan for consumer hardware.
// Every explicit non-zero option overrides the auto-tuned default.
func PlanConsumerServing(info eosruntime.CheckpointInfo, hw HardwareProfile, opts ServeOptions) ServingPlan {
	backend := strings.ToLower(strings.TrimSpace(opts.Backend))
	if backend == "" || backend == "auto" {
		backend = hw.PreferredBackend
		if backend == "" {
			backend = "cpu"
		}
	}

	plan := ServingPlan{
		Backend:       backend,
		KVBits:        opts.KVBits,
		MaxCtx:        opts.MaxCtx,
		PrefillBatch:  opts.PrefillBatch,
		MaxBatch:      opts.MaxBatch,
		ExpertQuant:   strings.ToLower(strings.TrimSpace(opts.ExpertQuant)),
		TQ3Fit:        opts.TQ3Fit,
		VRAMCapGiB:    opts.VRAMCapGiB,
		HostRAMCapGiB: opts.HostRAMCapGiB,
		PinSpillMiB:   opts.PinSpillMiB,
		Speculative:   strings.ToLower(strings.TrimSpace(opts.Speculative)),
		DFlashDir:     strings.TrimSpace(opts.DFlashDir),
		DFlashMode:    strings.ToLower(strings.TrimSpace(opts.DFlashMode)),
		SlotPrefill:   opts.SlotPrefill,
	}

	if plan.DFlashDir == "" && info.CompanionDFlashDir != "" {
		plan.DFlashDir = info.CompanionDFlashDir
		plan.Notes = append(plan.Notes, "auto-detected companion DFlash-2 drafter")
	}

	if plan.KVBits == 0 {
		plan.KVBits = 4
	}

	vramBytes := hw.GPUVRAMBytes
	if plan.VRAMCapGiB > 0 {
		vramBytes = uint64(plan.VRAMCapGiB * float64(giB))
	}
	weights := info.WeightBytes

	if backend == "cpu" {
		plan.ResidencyMode = "cpu"
		if plan.MaxCtx == 0 {
			plan.MaxCtx = 8192
		}
		if plan.PrefillBatch == 0 {
			plan.PrefillBatch = 32
		}
		if plan.MaxBatch == 0 {
			plan.MaxBatch = 1
		}
		if opts.PrefixCacheMiB < 0 {
			plan.PrefixCacheMiB = 0
		} else if opts.PrefixCacheMiB > 0 {
			plan.PrefixCacheMiB = opts.PrefixCacheMiB
		} else {
			plan.PrefixCacheMiB = 256
		}
		if plan.Speculative == "" || plan.Speculative == "auto" {
			plan.Speculative = "prompt"
		}
		return plan
	}

	if hw.UnifiedMemory {
		fitCap := uint64(float64(hw.TotalRAMBytes) * 0.72)
		if hw.TotalRAMBytes == 0 || weights == 0 || weights < fitCap {
			plan.ResidencyMode = "resident"
		} else {
			plan.ResidencyMode = "disk-lru"
			plan.Notes = append(plan.Notes, "weights exceed 72% unified memory; streaming fallback enabled")
		}
		if plan.ExpertQuant == "" {
			switch {
			case info.Kind == eosruntime.CheckpointMuseGlimmer && info.QuantMode != "":
				plan.ExpertQuant = info.QuantMode
			case info.Kind == eosruntime.CheckpointMuseGlimmer:
				plan.ExpertQuant = "nvfp4"
			case info.Kind == eosruntime.CheckpointNemotronH:
				plan.ExpertQuant = "mlx4"
			case info.QuantMode != "":
				plan.ExpertQuant = info.QuantMode
			default:
				plan.ExpertQuant = "mlx4"
			}
		}
		if plan.MaxCtx == 0 {
			if info.Kind == eosruntime.CheckpointMuseGlimmer {
				plan.MaxCtx = 131072
			} else {
				plan.MaxCtx = 32768
			}
		}
		if plan.PrefillBatch == 0 {
			plan.PrefillBatch = 128
		}
		if plan.MaxBatch == 0 {
			if info.Kind == eosruntime.CheckpointMuseGlimmer {
				plan.MaxBatch = 4
			} else {
				plan.MaxBatch = 1
			}
		}
		if opts.PrefixCacheMiB < 0 {
			plan.PrefixCacheMiB = 0
		} else if opts.PrefixCacheMiB > 0 {
			plan.PrefixCacheMiB = opts.PrefixCacheMiB
		} else {
			plan.PrefixCacheMiB = 1024
		}
		if plan.Speculative == "" || plan.Speculative == "auto" {
			switch {
			case plan.DFlashDir != "" && info.Kind == eosruntime.CheckpointMuseGlimmer:
				plan.Speculative = "dflash"
			case info.Kind == eosruntime.CheckpointNemotronH:
				// 128-expert top-6 MoE fanout makes B=4..8 verify break even at best vs B=1 decode.
				// Opt in explicitly with --speculative prompt (lossless Mamba-2 rollback).
				plan.Speculative = "off"
			default:
				plan.Speculative = "prompt"
			}
		}
		if plan.DFlashMode == "" || plan.DFlashMode == "auto" {
			if plan.Speculative == "dflash" {
				plan.DFlashMode = "gpu"
			}
		}
		if !opts.SlotPrefillSet && info.Kind == eosruntime.CheckpointMuseGlimmer {
			plan.SlotPrefill = true
		}
		return plan
	}

	// Discrete consumer GPU path (e.g., 8 GB / 12 GB / 16 GB RTX / Radeon).
	if opts.PrefixCacheMiB < 0 {
		plan.PrefixCacheMiB = 0
	} else if opts.PrefixCacheMiB > 0 {
		plan.PrefixCacheMiB = opts.PrefixCacheMiB
	} else {
		plan.PrefixCacheMiB = 512
	}
	if plan.MaxCtx == 0 {
		if vramBytes > 0 && vramBytes <= 12*giB {
			plan.MaxCtx = 16384
		} else {
			plan.MaxCtx = 32768
		}
	}
	if plan.MaxBatch == 0 {
		if info.Kind == eosruntime.CheckpointMuseGlimmer && vramBytes >= 14*giB {
			plan.MaxBatch = 4
		} else {
			plan.MaxBatch = 1
		}
	}
	if !opts.SlotPrefillSet && info.Kind == eosruntime.CheckpointMuseGlimmer {
		plan.SlotPrefill = true
	}

	switch info.Kind {
	case eosruntime.CheckpointNemotronH:
		tq3Est := uint64(float64(weights) * 0.75)
		reserve := uint64(float64(giB) * 1.5)
		switch {
		case vramBytes == 0 || weights == 0 || weights+reserve <= vramBytes:
			plan.ResidencyMode = "resident"
			if plan.ExpertQuant == "" {
				plan.ExpertQuant = "mlx4"
			}
		case plan.ExpertQuant == "tq3" || (plan.ExpertQuant == "" && vramBytes > reserve && tq3Est <= vramBytes-reserve):
			plan.ResidencyMode = "resident"
			plan.ExpertQuant = "tq3"
			plan.Notes = append(plan.Notes, "auto-selected TQ3 Hadamard for 100% VRAM residency")
		default:
			plan.ResidencyMode = "disk-lru"
			if plan.ExpertQuant == "" {
				plan.ExpertQuant = "mlx4"
			}
			if plan.HostRAMCapGiB == 0 {
				plan.HostRAMCapGiB = 4.0
			}
			plan.Notes = append(plan.Notes, fmt.Sprintf("auto-selected zero-swap disk-LRU (weights %.1f GiB > VRAM %.1f GiB)", float64(weights)/float64(giB), float64(vramBytes)/float64(giB)))
		}

	case eosruntime.CheckpointMuseGlimmer:
		if plan.TQ3Fit {
			plan.ResidencyMode = "tq3-fit"
		} else if vramBytes > 0 && weights > 0 && weights > vramBytes {
			plan.ResidencyMode = "async-spill"
			if plan.PinSpillMiB == 0 {
				plan.PinSpillMiB = 3000
			}
			plan.Notes = append(plan.Notes, "auto-selected async-spill with pinned host RAM")
		} else {
			plan.ResidencyMode = "resident"
		}

	default:
		if vramBytes > 0 && weights > 0 && weights > vramBytes {
			plan.ResidencyMode = "disk-lru"
			if plan.HostRAMCapGiB == 0 {
				plan.HostRAMCapGiB = 4.0
			}
		} else {
			plan.ResidencyMode = "resident"
		}
	}

	if plan.PrefillBatch == 0 {
		switch {
		case vramBytes > 0 && vramBytes <= 9*giB:
			plan.PrefillBatch = 32
		case plan.TQ3Fit || (vramBytes > 0 && vramBytes <= 13*giB):
			plan.PrefillBatch = 64
		default:
			plan.PrefillBatch = 128
		}
	}

	if plan.Speculative == "" || plan.Speculative == "auto" {
		switch {
		case plan.DFlashDir != "" && info.Kind == eosruntime.CheckpointMuseGlimmer:
			plan.Speculative = "dflash"
		case info.Kind == eosruntime.CheckpointNemotronH:
			plan.Speculative = "off"
		default:
			plan.Speculative = "prompt"
		}
	}
	if plan.DFlashMode == "" || plan.DFlashMode == "auto" {
		if plan.Speculative == "dflash" {
			if vramBytes > 0 && vramBytes < 18*giB {
				plan.DFlashMode = "staged"
			} else {
				plan.DFlashMode = "gpu"
			}
		}
	}
	return plan
}
