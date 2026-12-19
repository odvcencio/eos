package museglimmer

import "math"

type LayerPlacement struct {
	Layer            int
	OnGPU            bool
	LayerType        string
	WeightGiB, KVGiB float64
}
type SplitPlan struct {
	AvailableVRAMGiB, ReservedHeadroomGiB            float64
	ContextLen, FullKVBits                           int
	GPULayers, CPULayers                             int
	OffloadEmbeds, VisionOnCPU                       bool
	GPUUsedGiB, CPUUsedGiB                           float64
	EstSoloTokPerSec5070Ti, EstDFlashTokPerSec5070Ti float64
	Layers                                           []LayerPlacement
}

func PlanVRAMSplit(cfg Config, availVRAMGiB float64, ctxLen int, fullKVBits int) SplitPlan {
	t := cfg.TextConfig
	reserve := 1.25
	if availVRAMGiB <= 2 {
		reserve = .5
	}
	p := SplitPlan{AvailableVRAMGiB: availVRAMGiB, ReservedHeadroomGiB: reserve, ContextLen: ctxLen, FullKVBits: fullKVBits, OffloadEmbeds: availVRAMGiB < 18, VisionOnCPU: availVRAMGiB < 18}
	const gib = 1073741824.0
	h, inter := float64(t.HiddenSize), float64(t.IntermediateSize)
	qDim := h
	kvDim := float64(t.NumKeyValueHeads * t.HeadDim)
	weightBytes := (qDim+2*kvDim+qDim)*h + h*qDim + 3*inter*h
	weightBytes *= .5625
	layers := t.NumHiddenLayers
	if layers < 0 {
		layers = 0
	}
	p.Layers = make([]LayerPlacement, layers)
	gpuBytes, cpuBytes, kvBytes := 0.0, 0.0, 0.0
	gpuOpen := true
	for i := 0; i < layers; i++ {
		typ := "sliding_attention"
		if i < len(t.LayerTypes) && t.LayerTypes[i] != "" {
			typ = t.LayerTypes[i]
		}
		tok := float64(ctxLen)
		layerKV := tok * 2 * kvDim * float64(fullKVBits) / 8
		if typ != "full_attention" {
			if t.SlidingWindow > 0 && tok > float64(t.SlidingWindow) {
				tok = float64(t.SlidingWindow)
			}
			layerKV = tok * 2 * kvDim * 2
		}
		w := weightBytes / gib
		k := layerKV / gib
		on := gpuOpen && gpuBytes+w+k <= availVRAMGiB
		if on {
			gpuBytes += w
			kvBytes += layerKV
			p.GPULayers++
		} else {
			gpuOpen = false
			cpuBytes += weightBytes + layerKV
			p.CPULayers++
		}
		p.Layers[i] = LayerPlacement{Layer: i, OnGPU: on, LayerType: typ, WeightGiB: w, KVGiB: k}
	}
	p.GPUUsedGiB = gpuBytes + kvBytes/gib
	if p.GPUUsedGiB > availVRAMGiB {
		p.GPUUsedGiB = availVRAMGiB
	}
	p.CPUUsedGiB = cpuBytes / gib
	gpuRead := gpuBytes*gib + kvBytes
	embed := 0.0
	if p.OffloadEmbeds {
		embed = 64e6
	}
	gpuTime := (gpuBytes*gib + kvBytes) / (896e9 * .78)
	pcie := (cpuBytes + embed) / 24e9
	total := gpuTime + pcie
	if total > 0 {
		p.EstSoloTokPerSec5070Ti = 1 / total
	}
	factor := 3.2
	if p.CPULayers > 0 {
		factor = 2.4
	}
	p.EstDFlashTokPerSec5070Ti = p.EstSoloTokPerSec5070Ti * factor
	_ = gpuRead
	_ = math.MaxFloat64
	return p
}
