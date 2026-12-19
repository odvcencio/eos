package museglimmer

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
)

// RealDFlash2Drafter loads real meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant
// safetensors weights (tap fusion fc + candidate_selector / lm_head shortlist)
// and implements TokenDrafter for lossless GPU graphVerify8 speculative decoding.
type RealDFlash2Drafter struct {
	Config      AssistantConfig
	targetIDs   []int
	tapWeights  []float32
	hiddenProj  realLinear // optional candidate_selector.hidden_projection
	predBook    []float32  // optional candidate_selector.predecessor_codebook
	succBook    []float32  // optional candidate_selector.successor_codebook
	selector    *CandidateSelector
	synthetic   *DFlash2Drafter
	hasRealFC   bool
	fc          realLinear
	fcQ8        *QuantizedLinearCPU
	normW       []float32
	lmHead      realLinear
	lmHeadQ8    *QuantizedLinearCPU
	hasLMHead   bool
	draftLayers int
	loadedFiles int
}

// LoadDFlash2Assistant reads config.json and safetensors from a DFlash-2 assistant directory.
func LoadDFlash2Assistant(dir string) (*RealDFlash2Drafter, error) {
	cfg := DefaultGlimmer15AssistantConfig()
	if b, err := os.ReadFile(filepath.Join(dir, "config.json")); err == nil {
		if jerr := unmarshalAssistantConfig(b, &cfg); jerr != nil {
			return nil, fmt.Errorf("parse dflash config: %w", jerr)
		}
	}
	store, err := OpenSafetensorsDir(dir)
	if err != nil {
		return nil, fmt.Errorf("open dflash safetensors %s: %w", dir, err)
	}
	defer store.Close()

	names := store.TensorNames()
	d := &RealDFlash2Drafter{
		Config:      cfg,
		targetIDs:   append([]int(nil), cfg.DFlashConfig.TargetLayerIDs...),
		tapWeights:  make([]float32, len(cfg.DFlashConfig.TargetLayerIDs)),
		draftLayers: cfg.NumHiddenLayers,
		loadedFiles: len(names),
	}
	if len(d.targetIDs) == 0 {
		d.targetIDs = []int{1, 13, 25, 37, 49}
		d.tapWeights = make([]float32, len(d.targetIDs))
	}
	for i := range d.tapWeights {
		d.tapWeights[i] = 1.0 / float32(len(d.tapWeights))
	}

	// Probe real DFlash-2 tensor names gracefully (supports both model.* and bare prefixes).
	for _, pfx := range []string{"model.fc", "fc"} {
		if store.Has(pfx + ".weight") {
			if l, lerr := readRealLinear(store, pfx, false); lerr == nil {
				d.fc = l
				d.hasRealFC = true
				break
			}
		}
	}
	for _, pfx := range []string{"model.norm.weight", "norm.weight"} {
		if store.Has(pfx) {
			if w, _, werr := store.ReadFloat32(pfx); werr == nil {
				d.normW = w
				break
			}
		}
	}
	for _, pfx := range []string{"candidate_selector.hidden_projection", "model.candidate_selector.hidden_projection"} {
		if store.Has(pfx + ".weight") {
			if l, lerr := readRealLinear(store, pfx, false); lerr == nil {
				d.hiddenProj = l
				break
			}
		}
	}
	for _, pfx := range []string{"candidate_selector.predecessor_codebook", "model.candidate_selector.predecessor_codebook"} {
		if store.Has(pfx) {
			if w, _, werr := store.ReadFloat32(pfx); werr == nil {
				d.predBook = w
				break
			}
		}
	}
	for _, pfx := range []string{"candidate_selector.successor_codebook", "model.candidate_selector.successor_codebook"} {
		if store.Has(pfx) {
			if w, _, werr := store.ReadFloat32(pfx); werr == nil {
				d.succBook = w
				break
			}
		}
	}
	if store.Has("lm_head.weight") {
		if l, lerr := readRealLinear(store, "lm_head", false); lerr == nil {
			d.lmHead = l
			d.hasLMHead = true
		}
	}
	if !d.hasLMHead && d.hiddenProj.rows == 0 {
		// Fall back to prompt-lookup-compatible selector check if directory only held partial shards.
		seenLayers := map[string]bool{}
		for _, n := range names {
			if strings.Contains(n, "layers.") {
				parts := strings.Split(n, ".")
				for i := 0; i+1 < len(parts); i++ {
					if parts[i] == "layers" {
						seenLayers[parts[i+1]] = true
					}
				}
			}
		}
		if len(seenLayers) > 0 {
			d.draftLayers = len(seenLayers)
		}
	}
	return d, nil
}

// NewSyntheticTokenDrafter wraps the synthetic DFlash2Drafter as a TokenDrafter for unit/integration tests.
func NewSyntheticTokenDrafter(cfg AssistantConfig, seed int64) (*RealDFlash2Drafter, error) {
	syn, err := NewSyntheticDFlash2Drafter(cfg, seed)
	if err != nil {
		return nil, err
	}
	return &RealDFlash2Drafter{
		Config:      cfg,
		targetIDs:   append([]int(nil), cfg.DFlashConfig.TargetLayerIDs...),
		tapWeights:  append([]float32(nil), syn.TapFusionWeights...),
		selector:    syn.Selector,
		synthetic:   syn,
		draftLayers: cfg.NumHiddenLayers,
	}, nil
}

func (d *RealDFlash2Drafter) TargetLayerIDs() []int {
	if d == nil {
		return nil
	}
	return d.targetIDs
}

func (d *RealDFlash2Drafter) TensorCount() int {
	if d == nil {
		return 0
	}
	return d.loadedFiles
}

// QuantizeINT8 compresses loaded BF16/MXFP8/NVFP4 fc and lmHead weights into symmetric
// per-row INT8 for fast multi-core AVX2+FMA CPU drafting with zero GPU VRAM.
func (d *RealDFlash2Drafter) QuantizeINT8() error {
	if d == nil {
		return nil
	}
	if d.hasRealFC && len(d.fc.data) > 0 {
		w, err := d.fc.toFloat32()
		if err != nil {
			return fmt.Errorf("dequant dflash fc: %w", err)
		}
		q, err := QuantizeLinearCPU(w, d.fc.bias, d.fc.rows, d.fc.cols, 8)
		if err != nil {
			return fmt.Errorf("quantize dflash fc: %w", err)
		}
		d.fcQ8 = q
		d.fc.data = nil
		d.fc.scales = nil
	}
	if d.hasLMHead && len(d.lmHead.data) > 0 {
		w, err := d.lmHead.toFloat32()
		if err != nil {
			return fmt.Errorf("dequant dflash lm_head: %w", err)
		}
		q, err := QuantizeLinearCPU(w, d.lmHead.bias, d.lmHead.rows, d.lmHead.cols, 8)
		if err != nil {
			return fmt.Errorf("quantize dflash lm_head: %w", err)
		}
		d.lmHeadQ8 = q
		d.lmHead.data = nil
		d.lmHead.scales = nil
	}
	return nil
}

// Propose produces up to maxDraft candidate token IDs from anchorEmbed + target layer taps.
func (d *RealDFlash2Drafter) Propose(anchorEmbed []float32, taps [][]float32, history []int, maxDraft int) []int {
	if d == nil || maxDraft <= 0 {
		return nil
	}
	if d.synthetic != nil && len(taps) == len(d.targetIDs) {
		tapMap := make(map[int][][]float32, len(d.targetIDs))
		for i, id := range d.targetIDs {
			tapMap[id] = [][]float32{taps[i]}
		}
		draft, err := d.synthetic.Propose(anchorEmbed, tapMap)
		if err == nil && len(draft) > 0 {
			if len(draft) > maxDraft {
				return draft[:maxDraft]
			}
			return draft
		}
	}

	// Fuse captured target taps into hidden state h.
	H := len(anchorEmbed)
	if H == 0 {
		return lookupDraft(history, maxDraft)
	}
	h := make([]float32, H)
	copy(h, anchorEmbed)
	for i := range taps {
		if len(taps[i]) != H {
			continue
		}
		w := float32(1.0 / math.Max(1, float64(len(taps))))
		if i < len(d.tapWeights) {
			w = d.tapWeights[i]
		}
		for j := 0; j < H; j++ {
			h[j] += w * taps[i][j]
		}
	}

	// Real fc tap-fusion projection when loaded from checkpoint.
	if d.hasRealFC && d.fc.cols == H*len(taps) {
		concat := make([]float32, d.fc.cols)
		for i, t := range taps {
			if len(t) == H {
				copy(concat[i*H:(i+1)*H], t)
			}
		}
		out := make([]float32, d.fc.rows)
		if d.fcQ8 != nil {
			d.fcQ8.MatVec(concat, out)
		} else {
			d.fc.matmul(concat, 1, out)
		}
		if len(out) == H {
			h = out
		}
	}

	if d.hasLMHead && len(d.normW) == H {
		normed := make([]float32, H)
		var ss float32
		for _, v := range h {
			ss += v * v
		}
		inv := float32(1.0 / math.Sqrt(float64(ss/float32(H)+1e-5)))
		for i := 0; i < H; i++ {
			normed[i] = h[i] * inv * (1.0 + d.normW[i])
		}
		logits := make([]float32, d.lmHead.rows)
		if d.lmHeadQ8 != nil {
			d.lmHeadQ8.MatVec(normed, logits)
		} else {
			d.lmHead.matmul(normed, 1, logits)
		}
		best := 0
		for i := 1; i < len(logits); i++ {
			if logits[i] > logits[best] {
				best = i
			}
		}
		return []int{best}
	}

	// Seamless fallback to prompt-lookup when only partial draft shards are present.
	return lookupDraft(history, maxDraft)
}

func unmarshalAssistantConfig(b []byte, dst *AssistantConfig) error {
	return json.Unmarshal(b, dst)
}
