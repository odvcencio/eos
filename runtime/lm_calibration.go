package eosruntime

import (
	"fmt"
	"math"
	"sort"
)

// LMPrecisionReport describes optional Q4-to-Q8 upgrades. ExtraBytes
// counts packed matrix data and scales, excluding the MLL directory and
// manifest. The report and package omit calibration text and activations.
type LMPrecisionReport struct {
	CalibrationTokens int      `json:"calibration_tokens"`
	BudgetBytes       int64    `json:"budget_bytes"`
	ExtraBytes        int64    `json:"extra_bytes"`
	Q8Projections     []string `json:"q8_projections"`
}

// Keep only the diagonal of the unnormalized input second moment.
// Projections sharing an input see the same statistics.
type lmInputMoments map[*LinearWeight][]float64

func (m lmInputMoments) observe(x []float32, weights ...*LinearWeight) {
	if m == nil {
		return
	}
	sums := m[weights[0]]
	if sums == nil {
		sums = make([]float64, len(x))
		for _, w := range weights {
			m[w] = sums
		}
	}
	for j, v := range x {
		sums[j] += float64(v) * float64(v)
	}
}

func (m lmInputMoments) collect(model *DecoderModel, prompts [][]int32) error {
	for _, tokens := range prompts {
		cache, err := model.NewKVCache(KVCacheModeDense, 0, len(tokens))
		if err != nil {
			return err
		}
		for _, token := range tokens {
			if _, err = model.forwardObservedToken(token, cache, nil, false, nil, m); err != nil {
				break
			}
		}
		cache.Close()
		if err != nil {
			return err
		}
	}
	return nil
}

// Estimate the reduction in relative output MSE on the calibration
// distribution. The diagonal approximation ignores channel correlations.
func projectionBenefit(w *LinearWeight, src []float32, moments []float64) (float64, int64, error) {
	if len(moments) != w.Cols {
		return 0, 0, fmt.Errorf("missing calibration inputs")
	}
	hi, err := QuantizeLinearWeight(w.Rows, w.Cols, src, WeightFormatQ8, w.GroupSize)
	if err != nil {
		return 0, 0, err
	}
	loRow, hiRow := make([]float32, w.Cols), make([]float32, w.Cols)
	var delta, energy float64
	for i := range w.Rows {
		if err := w.LookupRow(i, loRow); err != nil {
			return 0, 0, err
		}
		if err := hi.LookupRow(i, hiRow); err != nil {
			return 0, 0, err
		}
		for j, s := range moments {
			v := float64(src[i*w.Cols+j])
			d4, d8 := v-float64(loRow[j]), v-float64(hiRow[j])
			delta += s * (d4*d4 - d8*d8)
			energy += s * v * v
		}
	}
	if math.IsNaN(energy) || math.IsInf(energy, 0) || math.IsNaN(delta) || math.IsInf(delta, 0) {
		return 0, 0, fmt.Errorf("non-finite projection statistics")
	}
	if energy == 0 || delta <= 0 {
		return 0, 0, nil
	}
	return delta / energy, hi.MemoryBytes() - w.MemoryBytes(), nil
}

type lmPromotion struct {
	name    string
	benefit float64
	cost    int64
}

// Break score ties by canonical name so that a budget produces a
// reproducible package, even when projections have identical weights.
func selectLMUpgrades(candidates []lmPromotion, report *LMPrecisionReport) map[string]bool {
	sort.Slice(candidates, func(i, j int) bool {
		a, b := candidates[i], candidates[j]
		x, y := a.benefit/float64(a.cost), b.benefit/float64(b.cost)
		if x == y {
			return a.name < b.name
		}
		return x > y
	})
	selected := make(map[string]bool)
	for _, c := range candidates {
		if c.cost > report.BudgetBytes-report.ExtraBytes {
			continue
		}
		selected[c.name] = true
		report.Q8Projections = append(report.Q8Projections, c.name)
		report.ExtraBytes += c.cost
	}
	return selected
}

// Earlier perturbations can affect more blocks. Use the number of
// remaining blocks (including the current one) as a simple exposure
// estimate. A shared matrix contributes once per logical use.
func lmLayerExposure(cfg DecoderConfig) []float64 {
	weights := make([]float64, cfg.NumHiddenLayers)
	n := cfg.LogicalLayers()
	for i := range n {
		weights[cfg.LogicalPhysicalLayer(i)] += float64(n - i)
	}
	return weights
}

// Use the Q4 decoder to collect activations. Read one source projection
// at a time so the full higher-precision model never has to be resident.
func calibrateLM(b *pretrainedLMPayloadBuilder, cfg DecoderConfig, prompts [][]int32, budget int64, read func(string, ...int) ([]float32, error)) (*pretrainedLMPayloadBuilder, *LMPrecisionReport, error) {
	model, err := reconstructDecoderModel(pretrainedLMManifest{Tensors: b.descs, Config: cfg}, b.payloadBuf.Bytes())
	if err != nil {
		return nil, nil, err
	}
	defer model.Close()
	moments := make(lmInputMoments)
	if err := moments.collect(model, prompts); err != nil {
		return nil, nil, err
	}
	report := &LMPrecisionReport{BudgetBytes: budget}
	for _, p := range prompts {
		report.CalibrationTokens += len(p)
	}
	exposure := lmLayerExposure(cfg)
	var candidates []lmPromotion
	for i, l := range model.Layers {
		for _, p := range []struct {
			suffix string
			w      *LinearWeight
		}{
			{"self_attn.q_proj", l.QProj}, {"self_attn.k_proj", l.KProj}, {"self_attn.v_proj", l.VProj}, {"self_attn.o_proj", l.OProj},
			{"mlp.gate_proj", l.GateProj}, {"mlp.up_proj", l.UpProj}, {"mlp.down_proj", l.DownProj},
		} {
			name := fmt.Sprintf("model.layers.%d.%s.weight", i, p.suffix)
			src, err := read(name, p.w.Rows, p.w.Cols)
			if err != nil {
				return nil, nil, err
			}
			gain, cost, err := projectionBenefit(p.w, src, moments[p.w])
			if err != nil {
				return nil, nil, fmt.Errorf("%s: %w", name, err)
			}
			if gain > 0 && cost > 0 {
				candidates = append(candidates, lmPromotion{name, gain * exposure[i], cost})
			}
		}
	}
	selected := selectLMUpgrades(candidates, report)
	if len(selected) == 0 {
		return b, report, nil
	}

	// Repack only selected matrices from the original source. Preserve
	// all other payloads and digests byte for byte, adjusting their offsets.
	dst := newPretrainedLMPayloadBuilder(WeightFormatQ8, b.groupSize)
	raw := b.payloadBuf.Bytes()
	if report.ExtraBytes > int64(math.MaxInt-len(raw)) {
		return nil, nil, fmt.Errorf("mixed precision payload too large")
	}
	dst.payloadBuf.Grow(len(raw) + int(report.ExtraBytes))
	for _, d := range b.descs {
		if selected[d.Name] {
			v, err := read(d.Name, d.Shape...)
			if err != nil {
				return nil, nil, err
			}
			if err := dst.pack2D(d.Name, d.Shape[0], d.Shape[1], v); err != nil {
				return nil, nil, err
			}
			continue
		}
		offset := uint64(dst.payloadBuf.Len())
		dst.payloadBuf.Write(raw[d.DataOffset : d.DataOffset+d.DataLen])
		d.DataOffset = offset
		if d.ScalesLen != 0 {
			offset = uint64(dst.payloadBuf.Len())
			dst.payloadBuf.Write(raw[d.ScalesOffset : d.ScalesOffset+d.ScalesLen])
			d.ScalesOffset = offset
		}
		dst.descs = append(dst.descs, d)
	}
	if int64(dst.payloadBuf.Len()-len(raw)) != report.ExtraBytes {
		return nil, nil, fmt.Errorf("mixed precision payload exceeded predicted size")
	}
	return dst, report, nil
}
