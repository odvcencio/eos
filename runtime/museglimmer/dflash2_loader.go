package museglimmer

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
)

// RealDFlash2Drafter keeps a sliding-window ring cache of committed target
// tap projections so draft blocks attend across the recent sequence context.
// Its proposals always require target verification.
type RealDFlash2Drafter struct {
	Config                 AssistantConfig
	targetIDs              []int
	synthetic              *DFlash2Drafter
	loadedFiles            int
	theta                  float64
	fc, hiddenProj, lmHead draftLinear
	predBook, succBook     []float32
	hiddenNorm, normW      []float32
	layers                 []draftLayer

	ctxLen    int
	ctxWindow int
	kCache    [][][]float32 // [layer][slot][kvDim]
	vCache    [][][]float32 // [layer][slot][kvDim]
}

type draftLinear struct {
	realLinear
	f32 []float32
	q8  *QuantizedLinearCPU
}

type draftConv struct {
	base []float32
	proj draftLinear
}

type draftLayer struct {
	inputNorm, postNorm, qNorm, kNorm []float32
	q, k, v, o, gate, up, down        draftLinear
	attentionConv, mlpConv            draftConv
}

// draftReader permits absent tensors in partial checkpoints while reporting
// errors in tensors that are actually present. Never run a partial layer.
type draftReader struct {
	store *SafetensorsStore
	err   error
}

func (r *draftReader) key(name string) string {
	if r.store.Has("model." + name) {
		return "model." + name
	}
	return name
}

func (r *draftReader) vector(name string, shape ...int) []float32 {
	name = r.key(name)
	info, ok := r.store.Info(name)
	if r.err != nil || !ok {
		return nil
	}
	if !slices.Equal(info.Shape, shape) {
		r.err = fmt.Errorf("dflash %s shape %v, expected %v", name, info.Shape, shape)
		return nil
	}
	w, _, err := r.store.ReadFloat32(name)
	if err != nil {
		r.err = fmt.Errorf("dflash %s: %w", name, err)
	}
	return w
}

func (r *draftReader) matrix(prefix string, rows, cols int) draftLinear {
	name := r.key(prefix + ".weight")
	info, ok := r.store.Info(name)
	if !ok || r.err != nil {
		return draftLinear{}
	}
	if info.DType == "F32" || info.DType == "F16" {
		return draftLinear{realLinear: realLinear{rows: rows, cols: cols}, f32: r.vector(prefix+".weight", rows, cols)}
	}
	prefix = name[:len(name)-len(".weight")]
	// Optional shards may contain only part of a quantized projection.
	if (info.DType == "U8" && (!r.store.Has(prefix+".weight_scale") || !r.store.Has(prefix+".weight_scale_2"))) ||
		(info.DType == "F8_E4M3" && !r.store.Has(prefix+".weight_scale_inv")) {
		return draftLinear{}
	}
	m, err := readRealLinear(r.store, prefix, false)
	if err != nil {
		r.err = fmt.Errorf("dflash %s: %w", name, err)
		return draftLinear{}
	}
	n := rows * cols
	valid := m.rows == rows && m.cols == cols
	switch m.kind {
	case "BF16":
		valid = valid && len(m.data) == n*2
	case "NVFP4":
		valid = valid && cols%16 == 0 && len(m.data) == n/2 && len(m.scales) == n/16
	case "MXFP8":
		valid = valid && cols%32 == 0 && len(m.data) == n && len(m.scales) == n/32
	default:
		valid = false
	}
	if !valid {
		r.err = fmt.Errorf("invalid dflash %s %s matrix, expected %dx%d with matching scales", name, m.kind, rows, cols)
		return draftLinear{}
	}
	return draftLinear{realLinear: m}
}

func (r *draftReader) conv(prefix string, c AssistantConfig) draftConv {
	h, g, k := c.HiddenSize, c.DFlashConfig.ConvGroupSize, c.DFlashConfig.ConvKernelSize
	if !r.store.Has(r.key(prefix+".base_kernel")) && !r.store.Has(r.key(prefix+".kernel_projection.weight")) {
		return draftConv{}
	}
	if g <= 0 || h%g != 0 || k <= 0 || k > math.MaxInt/2/h {
		r.err = fmt.Errorf("invalid dflash %s convolution dimensions", prefix)
		return draftConv{}
	}
	return draftConv{r.vector(prefix+".base_kernel", 2, k, h), r.matrix(prefix+".kernel_projection", 2*k*(h/g), h)}
}

func (c *draftConv) complete() bool { return (c.base == nil) == (c.proj.rows == 0) }

func (r *draftReader) layer(i int, c AssistantConfig) (draftLayer, bool) {
	h, inter, dim := c.HiddenSize, c.IntermediateSize, c.HeadDim
	q, kv := c.NumAttentionHeads*dim, c.NumKeyValueHeads*dim
	p := fmt.Sprintf("layers.%d.", i)
	l := draftLayer{
		inputNorm: r.vector(p+"input_layernorm.weight", h),
		postNorm:  r.vector(p+"post_attention_layernorm.weight", h),
		qNorm:     r.vector(p+"self_attn.q_norm.weight", dim), kNorm: r.vector(p+"self_attn.k_norm.weight", dim),
		q: r.matrix(p+"self_attn.q_proj", q, h), k: r.matrix(p+"self_attn.k_proj", kv, h),
		v: r.matrix(p+"self_attn.v_proj", kv, h), o: r.matrix(p+"self_attn.o_proj", h, q),
		gate: r.matrix(p+"mlp.gate_proj", inter, h), up: r.matrix(p+"mlp.up_proj", inter, h), down: r.matrix(p+"mlp.down_proj", h, inter),
		attentionConv: r.conv(p+"attention_conv", c), mlpConv: r.conv(p+"mlp_conv", c),
	}
	complete := l.inputNorm != nil && l.postNorm != nil && l.qNorm != nil && l.kNorm != nil &&
		l.q.rows > 0 && l.k.rows > 0 && l.v.rows > 0 && l.o.rows > 0 &&
		l.gate.rows > 0 && l.up.rows > 0 && l.down.rows > 0 && l.attentionConv.complete() && l.mlpConv.complete()
	return l, complete
}

// LoadDFlash2Assistant reads both bare and model-prefixed DFlash-2 checkpoints.
func LoadDFlash2Assistant(dir string) (*RealDFlash2Drafter, error) {
	cfg := DefaultGlimmer15AssistantConfig()
	params := struct {
		*AssistantConfig
		RoPE struct {
			Theta float64 `json:"rope_theta"`
		} `json:"rope_parameters"`
	}{AssistantConfig: &cfg}
	params.RoPE.Theta = 500000
	if b, err := os.ReadFile(filepath.Join(dir, "config.json")); err == nil {
		if err := json.Unmarshal(b, &params); err != nil {
			return nil, fmt.Errorf("parse dflash config: %w", err)
		}
	} else if !os.IsNotExist(err) {
		return nil, err
	}
	h, rank, vocab := cfg.HiddenSize, cfg.DFlashConfig.SelectorRank, cfg.VocabSize
	if h <= 0 || cfg.IntermediateSize <= 0 || cfg.NumHiddenLayers <= 0 || cfg.NumAttentionHeads <= 0 ||
		cfg.NumKeyValueHeads <= 0 || cfg.NumAttentionHeads%cfg.NumKeyValueHeads != 0 || cfg.HeadDim <= 0 ||
		cfg.HeadDim%2 != 0 || cfg.NumAttentionHeads > math.MaxInt/cfg.HeadDim || cfg.RMSNormEps <= 0 ||
		params.RoPE.Theta <= 0 || vocab <= 0 || rank < 0 || len(cfg.DFlashConfig.TargetLayerIDs) == 0 ||
		len(cfg.DFlashConfig.TargetLayerIDs) > math.MaxInt/h {
		return nil, fmt.Errorf("invalid dflash assistant geometry")
	}
	store, err := OpenSafetensorsDir(dir)
	if err != nil {
		return nil, fmt.Errorf("open dflash safetensors %s: %w", dir, err)
	}
	defer store.Close()
	r := draftReader{store: store}
	d := &RealDFlash2Drafter{Config: cfg, targetIDs: slices.Clone(cfg.DFlashConfig.TargetLayerIDs),
		loadedFiles: len(store.TensorNames()), theta: params.RoPE.Theta}
	d.fc = r.matrix("fc", h, h*len(d.targetIDs))
	d.hiddenNorm = r.vector("hidden_norm.weight", h)
	d.normW = r.vector("norm.weight", h)
	d.lmHead = r.matrix("lm_head", vocab, h)
	if rank > 0 {
		d.hiddenProj = r.matrix("candidate_selector.hidden_projection", rank, h)
		d.predBook = r.vector("candidate_selector.predecessor_codebook", vocab, rank)
		d.succBook = r.vector("candidate_selector.successor_codebook", vocab, rank)
	}
	for i := 0; i < cfg.NumHiddenLayers && r.err == nil; i++ {
		l, ok := r.layer(i, cfg)
		if !ok {
			break
		}
		d.layers = append(d.layers, l)
	}
	if r.err != nil {
		return nil, r.err
	}
	return d, nil
}

func NewSyntheticTokenDrafter(cfg AssistantConfig, seed int64) (*RealDFlash2Drafter, error) {
	syn, err := NewSyntheticDFlash2Drafter(cfg, seed)
	if err != nil {
		return nil, err
	}
	return &RealDFlash2Drafter{Config: cfg, targetIDs: slices.Clone(cfg.DFlashConfig.TargetLayerIDs), synthetic: syn}, nil
}

func (d *RealDFlash2Drafter) TargetLayerIDs() []int {
	if d == nil {
		return nil
	}
	return d.targetIDs
}

func (d *RealDFlash2Drafter) LayerCount() int {
	if d == nil {
		return 0
	}
	if d.synthetic != nil {
		return d.Config.NumHiddenLayers
	}
	return len(d.layers)
}

func (d *RealDFlash2Drafter) TensorCount() int {
	if d == nil {
		return 0
	}
	return d.loadedFiles
}

func (m *draftLinear) apply(x []float32) []float32 {
	if m.f32 != nil {
		return linear(m.f32, x, m.rows)
	}
	out := make([]float32, m.rows)
	if m.q8 != nil {
		m.q8.MatVec(x, out)
	} else {
		m.matmul(x, 1, out)
	}
	return out
}

// Convert a few rows at a time. A full FP32 expansion of the feature
// projection alone would occupy over 800 MiB alongside the loaded assistant.
func (m *draftLinear) quantize() error {
	if m.rows == 0 || m.q8 != nil {
		return nil
	}
	q := &QuantizedLinearCPU{Bits: 8, Rows: m.rows, Cols: m.cols, Q8: make([]int8, m.rows*m.cols), Scales: make([]float32, m.rows)}
	step := max(1, (1<<20)/m.cols)
	for start := 0; start < m.rows; start += step {
		n := min(step, m.rows-start)
		var values []float32
		if m.f32 != nil {
			values = m.f32[start*m.cols : (start+n)*m.cols]
		} else {
			block := m.realLinear
			block.rows = n
			stride, scales := len(m.data)/m.rows, len(m.scales)/m.rows
			block.data = m.data[start*stride : (start+n)*stride]
			block.scales = m.scales[start*scales : (start+n)*scales]
			var err error
			values, err = block.toFloat32()
			if err != nil {
				return err
			}
		}
		part, err := QuantizeLinearCPU(values, nil, n, m.cols, 8)
		if err != nil {
			return err
		}
		copy(q.Q8[start*m.cols:], part.Q8)
		copy(q.Scales[start:], part.Scales)
	}
	m.q8 = q
	m.data, m.scales, m.f32 = nil, nil, nil
	return nil
}

// QuantizeINT8 converts each loaded linear projection once. Call before serving.
func (d *RealDFlash2Drafter) QuantizeINT8() error {
	if d == nil {
		return nil
	}
	for _, m := range []*draftLinear{&d.fc, &d.hiddenProj, &d.lmHead} {
		if err := m.quantize(); err != nil {
			return fmt.Errorf("quantize dflash projection: %w", err)
		}
	}
	for i := range d.layers {
		l := &d.layers[i]
		for _, m := range []*draftLinear{&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down, &l.attentionConv.proj, &l.mlpConv.proj} {
			if err := m.quantize(); err != nil {
				return fmt.Errorf("quantize dflash layer %d: %w", i, err)
			}
		}
	}
	return nil
}

// Without a target embedding table, evaluate only the supplied anchor.
func (d *RealDFlash2Drafter) draftHidden(anchor []float32, taps [][]float32) []float32 {
	rows := d.draftRows(anchor, nil, taps, 0)
	if len(rows) == 0 {
		return nil
	}
	return rows[0]
}

// The assistant checkpoint alone lacks the target LM head. In that case
// rank successors by the learned bilinear term only. A one-token proposal
// needs only the top score, and ties retain the smaller token ID.
func (d *RealDFlash2Drafter) selectToken(h []float32, prev int) int {
	var logits, z []float32
	if d.lmHead.rows != 0 {
		logits = d.lmHead.apply(h)
	} else {
		z = d.hiddenProj.apply(h)
		pred := d.predBook[prev*len(z):][:len(z)]
		for i := range z {
			z[i] *= pred[i]
		}
	}
	best, score := -1, math.Inf(-1)
	for i := 0; i < d.Config.VocabSize; i++ {
		var s float32
		if logits != nil {
			s = logits[i]
		} else {
			succ := d.succBook[i*len(z):][:len(z)]
			for j, v := range z {
				s += v * succ[j]
			}
		}
		if math.IsInf(float64(s), 0) || math.IsNaN(float64(s)) {
			return -1
		}
		if float64(s) > score {
			best, score = i, float64(s)
		}
	}
	return best
}

// Propose uses checked model outputs when possible and prompt lookup for incomplete inputs.
func (d *RealDFlash2Drafter) Propose(anchorEmbed []float32, taps [][]float32, history []int, maxDraft int) []int {
	if d == nil || maxDraft <= 0 {
		return nil
	}
	if d.synthetic != nil {
		if len(taps) == len(d.targetIDs) {
			tapMap := make(map[int][][]float32, len(d.targetIDs))
			for i, id := range d.targetIDs {
				tapMap[id] = [][]float32{taps[i]}
			}
			if draft, err := d.synthetic.Propose(anchorEmbed, tapMap); err == nil && len(draft) > 0 {
				return draft[:min(len(draft), maxDraft)]
			}
		}
		return lookupDraft(history, maxDraft)
	}
	prev := -1
	if len(history) > 0 {
		prev = history[len(history)-1]
	}
	vocab, rank := d.Config.VocabSize, d.Config.DFlashConfig.SelectorRank
	selector := prev >= 0 && prev < vocab && rank > 0 && d.hiddenProj.rows == rank && d.hiddenProj.cols == d.Config.HiddenSize &&
		len(d.predBook) == vocab*rank && len(d.succBook) == vocab*rank
	if d.lmHead.rows != 0 || selector {
		if h := d.draftHidden(anchorEmbed, taps); h != nil {
			if id := d.selectToken(h, prev); id >= 0 {
				return []int{id}
			}
		}
	}
	return lookupDraft(history, maxDraft)
}

// A CPU checkpoint proposal can cost several target steps. Stop spending that
// time for this request if neither of the first two rounds matched any token.
func stopColdDraft(drafter TokenDrafter, rounds, accepted int) bool {
	d, ok := drafter.(*RealDFlash2Drafter)
	return ok && d != nil && d.synthetic == nil && rounds >= 2 && accepted == 0
}
