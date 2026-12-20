package mistral

import (
	"fmt"
	"math"
)

// Decoder evaluates a Small 4 or Nano text sequence one token at a time.
// It holds the latent and rotary caches. The caller owns the open Weights.
type Decoder struct {
	gpu                *accelerator
	nano               []nanoLayer
	fixed              map[string][]float32
	cache              *expertCache
	c                  Config
	w                  *Weights
	attention          []*MLA
	capacity, position int
}

// NewDecoder allocates a bounded causal cache per layer. Dense attention and
// the language head use floating-point projections. Packed expert weights
// use the CPU reference matvec with float32 activations.
func NewDecoder(c Config, w *Weights, capacity int) (*Decoder, error) {
	if err := c.Validate(); err != nil {
		return nil, err
	}
	if w == nil || c.Layers > uint64(len(w.tensors)) || capacity <= 0 || uint64(capacity) > c.MaxContext {
		return nil, fmt.Errorf("mistral: invalid weights or decoder capacity")
	}
	if c.Pattern != "" {
		return newNanoDecoder(c, w, capacity)
	}
	if c.KVHeads != c.Heads || c.QRank == 0 || c.VocabSize == 0 || c.RopeDim%2 != 0 ||
		c.MoE.HiddenDim == 0 || c.MoE.SharedExperts > 1 || c.MoE.LatentDim != 0 || c.MoE.ExpertsFakeQuant != "" ||
		c.MoE.LatentNorm || c.MoE.BiasSpace != "" || c.MoE.RenormStrategy != "" {
		return nil, fmt.Errorf("mistral: unsupported Small 4 decoder layout")
	}
	if !(c.NormEps > 0) || math.IsInf(c.NormEps, 0) || !(c.RopeTheta > 0) || math.IsInf(c.RopeTheta, 0) ||
		!(float32(c.MoE.RoutedScale) > 0 && c.MoE.RoutedScale <= math.MaxFloat32) {
		return nil, fmt.Errorf("mistral: invalid decoder normalization or scaling")
	}
	if s := c.Llama4Scaling; s != nil && (s.OriginalMax == 0 || !(s.Beta >= 0) || math.IsInf(s.Beta, 0) ||
		math.IsInf(decoderAttentionScale(c, capacity-1), 0)) {
		return nil, fmt.Errorf("mistral: invalid Llama 4 attention scaling")
	}
	// Bound products before casting tensor shapes and allocating any layer.
	if c.KVRank > math.MaxUint64-c.RopeDim || c.NopeDim > math.MaxUint64-c.ValueDim {
		return nil, fmt.Errorf("mistral: attention dimensions overflow")
	}
	for _, shape := range [][]uint64{
		{c.Layers, uint64(capacity), c.KVRank + c.RopeDim},
		{c.VocabSize, c.Dim}, {c.QRank, c.Dim}, {c.Heads, c.HeadDim, c.QRank},
		{c.KVRank + c.RopeDim, c.Dim}, {c.Heads, c.NopeDim + c.ValueDim, c.KVRank},
		{c.Dim, c.Heads, c.ValueDim}, {c.MoE.HiddenDim, c.Dim}, {c.MoE.Experts, c.Dim},
	} {
		if n, err := product(shape...); err != nil || n > math.MaxInt/4 {
			return nil, fmt.Errorf("mistral: tensor or cache dimensions overflow")
		}
	}
	// Keep the validated parameters fixed for the lifetime of this cache.
	moe := *c.MoE
	c.MoE = &moe
	if c.Llama4Scaling != nil {
		s := *c.Llama4Scaling
		c.Llama4Scaling = &s
	}
	if c.YaRN != nil {
		y := *c.YaRN
		c.YaRN = &y
	}
	d := &Decoder{fixed: make(map[string][]float32), c: c, w: w, capacity: capacity, attention: make([]*MLA, c.Layers)}
	for i := range d.attention {
		a, err := NewMLA(c, capacity)
		if err != nil {
			return nil, err
		}
		d.attention[i] = a
	}
	return d, nil
}

// Len returns the number of successfully consumed tokens.
func (d *Decoder) Len() int { return d.position }

// Reset discards the whole sequence while retaining allocated storage.
func (d *Decoder) Reset() {
	for _, l := range d.nano {
		if l.gdp != nil {
			l.gdp.reset()
		}
		if l.mqa != nil {
			_ = l.mqa.truncate(0)
		}
	}
	for _, a := range d.attention {
		if d.gpu != nil {
			a.length = 0
			continue
		}
		a.Reset()
	}
	d.position = 0
}

// Truncate keeps the first n tokens so decoding can resume from that prefix.
// Nano has recurrent state and only supports resetting or keeping the whole prefix.
func (d *Decoder) Truncate(n int) error {
	if n < 0 || n > d.position {
		return fmt.Errorf("mistral: invalid decoder prefix length %d", n)
	}
	if n == 0 {
		d.Reset()
		return nil
	}
	if d.nano != nil && n != d.position {
		return fmt.Errorf("mistral: replay required to truncate a recurrent sequence")
	}
	if d.gpu != nil {
		for _, a := range d.attention {
			a.length = n
		}
		d.position = n
		return nil
	}
	for _, a := range d.attention {
		if err := a.Truncate(n); err != nil {
			return err
		}
	}
	d.position = n
	return nil
}

// Small 4 uses YaRN mscale_all_dim=1. The resulting softmax multiplier
// affects both parts of each head, even when apply_scale leaves the rotary
// sine and cosine at unit amplitude. Llama 4 scaling applies to Q only.
func decoderAttentionScale(c Config, pos int) float64 {
	scale := 1 / math.Sqrt(float64(c.HeadDim))
	if y := c.YaRN; y != nil && y.Factor > 1 {
		m := 1 + 0.1*math.Log(y.Factor)
		scale *= m * m
	}
	if s := c.Llama4Scaling; s != nil {
		scale *= 1 + s.Beta*math.Log1p(float64(uint64(pos)/s.OriginalMax))
	}
	return scale
}

// Step returns next-token logits. A failed Small 4 projection restores the
// prefix. A failed Nano layer resets the stream as GDP updates are destructive.
func (d *Decoder) Step(token int) ([]float32, error) { return d.advance(token, true) }

// Consume evaluates a non-final prompt token without computing unused logits.
func (d *Decoder) Consume(token int) error { _, err := d.advance(token, false); return err }

func (d *Decoder) advance(token int, readout bool) (logits []float32, err error) {
	if d == nil || d.w == nil {
		return nil, fmt.Errorf("mistral: uninitialized decoder")
	}
	if d.position >= d.capacity {
		return nil, fmt.Errorf("mistral: decoder capacity exceeded")
	}
	x, err := d.w.Embedding("tok_embeddings", token, int(d.c.VocabSize), int(d.c.Dim))
	if err != nil {
		return nil, err
	}
	defer func() {
		if err != nil {
			if d.nano != nil {
				d.Reset()
			} else {
				_ = d.Truncate(d.position)
			}
		}
	}()
	if d.nano != nil {
		x, err = d.nanoForward(x)
		if err != nil {
			return nil, err
		}
	}
	scale := decoderAttentionScale(d.c, d.position)
	for layer, a := range d.attention {
		prefix := fmt.Sprintf("layers.%d", layer)
		if err := d.attend(layer, prefix, a, x, scale); err != nil {
			return nil, fmt.Errorf("%s attention: %w", prefix, err)
		}
		if err := d.feedForward(layer, prefix, x); err != nil {
			return nil, fmt.Errorf("%s feed-forward: %w", prefix, err)
		}
	}
	if !readout {
		d.position++
		return nil, nil
	}
	n, err := d.norm("norm", x)
	if err != nil {
		return nil, err
	}
	logits, err = d.project("output", n, int(d.c.VocabSize))
	if err != nil {
		return nil, err
	}
	for i, v := range logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, fmt.Errorf("mistral: non-finite logit at token %d", i)
		}
	}
	d.position++
	return logits, nil
}

func (d *Decoder) attend(layer int, prefix string, a *MLA, x []float32, scale float64) error {
	n, err := d.norm(prefix+".attention_norm", x)
	if err != nil {
		return err
	}
	p := prefix + ".attention."
	c := d.c
	qa, err := d.project(p+"wq_a", n, int(c.QRank))
	if err != nil {
		return err
	}
	qa, err = d.norm(p+"q_a_norm", qa)
	if err != nil {
		return err
	}
	q, err := d.project(p+"wq_b", qa, int(c.Heads*c.HeadDim))
	if err != nil {
		return err
	}
	compressed, err := d.project(p+"wkv_a_with_mqa", n, int(c.KVRank+c.RopeDim))
	if err != nil {
		return err
	}
	kv, err := d.norm(p+"kv_a_norm", compressed[:c.KVRank])
	if err != nil {
		return err
	}
	var att []float32
	if d.gpu == nil {
		kvB, err := d.w.Matrix(p+"wkv_b", int(c.Heads*(c.NopeDim+c.ValueDim)), int(c.KVRank))
		if err != nil {
			return err
		}
		att, err = a.Step(q, kv, compressed[c.KVRank:], kvB, c.RopeTheta, scale)
		if err != nil {
			return err
		}
	} else {
		att, err = d.gpuMLA(layer, p+"wkv_b", a, q, kv, compressed[c.KVRank:], scale)
		if err != nil {
			return err
		}
		a.length++
	}
	proj, err := d.project(p+"wo", att, len(x))
	if err != nil {
		return err
	}
	for i := range x {
		x[i] += proj[i]
	}
	return nil
}

func (d *Decoder) feedForward(layer int, prefix string, x []float32) error {
	n, err := d.norm(prefix+".ffn_norm", x)
	if err != nil {
		return err
	}
	m := d.c.MoE
	gate, err := d.project(prefix+".gate", n, int(m.Experts))
	if err != nil {
		return err
	}
	var release func() error
	var batch *deviceBatch
	var selected *tokenSelection
	if d.gpu != nil {
		batch, err = d.gpu.beginExperts(d.w, layer, prefix, gate, nil)
		if err != nil {
			return err
		}
		release = batch.finish
		selected = &batch.selection
	}
	var prepare func([]int, []float64) error
	if d.cache != nil {
		prepare = func(ids []int, weights []float64) error {
			var err error
			release, err = d.cache.pin(d.w, layer, prefix, ids, weights)
			return err
		}
	}
	var out []float32
	if batch != nil && d.gpu.bank.dma != nil {
		out, err = batch.runSplitJoin(d.w, n, float32(m.RoutedScale))
		if err == nil && m.SharedExperts == 1 {
			base := prefix + ".shared_experts"
			g, gerr := d.project(base+".w1", n, int(m.HiddenDim))
			if gerr != nil {
				err = gerr
			} else if u, uerr := d.project(base+".w3", n, int(m.HiddenDim)); uerr != nil {
				err = uerr
			} else {
				for i := range u {
					u[i] = float32(float64(g[i])/(1+math.Exp(-float64(g[i])))*float64(u[i]))
				}
				if sh, serr := d.project(base+".w2", u, len(x)); serr != nil {
					err = serr
				} else {
					for i := range out {
						out[i] += sh[i]
					}
				}
			}
		}
	} else {
		out, err = routeToken(d.c, n, n, gate, nil, float32(m.RoutedScale), prepare, selected, func(expert int, kind string, in []float32) ([]float32, error) {
			if batch != nil && expert >= 0 {
				return batch.project(d.w, expert, kind, in)
			}
			base := prefix + ".shared_experts"
			if expert >= 0 {
				base = fmt.Sprintf("%s.experts.%d", prefix, expert)
			}
			if d.cache != nil {
				return d.cache.project(d.w, layer, expert, base, kind, in)
			}
			switch kind {
			case "gate":
				return d.project(base+".w1", in, int(m.HiddenDim))
			case "up":
				return d.project(base+".w3", in, int(m.HiddenDim))
			case "down":
				return d.project(base+".w2", in, len(x))
			default:
				return nil, fmt.Errorf("mistral: unsupported expert projection %q", kind)
			}
		})
	}
	if release != nil {
		if e := release(); err == nil {
			err = e
		}
	}
	if err != nil {
		return err
	}
	for i := range x {
		x[i] += out[i]
	}
	return nil
}

func (d *Decoder) norm(name string, x []float32) ([]float32, error) {
	w, err := d.constant(name+".weight", len(x))
	if err != nil {
		return nil, err
	}
	var sum float64
	for _, v := range x {
		sum += float64(v) * float64(v)
	}
	inv := float32(1 / math.Sqrt(sum/float64(len(x))+d.c.NormEps))
	y := make([]float32, len(x))
	for i := range x {
		y[i] = x[i] * inv * w[i]
	}
	return y, nil
}
