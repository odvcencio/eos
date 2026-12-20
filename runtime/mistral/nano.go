package mistral

import (
	"fmt"
	"math"
	"strings"
)

// Nano's hybrid pattern lists sublayers, but each E shares its preceding
// mixer's checkpoint prefix. Bind that association and state just once.
type nanoLayer struct {
	index    int
	prefix   string
	gdp      *nanoGDP
	mqa      *nanoMQA
	shortcut bool
}

func newNanoDecoder(c Config, w *Weights, capacity int) (*Decoder, error) {
	g, s, m := *c.GDP, *c.DSA, *c.MoE
	if c.Residual == nil || c.Residual.Wide.Count != 3 || c.Residual.Wide.Embedding ||
		!(c.Residual.Wide.Retention.MaxForget >= 0 && c.Residual.Wide.Retention.MaxForget <= 1) ||
		c.FFNType != "squared_relu" || c.NoPE != "nope" || !(c.SquaredReLUTanhClampScale > 0 && c.SquaredReLUTanhClampScale <= math.MaxFloat32) ||
		!(c.NormEps > 0 && c.NormEps <= 1) || !(s.NormEps > 0 && s.NormEps <= 1) || s.RopeDim != 0 || !s.MatchNoPE ||
		g.Heads != g.ValueHeads || g.OutputGate != "mamba2" || g.Decay.Activation != "softplus" || g.Decay.LowerBound != nil ||
		!m.Shortcut || !m.LatentNorm || m.SharedExperts != 1 || m.Groups != 1 || m.GroupsPerToken != 1 || m.BiasSpace != "score" || m.RenormStrategy != "NORMALIZED_SIGMOID" ||
		!(m.RoutedScale > 0 && m.RoutedScale <= math.MaxFloat32) || m.ExpertsFakeQuant != "mxfp4" || c.Converted == nil || !c.Converted.PackMxfp4RoutedExperts {
		return nil, fmt.Errorf("mistral: unsupported Nano decoder layout")
	}
	for _, dim := range []uint64{c.Dim, c.HiddenDim, c.Heads, c.HeadDim, c.VocabSize, g.Kernel, g.Steps, g.Heads, g.QKHeadDim, g.VHeadDim, s.TopK, s.Heads, s.HeadDim, m.LatentDim, m.HiddenDim, m.Experts} {
		if dim == 0 || dim > 1<<20 {
			return nil, fmt.Errorf("mistral: invalid Nano dimensions")
		}
	}
	for _, dims := range [][]uint64{{g.Heads, g.Kernel, g.Steps, max(g.QKHeadDim, g.VHeadDim)}, {g.Heads, g.QKHeadDim, g.VHeadDim}, {c.Heads, c.HeadDim}, {s.Heads, s.HeadDim}} {
		if n, err := product(dims...); err != nil || n > 1<<20 {
			return nil, fmt.Errorf("mistral: oversized Nano layer")
		}
	}
	wide := *c.Residual
	c.Residual, c.GDP, c.DSA, c.MoE = &wide, &g, &s, &m
	d := &Decoder{c: c, w: w, capacity: capacity, fixed: make(map[string][]float32)}
	sharing := strings.Split(s.Sharing, ",")
	if len(sharing) != len(c.Pattern) {
		return nil, fmt.Errorf("mistral: inconsistent Nano indexer pattern")
	}
	for i, kind := range c.Pattern {
		if kind == '*' && sharing[i] != "full" || kind != '*' && sharing[i] != "off" {
			return nil, fmt.Errorf("mistral: unsupported index sharing at layer %d", i)
		}
		if kind == 'E' {
			if i == 0 || !strings.ContainsRune("M*", rune(c.Pattern[i-1])) {
				return nil, fmt.Errorf("mistral: orphan expert at layer %d", i)
			}
			continue
		}
		l := nanoLayer{index: i, prefix: fmt.Sprintf("layers.%d.", i), shortcut: i+1 < len(c.Pattern) && c.Pattern[i+1] == 'E'}
		var err error
		switch kind {
		case 'M':
			// Validate the checkpoint shape before reserving recurrent history.
			if _, err = w.tensor(l.prefix+"attention.wk.weight", int(g.Steps*g.Heads*g.QKHeadDim), int(c.Dim)); err != nil {
				return nil, err
			}
			l.gdp, err = newNanoGDP(int(g.Heads), int(g.QKHeadDim), int(g.VHeadDim), int(g.Steps), int(g.Kernel))
		case '*':
			l.mqa, err = newNanoMQA(c, capacity)
		}
		if err != nil {
			return nil, err
		}
		d.nano = append(d.nano, l)
	}
	return d, nil
}

func (d *Decoder) installNanoDevice() {
	for _, l := range d.nano {
		if g := l.gdp; g != nil {
			g.recur = func(q, k, v, beta, decay []float32) ([]float32, error) {
				return d.gpu.Delta(l.index, d.position, g.heads, g.keyDim, g.valueDim, g.steps, q, k, v, beta, decay)
			}
		}
		if a := l.mqa; a != nil {
			a.attend = func(q, k, v []float32, positions []int) ([]float32, error) {
				return d.gpu.Attention(l.index, d.position, d.capacity, a.heads, a.headDim, 0, 1/float32(math.Sqrt(float64(a.headDim))), q, k, v, positions)
			}
		}
	}
}

// Small immutable coefficients and convolution taps are reused every token.
// Never place a dense projection or a routed expert in this host-side cache.
func (d *Decoder) constant(name string, shape ...int) ([]float32, error) {
	t, err := d.w.tensor(name, shape...)
	if err != nil {
		return nil, err
	}
	if x, ok := d.fixed[name]; ok {
		return x, nil
	}
	n, err := checkedCount(shape...)
	if err != nil {
		return nil, err
	}
	x, err := t.floats(0, n)
	if err != nil {
		return nil, err
	}
	if !finiteVector(x) {
		return nil, fmt.Errorf("mistral: nonfinite coefficient %s", name)
	}
	d.fixed[name] = x
	return x, nil
}

type nanoStreams [3][]float32

func (d *Decoder) readStreams(streams nanoStreams, name string) ([]float32, error) {
	gains, err := d.constant(name+".read_logit", len(streams))
	if err != nil {
		return nil, err
	}
	x := make([]float32, d.c.Dim)
	for j, s := range streams {
		factor := float32(sigmoid(float64(gains[j])))
		for i, v := range s {
			x[i] += factor * v
		}
	}
	return x, nil
}
func (d *Decoder) readBranch(streams nanoStreams, reader, norm string) ([]float32, error) {
	x, err := d.readStreams(streams, reader)
	if err != nil {
		return nil, err
	}
	return d.norm(norm, x)
}
func (d *Decoder) writeBranch(streams nanoStreams, name string, update []float32) error {
	w, err := d.constant(name+".write_logit", len(streams))
	if err != nil {
		return err
	}
	r, err := d.constant(name+".discount.retention_logit", len(streams))
	if err != nil {
		return err
	}
	for j, s := range streams {
		gain := float32(2 * sigmoid(float64(w[j])))
		keep := float32(1 - d.c.Residual.Wide.Retention.MaxForget*sigmoid(-float64(r[j])))
		for i, v := range update {
			s[i] = s[i]*keep + gain*v
		}
	}
	return nil
}
func (d *Decoder) nanoForward(x []float32) ([]float32, error) {
	streams := nanoStreams{x, append([]float32(nil), x...), append([]float32(nil), x...)}
	for _, l := range d.nano {
		if err := d.nanoBlock(l, streams); err != nil {
			return nil, fmt.Errorf("mistral: layer %d: %w", l.index, err)
		}
	}
	return d.readStreams(streams, "wide_residual_readout")
}

func (d *Decoder) nanoBlock(l nanoLayer, streams nanoStreams) (err error) {
	p := l.prefix
	var shortcut, scores, bias []float32
	var batch *deviceBatch
	if l.shortcut {
		shortcut, err = d.readBranch(streams, p+"shortcut_moe_reader", p+"shortcut_moe_pre_norm")
		if err != nil {
			return err
		}
		// The router consumes the shortcut before the mixer changes the
		// shared stream. Start the exact expert reads during attention.
		scores, err = d.project(p+"gate", shortcut, int(d.c.MoE.Experts))
		if err != nil {
			return err
		}
		bias, err = d.constant(p+"router_biases", int(d.c.MoE.Experts))
		if err != nil {
			return err
		}
		if d.gpu != nil {
			batch, err = d.gpu.beginExperts(d.w, l.index, p, scores, bias)
			if err != nil {
				return err
			}
			defer func() {
				if e := batch.finish(); err == nil {
					err = e
				}
			}()
		}
	}
	if l.gdp != nil || l.mqa != nil {
		x, err := d.readBranch(streams, p+"attention_connection.reader", p+"attention_norm")
		if err != nil {
			return err
		}
		var out []float32
		if l.gdp != nil {
			out, err = d.gdpStep(p+"attention.", l.gdp, x)
		} else {
			out, err = d.mqaStep(p+"attention.", l.mqa, x)
		}
		if err != nil {
			return err
		}
		if err := d.writeBranch(streams, p+"attention_connection.writer", out); err != nil {
			return err
		}
		if !l.shortcut {
			return nil
		}
	}
	shared, err := d.readBranch(streams, p+"ffn_connection.reader", p+"ffn_norm")
	if err != nil {
		return err
	}
	var out []float32
	if l.shortcut {
		out, err = d.nanoExperts(p, shortcut, shared, scores, bias, batch)
	} else {
		h, e := d.project(p+"ffn.ffn.w1", shared, int(d.c.HiddenDim))
		if e != nil {
			return e
		}
		limit := d.c.SquaredReLUTanhClampScale
		for i, f := range h {
			v := limit * math.Tanh(math.Max(0, float64(f))/limit)
			h[i] = float32(v * v)
		}
		out, err = d.project(p+"ffn.ffn.w2", h, len(shared))
	}
	if err != nil {
		return err
	}
	return d.writeBranch(streams, p+"ffn_connection.writer", out)
}

func (d *Decoder) gdpStep(p string, g *nanoGDP, x []float32) ([]float32, error) {
	qn, vn := g.heads*g.keyDim, g.heads*g.valueDim
	var params [12][]float32
	for i, item := range []struct {
		name string
		rows int
	}{
		{"wq", qn}, {"wk", qn * g.steps}, {"wv", vn * g.steps}, {"w_beta", g.heads * g.steps}, {"w_decay", g.heads}, {"wo_gate", vn},
	} {
		y, err := d.project(p+item.name, x, item.rows)
		if err != nil {
			return nil, err
		}
		params[i] = y
	}
	for i, item := range []struct {
		name string
		dims []int
	}{
		{"q_conv1d.weight", []int{qn, g.kernel}}, {"k_conv1d.weight", []int{qn * g.steps, g.kernel}}, {"v_conv1d.weight", []int{vn * g.steps, g.kernel}},
		{"decay.A_log", []int{g.heads}}, {"decay.dt_bias", []int{g.heads}}, {"o_norm.weight", []int{vn}},
	} {
		y, err := d.constant(p+item.name, item.dims...)
		if err != nil {
			return nil, err
		}
		params[i+6] = y
	}
	y, err := g.step(params[0], params[1], params[2], params[3], params[4], params[5], params[6], params[7], params[8], params[9], params[10], params[11], d.c.NormEps)
	if err != nil {
		return nil, err
	}
	return d.project(p+"wo", y, len(x))
}

func (d *Decoder) indexNorm(p string, x []float32) ([]float32, error) {
	w, err := d.constant(p+".weight", len(x))
	if err != nil {
		return nil, err
	}
	b, err := d.constant(p+".bias", len(x))
	if err != nil {
		return nil, err
	}
	var mean, variance float64
	for _, v := range x {
		mean += float64(v)
	}
	mean /= float64(len(x))
	for _, v := range x {
		z := float64(v) - mean
		variance += z * z
	}
	inv := 1 / math.Sqrt(variance/float64(len(x))+d.c.DSA.NormEps)
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = float32((float64(v)-mean)*inv)*w[i] + b[i]
	}
	return out, nil
}
func (d *Decoder) mqaStep(p string, a *nanoMQA, x []float32) ([]float32, error) {
	q, err := d.project(p+"wq", x, a.heads*a.headDim)
	if err != nil {
		return nil, err
	}
	k, err := d.project(p+"wk", x, a.headDim)
	if err != nil {
		return nil, err
	}
	v, err := d.project(p+"wv", x, a.headDim)
	if err != nil {
		return nil, err
	}
	var iq, ik, iw []float32
	index := p + "indexer."
	if a.capacity > a.topK {
		ik, err = d.project(index+"wk", x, a.indexDim)
		if err != nil {
			return nil, err
		}
		ik, err = d.indexNorm(index+"k_norm", ik)
		if err != nil {
			return nil, err
		}
		if d.position >= a.topK {
			qn, err := d.indexNorm(index+"q_input_norm", x)
			if err != nil {
				return nil, err
			}
			iq, err = d.project(index+"wq_b", qn, a.indexHeads*a.indexDim)
			if err != nil {
				return nil, err
			}
			iw, err = d.project(index+"weights_proj", x, a.indexHeads)
			if err != nil {
				return nil, err
			}
		}
	}
	y, err := a.step(q, k, v, iq, ik, iw)
	if err != nil {
		return nil, err
	}
	return d.project(p+"wo", y, len(x))
}

func (d *Decoder) nanoExperts(p string, routed, shared, scores, bias []float32, batch *deviceBatch) ([]float32, error) {
	m := d.c.MoE
	if batch != nil && d.gpu.bank.dma != nil {
		latent, err := d.project(p+"routed_expert_down_proj", routed, int(m.LatentDim))
		if err != nil {
			return nil, err
		}
		out, err := batch.runSplitJoin(d.w, latent, float32(m.RoutedScale))
		if err != nil {
			return nil, err
		}
		if m.LatentNorm {
			out, err = d.norm(p+"routed_expert_norm", out)
			if err != nil {
				return nil, err
			}
		}
		out, err = d.project(p+"routed_expert_up_proj", out, int(d.c.Dim))
		if err != nil {
			return nil, err
		}
		if m.SharedExperts == 1 {
			h, err := d.project(p+"shared_experts.w1", shared, int(m.HiddenDim))
			if err != nil {
				return nil, err
			}
			limit := d.c.SquaredReLUTanhClampScale
			for i, f := range h {
				v := limit * math.Tanh(math.Max(0, float64(f))/limit)
				h[i] = float32(v * v)
			}
			sv, err := d.project(p+"shared_experts.w2", h, len(shared))
			if err != nil {
				return nil, err
			}
			for i := range out {
				out[i] += sv[i]
			}
			if !finiteVector(out) {
				return nil, fmt.Errorf("mistral: non-finite shared expert sum")
			}
		}
		return out, nil
	}
	var selected *tokenSelection
	if batch != nil {
		selected = &batch.selection
	}
	return routeToken(d.c, routed, shared, scores, bias, float32(m.RoutedScale), nil, selected, func(id int, kind string, x []float32) ([]float32, error) {
		if batch != nil && id >= 0 {
			return batch.project(d.w, id, kind, x)
		}
		switch kind {
		case "latent_in":
			return d.project(p+"routed_expert_down_proj", x, int(m.LatentDim))
		case "latent_norm":
			return d.norm(p+"routed_expert_norm", x)
		case "latent_out":
			return d.project(p+"routed_expert_up_proj", x, int(d.c.Dim))
		}
		prefix, dim := p+"shared_experts.", d.c.Dim
		if id >= 0 {
			prefix, dim = fmt.Sprintf("%sexperts.%d.", p, id), m.LatentDim
		}
		if kind == "up" {
			return d.project(prefix+"w1", x, int(m.HiddenDim))
		}
		return d.project(prefix+"w2", x, int(dim))
	})
}
