package museglimmer

import (
	"fmt"
	"math"
	"math/rand"
)

type TextLayerWeights struct {
	InputNorm, PreFFNNorm, PostAttnNorm, PostFFNNorm []float32
	QProj, KProj, VProj, GateProj, OProj             []float32
	MLPGate, MLPUp, MLPDown                          []float32
}

type TextModel struct {
	Config                         TextConfig
	EmbedTokens, FinalNorm, LMHead []float32
	Layers                         []TextLayerWeights
}

func NewSyntheticTextModel(c TextConfig, seed int64) (*TextModel, error) {
	h := c.HiddenSize
	inter := c.IntermediateSize
	qDim := c.NumAttentionHeads * c.HeadDim
	kvDim := c.NumKeyValueHeads * c.HeadDim
	if h <= 0 || inter <= 0 || qDim <= 0 || kvDim <= 0 || c.NumHiddenLayers <= 0 || c.VocabSize <= 0 {
		return nil, fmt.Errorf("invalid config")
	}
	if c.NumAttentionHeads%c.NumKeyValueHeads != 0 {
		return nil, fmt.Errorf("num_attention_heads (%d) must be divisible by num_key_value_heads (%d)", c.NumAttentionHeads, c.NumKeyValueHeads)
	}
	r := rand.New(rand.NewSource(seed))
	w := func(n int) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(r.NormFloat64() * 0.08)
		}
		return x
	}
	m := &TextModel{
		Config:      c,
		EmbedTokens: w(c.VocabSize * h),
		FinalNorm:   ones(h),
		LMHead:      w(c.VocabSize * h),
		Layers:      make([]TextLayerWeights, c.NumHiddenLayers),
	}
	for i := range m.Layers {
		l := &m.Layers[i]
		l.InputNorm = ones(h)
		l.PreFFNNorm = ones(h)
		l.PostAttnNorm = ones(h)
		l.PostFFNNorm = ones(h)
		l.QProj = w(qDim * h)
		l.KProj = w(kvDim * h)
		l.VProj = w(kvDim * h)
		l.GateProj = w(qDim * h)
		l.OProj = w(h * qDim)
		l.MLPGate = w(inter * h)
		l.MLPUp = w(inter * h)
		l.MLPDown = w(h * inter)
	}
	return m, nil
}

func ones(n int) []float32 {
	x := make([]float32, n)
	for i := range x {
		x[i] = 1
	}
	return x
}

func (m *TextModel) SpliceVisualEmbeddings(t []int, id int, v [][]float32) ([][]float32, error) {
	o := make([][]float32, 0, len(t))
	i := 0
	for _, x := range t {
		if x < 0 || x >= m.Config.VocabSize {
			return nil, fmt.Errorf("token out of range")
		}
		if x == id {
			if i >= len(v) || len(v[i]) != m.Config.HiddenSize {
				return nil, fmt.Errorf("visual count/width mismatch")
			}
			o = append(o, append([]float32(nil), v[i]...))
			i++
		} else {
			o = append(o, append([]float32(nil), m.EmbedTokens[x*m.Config.HiddenSize:(x+1)*m.Config.HiddenSize]...))
		}
	}
	if i != len(v) {
		return nil, fmt.Errorf("visual count mismatch")
	}
	return o, nil
}

func (m *TextModel) ForwardTokens(t []int, c *HybridKVCache, s map[int]bool) ([][]float32, map[int][][]float32, error) {
	e := make([][]float32, len(t))
	for i, x := range t {
		if x < 0 || x >= m.Config.VocabSize {
			return nil, nil, fmt.Errorf("token out of range")
		}
		e[i] = m.EmbedTokens[x*m.Config.HiddenSize : (x+1)*m.Config.HiddenSize]
	}
	return m.ForwardEmbeddings(e, c, s)
}

func (m *TextModel) ForwardEmbeddings(e [][]float32, c *HybridKVCache, s map[int]bool) ([][]float32, map[int][][]float32, error) {
	if c == nil {
		return nil, nil, fmt.Errorf("nil cache")
	}
	h := m.Config.HiddenSize
	inter := m.Config.IntermediateSize
	nQ := m.Config.NumAttentionHeads
	nKV := m.Config.NumKeyValueHeads
	headDim := m.Config.HeadDim
	qDim := nQ * headDim
	gqaGroup := nQ / nKV
	attnScale := 1.0 / math.Sqrt(float64(headDim))
	if m.Config.QKScaleFactor > 0 {
		attnScale *= m.Config.QKScaleFactor
	}
	outMult := m.Config.OutputMultiplier
	if outMult == 0 {
		outMult = 1.0
	}
	postEps := m.Config.PostNormEps
	if postEps <= 0 {
		postEps = m.Config.RMSNormEps
	}

	taps := make(map[int][][]float32)
	out := make([][]float32, len(e))
	basePos := c.seq

	for ti, x0 := range e {
		if len(x0) != h {
			return nil, nil, fmt.Errorf("bad embedding width")
		}
		pos := basePos + ti
		x := append([]float32(nil), x0...)
		for li, l := range m.Layers {
			z := norm(x, l.InputNorm, m.Config.RMSNormEps)
			q := linear(l.QProj, z, qDim)
			k := linear(l.KProj, z, nKV*headDim)
			v := linear(l.VProj, z, nKV*headDim)
			gate := linear(l.GateProj, z, qDim)

			// Apply RoPE only on layers with layer_rope_theta[li] > 0; 0 is NoPE.
			if li < len(m.Config.LayerRopeTheta) && m.Config.LayerRopeTheta[li] > 0 {
				theta := m.Config.LayerRopeTheta[li]
				applyRoPE(q, nQ, headDim, pos, theta)
				applyRoPE(k, nKV, headDim, pos, theta)
			}

			if err := c.Append(li, k, v); err != nil {
				return nil, nil, err
			}
			ks, vs, err := c.Get(li)
			if err != nil {
				return nil, nil, err
			}
			attnOut := make([]float32, qDim)
			if len(ks) > 0 {
				scores := make([]float64, len(ks))
				for qh := 0; qh < nQ; qh++ {
					kvh := qh / gqaGroup
					qOff := qh * headDim
					kvOff := kvh * headDim
					maxScore := math.Inf(-1)
					for j := range ks {
						dot := 0.0
						for d := 0; d < headDim; d++ {
							dot += float64(q[qOff+d]) * float64(ks[j][kvOff+d])
						}
						sc := dot * attnScale
						scores[j] = sc
						if sc > maxScore {
							maxScore = sc
						}
					}
					sumExp := 0.0
					for j := range scores {
						scores[j] = math.Exp(scores[j] - maxScore)
						sumExp += scores[j]
					}
					invSum := 1.0 / sumExp
					for d := 0; d < headDim; d++ {
						acc := 0.0
						for j := range vs {
							acc += scores[j] * invSum * float64(vs[j][kvOff+d])
						}
						attnOut[qOff+d] = float32(acc)
					}
				}
			}
			for d := range attnOut {
				attnOut[d] *= float32(1.0 / (1.0 + math.Exp(-float64(gate[d]))))
			}
			o := norm(linear(l.OProj, attnOut, h), l.PostAttnNorm, postEps)
			for d := range x {
				x[d] += o[d]
			}
			z = norm(x, l.PreFFNNorm, m.Config.RMSNormEps)
			g := linear(l.MLPGate, z, inter)
			u := linear(l.MLPUp, z, inter)
			for d := range g {
				g[d] = float32(float64(g[d])/(1.0+math.Exp(-float64(g[d])))) * u[d]
			}
			f := norm(linear(l.MLPDown, g, h), l.PostFFNNorm, postEps)
			for d := range x {
				x[d] += f[d]
			}
			if s != nil && s[li] {
				taps[li] = append(taps[li], append([]float32(nil), x...))
			}
		}
		z := norm(x, m.FinalNorm, m.Config.RMSNormEps)
		logits := linear(m.LMHead, z, m.Config.VocabSize)
		capVal := m.Config.FinalLogitSoftcapping
		for j := range logits {
			val := float64(logits[j]) * outMult
			if capVal > 0 {
				val = capVal * math.Tanh(val/capVal)
			}
			logits[j] = float32(val)
		}
		out[ti] = logits
	}
	c.seq += len(e)
	return out, taps, nil
}

func applyRoPE(vec []float32, numHeads, headDim, pos int, theta float64) {
	half := headDim / 2
	for h := 0; h < numHeads; h++ {
		off := h * headDim
		for i := 0; i < half; i++ {
			freq := float64(pos) / math.Pow(theta, float64(2*i)/float64(headDim))
			cosV, sinV := math.Cos(freq), math.Sin(freq)
			x0 := float64(vec[off+i])
			x1 := float64(vec[off+i+half])
			vec[off+i] = float32(x0*cosV - x1*sinV)
			vec[off+i+half] = float32(x0*sinV + x1*cosV)
		}
	}
}

func linear(w, x []float32, n int) []float32 {
	r := make([]float32, n)
	h := len(x)
	for i := range r {
		row := w[i*h : i*h+h]
		acc := 0.0
		for j := 0; j < h; j++ {
			acc += float64(row[j]) * float64(x[j])
		}
		r[i] = float32(acc)
	}
	return r
}

func norm(x, w []float32, eps float64) []float32 {
	r := make([]float32, len(x))
	s := 0.0
	for _, v := range x {
		s += float64(v) * float64(v)
	}
	scale := 1.0 / math.Sqrt(s/float64(len(x))+eps)
	for i := range x {
		r[i] = float32(float64(x[i]) * scale * float64(w[i]))
	}
	return r
}
