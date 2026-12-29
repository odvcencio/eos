package portable

import "math"

func emit(cmds []Dispatch, set, x, y uint32, p Params) []Dispatch {
	return append(cmds, Dispatch{X: x, Y: y, Set: set, Params: p})
}

func elementwise(cmds []Dispatch, set uint32, p Params) []Dispatch {
	return emit(cmds, set, (p.Width+workgroupSize-1)/workgroupSize, 1, p)
}

func (m matrix) params(op, src, dst uint32) Params {
	return Params{Op: op, Src: src, Dst: dst, Width: m.cols, Weights: m.weights,
		Scales: m.scales, Bias: m.bias, GroupSize: m.groupSize, Format: m.format}
}

func (m matrix) linear(cmds []Dispatch, set, src, dst uint32) []Dispatch {
	x := min(m.rows, maxGridX)
	p := m.params(opLinear, src, dst)
	p.A, p.B = m.rows, x
	return emit(cmds, set, x, (m.rows+x-1)/x, p)
}

func (d *decoder) norm(cmds []Dispatch, set, src, dst, width, rows, weights, freq, pos uint32) []Dispatch {
	return emit(cmds, set, rows, 1, Params{Op: opNorm, Src: src, Dst: dst, Width: width,
		Weights: weights, A: pos, B: freq, C: math.Float32bits(d.cfg.RMSNormEps)})
}

func (d *decoder) tokenCommands(cmds []Dispatch, c *cache, token int32, position int) []Dispatch {
	s := c.scratch
	p := d.embed.params(opLookup, 0, s.x)
	p.A = uint32(token)
	cmds = elementwise(cmds, 0, p)

	hidden, inter := uint32(d.cfg.HiddenSize), uint32(d.cfg.IntermediateSize)
	qHeads, kvHeads, headDim := uint32(d.cfg.NumAttentionHeads), uint32(d.cfg.NumKeyValueHeads), uint32(d.cfg.HeadDim)
	kvDim, stride := kvHeads*headDim, uint32(c.capacity)
	for i, physical := range d.layerOrder {
		l := d.layers[physical]
		set := uint32(i + 1)
		cmds = d.norm(cmds, set, s.x, s.norm, hidden, 1, l.inputNorm, 0, 0)
		cmds = l.q.linear(cmds, set, s.norm, s.q)
		cmds = l.k.linear(cmds, set, s.norm, s.k)
		cmds = l.v.linear(cmds, set, s.norm, s.v)
		if d.fusedAttention {
			// Each Q head rotates in place. K heads write rotated keys and
			// the matching V row directly into separate cache planes.
			cmds = emit(cmds, set, qHeads+kvHeads, 1, Params{
				Op: opNormKV, Src: s.q, Dst: s.k, Width: headDim,
				Weights: l.qNorm, Scales: l.kNorm, A: uint32(position), B: l.invFreq,
				C: math.Float32bits(d.cfg.RMSNormEps), D: qHeads, E: kvHeads, F: stride, G: s.v,
			})
		} else {
			cmds = d.norm(cmds, set, s.q, s.q, headDim, qHeads, l.qNorm, l.invFreq, uint32(position))
			cmds = d.norm(cmds, set, s.k, s.k, headDim, kvHeads, l.kNorm, l.invFreq, uint32(position))
			cmds = elementwise(cmds, set, Params{Op: opStoreKV, Src: s.k, Dst: s.v, Width: kvDim, A: uint32(position), B: stride})
		}

		count := position + 1
		window, globalStride := d.cfg.SlidingWindowSize, d.cfg.GlobalLayerStride
		if window > 0 && (globalStride == 0 || (i+1)%globalStride != 0) {
			count = min(count, window)
		}
		attention := Params{Op: opScores, Src: s.q, Dst: s.scores, Width: headDim, A: qHeads / kvHeads, B: kvDim,
			C: uint32(count), D: stride, E: uint32(position + 1 - count), F: stride}
		if d.fusedAttention {
			attention.Op, attention.Dst = opFusedAttention, s.attn
			cmds = emit(cmds, set, qHeads, 1, attention)
		} else {
			cmds = emit(cmds, set, uint32(count), qHeads, attention)
			attention.Op, attention.Src, attention.Dst = opAttention, s.scores, s.attn
			cmds = emit(cmds, set, qHeads, 1, attention)
		}
		cmds = l.o.linear(cmds, set, s.attn, s.residual)
		cmds = elementwise(cmds, set, Params{Op: opAdd, Src: s.residual, Dst: s.x, Width: hidden})

		cmds = d.norm(cmds, set, s.x, s.norm, hidden, 1, l.postNorm, 0, 0)
		cmds = l.gate.linear(cmds, set, s.norm, s.gate)
		cmds = l.up.linear(cmds, set, s.norm, s.up)
		cmds = elementwise(cmds, set, Params{Op: opSwiGLU, Src: s.up, Dst: s.gate, Width: inter})
		cmds = l.down.linear(cmds, set, s.gate, s.residual)
		cmds = elementwise(cmds, set, Params{Op: opAdd, Src: s.residual, Dst: s.x, Width: hidden})
	}
	return cmds
}

func (d *decoder) outputCommands(cmds []Dispatch, c *cache, logits bool) []Dispatch {
	s := c.scratch
	set := uint32(len(d.layerOrder) + 1)
	cmds = d.norm(cmds, set, s.x, s.norm, uint32(d.cfg.HiddenSize), 1, d.finalNorm, 0, 0)
	if logits {
		cmds = d.head.linear(cmds, set+1, s.norm, s.logits)
		if d.cfg.FinalLogitSoftcap > 0 {
			cmds = elementwise(cmds, set+1, Params{Op: opSoftcap, Dst: s.logits, Width: uint32(d.cfg.VocabSize), A: math.Float32bits(float32(d.cfg.FinalLogitSoftcap))})
		}
	}
	return cmds
}
