package portable

import "math"

func emit(cmds []Dispatch, set, x, y uint32, p Params) []Dispatch {
	return append(cmds, Dispatch{X: x, Y: y, Set: set, Params: p})
}

func elementwise(cmds []Dispatch, set uint32, p Params) []Dispatch {
	return emit(cmds, set, (p.Width+workgroupSize-1)/workgroupSize, 1, p)
}

func (m matrix) packed() bool {
	return (m.format == formatQ4 || m.format == formatQ8) && m.groupSize == 64 && m.cols%64 == 0
}

func (m matrix) params(op, src, dst uint32) Params {
	return Params{Op: op, Src: src, Dst: dst, Width: m.cols, Weights: m.weights,
		Scales: m.scales, Bias: m.bias, GroupSize: m.groupSize, Format: m.format}
}

const (
	storePlain uint32 = iota
	storeResidual
	storeSwiGLU
)

// C is the number of token rows, D is the projection store operation.
func (m matrix) linear(cmds []Dispatch, set, src, dst, batch, store uint32) []Dispatch {
	x := min(m.rows, maxGridX)
	p := m.params(opLinear, src, dst)
	p.A, p.B, p.C, p.D = m.rows, x, batch, store
	return emit(cmds, set, x, (m.rows+x-1)/x, p)
}

func (d *decoder) norm(cmds []Dispatch, set, src, dst, width, rows, weights, freq, pos uint32) []Dispatch {
	return emit(cmds, set, rows, 1, Params{Op: opNorm, Src: src, Dst: dst, Width: width,
		Weights: weights, A: pos, B: freq, C: math.Float32bits(d.cfg.RMSNormEps)})
}

// Process a single causal sequence layer by layer. Each token occupies
// one row of each intermediate. Devices without packed prefill submit a
// sequence of single-token plans with the original scratch layout.
func (d *decoder) chunkCommands(cmds []Dispatch, c *cache, tokens []int32, position int) []Dispatch {
	return d.rowCommands(cmds, c, tokens, position, nil)
}

// With peers, each row belongs to a different request. Only attention
// binds per-request storage. All projections still reuse packed weights.
func (d *decoder) rowCommands(cmds []Dispatch, c *cache, tokens []int32, position int, peers []*cache) []Dispatch {
	s := c.scratch
	batch := uint32(len(tokens))
	hidden, inter := uint32(d.cfg.HiddenSize), uint32(d.cfg.IntermediateSize)
	for i, token := range tokens {
		p := d.embed.params(opLookup, 0, s.x+uint32(i)*hidden)
		p.A = uint32(token)
		cmds = elementwise(cmds, 0, p)
	}
	residual, up := s.residual, s.up
	add, mul := storePlain, storePlain
	if d.packedPrefill {
		residual, up = s.x, s.gate
		add, mul = storeResidual, storeSwiGLU
	}
	for i, physical := range d.layerOrder {
		l := d.layers[physical]
		set := uint32(i + 1)
		cmds = d.norm(cmds, set, s.x, s.norm, hidden, batch, l.inputNorm, 0, 0)
		cmds = l.q.linear(cmds, set, s.norm, s.q, batch, storePlain)
		cmds = l.k.linear(cmds, set, s.norm, s.k, batch, storePlain)
		cmds = l.v.linear(cmds, set, s.norm, s.v, batch, storePlain)
		if len(peers) == 0 {
			cmds = d.attentionCommands(cmds, s, set, i, l, c.capacity, position, batch)
		} else {
			q := uint32(d.cfg.NumAttentionHeads * d.cfg.HeadDim)
			kv := uint32(d.cfg.NumKeyValueHeads * d.cfg.HeadDim)
			for j, peer := range peers {
				row := s
				row.q += uint32(j) * q
				row.attn += uint32(j) * q
				row.k += uint32(j) * kv
				row.v += uint32(j) * kv
				peerSet := set + uint32(j*len(c.groups))
				cmds = d.attentionCommands(cmds, row, peerSet, i, l, peer.capacity, peer.position, 1)
			}
		}
		cmds = l.o.linear(cmds, set, s.attn, residual, batch, add)
		if !d.packedPrefill {
			cmds = elementwise(cmds, set, Params{Op: opAdd, Src: s.residual, Dst: s.x, Width: hidden})
		}

		cmds = d.norm(cmds, set, s.x, s.norm, hidden, batch, l.postNorm, 0, 0)
		cmds = l.gate.linear(cmds, set, s.norm, s.gate, batch, storePlain)
		cmds = l.up.linear(cmds, set, s.norm, up, batch, mul)
		if !d.packedPrefill {
			cmds = elementwise(cmds, set, Params{Op: opSwiGLU, Src: s.up, Dst: s.gate, Width: inter})
		}
		cmds = l.down.linear(cmds, set, s.gate, residual, batch, add)
		if !d.packedPrefill {
			cmds = elementwise(cmds, set, Params{Op: opAdd, Src: s.residual, Dst: s.x, Width: hidden})
		}
	}
	return cmds
}

func (d *decoder) attentionCommands(cmds []Dispatch, s scratch, set uint32, i int, l layer, capacity, position int, batch uint32) []Dispatch {
	qHeads, kvHeads, headDim := uint32(d.cfg.NumAttentionHeads), uint32(d.cfg.NumKeyValueHeads), uint32(d.cfg.HeadDim)
	kvDim, stride := kvHeads*headDim, uint32(capacity)
	if d.fusedAttention {
		// Each Q head rotates in place. K heads write rotated keys and
		// the matching V row directly into separate cache planes.
		cmds = emit(cmds, set, qHeads+kvHeads, batch, Params{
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
	var limit uint32
	window, globalStride := d.cfg.SlidingWindowSize, d.cfg.GlobalLayerStride
	if window > 0 && (globalStride == 0 || (i+1)%globalStride != 0) {
		count = min(count, window)
		limit = uint32(min(window, capacity))
	}
	attention := Params{Op: opScores, Src: s.q, Dst: s.scores, Width: headDim, A: qHeads / kvHeads, B: kvDim,
		C: uint32(count), D: stride, E: uint32(position + 1 - count), F: stride}
	if d.fusedAttention {
		attention.Op, attention.Dst, attention.G = opFusedAttention, s.attn, limit
		cmds = emit(cmds, set, qHeads, batch, attention)
	} else {
		cmds = emit(cmds, set, uint32(count), qHeads, attention)
		attention.Op, attention.Src, attention.Dst = opAttention, s.scores, s.attn
		cmds = emit(cmds, set, qHeads, 1, attention)
	}
	return cmds
}

func (d *decoder) outputCommands(cmds []Dispatch, c *cache, last, rows uint32, logits bool) []Dispatch {
	s := c.scratch
	set := uint32(len(d.layerOrder) + 1)
	cmds = d.norm(cmds, set, s.x+last, s.norm, uint32(d.cfg.HiddenSize), rows, d.finalNorm, 0, 0)
	if logits {
		cmds = d.head.linear(cmds, set+1, s.norm, s.logits, rows, storePlain)
		if d.cfg.FinalLogitSoftcap > 0 {
			cmds = elementwise(cmds, set+1, Params{Op: opSoftcap, Dst: s.logits, Width: rows * uint32(d.cfg.VocabSize), A: math.Float32bits(float32(d.cfg.FinalLogitSoftcap))})
		}
	}
	return cmds
}
