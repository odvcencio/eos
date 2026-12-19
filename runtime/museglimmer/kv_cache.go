package museglimmer

import "fmt"

type KVMode int

const (
	KVModeFP32 KVMode = iota
	KVModeQ4
)

type kvEntry struct {
	fullK, fullV [][]float32
	qk, qv       [][]byte
	sk, sv       [][]float32
	mk, mv       [][]float32
}
type KVSnapshot struct {
	layers []kvEntry
	SeqLen int
}
type HybridKVCache struct {
	cfg    TextConfig
	mode   KVMode
	seq    int
	layers []kvEntry
}

func NewHybridKVCache(cfg TextConfig, mode KVMode) (*HybridKVCache, error) {
	if cfg.NumHiddenLayers <= 0 || cfg.NumKeyValueHeads <= 0 || cfg.HeadDim <= 0 {
		return nil, fmt.Errorf("invalid cache dimensions")
	}
	if mode != KVModeFP32 && mode != KVModeQ4 {
		return nil, fmt.Errorf("invalid KV mode")
	}
	return &HybridKVCache{cfg: cfg, mode: mode, layers: make([]kvEntry, cfg.NumHiddenLayers)}, nil
}
func (c *HybridKVCache) SeqLen() int  { return c.seq }
func (c *HybridKVCache) Mode() KVMode { return c.mode }
func (c *HybridKVCache) sliding(l int) bool {
	return len(c.cfg.LayerTypes) > l && c.cfg.LayerTypes[l] == "sliding_attention"
}
func quantRow(x []float32) ([]byte, []float32, []float32) {
	b := make([]byte, (len(x)+1)/2)
	scales := make([]float32, (len(x)+31)/32)
	mins := make([]float32, len(scales))
	for g := range scales {
		lo, hi := float32(0), float32(0)
		start := g * 32
		end := start + 32
		if end > len(x) {
			end = len(x)
		}
		lo = x[start]
		hi = lo
		for _, v := range x[start:end] {
			if v < lo {
				lo = v
			}
			if v > hi {
				hi = v
			}
		}
		mins[g] = lo
		if hi > lo {
			scales[g] = (hi - lo) / 15
		}
		for i := start; i < end; i++ {
			q := 0
			if scales[g] > 0 {
				q = int((x[i]-lo)/scales[g] + .5)
				if q > 15 {
					q = 15
				}
			}
			if i%2 == 0 {
				b[i/2] = byte(q)
			} else {
				b[i/2] |= byte(q << 4)
			}
		}
	}
	return b, scales, mins
}
func dequantRow(b []byte, s, m []float32, n int) []float32 {
	x := make([]float32, n)
	for i := range x {
		q := int(b[i/2] & 15)
		if i%2 == 1 {
			q = int(b[i/2] >> 4)
		}
		g := i / 32
		x[i] = m[g] + float32(q)*s[g]
	}
	return x
}
func (c *HybridKVCache) Append(layer int, k, v []float32) error {
	if layer < 0 || layer >= len(c.layers) {
		return fmt.Errorf("layer out of range")
	}
	n := c.cfg.NumKeyValueHeads * c.cfg.HeadDim
	if len(k) != n || len(v) != n {
		return fmt.Errorf("invalid KV width")
	}
	e := &c.layers[layer]
	if c.sliding(layer) || c.mode == KVModeFP32 {
		e.fullK = append(e.fullK, append([]float32(nil), k...))
		e.fullV = append(e.fullV, append([]float32(nil), v...))
		if c.sliding(layer) && c.cfg.SlidingWindow > 0 && len(e.fullK) > c.cfg.SlidingWindow {
			e.fullK = e.fullK[1:]
			e.fullV = e.fullV[1:]
		}
	} else {
		q, s, m := quantRow(k)
		e.qk = append(e.qk, q)
		e.sk = append(e.sk, s)
		e.mk = append(e.mk, m)
		q, s, m = quantRow(v)
		e.qv = append(e.qv, q)
		e.sv = append(e.sv, s)
		e.mv = append(e.mv, m)
	}
	return nil
}
func (c *HybridKVCache) Get(layer int) ([][]float32, [][]float32, error) {
	if layer < 0 || layer >= len(c.layers) {
		return nil, nil, fmt.Errorf("layer out of range")
	}
	e := c.layers[layer]
	if len(e.qk) == 0 {
		return cloneRows(e.fullK), cloneRows(e.fullV), nil
	}
	k, v := make([][]float32, len(e.qk)), make([][]float32, len(e.qv))
	n := c.cfg.NumKeyValueHeads * c.cfg.HeadDim
	for i := range k {
		k[i] = dequantRow(e.qk[i], e.sk[i], e.mk[i], n)
		v[i] = dequantRow(e.qv[i], e.sv[i], e.mv[i], n)
	}
	return k, v, nil
}

// GetReadOnly returns cached KV slices without cloning unquantized sliding/FP32 rows.
// Callers must treat the returned slices as read-only until the next Append/Truncate/Restore.
func (c *HybridKVCache) GetReadOnly(layer int) ([][]float32, [][]float32, error) {
	if layer < 0 || layer >= len(c.layers) {
		return nil, nil, fmt.Errorf("layer out of range")
	}
	e := &c.layers[layer]
	if len(e.qk) == 0 {
		return e.fullK, e.fullV, nil
	}
	n := c.cfg.NumKeyValueHeads * c.cfg.HeadDim
	k, v := make([][]float32, len(e.qk)), make([][]float32, len(e.qv))
	for i := range k {
		k[i] = dequantRow(e.qk[i], e.sk[i], e.mk[i], n)
		v[i] = dequantRow(e.qv[i], e.sv[i], e.mv[i], n)
	}
	return k, v, nil
}
func cloneRows(x [][]float32) [][]float32 {
	r := make([][]float32, len(x))
	for i := range x {
		r[i] = append([]float32(nil), x[i]...)
	}
	return r
}
func cloneEntry(e kvEntry) kvEntry {
	n := kvEntry{fullK: cloneRows(e.fullK), fullV: cloneRows(e.fullV), qk: cloneRowsBytes(e.qk), qv: cloneRowsBytes(e.qv), sk: cloneRows(e.sk), sv: cloneRows(e.sv), mk: cloneRows(e.mk), mv: cloneRows(e.mv)}
	return n
}
func cloneRowsBytes(x [][]byte) [][]byte {
	r := make([][]byte, len(x))
	for i := range x {
		r[i] = append([]byte(nil), x[i]...)
	}
	return r
}
func (c *HybridKVCache) Snapshot() *KVSnapshot {
	s := &KVSnapshot{SeqLen: c.seq, layers: make([]kvEntry, len(c.layers))}
	for i, e := range c.layers {
		s.layers[i] = cloneEntry(e)
	}
	return s
}
func (c *HybridKVCache) Restore(s *KVSnapshot) error {
	if s == nil || len(s.layers) != len(c.layers) {
		return fmt.Errorf("incompatible snapshot")
	}
	for i, e := range s.layers {
		c.layers[i] = cloneEntry(e)
	}
	c.seq = s.SeqLen
	return nil
}
func (c *HybridKVCache) Truncate(pos int) error {
	if pos < 0 || pos > c.seq {
		return fmt.Errorf("invalid truncate position")
	}
	for l := range c.layers {
		e := &c.layers[l]
		if c.sliding(l) {
			drop := c.seq - pos
			if drop > 0 {
				if drop >= len(e.fullK) {
					e.fullK = nil
					e.fullV = nil
				} else {
					e.fullK = e.fullK[:len(e.fullK)-drop]
					e.fullV = e.fullV[:len(e.fullV)-drop]
				}
			}
			continue
		}
		if len(e.qk) > 0 {
			e.qk = e.qk[:minInt(pos, len(e.qk))]
			e.qv = e.qv[:minInt(pos, len(e.qv))]
			e.sk = e.sk[:len(e.qk)]
			e.sv = e.sv[:len(e.qv)]
			e.mk = e.mk[:len(e.qk)]
			e.mv = e.mv[:len(e.qv)]
		} else {
			e.fullK = e.fullK[:minInt(pos, len(e.fullK))]
			e.fullV = e.fullV[:minInt(pos, len(e.fullV))]
		}
	}
	c.seq = pos
	return nil
}
func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}
func (c *HybridKVCache) MemoryBytes() int64 {
	var n int64
	for _, e := range c.layers {
		for _, r := range e.fullK {
			n += int64(len(r) * 4)
		}
		for _, r := range e.fullV {
			n += int64(len(r) * 4)
		}
		for _, r := range e.qk {
			n += int64(len(r))
		}
		for _, r := range e.qv {
			n += int64(len(r))
		}
		for _, a := range [][]float32{flattenRows(e.sk), flattenRows(e.sv), flattenRows(e.mk), flattenRows(e.mv)} {
			n += int64(len(a) * 4)
		}
	}
	return n
}
func flattenRows(x [][]float32) []float32 {
	var r []float32
	for _, a := range x {
		r = append(r, a...)
	}
	return r
}
