package mistral

import (
	"encoding/binary"
	"fmt"
)

// Keep one interleaved W_kv_b on the host between the key and value
// projections. The two parts still compete separately for the GPU budget.
type mlaStaging struct {
	name string
	raw  []byte
}

func (d *Decoder) mlaProjection(name string, a *MLA, key bool, x []float32) ([]float32, error) {
	g := d.gpu
	wkey := weightKey{name, -1}
	rows, cols := a.value, a.rank
	if key {
		wkey.first = -2
		rows, cols = a.rank, a.nope
	}
	pending := !key && g.mla.name == name
	g.mla.name = ""
	if binding := g.get(wkey); binding != nil {
		return g.apply(binding, rows, cols, a.heads, x)
	}

	t, err := d.w.tensor(name+".weight", a.heads*(a.nope+a.value), a.rank)
	if err != nil {
		return nil, err
	}
	format, err := deviceFormat(t)
	if err != nil {
		return nil, err
	}
	kb, vb := a.nope*a.rank*t.width, a.value*a.rank*t.width
	if max(kb, vb) > deviceTileBytes/a.heads {
		return nil, fmt.Errorf("mistral: MLA projection too large")
	}

	// A cold pair costs one contiguous read. When just one side is
	// resident, avoid rereading its bytes on every subsequent token.
	pair := key && g.weights[weightKey{name, -1}] == nil
	if pair {
		n := a.heads * (kb + vb)
		if cap(g.mla.raw) < n {
			g.mla.raw = make([]byte, n)
		}
		g.mla.raw = g.mla.raw[:n]
		if _, err := t.file.ReadAt(g.mla.raw, t.offset); err != nil {
			return nil, err
		}
	}
	size, offset := vb, kb
	if key {
		size, offset = kb, 0
	}
	n := a.heads * size
	scratch := 0
	if key && !pair {
		scratch = kb
	}
	buf := g.buffer(n + scratch)
	for h := range a.heads {
		dst := buf[h*size : (h+1)*size]
		start := h*(kb+vb) + offset
		var src []byte
		if pair || pending {
			src = g.mla.raw[start : start+size]
		} else {
			src = dst
			if key {
				src = buf[n:]
			}
			if _, err := t.file.ReadAt(src, t.offset+int64(start)); err != nil {
				return nil, err
			}
		}
		if key {
			transposeMLAKey(dst, src, a.nope, a.rank, t.width)
		} else if pending {
			copy(dst, src)
		}
	}
	binding, err := g.bind(wkey, buf[:n], format, 1)
	if err != nil {
		return nil, err
	}
	y, err := g.apply(binding, rows, cols, a.heads, x)
	if pair && err == nil {
		g.mla.name = name
	}
	return y, err
}

// Transpose [nope, rank] without converting FP16, BF16 or FP32 bits.
func transposeMLAKey(dst, src []byte, nope, rank, width int) {
	for i := range nope {
		row := src[i*rank*width:]
		if width == 2 {
			for j := range rank {
				binary.LittleEndian.PutUint16(dst[2*(j*nope+i):], binary.LittleEndian.Uint16(row[2*j:]))
			}
		} else {
			for j := range rank {
				binary.LittleEndian.PutUint32(dst[4*(j*nope+i):], binary.LittleEndian.Uint32(row[4*j:]))
			}
		}
	}
}
