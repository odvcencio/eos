package portable

import (
	"fmt"
	"math"

	"m31labs.dev/eos/runtime/backend"
)

// A prompt returns just its last row. Independent decode requests each
// need a full result row, but share one temporary arena per decoder.
func (d *decoder) scratchPlan(rows, outputs int, scores uint64) (scratch, uint64) {
	cfg := d.cfg
	h, inter := uint64(cfg.HiddenSize), uint64(cfg.IntermediateSize)
	q, kv := uint64(cfg.NumAttentionHeads*cfg.HeadDim), uint64(cfg.NumKeyValueHeads*cfg.HeadDim)
	var words uint64
	alloc := func(n uint64) uint32 {
		start := words
		words += n
		return uint32(start)
	}
	n := uint64(rows)
	s := scratch{x: alloc(n * h), norm: alloc(n * h), q: alloc(n * q), k: alloc(n * kv), v: alloc(n * kv), attn: alloc(n * q)}
	if !d.packedPrefill {
		s.residual = alloc(h)
	}
	s.gate = alloc(n * inter)
	if !d.packedPrefill {
		s.up = alloc(inter)
	}
	s.scores = alloc(scores)
	s.logits = alloc(uint64(outputs) * uint64(cfg.VocabSize))
	return s, words * 4
}

func (d *decoder) MaxDecodeBatch() int {
	if d.packedPrefill && d.head.packed() {
		return 8
	}
	return 1
}

func (d *decoder) releaseDecodeBuf() {
	if d.decodeBuf != nil {
		d.decodeBuf.Close()
		d.stats.ScratchBytes -= d.decodeBytes
		d.decodeBuf, d.decodeBytes = nil, 0
	}
}

// Let a new request reclaim optional decode scratch under memory pressure.
func (d *decoder) allocateCache(size int) (Buffer, error) {
	buf, err := d.device.Allocate(size)
	if err != nil && d.decodeBuf != nil {
		d.releaseDecodeBuf()
		return d.device.Allocate(size)
	}
	return buf, err
}

func (d *decoder) DecodeBatch(tokens []int32, caches []backend.PortableDecoderCache) ([][]float32, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	n := len(tokens)
	if d.device == nil || n < 2 || n != len(caches) || n > d.MaxDecodeBatch() {
		return nil, fmt.Errorf("invalid portable decode batch of %d tokens and %d caches", n, len(caches))
	}
	peers := make([]*cache, n)
	for j, storage := range caches {
		c, ok := storage.(*cache)
		if !ok || c == nil || c.owner != d || c.scratchBuf == nil || c.position >= c.capacity {
			return nil, fmt.Errorf("invalid or full decode cache at row %d", j)
		}
		if tokens[j] < 0 || int(tokens[j]) >= d.cfg.VocabSize {
			return nil, fmt.Errorf("invalid token ID at row %d", j)
		}
		for _, prev := range peers[:j] {
			if prev == c {
				return nil, fmt.Errorf("duplicate decode cache at row %d", j)
			}
		}
		peers[j] = c
	}
	layout, size := d.scratchPlan(n, n, 0)
	if size > math.MaxInt32 {
		return nil, backend.ErrDecodeBatchUnavailable
	}
	if d.decodeBytes < size {
		d.releaseDecodeBuf()
		buf, err := d.device.Allocate(int(size))
		if err != nil {
			return nil, fmt.Errorf("%w: %w", backend.ErrDecodeBatchUnavailable, err)
		}
		d.decodeBuf, d.decodeBytes = buf, size
		d.stats.ScratchBytes += size
	}
	// Each set keeps its own KV binding. The decoder mutex protects the
	// shared arena through submission and readback.
	groups := make([]Group, 0, n*len(peers[0].groups))
	for _, c := range peers {
		for _, g := range c.groups {
			g.Scratch = d.decodeBuf
			groups = append(groups, g)
		}
	}
	view := cache{scratch: layout, groups: groups[:len(peers[0].groups)]}
	cmds := d.rowCommands(nil, &view, tokens, 0, peers)
	cmds = d.outputCommands(cmds, &view, 0, uint32(n), true)
	width := d.cfg.VocabSize
	data := make([]float32, n*width)
	if err := d.device.Execute(groups, cmds, layout.logits, data); err != nil {
		return nil, err
	}
	d.stats.Submissions++
	d.stats.Dispatches += uint64(len(cmds))
	d.stats.DownloadBytes += uint64(len(data)) * 4
	d.stats.DecodeBatches++
	d.stats.DecodeRows += uint64(n)
	rows := make([][]float32, n)
	for i, c := range peers {
		c.position++
		rows[i] = data[i*width : (i+1)*width : (i+1)*width]
	}
	return rows, nil
}
