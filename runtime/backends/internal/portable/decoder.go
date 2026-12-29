package portable

import (
	"fmt"
	"math"
	"sync"

	"m31labs.dev/eos/runtime/backend"
)

const (
	opLookup uint32 = iota
	opLinear
	opNorm
	opStoreKV
	opScores
	opAttention
	opAdd
	opSwiGLU
	opSoftcap
	opNormKV
	opFusedAttention
)

const (
	workgroupSize = 64
	maxGridX      = 32768
	prefillChunk  = 16
)

type layer struct {
	weights                    Buffer
	inputNorm, postNorm        uint32
	qNorm, kNorm, invFreq      uint32
	q, k, v, o, gate, up, down matrix
}

type decoder struct {
	mu             sync.Mutex
	device         Device
	fusedAttention bool
	packedPrefill  bool
	cfg            backend.FastDecoderConfig
	embed, head    matrix
	embedWeights   Buffer
	headWeights    Buffer
	finalNorm      uint32
	normWeights    Buffer
	layers         []layer
	layerOrder     []int
	caches         map[*cache]struct{}
	stats          backend.PortableDecoderStats
}

type scratch struct {
	x, norm, q, k, v, attn, residual, gate, up, scores, logits uint32
}

type cache struct {
	owner       *decoder
	batch       int
	position    int
	capacity    int
	groups      []Group
	scratch     scratch
	scratchBuf  Buffer
	storage     []Buffer
	kvBytes     uint64
	scratchSize uint64
}

// New takes ownership of device, including when model loading fails.
func New(device Device, cfg backend.FastDecoderConfig, embed backend.FastDecoderLinearWeight, layers []backend.FastDecoderLayerWeights, norm []float32, head backend.FastDecoderLinearWeight) (backend.PortableDecoder, error) {
	d := &decoder{device: device, cfg: cfg, caches: make(map[*cache]struct{})}
	if fused, ok := device.(FusedAttentionDevice); ok {
		d.fusedAttention = fused.SupportsFusedAttention(cfg.HeadDim)
	}
	if packed, ok := device.(PackedPrefillDevice); ok {
		d.packedPrefill = d.fusedAttention && packed.SupportsPackedPrefill()
	}
	if err := d.load(embed, layers, norm, head); err != nil {
		d.Close()
		return nil, err
	}
	return d, nil
}

func (d *decoder) load(embed backend.FastDecoderLinearWeight, layers []backend.FastDecoderLayerWeights, norm []float32, head backend.FastDecoderLinearWeight) error {
	cfg := d.cfg
	if cfg.HiddenSize <= 0 || cfg.IntermediateSize <= 0 || cfg.VocabSize <= 0 || cfg.HeadDim <= 0 || cfg.HeadDim%2 != 0 ||
		cfg.NumKeyValueHeads <= 0 || cfg.NumAttentionHeads <= 0 || cfg.NumAttentionHeads%cfg.NumKeyValueHeads != 0 ||
		cfg.NumHiddenLayers <= 0 || cfg.NumHiddenLayers != len(layers) || cfg.MaxPositionEmbeddings <= 0 || len(norm) != cfg.HiddenSize ||
		uint64(cfg.NumAttentionHeads) > (math.MaxUint32/4)/uint64(cfg.HeadDim) || cfg.RopeTheta <= 0 || cfg.RMSNormEps <= 0 {
		return fmt.Errorf("invalid portable decoder geometry")
	}
	if cfg.LoopStart < 0 || cfg.LoopEnd < 0 || cfg.LoopEnd > len(layers) || cfg.LoopEnd > 0 && cfg.LoopEnd < cfg.LoopStart || cfg.LoopPasses < 0 {
		return fmt.Errorf("invalid portable decoder loop geometry")
	}
	for i := 0; i < len(layers); i++ {
		if i == cfg.LoopStart && cfg.LoopEnd > i && cfg.LoopPasses > 1 {
			for range cfg.LoopPasses - 1 {
				for j := i; j < cfg.LoopEnd; j++ {
					d.layerOrder = append(d.layerOrder, j)
				}
			}
		}
		d.layerOrder = append(d.layerOrder, i)
	}
	weights := newArena()
	var err error
	d.embed, err = weights.matrix(embed, cfg.VocabSize, cfg.HiddenSize, nil)
	if err != nil {
		return fmt.Errorf("decoder token embeddings: %w", err)
	}
	if d.embedWeights, err = d.upload(weights); err != nil {
		return fmt.Errorf("upload decoder token embeddings: %w", err)
	}
	d.head = d.embed
	if !cfg.TieWordEmbeddings {
		weights := newArena()
		d.head, err = weights.matrix(head, cfg.VocabSize, cfg.HiddenSize, nil)
		if err != nil {
			return fmt.Errorf("decoder LM head: %w", err)
		}
		if d.headWeights, err = d.upload(weights); err != nil {
			return fmt.Errorf("upload decoder LM head: %w", err)
		}
	}
	weights = newArena()
	d.finalNorm = weights.floats(norm)
	if d.normWeights, err = d.upload(weights); err != nil {
		return err
	}

	invFreq := make([]float32, cfg.HeadDim/2)
	for i := range invFreq {
		invFreq[i] = float32(1 / math.Pow(cfg.RopeTheta, float64(2*i)/float64(cfg.HeadDim)))
	}
	for i, w := range layers {
		l, err := d.loadLayer(w, invFreq)
		if err != nil {
			return fmt.Errorf("decoder layer %d: %w", i, err)
		}
		d.layers = append(d.layers, l)
	}
	return nil
}

func (d *decoder) loadLayer(w backend.FastDecoderLayerWeights, invFreq []float32) (layer, error) {
	cfg := d.cfg
	hidden, inter := cfg.HiddenSize, cfg.IntermediateSize
	q, kv := cfg.NumAttentionHeads*cfg.HeadDim, cfg.NumKeyValueHeads*cfg.HeadDim
	if len(w.InputLayernorm) != hidden || len(w.PostAttentionLayernorm) != hidden ||
		len(w.QNorm) != 0 && len(w.QNorm) != cfg.HeadDim || len(w.KNorm) != 0 && len(w.KNorm) != cfg.HeadDim {
		return layer{}, fmt.Errorf("invalid norm weight shape")
	}
	weights := newArena()
	l := layer{inputNorm: weights.floats(w.InputLayernorm), postNorm: weights.floats(w.PostAttentionLayernorm),
		qNorm: weights.floats(w.QNorm), kNorm: weights.floats(w.KNorm), invFreq: weights.floats(invFreq)}
	for _, p := range []struct {
		name       string
		w          backend.FastDecoderLinearWeight
		bias       []float32
		rows, cols int
		dst        *matrix
	}{
		{"q_proj", w.QProj, w.QBias, q, hidden, &l.q},
		{"k_proj", w.KProj, w.KBias, kv, hidden, &l.k},
		{"v_proj", w.VProj, w.VBias, kv, hidden, &l.v},
		{"o_proj", w.OProj, w.OBias, hidden, q, &l.o},
		{"gate_proj", w.GateProj, nil, inter, hidden, &l.gate},
		{"up_proj", w.UpProj, nil, inter, hidden, &l.up},
		{"down_proj", w.DownProj, nil, hidden, inter, &l.down},
	} {
		m, err := weights.matrix(p.w, p.rows, p.cols, p.bias)
		if err != nil {
			return layer{}, fmt.Errorf("%s: %w", p.name, err)
		}
		if (m.format != formatQ4 && m.format != formatQ8) || m.groupSize != 64 || m.cols%64 != 0 {
			d.packedPrefill = false
		}
		*p.dst = m
	}
	var err error
	l.weights, err = d.upload(weights)
	return l, err
}

func (d *decoder) upload(weights arena) (Buffer, error) {
	buffer, err := d.device.Upload(weights)
	if err == nil {
		d.stats.WeightBytes += uint64(len(weights))
	}
	return buffer, err
}

func (d *decoder) NewCache(capacity int) (backend.PortableDecoderCache, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.device == nil {
		return nil, fmt.Errorf("portable decoder is closed")
	}
	maxCapacity := min(d.cfg.MaxPositionEmbeddings, math.MaxInt32)
	if capacity <= 0 || capacity > maxCapacity {
		return nil, fmt.Errorf("portable decoder cache capacity must be within [1,%d], got %d", maxCapacity, capacity)
	}
	c := &cache{owner: d, capacity: capacity}
	cfg := d.cfg
	q, kv := cfg.NumAttentionHeads*cfg.HeadDim, cfg.NumKeyValueHeads*cfg.HeadDim
	uintCapacity := uint64(capacity)
	kvSize := uint64(kv) * uintCapacity * 2 * 4
	var scoreWords uint64
	if !d.fusedAttention {
		scoreWords = uint64(cfg.NumAttentionHeads) * uintCapacity
	}
	// Packed projection stores accumulate directly into x and gate.
	// Keep one logits row. Only the intermediates scale with chunk size.
	c.batch = 1
	if d.packedPrefill {
		c.batch = min(prefillChunk, capacity)
	}
	if kvSize > math.MaxInt32 {
		return nil, fmt.Errorf("portable decoder KV buffer exceeds 2 GiB")
	}
	residual, up := cfg.HiddenSize, cfg.IntermediateSize
	if d.packedPrefill {
		residual, up = 0, 0
	}
	rowWords := 2*uint64(cfg.HiddenSize) + 2*uint64(q) + 2*uint64(kv) + uint64(cfg.IntermediateSize) + uint64(residual) + uint64(up)
	fixedWords := scoreWords + uint64(cfg.VocabSize)
	if 4*(rowWords+fixedWords) > math.MaxInt32 {
		return nil, fmt.Errorf("portable decoder scratch exceeds 2 GiB")
	}
	// Reserve the fixed KV planes before sizing the variable prompt chunk.
	// Otherwise a large scratch allocation can crowd out the last KV layer.
	for i := range d.layerOrder {
		kvBuf, err := d.device.Allocate(int(kvSize))
		if err != nil {
			c.closeLocked()
			return nil, fmt.Errorf("allocate decoder KV layer %d: %w", i, err)
		}
		c.storage = append(c.storage, kvBuf)
		c.kvBytes += kvSize
		d.stats.KVBytes += kvSize
	}
	for {
		n := c.batch
		size := 4 * (uint64(n)*rowWords + fixedWords)
		if size > math.MaxInt32 {
			c.batch /= 2
			continue
		}
		buf, err := d.device.Allocate(int(size))
		if err != nil {
			if n == 1 {
				c.closeLocked()
				return nil, fmt.Errorf("allocate decoder scratch: %w", err)
			}
			c.batch /= 2
			continue
		}
		c.scratchBuf = buf
		c.scratchSize = size
		var offset uint32
		alloc := func(words int) uint32 { start := offset; offset += uint32(words); return start }
		c.scratch = scratch{
			x: alloc(n * cfg.HiddenSize), norm: alloc(n * cfg.HiddenSize), q: alloc(n * q), k: alloc(n * kv), v: alloc(n * kv), attn: alloc(n * q),
			residual: alloc(residual), gate: alloc(n * cfg.IntermediateSize), up: alloc(up),
			scores: alloc(int(scoreWords)), logits: alloc(cfg.VocabSize),
		}
		break
	}
	d.stats.ScratchBytes += c.scratchSize
	c.groups = append(c.groups, Group{d.embedWeights, c.scratchBuf, c.scratchBuf})
	for i, physical := range d.layerOrder {
		c.groups = append(c.groups, Group{d.layers[physical].weights, c.scratchBuf, c.storage[i]})
	}
	head := d.headWeights
	if head == nil {
		head = d.embedWeights
	}
	c.groups = append(c.groups, Group{d.normWeights, c.scratchBuf, c.scratchBuf}, Group{head, c.scratchBuf, c.scratchBuf})
	d.caches[c] = struct{}{}
	return c, nil
}

func (d *decoder) Forward(tokens []int32, storage backend.PortableDecoderCache, logits bool) ([]float32, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	c, ok := storage.(*cache)
	if !ok || c.owner != d || c.scratchBuf == nil || d.device == nil {
		return nil, fmt.Errorf("invalid or closed portable decoder cache")
	}
	if len(tokens) == 0 || len(tokens) > c.capacity-c.position {
		return nil, fmt.Errorf("%d tokens exceed available portable decoder cache capacity %d", len(tokens), c.capacity-c.position)
	}
	for _, token := range tokens {
		if token < 0 || int(token) >= d.cfg.VocabSize {
			return nil, fmt.Errorf("token ID %d out of vocab range [0,%d)", token, d.cfg.VocabSize)
		}
	}
	resultOffset, resultSize := c.scratch.norm, d.cfg.HiddenSize
	if logits {
		resultOffset, resultSize = c.scratch.logits, d.cfg.VocabSize
	}
	result := make([]float32, resultSize)
	var commands []Dispatch
	chunk := prefillChunk
	if d.packedPrefill {
		chunk = c.batch
	}
	for start := 0; start < len(tokens); start += chunk {
		end := min(start+chunk, len(tokens))
		commands = commands[:0]
		last := uint32(0)
		if d.packedPrefill {
			commands = d.chunkCommands(commands, c, tokens[start:end], c.position+start)
			last = uint32((end - start - 1) * d.cfg.HiddenSize)
		} else {
			for i := start; i < end; i++ {
				commands = d.chunkCommands(commands, c, tokens[i:i+1], c.position+i)
			}
		}
		var out []float32
		if end == len(tokens) {
			commands = d.outputCommands(commands, c, last, logits)
			out = result
		}
		if err := d.device.Execute(c.groups, commands, resultOffset, out); err != nil {
			return nil, err
		}
		d.stats.Submissions++
		d.stats.Dispatches += uint64(len(commands))
		d.stats.DownloadBytes += uint64(len(out)) * 4
	}
	// A failed submission leaves positions beyond the current prefix unused.
	// A retry overwrites those positions before they can be attended to.
	c.position += len(tokens)
	return result, nil
}

func (d *decoder) Stats() backend.PortableDecoderStats {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.stats
}

func (d *decoder) Close() {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.device == nil {
		return
	}
	for c := range d.caches {
		c.closeLocked()
	}
	for _, l := range d.layers {
		l.weights.Close()
	}
	for _, b := range []Buffer{d.embedWeights, d.headWeights, d.normWeights} {
		if b != nil {
			b.Close()
		}
	}
	d.device.Close()
	d.device = nil
	d.stats.WeightBytes = 0
}

func (c *cache) Reset() {
	c.owner.mu.Lock()
	defer c.owner.mu.Unlock()
	c.position = 0
}

func (c *cache) StorageBytes() uint64 {
	c.owner.mu.Lock()
	defer c.owner.mu.Unlock()
	return c.kvBytes
}

func (c *cache) Close() {
	c.owner.mu.Lock()
	defer c.owner.mu.Unlock()
	c.closeLocked()
}

func (c *cache) closeLocked() {
	for _, buf := range c.storage {
		buf.Close()
	}
	if c.scratchBuf != nil {
		c.scratchBuf.Close()
	}
	c.owner.stats.KVBytes -= c.kvBytes
	c.owner.stats.ScratchBytes -= c.scratchSize
	c.kvBytes, c.scratchSize = 0, 0
	c.scratchBuf, c.storage, c.groups = nil, nil, nil
	delete(c.owner.caches, c)
}
