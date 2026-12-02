package eosruntime

import (
	"fmt"
	"math"
	"strings"

	"m31labs.dev/turboquant"
)

// KVCacheMode selects how per-layer key/value tensors are stored in DecoderKVCache.
type KVCacheMode string

const (
	KVCacheModeDense      KVCacheMode = "dense"
	KVCacheModeTurboQuant KVCacheMode = "turboquant"
)

const defaultDecoderKVCacheSeed int64 = 0x454f535f4b5643

// DecoderKVCacheConfig configures a per-layer appendable KV cache.
type DecoderKVCacheConfig struct {
	NumLayers      int
	NumKVHeads     int
	HeadDim        int
	MaxSeqLen      int
	Mode           KVCacheMode
	TurboQuantBits int // 4 or 8 when Mode == KVCacheModeTurboQuant (default 4)
	Seed           int64
	LayerWindows   []int // Optional per-layer sliding window sizes (0 = global attention)
}

// Validate checks that the KV cache configuration is consistent.
func (c DecoderKVCacheConfig) Validate() error {
	if c.NumLayers <= 0 {
		return fmt.Errorf("kv cache num_layers must be > 0, got %d", c.NumLayers)
	}
	if c.NumKVHeads <= 0 {
		return fmt.Errorf("kv cache num_kv_heads must be > 0, got %d", c.NumKVHeads)
	}
	if c.HeadDim <= 0 {
		return fmt.Errorf("kv cache head_dim must be > 0, got %d", c.HeadDim)
	}
	if c.MaxSeqLen < 0 {
		return fmt.Errorf("kv cache max_seq_len must be >= 0, got %d", c.MaxSeqLen)
	}
	if len(c.LayerWindows) > 0 && len(c.LayerWindows) != c.NumLayers {
		return fmt.Errorf("kv cache layer_windows len = %d, want %d", len(c.LayerWindows), c.NumLayers)
	}
	for l, w := range c.LayerWindows {
		if w < 0 {
			return fmt.Errorf("kv cache layer_windows[%d] must be >= 0, got %d", l, w)
		}
	}
	mode := c.Mode
	if mode == "" {
		mode = KVCacheModeDense
	}
	switch mode {
	case KVCacheModeDense:
	case KVCacheModeTurboQuant:
		if c.HeadDim < 2 {
			return fmt.Errorf("turboquant kv cache requires head_dim >= 2, got %d", c.HeadDim)
		}
		bits := c.TurboQuantBits
		if bits == 0 {
			bits = 4
		}
		if bits != 4 && bits != 8 {
			return fmt.Errorf("turboquant kv cache bits must be 4 or 8, got %d", bits)
		}
	default:
		return fmt.Errorf("unsupported kv cache mode %q", mode)
	}
	return nil
}

// DecoderKVCache stores per-layer K and V tensors indexed by [seqPos, kvHead, headDim]
// in either dense float32 or TurboQuant compressed format.
type DecoderKVCache struct {
	numLayers    int
	numKVHeads   int
	headDim      int
	maxSeqLen    int
	mode         KVCacheMode
	tqBits       int
	seed         int64
	layerWindows []int
	seqLens      []int

	// Dense storage: [layer][seqPos * numKVHeads * headDim + kvHead * headDim + d]
	denseKeys   [][]float32
	denseValues [][]float32

	// TurboQuant storage: [layer][kvHead]*turboquant.KVCachePage (global layers)
	tqPages [][]*turboquant.KVCachePage
	// TurboQuant sliding-window ring storage: [layer][kvHead]*tqWindowRing (SWA layers)
	tqRings [][]*tqWindowRing

	// Optional GPU KV cache state attached when running on CUDA.
	cudaKV *cudaKVCacheState

	// Reusable scratch buffers for single-threaded DecodeStep/Prefill attention.
	scoresScratch  []float32
	indicesScratch []uint32
	scaledQScratch []float32
	tmpValScratch  []float32
}

type tqWindowRing struct {
	keyQ       *turboquant.IPQuantizer
	valQ       *turboquant.Quantizer
	window     int
	keyMSELen  int
	keySignLen int
	valLen     int
	keys       []turboquant.IPQuantized
	vals       [][]byte
	valNorms   []float32
}

func newTQWindowRing(headDim, bits, window int, seed int64) *tqWindowRing {
	keyQ := turboquant.NewIPHadamardWithSeed(headDim, bits, seed)
	valQ := turboquant.NewHadamardWithSeed(headDim, bits, seed^0x6b765f76616c7565)
	keyMSEBytes, keySignBytes := turboquant.IPQuantizedSizes(headDim, bits)
	valBytes := turboquant.PackedSize(headDim, bits)
	keys := make([]turboquant.IPQuantized, window)
	vals := make([][]byte, window)
	for i := 0; i < window; i++ {
		keys[i] = turboquant.IPQuantized{
			MSE:   make([]byte, keyMSEBytes),
			Signs: make([]byte, keySignBytes),
		}
		vals[i] = make([]byte, valBytes)
	}
	return &tqWindowRing{
		keyQ:       keyQ,
		valQ:       valQ,
		window:     window,
		keyMSELen:  keyMSEBytes,
		keySignLen: keySignBytes,
		valLen:     valBytes,
		keys:       keys,
		vals:       vals,
		valNorms:   make([]float32, window),
	}
}

// NewDecoderKVCache creates a per-layer KV cache with the given configuration.
func NewDecoderKVCache(cfg DecoderKVCacheConfig) (*DecoderKVCache, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	mode := cfg.Mode
	if mode == "" {
		mode = KVCacheModeDense
	}
	bits := cfg.TurboQuantBits
	if mode == KVCacheModeTurboQuant && bits == 0 {
		bits = 4
	}
	seed := cfg.Seed
	if seed == 0 {
		seed = defaultDecoderKVCacheSeed
	}

	var layerWindows []int
	if len(cfg.LayerWindows) > 0 {
		layerWindows = append([]int(nil), cfg.LayerWindows...)
	}

	c := &DecoderKVCache{
		numLayers:      cfg.NumLayers,
		numKVHeads:     cfg.NumKVHeads,
		headDim:        cfg.HeadDim,
		maxSeqLen:      cfg.MaxSeqLen,
		mode:           mode,
		tqBits:         bits,
		seed:           seed,
		layerWindows:   layerWindows,
		seqLens:        make([]int, cfg.NumLayers),
		scaledQScratch: make([]float32, cfg.HeadDim),
		tmpValScratch:  make([]float32, cfg.HeadDim),
	}

	stride := cfg.NumKVHeads * cfg.HeadDim
	initCap := cfg.MaxSeqLen
	if initCap <= 0 || initCap > 1024 {
		initCap = 64
	}

	switch mode {
	case KVCacheModeDense:
		c.denseKeys = make([][]float32, cfg.NumLayers)
		c.denseValues = make([][]float32, cfg.NumLayers)
		for l := 0; l < cfg.NumLayers; l++ {
			c.denseKeys[l] = make([]float32, 0, initCap*stride)
			c.denseValues[l] = make([]float32, 0, initCap*stride)
		}
	case KVCacheModeTurboQuant:
		c.tqPages = make([][]*turboquant.KVCachePage, cfg.NumLayers)
		c.tqRings = make([][]*tqWindowRing, cfg.NumLayers)
		for l := 0; l < cfg.NumLayers; l++ {
			win := 0
			if len(c.layerWindows) == cfg.NumLayers {
				win = c.layerWindows[l]
			}
			if win > 0 {
				c.tqRings[l] = make([]*tqWindowRing, cfg.NumKVHeads)
				for h := 0; h < cfg.NumKVHeads; h++ {
					headSeed := seed ^ int64(uint64(l+1)*0x9e3779b97f4a7c15) ^ int64(uint64(h+1)*0xbf58476d1ce4e5b9)
					c.tqRings[l][h] = newTQWindowRing(cfg.HeadDim, bits, win, headSeed)
				}
			} else {
				c.tqPages[l] = make([]*turboquant.KVCachePage, cfg.NumKVHeads)
				for h := 0; h < cfg.NumKVHeads; h++ {
					headSeed := seed ^ int64(uint64(l+1)*0x9e3779b97f4a7c15) ^ int64(uint64(h+1)*0xbf58476d1ce4e5b9)
					c.tqPages[l][h] = turboquant.NewKVCachePageWithSeed(
						cfg.HeadDim, bits,
						cfg.HeadDim, bits,
						initCap,
						headSeed,
					)
				}
			}
		}
	}
	return c, nil
}

// ParseKVCacheMode normalizes a CLI or config KV cache mode string.
func ParseKVCacheMode(raw string) (KVCacheMode, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", "dense", "f32":
		return KVCacheModeDense, nil
	case "turboquant", "tq":
		return KVCacheModeTurboQuant, nil
	default:
		return "", fmt.Errorf("unsupported kv cache mode %q (want dense or turboquant)", raw)
	}
}

func (c *DecoderKVCache) Mode() KVCacheMode  { return c.mode }
func (c *DecoderKVCache) TurboQuantBits() int { return c.tqBits }
func (c *DecoderKVCache) NumLayers() int      { return c.numLayers }
func (c *DecoderKVCache) NumKVHeads() int     { return c.numKVHeads }
func (c *DecoderKVCache) HeadDim() int        { return c.headDim }
func (c *DecoderKVCache) MaxSeqLen() int      { return c.maxSeqLen }

// SeqLen returns the number of cached sequence positions for the given layer.
func (c *DecoderKVCache) SeqLen(layer int) int {
	if c == nil || layer < 0 || layer >= c.numLayers {
		return 0
	}
	return c.seqLens[layer]
}

// Reset clears all cached positions across all layers while retaining backing capacity.
func (c *DecoderKVCache) Reset() {
	if c == nil {
		return
	}
	c.resetCUDA()
	for l := 0; l < c.numLayers; l++ {
		c.seqLens[l] = 0
		if c.mode == KVCacheModeDense {
			c.denseKeys[l] = c.denseKeys[l][:0]
			c.denseValues[l] = c.denseValues[l][:0]
		} else if c.mode == KVCacheModeTurboQuant {
			if len(c.tqPages) > l && c.tqPages[l] != nil {
				for h := 0; h < c.numKVHeads; h++ {
					c.tqPages[l][h].Reset()
				}
			}
		}
	}
}

// Close releases any GPU KV cache resources attached to this cache.
func (c *DecoderKVCache) Close() {
	if c == nil {
		return
	}
	c.closeCUDA()
}

// Append stores one sequence position of K and V for the given layer.
// k and v must be flattened as [numKVHeads * headDim].
func (c *DecoderKVCache) Append(layer int, k, v []float32) error {
	if c == nil {
		return fmt.Errorf("nil decoder KV cache")
	}
	if layer < 0 || layer >= c.numLayers {
		return fmt.Errorf("kv cache layer %d out of range [0, %d)", layer, c.numLayers)
	}
	wantLen := c.numKVHeads * c.headDim
	if len(k) != wantLen {
		return fmt.Errorf("kv cache Append layer %d: k len = %d, want %d", layer, len(k), wantLen)
	}
	if len(v) != wantLen {
		return fmt.Errorf("kv cache Append layer %d: v len = %d, want %d", layer, len(v), wantLen)
	}
	if c.maxSeqLen > 0 && c.seqLens[layer] >= c.maxSeqLen {
		return fmt.Errorf("kv cache layer %d exceeded max_seq_len %d", layer, c.maxSeqLen)
	}

	switch c.mode {
	case KVCacheModeDense:
		c.denseKeys[layer] = append(c.denseKeys[layer], k...)
		c.denseValues[layer] = append(c.denseValues[layer], v...)
	case KVCacheModeTurboQuant:
		if len(c.tqRings) > layer && c.tqRings[layer] != nil {
			pos := c.seqLens[layer]
			for h := 0; h < c.numKVHeads; h++ {
				base := h * c.headDim
				ring := c.tqRings[layer][h]
				slot := pos % ring.window
				ring.keyQ.QuantizeTo(&ring.keys[slot], k[base:base+c.headDim])
				ring.valNorms[slot] = ring.valQ.QuantizeTo(ring.vals[slot], v[base:base+c.headDim])
			}
		} else {
			for h := 0; h < c.numKVHeads; h++ {
				base := h * c.headDim
				c.tqPages[layer][h].Append(k[base:base+c.headDim], v[base:base+c.headDim])
			}
		}
	}
	c.seqLens[layer]++
	return nil
}

// ReadLayer returns copies of the stored K and V tensors for a layer in dense mode
// with layout [seqLen, numKVHeads, headDim].
func (c *DecoderKVCache) ReadLayer(layer int) (keys []float32, values []float32, seqLen int, err error) {
	if c == nil {
		return nil, nil, 0, fmt.Errorf("nil decoder KV cache")
	}
	if layer < 0 || layer >= c.numLayers {
		return nil, nil, 0, fmt.Errorf("kv cache layer %d out of range [0, %d)", layer, c.numLayers)
	}
	if c.mode != KVCacheModeDense {
		return nil, nil, 0, fmt.Errorf("ReadLayer is only supported in dense kv cache mode (current mode: %s)", c.mode)
	}
	n := c.seqLens[layer]
	kCopy := append([]float32(nil), c.denseKeys[layer]...)
	vCopy := append([]float32(nil), c.denseValues[layer]...)
	return kCopy, vCopy, n, nil
}

// Attend computes scaled dot-product attention (scale = 1/sqrt(headDim)) over
// all cached positions in (layer, kvHead) for query vector qVec [headDim].
func (c *DecoderKVCache) Attend(layer, kvHead int, qVec []float32) ([]float32, error) {
	scale := float32(1.0 / math.Sqrt(float64(c.headDim)))
	return c.AttendWithScale(layer, kvHead, qVec, scale)
}

// AttendWithScale computes scaled dot-product attention with an explicit scale factor.
func (c *DecoderKVCache) AttendWithScale(layer, kvHead int, qVec []float32, scale float32) ([]float32, error) {
	out := make([]float32, c.headDim)
	if err := c.AttendInto(out, layer, kvHead, qVec, scale); err != nil {
		return nil, err
	}
	return out, nil
}

// AttendInto writes scaled dot-product attention output for (layer, kvHead) into dst [headDim].
func (c *DecoderKVCache) AttendInto(dst []float32, layer, kvHead int, qVec []float32, scale float32) error {
	return c.AttendIntoWindow(dst, layer, kvHead, qVec, scale, 0)
}

// AttendIntoWindow writes scaled dot-product attention output for (layer, kvHead) into dst [headDim],
// attending only over the most recent `window` cached positions (or all positions if window <= 0).
func (c *DecoderKVCache) AttendIntoWindow(dst []float32, layer, kvHead int, qVec []float32, scale float32, window int) error {
	if c == nil {
		return fmt.Errorf("nil decoder KV cache")
	}
	if layer < 0 || layer >= c.numLayers {
		return fmt.Errorf("kv cache layer %d out of range [0, %d)", layer, c.numLayers)
	}
	if kvHead < 0 || kvHead >= c.numKVHeads {
		return fmt.Errorf("kv cache kvHead %d out of range [0, %d)", kvHead, c.numKVHeads)
	}
	if len(qVec) != c.headDim {
		return fmt.Errorf("kv cache Attend: qVec len = %d, want %d", len(qVec), c.headDim)
	}
	if len(dst) != c.headDim {
		return fmt.Errorf("kv cache Attend: dst len = %d, want %d", len(dst), c.headDim)
	}

	seqLen := c.seqLens[layer]
	for i := range dst {
		dst[i] = 0
	}
	if seqLen == 0 {
		return nil
	}

	startPos := 0
	if window > 0 && seqLen > window {
		startPos = seqLen - window
	}
	attendLen := seqLen - startPos
	if cap(c.scoresScratch) < attendLen {
		c.scoresScratch = make([]float32, attendLen)
	}
	scores := c.scoresScratch[:attendLen]

	switch c.mode {
	case KVCacheModeDense:
		stride := c.numKVHeads * c.headDim
		headOffset := kvHead * c.headDim
		keys := c.denseKeys[layer]
		values := c.denseValues[layer]

		maxScore := float32(math.Inf(-1))
		for t := startPos; t < seqLen; t++ {
			kBase := t*stride + headOffset
			kVec := keys[kBase : kBase+c.headDim]
			var dot float32
			for d := 0; d < c.headDim; d++ {
				dot += qVec[d] * kVec[d]
			}
			s := dot * scale
			scores[t-startPos] = s
			if s > maxScore {
				maxScore = s
			}
		}

		var sumExp float64
		for i := 0; i < attendLen; i++ {
			w := float32(math.Exp(float64(scores[i] - maxScore)))
			scores[i] = w
			sumExp += float64(w)
		}
		invSum := float32(1.0 / sumExp)
		for t := startPos; t < seqLen; t++ {
			w := scores[t-startPos] * invSum
			vBase := t*stride + headOffset
			vVec := values[vBase : vBase+c.headDim]
			for d := 0; d < c.headDim; d++ {
				dst[d] += w * vVec[d]
			}
		}
		return nil

	case KVCacheModeTurboQuant:
		for d := 0; d < c.headDim; d++ {
			c.scaledQScratch[d] = qVec[d] * scale
		}
		if len(c.tqRings) > layer && c.tqRings[layer] != nil {
			ring := c.tqRings[layer][kvHead]
			if window > 0 && seqLen > ring.window && window != ring.window {
				return fmt.Errorf("kv cache AttendIntoWindow: layer %d configured with ring window %d, got %d", layer, ring.window, window)
			}
			ringStart := startPos
			if seqLen-ringStart > ring.window {
				ringStart = seqLen - ring.window
			}
			ringLen := seqLen - ringStart
			if cap(c.scoresScratch) < ringLen {
				c.scoresScratch = make([]float32, ringLen)
			}
			rScores := c.scoresScratch[:ringLen]
			pq := ring.keyQ.PrepareQuery(c.scaledQScratch)
			maxScore := float32(math.Inf(-1))
			for t := ringStart; t < seqLen; t++ {
				slot := t % ring.window
				s := ring.keyQ.InnerProductPreparedTrusted(ring.keys[slot], pq)
				rScores[t-ringStart] = s
				if s > maxScore {
					maxScore = s
				}
			}
			var sumExp float64
			for i := 0; i < ringLen; i++ {
				w := float32(math.Exp(float64(rScores[i] - maxScore)))
				rScores[i] = w
				sumExp += float64(w)
			}
			invSum := float32(1.0 / sumExp)
			for t := ringStart; t < seqLen; t++ {
				slot := t % ring.window
				ring.valQ.DequantizeTo(c.tmpValScratch, ring.vals[slot])
				w := rScores[t-ringStart] * invSum * ring.valNorms[slot]
				for d := 0; d < c.headDim; d++ {
					dst[d] += w * c.tmpValScratch[d]
				}
			}
			return nil
		}
		if window > 0 && seqLen > window {
			return fmt.Errorf("sliding window attention on turboquant kv cache requires LayerWindows configured")
		}
		if cap(c.indicesScratch) < seqLen {
			c.indicesScratch = make([]uint32, seqLen)
		}
		indices := c.indicesScratch[:seqLen]
		page := c.tqPages[layer][kvHead]
		pq := page.PrepareQuery(c.scaledQScratch)
		page.AttentionOutputPreparedInto(dst, indices, scores, pq)
		return nil

	default:
		return fmt.Errorf("unsupported kv cache mode %q", c.mode)
	}
}

// LiveBytes returns the active payload bytes used by populated KV entries.
func (c *DecoderKVCache) LiveBytes() uint64 {
	if c == nil {
		return 0
	}
	var total uint64
	switch c.mode {
	case KVCacheModeDense:
		if c.cudaKV != nil {
			return c.DenseEquivalentBytes()
		}
		for l := 0; l < c.numLayers; l++ {
			total += uint64(len(c.denseKeys[l])+len(c.denseValues[l])) * 4
		}
	case KVCacheModeTurboQuant:
		if c.cudaKV != nil {
			keyMSELen, keySignLen := turboquant.IPQuantizedSizes(c.headDim, c.tqBits)
			valLen := turboquant.PackedSize(c.headDim, c.tqBits)
			perEntry := uint64(keyMSELen + keySignLen + valLen + 12)
			for l := 0; l < c.numLayers; l++ {
				n := c.seqLens[l]
				if len(c.layerWindows) > l && c.layerWindows[l] > 0 && n > c.layerWindows[l] {
					n = c.layerWindows[l]
				}
				total += uint64(c.numKVHeads) * uint64(n) * perEntry
			}
			return total
		}
		for l := 0; l < c.numLayers; l++ {
			if len(c.tqRings) > l && c.tqRings[l] != nil {
				for h := 0; h < c.numKVHeads; h++ {
					ring := c.tqRings[l][h]
					n := min(c.seqLens[l], ring.window)
					perEntry := uint64(ring.keyMSELen + ring.keySignLen + ring.valLen + 12)
					total += uint64(n) * perEntry
				}
			} else if len(c.tqPages) > l && c.tqPages[l] != nil {
				for h := 0; h < c.numKVHeads; h++ {
					total += c.tqPages[l][h].LiveBytes()
				}
			}
		}
	}
	return total
}

// StorageBytes returns the currently allocated storage bytes across all layers.
func (c *DecoderKVCache) StorageBytes() uint64 {
	if c == nil {
		return 0
	}
	var total uint64
	switch c.mode {
	case KVCacheModeDense:
		if c.cudaKV != nil {
			return c.cudaStorageBytes()
		}
		for l := 0; l < c.numLayers; l++ {
			total += uint64(cap(c.denseKeys[l])+cap(c.denseValues[l])) * 4
		}
	case KVCacheModeTurboQuant:
		if c.cudaKV != nil {
			return c.cudaStorageBytes()
		}
		for l := 0; l < c.numLayers; l++ {
			if len(c.tqRings) > l && c.tqRings[l] != nil {
				for h := 0; h < c.numKVHeads; h++ {
					ring := c.tqRings[l][h]
					perEntry := uint64(ring.keyMSELen + ring.keySignLen + ring.valLen + 12)
					total += uint64(ring.window) * perEntry
				}
			} else if len(c.tqPages) > l && c.tqPages[l] != nil {
				for h := 0; h < c.numKVHeads; h++ {
					total += c.tqPages[l][h].StorageBytes()
				}
			}
		}
	}
	return total
}

// DenseEquivalentBytes returns the float32 uncompressed size of the populated entries.
func (c *DecoderKVCache) DenseEquivalentBytes() uint64 {
	if c == nil {
		return 0
	}
	var total uint64
	bytesPerToken := uint64(c.numKVHeads * c.headDim * 2 * 4)
	for l := 0; l < c.numLayers; l++ {
		total += uint64(c.seqLens[l]) * bytesPerToken
	}
	return total
}

// CompressionRatio returns DenseEquivalentBytes / LiveBytes (1.0 when dense or empty).
func (c *DecoderKVCache) CompressionRatio() float64 {
	live := c.LiveBytes()
	if live == 0 {
		return 1.0
	}
	return float64(c.DenseEquivalentBytes()) / float64(live)
}
