package qwen3tts

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"unsafe"
)

type mimiConv1d struct {
	OutCh   int
	InCh    int
	Kernel  int
	Stride  int
	PadMode string // "constant" or "replicate"
	Weight  []float32
	Bias    []float32
}

type mimiResBlock struct {
	Conv1 mimiConv1d
	Conv2 mimiConv1d
}

type mimiEncoderStage struct {
	Res  mimiResBlock
	Down mimiConv1d
}

type mimiTransformerLayer struct {
	InNormW    []float32
	InNormB    []float32
	QProj      []float32 // [qDim, H]
	KProj      []float32 // [kvDim, H]
	VProj      []float32 // [kvDim, H]
	OProj      []float32 // [H, qDim]
	AttnScale  []float32 // [H]
	PostNormW  []float32
	PostNormB  []float32
	FC1        []float32 // [Inter, H]
	FC2        []float32 // [H, Inter]
	MLPScale   []float32 // [H]
}

type mimiCodebook struct {
	Size  int
	Dim   int
	Embed []float32 // [Size, Dim] pre-normalized embed_sum / max(cluster_usage, 1e-5)
}

// MimiEncoderAccelerator is an optional backend hook (e.g. CUDA/Metal) for
// accelerating Mimi 12Hz voice-clone encoding. Implementations return flattened
// [frames, ValidQuantizers] RVQ codes and the frame count.
type MimiEncoderAccelerator interface {
	EncodeMimi24k(audio24k []float32, enc *Codec12HzEncoderWeights) (codes []int32, frames int, err error)
}

type mimiCacheEntry struct {
	codes    []int32
	frames   int
	lastUsed uint64
}

type mimiCodeCache struct {
	mu      sync.Mutex
	clock   uint64
	maxSize int
	entries map[string]mimiCacheEntry
}

var defaultMimiCodeCache = &mimiCodeCache{
	maxSize: 128,
	entries: make(map[string]mimiCacheEntry),
}

func (c *mimiCodeCache) get(key string) ([]int32, int, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	e, ok := c.entries[key]
	if !ok {
		return nil, 0, false
	}
	c.clock++
	e.lastUsed = c.clock
	c.entries[key] = e
	out := make([]int32, len(e.codes))
	copy(out, e.codes)
	return out, e.frames, true
}

func (c *mimiCodeCache) put(key string, codes []int32, frames int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.entries == nil {
		c.entries = make(map[string]mimiCacheEntry)
	}
	if c.maxSize <= 0 {
		c.maxSize = 128
	}
	if _, exists := c.entries[key]; !exists && len(c.entries) >= c.maxSize {
		var oldestKey string
		oldestTick := uint64(math.MaxUint64)
		for k, v := range c.entries {
			if v.lastUsed < oldestTick {
				oldestTick = v.lastUsed
				oldestKey = k
			}
		}
		delete(c.entries, oldestKey)
	}
	c.clock++
	cp := make([]int32, len(codes))
	copy(cp, codes)
	c.entries[key] = mimiCacheEntry{codes: cp, frames: frames, lastUsed: c.clock}
}

func (c *mimiCodeCache) clear() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.entries = make(map[string]mimiCacheEntry)
	c.clock = 0
}

// Codec12HzEncoderWeights holds the Mimi-based 12Hz speech_tokenizer encoder weights
// used for native full-ICL voice cloning.
type Codec12HzEncoderWeights struct {
	Cfg             SpeechTokenizerEncoderConfig
	DownsampleRate  int
	ValidQuantizers int
	Initial         mimiConv1d
	Stages          []mimiEncoderStage
	FinalConv       mimiConv1d
	Layers          []mimiTransformerLayer
	Downsample      mimiConv1d
	SemInputProj    mimiConv1d
	SemCodebooks    []mimiCodebook
	AcInputProj     mimiConv1d
	AcCodebooks     []mimiCodebook

	// Optional acceleration hook and cache configuration.
	Accelerator MimiEncoderAccelerator
	CacheDir    string
	DisableCache bool
}

// ResetMimiCodeCache clears the in-memory content-addressed Mimi reference code cache.
func ResetMimiCodeCache() {
	defaultMimiCodeCache.clear()
}

func (enc *Codec12HzEncoderWeights) cacheKey(audio24k []float32) string {
	h := sha256.New()
	_, _ = h.Write([]byte("eos-mimi12hz-v1\x00"))
	var hdr [16]byte
	writeI64 := func(v int) {
		binary.LittleEndian.PutUint64(hdr[:8], uint64(v))
		_, _ = h.Write(hdr[:8])
	}
	writeI64(enc.DownsampleRate)
	writeI64(enc.ValidQuantizers)
	writeI64(enc.Cfg.HiddenSize)
	writeI64(enc.Cfg.IntermediateSize)
	writeI64(enc.Cfg.NumHiddenLayers)
	writeI64(enc.Cfg.NumAttentionHeads)
	writeI64(enc.Cfg.NumKeyValueHeads)
	writeI64(enc.Cfg.HeadDim)
	writeI64(enc.Cfg.SlidingWindow)
	writeI64(len(enc.SemCodebooks))
	for i := range enc.SemCodebooks {
		writeI64(enc.SemCodebooks[i].Size)
		writeI64(enc.SemCodebooks[i].Dim)
	}
	writeI64(len(enc.AcCodebooks))
	for i := range enc.AcCodebooks {
		writeI64(enc.AcCodebooks[i].Size)
		writeI64(enc.AcCodebooks[i].Dim)
	}
	// Hash raw IEEE-754 float32 PCM samples + length.
	writeI64(len(audio24k))
	if len(audio24k) > 0 {
		raw := unsafe.Slice((*byte)(unsafe.Pointer(&audio24k[0])), len(audio24k)*4)
		_, _ = h.Write(raw)
	}
	var sum [sha256.Size]byte
	h.Sum(sum[:0])
	return hex.EncodeToString(sum[:])
}

func (enc *Codec12HzEncoderWeights) resolvedCacheDir() string {
	if enc.CacheDir != "" {
		return enc.CacheDir
	}
	return os.Getenv("EOS_Q3T_MIMI_CACHE_DIR")
}

func loadMimiDiskCache(dir, key string) ([]int32, int, bool) {
	if dir == "" {
		return nil, 0, false
	}
	path := filepath.Join(dir, key+".mimic")
	data, err := os.ReadFile(path)
	if err != nil || len(data) < 16 {
		return nil, 0, false
	}
	if string(data[:4]) != "MIMI" || binary.LittleEndian.Uint32(data[4:8]) != 1 {
		return nil, 0, false
	}
	frames := int(int32(binary.LittleEndian.Uint32(data[8:12])))
	n := int(int32(binary.LittleEndian.Uint32(data[12:16])))
	if frames < 0 || n < 0 || len(data) != 16+n*4 {
		return nil, 0, false
	}
	codes := make([]int32, n)
	for i := 0; i < n; i++ {
		codes[i] = int32(binary.LittleEndian.Uint32(data[16+i*4 : 20+i*4]))
	}
	return codes, frames, true
}

func saveMimiDiskCache(dir, key string, codes []int32, frames int) {
	if dir == "" {
		return
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return
	}
	buf := make([]byte, 16+len(codes)*4)
	copy(buf[:4], "MIMI")
	binary.LittleEndian.PutUint32(buf[4:8], 1)
	binary.LittleEndian.PutUint32(buf[8:12], uint32(int32(frames)))
	binary.LittleEndian.PutUint32(buf[12:16], uint32(int32(len(codes))))
	for i, v := range codes {
		binary.LittleEndian.PutUint32(buf[16+i*4:20+i*4], uint32(v))
	}
	dst := filepath.Join(dir, key+".mimic")
	tmp, err := os.CreateTemp(dir, key+".tmp.*")
	if err != nil {
		return
	}
	tmpName := tmp.Name()
	if _, err := tmp.Write(buf); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return
	}
	if err := os.Rename(tmpName, dst); err != nil {
		_ = os.Remove(tmpName)
	}
}

func loadMimiConv1d(store *safetensorsStore, prefix string, stride int, padMode string) (mimiConv1d, error) {
	t, err := store.tensorRaw(prefix + ".weight")
	if err != nil {
		return mimiConv1d{}, err
	}
	if len(t.Shape) != 3 {
		return mimiConv1d{}, fmt.Errorf("mimi conv1d %q expected 3D shape, got %v", prefix+".weight", t.Shape)
	}
	w, err := decodeTensorToF32With(t, false)
	if err != nil {
		return mimiConv1d{}, err
	}
	bias, _, err := loadTensorOptionalF32(store, prefix+".bias")
	if err != nil {
		return mimiConv1d{}, err
	}
	if stride <= 0 {
		stride = 1
	}
	if padMode == "" {
		padMode = "constant"
	}
	return mimiConv1d{
		OutCh:   int(t.Shape[0]),
		InCh:    int(t.Shape[1]),
		Kernel:  int(t.Shape[2]),
		Stride:  stride,
		PadMode: padMode,
		Weight:  w,
		Bias:    bias,
	}, nil
}

func loadMimiCodebook(store *safetensorsStore, prefix string) (mimiCodebook, error) {
	t, err := store.tensorRaw(prefix + ".codebook.embed_sum")
	if err != nil {
		return mimiCodebook{}, err
	}
	if len(t.Shape) != 2 {
		return mimiCodebook{}, fmt.Errorf("codebook %q expected 2D shape, got %v", prefix, t.Shape)
	}
	size, dim := int(t.Shape[0]), int(t.Shape[1])
	embedSum, err := decodeTensorToF32With(t, false)
	if err != nil {
		return mimiCodebook{}, err
	}
	usage, err := loadTensorF32(store, prefix+".codebook.cluster_usage")
	if err != nil {
		return mimiCodebook{}, err
	}
	if len(usage) != size {
		return mimiCodebook{}, fmt.Errorf("codebook %q usage len %d != %d", prefix, len(usage), size)
	}
	embed := make([]float32, size*dim)
	const eps = 1e-5
	for i := 0; i < size; i++ {
		u := usage[i]
		if u < eps {
			u = eps
		}
		inv := float32(1.0 / float64(u))
		row := embed[i*dim : (i+1)*dim]
		src := embedSum[i*dim : (i+1)*dim]
		for d := 0; d < dim; d++ {
			row[d] = src[d] * inv
		}
	}
	return mimiCodebook{Size: size, Dim: dim, Embed: embed}, nil
}

func loadCodec12HzEncoderWeights(store *safetensorsStore, st SpeechTokenizerConfig) (*Codec12HzEncoderWeights, error) {
	ec := st.EncoderConfig
	validQ := st.EncoderValidNumCode
	if validQ <= 0 {
		validQ = 16
	}
	padMode := ec.PadMode
	if padMode == "" {
		padMode = "constant"
	}

	initConv, err := loadMimiConv1d(store, "encoder.encoder.layers.0.conv", 1, padMode)
	if err != nil {
		return nil, fmt.Errorf("load codec encoder initial conv: %w", err)
	}

	// MimiEncoder iterates reversed(upsampling_ratios): [4, 5, 6, 8].
	nStages := len(ec.UpsamplingRatios)
	stages := make([]mimiEncoderStage, nStages)
	layerIdx := 1
	for i := 0; i < nStages; i++ {
		ratio := ec.UpsamplingRatios[nStages-1-i]
		c1, err := loadMimiConv1d(store, fmt.Sprintf("encoder.encoder.layers.%d.block.1.conv", layerIdx), 1, padMode)
		if err != nil {
			return nil, fmt.Errorf("load codec encoder stage %d res conv1: %w", i, err)
		}
		c2, err := loadMimiConv1d(store, fmt.Sprintf("encoder.encoder.layers.%d.block.3.conv", layerIdx), 1, padMode)
		if err != nil {
			return nil, fmt.Errorf("load codec encoder stage %d res conv2: %w", i, err)
		}
		layerIdx += 2 // skip ELU
		down, err := loadMimiConv1d(store, fmt.Sprintf("encoder.encoder.layers.%d.conv", layerIdx), ratio, padMode)
		if err != nil {
			return nil, fmt.Errorf("load codec encoder stage %d down conv: %w", i, err)
		}
		layerIdx++
		stages[i] = mimiEncoderStage{
			Res:  mimiResBlock{Conv1: c1, Conv2: c2},
			Down: down,
		}
	}
	layerIdx++ // skip ELU before final conv
	finalConv, err := loadMimiConv1d(store, fmt.Sprintf("encoder.encoder.layers.%d.conv", layerIdx), 1, padMode)
	if err != nil {
		return nil, fmt.Errorf("load codec encoder final conv (layer %d): %w", layerIdx, err)
	}

	// 8-layer Mimi causal sliding-window transformer.
	layers := make([]mimiTransformerLayer, ec.NumHiddenLayers)
	for l := 0; l < ec.NumHiddenLayers; l++ {
		base := fmt.Sprintf("encoder.encoder_transformer.layers.%d", l)
		load := func(suffix string) ([]float32, error) {
			return loadTensorF32(store, base+"."+suffix)
		}
		var err error
		if layers[l].InNormW, err = load("input_layernorm.weight"); err != nil {
			return nil, err
		}
		if layers[l].InNormB, err = load("input_layernorm.bias"); err != nil {
			return nil, err
		}
		if layers[l].QProj, err = load("self_attn.q_proj.weight"); err != nil {
			return nil, err
		}
		if layers[l].KProj, err = load("self_attn.k_proj.weight"); err != nil {
			return nil, err
		}
		if layers[l].VProj, err = load("self_attn.v_proj.weight"); err != nil {
			return nil, err
		}
		if layers[l].OProj, err = load("self_attn.o_proj.weight"); err != nil {
			return nil, err
		}
		if layers[l].AttnScale, err = load("self_attn_layer_scale.scale"); err != nil {
			return nil, err
		}
		if layers[l].PostNormW, err = load("post_attention_layernorm.weight"); err != nil {
			return nil, err
		}
		if layers[l].PostNormB, err = load("post_attention_layernorm.bias"); err != nil {
			return nil, err
		}
		if layers[l].FC1, err = load("mlp.fc1.weight"); err != nil {
			return nil, err
		}
		if layers[l].FC2, err = load("mlp.fc2.weight"); err != nil {
			return nil, err
		}
		if layers[l].MLPScale, err = load("mlp_layer_scale.scale"); err != nil {
			return nil, err
		}
	}

	// 2x downsample (25 Hz -> 12.5 Hz) uses replicate padding.
	downsample, err := loadMimiConv1d(store, "encoder.downsample.conv", 2, "replicate")
	if err != nil {
		return nil, fmt.Errorf("load codec encoder downsample: %w", err)
	}

	semProj, err := loadMimiConv1d(store, "encoder.quantizer.semantic_residual_vector_quantizer.input_proj", 1, "constant")
	if err != nil {
		return nil, fmt.Errorf("load semantic rvq input_proj: %w", err)
	}
	semQ := ec.NumSemanticQuantizers
	if semQ <= 0 {
		semQ = 1
	}
	semCB := make([]mimiCodebook, semQ)
	for q := 0; q < semQ; q++ {
		cb, err := loadMimiCodebook(store, fmt.Sprintf("encoder.quantizer.semantic_residual_vector_quantizer.layers.%d", q))
		if err != nil {
			return nil, err
		}
		semCB[q] = cb
	}

	acProj, err := loadMimiConv1d(store, "encoder.quantizer.acoustic_residual_vector_quantizer.input_proj", 1, "constant")
	if err != nil {
		return nil, fmt.Errorf("load acoustic rvq input_proj: %w", err)
	}
	acQ := validQ - semQ
	if acQ < 0 {
		acQ = 0
	}
	acCB := make([]mimiCodebook, acQ)
	for q := 0; q < acQ; q++ {
		cb, err := loadMimiCodebook(store, fmt.Sprintf("encoder.quantizer.acoustic_residual_vector_quantizer.layers.%d", q))
		if err != nil {
			return nil, err
		}
		acCB[q] = cb
	}

	dsRate := st.EncodeDownsample
	if dsRate <= 0 {
		dsRate = 1920
	}
	return &Codec12HzEncoderWeights{
		Cfg:             ec,
		DownsampleRate:  dsRate,
		ValidQuantizers: validQ,
		Initial:         initConv,
		Stages:          stages,
		FinalConv:       finalConv,
		Layers:          layers,
		Downsample:      downsample,
		SemInputProj:    semProj,
		SemCodebooks:    semCB,
		AcInputProj:     acProj,
		AcCodebooks:     acCB,
	}, nil
}

func mimiELU(x []float32) {
	for i, v := range x {
		if v < 0 {
			x[i] = float32(math.Exp(float64(v)) - 1.0)
		}
	}
}

func mimiGELU(x []float32) {
	invSqrt2 := 1.0 / math.Sqrt2
	for i, v := range x {
		vf := float64(v)
		x[i] = float32(0.5 * vf * (1.0 + math.Erf(vf*invSqrt2)))
	}
}

func mimiLayerNorm(dst, src, w, b []float32, frames, dim int, eps float64) {
	invD := 1.0 / float64(dim)
	for t := 0; t < frames; t++ {
		base := t * dim
		var sum float64
		for d := 0; d < dim; d++ {
			sum += float64(src[base+d])
		}
		mean := sum * invD
		var vsum float64
		for d := 0; d < dim; d++ {
			diff := float64(src[base+d]) - mean
			vsum += diff * diff
		}
		invStd := float32(1.0 / math.Sqrt(vsum*invD+eps))
		m32 := float32(mean)
		for d := 0; d < dim; d++ {
			dst[base+d] = (src[base+d]-m32)*invStd*w[d] + b[d]
		}
	}
}

// mimiCausalConv1d runs causal Conv1d matching MimiConv1d.forward exactly.
// x is [InCh, inFrames], returns [OutCh, outFrames] and outFrames.
func mimiCausalConv1d(c *mimiConv1d, x []float32, inFrames int) ([]float32, int) {
	return mimiCausalConv1dMode(c, x, inFrames, true)
}

func mimiCausalConv1dSeq(c *mimiConv1d, x []float32, inFrames int) ([]float32, int) {
	return mimiCausalConv1dMode(c, x, inFrames, false)
}

func mimiCausalConv1dMode(c *mimiConv1d, x []float32, inFrames int, parallel bool) ([]float32, int) {
	padTotal := c.Kernel - c.Stride
	nFrames := int(math.Ceil(float64(inFrames-c.Kernel+padTotal)/float64(c.Stride)+1.0)) - 1
	if nFrames < 0 {
		nFrames = 0
	}
	idealLen := nFrames*c.Stride + c.Kernel - padTotal
	extraPad := idealLen - inFrames
	if extraPad < 0 {
		extraPad = 0
	}
	paddedLen := inFrames + padTotal + extraPad
	outFrames := (paddedLen-c.Kernel)/c.Stride + 1
	out := make([]float32, c.OutCh*outFrames)

	inCh, outCh, k, stride := c.InCh, c.OutCh, c.Kernel, c.Stride
	replicate := c.PadMode == "replicate"

	workers := 1
	if parallel {
		workers = runtime.GOMAXPROCS(0)
		if workers > outCh {
			workers = outCh
		}
		if workers < 1 || outCh*inCh*outFrames < 65536 {
			workers = 1
		}
	}

	const tTile = 128
	runRange := func(o0, o1 int) {
		for o := o0; o < o1; o++ {
			var b float32
			if o < len(c.Bias) {
				b = c.Bias[o]
			}
			oRow := out[o*outFrames : (o+1)*outFrames]
			for t := 0; t < outFrames; t++ {
				oRow[t] = b
			}
			wBase := o * inCh * k
			for t0 := 0; t0 < outFrames; t0 += tTile {
				t1 := t0 + tTile
				if t1 > outFrames {
					t1 = outFrames
				}
				oSub := oRow[t0:t1]
				tileLen := t1 - t0
				if stride == 1 && !replicate {
					for i := 0; i < inCh; i++ {
						xRow := x[i*inFrames : (i+1)*inFrames]
						wi := wBase + i*k
						for ki := 0; ki < k; ki++ {
							w := c.Weight[wi+ki]
							shift := ki - padTotal
							start := 0
							if t0+shift < 0 {
								start = -(t0 + shift)
							}
							end := tileLen
							if t0+end+shift > inFrames {
								end = inFrames - (t0 + shift)
							}
							if start >= end {
								continue
							}
							xSub := xRow[t0+start+shift : t0+end+shift]
							oDst := oSub[start:end]
							j := 0
							for ; j+3 < len(oDst); j += 4 {
								oDst[j] += w * xSub[j]
								oDst[j+1] += w * xSub[j+1]
								oDst[j+2] += w * xSub[j+2]
								oDst[j+3] += w * xSub[j+3]
							}
							for ; j < len(oDst); j++ {
								oDst[j] += w * xSub[j]
							}
						}
					}
					continue
				}
				for i := 0; i < inCh; i++ {
					xRow := x[i*inFrames : (i+1)*inFrames]
					wi := wBase + i*k
					for ki := 0; ki < k; ki++ {
						w := c.Weight[wi+ki]
						if !parallel {
							for t := t0; t < t1; t++ {
								srcIdx := t*stride + ki - padTotal
								if srcIdx < 0 {
									if replicate {
										oRow[t] += w * xRow[0]
									}
								} else if srcIdx >= inFrames {
									if replicate {
										oRow[t] += w * xRow[inFrames-1]
									}
								} else {
									oRow[t] += w * xRow[srcIdx]
								}
							}
							continue
						}
						off := ki - padTotal
						// Compute exact interior [s, e) where 0 <= (t0+t)*stride+off < inFrames.
						s := 0
						if base := t0*stride + off; base < 0 {
							s = (-base + stride - 1) / stride
						}
						if s > tileLen {
							s = tileLen
						}
						for s < tileLen && (t0+s)*stride+off < 0 {
							s++
						}
						e := tileLen
						if rem := inFrames - 1 - (t0*stride + off); rem < 0 {
							e = 0
						} else if maxT := rem/stride + 1; maxT < e {
							e = maxT
						}
						for e > s && (t0+e-1)*stride+off >= inFrames {
							e--
						}
						if e < s {
							e = s
						}
						if replicate {
							xv0 := xRow[0]
							for t := 0; t < s; t++ {
								oSub[t] += w * xv0
							}
						}
						for t := s; t < e; t++ {
							oSub[t] += w * xRow[(t0+t)*stride+off]
						}
						if replicate && e < tileLen {
							xvl := xRow[inFrames-1]
							for t := e; t < tileLen; t++ {
								oSub[t] += w * xvl
							}
						}
					}
				}
			}
		}
	}

	if workers == 1 {
		runRange(0, outCh)
		return out, outFrames
	}
	var wg sync.WaitGroup
	chunk := (outCh + workers - 1) / workers
	for w := 0; w < workers; w++ {
		o0 := w * chunk
		if o0 >= outCh {
			break
		}
		o1 := o0 + chunk
		if o1 > outCh {
			o1 = outCh
		}
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			runRange(start, end)
		}(o0, o1)
	}
	wg.Wait()
	return out, outFrames
}

func linearBatchF32(dst, x, weight []float32, frames, inDim, outDim int) {
	linearBatchF32Mode(dst, x, weight, frames, inDim, outDim, true)
}

func linearBatchF32Seq(dst, x, weight []float32, frames, inDim, outDim int) {
	linearBatchF32Mode(dst, x, weight, frames, inDim, outDim, false)
}

func linearBatchF32Mode(dst, x, weight []float32, frames, inDim, outDim int, parallel bool) {
	workers := 1
	if parallel {
		workers = runtime.GOMAXPROCS(0)
		if workers > outDim {
			workers = outDim
		}
		if workers < 1 || outDim*inDim*frames < 65536 {
			workers = 1
		}
	}
	runRange := func(o0, o1 int) {
		if !parallel {
			for t := 0; t < frames; t++ {
				xRow := x[t*inDim : (t+1)*inDim]
				dRow := dst[t*outDim : (t+1)*outDim]
				for o := o0; o < o1; o++ {
					wRow := weight[o*inDim : (o+1)*inDim]
					var sum float32
					for i := 0; i < inDim; i++ {
						sum += wRow[i] * xRow[i]
					}
					dRow[o] = sum
				}
			}
			return
		}
		// 4x4 register-tiled matmul: 4 tokens x 4 output channels per inner loop.
		t := 0
		for ; t+3 < frames; t += 4 {
			x0 := x[(t+0)*inDim : (t+1)*inDim]
			x1 := x[(t+1)*inDim : (t+2)*inDim]
			x2 := x[(t+2)*inDim : (t+3)*inDim]
			x3 := x[(t+3)*inDim : (t+4)*inDim]
			d0 := dst[(t+0)*outDim : (t+1)*outDim]
			d1 := dst[(t+1)*outDim : (t+2)*outDim]
			d2 := dst[(t+2)*outDim : (t+3)*outDim]
			d3 := dst[(t+3)*outDim : (t+4)*outDim]
			o := o0
			for ; o+3 < o1; o += 4 {
				w0 := weight[(o+0)*inDim : (o+1)*inDim]
				w1 := weight[(o+1)*inDim : (o+2)*inDim]
				w2 := weight[(o+2)*inDim : (o+3)*inDim]
				w3 := weight[(o+3)*inDim : (o+4)*inDim]
				var s00, s01, s02, s03 float32
				var s10, s11, s12, s13 float32
				var s20, s21, s22, s23 float32
				var s30, s31, s32, s33 float32
				for i := 0; i < inDim; i++ {
					a0, a1, a2, a3 := x0[i], x1[i], x2[i], x3[i]
					b0, b1, b2, b3 := w0[i], w1[i], w2[i], w3[i]
					s00 += a0 * b0; s01 += a0 * b1; s02 += a0 * b2; s03 += a0 * b3
					s10 += a1 * b0; s11 += a1 * b1; s12 += a1 * b2; s13 += a1 * b3
					s20 += a2 * b0; s21 += a2 * b1; s22 += a2 * b2; s23 += a2 * b3
					s30 += a3 * b0; s31 += a3 * b1; s32 += a3 * b2; s33 += a3 * b3
				}
				d0[o], d0[o+1], d0[o+2], d0[o+3] = s00, s01, s02, s03
				d1[o], d1[o+1], d1[o+2], d1[o+3] = s10, s11, s12, s13
				d2[o], d2[o+1], d2[o+2], d2[o+3] = s20, s21, s22, s23
				d3[o], d3[o+1], d3[o+2], d3[o+3] = s30, s31, s32, s33
			}
			for ; o < o1; o++ {
				w0 := weight[o*inDim : (o+1)*inDim]
				var s0, s1, s2, s3 float32
				for i := 0; i < inDim; i++ {
					wv := w0[i]
					s0 += x0[i] * wv
					s1 += x1[i] * wv
					s2 += x2[i] * wv
					s3 += x3[i] * wv
				}
				d0[o], d1[o], d2[o], d3[o] = s0, s1, s2, s3
			}
		}
		for ; t < frames; t++ {
			xRow := x[t*inDim : (t+1)*inDim]
			dRow := dst[t*outDim : (t+1)*outDim]
			o := o0
			for ; o+3 < o1; o += 4 {
				w0 := weight[(o+0)*inDim : (o+1)*inDim]
				w1 := weight[(o+1)*inDim : (o+2)*inDim]
				w2 := weight[(o+2)*inDim : (o+3)*inDim]
				w3 := weight[(o+3)*inDim : (o+4)*inDim]
				var s0, s1, s2, s3 float32
				for i := 0; i < inDim; i++ {
					xv := xRow[i]
					s0 += w0[i] * xv
					s1 += w1[i] * xv
					s2 += w2[i] * xv
					s3 += w3[i] * xv
				}
				dRow[o], dRow[o+1], dRow[o+2], dRow[o+3] = s0, s1, s2, s3
			}
			for ; o < o1; o++ {
				wRow := weight[o*inDim : (o+1)*inDim]
				var sum float32
				for i := 0; i < inDim; i++ {
					sum += wRow[i] * xRow[i]
				}
				dRow[o] = sum
			}
		}
	}
	if workers == 1 {
		runRange(0, outDim)
		return
	}
	var wg sync.WaitGroup
	chunk := (outDim + workers - 1) / workers
	for w := 0; w < workers; w++ {
		o0 := w * chunk
		if o0 >= outDim {
			break
		}
		o1 := o0 + chunk
		if o1 > outDim {
			o1 = outDim
		}
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			runRange(start, end)
		}(o0, o1)
	}
	wg.Wait()
}

func applyMimiRoPE(vec []float32, frames, numHeads, headDim int, invFreq []float32) {
	half := headDim / 2
	stride := numHeads * headDim
	for t := 0; t < frames; t++ {
		for h := 0; h < numHeads; h++ {
			base := t*stride + h*headDim
			for d := 0; d < half; d++ {
				ang := float64(t) * float64(invFreq[d])
				c := float32(math.Cos(ang))
				s := float32(math.Sin(ang))
				x0 := vec[base+d]
				x1 := vec[base+d+half]
				vec[base+d] = x0*c - x1*s
				vec[base+d+half] = x1*c + x0*s
			}
		}
	}
}

func nearestCentroidSeq(vec []float32, cb *mimiCodebook) int32 {
	bestIdx := 0
	bestDist := float32(math.MaxFloat32)
	dim := cb.Dim
	for i := 0; i < cb.Size; i++ {
		row := cb.Embed[i*dim : (i+1)*dim]
		var dist float32
		for d := 0; d < dim; d++ {
			diff := vec[d] - row[d]
			dist += diff * diff
		}
		if dist < bestDist {
			bestDist = dist
			bestIdx = i
		}
	}
	return int32(bestIdx)
}

func nearestCentroidRange(vec []float32, cb *mimiCodebook, start, end int) (int, float32) {
	bestIdx := start
	bestDist := float32(math.MaxFloat32)
	dim := cb.Dim
	for i := start; i < end; i++ {
		row := cb.Embed[i*dim : (i+1)*dim]
		var d0, d1, d2, d3 float32
		d := 0
		for ; d+3 < dim; d += 4 {
			x0 := vec[d] - row[d]
			x1 := vec[d+1] - row[d+1]
			x2 := vec[d+2] - row[d+2]
			x3 := vec[d+3] - row[d+3]
			d0 += x0 * x0
			d1 += x1 * x1
			d2 += x2 * x2
			d3 += x3 * x3
		}
		dist := (d0 + d1) + (d2 + d3)
		for ; d < dim; d++ {
			diff := vec[d] - row[d]
			dist += diff * diff
		}
		if dist < bestDist {
			bestDist = dist
			bestIdx = i
		}
	}
	return bestIdx, bestDist
}

func nearestCentroid(vec []float32, cb *mimiCodebook) int32 {
	workers := runtime.GOMAXPROCS(0)
	if workers > cb.Size {
		workers = cb.Size
	}
	if workers <= 1 || cb.Size*cb.Dim < 131072 {
		idx, _ := nearestCentroidRange(vec, cb, 0, cb.Size)
		return int32(idx)
	}
	type partial struct {
		idx  int
		dist float32
	}
	res := make([]partial, workers)
	chunk := (cb.Size + workers - 1) / workers
	var wg sync.WaitGroup
	nRun := 0
	for w := 0; w < workers; w++ {
		s := w * chunk
		if s >= cb.Size {
			break
		}
		e := s + chunk
		if e > cb.Size {
			e = cb.Size
		}
		slot := nRun
		nRun++
		wg.Add(1)
		go func(slot, s, e int) {
			defer wg.Done()
			idx, dist := nearestCentroidRange(vec, cb, s, e)
			res[slot] = partial{idx: idx, dist: dist}
		}(slot, s, e)
	}
	wg.Wait()
	bestIdx := res[0].idx
	bestDist := res[0].dist
	for i := 1; i < nRun; i++ {
		if res[i].dist < bestDist || (res[i].dist == bestDist && res[i].idx < bestIdx) {
			bestDist = res[i].dist
			bestIdx = res[i].idx
		}
	}
	return int32(bestIdx)
}

// Encode converts mono 24 kHz float32 audio into discrete 12Hz RVQ codes
// flattened [frames, ValidQuantizers] matching Qwen3TTSTokenizerV2Model.encode.
func (enc *Codec12HzEncoderWeights) Encode(audio24k []float32) ([]int32, int, error) {
	if enc == nil {
		return nil, 0, fmt.Errorf("codec encoder weights are nil")
	}
	if len(audio24k) == 0 {
		return nil, 0, fmt.Errorf("audio is empty")
	}

	var key, cacheDir string
	if !enc.DisableCache {
		key = enc.cacheKey(audio24k)
		if codes, frames, ok := defaultMimiCodeCache.get(key); ok {
			return codes, frames, nil
		}
		cacheDir = enc.resolvedCacheDir()
		if codes, frames, ok := loadMimiDiskCache(cacheDir, key); ok {
			defaultMimiCodeCache.put(key, codes, frames)
			return codes, frames, nil
		}
	}

	var codes []int32
	var targetFrames int
	var err error
	if enc.Accelerator != nil {
		codes, targetFrames, err = enc.Accelerator.EncodeMimi24k(audio24k, enc)
		if err != nil {
			return nil, 0, err
		}
	} else {
		codes, targetFrames, err = enc.encodeCPU(audio24k)
		if err != nil {
			return nil, 0, err
		}
	}

	if !enc.DisableCache && key != "" {
		defaultMimiCodeCache.put(key, codes, targetFrames)
		saveMimiDiskCache(cacheDir, key, codes, targetFrames)
	}
	return codes, targetFrames, nil
}

func (enc *Codec12HzEncoderWeights) encodeCPU(audio24k []float32) ([]int32, int, error) {

	// 1. SEANet causal conv encoder: [1, L] -> [512, T_25hz].
	h, frames := mimiCausalConv1d(&enc.Initial, audio24k, len(audio24k))
	for si := range enc.Stages {
		st := &enc.Stages[si]
		res := make([]float32, len(h))
		copy(res, h)
		mimiELU(res)
		res, _ = mimiCausalConv1d(&st.Res.Conv1, res, frames)
		mimiELU(res)
		res, _ = mimiCausalConv1d(&st.Res.Conv2, res, frames)
		for i := range h {
			h[i] += res[i]
		}
		mimiELU(h)
		h, frames = mimiCausalConv1d(&st.Down, h, frames)
	}
	mimiELU(h)
	h, frames = mimiCausalConv1d(&enc.FinalConv, h, frames)

	// 2. Transpose [H, T] -> [T, H] for 8-layer Mimi causal sliding-window transformer.
	ec := enc.Cfg
	H := ec.HiddenSize
	inter := ec.IntermediateSize
	nHeads := ec.NumAttentionHeads
	nKV := ec.NumKeyValueHeads
	hd := ec.HeadDim
	qDim := nHeads * hd
	kvDim := nKV * hd
	groups := nHeads / nKV
	scale := float32(1.0 / math.Sqrt(float64(hd)))
	win := ec.SlidingWindow

	seq := make([]float32, frames*H)
	for c := 0; c < H; c++ {
		for t := 0; t < frames; t++ {
			seq[t*H+c] = h[c*frames+t]
		}
	}

	invFreq := make([]float32, hd/2)
	for d := 0; d < hd/2; d++ {
		invFreq[d] = float32(1.0 / math.Pow(ec.RopeTheta, float64(2*d)/float64(hd)))
	}

	normed := make([]float32, frames*H)
	qBuf := make([]float32, frames*qDim)
	kBuf := make([]float32, frames*kvDim)
	vBuf := make([]float32, frames*kvDim)
	attnOut := make([]float32, frames*qDim)
	projBuf := make([]float32, frames*H)
	mlpMid := make([]float32, frames*inter)
	scores := make([]float32, frames)

	for li := range enc.Layers {
		l := &enc.Layers[li]
		mimiLayerNorm(normed, seq, l.InNormW, l.InNormB, frames, H, ec.NormEps)
		linearBatchF32(qBuf, normed, l.QProj, frames, H, qDim)
		linearBatchF32(kBuf, normed, l.KProj, frames, H, kvDim)
		linearBatchF32(vBuf, normed, l.VProj, frames, H, kvDim)
		applyMimiRoPE(qBuf, frames, nHeads, hd, invFreq)
		applyMimiRoPE(kBuf, frames, nKV, hd, invFreq)

		for t := 0; t < frames; t++ {
			lo := 0
			if win > 0 && t-win+1 > 0 {
				lo = t - win + 1
			}
			for hdIdx := 0; hdIdx < nHeads; hdIdx++ {
				kvH := hdIdx / groups
				qRow := qBuf[t*qDim+hdIdx*hd : t*qDim+(hdIdx+1)*hd]
				maxS := float32(math.Inf(-1))
				for s := lo; s <= t; s++ {
					kRow := kBuf[s*kvDim+kvH*hd : s*kvDim+(kvH+1)*hd]
					var dot float32
					for d := 0; d < hd; d++ {
						dot += qRow[d] * kRow[d]
					}
					sc := dot * scale
					scores[s] = sc
					if sc > maxS {
						maxS = sc
					}
				}
				var sumExp float32
				for s := lo; s <= t; s++ {
					e := float32(math.Exp(float64(scores[s] - maxS)))
					scores[s] = e
					sumExp += e
				}
				invSum := 1.0 / sumExp
				oRow := attnOut[t*qDim+hdIdx*hd : t*qDim+(hdIdx+1)*hd]
				for d := 0; d < hd; d++ {
					oRow[d] = 0
				}
				for s := lo; s <= t; s++ {
					w := scores[s] * invSum
					vRow := vBuf[s*kvDim+kvH*hd : s*kvDim+(kvH+1)*hd]
					for d := 0; d < hd; d++ {
						oRow[d] += w * vRow[d]
					}
				}
			}
		}
		linearBatchF32(projBuf, attnOut, l.OProj, frames, qDim, H)
		for t := 0; t < frames; t++ {
			base := t * H
			for d := 0; d < H; d++ {
				seq[base+d] += projBuf[base+d] * l.AttnScale[d]
			}
		}

		// MLP: LayerNorm -> fc1 -> exact GELU -> fc2 -> layer_scale + residual.
		mimiLayerNorm(normed, seq, l.PostNormW, l.PostNormB, frames, H, ec.NormEps)
		linearBatchF32(mlpMid, normed, l.FC1, frames, H, inter)
		mimiGELU(mlpMid)
		linearBatchF32(projBuf, mlpMid, l.FC2, frames, inter, H)
		for t := 0; t < frames; t++ {
			base := t * H
			for d := 0; d < H; d++ {
				seq[base+d] += projBuf[base+d] * l.MLPScale[d]
			}
		}
	}

	// 3. Transpose back [T, H] -> [H, T] and run 2x replicate-padded downsample (25 Hz -> 12.5 Hz).
	hT := make([]float32, frames*H)
	for t := 0; t < frames; t++ {
		for c := 0; c < H; c++ {
			hT[c*frames+t] = seq[t*H+c]
		}
	}
	ds, dsFrames := mimiCausalConv1d(&enc.Downsample, hT, frames)

	// 4. Split Residual Vector Quantizer (semantic + acoustic).
	semLat, _ := mimiCausalConv1d(&enc.SemInputProj, ds, dsFrames) // [D, dsFrames]
	acLat, _ := mimiCausalConv1d(&enc.AcInputProj, ds, dsFrames)   // [D, dsFrames]

	targetFrames := (len(audio24k) + enc.DownsampleRate - 1) / enc.DownsampleRate
	if targetFrames > dsFrames {
		targetFrames = dsFrames
	}
	if targetFrames < 0 {
		targetFrames = 0
	}

	nSem := len(enc.SemCodebooks)
	nAc := len(enc.AcCodebooks)
	nQ := nSem + nAc
	codes := make([]int32, targetFrames*nQ)

	semDim := enc.SemInputProj.OutCh
	acDim := enc.AcInputProj.OutCh

	quantWorkers := runtime.GOMAXPROCS(0)
	if quantWorkers > targetFrames {
		quantWorkers = targetFrames
	}
	if quantWorkers < 1 {
		quantWorkers = 1
	}
	quantRange := func(t0, t1 int) {
		semVec := make([]float32, semDim)
		acVec := make([]float32, acDim)
		for t := t0; t < t1; t++ {
			for d := 0; d < semDim; d++ {
				semVec[d] = semLat[d*dsFrames+t]
			}
			for q := 0; q < nSem; q++ {
				cb := &enc.SemCodebooks[q]
				idx, _ := nearestCentroidRange(semVec, cb, 0, cb.Size)
				codes[t*nQ+q] = int32(idx)
				row := cb.Embed[idx*cb.Dim : (idx+1)*cb.Dim]
				for d := 0; d < cb.Dim; d++ {
					semVec[d] -= row[d]
				}
			}
			for d := 0; d < acDim; d++ {
				acVec[d] = acLat[d*dsFrames+t]
			}
			for q := 0; q < nAc; q++ {
				cb := &enc.AcCodebooks[q]
				idx, _ := nearestCentroidRange(acVec, cb, 0, cb.Size)
				codes[t*nQ+nSem+q] = int32(idx)
				row := cb.Embed[idx*cb.Dim : (idx+1)*cb.Dim]
				for d := 0; d < cb.Dim; d++ {
					acVec[d] -= row[d]
				}
			}
		}
	}
	if quantWorkers == 1 {
		quantRange(0, targetFrames)
	} else {
		var wg sync.WaitGroup
		chunk := (targetFrames + quantWorkers - 1) / quantWorkers
		for w := 0; w < quantWorkers; w++ {
			t0 := w * chunk
			if t0 >= targetFrames {
				break
			}
			t1 := t0 + chunk
			if t1 > targetFrames {
				t1 = targetFrames
			}
			wg.Add(1)
			go func(start, end int) {
				defer wg.Done()
				quantRange(start, end)
			}(t0, t1)
		}
		wg.Wait()
	}
	return codes, targetFrames, nil
}
