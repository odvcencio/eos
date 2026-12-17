package neutts

import (
	"context"
	"fmt"
	"math"
	"path/filepath"
	"runtime"
	"slices"
	"sync"

	eosruntime "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/backends/cuda"
)

const (
	codecWidth    = 1024
	codecHeads    = 16
	codecHeadDim  = codecWidth / codecHeads
	codecFFTSize  = 4 * FrameSamples
	codecMaxCodes = lookBack + chunkFrames + lookAhead + 2*overlap
	codecNormEps  = 1e-6
)

// NeuCodec runs the full-size NeuCodec decoder on the Eos CPU backend.
// Weights use the original decoder names and PyTorch row-major layout.
type NeuCodec struct {
	fsq, expand, embed, spectrum codecProjection
	prior, post                  [2]codecResidual
	blocks                       [12]codecBlock
	finalNorm                    codecNorm
	fft                          inverseCodecFFT
	cuda                         *cuda.NeuCodecCUDA
	scratchPool                  sync.Pool
}

type codecScratch struct {
	x, hidden, temp, wide, columns, levels []float32
}

func (c *NeuCodec) getScratch(frames int) *codecScratch {
	s, _ := c.scratchPool.Get().(*codecScratch)
	if s == nil {
		s = &codecScratch{}
	}
	grow := func(buf *[]float32, n int) {
		if cap(*buf) < n {
			*buf = make([]float32, n)
		} else {
			*buf = (*buf)[:n]
		}
	}
	grow(&s.x, frames*codecWidth)
	grow(&s.hidden, frames*codecWidth)
	grow(&s.temp, frames*codecWidth)
	grow(&s.wide, frames*max(codecWidth*4, codecFFTSize+2))
	grow(&s.columns, frames*codecWidth*7)
	grow(&s.levels, frames*8)
	return s
}

// EnableCUDA uploads NeuCodec weights to CUDA device 0 for GPU waveform decoding.
func (c *NeuCodec) EnableCUDA() error {
	if c == nil {
		return fmt.Errorf("nil NeuCodec")
	}
	if c.cuda != nil {
		return nil
	}
	toProj := func(p codecProjection) cuda.NeuCodecProjectionWeights {
		return cuda.NeuCodecProjectionWeights{
			Weight: p.weight, Bias: p.bias, In: p.in, Out: p.out, Taps: p.taps,
		}
	}
	toNorm := func(n codecNorm) cuda.NeuCodecNormWeights {
		return cuda.NeuCodecNormWeights{Weight: n.weight, Bias: n.bias}
	}
	toRes := func(r codecResidual) cuda.NeuCodecResidualWeights {
		return cuda.NeuCodecResidualWeights{
			Norm1: toNorm(r.norm1), Norm2: toNorm(r.norm2),
			Conv1: toProj(r.conv1), Conv2: toProj(r.conv2),
		}
	}
	w := cuda.NeuCodecWeights{
		Width: codecWidth, Heads: codecHeads, FFTSize: codecFFTSize, MaxCodes: codecMaxCodes,
		FSQ: toProj(c.fsq), Expand: toProj(c.expand), Embed: toProj(c.embed), Spectrum: toProj(c.spectrum),
		FinalNorm: toNorm(c.finalNorm),
	}
	for i := range c.prior {
		w.Prior[i] = toRes(c.prior[i])
		w.Post[i] = toRes(c.post[i])
	}
	for i := range c.blocks {
		b := c.blocks[i]
		w.Blocks[i] = cuda.NeuCodecBlockWeights{
			AttNorm: toNorm(b.attNorm), FFNNorm: toNorm(b.ffnNorm),
			QKV: toProj(b.qkv), Out: toProj(b.out), Up: toProj(b.up), Down: toProj(b.down),
		}
	}
	dev, err := cuda.NewNeuCodecCUDA(0, w)
	if err != nil {
		return err
	}
	c.cuda = dev
	return nil
}

// Close releases any CUDA resources held by NeuCodec.
func (c *NeuCodec) Close() error {
	if c == nil || c.cuda == nil {
		return nil
	}
	err := c.cuda.Close()
	c.cuda = nil
	return err
}

// BackendName reports the active NeuCodec execution backend ("cuda" or "cpu").
func (c *NeuCodec) BackendName() string {
	if c != nil && c.cuda != nil {
		return "cuda"
	}
	return "cpu"
}

type codecProjection struct {
	weight, bias  []float32
	in, out, taps int
}

type codecNorm struct{ weight, bias []float32 }

type codecResidual struct {
	norm1, norm2 codecNorm
	conv1, conv2 codecProjection
}

type codecBlock struct {
	attNorm, ffnNorm   codecNorm
	qkv, out, up, down codecProjection
}

// OpenCodec opens the FP32 decoder-only safetensors prepared from NeuCodec.
func OpenCodec(path string) (*NeuCodec, error) {
	meta, err := eosruntime.ReadSafeTensorsMetadata(path)
	if err != nil {
		return nil, err
	}
	collection := eosruntime.SafeTensorsCollection{
		Tensors: meta.Tensors,
		Shards:  map[string]eosruntime.SafeTensorsMetadata{filepath.Base(path): meta},
	}
	get := func(name string, shape ...int64) []float32 {
		if err != nil {
			return nil
		}
		tensor, ok := meta.Tensors[name]
		if !ok || tensor.DType != "F32" || !slices.Equal(tensor.Shape, shape) {
			err = fmt.Errorf("NeuCodec requires F32 tensor %s with shape %v", name, shape)
			return nil
		}
		var loaded map[string]eosruntime.SafeTensorFloat32Data
		loaded, err = eosruntime.LoadSafeTensorFloat32Data(collection, filepath.Dir(path), []string{name})
		return loaded[name].Values
	}
	projection := func(name string, in, out, taps int, withBias bool) codecProjection {
		shape := []int64{int64(out), int64(in)}
		if taps > 1 {
			shape = append(shape, int64(taps))
		}
		p := codecProjection{in: in, out: out, taps: taps, weight: get(name+".weight", shape...)}
		if withBias {
			p.bias = get(name+".bias", int64(out))
		}
		return p
	}
	norm := func(name string, withBias bool) codecNorm {
		n := codecNorm{weight: get(name+".weight", codecWidth)}
		if withBias {
			n.bias = get(name+".bias", codecWidth)
		}
		return n
	}
	residual := func(name string) codecResidual {
		return codecResidual{
			norm1: norm(name+".norm1", true), norm2: norm(name+".norm2", true),
			conv1: projection(name+".conv1", codecWidth, codecWidth, 3, true),
			conv2: projection(name+".conv2", codecWidth, codecWidth, 3, true),
		}
	}
	const backbone = "generator.backbone"
	c := &NeuCodec{
		fsq:       projection("generator.quantizer.project_out", 8, 2048, 1, true),
		expand:    projection("fc_post_a", 2048, codecWidth, 1, true),
		embed:     projection(backbone+".embed", codecWidth, codecWidth, 7, true),
		spectrum:  projection("generator.head.out", codecWidth, codecFFTSize+2, 1, true),
		finalNorm: norm(backbone+".final_layer_norm", true),
	}
	for i := range c.prior {
		c.prior[i] = residual(fmt.Sprintf("%s.prior_net.%d", backbone, i))
		c.post[i] = residual(fmt.Sprintf("%s.post_net.%d", backbone, i))
	}
	for i := range c.blocks {
		name := fmt.Sprintf("%s.transformers.%d", backbone, i)
		c.blocks[i] = codecBlock{
			attNorm: norm(name+".att_norm", false), ffnNorm: norm(name+".ffn_norm", false),
			qkv:  projection(name+".att.c_attn", codecWidth, 3*codecWidth, 1, false),
			out:  projection(name+".att.c_proj", codecWidth, codecWidth, 1, false),
			up:   projection(name+".mlp.fc1", codecWidth, 4*codecWidth, 1, false),
			down: projection(name+".mlp.fc2", 4*codecWidth, codecWidth, 1, false),
		}
	}
	if err != nil {
		return nil, fmt.Errorf("load NeuCodec decoder: %w", err)
	}
	c.fft = newInverseCodecFFT()
	return c, nil
}

// Decode reconstructs one context window, yielding 480 samples per code.
func (c *NeuCodec) Decode(ctx context.Context, codes []uint16) ([]float32, error) {
	frames := len(codes)
	if frames == 0 || frames > codecMaxCodes {
		return nil, fmt.Errorf("NeuCodec needs 1 to %d codes per window, got %d", codecMaxCodes, frames)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if c.cuda != nil {
		wave := make([]float32, frames*FrameSamples)
		if err := c.cuda.DecodeWaveform(codes, wave); err != nil {
			return nil, err
		}
		return wave, nil
	}
	s := c.getScratch(frames)
	defer c.scratchPool.Put(s)
	x, hidden, temp := s.x, s.hidden, s.temp
	wide := s.wide[:frames*codecWidth*4]
	columns := s.columns
	levels := s.levels
	for i, code := range codes {
		unpackCodecCode(levels[i*8:(i+1)*8], code)
	}
	expanded := wide[:frames*2048]
	c.fsq.apply(expanded, levels, nil)
	c.expand.apply(hidden, expanded, nil)
	c.embed.apply(x, hidden, columns)
	for _, b := range c.prior {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		b.apply(x, hidden, temp, columns)
	}
	for _, b := range c.blocks {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		b.apply(x, hidden, temp, wide, frames)
	}
	for _, b := range c.post {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		b.apply(x, hidden, temp, columns)
	}
	c.finalNorm.layer(hidden, x, false)
	spectrum := s.wide[:frames*(codecFFTSize+2)]
	c.spectrum.apply(spectrum, hidden, nil)
	return c.fft.waveform(spectrum, frames, columns), nil
}

func unpackCodecCode(dst []float32, code uint16) {
	for i := range dst {
		dst[i] = (float32(code&3) - 2) * 0.5
		code >>= 2
	}
}

func (p codecProjection) apply(dst, input, columns []float32) {
	stride := p.in * p.taps
	if p.taps > 1 {
		frames := len(input) / p.in
		columns = columns[:frames*stride]
		clear(columns)
		for frame := range frames {
			window := columns[frame*stride : (frame+1)*stride]
			for tap := range p.taps {
				source := frame + tap - p.taps/2
				if source < 0 || source >= frames {
					continue
				}
				for ch, sample := range input[source*p.in : (source+1)*p.in] {
					window[ch*p.taps+tap] = sample
				}
			}
		}
		input = columns
	}
	backend.MatVecF32Block(dst, p.weight, input, p.out, stride)
	if p.bias != nil {
		for start := 0; start < len(dst); start += p.out {
			for out, bias := range p.bias {
				dst[start+out] += bias
			}
		}
	}
}

func (n codecNorm) layer(dst, src []float32, rms bool) {
	width := len(n.weight)
	for start := 0; start < len(src); start += width {
		row := src[start : start+width]
		var mean, variance float64
		if !rms {
			for _, x := range row {
				mean += float64(x)
			}
			mean /= float64(width)
		}
		for _, x := range row {
			centered := float64(x) - mean
			variance += centered * centered
		}
		inverse := float32(1 / math.Sqrt(variance/float64(width)+codecNormEps))
		for j, x := range row {
			dst[start+j] = (x - float32(mean)) * inverse * n.weight[j]
		}
		if !rms {
			addCodecResidual(dst[start:start+width], n.bias)
		}
	}
}

func (n codecNorm) groupSiLU(dst, src []float32) {
	const groups = 32
	width := len(n.weight)
	channels := width / groups
	count := float64(len(src) / groups)
	workers := min(groups, runtime.GOMAXPROCS(0))
	run := func(firstG, lastG int) {
		for group := firstG; group < lastG; group++ {
			first, last := group*channels, (group+1)*channels
			var sum, squareSum float64
			for start := 0; start < len(src); start += width {
				for _, x := range src[start+first : start+last] {
					v := float64(x)
					sum += v
					squareSum += v * v
				}
			}
			mean := sum / count
			inverse := float32(1 / math.Sqrt(max(squareSum/count-mean*mean, 0)+codecNormEps))
			for start := 0; start < len(src); start += width {
				for j := first; j < last; j++ {
					x := (src[start+j]-float32(mean))*inverse*n.weight[j] + n.bias[j]
					dst[start+j] = codecSiLU(x)
				}
			}
		}
	}
	if workers <= 1 {
		run(0, groups)
		return
	}
	chunk := (groups + workers - 1) / workers
	var wg sync.WaitGroup
	for first := chunk; first < groups; first += chunk {
		wg.Add(1)
		go func(f int) {
			defer wg.Done()
			run(f, min(f+chunk, groups))
		}(first)
	}
	run(0, chunk)
	wg.Wait()
}

func (b codecResidual) apply(x, hidden, temp, columns []float32) {
	b.norm1.groupSiLU(hidden, x)
	b.conv1.apply(temp, hidden, columns)
	b.norm2.groupSiLU(hidden, temp)
	b.conv2.apply(temp, hidden, columns)
	addCodecResidual(x, temp)
}

func (b codecBlock) apply(x, hidden, temp, wide []float32, frames int) {
	b.attNorm.layer(hidden, x, true)
	qkv := wide[:3*len(x)]
	b.qkv.apply(qkv, hidden, nil)
	codecAttention(hidden, qkv, frames)
	b.out.apply(temp, hidden, nil)
	addCodecResidual(x, temp)
	b.ffnNorm.layer(hidden, x, true)
	b.up.apply(wide, hidden, nil)
	for i, v := range wide {
		wide[i] = codecSiLU(v)
	}
	b.down.apply(temp, wide, nil)
	addCodecResidual(x, temp)
}

func codecSiLU(x float32) float32 { return x / (1 + float32(math.Exp(-float64(x)))) }

func addCodecResidual(dst, src []float32) {
	for i, v := range src {
		dst[i] += v
	}
}

func codecAttention(dst, qkv []float32, frames int) {
	const stride = 3 * codecWidth
	const scale = 0.125 // 1 / sqrt(codecHeadDim)
	// Upstream passes [batch, head, time, channels] to its rotary layer,
	// so Q and K share a time-invariant orthogonal rotation per head.
	clear(dst)
	workers := min(frames, runtime.GOMAXPROCS(0))
	scores := make([][]float32, workers)
	for i := range scores {
		scores[i] = make([]float32, frames)
	}
	run := func(firstF, lastF int, scores []float32) {
		for frame := firstF; frame < lastF; frame++ {
			for head := range codecHeads {
				channel := head * codecHeadDim
				qStart := frame*stride + channel
				query := qkv[qStart : qStart+codecHeadDim]
				peak := float32(-math.MaxFloat32)
				for i := range frames {
					start := i*stride + codecWidth + channel
					scores[i] = backend.DotF32(query, qkv[start:start+codecHeadDim]) * scale
					peak = max(peak, scores[i])
				}
				var sum float32
				for i, score := range scores {
					scores[i] = float32(math.Exp(float64(score - peak)))
					sum += scores[i]
				}
				output := dst[frame*codecWidth+channel:][:codecHeadDim]
				for i, score := range scores {
					start := i*stride + 2*codecWidth + channel
					weight := score / sum
					for j, v := range qkv[start : start+codecHeadDim] {
						output[j] += weight * v
					}
				}
			}
		}
	}
	if workers <= 1 {
		run(0, frames, scores[0])
		return
	}
	chunk := (frames + workers - 1) / workers
	var wg sync.WaitGroup
	for first := chunk; first < frames; first += chunk {
		wg.Add(1)
		go func(f int, scores []float32) {
			defer wg.Done()
			run(f, min(f+chunk, frames), scores)
		}(first, scores[first/chunk])
	}
	run(0, chunk, scores[0])
	wg.Wait()
}
