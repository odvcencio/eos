package qwen3tts

import (
	"fmt"
	"math"
	"runtime"
	"sync"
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

	workers := runtime.GOMAXPROCS(0)
	if workers > outCh {
		workers = outCh
	}
	if workers < 1 || outCh*inCh*outFrames < 131072 {
		workers = 1
	}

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
			for i := 0; i < inCh; i++ {
				xRow := x[i*inFrames : (i+1)*inFrames]
				wi := wBase + i*k
				for ki := 0; ki < k; ki++ {
					w := c.Weight[wi+ki]
					for t := 0; t < outFrames; t++ {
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
	workers := runtime.GOMAXPROCS(0)
	if workers > outDim {
		workers = outDim
	}
	if workers < 1 || outDim*inDim*frames < 131072 {
		workers = 1
	}
	runRange := func(o0, o1 int) {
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

func nearestCentroid(vec []float32, cb *mimiCodebook) int32 {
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

// Encode converts mono 24 kHz float32 audio into discrete 12Hz RVQ codes
// flattened [frames, ValidQuantizers] matching Qwen3TTSTokenizerV2Model.encode.
func (enc *Codec12HzEncoderWeights) Encode(audio24k []float32) ([]int32, int, error) {
	if enc == nil {
		return nil, 0, fmt.Errorf("codec encoder weights are nil")
	}
	if len(audio24k) == 0 {
		return nil, 0, fmt.Errorf("audio is empty")
	}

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
	semVec := make([]float32, semDim)
	acVec := make([]float32, acDim)

	for t := 0; t < targetFrames; t++ {
		for d := 0; d < semDim; d++ {
			semVec[d] = semLat[d*dsFrames+t]
		}
		for q := 0; q < nSem; q++ {
			cb := &enc.SemCodebooks[q]
			idx := nearestCentroid(semVec, cb)
			codes[t*nQ+q] = idx
			row := cb.Embed[int(idx)*cb.Dim : (int(idx)+1)*cb.Dim]
			for d := 0; d < cb.Dim; d++ {
				semVec[d] -= row[d]
			}
		}

		for d := 0; d < acDim; d++ {
			acVec[d] = acLat[d*dsFrames+t]
		}
		for q := 0; q < nAc; q++ {
			cb := &enc.AcCodebooks[q]
			idx := nearestCentroid(acVec, cb)
			codes[t*nQ+nSem+q] = idx
			row := cb.Embed[int(idx)*cb.Dim : (int(idx)+1)*cb.Dim]
			for d := 0; d < cb.Dim; d++ {
				acVec[d] -= row[d]
			}
		}
	}
	return codes, targetFrames, nil
}
