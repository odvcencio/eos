package qwen3tts

import (
	"fmt"
	"math"
)

// cpuCodec12Hz is the pure-Go implementation of Qwen3TTSTokenizerV2Decoder.
type cpuCodec12Hz struct {
	w             *Codec12HzWeights
	preTrans      *cpuQwen3Stepper
	totalUpsample int
}

// NewCPUCodec12HzDecoder constructs a pure-Go 12Hz codec decoder from loaded weights.
func NewCPUCodec12HzDecoder(w *Codec12HzWeights) (Codec12HzDecoder, error) {
	if w == nil {
		return nil, fmt.Errorf("codec weights are nil")
	}
	dc := w.Config
	preTrans, err := newCPUQwen3Stepper(Qwen3StepperSpec{
		HiddenSize:        dc.HiddenSize,
		IntermediateSize:  dc.IntermediateSize,
		NumLayers:         dc.NumHiddenLayers,
		NumAttentionHeads: dc.NumAttentionHeads,
		NumKeyValueHeads:  dc.NumKeyValueHeads,
		HeadDim:           dc.HeadDim,
		RMSNormEps:        dc.RMSNormEps,
		RopeTheta:         dc.RopeTheta,
		SlidingWindow:     dc.SlidingWindow,
		HasQKNorm:         false,
		HasLayerScale:     true,
		Layers:            w.PreTransformerLayers,
		FinalNorm:         w.PreTransformerNorm,
	})
	if err != nil {
		return nil, fmt.Errorf("init codec pre_transformer: %w", err)
	}
	return &cpuCodec12Hz{
		w:             w,
		preTrans:      preTrans,
		totalUpsample: dc.TotalUpsample(),
	}, nil
}

func (c *cpuCodec12Hz) Close() error { return nil }

// Decode decodes flattened [frames, numQuantizers] RVQ codes into mono float32 audio
// of length frames * totalUpsample, clamped to [-1, 1].
func (c *cpuCodec12Hz) Decode(codes []int32, frames int) ([]float32, error) {
	w := c.w
	dc := w.Config
	if frames <= 0 {
		return nil, nil
	}
	numQ := dc.NumQuantizers
	if len(codes) != frames*numQ {
		return nil, fmt.Errorf("codes length %d != frames (%d) * num_quantizers (%d)", len(codes), frames, numQ)
	}

	// 1. SplitResidualVectorQuantizer.decode -> channel-major [codebookDim, T]
	hidden := c.decodeQuantizer(codes, frames)

	// 2. pre_conv: causal Conv1d (k=3, 512 -> 1024)
	hidden = causalConv1d(hidden, frames, &w.PreConv)

	// 3. pre_transformer: [C, T] -> [T, C] -> input_proj -> 8L sliding-window -> norm -> output_proj -> [C, T]
	hiddenTC := transposeCTtoTC(hidden, w.PreConv.OutCh, frames)
	inProjOut := make([]float32, frames*dc.HiddenSize)
	w.PreTransformerInputProj.MatMul(inProjOut, hiddenTC, frames)
	transOut, err := c.preTrans.forwardAllNoCache(inProjOut)
	if err != nil {
		return nil, fmt.Errorf("codec pre_transformer: %w", err)
	}
	outProj := make([]float32, frames*dc.LatentDim)
	w.PreTransformerOutputProj.MatMul(outProj, transOut, frames)
	hidden = transposeTCtoCT(outProj, frames, dc.LatentDim)
	curT := frames

	// 4. upsample stages: causal ConvTranspose1d + ConvNeXtBlock
	for i := range w.UpsampleStages {
		stage := &w.UpsampleStages[i]
		hidden, curT = causalConvTranspose1d(hidden, curT, &stage.ConvT)
		hidden = convNeXtBlock(hidden, curT, &stage.ConvNeXt)
	}

	// 5. BigVGAN decoder
	hidden = causalConv1d(hidden, curT, &w.DecoderInitConv)
	for b := range w.DecoderBlocks {
		blk := &w.DecoderBlocks[b]
		hidden = snakeBeta(hidden, blk.Act, curT)
		hidden, curT = causalConvTranspose1d(hidden, curT, &blk.ConvT)
		for u := 0; u < len(blk.Units); u++ {
			unit := &blk.Units[u]
			res := make([]float32, len(hidden))
			copy(res, hidden)
			y := snakeBeta(hidden, unit.Act1, curT)
			y = causalConv1d(y, curT, &unit.Conv1)
			y = snakeBeta(y, unit.Act2, curT)
			y = causalConv1d(y, curT, &unit.Conv2)
			for i := range hidden {
				hidden[i] = res[i] + y[i]
			}
		}
	}
	hidden = snakeBeta(hidden, w.DecoderFinalAct, curT)
	wav := causalConv1d(hidden, curT, &w.DecoderFinalConv)

	for i, v := range wav {
		if v > 1 {
			wav[i] = 1
		} else if v < -1 {
			wav[i] = -1
		}
	}
	return wav, nil
}

func (c *cpuCodec12Hz) decodeQuantizer(codes []int32, frames int) []float32 {
	w := c.w
	numQ := w.Config.NumQuantizers
	cbDim := w.RVQCodebookDim
	outDim := w.RVQOutputDim
	cbSize := w.RVQCodebookSize

	firstQ := make([]float32, cbDim*frames)
	restQ := make([]float32, cbDim*frames)

	for t := 0; t < frames; t++ {
		c0 := int(codes[t*numQ])
		if c0 < 0 {
			c0 = 0
		} else if c0 >= cbSize {
			c0 = cbSize - 1
		}
		row0 := w.RVQFirstCodebook[c0*cbDim : (c0+1)*cbDim]
		for d := 0; d < cbDim; d++ {
			firstQ[d*frames+t] = row0[d]
		}
		for g := 1; g < numQ; g++ {
			cg := int(codes[t*numQ+g])
			if cg < 0 {
				cg = 0
			} else if cg >= cbSize {
				cg = cbSize - 1
			}
			rowg := w.RVQRestCodebooks[g-1][cg*cbDim : (cg+1)*cbDim]
			for d := 0; d < cbDim; d++ {
				restQ[d*frames+t] += rowg[d]
			}
		}
	}

	out := make([]float32, outDim*frames)
	parallelRows(outDim, cbDim*frames, func(start, end int) {
		for oc := start; oc < end; oc++ {
			wf := w.RVQFirstOutProj[oc*cbDim : (oc+1)*cbDim]
			wr := w.RVQRestOutProj[oc*cbDim : (oc+1)*cbDim]
			dst := out[oc*frames : (oc+1)*frames]
			for t := 0; t < frames; t++ {
				var sum float32
				for ic := 0; ic < cbDim; ic++ {
					sum += wf[ic]*firstQ[ic*frames+t] + wr[ic]*restQ[ic*frames+t]
				}
				dst[t] = sum
			}
		}
	})
	return out
}

// causalConv1d applies stride=1 causal Conv1d with left_pad = (kernel - 1) * dilation.
// Input x is [InCh, T], output is [OutCh, T].
func causalConv1d(x []float32, T int, w *Conv1dWeight) []float32 {
	outCh, inCh, K, groups, dil := w.OutCh, w.InCh, w.Kernel, w.Groups, w.Dilation
	if groups <= 0 {
		groups = 1
	}
	if dil <= 0 {
		dil = 1
	}
	inPerGroup := inCh / groups
	outPerGroup := outCh / groups
	leftPad := (K - 1) * dil
	hasBias := len(w.Bias) == outCh
	out := make([]float32, outCh*T)

	parallelRows(outCh, inPerGroup*K*T, func(start, end int) {
		for oc := start; oc < end; oc++ {
			grp := oc / outPerGroup
			inStart := grp * inPerGroup
			dst := out[oc*T : (oc+1)*T]
			var b float32
			if hasBias {
				b = w.Bias[oc]
			}
			for t := 0; t < T; t++ {
				dst[t] = b
			}
			wBase := oc * inPerGroup * K
			for icLocal := 0; icLocal < inPerGroup; icLocal++ {
				src := x[(inStart+icLocal)*T : (inStart+icLocal+1)*T]
				wRow := w.Weight[wBase+icLocal*K : wBase+(icLocal+1)*K]
				for k := 0; k < K; k++ {
					wk := wRow[k]
					shift := k*dil - leftPad
					tStart := 0
					if shift < 0 {
						tStart = -shift
					}
					for t := tStart; t < T; t++ {
						dst[t] += wk * src[t+shift]
					}
				}
			}
		}
	})
	return out
}

// causalConvTranspose1d applies ConvTranspose1d with right_pad = kernel - stride.
// PyTorch weight layout: [InCh, OutCh, Kernel].
// Input x is [InCh, T], output is [OutCh, T * Stride].
func causalConvTranspose1d(x []float32, T int, w *ConvTranspose1dWeight) ([]float32, int) {
	inCh, outCh, K, S := w.InCh, w.OutCh, w.Kernel, w.Stride
	outT := T * S
	hasBias := len(w.Bias) == outCh
	out := make([]float32, outCh*outT)

	parallelRows(outCh, inCh*K*T, func(start, end int) {
		for oc := start; oc < end; oc++ {
			dst := out[oc*outT : (oc+1)*outT]
			if hasBias {
				b := w.Bias[oc]
				for i := 0; i < outT; i++ {
					dst[i] = b
				}
			}
			for ic := 0; ic < inCh; ic++ {
				src := x[ic*T : (ic+1)*T]
				wRow := w.Weight[(ic*outCh+oc)*K : (ic*outCh+oc+1)*K]
				for t := 0; t < T; t++ {
					xv := src[t]
					base := t * S
					kMax := K
					if base+kMax > outT {
						kMax = outT - base
					}
					for k := 0; k < kMax; k++ {
						dst[base+k] += xv * wRow[k]
					}
				}
			}
		}
	})
	return out, outT
}

// convNeXtBlock implements Qwen3TTSTokenizerV2ConvNeXtBlock on [C, T].
func convNeXtBlock(x []float32, T int, w *ConvNeXtBlockWeights) []float32 {
	C := w.DWConv.OutCh
	dw := causalConv1d(x, T, &w.DWConv)
	tc := transposeCTtoTC(dw, C, T)

	// LayerNorm(eps=1e-6) per timestep across C channels
	const eps = 1e-6
	for t := 0; t < T; t++ {
		row := tc[t*C : (t+1)*C]
		var mean float64
		for i := 0; i < C; i++ {
			mean += float64(row[i])
		}
		mean /= float64(C)
		var variance float64
		for i := 0; i < C; i++ {
			d := float64(row[i]) - mean
			variance += d * d
		}
		inv := float32(1.0 / math.Sqrt(variance/float64(C)+eps))
		m32 := float32(mean)
		for i := 0; i < C; i++ {
			row[i] = (row[i]-m32)*inv*w.NormWeight[i] + w.NormBias[i]
		}
	}

	// pwconv1 -> exact GELU -> pwconv2
	midDim := w.PWConv1.Rows
	mid := make([]float32, T*midDim)
	w.PWConv1.MatMul(mid, tc, T)
	for i := range mid {
		mid[i] = geluExactF32(mid[i])
	}
	proj := make([]float32, T*C)
	w.PWConv2.MatMul(proj, mid, T)

	// Scale by gamma, permute back to [C, T], and add residual.
	out := make([]float32, len(x))
	for c := 0; c < C; c++ {
		g := w.Gamma[c]
		off := c * T
		for t := 0; t < T; t++ {
			out[off+t] = x[off+t] + g*proj[t*C+c]
		}
	}
	return out
}

// snakeBeta computes x + (1 / (exp(beta) + 1e-9)) * sin^2(x * exp(alpha)) on [C, T].
func snakeBeta(x []float32, p SnakeBetaParams, T int) []float32 {
	const noDivByZero = 1e-9
	C := len(p.Alpha)
	out := make([]float32, len(x))
	for c := 0; c < C; c++ {
		a := math.Exp(float64(p.Alpha[c]))
		invB := 1.0 / (math.Exp(float64(p.Beta[c])) + noDivByZero)
		off := c * T
		for t := 0; t < T; t++ {
			v := float64(x[off+t])
			s := math.Sin(v * a)
			out[off+t] = float32(v + invB*s*s)
		}
	}
	return out
}

func geluExactF32(x float32) float32 {
	const invSqrt2 = 0.7071067811865475
	xd := float64(x)
	return float32(0.5 * xd * (1.0 + math.Erf(xd*invSqrt2)))
}

func transposeCTtoTC(src []float32, C, T int) []float32 {
	dst := make([]float32, C*T)
	for c := 0; c < C; c++ {
		off := c * T
		for t := 0; t < T; t++ {
			dst[t*C+c] = src[off+t]
		}
	}
	return dst
}

func transposeTCtoCT(src []float32, T, C int) []float32 {
	dst := make([]float32, C*T)
	for t := 0; t < T; t++ {
		off := t * C
		for c := 0; c < C; c++ {
			dst[c*T+t] = src[off+c]
		}
	}
	return dst
}
