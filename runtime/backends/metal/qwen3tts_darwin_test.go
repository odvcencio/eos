//go:build darwin && cgo

package metal

import (
	"math"
	"math/rand"
	"testing"
	"time"
)

func q3tMRand(rng *rand.Rand, n int, scale float32) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = (rng.Float32()*2 - 1) * scale
	}
	return out
}

func q3tMMaxDiff(a, b []float32) float64 {
	if len(a) != len(b) {
		return math.Inf(1)
	}
	m := 0.0
	for i := range a {
		if d := math.Abs(float64(a[i] - b[i])); d > m {
			m = d
		}
	}
	return m
}

func TestQwen3TTSDecoderMetalParity(t *testing.T) {
	rng := rand.New(rand.NewSource(99))
	cfg := Qwen3TTSDecoderConfig{
		VocabSize:             48,
		HiddenSize:            64,
		IntermediateSize:      128,
		NumHiddenLayers:       2,
		NumAttentionHeads:     4,
		NumKeyValueHeads:      2,
		HeadDim:               16,
		MaxPositionEmbeddings: 64,
		RMSNormEps:            1e-6,
		RopeTheta:             10000.0,
	}
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	layers := make([]Qwen3TTSDecoderLayerWeights, cfg.NumHiddenLayers)
	for i := range layers {
		n1 := q3tMRand(rng, cfg.HiddenSize, 0.2)
		n2 := q3tMRand(rng, cfg.HiddenSize, 0.2)
		qn := q3tMRand(rng, cfg.HeadDim, 0.2)
		kn := q3tMRand(rng, cfg.HeadDim, 0.2)
		for j := range n1 {
			n1[j] += 1
			n2[j] += 1
		}
		for j := range qn {
			qn[j] += 1
			kn[j] += 1
		}
		layers[i] = Qwen3TTSDecoderLayerWeights{
			InputLayernorm:         n1,
			QProj:                  Qwen3TTSDecoderLinear{Rows: qDim, Cols: cfg.HiddenSize, F32: q3tMRand(rng, qDim*cfg.HiddenSize, 0.1)},
			KProj:                  Qwen3TTSDecoderLinear{Rows: kvDim, Cols: cfg.HiddenSize, F32: q3tMRand(rng, kvDim*cfg.HiddenSize, 0.1)},
			VProj:                  Qwen3TTSDecoderLinear{Rows: kvDim, Cols: cfg.HiddenSize, F32: q3tMRand(rng, kvDim*cfg.HiddenSize, 0.1)},
			OProj:                  Qwen3TTSDecoderLinear{Rows: cfg.HiddenSize, Cols: qDim, F32: q3tMRand(rng, cfg.HiddenSize*qDim, 0.1)},
			QNorm:                  qn,
			KNorm:                  kn,
			PostAttentionLayernorm: n2,
			GateProj:               Qwen3TTSDecoderLinear{Rows: cfg.IntermediateSize, Cols: cfg.HiddenSize, F32: q3tMRand(rng, cfg.IntermediateSize*cfg.HiddenSize, 0.1)},
			UpProj:                 Qwen3TTSDecoderLinear{Rows: cfg.IntermediateSize, Cols: cfg.HiddenSize, F32: q3tMRand(rng, cfg.IntermediateSize*cfg.HiddenSize, 0.1)},
			DownProj:               Qwen3TTSDecoderLinear{Rows: cfg.HiddenSize, Cols: cfg.IntermediateSize, F32: q3tMRand(rng, cfg.HiddenSize*cfg.IntermediateSize, 0.1)},
		}
	}
	fn := q3tMRand(rng, cfg.HiddenSize, 0.2)
	for j := range fn {
		fn[j] += 1
	}
	lmHead := Qwen3TTSDecoderLinear{Rows: cfg.VocabSize, Cols: cfg.HiddenSize, F32: q3tMRand(rng, cfg.VocabSize*cfg.HiddenSize, 0.15)}
	w := Qwen3TTSDecoderWeights{Layers: layers, FinalNorm: fn, LMHead: lmHead}

	dec, err := NewQwen3TTSDecoderMetal(cfg, w)
	if err != nil {
		t.Fatalf("NewQwen3TTSDecoderMetal: %v", err)
	}
	defer dec.Close()

	// Pure-Go CPU reference for decoder
	cpuStep := func(embeds []float32, startPos int, kCache, vCache [][]float32) ([]float32, []float32) {
		T := len(embeds) / cfg.HiddenSize
		x := append([]float32(nil), embeds...)
		rms := func(in []float32, rows, cols int, wt []float32) []float32 {
			out := make([]float32, rows*cols)
			for r := 0; r < rows; r++ {
				var s float64
				for c := 0; c < cols; c++ {
					v := float64(in[r*cols+c])
					s += v * v
				}
				inv := float32(1.0 / math.Sqrt(s/float64(cols)+float64(cfg.RMSNormEps)))
				for c := 0; c < cols; c++ {
					out[r*cols+c] = in[r*cols+c] * inv * wt[c]
				}
			}
			return out
		}
		lin := func(in []float32, rows int, lw Qwen3TTSDecoderLinear) []float32 {
			out := make([]float32, rows*lw.Rows)
			for r := 0; r < rows; r++ {
				for o := 0; o < lw.Rows; o++ {
					var a float32
					for i := 0; i < lw.Cols; i++ {
						a += in[r*lw.Cols+i] * lw.F32[o*lw.Cols+i]
					}
					out[r*lw.Rows+o] = a
				}
			}
			return out
		}
		rope := func(in []float32, heads int) {
			half := cfg.HeadDim / 2
			for ti := 0; ti < T; ti++ {
				pos := startPos + ti
				for h := 0; h < heads; h++ {
					base := (ti*heads + h) * cfg.HeadDim
					for i := 0; i < half; i++ {
						ang := float64(pos) / math.Pow(cfg.RopeTheta, float64(2*i)/float64(cfg.HeadDim))
						cs, sn := float32(math.Cos(ang)), float32(math.Sin(ang))
						x0, x1 := in[base+i], in[base+i+half]
						in[base+i] = x0*cs - x1*sn
						in[base+i+half] = x0*sn + x1*cs
					}
				}
			}
		}
		hPerKV := cfg.NumAttentionHeads / cfg.NumKeyValueHeads
		scale := 1.0 / math.Sqrt(float64(cfg.HeadDim))
		for li, l := range w.Layers {
			xn := rms(x, T, cfg.HiddenSize, l.InputLayernorm)
			q := lin(xn, T, l.QProj)
			k := lin(xn, T, l.KProj)
			v := lin(xn, T, l.VProj)
			q = rms(q, T*cfg.NumAttentionHeads, cfg.HeadDim, l.QNorm)
			k = rms(k, T*cfg.NumKeyValueHeads, cfg.HeadDim, l.KNorm)
			rope(q, cfg.NumAttentionHeads)
			rope(k, cfg.NumKeyValueHeads)
			kCache[li] = append(kCache[li], k...)
			vCache[li] = append(vCache[li], v...)
			attnOut := make([]float32, T*qDim)
			for qi := 0; qi < T; qi++ {
				qPos := startPos + qi
				for qh := 0; qh < cfg.NumAttentionHeads; qh++ {
					kvh := qh / hPerKV
					sc := make([]float64, qPos+1)
					ms := math.Inf(-1)
					for s := 0; s <= qPos; s++ {
						var dot float64
						for d := 0; d < cfg.HeadDim; d++ {
							dot += float64(q[(qi*cfg.NumAttentionHeads+qh)*cfg.HeadDim+d]) * float64(kCache[li][(s*cfg.NumKeyValueHeads+kvh)*cfg.HeadDim+d])
						}
						sc[s] = dot * scale
						if sc[s] > ms {
							ms = sc[s]
						}
					}
					var se float64
					for s := range sc {
						sc[s] = math.Exp(sc[s] - ms)
						se += sc[s]
					}
					for d := 0; d < cfg.HeadDim; d++ {
						var acc float64
						for s := 0; s <= qPos; s++ {
							acc += (sc[s] / se) * float64(vCache[li][(s*cfg.NumKeyValueHeads+kvh)*cfg.HeadDim+d])
						}
						attnOut[(qi*cfg.NumAttentionHeads+qh)*cfg.HeadDim+d] = float32(acc)
					}
				}
			}
			o := lin(attnOut, T, l.OProj)
			for i := range x {
				x[i] += o[i]
			}
			xn2 := rms(x, T, cfg.HiddenSize, l.PostAttentionLayernorm)
			g := lin(xn2, T, l.GateProj)
			u := lin(xn2, T, l.UpProj)
			for i := range g {
				g[i] = float32((float64(g[i]) / (1.0 + math.Exp(-float64(g[i])))) * float64(u[i]))
			}
			dn := lin(g, T, l.DownProj)
			for i := range x {
				x[i] += dn[i]
			}
		}
		last := rms(x[(T-1)*cfg.HiddenSize:], 1, cfg.HiddenSize, w.FinalNorm)
		logits := lin(last, 1, w.LMHead)
		return logits, last
	}

	prefix := q3tMRand(rng, 5*cfg.HiddenSize, 0.3)
	step1 := q3tMRand(rng, cfg.HiddenSize, 0.3)
	step2 := q3tMRand(rng, cfg.HiddenSize, 0.3)

	kC := make([][]float32, cfg.NumHiddenLayers)
	vC := make([][]float32, cfg.NumHiddenLayers)
	cpuL0, cpuH0 := cpuStep(prefix, 0, kC, vC)
	gpuL0, gpuH0, err := dec.ForwardEmbeddings(prefix, true)
	if err != nil {
		t.Fatalf("ForwardEmbeddings prefill: %v", err)
	}
	if d := q3tMMaxDiff(cpuL0, gpuL0); d > 1e-4 {
		t.Fatalf("prefill logits maxDiff=%g > 1e-4", d)
	}
	if d := q3tMMaxDiff(cpuH0, gpuH0); d > 1e-4 {
		t.Fatalf("prefill hidden maxDiff=%g > 1e-4", d)
	}
	t.Logf("Metal Decoder prefill (T=5): logitsErr=%e, hiddenErr=%e", q3tMMaxDiff(cpuL0, gpuL0), q3tMMaxDiff(cpuH0, gpuH0))

	t0 := time.Now()
	snap, err := dec.Snapshot()
	snapDur := time.Since(t0)
	if err != nil {
		t.Fatalf("Snapshot: %v", err)
	}
	// Advance with divergent step2
	if _, _, err := dec.ForwardEmbeddings(step2, false); err != nil {
		t.Fatalf("divergent step: %v", err)
	}
	// Restore and run step1
	t1 := time.Now()
	if err := dec.Restore(snap); err != nil {
		t.Fatalf("Restore: %v", err)
	}
	restDur := time.Since(t1)
	if dec.SeqLen() != 5 {
		t.Fatalf("SeqLen after Restore=%d, want 5", dec.SeqLen())
	}
	cpuL1, cpuH1 := cpuStep(step1, 5, kC, vC)
	gpuL1, gpuH1, err := dec.ForwardEmbeddings(step1, true)
	if err != nil {
		t.Fatalf("ForwardEmbeddings step1: %v", err)
	}
	if d := q3tMMaxDiff(cpuL1, gpuL1); d > 1e-4 {
		t.Fatalf("restored step1 logits maxDiff=%g > 1e-4", d)
	}
	t.Logf("Metal Decoder Snapshot=%v Restore=%v step1 logitsErr=%e hiddenErr=%e", snapDur, restDur, q3tMMaxDiff(cpuL1, gpuL1), q3tMMaxDiff(cpuH1, gpuH1))

	dec.Reset()
	if dec.SeqLen() != 0 {
		t.Fatalf("SeqLen after Reset=%d, want 0", dec.SeqLen())
	}
}

func TestQwen3TTSCodec12HzMetalParity(t *testing.T) {
	rng := rand.New(rand.NewSource(1234))
	cfg := Qwen3TTSCodec12HzConfig{
		NumQuantizers:     16,
		CodebookSize:      32,
		CodebookDim:       36,
		LatentDim:         20,
		DecoderDim:        64,
		UpsamplingRatios:  []int{2, 2},
		UpsampleRates:     []int{8, 5, 4, 3},
		HiddenSize:        24,
		IntermediateSize:  48,
		NumHiddenLayers:   2,
		NumAttentionHeads: 4,
		NumKeyValueHeads:  2,
		HeadDim:           8,
		RMSNormEps:        1e-5,
		RopeTheta:         10000.0,
		SlidingWindow:     5,
	}
	vqDim := cfg.CodebookDim / 2
	mkLin := func(inD, outD int, bias bool, scale float32) Qwen3TTSLinearWeight {
		l := Qwen3TTSLinearWeight{Weight: q3tMRand(rng, outD*inD, scale)}
		if bias {
			l.Bias = q3tMRand(rng, outD, scale)
		}
		return l
	}
	mkConv := func(inC, outC, k, dil, g int, scale float32) Qwen3TTSConv1dWeight {
		return Qwen3TTSConv1dWeight{Weight: q3tMRand(rng, outC*(inC/g)*k, scale), Bias: q3tMRand(rng, outC, scale), InCh: inC, OutCh: outC, KernelSize: k, Dilation: dil, Groups: g}
	}
	mkTrans := func(inC, outC, k, st int, scale float32) Qwen3TTSConvTranspose1dWeight {
		return Qwen3TTSConvTranspose1dWeight{Weight: q3tMRand(rng, inC*outC*k, scale), Bias: q3tMRand(rng, outC, scale), InCh: inC, OutCh: outC, KernelSize: k, Stride: st}
	}
	mkSnake := func(c int) Qwen3TTSSnakeBetaWeights {
		return Qwen3TTSSnakeBetaWeights{Alpha: q3tMRand(rng, c, 0.5), Beta: q3tMRand(rng, c, 0.5)}
	}
	restCBs := make([][]float32, cfg.NumQuantizers-1)
	for i := range restCBs {
		restCBs[i] = q3tMRand(rng, cfg.CodebookSize*vqDim, 0.3)
	}
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	layers := make([]Qwen3TTSPreTransformerLayerWeights, cfg.NumHiddenLayers)
	for i := range layers {
		n1, n2 := q3tMRand(rng, cfg.HiddenSize, 0.2), q3tMRand(rng, cfg.HiddenSize, 0.2)
		for j := range n1 {
			n1[j] += 1
			n2[j] += 1
		}
		layers[i] = Qwen3TTSPreTransformerLayerWeights{
			InputLayernorm: n1, QProj: mkLin(cfg.HiddenSize, qDim, false, 0.15), KProj: mkLin(cfg.HiddenSize, kvDim, false, 0.15),
			VProj: mkLin(cfg.HiddenSize, kvDim, false, 0.15), OProj: mkLin(qDim, cfg.HiddenSize, false, 0.15),
			SelfAttnLayerScale: q3tMRand(rng, cfg.HiddenSize, 0.2), PostAttentionLayernorm: n2,
			GateProj: mkLin(cfg.HiddenSize, cfg.IntermediateSize, false, 0.15), UpProj: mkLin(cfg.HiddenSize, cfg.IntermediateSize, false, 0.15),
			DownProj: mkLin(cfg.IntermediateSize, cfg.HiddenSize, false, 0.15), MLPLayerScale: q3tMRand(rng, cfg.HiddenSize, 0.2),
		}
	}
	preNorm := q3tMRand(rng, cfg.HiddenSize, 0.2)
	for j := range preNorm {
		preNorm[j] += 1
	}
	upsample := make([]Qwen3TTSUpsampleStageWeights, len(cfg.UpsamplingRatios))
	for i, r := range cfg.UpsamplingRatios {
		nw := q3tMRand(rng, cfg.LatentDim, 0.2)
		for j := range nw {
			nw[j] += 1
		}
		upsample[i] = Qwen3TTSUpsampleStageWeights{
			TransConv: mkTrans(cfg.LatentDim, cfg.LatentDim, r, r, 0.15),
			ConvNeXt: Qwen3TTSConvNeXtWeights{
				DWConv: mkConv(cfg.LatentDim, cfg.LatentDim, 7, 1, cfg.LatentDim, 0.15),
				NormW: nw, NormB: q3tMRand(rng, cfg.LatentDim, 0.1),
				PWConv1: mkLin(cfg.LatentDim, 4*cfg.LatentDim, true, 0.1), PWConv2: mkLin(4*cfg.LatentDim, cfg.LatentDim, true, 0.1),
				Gamma: q3tMRand(rng, cfg.LatentDim, 0.2),
			},
		}
	}
	decBlocks := make([]Qwen3TTSDecoderBlockWeights, len(cfg.UpsampleRates))
	dils := [3]int{1, 3, 9}
	for i, rate := range cfg.UpsampleRates {
		inD, outD := cfg.DecoderDim>>i, cfg.DecoderDim>>(i+1)
		var rus [3]Qwen3TTSResidualUnitWeights
		for rIdx, dil := range dils {
			rus[rIdx] = Qwen3TTSResidualUnitWeights{Act1: mkSnake(outD), Conv1: mkConv(outD, outD, 7, dil, 1, 0.08), Act2: mkSnake(outD), Conv2: mkConv(outD, outD, 1, 1, 1, 0.08)}
		}
		decBlocks[i] = Qwen3TTSDecoderBlockWeights{Act: mkSnake(inD), TransConv: mkTrans(inD, outD, 2*rate, rate, 0.1), ResUnits: rus}
	}
	outCh := cfg.DecoderDim >> len(cfg.UpsampleRates)
	w := Qwen3TTSCodec12HzWeights{
		Config: cfg,
		RVQFirst: Qwen3TTSRVQWeights{Codebooks: [][]float32{q3tMRand(rng, cfg.CodebookSize*vqDim, 0.3)}, OutputProj: q3tMRand(rng, cfg.CodebookDim*vqDim, 0.15)},
		RVQRest: Qwen3TTSRVQWeights{Codebooks: restCBs, OutputProj: q3tMRand(rng, cfg.CodebookDim*vqDim, 0.15)},
		PreConv: mkConv(cfg.CodebookDim, cfg.LatentDim, 3, 1, 1, 0.15),
		PreTransformer: Qwen3TTSPreTransformerWeights{InputProj: mkLin(cfg.LatentDim, cfg.HiddenSize, true, 0.15), Layers: layers, Norm: preNorm, OutputProj: mkLin(cfg.HiddenSize, cfg.LatentDim, true, 0.15)},
		Upsample: upsample, DecoderInConv: mkConv(cfg.LatentDim, cfg.DecoderDim, 7, 1, 1, 0.08), DecoderBlocks: decBlocks,
		DecoderAct: mkSnake(outCh), DecoderOutConv: mkConv(outCh, 1, 7, 1, 1, 0.3),
	}
	frames := 9
	codes := make([]int32, frames*cfg.NumQuantizers)
	for i := range codes {
		codes[i] = int32(rng.Intn(cfg.CodebookSize))
	}

	codec, err := NewQwen3TTSCodec12HzMetal(w)
	if err != nil {
		t.Fatalf("NewQwen3TTSCodec12HzMetal: %v", err)
	}
	defer codec.Close()

	// Warmup
	if _, err := codec.Decode(codes, frames); err != nil {
		t.Fatalf("Metal Decode warmup: %v", err)
	}
	t0 := time.Now()
	gpu, err := codec.Decode(codes, frames)
	dur := time.Since(t0)
	if err != nil {
		t.Fatalf("Metal Decode: %v", err)
	}
	cpu := q3tMCPURefDecode(w, codes, frames)
	diff := q3tMMaxDiff(cpu, gpu)
	t.Logf("Qwen3TTSCodec12Hz Metal vs CPU parity (frames=%d, outSamples=%d): maxAbsErr=%e, time=%v", frames, len(gpu), diff, dur)
	if diff > 1e-4 {
		t.Fatalf("Metal codec parity failed: maxAbsErr=%g > 1e-4", diff)
	}
}

func q3tMCPURefDecode(w Qwen3TTSCodec12HzWeights, codes []int32, frames int) []float32 {
	cfg := w.Config
	vqDim := cfg.CodebookDim / 2
	quant := make([]float32, cfg.CodebookDim*frames)
	q0 := make([]float32, vqDim*frames)
	for t := 0; t < frames; t++ {
		c := int(codes[t*cfg.NumQuantizers])
		for d := 0; d < vqDim; d++ {
			q0[d*frames+t] = w.RVQFirst.Codebooks[0][c*vqDim+d]
		}
	}
	for oc := 0; oc < cfg.CodebookDim; oc++ {
		for t := 0; t < frames; t++ {
			var acc float32
			for ic := 0; ic < vqDim; ic++ {
				acc += w.RVQFirst.OutputProj[oc*vqDim+ic] * q0[ic*frames+t]
			}
			quant[oc*frames+t] += acc
		}
	}
	qr := make([]float32, vqDim*frames)
	for t := 0; t < frames; t++ {
		for q := 1; q < cfg.NumQuantizers; q++ {
			c := int(codes[t*cfg.NumQuantizers+q])
			for d := 0; d < vqDim; d++ {
				qr[d*frames+t] += w.RVQRest.Codebooks[q-1][c*vqDim+d]
			}
		}
	}
	for oc := 0; oc < cfg.CodebookDim; oc++ {
		for t := 0; t < frames; t++ {
			var acc float32
			for ic := 0; ic < vqDim; ic++ {
				acc += w.RVQRest.OutputProj[oc*vqDim+ic] * qr[ic*frames+t]
			}
			quant[oc*frames+t] += acc
		}
	}
	causalConv := func(x []float32, T int, c Qwen3TTSConv1dWeight) []float32 {
		g, dil := c.Groups, c.Dilation
		if g <= 0 { g = 1 }
		if dil <= 0 { dil = 1 }
		inPerG, outPerG := c.InCh/g, c.OutCh/g
		padLeft := (c.KernelSize - 1) * dil
		out := make([]float32, c.OutCh*T)
		for oc := 0; oc < c.OutCh; oc++ {
			grp := oc / outPerG
			for t := 0; t < T; t++ {
				var acc float32
				if len(c.Bias) > 0 { acc = c.Bias[oc] }
				for ic := 0; ic < inPerG; ic++ {
					srcC := grp*inPerG + ic
					for k := 0; k < c.KernelSize; k++ {
						if it := t - padLeft + k*dil; it >= 0 && it < T {
							acc += c.Weight[(oc*inPerG+ic)*c.KernelSize+k] * x[srcC*T+it]
						}
					}
				}
				out[oc*T+t] = acc
			}
		}
		return out
	}
	causalTrans := func(x []float32, inT int, c Qwen3TTSConvTranspose1dWeight) ([]float32, int) {
		outT := (inT-1)*c.Stride + c.KernelSize - (c.KernelSize - c.Stride)
		out := make([]float32, c.OutCh*outT)
		for oc := 0; oc < c.OutCh; oc++ {
			if len(c.Bias) > 0 {
				for t := 0; t < outT; t++ { out[oc*outT+t] = c.Bias[oc] }
			}
		}
		for ic := 0; ic < c.InCh; ic++ {
			for t := 0; t < inT; t++ {
				xv := x[ic*inT+t]
				for oc := 0; oc < c.OutCh; oc++ {
					for k := 0; k < c.KernelSize; k++ {
						if ot := t*c.Stride + k; ot < outT {
							out[oc*outT+ot] += xv * c.Weight[(ic*c.OutCh+oc)*c.KernelSize+k]
						}
					}
				}
			}
		}
		return out, outT
	}
	tr := func(x []float32, r, c int) []float32 {
		out := make([]float32, r*c)
		for i := 0; i < r; i++ {
			for j := 0; j < c; j++ { out[j*r+i] = x[i*c+j] }
		}
		return out
	}
	lin := func(x []float32, T, inD, outD int, l Qwen3TTSLinearWeight) []float32 {
		out := make([]float32, T*outD)
		for t := 0; t < T; t++ {
			for o := 0; o < outD; o++ {
				var a float32
				if len(l.Bias) > 0 { a = l.Bias[o] }
				for i := 0; i < inD; i++ { a += x[t*inD+i] * l.Weight[o*inD+i] }
				out[t*outD+o] = a
			}
		}
		return out
	}
	rms := func(x []float32, T, C int, wt []float32, eps float32) []float32 {
		out := make([]float32, T*C)
		for t := 0; t < T; t++ {
			var s float64
			for c := 0; c < C; c++ { v := float64(x[t*C+c]); s += v * v }
			inv := float32(1.0 / math.Sqrt(s/float64(C)+float64(eps)))
			for c := 0; c < C; c++ { out[t*C+c] = x[t*C+c] * inv * wt[c] }
		}
		return out
	}
	ln := func(x []float32, T, C int, wt, bt []float32, eps float32) []float32 {
		out := make([]float32, T*C)
		for t := 0; t < T; t++ {
			var sum float64
			for c := 0; c < C; c++ { sum += float64(x[t*C+c]) }
			mean := sum / float64(C)
			var vs float64
			for c := 0; c < C; c++ { d := float64(x[t*C+c]) - mean; vs += d * d }
			inv := float32(1.0 / math.Sqrt(vs/float64(C)+float64(eps)))
			for c := 0; c < C; c++ { out[t*C+c] = (x[t*C+c]-float32(mean))*inv*wt[c] + bt[c] }
		}
		return out
	}
	rope := func(x []float32, T, heads, hd int, theta float64) {
		half := hd / 2
		for t := 0; t < T; t++ {
			for h := 0; h < heads; h++ {
				base := (t*heads + h) * hd
				for i := 0; i < half; i++ {
					ang := float64(t) / math.Pow(theta, float64(2*i)/float64(hd))
					cs, sn := float32(math.Cos(ang)), float32(math.Sin(ang))
					x0, x1 := x[base+i], x[base+i+half]
					x[base+i], x[base+i+half] = x0*cs-x1*sn, x0*sn+x1*cs
				}
			}
		}
	}
	snake := func(x []float32, C, T int, s Qwen3TTSSnakeBetaWeights) []float32 {
		out := make([]float32, len(x))
		for c := 0; c < C; c++ {
			a, invB := math.Exp(float64(s.Alpha[c])), 1.0/(math.Exp(float64(s.Beta[c]))+1e-9)
			for t := 0; t < T; t++ {
				v := float64(x[c*T+t])
				sn := math.Sin(v * a)
				out[c*T+t] = float32(v + invB*sn*sn)
			}
		}
		return out
	}

	h := tr(causalConv(quant, frames, w.PreConv), cfg.LatentDim, frames)
	h = lin(h, frames, cfg.LatentDim, cfg.HiddenSize, w.PreTransformer.InputProj)
	qDim, kvDim := cfg.NumAttentionHeads*cfg.HeadDim, cfg.NumKeyValueHeads*cfg.HeadDim
	hPerKV := cfg.NumAttentionHeads / cfg.NumKeyValueHeads
	scale := 1.0 / math.Sqrt(float64(cfg.HeadDim))
	for _, l := range w.PreTransformer.Layers {
		xn := rms(h, frames, cfg.HiddenSize, l.InputLayernorm, cfg.RMSNormEps)
		q, k, v := lin(xn, frames, cfg.HiddenSize, qDim, l.QProj), lin(xn, frames, cfg.HiddenSize, kvDim, l.KProj), lin(xn, frames, cfg.HiddenSize, kvDim, l.VProj)
		rope(q, frames, cfg.NumAttentionHeads, cfg.HeadDim, cfg.RopeTheta)
		rope(k, frames, cfg.NumKeyValueHeads, cfg.HeadDim, cfg.RopeTheta)
		ao := make([]float32, frames*qDim)
		for qi := 0; qi < frames; qi++ {
			kMin := 0
			if cfg.SlidingWindow > 0 && qi+1 > cfg.SlidingWindow { kMin = qi + 1 - cfg.SlidingWindow }
			for qh := 0; qh < cfg.NumAttentionHeads; qh++ {
				kvh := qh / hPerKV
				sc := make([]float64, qi-kMin+1)
				ms := math.Inf(-1)
				for s := kMin; s <= qi; s++ {
					var dot float64
					for d := 0; d < cfg.HeadDim; d++ { dot += float64(q[(qi*cfg.NumAttentionHeads+qh)*cfg.HeadDim+d]) * float64(k[(s*cfg.NumKeyValueHeads+kvh)*cfg.HeadDim+d]) }
					sc[s-kMin] = dot * scale
					if sc[s-kMin] > ms { ms = sc[s-kMin] }
				}
				var se float64
				for i := range sc { sc[i] = math.Exp(sc[i] - ms); se += sc[i] }
				for d := 0; d < cfg.HeadDim; d++ {
					var acc float64
					for s := kMin; s <= qi; s++ { acc += (sc[s-kMin] / se) * float64(v[(s*cfg.NumKeyValueHeads+kvh)*cfg.HeadDim+d]) }
					ao[(qi*cfg.NumAttentionHeads+qh)*cfg.HeadDim+d] = float32(acc)
				}
			}
		}
		o := lin(ao, frames, qDim, cfg.HiddenSize, l.OProj)
		for t := 0; t < frames; t++ {
			for c := 0; c < cfg.HiddenSize; c++ { h[t*cfg.HiddenSize+c] += l.SelfAttnLayerScale[c] * o[t*cfg.HiddenSize+c] }
		}
		xn2 := rms(h, frames, cfg.HiddenSize, l.PostAttentionLayernorm, cfg.RMSNormEps)
		g, u := lin(xn2, frames, cfg.HiddenSize, cfg.IntermediateSize, l.GateProj), lin(xn2, frames, cfg.HiddenSize, cfg.IntermediateSize, l.UpProj)
		mid := make([]float32, len(g))
		for i := range mid { mid[i] = float32((float64(g[i]) / (1.0 + math.Exp(-float64(g[i])))) * float64(u[i])) }
		dn := lin(mid, frames, cfg.IntermediateSize, cfg.HiddenSize, l.DownProj)
		for t := 0; t < frames; t++ {
			for c := 0; c < cfg.HiddenSize; c++ { h[t*cfg.HiddenSize+c] += l.MLPLayerScale[c] * dn[t*cfg.HiddenSize+c] }
		}
	}
	h = tr(lin(rms(h, frames, cfg.HiddenSize, w.PreTransformer.Norm, cfg.RMSNormEps), frames, cfg.HiddenSize, cfg.LatentDim, w.PreTransformer.OutputProj), frames, cfg.LatentDim)
	curT := frames
	for _, st := range w.Upsample {
		h, curT = causalTrans(h, curT, st.TransConv)
		res := h
		dw := ln(tr(causalConv(h, curT, st.ConvNeXt.DWConv), cfg.LatentDim, curT), curT, cfg.LatentDim, st.ConvNeXt.NormW, st.ConvNeXt.NormB, 1e-6)
		p1 := lin(dw, curT, cfg.LatentDim, 4*cfg.LatentDim, st.ConvNeXt.PWConv1)
		for i := range p1 { v := float64(p1[i]); p1[i] = float32(0.5 * v * (1.0 + math.Erf(v/math.Sqrt2))) }
		p2 := lin(p1, curT, 4*cfg.LatentDim, cfg.LatentDim, st.ConvNeXt.PWConv2)
		resT := tr(res, cfg.LatentDim, curT)
		for t := 0; t < curT; t++ {
			for c := 0; c < cfg.LatentDim; c++ { resT[t*cfg.LatentDim+c] += st.ConvNeXt.Gamma[c] * p2[t*cfg.LatentDim+c] }
		}
		h = tr(resT, curT, cfg.LatentDim)
	}
	h = causalConv(h, curT, w.DecoderInConv)
	for i, blk := range w.DecoderBlocks {
		inD, outD := cfg.DecoderDim>>i, cfg.DecoderDim>>(i+1)
		h = snake(h, inD, curT, blk.Act)
		h, curT = causalTrans(h, curT, blk.TransConv)
		for _, ru := range blk.ResUnits {
			res := h
			y := causalConv(snake(causalConv(snake(h, outD, curT, ru.Act1), curT, ru.Conv1), outD, curT, ru.Act2), curT, ru.Conv2)
			for j := range y { y[j] += res[j] }
			h = y
		}
	}
	h = causalConv(snake(h, cfg.DecoderDim>>len(cfg.UpsampleRates), curT, w.DecoderAct), curT, w.DecoderOutConv)
	for i := range h {
		if h[i] < -1 { h[i] = -1 }
		if h[i] > 1 { h[i] = 1 }
	}
	return h
}
