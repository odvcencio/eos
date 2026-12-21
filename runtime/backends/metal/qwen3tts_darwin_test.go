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

func q3tMQuantizeQ8(f32 []float32, rows, cols, groupSize int) (Qwen3TTSDecoderLinear, []float32) {
	gpr := (cols + groupSize - 1) / groupSize
	q := make([]int8, rows*cols)
	sc := make([]float32, rows*gpr)
	deq := make([]float32, rows*cols)
	for r := 0; r < rows; r++ {
		for g := 0; g < gpr; g++ {
			c0 := g * groupSize
			c1 := c0 + groupSize
			if c1 > cols {
				c1 = cols
			}
			var maxAbs float32
			for c := c0; c < c1; c++ {
				if v := float32(math.Abs(float64(f32[r*cols+c]))); v > maxAbs {
					maxAbs = v
				}
			}
			s := maxAbs / 127.0
			if s == 0 {
				s = 1.0
			}
			sc[r*gpr+g] = s
			inv := 1.0 / s
			for c := c0; c < c1; c++ {
				v := int(math.Round(float64(f32[r*cols+c] * inv)))
				if v > 127 {
					v = 127
				}
				if v < -127 {
					v = -127
				}
				q[r*cols+c] = int8(v)
				deq[r*cols+c] = float32(v) * s
			}
		}
	}
	return Qwen3TTSDecoderLinear{
		Rows: rows, Cols: cols, Format: "q8", GroupSize: groupSize, Q8: q, Scales: sc,
	}, deq
}

func q3tMQuantizeQ4(f32 []float32, rows, cols, groupSize int) (Qwen3TTSDecoderLinear, []float32) {
	bpr := (cols + 1) >> 1
	gpr := (cols + groupSize - 1) / groupSize
	q := make([]byte, rows*bpr)
	sc := make([]float32, rows*gpr)
	deq := make([]float32, rows*cols)
	for r := 0; r < rows; r++ {
		for g := 0; g < gpr; g++ {
			c0 := g * groupSize
			c1 := c0 + groupSize
			if c1 > cols {
				c1 = cols
			}
			var maxAbs float32
			for c := c0; c < c1; c++ {
				if v := float32(math.Abs(float64(f32[r*cols+c]))); v > maxAbs {
					maxAbs = v
				}
			}
			s := maxAbs / 7.0
			if s == 0 {
				s = 1.0
			}
			sc[r*gpr+g] = s
			inv := 1.0 / s
			for c := c0; c < c1; c++ {
				nib := int(math.Round(float64(f32[r*cols+c]*inv))) + 8
				if nib < 0 {
					nib = 0
				}
				if nib > 15 {
					nib = 15
				}
				bi := r*bpr + (c >> 1)
				if (c & 1) == 0 {
					q[bi] = (q[bi] & 0xF0) | byte(nib)
				} else {
					q[bi] = (q[bi] & 0x0F) | byte(nib<<4)
				}
				deq[r*cols+c] = float32(nib-8) * s
			}
		}
	}
	return Qwen3TTSDecoderLinear{
		Rows: rows, Cols: cols, Format: "q4", GroupSize: groupSize, Q4: q, Scales: sc,
	}, deq
}

func q3tMMakeQuantLinear(f32 []float32, rows, cols int, format string, groupSize int) (Qwen3TTSDecoderLinear, []float32) {
	switch format {
	case "q8":
		gs := groupSize
		if gs <= 0 {
			gs = cols
		}
		return q3tMQuantizeQ8(f32, rows, cols, gs)
	case "q4":
		gs := groupSize
		if gs <= 0 {
			gs = cols
		}
		return q3tMQuantizeQ4(f32, rows, cols, gs)
	default:
		cp := append([]float32(nil), f32...)
		return Qwen3TTSDecoderLinear{Rows: rows, Cols: cols, Format: "f32", F32: cp}, cp
	}
}

func q3tMCPUForwardDecoder(cfg Qwen3TTSDecoderConfig, w Qwen3TTSDecoderWeights, embeds []float32, startPos int, kCache, vCache [][]float32) ([]float32, []float32) {
	T := len(embeds) / cfg.HiddenSize
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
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
				g := float32(1.0)
				if len(wt) > 0 {
					g = wt[c]
				}
				out[r*cols+c] = in[r*cols+c] * inv * g
			}
		}
		return out
	}
	lin := func(in []float32, rows int, lw Qwen3TTSDecoderLinear) []float32 {
		out := make([]float32, rows*lw.Rows)
		for r := 0; r < rows; r++ {
			for o := 0; o < lw.Rows; o++ {
				var a float32
				if len(lw.Bias) > 0 {
					a = lw.Bias[o]
				}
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
		if len(l.QNorm) > 0 {
			q = rms(q, T*cfg.NumAttentionHeads, cfg.HeadDim, l.QNorm)
		}
		if len(l.KNorm) > 0 {
			k = rms(k, T*cfg.NumKeyValueHeads, cfg.HeadDim, l.KNorm)
		}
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
	var logits []float32
	if !w.LMHead.isEmpty() {
		logits = lin(last, 1, w.LMHead)
	}
	return logits, last
}

func TestQwen3TTSDecoderMetalQuantAndBench(t *testing.T) {
	cases := []struct {
		name      string
		format    string
		groupSize int
	}{
		{"f32", "f32", 0},
		{"q8_perrow", "q8", 0},
		{"q8_g32", "q8", 32},
		{"q4_perrow", "q4", 0},
		{"q4_g32", "q4", 32},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(777))
			cfg := Qwen3TTSDecoderConfig{
				VocabSize:             64,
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
			gLayers := make([]Qwen3TTSDecoderLayerWeights, cfg.NumHiddenLayers)
			rLayers := make([]Qwen3TTSDecoderLayerWeights, cfg.NumHiddenLayers)
			mkPair := func(rows, cols int, scale float32) (Qwen3TTSDecoderLinear, Qwen3TTSDecoderLinear) {
				f := q3tMRand(rng, rows*cols, scale)
				b := q3tMRand(rng, rows, 0.05)
				ql, deq := q3tMMakeQuantLinear(f, rows, cols, tc.format, tc.groupSize)
				ql.Bias = b
				return ql, Qwen3TTSDecoderLinear{Rows: rows, Cols: cols, Format: "f32", F32: deq, Bias: b}
			}
			for i := range gLayers {
				n1, n2 := q3tMRand(rng, cfg.HiddenSize, 0.2), q3tMRand(rng, cfg.HiddenSize, 0.2)
				qn, kn := q3tMRand(rng, cfg.HeadDim, 0.2), q3tMRand(rng, cfg.HeadDim, 0.2)
				for j := range n1 {
					n1[j] += 1
					n2[j] += 1
				}
				for j := range qn {
					qn[j] += 1
					kn[j] += 1
				}
				qg, qr := mkPair(qDim, cfg.HiddenSize, 0.1)
				kg, kr := mkPair(kvDim, cfg.HiddenSize, 0.1)
				vg, vr := mkPair(kvDim, cfg.HiddenSize, 0.1)
				og, or := mkPair(cfg.HiddenSize, qDim, 0.1)
				gg, gr := mkPair(cfg.IntermediateSize, cfg.HiddenSize, 0.1)
				ug, ur := mkPair(cfg.IntermediateSize, cfg.HiddenSize, 0.1)
				dg, dr := mkPair(cfg.HiddenSize, cfg.IntermediateSize, 0.1)
				gLayers[i] = Qwen3TTSDecoderLayerWeights{
					InputLayernorm: n1, QProj: qg, KProj: kg, VProj: vg, OProj: og,
					QNorm: qn, KNorm: kn, PostAttentionLayernorm: n2,
					GateProj: gg, UpProj: ug, DownProj: dg,
				}
				rLayers[i] = Qwen3TTSDecoderLayerWeights{
					InputLayernorm: n1, QProj: qr, KProj: kr, VProj: vr, OProj: or,
					QNorm: qn, KNorm: kn, PostAttentionLayernorm: n2,
					GateProj: gr, UpProj: ur, DownProj: dr,
				}
			}
			fn := q3tMRand(rng, cfg.HiddenSize, 0.2)
			for j := range fn {
				fn[j] += 1
			}
			lmg, lmr := mkPair(cfg.VocabSize, cfg.HiddenSize, 0.15)
			dec, err := NewQwen3TTSDecoderMetal(cfg, Qwen3TTSDecoderWeights{Layers: gLayers, FinalNorm: fn, LMHead: lmg})
			if err != nil {
				t.Fatalf("NewQwen3TTSDecoderMetal: %v", err)
			}
			defer dec.Close()
			refW := Qwen3TTSDecoderWeights{Layers: rLayers, FinalNorm: fn, LMHead: lmr}
			kC, vC := make([][]float32, cfg.NumHiddenLayers), make([][]float32, cfg.NumHiddenLayers)
			prefill := q3tMRand(rng, 5*cfg.HiddenSize, 0.3)
			refL0, refH0 := q3tMCPUForwardDecoder(cfg, refW, prefill, 0, kC, vC)
			gpuL0, gpuH0, err := dec.ForwardEmbeddings(prefill, true)
			if err != nil {
				t.Fatalf("prefill: %v", err)
			}
			if d := q3tMMaxDiff(refL0, gpuL0); d > 1e-4 {
				t.Fatalf("prefill logits maxDiff=%g > 1e-4", d)
			}
			if d := q3tMMaxDiff(refH0, gpuH0); d > 1e-4 {
				t.Fatalf("prefill hidden maxDiff=%g > 1e-4", d)
			}
			step := q3tMRand(rng, cfg.HiddenSize, 0.3)
			refL1, refH1 := q3tMCPUForwardDecoder(cfg, refW, step, 5, kC, vC)
			gpuL1, gpuH1, err := dec.ForwardEmbeddings(step, true)
			if err != nil {
				t.Fatalf("decode T=1: %v", err)
			}
			if d := q3tMMaxDiff(refL1, gpuL1); d > 1e-4 {
				t.Fatalf("decode T=1 logits maxDiff=%g > 1e-4", d)
			}
			if d := q3tMMaxDiff(refH1, gpuH1); d > 1e-4 {
				t.Fatalf("decode T=1 hidden maxDiff=%g > 1e-4", d)
			}
			t.Logf("%s: prefill(T=5) logitsErr=%e hiddenErr=%e | decode(T=1) logitsErr=%e hiddenErr=%e",
				tc.name, q3tMMaxDiff(refL0, gpuL0), q3tMMaxDiff(refH0, gpuH0), q3tMMaxDiff(refL1, gpuL1), q3tMMaxDiff(refH1, gpuH1))
		})
	}

	// Quick realistic decode T=1 bench (4 layers, H=1024, I=3072, qH=16, kvH=8, hd=128, V=3072).
	for _, tc := range []struct {
		format    string
		groupSize int
	}{
		{"f32", 0},
		{"q8", 0},
		{"q4", 128},
	} {
		rng := rand.New(rand.NewSource(42))
		cfg := Qwen3TTSDecoderConfig{
			VocabSize:             3072,
			HiddenSize:            1024,
			IntermediateSize:      3072,
			NumHiddenLayers:       4,
			NumAttentionHeads:     16,
			NumKeyValueHeads:      8,
			HeadDim:               128,
			MaxPositionEmbeddings: 128,
			RMSNormEps:            1e-6,
			RopeTheta:             1000000.0,
		}
		qDim := cfg.NumAttentionHeads * cfg.HeadDim
		kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
		mkL := func(rows, cols int) Qwen3TTSDecoderLinear {
			ql, _ := q3tMMakeQuantLinear(q3tMRand(rng, rows*cols, 0.05), rows, cols, tc.format, tc.groupSize)
			return ql
		}
		layers := make([]Qwen3TTSDecoderLayerWeights, cfg.NumHiddenLayers)
		for i := range layers {
			onesH := make([]float32, cfg.HiddenSize)
			onesD := make([]float32, cfg.HeadDim)
			for j := range onesH {
				onesH[j] = 1
			}
			for j := range onesD {
				onesD[j] = 1
			}
			layers[i] = Qwen3TTSDecoderLayerWeights{
				InputLayernorm: onesH, QProj: mkL(qDim, cfg.HiddenSize), KProj: mkL(kvDim, cfg.HiddenSize),
				VProj: mkL(kvDim, cfg.HiddenSize), OProj: mkL(cfg.HiddenSize, qDim),
				QNorm: onesD, KNorm: onesD, PostAttentionLayernorm: onesH,
				GateProj: mkL(cfg.IntermediateSize, cfg.HiddenSize), UpProj: mkL(cfg.IntermediateSize, cfg.HiddenSize),
				DownProj: mkL(cfg.HiddenSize, cfg.IntermediateSize),
			}
		}
		fn := make([]float32, cfg.HiddenSize)
		for j := range fn {
			fn[j] = 1
		}
		dec, err := NewQwen3TTSDecoderMetal(cfg, Qwen3TTSDecoderWeights{
			Layers: layers, FinalNorm: fn, LMHead: mkL(cfg.VocabSize, cfg.HiddenSize),
		})
		if err != nil {
			t.Fatalf("bench decoder %s: %v", tc.format, err)
		}
		step := q3tMRand(rng, cfg.HiddenSize, 0.2)
		for i := 0; i < 3; i++ {
			if _, _, err := dec.ForwardEmbeddings(step, true); err != nil {
				dec.Close()
				t.Fatalf("warmup %s: %v", tc.format, err)
			}
		}
		iters := 20
		t0 := time.Now()
		for i := 0; i < iters; i++ {
			if _, _, err := dec.ForwardEmbeddings(step, true); err != nil {
				dec.Close()
				t.Fatalf("bench %s: %v", tc.format, err)
			}
		}
		dur := time.Since(t0) / time.Duration(iters)
		dec.Close()
		t.Logf("BENCH Decoder 4L (H=1024,I=3072,V=3072) %s g=%d: %.3f ms/step", tc.format, tc.groupSize, float64(dur.Microseconds())/1000.0)
	}
}

func TestQwen3TTSCodePredictorMetalParityAndBench(t *testing.T) {
	// Parity tests: f32, q8, q4 (with SmallToMTPProj where TalkerHiddenSize != HiddenSize) + nil proj.
	cases := []struct {
		name      string
		format    string
		groupSize int
		useProj   bool
		talkerH   int
		hidden    int
	}{
		{"f32_proj", "f32", 0, true, 96, 64},
		{"q8_proj", "q8", 0, true, 96, 64},
		{"q4_proj", "q4", 32, true, 96, 64},
		{"f32_noproj", "f32", 0, false, 64, 64},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(2026))
			cfg := Qwen3TTSCodePredictorConfig{
				TalkerHiddenSize:  tc.talkerH,
				HiddenSize:        tc.hidden,
				IntermediateSize:  128,
				NumHiddenLayers:   2,
				NumAttentionHeads: 4,
				NumKeyValueHeads:  2,
				HeadDim:           16,
				VocabSize:         48,
				NumSubCodes:       15,
				RMSNormEps:        1e-6,
				RopeTheta:         10000.0,
			}
			talkerVocab := 96 // intentionally > cfg.VocabSize
			qDim := cfg.NumAttentionHeads * cfg.HeadDim
			kvDim := cfg.NumKeyValueHeads * cfg.HeadDim

			mkPair := func(rows, cols int, scale float32, withBias bool) (Qwen3TTSDecoderLinear, Qwen3TTSDecoderLinear) {
				f := q3tMRand(rng, rows*cols, scale)
				var b []float32
				if withBias {
					b = q3tMRand(rng, rows, 0.05)
				}
				ql, deq := q3tMMakeQuantLinear(f, rows, cols, tc.format, tc.groupSize)
				ql.Bias = b
				return ql, Qwen3TTSDecoderLinear{Rows: rows, Cols: cols, Format: "f32", F32: deq, Bias: b}
			}

			talkerEmbed := q3tMRand(rng, talkerVocab*cfg.TalkerHiddenSize, 0.25)
			cpEmbeds := make([][]float32, cfg.NumSubCodes)
			for g := 0; g < cfg.NumSubCodes; g++ {
				cpEmbeds[g] = q3tMRand(rng, cfg.VocabSize*cfg.TalkerHiddenSize, 0.25)
			}
			var projPtr *Qwen3TTSDecoderLinear
			var projRef *Qwen3TTSDecoderLinear
			if tc.useProj {
				pg, pr := mkPair(cfg.HiddenSize, cfg.TalkerHiddenSize, 0.12, true)
				projPtr = &pg
				projRef = &pr
			}

			gLayers := make([]Qwen3TTSDecoderLayerWeights, cfg.NumHiddenLayers)
			rLayers := make([]Qwen3TTSDecoderLayerWeights, cfg.NumHiddenLayers)
			for i := range gLayers {
				n1, n2 := q3tMRand(rng, cfg.HiddenSize, 0.2), q3tMRand(rng, cfg.HiddenSize, 0.2)
				qn, kn := q3tMRand(rng, cfg.HeadDim, 0.2), q3tMRand(rng, cfg.HeadDim, 0.2)
				for j := range n1 {
					n1[j] += 1
					n2[j] += 1
				}
				for j := range qn {
					qn[j] += 1
					kn[j] += 1
				}
				qg, qr := mkPair(qDim, cfg.HiddenSize, 0.12, false)
				kg, kr := mkPair(kvDim, cfg.HiddenSize, 0.12, false)
				vg, vr := mkPair(kvDim, cfg.HiddenSize, 0.12, false)
				og, or := mkPair(cfg.HiddenSize, qDim, 0.12, false)
				gg, gr := mkPair(cfg.IntermediateSize, cfg.HiddenSize, 0.12, false)
				ug, ur := mkPair(cfg.IntermediateSize, cfg.HiddenSize, 0.12, false)
				dg, dr := mkPair(cfg.HiddenSize, cfg.IntermediateSize, 0.12, false)
				gLayers[i] = Qwen3TTSDecoderLayerWeights{
					InputLayernorm: n1, QProj: qg, KProj: kg, VProj: vg, OProj: og,
					QNorm: qn, KNorm: kn, PostAttentionLayernorm: n2,
					GateProj: gg, UpProj: ug, DownProj: dg,
				}
				rLayers[i] = Qwen3TTSDecoderLayerWeights{
					InputLayernorm: n1, QProj: qr, KProj: kr, VProj: vr, OProj: or,
					QNorm: qn, KNorm: kn, PostAttentionLayernorm: n2,
					GateProj: gr, UpProj: ur, DownProj: dr,
				}
			}
			fn := q3tMRand(rng, cfg.HiddenSize, 0.2)
			for j := range fn {
				fn[j] += 1
			}
			gLM := make([]Qwen3TTSDecoderLinear, cfg.NumSubCodes)
			rLM := make([]Qwen3TTSDecoderLinear, cfg.NumSubCodes)
			for g := 0; g < cfg.NumSubCodes; g++ {
				gLM[g], rLM[g] = mkPair(cfg.VocabSize, cfg.HiddenSize, 0.2, false)
			}

			cp, err := NewQwen3TTSCodePredictorMetal(cfg, Qwen3TTSCodePredictorWeights{
				TalkerCodecEmbed: talkerEmbed,
				CPCodecEmbeds:    cpEmbeds,
				SmallToMTPProj:   projPtr,
				Layers:           gLayers,
				FinalNorm:        fn,
				LMHeads:          gLM,
			})
			if err != nil {
				t.Fatalf("NewQwen3TTSCodePredictorMetal: %v", err)
			}
			defer cp.Close()

			pastHidden := q3tMRand(rng, cfg.TalkerHiddenSize, 0.35)
			code0 := int32(73) // intentionally >= cfg.VocabSize to test talkerVocab

			// Pure-Go greedy reference.
			projVec := func(src []float32) []float32 {
				if projRef == nil {
					return append([]float32(nil), src...)
				}
				out := make([]float32, cfg.HiddenSize)
				for o := 0; o < cfg.HiddenSize; o++ {
					var a float32
					if len(projRef.Bias) > 0 {
						a = projRef.Bias[o]
					}
					for i := 0; i < cfg.TalkerHiddenSize; i++ {
						a += src[i] * projRef.F32[o*cfg.TalkerHiddenSize+i]
					}
					out[o] = a
				}
				return out
			}
			decCfg := Qwen3TTSDecoderConfig{
				VocabSize: cfg.VocabSize, HiddenSize: cfg.HiddenSize, IntermediateSize: cfg.IntermediateSize,
				NumHiddenLayers: cfg.NumHiddenLayers, NumAttentionHeads: cfg.NumAttentionHeads,
				NumKeyValueHeads: cfg.NumKeyValueHeads, HeadDim: cfg.HeadDim,
				MaxPositionEmbeddings: cfg.NumSubCodes + 2, RMSNormEps: cfg.RMSNormEps, RopeTheta: cfg.RopeTheta,
			}
			kC, vC := make([][]float32, cfg.NumHiddenLayers), make([][]float32, cfg.NumHiddenLayers)
			prefill := append(projVec(pastHidden), projVec(talkerEmbed[int(code0)*cfg.TalkerHiddenSize:(int(code0)+1)*cfg.TalkerHiddenSize])...)
			refW := Qwen3TTSDecoderWeights{Layers: rLayers, FinalNorm: fn, LMHead: rLM[0]}
			refLogits, _ := q3tMCPUForwardDecoder(decCfg, refW, prefill, 0, kC, vC)
			argmax := func(v []float32) int32 {
				bi := 0
				bv := v[0]
				for i := 1; i < len(v); i++ {
					if v[i] > bv {
						bv = v[i]
						bi = i
					}
				}
				return int32(bi)
			}
			refSub := make([]int32, cfg.NumSubCodes)
			refSub[0] = argmax(refLogits)
			refSum := append([]float32(nil), talkerEmbed[int(code0)*cfg.TalkerHiddenSize:(int(code0)+1)*cfg.TalkerHiddenSize]...)
			for g := 1; g < cfg.NumSubCodes; g++ {
				prevID := int(refSub[g-1])
				raw := cpEmbeds[g-1][prevID*cfg.TalkerHiddenSize : (prevID+1)*cfg.TalkerHiddenSize]
				for d := 0; d < cfg.TalkerHiddenSize; d++ {
					refSum[d] += raw[d]
				}
				refW.LMHead = rLM[g]
				refLogits, _ = q3tMCPUForwardDecoder(decCfg, refW, projVec(raw), g+1, kC, vC)
				refSub[g] = argmax(refLogits)
			}
			lastID := int(refSub[cfg.NumSubCodes-1])
			rawLast := cpEmbeds[cfg.NumSubCodes-1][lastID*cfg.TalkerHiddenSize : (lastID+1)*cfg.TalkerHiddenSize]
			for d := 0; d < cfg.TalkerHiddenSize; d++ {
				refSum[d] += rawLast[d]
			}

			gpuSub := make([]int32, cfg.NumSubCodes)
			gpuSum := make([]float32, cfg.TalkerHiddenSize)
			if err := cp.PredictFrame(pastHidden, code0, gpuSub, gpuSum, false, 0, 0, 1.0, 0); err != nil {
				t.Fatalf("PredictFrame greedy: %v", err)
			}
			for g := range refSub {
				if gpuSub[g] != refSub[g] {
					t.Fatalf("greedy sub[%d]: got %d want %d (gpu=%v ref=%v)", g, gpuSub[g], refSub[g], gpuSub, refSub)
				}
			}
			if d := q3tMMaxDiff(refSum, gpuSum); d > 1e-4 {
				t.Fatalf("greedy sumEmbed maxDiff=%g > 1e-4", d)
			}

			// Seeded sampling: determinism + range + variation across seeds.
			s1 := make([]int32, cfg.NumSubCodes)
			s2 := make([]int32, cfg.NumSubCodes)
			s3 := make([]int32, cfg.NumSubCodes)
			sum1 := make([]float32, cfg.TalkerHiddenSize)
			sum2 := make([]float32, cfg.TalkerHiddenSize)
			if err := cp.PredictFrame(pastHidden, code0, s1, sum1, true, 0.9, 16, 0.95, 123456789); err != nil {
				t.Fatalf("PredictFrame sample s1: %v", err)
			}
			if err := cp.PredictFrame(pastHidden, code0, s2, sum2, true, 0.9, 16, 0.95, 123456789); err != nil {
				t.Fatalf("PredictFrame sample s2: %v", err)
			}
			if err := cp.PredictFrame(pastHidden, code0, s3, nil, true, 0.9, 16, 0.95, 987654321); err != nil {
				t.Fatalf("PredictFrame sample s3: %v", err)
			}
			diffs := 0
			for g := 0; g < cfg.NumSubCodes; g++ {
				if s1[g] < 0 || int(s1[g]) >= cfg.VocabSize {
					t.Fatalf("sample s1[%d]=%d out of range", g, s1[g])
				}
				if s1[g] != s2[g] {
					t.Fatalf("sample not deterministic at g=%d: %d vs %d", g, s1[g], s2[g])
				}
				if s1[g] != s3[g] {
					diffs++
				}
			}
			if d := q3tMMaxDiff(sum1, sum2); d != 0 {
				t.Fatalf("sample sumEmbed not deterministic: maxDiff=%g", d)
			}
			if diffs == 0 {
				t.Fatalf("expected different seeds to produce different subcodes (s1=%v s3=%v)", s1, s3)
			}
			// Full-vocab sampling path (topK=0, topP=1.0).
			sf := make([]int32, cfg.NumSubCodes)
			if err := cp.PredictFrame(pastHidden, code0, sf, nil, true, 1.0, 0, 1.0, 42); err != nil {
				t.Fatalf("PredictFrame full-vocab sample: %v", err)
			}
			for g := 0; g < cfg.NumSubCodes; g++ {
				if sf[g] < 0 || int(sf[g]) >= cfg.VocabSize {
					t.Fatalf("full-vocab sample sf[%d]=%d out of range", g, sf[g])
				}
			}
			t.Logf("%s: greedy exact 15/15 match, sumEmbedErr=%e, seedDiffs=%d/15", tc.name, q3tMMaxDiff(refSum, gpuSum), diffs)
		})
	}

	// Real Qwen3-TTS 12Hz CodePredictor benchmark (5L, H=1024, I=3072, qH=16, kvH=8, hd=128, V=2048, 15 subcodes).
	for _, tc := range []struct {
		name      string
		format    string
		groupSize int
	}{
		{"f32", "f32", 0},
		{"q8_perrow", "q8", 0},
		{"q4_g128", "q4", 128},
	} {
		rng := rand.New(rand.NewSource(31415))
		cfg := Qwen3TTSCodePredictorConfig{
			TalkerHiddenSize:  1024,
			HiddenSize:        1024,
			IntermediateSize:  3072,
			NumHiddenLayers:   5,
			NumAttentionHeads: 16,
			NumKeyValueHeads:  8,
			HeadDim:           128,
			VocabSize:         2048,
			NumSubCodes:       15,
			RMSNormEps:        1e-6,
			RopeTheta:         1000000.0,
		}
		qDim := cfg.NumAttentionHeads * cfg.HeadDim
		kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
		mkL := func(rows, cols int) Qwen3TTSDecoderLinear {
			ql, _ := q3tMMakeQuantLinear(q3tMRand(rng, rows*cols, 0.04), rows, cols, tc.format, tc.groupSize)
			return ql
		}
		talkerEmbed := q3tMRand(rng, 3072*cfg.TalkerHiddenSize, 0.05)
		cpEmbeds := make([][]float32, cfg.NumSubCodes)
		lmHeads := make([]Qwen3TTSDecoderLinear, cfg.NumSubCodes)
		for g := 0; g < cfg.NumSubCodes; g++ {
			cpEmbeds[g] = q3tMRand(rng, cfg.VocabSize*cfg.TalkerHiddenSize, 0.05)
			lmHeads[g] = mkL(cfg.VocabSize, cfg.HiddenSize)
		}
		layers := make([]Qwen3TTSDecoderLayerWeights, cfg.NumHiddenLayers)
		for i := range layers {
			onesH := make([]float32, cfg.HiddenSize)
			onesD := make([]float32, cfg.HeadDim)
			for j := range onesH {
				onesH[j] = 1
			}
			for j := range onesD {
				onesD[j] = 1
			}
			layers[i] = Qwen3TTSDecoderLayerWeights{
				InputLayernorm: onesH, QProj: mkL(qDim, cfg.HiddenSize), KProj: mkL(kvDim, cfg.HiddenSize),
				VProj: mkL(kvDim, cfg.HiddenSize), OProj: mkL(cfg.HiddenSize, qDim),
				QNorm: onesD, KNorm: onesD, PostAttentionLayernorm: onesH,
				GateProj: mkL(cfg.IntermediateSize, cfg.HiddenSize), UpProj: mkL(cfg.IntermediateSize, cfg.HiddenSize),
				DownProj: mkL(cfg.HiddenSize, cfg.IntermediateSize),
			}
		}
		fn := make([]float32, cfg.HiddenSize)
		for j := range fn {
			fn[j] = 1
		}
		cp, err := NewQwen3TTSCodePredictorMetal(cfg, Qwen3TTSCodePredictorWeights{
			TalkerCodecEmbed: talkerEmbed,
			CPCodecEmbeds:    cpEmbeds,
			Layers:           layers,
			FinalNorm:        fn,
			LMHeads:          lmHeads,
		})
		if err != nil {
			t.Fatalf("bench CP %s: %v", tc.name, err)
		}
		past := q3tMRand(rng, cfg.TalkerHiddenSize, 0.2)
		outSub := make([]int32, cfg.NumSubCodes)
		sumEmbed := make([]float32, cfg.TalkerHiddenSize)
		for i := 0; i < 3; i++ {
			if err := cp.PredictFrame(past, 42, outSub, sumEmbed, true, 0.9, 50, 1.0, uint64(i+1)); err != nil {
				cp.Close()
				t.Fatalf("bench CP warmup %s: %v", tc.name, err)
			}
		}
		iters := 15
		t0 := time.Now()
		for i := 0; i < iters; i++ {
			if err := cp.PredictFrame(past, int32(42+i), outSub, sumEmbed, true, 0.9, 50, 1.0, uint64(100+i)); err != nil {
				cp.Close()
				t.Fatalf("bench CP %s: %v", tc.name, err)
			}
		}
		dur := time.Since(t0) / time.Duration(iters)
		cp.Close()
		t.Logf("BENCH CodePredictor 5L-15sub (H=1024,I=3072,V=2048,topK=50) %s: %.3f ms/frame", tc.name, float64(dur.Microseconds())/1000.0)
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

func TestQwen3TTSMetalMMAParityAndBench(t *testing.T) {
	// 1. Parity: Linear prefill (T=24) for f32, q8_perrow, q8_g32, q4_perrow, q4_g32 vs scalar (EOS_Q3T_METAL_NO_MMA=1).
	for _, tc := range []struct {
		name      string
		format    string
		groupSize int
	}{
		{"f32", "f32", 0},
		{"q8_perrow", "q8", 0},
		{"q8_g32", "q8", 32},
		{"q4_perrow", "q4", 0},
		{"q4_g32", "q4", 32},
	} {
		t.Run("linear_"+tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(2026))
			cfg := Qwen3TTSDecoderConfig{
				VocabSize:             128,
				HiddenSize:            128,
				IntermediateSize:      256,
				NumHiddenLayers:       2,
				NumAttentionHeads:     4,
				NumKeyValueHeads:      2,
				HeadDim:               32,
				MaxPositionEmbeddings: 128,
				RMSNormEps:            1e-6,
				RopeTheta:             10000.0,
			}
			qDim := cfg.NumAttentionHeads * cfg.HeadDim
			kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
			mkL := func(rows, cols int, scale float32) Qwen3TTSDecoderLinear {
				ql, _ := q3tMMakeQuantLinear(q3tMRand(rng, rows*cols, scale), rows, cols, tc.format, tc.groupSize)
				ql.Bias = q3tMRand(rng, rows, 0.05)
				return ql
			}
			layers := make([]Qwen3TTSDecoderLayerWeights, cfg.NumHiddenLayers)
			for i := range layers {
				n1, n2 := q3tMRand(rng, cfg.HiddenSize, 0.1), q3tMRand(rng, cfg.HiddenSize, 0.1)
				qn, kn := q3tMRand(rng, cfg.HeadDim, 0.1), q3tMRand(rng, cfg.HeadDim, 0.1)
				for j := range n1 { n1[j] += 1; n2[j] += 1 }
				for j := range qn { qn[j] += 1; kn[j] += 1 }
				layers[i] = Qwen3TTSDecoderLayerWeights{
					InputLayernorm: n1, QProj: mkL(qDim, cfg.HiddenSize, 0.08), KProj: mkL(kvDim, cfg.HiddenSize, 0.08),
					VProj: mkL(kvDim, cfg.HiddenSize, 0.08), OProj: mkL(cfg.HiddenSize, qDim, 0.08),
					QNorm: qn, KNorm: kn, PostAttentionLayernorm: n2,
					GateProj: mkL(cfg.IntermediateSize, cfg.HiddenSize, 0.08), UpProj: mkL(cfg.IntermediateSize, cfg.HiddenSize, 0.08),
					DownProj: mkL(cfg.HiddenSize, cfg.IntermediateSize, 0.08),
				}
			}
			fn := q3tMRand(rng, cfg.HiddenSize, 0.1)
			for j := range fn { fn[j] += 1 }
			w := Qwen3TTSDecoderWeights{Layers: layers, FinalNorm: fn, LMHead: mkL(cfg.VocabSize, cfg.HiddenSize, 0.1)}
			emb := q3tMRand(rng, 24*cfg.HiddenSize, 0.25)

			t.Setenv("EOS_Q3T_METAL_NO_MMA", "1")
			decScalar, err := NewQwen3TTSDecoderMetal(cfg, w)
			if err != nil { t.Fatalf("scalar decoder: %v", err) }
			defer decScalar.Close()
			t.Setenv("EOS_Q3T_METAL_NO_MMA", "0")
			decMMA, err := NewQwen3TTSDecoderMetal(cfg, w)
			if err != nil { t.Fatalf("mma decoder: %v", err) }
			defer decMMA.Close()

			refL, refH, err := decScalar.ForwardEmbeddings(emb, true)
			if err != nil { t.Fatalf("scalar fwd: %v", err) }
			gotL, gotH, err := decMMA.ForwardEmbeddings(emb, true)
			if err != nil { t.Fatalf("mma fwd: %v", err) }
			lErr, hErr := q3tMMaxDiff(refL, gotL), q3tMMaxDiff(refH, gotH)
			t.Logf("linear_%s T=24 MMA vs scalar: logitsMaxAbs=%e hiddenMaxAbs=%e", tc.name, lErr, hErr)
			if lErr > 2e-3 || hErr > 2e-3 {
				t.Fatalf("linear_%s parity failed: logits=%g hidden=%g > 2e-3", tc.name, lErr, hErr)
			}
		})
	}

	// 2. Parity: Codec12Hz aligned shapes (exercises q3t_m_conv1d_k1_mma, q3t_m_causal_conv1d_mma, q3t_m_linear_f32_mma).
	t.Run("codec12hz_mma", func(t *testing.T) {
		rng := rand.New(rand.NewSource(4321))
		cfg := Qwen3TTSCodec12HzConfig{
			NumQuantizers:     16,
			CodebookSize:      32,
			CodebookDim:       64,
			LatentDim:         64,
			DecoderDim:        128,
			UpsamplingRatios:  []int{2, 2},
			UpsampleRates:     []int{8, 5, 4, 3},
			HiddenSize:        64,
			IntermediateSize:  128,
			NumHiddenLayers:   2,
			NumAttentionHeads: 4,
			NumKeyValueHeads:  2,
			HeadDim:           16,
			RMSNormEps:        1e-5,
			RopeTheta:         10000.0,
			SlidingWindow:     12,
		}
		vqDim := cfg.CodebookDim / 2
		mkLin := func(inD, outD int, bias bool, scale float32) Qwen3TTSLinearWeight {
			l := Qwen3TTSLinearWeight{Weight: q3tMRand(rng, outD*inD, scale)}
			if bias { l.Bias = q3tMRand(rng, outD, scale) }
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
		for i := range restCBs { restCBs[i] = q3tMRand(rng, cfg.CodebookSize*vqDim, 0.25) }
		qDim := cfg.NumAttentionHeads * cfg.HeadDim
		kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
		layers := make([]Qwen3TTSPreTransformerLayerWeights, cfg.NumHiddenLayers)
		for i := range layers {
			n1, n2 := q3tMRand(rng, cfg.HiddenSize, 0.1), q3tMRand(rng, cfg.HiddenSize, 0.1)
			for j := range n1 { n1[j] += 1; n2[j] += 1 }
			layers[i] = Qwen3TTSPreTransformerLayerWeights{
				InputLayernorm: n1, QProj: mkLin(cfg.HiddenSize, qDim, false, 0.1), KProj: mkLin(cfg.HiddenSize, kvDim, false, 0.1),
				VProj: mkLin(cfg.HiddenSize, kvDim, false, 0.1), OProj: mkLin(qDim, cfg.HiddenSize, false, 0.1),
				SelfAttnLayerScale: q3tMRand(rng, cfg.HiddenSize, 0.15), PostAttentionLayernorm: n2,
				GateProj: mkLin(cfg.HiddenSize, cfg.IntermediateSize, false, 0.1), UpProj: mkLin(cfg.HiddenSize, cfg.IntermediateSize, false, 0.1),
				DownProj: mkLin(cfg.IntermediateSize, cfg.HiddenSize, false, 0.1), MLPLayerScale: q3tMRand(rng, cfg.HiddenSize, 0.15),
			}
		}
		preNorm := q3tMRand(rng, cfg.HiddenSize, 0.1)
		for j := range preNorm { preNorm[j] += 1 }
		upsample := make([]Qwen3TTSUpsampleStageWeights, len(cfg.UpsamplingRatios))
		for i, r := range cfg.UpsamplingRatios {
			nw := q3tMRand(rng, cfg.LatentDim, 0.1)
			for j := range nw { nw[j] += 1 }
			upsample[i] = Qwen3TTSUpsampleStageWeights{
				TransConv: mkTrans(cfg.LatentDim, cfg.LatentDim, r, r, 0.1),
				ConvNeXt: Qwen3TTSConvNeXtWeights{
					DWConv: mkConv(cfg.LatentDim, cfg.LatentDim, 7, 1, cfg.LatentDim, 0.1),
					NormW: nw, NormB: q3tMRand(rng, cfg.LatentDim, 0.05),
					PWConv1: mkLin(cfg.LatentDim, 4*cfg.LatentDim, true, 0.08), PWConv2: mkLin(4*cfg.LatentDim, cfg.LatentDim, true, 0.08),
					Gamma: q3tMRand(rng, cfg.LatentDim, 0.15),
				},
			}
		}
		decBlocks := make([]Qwen3TTSDecoderBlockWeights, len(cfg.UpsampleRates))
		dils := [3]int{1, 3, 9}
		for i, rate := range cfg.UpsampleRates {
			inD, outD := cfg.DecoderDim>>i, cfg.DecoderDim>>(i+1)
			var rus [3]Qwen3TTSResidualUnitWeights
			for rIdx, dil := range dils {
				rus[rIdx] = Qwen3TTSResidualUnitWeights{Act1: mkSnake(outD), Conv1: mkConv(outD, outD, 7, dil, 1, 0.05), Act2: mkSnake(outD), Conv2: mkConv(outD, outD, 1, 1, 1, 0.05)}
			}
			decBlocks[i] = Qwen3TTSDecoderBlockWeights{Act: mkSnake(inD), TransConv: mkTrans(inD, outD, 2*rate, rate, 0.05), ResUnits: rus}
		}
		w := Qwen3TTSCodec12HzWeights{
			Config: cfg,
			RVQFirst: Qwen3TTSRVQWeights{Codebooks: [][]float32{q3tMRand(rng, cfg.CodebookSize*vqDim, 0.25)}, OutputProj: q3tMRand(rng, cfg.CodebookDim*vqDim, 0.1)},
			RVQRest:  Qwen3TTSRVQWeights{Codebooks: restCBs, OutputProj: q3tMRand(rng, cfg.CodebookDim*vqDim, 0.1)},
			PreConv:  mkConv(cfg.CodebookDim, cfg.LatentDim, 3, 1, 1, 0.08),
			PreTransformer: Qwen3TTSPreTransformerWeights{
				InputProj: mkLin(cfg.LatentDim, cfg.HiddenSize, false, 0.1),
				Layers: layers, Norm: preNorm, OutputProj: mkLin(cfg.HiddenSize, cfg.LatentDim, false, 0.1),
			},
			Upsample: upsample,
			DecoderInConv: mkConv(cfg.LatentDim, cfg.DecoderDim, 7, 1, 1, 0.05),
			DecoderBlocks: decBlocks,
			DecoderAct:    mkSnake(cfg.DecoderDim >> len(cfg.UpsampleRates)),
			DecoderOutConv: mkConv(cfg.DecoderDim>>len(cfg.UpsampleRates), 1, 7, 1, 1, 0.05),
		}
		frames := 24
		codes := make([]int32, frames*cfg.NumQuantizers)
		for i := range codes { codes[i] = int32(rng.Intn(cfg.CodebookSize)) }

		t.Setenv("EOS_Q3T_METAL_NO_MMA", "1")
		cScalar, err := NewQwen3TTSCodec12HzMetal(w)
		if err != nil { t.Fatalf("scalar codec: %v", err) }
		defer cScalar.Close()
		t.Setenv("EOS_Q3T_METAL_NO_MMA", "0")
		cMMA, err := NewQwen3TTSCodec12HzMetal(w)
		if err != nil { t.Fatalf("mma codec: %v", err) }
		defer cMMA.Close()

		ref, err := cScalar.Decode(codes, frames)
		if err != nil { t.Fatalf("scalar decode: %v", err) }
		got, err := cMMA.Decode(codes, frames)
		if err != nil { t.Fatalf("mma decode: %v", err) }
		diff := q3tMMaxDiff(ref, got)
		t.Logf("codec12hz_mma frames=%d MMA vs scalar: maxAbsErr=%e", frames, diff)
		if diff > 2e-3 {
			t.Fatalf("codec12hz_mma parity failed: maxAbsErr=%g > 2e-3", diff)
		}
	})

	// 3. Benchmarks on M4 Pro: Talker prefill (T=64, H=1024, I=3072, 4L) & realistic Conv1d/ConvK1 shapes.
	t.Run("bench", func(t *testing.T) {
		rng := rand.New(rand.NewSource(99))
		for _, tc := range []struct {
			format    string
			groupSize int
		}{
			{"f32", 0},
			{"q8", 0},
			{"q4", 128},
		} {
			cfg := Qwen3TTSDecoderConfig{
				VocabSize: 3072, HiddenSize: 1024, IntermediateSize: 3072,
				NumHiddenLayers: 4, NumAttentionHeads: 16, NumKeyValueHeads: 8, HeadDim: 128,
				MaxPositionEmbeddings: 128, RMSNormEps: 1e-6, RopeTheta: 1000000.0,
			}
			qDim, kvDim := cfg.NumAttentionHeads*cfg.HeadDim, cfg.NumKeyValueHeads*cfg.HeadDim
			mkL := func(rows, cols int) Qwen3TTSDecoderLinear {
				ql, _ := q3tMMakeQuantLinear(q3tMRand(rng, rows*cols, 0.05), rows, cols, tc.format, tc.groupSize)
				return ql
			}
			layers := make([]Qwen3TTSDecoderLayerWeights, cfg.NumHiddenLayers)
			onesH, onesD := make([]float32, cfg.HiddenSize), make([]float32, cfg.HeadDim)
			for j := range onesH { onesH[j] = 1 }
			for j := range onesD { onesD[j] = 1 }
			for i := range layers {
				layers[i] = Qwen3TTSDecoderLayerWeights{
					InputLayernorm: onesH, QProj: mkL(qDim, cfg.HiddenSize), KProj: mkL(kvDim, cfg.HiddenSize),
					VProj: mkL(kvDim, cfg.HiddenSize), OProj: mkL(cfg.HiddenSize, qDim),
					QNorm: onesD, KNorm: onesD, PostAttentionLayernorm: onesH,
					GateProj: mkL(cfg.IntermediateSize, cfg.HiddenSize), UpProj: mkL(cfg.IntermediateSize, cfg.HiddenSize),
					DownProj: mkL(cfg.HiddenSize, cfg.IntermediateSize),
				}
			}
			w := Qwen3TTSDecoderWeights{Layers: layers, FinalNorm: onesH, LMHead: mkL(cfg.VocabSize, cfg.HiddenSize)}
			emb := q3tMRand(rng, 64*cfg.HiddenSize, 0.2)

			benchDec := func(noMMA string) float64 {
				t.Setenv("EOS_Q3T_METAL_NO_MMA", noMMA)
				dec, err := NewQwen3TTSDecoderMetal(cfg, w)
				if err != nil { t.Fatalf("bench dec: %v", err) }
				defer dec.Close()
				dec.Reset()
				if _, _, err := dec.ForwardEmbeddings(emb, true); err != nil { t.Fatalf("warmup: %v", err) }
				const iters = 10
				t0 := time.Now()
				for i := 0; i < iters; i++ {
					dec.Reset()
					if _, _, err := dec.ForwardEmbeddings(emb, true); err != nil { t.Fatalf("fwd: %v", err) }
				}
				return float64(time.Since(t0).Microseconds()) / float64(iters) / 1000.0
			}
			msScalar := benchDec("1")
			msMMA := benchDec("0")
			t.Logf("BENCH Prefill 4L (T=64,H=1024,I=3072) %s g=%d: scalar=%.3f ms, mma=%.3f ms, speedup=%.2fx",
				tc.format, tc.groupSize, msScalar, msMMA, msScalar/msMMA)
		}

		// Codec 12Hz conv benchmarks (full-channel realistic shapes: k1 768->768 T=1920, k7 d=3 768->768 T=1920, k7 d=1 384->384 T=9600).
		benchConv := func(label string, inC, outC, T, k, dil int, isK1 bool) {
			x := q3tMRand(rng, inC*T, 0.2)
			wt := q3tMRand(rng, outC*inC*k, 0.05)
			bias := q3tMRand(rng, outC, 0.05)
			run := func(noMMA string) ([]float32, float64) {
				t.Setenv("EOS_Q3T_METAL_NO_MMA", noMMA)
				out, ms, err := benchQ3TMetalConv(x, wt, bias, inC, outC, T, k, dil, isK1, 10)
				if err != nil { t.Fatalf("benchConv %s (noMMA=%s): %v", label, noMMA, err) }
				return out, ms
			}
			ref, msS := run("1")
			got, msM := run("0")
			err := q3tMMaxDiff(ref, got)
			t.Logf("BENCH %s: scalar=%.3f ms, mma=%.3f ms, speedup=%.2fx, maxAbsErr=%e", label, msS, msM, msS/msM, err)
			if err > 2e-3 {
				t.Fatalf("%s parity err=%g > 2e-3", label, err)
			}
		}
		benchConv("Conv1dK1(768x768,T=1920)", 768, 768, 1920, 1, 1, true)
		benchConv("Conv1dK1(512x1024,T=960)", 512, 1024, 960, 1, 1, true)
		benchConv("CausalConv1d(768x768,k=7,d=3,T=1920)", 768, 768, 1920, 7, 3, false)
		benchConv("CausalConv1d(384x384,k=7,d=1,T=9600)", 384, 384, 9600, 7, 1, false)
	})
}

func TestQwen3TTSDecoderMetalDualCFGParityAndBench(t *testing.T) {
	mkLin := func(rng *rand.Rand, rows, cols int, format string, gs int) Qwen3TTSDecoderLinear {
		f32 := q3tMRand(rng, rows*cols, float32(1.0/math.Sqrt(float64(cols))))
		switch format {
		case "f32":
			return Qwen3TTSDecoderLinear{Rows: rows, Cols: cols, Format: "f32", F32: f32}
		case "q8":
			gpr := (cols + gs - 1) / gs
			q8 := make([]int8, rows*cols)
			sc := make([]float32, rows*gpr)
			for r := 0; r < rows; r++ {
				for g := 0; g < gpr; g++ {
					s0 := g * gs
					s1 := min(s0+gs, cols)
					var mx float32
					for c := s0; c < s1; c++ {
						if v := float32(math.Abs(float64(f32[r*cols+c]))); v > mx {
							mx = v
						}
					}
					scale := mx / 127.0
					sc[r*gpr+g] = scale
					inv := float32(0)
					if scale > 0 {
						inv = 1 / scale
					}
					for c := s0; c < s1; c++ {
						q := int(math.Round(float64(f32[r*cols+c] * inv)))
						if q > 127 {
							q = 127
						} else if q < -127 {
							q = -127
						}
						q8[r*cols+c] = int8(q)
					}
				}
			}
			return Qwen3TTSDecoderLinear{Rows: rows, Cols: cols, Format: "q8", GroupSize: gs, Q8: q8, Scales: sc}
		case "q4":
			bpr := (cols + 1) >> 1
			gpr := (cols + gs - 1) / gs
			q4 := make([]byte, rows*bpr)
			sc := make([]float32, rows*gpr)
			for r := 0; r < rows; r++ {
				for g := 0; g < gpr; g++ {
					s0 := g * gs
					s1 := min(s0+gs, cols)
					var mx float32
					for c := s0; c < s1; c++ {
						if v := float32(math.Abs(float64(f32[r*cols+c]))); v > mx {
							mx = v
						}
					}
					scale := mx / 7.0
					sc[r*gpr+g] = scale
					inv := float32(0)
					if scale > 0 {
						inv = 1 / scale
					}
					for c := s0; c < s1; c++ {
						q := int(math.Round(float64(f32[r*cols+c] * inv)))
						if q > 7 {
							q = 7
						} else if q < -8 {
							q = -8
						}
						nib := byte(q + 8)
						bi := r*bpr + (c >> 1)
						if (c & 1) == 0 {
							q4[bi] = (q4[bi] & 0xF0) | (nib & 0x0F)
						} else {
							q4[bi] = (q4[bi] & 0x0F) | ((nib & 0x0F) << 4)
						}
					}
				}
			}
			return Qwen3TTSDecoderLinear{Rows: rows, Cols: cols, Format: "q4", GroupSize: gs, Q4: q4, Scales: sc}
		default:
			t.Fatalf("unknown format %q", format)
			return Qwen3TTSDecoderLinear{}
		}
	}

	buildDec := func(cfg Qwen3TTSDecoderConfig, format string, gs int, seed int64) *Qwen3TTSDecoderMetal {
		rng := rand.New(rand.NewSource(seed))
		qDim := cfg.NumAttentionHeads * cfg.HeadDim
		kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
		ones := func(n int) []float32 {
			out := make([]float32, n)
			for i := range out {
				out[i] = 0.8 + 0.4*rng.Float32()
			}
			return out
		}
		layers := make([]Qwen3TTSDecoderLayerWeights, cfg.NumHiddenLayers)
		for i := range layers {
			layers[i] = Qwen3TTSDecoderLayerWeights{
				InputLayernorm:         ones(cfg.HiddenSize),
				QProj:                  mkLin(rng, qDim, cfg.HiddenSize, format, gs),
				KProj:                  mkLin(rng, kvDim, cfg.HiddenSize, format, gs),
				VProj:                  mkLin(rng, kvDim, cfg.HiddenSize, format, gs),
				OProj:                  mkLin(rng, cfg.HiddenSize, qDim, format, gs),
				QNorm:                  ones(cfg.HeadDim),
				KNorm:                  ones(cfg.HeadDim),
				PostAttentionLayernorm: ones(cfg.HiddenSize),
				GateProj:               mkLin(rng, cfg.IntermediateSize, cfg.HiddenSize, format, gs),
				UpProj:                 mkLin(rng, cfg.IntermediateSize, cfg.HiddenSize, format, gs),
				DownProj:               mkLin(rng, cfg.HiddenSize, cfg.IntermediateSize, format, gs),
			}
		}
		w := Qwen3TTSDecoderWeights{
			Layers:    layers,
			FinalNorm: ones(cfg.HiddenSize),
			LMHead:    mkLin(rng, cfg.VocabSize, cfg.HiddenSize, format, gs),
		}
		dec, err := NewQwen3TTSDecoderMetal(cfg, w)
		if err != nil {
			t.Fatalf("NewQwen3TTSDecoderMetal(%s): %v", format, err)
		}
		return dec
	}

	// 1. Parity checks across q4, q8, f32 with asymmetric prefix lengths (pos0=19, pos1=11).
	for _, fm := range []string{"f32", "q8", "q4"} {
		t.Run("parity_"+fm, func(t *testing.T) {
			cfg := Qwen3TTSDecoderConfig{
				VocabSize:             1024,
				HiddenSize:            512,
				IntermediateSize:      1536,
				NumHiddenLayers:       2,
				NumAttentionHeads:     8,
				NumKeyValueHeads:      4,
				HeadDim:               64,
				MaxPositionEmbeddings: 256,
				RMSNormEps:            1e-6,
				RopeTheta:             1e6,
			}
			dec := buildDec(cfg, fm, 64, 42)
			defer dec.Close()

			rng := rand.New(rand.NewSource(7))
			pref0 := q3tMRand(rng, 19*cfg.HiddenSize, 0.15)
			pref1 := q3tMRand(rng, 11*cfg.HiddenSize, 0.15)
			e0 := q3tMRand(rng, cfg.HiddenSize, 0.15)
			e1 := q3tMRand(rng, cfg.HiddenSize, 0.15)

			// Serial reference.
			if err := dec.SetActiveCache(0); err != nil {
				t.Fatal(err)
			}
			dec.ResetCache(0)
			if _, _, err := dec.ForwardEmbeddings(pref0, false); err != nil {
				t.Fatal(err)
			}
			if err := dec.SetActiveCache(1); err != nil {
				t.Fatal(err)
			}
			dec.ResetCache(1)
			if _, _, err := dec.ForwardEmbeddings(pref1, false); err != nil {
				t.Fatal(err)
			}
			if err := dec.SetActiveCache(0); err != nil {
				t.Fatal(err)
			}
			rl0, rh0, err := dec.ForwardEmbeddings(e0, true)
			if err != nil {
				t.Fatal(err)
			}
			if err := dec.SetActiveCache(1); err != nil {
				t.Fatal(err)
			}
			rl1, rh1, err := dec.ForwardEmbeddings(e1, true)
			if err != nil {
				t.Fatal(err)
			}

			// Fused B=2 dual step.
			dec.ResetCache(0)
			dec.ResetCache(1)
			if err := dec.SetActiveCache(0); err != nil {
				t.Fatal(err)
			}
			if _, _, err := dec.ForwardEmbeddings(pref0, false); err != nil {
				t.Fatal(err)
			}
			if err := dec.SetActiveCache(1); err != nil {
				t.Fatal(err)
			}
			if _, _, err := dec.ForwardEmbeddings(pref1, false); err != nil {
				t.Fatal(err)
			}
			if err := dec.SetActiveCache(0); err != nil {
				t.Fatal(err)
			}
			dl0, dh0, dl1, dh1, err := dec.ForwardEmbeddingsDual(e0, e1, true)
			if err != nil {
				t.Fatal(err)
			}

			dL0, dH0 := q3tMMaxDiff(rl0, dl0), q3tMMaxDiff(rh0, dh0)
			dL1, dH1 := q3tMMaxDiff(rl1, dl1), q3tMMaxDiff(rh1, dh1)
			t.Logf("Metal Dual CFG parity [%s]: max_abs logits0=%.3e hidden0=%.3e logits1=%.3e hidden1=%.3e", fm, dL0, dH0, dL1, dH1)
			if dL0 > 1e-4 || dH0 > 1e-4 || dL1 > 1e-4 || dH1 > 1e-4 {
				t.Fatalf("Metal Dual CFG parity exceeded 1e-4: L0=%.3e H0=%.3e L1=%.3e H1=%.3e", dL0, dH0, dL1, dH1)
			}
		})
	}

	// 2. M4 Pro 28L Talker shape benchmark across q4, q8, f32.
	for _, fm := range []string{"q4", "q8", "f32"} {
		t.Run("bench28L_"+fm, func(t *testing.T) {
			cfg := Qwen3TTSDecoderConfig{
				VocabSize:             3072,
				HiddenSize:            1024,
				IntermediateSize:      3072,
				NumHiddenLayers:       28,
				NumAttentionHeads:     16,
				NumKeyValueHeads:      8,
				HeadDim:               128,
				MaxPositionEmbeddings: 256,
				RMSNormEps:            1e-6,
				RopeTheta:             1e6,
			}
			dec := buildDec(cfg, fm, 64, 99)
			defer dec.Close()
			rng := rand.New(rand.NewSource(11))
			pref := q3tMRand(rng, 32*cfg.HiddenSize, 0.1)
			e0 := q3tMRand(rng, cfg.HiddenSize, 0.1)
			e1 := q3tMRand(rng, cfg.HiddenSize, 0.1)

			_ = dec.SetActiveCache(0)
			dec.ResetCache(0)
			_, _, _ = dec.ForwardEmbeddings(pref, false)
			_ = dec.SetActiveCache(1)
			dec.ResetCache(1)
			_, _, _ = dec.ForwardEmbeddings(pref, false)

			// Warmup
			for i := 0; i < 3; i++ {
				dec.mu.Lock()
				dec.seqLen, dec.seqLenAlt = 32, 32
				dec.mu.Unlock()
				_ = dec.SetActiveCache(0)
				_, _, _ = dec.ForwardEmbeddings(e0, true)
				_ = dec.SetActiveCache(1)
				_, _, _ = dec.ForwardEmbeddings(e1, true)
				dec.mu.Lock()
				dec.seqLen, dec.seqLenAlt = 32, 32
				dec.mu.Unlock()
				_, _, _, _, _ = dec.ForwardEmbeddingsDual(e0, e1, true)
			}

			const iters = 20
			t0 := time.Now()
			for i := 0; i < iters; i++ {
				dec.mu.Lock()
				dec.seqLen, dec.seqLenAlt = 32, 32
				dec.mu.Unlock()
				_ = dec.SetActiveCache(0)
				if _, _, err := dec.ForwardEmbeddings(e0, true); err != nil {
					t.Fatal(err)
				}
				_ = dec.SetActiveCache(1)
				if _, _, err := dec.ForwardEmbeddings(e1, true); err != nil {
					t.Fatal(err)
				}
			}
			serialMs := float64(time.Since(t0).Microseconds()) / 1000.0 / float64(iters)

			t1 := time.Now()
			for i := 0; i < iters; i++ {
				dec.mu.Lock()
				dec.seqLen, dec.seqLenAlt = 32, 32
				dec.mu.Unlock()
				if _, _, _, _, err := dec.ForwardEmbeddingsDual(e0, e1, true); err != nil {
					t.Fatal(err)
				}
			}
			dualMs := float64(time.Since(t1).Microseconds()) / 1000.0 / float64(iters)
			t.Logf("[Metal 28L B=2 CFG] %s: 2x serial=%.3f ms, 1x fused_b2=%.3f ms, speedup=%.2fx",
				fm, serialMs, dualMs, serialMs/dualMs)
		})
	}
}

func TestQwen3TTSDecoderMetalBatchSlotsParityAndBench(t *testing.T) {
	mkLin := func(rng *rand.Rand, rows, cols int, format string, gs int) Qwen3TTSDecoderLinear {
		f32 := q3tMRand(rng, rows*cols, float32(1.0/math.Sqrt(float64(cols))))
		switch format {
		case "f32":
			return Qwen3TTSDecoderLinear{Rows: rows, Cols: cols, Format: "f32", F32: f32}
		case "q8":
			gpr := (cols + gs - 1) / gs
			q8 := make([]int8, rows*cols)
			sc := make([]float32, rows*gpr)
			for r := 0; r < rows; r++ {
				for g := 0; g < gpr; g++ {
					s0 := g * gs
					s1 := min(s0+gs, cols)
					var mx float32
					for c := s0; c < s1; c++ {
						if v := float32(math.Abs(float64(f32[r*cols+c]))); v > mx {
							mx = v
						}
					}
					scale := mx / 127.0
					sc[r*gpr+g] = scale
					inv := float32(0)
					if scale > 0 {
						inv = 1 / scale
					}
					for c := s0; c < s1; c++ {
						q := int(math.Round(float64(f32[r*cols+c] * inv)))
						if q > 127 {
							q = 127
						} else if q < -127 {
							q = -127
						}
						q8[r*cols+c] = int8(q)
					}
				}
			}
			return Qwen3TTSDecoderLinear{Rows: rows, Cols: cols, Format: "q8", GroupSize: gs, Q8: q8, Scales: sc}
		case "q4":
			bpr := (cols + 1) >> 1
			gpr := (cols + gs - 1) / gs
			q4 := make([]byte, rows*bpr)
			sc := make([]float32, rows*gpr)
			for r := 0; r < rows; r++ {
				for g := 0; g < gpr; g++ {
					s0 := g * gs
					s1 := min(s0+gs, cols)
					var mx float32
					for c := s0; c < s1; c++ {
						if v := float32(math.Abs(float64(f32[r*cols+c]))); v > mx {
							mx = v
						}
					}
					scale := mx / 7.0
					sc[r*gpr+g] = scale
					inv := float32(0)
					if scale > 0 {
						inv = 1 / scale
					}
					for c := s0; c < s1; c++ {
						q := int(math.Round(float64(f32[r*cols+c] * inv)))
						if q > 7 {
							q = 7
						} else if q < -8 {
							q = -8
						}
						nib := byte(q + 8)
						bi := r*bpr + (c >> 1)
						if (c & 1) == 0 {
							q4[bi] = (q4[bi] & 0xF0) | (nib & 0x0F)
						} else {
							q4[bi] = (q4[bi] & 0x0F) | ((nib & 0x0F) << 4)
						}
					}
				}
			}
			return Qwen3TTSDecoderLinear{Rows: rows, Cols: cols, Format: "q4", GroupSize: gs, Q4: q4, Scales: sc}
		default:
			t.Fatalf("unknown format %q", format)
			return Qwen3TTSDecoderLinear{}
		}
	}

	buildDec := func(cfg Qwen3TTSDecoderConfig, format string, gs int, seed int64) *Qwen3TTSDecoderMetal {
		rng := rand.New(rand.NewSource(seed))
		qDim := cfg.NumAttentionHeads * cfg.HeadDim
		kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
		ones := func(n int) []float32 {
			out := make([]float32, n)
			for i := range out {
				out[i] = 0.8 + 0.4*rng.Float32()
			}
			return out
		}
		layers := make([]Qwen3TTSDecoderLayerWeights, cfg.NumHiddenLayers)
		for i := range layers {
			layers[i] = Qwen3TTSDecoderLayerWeights{
				InputLayernorm:         ones(cfg.HiddenSize),
				QProj:                  mkLin(rng, qDim, cfg.HiddenSize, format, gs),
				KProj:                  mkLin(rng, kvDim, cfg.HiddenSize, format, gs),
				VProj:                  mkLin(rng, kvDim, cfg.HiddenSize, format, gs),
				OProj:                  mkLin(rng, cfg.HiddenSize, qDim, format, gs),
				QNorm:                  ones(cfg.HeadDim),
				KNorm:                  ones(cfg.HeadDim),
				PostAttentionLayernorm: ones(cfg.HiddenSize),
				GateProj:               mkLin(rng, cfg.IntermediateSize, cfg.HiddenSize, format, gs),
				UpProj:                 mkLin(rng, cfg.IntermediateSize, cfg.HiddenSize, format, gs),
				DownProj:               mkLin(rng, cfg.HiddenSize, cfg.IntermediateSize, format, gs),
			}
		}
		w := Qwen3TTSDecoderWeights{
			Layers:    layers,
			FinalNorm: ones(cfg.HiddenSize),
			LMHead:    mkLin(rng, cfg.VocabSize, cfg.HiddenSize, format, gs),
		}
		dec, err := NewQwen3TTSDecoderMetal(cfg, w)
		if err != nil {
			t.Fatalf("NewQwen3TTSDecoderMetal(%s): %v", format, err)
		}
		return dec
	}

	// 1. Parity across formats (f32, q8, q4) and B=2, 3, 4, 8, 16 with asymmetric seqLens.
	for _, fm := range []string{"f32", "q8", "q4"} {
		for _, B := range []int{2, 3, 4, 8, 16} {
			name := fm + "_B" + string(rune('0'+B/10)) + string(rune('0'+B%10))
			t.Run("parity_"+name, func(t *testing.T) {
				cfg := Qwen3TTSDecoderConfig{
					VocabSize:             1024,
					HiddenSize:            512,
					IntermediateSize:      1536,
					NumHiddenLayers:       2,
					NumAttentionHeads:     8,
					NumKeyValueHeads:      4,
					HeadDim:               64,
					MaxPositionEmbeddings: 128,
					RMSNormEps:            1e-6,
					RopeTheta:             1e6,
				}
				dec := buildDec(cfg, fm, 64, 42)
				defer dec.Close()
				if err := dec.EnsureBatchSlots(B); err != nil {
					t.Fatal(err)
				}
				rng := rand.New(rand.NewSource(int64(200 + B)))
				prefs := make([][]float32, B)
				slots := make([]int, B)
				for i := 0; i < B; i++ {
					slots[i] = i
					pLen := 5 + (i*7)%19
					prefs[i] = q3tMRand(rng, pLen*cfg.HiddenSize, 0.15)
				}
				embeds := q3tMRand(rng, B*cfg.HiddenSize, 0.15)

				// Sequential reference.
				refLogits := make([]float32, B*cfg.VocabSize)
				refHiddens := make([]float32, B*cfg.HiddenSize)
				for i := 0; i < B; i++ {
					if err := dec.SetActiveCache(i); err != nil {
						t.Fatal(err)
					}
					dec.ResetCache(i)
					if _, _, err := dec.ForwardEmbeddings(prefs[i], false); err != nil {
						t.Fatal(err)
					}
				}
				for i := 0; i < B; i++ {
					if err := dec.SetActiveCache(i); err != nil {
						t.Fatal(err)
					}
					l, h, err := dec.ForwardEmbeddings(embeds[i*cfg.HiddenSize:(i+1)*cfg.HiddenSize], true)
					if err != nil {
						t.Fatal(err)
					}
					copy(refLogits[i*cfg.VocabSize:(i+1)*cfg.VocabSize], l)
					copy(refHiddens[i*cfg.HiddenSize:(i+1)*cfg.HiddenSize], h)
				}

				// Batched 1-CB multi-slot step.
				for i := 0; i < B; i++ {
					if err := dec.SetActiveCache(i); err != nil {
						t.Fatal(err)
					}
					dec.ResetCache(i)
					if _, _, err := dec.ForwardEmbeddings(prefs[i], false); err != nil {
						t.Fatal(err)
					}
				}
				batLogits, batHiddens, err := dec.ForwardEmbeddingsBatch(slots, embeds, true)
				if err != nil {
					t.Fatal(err)
				}
				dL := q3tMMaxDiff(refLogits, batLogits)
				dH := q3tMMaxDiff(refHiddens, batHiddens)
				t.Logf("Metal BatchSlots [%s B=%d]: max_abs logits=%.3e hidden=%.3e", fm, B, dL, dH)
				if dL > 1e-4 || dH > 1e-4 {
					t.Fatalf("Metal BatchSlots parity exceeded 1e-4: logits=%.3e hidden=%.3e", dL, dH)
				}
				// Step 2 check.
				embeds2 := q3tMRand(rng, B*cfg.HiddenSize, 0.15)
				for i := 0; i < B; i++ {
					if err := dec.SetActiveCache(i); err != nil {
						t.Fatal(err)
					}
					l, h, err := dec.ForwardEmbeddings(embeds2[i*cfg.HiddenSize:(i+1)*cfg.HiddenSize], true)
					if err != nil {
						t.Fatal(err)
					}
					copy(refLogits[i*cfg.VocabSize:(i+1)*cfg.VocabSize], l)
					copy(refHiddens[i*cfg.HiddenSize:(i+1)*cfg.HiddenSize], h)
				}
				// Re-align batched seqLens back by 1? Already incremented by 1 in sequential loop — reset both to step 2.
				// Re-run cleanly from prefix for step 2.
				for i := 0; i < B; i++ {
					dec.mu.Lock()
					dec.setSlotSeqLenLocked(i, len(prefs[i])/cfg.HiddenSize+1)
					dec.mu.Unlock()
				}
				batLogits2, batHiddens2, err := dec.ForwardEmbeddingsBatch(slots, embeds2, true)
				if err != nil {
					t.Fatal(err)
				}
				dL2 := q3tMMaxDiff(refLogits, batLogits2)
				dH2 := q3tMMaxDiff(refHiddens, batHiddens2)
				if dL2 > 1e-4 || dH2 > 1e-4 {
					t.Fatalf("Metal BatchSlots step2 parity exceeded 1e-4: logits=%.3e hidden=%.3e", dL2, dH2)
				}
			})
		}
	}

	// 2. Benchmark 28L Talker shape on M4 Pro at B=4, 8 across q4, q8, f32.
	for _, fm := range []string{"q4", "q8", "f32"} {
		t.Run("bench28L_"+fm, func(t *testing.T) {
			cfg := Qwen3TTSDecoderConfig{
				VocabSize:             3072,
				HiddenSize:            1024,
				IntermediateSize:      3072,
				NumHiddenLayers:       28,
				NumAttentionHeads:     16,
				NumKeyValueHeads:      8,
				HeadDim:               128,
				MaxPositionEmbeddings: 256,
				RMSNormEps:            1e-6,
				RopeTheta:             1e6,
			}
			dec := buildDec(cfg, fm, 64, 99)
			defer dec.Close()
			if err := dec.EnsureBatchSlots(8); err != nil {
				t.Fatal(err)
			}
			rng := rand.New(rand.NewSource(11))
			pref := q3tMRand(rng, 32*cfg.HiddenSize, 0.1)
			for i := 0; i < 8; i++ {
				if err := dec.SetActiveCache(i); err != nil {
					t.Fatal(err)
				}
				dec.ResetCache(i)
				if _, _, err := dec.ForwardEmbeddings(pref, false); err != nil {
					t.Fatal(err)
				}
			}
			resetLens := func(n int) {
				dec.mu.Lock()
				for i := 0; i < n; i++ {
					dec.setSlotSeqLenLocked(i, 32)
				}
				dec.mu.Unlock()
			}
			for _, B := range []int{4, 8} {
				slots := make([]int, B)
				for i := 0; i < B; i++ {
					slots[i] = i
				}
				embeds := q3tMRand(rng, B*cfg.HiddenSize, 0.1)
				for w := 0; w < 3; w++ {
					resetLens(B)
					for i := 0; i < B; i++ {
						_ = dec.SetActiveCache(i)
						if _, _, err := dec.ForwardEmbeddings(embeds[i*cfg.HiddenSize:(i+1)*cfg.HiddenSize], true); err != nil {
							t.Fatal(err)
						}
					}
					resetLens(B)
					if _, _, err := dec.ForwardEmbeddingsBatch(slots, embeds, true); err != nil {
						t.Fatal(err)
					}
				}
				const iters = 15
				t0 := time.Now()
				for it := 0; it < iters; it++ {
					resetLens(B)
					for i := 0; i < B; i++ {
						_ = dec.SetActiveCache(i)
						_, _, _ = dec.ForwardEmbeddings(embeds[i*cfg.HiddenSize:(i+1)*cfg.HiddenSize], true)
					}
				}
				seqMs := float64(time.Since(t0).Microseconds()) / 1000.0 / float64(iters)

				t1 := time.Now()
				for it := 0; it < iters; it++ {
					resetLens(B)
					_, _, _ = dec.ForwardEmbeddingsBatch(slots, embeds, true)
				}
				batMs := float64(time.Since(t1).Microseconds()) / 1000.0 / float64(iters)

				t.Logf("[Metal 28L B=%d] %s: seq=%.3f ms, batch=%.3f ms, speedup=%.2fx (per_utt=%.3f ms)",
					B, fm, seqMs, batMs, seqMs/batMs, batMs/float64(B))
			}
		})
	}
}
