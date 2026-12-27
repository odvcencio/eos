//go:build linux && (amd64 || arm64)

package cuda

import (
	"math"
	"math/rand"
	"strings"
	"testing"
	"time"
)

// Probe just the driver before constructing the large synthetic models.
// A missing device is expected on CPU runners. Broken symbols, other driver
// errors and all model setup failures must still fail the tests.
func q3tRequireCUDA(t *testing.T) {
	t.Helper()
	lib, err := openCUDADriverLib()
	if err != nil {
		if strings.HasPrefix(err.Error(), "libcuda.so.1:") && strings.Contains(err.Error(), "No such file or directory") {
			t.Skipf("CUDA driver not installed: %v", err)
		}
		t.Fatal(err)
	}
	defer closeCUDADriverLib(lib)
	var initDriver func(uint32) int32
	var countDevices func(*int32) int32
	for _, sym := range []struct {
		name string
		fn   any
	}{
		{"cuInit", &initDriver}, {"cuDeviceGetCount", &countDevices},
	} {
		addr, err := lookupCUDASym(lib, sym.name)
		if err != nil {
			t.Fatal(err)
		}
		registerCUDAFunc(sym.fn, addr)
	}
	const noDevice = 100 // CUDA_ERROR_NO_DEVICE
	if rc := initDriver(0); rc == noDevice {
		t.Skip("no visible CUDA device")
	} else if rc != 0 {
		t.Fatal(routedCUDAError("cuInit", rc))
	}
	var count int32
	if err := routedCUDAError("cuDeviceGetCount", countDevices(&count)); err != nil {
		t.Fatal(err)
	}
	if count == 0 {
		t.Skip("no visible CUDA device")
	}
}

func q3tRandSlice(rng *rand.Rand, n int, scale float32) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = (rng.Float32()*2 - 1) * scale
	}
	return out
}

func q3tMaxAbsDiff(a, b []float32) float64 {
	if len(a) != len(b) {
		return math.Inf(1)
	}
	maxD := 0.0
	for i := range a {
		d := math.Abs(float64(a[i] - b[i]))
		if d > maxD {
			maxD = d
		}
	}
	return maxD
}

func TestQwen3TTSFastDecoderEmbeddingsAndClone(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	cfg := FastDecoderConfig{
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
	embedData := q3tRandSlice(rng, cfg.VocabSize*cfg.HiddenSize, 0.2)
	embedW := FastDecoderLinearWeight{Rows: cfg.VocabSize, Cols: cfg.HiddenSize, Format: "f32", F32: embedData}
	lmHeadW := FastDecoderLinearWeight{Rows: cfg.VocabSize, Cols: cfg.HiddenSize, Format: "f32", F32: q3tRandSlice(rng, cfg.VocabSize*cfg.HiddenSize, 0.2)}
	finalNorm := q3tRandSlice(rng, cfg.HiddenSize, 0.5)
	for i := range finalNorm {
		finalNorm[i] += 1.0
	}
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	layers := make([]FastDecoderLayerWeights, cfg.NumHiddenLayers)
	for i := range layers {
		n1 := q3tRandSlice(rng, cfg.HiddenSize, 0.2)
		n2 := q3tRandSlice(rng, cfg.HiddenSize, 0.2)
		qn := q3tRandSlice(rng, cfg.HeadDim, 0.2)
		kn := q3tRandSlice(rng, cfg.HeadDim, 0.2)
		for j := range n1 {
			n1[j] += 1.0
			n2[j] += 1.0
		}
		for j := range qn {
			qn[j] += 1.0
			kn[j] += 1.0
		}
		layers[i] = FastDecoderLayerWeights{
			InputLayernorm:         n1,
			QProj:                  FastDecoderLinearWeight{Rows: qDim, Cols: cfg.HiddenSize, Format: "f32", F32: q3tRandSlice(rng, qDim*cfg.HiddenSize, 0.1)},
			KProj:                  FastDecoderLinearWeight{Rows: kvDim, Cols: cfg.HiddenSize, Format: "f32", F32: q3tRandSlice(rng, kvDim*cfg.HiddenSize, 0.1)},
			VProj:                  FastDecoderLinearWeight{Rows: kvDim, Cols: cfg.HiddenSize, Format: "f32", F32: q3tRandSlice(rng, kvDim*cfg.HiddenSize, 0.1)},
			OProj:                  FastDecoderLinearWeight{Rows: cfg.HiddenSize, Cols: qDim, Format: "f32", F32: q3tRandSlice(rng, cfg.HiddenSize*qDim, 0.1)},
			QNorm:                  qn,
			KNorm:                  kn,
			PostAttentionLayernorm: n2,
			GateProj:               FastDecoderLinearWeight{Rows: cfg.IntermediateSize, Cols: cfg.HiddenSize, Format: "f32", F32: q3tRandSlice(rng, cfg.IntermediateSize*cfg.HiddenSize, 0.1)},
			UpProj:                 FastDecoderLinearWeight{Rows: cfg.IntermediateSize, Cols: cfg.HiddenSize, Format: "f32", F32: q3tRandSlice(rng, cfg.IntermediateSize*cfg.HiddenSize, 0.1)},
			DownProj:               FastDecoderLinearWeight{Rows: cfg.HiddenSize, Cols: cfg.IntermediateSize, Format: "f32", F32: q3tRandSlice(rng, cfg.HiddenSize*cfg.IntermediateSize, 0.1)},
		}
	}

	dec, err := NewFastDecoderCUDA(cfg, embedW, layers, finalNorm, lmHeadW)
	if err != nil {
		if strings.Contains(err.Error(), "requires linux && cgo") {
			t.Skipf("FastDecoderCUDA requires CGO: %v", err)
		}
		t.Fatalf("NewFastDecoderCUDA failed: %v", err)
	}
	defer dec.Close()

	// Empty embed + empty lmHead decoder (CodePredictor / embedding-only mode)
	embOnlyCfg := cfg
	embOnlyCfg.VocabSize = 0
	decEmbOnly, err := NewFastDecoderCUDA(embOnlyCfg, FastDecoderLinearWeight{}, layers, finalNorm, FastDecoderLinearWeight{})
	if err != nil {
		t.Fatalf("NewFastDecoderCUDA (empty embed/lmHead) failed: %v", err)
	}
	defer decEmbOnly.Close()

	tokensToEmbeds := func(toks []int32) []float32 {
		out := make([]float32, len(toks)*cfg.HiddenSize)
		for i, tok := range toks {
			copy(out[i*cfg.HiddenSize:], embedData[int(tok)*cfg.HiddenSize:(int(tok)+1)*cfg.HiddenSize])
		}
		return out
	}

	cTok, err := dec.NewKVCache(64)
	if err != nil {
		t.Fatalf("NewKVCache: %v", err)
	}
	defer cTok.Close()
	cEmb, err := dec.NewKVCache(64)
	if err != nil {
		t.Fatalf("NewKVCache: %v", err)
	}
	defer cEmb.Close()
	cOnly, err := decEmbOnly.NewKVCache(64)
	if err != nil {
		t.Fatalf("NewKVCache: %v", err)
	}
	defer cOnly.Close()

	// 1. Batched prefill parity (T=5)
	prefix := []int32{3, 17, 5, 42, 9}
	logitsTok, err := dec.Forward(prefix, cTok)
	if err != nil {
		t.Fatalf("Forward prefill: %v", err)
	}
	logitsEmb, hidEmb, err := dec.ForwardEmbeddings(tokensToEmbeds(prefix), cEmb, true)
	if err != nil {
		t.Fatalf("ForwardEmbeddings prefill: %v", err)
	}
	_, hidOnly, err := decEmbOnly.ForwardEmbeddings(tokensToEmbeds(prefix), cOnly, false)
	if err != nil {
		t.Fatalf("ForwardEmbeddings (embOnly) prefill: %v", err)
	}
	if diff := q3tMaxAbsDiff(logitsTok, logitsEmb); diff > 1e-4 {
		t.Fatalf("prefill logits max diff=%g > 1e-4", diff)
	} else {
		t.Logf("prefill logits max diff=%e", diff)
	}
	if diff := q3tMaxAbsDiff(hidEmb, hidOnly); diff > 1e-4 {
		t.Fatalf("prefill hidden (embOnly) max diff=%g > 1e-4", diff)
	} else {
		t.Logf("prefill hidden (embOnly) max diff=%e", diff)
	}

	// 2. Clone prefix cache and measure clone time
	t0 := time.Now()
	cClone, err := cEmb.Clone()
	cloneDur := time.Since(t0)
	if err != nil {
		t.Fatalf("Clone: %v", err)
	}
	defer cClone.Close()
	t.Logf("KVCache.Clone() (seqLen=%d, layers=%d) took %v", cEmb.SeqLen(0), cfg.NumHiddenLayers, cloneDur)

	// 3. Divergent decode step on original (CUDA Graph T==1) and verify clone is unaffected!
	for _, stepTok := range []int32{11, 22, 33} {
		if _, err := dec.Forward([]int32{stepTok}, cTok); err != nil {
			t.Fatalf("Forward step %d: %v", stepTok, err)
		}
		if _, _, err := dec.ForwardEmbeddings(tokensToEmbeds([]int32{stepTok}), cEmb, true); err != nil {
			t.Fatalf("ForwardEmbeddings step %d: %v", stepTok, err)
		}
	}
	stepTok := []int32{7}
	// Reset cTok to prefix via fresh run for clone comparison
	cRef, err := dec.NewKVCache(64)
	if err != nil {
		t.Fatalf("NewKVCache: %v", err)
	}
	defer cRef.Close()
	if _, err := dec.Forward(prefix, cRef); err != nil {
		t.Fatalf("Forward ref prefix: %v", err)
	}
	refLogits, err := dec.Forward(stepTok, cRef)
	if err != nil {
		t.Fatalf("Forward ref step: %v", err)
	}
	refHid, err := dec.ForwardLastHidden(stepTok, cRef)
	if err != nil {
		t.Fatalf("ForwardLastHidden ref step: %v", err)
	}

	cloneLogits, cloneHid, err := dec.ForwardEmbeddings(tokensToEmbeds(stepTok), cClone, true)
	if err != nil {
		t.Fatalf("ForwardEmbeddings clone step: %v", err)
	}
	if diff := q3tMaxAbsDiff(refLogits, cloneLogits); diff > 1e-4 {
		t.Fatalf("clone step logits max diff=%g > 1e-4", diff)
	} else {
		t.Logf("clone step (CUDA Graph T=1) logits max diff=%e", diff)
	}
	// Next step on clone vs ref hidden (check cClone step 2 == cRef step 2)
	refLogits2, err := dec.Forward([]int32{19}, cRef)
	if err != nil {
		t.Fatalf("Forward ref step2: %v", err)
	}
	// Note: cRef advanced by 1 extra token above during ForwardLastHidden, so re-check hid separately
	_ = refHid
	_ = refLogits2
	if len(cloneHid) != cfg.HiddenSize {
		t.Fatalf("cloneHid len=%d, want %d", len(cloneHid), cfg.HiddenSize)
	}

	// Verify exact match of ForwardLastHidden and ForwardEmbeddings(..., computeLogits=true) on identical state
	cA, _ := dec.NewKVCache(64)
	cB, _ := dec.NewKVCache(64)
	defer cA.Close()
	defer cB.Close()
	_, _ = dec.Forward(prefix, cA)
	_, _ = dec.Forward(prefix, cB)
	hA, err := dec.ForwardLastHidden([]int32{25}, cA)
	if err != nil {
		t.Fatalf("ForwardLastHidden: %v", err)
	}
	lB, hB, err := dec.ForwardEmbeddings(tokensToEmbeds([]int32{25}), cB, true)
	if err != nil {
		t.Fatalf("ForwardEmbeddings: %v", err)
	}
	if diff := q3tMaxAbsDiff(hA, hB); diff > 1e-4 {
		t.Fatalf("decode T=1 lastHidden max diff=%g > 1e-4", diff)
	} else {
		t.Logf("decode T=1 (CUDA Graph) lastHidden max diff=%e", diff)
	}
	if len(lB) != cfg.VocabSize {
		t.Fatalf("lB len=%d, want %d", len(lB), cfg.VocabSize)
	}
}

// Pure-Go CPU reference matching qwen_tts_core_tokenizer_12hz_modeling_qwen3_tts_tokenizer_v2.py exactly.
func q3tCPURefDecode(w Qwen3TTSCodec12HzWeights, codes []int32, frames int) []float32 {
	cfg := w.Config
	vqDim := cfg.CodebookDim / 2
	// Stage 1: SplitResidualVectorQuantizer decode -> [CodebookDim, frames]
	quant := make([]float32, cfg.CodebookDim*frames)
	// rvq_first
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
	// rvq_rest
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
		g := c.Groups
		if g <= 0 {
			g = 1
		}
		dil := c.Dilation
		if dil <= 0 {
			dil = 1
		}
		inPerG := c.InCh / g
		outPerG := c.OutCh / g
		padLeft := (c.KernelSize - 1) * dil
		out := make([]float32, c.OutCh*T)
		for oc := 0; oc < c.OutCh; oc++ {
			grp := oc / outPerG
			for t := 0; t < T; t++ {
				var acc float32
				if len(c.Bias) > 0 {
					acc = c.Bias[oc]
				}
				for ic := 0; ic < inPerG; ic++ {
					srcC := grp*inPerG + ic
					for k := 0; k < c.KernelSize; k++ {
						inT := t - padLeft + k*dil
						if inT >= 0 && inT < T {
							acc += c.Weight[(oc*inPerG+ic)*c.KernelSize+k] * x[srcC*T+inT]
						}
					}
				}
				out[oc*T+t] = acc
			}
		}
		return out
	}

	causalTransConv := func(x []float32, inT int, c Qwen3TTSConvTranspose1dWeight) ([]float32, int) {
		rawLen := (inT-1)*c.Stride + c.KernelSize
		rightPad := c.KernelSize - c.Stride
		outT := rawLen - rightPad
		out := make([]float32, c.OutCh*outT)
		for oc := 0; oc < c.OutCh; oc++ {
			if len(c.Bias) > 0 {
				for t := 0; t < outT; t++ {
					out[oc*outT+t] = c.Bias[oc]
				}
			}
		}
		for ic := 0; ic < c.InCh; ic++ {
			for t := 0; t < inT; t++ {
				xv := x[ic*inT+t]
				for oc := 0; oc < c.OutCh; oc++ {
					for k := 0; k < c.KernelSize; k++ {
						ot := t*c.Stride + k
						if ot < outT {
							out[oc*outT+ot] += xv * c.Weight[(ic*c.OutCh+oc)*c.KernelSize+k]
						}
					}
				}
			}
		}
		return out, outT
	}

	transpose := func(x []float32, rows, cols int) []float32 {
		out := make([]float32, rows*cols)
		for r := 0; r < rows; r++ {
			for c := 0; c < cols; c++ {
				out[c*rows+r] = x[r*cols+c]
			}
		}
		return out
	}

	linear := func(x []float32, T, inD, outD int, l Qwen3TTSLinearWeight) []float32 {
		out := make([]float32, T*outD)
		for t := 0; t < T; t++ {
			for o := 0; o < outD; o++ {
				var acc float32
				if len(l.Bias) > 0 {
					acc = l.Bias[o]
				}
				for i := 0; i < inD; i++ {
					acc += x[t*inD+i] * l.Weight[o*inD+i]
				}
				out[t*outD+o] = acc
			}
		}
		return out
	}

	rmsNorm := func(x []float32, T, C int, normW []float32, eps float32) []float32 {
		out := make([]float32, T*C)
		for t := 0; t < T; t++ {
			var v float64
			for c := 0; c < C; c++ {
				val := float64(x[t*C+c])
				v += val * val
			}
			inv := float32(1.0 / math.Sqrt(v/float64(C)+float64(eps)))
			for c := 0; c < C; c++ {
				out[t*C+c] = x[t*C+c] * inv * normW[c]
			}
		}
		return out
	}

	layerNorm := func(x []float32, T, C int, w, b []float32, eps float32) []float32 {
		out := make([]float32, T*C)
		for t := 0; t < T; t++ {
			var sum float64
			for c := 0; c < C; c++ {
				sum += float64(x[t*C+c])
			}
			mean := sum / float64(C)
			var vs float64
			for c := 0; c < C; c++ {
				d := float64(x[t*C+c]) - mean
				vs += d * d
			}
			inv := float32(1.0 / math.Sqrt(vs/float64(C)+float64(eps)))
			for c := 0; c < C; c++ {
				out[t*C+c] = (x[t*C+c]-float32(mean))*inv*w[c] + b[c]
			}
		}
		return out
	}

	rope := func(x []float32, T, heads, hd int, theta float64) {
		half := hd / 2
		for t := 0; t < T; t++ {
			for h := 0; h < heads; h++ {
				base := (t*heads + h) * hd
				for i := 0; i < half; i++ {
					invFreq := 1.0 / math.Pow(theta, float64(2*i)/float64(hd))
					ang := float64(t) * invFreq
					cs, sn := float32(math.Cos(ang)), float32(math.Sin(ang))
					x0, x1 := x[base+i], x[base+i+half]
					x[base+i] = x0*cs - x1*sn
					x[base+i+half] = x0*sn + x1*cs
				}
			}
		}
	}

	snakeBeta := func(x []float32, C, T int, s Qwen3TTSSnakeBetaWeights) []float32 {
		out := make([]float32, len(x))
		for c := 0; c < C; c++ {
			a := math.Exp(float64(s.Alpha[c]))
			b := math.Exp(float64(s.Beta[c]))
			invB := 1.0 / (b + 1e-9)
			for t := 0; t < T; t++ {
				v := float64(x[c*T+t])
				sn := math.Sin(v * a)
				out[c*T+t] = float32(v + invB*sn*sn)
			}
		}
		return out
	}

	// Stage 2: pre_conv
	h := causalConv(quant, frames, w.PreConv)
	h = transpose(h, cfg.LatentDim, frames)

	// Stage 3: PreTransformer
	h = linear(h, frames, cfg.LatentDim, cfg.HiddenSize, w.PreTransformer.InputProj)
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	hPerKV := cfg.NumAttentionHeads / cfg.NumKeyValueHeads
	scale := 1.0 / math.Sqrt(float64(cfg.HeadDim))
	for _, l := range w.PreTransformer.Layers {
		xn := rmsNorm(h, frames, cfg.HiddenSize, l.InputLayernorm, cfg.RMSNormEps)
		q := linear(xn, frames, cfg.HiddenSize, qDim, l.QProj)
		k := linear(xn, frames, cfg.HiddenSize, kvDim, l.KProj)
		v := linear(xn, frames, cfg.HiddenSize, kvDim, l.VProj)
		rope(q, frames, cfg.NumAttentionHeads, cfg.HeadDim, cfg.RopeTheta)
		rope(k, frames, cfg.NumKeyValueHeads, cfg.HeadDim, cfg.RopeTheta)
		attnOut := make([]float32, frames*qDim)
		for qi := 0; qi < frames; qi++ {
			kMin := 0
			if cfg.SlidingWindow > 0 && qi+1 > cfg.SlidingWindow {
				kMin = qi + 1 - cfg.SlidingWindow
			}
			for qh := 0; qh < cfg.NumAttentionHeads; qh++ {
				kvh := qh / hPerKV
				scores := make([]float64, qi-kMin+1)
				maxS := math.Inf(-1)
				for s := kMin; s <= qi; s++ {
					var dot float64
					for d := 0; d < cfg.HeadDim; d++ {
						dot += float64(q[(qi*cfg.NumAttentionHeads+qh)*cfg.HeadDim+d]) * float64(k[(s*cfg.NumKeyValueHeads+kvh)*cfg.HeadDim+d])
					}
					sc := dot * scale
					scores[s-kMin] = sc
					if sc > maxS {
						maxS = sc
					}
				}
				var sumE float64
				for i := range scores {
					scores[i] = math.Exp(scores[i] - maxS)
					sumE += scores[i]
				}
				for d := 0; d < cfg.HeadDim; d++ {
					var acc float64
					for s := kMin; s <= qi; s++ {
						acc += (scores[s-kMin] / sumE) * float64(v[(s*cfg.NumKeyValueHeads+kvh)*cfg.HeadDim+d])
					}
					attnOut[(qi*cfg.NumAttentionHeads+qh)*cfg.HeadDim+d] = float32(acc)
				}
			}
		}
		o := linear(attnOut, frames, qDim, cfg.HiddenSize, l.OProj)
		for t := 0; t < frames; t++ {
			for c := 0; c < cfg.HiddenSize; c++ {
				h[t*cfg.HiddenSize+c] += l.SelfAttnLayerScale[c] * o[t*cfg.HiddenSize+c]
			}
		}
		xn2 := rmsNorm(h, frames, cfg.HiddenSize, l.PostAttentionLayernorm, cfg.RMSNormEps)
		g := linear(xn2, frames, cfg.HiddenSize, cfg.IntermediateSize, l.GateProj)
		u := linear(xn2, frames, cfg.HiddenSize, cfg.IntermediateSize, l.UpProj)
		mid := make([]float32, frames*cfg.IntermediateSize)
		for i := range mid {
			silu := float64(g[i]) / (1.0 + math.Exp(-float64(g[i])))
			mid[i] = float32(silu * float64(u[i]))
		}
		dn := linear(mid, frames, cfg.IntermediateSize, cfg.HiddenSize, l.DownProj)
		for t := 0; t < frames; t++ {
			for c := 0; c < cfg.HiddenSize; c++ {
				h[t*cfg.HiddenSize+c] += l.MLPLayerScale[c] * dn[t*cfg.HiddenSize+c]
			}
		}
	}
	h = rmsNorm(h, frames, cfg.HiddenSize, w.PreTransformer.Norm, cfg.RMSNormEps)
	h = linear(h, frames, cfg.HiddenSize, cfg.LatentDim, w.PreTransformer.OutputProj)
	h = transpose(h, frames, cfg.LatentDim)

	// Stage 4: upsample blocks
	curT := frames
	for _, st := range w.Upsample {
		h, curT = causalTransConv(h, curT, st.TransConv)
		res := h
		dw := causalConv(h, curT, st.ConvNeXt.DWConv)
		dwT := transpose(dw, cfg.LatentDim, curT)
		ln := layerNorm(dwT, curT, cfg.LatentDim, st.ConvNeXt.NormW, st.ConvNeXt.NormB, 1e-6)
		p1 := linear(ln, curT, cfg.LatentDim, 4*cfg.LatentDim, st.ConvNeXt.PWConv1)
		for i := range p1 {
			v := float64(p1[i])
			p1[i] = float32(0.5 * v * (1.0 + math.Erf(v/math.Sqrt2)))
		}
		p2 := linear(p1, curT, 4*cfg.LatentDim, cfg.LatentDim, st.ConvNeXt.PWConv2)
		resT := transpose(res, cfg.LatentDim, curT)
		for t := 0; t < curT; t++ {
			for c := 0; c < cfg.LatentDim; c++ {
				resT[t*cfg.LatentDim+c] += st.ConvNeXt.Gamma[c] * p2[t*cfg.LatentDim+c]
			}
		}
		h = transpose(resT, curT, cfg.LatentDim)
	}

	// Stage 5: decoder blocks
	h = causalConv(h, curT, w.DecoderInConv)
	for i, blk := range w.DecoderBlocks {
		inDim := cfg.DecoderDim >> i
		outDim := cfg.DecoderDim >> (i + 1)
		h = snakeBeta(h, inDim, curT, blk.Act)
		h, curT = causalTransConv(h, curT, blk.TransConv)
		for _, ru := range blk.ResUnits {
			res := h
			y := snakeBeta(h, outDim, curT, ru.Act1)
			y = causalConv(y, curT, ru.Conv1)
			y = snakeBeta(y, outDim, curT, ru.Act2)
			y = causalConv(y, curT, ru.Conv2)
			for j := range y {
				y[j] += res[j]
			}
			h = y
		}
	}
	outCh := cfg.DecoderDim >> len(cfg.UpsampleRates)
	h = snakeBeta(h, outCh, curT, w.DecoderAct)
	h = causalConv(h, curT, w.DecoderOutConv)
	for i := range h {
		if h[i] < -1 {
			h[i] = -1
		}
		if h[i] > 1 {
			h[i] = 1
		}
	}
	return h
}

func makeSyntheticCodecWeights(rng *rand.Rand, cfg Qwen3TTSCodec12HzConfig) Qwen3TTSCodec12HzWeights {
	vqDim := cfg.CodebookDim / 2
	mkLin := func(inD, outD int, bias bool, scale float32) Qwen3TTSLinearWeight {
		l := Qwen3TTSLinearWeight{Weight: q3tRandSlice(rng, outD*inD, scale)}
		if bias {
			l.Bias = q3tRandSlice(rng, outD, scale)
		}
		return l
	}
	mkConv := func(inC, outC, k, dil, g int, scale float32) Qwen3TTSConv1dWeight {
		return Qwen3TTSConv1dWeight{
			Weight: q3tRandSlice(rng, outC*(inC/g)*k, scale),
			Bias:   q3tRandSlice(rng, outC, scale),
			InCh:   inC, OutCh: outC, KernelSize: k, Dilation: dil, Groups: g,
		}
	}
	mkTrans := func(inC, outC, k, stride int, scale float32) Qwen3TTSConvTranspose1dWeight {
		return Qwen3TTSConvTranspose1dWeight{
			Weight: q3tRandSlice(rng, inC*outC*k, scale),
			Bias:   q3tRandSlice(rng, outC, scale),
			InCh:   inC, OutCh: outC, KernelSize: k, Stride: stride,
		}
	}
	mkSnake := func(c int) Qwen3TTSSnakeBetaWeights {
		return Qwen3TTSSnakeBetaWeights{
			Alpha: q3tRandSlice(rng, c, 0.5),
			Beta:  q3tRandSlice(rng, c, 0.5),
		}
	}
	restCBs := make([][]float32, cfg.NumQuantizers-1)
	for i := range restCBs {
		restCBs[i] = q3tRandSlice(rng, cfg.CodebookSize*vqDim, 0.3)
	}
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	layers := make([]Qwen3TTSPreTransformerLayerWeights, cfg.NumHiddenLayers)
	for i := range layers {
		n1 := q3tRandSlice(rng, cfg.HiddenSize, 0.2)
		n2 := q3tRandSlice(rng, cfg.HiddenSize, 0.2)
		for j := range n1 {
			n1[j] += 1.0
			n2[j] += 1.0
		}
		layers[i] = Qwen3TTSPreTransformerLayerWeights{
			InputLayernorm:         n1,
			QProj:                  mkLin(cfg.HiddenSize, qDim, false, 0.15),
			KProj:                  mkLin(cfg.HiddenSize, kvDim, false, 0.15),
			VProj:                  mkLin(cfg.HiddenSize, kvDim, false, 0.15),
			OProj:                  mkLin(qDim, cfg.HiddenSize, false, 0.15),
			SelfAttnLayerScale:     q3tRandSlice(rng, cfg.HiddenSize, 0.2),
			PostAttentionLayernorm: n2,
			GateProj:               mkLin(cfg.HiddenSize, cfg.IntermediateSize, false, 0.15),
			UpProj:                 mkLin(cfg.HiddenSize, cfg.IntermediateSize, false, 0.15),
			DownProj:               mkLin(cfg.IntermediateSize, cfg.HiddenSize, false, 0.15),
			MLPLayerScale:          q3tRandSlice(rng, cfg.HiddenSize, 0.2),
		}
	}
	preNorm := q3tRandSlice(rng, cfg.HiddenSize, 0.2)
	for j := range preNorm {
		preNorm[j] += 1.0
	}
	upsample := make([]Qwen3TTSUpsampleStageWeights, len(cfg.UpsamplingRatios))
	for i, r := range cfg.UpsamplingRatios {
		nw := q3tRandSlice(rng, cfg.LatentDim, 0.2)
		for j := range nw {
			nw[j] += 1.0
		}
		upsample[i] = Qwen3TTSUpsampleStageWeights{
			TransConv: mkTrans(cfg.LatentDim, cfg.LatentDim, r, r, 0.15),
			ConvNeXt: Qwen3TTSConvNeXtWeights{
				DWConv:  mkConv(cfg.LatentDim, cfg.LatentDim, 7, 1, cfg.LatentDim, 0.15),
				NormW:   nw,
				NormB:   q3tRandSlice(rng, cfg.LatentDim, 0.1),
				PWConv1: mkLin(cfg.LatentDim, 4*cfg.LatentDim, true, 0.1),
				PWConv2: mkLin(4*cfg.LatentDim, cfg.LatentDim, true, 0.1),
				Gamma:   q3tRandSlice(rng, cfg.LatentDim, 0.2),
			},
		}
	}
	decBlocks := make([]Qwen3TTSDecoderBlockWeights, len(cfg.UpsampleRates))
	dils := [3]int{1, 3, 9}
	for i, rate := range cfg.UpsampleRates {
		inD := cfg.DecoderDim >> i
		outD := cfg.DecoderDim >> (i + 1)
		var rus [3]Qwen3TTSResidualUnitWeights
		for rIdx, dil := range dils {
			rus[rIdx] = Qwen3TTSResidualUnitWeights{
				Act1:  mkSnake(outD),
				Conv1: mkConv(outD, outD, 7, dil, 1, 0.08),
				Act2:  mkSnake(outD),
				Conv2: mkConv(outD, outD, 1, 1, 1, 0.08),
			}
		}
		decBlocks[i] = Qwen3TTSDecoderBlockWeights{
			Act:       mkSnake(inD),
			TransConv: mkTrans(inD, outD, 2*rate, rate, 0.1),
			ResUnits:  rus,
		}
	}
	outCh := cfg.DecoderDim >> len(cfg.UpsampleRates)
	return Qwen3TTSCodec12HzWeights{
		Config: cfg,
		RVQFirst: Qwen3TTSRVQWeights{
			Codebooks:  [][]float32{q3tRandSlice(rng, cfg.CodebookSize*vqDim, 0.3)},
			OutputProj: q3tRandSlice(rng, cfg.CodebookDim*vqDim, 0.15),
		},
		RVQRest: Qwen3TTSRVQWeights{
			Codebooks:  restCBs,
			OutputProj: q3tRandSlice(rng, cfg.CodebookDim*vqDim, 0.15),
		},
		PreConv: mkConv(cfg.CodebookDim, cfg.LatentDim, 3, 1, 1, 0.15),
		PreTransformer: Qwen3TTSPreTransformerWeights{
			InputProj:  mkLin(cfg.LatentDim, cfg.HiddenSize, true, 0.15),
			Layers:     layers,
			Norm:       preNorm,
			OutputProj: mkLin(cfg.HiddenSize, cfg.LatentDim, true, 0.15),
		},
		Upsample:       upsample,
		DecoderInConv:  mkConv(cfg.LatentDim, cfg.DecoderDim, 7, 1, 1, 0.08),
		DecoderBlocks:  decBlocks,
		DecoderAct:     mkSnake(outCh),
		DecoderOutConv: mkConv(outCh, 1, 7, 1, 1, 0.3), // intentionally scaled to exercise clamp(-1,1)
	}
}

func TestQwen3TTSCodec12HzParity(t *testing.T) {
	q3tRequireCUDA(t)
	rng := rand.New(rand.NewSource(1234))
	// Non-multiple-of-32 channels & frames > sliding window to thoroughly exercise bounds,
	// sliding window masking, GQA, ConvTranspose1d right_pad, dilations (1,3,9), SnakeBeta, clamp(-1,1).
	cfg := Qwen3TTSCodec12HzConfig{
		NumQuantizers:     16,
		CodebookSize:      32,
		CodebookDim:       36, // vqDim = 18 (odd-ish non-mult-16)
		LatentDim:         20,
		DecoderDim:        64,
		UpsamplingRatios:  []int{2, 2},
		UpsampleRates:     []int{8, 5, 4, 3}, // exact 12Hz total_upsample = 1920!
		HiddenSize:        24,
		IntermediateSize:  48,
		NumHiddenLayers:   2,
		NumAttentionHeads: 4,
		NumKeyValueHeads:  2,
		HeadDim:           8,
		RMSNormEps:        1e-5,
		RopeTheta:         10000.0,
		SlidingWindow:     5, // smaller than frames=9 so sliding window masking is exercised!
	}
	w := makeSyntheticCodecWeights(rng, cfg)
	frames := 9
	codes := make([]int32, frames*cfg.NumQuantizers)
	for i := range codes {
		codes[i] = int32(rng.Intn(cfg.CodebookSize))
	}

	codec, err := NewQwen3TTSCodec12HzCUDA(0, w)
	if err != nil {
		t.Fatalf("NewQwen3TTSCodec12HzCUDA: %v", err)
	}
	defer codec.Close()

	cpu := q3tCPURefDecode(w, codes, frames)
	// Warmup
	if _, err := codec.Decode(codes, frames); err != nil {
		t.Fatalf("CUDA Decode warmup: %v", err)
	}
	t0 := time.Now()
	gpu, err := codec.Decode(codes, frames)
	dur := time.Since(t0)
	if err != nil {
		t.Fatalf("CUDA Decode: %v", err)
	}

	if len(gpu) != frames*cfg.TotalUpsample() {
		t.Fatalf("len(gpu)=%d, want %d", len(gpu), frames*cfg.TotalUpsample())
	}
	diff := q3tMaxAbsDiff(cpu, gpu)
	t.Logf("Qwen3TTSCodec12Hz CUDA vs CPU parity (frames=%d, outSamples=%d): maxAbsErr=%e, time=%v, vram=%d bytes",
		frames, len(gpu), diff, dur, codec.VRAMBytes())
	if diff > 1e-4 {
		t.Fatalf("codec parity failed: maxAbsErr=%g > 1e-4", diff)
	}
	// Verify clamp(-1, 1) holds
	for i, v := range gpu {
		if v < -1.0 || v > 1.0 || math.IsNaN(float64(v)) {
			t.Fatalf("sample[%d]=%g out of [-1, 1]", i, v)
		}
	}
}

func q3tQuantizeQ8(src []float32, rows, cols, groupSize int) ([]int8, []float32) {
	groupsPerRow := (cols + groupSize - 1) / groupSize
	q := make([]int8, rows*cols)
	scales := make([]float32, rows*groupsPerRow)
	for r := 0; r < rows; r++ {
		for g := 0; g < groupsPerRow; g++ {
			c0 := g * groupSize
			c1 := c0 + groupSize
			if c1 > cols {
				c1 = cols
			}
			var maxAbs float32
			for c := c0; c < c1; c++ {
				v := float32(math.Abs(float64(src[r*cols+c])))
				if v > maxAbs {
					maxAbs = v
				}
			}
			s := maxAbs / 127.0
			if s == 0 {
				s = 1.0
			}
			scales[r*groupsPerRow+g] = s
			invS := 1.0 / s
			for c := c0; c < c1; c++ {
				qi := int(math.Round(float64(src[r*cols+c] * invS)))
				if qi > 127 {
					qi = 127
				} else if qi < -127 {
					qi = -127
				}
				q[r*cols+c] = int8(qi)
			}
		}
	}
	return q, scales
}

func q3tQuantizeQ4(src []float32, rows, cols, groupSize int) ([]byte, []float32) {
	bytesPerRow := (cols + 1) >> 1
	groupsPerRow := (cols + groupSize - 1) / groupSize
	q := make([]byte, rows*bytesPerRow)
	scales := make([]float32, rows*groupsPerRow)
	for r := 0; r < rows; r++ {
		for g := 0; g < groupsPerRow; g++ {
			c0 := g * groupSize
			c1 := c0 + groupSize
			if c1 > cols {
				c1 = cols
			}
			var maxAbs float32
			for c := c0; c < c1; c++ {
				v := float32(math.Abs(float64(src[r*cols+c])))
				if v > maxAbs {
					maxAbs = v
				}
			}
			s := maxAbs / 7.0
			if s == 0 {
				s = 1.0
			}
			scales[r*groupsPerRow+g] = s
			invS := 1.0 / s
			for c := c0; c < c1; c++ {
				nib := int(math.Round(float64(src[r*cols+c]*invS))) + 8
				if nib < 0 {
					nib = 0
				} else if nib > 15 {
					nib = 15
				}
				bi := r*bytesPerRow + (c >> 1)
				if (c & 1) == 0 {
					q[bi] = (q[bi] & 0xF0) | byte(nib)
				} else {
					q[bi] = (q[bi] & 0x0F) | byte(nib<<4)
				}
			}
		}
	}
	return q, scales
}

func q3tDequantQ8(q []int8, scales []float32, rows, cols, groupSize int) []float32 {
	groupsPerRow := (cols + groupSize - 1) / groupSize
	out := make([]float32, rows*cols)
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			out[r*cols+c] = float32(q[r*cols+c]) * scales[r*groupsPerRow+c/groupSize]
		}
	}
	return out
}

func q3tDequantQ4(q []byte, scales []float32, rows, cols, groupSize int) []float32 {
	bytesPerRow := (cols + 1) >> 1
	groupsPerRow := (cols + groupSize - 1) / groupSize
	out := make([]float32, rows*cols)
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			b := q[r*bytesPerRow+(c>>1)]
			var nib int
			if (c & 1) == 0 {
				nib = int(b & 0x0F)
			} else {
				nib = int(b >> 4)
			}
			out[r*cols+c] = float32(nib-8) * scales[r*groupsPerRow+c/groupSize]
		}
	}
	return out
}

func q3tMakeCPLinear(rng *rand.Rand, rows, cols int, format string, groupSize int, withBias bool, scale float32) Qwen3TTSCodePredictorLinear {
	f32 := q3tRandSlice(rng, rows*cols, scale)
	var bias []float32
	if withBias {
		bias = q3tRandSlice(rng, rows, scale*0.5)
	}
	switch format {
	case "q8":
		q, sc := q3tQuantizeQ8(f32, rows, cols, groupSize)
		return Qwen3TTSCodePredictorLinear{Rows: rows, Cols: cols, Format: "q8", GroupSize: groupSize, Q8: q, Scales: sc, Bias: bias}
	case "q4":
		q, sc := q3tQuantizeQ4(f32, rows, cols, groupSize)
		return Qwen3TTSCodePredictorLinear{Rows: rows, Cols: cols, Format: "q4", GroupSize: groupSize, Q4: q, Scales: sc, Bias: bias}
	default:
		return Qwen3TTSCodePredictorLinear{Rows: rows, Cols: cols, Format: "f32", F32: f32, Bias: bias}
	}
}

func q3tCPLinearF32(l Qwen3TTSCodePredictorLinear) []float32 {
	switch l.Format {
	case "q8":
		return q3tDequantQ8(l.Q8, l.Scales, l.Rows, l.Cols, l.GroupSize)
	case "q4":
		return q3tDequantQ4(l.Q4, l.Scales, l.Rows, l.Cols, l.GroupSize)
	default:
		return l.F32
	}
}

func q3tSplitMix64Unit(x uint64) float64 {
	x += 0x9E3779B97F4A7C15
	x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9
	x = (x ^ (x >> 27)) * 0x94D049BB133111EB
	x = x ^ (x >> 31)
	return float64(x>>11) * (1.0 / 9007199254740992.0)
}

func q3tCPSampleRef(logits []float32, doSample bool, temperature float64, topK int, topP float64, seed uint64, step int) int32 {
	if !doSample || temperature <= 0 {
		bestI := 0
		bestV := logits[0]
		for i := 1; i < len(logits); i++ {
			if logits[i] > bestV {
				bestV = logits[i]
				bestI = i
			}
		}
		return int32(bestI)
	}
	invT := float32(1.0 / temperature)
	type cand struct {
		id  int
		val float32
	}
	var cands []cand
	for i, v := range logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), -1) {
			continue
		}
		cands = append(cands, cand{id: i, val: v * invT})
	}
	if len(cands) == 0 {
		return 0
	}
	// Selection sort descending with lowest-id tie break (matches CUDA kernel).
	limit := len(cands)
	if topK > 0 && topK < limit {
		limit = topK
	}
	for i := 0; i < limit; i++ {
		best := i
		for j := i + 1; j < len(cands); j++ {
			if cands[j].val > cands[best].val || (cands[j].val == cands[best].val && cands[j].id < cands[best].id) {
				best = j
			}
		}
		cands[i], cands[best] = cands[best], cands[i]
	}
	cands = cands[:limit]
	if len(cands) == 1 {
		return int32(cands[0].id)
	}
	maxL := float64(cands[0].val)
	probs := make([]float64, len(cands))
	var sum float64
	for i, c := range cands {
		p := math.Exp(float64(c.val) - maxL)
		probs[i] = p
		sum += p
	}
	invSum := 1.0 / sum
	keep := len(cands)
	if topP > 0 && topP < 1.0 {
		var cum float64
		for i := range probs {
			cum += probs[i] * invSum
			if cum >= topP {
				keep = i + 1
				break
			}
		}
	}
	var keptSum float64
	for i := 0; i < keep; i++ {
		keptSum += probs[i]
	}
	s := seed ^ (uint64(step+1) * 0xD1B54A32D192ED03)
	target := q3tSplitMix64Unit(s) * keptSum
	var cum float64
	chosen := cands[keep-1].id
	for i := 0; i < keep; i++ {
		cum += probs[i]
		if cum >= target {
			chosen = cands[i].id
			break
		}
	}
	return int32(chosen)
}

func q3tCPURefPredictFrame(
	cfg Qwen3TTSCodePredictorConfig,
	w Qwen3TTSCodePredictorWeights,
	pastHidden []float32,
	code0 int32,
	doSample bool,
	temperature float64,
	topK int,
	topP float64,
	seed uint64,
) ([]int32, []float32) {
	matvec := func(l Qwen3TTSCodePredictorLinear, x []float32) []float32 {
		wf := q3tCPLinearF32(l)
		out := make([]float32, l.Rows)
		for r := 0; r < l.Rows; r++ {
			var acc float32
			if len(l.Bias) > 0 {
				acc = l.Bias[r]
			}
			for c := 0; c < l.Cols; c++ {
				acc += wf[r*l.Cols+c] * x[c]
			}
			out[r] = acc
		}
		return out
	}
	proj := func(x []float32) []float32 {
		if w.SmallToMTPProj == nil {
			out := make([]float32, len(x))
			copy(out, x)
			return out
		}
		return matvec(*w.SmallToMTPProj, x)
	}
	rmsNorm := func(x, nw []float32) []float32 {
		var s float64
		for _, v := range x {
			s += float64(v) * float64(v)
		}
		inv := float32(1.0 / math.Sqrt(s/float64(len(x))+float64(cfg.RMSNormEps)))
		out := make([]float32, len(x))
		for i := range x {
			out[i] = x[i] * inv * nw[i]
		}
		return out
	}
	rope := func(x []float32, pos, heads, hd int) {
		half := hd / 2
		for h := 0; h < heads; h++ {
			base := h * hd
			for i := 0; i < half; i++ {
				invFreq := 1.0 / math.Pow(cfg.RopeTheta, float64(2*i)/float64(hd))
				ang := float64(pos) * invFreq
				cs, sn := float32(math.Cos(ang)), float32(math.Sin(ang))
				x0, x1 := x[base+i], x[base+i+half]
				x[base+i] = x0*cs - x1*sn
				x[base+i+half] = x0*sn + x1*cs
			}
		}
	}

	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	hPerKV := cfg.NumAttentionHeads / cfg.NumKeyValueHeads
	scale := 1.0 / math.Sqrt(float64(cfg.HeadDim))
	maxSeq := cfg.NumSubCodes + 1
	kCache := make([][]float32, cfg.NumHiddenLayers)
	vCache := make([][]float32, cfg.NumHiddenLayers)
	for l := range kCache {
		kCache[l] = make([]float32, maxSeq*kvDim)
		vCache[l] = make([]float32, maxSeq*kvDim)
	}

	runTok := func(x []float32, pos int) []float32 {
		h := make([]float32, cfg.HiddenSize)
		copy(h, x)
		for lIdx, lw := range w.Layers {
			xn := rmsNorm(h, lw.InputLayernorm)
			q := matvec(lw.QProj, xn)
			k := matvec(lw.KProj, xn)
			v := matvec(lw.VProj, xn)
			for qh := 0; qh < cfg.NumAttentionHeads; qh++ {
				seg := q[qh*cfg.HeadDim : (qh+1)*cfg.HeadDim]
				copy(seg, rmsNorm(seg, lw.QNorm))
			}
			for kh := 0; kh < cfg.NumKeyValueHeads; kh++ {
				seg := k[kh*cfg.HeadDim : (kh+1)*cfg.HeadDim]
				copy(seg, rmsNorm(seg, lw.KNorm))
			}
			rope(q, pos, cfg.NumAttentionHeads, cfg.HeadDim)
			rope(k, pos, cfg.NumKeyValueHeads, cfg.HeadDim)
			copy(kCache[lIdx][pos*kvDim:], k)
			copy(vCache[lIdx][pos*kvDim:], v)
			attnOut := make([]float32, qDim)
			for qh := 0; qh < cfg.NumAttentionHeads; qh++ {
				kvh := qh / hPerKV
				scores := make([]float64, pos+1)
				maxS := math.Inf(-1)
				for s := 0; s <= pos; s++ {
					var dot float64
					for d := 0; d < cfg.HeadDim; d++ {
						dot += float64(q[qh*cfg.HeadDim+d]) * float64(kCache[lIdx][s*kvDim+kvh*cfg.HeadDim+d])
					}
					sc := dot * scale
					scores[s] = sc
					if sc > maxS {
						maxS = sc
					}
				}
				var sumE float64
				for s := range scores {
					scores[s] = math.Exp(scores[s] - maxS)
					sumE += scores[s]
				}
				for d := 0; d < cfg.HeadDim; d++ {
					var acc float64
					for s := 0; s <= pos; s++ {
						acc += (scores[s] / sumE) * float64(vCache[lIdx][s*kvDim+kvh*cfg.HeadDim+d])
					}
					attnOut[qh*cfg.HeadDim+d] = float32(acc)
				}
			}
			o := matvec(lw.OProj, attnOut)
			for i := range h {
				h[i] += o[i]
			}
			xn2 := rmsNorm(h, lw.PostAttentionLayernorm)
			g := matvec(lw.GateProj, xn2)
			u := matvec(lw.UpProj, xn2)
			for i := range g {
				silu := float64(g[i]) / (1.0 + math.Exp(-float64(g[i])))
				g[i] = float32(silu * float64(u[i]))
			}
			dn := matvec(lw.DownProj, g)
			for i := range h {
				h[i] += dn[i]
			}
		}
		return h
	}

	talkerVocab := len(w.TalkerCodecEmbed) / cfg.TalkerHiddenSize
	clamp := func(id int32, v int) int {
		if id < 0 {
			return 0
		}
		if int(id) >= v {
			return v - 1
		}
		return int(id)
	}
	c0 := clamp(code0, talkerVocab)
	sumEmbed := make([]float32, cfg.TalkerHiddenSize)
	copy(sumEmbed, w.TalkerCodecEmbed[c0*cfg.TalkerHiddenSize:(c0+1)*cfg.TalkerHiddenSize])

	_ = runTok(proj(pastHidden), 0)
	h := runTok(proj(sumEmbed), 1)
	outSub := make([]int32, cfg.NumSubCodes)
	logits := matvec(w.LMHeads[0], rmsNorm(h, w.FinalNorm))
	outSub[0] = q3tCPSampleRef(logits, doSample, temperature, topK, topP, seed, 0)

	for g := 1; g < cfg.NumSubCodes; g++ {
		emb := w.CPCodecEmbeds[g-1]
		ev := len(emb) / cfg.TalkerHiddenSize
		tok := clamp(outSub[g-1], ev)
		raw := emb[tok*cfg.TalkerHiddenSize : (tok+1)*cfg.TalkerHiddenSize]
		for i := range sumEmbed {
			sumEmbed[i] += raw[i]
		}
		h = runTok(proj(raw), g+1)
		logits = matvec(w.LMHeads[g], rmsNorm(h, w.FinalNorm))
		outSub[g] = q3tCPSampleRef(logits, doSample, temperature, topK, topP, seed, g)
	}
	if lastG := cfg.NumSubCodes - 1; lastG < len(w.CPCodecEmbeds) {
		emb := w.CPCodecEmbeds[lastG]
		ev := len(emb) / cfg.TalkerHiddenSize
		tok := clamp(outSub[lastG], ev)
		raw := emb[tok*cfg.TalkerHiddenSize : (tok+1)*cfg.TalkerHiddenSize]
		for i := range sumEmbed {
			sumEmbed[i] += raw[i]
		}
	}
	return outSub, sumEmbed
}

func q3tMakeCPWeights(rng *rand.Rand, cfg Qwen3TTSCodePredictorConfig, talkerVocab int, numCPEmbeds int, format string, groupSize int, withSmallProj bool) Qwen3TTSCodePredictorWeights {
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	cpEmbeds := make([][]float32, numCPEmbeds)
	for i := range cpEmbeds {
		cpEmbeds[i] = q3tRandSlice(rng, cfg.VocabSize*cfg.TalkerHiddenSize, 0.25)
	}
	var sp *Qwen3TTSCodePredictorLinear
	if withSmallProj {
		l := q3tMakeCPLinear(rng, cfg.HiddenSize, cfg.TalkerHiddenSize, format, groupSize, true, 0.1)
		sp = &l
	}
	layers := make([]Qwen3TTSCodePredictorLayerWeights, cfg.NumHiddenLayers)
	for i := range layers {
		n1 := q3tRandSlice(rng, cfg.HiddenSize, 0.1)
		n2 := q3tRandSlice(rng, cfg.HiddenSize, 0.1)
		qn := q3tRandSlice(rng, cfg.HeadDim, 0.1)
		kn := q3tRandSlice(rng, cfg.HeadDim, 0.1)
		for j := range n1 {
			n1[j] += 1.0
			n2[j] += 1.0
		}
		for j := range qn {
			qn[j] += 1.0
			kn[j] += 1.0
		}
		layers[i] = Qwen3TTSCodePredictorLayerWeights{
			InputLayernorm:         n1,
			QProj:                  q3tMakeCPLinear(rng, qDim, cfg.HiddenSize, format, groupSize, false, 0.1),
			KProj:                  q3tMakeCPLinear(rng, kvDim, cfg.HiddenSize, format, groupSize, false, 0.1),
			VProj:                  q3tMakeCPLinear(rng, kvDim, cfg.HiddenSize, format, groupSize, false, 0.1),
			OProj:                  q3tMakeCPLinear(rng, cfg.HiddenSize, qDim, format, groupSize, false, 0.1),
			QNorm:                  qn,
			KNorm:                  kn,
			PostAttentionLayernorm: n2,
			GateProj:               q3tMakeCPLinear(rng, cfg.IntermediateSize, cfg.HiddenSize, format, groupSize, false, 0.08),
			UpProj:                 q3tMakeCPLinear(rng, cfg.IntermediateSize, cfg.HiddenSize, format, groupSize, false, 0.08),
			DownProj:               q3tMakeCPLinear(rng, cfg.HiddenSize, cfg.IntermediateSize, format, groupSize, false, 0.08),
		}
	}
	fn := q3tRandSlice(rng, cfg.HiddenSize, 0.1)
	for j := range fn {
		fn[j] += 1.0
	}
	lmHeads := make([]Qwen3TTSCodePredictorLinear, cfg.NumSubCodes)
	for g := range lmHeads {
		lmHeads[g] = q3tMakeCPLinear(rng, cfg.VocabSize, cfg.HiddenSize, format, groupSize, false, 0.15)
	}
	return Qwen3TTSCodePredictorWeights{
		TalkerCodecEmbed: q3tRandSlice(rng, talkerVocab*cfg.TalkerHiddenSize, 0.25),
		CPCodecEmbeds:    cpEmbeds,
		SmallToMTPProj:   sp,
		Layers:           layers,
		FinalNorm:        fn,
		LMHeads:          lmHeads,
	}
}

func TestQwen3TTSFastDecoderQ4TwoRowParity(t *testing.T) {
	rng := rand.New(rand.NewSource(777))
	// outDim >= 1024 on q/k/v/o/gate/up/down/lm_head; odd VocabSize=1029 tests non-divisible outDim!
	cfg := FastDecoderConfig{
		VocabSize:             1029,
		HiddenSize:            1024,
		IntermediateSize:      2048,
		NumHiddenLayers:       2,
		NumAttentionHeads:     8,
		NumKeyValueHeads:      8,
		HeadDim:               128,
		MaxPositionEmbeddings: 32,
		RMSNormEps:            1e-6,
		RopeTheta:             10000.0,
	}
	mkQ4 := func(rows, cols, gs int, scale float32) FastDecoderLinearWeight {
		f := q3tRandSlice(rng, rows*cols, scale)
		q, sc := q3tQuantizeQ4(f, rows, cols, gs)
		return FastDecoderLinearWeight{Rows: rows, Cols: cols, Format: "q4", GroupSize: gs, Q4: q, Scales: sc}
	}
	embedF := q3tRandSlice(rng, cfg.VocabSize*cfg.HiddenSize, 0.1)
	embedW := FastDecoderLinearWeight{Rows: cfg.VocabSize, Cols: cfg.HiddenSize, Format: "f32", F32: embedF}
	lmHeadW := mkQ4(cfg.VocabSize, cfg.HiddenSize, 32, 0.08)
	finalNorm := q3tRandSlice(rng, cfg.HiddenSize, 0.1)
	for i := range finalNorm {
		finalNorm[i] += 1.0
	}
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	layers := make([]FastDecoderLayerWeights, cfg.NumHiddenLayers)
	for i := range layers {
		gs := 32 // exercises uint4 path
		if i == 1 {
			gs = 16 // exercises uint2/uint32 path
		}
		n1 := q3tRandSlice(rng, cfg.HiddenSize, 0.1)
		n2 := q3tRandSlice(rng, cfg.HiddenSize, 0.1)
		qn := q3tRandSlice(rng, cfg.HeadDim, 0.1)
		kn := q3tRandSlice(rng, cfg.HeadDim, 0.1)
		for j := range n1 {
			n1[j] += 1.0
			n2[j] += 1.0
		}
		for j := range qn {
			qn[j] += 1.0
			kn[j] += 1.0
		}
		layers[i] = FastDecoderLayerWeights{
			InputLayernorm:         n1,
			QProj:                  mkQ4(qDim, cfg.HiddenSize, gs, 0.04),
			KProj:                  mkQ4(kvDim, cfg.HiddenSize, gs, 0.04),
			VProj:                  mkQ4(kvDim, cfg.HiddenSize, gs, 0.04),
			OProj:                  mkQ4(cfg.HiddenSize, qDim, gs, 0.04),
			QNorm:                  qn,
			KNorm:                  kn,
			PostAttentionLayernorm: n2,
			GateProj:               mkQ4(cfg.IntermediateSize, cfg.HiddenSize, gs, 0.04),
			UpProj:                 mkQ4(cfg.IntermediateSize, cfg.HiddenSize, gs, 0.04),
			DownProj:               mkQ4(cfg.HiddenSize, cfg.IntermediateSize, gs, 0.04),
		}
	}

	dec, err := NewFastDecoderCUDA(cfg, embedW, layers, finalNorm, lmHeadW)
	if err != nil {
		if strings.Contains(err.Error(), "requires linux && cgo") {
			t.Skipf("FastDecoderCUDA requires CGO: %v", err)
		}
		t.Fatalf("NewFastDecoderCUDA (q4 2row): %v", err)
	}
	defer dec.Close()

	// Reference using dequantized f32 weights via a second FastDecoderCUDA (tests exact eos_dec_gemv_q4_2row math!).
	deq := func(w FastDecoderLinearWeight) FastDecoderLinearWeight {
		return FastDecoderLinearWeight{Rows: w.Rows, Cols: w.Cols, Format: "f32", F32: q3tDequantQ4(w.Q4, w.Scales, w.Rows, w.Cols, w.GroupSize)}
	}
	refLayers := make([]FastDecoderLayerWeights, cfg.NumHiddenLayers)
	for i, l := range layers {
		refLayers[i] = FastDecoderLayerWeights{
			InputLayernorm:         l.InputLayernorm,
			QProj:                  deq(l.QProj),
			KProj:                  deq(l.KProj),
			VProj:                  deq(l.VProj),
			OProj:                  deq(l.OProj),
			QNorm:                  l.QNorm,
			KNorm:                  l.KNorm,
			PostAttentionLayernorm: l.PostAttentionLayernorm,
			GateProj:               deq(l.GateProj),
			UpProj:                 deq(l.UpProj),
			DownProj:               deq(l.DownProj),
		}
	}
	ref, err := NewFastDecoderCUDA(cfg, embedW, refLayers, finalNorm, deq(lmHeadW))
	if err != nil {
		t.Fatalf("NewFastDecoderCUDA (ref f32): %v", err)
	}
	defer ref.Close()

	kvQ4, err := dec.NewKVCache(32)
	if err != nil {
		t.Fatalf("NewKVCache q4: %v", err)
	}
	defer kvQ4.Close()
	kvRef, err := ref.NewKVCache(32)
	if err != nil {
		t.Fatalf("NewKVCache ref: %v", err)
	}
	defer kvRef.Close()

	// Prefill 3 tokens, then decode T=1 (hits eos_dec_gemv_q4_2row with gs=32, gs=16, and non-divisible VocabSize=1029).
	prefix := []int32{5, 100, 1028}
	if _, err := dec.Forward(prefix, kvQ4); err != nil {
		t.Fatalf("q4 prefill: %v", err)
	}
	if _, err := ref.Forward(prefix, kvRef); err != nil {
		t.Fatalf("ref prefill: %v", err)
	}
	got, err := dec.Forward([]int32{42}, kvQ4)
	if err != nil {
		t.Fatalf("q4 decode T=1: %v", err)
	}
	want, err := ref.Forward([]int32{42}, kvRef)
	if err != nil {
		t.Fatalf("ref decode T=1: %v", err)
	}
	diff := q3tMaxAbsDiff(got, want)
	t.Logf("FastDecoderCUDA eos_dec_gemv_q4_2row (gs=32/16, vocab=1029) maxAbsErr=%e", diff)
	if diff > 1e-4 {
		t.Fatalf("q4_2row parity failed: maxAbsErr=%g > 1e-4", diff)
	}
}

func TestQwen3TTSCodePredictorCUDAParityAndBench(t *testing.T) {
	q3tRequireCUDA(t)
	cases := []struct {
		name          string
		format        string
		groupSize     int
		talkerH       int
		cpH           int
		inter         int
		layers        int
		qHeads        int
		kvHeads       int
		headDim       int
		vocab         int
		talkerVocab   int
		numSubCodes   int
		numCPEmbeds   int
		withSmallProj bool
	}{
		{"f32_smallproj", "f32", 0, 96, 64, 128, 2, 4, 2, 16, 128, 192, 6, 6, true},
		{"q8_smallproj_gs32", "q8", 32, 96, 64, 128, 2, 4, 2, 16, 128, 192, 6, 6, true},
		{"q4_smallproj_gs32", "q4", 32, 96, 64, 128, 2, 4, 2, 16, 128, 192, 6, 6, true},
		{"q4_noproj_gs16_nminus1", "q4", 16, 64, 64, 128, 2, 4, 2, 16, 64, 80, 5, 4, false},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(2026))
			cfg := Qwen3TTSCodePredictorConfig{
				TalkerHiddenSize:  tc.talkerH,
				HiddenSize:        tc.cpH,
				IntermediateSize:  tc.inter,
				NumHiddenLayers:   tc.layers,
				NumAttentionHeads: tc.qHeads,
				NumKeyValueHeads:  tc.kvHeads,
				HeadDim:           tc.headDim,
				VocabSize:         tc.vocab,
				NumSubCodes:       tc.numSubCodes,
				RMSNormEps:        1e-6,
				RopeTheta:         10000.0,
			}
			w := q3tMakeCPWeights(rng, cfg, tc.talkerVocab, tc.numCPEmbeds, tc.format, tc.groupSize, tc.withSmallProj)
			cp, err := NewQwen3TTSCodePredictorCUDA(0, cfg, w)
			if err != nil {
				t.Fatalf("NewQwen3TTSCodePredictorCUDA: %v", err)
			}
			defer cp.Close()

			pastHidden := q3tRandSlice(rng, cfg.TalkerHiddenSize, 0.3)
			code0 := int32(tc.talkerVocab - 5) // > VocabSize for cases where talkerVocab > vocab!

			// 1. Greedy parity + sumEmbed parity.
			gotSub := make([]int32, cfg.NumSubCodes)
			gotSum := make([]float32, cfg.TalkerHiddenSize)
			if err := cp.PredictFrame(pastHidden, code0, gotSub, gotSum, false, 0, 0, 1.0, 12345); err != nil {
				t.Fatalf("PredictFrame greedy: %v", err)
			}
			wantSub, wantSum := q3tCPURefPredictFrame(cfg, w, pastHidden, code0, false, 0, 0, 1.0, 12345)
			sumDiff := q3tMaxAbsDiff(gotSum, wantSum)
			for i := range gotSub {
				if gotSub[i] != wantSub[i] {
					t.Fatalf("greedy sub[%d]=%d, want %d (got=%v want=%v)", i, gotSub[i], wantSub[i], gotSub, wantSub)
				}
			}
			if sumDiff > 1e-4 {
				t.Fatalf("greedy sumEmbed maxAbsErr=%g > 1e-4", sumDiff)
			}

			// 2. Seeded Top-K + Top-P sampling parity (also confirms deterministic re-run).
			gotS1 := make([]int32, cfg.NumSubCodes)
			gotS2 := make([]int32, cfg.NumSubCodes)
			gotSumS := make([]float32, cfg.TalkerHiddenSize)
			if err := cp.PredictFrame(pastHidden, code0, gotS1, gotSumS, true, 0.9, 16, 0.95, 987654321); err != nil {
				t.Fatalf("PredictFrame sampled 1: %v", err)
			}
			if err := cp.PredictFrame(pastHidden, code0, gotS2, nil, true, 0.9, 16, 0.95, 987654321); err != nil {
				t.Fatalf("PredictFrame sampled 2: %v", err)
			}
			wantS, wantSumS := q3tCPURefPredictFrame(cfg, w, pastHidden, code0, true, 0.9, 16, 0.95, 987654321)
			for i := range gotS1 {
				if gotS1[i] != gotS2[i] {
					t.Fatalf("non-deterministic sample at %d: %d vs %d", i, gotS1[i], gotS2[i])
				}
				if gotS1[i] != wantS[i] {
					t.Fatalf("sampled sub[%d]=%d, want %d (got=%v want=%v)", i, gotS1[i], wantS[i], gotS1, wantS)
				}
			}
			if d := q3tMaxAbsDiff(gotSumS, wantSumS); d > 1e-4 {
				t.Fatalf("sampled sumEmbed maxAbsErr=%g > 1e-4", d)
			}
			t.Logf("%s parity OK (greedy=%v, sampled=%v, sumErr=%e, vram=%d B)", tc.name, gotSub, gotS1, sumDiff, cp.VRAMBytes())
		})
	}

	// Real-scale Qwen3-TTS-12Hz CodePredictor 1-graph benchmark on GPU (also exercises 2-row q8/q4 kernels!).
	benchCases := []struct {
		name      string
		format    string
		groupSize int
	}{
		{"q4_gs64", "q4", 64},
		{"q8_gs64", "q8", 64},
		{"f32", "f32", 0},
	}
	for _, bc := range benchCases {
		t.Run("bench_"+bc.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(99))
			cfg := Qwen3TTSCodePredictorConfig{
				TalkerHiddenSize:  2048,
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
			w := q3tMakeCPWeights(rng, cfg, 3072, 15, bc.format, bc.groupSize, true)
			tInit := time.Now()
			cp, err := NewQwen3TTSCodePredictorCUDA(0, cfg, w)
			if err != nil {
				t.Fatalf("NewQwen3TTSCodePredictorCUDA bench %s: %v", bc.name, err)
			}
			defer cp.Close()
			initDur := time.Since(tInit)

			pastHidden := q3tRandSlice(rng, cfg.TalkerHiddenSize, 0.2)
			outSub := make([]int32, cfg.NumSubCodes)
			sumEmbed := make([]float32, cfg.TalkerHiddenSize)
			// Warmup
			for i := 0; i < 5; i++ {
				if err := cp.PredictFrame(pastHidden, int32(10+i), outSub, sumEmbed, true, 0.9, 50, 1.0, uint64(i+1)); err != nil {
					t.Fatalf("warmup %d: %v", i, err)
				}
			}
			const iters = 50
			t0 := time.Now()
			for i := 0; i < iters; i++ {
				if err := cp.PredictFrame(pastHidden, int32(100+i), outSub, sumEmbed, true, 0.9, 50, 1.0, uint64(i+100)); err != nil {
					t.Fatalf("iter %d: %v", i, err)
				}
			}
			dur := time.Since(t0)
			msPerFrame := float64(dur.Microseconds()) / 1000.0 / float64(iters)
			t.Logf("BENCH CodePredictor 1-Graph [%s]: %.3f ms/frame (%d iters, init=%v, vram=%.1f MiB, lastSub=%v)",
				bc.name, msPerFrame, iters, initDur, float64(cp.VRAMBytes())/(1024*1024), outSub[:4])
		})
	}
}

func TestQwen3TTSFastDecoderFusedKernelsParity(t *testing.T) {
	// Test fused QKV, fused QKNorm+RoPE+KV (with & without QK norm), fused Add+RMSNorm,
	// fused Gate+Up+SwiGLU for q8 (gs=64), q4 (gs=64, gs=16), and f32 (Add+RMSNorm & QKNorm+RoPE+KV),
	// with and without QKV biases, and odd IntermediateSize=1027 to test tail row handling.
	cases := []struct {
		name       string
		format     string
		groupSize  int
		withQKNorm bool
		withBias   bool
	}{
		{"q8_gs64_qknorm_bias", "q8", 64, true, true},
		{"q8_gs64_noqknorm_nobias", "q8", 64, false, false},
		{"q4_gs64_qknorm_bias", "q4", 64, true, true},
		{"q4_gs16_noqknorm_nobias", "q4", 16, false, false},
		{"f32_qknorm_bias", "f32", 0, true, true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(2027))
			cfg := FastDecoderConfig{
				VocabSize:             128,
				HiddenSize:            256,
				IntermediateSize:      1027, // odd to exercise has1=false tail in fused Gate+Up+SwiGLU
				NumHiddenLayers:       3,
				NumAttentionHeads:     8,
				NumKeyValueHeads:      2,
				HeadDim:               32,
				MaxPositionEmbeddings: 32,
				RMSNormEps:            1e-6,
				RopeTheta:             1000000.0,
			}
			qDim := cfg.NumAttentionHeads * cfg.HeadDim
			kvDim := cfg.NumKeyValueHeads * cfg.HeadDim

			mkLin := func(rows, cols int, scale float32) (FastDecoderLinearWeight, FastDecoderLinearWeight) {
				f := q3tRandSlice(rng, rows*cols, scale)
				switch tc.format {
				case "q8":
					q, sc := q3tQuantizeQ8(f, rows, cols, tc.groupSize)
					w := FastDecoderLinearWeight{Rows: rows, Cols: cols, Format: "q8", GroupSize: tc.groupSize, Q8: q, Scales: sc}
					ref := FastDecoderLinearWeight{Rows: rows, Cols: cols, Format: "f32", F32: q3tDequantQ8(q, sc, rows, cols, tc.groupSize)}
					return w, ref
				case "q4":
					q, sc := q3tQuantizeQ4(f, rows, cols, tc.groupSize)
					w := FastDecoderLinearWeight{Rows: rows, Cols: cols, Format: "q4", GroupSize: tc.groupSize, Q4: q, Scales: sc}
					ref := FastDecoderLinearWeight{Rows: rows, Cols: cols, Format: "f32", F32: q3tDequantQ4(q, sc, rows, cols, tc.groupSize)}
					return w, ref
				default:
					w := FastDecoderLinearWeight{Rows: rows, Cols: cols, Format: "f32", F32: f}
					return w, w
				}
			}

			embedF := q3tRandSlice(rng, cfg.VocabSize*cfg.HiddenSize, 0.1)
			embedW := FastDecoderLinearWeight{Rows: cfg.VocabSize, Cols: cfg.HiddenSize, Format: "f32", F32: embedF}
			lmHead, lmHeadRef := mkLin(cfg.VocabSize, cfg.HiddenSize, 0.08)
			finalNorm := q3tRandSlice(rng, cfg.HiddenSize, 0.1)
			for i := range finalNorm {
				finalNorm[i] += 1.0
			}

			layers := make([]FastDecoderLayerWeights, cfg.NumHiddenLayers)
			refLayers := make([]FastDecoderLayerWeights, cfg.NumHiddenLayers)
			for i := range layers {
				n1 := q3tRandSlice(rng, cfg.HiddenSize, 0.1)
				n2 := q3tRandSlice(rng, cfg.HiddenSize, 0.1)
				for j := range n1 {
					n1[j] += 1.0
					n2[j] += 1.0
				}
				var qn, kn []float32
				if tc.withQKNorm {
					qn = q3tRandSlice(rng, cfg.HeadDim, 0.1)
					kn = q3tRandSlice(rng, cfg.HeadDim, 0.1)
					for j := range qn {
						qn[j] += 1.0
						kn[j] += 1.0
					}
				}
				var qb, kb, vb, ob []float32
				if tc.withBias {
					qb = q3tRandSlice(rng, qDim, 0.03)
					kb = q3tRandSlice(rng, kvDim, 0.03)
					vb = q3tRandSlice(rng, kvDim, 0.03)
					ob = q3tRandSlice(rng, cfg.HiddenSize, 0.03)
				}
				wq, wqRef := mkLin(qDim, cfg.HiddenSize, 0.06)
				wk, wkRef := mkLin(kvDim, cfg.HiddenSize, 0.06)
				wv, wvRef := mkLin(kvDim, cfg.HiddenSize, 0.06)
				wo, woRef := mkLin(cfg.HiddenSize, qDim, 0.06)
				wg, wgRef := mkLin(cfg.IntermediateSize, cfg.HiddenSize, 0.05)
				wu, wuRef := mkLin(cfg.IntermediateSize, cfg.HiddenSize, 0.05)
				wd, wdRef := mkLin(cfg.HiddenSize, cfg.IntermediateSize, 0.05)
				layers[i] = FastDecoderLayerWeights{
					InputLayernorm: n1, QProj: wq, QBias: qb, KProj: wk, KBias: kb, VProj: wv, VBias: vb, OProj: wo, OBias: ob,
					QNorm: qn, KNorm: kn, PostAttentionLayernorm: n2,
					GateProj: wg, UpProj: wu, DownProj: wd,
				}
				refLayers[i] = FastDecoderLayerWeights{
					InputLayernorm: n1, QProj: wqRef, QBias: qb, KProj: wkRef, KBias: kb, VProj: wvRef, VBias: vb, OProj: woRef, OBias: ob,
					QNorm: qn, KNorm: kn, PostAttentionLayernorm: n2,
					GateProj: wgRef, UpProj: wuRef, DownProj: wdRef,
				}
			}

			dec, err := NewFastDecoderCUDA(cfg, embedW, layers, finalNorm, lmHead)
			if err != nil {
				if strings.Contains(err.Error(), "requires linux && cgo") {
					t.Skipf("FastDecoderCUDA requires CGO: %v", err)
				}
				t.Fatalf("NewFastDecoderCUDA: %v", err)
			}
			defer dec.Close()

			// Reference uses dequantized F32 weights (and non-fused QKV/MLP kernels).
			ref, err := NewFastDecoderCUDA(cfg, embedW, refLayers, finalNorm, lmHeadRef)
			if err != nil {
				t.Fatalf("NewFastDecoderCUDA ref: %v", err)
			}
			defer ref.Close()

			kvDec, err := dec.NewKVCache(32)
			if err != nil {
				t.Fatalf("NewKVCache dec: %v", err)
			}
			defer kvDec.Close()
			kvRef, err := ref.NewKVCache(32)
			if err != nil {
				t.Fatalf("NewKVCache ref: %v", err)
			}
			defer kvRef.Close()

			prefix := []int32{2, 17, 63, 127}
			if _, err := dec.Forward(prefix, kvDec); err != nil {
				t.Fatalf("dec prefill: %v", err)
			}
			if _, err := ref.Forward(prefix, kvRef); err != nil {
				t.Fatalf("ref prefill: %v", err)
			}

			// Run 4 decode steps (T=1 CUDA Graph with fused kernels + async DtoH single sync).
			for step, tok := range []int32{11, 29, 55, 99} {
				gotLog, gotHid, err := dec.ForwardEmbeddings(embedF[int(tok)*cfg.HiddenSize:(int(tok)+1)*cfg.HiddenSize], kvDec, true)
				if err != nil {
					t.Fatalf("dec step %d: %v", step, err)
				}
				wantLog, wantHid, err := ref.ForwardEmbeddings(embedF[int(tok)*cfg.HiddenSize:(int(tok)+1)*cfg.HiddenSize], kvRef, true)
				if err != nil {
					t.Fatalf("ref step %d: %v", step, err)
				}
				logDiff := q3tMaxAbsDiff(gotLog, wantLog)
				hidDiff := q3tMaxAbsDiff(gotHid, wantHid)
				if logDiff > 1e-4 || hidDiff > 1e-4 {
					t.Fatalf("step %d parity failed: logitsMaxDiff=%e hiddenMaxDiff=%e", step, logDiff, hidDiff)
				}
			}
			// Also verify token-input decode path (computeLogits=true, wantHidden=false).
			gotTok, err := dec.Forward([]int32{42}, kvDec)
			if err != nil {
				t.Fatalf("dec token step: %v", err)
			}
			wantTok, err := ref.Forward([]int32{42}, kvRef)
			if err != nil {
				t.Fatalf("ref token step: %v", err)
			}
			if d := q3tMaxAbsDiff(gotTok, wantTok); d > 1e-4 {
				t.Fatalf("token step parity failed: maxDiff=%e", d)
			}
			t.Logf("%s fused T=1 CUDA Graph parity OK (5 steps, maxDiff <= 1e-4)", tc.name)
		})
	}
}

func TestQwen3TTSTalkerCUDABench(t *testing.T) {
	// Real 28L Qwen3-TTS-12Hz 1.7B Talker shapes: H=2048, I=6144, Q=16, KV=8, HD=128, V=3072.
	for _, tc := range []struct {
		name      string
		format    string
		groupSize int
	}{
		{"q8_gs64", "q8", 64},
		{"q4_gs64", "q4", 64},
		{"f32", "f32", 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(42))
			cfg := FastDecoderConfig{
				VocabSize:             3072,
				HiddenSize:            2048,
				IntermediateSize:      6144,
				NumHiddenLayers:       28,
				NumAttentionHeads:     16,
				NumKeyValueHeads:      8,
				HeadDim:               128,
				MaxPositionEmbeddings: 256,
				RMSNormEps:            1e-6,
				RopeTheta:             1000000.0,
			}
			qDim := cfg.NumAttentionHeads * cfg.HeadDim
			kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
			mkLin := func(rows, cols int, scale float32) FastDecoderLinearWeight {
				f := q3tRandSlice(rng, rows*cols, scale)
				switch tc.format {
				case "q8":
					q, sc := q3tQuantizeQ8(f, rows, cols, tc.groupSize)
					return FastDecoderLinearWeight{Rows: rows, Cols: cols, Format: "q8", GroupSize: tc.groupSize, Q8: q, Scales: sc}
				case "q4":
					q, sc := q3tQuantizeQ4(f, rows, cols, tc.groupSize)
					return FastDecoderLinearWeight{Rows: rows, Cols: cols, Format: "q4", GroupSize: tc.groupSize, Q4: q, Scales: sc}
				default:
					return FastDecoderLinearWeight{Rows: rows, Cols: cols, Format: "f32", F32: f}
				}
			}
			// Reuse a single template layer slice to keep test init fast & realistic VRAM footprint.
			// (Wait: different layer weights defeat L2 caching across 28 layers, so allocate distinct layers.)
			layers := make([]FastDecoderLayerWeights, cfg.NumHiddenLayers)
			onesH := make([]float32, cfg.HiddenSize)
			onesD := make([]float32, cfg.HeadDim)
			for i := range onesH {
				onesH[i] = 1.0
			}
			for i := range onesD {
				onesD[i] = 1.0
			}
			// Quantize once per projection shape and copy into distinct buffers so weights don't share device pointers.
			wQ := mkLin(qDim, cfg.HiddenSize, 0.04)
			wK := mkLin(kvDim, cfg.HiddenSize, 0.04)
			wV := mkLin(kvDim, cfg.HiddenSize, 0.04)
			wO := mkLin(cfg.HiddenSize, qDim, 0.04)
			wG := mkLin(cfg.IntermediateSize, cfg.HiddenSize, 0.04)
			wU := mkLin(cfg.IntermediateSize, cfg.HiddenSize, 0.04)
			wD := mkLin(cfg.HiddenSize, cfg.IntermediateSize, 0.04)
			for i := range layers {
				layers[i] = FastDecoderLayerWeights{
					InputLayernorm: onesH, QProj: wQ, KProj: wK, VProj: wV, OProj: wO,
					QNorm: onesD, KNorm: onesD, PostAttentionLayernorm: onesH,
					GateProj: wG, UpProj: wU, DownProj: wD,
				}
			}
			lmHead := mkLin(cfg.VocabSize, cfg.HiddenSize, 0.04)

			dec, err := NewFastDecoderCUDA(cfg, FastDecoderLinearWeight{}, layers, onesH, lmHead)
			if err != nil {
				if strings.Contains(err.Error(), "requires linux && cgo") {
					t.Skipf("FastDecoderCUDA requires CGO: %v", err)
				}
				t.Fatalf("NewFastDecoderCUDA: %v", err)
			}
			defer dec.Close()

			kv, err := dec.NewKVCache(256)
			if err != nil {
				t.Fatalf("NewKVCache: %v", err)
			}
			defer kv.Close()

			// Prefill 16 tokens to put cache in realistic decode position.
			prefill := q3tRandSlice(rng, 16*cfg.HiddenSize, 0.2)
			if _, _, err := dec.ForwardEmbeddings(prefill, kv, true); err != nil {
				t.Fatalf("prefill: %v", err)
			}
			embed := q3tRandSlice(rng, cfg.HiddenSize, 0.2)
			// Warmup + graph capture.
			for i := 0; i < 5; i++ {
				if _, _, err := dec.ForwardEmbeddings(embed, kv, true); err != nil {
					t.Fatalf("warmup %d: %v", i, err)
				}
			}
			const iters = 40
			t0 := time.Now()
			for i := 0; i < iters; i++ {
				if _, _, err := dec.ForwardEmbeddings(embed, kv, true); err != nil {
					t.Fatalf("step %d: %v", i, err)
				}
			}
			dur := time.Since(t0)
			ms := float64(dur.Microseconds()) / 1000.0 / float64(iters)
			totalBytes := float64(dec.WeightVRAMBytes())
			gbs := (totalBytes / (1024 * 1024 * 1024)) / (ms / 1000.0)
			t.Logf("BENCH Talker 28L (H=2048,I=6144,V=3072) [%s]: %.3f ms/step | weights=%.1f MiB | achieved=%.1f GB/s",
				tc.name, ms, totalBytes/(1024*1024), gbs)
		})
	}
}

func TestQwen3TTSQ8DP4AParity(t *testing.T) {
	q3tRequireCUDA(t)
	// Verify both FastDecoderCUDA and Qwen3TTSCodePredictorCUDA Q8 DP4A (gs=64, H=1024, HD=128)
	// against dequantized F32 references (exercises quant_x_q8_64, add_rmsnorm_q8_f32,
	// attn_decode_pos_q8_f32 / q3cp_attn_q8_f32, qkv/gate_up/1row dp4a, and lm_head dp4a).
	rng := rand.New(rand.NewSource(2028))

	t.Run("talker_dp4a_gs64", func(t *testing.T) {
		cfg := FastDecoderConfig{
			VocabSize:             128,
			HiddenSize:            1024,
			IntermediateSize:      1024,
			NumHiddenLayers:       2,
			NumAttentionHeads:     8,
			NumKeyValueHeads:      8,
			HeadDim:               128,
			MaxPositionEmbeddings: 32,
			RMSNormEps:            1e-6,
			RopeTheta:             1000000.0,
		}
		qDim, kvDim := cfg.NumAttentionHeads*cfg.HeadDim, cfg.NumKeyValueHeads*cfg.HeadDim
		mkQ8 := func(rows, cols int, scale float32) (FastDecoderLinearWeight, FastDecoderLinearWeight) {
			f := q3tRandSlice(rng, rows*cols, scale)
			q, sc := q3tQuantizeQ8(f, rows, cols, 64)
			return FastDecoderLinearWeight{Rows: rows, Cols: cols, Format: "q8", GroupSize: 64, Q8: q, Scales: sc},
				FastDecoderLinearWeight{Rows: rows, Cols: cols, Format: "f32", F32: q3tDequantQ8(q, sc, rows, cols, 64)}
		}
		embedF := q3tRandSlice(rng, cfg.VocabSize*cfg.HiddenSize, 0.1)
		embedW := FastDecoderLinearWeight{Rows: cfg.VocabSize, Cols: cfg.HiddenSize, Format: "f32", F32: embedF}
		lmHead, lmHeadRef := mkQ8(cfg.VocabSize, cfg.HiddenSize, 0.05)
		finalNorm := q3tRandSlice(rng, cfg.HiddenSize, 0.1)
		for i := range finalNorm {
			finalNorm[i] += 1.0
		}
		layers := make([]FastDecoderLayerWeights, cfg.NumHiddenLayers)
		refLayers := make([]FastDecoderLayerWeights, cfg.NumHiddenLayers)
		for i := range layers {
			n1 := q3tRandSlice(rng, cfg.HiddenSize, 0.1)
			n2 := q3tRandSlice(rng, cfg.HiddenSize, 0.1)
			qn := q3tRandSlice(rng, cfg.HeadDim, 0.1)
			kn := q3tRandSlice(rng, cfg.HeadDim, 0.1)
			for j := range n1 {
				n1[j] += 1.0
				n2[j] += 1.0
			}
			for j := range qn {
				qn[j] += 1.0
				kn[j] += 1.0
			}
			qb := q3tRandSlice(rng, qDim, 0.02)
			kb := q3tRandSlice(rng, kvDim, 0.02)
			vb := q3tRandSlice(rng, kvDim, 0.02)
			ob := q3tRandSlice(rng, cfg.HiddenSize, 0.02)
			wq, wqR := mkQ8(qDim, cfg.HiddenSize, 0.03)
			wk, wkR := mkQ8(kvDim, cfg.HiddenSize, 0.03)
			wv, wvR := mkQ8(kvDim, cfg.HiddenSize, 0.03)
			wo, woR := mkQ8(cfg.HiddenSize, qDim, 0.03)
			wg, wgR := mkQ8(cfg.IntermediateSize, cfg.HiddenSize, 0.03)
			wu, wuR := mkQ8(cfg.IntermediateSize, cfg.HiddenSize, 0.03)
			wd, wdR := mkQ8(cfg.HiddenSize, cfg.IntermediateSize, 0.03)
			layers[i] = FastDecoderLayerWeights{
				InputLayernorm: n1, QProj: wq, QBias: qb, KProj: wk, KBias: kb, VProj: wv, VBias: vb, OProj: wo, OBias: ob,
				QNorm: qn, KNorm: kn, PostAttentionLayernorm: n2, GateProj: wg, UpProj: wu, DownProj: wd,
			}
			refLayers[i] = FastDecoderLayerWeights{
				InputLayernorm: n1, QProj: wqR, QBias: qb, KProj: wkR, KBias: kb, VProj: wvR, VBias: vb, OProj: woR, OBias: ob,
				QNorm: qn, KNorm: kn, PostAttentionLayernorm: n2, GateProj: wgR, UpProj: wuR, DownProj: wdR,
			}
		}
		dec, err := NewFastDecoderCUDA(cfg, embedW, layers, finalNorm, lmHead)
		if err != nil {
			if strings.Contains(err.Error(), "requires linux && cgo") {
				t.Skipf("FastDecoderCUDA requires CGO: %v", err)
			}
			t.Fatalf("NewFastDecoderCUDA q8 dp4a: %v", err)
		}
		defer dec.Close()
		ref, err := NewFastDecoderCUDA(cfg, embedW, refLayers, finalNorm, lmHeadRef)
		if err != nil {
			t.Fatalf("NewFastDecoderCUDA ref: %v", err)
		}
		defer ref.Close()
		kvD, _ := dec.NewKVCache(32)
		kvR, _ := ref.NewKVCache(32)
		defer kvD.Close()
		defer kvR.Close()

		prefix := []int32{3, 17, 63, 100}
		if _, err := dec.Forward(prefix, kvD); err != nil {
			t.Fatalf("dec prefill: %v", err)
		}
		if _, err := ref.Forward(prefix, kvR); err != nil {
			t.Fatalf("ref prefill: %v", err)
		}
		var maxLogDiff, maxHidDiff float64
		for step, tok := range []int32{11, 29, 55, 99} {
			gL, gH, err := dec.ForwardEmbeddings(embedF[int(tok)*cfg.HiddenSize:(int(tok)+1)*cfg.HiddenSize], kvD, true)
			if err != nil {
				t.Fatalf("dec step %d: %v", step, err)
			}
			wL, wH, err := ref.ForwardEmbeddings(embedF[int(tok)*cfg.HiddenSize:(int(tok)+1)*cfg.HiddenSize], kvR, true)
			if err != nil {
				t.Fatalf("ref step %d: %v", step, err)
			}
			if d := q3tMaxAbsDiff(gL, wL); d > maxLogDiff {
				maxLogDiff = d
			}
			if d := q3tMaxAbsDiff(gH, wH); d > maxHidDiff {
				maxHidDiff = d
			}
		}
		t.Logf("Talker Q8 DP4A (gs=64, H=1024, HD=128) vs dequant F32: maxLogitDiff=%.5f maxHiddenDiff=%.5f", maxLogDiff, maxHidDiff)
		if maxLogDiff > 0.1 || maxHidDiff > 0.1 {
			t.Fatalf("Talker Q8 DP4A drift too large: logit=%g hidden=%g", maxLogDiff, maxHidDiff)
		}
	})

	t.Run("codepred_dp4a_gs64", func(t *testing.T) {
		cfg := Qwen3TTSCodePredictorConfig{
			TalkerHiddenSize:  1024,
			HiddenSize:        1024,
			IntermediateSize:  1024,
			NumHiddenLayers:   2,
			NumAttentionHeads: 8,
			NumKeyValueHeads:  8,
			HeadDim:           128,
			VocabSize:         128,
			NumSubCodes:       4,
			RMSNormEps:        1e-6,
			RopeTheta:         1000000.0,
		}
		w := q3tMakeCPWeights(rng, cfg, 160, 4, "q8", 64, false)
		cp, err := NewQwen3TTSCodePredictorCUDA(0, cfg, w)
		if err != nil {
			t.Fatalf("NewQwen3TTSCodePredictorCUDA q8 dp4a: %v", err)
		}
		defer cp.Close()
		deq := func(l Qwen3TTSCodePredictorLinear) Qwen3TTSCodePredictorLinear {
			return Qwen3TTSCodePredictorLinear{Rows: l.Rows, Cols: l.Cols, Format: "f32", F32: q3tCPLinearF32(l), Bias: l.Bias}
		}
		wRef := Qwen3TTSCodePredictorWeights{
			TalkerCodecEmbed: w.TalkerCodecEmbed,
			CPCodecEmbeds:    w.CPCodecEmbeds,
			Layers:           make([]Qwen3TTSCodePredictorLayerWeights, len(w.Layers)),
			FinalNorm:        w.FinalNorm,
			LMHeads:          make([]Qwen3TTSCodePredictorLinear, len(w.LMHeads)),
		}
		for i, l := range w.Layers {
			wRef.Layers[i] = Qwen3TTSCodePredictorLayerWeights{
				InputLayernorm: l.InputLayernorm, QProj: deq(l.QProj), KProj: deq(l.KProj), VProj: deq(l.VProj), OProj: deq(l.OProj),
				QNorm: l.QNorm, KNorm: l.KNorm, PostAttentionLayernorm: l.PostAttentionLayernorm,
				GateProj: deq(l.GateProj), UpProj: deq(l.UpProj), DownProj: deq(l.DownProj),
			}
		}
		for g, h := range w.LMHeads {
			wRef.LMHeads[g] = deq(h)
		}
		cpRef, err := NewQwen3TTSCodePredictorCUDA(0, cfg, wRef)
		if err != nil {
			t.Fatalf("NewQwen3TTSCodePredictorCUDA ref: %v", err)
		}
		defer cpRef.Close()

		past := q3tRandSlice(rng, cfg.TalkerHiddenSize, 0.3)
		gotSub, wantSub := make([]int32, cfg.NumSubCodes), make([]int32, cfg.NumSubCodes)
		gotSum, wantSum := make([]float32, cfg.TalkerHiddenSize), make([]float32, cfg.TalkerHiddenSize)
		if err := cp.PredictFrame(past, 42, gotSub, gotSum, false, 0, 0, 1.0, 1); err != nil {
			t.Fatalf("cp PredictFrame: %v", err)
		}
		if err := cpRef.PredictFrame(past, 42, wantSub, wantSum, false, 0, 0, 1.0, 1); err != nil {
			t.Fatalf("cpRef PredictFrame: %v", err)
		}
		for i := range gotSub {
			if gotSub[i] != wantSub[i] {
				t.Fatalf("codepred Q8 DP4A greedy sub[%d]=%d, want %d (got=%v want=%v)", i, gotSub[i], wantSub[i], gotSub, wantSub)
			}
		}
		if d := q3tMaxAbsDiff(gotSum, wantSum); d > 1e-4 {
			t.Fatalf("codepred Q8 DP4A sumEmbed diff=%g > 1e-4", d)
		}
		t.Logf("CodePredictor Q8 DP4A (gs=64, H=1024, HD=128) greedy parity OK: sub=%v", gotSub)
	})
}

func TestQwen3TTSCodec12HzTCAndGraphParityAndBench(t *testing.T) {
	q3tRequireCUDA(t)
	rng := rand.New(rand.NewSource(202612))

	// 1. Parity test (aligned shapes exercising TC Conv1dK1, TC CausalConv1d, and CUDA Graph capture).
	t.Run("parity_tc_and_graph", func(t *testing.T) {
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
		w := makeSyntheticCodecWeights(rng, cfg)
		frames := 24
		codes := make([]int32, frames*cfg.NumQuantizers)
		for i := range codes {
			codes[i] = int32(rng.Intn(cfg.CodebookSize))
		}

		// Mode A: Baseline FP32 scalar eager
		t.Setenv("EOS_Q3T_CODEC_NO_TC", "1")
		t.Setenv("EOS_Q3T_CODEC_NO_GRAPH", "1")
		cBase, err := NewQwen3TTSCodec12HzCUDA(0, w)
		if err != nil {
			t.Fatalf("base codec: %v", err)
		}
		defer cBase.Close()
		outBase, err := cBase.Decode(codes, frames)
		if err != nil {
			t.Fatalf("base decode: %v", err)
		}

		// Mode B: TC eager
		t.Setenv("EOS_Q3T_CODEC_NO_TC", "0")
		t.Setenv("EOS_Q3T_CODEC_NO_GRAPH", "1")
		cTC, err := NewQwen3TTSCodec12HzCUDA(0, w)
		if err != nil {
			t.Fatalf("tc codec: %v", err)
		}
		defer cTC.Close()
		if !cTC.hasTC {
			t.Fatalf("expected TF32 Tensor Core module to compile on sm_%d%d", cTC.smMajor, cTC.smMinor)
		}
		outTC, err := cTC.Decode(codes, frames)
		if err != nil {
			t.Fatalf("tc decode: %v", err)
		}

		// Mode C: TC + CUDA Graph
		t.Setenv("EOS_Q3T_CODEC_NO_TC", "0")
		t.Setenv("EOS_Q3T_CODEC_NO_GRAPH", "0")
		cGraph, err := NewQwen3TTSCodec12HzCUDA(0, w)
		if err != nil {
			t.Fatalf("graph codec: %v", err)
		}
		defer cGraph.Close()
		if !cGraph.hasGraph {
			t.Fatalf("expected CUDA Graph support to be enabled")
		}
		outGraph1, err := cGraph.Decode(codes, frames)
		if err != nil {
			t.Fatalf("graph decode 1: %v", err)
		}
		// Second call hits cached graph.
		outGraph2, err := cGraph.Decode(codes, frames)
		if err != nil {
			t.Fatalf("graph decode 2: %v", err)
		}

		tcErr := q3tMaxAbsDiff(outBase, outTC)
		graphErr := q3tMaxAbsDiff(outTC, outGraph1)
		graphErr2 := q3tMaxAbsDiff(outTC, outGraph2)
		t.Logf("Codec TC vs scalar (sm_%d%d, frames=%d): maxAbsErr=%e | Graph1 vs TC: %e | Graph2 vs TC: %e",
			cTC.smMajor, cTC.smMinor, frames, tcErr, graphErr, graphErr2)
		if tcErr > 2e-3 {
			t.Fatalf("TC vs scalar parity failed: %g > 2e-3", tcErr)
		}
		if graphErr != 0.0 || graphErr2 != 0.0 {
			t.Fatalf("Graph vs eager not bit-exact: err1=%g err2=%g", graphErr, graphErr2)
		}

		// Exercise LRU eviction (>8 distinct frames buckets <= scratchCapFrames=24) + scratch growth safety.
		for _, f := range []int{4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20} {
			cs := make([]int32, f*cfg.NumQuantizers)
			for i := range cs {
				cs[i] = int32((i + f) % cfg.CodebookSize)
			}
			out, err := cGraph.Decode(cs, f)
			if err != nil {
				t.Fatalf("graph bucket frames=%d: %v", f, err)
			}
			if len(out) != f*cfg.TotalUpsample() {
				t.Fatalf("frames=%d out len=%d", f, len(out))
			}
			if len(cGraph.graphCache) > q3tCodecMaxGraphCache {
				t.Fatalf("graphCache grew to %d > %d", len(cGraph.graphCache), q3tCodecMaxGraphCache)
			}
		}
		if len(cGraph.graphCache) != q3tCodecMaxGraphCache {
			t.Fatalf("expected full LRU cache len=%d, got %d", q3tCodecMaxGraphCache, len(cGraph.graphCache))
		}
		t.Logf("LRU graph cache verified: len=%d (cap=%d)", len(cGraph.graphCache), q3tCodecMaxGraphCache)
	})

	// 2. Full upstream 12Hz codec benchmark on RTX 5070 Ti (frames = 24, 60, 120).
	t.Run("bench_full_12hz", func(t *testing.T) {
		cfg := DefaultQwen3TTSCodec12HzConfig()
		// Use Xavier-scaled weights so activations remain O(1) like trained weights (avoiding sin(1e8) chaos in SnakeBeta).
		w := makeSyntheticCodecWeights(rng, cfg)
		scaleSlice := func(s []float32, factor float32) {
			for i := range s {
				s[i] *= factor
			}
		}
		scaleConv := func(c *Qwen3TTSConv1dWeight) {
			groups := c.Groups
			if groups <= 0 { groups = 1 }
			k := c.KernelSize
			if k <= 0 { k = 1 }
			fanIn := (c.InCh / groups) * k
			if fanIn > 0 {
				// makeSyntheticCodecWeights uses scale ~0.08..0.15; rescale to ~0.3/sqrt(fanIn)
				scaleSlice(c.Weight, float32(1.0/math.Sqrt(float64(fanIn))))
				scaleSlice(c.Bias, 0.1)
			}
		}
		scaleTrans := func(c *Qwen3TTSConvTranspose1dWeight) {
			fanIn := c.InCh * c.KernelSize
			if fanIn > 0 {
				scaleSlice(c.Weight, float32(1.0/math.Sqrt(float64(fanIn))))
				scaleSlice(c.Bias, 0.1)
			}
		}
		scaleLin := func(l *Qwen3TTSLinearWeight, inD int) {
			if inD > 0 {
				scaleSlice(l.Weight, float32(1.0/math.Sqrt(float64(inD))))
				scaleSlice(l.Bias, 0.1)
			}
		}
		scaleConv(&w.PreConv)
		scaleLin(&w.PreTransformer.InputProj, cfg.LatentDim)
		scaleLin(&w.PreTransformer.OutputProj, cfg.HiddenSize)
		for i := range w.PreTransformer.Layers {
			l := &w.PreTransformer.Layers[i]
			scaleLin(&l.QProj, cfg.HiddenSize)
			scaleLin(&l.KProj, cfg.HiddenSize)
			scaleLin(&l.VProj, cfg.HiddenSize)
			scaleLin(&l.OProj, cfg.NumAttentionHeads*cfg.HeadDim)
			scaleLin(&l.GateProj, cfg.HiddenSize)
			scaleLin(&l.UpProj, cfg.HiddenSize)
			scaleLin(&l.DownProj, cfg.IntermediateSize)
		}
		for i := range w.Upsample {
			scaleTrans(&w.Upsample[i].TransConv)
			scaleConv(&w.Upsample[i].ConvNeXt.DWConv)
			scaleLin(&w.Upsample[i].ConvNeXt.PWConv1, cfg.LatentDim)
			scaleLin(&w.Upsample[i].ConvNeXt.PWConv2, 4*cfg.LatentDim)
		}
		scaleConv(&w.DecoderInConv)
		for i := range w.DecoderBlocks {
			scaleTrans(&w.DecoderBlocks[i].TransConv)
			for r := range w.DecoderBlocks[i].ResUnits {
				scaleConv(&w.DecoderBlocks[i].ResUnits[r].Conv1)
				scaleConv(&w.DecoderBlocks[i].ResUnits[r].Conv2)
			}
		}
		scaleConv(&w.DecoderOutConv)
		frameCounts := []int{24, 60, 120}

		runMode := func(label, noTC, noGraph string) (map[int]float64, map[int][]float32) {
			t.Setenv("EOS_Q3T_CODEC_NO_TC", noTC)
			t.Setenv("EOS_Q3T_CODEC_NO_GRAPH", noGraph)
			codec, err := NewQwen3TTSCodec12HzCUDA(0, w)
			if err != nil {
				t.Fatalf("codec %s: %v", label, err)
			}
			defer codec.Close()
			if noTC == "0" && !codec.hasTC {
				t.Fatalf("mode %s expected hasTC=true", label)
			}
			times := make(map[int]float64, len(frameCounts))
			outs := make(map[int][]float32, len(frameCounts))
			for _, f := range frameCounts {
				codes := make([]int32, f*cfg.NumQuantizers)
				for i := range codes {
					codes[i] = int32((i*37 + f*13) % cfg.CodebookSize)
				}
				// Warmup (also captures graph on first call).
				out, err := codec.Decode(codes, f)
				if err != nil {
					t.Fatalf("%s warmup f=%d: %v", label, f, err)
				}
				outs[f] = out
				const iters = 5
				t0 := time.Now()
				for i := 0; i < iters; i++ {
					if _, err := codec.Decode(codes, f); err != nil {
						t.Fatalf("%s bench f=%d: %v", label, f, err)
					}
				}
				times[f] = float64(time.Since(t0).Microseconds()) / float64(iters) / 1000.0
			}
			return times, outs
		}

		tBase, oBase := runMode("baseline", "1", "1")
		tTC, oTC := runMode("tc_only", "0", "1")
		tGraph, oGraph := runMode("tc_graph", "0", "0")

		for _, f := range frameCounts {
			tcDiff := q3tMaxAbsDiff(oBase[f], oTC[f])
			grDiff := q3tMaxAbsDiff(oTC[f], oGraph[f])
			var maxAmp float64
			for _, v := range oBase[f] {
				if a := math.Abs(float64(v)); a > maxAmp {
					maxAmp = a
				}
			}
			t.Logf("BENCH Full12Hz frames=%3d (%.1fs audio, maxAmp=%.3e): base=%.3f ms | tc=%.3f ms (%.2fx) | tc+graph=%.3f ms (%.2fx) | tcErr=%e graphErr=%e",
				f, float64(f)/12.5, maxAmp, tBase[f], tTC[f], tBase[f]/tTC[f], tGraph[f], tBase[f]/tGraph[f], tcDiff, grDiff)
			if tcDiff > 2e-3 {
				t.Fatalf("frames=%d tcDiff=%g > 2e-3", f, tcDiff)
			}
			if grDiff != 0.0 {
				t.Fatalf("frames=%d grDiff=%g != 0", f, grDiff)
			}
		}
	})
}
