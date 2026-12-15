//go:build linux && cgo

package cuda

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
)

func quantizeRowMajorQ4ForTest(rows, cols, groupSize int, data []float32) (FastQ4Weight, []float32) {
	bytesPerRow := (cols + 1) / 2
	groupsPerRow := (cols + groupSize - 1) / groupSize
	q4 := make([]byte, rows*bytesPerRow)
	scales := make([]float32, rows*groupsPerRow)
	dequant := make([]float32, rows*cols)

	for r := 0; r < rows; r++ {
		row := data[r*cols : (r+1)*cols]
		qRow := q4[r*bytesPerRow : (r+1)*bytesPerRow]
		for i := range qRow {
			qRow[i] = 0x88
		}
		for g := 0; g < groupsPerRow; g++ {
			start := g * groupSize
			end := start + groupSize
			if end > cols {
				end = cols
			}
			var maxAbs float32
			for c := start; c < end; c++ {
				if a := float32(math.Abs(float64(row[c]))); a > maxAbs {
					maxAbs = a
				}
			}
			var scale float32
			if maxAbs > 0 {
				scale = maxAbs / 7.0
				inv := 1.0 / scale
				for c := start; c < end; c++ {
					q := int(math.Round(float64(row[c] * inv)))
					if q > 7 {
						q = 7
					} else if q < -7 {
						q = -7
					}
					nibble := byte(q+8) & 0x0f
					if c%2 == 0 {
						qRow[c/2] = (qRow[c/2] & 0xf0) | nibble
					} else {
						qRow[c/2] = (qRow[c/2] & 0x0f) | (nibble << 4)
					}
					dequant[r*cols+c] = float32(q) * scale
				}
			}
			scales[r*groupsPerRow+g] = scale
		}
	}
	return FastQ4Weight{
		Rows:      rows,
		Cols:      cols,
		GroupSize: groupSize,
		Q4:        q4,
		Scales:    scales,
	}, dequant
}

func TestFastTransformerQ4ForwardParity(t *testing.T) {
	const (
		vocab     = 64
		seqLen    = 8
		batchSize = 2
		modelDim  = 64
		ffnDim    = 128
		numLayers = 2
		qHeads    = 4
		kvHeads   = 2
		groupSize = 64
	)

	baseCfg := FastTransformerConfig{
		VocabSize:               vocab,
		MaxSeqLen:               seqLen,
		MaxBatchSize:            batchSize,
		ModelDim:                modelDim,
		FFNDim:                  ffnDim,
		NumLayers:               numLayers,
		NumQHeads:               qHeads,
		NumKVHeads:              kvHeads,
		Causal:                  true,
		UseRMSNorm:              true,
		UseSwiGLU:               true,
		UseBF16:                 true,
		UseQKNorm:               true,
		ActivationCheckpointing: true,
		EmbeddingOnly:           true,
		NormEps:                 1e-6,
		RoPEBase:                10000.0,
		LoRARank:                4,
		LoRAAlpha:               8,
		LoRATargets:             "all",
	}
	q4Cfg := baseCfg
	q4Cfg.UseQ4Base = true
	q4Cfg.Q4GroupSize = groupSize

	refEng, err := NewFastTransformerEngine(baseCfg)
	if err != nil {
		t.Skipf("CUDA FastTransformerEngine unavailable: %v", err)
	}
	defer refEng.Close()

	q4Eng, err := NewFastTransformerEngine(q4Cfg)
	if err != nil {
		t.Fatalf("NewFastTransformerEngine(UseQ4Base=true): %v", err)
	}
	defer q4Eng.Close()

	rng := rand.New(rand.NewSource(77))
	randVec := func(n int, scale float64) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(rng.NormFloat64() * scale)
		}
		return out
	}

	q4Weights := make(map[string]FastQ4Weight)
	normsF32 := make(map[string][]float32)
	refWeights := make(map[string][]float32)

	addLinear := func(name string, rows, cols int) []float32 {
		w, dq := quantizeRowMajorQ4ForTest(rows, cols, groupSize, randVec(rows*cols, 0.05))
		q4Weights[name] = w
		refWeights[name] = dq
		return dq
	}

	addLinear("tok_embed", vocab, modelDim)
	headDim := modelDim / qHeads
	qDim := qHeads * headDim
	kvDim := kvHeads * headDim
	for l := 0; l < numLayers; l++ {
		addLinear(fmt.Sprintf("layer.%d.wq", l), qDim, modelDim)
		addLinear(fmt.Sprintf("layer.%d.wk", l), kvDim, modelDim)
		addLinear(fmt.Sprintf("layer.%d.wv", l), kvDim, modelDim)
		addLinear(fmt.Sprintf("layer.%d.wo", l), modelDim, qDim)
		// Test split wgate + wup upload path directly.
		wg, dqG := quantizeRowMajorQ4ForTest(ffnDim, modelDim, groupSize, randVec(ffnDim*modelDim, 0.05))
		wu, dqU := quantizeRowMajorQ4ForTest(ffnDim, modelDim, groupSize, randVec(ffnDim*modelDim, 0.05))
		q4Weights[fmt.Sprintf("layer.%d.wgate", l)] = wg
		q4Weights[fmt.Sprintf("layer.%d.wup", l)] = wu
		gu := append(append([]float32(nil), dqG...), dqU...)
		refWeights[fmt.Sprintf("layer.%d.wgate_up", l)] = gu
		addLinear(fmt.Sprintf("layer.%d.wdown", l), modelDim, ffnDim)

		n1 := randVec(modelDim, 0.1)
		n2 := randVec(modelDim, 0.1)
		qn := randVec(headDim, 0.1)
		kn := randVec(headDim, 0.1)
		for i := range n1 {
			n1[i] += 1.0
			n2[i] += 1.0
		}
		for i := range qn {
			qn[i] += 1.0
			kn[i] += 1.0
		}
		normsF32[fmt.Sprintf("layer.%d.norm1_w", l)] = n1
		normsF32[fmt.Sprintf("layer.%d.norm2_w", l)] = n2
		normsF32[fmt.Sprintf("layer.%d.q_norm", l)] = qn
		normsF32[fmt.Sprintf("layer.%d.k_norm", l)] = kn
		refWeights[fmt.Sprintf("layer.%d.norm1_w", l)] = n1
		refWeights[fmt.Sprintf("layer.%d.norm2_w", l)] = n2
		refWeights[fmt.Sprintf("layer.%d.q_norm", l)] = qn
		refWeights[fmt.Sprintf("layer.%d.k_norm", l)] = kn
	}
	fn := make([]float32, modelDim)
	for i := range fn {
		fn[i] = 1.0 + float32(rng.NormFloat64()*0.05)
	}
	normsF32["final_norm_w"] = fn
	refWeights["final_norm_w"] = fn

	if err := refEng.LoadWeightsF32(refWeights); err != nil {
		t.Fatalf("ref LoadWeightsF32: %v", err)
	}
	if err := q4Eng.LoadWeightsQ4(q4Weights, normsF32); err != nil {
		t.Fatalf("q4 LoadWeightsQ4: %v", err)
	}

	// Load identical non-zero LoRA A and B weights onto both engines.
	loraWeights, err := refEng.ExportLoRAF32()
	if err != nil {
		t.Fatalf("ExportLoRAF32: %v", err)
	}
	for k, v := range loraWeights {
		for i := range v {
			v[i] = float32(rng.NormFloat64() * 0.05)
		}
		loraWeights[k] = v
	}
	if err := refEng.LoadLoRAF32(loraWeights); err != nil {
		t.Fatalf("ref LoadLoRAF32: %v", err)
	}
	if err := q4Eng.LoadLoRAF32(loraWeights); err != nil {
		t.Fatalf("q4 LoadLoRAF32: %v", err)
	}

	tokens := make([]int32, batchSize*seqLen)
	for i := range tokens {
		tokens[i] = int32((i*7 + 3) % vocab)
	}
	refOut, err := refEng.ForwardHidden(tokens, batchSize, seqLen)
	if err != nil {
		t.Fatalf("ref ForwardHidden: %v", err)
	}
	q4Out, err := q4Eng.ForwardHidden(tokens, batchSize, seqLen)
	if err != nil {
		t.Fatalf("q4 ForwardHidden: %v", err)
	}

	var maxDiff float64
	for i := range refOut {
		d := math.Abs(float64(refOut[i] - q4Out[i]))
		if d > maxDiff {
			maxDiff = d
		}
	}
	if maxDiff > 1e-2 {
		t.Fatalf("Q4 ForwardHidden max abs diff = %g, want <= 1e-2", maxDiff)
	}
	t.Logf("Q4 ForwardHidden parity max_abs_diff=%g", maxDiff)
}

func TestFastTransformerQ4BackwardFromHiddenGradCheck(t *testing.T) {
	runGradCheck := func(t *testing.T, useQ4, useBF16, actCkpt, useQKNorm bool, eps float32, minCos float64) {
		t.Helper()
		const (
			vocab     = 48
			seqLen    = 4
			batchSize = 2
			modelDim  = 64
			ffnDim    = 64
			numLayers = 2
			qHeads    = 4
			kvHeads   = 2
			groupSize = 64
		)

		cfg := FastTransformerConfig{
			VocabSize:               vocab,
			MaxSeqLen:               seqLen,
			MaxBatchSize:            batchSize,
			ModelDim:                modelDim,
			FFNDim:                  ffnDim,
			NumLayers:               numLayers,
			NumQHeads:               qHeads,
			NumKVHeads:              kvHeads,
			Causal:                  true,
			UseRMSNorm:              true,
			UseSwiGLU:               true,
			UseBF16:                 useBF16,
			UseQKNorm:               useQKNorm,
			ActivationCheckpointing: actCkpt,
			UseQ4Base:               useQ4,
			Q4GroupSize:             groupSize,
			EmbeddingOnly:           true,
			NormEps:                 1e-6,
			RoPEBase:                10000.0,
			LoRARank:                2,
			LoRAAlpha:               4,
			LoRATargets:             "all",
		}

		eng, err := NewFastTransformerEngine(cfg)
		if err != nil {
			t.Skipf("CUDA FastTransformerEngine unavailable: %v", err)
		}
		defer eng.Close()
		eng.pedanticF32 = !useBF16

		rng := rand.New(rand.NewSource(123))
		randVec := func(n int, scale float64) []float32 {
			out := make([]float32, n)
			for i := range out {
				out[i] = float32(rng.NormFloat64() * scale)
			}
			return out
		}

		q4Weights := make(map[string]FastQ4Weight)
		normsF32 := make(map[string][]float32)
		refF32 := make(map[string][]float32)
		setLinear := func(name string, rows, cols int) {
			w, dq := quantizeRowMajorQ4ForTest(rows, cols, groupSize, randVec(rows*cols, 0.1))
			q4Weights[name] = w
			refF32[name] = dq
		}
		setLinear("tok_embed", vocab, modelDim)
		headDim := modelDim / qHeads
		for l := 0; l < numLayers; l++ {
			setLinear(fmt.Sprintf("layer.%d.wq", l), modelDim, modelDim)
			setLinear(fmt.Sprintf("layer.%d.wk", l), kvHeads*headDim, modelDim)
			setLinear(fmt.Sprintf("layer.%d.wv", l), kvHeads*headDim, modelDim)
			setLinear(fmt.Sprintf("layer.%d.wo", l), modelDim, modelDim)
			setLinear(fmt.Sprintf("layer.%d.wgate_up", l), 2*ffnDim, modelDim)
			setLinear(fmt.Sprintf("layer.%d.wdown", l), modelDim, ffnDim)

			ones := make([]float32, modelDim)
			for i := range ones {
				ones[i] = 1.0
			}
			normsF32[fmt.Sprintf("layer.%d.norm1_w", l)] = ones
			normsF32[fmt.Sprintf("layer.%d.norm2_w", l)] = append([]float32(nil), ones...)
			refF32[fmt.Sprintf("layer.%d.norm1_w", l)] = append([]float32(nil), ones...)
			refF32[fmt.Sprintf("layer.%d.norm2_w", l)] = append([]float32(nil), ones...)
			if useQKNorm {
				qOnes := make([]float32, headDim)
				for i := range qOnes {
					qOnes[i] = 1.0
				}
				normsF32[fmt.Sprintf("layer.%d.q_norm", l)] = qOnes
				normsF32[fmt.Sprintf("layer.%d.k_norm", l)] = append([]float32(nil), qOnes...)
				refF32[fmt.Sprintf("layer.%d.q_norm", l)] = append([]float32(nil), qOnes...)
				refF32[fmt.Sprintf("layer.%d.k_norm", l)] = append([]float32(nil), qOnes...)
			}
		}
		fn := make([]float32, modelDim)
		for i := range fn {
			fn[i] = 1.0
		}
		normsF32["final_norm_w"] = fn
		refF32["final_norm_w"] = fn
		if useQ4 {
			if err := eng.LoadWeightsQ4(q4Weights, normsF32); err != nil {
				t.Fatalf("LoadWeightsQ4: %v", err)
			}
		} else {
			if err := eng.LoadWeightsF32(refF32); err != nil {
				t.Fatalf("LoadWeightsF32: %v", err)
			}
		}

		baseLoRA, err := eng.ExportLoRAF32()
		if err != nil {
			t.Fatalf("ExportLoRAF32: %v", err)
		}
		for k, v := range baseLoRA {
			for i := range v {
				v[i] = float32(rng.NormFloat64() * 0.25)
			}
			baseLoRA[k] = v
		}
		if err := eng.LoadLoRAF32(baseLoRA); err != nil {
			t.Fatalf("LoadLoRAF32: %v", err)
		}

		tokens := []int32{1, 5, 9, 13, 2, 6, 10, 14}
		dFinalNormOut := make([]float32, batchSize*seqLen*modelDim)
		for i := range dFinalNormOut {
			if i%(seqLen*modelDim) >= (seqLen-1)*modelDim {
				dFinalNormOut[i] = float32(rng.NormFloat64())
			}
		}

		if _, err := eng.ForwardHidden(tokens, batchSize, seqLen); err != nil {
			t.Fatalf("ForwardHidden: %v", err)
		}
		if err := eng.BackwardFromHidden(dFinalNormOut, batchSize, seqLen, true); err != nil {
			t.Fatalf("BackwardFromHidden: %v", err)
		}
		grads, err := eng.readLoRAGradSlab()
		if err != nil {
			t.Fatalf("readLoRAGradSlab: %v", err)
		}

		lossFor := func(w map[string][]float32) float64 {
			if err := eng.LoadLoRAF32(w); err != nil {
				t.Fatal(err)
			}
			h, err := eng.ForwardHidden(tokens, batchSize, seqLen)
			if err != nil {
				t.Fatal(err)
			}
			var loss float64
			for i := range h {
				loss += float64(h[i]) * float64(dFinalNormOut[i])
			}
			return loss
		}

		checkParams := []string{
			"layer.0.q_proj.lora_A",
			"layer.0.q_proj.lora_B",
			"layer.0.gate_proj.lora_B",
			"layer.1.down_proj.lora_A",
			"layer.1.down_proj.lora_B",
		}
		var anaVec, fdVec []float64
		for _, pname := range checkParams {
			pr, ok := eng.loraParamMap[pname]
			if !ok {
				t.Fatalf("missing loraParamMap[%q]", pname)
			}
			for idx := 0; idx < 4; idx++ {
				coord := (idx * 17) % pr.size
				orig := baseLoRA[pname][coord]

				baseLoRA[pname][coord] = orig + eps
				lp := lossFor(baseLoRA)
				baseLoRA[pname][coord] = orig - eps
				lm := lossFor(baseLoRA)
				baseLoRA[pname][coord] = orig

				fd := (lp - lm) / (2.0 * float64(eps))
				ana := float64(grads[pr.offset+coord])
				anaVec = append(anaVec, ana)
				fdVec = append(fdVec, fd)
			}
		}

		var dot, normA, normF float64
		for i := range anaVec {
			dot += anaVec[i] * fdVec[i]
			normA += anaVec[i] * anaVec[i]
			normF += fdVec[i] * fdVec[i]
		}
		if normA == 0 || normF == 0 {
			t.Fatalf("zero gradient norm detected: normA=%g normF=%g", normA, normF)
		}
		cos := dot / (math.Sqrt(normA) * math.Sqrt(normF))
		t.Logf("grad check (q4=%t bf16=%t ckpt=%t qknorm=%t eps=%g): cosine=%.6f normA=%.6f normFD=%.6f",
			useQ4, useBF16, actCkpt, useQKNorm, eps, cos, math.Sqrt(normA), math.Sqrt(normF))
		if cos < minCos {
			t.Fatalf("grad check cosine %.6f < %g", cos, minCos)
		}
	}

	t.Run("F32_NoCkpt_QKNorm", func(t *testing.T) { runGradCheck(t, false, false, false, true, 1e-3, 0.999) })
	t.Run("F32_ActCkpt_QKNorm", func(t *testing.T) { runGradCheck(t, false, false, true, true, 1e-3, 0.999) })
	t.Run("Q4_F32_ActCkpt_T4Path", func(t *testing.T) { runGradCheck(t, true, false, true, true, 1e-3, 0.999) })
	t.Run("Q4_BF16_ActCkpt_Vs_ExactF32_Analytic", func(t *testing.T) {
		const (
			vocab     = 48
			seqLen    = 4
			batchSize = 2
			modelDim  = 64
			ffnDim    = 64
			numLayers = 2
			qHeads    = 4
			kvHeads   = 2
			groupSize = 64
		)
		baseCfg := FastTransformerConfig{
			VocabSize: vocab, MaxSeqLen: seqLen, MaxBatchSize: batchSize,
			ModelDim: modelDim, FFNDim: ffnDim, NumLayers: numLayers, NumQHeads: qHeads, NumKVHeads: kvHeads,
			Causal: true, UseRMSNorm: true, UseSwiGLU: true, UseQKNorm: true, ActivationCheckpointing: true,
			EmbeddingOnly: true, NormEps: 1e-6, RoPEBase: 10000.0,
			LoRARank: 2, LoRAAlpha: 4, LoRATargets: "all",
		}
		f32Eng, err := NewFastTransformerEngine(baseCfg)
		if err != nil {
			t.Skipf("CUDA unavailable: %v", err)
		}
		defer f32Eng.Close()
		f32Eng.pedanticF32 = true

		q4Cfg := baseCfg
		q4Cfg.UseBF16 = true
		q4Cfg.UseQ4Base = true
		q4Cfg.Q4GroupSize = groupSize
		q4Eng, err := NewFastTransformerEngine(q4Cfg)
		if err != nil {
			t.Fatal(err)
		}
		defer q4Eng.Close()

		rng := rand.New(rand.NewSource(123))
		randVec := func(n int, scale float64) []float32 {
			out := make([]float32, n)
			for i := range out {
				out[i] = float32(rng.NormFloat64() * scale)
			}
			return out
		}
		q4Weights := make(map[string]FastQ4Weight)
		normsF32 := make(map[string][]float32)
		refF32 := make(map[string][]float32)
		setLinear := func(name string, rows, cols int) {
			w, dq := quantizeRowMajorQ4ForTest(rows, cols, groupSize, randVec(rows*cols, 0.1))
			q4Weights[name] = w
			refF32[name] = dq
		}
		setLinear("tok_embed", vocab, modelDim)
		headDim := modelDim / qHeads
		for l := 0; l < numLayers; l++ {
			setLinear(fmt.Sprintf("layer.%d.wq", l), modelDim, modelDim)
			setLinear(fmt.Sprintf("layer.%d.wk", l), kvHeads*headDim, modelDim)
			setLinear(fmt.Sprintf("layer.%d.wv", l), kvHeads*headDim, modelDim)
			setLinear(fmt.Sprintf("layer.%d.wo", l), modelDim, modelDim)
			setLinear(fmt.Sprintf("layer.%d.wgate_up", l), 2*ffnDim, modelDim)
			setLinear(fmt.Sprintf("layer.%d.wdown", l), modelDim, ffnDim)
			ones := make([]float32, modelDim)
			for i := range ones {
				ones[i] = 1.0
			}
			normsF32[fmt.Sprintf("layer.%d.norm1_w", l)] = ones
			normsF32[fmt.Sprintf("layer.%d.norm2_w", l)] = append([]float32(nil), ones...)
			refF32[fmt.Sprintf("layer.%d.norm1_w", l)] = append([]float32(nil), ones...)
			refF32[fmt.Sprintf("layer.%d.norm2_w", l)] = append([]float32(nil), ones...)
			qOnes := make([]float32, headDim)
			for i := range qOnes {
				qOnes[i] = 1.0
			}
			normsF32[fmt.Sprintf("layer.%d.q_norm", l)] = qOnes
			normsF32[fmt.Sprintf("layer.%d.k_norm", l)] = append([]float32(nil), qOnes...)
			refF32[fmt.Sprintf("layer.%d.q_norm", l)] = append([]float32(nil), qOnes...)
			refF32[fmt.Sprintf("layer.%d.k_norm", l)] = append([]float32(nil), qOnes...)
		}
		fn := make([]float32, modelDim)
		for i := range fn {
			fn[i] = 1.0
		}
		normsF32["final_norm_w"] = fn
		refF32["final_norm_w"] = fn
		if err := f32Eng.LoadWeightsF32(refF32); err != nil {
			t.Fatal(err)
		}
		if err := q4Eng.LoadWeightsQ4(q4Weights, normsF32); err != nil {
			t.Fatal(err)
		}
		lora, err := f32Eng.ExportLoRAF32()
		if err != nil {
			t.Fatal(err)
		}
		for k, v := range lora {
			for i := range v {
				v[i] = float32(rng.NormFloat64() * 0.25)
			}
			lora[k] = v
		}
		if err := f32Eng.LoadLoRAF32(lora); err != nil {
			t.Fatal(err)
		}
		if err := q4Eng.LoadLoRAF32(lora); err != nil {
			t.Fatal(err)
		}
		tokens := []int32{1, 5, 9, 13, 2, 6, 10, 14}
		dOut := make([]float32, batchSize*seqLen*modelDim)
		for i := range dOut {
			if i%(seqLen*modelDim) >= (seqLen-1)*modelDim {
				dOut[i] = float32(rng.NormFloat64())
			}
		}
		if _, err := f32Eng.ForwardHidden(tokens, batchSize, seqLen); err != nil {
			t.Fatal(err)
		}
		if err := f32Eng.BackwardFromHidden(dOut, batchSize, seqLen, true); err != nil {
			t.Fatal(err)
		}
		gF32, err := f32Eng.readLoRAGradSlab()
		if err != nil {
			t.Fatal(err)
		}
		if _, err := q4Eng.ForwardHidden(tokens, batchSize, seqLen); err != nil {
			t.Fatal(err)
		}
		if err := q4Eng.BackwardFromHidden(dOut, batchSize, seqLen, true); err != nil {
			t.Fatal(err)
		}
		gQ4, err := q4Eng.readLoRAGradSlab()
		if err != nil {
			t.Fatal(err)
		}
		var dot, n1, n2 float64
		for i := range gF32 {
			dot += float64(gF32[i]) * float64(gQ4[i])
			n1 += float64(gF32[i]) * float64(gF32[i])
			n2 += float64(gQ4[i]) * float64(gQ4[i])
		}
		cos := dot / (math.Sqrt(n1) * math.Sqrt(n2))
		t.Logf("Q4+BF16+ActCkpt analytic vs exact F32 analytic gradient cosine=%.6f normF32=%.6f normQ4BF16=%.6f", cos, math.Sqrt(n1), math.Sqrt(n2))
		if cos < 0.99 {
			t.Fatalf("Q4+BF16 analytic gradient cosine %.6f < 0.99", cos)
		}
	})
}
