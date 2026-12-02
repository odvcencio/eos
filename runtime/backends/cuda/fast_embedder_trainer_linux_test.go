//go:build linux && cgo

package cuda

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
	"time"
)

func hostPoolAndPrefixL2Reference(
	hidden []float32,
	masks []int32,
	dNormedPerPrefix [][]float32,
	batch, seqLen, modelDim int,
	isCLS bool,
	prefixes []int,
) (pooled []float32, normedPerPrefix [][]float32, dPooled []float32, dHidden []float32) {
	pooled = make([]float32, batch*modelDim)
	for b := 0; b < batch; b++ {
		if isCLS {
			if masks[b*seqLen] != 0 {
				copy(pooled[b*modelDim:(b+1)*modelDim], hidden[(b*seqLen)*modelDim:(b*seqLen+1)*modelDim])
			}
			continue
		}
		cnt := 0
		for t := 0; t < seqLen; t++ {
			if masks[b*seqLen+t] != 0 {
				cnt++
			}
		}
		if cnt == 0 {
			continue
		}
		invCnt := float32(1.0 / float64(cnt))
		for d := 0; d < modelDim; d++ {
			var acc float64
			for t := 0; t < seqLen; t++ {
				if masks[b*seqLen+t] != 0 {
					acc += float64(hidden[(b*seqLen+t)*modelDim+d])
				}
			}
			pooled[b*modelDim+d] = float32(acc) * invCnt
		}
	}

	normedPerPrefix = make([][]float32, len(prefixes))
	dPooled = make([]float32, batch*modelDim)
	for pIdx, dk := range prefixes {
		normed := make([]float32, batch*dk)
		dNormed := dNormedPerPrefix[pIdx]
		for b := 0; b < batch; b++ {
			var sumSq float64
			for d := 0; d < dk; d++ {
				v := float64(pooled[b*modelDim+d])
				sumSq += v * v
			}
			var invNorm float64
			if sumSq > 1e-24 {
				invNorm = 1.0 / math.Sqrt(sumSq)
			}
			for d := 0; d < dk; d++ {
				normed[b*dk+d] = float32(float64(pooled[b*modelDim+d]) * invNorm)
			}
			if invNorm == 0 {
				continue
			}
			var dot float64
			for d := 0; d < dk; d++ {
				dot += float64(dNormed[b*dk+d]) * float64(normed[b*dk+d])
			}
			for d := 0; d < dk; d++ {
				g := invNorm * (float64(dNormed[b*dk+d]) - float64(normed[b*dk+d])*dot)
				dPooled[b*modelDim+d] += float32(g)
			}
		}
		normedPerPrefix[pIdx] = normed
	}

	dHidden = make([]float32, batch*seqLen*modelDim)
	for b := 0; b < batch; b++ {
		if isCLS {
			if masks[b*seqLen] != 0 {
				copy(dHidden[(b*seqLen)*modelDim:(b*seqLen+1)*modelDim], dPooled[b*modelDim:(b+1)*modelDim])
			}
			continue
		}
		cnt := 0
		for t := 0; t < seqLen; t++ {
			if masks[b*seqLen+t] != 0 {
				cnt++
			}
		}
		if cnt == 0 {
			continue
		}
		invCnt := float32(1.0 / float64(cnt))
		for t := 0; t < seqLen; t++ {
			if masks[b*seqLen+t] == 0 {
				continue
			}
			for d := 0; d < modelDim; d++ {
				dHidden[(b*seqLen+t)*modelDim+d] = dPooled[b*modelDim+d] * invCnt
			}
		}
	}
	return pooled, normedPerPrefix, dPooled, dHidden
}

func TestFastEmbedderPoolingAndL2NormParity(t *testing.T) {
	rt, err := newDeviceRuntime()
	if err != nil || rt == nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer rt.close()

	fk, err := NewFastKernels(rt)
	if err != nil {
		t.Fatalf("NewFastKernels: %v", err)
	}
	defer fk.Close()

	ek, err := newEmbedderKernels(rt)
	if err != nil {
		t.Fatalf("newEmbedderKernels: %v", err)
	}
	defer ek.Close()

	rng := rand.New(rand.NewSource(2026))
	batch, seqLen, modelDim := 5, 11, 96
	prefixes := []int{32, 64, 96}

	hidden := hostRandF32(rng, batch*seqLen*modelDim, 1.2)
	masks := make([]int32, batch*seqLen)
	for b := 0; b < batch; b++ {
		switch b {
		case 0:
			// Full active sequence
			for s := 0; s < seqLen; s++ {
				masks[b*seqLen+s] = 1
			}
		case 1:
			// Right-padded
			for s := 0; s < 6; s++ {
				masks[b*seqLen+s] = 1
			}
		case 2:
			// Interior zero mask
			masks[b*seqLen+0] = 1
			masks[b*seqLen+2] = 1
			masks[b*seqLen+5] = 1
		case 3:
			// Single active token
			masks[b*seqLen+0] = 1
		case 4:
			// All-masked edge case
		}
	}

	dNormedList := make([][]float32, len(prefixes))
	for i, dk := range prefixes {
		dNormedList[i] = hostRandF32(rng, batch*dk, 0.7)
	}

	dHiddenDev, err := fk.UploadF32(hidden)
	if err != nil {
		t.Fatalf("UploadF32 hidden: %v", err)
	}
	defer fk.Free(dHiddenDev)
	dMasksDev, err := fk.UploadI32(masks)
	if err != nil {
		t.Fatalf("UploadI32 masks: %v", err)
	}
	defer fk.Free(dMasksDev)
	dPooledDev, _ := fk.AllocF32(batch * modelDim)
	dGradPooledDev, _ := fk.AllocF32(batch * modelDim)
	dNormedDev, _ := fk.AllocF32(batch * modelDim)
	dInvNormsDev, _ := fk.AllocF32(batch)
	dGradNormedDev, _ := fk.AllocF32(batch * modelDim)
	dGradHiddenDev, _ := fk.AllocF32(batch * seqLen * modelDim)
	defer fk.Free(dPooledDev)
	defer fk.Free(dGradPooledDev)
	defer fk.Free(dNormedDev)
	defer fk.Free(dInvNormsDev)
	defer fk.Free(dGradNormedDev)
	defer fk.Free(dGradHiddenDev)

	for _, pooling := range []string{"masked_mean", "cls"} {
		t.Run(pooling, func(t *testing.T) {
			isCLS := pooling == "cls"
			wantPooled, wantNormedList, wantDPooled, wantDHidden := hostPoolAndPrefixL2Reference(
				hidden, masks, dNormedList, batch, seqLen, modelDim, isCLS, prefixes,
			)

			if err := ek.PoolFwd(0, dHiddenDev, dMasksDev, dPooledDev, batch, seqLen, modelDim, isCLS, false); err != nil {
				t.Fatalf("PoolFwd: %v", err)
			}
			if err := fk.ZeroF32(0, dGradPooledDev, batch*modelDim); err != nil {
				t.Fatalf("ZeroF32: %v", err)
			}
			if err := fk.Sync(); err != nil {
				t.Fatalf("Sync: %v", err)
			}

			gotPooled := make([]float32, batch*modelDim)
			if err := fk.DownloadF32(gotPooled, dPooledDev); err != nil {
				t.Fatalf("DownloadF32 pooled: %v", err)
			}
			poolErr, _ := assertMaxAbsRel(t, pooling+"_PoolFwd", gotPooled, wantPooled, 1e-5, 1e-5)

			var maxNormedErr float64
			for pIdx, dk := range prefixes {
				if err := ek.PrefixL2Fwd(0, dPooledDev, dNormedDev, dInvNormsDev, batch, modelDim, dk); err != nil {
					t.Fatalf("PrefixL2Fwd(dk=%d): %v", dk, err)
				}
				if err := fk.Sync(); err != nil {
					t.Fatalf("Sync: %v", err)
				}
				gotNormed := make([]float32, batch*dk)
				if err := fk.DownloadF32(gotNormed, dNormedDev); err != nil {
					t.Fatalf("DownloadF32 normed: %v", err)
				}
				nErr, _ := assertMaxAbsRel(t, fmt.Sprintf("%s_PrefixL2Fwd_%d", pooling, dk), gotNormed, wantNormedList[pIdx], 1e-5, 1e-5)
				if nErr > maxNormedErr {
					maxNormedErr = nErr
				}

				if err := fk.CopyF32(dGradNormedDev, dNormedList[pIdx]); err != nil {
					t.Fatalf("CopyF32 dNormed: %v", err)
				}
				if err := ek.PrefixL2BwdAccum(0, dGradNormedDev, dNormedDev, dInvNormsDev, dGradPooledDev, batch, modelDim, dk); err != nil {
					t.Fatalf("PrefixL2BwdAccum(dk=%d): %v", dk, err)
				}
			}

			if err := ek.PoolBwd(0, dGradPooledDev, dMasksDev, dGradHiddenDev, batch, seqLen, modelDim, isCLS, false); err != nil {
				t.Fatalf("PoolBwd: %v", err)
			}
			if err := fk.Sync(); err != nil {
				t.Fatalf("Sync: %v", err)
			}

			gotDPooled := make([]float32, batch*modelDim)
			if err := fk.DownloadF32(gotDPooled, dGradPooledDev); err != nil {
				t.Fatalf("DownloadF32 dPooled: %v", err)
			}
			dPoolErr, _ := assertMaxAbsRel(t, pooling+"_PrefixL2BwdAccum", gotDPooled, wantDPooled, 1e-5, 1e-5)

			gotDHidden := make([]float32, batch*seqLen*modelDim)
			if err := fk.DownloadF32(gotDHidden, dGradHiddenDev); err != nil {
				t.Fatalf("DownloadF32 dHidden: %v", err)
			}
			dHiddenErr, _ := assertMaxAbsRel(t, pooling+"_PoolBwd", gotDHidden, wantDHidden, 1e-5, 1e-5)

			t.Logf("%s parity maxAbs: poolFwd=%.2e prefixL2Fwd=%.2e prefixL2Bwd=%.2e poolBwd=%.2e",
				pooling, poolErr, maxNormedErr, dPoolErr, dHiddenErr)
		})
	}
}

func TestFastEmbedderMatryoshkaLossGradCheck(t *testing.T) {
	configs := []struct {
		name         string
		cfg          FastEmbedderTrainConfig
		marginMatrix bool
	}{
		{
			name: "LayerNorm_GELU_MaskedMean_Matryoshka_MarginMSEMatrix",
			cfg: FastEmbedderTrainConfig{
				VocabSize:               32,
				MaxSeqLen:               8,
				MaxBatchSize:            4,
				ModelDim:                16,
				FFNDim:                  32,
				NumLayers:               1,
				NumHeads:                2,
				UseBF16:                 false,
				UseRMSNorm:              false,
				UseSwiGLU:               false,
				ActivationCheckpointing: false,
				Pooling:                 "masked_mean",
				Temperature:             0.2,
				MatryoshkaDims:          []int{8, 16},
				MatryoshkaWeights:       []float32{0.4, 0.6},
				MarginMSEWeight:         0.5,
				TurboQuantNoiseBits:     0,
			},
			marginMatrix: true,
		},
		{
			name: "RMSNorm_SwiGLU_CLS_Matryoshka_MarginMSEVector_Ckpt",
			cfg: FastEmbedderTrainConfig{
				VocabSize:               32,
				MaxSeqLen:               8,
				MaxBatchSize:            4,
				ModelDim:                16,
				FFNDim:                  32,
				NumLayers:               2,
				NumHeads:                4,
				NumKVHeads:              2,
				UseBF16:                 false,
				UseRMSNorm:              true,
				UseSwiGLU:               true,
				ActivationCheckpointing: true,
				Pooling:                 "cls",
				Temperature:             0.25,
				MatryoshkaDims:          []int{8, 16},
				MarginMSEWeight:         0.3,
				TurboQuantNoiseBits:     0,
			},
			marginMatrix: false,
		},
	}

	for _, tc := range configs {
		t.Run(tc.name, func(t *testing.T) {
			trainer, err := NewFastEmbedderTrainer(tc.cfg)
			if err != nil {
				t.Skipf("CUDA trainer unavailable: %v", err)
			}
			defer func() { _ = trainer.Close() }()
			trainer.pedanticF32 = true

			// Scale weights up slightly so gradients sit cleanly above FP32 ULP noise.
			initP, err := trainer.ReadMasterParams()
			if err != nil {
				t.Fatalf("ReadMasterParams: %v", err)
			}
			for i := range initP {
				initP[i] *= 4.0
			}
			if err := trainer.WriteMasterParams(initP); err != nil {
				t.Fatalf("WriteMasterParams: %v", err)
			}

			B, T := 3, 6
			qTokens := []int32{
				1, 4, 7, 11, 2, 0,
				3, 8, 15, 6, 0, 0,
				5, 9, 12, 14, 10, 1,
			}
			qMasks := []int32{
				1, 1, 1, 1, 1, 0,
				1, 1, 1, 1, 0, 0,
				1, 1, 1, 1, 1, 1,
			}
			pTokens := []int32{
				4, 7, 13, 1, 0, 0,
				8, 15, 3, 2, 9, 0,
				12, 5, 14, 10, 6, 1,
			}
			pMasks := []int32{
				1, 1, 1, 1, 0, 0,
				1, 1, 1, 1, 1, 0,
				1, 1, 1, 1, 1, 1,
			}

			var margins []float32
			if tc.marginMatrix {
				margins = []float32{
					0.0, 0.45, 0.60,
					0.50, 0.0, 0.35,
					0.55, 0.40, 0.0,
				}
			} else {
				margins = []float32{0.5, 0.4, 0.6}
			}

			baseMetrics, err := trainer.ComputeGradientsContrastive(qTokens, qMasks, pTokens, pMasks, B, T, margins)
			if err != nil {
				t.Fatalf("ComputeGradientsContrastive: %v", err)
			}
			if baseMetrics.MarginMSELoss <= 0 || baseMetrics.ContrastiveLoss <= 0 {
				t.Fatalf("expected positive InfoNCE and MarginMSE losses, got %+v", baseMetrics)
			}
			grads, err := trainer.ReadGradSlab()
			if err != nil {
				t.Fatalf("ReadGradSlab: %v", err)
			}
			baseParams, err := trainer.ReadMasterParams()
			if err != nil {
				t.Fatalf("ReadMasterParams: %v", err)
			}

			probeNames := []string{"tok_embed", "layer.0.wq", "layer.0.wk", "layer.0.wv", "layer.0.wo", "layer.0.wdown", "layer.0.norm1_w", "layer.0.norm2_w", "final_norm_w"}
			if tc.cfg.UseSwiGLU {
				probeNames = append(probeNames, "layer.0.wgate_up")
			} else {
				probeNames = append(probeNames, "layer.0.w1")
			}
			if !tc.cfg.UseRMSNorm {
				probeNames = append(probeNames, "layer.0.norm1_b", "final_norm_b")
			}

			eps := float32(4e-3)
			maxRel := 0.0
			for _, pname := range probeNames {
				off, sz, ok := trainer.ParamOffset(pname)
				if !ok || sz == 0 {
					t.Fatalf("missing param %q", pname)
				}
				idx := off + sz/3
				if pname == "tok_embed" {
					idx = off + int(qTokens[1])*tc.cfg.ModelDim + 5
				}
				orig := baseParams[idx]

				baseParams[idx] = orig + eps
				if err := trainer.WriteMasterParams(baseParams); err != nil {
					t.Fatalf("WriteMasterParams(+): %v", err)
				}
				mPlus, err := trainer.ComputeGradientsContrastive(qTokens, qMasks, pTokens, pMasks, B, T, margins)
				if err != nil {
					t.Fatalf("mPlus: %v", err)
				}

				baseParams[idx] = orig - eps
				if err := trainer.WriteMasterParams(baseParams); err != nil {
					t.Fatalf("WriteMasterParams(-): %v", err)
				}
				mMinus, err := trainer.ComputeGradientsContrastive(qTokens, qMasks, pTokens, pMasks, B, T, margins)
				if err != nil {
					t.Fatalf("mMinus: %v", err)
				}

				baseParams[idx] = orig
				fd := float64(mPlus.Loss-mMinus.Loss) / float64(2*eps)
				analytic := float64(grads[idx])
				absErr := math.Abs(fd - analytic)
				rel := absErr / math.Max(math.Max(math.Abs(fd), math.Abs(analytic)), 1e-4)
				if rel > maxRel {
					maxRel = rel
				}
				if rel > 1e-2 && absErr > 5e-4 {
					t.Fatalf("%s[%d] FD mismatch: analytic=%.6f fd=%.6f abs=%.2e rel=%.2e", pname, idx-off, analytic, fd, absErr, rel)
				}
				t.Logf("%s: analytic=%.6f fd=%.6f rel=%.2e", pname, analytic, fd, rel)
			}
			t.Logf("%s max FD relative error=%.2e (loss=%.4f infoNCE=%.4f marginMSE=%.4f)",
				tc.name, maxRel, baseMetrics.Loss, baseMetrics.ContrastiveLoss, baseMetrics.MarginMSELoss)
		})
	}
}

func buildContrastiveTopicBatch(rng *rand.Rand, batchSize, seqLen, vocabSize, numTopics int) (qTok, qMask, pTok, pMask []int32, margins []float32) {
	qTok = make([]int32, batchSize*seqLen)
	qMask = make([]int32, batchSize*seqLen)
	pTok = make([]int32, batchSize*seqLen)
	pMask = make([]int32, batchSize*seqLen)
	margins = make([]float32, batchSize*batchSize)

	topicStride := (vocabSize - 16) / numTopics
	if topicStride < 4 {
		topicStride = 4
	}
	topics := make([]int, batchSize)
	for b := 0; b < batchSize; b++ {
		topic := b % numTopics
		topics[b] = topic
		baseTok := 10 + topic*topicStride

		qLen := seqLen - 2 - (b % 3)
		if qLen < 6 {
			qLen = seqLen
		}
		pLen := seqLen - 1 - ((b + 1) % 3)
		if pLen < 6 {
			pLen = seqLen
		}
		qTok[b*seqLen+0] = 1 // [CLS]
		pTok[b*seqLen+0] = 1 // [CLS]
		qMask[b*seqLen+0] = 1
		pMask[b*seqLen+0] = 1

		for t := 1; t < qLen; t++ {
			qTok[b*seqLen+t] = int32(baseTok + rng.Intn(topicStride))
			qMask[b*seqLen+t] = 1
		}
		for t := 1; t < pLen; t++ {
			pTok[b*seqLen+t] = int32(baseTok + rng.Intn(topicStride))
			pMask[b*seqLen+t] = 1
		}
	}

	for i := 0; i < batchSize; i++ {
		for j := 0; j < batchSize; j++ {
			if i == j {
				margins[i*batchSize+j] = 0
			} else if topics[i] == topics[j] {
				margins[i*batchSize+j] = 0.15
			} else {
				margins[i*batchSize+j] = 0.65
			}
		}
	}
	return qTok, qMask, pTok, pMask, margins
}

func cosinePrefix(a, b []float32, dk int) float64 {
	var dot, na, nb float64
	for i := 0; i < dk; i++ {
		av := float64(a[i])
		bv := float64(b[i])
		dot += av * bv
		na += av * av
		nb += bv * bv
	}
	if na <= 0 || nb <= 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

func TestFastEmbedderTrainerContrastiveConvergence(t *testing.T) {
	runs := []struct {
		name      string
		cfg       FastEmbedderTrainConfig
		batchSize int
		seqLen    int
		steps     int
		useMargin bool
	}{
		{
			name: "2L_128d_4h_Matryoshka64_128_TQ4",
			cfg: FastEmbedderTrainConfig{
				VocabSize:           512,
				MaxSeqLen:           32,
				MaxBatchSize:        16,
				ModelDim:            128,
				FFNDim:              256,
				NumLayers:           2,
				NumHeads:            4,
				UseBF16:             false,
				UseRMSNorm:          false,
				UseSwiGLU:           false,
				Pooling:             "masked_mean",
				Temperature:         0.07,
				MatryoshkaDims:      []int{64, 128},
				TurboQuantNoiseBits: 4,
				TurboQuantSeed:      1337,
				LearningRate:        2e-3,
				WeightDecay:         0.01,
				GradClip:            1.0,
			},
			batchSize: 16,
			seqLen:    32,
			steps:     35,
			useMargin: false,
		},
		{
			name: "6L_384d_12h_BF16_Matryoshka64_128_256_384_MarginMSE_TQ4",
			cfg: FastEmbedderTrainConfig{
				VocabSize:               1024,
				MaxSeqLen:               64,
				MaxBatchSize:            16,
				ModelDim:                384,
				FFNDim:                  1536,
				NumLayers:               6,
				NumHeads:                12,
				UseBF16:                 true,
				UseRMSNorm:              true,
				UseSwiGLU:               true,
				ActivationCheckpointing: false,
				Pooling:                 "masked_mean",
				Temperature:             0.07,
				MatryoshkaDims:          []int{64, 128, 256, 384},
				MarginMSEWeight:         0.25,
				TurboQuantNoiseBits:     4,
				TurboQuantSeed:          2025,
				LearningRate:            1.5e-3,
				WeightDecay:             0.01,
				GradClip:                1.0,
			},
			batchSize: 16,
			seqLen:    64,
			steps:     35,
			useMargin: true,
		},
	}

	for _, tc := range runs {
		t.Run(tc.name, func(t *testing.T) {
			trainer, err := NewFastEmbedderTrainer(tc.cfg)
			if err != nil {
				t.Skipf("CUDA trainer unavailable: %v", err)
			}
			defer func() { _ = trainer.Close() }()

			rng := rand.New(rand.NewSource(99))
			qTok, qMask, pTok, pMask, margins := buildContrastiveTopicBatch(rng, tc.batchSize, tc.seqLen, tc.cfg.VocabSize, tc.batchSize)
			if !tc.useMargin {
				margins = nil
			}

			var firstMetrics, lastMetrics FastEmbedderStepMetrics
			var timedStart time.Time
			warmupSteps := 5
			for step := 1; step <= tc.steps; step++ {
				if step == warmupSteps+1 {
					timedStart = time.Now()
				}
				m, err := trainer.StepContrastive(qTok, qMask, pTok, pMask, tc.batchSize, tc.seqLen, margins)
				if err != nil {
					t.Fatalf("StepContrastive step %d: %v", step, err)
				}
				if math.IsNaN(float64(m.Loss)) || math.IsInf(float64(m.Loss), 0) {
					t.Fatalf("non-finite loss at step %d: %+v", step, m)
				}
				if step == 1 {
					firstMetrics = m
				}
				lastMetrics = m
			}
			elapsed := time.Since(timedStart)
			timedSteps := tc.steps - warmupSteps
			pairsPerSec := float64(timedSteps*tc.batchSize) / elapsed.Seconds()
			tokPerSec := float64(timedSteps*2*tc.batchSize*tc.seqLen) / elapsed.Seconds()

			if lastMetrics.Loss >= firstMetrics.Loss*0.5 {
				t.Fatalf("expected >=50%% loss drop: first=%.4f last=%.4f", firstMetrics.Loss, lastMetrics.Loss)
			}
			for k, dk := range tc.cfg.MatryoshkaDims {
				if lastMetrics.DimPosCosines[k] <= lastMetrics.DimNegCosines[k]+0.2 {
					t.Fatalf("dim %d: expected posCos > negCos + 0.2, got pos=%.4f neg=%.4f",
						dk, lastMetrics.DimPosCosines[k], lastMetrics.DimNegCosines[k])
				}
			}

			// Verify EncodeBatch matches across all Matryoshka prefix dims.
			qEmb, err := trainer.EncodeBatch(qTok, qMask, tc.batchSize, tc.seqLen)
			if err != nil {
				t.Fatalf("EncodeBatch(q): %v", err)
			}
			pEmb, err := trainer.EncodeBatch(pTok, pMask, tc.batchSize, tc.seqLen)
			if err != nil {
				t.Fatalf("EncodeBatch(p): %v", err)
			}
			D := tc.cfg.ModelDim
			for _, dk := range tc.cfg.MatryoshkaDims {
				var posSum, negSum float64
				for i := 0; i < tc.batchSize; i++ {
					qi := qEmb[i*D : (i+1)*D]
					for j := 0; j < tc.batchSize; j++ {
						pj := pEmb[j*D : (j+1)*D]
						c := cosinePrefix(qi, pj, dk)
						if i == j {
							posSum += c
						} else {
							negSum += c
						}
					}
				}
				evalPos := posSum / float64(tc.batchSize)
				evalNeg := negSum / float64(tc.batchSize*(tc.batchSize-1))
				if evalPos <= evalNeg+0.2 {
					t.Fatalf("EncodeBatch dim %d: expected evalPos > evalNeg + 0.2, got pos=%.4f neg=%.4f", dk, evalPos, evalNeg)
				}
				t.Logf("  dim=%d: trainPos=%.4f trainNeg=%.4f | evalPos=%.4f evalNeg=%.4f | dimLoss=%.4f",
					dk, lastMetrics.DimPosCosines[indexOfDim(tc.cfg.MatryoshkaDims, dk)], lastMetrics.DimNegCosines[indexOfDim(tc.cfg.MatryoshkaDims, dk)], evalPos, evalNeg, lastMetrics.DimLosses[indexOfDim(tc.cfg.MatryoshkaDims, dk)])
			}

			// Verify ExportWeightsF32 / LoadWeightsF32 round-trip into a fresh trainer.
			exported, err := trainer.ExportWeightsF32()
			if err != nil {
				t.Fatalf("ExportWeightsF32: %v", err)
			}
			reloaded, err := NewFastEmbedderTrainer(tc.cfg)
			if err != nil {
				t.Fatalf("NewFastEmbedderTrainer(reload): %v", err)
			}
			defer func() { _ = reloaded.Close() }()
			if err := reloaded.LoadWeightsF32(exported); err != nil {
				t.Fatalf("LoadWeightsF32: %v", err)
			}
			qEmbReloaded, err := reloaded.EncodeBatch(qTok, qMask, tc.batchSize, tc.seqLen)
			if err != nil {
				t.Fatalf("EncodeBatch(reloaded): %v", err)
			}
			rtErr, _ := assertMaxAbsRel(t, "ExportLoadRoundTrip", qEmbReloaded, qEmb, 1e-6, 1e-6)

			wb, gb, cb, sb := trainer.SlabBytes()
			t.Logf("%s: step1=%.4f -> step%d=%.4f | %.1f pairs/s | %.0f tok/s | roundTripMaxAbs=%.2e | slabs(W=%.1fMB G=%.1fMB C=%.1fMB S=%.1fMB)",
				tc.name, firstMetrics.Loss, tc.steps, lastMetrics.Loss, pairsPerSec, tokPerSec, rtErr,
				float64(wb)/(1<<20), float64(gb)/(1<<20), float64(cb)/(1<<20), float64(sb)/(1<<20))
		})
	}
}

func indexOfDim(dims []int, target int) int {
	for i, d := range dims {
		if d == target {
			return i
		}
	}
	return 0
}
