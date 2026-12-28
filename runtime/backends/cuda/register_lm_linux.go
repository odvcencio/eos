//go:build linux && cgo

package cuda

import (
	"fmt"

	"m31labs.dev/eos/runtime/backend"
)

func init() {
	backend.RegisterFastTransformerProvider(
		func(cfg backend.FastTransformerConfig) (backend.FastTransformerEngine, error) {
			eng, err := NewFastTransformerEngine(fromBackendFastTransformerConfig(cfg))
			if err != nil {
				return nil, err
			}
			return &fastTransformerEngineAdapter{inner: eng}, nil
		},
		func(path string) (backend.FastTransformerConfig, map[string][]float32, error) {
			cfg, weights, err := LoadFastTransformerCheckpointWeights(path)
			if err != nil {
				return backend.FastTransformerConfig{}, nil, err
			}
			return toBackendFastTransformerConfig(cfg), weights, nil
		},
	)

	backend.RegisterFastEmbedderProvider(func(cfg backend.FastEmbedderTrainConfig) (backend.FastEmbedderTrainer, error) {
		tr, err := NewFastEmbedderTrainer(FastEmbedderTrainConfig{
			VocabSize:               cfg.VocabSize,
			MaxSeqLen:               cfg.MaxSeqLen,
			MaxBatchSize:            cfg.MaxBatchSize,
			ModelDim:                cfg.ModelDim,
			FFNDim:                  cfg.FFNDim,
			NumLayers:               cfg.NumLayers,
			NumHeads:                cfg.NumHeads,
			NumKVHeads:              cfg.NumKVHeads,
			UseBF16:                 cfg.UseBF16,
			UseRMSNorm:              cfg.UseRMSNorm,
			UseSwiGLU:               cfg.UseSwiGLU,
			ActivationCheckpointing: cfg.ActivationCheckpointing,
			NormEps:                 cfg.NormEps,
			RoPEBase:                cfg.RoPEBase,
			Pooling:                 cfg.Pooling,
			Temperature:             cfg.Temperature,
			MatryoshkaDims:          cfg.MatryoshkaDims,
			MatryoshkaWeights:       cfg.MatryoshkaWeights,
			MarginMSEWeight:         cfg.MarginMSEWeight,
			TurboQuantNoiseBits:     cfg.TurboQuantNoiseBits,
			TurboQuantSeed:          cfg.TurboQuantSeed,
			LearningRate:            cfg.LearningRate,
			Beta1:                   cfg.Beta1,
			Beta2:                   cfg.Beta2,
			Epsilon:                 cfg.Epsilon,
			WeightDecay:             cfg.WeightDecay,
			GradClip:                cfg.GradClip,
			InitSeed:                cfg.InitSeed,
		})
		if err != nil {
			return nil, err
		}
		return &fastEmbedderTrainerAdapter{inner: tr}, nil
	})

	backend.RegisterFastDecoderProvider(func(
		cfg backend.FastDecoderConfig,
		embedTokens backend.FastDecoderLinearWeight,
		layers []backend.FastDecoderLayerWeights,
		finalNorm []float32,
		lmHead backend.FastDecoderLinearWeight,
	) (backend.FastDecoderCUDA, error) {
		cudaLayers := make([]FastDecoderLayerWeights, len(layers))
		for i, l := range layers {
			cudaLayers[i] = FastDecoderLayerWeights{
				InputLayernorm:         l.InputLayernorm,
				QProj:                  fromBackendFastDecoderLinearWeight(l.QProj),
				QBias:                  l.QBias,
				KProj:                  fromBackendFastDecoderLinearWeight(l.KProj),
				KBias:                  l.KBias,
				VProj:                  fromBackendFastDecoderLinearWeight(l.VProj),
				VBias:                  l.VBias,
				OProj:                  fromBackendFastDecoderLinearWeight(l.OProj),
				OBias:                  l.OBias,
				QNorm:                  l.QNorm,
				KNorm:                  l.KNorm,
				PostAttentionLayernorm: l.PostAttentionLayernorm,
				GateProj:               fromBackendFastDecoderLinearWeight(l.GateProj),
				UpProj:                 fromBackendFastDecoderLinearWeight(l.UpProj),
				DownProj:               fromBackendFastDecoderLinearWeight(l.DownProj),
			}
		}
		dec, err := NewFastDecoderCUDA(FastDecoderConfig{
			VocabSize:             cfg.VocabSize,
			HiddenSize:            cfg.HiddenSize,
			IntermediateSize:      cfg.IntermediateSize,
			NumHiddenLayers:       cfg.NumHiddenLayers,
			NumAttentionHeads:     cfg.NumAttentionHeads,
			NumKeyValueHeads:      cfg.NumKeyValueHeads,
			HeadDim:               cfg.HeadDim,
			MaxPositionEmbeddings: cfg.MaxPositionEmbeddings,
			RMSNormEps:            cfg.RMSNormEps,
			RopeTheta:             cfg.RopeTheta,
			TieWordEmbeddings:     cfg.TieWordEmbeddings,
			LoopStart:             cfg.LoopStart,
			LoopEnd:               cfg.LoopEnd,
			LoopPasses:            cfg.LoopPasses,
			SlidingWindowSize:     cfg.SlidingWindowSize,
			GlobalLayerStride:     cfg.GlobalLayerStride,
			FinalLogitSoftcap:     cfg.FinalLogitSoftcap,
		}, fromBackendFastDecoderLinearWeight(embedTokens), cudaLayers, finalNorm, fromBackendFastDecoderLinearWeight(lmHead))
		if err != nil {
			return nil, err
		}
		return &fastDecoderCUDAAdapter{inner: dec}, nil
	})
}

func fromBackendFastDecoderLinearWeight(w backend.FastDecoderLinearWeight) FastDecoderLinearWeight {
	return FastDecoderLinearWeight{
		Rows:      w.Rows,
		Cols:      w.Cols,
		Format:    w.Format,
		GroupSize: w.GroupSize,
		F32:       w.F32,
		Q8:        w.Q8,
		Q4:        w.Q4,
		Scales:    w.Scales,
	}
}

func fromBackendFastTransformerConfig(cfg backend.FastTransformerConfig) FastTransformerConfig {
	return FastTransformerConfig{
		VocabSize:               cfg.VocabSize,
		MaxSeqLen:               cfg.MaxSeqLen,
		MaxBatchSize:            cfg.MaxBatchSize,
		ModelDim:                cfg.ModelDim,
		FFNDim:                  cfg.FFNDim,
		NumLayers:               cfg.NumLayers,
		NumQHeads:               cfg.NumQHeads,
		NumKVHeads:              cfg.NumKVHeads,
		Causal:                  cfg.Causal,
		UseRMSNorm:              cfg.UseRMSNorm,
		UseSwiGLU:               cfg.UseSwiGLU,
		UseBF16:                 cfg.UseBF16,
		ActivationCheckpointing: cfg.ActivationCheckpointing,
		UseCUDAGraph:            cfg.UseCUDAGraph,
		TieEmbeddings:           cfg.TieEmbeddings,
		NormEps:                 cfg.NormEps,
		RoPEBase:                cfg.RoPEBase,
		RoPEScale:               cfg.RoPEScale,
		LearningRate:            cfg.LearningRate,
		WeightDecay:             cfg.WeightDecay,
		Beta1:                   cfg.Beta1,
		Beta2:                   cfg.Beta2,
		AdamEps:                 cfg.AdamEps,
		MaxGradNorm:             cfg.MaxGradNorm,
		VocabChunkSize:          cfg.VocabChunkSize,
		LoopStart:               cfg.LoopStart,
		LoopEnd:                 cfg.LoopEnd,
		LoopPasses:              cfg.LoopPasses,
		SlidingWindowSize:       cfg.SlidingWindowSize,
		GlobalLayerStride:       cfg.GlobalLayerStride,
		FinalLogitSoftcap:       cfg.FinalLogitSoftcap,
		UseQKNorm:               cfg.UseQKNorm,
		UseQ4Base:               cfg.UseQ4Base,
		Q4GroupSize:             cfg.Q4GroupSize,
		EmbeddingOnly:           cfg.EmbeddingOnly,
		QATBits:                 cfg.QATBits,
		QATGroupSize:            cfg.QATGroupSize,
		UseDocMask:              cfg.UseDocMask,
		LoRARank:                cfg.LoRARank,
		LoRAAlpha:               cfg.LoRAAlpha,
		LoRATargets:             cfg.LoRATargets,
	}
}

func toBackendFastTransformerConfig(cfg FastTransformerConfig) backend.FastTransformerConfig {
	return backend.FastTransformerConfig{
		VocabSize:               cfg.VocabSize,
		MaxSeqLen:               cfg.MaxSeqLen,
		MaxBatchSize:            cfg.MaxBatchSize,
		ModelDim:                cfg.ModelDim,
		FFNDim:                  cfg.FFNDim,
		NumLayers:               cfg.NumLayers,
		NumQHeads:               cfg.NumQHeads,
		NumKVHeads:              cfg.NumKVHeads,
		Causal:                  cfg.Causal,
		UseRMSNorm:              cfg.UseRMSNorm,
		UseSwiGLU:               cfg.UseSwiGLU,
		UseBF16:                 cfg.UseBF16,
		ActivationCheckpointing: cfg.ActivationCheckpointing,
		UseCUDAGraph:            cfg.UseCUDAGraph,
		TieEmbeddings:           cfg.TieEmbeddings,
		NormEps:                 cfg.NormEps,
		RoPEBase:                cfg.RoPEBase,
		RoPEScale:               cfg.RoPEScale,
		LearningRate:            cfg.LearningRate,
		WeightDecay:             cfg.WeightDecay,
		Beta1:                   cfg.Beta1,
		Beta2:                   cfg.Beta2,
		AdamEps:                 cfg.AdamEps,
		MaxGradNorm:             cfg.MaxGradNorm,
		VocabChunkSize:          cfg.VocabChunkSize,
		LoopStart:               cfg.LoopStart,
		LoopEnd:                 cfg.LoopEnd,
		LoopPasses:              cfg.LoopPasses,
		SlidingWindowSize:       cfg.SlidingWindowSize,
		GlobalLayerStride:       cfg.GlobalLayerStride,
		FinalLogitSoftcap:       cfg.FinalLogitSoftcap,
		UseQKNorm:               cfg.UseQKNorm,
		UseQ4Base:               cfg.UseQ4Base,
		Q4GroupSize:             cfg.Q4GroupSize,
		EmbeddingOnly:           cfg.EmbeddingOnly,
		QATBits:                 cfg.QATBits,
		QATGroupSize:            cfg.QATGroupSize,
		UseDocMask:              cfg.UseDocMask,
		LoRARank:                cfg.LoRARank,
		LoRAAlpha:               cfg.LoRAAlpha,
		LoRATargets:             cfg.LoRATargets,
	}
}

type fastTransformerEngineAdapter struct {
	inner *FastTransformerEngine
}

func (a *fastTransformerEngineAdapter) Close()                  { a.inner.Close() }
func (a *fastTransformerEngineAdapter) TotalParams() int        { return a.inner.TotalParams() }
func (a *fastTransformerEngineAdapter) SlabBytes() (int, int, int, int) {
	return a.inner.SlabBytes()
}
func (a *fastTransformerEngineAdapter) PrefetchBatch(tokens, targets []int32, batchSize, seqLen int) error {
	return a.inner.PrefetchBatch(tokens, targets, batchSize, seqLen)
}
func (a *fastTransformerEngineAdapter) TrainStep(tokens, targets []int32, batchSize, seqLen int) (backend.FastTransformerStepResult, error) {
	res, err := a.inner.TrainStep(tokens, targets, batchSize, seqLen)
	return backend.FastTransformerStepResult{
		Loss:        res.Loss,
		Step:        res.Step,
		GraphReplay: res.GraphReplay,
	}, err
}
func (a *fastTransformerEngineAdapter) ComputeGradients(tokens, targets []int32, batchSize, seqLen int) (float32, error) {
	return a.inner.ComputeGradients(tokens, targets, batchSize, seqLen)
}
func (a *fastTransformerEngineAdapter) ForwardHidden(tokens []int32, batchSize, seqLen int) ([]float32, error) {
	return a.inner.ForwardHidden(tokens, batchSize, seqLen)
}
func (a *fastTransformerEngineAdapter) SetLearningRate(lr float32) error {
	return a.inner.SetLearningRate(lr)
}
func (a *fastTransformerEngineAdapter) ZeroGrads() error { return a.inner.ZeroGrads() }
func (a *fastTransformerEngineAdapter) AccumulateGradients(tokens, targets []int32, batchSize, seqLen int) (float32, int, error) {
	return a.inner.AccumulateGradients(tokens, targets, batchSize, seqLen)
}
func (a *fastTransformerEngineAdapter) AccumulateGradientsDistill(tokens, targets, teacherIDs []int32, teacherProbs []float32, topK int, distillAlpha float32, batchSize, seqLen int) (float32, int, error) {
	return a.inner.AccumulateGradientsDistill(tokens, targets, teacherIDs, teacherProbs, topK, distillAlpha, batchSize, seqLen)
}
func (a *fastTransformerEngineAdapter) EvalLoss(tokens, targets []int32, batchSize, seqLen int) (float32, int, error) {
	return a.inner.EvalLoss(tokens, targets, batchSize, seqLen)
}
func (a *fastTransformerEngineAdapter) SetDocIDs(docIDs []int32, batchSize, seqLen int) error {
	return a.inner.SetDocIDs(docIDs, batchSize, seqLen)
}
func (a *fastTransformerEngineAdapter) StepOptimizer(gradScale float32) (int, error) {
	return a.inner.StepOptimizer(gradScale)
}
func (a *fastTransformerEngineAdapter) ExportWeightsF32() (map[string][]float32, error) {
	return a.inner.ExportWeightsF32()
}
func (a *fastTransformerEngineAdapter) LoadWeightsF32(weights map[string][]float32) error {
	return a.inner.LoadWeightsF32(weights)
}
func (a *fastTransformerEngineAdapter) ExportCheckpoint(path string) error {
	return a.inner.ExportCheckpoint(path)
}
func (a *fastTransformerEngineAdapter) LoadCheckpoint(path string) error {
	return a.inner.LoadCheckpoint(path)
}
func (a *fastTransformerEngineAdapter) LoRAParams() int {
	return a.inner.LoRAParams()
}
func (a *fastTransformerEngineAdapter) ExportLoRAF32() (map[string][]float32, error) {
	return a.inner.ExportLoRAF32()
}
func (a *fastTransformerEngineAdapter) LoadLoRAF32(weights map[string][]float32) error {
	return a.inner.LoadLoRAF32(weights)
}
func (a *fastTransformerEngineAdapter) ResetLoRA(seed int64) error {
	return a.inner.ResetLoRA(seed)
}
func (a *fastTransformerEngineAdapter) LoadWeightsQ4(q4Weights map[string]backend.FastQ4Weight, normsF32 map[string][]float32) error {
	cudaQ4 := make(map[string]FastQ4Weight, len(q4Weights))
	for k, w := range q4Weights {
		cudaQ4[k] = FastQ4Weight{
			Rows:      w.Rows,
			Cols:      w.Cols,
			GroupSize: w.GroupSize,
			Q4:        w.Q4,
			Scales:    w.Scales,
		}
	}
	return a.inner.LoadWeightsQ4(cudaQ4, normsF32)
}
func (a *fastTransformerEngineAdapter) BackwardFromHidden(dFinalNormOut []float32, batchSize, seqLen int, zeroGrads bool) error {
	return a.inner.BackwardFromHidden(dFinalNormOut, batchSize, seqLen, zeroGrads)
}

type fastEmbedderTrainerAdapter struct {
	inner *FastEmbedderTrainer
}

func (a *fastEmbedderTrainerAdapter) TotalParams() int { return a.inner.TotalParams() }
func (a *fastEmbedderTrainerAdapter) SlabBytes() (int, int, int, int) {
	return a.inner.SlabBytes()
}
func (a *fastEmbedderTrainerAdapter) StepContrastive(queryTokens, queryMasks, posTokens, posMasks []int32, batchSize, seqLen int, teacherMargins []float32) (backend.FastEmbedderStepMetrics, error) {
	m, err := a.inner.StepContrastive(queryTokens, queryMasks, posTokens, posMasks, batchSize, seqLen, teacherMargins)
	return toBackendFastEmbedderMetrics(m), err
}
func (a *fastEmbedderTrainerAdapter) ComputeGradientsContrastive(queryTokens, queryMasks, posTokens, posMasks []int32, batchSize, seqLen int, teacherMargins []float32) (backend.FastEmbedderStepMetrics, error) {
	m, err := a.inner.ComputeGradientsContrastive(queryTokens, queryMasks, posTokens, posMasks, batchSize, seqLen, teacherMargins)
	return toBackendFastEmbedderMetrics(m), err
}
func (a *fastEmbedderTrainerAdapter) EncodeBatch(tokens, masks []int32, batchSize, seqLen int) ([]float32, error) {
	return a.inner.EncodeBatch(tokens, masks, batchSize, seqLen)
}
func (a *fastEmbedderTrainerAdapter) ExportWeightsF32() (map[string][]float32, error) {
	return a.inner.ExportWeightsF32()
}
func (a *fastEmbedderTrainerAdapter) LoadWeightsF32(weights map[string][]float32) error {
	return a.inner.LoadWeightsF32(weights)
}
func (a *fastEmbedderTrainerAdapter) Close() error { return a.inner.Close() }

func toBackendFastEmbedderMetrics(m FastEmbedderStepMetrics) backend.FastEmbedderStepMetrics {
	return backend.FastEmbedderStepMetrics{
		Loss:            m.Loss,
		ContrastiveLoss: m.ContrastiveLoss,
		MarginMSELoss:   m.MarginMSELoss,
		MeanPosCosine:   m.MeanPosCosine,
		MeanNegCosine:   m.MeanNegCosine,
		DimLosses:       m.DimLosses,
		DimPosCosines:   m.DimPosCosines,
		DimNegCosines:   m.DimNegCosines,
		Step:            m.Step,
		TokensProcessed: m.TokensProcessed,
		PairsProcessed:  m.PairsProcessed,
	}
}

type fastDecoderCUDAAdapter struct {
	inner *FastDecoderCUDA
}

func (a *fastDecoderCUDAAdapter) Close()                  { a.inner.Close() }
func (a *fastDecoderCUDAAdapter) WeightVRAMBytes() uint64 { return a.inner.WeightVRAMBytes() }
func (a *fastDecoderCUDAAdapter) NewKVCache(maxSeqLen int) (backend.FastDecoderKVCache, error) {
	return a.inner.NewKVCache(maxSeqLen)
}
func (a *fastDecoderCUDAAdapter) NewTurboQuantKVCache(maxSeqLen, bits int, seed int64, windows []int) (backend.FastDecoderKVCache, error) {
	c, err := a.inner.newTurboQuantKVCache(maxSeqLen, bits, seed, windows)
	if err != nil {
		return nil, err
	}
	return c, nil
}
func (a *fastDecoderCUDAAdapter) Forward(tokens []int32, cache backend.FastDecoderKVCache) ([]float32, error) {
	c, ok := cache.(*FastDecoderKVCache)
	if !ok || c == nil {
		return nil, fmt.Errorf("invalid CUDA decoder KV cache type %T", cache)
	}
	return a.inner.Forward(tokens, c)
}

func (a *fastDecoderCUDAAdapter) ForwardInto(tokens []int32, cache backend.FastDecoderKVCache, dst []float32) ([]float32, error) {
	c, ok := cache.(*FastDecoderKVCache)
	if !ok || c == nil {
		return nil, fmt.Errorf("invalid CUDA decoder KV cache type %T", cache)
	}
	return a.inner.ForwardInto(tokens, c, dst)
}

func (a *fastDecoderCUDAAdapter) SetLogitRowRange(start, count int) error {
	return a.inner.SetLogitRowRange(start, count)
}

func (a *fastDecoderCUDAAdapter) SetLoRA(adapters []backend.FastDecoderLoRAAdapter) error {
	return a.inner.SetLoRA(fromBackendFastDecoderLoRAAdapters(adapters))
}

func (a *fastDecoderCUDAAdapter) ClearLoRA() {
	a.inner.ClearLoRA()
}

func (a *fastDecoderCUDAAdapter) LoRAVRAMBytes() uint64 {
	return a.inner.LoRAVRAMBytes()
}

func fromBackendFastDecoderLoRAAdapters(adapters []backend.FastDecoderLoRAAdapter) []FastDecoderLoRAAdapter {
	if len(adapters) == 0 {
		return nil
	}
	totalLayers := 0
	totalMats := 0
	countMat := func(m *backend.FastDecoderLoRAMatrix) {
		if m != nil {
			totalMats++
		}
	}
	for i := range adapters {
		totalLayers += len(adapters[i].Layers)
		for j := range adapters[i].Layers {
			lay := &adapters[i].Layers[j]
			countMat(lay.QProj)
			countMat(lay.KProj)
			countMat(lay.VProj)
			countMat(lay.OProj)
			countMat(lay.GateProj)
			countMat(lay.UpProj)
			countMat(lay.DownProj)
		}
	}
	matSlab := make([]FastDecoderLoRAMatrix, totalMats)
	layerSlab := make([]FastDecoderLoRALayer, totalLayers)
	matIdx := 0
	convMat := func(m *backend.FastDecoderLoRAMatrix) *FastDecoderLoRAMatrix {
		if m == nil {
			return nil
		}
		dst := &matSlab[matIdx]
		matIdx++
		*dst = FastDecoderLoRAMatrix{
			Rank:   m.Rank,
			InDim:  m.InDim,
			OutDim: m.OutDim,
			A:      m.A,
			B:      m.B,
		}
		return dst
	}

	out := make([]FastDecoderLoRAAdapter, len(adapters))
	layerOff := 0
	for i, ad := range adapters {
		nL := len(ad.Layers)
		layers := layerSlab[layerOff : layerOff+nL : layerOff+nL]
		layerOff += nL
		for j, lay := range ad.Layers {
			layers[j] = FastDecoderLoRALayer{
				QProj:    convMat(lay.QProj),
				KProj:    convMat(lay.KProj),
				VProj:    convMat(lay.VProj),
				OProj:    convMat(lay.OProj),
				GateProj: convMat(lay.GateProj),
				UpProj:   convMat(lay.UpProj),
				DownProj: convMat(lay.DownProj),
			}
		}
		out[i] = FastDecoderLoRAAdapter{
			ID:     ad.ID,
			Scale:  ad.Scale,
			Layers: layers,
		}
	}
	return out
}
