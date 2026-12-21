//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package qwen3tts

import (
	"fmt"
	"os"

	"m31labs.dev/eos/runtime/backends/cuda"
)

const cudaMaxBatchSlots = 16

type cudaDecoderStepper struct {
	dec        *cuda.FastDecoderCUDA
	caches     []*cuda.FastDecoderKVCache
	maxSeq     int
	activeSlot int
}

func (s *cudaDecoderStepper) MaxBatchSlots() int {
	return cudaMaxBatchSlots
}

func (s *cudaDecoderStepper) EnsureBatchSlots(n int) error {
	if n < 0 || n > cudaMaxBatchSlots {
		return fmt.Errorf("invalid cuda batch slots %d (want 0..%d)", n, cudaMaxBatchSlots)
	}
	if n <= len(s.caches) {
		for i := 0; i < n; i++ {
			if s.caches[i] != nil {
				continue
			}
			if s.dec == nil {
				return fmt.Errorf("cuda decoder not initialized")
			}
			maxSeq := s.maxSeq
			if maxSeq <= 0 {
				maxSeq = 4096
			}
			c, err := s.dec.NewKVCache(maxSeq)
			if err != nil {
				return fmt.Errorf("init cuda kv cache slot %d: %w", i, err)
			}
			s.caches[i] = c
		}
		return nil
	}
	if s.dec == nil {
		return fmt.Errorf("cuda decoder not initialized")
	}
	maxSeq := s.maxSeq
	if maxSeq <= 0 {
		maxSeq = 4096
	}
	next := make([]*cuda.FastDecoderKVCache, n)
	copy(next, s.caches)
	for i := 0; i < n; i++ {
		if next[i] == nil {
			c, err := s.dec.NewKVCache(maxSeq)
			if err != nil {
				for j := len(s.caches); j < i; j++ {
					if next[j] != nil {
						next[j].Close()
					}
				}
				return fmt.Errorf("init cuda kv cache slot %d: %w", i, err)
			}
			next[i] = c
		}
	}
	s.caches = next
	return nil
}

func (s *cudaDecoderStepper) activeCache() *cuda.FastDecoderKVCache {
	if s.activeSlot >= 0 && s.activeSlot < len(s.caches) {
		return s.caches[s.activeSlot]
	}
	return nil
}

func (s *cudaDecoderStepper) SetActiveCache(slot int) error {
	if slot < 0 || slot >= cudaMaxBatchSlots {
		return fmt.Errorf("invalid cuda cache slot %d (want 0..%d)", slot, cudaMaxBatchSlots-1)
	}
	if err := s.EnsureBatchSlots(slot + 1); err != nil {
		return err
	}
	s.activeSlot = slot
	return nil
}

func (s *cudaDecoderStepper) ResetCache(slot int) {
	if slot >= 0 && slot < len(s.caches) && s.caches[slot] != nil {
		s.caches[slot].Reset()
	}
}

type fastDecoderDualEmbeds interface {
	ForwardEmbeddingsDual(embed0, embed1 []float32, cache0, cache1 *cuda.FastDecoderKVCache, computeLogits bool) ([]float32, []float32, []float32, []float32, error)
}

type fastDecoderBatchEmbeds interface {
	ForwardEmbeddingsBatch(embeds []float32, caches []*cuda.FastDecoderKVCache, computeLogits bool) ([]float32, []float32, error)
	CloseBatchSlots()
}

func (s *cudaDecoderStepper) ForwardEmbeddings(embeds []float32, computeLogits bool) ([]float32, []float32, error) {
	return s.dec.ForwardEmbeddings(embeds, s.activeCache(), computeLogits)
}

func (s *cudaDecoderStepper) ForwardEmbeddingsDual(embed0, embed1 []float32, computeLogits bool) ([]float32, []float32, []float32, []float32, error) {
	dual, ok := any(s.dec).(fastDecoderDualEmbeds)
	if !ok {
		return nil, nil, nil, nil, fmt.Errorf("cuda decoder does not support ForwardEmbeddingsDual in this build")
	}
	if len(s.caches) < 2 || s.caches[0] == nil || s.caches[1] == nil {
		return nil, nil, nil, nil, fmt.Errorf("cuda dual kv cache not initialized")
	}
	return dual.ForwardEmbeddingsDual(embed0, embed1, s.caches[0], s.caches[1], computeLogits)
}

func (s *cudaDecoderStepper) ForwardEmbeddingsBatch(slots []int, embeds []float32, computeLogits bool) ([]float32, []float32, error) {
	if len(slots) == 0 {
		return nil, nil, nil
	}
	maxSlot := 0
	for _, sl := range slots {
		if sl < 0 || sl >= cudaMaxBatchSlots {
			return nil, nil, fmt.Errorf("invalid cuda batch slot %d (want 0..%d)", sl, cudaMaxBatchSlots-1)
		}
		if sl > maxSlot {
			maxSlot = sl
		}
	}
	if err := s.EnsureBatchSlots(maxSlot + 1); err != nil {
		return nil, nil, err
	}
	caches := make([]*cuda.FastDecoderKVCache, len(slots))
	for i, sl := range slots {
		caches[i] = s.caches[sl]
	}
	batch, ok := any(s.dec).(fastDecoderBatchEmbeds)
	if !ok || os.Getenv("EOS_Q3T_NO_BATCH") == "1" || len(slots) == 1 {
		hidden := len(embeds) / len(slots)
		var outLogits, outHiddens []float32
		outHiddens = make([]float32, len(embeds))
		for i, c := range caches {
			l, h, err := s.dec.ForwardEmbeddings(embeds[i*hidden:(i+1)*hidden], c, computeLogits)
			if err != nil {
				return nil, nil, err
			}
			copy(outHiddens[i*hidden:(i+1)*hidden], h)
			if computeLogits {
				if outLogits == nil {
					outLogits = make([]float32, len(slots)*len(l))
				}
				copy(outLogits[i*len(l):(i+1)*len(l)], l)
			}
		}
		return outLogits, outHiddens, nil
	}
	return batch.ForwardEmbeddingsBatch(embeds, caches, computeLogits)
}

func (s *cudaDecoderStepper) Reset() {
	if c := s.activeCache(); c != nil {
		c.Reset()
	}
}

func (s *cudaDecoderStepper) SeqLen() int {
	if c := s.activeCache(); c != nil {
		return c.SeqLen(0)
	}
	return 0
}

func (s *cudaDecoderStepper) Snapshot() (any, error) {
	c := s.activeCache()
	if c == nil {
		return nil, fmt.Errorf("cuda kv cache not initialized")
	}
	return c.SnapshotCompact()
}

func (s *cudaDecoderStepper) Restore(snap any) error {
	c := s.activeCache()
	if c == nil {
		return fmt.Errorf("cuda kv cache not initialized")
	}
	switch v := snap.(type) {
	case *cuda.FastDecoderKVSnapshot:
		return c.RestoreCompact(v)
	case *cuda.FastDecoderKVCache:
		// Fallback for legacy full-cache snapshots.
		next, err := v.Clone()
		if err != nil {
			return err
		}
		c.Close()
		s.caches[s.activeSlot] = next
		return nil
	default:
		return fmt.Errorf("invalid cuda kv snapshot type %T", snap)
	}
}

func (s *cudaDecoderStepper) Close() error {
	if s.dec != nil {
		if batch, ok := any(s.dec).(fastDecoderBatchEmbeds); ok {
			batch.CloseBatchSlots()
		}
	}
	for i := range s.caches {
		if s.caches[i] != nil {
			s.caches[i].Close()
			s.caches[i] = nil
		}
	}
	s.caches = nil
	if s.dec != nil {
		s.dec.Close()
		s.dec = nil
	}
	return nil
}

type cudaCodec12Hz struct {
	codec *cuda.Qwen3TTSCodec12HzCUDA
}

func (c *cudaCodec12Hz) Decode(codes []int32, frames int) ([]float32, error) {
	return c.codec.Decode(codes, frames)
}

func (c *cudaCodec12Hz) Close() error {
	if c.codec != nil {
		err := c.codec.Close()
		c.codec = nil
		return err
	}
	return nil
}

func embedToF32(e EmbeddingWeight) []float32 {
	n := e.Vocab * e.Dim
	if len(e.F32) == n {
		return e.F32
	}
	out := make([]float32, n)
	for i := 0; i < n && i < len(e.BF16); i++ {
		out[i] = bf16ToFloat32(e.BF16[i])
	}
	return out
}

func resolveLinearGroupSize(w LinearWeight) int {
	if w.GroupSize > 0 {
		return w.GroupSize
	}
	return w.Cols
}

func toCUDALinear(w LinearWeight) cuda.FastDecoderLinearWeight {
	gs := resolveLinearGroupSize(w)
	if w.Cols > 0 && gs > 0 {
		groupsPerRow := (w.Cols + gs - 1) / gs
		if w.Quant == QuantQ4 {
			bytesPerRow := (w.Cols + 1) >> 1
			if len(w.Q4) == w.Rows*bytesPerRow && len(w.Q4Scale) == w.Rows*groupsPerRow {
				return cuda.FastDecoderLinearWeight{
					Rows:      w.Rows,
					Cols:      w.Cols,
					Format:    "q4",
					GroupSize: gs,
					Q4:        w.Q4,
					Scales:    w.Q4Scale,
				}
			}
		}
		if w.Quant == QuantQ8 {
			if len(w.Q8) == w.Rows*w.Cols && len(w.Q8Scale) == w.Rows*groupsPerRow {
				return cuda.FastDecoderLinearWeight{
					Rows:      w.Rows,
					Cols:      w.Cols,
					Format:    "q8",
					GroupSize: gs,
					Q8:        w.Q8,
					Scales:    w.Q8Scale,
				}
			}
		}
	}
	return cuda.FastDecoderLinearWeight{
		Rows:   w.Rows,
		Cols:   w.Cols,
		Format: "f32",
		F32:    w.ToFloat32(),
	}
}

func toCUDACPLinear(w LinearWeight) cuda.Qwen3TTSCodePredictorLinear {
	gs := resolveLinearGroupSize(w)
	if w.Cols > 0 && gs > 0 {
		groupsPerRow := (w.Cols + gs - 1) / gs
		if w.Quant == QuantQ4 {
			bytesPerRow := (w.Cols + 1) >> 1
			if len(w.Q4) == w.Rows*bytesPerRow && len(w.Q4Scale) == w.Rows*groupsPerRow {
				return cuda.Qwen3TTSCodePredictorLinear{
					Rows:      w.Rows,
					Cols:      w.Cols,
					Format:    "q4",
					GroupSize: gs,
					Q4:        w.Q4,
					Scales:    w.Q4Scale,
					Bias:      w.Bias,
				}
			}
		}
		if w.Quant == QuantQ8 {
			if len(w.Q8) == w.Rows*w.Cols && len(w.Q8Scale) == w.Rows*groupsPerRow {
				return cuda.Qwen3TTSCodePredictorLinear{
					Rows:      w.Rows,
					Cols:      w.Cols,
					Format:    "q8",
					GroupSize: gs,
					Q8:        w.Q8,
					Scales:    w.Q8Scale,
					Bias:      w.Bias,
				}
			}
		}
	}
	return cuda.Qwen3TTSCodePredictorLinear{
		Rows:   w.Rows,
		Cols:   w.Cols,
		Format: "f32",
		F32:    w.ToFloat32(),
		Bias:   w.Bias,
	}
}

func toCUDACPLayers(layers []DecoderLayerWeights) []cuda.Qwen3TTSCodePredictorLayerWeights {
	out := make([]cuda.Qwen3TTSCodePredictorLayerWeights, len(layers))
	for i, l := range layers {
		out[i] = cuda.Qwen3TTSCodePredictorLayerWeights{
			InputLayernorm:         l.InputNorm,
			QProj:                  toCUDACPLinear(l.QProj),
			KProj:                  toCUDACPLinear(l.KProj),
			VProj:                  toCUDACPLinear(l.VProj),
			OProj:                  toCUDACPLinear(l.OProj),
			QNorm:                  l.QNorm,
			KNorm:                  l.KNorm,
			PostAttentionLayernorm: l.PostNorm,
			GateProj:               toCUDACPLinear(l.GateProj),
			UpProj:                 toCUDACPLinear(l.UpProj),
			DownProj:               toCUDACPLinear(l.DownProj),
		}
	}
	return out
}

func toCUDALayers(layers []DecoderLayerWeights) []cuda.FastDecoderLayerWeights {
	out := make([]cuda.FastDecoderLayerWeights, len(layers))
	for i, l := range layers {
		out[i] = cuda.FastDecoderLayerWeights{
			InputLayernorm:         l.InputNorm,
			QProj:                  toCUDALinear(l.QProj),
			QBias:                  l.QProj.Bias,
			KProj:                  toCUDALinear(l.KProj),
			KBias:                  l.KProj.Bias,
			VProj:                  toCUDALinear(l.VProj),
			VBias:                  l.VProj.Bias,
			OProj:                  toCUDALinear(l.OProj),
			OBias:                  l.OProj.Bias,
			QNorm:                  l.QNorm,
			KNorm:                  l.KNorm,
			PostAttentionLayernorm: l.PostNorm,
			GateProj:               toCUDALinear(l.GateProj),
			UpProj:                 toCUDALinear(l.UpProj),
			DownProj:               toCUDALinear(l.DownProj),
		}
	}
	return out
}

func toCUDACodecLinear(w LinearWeight) cuda.Qwen3TTSLinearWeight {
	return cuda.Qwen3TTSLinearWeight{
		Weight: w.ToFloat32(),
		Bias:   w.Bias,
	}
}

func toCUDACodecConv1d(c Conv1dWeight) cuda.Qwen3TTSConv1dWeight {
	return cuda.Qwen3TTSConv1dWeight{
		Weight:     c.Weight,
		Bias:       c.Bias,
		InCh:       c.InCh,
		OutCh:      c.OutCh,
		KernelSize: c.Kernel,
		Dilation:   c.Dilation,
		Groups:     c.Groups,
	}
}

func toCUDACodecConvTrans(c ConvTranspose1dWeight) cuda.Qwen3TTSConvTranspose1dWeight {
	return cuda.Qwen3TTSConvTranspose1dWeight{
		Weight:     c.Weight,
		Bias:       c.Bias,
		InCh:       c.InCh,
		OutCh:      c.OutCh,
		KernelSize: c.Kernel,
		Stride:     c.Stride,
	}
}

func toCUDACodecSnake(s SnakeBetaParams) cuda.Qwen3TTSSnakeBetaWeights {
	return cuda.Qwen3TTSSnakeBetaWeights{
		Alpha: s.Alpha,
		Beta:  s.Beta,
	}
}

func toCUDACodecWeights(cw *Codec12HzWeights) cuda.Qwen3TTSCodec12HzWeights {
	sc := cw.Config
	preLayers := make([]cuda.Qwen3TTSPreTransformerLayerWeights, len(cw.PreTransformerLayers))
	for i, l := range cw.PreTransformerLayers {
		preLayers[i] = cuda.Qwen3TTSPreTransformerLayerWeights{
			InputLayernorm:         l.InputNorm,
			QProj:                  toCUDACodecLinear(l.QProj),
			KProj:                  toCUDACodecLinear(l.KProj),
			VProj:                  toCUDACodecLinear(l.VProj),
			OProj:                  toCUDACodecLinear(l.OProj),
			SelfAttnLayerScale:     l.AttnLayerScale,
			PostAttentionLayernorm: l.PostNorm,
			GateProj:               toCUDACodecLinear(l.GateProj),
			UpProj:                 toCUDACodecLinear(l.UpProj),
			DownProj:               toCUDACodecLinear(l.DownProj),
			MLPLayerScale:          l.MLPLayerScale,
		}
	}
	upsample := make([]cuda.Qwen3TTSUpsampleStageWeights, len(cw.UpsampleStages))
	for i, st := range cw.UpsampleStages {
		upsample[i] = cuda.Qwen3TTSUpsampleStageWeights{
			TransConv: toCUDACodecConvTrans(st.ConvT),
			ConvNeXt: cuda.Qwen3TTSConvNeXtWeights{
				DWConv:  toCUDACodecConv1d(st.ConvNeXt.DWConv),
				NormW:   st.ConvNeXt.NormWeight,
				NormB:   st.ConvNeXt.NormBias,
				PWConv1: toCUDACodecLinear(st.ConvNeXt.PWConv1),
				PWConv2: toCUDACodecLinear(st.ConvNeXt.PWConv2),
				Gamma:   st.ConvNeXt.Gamma,
			},
		}
	}
	blocks := make([]cuda.Qwen3TTSDecoderBlockWeights, len(cw.DecoderBlocks))
	for i, b := range cw.DecoderBlocks {
		var units [3]cuda.Qwen3TTSResidualUnitWeights
		for j := 0; j < 3; j++ {
			u := b.Units[j]
			units[j] = cuda.Qwen3TTSResidualUnitWeights{
				Act1:  toCUDACodecSnake(u.Act1),
				Conv1: toCUDACodecConv1d(u.Conv1),
				Act2:  toCUDACodecSnake(u.Act2),
				Conv2: toCUDACodecConv1d(u.Conv2),
			}
		}
		blocks[i] = cuda.Qwen3TTSDecoderBlockWeights{
			Act:       toCUDACodecSnake(b.Act),
			TransConv: toCUDACodecConvTrans(b.ConvT),
			ResUnits:  units,
		}
	}
	return cuda.Qwen3TTSCodec12HzWeights{
		Config: cuda.Qwen3TTSCodec12HzConfig{
			NumQuantizers:     sc.NumQuantizers,
			CodebookSize:      sc.CodebookSize,
			CodebookDim:       sc.CodebookDim,
			LatentDim:         sc.LatentDim,
			DecoderDim:        sc.DecoderDim,
			UpsamplingRatios:  sc.UpsamplingRatios,
			UpsampleRates:     sc.UpsampleRates,
			HiddenSize:        sc.HiddenSize,
			IntermediateSize:  sc.IntermediateSize,
			NumHiddenLayers:   sc.NumHiddenLayers,
			NumAttentionHeads: sc.NumAttentionHeads,
			NumKeyValueHeads:  sc.NumKeyValueHeads,
			HeadDim:           sc.HeadDim,
			RMSNormEps:        float32(sc.RMSNormEps),
			RopeTheta:         sc.RopeTheta,
			SlidingWindow:     sc.SlidingWindow,
		},
		RVQFirst: cuda.Qwen3TTSRVQWeights{
			Codebooks:  [][]float32{cw.RVQFirstCodebook},
			OutputProj: cw.RVQFirstOutProj,
		},
		RVQRest: cuda.Qwen3TTSRVQWeights{
			Codebooks:  cw.RVQRestCodebooks,
			OutputProj: cw.RVQRestOutProj,
		},
		PreConv: toCUDACodecConv1d(cw.PreConv),
		PreTransformer: cuda.Qwen3TTSPreTransformerWeights{
			InputProj:  toCUDACodecLinear(cw.PreTransformerInputProj),
			Layers:     preLayers,
			Norm:       cw.PreTransformerNorm,
			OutputProj: toCUDACodecLinear(cw.PreTransformerOutputProj),
		},
		Upsample:       upsample,
		DecoderInConv:  toCUDACodecConv1d(cw.DecoderInitConv),
		DecoderBlocks:  blocks,
		DecoderAct:     toCUDACodecSnake(cw.DecoderFinalAct),
		DecoderOutConv: toCUDACodecConv1d(cw.DecoderFinalConv),
	}
}

// EnableCUDA attaches CUDA FastDecoderCUDA (Talker + CodePredictor) and
// pure-Go Qwen3TTSCodec12HzCUDA waveform decoding to the engine.
func (e *Engine) EnableCUDA(deviceID int) error {
	if e == nil {
		return fmt.Errorf("nil qwen3tts engine")
	}
	cfg := e.cfg
	tc := &cfg.Talker
	cpc := &tc.CodePredictorConfig
	tw := &e.weights.Talker
	cpw := &tw.CodePredictor

	maxTalkerSeq := min(max(tc.MaxPositionEmbeddings, 4096), 4096)
	talkerCfg := cuda.FastDecoderConfig{
		VocabSize:             tc.VocabSize,
		HiddenSize:            tc.HiddenSize,
		IntermediateSize:      tc.IntermediateSize,
		NumHiddenLayers:       tc.NumHiddenLayers,
		NumAttentionHeads:     tc.NumAttentionHeads,
		NumKeyValueHeads:      tc.NumKeyValueHeads,
		HeadDim:               tc.HeadDim,
		MaxPositionEmbeddings: maxTalkerSeq,
		RMSNormEps:            float32(tc.RMSNormEps),
		RopeTheta:             tc.RopeTheta,
	}
	talkerDec, err := cuda.NewFastDecoderCUDA(
		talkerCfg,
		cuda.FastDecoderLinearWeight{},
		toCUDALayers(tw.Layers),
		tw.FinalNorm,
		toCUDALinear(tw.CodecHead),
	)
	if err != nil {
		return fmt.Errorf("init CUDA Talker: %w", err)
	}
	talkerCache, err := talkerDec.NewKVCache(maxTalkerSeq)
	if err != nil {
		talkerDec.Close()
		return fmt.Errorf("init CUDA Talker KV cache: %w", err)
	}

	nSub := cpc.NumCodeGroups - 1
	cpEmbeds := make([][]float32, len(cpw.CodecEmbedding))
	for i, emb := range cpw.CodecEmbedding {
		cpEmbeds[i] = embedToF32(emb)
	}
	lmHeads := make([]cuda.Qwen3TTSCodePredictorLinear, len(cpw.LMHead))
	for i, head := range cpw.LMHead {
		lmHeads[i] = toCUDACPLinear(head)
	}
	var smallProj *cuda.Qwen3TTSCodePredictorLinear
	if cpw.SmallToMTPProj != nil {
		p := toCUDACPLinear(*cpw.SmallToMTPProj)
		smallProj = &p
	}
	cpFast, err := cuda.NewQwen3TTSCodePredictorCUDA(
		deviceID,
		cuda.Qwen3TTSCodePredictorConfig{
			TalkerHiddenSize:  tw.TalkerHiddenDim,
			HiddenSize:        cpc.HiddenSize,
			IntermediateSize:  cpc.IntermediateSize,
			NumHiddenLayers:   cpc.NumHiddenLayers,
			NumAttentionHeads: cpc.NumAttentionHeads,
			NumKeyValueHeads:  cpc.NumKeyValueHeads,
			HeadDim:           cpc.HeadDim,
			VocabSize:         cpc.VocabSize,
			NumSubCodes:       nSub,
			RMSNormEps:        float32(cpc.RMSNormEps),
			RopeTheta:         cpc.RopeTheta,
		},
		cuda.Qwen3TTSCodePredictorWeights{
			TalkerCodecEmbed: embedToF32(tw.CodecEmbedding),
			CPCodecEmbeds:    cpEmbeds,
			SmallToMTPProj:   smallProj,
			Layers:           toCUDACPLayers(cpw.Layers),
			FinalNorm:        cpw.FinalNorm,
			LMHeads:          lmHeads,
		},
	)
	if err != nil {
		talkerCache.Close()
		talkerDec.Close()
		return fmt.Errorf("init CUDA 1-graph CodePredictor: %w", err)
	}

	codecCUDA, err := cuda.NewQwen3TTSCodec12HzCUDA(deviceID, toCUDACodecWeights(&e.weights.Codec))
	if err != nil {
		_ = cpFast.Close()
		talkerCache.Close()
		talkerDec.Close()
		return fmt.Errorf("init CUDA Codec12Hz: %w", err)
	}

	e.SetTalkerBackend(&cudaDecoderStepper{dec: talkerDec, caches: []*cuda.FastDecoderKVCache{talkerCache}, maxSeq: maxTalkerSeq}, "cuda")
	e.SetCodePredictorFastPath(cpFast)
	e.SetCodecBackend(&cudaCodec12Hz{codec: codecCUDA})
	return nil
}
