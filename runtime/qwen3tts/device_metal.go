//go:build darwin && cgo

package qwen3tts

import (
	"fmt"
	"os"

	"m31labs.dev/eos/runtime/backends/metal"
)

type metalDecoderStepper struct {
	dec *metal.Qwen3TTSDecoderMetal
}

func (s *metalDecoderStepper) MaxBatchSlots() int {
	return metal.MaxBatchDecoderSlots
}

func (s *metalDecoderStepper) EnsureBatchSlots(n int) error {
	if s.dec == nil {
		return fmt.Errorf("metal decoder closed")
	}
	return s.dec.EnsureBatchSlots(n)
}

func (s *metalDecoderStepper) ForwardEmbeddingsBatch(slots []int, embeds []float32, computeLogits bool) ([]float32, []float32, error) {
	if s.dec == nil {
		return nil, nil, fmt.Errorf("metal decoder closed")
	}
	if len(slots) == 0 {
		return nil, nil, nil
	}
	if os.Getenv("EOS_Q3T_NO_BATCH") == "1" || len(slots) == 1 {
		hidden := len(embeds) / len(slots)
		var outLogits []float32
		outHiddens := make([]float32, len(embeds))
		for i, sl := range slots {
			if err := s.dec.SetActiveCache(sl); err != nil {
				return nil, nil, err
			}
			l, h, err := s.dec.ForwardEmbeddings(embeds[i*hidden:(i+1)*hidden], computeLogits)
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
	return s.dec.ForwardEmbeddingsBatch(slots, embeds, computeLogits)
}

func (s *metalDecoderStepper) SetActiveCache(slot int) error {
	if s.dec == nil {
		return fmt.Errorf("metal decoder closed")
	}
	return s.dec.SetActiveCache(slot)
}

func (s *metalDecoderStepper) ResetCache(slot int) {
	if s.dec != nil {
		s.dec.ResetCache(slot)
	}
}

func (s *metalDecoderStepper) ForwardEmbeddings(embeds []float32, computeLogits bool) ([]float32, []float32, error) {
	return s.dec.ForwardEmbeddings(embeds, computeLogits)
}

func (s *metalDecoderStepper) ForwardEmbeddingsDual(embed0, embed1 []float32, computeLogits bool) ([]float32, []float32, []float32, []float32, error) {
	if s.dec == nil {
		return nil, nil, nil, nil, fmt.Errorf("metal decoder closed")
	}
	return s.dec.ForwardEmbeddingsDual(embed0, embed1, computeLogits)
}

func (s *metalDecoderStepper) Reset() {
	if s.dec != nil {
		s.dec.Reset()
	}
}

func (s *metalDecoderStepper) SeqLen() int {
	if s.dec == nil {
		return 0
	}
	return s.dec.SeqLen()
}

func (s *metalDecoderStepper) Snapshot() (any, error) {
	if s.dec == nil {
		return nil, fmt.Errorf("metal decoder closed")
	}
	return s.dec.Snapshot()
}

func (s *metalDecoderStepper) Restore(snap any) error {
	ms, ok := snap.(*metal.Qwen3TTSKVSnapshot)
	if !ok || ms == nil {
		return fmt.Errorf("invalid metal kv snapshot type %T", snap)
	}
	return s.dec.Restore(ms)
}

func (s *metalDecoderStepper) Close() error {
	if s.dec != nil {
		err := s.dec.Close()
		s.dec = nil
		return err
	}
	return nil
}

type metalCodec12Hz struct {
	codec *metal.Qwen3TTSCodec12HzMetal
}

func (c *metalCodec12Hz) Decode(codes []int32, frames int) ([]float32, error) {
	return c.codec.Decode(codes, frames)
}

func (c *metalCodec12Hz) Close() error {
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

func toMetalLinear(w LinearWeight) metal.Qwen3TTSDecoderLinear {
	gs := resolveLinearGroupSize(w)
	if w.Cols > 0 && gs > 0 {
		groupsPerRow := (w.Cols + gs - 1) / gs
		if w.Quant == QuantQ4 {
			bytesPerRow := (w.Cols + 1) >> 1
			if len(w.Q4) == w.Rows*bytesPerRow && len(w.Q4Scale) == w.Rows*groupsPerRow {
				return metal.Qwen3TTSDecoderLinear{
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
				return metal.Qwen3TTSDecoderLinear{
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
	return metal.Qwen3TTSDecoderLinear{
		Rows:   w.Rows,
		Cols:   w.Cols,
		Format: "f32",
		F32:    w.ToFloat32(),
		Bias:   w.Bias,
	}
}

func toMetalLayers(layers []DecoderLayerWeights) []metal.Qwen3TTSDecoderLayerWeights {
	out := make([]metal.Qwen3TTSDecoderLayerWeights, len(layers))
	for i, l := range layers {
		out[i] = metal.Qwen3TTSDecoderLayerWeights{
			InputLayernorm:         l.InputNorm,
			QProj:                  toMetalLinear(l.QProj),
			KProj:                  toMetalLinear(l.KProj),
			VProj:                  toMetalLinear(l.VProj),
			OProj:                  toMetalLinear(l.OProj),
			QNorm:                  l.QNorm,
			KNorm:                  l.KNorm,
			PostAttentionLayernorm: l.PostNorm,
			GateProj:               toMetalLinear(l.GateProj),
			UpProj:                 toMetalLinear(l.UpProj),
			DownProj:               toMetalLinear(l.DownProj),
		}
	}
	return out
}

func toMetalCodecLinear(w LinearWeight) metal.Qwen3TTSLinearWeight {
	return metal.Qwen3TTSLinearWeight{Weight: w.ToFloat32(), Bias: w.Bias}
}

func toMetalCodecConv1d(c Conv1dWeight) metal.Qwen3TTSConv1dWeight {
	return metal.Qwen3TTSConv1dWeight{
		Weight: c.Weight, Bias: c.Bias, InCh: c.InCh, OutCh: c.OutCh,
		KernelSize: c.Kernel, Dilation: c.Dilation, Groups: c.Groups,
	}
}

func toMetalCodecConvTrans(c ConvTranspose1dWeight) metal.Qwen3TTSConvTranspose1dWeight {
	return metal.Qwen3TTSConvTranspose1dWeight{
		Weight: c.Weight, Bias: c.Bias, InCh: c.InCh, OutCh: c.OutCh,
		KernelSize: c.Kernel, Stride: c.Stride,
	}
}

func toMetalCodecSnake(s SnakeBetaParams) metal.Qwen3TTSSnakeBetaWeights {
	return metal.Qwen3TTSSnakeBetaWeights{Alpha: s.Alpha, Beta: s.Beta}
}

func toMetalCodecWeights(cw *Codec12HzWeights) metal.Qwen3TTSCodec12HzWeights {
	sc := cw.Config
	preLayers := make([]metal.Qwen3TTSPreTransformerLayerWeights, len(cw.PreTransformerLayers))
	for i, l := range cw.PreTransformerLayers {
		preLayers[i] = metal.Qwen3TTSPreTransformerLayerWeights{
			InputLayernorm:         l.InputNorm,
			QProj:                  toMetalCodecLinear(l.QProj),
			KProj:                  toMetalCodecLinear(l.KProj),
			VProj:                  toMetalCodecLinear(l.VProj),
			OProj:                  toMetalCodecLinear(l.OProj),
			SelfAttnLayerScale:     l.AttnLayerScale,
			PostAttentionLayernorm: l.PostNorm,
			GateProj:               toMetalCodecLinear(l.GateProj),
			UpProj:                 toMetalCodecLinear(l.UpProj),
			DownProj:               toMetalCodecLinear(l.DownProj),
			MLPLayerScale:          l.MLPLayerScale,
		}
	}
	upsample := make([]metal.Qwen3TTSUpsampleStageWeights, len(cw.UpsampleStages))
	for i, st := range cw.UpsampleStages {
		upsample[i] = metal.Qwen3TTSUpsampleStageWeights{
			TransConv: toMetalCodecConvTrans(st.ConvT),
			ConvNeXt: metal.Qwen3TTSConvNeXtWeights{
				DWConv:  toMetalCodecConv1d(st.ConvNeXt.DWConv),
				NormW:   st.ConvNeXt.NormWeight,
				NormB:   st.ConvNeXt.NormBias,
				PWConv1: toMetalCodecLinear(st.ConvNeXt.PWConv1),
				PWConv2: toMetalCodecLinear(st.ConvNeXt.PWConv2),
				Gamma:   st.ConvNeXt.Gamma,
			},
		}
	}
	blocks := make([]metal.Qwen3TTSDecoderBlockWeights, len(cw.DecoderBlocks))
	for i, b := range cw.DecoderBlocks {
		var units [3]metal.Qwen3TTSResidualUnitWeights
		for j := 0; j < 3; j++ {
			u := b.Units[j]
			units[j] = metal.Qwen3TTSResidualUnitWeights{
				Act1:  toMetalCodecSnake(u.Act1),
				Conv1: toMetalCodecConv1d(u.Conv1),
				Act2:  toMetalCodecSnake(u.Act2),
				Conv2: toMetalCodecConv1d(u.Conv2),
			}
		}
		blocks[i] = metal.Qwen3TTSDecoderBlockWeights{
			Act:       toMetalCodecSnake(b.Act),
			TransConv: toMetalCodecConvTrans(b.ConvT),
			ResUnits:  units,
		}
	}
	return metal.Qwen3TTSCodec12HzWeights{
		Config: metal.Qwen3TTSCodec12HzConfig{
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
		RVQFirst: metal.Qwen3TTSRVQWeights{
			Codebooks:  [][]float32{cw.RVQFirstCodebook},
			OutputProj: cw.RVQFirstOutProj,
		},
		RVQRest: metal.Qwen3TTSRVQWeights{
			Codebooks:  cw.RVQRestCodebooks,
			OutputProj: cw.RVQRestOutProj,
		},
		PreConv: toMetalCodecConv1d(cw.PreConv),
		PreTransformer: metal.Qwen3TTSPreTransformerWeights{
			InputProj:  toMetalCodecLinear(cw.PreTransformerInputProj),
			Layers:     preLayers,
			Norm:       cw.PreTransformerNorm,
			OutputProj: toMetalCodecLinear(cw.PreTransformerOutputProj),
		},
		Upsample:       upsample,
		DecoderInConv:  toMetalCodecConv1d(cw.DecoderInitConv),
		DecoderBlocks:  blocks,
		DecoderAct:     toMetalCodecSnake(cw.DecoderFinalAct),
		DecoderOutConv: toMetalCodecConv1d(cw.DecoderFinalConv),
	}
}

// EnableMetal attaches Metal 4 Talker, CodePredictor, and 12Hz waveform decoding.
func (e *Engine) EnableMetal() error {
	if e == nil {
		return fmt.Errorf("nil qwen3tts engine")
	}
	cfg := e.cfg
	tc := &cfg.Talker
	cpc := &tc.CodePredictorConfig
	tw := &e.weights.Talker
	cpw := &tw.CodePredictor

	maxTalkerSeq := min(max(tc.MaxPositionEmbeddings, 4096), 4096)
	talkerDec, err := metal.NewQwen3TTSDecoderMetal(
		metal.Qwen3TTSDecoderConfig{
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
		},
		metal.Qwen3TTSDecoderWeights{
			Layers:    toMetalLayers(tw.Layers),
			FinalNorm: tw.FinalNorm,
			LMHead:    toMetalLinear(tw.CodecHead),
		},
	)
	if err != nil {
		return fmt.Errorf("init Metal Talker: %w", err)
	}

	nSub := cpc.NumCodeGroups - 1
	cpEmbeds := make([][]float32, len(cpw.CodecEmbedding))
	for i, emb := range cpw.CodecEmbedding {
		cpEmbeds[i] = embedToF32(emb)
	}
	lmHeads := make([]metal.Qwen3TTSDecoderLinear, len(cpw.LMHead))
	for i, head := range cpw.LMHead {
		lmHeads[i] = toMetalLinear(head)
	}
	var smallProj *metal.Qwen3TTSDecoderLinear
	if cpw.SmallToMTPProj != nil {
		p := toMetalLinear(*cpw.SmallToMTPProj)
		smallProj = &p
	}
	cpFast, err := metal.NewQwen3TTSCodePredictorMetal(
		metal.Qwen3TTSCodePredictorConfig{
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
		metal.Qwen3TTSCodePredictorWeights{
			TalkerCodecEmbed: embedToF32(tw.CodecEmbedding),
			CPCodecEmbeds:    cpEmbeds,
			SmallToMTPProj:   smallProj,
			Layers:           toMetalLayers(cpw.Layers),
			FinalNorm:        cpw.FinalNorm,
			LMHeads:          lmHeads,
		},
	)
	if err != nil {
		_ = talkerDec.Close()
		return fmt.Errorf("init Metal 1-CB CodePredictor: %w", err)
	}

	codecMtl, err := metal.NewQwen3TTSCodec12HzMetal(toMetalCodecWeights(&e.weights.Codec))
	if err != nil {
		_ = cpFast.Close()
		_ = talkerDec.Close()
		return fmt.Errorf("init Metal Codec12Hz: %w", err)
	}

	e.SetTalkerBackend(&metalDecoderStepper{dec: talkerDec}, "metal")
	e.SetCodePredictorFastPath(cpFast)
	e.SetCodecBackend(&metalCodec12Hz{codec: codecMtl})
	return nil
}
