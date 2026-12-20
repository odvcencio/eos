//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package qwen3tts

import (
	"fmt"

	"m31labs.dev/eos/runtime/backends/cuda"
)

type cudaDecoderStepper struct {
	dec   *cuda.FastDecoderCUDA
	cache *cuda.FastDecoderKVCache
}

func (s *cudaDecoderStepper) ForwardEmbeddings(embeds []float32, computeLogits bool) ([]float32, []float32, error) {
	return s.dec.ForwardEmbeddings(embeds, s.cache, computeLogits)
}

func (s *cudaDecoderStepper) Reset() {
	if s.cache != nil {
		s.cache.Reset()
	}
}

func (s *cudaDecoderStepper) SeqLen() int {
	if s.cache == nil {
		return 0
	}
	return s.cache.SeqLen(0)
}

func (s *cudaDecoderStepper) Snapshot() (any, error) {
	if s.cache == nil {
		return nil, fmt.Errorf("cuda kv cache not initialized")
	}
	return s.cache.Clone()
}

func (s *cudaDecoderStepper) Restore(snap any) error {
	cloned, ok := snap.(*cuda.FastDecoderKVCache)
	if !ok || cloned == nil {
		return fmt.Errorf("invalid cuda kv snapshot type %T", snap)
	}
	// Clone the snapshot so repeated restores leave the cached snapshot intact.
	next, err := cloned.Clone()
	if err != nil {
		return err
	}
	if s.cache != nil {
		s.cache.Close()
	}
	s.cache = next
	return nil
}

func (s *cudaDecoderStepper) Close() error {
	if s.cache != nil {
		s.cache.Close()
		s.cache = nil
	}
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

func toCUDALinear(w LinearWeight) cuda.FastDecoderLinearWeight {
	if w.Quant == QuantQ8 && len(w.Q8) == w.Rows*w.Cols && len(w.Q8Scale) == w.Rows {
		return cuda.FastDecoderLinearWeight{
			Rows:      w.Rows,
			Cols:      w.Cols,
			Format:    "q8",
			GroupSize: w.Cols,
			Q8:        w.Q8,
			Scales:    w.Q8Scale,
		}
	}
	return cuda.FastDecoderLinearWeight{
		Rows:   w.Rows,
		Cols:   w.Cols,
		Format: "f32",
		F32:    w.ToFloat32(),
	}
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

	cpMaxSeq := max(cpc.NumCodeGroups+8, 32)
	cpCfg := cuda.FastDecoderConfig{
		VocabSize:             0,
		HiddenSize:            cpc.HiddenSize,
		IntermediateSize:      cpc.IntermediateSize,
		NumHiddenLayers:       cpc.NumHiddenLayers,
		NumAttentionHeads:     cpc.NumAttentionHeads,
		NumKeyValueHeads:      cpc.NumKeyValueHeads,
		HeadDim:               cpc.HeadDim,
		MaxPositionEmbeddings: cpMaxSeq,
		RMSNormEps:            float32(cpc.RMSNormEps),
		RopeTheta:             cpc.RopeTheta,
	}
	cpDec, err := cuda.NewFastDecoderCUDA(
		cpCfg,
		cuda.FastDecoderLinearWeight{},
		toCUDALayers(cpw.Layers),
		cpw.FinalNorm,
		cuda.FastDecoderLinearWeight{},
	)
	if err != nil {
		talkerCache.Close()
		talkerDec.Close()
		return fmt.Errorf("init CUDA CodePredictor: %w", err)
	}
	cpCache, err := cpDec.NewKVCache(cpMaxSeq)
	if err != nil {
		cpDec.Close()
		talkerCache.Close()
		talkerDec.Close()
		return fmt.Errorf("init CUDA CodePredictor KV cache: %w", err)
	}

	codecCUDA, err := cuda.NewQwen3TTSCodec12HzCUDA(deviceID, toCUDACodecWeights(&e.weights.Codec))
	if err != nil {
		cpCache.Close()
		cpDec.Close()
		talkerCache.Close()
		talkerDec.Close()
		return fmt.Errorf("init CUDA Codec12Hz: %w", err)
	}

	e.SetTalkerBackend(&cudaDecoderStepper{dec: talkerDec, cache: talkerCache}, "cuda")
	e.SetCodePredictorBackend(&cudaDecoderStepper{dec: cpDec, cache: cpCache})
	e.SetCodecBackend(&cudaCodec12Hz{codec: codecCUDA})
	return nil
}
