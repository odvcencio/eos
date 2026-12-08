package eosruntime

import (
	"fmt"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
)

type portableDecoderState struct {
	kind   eosartifact.BackendKind
	engine backend.PortableDecoder
}

// EnableBackend enables a specific native decoder backend for this model.
// The caller keeps ownership of the model and releases device memory with Close.
func (m *DecoderModel) EnableBackend(kind eosartifact.BackendKind) error {
	if kind == eosartifact.BackendCUDA {
		return m.EnableCUDA()
	}
	if m == nil {
		return fmt.Errorf("nil decoder model")
	}
	m.deviceMu.Lock()
	defer m.deviceMu.Unlock()
	if m.portable != nil && m.portable.kind == kind {
		return nil
	}
	if m.cuda != nil || m.portable != nil {
		return fmt.Errorf("close the decoder's current backend before enabling %s", kind)
	}
	m.loraMu.RLock()
	hasLoRA := len(m.activeLoRAs) != 0
	m.loraMu.RUnlock()
	if hasLoRA {
		return fmt.Errorf("%s decoder requires base weights without LoRA adapters", kind)
	}
	w, err := m.deviceWeights(m.LMHead == nil || m.LMHead == m.EmbedTokens)
	if err != nil {
		return err
	}
	engine, err := backend.NewPortableDecoder(kind, w.config, w.embed, w.layers, m.Norm, w.head)
	if err != nil {
		return err
	}
	m.portable = &portableDecoderState{kind: kind, engine: engine}
	return nil
}

// Close releases the decoder's device resources. The host weights remain usable.
func (m *DecoderModel) Close() {
	if m == nil {
		return
	}
	m.deviceMu.Lock()
	defer m.deviceMu.Unlock()
	m.closeCUDALocked()
	if m.portable != nil {
		m.portable.engine.Close()
		m.portable = nil
	}
}

// BackendName returns the active decoder backend, or cpu for the host model.
func (m *DecoderModel) BackendName() string {
	if m != nil {
		m.deviceMu.RLock()
		defer m.deviceMu.RUnlock()
		if m.portable != nil {
			return string(m.portable.kind)
		}
		if m.cuda != nil {
			return "cuda"
		}
	}
	return "cpu"
}

// WeightVRAMBytes reports model weight payload allocated by the device backend.
func (m *DecoderModel) WeightVRAMBytes() uint64 {
	if m == nil {
		return 0
	}
	m.deviceMu.RLock()
	defer m.deviceMu.RUnlock()
	if m.portable != nil {
		return m.portable.engine.Stats().WeightBytes
	}
	return m.cudaWeightVRAMBytesLocked()
}

// PortableDecoderStats returns allocation and dispatch counters for Metal or Vulkan.
func (m *DecoderModel) PortableDecoderStats() (backend.PortableDecoderStats, bool) {
	if m != nil {
		m.deviceMu.RLock()
		defer m.deviceMu.RUnlock()
		if m.portable != nil {
			return m.portable.engine.Stats(), true
		}
	}
	return backend.PortableDecoderStats{}, false
}

func (m *DecoderModel) tryPortableForward(tokens []int32, cache *DecoderKVCache) ([]float32, bool, error) {
	m.deviceMu.RLock()
	defer m.deviceMu.RUnlock()
	if m.portable == nil {
		if cache.portableKV != nil {
			return nil, true, fmt.Errorf("release the portable GPU cache before running on another backend")
		}
		return nil, false, nil
	}
	if cache.mode != KVCacheModeDense || cache.cudaKV != nil {
		return nil, true, fmt.Errorf("%s decoder requires a dense KV cache", m.portable.kind)
	}
	if cache.portableKV == nil {
		for _, n := range cache.seqLens {
			if n != 0 {
				return nil, true, fmt.Errorf("reset the KV cache before switching to %s", m.portable.kind)
			}
		}
		capacity := cache.maxSeqLen
		if capacity <= 0 {
			capacity = m.Config.MaxPositionEmbeddings
		}
		gpuCache, err := m.portable.engine.NewCache(capacity)
		if err != nil {
			return nil, true, err
		}
		cache.portableKV = gpuCache
		clear(cache.denseKeys)
		clear(cache.denseValues)
	}
	logits, err := m.portable.engine.Forward(tokens, cache.portableKV, true)
	if err == nil {
		for i := range cache.seqLens {
			cache.seqLens[i] += len(tokens)
		}
	}
	return logits, true, err
}

func (m *DecoderModel) tryPortableHidden(ids []int) ([]float32, bool, error) {
	m.deviceMu.RLock()
	defer m.deviceMu.RUnlock()
	if m.portable == nil {
		return nil, false, nil
	}
	cache, err := m.portable.engine.NewCache(len(ids))
	if err != nil {
		return nil, true, err
	}
	defer cache.Close()
	tokens := make([]int32, len(ids))
	for i, id := range ids {
		tokens[i] = int32(id)
	}
	result, err := m.portable.engine.Forward(tokens, cache, false)
	return result, true, err
}

type decoderDeviceWeights struct {
	config      backend.FastDecoderConfig
	embed, head backend.FastDecoderLinearWeight
	layers      []backend.FastDecoderLayerWeights
}

func (m *DecoderModel) deviceWeights(tied bool) (decoderDeviceWeights, error) {
	if m.EmbedTokens == nil || m.LMHead == nil && !tied {
		return decoderDeviceWeights{}, fmt.Errorf("decoder is missing token embeddings or LM head weights")
	}
	w := decoderDeviceWeights{embed: deviceLinearWeight(m.EmbedTokens), layers: make([]backend.FastDecoderLayerWeights, len(m.Layers))}
	if !tied {
		w.head = deviceLinearWeight(m.LMHead)
	}
	for i, l := range m.Layers {
		if l.QProj == nil || l.KProj == nil || l.VProj == nil || l.OProj == nil || l.GateProj == nil || l.UpProj == nil || l.DownProj == nil {
			return decoderDeviceWeights{}, fmt.Errorf("decoder layer %d is missing projection weights", i)
		}
		w.layers[i] = backend.FastDecoderLayerWeights{
			InputLayernorm: l.InputLayernorm, PostAttentionLayernorm: l.PostAttentionLayernorm, QNorm: l.QNorm, KNorm: l.KNorm,
			QProj: deviceLinearWeight(l.QProj), QBias: l.QBias, KProj: deviceLinearWeight(l.KProj), KBias: l.KBias,
			VProj: deviceLinearWeight(l.VProj), VBias: l.VBias, OProj: deviceLinearWeight(l.OProj), OBias: l.OBias,
			GateProj: deviceLinearWeight(l.GateProj), UpProj: deviceLinearWeight(l.UpProj), DownProj: deviceLinearWeight(l.DownProj),
		}
	}
	c := m.Config
	w.config = backend.FastDecoderConfig{
		VocabSize: c.VocabSize, HiddenSize: c.HiddenSize, IntermediateSize: c.IntermediateSize,
		NumHiddenLayers: c.NumHiddenLayers, NumAttentionHeads: c.NumAttentionHeads, NumKeyValueHeads: c.NumKeyValueHeads,
		HeadDim: c.HeadDim, MaxPositionEmbeddings: c.MaxPositionEmbeddings, RMSNormEps: float32(c.RMSNormEps), RopeTheta: c.RopeTheta,
		TieWordEmbeddings: tied, LoopStart: c.LoopStart, LoopEnd: c.LoopEnd, LoopPasses: c.LoopPasses,
		SlidingWindowSize: c.SlidingWindowSize, GlobalLayerStride: c.GlobalLayerStride, FinalLogitSoftcap: c.FinalLogitSoftcap,
	}
	return w, nil
}

func deviceLinearWeight(w *LinearWeight) backend.FastDecoderLinearWeight {
	return backend.FastDecoderLinearWeight{
		Rows: w.Rows, Cols: w.Cols, Format: string(w.Format), GroupSize: w.GroupSize,
		F32: w.F32, Q8: w.Q8, Q4: w.Q4, Scales: w.Scales,
	}
}
