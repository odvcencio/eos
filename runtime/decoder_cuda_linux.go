//go:build linux && cgo

package eosruntime

import (
	"encoding/binary"
	"fmt"
	"math"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

type cudaTurboQuantKVCache interface {
	EnableTurboQuant(bits int, seed int64, layerWindows []int) error
}

type cudaDecoderHiddenForwarder interface {
	ForwardLastHidden(tokens []int32, cache backend.FastDecoderKVCache) ([]float32, error)
}

type cudaQuantizedLoRABridge interface {
	SetParentLoRAQuantized(
		ids []string,
		scales []float32,
		numLayers int,
		ranks []int,
		inDims []int,
		outDims []int,
		formats []string,
		groupSizes []int,
		aF32 [][]float32,
		aQ4 [][]byte,
		aScales [][]float32,
		bF32 [][]float32,
		bQ4 [][]byte,
		bScales [][]float32,
	) error
}

type cudaDecoderState struct {
	engine     backend.FastDecoderCUDA
	loraBridge cudaQuantizedLoRABridge
}

type cudaKVCacheState struct {
	cache backend.FastDecoderKVCache
}

func toBackendLinearWeight(w *LinearWeight) (backend.FastDecoderLinearWeight, error) {
	if w == nil {
		return backend.FastDecoderLinearWeight{}, fmt.Errorf("nil linear weight")
	}
	return backend.FastDecoderLinearWeight{
		Rows:      w.Rows,
		Cols:      w.Cols,
		Format:    string(w.Format),
		GroupSize: w.GroupSize,
		F32:       w.F32,
		Q8:        w.Q8,
		Q4:        w.Q4,
		Scales:    w.Scales,
	}, nil
}

// EnableCUDA uploads the decoder weights to the GPU and enables CUDA execution
// for ForwardLastHidden, Prefill, DecodeStep, and Generate.
func (m *DecoderModel) EnableCUDA() error {
	if m == nil {
		return fmt.Errorf("nil decoder model")
	}
	m.cudaMu.Lock()
	defer m.cudaMu.Unlock()
	if m.cuda != nil {
		return nil
	}

	embedW, err := toBackendLinearWeight(m.EmbedTokens)
	if err != nil {
		return fmt.Errorf("embed_tokens: %w", err)
	}
	var lmHeadW backend.FastDecoderLinearWeight
	tied := m.Config.TieWordEmbeddings || m.LMHead == nil || m.LMHead == m.EmbedTokens
	if !tied {
		lmHeadW, err = toBackendLinearWeight(m.LMHead)
		if err != nil {
			return fmt.Errorf("lm_head: %w", err)
		}
	}

	layersW := make([]backend.FastDecoderLayerWeights, len(m.Layers))
	for i, l := range m.Layers {
		wq, err := toBackendLinearWeight(l.QProj)
		if err != nil {
			return fmt.Errorf("layer %d q_proj: %w", i, err)
		}
		wk, err := toBackendLinearWeight(l.KProj)
		if err != nil {
			return fmt.Errorf("layer %d k_proj: %w", i, err)
		}
		wv, err := toBackendLinearWeight(l.VProj)
		if err != nil {
			return fmt.Errorf("layer %d v_proj: %w", i, err)
		}
		wo, err := toBackendLinearWeight(l.OProj)
		if err != nil {
			return fmt.Errorf("layer %d o_proj: %w", i, err)
		}
		wGate, err := toBackendLinearWeight(l.GateProj)
		if err != nil {
			return fmt.Errorf("layer %d gate_proj: %w", i, err)
		}
		wUp, err := toBackendLinearWeight(l.UpProj)
		if err != nil {
			return fmt.Errorf("layer %d up_proj: %w", i, err)
		}
		wDown, err := toBackendLinearWeight(l.DownProj)
		if err != nil {
			return fmt.Errorf("layer %d down_proj: %w", i, err)
		}
		layersW[i] = backend.FastDecoderLayerWeights{
			InputLayernorm:         l.InputLayernorm,
			QProj:                  wq,
			QBias:                  l.QBias,
			KProj:                  wk,
			KBias:                  l.KBias,
			VProj:                  wv,
			VBias:                  l.VBias,
			OProj:                  wo,
			OBias:                  l.OBias,
			QNorm:                  l.QNorm,
			KNorm:                  l.KNorm,
			PostAttentionLayernorm: l.PostAttentionLayernorm,
			GateProj:               wGate,
			UpProj:                 wUp,
			DownProj:               wDown,
		}
	}

	eng, err := backend.NewFastDecoderCUDA(backend.FastDecoderConfig{
		VocabSize:             m.Config.VocabSize,
		HiddenSize:            m.Config.HiddenSize,
		IntermediateSize:      m.Config.IntermediateSize,
		NumHiddenLayers:       m.Config.NumHiddenLayers,
		NumAttentionHeads:     m.Config.NumAttentionHeads,
		NumKeyValueHeads:      m.Config.NumKeyValueHeads,
		HeadDim:               m.Config.HeadDim,
		MaxPositionEmbeddings: m.Config.MaxPositionEmbeddings,
		RMSNormEps:            float32(m.Config.RMSNormEps),
		RopeTheta:             m.Config.RopeTheta,
		TieWordEmbeddings:     tied,
		LoopStart:             m.Config.LoopStart,
		LoopEnd:               m.Config.LoopEnd,
		LoopPasses:            m.Config.LoopPasses,
		SlidingWindowSize:     m.Config.SlidingWindowSize,
		GlobalLayerStride:     m.Config.GlobalLayerStride,
		FinalLogitSoftcap:     m.Config.FinalLogitSoftcap,
	}, embedW, layersW, m.Norm, lmHeadW)
	if err != nil {
		return err
	}
	var loraBridge cudaQuantizedLoRABridge
	if probeKV, probeErr := eng.NewKVCache(1); probeErr == nil && probeKV != nil {
		loraBridge, _ = probeKV.(cudaQuantizedLoRABridge)
		probeKV.Close()
	}

	st := &cudaDecoderState{
		engine:     eng,
		loraBridge: loraBridge,
	}
	m.loraMu.RLock()
	loras := cloneDecoderLoRAAdapters(m.activeLoRAs)
	m.loraMu.RUnlock()
	if len(loras) > 0 {
		if err := syncLoRAOnState(st, m.Config.NumHiddenLayers, loras); err != nil {
			eng.Close()
			return err
		}
	}
	m.cuda = st
	return nil
}

// TryEnableCUDA attempts to enable CUDA execution and reports whether it succeeded.
func (m *DecoderModel) TryEnableCUDA() bool {
	return m.EnableCUDA() == nil
}

// Close releases any GPU resources held by this DecoderModel.
func (m *DecoderModel) Close() {
	if m == nil {
		return
	}
	m.cudaMu.Lock()
	st := m.cuda
	m.cuda = nil
	m.cudaMu.Unlock()
	if st != nil && st.engine != nil {
		st.engine.Close()
	}
}

// BackendName returns "cuda" when CUDA acceleration is active, otherwise "cpu".
func (m *DecoderModel) BackendName() string {
	if m == nil {
		return "cpu"
	}
	m.cudaMu.RLock()
	active := m.cuda != nil && m.cuda.engine != nil
	m.cudaMu.RUnlock()
	if active {
		return "cuda"
	}
	return "cpu"
}

// WeightVRAMBytes returns the GPU VRAM bytes allocated for decoder weights when
// CUDA is active, or 0 otherwise.
func (m *DecoderModel) WeightVRAMBytes() uint64 {
	if m == nil {
		return 0
	}
	m.cudaMu.RLock()
	defer m.cudaMu.RUnlock()
	if m.cuda != nil && m.cuda.engine != nil {
		return m.cuda.engine.WeightVRAMBytes()
	}
	return 0
}

// LoRAVRAMBytes returns the GPU VRAM bytes allocated for active LoRA adapters
// when CUDA is active, or 0 otherwise.
func (m *DecoderModel) LoRAVRAMBytes() uint64 {
	if m == nil {
		return 0
	}
	m.cudaMu.RLock()
	defer m.cudaMu.RUnlock()
	if m.cuda != nil && m.cuda.engine != nil {
		return m.cuda.engine.LoRAVRAMBytes()
	}
	return 0
}

func toBackendLoRAAdapters(adapters []DecoderLoRAAdapter) []backend.FastDecoderLoRAAdapter {
	if len(adapters) == 0 {
		return nil
	}
	totalLayers := 0
	totalMats := 0
	countMat := func(m *DecoderLoRAMatrix) {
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
	matSlab := make([]backend.FastDecoderLoRAMatrix, totalMats)
	layerSlab := make([]backend.FastDecoderLoRALayer, totalLayers)
	matIdx := 0
	convMat := func(mat *DecoderLoRAMatrix) *backend.FastDecoderLoRAMatrix {
		if mat == nil {
			return nil
		}
		dst := &matSlab[matIdx]
		matIdx++
		*dst = backend.FastDecoderLoRAMatrix{
			Rank:   mat.Rank,
			InDim:  mat.InDim,
			OutDim: mat.OutDim,
			A:      mat.A,
			B:      mat.B,
		}
		return dst
	}

	out := make([]backend.FastDecoderLoRAAdapter, len(adapters))
	layerOff := 0
	for i, ad := range adapters {
		nL := len(ad.Layers)
		layers := layerSlab[layerOff : layerOff+nL : layerOff+nL]
		layerOff += nL
		for j, lay := range ad.Layers {
			layers[j] = backend.FastDecoderLoRALayer{
				QProj:    convMat(lay.QProj),
				KProj:    convMat(lay.KProj),
				VProj:    convMat(lay.VProj),
				OProj:    convMat(lay.OProj),
				GateProj: convMat(lay.GateProj),
				UpProj:   convMat(lay.UpProj),
				DownProj: convMat(lay.DownProj),
			}
		}
		out[i] = backend.FastDecoderLoRAAdapter{
			ID:     ad.ID,
			Scale:  ad.Scale,
			Layers: layers,
		}
	}
	return out
}

func hasQuantizedLoRAMatrix(adapters []DecoderLoRAAdapter) bool {
	for i := range adapters {
		for j := range adapters[i].Layers {
			lay := &adapters[i].Layers[j]
			for _, mat := range []*DecoderLoRAMatrix{
				lay.QProj, lay.KProj, lay.VProj, lay.OProj,
				lay.GateProj, lay.UpProj, lay.DownProj,
			} {
				if mat != nil && mat.Format == WeightFormatQ4 {
					return true
				}
			}
		}
	}
	return false
}

func syncLoRAOnState(st *cudaDecoderState, numLayers int, adapters []DecoderLoRAAdapter) error {
	if st == nil || st.engine == nil {
		return nil
	}
	if !hasQuantizedLoRAMatrix(adapters) {
		return st.engine.SetLoRA(toBackendLoRAAdapters(adapters))
	}
	if st.loraBridge == nil {
		return fmt.Errorf("CUDA quantized LoRA bridge unavailable")
	}
	nA := len(adapters)
	totalSlots := nA * numLayers * 7
	ids := make([]string, nA)
	scales := make([]float32, nA)
	ranks := make([]int, totalSlots)
	inDims := make([]int, totalSlots)
	outDims := make([]int, totalSlots)
	formats := make([]string, totalSlots)
	groupSizes := make([]int, totalSlots)
	aF32 := make([][]float32, totalSlots)
	aQ4 := make([][]byte, totalSlots)
	aScales := make([][]float32, totalSlots)
	bF32 := make([][]float32, totalSlots)
	bQ4 := make([][]byte, totalSlots)
	bScales := make([][]float32, totalSlots)

	for ai, ad := range adapters {
		ids[ai] = ad.ID
		scales[ai] = ad.Scale
		for li := 0; li < len(ad.Layers) && li < numLayers; li++ {
			lay := &ad.Layers[li]
			projs := [7]*DecoderLoRAMatrix{
				lay.QProj, lay.KProj, lay.VProj, lay.OProj,
				lay.GateProj, lay.UpProj, lay.DownProj,
			}
			base := (ai*numLayers + li) * 7
			for pi, mat := range projs {
				if mat == nil {
					continue
				}
				slot := base + pi
				ranks[slot] = mat.Rank
				inDims[slot] = mat.InDim
				outDims[slot] = mat.OutDim
				formats[slot] = string(mat.Format)
				groupSizes[slot] = mat.GroupSize
				aF32[slot] = mat.A
				aQ4[slot] = mat.AQ4
				aScales[slot] = mat.AScales
				bF32[slot] = mat.B
				bQ4[slot] = mat.BQ4
				bScales[slot] = mat.BScales
			}
		}
	}
	return st.loraBridge.SetParentLoRAQuantized(
		ids, scales, numLayers,
		ranks, inDims, outDims, formats, groupSizes,
		aF32, aQ4, aScales, bF32, bQ4, bScales,
	)
}

func (m *DecoderModel) syncLoRACUDALocked(adapters []DecoderLoRAAdapter) error {
	if m.cuda != nil && m.cuda.engine != nil {
		return syncLoRAOnState(m.cuda, m.Config.NumHiddenLayers, adapters)
	}
	return nil
}

func (m *DecoderModel) clearLoRACUDALocked() {
	if m.cuda != nil && m.cuda.engine != nil {
		m.cuda.engine.ClearLoRA()
	}
}

func (m *DecoderModel) shouldUseCUDA(override *bool, cache *DecoderKVCache) bool {
	if m == nil {
		return false
	}
	if cache != nil && cache.Mode() != KVCacheModeDense && cache.Mode() != KVCacheModeTurboQuant {
		return false
	}
	if override != nil && !*override {
		return false
	}
	m.cudaMu.RLock()
	active := m.cuda != nil && m.cuda.engine != nil
	m.cudaMu.RUnlock()
	return active
}

func (m *DecoderModel) ensureCUDAKVCache(eng backend.FastDecoderCUDA, cache *DecoderKVCache) (backend.FastDecoderKVCache, error) {
	if cache.cudaKV != nil && cache.cudaKV.cache != nil {
		return cache.cudaKV.cache, nil
	}
	maxSeq := cache.maxSeqLen
	if maxSeq <= 0 {
		maxSeq = m.Config.MaxPositionEmbeddings
	}
	gpuKV, err := eng.NewKVCache(maxSeq)
	if err != nil {
		return nil, err
	}
	if cache.Mode() == KVCacheModeTurboQuant {
		tqKV, ok := gpuKV.(cudaTurboQuantKVCache)
		if !ok {
			gpuKV.Close()
			return nil, fmt.Errorf("CUDA backend does not support TurboQuant KV cache")
		}
		if err := tqKV.EnableTurboQuant(cache.tqBits, cache.seed, cache.layerWindows); err != nil {
			gpuKV.Close()
			return nil, err
		}
		kvDim := cache.numKVHeads * cache.headDim
		for l := 0; l < cache.numLayers; l++ {
			seqLen := cache.seqLens[l]
			if seqLen <= 0 {
				continue
			}
			keysHost := make([]float32, seqLen*kvDim)
			valsHost := make([]float32, seqLen*kvDim)
			tmpV := make([]float32, cache.headDim)
			if len(cache.tqRings) > l && cache.tqRings[l] != nil {
				for h := 0; h < cache.numKVHeads; h++ {
					ring := cache.tqRings[l][h]
					start := max(0, seqLen-ring.window)
					for t := start; t < seqLen; t++ {
						slot := t % ring.window
						qx := ring.keys[slot]
						if qx.Norm == 0 && len(qx.MSE) > 0 {
							qx.Norm = 1
						}
						kDeq := ring.keyQ.Dequantize(qx)
						copy(keysHost[t*kvDim+h*cache.headDim:], kDeq)
						ring.valQ.DequantizeTo(tmpV, ring.vals[slot])
						vn := ring.valNorms[slot]
						dstV := valsHost[t*kvDim+h*cache.headDim:]
						for d := 0; d < cache.headDim; d++ {
							dstV[d] = tmpV[d] * vn
						}
					}
				}
			} else if len(cache.tqPages) > l && cache.tqPages[l] != nil {
				keyMSEBytes, keySignBytes := turboquant.IPQuantizedSizes(cache.headDim, cache.tqBits)
				valBytes := turboquant.PackedSize(cache.headDim, cache.tqBits)
				for h := 0; h < cache.numKVHeads; h++ {
					page := cache.tqPages[l][h]
					keyQ := page.KeyQuantizer()
					valQ := page.ValueQuantizer()
					raw, mErr := page.MarshalBinary()
					if mErr != nil || len(raw) < 24 {
						continue
					}
					keyQLen := int(binary.LittleEndian.Uint32(raw[8:12]))
					valQLen := int(binary.LittleEndian.Uint32(raw[12:16]))
					n := int(binary.LittleEndian.Uint32(raw[16:20]))
					off := 24 + keyQLen + valQLen
					if n <= 0 || off+n*(keyMSEBytes+keySignBytes+8+valBytes+4) > len(raw) {
						continue
					}
					kMSE := raw[off : off+n*keyMSEBytes]
					off += n * keyMSEBytes
					kSigns := raw[off : off+n*keySignBytes]
					off += n * keySignBytes
					kRes := raw[off : off+n*4]
					off += n * 4
					kNorm := raw[off : off+n*4]
					off += n * 4
					vPack := raw[off : off+n*valBytes]
					off += n * valBytes
					vNorm := raw[off : off+n*4]
					limit := min(seqLen, n)
					for t := 0; t < limit; t++ {
						qx := turboquant.IPQuantized{
							MSE:     kMSE[t*keyMSEBytes : (t+1)*keyMSEBytes],
							Signs:   kSigns[t*keySignBytes : (t+1)*keySignBytes],
							ResNorm: math.Float32frombits(binary.LittleEndian.Uint32(kRes[t*4 : (t+1)*4])),
							Norm:    math.Float32frombits(binary.LittleEndian.Uint32(kNorm[t*4 : (t+1)*4])),
						}
						kDeq := keyQ.Dequantize(qx)
						copy(keysHost[t*kvDim+h*cache.headDim:], kDeq)
						valQ.DequantizeTo(tmpV, vPack[t*valBytes:(t+1)*valBytes])
						vn := math.Float32frombits(binary.LittleEndian.Uint32(vNorm[t*4 : (t+1)*4]))
						dstV := valsHost[t*kvDim+h*cache.headDim:]
						for d := 0; d < cache.headDim; d++ {
							dstV[d] = tmpV[d] * vn
						}
					}
				}
			}
			if err := gpuKV.UploadLayerKV(l, keysHost, valsHost, seqLen); err != nil {
				gpuKV.Close()
				return nil, err
			}
		}
		cache.cudaKV = &cudaKVCacheState{cache: gpuKV}
		return gpuKV, nil
	}
	for l := 0; l < cache.numLayers; l++ {
		if cache.seqLens[l] > 0 {
			if err := gpuKV.UploadLayerKV(l, cache.denseKeys[l], cache.denseValues[l], cache.seqLens[l]); err != nil {
				gpuKV.Close()
				return nil, err
			}
		}
	}
	cache.cudaKV = &cudaKVCacheState{cache: gpuKV}
	return gpuKV, nil
}

func (m *DecoderModel) prefillCUDA(tokens []int32, cache *DecoderKVCache) ([]float32, error) {
	m.cudaMu.RLock()
	st := m.cuda
	m.cudaMu.RUnlock()
	if st == nil || st.engine == nil {
		return m.prefillCPU(tokens, cache)
	}
	gpuKV, err := m.ensureCUDAKVCache(st.engine, cache)
	if err != nil {
		return nil, err
	}
	logits, err := st.engine.Forward(tokens, gpuKV)
	if err != nil {
		return nil, err
	}
	for l := 0; l < cache.numLayers; l++ {
		cache.seqLens[l] += len(tokens)
	}
	return logits, nil
}

func (m *DecoderModel) decodeStepCUDA(token int32, cache *DecoderKVCache) ([]float32, error) {
	return m.prefillCUDA([]int32{token}, cache)
}

func (m *DecoderModel) tryForwardLastHiddenCUDA(tokenIDs []int) ([]float32, bool, error) {
	m.cudaMu.RLock()
	defer m.cudaMu.RUnlock()
	if m.cuda == nil {
		return nil, false, nil
	}
	forwarder, ok := m.cuda.engine.(cudaDecoderHiddenForwarder)
	if !ok {
		return nil, false, nil
	}

	cache, err := m.cuda.engine.NewKVCache(len(tokenIDs))
	if err != nil {
		return nil, true, err
	}
	defer cache.Close()
	tokens := make([]int32, len(tokenIDs))
	for i, id := range tokenIDs {
		tokens[i] = int32(id)
	}
	hidden, err := forwarder.ForwardLastHidden(tokens, cache)
	return hidden, true, err
}

func (c *DecoderKVCache) resetCUDA() {
	if c != nil && c.cudaKV != nil && c.cudaKV.cache != nil {
		c.cudaKV.cache.Reset()
	}
}

func (c *DecoderKVCache) closeCUDA() {
	if c != nil && c.cudaKV != nil && c.cudaKV.cache != nil {
		c.cudaKV.cache.Close()
		c.cudaKV = nil
	}
}

func (c *DecoderKVCache) cudaStorageBytes() uint64 {
	if c != nil && c.cudaKV != nil && c.cudaKV.cache != nil {
		return c.cudaKV.cache.StorageBytes()
	}
	return 0
}
