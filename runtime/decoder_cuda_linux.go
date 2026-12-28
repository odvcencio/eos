//go:build linux && cgo

package eosruntime

import (
	"encoding/binary"
	"fmt"
	"math"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

type cudaTurboQuantAllocator interface {
	NewTurboQuantKVCache(maxSeqLen, bits int, seed int64, windows []int) (backend.FastDecoderKVCache, error)
}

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

// EnableCUDA uploads the decoder weights to the GPU and enables CUDA execution
// for ForwardLastHidden, Prefill, DecodeStep, and Generate.
func (m *DecoderModel) EnableCUDA() error {
	if m == nil {
		return fmt.Errorf("nil decoder model")
	}
	m.deviceMu.Lock()
	defer m.deviceMu.Unlock()
	if m.cuda != nil {
		return nil
	}

	if m.portable != nil {
		return fmt.Errorf("close the decoder's current backend before enabling CUDA")
	}
	tied := m.Config.TieWordEmbeddings || m.LMHead == nil || m.LMHead == m.EmbedTokens
	w, err := m.deviceWeights(tied)
	if err != nil {
		return err
	}
	eng, err := backend.NewFastDecoderCUDA(w.config, w.embed, w.layers, m.Norm, w.head)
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
	if m.logitRowCount > 0 {
		if err := eng.SetLogitRowRange(m.logitRowStart, m.logitRowCount); err != nil {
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

func (m *DecoderModel) closeCUDALocked() {
	if m.cuda != nil {
		m.cuda.engine.Close()
		m.cuda = nil
	}
}

func (m *DecoderModel) cudaWeightVRAMBytesLocked() uint64 {
	if m.cuda != nil {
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
	m.deviceMu.RLock()
	defer m.deviceMu.RUnlock()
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

func (m *DecoderModel) setLogitRowRangeCUDALocked(start, count int) error {
	if m.cuda != nil && m.cuda.engine != nil {
		return m.cuda.engine.SetLogitRowRange(start, count)
	}
	return nil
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
	m.deviceMu.RLock()
	active := m.cuda != nil && m.cuda.engine != nil
	m.deviceMu.RUnlock()
	return active
}

func allocateCUDAKVCache(eng backend.FastDecoderCUDA, cache *DecoderKVCache, maxSeq int) (backend.FastDecoderKVCache, error) {
	if cache.Mode() != KVCacheModeTurboQuant {
		return eng.NewKVCache(maxSeq)
	}
	if allocator, ok := eng.(cudaTurboQuantAllocator); ok {
		return allocator.NewTurboQuantKVCache(maxSeq, cache.tqBits, cache.seed, cache.layerWindows)
	}
	// Older providers can only convert an empty dense cache in place.
	gpuKV, err := eng.NewKVCache(maxSeq)
	if err != nil {
		return nil, err
	}
	tqKV, ok := gpuKV.(cudaTurboQuantKVCache)
	if !ok {
		gpuKV.Close()
		return nil, fmt.Errorf("CUDA backend does not support TurboQuant KV cache")
	}
	if err := tqKV.EnableTurboQuant(cache.tqBits, cache.seed, cache.layerWindows); err != nil {
		gpuKV.Close()
		return nil, err
	}
	return gpuKV, nil
}

func (m *DecoderModel) ensureCUDAKVCache(eng backend.FastDecoderCUDA, cache *DecoderKVCache) (backend.FastDecoderKVCache, error) {
	if cache.cudaKV != nil && cache.cudaKV.cache != nil {
		return cache.cudaKV.cache, nil
	}
	maxSeq := cache.maxSeqLen
	if maxSeq <= 0 {
		maxSeq = m.Config.MaxPositionEmbeddings
	}
	gpuKV, err := allocateCUDAKVCache(eng, cache, maxSeq)
	if err != nil {
		return nil, err
	}
	if cache.Mode() == KVCacheModeTurboQuant {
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
	return m.prefillCUDAInto(tokens, cache, nil)
}

func (m *DecoderModel) prefillCUDAInto(tokens []int32, cache *DecoderKVCache, dst []float32) ([]float32, error) {
	m.deviceMu.RLock()
	defer m.deviceMu.RUnlock()
	st := m.cuda
	if st == nil || st.engine == nil {
		return m.prefillCPUInto(tokens, cache, dst)
	}
	gpuKV, err := m.ensureCUDAKVCache(st.engine, cache)
	if err != nil {
		return nil, err
	}
	logits, err := st.engine.ForwardInto(tokens, gpuKV, dst)
	if err != nil {
		return nil, err
	}
	for l := 0; l < cache.numLayers; l++ {
		cache.seqLens[l] += len(tokens)
	}
	return logits, nil
}

func (m *DecoderModel) tryForwardLastHiddenCUDA(tokenIDs []int) ([]float32, bool, error) {
	m.deviceMu.RLock()
	defer m.deviceMu.RUnlock()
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

func (s *cudaKVCacheState) mseKeys() bool {
	layout, ok := s.cache.(interface{ TurboQuantMSEKeys() bool })
	return ok && layout.TurboQuantMSEKeys()
}

func (s *cudaKVCacheState) prefixTokens() int {
	if layout, ok := s.cache.(interface{ TurboQuantPrefixTokens() int }); ok {
		return layout.TurboQuantPrefixTokens()
	}
	return 0
}

func (s *cudaKVCacheState) recentTokens() int {
	if layout, ok := s.cache.(interface{ TurboQuantRecentTokens() int }); ok {
		return layout.TurboQuantRecentTokens()
	}
	return 0
}

func (c *DecoderKVCache) cudaStorageBytes() uint64 {
	if c != nil && c.cudaKV != nil && c.cudaKV.cache != nil {
		return c.cudaKV.cache.StorageBytes()
	}
	return 0
}
