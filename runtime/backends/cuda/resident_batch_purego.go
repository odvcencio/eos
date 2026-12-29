//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"errors"
	"fmt"
	"math"
	"time"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

type residentBatchGraphMode int

const (
	batchModeGreedy residentBatchGraphMode = iota
	batchModeAdvance
	batchModeTopK
	batchModeSelected
	batchModeCount
)

type residentBatchKudaCounts struct {
	bf16, top8, q4 uint64
}

type residentBatchState struct {
	allocation        uint64
	bytes             int
	logits, partial   uint64
	topkPartial       uint64
	logitCap          int
	aliasedLogits     bool
	controlOff        int
	posOff            int
	deltaConvOff      int
	deltaRecurOff     int
	kvKeysOff         int
	kvValuesOff       int
	idxKeysOff        int
	idxSumOff         int
	pleHistOff        int
	loraTablesOff     int
	inputOff          int
	rotaryOff         int
	pleEmbOff         int
	pleEmbStride      int
	totalStagingWords int
	selectedCountsOff int
	selectedIDsOff    int
	selectedStagingW  int
	selectedValsOff   int
	topkOutOff        int
	loraMidOff        int
	hostStaging       []uint32
	normalize         int32
	kvFormat          backend.RecurrentMoEKVFormat
	fp16KV            bool
	fp16Delta         bool
	idxScoresAddr     uint64
	isDelta           []bool
	graphs            [2][batchModeCount][residentBatchMaxTokens + 1]uintptr
	graphCounts       [2][batchModeCount][residentBatchMaxTokens + 1]residentBatchKudaCounts
}

// MaxResidentBatch reports the maximum concurrent decode batch size supported
// by this resident CUDA workspace.
func (m *ResidentExperts) MaxResidentBatch() int {
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	return max(1, m.residentBatchLimitLocked())
}

// A zero limit means even a singleton must use the serial decoder.
func (m *ResidentExperts) residentBatchLimitLocked() int {
	if m.r.lib == 0 || (m.paged == nil && !m.supportsBatchGraphsLocked()) || m.prefill == nil || m.residual == nil || m.delta == nil ||
		m.indexed == nil || m.shared == nil || m.prefill.router == nil || m.greedyReadout.down == 0 ||
		m.vocabWeights == 0 || m.indexed.shape.heads < 1 || m.indexed.shape.width != 256 {
		return 0
	}
	s := m.indexed.shape
	perSeqWords := s.heads * indexedAttentionDecodeSplits * (s.width + 2)
	maxByScratch := m.indexed.intermediateWords / perSeqWords
	limit := min(residentBatchMaxTokens, m.prefill.tokens, maxByScratch)
	if m.paged != nil {
		if m.paged.device == nil || !backend.Q4MatVecQuantizesInput(s.output(), backend.RoutedQ4GroupSize) {
			return 0
		}
		limit = min(limit, m.paged.device.maxTokens, m.indexed.tokens, m.delta.tokens, m.residual.tokens)
		if m.mappedGroupPager(limit) == nil {
			return 0
		}
	}
	return limit
}

// SupportsCompactReadout reports whether on-GPU SkipReadout, Top-64 + online-softmax
// metrics, and SelectedLogits gather kernels are loaded and ready.
func (m *ResidentExperts) SupportsCompactReadout() bool {
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.lib != 0 && m.vocabTopKPartial != 0 && m.vocabTopKFinal != 0 && m.vocabGatherSelected != 0
}

func (m *ResidentExperts) ensureBatchState(first *deltaNetDecodeSession) (*residentBatchState, error) {
	if m.batch != nil {
		st := m.batch
		var curScores uint64
		if m.indexed != nil {
			curScores = m.indexed.idxScores
		}
		if st.kvFormat != first.indexed.kvFormat || st.fp16KV != first.indexed.fp16KV ||
			st.fp16Delta != first.fp16Delta || st.idxScoresAddr != curScores {
			r := m.r
			for lora := range st.graphs {
				for mode := range st.graphs[lora] {
					for b := range st.graphs[lora][mode] {
						if st.graphs[lora][mode][b] != 0 {
							if err := r.decodeGraphs.release(st.graphs[lora][mode][b]); err != nil {
								return nil, err
							}
							st.graphs[lora][mode][b] = 0
						}
					}
				}
			}
			st.kvFormat = first.indexed.kvFormat
			st.fp16KV = first.indexed.fp16KV
			st.fp16Delta = first.fp16Delta
			st.idxScoresAddr = curScores
		}
		return st, nil
	}
	if m.prefillStack == nil || m.routedDecode == nil {
		return nil, fmt.Errorf("CUDA resident batch decode requires initialized prefill and routed decode workspaces")
	}
	r, q := m.r, m.routedDecode
	const maxB = residentBatchMaxTokens
	layers := len(m.banks)
	pleCount := len(q.pleLayers)

	controlOff := 0
	posOff := align4Words(2 + 2*maxB)
	deltaConvOff := posOff + align4Words(maxB)
	deltaRecurOff := deltaConvOff + layers*2*maxB
	kvKeysOff := deltaRecurOff + layers*2*maxB
	kvValuesOff := kvKeysOff + layers*2*maxB
	idxKeysOff := kvValuesOff + layers*2*maxB
	idxSumOff := idxKeysOff + layers*2*maxB
	pleHistOff := idxSumOff + layers*2*maxB
	loraTablesOff := align4Words(pleHistOff + pleCount*2*maxB)
	inputOff := align4Words(loraTablesOff + 2*maxB)
	rotaryOff := inputOff + align4Words(maxB*r.hidden)
	pleEmbOff := rotaryOff + align4Words(maxB*q.rotaryWords)
	pleEmbStride := 0
	if pleCount > 0 && m.ple != nil {
		pleEmbStride = align4Words(maxB * m.ple.shape.embedding)
	}
	totalStagingWords := pleEmbOff + pleCount*pleEmbStride
	selectedCountsOff := align4Words(totalStagingWords)
	selectedIDsOff := selectedCountsOff + align4Words(maxB)
	selectedStagingW := selectedIDsOff + align4Words(maxB*backend.RecurrentMoEBatchMaxSelectedLogits)
	selectedValsOff := selectedStagingW
	topkOutOff := selectedValsOff + align4Words(maxB*backend.RecurrentMoEBatchMaxSelectedLogits)
	loraMidOff := topkOutOff + align4Words(maxB*residentVocabTopKWords)
	topkPartialOff := loraMidOff + align4Words(maxB*backend.RecurrentMoELoRAMaxRank)

	perTokLogitWords := m.vocabRows + 128*3
	logitCap := maxB
	aliasedLogits := false
	if m.prefill != nil && perTokLogitWords <= m.prefill.scratchWords {
		aliasedLogits = true
		logitCap = min(maxB, m.prefill.scratchWords/perTokLogitWords)
	}
	logitWords := logitCap * m.vocabRows
	partialWords := 128 * 3 * logitCap
	topkPartialWords := logitCap * residentVocabTopKBlocks * residentVocabTopKWords

	allocWords := topkPartialOff + align4Words(topkPartialWords)
	if !aliasedLogits {
		allocWords = align4Words(allocWords) + logitWords + partialWords
	}
	bytes := 4 * allocWords
	var allocation uint64
	if err := routedCUDAError("allocate RecurrentMoE resident batch workspace", r.d.alloc(&allocation, uintptr(bytes))); err != nil {
		return nil, err
	}
	st := &residentBatchState{
		allocation:        allocation,
		bytes:             bytes,
		topkPartial:       allocation + uint64(4*topkPartialOff),
		logitCap:          logitCap,
		aliasedLogits:     aliasedLogits,
		controlOff:        controlOff,
		posOff:            posOff,
		deltaConvOff:      deltaConvOff,
		deltaRecurOff:     deltaRecurOff,
		kvKeysOff:         kvKeysOff,
		kvValuesOff:       kvValuesOff,
		idxKeysOff:        idxKeysOff,
		idxSumOff:         idxSumOff,
		pleHistOff:        pleHistOff,
		loraTablesOff:     loraTablesOff,
		inputOff:          inputOff,
		rotaryOff:         rotaryOff,
		pleEmbOff:         pleEmbOff,
		pleEmbStride:      pleEmbStride,
		totalStagingWords: totalStagingWords,
		selectedCountsOff: selectedCountsOff,
		selectedIDsOff:    selectedIDsOff,
		selectedStagingW:  selectedStagingW,
		selectedValsOff:   selectedValsOff,
		topkOutOff:        topkOutOff,
		loraMidOff:        loraMidOff,
		hostStaging:       make([]uint32, selectedStagingW),
		normalize:         first.routed.normalize,
		kvFormat:          first.indexed.kvFormat,
		fp16KV:            first.indexed.fp16KV,
		fp16Delta:         first.fp16Delta,
		idxScoresAddr:     m.indexed.idxScores,
		isDelta:           make([]bool, layers),
	}
	for layer := range layers {
		st.isDelta[layer] = first.state[layer] != 0
	}
	if aliasedLogits {
		st.logits = m.prefill.partial
		st.partial = st.logits + uint64(4*logitWords)
	} else {
		st.logits = allocation + uint64(4*align4Words(topkPartialOff+align4Words(topkPartialWords)))
		st.partial = st.logits + uint64(4*logitWords)
	}
	r.allocations = append(r.allocations, allocation)
	r.stats.TotalDeviceBufferBytes += uint64(bytes)
	m.batch = st
	return st, nil
}

func (m *ResidentExperts) closeBatch() error {
	st := m.batch
	if st == nil {
		return nil
	}
	r := m.r
	var err error
	if r.lib != 0 && r.decodeGraphs != nil {
		err = r.withContext(func() error {
			var relErr error
			for lora := range st.graphs {
				for mode := range st.graphs[lora] {
					for b := range st.graphs[lora][mode] {
						if st.graphs[lora][mode][b] != 0 {
							if e := r.decodeGraphs.release(st.graphs[lora][mode][b]); e != nil {
								relErr = errors.Join(relErr, e)
							} else {
								st.graphs[lora][mode][b] = 0
							}
						}
					}
				}
			}
			return relErr
		})
	}
	m.batch = nil
	return err
}

func (st *residentBatchState) putPtr(wordOff int, addr uint64) {
	st.hostStaging[wordOff] = uint32(addr)
	st.hostStaging[wordOff+1] = uint32(addr >> 32)
}

func (st *residentBatchState) putFloats(wordOff int, vals []float32) {
	if len(vals) == 0 {
		return
	}
	dst := unsafe.Slice((*float32)(unsafe.Pointer(&st.hostStaging[wordOff])), len(vals))
	copy(dst, vals)
}

func (m *ResidentExperts) enqueueBatchGraph(st *residentBatchState, batch int, mode residentBatchGraphMode, loraActive bool) error {
	r, f, q, mix := m.r, m.prefillStack, m.routedDecode, m.residual
	const maxB = residentBatchMaxTokens
	statusAddr := st.allocation + uint64(4*st.controlOff)
	choicesAddr := statusAddr + 8
	posAddr := st.allocation + uint64(4*st.posOff)
	inputAddr := st.allocation + uint64(4*st.inputOff)
	rotaryAddr := st.allocation + uint64(4*st.rotaryOff)
	selCountsAddr := st.allocation + uint64(4*st.selectedCountsOff)
	selIDsAddr := st.allocation + uint64(4*st.selectedIDsOff)
	selValsAddr := st.allocation + uint64(4*st.selectedValsOff)
	topkOutAddr := st.allocation + uint64(4*st.topkOutOff)
	loraTablesAddr := st.allocation + uint64(4*st.loraTablesOff)
	loraMidAddr := st.allocation + uint64(4*st.loraMidOff)

	deltaConvAddr := func(layer int) uint64 {
		return st.allocation + uint64(4*(st.deltaConvOff+layer*2*maxB))
	}
	deltaRecurAddr := func(layer int) uint64 {
		return st.allocation + uint64(4*(st.deltaRecurOff+layer*2*maxB))
	}
	kvKeysAddr := func(layer int) uint64 {
		return st.allocation + uint64(4*(st.kvKeysOff+layer*2*maxB))
	}
	kvValuesAddr := func(layer int) uint64 {
		return st.allocation + uint64(4*(st.kvValuesOff+layer*2*maxB))
	}
	idxKeysAddr := func(layer int) uint64 {
		if !m.indexed.sparseIndexer {
			return 0
		}
		return st.allocation + uint64(4*(st.idxKeysOff+layer*2*maxB))
	}
	idxSumAddr := func(layer int) uint64 {
		if !m.indexed.sparseIndexer {
			return 0
		}
		return st.allocation + uint64(4*(st.idxSumOff+layer*2*maxB))
	}
	pleHistAddr := func(ple int) uint64 {
		return st.allocation + uint64(4*(st.pleHistOff+ple*2*maxB))
	}
	pleEmbAddr := func(ple int) uint64 {
		return st.allocation + uint64(4*(st.pleEmbOff+ple*st.pleEmbStride))
	}

	const seedThreads = 128
	hidden, width := int32(r.hidden), int32(q.streamWords)
	if err := r.gpuLaunch(f.seed, (int(width)+seedThreads-1)/seedThreads, batch, seedThreads,
		unsafe.Pointer(&inputAddr), unsafe.Pointer(&f.streams), unsafe.Pointer(&hidden), unsafe.Pointer(&width)); err != nil {
		return err
	}

	if batch == 1 {
		ple := 0
		var pendingUpdate uint64
		for layer := range m.banks {
			if ple < len(q.pleLayers) && q.pleLayers[ple] == layer {
				if pendingUpdate != 0 {
					if err := mix.injectDecode(r, f.streams, pendingUpdate, mix.injection); err != nil {
						return err
					}
					pendingUpdate = 0
				}
				if err := m.enqueueBatchPLE(layer, 1, pleEmbAddr(ple), pleHistAddr(ple)); err != nil {
					return err
				}
				ple++
			}
			if pendingUpdate != 0 {
				if err := mix.forwardDecodeAfterInject(r, mix.layers[layer][0], f.streams, pendingUpdate, mix.injection, mix.mixed, mix.injection); err != nil {
					return err
				}
				pendingUpdate = 0
			} else {
				if err := mix.forwardDecode(r, mix.layers[layer][0], f.streams, mix.mixed, mix.injection); err != nil {
					return err
				}
			}
			var update uint64
			if st.isDelta[layer] {
				if err := m.delta.forwardBatchWithPrecision(r, m.delta.layers[layer], 1, mix.mixed, deltaConvAddr(layer), deltaRecurAddr(layer), st.fp16Delta); err != nil {
					return err
				}
				if loraActive {
					if err := m.enqueueBatchLoRAQ8(m.delta.quantized, m.delta.inputScales, m.delta.output, loraTablesAddr, loraMidAddr,
						layer*backend.RecurrentMoELoRATargetCount+backend.RecurrentMoELoRATargetAttnOut, m.delta.shape.valueColumns(), m.delta.shape.hidden, 1); err != nil {
						return err
					}
				}
				update = m.delta.output
			} else {
				if err := m.indexed.forwardBatchWithFormat(r, m.indexed.layers[layer], mix.mixed, rotaryAddr,
					kvKeysAddr(layer), kvValuesAddr(layer), idxKeysAddr(layer), idxSumAddr(layer), posAddr, m.indexed.shape.maxVisible, 1, st.kvFormat); err != nil {
					return err
				}
				if loraActive {
					if err := m.enqueueBatchLoRAQ8(m.indexed.quantized, m.indexed.inputScales, m.indexed.output, loraTablesAddr, loraMidAddr,
						layer*backend.RecurrentMoELoRATargetCount+backend.RecurrentMoELoRATargetAttnOut, m.indexed.shape.output(), m.indexed.shape.hidden, 1); err != nil {
						return err
					}
				}
				update = m.indexed.output
			}
			if err := mix.forwardDecodeAfterInject(r, mix.layers[layer][1], f.streams, update, mix.injection, mix.mixed, mix.injection); err != nil {
				return err
			}
			if m.paged != nil {
				if err := m.enqueueBatchRoutes(layer, 1, st.normalize, mix.mixed, statusAddr); err != nil {
					return err
				}
				if err := m.enqueueDeviceQ4Block(layer, 1, mix.mixed, f.ids, true); err != nil {
					return err
				}
				if loraActive {
					if err := m.enqueueBatchLoRAF32(m.shared.act, m.shared.weight, m.prefill.out, loraTablesAddr, loraMidAddr,
						layer*backend.RecurrentMoELoRATargetCount+backend.RecurrentMoELoRATargetSharedDown, m.shared.width, r.hidden, 1); err != nil {
						return err
					}
				}
				pendingUpdate = m.prefill.out
				continue
			}
			forked := r.decodeGraphs.canFork(r) && m.shared.canFork(layer, 1)
			if forked {
				if err := r.decodeGraphs.fork(r, func() error {
					if err := m.shared.forwardStore(r, layer, 1, mix.mixed); err != nil {
						return err
					}
					if loraActive {
						return m.enqueueBatchLoRAF32(m.shared.act, m.shared.weight, m.shared.out, loraTablesAddr, loraMidAddr,
							layer*backend.RecurrentMoELoRATargetCount+backend.RecurrentMoELoRATargetSharedDown, m.shared.width, r.hidden, 1)
					}
					return nil
				}); err != nil {
					return err
				}
			}
			router := m.prefill.router
			if err := router.enqueue(r, layer, 1, m.numExperts, mix.mixed); err != nil {
				return err
			}
			if err := m.enqueueRouteSelection(layer, 1, st.normalize, router.output, r.coef, m.ids, statusAddr); err != nil {
				return err
			}
			if err := m.enqueueRouted(layer, mix.mixed, r.topK); err != nil {
				return err
			}
			if forked {
				if err := r.decodeGraphs.join(); err != nil {
					return err
				}
				if err := r.reduceExpertsWithBias(r.topK, m.shared.out); err != nil {
					return err
				}
			} else {
				if err := r.reduceExperts(r.topK); err != nil {
					return err
				}
				if err := m.shared.forward(r, layer, 1, mix.mixed, r.out); err != nil {
					return err
				}
				if loraActive {
					if err := m.enqueueBatchLoRAF32(m.shared.act, m.shared.weight, r.out, loraTablesAddr, loraMidAddr,
						layer*backend.RecurrentMoELoRATargetCount+backend.RecurrentMoELoRATargetSharedDown, m.shared.width, r.hidden, 1); err != nil {
						return err
					}
				}
			}
			pendingUpdate = r.out
		}
		if mode == batchModeAdvance {
			return nil
		}
		if err := mix.forwardDecodeAfterInject(r, m.greedyReadout, f.streams, pendingUpdate, mix.injection, mix.mixed, 0); err != nil {
			return err
		}
		quantized, err := m.delta.quantizeInput(r, mix.mixed, r.hidden, 1)
		if err != nil {
			return err
		}
		if err := m.delta.project(r, m.vocabWeights, mix.mixed, st.logits, m.vocabRows, r.hidden, 1, quantized); err != nil {
			return err
		}
		switch mode {
		case batchModeTopK:
			return m.enqueueVocabTopK(st.logits, st.topkPartial, topkOutAddr, choicesAddr, 1)
		case batchModeSelected:
			if err := m.enqueueVocabGatherSelected(st.logits, selIDsAddr, selCountsAddr, selValsAddr, 1, 0); err != nil {
				return err
			}
			return m.enqueueVocabTopK(st.logits, st.topkPartial, topkOutAddr, choicesAddr, 1)
		default:
			return m.enqueueVocabChoices(st.logits, st.partial, choicesAddr, 1)
		}
	}

	ple := 0
	var pendingUpdate uint64
	deferLast := mix.hasShortKernels(batch)
	for layer := range m.banks {
		if ple < len(q.pleLayers) && q.pleLayers[ple] == layer {
			if pendingUpdate != 0 {
				if err := mix.injectBlock(r, f.streams, pendingUpdate, mix.injection, batch); err != nil {
					return err
				}
				pendingUpdate = 0
			}
			if err := m.enqueueBatchPLE(layer, batch, pleEmbAddr(ple), pleHistAddr(ple)); err != nil {
				return err
			}
			ple++
		}
		if pendingUpdate != 0 {
			if err := mix.injectBeforeMix(r, mix.layers[layer][0], f.streams, pendingUpdate, batch); err != nil {
				return err
			}
			pendingUpdate = 0
		} else {
			if err := mix.forward(r, mix.layers[layer][0], batch, f.streams); err != nil {
				return err
			}
		}
		var update uint64
		if st.isDelta[layer] {
			if err := m.delta.forwardBatchWithPrecision(r, m.delta.layers[layer], batch, mix.mixed, deltaConvAddr(layer), deltaRecurAddr(layer), st.fp16Delta); err != nil {
				return err
			}
			if loraActive {
				if err := m.enqueueBatchLoRAQ8(m.delta.quantized, m.delta.inputScales, m.delta.output, loraTablesAddr, loraMidAddr,
					layer*backend.RecurrentMoELoRATargetCount+backend.RecurrentMoELoRATargetAttnOut, m.delta.shape.valueColumns(), m.delta.shape.hidden, batch); err != nil {
					return err
				}
			}
			update = m.delta.output
		} else {
			if err := m.indexed.forwardBatchWithFormat(r, m.indexed.layers[layer], mix.mixed, rotaryAddr,
				kvKeysAddr(layer), kvValuesAddr(layer), idxKeysAddr(layer), idxSumAddr(layer), posAddr, m.indexed.shape.maxVisible, batch, st.kvFormat); err != nil {
				return err
			}
			if loraActive {
				if err := m.enqueueBatchLoRAQ8(m.indexed.quantized, m.indexed.inputScales, m.indexed.output, loraTablesAddr, loraMidAddr,
					layer*backend.RecurrentMoELoRATargetCount+backend.RecurrentMoELoRATargetAttnOut, m.indexed.shape.output(), m.indexed.shape.hidden, batch); err != nil {
					return err
				}
			}
			update = m.indexed.output
		}
		if err := mix.injectBeforeMix(r, mix.layers[layer][1], f.streams, update, batch); err != nil {
			return err
		}
		forked := m.paged == nil && r.decodeGraphs.canFork(r) && m.shared.canFork(layer, batch)
		if forked {
			if err := r.decodeGraphs.fork(r, func() error {
				if err := m.shared.forwardStore(r, layer, batch, mix.mixed); err != nil {
					return err
				}
				if loraActive {
					return m.enqueueBatchLoRAF32(m.shared.act, m.shared.weight, m.shared.out, loraTablesAddr, loraMidAddr,
						layer*backend.RecurrentMoELoRATargetCount+backend.RecurrentMoELoRATargetSharedDown, m.shared.width, r.hidden, batch)
				}
				return nil
			}); err != nil {
				return err
			}
		}
		if err := m.enqueueBatchRoutes(layer, batch, st.normalize, mix.mixed, statusAddr); err != nil {
			return err
		}
		if m.paged != nil {
			if err := m.enqueueDeviceQ4Block(layer, batch, mix.mixed, f.ids, false); err != nil {
				return err
			}
			if err := m.shared.forwardPagedBatch(r, layer, batch, mix.mixed, m.prefill.out); err != nil {
				return err
			}
		} else {
			routes := batch * r.topK
			tile := m.prefill.batchRouteTile(batch)
			groups := (routes + (tile-1)*min(m.numExperts, routes)) / tile
			if err := m.enqueuePrefillExpertsWithBias(layer, batch, mix.mixed, groups, f.active, !forked, forked); err != nil {
				return err
			}
		}
		if !forked && loraActive {
			if err := m.enqueueBatchLoRAF32(m.shared.act, m.shared.weight, m.prefill.out, loraTablesAddr, loraMidAddr,
				layer*backend.RecurrentMoELoRATargetCount+backend.RecurrentMoELoRATargetSharedDown, m.shared.width, r.hidden, batch); err != nil {
				return err
			}
		}
		deferInject := (layer+1 < len(m.banks) && (ple >= len(q.pleLayers) || q.pleLayers[ple] != layer+1)) ||
			(deferLast && layer+1 == len(m.banks))
		if deferInject {
			pendingUpdate = m.prefill.out
		} else {
			if err := mix.injectBlock(r, f.streams, m.prefill.out, mix.injection, batch); err != nil {
				return err
			}
			pendingUpdate = 0
		}
	}
	if mode == batchModeAdvance {
		return nil
	}
	if deferLast && pendingUpdate != 0 {
		if err := mix.injectBeforeMix(r, m.greedyReadout, f.streams, pendingUpdate, batch); err != nil {
			return err
		}
	} else {
		if pendingUpdate != 0 {
			if err := mix.injectBlock(r, f.streams, pendingUpdate, mix.injection, batch); err != nil {
				return err
			}
		}
		if err := mix.forward(r, m.greedyReadout, batch, f.streams); err != nil {
			return err
		}
	}
	for off := 0; off < batch; off += st.logitCap {
		chunk := min(st.logitCap, batch-off)
		inAddr := mix.mixed + uint64(4*off*r.hidden)
		quantized, err := m.delta.quantizeInput(r, inAddr, r.hidden, chunk)
		if err != nil {
			return err
		}
		if err := m.delta.project(r, m.vocabWeights, inAddr, st.logits, m.vocabRows, r.hidden, chunk, quantized); err != nil {
			return err
		}
		switch mode {
		case batchModeTopK:
			if err := m.enqueueVocabTopK(st.logits, st.topkPartial, topkOutAddr+uint64(4*off*residentVocabTopKWords), choicesAddr+uint64(8*off), chunk); err != nil {
				return err
			}
		case batchModeSelected:
			if err := m.enqueueVocabGatherSelected(st.logits, selIDsAddr, selCountsAddr, selValsAddr, chunk, off); err != nil {
				return err
			}
			if err := m.enqueueVocabTopK(st.logits, st.topkPartial, topkOutAddr+uint64(4*off*residentVocabTopKWords), choicesAddr+uint64(8*off), chunk); err != nil {
				return err
			}
		default:
			if err := m.enqueueVocabChoices(st.logits, st.partial, choicesAddr+uint64(8*off), chunk); err != nil {
				return err
			}
		}
	}
	return nil
}

func (m *ResidentExperts) submitBatch(st *residentBatchState, batch int, mode residentBatchGraphMode, loraIdx int) error {
	r := m.r
	g := r.decodeGraphs
	// Never capture or replay across a one-shot directory reset.
	if g == nil || (m.paged != nil && m.paged.device.populated == 0) {
		return m.enqueueBatchGraph(st, batch, mode, loraIdx == 1)
	}
	exec := &st.graphs[loraIdx][mode][batch]
	counts := &st.graphCounts[loraIdx][mode][batch]
	if *exec == 0 {
		started := time.Now()
		bf16, top8, q4 := r.stats.KudaRouterBF16Tokens, r.stats.KudaTop8Tokens, r.stats.KudaQ4BatchTokens
		handle, err := g.capture(r, func() error {
			return m.enqueueBatchGraph(st, batch, mode, loraIdx == 1)
		})
		counts.bf16 = r.stats.KudaRouterBF16Tokens - bf16
		counts.top8 = r.stats.KudaTop8Tokens - top8
		counts.q4 = r.stats.KudaQ4BatchTokens - q4
		r.stats.KudaRouterBF16Tokens, r.stats.KudaTop8Tokens, r.stats.KudaQ4BatchTokens = bf16, top8, q4
		if err != nil {
			return err
		}
		*exec = handle
		r.stats.RoutedDecodeGraphCaptures++
		r.stats.RoutedDecodeGraphCaptureNanos += uint64(time.Since(started))
	}
	if err := routedCUDAError("launch RecurrentMoE batch graph", g.launch(*exec, g.stream)); err != nil {
		return err
	}
	r.stats.KudaRouterBF16Tokens += counts.bf16
	r.stats.KudaTop8Tokens += counts.top8
	r.stats.KudaQ4BatchTokens += counts.q4
	r.stats.RoutedDecodeGraphReplays++
	return nil
}

// StepResidentBatch advances 1..MaxResidentBatch independent sequences by one
// token in a single batched forward pass.
func (m *ResidentExperts) StepResidentBatch(items []backend.RecurrentMoEBatchStepItem) ([]backend.RecurrentMoEBatchStepResult, error) {
	batch := len(items)
	if batch < 1 || batch > residentBatchMaxTokens {
		return nil, fmt.Errorf("invalid RecurrentMoE resident batch size %d (max %d)", batch, residentBatchMaxTokens)
	}
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if batch > m.residentBatchLimitLocked() || m.prefillStack == nil || m.routedDecode == nil {
		return nil, fmt.Errorf("CUDA resident batch decode is unavailable")
	}
	q := m.routedDecode
	allSkipReadout := true
	wantTopK := false
	wantSelected := false
	wantAnyFullLogits := false
	sessions := make([]*deltaNetDecodeSession, batch)
	for b, item := range items {
		s, ok := item.Session.(*deltaNetDecodeSession)
		if !ok || s == nil || s.model != m || s.failed || s.allocation == 0 || s.indexed == nil || s.routed == nil {
			return nil, fmt.Errorf("invalid RecurrentMoE resident batch session at slot %d", b)
		}
		if len(item.Input) != r.hidden || len(item.Rotary) != q.rotaryWords || len(item.Embeddings) != len(q.pleLayers) {
			return nil, fmt.Errorf("invalid RecurrentMoE resident batch input dimensions at slot %d", b)
		}
		if item.TopK < 0 || item.TopK > backend.RecurrentMoEBatchMaxTopK {
			return nil, fmt.Errorf("invalid RecurrentMoE resident batch TopK %d at slot %d (max %d)", item.TopK, b, backend.RecurrentMoEBatchMaxTopK)
		}
		if len(item.SelectedLogits) > backend.RecurrentMoEBatchMaxSelectedLogits {
			return nil, fmt.Errorf("invalid RecurrentMoE resident batch SelectedLogits count %d at slot %d (max %d)", len(item.SelectedLogits), b, backend.RecurrentMoEBatchMaxSelectedLogits)
		}
		for i, emb := range item.Embeddings {
			if len(emb) != m.ple.shape.embedding {
				return nil, fmt.Errorf("invalid RecurrentMoE resident batch PLE embedding at slot %d layer %d", b, i)
			}
		}
		if item.NeedLogits {
			wantAnyFullLogits = true
		}
		if item.TopK > 0 {
			wantTopK = true
		}
		if len(item.SelectedLogits) > 0 {
			wantSelected = true
		}
		if !item.SkipReadout || item.NeedLogits || item.TopK > 0 || len(item.SelectedLogits) > 0 {
			allSkipReadout = false
		}
		sessions[b] = s
	}

	mode := batchModeGreedy
	switch {
	case allSkipReadout:
		mode = batchModeAdvance
	case wantSelected:
		mode = batchModeSelected
	case wantTopK:
		mode = batchModeTopK
	}

	started := time.Now()
	var results []backend.RecurrentMoEBatchStepResult
	if err := r.withContext(func() (err error) {
		if err := m.flushPendingDFlashLocked(); err != nil {
			return err
		}
		maxCap := 0
		for _, s := range sessions {
			maxNeed := 0
			for _, kv := range s.indexed.layers {
				if kv.keys != 0 && kv.position+1 > maxNeed {
					maxNeed = kv.position + 1
				}
			}
			if maxNeed > m.indexed.shape.maxVisible {
				return fmt.Errorf("RecurrentMoE batch slot KV exceeds max context (%d > %d)", maxNeed, m.indexed.shape.maxVisible)
			}
			if maxNeed > s.indexed.capacity {
				newCap := min(m.indexed.shape.maxVisible, max(s.indexed.capacity*2, maxNeed))
				if err := s.growKVLocked(newCap); err != nil {
					return err
				}
			}
			if s.indexed.capacity > maxCap {
				maxCap = s.indexed.capacity
			}
		}
		if m.indexed.sparseIndexer && m.indexed.idxBlock > 0 && maxCap > 0 {
			if err := m.indexed.ensureIdxScores(r, maxCap/m.indexed.idxBlock); err != nil {
				return err
			}
		}
		st, err := m.ensureBatchState(sessions[0])
		if err != nil {
			return err
		}
		const maxB = residentBatchMaxTokens
		convBytes := uint64(4 * m.delta.shape.historySize())
		for b, s := range sessions {
			if s.routed.normalize != st.normalize {
				return fmt.Errorf("RecurrentMoE resident batch requires matching router normalization")
			}
			if s.indexed.kvFormat != st.kvFormat || s.fp16Delta != st.fp16Delta {
				return fmt.Errorf("RecurrentMoE resident batch requires matching KV/Delta state configuration")
			}
			if err := s.syncPingPongToPrimary(); err != nil {
				return err
			}
			pos := -1
			for layer := range m.banks {
				if st.isDelta[layer] {
					conv := s.state[layer]
					if conv == 0 {
						return fmt.Errorf("RecurrentMoE batch slot %d missing DeltaNet layer %d", b, layer)
					}
					st.putPtr(st.deltaConvOff+2*(layer*maxB+b), conv)
					st.putPtr(st.deltaRecurOff+2*(layer*maxB+b), conv+convBytes)
				} else {
					kv := s.indexed.layers[layer]
					if kv.keys == 0 || kv.position >= s.indexed.capacity {
						return fmt.Errorf("RecurrentMoE batch slot %d KV cache invalid or full at layer %d", b, layer)
					}
					if pos < 0 {
						pos = kv.position
					} else if kv.position != pos {
						return fmt.Errorf("RecurrentMoE batch slot %d has inconsistent KV positions", b)
					}
					st.putPtr(st.kvKeysOff+2*(layer*maxB+b), kv.keys)
					st.putPtr(st.kvValuesOff+2*(layer*maxB+b), kv.values)
					if kv.idxKeys != 0 {
						st.putPtr(st.idxKeysOff+2*(layer*maxB+b), kv.idxKeys)
						st.putPtr(st.idxSumOff+2*(layer*maxB+b), kv.idxSum)
					}
				}
			}
			if pos < 0 {
				pos = 0
			}
			st.hostStaging[st.posOff+b] = uint32(pos)
			for ple, layer := range q.pleLayers {
				st.putPtr(st.pleHistOff+2*(ple*maxB+b), s.routed.history[layer])
				st.putFloats(st.pleEmbOff+ple*st.pleEmbStride+b*m.ple.shape.embedding, items[b].Embeddings[ple])
			}
			st.putFloats(st.inputOff+b*r.hidden, items[b].Input)
			st.putFloats(st.rotaryOff+b*q.rotaryWords, items[b].Rotary)
		}
		loraIdx := 0
		for b, s := range sessions {
			if s.adapter != nil {
				loraIdx = 1
				st.putPtr(st.loraTablesOff+2*b, s.adapter.allocation)
			} else {
				st.putPtr(st.loraTablesOff+2*b, 0)
			}
		}
		if loraIdx == 1 && (m.loraDownQ8 == 0 || m.loraDownF32 == 0 || m.loraUpBF16 == 0) {
			return fmt.Errorf("RecurrentMoE LoRA kernels are not initialized")
		}
		st.hostStaging[st.controlOff] = decodeRouterOK
		st.hostStaging[st.controlOff+1] = 0
		uploadWords := st.totalStagingWords
		if mode == batchModeSelected {
			const maxSel = backend.RecurrentMoEBatchMaxSelectedLogits
			for b := range batch {
				sel := items[b].SelectedLogits
				st.hostStaging[st.selectedCountsOff+b] = uint32(len(sel))
				base := st.selectedIDsOff + b*maxSel
				for j, id := range sel {
					st.hostStaging[base+j] = uint32(id)
				}
			}
			uploadWords = st.selectedStagingW
		}

		if err := routedCUDAError("upload RecurrentMoE batch staging",
			r.d.upload(st.allocation, unsafe.Pointer(&st.hostStaging[0]), uintptr(4*uploadWords))); err != nil {
			return err
		}
		if m.paged != nil {
			pager := m.mappedGroupPager(batch)
			pager.startGroup(m, batch)
			defer func() { err = pager.finish(m, err) }()
		}
		if err := m.submitBatch(st, batch, mode, loraIdx); err != nil {
			return err
		}
		var control [2 + 2*residentBatchMaxTokens]int32
		controlWords := 2 + 2*batch
		if mode == batchModeAdvance {
			controlWords = 2
		}
		if err := routedCUDAError("download RecurrentMoE batch choices",
			r.d.download(unsafe.Pointer(&control[0]), st.allocation, uintptr(4*controlWords))); err != nil {
			return err
		}
		if control[0] != decodeRouterOK {
			bad := int(control[0])
			return fmt.Errorf("RecurrentMoE batch router layer %d produced a non-finite score for expert %d", bad/m.numExperts, bad%m.numExperts)
		}
		results = make([]backend.RecurrentMoEBatchStepResult, batch)
		if mode == batchModeAdvance {
			return nil
		}
		for b := range batch {
			tok, invalid := control[2+2*b], control[3+2*b]
			if invalid != math.MaxInt32 || tok < 0 || int(tok) >= m.vocabRows {
				return fmt.Errorf("RecurrentMoE batch slot %d vocabulary logit %d is non-finite", b, invalid)
			}
			results[b].GreedyToken = tok
		}
		if wantTopK {
			topKHost := make([]uint32, batch*residentVocabTopKWords)
			if err := routedCUDAError("download RecurrentMoE batch topk",
				r.d.download(unsafe.Pointer(&topKHost[0]), st.allocation+uint64(4*st.topkOutOff), uintptr(4*len(topKHost)))); err != nil {
				return err
			}
			for b := range batch {
				k := min(items[b].TopK, m.vocabRows)
				if k <= 0 {
					continue
				}
				base := b * residentVocabTopKWords
				ids := make([]int32, k)
				vals := make([]float32, k)
				for j := range k {
					ids[j] = int32(topKHost[base+j])
					vals[j] = math.Float32frombits(topKHost[base+64+j])
				}
				results[b].TopKIDs = ids
				results[b].TopKLogits = vals
				results[b].LogitMax = math.Float32frombits(topKHost[base+128])
				results[b].LogZ = math.Float32frombits(topKHost[base+129])
				results[b].Entropy = math.Float32frombits(topKHost[base+130])
			}
		}
		if wantSelected {
			const maxSel = backend.RecurrentMoEBatchMaxSelectedLogits
			selHost := make([]float32, batch*maxSel)
			if err := routedCUDAError("download RecurrentMoE batch selected logits",
				r.d.download(unsafe.Pointer(&selHost[0]), st.allocation+uint64(4*st.selectedValsOff), uintptr(4*len(selHost)))); err != nil {
				return err
			}
			for b := range batch {
				nSel := len(items[b].SelectedLogits)
				if nSel == 0 {
					continue
				}
				vals := make([]float32, nSel)
				copy(vals, selHost[b*maxSel:b*maxSel+nSel])
				results[b].SelectedValues = vals
			}
		}
		if !wantAnyFullLogits {
			return nil
		}
		if batch <= st.logitCap {
			for b := range batch {
				if !items[b].NeedLogits {
					continue
				}
				logits := make([]float32, m.vocabRows)
				addr := st.logits + uint64(4*b*m.vocabRows)
				if err := routedCUDAError("download RecurrentMoE batch logits",
					r.d.download(unsafe.Pointer(&logits[0]), addr, uintptr(4*m.vocabRows))); err != nil {
					return err
				}
				results[b].Logits = logits
			}
		} else {
			mix := m.residual
			// Walk chunks in reverse so the final chunk still resident in st.logits is read before overwriting st.logits.
			lastOff := ((batch - 1) / st.logitCap) * st.logitCap
			for off := lastOff; off >= 0; off -= st.logitCap {
				chunk := min(st.logitCap, batch-off)
				needChunk := false
				for b := off; b < off+chunk; b++ {
					if items[b].NeedLogits {
						needChunk = true
						break
					}
				}
				if !needChunk {
					continue
				}
				if off < lastOff {
					inAddr := mix.mixed + uint64(4*off*r.hidden)
					quantized, err := m.delta.quantizeInput(r, inAddr, r.hidden, chunk)
					if err != nil {
						return err
					}
					if err := m.delta.project(r, m.vocabWeights, inAddr, st.logits, m.vocabRows, r.hidden, chunk, quantized); err != nil {
						return err
					}
				}
				for b := off; b < off+chunk; b++ {
					if !items[b].NeedLogits {
						continue
					}
					logits := make([]float32, m.vocabRows)
					addr := st.logits + uint64(4*(b-off)*m.vocabRows)
					if err := routedCUDAError("download RecurrentMoE batch logits",
						r.d.download(unsafe.Pointer(&logits[0]), addr, uintptr(4*m.vocabRows))); err != nil {
						return err
					}
					results[b].Logits = logits
				}
			}
		}
		return nil
	}); err != nil {
		for _, s := range sessions {
			s.failed = true
		}
		return nil, err
	}

	for _, s := range sessions {
		s.advanceResidentPrefill(1)
		if s.mtp != nil {
			s.mtp.anchored = false
		}
	}
	elapsed := uint64(time.Since(started))
	layers := uint64(len(m.banks))
	n := uint64(batch)
	if m.paged != nil && batch > 1 {
		r.stats.KudaQ4BatchDecodeSteps++
		r.stats.KudaQ4BatchDecodeTokens += n
	}
	r.stats.RoutedDecodeTokens += n
	r.stats.RoutedDecodeLayers += layers * n
	r.stats.RoutedDecodeNanos += elapsed
	r.stats.RoutedDecodePLECalls += n * uint64(len(q.pleLayers))
	r.stats.ExpertBatches += layers * n
	r.stats.ExpertEvaluations += layers * n * uint64(r.topK)
	r.stats.SharedExpertTokens += layers * n
	if mode != batchModeAdvance {
		r.stats.RoutedDecodeReadoutTokens += n
		r.stats.VocabHeadEvaluations += n
		r.stats.VocabHeadGreedyEvaluations += n
	}
	return results, nil
}
