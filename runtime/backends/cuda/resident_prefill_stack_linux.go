//go:build linux && (amd64 || arm64)

package cuda

import (
	"fmt"
	"math"
	"time"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

type residentPrefillStack struct {
	seed, pleGate, pleConv, pleConvTree, pleHistory, pleHistoryPath uintptr
	clear, count, group, scatter        uintptr
	packShort, routeTop8Pack            uintptr
	streams, status, quantized, scales  uint64
	ids, slots, counts, offsets, active uint64
	pleInputs                           []uint64
}

func (s *deltaNetDecodeSession) StartResidentPrefill() (bool, error) {
	m := s.model
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 || s.routed == nil || s.failed {
		return false, fmt.Errorf("resident prefill requires an active routed decode session")
	}
	if m.prefillStack != nil {
		return true, nil
	}
	err := r.withContext(func() error {
		return m.loadPrefillStack()
	})
	return m.prefillStack != nil, err
}

func (m *ResidentExperts) loadPrefillStack() error {
	r, b, q := m.r, m.prefill, m.routedDecode
	f := &residentPrefillStack{pleInputs: make([]uint64, len(q.pleLayers))}
	if err := r.loadPrefillKernels(prefillKernel{"eos_qwen4_residual_seed", &f.seed},
		prefillKernel{"eos_qwen4_route_top8_pack", &f.routeTop8Pack}); err != nil {
		return err
	}
	for _, k := range []prefillKernel{{"eos_tq3_clear_route_counts", &f.clear}, {"eos_tq3_count_routes", &f.count},
		{"eos_tq3_route_groups", &f.group}, {"eos_tq3_scatter_routes", &f.scatter}, {"eos_tq3_pack_short_routes", &f.packShort}} {
		if err := routedCUDAError(k.name, r.d.function(k.ptr, r.prefillModule, k.name)); err != nil {
			return err
		}
	}
	alloc := []prefillBuffer{{&f.streams, b.tokens * q.streamWords}, {&f.status, 1},
		{&f.ids, b.tokens * r.topK}, {&f.slots, b.tokens * r.topK}, {&f.counts, m.numExperts},
		{&f.offsets, m.numExperts}, {&f.active, 1}}
	if len(f.pleInputs) != 0 {
		if err := r.loadPrefillKernels(prefillKernel{"eos_qwen4_prefill_ple_gate", &f.pleGate},
			prefillKernel{"eos_qwen4_prefill_ple_conv", &f.pleConv},
			prefillKernel{"eos_qwen4_prefill_ple_conv_tree", &f.pleConvTree},
			prefillKernel{"eos_qwen4_prefill_ple_history", &f.pleHistory},
			prefillKernel{"eos_qwen4_prefill_ple_history_path", &f.pleHistoryPath}); err != nil {
			return err
		}
		n := b.tokens * m.ple.shape.embedding
		for i := range f.pleInputs {
			alloc = append(alloc, prefillBuffer{&f.pleInputs[i], n})
		}
		alloc = append(alloc, prefillBuffer{&f.quantized, n / 4}, prefillBuffer{&f.scales, n / backend.RoutedQ4GroupSize})
	}
	// The wide Q4 projection reads quantized PLE activations in 16-byte vectors.
	bytes := 0
	for _, part := range alloc {
		bytes += 4 * part.alignedWords()
	}
	var address uint64
	const cudaOutOfMemory = 2
	code := r.d.alloc(&address, uintptr(bytes))
	if code == cudaOutOfMemory {
		return nil
	}
	if err := routedCUDAError("allocate resident prefill workspace", code); err != nil {
		return err
	}
	r.allocations = append(r.allocations, address)
	r.stats.TotalDeviceBufferBytes += uint64(bytes)
	r.stats.ResidentPrefillWorkspaceBytes = uint64(bytes)
	for _, part := range alloc {
		*part.ptr = address
		address += uint64(4 * part.alignedWords())
	}
	m.prefillStack = f
	return nil
}

func (s *deltaNetDecodeSession) ForwardResidentPrefill(lastStreams, input, rotary []float32, embeddings [][]float32) error {
	m := s.model
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	tokens, err := s.validateResidentPrefill(input, rotary, embeddings)
	if err != nil {
		return err
	}
	q, f := m.routedDecode, m.prefillStack
	if len(lastStreams) != 0 && len(lastStreams) != q.streamWords {
		return fmt.Errorf("invalid resident prefill output width")
	}
	status := []float32{math.Float32frombits(decodeRouterOK)}
	started := time.Now()
	if err := r.withContext(func() error {
		if err := s.syncPingPongToPrimary(); err != nil {
			return err
		}
		if err := m.flushPendingDFlashLocked(); err != nil {
			return err
		}
		dflashStart := s.indexedPosition()
		if s.indexed != nil && m.indexed != nil {
			maxNeed := 0
			for _, kv := range s.indexed.layers {
				if kv.keys != 0 && kv.position+tokens > maxNeed {
					maxNeed = kv.position + tokens
				}
			}
			if maxNeed > s.indexed.capacity {
				newCap := min(m.indexed.shape.maxVisible, max(s.indexed.capacity*2, maxNeed))
				if err := s.growKVLocked(newCap); err != nil {
					return err
				}
			}
			if m.indexed.sparseIndexer && m.indexed.idxBlock > 0 {
				if err := m.indexed.ensureIdxScores(r, maxNeed/m.indexed.idxBlock); err != nil {
					return err
				}
			}
		}
		if err := m.uploadResidentPrefill(input, rotary, embeddings, f.status, status); err != nil {
			return err
		}
		if err := s.primeMTPBridge(); err != nil {
			return err
		}
		if err := s.enqueueResidentPrefill(tokens, f.status, 0); err != nil {
			return err
		}
		if s.dflash != nil && m.dflash != nil {
			if err := m.commitDFlashContextLocked(s, dflashStart, tokens); err != nil {
				return err
			}
		}
		last := f.streams + uint64(4*q.streamWords*(tokens-1))
		if err := s.anchorMTP(tokens); err != nil {
			return err
		}
		if len(lastStreams) == 0 {
			return r.readPrefillVectors(prefillVector{&f.status, status})
		}
		return r.readPrefillVectors(prefillVector{&f.status, status}, prefillVector{&last, lastStreams})
	}); err != nil {
		s.failed = true
		return err
	}
	if bad := int(math.Float32bits(status[0])); bad != decodeRouterOK {
		s.failed = true
		return fmt.Errorf("Qwen4 prefill router layer %d produced a non-finite score for expert %d", bad/m.numExperts, bad%m.numExperts)
	}
	s.advanceResidentPrefill(tokens)
	layers, indexed, n := uint64(len(m.banks)), uint64(s.routed.indexedCount), uint64(tokens)
	r.stats.ResidentPrefillBlocks++
	r.stats.ResidentPrefillTokens += n
	r.stats.ResidentPrefillNanos += uint64(time.Since(started))
	r.stats.ResidentPrefillPLECalls += uint64(len(q.pleLayers))
	r.stats.ExpertBatches += layers * n
	r.stats.ExpertEvaluations += layers * n * uint64(r.topK)
	r.stats.PrefillExpertBlocks += layers
	r.stats.PrefillExpertTokens += layers * n
	r.stats.RouterPrefillTokens += layers * n
	r.stats.SharedExpertTokens += layers * n
	r.stats.SharedExpertPrefillTokens += layers * n
	r.stats.ResidualMixBlocks += 2 * layers
	r.stats.ResidualMixTokens += 2 * layers * n
	r.stats.DeltaNetPrefillBlocks += layers - indexed
	r.stats.DeltaNetPrefillTokens += (layers - indexed) * n
	r.stats.IndexedAttentionBlocks += indexed
	r.stats.IndexedAttentionTokens += indexed * n
	return nil
}

func (s *deltaNetDecodeSession) validateResidentPrefill(input, rotary []float32, embeddings [][]float32) (int, error) {
	m := s.model
	r, q, f := m.r, m.routedDecode, m.prefillStack
	if r.lib == 0 || s.routed == nil || f == nil || s.failed || len(input)%r.hidden != 0 || len(embeddings) != len(f.pleInputs) {
		return 0, fmt.Errorf("invalid resident prefill block buffers")
	}
	tokens := len(input) / r.hidden
	if tokens < 1 || tokens > m.prefill.tokens || len(rotary) != tokens*q.rotaryWords {
		return 0, fmt.Errorf("invalid resident prefill token count or rotary table")
	}
	for _, x := range embeddings {
		if len(x) != tokens*m.ple.shape.embedding {
			return 0, fmt.Errorf("invalid resident prefill PLE input width")
		}
	}
	if s.indexed != nil && m.indexed != nil {
		for _, kv := range s.indexed.layers {
			if kv.keys != 0 && kv.position+tokens > m.indexed.shape.maxVisible {
				return 0, fmt.Errorf("resident prefill KV capacity exceeded")
			}
		}
	}
	return tokens, nil
}

func (m *ResidentExperts) uploadResidentPrefill(input, rotary []float32, embeddings [][]float32, control uint64, words []float32) error {
	f := m.prefillStack
	upload := []prefillVector{{&m.prefill.input, input}, {&control, words}}
	if len(rotary) != 0 {
		upload = append(upload, prefillVector{&m.indexed.rotary, rotary})
	}
	for i, x := range embeddings {
		upload = append(upload, prefillVector{&f.pleInputs[i], x})
	}
	return m.r.uploadPrefillVectors(upload...)
}

func (s *deltaNetDecodeSession) advanceResidentPrefill(tokens int) {
	if s.indexed == nil {
		return
	}
	for i := range s.indexed.layers {
		if s.indexed.layers[i].keys != 0 {
			s.indexed.layers[i].position += tokens
		}
	}
}

func (s *deltaNetDecodeSession) enqueueResidentPrefill(tokens int, status, position uint64) error {
	m := s.model
	var rotary uint64
	if m.indexed != nil {
		rotary = m.indexed.rotary
	}
	return s.enqueueResidentPrefillWithInputs(tokens, status, position, m.prefill.input, rotary, m.prefillStack.pleInputs, false)
}

type residentTreeForwardCfg struct {
	enabled     bool
	past        int
	forkPos     int
	bStart      int
	treeMask    uint64
	treeParents uint64
}

func (s *deltaNetDecodeSession) enqueueResidentPrefillWithInputs(tokens int, status, position, inputAddr, rotaryAddr uint64, pleInputs []uint64, deferLastInject bool) error {
	return s.enqueueResidentPrefillWithInputsBankTree(tokens, status, position, inputAddr, rotaryAddr, pleInputs, deferLastInject, 0, residentTreeForwardCfg{})
}

func (s *deltaNetDecodeSession) enqueueResidentPrefillWithInputsBank(tokens int, status, position, inputAddr, rotaryAddr uint64, pleInputs []uint64, deferLastInject bool, pingPongFlagAddr uint64) error {
	return s.enqueueResidentPrefillWithInputsBankTree(tokens, status, position, inputAddr, rotaryAddr, pleInputs, deferLastInject, pingPongFlagAddr, residentTreeForwardCfg{})
}

func (s *deltaNetDecodeSession) enqueueResidentPrefillWithInputsBankTree(tokens int, status, position, inputAddr, rotaryAddr uint64, pleInputs []uint64, deferLastInject bool, pingPongFlagAddr uint64, tree residentTreeForwardCfg) error {
	m := s.model
	r, f, q := m.r, m.prefillStack, m.routedDecode
	const threads = 128
	hidden, width := int32(r.hidden), int32(q.streamWords)
	if err := r.gpuLaunch(f.seed, (int(width)+threads-1)/threads, tokens, threads, unsafe.Pointer(&inputAddr),
		unsafe.Pointer(&f.streams), unsafe.Pointer(&hidden), unsafe.Pointer(&width)); err != nil {
		return err
	}
	ple := 0
	saveDraft := position != 0 && s.draft != nil && s.draft.work.base != 0
	var pendingUpdate uint64
	for layer := range m.banks {
		if ple < len(q.pleLayers) && q.pleLayers[ple] == layer {
			if err := s.enqueuePrefillPLETree(layer, tokens, pleInputs[ple], tree.enabled, tree.treeParents); err != nil {
				return fmt.Errorf("Qwen4 layer %d PLE prefill: %w", layer, err)
			}
			if saveDraft {
				if err := s.saveDraftPLEWork(ple, tokens); err != nil {
					return err
				}
			}
			ple++
		}
		deferInject := (layer+1 < len(m.banks) && (ple >= len(q.pleLayers) || q.pleLayers[ple] != layer+1)) ||
			(deferLastInject && layer+1 == len(m.banks))
		if err := s.enqueueResidentPrefillLayerTree(layer, tokens, status, position, rotaryAddr, saveDraft, pendingUpdate, deferInject, pingPongFlagAddr, tree); err != nil {
			return fmt.Errorf("Qwen4 resident prefill layer %d: %w", layer, err)
		}
		if deferInject {
			pendingUpdate = m.prefill.out
		} else {
			pendingUpdate = 0
		}
	}
	return nil
}

func (s *deltaNetDecodeSession) enqueueResidentPrefillLayer(layer, tokens int, status, position, rotaryAddr uint64, saveDraft bool, pendingUpdate uint64, deferInject bool, pingPongFlagAddr uint64) error {
	return s.enqueueResidentPrefillLayerTree(layer, tokens, status, position, rotaryAddr, saveDraft, pendingUpdate, deferInject, pingPongFlagAddr, residentTreeForwardCfg{})
}

func (s *deltaNetDecodeSession) enqueueResidentPrefillLayerTree(layer, tokens int, status, position, rotaryAddr uint64, saveDraft bool, pendingUpdate uint64, deferInject bool, pingPongFlagAddr uint64, tree residentTreeForwardCfg) error {
	m := s.model
	r, f, mix := m.r, m.prefillStack, m.residual
	if pendingUpdate != 0 {
		if err := mix.injectBeforeMix(r, mix.layers[layer][0], f.streams, pendingUpdate, tokens); err != nil {
			return err
		}
	} else {
		if err := mix.forward(r, mix.layers[layer][0], tokens, f.streams); err != nil {
			return err
		}
	}
	if s.dflash != nil && m.dflash != nil {
		if err := m.enqueueDFlashTapCopyLocked(layer, tokens, mix.mixed); err != nil {
			return err
		}
		if !tree.enabled && position != 0 && s.overlapDFlashCommit && m.dflash.tapSlot[layer] == len(m.dflash.cfg.TargetLayerIDs)-1 && r.decodeGraphs.canForkCommit(r) {
			if err := r.decodeGraphs.forkCommit(r, func() error {
				return m.enqueueDFlashCommitContextLocked(s, 0, tokens, 1)
			}); err != nil {
				return err
			}
		}
	}
	var update uint64
	if conv := s.state[layer]; conv != 0 {
		d := m.delta
		histBytes := uint64(4 * d.shape.historySize())
		if pingPongFlagAddr != 0 && s.draft != nil && len(s.draft.shadowConv) > layer && s.draft.shadowConv[layer] != 0 && s.draft.shadowRecurrent[layer] != 0 {
			conv1 := s.draft.shadowConv[layer]
			recur1 := s.draft.shadowRecurrent[layer]
			if tree.enabled {
				if err := d.forwardTreeWithPrecision(r, d.layers[layer], tokens, mix.mixed, conv, conv+histBytes, conv1, recur1, pingPongFlagAddr, tree.forkPos, tree.bStart, s.fp16Delta); err != nil {
					return err
				}
				if saveDraft {
					if err := s.saveDraftDeltaWork(layer, tokens); err != nil {
						return err
					}
				}
			} else if tokens == 2 {
				if err := d.forwardPairSplitWithPrecision(r, d.layers[layer], mix.mixed, conv, conv+histBytes, conv1, recur1, pingPongFlagAddr, s.fp16Delta); err != nil {
					return err
				}
			} else {
				if err := d.forwardShadowWithPrecision(r, d.layers[layer], tokens, mix.mixed, conv, conv+histBytes, conv1, recur1, pingPongFlagAddr, s.fp16Delta); err != nil {
					return err
				}
				if saveDraft {
					if err := s.saveDraftDeltaWork(layer, tokens); err != nil {
						return err
					}
				}
			}
		} else {
			recur := conv + histBytes
			if err := d.forwardWithPrecision(r, d.layers[layer], tokens, mix.mixed, conv, recur, s.fp16Delta); err != nil {
				return err
			}
			if saveDraft {
				if err := s.saveDraftDeltaWork(layer, tokens); err != nil {
					return err
				}
			}
		}
		update = d.output
	} else {
		a, kv := m.indexed, s.indexed.layers[layer]
		past := kv.position
		if tree.enabled {
			past = tree.past
			if err := a.forwardTreeWithFormat(r, a.layers[layer], mix.mixed, rotaryAddr, kv.keys, kv.values, position, past, tokens, tree.treeMask, s.indexed.kvFormat); err != nil {
				return err
			}
		} else {
			if position != 0 {
				past = s.indexed.capacity - tokens
			}
			if err := a.forwardWithFormat(r, a.layers[layer], mix.mixed, rotaryAddr, kv.keys, kv.values, kv.idxKeys, kv.idxSum, 0, position, past, tokens, s.indexed.kvFormat); err != nil {
				return err
			}
		}
		update = a.output
	}
	if err := mix.injectBeforeMix(r, mix.layers[layer][1], f.streams, update, tokens); err != nil {
		return err
	}
	forked := r.decodeGraphs.canFork(r) && m.shared.canFork(layer, tokens)
	if forked {
		if err := r.decodeGraphs.fork(r, func() error {
			return m.shared.forwardStore(r, layer, tokens, mix.mixed)
		}); err != nil {
			return err
		}
	}
	if err := s.enqueuePrefillRoutes(layer, tokens, mix.mixed, status); err != nil {
		return err
	}
	routes := tokens * r.topK
	tile := m.prefill.batchRouteTile(tokens)
	groups := (routes + (tile-1)*min(m.numExperts, routes)) / tile
	if err := m.enqueuePrefillExpertsWithBias(layer, tokens, mix.mixed, groups, f.active, !forked, forked); err != nil {
		return err
	}
	if deferInject {
		return nil
	}
	return mix.injectBlock(r, f.streams, m.prefill.out, mix.injection, tokens)
}

func (s *deltaNetDecodeSession) enqueuePrefillRoutes(layer, tokens int, input, status uint64) error {
	return s.model.enqueueBatchRoutes(layer, tokens, s.routed.normalize, input, status)
}

func (m *ResidentExperts) enqueueBatchRoutes(layer, tokens int, normalize int32, input, status uint64) error {
	r, f, b := m.r, m.prefillStack, m.prefill
	q := b.router
	if err := q.enqueue(r, layer, tokens, m.numExperts, input); err != nil {
		return err
	}
	experts, top := int32(m.numExperts), int32(r.topK)
	routes := int32(tokens * r.topK)
	tile := int32(b.batchRouteTile(tokens))
	if tokens <= residentBatchMaxTokens && routes <= 128 &&
		m.numExperts == 256 && r.topK == 8 && normalize != 0 && f.routeTop8Pack != 0 {
		tokCount, layerID := int32(tokens), int32(layer)
		threads := 1024
		if tokens <= 4 {
			threads = tokens * 256
		}
		return r.gpuLaunch(f.routeTop8Pack, 1, 1, threads,
			unsafe.Pointer(&q.output), unsafe.Pointer(&b.weights), unsafe.Pointer(&f.ids), unsafe.Pointer(&status),
			unsafe.Pointer(&b.groups), unsafe.Pointer(&f.active), unsafe.Pointer(&b.tokenIDs), unsafe.Pointer(&b.scatter),
			unsafe.Pointer(&tokCount), unsafe.Pointer(&tile), unsafe.Pointer(&layerID))
	}
	if err := m.enqueueRouteSelection(layer, tokens, normalize, q.output, b.weights, f.ids, status); err != nil {
		return err
	}
	if tokens <= residentBatchMaxTokens && routes <= 128 {
		return r.gpuLaunchShared(f.packShort, 1, 1, (int(routes)+31)&^31, int(routes)*4,
			unsafe.Pointer(&f.ids), unsafe.Pointer(&b.groups), unsafe.Pointer(&f.active),
			unsafe.Pointer(&b.tokenIDs), unsafe.Pointer(&b.scatter), unsafe.Pointer(&routes), unsafe.Pointer(&top), unsafe.Pointer(&tile))
	}
	const threads = 128
	if err := r.gpuLaunch(f.clear, (m.numExperts+threads-1)/threads, 1, threads, unsafe.Pointer(&f.counts), unsafe.Pointer(&experts)); err != nil {
		return err
	}
	blocks := (int(routes) + threads - 1) / threads
	if err := r.gpuLaunch(f.count, blocks, 1, threads, unsafe.Pointer(&f.ids), unsafe.Pointer(&f.counts), unsafe.Pointer(&f.slots),
		unsafe.Pointer(&routes)); err != nil {
		return err
	}
	if err := r.gpuLaunch(f.group, 1, 1, 1, unsafe.Pointer(&f.counts), unsafe.Pointer(&f.offsets), unsafe.Pointer(&b.groups),
		unsafe.Pointer(&f.active), unsafe.Pointer(&experts), unsafe.Pointer(&tile)); err != nil {
		return err
	}
	return r.gpuLaunch(f.scatter, blocks, 1, threads, unsafe.Pointer(&f.ids), unsafe.Pointer(&f.slots), unsafe.Pointer(&f.offsets),
		unsafe.Pointer(&b.tokenIDs), unsafe.Pointer(&b.scatter), unsafe.Pointer(&routes), unsafe.Pointer(&top))
}
