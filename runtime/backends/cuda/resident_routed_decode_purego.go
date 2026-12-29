//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"errors"
	"fmt"
	"math"
	"math/bits"
	"time"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

const decodeRouterOK = math.MaxInt32

type swiGLURotateKernel uint8

const (
	swiGLURotateNone swiGLURotateKernel = iota
	swiGLURotatePlain
	swiGLURotateSoftcap
)

func selectSwiGLURotateKernel(rotation bool, gateCap, upCap float32, plain, softcap bool) swiGLURotateKernel {
	if !rotation {
		return swiGLURotateNone
	}
	if gateCap > 0 || upCap > 0 {
		if softcap {
			return swiGLURotateSoftcap
		}
		return swiGLURotateNone
	}
	if plain {
		return swiGLURotatePlain
	}
	return swiGLURotateNone
}

type residentRoutedDecode struct {
	selectRoutes, selectTop8, kudaTop8            uintptr
	buffer                                        uint64
	streamWords, rotaryWords, pleOffset, kvOffset int
	pleLayers                                     []int
	host                                          []float32
}

type residentRoutedDecodeState struct {
	history              []uint64
	allocation           uint64
	bytes                int
	indexedCount         int
	normalize            int32
	idxScoresAddr        uint64
	graphExec            [2]uintptr
	graphBF16, graphTop8 [2]uint64
}

func (s *deltaNetDecodeSession) StartRoutedDecode(ple []backend.RecurrentMoEDecodePLEBoundary, normalizeTopK bool) (bool, error) {
	m := s.model
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 || s.allocation == 0 || s.failed || s.routed != nil {
		return false, fmt.Errorf("invalid resident routed decode state")
	}
	if m.residual == nil || !m.residual.hasDecodeKernels() || m.numExperts > 1024 {
		return false, nil
	}
	if m.prefill == nil || m.prefill.router == nil || m.shared == nil {
		return false, fmt.Errorf("resident routed decode requires resident router and shared expert weights")
	}
	state := &residentRoutedDecodeState{history: make([]uint64, len(m.banks))}
	if normalizeTopK {
		state.normalize = 1
	}
	for layer := range m.banks {
		mu := m.residual.layers[layer]
		if mu[0].down == 0 || mu[1].down == 0 || m.prefill.router.weights[layer] == 0 || !m.shared.loaded(layer) {
			return false, fmt.Errorf("resident routed decode weights are incomplete at layer %d", layer)
		}
		if s.state[layer] == 0 {
			if s.indexed == nil || s.indexed.layers[layer].keys == 0 {
				return false, nil
			}
			state.indexedCount++
		}
	}
	var pleLayers []int
	if m.ple != nil {
		for layer, p := range m.ple.layers {
			if p.key != 0 {
				pleLayers = append(pleLayers, layer)
			}
		}
	}
	if len(pleLayers) != len(ple) {
		return false, fmt.Errorf("resident routed decode requires all PLE boundaries")
	}
	if len(ple) > 0 {
		words := m.ple.shape.historyWords()
		for i, boundary := range ple {
			if boundary.Layer != pleLayers[i] || len(boundary.History) != words {
				return false, fmt.Errorf("invalid resident PLE decode boundary")
			}
		}
		state.bytes = 4 * words * len(ple)
	}
	err := r.withContext(func() (err error) {
		if m.routedDecode == nil {
			if err := m.newRoutedDecode(pleLayers, state.indexedCount != 0); err != nil {
				return err
			}
		}
		if state.bytes != 0 {
			if err = routedCUDAError("allocate PLE decode history", r.d.alloc(&state.allocation, uintptr(state.bytes))); err != nil {
				return err
			}
			defer func() {
				if err != nil {
					err = errors.Join(err, routedCUDAError("free incomplete PLE decode history", r.d.free(state.allocation)))
				}
			}()
			for i, b := range ple {
				address := state.allocation + uint64(4*i*len(b.History))
				if err = r.uploadPrefillVectors(prefillVector{&address, b.History}); err != nil {
					return err
				}
				state.history[b.Layer] = address
			}
			r.allocations = append(r.allocations, state.allocation)
			r.stats.TotalDeviceBufferBytes += uint64(state.bytes)
		}
		s.routed = state
		return nil
	})
	return err == nil, err
}

func (m *ResidentExperts) newRoutedDecode(pleLayers []int, indexed bool) error {
	r := m.r
	q := &residentRoutedDecode{streamWords: r.hidden * m.residual.streams, pleLayers: pleLayers}
	if indexed {
		q.rotaryWords = 2 * m.indexed.shape.rotaryHalf
	}
	// The status and padding follow the residual output, so one download
	// returns both the finished residuals and any device routing error.
	q.pleOffset = (q.streamWords + 4 + q.rotaryWords + 3) &^ 3
	words := q.pleOffset
	if len(pleLayers) != 0 {
		words += len(pleLayers) * m.ple.shape.embedding
	}
	q.kvOffset = words
	if indexed {
		words += len(m.banks)
	}
	q.host = make([]float32, words)
	if err := r.loadPrefillKernels(prefillKernel{"eos_rmoe_route_decode", &q.selectRoutes},
		prefillKernel{"eos_rmoe_route_top8", &q.selectTop8}); err != nil {
		return err
	}
	// Paged prefill and decode both use the unpacked, normalized selector.
	if m.paged != nil && r.kudaSumModule != 0 && m.numExperts == 256 && r.topK == 8 {
		if err := routedCUDAError("kd_route_top8", r.d.function(&q.kudaTop8, r.kudaSumModule, "kd_route_top8")); err != nil {
			return err
		}
	}
	if err := r.allocate(&q.buffer, 4*words, true); err != nil {
		return err
	}
	m.routedDecode = q
	return nil
}

func (m *ResidentExperts) enqueueRouteSelection(layer, tokens int, normalize int32, scores, weights, ids, status uint64) error {
	r, q := m.r, m.routedDecode
	experts, top, index := int32(m.numExperts), int32(r.topK), int32(layer)
	threads := 1 << bits.Len(uint(m.numExperts-1))
	kernel, shared := q.selectRoutes, 8*threads
	if experts == 256 && top == 8 && normalize != 0 {
		if q.kudaTop8 != 0 {
			if err := r.gpuLaunch(q.kudaTop8, tokens, 1, threads,
				unsafe.Pointer(&scores), unsafe.Pointer(&weights), unsafe.Pointer(&ids), unsafe.Pointer(&status),
				unsafe.Pointer(&index)); err != nil {
				return err
			}
			r.stats.KudaTop8Tokens += uint64(tokens)
			return nil
		}
		kernel, shared = q.selectTop8, 0
	}
	return r.gpuLaunchShared(kernel, tokens, 1, threads, shared,
		unsafe.Pointer(&scores), unsafe.Pointer(&weights), unsafe.Pointer(&ids), unsafe.Pointer(&status),
		unsafe.Pointer(&experts), unsafe.Pointer(&top), unsafe.Pointer(&normalize), unsafe.Pointer(&index))
}

func (s *deltaNetDecodeSession) ForwardRoutedDecodeToken(streams, rotary []float32, embeddings [][]float32) error {
	return s.forwardRoutedDecodeToken(streams, rotary, embeddings, nil)
}

func (s *deltaNetDecodeSession) ForwardRoutedDecodeGreedy(streams, rotary []float32, embeddings [][]float32) (int32, error) {
	var selected int32
	err := s.forwardRoutedDecodeToken(streams, rotary, embeddings, &selected)
	return selected, err
}

func (s *deltaNetDecodeSession) forwardRoutedDecodeToken(streams, rotary []float32, embeddings [][]float32, choice *int32) error {
	m := s.model
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	q, state := m.routedDecode, s.routed
	if r.lib == 0 || state == nil || s.failed || len(streams) != q.streamWords || len(rotary) != q.rotaryWords ||
		len(embeddings) != len(q.pleLayers) {
		return fmt.Errorf("invalid fully resident RecurrentMoE decode inputs")
	}
	maxNeed := 0
	if s.indexed != nil && m.indexed != nil {
		for layer, kv := range s.indexed.layers {
			if kv.keys == 0 {
				continue
			}
			if kv.position >= m.indexed.shape.maxVisible {
				return fmt.Errorf("resident indexed decode context capacity exceeded")
			}
			if kv.position+1 > maxNeed {
				maxNeed = kv.position + 1
			}
			if r.decodeGraphs != nil && state.indexedCount != 0 {
				q.host[q.kvOffset+layer] = math.Float32frombits(uint32(kv.position))
			}
		}
	}
	copy(q.host, streams)
	q.host[q.streamWords] = math.Float32frombits(decodeRouterOK)
	copy(q.host[q.streamWords+4:], rotary)
	for i, input := range embeddings {
		if len(input) != m.ple.shape.embedding {
			return fmt.Errorf("invalid RecurrentMoE PLE decode input width")
		}
		copy(q.host[q.pleOffset+i*len(input):], input)
	}
	started := time.Now()
	if err := r.withContext(func() (err error) {
		if err := s.syncPingPongToPrimary(); err != nil {
			return err
		}
		if err := m.flushPendingDFlashLocked(); err != nil {
			return err
		}
		dflashStart := s.indexedPosition()
		if s.indexed != nil && m.indexed != nil {
			if maxNeed > s.indexed.capacity {
				newCap := min(m.indexed.shape.maxVisible, max(s.indexed.capacity*2, maxNeed))
				if err := s.growKVLocked(newCap); err != nil {
					return err
				}
			}
			if m.indexed.sparseIndexer && m.indexed.idxBlock > 0 {
				if err := m.indexed.ensureIdxScores(r, max(maxNeed, s.indexed.capacity)/m.indexed.idxBlock); err != nil {
					return err
				}
				if state.idxScoresAddr != m.indexed.idxScores {
					if r.decodeGraphs != nil {
						for mode, exec := range state.graphExec {
							if exec != 0 {
								if err := r.decodeGraphs.release(exec); err != nil {
									return err
								}
								state.graphExec[mode] = 0
							}
						}
					}
					state.idxScoresAddr = m.indexed.idxScores
				}
			}
		}
		if err := r.uploadPrefillVectors(prefillVector{&q.buffer, q.host}); err != nil {
			return err
		}
		if m.paged != nil && m.paged.device != nil && m.paged.device.decode != nil {
			pager := m.paged.device.decode
			pager.start(m)
			defer func() { err = pager.finish(m, err) }()
		}
		if err := s.submitRoutedDecode(choice != nil); err != nil {
			return err
		}
		if s.dflash != nil && m.dflash != nil {
			if err := m.commitDFlashContextLocked(s, dflashStart, 1); err != nil {
				return err
			}
		}
		if choice != nil {
			status := q.buffer + uint64(4*q.streamWords)
			return r.readPrefillVectors(prefillVector{&status, q.host[q.streamWords : q.streamWords+3]})
		}
		return r.readPrefillVectors(prefillVector{&q.buffer, q.host[:q.streamWords+1]})
	}); err != nil {
		s.failed = true
		return err
	}
	if status := int(math.Float32bits(q.host[q.streamWords])); status != decodeRouterOK {
		s.failed = true
		return fmt.Errorf("RecurrentMoE router layer %d produced a non-finite score for expert %d", status/m.numExperts, status%m.numExperts)
	}
	if choice == nil {
		copy(streams, q.host[:q.streamWords])
	} else {
		token := int32(math.Float32bits(q.host[q.streamWords+1]))
		invalid := int32(math.Float32bits(q.host[q.streamWords+2]))
		if invalid != math.MaxInt32 {
			s.failed = true
			return fmt.Errorf("RecurrentMoE vocabulary logit %d is non-finite", invalid)
		}
		if token < 0 || int(token) >= m.vocabRows {
			s.failed = true
			return fmt.Errorf("invalid routed vocabulary token %d", token)
		}
		*choice = token
		r.stats.VocabHeadEvaluations++
		r.stats.VocabHeadGreedyEvaluations++
		r.stats.RoutedDecodeReadoutTokens++
	}
	if s.indexed != nil {
		for i := range s.indexed.layers {
			if s.indexed.layers[i].keys != 0 {
				s.indexed.layers[i].position++
			}
		}
	}
	layers, indexed := uint64(len(m.banks)), uint64(state.indexedCount)
	r.stats.RoutedDecodeTokens++
	r.stats.RoutedDecodeLayers += layers
	r.stats.RoutedDecodePLECalls += uint64(len(q.pleLayers))
	r.stats.RoutedDecodeNanos += uint64(time.Since(started))
	r.stats.ExpertBatches += layers
	r.stats.ExpertEvaluations += layers * uint64(r.topK)
	r.stats.SharedExpertTokens += layers
	r.stats.DeltaNetDecodeCalls += layers - indexed
	r.stats.QueuedDeltaNetLayers += layers - indexed
	r.stats.ResidualMixBlocks += 2 * layers
	r.stats.ResidualMixTokens += 2 * layers
	r.stats.IndexedAttentionBlocks += indexed
	r.stats.IndexedAttentionTokens += indexed
	r.stats.IndexedDecodeKVCalls += indexed
	return nil
}

func (s *deltaNetDecodeSession) submitRoutedDecode(readout bool) error {
	r := s.model.r
	g := r.decodeGraphs
	// Never capture a one-shot reset. The first uncached token rebuilds
	// the directory, including after a failed read in another session.
	if g == nil || (s.model.paged != nil && s.model.paged.device.populated == 0) {
		return s.enqueueRoutedDecode(false, readout)
	}
	mode := 0
	if readout {
		mode = 1
	}
	if s.routed.graphExec[mode] == 0 {
		started := time.Now()
		bf16, top8 := r.stats.KudaRouterBF16Tokens, r.stats.KudaTop8Tokens
		exec, err := g.capture(r, func() error { return s.enqueueRoutedDecode(true, readout) })
		s.routed.graphBF16[mode] = r.stats.KudaRouterBF16Tokens - bf16
		s.routed.graphTop8[mode] = r.stats.KudaTop8Tokens - top8
		r.stats.KudaRouterBF16Tokens, r.stats.KudaTop8Tokens = bf16, top8
		s.routed.graphExec[mode] = exec
		if err != nil {
			return err
		}
		r.stats.RoutedDecodeGraphCaptures++
		r.stats.RoutedDecodeGraphCaptureNanos += uint64(time.Since(started))
	}
	if err := routedCUDAError("replay routed decode graph", g.launch(s.routed.graphExec[mode], g.stream)); err != nil {
		return err
	}
	r.stats.KudaRouterBF16Tokens += s.routed.graphBF16[mode]
	r.stats.KudaTop8Tokens += s.routed.graphTop8[mode]
	r.stats.RoutedDecodeGraphReplays++
	return nil
}

func (s *deltaNetDecodeSession) enqueueRoutedDecode(graph, readout bool) error {
	m := s.model
	r, q, mix := m.r, m.routedDecode, m.residual
	status := q.buffer + uint64(4*q.streamWords)
	angles := status + 16
	gates := mix.mixed + uint64(4*mix.hidden)
	ple := 0
	var pendingUpdate uint64
	for layer := range m.banks {
		if ple < len(q.pleLayers) && q.pleLayers[ple] == layer {
			embedding := q.buffer + uint64(4*(q.pleOffset+ple*m.ple.shape.embedding))
			if err := m.ple.enqueue(r, layer, q.buffer, embedding, s.routed.history[layer]); err != nil {
				return fmt.Errorf("RecurrentMoE layer %d PLE: %w", layer, err)
			}
			ple++
		}
		deferInject := (layer+1 < len(m.banks) && (ple >= len(q.pleLayers) || q.pleLayers[ple] != layer+1)) ||
			(readout && layer+1 == len(m.banks))
		if err := s.enqueueRoutedDecodeLayer(layer, q.buffer, angles, status, graph, pendingUpdate, deferInject); err != nil {
			return fmt.Errorf("RecurrentMoE routed decode layer %d: %w", layer, err)
		}
		if deferInject {
			pendingUpdate = r.out
		} else {
			pendingUpdate = 0
		}
	}
	if readout {
		return m.enqueueMixedGreedyReadoutAfterInject(m.greedyReadout, q.buffer, pendingUpdate, gates, status+4)
	}
	return nil
}

func (s *deltaNetDecodeSession) enqueueRoutedDecodeLayer(layer int, streams, rotary, status uint64, graph bool, pendingUpdate uint64, deferInject bool) error {
	m := s.model
	r, mix := m.r, m.residual
	gates := mix.mixed + uint64(4*mix.hidden)
	if err := mix.forwardDecodeAfterInject(r, mix.layers[layer][0], streams, pendingUpdate, gates, mix.mixed, gates); err != nil {
		return err
	}
	if s.dflash != nil && m.dflash != nil {
		if err := m.enqueueDFlashTapCopyLocked(layer, 1, mix.mixed); err != nil {
			return err
		}
	}
	var update uint64
	if conv := s.state[layer]; conv != 0 {
		d := m.delta
		recur := conv + uint64(4*d.shape.historySize())
		if err := d.forwardWithPrecision(r, d.layers[layer], 1, mix.mixed, conv, recur, s.fp16Delta); err != nil {
			return err
		}
		update = d.output
	} else {
		a, kv := m.indexed, s.indexed.layers[layer]
		past := kv.position
		var position uint64
		if graph {
			// The upper bound sets the graph's shared memory size. The
			// per-token position determines the actual causal extent.
			past = s.indexed.capacity - 1
			q := m.routedDecode
			position = q.buffer + uint64(4*(q.kvOffset+layer))
		}
		if err := a.forwardWithFormat(r, a.layers[layer], mix.mixed, rotary, kv.keys, kv.values, kv.idxKeys, kv.idxSum, 0, position, past, 1, s.indexed.kvFormat); err != nil {
			return err
		}
		update = a.output
	}
	if err := mix.forwardDecodeAfterInject(r, mix.layers[layer][1], streams, update, gates, mix.mixed, gates); err != nil {
		return err
	}
	forked := r.decodeGraphs.canFork(r) && m.shared.canFork(layer, 1)
	if forked {
		if err := r.decodeGraphs.fork(r, func() error {
			return m.shared.forwardStore(r, layer, 1, mix.mixed)
		}); err != nil {
			return err
		}
	}
	q := m.prefill.router
	if err := q.enqueue(r, layer, 1, m.numExperts, mix.mixed); err != nil {
		return err
	}
	if err := m.enqueueRouteSelection(layer, 1, s.routed.normalize, q.output, r.coef, m.ids, status); err != nil {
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
	}
	if deferInject {
		return nil
	}
	return mix.injectDecode(r, streams, r.out, gates)
}
