//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"math"
	"slices"
	"sync"
	"time"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

var _ backend.RecurrentMoEDraftBatchExecutor = (*ResidentExperts)(nil)

type draftBatchGroup struct {
	session *deltaNetDecodeSession
	offset  int
	count   int
	past    int
	draft   []int32
}

type draftBatchState struct {
	alloc          uint64
	bytes          int
	maxGroups      int
	maxTotal       int
	backupBytes    int
	saveDelta      uintptr
	savePLE        uintptr
	controlOff     int
	inputOff       int
	rotaryOff      int
	pleEmbOff      []int
	totalStageW    int
	logits         uint64
	partial        uint64
	logitCap       int
	aliasedLogits  bool
	convBackup     [][]uint64 // [group][layer]
	recurBackup    [][]uint64 // [group][layer]
	pleBackup      []uint64   // [group]
	idxSumBackup   [][]uint64 // [group][layer]
	deltaWork      [][]uint64 // [group][layer]
	pleWork        [][]uint64 // [group][pleSlot]
	idxQKWork      [][]uint64 // [group][layer]
	deltaWorkWords int
	pleWorkWords   int
	idxQKWorkWords int
	hostStaging    []uint32
	fp16Delta      bool
	sparseIndexer  bool
}

var (
	draftBatchMu     sync.Mutex
	draftBatchStates = make(map[*ResidentExperts]*draftBatchState)
)

// MaxDraftBatchTokens returns the maximum total tokens supported by VerifyResidentDraftBatch.
func (m *ResidentExperts) MaxDraftBatchTokens() int {
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	return m.maxDraftBatchTokensLocked()
}

func (m *ResidentExperts) maxDraftBatchTokensLocked() int {
	r := m.r
	if r.lib == 0 || !m.supportsBatchGraphsLocked() || m.prefill == nil || m.prefillStack == nil || m.routedDecode == nil ||
		m.delta == nil || m.indexed == nil || m.residual == nil || m.greedyReadout.down == 0 ||
		m.vocabWeights == 0 || m.prefill.tokens < 2 {
		return 0
	}
	capTok := min(residentBatchMaxTokens, m.prefill.tokens, m.indexed.tokens, m.delta.tokens, m.residual.tokens)
	if capTok < 4 {
		return 0
	}
	return capTok
}

func (m *ResidentExperts) ensureDraftBatchState(groups []draftBatchGroup, total int) (*draftBatchState, bool, error) {
	r := m.r
	numGroups := len(groups)
	first := groups[0].session
	layers := len(m.banks)
	pleCount := len(m.routedDecode.pleLayers)
	sparseIdx := m.indexed.sparseIndexer && m.indexed.idxWidth > 0

	// Determine whether all sessions share fp16Delta size; allocate worst-case (max) per-layer backup bytes.
	convStateBytes := 4 * m.delta.shape.historySize()
	recurElemBytes := 4
	anyFP32Delta := false
	for _, g := range groups {
		if !g.session.fp16Delta {
			anyFP32Delta = true
			break
		}
	}
	if !anyFP32Delta {
		recurElemBytes = 2
	}
	recurStateBytes := recurElemBytes * m.delta.shape.stateSize()
	pleBytes := 0
	if first.routed != nil {
		pleBytes = first.routed.bytes
	}
	idxSumBytes := 0
	idxQKWorkWords := 0
	if sparseIdx {
		idxSumBytes = 4 * m.indexed.idxWidth
		idxQKWorkWords = (m.indexed.idxHeads + 1) * m.indexed.idxWidth
	}

	deltaCount := 0
	idxCount := 0
	for l := range layers {
		if first.state[l] != 0 {
			deltaCount++
		} else {
			idxCount++
		}
	}
	deltaTokWords := 2*m.delta.shape.qkvRows() + m.delta.shape.keyHeads + 2*m.delta.shape.valueHeads
	pleTokWords := 0
	if m.ple != nil {
		pleTokWords = m.ple.shape.width()
	}

	draftBatchMu.Lock()
	existing := draftBatchStates[m]
	draftBatchMu.Unlock()

	if existing != nil && !slices.Contains(r.allocations, existing.alloc) {
		existing = nil
	}
	if existing != nil && existing.maxGroups >= numGroups && existing.maxTotal >= total &&
		(!anyFP32Delta || !existing.fp16Delta) && (!sparseIdx || existing.sparseIndexer) {
		return existing, false, nil
	}

	maxGroups := max(numGroups, 2)
	maxTotal := max(total, residentBatchMaxTokens)
	if existing != nil {
		maxGroups = max(maxGroups, existing.maxGroups)
		maxTotal = max(maxTotal, existing.maxTotal)
	}
	maxTotal = min(maxTotal, m.maxDraftBatchTokensLocked())

	var saveDelta, savePLE uintptr
	if err := r.loadPrefillKernels(prefillKernel{"eos_rmoe_save_draft_delta", &saveDelta}); err != nil {
		return nil, false, err
	}
	if pleCount > 0 {
		if err := r.loadPrefillKernels(prefillKernel{"eos_rmoe_save_draft_ple", &savePLE}); err != nil {
			return nil, false, err
		}
	}

	controlOff := 0
	inputOff := align4Words(2 + 2*maxTotal)
	rotaryOff := inputOff + align4Words(maxTotal*r.hidden)
	pleEmbOff := make([]int, pleCount)
	cursor := rotaryOff + align4Words(maxTotal*m.routedDecode.rotaryWords)
	for p := range pleCount {
		pleEmbOff[p] = cursor
		cursor += align4Words(maxTotal * m.ple.shape.embedding)
	}
	totalStageW := cursor

	// Reserve logits + partial scratch, aliasing into m.prefill.partial when large enough.
	perTokLogitWords := m.vocabRows + 128*3
	logitCap := maxTotal
	aliasedLogits := false
	if m.prefill != nil && perTokLogitWords <= m.prefill.scratchWords {
		aliasedLogits = true
		logitCap = min(maxTotal, m.prefill.scratchWords/perTokLogitWords)
	}
	logitWords := logitCap * m.vocabRows
	partialWords := logitCap * 128 * 3

	align16 := func(b int) int { return (b + 15) &^ 15 }
	allocBytes := align16(4 * totalStageW)
	if !aliasedLogits {
		allocBytes += align16(4*(logitWords+partialWords))
	}

	// Per-group backup buffers + work buffers.
	perGroupBackup := deltaCount*(align16(convStateBytes)+align16(recurStateBytes)) + align16(pleBytes) + idxCount*align16(idxSumBytes)
	backupBytes := maxGroups * perGroupBackup
	allocBytes += backupBytes

	maxGroupTok := residentVerifyLimit
	deltaWorkWords := align4Words(maxGroupTok * deltaTokWords)
	pleWorkWords := align4Words(maxGroupTok * pleTokWords)
	idxQKWords := align4Words(maxGroupTok * idxQKWorkWords)
	workBytes := maxGroups * (deltaCount*4*deltaWorkWords + pleCount*4*pleWorkWords + idxCount*4*idxQKWords)
	allocBytes += workBytes

	var alloc uint64
	const cudaOutOfMemory = 2
	code := r.d.alloc(&alloc, uintptr(allocBytes))
	if code == cudaOutOfMemory {
		return nil, true, nil
	}
	if err := routedCUDAError("allocate RecurrentMoE draft batch workspace", code); err != nil {
		return nil, false, err
	}

	// Free superseded buffer if reallocating larger.
	if existing != nil && existing.alloc != 0 {
		for i, a := range r.allocations {
			if a == existing.alloc {
				r.allocations[i] = r.allocations[len(r.allocations)-1]
				r.allocations = r.allocations[:len(r.allocations)-1]
				break
			}
		}
		_ = r.d.free(existing.alloc)
	}
	r.allocations = append(r.allocations, alloc)
	r.stats.TotalDeviceBufferBytes += uint64(allocBytes)

	st := &draftBatchState{
		alloc:          alloc,
		bytes:          allocBytes,
		maxGroups:      maxGroups,
		maxTotal:       maxTotal,
		backupBytes:    backupBytes,
		saveDelta:      saveDelta,
		savePLE:        savePLE,
		controlOff:     controlOff,
		inputOff:       inputOff,
		rotaryOff:      rotaryOff,
		pleEmbOff:      pleEmbOff,
		totalStageW:    totalStageW,
		logitCap:       logitCap,
		aliasedLogits:  aliasedLogits,
		convBackup:     make([][]uint64, maxGroups),
		recurBackup:    make([][]uint64, maxGroups),
		pleBackup:      make([]uint64, maxGroups),
		idxSumBackup:   make([][]uint64, maxGroups),
		deltaWork:      make([][]uint64, maxGroups),
		pleWork:        make([][]uint64, maxGroups),
		idxQKWork:      make([][]uint64, maxGroups),
		deltaWorkWords: deltaWorkWords,
		pleWorkWords:   pleWorkWords,
		idxQKWorkWords: idxQKWords,
		hostStaging:    make([]uint32, totalStageW),
		fp16Delta:      !anyFP32Delta,
		sparseIndexer:  sparseIdx,
	}

	addr := alloc + uint64(align16(4*totalStageW))
	if aliasedLogits {
		st.logits = m.prefill.partial
		st.partial = st.logits + uint64(4*logitWords)
	} else {
		st.logits = addr
		st.partial = st.logits + uint64(4*logitWords)
		addr += uint64(align16(4 * (logitWords + partialWords)))
	}
	for g := range maxGroups {
		st.convBackup[g] = make([]uint64, layers)
		st.recurBackup[g] = make([]uint64, layers)
		st.idxSumBackup[g] = make([]uint64, layers)
		st.deltaWork[g] = make([]uint64, layers)
		st.idxQKWork[g] = make([]uint64, layers)
		st.pleWork[g] = make([]uint64, pleCount)
		for l := range layers {
			if first.state[l] != 0 {
				st.convBackup[g][l] = addr
				addr += uint64(align16(convStateBytes))
				st.recurBackup[g][l] = addr
				addr += uint64(align16(recurStateBytes))
			} else if idxSumBytes > 0 {
				st.idxSumBackup[g][l] = addr
				addr += uint64(align16(idxSumBytes))
			}
		}
		if pleBytes > 0 {
			st.pleBackup[g] = addr
			addr += uint64(align16(pleBytes))
		}
		for l := range layers {
			if first.state[l] != 0 {
				st.deltaWork[g][l] = addr
				addr += uint64(4 * deltaWorkWords)
			} else if idxQKWorkWords > 0 {
				st.idxQKWork[g][l] = addr
				addr += uint64(4 * idxQKWords)
			}
		}
		for p := range pleCount {
			st.pleWork[g][p] = addr
			addr += uint64(4 * pleWorkWords)
		}
	}

	draftBatchMu.Lock()
	draftBatchStates[m] = st
	draftBatchMu.Unlock()
	return st, false, nil
}

func (m *ResidentExperts) copyDevice(dst, src uint64, bytes int, what string) error {
	if bytes <= 0 {
		return nil
	}
	r := m.r
	if r.launchStream != 0 && r.d.copyAsync != nil {
		return routedCUDAError(what, r.d.copyAsync(dst, src, uintptr(bytes), r.launchStream))
	}
	return routedCUDAError(what, r.d.copy(dst, src, uintptr(bytes)))
}

func (m *ResidentExperts) verifyDraftBatchSerial(items []backend.RecurrentMoEDraftBatchItem) ([][]int32, error) {
	replies := make([][]int32, len(items))
	for i, req := range items {
		s, ok := req.Session.(*deltaNetDecodeSession)
		if !ok || s == nil {
			return nil, fmt.Errorf("invalid CUDA RecurrentMoE draft batch session at %d", i)
		}
		acc, err := s.VerifyResidentDraft(req.Input, req.Rotary, req.Embeddings, req.Draft)
		if err != nil {
			return nil, err
		}
		replies[i] = acc
	}
	return replies, nil
}

// VerifyResidentDraftBatch verifies multiple independent sessions' draft sequences
// concurrently in ONE resident target forward pass across all shared projections,
// residual mixing, MoE experts, shared experts, and vocabulary readout, with exact
// per-session backup and prefix-replay rollback on partial rejection.
func (m *ResidentExperts) VerifyResidentDraftBatch(items []backend.RecurrentMoEDraftBatchItem) ([][]int32, error) {
	if len(items) == 0 {
		return nil, nil
	}
	if len(items) == 1 {
		return m.verifyDraftBatchSerial(items)
	}

	r := m.r
	r.mu.Lock()
	maxTok := m.maxDraftBatchTokensLocked()
	if maxTok < 4 {
		r.mu.Unlock()
		return m.verifyDraftBatchSerial(items)
	}
	q, f, mix := m.routedDecode, m.prefillStack, m.residual
	seen := make(map[*deltaNetDecodeSession]bool, len(items))
	groups := make([]draftBatchGroup, len(items))
	total := 0
	anyDFlash := false
	normalize := int32(0)

	for gi, req := range items {
		s, ok := req.Session.(*deltaNetDecodeSession)
		if !ok || s == nil || s.model != m || s.failed || s.allocation == 0 || s.indexed == nil || s.routed == nil {
			r.mu.Unlock()
			return nil, fmt.Errorf("invalid CUDA RecurrentMoE draft batch session at %d", gi)
		}
		if seen[s] {
			r.mu.Unlock()
			return nil, fmt.Errorf("duplicate CUDA RecurrentMoE session in draft batch at %d", gi)
		}
		seen[s] = true
		if gi == 0 {
			normalize = s.routed.normalize
		} else if s.routed.normalize != normalize {
			r.mu.Unlock()
			return nil, fmt.Errorf("CUDA RecurrentMoE draft batch requires matching router normalization")
		}
		if len(req.Draft) < 1 || len(req.Draft) > backend.RecurrentMoEMaxDraftTokens {
			r.mu.Unlock()
			return nil, fmt.Errorf("invalid CUDA RecurrentMoE draft size %d at %d", len(req.Draft), gi)
		}
		n := len(req.Draft) + 1
		if len(req.Input) != n*r.hidden {
			r.mu.Unlock()
			return nil, fmt.Errorf("CUDA RecurrentMoE draft input length %d != %d at %d", len(req.Input), n*r.hidden, gi)
		}
		if len(req.Rotary) != n*q.rotaryWords {
			r.mu.Unlock()
			return nil, fmt.Errorf("CUDA RecurrentMoE draft rotary length %d != %d at %d", len(req.Rotary), n*q.rotaryWords, gi)
		}
		if len(req.Embeddings) != len(q.pleLayers) {
			r.mu.Unlock()
			return nil, fmt.Errorf("CUDA RecurrentMoE draft PLE count %d != %d at %d", len(req.Embeddings), len(q.pleLayers), gi)
		}
		for p, emb := range req.Embeddings {
			if len(emb) != n*m.ple.shape.embedding {
				r.mu.Unlock()
				return nil, fmt.Errorf("CUDA RecurrentMoE draft PLE width mismatch at group %d layer %d", gi, p)
			}
		}
		past := s.indexedPosition()
		if past+n > m.indexed.shape.maxVisible {
			r.mu.Unlock()
			return nil, fmt.Errorf("CUDA RecurrentMoE draft batch KV capacity exceeded at %d", gi)
		}
		if total+n > maxTok {
			r.mu.Unlock()
			return nil, fmt.Errorf("CUDA RecurrentMoE draft batch tokens %d exceed max %d", total+n, maxTok)
		}
		if s.dflash != nil && m.dflash != nil {
			if s.dflash.pos != past {
				r.mu.Unlock()
				return nil, fmt.Errorf("CUDA DFlash2 context pos %d != verify past %d at %d", s.dflash.pos, past, gi)
			}
			anyDFlash = true
		}
		groups[gi] = draftBatchGroup{
			session: s,
			offset:  total,
			count:   n,
			past:    past,
			draft:   req.Draft,
		}
		total += n
	}

	started := time.Now()
	replies := make([][]int32, len(groups))
	oomFallback := false
	totalAccepted := 0

	err := r.withContext(func() error {
		if err := m.flushPendingDFlashLocked(); err != nil {
			return err
		}
		for _, g := range groups {
			if err := g.session.syncPingPongToPrimary(); err != nil {
				return err
			}
			need := g.past + g.count
			if need > g.session.indexed.capacity {
				newCap := min(m.indexed.shape.maxVisible, max(g.session.indexed.capacity*2, need))
				if err := g.session.growKVLocked(newCap); err != nil {
					return err
				}
			}
			if m.indexed.sparseIndexer && m.indexed.idxBlock > 0 {
				if err := m.indexed.ensureIdxScoresForPrefill(r, need/m.indexed.idxBlock, g.count); err != nil {
					return err
				}
			}
		}

		st, oom, err := m.ensureDraftBatchState(groups, total)
		if err != nil {
			return err
		}
		if oom {
			oomFallback = true
			return nil
		}

		// Pack status + flat inputs + rotary + PLE embeddings into one HtoD transfer.
		st.hostStaging[st.controlOff] = decodeRouterOK
		st.hostStaging[st.controlOff+1] = 0
		for gi, req := range items {
			g := groups[gi]
			inDst := unsafe.Slice((*float32)(unsafe.Pointer(&st.hostStaging[st.inputOff+g.offset*r.hidden])), g.count*r.hidden)
			copy(inDst, req.Input)
			if q.rotaryWords > 0 {
				rotDst := unsafe.Slice((*float32)(unsafe.Pointer(&st.hostStaging[st.rotaryOff+g.offset*q.rotaryWords])), g.count*q.rotaryWords)
				copy(rotDst, req.Rotary)
			}
			for p, emb := range req.Embeddings {
				w := m.ple.shape.embedding
				pleDst := unsafe.Slice((*float32)(unsafe.Pointer(&st.hostStaging[st.pleEmbOff[p]+g.offset*w])), g.count*w)
				copy(pleDst, emb)
			}
		}
		if err := routedCUDAError("upload draft batch staging",
			r.d.upload(st.alloc, unsafe.Pointer(&st.hostStaging[0]), uintptr(4*st.totalStageW))); err != nil {
			return err
		}

		// Backup pre-verify state for each group into alias-safe per-group backup slots.
		d := m.delta
		ds := d.shape
		convBytes := 4 * ds.historySize()
		idxSumBytes := 4 * m.indexed.idxWidth
		for gi, g := range groups {
			s := g.session
			recurBytes := 4 * ds.stateSize()
			if s.fp16Delta {
				recurBytes = 2 * ds.stateSize()
			}
			for l := range m.banks {
				if conv := s.state[l]; conv != 0 {
					if err := m.copyDevice(st.convBackup[gi][l], conv, convBytes, "backup draft batch DeltaNet conv"); err != nil {
						return err
					}
					if err := m.copyDevice(st.recurBackup[gi][l], conv+uint64(convBytes), recurBytes, "backup draft batch DeltaNet state"); err != nil {
						return err
					}
				} else if st.sparseIndexer && s.indexed.layers[l].idxSum != 0 {
					if err := m.copyDevice(st.idxSumBackup[gi][l], s.indexed.layers[l].idxSum, idxSumBytes, "backup draft batch idxSum"); err != nil {
						return err
					}
				}
			}
			if s.routed != nil && s.routed.bytes > 0 {
				if err := m.copyDevice(st.pleBackup[gi], s.routed.allocation, s.routed.bytes, "backup draft batch PLE"); err != nil {
					return err
				}
			}
		}

		statusAddr := st.alloc + uint64(4*st.controlOff)
		choicesAddr := statusAddr + 8
		inputAddr := st.alloc + uint64(4*st.inputOff)
		rotaryAddr := st.alloc + uint64(4*st.rotaryOff)

		// 1. Seed residual streams for ALL total tokens.
		const seedThreads = 128
		hidden32, streamW32 := int32(r.hidden), int32(q.streamWords)
		if err := r.gpuLaunch(f.seed, (int(streamW32)+seedThreads-1)/seedThreads, total, seedThreads,
			unsafe.Pointer(&inputAddr), unsafe.Pointer(&f.streams), unsafe.Pointer(&hidden32), unsafe.Pointer(&streamW32)); err != nil {
			return err
		}

		// 2. Single batched layer loop across all total tokens.
		pleIdx := 0
		var pendingUpdate uint64
		deferLast := mix.hasShortKernels(total)
		for layer := range m.banks {
			if pleIdx < len(q.pleLayers) && q.pleLayers[pleIdx] == layer {
				if pendingUpdate != 0 {
					if err := mix.injectBlock(r, f.streams, pendingUpdate, mix.injection, total); err != nil {
						return err
					}
					pendingUpdate = 0
				}
				pleEmbAddr := st.alloc + uint64(4*st.pleEmbOff[pleIdx])
				if err := m.enqueueDraftBatchPLE(st, layer, pleIdx, groups, total, pleEmbAddr); err != nil {
					return err
				}
				pleIdx++
			}
			if pendingUpdate != 0 {
				if err := mix.injectBeforeMix(r, mix.layers[layer][0], f.streams, pendingUpdate, total); err != nil {
					return err
				}
				pendingUpdate = 0
			} else {
				if err := mix.forward(r, mix.layers[layer][0], total, f.streams); err != nil {
					return err
				}
			}
			if anyDFlash && m.dflash != nil {
				if err := m.enqueueDFlashTapCopyLocked(layer, total, mix.mixed); err != nil {
					return err
				}
			}
			var update uint64
			if groups[0].session.state[layer] != 0 {
				if err := m.enqueueDraftBatchDeltaNet(st, layer, groups, total, mix.mixed); err != nil {
					return err
				}
				update = d.output
			} else {
				if err := m.enqueueDraftBatchIndexed(st, layer, groups, total, mix.mixed, rotaryAddr); err != nil {
					return err
				}
				update = m.indexed.output
			}
			if err := mix.injectBeforeMix(r, mix.layers[layer][1], f.streams, update, total); err != nil {
				return err
			}
			forked := r.decodeGraphs.canFork(r) && m.shared.canFork(layer, total)
			if forked {
				if err := r.decodeGraphs.fork(r, func() error {
					return m.shared.forwardStore(r, layer, total, mix.mixed)
				}); err != nil {
					return err
				}
			}
			if err := m.enqueueBatchRoutes(layer, total, normalize, mix.mixed, statusAddr); err != nil {
				return err
			}
			routes := total * r.topK
			tile := m.prefill.batchRouteTile(total)
			expertGroups := (routes + (tile-1)*min(m.numExperts, routes)) / tile
			if err := m.enqueuePrefillExpertsWithBias(layer, total, mix.mixed, expertGroups, f.active, !forked, forked); err != nil {
				return err
			}
			deferInject := (layer+1 < len(m.banks) && (pleIdx >= len(q.pleLayers) || q.pleLayers[pleIdx] != layer+1)) ||
				(deferLast && layer+1 == len(m.banks))
			if deferInject {
				pendingUpdate = m.prefill.out
			} else {
				if err := mix.injectBlock(r, f.streams, m.prefill.out, mix.injection, total); err != nil {
					return err
				}
				pendingUpdate = 0
			}
		}

		// 3. Final greedy readout for ALL total tokens.
		if deferLast && pendingUpdate != 0 {
			if err := mix.injectBeforeMix(r, m.greedyReadout, f.streams, pendingUpdate, total); err != nil {
				return err
			}
		} else {
			if pendingUpdate != 0 {
				if err := mix.injectBlock(r, f.streams, pendingUpdate, mix.injection, total); err != nil {
					return err
				}
			}
			if err := mix.forward(r, m.greedyReadout, total, f.streams); err != nil {
				return err
			}
		}
		for off := 0; off < total; off += st.logitCap {
			chunk := min(st.logitCap, total-off)
			inAddr := mix.mixed + uint64(4*off*r.hidden)
			quantized, qErr := d.quantizeInput(r, inAddr, r.hidden, chunk)
			if qErr != nil {
				return qErr
			}
			if err := d.project(r, m.vocabWeights, inAddr, st.logits, m.vocabRows, r.hidden, chunk, quantized); err != nil {
				return err
			}
			if err := m.enqueueVocabChoices(st.logits, st.partial, choicesAddr+uint64(8*off), chunk); err != nil {
				return err
			}
		}

		// 4. Download status + all greedy token readouts in ONE DtoH transfer.
		var control [2 + 2*residentBatchMaxTokens]int32
		if err := routedCUDAError("download draft batch readouts",
			r.d.download(unsafe.Pointer(&control[0]), st.alloc, uintptr(4*(2+2*total)))); err != nil {
			return err
		}
		if control[0] != decodeRouterOK {
			bad := int(control[0])
			return fmt.Errorf("CUDA draft batch router layer %d produced non-finite score for expert %d", bad/m.numExperts, bad%m.numExperts)
		}

		// 5. Per-group acceptance check, exact rollback/replay, and DFlash2 context commit.
		for gi, g := range groups {
			s := g.session
			accepted := make([]int32, 0, g.count)
			okReadout := true
			for i := range g.count {
				tok := control[2+2*(g.offset+i)]
				invalid := control[3+2*(g.offset+i)]
				if invalid != math.MaxInt32 || tok < 0 || int(tok) >= m.vocabRows {
					okReadout = false
					break
				}
				accepted = append(accepted, tok)
				if i == len(g.draft) || tok != g.draft[i] {
					break
				}
			}
			if !okReadout || len(accepted) == 0 {
				if err := m.restoreDraftBatchBackup(st, gi, g); err != nil {
					return err
				}
				r.stats.DraftRollbacks++
				continue
			}
			committed := len(accepted)
			if committed < g.count {
				if err := m.restoreDraftBatchBackup(st, gi, g); err != nil {
					return err
				}
				if err := m.replayDraftBatchPrefix(st, gi, g, committed, rotaryAddr); err != nil {
					return err
				}
				r.stats.DraftRollbacks++
				r.stats.DraftStateRollbacks++
			}
			s.advanceResidentPrefill(committed)
			if s.mtp != nil {
				s.mtp.anchored = false
			}
			if s.dflash != nil && m.dflash != nil {
				if err := m.commitDFlashContextAtOffset(s, g.offset, g.past, committed); err != nil {
					return err
				}
			}
			replies[gi] = accepted
			totalAccepted += committed - 1
		}
		return nil
	})
	if err != nil {
		for _, g := range groups {
			g.session.failed = true
		}
		r.mu.Unlock()
		return nil, err
	}
	if oomFallback {
		r.mu.Unlock()
		return m.verifyDraftBatchSerial(items)
	}

	elapsed := uint64(time.Since(started))
	r.stats.DraftBlocks += uint64(len(groups))
	r.stats.DraftInputTokens += uint64(total)
	r.stats.DraftAcceptedTokens += uint64(totalAccepted)
	r.stats.DraftNanos += elapsed
	batches := uint64(total * len(m.banks))
	r.stats.ExpertBatches += batches
	r.stats.ExpertEvaluations += batches * uint64(r.topK)
	r.stats.VocabHeadEvaluations += uint64(total)
	r.stats.VocabHeadGreedyEvaluations += uint64(total)
	r.mu.Unlock()
	return replies, nil
}

func (m *ResidentExperts) enqueueDraftBatchPLE(st *draftBatchState, layer, pleIdx int, groups []draftBatchGroup, total int, embedding uint64) error {
	r, p, f, mix := m.r, m.ple, m.prefillStack, m.residual
	shape, w := p.shape, p.layers[layer]
	projector := p.residentQ4Projector
	projector.quantized, projector.inputScales = f.quantized, f.scales
	q, err := projector.quantizeInput(r, embedding, shape.embedding, total)
	if err != nil {
		return err
	}
	keys, queries, value := mix.input, mix.gates, mix.mixed
	if err := projector.project(r, w.key, embedding, keys, shape.width(), shape.embedding, total, q); err != nil {
		return err
	}
	if err := projector.project(r, w.value, embedding, value, shape.hidden, shape.embedding, total, q); err != nil {
		return err
	}
	const threads = 128
	hidden, count := int32(shape.hidden), int32(shape.streams)
	if err := r.gpuLaunch(p.normalize, 2*shape.streams, total, threads,
		unsafe.Pointer(&keys), unsafe.Pointer(&f.streams), unsafe.Pointer(&queries),
		unsafe.Pointer(&w.keyNorm), unsafe.Pointer(&w.queryNorm),
		unsafe.Pointer(&hidden), unsafe.Pointer(&count), unsafe.Pointer(&w.epsilon)); err != nil {
		return err
	}
	invSqrt, avx := float32(1/math.Sqrt(float64(shape.hidden))), prefillAVXMode(shape.hidden)
	if err := r.gpuLaunch(f.pleGate, shape.streams, total, threads,
		unsafe.Pointer(&f.streams), unsafe.Pointer(&keys), unsafe.Pointer(&queries), unsafe.Pointer(&value),
		unsafe.Pointer(&w.convNorm), unsafe.Pointer(&hidden),
		unsafe.Pointer(&invSqrt), unsafe.Pointer(&w.epsilon), unsafe.Pointer(&avx)); err != nil {
		return err
	}
	width, ngram, kernel := int32(shape.width()), int32(shape.ngram), int32(shape.kernel)
	historyWidth := (kernel - 1) * ngram
	blocks := (shape.width() + threads - 1) / threads
	streamStride := uint64(4 * m.routedDecode.streamWords)
	keyStride := uint64(4 * shape.width())
	for gi, g := range groups {
		streamsG := f.streams + uint64(g.offset)*streamStride
		keysG := keys + uint64(g.offset)*keyStride
		history := g.session.routed.history[layer]
		if err := r.gpuLaunch(f.pleConv, blocks, g.count, threads,
			unsafe.Pointer(&streamsG), unsafe.Pointer(&keysG), unsafe.Pointer(&w.conv), unsafe.Pointer(&history),
			unsafe.Pointer(&width), unsafe.Pointer(&ngram), unsafe.Pointer(&kernel)); err != nil {
			return err
		}
		if history != 0 {
			n32 := int32(g.count)
			if err := r.gpuLaunch(f.pleHistory, blocks, 1, threads,
				unsafe.Pointer(&keysG), unsafe.Pointer(&history),
				unsafe.Pointer(&width), unsafe.Pointer(&historyWidth), unsafe.Pointer(&n32)); err != nil {
				return err
			}
		}
		words := int32(shape.width() * g.count)
		dst := st.pleWork[gi][pleIdx]
		if err := r.gpuLaunch(st.savePLE, (int(words)+threads-1)/threads, 1, threads,
			unsafe.Pointer(&keysG), unsafe.Pointer(&dst), unsafe.Pointer(&words)); err != nil {
			return err
		}
	}
	return nil
}

func (m *ResidentExperts) enqueueDraftBatchDeltaNet(st *draftBatchState, layer int, groups []draftBatchGroup, total int, input uint64) error {
	r, d := m.r, m.delta
	s := d.shape
	bank := d.layers[layer]
	if err := d.projectInputs(r, bank, total, input); err != nil {
		return err
	}
	const threads = 128
	qkvRows := int32(s.qkvRows())
	keys := int32(s.keyHeads)
	heads := int32(s.valueHeads)
	histBytes := uint64(4 * s.historySize())
	for gi, g := range groups {
		off := g.offset
		n := g.count
		qkvG := d.qkv + uint64(4*off*s.qkvRows())
		convOutG := d.convOut + uint64(4*off*s.qkvRows())
		aG := d.a + uint64(4*off*s.valueHeads)
		bG := d.b + uint64(4*off*s.valueHeads)
		dotG := d.dot + uint64(4*off*s.keyHeads)
		decayG := d.decay + uint64(4*off*s.valueHeads)
		betaG := d.beta + uint64(4*off*s.valueHeads)
		gatedG := d.gated + uint64(4*off*s.valueColumns())
		convState := g.session.state[layer]
		recurState := convState + histBytes
		count32 := int32(n)
		if n <= 3 {
			kernels := [...]uintptr{d.convQKGatesOne, d.convQKGatesPair, d.convQKGatesTriple}
			if err := r.gpuLaunch(kernels[n-1], s.keyHeads+s.valueHeads, 1, deltaHeadWidth,
				unsafe.Pointer(&qkvG), unsafe.Pointer(&convState), unsafe.Pointer(&bank.conv),
				unsafe.Pointer(&convOutG), unsafe.Pointer(&dotG), unsafe.Pointer(&aG), unsafe.Pointer(&bG),
				unsafe.Pointer(&bank.decayLog), unsafe.Pointer(&bank.timeBias), unsafe.Pointer(&decayG), unsafe.Pointer(&betaG),
				unsafe.Pointer(&keys), unsafe.Pointer(&heads), unsafe.Pointer(&qkvRows)); err != nil {
				return err
			}
		} else {
			channels := (s.qkvRows() + threads - 1) / threads
			if err := r.gpuLaunch(d.conv, channels, n, threads,
				unsafe.Pointer(&qkvG), unsafe.Pointer(&convState), unsafe.Pointer(&bank.conv),
				unsafe.Pointer(&convOutG), unsafe.Pointer(&qkvRows)); err != nil {
				return err
			}
			if err := r.gpuLaunch(d.history, channels, 1, threads,
				unsafe.Pointer(&qkvG), unsafe.Pointer(&convState), unsafe.Pointer(&qkvRows), unsafe.Pointer(&count32)); err != nil {
				return err
			}
			if err := r.gpuLaunch(d.queryKeyGates, s.keyHeads, n, deltaHeadWidth,
				unsafe.Pointer(&convOutG), unsafe.Pointer(&dotG), unsafe.Pointer(&aG), unsafe.Pointer(&bG),
				unsafe.Pointer(&bank.decayLog), unsafe.Pointer(&bank.timeBias), unsafe.Pointer(&decayG), unsafe.Pointer(&betaG),
				unsafe.Pointer(&keys), unsafe.Pointer(&heads), unsafe.Pointer(&qkvRows)); err != nil {
				return err
			}
		}
		recurKernel := d.recurrent
		if g.session.fp16Delta {
			recurKernel = d.recurrentFP16
		}
		if err := r.gpuLaunch(recurKernel, s.valueHeads*4, 1, 64,
			unsafe.Pointer(&convOutG), unsafe.Pointer(&dotG), unsafe.Pointer(&decayG), unsafe.Pointer(&betaG),
			unsafe.Pointer(&recurState), unsafe.Pointer(&gatedG),
			unsafe.Pointer(&keys), unsafe.Pointer(&heads), unsafe.Pointer(&qkvRows), unsafe.Pointer(&count32)); err != nil {
			return err
		}
		raw := int32(s.qkvRows() * n)
		keyW := int32(s.keyHeads * n)
		headW := int32(s.valueHeads * n)
		words := int(2*raw + keyW + 2*headW)
		dst := st.deltaWork[gi][layer]
		if err := r.gpuLaunch(st.saveDelta, (words+threads-1)/threads, 1, threads,
			unsafe.Pointer(&qkvG), unsafe.Pointer(&convOutG), unsafe.Pointer(&dotG), unsafe.Pointer(&decayG), unsafe.Pointer(&betaG),
			unsafe.Pointer(&dst), unsafe.Pointer(&raw), unsafe.Pointer(&keyW), unsafe.Pointer(&headW)); err != nil {
			return err
		}
	}
	if err := r.gpuLaunch(d.outputGate, s.valueHeads, total, deltaHeadWidth,
		unsafe.Pointer(&d.gated), unsafe.Pointer(&d.z), unsafe.Pointer(&bank.norm),
		unsafe.Pointer(&d.quantized), unsafe.Pointer(&d.inputScales),
		unsafe.Pointer(&bank.epsilon), unsafe.Pointer(&bank.silu), unsafe.Pointer(&heads)); err != nil {
		return err
	}
	return d.project(r, bank.output, d.gated, d.output, s.hidden, s.valueColumns(), total, true)
}

func (m *ResidentExperts) enqueueDraftBatchIndexed(st *draftBatchState, layer int, groups []draftBatchGroup, total int, input, rotaryAddr uint64) error {
	r, a := m.r, m.indexed
	s := a.shape
	al := a.layers[layer]
	if err := a.projectInputs(r, al, input, a.nextKey, a.nextValue, total); err != nil {
		return err
	}
	heads32, kvHeads32, width32, half32 := int32(s.heads), int32(s.kvHeads), int32(s.width), int32(s.rotaryHalf)
	splits := 1
	if total*s.heads*indexedAttentionDecodeSplits*(s.width+2) <= a.intermediateWords {
		splits = indexedAttentionDecodeSplits
	}
	splitMeta := a.intermediate + uint64(4*total*s.heads*splits*s.width)
	splits32 := int32(splits)
	scale := float32(1 / math.Sqrt(float64(s.width)))
	var devZero uint64

	hasIndexer := st.sparseIndexer && al.idxQK != 0
	if hasIndexer {
		outRows := int32((a.idxHeads + 1) * a.idxWidth)
		hidden32 := int32(s.hidden)
		if err := r.gpuLaunch(a.idxProject, (int(outRows)+3)/4, total, 128,
			unsafe.Pointer(&al.idxQK), unsafe.Pointer(&input), unsafe.Pointer(&a.idxQKOut),
			unsafe.Pointer(&outRows), unsafe.Pointer(&hidden32)); err != nil {
			return err
		}
	}

	rotStride := uint64(4 * m.routedDecode.rotaryWords)
	qStride := uint64(4 * 2 * s.heads * s.width) // query + gate interleaved per head (512 floats/head)
	kvNewStride := uint64(4 * s.stride())
	interStride := uint64(4 * s.heads * splits * s.width)
	metaStride := uint64(4 * s.heads * splits * 2)

	for gi, g := range groups {
		kv := g.session.indexed.layers[layer]
		kvFmt := g.session.indexed.kvFormat
		if kvFmt == "" {
			kvFmt = backend.RecurrentMoEKVFP32
		}
		kvMode := cudaKVMode(kvFmt)
		kvHeadBytes := int32(kvFmt.HeadBytes(s.width))
		past32, toks32 := int32(g.past), int32(g.count)

		queryG := a.query + uint64(g.offset)*qStride
		newKeysG := a.nextKey + uint64(g.offset)*kvNewStride
		newValsG := a.nextValue + uint64(g.offset)*kvNewStride
		rotG := rotaryAddr + uint64(g.offset)*rotStride
		interG := a.intermediate + uint64(g.offset)*interStride
		metaG := splitMeta + uint64(g.offset)*metaStride

		if err := r.gpuLaunch(a.kvPrepSingle, s.heads+s.kvHeads, g.count, 256,
			unsafe.Pointer(&queryG), unsafe.Pointer(&newKeysG), unsafe.Pointer(&newValsG),
			unsafe.Pointer(&al.queryNorm), unsafe.Pointer(&al.keyNorm), unsafe.Pointer(&rotG),
			unsafe.Pointer(&kv.keys), unsafe.Pointer(&kv.values),
			unsafe.Pointer(&devZero), unsafe.Pointer(&past32),
			unsafe.Pointer(&heads32), unsafe.Pointer(&kvHeads32), unsafe.Pointer(&width32), unsafe.Pointer(&half32),
			unsafe.Pointer(&al.epsilon), unsafe.Pointer(&kvMode), unsafe.Pointer(&kvHeadBytes)); err != nil {
			return err
		}

		var sparseFlag, idxBudget32, idxBlock32, idxBudgetBlocks32 int32
		if hasIndexer && kv.idxKeys != 0 && kv.idxSum != 0 {
			idxHeads32, idxWidth32 := int32(a.idxHeads), int32(a.idxWidth)
			idxBlock32, idxBudget32 = int32(a.idxBlock), int32(a.idxBudget)
			idxBudgetBlocks32 = int32(a.idxBudget / a.idxBlock)
			qkStrideBytes := uint64(4 * (a.idxHeads + 1) * a.idxWidth)
			qkG := a.idxQKOut + uint64(g.offset)*qkStrideBytes
			if err := m.copyDevice(st.idxQKWork[gi][layer], qkG, int(uint64(g.count)*qkStrideBytes), "save draft batch idxQK"); err != nil {
				return err
			}
			if err := r.gpuLaunch(a.idxUpdateSingle, 1, 1, 128,
				unsafe.Pointer(&qkG), unsafe.Pointer(&al.idxQNorm), unsafe.Pointer(&al.idxKNorm),
				unsafe.Pointer(&rotG), unsafe.Pointer(&a.invFreqDev), unsafe.Pointer(&kv.idxKeys), unsafe.Pointer(&kv.idxSum),
				unsafe.Pointer(&devZero), unsafe.Pointer(&past32), unsafe.Pointer(&toks32),
				unsafe.Pointer(&idxHeads32), unsafe.Pointer(&idxWidth32), unsafe.Pointer(&half32),
				unsafe.Pointer(&idxBlock32), unsafe.Pointer(&idxBudgetBlocks32), unsafe.Pointer(&al.epsilon)); err != nil {
				return err
			}
			if (g.past+g.count)/a.idxBlock > int(idxBudgetBlocks32) {
				sparseFlag = 1
				scoreStride32 := int32(a.idxScoreCap)
				var nullPtr, seqOff32 uint64
				maxBlocks := (g.past + g.count) / a.idxBlock
				gridX := min(128, max(1, (maxBlocks+255)/256))
				seqOff := int32(seqOff32)
				if err := r.gpuLaunch(a.idxScoreSingle, gridX, g.count, 256,
					unsafe.Pointer(&qkG), unsafe.Pointer(&kv.idxKeys), unsafe.Pointer(&devZero),
					unsafe.Pointer(&past32), unsafe.Pointer(&seqOff), unsafe.Pointer(&a.idxScores),
					unsafe.Pointer(&idxHeads32), unsafe.Pointer(&idxWidth32),
					unsafe.Pointer(&idxBlock32), unsafe.Pointer(&idxBudgetBlocks32), unsafe.Pointer(&scoreStride32)); err != nil {
					return err
				}
				if err := r.gpuLaunch(a.idxTopK, 1, g.count, 256,
					unsafe.Pointer(&a.idxScores), unsafe.Pointer(&nullPtr), unsafe.Pointer(&devZero),
					unsafe.Pointer(&past32), unsafe.Pointer(&seqOff), unsafe.Pointer(&a.idxSelBlocks),
					unsafe.Pointer(&idxBlock32), unsafe.Pointer(&idxBudgetBlocks32), unsafe.Pointer(&scoreStride32)); err != nil {
					return err
				}
			}
		}

		if err := r.gpuLaunch(a.sparseAttendSingle, s.heads*splits, g.count, 256,
			unsafe.Pointer(&queryG), unsafe.Pointer(&kv.keys), unsafe.Pointer(&kv.values), unsafe.Pointer(&a.idxSelBlocks),
			unsafe.Pointer(&interG), unsafe.Pointer(&metaG),
			unsafe.Pointer(&devZero), unsafe.Pointer(&past32),
			unsafe.Pointer(&heads32), unsafe.Pointer(&kvHeads32), unsafe.Pointer(&splits32), unsafe.Pointer(&scale),
			unsafe.Pointer(&kvMode), unsafe.Pointer(&kvHeadBytes),
			unsafe.Pointer(&sparseFlag), unsafe.Pointer(&idxBudget32), unsafe.Pointer(&idxBlock32), unsafe.Pointer(&idxBudgetBlocks32)); err != nil {
			return err
		}
	}
	if err := r.gpuLaunch(a.attendReduce, s.heads, total, 256,
		unsafe.Pointer(&a.query), unsafe.Pointer(&a.intermediate), unsafe.Pointer(&splitMeta),
		unsafe.Pointer(&a.quantized), unsafe.Pointer(&a.inputScales),
		unsafe.Pointer(&heads32), unsafe.Pointer(&splits32)); err != nil {
		return err
	}
	return a.project(r, al.output, a.intermediate, a.output, s.hidden, s.output(), total, true)
}

func (m *ResidentExperts) restoreDraftBatchBackup(st *draftBatchState, gi int, g draftBatchGroup) error {
	s := g.session
	convBytes := 4 * m.delta.shape.historySize()
	recurBytes := 4 * m.delta.shape.stateSize()
	if s.fp16Delta {
		recurBytes = 2 * m.delta.shape.stateSize()
	}
	idxSumBytes := 4 * m.indexed.idxWidth
	for l := range m.banks {
		if conv := s.state[l]; conv != 0 {
			if err := m.copyDevice(conv, st.convBackup[gi][l], convBytes, "restore draft batch DeltaNet conv"); err != nil {
				return err
			}
			if err := m.copyDevice(conv+uint64(convBytes), st.recurBackup[gi][l], recurBytes, "restore draft batch DeltaNet state"); err != nil {
				return err
			}
		} else if st.sparseIndexer && s.indexed.layers[l].idxSum != 0 {
			if err := m.copyDevice(s.indexed.layers[l].idxSum, st.idxSumBackup[gi][l], idxSumBytes, "restore draft batch idxSum"); err != nil {
				return err
			}
		}
	}
	if s.routed != nil && s.routed.bytes > 0 {
		if err := m.copyDevice(s.routed.allocation, st.pleBackup[gi], s.routed.bytes, "restore draft batch PLE"); err != nil {
			return err
		}
	}
	return nil
}

func (m *ResidentExperts) replayDraftBatchPrefix(st *draftBatchState, gi int, g draftBatchGroup, committed int, rotaryAddr uint64) error {
	r, d, ds := m.r, m.delta, m.delta.shape
	s := g.session
	const threads = 128
	count32 := int32(committed)
	rows32, keys32, heads32 := int32(ds.qkvRows()), int32(ds.keyHeads), int32(ds.valueHeads)
	convBytes := uint64(4 * ds.historySize())
	for l := range m.banks {
		if conv := s.state[l]; conv != 0 {
			qkv := st.deltaWork[gi][l]
			convolved := qkv + uint64(4*ds.qkvRows()*g.count)
			dot := convolved + uint64(4*ds.qkvRows()*g.count)
			decay := dot + uint64(4*ds.keyHeads*g.count)
			beta := decay + uint64(4*ds.valueHeads*g.count)
			recur := conv + convBytes
			if err := r.gpuLaunch(d.history, (ds.qkvRows()+threads-1)/threads, 1, threads,
				unsafe.Pointer(&qkv), unsafe.Pointer(&conv), unsafe.Pointer(&rows32), unsafe.Pointer(&count32)); err != nil {
				return err
			}
			recurKernel := d.recurrent
			if s.fp16Delta {
				recurKernel = d.recurrentFP16
			}
			if err := r.gpuLaunch(recurKernel, ds.valueHeads*4, 1, 64,
				unsafe.Pointer(&convolved), unsafe.Pointer(&dot), unsafe.Pointer(&decay), unsafe.Pointer(&beta),
				unsafe.Pointer(&recur), unsafe.Pointer(&d.gated),
				unsafe.Pointer(&keys32), unsafe.Pointer(&heads32), unsafe.Pointer(&rows32), unsafe.Pointer(&count32)); err != nil {
				return err
			}
		} else if st.sparseIndexer && m.indexed.layers[l].idxQK != 0 && s.indexed.layers[l].idxKeys != 0 && s.indexed.layers[l].idxSum != 0 {
			a, al, kv := m.indexed, m.indexed.layers[l], s.indexed.layers[l]
			var devZero uint64
			past32 := int32(g.past)
			idxHeads32, idxWidth32 := int32(a.idxHeads), int32(a.idxWidth)
			half32 := int32(a.shape.rotaryHalf)
			idxBlock32, idxBudgetBlocks32 := int32(a.idxBlock), int32(a.idxBudget/a.idxBlock)
			rotG := rotaryAddr + uint64(4*g.offset*m.routedDecode.rotaryWords)
			qkG := st.idxQKWork[gi][l]
			if err := r.gpuLaunch(a.idxUpdateSingle, 1, 1, 128,
				unsafe.Pointer(&qkG), unsafe.Pointer(&al.idxQNorm), unsafe.Pointer(&al.idxKNorm),
				unsafe.Pointer(&rotG), unsafe.Pointer(&a.invFreqDev), unsafe.Pointer(&kv.idxKeys), unsafe.Pointer(&kv.idxSum),
				unsafe.Pointer(&devZero), unsafe.Pointer(&past32), unsafe.Pointer(&count32),
				unsafe.Pointer(&idxHeads32), unsafe.Pointer(&idxWidth32), unsafe.Pointer(&half32),
				unsafe.Pointer(&idxBlock32), unsafe.Pointer(&idxBudgetBlocks32), unsafe.Pointer(&al.epsilon)); err != nil {
				return err
			}
		}
	}
	if m.ple != nil && len(m.routedDecode.pleLayers) > 0 {
		p := m.ple.shape
		width32, historyWidth32 := int32(p.width()), int32((p.kernel-1)*p.ngram)
		for pleIdx, layer := range m.routedDecode.pleLayers {
			history := s.routed.history[layer]
			if history == 0 {
				continue
			}
			src := st.pleWork[gi][pleIdx]
			if err := r.gpuLaunch(m.prefillStack.pleHistory, (p.width()+threads-1)/threads, 1, threads,
				unsafe.Pointer(&src), unsafe.Pointer(&history),
				unsafe.Pointer(&width32), unsafe.Pointer(&historyWidth32), unsafe.Pointer(&count32)); err != nil {
				return err
			}
		}
	}
	return nil
}

func (m *ResidentExperts) commitDFlashContextAtOffset(s *deltaNetDecodeSession, tapOff, startPos, tokens int) error {
	d, df := m.dflash, s.dflash
	if d == nil || df == nil || tokens <= 0 {
		return nil
	}
	r := m.r
	var ctrl [2]int32
	for off := 0; off < tokens; off += dflashCtxChunk {
		chunk := min(dflashCtxChunk, tokens-off)
		ctrl[0] = int32(startPos + off)
		ctrl[1] = int32(chunk)
		if err := routedCUDAError("upload DFlash2 batch context ctrl", r.d.upload(d.ctrlBuf+4, unsafe.Pointer(&ctrl[0]), 8)); err != nil {
			return err
		}
		if err := m.enqueueDFlashCommitContextLocked(s, tapOff+off, chunk, 1); err != nil {
			return err
		}
	}
	df.pos = startPos + tokens
	return nil
}
