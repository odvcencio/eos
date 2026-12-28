//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
	"sync"
	"time"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

var (
	activeShadowMu     sync.Mutex
	activeShadowOwners = make(map[*ResidentExperts]*deltaNetDecodeSession)
)

const residentVerifyLimit = backend.RecurrentMoEMaxDraftTokens + 1

type draftStateRegion struct {
	state, saved uint64
	bytes        int
}

type residentDraftState struct {
	allocation, control uint64
	logits, partial     uint64
	work                residentDraftWork
	stateRegions        []draftStateRegion
	pleRegions          []draftStateRegion
	shadowConv          []uint64
	shadowRecurrent     []uint64
	convStateBytes          int
	recurrentStateBytes     int
	pingPongEnabled         bool
	pingPongBank            int
	aliasedScratch          bool
	useBatchReadout         bool
	hostStaging             []float32
	bytes               int
	graphs                  [residentVerifyLimit + 1]uintptr
	shadowGraphs            [residentVerifyLimit + 1]uintptr
	pingPongGraph           uintptr
	pingPongRollbackGraph   uintptr
	pingPongRollbackWithMTP bool
	mtpCommitGraphs         [residentVerifyLimit + 1]uintptr
	rollbackGraphs          [residentVerifyLimit + 1][residentVerifyLimit]uintptr
	rollbackWithMTP         [residentVerifyLimit + 1][residentVerifyLimit]bool
	shadowRollbackGraphs    [residentVerifyLimit + 1][residentVerifyLimit]uintptr
	shadowRollbackWithMTP   [residentVerifyLimit + 1][residentVerifyLimit]bool
}

const (
	draftControlBankWord     = 2 + 2*residentVerifyLimit
	draftControlAlignedWords = (draftControlBankWord + 1 + 3) &^ 3
)

func align4Words(n int) int {
	return (n + 3) &^ 3
}

func (m *ResidentExperts) draftStagingLayout(n int) (inputOff, rotaryOff, pleOff, pleStride, totalWords int) {
	inputOff = draftControlAlignedWords
	rotaryOff = inputOff + align4Words(n*m.r.hidden)
	pleOff = rotaryOff + align4Words(n*m.routedDecode.rotaryWords)
	if m.ple != nil && len(m.routedDecode.pleLayers) != 0 {
		pleStride = align4Words(n * m.ple.shape.embedding)
		totalWords = pleOff + len(m.routedDecode.pleLayers)*pleStride
	} else {
		totalWords = pleOff
	}
	return
}

func (s *deltaNetDecodeSession) draftStagingAddresses(n int) (inputAddr, rotaryAddr uint64, pleAddrs []uint64) {
	m, v := s.model, s.draft
	inputOff, rotaryOff, pleOff, pleStride, _ := m.draftStagingLayout(n)
	inputAddr = v.control + uint64(4*inputOff)
	rotaryAddr = v.control + uint64(4*rotaryOff)
	if len(m.routedDecode.pleLayers) != 0 {
		pleAddrs = make([]uint64, len(m.routedDecode.pleLayers))
		for i := range pleAddrs {
			pleAddrs[i] = v.control + uint64(4*(pleOff+i*pleStride))
		}
	}
	return
}

func (s *deltaNetDecodeSession) uploadDraftStaging(n int, input, rotary []float32, embeddings [][]float32, upload []float32, bank int) error {
	m, v := s.model, s.draft
	inputOff, rotaryOff, pleOff, pleStride, totalWords := m.draftStagingLayout(n)
	buf := v.hostStaging[:totalWords]
	copy(buf[:len(upload)], upload)
	buf[draftControlBankWord] = math.Float32frombits(uint32(bank))
	copy(buf[inputOff:], input)
	if len(rotary) != 0 {
		copy(buf[rotaryOff:], rotary)
	}
	for i, x := range embeddings {
		copy(buf[pleOff+i*pleStride:], x)
	}
	return routedCUDAError("upload RecurrentMoE draft staging", m.r.d.upload(v.control, unsafe.Pointer(&buf[0]), uintptr(4*totalWords)))
}

// VerifyResidentDraft checks candidate tokens in order. A nil result lets the
// caller continue with ordinary decode, with the original device state intact.
func (s *deltaNetDecodeSession) VerifyResidentDraft(input, rotary []float32, embeddings [][]float32, draft []int32) ([]int32, error) {
	m := s.model
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if s.noDraft || !m.supportsBatchGraphsLocked() || m.greedyReadout.down == 0 || m.prefillStack == nil || s.routed == nil {
		return nil, nil
	}
	if len(draft) < 1 || len(draft) > backend.RecurrentMoEMaxDraftTokens {
		return nil, fmt.Errorf("invalid RecurrentMoE verification draft size")
	}
	n, err := s.validateResidentPrefill(input, rotary, embeddings)
	if err != nil {
		return nil, err
	}
	if n != len(draft)+1 {
		return nil, fmt.Errorf("RecurrentMoE verification input does not match the draft")
	}
	started := time.Now()
	var next [residentVerifyLimit]int32
	committed, evaluated, past, didOverlapCommit := 0, n, 0, false
	if err := r.withContext(func() error {
		if err := m.flushPendingDFlashLocked(); err != nil {
			return err
		}
		if s.draft == nil {
			if err := s.allocateResidentDraft(); err != nil || s.noDraft {
				return err
			}
		}
		v := s.draft
		past = s.indexedPosition()
		upload := []float32{math.Float32frombits(decodeRouterOK), math.Float32frombits(uint32(past))}
		if err := s.uploadDraftStaging(n, input, rotary, embeddings, upload, v.pingPongBank); err != nil {
			return err
		}
		if s.dflash != nil && m.dflash != nil && r.decodeGraphs.commitStream != 0 && os.Getenv("EOS_RECURRENT_MOE_DFLASH_NO_OVERLAP") != "1" {
			if s.dflash.pos != past {
				return fmt.Errorf("CUDA DFlash2 context pos %d != verify past %d", s.dflash.pos, past)
			}
			ctrl := [2]int32{int32(past), int32(n)}
			if err := routedCUDAError("upload overlapped DFlash2 commit ctrl", r.d.upload(m.dflash.ctrlBuf+4, unsafe.Pointer(&ctrl[0]), 8)); err != nil {
				return err
			}
			didOverlapCommit = true
		}
		if v.pingPongEnabled && ((n == 2) || (n >= 3 && v.work.base != 0 && m.delta != nil && m.delta.convShadow != 0 && m.delta.recurrentShadow != 0 && m.delta.historyBankPath != 0 && m.delta.recurrentBankPath != 0)) {
			flagAddr := v.control + uint64(4*draftControlBankWord)
			var g *uintptr
			if n == 2 {
				g = &v.pingPongGraph
			} else {
				g = &v.shadowGraphs[n]
			}
			if *g == 0 {
				exec, err := r.decodeGraphs.capture(r, func() error {
					if err := s.copyDraftRegions(v.pleRegions, false); err != nil {
						return err
					}
					return s.enqueueDraftReadoutsBank(n, flagAddr)
				})
				if err != nil {
					return err
				}
				*g = exec
			}
			if err := routedCUDAError("replay RecurrentMoE shadow draft graph", r.decodeGraphs.launch(*g, r.decodeGraphs.stream)); err != nil {
				return err
			}
			var result [2 + 2*residentVerifyLimit]int32
			if err := routedCUDAError("download RecurrentMoE draft readouts", r.d.download(unsafe.Pointer(&result[0]), v.control, uintptr(4*(2+2*n)))); err != nil {
				return err
			}
			if result[0] == decodeRouterOK {
				for i := range n {
					token, invalid := result[2+2*i], result[3+2*i]
					if invalid != math.MaxInt32 || token < 0 || int(token) >= m.vocabRows {
						committed = 0
						break
					}
					next[i], committed = token, i+1
					if i == len(draft) || token != draft[i] {
						break
					}
				}
			}
			inputAddr, rotaryAddr, _ := s.draftStagingAddresses(n)
			if committed == n {
				v.pingPongBank ^= 1
				return s.submitMTPCommit(past, n, inputAddr, rotaryAddr)
			}
			r.stats.DraftRollbacks++
			if committed == 0 {
				if err := s.copyDraftRegions(v.pleRegions, true); err != nil {
					return err
				}
				if err := s.syncPingPongToPrimary(); err != nil {
					return err
				}
				s.noDraft = true
				return nil
			}
			// committed in [1..n-1]: active DeltaNet bank STILL holds exact pre-verify state!
			if s.mtp != nil {
				if s.mtp.position != past {
					return fmt.Errorf("MTP target boundary is %d, want %d", s.mtp.position, past)
				}
				if s.mtp.position+committed-1 > s.mtp.capacity {
					return fmt.Errorf("MTP KV capacity exceeded")
				}
			}
			if n == 2 {
				if err := s.submitPingPongRollback(inputAddr, rotaryAddr); err != nil {
					return err
				}
			} else {
				if err := s.submitShadowRollback(n, committed, inputAddr, rotaryAddr); err != nil {
					return err
				}
			}
			r.stats.DraftStateRollbacks++
			if s.mtp != nil {
				s.mtp.position += committed - 1
				s.mtp.anchored = true
				r.stats.MTPPrimeTokens += uint64(committed - 1)
			}
			return nil
		}
		if err := s.syncPingPongToPrimary(); err != nil {
			return err
		}
		if v.graphs[n] == 0 {
			exec, err := r.decodeGraphs.capture(r, func() error {
				if err := s.copyDraftState(false); err != nil {
					return err
				}
				return s.enqueueDraftReadouts(n)
			})
			if err != nil {
				return err
			}
			v.graphs[n] = exec
		}
		if err := routedCUDAError("replay RecurrentMoE draft graph", r.decodeGraphs.launch(v.graphs[n], r.decodeGraphs.stream)); err != nil {
			return err
		}
		var result [2 + 2*residentVerifyLimit]int32
		if err := routedCUDAError("download RecurrentMoE draft readouts", r.d.download(unsafe.Pointer(&result[0]), v.control, uintptr(4*(2+2*n)))); err != nil {
			return err
		}
		if result[0] == decodeRouterOK {
			for i := range n {
				token, invalid := result[2+2*i], result[3+2*i]
				if invalid != math.MaxInt32 || token < 0 || int(token) >= m.vocabRows {
					committed = 0
					break
				}
				next[i], committed = token, i+1
				if i == len(draft) || token != draft[i] {
					break
				}
			}
		}
		inputAddr, rotaryAddr, pleAddrs := s.draftStagingAddresses(n)
		if committed == n {
			return s.submitMTPCommit(past, n, inputAddr, rotaryAddr)
		}
		// KV entries beyond the committed position are overwritten on the
		// next append. Recurrent and PLE histories must be restored first.
		r.stats.DraftRollbacks++
		if committed == 0 {
			if err := s.copyDraftState(true); err != nil {
				return err
			}
			s.noDraft = true
			return nil
		}
		if v.work.base != 0 {
			if s.mtp != nil {
				if s.mtp.position != past {
					return fmt.Errorf("MTP target boundary is %d, want %d", s.mtp.position, past)
				}
				if s.mtp.position+committed-1 > s.mtp.capacity {
					return fmt.Errorf("MTP KV capacity exceeded")
				}
			}
			if err := s.submitDraftPrefix(n, committed, inputAddr, rotaryAddr); err != nil {
				return err
			}
			r.stats.DraftStateRollbacks++
			if s.mtp != nil {
				s.mtp.position += committed - 1
				s.mtp.anchored = true
				r.stats.MTPPrimeTokens += uint64(committed - 1)
			}
			return nil
		}
		if err := s.copyDraftState(true); err != nil {
			return err
		}
		if err := r.uploadPrefillVectors(prefillVector{&v.control, upload[:1]}); err != nil {
			return err
		}
		if err := s.enqueueResidentPrefillWithInputs(committed, v.control, 0, inputAddr, rotaryAddr, pleAddrs, false); err != nil {
			return err
		}
		evaluated += committed
		if err := routedCUDAError("read RecurrentMoE replay status", r.d.download(unsafe.Pointer(&result[0]), v.control, 4)); err != nil {
			return err
		}
		if result[0] != decodeRouterOK {
			return fmt.Errorf("RecurrentMoE committed draft replay encountered a non-finite route")
		}
		return s.commitMTPWithInputs(past, committed, inputAddr, rotaryAddr)
	}); err != nil {
		s.failed = true
		return nil, err
	}
	if committed == 0 {
		return nil, nil
	}
	s.advanceResidentPrefill(committed)
	if s.dflash != nil && m.dflash != nil {
		if didOverlapCommit {
			s.dflash.pos = past + committed
			s.dflash.pendingCount = 0
			m.pendingDFlash = nil
		} else {
			s.dflash.pendingStart = past
			s.dflash.pendingCount = committed
			m.pendingDFlash = s
		}
	}
	elapsed := uint64(time.Since(started))
	r.stats.DraftBlocks++
	r.stats.DraftInputTokens += uint64(n)
	r.stats.DraftAcceptedTokens += uint64(committed - 1)
	r.stats.DraftNanos += elapsed
	if n == residentVerifyLimit {
		r.stats.DraftFiveBlocks++
		r.stats.DraftFiveNanos += elapsed
	}
	batches := uint64(evaluated * len(m.banks))
	r.stats.ExpertBatches += batches
	r.stats.ExpertEvaluations += batches * uint64(r.topK)
	r.stats.VocabHeadEvaluations += uint64(n)
	r.stats.VocabHeadGreedyEvaluations += uint64(n)
	return next[:committed], nil
}

// VerifyResidentDraftTree verifies a canonical 1-fork / 2-branch speculative draft tree
// in a single target forward pass without mutating active recurrent state until committed.
func (s *deltaNetDecodeSession) VerifyResidentDraftTree(input, rotary []float32, embeddings [][]float32, tree backend.RecurrentMoEDraftTree) ([]int32, error) {
	n := len(tree.Tokens)
	if n < 2 || n > residentVerifyLimit || len(tree.Parents) != n || len(tree.Depths) != n {
		return nil, fmt.Errorf("invalid RecurrentMoE draft tree size %d", n)
	}
	if tree.Parents[0] != -1 || tree.Depths[0] != 0 {
		return nil, fmt.Errorf("invalid RecurrentMoE draft tree root")
	}
	forkPos, bStart := -1, n
	for i := 1; i < n; i++ {
		p := int(tree.Parents[i])
		if p < 0 || p >= i || tree.Depths[i] != tree.Depths[p]+1 {
			return nil, fmt.Errorf("invalid RecurrentMoE draft tree node %d parent=%d depth=%d", i, p, tree.Depths[i])
		}
		if p != i-1 {
			if bStart != n {
				return nil, fmt.Errorf("RecurrentMoE draft tree supports at most 1 fork")
			}
			bStart = i
			forkPos = p
		}
	}
	if bStart == n {
		return s.VerifyResidentDraft(input, rotary, embeddings, tree.Tokens[1:])
	}

	m := s.model
	r := m.r
	r.mu.Lock()
	if s.noDraft || !m.supportsBatchGraphsLocked() || m.greedyReadout.down == 0 || m.prefillStack == nil || s.routed == nil {
		r.mu.Unlock()
		return nil, nil
	}
	// Sparse-indexer models fall back safely to linear Branch-A verification until indexer tree replay is wired.
	if s.indexed != nil && m.indexed != nil && m.indexed.sparseIndexer {
		hidden := r.hidden
		rotWords := 0
		if m.routedDecode != nil {
			rotWords = m.routedDecode.rotaryWords
		}
		var subPLE [][]float32
		if len(embeddings) != 0 && m.ple != nil {
			subPLE = make([][]float32, len(embeddings))
			pw := m.ple.shape.embedding
			for i, e := range embeddings {
				subPLE[i] = e[:bStart*pw]
			}
		}
		r.mu.Unlock()
		return s.VerifyResidentDraft(input[:bStart*hidden], rotary[:bStart*rotWords], subPLE, tree.Tokens[1:bStart])
	}
	defer r.mu.Unlock()
	if tokens, err := s.validateResidentPrefill(input, rotary, embeddings); err != nil {
		return nil, err
	} else if tokens != n {
		return nil, fmt.Errorf("RecurrentMoE tree verification input does not match tree size")
	}

	var treeMask, treeParents uint64
	for tok := range n {
		p := tree.Parents[tok]
		treeParents |= uint64(byte(p+1)) << uint(tok*8)
		cur := tok
		for cur >= 0 {
			treeMask |= uint64(1) << uint(tok*8+cur)
			if cur == 0 {
				break
			}
			cur = int(tree.Parents[cur])
		}
	}

	started := time.Now()
	var accepted [residentVerifyLimit]int32
	committed, past := 0, 0
	if err := r.withContext(func() error {
		if err := m.flushPendingDFlashLocked(); err != nil {
			return err
		}
		if s.draft == nil {
			if err := s.allocateResidentDraft(); err != nil || s.noDraft {
				return err
			}
		}
		v := s.draft
		hasTreeShadows := v.work.base != 0 && m.delta != nil && m.delta.convTree != 0 && m.delta.recurrentTree != 0
		if hasTreeShadows {
			for l, conv0 := range s.state {
				if conv0 != 0 && (l >= len(v.shadowConv) || v.shadowConv[l] == 0 || v.shadowRecurrent[l] == 0) {
					hasTreeShadows = false
					break
				}
			}
		}
		if !hasTreeShadows {
			return nil
		}
		if s.indexed != nil && m.indexed != nil && (m.indexed.attendTree == 0 || (m.indexed.shape.width == 256 && m.indexed.kvCompactPath == 0)) {
			return nil
		}
		past = s.indexedPosition()
		if s.indexed != nil && m.indexed != nil && past+n > s.indexed.capacity {
			newCap := min(m.indexed.shape.maxVisible, max(s.indexed.capacity*2, past+n))
			if err := s.growKVLocked(newCap); err != nil {
				return err
			}
		}
		upload := []float32{math.Float32frombits(decodeRouterOK), math.Float32frombits(uint32(past))}
		if err := s.uploadDraftStaging(n, input, rotary, embeddings, upload, v.pingPongBank); err != nil {
			return err
		}
		flagAddr := v.control + uint64(4*draftControlBankWord)
		s.overlapDFlashCommit = false
		if err := s.enqueueDraftReadoutsBodyTree(n, flagAddr, residentTreeForwardCfg{
			enabled:     true,
			past:        past,
			forkPos:     forkPos,
			bStart:      bStart,
			treeMask:    treeMask,
			treeParents: treeParents,
		}); err != nil {
			return err
		}
		var result [2 + 2*residentVerifyLimit]int32
		if err := routedCUDAError("download RecurrentMoE tree readouts", r.d.download(unsafe.Pointer(&result[0]), v.control, uintptr(4*(2+2*n)))); err != nil {
			return err
		}
		var packedNodes uint64
		needsCompact := false
		if result[0] == decodeRouterOK {
			cur := 0
			for committed < n {
				token, invalid := result[2+2*cur], result[3+2*cur]
				if invalid != math.MaxInt32 || token < 0 || int(token) >= m.vocabRows {
					committed = 0
					break
				}
				packedNodes |= uint64(byte(cur)) << uint(committed*8)
				if cur != committed {
					needsCompact = true
				}
				accepted[committed] = token
				committed++
				nextNode := -1
				for c := cur + 1; c < n; c++ {
					if tree.Parents[c] == int32(cur) && tree.Tokens[c] == token {
						nextNode = c
						break
					}
				}
				if nextNode < 0 {
					break
				}
				cur = nextNode
			}
		}
		if committed == 0 {
			r.stats.DraftRollbacks++
			s.noDraft = true
			return nil
		}
		if err := s.restoreDraftPrefixBankPath(n, committed, packedNodes, flagAddr); err != nil {
			return err
		}
		if needsCompact && s.indexed != nil && m.indexed != nil {
			rowBytes := m.indexed.shape.kvHeads * s.indexed.kvFormat.HeadBytes(m.indexed.shape.width)
			for _, kv := range s.indexed.layers {
				if kv.keys == 0 {
					continue
				}
				if err := m.indexed.compactKVPath(r, kv.keys, packedNodes, past, committed, rowBytes); err != nil {
					return err
				}
				if err := m.indexed.compactKVPath(r, kv.values, packedNodes, past, committed, rowBytes); err != nil {
					return err
				}
			}
		}
		if s.dflash != nil && m.dflash != nil {
			if needsCompact {
				if err := m.enqueueDFlashTapCompactPathLocked(packedNodes, committed); err != nil {
					return err
				}
			}
			s.dflash.pendingStart = past
			s.dflash.pendingCount = committed
			m.pendingDFlash = s
		}
		return nil
	}); err != nil {
		s.failed = true
		return nil, err
	}
	if committed == 0 {
		return nil, nil
	}
	s.advanceResidentPrefill(committed)
	elapsed := uint64(time.Since(started))
	r.stats.DraftBlocks++
	r.stats.DraftInputTokens += uint64(n)
	r.stats.DraftAcceptedTokens += uint64(committed - 1)
	r.stats.DraftNanos += elapsed
	batches := uint64(n * len(m.banks))
	r.stats.ExpertBatches += batches
	r.stats.ExpertEvaluations += batches * uint64(r.topK)
	r.stats.VocabHeadEvaluations += uint64(n)
	r.stats.VocabHeadGreedyEvaluations += uint64(n)
	return accepted[:committed], nil
}

type draftScratchWindow struct {
	addr  uint64
	bytes int
}

// draftScratchWindows returns unused high tails of prefill workspace buffers
// that are guaranteed untouched while VerifyResidentDraft runs with tokens <= residentVerifyLimit.
func (m *ResidentExperts) draftScratchWindows() []draftScratchWindow {
	if m.prefill == nil || m.prefill.tokens <= residentVerifyLimit {
		return nil
	}
	var out []draftScratchWindow
	addTail := func(base uint64, usedBytes, totalBytes int) {
		if base == 0 || totalBytes <= usedBytes {
			return
		}
		// Align start up to 4 KiB so DMA copies stay aligned with ample safety margin.
		start := (usedBytes + 4095) &^ 4095
		if avail := totalBytes - start; avail >= 65536 {
			out = append(out, draftScratchWindow{addr: base + uint64(start), bytes: avail})
		}
	}
	n := residentVerifyLimit
	b := m.prefill
	if m.residual != nil && m.residual.input != 0 {
		w := m.residual.hidden * m.residual.streams
		if m.delta != nil && m.delta.qkv == m.residual.input {
			w = max(w, m.delta.shape.qkvRows())
		}
		addTail(m.residual.input, 4*n*w, 4*m.residual.tokens*w)
	}
	if m.delta != nil && m.delta.qkv != 0 && (m.residual == nil || m.delta.qkv != m.residual.input) {
		addTail(m.delta.qkv, 4*n*m.delta.shape.qkvRows(), 4*m.delta.tokens*m.delta.shape.qkvRows())
	}
	if m.prefillStack != nil && m.prefillStack.streams != 0 && m.routedDecode != nil {
		w := m.routedDecode.streamWords
		addTail(m.prefillStack.streams, 4*n*w, 4*b.tokens*w)
	}
	if b.input != 0 {
		addTail(b.input, 4*n*m.r.hidden, 4*b.tokens*m.r.hidden)
	}
	if b.out != 0 {
		addTail(b.out, 4*n*m.r.hidden, 4*b.tokens*m.r.hidden)
	}
	if m.residual != nil && m.residual.mixed != 0 {
		addTail(m.residual.mixed, 4*n*m.residual.hidden, 4*m.residual.tokens*m.residual.hidden)
	}
	if m.residual != nil && m.residual.quantized != 0 {
		qWidth := max(m.residual.hidden*m.residual.streams, m.residual.rank)
		addTail(m.residual.quantized, n*qWidth, m.residual.tokens*qWidth)
	}
	if m.prefillStack != nil && len(m.prefillStack.pleInputs) != 0 && m.ple != nil {
		// VerifyResidentDraft reads PLE inputs from v.control staging, never from prefillStack.pleInputs.
		pleBytes := len(m.prefillStack.pleInputs) * 4 * align4Words(b.tokens*m.ple.shape.embedding)
		if pleBytes >= 65536 {
			out = append(out, draftScratchWindow{addr: m.prefillStack.pleInputs[0], bytes: pleBytes})
		}
	}
	if b.act != 0 {
		actTotal := 4 * max(b.tokens*m.r.hidden, b.tokens*m.r.topK*m.r.width)
		actUsed := 4 * max(n*m.r.hidden, n*m.r.topK*m.r.width)
		addTail(b.act, actUsed, actTotal)
	}
	if b.partial != 0 {
		// Find the lowest aliased sub-buffer inside b.partial (e.g. d.z or a.intermediate)
		// so we only use the guaranteed-untouched gap between offset 0's short prefix and that sub-buffer.
		limit := b.partial + uint64(4*b.scratchWords)
		for _, sub := range []uint64{
			func() uint64 { if m.delta != nil { return m.delta.z }; return 0 }(),
			func() uint64 { if m.delta != nil { return m.delta.gated }; return 0 }(),
			func() uint64 { if m.indexed != nil { return m.indexed.intermediate }; return 0 }(),
		} {
			if sub > b.partial && sub < limit {
				limit = sub
			}
		}
		used := 4 * n * m.r.topK * max(m.r.hidden, 2*m.r.width)
		if m.delta != nil {
			used = max(used, 4*n*m.delta.shape.qkvRows())
		}
		if m.indexed != nil {
			used = max(used, 4*n*2*m.indexed.shape.output())
		}
		if m.residual != nil {
			used = max(used, 4*n*m.residual.hidden*m.residual.streams)
		}
		addTail(b.partial, used, int(limit-b.partial))
		// Also reclaim the unused upper tails of sub-buffers aliased inside b.partial (d.z and d.gated),
		// preserving space for short DeltaNet buffers and FlashDecoding split-K attention partials.
		partialEnd := b.partial + uint64(4*b.scratchWords)
		if m.delta != nil && m.delta.z > b.partial && m.delta.z < partialEnd &&
			m.delta.gated > m.delta.z && m.delta.gated < partialEnd {
			splitKBytes := 0
			if m.indexed != nil {
				splitKBytes = 4 * n * indexedAttentionDecodeSplits * (m.indexed.shape.output() + 2*m.indexed.shape.heads)
			}
			zUsed := 4 * n * m.delta.shape.valueColumns()
			if m.indexed != nil && m.indexed.intermediate == m.delta.z {
				zUsed = max(zUsed, 4*n*m.indexed.shape.output(), splitKBytes)
			}
			gUsed := 4 * n * m.delta.shape.valueColumns()
			if m.indexed != nil && m.indexed.intermediate == m.delta.gated {
				gUsed = max(gUsed, 4*n*m.indexed.shape.output(), splitKBytes)
			}
			zEnd := int(m.delta.gated - m.delta.z)
			if m.indexed != nil && m.indexed.intermediate > m.delta.z && m.indexed.intermediate < m.delta.gated {
				zEnd = int(m.indexed.intermediate - m.delta.z)
			}
			addTail(m.delta.z, zUsed, zEnd)
			gEnd := int(partialEnd - m.delta.gated)
			if m.indexed != nil && m.indexed.intermediate > m.delta.gated && m.indexed.intermediate < partialEnd {
				gEnd = int(m.indexed.intermediate - m.delta.gated)
			}
			addTail(m.delta.gated, gUsed, gEnd)
		}
	}
	return out
}

func (s *deltaNetDecodeSession) allocateResidentDraft() error {
	m := s.model
	r := m.r
	_, _, _, _, stagingWords := m.draftStagingLayout(residentVerifyLimit)
	stagingBytes := 4 * stagingWords
	activeShadowMu.Lock()
	owner := activeShadowOwners[m]
	if owner != nil && (owner.model != m || owner.draft == nil || owner.allocation == 0 || !owner.draft.aliasedScratch || !slices.Contains(r.allocations, owner.draft.allocation)) {
		owner = nil
		delete(activeShadowOwners, m)
	}
	allowAlias := owner == nil || owner == s
	activeShadowMu.Unlock()
	var windows []draftScratchWindow
	if allowAlias {
		windows = m.draftScratchWindows()
	}
	usedAlias := false
	convStateBytes, recurrentStateBytes := 0, 0
	if m.delta != nil {
		convStateBytes = 4 * m.delta.shape.historySize()
		recurElemBytes := 4
		if s.fp16Delta {
			recurElemBytes = 2
		}
		recurrentStateBytes = recurElemBytes * m.delta.shape.stateSize()
	}
	// Choose the window that loses the fewest recurrentStateBytes slots (breaking ties by smallest remainder)
	// so work + logits + all 30 DeltaNet shadow states pack cleanly into existing prefill scratch tails.
	takeContiguous := func(need int) uint64 {
		if need == 0 {
			return 0
		}
		aligned := (need + 15) &^ 15
		best := -1
		bestLoss := math.MaxInt
		bestRem := math.MaxInt
		for i := range windows {
			if windows[i].bytes < need {
				continue
			}
			consume := min(aligned, windows[i].bytes)
			rem := windows[i].bytes - consume
			loss := 0
			if recurrentStateBytes > 0 {
				loss = windows[i].bytes/recurrentStateBytes - rem/recurrentStateBytes
			}
			if loss < bestLoss || (loss == bestLoss && rem < bestRem) {
				best = i
				bestLoss = loss
				bestRem = rem
			}
		}
		if best < 0 {
			return 0
		}
		addr := windows[best].addr
		consume := min(aligned, windows[best].bytes)
		windows[best].addr += uint64(consume)
		windows[best].bytes -= consume
		usedAlias = true
		return addr
	}
	work := m.newResidentDraftWork(s.state)
	workBytes := 4 * (work.deltaCount*work.deltaWords + len(m.routedDecode.pleLayers)*work.pleWords)
	aliasedWork := takeContiguous(workBytes)

	useBatchReadout := m.residual.hasShortKernels(residentVerifyLimit)
	useTC8Greedy := useBatchReadout && m.delta != nil && m.delta.projectTC8 != 0 && m.vocabGreedyTC8 != 0 && m.vocabWeights&7 == 0 && m.delta.quantized&15 == 0
	logitBytes := 0
	partialBytes := 0
	if useBatchReadout {
		partialBytes = 128 * 3 * 4 * residentVerifyLimit
		if !useTC8Greedy {
			logitBytes = 4 * m.vocabRows * residentVerifyLimit
		}
	}
	aliasedPartials := takeContiguous(logitBytes + partialBytes)

	// Pack each DeltaNet layer's recurrent state (2 MiB) and conv history (96 KiB) separately
	// into prefill workspace tails so 100% of layers fit with zero extra VRAM allocation,
	// powering both zero-copy n=2 ping-pong and n>=3 snapshots.
	type srcSpan struct {
		addr   uint64
		bytes  int
		isPLE  bool
		isConv bool
		layer  int
	}
	shadowConv := make([]uint64, len(s.state))
	shadowRecurrent := make([]uint64, len(s.state))
	var regions []draftStateRegion
	var pleRegions []draftStateRegion
	var allocSpans []srcSpan
	for layer, addr := range s.state {
		if addr == 0 {
			continue
		}
		recurAddr := addr + uint64(convStateBytes)
		if dst := takeContiguous(recurrentStateBytes); dst != 0 {
			shadowRecurrent[layer] = dst
			regions = append(regions, draftStateRegion{state: recurAddr, saved: dst, bytes: recurrentStateBytes})
		} else {
			allocSpans = append(allocSpans, srcSpan{addr: recurAddr, bytes: recurrentStateBytes, layer: layer})
		}
	}
	for layer, addr := range s.state {
		if addr == 0 {
			continue
		}
		if dst := takeContiguous(convStateBytes); dst != 0 {
			shadowConv[layer] = dst
			regions = append(regions, draftStateRegion{state: addr, saved: dst, bytes: convStateBytes})
		} else {
			allocSpans = append(allocSpans, srcSpan{addr: addr, bytes: convStateBytes, isConv: true, layer: layer})
		}
	}
	// Pack PLE / routed history (tiny ~0.29 MiB) separately so ping-pong only copies PLE!
	if s.routed != nil && s.routed.bytes > 0 {
		off := 0
		for off < s.routed.bytes {
			placed := false
			for i := range windows {
				if windows[i].bytes > 0 {
					take := min(s.routed.bytes-off, windows[i].bytes)
					reg := draftStateRegion{state: s.routed.allocation + uint64(off), saved: windows[i].addr, bytes: take}
					regions = append(regions, reg)
					pleRegions = append(pleRegions, reg)
					off += take
					windows[i].addr += uint64(take)
					windows[i].bytes -= take
					usedAlias = true
					placed = true
					break
				}
			}
			if !placed {
				allocSpans = append(allocSpans, srcSpan{addr: s.routed.allocation + uint64(off), bytes: s.routed.bytes - off, isPLE: true})
				break
			}
		}
	}
	stateBytes := 0
	for _, sp := range allocSpans {
		stateBytes += (sp.bytes + 15) &^ 15
	}
	v := &residentDraftState{work: work, shadowConv: shadowConv, shadowRecurrent: shadowRecurrent,
		convStateBytes: convStateBytes, recurrentStateBytes: recurrentStateBytes,
		aliasedScratch:  usedAlias,
		useBatchReadout: useBatchReadout, hostStaging: make([]float32, stagingWords), bytes: stateBytes + stagingBytes}
	if partialBytes != 0 && aliasedPartials == 0 {
		v.bytes += logitBytes + partialBytes
	}
	const cudaOutOfMemory = 2
	baseBytes := v.bytes
	if aliasedWork == 0 {
		v.bytes += workBytes
	}
	code := r.d.alloc(&v.allocation, uintptr(v.bytes))
	if code == cudaOutOfMemory && aliasedWork == 0 {
		v.bytes = baseBytes
		code = r.d.alloc(&v.allocation, uintptr(v.bytes))
	}
	if code == cudaOutOfMemory {
		s.noDraft = true
		return nil
	}
	if err := routedCUDAError("allocate RecurrentMoE draft snapshot", code); err != nil {
		return err
	}
	savedAddr := v.allocation
	for _, sp := range allocSpans {
		reg := draftStateRegion{state: sp.addr, saved: savedAddr, bytes: sp.bytes}
		regions = append(regions, reg)
		if sp.isPLE {
			pleRegions = append(pleRegions, reg)
		} else if sp.isConv && sp.bytes == convStateBytes {
			v.shadowConv[sp.layer] = savedAddr
		} else if !sp.isConv && sp.bytes == recurrentStateBytes {
			v.shadowRecurrent[sp.layer] = savedAddr
		}
		savedAddr += uint64((sp.bytes + 15) &^ 15)
	}
	v.stateRegions = regions
	v.pleRegions = pleRegions
	if aliasedWork != 0 {
		v.work.base = aliasedWork
	} else if v.bytes > baseBytes {
		v.work.base = v.allocation + uint64(baseBytes)
	}
	if v.work.base != 0 {
		if err := r.loadPrefillKernels(prefillKernel{"eos_rmoe_save_draft_delta", &v.work.saveDelta},
			prefillKernel{"eos_rmoe_save_draft_ple", &v.work.savePLE}); err != nil {
			return errors.Join(err, routedCUDAError("free incomplete RecurrentMoE draft snapshot", r.d.free(v.allocation)))
		}
	}
	// Enable zero-copy ping-pong and shadow-bank speculative verify whenever all active
	// DeltaNet shadow conv + recurrent states are allocated (whether aliased in prefill scratch
	// tails or allocated in v.allocation on 40-layer models).
	allShadowReady := recurrentStateBytes > 0 && s.allocation != 0
	for layer, addr := range s.state {
		if addr != 0 && (v.shadowConv[layer] == 0 || v.shadowRecurrent[layer] == 0) {
			allShadowReady = false
			break
		}
	}
	if os.Getenv("EOS_RECURRENT_MOE_PING_PONG") != "0" && allShadowReady && v.work.base != 0 && m.delta != nil && m.delta.convPairSplit != 0 && m.delta.recurrentPairSplit != 0 {
		v.pingPongEnabled = true
	}
	v.control = v.allocation + uint64(stateBytes)
	if partialBytes != 0 {
		base := aliasedPartials
		if base == 0 {
			base = v.control + uint64(stagingBytes)
		}
		if logitBytes != 0 {
			v.logits = base
			v.partial = v.logits + uint64(logitBytes)
		} else {
			v.partial = base
		}
	}
	r.allocations = append(r.allocations, v.allocation)
	r.stats.TotalDeviceBufferBytes += uint64(v.bytes)
	s.draft = v
	if v.aliasedScratch {
		activeShadowMu.Lock()
		activeShadowOwners[m] = s
		activeShadowMu.Unlock()
	}
	return nil
}

func (s *deltaNetDecodeSession) copyDraftRegions(regions []draftStateRegion, restore bool) error {
	r := s.model.r
	for _, region := range regions {
		if region.bytes == 0 {
			continue
		}
		dst, src := region.saved, region.state
		if restore {
			dst, src = src, dst
		}
		if r.launchStream != 0 && r.d.copyAsync != nil {
			if err := routedCUDAError("copy RecurrentMoE draft boundary async", r.d.copyAsync(dst, src, uintptr(region.bytes), r.launchStream)); err != nil {
				return err
			}
		} else {
			if err := routedCUDAError("copy RecurrentMoE draft boundary", r.d.copy(dst, src, uintptr(region.bytes))); err != nil {
				return err
			}
		}
	}
	return nil
}

func (s *deltaNetDecodeSession) copyDraftState(restore bool) error {
	return s.copyDraftRegions(s.draft.stateRegions, restore)
}

func (s *deltaNetDecodeSession) syncPingPongToPrimary() error {
	v := s.draft
	if v == nil || v.pingPongBank == 0 {
		return nil
	}
	r := s.model.r
	for layer, primary := range s.state {
		if primary == 0 || layer >= len(v.shadowConv) || v.shadowConv[layer] == 0 || v.shadowRecurrent[layer] == 0 {
			continue
		}
		if err := routedCUDAError("sync ping-pong DeltaNet conv", r.d.copy(primary, v.shadowConv[layer], uintptr(v.convStateBytes))); err != nil {
			return err
		}
		if err := routedCUDAError("sync ping-pong DeltaNet recurrent", r.d.copy(primary+uint64(v.convStateBytes), v.shadowRecurrent[layer], uintptr(v.recurrentStateBytes))); err != nil {
			return err
		}
	}
	v.pingPongBank = 0
	return nil
}

func (s *deltaNetDecodeSession) enqueueDraftReadouts(n int) error {
	return s.enqueueDraftReadoutsBank(n, 0)
}

func (s *deltaNetDecodeSession) enqueueDraftReadoutsBank(n int, pingPongFlagAddr uint64) error {
	m := s.model
	r := m.r
	overlap := s.dflash != nil && m.dflash != nil && r.decodeGraphs.canForkCommit(r) && os.Getenv("EOS_RECURRENT_MOE_DFLASH_NO_OVERLAP") != "1"
	s.overlapDFlashCommit = overlap
	defer func() { s.overlapDFlashCommit = false }()
	if err := s.enqueueDraftReadoutsBody(n, pingPongFlagAddr); err != nil {
		return err
	}
	if overlap {
		return r.decodeGraphs.joinCommit()
	}
	return nil
}

func (s *deltaNetDecodeSession) enqueueDraftReadoutsBody(n int, pingPongFlagAddr uint64) error {
	return s.enqueueDraftReadoutsBodyTree(n, pingPongFlagAddr, residentTreeForwardCfg{})
}

func (s *deltaNetDecodeSession) enqueueDraftReadoutsBodyTree(n int, pingPongFlagAddr uint64, tree residentTreeForwardCfg) error {
	m, v := s.model, s.draft
	inputAddr, rotaryAddr, pleAddrs := s.draftStagingAddresses(n)
	deferLast := v.useBatchReadout && m.residual.hasShortKernels(n)
	if err := s.enqueueResidentPrefillWithInputsBankTree(n, v.control, v.control+4, inputAddr, rotaryAddr, pleAddrs, deferLast, pingPongFlagAddr, tree); err != nil {
		return err
	}
	if v.useBatchReadout {
		r, mix, weights := m.r, m.residual, m.greedyReadout
		if deferLast {
			if err := mix.injectBeforeMix(r, weights, m.prefillStack.streams, m.prefill.out, n); err != nil {
				return err
			}
		} else {
			if err := mix.forwardShortDown(r, weights, n, m.prefillStack.streams); err != nil {
				return err
			}
			if err := mix.finishBlock(r, weights, n); err != nil {
				return err
			}
		}
		if n >= 2 && m.delta != nil && m.delta.projectTC8 != 0 && m.vocabGreedyTC8 != 0 && m.vocabWeights&7 == 0 && m.delta.quantized&15 == 0 {
			quantized, qErr := m.delta.quantizeInput(r, mix.mixed, r.hidden, n)
			if qErr != nil {
				return qErr
			}
			if quantized {
				return m.enqueueVocabGreedyTC8(m.delta.quantized, m.delta.inputScales, v.partial, v.control+8, n)
			}
		}
		if v.logits == 0 {
			return fmt.Errorf("CUDA draft readout logits buffer unavailable")
		}
		if n >= 4 && m.delta != nil {
			quantized, qErr := m.delta.quantizeInput(r, mix.mixed, r.hidden, n)
			if qErr != nil {
				return qErr
			}
			if quantized {
				if err := m.delta.project(r, m.vocabWeights, mix.mixed, v.logits, m.vocabRows, r.hidden, n, true); err != nil {
					return err
				}
				return m.enqueueVocabChoices(v.logits, v.partial, v.control+8, n)
			}
		}
		const group = backend.RoutedQ4GroupSize
		rounded := m.prefill.inputRot
		if err := r.gpuLaunch(m.vocabRound, r.hidden/group, n, 32, unsafe.Pointer(&mix.mixed), unsafe.Pointer(&rounded)); err != nil {
			return err
		}
		rows, cols, count := int32(m.vocabRows), int32(r.hidden), int32(n)
		project := m.vocabShort
		if n == 2 {
			project = m.vocabPair
		} else if n == 3 {
			project = m.vocabTriple
		}
		if err := r.gpuLaunch(project, (int(rows)+3)/4, 1, 128, unsafe.Pointer(&m.vocabWeights), unsafe.Pointer(&rounded),
			unsafe.Pointer(&v.logits), unsafe.Pointer(&rows), unsafe.Pointer(&cols), unsafe.Pointer(&count)); err != nil {
			return err
		}
		return m.enqueueVocabChoices(v.logits, v.partial, v.control+8, n)
	}
	width := m.routedDecode.streamWords * 4
	for i := range n {
		if err := m.enqueueGreedyReadout(m.prefillStack.streams+uint64(i*width), v.control+uint64(8+i*8)); err != nil {
			return err
		}
	}
	return nil
}

func (s *deltaNetDecodeSession) submitMTPCommit(past, n int, inputAddr, rotaryAddr uint64) error {
	if s.mtp == nil {
		return nil
	}
	if s.mtp.position != past {
		return fmt.Errorf("MTP target boundary is %d, want %d", s.mtp.position, past)
	}
	if s.mtp.position+n-1 > s.mtp.capacity {
		return fmt.Errorf("MTP KV capacity exceeded")
	}
	r, v := s.model.r, s.draft
	graph := &v.mtpCommitGraphs[n]
	if *graph == 0 {
		exec, err := r.decodeGraphs.capture(r, func() error {
			return s.enqueueAnchorMTPGraph(n, inputAddr, rotaryAddr, v.control+4)
		})
		if err != nil {
			return err
		}
		*graph = exec
	}
	if err := routedCUDAError("replay RecurrentMoE MTP commit graph", r.decodeGraphs.launch(*graph, r.decodeGraphs.stream)); err != nil {
		return err
	}
	s.mtp.position += n - 1
	s.mtp.anchored = true
	r.stats.MTPPrimeTokens += uint64(n - 1)
	return nil
}

func (s *deltaNetDecodeSession) submitDraftPrefix(tokens, committed int, inputAddr, rotaryAddr uint64) error {
	r, v := s.model.r, s.draft
	graph := &v.rollbackGraphs[tokens][committed]
	wantMTP := s.mtp != nil
	if *graph != 0 && v.rollbackWithMTP[tokens][committed] != wantMTP {
		if err := r.decodeGraphs.release(*graph); err != nil {
			return err
		}
		*graph = 0
	}
	if *graph == 0 {
		exec, err := r.decodeGraphs.capture(r, func() error {
			if err := s.copyDraftState(true); err != nil {
				return err
			}
			if err := s.restoreDraftPrefix(tokens, committed); err != nil {
				return err
			}
			if wantMTP {
				return s.enqueueAnchorMTPGraph(committed, inputAddr, rotaryAddr, v.control+4)
			}
			return nil
		})
		if err != nil {
			return err
		}
		*graph = exec
		v.rollbackWithMTP[tokens][committed] = wantMTP
	}
	return routedCUDAError("replay RecurrentMoE draft rollback graph", r.decodeGraphs.launch(*graph, r.decodeGraphs.stream))
}

func (s *deltaNetDecodeSession) submitPingPongRollback(inputAddr, rotaryAddr uint64) error {
	r, v := s.model.r, s.draft
	wantMTP := s.mtp != nil
	if v.pingPongRollbackGraph != 0 && v.pingPongRollbackWithMTP != wantMTP {
		if err := r.decodeGraphs.release(v.pingPongRollbackGraph); err != nil {
			return err
		}
		v.pingPongRollbackGraph = 0
	}
	if v.pingPongRollbackGraph == 0 {
		exec, err := r.decodeGraphs.capture(r, func() error {
			if err := s.copyDraftRegions(v.pleRegions, true); err != nil {
				return err
			}
			if err := s.restoreDraftPLEPrefix(1); err != nil {
				return err
			}
			if wantMTP {
				return s.enqueueAnchorMTPGraph(1, inputAddr, rotaryAddr, v.control+4)
			}
			return nil
		})
		if err != nil {
			return err
		}
		v.pingPongRollbackGraph = exec
		v.pingPongRollbackWithMTP = wantMTP
	}
	return routedCUDAError("replay RecurrentMoE ping-pong rollback graph", r.decodeGraphs.launch(v.pingPongRollbackGraph, r.decodeGraphs.stream))
}

func (s *deltaNetDecodeSession) submitShadowRollback(tokens, committed int, inputAddr, rotaryAddr uint64) error {
	r, v := s.model.r, s.draft
	graph := &v.shadowRollbackGraphs[tokens][committed]
	wantMTP := s.mtp != nil
	if *graph != 0 && v.shadowRollbackWithMTP[tokens][committed] != wantMTP {
		if err := r.decodeGraphs.release(*graph); err != nil {
			return err
		}
		*graph = 0
	}
	if *graph == 0 {
		flagAddr := v.control + uint64(4*draftControlBankWord)
		const linearPackedNodes uint64 = 0x0706050403020100
		exec, err := r.decodeGraphs.capture(r, func() error {
			if err := s.copyDraftRegions(v.pleRegions, true); err != nil {
				return err
			}
			if err := s.restoreDraftPrefixBankPath(tokens, committed, linearPackedNodes, flagAddr); err != nil {
				return err
			}
			if wantMTP {
				return s.enqueueAnchorMTPGraph(committed, inputAddr, rotaryAddr, v.control+4)
			}
			return nil
		})
		if err != nil {
			return err
		}
		*graph = exec
		v.shadowRollbackWithMTP[tokens][committed] = wantMTP
	}
	return routedCUDAError("replay RecurrentMoE shadow rollback graph", r.decodeGraphs.launch(*graph, r.decodeGraphs.stream))
}

func (s *deltaNetDecodeSession) closeResidentDraft() error {
	r, v := s.model.r, s.draft
	var err error
	release := func(graph *uintptr) {
		if *graph != 0 {
			if releaseErr := r.decodeGraphs.release(*graph); releaseErr != nil {
				err = errors.Join(err, releaseErr)
			} else {
				*graph = 0
			}
		}
	}
	for n := range v.graphs {
		release(&v.graphs[n])
		release(&v.shadowGraphs[n])
		release(&v.mtpCommitGraphs[n])
		for committed := 1; committed < n; committed++ {
			release(&v.rollbackGraphs[n][committed])
			release(&v.shadowRollbackGraphs[n][committed])
		}
	}
	release(&v.pingPongGraph)
	release(&v.pingPongRollbackGraph)
	if err == nil {
		err = r.freePrefillBuffer(v.allocation, v.bytes)
		if err == nil {
			if v.aliasedScratch {
				activeShadowMu.Lock()
				if activeShadowOwners[s.model] == s {
					delete(activeShadowOwners, s.model)
				}
				activeShadowMu.Unlock()
			}
			s.draft = nil
		}
	}
	return err
}
