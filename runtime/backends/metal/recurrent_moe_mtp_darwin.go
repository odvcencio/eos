//go:build darwin && cgo

package metal

import (
	"fmt"
	"math"
	"time"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

type mtlMTP struct {
	hidden, embedding         *mtlBuf
	hiddenNorm, embeddingNorm *mtlBuf
	attention                 mtlIndexedLayer
	attentionMix              mtlMixLayer
	expertMix                 mtlMixLayer
	outputMix                 mtlMixLayer
	shared                    mtlSharedLayer
	router                    *mtlBuf
	banks                     [2]*mtlBuf
	normalize                 uint32
}

type mtlMTPSession struct {
	kvBuf        *mtlBuf // [2 * kvPlaneBytes] private (K at 0, V at kvPlaneBytes)
	kvPlaneBytes int
	kvRowBytes   int
	kvCap        int
	kvFormat     backend.RecurrentMoEKVFormat

	idxKeysBuf  *mtlBuf // FP16 block keys [(kvCap/idxBlock) * idxWidth * 2]
	idxKeysSize int
	idxSumBuf   *mtlBuf // FP32 running block sum [idxWidth]
	idxSumSave  *mtlBuf // FP32 snapshot after verified root step (for multi-step MTP rollback)
	dirtyIdxSum bool

	anchorBuf        *mtlBuf // [streams * hidden] private
	anchorRotBuf     *mtlBuf // [2 * rotaryHalf] private
	rawBuf           *mtlBuf // [streams * hidden] private (post-MTP-MoE streams for step >= 1)
	bridgeEmbBuf     *mtlBuf // [hidden] shared (zero-copy single-token bridge/draft embedding upload)
	draftRotBuf      *mtlBuf // [2 * rotaryHalf] shared (zero-copy draft rotary upload)
	primePosBuf      *mtlBuf // [maxPrefill] uint32 shared (isolated prime positions for fused anchor+draft CB)
	primeBlockRotBuf *mtlBuf // [maxPrefill * 2 * rotaryHalf] shared (isolated prime block rotary)

	position      int
	next          int
	pendingCommit int // >0 => m.streamsBuf/inputStage/rotaryStage hold uncommitted target tokens to fuse into next DraftResidentMTP
	anchored      bool
}

func (m *RecurrentMoEResident) LoadRecurrentMoEMTP(w backend.RecurrentMoEMTPWeights, read backend.ExpertBankReader) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return fmt.Errorf("Metal RecurrentMoE resident workspace is closed")
	}
	if m.mtp != nil {
		return fmt.Errorf("Metal RecurrentMoE MTP is already loaded")
	}
	if read == nil || m.tq3Mode == 0 || m.vocabBuf == nil || m.hidden <= 0 || m.streams <= 0 {
		return fmt.Errorf("Metal RecurrentMoE MTP requires initialized TQ3 resident decoder and vocab head")
	}
	hidden := m.hidden
	width := hidden * m.streams
	at := w.Attention
	if at.Heads != m.idxShape.heads || at.KVHeads != m.idxShape.kvHeads ||
		at.Width != m.idxShape.width || at.RotaryHalf != m.idxShape.rotaryHalf ||
		len(at.QueryNorm) != at.Width || len(at.KeyNorm) != at.Width ||
		len(w.HiddenNorm) != width || len(w.EmbeddingNorm) != hidden {
		return fmt.Errorf("Metal RecurrentMoE MTP attention or embedding geometry differs from target")
	}
	matrixBytes := 2 * hidden * m.sharedWidth
	if w.Shared.Width != m.sharedWidth || len(w.Shared.Gate) != matrixBytes || len(w.Shared.Up) != matrixBytes ||
		len(w.Shared.Down) != matrixBytes || len(w.Shared.Score) != 2*hidden || len(w.Router) != 2*hidden*m.numExperts {
		return fmt.Errorf("Metal RecurrentMoE MTP MoE geometry differs from target")
	}

	var allocated []*mtlBuf
	track := func(b *mtlBuf, err error) (*mtlBuf, error) {
		if err == nil && b != nil {
			allocated = append(allocated, b)
		}
		return b, err
	}
	cleanup := func() {
		for _, b := range allocated {
			m.freeBufLocked(b)
		}
	}

	p := &mtlMTP{}
	if w.NormalizeTopK {
		p.normalize = 1
	}

	var err error
	var denseBytes, expertBytes uint64
	if p.hidden, err = track(m.uploadQ4Locked(w.Hidden, hidden, hidden)); err != nil {
		cleanup()
		return err
	}
	denseBytes += uint64(p.hidden.bytes)
	if p.embedding, err = track(m.uploadQ4Locked(w.Embedding, hidden, hidden)); err != nil {
		cleanup()
		return err
	}
	denseBytes += uint64(p.embedding.bytes)
	if p.hiddenNorm, err = track(m.uploadF32Locked(w.HiddenNorm)); err != nil {
		cleanup()
		return err
	}
	denseBytes += uint64(p.hiddenNorm.bytes)
	if p.embeddingNorm, err = track(m.uploadF32Locked(w.EmbeddingNorm)); err != nil {
		cleanup()
		return err
	}
	denseBytes += uint64(p.embeddingNorm.bytes)

	// Upload MTP IndexedAttention weights (including native sparse indexer if present).
	qRows := 2 * at.Heads * at.Width
	kvRows := at.KVHeads * at.Width
	outCols := at.Heads * at.Width
	p.attention.epsilon = at.Epsilon
	if p.attention.q, err = track(m.uploadQ4Locked(at.Q, qRows, hidden)); err != nil {
		cleanup()
		return err
	}
	denseBytes += uint64(p.attention.q.bytes)
	if p.attention.k, err = track(m.uploadQ4Locked(at.K, kvRows, hidden)); err != nil {
		cleanup()
		return err
	}
	denseBytes += uint64(p.attention.k.bytes)
	if p.attention.v, err = track(m.uploadQ4Locked(at.V, kvRows, hidden)); err != nil {
		cleanup()
		return err
	}
	denseBytes += uint64(p.attention.v.bytes)
	if p.attention.output, err = track(m.uploadQ4Locked(at.Output, hidden, outCols)); err != nil {
		cleanup()
		return err
	}
	denseBytes += uint64(p.attention.output.bytes)
	if p.attention.queryNorm, err = track(m.uploadF32Locked(at.QueryNorm)); err != nil {
		cleanup()
		return err
	}
	denseBytes += uint64(p.attention.queryNorm.bytes)
	if p.attention.keyNorm, err = track(m.uploadF32Locked(at.KeyNorm)); err != nil {
		cleanup()
		return err
	}
	denseBytes += uint64(p.attention.keyNorm.bytes)

	if len(at.IndexQK) > 0 && at.IndexHeads > 0 && at.IndexWidth > 0 && at.IndexBlock > 0 && at.IndexBudget >= at.IndexBlock && at.IndexBudget%at.IndexBlock == 0 {
		wantQK := (at.IndexHeads + 1) * at.IndexWidth * hidden
		if len(at.IndexQK) != wantQK || len(at.IndexQueryNorm) != at.IndexWidth || len(at.IndexKeyNorm) != at.IndexWidth {
			cleanup()
			return fmt.Errorf("invalid Metal MTP sparse indexer shape (qk=%d want %d)", len(at.IndexQK), wantQK)
		}
		if p.attention.idxQK, err = track(m.uploadFP16FromF32Locked(at.IndexQK)); err != nil {
			cleanup()
			return err
		}
		denseBytes += uint64(p.attention.idxQK.bytes)
		if p.attention.idxQNorm, err = track(m.uploadF32Locked(at.IndexQueryNorm)); err != nil {
			cleanup()
			return err
		}
		denseBytes += uint64(p.attention.idxQNorm.bytes)
		if p.attention.idxKNorm, err = track(m.uploadF32Locked(at.IndexKeyNorm)); err != nil {
			cleanup()
			return err
		}
		denseBytes += uint64(p.attention.idxKNorm.bytes)
	}

	// Upload the 3 MTP residual mixers (attentionMix, expertMix, outputMix).
	uploadMix := func(src backend.ResidualMixWeights, wantInject bool) (mtlMixLayer, error) {
		var dst mtlMixLayer
		injLen := 0
		if wantInject {
			injLen = width * m.streams
		}
		if src.Streams != m.streams || len(src.Norm) != width || len(src.Injection) != injLen {
			return dst, fmt.Errorf("Metal MTP residual mixer geometry mismatch")
		}
		var e error
		if dst.down, e = track(m.uploadQ4Locked(src.Down, m.resRank, width)); e != nil {
			return dst, e
		}
		denseBytes += uint64(dst.down.bytes)
		if dst.up, e = track(m.uploadQ4Locked(src.Up, width, m.resRank)); e != nil {
			return dst, e
		}
		denseBytes += uint64(dst.up.bytes)
		if dst.norm, e = track(m.uploadF32Locked(src.Norm)); e != nil {
			return dst, e
		}
		denseBytes += uint64(dst.norm.bytes)
		if wantInject {
			if dst.injection, e = track(m.uploadF32Locked(src.Injection)); e != nil {
				return dst, e
			}
			denseBytes += uint64(dst.injection.bytes)
		}
		dst.epsilon = src.Epsilon
		return dst, nil
	}
	if p.attentionMix, err = uploadMix(w.AttentionMix, true); err != nil {
		cleanup()
		return err
	}
	if p.expertMix, err = uploadMix(w.ExpertMix, true); err != nil {
		cleanup()
		return err
	}
	if p.outputMix, err = uploadMix(w.OutputMix, false); err != nil {
		cleanup()
		return err
	}

	// Upload MTP shared expert & router BF16 matrices.
	if p.shared.gate, err = track(m.uploadBytesLocked(w.Shared.Gate)); err != nil {
		cleanup()
		return err
	}
	if p.shared.up, err = track(m.uploadBytesLocked(w.Shared.Up)); err != nil {
		cleanup()
		return err
	}
	if p.shared.down, err = track(m.uploadBytesLocked(w.Shared.Down)); err != nil {
		cleanup()
		return err
	}
	if p.shared.score, err = track(m.uploadBytesLocked(w.Shared.Score)); err != nil {
		cleanup()
		return err
	}
	if p.router, err = track(m.uploadBytesLocked(w.Router)); err != nil {
		cleanup()
		return err
	}
	denseBytes += uint64(p.shared.gate.bytes + p.shared.up.bytes + p.shared.down.bytes + p.shared.score.bytes + p.router.bytes)

	// Upload MTP TQ3 expert banks (matching target tq3Mode: FP32 norms vs log8 norms).
	for bank, geom := range [2][2]int{{2 * m.expertWidth, hidden}, {hidden, m.expertWidth}} {
		data, err := read(0, bank == 1)
		if err != nil {
			cleanup()
			return fmt.Errorf("read stock MTP expert bank %d: %w", bank, err)
		}
		rows, cols := geom[0], geom[1]
		if len(data) != m.numExperts*backend.ExpertTQ3.MatrixBytes(rows, cols) {
			cleanup()
			return fmt.Errorf("invalid Metal MTP expert bank %d size %d", bank, len(data))
		}
		if m.tq3Mode == 2 {
			data, err = mtlCompactTQ3Bank(data, m.numExperts, rows, cols)
			if err != nil {
				cleanup()
				return err
			}
		} else if m.tq3Mode == 1 {
			data = mtlRepackTQ3Bank(data, m.numExperts, rows, cols)
		}
		if p.banks[bank], err = track(m.uploadBytesLocked(data)); err != nil {
			cleanup()
			return err
		}
		expertBytes += uint64(len(data))
	}

	m.mtp = p
	m.stats.ResidentMTPBytes = denseBytes + expertBytes
	m.stats.MTPResidentExpertBytes = expertBytes
	return nil
}

func (s *metalRecurrentMoESession) StartResidentMTP(capacity int) (bool, error) {
	m := s.model
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.mtp == nil {
		return false, nil
	}
	if m.closed || s.closed || s.mtp != nil || capacity <= 0 {
		return false, fmt.Errorf("invalid Metal MTP session state")
	}
	if m.idxShape.maxVisible > 0 && capacity > m.idxShape.maxVisible {
		return false, fmt.Errorf("Metal MTP capacity %d exceeds max context %d", capacity, m.idxShape.maxVisible)
	}
	kvFmt := s.kvFormat
	if kvFmt == "" {
		kvFmt = m.kvFormat
	}
	if kvFmt == "" {
		kvFmt = backend.RecurrentMoEKVFP32
	}
	headBytes := kvFmt.HeadBytes(m.idxShape.width)
	kvRowBytes := m.idxShape.kvHeads * headBytes
	planeBytes := mtlAlign16(capacity * kvRowBytes)
	width := m.streams * m.hidden
	rotWords := max(2, 2*m.idxShape.rotaryHalf)

	p := &mtlMTPSession{
		kvPlaneBytes: planeBytes,
		kvRowBytes:   kvRowBytes,
		kvCap:        capacity,
		kvFormat:     kvFmt,
	}
	cleanup := func() {
		m.freeBufLocked(p.kvBuf)
		m.freeBufLocked(p.idxKeysBuf)
		m.freeBufLocked(p.idxSumBuf)
		m.freeBufLocked(p.idxSumSave)
		m.freeBufLocked(p.anchorBuf)
		m.freeBufLocked(p.anchorRotBuf)
		m.freeBufLocked(p.rawBuf)
		m.freeBufLocked(p.bridgeEmbBuf)
		m.freeBufLocked(p.draftRotBuf)
		m.freeBufLocked(p.primePosBuf)
		m.freeBufLocked(p.primeBlockRotBuf)
	}
	var err error
	if p.kvBuf, err = m.allocPrivateLocked(2*planeBytes, nil, false); err != nil {
		cleanup()
		return false, err
	}
	if m.mtp.attention.idxQK != nil && m.sparseIndexer && m.idxShape.idxBlock > 0 && m.idxShape.idxWidth > 0 {
		maxBlocks := max(1, capacity/m.idxShape.idxBlock)
		p.idxKeysSize = mtlAlign16(maxBlocks * m.idxShape.idxWidth * 2)
		if p.idxKeysBuf, err = m.allocPrivateLocked(p.idxKeysSize, nil, false); err != nil {
			cleanup()
			return false, err
		}
		sumBytes := mtlAlign16(4 * m.idxShape.idxWidth)
		if p.idxSumBuf, err = m.allocPrivateLocked(sumBytes, nil, true); err != nil {
			cleanup()
			return false, err
		}
		if p.idxSumSave, err = m.allocPrivateLocked(sumBytes, nil, true); err != nil {
			cleanup()
			return false, err
		}
	}
	if p.anchorBuf, err = m.allocPrivateLocked(4*width, nil, false); err != nil {
		cleanup()
		return false, err
	}
	if p.anchorRotBuf, err = m.allocPrivateLocked(4*rotWords, nil, false); err != nil {
		cleanup()
		return false, err
	}
	if p.rawBuf, err = m.allocPrivateLocked(4*width, nil, false); err != nil {
		cleanup()
		return false, err
	}
	if p.bridgeEmbBuf, err = m.allocSharedLocked(4*m.hidden, nil); err != nil {
		cleanup()
		return false, err
	}
	if p.draftRotBuf, err = m.allocSharedLocked(4*rotWords, nil); err != nil {
		cleanup()
		return false, err
	}
	if p.primePosBuf, err = m.allocSharedLocked(4*metalRecurrentMoEMaxPrefill, nil); err != nil {
		cleanup()
		return false, err
	}
	if p.primeBlockRotBuf, err = m.allocSharedLocked(4*metalRecurrentMoEMaxPrefill*rotWords, nil); err != nil {
		cleanup()
		return false, err
	}
	s.mtp = p
	return true, nil
}

func (s *metalRecurrentMoESession) closeMTPLocked() {
	if s.mtp == nil {
		return
	}
	m, p := s.model, s.mtp
	if m.pendingMTPAnchor == s {
		m.pendingMTPAnchor = nil
	}
	m.freeBufLocked(p.kvBuf)
	m.freeBufLocked(p.idxKeysBuf)
	m.freeBufLocked(p.idxSumBuf)
	m.freeBufLocked(p.idxSumSave)
	m.freeBufLocked(p.anchorBuf)
	m.freeBufLocked(p.anchorRotBuf)
	m.freeBufLocked(p.rawBuf)
	m.freeBufLocked(p.bridgeEmbBuf)
	m.freeBufLocked(p.draftRotBuf)
	m.freeBufLocked(p.primePosBuf)
	m.freeBufLocked(p.primeBlockRotBuf)
	s.mtp = nil
}

func (m *RecurrentMoEResident) flushPendingMTPAnchorLocked() error {
	s := m.pendingMTPAnchor
	if s == nil {
		return nil
	}
	m.pendingMTPAnchor = nil
	if s.closed || s.mtp == nil || s.mtp.pendingCommit <= 0 {
		return nil
	}
	committed := s.mtp.pendingCommit
	s.mtp.pendingCommit = 0
	return s.anchorMTPLocked(committed, m.streamsBuf, m.inputStage, m.rotaryStage)
}

func (s *metalRecurrentMoESession) freeCkptLocked() {
	m := s.model
	for i := range s.ckptDelta {
		if s.ckptDelta[i] != nil {
			m.freeBufLocked(s.ckptDelta[i])
			s.ckptDelta[i] = nil
		}
		if s.ckptPLE[i] != nil {
			m.freeBufLocked(s.ckptPLE[i])
			s.ckptPLE[i] = nil
		}
		if s.ckptIdxSum[i] != nil {
			m.freeBufLocked(s.ckptIdxSum[i])
			s.ckptIdxSum[i] = nil
		}
	}
}

func (s *metalRecurrentMoESession) ensureCkptLocked(count int) error {
	m := s.model
	for k := range count {
		if s.deltaBuf != nil && s.ckptDelta[k] == nil {
			buf, err := m.allocPrivateLocked(s.deltaBytes, nil, false)
			if err != nil {
				return err
			}
			s.ckptDelta[k] = buf
		}
		if s.pleBuf != nil && s.ckptPLE[k] == nil {
			buf, err := m.allocPrivateLocked(s.pleBytes, nil, false)
			if err != nil {
				return err
			}
			s.ckptPLE[k] = buf
		}
		if s.idxSumBuf != nil && s.ckptIdxSum[k] == nil {
			buf, err := m.allocPrivateLocked(s.idxSumBytes, nil, false)
			if err != nil {
				return err
			}
			s.ckptIdxSum[k] = buf
		}
	}
	return nil
}

func (s *metalRecurrentMoESession) growMTPKVLocked(newCapacity int) error {
	m, p := s.model, s.mtp
	if p == nil || newCapacity <= p.kvCap {
		return nil
	}
	newPlaneBytes := mtlAlign16(newCapacity * p.kvRowBytes)
	newKV, err := m.allocPrivateLocked(2*newPlaneBytes, nil, false)
	if err != nil {
		return err
	}
	var newIdxKeys *mtlBuf
	var newIdxKeysSize int
	if p.idxKeysBuf != nil && m.idxShape.idxBlock > 0 && m.idxShape.idxWidth > 0 {
		newBlocks := max(1, newCapacity/m.idxShape.idxBlock)
		newIdxKeysSize = mtlAlign16(newBlocks * m.idxShape.idxWidth * 2)
		if newIdxKeys, err = m.allocPrivateLocked(newIdxKeysSize, nil, false); err != nil {
			m.freeBufLocked(newKV)
			return err
		}
	}
	activeKV := p.position * p.kvRowBytes
	activeIdx := 0
	if newIdxKeys != nil {
		activeIdx = (p.position / m.idxShape.idxBlock) * m.idxShape.idxWidth * 2
	}
	if activeKV > 0 || activeIdx > 0 {
		srcs := make([]*mtlBuf, 0, 3)
		dsts := make([]*mtlBuf, 0, 3)
		srcOffs := make([]int, 0, 3)
		dstOffs := make([]int, 0, 3)
		sizes := make([]int, 0, 3)
		if activeKV > 0 {
			srcs = append(srcs, p.kvBuf, p.kvBuf)
			dsts = append(dsts, newKV, newKV)
			srcOffs = append(srcOffs, 0, p.kvPlaneBytes)
			dstOffs = append(dstOffs, 0, newPlaneBytes)
			sizes = append(sizes, activeKV, activeKV)
		}
		if activeIdx > 0 {
			srcs = append(srcs, p.idxKeysBuf)
			dsts = append(dsts, newIdxKeys)
			srcOffs = append(srcOffs, 0)
			dstOffs = append(dstOffs, 0)
			sizes = append(sizes, activeIdx)
		}
		if err := m.blitMultiCopyLocked(srcs, srcOffs, dsts, dstOffs, sizes); err != nil {
			m.freeBufLocked(newKV)
			m.freeBufLocked(newIdxKeys)
			return err
		}
	}
	m.freeBufLocked(p.kvBuf)
	p.kvBuf = newKV
	p.kvPlaneBytes = newPlaneBytes
	p.kvCap = newCapacity
	if newIdxKeys != nil {
		m.freeBufLocked(p.idxKeysBuf)
		p.idxKeysBuf = newIdxKeys
		p.idxKeysSize = newIdxKeysSize
	}
	return nil
}

func (m *RecurrentMoEResident) appendCopyF32Locked(src *mtlBuf, srcOffBytes int, dst *mtlBuf, dstOffBytes int, count int) {
	if count <= 0 {
		return
	}
	cp := mtlCopyF32Params{count: uint32(count)}
	m.appendOpLocked(mtlPipeCopyF32, (count+255)/256, 1, 256,
		[]*mtlBuf{src, dst}, []int{srcOffBytes, dstOffBytes}, unsafe.Pointer(&cp), unsafe.Sizeof(cp))
}

// appendFuseMTPLocked globally normalizes raw target streams [tokens, streams*hidden] and
// token embeddings [tokens, hidden], projects each with Q4 [hidden, hidden], and broadcasts
// the embedding projection across all streams into dstBuf [tokens, streams*hidden].
func (m *RecurrentMoEResident) appendFuseMTPLocked(hiddenBuf *mtlBuf, hiddenOffBytes int, embedBuf *mtlBuf, embedOffBytes int, dstBuf *mtlBuf, tokens int) {
	mp := m.mtp
	hidden := m.hidden
	width := m.streams * hidden
	eps := mp.outputMix.epsilon

	// 1. RMSNorm over full width (8192) -> Q4 [2048, 2048] across tokens*streams rows -> dstBuf.
	npH := mtlMTPRMSNormParams{cols: uint32(width), eps: eps}
	m.appendOpLocked(mtlPipeMTPRMSNorm, 1, tokens, 256,
		[]*mtlBuf{hiddenBuf, mp.hiddenNorm, m.normedBuf}, []int{hiddenOffBytes, 0, 0},
		unsafe.Pointer(&npH), unsafe.Sizeof(npH))
	m.appendBarrierLocked()
	m.appendQ4MatVecLocked(mp.hidden, m.normedBuf, dstBuf, hidden, hidden, tokens*m.streams, 0, 0, 0)
	m.appendBarrierLocked()

	// 2. RMSNorm over hidden (2048) -> Q4 [2048, 2048] across tokens rows -> m.mixedBuf.
	npE := mtlMTPRMSNormParams{cols: uint32(hidden), eps: eps}
	m.appendOpLocked(mtlPipeMTPRMSNorm, 1, tokens, 256,
		[]*mtlBuf{embedBuf, mp.embeddingNorm, m.normedBuf}, []int{embedOffBytes, 0, 0},
		unsafe.Pointer(&npE), unsafe.Sizeof(npE))
	m.appendBarrierLocked()
	m.appendQ4MatVecLocked(mp.embedding, m.normedBuf, m.mixedBuf, hidden, hidden, tokens, 0, 0, 0)
	m.appendBarrierLocked()

	// 3. Broadcast-add embedProj into every stream of dstBuf.
	ap := mtlMTPAddEmbedParams{hidden: uint32(hidden), width: uint32(width)}
	m.appendOpLocked(mtlPipeMTPAddEmbed, (width+255)/256, tokens, 256,
		[]*mtlBuf{dstBuf, m.mixedBuf}, nil, unsafe.Pointer(&ap), unsafe.Sizeof(ap))
	m.appendBarrierLocked()
}

func (m *RecurrentMoEResident) fillBlockRotaryIntoLocked(dst *mtlBuf, slot, pos int, fallback []float32) {
	rotWords := 2 * m.idxShape.rotaryHalf
	if !m.sparseIndexer || m.idxShape.idxBlock <= 0 || rotWords <= 0 || (pos+1)%m.idxShape.idxBlock != 0 {
		return
	}
	blockRotDst := dst.f32Slice(metalRecurrentMoEMaxPrefill * max(2, rotWords))
	blockStart := pos + 1 - m.idxShape.idxBlock
	base := slot * rotWords
	half := m.idxShape.rotaryHalf
	if len(m.invFreq) >= half {
		for i := range half {
			sv, cv := math.Sincos(float64(blockStart) * m.invFreq[i])
			blockRotDst[base+i] = float32(sv)
			blockRotDst[base+half+i] = float32(cv)
		}
	} else if len(fallback) == rotWords {
		copy(blockRotDst[base:base+rotWords], fallback)
	}
}

func (s *metalRecurrentMoESession) appendPrimeMTPOpsLocked(hiddenBuf *mtlBuf, hiddenOffBytes int, embedBuf *mtlBuf, embedOffBytes int, rotBuf *mtlBuf, rotOffBytes int, tokens int) {
	if tokens <= 0 {
		return
	}
	m, p, mp := s.model, s.mtp, s.model.mtp
	const maxB = metalRecurrentMoEMaxBatch
	rotWords := 2 * m.idxShape.rotaryHalf
	kvDim := m.idxShape.kvHeads * m.idxShape.width

	posDst := p.primePosBuf.u32Slice(metalRecurrentMoEMaxPrefill)
	for t := range tokens {
		pos := p.position + t
		posDst[t] = uint32(pos)
		m.fillBlockRotaryIntoLocked(p.primeBlockRotBuf, t, pos, nil)
	}

	ptrTables := m.ptrTablesStage.u64Slice(maxB * (6*m.numLayers + max(1, len(m.pleOrder))))
	ptrTables[0*maxB+0] = p.kvBuf.gpuAddr
	ptrTables[1*maxB+0] = p.kvBuf.gpuAddr + uint64(p.kvPlaneBytes)
	hasIndexer := mp.attention.idxQK != nil && p.idxKeysBuf != nil && p.idxSumBuf != nil
	if hasIndexer {
		ptrTables[2*maxB+0] = p.idxKeysBuf.gpuAddr
		ptrTables[3*maxB+0] = p.idxSumBuf.gpuAddr
	}
	m.addUseResLocked(p.kvBuf, true)
	if hasIndexer {
		m.addUseResLocked(p.idxKeysBuf, true)
		m.addUseResLocked(p.idxSumBuf, true)
		m.addUseResLocked(p.idxSumSave, false)
	}

	if hasIndexer && p.dirtyIdxSum && p.idxSumSave != nil {
		m.appendCopyF32Locked(p.idxSumSave, 0, p.idxSumBuf, 0, m.idxShape.idxWidth)
		m.appendBarrierLocked()
	}

	// Fuse into m.mixUpBuf so m.streamsBuf stays completely untouched!
	m.appendFuseMTPLocked(hiddenBuf, hiddenOffBytes, embedBuf, embedOffBytes, m.mixUpBuf, tokens)
	attnMix := mp.attentionMix
	attnMix.injection = nil
	m.appendRunResMixLocked(attnMix, m.mixUpBuf, nil, false, tokens)

	// Project only K, V, and optional key-only indexer rows (skip Q / Attend / MoE!).
	il := mp.attention
	m.appendQ4MatVecLocked(il.k, m.mixedBuf, m.idxKBuf, kvDim, m.hidden, tokens, 0, 0, 0)
	m.appendQ4MatVecLocked(il.v, m.mixedBuf, m.idxVBuf, kvDim, m.hidden, tokens, 0, 0, 0)
	var idxP mtlIndexerParams
	if hasIndexer {
		idxP = mtlIndexerParams{
			hidden:          uint32(m.hidden),
			idxHeads:        uint32(m.idxShape.idxHeads),
			idxWidth:        uint32(m.idxShape.idxWidth),
			rotaryHalf:      uint32(m.idxShape.rotaryHalf),
			rotaryWords:     uint32(rotWords),
			idxBlock:        uint32(m.idxShape.idxBlock),
			idxBudgetBlocks: uint32(m.idxShape.idxBudget / max(1, m.idxShape.idxBlock)),
			eps:             il.epsilon,
			batch:           uint32(tokens),
			prefillCausal:   1,
			scoreStride:     uint32(m.idxScoreCap),
			keyOnly:         1,
		}
		m.appendOpLocked(mtlPipeIdxProj, (m.idxShape.idxWidth+3)/4, tokens, 128,
			[]*mtlBuf{il.idxQK, m.mixedBuf, m.idxQKOutBuf}, nil, unsafe.Pointer(&idxP), unsafe.Sizeof(idxP))
	}
	m.appendBarrierLocked()

	// Append K/V (heads=0 so IDX_PREP processes ONLY the kvHeads K/V rows!) + update indexer sum/keys.
	ip := mtlIdxParams{
		heads: 0, kvHeads: uint32(m.idxShape.kvHeads),
		width: uint32(m.idxShape.width), rotaryHalf: uint32(m.idxShape.rotaryHalf),
		rotaryWords: uint32(rotWords), eps: il.epsilon,
		scale: float32(1.0 / math.Sqrt(float64(m.idxShape.width))),
		kvMode: mtlKVMode(p.kvFormat), batch: uint32(tokens),
		kvHeadBytes: uint32(p.kvFormat.HeadBytes(m.idxShape.width)),
		prefillCausal: 1,
	}
	m.appendOpLocked(mtlPipeIdxPrep, m.idxShape.kvHeads, tokens, m.idxShape.width,
		[]*mtlBuf{m.idxQBuf, m.idxKBuf, m.idxVBuf, il.queryNorm, il.keyNorm, rotBuf,
			m.ptrTablesStage, m.ptrTablesStage, p.primePosBuf},
		[]int{0, 0, 0, 0, 0, rotOffBytes, 0 * maxB * 8, 1 * maxB * 8, 0},
		unsafe.Pointer(&ip), unsafe.Sizeof(ip))
	if hasIndexer {
		m.appendOpLocked(mtlPipeIdxUpdate, 1, 1, 128,
			[]*mtlBuf{m.idxQKOutBuf, il.idxQNorm, il.idxKNorm, rotBuf, p.primeBlockRotBuf,
				m.ptrTablesStage, m.ptrTablesStage, p.primePosBuf},
			[]int{0, 0, 0, rotOffBytes, 0, 2 * maxB * 8, 3 * maxB * 8, 0},
			unsafe.Pointer(&idxP), unsafe.Sizeof(idxP))
	}
}

func (s *metalRecurrentMoESession) primeMTPBridgeLocked(firstInput []float32) error {
	m, p := s.model, s.mtp
	if p == nil || !p.anchored {
		return nil
	}
	if p.position+1 > p.kvCap {
		need := p.position + 1
		if m.idxShape.maxVisible > 0 && need > m.idxShape.maxVisible {
			return fmt.Errorf("Metal MTP KV capacity exceeded (%d > %d)", need, m.idxShape.maxVisible)
		}
		newCap := max(p.kvCap*2, need)
		if m.idxShape.maxVisible > 0 && newCap > m.idxShape.maxVisible {
			newCap = m.idxShape.maxVisible
		}
		if err := s.growMTPKVLocked(newCap); err != nil {
			return err
		}
	}
	copy(p.bridgeEmbBuf.f32Slice(m.hidden), firstInput)
	m.ops = m.ops[:0]
	m.useRes = m.useRes[:0]
	m.useWritable = m.useWritable[:0]
	s.appendPrimeMTPOpsLocked(p.anchorBuf, 0, p.bridgeEmbBuf, 0, p.anchorRotBuf, 0, 1)
	if _, err := m.execOpsLocked(); err != nil {
		return err
	}
	p.position++
	p.dirtyIdxSum = false
	m.stats.MTPPrimeTokens++
	return nil
}

func (s *metalRecurrentMoESession) anchorMTPLocked(tokens int, streamsBuf, inputBuf, rotaryBuf *mtlBuf) error {
	m, p := s.model, s.mtp
	if p == nil || tokens <= 0 {
		return nil
	}
	primeCount := tokens - 1
	if p.position+primeCount > p.kvCap {
		need := p.position + primeCount
		if m.idxShape.maxVisible > 0 && need > m.idxShape.maxVisible {
			return fmt.Errorf("Metal MTP KV capacity exceeded (%d > %d)", need, m.idxShape.maxVisible)
		}
		newCap := max(p.kvCap*2, need)
		if m.idxShape.maxVisible > 0 && newCap > m.idxShape.maxVisible {
			newCap = m.idxShape.maxVisible
		}
		if err := s.growMTPKVLocked(newCap); err != nil {
			return err
		}
	}
	width := m.streams * m.hidden
	rotWords := 2 * m.idxShape.rotaryHalf
	last := tokens - 1

	m.ops = m.ops[:0]
	m.useRes = m.useRes[:0]
	m.useWritable = m.useWritable[:0]
	m.appendCopyF32Locked(streamsBuf, 4*last*width, p.anchorBuf, 0, width)
	if rotWords > 0 {
		m.appendCopyF32Locked(rotaryBuf, 4*last*rotWords, p.anchorRotBuf, 0, rotWords)
	}
	if primeCount > 0 {
		s.appendPrimeMTPOpsLocked(streamsBuf, 0, inputBuf, 4*m.hidden, rotaryBuf, 0, primeCount)
	}
	if _, err := m.execOpsLocked(); err != nil {
		return err
	}
	p.position += primeCount
	if primeCount > 0 {
		p.dirtyIdxSum = false
		m.stats.MTPPrimeTokens += uint64(primeCount)
	}
	p.anchored = true
	return nil
}

func (s *metalRecurrentMoESession) DraftResidentMTP(embedding, rotary []float32, first bool) (int32, bool, error) {
	m := s.model
	m.mu.Lock()
	defer m.mu.Unlock()
	p, mp := s.mtp, m.mtp
	if m.closed || s.closed || p == nil || mp == nil || (!p.anchored && !(first && m.pendingMTPAnchor == s && p.pendingCommit > 0)) {
		return 0, false, nil
	}
	if m.pendingMTPAnchor != nil && (m.pendingMTPAnchor != s || !first) {
		if err := m.flushPendingMTPAnchorLocked(); err != nil {
			return 0, false, err
		}
	}
	fusedCommit := 0
	if first && m.pendingMTPAnchor == s && p.pendingCommit > 0 {
		fusedCommit = p.pendingCommit
	}
	primeCount := 0
	if fusedCommit > 1 {
		primeCount = fusedCommit - 1
	}

	position, srcBuf, srcOffBytes := p.next, p.rawBuf, 0
	if first {
		if fusedCommit > 0 {
			position = p.position + primeCount
			srcBuf = m.streamsBuf
			srcOffBytes = 4 * (fusedCommit - 1) * m.streams * m.hidden
		} else {
			position = p.position
			srcBuf = p.anchorBuf
		}
	}
	rotWords := 2 * m.idxShape.rotaryHalf
	if len(embedding) != m.hidden || (rotWords > 0 && len(rotary) != rotWords) {
		return 0, false, fmt.Errorf("invalid Metal MTP draft input shape")
	}
	if position >= p.kvCap {
		if m.idxShape.maxVisible > 0 && position >= m.idxShape.maxVisible {
			return 0, false, nil
		}
		newCap := max(p.kvCap*2, position+1)
		if m.idxShape.maxVisible > 0 && newCap > m.idxShape.maxVisible {
			newCap = m.idxShape.maxVisible
		}
		if err := s.growMTPKVLocked(newCap); err != nil {
			return 0, false, err
		}
	}
	if err := m.ensureScratchLocked(); err != nil {
		return 0, false, err
	}

	started := time.Now()
	const maxB = metalRecurrentMoEMaxBatch
	width := m.streams * m.hidden
	attnOut := m.idxShape.heads * m.idxShape.width
	kvDim := m.idxShape.kvHeads * m.idxShape.width

	// Write draft inputs into isolated shared buffers so m.inputStage/m.rotaryStage stay intact for fused priming!
	copy(p.bridgeEmbBuf.f32Slice(m.hidden), embedding)
	if rotWords > 0 {
		copy(p.draftRotBuf.f32Slice(rotWords), rotary)
	}
	m.posStage.u32Slice(1)[0] = uint32(position)
	statusDst := m.statusStage.i32Slice(2)
	statusDst[0] = metalRecurrentMoERouterOK
	statusDst[1] = 0

	hasIndexer := mp.attention.idxQK != nil && p.idxKeysBuf != nil && p.idxSumBuf != nil
	idxBudgetBlocks := 0
	maxBlocks := 0
	layerSparse := false
	if hasIndexer && m.idxShape.idxBlock > 0 && m.idxShape.idxBudget >= m.idxShape.idxBlock {
		m.fillBlockRotaryIntoLocked(m.idxBlockRotStage, 0, position, rotary)
		idxBudgetBlocks = m.idxShape.idxBudget / m.idxShape.idxBlock
		maxBlocks = (position + 1) / m.idxShape.idxBlock
		if maxBlocks > idxBudgetBlocks {
			layerSparse = true
			if err := m.ensureIdxScoreScratchLocked(maxBlocks, 1); err != nil {
				return 0, false, err
			}
		}
	}

	ptrTables := m.ptrTablesStage.u64Slice(maxB * (6*m.numLayers + max(1, len(m.pleOrder))))
	ptrTables[0*maxB+0] = p.kvBuf.gpuAddr
	ptrTables[1*maxB+0] = p.kvBuf.gpuAddr + uint64(p.kvPlaneBytes)
	if hasIndexer {
		ptrTables[2*maxB+0] = p.idxKeysBuf.gpuAddr
		ptrTables[3*maxB+0] = p.idxSumBuf.gpuAddr
	}

	m.ops = m.ops[:0]
	m.useRes = m.useRes[:0]
	m.useWritable = m.useWritable[:0]
	m.addUseResLocked(p.kvBuf, true)
	if hasIndexer {
		m.addUseResLocked(p.idxKeysBuf, true)
		m.addUseResLocked(p.idxSumBuf, true)
		m.addUseResLocked(p.idxSumSave, true)
	}

	// Fused lazy MTP commit from previous VerifyResidentDraft: prime 1..3 target tokens inside this SAME command buffer!
	if primeCount > 0 {
		s.appendPrimeMTPOpsLocked(m.streamsBuf, 0, m.inputStage, 4*m.hidden, m.rotaryStage, 0, primeCount)
		m.appendBarrierLocked()
	} else if first && hasIndexer && p.dirtyIdxSum && p.idxSumSave != nil {
		// Restore verified post-root idxSum before starting a new draft root after any multi-step draft.
		m.appendCopyF32Locked(p.idxSumSave, 0, p.idxSumBuf, 0, m.idxShape.idxWidth)
		m.appendBarrierLocked()
	}

	// 1. Fuse anchor/raw streams with token embedding -> m.streamsBuf.
	m.appendFuseMTPLocked(srcBuf, srcOffBytes, p.bridgeEmbBuf, 0, m.streamsBuf, 1)

	// 2. Attention pre-mix.
	m.appendRunResMixLocked(mp.attentionMix, m.streamsBuf, nil, true, 1)

	// 3. MTP IndexedAttention (with native q4/q8/fp16/fp32 KV + optional sparse indexer!).
	il := mp.attention
	var idxP mtlIndexerParams
	if hasIndexer {
		keyOnly := uint32(0)
		if !layerSparse {
			keyOnly = 1
		}
		idxP = mtlIndexerParams{
			hidden:          uint32(m.hidden),
			idxHeads:        uint32(m.idxShape.idxHeads),
			idxWidth:        uint32(m.idxShape.idxWidth),
			rotaryHalf:      uint32(m.idxShape.rotaryHalf),
			rotaryWords:     uint32(rotWords),
			idxBlock:        uint32(m.idxShape.idxBlock),
			idxBudgetBlocks: uint32(idxBudgetBlocks),
			eps:             il.epsilon,
			batch:           1,
			prefillCausal:   0,
			scoreStride:     uint32(m.idxScoreCap),
			keyOnly:         keyOnly,
		}
	}
	m.appendQ4MatVecLocked(il.q, m.mixedBuf, m.idxQBuf, 2*attnOut, m.hidden, 1, 0, 0, 0)
	m.appendQ4MatVecLocked(il.k, m.mixedBuf, m.idxKBuf, kvDim, m.hidden, 1, 0, 0, 0)
	m.appendQ4MatVecLocked(il.v, m.mixedBuf, m.idxVBuf, kvDim, m.hidden, 1, 0, 0, 0)
	if hasIndexer {
		projRows := (m.idxShape.idxHeads + 1) * m.idxShape.idxWidth
		if !layerSparse {
			projRows = m.idxShape.idxWidth
		}
		m.appendOpLocked(mtlPipeIdxProj, (projRows+3)/4, 1, 128,
			[]*mtlBuf{il.idxQK, m.mixedBuf, m.idxQKOutBuf}, nil, unsafe.Pointer(&idxP), unsafe.Sizeof(idxP))
	}
	m.appendBarrierLocked()

	sparseFlag := uint32(0)
	if layerSparse {
		sparseFlag = 1
	}
	ip := mtlIdxParams{
		heads: uint32(m.idxShape.heads), kvHeads: uint32(m.idxShape.kvHeads),
		width: uint32(m.idxShape.width), rotaryHalf: uint32(m.idxShape.rotaryHalf),
		rotaryWords: uint32(rotWords), eps: il.epsilon,
		scale: float32(1.0 / math.Sqrt(float64(m.idxShape.width))),
		kvMode: mtlKVMode(p.kvFormat), batch: 1,
		sparseActive: sparseFlag,
		idxBudget: uint32(m.idxShape.idxBudget), idxBlock: uint32(m.idxShape.idxBlock),
		idxBudgetBlocks: uint32(idxBudgetBlocks),
		kvHeadBytes: uint32(p.kvFormat.HeadBytes(m.idxShape.width)),
	}
	m.appendOpLocked(mtlPipeIdxPrep, m.idxShape.heads+m.idxShape.kvHeads, 1, m.idxShape.width,
		[]*mtlBuf{m.idxQBuf, m.idxKBuf, m.idxVBuf, il.queryNorm, il.keyNorm, p.draftRotBuf,
			m.ptrTablesStage, m.ptrTablesStage, m.posStage},
		[]int{0, 0, 0, 0, 0, 0, 0 * maxB * 8, 1 * maxB * 8, 0},
		unsafe.Pointer(&ip), unsafe.Sizeof(ip))
	if hasIndexer {
		m.appendOpLocked(mtlPipeIdxUpdate, 1, 1, 128,
			[]*mtlBuf{m.idxQKOutBuf, il.idxQNorm, il.idxKNorm, p.draftRotBuf, m.idxBlockRotStage,
				m.ptrTablesStage, m.ptrTablesStage, m.posStage},
			[]int{0, 0, 0, 0, 0, 2 * maxB * 8, 3 * maxB * 8, 0},
			unsafe.Pointer(&idxP), unsafe.Sizeof(idxP))
	}
	m.appendBarrierLocked()
	if layerSparse {
		m.appendOpLocked(mtlPipeIdxScore, (maxBlocks+255)/256, 1, 256,
			[]*mtlBuf{m.idxQKOutBuf, m.ptrTablesStage, m.posStage, m.idxScoresBuf},
			[]int{0, 2 * maxB * 8, 0, 0}, unsafe.Pointer(&idxP), unsafe.Sizeof(idxP))
		m.appendBarrierLocked()
		m.appendIndexerTopKLocked(idxP, 1, maxBlocks)
	}
	attendEst := position + 1
	if layerSparse && m.idxShape.idxBudget > 0 {
		attendEst = m.idxShape.idxBudget + m.idxShape.idxBlock
	}
	m.appendIndexedAttendLocked(ip, 1, 0*maxB*8, 1*maxB*8, attendEst)
	m.appendQ4MatVecLocked(il.output, m.idxAttnBuf, m.idxOutBuf, m.hidden, attnOut, 1, 0, 0, 0)
	m.appendBarrierLocked()

	// 4. Expert pre-mix (injects attention output into m.streamsBuf in-place).
	m.appendRunResMixLocked(mp.expertMix, m.streamsBuf, m.idxOutBuf, true, 1)

	// 5. MTP Shared + Router + TQ3 Routed Experts (B=1).
	sh := mp.shared
	shp := mtlSharedParams{
		hidden: uint32(m.hidden), width: uint32(m.sharedWidth), tokens: 1, overwrite: 1,
		gateSoftcap: m.gateSoftcap, upSoftcap: m.upSoftcap,
	}
	rp := mtlRouterParams{uint32(m.hidden), uint32(m.numExperts), uint32(m.topK), 1, mp.normalize, 0}
	rotInP := mtlRotateParams{cols: uint32(m.hidden), rounds: m.rotRounds}
	m.appendOpLocked(mtlPipeSharedGUB1, (m.sharedWidth+1+3)/4, 1, 128,
		[]*mtlBuf{sh.gate, sh.up, sh.score, m.mixedBuf, m.sharedActBuf, m.sharedWBuf}, nil, unsafe.Pointer(&shp), unsafe.Sizeof(shp))
	m.appendOpLocked(mtlPipeRouterB1, (m.numExperts+7)/8, 1, 128,
		[]*mtlBuf{mp.router, m.mixedBuf, m.routerScrBuf}, nil, unsafe.Pointer(&rp), unsafe.Sizeof(rp))
	m.appendOpLocked(mtlPipeTQ3Rotate, m.hidden/128, 1, 128,
		[]*mtlBuf{m.mixedBuf, m.expInRotBuf, m.permBuf, m.sign1Buf, m.sign2Buf}, nil, unsafe.Pointer(&rotInP), unsafe.Sizeof(rotInP))
	m.appendBarrierLocked()

	m.appendOpLocked(mtlPipeSharedDownB1, (m.hidden+7)/8, 1, 128,
		[]*mtlBuf{sh.down, m.sharedActBuf, m.sharedWBuf, m.sharedOutBuf}, nil, unsafe.Pointer(&shp), unsafe.Sizeof(shp))
	m.appendOpLocked(mtlPipeRouteSelect, 1, 1, 256,
		[]*mtlBuf{m.routerScrBuf, m.routeIDsBuf, m.routeWBuf, m.statusStage}, nil, unsafe.Pointer(&rp), unsafe.Sizeof(rp))
	m.appendBarrierLocked()

	gateP := mtlTQ3Params{uint32(2 * m.expertWidth), uint32(m.hidden), uint32(m.gateBytes), uint32(m.hidden), uint32(m.topK), m.tq3Mode, 1}
	downP := mtlTQ3Params{uint32(m.hidden), uint32(m.expertWidth), uint32(m.downBytes), uint32(m.expertWidth), uint32(m.topK), m.tq3Mode, 0}
	m.appendOpLocked(mtlPipeTQ3MatVec, (2*m.expertWidth+7)/8, m.topK, 128,
		[]*mtlBuf{mp.banks[0], m.expInRotBuf, m.expGateUpBuf, m.routeIDsBuf, m.centroids}, nil, unsafe.Pointer(&gateP), unsafe.Sizeof(gateP))
	m.appendBarrierLocked()

	rotActP := mtlRotateParams{
		cols: uint32(m.expertWidth), rounds: m.rotRounds,
		gateSoftcap: m.gateSoftcap, upSoftcap: m.upSoftcap,
	}
	m.appendOpLocked(mtlPipeSwiGLURotate, m.expertWidth/128, m.topK, 128,
		[]*mtlBuf{m.expGateUpBuf, m.expActRotBuf, m.permBuf, m.sign1Buf, m.sign2Buf}, nil, unsafe.Pointer(&rotActP), unsafe.Sizeof(rotActP))
	m.appendBarrierLocked()

	downGX := (m.hidden + 7) / 8
	if m.expertWidth == 512 {
		downGX = (m.hidden + 15) / 16
	}
	m.appendOpLocked(mtlPipeTQ3MatVec, downGX, m.topK, 128,
		[]*mtlBuf{mp.banks[1], m.expActRotBuf, m.expPartBuf, m.routeIDsBuf, m.centroids}, nil, unsafe.Pointer(&downP), unsafe.Sizeof(downP))
	m.appendBarrierLocked()

	redP := mtlReduceParams{uint32(m.hidden), uint32(m.topK), 1}
	m.appendOpLocked(mtlPipeExpertReduce, (m.hidden/4+255)/256, 1, 256,
		[]*mtlBuf{m.expPartBuf, m.routeWBuf, m.sharedOutBuf, m.expOutBuf}, nil, unsafe.Pointer(&redP), unsafe.Sizeof(redP))
	m.appendBarrierLocked()

	// 6. Output mix (injects MoE output into m.streamsBuf in-place!) + concurrent fused greedy vocab & state saves.
	m.appendRunResMixLocked(mp.outputMix, m.streamsBuf, m.expOutBuf, false, 1)
	blocks := min(1280, max(1, (m.vocabRows+7)/8))
	vg := mtlVocabGreedyParams{uint32(m.vocabRows), uint32(m.hidden), 0, uint32(blocks)}
	m.appendOpLocked(mtlPipeVocabGreedyB1, blocks, 1, 128,
		[]*mtlBuf{m.vocabBuf, m.mixedBuf, m.argmaxPart}, nil, unsafe.Pointer(&vg), unsafe.Sizeof(vg))
	m.appendCopyF32Locked(m.streamsBuf, 0, p.rawBuf, 0, width)
	if first && hasIndexer && p.idxSumSave != nil {
		m.appendCopyF32Locked(p.idxSumBuf, 0, p.idxSumSave, 0, m.idxShape.idxWidth)
	}
	m.appendBarrierLocked()

	// 7. Final greedy argmax reduction over persistent partials.
	vp := mtlVocabParams{uint32(m.vocabRows), uint32(blocks), 0, 0, 0}
	m.appendOpLocked(mtlPipeVocabArgmaxFinal, 1, 1, 128,
		[]*mtlBuf{m.argmaxPart, m.choicesStage}, nil, unsafe.Pointer(&vp), unsafe.Sizeof(vp))

	if _, err := m.execOpsLocked(); err != nil {
		return 0, false, err
	}
	m.stats.MTPDraftNanos += uint64(time.Since(started))

	if fusedCommit > 0 {
		p.pendingCommit = 0
		m.pendingMTPAnchor = nil
		if primeCount > 0 {
			m.stats.MTPPrimeTokens += uint64(primeCount)
		}
	}
	ch := m.choicesStage.i32Slice(2)
	tok, inv := ch[0], ch[1]
	if statusDst[0] != metalRecurrentMoERouterOK || inv != math.MaxInt32 || tok < 0 || int(tok) >= m.vocabRows {
		p.anchored = false
		return 0, false, nil
	}
	p.next = position + 1
	if first {
		p.position = p.next
		p.dirtyIdxSum = false
		p.anchored = true
	} else {
		p.dirtyIdxSum = true
	}
	m.stats.MTPDraftTokens++
	return tok, true, nil
}

// VerifyResidentDraft verifies 1..4 candidate tokens causally in a single Metal command buffer,
// saving per-step DeltaNet/PLE/indexer checkpoints on the fly so partial rejection rolls back
// in O(1) via Go pointer swaps (zero blit, zero replay!).
func (s *metalRecurrentMoESession) VerifyResidentDraft(input, rotary []float32, embeddings [][]float32, draft []int32) ([]int32, error) {
	m := s.model
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed || s.closed {
		return nil, fmt.Errorf("Metal RecurrentMoE session closed")
	}
	if len(draft) < 1 || len(draft) > backend.RecurrentMoEMaxDraftTokens {
		return nil, fmt.Errorf("invalid Metal RecurrentMoE draft size %d", len(draft))
	}
	n := len(draft) + 1
	if len(input) != n*m.hidden {
		return nil, fmt.Errorf("Metal RecurrentMoE draft input length %d != %d", len(input), n*m.hidden)
	}
	rotWords := 2 * m.idxShape.rotaryHalf
	if rotWords > 0 && len(rotary) != n*rotWords {
		return nil, fmt.Errorf("Metal RecurrentMoE draft rotary length %d != %d", len(rotary), n*rotWords)
	}
	if len(embeddings) != len(m.pleOrder) {
		return nil, fmt.Errorf("Metal RecurrentMoE draft PLE count %d != %d", len(embeddings), len(m.pleOrder))
	}
	if err := m.flushPendingMTPAnchorLocked(); err != nil {
		return nil, err
	}
	if err := m.flushPendingDFlashLocked(); err != nil {
		return nil, err
	}
	past := s.kvPos
	if s.mtp != nil && s.mtp.position != past {
		return nil, fmt.Errorf("Metal MTP target boundary is %d, want %d", s.mtp.position, past)
	}
	if err := s.ensureCkptLocked(n - 1); err != nil {
		return nil, err
	}

	items := make([]backend.RecurrentMoEBatchStepItem, n)
	for t := range n {
		pleIn := make([][]float32, len(embeddings))
		for i, emb := range embeddings {
			w := len(emb) / n
			pleIn[i] = emb[t*w : (t+1)*w]
		}
		var rot []float32
		if rotWords > 0 {
			rot = rotary[t*rotWords : (t+1)*rotWords]
		}
		items[t] = backend.RecurrentMoEBatchStepItem{
			Session:     s,
			Input:       input[t*m.hidden : (t+1)*m.hidden],
			Rotary:      rot,
			Embeddings:  pleIn,
			SkipReadout: false,
		}
	}

	results, err := m.stepResidentBatchLocked(items, true, false, true)
	if err != nil {
		return nil, err
	}

	accepted := make([]int32, 0, n)
	for i := range n {
		tok := results[i].GreedyToken
		accepted = append(accepted, tok)
		if i == len(draft) || tok != draft[i] {
			break
		}
	}
	committed := len(accepted)
	s.kvPos = past + committed

	// Zero-copy O(1) rollback when fewer than n tokens were accepted:
	// PtrTable[committed] (ckpt[committed-1]) already holds exact post-(committed-1) state!
	if committed < n {
		ck := committed - 1
		if s.deltaBuf != nil && s.ckptDelta[ck] != nil {
			s.deltaBuf, s.ckptDelta[ck] = s.ckptDelta[ck], s.deltaBuf
		}
		if s.pleBuf != nil && s.ckptPLE[ck] != nil {
			s.pleBuf, s.ckptPLE[ck] = s.ckptPLE[ck], s.pleBuf
		}
		if s.idxSumBuf != nil && s.ckptIdxSum[ck] != nil {
			s.idxSumBuf, s.ckptIdxSum[ck] = s.ckptIdxSum[ck], s.idxSumBuf
		}
		m.stats.DraftRollbacks++
	}

	if s.mtp != nil {
		// Defer MTP anchor + 1..3-token prime so it fuses into the very next DraftResidentMTP(first=true)
		// command buffer with ZERO extra GPU submit/sync round-trip!
		s.mtp.pendingCommit = committed
		s.mtp.anchored = true
		m.pendingMTPAnchor = s
	}
	if s.dflash != nil {
		// Defer committing the accepted prefix's captured target taps into DFlash2's sliding ring KV
		// so it fuses directly into the next DraftResidentDFlash command buffer (ZERO extra GPU submit!).
		s.dflash.pendingStart = past
		s.dflash.pendingCount = committed
		m.pendingDFlash = s
	}

	m.stats.DraftVerifyRounds++
	m.stats.DraftEvaluatedTokens += uint64(n)
	m.stats.DraftAcceptedTokens += uint64(committed - 1)
	return accepted, nil
}

// MaxDraftBatchTokens returns the maximum total tokens supported by VerifyResidentDraftBatch.
func (m *RecurrentMoEResident) MaxDraftBatchTokens() int {
	return metalRecurrentMoEMaxBatch
}

// VerifyResidentDraftBatch verifies multiple independent sessions' draft sequences
// concurrently in a single Metal command buffer, with per-session O(1) checkpoint rollback
// on partial rejection and batched DFlash2 context tap commits.
func (m *RecurrentMoEResident) VerifyResidentDraftBatch(reqItems []backend.RecurrentMoEDraftBatchItem) ([][]int32, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return nil, fmt.Errorf("Metal RecurrentMoE resident workspace closed")
	}
	if len(reqItems) == 0 {
		return nil, nil
	}
	if err := m.flushPendingMTPAnchorLocked(); err != nil {
		return nil, err
	}
	if err := m.flushPendingDFlashLocked(); err != nil {
		return nil, err
	}

	rotWords := 2 * m.idxShape.rotaryHalf
	seen := make(map[*metalRecurrentMoESession]bool, len(reqItems))
	groups := make([]mtlDraftSeqGroup, len(reqItems))
	pasts := make([]int, len(reqItems))
	total := 0
	for gi, req := range reqItems {
		s, ok := req.Session.(*metalRecurrentMoESession)
		if !ok || s == nil || s.model != m || s.closed {
			return nil, fmt.Errorf("invalid Metal RecurrentMoE draft batch session at %d", gi)
		}
		if seen[s] {
			return nil, fmt.Errorf("duplicate Metal RecurrentMoE session in draft batch at %d", gi)
		}
		seen[s] = true
		if len(req.Draft) < 1 || len(req.Draft) > backend.RecurrentMoEMaxDraftTokens {
			return nil, fmt.Errorf("invalid Metal RecurrentMoE draft size %d at %d", len(req.Draft), gi)
		}
		n := len(req.Draft) + 1
		if len(req.Input) != n*m.hidden {
			return nil, fmt.Errorf("Metal RecurrentMoE draft input length %d != %d at %d", len(req.Input), n*m.hidden, gi)
		}
		if rotWords > 0 && len(req.Rotary) != n*rotWords {
			return nil, fmt.Errorf("Metal RecurrentMoE draft rotary length %d != %d at %d", len(req.Rotary), n*rotWords, gi)
		}
		if len(req.Embeddings) != len(m.pleOrder) {
			return nil, fmt.Errorf("Metal RecurrentMoE draft PLE count %d != %d at %d", len(req.Embeddings), len(m.pleOrder), gi)
		}
		if total+n > metalRecurrentMoEMaxBatch {
			return nil, fmt.Errorf("Metal RecurrentMoE draft batch tokens %d exceed max %d", total+n, metalRecurrentMoEMaxBatch)
		}
		past := s.kvPos
		if s.mtp != nil && s.mtp.position != past {
			return nil, fmt.Errorf("Metal MTP target boundary is %d, want %d at %d", s.mtp.position, past, gi)
		}
		if err := s.ensureCkptLocked(n - 1); err != nil {
			return nil, err
		}
		groups[gi] = mtlDraftSeqGroup{session: s, offset: total, count: n}
		pasts[gi] = past
		total += n
	}

	stepItems := make([]backend.RecurrentMoEBatchStepItem, 0, total)
	for gi, req := range reqItems {
		s := groups[gi].session
		n := groups[gi].count
		for t := range n {
			pleIn := make([][]float32, len(req.Embeddings))
			for i, emb := range req.Embeddings {
				w := len(emb) / n
				pleIn[i] = emb[t*w : (t+1)*w]
			}
			var rot []float32
			if rotWords > 0 {
				rot = req.Rotary[t*rotWords : (t+1)*rotWords]
			}
			stepItems = append(stepItems, backend.RecurrentMoEBatchStepItem{
				Session:     s,
				Input:       req.Input[t*m.hidden : (t+1)*m.hidden],
				Rotary:      rot,
				Embeddings:  pleIn,
				SkipReadout: false,
			})
		}
	}

	results, err := m.stepResidentBatchWithGroupsLocked(stepItems, true, false, true, groups)
	if err != nil {
		return nil, err
	}

	allAccepted := make([][]int32, len(reqItems))
	committedList := make([]int, len(reqItems))
	dflashCount := 0
	singleDFlashIdx := -1
	for gi, req := range reqItems {
		g := groups[gi]
		s := g.session
		n := g.count
		past := pasts[gi]
		accepted := make([]int32, 0, n)
		for i := range n {
			tok := results[g.offset+i].GreedyToken
			accepted = append(accepted, tok)
			if i == len(req.Draft) || tok != req.Draft[i] {
				break
			}
		}
		committed := len(accepted)
		allAccepted[gi] = accepted
		committedList[gi] = committed
		s.kvPos = past + committed

		if committed < n {
			ck := committed - 1
			if s.deltaBuf != nil && s.ckptDelta[ck] != nil {
				s.deltaBuf, s.ckptDelta[ck] = s.ckptDelta[ck], s.deltaBuf
			}
			if s.pleBuf != nil && s.ckptPLE[ck] != nil {
				s.pleBuf, s.ckptPLE[ck] = s.ckptPLE[ck], s.pleBuf
			}
			if s.idxSumBuf != nil && s.ckptIdxSum[ck] != nil {
				s.idxSumBuf, s.ckptIdxSum[ck] = s.ckptIdxSum[ck], s.idxSumBuf
			}
			m.stats.DraftRollbacks++
		}

		if s.mtp != nil {
			// Cannot defer multiple MTP anchors cleanly when more than 1 group uses MTP.
			s.mtp.anchored = false
		}
		if s.dflash != nil {
			dflashCount++
			singleDFlashIdx = gi
		}
		m.stats.DraftVerifyRounds++
		m.stats.DraftEvaluatedTokens += uint64(n)
		m.stats.DraftAcceptedTokens += uint64(committed - 1)
	}

	if dflashCount == 1 && groups[singleDFlashIdx].offset == 0 {
		gi := singleDFlashIdx
		s := groups[gi].session
		s.dflash.pendingStart = pasts[gi]
		s.dflash.pendingCount = committedList[gi]
		m.pendingDFlash = s
	} else if dflashCount > 0 {
		m.ops = m.ops[:0]
		m.useRes = m.useRes[:0]
		m.useWritable = m.useWritable[:0]
		emitted := 0
		for gi, g := range groups {
			if g.session.dflash == nil {
				continue
			}
			if emitted > 0 {
				m.appendBarrierLocked()
			}
			m.appendDFlashCommitContextOffLocked(g.session, g.offset, pasts[gi], committedList[gi])
			emitted++
		}
		if _, err := m.execOpsLocked(); err != nil {
			return nil, err
		}
	}

	return allAccepted, nil
}
