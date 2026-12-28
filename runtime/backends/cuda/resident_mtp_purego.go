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

type residentMTP struct {
	hidden, embedding, hiddenNorm, embeddingNorm uint64
	attention                                    residentIndexedLayer
	attentionMix, expertMix, outputMix           residentMixLayer
	banks                                        [2]uint64
	shared                                       sharedExpertLayer
	router                                       uint64
	addEmbedding                                 uintptr
	normalize                                    int32
}

type residentMTPSequence struct {
	allocation, keys, values, anchor, anchorRotary, raw, rotary, embedding, control uint64
	bytes, capacity, position, next                                                 int
	embedOff, controlOff                                                            int
	hostStaging                                                                     []float32
	anchored                                                                        bool
	graphs                                                                          [2]uintptr
}

func (m *ResidentExperts) LoadRecurrentMoEMTP(w backend.RecurrentMoEMTPWeights, read backend.ExpertBankReader) error {
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	s, a := m.residual, m.indexed
	if r.lib == 0 || m.mtp != nil || read == nil || m.tq3 == 0 || s == nil || a == nil || m.shared == nil ||
		m.prefill.router == nil || m.greedyReadout.down == 0 || r.decodeGraphs == nil {
		return fmt.Errorf("MTP requires resident TQ3, indexed attention, BF16 MoE, and CUDA greedy readout graphs")
	}
	hidden, width := s.hidden, s.hidden*s.streams
	at := w.Attention
	shape := indexedAttentionShape{hidden, at.Heads, at.KVHeads, at.Width, at.RotaryHalf, at.MaxVisible}
	if shape != a.shape || !validPrefillEpsilon(at.Epsilon) || len(at.QueryNorm) != shape.width || len(at.KeyNorm) != shape.width ||
		len(w.HiddenNorm) != width || len(w.EmbeddingNorm) != hidden {
		return fmt.Errorf("MTP attention and embedding geometry differs from the target")
	}
	matrixBytes := 2 * hidden * m.shared.width
	if w.Shared.Width != m.shared.width || len(w.Shared.Gate) != matrixBytes || len(w.Shared.Up) != matrixBytes ||
		len(w.Shared.Down) != matrixBytes || len(w.Shared.Score) != 2*hidden || len(w.Router) != 2*hidden*m.numExperts {
		return fmt.Errorf("MTP MoE geometry differs from the target")
	}
	p := &residentMTP{}
	if w.NormalizeTopK {
		p.normalize = 1
	}
	p.attention.epsilon = at.Epsilon
	matrices := []prefillMatrix{
		{&p.hidden, w.Hidden, hidden, hidden}, {&p.embedding, w.Embedding, hidden, hidden},
		{&p.attention.q, at.Q, 2 * shape.output(), hidden}, {&p.attention.k, at.K, shape.stride(), hidden},
		{&p.attention.v, at.V, shape.stride(), hidden}, {&p.attention.output, at.Output, hidden, shape.output()},
	}
	vectors := []prefillVector{{&p.hiddenNorm, w.HiddenNorm}, {&p.embeddingNorm, w.EmbeddingNorm},
		{&p.attention.queryNorm, at.QueryNorm}, {&p.attention.keyNorm, at.KeyNorm}}
	for i, part := range []struct {
		source backend.ResidualMixWeights
		dest   *residentMixLayer
	}{{w.AttentionMix, &p.attentionMix}, {w.ExpertMix, &p.expertMix}, {w.OutputMix, &p.outputMix}} {
		w, d := part.source, part.dest
		injection := width * s.streams
		if i == 2 {
			injection = 0
		}
		if w.Streams != s.streams || !validPrefillEpsilon(w.Epsilon) || len(w.Norm) != width || len(w.Injection) != injection {
			return fmt.Errorf("MTP residual mixer %d geometry differs from the target", i)
		}
		d.epsilon = w.Epsilon
		matrices = append(matrices, prefillMatrix{&d.down, w.Down, s.rank, width}, prefillMatrix{&d.up, w.Up, width, s.rank})
		vectors = append(vectors, prefillVector{&d.norm, w.Norm})
		if injection != 0 {
			vectors = append(vectors, prefillVector{&d.inject, w.Injection})
		}
	}
	return r.withContext(func() (err error) {
		start := len(r.allocations)
		defer func() {
			if err != nil {
				for _, addr := range r.allocations[start:] {
					err = errors.Join(err, routedCUDAError("free incomplete MTP weights", r.d.free(addr)))
				}
				r.allocations = r.allocations[:start]
			}
		}()
		if err := r.loadPrefillKernels(prefillKernel{"eos_rmoe_mtp_add_embedding", &p.addEmbedding}); err != nil {
			return err
		}
		denseBytes, err := r.loadPrefillWeights(matrices, vectors...)
		if err != nil {
			return err
		}
		upload := func(ptr *uint64, value []byte) error {
			if err := r.allocate(ptr, len(value), false); err != nil {
				return err
			}
			return routedCUDAError("upload MTP weights", r.d.upload(*ptr, unsafe.Pointer(unsafe.SliceData(value)), uintptr(len(value))))
		}
		for _, part := range []struct {
			ptr   *uint64
			value []byte
		}{{&p.shared.gate, w.Shared.Gate}, {&p.shared.up, w.Shared.Up}, {&p.shared.down, w.Shared.Down},
			{&p.shared.score, w.Shared.Score}, {&p.router, w.Router}} {
			if err := upload(part.ptr, part.value); err != nil {
				return err
			}
			denseBytes += uint64(len(part.value))
		}
		p.shared.format = sharedFormatBF16
		var expertBytes uint64
		for bank, geometry := range [2][2]int{{2 * r.width, hidden}, {hidden, r.width}} {
			data, err := read(0, bank == 1)
			if err != nil {
				return fmt.Errorf("read stock MTP expert bank %d: %w", bank, err)
			}
			rows, cols := geometry[0], geometry[1]
			if len(data) != m.numExperts*backend.ExpertTQ3.MatrixBytes(rows, cols) {
				return fmt.Errorf("invalid MTP expert bank %d size", bank)
			}
			if m.tq3 == 2 {
				data, err = compactTQ3Bank(data, m.numExperts, rows, cols)
				if err != nil {
					return err
				}
			}
			if err := upload(&p.banks[bank], data); err != nil {
				return err
			}
			expertBytes += uint64(len(data))
		}
		m.mtp = p
		r.stats.ResidentMTPBytes = denseBytes + expertBytes
		r.stats.MTPResidentExpertBytes = expertBytes
		return nil
	})
}

func (s *deltaNetDecodeSession) StartResidentMTP(capacity int) (bool, error) {
	m := s.model
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if m.mtp == nil {
		return false, nil
	}
	if r.lib == 0 || s.failed || s.mtp != nil || s.indexed == nil || s.routed == nil ||
		m.prefillStack == nil || capacity != s.indexed.capacity || capacity > m.indexed.shape.maxVisible {
		return false, fmt.Errorf("invalid CUDA MTP session")
	}
	p := &residentMTPSequence{capacity: capacity}
	width, rotary := m.routedDecode.streamWords, m.routedDecode.rotaryWords
	kv := capacity * m.indexed.shape.stride()
	buffers := []prefillBuffer{{&p.keys, kv}, {&p.values, kv}, {&p.anchor, width}, {&p.anchorRotary, rotary},
		{&p.raw, width}, {&p.rotary, rotary}, {&p.embedding, r.hidden}, {&p.control, 4}}
	for _, b := range buffers {
		p.bytes += b.alignedWords() * 4
	}
	if err := r.withContext(func() error {
		return r.allocatePrefillBuffers(buffers...)
	}); err != nil {
		return false, err
	}
	p.embedOff = int((p.embedding - p.rotary) / 4)
	p.controlOff = int((p.control - p.rotary) / 4)
	p.hostStaging = make([]float32, p.controlOff+4)
	p.allocation = p.keys
	s.mtp = p
	return true, nil
}

// MTP globally normalizes the raw target streams, projects each stream with
// the same weights, and broadcasts the projection of the following token.
func (m *ResidentExperts) fuseMTP(hidden, embedding, dst uint64, tokens int) error {
	r, mix, p := m.r, m.residual, m.mtp
	const threads = 128
	h, width := int32(r.hidden), int32(r.hidden*mix.streams)
	for _, part := range []struct {
		src, norm, weight, tmp, out uint64
		cols                        int32
		sequences                   int
	}{{hidden, p.hiddenNorm, p.hidden, mix.input, dst, width, tokens * mix.streams},
		{embedding, p.embeddingNorm, p.embedding, mix.gates, mix.mixed, h, tokens}} {
		eps := p.outputMix.epsilon
		if err := r.gpuLaunch(mix.normalize, 1, tokens, threads, unsafe.Pointer(&part.src), unsafe.Pointer(&part.tmp),
			unsafe.Pointer(&part.norm), unsafe.Pointer(&part.cols), unsafe.Pointer(&eps)); err != nil {
			return err
		}
		quantized, err := mix.quantizeInput(r, part.tmp, int(h), part.sequences)
		if err != nil {
			return err
		}
		if err := mix.project(r, part.weight, part.tmp, part.out, int(h), int(h), part.sequences, quantized); err != nil {
			return err
		}
	}
	return r.gpuLaunch(p.addEmbedding, (int(width)+threads-1)/threads, tokens, threads,
		unsafe.Pointer(&dst), unsafe.Pointer(&mix.mixed), unsafe.Pointer(&h), unsafe.Pointer(&width))
}

func (s *deltaNetDecodeSession) primeMTP(hidden, embedding, rotary, dst uint64, tokens int) error {
	if tokens == 0 {
		return nil
	}
	m, seq := s.model, s.mtp
	if seq.position+tokens > seq.capacity {
		return fmt.Errorf("MTP KV capacity exceeded")
	}
	if err := s.enqueuePrimeMTP(hidden, embedding, rotary, dst, seq.position, tokens, 0); err != nil {
		return err
	}
	seq.position += tokens
	m.r.stats.MTPPrimeTokens += uint64(tokens)
	return nil
}

func (s *deltaNetDecodeSession) enqueuePrimeMTP(hidden, embedding, rotary, dst uint64, past, tokens int, devicePosition uint64) error {
	if tokens == 0 {
		return nil
	}
	m, seq := s.model, s.mtp
	if err := m.fuseMTP(hidden, embedding, dst, tokens); err != nil {
		return err
	}
	mix := m.mtp.attentionMix
	mix.inject = 0
	if tokens == 1 && m.residual.hasDecodeKernels() {
		if err := m.residual.forwardDecode(m.r, mix, dst, m.residual.mixed, m.residual.injection); err != nil {
			return err
		}
	} else {
		if err := m.residual.forward(m.r, mix, tokens, dst); err != nil {
			return err
		}
	}
	return m.indexed.primeWithPosition(m.r, m.mtp.attention, m.residual.mixed, rotary, seq.keys, seq.values, past, tokens, devicePosition)
}

func (s *deltaNetDecodeSession) primeMTPBridge() error {
	m, p := s.model, s.mtp
	if p == nil || !p.anchored {
		return nil
	}
	return s.primeMTP(p.anchor, m.prefill.input, p.anchorRotary, p.raw, 1)
}

// The last target state waits for its following token. Earlier states
// can prime the MTP KV directly using the shifted target input rows.
func (s *deltaNetDecodeSession) anchorMTP(tokens int) error {
	if s.mtp == nil {
		return nil
	}
	m := s.model
	var rotary uint64
	if m.indexed != nil {
		rotary = m.indexed.rotary
	}
	return s.anchorMTPWithInputs(tokens, m.prefill.input, rotary)
}

func (s *deltaNetDecodeSession) anchorMTPWithInputs(tokens int, inputAddr, rotaryAddr uint64) error {
	m, p := s.model, s.mtp
	if p == nil {
		return nil
	}
	hidden := m.prefillStack.streams
	widthBytes, rotaryBytes := uintptr(4*m.routedDecode.streamWords), uintptr(4*m.routedDecode.rotaryWords)
	last := uintptr(tokens - 1)
	r := m.r
	if err := routedCUDAError("copy MTP target anchor", r.d.copy(p.anchor, hidden+uint64(last*widthBytes), widthBytes)); err != nil {
		return err
	}
	if err := routedCUDAError("copy MTP anchor rotary", r.d.copy(p.anchorRotary, rotaryAddr+uint64(last*rotaryBytes), rotaryBytes)); err != nil {
		return err
	}
	if err := s.primeMTP(hidden, inputAddr+uint64(4*r.hidden), rotaryAddr, hidden, tokens-1); err != nil {
		return err
	}
	p.anchored = true
	return nil
}

// enqueueAnchorMTPGraph captures the MTP anchor copy and optional KV priming
// into the active CUDA graph stream using devicePosition (position-independent).
func (s *deltaNetDecodeSession) enqueueAnchorMTPGraph(tokens int, inputAddr, rotaryAddr, devicePosition uint64) error {
	m, p := s.model, s.mtp
	if p == nil {
		return nil
	}
	hidden := m.prefillStack.streams
	widthBytes, rotaryBytes := uintptr(4*m.routedDecode.streamWords), uintptr(4*m.routedDecode.rotaryWords)
	last := uintptr(tokens - 1)
	r := m.r
	copyBuf := func(label string, dst, src uint64, bytes uintptr) error {
		if r.launchStream != 0 && r.d.copyAsync != nil {
			return routedCUDAError(label, r.d.copyAsync(dst, src, bytes, r.launchStream))
		}
		return routedCUDAError(label, r.d.copy(dst, src, bytes))
	}
	if err := copyBuf("copy MTP target anchor", p.anchor, hidden+uint64(last*widthBytes), widthBytes); err != nil {
		return err
	}
	if err := copyBuf("copy MTP anchor rotary", p.anchorRotary, rotaryAddr+uint64(last*rotaryBytes), rotaryBytes); err != nil {
		return err
	}
	return s.enqueuePrimeMTP(hidden, inputAddr+uint64(4*r.hidden), rotaryAddr, hidden, 0, tokens-1, devicePosition)
}

func (s *deltaNetDecodeSession) commitMTPWithInputs(past, tokens int, inputAddr, rotaryAddr uint64) error {
	if s.mtp != nil && s.mtp.position != past {
		return fmt.Errorf("MTP target boundary is %d, want %d", s.mtp.position, past)
	}
	return s.anchorMTPWithInputs(tokens, inputAddr, rotaryAddr)
}

func (s *deltaNetDecodeSession) DraftResidentMTP(embedding, rotary []float32, first bool) (int32, bool, error) {
	m, seq := s.model, s.mtp
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 || s.noDraft || s.failed || seq == nil || !seq.anchored {
		return 0, false, nil
	}
	mode, position, source := 1, seq.next, seq.raw
	if first {
		mode, position, source = 0, seq.position, seq.anchor
	}
	if len(embedding) != r.hidden || len(rotary) != m.routedDecode.rotaryWords || position >= seq.capacity {
		return 0, false, fmt.Errorf("invalid resident MTP draft input")
	}
	start := time.Now()
	control := [4]int32{decodeRouterOK, 0, 0, int32(position)}
	err := r.withContext(func() error {
		copy(seq.hostStaging, rotary)
		copy(seq.hostStaging[seq.embedOff:], embedding)
		for i, v := range control {
			seq.hostStaging[seq.controlOff+i] = math.Float32frombits(uint32(v))
		}
		if err := routedCUDAError("upload MTP staging", r.d.upload(seq.rotary, unsafe.Pointer(&seq.hostStaging[0]), uintptr(4*len(seq.hostStaging)))); err != nil {
			return err
		}
		g := r.decodeGraphs
		if seq.graphs[mode] == 0 {
			exec, err := g.capture(r, func() error { return s.enqueueMTP(source) })
			if err != nil {
				return err
			}
			seq.graphs[mode] = exec
		}
		if err := routedCUDAError("launch MTP graph", g.launch(seq.graphs[mode], g.stream)); err != nil {
			return err
		}
		return routedCUDAError("read MTP draft", r.d.download(unsafe.Pointer(&control[0]), seq.control, 12))
	})
	if err != nil {
		return 0, false, err
	}
	r.stats.MTPDraftNanos += uint64(time.Since(start))
	if control[0] != decodeRouterOK || control[2] != math.MaxInt32 || control[1] < 0 || int(control[1]) >= m.vocabRows {
		seq.anchored = false
		return 0, false, nil
	}
	seq.next = position + 1
	if first {
		// The root uses a verified target token and target hidden state.
		seq.position = seq.next
	}
	r.stats.MTPDraftTokens++
	return control[1], true, nil
}

func (s *deltaNetDecodeSession) enqueueMTP(hidden uint64) error {
	m, seq := s.model, s.mtp
	r, mix, p := m.r, m.residual, m.mtp
	if err := m.fuseMTP(hidden, seq.embedding, seq.raw, 1); err != nil {
		return err
	}
	gates := mix.mixed + uint64(4*r.hidden)
	if err := mix.forwardDecode(r, p.attentionMix, seq.raw, mix.mixed, gates); err != nil {
		return err
	}
	a := m.indexed
	if err := a.forward(r, p.attention, mix.mixed, seq.rotary, seq.keys, seq.values, 0, seq.control+12, seq.capacity-1, 1); err != nil {
		return err
	}
	if err := mix.forwardDecodeAfterInject(r, p.expertMix, seq.raw, a.output, gates, mix.mixed, gates); err != nil {
		return err
	}
	forked := r.decodeGraphs.canFork(r) && m.shared != nil && m.shared.out != 0 && m.shared.tokens >= 1
	if forked {
		if err := r.decodeGraphs.fork(r, func() error {
			return m.shared.forwardWeightsStore(r, p.shared, 1, mix.mixed)
		}); err != nil {
			return err
		}
	}
	q := m.prefill.router
	if err := q.enqueueWeights(r, p.router, 1, m.numExperts, mix.mixed); err != nil {
		return err
	}
	if err := m.enqueueRouteSelection(0, 1, p.normalize, q.output, r.coef, m.ids, seq.control); err != nil {
		return err
	}
	if err := m.enqueueRoutedBanks(p.banks, mix.mixed, r.topK, [2]bool{}); err != nil {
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
		if err := m.shared.forwardWeights(r, p.shared, 1, mix.mixed, r.out); err != nil {
			return err
		}
	}
	return m.enqueueMixedGreedyReadoutAfterInject(p.outputMix, seq.raw, r.out, gates, seq.control+4)
}

func (s *deltaNetDecodeSession) closeResidentMTP() error {
	r, seq := s.model.r, s.mtp
	for i, graph := range seq.graphs {
		if graph != 0 {
			if err := r.decodeGraphs.release(graph); err != nil {
				return err
			}
			seq.graphs[i] = 0
		}
	}
	if err := r.freePrefillBuffer(seq.allocation, seq.bytes); err != nil {
		return err
	}
	s.mtp = nil
	return nil
}
