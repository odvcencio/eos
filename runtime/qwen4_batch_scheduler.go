package eosruntime

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"math/rand"
	"slices"
	"strings"
	"sync"

	"m31labs.dev/eos/runtime/backend"
)

type qwen4BatchChunkPipe struct {
	mu         sync.Mutex
	wantChunks bool
	chunks     []string
	done       bool
	result     GenerateResult
	err        error
	aborted    bool
	notify     chan struct{}
}

func newQwen4BatchChunkPipe(wantChunks bool) *qwen4BatchChunkPipe {
	return &qwen4BatchChunkPipe{
		wantChunks: wantChunks,
		notify:     make(chan struct{}, 1),
	}
}

func (p *qwen4BatchChunkPipe) signal() {
	select {
	case p.notify <- struct{}{}:
	default:
	}
}

func (p *qwen4BatchChunkPipe) push(chunk string) bool {
	p.mu.Lock()
	if p.aborted {
		p.mu.Unlock()
		return false
	}
	p.chunks = append(p.chunks, chunk)
	p.mu.Unlock()
	p.signal()
	return true
}

func (p *qwen4BatchChunkPipe) finish(res GenerateResult, err error) {
	p.mu.Lock()
	if !p.done {
		p.done = true
		p.result = res
		p.err = err
	}
	p.mu.Unlock()
	p.signal()
}

func (p *qwen4BatchChunkPipe) abort() {
	p.mu.Lock()
	p.aborted = true
	p.mu.Unlock()
}

func (p *qwen4BatchChunkPipe) isAborted() bool {
	p.mu.Lock()
	aborted := p.aborted
	p.mu.Unlock()
	return aborted
}

func (p *qwen4BatchChunkPipe) drain(ctx context.Context, emit func(string) error) (GenerateResult, error) {
	for {
		p.mu.Lock()
		chunks := p.chunks
		p.chunks = nil
		done := p.done
		res := p.result
		err := p.err
		p.mu.Unlock()

		for _, chunk := range chunks {
			if emit != nil {
				if emitErr := emit(chunk); emitErr != nil {
					p.abort()
					return res, emitErr
				}
			}
		}
		if done {
			return res, err
		}
		select {
		case <-p.notify:
		case <-ctx.Done():
			p.abort()
			return GenerateResult{}, ctx.Err()
		}
	}
}

type qwen4BatchReq struct {
	ctx      context.Context
	prompt   []int32
	opts     GenerateOptions
	limit    int
	mtpWidth int
	pipe     *qwen4BatchChunkPipe

	state      *Qwen4TextState
	device     *qwen4DeviceDecode
	verifier   backend.Qwen4DraftSession
	history    []int32
	result     GenerateResult
	rng        *rand.Rand
	rawText    strings.Builder
	emitted    string
	nextToken  int32
	stepCount  int
	stepInput  []float32
	stepRotary []float32
}

func (r *qwen4BatchReq) canceled() bool {
	return r.ctx.Err() != nil || r.pipe.isAborted()
}

func (r *qwen4BatchReq) acceptToken(m *Qwen4TextModel, token int32) bool {
	r.result.GeneratedTokens = append(r.result.GeneratedTokens, token)
	if r.history != nil {
		r.history = append(r.history, token)
	}
	r.stepCount++
	var matched bool
	stop := token == int32(m.cfg.EndToken) || slices.Contains(r.opts.StopTokenIDs, token)
	if !stop || !r.opts.KeepSpecialTokens {
		r.rawText.WriteString(r.opts.Tokenizer.DecodeWithOptions(r.result.GeneratedTokens[len(r.result.GeneratedTokens)-1:], !r.opts.KeepSpecialTokens))
	}
	r.result.GeneratedText, matched = trimStopString(r.rawText.String(), r.opts.StopStrings)
	final := r.stepCount == r.limit || stop || matched
	if r.pipe.wantChunks {
		visible := qwen4StreamPrefix(r.result.GeneratedText, r.opts.StopStrings, final)
		if len(visible) > len(r.emitted) && strings.HasPrefix(visible, r.emitted) {
			if r.pipe.push(visible[len(r.emitted):]) {
				r.emitted = visible
			}
		}
	}
	if final {
		r.result.GeneratedText = strings.ToValidUTF8(r.result.GeneratedText, "\uFFFD")
		if stop {
			r.result.StopReason = "eos"
		} else if matched {
			r.result.StopReason = "stop_string"
		}
		return true
	}
	r.nextToken = token
	return false
}

func (r *qwen4BatchReq) closeSession() error {
	if r.device == nil {
		return nil
	}
	dev := r.device
	r.device = nil
	r.verifier = nil
	if err := dev.delta.Close(); err != nil {
		return fmt.Errorf("close Qwen4 CUDA decode: %w", err)
	}
	return nil
}

type qwen4ExclusiveJob struct {
	ctx         context.Context
	fn          func() error
	done        chan error
	drainActive bool
}

type qwen4BatchScheduler struct {
	model    *Qwen4TextModel
	exec     backend.Qwen4BatchExecutor
	maxBatch int

	mu        sync.Mutex
	pending   []*qwen4BatchReq
	exclusive []*qwen4ExclusiveJob
	closed    bool

	wake       chan struct{}
	workerDone chan struct{}
	closeOnce  sync.Once
}

func newQwen4BatchScheduler(model *Qwen4TextModel, exec backend.Qwen4BatchExecutor, maxBatch int) *qwen4BatchScheduler {
	s := &qwen4BatchScheduler{
		model:      model,
		exec:       exec,
		maxBatch:   maxBatch,
		wake:       make(chan struct{}, 1),
		workerDone: make(chan struct{}),
	}
	go s.run()
	return s
}

func (s *qwen4BatchScheduler) signal() {
	select {
	case s.wake <- struct{}{}:
	default:
	}
}

func (s *qwen4BatchScheduler) submit(ctx context.Context, prompt []int32, opts GenerateOptions, limit, mtpWidth int,
	emit func(string) error) (GenerateResult, error) {
	if err := ctx.Err(); err != nil {
		return GenerateResult{}, err
	}
	req := &qwen4BatchReq{
		ctx:      ctx,
		prompt:   prompt,
		opts:     opts,
		limit:    limit,
		mtpWidth: mtpWidth,
		pipe:     newQwen4BatchChunkPipe(emit != nil),
	}
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return GenerateResult{}, fmt.Errorf("Qwen4 request canceled or server closed")
	}
	s.pending = append(s.pending, req)
	s.mu.Unlock()
	s.signal()
	return req.pipe.drain(ctx, emit)
}

func (s *qwen4BatchScheduler) runExclusive(ctx context.Context, fn func() error) error {
	return s.submitExclusive(ctx, false, fn)
}

func (s *qwen4BatchScheduler) runExclusiveDrained(ctx context.Context, fn func() error) error {
	return s.submitExclusive(ctx, true, fn)
}

func (s *qwen4BatchScheduler) submitExclusive(ctx context.Context, drainActive bool, fn func() error) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	job := &qwen4ExclusiveJob{ctx: ctx, fn: fn, done: make(chan error, 1), drainActive: drainActive}
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return fmt.Errorf("Qwen4 request canceled or server closed")
	}
	s.exclusive = append(s.exclusive, job)
	s.mu.Unlock()
	s.signal()
	select {
	case err := <-job.done:
		return err
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (s *qwen4BatchScheduler) close() {
	s.closeOnce.Do(func() {
		s.mu.Lock()
		s.closed = true
		s.mu.Unlock()
		s.signal()
		<-s.workerDone
	})
}

func isCUDAOutOfMemoryError(err error) bool {
	if err == nil {
		return false
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "out of memory") || strings.Contains(msg, "error 2")
}

func (s *qwen4BatchScheduler) run() {
	defer close(s.workerDone)
	var active []*qwen4BatchReq
	oomBackoff := false

	finishReq := func(req *qwen4BatchReq, err error) {
		closeErr := req.closeSession()
		if err == nil {
			err = closeErr
		} else if closeErr != nil {
			err = errors.Join(err, closeErr)
		}
		req.pipe.finish(req.result, err)
	}

	drainAll := func(err error) {
		for _, req := range active {
			finishReq(req, err)
		}
		active = nil
		s.mu.Lock()
		pending := s.pending
		s.pending = nil
		excl := s.exclusive
		s.exclusive = nil
		s.mu.Unlock()
		for _, req := range pending {
			req.pipe.finish(GenerateResult{}, err)
		}
		for _, job := range excl {
			job.done <- err
		}
	}

	for {
		// 1. Run any exclusive jobs (e.g. /v1/score, /v1/reason) safely between GPU steps.
		waitingDrain := false
		for {
			s.mu.Lock()
			if s.closed {
				s.mu.Unlock()
				drainAll(fmt.Errorf("Qwen4 request canceled or server closed"))
				return
			}
			var job *qwen4ExclusiveJob
			if len(s.exclusive) > 0 {
				if s.exclusive[0].drainActive && len(active) > 0 {
					waitingDrain = true
				} else {
					job = s.exclusive[0]
					s.exclusive = s.exclusive[1:]
				}
			}
			s.mu.Unlock()
			if job == nil {
				break
			}
			if job.ctx.Err() != nil {
				job.done <- job.ctx.Err()
				continue
			}
			job.done <- job.fn()
		}

		// 2. Reap any active requests canceled by clients.
		if len(active) > 0 {
			kept := active[:0]
			for _, req := range active {
				if req.canceled() {
					err := req.ctx.Err()
					if err == nil {
						err = context.Canceled
					}
					finishReq(req, err)
					oomBackoff = false
					continue
				}
				kept = append(kept, req)
			}
			active = kept
		}

		// 3. Admit pending requests up to maxBatch (unless OOM backoff or a drained exclusive job is waiting).
		for len(active) < s.maxBatch && !oomBackoff && !waitingDrain {
			s.mu.Lock()
			if s.closed {
				s.mu.Unlock()
				drainAll(fmt.Errorf("Qwen4 request canceled or server closed"))
				return
			}
			if len(s.pending) == 0 {
				s.mu.Unlock()
				break
			}
			req := s.pending[0]
			s.pending = s.pending[1:]
			hasMorePending := len(s.pending) > 0
			s.mu.Unlock()

			if req.canceled() {
				err := req.ctx.Err()
				if err == nil {
					err = context.Canceled
				}
				req.pipe.finish(GenerateResult{}, err)
				continue
			}

			admitted, requeue := s.admit(req, len(active), hasMorePending)
			if requeue {
				s.mu.Lock()
				s.pending = append([]*qwen4BatchReq{req}, s.pending...)
				s.mu.Unlock()
				oomBackoff = true
				break
			}
			if admitted {
				active = append(active, req)
			}
		}

		// 4. If idle, wait until new work or shutdown arrives.
		if len(active) == 0 {
			s.mu.Lock()
			if s.closed {
				s.mu.Unlock()
				drainAll(fmt.Errorf("Qwen4 request canceled or server closed"))
				return
			}
			idle := len(s.pending) == 0 && len(s.exclusive) == 0
			s.mu.Unlock()
			if idle {
				<-s.wake
			}
			continue
		}

		// 5. Solo speculative fast path (MTP / prompt lookup / DFlash2) when 1 request is active and queue is empty.
		if len(active) == 1 && active[0].verifier != nil {
			s.mu.Lock()
			queueEmpty := len(s.pending) == 0 && len(s.exclusive) == 0 && !s.closed
			s.mu.Unlock()
			if queueEmpty {
				handled, done := s.stepSoloDraft(active[0], finishReq)
				if done {
					active = active[:0]
					oomBackoff = false
					continue
				}
				if handled {
					continue
				}
			}
		}

		// 5b. Continuous batching x DFlash2: step greedy DFlash2 requests round-robin when enabled.
		if len(active) > 1 && s.model.batchDFlash {
			var nextActive []*qwen4BatchReq
			var batchReqs []*qwen4BatchReq
			ranDFlash := false
			for _, req := range active {
				if req.verifier != nil && req.device != nil && req.device.dflash != nil {
					handled, done := s.stepSoloDraft(req, finishReq)
					if done {
						oomBackoff = false
						ranDFlash = true
						continue
					}
					if handled {
						ranDFlash = true
						nextActive = append(nextActive, req)
						continue
					}
				}
				batchReqs = append(batchReqs, req)
			}
			if ranDFlash {
				if len(batchReqs) > 0 {
					if s.stepBatch(&batchReqs, finishReq) {
						oomBackoff = false
					}
					nextActive = append(nextActive, batchReqs...)
				}
				active = nextActive
				continue
			}
		}

		// 6. Lockstep CUDA-graphed batched decode across all active sequences.
		freed := s.stepBatch(&active, finishReq)
		if freed {
			oomBackoff = false
		}
	}
}

func (s *qwen4BatchScheduler) admit(req *qwen4BatchReq, activeCount int, hasMorePending bool) (admitted bool, requeue bool) {
	m := s.model
	capacity := len(req.prompt) + req.limit - 1
	// Only allocate per-sequence MTP KV when running completely solo.
	enableMTP := req.mtpWidth > 0 && req.opts.Temperature <= 0 && req.limit >= 3 && activeCount == 0 && !hasMorePending

	state, logits, device, err := m.prepareResidentPrompt(req.ctx, req.prompt, capacity, enableMTP)
	if err != nil {
		if device != nil {
			_ = device.delta.Close()
		}
		if activeCount > 0 && isCUDAOutOfMemoryError(err) && req.ctx.Err() == nil {
			return false, true
		}
		req.pipe.finish(GenerateResult{}, err)
		return false, false
	}
	if logits == nil {
		if device != nil {
			_ = device.delta.Close()
		}
		// Exceeds resident indexed-attention KV budget: run via serial fallback.
		res, genErr := m.generateSerial(req.ctx, req.prompt, req.opts, req.limit, req.mtpWidth, func(chunk string) error {
			if req.pipe.wantChunks && !req.pipe.push(chunk) {
				return context.Canceled
			}
			return nil
		}, nil, nil)
		req.pipe.finish(res, genErr)
		return false, false
	}

	req.state = state
	req.device = device
	req.result = GenerateResult{PromptTokens: req.prompt, GeneratedTokens: make([]int32, 0, req.limit), StopReason: "max_tokens"}
	req.rng = rand.New(rand.NewSource(req.opts.Seed))

	for id, value := range logits {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			closeErr := req.closeSession()
			err := fmt.Errorf("Qwen4 vocabulary logit %d is non-finite", id)
			if closeErr != nil {
				err = errors.Join(err, closeErr)
			}
			req.pipe.finish(req.result, err)
			return false, false
		}
	}
	firstTok := sampleLogits(logits, req.opts.Temperature, req.opts.TopK, req.opts.TopP, req.rng)

	if m.draftRead != nil && req.opts.Temperature <= 0 && device.greedyReadout != nil {
		if device.dflash != nil {
			req.verifier, _ = device.delta.(backend.Qwen4DraftSession)
			if req.verifier != nil && m.dflashPromptLookup {
				req.history = append(make([]int32, 0, len(req.prompt)+req.limit), req.prompt...)
			}
		} else if req.mtpWidth > 0 && device.mtp != nil {
			req.verifier, _ = device.delta.(backend.Qwen4DraftSession)
		} else if m.mtpDraftTokens == 0 && req.mtpWidth == 0 {
			if v, ok := device.delta.(backend.Qwen4DraftSession); ok {
				req.verifier = v
				req.history = append(make([]int32, 0, len(req.prompt)+req.limit), req.prompt...)
			}
		}
	}

	final := req.acceptToken(m, firstTok)
	if final || req.canceled() {
		var err error
		if !final && req.canceled() {
			err = req.ctx.Err()
			if err == nil {
				err = context.Canceled
			}
		}
		closeErr := req.closeSession()
		if err == nil {
			err = closeErr
		} else if closeErr != nil {
			err = errors.Join(err, closeErr)
		}
		req.pipe.finish(req.result, err)
		return false, false
	}

	req.stepInput = make([]float32, m.cfg.HiddenSize)
	if device.rotary != nil {
		req.stepRotary = make([]float32, 2*len(device.rotary.invFrequency))
	}
	return true, false
}

func (s *qwen4BatchScheduler) stepSoloDraft(req *qwen4BatchReq, finishReq func(*qwen4BatchReq, error)) (handled bool, done bool) {
	m := s.model
	draftLimit := min(backend.Qwen4MaxDraftTokens, m.prefillBlockSize-1, req.limit-req.stepCount-1)
	if draftLimit <= 0 {
		return false, false
	}
	var draft []int32
	var err error
	if req.device.dflash != nil {
		if m.dflashPromptLookup && req.history != nil {
			if pl := qwen4PromptDraft(req.history, draftLimit); len(pl) >= 4 {
				draft = pl
			}
		}
		if len(draft) == 0 {
			draft, err = m.proposeDFlash(req.nextToken, draftLimit, req.state, req.device, req.opts.StopTokenIDs)
			if err != nil {
				finishReq(req, fmt.Errorf("propose DFlash2 draft after token %d: %w", req.stepCount, err))
				return true, true
			}
		}
	} else if req.device.mtp != nil {
		draft, err = m.proposeMTP(req.nextToken, min(draftLimit, req.mtpWidth), req.state, req.device, req.opts.StopTokenIDs)
		if err != nil {
			finishReq(req, fmt.Errorf("propose MTP draft after token %d: %w", req.stepCount, err))
			return true, true
		}
	} else {
		draft = qwen4PromptDraft(req.history, draftLimit)
	}
	if len(draft) > 0 {
		pending, err := m.verifyPromptDraft(req.nextToken, draft, req.state, req.device, req.verifier)
		if err != nil {
			finishReq(req, fmt.Errorf("verify draft after token %d: %w", req.stepCount, err))
			return true, true
		}
		if len(pending) > 0 {
			for _, tok := range pending {
				final := req.acceptToken(m, tok)
				if final || req.canceled() {
					var runErr error
					if !final && req.canceled() {
						runErr = req.ctx.Err()
						if runErr == nil {
							runErr = context.Canceled
						}
					}
					finishReq(req, runErr)
					return true, true
				}
			}
			return true, false
		}
	}
	if req.device.mtp != nil || req.device.dflash != nil {
		req.verifier = nil
	}
	return false, false
}

func (s *qwen4BatchScheduler) gatherBatchInputs(active []*qwen4BatchReq) ([]backend.Qwen4BatchStepItem, error) {
	m := s.model
	hidden := m.cfg.HiddenSize
	batch := len(active)

	if m.prefetchPLE != nil {
		var rows []Qwen4TensorRow
		for _, req := range active {
			for _, layer := range req.device.pleLayers {
				p := m.layers[layer].ple
				for _, row := range p.rows(int(req.nextToken), req.state.layers[layer].ple.tokens) {
					rows = append(rows, p.embeddingRow(row))
				}
			}
		}
		if len(rows) > 0 {
			if err := m.prefetchPLE(rows); err != nil {
				return nil, fmt.Errorf("prefetch Qwen4 batch n-gram rows: %w", err)
			}
		}
	}

	// Fast path: issue one deduplicated batched async I/O pass across all active sequences.
	gatheredViaBatch := false
	if m.preparedPLEBatch != nil {
		type targetSlot struct {
			dst   []float32
			width int
		}
		embedTensor := qwen4LanguageModel + "embed_tokens.weight"
		seen := make(map[Qwen4TensorRow]int, batch*20)
		uniqueReqs := make([]Qwen4TensorRow, 0, batch*20)
		targets := make([][]targetSlot, 0, batch*20)
		addReq := func(row Qwen4TensorRow, dst []float32, width int) {
			if idx, ok := seen[row]; ok {
				targets[idx] = append(targets[idx], targetSlot{dst: dst, width: width})
				return
			}
			seen[row] = len(uniqueReqs)
			uniqueReqs = append(uniqueReqs, row)
			targets = append(targets, []targetSlot{{dst: dst, width: width}})
		}
		for _, req := range active {
			addReq(Qwen4TensorRow{Tensor: embedTensor, Index: int64(req.nextToken)}, req.stepInput, hidden)
			for i, layer := range req.device.pleLayers {
				p := m.layers[layer].ple
				rows := p.rows(int(req.nextToken), req.state.layers[layer].ple.tokens)
				headWidth := p.embedWidth / len(rows)
				buf := req.device.pleInputs[i]
				for h, rowID := range rows {
					addReq(p.embeddingRow(rowID), buf[h*headWidth:(h+1)*headWidth], headWidth)
				}
			}
		}
		fetched, err := m.preparedPLEBatch(uniqueReqs)
		if err == nil {
			for idx, data := range fetched {
				slots := targets[idx]
				width := slots[0].width
				if !slices.Equal(data.Shape, []int64{int64(width)}) {
					return nil, fmt.Errorf("Qwen4 tensor %q shape %v, want [%d]", uniqueReqs[idx].Tensor, data.Shape, width)
				}
				if err := decodeSafeTensorFloat32Into(slots[0].dst, data); err != nil {
					return nil, err
				}
				for _, dup := range slots[1:] {
					copy(dup.dst, slots[0].dst)
				}
			}
			gatheredViaBatch = true
		} else if !errors.Is(err, fs.ErrNotExist) {
			return nil, err
		}
	}

	if !gatheredViaBatch {
		errs := make([]error, batch)
		var wg sync.WaitGroup
		for b, req := range active {
			wg.Go(func() {
				row := int64(req.nextToken)
				if err := qwen4TensorInto(req.stepInput, m.read, qwen4LanguageModel+"embed_tokens.weight", &row, int64(hidden)); err != nil {
					errs[b] = err
					return
				}
				for i, layer := range req.device.pleLayers {
					p := m.layers[layer].ple
					prev := req.state.layers[layer].ple.tokens
					if m.preparedPLERead != nil {
						err := p.readEmbeddingsParallel(m.preparedPLERead, req.device.pleInputs[i], int(req.nextToken), prev)
						if err == nil {
							continue
						}
						if !errors.Is(err, fs.ErrNotExist) {
							errs[b] = fmt.Errorf("Qwen4 layer %d PLE: %w", layer, err)
							return
						}
					}
					if err := p.readEmbeddingsParallel(p.read, req.device.pleInputs[i], int(req.nextToken), prev); err != nil {
						errs[b] = fmt.Errorf("Qwen4 layer %d PLE: %w", layer, err)
						return
					}
				}
			})
		}
		wg.Wait()
		for _, err := range errs {
			if err != nil {
				return nil, err
			}
		}
	}

	compactReadout := false
	if cr, ok := s.exec.(backend.Qwen4CompactReadoutExecutor); ok && cr.SupportsCompactReadout() {
		compactReadout = true
	}

	items := make([]backend.Qwen4BatchStepItem, batch)
	for b, req := range active {
		if req.device.rotary != nil {
			sine, cosine := req.device.rotary.rotary(req.state.position)
			copy(req.stepRotary, sine)
			copy(req.stepRotary[len(sine):], cosine)
		}
		useCompactTopK := compactReadout && req.opts.Temperature > 0 && req.opts.TopK > 0 && req.opts.TopK <= backend.Qwen4BatchMaxTopK
		item := backend.Qwen4BatchStepItem{
			Session:    req.device.delta,
			Input:      req.stepInput,
			Rotary:     req.stepRotary,
			Embeddings: req.device.pleInputs,
			NeedLogits: req.opts.Temperature > 0 && !useCompactTopK,
		}
		if useCompactTopK {
			item.TopK = req.opts.TopK
		}
		items[b] = item
	}
	return items, nil
}

func (s *qwen4BatchScheduler) stepBatch(activePtr *[]*qwen4BatchReq, finishReq func(*qwen4BatchReq, error)) (freed bool) {
	active := *activePtr
	m := s.model
	items, err := s.gatherBatchInputs(active)
	if err != nil {
		for _, req := range active {
			finishReq(req, fmt.Errorf("prepare batched Qwen4 decode: %w", err))
		}
		*activePtr = active[:0]
		return true
	}

	results, err := s.exec.StepResidentBatch(items)
	if err != nil {
		for _, req := range active {
			finishReq(req, fmt.Errorf("batched Qwen4 decode: %w", err))
		}
		*activePtr = active[:0]
		return true
	}

	kept := active[:0]
	for b, req := range active {
		m.advanceRoutedTextState(req.state, req.device, []int32{req.nextToken})
		req.state.position++
		if req.device.mtp != nil || req.device.dflash != nil {
			// StepResidentBatch advances outside the speculative draft boundary; stay on batched decode.
			req.verifier = nil
		}

		var tok int32
		if req.opts.Temperature <= 0 {
			tok = results[b].GreedyToken
		} else if items[b].TopK > 0 {
			if len(results[b].TopKIDs) == 0 || len(results[b].TopKLogits) != len(results[b].TopKIDs) {
				finishReq(req, fmt.Errorf("Qwen4 batched slot %d missing compact Top-K output", b))
				freed = true
				continue
			}
			tok, _, _ = sampleTopKWithMetrics(results[b].TopKIDs, results[b].TopKLogits,
				results[b].LogZ, results[b].Entropy, false, req.opts.Temperature, req.opts.TopK, req.opts.TopP, req.rng)
		} else {
			logits := results[b].Logits
			nonFinite := -1
			for id, value := range logits {
				if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
					nonFinite = id
					break
				}
			}
			if nonFinite >= 0 {
				finishReq(req, fmt.Errorf("Qwen4 vocabulary logit %d is non-finite", nonFinite))
				freed = true
				continue
			}
			tok = sampleLogits(logits, req.opts.Temperature, req.opts.TopK, req.opts.TopP, req.rng)
		}

		final := req.acceptToken(m, tok)
		if final || req.canceled() {
			var runErr error
			if !final && req.canceled() {
				runErr = req.ctx.Err()
				if runErr == nil {
					runErr = context.Canceled
				}
			}
			finishReq(req, runErr)
			freed = true
			continue
		}
		kept = append(kept, req)
	}
	*activePtr = kept
	return freed
}
