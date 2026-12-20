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

type recurrentMoEBatchChunkPipe struct {
	mu                 sync.Mutex
	wantChunks         bool
	chunks             []string
	cachedReady        bool
	cachedPromptTokens int
	done               bool
	result             GenerateResult
	err                error
	aborted            bool
	notify             chan struct{}
}

func newRecurrentMoEBatchChunkPipe(wantChunks bool) *recurrentMoEBatchChunkPipe {
	return &recurrentMoEBatchChunkPipe{
		wantChunks: wantChunks,
		notify:     make(chan struct{}, 1),
	}
}

func (p *recurrentMoEBatchChunkPipe) setCachedPromptTokens(n int) {
	p.mu.Lock()
	p.cachedPromptTokens = n
	p.cachedReady = true
	p.mu.Unlock()
	p.signal()
}

func (p *recurrentMoEBatchChunkPipe) signal() {
	select {
	case p.notify <- struct{}{}:
	default:
	}
}

func (p *recurrentMoEBatchChunkPipe) push(chunk string) bool {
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

func (p *recurrentMoEBatchChunkPipe) finish(res GenerateResult, err error) {
	p.mu.Lock()
	if !p.done {
		p.done = true
		p.result = res
		p.err = err
	}
	p.mu.Unlock()
	p.signal()
}

func (p *recurrentMoEBatchChunkPipe) abort() {
	p.mu.Lock()
	p.aborted = true
	p.mu.Unlock()
}

func (p *recurrentMoEBatchChunkPipe) isAborted() bool {
	p.mu.Lock()
	aborted := p.aborted
	p.mu.Unlock()
	return aborted
}

func (p *recurrentMoEBatchChunkPipe) drain(ctx context.Context, emit func(string) error, onCached func(int)) (GenerateResult, error) {
	cachedDelivered := false
	for {
		p.mu.Lock()
		cachedReady := p.cachedReady
		cachedTokens := p.cachedPromptTokens
		chunks := p.chunks
		p.chunks = nil
		done := p.done
		res := p.result
		err := p.err
		p.mu.Unlock()

		if cachedReady && !cachedDelivered {
			cachedDelivered = true
			if onCached != nil {
				onCached(cachedTokens)
			}
		}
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

type recurrentMoEBatchReq struct {
	ctx      context.Context
	prompt   []int32
	opts     GenerateOptions
	limit    int
	mtpWidth int
	pipe     *recurrentMoEBatchChunkPipe

	state              *RecurrentMoETextState
	device             *recurrentMoEDeviceDecode
	deviceCap          int
	cachedPromptTokens int
	verifier           backend.RecurrentMoEDraftSession
	history    []int32
	result     GenerateResult
	rng        *rand.Rand
	rawText    strings.Builder
	cursor     recurrentMoEStreamCursor
	nextToken  int32
	stepCount  int
	stepInput  []float32
	stepRotary []float32
}

func (r *recurrentMoEBatchReq) canceled() bool {
	return r.ctx.Err() != nil || r.pipe.isAborted()
}

func (r *recurrentMoEBatchReq) acceptToken(m *RecurrentMoETextModel, token int32) bool {
	r.result.GeneratedTokens = append(r.result.GeneratedTokens, token)
	if r.history != nil {
		r.history = append(r.history, token)
	}
	r.stepCount++
	var matched bool
	previous := r.rawText.Len()
	stop := token == int32(m.cfg.EndToken) || slices.Contains(r.opts.StopTokenIDs, token)
	if !stop || !r.opts.KeepSpecialTokens {
		r.rawText.WriteString(r.opts.Tokenizer.DecodeWithOptions(r.result.GeneratedTokens[len(r.result.GeneratedTokens)-1:], !r.opts.KeepSpecialTokens))
	}
	r.result.GeneratedText, matched = trimRecurrentMoEStopString(r.rawText.String(), previous, r.opts.StopStrings)
	stop = stop || (r.opts.recurrentMoEGrammar != nil && r.opts.recurrentMoEGrammar.complete)
	final := r.stepCount == r.limit || stop || matched
	if r.pipe.wantChunks {
		if delta := r.cursor.next(r.result.GeneratedText, r.opts.StopStrings, final); delta != "" {
			r.pipe.push(delta)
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

func (r *recurrentMoEBatchReq) closeSession() error {
	if r.device == nil {
		return nil
	}
	dev := r.device
	r.device = nil
	r.verifier = nil
	if err := dev.delta.Close(); err != nil {
		return fmt.Errorf("close RecurrentMoE CUDA decode: %w", err)
	}
	return nil
}

type recurrentMoEExclusiveJob struct {
	ctx         context.Context
	fn          func() error
	done        chan error
	drainActive bool
}

type batchTargetSlot struct {
	dst   []float32
	width int
}

type recurrentMoEBatchScheduler struct {
	model             *RecurrentMoETextModel
	exec              backend.RecurrentMoEBatchExecutor
	promptCache       *recurrentMoEPromptCache
	maxBatch          int
	interleavePrefill bool

	mu        sync.Mutex
	pending   []*recurrentMoEBatchReq
	exclusive []*recurrentMoEExclusiveJob
	closed    bool

	wake       chan struct{}
	workerDone chan struct{}
	closeOnce  sync.Once

	pleRowsScratch    []RecurrentMoETensorRow
	gatherSeen        map[RecurrentMoETensorRow]int
	gatherUnique      []RecurrentMoETensorRow
	gatherTargetLists [][]batchTargetSlot
	gatherTargetFlat  []batchTargetSlot
	gatherItems       []backend.RecurrentMoEBatchStepItem
	gatherErrs        []error
}

func newRecurrentMoEBatchScheduler(model *RecurrentMoETextModel, exec backend.RecurrentMoEBatchExecutor, maxBatch int, interleavePrefill bool, promptCache *recurrentMoEPromptCache) *recurrentMoEBatchScheduler {
	s := &recurrentMoEBatchScheduler{
		model:             model,
		exec:              exec,
		promptCache:       promptCache,
		maxBatch:          maxBatch,
		interleavePrefill: interleavePrefill,
		wake:              make(chan struct{}, 1),
		workerDone:        make(chan struct{}),
	}
	go s.run()
	return s
}

func (s *recurrentMoEBatchScheduler) signal() {
	select {
	case s.wake <- struct{}{}:
	default:
	}
}

func (s *recurrentMoEBatchScheduler) submit(ctx context.Context, prompt []int32, opts GenerateOptions, limit, mtpWidth int,
	emit func(string) error, onCached func(int)) (GenerateResult, error) {
	if err := ctx.Err(); err != nil {
		return GenerateResult{}, err
	}
	req := &recurrentMoEBatchReq{
		ctx:      ctx,
		prompt:   prompt,
		opts:     opts,
		limit:    limit,
		mtpWidth: mtpWidth,
		pipe:     newRecurrentMoEBatchChunkPipe(emit != nil),
	}
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return GenerateResult{}, fmt.Errorf("RecurrentMoE request canceled or server closed")
	}
	s.pending = append(s.pending, req)
	s.mu.Unlock()
	s.signal()
	return req.pipe.drain(ctx, emit, onCached)
}

func (s *recurrentMoEBatchScheduler) runExclusive(ctx context.Context, fn func() error) error {
	return s.submitExclusive(ctx, false, fn)
}

func (s *recurrentMoEBatchScheduler) runExclusiveDrained(ctx context.Context, fn func() error) error {
	return s.submitExclusive(ctx, true, fn)
}

func (s *recurrentMoEBatchScheduler) submitExclusive(ctx context.Context, drainActive bool, fn func() error) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	job := &recurrentMoEExclusiveJob{ctx: ctx, fn: fn, done: make(chan error, 1), drainActive: drainActive}
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return fmt.Errorf("RecurrentMoE request canceled or server closed")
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

func (s *recurrentMoEBatchScheduler) close() {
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

func (s *recurrentMoEBatchScheduler) run() {
	defer close(s.workerDone)
	var active []*recurrentMoEBatchReq
	oomBackoff := false

	finishReq := func(req *recurrentMoEBatchReq, err error) {
		if err == nil && !req.canceled() && req.device != nil && req.state != nil &&
			s.promptCache != nil && s.promptCache.limit > 0 && !s.promptCache.moveOnly &&
			len(req.result.GeneratedTokens) > 0 && req.deviceCap > 0 {
			cachedTokens := append(slices.Clone(req.prompt), req.result.GeneratedTokens[:len(req.result.GeneratedTokens)-1]...)
			if req.state.position == len(cachedTokens) &&
				s.promptCache.rememberResident(s.model, cachedTokens, req.state, nil, req.device, req.deviceCap, s.model.residentSessionBytes(req.deviceCap), false) {
				req.device = nil
				req.verifier = nil
			}
		}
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
				drainAll(fmt.Errorf("RecurrentMoE request canceled or server closed"))
				return
			}
			var job *recurrentMoEExclusiveJob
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
				drainAll(fmt.Errorf("RecurrentMoE request canceled or server closed"))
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

			// Run decode on the same worker while prefill is between blocks.
			// Speculative sessions need their own draft boundaries.
			var betweenBlocks func()
			if s.interleavePrefill && len(active) > 0 {
				betweenBlocks = func() {
					if len(active) == 0 {
						return
					}
					for _, r := range active {
						if r.verifier != nil {
							return
						}
					}
					s.stepBatch(&active, finishReq)
				}
			}
			admitted, requeue := s.admit(req, len(active), hasMorePending, betweenBlocks)
			if requeue {
				s.mu.Lock()
				s.pending = append(s.pending, nil)
				copy(s.pending[1:], s.pending[:len(s.pending)-1])
				s.pending[0] = req
				s.mu.Unlock()
				oomBackoff = len(active) > 0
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
				drainAll(fmt.Errorf("RecurrentMoE request canceled or server closed"))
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

		// 5b. Continuous batching x DFlash2: batch-verify multiple greedy DFlash2 requests in ONE
		// resident forward pass when supported, otherwise fall back to round-robin.
		if len(active) > 1 && s.model.batchDFlash {
			var nextActive []*recurrentMoEBatchReq
			var batchReqs []*recurrentMoEBatchReq
			var specReqs []*recurrentMoEBatchReq
			for _, req := range active {
				if req.verifier != nil && req.device != nil && req.device.dflash != nil {
					specReqs = append(specReqs, req)
				} else {
					batchReqs = append(batchReqs, req)
				}
			}
			if len(specReqs) > 0 {
				ranDFlash := false
				if batchDraftExec, ok := s.exec.(backend.RecurrentMoEDraftBatchExecutor); ok && len(specReqs) >= 2 && batchDraftExec.MaxDraftBatchTokens() >= 4 {
					maxTok := batchDraftExec.MaxDraftBatchTokens()
					perReqCap := max(1, maxTok/len(specReqs)-1)
					type preparedSpec struct {
						req    *recurrentMoEBatchReq
						tokens []int32
						draft  []int32
						item   backend.RecurrentMoEDraftBatchItem
					}
					var prepared []preparedSpec
					for _, req := range specReqs {
						m := s.model
						draftLimit := min(backend.RecurrentMoEMaxDraftTokens, m.prefillBlockSize-1, req.limit-req.stepCount-1, perReqCap)
						if draftLimit <= 0 {
							batchReqs = append(batchReqs, req)
							continue
						}
						var draft []int32
						var err error
						if m.dflashPromptLookup && req.history != nil {
							if pl := recurrentMoEPromptDraft(req.history, draftLimit); len(pl) >= 4 {
								draft = pl
							}
						}
						if len(draft) == 0 {
							draft, err = m.proposeDFlash(req.nextToken, draftLimit, req.state, req.device, req.opts.StopTokenIDs)
							if err != nil {
								finishReq(req, fmt.Errorf("propose DFlash2 draft after token %d: %w", req.stepCount, err))
								oomBackoff = false
								ranDFlash = true
								continue
							}
						}
						if len(draft) == 0 {
							req.verifier = nil
							batchReqs = append(batchReqs, req)
							continue
						}
						tokens, input, rotary, embeddings, err := m.preparePromptDraftInputs(req.nextToken, draft, req.state, req.device)
						if err != nil {
							finishReq(req, fmt.Errorf("prepare DFlash2 draft after token %d: %w", req.stepCount, err))
							oomBackoff = false
							ranDFlash = true
							continue
						}
						if len(tokens) == 0 {
							req.verifier = nil
							batchReqs = append(batchReqs, req)
							continue
						}
						prepared = append(prepared, preparedSpec{
							req:    req,
							tokens: tokens,
							draft:  draft,
							item: backend.RecurrentMoEDraftBatchItem{
								Session:    req.device.delta,
								Input:      input,
								Rotary:     rotary,
								Embeddings: embeddings,
								Draft:      draft,
							},
						})
					}
					if len(prepared) == 1 {
						p := prepared[0]
						reply, err := p.req.verifier.VerifyResidentDraft(p.item.Input, p.item.Rotary, p.item.Embeddings, p.draft)
						ranDFlash = true
						if err != nil {
							finishReq(p.req, fmt.Errorf("verify draft after token %d: %w", p.req.stepCount, err))
							oomBackoff = false
						} else if len(reply) > 0 {
							s.model.advanceRoutedTextState(p.req.state, p.req.device, p.tokens[:len(reply)])
							p.req.state.position += len(reply)
							finished := false
							for _, tok := range reply {
								final := p.req.acceptToken(s.model, tok)
								if final || p.req.canceled() {
									var runErr error
									if !final && p.req.canceled() {
										runErr = p.req.ctx.Err()
										if runErr == nil {
											runErr = context.Canceled
										}
									}
									finishReq(p.req, runErr)
									oomBackoff = false
									finished = true
									break
								}
							}
							if !finished {
								nextActive = append(nextActive, p.req)
							}
						} else {
							p.req.verifier = nil
							batchReqs = append(batchReqs, p.req)
						}
					} else if len(prepared) >= 2 {
						draftItems := make([]backend.RecurrentMoEDraftBatchItem, len(prepared))
						for i, p := range prepared {
							draftItems[i] = p.item
						}
						replies, err := batchDraftExec.VerifyResidentDraftBatch(draftItems)
						ranDFlash = true
						if err != nil {
							for _, p := range prepared {
								finishReq(p.req, fmt.Errorf("batch verify draft after token %d: %w", p.req.stepCount, err))
							}
							oomBackoff = false
						} else {
							for i, p := range prepared {
								var reply []int32
								if i < len(replies) {
									reply = replies[i]
								}
								if len(reply) == 0 {
									p.req.verifier = nil
									batchReqs = append(batchReqs, p.req)
									continue
								}
								s.model.advanceRoutedTextState(p.req.state, p.req.device, p.tokens[:len(reply)])
								p.req.state.position += len(reply)
								finished := false
								for _, tok := range reply {
									final := p.req.acceptToken(s.model, tok)
									if final || p.req.canceled() {
										var runErr error
										if !final && p.req.canceled() {
											runErr = p.req.ctx.Err()
											if runErr == nil {
												runErr = context.Canceled
											}
										}
										finishReq(p.req, runErr)
										oomBackoff = false
										finished = true
										break
									}
								}
								if !finished {
									nextActive = append(nextActive, p.req)
								}
							}
						}
					}
				} else {
					for _, req := range specReqs {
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
						batchReqs = append(batchReqs, req)
					}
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
		}

		// 6. Lockstep CUDA-graphed batched decode across all active sequences.
		freed := s.stepBatch(&active, finishReq)
		if freed {
			oomBackoff = false
		}
	}
}

func (s *recurrentMoEBatchScheduler) admit(req *recurrentMoEBatchReq, activeCount int, hasMorePending bool, betweenBlocks func()) (admitted bool, requeue bool) {
	m := s.model
	capacity := len(req.prompt) + req.limit - 1
	penalties := hasLogitPenalties(req.opts)
	// Only allocate per-sequence MTP KV when running completely solo without prefix caching.
	enableMTP := req.mtpWidth > 0 && req.opts.Temperature <= 0 && !penalties && req.limit >= 3 && activeCount == 0 && !hasMorePending && (s.promptCache == nil || s.promptCache.limit <= 0)

	if s.promptCache != nil {
		s.promptCache.resumed = 0
	}
	state, logits, device, deviceCap, err := m.prepareResidentPromptInterleaved(req.ctx, req.prompt, capacity, enableMTP, s.promptCache, betweenBlocks)
	cached := 0
	if s.promptCache != nil {
		cached = s.promptCache.resumed
	}
	req.cachedPromptTokens = cached
	req.pipe.setCachedPromptTokens(cached)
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
	req.deviceCap = deviceCap
	if cached < len(req.prompt) && device != nil && s.promptCache != nil && s.promptCache.limit > 0 && !enableMTP && !s.promptCache.moveOnly && deviceCap > 0 {
		s.promptCache.rememberResident(m, req.prompt, state, logits, device, deviceCap, m.residentSessionBytes(deviceCap), true)
	}
	req.result = GenerateResult{PromptTokens: req.prompt, GeneratedTokens: make([]int32, 0, req.limit), StopReason: "max_tokens"}
	req.rng = rand.New(rand.NewSource(req.opts.Seed))

	for id, value := range logits {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			closeErr := req.closeSession()
			err := fmt.Errorf("RecurrentMoE vocabulary logit %d is non-finite", id)
			if closeErr != nil {
				err = errors.Join(err, closeErr)
			}
			req.pipe.finish(req.result, err)
			return false, false
		}
	}
	var firstTok int32
	if g := req.opts.recurrentMoEGrammar; g != nil {
		firstTok, err = g.pick(logits, req.opts.Tokenizer, int32(m.cfg.EndToken), req.opts.StopTokenIDs)
		if err != nil {
			req.pipe.finish(req.result, errors.Join(err, req.closeSession()))
			return false, false
		}
	} else {
		firstTok = sampleLogits(logits, req.opts.Temperature, req.opts.TopK, req.opts.TopP, req.rng)
	}

	if req.opts.recurrentMoEGrammar == nil && !penalties && m.draftRead != nil && req.opts.Temperature <= 0 && device.greedyReadout != nil {
		if device.dflash != nil {
			req.verifier, _ = device.delta.(backend.RecurrentMoEDraftSession)
			if req.verifier != nil && m.dflashPromptLookup {
				req.history = append(make([]int32, 0, len(req.prompt)+req.limit), req.prompt...)
			}
		} else if req.mtpWidth > 0 && device.mtp != nil {
			req.verifier, _ = device.delta.(backend.RecurrentMoEDraftSession)
		} else if m.mtpDraftTokens == 0 && req.mtpWidth == 0 {
			if v, ok := device.delta.(backend.RecurrentMoEDraftSession); ok {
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

func (s *recurrentMoEBatchScheduler) stepSoloDraft(req *recurrentMoEBatchReq, finishReq func(*recurrentMoEBatchReq, error)) (handled bool, done bool) {
	m := s.model
	draftLimit := min(backend.RecurrentMoEMaxDraftTokens, m.prefillBlockSize-1, req.limit-req.stepCount-1)
	if draftLimit <= 0 {
		return false, false
	}
	var draft []int32
	var err error
	if req.device.dflash != nil {
		if m.dflashPromptLookup && req.history != nil {
			if pl := recurrentMoEPromptDraft(req.history, draftLimit); len(pl) >= 4 {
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
		draft = recurrentMoEPromptDraft(req.history, draftLimit)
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

func (s *recurrentMoEBatchScheduler) gatherBatchInputs(active []*recurrentMoEBatchReq) ([]backend.RecurrentMoEBatchStepItem, error) {
	m := s.model
	hidden := m.cfg.HiddenSize
	batch := len(active)

	if m.prefetchPLE != nil {
		rows := s.pleRowsScratch[:0]
		for _, req := range active {
			for _, layer := range req.device.pleLayers {
				p := m.layers[layer].ple
				for _, row := range p.rows(int(req.nextToken), req.state.layers[layer].ple.tokens) {
					rows = append(rows, p.embeddingRow(row))
				}
			}
		}
		s.pleRowsScratch = rows
		if len(rows) > 0 {
			if err := m.prefetchPLE(rows); err != nil {
				return nil, fmt.Errorf("prefetch RecurrentMoE batch n-gram rows: %w", err)
			}
		}
	}

	// Fast path: issue one deduplicated batched async I/O pass across all active sequences.
	gatheredViaBatch := false
	if m.preparedPLEBatch != nil {
		embedTensor := m.embedTensorName()
		if s.gatherSeen == nil {
			s.gatherSeen = make(map[RecurrentMoETensorRow]int, batch*20)
		}
		clear(s.gatherSeen)
		seen := s.gatherSeen
		uniqueReqs := s.gatherUnique[:0]
		targets := s.gatherTargetLists[:0]
		flatTargets := s.gatherTargetFlat[:0]
		addReq := func(row RecurrentMoETensorRow, dst []float32, width int) {
			slot := batchTargetSlot{dst: dst, width: width}
			flatTargets = append(flatTargets, slot)
			if idx, ok := seen[row]; ok {
				targets[idx] = append(targets[idx], slot)
				return
			}
			seen[row] = len(uniqueReqs)
			uniqueReqs = append(uniqueReqs, row)
			targets = append(targets, []batchTargetSlot{slot})
		}
		for _, req := range active {
			addReq(RecurrentMoETensorRow{Tensor: embedTensor, Index: int64(req.nextToken)}, req.stepInput, hidden)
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
		s.gatherUnique = uniqueReqs
		s.gatherTargetLists = targets
		s.gatherTargetFlat = flatTargets
		fetched, err := m.preparedPLEBatch(uniqueReqs)
		if err == nil {
			for idx, data := range fetched {
				slots := targets[idx]
				width := slots[0].width
				if !slices.Equal(data.Shape, []int64{int64(width)}) {
					return nil, fmt.Errorf("RecurrentMoE tensor %q shape %v, want [%d]", uniqueReqs[idx].Tensor, data.Shape, width)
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
		if cap(s.gatherErrs) < batch {
			s.gatherErrs = make([]error, batch)
		}
		errs := s.gatherErrs[:batch]
		clear(errs)
		var wg sync.WaitGroup
		for b, req := range active {
			wg.Go(func() {
				row := int64(req.nextToken)
				if err := recurrentMoETensorInto(req.stepInput, m.read, m.embedTensorName(), &row, int64(hidden)); err != nil {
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
							errs[b] = fmt.Errorf("RecurrentMoE layer %d PLE: %w", layer, err)
							return
						}
					}
					if err := p.readEmbeddingsParallel(p.read, req.device.pleInputs[i], int(req.nextToken), prev); err != nil {
						errs[b] = fmt.Errorf("RecurrentMoE layer %d PLE: %w", layer, err)
						return
					}
				}
			})
		}
		wg.Wait()
		s.gatherErrs = errs
		for _, err := range errs {
			if err != nil {
				return nil, err
			}
		}
	}

	compactReadout := false
	if cr, ok := s.exec.(backend.RecurrentMoECompactReadoutExecutor); ok && cr.SupportsCompactReadout() {
		compactReadout = true
	}

	if cap(s.gatherItems) < batch {
		s.gatherItems = make([]backend.RecurrentMoEBatchStepItem, batch)
	}
	items := s.gatherItems[:batch]
	for b, req := range active {
		if req.device.rotary != nil {
			sine, cosine := req.device.rotary.rotary(req.state.position)
			copy(req.stepRotary, sine)
			copy(req.stepRotary[len(sine):], cosine)
		}
		penalties := hasLogitPenalties(req.opts)
		useCompactTopK := compactReadout && !penalties && req.opts.Temperature > 0 && req.opts.TopK > 0 && req.opts.TopK <= backend.RecurrentMoEBatchMaxTopK
		item := backend.RecurrentMoEBatchStepItem{
			Session:    req.device.delta,
			Input:      req.stepInput,
			Rotary:     req.stepRotary,
			Embeddings: req.device.pleInputs,
			NeedLogits: req.opts.recurrentMoEGrammar != nil || penalties || (req.opts.Temperature > 0 && !useCompactTopK),
		}
		if useCompactTopK {
			item.TopK = req.opts.TopK
		}
		items[b] = item
	}
	return items, nil
}

func (s *recurrentMoEBatchScheduler) stepBatch(activePtr *[]*recurrentMoEBatchReq, finishReq func(*recurrentMoEBatchReq, error)) (freed bool) {
	active := *activePtr
	m := s.model
	items, err := s.gatherBatchInputs(active)
	if err != nil {
		for _, req := range active {
			finishReq(req, fmt.Errorf("prepare batched RecurrentMoE decode: %w", err))
		}
		*activePtr = active[:0]
		return true
	}

	results, err := s.exec.StepResidentBatch(items)
	if err != nil {
		for _, req := range active {
			finishReq(req, fmt.Errorf("batched RecurrentMoE decode: %w", err))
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
		penalties := hasLogitPenalties(req.opts)
		if g := req.opts.recurrentMoEGrammar; g != nil {
			var pickErr error
			tok, pickErr = g.pick(results[b].Logits, req.opts.Tokenizer, int32(m.cfg.EndToken), req.opts.StopTokenIDs)
			if pickErr != nil {
				finishReq(req, pickErr)
				freed = true
				continue
			}
		} else if !penalties && req.opts.Temperature <= 0 {
			tok = results[b].GreedyToken
		} else if !penalties && items[b].TopK > 0 {
			if len(results[b].TopKIDs) == 0 || len(results[b].TopKLogits) != len(results[b].TopKIDs) {
				finishReq(req, fmt.Errorf("RecurrentMoE batched slot %d missing compact Top-K output", b))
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
				finishReq(req, fmt.Errorf("RecurrentMoE vocabulary logit %d is non-finite", nonFinite))
				freed = true
				continue
			}
			if penalties {
				applyLogitPenalties(logits, req.result.GeneratedTokens, req.opts.PresencePenalty, req.opts.FrequencyPenalty, req.opts.RepetitionPenalty)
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
