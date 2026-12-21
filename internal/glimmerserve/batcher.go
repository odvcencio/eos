package glimmerserve

import (
	"fmt"
	"os"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"m31labs.dev/eos/runtime/museglimmer"
)

type batchRequest struct {
	promptIDs   []int
	overrides   map[int][]float32
	maxTokens   int
	temperature float64
	topP        float64
	stopIDs     []int
	constraint  museglimmer.TokenConstraint
	onToken     func(tokenID int)
	cancel      <-chan struct{}
	done        chan batchResult
}

func drafterFor(d museglimmer.TokenDrafter, c museglimmer.TokenConstraint) museglimmer.TokenDrafter {
	if c != nil {
		return nil
	}
	return d
}

func (r *batchRequest) cancelled() bool {
	if r == nil || r.cancel == nil {
		return false
	}
	select {
	case <-r.cancel:
		return true
	default:
		return false
	}
}

type batchResult struct {
	tokens []int
	stats  museglimmer.GenerateStats
	err    error
}

func (r batchResult) finishReason(maxTokens int, stops []int) string {
	// A stop token in the last allowed position is still a natural stop.
	if n := len(r.tokens); maxTokens > 0 && n >= maxTokens && !slices.Contains(stops, r.tokens[n-1]) {
		return "length"
	}
	return "stop"
}

// serveBatcher schedules concurrent /v1/chat/completions requests across GPU KV slots.
// When the underlying engine implements museglimmer.BatchEngine, all active requests
// advance together in lockstep via StepBatchSlots; otherwise it safely serializes
// requests on a FIFO queue so tests with mock engines remain race-free.
type slotReusePrefiller interface {
	PrefillSlotReuse(slot int, promptIDs []int, reuse int, overrides map[int][]float32) (int, error)
}

type specBatchEngine interface {
	StepSpecBatchSlots(slots, positions, tokenIDs []int) ([]int, error)
	SetSlotSeqLen(slot, seqLen int)
}

type serveBatcher struct {
	eng          GlimmerEngine
	batchEng     museglimmer.BatchEngine
	reuseEng     slotReusePrefiller
	specEng      specBatchEngine
	slotPrefixes *museglimmer.SlotPrefixTable
	drafter      museglimmer.TokenDrafter
	maxBatch     int
	reqCh        chan *batchRequest
	activeSlots  atomic.Int64
	queuedReqs   atomic.Int64
	batchedSteps atomic.Int64
	stopOnce     sync.Once
	stopCh       chan struct{}
	wg           sync.WaitGroup
}

func newServeBatcher(eng GlimmerEngine, maxBatch int) *serveBatcher {
	return newServeBatcherWithDrafter(eng, maxBatch, nil)
}

func newServeBatcherWithDrafter(eng GlimmerEngine, maxBatch int, drafter museglimmer.TokenDrafter) *serveBatcher {
	var be museglimmer.BatchEngine
	var re slotReusePrefiller
	var se specBatchEngine
	var sp *museglimmer.SlotPrefixTable
	if b, ok := eng.(museglimmer.BatchEngine); ok && b.MaxBatchSlots() > 0 {
		be = b
		if maxBatch <= 0 || maxBatch > b.MaxBatchSlots() {
			maxBatch = b.MaxBatchSlots()
		}
		if sbe, ok := eng.(specBatchEngine); ok {
			se = sbe
		}
		if r, ok := eng.(slotReusePrefiller); ok {
			re = r
			slideCap := 0
			if sc, ok := eng.(interface{ SlotSlidingCap() int }); ok {
				slideCap = sc.SlotSlidingCap()
			}
			sp = museglimmer.NewSlotPrefixTable(maxBatch, slideCap, b.SlotContextCap())
		}
	} else {
		maxBatch = 1
	}
	sb := &serveBatcher{
		eng:          eng,
		batchEng:     be,
		reuseEng:     re,
		specEng:      se,
		slotPrefixes: sp,
		drafter:      drafter,
		maxBatch: maxBatch,
		reqCh:    make(chan *batchRequest, 64),
		stopCh:   make(chan struct{}),
	}
	sb.wg.Add(1)
	go sb.loop()
	return sb
}

func (s *serveBatcher) close() {
	s.stopOnce.Do(func() {
		close(s.stopCh)
	})
	s.wg.Wait()
}

func (s *serveBatcher) stats() map[string]any {
	return map[string]any{
		"max_batch":           s.maxBatch,
		"active_slots":        s.activeSlots.Load(),
		"queued_requests":     s.queuedReqs.Load(),
		"total_batched_steps": s.batchedSteps.Load(),
		"continuous_batching": s.batchEng != nil,
		"dflash_attached":     s.drafter != nil,
	}
}

func (s *serveBatcher) submit(req *batchRequest) batchResult {
	req.done = make(chan batchResult, 1)
	s.queuedReqs.Add(1)
	s.reqCh <- req
	return <-req.done
}

func (s *serveBatcher) slotCaps() (slideCap, fullCap int) {
	if s.batchEng == nil {
		return 0, 0
	}
	fullCap = s.batchEng.SlotContextCap()
	if sc, ok := s.eng.(interface{ SlotSlidingCap() int }); ok {
		slideCap = sc.SlotSlidingCap()
	}
	return slideCap, fullCap
}

type activeSlotState struct {
	slot         int
	req          *batchRequest
	prefixCached int
	lastTok      int
	seqLen       int
	history      []int
	gen          []int
	stopSet      map[int]bool
	start, first time.Time
}

// Measure each request from admission. The first token comes from prefill.
// Subsequent tokens include time shared with other active requests.
func (a *activeSlotState) stats(st museglimmer.GenerateStats, end time.Time) museglimmer.GenerateStats {
	st.PromptTokens, st.GeneratedTokens = len(a.req.promptIDs), len(a.gen)
	st.PrefixCachedTokens = a.prefixCached
	prefill := a.first.Sub(a.start)
	st.PrefillMS = float64(prefill) / float64(time.Millisecond)
	st.PrefillTokPerSec = 0
	if prefill > 0 {
		st.PrefillTokPerSec = float64(st.PromptTokens) / prefill.Seconds()
	}
	st.DecodeMS, st.DecodeTokPerSec = 0, 0
	if decode := end.Sub(a.first); len(a.gen) > 1 && decode > 0 {
		st.DecodeMS = float64(decode) / float64(time.Millisecond)
		st.DecodeTokPerSec = float64(len(a.gen)-1) / decode.Seconds()
	}
	return st
}

func (s *serveBatcher) loop() {
	defer s.wg.Done()
	if s.batchEng == nil {
		for {
			select {
			case <-s.stopCh:
				return
			case req := <-s.reqCh:
				s.queuedReqs.Add(-1)
				if req.cancelled() {
					req.done <- batchResult{}
					continue
				}
				s.activeSlots.Add(1)
				toks, st, err := s.eng.Generate(req.promptIDs, museglimmer.GenerateOptions{
					MaxTokens:          req.maxTokens,
					Temperature:        req.temperature,
					TopP:               req.topP,
					StopIDs:            req.stopIDs,
					SpeculateLookup:    s.drafter != nil && req.temperature == 0 && req.constraint == nil,
					EmbeddingOverrides: req.overrides,
					Drafter:            drafterFor(s.drafter, req.constraint),
					Constraint:         req.constraint,
					OnToken:            req.onToken,
					Cancel:             req.cancel,
				})
				s.activeSlots.Add(-1)
				req.done <- batchResult{tokens: toks, stats: st, err: err}
			}
		}
	}

	freeSlots := make([]int, s.maxBatch)
	for i := 0; i < s.maxBatch; i++ {
		freeSlots[i] = i
	}
	active := make([]*activeSlotState, 0, s.maxBatch)
	pending := make([]*batchRequest, 0, 16)

	admit := func(req *batchRequest) {
		syncCaps := func() {
			if s.slotPrefixes == nil {
				return
			}
			slideCap, _ := s.slotCaps()
			slideWin := 0
			if sw, ok := s.eng.(interface{ SlotSlidingWindow() int }); ok {
				slideWin = sw.SlotSlidingWindow()
			}
			if slideCap > 0 || slideWin > 0 {
				s.slotPrefixes.SetSlidingCaps(slideCap, slideWin)
			}
		}
		slotIdx := len(freeSlots) - 1
		reuse := 0
		if s.slotPrefixes != nil && len(req.overrides) == 0 {
			syncCaps()
			best, n := s.slotPrefixes.AcquireBestSlot(freeSlots, req.promptIDs)
			if best >= 0 {
				for i, fs := range freeSlots {
					if fs == best {
						slotIdx = i
						reuse = n
						break
					}
				}
			}
		}
		slot := freeSlots[slotIdx]
		freeSlots[slotIdx] = freeSlots[len(freeSlots)-1]
		freeSlots = freeSlots[:len(freeSlots)-1]
		s.activeSlots.Add(1)
		stopSet := make(map[int]bool, len(req.stopIDs)+2)
		stopSet[glimmerEOS] = true
		stopSet[glimmerEOT] = true
		for _, id := range req.stopIDs {
			stopSet[id] = true
		}
		start := time.Now()
		var firstTok int
		var err error
		if reuse > 0 && s.reuseEng != nil && len(req.overrides) == 0 {
			firstTok, err = s.reuseEng.PrefillSlotReuse(slot, req.promptIDs, reuse, req.overrides)
		} else {
			if s.slotPrefixes != nil {
				s.slotPrefixes.Clear(slot)
			}
			reuse = 0
			firstTok, err = s.batchEng.PrefillSlot(slot, req.promptIDs, req.overrides)
		}
		syncCaps()
		first := time.Now()
		if err != nil {
			s.activeSlots.Add(-1)
			s.batchEng.ResetSlot(slot)
			if s.slotPrefixes != nil {
				s.slotPrefixes.Clear(slot)
			}
			freeSlots = append(freeSlots, slot)
			req.done <- batchResult{err: err}
			return
		}
		history := make([]int, len(req.promptIDs)+1)
		copy(history, req.promptIDs)
		history[len(req.promptIDs)] = firstTok
		st := &activeSlotState{
			start: start, first: first,
			slot:         slot,
			req:          req,
			prefixCached: reuse,
			lastTok:      firstTok,
			seqLen:       len(req.promptIDs),
			history:      history,
			gen:          make([]int, 0, req.maxTokens),
			stopSet:      stopSet,
		}
		st.gen = append(st.gen, firstTok)
		if req.onToken != nil {
			req.onToken(firstTok)
		}
		if stopSet[firstTok] || len(st.gen) >= req.maxTokens {
			s.activeSlots.Add(-1)
			if s.slotPrefixes != nil && len(req.overrides) == 0 {
				s.slotPrefixes.Record(slot, req.promptIDs)
			} else {
				s.batchEng.ResetSlot(slot)
				if s.slotPrefixes != nil {
					s.slotPrefixes.Clear(slot)
				}
			}
			freeSlots = append(freeSlots, slot)
			req.done <- batchResult{tokens: st.gen, stats: st.stats(s.eng.Stats(), first)}
			return
		}
		active = append(active, st)
	}

	for {
		// If nothing active, wait for at least one request or shutdown.
		if len(active) == 0 && len(pending) == 0 {
			select {
			case <-s.stopCh:
				return
			case req := <-s.reqCh:
				s.queuedReqs.Add(-1)
				pending = append(pending, req)
			}
		}
		// Drain any immediately queued requests non-blockingly so concurrent arrivals join the same batch!
		for draining := true; draining; {
			select {
			case req := <-s.reqCh:
				s.queuedReqs.Add(-1)
				pending = append(pending, req)
			default:
				draining = false
			}
		}
		// Grammar-constrained requests require full-vocab logits in Generate.
		// Wait for any active multi-slot decodes to finish first so slot KV stays isolated.
		if len(pending) > 0 && pending[0].constraint != nil {
			if len(active) == 0 {
				req := pending[0]
				pending = pending[1:]
				if req.cancelled() {
					req.done <- batchResult{}
					continue
				}
				if s.slotPrefixes != nil {
					s.slotPrefixes.ClearAll()
				}
				s.activeSlots.Add(1)
				toks, st, err := s.eng.Generate(req.promptIDs, museglimmer.GenerateOptions{
					MaxTokens:          req.maxTokens,
					Temperature:        0,
					TopP:               req.topP,
					StopIDs:            req.stopIDs,
					SpeculateLookup:    false,
					ReusePrefix:        true,
					EmbeddingOverrides: req.overrides,
					Constraint:         req.constraint,
					OnToken:            req.onToken,
					Cancel:             req.cancel,
				})
				s.activeSlots.Add(-1)
				req.done <- batchResult{tokens: toks, stats: st, err: err}
				continue
			}
		}
		// When a single greedy request arrives with an attached DFlash-2 drafter
		// and no concurrent slots are active, route through speculative Generate
		// while it fits within the engine's single-sequence ring cap; longer prompts
		// use a warm serving slot so ring slack preserves multi-turn prefix reuse.
		useSingleSpec := len(active) == 0 && len(pending) == 1 && s.drafter != nil && pending[0].temperature == 0 && pending[0].constraint == nil
		if useSingleSpec {
			if gc, ok := s.eng.(interface{ GenerateSlidingCap() int }); ok {
				if cap := gc.GenerateSlidingCap(); cap > 0 && len(pending[0].promptIDs)+2 > cap {
					useSingleSpec = false
				}
			} else if sw, ok := s.eng.(interface{ SlotSlidingWindow() int }); ok {
				if win := sw.SlotSlidingWindow(); win > 0 && len(pending[0].promptIDs)+2 > win {
					useSingleSpec = false
				}
			}
		}
		// Briefly coalesce concurrent arrivals so simultaneous multi-client bursts
		// batch together in one MMA forward pass instead of taking exclusive Generate().
		if useSingleSpec && s.maxBatch > 1 {
			timer := time.NewTimer(3 * time.Millisecond)
			select {
			case req := <-s.reqCh:
				s.queuedReqs.Add(-1)
				pending = append(pending, req)
				for draining := true; draining; {
					select {
					case req2 := <-s.reqCh:
						s.queuedReqs.Add(-1)
						pending = append(pending, req2)
					default:
						draining = false
					}
				}
				useSingleSpec = false
			case <-s.stopCh:
				timer.Stop()
				return
			case <-timer.C:
			}
			timer.Stop()
		}
		if useSingleSpec {
			req := pending[0]
			pending = pending[:0]
			if req.cancelled() {
				req.done <- batchResult{}
				continue
			}
			if s.slotPrefixes != nil {
				s.slotPrefixes.ClearAll()
			}
			s.activeSlots.Add(1)
			toks, st, err := s.eng.Generate(req.promptIDs, museglimmer.GenerateOptions{
				MaxTokens:          req.maxTokens,
				Temperature:        0,
				TopP:               req.topP,
				StopIDs:            req.stopIDs,
				SpeculateLookup:    true,
				ReusePrefix:        true,
				EmbeddingOverrides: req.overrides,
				Drafter:            s.drafter,
				OnToken:            req.onToken,
				Cancel:             req.cancel,
			})
			s.activeSlots.Add(-1)
			req.done <- batchResult{tokens: toks, stats: st, err: err}
			continue
		}
		// Admit as many pending requests as we have free KV slots (holding back constrained requests).
		for len(pending) > 0 && len(freeSlots) > 0 && pending[0].constraint == nil {
			req := pending[0]
			pending = pending[1:]
			if req.cancelled() {
				req.done <- batchResult{}
				continue
			}
			admit(req)
		}
		if len(active) == 0 {
			continue
		}

		if s.specEng != nil && os.Getenv("EOS_MULTISLOT_SPEC") != "0" {
			slideCap, fullCap := s.slotCaps()
			drafts := make([]specSlotDraft, len(active))
			hasDraft := false
			for i, a := range active {
				var draft []int
				rem := a.req.maxTokens - len(a.gen)
				headroomOK := fullCap > 0 && a.seqLen+4 <= fullCap && (slideCap <= 0 || a.seqLen+4 <= slideCap)
				if a.req.temperature == 0 && rem >= 2 && headroomOK {
					maxDraft := min(3, rem-1)
					draft = museglimmer.PromptLookupDraft(a.history, maxDraft)
					if len(draft) > 0 {
						hasDraft = true
					}
				}
				drafts[i] = specSlotDraft{
					Slot:      a.slot,
					AnchorTok: a.lastTok,
					Draft:     draft,
					BasePos:   a.seqLen,
				}
			}
			if hasDraft {
				plan, admitted := buildSpecBatchPlan(drafts, 16)
				preds, err := s.specEng.StepSpecBatchSlots(plan.SlotIDs, plan.Positions, plan.Tokens)
				end := time.Now()
				s.batchedSteps.Add(1)
				if err == nil && len(preds) != plan.TotalTokens {
					err = fmt.Errorf("StepSpecBatchSlots returned %d predictions for %d tokens", len(preds), plan.TotalTokens)
				}
				if err != nil {
					for _, a := range active {
						s.activeSlots.Add(-1)
						s.batchEng.ResetSlot(a.slot)
						if s.slotPrefixes != nil {
							s.slotPrefixes.Clear(a.slot)
						}
						freeSlots = append(freeSlots, a.slot)
						a.req.done <- batchResult{tokens: a.gen, err: err}
					}
					active = active[:0]
					continue
				}
				outcomes := acceptSpecBatchPredictions(plan, admitted, preds)
				keep := active[:0]
				baseStats := s.eng.Stats()
				for i, o := range outcomes {
					a := active[i]
					finished := false
					for k, tok := range o.Emitted {
						a.gen = append(a.gen, tok)
						if a.req.onToken != nil {
							a.req.onToken(tok)
						}
						if a.stopSet[tok] || len(a.gen) >= a.req.maxTokens || a.req.cancelled() {
							committedKVLen := a.seqLen + k + 1
							s.specEng.SetSlotSeqLen(a.slot, committedKVLen)
							s.activeSlots.Add(-1)
							if s.slotPrefixes != nil && len(a.req.overrides) == 0 {
								full := make([]int, 0, len(a.req.promptIDs)+len(a.gen)-1)
								full = append(full, a.req.promptIDs...)
								full = append(full, a.gen[:len(a.gen)-1]...)
								s.slotPrefixes.Record(a.slot, full)
							} else {
								s.batchEng.ResetSlot(a.slot)
								if s.slotPrefixes != nil {
									s.slotPrefixes.Clear(a.slot)
								}
							}
							freeSlots = append(freeSlots, a.slot)
							a.req.done <- batchResult{tokens: a.gen, stats: a.stats(baseStats, end)}
							finished = true
							break
						}
					}
					if finished {
						continue
					}
					a.seqLen = o.NewSeqLen
					a.lastTok = o.NextAnchor
					a.history = append(a.history, o.Emitted...)
					s.specEng.SetSlotSeqLen(a.slot, a.seqLen)
					keep = append(keep, a)
				}
				for i := len(outcomes); i < len(active); i++ {
					keep = append(keep, active[i])
				}
				active = keep
				continue
			}
		}

		// Step ALL active slots together in one batched forward pass!
		slotIDs := make([]int, len(active))
		tokIDs := make([]int, len(active))
		for i, a := range active {
			slotIDs[i] = a.slot
			tokIDs[i] = a.lastTok
		}
		nextToks, err := s.batchEng.StepBatchSlots(slotIDs, tokIDs)
		end := time.Now()
		s.batchedSteps.Add(1)
		if err != nil {
			for _, a := range active {
				s.activeSlots.Add(-1)
				s.batchEng.ResetSlot(a.slot)
				if s.slotPrefixes != nil {
					s.slotPrefixes.Clear(a.slot)
				}
				freeSlots = append(freeSlots, a.slot)
				a.req.done <- batchResult{tokens: a.gen, err: err}
			}
			active = active[:0]
			continue
		}

		keep := active[:0]
		baseStats := s.eng.Stats()
		for i, a := range active {
			tok := nextToks[i]
			a.seqLen++
			a.lastTok = tok
			a.gen = append(a.gen, tok)
			a.history = append(a.history, tok)
			if a.req.onToken != nil {
				a.req.onToken(tok)
			}
			if a.stopSet[tok] || len(a.gen) >= a.req.maxTokens || a.req.cancelled() {
				s.activeSlots.Add(-1)
				if s.slotPrefixes != nil && len(a.req.overrides) == 0 {
					full := make([]int, 0, len(a.req.promptIDs)+len(a.gen)-1)
					full = append(full, a.req.promptIDs...)
					full = append(full, a.gen[:len(a.gen)-1]...)
					s.slotPrefixes.Record(a.slot, full)
				} else {
					s.batchEng.ResetSlot(a.slot)
					if s.slotPrefixes != nil {
						s.slotPrefixes.Clear(a.slot)
					}
				}
				freeSlots = append(freeSlots, a.slot)
				a.req.done <- batchResult{tokens: a.gen, stats: a.stats(baseStats, end)}
				continue
			}
			keep = append(keep, a)
		}
		active = keep
	}
}
