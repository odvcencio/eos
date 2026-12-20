package main

import (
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
	onToken     func(tokenID int)
	done        chan batchResult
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

type serveBatcher struct {
	eng          glimmerEngine
	batchEng     museglimmer.BatchEngine
	reuseEng     slotReusePrefiller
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

func newServeBatcher(eng glimmerEngine, maxBatch int) *serveBatcher {
	return newServeBatcherWithDrafter(eng, maxBatch, nil)
}

func newServeBatcherWithDrafter(eng glimmerEngine, maxBatch int, drafter museglimmer.TokenDrafter) *serveBatcher {
	var be museglimmer.BatchEngine
	var re slotReusePrefiller
	var sp *museglimmer.SlotPrefixTable
	if b, ok := eng.(museglimmer.BatchEngine); ok && b.MaxBatchSlots() > 0 {
		be = b
		if maxBatch <= 0 || maxBatch > b.MaxBatchSlots() {
			maxBatch = b.MaxBatchSlots()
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

type activeSlotState struct {
	slot         int
	req          *batchRequest
	prefixCached int
	lastTok      int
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
				s.activeSlots.Add(1)
				toks, st, err := s.eng.Generate(req.promptIDs, museglimmer.GenerateOptions{
					MaxTokens:          req.maxTokens,
					Temperature:        req.temperature,
					TopP:               req.topP,
					StopIDs:            req.stopIDs,
					SpeculateLookup:    s.drafter != nil && req.temperature == 0,
					EmbeddingOverrides: req.overrides,
					Drafter:            s.drafter,
					OnToken:            req.onToken,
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
		slotIdx := len(freeSlots) - 1
		reuse := 0
		if s.slotPrefixes != nil && len(req.overrides) == 0 {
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
		st := &activeSlotState{
			start: start, first: first,
			slot:         slot,
			req:          req,
			prefixCached: reuse,
			lastTok:      firstTok,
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
		// When a single greedy request arrives with an attached DFlash-2 drafter
		// and no concurrent slots are active, route through speculative Generate
		// for 2-4x faster single-user latency; concurrent bursts use StepBatchSlots.
		if len(active) == 0 && len(pending) == 1 && s.drafter != nil && pending[0].temperature == 0 {
			req := pending[0]
			pending = pending[:0]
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
			})
			s.activeSlots.Add(-1)
			req.done <- batchResult{tokens: toks, stats: st, err: err}
			continue
		}
		// Admit as many pending requests as we have free KV slots.
		for len(pending) > 0 && len(freeSlots) > 0 {
			req := pending[0]
			pending = pending[1:]
			admit(req)
		}
		if len(active) == 0 {
			continue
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
			a.lastTok = tok
			a.gen = append(a.gen, tok)
			if a.req.onToken != nil {
				a.req.onToken(tok)
			}
			if a.stopSet[tok] || len(a.gen) >= a.req.maxTokens {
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
