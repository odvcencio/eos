package glimmerserve

import (
	"context"
	"fmt"
	"log"
	"os"
	"slices"
	"strconv"
	"strings"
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

type seqLenSetter interface {
	SetSlotSeqLen(slot, seqLen int)
}

type pagedKVReporter interface {
	PagedKVEnabled() bool
	PagedKVStats() museglimmer.PagedKVStats
}

type radixCommitter interface {
	RadixCommitSlot(slot int, tokens []int)
}

type serveBatcher struct {
	eng                    GlimmerEngine
	batchEng               museglimmer.BatchEngine
	reuseEng               slotReusePrefiller
	specEng                specBatchEngine
	seqSetter              seqLenSetter
	mixedEng               museglimmer.MixedBatchEngine
	copier                 museglimmer.SlotPrefixCopier
	msDFlash               museglimmer.MultiSlotDrafterEngine
	kvImporter             museglimmer.SlotKVImporter
	remotePrefill          *RemotePrefillClient
	disaggMinTokens        int
	pagedKV                pagedKVReporter
	radixCommit            radixCommitter
	prefillChunk           int
	slotPrefixes           *museglimmer.SlotPrefixTable
	drafter                museglimmer.TokenDrafter
	maxBatch               int
	reqCh                  chan *batchRequest
	activeSlots            atomic.Int64
	queuedReqs             atomic.Int64
	batchedSteps           atomic.Int64
	interleavedSteps       atomic.Int64
	disaggPrefillsOK       atomic.Int64
	disaggPrefillsFallback atomic.Int64
	disaggBytesRx          atomic.Int64
	onClose                func()
	stopOnce               sync.Once
	stopCh                 chan struct{}
	wg                     sync.WaitGroup
}

const defaultDisaggMinTokens = 256

func readDisaggMinTokens() int {
	if raw := strings.TrimSpace(os.Getenv("EOS_DISAGG_MIN_TOKENS")); raw != "" {
		if n, err := strconv.Atoi(raw); err == nil && n > 0 {
			return n
		}
	}
	return defaultDisaggMinTokens
}

func requestContext(req *batchRequest, stopCh <-chan struct{}) (context.Context, context.CancelFunc) {
	ctx, cancel := context.WithCancel(context.Background())
	if (req != nil && req.cancel != nil) || stopCh != nil {
		var reqCancel <-chan struct{}
		if req != nil {
			reqCancel = req.cancel
		}
		go func() {
			select {
			case <-reqCancel:
				cancel()
			case <-stopCh:
				cancel()
			case <-ctx.Done():
			}
		}()
	}
	return ctx, cancel
}

func newServeBatcher(eng GlimmerEngine, maxBatch int) *serveBatcher {
	return newServeBatcherWithDrafter(eng, maxBatch, nil)
}

func newServeBatcherWithDrafter(eng GlimmerEngine, maxBatch int, drafter museglimmer.TokenDrafter) *serveBatcher {
	var be museglimmer.BatchEngine
	var re slotReusePrefiller
	var se specBatchEngine
	var ss seqLenSetter
	var me museglimmer.MixedBatchEngine
	var cp museglimmer.SlotPrefixCopier
	var msd museglimmer.MultiSlotDrafterEngine
	var kvi museglimmer.SlotKVImporter
	var pkv pagedKVReporter
	var rc radixCommitter
	var prefillChunk int
	var sp *museglimmer.SlotPrefixTable
	if b, ok := eng.(museglimmer.BatchEngine); ok && b.MaxBatchSlots() > 0 {
		be = b
		if maxBatch <= 0 || maxBatch > b.MaxBatchSlots() {
			maxBatch = b.MaxBatchSlots()
		}
		if sbe, ok := eng.(specBatchEngine); ok {
			se = sbe
		}
		if sset, ok := eng.(seqLenSetter); ok {
			ss = sset
		}
		if imp, ok := eng.(museglimmer.SlotKVImporter); ok {
			kvi = imp
		}
		if m, ok := eng.(museglimmer.MixedBatchEngine); ok && ss != nil && os.Getenv("EOS_CHUNKED_PREFILL") != "0" && m.MaxMixedBatchTokens() > 0 {
			me = m
			prefillChunk = min(m.MaxMixedBatchTokens(), 128)
			if raw := os.Getenv("EOS_PREFILL_CHUNK"); raw != "" {
				if n, err := strconv.Atoi(raw); err == nil && n >= 1 {
					prefillChunk = min(n, m.MaxMixedBatchTokens())
				}
			}
		}
		if c, ok := eng.(museglimmer.SlotPrefixCopier); ok && os.Getenv("EOS_PREFIX_BLIT") != "0" {
			cp = c
		}
		if d, ok := eng.(museglimmer.MultiSlotDrafterEngine); ok && se != nil && os.Getenv("EOS_MULTISLOT_DFLASH") != "0" {
			msd = d
		}
		if p, ok := eng.(pagedKVReporter); ok {
			pkv = p
		}
		if c, ok := eng.(radixCommitter); ok {
			rc = c
		}
		if r, ok := eng.(slotReusePrefiller); ok {
			re = r
			slideCap := 0
			if sc, ok := eng.(interface{ SlotSlidingCap() int }); ok {
				slideCap = sc.SlotSlidingCap()
			}
			sp = museglimmer.NewSlotPrefixTable(maxBatch, slideCap, b.SlotContextCap())
		} else if me != nil || cp != nil {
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
		eng:             eng,
		batchEng:        be,
		reuseEng:        re,
		specEng:         se,
		seqSetter:       ss,
		mixedEng:        me,
		copier:          cp,
		msDFlash:        msd,
		kvImporter:      kvi,
		disaggMinTokens: readDisaggMinTokens(),
		pagedKV:         pkv,
		radixCommit:     rc,
		prefillChunk:    prefillChunk,
		slotPrefixes:    sp,
		drafter:         drafter,
		maxBatch:        maxBatch,
		reqCh:           make(chan *batchRequest, 64),
		stopCh:          make(chan struct{}),
	}
	sb.wg.Add(1)
	go sb.loop()
	return sb
}

func (s *serveBatcher) setRemotePrefill(client *RemotePrefillClient) {
	s.remotePrefill = client
	if s.disaggMinTokens <= 0 {
		s.disaggMinTokens = readDisaggMinTokens()
	}
}

func (s *serveBatcher) shouldOffloadPrefill(req *batchRequest, reuse int) bool {
	return s.remotePrefill != nil &&
		s.kvImporter != nil &&
		len(req.overrides) == 0 &&
		len(req.promptIDs) >= s.disaggMinTokens &&
		reuse < len(req.promptIDs)/2
}

func (s *serveBatcher) tryRemotePrefill(slot int, req *batchRequest) (res RemotePrefillResult, ok bool, resetSlot bool) {
	reqCtx, cancel := requestContext(req, s.stopCh)
	defer cancel()
	kvBits := s.eng.Stats().FullKVBits
	res, err := s.remotePrefill.PrefillIntoSlot(reqCtx, slot, s.kvImporter, req.promptIDs, kvBits)
	if err != nil {
		s.disaggPrefillsFallback.Add(1)
		log.Printf("glimmerserve: disagg prefill offload to %s failed (slot=%d tokens=%d): %v; falling back to local prefill",
			s.remotePrefill.BaseURL, slot, len(req.promptIDs), err)
		resetSlot = strings.Contains(err.Error(), "import slot")
		return RemotePrefillResult{}, false, resetSlot
	}
	s.disaggPrefillsOK.Add(1)
	s.disaggBytesRx.Add(res.Bytes)
	return res, true, false
}

func (s *serveBatcher) close() {
	s.stopOnce.Do(func() {
		close(s.stopCh)
	})
	s.wg.Wait()
	if s.onClose != nil {
		s.onClose()
	}
}

func (s *serveBatcher) stats() map[string]any {
	pagedOn := false
	var ps museglimmer.PagedKVStats
	if s.pagedKV != nil && s.pagedKV.PagedKVEnabled() {
		pagedOn = true
		ps = s.pagedKV.PagedKVStats()
	}
	disaggNode := ""
	if s.remotePrefill != nil {
		disaggNode = s.remotePrefill.BaseURL
	}
	return map[string]any{
		"max_batch":                s.maxBatch,
		"active_slots":             s.activeSlots.Load(),
		"queued_requests":          s.queuedReqs.Load(),
		"total_batched_steps":      s.batchedSteps.Load(),
		"interleaved_steps":        s.interleavedSteps.Load(),
		"continuous_batching":      s.batchEng != nil,
		"chunked_prefill":          s.mixedEng != nil,
		"prefix_blit":              s.copier != nil,
		"paged_kv":                 pagedOn,
		"radix_cached_blocks":      ps.CachedRadixBlocks,
		"paged_zero_copy_hits":     ps.ZeroCopyHits,
		"paged_cow_copies":         ps.CoWCopies,
		"multislot_dflash":         s.msDFlash != nil && s.msDFlash.MultiSlotDFlashReady(),
		"dflash_attached":          s.drafter != nil,
		"disagg_prefill_node":      disaggNode,
		"disagg_prefills_ok":       s.disaggPrefillsOK.Load(),
		"disagg_prefills_fallback": s.disaggPrefillsFallback.Load(),
		"disagg_bytes_rx":          s.disaggBytesRx.Load(),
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

	prefilling      bool
	prefillOff      int
	waitingForDonor *activeSlotState
	sharedPrefixLen int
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

	// Some engines can dedicate their full cache to a single generation.
	// The first output comes from prefill, so only maxTokens-1 more
	// positions must fit in the serving slot. Avoid adding untrusted sizes.
	slotLimit := 0
	if single, ok := s.eng.(interface{ GenerateSlidingCap() int }); ok {
		if n := s.batchEng.SlotContextCap(); n > 0 && single.GenerateSlidingCap() > n {
			slotLimit = n
		}
	}
	exclusive := func(req *batchRequest) bool {
		return req.constraint != nil || (slotLimit > 0 &&
			(len(req.promptIDs) > slotLimit || req.maxTokens-1 > slotLimit-len(req.promptIDs)))
	}

	freeSlots := make([]int, s.maxBatch)
	for i := 0; i < s.maxBatch; i++ {
		freeSlots[i] = i
	}
	active := make([]*activeSlotState, 0, s.maxBatch)
	pending := make([]*batchRequest, 0, 16)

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

	makeStopSet := func(stopIDs []int) map[int]bool {
		stopSet := make(map[int]bool, len(stopIDs)+2)
		stopSet[glimmerEOS] = true
		stopSet[glimmerEOT] = true
		for _, id := range stopIDs {
			stopSet[id] = true
		}
		return stopSet
	}

	fallbackWaiters := func(donor *activeSlotState) {
		for _, sib := range active {
			if sib.waitingForDonor == donor {
				sib.waitingForDonor = nil
				sib.sharedPrefixLen = 0
				sib.prefillOff = 0
				sib.seqLen = 0
				sib.prefixCached = 0
			}
		}
	}

	releaseSlot := func(a *activeSlotState, recordPrefix bool) {
		fallbackWaiters(a)
		s.activeSlots.Add(-1)
		if recordPrefix && s.slotPrefixes != nil && len(a.req.overrides) == 0 && len(a.gen) > 0 {
			full := make([]int, 0, len(a.req.promptIDs)+len(a.gen)-1)
			full = append(full, a.req.promptIDs...)
			full = append(full, a.gen[:len(a.gen)-1]...)
			s.slotPrefixes.Record(a.slot, full)
			if s.radixCommit != nil {
				s.radixCommit.RadixCommitSlot(a.slot, full)
			}
		} else {
			s.batchEng.ResetSlot(a.slot)
			if s.slotPrefixes != nil {
				s.slotPrefixes.Clear(a.slot)
			}
		}
		freeSlots = append(freeSlots, a.slot)
	}

	admitMixed := func(req *batchRequest, waitDonor *activeSlotState, waitPrefixLen int) *activeSlotState {
		slotIdx := len(freeSlots) - 1
		reuse := 0
		if waitDonor == nil && s.slotPrefixes != nil && len(req.overrides) == 0 {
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

		start := time.Now()
		if waitDonor == nil && s.copier != nil && s.slotPrefixes != nil && len(req.overrides) == 0 && len(req.promptIDs) > 1 {
			syncCaps()
			liveKVLens := make(map[int]int, len(active))
			for _, a := range active {
				if !a.prefilling || a.waitingForDonor == nil {
					liveKVLens[a.slot] = a.seqLen
				}
			}
			donorSlot, donorLen := s.slotPrefixes.FindBestDonorSlot(slot, req.promptIDs, liveKVLens, reuse+32)
			if donorSlot >= 0 && donorLen > reuse {
				if err := s.copier.CopySlotPrefix(slot, donorSlot, donorLen); err == nil {
					reuse = donorLen
				} else {
					s.batchEng.ResetSlot(slot)
					reuse = 0
				}
			}
		}

		if waitDonor == nil && s.shouldOffloadPrefill(req, reuse) {
			if rres, ok, resetSlot := s.tryRemotePrefill(slot, req); ok {
				first := time.Now()
				s.seqSetter.SetSlotSeqLen(slot, len(req.promptIDs))
				if s.slotPrefixes != nil {
					s.slotPrefixes.RecordActivePrefix(slot, req.promptIDs, len(req.promptIDs))
				}
				history := make([]int, len(req.promptIDs)+1)
				copy(history, req.promptIDs)
				history[len(req.promptIDs)] = rres.FirstToken
				st := &activeSlotState{
					start:        start,
					first:        first,
					slot:         slot,
					req:          req,
					prefixCached: 0,
					lastTok:      rres.FirstToken,
					seqLen:       len(req.promptIDs),
					history:      history,
					gen:          make([]int, 0, req.maxTokens),
					stopSet:      makeStopSet(req.stopIDs),
					prefillOff:   len(req.promptIDs),
				}
				st.gen = append(st.gen, rres.FirstToken)
				if req.onToken != nil {
					req.onToken(rres.FirstToken)
				}
				if st.stopSet[rres.FirstToken] || len(st.gen) >= req.maxTokens || req.cancelled() {
					releaseSlot(st, true)
					req.done <- batchResult{tokens: st.gen, stats: st.stats(s.eng.Stats(), first)}
					return nil
				}
				active = append(active, st)
				return st
			} else if resetSlot {
				s.batchEng.ResetSlot(slot)
				if s.slotPrefixes != nil {
					s.slotPrefixes.Clear(slot)
				}
				reuse = 0
			}
		}

		if reuse > 0 {
			s.seqSetter.SetSlotSeqLen(slot, reuse)
			if s.slotPrefixes != nil {
				s.slotPrefixes.RecordActivePrefix(slot, req.promptIDs[:reuse], reuse)
			}
		} else {
			s.batchEng.ResetSlot(slot)
			if s.slotPrefixes != nil {
				s.slotPrefixes.Clear(slot)
			}
		}

		st := &activeSlotState{
			start:           start,
			slot:            slot,
			req:             req,
			prefixCached:    reuse,
			seqLen:          reuse,
			gen:             make([]int, 0, req.maxTokens),
			stopSet:         makeStopSet(req.stopIDs),
			prefilling:      true,
			prefillOff:      reuse,
			waitingForDonor: waitDonor,
			sharedPrefixLen: waitPrefixLen,
		}
		active = append(active, st)
		return st
	}

	admit := func(req *batchRequest) {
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
		stopSet := makeStopSet(req.stopIDs)
		start := time.Now()
		var firstTok int
		var err error
		usedRemote := false
		if s.shouldOffloadPrefill(req, reuse) {
			if rres, ok, resetSlot := s.tryRemotePrefill(slot, req); ok {
				firstTok = rres.FirstToken
				reuse = 0
				usedRemote = true
				if s.seqSetter != nil {
					s.seqSetter.SetSlotSeqLen(slot, len(req.promptIDs))
				}
				if s.slotPrefixes != nil {
					s.slotPrefixes.RecordActivePrefix(slot, req.promptIDs, len(req.promptIDs))
				}
			} else if resetSlot {
				s.batchEng.ResetSlot(slot)
				if s.slotPrefixes != nil {
					s.slotPrefixes.Clear(slot)
				}
				reuse = 0
			}
		}
		if !usedRemote {
			if reuse > 0 && s.reuseEng != nil && len(req.overrides) == 0 {
				firstTok, err = s.reuseEng.PrefillSlotReuse(slot, req.promptIDs, reuse, req.overrides)
			} else {
				if s.slotPrefixes != nil {
					s.slotPrefixes.Clear(slot)
				}
				reuse = 0
				firstTok, err = s.batchEng.PrefillSlot(slot, req.promptIDs, req.overrides)
			}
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
		// Grammar-constrained requests need full logits. Long requests need the full cache.
		// Wait for any active multi-slot decodes to finish first so slot KV stays isolated.
		if len(pending) > 0 && exclusive(pending[0]) {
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
				temperature := req.temperature
				if req.constraint != nil {
					temperature = 0
				}
				speculate := s.drafter != nil && temperature == 0 && req.constraint == nil && len(req.overrides) == 0
				s.activeSlots.Add(1)
				toks, st, err := s.eng.Generate(req.promptIDs, museglimmer.GenerateOptions{
					MaxTokens:          req.maxTokens,
					Temperature:        temperature,
					TopP:               req.topP,
					StopIDs:            req.stopIDs,
					SpeculateLookup:    speculate,
					Drafter:            drafterFor(s.drafter, req.constraint),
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
		useSingleSpec := len(active) == 0 && len(pending) == 1 && s.drafter != nil && pending[0].temperature == 0 && !exclusive(pending[0]) && len(pending[0].overrides) == 0
		if useSingleSpec && s.slotPrefixes != nil && len(pending[0].overrides) == 0 && len(freeSlots) > 0 {
			syncCaps()
			if best, reuse := s.slotPrefixes.AcquireBestSlot(freeSlots, pending[0].promptIDs); best >= 0 && reuse >= 64 {
				useSingleSpec = false
			} else if s.shouldOffloadPrefill(pending[0], reuse) {
				useSingleSpec = false
			}
		} else if useSingleSpec && s.shouldOffloadPrefill(pending[0], 0) {
			useSingleSpec = false
		}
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
			timer := time.NewTimer(10 * time.Millisecond)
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
		// Admit as many pending requests as we have free KV slots (holding back exclusive requests).
		if s.mixedEng != nil {
			for len(pending) > 0 && pending[0].cancelled() {
				req := pending[0]
				pending = pending[1:]
				req.done <- batchResult{}
			}
			for len(pending) > 0 && len(freeSlots) > 0 && !exclusive(pending[0]) {
				req := pending[0]
				pending = pending[1:]
				if req.cancelled() {
					req.done <- batchResult{}
					continue
				}
				if len(req.promptIDs) == 0 {
					req.done <- batchResult{err: fmt.Errorf("promptIDs is empty")}
					continue
				}
				if len(req.overrides) > 0 {
					admit(req)
					continue
				}
				// Attach late-arriving requests to an already-active in-flight prefilling donor
				// instead of launching a duplicate cold prefill.
				if s.copier != nil && s.slotPrefixes != nil && len(req.promptIDs) > 64 {
					var bestInFlight *activeSlotState
					bestInFlightLCP := 0
					for _, d := range active {
						if !d.prefilling || d.waitingForDonor != nil || len(d.req.overrides) > 0 || len(d.req.promptIDs) <= 64 {
							continue
						}
						lcp := museglimmer.LongestCommonPrefix([][]int{d.req.promptIDs, req.promptIDs})
						if maxLCP := min(len(d.req.promptIDs), len(req.promptIDs)) - 1; lcp > maxLCP {
							lcp = maxLCP
						}
						if lcp >= 64 && lcp > bestInFlightLCP {
							bestInFlight = d
							bestInFlightLCP = lcp
						}
					}
					if bestInFlight != nil {
						syncCaps()
						_, bestFreeReuse := s.slotPrefixes.AcquireBestSlot(freeSlots, req.promptIDs)
						if bestInFlightLCP > bestFreeReuse+32 {
							if bestInFlight.prefillOff >= bestInFlightLCP {
								s.slotPrefixes.RecordActivePrefix(bestInFlight.slot, bestInFlight.req.promptIDs[:bestInFlight.prefillOff], bestInFlight.prefillOff)
								admitMixed(req, nil, 0)
							} else {
								admitMixed(req, bestInFlight, bestInFlightLCP)
							}
							continue
						}
					}
				}
				var matched []int
				if s.copier != nil && s.slotPrefixes != nil && len(freeSlots) >= 2 && len(req.promptIDs) > 64 {
					seqs := [][]int{req.promptIDs}
					minLen := len(req.promptIDs)
					for idx := 0; idx < len(pending) && len(matched) < len(freeSlots)-1; idx++ {
						cand := pending[idx]
						if exclusive(cand) {
							break
						}
						if cand.cancelled() || len(cand.overrides) > 0 || len(cand.promptIDs) <= 64 {
							continue
						}
						if museglimmer.LongestCommonPrefix([][]int{req.promptIDs, cand.promptIDs}) >= 64 {
							matched = append(matched, idx)
							seqs = append(seqs, cand.promptIDs)
							if len(cand.promptIDs) < minLen {
								minLen = len(cand.promptIDs)
							}
						}
					}
					if len(matched) > 0 {
						lcp := museglimmer.LongestCommonPrefix(seqs)
						if lcp > minLen-1 {
							lcp = minLen - 1
						}
						if lcp >= 64 {
							donor := admitMixed(req, nil, 0)
							isMatched := make(map[int]bool, len(matched))
							for _, idx := range matched {
								isMatched[idx] = true
								sibReq := pending[idx]
								if donor.prefillOff >= lcp {
									admitMixed(sibReq, nil, 0)
								} else {
									admitMixed(sibReq, donor, lcp)
								}
							}
							nextPending := pending[:0]
							for idx, p := range pending {
								if !isMatched[idx] {
									nextPending = append(nextPending, p)
								}
							}
							pending = nextPending
							continue
						}
					}
				}
				admitMixed(req, nil, 0)
			}
		} else {
			for len(pending) > 0 && len(freeSlots) > 0 && !exclusive(pending[0]) {
				req := pending[0]
				pending = pending[1:]
				if req.cancelled() {
					req.done <- batchResult{}
					continue
				}
				admit(req)
			}
		}
		if len(active) == 0 {
			continue
		}

		// Mixed chunked prefill + decode interleaving step whenever any active slot is prefilling.
		if s.mixedEng != nil {
			live := active[:0]
			for _, a := range active {
				if a.prefilling && a.req.cancelled() {
					releaseSlot(a, false)
					a.req.done <- batchResult{tokens: a.gen}
					continue
				}
				live = append(live, a)
			}
			active = live
			if len(active) == 0 {
				continue
			}

			hasPref := false
			for _, a := range active {
				if a.prefilling {
					hasPref = true
					break
				}
			}
			if hasPref {
				syncCaps()
				slideCap, _ := s.slotCaps()
				slideWin := 0
				if sw, ok := s.eng.(interface{ SlotSlidingWindow() int }); ok {
					slideWin = sw.SlotSlidingWindow()
				}
				safeSlideChunk := 0
				if slideCap > 0 && slideWin > 0 {
					safeSlideChunk = max(1, slideCap-slideWin+1)
				}
				budget := s.prefillChunk
				if budget <= 0 {
					budget = min(s.mixedEng.MaxMixedBatchTokens(), 128)
				}

				type rowAction struct {
					state  *activeSlotState
					isPref bool
					newOff int
					logitI int
				}
				var rowSlots, rowPositions, rowTokens, logitRows []int
				var actions []rowAction

				// 1) Pack ALL decoding slots first (with logitRows).
				for _, a := range active {
					if a.prefilling {
						continue
					}
					if len(logitRows) >= 16 || len(rowSlots) >= budget {
						break
					}
					logitI := len(logitRows)
					logitRows = append(logitRows, len(rowSlots))
					rowSlots = append(rowSlots, a.slot)
					rowPositions = append(rowPositions, a.seqLen)
					rowTokens = append(rowTokens, a.lastTok)
					actions = append(actions, rowAction{
						state:  a,
						isPref: false,
						newOff: a.seqLen + 1,
						logitI: logitI,
					})
				}

				// 2) Distribute remaining budget across ready prefilling slots.
				decodeRows := len(rowSlots)
				remBudget := budget - decodeRows
				type prefCand struct {
					a        *activeSlotState
					maxChunk int
					alloc    int
				}
				var cands []prefCand
				for _, a := range active {
					if !a.prefilling || a.waitingForDonor != nil {
						continue
					}
					need := len(a.req.promptIDs) - a.prefillOff
					// Cap chunk at earliest waiting sibling's sharedPrefixLen so blit stays ring-safe.
					for _, sib := range active {
						if sib.waitingForDonor == a && sib.sharedPrefixLen > a.prefillOff && sib.sharedPrefixLen-a.prefillOff < need {
							need = sib.sharedPrefixLen - a.prefillOff
						}
					}
					if safeSlideChunk > 0 && need > 0 && a.prefillOff+need-1 >= slideWin {
						if a.prefillOff < slideWin {
							toBoundary := slideWin - a.prefillOff
							limit := max(toBoundary, safeSlideChunk)
							if need > limit {
								need = limit
							}
						} else if need > safeSlideChunk {
							need = safeSlideChunk
						}
					}
					if need > 0 {
						cands = append(cands, prefCand{a: a, maxChunk: need})
					}
				}
				if remBudget > 0 && len(cands) > 0 {
					left := remBudget
					share := max(1, remBudget/len(cands))
					for i := range cands {
						if left <= 0 {
							break
						}
						take := min(cands[i].maxChunk, share, left)
						cands[i].alloc = take
						left -= take
					}
					for i := range cands {
						if left <= 0 {
							break
						}
						room := cands[i].maxChunk - cands[i].alloc
						if room > 0 {
							take := min(room, left)
							cands[i].alloc += take
							left -= take
						}
					}
					for _, c := range cands {
						a := c.a
						n := c.alloc
						if n <= 0 {
							continue
						}
						finishes := (a.prefillOff + n == len(a.req.promptIDs))
						if finishes && len(logitRows) == 16 {
							n--
							finishes = false
							if n <= 0 {
								continue
							}
						}
						for k := 0; k < n; k++ {
							rowSlots = append(rowSlots, a.slot)
							rowPositions = append(rowPositions, a.prefillOff+k)
							rowTokens = append(rowTokens, a.req.promptIDs[a.prefillOff+k])
						}
						logitI := -1
						if finishes {
							logitI = len(logitRows)
							logitRows = append(logitRows, len(rowSlots)-1)
						}
						actions = append(actions, rowAction{
							state:  a,
							isPref: true,
							newOff: a.prefillOff + n,
							logitI: logitI,
						})
					}
				}

				if len(rowSlots) == 0 {
					for _, a := range active {
						if a.waitingForDonor != nil {
							a.waitingForDonor = nil
							a.sharedPrefixLen = 0
						}
					}
					continue
				}

				preds, err := s.mixedEng.StepMixedBatchSlots(rowSlots, rowPositions, rowTokens, logitRows)
				end := time.Now()
				s.batchedSteps.Add(1)
				if err == nil && len(preds) != len(logitRows) {
					err = fmt.Errorf("StepMixedBatchSlots returned %d predictions for %d logitRows", len(preds), len(logitRows))
				}
				if err != nil {
					for _, a := range active {
						releaseSlot(a, false)
						a.req.done <- batchResult{tokens: a.gen, err: err}
					}
					active = active[:0]
					continue
				}

				if decodeRows > 0 && decodeRows < len(rowSlots) {
					s.interleavedSteps.Add(1)
				}

				// Pass 1: commit seqLens, record active prefixes, and unblock waiting siblings
				// BEFORE releasing any finished slot back to freeSlots.
				for _, act := range actions {
					a := act.state
					if act.isPref {
						a.prefillOff = act.newOff
						a.seqLen = act.newOff
					} else {
						a.seqLen = act.newOff
					}
					s.seqSetter.SetSlotSeqLen(a.slot, a.seqLen)
					if act.isPref && s.slotPrefixes != nil && len(a.req.overrides) == 0 {
						needRecord := act.logitI >= 0
						if !needRecord {
							for _, sib := range active {
								if sib.waitingForDonor == a && a.prefillOff >= sib.sharedPrefixLen {
									needRecord = true
									break
								}
							}
						}
						if needRecord {
							s.slotPrefixes.RecordActivePrefix(a.slot, a.req.promptIDs[:a.prefillOff], a.prefillOff)
						}
					}
					if act.isPref {
						for _, sib := range active {
							if sib.waitingForDonor == a && a.prefillOff >= sib.sharedPrefixLen {
								if s.copier != nil && s.copier.CopySlotPrefix(sib.slot, a.slot, sib.sharedPrefixLen) == nil {
									sib.prefixCached = sib.sharedPrefixLen
									sib.prefillOff = sib.sharedPrefixLen
									sib.seqLen = sib.sharedPrefixLen
									if s.slotPrefixes != nil {
										s.slotPrefixes.RecordActivePrefix(sib.slot, sib.req.promptIDs[:sib.prefillOff], sib.prefillOff)
									}
								} else {
									s.batchEng.ResetSlot(sib.slot)
									sib.prefixCached = 0
									sib.prefillOff = 0
									sib.seqLen = 0
								}
								sib.waitingForDonor = nil
							}
						}
					}
				}

				// Pass 2: emit tokens and transition/finish slots.
				finished := make(map[*activeSlotState]bool)
				baseStats := s.eng.Stats()
				for _, act := range actions {
					if act.logitI < 0 {
						continue
					}
					a := act.state
					tok := preds[act.logitI]
					if act.isPref {
						a.first = end
						a.prefilling = false
						a.lastTok = tok
						history := make([]int, len(a.req.promptIDs)+1)
						copy(history, a.req.promptIDs)
						history[len(a.req.promptIDs)] = tok
						a.history = history
						a.gen = append(a.gen, tok)
					} else {
						a.lastTok = tok
						a.gen = append(a.gen, tok)
						a.history = append(a.history, tok)
					}
					if a.req.onToken != nil {
						a.req.onToken(tok)
					}
					if a.stopSet[tok] || len(a.gen) >= a.req.maxTokens || a.req.cancelled() {
						finished[a] = true
						releaseSlot(a, true)
						a.req.done <- batchResult{tokens: a.gen, stats: a.stats(baseStats, end)}
					}
				}
				if len(finished) > 0 {
					keep := active[:0]
					for _, a := range active {
						if !finished[a] {
							keep = append(keep, a)
						}
					}
					active = keep
				}
				continue
			}
		}

		if s.specEng != nil && os.Getenv("EOS_MULTISLOT_SPEC") != "0" {
			slideCap, fullCap := s.slotCaps()
			slideWin := 0
			if sw, ok := s.eng.(interface{ SlotSlidingWindow() int }); ok {
				slideWin = sw.SlotSlidingWindow()
			}
			drafts := make([]specSlotDraft, len(active))
			hasDraft := false
			var dfIdx, dfSlots, dfAnchors []int
			dfReady := s.msDFlash != nil && s.msDFlash.MultiSlotDFlashReady()
			for i, a := range active {
				var draft []int
				rem := a.req.maxTokens - len(a.gen)
				slideOK := slideCap <= 0 || (slideWin > 0 && slideCap-slideWin+1 >= 4) || a.seqLen+4 <= slideCap
				headroomOK := fullCap > 0 && a.seqLen+4 <= fullCap && slideOK
				if a.req.temperature == 0 && rem >= 2 && headroomOK {
					maxDraft := min(3, rem-1)
					draft = museglimmer.PromptLookupDraft(a.history, maxDraft)
					if len(draft) > 0 {
						hasDraft = true
					}
					if dfReady && len(draft) < 2 {
						dfIdx = append(dfIdx, i)
						dfSlots = append(dfSlots, a.slot)
						dfAnchors = append(dfAnchors, a.lastTok)
					}
				}
				drafts[i] = specSlotDraft{
					Slot:      a.slot,
					AnchorTok: a.lastTok,
					Draft:     draft,
					BasePos:   a.seqLen,
				}
			}
			if len(dfSlots) > 0 {
				capPerSlot := 3
				if len(active) == 1 {
					capPerSlot = 7
				}
				perSlotMax := min(capPerSlot, (16/len(dfSlots))-1)
				if perSlotMax > 0 {
					if dfDrafts, err := s.msDFlash.DraftMultiSlot(dfSlots, dfAnchors, perSlotMax); err == nil {
						for j, origIdx := range dfIdx {
							if j >= len(dfDrafts) || len(dfDrafts[j]) == 0 {
								continue
							}
							a := active[origIdx]
							rem := a.req.maxTokens - len(a.gen)
							cand := dfDrafts[j]
							if len(cand) > rem-1 {
								cand = cand[:rem-1]
							}
							slideOK := slideCap <= 0 || (slideWin > 0 && slideCap-slideWin+1 >= len(cand)+1) || a.seqLen+len(cand)+1 <= slideCap
							if !slideOK || (fullCap > 0 && a.seqLen+len(cand)+1 > fullCap) {
								continue
							}
							if len(cand) > len(drafts[origIdx].Draft) {
								drafts[origIdx].Draft = cand
								hasDraft = true
							}
						}
					}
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
							if s.msDFlash != nil {
								s.msDFlash.CommitMultiSlotDraft(a.slot, committedKVLen)
							}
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
					if s.msDFlash != nil {
						s.msDFlash.CommitMultiSlotDraft(a.slot, a.seqLen)
					}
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
