package eosruntime

import (
	"fmt"
	"slices"

	"github.com/odvcencio/gotreesitter"

	"m31labs.dev/eos/runtime/backend"
)

// Holds speculative decoding settings.
type LoopedSpeculativeConfig struct {
	EnablePromptLookup  bool
	EnableLoopEarlyExit bool
	DraftPasses         int
	DraftTokens         int
	ASTLang             string
}

// Counts speculative outcomes.
type LoopedSpeculativeStats struct {
	Drafted        int
	Accepted       int
	Rollbacks      int
	LoopDraftSteps int
}

type loopedSlotSnapshot struct {
	kConv        []float32
	vConv        []float32
	postAttnConv []float32
	postMLPConv  []float32
	kv           []cachedKVEntry
}

type loopedStateSnapshot struct {
	pos     int
	slots   []loopedSlotSnapshot
	kvSnaps []*loopedKVSnapshot
	hasKV   bool
	gpuSnap *backend.LoopedMoEStateSnapshot
	gpu     bool
}

func cloneLoopedF32(v []float32) []float32 {
	if v == nil {
		return nil
	}
	out := make([]float32, len(v))
	copy(out, v)
	return out
}

func cloneLoopedKVEntries(entries []cachedKVEntry) []cachedKVEntry {
	if entries == nil {
		return nil
	}
	out := make([]cachedKVEntry, len(entries))
	for i, e := range entries {
		out[i] = cachedKVEntry{pos: e.pos, k: cloneLoopedF32(e.k), v: cloneLoopedF32(e.v)}
	}
	return out
}

// Snapshots decoder state for rollback.
func snapshotLoopedState(m *LoopedMoEDecoder, st *LoopedMoEState) *loopedStateSnapshot {
	if st == nil {
		return nil
	}
	snap := &loopedStateSnapshot{pos: st.pos}
	if m != nil && m.gpuActive && m.deviceExec != nil {
		gpuSnap, err := m.deviceExec.SnapshotLoopedStateGPU()
		if err == nil {
			snap.gpuSnap = gpuSnap
			snap.gpu = true
			return snap
		}
	}
	snap.slots = make([]loopedSlotSnapshot, len(st.slots))
	for i := range st.slots {
		s := &st.slots[i]
		snap.slots[i] = loopedSlotSnapshot{
			kConv:        cloneLoopedF32(s.kConv),
			vConv:        cloneLoopedF32(s.vConv),
			postAttnConv: cloneLoopedF32(s.postAttnConv),
			postMLPConv:  cloneLoopedF32(s.postMLPConv),
			kv:           cloneLoopedKVEntries(s.kv),
		}
	}
	if st.kvRings != nil {
		snap.kvSnaps = st.kvRings.snapshotAll()
		snap.hasKV = true
	}
	return snap
}

// Restores decoder state from snapshot.
func restoreLoopedState(m *LoopedMoEDecoder, st *LoopedMoEState, snap *loopedStateSnapshot) {
	if st == nil || snap == nil {
		return
	}
	st.pos = snap.pos
	if snap.gpu {
		if m != nil && m.gpuActive && m.deviceExec != nil {
			_ = m.deviceExec.RestoreLoopedStateGPU(snap.gpuSnap)
		}
		return
	}
	for i := range snap.slots {
		if i >= len(st.slots) {
			break
		}
		st.slots[i].kConv = cloneLoopedF32(snap.slots[i].kConv)
		st.slots[i].vConv = cloneLoopedF32(snap.slots[i].vConv)
		st.slots[i].postAttnConv = cloneLoopedF32(snap.slots[i].postAttnConv)
		st.slots[i].postMLPConv = cloneLoopedF32(snap.slots[i].postMLPConv)
		st.slots[i].kv = cloneLoopedKVEntries(snap.slots[i].kv)
	}
	if snap.hasKV {
		if st.kvRings != nil {
			st.kvRings.restoreAll(snap.kvSnaps)
		}
	} else if m != nil && st.kvRings != nil {
		st.kvRings = m.buildKVSlotSet(len(st.slots))
	}
}

// Steps one token with pass cap.
func stepTokenWithPasses(m *LoopedMoEDecoder, st *LoopedMoEState, token int, logits []float32, maxPass int) error {
	if m == nil {
		return fmt.Errorf("nil looped MoE decoder")
	}
	if st == nil || st.model != m {
		return fmt.Errorf("looped MoE requires a state from this decoder")
	}
	if token < 0 || token >= m.cfg.VocabSize {
		return fmt.Errorf("invalid token %d", token)
	}
	outLen := m.VocabSize()
	if logits != nil && len(logits) < outLen {
		return fmt.Errorf("invalid logits length %d", len(logits))
	}
	if m.gpuActive && m.deviceExec != nil {
		effPasses := maxPass
		if effPasses <= 0 || effPasses > m.cfg.loopPasses() {
			effPasses = m.cfg.loopPasses()
		}
		raw, err := m.embedRow(token)
		if err != nil {
			return err
		}
		scr := m.ensureScratch(st)
		copy(scr.embedCopy, raw)
		computeLogits := logits != nil
		var outLogits []float32
		if computeLogits {
			outLogits = logits[:outLen]
		}
		if _, err := m.deviceExec.ForwardLoopedTokenGPU(scr.embedCopy[:len(raw)], computeLogits, outLogits, effPasses); err != nil {
			return err
		}
		st.pos++
		return nil
	}
	return m.forwardTokenCPU(st, token, logits, maxPass, nil)
}

// Drafts tokens from repeated history.
func PromptLookupDraft(history []int, maxDraft, minMatch int) []int {
	if maxDraft <= 0 || len(history) < 2 {
		return nil
	}
	if minMatch <= 0 {
		minMatch = 1
	}
	if minMatch > len(history)-1 {
		return nil
	}
	maxMatch := len(history) - 1
	if maxMatch > 16 && minMatch <= 16 {
		maxMatch = 16
	}
	for matchLen := maxMatch; matchLen >= minMatch; matchLen-- {
		suffixStart := len(history) - matchLen
		suffix := history[suffixStart:]
		for start := suffixStart - matchLen; start >= 0; start-- {
			match := true
			for j := 0; j < matchLen; j++ {
				if history[start+j] != suffix[j] {
					match = false
					break
				}
			}
			if !match {
				continue
			}
			end := start + matchLen
			contEnd := end + maxDraft
			if contEnd > len(history) {
				contEnd = len(history)
			}
			if end < contEnd {
				return append([]int(nil), history[end:contEnd]...)
			}
		}
	}
	return nil
}

// Generates greedily with speculation.
func (m *LoopedMoEDecoder) GenerateSpeculative(state *LoopedMoEState, prompt []int, maxNewTokens int, eosTokens []int, cfg LoopedSpeculativeConfig) ([]int, LoopedSpeculativeStats, error) {
	var stats LoopedSpeculativeStats
	if m == nil {
		return nil, stats, fmt.Errorf("nil looped MoE decoder")
	}
	if state == nil {
		return nil, stats, fmt.Errorf("nil looped MoE state")
	}
	if len(prompt) == 0 {
		return nil, stats, fmt.Errorf("empty prompt")
	}
	logitsBuf := make([]float32, m.VocabSize())
	if err := m.Prefill(state, prompt, logitsBuf); err != nil {
		return nil, stats, err
	}
	out := make([]int, 0)
	if maxNewTokens <= 0 {
		return out, stats, nil
	}
	draftLimit := cfg.DraftTokens
	if draftLimit <= 0 {
		draftLimit = 4
	}
	loopDraftEnabled := cfg.EnableLoopEarlyExit && cfg.DraftPasses > 0 && cfg.DraftPasses < m.cfg.loopPasses()
	for len(out) < maxNewTokens {
		roundSnap := snapshotLoopedState(m, state)
		entryLogits := append([]float32(nil), logitsBuf...)
		expected := loopedArgmax(entryLogits)

		var cont []int
		if cfg.EnablePromptLookup {
			hist := make([]int, 0, len(prompt)+len(out)+1)
			hist = append(hist, prompt...)
			hist = append(hist, out...)
			hist = append(hist, expected)
			cont = PromptLookupDraft(hist, draftLimit, 1)
		}
		if len(cont) == 0 && loopDraftEnabled {
			draftLogits := append([]float32(nil), entryLogits...)
			cur := expected
			limit := draftLimit
			if rem := maxNewTokens - len(out) - 1; rem < limit {
				limit = rem
			}
			for i := 0; i < limit; i++ {
				if err := stepTokenWithPasses(m, state, cur, draftLogits, max(1, cfg.DraftPasses)); err != nil {
					return nil, stats, err
				}
				stats.LoopDraftSteps++
				cur = loopedArgmax(draftLogits)
				cont = append(cont, cur)
				if cur == m.cfg.EndToken || slices.Contains(eosTokens, cur) {
					break
				}
			}
		}
		if len(cont) > 0 {
			stats.Drafted += len(cont)
			restoreLoopedState(m, state, roundSnap)
			stats.Rollbacks++
		}

		fullLogits := append([]float32(nil), entryLogits...)
		verifySeq := make([]int, 0, len(cont)+1)
		verifySeq = append(verifySeq, expected)
		verifySeq = append(verifySeq, cont...)
		for idx, cand := range verifySeq {
			if len(out) >= maxNewTokens {
				break
			}
			expTok := loopedArgmax(fullLogits)
			matched := cand == expTok
			if matched && idx > 0 {
				stats.Accepted++
			}
			out = append(out, expTok)
			if expTok == m.cfg.EndToken || slices.Contains(eosTokens, expTok) {
				copy(logitsBuf, fullLogits)
				return out, stats, nil
			}
			if len(out) >= maxNewTokens {
				copy(logitsBuf, fullLogits)
				return out, stats, nil
			}
			if err := stepTokenWithPasses(m, state, expTok, fullLogits, 0); err != nil {
				return nil, stats, err
			}
			if !matched {
				break
			}
		}
		copy(logitsBuf, fullLogits)
	}
	return out, stats, nil
}

// Picks highest-logit valid candidate.
func VerifyLoopedASTLookahead(lang, prefix string, tok interface{ DecodeWithOptions([]int32, bool) string }, logits []float32, suffix string, topK int) int {
	if len(logits) == 0 {
		return -1
	}
	top1 := loopedArgmax(logits)
	if tok == nil || topK <= 1 {
		return top1
	}
	entry := resolveTreeSitterLanguage(lang, "")
	if entry == nil {
		return top1
	}
	langObj := entry.Language()
	if langObj == nil {
		return top1
	}
	parser := gotreesitter.NewParser(langObj)
	k := topK
	if k > len(logits) {
		k = len(logits)
	}
	for _, candidate := range topLogits(logits, k, 1) {
		id := int(candidate.id)
		text := tok.DecodeWithOptions([]int32{int32(id)}, false)
		src := []byte(prefix + text + suffix)
		var tree *gotreesitter.Tree
		var err error
		if entry.TokenSourceFactory != nil {
			ts := entry.TokenSourceFactory(src, langObj)
			tree, err = parser.ParseWithTokenSource(src, ts)
		} else {
			tree, err = parser.Parse(src)
		}
		if err != nil || tree == nil {
			continue
		}
		root := tree.RootNode()
		valid := root != nil && !root.HasError() && countASTErrors(root) == 0
		tree.Release()
		if valid {
			return id
		}
	}
	return top1
}
