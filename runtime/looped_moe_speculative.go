package eosruntime

import (
	"errors"
	"fmt"
	"os"
	"slices"
	"time"

	"github.com/odvcencio/gotreesitter"

	"m31labs.dev/eos/runtime/backend"
)

// Holds speculative decoding settings.
type LoopedSpeculativeConfig struct {
	EnablePromptLookup  bool
	EnableLoopEarlyExit bool
	EnableTheseus       bool
	DraftPasses         int
	DraftTokens         int
	ASTLang             string
	SkipLayers          []int
}

// DefaultTheseusSkipLayers returns Quiet-K non-boundary interior layer indices
// while strictly preserving AttnRes boundary layers (0, blockSize, 2*blockSize, ...).
// For 24 layers with blockSize=6 it selects [2, 3, 4, 8, 9, 10, 14, 15, 16].
func DefaultTheseusSkipLayers(numLayers, blockSize int) []int {
	if numLayers <= 2 {
		return nil
	}
	if blockSize <= 0 {
		blockSize = 6
	}
	const maxSkip = 9
	var out []int
	for base := 0; base < numLayers && len(out) < maxSkip; base += blockSize {
		end := base + blockSize
		if end > numLayers {
			end = numLayers
		}
		// Keep boundary base, base+1, and end-1; skip interior quiet layers.
		for l := base + 2; l < end-1 && len(out) < maxSkip; l++ {
			out = append(out, l)
		}
	}
	if len(out) == 0 {
		for l := 1; l < numLayers-1 && len(out) < maxSkip; l++ {
			if l%blockSize != 0 {
				out = append(out, l)
			}
		}
	}
	return out
}

// Counts speculative outcomes.
type LoopedSpeculativeStats struct {
	Drafted        int
	Accepted       int
	Rollbacks      int
	LoopDraftSteps int
	PrefillTime    time.Duration `json:"-"`
}

type loopedSlotSnapshot struct {
	kConv        []float32
	vConv        []float32
	postAttnConv []float32
	postMLPConv  []float32
	kv           []cachedKVEntry
}

type loopedStateSnapshot struct {
	pos           int
	slots         []loopedSlotSnapshot
	kvSnaps       []loopedKVSnapshot
	restoreDevice func() error
	steps         int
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

// A checkpoint is local to the active decoder. Each branch may advance at
// most steps tokens before restoring. A device failure must never fall back
// to the CPU state, which is stale while inference runs on the GPU.
func snapshotLoopedState(m *LoopedMoEDecoder, st *LoopedMoEState, steps int) (*loopedStateSnapshot, error) {
	snap := &loopedStateSnapshot{pos: st.pos, steps: steps}
	if m.gpuActive && m.deviceExec != nil {
		device := m.deviceExec
		if bounded, ok := device.(backend.LoopedMoECheckpointExecutor); ok {
			restore, err := bounded.CheckpointLoopedStateGPU(steps)
			if err != nil {
				return nil, err
			}
			if restore == nil {
				return nil, fmt.Errorf("looped GPU returned no restore function")
			}
			snap.restoreDevice = restore
		} else {
			saved, err := device.SnapshotLoopedStateGPU()
			if err != nil {
				return nil, err
			}
			if saved == nil {
				return nil, fmt.Errorf("looped GPU returned an empty snapshot")
			}
			snap.restoreDevice = func() error { return device.RestoreLoopedStateGPU(saved) }
		}
		return snap, nil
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
		snap.kvSnaps = st.kvRings.snapshotAll(steps)
	}
	return snap, nil
}

func restoreLoopedState(st *LoopedMoEState, snap *loopedStateSnapshot) error {
	if st.pos < snap.pos || st.pos-snap.pos > snap.steps {
		return fmt.Errorf("looped branch exceeded its %d-token checkpoint", snap.steps)
	}
	if snap.restoreDevice != nil {
		if err := snap.restoreDevice(); err != nil {
			return err
		}
		st.pos = snap.pos
		return nil
	}
	st.pos = snap.pos
	for i := range snap.slots {
		if i >= len(st.slots) {
			break
		}
		copy(st.slots[i].kConv, snap.slots[i].kConv)
		copy(st.slots[i].vConv, snap.slots[i].vConv)
		copy(st.slots[i].postAttnConv, snap.slots[i].postAttnConv)
		copy(st.slots[i].postMLPConv, snap.slots[i].postMLPConv)
		st.slots[i].kv = cloneLoopedKVEntries(snap.slots[i].kv)
	}
	if st.kvRings != nil {
		st.kvRings.restoreAll(snap.kvSnaps)
	}
	return nil
}

// Drafts tokens from repeated history using an O(N) 2-gram index for long
// contexts while preserving exact longest-match-newest-occurrence semantics.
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
	if len(history) > 64 && maxMatch >= 2 {
		n := len(history)
		index := make(map[uint64][]int, n/2)
		for i := 0; i < n-2; i++ {
			k := (uint64(uint32(history[i])) << 32) | uint64(uint32(history[i+1]))
			index[k] = append(index[k], i)
		}
		for matchLen := maxMatch; matchLen >= max(2, minMatch); matchLen-- {
			suffixStart := n - matchLen
			if suffixStart < matchLen {
				continue
			}
			k := (uint64(uint32(history[suffixStart])) << 32) | uint64(uint32(history[suffixStart+1]))
			positions := index[k]
			maxStart := suffixStart - matchLen
			for p := len(positions) - 1; p >= 0; p-- {
				start := positions[p]
				if start > maxStart {
					continue
				}
				match := true
				for j := 2; j < matchLen; j++ {
					if history[start+j] != history[suffixStart+j] {
						match = false
						break
					}
				}
				if !match {
					continue
				}
				end := start + matchLen
				contEnd := end + maxDraft
				if contEnd > n {
					contEnd = n
				}
				if end < contEnd {
					return append([]int(nil), history[end:contEnd]...)
				}
			}
		}
		if minMatch == 1 {
			last := history[n-1]
			for start := n - 2; start >= 0; start-- {
				if history[start] == last {
					end := start + 1
					contEnd := end + maxDraft
					if contEnd > n {
						contEnd = n
					}
					if end < contEnd {
						return append([]int(nil), history[end:contEnd]...)
					}
				}
			}
		}
		return nil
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
	return m.generateSpeculative(state, prompt, maxNewTokens, eosTokens, cfg, nil)
}

// Feed the known first token and all but the last guess. Each prediction is
// valid up to and including the first mismatch. Later rows must be discarded.
func (m *LoopedMoEDecoder) verifyLoopedBlock(state *LoopedMoEState, device backend.LoopedMoEDraftExecutor, first int, guesses []int) ([]int32, func(int) error, error) {
	inputs := make([]int, len(guesses))
	inputs[0] = first
	copy(inputs[1:], guesses)
	rows := make([][]float32, len(inputs))
	for i, id := range inputs {
		if id < 0 || id >= m.cfg.VocabSize {
			return nil, nil, fmt.Errorf("invalid looped draft input %d", id)
		}
		row, err := m.embedRow(id)
		if err != nil {
			return nil, nil, err
		}
		rows[i] = row
	}
	next := make([]int32, len(inputs))
	rewind, err := device.VerifyLoopedDraftGPU(rows, next)
	if err != nil || rewind == nil {
		return nil, nil, err
	}
	for _, id := range next {
		if id < 0 || int(id) >= m.cfg.VocabSize {
			return nil, nil, errors.Join(fmt.Errorf("invalid looped draft prediction %d", id), rewind())
		}
	}
	pos := state.pos
	state.pos += len(inputs)
	return next, func(keep int) error {
		if err := rewind(); err != nil {
			return err
		}
		state.pos = pos
		// Restore only the verified inputs. The last emitted token has not
		// been consumed, just as in ordinary greedy decoding.
		return m.prefillPromptPrefix(state, inputs[:keep])
	}, nil
}

// visit sees verified tokens only. A stop sequence or disconnect can end
// generation before another draft or verifier step is launched.
func (m *LoopedMoEDecoder) generateSpeculative(state *LoopedMoEState, prompt []int, maxNewTokens int, eosTokens []int, cfg LoopedSpeculativeConfig, visit func(int) (bool, error)) ([]int, LoopedSpeculativeStats, error) {
	return m.generateSpeculativeWithHistory(state, prompt, nil, maxNewTokens, eosTokens, cfg, visit)
}

func (m *LoopedMoEDecoder) generateSpeculativeWithHistory(state *LoopedMoEState, prompt, historyPrefix []int, maxNewTokens int, eosTokens []int, cfg LoopedSpeculativeConfig, visit func(int) (bool, error)) ([]int, LoopedSpeculativeStats, error) {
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
	if maxNewTokens <= 0 {
		out, err := m.GenerateGreedy(state, prompt, maxNewTokens, eosTokens)
		return out, stats, err
	}
	start := time.Now()
	expected, err := m.PrefillGreedy(state, prompt)
	if err != nil {
		return nil, stats, err
	}
	stats.PrefillTime = time.Since(start)
	draftLimit := cfg.DraftTokens
	if draftLimit <= 0 {
		draftLimit = 4
	}
	var verifier backend.LoopedMoEDraftExecutor
	if m.gpuActive && os.Getenv("EOS_LOOPED_VERIFY_BLOCK") != "0" {
		verifier, _ = m.deviceExec.(backend.LoopedMoEDraftExecutor)
		if verifier != nil {
			draftLimit = min(draftLimit, backend.MaxLoopedVerifyTokens)
		}
	}
	draftPasses := cfg.DraftPasses
	skipLayers := cfg.SkipLayers
	if cfg.EnableTheseus {
		if draftPasses <= 0 {
			draftPasses = 1
		}
		if len(skipLayers) == 0 {
			skipLayers = DefaultTheseusSkipLayers(m.cfg.NumLayers, m.cfg.AttnResBlockSize)
		}
	}
	loopDraft := (cfg.EnableLoopEarlyExit || cfg.EnableTheseus) && draftPasses > 0 && draftPasses < m.cfg.loopPasses()
	isEOS := func(tok int) bool { return tok == m.cfg.EndToken || slices.Contains(eosTokens, tok) }
	var history []int
	if cfg.EnablePromptLookup {
		history = make([]int, 0, len(historyPrefix)+len(prompt)+maxNewTokens)
		history = append(history, historyPrefix...)
		history = append(history, prompt...)
	}
	var out []int
	for len(out) < maxNewTokens {
		// The first choice is already verified. Let the client read it
		// while the next draft is being prepared.
		if visit != nil {
			if stop, err := visit(expected); stop || err != nil {
				return append(out, expected), stats, err
			}
		}
		limit := min(draftLimit, maxNewTokens-len(out)-1)
		if limit == 0 || isEOS(expected) {
			return append(out, expected), stats, nil
		}
		var cont []int
		if cfg.EnablePromptLookup {
			cont = PromptLookupDraft(append(history, expected), limit, 1)
		}
		// Prompt lookup only reads history. Save state exclusively for a draft
		// that actually runs the decoder with fewer loop passes.
		if len(cont) == 0 && loopDraft {
			snap, err := snapshotLoopedState(m, state, limit)
			if err != nil {
				return nil, stats, err
			}
			cur := expected
			for i := 0; i < limit; i++ {
				cur, err = m.greedyWithPassesAndSkip(state, cur, draftPasses, skipLayers)
				if err != nil {
					return nil, stats, errors.Join(err, restoreLoopedState(state, snap))
				}
				stats.LoopDraftSteps++
				cont = append(cont, cur)
				if isEOS(cur) {
					break
				}
			}
			if err := restoreLoopedState(state, snap); err != nil {
				return nil, stats, err
			}
			stats.Rollbacks++
		}
		stats.Drafted += len(cont)
		var block []int32
		var truncate func(int) error
		if verifier != nil && len(cont) > 1 {
			block, truncate, err = m.verifyLoopedBlock(state, verifier, expected, cont)
			if err != nil {
				return nil, stats, err
			}
			if block == nil {
				// This workspace cannot replay the graph. Stop probing it.
				verifier = nil
			}
		}
		// Always emit the full decoder's choice, including the first mismatch.
		for i := 0; i <= len(cont); i++ {
			matched := i == 0 || cont[i-1] == expected
			if matched && i > 0 {
				stats.Accepted++
			}
			out = append(out, expected)
			var stop bool
			if i > 0 && visit != nil {
				stop, err = visit(expected)
			}
			done := stop || err != nil || len(out) == maxNewTokens || isEOS(expected)
			if i < len(block) && (!matched || done) {
				if restoreErr := truncate(i); restoreErr != nil {
					return nil, stats, errors.Join(err, restoreErr)
				}
				stats.Rollbacks++
			}
			if done {
				return out, stats, err
			}
			if cfg.EnablePromptLookup {
				history = append(history, expected)
			}
			if matched && i < len(block) {
				expected = int(block[i])
				continue
			}
			expected, err = m.DecodeStepGreedy(state, expected)
			if err != nil {
				return nil, stats, err
			}
			if !matched {
				break
			}
		}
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
