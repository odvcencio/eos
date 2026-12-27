package eosruntime

import (
	"fmt"
	"slices"

	"m31labs.dev/eos/runtime/backend"
)

// One serial slot owns the decoder, the live branch and its rollback point.
// Retain only the token IDs represented by the slot, never text or logits.
type loopedPromptCache struct {
	prompt       []int
	consumed     []int
	state        *LoopedMoEState
	saved        *loopedStateSnapshot
	needlePaused bool
	needle       *MoENeedleV3
}

// The last prediction may not have been fed back into the decoder. Use the
// actual position so EOS, stop strings and token limits all agree with KV.
func (c *loopedPromptCache) rememberReply(ids []int32) {
	n := c.state.pos - len(c.prompt)
	if n < 0 || n > len(ids) {
		*c = loopedPromptCache{}
		return
	}
	c.consumed = make([]int, n)
	for i, id := range ids[:n] {
		c.consumed[i] = int(id)
	}
}

// Keep the last prompt token for the requested readout (greedy, sampled or
// constrained). If an editor changes a tail, learn the common prefix for the
// next edit. Splitting prefill never changes the causal token order.
func (c *loopedPromptCache) prepare(dec *LoopedMoEDecoder, prompt []int, maxNew int) (*LoopedMoEState, []int, int, error) {
	previous := *c
	*c = loopedPromptCache{}
	common := 0
	if previous.state != nil && previous.state.model == dec && previous.needle == dec.needle && previous.needlePaused == dec.needlePaused {
		for common < min(len(previous.prompt), len(prompt)) && previous.prompt[common] == prompt[common] {
			common++
		}
	}
	cut := len(prompt) - 1
	// A coincidental greeting or beginning-of-text token should not
	// displace a long prompt. Learn an edit boundary only when it saves
	// at least as many tokens as the new tail costs to replay.
	if common >= len(prompt)-common && common < min(len(previous.prompt), len(prompt)) {
		cut = min(cut, common)
	}
	var state *LoopedMoEState
	var saved *loopedStateSnapshot
	// Save the remaining prompt and every prediction except the last.
	steps := len(prompt) - cut + maxNew - 1
	hit := 0
	// A chat continuation can use the live branch without rewinding. Match
	// token IDs exactly because adding text can retokenize the prior reply.
	live := len(previous.prompt) + len(previous.consumed)
	if previous.consumed != nil && common == len(previous.prompt) &&
		live <= cut && previous.state.pos == live && slices.Equal(previous.consumed, prompt[common:live]) {
		state, hit = previous.state, live
	} else if previous.saved != nil && previous.saved.pos <= min(common, cut) {
		state = previous.state
		if err := restoreLoopedState(state, previous.saved); err != nil {
			return nil, nil, 0, fmt.Errorf("restore Mini prompt: %w", err)
		}
		hit = previous.saved.pos
		// A checkpoint supports repeated restores. Keep it only for the
		// same write set so a shorter request can release a large backup.
		if hit == cut && previous.saved.steps == steps {
			saved = previous.saved
		}
	} else {
		var err error
		state, err = dec.newStateChecked()
		if err != nil {
			return nil, nil, 0, fmt.Errorf("reset Mini prompt: %w", err)
		}
	}
	if cut > 0 && saved == nil {
		if err := dec.prefillPromptPrefix(state, prompt[hit:cut]); err != nil {
			return nil, nil, 0, err
		}
		var err error
		saved, err = snapshotLoopedState(dec, state, steps)
		if err != nil {
			return nil, nil, 0, fmt.Errorf("save Mini prompt: %w", err)
		}
	}
	*c = loopedPromptCache{prompt: prompt, state: state, saved: saved, needlePaused: dec.needlePaused, needle: dec.needle}
	return state, prompt[cut:], hit, nil
}

func (m *LoopedMoEDecoder) supportsPromptCache() bool {
	_, bounded := m.deviceExec.(backend.LoopedMoECheckpointExecutor)
	return !m.gpuActive || bounded
}
