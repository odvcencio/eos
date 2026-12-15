package eosruntime

import (
	"fmt"

	"m31labs.dev/eos/runtime/backend"
)

// One serial slot owns the decoder, the live branch and its rollback point.
// Only the previous prompt is retained. Never cache generated text or logits.
type loopedPromptCache struct {
	prompt       []int
	state        *LoopedMoEState
	saved        *loopedStateSnapshot
	needlePaused bool
	needle       *MoENeedleV3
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
	hit := 0
	if previous.saved != nil && previous.saved.pos <= min(common, cut) {
		state = previous.state
		if err := restoreLoopedState(state, previous.saved); err != nil {
			return nil, nil, 0, fmt.Errorf("restore Mini prompt: %w", err)
		}
		hit = previous.saved.pos
	} else {
		var err error
		state, err = dec.newStateChecked()
		if err != nil {
			return nil, nil, 0, fmt.Errorf("reset Mini prompt: %w", err)
		}
	}
	if cut == 0 {
		return state, prompt, 0, nil
	}
	if err := dec.prefillPromptPrefix(state, prompt[hit:cut]); err != nil {
		return nil, nil, 0, err
	}
	// All remaining prompt tokens and all but the last prediction can
	// modify state. A reused prefix can have a different completion budget.
	saved, err := snapshotLoopedState(dec, state, len(prompt)-cut+maxNew-1)
	if err != nil {
		return nil, nil, 0, fmt.Errorf("save Mini prompt: %w", err)
	}
	*c = loopedPromptCache{prompt: prompt, state: state, saved: saved, needlePaused: dec.needlePaused, needle: dec.needle}
	return state, prompt[cut:], hit, nil
}

func (m *LoopedMoEDecoder) supportsPromptCache() bool {
	_, bounded := m.deviceExec.(backend.LoopedMoECheckpointExecutor)
	return !m.gpuActive || bounded
}
