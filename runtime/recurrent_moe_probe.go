package eosruntime

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"m31labs.dev/eos/runtime/backend"
)

func validateRecurrentMoEProbe(text string) error {
	if text == "" {
		return fmt.Errorf("RecurrentMoE probe: empty")
	}
	if len(text) > 512 {
		return fmt.Errorf("RecurrentMoE probe: %d bytes exceeds 512", len(text))
	}
	if strings.TrimSpace(text) != text {
		return fmt.Errorf("RecurrentMoE probe: leading or trailing whitespace")
	}
	for i := 0; i < len(text); i++ {
		b := text[i]
		if b == '<' || b == '>' || b == '|' {
			return fmt.Errorf("RecurrentMoE probe: special-token markup at byte %d", i)
		}
		if b < 0x20 || b > 0x7e {
			return fmt.Errorf("RecurrentMoE probe: non-visible or non-ASCII byte %d at %d", b, i)
		}
	}
	return nil
}

// Use only the readout's private feature slot. The shared prompt retains its
// original end state for other requests and for adapters without a probe.
func (m *RecurrentMoETextModel) prepareIntentProbe(ctx context.Context, r *recurrentMoESemanticReadout, state *RecurrentMoETextState, device *recurrentMoEDeviceDecode, capacity int) error {
	if r == nil || r.memory == nil || r.adapter == nil || r.adapter.Intent == nil {
		return nil
	}
	projection := r.adapter.Intent.Context
	if projection == nil || projection.Probe == "" {
		return nil
	}
	mixed, err := m.probeHidden(ctx, projection.Probe, r.tokenizer, state, device, capacity)
	if err != nil {
		return err
	}
	r.promptMixed = mixed
	return nil
}

// probeHidden computes an auxiliary representation before consuming any
// answer token. The cloned PLE history and resident checkpoint let the next
// continuation resume at the original prompt even after cancellation.
func (m *RecurrentMoETextModel) probeHidden(ctx context.Context, text string, tok *HFBPETokenizer, state *RecurrentMoETextState, device *recurrentMoEDeviceDecode, capacity int) (mixed []float32, err error) {
	if m == nil {
		return nil, fmt.Errorf("RecurrentMoE probe: nil model")
	}
	if ctx == nil {
		return nil, fmt.Errorf("RecurrentMoE probe: nil context")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := validateRecurrentMoEProbe(text); err != nil {
		return nil, err
	}
	if tok == nil || state == nil || state.model != m || state.failed || device == nil {
		return nil, fmt.Errorf("RecurrentMoE probe: invalid sequence, tokenizer, or device")
	}
	tokens := tok.Encode(text)
	if state.position < 0 || state.position >= capacity || state.position >= m.cfg.MaxPositions ||
		len(tokens) < 2 || len(tokens) > min(64, m.prefillBlockSize, capacity-state.position, m.cfg.MaxPositions-state.position) {
		return nil, fmt.Errorf("RecurrentMoE probe: invalid length %d at position %d (capacity %d)", len(tokens), state.position, capacity)
	}

	stack, ok := device.routed.(backend.RecurrentMoEResidentContinuationSession)
	if !ok || stack == nil {
		return nil, fmt.Errorf("RecurrentMoE probe: device has no resident continuation session")
	}
	cp, ok := device.delta.(recurrentMoETurnCheckpointer)
	if !ok || cp == nil {
		return nil, fmt.Errorf("RecurrentMoE probe: device has no turn checkpointer")
	}

	restore, release, err := cp.CheckpointResidentTurn(state.position)
	if err != nil {
		return nil, fmt.Errorf("RecurrentMoE probe checkpoint: %w", err)
	}
	if release != nil {
		defer release()
	}
	if restore == nil || release == nil {
		return nil, fmt.Errorf("RecurrentMoE probe: incomplete checkpoint")
	}
	defer func() {
		if restoreErr := restore(); restoreErr != nil {
			mixed = nil
			err = errors.Join(err, fmt.Errorf("RecurrentMoE probe restore: %w", restoreErr))
		}
	}()
	branch := state.clonePromptState()
	width := m.cfg.HiddenSize * m.cfg.ResidualStreams
	lastStreams := make([]float32, width)
	if err := m.forwardResidentContinuation(ctx, tokens, branch, device, stack, lastStreams); err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	mixed = make([]float32, m.cfg.HiddenSize)
	m.mixer.mix(lastStreams, mixed, nil)
	return mixed, nil
}
