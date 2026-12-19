package eosruntime

import (
	"context"
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"

	"m31labs.dev/eos/runtime/backend"
)

type recurrentMoEJointSession interface {
	ForwardResidentJointRows(output, input, rotary []float32, embeddings [][]float32, promptRows int) (func(bool), error)
}

type recurrentMoEJointAdapter struct {
	stack      recurrentMoEJointSession
	promptRows int
	finish     func(bool)
}

func (a *recurrentMoEJointAdapter) ForwardResidentContinuation(output, input, rotary []float32, embeddings [][]float32) error {
	if a == nil || a.stack == nil || a.finish != nil {
		return fmt.Errorf("invalid RecurrentMoE joint continuation")
	}
	finish, err := a.stack.ForwardResidentJointRows(output, input, rotary, embeddings, a.promptRows)
	if err != nil {
		return err
	}
	if finish == nil {
		return fmt.Errorf("missing RecurrentMoE joint finish")
	}
	a.finish = finish
	return nil
}

var _ backend.RecurrentMoEResidentContinuationSession = (*recurrentMoEJointAdapter)(nil)

func (m *RecurrentMoETextModel) verifyJointPlan(ctx context.Context, r *recurrentMoESemanticReadout, g *recurrentMoEGrammar,
	limit, vocab int, end int32, stops []int32, suffix []int32, root *recurrentMoEResidentSnapshot,
	stack recurrentMoEJointSession) ([]int32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if m == nil || r == nil || r.adapter == nil || g == nil || root == nil || root.state == nil ||
		root.device == nil || root.device.promptRestore == nil || stack == nil || vocab <= 0 || limit <= 0 || len(suffix) == 0 || len(suffix) >= min(384, m.prefillBlockSize) {
		return nil, nil
	}
	if len(r.adapter.DraftFirst) != m.cfg.HiddenSize || len(r.adapter.Draft) == 0 {
		return nil, nil
	}
	planner := r.draftPlanner()
	plan, err := planner.planSemanticAnswer(g, vocab, end, stops, limit, func(field, _ int) []float32 {
		if field == 0 {
			return r.adapter.DraftFirst
		}
		if field-1 < 0 || field-1 >= len(r.adapter.Draft) {
			return nil
		}
		return r.adapter.Draft[field-1]
	})
	if err != nil {
		return nil, err
	}
	planInputs, ok := semanticAnswerInputs(plan)
	if !ok || len(planInputs) < 2 {
		return nil, nil
	}
	total := len(suffix) + len(planInputs)
	if total > min(384, m.prefillBlockSize) || root.state.position < 0 ||
		total > min(root.capacity, m.cfg.MaxPositions)-root.state.position {
		return nil, nil
	}
	inputs := slices.Concat(suffix, planInputs)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := root.device.promptRestore(); err != nil {
		return nil, err
	}
	width := m.cfg.HiddenSize * m.cfg.ResidualStreams
	allStreams := make([]float32, total*width)
	adapter := &recurrentMoEJointAdapter{stack: stack, promptRows: len(suffix)}
	accepted := false
	defer func() {
		if adapter.finish != nil {
			adapter.finish(accepted)
		}
	}()
	if err := m.forwardResidentContinuation(ctx, inputs, root.state.clonePromptState(), root.device, adapter, allStreams); err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	actual, err := planner.planSemanticAnswer(g, vocab, end, stops, limit, func(field, offset int) []float32 {
		if field < 0 || field >= len(plan.openers) {
			return nil
		}
		j := len(suffix) + plan.openers[field]
		if offset != plan.openers[field] || j < len(suffix) || j >= total {
			return nil
		}
		row := allStreams[j*width : (j+1)*width]
		mixed := make([]float32, m.cfg.HiddenSize)
		m.mixer.mix(row, mixed, nil)
		return mixed
	})
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if !slices.Equal(plan.ids, actual.ids) || !slices.Equal(plan.openers, actual.openers) {
		return nil, nil
	}
	accepted = true
	return actual.ids, nil
}

func (m *RecurrentMoETextModel) jointSemanticAnswer(ctx context.Context, prompt []int32, opts GenerateOptions, limit int, cache *recurrentMoEPromptCache) (GenerateResult, bool, error) {
	if m == nil || cache == nil || cache.shared == nil || opts.Tokenizer == nil || opts.recurrentMoEGrammar == nil || limit <= 0 {
		return GenerateResult{}, false, nil
	}
	if err := ctx.Err(); err != nil {
		return GenerateResult{}, false, err
	}
	if os.Getenv("EOS_RECURRENT_MOE_SEMANTIC_JOINT") != "1" ||
		os.Getenv("EOS_RECURRENT_MOE_SEMANTIC_DRAFT") != "1" ||
		os.Getenv("EOS_RECURRENT_MOE_SEMANTIC_ANSWER") != "1" {
		return GenerateResult{}, false, nil
	}
	blockSize, err := strconv.Atoi(os.Getenv("EOS_RECURRENT_MOE_SEMANTIC_BLOCK"))
	if err != nil || blockSize < 2 || blockSize > 32 {
		return GenerateResult{}, false, nil
	}

	shared := cache.shared
	root := &shared.root

	// Declined proposals return to resumeAt, which rewinds the shared root
	// before the uncached prompt suffix is evaluated as usual.
	if !m.residentPrefill || !cache.moveOnly || cache.limit <= 0 ||
		opts.Temperature != 0 || opts.KeepSpecialTokens || len(opts.StopStrings) > 0 ||
		m.mtpDraftTokens != 0 || m.draftRead != nil || m.dflashSelector != nil || m.evidence == nil || m.evidence.Version != 2 ||
		len(m.evidence.Draft) == 0 || len(m.evidence.DraftFirst) == 0 ||
		(m.evidence.Intent != nil && m.evidence.Intent.Context != nil) ||
		root.state == nil || root.state.position != len(root.tokens) || root.device == nil || root.device.promptRestore == nil ||
		root.device.mtp != nil || root.device.dflash != nil {
		return GenerateResult{}, false, nil
	}
	if len(prompt) > m.cfg.MaxPositions || limit > m.cfg.MaxPositions-len(prompt) {
		return GenerateResult{}, false, nil
	}
	if len(root.tokens) == 0 || len(root.tokens) >= len(prompt) ||
		root.capacity < len(prompt)+limit-1 {
		return GenerateResult{}, false, nil
	}
	if cache.archiveTokens <= 0 || cache.archiveTokens >= len(prompt) {
		return GenerateResult{}, false, nil
	}
	align := max(1, m.cfg.IndexerBlock)
	archiveCut := cache.archiveTokens / align * align
	if archiveCut <= 0 || archiveCut != len(root.tokens) ||
		!slices.Equal(root.tokens, prompt[:archiveCut]) {
		return GenerateResult{}, false, nil
	}
	totalCap := min(384, m.prefillBlockSize)
	if totalCap <= 1 || len(prompt)-archiveCut >= totalCap {
		return GenerateResult{}, false, nil
	}

	stack, _ := root.device.routed.(recurrentMoEJointSession)
	if stack == nil {
		return GenerateResult{}, false, nil
	}

	// Private readout only; no Context/promptMixed projection is attached,
	// so a trained projection remains unsupported in joint mode.
	readout := &recurrentMoESemanticReadout{
		adapter:   m.evidence,
		tokenizer: opts.Tokenizer,
		read:      m.read,
		memory:    semanticRequest(opts.Tokenizer, prompt, shared),
	}
	tokens, err := m.verifyJointPlan(ctx, readout, opts.recurrentMoEGrammar, limit, int(m.cfg.VocabSize),
		int32(m.cfg.EndToken), opts.StopTokenIDs,
		prompt[archiveCut:], root, stack)
	if err != nil {
		return GenerateResult{}, false, err
	}
	if len(tokens) == 0 {
		return GenerateResult{}, false, nil
	}
	if err := ctx.Err(); err != nil {
		return GenerateResult{}, false, err
	}

	// Replay into a private fork; the caller's grammar is committed only
	// after every accepted token has replayed successfully.
	g := opts.recurrentMoEGrammar.fork()
	var text strings.Builder
	for _, id := range tokens {
		if err := ctx.Err(); err != nil {
			return GenerateResult{}, false, err
		}
		decoded := opts.Tokenizer.DecodeWithOptions([]int32{id}, !opts.KeepSpecialTokens)
		if valid, _ := g.advance(decoded, true); !valid {
			return GenerateResult{}, false, fmt.Errorf("invalid verified joint grammar token")
		}
		text.WriteString(decoded)
	}
	if !g.complete {
		return GenerateResult{}, false, fmt.Errorf("incomplete verified joint answer")
	}
	*opts.recurrentMoEGrammar = *g
	cache.resumed = archiveCut
	return GenerateResult{
		PromptTokens:    prompt,
		GeneratedTokens: tokens,
		GeneratedText:   strings.ToValidUTF8(text.String(), "\uFFFD"),
		StopReason:      "eos",
	}, true, nil
}
