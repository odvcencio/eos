package eosruntime

import (
	"context"
	"fmt"
	"math"
	"slices"
	"strings"
	"sync"

	"m31labs.dev/eos/runtime/backend"
)

func runDeduplicatedExternalVerifier(ctx context.Context, candidates []RecurrentMoETTCCandidate, fn RecurrentMoETTCVerifierFunc) error {
	type verifyOutcome struct {
		score  float64
		passed bool
		detail string
		err    error
	}
	uniqueIdx := make([]int, 0, len(candidates))
	textToUnique := make(map[string]int, len(candidates))
	candToUnique := make([]int, len(candidates))
	for i := range candidates {
		key := candidates[i].Text
		if u, ok := textToUnique[key]; ok {
			candToUnique[i] = u
			continue
		}
		u := len(uniqueIdx)
		textToUnique[key] = u
		uniqueIdx = append(uniqueIdx, i)
		candToUnique[i] = u
	}

	outcomes := make([]verifyOutcome, len(uniqueIdx))
	workers := min(4, len(uniqueIdx))
	jobs := make(chan int, len(uniqueIdx))
	for u := range uniqueIdx {
		jobs <- u
	}
	close(jobs)

	var wg sync.WaitGroup
	for range workers {
		wg.Go(func() {
			for u := range jobs {
				if err := ctx.Err(); err != nil {
					outcomes[u].err = err
					return
				}
				idx := uniqueIdx[u]
				sc, passed, detail, verr := fn(ctx, candidates[idx])
				outcomes[u] = verifyOutcome{score: sc, passed: passed, detail: detail, err: verr}
			}
		})
	}
	wg.Wait()

	for i := range candidates {
		out := outcomes[candToUnique[i]]
		if out.err != nil {
			return fmt.Errorf("RecurrentMoE TTC verifier candidate %d: %w", i, out.err)
		}
		candidates[i].CustomScore = out.score
		candidates[i].CustomPassed = out.passed
		if out.passed {
			candidates[i].CustomStatus = RecurrentMoETTCVerifyPassed
		} else {
			candidates[i].CustomStatus = RecurrentMoETTCVerifyFailed
		}
		candidates[i].CustomDetail = out.detail
	}
	return nil
}

func runBatchExternalVerifier(ctx context.Context, candidates []RecurrentMoETTCCandidate, fn RecurrentMoETTCVerifierFuncBatch) error {
	if fn == nil || len(candidates) == 0 {
		return nil
	}
	if ctx == nil {
		ctx = context.Background()
	}
	scores, err := fn(ctx, candidates)
	if err != nil {
		return fmt.Errorf("RecurrentMoE TTC batch verifier: %w", err)
	}
	if len(scores) != len(candidates) {
		return fmt.Errorf("RecurrentMoE TTC batch verifier returned %d scores for %d candidates", len(scores), len(candidates))
	}
	for i := range candidates {
		candidates[i].CustomScore = scores[i].Score
		candidates[i].CustomPassed = scores[i].Passed
		if scores[i].Passed {
			candidates[i].CustomStatus = RecurrentMoETTCVerifyPassed
		} else {
			candidates[i].CustomStatus = RecurrentMoETTCVerifyFailed
		}
		candidates[i].CustomDetail = scores[i].Detail
	}
	return nil
}

// runInStateSelfVerify feeds the verification suffix directly into each branch's
// already-hot GPU session in lockstep StepResidentBatch (zero re-prefill!) and
// computes P(Yes) = sigmoid(logsumexp(Yes) - logsumexp(No)).
func (m *RecurrentMoETextModel) runInStateSelfVerify(ctx context.Context, exec backend.RecurrentMoEBatchExecutor,
	branches []*ttcBranch, suffix []int32, yesIDs, noIDs []int32, isChat bool, tok *HFBPETokenizer) error {
	if len(branches) == 0 || len(suffix) == 0 {
		return nil
	}
	// Build per-branch token sequence: feed the pending final generated token (unless it
	// already closed the turn on chat EOS), close an open <think> block if present, then append suffix.
	endTok := int32(m.cfg.EndToken)
	imEndID, hasImEnd := tok.TokenID("<|im_end|>")
	thinkStartID, hasThinkStart := tok.TokenID("<think>")
	thinkEndID, hasThinkEnd := tok.TokenID("</think>")
	seqs := make([][]int32, len(branches))
	maxLen := 0
	for i, b := range branches {
		seq := make([]int32, 0, len(suffix)+3)
		if b.nextToken != 0 || len(b.tokens) > 0 {
			if b.nextToken != endTok && (!hasImEnd || b.nextToken != imEndID) {
				seq = append(seq, b.nextToken)
				openThink := hasThinkEnd && ((hasThinkStart && slices.Contains(b.tokens, thinkStartID) && !slices.Contains(b.tokens, thinkEndID)) ||
					(strings.Contains(b.trimmedText, "<think>") && !strings.Contains(b.trimmedText, "</think>")))
				if isChat && openThink {
					seq = append(seq, thinkEndID)
				}
				if isChat && hasImEnd {
					seq = append(seq, imEndID)
				}
			} else if isChat && hasImEnd {
				seq = append(seq, imEndID)
			}
		}
		seq = append(seq, suffix...)
		seqs[i] = seq
		if len(seq) > maxLen {
			maxLen = len(seq)
		}
	}
	compactReadout := false
	if cr, ok := exec.(backend.RecurrentMoECompactReadoutExecutor); ok && cr.SupportsCompactReadout() {
		compactReadout = true
	}
	combinedYesNo := make([]int32, 0, len(yesIDs)+len(noIDs))
	combinedYesNo = append(combinedYesNo, yesIDs...)
	combinedYesNo = append(combinedYesNo, noIDs...)
	useCompactSelected := compactReadout && len(combinedYesNo) > 0 && len(combinedYesNo) <= backend.RecurrentMoEBatchMaxSelectedLogits

	cursors := make([]int, len(branches))
	for step := 0; step < maxLen; step++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		var stepBranches []*ttcBranch
		var stepIdx []int
		needAnyLogits := false
		for i, b := range branches {
			if cursors[i] >= len(seqs[i]) {
				continue
			}
			b.nextToken = seqs[i][cursors[i]]
			stepBranches = append(stepBranches, b)
			stepIdx = append(stepIdx, i)
			if cursors[i] == len(seqs[i])-1 {
				needAnyLogits = true
			}
		}
		if len(stepBranches) == 0 {
			break
		}
		items, err := m.gatherTTCInputs(stepBranches, false)
		if err != nil {
			return err
		}
		if !needAnyLogits && compactReadout {
			// Intermediate verifier suffix token: skip 81st ResidualMix + 254 MB vocab head + argmax!
			for j := range items {
				items[j].SkipReadout = true
			}
		} else {
			// Only request readout on slots finishing their verification suffix this step.
			for j, origIdx := range stepIdx {
				if cursors[origIdx] == len(seqs[origIdx])-1 {
					if useCompactSelected {
						items[j].SelectedLogits = combinedYesNo
					} else {
						items[j].NeedLogits = true
					}
				}
			}
		}
		results, err := exec.StepResidentBatch(items)
		if err != nil {
			return err
		}
		for j, origIdx := range stepIdx {
			b := branches[origIdx]
			m.advanceRoutedTextState(b.state, b.device, []int32{b.nextToken})
			b.state.position++
			if len(items[j].SelectedLogits) > 0 {
				vals := results[j].SelectedValues
				if len(vals) != len(combinedYesNo) {
					return fmt.Errorf("RecurrentMoE TTC slot %d missing compact selected Yes/No logits", j)
				}
				margin, prob, perr := yesNoMarginProbFromValues(vals[:len(yesIDs)], vals[len(yesIDs):])
				if perr != nil {
					return perr
				}
				b.selfVerified = true
				b.selfMargin = margin
				b.selfProb = prob
			} else if items[j].NeedLogits {
				margin, prob, perr := yesNoMarginProb(results[j].Logits, yesIDs, noIDs)
				if perr != nil {
					return perr
				}
				b.selfVerified = true
				b.selfMargin = margin
				b.selfProb = prob
			}
			cursors[origIdx]++
		}
	}
	return nil
}

// scoreActiveWithPRMProbes evaluates intermediate active branches using reusable
// probe sessions via CopyFrom so active branches' KV/DeltaNet state is never mutated.
func (m *RecurrentMoETextModel) scoreActiveWithPRMProbes(ctx context.Context, exec backend.RecurrentMoEBatchExecutor,
	active []*ttcBranch, probes []*ttcBranch, suffix []int32, yesIDs, noIDs []int32,
	isChat bool, tok *HFBPETokenizer, copyCounter *int) ([]float64, []float64, error) {
	probs := make([]float64, len(active))
	margins := make([]float64, len(active))
	for start := 0; start < len(active); start += len(probes) {
		chunk := min(len(probes), len(active)-start)
		batchProbes := probes[:chunk]
		for j := range chunk {
			src := active[start+j]
			dst := batchProbes[j]
			dstClone, ok := dst.device.delta.(backend.RecurrentMoECloneableSession)
			if !ok {
				return nil, nil, fmt.Errorf("PRM probe slot %d lacks CopyFrom", j)
			}
			if err := dstClone.CopyFrom(src.device.delta); err != nil {
				return nil, nil, err
			}
			*copyCounter++
			dst.state = src.state.clonePromptState()
			dst.tokens = append(dst.tokens[:0], src.tokens...)
			dst.nextToken = src.nextToken
			dst.selfVerified = false
			dst.selfProb = 0
			dst.selfMargin = 0
		}
		if err := m.runInStateSelfVerify(ctx, exec, batchProbes, suffix, yesIDs, noIDs, isChat, tok); err != nil {
			return nil, nil, err
		}
		for j := range chunk {
			probs[start+j] = batchProbes[j].selfProb
			margins[start+j] = batchProbes[j].selfMargin
		}
	}
	return probs, margins, nil
}

func ttcYesNoTokenIDs(tok *HFBPETokenizer) (yesIDs, noIDs []int32) {
	addUnique := func(dst []int32, s string) []int32 {
		ids := tok.Encode(s)
		if len(ids) == 1 && !slices.Contains(dst, ids[0]) {
			return append(dst, ids[0])
		}
		return dst
	}
	for _, s := range []string{"Yes", " Yes", "yes", " yes", "YES"} {
		yesIDs = addUnique(yesIDs, s)
	}
	for _, s := range []string{"No", " No", "no", " no", "NO"} {
		noIDs = addUnique(noIDs, s)
	}
	return yesIDs, noIDs
}

func ttcBuildVerifySuffix(tok *HFBPETokenizer, custom string, isChat, isStep bool) []int32 {
	if strings.TrimSpace(custom) != "" {
		return tok.Encode(custom)
	}
	var prompt string
	if isChat {
		thinkPrefix := ""
		if _, ok := tok.TokenID("<think>"); ok {
			if _, ok2 := tok.TokenID("</think>"); ok2 {
				thinkPrefix = "<think>\n</think>\n\n"
			}
		}
		if isStep {
			prompt = "\n<|im_start|>user\nCheck the partial reasoning above carefully for arithmetic, logic, or code errors. Is this reasoning path sound and on track? Reply with only Yes or No.<|im_end|>\n<|im_start|>assistant\n" + thinkPrefix
		} else {
			prompt = "\n<|im_start|>user\nCarefully audit the solution above for any math, logic, or code mistakes. Is the final answer completely correct? Reply with only Yes or No.<|im_end|>\n<|im_start|>assistant\n" + thinkPrefix
		}
	} else {
		if isStep {
			prompt = "\n\n[Check: Is the reasoning above free of errors and on the right track? Answer Yes or No]: "
		} else {
			prompt = "\n\n[Verification: Is the solution and final answer above completely correct? Answer Yes or No]: "
		}
	}
	return tok.Encode(prompt)
}

func yesNoMarginProb(logits []float32, yesIDs, noIDs []int32) (margin float64, prob float64, err error) {
	if err := validateFiniteLogits(logits); err != nil {
		return 0, 0, err
	}
	yesVals := make([]float32, 0, len(yesIDs))
	for _, id := range yesIDs {
		if int(id) >= 0 && int(id) < len(logits) {
			yesVals = append(yesVals, logits[id])
		}
	}
	noVals := make([]float32, 0, len(noIDs))
	for _, id := range noIDs {
		if int(id) >= 0 && int(id) < len(logits) {
			noVals = append(noVals, logits[id])
		}
	}
	return yesNoMarginProbFromValues(yesVals, noVals)
}

func yesNoMarginProbFromValues(yesVals, noVals []float32) (margin float64, prob float64, err error) {
	for i, v := range yesVals {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return 0, 0, fmt.Errorf("RecurrentMoE yes logit %d is non-finite", i)
		}
	}
	for i, v := range noVals {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return 0, 0, fmt.Errorf("RecurrentMoE no logit %d is non-finite", i)
		}
	}
	logSumExp := func(vals []float32) float64 {
		m := math.Inf(-1)
		for _, v := range vals {
			if float64(v) > m {
				m = float64(v)
			}
		}
		if math.IsInf(m, -1) {
			return -1e9
		}
		var s float64
		for _, v := range vals {
			s += math.Exp(float64(v) - m)
		}
		return m + math.Log(s)
	}
	logYes := logSumExp(yesVals)
	logNo := logSumExp(noVals)
	margin = logYes - logNo
	if margin > 30 {
		prob = 1.0
	} else if margin < -30 {
		prob = 0.0
	} else {
		prob = 1.0 / (1.0 + math.Exp(-margin))
	}
	return margin, prob, nil
}

func rankTTCCandidates(candidates []RecurrentMoETTCCandidate, verifier RecurrentMoETTCVerifier, hasCustom bool) (int, int) {
	if len(candidates) == 0 {
		return 0, 0
	}
	// Compute mean self-verify margin across verified candidates so relative GenRM scoring
	// stays sharp even when absolute P(Yes) saturates near 0.99+.
	var sumMargin float64
	var verifiedCount int
	for i := range candidates {
		if candidates[i].SelfVerified {
			sumMargin += candidates[i].SelfVerifyMargin
			verifiedCount++
		}
	}
	meanMargin := 0.0
	if verifiedCount > 0 {
		meanMargin = sumMargin / float64(verifiedCount)
	}
	verifyStrength := func(c *RecurrentMoETTCCandidate) float64 {
		if !c.SelfVerified {
			return 0.5
		}
		return 0.5*c.SelfVerifyProb + 0.5*ttcSigmoid((c.SelfVerifyMargin-meanMargin)/1.5)
	}

	// Compute ancestry-aware consensus clusters across non-empty extracted answers:
	// - Exact duplicate candidate outputs do not double-vote.
	// - Correlated descendants sharing a pruned lineage contribute diminishing marginal weight
	//   (0.25 / sqrt(n)) instead of full independent votes, preventing early tree errors from dominating.
	type cluster struct {
		count        int
		weight       float64
		lineageCount map[string]int
		seenText     map[string]bool
	}
	clusters := make(map[string]*cluster, len(candidates))
	for i := range candidates {
		c := &candidates[i]
		ans := c.ExtractedAnswer
		if ans == "" {
			continue
		}
		cl := clusters[ans]
		if cl == nil {
			cl = &cluster{
				lineageCount: make(map[string]int, 4),
				seenText:     make(map[string]bool, 4),
			}
			clusters[ans] = cl
		}
		cl.count++
		normTxt := strings.TrimSpace(c.Text)
		if normTxt != "" && cl.seenText[normTxt] {
			continue
		}
		if normTxt != "" {
			cl.seenText[normTxt] = true
		}
		lineage := c.LineageKey
		if lineage == "" {
			lineage = fmt.Sprintf("i%d", i)
		}
		seenInLineage := cl.lineageCount[lineage]
		cl.lineageCount[lineage] = seenInLineage + 1
		lineageDiscount := 1.0
		if seenInLineage > 0 {
			lineageDiscount = 0.25 / math.Sqrt(float64(seenInLineage+1))
		}
		lpWeight := math.Exp(math.Max(-4.0, math.Min(0.0, c.MeanLogProb)))
		repScale := math.Exp(-c.RepetitionPenalty)
		switch verifier {
		case RecurrentMoETTCVerifyMajoritySelf, RecurrentMoETTCVerifyMajoritySyntax:
			cl.weight += (0.20 + verifyStrength(c)) * repScale * lineageDiscount
		default:
			cl.weight += lpWeight * repScale * lineageDiscount
		}
	}

	passingCount := 0
	for i := range candidates {
		c := &candidates[i]
		if cl := clusters[c.ExtractedAnswer]; cl != nil {
			c.ConsensusCount = cl.count
			c.ConsensusWeight = cl.weight
		}
		vs := verifyStrength(c)
		completeBonus := 0.0
		if c.StopReason != "max_tokens" && c.ExtractedAnswer != "" {
			completeBonus = 0.35
		}
		// Compute base CombinedScore per selected verifier.
		switch verifier {
		case RecurrentMoETTCVerifyLogProb, RecurrentMoETTCVerifySyntax:
			c.CombinedScore = c.MeanLogProb + completeBonus - c.RepetitionPenalty
		case RecurrentMoETTCVerifySelf:
			c.CombinedScore = vs + 0.15*c.MeanLogProb + completeBonus - c.RepetitionPenalty
		case RecurrentMoETTCVerifyMajority:
			if c.ConsensusWeight > 0 {
				c.CombinedScore = c.ConsensusWeight + 0.15*c.MeanLogProb + completeBonus - c.RepetitionPenalty
			} else {
				c.CombinedScore = c.MeanLogProb + completeBonus - c.RepetitionPenalty
			}
		case RecurrentMoETTCVerifyMajoritySelf, RecurrentMoETTCVerifyMajoritySyntax:
			if c.ConsensusWeight > 0 {
				c.CombinedScore = c.ConsensusWeight + 0.50*vs + 0.10*c.MeanLogProb + completeBonus - c.RepetitionPenalty
			} else {
				c.CombinedScore = vs + 0.15*c.MeanLogProb + completeBonus - c.RepetitionPenalty
			}
		case RecurrentMoETTCVerifyExecution, RecurrentMoETTCVerifyCodeT:
			// Execution/CodeT outcomes arrive via CustomScore (per-candidate or
			// batch verifier); the base score carries consensus/logprob so the
			// custom term applied below dominates, with consensus as tie-break.
			if c.ConsensusWeight > 0 {
				c.CombinedScore = c.ConsensusWeight + 0.15*c.MeanLogProb + completeBonus - c.RepetitionPenalty
			} else {
				c.CombinedScore = c.MeanLogProb + completeBonus - c.RepetitionPenalty
			}
		}
		if hasCustom {
			if c.CustomStatus == RecurrentMoETTCVerifyPassed || c.CustomPassed {
				c.CustomStatus = RecurrentMoETTCVerifyPassed
				passingCount++
			}
			c.CombinedScore = c.CustomScore + 0.10*c.CombinedScore
		}
	}

	// Hard eligibility partitioning: if an authoritative custom verifier passed >= 1 candidate,
	// restrict selection STRICTLY to the passing set (never allow an unbounded failing score to win).
	restrictPassing := hasCustom && passingCount > 0
	best := -1
	for i := range candidates {
		if restrictPassing && candidates[i].CustomStatus != RecurrentMoETTCVerifyPassed {
			continue
		}
		if best < 0 || candidates[i].CombinedScore > candidates[best].CombinedScore {
			best = i
		}
	}
	if best < 0 {
		best = 0
	}
	return best, passingCount
}
