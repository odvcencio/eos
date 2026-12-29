package eosruntime

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"math/rand"
	"regexp"
	"slices"
	"strings"
	"sync"
	"time"

	"m31labs.dev/eos/runtime/backend"
)

// RecurrentMoETTCMode selects the parallel test-time compute strategy.
type RecurrentMoETTCMode string

const (
	// RecurrentMoETTCBestOfN prefills the prompt once, forks N resident GPU sessions
	// via D2D Clone, generates N trajectories in lockstep StepResidentBatch,
	// and selects the winner using the configured verifier.
	RecurrentMoETTCBestOfN RecurrentMoETTCMode = "best_of_n"

	// RecurrentMoETTCTreeSearch runs verifier-guided step-level beam search: every
	// StepTokens it scores active branches (zero-overhead process metrics or
	// non-mutating in-state 35B PRM probes), prunes weak branches, and
	// overwrites their GPU slots in-place via zero-alloc D2D CopyFrom.
	RecurrentMoETTCTreeSearch RecurrentMoETTCMode = "tree_search"

	// RecurrentMoETTCAdaptive starts decoding at full B=1 speed while monitoring
	// exact per-token Shannon entropy from GPU Top-K/logits. If entropy stays
	// below AdaptiveEntropyThreshold, generation finishes at 100% B=1 speed
	// with zero extra compute; the moment entropy spikes, it D2D-clones the
	// hot GPU state mid-stream into Samples branches and finishes in lockstep
	// parallel TTC + verification with zero re-prefill.
	RecurrentMoETTCAdaptive RecurrentMoETTCMode = "adaptive"
)

const DefaultRecurrentMoEAdaptiveEntropyThreshold = 1.15

// RecurrentMoETTCVerifier selects how candidates (and intermediate tree steps) are scored.
type RecurrentMoETTCVerifier string

const (
	// RecurrentMoETTCVerifyMajority uses logprob-weighted self-consistency across extracted answers.
	RecurrentMoETTCVerifyMajority RecurrentMoETTCVerifier = "majority"
	// RecurrentMoETTCVerifySelf uses in-state batched 35B GenRM (log P(Yes) - log P(No)) with zero re-prefill.
	RecurrentMoETTCVerifySelf RecurrentMoETTCVerifier = "self_verify"
	// RecurrentMoETTCVerifyMajoritySelf combines 35B GenRM probabilities with answer consensus voting.
	RecurrentMoETTCVerifyMajoritySelf RecurrentMoETTCVerifier = "majority_verify"
	// RecurrentMoETTCVerifyLogProb uses length-normalized log-probability minus repetition penalty (zero extra GPU work).
	RecurrentMoETTCVerifyLogProb RecurrentMoETTCVerifier = "logprob"
	// RecurrentMoETTCVerifySyntax checks candidate code syntax.
	RecurrentMoETTCVerifySyntax RecurrentMoETTCVerifier = "syntax"
	// RecurrentMoETTCVerifyMajoritySyntax checks syntax plus consensus.
	RecurrentMoETTCVerifyMajoritySyntax RecurrentMoETTCVerifier = "majority_syntax"
	// RecurrentMoETTCVerifyExecution scores candidates with a caller-supplied
	// execution verifier (VerifierFunc / VerifierFuncBatch, e.g. isolated
	// subprocess unit tests via SubprocessExecutionVerifier).
	RecurrentMoETTCVerifyExecution RecurrentMoETTCVerifier = "execution"
	// RecurrentMoETTCVerifyCodeT scores candidates with CodeT behavioral
	// consensus: candidates are clustered by execution behavior and ranked
	// with RankCodeTCandidates-style consensus plus the batch verifier score.
	RecurrentMoETTCVerifyCodeT RecurrentMoETTCVerifier = "codet"
)

// RecurrentMoETTCVerifyStatus distinguishes passed, failed, and not-run execution verification.
type RecurrentMoETTCVerifyStatus string

const (
	RecurrentMoETTCVerifyNotRun RecurrentMoETTCVerifyStatus = "not_run"
	RecurrentMoETTCVerifyPassed RecurrentMoETTCVerifyStatus = "passed"
	RecurrentMoETTCVerifyFailed RecurrentMoETTCVerifyStatus = "failed"
)

// RecurrentMoETTCVerifierFunc scores a candidate (e.g., live unit-test or sandbox execution).
// Returning passed=true enforces strict eligibility partitioning: passing candidates always
// beat failing candidates regardless of score magnitude.
type RecurrentMoETTCVerifierFunc func(ctx context.Context, candidate RecurrentMoETTCCandidate) (score float64, passed bool, detail string, err error)

// RecurrentMoETTCBatchScore is one candidate's score returned by a batch verifier.
type RecurrentMoETTCBatchScore struct {
	Score  float64
	Passed bool
	Detail string
}

// RecurrentMoETTCVerifierFuncBatch scores all candidates in one call, enabling
// batch execution verification and CodeT behavioral-consensus ranking that
// needs the whole candidate set at once. It must return exactly one score per
// candidate, in candidate order.
type RecurrentMoETTCVerifierFuncBatch func(ctx context.Context, candidates []RecurrentMoETTCCandidate) ([]RecurrentMoETTCBatchScore, error)

// RecurrentMoEBranchAdapter assigns an optional resident LoRA adapter and invocation
// suffix to one branch of a heterogeneous Activated LoRA (aLoRA) TTC ensemble.
type RecurrentMoEBranchAdapter struct {
	AdapterID        string
	Digest           string
	Handle           backend.RecurrentMoELoRAHandle // nil selects the base model
	ActivationSuffix string                         // optional per-branch invocation suffix
}

// RecurrentMoETTCOptions configures parallel Best-of-N and Verifier-Guided Tree Search.
type RecurrentMoETTCOptions struct {
	Mode                     RecurrentMoETTCMode
	Verifier                 RecurrentMoETTCVerifier
	StepVerifier             RecurrentMoETTCVerifier // intermediate tree-search scorer; defaults to Verifier
	Samples                  int                     // N for best_of_n, or beam width for tree_search (2..MaxResidentBatch)
	Survivors                int                     // tree_search: top branches kept per prune round (default max(1, Samples/2))
	StepTokens               int                     // tree_search: tokens per step before pruning (default 64)
	MaxPruneRounds           int                     // tree_search: cap on pruning rounds (0 = auto)
	MaxNewTokens             int
	Temperature              float64 // default 0.7 for non-anchor branches
	TopK                     int     // default 40 when Temperature > 0
	TopP                     float64 // default 0.95 when Temperature > 0
	Seed                     int64
	IncludeGreedyAnchor      bool // keep branch 0 at temperature=0 greedy baseline
	StopTokenIDs             []int32
	StopStrings              []string
	Tokenizer                *HFBPETokenizer
	VerifyPrompt             string // optional custom suffix for in-state self_verify
	StepVerifyPrompt         string // optional custom suffix for intermediate tree-search PRM
	VerifierFunc             RecurrentMoETTCVerifierFunc
	VerifierFuncBatch        RecurrentMoETTCVerifierFuncBatch
	StepVerifierFunc         RecurrentMoETTCVerifierFunc
	BranchAdapters           []RecurrentMoEBranchAdapter // optional per-branch Activated LoRA handles (index matches branch 0..Samples-1)
	ActivationSuffix         string                      // default Activated LoRA invocation suffix fed after base prefix clone
	PreserveAdapterQuotas    bool                        // during tree_search pruning, preserve top survivor per active adapter before global fill
	AdaptiveEntropyThreshold float64                     // nats threshold for RecurrentMoETTCAdaptive mid-stream D2D fork (default 1.15)
}

// RecurrentMoETTCCandidate describes one explored trajectory and its verification metrics.
type RecurrentMoETTCCandidate struct {
	Index             int                         `json:"index"`
	Text              string                      `json:"text"`
	Tokens            []int32                     `json:"tokens,omitempty"`
	StopReason        string                      `json:"stop_reason"`
	GreedyAnchor      bool                        `json:"greedy_anchor,omitempty"`
	MeanLogProb       float64                     `json:"mean_logprob"`
	CumulativeLogProb float64                     `json:"cumulative_logprob"`
	MeanEntropy       float64                     `json:"mean_entropy"`
	RepetitionPenalty float64                     `json:"repetition_penalty"`
	ExtractedAnswer   string                      `json:"extracted_answer,omitempty"`
	ConsensusCount    int                         `json:"consensus_count,omitempty"`
	ConsensusWeight   float64                     `json:"consensus_weight,omitempty"`
	SelfVerifyProb    float64                     `json:"self_verify_prob,omitempty"`
	SelfVerifyMargin  float64                     `json:"self_verify_margin,omitempty"`
	SelfVerified      bool                        `json:"self_verified,omitempty"`
	CustomScore       float64                     `json:"custom_score,omitempty"`
	CustomPassed      bool                        `json:"custom_passed,omitempty"`
	CustomStatus      RecurrentMoETTCVerifyStatus `json:"custom_status,omitempty"`
	CustomDetail      string                      `json:"custom_detail,omitempty"`
	CombinedScore     float64                     `json:"combined_score"`
	StepScores        []float64                   `json:"step_scores,omitempty"`
	PruneRound        int                         `json:"prune_round,omitempty"`
	RootBranchID      int                         `json:"root_branch_id"`
	LineageKey        string                      `json:"lineage_key,omitempty"`
	AdapterID         string                      `json:"adapter_id,omitempty"`
	AdapterDigest     string                      `json:"adapter_digest,omitempty"`
	ActivatedAtPos    int                         `json:"activated_at_pos,omitempty"`
}

// RecurrentMoETTCStats captures wall-clock and zero-waste efficiency metrics.
type RecurrentMoETTCStats struct {
	Mode                   RecurrentMoETTCMode     `json:"mode"`
	Verifier               RecurrentMoETTCVerifier `json:"verifier"`
	Samples                int                     `json:"samples"`
	Survivors              int                     `json:"survivors,omitempty"`
	StepTokens             int                     `json:"step_tokens,omitempty"`
	PromptTokens           int                     `json:"prompt_tokens"`
	TotalGeneratedTokens   int                     `json:"total_generated_tokens"`
	PrefillsSaved          int                     `json:"prefills_saved"`
	D2DClones              int                     `json:"d2d_clones"`
	D2DCopyFroms           int                     `json:"d2d_copy_froms"`
	PruneRounds            int                     `json:"prune_rounds"`
	UsedGPUClone           bool                    `json:"used_gpu_clone"`
	PrefillMs              float64                 `json:"prefill_ms"`
	ForkMs                 float64                 `json:"fork_ms"`
	DecodeMs               float64                 `json:"decode_ms"`
	VerifyMs               float64                 `json:"verify_ms"`
	TotalMs                float64                 `json:"total_ms"`
	AggregateDecodeTokPerS float64                 `json:"aggregate_decode_tok_s"`
	AdaptiveEscalated      bool                    `json:"adaptive_escalated,omitempty"`
	AdaptiveTriggerStep    int                     `json:"adaptive_trigger_step,omitempty"`
	AdaptiveTriggerEntropy float64                 `json:"adaptive_trigger_entropy,omitempty"`
	AdaptiveThreshold      float64                 `json:"adaptive_threshold,omitempty"`
}

// RecurrentMoETTCResult returns the winning trajectory alongside all candidates and stats.
type RecurrentMoETTCResult struct {
	Winner         RecurrentMoETTCCandidate   `json:"winner"`
	WinnerIndex    int                        `json:"winner_index"`
	WinnerVerified bool                       `json:"winner_verified,omitempty"`
	PassingCount   int                        `json:"passing_count,omitempty"`
	Candidates     []RecurrentMoETTCCandidate `json:"candidates"`
	Stats          RecurrentMoETTCStats       `json:"stats"`
}

type ttcBranch struct {
	id             int
	rootID         int
	lineageKey     string
	state          *RecurrentMoETextState
	device         *recurrentMoEDeviceDecode
	rng            *rand.Rand
	greedyAnchor   bool
	tokens         []int32
	rawText        strings.Builder
	trimmedText    string
	stopReason     string
	done           bool
	nextToken      int32
	stepInput      []float32
	stepRotary     []float32
	cumLogProb     float64
	cumEntropy     float64
	lpSteps        int
	stepScores     []float64
	selfVerified   bool
	selfProb       float64
	selfMargin     float64
	pruneRound     int
	adapterID      string
	adapterDigest  string
	activatedAtPos int
}

func (b *ttcBranch) close() error {
	if b.device == nil {
		return nil
	}
	dev := b.device
	b.device = nil
	return dev.delta.Close()
}

func (b *ttcBranch) meanLogProb() float64 {
	if b.lpSteps == 0 {
		return 0
	}
	return b.cumLogProb / float64(b.lpSteps)
}

func (b *ttcBranch) meanEntropy() float64 {
	if b.lpSteps == 0 {
		return 0
	}
	return b.cumEntropy / float64(b.lpSteps)
}

func (b *ttcBranch) toCandidate(idx int, tok *HFBPETokenizer) RecurrentMoETTCCandidate {
	text := strings.ToValidUTF8(b.trimmedText, "\uFFFD")
	stopReason := b.stopReason
	if stopReason == "" {
		stopReason = "max_tokens"
	}
	// If the model emitted a special </think> token (which DecodeWithOptions(..., true) strips),
	// extract the canonical answer strictly from the tokens AFTER the last </think> token!
	ansSource := text
	allowFallbackLine := stopReason != "max_tokens"
	if tok != nil && len(b.tokens) > 0 {
		thinkEndID, hasThinkEnd := tok.TokenID("</think>")
		thinkStartID, hasThinkStart := tok.TokenID("<think>")
		foundEnd := false
		if hasThinkEnd {
			for i := len(b.tokens) - 1; i >= 0; i-- {
				if b.tokens[i] == thinkEndID {
					ansSource = strings.ToValidUTF8(tok.DecodeWithOptions(b.tokens[i+1:], true), "\uFFFD")
					foundEnd = true
					break
				}
			}
		}
		if !foundEnd && hasThinkStart && slices.Contains(b.tokens, thinkStartID) {
			// Cut off mid-<think>: only accept explicit \boxed{} / ####, never truncated scratchpad lines.
			allowFallbackLine = false
		}
	}
	return RecurrentMoETTCCandidate{
		Index:             idx,
		Text:              text,
		Tokens:            slices.Clone(b.tokens),
		StopReason:        stopReason,
		GreedyAnchor:      b.greedyAnchor,
		MeanLogProb:       b.meanLogProb(),
		CumulativeLogProb: b.cumLogProb,
		MeanEntropy:       b.meanEntropy(),
		RepetitionPenalty: ttcRepetitionPenalty(b.tokens),
		ExtractedAnswer:   extractCanonicalAnswerMode(ansSource, allowFallbackLine),
		SelfVerified:      b.selfVerified,
		SelfVerifyProb:    b.selfProb,
		SelfVerifyMargin:  b.selfMargin,
		CustomStatus:      RecurrentMoETTCVerifyNotRun,
		StepScores:        slices.Clone(b.stepScores),
		PruneRound:        b.pruneRound,
		RootBranchID:      b.rootID,
		LineageKey:        b.lineageKey,
		AdapterID:         b.adapterID,
		AdapterDigest:     b.adapterDigest,
		ActivatedAtPos:    b.activatedAtPos,
	}
}

func (b *ttcBranch) acceptToken(m *RecurrentMoETextModel, tok int32, lp, ent float64, limit int, opts RecurrentMoETTCOptions) {
	b.tokens = append(b.tokens, tok)
	b.cumLogProb += lp
	b.cumEntropy += ent
	b.lpSteps++
	previous := b.rawText.Len()
	b.rawText.WriteString(opts.Tokenizer.DecodeWithOptions(b.tokens[len(b.tokens)-1:], true))
	var matched bool
	b.trimmedText, matched = trimRecurrentMoEStopString(b.rawText.String(), previous, opts.StopStrings)
	stop := tok == int32(m.cfg.EndToken) || slices.Contains(opts.StopTokenIDs, tok)
	if len(b.tokens) >= limit || stop || matched {
		b.done = true
		b.trimmedText = strings.ToValidUTF8(b.trimmedText, "\uFFFD")
		switch {
		case stop:
			b.stopReason = "eos"
		case matched:
			b.stopReason = "stop_string"
		default:
			b.stopReason = "max_tokens"
		}
	}
	b.nextToken = tok
}

// GenerateTTC executes parallel Best-of-N or Verifier-Guided Tree Search on RecurrentMoE
// using single-prefill GPU D2D session cloning and lockstep batched decode.
// External execution verifiers (opts.VerifierFunc) run asynchronously with deduplication
// OUTSIDE the GPU scheduler lock so compilation/tests never block GPU inference.
func (m *RecurrentMoETextModel) GenerateTTC(ctx context.Context, prompt []int32, opts RecurrentMoETTCOptions) (RecurrentMoETTCResult, error) {
	startedTotal := time.Now()
	if opts.VerifierFunc == nil && (opts.Verifier == RecurrentMoETTCVerifySyntax || opts.Verifier == RecurrentMoETTCVerifyMajoritySyntax) {
		opts.VerifierFunc = func(_ context.Context, cand RecurrentMoETTCCandidate) (float64, bool, string, error) {
			passed, detail := verifyCandidateSyntax(cand.Text)
			score := 0.0
			if passed {
				score = 1.0
			}
			return score, passed, detail, nil
		}
	}
	var res RecurrentMoETTCResult
	var err error
	if m.batch != nil {
		err = m.batch.runExclusiveDrained(ctx, func() error {
			var runErr error
			res, runErr = m.generateTTCGPUPhase(ctx, prompt, opts)
			return runErr
		})
	} else {
		res, err = m.generateTTCGPUPhase(ctx, prompt, opts)
	}
	if err != nil {
		return RecurrentMoETTCResult{}, err
	}

	// Run external verifiers outside GPU exclusion. A batch verifier takes
	// precedence (it can deduplicate / compute CodeT consensus over the whole
	// set); otherwise VerifierFunc runs with exact text deduplication.
	tExt := time.Now()
	hasCustomVerifier := opts.VerifierFunc != nil || opts.VerifierFuncBatch != nil
	if len(res.Candidates) > 0 {
		if opts.VerifierFuncBatch != nil {
			if err := runBatchExternalVerifier(ctx, res.Candidates, opts.VerifierFuncBatch); err != nil {
				return RecurrentMoETTCResult{}, err
			}
		} else if opts.VerifierFunc != nil {
			if err := runDeduplicatedExternalVerifier(ctx, res.Candidates, opts.VerifierFunc); err != nil {
				return RecurrentMoETTCResult{}, err
			}
		}
	}
	verifierMode := opts.Verifier
	if verifierMode == "" {
		verifierMode = RecurrentMoETTCVerifyMajoritySelf
	}
	winnerIdx, passingCount := rankTTCCandidates(res.Candidates, verifierMode, hasCustomVerifier)
	res.WinnerIndex = winnerIdx
	res.Winner = res.Candidates[winnerIdx]
	res.PassingCount = passingCount
	res.WinnerVerified = hasCustomVerifier && res.Winner.CustomStatus == RecurrentMoETTCVerifyPassed
	res.Stats.VerifyMs += float64(time.Since(tExt).Microseconds()) / 1000.0
	res.Stats.TotalMs = float64(time.Since(startedTotal).Microseconds()) / 1000.0
	return res, nil
}

func (m *RecurrentMoETextModel) generateTTCGPUPhase(ctx context.Context, prompt []int32, opts RecurrentMoETTCOptions) (res RecurrentMoETTCResult, runErr error) {
	startedTotal := time.Now()
	if len(prompt) == 0 || opts.Tokenizer == nil {
		return RecurrentMoETTCResult{}, fmt.Errorf("RecurrentMoE TTC requires prompt tokens and tokenizer")
	}
	if opts.Mode == "" {
		opts.Mode = RecurrentMoETTCBestOfN
	}
	if opts.Mode != RecurrentMoETTCBestOfN && opts.Mode != RecurrentMoETTCTreeSearch && opts.Mode != RecurrentMoETTCAdaptive {
		return RecurrentMoETTCResult{}, fmt.Errorf("unsupported RecurrentMoE TTC mode %q", opts.Mode)
	}
	adaptiveThreshold := opts.AdaptiveEntropyThreshold
	if opts.Mode == RecurrentMoETTCAdaptive && adaptiveThreshold <= 0 {
		adaptiveThreshold = DefaultRecurrentMoEAdaptiveEntropyThreshold
	}
	if opts.Verifier == "" {
		opts.Verifier = RecurrentMoETTCVerifyMajoritySelf
	}
	switch opts.Verifier {
	case RecurrentMoETTCVerifyMajority, RecurrentMoETTCVerifySelf, RecurrentMoETTCVerifyMajoritySelf, RecurrentMoETTCVerifyLogProb, RecurrentMoETTCVerifySyntax, RecurrentMoETTCVerifyMajoritySyntax, RecurrentMoETTCVerifyExecution, RecurrentMoETTCVerifyCodeT:
	default:
		return RecurrentMoETTCResult{}, fmt.Errorf("unsupported RecurrentMoE TTC verifier %q", opts.Verifier)
	}
	if opts.StepVerifier == "" {
		if opts.Verifier == RecurrentMoETTCVerifySelf || opts.Verifier == RecurrentMoETTCVerifyMajoritySelf {
			opts.StepVerifier = RecurrentMoETTCVerifySelf
		} else if opts.Verifier == RecurrentMoETTCVerifySyntax || opts.Verifier == RecurrentMoETTCVerifyMajoritySyntax {
			opts.StepVerifier = RecurrentMoETTCVerifyLogProb
		} else {
			opts.StepVerifier = RecurrentMoETTCVerifyLogProb
		}
	}
	limit := opts.MaxNewTokens
	if limit <= 0 {
		limit = 256
	}
	exec := m.batchExecutor()
	maxBatch := m.parallelBatchLimit(exec)
	if maxBatch < 2 {
		return RecurrentMoETTCResult{}, fmt.Errorf("RecurrentMoE parallel TTC requires a resident batch executor with MaxResidentBatch >= 2 (got %d)", maxBatch)
	}
	stepTokens := opts.StepTokens
	if opts.Mode == RecurrentMoETTCTreeSearch {
		if stepTokens <= 0 {
			stepTokens = 64
		}
		stepTokens = max(stepTokens, 8)
	}
	// A pruning pass using self verification needs one extra live KV
	// state to score candidates without mutating the parent branches.
	needStepSelf := opts.Mode == RecurrentMoETTCTreeSearch && (opts.StepVerifier == RecurrentMoETTCVerifySelf || opts.StepVerifier == RecurrentMoETTCVerifyMajoritySelf)
	sampleLimit := maxBatch
	if m.pagedBatchLimit.Load() > 0 && needStepSelf && stepTokens <= limit-8 {
		sampleLimit--
		if sampleLimit < 2 {
			return RecurrentMoETTCResult{}, fmt.Errorf("paged tree self-verification requires a batch limit of at least 3")
		}
	}
	samples := opts.Samples
	if samples <= 0 {
		samples = min(8, sampleLimit)
	}
	if samples < 2 || samples > sampleLimit {
		return RecurrentMoETTCResult{}, fmt.Errorf("RecurrentMoE TTC samples %d must be in [2, %d]", samples, sampleLimit)
	}
	if opts.Temperature <= 0 {
		opts.Temperature = 0.7
	}
	if opts.TopP <= 0 {
		opts.TopP = 0.95
	}
	if opts.TopK <= 0 {
		opts.TopK = 40
	}
	survivors := opts.Survivors
	if opts.Mode == RecurrentMoETTCTreeSearch {
		if survivors <= 0 {
			survivors = max(1, samples/2)
		}
		if survivors >= samples {
			survivors = max(1, samples-1)
		}
	}

	// Build verification suffixes and Yes/No token IDs if self-verification is enabled.
	needFinalSelf := opts.Verifier == RecurrentMoETTCVerifySelf || opts.Verifier == RecurrentMoETTCVerifyMajoritySelf
	promptText := opts.Tokenizer.DecodeWithOptions(prompt, true)
	isChat := strings.Contains(promptText, "<|im_start|>")
	var finalVerifyToks, stepVerifyToks []int32
	var yesIDs, noIDs []int32
	if needFinalSelf || needStepSelf {
		yesIDs, noIDs = ttcYesNoTokenIDs(opts.Tokenizer)
		if len(yesIDs) == 0 || len(noIDs) == 0 {
			return RecurrentMoETTCResult{}, fmt.Errorf("tokenizer does not expose single-token Yes/No IDs for self_verify")
		}
		if needFinalSelf {
			finalVerifyToks = ttcBuildVerifySuffix(opts.Tokenizer, opts.VerifyPrompt, isChat, false)
		}
		if needStepSelf {
			stepVerifyToks = ttcBuildVerifySuffix(opts.Tokenizer, opts.StepVerifyPrompt, isChat, true)
		}
	}

	hasAnyAdapter := false
	for i := 0; i < samples && i < len(opts.BranchAdapters); i++ {
		if opts.BranchAdapters[i].Handle != nil {
			hasAnyAdapter = true
			break
		}
	}
	var activationSeqs [][]int32
	maxActLen := 0
	if hasAnyAdapter {
		activationSeqs = make([][]int32, samples)
		for i := range samples {
			var suffixStr string
			if i < len(opts.BranchAdapters) && opts.BranchAdapters[i].ActivationSuffix != "" {
				suffixStr = opts.BranchAdapters[i].ActivationSuffix
			} else {
				suffixStr = opts.ActivationSuffix
			}
			var toks []int32
			if suffixStr != "" {
				toks = opts.Tokenizer.Encode(suffixStr)
			}
			if len(toks) == 0 {
				toks = opts.Tokenizer.Encode("\n")
			}
			if len(toks) == 0 {
				toks = opts.Tokenizer.Encode(" ")
			}
			if len(toks) == 0 {
				toks = []int32{prompt[len(prompt)-1]}
			}
			activationSeqs[i] = toks
			if len(toks) > maxActLen {
				maxActLen = len(toks)
			}
		}
	}

	extraKV := max(len(finalVerifyToks), len(stepVerifyToks)) + maxActLen + 4
	capacity := len(prompt) + limit + extraKV
	if capacity > m.cfg.MaxPositions {
		return RecurrentMoETTCResult{}, fmt.Errorf("RecurrentMoE TTC prompt (%d) + max_tokens (%d) + verify (%d) exceeds max context %d",
			len(prompt), limit, extraKV, m.cfg.MaxPositions)
	}

	// 1. Single zero-waste prompt prefill into session 0.
	tPrefill := time.Now()
	state0, logits0, device0, err := m.prepareResidentPrompt(ctx, prompt, capacity, false)
	if err != nil {
		if device0 != nil {
			_ = device0.delta.Close()
		}
		return RecurrentMoETTCResult{}, fmt.Errorf("RecurrentMoE TTC prompt prefill: %w", err)
	}
	if logits0 == nil || device0 == nil {
		if device0 != nil {
			_ = device0.delta.Close()
		}
		return RecurrentMoETTCResult{}, fmt.Errorf("RecurrentMoE TTC prompt exceeds resident attention KV budget")
	}
	prefillMs := float64(time.Since(tPrefill).Microseconds()) / 1000.0

	// Ensure every allocated GPU session is closed cleanly on exit.
	branches := make([]*ttcBranch, 0, samples)
	var probes []*ttcBranch
	defer func() {
		for _, p := range probes {
			if cerr := p.close(); cerr != nil {
				runErr = errors.Join(runErr, cerr)
			}
		}
		for _, b := range branches {
			if cerr := b.close(); cerr != nil {
				runErr = errors.Join(runErr, cerr)
			}
		}
	}()

	makeBranch := func(id int, st *RecurrentMoETextState, dev *recurrentMoEDeviceDecode) *ttcBranch {
		b := &ttcBranch{
			id:             id,
			rootID:         id,
			lineageKey:     fmt.Sprintf("b%d", id),
			state:          st,
			device:         dev,
			rng:            rand.New(rand.NewSource(opts.Seed + int64(id)*7919 + 1)),
			greedyAnchor:   opts.IncludeGreedyAnchor && id == 0,
			tokens:         make([]int32, 0, limit),
			stepInput:      make([]float32, m.cfg.HiddenSize),
			activatedAtPos: -1,
		}
		if dev.rotary != nil {
			b.stepRotary = make([]float32, 2*len(dev.rotary.invFrequency))
		}
		return b
	}

	branches = append(branches, makeBranch(0, state0, device0))

	// 2. Fork N-1 sibling sessions via GPU D2D Clone (deferred in RecurrentMoETTCAdaptive until entropy spikes!).
	tFork := time.Now()
	cloneable, canClone := device0.delta.(backend.RecurrentMoECloneableSession)
	d2dClones := 0
	prefillsSaved := 0
	adaptiveEscalated := false
	adaptiveTriggerStep := 0
	adaptiveTriggerEntropy := 0.0
	deferFork := opts.Mode == RecurrentMoETTCAdaptive && !hasAnyAdapter

	forkSiblingsFrom := func(src *ttcBranch) error {
		srcClone, ok := src.device.delta.(backend.RecurrentMoECloneableSession)
		for i := 1; i < samples; i++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			if ok {
				clonedDelta, cloneErr := srcClone.Clone()
				if cloneErr != nil {
					return fmt.Errorf("RecurrentMoE TTC GPU clone branch %d: %w", i, cloneErr)
				}
				dev := cloneRecurrentMoEDeviceWrapper(src.device, clonedDelta)
				b := makeBranch(i, src.state.clonePromptState(), dev)
				if len(src.tokens) > 0 {
					b.copyMetadataFrom(src, opts.Seed+int64(i)*7919+1, 0, fmt.Sprintf("b%d", i))
					b.rootID = i
				}
				branches = append(branches, b)
				d2dClones++
			} else {
				stI, _, devI, prepErr := m.prepareResidentPrompt(ctx, prompt, capacity, false)
				if prepErr != nil {
					if devI != nil {
						_ = devI.delta.Close()
					}
					return fmt.Errorf("RecurrentMoE TTC fallback prefill branch %d: %w", i, prepErr)
				}
				branches = append(branches, makeBranch(i, stI, devI))
			}
		}
		if ok {
			prefillsSaved = samples - 1
		}
		return nil
	}

	if !deferFork {
		if opts.Mode == RecurrentMoETTCAdaptive {
			adaptiveEscalated = true
		}
		if err := forkSiblingsFrom(branches[0]); err != nil {
			return RecurrentMoETTCResult{}, err
		}
	}
	forkMs := float64(time.Since(tFork).Microseconds()) / 1000.0
	_ = cloneable

	compactReadout := false
	if cr, ok := exec.(backend.RecurrentMoECompactReadoutExecutor); ok && cr.SupportsCompactReadout() {
		compactReadout = true
	}
	useCompactTopK := compactReadout && opts.TopK > 0 && opts.TopK <= backend.RecurrentMoEBatchMaxTopK

	if hasAnyAdapter {
		// Activated LoRA (aLoRA) sequence:
		// 1. Common prefix was prefilled with adapters OFF and cloned to all branches.
		// 2. Bind each branch's adapter at the recorded invocation boundary pos = len(prompt).
		// 3. Feed invocation suffix with branch adapters ON (SkipReadout on non-final tokens).
		// 4. Sample each branch's first token from its own branch-specific logits!
		for i, b := range branches {
			if i >= len(opts.BranchAdapters) || opts.BranchAdapters[i].Handle == nil {
				continue
			}
			ba := opts.BranchAdapters[i]
			asess, ok := b.device.delta.(backend.RecurrentMoEAdapterSession)
			if !ok {
				return RecurrentMoETTCResult{}, fmt.Errorf("RecurrentMoE TTC branch %d backend does not support Activated LoRA sessions", i)
			}
			if err := asess.ActivateAdapter(ba.Handle, len(prompt)); err != nil {
				return RecurrentMoETTCResult{}, fmt.Errorf("RecurrentMoE TTC activate adapter %q on branch %d: %w", ba.AdapterID, i, err)
			}
			ident := asess.AdapterIdentity()
			b.adapterID = ident.AdapterID
			if b.adapterID == "" {
				b.adapterID = ba.AdapterID
			}
			b.adapterDigest = ident.Digest
			if b.adapterDigest == "" {
				b.adapterDigest = ba.Digest
			}
			b.activatedAtPos = ident.ActivatedAtPos
		}

		cursors := make([]int, len(branches))
		for step := 0; step < maxActLen; step++ {
			if err := ctx.Err(); err != nil {
				return RecurrentMoETTCResult{}, err
			}
			var stepBranches []*ttcBranch
			var stepIdx []int
			needAnyReadout := false
			for i, b := range branches {
				if cursors[i] >= len(activationSeqs[i]) {
					continue
				}
				b.nextToken = activationSeqs[i][cursors[i]]
				stepBranches = append(stepBranches, b)
				stepIdx = append(stepIdx, i)
				if cursors[i] == len(activationSeqs[i])-1 {
					needAnyReadout = true
				}
			}
			if len(stepBranches) == 0 {
				break
			}
			items, err := m.gatherTTCInputs(stepBranches, false)
			if err != nil {
				return RecurrentMoETTCResult{}, fmt.Errorf("RecurrentMoE TTC aLoRA gather inputs: %w", err)
			}
			if !needAnyReadout && compactReadout {
				for j := range items {
					items[j].SkipReadout = true
				}
			} else {
				for j, origIdx := range stepIdx {
					if cursors[origIdx] == len(activationSeqs[origIdx])-1 {
						if useCompactTopK {
							items[j].TopK = opts.TopK
						} else {
							items[j].NeedLogits = true
						}
					}
				}
			}
			results, err := exec.StepResidentBatch(items)
			if err != nil {
				return RecurrentMoETTCResult{}, fmt.Errorf("RecurrentMoE TTC aLoRA activation step: %w", err)
			}
			for j, origIdx := range stepIdx {
				b := branches[origIdx]
				m.advanceRoutedTextState(b.state, b.device, []int32{b.nextToken})
				b.state.position++
				if cursors[origIdx] == len(activationSeqs[origIdx])-1 {
					var tok int32
					var lp, ent float64
					if items[j].TopK > 0 {
						r := results[j]
						if len(r.TopKIDs) == 0 || len(r.TopKLogits) != len(r.TopKIDs) {
							return RecurrentMoETTCResult{}, fmt.Errorf("RecurrentMoE TTC aLoRA slot %d missing Top-K output", j)
						}
						tok, lp, ent = sampleTopKWithMetrics(r.TopKIDs, r.TopKLogits, r.LogZ, r.Entropy, b.greedyAnchor, opts.Temperature, opts.TopK, opts.TopP, b.rng)
					} else {
						if lerr := validateFiniteLogits(results[j].Logits); lerr != nil {
							return RecurrentMoETTCResult{}, lerr
						}
						tok, lp, ent = sampleLogitsWithMetrics(results[j].Logits, b.greedyAnchor, opts.Temperature, opts.TopK, opts.TopP, b.rng)
					}
					b.acceptToken(m, tok, lp, ent, limit, opts)
				}
				cursors[origIdx]++
			}
		}
	} else {
		// Pure-base fast path: sample first token directly from shared prompt logits0 (zero extra GPU work!).
		if err := validateFiniteLogits(logits0); err != nil {
			return RecurrentMoETTCResult{}, err
		}
		if deferFork {
			b0 := branches[0]
			tok0, lp0, ent0 := sampleLogitsWithMetrics(logits0, b0.greedyAnchor, opts.Temperature, opts.TopK, opts.TopP, b0.rng)
			if ent0 >= adaptiveThreshold {
				tEsc := time.Now()
				adaptiveEscalated = true
				adaptiveTriggerStep = 0
				adaptiveTriggerEntropy = ent0
				if err := forkSiblingsFrom(b0); err != nil {
					return RecurrentMoETTCResult{}, err
				}
				forkMs += float64(time.Since(tEsc).Microseconds()) / 1000.0
				b0.acceptToken(m, tok0, lp0, ent0, limit, opts)
				for _, b := range branches[1:] {
					tok, lp, ent := sampleLogitsWithMetrics(logits0, b.greedyAnchor, opts.Temperature, opts.TopK, opts.TopP, b.rng)
					b.acceptToken(m, tok, lp, ent, limit, opts)
				}
			} else {
				b0.acceptToken(m, tok0, lp0, ent0, limit, opts)
			}
		} else {
			for _, b := range branches {
				tok, lp, ent := sampleLogitsWithMetrics(logits0, b.greedyAnchor, opts.Temperature, opts.TopK, opts.TopP, b.rng)
				b.acceptToken(m, tok, lp, ent, limit, opts)
			}
		}
	}

	// 3. Lockstep batched decode (with optional step-level tree-search pruning!).
	var (
		decodeNanos   int64
		verifyNanos   int64
		totalGenToks  = len(branches)
		d2dCopyFroms  = 0
		pruneRounds   = 0
		archived      []RecurrentMoETTCCandidate
		stepsInRound  = 1
		maxPruneRound = opts.MaxPruneRounds
	)
	if opts.Mode == RecurrentMoETTCTreeSearch && maxPruneRound <= 0 {
		maxPruneRound = max(1, (limit/stepTokens)-1)
		if maxPruneRound > 8 {
			maxPruneRound = 8
		}
	}

	// Helper to ensure reusable probe slots for non-mutating intermediate 35B PRM.
	ensureProbes := func(want int) error {
		if !canClone || len(probes) >= want {
			return nil
		}
		srcClone, ok := branches[0].device.delta.(backend.RecurrentMoECloneableSession)
		if !ok {
			return nil
		}
		for len(probes) < want {
			clonedDelta, cerr := srcClone.Clone()
			if cerr != nil {
				if len(probes) > 0 && isCUDAOutOfMemoryError(cerr) {
					return nil
				}
				return cerr
			}
			dev := cloneRecurrentMoEDeviceWrapper(branches[0].device, clonedDelta)
			probes = append(probes, makeBranch(1000+len(probes), branches[0].state.clonePromptState(), dev))
			d2dClones++
		}
		return nil
	}

	for {
		if err := ctx.Err(); err != nil {
			return RecurrentMoETTCResult{}, err
		}
		active := make([]*ttcBranch, 0, len(branches))
		for _, b := range branches {
			if !b.done {
				active = append(active, b)
			}
		}
		if len(active) == 0 {
			break
		}

		// Check whether a Track 2 tree-search pruning checkpoint is due.
		if opts.Mode == RecurrentMoETTCTreeSearch && canClone && pruneRounds < maxPruneRound && stepsInRound >= stepTokens {
			// Only prune if at least one active branch still has meaningful tokens left to generate.
			minRem := limit
			for _, b := range active {
				if rem := limit - len(b.tokens); rem < minRem {
					minRem = rem
				}
			}
			if minRem >= 8 {
				tVer := time.Now()
				pruneRounds++

				// If any branches already finished, score and archive them before recycling their slots.
				finishedNow := make([]*ttcBranch, 0, len(branches))
				for _, b := range branches {
					if b.done {
						finishedNow = append(finishedNow, b)
					}
				}
				if len(finishedNow) > 0 {
					if needFinalSelf {
						if err := m.runInStateSelfVerify(ctx, exec, finishedNow, finalVerifyToks, yesIDs, noIDs, isChat, opts.Tokenizer); err != nil {
							return RecurrentMoETTCResult{}, fmt.Errorf("RecurrentMoE TTC archive self_verify: %w", err)
						}
					}
					for _, b := range finishedNow {
						archived = append(archived, b.toCandidate(len(archived), opts.Tokenizer))
					}
				}

				// Score all active branches for pruning.
				scores := make([]float64, len(active))
				if needStepSelf && len(active) > 1 {
					// Allocate reusable probe slots (prefer free headroom up to maxBatch-samples, at least 1).
					wantProbes := min(len(active), max(1, maxBatch-samples))
					if err := ensureProbes(wantProbes); err != nil {
						return RecurrentMoETTCResult{}, fmt.Errorf("RecurrentMoE TTC allocate PRM probe slots: %w", err)
					}
					if len(probes) > 0 {
						pProbs, pMargins, err := m.scoreActiveWithPRMProbes(ctx, exec, active, probes, stepVerifyToks, yesIDs, noIDs, isChat, opts.Tokenizer, &d2dCopyFroms)
						if err != nil {
							return RecurrentMoETTCResult{}, fmt.Errorf("RecurrentMoE TTC intermediate PRM: %w", err)
						}
						var meanM float64
						for _, mg := range pMargins {
							meanM += mg
						}
						meanM /= float64(len(pMargins))
						for i, b := range active {
							rep := ttcRepetitionPenalty(b.tokens)
							rel := 0.5*pProbs[i] + 0.5*ttcSigmoid((pMargins[i]-meanM)/1.5)
							scores[i] = rel + 0.15*b.meanLogProb() - rep
						}
					}
				} else {
					for i, b := range active {
						scores[i] = b.meanLogProb() - 0.10*b.meanEntropy() - ttcRepetitionPenalty(b.tokens)
					}
				}
				if opts.StepVerifierFunc != nil {
					for i, b := range active {
						cand := b.toCandidate(i, opts.Tokenizer)
						sc, passed, _, verr := opts.StepVerifierFunc(ctx, cand)
						if verr != nil {
							return RecurrentMoETTCResult{}, fmt.Errorf("RecurrentMoE TTC step verifier: %w", verr)
						}
						if passed {
							sc += 2.0
						}
						scores[i] = sc
					}
				}
				for i, b := range active {
					b.stepScores = append(b.stepScores, scores[i])
				}

				// Pick top `keep` surviving active branches.
				order := make([]int, len(active))
				for i := range order {
					order[i] = i
				}
				slices.SortStableFunc(order, func(i, j int) int {
					if scores[i] > scores[j] {
						return -1
					}
					if scores[i] < scores[j] {
						return 1
					}
					return i - j
				})
				keep := min(survivors, len(active))
				survivorSet := make(map[*ttcBranch]bool, keep+1)
				survivorList := make([]*ttcBranch, 0, keep)
				// Protect the active greedy anchor from being overwritten during pruning,
				// while reserving survivor slots for top-scoring diverse branches to fork children.
				var protectedAnchor *ttcBranch
				for _, b := range active {
					if b.greedyAnchor {
						protectedAnchor = b
						survivorSet[b] = true
						break
					}
				}
				// When preserving per-adapter survivor quotas in heterogeneous Needle ensembles,
				// select the top-scoring branch per distinct adapter first so global pruning
				// cannot wipe out specialist diversity before it pays off.
				if opts.PreserveAdapterQuotas {
					seenAdapter := make(map[string]bool, keep)
					for _, idx := range order {
						if len(survivorList) >= keep {
							break
						}
						b := active[idx]
						key := b.adapterDigest
						if key == "" {
							key = b.adapterID
						}
						if seenAdapter[key] {
							continue
						}
						seenAdapter[key] = true
						survivorList = append(survivorList, b)
						survivorSet[b] = true
					}
				}
				for _, idx := range order {
					if len(survivorList) >= keep {
						break
					}
					b := active[idx]
					if slices.Contains(survivorList, b) {
						continue
					}
					survivorList = append(survivorList, b)
					survivorSet[b] = true
				}
				_ = protectedAnchor

				// Tag each surviving parent that spawns children with a shared pruning lineage key
				// so correlated descendants do not get double-counted in consensus voting.
				spawned := make(map[*ttcBranch]string, len(survivorList))
				childIdx := 0
				for slotIdx, b := range branches {
					if survivorSet[b] {
						continue
					}
					parent := survivorList[childIdx%len(survivorList)]
					childIdx++
					lineage, ok := spawned[parent]
					if !ok {
						lineage = fmt.Sprintf("r%d_p%d", pruneRounds, parent.id)
						spawned[parent] = lineage
						parent.lineageKey = lineage
					}
					dstClone, ok := b.device.delta.(backend.RecurrentMoECloneableSession)
					if !ok {
						return RecurrentMoETTCResult{}, fmt.Errorf("branch %d does not support CopyFrom", slotIdx)
					}
					if err := dstClone.CopyFrom(parent.device.delta); err != nil {
						return RecurrentMoETTCResult{}, fmt.Errorf("RecurrentMoE TTC beam CopyFrom slot %d <- %d: %w", slotIdx, parent.id, err)
					}
					d2dCopyFroms++
					b.copyMetadataFrom(parent, opts.Seed+int64(pruneRounds)*10007+int64(slotIdx)*313+17, pruneRounds, lineage)
				}
				verifyNanos += time.Since(tVer).Nanoseconds()
				stepsInRound = 0
				// Recompute active slice now that recycled slots are active again!
				active = active[:0]
				for _, b := range branches {
					if !b.done {
						active = append(active, b)
					}
				}
			}
		}

		// Step all active branches in one lockstep CUDA-graphed pass!
		tStep := time.Now()
		items, err := m.gatherTTCInputs(active, !useCompactTopK)
		if err != nil {
			return RecurrentMoETTCResult{}, fmt.Errorf("RecurrentMoE TTC gather batch inputs: %w", err)
		}
		if useCompactTopK {
			for i := range items {
				items[i].TopK = opts.TopK
			}
		}
		results, err := exec.StepResidentBatch(items)
		if err != nil {
			return RecurrentMoETTCResult{}, fmt.Errorf("RecurrentMoE TTC StepResidentBatch: %w", err)
		}

		type sampledToken struct {
			tok int32
			lp  float64
			ent float64
			err error
		}
		sampled := make([]sampledToken, len(active))
		if useCompactTopK {
			for i, b := range active {
				r := results[i]
				if len(r.TopKIDs) == 0 || len(r.TopKLogits) != len(r.TopKIDs) {
					return RecurrentMoETTCResult{}, fmt.Errorf("RecurrentMoE TTC slot %d missing GPU Top-K output", i)
				}
				tok, lp, ent := sampleTopKWithMetrics(r.TopKIDs, r.TopKLogits, r.LogZ, r.Entropy, b.greedyAnchor, opts.Temperature, opts.TopK, opts.TopP, b.rng)
				sampled[i] = sampledToken{tok: tok, lp: lp, ent: ent}
			}
		} else {
			var wg sync.WaitGroup
			for i, b := range active {
				wg.Go(func() {
					logits := results[i].Logits
					if lerr := validateFiniteLogits(logits); lerr != nil {
						sampled[i].err = lerr
						return
					}
					tok, lp, ent := sampleLogitsWithMetrics(logits, b.greedyAnchor, opts.Temperature, opts.TopK, opts.TopP, b.rng)
					sampled[i] = sampledToken{tok: tok, lp: lp, ent: ent}
				})
			}
			wg.Wait()
		}
		for i, b := range active {
			if sampled[i].err != nil {
				return RecurrentMoETTCResult{}, sampled[i].err
			}
			m.advanceRoutedTextState(b.state, b.device, []int32{b.nextToken})
			b.state.position++
		}
		if opts.Mode == RecurrentMoETTCAdaptive && !adaptiveEscalated && len(active) == 1 && canClone &&
			sampled[0].ent >= adaptiveThreshold && len(active[0].tokens)+1 < limit {
			// Mid-stream entropy spike: D2D-clone hot GPU state right at this branching decision!
			tEsc := time.Now()
			b0 := active[0]
			adaptiveEscalated = true
			adaptiveTriggerStep = len(b0.tokens)
			adaptiveTriggerEntropy = sampled[0].ent
			if err := forkSiblingsFrom(b0); err != nil {
				return RecurrentMoETTCResult{}, err
			}
			forkMs += float64(time.Since(tEsc).Microseconds()) / 1000.0
			b0.acceptToken(m, sampled[0].tok, sampled[0].lp, sampled[0].ent, limit, opts)
			for _, sib := range branches[1:] {
				var tok int32
				var lp, ent float64
				if useCompactTopK {
					r := results[0]
					tok, lp, ent = sampleTopKWithMetrics(r.TopKIDs, r.TopKLogits, r.LogZ, r.Entropy, sib.greedyAnchor, opts.Temperature, opts.TopK, opts.TopP, sib.rng)
				} else {
					tok, lp, ent = sampleLogitsWithMetrics(results[0].Logits, sib.greedyAnchor, opts.Temperature, opts.TopK, opts.TopP, sib.rng)
				}
				sib.acceptToken(m, tok, lp, ent, limit, opts)
			}
			totalGenToks += len(branches)
		} else {
			for i, b := range active {
				b.acceptToken(m, sampled[i].tok, sampled[i].lp, sampled[i].ent, limit, opts)
			}
			totalGenToks += len(active)
		}
		stepsInRound++
		decodeNanos += time.Since(tStep).Nanoseconds()
	}

	// 4. Final GPU-side In-State Self-Verification across all completed branches.
	// External VerifierFunc and final ranking run in GenerateTTC AFTER releasing GPU exclusion!
	tVerify := time.Now()
	if needFinalSelf && len(branches) > 1 {
		if err := m.runInStateSelfVerify(ctx, exec, branches, finalVerifyToks, yesIDs, noIDs, isChat, opts.Tokenizer); err != nil {
			return RecurrentMoETTCResult{}, fmt.Errorf("RecurrentMoE TTC final self_verify: %w", err)
		}
	}

	candidates := make([]RecurrentMoETTCCandidate, 0, len(archived)+len(branches))
	candidates = append(candidates, archived...)
	for _, b := range branches {
		candidates = append(candidates, b.toCandidate(len(candidates), opts.Tokenizer))
	}
	for i := range candidates {
		candidates[i].Index = i
	}
	verifyNanos += time.Since(tVerify).Nanoseconds()

	decodeMs := float64(decodeNanos) / 1e6
	verifyMs := float64(verifyNanos) / 1e6
	totalMs := float64(time.Since(startedTotal).Microseconds()) / 1000.0
	aggTokPerS := 0.0
	if decodeMs > 0 {
		aggTokPerS = float64(totalGenToks) / (decodeMs / 1000.0)
	}

	return RecurrentMoETTCResult{
		Candidates: candidates,
		Stats: RecurrentMoETTCStats{
			Mode:                   opts.Mode,
			Verifier:               opts.Verifier,
			Samples:                len(branches),
			Survivors:              survivors,
			StepTokens:             stepTokens,
			PromptTokens:           len(prompt),
			TotalGeneratedTokens:   totalGenToks,
			PrefillsSaved:          prefillsSaved,
			D2DClones:              d2dClones,
			D2DCopyFroms:           d2dCopyFroms,
			PruneRounds:            pruneRounds,
			UsedGPUClone:           canClone,
			PrefillMs:              prefillMs,
			ForkMs:                 forkMs,
			DecodeMs:               decodeMs,
			VerifyMs:               verifyMs,
			TotalMs:                totalMs,
			AggregateDecodeTokPerS: aggTokPerS,
			AdaptiveEscalated:      adaptiveEscalated,
			AdaptiveTriggerStep:    adaptiveTriggerStep,
			AdaptiveTriggerEntropy: adaptiveTriggerEntropy,
			AdaptiveThreshold:      adaptiveThreshold,
		},
	}, nil
}

func (b *ttcBranch) copyMetadataFrom(parent *ttcBranch, newSeed int64, round int, lineage string) {
	b.rootID = parent.rootID
	b.lineageKey = lineage
	b.state = parent.state.clonePromptState()
	b.rng = rand.New(rand.NewSource(newSeed))
	b.greedyAnchor = false
	b.tokens = append(b.tokens[:0], parent.tokens...)
	b.rawText.Reset()
	b.rawText.WriteString(parent.rawText.String())
	b.trimmedText = parent.trimmedText
	b.stopReason = ""
	b.done = false
	b.nextToken = parent.nextToken
	b.cumLogProb = parent.cumLogProb
	b.cumEntropy = parent.cumEntropy
	b.lpSteps = parent.lpSteps
	b.stepScores = slices.Clone(parent.stepScores)
	b.selfVerified = false
	b.selfProb = 0
	b.selfMargin = 0
	b.pruneRound = round
	b.adapterID = parent.adapterID
	b.adapterDigest = parent.adapterDigest
	b.activatedAtPos = parent.activatedAtPos
}

func cloneRecurrentMoEDeviceWrapper(src *recurrentMoEDeviceDecode, delta backend.DeltaNetDecodeSession) *recurrentMoEDeviceDecode {
	dst := &recurrentMoEDeviceDecode{
		delta:     delta,
		rotary:    src.rotary,
		pleLayers: src.pleLayers,
	}
	dst.linear, _ = delta.(backend.DeltaNetLayerDecodeSession)
	dst.indexed, _ = delta.(backend.IndexedAttentionDecodeSession)
	dst.routed, _ = delta.(backend.RecurrentMoERoutedDecodeSession)
	if src.greedyReadout != nil {
		dst.greedyReadout, _ = delta.(backend.RecurrentMoEGreedyReadoutSession)
	}
	if len(src.pleInputs) > 0 {
		dst.pleInputs = make([][]float32, len(src.pleInputs))
		for i, buf := range src.pleInputs {
			dst.pleInputs[i] = make([]float32, len(buf))
		}
	}
	return dst
}

func (m *RecurrentMoETextModel) gatherTTCInputs(active []*ttcBranch, needLogits bool) ([]backend.RecurrentMoEBatchStepItem, error) {
	hidden := m.cfg.HiddenSize
	batch := len(active)

	if m.prefetchPLE != nil {
		var rows []RecurrentMoETensorRow
		for _, b := range active {
			for _, layer := range b.device.pleLayers {
				p := m.layers[layer].ple
				for _, row := range p.rows(int(b.nextToken), b.state.layers[layer].ple.tokens) {
					rows = append(rows, p.embeddingRow(row))
				}
			}
		}
		if len(rows) > 0 {
			if err := m.prefetchPLE(rows); err != nil {
				return nil, fmt.Errorf("prefetch RecurrentMoE TTC n-gram rows: %w", err)
			}
		}
	}

	gatheredViaBatch := false
	if m.preparedPLEBatch != nil {
		type targetSlot struct {
			dst   []float32
			width int
		}
		embedTensor := m.embedTensorName()
		seen := make(map[RecurrentMoETensorRow]int, batch*20)
		uniqueReqs := make([]RecurrentMoETensorRow, 0, batch*20)
		targets := make([][]targetSlot, 0, batch*20)
		addReq := func(row RecurrentMoETensorRow, dst []float32, width int) {
			if idx, ok := seen[row]; ok {
				targets[idx] = append(targets[idx], targetSlot{dst: dst, width: width})
				return
			}
			seen[row] = len(uniqueReqs)
			uniqueReqs = append(uniqueReqs, row)
			targets = append(targets, []targetSlot{{dst: dst, width: width}})
		}
		for _, b := range active {
			addReq(RecurrentMoETensorRow{Tensor: embedTensor, Index: int64(b.nextToken)}, b.stepInput, hidden)
			for i, layer := range b.device.pleLayers {
				p := m.layers[layer].ple
				rows := p.rows(int(b.nextToken), b.state.layers[layer].ple.tokens)
				headWidth := p.embedWidth / len(rows)
				buf := b.device.pleInputs[i]
				for h, rowID := range rows {
					addReq(p.embeddingRow(rowID), buf[h*headWidth:(h+1)*headWidth], headWidth)
				}
			}
		}
		fetched, err := m.preparedPLEBatch(uniqueReqs)
		if err == nil {
			for idx, data := range fetched {
				slots := targets[idx]
				width := slots[0].width
				if !slices.Equal(data.Shape, []int64{int64(width)}) {
					return nil, fmt.Errorf("RecurrentMoE tensor %q shape %v, want [%d]", uniqueReqs[idx].Tensor, data.Shape, width)
				}
				if err := decodeSafeTensorFloat32Into(slots[0].dst, data); err != nil {
					return nil, err
				}
				for _, dup := range slots[1:] {
					copy(dup.dst, slots[0].dst)
				}
			}
			gatheredViaBatch = true
		} else if !errors.Is(err, fs.ErrNotExist) {
			return nil, err
		}
	}

	if !gatheredViaBatch {
		errs := make([]error, batch)
		var wg sync.WaitGroup
		for idx, b := range active {
			wg.Go(func() {
				row := int64(b.nextToken)
				if err := recurrentMoETensorInto(b.stepInput, m.read, m.embedTensorName(), &row, int64(hidden)); err != nil {
					errs[idx] = err
					return
				}
				for i, layer := range b.device.pleLayers {
					p := m.layers[layer].ple
					prev := b.state.layers[layer].ple.tokens
					if m.preparedPLERead != nil {
						err := p.readEmbeddingsParallel(m.preparedPLERead, b.device.pleInputs[i], int(b.nextToken), prev)
						if err == nil {
							continue
						}
						if !errors.Is(err, fs.ErrNotExist) {
							errs[idx] = fmt.Errorf("RecurrentMoE layer %d PLE: %w", layer, err)
							return
						}
					}
					if err := p.readEmbeddingsParallel(p.read, b.device.pleInputs[i], int(b.nextToken), prev); err != nil {
						errs[idx] = fmt.Errorf("RecurrentMoE layer %d PLE: %w", layer, err)
						return
					}
				}
			})
		}
		wg.Wait()
		for _, err := range errs {
			if err != nil {
				return nil, err
			}
		}
	}

	items := make([]backend.RecurrentMoEBatchStepItem, batch)
	for i, b := range active {
		if b.device.rotary != nil {
			sine, cosine := b.device.rotary.rotary(b.state.position)
			copy(b.stepRotary, sine)
			copy(b.stepRotary[len(sine):], cosine)
		}
		items[i] = backend.RecurrentMoEBatchStepItem{
			Session:    b.device.delta,
			Input:      b.stepInput,
			Rotary:     b.stepRotary,
			Embeddings: b.device.pleInputs,
			NeedLogits: needLogits,
		}
	}
	return items, nil
}

var (
	reGSM8KAnswer = regexp.MustCompile(`####\s*([^\n]+)`)
	reFinalAnswer = regexp.MustCompile(`(?i)(?:final\s+answer|the\s+answer|answer)\s*(?:is|:|=)\s*([^\n]+)`)
	reLatexFrac   = regexp.MustCompile(`^\\d?frac\{([^{}]+)\}\{([^{}]+)\}$`)
)
