package eosruntime

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"go/parser"
	gotoken "go/token"
	"io/fs"
	"math"
	"math/rand"
	"regexp"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode"

	"github.com/odvcencio/gotreesitter"
	"github.com/odvcencio/gotreesitter/grammars"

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
	ActivationSuffix string                  // optional per-branch invocation suffix
}

// RecurrentMoETTCOptions configures parallel Best-of-N and Verifier-Guided Tree Search.
type RecurrentMoETTCOptions struct {
	Mode                  RecurrentMoETTCMode
	Verifier              RecurrentMoETTCVerifier
	StepVerifier          RecurrentMoETTCVerifier // intermediate tree-search scorer; defaults to Verifier
	Samples               int              // N for best_of_n, or beam width for tree_search (2..MaxResidentBatch)
	Survivors             int              // tree_search: top branches kept per prune round (default max(1, Samples/2))
	StepTokens            int              // tree_search: tokens per step before pruning (default 64)
	MaxPruneRounds        int              // tree_search: cap on pruning rounds (0 = auto)
	MaxNewTokens          int
	Temperature           float64 // default 0.7 for non-anchor branches
	TopK                  int     // default 40 when Temperature > 0
	TopP                  float64 // default 0.95 when Temperature > 0
	Seed                  int64
	IncludeGreedyAnchor   bool // keep branch 0 at temperature=0 greedy baseline
	StopTokenIDs          []int32
	StopStrings           []string
	Tokenizer             *HFBPETokenizer
	VerifyPrompt          string // optional custom suffix for in-state self_verify
	StepVerifyPrompt      string // optional custom suffix for intermediate tree-search PRM
	VerifierFunc          RecurrentMoETTCVerifierFunc
	VerifierFuncBatch     RecurrentMoETTCVerifierFuncBatch
	StepVerifierFunc      RecurrentMoETTCVerifierFunc
	BranchAdapters           []RecurrentMoEBranchAdapter // optional per-branch Activated LoRA handles (index matches branch 0..Samples-1)
	ActivationSuffix         string               // default Activated LoRA invocation suffix fed after base prefix clone
	PreserveAdapterQuotas    bool                 // during tree_search pruning, preserve top survivor per active adapter before global fill
	AdaptiveEntropyThreshold float64              // nats threshold for RecurrentMoETTCAdaptive mid-stream D2D fork (default 1.15)
}

// RecurrentMoETTCCandidate describes one explored trajectory and its verification metrics.
type RecurrentMoETTCCandidate struct {
	Index             int     `json:"index"`
	Text              string  `json:"text"`
	Tokens            []int32 `json:"tokens,omitempty"`
	StopReason        string  `json:"stop_reason"`
	GreedyAnchor      bool    `json:"greedy_anchor,omitempty"`
	MeanLogProb       float64 `json:"mean_logprob"`
	CumulativeLogProb float64 `json:"cumulative_logprob"`
	MeanEntropy       float64 `json:"mean_entropy"`
	RepetitionPenalty float64 `json:"repetition_penalty"`
	ExtractedAnswer   string  `json:"extracted_answer,omitempty"`
	ConsensusCount    int     `json:"consensus_count,omitempty"`
	ConsensusWeight   float64 `json:"consensus_weight,omitempty"`
	SelfVerifyProb    float64 `json:"self_verify_prob,omitempty"`
	SelfVerifyMargin  float64 `json:"self_verify_margin,omitempty"`
	SelfVerified      bool    `json:"self_verified,omitempty"`
	CustomScore       float64              `json:"custom_score,omitempty"`
	CustomPassed      bool                 `json:"custom_passed,omitempty"`
	CustomStatus      RecurrentMoETTCVerifyStatus `json:"custom_status,omitempty"`
	CustomDetail      string               `json:"custom_detail,omitempty"`
	CombinedScore     float64              `json:"combined_score"`
	StepScores        []float64            `json:"step_scores,omitempty"`
	PruneRound        int                  `json:"prune_round,omitempty"`
	RootBranchID      int                  `json:"root_branch_id"`
	LineageKey        string               `json:"lineage_key,omitempty"`
	AdapterID         string               `json:"adapter_id,omitempty"`
	AdapterDigest     string               `json:"adapter_digest,omitempty"`
	ActivatedAtPos    int                  `json:"activated_at_pos,omitempty"`
}

// RecurrentMoETTCStats captures wall-clock and zero-waste efficiency metrics.
type RecurrentMoETTCStats struct {
	Mode                   RecurrentMoETTCMode     `json:"mode"`
	Verifier               RecurrentMoETTCVerifier `json:"verifier"`
	Samples                int              `json:"samples"`
	Survivors              int              `json:"survivors,omitempty"`
	StepTokens             int              `json:"step_tokens,omitempty"`
	PromptTokens           int              `json:"prompt_tokens"`
	TotalGeneratedTokens   int              `json:"total_generated_tokens"`
	PrefillsSaved          int              `json:"prefills_saved"`
	D2DClones              int              `json:"d2d_clones"`
	D2DCopyFroms           int              `json:"d2d_copy_froms"`
	PruneRounds            int              `json:"prune_rounds"`
	UsedGPUClone           bool             `json:"used_gpu_clone"`
	PrefillMs              float64          `json:"prefill_ms"`
	ForkMs                 float64          `json:"fork_ms"`
	DecodeMs               float64          `json:"decode_ms"`
	VerifyMs               float64          `json:"verify_ms"`
	TotalMs                float64          `json:"total_ms"`
	AggregateDecodeTokPerS float64          `json:"aggregate_decode_tok_s"`
	AdaptiveEscalated      bool             `json:"adaptive_escalated,omitempty"`
	AdaptiveTriggerStep    int              `json:"adaptive_trigger_step,omitempty"`
	AdaptiveTriggerEntropy float64          `json:"adaptive_trigger_entropy,omitempty"`
	AdaptiveThreshold      float64          `json:"adaptive_threshold,omitempty"`
}

// RecurrentMoETTCResult returns the winning trajectory alongside all candidates and stats.
type RecurrentMoETTCResult struct {
	Winner         RecurrentMoETTCCandidate   `json:"winner"`
	WinnerIndex    int                 `json:"winner_index"`
	WinnerVerified bool                `json:"winner_verified,omitempty"`
	PassingCount   int                 `json:"passing_count,omitempty"`
	Candidates     []RecurrentMoETTCCandidate `json:"candidates"`
	Stats          RecurrentMoETTCStats       `json:"stats"`
}

type ttcBranch struct {
	id           int
	rootID       int
	lineageKey   string
	state        *RecurrentMoETextState
	device       *recurrentMoEDeviceDecode
	rng          *rand.Rand
	greedyAnchor bool
	tokens       []int32
	rawText      strings.Builder
	trimmedText  string
	stopReason   string
	done         bool
	nextToken    int32
	stepInput    []float32
	stepRotary   []float32
	cumLogProb   float64
	cumEntropy   float64
	lpSteps      int
	stepScores   []float64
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
	maxBatch := 1
	if exec != nil {
		maxBatch = exec.MaxResidentBatch()
	}
	if maxBatch < 2 {
		return RecurrentMoETTCResult{}, fmt.Errorf("RecurrentMoE parallel TTC requires a resident batch executor with MaxResidentBatch >= 2 (got %d)", maxBatch)
	}
	samples := opts.Samples
	if samples <= 0 {
		samples = min(8, maxBatch)
	}
	if samples < 2 || samples > maxBatch {
		return RecurrentMoETTCResult{}, fmt.Errorf("RecurrentMoE TTC samples %d must be in [2, %d]", samples, maxBatch)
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
	stepTokens := opts.StepTokens
	if opts.Mode == RecurrentMoETTCTreeSearch {
		if survivors <= 0 {
			survivors = max(1, samples/2)
		}
		if survivors >= samples {
			survivors = max(1, samples-1)
		}
		if stepTokens <= 0 {
			stepTokens = 64
		}
		if stepTokens < 8 {
			stepTokens = 8
		}
	}

	// Build verification suffixes and Yes/No token IDs if self-verification is enabled.
	needFinalSelf := opts.Verifier == RecurrentMoETTCVerifySelf || opts.Verifier == RecurrentMoETTCVerifyMajoritySelf
	needStepSelf := opts.Mode == RecurrentMoETTCTreeSearch && (opts.StepVerifier == RecurrentMoETTCVerifySelf || opts.StepVerifier == RecurrentMoETTCVerifyMajoritySelf)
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

func validateFiniteLogits(logits []float32) error {
	for id, v := range logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return fmt.Errorf("RecurrentMoE vocabulary logit %d is non-finite", id)
		}
	}
	return nil
}

// sampleLogitsWithMetrics samples one token (or argmax for greedy anchor) and computes
// its exact log-probability and distribution entropy in a single thresholded pass.
func sampleLogitsWithMetrics(logits []float32, greedy bool, temperature float64, topK int, topP float64, rng *rand.Rand) (int32, float64, float64) {
	var tok int32
	if greedy || temperature <= 0 {
		tok = sampleLogits(logits, 0, 0, 0, rng)
	} else {
		tok = sampleLogits(logits, temperature, topK, topP, rng)
	}
	maxVal := math.Inf(-1)
	for _, v := range logits {
		if float64(v) > maxVal {
			maxVal = float64(v)
		}
	}
	// Threshold at max-24: exp(-24) = 3.8e-11 -> <1e-5 nat error across 248k vocab at 500x speed!
	var z, weightedDiff float64
	for _, v := range logits {
		d := float64(v) - maxVal
		if d > -24.0 {
			e := math.Exp(d)
			z += e
			weightedDiff += d * e
		}
	}
	logZ := math.Log(z)
	lp := float64(logits[tok]) - maxVal - logZ
	entropy := logZ - weightedDiff/z
	if entropy < 0 {
		entropy = 0
	}
	return tok, lp, entropy
}

// sampleTopKWithMetrics samples directly from GPU-sorted compact Top-K candidates
// while using the exact full-vocabulary logZ and entropy computed on the GPU.
func sampleTopKWithMetrics(topIDs []int32, topLogits []float32, logZ, entropy float32,
	greedy bool, temperature float64, topK int, topP float64, rng *rand.Rand) (int32, float64, float64) {
	n := len(topIDs)
	if n == 0 || len(topLogits) < n {
		return 0, 0, float64(entropy)
	}
	if greedy || temperature <= 0 || n == 1 {
		tok := topIDs[0]
		lp := float64(topLogits[0]) - float64(logZ)
		return tok, lp, float64(entropy)
	}
	if topK > 0 && topK < n {
		n = topK
	}
	maxL := float64(topLogits[0])
	var probs [backend.RecurrentMoEBatchMaxTopK]float64
	var sum float64
	for i := range n {
		p := math.Exp((float64(topLogits[i]) - maxL) / temperature)
		probs[i] = p
		sum += p
	}
	if sum <= 0 || math.IsNaN(sum) || math.IsInf(sum, 0) {
		tok := topIDs[0]
		return tok, float64(topLogits[0]) - float64(logZ), float64(entropy)
	}
	cutoff := n
	if topP > 0 && topP < 1 {
		var cum float64
		for i := range n {
			cum += probs[i] / sum
			if cum >= topP {
				cutoff = i + 1
				break
			}
		}
	}
	var keptSum float64
	for i := range cutoff {
		keptSum += probs[i]
	}
	draw := 0.0
	if rng != nil {
		draw = rng.Float64() * keptSum
	}
	var acc float64
	chosen := cutoff - 1
	for i := range cutoff {
		acc += probs[i]
		if draw < acc {
			chosen = i
			break
		}
	}
	tok := topIDs[chosen]
	lp := float64(topLogits[chosen]) - float64(logZ)
	return tok, lp, float64(entropy)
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

// ttcRepetitionPenalty penalizes degenerate 4-gram/8-gram repetition collapse.
func ttcRepetitionPenalty(tokens []int32) float64 {
	n := len(tokens)
	if n < 16 {
		return 0
	}
	checkNGram := func(k int) float64 {
		if n < 2*k {
			return 0
		}
		window := tokens
		if len(window) > 128 {
			window = window[len(window)-128:]
		}
		seen := make(map[[8]int32]int, len(window))
		total := len(window) - k + 1
		dups := 0
		for i := 0; i < total; i++ {
			var key [8]int32
			copy(key[:k], window[i:i+k])
			if seen[key] > 0 {
				dups++
			}
			seen[key]++
		}
		return float64(dups) / float64(total)
	}
	r4 := checkNGram(4)
	r8 := checkNGram(8)
	pen := 0.0
	if r4 > 0.25 {
		pen += (r4 - 0.25) * 4.0
	}
	if r8 > 0.15 {
		pen += (r8 - 0.15) * 6.0
	}
	if pen > 5.0 {
		pen = 5.0
	}
	return pen
}

var (
	reGSM8KAnswer = regexp.MustCompile(`####\s*([^\n]+)`)
	reFinalAnswer = regexp.MustCompile(`(?i)(?:final\s+answer|the\s+answer|answer)\s*(?:is|:|=)\s*([^\n]+)`)
	reLatexFrac   = regexp.MustCompile(`^\\d?frac\{([^{}]+)\}\{([^{}]+)\}$`)
)

// extractCanonicalAnswer pulls the normalized final answer from math/logic/QA responses,
// ignoring scratchpad text inside <think>...</think>.
func extractCanonicalAnswer(text string) string {
	return extractCanonicalAnswerMode(text, true)
}

func extractCanonicalAnswerMode(text string, allowFallbackLine bool) string {
	s := text
	if idx := strings.LastIndex(s, "</think>"); idx >= 0 {
		s = s[idx+len("</think>"):]
	}
	s = strings.TrimSpace(s)
	if s == "" {
		return ""
	}
	if boxed := extractLastBoxed(s); boxed != "" {
		return normalizeAnswer(boxed)
	}
	if m := reGSM8KAnswer.FindAllStringSubmatch(s, -1); len(m) > 0 {
		return normalizeAnswer(m[len(m)-1][1])
	}
	if !allowFallbackLine {
		return ""
	}
	if m := reFinalAnswer.FindAllStringSubmatch(s, -1); len(m) > 0 {
		return normalizeAnswer(m[len(m)-1][1])
	}
	// Fallback: last concise non-empty line if <= 64 runes (avoids clustering long prose paragraphs).
	lines := strings.Split(s, "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		line := strings.TrimSpace(lines[i])
		if line == "" || strings.HasPrefix(line, "```") {
			continue
		}
		if len([]rune(line)) <= 64 {
			return normalizeAnswer(line)
		}
		break
	}
	return ""
}

func extractLastBoxed(s string) string {
	idx := strings.LastIndex(s, `\boxed{`)
	if idx < 0 {
		return ""
	}
	start := idx + len(`\boxed{`)
	depth := 1
	for i := start; i < len(s); i++ {
		switch s[i] {
		case '{':
			depth++
		case '}':
			depth--
			if depth == 0 {
				return s[start:i]
			}
		}
	}
	return ""
}

func normalizeAnswer(raw string) string {
	s := strings.TrimSpace(raw)
	s = strings.Trim(s, "*`$ \t\r\n")
	s = strings.TrimSuffix(s, ".")
	s = strings.Trim(s, "*`$ \t\r\n")
	// Collapse internal whitespace and lowercase.
	var b strings.Builder
	prevSpace := false
	for _, r := range strings.ToLower(s) {
		if unicode.IsSpace(r) {
			if !prevSpace {
				b.WriteByte(' ')
				prevSpace = true
			}
			continue
		}
		prevSpace = false
		b.WriteRune(r)
	}
	out := strings.TrimSpace(b.String())
	if m := reLatexFrac.FindStringSubmatch(out); len(m) == 3 {
		out = strings.TrimSpace(m[1]) + "/" + strings.TrimSpace(m[2])
	}
	// Remove thousands separators inside pure numbers (e.g., "1,234" -> "1234").
	if isNumericWithCommas(out) {
		out = strings.ReplaceAll(out, ",", "")
	}
	return out
}

func isNumericWithCommas(s string) bool {
	if s == "" {
		return false
	}
	digits := 0
	for i, r := range s {
		switch {
		case r >= '0' && r <= '9':
			digits++
		case r == ',' || r == '.':
		case (r == '-' || r == '+') && i == 0:
		default:
			return false
		}
	}
	return digits > 0
}

func ttcSigmoid(x float64) float64 {
	if x > 30 {
		return 1.0
	}
	if x < -30 {
		return 0.0
	}
	return 1.0 / (1.0 + math.Exp(-x))
}

type syntaxBlock struct {
	lang string
	body string
}

// verifyCandidateSyntax checks fenced code syntax purely.
func verifyCandidateSyntax(text string) (bool, string) {
	s := strings.TrimSpace(text)
	if s == "" {
		return false, "empty candidate"
	}
	if strings.HasPrefix(s, "<think>") && !strings.Contains(s, "</think>") {
		return false, "syntax error: unclosed think block"
	}
	if idx := strings.LastIndex(s, "</think>"); idx >= 0 {
		after := strings.TrimSpace(s[idx+len("</think>"):])
		if after == "" {
			return false, "syntax error: empty after </think>"
		}
		s = after
	}
	blocks := extractSyntaxFences(s)
	if len(blocks) == 0 {
		blocks = []syntaxBlock{{lang: "", body: s}}
	}
	checked := 0
	for _, b := range blocks {
		lang := canonicalSyntaxLang(b.lang)
		if strings.TrimSpace(b.lang) != "" {
			if !isSupportedSyntaxLang(lang) && resolveTreeSitterLanguage(lang, "") == nil && grammars.DetectLanguageByName(lang) == nil {
				continue
			}
		} else {
			lang = detectSyntaxLanguage(b.body)
			if lang == "" {
				return false, "syntax error: undetected language"
			}
		}
		checked++
		if ok, detail := validateSyntaxBlock(lang, b.body); !ok {
			return false, detail
		}
	}
	if checked == 0 {
		return false, "syntax error: no supported code block"
	}
	return true, "syntax ok"
}

func extractSyntaxFences(s string) []syntaxBlock {
	var blocks []syntaxBlock
	rest := s
	for {
		idx := strings.Index(rest, "```")
		if idx < 0 {
			break
		}
		after := rest[idx+3:]
		var header, body string
		if nl := strings.Index(after, "\n"); nl >= 0 {
			header = strings.TrimSpace(after[:nl])
			body = after[nl+1:]
		} else {
			header = strings.TrimSpace(after)
			body = ""
		}
		if fields := strings.Fields(header); len(fields) > 0 {
			header = fields[0]
		} else {
			header = ""
		}
		header = strings.Trim(header, "`")
		if closeIdx := strings.Index(body, "```"); closeIdx >= 0 {
			blocks = append(blocks, syntaxBlock{lang: header, body: body[:closeIdx]})
			rest = body[closeIdx+3:]
			if nl := strings.Index(rest, "\n"); nl >= 0 {
				rest = rest[nl+1:]
			}
		} else {
			blocks = append(blocks, syntaxBlock{lang: header, body: body})
			break
		}
	}
	return blocks
}

func canonicalSyntaxLang(tag string) string {
	t := strings.ToLower(strings.TrimSpace(tag))
	t = strings.Trim(t, "`")
	if fields := strings.Fields(t); len(fields) > 0 {
		t = fields[0]
	}
	switch t {
	case "py", "python3":
		return "python"
	case "golang":
		return "go"
	case "js", "jsx", "mjs", "cjs":
		return "javascript"
	case "ts", "tsx":
		return "typescript"
	case "rs":
		return "rust"
	default:
		return t
	}
}

func isSupportedSyntaxLang(lang string) bool {
	switch lang {
	case "json", "go", "python", "rust", "typescript", "javascript":
		return true
	default:
		return false
	}
}

func detectSyntaxLanguage(body string) string {
	trimmed := strings.TrimSpace(body)
	if trimmed == "" {
		return ""
	}
	if entry := grammars.DetectLanguage(trimmed); entry != nil && strings.TrimSpace(entry.Name) != "" {
		return canonicalSyntaxLang(entry.Name)
	}
	if strings.HasPrefix(trimmed, "{") || strings.HasPrefix(trimmed, "[") {
		if json.Valid([]byte(trimmed)) {
			return "json"
		}
		if strings.Contains(trimmed, `":`) || strings.Contains(trimmed, `",`) {
			return "json"
		}
	}
	match := func(pattern string) bool {
		ok, _ := regexp.MatchString(pattern, trimmed)
		return ok
	}
	if match(`(?m)^\s*package\s+\w+`) || match(`\bfunc\s+(\([^)]*\)\s*)?\w+\s*\(`) {
		return "go"
	}
	if match(`(?m)^\s*(pub\s+)?fn\s+\w+\s*[(<]`) || strings.Contains(trimmed, "fn main") || strings.Contains(trimmed, "let mut ") || strings.Contains(trimmed, "println!") {
		return "rust"
	}
	if strings.Contains(trimmed, "python") && strings.HasPrefix(trimmed, "#!/") {
		return "python"
	}
	pythonPatterns := []string{
		`(?m)^\s*def\s+\w+\s*\(`,
		`(?m)^\s*class\s+\w+\s*[:\(]`,
		`(?m)^\s*import\s+\w+`,
		`(?m)^\s*from\s+[\w\.]+\s+import\s+`,
		`(?m)^\s*@\w+`,
		`(?m)^\s*(if|elif|for|while)\s+.+:\s*(#.*)?$`,
		`(?m)^\s*return\b`,
		`(?m)^\s*raise\b`,
		`(?m)^\s*print\s*\(`,
		`(?m)^\s*[A-Za-z_]\w*(\.[A-Za-z_]\w*)*\s*=\s*[^=]`,
		`(?m)^\s*pass\s*(#.*)?$`,
		`(?m)^\s*try\s*:`,
		`(?m)^\s*with\s+.+:`,
	}
	for _, p := range pythonPatterns {
		if match(p) {
			return "python"
		}
	}
	if match(`:\s*(number|string|boolean|any|unknown|never)\b`) || match(`\b(interface|type|enum)\s+\w+`) || match(`:\s*\w+\[\]\s*([=,\\)])`) {
		return "typescript"
	}
	if match(`(?m)^\s*(const|let|var|function)\s+`) || strings.Contains(trimmed, "console.log") || strings.Contains(trimmed, "=>") {
		return "javascript"
	}
	if strings.ContainsAny(trimmed, "()[]{}<>+-*/%='\"") && !match(`^[A-Za-z_][A-Za-z0-9_]*$`) {
		return "python"
	}
	return ""
}

func validateSyntaxBlock(lang, body string) (bool, string) {
	trimmed := strings.TrimSpace(body)
	if trimmed == "" {
		return false, lang + " syntax error: empty code block"
	}
	switch lang {
	case "json":
		var raw json.RawMessage
		if err := json.Unmarshal([]byte(trimmed), &raw); err != nil {
			return false, fmt.Sprintf("json syntax error: %v", err)
		}
		return true, "syntax ok: json"
	case "go":
		return validateGoSyntax(trimmed)
	}
	if lang == "python" {
		lines := pythonMeaningfulLines(trimmed)
		if len(lines) == 0 {
			return false, "python syntax error: empty code block"
		}
		passOnly := true
		for _, ln := range lines {
			if ln != "pass" {
				passOnly = false
				break
			}
		}
		if passOnly {
			return false, "python syntax error: pass-only stub"
		}
	}
	entry := resolveTreeSitterLanguage(lang, "")
	if entry == nil {
		entry = grammars.DetectLanguageByName(lang)
	}
	if entry == nil {
		entry = grammars.DetectLanguage(lang)
	}
	if entry == nil {
		return false, fmt.Sprintf("%s syntax error: unsupported language", lang)
	}
	tree, glang, err := parseSourceWithEntry(entry, []byte(trimmed))
	if err != nil || tree == nil {
		return false, fmt.Sprintf("%s syntax error: %v", lang, err)
	}
	defer tree.Release()
	root := tree.RootNode()
	if root == nil {
		return false, lang + " syntax error: empty parse tree"
	}
	if root.ChildCount() == 0 {
		return false, lang + " syntax error: empty code block"
	}
	if root.HasError() {
		return false, lang + " syntax error: parse error"
	}
	errs, miss := 0, 0
	gotreesitter.Walk(root, func(node *gotreesitter.Node, _ int) gotreesitter.WalkAction {
		if node == nil {
			return gotreesitter.WalkContinue
		}
		isErr := node.IsError()
		isMiss := node.IsMissing()
		if glang != nil {
			switch node.Type(glang) {
			case "ERROR":
				isErr = true
			case "MISSING":
				isMiss = true
			}
		}
		if isErr {
			errs++
		}
		if isMiss {
			miss++
		}
		return gotreesitter.WalkContinue
	})
	if errs > 0 || miss > 0 {
		return false, fmt.Sprintf("%s syntax error: %d error/missing nodes", lang, errs+miss)
	}
	return true, "syntax ok: " + lang
}

func pythonMeaningfulLines(body string) []string {
	var lines []string
	for _, line := range strings.Split(body, "\n") {
		t := strings.TrimSpace(line)
		if t == "" || strings.HasPrefix(t, "#") {
			continue
		}
		if idx := strings.Index(t, " #"); idx >= 0 {
			t = strings.TrimSpace(t[:idx])
		}
		if t != "" {
			lines = append(lines, t)
		}
	}
	return lines
}

func validateGoSyntax(src string) (bool, string) {
	candidates := []string{src}
	if !strings.HasPrefix(strings.TrimSpace(src), "package ") {
		candidates = append(candidates, "package p\n"+src)
		candidates = append(candidates, "package p\nfunc _ttcCandidate() {\n"+src+"\n}\n")
	}
	var lastErr error
	for _, cand := range candidates {
		_, err := parser.ParseFile(gotoken.NewFileSet(), "candidate.go", cand, parser.AllErrors)
		if err == nil {
			return true, "syntax ok: go"
		}
		lastErr = err
	}
	return false, fmt.Sprintf("go syntax error: %v", lastErr)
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
