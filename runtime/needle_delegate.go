package eosruntime

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/odvcencio/gotreesitter"
	"github.com/odvcencio/gotreesitter/grammars"
)

const (
	defaultDelegateMaxCacheNeedles = 64
	defaultDelegateMaxNeedles      = 2
	defaultDelegateCandidates      = 4
	defaultDelegateMaxNewTokens    = 128
	defaultDelegateASTLookaheadK   = 4
	defaultDelegateVerifyTimeout   = 15
	maxRepoContextBytes            = 2048
	maxRepoFileReadBytes           = 256 * 1024
)

// DelegateEngineConfig configures a DelegateEngine for routed LoRA surgical code editing.
type DelegateEngineConfig struct {
	Model             *DecoderModel
	RecurrentMoEModel        *RecurrentMoETextModel
	RecurrentMoEFingerprints RecurrentMoENeedleFingerprints
	Backend           DelegateBackend
	Tokenizer         *HFBPETokenizer
	Registry          *NeedleIndex
	Embedder          Embedder
	BaseModelPath     string
	MaxCacheNeedles   int
	UseCUDA           bool
}

// DelegateRequest describes a surgical edit or completion request handled by DelegateEngine.
type DelegateRequest struct {
	Task             string   `json:"task"`
	Language         string   `json:"language,omitempty"`
	FilePath         string   `json:"file_path,omitempty"`
	RepoRoot         string   `json:"repo_root,omitempty"`
	RepoCtx          string   `json:"repo_ctx,omitempty"`
	Prefix           string   `json:"prefix,omitempty"`
	Target           string   `json:"target,omitempty"`
	Suffix           string   `json:"suffix,omitempty"`
	PromptFormat     string   `json:"prompt_format,omitempty"` // "", "auto", "fim", or "chatml"
	NeedleIDs        []string `json:"needle_ids,omitempty"`
	MaxNeedles       int      `json:"max_needles,omitempty"`
	MinRouteScore    float64  `json:"min_route_score,omitempty"`
	Candidates       int      `json:"candidates,omitempty"`
	MaxNewTokens     int      `json:"max_new_tokens,omitempty"`
	ASTLookaheadK    int      `json:"ast_lookahead_k,omitempty"`
	VerifyCommand    string   `json:"verify_command,omitempty"`
	VerifyWorkDir    string   `json:"verify_work_dir,omitempty"`
	VerifyTimeoutSec int      `json:"verify_timeout_sec,omitempty"`
	RequireVerify    *bool    `json:"require_verify,omitempty"`
}

// DelegateResponse reports the routed needles, generated patch, AST/verifier status, and diagnostics.
type DelegateResponse struct {
	Status           string          `json:"status"`
	Patch            string          `json:"patch"`
	SelectedNeedles  []RoutedNeedle  `json:"selected_needles,omitempty"`
	CandidateIndex   int             `json:"candidate_index"`
	CandidatesTried  int             `json:"candidates_tried"`
	ASTValid         bool            `json:"ast_valid"`
	VerifierPassed   bool            `json:"verifier_passed"`
	VerifierStatus   string          `json:"verifier_status,omitempty"` // "passed", "failed", or "not_run"
	VerifierOutput   string          `json:"verifier_output,omitempty"`
	WinningAdapterID string          `json:"winning_adapter_id,omitempty"`
	Reason           string          `json:"reason,omitempty"`
	Diagnostics      []ASTDiagnostic `json:"diagnostics,omitempty"`
	LatencyMs        float64         `json:"latency_ms"`
}

// DelegateEngine routes surgical tasks to LoRA needles, decodes candidates with AST lookahead,
// and runs AST + substring + command verification before returning or escalating.
type DelegateEngine struct {
	model           *DecoderModel
	backend         DelegateBackend
	ownsModel       bool
	tokenizer       *HFBPETokenizer
	registry        *NeedleIndex
	embedder        Embedder
	baseModelPath   string
	maxCacheNeedles int
	useCUDA         bool

	mu         sync.Mutex // protects model generation + LoRA attachment
	regMu      sync.RWMutex
	cacheMu    sync.Mutex
	cache      map[string]*NeedlePackage
	cacheOrder []string
}

// NewDelegateEngine initializes a DelegateEngine from an opened DecoderModel, RecurrentMoETextModel, DelegateBackend, or BaseModelPath.
func NewDelegateEngine(cfg DelegateEngineConfig) (*DelegateEngine, error) {
	model := cfg.Model
	tok := cfg.Tokenizer
	ownsModel := false
	backendImpl := cfg.Backend

	maxCache := cfg.MaxCacheNeedles
	if maxCache <= 0 {
		maxCache = defaultDelegateMaxCacheNeedles
	}

	if backendImpl == nil && cfg.RecurrentMoEModel != nil {
		if tok == nil {
			return nil, fmt.Errorf("RecurrentMoE delegate engine requires Tokenizer")
		}
		backendImpl = NewRecurrentMoEDelegateBackend(cfg.RecurrentMoEModel, tok, maxCache, cfg.RecurrentMoEFingerprints)
	}

	if backendImpl == nil && model == nil && strings.TrimSpace(cfg.BaseModelPath) != "" {
		pkg, err := LoadPretrainedLMPackage(cfg.BaseModelPath)
		if err != nil {
			return nil, fmt.Errorf("load base model %q: %w", cfg.BaseModelPath, err)
		}
		model = pkg.Model
		ownsModel = true
		if tok == nil {
			tok = pkg.Tokenizer
		}
	}
	if backendImpl == nil && model == nil {
		return nil, fmt.Errorf("delegate engine requires Model, RecurrentMoEModel, Backend, or BaseModelPath")
	}
	if tok == nil && model != nil {
		tok = model.Tokenizer
	}
	if tok == nil {
		if ownsModel && model != nil {
			model.Close()
		}
		return nil, fmt.Errorf("delegate engine requires Tokenizer")
	}
	if cfg.UseCUDA && model != nil {
		_ = model.TryEnableCUDA()
	}

	reg := cfg.Registry
	if reg == nil {
		reg = &NeedleIndex{Version: int(needleIndexVersion)}
		reg.RebuildLookup()
	}

	return &DelegateEngine{
		model:           model,
		backend:         backendImpl,
		ownsModel:       ownsModel,
		tokenizer:       tok,
		registry:        reg,
		embedder:        cfg.Embedder,
		baseModelPath:   cfg.BaseModelPath,
		maxCacheNeedles: maxCache,
		useCUDA:         cfg.UseCUDA,
		cache:           make(map[string]*NeedlePackage, min(maxCache, 16)),
	}, nil
}

// Close releases engine resources (closing the underlying model if opened from BaseModelPath).
func (e *DelegateEngine) Close() error {
	if e == nil {
		return nil
	}
	e.cacheMu.Lock()
	e.cache = make(map[string]*NeedlePackage)
	e.cacheOrder = nil
	e.cacheMu.Unlock()

	var closeErr error
	if e.backend != nil {
		closeErr = e.backend.Close()
	}
	if e.ownsModel && e.model != nil {
		e.mu.Lock()
		e.model.Close()
		e.mu.Unlock()
	}
	return closeErr
}

// Registry returns the underlying NeedleIndex used for routing.
func (e *DelegateEngine) Registry() *NeedleIndex {
	if e == nil {
		return nil
	}
	e.regMu.RLock()
	defer e.regMu.RUnlock()
	return e.registry
}

// ReloadRegistry atomically replaces the active NeedleIndex used by Route and
// clears cached loaded needles so newly minted adapters take effect immediately.
func (e *DelegateEngine) ReloadRegistry(idx *NeedleIndex) {
	if e == nil || idx == nil {
		return
	}
	e.regMu.Lock()
	e.registry = idx
	e.regMu.Unlock()

	e.cacheMu.Lock()
	e.cache = make(map[string]*NeedlePackage)
	e.cacheOrder = nil
	e.cacheMu.Unlock()
	if e.backend != nil {
		e.backend.ClearAdapterCache()
	}
}

// BaseModelPath returns the configured base model path, if any.
func (e *DelegateEngine) BaseModelPath() string {
	if e == nil {
		return ""
	}
	return e.baseModelPath
}

// Embedder returns the configured routing embedder, if any.
func (e *DelegateEngine) Embedder() Embedder {
	if e == nil {
		return nil
	}
	return e.embedder
}

// Route searches the needle registry for needles matching q.
func (e *DelegateEngine) Route(ctx context.Context, q NeedleRouteQuery) ([]RoutedNeedle, error) {
	if e == nil {
		return nil, fmt.Errorf("nil delegate engine")
	}
	reg := e.Registry()
	if reg == nil {
		return nil, fmt.Errorf("delegate engine has nil registry")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	return reg.Route(ctx, e.embedder, q)
}

// PutCachedNeedle inserts or refreshes a NeedlePackage in the engine's LRU needle cache.
func (e *DelegateEngine) PutCachedNeedle(pkg *NeedlePackage) {
	if e == nil || pkg == nil {
		return
	}
	key := strings.TrimSpace(pkg.Spec.ID)
	if key == "" {
		return
	}
	e.putCachedNeedleKey(key, pkg)
}

func (e *DelegateEngine) putCachedNeedleKey(key string, pkg *NeedlePackage) {
	if e == nil || pkg == nil || key == "" {
		return
	}
	e.cacheMu.Lock()
	defer e.cacheMu.Unlock()
	if e.cache == nil {
		e.cache = make(map[string]*NeedlePackage)
	}
	e.cache[key] = pkg
	e.touchCacheOrderLocked(key)
	for len(e.cacheOrder) > e.maxCacheNeedles {
		evict := e.cacheOrder[0]
		e.cacheOrder = e.cacheOrder[1:]
		delete(e.cache, evict)
	}
}

func (e *DelegateEngine) getCachedNeedleKey(key string) *NeedlePackage {
	if e == nil || key == "" {
		return nil
	}
	e.cacheMu.Lock()
	defer e.cacheMu.Unlock()
	pkg, ok := e.cache[key]
	if !ok {
		return nil
	}
	e.touchCacheOrderLocked(key)
	return pkg
}

func (e *DelegateEngine) touchCacheOrderLocked(key string) {
	for i, k := range e.cacheOrder {
		if k == key {
			copy(e.cacheOrder[i:], e.cacheOrder[i+1:])
			e.cacheOrder[len(e.cacheOrder)-1] = key
			return
		}
	}
	e.cacheOrder = append(e.cacheOrder, key)
}

func (e *DelegateEngine) loadNeedlePackageForEntry(entry NeedleIndexEntry) (*NeedlePackage, error) {
	if entry.Spec.ID != "" {
		if pkg := e.getCachedNeedleKey(entry.Spec.ID); pkg != nil {
			return pkg, nil
		}
	}
	if entry.Path != "" {
		if pkg := e.getCachedNeedleKey(entry.Path); pkg != nil {
			return pkg, nil
		}
		pkg, err := LoadNeedleFile(entry.Path)
		if err != nil {
			return nil, fmt.Errorf("load needle %q (%s): %w", entry.Spec.ID, entry.Path, err)
		}
		cacheKey := entry.Path
		if entry.Spec.ID != "" {
			cacheKey = entry.Spec.ID
		}
		e.putCachedNeedleKey(cacheKey, pkg)
		return pkg, nil
	}
	return nil, nil
}

// NormalizeASTLanguage resolves a language name or filename to its canonical tree-sitter grammar name.
// Returns empty string when no supported grammar is found.
func NormalizeASTLanguage(language, filename string) string {
	entry := resolveTreeSitterLanguage(language, filename)
	if entry == nil {
		return ""
	}
	return entry.Name
}

// Delegate routes LoRA needles for req, decodes up to Candidates surgical completions
// with AST guidance, verifies syntax/substrings/command, and returns verified or escalate.
func (e *DelegateEngine) Delegate(ctx context.Context, req DelegateRequest) (DelegateResponse, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return DelegateResponse{}, err
	}
	if e == nil || (e.model == nil && e.backend == nil) || e.tokenizer == nil {
		return DelegateResponse{}, fmt.Errorf("delegate engine is not initialized")
	}

	start := time.Now()
	finish := func(resp DelegateResponse) DelegateResponse {
		resp.LatencyMs = float64(time.Since(start).Microseconds()) / 1000.0
		return resp
	}

	maxNeedles := req.MaxNeedles
	if maxNeedles <= 0 {
		maxNeedles = defaultDelegateMaxNeedles
	}
	candidates := req.Candidates
	if candidates <= 0 {
		candidates = defaultDelegateCandidates
	}
	maxNewTokens := req.MaxNewTokens
	if maxNewTokens <= 0 {
		maxNewTokens = defaultDelegateMaxNewTokens
	}
	astLookaheadK := req.ASTLookaheadK
	if astLookaheadK <= 0 {
		astLookaheadK = defaultDelegateASTLookaheadK
	}
	verifyTimeoutSec := req.VerifyTimeoutSec
	if verifyTimeoutSec <= 0 {
		verifyTimeoutSec = defaultDelegateVerifyTimeout
	}
	requireVerify := true
	if req.RequireVerify != nil {
		requireVerify = *req.RequireVerify
	}

	astEntry := resolveTreeSitterLanguage(req.Language, req.FilePath)
	lang := strings.TrimSpace(req.Language)
	if lang == "" && astEntry != nil {
		lang = astEntry.Name
	}

	repoCtx := req.RepoCtx
	if repoCtx == "" {
		repoCtx = buildCompactRepoContext(req.RepoRoot, req.FilePath, lang)
	}

	if e.backend != nil {
		// Delegate routing to NeedleIndex (without touching dense DecoderLoRAAdapter conversion);
		// RecurrentMoEDelegateBackend owns per-session GPU adapter leases and runs B=8 Activated LoRA TTC.
		qwenMaxNeedles := req.MaxNeedles
		if qwenMaxNeedles <= 0 {
			qwenMaxNeedles = 3 // Astra's B=8 ensemble: 2 samples each from top 3 compatible Needles
		}
		selected, err := e.selectNeedlesMetadataOnly(ctx, req, lang, repoCtx, qwenMaxNeedles)
		if err != nil {
			return DelegateResponse{}, err
		}
		prompt := formatSurgicalNeedlePrompt(e.tokenizer, req, repoCtx)
		resp, err := e.backend.RunDelegate(ctx, req, prompt, selected, astEntry, verifyTimeoutSec, requireVerify)
		if err != nil {
			return DelegateResponse{}, err
		}
		return finish(resp), nil
	}

	selected, adapters, err := e.selectAndLoadNeedles(ctx, req, lang, repoCtx, maxNeedles)
	if err != nil {
		return DelegateResponse{}, err
	}

	prompt := formatSurgicalNeedlePrompt(e.tokenizer, req, repoCtx)
	promptIDs := e.tokenizer.Encode(prompt)
	if len(promptIDs) == 0 {
		return DelegateResponse{}, fmt.Errorf("encoded surgical prompt produced zero tokens")
	}
	if maxPos := e.model.Config.MaxPositionEmbeddings; maxPos > 0 && len(promptIDs) >= maxPos {
		keep := maxPos - min(maxNewTokens, maxPos/2)
		if keep < 1 {
			keep = 1
		}
		if len(promptIDs) > keep {
			promptIDs = promptIDs[len(promptIDs)-keep:]
		}
	}

	stopIDs, stopStrings := collectDelegateStopControls(e.tokenizer)
	astPrefix := req.Prefix
	astSuffix := req.Suffix
	if astEntry != nil {
		if len(astPrefix) > 8192 {
			astPrefix = sliceSpeculativePrefixWindow(astPrefix, astEntry.Name, 4096)
		}
		if len(astSuffix) > 4096 {
			astSuffix = sliceSpeculativeSuffixWindow(astSuffix, 2048)
		}
	}

	var best *delegateCandidateOutcome

	for i := 0; i < candidates; i++ {
		if err := ctx.Err(); err != nil {
			return DelegateResponse{}, err
		}

		var astDec *ASTGuidedDecoder
		var astHook ASTDecodeHook
		if astEntry != nil {
			var astErr error
			astDec, astErr = NewASTGuidedDecoder(ASTGuidedDecoderConfig{
				Language:          astEntry.Name,
				Filename:          req.FilePath,
				Prefix:            astPrefix,
				Suffix:            astSuffix,
				StopOnValidMiddle: false,
			})
			if astErr == nil {
				astHook = astDec
			}
		}

		opts := GenerateOptions{
			MaxNewTokens:     maxNewTokens,
			StopTokenIDs:     stopIDs,
			StopStrings:      stopStrings,
			Tokenizer:        e.tokenizer,
			ASTHook:          astHook,
			ASTLookaheadTopK: astLookaheadK,
		}
		if i == 0 {
			opts.Temperature = 0
		} else {
			opts.Temperature = 0.25 + 0.1*float64(i)
			opts.Seed = int64(42 + i*97)
			opts.TopK = 32
			opts.TopP = 0.95
		}

		res, genErr := e.generateWithNeedles(adapters, promptIDs, opts)
		if astDec != nil {
			astDec.Close()
		}
		if genErr != nil {
			return DelegateResponse{}, fmt.Errorf("candidate %d generation: %w", i, genErr)
		}

		patch := stripCodeFenceWrapper(res.GeneratedText)
		astValid, astOK, diags, astReason := verifyCandidateAST(astEntry, req.Prefix, patch, req.Suffix, res.ASTDecision)
		substrOK, substrReason := verifyCandidateSubstrings(patch, selected)
		queryOK, queryReason := verifyCandidateTreeSitterQueriesAndScope(astEntry, req.Prefix, req.Target, patch, req.Suffix, selected)

		cmdOK := true
		cmdStatus := "not_run"
		var cmdOut string
		var cmdReason string
		if astOK && substrOK && queryOK {
			cmdStatus, cmdOK, cmdOut, cmdReason = runCandidateShellVerifierStatus(ctx, req, patch, selected, verifyTimeoutSec)
		}

		allPassed := astOK && substrOK && queryOK && cmdOK
		reason := firstNonEmpty(astReason, substrReason, queryReason, cmdReason)

		outcome := delegateCandidateOutcome{
			index:          i,
			patch:          patch,
			astValid:       astValid,
			verifierPassed: allPassed,
			verifierStatus: cmdStatus,
			verifierOutput: cmdOut,
			diagnostics:    diags,
			reason:         reason,
		}

		if allPassed {
			return finish(DelegateResponse{
				Status:          "verified",
				Patch:           outcome.patch,
				SelectedNeedles: selected,
				CandidateIndex:  i,
				CandidatesTried: i + 1,
				ASTValid:        outcome.astValid,
				VerifierPassed:  true,
				VerifierStatus:  outcome.verifierStatus,
				VerifierOutput:  outcome.verifierOutput,
			}), nil
		}

		if best == nil || isBetterCandidateOutcome(outcome, *best) {
			cp := outcome
			best = &cp
		}
	}

	if best == nil {
		return finish(DelegateResponse{
			Status:          "escalate",
			SelectedNeedles: selected,
			CandidatesTried: 0,
			Reason:          "no candidates evaluated",
		}), nil
	}

	status := "escalate"
	if !requireVerify {
		status = "verified"
	}

	return finish(DelegateResponse{
		Status:          status,
		Patch:           best.patch,
		SelectedNeedles: selected,
		CandidateIndex:  best.index,
		CandidatesTried: candidates,
		ASTValid:        best.astValid,
		VerifierPassed:  false,
		VerifierStatus:  best.verifierStatus,
		VerifierOutput:  best.verifierOutput,
		Reason:          best.reason,
		Diagnostics:     best.diagnostics,
	}), nil
}

func (e *DelegateEngine) selectNeedlesMetadataOnly(
	ctx context.Context,
	req DelegateRequest,
	lang string,
	repoCtx string,
	maxNeedles int,
) ([]RoutedNeedle, error) {
	var selected []RoutedNeedle
	if len(req.NeedleIDs) > 0 {
		for _, id := range req.NeedleIDs {
			trimmed := strings.TrimSpace(id)
			if trimmed == "" {
				continue
			}
			entry, found := e.lookupRegistryEntry(trimmed)
			if !found {
				if info, err := os.Stat(trimmed); err == nil && !info.IsDir() {
					entry = NeedleIndexEntry{
						Spec:      NeedleSpec{ID: trimmed},
						Path:      trimmed,
						FileBytes: info.Size(),
					}
					found = true
				}
			}
			if !found {
				return nil, fmt.Errorf("needle %q not found in registry", trimmed)
			}
			selected = append(selected, RoutedNeedle{Entry: entry, Score: 1.0})
		}
		if len(selected) > 0 {
			w := float32(1.0 / float64(len(selected)))
			for i := range selected {
				selected[i].Weight = w
			}
		}
		return selected, nil
	}
	if reg := e.Registry(); reg != nil {
		return reg.Route(ctx, e.embedder, NeedleRouteQuery{
			Task:     req.Task,
			Language: lang,
			RepoCtx:  repoCtx,
			TopK:     maxNeedles,
			MinScore: req.MinRouteScore,
		})
	}
	return nil, nil
}

func (e *DelegateEngine) selectAndLoadNeedles(
	ctx context.Context,
	req DelegateRequest,
	lang string,
	repoCtx string,
	maxNeedles int,
) ([]RoutedNeedle, []DecoderLoRAAdapter, error) {
	var selected []RoutedNeedle

	if len(req.NeedleIDs) > 0 {
		for _, id := range req.NeedleIDs {
			trimmed := strings.TrimSpace(id)
			if trimmed == "" {
				continue
			}
			entry, found := e.lookupRegistryEntry(trimmed)
			if !found {
				if info, err := os.Stat(trimmed); err == nil && !info.IsDir() {
					pkg, loadErr := LoadNeedleFile(trimmed)
					if loadErr != nil {
						return nil, nil, fmt.Errorf("load explicit needle %q: %w", trimmed, loadErr)
					}
					cacheKey := pkg.Spec.ID
					if cacheKey == "" {
						cacheKey = trimmed
					}
					e.putCachedNeedleKey(cacheKey, pkg)
					entry = NeedleIndexEntry{
						Spec:      pkg.Spec,
						Path:      trimmed,
						FileBytes: pkg.FileBytes,
					}
					found = true
				}
			}
			if !found {
				return nil, nil, fmt.Errorf("needle %q not found in registry", trimmed)
			}
			selected = append(selected, RoutedNeedle{
				Entry: entry,
				Score: 1.0,
			})
		}
		if len(selected) > 0 {
			w := float32(1.0 / float64(len(selected)))
			for i := range selected {
				selected[i].Weight = w
			}
		}
	} else if reg := e.Registry(); reg != nil {
		routed, err := reg.Route(ctx, e.embedder, NeedleRouteQuery{
			Task:     req.Task,
			Language: lang,
			RepoCtx:  repoCtx,
			TopK:     maxNeedles,
			MinScore: req.MinRouteScore,
		})
		if err != nil {
			return nil, nil, fmt.Errorf("route needles: %w", err)
		}
		selected = routed
	}

	adapters := make([]DecoderLoRAAdapter, 0, len(selected))
	for _, rn := range selected {
		pkg, err := e.loadNeedlePackageForEntry(rn.Entry)
		if err != nil {
			return nil, nil, err
		}
		if pkg == nil {
			continue
		}
		adapter, err := NeedleToDecoderLoRA(pkg, e.model.Config, rn.Weight)
		if err != nil {
			return nil, nil, fmt.Errorf("adapt needle %q: %w", pkg.Spec.ID, err)
		}
		adapters = append(adapters, adapter)
	}
	return selected, adapters, nil
}

func (e *DelegateEngine) lookupRegistryEntry(idOrPath string) (NeedleIndexEntry, bool) {
	reg := e.Registry()
	if reg == nil {
		return NeedleIndexEntry{}, false
	}
	reg.mu.RLock()
	defer reg.mu.RUnlock()

	if idx, ok := reg.idToIndex[idOrPath]; ok && idx >= 0 && idx < len(reg.Entries) {
		return reg.Entries[idx], true
	}
	for _, entry := range reg.Entries {
		if entry.Spec.ID == idOrPath || entry.Path == idOrPath || (entry.Path != "" && filepath.Base(entry.Path) == idOrPath) {
			return entry, true
		}
	}
	return NeedleIndexEntry{}, false
}

func (e *DelegateEngine) generateWithNeedles(adapters []DecoderLoRAAdapter, promptIDs []int32, opts GenerateOptions) (GenerateResult, error) {
	e.mu.Lock()
	defer e.mu.Unlock()

	if len(adapters) > 0 {
		if err := e.model.SetLoRA(adapters); err != nil {
			return GenerateResult{}, fmt.Errorf("attach needle LoRA: %w", err)
		}
		defer e.model.ClearLoRA()
	} else {
		e.model.ClearLoRA()
	}

	return e.model.Generate(promptIDs, opts)
}

func formatSurgicalNeedlePrompt(tok *HFBPETokenizer, req DelegateRequest, repoCtx string) string {
	return FormatSurgicalPrompt(tok, req.PromptFormat, req.Task, req.Language, repoCtx, req.Prefix, req.Target, req.Suffix)
}

// DetectSurgicalPromptFormat chooses "chatml" when the tokenizer lacks single-token
// FIM markers and provides ChatML boundaries, otherwise returning "fim".
func DetectSurgicalPromptFormat(tok *HFBPETokenizer, requested string) string {
	switch strings.ToLower(strings.TrimSpace(requested)) {
	case "fim":
		return "fim"
	case "chatml", "chat":
		return "chatml"
	}
	if tok != nil {
		_, hasFIM := tok.TokenID("<|fim_middle|>")
		_, hasIMStart := tok.TokenID("<|im_start|>")
		if !hasFIM && hasIMStart {
			return "chatml"
		}
	}
	return "fim"
}

// FormatSurgicalPrompt builds the canonical FIM or ChatML prompt used by both
// Eos Needle training (RunNeedleTraining/RunNeedleFoundryMint) and DelegateEngine.
func FormatSurgicalPrompt(tok *HFBPETokenizer, promptFormat, task, lang, repoCtx, prefix, target, suffix string) string {
	resolved := DetectSurgicalPromptFormat(tok, promptFormat)
	if resolved == "chatml" {
		var b strings.Builder
		b.WriteString("<|im_start|>system\n")
		b.WriteString("You are a surgical code completion engine. Output ONLY the exact code to insert between PREFIX and SUFFIX with no markdown fences or explanation.<|im_end|>\n")
		b.WriteString("<|im_start|>user\n")
		if t := strings.TrimSpace(task); t != "" {
			b.WriteString("Task: ")
			b.WriteString(t)
			b.WriteByte('\n')
		}
		if l := strings.TrimSpace(lang); l != "" {
			b.WriteString("Language: ")
			b.WriteString(l)
			b.WriteByte('\n')
		}
		if ctxTrim := strings.TrimSpace(repoCtx); ctxTrim != "" {
			b.WriteString("Repo Context:\n")
			b.WriteString(ctxTrim)
			b.WriteByte('\n')
		}
		b.WriteString("PREFIX:\n")
		b.WriteString(prefix)
		if target != "" {
			if prefix != "" && !strings.HasSuffix(prefix, "\n") {
				b.WriteByte('\n')
			}
			b.WriteString("// target:\n")
			b.WriteString(target)
		}
		if suffix != "" {
			if !strings.HasSuffix(prefix, "\n") && target == "" {
				b.WriteByte('\n')
			}
			b.WriteString("SUFFIX:\n")
			b.WriteString(suffix)
		}
		b.WriteString("<|im_end|>\n<|im_start|>assistant\n")
		return b.String()
	}

	var b strings.Builder
	if t := strings.TrimSpace(task); t != "" {
		b.WriteString("<|needle_spec|>")
		b.WriteString(t)
		b.WriteByte('\n')
	}
	if ctxTrim := strings.TrimSpace(repoCtx); ctxTrim != "" {
		b.WriteString("<|repo_ctx|>")
		b.WriteString(ctxTrim)
		b.WriteByte('\n')
	}
	b.WriteString("<|fim_prefix|>")
	b.WriteString(prefix)
	if target != "" {
		if prefix != "" && !strings.HasSuffix(prefix, "\n") {
			b.WriteByte('\n')
		}
		b.WriteString("// target:\n")
		b.WriteString(target)
		if !strings.HasSuffix(target, "\n") {
			b.WriteByte('\n')
		}
	}
	b.WriteString("<|fim_suffix|>")
	b.WriteString(suffix)
	b.WriteString("<|fim_middle|>")
	return b.String()
}

func stripCodeFenceWrapper(patch string) string {
	trimmed := strings.TrimSpace(patch)
	if !strings.HasPrefix(trimmed, "```") {
		return patch
	}
	nl := strings.IndexByte(trimmed, '\n')
	if nl < 0 {
		return patch
	}
	rest := trimmed[nl+1:]
	if !strings.HasSuffix(rest, "```") {
		return patch
	}
	inner := strings.TrimSuffix(rest, "```")
	return inner
}

func collectDelegateStopControls(tok *HFBPETokenizer) ([]int32, []string) {
	stopTokens := []string{
		"<|endoftext|>",
		"<|fim_end|>",
		"<|file_separator|>",
		"<|im_end|>",
		"<|eot_id|>",
	}
	stopStrings := []string{
		"<|endoftext|>",
		"<|fim_end|>",
		"<|file_separator|>",
		"<|im_end|>",
		"<|eot_id|>",
		"<|needle_spec|>",
		"<|repo_ctx|>",
		"<|fim_prefix|>",
		"<|fim_suffix|>",
	}
	var ids []int32
	seen := make(map[int32]struct{}, len(stopTokens))
	if tok != nil {
		if eos, ok := tok.EOSTokenID(); ok {
			seen[eos] = struct{}{}
			ids = append(ids, eos)
		}
		for _, s := range stopTokens {
			if id, ok := tok.TokenID(s); ok {
				if _, dup := seen[id]; !dup {
					seen[id] = struct{}{}
					ids = append(ids, id)
				}
			}
		}
	}
	return ids, stopStrings
}

func verifyCandidateAST(
	entry *grammars.LangEntry,
	prefix, patch, suffix string,
	hookDecision *ASTDecodeDecision,
) (astValid bool, astOK bool, diags []ASTDiagnostic, reason string) {
	if strings.TrimSpace(patch) == "" {
		return false, false, nil, "empty completion"
	}
	if entry == nil {
		// No tree-sitter grammar for this language: AST check is not applicable.
		return false, true, nil, ""
	}

	fullSrc := []byte(prefix + patch + suffix)
	parsedOK, parsedDiags, parseErr := checkFullSourceAST(entry, fullSrc)
	if parseErr != nil {
		if hookDecision != nil {
			return hookDecision.SyntaxValid, hookDecision.SyntaxValid, hookDecision.Diagnostics, fmt.Sprintf("ast parse error: %v", parseErr)
		}
		return false, false, []ASTDiagnostic{{Message: fmt.Sprintf("ast parse error: %v", parseErr)}}, fmt.Sprintf("ast parse error: %v", parseErr)
	}
	if !parsedOK {
		return false, false, parsedDiags, fmt.Sprintf("ast syntax validation failed (%d errors)", len(parsedDiags))
	}
	if strings.TrimSpace(patch) == "" && strings.TrimSpace(prefix) == "" {
		return false, false, nil, "empty completion"
	}
	return true, true, nil, ""
}

func checkFullSourceAST(entry *grammars.LangEntry, src []byte) (bool, []ASTDiagnostic, error) {
	if entry == nil || entry.Language == nil {
		return false, nil, fmt.Errorf("nil language entry")
	}
	lang := entry.Language()
	if lang == nil {
		return false, nil, fmt.Errorf("nil tree-sitter language for %q", entry.Name)
	}
	parser := gotreesitter.NewParser(lang)
	var (
		tree *gotreesitter.Tree
		err  error
	)
	if entry.TokenSourceFactory != nil {
		ts := entry.TokenSourceFactory(src, lang)
		tree, err = parser.ParseWithTokenSource(src, ts)
	} else {
		tree, err = parser.Parse(src)
	}
	if err != nil || tree == nil || tree.RootNode() == nil {
		if tree != nil {
			tree.Release()
		}
		if err == nil {
			err = fmt.Errorf("empty parse tree")
		}
		return false, nil, err
	}
	defer tree.Release()

	root := tree.RootNode()
	var diags []ASTDiagnostic
	gotreesitter.Walk(root, func(node *gotreesitter.Node, _ int) gotreesitter.WalkAction {
		if node == nil {
			return gotreesitter.WalkContinue
		}
		if node.IsError() || node.IsMissing() {
			msg := "syntax_error"
			if node.IsMissing() {
				msg = fmt.Sprintf("missing_%s", node.Type(lang))
			}
			sp := node.StartPoint()
			diags = append(diags, ASTDiagnostic{
				Message:   msg,
				StartByte: node.StartByte(),
				EndByte:   node.EndByte(),
				Row:       sp.Row,
				Column:    sp.Column,
			})
		}
		return gotreesitter.WalkContinue
	})

	valid := len(diags) == 0 && !root.HasError()
	if !valid && len(diags) == 0 {
		diags = []ASTDiagnostic{{Message: "syntax_error"}}
	}
	return valid, diags, nil
}

func verifyCandidateSubstrings(patch string, selected []RoutedNeedle) (bool, string) {
	for _, rn := range selected {
		v := rn.Entry.Spec.Verifier
		for _, reqSub := range v.RequiredSubstrings {
			if reqSub == "" {
				continue
			}
			if !strings.Contains(patch, reqSub) {
				return false, fmt.Sprintf("needle %q missing required substring %q", rn.Entry.Spec.ID, reqSub)
			}
		}
		for _, forbSub := range v.ForbiddenSubstrings {
			if forbSub == "" {
				continue
			}
			if strings.Contains(patch, forbSub) {
				return false, fmt.Sprintf("needle %q matched forbidden substring %q", rn.Entry.Spec.ID, forbSub)
			}
		}
	}
	return true, ""
}

func parseSourceWithEntry(entry *grammars.LangEntry, src []byte) (*gotreesitter.Tree, *gotreesitter.Language, error) {
	lang := entry.Language()
	if lang == nil {
		return nil, nil, fmt.Errorf("nil tree-sitter language for %q", entry.Name)
	}
	parser := gotreesitter.NewParser(lang)
	if entry.TokenSourceFactory != nil {
		ts := entry.TokenSourceFactory(src, lang)
		tree, err := parser.ParseWithTokenSource(src, ts)
		return tree, lang, err
	}
	tree, err := parser.Parse(src)
	return tree, lang, err
}

func queryMatchesPatchRegion(tree *gotreesitter.Tree, q *gotreesitter.Query, genStart, genEnd uint32) bool {
	if tree == nil || q == nil {
		return false
	}
	matches := q.Execute(tree)
	for _, m := range matches {
		if len(m.Captures) == 0 {
			return true
		}
		for _, c := range m.Captures {
			if c.Node == nil {
				continue
			}
			sb, eb := c.Node.StartByte(), c.Node.EndByte()
			if (eb > genStart && sb < genEnd) || (sb >= genStart && sb <= genEnd && eb == sb) {
				return true
			}
		}
	}
	return false
}

type astSiblingSpan struct {
	kind string
	text string
}

func countTopLevelNodesAtSpan(root *gotreesitter.Node, spanStart, spanEnd uint32) int {
	if root == nil {
		return 0
	}
	n := root.NamedChildCount()
	cnt := 0
	for i := 0; i < n; i++ {
		ch := root.NamedChild(i)
		if ch == nil {
			continue
		}
		sb, eb := ch.StartByte(), ch.EndByte()
		if spanStart == spanEnd {
			if sb <= spanStart && eb >= spanStart {
				cnt++
			}
		} else if eb > spanStart && sb < spanEnd {
			cnt++
		}
	}
	return cnt
}

func collectOutsideTopLevelSiblings(root *gotreesitter.Node, lang *gotreesitter.Language, src []byte, regionStart, regionEnd uint32) []astSiblingSpan {
	if root == nil {
		return nil
	}
	n := root.NamedChildCount()
	out := make([]astSiblingSpan, 0, n)
	for i := 0; i < n; i++ {
		ch := root.NamedChild(i)
		if ch == nil {
			continue
		}
		sb, eb := ch.StartByte(), ch.EndByte()
		// Keep top-level declarations/statements strictly outside the edited byte region.
		if eb <= regionStart || sb >= regionEnd {
			if int(eb) <= len(src) && sb <= eb {
				out = append(out, astSiblingSpan{
					kind: ch.Type(lang),
					text: string(src[sb:eb]),
				})
			}
		}
	}
	return out
}

func verifyCandidateTreeSitterQueriesAndScope(
	entry *grammars.LangEntry,
	prefix, target, patch, suffix string,
	selected []RoutedNeedle,
) (bool, string) {
	if len(selected) == 0 || entry == nil || entry.Language == nil {
		return true, ""
	}
	needQueries := false
	preserveSiblings := false
	for _, rn := range selected {
		v := rn.Entry.Spec.Verifier
		if len(v.RequiredQueries) > 0 || len(v.ForbiddenQueries) > 0 {
			needQueries = true
		}
		if v.PreserveSiblings {
			preserveSiblings = true
		}
	}
	if !needQueries && !preserveSiblings {
		return true, ""
	}

	fullSrc := []byte(prefix + patch + suffix)
	tree, lang, err := parseSourceWithEntry(entry, fullSrc)
	if err != nil || tree == nil || tree.RootNode() == nil {
		if tree != nil {
			tree.Release()
		}
		return false, fmt.Sprintf("gotreesitter query parse error: %v", err)
	}
	defer tree.Release()

	genStart := uint32(len(prefix))
	genEnd := uint32(len(prefix) + len(patch))

	for _, rn := range selected {
		v := rn.Entry.Spec.Verifier
		for _, qSrc := range v.RequiredQueries {
			qSrc = strings.TrimSpace(qSrc)
			if qSrc == "" {
				continue
			}
			q, qErr := gotreesitter.NewQuery(qSrc, lang)
			if qErr != nil {
				return false, fmt.Sprintf("needle %q invalid required query %q: %v", rn.Entry.Spec.ID, qSrc, qErr)
			}
			if !queryMatchesPatchRegion(tree, q, genStart, genEnd) {
				return false, fmt.Sprintf("needle %q failed required AST query %q", rn.Entry.Spec.ID, qSrc)
			}
		}
		for _, qSrc := range v.ForbiddenQueries {
			qSrc = strings.TrimSpace(qSrc)
			if qSrc == "" {
				continue
			}
			q, qErr := gotreesitter.NewQuery(qSrc, lang)
			if qErr != nil {
				return false, fmt.Sprintf("needle %q invalid forbidden query %q: %v", rn.Entry.Spec.ID, qSrc, qErr)
			}
			if queryMatchesPatchRegion(tree, q, genStart, genEnd) {
				return false, fmt.Sprintf("needle %q matched forbidden AST query %q", rn.Entry.Spec.ID, qSrc)
			}
		}
	}

	if preserveSiblings {
		baseSrc := []byte(prefix + target + suffix)
		baseTree, baseLang, baseErr := parseSourceWithEntry(entry, baseSrc)
		if baseErr == nil && baseTree != nil && baseTree.RootNode() != nil {
			baseEnd := uint32(len(prefix) + len(target))
			wantOverlap := countTopLevelNodesAtSpan(baseTree.RootNode(), genStart, baseEnd)
			gotOverlap := countTopLevelNodesAtSpan(tree.RootNode(), genStart, genEnd)
			wantSibs := collectOutsideTopLevelSiblings(baseTree.RootNode(), baseLang, baseSrc, genStart, baseEnd)
			gotSibs := collectOutsideTopLevelSiblings(tree.RootNode(), lang, fullSrc, genStart, genEnd)
			baseTree.Release()

			if wantOverlap == 1 && gotOverlap != 1 {
				return false, fmt.Sprintf("patch broke enclosing declaration scope (%d top-level nodes overlap patch, want 1)", gotOverlap)
			}
			if len(gotSibs) != len(wantSibs) {
				return false, fmt.Sprintf("patch altered outside top-level declarations (got %d siblings, want %d)", len(gotSibs), len(wantSibs))
			}
			for i := range wantSibs {
				if gotSibs[i] != wantSibs[i] {
					return false, fmt.Sprintf("patch mutated outside %s sibling[%d]", wantSibs[i].kind, i)
				}
			}
		} else if baseTree != nil {
			baseTree.Release()
		}
	}

	return true, ""
}

func materializeCandidateWorkspace(absBaseDir, tmpDir, relPath string, content []byte) (string, error) {
	relClean := filepath.Clean(relPath)
	if relClean == "." || relClean == "" || relClean == ".." || strings.HasPrefix(relClean, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("invalid relative path %q", relPath)
	}
	parts := strings.Split(relClean, string(filepath.Separator))
	srcDir := absBaseDir
	dstDir := tmpDir
	for i, part := range parts {
		if entries, err := os.ReadDir(srcDir); err == nil {
			for _, entry := range entries {
				if entry.Name() == part {
					continue
				}
				_ = os.Symlink(filepath.Join(srcDir, entry.Name()), filepath.Join(dstDir, entry.Name()))
			}
		}
		if i == len(parts)-1 {
			target := filepath.Join(dstDir, part)
			if err := os.WriteFile(target, content, 0o644); err != nil {
				return "", err
			}
			return target, nil
		}
		srcDir = filepath.Join(srcDir, part)
		dstDir = filepath.Join(dstDir, part)
		if err := os.MkdirAll(dstDir, 0o755); err != nil {
			return "", err
		}
	}
	return "", fmt.Errorf("empty relative path %q", relPath)
}

func runCandidateShellVerifier(
	ctx context.Context,
	req DelegateRequest,
	patch string,
	selected []RoutedNeedle,
	defaultTimeoutSec int,
) (passed bool, output string, reason string) {
	_, passed, output, reason = runCandidateShellVerifierStatus(ctx, req, patch, selected, defaultTimeoutSec)
	return passed, output, reason
}

func runCandidateShellVerifierStatus(
	ctx context.Context,
	req DelegateRequest,
	patch string,
	selected []RoutedNeedle,
	defaultTimeoutSec int,
) (status string, passed bool, output string, reason string) {
	cmdStr := strings.TrimSpace(req.VerifyCommand)
	timeoutSec := req.VerifyTimeoutSec
	if cmdStr == "" {
		for _, rn := range selected {
			if c := strings.TrimSpace(rn.Entry.Spec.Verifier.Command); c != "" {
				cmdStr = c
				if timeoutSec <= 0 && rn.Entry.Spec.Verifier.TimeoutSeconds > 0 {
					timeoutSec = rn.Entry.Spec.Verifier.TimeoutSeconds
				}
				break
			}
		}
	}
	if cmdStr == "" {
		return "not_run", true, "", ""
	}
	if timeoutSec <= 0 {
		timeoutSec = defaultTimeoutSec
	}

	tmpDir, err := os.MkdirTemp("", "eos-needle-verify-*")
	if err != nil {
		return "failed", false, "", fmt.Sprintf("create verifier workspace: %v", err)
	}
	defer os.RemoveAll(tmpDir)

	candidateSrc := patch
	if req.Prefix != "" || req.Suffix != "" {
		candidateSrc = req.Prefix + patch + req.Suffix
	}
	candidateBytes := []byte(candidateSrc)
	patchSum := sha256.Sum256([]byte(patch))
	fileSum := sha256.Sum256(candidateBytes)

	baseDir := firstNonEmpty(strings.TrimSpace(req.VerifyWorkDir), strings.TrimSpace(req.RepoRoot))
	fileReq := strings.TrimSpace(req.FilePath)

	var (
		materializedPath string
		fileReplacement  string
		cmdDir           string
	)
	if baseDir != "" {
		absBase, absErr := filepath.Abs(baseDir)
		if absErr != nil {
			return "failed", false, "", fmt.Sprintf("resolve verifier workdir %q: %v", baseDir, absErr)
		}
		cmdDir = absBase
		if fileReq != "" {
			var relPath string
			if filepath.IsAbs(fileReq) {
				rel, relErr := filepath.Rel(absBase, filepath.Clean(fileReq))
				if relErr == nil {
					relPath = rel
				}
			} else {
				relPath = filepath.Clean(fileReq)
			}
			insideBase := relPath != "" && relPath != "." && relPath != ".." && !strings.HasPrefix(relPath, ".."+string(filepath.Separator))
			if insideBase {
				matPath, matErr := materializeCandidateWorkspace(absBase, tmpDir, relPath, candidateBytes)
				if matErr != nil {
					return "failed", false, "", fmt.Sprintf("materialize candidate workspace: %v", matErr)
				}
				materializedPath = matPath
				cmdDir = tmpDir
				if filepath.IsAbs(fileReq) {
					fileReplacement = matPath
				} else {
					fileReplacement = relPath
				}
			} else {
				matPath := filepath.Join(tmpDir, filepath.Base(fileReq))
				if writeErr := os.WriteFile(matPath, candidateBytes, 0o644); writeErr != nil {
					return "failed", false, "", fmt.Sprintf("write candidate file: %v", writeErr)
				}
				materializedPath = matPath
				fileReplacement = matPath
			}
		} else {
			matPath := filepath.Join(tmpDir, "candidate.patch")
			if writeErr := os.WriteFile(matPath, candidateBytes, 0o644); writeErr != nil {
				return "failed", false, "", fmt.Sprintf("write candidate patch: %v", writeErr)
			}
			materializedPath = matPath
		}
	} else if fileReq != "" {
		matPath := filepath.Join(tmpDir, filepath.Base(fileReq))
		if writeErr := os.WriteFile(matPath, candidateBytes, 0o644); writeErr != nil {
			return "failed", false, "", fmt.Sprintf("write candidate file: %v", writeErr)
		}
		materializedPath = matPath
		fileReplacement = matPath
	} else {
		matPath := filepath.Join(tmpDir, "candidate.patch")
		if writeErr := os.WriteFile(matPath, candidateBytes, 0o644); writeErr != nil {
			return "failed", false, "", fmt.Sprintf("write candidate patch: %v", writeErr)
		}
		materializedPath = matPath
	}

	expanded := strings.ReplaceAll(cmdStr, "{file}", fileReplacement)
	cmdCtx, cancel := context.WithTimeout(ctx, time.Duration(timeoutSec)*time.Second)
	defer cancel()

	cmd := exec.CommandContext(cmdCtx, "sh", "-c", expanded)
	if cmdDir != "" {
		cmd.Dir = cmdDir
	}
	cmd.Env = append(os.Environ(),
		"EOS_CANDIDATE_FILE="+materializedPath,
		"EOS_CANDIDATE_PATCH_SHA256="+hex.EncodeToString(patchSum[:]),
		"EOS_CANDIDATE_FILE_SHA256="+hex.EncodeToString(fileSum[:]),
	)
	outBytes, err := cmd.CombinedOutput()
	out := strings.TrimSpace(string(outBytes))
	if err != nil {
		if cmdCtx.Err() == context.DeadlineExceeded {
			return "failed", false, out, fmt.Sprintf("verifier command timed out after %ds", timeoutSec)
		}
		return "failed", false, out, fmt.Sprintf("verifier command failed: %v", err)
	}
	return "passed", true, out, ""
}

type delegateCandidateOutcome struct {
	index          int
	patch          string
	astValid       bool
	verifierPassed bool
	verifierStatus string
	verifierOutput string
	diagnostics    []ASTDiagnostic
	reason         string
}

func isBetterCandidateOutcome(cand, best delegateCandidateOutcome) bool {
	if cand.astValid != best.astValid {
		return cand.astValid
	}
	if len(cand.diagnostics) != len(best.diagnostics) {
		return len(cand.diagnostics) < len(best.diagnostics)
	}
	candNonEmpty := strings.TrimSpace(cand.patch) != ""
	bestNonEmpty := strings.TrimSpace(best.patch) != ""
	if candNonEmpty != bestNonEmpty {
		return candNonEmpty
	}
	return false
}

// buildCompactRepoContext builds a compact <|repo_ctx|> header from RepoRoot and/or FilePath
// using lightweight Go AST / tree-sitter symbol inspection without external index dependencies.
func buildCompactRepoContext(repoRoot, filePath, language string) string {
	repoRoot = strings.TrimSpace(repoRoot)
	filePath = strings.TrimSpace(filePath)
	if repoRoot == "" && filePath == "" {
		return ""
	}

	var b strings.Builder
	resolvedFile := filePath
	if filePath != "" && !filepath.IsAbs(filePath) && repoRoot != "" {
		cand := filepath.Join(repoRoot, filePath)
		if _, err := os.Stat(cand); err == nil {
			resolvedFile = cand
		}
	}

	if resolvedFile != "" {
		displayPath := filePath
		if repoRoot != "" {
			if rel, err := filepath.Rel(repoRoot, resolvedFile); err == nil && !strings.HasPrefix(rel, "..") {
				displayPath = filepath.ToSlash(rel)
			}
		}
		fmt.Fprintf(&b, "// file: %s\n", displayPath)
		if info, err := os.Stat(resolvedFile); err == nil && !info.IsDir() && info.Size() > 0 && info.Size() <= maxRepoFileReadBytes {
			if src, readErr := os.ReadFile(resolvedFile); readErr == nil {
				summary := summarizeFileSymbolsForContext(resolvedFile, language, src)
				if summary != "" {
					b.WriteString(summary)
				}
			}
		}
	}

	if repoRoot != "" && b.Len() < maxRepoContextBytes-128 {
		searchDir := repoRoot
		if resolvedFile != "" {
			dir := filepath.Dir(resolvedFile)
			if info, err := os.Stat(dir); err == nil && info.IsDir() {
				searchDir = dir
			}
		}
		siblings := collectSiblingRepoContext(repoRoot, searchDir, resolvedFile, maxRepoContextBytes-b.Len())
		if siblings != "" {
			b.WriteString(siblings)
		}
	}

	out := strings.TrimSpace(b.String())
	if len(out) > maxRepoContextBytes {
		out = out[:maxRepoContextBytes]
		if nl := strings.LastIndexByte(out, '\n'); nl > 0 {
			out = out[:nl]
		}
	}
	return out
}

func summarizeFileSymbolsForContext(path, language string, src []byte) string {
	entry := resolveTreeSitterLanguage(language, path)
	langName := ""
	if entry != nil {
		langName = entry.Name
	} else if strings.HasSuffix(strings.ToLower(path), ".go") {
		langName = "go"
	}

	if langName == "go" {
		fset := token.NewFileSet()
		file, err := parser.ParseFile(fset, path, src, 0)
		if file != nil && (err == nil || len(file.Decls) > 0) {
			var b strings.Builder
			if file.Name != nil {
				fmt.Fprintf(&b, "// package %s\n", file.Name.Name)
			}
			var sigs []string
			for _, decl := range file.Decls {
				switch d := decl.(type) {
				case *ast.GenDecl:
					if d.Tok != token.TYPE {
						continue
					}
					for _, spec := range d.Specs {
						if ts, ok := spec.(*ast.TypeSpec); ok && ts.Name != nil {
							sigs = append(sigs, "type "+ts.Name.Name)
						}
					}
				case *ast.FuncDecl:
					if d.Name == nil {
						continue
					}
					tf := fset.File(d.Pos())
					if tf != nil && d.Body != nil && d.Body.Lbrace.IsValid() {
						start := tf.Offset(d.Pos())
						end := tf.Offset(d.Body.Lbrace)
						if start >= 0 && end > start && end <= len(src) {
							sig := strings.Join(strings.Fields(string(src[start:end])), " ")
							if sig != "" {
								sigs = append(sigs, sig)
								continue
							}
						}
					}
					sigs = append(sigs, "func "+d.Name.Name)
				}
				if len(sigs) >= 16 {
					break
				}
			}
			for _, sig := range sigs {
				fmt.Fprintf(&b, "// %s\n", sig)
			}
			return b.String()
		}
	}

	// Generic compact signature line scan for non-Go files.
	lines := strings.Split(string(src), "\n")
	var b strings.Builder
	count := 0
	for _, line := range lines {
		tr := strings.TrimSpace(line)
		if tr == "" {
			continue
		}
		if strings.HasPrefix(tr, "def ") ||
			strings.HasPrefix(tr, "async def ") ||
			strings.HasPrefix(tr, "class ") ||
			strings.HasPrefix(tr, "function ") ||
			strings.HasPrefix(tr, "export function ") ||
			strings.HasPrefix(tr, "pub fn ") ||
			strings.HasPrefix(tr, "fn ") ||
			strings.HasPrefix(tr, "struct ") ||
			strings.HasPrefix(tr, "interface ") {
			if len(tr) > 120 {
				tr = tr[:120]
			}
			fmt.Fprintf(&b, "// %s\n", tr)
			count++
			if count >= 12 {
				break
			}
		}
	}
	return b.String()
}

func collectSiblingRepoContext(repoRoot, searchDir, skipAbsFile string, budget int) string {
	if budget <= 64 {
		return ""
	}
	var files []string
	_ = filepath.WalkDir(searchDir, func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return nil
		}
		if d.IsDir() {
			name := d.Name()
			if path != searchDir && (strings.HasPrefix(name, ".") || name == "vendor" || name == "node_modules" || name == "runs" || name == "tmp") {
				return filepath.SkipDir
			}
			return nil
		}
		if !d.Type().IsRegular() || path == skipAbsFile {
			return nil
		}
		if resolveTreeSitterLanguage("", path) == nil {
			return nil
		}
		files = append(files, path)
		if len(files) >= 16 {
			return fs.SkipAll
		}
		return nil
	})
	if len(files) == 0 && searchDir != repoRoot {
		_ = filepath.WalkDir(repoRoot, func(path string, d fs.DirEntry, walkErr error) error {
			if walkErr != nil {
				return nil
			}
			if d.IsDir() {
				name := d.Name()
				if path != repoRoot && (strings.HasPrefix(name, ".") || name == "vendor" || name == "node_modules" || name == "runs" || name == "tmp") {
					return filepath.SkipDir
				}
				return nil
			}
			if !d.Type().IsRegular() || path == skipAbsFile {
				return nil
			}
			if resolveTreeSitterLanguage("", path) == nil {
				return nil
			}
			files = append(files, path)
			if len(files) >= 12 {
				return fs.SkipAll
			}
			return nil
		})
	}
	if len(files) == 0 {
		return ""
	}
	sort.Strings(files)
	var b strings.Builder
	b.WriteString("// repo_files:")
	for _, f := range files {
		rel, err := filepath.Rel(repoRoot, f)
		if err != nil {
			rel = filepath.Base(f)
		}
		entry := " " + filepath.ToSlash(rel)
		if b.Len()+len(entry) > budget {
			break
		}
		b.WriteString(entry)
	}
	b.WriteByte('\n')
	return b.String()
}
