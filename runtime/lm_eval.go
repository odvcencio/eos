package eosruntime

import (
	"fmt"
	"math"
	"strings"
	"time"
)

// EvalLMOptions configures native LM evaluation across perplexity, TurboQuant KV parity,
// CPU vs CUDA generation throughput, and gotreesitter AST-valid FIM completion rate.
type EvalLMOptions struct {
	ModelPath      string
	Package        *PretrainedLMPackage
	CorpusPath     string
	Samples        []EvalLMSample
	MaxSamples     int
	MaxSeqLen      int
	MaxGenTokens   int
	Language       string
	ASTLookaheadK  int
	TurboQuantBits int
	HostOnly       bool
}

// EvalLMSample holds one evaluation prompt/document (supporting raw text and ast-fim fields).
type EvalLMSample struct {
	Text      string `json:"text,omitempty"`
	Language  string `json:"language,omitempty"`
	RepoCtx   string `json:"repo_ctx,omitempty"`
	FIMPrefix string `json:"fim_prefix,omitempty"`
	FIMSuffix string `json:"fim_suffix,omitempty"`
	FIMMiddle string `json:"fim_middle,omitempty"`
}

// EvalLMReport summarizes LM evaluation metrics across accuracy, KV compression, speed, and AST validity.
type EvalLMReport struct {
	Status                string  `json:"status"`
	ModelPath             string  `json:"model_path,omitempty"`
	ModelName             string  `json:"model_name,omitempty"`
	Backend               string  `json:"backend"`
	SamplesEvaluated      int     `json:"samples_evaluated"`
	TokensEvaluated       int     `json:"tokens_evaluated"`
	MeanCrossEntropy      float64 `json:"mean_cross_entropy"`
	Perplexity            float64 `json:"perplexity"`
	TurboQuantBits        int     `json:"turboquant_bits"`
	DenseVsTQCosine       float64 `json:"dense_vs_tq_cosine"`
	DenseVsTQAgreement    float64 `json:"dense_vs_tq_agreement"`
	CPUTokensPerSec       float64 `json:"cpu_tokens_per_sec"`
	CUDATokensPerSec      float64 `json:"cuda_tokens_per_sec,omitempty"`
	FIMEvaluated          int     `json:"fim_evaluated"`
	ASTValidRateBaseline  float64 `json:"ast_valid_rate_baseline"`
	ASTValidRateLookahead float64 `json:"ast_valid_rate_lookahead,omitempty"`
	ASTLookaheadK         int     `json:"ast_lookahead_k,omitempty"`
	ElapsedSeconds        float64 `json:"elapsed_seconds"`
}

// EvalLM evaluates a sealed .mll causal/Looped LM package on held-out text or ast-fim JSONL samples.
func EvalLM(opts EvalLMOptions) (EvalLMReport, error) {
	started := time.Now()
	if opts.Package == nil && strings.TrimSpace(opts.ModelPath) == "" {
		return EvalLMReport{}, fmt.Errorf("ModelPath or Package is required")
	}
	if opts.MaxSamples <= 0 {
		opts.MaxSamples = 32
	}
	if opts.MaxGenTokens <= 0 {
		opts.MaxGenTokens = 24
	}
	if opts.TurboQuantBits != 4 && opts.TurboQuantBits != 8 {
		opts.TurboQuantBits = 4
	}

	pkg := opts.Package
	ownsPkg := false
	if pkg == nil {
		var err error
		pkg, err = LoadPretrainedLMPackage(opts.ModelPath)
		if err != nil {
			return EvalLMReport{}, err
		}
		ownsPkg = true
	}
	if ownsPkg && pkg.Model != nil {
		defer pkg.Model.Close()
	}
	if pkg.Model == nil || pkg.Tokenizer == nil {
		return EvalLMReport{}, fmt.Errorf("PretrainedLMPackage missing model or tokenizer")
	}

	if !opts.HostOnly {
		pkg.Model.TryEnableCUDA()
	}
	backendName := pkg.Model.BackendName()

	samples, err := loadEvalSamples(opts)
	if err != nil {
		return EvalLMReport{}, err
	}
	if len(samples) > opts.MaxSamples {
		samples = samples[:opts.MaxSamples]
	}

	maxSeq := pkg.Config.MaxPositionEmbeddings
	if opts.MaxSeqLen > 0 && opts.MaxSeqLen < maxSeq {
		maxSeq = opts.MaxSeqLen
	} else if opts.MaxSeqLen <= 0 && maxSeq > 512 {
		maxSeq = 512
	}
	if maxSeq < 2 {
		maxSeq = 2
	}

	var totalNLL float64
	totalTokens := 0
	samplesEvaluated := 0

	var tqCosSum float64
	tqAgreeCount := 0
	tqSamples := 0
	var benchPrompt []int32

	for _, s := range samples {
		text := s.Text
		if text == "" && (s.FIMPrefix != "" || s.FIMMiddle != "" || s.FIMSuffix != "") {
			text = formatFIMFullText(s)
		}
		if strings.TrimSpace(text) == "" {
			continue
		}
		ids := pkg.Tokenizer.Encode(text)
		if len(ids) > maxSeq {
			ids = ids[:maxSeq]
		}
		if len(ids) < 2 {
			continue
		}
		if benchPrompt == nil {
			pLen := min(len(ids), 32)
			benchPrompt = append([]int32(nil), ids[:pLen]...)
		}

		cache, err := pkg.Model.NewKVCache(KVCacheModeDense, 0, len(ids))
		if err != nil {
			return EvalLMReport{}, fmt.Errorf("NewKVCache dense: %w", err)
		}
		tqPrefixLen := min(len(ids)-1, 128)
		var denseAtTQ []float32
		for t := 0; t < len(ids)-1; t++ {
			logits, err := pkg.Model.DecodeStep(ids[t], cache)
			if err != nil {
				cache.Close()
				return EvalLMReport{}, fmt.Errorf("DecodeStep(pos=%d): %w", t, err)
			}
			totalNLL += crossEntropyNLL(logits, ids[t+1])
			totalTokens++
			if t == tqPrefixLen-1 {
				denseAtTQ = logits
			}
		}
		cache.Close()
		samplesEvaluated++

		// Compare dense vs TurboQuant KV cache on the bounded prefix [0..tqPrefixLen).
		if tqSamples < 8 && len(denseAtTQ) > 0 && tqPrefixLen > 0 {
			tqCache, err := pkg.Model.NewKVCache(KVCacheModeTurboQuant, opts.TurboQuantBits, tqPrefixLen+1)
			if err != nil {
				return EvalLMReport{}, fmt.Errorf("NewKVCache turboquant: %w", err)
			}
			tqLogits, err := pkg.Model.Prefill(ids[:tqPrefixLen], tqCache)
			tqCache.Close()
			if err != nil {
				return EvalLMReport{}, fmt.Errorf("Prefill turboquant: %w", err)
			}
			tqCosSum += lmEvalCosineSimilarityF32(denseAtTQ, tqLogits)
			if argmaxF32(denseAtTQ) == argmaxF32(tqLogits) {
				tqAgreeCount++
			}
			tqSamples++
		}
	}

	if totalTokens == 0 {
		return EvalLMReport{}, fmt.Errorf("no samples with >= 2 tokens available for evaluation")
	}

	meanCE := totalNLL / float64(totalTokens)
	ppl := math.Exp(math.Min(meanCE, 50.0))
	var tqCosMean, tqAgreeRate float64
	if tqSamples > 0 {
		tqCosMean = tqCosSum / float64(tqSamples)
		tqAgreeRate = float64(tqAgreeCount) / float64(tqSamples)
	}

	// Benchmark CPU and (if enabled) CUDA generation throughput.
	cpuTPS, err := measureGenerateTokPerSec(pkg, benchPrompt, opts.MaxGenTokens, false)
	if err != nil {
		return EvalLMReport{}, fmt.Errorf("cpu throughput benchmark: %w", err)
	}
	var cudaTPS float64
	if !opts.HostOnly && backendName == "cuda" {
		cudaTPS, err = measureGenerateTokPerSec(pkg, benchPrompt, opts.MaxGenTokens, true)
		if err != nil {
			return EvalLMReport{}, fmt.Errorf("cuda throughput benchmark: %w", err)
		}
	}

	// Evaluate gotreesitter AST-valid completion rate on held-out ast-fim prompts.
	fimEvaluated, astBaseValid, astLookaheadValid, err := evaluateFIMASTValidRate(pkg, samples, opts, maxSeq)
	if err != nil {
		return EvalLMReport{}, err
	}

	return EvalLMReport{
		Status:                "ok",
		ModelPath:             opts.ModelPath,
		ModelName:             pkg.ModelName,
		Backend:               backendName,
		SamplesEvaluated:      samplesEvaluated,
		TokensEvaluated:       totalTokens,
		MeanCrossEntropy:      meanCE,
		Perplexity:            ppl,
		TurboQuantBits:        opts.TurboQuantBits,
		DenseVsTQCosine:       tqCosMean,
		DenseVsTQAgreement:    tqAgreeRate,
		CPUTokensPerSec:       cpuTPS,
		CUDATokensPerSec:      cudaTPS,
		FIMEvaluated:          fimEvaluated,
		ASTValidRateBaseline:  astBaseValid,
		ASTValidRateLookahead: astLookaheadValid,
		ASTLookaheadK:         opts.ASTLookaheadK,
		ElapsedSeconds:        time.Since(started).Seconds(),
	}, nil
}

func loadEvalSamples(opts EvalLMOptions) ([]EvalLMSample, error) {
	if len(opts.Samples) > 0 {
		out := make([]EvalLMSample, len(opts.Samples))
		copy(out, opts.Samples)
		for i := range out {
			populateFIMFromText(&out[i])
		}
		return out, nil
	}
	if strings.TrimSpace(opts.CorpusPath) == "" {
		return nil, fmt.Errorf("CorpusPath or Samples is required")
	}
	corpusSamples, err := LoadCorpusSamples([]string{opts.CorpusPath})
	if err != nil {
		return nil, err
	}
	out := make([]EvalLMSample, 0, len(corpusSamples))
	for _, cs := range corpusSamples {
		es := EvalLMSample{
			Text:      cs.Text,
			Language:  cs.Language,
			RepoCtx:   cs.RepoCtx,
			FIMPrefix: cs.FIMPrefix,
			FIMSuffix: cs.FIMSuffix,
			FIMMiddle: cs.FIMMiddle,
		}
		populateFIMFromText(&es)
		out = append(out, es)
	}
	return out, nil
}

func populateFIMFromText(s *EvalLMSample) {
	if s.FIMPrefix != "" || s.FIMSuffix != "" {
		return
	}
	pIdx := strings.Index(s.Text, "<|fim_prefix|>")
	sIdx := strings.Index(s.Text, "<|fim_suffix|>")
	mIdx := strings.Index(s.Text, "<|fim_middle|>")
	if pIdx >= 0 && sIdx > pIdx && mIdx > sIdx {
		s.RepoCtx = strings.TrimPrefix(s.Text[:pIdx], "<|repo_ctx|>")
		s.FIMPrefix = s.Text[pIdx+len("<|fim_prefix|>") : sIdx]
		s.FIMSuffix = s.Text[sIdx+len("<|fim_suffix|>") : mIdx]
		s.FIMMiddle = s.Text[mIdx+len("<|fim_middle|>") :]
	}
}

func formatFIMFullText(s EvalLMSample) string {
	return fmt.Sprintf("<|repo_ctx|>%s\n<|fim_prefix|>%s<|fim_suffix|>%s<|fim_middle|>%s",
		s.RepoCtx, s.FIMPrefix, s.FIMSuffix, s.FIMMiddle)
}

func formatFIMPromptText(s EvalLMSample, tok *HFBPETokenizer) string {
	if _, ok := tok.TokenID("<|fim_middle|>"); ok {
		return fmt.Sprintf("<|repo_ctx|>%s\n<|fim_prefix|>%s<|fim_suffix|>%s<|fim_middle|>",
			s.RepoCtx, s.FIMPrefix, s.FIMSuffix)
	}
	if s.FIMPrefix != "" {
		return s.FIMPrefix
	}
	return s.Text
}

func measureGenerateTokPerSec(pkg *PretrainedLMPackage, prompt []int32, maxNew int, useCUDA bool) (float64, error) {
	if len(prompt) == 0 {
		return 0, nil
	}
	noEOS := []int32{-1}
	t0 := time.Now()
	res, err := pkg.Model.Generate(prompt, GenerateOptions{
		MaxNewTokens: maxNew,
		Temperature:  0,
		Tokenizer:    pkg.Tokenizer,
		StopTokenIDs: noEOS,
		UseCUDA:      &useCUDA,
	})
	if err != nil {
		return 0, err
	}
	elapsed := time.Since(t0).Seconds()
	if elapsed <= 0 || len(res.GeneratedTokens) == 0 {
		return 0, nil
	}
	return float64(len(res.GeneratedTokens)) / elapsed, nil
}

func evaluateFIMASTValidRate(pkg *PretrainedLMPackage, samples []EvalLMSample, opts EvalLMOptions, maxSeq int) (evaluated int, baseRate, lookaheadRate float64, err error) {
	var baseValid, lookaheadValid int
	for _, s := range samples {
		if s.FIMPrefix == "" && s.FIMSuffix == "" {
			continue
		}
		lang := strings.TrimSpace(s.Language)
		if lang == "" {
			lang = strings.TrimSpace(opts.Language)
		}
		if lang == "" {
			lang = "go"
		}
		if resolveTreeSitterLanguage(lang, "") == nil {
			continue
		}

		promptText := formatFIMPromptText(s, pkg.Tokenizer)
		promptIDs := pkg.Tokenizer.Encode(promptText)
		if len(promptIDs) == 0 {
			continue
		}
		ctxLimit := pkg.Config.MaxPositionEmbeddings
		if maxSeq > 0 && maxSeq < ctxLimit {
			ctxLimit = maxSeq
		}
		if maxCtx := ctxLimit - opts.MaxGenTokens; maxCtx > 0 && len(promptIDs) > maxCtx {
			promptIDs = promptIDs[len(promptIDs)-maxCtx:]
		}

		evaluated++

		baseOK, err := runOneFIMEval(pkg, lang, s, promptIDs, opts.MaxGenTokens, 0)
		if err != nil {
			return 0, 0, 0, err
		}
		if baseOK {
			baseValid++
		}

		if opts.ASTLookaheadK > 1 {
			laOK, err := runOneFIMEval(pkg, lang, s, promptIDs, opts.MaxGenTokens, opts.ASTLookaheadK)
			if err != nil {
				return 0, 0, 0, err
			}
			if laOK {
				lookaheadValid++
			}
		}
	}
	if evaluated == 0 {
		return 0, 0, 0, nil
	}
	baseRate = float64(baseValid) / float64(evaluated)
	if opts.ASTLookaheadK > 1 {
		lookaheadRate = float64(lookaheadValid) / float64(evaluated)
	}
	return evaluated, baseRate, lookaheadRate, nil
}

func runOneFIMEval(pkg *PretrainedLMPackage, lang string, s EvalLMSample, promptIDs []int32, maxNew, lookaheadK int) (bool, error) {
	hook, err := NewASTGuidedDecoder(ASTGuidedDecoderConfig{
		Language:          lang,
		Prefix:            s.FIMPrefix,
		Suffix:            s.FIMSuffix,
		StopOnValidMiddle: true,
	})
	if err != nil {
		return false, err
	}
	defer hook.Close()

	res, err := pkg.Model.Generate(promptIDs, GenerateOptions{
		MaxNewTokens:     maxNew,
		Temperature:      0,
		Tokenizer:        pkg.Tokenizer,
		ASTHook:          hook,
		ASTLookaheadTopK: lookaheadK,
	})
	if err != nil {
		return false, err
	}
	dec := hook.Observe(res.GeneratedTokens, res.GeneratedText)
	return dec.SyntaxValid, nil
}

func crossEntropyNLL(logits []float32, target int32) float64 {
	if len(logits) == 0 || target < 0 || int(target) >= len(logits) {
		return 0
	}
	maxVal := float64(logits[0])
	for _, v := range logits[1:] {
		fv := float64(v)
		if fv > maxVal {
			maxVal = fv
		}
	}
	var sumExp float64
	for _, v := range logits {
		sumExp += math.Exp(float64(v) - maxVal)
	}
	logZ := maxVal + math.Log(math.Max(sumExp, 1e-30))
	return logZ - float64(logits[target])
}

func argmaxF32(xs []float32) int {
	if len(xs) == 0 {
		return -1
	}
	best := 0
	bestV := xs[0]
	for i := 1; i < len(xs); i++ {
		if xs[i] > bestV {
			bestV = xs[i]
			best = i
		}
	}
	return best
}

func lmEvalCosineSimilarityF32(a, b []float32) float64 {
	if len(a) == 0 || len(a) != len(b) {
		return 0
	}
	var dot, na, nb float64
	for i := range a {
		fa := float64(a[i])
		fb := float64(b[i])
		dot += fa * fb
		na += fa * fa
		nb += fb * fb
	}
	denom := math.Sqrt(na) * math.Sqrt(nb)
	if denom == 0 {
		return 0
	}
	return dot / denom
}
