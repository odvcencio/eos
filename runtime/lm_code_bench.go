package eosruntime

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

// CodeBenchTask defines one self-contained surgical coding task (FIM completion or bug-fix)
// evaluated for syntax validity (gotreesitter AST), structural pattern checks, and reference NLL.
type CodeBenchTask struct {
	ID                  string   `json:"id"`
	Language            string   `json:"language"`
	Task                string   `json:"task"` // "fim_completion" or "bug_fix"
	Description         string   `json:"description,omitempty"`
	RepoCtx             string   `json:"repo_ctx,omitempty"`
	Prefix              string   `json:"prefix"`
	Suffix              string   `json:"suffix"`
	Reference           string   `json:"reference"`
	RequiredSubstrings  []string `json:"required_substrings,omitempty"`
	ForbiddenSubstrings []string `json:"forbidden_substrings,omitempty"`
}

// DefaultCodeBenchTasks returns 16 self-contained surgical coding tasks across Go, Python,
// TypeScript, and Rust (4 per language, spanning FIM completions and targeted bug fixes).
func DefaultCodeBenchTasks() []CodeBenchTask {
	return []CodeBenchTask{
		// ---- Go (4 tasks) ----
		{
			ID:                  "go_fim_clamp_int",
			Language:            "go",
			Task:                "fim_completion",
			Description:         "Clamp integer v into [lo, hi]",
			RepoCtx:             "// file: mathutil/clamp.go",
			Prefix:              "package mathutil\n\nfunc Clamp(v, lo, hi int) int {\n",
			Suffix:              "\treturn v\n}\n",
			Reference:           "\tif v < lo {\n\t\treturn lo\n\t}\n\tif v > hi {\n\t\treturn hi\n\t}\n",
			RequiredSubstrings:  []string{"if ", "lo", "hi", "return"},
			ForbiddenSubstrings: []string{"panic("},
		},
		{
			ID:                  "go_fim_binary_search",
			Language:            "go",
			Task:                "fim_completion",
			Description:         "Compute midpoint and narrow binary search bounds",
			RepoCtx:             "// file: search/bsearch.go",
			Prefix:              "package search\n\nfunc BinarySearch(xs []int, target int) int {\n\tlo, hi := 0, len(xs)-1\n\tfor lo <= hi {\n",
			Suffix:              "\t}\n\treturn -1\n}\n",
			Reference:           "\t\tmid := lo + (hi-lo)/2\n\t\tif xs[mid] == target {\n\t\t\treturn mid\n\t\t}\n\t\tif xs[mid] < target {\n\t\t\tlo = mid + 1\n\t\t} else {\n\t\t\thi = mid - 1\n\t\t}\n",
			RequiredSubstrings:  []string{"mid", "target", "lo", "hi"},
			ForbiddenSubstrings: []string{"panic("},
		},
		{
			ID:                  "go_bugfix_slice_clone",
			Language:            "go",
			Task:                "bug_fix",
			Description:         "Return an independent copy of src so caller mutations do not alias src",
			RepoCtx:             "// file: sliceutil/clone.go",
			Prefix:              "package sliceutil\n\n// CloneInts must not alias the backing array of src.\nfunc CloneInts(src []int) []int {\n\tif len(src) == 0 {\n\t\treturn nil\n\t}\n",
			Suffix:              "}\n",
			Reference:           "\tdst := make([]int, len(src))\n\tcopy(dst, src)\n\treturn dst\n",
			RequiredSubstrings:  []string{"make(", "copy(", "return"},
			ForbiddenSubstrings: []string{"return src"},
		},
		{
			ID:                  "go_bugfix_map_lookup",
			Language:            "go",
			Task:                "bug_fix",
			Description:         "Safely read a key from a possibly nil map with a fallback default",
			RepoCtx:             "// file: cfg/lookup.go",
			Prefix:              "package cfg\n\nfunc GetOrDefault(m map[string]string, key, fallback string) string {\n",
			Suffix:              "\treturn fallback\n}\n",
			Reference:           "\tif m == nil {\n\t\treturn fallback\n\t}\n\tif v, ok := m[key]; ok {\n\t\treturn v\n\t}\n",
			RequiredSubstrings:  []string{"m[key]", "ok", "return"},
			ForbiddenSubstrings: []string{"panic("},
		},

		// ---- Python (4 tasks) ----
		{
			ID:                  "py_fim_dedup_order",
			Language:            "python",
			Task:                "fim_completion",
			Description:         "Deduplicate items while preserving first-seen order",
			RepoCtx:             "# file: utils/dedup.py",
			Prefix:              "def dedup_preserve_order(items):\n    seen = set()\n    out = []\n    for item in items:\n",
			Suffix:              "    return out\n",
			Reference:           "        if item not in seen:\n            seen.add(item)\n            out.append(item)\n",
			RequiredSubstrings:  []string{"seen", "add(", "append("},
			ForbiddenSubstrings: []string{"eval("},
		},
		{
			ID:                  "py_fim_safe_div",
			Language:            "python",
			Task:                "fim_completion",
			Description:         "Guard division against zero denominator",
			RepoCtx:             "# file: utils/math_ops.py",
			Prefix:              "def safe_div(num: float, denom: float, default: float = 0.0) -> float:\n",
			Suffix:              "    return num / denom\n",
			Reference:           "    if denom == 0:\n        return default\n",
			RequiredSubstrings:  []string{"denom", "0", "return default"},
			ForbiddenSubstrings: []string{"raise "},
		},
		{
			ID:                  "py_bugfix_mutable_default",
			Language:            "python",
			Task:                "bug_fix",
			Description:         "Avoid shared mutable default list across calls",
			RepoCtx:             "# file: utils/tags.py",
			Prefix:              "def add_tag(tag: str, tags=None) -> list[str]:\n",
			Suffix:              "    tags.append(tag)\n    return tags\n",
			Reference:           "    if tags is None:\n        tags = []\n",
			RequiredSubstrings:  []string{"tags is None", "[]"},
			ForbiddenSubstrings: []string{"global "},
		},
		{
			ID:                  "py_fim_parse_kv",
			Language:            "python",
			Task:                "fim_completion",
			Description:         "Parse a key=value line splitting only on the first '='",
			RepoCtx:             "# file: utils/envparse.py",
			Prefix:              "def parse_kv(line: str) -> tuple[str, str]:\n    if \"=\" not in line:\n        raise ValueError(\"missing separator\")\n",
			Suffix:              "    return key.strip(), value.strip()\n",
			Reference:           "    key, value = line.split(\"=\", 1)\n",
			RequiredSubstrings:  []string{"split(", "1"},
			ForbiddenSubstrings: []string{"eval("},
		},

		// ---- TypeScript (4 tasks) ----
		{
			ID:                  "ts_fim_clamp_range",
			Language:            "typescript",
			Task:                "fim_completion",
			Description:         "Clamp numeric value within [min, max]",
			RepoCtx:             "// file: src/math.ts",
			Prefix:              "export function clamp(value: number, min: number, max: number): number {\n",
			Suffix:              "}\n",
			Reference:           "  if (value < min) return min;\n  if (value > max) return max;\n  return value;\n",
			RequiredSubstrings:  []string{"min", "max", "return"},
			ForbiddenSubstrings: []string{"any"},
		},
		{
			ID:                  "ts_fim_group_by",
			Language:            "typescript",
			Task:                "fim_completion",
			Description:         "Group array elements by key function into a record",
			RepoCtx:             "// file: src/collections.ts",
			Prefix:              "export function groupBy<T>(items: T[], keyFn: (item: T) => string): Record<string, T[]> {\n  const groups: Record<string, T[]> = {};\n  for (const item of items) {\n",
			Suffix:              "  }\n  return groups;\n}\n",
			Reference:           "    const key = keyFn(item);\n    if (!groups[key]) {\n      groups[key] = [];\n    }\n    groups[key].push(item);\n",
			RequiredSubstrings:  []string{"keyFn(item)", "groups[key]", "push(item)"},
			ForbiddenSubstrings: []string{"eval("},
		},
		{
			ID:                  "ts_bugfix_nullish_port",
			Language:            "typescript",
			Task:                "bug_fix",
			Description:         "Use nullish coalescing so port 0 is preserved instead of replaced by fallback",
			RepoCtx:             "// file: src/config.ts",
			Prefix:              "export function resolvePort(port: number | null | undefined, fallback: number): number {\n",
			Suffix:              "}\n",
			Reference:           "  return port ?? fallback;\n",
			RequiredSubstrings:  []string{"??", "fallback"},
			ForbiddenSubstrings: []string{"||"},
		},
		{
			ID:                  "ts_fim_backoff_ms",
			Language:            "typescript",
			Task:                "fim_completion",
			Description:         "Compute bounded exponential backoff delay in milliseconds",
			RepoCtx:             "// file: src/retry.ts",
			Prefix:              "export function backoffDelayMs(attempt: number, baseMs: number, maxMs: number): number {\n  const exp = Math.max(0, attempt);\n",
			Suffix:              "}\n",
			Reference:           "  const delay = baseMs * Math.pow(2, exp);\n  return Math.min(delay, maxMs);\n",
			RequiredSubstrings:  []string{"Math.min(", "maxMs", "return"},
			ForbiddenSubstrings: []string{"while (true)"},
		},

		// ---- Rust (4 tasks) ----
		{
			ID:                  "rs_fim_checked_add",
			Language:            "rust",
			Task:                "fim_completion",
			Description:         "Add two u64 integers without overflow using saturating/checked arithmetic",
			RepoCtx:             "// file: src/arith.rs",
			Prefix:              "pub fn safe_add(a: u64, b: u64) -> Option<u64> {\n",
			Suffix:              "}\n",
			Reference:           "    a.checked_add(b)\n",
			RequiredSubstrings:  []string{"checked_add("},
			ForbiddenSubstrings: []string{".unwrap()", "unsafe"},
		},
		{
			ID:                  "rs_fim_slice_mean",
			Language:            "rust",
			Task:                "fim_completion",
			Description:         "Compute mean of an f64 slice returning None when empty",
			RepoCtx:             "// file: src/stats.rs",
			Prefix:              "pub fn mean(xs: &[f64]) -> Option<f64> {\n",
			Suffix:              "}\n",
			Reference:           "    if xs.is_empty() {\n        return None;\n    }\n    let sum: f64 = xs.iter().sum();\n    Some(sum / xs.len() as f64)\n",
			RequiredSubstrings:  []string{"is_empty()", "None", "Some("},
			ForbiddenSubstrings: []string{".unwrap()", "panic!"},
		},
		{
			ID:                  "rs_bugfix_no_unwrap",
			Language:            "rust",
			Task:                "bug_fix",
			Description:         "Return first element or fallback without panicking on empty slice",
			RepoCtx:             "// file: src/slice_ext.rs",
			Prefix:              "pub fn first_or(xs: &[i32], fallback: i32) -> i32 {\n",
			Suffix:              "}\n",
			Reference:           "    xs.first().copied().unwrap_or(fallback)\n",
			RequiredSubstrings:  []string{"first()", "unwrap_or("},
			ForbiddenSubstrings: []string{".unwrap()", "panic!"},
		},
		{
			ID:                  "rs_fim_word_count",
			Language:            "rust",
			Task:                "fim_completion",
			Description:         "Count whitespace-separated word occurrences into a HashMap",
			RepoCtx:             "// file: src/words.rs",
			Prefix:              "use std::collections::HashMap;\n\npub fn count_words(text: &str) -> HashMap<&str, usize> {\n    let mut counts = HashMap::new();\n    for word in text.split_whitespace() {\n",
			Suffix:              "    }\n    counts\n}\n",
			Reference:           "        *counts.entry(word).or_insert(0) += 1;\n",
			RequiredSubstrings:  []string{"entry(", "or_insert(0)"},
			ForbiddenSubstrings: []string{".unwrap()", "unsafe"},
		},
	}
}

// CodeBenchOptions configures multi-language surgical coding benchmark evaluation.
type CodeBenchOptions struct {
	ModelPath     string
	BundleDir     string
	Package       *PretrainedLMPackage
	Tasks         []CodeBenchTask
	Languages     []string // optional filter, e.g. ["go", "python", "typescript", "rust"]
	MaxTasks      int
	MaxGenTokens  int
	MaxSeqLen     int
	ASTLookaheadK int         // 0 defaults to 4; 1 disables guided pass; >1 enables speculative top-k lookahead
	KVMode        KVCacheMode // dense or turboquant
	KVBits        int         // 4 or 8 when KVMode == turboquant
	HostOnly      bool
}

// CodeBenchTaskResult captures per-task metrics for both baseline greedy and AST-guided decoding.
type CodeBenchTaskResult struct {
	ID                  string  `json:"id"`
	Language            string  `json:"language"`
	Task                string  `json:"task"`
	ReferenceTokens     int     `json:"reference_tokens"`
	ReferenceMeanNLL    float64 `json:"reference_mean_nll"`
	BaselineGenerated   string  `json:"baseline_generated"`
	BaselineASTValid    bool    `json:"baseline_ast_valid"`
	BaselinePatternPass bool    `json:"baseline_pattern_pass"`
	GuidedGenerated     string  `json:"guided_generated,omitempty"`
	GuidedASTValid      bool    `json:"guided_ast_valid,omitempty"`
	GuidedPatternPass   bool    `json:"guided_pattern_pass,omitempty"`
}

// CodeBenchLangSummary summarizes pass rates and reference NLL for a single language.
type CodeBenchLangSummary struct {
	TasksEvaluated          int     `json:"tasks_evaluated"`
	ASTValidRateBaseline    float64 `json:"ast_valid_rate_baseline"`
	ASTValidRateGuided      float64 `json:"ast_valid_rate_guided,omitempty"`
	PatternPassRateBaseline float64 `json:"pattern_pass_rate_baseline"`
	PatternPassRateGuided   float64 `json:"pattern_pass_rate_guided,omitempty"`
	ReferenceMeanNLL        float64 `json:"reference_mean_nll"`
}

// CodeBenchReport summarizes multi-language surgical coding benchmark metrics.
type CodeBenchReport struct {
	ReferenceSkipped         string                          `json:"reference_skipped,omitempty"`
	Status                   string                          `json:"status"`
	ModelPath                string                          `json:"model_path,omitempty"`
	BundleDir                string                          `json:"bundle_dir,omitempty"`
	BundleName               string                          `json:"bundle_name,omitempty"`
	ModelName                string                          `json:"model_name,omitempty"`
	WeightFormat             WeightQuantFormat               `json:"weight_format,omitempty"`
	Backend                  string                          `json:"backend"`
	KVMode                   KVCacheMode                     `json:"kv_mode"`
	KVBits                   int                             `json:"kv_bits,omitempty"`
	ASTLookaheadK            int                             `json:"ast_lookahead_k"`
	TasksEvaluated           int                             `json:"tasks_evaluated"`
	ASTValidRateBaseline     float64                         `json:"ast_valid_rate_baseline"`
	ASTValidRateGuided       float64                         `json:"ast_valid_rate_guided"`
	PatternPassRateBaseline  float64                         `json:"pattern_pass_rate_baseline"`
	PatternPassRateGuided    float64                         `json:"pattern_pass_rate_guided"`
	ReferenceTokensEvaluated int                             `json:"reference_tokens_evaluated"`
	ReferenceMeanNLL         float64                         `json:"reference_mean_nll"`
	ReferencePerplexity      float64                         `json:"reference_perplexity"`
	TokensPerSec             float64                         `json:"tokens_per_sec"`
	KVCompressionRatio       float64                         `json:"kv_compression_ratio,omitempty"`
	ByLanguage               map[string]CodeBenchLangSummary `json:"by_language,omitempty"`
	Tasks                    []CodeBenchTaskResult           `json:"tasks,omitempty"`
	ElapsedSeconds           float64                         `json:"elapsed_seconds"`
}

// Describes one execution-checked coding task.
type CodeExecTask struct {
	ID         string `json:"id"`
	Language   string `json:"language"`
	Prompt     string `json:"prompt,omitempty"`
	Prefix     string `json:"prefix,omitempty"`
	Suffix     string `json:"suffix,omitempty"`
	TestCode   string `json:"test_code,omitempty"`
	EntryPoint string `json:"entry_point,omitempty"`
	Reference  string `json:"reference,omitempty"`
}

// Holds one execution task outcome.
type CodeExecTaskResult struct {
	ID               string  `json:"id"`
	Language         string  `json:"language"`
	Generated        string  `json:"generated,omitempty"`
	Compiled         bool    `json:"compiled"`
	CompileOK        bool    `json:"compile_ok"`
	Passed           bool    `json:"passed"`
	Pass             bool    `json:"pass"`
	ExitCode         int     `json:"exit_code"`
	PromptTokens     int     `json:"prompt_tokens,omitempty"`
	CompletionTokens int     `json:"completion_tokens,omitempty"`
	GeneratedTokens  int     `json:"generated_tokens,omitempty"`
	TokS             float64 `json:"tok_s,omitempty"`
	TokensPerSec     float64 `json:"tokens_per_sec,omitempty"`
	TTFTMS           float64 `json:"ttft_ms,omitempty"`
	FirstTokenMS     float64 `json:"first_token_ms,omitempty"`
	ElapsedMS        float64 `json:"elapsed_ms,omitempty"`
	Output           string  `json:"output,omitempty"`
	Error            string  `json:"error,omitempty"`
}

// Summarizes execution-checked coding results.
type CodeExecReport struct {
	Status         string               `json:"status"`
	TasksEvaluated int                  `json:"tasks_evaluated"`
	CompileRate    float64              `json:"compile_rate"`
	PassAt1        float64              `json:"pass@1"`
	AvgTokS        float64              `json:"avg_tok_s"`
	AvgTTFTMS      float64              `json:"avg_ttft_ms"`
	DeltaPassAt1   float64              `json:"delta_pass@1,omitempty"`
	Tasks          []CodeExecTaskResult `json:"tasks,omitempty"`
	ElapsedSeconds float64              `json:"elapsed_seconds"`
}

// Configures looped MoE code benchmarking.
type LoopedCodeBenchOptions struct {
	Tasks             []CodeBenchTask
	Languages         []string
	MaxTasks          int
	MaxGenTokens      int
	MaxNewTokens      int
	MaxSeqLen         int
	MaxContext        int
	Temperature       float64
	TopK              int
	TopP              float64
	Seed              int64
	Speculative       LoopedSpeculativeConfig
	UseSpeculative    bool
	EnableSpeculative bool
	ExecTasks         []CodeExecTask
	ExecTasksPath     string
	ExecTaskFile      string
	BaseReportPath    string
	BaseReport        *CodeExecReport
	BasePassAt1       float64
	BaselinePassAt1   float64
	Timeout           time.Duration
	ExecTimeout       time.Duration
	HostOnly          bool
}

// RunCodeBench evaluates a sealed .mll model or attested consumer bundle across multi-language
// surgical coding tasks, comparing baseline greedy decoding against gotreesitter AST-guided lookahead.
func RunCodeBench(opts CodeBenchOptions) (CodeBenchReport, error) {
	started := time.Now()
	pkg, resolvedModelPath, bundleName, bundleRuntime, ownsPkg, err := loadCodeBenchPackage(opts)
	if err != nil {
		return CodeBenchReport{}, err
	}
	if ownsPkg && pkg.Model != nil {
		defer pkg.Model.Close()
	}

	if !opts.HostOnly {
		pkg.Model.TryEnableCUDA()
	}
	backendName := pkg.Model.BackendName()

	kvMode := opts.KVMode
	kvBits := opts.KVBits
	if kvMode == "" && bundleRuntime != nil && bundleRuntime.KVMode != "" {
		kvMode = bundleRuntime.KVMode
		if kvBits <= 0 {
			kvBits = bundleRuntime.KVBits
		}
	}
	if kvMode == "" {
		kvMode = KVCacheModeDense
	}
	if kvMode == KVCacheModeTurboQuant && kvBits != 4 && kvBits != 8 {
		kvBits = 4
	}

	lookaheadK := opts.ASTLookaheadK
	if lookaheadK == 0 {
		if bundleRuntime != nil && bundleRuntime.ASTLookahead > 1 {
			lookaheadK = bundleRuntime.ASTLookahead
		} else {
			lookaheadK = 4
		}
	}

	maxGen := opts.MaxGenTokens
	if maxGen <= 0 {
		maxGen = 32
	}

	maxSeq := pkg.Config.MaxPositionEmbeddings
	if opts.MaxSeqLen > 0 && opts.MaxSeqLen < maxSeq {
		maxSeq = opts.MaxSeqLen
	} else if opts.MaxSeqLen <= 0 && maxSeq > 1024 {
		maxSeq = 1024
	}
	if maxSeq < 4 {
		maxSeq = 4
	}

	tasks := selectCodeBenchTasks(opts.Tasks, opts.Languages, opts.MaxTasks)
	if len(tasks) == 0 {
		return CodeBenchReport{}, fmt.Errorf("no coding benchmark tasks matched filters (languages=%v)", opts.Languages)
	}

	var useCUDA *bool
	if opts.HostOnly {
		v := false
		useCUDA = &v
	}

	type langAccum struct {
		count       int
		baseAST     int
		guidedAST   int
		basePat     int
		guidedPat   int
		refNLLSum   float64
		refTokenSum int
	}
	byLang := make(map[string]*langAccum)
	taskResults := make([]CodeBenchTaskResult, 0, len(tasks))

	var (
		totalBaseAST    int
		totalGuidedAST  int
		totalBasePat    int
		totalGuidedPat  int
		totalRefNLL     float64
		totalRefTokens  int
		totalGenTokens  int
		totalGenSeconds float64
		kvCompSum       float64
		kvCompCount     int
	)

	for _, task := range tasks {
		lang := normalizeCodeBenchLang(task.Language)
		if resolveTreeSitterLanguage(lang, "") == nil {
			continue
		}

		promptText := formatCodeBenchPrompt(task, pkg.Tokenizer)
		promptIDs := pkg.Tokenizer.Encode(promptText)
		if len(promptIDs) == 0 {
			continue
		}
		refIDs := pkg.Tokenizer.Encode(task.Reference)

		// 1) Teacher-forced reference completion NLL.
		refNLL, refTokCount, err := evalTeacherForcedReferenceNLL(pkg.Model, promptIDs, refIDs, maxSeq, kvMode, kvBits)
		if err != nil {
			return CodeBenchReport{}, fmt.Errorf("task %s reference NLL: %w", task.ID, err)
		}
		var taskRefMeanNLL float64
		if refTokCount > 0 {
			taskRefMeanNLL = refNLL / float64(refTokCount)
			totalRefNLL += refNLL
			totalRefTokens += refTokCount
		}

		// Bound generation prompt so prompt + maxGen fits inside maxSeq.
		genPromptIDs := promptIDs
		if maxCtx := maxSeq - maxGen; maxCtx > 0 && len(genPromptIDs) > maxCtx {
			genPromptIDs = genPromptIDs[len(genPromptIDs)-maxCtx:]
		}
		if len(genPromptIDs) == 0 {
			genPromptIDs = promptIDs[len(promptIDs)-1:]
		}

		// 2) Baseline greedy decode (no AST lookahead).
		genStart := time.Now()
		baseRes, err := pkg.Model.Generate(genPromptIDs, GenerateOptions{
			MaxNewTokens:   maxGen,
			Temperature:    0,
			Tokenizer:      pkg.Tokenizer,
			KVCacheMode:    kvMode,
			TurboQuantBits: kvBits,
			UseCUDA:        useCUDA,
		})
		genElapsed := time.Since(genStart).Seconds()
		if err != nil {
			return CodeBenchReport{}, fmt.Errorf("task %s baseline generate: %w", task.ID, err)
		}
		totalGenTokens += len(baseRes.GeneratedTokens)
		totalGenSeconds += genElapsed
		if kvMode == KVCacheModeTurboQuant && baseRes.KVCompression > 0 {
			kvCompSum += baseRes.KVCompression
			kvCompCount++
		}

		baseASTValid, err := verifyCodeBenchAST(lang, task.Prefix, baseRes.GeneratedText, task.Suffix)
		if err != nil {
			return CodeBenchReport{}, fmt.Errorf("task %s baseline AST verify: %w", task.ID, err)
		}
		basePatPass := matchesCodeBenchPatterns(baseRes.GeneratedText, task.RequiredSubstrings, task.ForbiddenSubstrings)

		// 3) AST-guided lookahead decode (when lookaheadK > 1).
		guidedText := baseRes.GeneratedText
		guidedASTValid := baseASTValid
		guidedPatPass := basePatPass
		if lookaheadK > 1 {
			hook, err := NewASTGuidedDecoder(ASTGuidedDecoderConfig{
				Language:          lang,
				Prefix:            task.Prefix,
				Suffix:            task.Suffix,
				StopOnValidMiddle: true,
			})
			if err != nil {
				return CodeBenchReport{}, fmt.Errorf("task %s AST hook: %w", task.ID, err)
			}
			guidedRes, genErr := pkg.Model.Generate(genPromptIDs, GenerateOptions{
				MaxNewTokens:     maxGen,
				Temperature:      0,
				Tokenizer:        pkg.Tokenizer,
				KVCacheMode:      kvMode,
				TurboQuantBits:   kvBits,
				ASTHook:          hook,
				ASTLookaheadTopK: lookaheadK,
				UseCUDA:          useCUDA,
			})
			if genErr != nil {
				hook.Close()
				return CodeBenchReport{}, fmt.Errorf("task %s guided generate: %w", task.ID, genErr)
			}
			dec := hook.Observe(guidedRes.GeneratedTokens, guidedRes.GeneratedText)
			hook.Close()

			guidedText = guidedRes.GeneratedText
			guidedASTValid = dec.SyntaxValid
			guidedPatPass = matchesCodeBenchPatterns(guidedText, task.RequiredSubstrings, task.ForbiddenSubstrings)
		}

		if baseASTValid {
			totalBaseAST++
		}
		if guidedASTValid {
			totalGuidedAST++
		}
		if basePatPass {
			totalBasePat++
		}
		if guidedPatPass {
			totalGuidedPat++
		}

		acc := byLang[lang]
		if acc == nil {
			acc = &langAccum{}
			byLang[lang] = acc
		}
		acc.count++
		if baseASTValid {
			acc.baseAST++
		}
		if guidedASTValid {
			acc.guidedAST++
		}
		if basePatPass {
			acc.basePat++
		}
		if guidedPatPass {
			acc.guidedPat++
		}
		acc.refNLLSum += refNLL
		acc.refTokenSum += refTokCount

		taskResults = append(taskResults, CodeBenchTaskResult{
			ID:                  task.ID,
			Language:            lang,
			Task:                task.Task,
			ReferenceTokens:     refTokCount,
			ReferenceMeanNLL:    taskRefMeanNLL,
			BaselineGenerated:   baseRes.GeneratedText,
			BaselineASTValid:    baseASTValid,
			BaselinePatternPass: basePatPass,
			GuidedGenerated:     guidedText,
			GuidedASTValid:      guidedASTValid,
			GuidedPatternPass:   guidedPatPass,
		})
	}

	evaluated := len(taskResults)
	if evaluated == 0 {
		return CodeBenchReport{}, fmt.Errorf("no coding benchmark tasks were evaluated")
	}

	var refMeanNLL, refPPL float64
	if totalRefTokens > 0 {
		refMeanNLL = totalRefNLL / float64(totalRefTokens)
		refPPL = math.Exp(math.Min(refMeanNLL, 50.0))
	}
	var tokPerSec float64
	if totalGenSeconds > 0 && totalGenTokens > 0 {
		tokPerSec = float64(totalGenTokens) / totalGenSeconds
	}
	var kvCompRatio float64
	if kvMode == KVCacheModeTurboQuant && kvCompCount > 0 {
		kvCompRatio = kvCompSum / float64(kvCompCount)
	}

	langSummary := make(map[string]CodeBenchLangSummary, len(byLang))
	for lang, acc := range byLang {
		var lNLL float64
		if acc.refTokenSum > 0 {
			lNLL = acc.refNLLSum / float64(acc.refTokenSum)
		}
		s := CodeBenchLangSummary{
			TasksEvaluated:          acc.count,
			ASTValidRateBaseline:    float64(acc.baseAST) / float64(acc.count),
			PatternPassRateBaseline: float64(acc.basePat) / float64(acc.count),
			ReferenceMeanNLL:        lNLL,
		}
		if lookaheadK > 1 {
			s.ASTValidRateGuided = float64(acc.guidedAST) / float64(acc.count)
			s.PatternPassRateGuided = float64(acc.guidedPat) / float64(acc.count)
		}
		langSummary[lang] = s
	}

	rep := CodeBenchReport{
		Status:                   "ok",
		ModelPath:                resolvedModelPath,
		BundleDir:                opts.BundleDir,
		BundleName:               bundleName,
		ModelName:                pkg.ModelName,
		WeightFormat:             pkg.WeightFormat,
		Backend:                  backendName,
		KVMode:                   kvMode,
		ASTLookaheadK:            lookaheadK,
		TasksEvaluated:           evaluated,
		ASTValidRateBaseline:     float64(totalBaseAST) / float64(evaluated),
		ASTValidRateGuided:       float64(totalGuidedAST) / float64(evaluated),
		PatternPassRateBaseline:  float64(totalBasePat) / float64(evaluated),
		PatternPassRateGuided:    float64(totalGuidedPat) / float64(evaluated),
		ReferenceTokensEvaluated: totalRefTokens,
		ReferenceMeanNLL:         refMeanNLL,
		ReferencePerplexity:      refPPL,
		TokensPerSec:             tokPerSec,
		KVCompressionRatio:       kvCompRatio,
		ByLanguage:               langSummary,
		Tasks:                    taskResults,
		ElapsedSeconds:           time.Since(started).Seconds(),
	}
	if kvMode == KVCacheModeTurboQuant {
		rep.KVBits = kvBits
	}
	return rep, nil
}

// PrecisionDeltaOptions configures the QAT-vs-PTQ precision delta quality gate comparing
// a quantized candidate .mll against a higher-precision reference .mll (F32 or Q8).
type PrecisionDeltaOptions struct {
	Tasks              []CodeBenchTask
	Languages          []string
	MaxTasks           int
	MaxSeqLen          int
	KVMode             KVCacheMode
	KVBits             int
	HostOnly           bool
	MaxPPLRatio        float64 // default 1.05 (5% max perplexity degradation)
	MaxMeanDeltaNLL    float64 // optional cap on CandMeanNLL - RefMeanNLL when > 0
	MinTop1Agreement   float64 // default 0.85
	MinMeanLogitCosine float64 // default 0.95
}

// PrecisionDeltaReport records direct logit- and NLL-level fidelity between a reference and candidate .mll.
type PrecisionDeltaReport struct {
	Status             string            `json:"status"` // "pass" or "fail"
	Passed             bool              `json:"passed"`
	FailureReasons     []string          `json:"failure_reasons,omitempty"`
	RefModelPath       string            `json:"ref_model_path"`
	CandModelPath      string            `json:"cand_model_path"`
	RefModelName       string            `json:"ref_model_name,omitempty"`
	CandModelName      string            `json:"cand_model_name,omitempty"`
	RefWeightFormat    WeightQuantFormat `json:"ref_weight_format,omitempty"`
	CandWeightFormat   WeightQuantFormat `json:"cand_weight_format,omitempty"`
	TasksEvaluated     int               `json:"tasks_evaluated"`
	PositionsEvaluated int               `json:"positions_evaluated"`
	RefMeanNLL         float64           `json:"ref_mean_nll"`
	CandMeanNLL        float64           `json:"cand_mean_nll"`
	MeanDeltaNLL       float64           `json:"mean_delta_nll"`
	RefPerplexity      float64           `json:"ref_perplexity"`
	CandPerplexity     float64           `json:"cand_perplexity"`
	PPLRatio           float64           `json:"ppl_ratio"`
	MeanLogitCosine    float64           `json:"mean_logit_cosine"`
	Top1Agreement      float64           `json:"top1_agreement"`
	MaxPPLRatio        float64           `json:"max_ppl_ratio"`
	MinTop1Agreement   float64           `json:"min_top1_agreement"`
	MinMeanLogitCosine float64           `json:"min_mean_logit_cosine"`
	ElapsedSeconds     float64           `json:"elapsed_seconds"`
}

// ComparePrecisionDelta directly compares a candidate Q4/QAT-Q4 .mll against a reference F32/Q8 .mll
// across the coding benchmark prompts, measuring MeanDeltaNLL, PPLRatio, MeanLogitCosine, Top1Agreement,
// and applying a fail-closed quality gate.
func ComparePrecisionDelta(refModelPath, candModelPath string, opts PrecisionDeltaOptions) (PrecisionDeltaReport, error) {
	started := time.Now()
	if strings.TrimSpace(refModelPath) == "" || strings.TrimSpace(candModelPath) == "" {
		return PrecisionDeltaReport{}, fmt.Errorf("both refModelPath and candModelPath are required")
	}

	refPkg, err := LoadPretrainedLMPackage(refModelPath)
	if err != nil {
		return PrecisionDeltaReport{}, fmt.Errorf("load reference model %q: %w", refModelPath, err)
	}
	defer refPkg.Model.Close()

	candPkg, err := LoadPretrainedLMPackage(candModelPath)
	if err != nil {
		return PrecisionDeltaReport{}, fmt.Errorf("load candidate model %q: %w", candModelPath, err)
	}
	defer candPkg.Model.Close()

	if refPkg.Model == nil || refPkg.Tokenizer == nil {
		return PrecisionDeltaReport{}, fmt.Errorf("reference package missing model or tokenizer")
	}
	if candPkg.Model == nil || candPkg.Tokenizer == nil {
		return PrecisionDeltaReport{}, fmt.Errorf("candidate package missing model or tokenizer")
	}
	if refPkg.Config.VocabSize != candPkg.Config.VocabSize {
		return PrecisionDeltaReport{}, fmt.Errorf("vocab size mismatch: ref=%d cand=%d", refPkg.Config.VocabSize, candPkg.Config.VocabSize)
	}

	if !opts.HostOnly {
		refPkg.Model.TryEnableCUDA()
		candPkg.Model.TryEnableCUDA()
	}

	kvMode := opts.KVMode
	if kvMode == "" {
		kvMode = KVCacheModeDense
	}
	kvBits := opts.KVBits
	if kvMode == KVCacheModeTurboQuant && kvBits != 4 && kvBits != 8 {
		kvBits = 4
	}

	maxPPLRatio := opts.MaxPPLRatio
	if maxPPLRatio <= 0 {
		maxPPLRatio = 1.05
	}
	minTop1 := opts.MinTop1Agreement
	if minTop1 <= 0 {
		minTop1 = 0.85
	}
	minCos := opts.MinMeanLogitCosine
	if minCos <= 0 {
		minCos = 0.95
	}

	maxSeq := min(refPkg.Config.MaxPositionEmbeddings, candPkg.Config.MaxPositionEmbeddings)
	if opts.MaxSeqLen > 0 && opts.MaxSeqLen < maxSeq {
		maxSeq = opts.MaxSeqLen
	} else if opts.MaxSeqLen <= 0 && maxSeq > 512 {
		maxSeq = 512
	}
	if maxSeq < 2 {
		maxSeq = 2
	}

	tasks := selectCodeBenchTasks(opts.Tasks, opts.Languages, opts.MaxTasks)
	if len(tasks) == 0 {
		return PrecisionDeltaReport{}, fmt.Errorf("no coding benchmark tasks matched filters")
	}

	var (
		refNLLSum      float64
		candNLLSum     float64
		cosSum         float64
		top1Agree      int
		positions      int
		tasksEvaluated int
	)

	for _, task := range tasks {
		promptText := formatCodeBenchPrompt(task, refPkg.Tokenizer)
		fullText := promptText + task.Reference
		ids := refPkg.Tokenizer.Encode(fullText)
		if len(ids) > maxSeq {
			ids = ids[:maxSeq]
		}
		if len(ids) < 2 {
			continue
		}

		refCache, err := refPkg.Model.NewKVCache(kvMode, kvBits, len(ids))
		if err != nil {
			return PrecisionDeltaReport{}, fmt.Errorf("ref NewKVCache: %w", err)
		}
		candCache, err := candPkg.Model.NewKVCache(kvMode, kvBits, len(ids))
		if err != nil {
			refCache.Close()
			return PrecisionDeltaReport{}, fmt.Errorf("cand NewKVCache: %w", err)
		}

		for t := 0; t < len(ids)-1; t++ {
			refLogits, err := refPkg.Model.DecodeStep(ids[t], refCache)
			if err != nil {
				refCache.Close()
				candCache.Close()
				return PrecisionDeltaReport{}, fmt.Errorf("task %s ref DecodeStep(pos=%d): %w", task.ID, t, err)
			}
			candLogits, err := candPkg.Model.DecodeStep(ids[t], candCache)
			if err != nil {
				refCache.Close()
				candCache.Close()
				return PrecisionDeltaReport{}, fmt.Errorf("task %s cand DecodeStep(pos=%d): %w", task.ID, t, err)
			}

			target := ids[t+1]
			refNLLSum += crossEntropyNLL(refLogits, target)
			candNLLSum += crossEntropyNLL(candLogits, target)
			cosSum += lmEvalCosineSimilarityF32(refLogits, candLogits)
			if argmaxF32(refLogits) == argmaxF32(candLogits) {
				top1Agree++
			}
			positions++
		}
		refCache.Close()
		candCache.Close()
		tasksEvaluated++
	}

	if positions == 0 {
		return PrecisionDeltaReport{}, fmt.Errorf("no token positions evaluated across %d tasks", len(tasks))
	}

	refMeanNLL := refNLLSum / float64(positions)
	candMeanNLL := candNLLSum / float64(positions)
	meanDeltaNLL := candMeanNLL - refMeanNLL
	refPPL := math.Exp(math.Min(refMeanNLL, 50.0))
	candPPL := math.Exp(math.Min(candMeanNLL, 50.0))
	pplRatio := math.Inf(1)
	if refPPL > 0 && !math.IsNaN(refPPL) && !math.IsInf(refPPL, 0) {
		pplRatio = candPPL / refPPL
	}
	meanCos := cosSum / float64(positions)
	top1Rate := float64(top1Agree) / float64(positions)

	var failures []string
	if math.IsNaN(meanDeltaNLL) || math.IsInf(meanDeltaNLL, 0) ||
		math.IsNaN(pplRatio) || math.IsInf(pplRatio, 0) ||
		math.IsNaN(meanCos) || math.IsInf(meanCos, 0) {
		failures = append(failures, "non-finite precision delta metric detected")
	}
	if pplRatio > maxPPLRatio {
		failures = append(failures, fmt.Sprintf("ppl_ratio %.4f exceeds max_ppl_ratio %.4f", pplRatio, maxPPLRatio))
	}
	if opts.MaxMeanDeltaNLL > 0 && meanDeltaNLL > opts.MaxMeanDeltaNLL {
		failures = append(failures, fmt.Sprintf("mean_delta_nll %.4f exceeds max_mean_delta_nll %.4f", meanDeltaNLL, opts.MaxMeanDeltaNLL))
	}
	if top1Rate < minTop1 {
		failures = append(failures, fmt.Sprintf("top1_agreement %.4f below min_top1_agreement %.4f", top1Rate, minTop1))
	}
	if meanCos < minCos {
		failures = append(failures, fmt.Sprintf("mean_logit_cosine %.4f below min_mean_logit_cosine %.4f", meanCos, minCos))
	}

	passed := len(failures) == 0
	status := "pass"
	if !passed {
		status = "fail"
	}

	return PrecisionDeltaReport{
		Status:             status,
		Passed:             passed,
		FailureReasons:     failures,
		RefModelPath:       refModelPath,
		CandModelPath:      candModelPath,
		RefModelName:       refPkg.ModelName,
		CandModelName:      candPkg.ModelName,
		RefWeightFormat:    refPkg.WeightFormat,
		CandWeightFormat:   candPkg.WeightFormat,
		TasksEvaluated:     tasksEvaluated,
		PositionsEvaluated: positions,
		RefMeanNLL:         refMeanNLL,
		CandMeanNLL:        candMeanNLL,
		MeanDeltaNLL:       meanDeltaNLL,
		RefPerplexity:      refPPL,
		CandPerplexity:     candPPL,
		PPLRatio:           pplRatio,
		MeanLogitCosine:    meanCos,
		Top1Agreement:      top1Rate,
		MaxPPLRatio:        maxPPLRatio,
		MinTop1Agreement:   minTop1,
		MinMeanLogitCosine: minCos,
		ElapsedSeconds:     time.Since(started).Seconds(),
	}, nil
}

func loadCodeBenchPackage(opts CodeBenchOptions) (
	pkg *PretrainedLMPackage,
	resolvedModelPath string,
	bundleName string,
	bundleRuntime *BundleRuntimeRecommendation,
	ownsPkg bool,
	err error,
) {
	if opts.Package != nil {
		if opts.Package.Model == nil || opts.Package.Tokenizer == nil {
			return nil, "", "", nil, false, fmt.Errorf("PretrainedLMPackage missing model or tokenizer")
		}
		return opts.Package, opts.ModelPath, "", nil, false, nil
	}

	modelPath := strings.TrimSpace(opts.ModelPath)
	if strings.TrimSpace(opts.BundleDir) != "" {
		lb, loadErr := LoadConsumerBundle(opts.BundleDir)
		if loadErr != nil {
			return nil, "", "", nil, false, fmt.Errorf("load consumer bundle %q: %w", opts.BundleDir, loadErr)
		}
		if modelPath == "" {
			modelPath = lb.BaseModelPath
		}
		if lb.Manifest != nil {
			bundleName = lb.Manifest.Name
			rt := lb.Manifest.Runtime
			bundleRuntime = &rt
		}
	}
	if modelPath == "" {
		return nil, "", "", nil, false, fmt.Errorf("ModelPath, BundleDir, or Package is required")
	}

	loaded, err := LoadPretrainedLMPackage(modelPath)
	if err != nil {
		return nil, "", "", nil, false, err
	}
	if loaded.Model == nil || loaded.Tokenizer == nil {
		if loaded.Model != nil {
			loaded.Model.Close()
		}
		return nil, "", "", nil, false, fmt.Errorf("PretrainedLMPackage missing model or tokenizer")
	}
	return loaded, modelPath, bundleName, bundleRuntime, true, nil
}

func selectCodeBenchTasks(custom []CodeBenchTask, languages []string, maxTasks int) []CodeBenchTask {
	base := custom
	if len(base) == 0 {
		base = DefaultCodeBenchTasks()
	}

	langFilter := make(map[string]struct{}, len(languages))
	for _, raw := range languages {
		for _, part := range strings.Split(raw, ",") {
			norm := normalizeCodeBenchLang(part)
			if norm != "" {
				langFilter[norm] = struct{}{}
			}
		}
	}

	out := make([]CodeBenchTask, 0, len(base))
	for _, t := range base {
		if len(langFilter) > 0 {
			if _, ok := langFilter[normalizeCodeBenchLang(t.Language)]; !ok {
				continue
			}
		}
		out = append(out, t)
		if maxTasks > 0 && len(out) >= maxTasks {
			break
		}
	}
	return out
}

func normalizeCodeBenchLang(lang string) string {
	switch strings.ToLower(strings.TrimSpace(lang)) {
	case "go", "golang":
		return "go"
	case "py", "python":
		return "python"
	case "ts", "typescript":
		return "typescript"
	case "rs", "rust":
		return "rust"
	default:
		return strings.ToLower(strings.TrimSpace(lang))
	}
}

func formatCodeBenchPrompt(task CodeBenchTask, tok *HFBPETokenizer) string {
	return formatFIMPromptText(EvalLMSample{
		Language:  task.Language,
		RepoCtx:   task.RepoCtx,
		FIMPrefix: task.Prefix,
		FIMSuffix: task.Suffix,
		FIMMiddle: task.Reference,
	}, tok)
}

func evalTeacherForcedReferenceNLL(
	model *DecoderModel,
	promptIDs, refIDs []int32,
	maxSeq int,
	kvMode KVCacheMode,
	kvBits int,
) (nllSum float64, refCount int, err error) {
	if len(promptIDs) == 0 || len(refIDs) == 0 {
		return 0, 0, nil
	}

	// Preserve as many reference tokens as fit inside maxSeq, keeping at least 1 prompt token.
	pIDs := promptIDs
	rIDs := refIDs
	if len(rIDs) >= maxSeq {
		rIDs = rIDs[:maxSeq-1]
		pIDs = pIDs[len(pIDs)-1:]
	} else if len(pIDs)+len(rIDs) > maxSeq {
		pIDs = pIDs[len(pIDs)-(maxSeq-len(rIDs)):]
	}

	fullIDs := make([]int32, 0, len(pIDs)+len(rIDs))
	fullIDs = append(fullIDs, pIDs...)
	fullIDs = append(fullIDs, rIDs...)

	cache, err := model.NewKVCache(kvMode, kvBits, len(fullIDs))
	if err != nil {
		return 0, 0, err
	}
	defer cache.Close()

	// Prefill prompt tokens up to the last prompt token, whose logits predict refIDs[0].
	logits, err := model.Prefill(pIDs, cache)
	if err != nil {
		return 0, 0, err
	}
	nllSum += crossEntropyNLL(logits, rIDs[0])
	refCount++

	for j := 0; j < len(rIDs)-1; j++ {
		logits, err = model.DecodeStep(rIDs[j], cache)
		if err != nil {
			return 0, 0, err
		}
		nllSum += crossEntropyNLL(logits, rIDs[j+1])
		refCount++
	}
	return nllSum, refCount, nil
}

func verifyCodeBenchAST(lang, prefix, middle, suffix string) (bool, error) {
	hook, err := NewASTGuidedDecoder(ASTGuidedDecoderConfig{
		Language:          lang,
		Prefix:            prefix,
		Suffix:            suffix,
		StopOnValidMiddle: true,
	})
	if err != nil {
		return false, err
	}
	defer hook.Close()
	dec := hook.Observe([]int32{1}, middle)
	return dec.SyntaxValid, nil
}

func matchesCodeBenchPatterns(generated string, required, forbidden []string) bool {
	if strings.TrimSpace(generated) == "" && len(required) > 0 {
		return false
	}
	for _, req := range required {
		if req != "" && !strings.Contains(generated, req) {
			return false
		}
	}
	for _, forb := range forbidden {
		if forb != "" && strings.Contains(generated, forb) {
			return false
		}
	}
	return true
}

// Loads execution tasks from JSONL lines.
func LoadCodeExecTasks(path string) ([]CodeExecTask, error) {
	if strings.TrimSpace(path) == "" {
		return nil, fmt.Errorf("code exec tasks path is required")
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	tasks := make([]CodeExecTask, 0)
	for i, line := range strings.Split(string(data), "\n") {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			continue
		}
		var task CodeExecTask
		if err := json.Unmarshal([]byte(trimmed), &task); err != nil {
			return nil, fmt.Errorf("parse code exec tasks line %d: %w", i+1, err)
		}
		tasks = append(tasks, task)
	}
	return tasks, nil
}

type loopedBenchGenResult struct {
	TokenIDs     []int
	Text         string
	PromptTokens int
	Elapsed      time.Duration
	FirstToken   time.Duration
}

func loopedBenchEncode(tok *HFBPETokenizer, text string) []int32 {
	if tok != nil {
		if ids := tok.Encode(text); len(ids) > 0 {
			return ids
		}
	}
	if text == "" {
		return nil
	}
	ids := make([]int32, 0, len(text))
	for i := 0; i < len(text); i++ {
		ids = append(ids, int32(text[i]))
	}
	return ids
}

func loopedBenchDecode(tok *HFBPETokenizer, tokenIDs []int) string {
	if len(tokenIDs) == 0 {
		return ""
	}
	ids := make([]int32, 0, len(tokenIDs))
	for _, id := range tokenIDs {
		ids = append(ids, int32(id))
	}
	if tok != nil {
		return tok.Decode(ids)
	}
	var b strings.Builder
	for _, id := range tokenIDs {
		if id >= 0 && id < 128 {
			b.WriteByte(byte(id))
		}
	}
	return b.String()
}

func loopedBenchGenerate(ctx context.Context, dec *LoopedMoEDecoder, tok *HFBPETokenizer, promptIDs []int32, maxNew int, temperature float64, topK int, topP float64, seed int64, useSpeculative bool, speculative LoopedSpeculativeConfig) (loopedBenchGenResult, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return loopedBenchGenResult{}, err
	}
	if dec == nil {
		return loopedBenchGenResult{}, fmt.Errorf("nil looped MoE decoder")
	}
	if len(promptIDs) == 0 {
		return loopedBenchGenResult{}, fmt.Errorf("empty prompt")
	}
	if maxNew <= 0 {
		maxNew = 32
	}
	if temperature > 0 {
		res, err := loopedGenerateTokens(ctx, dec, tok, promptIDs, loopedGenerationOptions{
			MaxNewTokens:   maxNew,
			Temperature:    temperature,
			TopK:           topK,
			TopP:           topP,
			Seed:           seed,
			Speculative:    speculative,
			UseSpeculative: useSpeculative,
		})
		if err != nil {
			return loopedBenchGenResult{}, err
		}
		tokenIDs := make([]int, 0, len(res.TokenIDs))
		for _, id := range res.TokenIDs {
			tokenIDs = append(tokenIDs, int(id))
		}
		return loopedBenchGenResult{
			TokenIDs:     tokenIDs,
			Text:         res.Text,
			PromptTokens: len(promptIDs),
			Elapsed:      res.Elapsed,
			FirstToken:   res.FirstToken,
		}, nil
	}
	promptInts := sanitizeLoopedPromptIDs(promptIDs, dec)
	eosInts := loopedEOSInts(dec, tok)
	eosSet := make(map[int]struct{}, len(eosInts))
	for _, v := range eosInts {
		eosSet[v] = struct{}{}
	}
	state := dec.NewState()
	started := time.Now()
	var out []int
	var err error
	if useSpeculative {
		out, _, err = dec.GenerateSpeculative(state, promptInts, maxNew, eosInts, speculative)
	} else {
		out, err = dec.GenerateGreedy(state, promptInts, maxNew, eosInts)
	}
	elapsed := time.Since(started)
	if err != nil {
		return loopedBenchGenResult{}, err
	}
	filtered := make([]int, 0, len(out))
	for _, v := range out {
		if _, isEOS := eosSet[v]; isEOS {
			continue
		}
		filtered = append(filtered, v)
	}
	firstToken := elapsed
	if len(out) > 0 {
		firstToken = elapsed / time.Duration(len(out))
	}
	return loopedBenchGenResult{
		TokenIDs:     filtered,
		Text:         loopedBenchDecode(tok, filtered),
		PromptTokens: len(promptIDs),
		Elapsed:      elapsed,
		FirstToken:   firstToken,
	}, nil
}

func evalLoopedTeacherForcedNLL(dec *LoopedMoEDecoder, promptIDs, refIDs []int32, maxSeq int) (float64, int, error) {
	if dec == nil {
		return 0, 0, fmt.Errorf("nil looped MoE decoder")
	}
	if len(promptIDs) == 0 || len(refIDs) == 0 {
		return 0, 0, nil
	}
	promptInts := sanitizeLoopedPromptIDs(promptIDs, dec)
	refInts := sanitizeLoopedPromptIDs(refIDs, dec)
	if maxSeq > 0 {
		if len(refInts) >= maxSeq {
			refInts = refInts[:maxSeq-1]
			promptInts = promptInts[len(promptInts)-1:]
		} else if len(promptInts)+len(refInts) > maxSeq {
			promptInts = promptInts[len(promptInts)-(maxSeq-len(refInts)):]
		}
	}
	if len(promptInts) == 0 || len(refInts) == 0 {
		return 0, 0, nil
	}
	vocabSize := dec.VocabSize()
	if vocabSize <= 0 {
		vocabSize = dec.Config().VocabSize
	}
	if vocabSize <= 0 {
		return 0, 0, fmt.Errorf("looped MoE decoder has empty vocabulary")
	}
	logits := make([]float32, vocabSize)
	state := dec.NewState()
	if err := dec.Prefill(state, promptInts, logits); err != nil {
		return 0, 0, err
	}
	nllSum := crossEntropyNLL(logits, int32(refInts[0]))
	refCount := 1
	for j := 0; j < len(refInts)-1; j++ {
		if err := dec.DecodeStep(state, refInts[j], logits); err != nil {
			return 0, 0, err
		}
		nllSum += crossEntropyNLL(logits, int32(refInts[j+1]))
		refCount++
	}
	return nllSum, refCount, nil
}

func loopedBasePassAt1(opts LoopedCodeBenchOptions) (float64, bool, error) {
	if opts.BaseReport != nil {
		return opts.BaseReport.PassAt1, true, nil
	}
	if strings.TrimSpace(opts.BaseReportPath) != "" {
		data, err := os.ReadFile(opts.BaseReportPath)
		if err != nil {
			return 0, false, err
		}
		var base struct {
			PassAt1    float64         `json:"pass@1"`
			ExecReport *CodeExecReport `json:"exec_report"`
		}
		if err := json.Unmarshal(data, &base); err != nil {
			return 0, false, fmt.Errorf("parse base report %q: %w", opts.BaseReportPath, err)
		}
		if base.ExecReport != nil {
			return base.ExecReport.PassAt1, true, nil
		}
		return base.PassAt1, true, nil
	}
	if opts.BasePassAt1 != 0 {
		return opts.BasePassAt1, true, nil
	}
	if opts.BaselinePassAt1 != 0 {
		return opts.BaselinePassAt1, true, nil
	}
	return 0, false, nil
}

func loopedExecCanonicalLang(raw string) string {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "go", "golang", "go_test", "gotest":
		return "go"
	case "py", "python", "python3":
		return "python"
	case "js", "javascript", "node", "ts", "typescript":
		return "javascript"
	default:
		return normalizeCodeBenchLang(raw)
	}
}

func sanitizeLoopedExecGenerated(text string) string {
	var b strings.Builder
	b.Grow(len(text))
	for _, r := range text {
		if r == 0x7f {
			continue
		}
		if r < 0x20 && r != '\n' && r != '\r' && r != '\t' {
			continue
		}
		b.WriteRune(r)
	}
	return b.String()
}

func truncateLoopedOutput(text string, maxLen int) string {
	if len(text) <= maxLen {
		return text
	}
	return text[:maxLen]
}

func loopedExecExitCode(err error) int {
	if err == nil {
		return 0
	}
	var exitErr *exec.ExitError
	if errors.As(err, &exitErr) {
		return exitErr.ExitCode()
	}
	return -1
}

func loopedTestCodeHasPackageClause(code string) bool {
	inBlockComment := false
	for _, line := range strings.Split(code, "\n") {
		trimmed := strings.TrimSpace(line)
		if inBlockComment {
			if idx := strings.Index(trimmed, "*/"); idx >= 0 {
				inBlockComment = false
				rest := strings.TrimSpace(trimmed[idx+2:])
				if rest == "" {
					continue
				}
				trimmed = rest
			} else {
				continue
			}
		}
		if trimmed == "" || strings.HasPrefix(trimmed, "//") {
			continue
		}
		if strings.HasPrefix(trimmed, "/*") {
			if !strings.Contains(trimmed[2:], "*/") {
				inBlockComment = true
				continue
			}
			continue
		}
		return strings.HasPrefix(trimmed, "package ")
	}
	return false
}

func runLoopedExecCommand(ctx context.Context, dir, name string, args ...string) (string, int) {
	cmd := exec.CommandContext(ctx, name, args...)
	cmd.Dir = dir
	cmd.Env = append(os.Environ(), "CGO_ENABLED=0")
	out, err := cmd.CombinedOutput()
	return string(out), loopedExecExitCode(err)
}

func executeLoopedExecCode(ctx context.Context, dir, language, prefix, generated, suffix, testCode string) (bool, bool, int, string) {
	lang := loopedExecCanonicalLang(language)
	composed := prefix + generated + suffix + "\n" + testCode
	switch lang {
	case "go":
		_, _ = runLoopedExecCommand(ctx, dir, "go", "mod", "init", "codeexec")
		if loopedTestCodeHasPackageClause(testCode) {
			if err := os.WriteFile(filepath.Join(dir, "solution.go"), []byte(prefix+generated+suffix+"\n"), 0o644); err != nil {
				return false, false, -1, err.Error()
			}
			if err := os.WriteFile(filepath.Join(dir, "solution_test.go"), []byte(testCode), 0o644); err != nil {
				return false, false, -1, err.Error()
			}
		} else {
			if err := os.WriteFile(filepath.Join(dir, "solution_test.go"), []byte(composed), 0o644); err != nil {
				return false, false, -1, err.Error()
			}
		}
		compileOut, compileCode := runLoopedExecCommand(ctx, dir, "go", "test", "-run", "^$", "-count=1", "./...")
		if compileCode != 0 {
			return false, false, compileCode, compileOut
		}
		runOut, runCode := runLoopedExecCommand(ctx, dir, "go", "test", "-count=1", "-v", "./...")
		if runCode != 0 {
			return true, false, runCode, runOut
		}
		return true, true, 0, runOut
	case "python":
		if err := os.WriteFile(filepath.Join(dir, "main.py"), []byte(composed), 0o644); err != nil {
			return false, false, -1, err.Error()
		}
		_ = os.WriteFile(filepath.Join(dir, "solution.py"), []byte(prefix+generated+suffix+"\n"), 0o644)
		compileOut, compileCode := runLoopedExecCommand(ctx, dir, "python3", "-m", "py_compile", "main.py")
		if compileCode != 0 {
			return false, false, compileCode, compileOut
		}
		runOut, runCode := runLoopedExecCommand(ctx, dir, "python3", "main.py")
		if runCode != 0 {
			return true, false, runCode, runOut
		}
		return true, true, 0, runOut
	case "javascript":
		if err := os.WriteFile(filepath.Join(dir, "main.js"), []byte(composed), 0o644); err != nil {
			return false, false, -1, err.Error()
		}
		_ = os.WriteFile(filepath.Join(dir, "solution.js"), []byte(prefix+generated+suffix+"\n"), 0o644)
		compileOut, compileCode := runLoopedExecCommand(ctx, dir, "node", "--check", "main.js")
		if compileCode != 0 {
			return false, false, compileCode, compileOut
		}
		runOut, runCode := runLoopedExecCommand(ctx, dir, "node", "main.js")
		if runCode != 0 {
			return true, false, runCode, runOut
		}
		return true, true, 0, runOut
	default:
		return false, false, -1, fmt.Sprintf("unsupported execution language %q", language)
	}
}

type moeBenchGenerate func(ctx context.Context, prompt []int32, maxNew int) (loopedBenchGenResult, error)

func runMoEExecTask(ctx context.Context, generate moeBenchGenerate, tok *HFBPETokenizer, task CodeExecTask, maxGen, maxContext int, timeout time.Duration) CodeExecTaskResult {
	started := time.Now()
	result := CodeExecTaskResult{
		ID:       task.ID,
		Language: task.Language,
	}
	effectivePrefix := task.Prefix
	if effectivePrefix == "" {
		effectivePrefix = task.Prompt
	}
	promptText := effectivePrefix
	if promptText == "" {
		promptText = task.ID
	}
	if promptText == "" {
		promptText = "code"
	}
	promptIDs := loopedBenchEncode(tok, promptText)
	if len(promptIDs) > maxContext-maxGen {
		promptIDs = promptIDs[len(promptIDs)-(maxContext-maxGen):]
	}
	result.PromptTokens = len(promptIDs)
	if timeout <= 0 {
		timeout = 15 * time.Second
	}
	gen, err := generate(ctx, promptIDs, maxGen)
	if err != nil {
		result.Error = err.Error()
		result.ExitCode = -1
		result.ElapsedMS = float64(time.Since(started).Microseconds()) / 1000.0
		result.TTFTMS = result.ElapsedMS
		result.FirstTokenMS = result.ElapsedMS
		return result
	}
	result.Generated = gen.Text
	result.CompletionTokens = len(gen.TokenIDs)
	result.GeneratedTokens = len(gen.TokenIDs)
	if gen.Elapsed > 0 && len(gen.TokenIDs) > 0 {
		tokS := float64(len(gen.TokenIDs)) / gen.Elapsed.Seconds()
		result.TokS = tokS
		result.TokensPerSec = tokS
	}
	if gen.FirstToken > 0 {
		result.TTFTMS = float64(gen.FirstToken.Microseconds()) / 1000.0
	} else if gen.Elapsed > 0 {
		if len(gen.TokenIDs) > 0 {
			result.TTFTMS = float64(gen.Elapsed.Microseconds()) / 1000.0 / float64(len(gen.TokenIDs))
		} else {
			result.TTFTMS = float64(gen.Elapsed.Microseconds()) / 1000.0
		}
	}
	result.FirstTokenMS = result.TTFTMS

	execCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	dir, err := os.MkdirTemp("", "eos-codeexec-*")
	if err != nil {
		result.Error = err.Error()
		result.ExitCode = -1
		result.ElapsedMS = float64(time.Since(started).Microseconds()) / 1000.0
		return result
	}
	defer os.RemoveAll(dir)
	cleanGenerated := sanitizeLoopedExecGenerated(gen.Text)
	compiled, passed, exitCode, output := executeLoopedExecCode(execCtx, dir, task.Language, effectivePrefix, cleanGenerated, task.Suffix, task.TestCode)
	result.Compiled = compiled
	result.CompileOK = compiled
	result.Passed = passed
	result.Pass = passed
	result.ExitCode = exitCode
	result.Output = truncateLoopedOutput(strings.TrimSpace(output), 8000)
	if !passed {
		if result.Output != "" {
			result.Error = truncateLoopedOutput(result.Output, 500)
		} else {
			result.Error = fmt.Sprintf("exit code %d", exitCode)
		}
	}
	result.ElapsedMS = float64(time.Since(started).Microseconds()) / 1000.0
	return result
}

// Runs looped decoder coding benchmarks.
func RunLoopedMoECodeBench(ctx context.Context, dec *LoopedMoEDecoder, tok *HFBPETokenizer, opts LoopedCodeBenchOptions) (CodeBenchReport, *CodeExecReport, error) {
	if dec == nil {
		return CodeBenchReport{}, nil, fmt.Errorf("nil looped MoE decoder")
	}
	name := strings.TrimSpace(dec.Config().ModelType)
	if name == "" {
		name = "looped_moe"
	}
	useSpec := opts.UseSpeculative || opts.EnableSpeculative || loopedSpeculativeEnabled(opts.Speculative)
	generate := func(ctx context.Context, prompt []int32, maxNew int) (loopedBenchGenResult, error) {
		return loopedBenchGenerate(ctx, dec, tok, prompt, maxNew, opts.Temperature, opts.TopK, opts.TopP, opts.Seed, useSpec, opts.Speculative)
	}
	return runMoECodeBench(ctx, tok, opts, name, string(InferenceClassLoopedHybridMoE), generate, dec)
}

// RunRecurrentMoECodeBench uses the loaded serving decoder, including its
// resident device path. Generation does not expose teacher-forced logits.
func RunRecurrentMoECodeBench(ctx context.Context, model RecurrentMoEServerModel, opts LoopedCodeBenchOptions) (CodeBenchReport, *CodeExecReport, error) {
	if model.Decoder == nil || model.Tokenizer == nil {
		return CodeBenchReport{}, nil, fmt.Errorf("recurrent MoE evaluation requires a decoder and tokenizer")
	}
	if opts.UseSpeculative || opts.EnableSpeculative || loopedSpeculativeEnabled(opts.Speculative) {
		return CodeBenchReport{}, nil, fmt.Errorf("looped speculation is not supported for recurrent MoE evaluation")
	}
	if opts.MaxContext <= 0 {
		opts.MaxContext = opts.MaxSeqLen
	}
	if model.MaxContext > 0 && (opts.MaxContext <= 0 || opts.MaxContext > model.MaxContext) {
		opts.MaxContext = model.MaxContext
	}
	generate := func(ctx context.Context, prompt []int32, maxNew int) (loopedBenchGenResult, error) {
		start := time.Now()
		var first time.Duration
		res, err := model.Decoder.Generate(ctx, prompt, GenerateOptions{
			MaxNewTokens: maxNew, Tokenizer: model.Tokenizer, Temperature: opts.Temperature,
			TopK: opts.TopK, TopP: opts.TopP, Seed: opts.Seed,
			StopStrings: recurrentInfillStops(model.Tokenizer, prompt),
		}, func(chunk string) error {
			if first == 0 && chunk != "" {
				first = time.Since(start)
			}
			return nil
		})
		if err != nil {
			return loopedBenchGenResult{}, err
		}
		out := loopedBenchGenResult{Text: res.GeneratedText, PromptTokens: len(prompt),
			Elapsed: time.Since(start), FirstToken: first, TokenIDs: make([]int, len(res.GeneratedTokens))}
		for i, id := range res.GeneratedTokens {
			out.TokenIDs[i] = int(id)
		}
		return out, nil
	}
	return runMoECodeBench(ctx, model.Tokenizer, opts, model.Name, model.ActiveBackend, generate, nil)
}

func runMoECodeBench(ctx context.Context, tok *HFBPETokenizer, opts LoopedCodeBenchOptions, modelName, activeBackend string, generate moeBenchGenerate, teacher *LoopedMoEDecoder) (CodeBenchReport, *CodeExecReport, error) {
	started := time.Now()
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return CodeBenchReport{}, nil, err
	}
	maxGen := opts.MaxGenTokens
	if maxGen <= 0 {
		maxGen = opts.MaxNewTokens
	}
	if maxGen <= 0 {
		maxGen = 32
	}
	maxContext := opts.MaxContext
	if maxContext <= 0 {
		maxContext = opts.MaxSeqLen
	}
	if maxContext <= 0 {
		maxContext = 4096
	}
	useSpeculative := opts.UseSpeculative || opts.EnableSpeculative || loopedSpeculativeEnabled(opts.Speculative)
	if maxGen >= maxContext {
		return CodeBenchReport{}, nil, fmt.Errorf("generation budget %d leaves no prompt space in context %d", maxGen, maxContext)
	}

	execTasks := opts.ExecTasks
	if len(execTasks) == 0 {
		execPath := opts.ExecTasksPath
		if execPath == "" {
			execPath = opts.ExecTaskFile
		}
		if strings.TrimSpace(execPath) != "" {
			loaded, err := LoadCodeExecTasks(execPath)
			if err != nil {
				return CodeBenchReport{}, nil, err
			}
			execTasks = loaded
		}
	}
	basePassAt1, hasBase, err := loopedBasePassAt1(opts)
	if err != nil {
		return CodeBenchReport{}, nil, err
	}
	execTimeout := opts.ExecTimeout
	if execTimeout <= 0 {
		execTimeout = opts.Timeout
	}
	if execTimeout <= 0 {
		execTimeout = 15 * time.Second
	}

	tasks := selectCodeBenchTasks(opts.Tasks, opts.Languages, opts.MaxTasks)
	if len(tasks) == 0 {
		return CodeBenchReport{}, nil, fmt.Errorf("no coding benchmark tasks matched filters (languages=%v)", opts.Languages)
	}

	type loopedLangAccum struct {
		count     int
		astValid  int
		patPass   int
		refNLLSum float64
		refTokens int
	}
	byLang := make(map[string]*loopedLangAccum)
	taskResults := make([]CodeBenchTaskResult, 0, len(tasks))
	var (
		totalASTValid   int
		totalPatPass    int
		totalRefNLL     float64
		totalRefTokens  int
		totalGenTokens  int
		totalGenSeconds float64
	)

	for _, task := range tasks {
		if err := ctx.Err(); err != nil {
			return CodeBenchReport{}, nil, err
		}
		lang := normalizeCodeBenchLang(task.Language)
		var promptText string
		if tok != nil {
			promptText = formatCodeBenchPrompt(task, tok)
		} else {
			promptText = task.Prefix
		}
		promptIDs := loopedBenchEncode(tok, promptText)
		if len(promptIDs) == 0 {
			continue
		}
		var refNLL float64
		var refCount int
		if teacher != nil {
			refIDs := loopedBenchEncode(tok, task.Reference)
			refNLL, refCount, err = evalLoopedTeacherForcedNLL(teacher, promptIDs, refIDs, maxContext)
			if err != nil {
				return CodeBenchReport{}, nil, fmt.Errorf("task %s reference NLL: %w", task.ID, err)
			}
		}
		var taskRefMeanNLL float64
		if refCount > 0 {
			taskRefMeanNLL = refNLL / float64(refCount)
			totalRefNLL += refNLL
			totalRefTokens += refCount
		}
		genPromptIDs := promptIDs
		if maxCtx := maxContext - maxGen; maxCtx > 0 && len(genPromptIDs) > maxCtx {
			genPromptIDs = genPromptIDs[len(genPromptIDs)-maxCtx:]
		}
		if len(genPromptIDs) == 0 {
			genPromptIDs = promptIDs[len(promptIDs)-1:]
		}
		gen, err := generate(ctx, genPromptIDs, maxGen)
		if err != nil {
			return CodeBenchReport{}, nil, fmt.Errorf("task %s generate: %w", task.ID, err)
		}
		totalGenTokens += len(gen.TokenIDs)
		if gen.Elapsed > 0 {
			totalGenSeconds += gen.Elapsed.Seconds()
		}
		astValid, astErr := verifyCodeBenchAST(lang, task.Prefix, gen.Text, task.Suffix)
		if astErr != nil {
			astValid = false
		}
		patPass := matchesCodeBenchPatterns(gen.Text, task.RequiredSubstrings, task.ForbiddenSubstrings)
		if astValid {
			totalASTValid++
		}
		if patPass {
			totalPatPass++
		}
		acc := byLang[lang]
		if acc == nil {
			acc = &loopedLangAccum{}
			byLang[lang] = acc
		}
		acc.count++
		if astValid {
			acc.astValid++
		}
		if patPass {
			acc.patPass++
		}
		acc.refNLLSum += refNLL
		acc.refTokens += refCount
		taskResults = append(taskResults, CodeBenchTaskResult{
			ID:                  task.ID,
			Language:            lang,
			Task:                task.Task,
			ReferenceTokens:     refCount,
			ReferenceMeanNLL:    taskRefMeanNLL,
			BaselineGenerated:   gen.Text,
			BaselineASTValid:    astValid,
			BaselinePatternPass: patPass,
			GuidedGenerated:     gen.Text,
			GuidedASTValid:      astValid,
			GuidedPatternPass:   patPass,
		})
	}

	evaluated := len(taskResults)
	if evaluated == 0 {
		return CodeBenchReport{}, nil, fmt.Errorf("no coding benchmark tasks were evaluated")
	}
	var refMeanNLL, refPPL float64
	if totalRefTokens > 0 {
		refMeanNLL = totalRefNLL / float64(totalRefTokens)
		refPPL = math.Exp(math.Min(refMeanNLL, 50.0))
	}
	var tokPerSec float64
	if totalGenSeconds > 0 && totalGenTokens > 0 {
		tokPerSec = float64(totalGenTokens) / totalGenSeconds
	}
	langKeys := make([]string, 0, len(byLang))
	for lang := range byLang {
		langKeys = append(langKeys, lang)
	}
	sort.Strings(langKeys)
	langSummary := make(map[string]CodeBenchLangSummary, len(byLang))
	for _, lang := range langKeys {
		acc := byLang[lang]
		var lNLL float64
		if acc.refTokens > 0 {
			lNLL = acc.refNLLSum / float64(acc.refTokens)
		}
		astRate := float64(acc.astValid) / float64(acc.count)
		patRate := float64(acc.patPass) / float64(acc.count)
		langSummary[lang] = CodeBenchLangSummary{
			TasksEvaluated:          acc.count,
			ASTValidRateBaseline:    astRate,
			ASTValidRateGuided:      astRate,
			PatternPassRateBaseline: patRate,
			PatternPassRateGuided:   patRate,
			ReferenceMeanNLL:        lNLL,
		}
	}
	astLookaheadK := 1
	if useSpeculative {
		astLookaheadK = 4
	}
	report := CodeBenchReport{
		Status:                   "ok",
		ModelName:                modelName,
		Backend:                  activeBackend,
		KVMode:                   KVCacheModeDense,
		ASTLookaheadK:            astLookaheadK,
		TasksEvaluated:           evaluated,
		ASTValidRateBaseline:     float64(totalASTValid) / float64(evaluated),
		ASTValidRateGuided:       float64(totalASTValid) / float64(evaluated),
		PatternPassRateBaseline:  float64(totalPatPass) / float64(evaluated),
		PatternPassRateGuided:    float64(totalPatPass) / float64(evaluated),
		ReferenceTokensEvaluated: totalRefTokens,
		ReferenceMeanNLL:         refMeanNLL,
		ReferencePerplexity:      refPPL,
		TokensPerSec:             tokPerSec,
		ByLanguage:               langSummary,
		Tasks:                    taskResults,
		ElapsedSeconds:           time.Since(started).Seconds(),
	}

	if teacher == nil {
		report.ReferenceSkipped = "recurrent decoder does not expose teacher-forced logits"
	}
	if len(execTasks) == 0 {
		return report, nil, nil
	}

	execStarted := time.Now()
	execResults := make([]CodeExecTaskResult, 0, len(execTasks))
	compiledCount := 0
	passCount := 0
	var tokSSum, ttftSum float64
	for _, task := range execTasks {
		if err := ctx.Err(); err != nil {
			return report, nil, err
		}
		res := runMoEExecTask(ctx, generate, tok, task, maxGen, maxContext, execTimeout)
		if err := ctx.Err(); err != nil {
			return report, nil, err
		}
		if res.Compiled {
			compiledCount++
		}
		if res.Passed {
			passCount++
		}
		tokSSum += res.TokS
		ttftSum += res.TTFTMS
		execResults = append(execResults, res)
	}
	n := float64(len(execResults))
	execReport := &CodeExecReport{
		Status:         "ok",
		TasksEvaluated: len(execResults),
		CompileRate:    float64(compiledCount) / n,
		PassAt1:        float64(passCount) / n,
		AvgTokS:        tokSSum / n,
		AvgTTFTMS:      ttftSum / n,
		Tasks:          execResults,
		ElapsedSeconds: time.Since(execStarted).Seconds(),
	}
	if hasBase {
		execReport.DeltaPassAt1 = execReport.PassAt1 - basePassAt1
	}
	report.ElapsedSeconds = time.Since(started).Seconds()
	return report, execReport, nil
}
