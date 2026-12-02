package eosruntime

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const (
	DistillModeFIM      = "fim"
	DistillModeInstruct = "instruct"
	DistillModeEdit     = "edit"
)

// DistillCollectConfig configures concurrent OpenAI-compatible teacher distillation collection.
type DistillCollectConfig struct {
	PromptsPath    string
	OutputPath     string
	Endpoint       string
	EndpointMode   string // "", "auto", "completions", "chat"
	APIKey         string // defaults to EOS_TEACHER_API_KEY env var when empty
	Model          string // e.g. "thinkingmachines/Inkling-2-Mini" or "inkling-2-mini"
	Mode           string // "fim", "instruct", "edit"
	SystemPrompt   string
	Workers        int
	TopLogprobs    int
	MaxTokens      int
	Temperature    float64
	Stop           []string
	VerifyAST      bool
	Resume         bool
	MaxPrompts     int
	RequestTimeout time.Duration
	MaxRetries     int
	HTTPClient     *http.Client
}

// DistillLogprob holds a single candidate token and its log-probability from the teacher.
type DistillLogprob struct {
	Token   string  `json:"token"`
	Logprob float64 `json:"logprob"`
}

// DistillTokenLogprobs holds the teacher's chosen token and top-K logprob candidates at one step.
type DistillTokenLogprobs struct {
	Token       string           `json:"token"`
	Logprob     float64          `json:"logprob"`
	TopLogprobs []DistillLogprob `json:"top_logprobs,omitempty"`
}

// DistillRecord is the emitted JSONL record compatible with eos train-lm and sparse KL distillation.
type DistillRecord struct {
	Text         string                 `json:"text"`
	Prompt       string                 `json:"prompt"`
	Completion   string                 `json:"completion"`
	Language     string                 `json:"language,omitempty"`
	Repo         string                 `json:"repo,omitempty"`
	File         string                 `json:"file,omitempty"`
	RepoCtx      string                 `json:"repo_ctx,omitempty"`
	FIMPrefix    string                 `json:"fim_prefix,omitempty"`
	FIMSuffix    string                 `json:"fim_suffix,omitempty"`
	FIMMiddle    string                 `json:"fim_middle,omitempty"`
	Before       string                 `json:"before,omitempty"`
	Task         string                 `json:"task,omitempty"`
	Edit         string                 `json:"edit,omitempty"`
	TeacherModel string                 `json:"teacher_model"`
	ASTValid     bool                   `json:"ast_valid"`
	TopLogprobs  []DistillTokenLogprobs `json:"top_logprobs,omitempty"`
	SHA256       string                 `json:"sha256"`
}

// DistillCollectReport summarizes a completed distillation collection run.
type DistillCollectReport struct {
	Status         string  `json:"status"`
	Mode           string  `json:"mode"`
	Model          string  `json:"model"`
	Endpoint       string  `json:"endpoint"`
	OutputPath     string  `json:"output_path"`
	TotalPrompts   int     `json:"total_prompts"`
	SkippedResume  int     `json:"skipped_resume"`
	Collected      int     `json:"collected"`
	RejectedAST    int     `json:"rejected_ast"`
	FailedRequests int     `json:"failed_requests"`
	ElapsedSeconds float64 `json:"elapsed_seconds"`
}

type distillPromptItem struct {
	Prompt    string
	Language  string
	Repo      string
	File      string
	RepoCtx   string
	FIMPrefix string
	FIMSuffix string
	Before    string
	Task      string
	SHA256    string
}

// CollectTeacherDistillation queries an OpenAI-compatible teacher endpoint concurrently,
// optionally verifies completions via tree-sitter AST parsing, deduplicates via SHA-256 on resume,
// and writes JSONL records compatible with eos train-lm.
func CollectTeacherDistillation(ctx context.Context, cfg DistillCollectConfig) (DistillCollectReport, error) {
	start := time.Now()
	cfg, err := normalizeDistillCollectConfig(cfg)
	if err != nil {
		return DistillCollectReport{}, err
	}

	items, err := loadDistillPromptItems(cfg.PromptsPath, cfg.Mode, cfg.MaxPrompts)
	if err != nil {
		return DistillCollectReport{}, err
	}

	seen := make(map[string]bool)
	if cfg.Resume {
		if err := loadExistingDistillSHAs(cfg.OutputPath, seen); err != nil {
			return DistillCollectReport{}, err
		}
	}

	if err := os.MkdirAll(filepath.Dir(cfg.OutputPath), 0o755); err != nil {
		return DistillCollectReport{}, fmt.Errorf("create output directory: %w", err)
	}
	flags := os.O_CREATE | os.O_WRONLY
	if cfg.Resume {
		flags |= os.O_APPEND
	} else {
		flags |= os.O_TRUNC
	}
	outFile, err := os.OpenFile(cfg.OutputPath, flags, 0o644)
	if err != nil {
		return DistillCollectReport{}, fmt.Errorf("open output %q: %w", cfg.OutputPath, err)
	}
	defer outFile.Close()

	writer := bufio.NewWriterSize(outFile, 64*1024)
	defer writer.Flush()

	report := DistillCollectReport{
		Status:       "ok",
		Mode:         cfg.Mode,
		Model:        cfg.Model,
		Endpoint:     cfg.Endpoint,
		OutputPath:   cfg.OutputPath,
		TotalPrompts: len(items),
	}

	pending := make([]distillPromptItem, 0, len(items))
	batchSeen := make(map[string]bool, len(items))
	for _, it := range items {
		if seen[it.SHA256] || batchSeen[it.SHA256] {
			report.SkippedResume++
			continue
		}
		batchSeen[it.SHA256] = true
		pending = append(pending, it)
	}

	if len(pending) == 0 {
		report.ElapsedSeconds = time.Since(start).Seconds()
		return report, nil
	}

	client := cfg.HTTPClient
	if client == nil {
		client = &http.Client{Timeout: cfg.RequestTimeout}
	}

	jobs := make(chan distillPromptItem, len(pending))
	for _, it := range pending {
		jobs <- it
	}
	close(jobs)

	var (
		writeMu        sync.Mutex
		collectedCnt   atomic.Int64
		rejectedASTCnt atomic.Int64
		failedCnt      atomic.Int64
		errMu          sync.Mutex
		firstErr       error
	)

	workers := cfg.Workers
	if workers > len(pending) {
		workers = len(pending)
	}

	var wg sync.WaitGroup
	wg.Add(workers)
	for w := 0; w < workers; w++ {
		go func() {
			defer wg.Done()
			for it := range jobs {
				if ctx.Err() != nil {
					return
				}
				completion, logprobs, reqErr := queryTeacherWithRetries(ctx, client, cfg, it)
				if reqErr != nil {
					failedCnt.Add(1)
					errMu.Lock()
					if firstErr == nil {
						firstErr = reqErr
					}
					errMu.Unlock()
					continue
				}
				completion = cleanTeacherCodeCompletion(completion)

				astValid := false
				if cfg.VerifyAST {
					checked, ok := verifyDistillCompletionAST(cfg.Mode, it, completion)
					if checked && !ok {
						rejectedASTCnt.Add(1)
						continue
					}
					if checked && ok {
						astValid = true
					}
				}

				rec := buildDistillRecord(cfg.Mode, cfg.Model, it, completion, astValid, logprobs)
				line, mErr := json.Marshal(rec)
				if mErr != nil {
					failedCnt.Add(1)
					errMu.Lock()
					if firstErr == nil {
						firstErr = mErr
					}
					errMu.Unlock()
					continue
				}

				writeMu.Lock()
				_, wErr := writer.Write(append(line, '\n'))
				writeMu.Unlock()
				if wErr != nil {
					failedCnt.Add(1)
					errMu.Lock()
					if firstErr == nil {
						firstErr = wErr
					}
					errMu.Unlock()
					continue
				}
				collectedCnt.Add(1)
			}
		}()
	}
	wg.Wait()

	if err := writer.Flush(); err != nil {
		return report, fmt.Errorf("flush output %q: %w", cfg.OutputPath, err)
	}

	report.Collected = int(collectedCnt.Load())
	report.RejectedAST = int(rejectedASTCnt.Load())
	report.FailedRequests = int(failedCnt.Load())
	report.ElapsedSeconds = time.Since(start).Seconds()

	if ctx.Err() != nil {
		return report, ctx.Err()
	}
	if report.Collected == 0 && report.RejectedAST == 0 && report.SkippedResume == 0 && report.FailedRequests > 0 {
		return report, fmt.Errorf("all %d teacher requests failed: %w", report.FailedRequests, firstErr)
	}
	return report, nil
}

func normalizeDistillCollectConfig(cfg DistillCollectConfig) (DistillCollectConfig, error) {
	cfg.PromptsPath = strings.TrimSpace(cfg.PromptsPath)
	cfg.OutputPath = strings.TrimSpace(cfg.OutputPath)
	cfg.Endpoint = strings.TrimSpace(cfg.Endpoint)
	cfg.Model = strings.TrimSpace(cfg.Model)
	cfg.Mode = strings.ToLower(strings.TrimSpace(cfg.Mode))
	cfg.EndpointMode = strings.ToLower(strings.TrimSpace(cfg.EndpointMode))
	cfg.APIKey = strings.TrimSpace(cfg.APIKey)

	if cfg.PromptsPath == "" {
		return cfg, fmt.Errorf("prompts path is required")
	}
	if cfg.OutputPath == "" {
		return cfg, fmt.Errorf("output path is required")
	}
	if cfg.Endpoint == "" {
		return cfg, fmt.Errorf("endpoint URL is required")
	}
	if cfg.Model == "" {
		return cfg, fmt.Errorf("model name is required")
	}
	if cfg.Mode == "" {
		cfg.Mode = DistillModeFIM
	}
	switch cfg.Mode {
	case DistillModeFIM, DistillModeInstruct, DistillModeEdit:
	default:
		return cfg, fmt.Errorf("unsupported mode %q (want fim, instruct, or edit)", cfg.Mode)
	}

	if cfg.APIKey == "" {
		cfg.APIKey = strings.TrimSpace(os.Getenv("EOS_TEACHER_API_KEY"))
	}
	if cfg.Workers <= 0 {
		cfg.Workers = max(1, min(8, runtime.NumCPU()))
	}
	if cfg.MaxTokens <= 0 {
		cfg.MaxTokens = 512
	}
	if cfg.TopLogprobs < 0 {
		return cfg, fmt.Errorf("top-logprobs must be >= 0, got %d", cfg.TopLogprobs)
	}
	if cfg.RequestTimeout <= 0 {
		cfg.RequestTimeout = 120 * time.Second
	}
	if cfg.MaxRetries < 0 {
		cfg.MaxRetries = 0
	}

	resolvedURL, resolvedMode, err := resolveOpenAIEndpoint(cfg.Endpoint, cfg.EndpointMode, cfg.Mode)
	if err != nil {
		return cfg, err
	}
	cfg.Endpoint = resolvedURL
	cfg.EndpointMode = resolvedMode
	return cfg, nil
}

func resolveOpenAIEndpoint(rawURL, endpointMode, distillMode string) (string, string, error) {
	trimmed := strings.TrimRight(rawURL, "/")
	lower := strings.ToLower(trimmed)

	useChat := false
	switch endpointMode {
	case "", "auto":
		if strings.HasSuffix(lower, "/chat/completions") {
			useChat = true
		} else if strings.HasSuffix(lower, "/completions") {
			useChat = false
		} else {
			useChat = distillMode == DistillModeInstruct
		}
	case "chat":
		useChat = true
	case "completions":
		useChat = false
	default:
		return "", "", fmt.Errorf("unsupported endpoint mode %q (want auto, completions, or chat)", endpointMode)
	}

	if useChat {
		if strings.HasSuffix(lower, "/chat/completions") {
			return trimmed, "chat", nil
		}
		if strings.HasSuffix(lower, "/v1") {
			return trimmed + "/chat/completions", "chat", nil
		}
		return trimmed + "/v1/chat/completions", "chat", nil
	}

	if strings.HasSuffix(lower, "/completions") && !strings.HasSuffix(lower, "/chat/completions") {
		return trimmed, "completions", nil
	}
	if strings.HasSuffix(lower, "/v1") {
		return trimmed + "/completions", "completions", nil
	}
	return trimmed + "/v1/completions", "completions", nil
}

func distillPromptSHA256(prompt string) string {
	sum := sha256.Sum256([]byte(prompt))
	return hex.EncodeToString(sum[:])
}

func loadExistingDistillSHAs(outputPath string, seen map[string]bool) error {
	f, err := os.Open(outputPath)
	if os.IsNotExist(err) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("open existing output for resume %q: %w", outputPath, err)
	}
	defer f.Close()

	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 64*1024), 32*1024*1024)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		var rec struct {
			SHA256 string `json:"sha256"`
			Prompt string `json:"prompt"`
		}
		if err := json.Unmarshal([]byte(line), &rec); err != nil {
			continue
		}
		if rec.SHA256 != "" {
			seen[rec.SHA256] = true
		}
		if rec.Prompt != "" {
			seen[distillPromptSHA256(rec.Prompt)] = true
		}
	}
	if err := scanner.Err(); err != nil {
		return fmt.Errorf("scan existing output %q: %w", outputPath, err)
	}
	return nil
}

func loadDistillPromptItems(path, mode string, maxPrompts int) ([]distillPromptItem, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open prompts %q: %w", path, err)
	}
	defer f.Close()

	var items []distillPromptItem
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 64*1024), 32*1024*1024)
	lineNo := 0
	for scanner.Scan() {
		lineNo++
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		var it distillPromptItem
		if !strings.HasPrefix(line, "{") {
			it.Prompt = line
			it.SHA256 = distillPromptSHA256(it.Prompt)
			items = append(items, it)
		} else {
			var raw struct {
				Prompt    string `json:"prompt"`
				Text      string `json:"text"`
				Language  string `json:"language"`
				Repo      string `json:"repo"`
				File      string `json:"file"`
				RepoCtx   string `json:"repo_ctx"`
				FIMPrefix string `json:"fim_prefix"`
				FIMSuffix string `json:"fim_suffix"`
				FIMMiddle string `json:"fim_middle"`
				Before    string `json:"before"`
				Task      string `json:"task"`
				SHA256    string `json:"sha256"`
			}
			if err := json.Unmarshal([]byte(line), &raw); err != nil {
				return nil, fmt.Errorf("%s:%d: parse prompt JSONL: %w", path, lineNo, err)
			}
			it = distillPromptItem{
				Prompt:    raw.Prompt,
				Language:  raw.Language,
				Repo:      raw.Repo,
				File:      raw.File,
				RepoCtx:   raw.RepoCtx,
				FIMPrefix: raw.FIMPrefix,
				FIMSuffix: raw.FIMSuffix,
				Before:    raw.Before,
				Task:      raw.Task,
			}
			switch mode {
			case DistillModeFIM:
				if it.FIMPrefix == "" && it.FIMSuffix == "" {
					src := it.Prompt
					if src == "" {
						src = raw.Text
					}
					if repoCtx, pref, suff, ok := parseFIMTagsFromText(src); ok {
						if it.RepoCtx == "" {
							it.RepoCtx = repoCtx
						}
						it.FIMPrefix = pref
						it.FIMSuffix = suff
					}
				}
				if it.Prompt == "" {
					if it.FIMPrefix != "" || it.FIMSuffix != "" {
						if it.RepoCtx != "" {
							it.Prompt = fmt.Sprintf("<|repo_ctx|>%s\n<|fim_prefix|>%s<|fim_suffix|>%s<|fim_middle|>",
								it.RepoCtx, it.FIMPrefix, it.FIMSuffix)
						} else {
							it.Prompt = fmt.Sprintf("<|fim_prefix|>%s<|fim_suffix|>%s<|fim_middle|>",
								it.FIMPrefix, it.FIMSuffix)
						}
					} else {
						it.Prompt = raw.Text
					}
				}
			case DistillModeEdit:
				if it.Prompt == "" {
					if it.Before != "" || it.Task != "" {
						it.Prompt = fmt.Sprintf("<|repo_ctx|>%s\n<|file|>%s\n<|before|>%s\n<|task|>%s\n<|edit|>",
							it.RepoCtx, it.File, it.Before, it.Task)
					} else {
						it.Prompt = raw.Text
					}
				}
			default: // instruct
				if it.Prompt == "" {
					it.Prompt = raw.Text
				}
			}
			if strings.TrimSpace(it.Prompt) == "" {
				continue
			}
			it.SHA256 = distillPromptSHA256(it.Prompt)
			items = append(items, it)
		}
		if maxPrompts > 0 && len(items) >= maxPrompts {
			break
		}
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("scan prompts %q: %w", path, err)
	}
	return items, nil
}

func parseFIMTagsFromText(src string) (repoCtx, prefix, suffix string, ok bool) {
	pIdx := strings.Index(src, "<|fim_prefix|>")
	sIdx := strings.Index(src, "<|fim_suffix|>")
	if pIdx < 0 || sIdx <= pIdx {
		return "", "", "", false
	}
	if rIdx := strings.Index(src[:pIdx], "<|repo_ctx|>"); rIdx >= 0 {
		repoCtx = strings.TrimSuffix(src[rIdx+len("<|repo_ctx|>"):pIdx], "\n")
	}
	prefix = src[pIdx+len("<|fim_prefix|>") : sIdx]
	rest := src[sIdx+len("<|fim_suffix|>"):]
	if mIdx := strings.Index(rest, "<|fim_middle|>"); mIdx >= 0 {
		suffix = rest[:mIdx]
	} else {
		suffix = rest
	}
	return repoCtx, prefix, suffix, true
}

func cleanTeacherCodeCompletion(raw string) string {
	s := strings.ReplaceAll(raw, "\r\n", "\n")

	if idx := strings.Index(s, "<|content_text|>"); idx >= 0 {
		s = s[idx+len("<|content_text|>"):]
	}
	if idx := strings.Index(s, "<|content_model_end_sampling|>"); idx >= 0 {
		s = s[:idx]
	}

	// Strip <think>...</think> reasoning blocks if the teacher emitted chain-of-thought.
	for {
		start := strings.Index(s, "<think>")
		if start < 0 {
			break
		}
		endRel := strings.Index(s[start+len("<think>"):], "</think>")
		if endRel < 0 {
			s = s[:start]
			break
		}
		end := start + len("<think>") + endRel + len("</think>")
		s = s[:start] + s[end:]
	}
	if end := strings.Index(s, "</think>"); end >= 0 {
		s = s[end+len("</think>"):]
	}

	// Strip leading blank lines left between </think> / <|content_text|> and the code block
	// without removing indentation on the first code line.
	for strings.HasPrefix(s, "\n") {
		s = s[1:]
	}

	// Unwrap optional markdown ```lang ... ``` wrapper while preserving body indentation
	// and a single trailing newline separator if present.
	trimmedLeft := strings.TrimLeft(s, " \t\n")
	if strings.HasPrefix(trimmedLeft, "```") {
		if nl := strings.IndexByte(trimmedLeft, '\n'); nl >= 0 {
			body := trimmedLeft[nl+1:]
			trimmedRight := strings.TrimRight(body, " \t\n")
			if strings.HasSuffix(trimmedRight, "```") {
				body = strings.TrimSuffix(trimmedRight, "```")
			}
			s = body
		}
	}
	hadNewline := strings.HasSuffix(strings.TrimRight(s, " \t"), "\n")
	s = strings.TrimRight(s, " \t\n")
	if hadNewline && s != "" {
		s += "\n"
	}
	return s
}

func formatChatFIMMessages(cfg DistillCollectConfig, it distillPromptItem) (string, string) {
	sys := cfg.SystemPrompt
	if sys == "" {
		sys = "You are a surgical code completion engine. Return ONLY the exact missing code to insert at <FILL_HERE>. Do not wrap in markdown fences or add explanations."
	}
	var b strings.Builder
	if lang := strings.TrimSpace(it.Language); lang != "" {
		fmt.Fprintf(&b, "Language: %s\n", lang)
	}
	if task := strings.TrimSpace(it.Task); task != "" {
		fmt.Fprintf(&b, "Task: %s\n", task)
	}
	if repoCtx := strings.TrimSpace(it.RepoCtx); repoCtx != "" {
		fmt.Fprintf(&b, "Context:\n%s\n", repoCtx)
	}
	fmt.Fprintf(&b, "<PREFIX>\n%s</PREFIX>\n<FILL_HERE>\n<SUFFIX>\n%s</SUFFIX>\n", it.FIMPrefix, it.FIMSuffix)
	return sys, b.String()
}

func queryTeacherWithRetries(ctx context.Context, client *http.Client, cfg DistillCollectConfig, it distillPromptItem) (string, []DistillTokenLogprobs, error) {
	var lastErr error
	for attempt := 0; attempt <= cfg.MaxRetries; attempt++ {
		if attempt > 0 {
			backoff := time.Duration(attempt*attempt) * 200 * time.Millisecond
			select {
			case <-ctx.Done():
				return "", nil, ctx.Err()
			case <-time.After(backoff):
			}
		}
		completion, logprobs, retryable, err := queryTeacherOnce(ctx, client, cfg, it)
		if err == nil {
			return completion, logprobs, nil
		}
		lastErr = err
		if !retryable || ctx.Err() != nil {
			break
		}
	}
	return "", nil, lastErr
}

func queryTeacherOnce(ctx context.Context, client *http.Client, cfg DistillCollectConfig, it distillPromptItem) (string, []DistillTokenLogprobs, bool, error) {
	var payload any
	if cfg.EndpointMode == "chat" {
		sysPrompt := cfg.SystemPrompt
		userPrompt := it.Prompt
		if cfg.Mode == DistillModeFIM && (it.FIMPrefix != "" || it.FIMSuffix != "") {
			sysPrompt, userPrompt = formatChatFIMMessages(cfg, it)
		}
		msgs := make([]map[string]string, 0, 2)
		if sysPrompt != "" {
			msgs = append(msgs, map[string]string{"role": "system", "content": sysPrompt})
		}
		msgs = append(msgs, map[string]string{"role": "user", "content": userPrompt})
		reqMap := map[string]any{
			"model":       cfg.Model,
			"messages":    msgs,
			"max_tokens":  cfg.MaxTokens,
			"temperature": cfg.Temperature,
		}
		if len(cfg.Stop) > 0 {
			reqMap["stop"] = cfg.Stop
		}
		if cfg.TopLogprobs > 0 {
			reqMap["logprobs"] = true
			reqMap["top_logprobs"] = cfg.TopLogprobs
		}
		payload = reqMap
	} else {
		reqMap := map[string]any{
			"model":       cfg.Model,
			"prompt":      it.Prompt,
			"max_tokens":  cfg.MaxTokens,
			"temperature": cfg.Temperature,
		}
		if len(cfg.Stop) > 0 {
			reqMap["stop"] = cfg.Stop
		}
		if cfg.TopLogprobs > 0 {
			reqMap["logprobs"] = cfg.TopLogprobs
		}
		payload = reqMap
	}

	bodyBytes, err := json.Marshal(payload)
	if err != nil {
		return "", nil, false, fmt.Errorf("marshal teacher request: %w", err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, cfg.Endpoint, bytes.NewReader(bodyBytes))
	if err != nil {
		return "", nil, false, fmt.Errorf("build teacher request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	if cfg.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+cfg.APIKey)
	}

	resp, err := client.Do(req)
	if err != nil {
		return "", nil, true, fmt.Errorf("teacher HTTP request: %w", err)
	}
	defer resp.Body.Close()

	respBytes, err := io.ReadAll(io.LimitReader(resp.Body, 16*1024*1024))
	if err != nil {
		return "", nil, true, fmt.Errorf("read teacher response: %w", err)
	}
	if resp.StatusCode == http.StatusTooManyRequests || resp.StatusCode >= 500 {
		return "", nil, true, fmt.Errorf("teacher HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(respBytes)))
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", nil, false, fmt.Errorf("teacher HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(respBytes)))
	}

	if cfg.EndpointMode == "chat" {
		return parseChatCompletionsResponse(respBytes)
	}
	return parseCompletionsResponse(respBytes)
}

func parseCompletionsResponse(respBytes []byte) (string, []DistillTokenLogprobs, bool, error) {
	var parsed struct {
		Choices []struct {
			Text     string `json:"text"`
			Logprobs *struct {
				Tokens       []string             `json:"tokens"`
				TokenLogprob []float64            `json:"token_logprobs"`
				TopLogprobs  []map[string]float64 `json:"top_logprobs"`
			} `json:"logprobs"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(respBytes, &parsed); err != nil {
		return "", nil, false, fmt.Errorf("decode completions response: %w", err)
	}
	if len(parsed.Choices) == 0 {
		return "", nil, false, fmt.Errorf("completions response contained no choices")
	}
	ch := parsed.Choices[0]
	var outLP []DistillTokenLogprobs
	if ch.Logprobs != nil && len(ch.Logprobs.Tokens) > 0 {
		outLP = make([]DistillTokenLogprobs, len(ch.Logprobs.Tokens))
		for i, tok := range ch.Logprobs.Tokens {
			var lp float64
			if i < len(ch.Logprobs.TokenLogprob) {
				lp = ch.Logprobs.TokenLogprob[i]
			}
			var top []DistillLogprob
			if i < len(ch.Logprobs.TopLogprobs) && len(ch.Logprobs.TopLogprobs[i]) > 0 {
				top = sortedLogprobMap(ch.Logprobs.TopLogprobs[i])
			}
			outLP[i] = DistillTokenLogprobs{
				Token:       tok,
				Logprob:     lp,
				TopLogprobs: top,
			}
		}
	}
	return ch.Text, outLP, false, nil
}

func parseChatCompletionsResponse(respBytes []byte) (string, []DistillTokenLogprobs, bool, error) {
	var parsed struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
			Logprobs *struct {
				Content []struct {
					Token       string  `json:"token"`
					Logprob     float64 `json:"logprob"`
					TopLogprobs []struct {
						Token   string  `json:"token"`
						Logprob float64 `json:"logprob"`
					} `json:"top_logprobs"`
				} `json:"content"`
			} `json:"logprobs"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(respBytes, &parsed); err != nil {
		return "", nil, false, fmt.Errorf("decode chat completions response: %w", err)
	}
	if len(parsed.Choices) == 0 {
		return "", nil, false, fmt.Errorf("chat completions response contained no choices")
	}
	ch := parsed.Choices[0]
	var outLP []DistillTokenLogprobs
	if ch.Logprobs != nil && len(ch.Logprobs.Content) > 0 {
		outLP = make([]DistillTokenLogprobs, len(ch.Logprobs.Content))
		for i, entry := range ch.Logprobs.Content {
			var top []DistillLogprob
			if len(entry.TopLogprobs) > 0 {
				top = make([]DistillLogprob, len(entry.TopLogprobs))
				for j, cand := range entry.TopLogprobs {
					top[j] = DistillLogprob{Token: cand.Token, Logprob: cand.Logprob}
				}
				sortDistillLogprobs(top)
			}
			outLP[i] = DistillTokenLogprobs{
				Token:       entry.Token,
				Logprob:     entry.Logprob,
				TopLogprobs: top,
			}
		}
	}
	return ch.Message.Content, outLP, false, nil
}

func sortedLogprobMap(m map[string]float64) []DistillLogprob {
	out := make([]DistillLogprob, 0, len(m))
	for tok, lp := range m {
		out = append(out, DistillLogprob{Token: tok, Logprob: lp})
	}
	sortDistillLogprobs(out)
	return out
}

func sortDistillLogprobs(items []DistillLogprob) {
	sort.Slice(items, func(i, j int) bool {
		if items[i].Logprob != items[j].Logprob {
			return items[i].Logprob > items[j].Logprob
		}
		return items[i].Token < items[j].Token
	})
}

func verifyDistillCompletionAST(mode string, it distillPromptItem, completion string) (checked bool, valid bool) {
	if resolveTreeSitterLanguage(it.Language, it.File) == nil {
		return false, false
	}

	prefix, suffix := "", ""
	candidate := completion
	switch mode {
	case DistillModeFIM:
		prefix = it.FIMPrefix
		suffix = it.FIMSuffix
	case DistillModeInstruct:
		if block, ok := extractFirstMarkdownCodeBlock(completion); ok {
			candidate = block
		}
	}

	dec, err := NewASTGuidedDecoder(ASTGuidedDecoderConfig{
		Language: it.Language,
		Filename: it.File,
		Prefix:   prefix,
		Suffix:   suffix,
	})
	if err != nil {
		return false, false
	}
	defer dec.Close()

	decision := dec.Observe([]int32{1}, candidate)
	return true, decision.SyntaxValid
}

func extractFirstMarkdownCodeBlock(s string) (string, bool) {
	start := strings.Index(s, "```")
	if start < 0 {
		return "", false
	}
	afterFence := s[start+3:]
	nl := strings.IndexByte(afterFence, '\n')
	if nl < 0 {
		return "", false
	}
	bodyStart := afterFence[nl+1:]
	end := strings.Index(bodyStart, "```")
	if end < 0 {
		return "", false
	}
	return bodyStart[:end], true
}

func buildDistillRecord(mode, model string, it distillPromptItem, completion string, astValid bool, logprobs []DistillTokenLogprobs) DistillRecord {
	rec := DistillRecord{
		Prompt:       it.Prompt,
		Completion:   completion,
		Language:     it.Language,
		Repo:         it.Repo,
		File:         it.File,
		RepoCtx:      it.RepoCtx,
		TeacherModel: model,
		ASTValid:     astValid,
		TopLogprobs:  logprobs,
		SHA256:       it.SHA256,
	}

	switch mode {
	case DistillModeFIM:
		rec.Task = it.Task
		rec.FIMPrefix = it.FIMPrefix
		rec.FIMSuffix = it.FIMSuffix
		rec.FIMMiddle = completion
		if strings.Contains(it.Prompt, "<|fim_middle|>") {
			rec.Text = it.Prompt + completion
		} else if it.RepoCtx != "" {
			rec.Text = fmt.Sprintf("<|repo_ctx|>%s\n<|fim_prefix|>%s<|fim_suffix|>%s<|fim_middle|>%s",
				it.RepoCtx, it.FIMPrefix, it.FIMSuffix, completion)
		} else {
			rec.Text = fmt.Sprintf("<|fim_prefix|>%s<|fim_suffix|>%s<|fim_middle|>%s",
				it.FIMPrefix, it.FIMSuffix, completion)
		}
	case DistillModeEdit:
		rec.Before = it.Before
		rec.Task = it.Task
		rec.Edit = completion
		if strings.HasSuffix(it.Prompt, "<|edit|>") {
			rec.Text = it.Prompt + completion
		} else if it.Before != "" || it.Task != "" {
			rec.Text = fmt.Sprintf("<|repo_ctx|>%s\n<|file|>%s\n<|before|>%s\n<|task|>%s\n<|edit|>%s",
				it.RepoCtx, it.File, it.Before, it.Task, completion)
		} else {
			rec.Text = it.Prompt + completion
		}
	default:
		if strings.HasSuffix(it.Prompt, "\n") || it.Prompt == "" {
			rec.Text = it.Prompt + completion
		} else {
			rec.Text = it.Prompt + "\n" + completion
		}
	}
	return rec
}
